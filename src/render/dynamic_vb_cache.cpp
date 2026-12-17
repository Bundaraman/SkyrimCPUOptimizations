#include "dynamic_vb_cache.h"

#include "../common/detour.h"
#include "../common/logger.h"
#include "../common/x64_decode.h"
#include "../scene/transform_sse.h"

#include <intrin.h>

#include <algorithm>
#include <climits>
#include <cstring>

namespace sco::render
{
    namespace
    {
        DynVBCacheCore g_cache{};
        DynVBHostCallbacks g_host{};
        DynVBConfig g_cfg{};
        std::atomic<bool> g_installed{ false };
        std::atomic<bool> g_enabled{ true };

        constexpr std::uint8_t kMapDynVBPrologue[] = {
            0x48, 0x89, 0x5C, 0x24, 0x18,
            0x48, 0x89, 0x6C, 0x24, 0x20,
            0x56, 0x57, 0x41, 0x54, 0x41, 0x55, 0x41, 0x57,
            0x48, 0x83, 0xEC, 0x40,
        };
        constexpr std::uint8_t kCmp4MB[] = { 0x81, 0xFD, 0x00, 0x00, 0x40, 0x00 };
        // Skyrim VR 1.4.15 sizes each of the 3 dynamic VB ring buffers at 16 MB (SE/AE: 4 MB). Same rotation
        // logic (end query, wait for GPU, Map NO_OVERWRITE), so a same-frame/same-buffer/no-wrap hit stays valid.
        constexpr std::uint8_t kCmp16MB[] = { 0x81, 0xFD, 0x00, 0x00, 0x00, 0x01 };
        constexpr std::uint8_t kCmp3Bufs[] = { 0x83, 0xFB, 0x03 };

        // Full-body normalized variants for MapDynVB across SE 1.5.97, AE 1.6.1170, AE 1.7.104.
        constexpr x64::BodyVariant kMapDynVBVariants[] = {
            { 0x137u, 0xE7582F42251F11B6ull },  // SE 1.5.97
            { 0x137u, 0xBA7F498A66DA8B6Aull },  // AE 1.6.1170
            { 0x137u, 0x06DEC6BA6A427342ull },  // AE 1.7.104
            { 0x137u, 0xD89478B247795A02ull },  // VR 1.4.15 (16 MB rings; upload block at +0x1349C86 is SE-shaped, dataSize at +0x1B0)
        };

        constexpr std::uint8_t kMemcpyArgsSE[] = {
            0x44, 0x8B, 0xCB,
            0x8B, 0xD3,
            0x4C, 0x8B, 0xC0,
            0x48, 0x8B, 0xCF,
        };
        constexpr std::uint8_t kMemcpyArgsAE[] = {
            0x4C, 0x8B, 0xC0,
            0x44, 0x8B, 0xCB,
            0x8B, 0xD3,
            0x48, 0x8B, 0xCF,
        };

        void Hook_UploadDynamicVB(void* shape, std::uint32_t* vbOffsetOut)
        {
            g_cache.Upload(shape, vbOffsetOut, g_host, g_cfg.audit, g_enabled, true);
        }

        bool TryMatchUploadBlockAt(
            const match::PeImageView& img,
            std::uintptr_t mapDynVBRva,
            std::uintptr_t mapCallSiteRva,
            std::size_t backDist,
            DynVBMatchResult& out) noexcept
        {
            if (mapCallSiteRva < img.text.rva + backDist + 2u) return false;
            const std::uintptr_t siteRva = mapCallSiteRva - backDist;
            const std::size_t textOff = static_cast<std::size_t>(siteRva - img.text.rva);
            const std::size_t maxNeed = 88u;
            if (textOff + maxNeed > img.text.size) return false;

            const std::uint8_t* b = img.text.data + textOff;

            // lea r8, [rsp + stackOutOffset]
            if (b[0] != 0x4C || b[1] != 0x8D || b[2] != 0x44 || b[3] != 0x24) return false;
            const std::uint8_t stackOutOffset = b[4];
            if (stackOutOffset > 0x7Fu) return false;

            std::uint32_t dataSizeOffset = 0;
            std::size_t off = 0;
            if (backDist == 18u) {
                // SE 1.5.97: mov edx, [rax + dataSizeOffset] (6B)
                if (b[5] != 0x8B || b[6] != 0x90) return false;
                dataSizeOffset = match::ReadU32(b + 7);
                off = 11u;
            } else if (backDist == 19u) {
                // AE 1.6.x / 1.7.x: mov edx, [r13 + dataSizeOffset] (7B)
                if (b[5] != 0x41 || b[6] != 0x8B || b[7] != 0x95) return false;
                dataSizeOffset = match::ReadU32(b + 8);
                off = 12u;
            } else {
                return false;
            }
            if (dataSizeOffset < 0x100u || dataSizeOffset > 0x400u) return false;

            // lea rcx, [rip + renderer]
            if (b[off] != 0x48 || b[off + 1] != 0x8D || b[off + 2] != 0x0D) return false;
            const std::uintptr_t rendererRva1 = match::DecodeRel32(siteRva + off + 7u, b + off + 3u);
            if (!match::IsValidDataRva(img, rendererRva1, 8u)) return false;

            // call MapDynVB
            if (b[off + 7u] != 0xE8) return false;
            if (siteRva + off + 7u != mapCallSiteRva) return false;
            if (match::DecodeRel32(siteRva + off + 12u, b + off + 8u) != mapDynVBRva) return false;

            // mov rdi, rax
            if (b[off + 12u] != 0x48 || b[off + 13u] != 0x8B || b[off + 14u] != 0xF8) return false;

            // mov ebx, [r13 + dataSizeOffset]
            if (b[off + 15u] != 0x41 || b[off + 16u] != 0x8B || b[off + 17u] != 0x9D) return false;
            if (match::ReadU32(b + off + 18u) != dataSizeOffset) return false;

            // mov rcx, r13; call DynShapeLock
            if (b[off + 22u] != 0x49 || b[off + 23u] != 0x8B || b[off + 24u] != 0xCD) return false;
            if (b[off + 25u] != 0xE8) return false;
            const std::uintptr_t shapeLockRva = match::DecodeRel32(siteRva + off + 30u, b + off + 26u);
            if (!match::InRange(shapeLockRva, img.text.rva, img.text.size)) return false;

            // memcpy args setup (11 bytes, SE or AE order) + call memcpy
            const bool isArgsSE = (std::memcmp(b + off + 30u, kMemcpyArgsSE, sizeof(kMemcpyArgsSE)) == 0);
            const bool isArgsAE = (std::memcmp(b + off + 30u, kMemcpyArgsAE, sizeof(kMemcpyArgsAE)) == 0);
            if (!isArgsSE && !isArgsAE) return false;
            if (b[off + 41u] != 0xE8) return false;
            const std::uintptr_t memcpyRva = match::DecodeRel32(siteRva + off + 46u, b + off + 42u);
            if (!match::InRange(memcpyRva, img.text.rva, img.text.size)) return false;

            // mov rdx, rdi; lea rcx, [rip + renderer]; call UnmapDynVB
            if (b[off + 46u] != 0x48 || b[off + 47u] != 0x8B || b[off + 48u] != 0xD7) return false;
            if (b[off + 49u] != 0x48 || b[off + 50u] != 0x8D || b[off + 51u] != 0x0D) return false;
            const std::uintptr_t rendererRva2 = match::DecodeRel32(siteRva + off + 56u, b + off + 52u);
            if (rendererRva2 != rendererRva1) return false;
            if (b[off + 56u] != 0xE8) return false;
            const std::uintptr_t unmapDynVBRva = match::DecodeRel32(siteRva + off + 61u, b + off + 57u);
            if (!match::InRange(unmapDynVBRva, img.text.rva, img.text.size) || unmapDynVBRva == mapDynVBRva) {
                return false;
            }

            // mov rcx, r13; call DynShapeUnlock
            if (b[off + 61u] != 0x49 || b[off + 62u] != 0x8B || b[off + 63u] != 0xCD) return false;
            if (b[off + 64u] != 0xE8) return false;
            const std::uintptr_t shapeUnlockRva = match::DecodeRel32(siteRva + off + 69u, b + off + 65u);
            if (!match::InRange(shapeUnlockRva, img.text.rva, img.text.size) || shapeUnlockRva == shapeLockRva) {
                return false;
            }

            const std::size_t blockLen = off + 69u;
            if (blockLen > sizeof(out.expectedBlock)) return false;

            // Verify immediate predecessor is `je uploadEnd` (proves rdi/rbx/rax are dead across uploadEnd).
            if (img.text.data[textOff - 2u] != 0x74 || img.text.data[textOff - 1u] != static_cast<std::uint8_t>(blockLen)) {
                return false;
            }
            // Verify post-block continuation begins with `mov rax, [r15]`.
            if (b[blockLen] != 0x49 || b[blockLen + 1u] != 0x8B || b[blockLen + 2u] != 0x07) {
                return false;
            }

            out.uploadSiteRva = siteRva;
            out.uploadEndRva = siteRva + blockLen;
            out.rendererRva = rendererRva1;
            out.mapDynVBRva = mapDynVBRva;
            out.unmapDynVBRva = unmapDynVBRva;
            out.shapeLockRva = shapeLockRva;
            out.shapeUnlockRva = shapeUnlockRva;
            out.dataSizeOffset = dataSizeOffset;
            out.stackOutOffset = stackOutOffset;
            out.expectedBlockLen = blockLen;
            std::memcpy(out.expectedBlock, b, blockLen);
            return true;
        }
    }  // namespace

    // Order-sensitive 64-bit mixing hash over dynamic vertex bytes (sensitive to block swaps).
    std::uint64_t FastHashDynData(const void* data, std::uint32_t len) noexcept
    {
        if (!data || len == 0) return 0;
        const auto* p = static_cast<const std::uint8_t*>(data);
        constexpr std::uint64_t kP1 = 0x9E3779B185EBCA87ull;
        constexpr std::uint64_t kP2 = 0xC2B2AE3D27D4EB4Full;

        std::uint64_t h1 = 0xCBF29CE484222325ull ^ len;
        std::uint64_t h2 = 0x9E3779B97F4A7C15ull + (static_cast<std::uint64_t>(len) << 32);

        std::uint32_t i = 0;
        for (; i + 16u <= len; i += 16u) {
            std::uint64_t w0 = 0;
            std::uint64_t w1 = 0;
            std::memcpy(&w0, p + i, sizeof(w0));
            std::memcpy(&w1, p + i + 8u, sizeof(w1));
            h1 = _rotl64(h1 ^ (w0 * kP1), 27) * kP2 + w1;
            h2 = _rotl64(h2 ^ (w1 * kP2), 31) * kP1 + (h1 ^ static_cast<std::uint64_t>(i));
        }
        for (; i + 8u <= len; i += 8u) {
            std::uint64_t w = 0;
            std::memcpy(&w, p + i, sizeof(w));
            h1 = _rotl64(h1 ^ (w * kP1), 27) * kP2 + i;
        }
        for (; i < len; ++i) {
            h1 = _rotl64(h1 ^ (static_cast<std::uint64_t>(p[i]) * kP2), 11) * kP1 + i;
        }
        std::uint64_t h = h1 ^ _rotl64(h2, 17);
        h ^= h >> 33;
        h *= 0xFF51AFD7ED558CCDull;
        h ^= h >> 33;
        return h;
    }

    void DynVBCacheCore::Reset() noexcept
    {
        std::memset(m_entries, 0, sizeof(m_entries));
        m_lastBufIdx = 0xFFFFFFFFu;
        m_lastBufOff = 0xFFFFFFFFu;
        m_wrapGen = 1;
        m_lastExtGen = m_extGen.load(std::memory_order_acquire);
        m_localHits = 0;
        m_localMisses = 0;
        m_localChecks = 0;
        m_busy.clear(std::memory_order_release);
        m_stats.calls.store(0, std::memory_order_relaxed);
        m_stats.hits.store(0, std::memory_order_relaxed);
        m_stats.misses.store(0, std::memory_order_relaxed);
        m_stats.wraps.store(0, std::memory_order_relaxed);
        m_stats.checks.store(0, std::memory_order_relaxed);
        m_stats.mismatches.store(0, std::memory_order_relaxed);
        m_stats.bytesSaved.store(0, std::memory_order_relaxed);
        m_stats.concurrentBypasses.store(0, std::memory_order_relaxed);
    }

    void DynVBCacheCore::Invalidate() noexcept
    {
        m_extGen.fetch_add(1, std::memory_order_release);
    }

    DynVBStats DynVBCacheCore::SnapshotStats() const noexcept
    {
        DynVBStats s{};
        s.calls = m_stats.calls.load(std::memory_order_relaxed);
        s.hits = m_stats.hits.load(std::memory_order_relaxed);
        s.misses = m_stats.misses.load(std::memory_order_relaxed);
        s.wraps = m_stats.wraps.load(std::memory_order_relaxed);
        s.checks = m_stats.checks.load(std::memory_order_relaxed);
        s.mismatches = m_stats.mismatches.load(std::memory_order_relaxed);
        s.bytesSaved = m_stats.bytesSaved.load(std::memory_order_relaxed);
        s.concurrentBypasses = m_stats.concurrentBypasses.load(std::memory_order_relaxed);
        return s;
    }

    void DynVBCacheCore::Upload(
        void* shape,
        std::uint32_t* vbOffsetOut,
        const DynVBHostCallbacks& host,
        const verify::AuditConfig& audit,
        std::atomic<bool>& enabledFlag,
        bool logMismatch) noexcept
    {
        m_stats.calls.fetch_add(1, std::memory_order_relaxed);
        const std::uint32_t dataSize =
            *reinterpret_cast<const std::uint32_t*>(static_cast<const std::uint8_t*>(shape) + host.dataSizeOffset);

        // Enforce exclusive ownership of cache state; bypass safely if another thread enters concurrently.
        if (m_busy.test_and_set(std::memory_order_acquire)) {
            m_stats.concurrentBypasses.fetch_add(1, std::memory_order_relaxed);
            m_stats.misses.fetch_add(1, std::memory_order_relaxed);
            void* dst = host.mapDynVB(host.renderer, dataSize, vbOffsetOut);
            void* src = host.lockShape(shape);
            if (dst && src && dataSize > 0) {
                std::memcpy(dst, src, dataSize);
            }
            host.unmapDynVB(host.renderer, dst);
            host.unlockShape(shape);
            return;
        }

        struct BusyGuard
        {
            std::atomic_flag& f;
            ~BusyGuard() noexcept { f.clear(std::memory_order_release); }
        } guard{ m_busy };

        const std::uint64_t extGen = m_extGen.load(std::memory_order_acquire);
        if (extGen != m_lastExtGen) {
            m_lastExtGen = extGen;
            ++m_wrapGen;
            m_lastBufIdx = 0xFFFFFFFFu;
            m_lastBufOff = 0xFFFFFFFFu;
        }

        const std::uint32_t curFrame = *host.frameCounter;
        const std::uint32_t curBufIdx = *host.curBufIdx;
        const std::uint32_t curBufOff = *host.curBufOffset;

        if (curBufIdx != m_lastBufIdx || curBufOff < m_lastBufOff) {
            m_lastBufIdx = curBufIdx;
            m_lastBufOff = curBufOff;
            ++m_wrapGen;
            m_stats.wraps.fetch_add(1, std::memory_order_relaxed);
        } else {
            m_lastBufOff = curBufOff;
        }

        const std::size_t idx =
            ((reinterpret_cast<std::uintptr_t>(shape) >> 7) ^
             (reinterpret_cast<std::uintptr_t>(shape) >> 17)) & (kDynVBCacheSize - 1u);
        DynVBCacheEntry& e = m_entries[idx];

        const std::uint64_t endOff =
            static_cast<std::uint64_t>(e.vbOffset) + static_cast<std::uint64_t>(dataSize);
        if (enabledFlag.load(std::memory_order_relaxed) &&
            e.shape == shape &&
            e.dataSize == dataSize &&
            e.frameId == curFrame &&
            e.wrapGen == m_wrapGen &&
            endOff <= static_cast<std::uint64_t>(curBufOff)) {
            ++m_localHits;
            m_stats.hits.fetch_add(1, std::memory_order_relaxed);

            // Verify every hit during compareFirst or when SampleEvery == 1, and verify the
            // first hit on each sampled hashed entry afterward to match the configured audit rate.
            const bool doCheck =
                (e.dataHash != 0) &&
                (m_localChecks < audit.compareFirst ||
                 audit.sampleEvery == 1u ||
                 (audit.sampleEvery > 1u && e.dataHash != 0));
            if (doCheck) {
                void* src = host.lockShape(shape);
                std::uint64_t h = FastHashDynData(src, dataSize);
                if (h == 0) h = 1;
                host.unlockShape(shape);
                ++m_localChecks;
                m_stats.checks.fetch_add(1, std::memory_order_relaxed);
                if (h != e.dataHash) {
                    m_stats.mismatches.fetch_add(1, std::memory_order_relaxed);
                    enabledFlag.store(false, std::memory_order_relaxed);
                    if (logMismatch) {
                        Log("[DynamicVBFrameCache] MISMATCH shape=%p size=%u frame=%u; disabling",
                            shape, dataSize, curFrame);
                    }
                    goto do_upload;
                }
                if (audit.sampleEvery > 1u && m_localChecks >= audit.compareFirst) {
                    e.dataHash = 0;  // One verification per sampled entry keeps cadence aligned with SampleEvery.
                }
            }
            m_stats.bytesSaved.fetch_add(dataSize, std::memory_order_relaxed);
            *vbOffsetOut = e.vbOffset;
            return;
        }

    do_upload:
        ++m_localMisses;
        m_stats.misses.fetch_add(1, std::memory_order_relaxed);
        void* dst = host.mapDynVB(host.renderer, dataSize, vbOffsetOut);
        void* src = host.lockShape(shape);
        const bool copied = (dst != nullptr && src != nullptr && dataSize > 0);
        if (copied) {
            std::memcpy(dst, src, dataSize);
        }
        std::uint64_t h = 0;
        const bool wantHash =
            copied &&
            enabledFlag.load(std::memory_order_relaxed) &&
            (m_localChecks < audit.compareFirst ||
             audit.sampleEvery == 1u ||
             (audit.sampleEvery > 1u && (m_localMisses % audit.sampleEvery) == 0));
        if (wantHash) {
            h = FastHashDynData(src, dataSize);
            if (h == 0) h = 1;
        }
        host.unmapDynVB(host.renderer, dst);
        host.unlockShape(shape);

        // Update wrap generation in case mapDynVB wrapped the ring buffer.
        const std::uint32_t postIdx = *host.curBufIdx;
        const std::uint32_t postOff = *host.curBufOffset;
        if (postIdx != m_lastBufIdx || postOff < m_lastBufOff) {
            m_lastBufIdx = postIdx;
            m_lastBufOff = postOff;
            ++m_wrapGen;
            m_stats.wraps.fetch_add(1, std::memory_order_relaxed);
        } else {
            m_lastBufOff = postOff;
        }

        if (copied) {
            e.shape = shape;
            e.dataSize = dataSize;
            e.frameId = curFrame;
            e.wrapGen = m_wrapGen;
            e.vbOffset = *vbOffsetOut;
            e.dataHash = h;
        }
    }

    DynVBMatchResult FindAndVerifyDynVB(const match::PeImageView& img, std::uintptr_t cachedFrameCounterRva)
    {
        DynVBMatchResult res{};
        if (!img.text.data || img.pdata.empty()) {
            res.failReason = "missing .text or .pdata";
            return res;
        }

        std::uintptr_t frameCounterRva = cachedFrameCounterRva;
        if (frameCounterRva == 0) {
            const auto updMatch = scene::FindAndVerifyUpdateWorldData(img);
            if (!updMatch.found || updMatch.frameCounterRva == 0) {
                res.failReason = "failed to resolve render frame counter via UpdateWorldData";
                return res;
            }
            frameCounterRva = updMatch.frameCounterRva;
        }
        if (!match::IsValidDataRva(img, frameCounterRva, 4u)) {
            res.failReason = "render frame counter RVA outside valid data section";
            return res;
        }

        // 1. Uniquely locate MapDynVB (entry 0x72, full chained span 0x137) and decode ring globals.
        std::uintptr_t mapDynVBRva = 0;
        std::uintptr_t curBufIdxRva = 0;
        std::uintptr_t curBufOffsetRva = 0;
        int mapMatches = 0;

        for (const auto& rf : img.pdata) {
            const std::size_t entryLen = static_cast<std::size_t>(rf.endRva - rf.beginRva);
            if (entryLen != 0x72u) continue;
            std::size_t fullLen = 0;
            const std::uint8_t* fn = match::GetCheckedFunctionSpan(img, rf.beginRva, fullLen);
            if (!fn || !x64::VerifyNormalizedBody(fn, fullLen, kMapDynVBVariants)) continue;

            if (std::memcmp(fn, kMapDynVBPrologue, sizeof(kMapDynVBPrologue)) != 0) continue;
            if (fn[0x16] != 0x8B || fn[0x17] != 0x3D) continue;
            if (fn[0x23] != 0x8B || fn[0x24] != 0x1D) continue;
            if (match::FindBytes(fn, entryLen, 0x28, entryLen, kCmp4MB, sizeof(kCmp4MB)) == match::kNotFound &&
                match::FindBytes(fn, entryLen, 0x28, entryLen, kCmp16MB, sizeof(kCmp16MB)) == match::kNotFound) {
                continue;
            }
            if (match::FindBytes(fn, entryLen, 0x50, entryLen, kCmp3Bufs, sizeof(kCmp3Bufs)) == match::kNotFound) continue;

            const std::uintptr_t offRva = match::DecodeRel32(rf.beginRva + 0x1Cu, fn + 0x18u);
            const std::uintptr_t idxRva = match::DecodeRel32(rf.beginRva + 0x29u, fn + 0x25u);
            if (offRva != idxRva + 4u) continue;
            if (!match::IsValidDataRva(img, idxRva, 4u) || !match::IsValidDataRva(img, offRva, 4u)) continue;

            mapDynVBRva = rf.beginRva;
            curBufIdxRva = idxRva;
            curBufOffsetRva = offRva;
            ++mapMatches;
        }

        if (mapMatches != 1 || mapDynVBRva == 0) {
            res.failReason = "failed to uniquely locate MapDynVB";
            return res;
        }

        // 2. Locate the single SetupAndDrawPass upload block calling MapDynVB.
        const auto sites = match::FindCallSitesTo(img, mapDynVBRva);
        DynVBMatchResult best{};
        int siteMatches = 0;

        for (const std::uintptr_t callSiteRva : sites) {
            const auto* parentRng = pe::FindRuntimeFunction(img.pdata, callSiteRva);
            if (!parentRng) continue;
            if (match::FindCallSitesTo(img, parentRng->beginRva).empty()) continue;

            DynVBMatchResult cand{};
            if (TryMatchUploadBlockAt(img, mapDynVBRva, callSiteRva, 18u, cand) ||
                TryMatchUploadBlockAt(img, mapDynVBRva, callSiteRva, 19u, cand)) {
                cand.found = true;
                cand.frameCounterRva = frameCounterRva;
                cand.curBufIdxRva = curBufIdxRva;
                cand.curBufOffsetRva = curBufOffsetRva;
                best = cand;
                ++siteMatches;
            }
        }

        if (siteMatches != 1 || !best.found) {
            res.failReason = "failed to uniquely locate dynamic VB upload block";
            return res;
        }
        return best;
    }

    bool InstallDynVBLoadTime(
        const match::PeImageView& img,
        const DynVBConfig& cfg,
        std::uintptr_t cachedFrameCounterRva)
    {
        if (!cfg.enabled) {
            Log("[DynamicVBFrameCache] disabled in INI");
            return false;
        }
        if (g_installed.load(std::memory_order_acquire)) return true;

        const DynVBMatchResult m = FindAndVerifyDynVB(img, cachedFrameCounterRva);
        if (!m.found) {
            Log("[DynamicVBFrameCache] skipped: %s", m.failReason ? m.failReason : "match failed");
            return false;
        }

        const std::size_t patchLen = static_cast<std::size_t>(m.uploadEndRva - m.uploadSiteRva);
        if (patchLen < 15u || patchLen > 127u || patchLen != m.expectedBlockLen) {
            Log("[DynamicVBFrameCache] unexpected upload block length (%zu); skipped", patchLen);
            return false;
        }

        const auto base = reinterpret_cast<std::uintptr_t>(img.imageBase);
        const std::uintptr_t siteAddr = base + m.uploadSiteRva;
        std::uint8_t* stub = hook::GlobalPool().WriteAbsJumpStub(
            siteAddr, reinterpret_cast<const void*>(&Hook_UploadDynamicVB));
        if (!stub) {
            Log("[DynamicVBFrameCache] trampoline allocation failed");
            return false;
        }

        const std::intptr_t rel =
            reinterpret_cast<std::intptr_t>(stub) - static_cast<std::intptr_t>(siteAddr + 13u);
        if (rel < INT32_MIN || rel > INT32_MAX) {
            Log("[DynamicVBFrameCache] stub out of rel32 range");
            return false;
        }

        g_cfg = cfg;
        g_cache.Reset();
        g_host.mapDynVB = reinterpret_cast<DynVBHostCallbacks::MapDynVBFn>(base + m.mapDynVBRva);
        g_host.unmapDynVB = reinterpret_cast<DynVBHostCallbacks::UnmapDynVBFn>(base + m.unmapDynVBRva);
        g_host.lockShape = reinterpret_cast<DynVBHostCallbacks::LockShapeFn>(base + m.shapeLockRva);
        g_host.unlockShape = reinterpret_cast<DynVBHostCallbacks::UnlockShapeFn>(base + m.shapeUnlockRva);
        g_host.renderer = reinterpret_cast<void*>(base + m.rendererRva);
        g_host.frameCounter = reinterpret_cast<const std::uint32_t*>(base + m.frameCounterRva);
        g_host.curBufIdx = reinterpret_cast<const std::uint32_t*>(base + m.curBufIdxRva);
        g_host.curBufOffset = reinterpret_cast<const std::uint32_t*>(base + m.curBufOffsetRva);
        g_host.dataSizeOffset = m.dataSizeOffset;
        g_enabled.store(true, std::memory_order_release);

        std::uint8_t patch[128];
        std::memset(patch, 0x90, patchLen);
        // mov rcx, r13 (3B)
        patch[0] = 0x49;
        patch[1] = 0x8B;
        patch[2] = 0xCD;
        // lea rdx, [rsp + stackOutOffset] (5B)
        patch[3] = 0x48;
        patch[4] = 0x8D;
        patch[5] = 0x54;
        patch[6] = 0x24;
        patch[7] = m.stackOutOffset;
        // call stub (5B)
        const auto rel32 = static_cast<std::int32_t>(rel);
        patch[8] = 0xE8;
        std::memcpy(patch + 9, &rel32, sizeof(rel32));
        // jmp short uploadEnd (2B)
        patch[13] = 0xEB;
        patch[14] = static_cast<std::uint8_t>(patchLen - 15u);

        // Re-verify ALL 80/81 bytes of the live block before patching during single-threaded load.
        if (!hook::PatchInlineBytes(
                "DynamicVBFrameCache", siteAddr, m.expectedBlock, m.expectedBlockLen, patch, patchLen)) {
            return false;
        }

        g_installed.store(true, std::memory_order_release);
        Log("[DynamicVBFrameCache] installed at +0x%llX (%zuB, map=+0x%llX, unmap=+0x%llX, lock=+0x%llX, unlock=+0x%llX, frame=+0x%llX, curIdx=+0x%llX)",
            static_cast<unsigned long long>(m.uploadSiteRva),
            patchLen,
            static_cast<unsigned long long>(m.mapDynVBRva),
            static_cast<unsigned long long>(m.unmapDynVBRva),
            static_cast<unsigned long long>(m.shapeLockRva),
            static_cast<unsigned long long>(m.shapeUnlockRva),
            static_cast<unsigned long long>(m.frameCounterRva),
            static_cast<unsigned long long>(m.curBufIdxRva));
        return true;
    }

    void InvalidateDynVBCache() noexcept
    {
        g_cache.Invalidate();
    }

    void LogDynVBSummary(const char* phase)
    {
        if (!g_installed.load(std::memory_order_acquire)) return;
        const DynVBStats s = g_cache.SnapshotStats();
        const double pct = s.calls ? (100.0 * static_cast<double>(s.hits) / static_cast<double>(s.calls)) : 0.0;
        const double mbSaved = static_cast<double>(s.bytesSaved) / (1024.0 * 1024.0);
        Log("[DynamicVBFrameCache:%s] calls=%llu hits=%llu (%.1f%%) misses=%llu wraps=%llu bypass=%llu saved=%.1fMB | checks=%llu MISMATCHES=%llu enabled=%d",
            phase ? phase : "summary",
            static_cast<unsigned long long>(s.calls),
            static_cast<unsigned long long>(s.hits), pct,
            static_cast<unsigned long long>(s.misses),
            static_cast<unsigned long long>(s.wraps),
            static_cast<unsigned long long>(s.concurrentBypasses),
            mbSaved,
            static_cast<unsigned long long>(s.checks),
            static_cast<unsigned long long>(s.mismatches),
            g_enabled.load(std::memory_order_relaxed) ? 1 : 0);
    }
}  // namespace sco::render

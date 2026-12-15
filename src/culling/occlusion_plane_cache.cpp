#include "occlusion_plane_cache.h"

#include "../common/detour.h"
#include "../common/logger.h"
#include "../common/x64_decode.h"

#include <emmintrin.h>

#include <atomic>
#include <cstring>
#include <new>
#include <unordered_map>

namespace sco::culling
{
    namespace
    {
        // Shared BSOcclusionPlane::BuildFrustum prologue across SE 1.5.97, AE 1.6.1170, AE 1.7.104.
        constexpr std::uint8_t kOccPrologue[] = {
            0x48, 0x89, 0x5C, 0x24, 0x08,
            0x48, 0x89, 0x7C, 0x24, 0x10,
            0x55,
            0x48, 0x8B, 0xEC,
            0x48, 0x83, 0xEC, 0x70,
        };
        constexpr std::uint8_t kLeaRbxC0[] = { 0x48, 0x8D, 0x83, 0xC0, 0x00, 0x00, 0x00 };

        // Full-body normalized variants verified on SE 1.5.97, AE 1.6.1170, AE 1.7.104.
        constexpr x64::BodyVariant kOccBuildVariants[] = {
            { 0x2C4u, 0xE4F9E6300A693380ull },  // SE 1.5.97
            { 0x2C8u, 0xC80DF5FA04DB453Dull },  // AE 1.6.1170
            { 0x2DAu, 0x1E61862D49350327ull },  // AE 1.7.104
        };

        struct GlobalStats
        {
            std::atomic<std::uint64_t> calls{ 0 };
            std::atomic<std::uint64_t> hits{ 0 };
            std::atomic<std::uint64_t> misses{ 0 };
            std::atomic<std::uint64_t> dirtyMisses{ 0 };
            std::atomic<std::uint64_t> outDiffMisses{ 0 };
            std::atomic<std::uint64_t> checks{ 0 };
            std::atomic<std::uint64_t> mismatches{ 0 };
        };

        GlobalStats g_stats;
        BuildFrustumFn g_origBuildFrustum = nullptr;
        OccPlaneConfig g_cfg{};
        std::atomic<bool> g_installed{ false };
        std::atomic<bool> g_enabled{ true };

        struct OccThreadState
        {
            OccCacheEntry table[kOccCacheSize]{};
            std::uint64_t calls = 0;
            std::uint64_t hits = 0;
            std::uint64_t totalHits = 0;
            std::uint64_t misses = 0;
            std::uint64_t dirtyMisses = 0;
            std::uint64_t outDiffMisses = 0;
            std::uint64_t checks = 0;

            void Flush() noexcept
            {
                if (calls) { g_stats.calls.fetch_add(calls, std::memory_order_relaxed); calls = 0; }
                if (hits) { g_stats.hits.fetch_add(hits, std::memory_order_relaxed); hits = 0; }
                if (misses) { g_stats.misses.fetch_add(misses, std::memory_order_relaxed); misses = 0; }
                if (dirtyMisses) { g_stats.dirtyMisses.fetch_add(dirtyMisses, std::memory_order_relaxed); dirtyMisses = 0; }
                if (outDiffMisses) { g_stats.outDiffMisses.fetch_add(outDiffMisses, std::memory_order_relaxed); outDiffMisses = 0; }
                if (checks) { g_stats.checks.fetch_add(checks, std::memory_order_relaxed); checks = 0; }
            }
        };

        // Lazy heap-allocated TLS handle so idle OS threads pay 8 bytes instead of ~80 KB.
        struct OccThreadHandle
        {
            OccThreadState* state = nullptr;

            OccThreadState* GetOrCreate() noexcept
            {
                if (!state) {
                    state = new (std::nothrow) OccThreadState();
                }
                return state;
            }

            ~OccThreadHandle()
            {
                if (state) {
                    state->Flush();
                    delete state;
                    state = nullptr;
                }
            }
        };

        thread_local OccThreadHandle t_occ;

        void Hook_OccPlane_BuildFrustum(void* plane, const float* cameraPos)
        {
            OccThreadState* st = t_occ.GetOrCreate();
            if (!st || !plane || !cameraPos || !g_enabled.load(std::memory_order_relaxed)) {
                g_origBuildFrustum(plane, cameraPos);
                return;
            }

            ++st->calls;
            if ((st->calls & 0xFFFull) == 0) st->Flush();

            const bool runCheck = verify::ShouldSample(st->totalHits + 1, g_cfg.audit);
            const OccStepResult r = LookupOrBuildOccFrustum(
                st->table, plane, cameraPos, g_origBuildFrustum, runCheck);

            if (r.hit) {
                ++st->hits;
                ++st->totalHits;
                if (r.verified) ++st->checks;
                if (r.mismatch) {
                    g_stats.mismatches.fetch_add(1, std::memory_order_relaxed);
                    g_enabled.store(false, std::memory_order_relaxed);
                    Log("[OcclusionPlaneCache] MISMATCH plane=%p cam=(%.3f,%.3f,%.3f); disabling",
                        plane, cameraPos[0], cameraPos[1], cameraPos[2]);
                }
            } else {
                ++st->misses;
                if (r.dirtyMiss) ++st->dirtyMisses;
                if (r.outDiffMiss) ++st->outDiffMisses;
            }
        }
    }  // namespace

    bool FastEq52(const std::uint8_t* a, const std::uint8_t* b) noexcept
    {
        const __m128i d0 = _mm_xor_si128(_mm_loadu_si128(reinterpret_cast<const __m128i*>(a)),
                                         _mm_loadu_si128(reinterpret_cast<const __m128i*>(b)));
        const __m128i d1 = _mm_xor_si128(_mm_loadu_si128(reinterpret_cast<const __m128i*>(a + 16)),
                                         _mm_loadu_si128(reinterpret_cast<const __m128i*>(b + 16)));
        const __m128i d2 = _mm_xor_si128(_mm_loadu_si128(reinterpret_cast<const __m128i*>(a + 32)),
                                         _mm_loadu_si128(reinterpret_cast<const __m128i*>(b + 32)));
        const __m128i u = _mm_or_si128(d0, _mm_or_si128(d1, d2));
        if (_mm_movemask_epi8(_mm_cmpeq_epi8(u, _mm_setzero_si128())) != 0xFFFF) return false;
        std::uint32_t ta = 0, tb = 0;
        std::memcpy(&ta, a + 48, sizeof(ta));
        std::memcpy(&tb, b + 48, sizeof(tb));
        return ta == tb;
    }

    bool FastEq84(const std::uint8_t* a16, const std::uint8_t* a68,
                  const std::uint8_t* b16, const std::uint8_t* b68) noexcept
    {
        const __m128i d0 = _mm_xor_si128(_mm_loadu_si128(reinterpret_cast<const __m128i*>(a16)),
                                         _mm_loadu_si128(reinterpret_cast<const __m128i*>(b16)));
        const __m128i d1 = _mm_xor_si128(_mm_loadu_si128(reinterpret_cast<const __m128i*>(a68)),
                                         _mm_loadu_si128(reinterpret_cast<const __m128i*>(b68)));
        const __m128i d2 = _mm_xor_si128(_mm_loadu_si128(reinterpret_cast<const __m128i*>(a68 + 16)),
                                         _mm_loadu_si128(reinterpret_cast<const __m128i*>(b68 + 16)));
        const __m128i d3 = _mm_xor_si128(_mm_loadu_si128(reinterpret_cast<const __m128i*>(a68 + 32)),
                                         _mm_loadu_si128(reinterpret_cast<const __m128i*>(b68 + 32)));
        const __m128i d4 = _mm_xor_si128(_mm_loadu_si128(reinterpret_cast<const __m128i*>(a68 + 48)),
                                         _mm_loadu_si128(reinterpret_cast<const __m128i*>(b68 + 48)));
        const __m128i u = _mm_or_si128(_mm_or_si128(d0, d1), _mm_or_si128(_mm_or_si128(d2, d3), d4));
        if (_mm_movemask_epi8(_mm_cmpeq_epi8(u, _mm_setzero_si128())) != 0xFFFF) return false;
        std::uint32_t ma = 0, mb = 0;
        std::memcpy(&ma, a68 + 64, sizeof(ma));
        std::memcpy(&mb, b68 + 64, sizeof(mb));
        return ma == mb;
    }

    OccStepResult LookupOrBuildOccFrustum(
        OccCacheEntry (&table)[kOccCacheSize],
        void* plane,
        const float* cameraPos,
        BuildFrustumFn origBuild,
        bool runVerification) noexcept
    {
        OccStepResult res{};
        auto* p = static_cast<std::uint8_t*>(plane);
        const std::size_t idx =
            ((reinterpret_cast<std::uintptr_t>(plane) >> 8) ^
             (reinterpret_cast<std::uintptr_t>(plane) >> 17)) & (kOccCacheSize - 1);
        OccCacheEntry& e = table[idx];

        if (p[0x44] != 0) {
            res.dirtyMiss = true;
            origBuild(plane, cameraPos);
            if (p[0x44] == 0) {
                e.plane = plane;
                std::memcpy(e.camBits, cameraPos, 12);
                std::memcpy(e.cornersAndFlags, p + 0xC0, 52);
                std::memcpy(e.outA, p + 0x50, 16);
                std::memcpy(e.outB, p + 0x70, 68);
            }
            return res;
        }

        const auto* camU = reinterpret_cast<const std::uint32_t*>(cameraPos);
        if (e.plane == plane &&
            e.camBits[0] == camU[0] && e.camBits[1] == camU[1] && e.camBits[2] == camU[2] &&
            FastEq52(e.cornersAndFlags, p + 0xC0)) {
            if (FastEq84(e.outA, e.outB, p + 0x50, p + 0x70)) {
                res.hit = true;
                if (runVerification) {
                    origBuild(plane, cameraPos);
                    res.verified = true;
                    if (!FastEq84(e.outA, e.outB, p + 0x50, p + 0x70)) {
                        res.mismatch = true;
                    }
                }
                return res;
            }
            res.outDiffMiss = true;
        }

        origBuild(plane, cameraPos);
        if (p[0x44] == 0) {
            e.plane = plane;
            std::memcpy(e.camBits, cameraPos, 12);
            std::memcpy(e.cornersAndFlags, p + 0xC0, 52);
            std::memcpy(e.outA, p + 0x50, 16);
            std::memcpy(e.outB, p + 0x70, 68);
        }
        return res;
    }

    OccPlaneMatch FindAndVerifyOccPlane(const match::PeImageView& img)
    {
        OccPlaneMatch res{};
        if (!img.text.data || img.pdata.empty()) {
            res.failReason = "missing .text or .pdata";
            return res;
        }

        std::uintptr_t foundFn = 0;
        std::uintptr_t foundPlaneSet = 0;
        int matches = 0;

        std::size_t pos = 0;
        while (pos < img.text.size) {
            const std::size_t off = match::FindBytes(
                img.text.data, img.text.size, pos, img.text.size, kOccPrologue, sizeof(kOccPrologue));
            if (off == match::kNotFound) break;
            pos = off + 1;

            const std::uintptr_t fnRva = img.text.rva + off;
            std::size_t fnLen = 0;
            const std::uint8_t* fn = match::GetCheckedFunctionSpan(img, fnRva, fnLen);
            if (!fn || !x64::VerifyNormalizedBody(fn, fnLen, kOccBuildVariants)) continue;

            if (match::FindBytes(fn, fnLen, 0, 0x50, kLeaRbxC0, sizeof(kLeaRbxC0)) == match::kNotFound) {
                continue;
            }

            const auto calls = match::CollectDirectCalls(
                fn, fnRva, fnLen, img.text.rva, img.text.size, &img.pdata);
            std::unordered_map<std::uintptr_t, int> counts;
            for (const auto& c : calls) ++counts[c.targetRva];

            std::uintptr_t topCallee = 0;
            int topCount = 0;
            for (const auto& kv : counts) {
                if (kv.second > topCount) {
                    topCount = kv.second;
                    topCallee = kv.first;
                }
            }
            if (topCount < 8) continue;

            foundFn = fnRva;
            foundPlaneSet = topCallee;
            ++matches;
        }

        if (matches != 1 || foundFn == 0) {
            res.failReason = "failed to uniquely locate BSOcclusionPlane::BuildFrustum";
            return res;
        }

        auto sites = match::FindCallSitesTo(img, foundFn);
        if (sites.size() < 2) {
            res.failReason = "unexpected BSOcclusionPlane::BuildFrustum caller count";
            return res;
        }

        res.found = true;
        res.buildFrustumRva = foundFn;
        res.niPlaneSetRva = foundPlaneSet;
        res.callSiteRvas = std::move(sites);
        return res;
    }

    bool InstallOccPlane(const match::PeImageView& img, const OccPlaneConfig& cfg)
    {
        if (!cfg.enabled) {
            Log("[OcclusionPlaneCache] disabled in INI");
            return false;
        }
        if (g_installed.load(std::memory_order_acquire)) return true;

        const OccPlaneMatch m = FindAndVerifyOccPlane(img);
        if (!m.found) {
            Log("[OcclusionPlaneCache] skipped: %s", m.failReason ? m.failReason : "match failed");
            return false;
        }

        const auto base = reinterpret_cast<std::uintptr_t>(img.imageBase);
        g_cfg = cfg;
        g_origBuildFrustum = reinterpret_cast<BuildFrustumFn>(base + m.buildFrustumRva);
        g_enabled.store(true, std::memory_order_release);

        std::uint8_t* stub = hook::GlobalPool().WriteAbsJumpStub(
            base + m.buildFrustumRva, reinterpret_cast<const void*>(&Hook_OccPlane_BuildFrustum));
        if (!stub) {
            Log("[OcclusionPlaneCache] trampoline allocation failed");
            return false;
        }

        std::size_t installed = 0;
        for (const std::uintptr_t siteRva : m.callSiteRvas) {
            if (hook::PatchDirectCallSiteWithStub(
                    "BSOcclusionPlane::BuildFrustum", base + siteRva, base + m.buildFrustumRva, stub)) {
                ++installed;
            }
        }
        if (installed == 0) {
            Log("[OcclusionPlaneCache] no call sites patched; skipping");
            return false;
        }

        g_installed.store(true, std::memory_order_release);
        Log("[OcclusionPlaneCache] installed on %zu / %zu call sites (fn=+0x%llX, NiPlane::Set=+0x%llX, slots=%zu)",
            installed, m.callSiteRvas.size(),
            static_cast<unsigned long long>(m.buildFrustumRva),
            static_cast<unsigned long long>(m.niPlaneSetRva),
            kOccCacheSize);
        return true;
    }

    void FlushOccPlaneThreadStats()
    {
        if (t_occ.state) {
            t_occ.state->Flush();
        }
    }

    void LogOccPlaneSummary(const char* phase)
    {
        if (!g_installed.load(std::memory_order_acquire)) return;
        const auto calls = g_stats.calls.load(std::memory_order_relaxed);
        const auto hits = g_stats.hits.load(std::memory_order_relaxed);
        const auto misses = g_stats.misses.load(std::memory_order_relaxed);
        const auto dirty = g_stats.dirtyMisses.load(std::memory_order_relaxed);
        const auto outD = g_stats.outDiffMisses.load(std::memory_order_relaxed);
        const auto checks = g_stats.checks.load(std::memory_order_relaxed);
        const auto mis = g_stats.mismatches.load(std::memory_order_relaxed);
        const double pct = calls ? (100.0 * static_cast<double>(hits) / static_cast<double>(calls)) : 0.0;
        Log("[OcclusionPlaneCache:%s] calls=%llu hits=%llu (%.1f%%) misses=%llu (dirty=%llu outDiff=%llu) | checks=%llu MISMATCHES=%llu enabled=%d",
            phase ? phase : "summary",
            static_cast<unsigned long long>(calls),
            static_cast<unsigned long long>(hits),
            pct,
            static_cast<unsigned long long>(misses),
            static_cast<unsigned long long>(dirty),
            static_cast<unsigned long long>(outD),
            static_cast<unsigned long long>(checks),
            static_cast<unsigned long long>(mis),
            g_enabled.load(std::memory_order_relaxed) ? 1 : 0);
    }
}  // namespace sco::culling

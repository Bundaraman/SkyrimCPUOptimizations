#include "shader_lookup_cache.h"

#include "../common/detour.h"
#include "../common/logger.h"
#include "../common/x64_decode.h"

#include <atomic>
#include <cstring>
#include <new>

namespace sco::shaders
{
    namespace
    {
        using SetShaderFn = std::uint8_t (*)(void* self, std::uint32_t vsId, std::uint32_t psId, std::uint8_t skipPS);
        using SetStageFn = void (*)(void* shadowState, void* shader);

        // Shared BSShader::SetShader prologue across SE 1.5.97, AE 1.6.1170, AE 1.7.104.
        constexpr std::uint8_t kSetShaderPrologue[] = {
            0x48, 0x89, 0x5C, 0x24, 0x08,
            0x48, 0x89, 0x6C, 0x24, 0x10,
            0x48, 0x89, 0x74, 0x24, 0x18,
            0x48, 0x89, 0x7C, 0x24, 0x20,
            0x41, 0x56,
            0x48, 0x83, 0xEC, 0x20,
        };

        // Full-body normalized variants (masks only E8 rel32 and [rip+disp32] globals so
        // third-party SetVS/SetPS call redirects stay valid while any mid-body edit fails closed).
        constexpr x64::BodyVariant kSetShaderVariantSE = { 0x108u, 0x4D3904EAA8825FD3ull };
        constexpr x64::BodyVariant kSetShaderVariantAE = { 0x111u, 0x70C27DB0BF087C2Eull };

        struct GlobalStats
        {
            std::atomic<std::uint64_t> calls{ 0 };
            std::atomic<std::uint64_t> vsHits{ 0 };
            std::atomic<std::uint64_t> vsMisses{ 0 };
            std::atomic<std::uint64_t> psHits{ 0 };
            std::atomic<std::uint64_t> psMisses{ 0 };
            std::atomic<std::uint64_t> notFound{ 0 };
            std::atomic<std::uint64_t> checks{ 0 };
            std::atomic<std::uint64_t> mismatches{ 0 };
        };

        GlobalStats g_stats;
        SetShaderFn g_origSetShader = nullptr;
        SetStageFn g_setVS = nullptr;
        SetStageFn g_setPS = nullptr;
        SetStageFn g_setPSNull = nullptr;
        void* g_shadowState = nullptr;
        Config g_cfg{};
        std::atomic<bool> g_installed{ false };
        std::atomic<bool> g_enabled{ true };

        struct ShaderThreadState
        {
            ShaderCacheSlot mruVS{};
            ShaderCacheSlot mruPS{};
            ShaderCacheSet vsSets[kShaderSets]{};
            ShaderCacheSet psSets[kShaderSets]{};
            std::uint64_t calls = 0;
            std::uint64_t vsHits = 0;
            std::uint64_t vsMisses = 0;
            std::uint64_t psHits = 0;
            std::uint64_t psMisses = 0;
            std::uint64_t notFound = 0;
            std::uint64_t checks = 0;

            void Flush() noexcept
            {
                if (calls) { g_stats.calls.fetch_add(calls, std::memory_order_relaxed); calls = 0; }
                if (vsHits) { g_stats.vsHits.fetch_add(vsHits, std::memory_order_relaxed); vsHits = 0; }
                if (vsMisses) { g_stats.vsMisses.fetch_add(vsMisses, std::memory_order_relaxed); vsMisses = 0; }
                if (psHits) { g_stats.psHits.fetch_add(psHits, std::memory_order_relaxed); psHits = 0; }
                if (psMisses) { g_stats.psMisses.fetch_add(psMisses, std::memory_order_relaxed); psMisses = 0; }
                if (notFound) { g_stats.notFound.fetch_add(notFound, std::memory_order_relaxed); notFound = 0; }
                if (checks) { g_stats.checks.fetch_add(checks, std::memory_order_relaxed); checks = 0; }
            }
        };

        // Lazy heap-allocated TLS handle so idle OS threads pay 8 bytes instead of ~350 KB.
        struct ShaderThreadHandle
        {
            ShaderThreadState* state = nullptr;

            ShaderThreadState* GetOrCreate() noexcept
            {
                if (!state) {
                    state = new (std::nothrow) ShaderThreadState();
                }
                return state;
            }

            ~ShaderThreadHandle()
            {
                if (state) {
                    state->Flush();
                    delete state;
                    state = nullptr;
                }
            }
        };

        thread_local ShaderThreadHandle t_shader;

        inline bool SlotMatches(
            const ShaderCacheSlot& e,
            void* self,
            std::uint32_t id,
            ShaderBucket* table,
            ShaderBucket* sentinel,
            std::uint32_t cap,
            std::uint32_t freeCount) noexcept
        {
            return e.shader == self &&
                   e.id == id &&
                   e.table == table &&
                   e.sentinel == sentinel &&
                   e.cap == cap &&
                   e.freeCount == freeCount &&
                   e.bucket != nullptr &&
                   e.bucket->next != nullptr &&
                   e.bucket->value == e.value &&
                   e.value != nullptr &&
                   *reinterpret_cast<const std::uint32_t*>(e.value) == id;
        }

        // Searches backwards up to 32 bytes before a call site for `lea rcx, [rip + disp32]` (48 8D 0D).
        // SE 1.5.97 shares one hoisted `lea rcx, shadowState` across both SetPS and SetPS(null) branches.
        std::uintptr_t FindPrecedingLeaRcxRip(
            const std::uint8_t* fn, std::uintptr_t fnRva, std::size_t callOffset) noexcept
        {
            const std::size_t minOff = (callOffset > 32u) ? (callOffset - 32u) : 0u;
            for (std::size_t i = callOffset; i >= minOff + 7u; --i) {
                const std::size_t p = i - 7u;
                if (fn[p] == 0x48 && fn[p + 1] == 0x8D && fn[p + 2] == 0x0D) {
                    return match::DecodeRel32(fnRva + p + 7u, fn + p + 3u);
                }
            }
            return 0;
        }

        std::uint8_t Hook_BSShader_SetShader(void* self, std::uint32_t vsId, std::uint32_t psId, std::uint8_t skipPS)
        {
            ShaderThreadState* st = t_shader.GetOrCreate();
            if (!st || !self || !g_enabled.load(std::memory_order_relaxed)) {
                return g_origSetShader(self, vsId, psId, skipPS);
            }

            ++st->calls;
            if ((st->calls & 0xFFFull) == 0) st->Flush();

            const std::uint64_t nextVsHit = st->vsHits + g_stats.vsHits.load(std::memory_order_relaxed) + 1;
            const auto vsRes = LookupShaderStageCached(
                self, 0x34, 0x40, 0x50, vsId, st->mruVS, st->vsSets,
                verify::ShouldSample(nextVsHit, g_cfg.audit));
            if (vsRes.cacheHit) {
                ++st->vsHits;
                if (vsRes.verified) ++st->checks;
                if (vsRes.mismatch) {
                    g_stats.mismatches.fetch_add(1, std::memory_order_relaxed);
                    g_enabled.store(false, std::memory_order_relaxed);
                    Log("[ShaderLookupCache] VS MISMATCH self=%p id=0x%X; disabling", self, vsId);
                }
            } else {
                ++st->vsMisses;
            }
            if (!vsRes.value) {
                ++st->notFound;
                return 0;
            }

            void* ps = nullptr;
            if (!skipPS) {
                const std::uint64_t nextPsHit = st->psHits + g_stats.psHits.load(std::memory_order_relaxed) + 1;
                const auto psRes = LookupShaderStageCached(
                    self, 0x64, 0x70, 0x80, psId, st->mruPS, st->psSets,
                    verify::ShouldSample(nextPsHit, g_cfg.audit));
                if (psRes.cacheHit) {
                    ++st->psHits;
                    if (psRes.verified) ++st->checks;
                    if (psRes.mismatch) {
                        g_stats.mismatches.fetch_add(1, std::memory_order_relaxed);
                        g_enabled.store(false, std::memory_order_relaxed);
                        Log("[ShaderLookupCache] PS MISMATCH self=%p id=0x%X; disabling", self, psId);
                    }
                } else {
                    ++st->psMisses;
                }
                ps = psRes.value;
                if (!ps) {
                    ++st->notFound;
                    return 0;
                }
            }

            g_setVS(g_shadowState, vsRes.value);
            if (skipPS) {
                g_setPSNull(g_shadowState, nullptr);
            } else {
                g_setPS(g_shadowState, ps);
            }
            return 1;
        }
    }  // namespace

    void* WalkShaderMap(
        const std::uint8_t* s,
        std::size_t capOff,
        std::size_t sentOff,
        std::size_t tblOff,
        std::uint32_t id,
        ShaderBucket*& outBucket) noexcept
    {
        auto* table = *reinterpret_cast<ShaderBucket* const*>(s + tblOff);
        if (!table) return nullptr;
        const std::uint32_t cap = *reinterpret_cast<const std::uint32_t*>(s + capOff);
        if (cap == 0) return nullptr;
        auto* sentinel = *reinterpret_cast<ShaderBucket* const*>(s + sentOff);
        auto* b = table + ((cap - 1u) & id);
        if (b->next == nullptr) return nullptr;
        do {
            if (*reinterpret_cast<const std::uint32_t*>(b->value) == id) {
                outBucket = b;
                return b->value;
            }
            b = b->next;
        } while (b != sentinel);
        return nullptr;
    }

    ShaderLookupOutcome LookupShaderStageCached(
        void* self,
        std::size_t capOff,
        std::size_t sentOff,
        std::size_t tblOff,
        std::uint32_t id,
        ShaderCacheSlot& mru,
        ShaderCacheSet (&sets)[kShaderSets],
        bool runVerification) noexcept
    {
        ShaderLookupOutcome out{};
        const auto* s = static_cast<const std::uint8_t*>(self);
        auto* table = *reinterpret_cast<ShaderBucket* const*>(s + tblOff);
        if (!table) return out;
        const std::uint32_t cap = *reinterpret_cast<const std::uint32_t*>(s + capOff);
        if (cap == 0) return out;
        const std::uint32_t freeCount = *reinterpret_cast<const std::uint32_t*>(s + capOff + 4u);
        auto* sentinel = *reinterpret_cast<ShaderBucket* const*>(s + sentOff);

        auto handleHit = [&](void* cachedVal) -> ShaderLookupOutcome {
            out.cacheHit = true;
            out.value = cachedVal;
            if (runVerification) {
                ShaderBucket* vb = nullptr;
                void* expected = WalkShaderMap(s, capOff, sentOff, tblOff, id, vb);
                out.verified = true;
                if (expected != cachedVal) {
                    out.mismatch = true;
                    out.value = expected;
                }
            }
            return out;
        };

        if (SlotMatches(mru, self, id, table, sentinel, cap, freeCount)) {
            return handleHit(mru.value);
        }

        std::uint32_t h = id ^ (id >> 16);
        h *= 0x7FEB352Du;
        h ^= (h >> 15) ^ static_cast<std::uint32_t>(reinterpret_cast<std::uintptr_t>(self) >> 4);
        ShaderCacheSet& set = sets[h & (kShaderSets - 1)];

        if (SlotMatches(set.way[0], self, id, table, sentinel, cap, freeCount)) {
            set.lru = 1;
            mru = set.way[0];
            return handleHit(set.way[0].value);
        }
        if (SlotMatches(set.way[1], self, id, table, sentinel, cap, freeCount)) {
            set.lru = 0;
            mru = set.way[1];
            return handleHit(set.way[1].value);
        }

        ShaderBucket* foundBucket = nullptr;
        void* val = WalkShaderMap(s, capOff, sentOff, tblOff, id, foundBucket);
        if (val) {
            ShaderCacheSlot& dst = set.way[set.lru & 1];
            set.lru ^= 1;
            dst.shader = self;
            dst.table = table;
            dst.sentinel = sentinel;
            dst.bucket = foundBucket;
            dst.value = val;
            dst.id = id;
            dst.cap = cap;
            dst.freeCount = freeCount;
            mru = dst;
        }
        out.value = val;
        return out;
    }

    MatchResult FindAndVerify(const match::PeImageView& img)
    {
        MatchResult res{};
        if (!img.text.data || img.pdata.empty()) {
            res.failReason = "missing .text or .pdata";
            return res;
        }

        static constexpr std::uint8_t kMovRcx50[] = { 0x48, 0x8B, 0x49, 0x50 };

        MatchResult best{};
        int matches = 0;
        std::size_t pos = 0;
        while (pos < img.text.size) {
            const std::size_t off = match::FindBytes(
                img.text.data, img.text.size, pos, img.text.size,
                kSetShaderPrologue, sizeof(kSetShaderPrologue));
            if (off == match::kNotFound) break;
            pos = off + 1;

            const std::uintptr_t fnRva = img.text.rva + off;
            std::size_t fnLen = 0;
            const std::uint8_t* fn = match::GetCheckedFunctionSpan(img, fnRva, fnLen);
            if (!fn) continue;

            std::uint64_t bodyHash = 0;
            if (!x64::ComputeNormalizedBodyHash(fn, fnLen, bodyHash)) continue;
            const bool isSE = (fnLen == kSetShaderVariantSE.length && bodyHash == kSetShaderVariantSE.normHash);
            const bool isAE = (fnLen == kSetShaderVariantAE.length && bodyHash == kSetShaderVariantAE.normHash);
            if (!isSE && !isAE) continue;

            if (match::FindBytes(fn, fnLen, 0x1A, 0x38, kMovRcx50, sizeof(kMovRcx50)) == match::kNotFound) {
                continue;
            }

            // Collect exact instruction-boundary E8 calls (allowing targets redirected outside
            // .text by ENB/CS/FasterLighting when verifying live memory at kDataLoaded).
            const auto allCalls = match::CollectDirectCalls(
                fn, fnRva, fnLen, img.text.rva, img.text.size, nullptr, false);
            const std::size_t expectedCalls = isSE ? 3u : 2u;
            if (allCalls.size() != expectedCalls) continue;

            if (isSE && allCalls[1].targetRva != allCalls[2].targetRva) {
                const bool in1 = match::InRange(allCalls[1].targetRva, img.text.rva, img.text.size);
                const bool in2 = match::InRange(allCalls[2].targetRva, img.text.rva, img.text.size);
                if (in1 && in2) continue;
            }

            const std::uintptr_t ss0 = FindPrecedingLeaRcxRip(fn, fnRva, allCalls[0].offset);
            const std::uintptr_t ss1 = FindPrecedingLeaRcxRip(fn, fnRva, allCalls[1].offset);
            if (ss0 == 0 || ss0 != ss1 || !match::IsValidDataRva(img, ss0, 8u)) continue;

            auto sites = match::FindCallSitesTo(img, fnRva);
            if (sites.size() < 30u) continue;

            best.found = true;
            best.setShaderRva = fnRva;
            best.setVsCallSiteRva = allCalls[0].siteRva;
            best.setPsCallSiteRva = allCalls[1].siteRva;
            best.setPsNullCallSiteRva = isSE ? allCalls[2].siteRva : allCalls[1].siteRva;
            best.shadowStateRva = ss0;
            best.callSiteRvas = std::move(sites);
            ++matches;
        }

        if (matches != 1 || !best.found) {
            res.failReason = "failed to uniquely locate BSShader::SetShader";
            return res;
        }
        return best;
    }

    bool InstallDeferred(const match::PeImageView& img, const Config& cfg)
    {
        if (!cfg.enabled) {
            Log("[ShaderLookupCache] disabled in INI");
            return false;
        }
        if (g_installed.load(std::memory_order_acquire)) return true;

        const MatchResult m = FindAndVerify(img);
        if (!m.found) {
            Log("[ShaderLookupCache] skipped: %s", m.failReason ? m.failReason : "match failed");
            return false;
        }

        const auto base = reinterpret_cast<std::uintptr_t>(img.imageBase);
        const auto* vsSite = reinterpret_cast<const std::uint8_t*>(base + m.setVsCallSiteRva);
        const auto* psSite = reinterpret_cast<const std::uint8_t*>(base + m.setPsCallSiteRva);
        const auto* psNullSite = reinterpret_cast<const std::uint8_t*>(base + m.setPsNullCallSiteRva);
        if (vsSite[0] != 0xE8 || psSite[0] != 0xE8 || psNullSite[0] != 0xE8) {
            Log("[ShaderLookupCache] inner SetVS/SetPS sites modified; skipped safely");
            return false;
        }

        // Resolve live SetVS/SetPS targets at kDataLoaded so earlier plugins' inner hooks stay active.
        const std::uintptr_t vsTarget = match::DecodeRel32(base + m.setVsCallSiteRva + 5, vsSite + 1);
        const std::uintptr_t psTarget = match::DecodeRel32(base + m.setPsCallSiteRva + 5, psSite + 1);
        const std::uintptr_t psNullTarget = match::DecodeRel32(base + m.setPsNullCallSiteRva + 5, psNullSite + 1);

        g_cfg = cfg;
        g_origSetShader = reinterpret_cast<SetShaderFn>(base + m.setShaderRva);
        g_setVS = reinterpret_cast<SetStageFn>(vsTarget);
        g_setPS = reinterpret_cast<SetStageFn>(psTarget);
        g_setPSNull = reinterpret_cast<SetStageFn>(psNullTarget);
        g_shadowState = reinterpret_cast<void*>(base + m.shadowStateRva);
        g_enabled.store(true, std::memory_order_release);

        std::uint8_t* stub = hook::GlobalPool().WriteAbsJumpStub(
            base + m.setShaderRva, reinterpret_cast<const void*>(&Hook_BSShader_SetShader));
        if (!stub) {
            Log("[ShaderLookupCache] trampoline allocation failed");
            return false;
        }

        std::size_t installed = 0;
        for (const std::uintptr_t siteRva : m.callSiteRvas) {
            if (hook::PatchDirectCallSiteWithStub(
                    "BSShader::SetShader", base + siteRva, base + m.setShaderRva, stub)) {
                ++installed;
            }
        }
        if (installed == 0) {
            Log("[ShaderLookupCache] no call sites patched; skipping");
            return false;
        }

        g_installed.store(true, std::memory_order_release);
        Log("[ShaderLookupCache] installed on %zu / %zu call sites (fn=+0x%llX, SetVS=%p, SetPS=%p, shadowState=+0x%llX, 2-way x %zu)",
            installed, m.callSiteRvas.size(),
            static_cast<unsigned long long>(m.setShaderRva),
            reinterpret_cast<void*>(vsTarget),
            reinterpret_cast<void*>(psTarget),
            static_cast<unsigned long long>(m.shadowStateRva),
            kShaderSets);
        return true;
    }

    void FlushThreadStats()
    {
        if (t_shader.state) {
            t_shader.state->Flush();
        }
    }

    void LogSummary(const char* phase)
    {
        if (!g_installed.load(std::memory_order_acquire)) return;
        const auto calls = g_stats.calls.load(std::memory_order_relaxed);
        const auto vsH = g_stats.vsHits.load(std::memory_order_relaxed);
        const auto vsM = g_stats.vsMisses.load(std::memory_order_relaxed);
        const auto psH = g_stats.psHits.load(std::memory_order_relaxed);
        const auto psM = g_stats.psMisses.load(std::memory_order_relaxed);
        const auto nf = g_stats.notFound.load(std::memory_order_relaxed);
        const auto chk = g_stats.checks.load(std::memory_order_relaxed);
        const auto mis = g_stats.mismatches.load(std::memory_order_relaxed);
        const double vsPct = (vsH + vsM) ? (100.0 * static_cast<double>(vsH) / static_cast<double>(vsH + vsM)) : 0.0;
        const double psPct = (psH + psM) ? (100.0 * static_cast<double>(psH) / static_cast<double>(psH + psM)) : 0.0;
        Log("[ShaderLookupCache:%s] calls=%llu vsHits=%llu (%.1f%%) psHits=%llu (%.1f%%) notFound=%llu | checks=%llu MISMATCHES=%llu enabled=%d",
            phase ? phase : "summary",
            static_cast<unsigned long long>(calls),
            static_cast<unsigned long long>(vsH), vsPct,
            static_cast<unsigned long long>(psH), psPct,
            static_cast<unsigned long long>(nf),
            static_cast<unsigned long long>(chk),
            static_cast<unsigned long long>(mis),
            g_enabled.load(std::memory_order_relaxed) ? 1 : 0);
    }
}  // namespace sco::shaders

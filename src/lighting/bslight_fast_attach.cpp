#include "bslight_fast_attach.h"

#include "../common/detour.h"
#include "../common/logger.h"
#include "../common/x64_decode.h"

#include <atomic>
#include <cstring>
#include <set>
#include <unordered_map>

namespace sco::lighting
{
    namespace
    {
        using AddGeometryFn = void (*)(void* light, void* geom);

        // Exact 39-byte CanLightAffectGeom leaf function shared verbatim across SE 1.5.97, AE 1.6.1170, AE 1.7.104.
        constexpr std::uint8_t kCanAffectFull[] = {
            0x80, 0x7A, 0x61, 0x00, 0x75, 0x1E, 0x48, 0x8B,
            0x41, 0x38, 0x48, 0xA9, 0x00, 0x40, 0x00, 0x00,
            0x77, 0x0F, 0x48, 0xB9, 0x00, 0x00, 0x00, 0x00,
            0x00, 0x40, 0x00, 0x00, 0x48, 0x85, 0xC1, 0x76,
            0x03, 0x32, 0xC0, 0xC3, 0xB0, 0x01, 0xC3,
        };

        constexpr std::uint8_t kAddGeomPrologue[] = {
            0x40, 0x56, 0x57, 0x41, 0x56, 0x48, 0x83, 0xEC,
            0x30, 0x48, 0xC7, 0x44, 0x24, 0x20, 0xFE, 0xFF,
        };

        constexpr std::uint8_t kAddLightPrologue[] = {
            0x48, 0x89, 0x54, 0x24, 0x10, 0x41, 0x56, 0x48,
            0x83, 0xEC, 0x50, 0x48, 0xC7, 0x44, 0x24, 0x30,
        };

        // Full-body normalized variants verified across SE 1.5.97, AE 1.6.1170, AE 1.7.104.
        constexpr x64::BodyVariant kAddGeomVariants[] = {
            { 0x164u, 0x64CBB29D37C0A3F5ull },  // SE 1.5.97
            { 0x24Bu, 0xC8E8451214CB69E1ull },  // AE 1.6.1170 / 1.7.104
        };
        // Skyrim VR 1.4.15 BSLight::AddGeometry (+0x1362C60). Proven = the SE 1.5.97 body with only BSGeometry
        // shaderProperty 0x128 -> 0x168 and one TLS field immediate 0x2A08 -> 0x2A10 (the init-guard epoch the
        // replacement never touches): with those two rewritten the body hashes to exactly 64CBB29D37C0A3F5, and
        // that pair was the single solution in a 2^48 search of both TLS immediates. AddLight and the
        // CanLightAffectGeom leaf are byte-identical to SE. On Community Shaders VR installs the CanLightAffectGeom
        // call inside AddGeometry is redirected, so AddGeometry is no longer a caller of the leaf -> no match.
        constexpr x64::BodyVariant kAddGeomVariantsVR[] = {
            { 0x164u, 0x090DBD0F36E179EDull },  // VR 1.4.15
        };
        constexpr x64::BodyVariant kAddLightVariants[] = {
            { 0x16Cu, 0x2DEEDD29F152301Dull },  // SE 1.5.97
            { 0x162u, 0x683AC68E682718FAull },  // AE 1.6.1170 / 1.7.104
        };

        struct Stats
        {
            std::atomic<std::uint64_t> calls{ 0 };
            std::atomic<std::uint64_t> noProp{ 0 };
            std::atomic<std::uint64_t> markerNonNull{ 0 };
            std::atomic<std::uint64_t> misses{ 0 };
            std::atomic<std::uint64_t> cannotAffect{ 0 };
            std::atomic<std::uint64_t> fastHits{ 0 };
            std::atomic<std::uint64_t> fastNoop{ 0 };
            std::atomic<std::uint64_t> fastSameSlot{ 0 };
            std::atomic<std::uint64_t> fastRotate{ 0 };
            std::atomic<std::uint64_t> fallbackDup{ 0 };
            std::atomic<std::uint64_t> checks{ 0 };
            std::atomic<std::uint64_t> checkSteps{ 0 };
            std::atomic<std::uint64_t> checkMaxSteps{ 0 };
            std::atomic<std::uint64_t> mismatches{ 0 };
        };

        AddGeometryFn g_origAddGeometry = nullptr;
        std::size_t g_geomShaderPropOff = 0x128;
        CanAffectFn g_canAffect = nullptr;
        AddLightFn g_origAddLight = nullptr;
        Config g_cfg{};
        Stats g_stats{};
        std::atomic<bool> g_installed{ false };
        std::atomic<bool> g_enabled{ true };

        void UpdateMaxAtomic(std::atomic<std::uint64_t>& target, std::uint64_t val) noexcept
        {
            std::uint64_t cur = target.load(std::memory_order_relaxed);
            while (val > cur && !target.compare_exchange_weak(cur, val, std::memory_order_relaxed)) {}
        }

        void Hook_BSLight_AddGeometry(void* light, void* geom)
        {
            g_stats.calls.fetch_add(1, std::memory_order_relaxed);
            if (!light || !geom || !g_enabled.load(std::memory_order_relaxed)) {
                g_origAddGeometry(light, geom);
                return;
            }

            const std::uint64_t nextHit = g_stats.fastHits.load(std::memory_order_relaxed) + 1;
            const bool runCheck = verify::ShouldSample(nextHit, g_cfg.audit);
            const LightAttachOutcome res = TryFastAttachLight(
                light, geom, g_canAffect, g_origAddLight, runCheck, g_geomShaderPropOff);

            if (res.verified) {
                g_stats.checks.fetch_add(1, std::memory_order_relaxed);
                g_stats.checkSteps.fetch_add(res.verifySteps, std::memory_order_relaxed);
                UpdateMaxAtomic(g_stats.checkMaxSteps, res.verifySteps);
            }

            switch (res.kind) {
                case LightAttachOutcome::Kind::NoProp:
                    g_stats.noProp.fetch_add(1, std::memory_order_relaxed);
                    return;
                case LightAttachOutcome::Kind::MarkerNonNull:
                    g_stats.markerNonNull.fetch_add(1, std::memory_order_relaxed);
                    g_origAddGeometry(light, geom);
                    return;
                case LightAttachOutcome::Kind::Miss:
                    g_stats.misses.fetch_add(1, std::memory_order_relaxed);
                    g_origAddGeometry(light, geom);
                    return;
                case LightAttachOutcome::Kind::CannotAffect:
                    g_stats.cannotAffect.fetch_add(1, std::memory_order_relaxed);
                    return;
                case LightAttachOutcome::Kind::FastNoop:
                    g_stats.fastHits.fetch_add(1, std::memory_order_relaxed);
                    g_stats.fastNoop.fetch_add(1, std::memory_order_relaxed);
                    return;
                case LightAttachOutcome::Kind::FastSameSlot:
                    g_stats.fastHits.fetch_add(1, std::memory_order_relaxed);
                    g_stats.fastSameSlot.fetch_add(1, std::memory_order_relaxed);
                    return;
                case LightAttachOutcome::Kind::FastRotate:
                    g_stats.fastHits.fetch_add(1, std::memory_order_relaxed);
                    g_stats.fastRotate.fetch_add(1, std::memory_order_relaxed);
                    return;
                case LightAttachOutcome::Kind::FallbackDup:
                    g_stats.fastHits.fetch_add(1, std::memory_order_relaxed);
                    g_stats.fallbackDup.fetch_add(1, std::memory_order_relaxed);
                    return;
                case LightAttachOutcome::Kind::Mismatch:
                    g_stats.mismatches.fetch_add(1, std::memory_order_relaxed);
                    g_enabled.store(false, std::memory_order_relaxed);
                    Log("[BSLightFastAttach] MISMATCH light=%p geom=%p walkSteps=%llu; disabling",
                        light, geom, static_cast<unsigned long long>(res.verifySteps));
                    g_origAddGeometry(light, geom);
                    return;
            }
        }
    }  // namespace

    bool VerifyInLinkedList(void* light, void* geom, std::uint64_t& stepsOut) noexcept
    {
        struct ListNode
        {
            ListNode* next;
            ListNode* prev;
            void* geom;
        };
        const auto* node = *reinterpret_cast<ListNode* const*>(static_cast<const std::uint8_t*>(light) + 0x18);
        std::uint64_t steps = 0;
        while (node) {
            ++steps;
            if (node->geom == geom) {
                stepsOut = steps;
                return true;
            }
            node = node->next;
        }
        stepsOut = steps;
        return false;
    }

    LightAttachOutcome TryFastAttachLight(
        void* light,
        void* geom,
        CanAffectFn canAffect,
        AddLightFn fallbackAddLight,
        bool runVerification,
        std::size_t geomShaderPropOffset) noexcept
    {
        LightAttachOutcome out{};
        auto* geomBytes = static_cast<std::uint8_t*>(geom);
        void* shaderProp = *reinterpret_cast<void**>(geomBytes + geomShaderPropOffset);
        if (!shaderProp) {
            out.kind = LightAttachOutcome::Kind::NoProp;
            return out;
        }
        void* lightData = *reinterpret_cast<void**>(static_cast<std::uint8_t*>(shaderProp) + 0x70);
        if (!lightData) {
            out.kind = LightAttachOutcome::Kind::NoProp;
            return out;
        }

        void* marker = *reinterpret_cast<void**>(static_cast<std::uint8_t*>(light) + 0x68);
        if (marker != nullptr) {
            out.kind = LightAttachOutcome::Kind::MarkerNonNull;
            return out;
        }

        auto* ldBytes = static_cast<std::uint8_t*>(lightData);
        auto* arr = *reinterpret_cast<void***>(ldBytes);
        const std::uint32_t count = *reinterpret_cast<std::uint32_t*>(ldBytes + 0x10);
        std::uint32_t foundIdx = 0xFFFFFFFFu;
        if (arr && count > 0) {
            for (std::uint32_t i = 0; i < count; ++i) {
                if (arr[i] == light) {
                    foundIdx = i;
                    break;
                }
            }
        }
        if (foundIdx == 0xFFFFFFFFu) {
            out.kind = LightAttachOutcome::Kind::Miss;
            return out;
        }
        if (canAffect(shaderProp, light) == 0) {
            out.kind = LightAttachOutcome::Kind::CannotAffect;
            return out;
        }

        if (runVerification) {
            out.verified = true;
            if (!VerifyInLinkedList(light, geom, out.verifySteps)) {
                out.kind = LightAttachOutcome::Kind::Mismatch;
                return out;
            }
        }

        const std::int32_t activeIdx = *reinterpret_cast<std::int32_t*>(ldBytes + 0x18);
        if (activeIdx == -1) {
            out.kind = LightAttachOutcome::Kind::FastNoop;
            return out;
        }

        const auto uActive = static_cast<std::uint32_t>(activeIdx);
        if (foundIdx == uActive) {
            *reinterpret_cast<std::int32_t*>(ldBytes + 0x18) = activeIdx + 1;
            out.kind = LightAttachOutcome::Kind::FastSameSlot;
            return out;
        }
        if (foundIdx > uActive && uActive < count) {
            std::memmove(
                &arr[uActive + 1],
                &arr[uActive],
                static_cast<std::size_t>(foundIdx - uActive) * sizeof(void*));
            arr[uActive] = light;
            *reinterpret_cast<std::int32_t*>(ldBytes + 0x18) = activeIdx + 1;
            out.kind = LightAttachOutcome::Kind::FastRotate;
            return out;
        }

        fallbackAddLight(lightData, light, geomBytes + 0xE4);
        out.kind = LightAttachOutcome::Kind::FallbackDup;
        return out;
    }

    MatchResult FindAndVerify(const match::PeImageView& img)
    {
        MatchResult res{};
        if (!img.text.data || img.pdata.empty()) {
            res.failReason = "missing .text or .pdata";
            return res;
        }

        // 1. Locate exact 39-byte CanLightAffectGeom leaf in .text.
        const std::size_t caOff = match::FindBytes(
            img.text.data, img.text.size, 0, img.text.size, kCanAffectFull, sizeof(kCanAffectFull));
        if (caOff == match::kNotFound) {
            res.failReason = "CanLightAffectGeom signature not found";
            return res;
        }
        if (match::FindBytes(img.text.data, img.text.size, caOff + 1, img.text.size, kCanAffectFull, sizeof(kCanAffectFull)) != match::kNotFound) {
            res.failReason = "CanLightAffectGeom signature ambiguous";
            return res;
        }
        const std::uintptr_t canAffectRva = img.text.rva + caOff;

        // 2. Find unique caller matching full BSLight::AddGeometry body and calling verified BSLightData::AddLight twice.
        const auto caCallers = match::FindCallSitesTo(img, canAffectRva);
        std::set<std::uintptr_t> callerFns;
        for (const std::uintptr_t site : caCallers) {
            if (const auto* rng = pe::FindRuntimeFunction(img.pdata, site)) {
                callerFns.insert(rng->beginRva);
            }
        }

        std::uintptr_t addGeomRva = 0;
        std::uintptr_t addLightRva = 0;
        int matches = 0;

        for (const std::uintptr_t fnRva : callerFns) {
            std::size_t fnLen = 0;
            const std::uint8_t* fn = match::GetCheckedFunctionSpan(img, fnRva, fnLen);
            if (!fn) continue;
            bool isVR = false;
            if (!x64::VerifyNormalizedBody(fn, fnLen, kAddGeomVariants)) {
                if (!x64::VerifyNormalizedBody(fn, fnLen, kAddGeomVariantsVR)) continue;
                isVR = true;
            }
            if (std::memcmp(fn, kAddGeomPrologue, sizeof(kAddGeomPrologue)) != 0) continue;

            const auto calls = match::CollectDirectCalls(
                fn, fnRva, fnLen, img.text.rva, img.text.size, &img.pdata);
            std::unordered_map<std::uintptr_t, int> counts;
            for (const auto& c : calls) ++counts[c.targetRva];

            std::uintptr_t foundAL = 0;
            for (const auto& kv : counts) {
                if (kv.second != 2) continue;
                std::size_t alLen = 0;
                const std::uint8_t* alFn = match::GetCheckedFunctionSpan(img, kv.first, alLen);
                if (!alFn || !x64::VerifyNormalizedBody(alFn, alLen, kAddLightVariants)) continue;
                if (std::memcmp(alFn, kAddLightPrologue, sizeof(kAddLightPrologue)) == 0) {
                    foundAL = kv.first;
                    break;
                }
            }
            if (foundAL != 0) {
                addGeomRva = fnRva;
                addLightRva = foundAL;
                res.vrLayout = isVR;
                ++matches;
            }
        }

        if (matches != 1 || addGeomRva == 0 || addLightRva == 0) {
            res.failReason = "failed to uniquely resolve BSLight::AddGeometry / BSLightData::AddLight";
            return res;
        }

        auto sites = match::FindCallSitesTo(img, addGeomRva);
        if (sites.size() < 4) {
            res.failReason = "unexpected BSLight::AddGeometry call site count";
            return res;
        }

        res.found = true;
        res.addGeometryRva = addGeomRva;
        res.canAffectRva = canAffectRva;
        res.addLightRva = addLightRva;
        res.callSiteRvas = std::move(sites);
        return res;
    }

    bool Install(const match::PeImageView& img, const Config& cfg)
    {
        if (!cfg.enabled) {
            Log("[BSLightFastAttach] disabled in INI");
            return false;
        }
        if (g_installed.load(std::memory_order_acquire)) return true;

        const MatchResult m = FindAndVerify(img);
        if (!m.found) {
            Log("[BSLightFastAttach] skipped: %s", m.failReason ? m.failReason : "match failed");
            return false;
        }

        const auto base = reinterpret_cast<std::uintptr_t>(img.imageBase);
        g_cfg = cfg;
        g_origAddGeometry = reinterpret_cast<AddGeometryFn>(base + m.addGeometryRva);
        g_canAffect = reinterpret_cast<CanAffectFn>(base + m.canAffectRva);
        g_origAddLight = reinterpret_cast<AddLightFn>(base + m.addLightRva);
        g_geomShaderPropOff = m.vrLayout ? 0x168u : 0x128u;
        g_enabled.store(true, std::memory_order_release);

        std::uint8_t* stub = hook::GlobalPool().WriteAbsJumpStub(
            base + m.addGeometryRva, reinterpret_cast<const void*>(&Hook_BSLight_AddGeometry));
        if (!stub) {
            Log("[BSLightFastAttach] trampoline allocation failed");
            return false;
        }

        std::size_t installed = 0;
        for (const std::uintptr_t siteRva : m.callSiteRvas) {
            if (hook::PatchDirectCallSiteWithStub(
                    "BSLight::AddGeometry", base + siteRva, base + m.addGeometryRva, stub)) {
                ++installed;
            }
        }

        if (installed == 0) {
            Log("[BSLightFastAttach] no call sites patched; skipping");
            return false;
        }

        g_installed.store(true, std::memory_order_release);
        Log("[BSLightFastAttach] installed on %zu / %zu call sites%s (fn=+0x%llX, canAffect=+0x%llX, addLight=+0x%llX)",
            installed, m.callSiteRvas.size(), m.vrLayout ? " (VR layout)" : "",
            static_cast<unsigned long long>(m.addGeometryRva),
            static_cast<unsigned long long>(m.canAffectRva),
            static_cast<unsigned long long>(m.addLightRva));
        return true;
    }

    void LogSummary(const char* phase)
    {
        if (!g_installed.load(std::memory_order_acquire)) return;
        const auto checks = g_stats.checks.load(std::memory_order_relaxed);
        const auto steps = g_stats.checkSteps.load(std::memory_order_relaxed);
        const double avgSteps = checks ? (static_cast<double>(steps) / static_cast<double>(checks)) : 0.0;
        Log("[BSLightFastAttach:%s] calls=%llu fastHits=%llu (sameSlot=%llu rotate=%llu noop=%llu dupFb=%llu) "
            "misses=%llu marker=%llu cannotAffect=%llu noProp=%llu | checks=%llu avgWalk=%.1f maxWalk=%llu MISMATCHES=%llu enabled=%d",
            phase ? phase : "summary",
            static_cast<unsigned long long>(g_stats.calls.load(std::memory_order_relaxed)),
            static_cast<unsigned long long>(g_stats.fastHits.load(std::memory_order_relaxed)),
            static_cast<unsigned long long>(g_stats.fastSameSlot.load(std::memory_order_relaxed)),
            static_cast<unsigned long long>(g_stats.fastRotate.load(std::memory_order_relaxed)),
            static_cast<unsigned long long>(g_stats.fastNoop.load(std::memory_order_relaxed)),
            static_cast<unsigned long long>(g_stats.fallbackDup.load(std::memory_order_relaxed)),
            static_cast<unsigned long long>(g_stats.misses.load(std::memory_order_relaxed)),
            static_cast<unsigned long long>(g_stats.markerNonNull.load(std::memory_order_relaxed)),
            static_cast<unsigned long long>(g_stats.cannotAffect.load(std::memory_order_relaxed)),
            static_cast<unsigned long long>(g_stats.noProp.load(std::memory_order_relaxed)),
            static_cast<unsigned long long>(checks),
            avgSteps,
            static_cast<unsigned long long>(g_stats.checkMaxSteps.load(std::memory_order_relaxed)),
            static_cast<unsigned long long>(g_stats.mismatches.load(std::memory_order_relaxed)),
            g_enabled.load(std::memory_order_relaxed) ? 1 : 0);
    }
}  // namespace sco::lighting

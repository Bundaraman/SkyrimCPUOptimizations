#include "culling_fast_paths.h"

#include "../common/detour.h"
#include "../common/logger.h"
#include "../common/x64_decode.h"

#include <intrin.h>

#include <atomic>
#include <cmath>
#include <cstring>

namespace sco::culling
{
    namespace
    {
        using VoidFn1 = void* (*)(void*);

        VoidFn1 g_niCullCtor = nullptr;
        VoidFn1 g_subHelper1 = nullptr;
        VoidFn1 g_subHelper2 = nullptr;
        std::uintptr_t g_bsCullVtableAddr = 0;
        std::uintptr_t g_bsCullGlobalAddr = 0;

        std::atomic<bool> g_cullCtorInstalled{ false };
        std::atomic<std::uint64_t> g_cullCtorCalls{ 0 };

        // Full-body normalized variants verified across SE 1.5.97, AE 1.6.1170, AE 1.7.104.
        constexpr x64::BodyVariant kCullCtorVariants[] = {
            { 0x0DEu, 0x61B82A0F4B06A893ull },  // SE 1.5.97
            { 0x1EBu, 0x3E3552F69551DFC9ull },  // AE 1.6.1170 / 1.7.104
        };
        // Skyrim VR 1.4.15 (proven on a live main-menu image dump, 2026-12-16). The VR ctor is the SE ctor
        // with the free-queue init moved out of line (+0xD9AC90) and one extra byte store (+0x301D6 = 0).
        constexpr x64::BodyVariant kCullCtorVariantsVR[] = {
            { 0x0E5u, 0x19F1A5E55E54E336ull },  // VR 1.4.15 BSCullingProcess::ctor
        };
        constexpr x64::BodyVariant kCullQueueInitVariantsVR[] = {
            { 0x0ADu, 0x540DADC6E500BF70ull },  // VR 1.4.15 free-queue init (memset x2 + 4096 pushes)
        };
        constexpr x64::BodyVariant kCullQueuePushVariantsVR[] = {
            { 0x0C2u, 0x90738A56CB6C8DE8ull },  // VR 1.4.15 lock-free queue push (mask 0x1FFF)
        };
        VoidFn1 g_vrQueueInitOrig = nullptr;

        constexpr x64::BodyVariant kTestFrustumVariants[] = {
            { 0x0A3u, 0xF1B26FBC0FD31D44ull },  // SE 1.5.97
            { 0x0A3u, 0x43CEB58D01AD2F4Bull },  // AE 1.6.1170 / 1.7.104
        };
        constexpr x64::BodyVariant kNiCullProcessVariants[] = {
            { 0x108u, 0x9D5303388B8A2BFFull },  // SE 1.5.97
            { 0x111u, 0x6B533DDF89470E2Dull },  // AE 1.6.1170 / 1.7.104
        };
        // Skyrim VR 1.4.15 BSCullingProcess::Process (+0xCBFC60). Proven = the SE 1.5.97 body with only
        // obj flags 0xF4 -> 0x10C (x2) and the OnVisible vcall 0x1A0 -> 0x1A8 (rewriting those back gives
        // exactly 9D5303388B8A2BFF). No VR-only work in the body. Another plugin's vcall guard at +0xC4
        // (seen on CSX installs) changes the body hash, so the hook then refuses.
        constexpr x64::BodyVariant kNiCullProcessVariantsVR[] = {
            { 0x108u, 0x5D344D492B1F8CADull },  // VR 1.4.15
        };

        void* Hook_BSCullingProcess_Ctor(void* self)
        {
            g_cullCtorCalls.fetch_add(1, std::memory_order_relaxed);
            auto* b = static_cast<std::uint8_t*>(self);
            g_niCullCtor(self);
            *reinterpret_cast<std::uintptr_t*>(b) = g_bsCullVtableAddr;
            g_subHelper1(b + 0x128);
            g_subHelper2(b + 0x138);

            std::uint8_t* rsi = b + 0x140;
            std::memset(rsi + 0x10000, 0, 0x10000);
            *reinterpret_cast<std::uint32_t*>(rsi + 0x20000) = 0;
            *reinterpret_cast<std::uint32_t*>(rsi + 0x20004) = 0;
            *reinterpret_cast<std::uint32_t*>(rsi + 0x20008) = 0;
            *reinterpret_cast<std::uint32_t*>(rsi + 0x2000C) = 0;

            auto** q2 = reinterpret_cast<std::uint8_t**>(rsi + 0x20010);
            for (std::uint32_t i = 0; i < 4096; ++i) {
                q2[i] = rsi + static_cast<std::size_t>(i) * 0x10;
            }
            std::memset(q2 + 4096, 0, 4096 * sizeof(void*));
            *reinterpret_cast<std::uint32_t*>(rsi + 0x30010) = 0;
            *reinterpret_cast<std::uint32_t*>(rsi + 0x30014) = 0;
            *reinterpret_cast<std::uint32_t*>(rsi + 0x30018) = 4096;
            *reinterpret_cast<std::uint32_t*>(rsi + 0x3001C) = 4096;

            *reinterpret_cast<std::uint64_t*>(b + 0x3016C) = 0;
            *reinterpret_cast<std::uint32_t*>(b + 0x30174) = 0;
            *reinterpret_cast<std::uintptr_t*>(b + 0x30178) = g_bsCullGlobalAddr;
            *reinterpret_cast<std::uint64_t*>(b + 0x30188) = 0;
            *reinterpret_cast<std::uint64_t*>(b + 0x30190) = 0;
            *reinterpret_cast<std::uint64_t*>(b + 0x301A0) = 0;
            *reinterpret_cast<std::uint32_t*>(b + 0x301D0) = 0;
            *reinterpret_cast<std::uint16_t*>(b + 0x301D4) = 1;
            g_subHelper1(b + 0x301D8);
            g_subHelper2(b + 0x301E8);
            *reinterpret_cast<std::uint32_t*>(b + 0x301F0) = 0xFFFFFFFFu;
            *reinterpret_cast<std::uint32_t*>(b + 0x301F4) = 0;
            return self;
        }

        void* Hook_CullQueueInitVR(void* queue)
        {
            g_cullCtorCalls.fetch_add(1, std::memory_order_relaxed);
            return CullQueueInitFastVR(queue);
        }

        bool MatchCullCtorVR(
            const match::PeImageView& img, const std::uint8_t* fn, std::uintptr_t fnRva, std::size_t fnLen,
            CullCtorMatch& out)
        {
            static constexpr std::uint8_t kCtorPro[] = { 0x48, 0x89, 0x4C, 0x24, 0x08 };
            static constexpr std::uint8_t kLeaRcxQueue[] = { 0x48, 0x8D, 0x8F, 0x40, 0x01, 0x00, 0x00 };  // lea rcx,[rdi+0x140]
            if (std::memcmp(fn, kCtorPro, sizeof(kCtorPro)) != 0) return false;
            if (!x64::VerifyNormalizedBody(fn, fnLen, kCullCtorVariantsVR)) return false;

            const auto calls = match::CollectDirectCalls(fn, fnRva, fnLen, img.text.rva, img.text.size, nullptr);
            // niCullCtor, h1, h2, queueInit, h1, h2
            if (calls.size() != 6) return false;
            if (calls[1].targetRva != calls[4].targetRva || calls[2].targetRva != calls[5].targetRva) return false;
            const match::DirectCall& q = calls[3];
            if (q.offset < sizeof(kLeaRcxQueue) ||
                std::memcmp(fn + q.offset - sizeof(kLeaRcxQueue), kLeaRcxQueue, sizeof(kLeaRcxQueue)) != 0) {
                return false;
            }

            std::size_t qLen = 0;
            const std::uint8_t* qfn = match::GetCheckedFunctionSpan(img, q.targetRva, qLen);
            if (!qfn || match::IsHookedPrologueByte(qfn[0])) return false;
            if (!x64::VerifyNormalizedBody(qfn, qLen, kCullQueueInitVariantsVR)) return false;
            const auto qcalls = match::CollectDirectCalls(qfn, q.targetRva, qLen, img.text.rva, img.text.size, nullptr);
            // memset, memset, push
            if (qcalls.size() != 3 || qcalls[0].targetRva != qcalls[1].targetRva) return false;
            std::size_t pLen = 0;
            const std::uint8_t* pfn = match::GetCheckedFunctionSpan(img, qcalls[2].targetRva, pLen);
            if (!pfn || !x64::VerifyNormalizedBody(pfn, pLen, kCullQueuePushVariantsVR)) return false;

            // The queue init must have exactly this one caller, so redirecting it touches nothing else.
            const auto qSites = match::FindCallSitesTo(img, q.targetRva);
            if (qSites.size() != 1 || qSites[0] != q.siteRva) return false;

            out.found = true;
            out.vrLayout = true;
            out.ctorRva = fnRva;
            out.vrQueueCtorRva = q.targetRva;
            out.vrQueueCallSiteRva = q.siteRva;
            out.vrQueuePushRva = qcalls[2].targetRva;
            return true;
        }

        void DispatchVirtualOnVisible(void* obj, void* culler, std::uint32_t alpha)
        {
            auto** ovt = *reinterpret_cast<void***>(obj);
            reinterpret_cast<OnVisibleCallback>(ovt[0x1A0 / 8])(obj, culler, alpha);
        }

        void Hook_NiCull_Process(void* culler, void* obj, std::uint32_t alpha)
        {
            NiCullProcessFastCore(culler, obj, alpha, &DispatchVirtualOnVisible);
        }

        void DispatchVirtualOnVisibleVR(void* obj, void* culler, std::uint32_t alpha)
        {
            auto** ovt = *reinterpret_cast<void***>(obj);
            reinterpret_cast<OnVisibleCallback>(ovt[0x1A8 / 8])(obj, culler, alpha);  // VR: vfuncs >= 0x26 shifted +1
        }

        void Hook_NiCull_ProcessVR(void* culler, void* obj, std::uint32_t alpha)
        {
            NiCullProcessFastCoreVR(culler, obj, alpha, &DispatchVirtualOnVisibleVR);
        }

        template <std::size_t kFlagsOff>
        void NiCullProcessFastCoreImpl(void* culler, void* obj, std::uint32_t alpha, OnVisibleCallback onVisible) noexcept;
    }  // namespace

    void* CullQueueInitFastVR(void* queue) noexcept
    {
        // Same final bytes as VR +0xD9AC90 on a fresh object: node pool (0x10000 bytes at +0) untouched,
        // free-pointer ring at +0x10000 cleared, counters cleared, then 4096 single-threaded pushes of the
        // node addresses into the ring at +0x20010 (mask 0x1FFF), which leave read=write=4096.
        auto* q = static_cast<std::uint8_t*>(queue);
        std::memset(q + 0x10000, 0, 0x10000);
        *reinterpret_cast<std::uint32_t*>(q + 0x20000) = 0;
        *reinterpret_cast<std::uint32_t*>(q + 0x20004) = 0;
        *reinterpret_cast<std::uint32_t*>(q + 0x20008) = 0;
        *reinterpret_cast<std::uint32_t*>(q + 0x2000C) = 0;
        auto** ring = reinterpret_cast<std::uint8_t**>(q + 0x20010);
        for (std::uint32_t i = 0; i < 4096; ++i) {
            ring[i] = q + static_cast<std::size_t>(i) * 0x10;
        }
        std::memset(ring + 4096, 0, 4096 * sizeof(void*));
        *reinterpret_cast<std::uint32_t*>(q + 0x30010) = 0;
        *reinterpret_cast<std::uint32_t*>(q + 0x30014) = 0;
        *reinterpret_cast<std::uint32_t*>(q + 0x30018) = 4096;
        *reinterpret_cast<std::uint32_t*>(q + 0x3001C) = 4096;
        return queue;
    }

    std::uint8_t BSBoundTestFrustumFast(const void* boundPtr, const void* planesPtr) noexcept
    {
        const auto* b = static_cast<const std::uint8_t*>(boundPtr);
        const auto* pl = static_cast<const std::uint8_t*>(planesPtr);
        const std::uint32_t active = *reinterpret_cast<const std::uint32_t*>(pl + 0x60);
        if (active == 0) return 1;

        const float cx = *reinterpret_cast<const float*>(b + 0x1C);
        const float cy = *reinterpret_cast<const float*>(b + 0x20);
        const float cz = *reinterpret_cast<const float*>(b + 0x24);
        const float ex = *reinterpret_cast<const float*>(b + 0x2C);
        const float ey = *reinterpret_cast<const float*>(b + 0x30);
        const float ez = *reinterpret_cast<const float*>(b + 0x34);

        const auto* pf = reinterpret_cast<const float*>(pl);
        for (std::uint32_t i = 0; i < 6; ++i) {
            if (active & (1u << i)) {
                const float nx = pf[0], ny = pf[1], nz = pf[2], d = pf[3];
                const float dot = nx * cx + ny * cy + nz * cz;
                const float rad = std::fabs(nx) * ex + std::fabs(ny) * ey + std::fabs(nz) * ez;
                // Match vanilla NaN behavior: NaN comparisons fail `>=` and cull the bound.
                if (!((dot - rad) >= d)) return 0;
            }
            pf += 4;
        }
        return 1;
    }

    namespace
    {
    template <std::size_t kFlagsOff>
    void NiCullProcessFastCoreImpl(void* culler, void* obj, std::uint32_t alpha, OnVisibleCallback onVisible) noexcept
    {
        auto* ob = static_cast<std::uint8_t*>(obj);
        if (*reinterpret_cast<const std::uint32_t*>(ob + 0xF0) == 0) return;

        auto* cb = static_cast<std::uint8_t*>(culler);
        const std::uint32_t savedMask = *reinterpret_cast<const std::uint32_t*>(cb + 0x9C);
        std::uint32_t mask = savedMask;

        if (mask != 0) {
            const float rad = *reinterpret_cast<const float*>(ob + 0xF0);
            const float negRad = -rad;
            const auto* planes = reinterpret_cast<const float*>(cb + 0x3C);
            const bool canClear = (cb[0x120] != 0);
            const float cx = *reinterpret_cast<const float*>(ob + 0xE4);
            const float cy = *reinterpret_cast<const float*>(ob + 0xE8);
            const float cz = *reinterpret_cast<const float*>(ob + 0xEC);
            std::uint32_t rem = mask & 0x3Fu;
            unsigned long idx = 0;
            while (_BitScanForward(&idx, rem)) {
                const std::uint32_t bit = 1u << idx;
                rem ^= bit;
                const float* p = planes + (idx << 2);
                const float dist = p[0] * cx + p[1] * cy + p[2] * cz - p[3];
                if (!(dist > negRad)) {
                    if (cb[0x11D] != 0) {
                        *reinterpret_cast<std::uint32_t*>(ob + kFlagsOff) &= ~0x04000000u;
                    }
                    return;
                }
                if (dist >= rad && canClear) {
                    mask &= ~bit;
                }
            }
        }

        if (mask != savedMask) {
            *reinterpret_cast<std::uint32_t*>(cb + 0x9C) = mask;
        }
        onVisible(obj, culler, alpha);
        if (cb[0x11D] != 0) {
            *reinterpret_cast<std::uint32_t*>(ob + kFlagsOff) |= 0x04000000u;
        }
        // Unconditionally restore savedMask in case OnVisible modified +0x9C.
        *reinterpret_cast<std::uint32_t*>(cb + 0x9C) = savedMask;
    }
    }  // namespace

    void NiCullProcessFastCore(void* culler, void* obj, std::uint32_t alpha, OnVisibleCallback onVisible) noexcept
    {
        NiCullProcessFastCoreImpl<0xF4>(culler, obj, alpha, onVisible);
    }

    void NiCullProcessFastCoreVR(void* culler, void* obj, std::uint32_t alpha, OnVisibleCallback onVisible) noexcept
    {
        NiCullProcessFastCoreImpl<0x10C>(culler, obj, alpha, onVisible);
    }

    void NiCullProcessHookVRForTest(void* culler, void* obj, std::uint32_t alpha)
    {
        Hook_NiCull_ProcessVR(culler, obj, alpha);
    }

    CullCtorMatch FindAndVerifyCullCtor(const match::PeImageView& img)
    {
        CullCtorMatch res{};
        if (!img.text.data || img.pdata.empty()) {
            res.failReason = "missing .text or .pdata";
            return res;
        }

        // Anchor on `mov dword ptr [reg + 0x301F0], 0xFFFFFFFF` inside BSCullingProcess::ctor.
        static constexpr std::uint8_t kSentinelStore[] = { 0xF0, 0x01, 0x03, 0x00, 0xFF, 0xFF, 0xFF, 0xFF };
        static constexpr std::uint8_t kCtorPro[] = { 0x48, 0x89, 0x4C, 0x24, 0x08 };

        CullCtorMatch best{};
        int matches = 0;
        std::size_t pos = 0;
        while (pos < img.text.size) {
            const std::size_t hit = match::FindBytes(
                img.text.data, img.text.size, pos, img.text.size, kSentinelStore, sizeof(kSentinelStore));
            if (hit == match::kNotFound) break;
            pos = hit + 1;

            const auto* rng = pe::FindRuntimeFunction(img.pdata, img.text.rva + hit);
            if (!rng) continue;
            const std::uintptr_t fnRva = rng->beginRva;
            std::size_t fnLen = 0;
            const std::uint8_t* fn = match::GetCheckedFunctionSpan(img, fnRva, fnLen);
            if (!fn) continue;
            {
                CullCtorMatch vr{};
                if (MatchCullCtorVR(img, fn, fnRva, fnLen, vr)) {
                    best = std::move(vr);
                    ++matches;
                    continue;
                }
            }
            if (!x64::VerifyNormalizedBody(fn, fnLen, kCullCtorVariants)) continue;
            if (std::memcmp(fn, kCtorPro, sizeof(kCtorPro)) != 0) continue;

            // Collect exact instruction-boundary `lea rax, [rip + disp32]` (48 8D 05): 1st=vtable, 2nd=globalPtr.
            std::vector<std::uintptr_t> leas;
            for (std::size_t p = 0; p < fnLen;) {
                int ripOff = -1;
                const std::size_t ilen = x64::DecodeInstrLen(fn + p, fnLen - p, ripOff);
                if (ilen == 0) break;
                if (ilen == 7u && fn[p] == 0x48 && fn[p + 1] == 0x8D && fn[p + 2] == 0x05) {
                    leas.push_back(match::DecodeRel32(fnRva + p + 7u, fn + p + 3u));
                }
                p += ilen;
            }
            if (leas.size() != 2) continue;
            if (img.rdata.data && img.rdata.size > 0 &&
                !match::InRange(leas[0], img.rdata.rva, img.rdata.size)) {
                continue;
            }
            if (!match::IsValidDataRva(img, leas[1], 4u)) continue;

            const auto calls = match::CollectDirectCalls(
                fn, fnRva, fnLen, img.text.rva, img.text.size, nullptr);
            if (calls.size() < 5) continue;
            const auto* baseCtorRng = pe::FindRuntimeFunction(img.pdata, calls[0].targetRva);
            if (!baseCtorRng || baseCtorRng->beginRva != calls[0].targetRva) continue;
            const std::size_t n = calls.size();
            if (calls[1].targetRva != calls[n - 2].targetRva ||
                calls[2].targetRva != calls[n - 1].targetRva ||
                calls[0].targetRva == calls[1].targetRva ||
                calls[1].targetRva == calls[2].targetRva) {
                continue;
            }

            auto sites = match::FindCallSitesTo(img, fnRva);
            if (sites.size() < 10) continue;

            best.found = true;
            best.ctorRva = fnRva;
            best.niCullCtorRva = calls[0].targetRva;
            best.helper1Rva = calls[1].targetRva;
            best.helper2Rva = calls[2].targetRva;
            best.vtableRva = leas[0];
            best.globalPtrRva = leas[1];
            best.callSiteRvas = std::move(sites);
            ++matches;
        }

        if (matches != 1 || !best.found) {
            res.failReason = "failed to uniquely locate BSCullingProcess::ctor";
            return res;
        }
        return best;
    }

    FrustumCullMatch FindAndVerifyFrustumCull(const match::PeImageView& img)
    {
        FrustumCullMatch res{};
        if (!img.text.data || img.pdata.empty()) {
            res.failReason = "missing .text or .pdata";
            return res;
        }

        static constexpr std::uint8_t kHead[] = {
            0x48, 0x83, 0xEC, 0x18,
            0x44, 0x8B, 0x4A, 0x60,
            0x33, 0xC0,
            0x0F, 0x29, 0x34, 0x24,
            0x48, 0x83,
        };

        std::uintptr_t foundRva = 0;
        int matches = 0;
        std::size_t pos = 0;
        while (pos < img.text.size) {
            const std::size_t off = match::FindBytes(
                img.text.data, img.text.size, pos, img.text.size, kHead, sizeof(kHead));
            if (off == match::kNotFound) break;
            pos = off + 1;

            const std::uintptr_t fnRva = img.text.rva + off;
            std::size_t fnLen = 0;
            const std::uint8_t* fn = match::GetCheckedFunctionSpan(img, fnRva, fnLen);
            if (!fn || !x64::VerifyNormalizedBody(fn, fnLen, kTestFrustumVariants)) continue;

            foundRva = fnRva;
            ++matches;
        }

        if (matches != 1 || foundRva == 0) {
            res.failReason = "failed to uniquely locate BSMultiBoundAABB::TestFrustum";
            return res;
        }
        res.found = true;
        res.testFrustumRva = foundRva;
        return res;
    }

    NiCullProcessMatch FindAndVerifyNiCullProcess(const match::PeImageView& img)
    {
        NiCullProcessMatch res{};
        if (!img.text.data || img.pdata.empty()) {
            res.failReason = "missing .text or .pdata";
            return res;
        }

        static constexpr std::uint8_t kHead[] = {
            0x48, 0x89, 0x5C, 0x24, 0x10,
            0x57,
            0x48, 0x83, 0xEC, 0x20,
            0x83, 0xBA, 0xF0, 0x00, 0x00, 0x00, 0x00,
        };

        std::uintptr_t foundRva = 0;
        int matches = 0;
        int guardedByOther = 0;
        std::size_t pos = 0;
        while (pos < img.text.size) {
            const std::size_t off = match::FindBytes(
                img.text.data, img.text.size, pos, img.text.size, kHead, sizeof(kHead));
            if (off == match::kNotFound) break;
            pos = off + 1;

            const std::uintptr_t fnRva = img.text.rva + off;
            std::size_t fnLen = 0;
            const std::uint8_t* fn = match::GetCheckedFunctionSpan(img, fnRva, fnLen);
            if (!fn) continue;
            if (x64::VerifyNormalizedBody(fn, fnLen, kNiCullProcessVariants)) {
                foundRva = fnRva;
                res.vrLayout = false;
                ++matches;
            } else if (x64::VerifyNormalizedBody(fn, fnLen, kNiCullProcessVariantsVR)) {
                foundRva = fnRva;
                res.vrLayout = true;
                ++matches;
            } else if (fnLen == 0x108u && fn[0xC4] == 0xE9) {
                // VR: Engine Fixes VR (bCullingFreedObjectCrash) rewrites the OnVisible call at +0xC4
                // (call [rax+0x1A8] = FF 90 A8 01 00 00) into a jump to its freed-vftable guard. Confirm that this
                // jump is the ONLY difference by restoring the original 6 bytes in a copy and re-verifying the body.
                std::uint8_t copy[0x108];
                std::memcpy(copy, fn, sizeof(copy));
                static constexpr std::uint8_t kOrigCall[] = { 0xFF, 0x90, 0xA8, 0x01, 0x00, 0x00 };
                std::memcpy(copy + 0xC4, kOrigCall, sizeof(kOrigCall));
                if (x64::VerifyNormalizedBody(copy, sizeof(copy), kNiCullProcessVariantsVR)) {
                    ++guardedByOther;
                }
            }
        }

        if (matches == 0 && guardedByOther == 1) {
            // Replacing Process would bypass that crash guard (our fast core calls OnVisible directly), so refuse.
            res.failReason = "NiCullingProcess::Process has another plugin's jump at its OnVisible call (+0xC4; "
                             "Engine Fixes VR bCullingFreedObjectCrash guards that call against freed vftables) - "
                             "not replacing it, so that crash guard stays active";
            res.vrLayout = false;
            return res;
        }
        if (matches != 1 || foundRva == 0) {
            res.failReason = "failed to uniquely locate NiCullingProcess::Process";
            res.vrLayout = false;
            return res;
        }
        res.found = true;
        res.processRva = foundRva;
        return res;
    }

    void InstallFastPathsLoadTime(const match::PeImageView& img, const FastPathsConfig& cfg)
    {
        const auto base = reinterpret_cast<std::uintptr_t>(img.imageBase);

        if (cfg.fastCullCtor) {
            const CullCtorMatch m = FindAndVerifyCullCtor(img);
            if (!m.found) {
                Log("[BSCullingProcessFastCtor] skipped: %s", m.failReason ? m.failReason : "match failed");
            } else if (m.vrLayout) {
                g_vrQueueInitOrig = reinterpret_cast<VoidFn1>(base + m.vrQueueCtorRva);
                std::uint8_t* stub = hook::GlobalPool().WriteAbsJumpStub(
                    base + m.vrQueueCallSiteRva, reinterpret_cast<const void*>(&Hook_CullQueueInitVR));
                if (stub && hook::PatchDirectCallSiteWithStub(
                                "BSCullingProcess::QueueInit(VR)", base + m.vrQueueCallSiteRva,
                                base + m.vrQueueCtorRva, stub)) {
                    g_cullCtorInstalled.store(true, std::memory_order_release);
                    Log("[BSCullingProcessFastCtor] installed (VR) on 1 / 1 queue-init call site (site=+0x%llX, ctor=+0x%llX, queueInit=+0x%llX, push=+0x%llX)",
                        static_cast<unsigned long long>(m.vrQueueCallSiteRva),
                        static_cast<unsigned long long>(m.ctorRva),
                        static_cast<unsigned long long>(m.vrQueueCtorRva),
                        static_cast<unsigned long long>(m.vrQueuePushRva));
                }
            } else {
                g_niCullCtor = reinterpret_cast<VoidFn1>(base + m.niCullCtorRva);
                g_subHelper1 = reinterpret_cast<VoidFn1>(base + m.helper1Rva);
                g_subHelper2 = reinterpret_cast<VoidFn1>(base + m.helper2Rva);
                g_bsCullVtableAddr = base + m.vtableRva;
                g_bsCullGlobalAddr = base + m.globalPtrRva;

                std::uint8_t* stub = hook::GlobalPool().WriteAbsJumpStub(
                    base + m.ctorRva, reinterpret_cast<const void*>(&Hook_BSCullingProcess_Ctor));
                std::size_t installed = 0;
                if (stub) {
                    for (const std::uintptr_t siteRva : m.callSiteRvas) {
                        if (hook::PatchDirectCallSiteWithStub(
                                "BSCullingProcess::ctor", base + siteRva, base + m.ctorRva, stub)) {
                            ++installed;
                        }
                    }
                }
                if (installed > 0) {
                    g_cullCtorInstalled.store(true, std::memory_order_release);
                    Log("[BSCullingProcessFastCtor] installed on %zu / %zu call sites (ctor=+0x%llX, vt=+0x%llX)",
                        installed, m.callSiteRvas.size(),
                        static_cast<unsigned long long>(m.ctorRva),
                        static_cast<unsigned long long>(m.vtableRva));
                }
            }
        } else {
            Log("[BSCullingProcessFastCtor] disabled in INI");
        }

        if (cfg.fastFrustumCull) {
            const FrustumCullMatch m = FindAndVerifyFrustumCull(img);
            if (!m.found) {
                Log("[FastFrustumCull] skipped: %s", m.failReason ? m.failReason : "match failed");
            } else if (hook::InstallPrologueReplace(
                           "BSMultiBoundAABB::TestFrustum", base + m.testFrustumRva, &BSBoundTestFrustumFast)) {
                Log("[FastFrustumCull] installed prologue (+0x%llX)",
                    static_cast<unsigned long long>(m.testFrustumRva));
            }
        } else {
            Log("[FastFrustumCull] disabled in INI");
        }

        if (cfg.niCullProcessSSE) {
            const NiCullProcessMatch m = FindAndVerifyNiCullProcess(img);
            if (!m.found) {
                Log("[NiCullProcessFastSSE] skipped: %s", m.failReason ? m.failReason : "match failed");
            } else if (hook::InstallPrologueReplace(
                           "NiCullingProcess::Process", base + m.processRva,
                           m.vrLayout ? &Hook_NiCull_ProcessVR : &Hook_NiCull_Process)) {
                Log(m.vrLayout ? "[NiCullProcessFastSSE] installed prologue (VR layout, +0x%llX)"
                               : "[NiCullProcessFastSSE] installed prologue (+0x%llX)",
                    static_cast<unsigned long long>(m.processRva));
            }
        } else {
            Log("[NiCullProcessFastSSE] disabled in INI");
        }
    }

    void LogFastPathsSummary(const char* phase)
    {
        if (g_cullCtorInstalled.load(std::memory_order_acquire)) {
            Log("[BSCullingProcessFastCtor:%s] calls=%llu",
                phase ? phase : "summary",
                static_cast<unsigned long long>(g_cullCtorCalls.load(std::memory_order_relaxed)));
        }
    }
}  // namespace sco::culling

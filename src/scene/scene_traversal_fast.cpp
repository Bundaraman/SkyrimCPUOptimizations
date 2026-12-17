#include "scene_traversal_fast.h"

#include "../common/detour.h"
#include "../common/logger.h"
#include "../common/x64_decode.h"

#include <xmmintrin.h>

#include <algorithm>
#include <atomic>
#include <cstring>

namespace sco::scene
{
    namespace
    {
        std::uintptr_t g_rttiGeomSkipAddr = 0;
        void** g_passDispatchTable = nullptr;
        std::atomic<std::uint64_t> g_geomCollectCalls{ 0 };
        std::atomic<bool> g_geomCollectInstalled{ false };

        // Full-body normalized variants verified across SE 1.5.97, AE 1.6.1170, AE 1.7.104.
        constexpr x64::BodyVariant kGeomCollectorVariants[] = {
            { 0x128u, 0xF9E2E5E28357DA5Aull },  // SE 1.5.97
            { 0x201u, 0x638BE4BBB2F47F49ull },  // AE 1.6.1170 / 1.7.104
        };
        constexpr x64::BodyVariant kRegisterObjectVariantsSE[] = {
            { 0x0F1u, 0xD43DBFE7C61829CDull },  // SE 1.5.97 out-of-line RegisterObject
        };
        // Skyrim VR 1.4.15 (live image dump 2026-12-16). Collector: rewriting VR offsets 0x10C/0x14A/0x140/0x168
        // back to SE 0xF4/0x122/0x118/0x128 yields exactly the SE 1.5.97 hash F9E2E5E28357DA5A.
        constexpr x64::BodyVariant kGeomCollectorVariantsVR[] = {
            { 0x128u, 0x6C0381E5C03F8982ull },  // VR 1.4.15 collector (+0x130C360)
        };
        constexpr x64::BodyVariant kGeomCollectorCallerVariantsVR[] = {
            { 0x0B9u, 0xACD2167A65ACDA9Full },  // VR 1.4.15 recursive node walker (+0x130C0F0)
        };
        void* g_registerObjectVR = nullptr;

        constexpr x64::BodyVariant kNiNodeOnVisibleVariants[] = {
            { 0x090u, 0x7A4517B7E768C769ull },  // SE 1.5.97
            { 0x090u, 0x911E37862A06CCB8ull },  // AE 1.6.1170 / 1.7.104
        };
        // Skyrim VR 1.4.15 NiNode::OnVisible (+0xC9E0D0): the SE 1.5.97 body with only NiAVObject flags
        // 0xF4 -> 0x10C and NiNode children 0x118 -> 0x140 / 0x122 -> 0x14A (rewriting those back gives exactly
        // 7A4517B7E768C769). On Community Shaders VR installs the prologue is already E9-hooked -> no match.
        constexpr x64::BodyVariant kNiNodeOnVisibleVariantsVR[] = {
            { 0x090u, 0xAF0DFC4C41CC4E0Aull },  // VR 1.4.15
        };
        // VR per-child callee (+0xC9C330, a leaf without .pdata): skip if child flags (+0x10C) bit 0, else
        // tail-call culler->vtbl[0xB0/8](culler, child, alpha). Verified byte-exact before the VR hook installs.
        constexpr std::uint8_t kCullChildThunkVR[] = {
            0xF6, 0x81, 0x0C, 0x01, 0x00, 0x00, 0x01,  // test byte ptr [rcx+0x10C], 1
            0x4C, 0x8B, 0xCA,                          // mov r9, rdx
            0x75, 0x10,                                // jne ret
            0x48, 0x8B, 0x02,                          // mov rax, [rdx]
            0x48, 0x8B, 0xD1,                          // mov rdx, rcx
            0x49, 0x8B, 0xC9,                          // mov rcx, r9
            0x48, 0xFF, 0xA0, 0xB0, 0x00, 0x00, 0x00,  // jmp [rax+0xB0]
            0xC3,                                      // ret
        };

        // FastGeometryCollector: single AsGeometry vcall, hidden early-out, and 3-line child prefetch.
        std::uint64_t Hook_FastGeometryCollector(void* ctxPtr, void* nodePtr)
        {
            if (!nodePtr) return 2;
            const auto* nb = static_cast<const std::uint8_t*>(nodePtr);
            if (*reinterpret_cast<const std::uint8_t*>(nb + 0xF4) & 1u) return 2;

            std::uint16_t count = *reinterpret_cast<const std::uint16_t*>(nb + 0x122);
            if (count == 0) return 0;

            g_geomCollectCalls.fetch_add(1, std::memory_order_relaxed);
            auto* ctx = static_cast<std::uintptr_t*>(ctxPtr);
            const bool filterFlag = (*reinterpret_cast<const std::uint8_t*>(ctx + 1) != 0);
            auto* acc = reinterpret_cast<std::uint8_t*>(ctx[0]);
            void** const dispatchTable = g_passDispatchTable;
            const std::uintptr_t rttiSkip = g_rttiGeomSkipAddr;

            using AsGeomFn = void* (*)(void*);
            using GetRttiFn = std::uintptr_t (*)(void*);
            using BoolVfn = std::uint8_t (*)(void*);
            using PtrVfn = void* (*)(void*);
            using DispatchFn = void (*)(void*, void*, void*, std::uint64_t);

            for (std::uint16_t i = 0; i < count; ++i) {
                auto** children = *reinterpret_cast<void** const*>(nb + 0x118);
                void* child = children[i];
                if (!child) continue;
                if (i + 1 < count) {
                    if (const auto* pf = static_cast<const char*>(children[i + 1])) {
                        _mm_prefetch(pf + 0x00, _MM_HINT_T0);
                        _mm_prefetch(pf + 0xE4, _MM_HINT_T0);
                        _mm_prefetch(pf + 0x120, _MM_HINT_T0);
                    }
                }

                if (*reinterpret_cast<const std::uint8_t*>(static_cast<const std::uint8_t*>(child) + 0xF4) & 1u) {
                    continue;
                }
                auto** cvt = *reinterpret_cast<void***>(child);
                void* geom = reinterpret_cast<AsGeomFn>(cvt[7])(child);
                if (!geom) continue;

                const auto* gb = static_cast<const std::uint8_t*>(geom);
                void* shaderProp = *reinterpret_cast<void* const*>(gb + 0x128);
                if (filterFlag) {
                    if (!shaderProp) continue;
                    auto** pvt = *reinterpret_cast<void***>(shaderProp);
                    if (!reinterpret_cast<BoolVfn>(pvt[60])(shaderProp)) continue;
                    if (*reinterpret_cast<const std::uint64_t*>(
                            static_cast<const std::uint8_t*>(shaderProp) + 0x38) & 0x100000000ULL) {
                        continue;
                    }
                }

                void* p130 = *reinterpret_cast<void* const*>(gb + 0x130);
                if (p130) {
                    auto** pvt = *reinterpret_cast<void***>(p130);
                    if (reinterpret_cast<GetRttiFn>(pvt[2])(p130) == rttiSkip &&
                        *reinterpret_cast<const std::uint8_t*>(
                            static_cast<const std::uint8_t*>(p130) + 0x98) == 0) {
                        continue;
                    }
                }
                if (!shaderProp) continue;
                void* p138 = *reinterpret_cast<void* const*>(gb + 0x138);
                if (!p138 && !p130) {
                    auto** gvt = *reinterpret_cast<void***>(geom);
                    if (!reinterpret_cast<PtrVfn>(gvt[16])(geom) &&
                        *reinterpret_cast<const std::uint8_t*>(gb + 0x150) != 0x0B) {
                        continue;
                    }
                }

                const std::int32_t passIdx = *reinterpret_cast<const std::int32_t*>(acc + 0x150);
                reinterpret_cast<DispatchFn>(dispatchTable[passIdx])(acc, geom, shaderProp, 0);

                const std::int32_t acc160 = *reinterpret_cast<const std::int32_t*>(acc + 0x160);
                if (acc160 != 0) {
                    void* curProp = *reinterpret_cast<void* const*>(gb + 0x128);
                    void* ldata = *reinterpret_cast<void* const*>(
                        static_cast<const std::uint8_t*>(curProp) + 0x70);
                    if (ldata) {
                        auto* flagPtr = reinterpret_cast<std::uint32_t*>(
                            static_cast<std::uint8_t*>(ldata) + 0x1C);
                        if (acc160 == 0xFFFF) {
                            *flagPtr = 0;
                        } else {
                            *flagPtr |= *reinterpret_cast<const std::uint32_t*>(acc + 0x164);
                        }
                    }
                }
                count = *reinterpret_cast<const std::uint16_t*>(nb + 0x122);
            }
            return 0;
        }

        // VR: same results and same side-effect order as VR +0x130C360, with one AsGeometry vcall per child
        // instead of up to four (it is a pure `return this / nullptr` accessor) and a next-child prefetch.
        std::uint64_t Hook_FastGeometryCollectorVR(void* ctxPtr, void* nodePtr)
        {
            if (!nodePtr) return 2;
            const auto* nb = static_cast<const std::uint8_t*>(nodePtr);
            if (*reinterpret_cast<const std::uint8_t*>(nb + 0x10C) & 1u) return 2;

            g_geomCollectCalls.fetch_add(1, std::memory_order_relaxed);
            auto* ctx = static_cast<std::uintptr_t*>(ctxPtr);

            using AsGeomFn = void* (*)(void*);
            using BoolVfn = std::uint8_t (*)(void*);
            using RegisterFn = std::uint8_t (*)(void*, void*, void*);
            const auto registerObject = reinterpret_cast<RegisterFn>(g_registerObjectVR);

            for (std::uint32_t i = 0; i < *reinterpret_cast<const std::uint16_t*>(nb + 0x14A); ++i) {
                auto** children = *reinterpret_cast<void** const*>(nb + 0x140);
                void* child = children[i];
                if (i + 1u < *reinterpret_cast<const std::uint16_t*>(nb + 0x14A)) {
                    if (const auto* pf = static_cast<const char*>(children[i + 1u])) {
                        _mm_prefetch(pf + 0x00, _MM_HINT_T0);
                        _mm_prefetch(pf + 0xE4, _MM_HINT_T0);
                        _mm_prefetch(pf + 0x140, _MM_HINT_T0);
                    }
                }
                if (!child) continue;
                auto** cvt = *reinterpret_cast<void***>(child);
                void* geom = reinterpret_cast<AsGeomFn>(cvt[7])(child);
                if (!geom) continue;
                if (*reinterpret_cast<const std::uint8_t*>(static_cast<const std::uint8_t*>(child) + 0x10C) & 1u) {
                    continue;
                }

                bool renderable = false;
                void* shaderProp = *reinterpret_cast<void* const*>(static_cast<const std::uint8_t*>(geom) + 0x168);
                if (shaderProp) {
                    auto** pvt = *reinterpret_cast<void***>(shaderProp);
                    if (reinterpret_cast<BoolVfn>(pvt[60])(shaderProp)) {
                        renderable = (*reinterpret_cast<const std::uint64_t*>(
                                          static_cast<const std::uint8_t*>(shaderProp) + 0x38) &
                                         0x100000000ULL) == 0;
                    }
                }
                if (*reinterpret_cast<const std::uint8_t*>(ctx + 1) != 0 && !renderable) continue;

                registerObject(reinterpret_cast<void*>(ctx[0]), geom, nullptr);
            }
            return 0;
        }

        // Reloads the child array pointer and count on every iteration to match vanilla
        // behavior if a child callback mutates the node's children array.
        __declspec(noinline) void Hook_NiNode_OnVisible_Multi(
            const std::uint8_t* nb, std::uint16_t count, void* culler, std::uint32_t alpha)
        {
            using ProcessFn = void (*)(void* culler, void* obj, std::uint32_t alpha);
            auto** cullerVtbl = *reinterpret_cast<void***>(culler);
            const auto processFn = reinterpret_cast<ProcessFn>(cullerVtbl[0xB0 / 8]);

            auto* const* initArr = *reinterpret_cast<void* const* const*>(nb + 0x118);
            if (initArr) {
                if (const auto* p0 = static_cast<const char*>(initArr[0])) {
                    _mm_prefetch(p0 + 0x00, _MM_HINT_T0);
                    _mm_prefetch(p0 + 0xE4, _MM_HINT_T0);
                    _mm_prefetch(p0 + 0x120, _MM_HINT_T0);
                }
                if (count > 1 && initArr[1]) {
                    const auto* p1 = static_cast<const char*>(initArr[1]);
                    _mm_prefetch(p1 + 0x00, _MM_HINT_T0);
                    _mm_prefetch(p1 + 0xE4, _MM_HINT_T0);
                    _mm_prefetch(p1 + 0x120, _MM_HINT_T0);
                }
            }

            for (std::uint16_t i = 0; i < count; ++i) {
                auto* const* arr = *reinterpret_cast<void* const* const*>(nb + 0x118);
                if (!arr) break;
                if (i + 2u < count) {
                    if (const auto* pf = static_cast<const char*>(arr[i + 2u])) {
                        _mm_prefetch(pf + 0x00, _MM_HINT_T0);
                        _mm_prefetch(pf + 0xE4, _MM_HINT_T0);
                        _mm_prefetch(pf + 0x120, _MM_HINT_T0);
                    }
                }
                void* child = arr[i];
                if (!child) continue;
                if (*reinterpret_cast<const std::uint8_t*>(
                        static_cast<const std::uint8_t*>(child) + 0xF4) & 1u) {
                    continue;
                }
                processFn(culler, child, alpha);
                count = *reinterpret_cast<const std::uint16_t*>(nb + 0x122);
            }
        }

        // Extracts kRTTI_GeomSkip (48 8D 0D) and kPassDispatchTable (4C 8D 15) from either
        // the inlined AE collector body or the out-of-line SE RegisterObject callee.
        bool ExtractRegisterObjectGlobals(
            const match::PeImageView& img,
            const std::uint8_t* code,
            std::uintptr_t codeRva,
            std::size_t codeLen,
            std::uintptr_t& outRttiSkip,
            std::uintptr_t& outDispatchTable) noexcept
        {
            static constexpr std::uint8_t kCmpFFFF[] = { 0x81, 0xFA, 0xFF, 0xFF, 0x00, 0x00 };
            static constexpr std::uint8_t kCmp150_0B[] = { 0x80, 0xBB, 0x50, 0x01, 0x00, 0x00, 0x0B };

            const std::size_t ffffOff = match::FindBytes(code, codeLen, 0, codeLen, kCmpFFFF, sizeof(kCmpFFFF));
            const std::size_t b0bOff = match::FindBytes(code, codeLen, 0, codeLen, kCmp150_0B, sizeof(kCmp150_0B));
            if (ffffOff == match::kNotFound || b0bOff == match::kNotFound || b0bOff >= ffffOff) {
                return false;
            }

            std::uintptr_t rttiRva = 0;
            std::uintptr_t dispRva = 0;
            for (std::size_t p = 0; p < ffffOff;) {
                int ripOff = -1;
                const std::size_t ilen = x64::DecodeInstrLen(code + p, codeLen - p, ripOff);
                if (ilen == 0) break;
                if (ilen == 7u && p < b0bOff &&
                    code[p] == 0x48 && code[p + 1] == 0x8D && code[p + 2] == 0x0D) {
                    rttiRva = match::DecodeRel32(codeRva + p + 7u, code + p + 3u);
                } else if (ilen == 7u && p >= b0bOff && dispRva == 0 &&
                           code[p] == 0x4C && code[p + 1] == 0x8D && code[p + 2] == 0x15) {
                    dispRva = match::DecodeRel32(codeRva + p + 7u, code + p + 3u);
                }
                p += ilen;
            }
            if (!match::IsValidDataRva(img, rttiRva, 4u)) return false;
            if (img.rdata.data && img.rdata.size > 0) {
                if (!match::InRange(dispRva, img.rdata.rva, img.rdata.size) &&
                    !match::IsValidDataRva(img, dispRva, 8u)) {
                    return false;
                }
            } else if (dispRva == 0) {
                return false;
            }
            outRttiSkip = rttiRva;
            outDispatchTable = dispRva;
            return true;
        }
    }  // namespace

    std::uint64_t FastGeometryCollectorVRForTest(void* ctx, void* node, void* registerObjectFn)
    {
        g_registerObjectVR = registerObjectFn;
        return Hook_FastGeometryCollectorVR(ctx, node);
    }

    void NiNodeOnVisibleFastVR(void* node, void* culler, std::uint32_t alpha)
    {
        const auto* nb = static_cast<const std::uint8_t*>(node);
        if (*reinterpret_cast<const std::uint32_t*>(nb + 0xF0) == 0 &&
            ((*reinterpret_cast<const std::uint32_t*>(nb + 0x10C) >> 11) & 1u) == 0) {
            return;
        }
        const std::uint32_t count = *reinterpret_cast<const std::uint16_t*>(nb + 0x14A);
        if (count == 0) return;
        using ProcessFn = void (*)(void* culler, void* obj, std::uint32_t alpha);
        auto** cullerVtbl = *reinterpret_cast<void***>(culler);
        for (std::uint32_t i = 0; i < count; ++i) {
            auto* const* arr = *reinterpret_cast<void* const* const*>(nb + 0x140);  // reloaded like vanilla
            if (i + 2u < count) {
                if (const auto* pf = static_cast<const char*>(arr[i + 2u])) {
                    _mm_prefetch(pf + 0x00, _MM_HINT_T0);
                    _mm_prefetch(pf + 0xE4, _MM_HINT_T0);
                    _mm_prefetch(pf + 0x108, _MM_HINT_T0);  // flags 0x10C + NiNode children 0x140 line
                }
            }
            void* child = arr[i];
            if (!child) continue;
            if (*reinterpret_cast<const std::uint8_t*>(static_cast<const std::uint8_t*>(child) + 0x10C) & 1u) continue;
            reinterpret_cast<ProcessFn>(cullerVtbl[0xB0 / 8])(culler, child, alpha);
            cullerVtbl = *reinterpret_cast<void***>(culler);
        }
    }

    void NiNodeOnVisibleFast(void* node, void* culler, std::uint32_t alpha)
    {
        const auto* nb = static_cast<const std::uint8_t*>(node);
        if (*reinterpret_cast<const std::uint32_t*>(nb + 0xF0) == 0 &&
            ((*reinterpret_cast<const std::uint32_t*>(nb + 0xF4) >> 11) & 1u) == 0) {
            return;
        }
        const std::uint16_t count = *reinterpret_cast<const std::uint16_t*>(nb + 0x122);
        if (count == 0) return;

        if (count == 1) {
            auto* const* arr = *reinterpret_cast<void* const* const*>(nb + 0x118);
            void* child = arr ? arr[0] : nullptr;
            if (child && !(*reinterpret_cast<const std::uint8_t*>(
                    static_cast<const std::uint8_t*>(child) + 0xF4) & 1u)) {
                using ProcessFn = void (*)(void* culler, void* obj, std::uint32_t alpha);
                auto** cullerVtbl = *reinterpret_cast<void***>(culler);
                reinterpret_cast<ProcessFn>(cullerVtbl[0xB0 / 8])(culler, child, alpha);
            }
            return;
        }
        Hook_NiNode_OnVisible_Multi(nb, count, culler, alpha);
    }

    GeomCollectorMatch FindAndVerifyGeomCollector(const match::PeImageView& img)
    {
        GeomCollectorMatch res{};
        if (!img.text.data || img.pdata.empty()) {
            res.failReason = "missing .text or .pdata";
            return res;
        }

        // Unique `call qword ptr [rax + 0x1E0]` (shaderProp->vt[60]) inside the geometry collector.
        static constexpr std::uint8_t kCallVt60[] = { 0xFF, 0x90, 0xE0, 0x01, 0x00, 0x00 };

        GeomCollectorMatch best{};
        int matches = 0;
        std::size_t pos = 0;
        while (pos < img.text.size) {
            const std::size_t hit = match::FindBytes(
                img.text.data, img.text.size, pos, img.text.size, kCallVt60, sizeof(kCallVt60));
            if (hit == match::kNotFound) break;
            pos = hit + 1;

            const std::uintptr_t hitRva = img.text.rva + hit;
            const auto* rng = pe::FindRuntimeFunction(img.pdata, hitRva);
            if (!rng) continue;

            // Walk backward across contiguous UNW_FLAG_CHAININFO funclets to the entry point.
            auto it = std::lower_bound(
                img.pdata.begin(), img.pdata.end(), rng->beginRva,
                [](const pe::RuntimeFuncRange& r, std::uintptr_t v) { return r.beginRva < v; });
            if (it == img.pdata.begin() || it == img.pdata.end() || it->beginRva != rng->beginRva) continue;
            auto entryIt = it;
            for (int step = 0; step < 4 && entryIt != img.pdata.begin() && entryIt->chained; ++step) {
                auto prevIt = entryIt - 1;
                if (prevIt->endRva != entryIt->beginRva) break;
                entryIt = prevIt;
            }
            {
                const std::uintptr_t vrRva = entryIt->beginRva;
                std::size_t vrLen = 0;
                const std::uint8_t* vfn = match::GetCheckedFunctionSpan(img, vrRva, vrLen);
                if (vfn && !match::IsHookedPrologueByte(vfn[0]) &&
                    x64::VerifyNormalizedBody(vfn, vrLen, kGeomCollectorVariantsVR)) {
                    const auto vcallers = match::FindCallSitesTo(img, vrRva);
                    if (vcallers.size() != 1) continue;
                    const auto* callerRng = pe::FindRuntimeFunction(img.pdata, vcallers[0]);
                    if (!callerRng) continue;
                    // The call site may sit in a chained unwind funclet; walk back to the entry.
                    auto cIt = std::lower_bound(
                        img.pdata.begin(), img.pdata.end(), callerRng->beginRva,
                        [](const pe::RuntimeFuncRange& r, std::uintptr_t v) { return r.beginRva < v; });
                    if (cIt == img.pdata.end() || cIt->beginRva != callerRng->beginRva) continue;
                    for (int step = 0; step < 4 && cIt != img.pdata.begin() && cIt->chained; ++step) {
                        auto prevIt = cIt - 1;
                        if (prevIt->endRva != cIt->beginRva) break;
                        cIt = prevIt;
                    }
                    std::size_t cLen = 0;
                    const std::uint8_t* cfn = match::GetCheckedFunctionSpan(img, cIt->beginRva, cLen);
                    if (!cfn || !x64::VerifyNormalizedBody(cfn, cLen, kGeomCollectorCallerVariantsVR)) continue;
                    const auto vcalls = match::CollectDirectCalls(vfn, vrRva, vrLen, img.text.rva, img.text.size, nullptr);
                    if (vcalls.size() != 1) continue;
                    best = GeomCollectorMatch{};
                    best.found = true;
                    best.vrLayout = true;
                    best.fnRva = vrRva;
                    best.callSiteRva = vcallers[0];
                    best.registerObjectRva = vcalls[0].targetRva;
                    ++matches;
                    continue;
                }
            }
            if (entryIt == it) continue;

            const std::uintptr_t fnRva = entryIt->beginRva;
            std::size_t totalLen = 0;
            const std::uint8_t* fn = match::GetCheckedFunctionSpan(img, fnRva, totalLen);
            if (!fn || !x64::VerifyNormalizedBody(fn, totalLen, kGeomCollectorVariants)) continue;
            if (match::IsHookedPrologueByte(fn[0])) continue;

            const auto callers = match::FindCallSitesTo(img, fnRva);
            if (callers.size() != 1) continue;

            std::uintptr_t rttiSkip = 0;
            std::uintptr_t dispTbl = 0;
            if (!ExtractRegisterObjectGlobals(img, fn, fnRva, totalLen, rttiSkip, dispTbl)) {
                // SE 1.5.97 calls RegisterObject out-of-line; verify its full body too.
                const auto calls = match::CollectDirectCalls(
                    fn, fnRva, totalLen, img.text.rva, img.text.size, &img.pdata);
                if (calls.size() != 1) continue;
                std::size_t regLen = 0;
                const std::uint8_t* regFn = match::GetCheckedFunctionSpan(img, calls[0].targetRva, regLen);
                if (!regFn || !x64::VerifyNormalizedBody(regFn, regLen, kRegisterObjectVariantsSE)) {
                    continue;
                }
                if (!ExtractRegisterObjectGlobals(img, regFn, calls[0].targetRva, regLen, rttiSkip, dispTbl)) {
                    continue;
                }
            }

            best.found = true;
            best.fnRva = fnRva;
            best.callSiteRva = callers[0];
            best.rttiSkipRva = rttiSkip;
            best.dispatchTableRva = dispTbl;
            ++matches;
        }

        if (matches != 1 || !best.found) {
            res.failReason = "failed to uniquely locate FastGeometryCollector";
            return res;
        }
        return best;
    }

    NiNodeOnVisibleMatch FindAndVerifyNiNodeOnVisible(const match::PeImageView& img)
    {
        NiNodeOnVisibleMatch res{};
        if (!img.text.data || img.pdata.empty()) {
            res.failReason = "missing .text or .pdata";
            return res;
        }

        // Exact 32-byte unique head verified across SE 1.5.97, AE 1.6.1170, AE 1.7.104.
        static constexpr std::uint8_t kHead[] = {
            0x48, 0x89, 0x6C, 0x24, 0x18,
            0x48, 0x89, 0x74, 0x24, 0x20,
            0x41, 0x56,
            0x48, 0x83, 0xEC, 0x20,
            0x83, 0xB9, 0xF0, 0x00, 0x00, 0x00, 0x00,
            0x41, 0x8B, 0xE8,
            0x4C, 0x8B, 0xF2,
            0x48, 0x8B, 0xF1,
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
            if (!fn) continue;
            if (x64::VerifyNormalizedBody(fn, fnLen, kNiNodeOnVisibleVariants)) {
                foundRva = fnRva;
                res.vrLayout = false;
                ++matches;
                continue;
            }
            if (!x64::VerifyNormalizedBody(fn, fnLen, kNiNodeOnVisibleVariantsVR)) continue;
            // VR: the only direct call must be the verified per-child thunk.
            const auto calls = match::CollectDirectCalls(fn, fnRva, fnLen, img.text.rva, img.text.size, nullptr);
            if (calls.size() != 1) continue;
            const std::uintptr_t thunkRva = calls[0].targetRva;
            if (!match::InRange(thunkRva, img.text.rva, img.text.size) ||
                thunkRva + sizeof(kCullChildThunkVR) > img.text.rva + img.text.size ||
                std::memcmp(img.text.data + (thunkRva - img.text.rva), kCullChildThunkVR, sizeof(kCullChildThunkVR)) != 0) {
                continue;
            }
            foundRva = fnRva;
            res.vrLayout = true;
            res.vrCullThunkRva = thunkRva;
            ++matches;
        }

        if (matches != 1 || foundRva == 0) {
            res.failReason = "failed to uniquely locate NiNode::OnVisible";
            res.vrLayout = false;
            return res;
        }
        res.found = true;
        res.fnRva = foundRva;
        return res;
    }

    void InstallTraversalLoadTime(const match::PeImageView& img, const TraversalConfig& cfg)
    {
        const auto base = reinterpret_cast<std::uintptr_t>(img.imageBase);

        if (cfg.fastGeomCollector) {
            const GeomCollectorMatch m = FindAndVerifyGeomCollector(img);
            if (!m.found) {
                Log("[FastGeometryCollector] skipped: %s", m.failReason ? m.failReason : "match failed");
            } else if (m.vrLayout) {
                g_registerObjectVR = reinterpret_cast<void*>(base + m.registerObjectRva);
                std::uint8_t* stub = hook::GlobalPool().WriteAbsJumpStub(
                    base + m.fnRva, reinterpret_cast<const void*>(&Hook_FastGeometryCollectorVR));
                if (stub && hook::PatchDirectCallSiteWithStub(
                                "FastGeometryCollector(VR)", base + m.callSiteRva, base + m.fnRva, stub)) {
                    g_geomCollectInstalled.store(true, std::memory_order_release);
                    Log("[FastGeometryCollector] installed (VR) on 1 / 1 call site (site=+0x%llX, fn=+0x%llX, registerObject=+0x%llX called out of line)",
                        static_cast<unsigned long long>(m.callSiteRva),
                        static_cast<unsigned long long>(m.fnRva),
                        static_cast<unsigned long long>(m.registerObjectRva));
                }
            } else {
                g_rttiGeomSkipAddr = base + m.rttiSkipRva;
                g_passDispatchTable = reinterpret_cast<void**>(base + m.dispatchTableRva);
                std::uint8_t* stub = hook::GlobalPool().WriteAbsJumpStub(
                    base + m.fnRva, reinterpret_cast<const void*>(&Hook_FastGeometryCollector));
                if (stub && hook::PatchDirectCallSiteWithStub(
                                "FastGeometryCollector", base + m.callSiteRva, base + m.fnRva, stub)) {
                    g_geomCollectInstalled.store(true, std::memory_order_release);
                    Log("[FastGeometryCollector] installed on 1 / 1 call site (site=+0x%llX, fn=+0x%llX, disp=+0x%llX)",
                        static_cast<unsigned long long>(m.callSiteRva),
                        static_cast<unsigned long long>(m.fnRva),
                        static_cast<unsigned long long>(m.dispatchTableRva));
                }
            }
        } else {
            Log("[FastGeometryCollector] disabled in INI");
        }

        if (cfg.niNodeOnVisiblePrefetch) {
            const NiNodeOnVisibleMatch m = FindAndVerifyNiNodeOnVisible(img);
            if (!m.found) {
                Log("[NiNodeOnVisiblePrefetch] skipped: %s", m.failReason ? m.failReason : "match failed");
            } else if (hook::InstallPrologueReplace(
                           "NiNode::OnVisible", base + m.fnRva, m.vrLayout ? &NiNodeOnVisibleFastVR : &NiNodeOnVisibleFast)) {
                Log(m.vrLayout ? "[NiNodeOnVisiblePrefetch] installed prologue (VR layout, +0x%llX)"
                               : "[NiNodeOnVisiblePrefetch] installed prologue (+0x%llX)",
                    static_cast<unsigned long long>(m.fnRva));
            }
        } else {
            Log("[NiNodeOnVisiblePrefetch] disabled in INI");
        }
    }

    void LogTraversalSummary(const char* phase)
    {
        if (g_geomCollectInstalled.load(std::memory_order_acquire)) {
            Log("[FastGeometryCollector:%s] calls=%llu",
                phase ? phase : "summary",
                static_cast<unsigned long long>(g_geomCollectCalls.load(std::memory_order_relaxed)));
        }
    }
}  // namespace sco::scene

#pragma once

#include "../common/matcher_utils.h"

#include <cstdint>
#include <vector>

namespace sco::culling
{
    struct FastPathsConfig
    {
        bool fastCullCtor = true;
        bool fastFrustumCull = true;
        bool niCullProcessSSE = true;
    };

    struct CullCtorMatch
    {
        bool found = false;
        std::uintptr_t ctorRva = 0;
        std::uintptr_t niCullCtorRva = 0;
        std::uintptr_t helper1Rva = 0;
        std::uintptr_t helper2Rva = 0;
        std::uintptr_t vtableRva = 0;
        std::uintptr_t globalPtrRva = 0;
        std::vector<std::uintptr_t> callSiteRvas;
        // Skyrim VR 1.4.15: the ctor calls the free-queue init out of line; only that one call is redirected.
        bool vrLayout = false;
        std::uintptr_t vrQueueCtorRva = 0;
        std::uintptr_t vrQueueCallSiteRva = 0;
        std::uintptr_t vrQueuePushRva = 0;
        const char* failReason = nullptr;
    };

    struct FrustumCullMatch
    {
        bool found = false;
        std::uintptr_t testFrustumRva = 0;
        const char* failReason = nullptr;
    };

    struct NiCullProcessMatch
    {
        bool found = false;
        std::uintptr_t processRva = 0;
        bool vrLayout = false;  // Skyrim VR 1.4.15 body (NiAVObject flags +0x10C, OnVisible vtbl +0x1A8)
        const char* failReason = nullptr;
    };

    using OnVisibleCallback = void (*)(void* obj, void* culler, std::uint32_t alpha);

    // Pure testable CPU cores.
    std::uint8_t BSBoundTestFrustumFast(const void* boundPtr, const void* planesPtr) noexcept;
    // VR: byte-exact replacement of the BSCullingProcess free-queue init (VR +0xD9AC90). Pure, testable.
    void* CullQueueInitFastVR(void* queue) noexcept;
    void NiCullProcessFastCore(void* culler, void* obj, std::uint32_t alpha, OnVisibleCallback onVisible) noexcept;
    // VR 1.4.15 layout of the same core: obj flags at +0x10C instead of +0xF4.
    void NiCullProcessFastCoreVR(void* culler, void* obj, std::uint32_t alpha, OnVisibleCallback onVisible) noexcept;
    // VR runtime hook body (dispatches obj->OnVisible through vtbl +0x1A8). Exposed for the offline harness.
    void NiCullProcessHookVRForTest(void* culler, void* obj, std::uint32_t alpha);

    CullCtorMatch FindAndVerifyCullCtor(const match::PeImageView& img);
    FrustumCullMatch FindAndVerifyFrustumCull(const match::PeImageView& img);
    NiCullProcessMatch FindAndVerifyNiCullProcess(const match::PeImageView& img);

    void InstallFastPathsLoadTime(const match::PeImageView& img, const FastPathsConfig& cfg);
    void LogFastPathsSummary(const char* phase);
}  // namespace sco::culling

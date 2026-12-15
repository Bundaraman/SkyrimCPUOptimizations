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
        const char* failReason = nullptr;
    };

    using OnVisibleCallback = void (*)(void* obj, void* culler, std::uint32_t alpha);

    // Pure testable CPU cores.
    std::uint8_t BSBoundTestFrustumFast(const void* boundPtr, const void* planesPtr) noexcept;
    void NiCullProcessFastCore(void* culler, void* obj, std::uint32_t alpha, OnVisibleCallback onVisible) noexcept;

    CullCtorMatch FindAndVerifyCullCtor(const match::PeImageView& img);
    FrustumCullMatch FindAndVerifyFrustumCull(const match::PeImageView& img);
    NiCullProcessMatch FindAndVerifyNiCullProcess(const match::PeImageView& img);

    void InstallFastPathsLoadTime(const match::PeImageView& img, const FastPathsConfig& cfg);
    void LogFastPathsSummary(const char* phase);
}  // namespace sco::culling

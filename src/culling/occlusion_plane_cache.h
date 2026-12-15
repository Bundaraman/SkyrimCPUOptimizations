#pragma once

#include "../common/matcher_utils.h"
#include "../common/verify.h"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace sco::culling
{
    struct OccPlaneConfig
    {
        bool enabled = true;
        verify::AuditConfig audit{};
    };

    struct OccPlaneMatch
    {
        bool found = false;
        std::uintptr_t buildFrustumRva = 0;
        std::uintptr_t niPlaneSetRva = 0;
        std::vector<std::uintptr_t> callSiteRvas;
        const char* failReason = nullptr;
    };

    struct OccCacheEntry
    {
        void* plane = nullptr;
        std::uint32_t camBits[3]{};
        std::uint8_t cornersAndFlags[52]{};
        std::uint8_t outA[16]{};  // Exact snapshot of plane + 0x50..0x5F
        std::uint8_t outB[68]{};  // Exact snapshot of plane + 0x70..0xB3
    };

    inline constexpr std::size_t kOccCacheSize = 512;

    using BuildFrustumFn = void (*)(void* plane, const float* cameraPos);

    struct OccStepResult
    {
        bool hit = false;
        bool dirtyMiss = false;
        bool outDiffMiss = false;
        bool verified = false;
        bool mismatch = false;
    };

    bool FastEq52(const std::uint8_t* a, const std::uint8_t* b) noexcept;
    bool FastEq84(const std::uint8_t* a16, const std::uint8_t* a68,
                  const std::uint8_t* b16, const std::uint8_t* b68) noexcept;

    // Pure testable cache lookup/update step used by both the runtime hook and CTest.
    OccStepResult LookupOrBuildOccFrustum(
        OccCacheEntry (&table)[kOccCacheSize],
        void* plane,
        const float* cameraPos,
        BuildFrustumFn origBuild,
        bool runVerification) noexcept;

    OccPlaneMatch FindAndVerifyOccPlane(const match::PeImageView& img);
    bool InstallOccPlane(const match::PeImageView& img, const OccPlaneConfig& cfg);
    void FlushOccPlaneThreadStats();
    void LogOccPlaneSummary(const char* phase);
}  // namespace sco::culling

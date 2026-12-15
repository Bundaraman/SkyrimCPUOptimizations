#pragma once

#include "../common/matcher_utils.h"

#include <cstdint>

namespace sco::scene
{
    struct TraversalConfig
    {
        bool fastGeomCollector = true;
        bool niNodeOnVisiblePrefetch = true;
    };

    struct GeomCollectorMatch
    {
        bool found = false;
        std::uintptr_t fnRva = 0;
        std::uintptr_t callSiteRva = 0;
        std::uintptr_t rttiSkipRva = 0;
        std::uintptr_t dispatchTableRva = 0;
        const char* failReason = nullptr;
    };

    struct NiNodeOnVisibleMatch
    {
        bool found = false;
        std::uintptr_t fnRva = 0;
        const char* failReason = nullptr;
    };

    // Pure testable NiNode::OnVisible implementation used by both the runtime hook and CTest.
    void NiNodeOnVisibleFast(void* node, void* culler, std::uint32_t alpha);

    GeomCollectorMatch FindAndVerifyGeomCollector(const match::PeImageView& img);
    NiNodeOnVisibleMatch FindAndVerifyNiNodeOnVisible(const match::PeImageView& img);

    void InstallTraversalLoadTime(const match::PeImageView& img, const TraversalConfig& cfg);
    void LogTraversalSummary(const char* phase);
}  // namespace sco::scene

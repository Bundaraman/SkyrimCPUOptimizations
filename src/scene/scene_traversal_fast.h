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
        // Skyrim VR 1.4.15: VR collector == SE collector with VR NiAVObject/NiNode/BSGeometry offsets. Its
        // RegisterObject callee is VR-specific (stereo queue) and is patched by other plugins here, so the VR
        // hook keeps calling it out of line and only removes the 3 redundant AsGeometry vcalls per child.
        bool vrLayout = false;
        std::uintptr_t registerObjectRva = 0;
        const char* failReason = nullptr;
    };

    struct NiNodeOnVisibleMatch
    {
        bool found = false;
        std::uintptr_t fnRva = 0;
        bool vrLayout = false;        // Skyrim VR 1.4.15 body
        std::uintptr_t vrCullThunkRva = 0;  // VR: verified per-child callee (flags +0x10C test, culler vtbl +0xB0)
        const char* failReason = nullptr;
    };

    // Pure testable NiNode::OnVisible implementation used by both the runtime hook and CTest.
    void NiNodeOnVisibleFast(void* node, void* culler, std::uint32_t alpha);
    // VR 1.4.15 layout (flags +0x10C, children +0x140 / count +0x14A). Mirrors the VR body exactly:
    // child count read once, child array reloaded every iteration.
    void NiNodeOnVisibleFastVR(void* node, void* culler, std::uint32_t alpha);

    // Test entry for the VR collector replacement (offline equivalence harness).
    std::uint64_t FastGeometryCollectorVRForTest(void* ctx, void* node, void* registerObjectFn);
    GeomCollectorMatch FindAndVerifyGeomCollector(const match::PeImageView& img);
    NiNodeOnVisibleMatch FindAndVerifyNiNodeOnVisible(const match::PeImageView& img);

    void InstallTraversalLoadTime(const match::PeImageView& img, const TraversalConfig& cfg);
    void LogTraversalSummary(const char* phase);
}  // namespace sco::scene

#pragma once

#include "../common/matcher_utils.h"

#include <cstdint>

namespace sco::scene
{
    struct TransformConfig
    {
        bool transformMulSSE = true;
        bool updateWorldDataSSE = true;
    };

    struct TransformMulMatch
    {
        bool found = false;
        std::uintptr_t mulRva = 0;
        const char* failReason = nullptr;
    };

    struct UpdateWorldDataMatch
    {
        bool found = false;
        std::uintptr_t updateWorldRva = 0;
        std::uintptr_t transformMulRva = 0;
        std::uintptr_t isInvalidRva = 0;
        std::uintptr_t frameCounterRva = 0;
        bool vrLayout = false;  // Skyrim VR NiAVObject offsets (see transform_sse.cpp)
        const char* failReason = nullptr;
    };

    using IsInvalidXformFn = std::uint8_t (*)(const float* xform);

    float* NiTransformMulSSE(const float* a, float* out, const float* b) noexcept;
    void UpdateWorldDataCore(
        void* self, void* updateData, std::uint32_t curFrame, IsInvalidXformFn isInvalid);

    UpdateWorldDataMatch FindAndVerifyUpdateWorldData(const match::PeImageView& img);
    TransformMulMatch FindAndVerifyTransformMul(const match::PeImageView& img);

    void InstallTransformHooks(const match::PeImageView& img, const TransformConfig& cfg);
}  // namespace sco::scene

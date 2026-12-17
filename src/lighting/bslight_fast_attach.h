#pragma once

#include "../common/matcher_utils.h"
#include "../common/verify.h"

#include <cstdint>
#include <vector>

namespace sco::lighting
{
    struct Config
    {
        bool enabled = true;
        verify::AuditConfig audit{};
    };

    struct MatchResult
    {
        bool found = false;
        std::uintptr_t addGeometryRva = 0;
        std::uintptr_t canAffectRva = 0;
        std::uintptr_t addLightRva = 0;
        std::vector<std::uintptr_t> callSiteRvas;
        bool vrLayout = false;  // Skyrim VR 1.4.15: BSGeometry shaderProperty at +0x168 (SE/AE +0x128)
        const char* failReason = nullptr;
    };

    struct LightAttachOutcome
    {
        enum class Kind : std::uint8_t
        {
            NoProp,
            MarkerNonNull,
            Miss,
            CannotAffect,
            FastNoop,
            FastSameSlot,
            FastRotate,
            FallbackDup,
            Mismatch,
        };
        Kind kind = Kind::Miss;
        std::uint64_t verifySteps = 0;
        bool verified = false;
    };

    using CanAffectFn = std::uint8_t (*)(void* shaderProp, void* light);
    using AddLightFn = void (*)(void* lightData, void* light, void* bound);

    bool VerifyInLinkedList(void* light, void* geom, std::uint64_t& stepsOut) noexcept;

    // Pure testable fast-attach step. Returns Kind::Miss / MarkerNonNull / Mismatch when caller
    // must invoke vanilla BSLight::AddGeometry; otherwise the operation is already completed.
    LightAttachOutcome TryFastAttachLight(
        void* light,
        void* geom,
        CanAffectFn canAffect,
        AddLightFn fallbackAddLight,
        bool runVerification,
        std::size_t geomShaderPropOffset = 0x128) noexcept;

    MatchResult FindAndVerify(const match::PeImageView& img);
    bool Install(const match::PeImageView& img, const Config& cfg);
    void LogSummary(const char* phase);
}  // namespace sco::lighting

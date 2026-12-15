#pragma once

#include "../common/matcher_utils.h"
#include "../common/verify.h"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace sco::shaders
{
    struct Config
    {
        bool enabled = true;
        verify::AuditConfig audit{};
    };

    struct MatchResult
    {
        bool found = false;
        std::uintptr_t setShaderRva = 0;
        std::uintptr_t setVsCallSiteRva = 0;
        std::uintptr_t setPsCallSiteRva = 0;
        std::uintptr_t setPsNullCallSiteRva = 0;  // Equal to setPsCallSiteRva on AE; separate null-branch call on SE 1.5.97.
        std::uintptr_t shadowStateRva = 0;
        std::vector<std::uintptr_t> callSiteRvas;
        const char* failReason = nullptr;
    };

    struct ShaderBucket
    {
        void* value;
        ShaderBucket* next;
    };

    struct ShaderCacheSlot
    {
        void* shader = nullptr;
        ShaderBucket* table = nullptr;
        ShaderBucket* sentinel = nullptr;
        ShaderBucket* bucket = nullptr;
        void* value = nullptr;
        std::uint32_t id = 0;
        std::uint32_t cap = 0;
        std::uint32_t freeCount = 0;
    };

    struct ShaderCacheSet
    {
        ShaderCacheSlot way[2]{};
        std::uint8_t lru = 0;
    };

    inline constexpr std::size_t kShaderSets = 2048;

    void* WalkShaderMap(
        const std::uint8_t* shaderBytes,
        std::size_t capOff,
        std::size_t sentOff,
        std::size_t tblOff,
        std::uint32_t id,
        ShaderBucket*& outBucket) noexcept;

    struct ShaderLookupOutcome
    {
        void* value = nullptr;
        bool cacheHit = false;
        bool verified = false;
        bool mismatch = false;
    };

    ShaderLookupOutcome LookupShaderStageCached(
        void* self,
        std::size_t capOff,
        std::size_t sentOff,
        std::size_t tblOff,
        std::uint32_t id,
        ShaderCacheSlot& mru,
        ShaderCacheSet (&sets)[kShaderSets],
        bool runVerification) noexcept;

    MatchResult FindAndVerify(const match::PeImageView& img);
    bool InstallDeferred(const match::PeImageView& img, const Config& cfg);
    void FlushThreadStats();
    void LogSummary(const char* phase);
}  // namespace sco::shaders

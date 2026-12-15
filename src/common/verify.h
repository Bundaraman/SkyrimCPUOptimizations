#pragma once

#include <cstdint>

namespace sco::verify
{
    struct AuditConfig
    {
        std::uint64_t compareFirst = 2048;
        std::uint64_t sampleEvery = 4096;
    };

    inline bool ShouldSample(std::uint64_t hitCount, const AuditConfig& cfg) noexcept
    {
        if (hitCount <= cfg.compareFirst) return true;
        if (cfg.sampleEvery == 0) return false;
        if ((cfg.sampleEvery & (cfg.sampleEvery - 1ull)) == 0ull) {
            return (hitCount & (cfg.sampleEvery - 1ull)) == 0ull;
        }
        return (hitCount % cfg.sampleEvery) == 0ull;
    }
}  // namespace sco::verify

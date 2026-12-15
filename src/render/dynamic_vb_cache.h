#pragma once

#include "../common/matcher_utils.h"
#include "../common/verify.h"

#include <atomic>
#include <cstddef>
#include <cstdint>

namespace sco::render
{
    inline constexpr std::size_t kDynVBCacheSize = 4096;

    struct DynVBConfig
    {
        bool enabled = true;
        verify::AuditConfig audit{};
    };

    struct DynVBCacheEntry
    {
        void* shape = nullptr;
        std::uint32_t dataSize = 0;
        std::uint32_t frameId = 0;
        std::uint64_t wrapGen = 0;
        std::uint32_t vbOffset = 0;
        std::uint32_t pad = 0;
        std::uint64_t dataHash = 0;
    };

    struct DynVBStats
    {
        std::uint64_t calls = 0;
        std::uint64_t hits = 0;
        std::uint64_t misses = 0;
        std::uint64_t wraps = 0;
        std::uint64_t checks = 0;
        std::uint64_t mismatches = 0;
        std::uint64_t bytesSaved = 0;
        std::uint64_t concurrentBypasses = 0;
    };

    struct DynVBHostCallbacks
    {
        using MapDynVBFn = void* (*)(void* renderer, std::uint32_t size, std::uint32_t* outOffset);
        using UnmapDynVBFn = void (*)(void* renderer, void* mappedPtr);
        using LockShapeFn = void* (*)(void* shape);
        using UnlockShapeFn = void (*)(void* shape);

        MapDynVBFn mapDynVB = nullptr;
        UnmapDynVBFn unmapDynVB = nullptr;
        LockShapeFn lockShape = nullptr;
        UnlockShapeFn unlockShape = nullptr;
        void* renderer = nullptr;
        const std::uint32_t* frameCounter = nullptr;
        const std::uint32_t* curBufIdx = nullptr;
        const std::uint32_t* curBufOffset = nullptr;
        std::uint32_t dataSizeOffset = 0x170;
    };

    class DynVBCacheCore
    {
    public:
        void Reset() noexcept;
        void Invalidate() noexcept;
        void Upload(
            void* shape,
            std::uint32_t* vbOffsetOut,
            const DynVBHostCallbacks& host,
            const verify::AuditConfig& audit,
            std::atomic<bool>& enabledFlag,
            bool logMismatch) noexcept;

        DynVBStats SnapshotStats() const noexcept;

    private:
        struct AtomicStats
        {
            std::atomic<std::uint64_t> calls{ 0 };
            std::atomic<std::uint64_t> hits{ 0 };
            std::atomic<std::uint64_t> misses{ 0 };
            std::atomic<std::uint64_t> wraps{ 0 };
            std::atomic<std::uint64_t> checks{ 0 };
            std::atomic<std::uint64_t> mismatches{ 0 };
            std::atomic<std::uint64_t> bytesSaved{ 0 };
            std::atomic<std::uint64_t> concurrentBypasses{ 0 };
        };

        DynVBCacheEntry m_entries[kDynVBCacheSize]{};
        std::uint32_t m_lastBufIdx = 0xFFFFFFFFu;
        std::uint32_t m_lastBufOff = 0xFFFFFFFFu;
        std::uint64_t m_wrapGen = 1;
        std::uint64_t m_lastExtGen = 0;
        std::uint64_t m_localHits = 0;
        std::uint64_t m_localMisses = 0;
        std::uint64_t m_localChecks = 0;
        std::atomic<std::uint64_t> m_extGen{ 0 };
        std::atomic_flag m_busy = ATOMIC_FLAG_INIT;
        AtomicStats m_stats{};
    };

    struct DynVBMatchResult
    {
        bool found = false;
        std::uintptr_t uploadSiteRva = 0;
        std::uintptr_t uploadEndRva = 0;
        std::uintptr_t rendererRva = 0;
        std::uintptr_t mapDynVBRva = 0;
        std::uintptr_t unmapDynVBRva = 0;
        std::uintptr_t shapeLockRva = 0;
        std::uintptr_t shapeUnlockRva = 0;
        std::uintptr_t frameCounterRva = 0;
        std::uintptr_t curBufIdxRva = 0;
        std::uintptr_t curBufOffsetRva = 0;
        std::uint32_t dataSizeOffset = 0;
        std::uint8_t stackOutOffset = 0;
        std::uint8_t expectedBlock[96]{};
        std::size_t expectedBlockLen = 0;
        const char* failReason = nullptr;
    };

    std::uint64_t FastHashDynData(const void* data, std::uint32_t len) noexcept;
    DynVBMatchResult FindAndVerifyDynVB(const match::PeImageView& img, std::uintptr_t cachedFrameCounterRva = 0);

    // Installed during single-threaded SKSEPlugin_Load so live render threads cannot execute
    // the upload block while it is patched, preserving native SetupAndDrawPass unwind data.
    bool InstallDynVBLoadTime(
        const match::PeImageView& img,
        const DynVBConfig& cfg,
        std::uintptr_t cachedFrameCounterRva = 0);

    void InvalidateDynVBCache() noexcept;
    void LogDynVBSummary(const char* phase);
}  // namespace sco::render

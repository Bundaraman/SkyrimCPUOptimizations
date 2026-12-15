#pragma once

#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>

#include "../common/matcher_utils.h"

#include <cstddef>
#include <cstdint>

namespace sco::sync
{
    inline constexpr std::size_t kBSRWLockReadVanillaSize = 112;
    inline constexpr std::size_t kBSRWLockReadStubSize = 50;

    struct BSRWLockConfig
    {
        bool enabled = true;
    };

    struct BSRWLockReadMatchResult
    {
        bool found = false;
        std::uintptr_t fnRva = 0;
        std::uintptr_t getTidIatRva = 0;
        std::uintptr_t sleepIatRva = 0;
        std::size_t callSiteCount = 0;
        const char* failReason = nullptr;
    };

    struct BSRWLockStubBlock
    {
        std::uint8_t* page = nullptr;
        RUNTIME_FUNCTION* rtFunc = nullptr;
    };

    // Emits the 50-byte zero-frame leaf fast path + UNWIND_INFO + RUNTIME_FUNCTION into
    // `page` (must be at least 4096 bytes), registers it via RtlAddFunctionTable, and switches
    // page protection to PAGE_EXECUTE_READ. The slow path tail-jumps into normal C++ code with
    // compiler-generated .pdata/.xdata unwind metadata.
    bool InitializeBSRWLockReadStubPage(std::uint8_t* page, BSRWLockStubBlock& out) noexcept;

    BSRWLockReadMatchResult FindAndVerifyBSRWLockRead(const match::PeImageView& img);

    // Installs an atomic 5-byte E9 jump at BSReadWriteLock::LockForRead offset 0 pointing to
    // the unwind-registered leaf stub. Runs during single-threaded SKSEPlugin_Load.
    bool InstallBSRWLockReadLoadTime(const match::PeImageView& img, const BSRWLockConfig& cfg);

    void LogBSRWLockReadSummary(const char* phase);
}  // namespace sco::sync

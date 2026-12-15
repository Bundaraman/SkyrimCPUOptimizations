#pragma once

#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>

#include "logger.h"
#include "matcher_utils.h"
#include "skse_abi.h"

#include <atomic>
#include <climits>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <vector>

namespace sco::hook
{
    class TrampolinePool
    {
    public:
        void Initialize(const skse::SKSEInterface* skse)
        {
            std::lock_guard lock(m_mutex);
            if (!skse) return;
            m_handle = skse->GetPluginHandle();
            m_tramp = static_cast<skse::SKSETrampolineInterface*>(
                skse->QueryInterface(skse::kInterface_Trampoline));
        }

        // Allocates a standalone executable page within rel32 range of nearAddr (for custom
        // stubs that register their own RUNTIME_FUNCTION / UNWIND_INFO via RtlAddFunctionTable).
        std::uint8_t* AllocNearPage(std::uintptr_t nearAddr, std::size_t pageSize = 4096)
        {
            if (pageSize == 0) return nullptr;
            const std::size_t allocSize = (pageSize + 0xFFFu) & ~std::size_t{ 0xFFFu };
            const std::uintptr_t lo =
                (nearAddr > 0x70000000ull) ? (nearAddr - 0x70000000ull) : 0x10000ull;
            const std::uintptr_t hi = nearAddr + 0x70000000ull;

            auto tryRange = [&](std::uintptr_t start, std::uintptr_t end) -> std::uint8_t* {
                std::uintptr_t cur = (start + 0xFFFFull) & ~std::uintptr_t{ 0xFFFFull };
                while (cur < end) {
                    MEMORY_BASIC_INFORMATION mbi{};
                    if (VirtualQuery(reinterpret_cast<const void*>(cur), &mbi, sizeof(mbi)) == 0) break;
                    const std::uintptr_t regionEnd =
                        reinterpret_cast<std::uintptr_t>(mbi.BaseAddress) + mbi.RegionSize;
                    if (mbi.State == MEM_FREE && mbi.RegionSize >= allocSize) {
                        const std::uintptr_t base =
                            (std::max(cur, reinterpret_cast<std::uintptr_t>(mbi.BaseAddress)) + 0xFFFFull) &
                            ~std::uintptr_t{ 0xFFFFull };
                        if (base + allocSize <= regionEnd) {
                            void* mem = VirtualAlloc(
                                reinterpret_cast<void*>(base), allocSize,
                                MEM_COMMIT | MEM_RESERVE, PAGE_EXECUTE_READWRITE);
                            if (mem) {
                                return static_cast<std::uint8_t*>(mem);
                            }
                        }
                    }
                    if (regionEnd <= cur) break;
                    cur = (regionEnd + 0xFFFFull) & ~std::uintptr_t{ 0xFFFFull };
                }
                return nullptr;
            };

            std::lock_guard lock(m_mutex);
            if (auto* p = tryRange(nearAddr, hi)) return p;
            return tryRange(lo, nearAddr);
        }

        std::uint8_t* AllocNear(std::uintptr_t nearAddr, std::size_t size)
        {
            if (size == 0) return nullptr;
            const std::size_t aligned = (size + 15u) & ~std::size_t{ 15u };

            std::lock_guard lock(m_mutex);

            if (m_tramp && m_tramp->AllocateFromBranchPool) {
                auto* p = static_cast<std::uint8_t*>(m_tramp->AllocateFromBranchPool(m_handle, aligned));
                if (p) {
                    const std::intptr_t d =
                        reinterpret_cast<std::intptr_t>(p) - static_cast<std::intptr_t>(nearAddr);
                    if (d >= INT32_MIN + 0x1000 && d <= INT32_MAX - 0x1000) {
                        return p;
                    }
                }
            }

            for (auto& slab : m_slabs) {
                if (slab.used + aligned > slab.size) continue;
                std::uint8_t* cand = slab.base + slab.used;
                const std::intptr_t d =
                    reinterpret_cast<std::intptr_t>(cand) - static_cast<std::intptr_t>(nearAddr);
                if (d >= INT32_MIN + 0x1000 && d <= INT32_MAX - 0x1000) {
                    slab.used += aligned;
                    return cand;
                }
            }

            constexpr std::size_t kSlabSize = 65536;
            const std::uintptr_t lo =
                (nearAddr > 0x70000000ull) ? (nearAddr - 0x70000000ull) : 0x10000ull;
            const std::uintptr_t hi = nearAddr + 0x70000000ull;

            auto tryAllocRange = [&](std::uintptr_t start, std::uintptr_t end) -> std::uint8_t* {
                std::uintptr_t cur = (start + 0xFFFFull) & ~std::uintptr_t{ 0xFFFFull };
                while (cur < end) {
                    MEMORY_BASIC_INFORMATION mbi{};
                    if (VirtualQuery(reinterpret_cast<const void*>(cur), &mbi, sizeof(mbi)) == 0) break;
                    const std::uintptr_t regionEnd =
                        reinterpret_cast<std::uintptr_t>(mbi.BaseAddress) + mbi.RegionSize;
                    if (mbi.State == MEM_FREE && mbi.RegionSize >= kSlabSize) {
                        const std::uintptr_t base =
                            (std::max(cur, reinterpret_cast<std::uintptr_t>(mbi.BaseAddress)) + 0xFFFFull) &
                            ~std::uintptr_t{ 0xFFFFull };
                        if (base + kSlabSize <= regionEnd) {
                            void* mem = VirtualAlloc(
                                reinterpret_cast<void*>(base), kSlabSize,
                                MEM_COMMIT | MEM_RESERVE, PAGE_EXECUTE_READWRITE);
                            if (mem) {
                                auto* b = static_cast<std::uint8_t*>(mem);
                                m_slabs.push_back({ b, kSlabSize, aligned });
                                return b;
                            }
                        }
                    }
                    if (regionEnd <= cur) break;
                    cur = (regionEnd + 0xFFFFull) & ~std::uintptr_t{ 0xFFFFull };
                }
                return nullptr;
            };

            if (auto* p = tryAllocRange(nearAddr, hi)) return p;
            return tryAllocRange(lo, nearAddr);
        }

        std::uint8_t* WriteAbsJumpStub(std::uintptr_t nearAddr, const void* targetFn)
        {
            std::uint8_t* stub = AllocNear(nearAddr, 14);
            if (!stub) return nullptr;
            WriteAbsJump(stub, reinterpret_cast<std::uintptr_t>(targetFn));
            FlushInstructionCache(GetCurrentProcess(), stub, 14);
            return stub;
        }

        static void WriteAbsJump(std::uint8_t* dst, std::uintptr_t targetAddr) noexcept
        {
            static constexpr std::uint8_t kJmp[6] = { 0xFF, 0x25, 0x00, 0x00, 0x00, 0x00 };
            std::memcpy(dst, kJmp, 6);
            std::memcpy(dst + 6, &targetAddr, 8);
        }

    private:
        struct Slab
        {
            std::uint8_t* base = nullptr;
            std::size_t size = 0;
            std::size_t used = 0;
        };

        std::mutex m_mutex;
        skse::PluginHandle m_handle = 0;
        skse::SKSETrampolineInterface* m_tramp = nullptr;
        std::vector<Slab> m_slabs;
    };

    inline TrampolinePool& GlobalPool()
    {
        // Intentionally leaked singleton so ExitProcess never destroys live trampoline metadata.
        static auto* pool = new TrampolinePool();
        return *pool;
    }

    inline bool CommitJump5Atomic(const char* label, std::uint8_t* dst, std::int32_t rel32, std::size_t nopUpTo = 5)
    {
        const std::size_t protLen = (nopUpTo < 8u) ? 8u : nopUpTo;
        DWORD oldProtect = 0;
        if (!VirtualProtect(dst, protLen, PAGE_EXECUTE_READWRITE, &oldProtect)) {
            Log("[Detour] %s: VirtualProtect failed (%lu)", label, GetLastError());
            return false;
        }

        std::uint8_t patch8[8]{};
        std::memcpy(patch8, dst, 8);
        patch8[0] = 0xE9;
        std::memcpy(patch8 + 1, &rel32, sizeof(rel32));
        for (std::size_t i = 5; i < nopUpTo && i < 8; ++i) {
            patch8[i] = 0x90;
        }
        LONGLONG oldQ = 0;
        LONGLONG newQ = 0;
        std::memcpy(&oldQ, dst, 8);
        std::memcpy(&newQ, patch8, 8);
        const LONGLONG prev = InterlockedCompareExchange64(reinterpret_cast<volatile LONGLONG*>(dst), newQ, oldQ);
        if (prev != oldQ) {
            DWORD ignored = 0;
            VirtualProtect(dst, protLen, oldProtect, &ignored);
            Log("[Detour] %s: concurrent modification detected during atomic patch", label);
            return false;
        }
        for (std::size_t i = 8; i < nopUpTo; ++i) {
            dst[i] = 0x90;
        }
        DWORD ignored = 0;
        VirtualProtect(dst, protLen, oldProtect, &ignored);
        FlushInstructionCache(GetCurrentProcess(), dst, protLen);
        return true;
    }

    // Full prologue replacement (refuses already-hooked prologues).
    template <class FnT>
    bool InstallPrologueReplace(const char* label, std::uintptr_t targetAddr, FnT hookFn)
    {
        auto* dst = reinterpret_cast<std::uint8_t*>(targetAddr);
        if (match::IsHookedPrologueByte(dst[0])) {
            Log("[Detour] %s at 0x%llX: already hooked (0x%02X); skipping",
                label, static_cast<unsigned long long>(targetAddr), dst[0]);
            return false;
        }
        std::uint8_t* stub = GlobalPool().WriteAbsJumpStub(targetAddr, reinterpret_cast<const void*>(hookFn));
        if (!stub) {
            Log("[Detour] %s: branch stub alloc failed", label);
            return false;
        }
        const std::intptr_t delta =
            reinterpret_cast<std::intptr_t>(stub) - static_cast<std::intptr_t>(targetAddr + 5);
        if (delta < INT32_MIN || delta > INT32_MAX) {
            Log("[Detour] %s: branch stub out of rel32 range", label);
            return false;
        }
        return CommitJump5Atomic(label, dst, static_cast<std::int32_t>(delta), 5);
    }

    // Atomically wraps a 5-byte E8 call site after verifying it still calls expectedTargetAddr.
    inline bool PatchDirectCallSiteWithStub(
        const char* label,
        std::uintptr_t callSiteAddr,
        std::uintptr_t expectedTargetAddr,
        std::uint8_t* stub)
    {
        if (!stub) return false;
        auto* site = reinterpret_cast<std::uint8_t*>(callSiteAddr);
        if (site[0] != 0xE8) {
            Log("[Detour] %s: call site 0x%llX is not E8 (got 0x%02X)",
                label, static_cast<unsigned long long>(callSiteAddr), site[0]);
            return false;
        }
        const std::uintptr_t curTarget = match::DecodeRel32(callSiteAddr + 5, site + 1);
        if (curTarget != expectedTargetAddr) {
            Log("[Detour] %s: call site 0x%llX already redirected (0x%llX != 0x%llX)",
                label, static_cast<unsigned long long>(callSiteAddr),
                static_cast<unsigned long long>(curTarget),
                static_cast<unsigned long long>(expectedTargetAddr));
            return false;
        }
        const std::intptr_t delta =
            reinterpret_cast<std::intptr_t>(stub) - static_cast<std::intptr_t>(callSiteAddr + 5);
        if (delta < INT32_MIN || delta > INT32_MAX) {
            Log("[Detour] %s: branch stub out of rel32 range", label);
            return false;
        }

        DWORD oldProtect = 0;
        if (!VirtualProtect(site, 8, PAGE_EXECUTE_READWRITE, &oldProtect)) {
            Log("[Detour] %s: VirtualProtect failed (%lu)", label, GetLastError());
            return false;
        }

        std::uint8_t patch8[8]{};
        std::memcpy(patch8, site, 8);
        const auto rel32 = static_cast<std::int32_t>(delta);
        std::memcpy(patch8 + 1, &rel32, sizeof(rel32));

        LONGLONG oldQ = 0;
        LONGLONG newQ = 0;
        std::memcpy(&oldQ, site, 8);
        std::memcpy(&newQ, patch8, 8);
        const LONGLONG prev = InterlockedCompareExchange64(reinterpret_cast<volatile LONGLONG*>(site), newQ, oldQ);
        DWORD ignored = 0;
        VirtualProtect(site, 8, oldProtect, &ignored);
        if (prev != oldQ) {
            Log("[Detour] %s: concurrent modification detected on call site 0x%llX",
                label, static_cast<unsigned long long>(callSiteAddr));
            return false;
        }
        FlushInstructionCache(GetCurrentProcess(), site, 8);
        return true;
    }

    inline bool PatchInlineBytes(
        const char* label,
        std::uintptr_t siteAddr,
        const std::uint8_t* expectedBytes,
        std::size_t expectedLen,
        const std::uint8_t* patchBytes,
        std::size_t patchLen)
    {
        auto* dst = reinterpret_cast<std::uint8_t*>(siteAddr);
        if (expectedBytes && expectedLen > 0 &&
            std::memcmp(dst, expectedBytes, expectedLen) != 0) {
            Log("[Detour] %s at 0x%llX: live bytes modified by another plugin; skipping",
                label, static_cast<unsigned long long>(siteAddr));
            return false;
        }
        DWORD oldProtect = 0;
        if (!VirtualProtect(dst, patchLen, PAGE_EXECUTE_READWRITE, &oldProtect)) {
            Log("[Detour] %s: VirtualProtect failed (%lu)", label, GetLastError());
            return false;
        }
        std::memcpy(dst, patchBytes, patchLen);
        DWORD ignored = 0;
        VirtualProtect(dst, patchLen, oldProtect, &ignored);
        FlushInstructionCache(GetCurrentProcess(), dst, patchLen);
        return true;
    }
}  // namespace sco::hook

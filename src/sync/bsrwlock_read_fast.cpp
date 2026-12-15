#include "bsrwlock_read_fast.h"

#include "../common/detour.h"
#include "../common/logger.h"

#include <immintrin.h>
#include <intrin.h>

#include <atomic>
#include <climits>
#include <cstring>

namespace sco::sync
{
    namespace
    {
        std::atomic<bool> g_installed{ false };
        std::uintptr_t g_installedRva = 0;
        std::size_t g_installedCallers = 0;

        // Exact 112-byte vanilla BSReadWriteLock::LockForRead body shared verbatim across
        // SE 1.5.97, AE 1.6.1170, and AE 1.7.104 (only the two IAT RIP displacements vary).
        constexpr std::int16_t kVanillaLockForReadPattern[kBSRWLockReadVanillaSize] = {
            0x40, 0x57,                                      // 00: push rdi
            0x48, 0x83, 0xEC, 0x20,                          // 02: sub rsp, 0x20
            0x48, 0x8B, 0xF9,                                // 06: mov rdi, rcx
            0xFF, 0x15, -1, -1, -1, -1,                      // 09: call qword ptr [rip + GetCurrentThreadId]
            0x39, 0x07,                                      // 0F: cmp [rdi], eax
            0x75, 0x0A,                                      // 11: jne +0x1D
            0xF0, 0xFF, 0x47, 0x04,                          // 13: lock inc dword ptr [rdi+4]
            0x48, 0x83, 0xC4, 0x20,                          // 17: add rsp, 0x20
            0x5F,                                            // 1B: pop rdi
            0xC3,                                            // 1C: ret
            0x8B, 0x47, 0x04,                                // 1D: mov eax, [rdi+4]
            0x25, 0xFF, 0xFF, 0xFF, 0x0F,                    // 20: and eax, 0x0FFFFFFF
            0x48, 0x89, 0x5C, 0x24, 0x30,                    // 25: mov [rsp+0x30], rbx
            0x33, 0xDB,                                      // 2A: xor ebx, ebx
            0x8D, 0x48, 0x01,                                // 2C: lea ecx, [rax+1]
            0xF0, 0x0F, 0xB1, 0x4F, 0x04,                    // 2F: lock cmpxchg [rdi+4], ecx
            0x74, 0x2F,                                      // 34: je +0x65
            0x85, 0xC0,                                      // 36: test eax, eax
            0x79, 0x1C,                                      // 38: jns +0x56
            0x81, 0xFB, 0x10, 0x27, 0x00, 0x00,              // 3A: cmp ebx, 10000
            0x73, 0x06,                                      // 40: jae +0x48
            0xFF, 0xC3,                                      // 42: inc ebx
            0x33, 0xC9,                                      // 44: xor ecx, ecx
            0xEB, 0x05,                                      // 46: jmp +0x4D
            0xB9, 0x01, 0x00, 0x00, 0x00,                    // 48: mov ecx, 1
            0xFF, 0x15, -1, -1, -1, -1,                      // 4D: call qword ptr [rip + Sleep]
            0x8B, 0x47, 0x04,                                // 53: mov eax, [rdi+4]
            0x25, 0xFF, 0xFF, 0xFF, 0x0F,                    // 56: and eax, 0x0FFFFFFF
            0x8D, 0x48, 0x01,                                // 5B: lea ecx, [rax+1]
            0xF0, 0x0F, 0xB1, 0x4F, 0x04,                    // 5E: lock cmpxchg [rdi+4], ecx
            0x75, 0xD1,                                      // 63: jne +0x36
            0x48, 0x8B, 0x5C, 0x24, 0x30,                    // 65: mov rbx, [rsp+0x30]
            0x48, 0x83, 0xC4, 0x20,                          // 6A: add rsp, 0x20
            0x5F,                                            // 6E: pop rdi
            0xC3,                                            // 6F: ret
        };

        // Compiled slow path with full MSVC-generated .pdata/.xdata unwind metadata.
        // Tail-called from the 50-byte leaf stub only under reader/writer contention.
        __declspec(noinline) void BSRWLockReadSlowPath(volatile std::int32_t* lock, std::int32_t cur) noexcept
        {
            auto* countPtr = reinterpret_cast<volatile LONG*>(lock + 1);
            std::uint32_t spin = 0;
            for (;;) {
                if (cur < 0) {
                    if (spin < 16u) {
                        ++spin;
                        _mm_pause();
                    } else if (spin < 10016u) {
                        ++spin;
                        ::Sleep(0);
                    } else {
                        ::Sleep(1);
                    }
                    cur = *countPtr;
                    if (cur < 0) {
                        continue;
                    }
                }
                const LONG expected = static_cast<LONG>(static_cast<std::uint32_t>(cur) & 0x0FFFFFFFu);
                const LONG desired = expected + 1;
                const LONG actual = _InterlockedCompareExchange(countPtr, desired, expected);
                if (actual == expected) {
                    return;
                }
                cur = static_cast<std::int32_t>(actual);
            }
        }
    }  // namespace

    bool InitializeBSRWLockReadStubPage(std::uint8_t* page, BSRWLockStubBlock& out) noexcept
    {
        out = {};
        if (!page) return false;

        // 50-byte zero-frame leaf fast path:
        //   00: mov eax, dword ptr gs:[0x48]    (8B)
        //   08: cmp [rcx], eax                  (2B)
        //   0A: jne +5 (-> 0x11)                (2B)
        //   0C: lock inc dword ptr [rcx+4]      (4B)
        //   10: ret                             (1B)
        //   11: mov eax, [rcx+4]                (3B)
        //   14: and eax, 0x0FFFFFFF             (5B)
        //   19: lea edx, [rax+1]                (3B)
        //   1C: lock cmpxchg [rcx+4], edx       (5B)
        //   21: jne +1 (-> 0x24)                (2B)
        //   23: ret                             (1B)
        //   24: mov edx, eax                    (2B)
        //   26: mov rax, &BSRWLockReadSlowPath  (10B)
        //   30: jmp rax                         (2B)
        static constexpr std::uint8_t kLeafStub[kBSRWLockReadStubSize] = {
            0x65, 0x8B, 0x04, 0x25, 0x48, 0x00, 0x00, 0x00,
            0x39, 0x01,
            0x75, 0x05,
            0xF0, 0xFF, 0x41, 0x04,
            0xC3,
            0x8B, 0x41, 0x04,
            0x25, 0xFF, 0xFF, 0xFF, 0x0F,
            0x8D, 0x50, 0x01,
            0xF0, 0x0F, 0xB1, 0x51, 0x04,
            0x75, 0x01,
            0xC3,
            0x8B, 0xD0,
            0x48, 0xB8, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
            0xFF, 0xE0,
        };

        std::uint8_t code[kBSRWLockReadStubSize]{};
        std::memcpy(code, kLeafStub, sizeof(code));
        const auto slowAddr = reinterpret_cast<std::uintptr_t>(&BSRWLockReadSlowPath);
        std::memcpy(code + 0x28u, &slowAddr, sizeof(slowAddr));

        std::memset(page, 0xCC, 0x60u);
        std::memcpy(page, code, sizeof(code));

        // Zero-frame UNWIND_INFO at +0x34 (4-byte aligned): Version=1, Flags=0, Prolog=0, Codes=0.
        constexpr DWORD kUnwindOff = 0x34u;
        page[kUnwindOff + 0u] = 0x01u;
        page[kUnwindOff + 1u] = 0x00u;
        page[kUnwindOff + 2u] = 0x00u;
        page[kUnwindOff + 3u] = 0x00u;

        // RUNTIME_FUNCTION at +0x40 (16-byte aligned).
        constexpr DWORD kRtFuncOff = 0x40u;
        auto* rtFunc = reinterpret_cast<RUNTIME_FUNCTION*>(page + kRtFuncOff);
        rtFunc->BeginAddress = 0u;
        rtFunc->EndAddress = static_cast<DWORD>(kBSRWLockReadStubSize);
        rtFunc->UnwindData = kUnwindOff;

        DWORD oldProt = 0;
        if (!VirtualProtect(page, 4096, PAGE_EXECUTE_READ, &oldProt)) {
            return false;
        }
        FlushInstructionCache(GetCurrentProcess(), page, kBSRWLockReadStubSize);

        if (!RtlAddFunctionTable(rtFunc, 1u, reinterpret_cast<DWORD64>(page))) {
            return false;
        }

        out.page = page;
        out.rtFunc = rtFunc;
        return true;
    }

    BSRWLockReadMatchResult FindAndVerifyBSRWLockRead(const match::PeImageView& img)
    {
        BSRWLockReadMatchResult res{};
        if (!img.text.data || img.pdata.empty()) {
            res.failReason = "missing .text or .pdata";
            return res;
        }

        BSRWLockReadMatchResult best{};
        int matches = 0;

        for (const auto& rf : img.pdata) {
            const std::size_t fnLen = static_cast<std::size_t>(rf.endRva - rf.beginRva);
            if (fnLen != kBSRWLockReadVanillaSize) continue;
            if (!match::SpanInSection(rf.beginRva, fnLen, img.text)) continue;

            const std::uint8_t* fn = img.text.data + (rf.beginRva - img.text.rva);
            if (!match::MatchMaskedAt(fn, fnLen, kVanillaLockForReadPattern, kBSRWLockReadVanillaSize)) {
                continue;
            }

            const std::uintptr_t getTidIatRva = match::DecodeRel32(rf.beginRva + 0x0Fu, fn + 0x0Bu);
            const std::uintptr_t sleepIatRva = match::DecodeRel32(rf.beginRva + 0x53u, fn + 0x4Fu);
            if (getTidIatRva == 0 || sleepIatRva == 0 || getTidIatRva == sleepIatRva) continue;
            if (img.rdata.data && img.rdata.size > 0) {
                if (!match::InRange(getTidIatRva, img.rdata.rva, img.rdata.size) ||
                    !match::InRange(sleepIatRva, img.rdata.rva, img.rdata.size)) {
                    continue;
                }
            }
            if (img.hasPeHeaders) {
                const char* tidName = pe::FindImportNameByIatRva(img.imageBase, getTidIatRva);
                const char* slpName = pe::FindImportNameByIatRva(img.imageBase, sleepIatRva);
                if (!tidName || !slpName ||
                    std::strcmp(tidName, "GetCurrentThreadId") != 0 ||
                    std::strcmp(slpName, "Sleep") != 0) {
                    continue;
                }
            }

            const auto sites = match::FindCallSitesTo(img, rf.beginRva);
            if (sites.size() < 100u) continue;

            best.found = true;
            best.fnRva = rf.beginRva;
            best.getTidIatRva = getTidIatRva;
            best.sleepIatRva = sleepIatRva;
            best.callSiteCount = sites.size();
            ++matches;
        }

        if (matches != 1 || !best.found) {
            res.failReason = "failed to uniquely locate BSReadWriteLock::LockForRead";
            return res;
        }
        return best;
    }

    bool InstallBSRWLockReadLoadTime(const match::PeImageView& img, const BSRWLockConfig& cfg)
    {
        if (!cfg.enabled) {
            Log("[BSRWLockReadFast] disabled in INI");
            return false;
        }
        if (g_installed.load(std::memory_order_acquire)) return true;

        const BSRWLockReadMatchResult m = FindAndVerifyBSRWLockRead(img);
        if (!m.found) {
            Log("[BSRWLockReadFast] skipped: %s", m.failReason ? m.failReason : "match failed");
            return false;
        }

        const auto base = reinterpret_cast<std::uintptr_t>(img.imageBase);
        const std::uintptr_t fnAddr = base + m.fnRva;

        auto* dst = reinterpret_cast<std::uint8_t*>(fnAddr);
        if (!match::MatchMaskedAt(dst, kBSRWLockReadVanillaSize, kVanillaLockForReadPattern, kBSRWLockReadVanillaSize)) {
            Log("[BSRWLockReadFast] +0x%llX already modified by another plugin; skipped",
                static_cast<unsigned long long>(m.fnRva));
            return false;
        }

        std::uint8_t* stubPage = hook::GlobalPool().AllocNearPage(fnAddr, 4096);
        if (!stubPage) {
            Log("[BSRWLockReadFast] near stub page allocation failed; skipped");
            return false;
        }
        const std::intptr_t delta =
            reinterpret_cast<std::intptr_t>(stubPage) - static_cast<std::intptr_t>(fnAddr + 5u);
        if (delta < INT32_MIN || delta > INT32_MAX) {
            VirtualFree(stubPage, 0, MEM_RELEASE);
            Log("[BSRWLockReadFast] stub page out of rel32 range; skipped");
            return false;
        }

        BSRWLockStubBlock block{};
        if (!InitializeBSRWLockReadStubPage(stubPage, block)) {
            VirtualFree(stubPage, 0, MEM_RELEASE);
            Log("[BSRWLockReadFast] stub initialization or RtlAddFunctionTable failed; skipped");
            return false;
        }

        if (!hook::CommitJump5Atomic("BSRWLockReadFast", dst, static_cast<std::int32_t>(delta), 5)) {
            RtlDeleteFunctionTable(block.rtFunc);
            VirtualFree(stubPage, 0, MEM_RELEASE);
            return false;
        }

        g_installedRva = m.fnRva;
        g_installedCallers = m.callSiteCount;
        g_installed.store(true, std::memory_order_release);
        Log("[BSRWLockReadFast] installed entry detour at +0x%llX -> %p (unwind-registered leaf + C++ slow path, %zu callers)",
            static_cast<unsigned long long>(m.fnRva),
            static_cast<void*>(stubPage),
            m.callSiteCount);
        return true;
    }

    void LogBSRWLockReadSummary(const char* phase)
    {
        if (!g_installed.load(std::memory_order_acquire)) return;
        Log("[BSRWLockReadFast:%s] active at +0x%llX (%zu callers)",
            phase ? phase : "summary",
            static_cast<unsigned long long>(g_installedRva),
            g_installedCallers);
    }
}  // namespace sco::sync

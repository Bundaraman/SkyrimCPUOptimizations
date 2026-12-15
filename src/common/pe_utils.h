#pragma once

#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

namespace sco::pe
{
    struct SectionView
    {
        const std::uint8_t* data = nullptr;
        std::uintptr_t rva = 0;
        std::size_t size = 0;
    };

    struct RuntimeFuncRange
    {
        std::uintptr_t beginRva = 0;
        std::uintptr_t endRva = 0;
        bool chained = false;  // True when UNWIND_INFO carries UNW_FLAG_CHAININFO (shrink-wrapped funclet).
    };

    inline const IMAGE_NT_HEADERS64* GetNtHeaders(const std::uint8_t* imageBase) noexcept
    {
        if (!imageBase) return nullptr;
        const auto* dos = reinterpret_cast<const IMAGE_DOS_HEADER*>(imageBase);
        if (dos->e_magic != IMAGE_DOS_SIGNATURE) return nullptr;
        if (dos->e_lfanew <= 0 || dos->e_lfanew > 0x100000) return nullptr;
        const auto* nt = reinterpret_cast<const IMAGE_NT_HEADERS64*>(imageBase + dos->e_lfanew);
        if (nt->Signature != IMAGE_NT_SIGNATURE) return nullptr;
        if (nt->OptionalHeader.Magic != IMAGE_NT_OPTIONAL_HDR64_MAGIC) return nullptr;
        return nt;
    }

    inline bool RvaRangeInImage(std::size_t imageSize, std::uintptr_t rva, std::size_t len) noexcept
    {
        return rva <= imageSize && len <= (imageSize - rva);
    }

    inline SectionView FindSection(const std::uint8_t* imageBase, const char* sectionName) noexcept
    {
        const auto* nt = GetNtHeaders(imageBase);
        if (!nt) return {};
        const std::size_t imageSize = nt->OptionalHeader.SizeOfImage;
        const auto* sec = IMAGE_FIRST_SECTION(nt);
        const std::size_t wantLen = std::strlen(sectionName);
        for (WORD i = 0; i < nt->FileHeader.NumberOfSections; ++i, ++sec) {
            char name[9]{};
            std::memcpy(name, sec->Name, 8);
            if (std::strlen(name) == wantLen && std::memcmp(name, sectionName, wantLen) == 0) {
                const std::size_t sz = sec->Misc.VirtualSize ? sec->Misc.VirtualSize : sec->SizeOfRawData;
                if (!RvaRangeInImage(imageSize, sec->VirtualAddress, sz)) return {};
                return { imageBase + sec->VirtualAddress, sec->VirtualAddress, sz };
            }
        }
        return {};
    }

    inline std::vector<RuntimeFuncRange> ReadRuntimeFunctions(const std::uint8_t* imageBase)
    {
        std::vector<RuntimeFuncRange> out;
        const auto* nt = GetNtHeaders(imageBase);
        if (!nt) return out;
        const std::size_t imageSize = nt->OptionalHeader.SizeOfImage;
        const auto& dir = nt->OptionalHeader.DataDirectory[IMAGE_DIRECTORY_ENTRY_EXCEPTION];
        if (!dir.VirtualAddress || dir.Size < sizeof(IMAGE_RUNTIME_FUNCTION_ENTRY)) return out;
        if (!RvaRangeInImage(imageSize, dir.VirtualAddress, dir.Size)) return out;

        const std::size_t count = dir.Size / sizeof(IMAGE_RUNTIME_FUNCTION_ENTRY);
        const auto* table = reinterpret_cast<const IMAGE_RUNTIME_FUNCTION_ENTRY*>(imageBase + dir.VirtualAddress);
        out.reserve(count);
        for (std::size_t i = 0; i < count; ++i) {
            if (table[i].BeginAddress == 0 && table[i].EndAddress == 0) continue;
            if (table[i].BeginAddress < table[i].EndAddress && table[i].EndAddress <= imageSize) {
                bool chained = false;
                if (table[i].UnwindData < imageSize) {
                    const std::uint8_t flags = (imageBase[table[i].UnwindData] >> 3) & 0x1Fu;
                    chained = (flags & 0x04u) != 0;  // UNW_FLAG_CHAININFO
                }
                out.push_back({ table[i].BeginAddress, table[i].EndAddress, chained });
            }
        }
        std::sort(out.begin(), out.end(), [](const RuntimeFuncRange& a, const RuntimeFuncRange& b) {
            return a.beginRva < b.beginRva;
        });
        return out;
    }

    inline const RuntimeFuncRange* FindRuntimeFunction(
        const std::vector<RuntimeFuncRange>& funcs, std::uintptr_t rva) noexcept
    {
        auto it = std::upper_bound(funcs.begin(), funcs.end(), rva, [](std::uintptr_t val, const RuntimeFuncRange& r) {
            return val < r.beginRva;
        });
        if (it == funcs.begin()) return nullptr;
        --it;
        return (rva >= it->beginRva && rva < it->endRva) ? &(*it) : nullptr;
    }

    // Resolves the imported symbol name for a given IAT slot RVA via IMAGE_DIRECTORY_ENTRY_IMPORT.
    // Returns nullptr if PE headers/imports are unavailable or the slot is not a named import.
    inline const char* FindImportNameByIatRva(const std::uint8_t* imageBase, std::uintptr_t iatRva) noexcept
    {
        const auto* nt = GetNtHeaders(imageBase);
        if (!nt) return nullptr;
        const std::size_t imageSize = nt->OptionalHeader.SizeOfImage;
        const auto& dir = nt->OptionalHeader.DataDirectory[IMAGE_DIRECTORY_ENTRY_IMPORT];
        if (!dir.VirtualAddress || dir.Size < sizeof(IMAGE_IMPORT_DESCRIPTOR)) return nullptr;
        if (!RvaRangeInImage(imageSize, dir.VirtualAddress, dir.Size)) return nullptr;

        const auto* desc = reinterpret_cast<const IMAGE_IMPORT_DESCRIPTOR*>(imageBase + dir.VirtualAddress);
        const std::size_t maxDescs = dir.Size / sizeof(IMAGE_IMPORT_DESCRIPTOR);
        for (std::size_t d = 0; d < maxDescs; ++d, ++desc) {
            if (desc->OriginalFirstThunk == 0 && desc->FirstThunk == 0) break;
            if (desc->FirstThunk == 0 || iatRva < desc->FirstThunk) continue;
            const std::uintptr_t delta = iatRva - desc->FirstThunk;
            if ((delta & 7u) != 0) continue;
            const std::size_t idx = static_cast<std::size_t>(delta / 8u);
            const std::uintptr_t lookupBase = desc->OriginalFirstThunk ? desc->OriginalFirstThunk : desc->FirstThunk;
            if (!RvaRangeInImage(imageSize, lookupBase, (idx + 1u) * sizeof(std::uint64_t))) continue;

            // Ensure no null terminator appears before idx in this descriptor's thunk table.
            const auto* thunks = reinterpret_cast<const std::uint64_t*>(imageBase + lookupBase);
            bool reached = true;
            for (std::size_t k = 0; k <= idx; ++k) {
                if (thunks[k] == 0) {
                    reached = false;
                    break;
                }
            }
            if (!reached) continue;

            const std::uint64_t entry = thunks[idx];
            if ((entry & (1ull << 63)) != 0) return nullptr;  // Ordinal import
            const auto nameRva = static_cast<std::uintptr_t>(entry) + 2u;
            if (!RvaRangeInImage(imageSize, nameRva, 2u)) return nullptr;
            return reinterpret_cast<const char*>(imageBase + nameRva);
        }
        return nullptr;
    }
}  // namespace sco::pe

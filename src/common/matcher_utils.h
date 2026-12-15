#pragma once

#include "pe_utils.h"
#include "x64_decode.h"

#include <intrin.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

namespace sco::match
{
    inline constexpr std::size_t kNotFound = static_cast<std::size_t>(-1);

    inline bool CpuSupportsSse41() noexcept
    {
        int info[4]{};
        __cpuid(info, 1);
        return (info[2] & (1 << 19)) != 0;
    }

    inline std::int32_t ReadI32(const std::uint8_t* p) noexcept
    {
        std::int32_t v = 0;
        std::memcpy(&v, p, sizeof(v));
        return v;
    }

    inline std::uint32_t ReadU32(const std::uint8_t* p) noexcept
    {
        std::uint32_t v = 0;
        std::memcpy(&v, p, sizeof(v));
        return v;
    }

    inline bool InRange(std::uintptr_t rva, std::uintptr_t baseRva, std::size_t size) noexcept
    {
        return rva >= baseRva && (rva - baseRva) < size;
    }

    inline bool SpanInSection(std::uintptr_t startRva, std::size_t len, const pe::SectionView& sec) noexcept
    {
        if (!sec.data || startRva < sec.rva) return false;
        const std::size_t off = static_cast<std::size_t>(startRva - sec.rva);
        return off <= sec.size && len <= (sec.size - off);
    }

    inline std::uintptr_t DecodeRel32(std::uintptr_t nextInstrRva, const std::uint8_t* dispPtr) noexcept
    {
        return static_cast<std::uintptr_t>(
            static_cast<std::intptr_t>(nextInstrRva) + static_cast<std::intptr_t>(ReadI32(dispPtr)));
    }

    inline std::size_t FindBytes(
        const std::uint8_t* hay,
        std::size_t hayLen,
        std::size_t start,
        std::size_t end,
        const std::uint8_t* needle,
        std::size_t needleLen) noexcept
    {
        if (!hay || !needle || needleLen == 0) return kNotFound;
        if (end > hayLen) end = hayLen;
        if (start >= end || (end - start) < needleLen) return kNotFound;
        const std::size_t limit = end - needleLen;
        const std::uint8_t first = needle[0];
        std::size_t i = start;
        while (i <= limit) {
            const auto* hit = static_cast<const std::uint8_t*>(
                std::memchr(hay + i, first, limit - i + 1u));
            if (!hit) break;
            i = static_cast<std::size_t>(hit - hay);
            if (std::memcmp(hit, needle, needleLen) == 0) {
                return i;
            }
            ++i;
        }
        return kNotFound;
    }

    // Pattern search where values < 0 act as wildcard bytes.
    inline std::size_t FindMaskedPattern(
        const std::uint8_t* hay,
        std::size_t hayLen,
        std::size_t start,
        std::size_t end,
        const std::int16_t* pattern,
        std::size_t patternLen) noexcept
    {
        if (!hay || !pattern || patternLen == 0) return kNotFound;
        if (end > hayLen) end = hayLen;
        if (start >= end || (end - start) < patternLen) return kNotFound;
        const std::size_t limit = end - patternLen;
        std::size_t anchor = 0;
        while (anchor < patternLen && pattern[anchor] < 0) ++anchor;
        if (anchor == patternLen) return start;
        const auto anchorByte = static_cast<std::uint8_t>(pattern[anchor]);
        std::size_t i = start;
        while (i <= limit) {
            const auto* hit = static_cast<const std::uint8_t*>(
                std::memchr(hay + i + anchor, anchorByte, limit - i + 1u));
            if (!hit) break;
            i = static_cast<std::size_t>(hit - hay) - anchor;
            bool ok = true;
            for (std::size_t j = 0; j < patternLen; ++j) {
                if (pattern[j] >= 0 && hay[i + j] != static_cast<std::uint8_t>(pattern[j])) {
                    ok = false;
                    break;
                }
            }
            if (ok) return i;
            ++i;
        }
        return kNotFound;
    }

    inline bool MatchMaskedAt(
        const std::uint8_t* buf,
        std::size_t bufLen,
        const std::int16_t* pattern,
        std::size_t patternLen) noexcept
    {
        if (!buf || !pattern || bufLen < patternLen) return false;
        for (std::size_t i = 0; i < patternLen; ++i) {
            if (pattern[i] >= 0 && buf[i] != static_cast<std::uint8_t>(pattern[i])) {
                return false;
            }
        }
        return true;
    }

    struct DirectCall
    {
        std::size_t offset = 0;
        std::uintptr_t siteRva = 0;
        std::uintptr_t targetRva = 0;
    };

    // Walks exact x86-64 instruction boundaries across fn[0..fnLen) and collects genuine E8 calls.
    inline std::vector<DirectCall> CollectDirectCalls(
        const std::uint8_t* fn,
        std::uintptr_t fnRva,
        std::size_t fnLen,
        std::uintptr_t textRva,
        std::size_t textSize,
        const std::vector<pe::RuntimeFuncRange>* pdata = nullptr,
        bool requireTargetInText = true)
    {
        std::vector<DirectCall> out;
        if (!fn || fnLen < 5) return out;
        std::size_t pos = 0;
        while (pos < fnLen) {
            int ripOff = -1;
            const std::size_t len = x64::DecodeInstrLen(fn + pos, fnLen - pos, ripOff);
            if (len == 0) break;
            if (len == 5u && fn[pos] == 0xE8) {
                const std::uintptr_t siteRva = fnRva + pos;
                const std::uintptr_t tgt = DecodeRel32(siteRva + 5u, fn + pos + 1u);
                bool ok = !requireTargetInText || InRange(tgt, textRva, textSize);
                if (ok && pdata && !pdata->empty()) {
                    const pe::RuntimeFuncRange* rng = pe::FindRuntimeFunction(*pdata, tgt);
                    if (!rng || rng->beginRva != tgt) ok = false;
                }
                if (ok) {
                    out.push_back({ pos, siteRva, tgt });
                }
            }
            pos += len;
        }
        return out;
    }

    inline bool IsHookedPrologueByte(std::uint8_t b) noexcept
    {
        return b == 0xE9 || b == 0xEB || b == 0xE8 || b == 0xFF || b == 0xCC;
    }

    struct PeImageView
    {
        const std::uint8_t* imageBase = nullptr;
        pe::SectionView text{};
        pe::SectionView rdata{};
        pe::SectionView data{};
        std::vector<pe::RuntimeFuncRange> pdata;
        bool hasPeHeaders = false;
    };

    inline bool BuildImageView(const std::uint8_t* imageBase, PeImageView& out)
    {
        out = {};
        if (!imageBase) return false;
        out.imageBase = imageBase;
        out.text = pe::FindSection(imageBase, ".text");
        out.rdata = pe::FindSection(imageBase, ".rdata");
        out.data = pe::FindSection(imageBase, ".data");
        out.pdata = pe::ReadRuntimeFunctions(imageBase);
        out.hasPeHeaders = (pe::GetNtHeaders(imageBase) != nullptr);
        return out.text.data != nullptr && out.text.size > 0 && !out.pdata.empty();
    }

    // Returns a checked pointer and total byte span for a function entry at fnRva,
    // following any contiguous UNW_FLAG_CHAININFO shrink-wrapped funclets and requiring
    // the full span to remain strictly inside .text.
    inline const std::uint8_t* GetCheckedFunctionSpan(
        const PeImageView& img,
        std::uintptr_t fnRva,
        std::size_t& outLen) noexcept
    {
        outLen = 0;
        if (!img.text.data || img.pdata.empty()) return nullptr;
        auto it = std::lower_bound(
            img.pdata.begin(), img.pdata.end(), fnRva,
            [](const pe::RuntimeFuncRange& r, std::uintptr_t v) { return r.beginRva < v; });
        if (it == img.pdata.end() || it->beginRva != fnRva) return nullptr;

        std::uintptr_t endRva = it->endRva;
        auto cur = it;
        while (cur + 1 != img.pdata.end() && (cur + 1)->beginRva == endRva && (cur + 1)->chained) {
            ++cur;
            endRva = cur->endRva;
        }
        if (endRva <= fnRva) return nullptr;
        const std::size_t len = static_cast<std::size_t>(endRva - fnRva);
        if (!SpanInSection(fnRva, len, img.text)) return nullptr;
        outLen = len;
        return img.text.data + (fnRva - img.text.rva);
    }

    inline bool IsValidDataRva(const PeImageView& img, std::uintptr_t rva, std::size_t align = 4u) noexcept
    {
        if (rva == 0) return false;
        if (align > 1u && (rva & (align - 1u)) != 0) return false;
        if (img.data.data && img.data.size > 0) {
            return InRange(rva, img.data.rva, img.data.size);
        }
        if (img.rdata.data && img.rdata.size > 0) {
            return rva >= img.rdata.rva + img.rdata.size && rva < 0x10000000u;
        }
        return rva >= img.text.rva + img.text.size && rva < 0x10000000u;
    }

    // Finds every genuine E8 direct call site to targetRva, verifying each candidate lies on an
    // exact x86-64 instruction boundary inside its enclosing .pdata runtime function.
    inline std::vector<std::uintptr_t> FindCallSitesTo(const PeImageView& img, std::uintptr_t targetRva)
    {
        std::vector<std::uintptr_t> sites;
        if (!img.text.data || img.text.size < 5) return sites;
        const std::size_t limit = img.text.size - 5u;
        std::size_t i = 0;
        while (i <= limit) {
            const auto* hit = static_cast<const std::uint8_t*>(
                std::memchr(img.text.data + i, 0xE8, limit - i + 1u));
            if (!hit) break;
            i = static_cast<std::size_t>(hit - img.text.data);
            const std::uintptr_t siteRva = img.text.rva + i;
            if (DecodeRel32(siteRva + 5u, hit + 1u) == targetRva) {
                bool valid = true;
                if (!img.pdata.empty()) {
                    const pe::RuntimeFuncRange* rng = pe::FindRuntimeFunction(img.pdata, siteRva);
                    if (!rng) {
                        valid = false;
                    } else {
                        const std::size_t fnLen = static_cast<std::size_t>(rng->endRva - rng->beginRva);
                        if (!SpanInSection(rng->beginRva, fnLen, img.text)) {
                            valid = false;
                        } else {
                            const std::uint8_t* fnPtr = img.text.data + (rng->beginRva - img.text.rva);
                            valid = x64::IsInstructionBoundaryCall(
                                fnPtr, fnLen, static_cast<std::size_t>(siteRva - rng->beginRva));
                        }
                    }
                }
                if (valid) {
                    sites.push_back(siteRva);
                }
            }
            ++i;
        }
        return sites;
    }
}  // namespace sco::match

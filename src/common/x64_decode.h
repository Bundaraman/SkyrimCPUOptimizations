#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>

namespace sco::x64
{
    struct BodyVariant
    {
        std::size_t length = 0;
        std::uint64_t normHash = 0;
    };

    // Decodes the length in bytes of a single x86-64 instruction at code[0..maxLen).
    // Returns 0 on truncated or unrecognized encodings.
    // Sets outRipDispOff to the byte offset within the instruction of any 4-byte
    // RIP-relative displacement (E8 rel32, E9 rel32, or ModRM [rip + disp32]), or -1 if none.
    inline std::size_t DecodeInstrLen(
        const std::uint8_t* code,
        std::size_t maxLen,
        int& outRipDispOff) noexcept
    {
        outRipDispOff = -1;
        if (!code || maxLen == 0) return 0;

        std::size_t pos = 0;
        bool op66 = false;
        bool op67 = false;
        std::uint8_t rex = 0;

        while (pos < maxLen) {
            const std::uint8_t b = code[pos];
            if (b == 0xF0 || b == 0xF2 || b == 0xF3 || b == 0x2E || b == 0x36 ||
                b == 0x3E || b == 0x26 || b == 0x64 || b == 0x65) {
                ++pos;
            } else if (b == 0x66) {
                op66 = true;
                ++pos;
            } else if (b == 0x67) {
                op67 = true;
                ++pos;
            } else {
                break;
            }
        }
        if (pos < maxLen && code[pos] >= 0x40 && code[pos] <= 0x4F) {
            rex = code[pos++];
        }
        if (pos >= maxLen) return 0;

        const std::uint8_t op = code[pos++];

        auto parseModRM = [&](std::size_t p) -> std::size_t {
            if (p >= maxLen) return 0;
            const std::uint8_t m = code[p++];
            const std::uint8_t mod = (m >> 6) & 3u;
            const std::uint8_t rm = m & 7u;
            if (mod != 3u && rm == 4u) {
                if (p >= maxLen) return 0;
                const std::uint8_t sib = code[p++];
                if (mod == 0u && (sib & 7u) == 5u) {
                    p += 4u;
                }
            }
            if (mod == 1u) {
                p += 1u;
            } else if (mod == 2u) {
                p += 4u;
            } else if (mod == 0u && rm == 5u) {
                outRipDispOff = static_cast<int>(p);
                p += 4u;
            }
            return (p <= maxLen) ? p : 0;
        };

        // 2-byte VEX (C5) / 3-byte VEX (C4)
        if (op == 0xC5) {
            if (pos + 2u > maxLen) return 0;
            ++pos;
            const std::uint8_t vop = code[pos++];
            pos = parseModRM(pos);
            if (pos == 0) return 0;
            if (vop == 0xC2 || vop == 0xC4 || vop == 0xC5 || vop == 0xC6 ||
                (vop >= 0x70 && vop <= 0x73)) {
                ++pos;
            }
            return (pos <= maxLen) ? pos : 0;
        }
        if (op == 0xC4) {
            if (pos + 3u > maxLen) return 0;
            const std::uint8_t mm = code[pos] & 0x1Fu;
            pos += 2u;
            const std::uint8_t vop = code[pos++];
            pos = parseModRM(pos);
            if (pos == 0) return 0;
            if (mm == 3u || (mm == 1u && (vop == 0xC2 || vop == 0xC4 || vop == 0xC5 || vop == 0xC6 ||
                                          (vop >= 0x70 && vop <= 0x73)))) {
                ++pos;
            }
            return (pos <= maxLen) ? pos : 0;
        }

        // Two- and three-byte 0F escape opcodes
        if (op == 0x0F) {
            if (pos >= maxLen) return 0;
            const std::uint8_t op2 = code[pos++];
            if (op2 == 0x38) {
                if (pos >= maxLen) return 0;
                ++pos;
                return parseModRM(pos);
            }
            if (op2 == 0x3A) {
                if (pos >= maxLen) return 0;
                ++pos;
                pos = parseModRM(pos);
                return (pos != 0 && pos + 1u <= maxLen) ? (pos + 1u) : 0;
            }
            if (op2 >= 0x80 && op2 <= 0x8F) {
                // Jcc rel32 (intra-function branch; kept verbatim in body hash)
                return (pos + 4u <= maxLen) ? (pos + 4u) : 0;
            }
            if (op2 == 0x05 || op2 == 0x07 || op2 == 0x0B || op2 == 0x31 || op2 == 0x77 ||
                op2 == 0xA0 || op2 == 0xA1 || op2 == 0xA2 || op2 == 0xA8 || op2 == 0xA9 ||
                (op2 >= 0xC8 && op2 <= 0xCF)) {
                return pos;
            }
            pos = parseModRM(pos);
            if (pos == 0) return 0;
            if (op2 == 0x70 || op2 == 0x71 || op2 == 0x72 || op2 == 0x73 ||
                op2 == 0xA4 || op2 == 0xAC || op2 == 0xBA ||
                op2 == 0xC2 || op2 == 0xC4 || op2 == 0xC5 || op2 == 0xC6) {
                ++pos;
            }
            return (pos <= maxLen) ? pos : 0;
        }

        const std::size_t imm4 = (op66 && (rex & 0x08u) == 0) ? 2u : 4u;

        // 1-byte opcodes with no ModRM and no immediate
        if ((op >= 0x50 && op <= 0x5F) || (op >= 0x90 && op <= 0x99) ||
            op == 0x9C || op == 0x9D || op == 0x9E || op == 0x9F ||
            op == 0xA4 || op == 0xA5 || op == 0xA6 || op == 0xA7 ||
            op == 0xAA || op == 0xAB || op == 0xAC || op == 0xAD || op == 0xAE || op == 0xAF ||
            op == 0xC3 || op == 0xC9 || op == 0xCB || op == 0xCC || op == 0xCF ||
            op == 0xF5 || (op >= 0xF8 && op <= 0xFD)) {
            return pos;
        }

        // 1-byte opcodes with imm8 / rel8
        if (op == 0x04 || op == 0x0C || op == 0x14 || op == 0x1C || op == 0x24 || op == 0x2C ||
            op == 0x34 || op == 0x3C || op == 0x6A || op == 0xA8 || op == 0xCD ||
            (op >= 0x70 && op <= 0x7F) || (op >= 0xB0 && op <= 0xB7) ||
            (op >= 0xE0 && op <= 0xE7) || op == 0xEB) {
            return (pos + 1u <= maxLen) ? (pos + 1u) : 0;
        }

        if (op == 0xC2 || op == 0xCA) return (pos + 2u <= maxLen) ? (pos + 2u) : 0;
        if (op == 0xC8) return (pos + 3u <= maxLen) ? (pos + 3u) : 0;

        if (op == 0x05 || op == 0x0D || op == 0x15 || op == 0x1D || op == 0x25 || op == 0x2D ||
            op == 0x35 || op == 0x3D || op == 0x68 || op == 0xA9) {
            return (pos + imm4 <= maxLen) ? (pos + imm4) : 0;
        }

        if (op == 0xE8 || op == 0xE9) {
            if (pos + 4u > maxLen) return 0;
            outRipDispOff = static_cast<int>(pos);
            return pos + 4u;
        }

        if (op >= 0xB8 && op <= 0xBF) {
            const std::size_t sz = (rex & 0x08u) ? 8u : imm4;
            return (pos + sz <= maxLen) ? (pos + sz) : 0;
        }

        if (op >= 0xA0 && op <= 0xA3) {
            const std::size_t sz = op67 ? 4u : 8u;
            return (pos + sz <= maxLen) ? (pos + sz) : 0;
        }

        // Remaining 1-byte opcodes use ModRM
        if (pos >= maxLen) return 0;
        const std::uint8_t regField = (code[pos] >> 3) & 7u;
        pos = parseModRM(pos);
        if (pos == 0) return 0;

        if (op == 0x6B || op == 0x80 || op == 0x82 || op == 0x83 ||
            op == 0xC0 || op == 0xC1 || op == 0xC6) {
            ++pos;
        } else if (op == 0x69 || op == 0x81 || op == 0xC7) {
            pos += imm4;
        } else if (op == 0xF6 && (regField == 0u || regField == 1u)) {
            ++pos;
        } else if (op == 0xF7 && (regField == 0u || regField == 1u)) {
            pos += imm4;
        }
        return (pos <= maxLen) ? pos : 0;
    }

    // Computes a full-body FNV-1a-64 hash over fn[0..fnLen) while walking exact instruction
    // boundaries. Masks only 4-byte RIP-relative displacements of E8 calls, [rip+disp32]
    // operands, and out-of-function E9 tail-jumps; every opcode, register, struct-offset
    // displacement, immediate, and intra-function branch offset is hashed verbatim.
    inline bool ComputeNormalizedBodyHash(
        const std::uint8_t* fn,
        std::size_t fnLen,
        std::uint64_t& outHash) noexcept
    {
        if (!fn || fnLen == 0) return false;
        std::size_t pos = 0;
        std::uint64_t h = 0xCBF29CE484222325ull;
        while (pos < fnLen) {
            int ripOff = -1;
            const std::size_t len = DecodeInstrLen(fn + pos, fnLen - pos, ripOff);
            if (len == 0) return false;

            int maskOff = ripOff;
            if (maskOff > 0 && fn[pos + static_cast<std::size_t>(maskOff) - 1u] == 0xE9) {
                std::int32_t disp = 0;
                std::memcpy(&disp, fn + pos + static_cast<std::size_t>(maskOff), sizeof(disp));
                const std::intptr_t tgt = static_cast<std::intptr_t>(pos + len) + static_cast<std::intptr_t>(disp);
                if (tgt >= 0 && static_cast<std::size_t>(tgt) < fnLen) {
                    maskOff = -1;  // Intra-function E9 stays exact.
                }
            }

            for (std::size_t k = 0; k < len; ++k) {
                const bool masked =
                    (maskOff >= 0 &&
                     k >= static_cast<std::size_t>(maskOff) &&
                     k < static_cast<std::size_t>(maskOff) + 4u);
                const std::uint8_t b = masked ? 0u : fn[pos + k];
                h = (h ^ b) * 0x100000001B3ull;
            }
            pos += len;
        }
        outHash = h;
        return true;
    }

    template <std::size_t N>
    inline bool VerifyNormalizedBody(
        const std::uint8_t* fn,
        std::size_t fnLen,
        const BodyVariant (&variants)[N]) noexcept
    {
        bool lenAllowed = false;
        for (const auto& v : variants) {
            if (v.length == fnLen) {
                lenAllowed = true;
                break;
            }
        }
        if (!lenAllowed) return false;

        std::uint64_t hash = 0;
        if (!ComputeNormalizedBodyHash(fn, fnLen, hash)) return false;
        for (const auto& v : variants) {
            if (v.length == fnLen && v.normHash == hash) return true;
        }
        return false;
    }

    // Verifies that fn + targetOff is an exact instruction boundary starting with 0xE8.
    inline bool IsInstructionBoundaryCall(
        const std::uint8_t* fn,
        std::size_t fnLen,
        std::size_t targetOff) noexcept
    {
        if (!fn || targetOff + 5u > fnLen) return false;
        std::size_t pos = 0;
        while (pos < targetOff) {
            int ripOff = -1;
            const std::size_t len = DecodeInstrLen(fn + pos, fnLen - pos, ripOff);
            if (len == 0) return false;
            pos += len;
        }
        return pos == targetOff && fn[targetOff] == 0xE8;
    }
}  // namespace sco::x64

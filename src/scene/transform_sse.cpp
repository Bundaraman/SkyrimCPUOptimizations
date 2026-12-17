#include "transform_sse.h"

#include "../common/detour.h"
#include "../common/logger.h"
#include "../common/x64_decode.h"

#include <smmintrin.h>

#include <algorithm>
#include <cstring>

namespace sco::scene
{
    namespace
    {
        const std::uint32_t* g_renderFrameCounter = nullptr;
        IsInvalidXformFn g_niXformIsInvalid = nullptr;

        // NiAVObject field offsets used by UpdateWorldDataCore. SE/AE defaults; Skyrim VR inserts an
        // occlusion box at +0xF4, moving flags to 0x10C, lastUpdatedFrameCounter to 0x11C and flags02
        // to 0x121 (local/world/previousWorld/collision/parent are unchanged). Set from the verified match.
        std::uint32_t g_offLastFrame = 0x104;
        std::uint32_t g_offFlags = 0xF4;
        std::uint32_t g_offFlags02 = 0x109;

        // Full-body normalized variants verified across SE 1.5.97, AE 1.6.1170, AE 1.7.104.
        constexpr x64::BodyVariant kUpdateWorldVariants[] = {
            { 0x109u, 0x08E72CA3F7EB30D3ull },  // SE 1.5.97
            { 0x250u, 0x91E21C2E0946E73Full },  // AE 1.6.1170 / 1.7.104
        };
        constexpr x64::BodyVariant kUpdateWorldInternalSE[] = {
            { 0x165u, 0x6CDBD4331CBC64FFull },  // SE 1.5.97 out-of-line helper
        };
        // Skyrim VR 1.4.15 (from a live-memory dump, 2026-12-16): same instruction stream as SE 1.5.97
        // with only the NiAVObject offsets above changed (0x104->0x11C, 0x109->0x121, helper 0xF4->0x10C).
        constexpr x64::BodyVariant kUpdateWorldVariantsVR[] = {
            { 0x109u, 0xDF03AD66884A73E3ull },  // VR 1.4.15
        };
        constexpr x64::BodyVariant kUpdateWorldInternalVR[] = {
            { 0x165u, 0x2B4E3AFD762657EAull },  // VR 1.4.15 out-of-line helper
        };
        constexpr x64::BodyVariant kTransformMulVariants[] = {
            { 0x0F7u, 0x40DECB7F2560D456ull },  // SE 1.5.97
            { 0x319u, 0x13D4819B5B2167ADull },  // AE 1.6.1170
            { 0x31Eu, 0x7DC6D141EAA04A5Cull },  // AE 1.7.104
        };

        inline void CopyTransform52(float* dst, const float* src) noexcept
        {
            _mm_storeu_ps(dst + 0, _mm_loadu_ps(src + 0));
            _mm_storeu_ps(dst + 4, _mm_loadu_ps(src + 4));
            _mm_storeu_ps(dst + 8, _mm_loadu_ps(src + 8));
            dst[12] = src[12];
        }

        __declspec(noinline) float* NiTransformMulSSE_Aliased(const float* a, float* out, const float* b) noexcept
        {
            float tmp[13];
            const __m128 b0 = _mm_loadu_ps(b + 0);
            const __m128 b1 = _mm_loadu_ps(b + 3);
            const __m128 b2 = _mm_loadu_ps(b + 6);
            _mm_storeu_ps(tmp + 0, _mm_add_ps(_mm_add_ps(_mm_mul_ps(_mm_set1_ps(a[0]), b0), _mm_mul_ps(_mm_set1_ps(a[1]), b1)), _mm_mul_ps(_mm_set1_ps(a[2]), b2)));
            _mm_storeu_ps(tmp + 3, _mm_add_ps(_mm_add_ps(_mm_mul_ps(_mm_set1_ps(a[3]), b0), _mm_mul_ps(_mm_set1_ps(a[4]), b1)), _mm_mul_ps(_mm_set1_ps(a[5]), b2)));
            _mm_storeu_ps(tmp + 6, _mm_add_ps(_mm_add_ps(_mm_mul_ps(_mm_set1_ps(a[6]), b0), _mm_mul_ps(_mm_set1_ps(a[7]), b1)), _mm_mul_ps(_mm_set1_ps(a[8]), b2)));
            const __m128 bt = _mm_loadu_ps(b + 9);
            const __m128 rotT = _mm_or_ps(
                _mm_or_ps(_mm_dp_ps(_mm_loadu_ps(a + 0), bt, 0x71), _mm_dp_ps(_mm_loadu_ps(a + 3), bt, 0x72)),
                _mm_dp_ps(_mm_loadu_ps(a + 6), bt, 0x74));
            const __m128 aT = _mm_loadu_ps(a + 9);
            const __m128 sA = _mm_shuffle_ps(aT, aT, 0xFF);
            _mm_storeu_ps(tmp + 9, _mm_blend_ps(_mm_add_ps(_mm_mul_ps(rotT, sA), aT), _mm_mul_ps(sA, bt), 0x8));
            std::memcpy(out, tmp, sizeof(tmp));
            return out;
        }

        void Hook_NiAVObject_UpdateWorldData(void* self, void* updateData)
        {
            UpdateWorldDataCore(self, updateData, *g_renderFrameCounter, g_niXformIsInvalid);
        }

        bool VerifyTransformMulBody(const match::PeImageView& img, std::uintptr_t mulRva) noexcept
        {
            std::size_t len = 0;
            const std::uint8_t* fn = match::GetCheckedFunctionSpan(img, mulRva, len);
            if (!fn || !x64::VerifyNormalizedBody(fn, len, kTransformMulVariants)) return false;
            static constexpr std::uint8_t kLoadScaleB[] = { 0xF3, 0x41, 0x0F, 0x10, 0x40, 0x30 };
            static constexpr std::uint8_t kMulScaleA[] = { 0xF3, 0x0F, 0x59, 0x41, 0x30 };
            return match::FindBytes(fn, len, 0, 0x40, kLoadScaleB, sizeof(kLoadScaleB)) != match::kNotFound &&
                   match::FindBytes(fn, len, 0, 0x40, kMulScaleA, sizeof(kMulScaleA)) != match::kNotFound;
        }
    }  // namespace

    float* NiTransformMulSSE(const float* a, float* out, const float* b) noexcept
    {
        if (out == a || out == b) {
            return NiTransformMulSSE_Aliased(a, out, b);
        }
        const __m128 b0 = _mm_loadu_ps(b + 0);
        const __m128 b1 = _mm_loadu_ps(b + 3);
        const __m128 b2 = _mm_loadu_ps(b + 6);

        _mm_storeu_ps(out + 0, _mm_add_ps(
            _mm_add_ps(_mm_mul_ps(_mm_set1_ps(a[0]), b0), _mm_mul_ps(_mm_set1_ps(a[1]), b1)),
            _mm_mul_ps(_mm_set1_ps(a[2]), b2)));
        _mm_storeu_ps(out + 3, _mm_add_ps(
            _mm_add_ps(_mm_mul_ps(_mm_set1_ps(a[3]), b0), _mm_mul_ps(_mm_set1_ps(a[4]), b1)),
            _mm_mul_ps(_mm_set1_ps(a[5]), b2)));
        _mm_storeu_ps(out + 6, _mm_add_ps(
            _mm_add_ps(_mm_mul_ps(_mm_set1_ps(a[6]), b0), _mm_mul_ps(_mm_set1_ps(a[7]), b1)),
            _mm_mul_ps(_mm_set1_ps(a[8]), b2)));

        const __m128 bt = _mm_loadu_ps(b + 9);
        const __m128 rotT = _mm_or_ps(
            _mm_or_ps(_mm_dp_ps(_mm_loadu_ps(a + 0), bt, 0x71), _mm_dp_ps(_mm_loadu_ps(a + 3), bt, 0x72)),
            _mm_dp_ps(_mm_loadu_ps(a + 6), bt, 0x74));
        const __m128 aT = _mm_loadu_ps(a + 9);
        const __m128 sA = _mm_shuffle_ps(aT, aT, 0xFF);
        _mm_storeu_ps(out + 9, _mm_blend_ps(_mm_add_ps(_mm_mul_ps(rotT, sA), aT), _mm_mul_ps(sA, bt), 0x8));
        return out;
    }

    void UpdateWorldDataCore(
        void* self, void* updateData, std::uint32_t curFrame, IsInvalidXformFn isInvalid)
    {
        auto* sb = static_cast<std::uint8_t*>(self);
        auto* world = reinterpret_cast<float*>(sb + 0x7C);
        auto* prev = reinterpret_cast<float*>(sb + 0xB0);

        if (*reinterpret_cast<const std::uint32_t*>(sb + g_offLastFrame) < curFrame ||
            curFrame == 0 ||
            ((*reinterpret_cast<const std::uint32_t*>(static_cast<const std::uint8_t*>(updateData) + 4) >> 1) & 1u) != 0) {
            *reinterpret_cast<std::uint32_t*>(sb + g_offLastFrame) = curFrame;
            CopyTransform52(prev, world);
        }

        void* collision = *reinterpret_cast<void**>(sb + 0x40);
        if (!collision) {
            void* parent = *reinterpret_cast<void**>(sb + 0x30);
            if (!parent) {
                CopyTransform52(world, reinterpret_cast<const float*>(sb + 0x48));
            } else {
                const auto* parentWorld = reinterpret_cast<const float*>(
                    static_cast<const std::uint8_t*>(parent) + 0x7C);
                if (((*reinterpret_cast<const std::uint32_t*>(sb + g_offFlags) >> 9) & 1u) == 0) {
                    NiTransformMulSSE(parentWorld, world, reinterpret_cast<const float*>(sb + 0x48));
                } else {
                    CopyTransform52(world, parentWorld);
                }
            }
            // Match vanilla ucomiss/jne check so both identity (1.0f) and NaN reach IsInvalid without calling _fdclass.
            const float p0 = prev[0];
            if ((p0 == 1.0f || p0 != p0) && isInvalid && isInvalid(prev)) {
                CopyTransform52(prev, world);
            }
        } else {
            auto** cvt = *reinterpret_cast<void***>(collision);
            using ColFn = void (*)(void*, void*);
            reinterpret_cast<ColFn>(cvt[0x130 / 8])(collision, updateData);
        }

        if (sb[g_offFlags02] & 0x40u) {
            sb[g_offFlags02] &= static_cast<std::uint8_t>(~0x40u);
            CopyTransform52(prev, world);
        }
    }

    UpdateWorldDataMatch FindAndVerifyUpdateWorldData(const match::PeImageView& img)
    {
        UpdateWorldDataMatch res{};
        if (!img.text.data || img.pdata.empty()) {
            res.failReason = "missing .text or .pdata";
            return res;
        }

        // Exact 32-byte masked prologue verified 1-of-1 across SE 1.5.97, AE 1.6.1170, AE 1.7.104:
        //   push rbx; sub rsp, imm8; mov rbx, rcx; mov ecx, [rip + g_RenderFrameCounter];
        //   cmp [rbx + 0x104], ecx; jb +0x0D; test ecx, ecx; je +0x09; mov eax, [rdx+4]; shr eax, 1
        static constexpr std::int16_t kProloguePat[] = {
            0x40, 0x53,
            0x48, 0x83, 0xEC, -1,
            0x48, 0x8B, 0xD9,
            0x8B, 0x0D, -1, -1, -1, -1,
            0x39, 0x8B, 0x04, 0x01, 0x00, 0x00,
            0x72, 0x0D,
            0x85, 0xC9,
            0x74, 0x09,
            0x8B, 0x42, 0x04,
            0xD1, 0xE8,
        };
        static constexpr std::uint8_t kFlag109[] = { 0x0F, 0xB6, 0x83, 0x09, 0x01, 0x00, 0x00 };
        // Skyrim VR: cmp [rbx + 0x11C], ecx and movzx eax, byte ptr [rbx + 0x121].
        std::int16_t kProloguePatVR[std::size(kProloguePat)];
        std::copy(std::begin(kProloguePat), std::end(kProloguePat), kProloguePatVR);
        kProloguePatVR[17] = 0x1C;
        static constexpr std::uint8_t kFlag121[] = { 0x0F, 0xB6, 0x83, 0x21, 0x01, 0x00, 0x00 };

        UpdateWorldDataMatch best{};
        int matches = 0;
        for (int layout = 0; layout < 2; ++layout) {
        const bool vr = (layout == 1);
        const std::int16_t* pat = vr ? kProloguePatVR : kProloguePat;
        const std::uint8_t* flagBytes = vr ? kFlag121 : kFlag109;
        std::size_t pos = 0;
        while (pos < img.text.size) {
            const std::size_t off = match::FindMaskedPattern(
                img.text.data, img.text.size, pos, img.text.size, pat, std::size(kProloguePat));
            if (off == match::kNotFound) break;
            pos = off + 1;

            const std::uintptr_t fnRva = img.text.rva + off;
            std::size_t fnLen = 0;
            const std::uint8_t* fn = match::GetCheckedFunctionSpan(img, fnRva, fnLen);
            if (!fn || !(vr ? x64::VerifyNormalizedBody(fn, fnLen, kUpdateWorldVariantsVR)
                            : x64::VerifyNormalizedBody(fn, fnLen, kUpdateWorldVariants))) continue;

            const std::size_t flagOff = match::FindBytes(fn, fnLen, 0x60, fnLen, flagBytes, sizeof(kFlag109));
            if (flagOff == match::kNotFound) continue;

            const std::uintptr_t frameCounterRva = match::DecodeRel32(fnRva + 0x0F, fn + 0x0B);
            if (!match::IsValidDataRva(img, frameCounterRva, 4u)) continue;

            const auto calls = match::CollectDirectCalls(
                fn, fnRva, flagOff, img.text.rva, img.text.size, nullptr);

            std::uintptr_t mulRva = 0;
            std::uintptr_t isInvRva = 0;
            if (calls.size() == 2) {
                // AE 1.6.1170 / 1.7.104: direct calls to NiTransform::Mul and NiTransform::IsInvalid.
                mulRva = calls[0].targetRva;
                isInvRva = calls[1].targetRva;
            } else if (calls.size() == 1) {
                // SE 1.5.97: calls out-of-line UpdateWorldDataInternal; verify its full body too.
                const std::uintptr_t helpRva = calls[0].targetRva;
                std::size_t helpLen = 0;
                const std::uint8_t* helpFn = match::GetCheckedFunctionSpan(img, helpRva, helpLen);
                if (!helpFn || !(vr ? x64::VerifyNormalizedBody(helpFn, helpLen, kUpdateWorldInternalVR)
                                    : x64::VerifyNormalizedBody(helpFn, helpLen, kUpdateWorldInternalSE))) continue;
                const auto hCalls = match::CollectDirectCalls(
                    helpFn, helpRva, helpLen, img.text.rva, img.text.size, nullptr);
                if (hCalls.size() != 2) continue;
                mulRva = hCalls[0].targetRva;
                isInvRva = hCalls[1].targetRva;
            } else {
                continue;
            }
            if (vr && calls.size() != 1) continue;

            if (!VerifyTransformMulBody(img, mulRva)) continue;
            if (!match::InRange(isInvRva, img.text.rva, img.text.size)) continue;

            best.found = true;
            best.updateWorldRva = fnRva;
            best.transformMulRva = mulRva;
            best.isInvalidRva = isInvRva;
            best.frameCounterRva = frameCounterRva;
            best.vrLayout = vr;
            ++matches;
        }
        }

        if (matches != 1 || !best.found) {
            res.failReason = "failed to uniquely locate NiAVObject::UpdateWorldData";
            return res;
        }
        return best;
    }

    TransformMulMatch FindAndVerifyTransformMul(const match::PeImageView& img)
    {
        TransformMulMatch res{};
        const UpdateWorldDataMatch u = FindAndVerifyUpdateWorldData(img);
        if (!u.found) {
            res.failReason = u.failReason ? u.failReason : "UpdateWorldData match failed";
            return res;
        }
        res.found = true;
        res.mulRva = u.transformMulRva;
        return res;
    }

    void InstallTransformHooks(const match::PeImageView& img, const TransformConfig& cfg)
    {
        if (!cfg.transformMulSSE && !cfg.updateWorldDataSSE) {
            Log("[TransformSSE] both hooks disabled in INI");
            return;
        }
        if (!match::CpuSupportsSse41()) {
            Log("[TransformSSE] CPU lacks SSE4.1; skipping NiTransformMulSSE and NiAVObjectUpdateWorldDataSSE");
            return;
        }

        const UpdateWorldDataMatch m = FindAndVerifyUpdateWorldData(img);
        if (!m.found) {
            Log("[TransformSSE] skipped: %s", m.failReason ? m.failReason : "match failed");
            return;
        }

        const auto base = reinterpret_cast<std::uintptr_t>(img.imageBase);

        if (cfg.transformMulSSE) {
            if (hook::InstallPrologueReplace("NiTransform::operator*", base + m.transformMulRva, &NiTransformMulSSE)) {
                Log("[NiTransformMulSSE] installed prologue (+0x%llX)",
                    static_cast<unsigned long long>(m.transformMulRva));
            }
        } else {
            Log("[NiTransformMulSSE] disabled in INI");
        }

        if (cfg.updateWorldDataSSE) {
            if (m.vrLayout) {
                g_offLastFrame = 0x11C;
                g_offFlags = 0x10C;
                g_offFlags02 = 0x121;
                Log("[NiAVObjectUpdateWorldDataSSE] Skyrim VR NiAVObject layout (frame 0x11C, flags 0x10C, flags02 0x121)");
            }
            g_renderFrameCounter = reinterpret_cast<const std::uint32_t*>(base + m.frameCounterRva);
            g_niXformIsInvalid = reinterpret_cast<IsInvalidXformFn>(base + m.isInvalidRva);
            if (hook::InstallPrologueReplace(
                    "NiAVObject::UpdateWorldData", base + m.updateWorldRva, &Hook_NiAVObject_UpdateWorldData)) {
                Log("[NiAVObjectUpdateWorldDataSSE] installed prologue (+0x%llX, isInv=+0x%llX, frame=+0x%llX)",
                    static_cast<unsigned long long>(m.updateWorldRva),
                    static_cast<unsigned long long>(m.isInvalidRva),
                    static_cast<unsigned long long>(m.frameCounterRva));
            }
        } else {
            Log("[NiAVObjectUpdateWorldDataSSE] disabled in INI");
        }
    }
}  // namespace sco::scene

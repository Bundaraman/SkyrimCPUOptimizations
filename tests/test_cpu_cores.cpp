#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>

#include "common/matcher_utils.h"
#include "common/verify.h"
#include "common/x64_decode.h"
#include "culling/culling_fast_paths.h"
#include "culling/occlusion_plane_cache.h"
#include "lighting/bslight_fast_attach.h"
#include "render/dynamic_vb_cache.h"
#include "scene/scene_traversal_fast.h"
#include "scene/transform_sse.h"
#include "shaders/shader_lookup_cache.h"
#include "sync/bsrwlock_read_fast.h"

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <limits>
#include <random>
#include <thread>
#include <vector>

namespace
{
    int g_failures = 0;

    void Check(bool cond, const char* expr, int line)
    {
        if (!cond) {
            std::cerr << "FAIL line " << line << ": " << expr << "\n";
            ++g_failures;
        }
    }
#define EXPECT(x) Check((x), #x, __LINE__)

    void ScalarTransformMul(const float* a, float* out, const float* b)
    {
        float tmp[13]{};
        for (int r = 0; r < 3; ++r) {
            for (int c = 0; c < 3; ++c) {
                tmp[r * 3 + c] = a[r * 3 + 0] * b[0 * 3 + c] +
                                 a[r * 3 + 1] * b[1 * 3 + c] +
                                 a[r * 3 + 2] * b[2 * 3 + c];
            }
        }
        const float sA = a[12];
        for (int r = 0; r < 3; ++r) {
            const float dot = a[r * 3 + 0] * b[9] + a[r * 3 + 1] * b[10] + a[r * 3 + 2] * b[11];
            tmp[9 + r] = dot * sA + a[9 + r];
        }
        tmp[12] = sA * b[12];
        std::memcpy(out, tmp, sizeof(tmp));
    }

    void TestAuditSampler()
    {
        sco::verify::AuditConfig cfg{ 4, 8 };
        EXPECT(sco::verify::ShouldSample(1, cfg));
        EXPECT(sco::verify::ShouldSample(4, cfg));
        EXPECT(!sco::verify::ShouldSample(5, cfg));
        EXPECT(sco::verify::ShouldSample(8, cfg));
        EXPECT(!sco::verify::ShouldSample(9, cfg));

        sco::verify::AuditConfig nonPow2{ 2, 5 };
        EXPECT(sco::verify::ShouldSample(1, nonPow2));
        EXPECT(sco::verify::ShouldSample(2, nonPow2));
        EXPECT(!sco::verify::ShouldSample(3, nonPow2));
        EXPECT(sco::verify::ShouldSample(5, nonPow2));
        EXPECT(sco::verify::ShouldSample(10, nonPow2));

        sco::verify::AuditConfig off{ 2, 0 };
        EXPECT(sco::verify::ShouldSample(2, off));
        EXPECT(!sco::verify::ShouldSample(3, off));
    }

    void TestNiTransformMulSSE()
    {
        if (!sco::match::CpuSupportsSse41()) {
            std::cout << "test_cpu_cores: SKIPPED NiTransformMulSSE (CPU lacks SSE4.1)\n";
            return;
        }
        std::mt19937 rng(0x5EED1234u);
        std::uniform_real_distribution<float> dist(-50.0f, 50.0f);

        for (int iter = 0; iter < 500; ++iter) {
            float a[16]{}, b[16]{};
            for (int i = 0; i < 13; ++i) {
                a[i] = dist(rng);
                b[i] = dist(rng);
            }
            float ref[13]{}, got[16]{};
            ScalarTransformMul(a, ref, b);

            float* ret = sco::scene::NiTransformMulSSE(a, got, b);
            EXPECT(ret == got);
            for (int i = 0; i < 13; ++i) {
                const float tol = 1e-3f * (1.0f + std::fabs(ref[i]));
                EXPECT(std::fabs(got[i] - ref[i]) <= tol);
            }

            float aAlias[16]{};
            std::memcpy(aAlias, a, sizeof(aAlias));
            EXPECT(sco::scene::NiTransformMulSSE(aAlias, aAlias, b) == aAlias);
            for (int i = 0; i < 13; ++i) {
                const float tol = 1e-3f * (1.0f + std::fabs(ref[i]));
                EXPECT(std::fabs(aAlias[i] - ref[i]) <= tol);
            }

            float bAlias[16]{};
            std::memcpy(bAlias, b, sizeof(bAlias));
            EXPECT(sco::scene::NiTransformMulSSE(a, bAlias, bAlias) == bAlias);
            for (int i = 0; i < 13; ++i) {
                const float tol = 1e-3f * (1.0f + std::fabs(ref[i]));
                EXPECT(std::fabs(bAlias[i] - ref[i]) <= tol);
            }
        }
    }

    // ---- BSLightFastAttach tests ----
    int g_lightFallbackCalls = 0;
    std::uint8_t g_canAffectReturn = 1;

    std::uint8_t FakeCanAffect(void*, void*) { return g_canAffectReturn; }
    void FakeAddLight(void*, void*, void*) { ++g_lightFallbackCalls; }

    void TestBSLightFastAttach()
    {
        struct FakeListNode
        {
            FakeListNode* next;
            FakeListNode* prev;
            void* geom;
        };

        std::uint8_t light[0x80]{};
        std::uint8_t lightOther1[0x80]{};
        std::uint8_t lightOther2[0x80]{};
        std::uint8_t geom[0x140]{};
        std::uint8_t shaderProp[0x80]{};
        std::uint8_t lightData[0x40]{};
        void* lightArr[4]{};

        auto setPtr = [](std::uint8_t* base, std::size_t off, void* ptr) {
            std::memcpy(base + off, &ptr, sizeof(ptr));
        };
        auto setU32 = [](std::uint8_t* base, std::size_t off, std::uint32_t v) {
            std::memcpy(base + off, &v, sizeof(v));
        };
        auto setI32 = [](std::uint8_t* base, std::size_t off, std::int32_t v) {
            std::memcpy(base + off, &v, sizeof(v));
        };
        auto getI32 = [](const std::uint8_t* base, std::size_t off) {
            std::int32_t v = 0;
            std::memcpy(&v, base + off, sizeof(v));
            return v;
        };

        // 1. NoProp (null shaderProp, then null lightData)
        auto res = sco::lighting::TryFastAttachLight(light, geom, &FakeCanAffect, &FakeAddLight, false);
        EXPECT(res.kind == sco::lighting::LightAttachOutcome::Kind::NoProp);
        setPtr(geom, 0x128, shaderProp);
        res = sco::lighting::TryFastAttachLight(light, geom, &FakeCanAffect, &FakeAddLight, false);
        EXPECT(res.kind == sco::lighting::LightAttachOutcome::Kind::NoProp);
        setPtr(shaderProp, 0x70, lightData);

        // 2. MarkerNonNull
        setPtr(light, 0x68, lightOther1);
        res = sco::lighting::TryFastAttachLight(light, geom, &FakeCanAffect, &FakeAddLight, false);
        EXPECT(res.kind == sco::lighting::LightAttachOutcome::Kind::MarkerNonNull);
        setPtr(light, 0x68, nullptr);

        // 3. Miss (not in array)
        lightArr[0] = lightOther1;
        setPtr(lightData, 0x00, lightArr);
        setU32(lightData, 0x10, 1u);
        setI32(lightData, 0x18, 0);
        res = sco::lighting::TryFastAttachLight(light, geom, &FakeCanAffect, &FakeAddLight, false);
        EXPECT(res.kind == sco::lighting::LightAttachOutcome::Kind::Miss);

        // 4. CannotAffect
        lightArr[0] = lightOther1;
        lightArr[1] = light;
        setU32(lightData, 0x10, 2u);
        g_canAffectReturn = 0;
        res = sco::lighting::TryFastAttachLight(light, geom, &FakeCanAffect, &FakeAddLight, true);
        EXPECT(res.kind == sco::lighting::LightAttachOutcome::Kind::CannotAffect);
        g_canAffectReturn = 1;

        // 5. Verification Mismatch when not in BSLight linked list
        res = sco::lighting::TryFastAttachLight(light, geom, &FakeCanAffect, &FakeAddLight, true);
        EXPECT(res.kind == sco::lighting::LightAttachOutcome::Kind::Mismatch);
        EXPECT(res.verified);

        // Wire linked list node containing geom
        FakeListNode n1{ nullptr, nullptr, geom };
        FakeListNode n0{ &n1, nullptr, lightOther1 };
        setPtr(light, 0x18, &n0);

        // 6. FastNoop (activeIdx == -1)
        setI32(lightData, 0x18, -1);
        res = sco::lighting::TryFastAttachLight(light, geom, &FakeCanAffect, &FakeAddLight, true);
        EXPECT(res.kind == sco::lighting::LightAttachOutcome::Kind::FastNoop);
        EXPECT(res.verified && res.verifySteps == 2);

        // 7. FastSameSlot (foundIdx == activeIdx)
        lightArr[0] = lightOther1;
        lightArr[1] = light;
        lightArr[2] = lightOther2;
        setU32(lightData, 0x10, 3u);
        setI32(lightData, 0x18, 1);
        res = sco::lighting::TryFastAttachLight(light, geom, &FakeCanAffect, &FakeAddLight, true);
        EXPECT(res.kind == sco::lighting::LightAttachOutcome::Kind::FastSameSlot);
        EXPECT(getI32(lightData, 0x18) == 2);

        // 8. FastRotate (foundIdx > activeIdx)
        lightArr[0] = lightOther1;
        lightArr[1] = lightOther2;
        lightArr[2] = light;
        setU32(lightData, 0x10, 3u);
        setI32(lightData, 0x18, 0);
        res = sco::lighting::TryFastAttachLight(light, geom, &FakeCanAffect, &FakeAddLight, true);
        EXPECT(res.kind == sco::lighting::LightAttachOutcome::Kind::FastRotate);
        EXPECT(lightArr[0] == light && lightArr[1] == lightOther1 && lightArr[2] == lightOther2);
        EXPECT(getI32(lightData, 0x18) == 1);

        // 9. FallbackDup (foundIdx < activeIdx)
        g_lightFallbackCalls = 0;
        lightArr[0] = light;
        lightArr[1] = lightOther1;
        setU32(lightData, 0x10, 2u);
        setI32(lightData, 0x18, 1);
        res = sco::lighting::TryFastAttachLight(light, geom, &FakeCanAffect, &FakeAddLight, true);
        EXPECT(res.kind == sco::lighting::LightAttachOutcome::Kind::FallbackDup);
        EXPECT(g_lightFallbackCalls == 1);
    }

    // ---- OcclusionPlaneCache tests ----
    int g_occBuildCalls = 0;
    bool g_occMutateDiverge = false;

    void FakeBuildOccFrustum(void* plane, const float* cam)
    {
        ++g_occBuildCalls;
        auto* p = static_cast<std::uint8_t*>(plane);
        // Clear dirty byte at +0x44
        p[0x44] = 0;

        // Deterministic output planes at +0x50..0x5F and +0x70..0xB3
        float base = cam[0] + cam[1] * 2.0f + cam[2] * 3.0f + (g_occMutateDiverge ? 99.0f : 0.0f);
        for (std::size_t off = 0x50; off < 0x60; off += 4) {
            const float v = base + static_cast<float>(off);
            std::memcpy(p + off, &v, 4);
        }
        for (std::size_t off = 0x70; off < 0xB4; off += 4) {
            const float v = base + static_cast<float>(off);
            std::memcpy(p + off, &v, 4);
        }
    }

    void TestOcclusionPlaneCache()
    {
        std::uint8_t a[52]{}, b[52]{};
        for (std::size_t i = 0; i < 52; ++i) a[i] = b[i] = static_cast<std::uint8_t>(i * 3u + 1u);
        EXPECT(sco::culling::FastEq52(a, b));
        for (std::size_t i = 0; i < 52; ++i) {
            b[i] ^= 0x80u;
            EXPECT(!sco::culling::FastEq52(a, b));
            b[i] ^= 0x80u;
        }

        std::uint8_t plane[0x100]{};
        std::uint8_t snapA[16]{}, snapB[68]{};
        for (std::size_t i = 0; i < sizeof(plane); ++i) plane[i] = static_cast<std::uint8_t>(i);
        std::memcpy(snapA, plane + 0x50, 16);
        std::memcpy(snapB, plane + 0x70, 68);
        EXPECT(sco::culling::FastEq84(snapA, snapB, plane + 0x50, plane + 0x70));
        for (std::size_t off : { std::size_t{ 0x50 }, std::size_t{ 0x5F }, std::size_t{ 0x70 },
                                 std::size_t{ 0x8F }, std::size_t{ 0xAF }, std::size_t{ 0xB0 }, std::size_t{ 0xB3 } }) {
            plane[off] ^= 0x01u;
            EXPECT(!sco::culling::FastEq84(snapA, snapB, plane + 0x50, plane + 0x70));
            plane[off] ^= 0x01u;
        }
        // Swapping two 16-byte plane blocks MUST fail exact comparison (no XOR collision).
        std::uint8_t swappedB[68]{};
        std::memcpy(swappedB, snapB, 68);
        std::memcpy(swappedB, snapB + 16, 16);
        std::memcpy(swappedB + 16, snapB, 16);
        EXPECT(!sco::culling::FastEq84(snapA, snapB, snapA, swappedB));

        sco::culling::OccCacheEntry table[sco::culling::kOccCacheSize]{};
        std::memset(plane, 0, sizeof(plane));
        const float cam[3] = { 10.0f, -20.0f, 5.0f };
        g_occBuildCalls = 0;
        g_occMutateDiverge = false;

        // Dirty miss
        plane[0x44] = 1;
        auto r1 = sco::culling::LookupOrBuildOccFrustum(table, plane, cam, &FakeBuildOccFrustum, false);
        EXPECT(!r1.hit && r1.dirtyMiss && g_occBuildCalls == 1);

        // Warm hit without verification
        auto r2 = sco::culling::LookupOrBuildOccFrustum(table, plane, cam, &FakeBuildOccFrustum, false);
        EXPECT(r2.hit && !r2.verified && !r2.mismatch && g_occBuildCalls == 1);

        // Warm hit with verification (matching)
        auto r3 = sco::culling::LookupOrBuildOccFrustum(table, plane, cam, &FakeBuildOccFrustum, true);
        EXPECT(r3.hit && r3.verified && !r3.mismatch && g_occBuildCalls == 2);

        // External output corruption (including swapped 16-byte planes) -> outDiffMiss
        std::uint8_t tmp16[16]{};
        std::memcpy(tmp16, plane + 0x70, 16);
        std::memcpy(plane + 0x70, plane + 0x80, 16);
        std::memcpy(plane + 0x80, tmp16, 16);
        auto r4 = sco::culling::LookupOrBuildOccFrustum(table, plane, cam, &FakeBuildOccFrustum, false);
        EXPECT(!r4.hit && r4.outDiffMiss && g_occBuildCalls == 3);

        // Verification mismatch when vanilla produces divergent output
        g_occMutateDiverge = true;
        auto r5 = sco::culling::LookupOrBuildOccFrustum(table, plane, cam, &FakeBuildOccFrustum, true);
        EXPECT(r5.hit && r5.verified && r5.mismatch && g_occBuildCalls == 4);
        g_occMutateDiverge = false;
    }

    // ---- ShaderLookupCache tests ----
    void TestShaderLookupCache()
    {
        struct FakeShaderObj
        {
            std::uint32_t id;
            std::uint32_t tag;
        };

        FakeShaderObj s1{ 0x101u, 1u };
        FakeShaderObj s2{ 0x105u, 2u };  // collides with s1 mod 4
        FakeShaderObj s3{ 0x109u, 3u };  // collides with s1, s2 mod 4
        FakeShaderObj s4{ 0x102u, 4u };

        sco::shaders::ShaderBucket sentinel{ nullptr, nullptr };
        sco::shaders::ShaderBucket table[4]{};
        sco::shaders::ShaderBucket chainNode2{ &s3, &sentinel };
        sco::shaders::ShaderBucket chainNode1{ &s2, &chainNode2 };
        table[1] = { &s1, &chainNode1 };
        table[2] = { &s4, &sentinel };

        std::uint8_t bsShader[0x90]{};
        const std::uint32_t cap = 4u;
        std::uint32_t freeCount = 1u;
        auto* sentPtr = &sentinel;
        auto* tblPtr = table;
        std::memcpy(bsShader + 0x34, &cap, 4);
        std::memcpy(bsShader + 0x38, &freeCount, 4);
        std::memcpy(bsShader + 0x40, &sentPtr, sizeof(sentPtr));
        std::memcpy(bsShader + 0x50, &tblPtr, sizeof(tblPtr));

        sco::shaders::ShaderBucket* foundBucket = nullptr;
        EXPECT(sco::shaders::WalkShaderMap(bsShader, 0x34, 0x40, 0x50, 0x101u, foundBucket) == &s1);
        EXPECT(sco::shaders::WalkShaderMap(bsShader, 0x34, 0x40, 0x50, 0x109u, foundBucket) == &s3);
        EXPECT(sco::shaders::WalkShaderMap(bsShader, 0x34, 0x40, 0x50, 0x100u, foundBucket) == nullptr);
        EXPECT(sco::shaders::WalkShaderMap(bsShader, 0x34, 0x40, 0x50, 0x10Du, foundBucket) == nullptr);

        sco::shaders::ShaderCacheSlot mru{};
        std::vector<sco::shaders::ShaderCacheSet> setsVec(sco::shaders::kShaderSets);
        auto& sets = *reinterpret_cast<sco::shaders::ShaderCacheSet (*)[sco::shaders::kShaderSets]>(setsVec.data());

        // Cold miss -> populates MRU & set
        auto o1 = sco::shaders::LookupShaderStageCached(bsShader, 0x34, 0x40, 0x50, 0x109u, mru, sets, true);
        EXPECT(o1.value == &s3 && !o1.cacheHit && !o1.mismatch);

        // MRU hit + verified
        auto o2 = sco::shaders::LookupShaderStageCached(bsShader, 0x34, 0x40, 0x50, 0x109u, mru, sets, true);
        EXPECT(o2.value == &s3 && o2.cacheHit && o2.verified && !o2.mismatch);

        // Different key -> miss, updates MRU; then first key hits 2-way set
        auto o3 = sco::shaders::LookupShaderStageCached(bsShader, 0x34, 0x40, 0x50, 0x102u, mru, sets, false);
        EXPECT(o3.value == &s4 && !o3.cacheHit);
        auto o4 = sco::shaders::LookupShaderStageCached(bsShader, 0x34, 0x40, 0x50, 0x109u, mru, sets, true);
        EXPECT(o4.value == &s3 && o4.cacheHit && o4.verified && !o4.mismatch);

        // Unsampled stale-entry invalidation: removing chainNode2 updates freeCount -> cache misses
        // automatically even with runVerification == false!
        chainNode1.next = &sentinel;
        freeCount = 2u;
        std::memcpy(bsShader + 0x38, &freeCount, 4);
        auto o5 = sco::shaders::LookupShaderStageCached(bsShader, 0x34, 0x40, 0x50, 0x109u, mru, sets, false);
        EXPECT(!o5.cacheHit && o5.value == nullptr && !o5.mismatch);

        // Re-link and verify sampled mismatch check still catches silent corruption when freeCount is unchanged.
        chainNode1.next = &chainNode2;
        freeCount = 1u;
        std::memcpy(bsShader + 0x38, &freeCount, 4);
        auto o6 = sco::shaders::LookupShaderStageCached(bsShader, 0x34, 0x40, 0x50, 0x109u, mru, sets, false);
        EXPECT(o6.value == &s3);
        chainNode1.next = &sentinel;  // Corrupt link without updating freeCount
        auto o7 = sco::shaders::LookupShaderStageCached(bsShader, 0x34, 0x40, 0x50, 0x109u, mru, sets, true);
        EXPECT(o7.cacheHit && o7.verified && o7.mismatch && o7.value == nullptr);
    }

    // ---- DynamicVBFrameCache tests ----
    struct FakeDynVBEnv
    {
        std::vector<std::uint8_t> ringBuf = std::vector<std::uint8_t>(4096, 0);
        std::uint32_t frame = 10;
        std::uint32_t curIdx = 0;
        std::uint32_t curOff = 0;
        std::uint32_t mapCalls = 0;
        bool forceWrapNextMap = false;
        bool failNextMap = false;
    };

    struct FakeDynShape
    {
        std::uint8_t pad[0x170]{};
        std::uint32_t dataSize = 0;
        std::vector<std::uint8_t> verts;
    };

    void* FakeMapDynVB(void* renderer, std::uint32_t size, std::uint32_t* outOffset)
    {
        auto* env = static_cast<FakeDynVBEnv*>(renderer);
        ++env->mapCalls;
        if (env->failNextMap) {
            env->failNextMap = false;
            *outOffset = 0;
            return nullptr;
        }
        if (env->forceWrapNextMap || env->curOff + size > env->ringBuf.size()) {
            env->forceWrapNextMap = false;
            env->curIdx = (env->curIdx + 1u) % 3u;
            env->curOff = 0;
        }
        *outOffset = env->curOff;
        void* p = env->ringBuf.data() + env->curOff;
        env->curOff += size;
        return p;
    }

    void FakeUnmapDynVB(void*, void*) {}
    void* FakeLockShape(void* shape) { return static_cast<FakeDynShape*>(shape)->verts.data(); }
    void FakeUnlockShape(void*) {}

    void TestDynamicVBCache()
    {
        std::vector<std::uint8_t> buf(257, 0);
        for (std::size_t i = 0; i < buf.size(); ++i) {
            buf[i] = static_cast<std::uint8_t>((i * 73u + 19u) & 0xFFu);
        }
        EXPECT(sco::render::FastHashDynData(buf.data(), 0) == 0);
        const std::uint64_t base = sco::render::FastHashDynData(buf.data(), static_cast<std::uint32_t>(buf.size()));
        EXPECT(base == sco::render::FastHashDynData(buf.data(), static_cast<std::uint32_t>(buf.size())));
        for (std::size_t pos : { std::size_t{ 0 }, std::size_t{ 15 }, std::size_t{ 16 }, std::size_t{ 31 },
                                 std::size_t{ 32 }, std::size_t{ 127 }, std::size_t{ 248 }, std::size_t{ 256 } }) {
            buf[pos] ^= 0x01u;
            EXPECT(sco::render::FastHashDynData(buf.data(), static_cast<std::uint32_t>(buf.size())) != base);
            buf[pos] ^= 0x01u;
        }
        // Order sensitivity: swapping two complete 32-byte blocks MUST change the hash.
        std::vector<std::uint8_t> swapped = buf;
        std::memcpy(swapped.data(), buf.data() + 32, 32);
        std::memcpy(swapped.data() + 32, buf.data(), 32);
        EXPECT(sco::render::FastHashDynData(swapped.data(), static_cast<std::uint32_t>(swapped.size())) != base);

        FakeDynVBEnv env{};
        sco::render::DynVBHostCallbacks host{};
        host.mapDynVB = &FakeMapDynVB;
        host.unmapDynVB = &FakeUnmapDynVB;
        host.lockShape = &FakeLockShape;
        host.unlockShape = &FakeUnlockShape;
        host.renderer = &env;
        host.frameCounter = &env.frame;
        host.curBufIdx = &env.curIdx;
        host.curBufOffset = &env.curOff;
        host.dataSizeOffset = offsetof(FakeDynShape, dataSize);

        FakeDynShape shape{};
        shape.verts.resize(128, 0x5Au);
        shape.dataSize = 128u;

        sco::render::DynVBCacheCore cache{};
        cache.Reset();
        sco::verify::AuditConfig audit{ 0, 1 };  // SampleEvery=1 must check EVERY hit even past CompareFirst=0!
        std::atomic<bool> enabled{ true };

        // 1. Failed map (dst == nullptr) must NOT cache!
        env.failNextMap = true;
        std::uint32_t outOff = 0xFFFFFFFFu;
        cache.Upload(&shape, &outOff, host, audit, enabled, false);
        EXPECT(env.mapCalls == 1u && cache.SnapshotStats().misses == 1u);

        // 2. Cold miss -> uploads
        outOff = 0xFFFFFFFFu;
        cache.Upload(&shape, &outOff, host, audit, enabled, false);
        EXPECT(outOff == 0u && env.mapCalls == 2u && cache.SnapshotStats().misses == 2u && cache.SnapshotStats().hits == 0u);

        // 3. Same frame -> cache HIT + verified (SampleEvery=1 with CompareFirst=0)
        outOff = 0xFFFFFFFFu;
        cache.Upload(&shape, &outOff, host, audit, enabled, false);
        EXPECT(outOff == 0u && env.mapCalls == 2u && cache.SnapshotStats().hits == 1u &&
               cache.SnapshotStats().checks == 1u && cache.SnapshotStats().mismatches == 0u &&
               cache.SnapshotStats().bytesSaved == 128u);

        // 4. Zero-byte payload is never cached as a copied entry and causes 0 false mismatches.
        FakeDynShape emptyShape{};
        emptyShape.verts.resize(16, 0);
        emptyShape.dataSize = 0u;
        cache.Upload(&emptyShape, &outOff, host, audit, enabled, false);
        cache.Upload(&emptyShape, &outOff, host, audit, enabled, false);
        EXPECT(cache.SnapshotStats().mismatches == 0u && enabled.load());

        // 5. Frame advance -> MISS
        ++env.frame;
        const std::uint32_t mapsBeforeAdv = env.mapCalls;
        cache.Upload(&shape, &outOff, host, audit, enabled, false);
        EXPECT(env.mapCalls == mapsBeforeAdv + 1u);

        // 6. Wrap DURING mapDynVB -> updates wrapGen, next call HITS!
        ++env.frame;
        env.forceWrapNextMap = true;
        const std::uint64_t wrapsBefore = cache.SnapshotStats().wraps;
        cache.Upload(&shape, &outOff, host, audit, enabled, false);
        EXPECT(outOff == 0u && cache.SnapshotStats().wraps == wrapsBefore + 1u);
        const std::uint32_t mapsAfterWrap = env.mapCalls;
        cache.Upload(&shape, &outOff, host, audit, enabled, false);
        EXPECT(outOff == 0u && env.mapCalls == mapsAfterWrap);

        // 7. External Invalidate() (kPreLoadGame/kNewGame) -> forces MISS on same frame
        cache.Invalidate();
        cache.Upload(&shape, &outOff, host, audit, enabled, false);
        EXPECT(env.mapCalls == mapsAfterWrap + 1u);

        // 8. In-place mutation without frame/wrap change -> SampleEvery=1 catches MISMATCH & disables cache!
        shape.verts[17] ^= 0xFFu;
        const std::uint32_t mapsBeforeMismatch = env.mapCalls;
        cache.Upload(&shape, &outOff, host, audit, enabled, false);
        EXPECT(cache.SnapshotStats().mismatches == 1u && !enabled.load() && env.mapCalls == mapsBeforeMismatch + 1u);
    }

    // ---- Culling fast cores tests ----
    struct CullCallbackTrace
    {
        int calls = 0;
        std::uint32_t maskDuringCall = 0;
        std::uint32_t alphaDuringCall = 0;
    };
    CullCallbackTrace g_cullTrace{};

    void FakeOnVisible(void*, void* culler, std::uint32_t alpha)
    {
        ++g_cullTrace.calls;
        std::memcpy(&g_cullTrace.maskDuringCall, static_cast<const std::uint8_t*>(culler) + 0x9C, 4);
        g_cullTrace.alphaDuringCall = alpha;
    }

    void FakeOnVisibleMutateMask(void*, void* culler, std::uint32_t alpha)
    {
        ++g_cullTrace.calls;
        std::memcpy(&g_cullTrace.maskDuringCall, static_cast<const std::uint8_t*>(culler) + 0x9C, 4);
        g_cullTrace.alphaDuringCall = alpha;
        // Mutate +0x9C inside OnVisible to verify unconditional restore.
        const std::uint32_t clobbered = 0x3Fu;
        std::memcpy(static_cast<std::uint8_t*>(culler) + 0x9C, &clobbered, 4);
    }

    void TestCullingFastCores()
    {
        std::uint8_t bound[0x40]{};
        std::uint8_t planes[0x70]{};
        auto setF = [](std::uint8_t* p, std::size_t off, float v) { std::memcpy(p + off, &v, 4); };
        auto setU32 = [](std::uint8_t* p, std::size_t off, std::uint32_t v) { std::memcpy(p + off, &v, 4); };
        auto getU32 = [](const std::uint8_t* p, std::size_t off) {
            std::uint32_t v = 0;
            std::memcpy(&v, p + off, 4);
            return v;
        };

        setF(bound, 0x1C, 0.0f); setF(bound, 0x20, 0.0f); setF(bound, 0x24, 10.0f);
        setF(bound, 0x2C, 2.0f); setF(bound, 0x30, 2.0f); setF(bound, 0x34, 2.0f);

        setF(planes, 0x00, 0.0f); setF(planes, 0x04, 0.0f); setF(planes, 0x08, 1.0f); setF(planes, 0x0C, 5.0f);
        setF(planes, 0x10, 0.0f); setF(planes, 0x14, 0.0f); setF(planes, 0x18, -1.0f); setF(planes, 0x1C, -20.0f);

        setU32(planes, 0x60, 0u);
        EXPECT(sco::culling::BSBoundTestFrustumFast(bound, planes) == 1);
        setU32(planes, 0x60, 0x3u);
        EXPECT(sco::culling::BSBoundTestFrustumFast(bound, planes) == 1);
        setF(bound, 0x24, 2.0f);
        EXPECT(sco::culling::BSBoundTestFrustumFast(bound, planes) == 0);
        // NaN bound must be culled (return 0), matching vanilla behavior.
        setF(bound, 0x24, std::numeric_limits<float>::quiet_NaN());
        EXPECT(sco::culling::BSBoundTestFrustumFast(bound, planes) == 0);

        // NiCullProcessFastCore tests
        std::uint8_t culler[0x130]{};
        std::uint8_t obj[0x100]{};
        culler[0x11D] = 1;  // update visibility bit 0x04000000
        culler[0x120] = 1;  // allow clearing fully-inside plane bits
        // Plane 0: +Z >= 5
        setF(culler, 0x3C + 0x00, 0.0f); setF(culler, 0x3C + 0x04, 0.0f);
        setF(culler, 0x3C + 0x08, 1.0f); setF(culler, 0x3C + 0x0C, 5.0f);
        // Plane 1: -Z >= -20
        setF(culler, 0x3C + 0x10, 0.0f); setF(culler, 0x3C + 0x14, 0.0f);
        setF(culler, 0x3C + 0x18, -1.0f); setF(culler, 0x3C + 0x1C, -20.0f);

        // Sphere centered at (0,0,19), radius 2 -> fully inside plane 0 (dist=14 >= 2), straddling plane 1 (dist=1 < 2)
        setF(obj, 0xE4, 0.0f); setF(obj, 0xE8, 0.0f); setF(obj, 0xEC, 19.0f); setF(obj, 0xF0, 2.0f);
        setU32(obj, 0xF4, 0u);
        setU32(culler, 0x9C, 0x3u);
        g_cullTrace = {};
        sco::culling::NiCullProcessFastCore(culler, obj, 0x42u, &FakeOnVisible);
        EXPECT(g_cullTrace.calls == 1);
        EXPECT(g_cullTrace.maskDuringCall == 0x2u);  // plane 0 cleared, plane 1 kept
        EXPECT(g_cullTrace.alphaDuringCall == 0x42u);
        EXPECT(getU32(culler, 0x9C) == 0x3u);        // mask restored
        EXPECT((getU32(obj, 0xF4) & 0x04000000u) != 0u);

        // Unconditional mask restore even when mask == savedMask (e.g. savedMask == 0) and callback mutates +0x9C!
        setU32(culler, 0x9C, 0u);
        g_cullTrace = {};
        sco::culling::NiCullProcessFastCore(culler, obj, 0x77u, &FakeOnVisibleMutateMask);
        EXPECT(g_cullTrace.calls == 1);
        EXPECT(getU32(culler, 0x9C) == 0u);

        // Move sphere outside plane 0: z = 1, radius = 2 -> dist = -4 <= -2 -> culled!
        setU32(culler, 0x9C, 0x3u);
        setF(obj, 0xEC, 1.0f);
        g_cullTrace = {};
        sco::culling::NiCullProcessFastCore(culler, obj, 0x42u, &FakeOnVisible);
        EXPECT(g_cullTrace.calls == 0);
        EXPECT((getU32(obj, 0xF4) & 0x04000000u) == 0u);
        EXPECT(getU32(culler, 0x9C) == 0x3u);
    }

    // ---- NiNode::OnVisible child-array reallocation regression test ----
    struct ReallocTestCtx
    {
        std::uint8_t* nodeBytes = nullptr;
        void** secondArr = nullptr;
        std::vector<void*> visited;
    };
    ReallocTestCtx* g_reallocCtx = nullptr;

    void FakeCullerProcessForRealloc(void*, void* child, std::uint32_t)
    {
        g_reallocCtx->visited.push_back(child);
        if (g_reallocCtx->visited.size() == 1) {
            // Reallocate node's child array pointer mid-traversal!
            std::memcpy(g_reallocCtx->nodeBytes + 0x118, &g_reallocCtx->secondArr, sizeof(void**));
        }
    }

    void TestNiNodeOnVisibleRealloc()
    {
        std::uint8_t node[0x130]{};
        std::uint8_t childA[0x130]{};
        std::uint8_t childB[0x130]{};
        std::uint8_t childC[0x130]{};
        std::uint8_t childBNew[0x130]{};

        void* arr1[3] = { childA, childB, childC };
        void* arr2[3] = { childA, childBNew, childC };
        void** pArr1 = arr1;
        const float rad = 1.0f;
        const std::uint16_t cnt = 3u;
        std::memcpy(node + 0xF0, &rad, 4);
        std::memcpy(node + 0x118, &pArr1, sizeof(pArr1));
        std::memcpy(node + 0x122, &cnt, 2);

        void* vtbl[0xC0 / 8]{};
        vtbl[0xB0 / 8] = reinterpret_cast<void*>(&FakeCullerProcessForRealloc);
        void* cullerObj = static_cast<void*>(vtbl);

        ReallocTestCtx ctx{ node, arr2, {} };
        g_reallocCtx = &ctx;
        sco::scene::NiNodeOnVisibleFast(node, &cullerObj, 0);
        g_reallocCtx = nullptr;

        EXPECT(ctx.visited.size() == 3);
        EXPECT(ctx.visited[0] == childA);
        EXPECT(ctx.visited[1] == childBNew);  // Must see relocated array element!
        EXPECT(ctx.visited[2] == childC);
    }

    // ---- x64 decoder tests ----
    void TestX64Decoder()
    {
        // lea rcx, [rip + 0x1234]; call +0x5678; mov eax, [rbx+0x128]; ret
        const std::uint8_t seq1[] = {
            0x48, 0x8D, 0x0D, 0x34, 0x12, 0x00, 0x00,
            0xE8, 0x78, 0x56, 0x00, 0x00,
            0x8B, 0x83, 0x28, 0x01, 0x00, 0x00,
            0xC3,
        };
        const std::uint8_t seq2[] = {
            0x48, 0x8D, 0x0D, 0x99, 0x88, 0x77, 0x00,  // different RIP disp -> same hash!
            0xE8, 0x11, 0x22, 0x33, 0x00,              // different call rel32 -> same hash!
            0x8B, 0x83, 0x28, 0x01, 0x00, 0x00,        // same struct offset +0x128
            0xC3,
        };
        const std::uint8_t seq3[] = {
            0x48, 0x8D, 0x0D, 0x34, 0x12, 0x00, 0x00,
            0xE8, 0x78, 0x56, 0x00, 0x00,
            0x8B, 0x83, 0x30, 0x01, 0x00, 0x00,        // changed struct offset +0x130 -> MUST differ!
            0xC3,
        };
        std::uint64_t h1 = 0, h2 = 0, h3 = 0;
        EXPECT(sco::x64::ComputeNormalizedBodyHash(seq1, sizeof(seq1), h1));
        EXPECT(sco::x64::ComputeNormalizedBodyHash(seq2, sizeof(seq2), h2));
        EXPECT(sco::x64::ComputeNormalizedBodyHash(seq3, sizeof(seq3), h3));
        EXPECT(h1 == h2 && h1 != h3);
        EXPECT(sco::x64::IsInstructionBoundaryCall(seq1, sizeof(seq1), 7u));
        EXPECT(!sco::x64::IsInstructionBoundaryCall(seq1, sizeof(seq1), 3u));
    }

    // ---- BSRWLockReadFast executable x86-64 machine-code + unwind + SEH + contention tests ----
    struct FakeBSRWLock
    {
        std::atomic<std::uint32_t> writerTid{ 0 };
        std::atomic<std::uint32_t> count{ 0 };
    };

    bool InvokeLockReadExpectingAv(void (*fn)(FakeBSRWLock*))
    {
        __try {
            fn(nullptr);
            return false;
        } __except (GetExceptionCode() == EXCEPTION_ACCESS_VIOLATION ? EXCEPTION_EXECUTE_HANDLER : EXCEPTION_CONTINUE_SEARCH) {
            return true;
        }
    }

    void TestBSRWLockReadFastMachineCode()
    {
        auto* page = static_cast<std::uint8_t*>(
            VirtualAlloc(nullptr, 4096, MEM_COMMIT | MEM_RESERVE, PAGE_EXECUTE_READWRITE));
        EXPECT(page != nullptr);
        if (!page) return;

        sco::sync::BSRWLockStubBlock block{};
        EXPECT(sco::sync::InitializeBSRWLockReadStubPage(page, block));
        EXPECT(block.page == page && block.rtFunc != nullptr);

        // 1. Verify Windows x64 unwind metadata registration across the entire 50-byte leaf stub!
        DWORD64 imgBase = 0;
        PRUNTIME_FUNCTION rf0 = RtlLookupFunctionEntry(reinterpret_cast<DWORD64>(page), &imgBase, nullptr);
        PRUNTIME_FUNCTION rfMid = RtlLookupFunctionEntry(reinterpret_cast<DWORD64>(page + 8), &imgBase, nullptr);
        EXPECT(rf0 != nullptr && rfMid == rf0 && imgBase == reinterpret_cast<DWORD64>(page));

        using LockReadFn = void (*)(FakeBSRWLock*);
        auto lockForRead = reinterpret_cast<LockReadFn>(page);

        // 2. Verify SEH unwinding cleanly catches an access violation on cmp [rcx], eax!
        EXPECT(InvokeLockReadExpectingAv(lockForRead));

        // 3. Uncontended fast path
        FakeBSRWLock lock{};
        lockForRead(&lock);
        EXPECT(lock.count.load() == 1u);
        lockForRead(&lock);
        EXPECT(lock.count.load() == 2u);

        // 4. Recursive read by write-owner (verifies gs:[0x48] == GetCurrentThreadId())
        lock.writerTid.store(GetCurrentThreadId());
        lock.count.store(0x80000001u);
        lockForRead(&lock);
        EXPECT(lock.count.load() == 0x80000002u);

        // 5. Contended multi-reader CAS retry across 4 threads (200,000 total acquires)
        lock.writerTid.store(0);
        lock.count.store(0);
        std::vector<std::thread> workers;
        for (int t = 0; t < 4; ++t) {
            workers.emplace_back([&]() {
                for (int i = 0; i < 50000; ++i) {
                    lockForRead(&lock);
                }
            });
        }
        for (auto& w : workers) w.join();
        EXPECT(lock.count.load() == 200000u);

        // 6. Real concurrent writer contention -> exercises BSRWLockReadSlowPath (PAUSE + Sleep)!
        lock.writerTid.store(0xDEADBEEFu);
        lock.count.store(0x80000001u);
        std::atomic<bool> readerAcquired{ false };
        std::thread reader([&]() {
            lockForRead(&lock);
            readerAcquired.store(true, std::memory_order_release);
        });
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
        EXPECT(!readerAcquired.load(std::memory_order_acquire));
        lock.writerTid.store(0, std::memory_order_relaxed);
        lock.count.store(0, std::memory_order_release);
        reader.join();
        EXPECT(readerAcquired.load(std::memory_order_acquire) && lock.count.load() == 1u);

        RtlDeleteFunctionTable(block.rtFunc);
        VirtualFree(page, 0, MEM_RELEASE);
    }

    // ---- NiAVObject::UpdateWorldData collision forwarding & NaN regression tests ----
    struct CollisionUpdateTrace
    {
        int calls = 0;
        void* gotCollision = nullptr;
        void* gotUpdateData = nullptr;
        std::uint32_t observedFlags = 0;
    };
    CollisionUpdateTrace g_colTrace{};

    void FakeCollisionUpdateWorldData(void* collision, void* updateData)
    {
        ++g_colTrace.calls;
        g_colTrace.gotCollision = collision;
        g_colTrace.gotUpdateData = updateData;
        if (updateData) {
            std::memcpy(&g_colTrace.observedFlags, static_cast<const std::uint8_t*>(updateData) + 4, 4);
        }
    }

    int g_isInvalidCalls = 0;
    std::uint8_t FakeIsInvalidXform(const float* xform)
    {
        ++g_isInvalidCalls;
        return (std::isnan(xform[0]) || xform[0] == 1.0f) ? 1u : 0u;
    }

    void TestUpdateWorldDataCore()
    {
        // 1. Collision object path MUST forward both (collision, updateData) to vtable[0x130 / 8].
        void* colVtbl[0x140 / 8]{};
        colVtbl[0x130 / 8] = reinterpret_cast<void*>(&FakeCollisionUpdateWorldData);
        struct FakeCollisionObj
        {
            void** vtbl = nullptr;
            std::uint8_t pad[0x20]{};
        } colObj{ colVtbl, {} };

        struct FakeUpdateData
        {
            float time = 0.0f;
            std::uint32_t flags = 0;
        } upd{};

        std::uint8_t node[0x120]{};
        void* colPtr = &colObj;
        std::memcpy(node + 0x40, &colPtr, sizeof(colPtr));
        const std::uint32_t initFrame = 5u;
        std::memcpy(node + 0x104, &initFrame, 4);

        // Bit 13 clear -> collision callback must observe exact updateData pointer and bit 13 == 0.
        upd.flags = 0u;
        g_colTrace = {};
        sco::scene::UpdateWorldDataCore(node, &upd, 5u, &FakeIsInvalidXform);
        EXPECT(g_colTrace.calls == 1);
        EXPECT(g_colTrace.gotCollision == &colObj);
        EXPECT(g_colTrace.gotUpdateData == &upd);
        EXPECT(((g_colTrace.observedFlags >> 13) & 1u) == 0u);

        // Bit 13 set + frame advance -> prev updated, and callback observes exact updateData with bit 13 == 1.
        upd.flags = (1u << 13);
        const float worldPos = 42.5f;
        std::memcpy(node + 0x7C, &worldPos, 4);
        g_colTrace = {};
        sco::scene::UpdateWorldDataCore(node, &upd, 6u, &FakeIsInvalidXform);
        EXPECT(g_colTrace.calls == 1);
        EXPECT(g_colTrace.gotCollision == &colObj);
        EXPECT(g_colTrace.gotUpdateData == &upd);
        EXPECT(((g_colTrace.observedFlags >> 13) & 1u) == 1u);
        float prev0 = 0.0f;
        std::memcpy(&prev0, node + 0xB0, 4);
        EXPECT(prev0 == worldPos);

        // 2. Non-collision path with prev[0] == NaN must invoke IsInvalid and copy world -> prev.
        std::uint8_t parent[0x120]{};
        std::uint8_t child[0x120]{};
        auto setIdentity = [](std::uint8_t* p, std::size_t off, float tx, float ty, float tz, float sc) {
            float m[13] = { 1, 0, 0, 0, 1, 0, 0, 0, 1, tx, ty, tz, sc };
            std::memcpy(p + off, m, sizeof(m));
        };
        setIdentity(parent, 0x7C, 10.0f, 20.0f, 30.0f, 2.0f);
        setIdentity(child, 0x48, 1.0f, 2.0f, 3.0f, 1.5f);
        void* parentPtr = parent;
        std::memcpy(child + 0x30, &parentPtr, sizeof(parentPtr));
        const std::uint32_t sameFrame = 10u;
        std::memcpy(child + 0x104, &sameFrame, 4);
        const float nanVal = std::numeric_limits<float>::quiet_NaN();
        std::memcpy(child + 0xB0, &nanVal, 4);
        upd.flags = 0u;
        g_isInvalidCalls = 0;

        sco::scene::UpdateWorldDataCore(child, &upd, 10u, &FakeIsInvalidXform);
        EXPECT(g_isInvalidCalls == 1);
        float childWorld[13]{};
        float childPrev[13]{};
        std::memcpy(childWorld, child + 0x7C, sizeof(childWorld));
        std::memcpy(childPrev, child + 0xB0, sizeof(childPrev));
        EXPECT(std::fabs(childWorld[9] - 12.0f) < 1e-4f &&
               std::fabs(childWorld[10] - 24.0f) < 1e-4f &&
               std::fabs(childWorld[11] - 36.0f) < 1e-4f);
        EXPECT(std::fabs(childWorld[12] - 3.0f) < 1e-4f);
        EXPECT(std::fabs(childPrev[9] - 12.0f) < 1e-4f && std::fabs(childPrev[12] - 3.0f) < 1e-4f);

        // 3. Bit 0x40 at +0x109 clears the flag and copies world -> prev even with collision present.
        node[0x109] = 0x40u;
        const float updatedWorld = 99.0f;
        std::memcpy(node + 0x7C, &updatedWorld, 4);
        upd.flags = 0u;
        sco::scene::UpdateWorldDataCore(node, &upd, 6u, &FakeIsInvalidXform);
        EXPECT((node[0x109] & 0x40u) == 0u);
        std::memcpy(&prev0, node + 0xB0, 4);
        EXPECT(prev0 == updatedWorld);
    }
}  // namespace

int main()
{
    TestAuditSampler();
    TestX64Decoder();
    TestNiTransformMulSSE();
    TestUpdateWorldDataCore();
    TestBSLightFastAttach();
    TestOcclusionPlaneCache();
    TestShaderLookupCache();
    TestDynamicVBCache();
    TestCullingFastCores();
    TestNiNodeOnVisibleRealloc();
    TestBSRWLockReadFastMachineCode();

    if (g_failures == 0) {
        std::cout << "test_cpu_cores: ALL PASSED\n";
        return 0;
    }
    std::cerr << "test_cpu_cores: " << g_failures << " FAILED\n";
    return 1;
}

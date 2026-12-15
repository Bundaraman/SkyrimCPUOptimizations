#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>

#include "common/matcher_utils.h"
#include "common/pe_utils.h"
#include "culling/culling_fast_paths.h"
#include "culling/occlusion_plane_cache.h"
#include "lighting/bslight_fast_attach.h"
#include "render/dynamic_vb_cache.h"
#include "scene/scene_traversal_fast.h"
#include "scene/transform_sse.h"
#include "shaders/shader_lookup_cache.h"
#include "sync/bsrwlock_read_fast.h"

#include <chrono>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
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

    void TestMatcherPrimitivesAndEmptyImage()
    {
        for (std::uint8_t badOp : { std::uint8_t{ 0xE9 }, std::uint8_t{ 0xEB }, std::uint8_t{ 0xE8 },
                                    std::uint8_t{ 0xFF }, std::uint8_t{ 0xCC } }) {
            EXPECT(sco::match::IsHookedPrologueByte(badOp));
        }
        EXPECT(!sco::match::IsHookedPrologueByte(0x48));
        EXPECT(!sco::match::IsHookedPrologueByte(0x40));

        const std::uint8_t hay[] = { 0x90, 0x48, 0x8B, 0x05, 0x11, 0x22, 0x33, 0x44, 0x48, 0x85, 0xC0 };
        const std::int16_t pat[] = { 0x48, 0x8B, 0x05, -1, -1, -1, -1, 0x48, 0x85, 0xC0 };
        EXPECT(sco::match::FindMaskedPattern(hay, sizeof(hay), 0, sizeof(hay), pat, std::size(pat)) == 1);

        // Fail-closed on empty PeImageView for all 12 matchers.
        sco::match::PeImageView empty{};
        EXPECT(!sco::lighting::FindAndVerify(empty).found);
        EXPECT(!sco::culling::FindAndVerifyOccPlane(empty).found);
        EXPECT(!sco::shaders::FindAndVerify(empty).found);
        EXPECT(!sco::culling::FindAndVerifyCullCtor(empty).found);
        EXPECT(!sco::scene::FindAndVerifyGeomCollector(empty).found);
        EXPECT(!sco::scene::FindAndVerifyNiNodeOnVisible(empty).found);
        EXPECT(!sco::culling::FindAndVerifyFrustumCull(empty).found);
        EXPECT(!sco::render::FindAndVerifyDynVB(empty).found);
        EXPECT(!sco::scene::FindAndVerifyTransformMul(empty).found);
        EXPECT(!sco::culling::FindAndVerifyNiCullProcess(empty).found);
        EXPECT(!sco::scene::FindAndVerifyUpdateWorldData(empty).found);
        EXPECT(!sco::sync::FindAndVerifyBSRWLockRead(empty).found);
    }

    std::vector<std::uint8_t> LoadPeVirtualImage(const std::filesystem::path& path)
    {
        std::ifstream f(path, std::ios::binary);
        if (!f) return {};
        std::vector<std::uint8_t> raw((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
        if (raw.size() < sizeof(IMAGE_DOS_HEADER)) return {};
        const auto* nt = sco::pe::GetNtHeaders(raw.data());
        if (!nt) return {};
        const std::size_t imgSize = nt->OptionalHeader.SizeOfImage;
        if (imgSize < sizeof(IMAGE_DOS_HEADER) || imgSize > 0x20000000u) return {};
        std::vector<std::uint8_t> img(imgSize, 0);
        const std::size_t hdrSize = std::min<std::size_t>({ nt->OptionalHeader.SizeOfHeaders, raw.size(), imgSize });
        std::memcpy(img.data(), raw.data(), hdrSize);
        const auto* sec = IMAGE_FIRST_SECTION(nt);
        for (WORD i = 0; i < nt->FileHeader.NumberOfSections; ++i, ++sec) {
            if (sec->SizeOfRawData == 0 || sec->PointerToRawData >= raw.size()) continue;
            const std::size_t avail = raw.size() - sec->PointerToRawData;
            const std::size_t copyLen = std::min<std::size_t>(sec->SizeOfRawData, avail);
            if (sec->VirtualAddress <= img.size() && copyLen <= img.size() - sec->VirtualAddress) {
                std::memcpy(img.data() + sec->VirtualAddress, raw.data() + sec->PointerToRawData, copyLen);
            }
        }
        return img;
    }

    bool LoadSectionDumpDir161170(
        const std::filesystem::path& dir,
        std::vector<std::uint8_t>& img,
        sco::match::PeImageView& view)
    {
        auto readBin = [](const std::filesystem::path& p) -> std::vector<std::uint8_t> {
            std::ifstream f(p, std::ios::binary);
            if (!f) return {};
            return std::vector<std::uint8_t>((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
        };
        const auto text = readBin(dir / "sky1170_text.bin");
        const auto rdata = readBin(dir / "sky1170_rdata.bin");
        const auto pdataRaw = readBin(dir / "sky1170_pdata.bin");
        if (text.empty() || rdata.empty() || pdataRaw.empty()) return false;

        constexpr std::uintptr_t kTextRva = 0x1000;
        constexpr std::uintptr_t kRdataRva = 0x174F000;
        img.assign(kRdataRva + rdata.size(), 0);
        std::memcpy(img.data() + kTextRva, text.data(), text.size());
        std::memcpy(img.data() + kRdataRva, rdata.data(), rdata.size());

        view = {};
        view.imageBase = img.data();
        view.text = { img.data() + kTextRva, kTextRva, text.size() };
        view.rdata = { img.data() + kRdataRva, kRdataRva, rdata.size() };
        view.hasPeHeaders = false;
        const std::size_t cnt = pdataRaw.size() / sizeof(IMAGE_RUNTIME_FUNCTION_ENTRY);
        const auto* tbl = reinterpret_cast<const IMAGE_RUNTIME_FUNCTION_ENTRY*>(pdataRaw.data());
        view.pdata.reserve(cnt);
        for (std::size_t i = 0; i < cnt; ++i) {
            if (tbl[i].BeginAddress < tbl[i].EndAddress && tbl[i].EndAddress <= img.size()) {
                bool chained = false;
                if (tbl[i].UnwindData < img.size()) {
                    chained = (((img[tbl[i].UnwindData] >> 3) & 0x04u) != 0);
                }
                view.pdata.push_back({ tbl[i].BeginAddress, tbl[i].EndAddress, chained });
            }
        }
        std::sort(view.pdata.begin(), view.pdata.end(),
                  [](const sco::pe::RuntimeFuncRange& a, const sco::pe::RuntimeFuncRange& b) {
                      return a.beginRva < b.beginRva;
                  });
        return true;
    }

    struct ExpectedRvas
    {
        const char* label;
        // BSLightFastAttach
        std::uintptr_t lightAddGeom;
        std::uintptr_t lightCanAffect;
        std::uintptr_t lightAddLight;
        std::size_t lightSites;
        // OcclusionPlaneCache
        std::uintptr_t occBuildFrustum;
        std::size_t occSites;
        // ShaderLookupCache
        std::uintptr_t setShader;
        std::size_t setShaderSites;
        bool hasSeparateNullPsCall;
        // BSCullingProcessFastCtor
        std::uintptr_t cullCtor;
        std::size_t cullCtorSites;
        // FastGeometryCollector
        std::uintptr_t geomCollectorFn;
        std::uintptr_t geomCollectorSite;
        // NiNodeOnVisiblePrefetch
        std::uintptr_t niNodeOnVisible;
        // FastFrustumCull
        std::uintptr_t frustumTest;
        // DynamicVBFrameCache
        std::uintptr_t dynVbSite;
        std::uintptr_t dynVbEnd;
        std::uintptr_t dynVbMap;
        std::uintptr_t dynVbUnmap;
        std::uintptr_t dynVbLock;
        std::uintptr_t dynVbUnlock;
        std::uintptr_t dynVbRenderer;
        std::uintptr_t dynVbCurIdx;
        std::uintptr_t dynVbCurOff;
        // NiTransformMulSSE & NiAVObjectUpdateWorldDataSSE
        std::uintptr_t transformMul;
        std::uintptr_t updateWorldData;
        std::uintptr_t isInvalid;
        std::uintptr_t frameCounter;
        // NiCullProcessFastSSE
        std::uintptr_t niCullProcess;
        // BSRWLockReadFast
        std::uintptr_t rwLockRead;
        std::size_t rwLockCallSites;
    };

    void VerifyAll12MatchersOnImage(
        std::vector<std::uint8_t>& mutableImg,
        const sco::match::PeImageView& view,
        const ExpectedRvas& exp)
    {
        const auto t0 = std::chrono::steady_clock::now();

        // ---- Positive checks (all 12 hooks) ----
        const auto mLight = sco::lighting::FindAndVerify(view);
        EXPECT(mLight.found);
        EXPECT(mLight.addGeometryRva == exp.lightAddGeom);
        EXPECT(mLight.canAffectRva == exp.lightCanAffect);
        EXPECT(mLight.addLightRva == exp.lightAddLight);
        EXPECT(mLight.callSiteRvas.size() == exp.lightSites);

        const auto mOcc = sco::culling::FindAndVerifyOccPlane(view);
        EXPECT(mOcc.found);
        EXPECT(mOcc.buildFrustumRva == exp.occBuildFrustum);
        EXPECT(mOcc.callSiteRvas.size() == exp.occSites);

        const auto mShader = sco::shaders::FindAndVerify(view);
        EXPECT(mShader.found);
        EXPECT(mShader.setShaderRva == exp.setShader);
        EXPECT(mShader.callSiteRvas.size() == exp.setShaderSites);
        EXPECT((mShader.setPsNullCallSiteRva != mShader.setPsCallSiteRva) == exp.hasSeparateNullPsCall);

        const auto mCtor = sco::culling::FindAndVerifyCullCtor(view);
        EXPECT(mCtor.found);
        EXPECT(mCtor.ctorRva == exp.cullCtor);
        EXPECT(mCtor.callSiteRvas.size() == exp.cullCtorSites);

        const auto mGeom = sco::scene::FindAndVerifyGeomCollector(view);
        EXPECT(mGeom.found);
        EXPECT(mGeom.fnRva == exp.geomCollectorFn);
        EXPECT(mGeom.callSiteRva == exp.geomCollectorSite);

        const auto mNiVis = sco::scene::FindAndVerifyNiNodeOnVisible(view);
        EXPECT(mNiVis.found);
        EXPECT(mNiVis.fnRva == exp.niNodeOnVisible);

        const auto mFrust = sco::culling::FindAndVerifyFrustumCull(view);
        EXPECT(mFrust.found);
        EXPECT(mFrust.testFrustumRva == exp.frustumTest);

        const auto mDyn = sco::render::FindAndVerifyDynVB(view);
        EXPECT(mDyn.found);
        EXPECT(mDyn.uploadSiteRva == exp.dynVbSite);
        EXPECT(mDyn.uploadEndRva == exp.dynVbEnd);
        EXPECT(mDyn.mapDynVBRva == exp.dynVbMap);
        EXPECT(mDyn.unmapDynVBRva == exp.dynVbUnmap);
        EXPECT(mDyn.shapeLockRva == exp.dynVbLock);
        EXPECT(mDyn.shapeUnlockRva == exp.dynVbUnlock);
        EXPECT(mDyn.rendererRva == exp.dynVbRenderer);
        EXPECT(mDyn.curBufIdxRva == exp.dynVbCurIdx);
        EXPECT(mDyn.curBufOffsetRva == exp.dynVbCurOff);
        EXPECT(mDyn.frameCounterRva == exp.frameCounter);
        EXPECT(mDyn.dataSizeOffset == 0x170u);
        EXPECT(mDyn.stackOutOffset == 0x54u);

        const auto mMul = sco::scene::FindAndVerifyTransformMul(view);
        EXPECT(mMul.found);
        EXPECT(mMul.mulRva == exp.transformMul);

        const auto mProc = sco::culling::FindAndVerifyNiCullProcess(view);
        EXPECT(mProc.found);
        EXPECT(mProc.processRva == exp.niCullProcess);

        const auto mUpd = sco::scene::FindAndVerifyUpdateWorldData(view);
        EXPECT(mUpd.found);
        EXPECT(mUpd.updateWorldRva == exp.updateWorldData);
        EXPECT(mUpd.transformMulRva == exp.transformMul);
        EXPECT(mUpd.isInvalidRva == exp.isInvalid);
        EXPECT(mUpd.frameCounterRva == exp.frameCounter);

        const auto mRw = sco::sync::FindAndVerifyBSRWLockRead(view);
        EXPECT(mRw.found);
        EXPECT(mRw.fnRva == exp.rwLockRead);
        EXPECT(mRw.callSiteCount == exp.rwLockCallSites);

        const auto t1 = std::chrono::steady_clock::now();
        const auto scanMs = std::chrono::duration_cast<std::chrono::milliseconds>(t1 - t0).count();

        // ---- Fail-closed negative checks: prologue detours AND mid-body edits (CC 90 90 90 90) ----
        auto withMutatedBytes = [&](std::uintptr_t rva, const std::uint8_t* patch, std::size_t n, auto&& fn) {
            EXPECT(rva + n <= mutableImg.size());
            if (rva + n > mutableImg.size()) return;
            std::uint8_t saved[8]{};
            std::memcpy(saved, mutableImg.data() + rva, n);
            std::memcpy(mutableImg.data() + rva, patch, n);
            fn();
            std::memcpy(mutableImg.data() + rva, saved, n);
        };
        const std::uint8_t kDetourE9[1] = { 0xE9u };
        const std::uint8_t kMidPatch[5] = { 0xCCu, 0x90u, 0x90u, 0x90u, 0x90u };

        // Prologue detours
        withMutatedBytes(exp.lightCanAffect, kDetourE9, 1, [&]() { EXPECT(!sco::lighting::FindAndVerify(view).found); });
        withMutatedBytes(exp.occBuildFrustum, kDetourE9, 1, [&]() { EXPECT(!sco::culling::FindAndVerifyOccPlane(view).found); });
        withMutatedBytes(exp.setShader, kDetourE9, 1, [&]() { EXPECT(!sco::shaders::FindAndVerify(view).found); });
        withMutatedBytes(exp.cullCtor, kDetourE9, 1, [&]() { EXPECT(!sco::culling::FindAndVerifyCullCtor(view).found); });
        withMutatedBytes(exp.geomCollectorFn, kDetourE9, 1, [&]() { EXPECT(!sco::scene::FindAndVerifyGeomCollector(view).found); });
        withMutatedBytes(exp.niNodeOnVisible, kDetourE9, 1, [&]() { EXPECT(!sco::scene::FindAndVerifyNiNodeOnVisible(view).found); });
        withMutatedBytes(exp.frustumTest, kDetourE9, 1, [&]() { EXPECT(!sco::culling::FindAndVerifyFrustumCull(view).found); });
        withMutatedBytes(exp.dynVbMap, kDetourE9, 1, [&]() { EXPECT(!sco::render::FindAndVerifyDynVB(view).found); });
        withMutatedBytes(exp.dynVbSite, kMidPatch, 1, [&]() { EXPECT(!sco::render::FindAndVerifyDynVB(view).found); });
        withMutatedBytes(exp.niCullProcess, kDetourE9, 1, [&]() { EXPECT(!sco::culling::FindAndVerifyNiCullProcess(view).found); });
        withMutatedBytes(exp.updateWorldData, kDetourE9, 1, [&]() {
            EXPECT(!sco::scene::FindAndVerifyUpdateWorldData(view).found);
            EXPECT(!sco::scene::FindAndVerifyTransformMul(view).found);
        });
        withMutatedBytes(exp.rwLockRead, kDetourE9, 1, [&]() { EXPECT(!sco::sync::FindAndVerifyBSRWLockRead(view).found); });

        // Mid-body mutations (third-party mid-function patches MUST cause fail-closed skip!)
        withMutatedBytes(exp.lightAddGeom + 0x60u, kMidPatch, 5, [&]() { EXPECT(!sco::lighting::FindAndVerify(view).found); });
        withMutatedBytes(exp.lightAddLight + 0x60u, kMidPatch, 5, [&]() { EXPECT(!sco::lighting::FindAndVerify(view).found); });
        withMutatedBytes(exp.occBuildFrustum + 0x100u, kMidPatch, 5, [&]() { EXPECT(!sco::culling::FindAndVerifyOccPlane(view).found); });
        withMutatedBytes(exp.setShader + 0x60u, kMidPatch, 5, [&]() { EXPECT(!sco::shaders::FindAndVerify(view).found); });
        withMutatedBytes(exp.cullCtor + 0x60u, kMidPatch, 5, [&]() { EXPECT(!sco::culling::FindAndVerifyCullCtor(view).found); });
        withMutatedBytes(exp.geomCollectorFn + 0x60u, kMidPatch, 5, [&]() { EXPECT(!sco::scene::FindAndVerifyGeomCollector(view).found); });
        withMutatedBytes(exp.niNodeOnVisible + 0x48u, kMidPatch, 5, [&]() { EXPECT(!sco::scene::FindAndVerifyNiNodeOnVisible(view).found); });
        withMutatedBytes(exp.frustumTest + 0x40u, kMidPatch, 5, [&]() { EXPECT(!sco::culling::FindAndVerifyFrustumCull(view).found); });
        withMutatedBytes(exp.dynVbMap + 0x40u, kMidPatch, 5, [&]() { EXPECT(!sco::render::FindAndVerifyDynVB(view).found); });
        withMutatedBytes(exp.dynVbSite + 0x20u, kMidPatch, 5, [&]() { EXPECT(!sco::render::FindAndVerifyDynVB(view).found); });
        withMutatedBytes(exp.transformMul + 0x70u, kMidPatch, 5, [&]() { EXPECT(!sco::scene::FindAndVerifyTransformMul(view).found); });
        withMutatedBytes(exp.updateWorldData + 0x70u, kMidPatch, 5, [&]() { EXPECT(!sco::scene::FindAndVerifyUpdateWorldData(view).found); });
        withMutatedBytes(exp.niCullProcess + 0x60u, kMidPatch, 5, [&]() { EXPECT(!sco::culling::FindAndVerifyNiCullProcess(view).found); });
        withMutatedBytes(exp.rwLockRead + 0x30u, kMidPatch, 5, [&]() { EXPECT(!sco::sync::FindAndVerifyBSRWLockRead(view).found); });

        // SetShader MUST still accept a live third-party E8 rel32 redirect on SetVS/SetPS!
        const std::uint8_t kRedirectDisp[4] = { 0x10u, 0x20u, 0x30u, 0x40u };
        withMutatedBytes(mShader.setVsCallSiteRva + 1u, kRedirectDisp, 4, [&]() {
            const auto mRedir = sco::shaders::FindAndVerify(view);
            EXPECT(mRedir.found && mRedir.setShaderRva == exp.setShader);
        });

        // ---- Post-load-hook regression test ----
        {
            const std::uintptr_t loadTimePrologues[] = {
                exp.rwLockRead,
                exp.niNodeOnVisible,
                exp.frustumTest,
                exp.niCullProcess,
                exp.transformMul,
                exp.updateWorldData,
            };
            std::uint8_t saved[std::size(loadTimePrologues)]{};
            for (std::size_t i = 0; i < std::size(loadTimePrologues); ++i) {
                saved[i] = mutableImg[loadTimePrologues[i]];
                mutableImg[loadTimePrologues[i]] = 0xE9u;
            }

            EXPECT(!sco::render::FindAndVerifyDynVB(view).found);

            const auto postShader = sco::shaders::FindAndVerify(view);
            EXPECT(postShader.found && postShader.setShaderRva == exp.setShader);

            const auto postDyn = sco::render::FindAndVerifyDynVB(view, mUpd.frameCounterRva);
            EXPECT(postDyn.found);
            EXPECT(postDyn.uploadSiteRva == exp.dynVbSite);
            EXPECT(postDyn.uploadEndRva == exp.dynVbEnd);
            EXPECT(postDyn.frameCounterRva == exp.frameCounter);

            for (std::size_t i = 0; i < std::size(loadTimePrologues); ++i) {
                mutableImg[loadTimePrologues[i]] = saved[i];
            }
        }

        std::cout << "test_binary_matchers: verified all 12 matchers + prologue/mid-body fail-closed + post-load regression on "
                  << exp.label << " (scan=" << scanMs << "ms)\n";
    }

    void TestLocalRealBinariesIfPresent()
    {
        wchar_t reqBuf[16]{};
        const bool requireAll =
            (GetEnvironmentVariableW(L"SCO_REQUIRE_REAL_BINARIES", reqBuf, static_cast<DWORD>(std::size(reqBuf))) > 0 &&
             reqBuf[0] == L'1');

        const ExpectedRvas kExp1597{
            "SE 1.5.97",
            0x131CDE0, 0x1292040, 0x1310A30, 8u,
            0xD4BEA0, 3u,
            0x131FBD0, 44u, true,
            0xD50AE0, 17u,
            0x12CD6D0, 0x12CD556,
            0xC58C70,
            0xD34E60,
            0x1308A36, 0x1308A86, 0xD6C8A0, 0xD6C9E0, 0xC723C0, 0xC72420, 0x3028490, 0x3025F30, 0x3025F34,
            0x2AB750, 0xC61A50, 0xC6AFA0, 0x302C8DC,
            0xC79410,
            0xC072D0, 896u,
        };
        const ExpectedRvas kExp161170{
            "AE 1.6.1170",
            0x1509760, 0x147C340, 0x14FCB20, 9u,
            0xE233B0, 6u,
            0x150C2D0, 44u, false,
            0xE28000, 17u,
            0x14B5920, 0x14B5712,
            0xD1E2C0,
            0xE09CA0,
            0x14F3F3D, 0x14F3F8E, 0xE46D60, 0xE46EA0, 0xD38C60, 0xD38CC0, 0x32887C0, 0x3286A38, 0x3286A3C,
            0x2FF370, 0xD27540, 0xD31230, 0x328CC6C,
            0xD3FF10,
            0xCC90C0, 438u,
        };
        const ExpectedRvas kExp17104{
            "AE 1.7.104",
            0x15765D0, 0x14E8350, 0x15690F0, 9u,
            0xFE8A60, 6u,
            0x1579120, 44u, false,
            0xFED6E0, 17u,
            0x1521AD0, 0x15218C2,
            0xEE2CC0,
            0xFCF0A0,
            0x15604BD, 0x156050E, 0x100C560, 0x100C6A0, 0xEFD6B0, 0xEFD710, 0x3331F40, 0x33301B8, 0x33301BC,
            0x3059A0, 0xEEBF40, 0xEF5C60, 0x33363F4,
            0xF049C0,
            0xCE3250, 463u,
        };

        auto runPeEnv = [&](const wchar_t* envVar, const ExpectedRvas& exp) -> bool {
            wchar_t pathBuf[32768]{};
            const DWORD len = GetEnvironmentVariableW(envVar, pathBuf, static_cast<DWORD>(std::size(pathBuf)));
            if (len == 0 || len >= std::size(pathBuf) || !std::filesystem::exists(pathBuf)) {
                return false;
            }
            auto img = LoadPeVirtualImage(pathBuf);
            EXPECT(!img.empty());
            if (img.empty()) return true;
            sco::match::PeImageView view{};
            EXPECT(sco::match::BuildImageView(img.data(), view));
            VerifyAll12MatchersOnImage(img, view, exp);
            return true;
        };

        if (!runPeEnv(L"SCO_TEST_EXE_1597", kExp1597)) {
            if (requireAll) {
                std::cerr << "FAIL: SCO_REQUIRE_REAL_BINARIES=1 but SCO_TEST_EXE_1597 not set\n";
                ++g_failures;
            } else {
                std::cout << "test_binary_matchers: SKIPPED real image SE 1.5.97 (env var not set)\n";
            }
        }

        if (!runPeEnv(L"SCO_TEST_EXE_17104", kExp17104)) {
            if (requireAll) {
                std::cerr << "FAIL: SCO_REQUIRE_REAL_BINARIES=1 but SCO_TEST_EXE_17104 not set\n";
                ++g_failures;
            } else {
                std::cout << "test_binary_matchers: SKIPPED real image AE 1.7.104 (env var not set)\n";
            }
        }

        if (!runPeEnv(L"SCO_TEST_EXE_161170", kExp161170)) {
            wchar_t dumpBuf[32768]{};
            const DWORD dlen = GetEnvironmentVariableW(
                L"SCO_TEST_DUMP_DIR_161170", dumpBuf, static_cast<DWORD>(std::size(dumpBuf)));
            if (dlen > 0 && dlen < std::size(dumpBuf) && std::filesystem::exists(dumpBuf)) {
                std::vector<std::uint8_t> img;
                sco::match::PeImageView view{};
                EXPECT(LoadSectionDumpDir161170(dumpBuf, img, view));
                VerifyAll12MatchersOnImage(img, view, kExp161170);
            } else if (requireAll) {
                std::cerr << "FAIL: SCO_REQUIRE_REAL_BINARIES=1 but neither SCO_TEST_EXE_161170 nor SCO_TEST_DUMP_DIR_161170 set\n";
                ++g_failures;
            } else {
                std::cout << "test_binary_matchers: SKIPPED AE 1.6.1170 (env vars not set)\n";
            }
        }
    }
}  // namespace

int main()
{
    TestMatcherPrimitivesAndEmptyImage();
    TestLocalRealBinariesIfPresent();

    if (g_failures == 0) {
        std::cout << "test_binary_matchers: ALL PASSED\n";
        return 0;
    }
    std::cerr << "test_binary_matchers: " << g_failures << " FAILED\n";
    return 1;
}

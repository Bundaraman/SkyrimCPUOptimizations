// SkyrimCPUOptimizations: SKSE64 plugin implementing CPU rendering, culling,
// scene-graph, lighting, shader-lookup, and reader-lock optimizations.
// Verified on Skyrim SE 1.5.97, AE 1.6.1170, and AE 1.7.104 in a single DLL
// without Address Library, CommonLib, ESPs, scripts, or save-file data.

#include "common/detour.h"
#include "common/ini.h"
#include "common/logger.h"
#include "common/matcher_utils.h"
#include "common/skse_abi.h"
#include "common/verify.h"
#include "culling/culling_fast_paths.h"
#include "culling/occlusion_plane_cache.h"
#include "lighting/bslight_fast_attach.h"
#include "render/dynamic_vb_cache.h"
#include "scene/scene_traversal_fast.h"
#include "scene/transform_sse.h"
#include "shaders/shader_lookup_cache.h"
#include "sync/bsrwlock_read_fast.h"

#include <algorithm>
#include <cstdint>

namespace
{
    struct AllConfigs
    {
        sco::verify::AuditConfig audit{};
        sco::lighting::Config lighting{};
        sco::shaders::Config shaders{};
        sco::render::DynVBConfig dynVB{};
        sco::culling::OccPlaneConfig occPlane{};
        sco::culling::FastPathsConfig cullFast{};
        sco::scene::TransformConfig transform{};
        sco::scene::TraversalConfig traversal{};
        sco::sync::BSRWLockConfig rwLock{};
    };

    AllConfigs g_cfg{};
    bool g_deferredInstalled = false;

    void LogRuntimeBanner(const sco::skse::SKSEInterface* skse)
    {
        const std::uint32_t rv = skse ? skse->runtimeVersion : 0;
        const unsigned major = (rv >> 24) & 0xFFu;
        const unsigned minor = (rv >> 16) & 0xFFu;
        const unsigned build = (rv >> 4) & 0xFFFu;
        const unsigned sub = rv & 0xFu;
        sco::Log("SkyrimCPUOptimizations %s (MIT), runtime %u.%u.%u.%u (0x%08X), skse 0x%08X, sse4.1=%d",
                 sco::skse::kPluginVersionString, major, minor, build, sub, rv,
                 skse ? skse->skseVersion : 0,
                 sco::match::CpuSupportsSse41() ? 1 : 0);
    }

    void LoadAllConfigs()
    {
        const std::wstring iniPath = sco::ini::GetPluginIniPath(L"SkyrimCPUOptimizations.ini");

        g_cfg.audit.compareFirst = static_cast<std::uint64_t>(
            std::max(0, sco::ini::ReadInt(iniPath, L"Audit", L"CompareFirst", 2048)));
        g_cfg.audit.sampleEvery = static_cast<std::uint64_t>(
            std::max(0, sco::ini::ReadInt(iniPath, L"Audit", L"SampleEvery", 4096)));

        g_cfg.lighting.enabled = sco::ini::ReadBool(iniPath, L"Lighting", L"BSLightFastAttach", true);
        g_cfg.lighting.audit = g_cfg.audit;

        g_cfg.shaders.enabled = sco::ini::ReadBool(iniPath, L"Shaders", L"ShaderLookupCache", true);
        g_cfg.shaders.audit = g_cfg.audit;

        g_cfg.dynVB.enabled = sco::ini::ReadBool(iniPath, L"Render", L"DynamicVBFrameCache", true);
        g_cfg.dynVB.audit = g_cfg.audit;

        g_cfg.occPlane.enabled = sco::ini::ReadBool(iniPath, L"Culling", L"OcclusionPlaneCache", true);
        g_cfg.occPlane.audit = g_cfg.audit;
        g_cfg.cullFast.fastCullCtor = sco::ini::ReadBool(iniPath, L"Culling", L"BSCullingProcessFastCtor", true);
        g_cfg.cullFast.fastFrustumCull = sco::ini::ReadBool(iniPath, L"Culling", L"FastFrustumCull", true);
        g_cfg.cullFast.niCullProcessSSE = sco::ini::ReadBool(iniPath, L"Culling", L"NiCullProcessFastSSE", true);

        g_cfg.traversal.fastGeomCollector = sco::ini::ReadBool(iniPath, L"Scene", L"FastGeometryCollector", true);
        g_cfg.traversal.niNodeOnVisiblePrefetch = sco::ini::ReadBool(iniPath, L"Scene", L"NiNodeOnVisiblePrefetch", true);
        g_cfg.transform.transformMulSSE = sco::ini::ReadBool(iniPath, L"Scene", L"NiTransformMulSSE", true);
        g_cfg.transform.updateWorldDataSSE = sco::ini::ReadBool(iniPath, L"Scene", L"NiAVObjectUpdateWorldDataSSE", true);

        g_cfg.rwLock.enabled = sco::ini::ReadBool(iniPath, L"Sync", L"BSRWLockReadFast", true);
    }

    void LogAllSummaries(const char* phase)
    {
        sco::shaders::FlushThreadStats();
        sco::culling::FlushOccPlaneThreadStats();

        sco::lighting::LogSummary(phase);
        sco::culling::LogOccPlaneSummary(phase);
        sco::shaders::LogSummary(phase);
        sco::render::LogDynVBSummary(phase);
        sco::culling::LogFastPathsSummary(phase);
        sco::scene::LogTraversalSummary(phase);
        sco::sync::LogBSRWLockReadSummary(phase);
    }

    void InstallDeferredModules()
    {
        if (g_deferredInstalled) return;
        g_deferredInstalled = true;

        const auto* exeBase = reinterpret_cast<const std::uint8_t*>(GetModuleHandleW(nullptr));
        sco::match::PeImageView img{};
        if (!sco::match::BuildImageView(exeBase, img)) {
            sco::Log("[Init] [warn] could not parse SkyrimSE.exe PE sections at kDataLoaded; skipping deferred hooks");
            return;
        }

        // ShaderLookupCache installs at kDataLoaded using atomic 5-byte call-site patches
        // so live SetVS/SetPS targets patched by earlier rendering plugins are preserved.
        sco::shaders::InstallDeferred(img, g_cfg.shaders);
    }

    void OnSkseMessage(sco::skse::SKSEMessage* msg)
    {
        if (!msg) return;
        switch (msg->type) {
            case sco::skse::kMessage_DataLoaded:
                sco::Log("kDataLoaded received");
                InstallDeferredModules();
                break;
            case sco::skse::kMessage_PreLoadGame:
                sco::render::InvalidateDynVBCache();
                break;
            case sco::skse::kMessage_PostLoadGame:
                LogAllSummaries("kPostLoadGame");
                break;
            case sco::skse::kMessage_NewGame:
                sco::render::InvalidateDynVBCache();
                LogAllSummaries("kNewGame");
                break;
            case sco::skse::kMessage_SaveGame:
                LogAllSummaries("kSaveGame");
                break;
            default:
                break;
        }
    }
}  // namespace

extern "C" {

// Uses NoStructUse + Signatures so SKSE 2.2.x and 2.3.x load the single DLL on AE 1.6.x and 1.7.x;
// every hook verifies the full target machine-code body (including exact struct offsets) before patching.
__declspec(dllexport) sco::skse::SKSEPluginVersionData SKSEPlugin_Version = {
    sco::skse::SKSEPluginVersionData::kVersion,
    sco::skse::kPluginVersion,
    "SkyrimCPUOptimizations",
    "Theo",
    "",
    sco::skse::SKSEPluginVersionData::kVersionIndependentEx_NoStructUse,
    sco::skse::SKSEPluginVersionData::kVersionIndependent_Signatures,
    { 0 },
    0,
};

// SE 1.5.97 (SKSE 2.0.20) compatibility entry point. Rejects VR and older SE builds.
__declspec(dllexport) bool SKSEPlugin_Query(const sco::skse::SKSEInterface* skse, sco::skse::PluginInfo* info)
{
    if (!info) return false;
    info->infoVersion = sco::skse::PluginInfo::kInfoVersion;
    info->name = "SkyrimCPUOptimizations";
    info->version = sco::skse::kPluginVersion;
    return skse && !skse->isEditor && skse->runtimeVersion == sco::skse::kRuntime_1_5_97;
}

__declspec(dllexport) bool SKSEPlugin_Load(const sco::skse::SKSEInterface* skse)
{
    sco::GlobalLogger().OpenSkseLog(L"SkyrimCPUOptimizations.log", skse ? skse->runtimeVersion : 0);
    LogRuntimeBanner(skse);

    if (!skse || skse->isEditor) {
        sco::Log("editor or null SKSE interface: nothing installed");
        return true;
    }
    if (!sco::skse::IsSupportedRuntimeVersion(skse->runtimeVersion)) {
        sco::Log("unsupported runtime 0x%08X (supported: SE 1.5.97, AE 1.6.x/1.7.x); nothing installed",
                 skse->runtimeVersion);
        return true;
    }

    LoadAllConfigs();
    sco::hook::GlobalPool().Initialize(skse);

    const auto* exeBase = reinterpret_cast<const std::uint8_t*>(GetModuleHandleW(nullptr));
    sco::match::PeImageView img{};
    if (!sco::match::BuildImageView(exeBase, img)) {
        sco::Log("[Init] [warn] could not parse SkyrimSE.exe PE sections; aborting hook install");
        return true;
    }

    // Resolve shared render frame counter BEFORE any hook patches UpdateWorldData.
    std::uintptr_t cachedFrameCounterRva = 0;
    if (const auto updWorld = sco::scene::FindAndVerifyUpdateWorldData(img); updWorld.found) {
        cachedFrameCounterRva = updWorld.frameCounterRva;
    }

    // Install all load-time hooks while SKSEPlugin_Load is single-threaded.
    sco::sync::InstallBSRWLockReadLoadTime(img, g_cfg.rwLock);
    sco::lighting::Install(img, g_cfg.lighting);
    sco::culling::InstallOccPlane(img, g_cfg.occPlane);
    sco::culling::InstallFastPathsLoadTime(img, g_cfg.cullFast);
    sco::scene::InstallTransformHooks(img, g_cfg.transform);
    sco::scene::InstallTraversalLoadTime(img, g_cfg.traversal);
    sco::render::InstallDynVBLoadTime(img, g_cfg.dynVB, cachedFrameCounterRva);

    auto* messaging = static_cast<sco::skse::SKSEMessagingInterface*>(
        skse->QueryInterface(sco::skse::kInterface_Messaging));
    if (messaging && messaging->RegisterListener &&
        messaging->RegisterListener(skse->GetPluginHandle(), "SKSE", OnSkseMessage)) {
        sco::Log("[Init] registered SKSE messaging listener (ShaderLookupCache armed for kDataLoaded)");
    } else {
        sco::Log("[Init] [warn] SKSE messaging interface unavailable; ShaderLookupCache skipped");
    }

    return true;
}

}  // extern "C"

BOOL APIENTRY DllMain(HMODULE, DWORD reason, LPVOID lpReserved)
{
    // Skip mutex/CRT I/O during process termination (lpReserved != nullptr) to avoid deadlocks
    // if another thread was terminated while holding the logger mutex or CRT locks.
    if (reason == DLL_PROCESS_DETACH && lpReserved == nullptr) {
        LogAllSummaries("unload");
        sco::GlobalLogger().Close();
    }
    return TRUE;
}

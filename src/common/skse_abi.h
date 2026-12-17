#pragma once

#include <cstddef>
#include <cstdint>

namespace sco::skse
{
    using PluginHandle = std::uint32_t;

    struct PluginInfo
    {
        static constexpr std::uint32_t kInfoVersion = 1;
        std::uint32_t infoVersion;
        const char* name;
        std::uint32_t version;
    };

    struct SKSEInterface
    {
        std::uint32_t skseVersion;
        std::uint32_t runtimeVersion;
        std::uint32_t editorVersion;
        std::uint32_t isEditor;
        void* (*QueryInterface)(std::uint32_t id);
        PluginHandle (*GetPluginHandle)();
        std::uint32_t (*GetReleaseIndex)();
        const void* (*GetPluginInfo)(const char* name);
    };

    struct SKSEMessage
    {
        const char* sender;
        std::uint32_t type;
        std::uint32_t dataLen;
        void* data;
    };

    struct SKSEMessagingInterface
    {
        std::uint32_t interfaceVersion;
        bool (*RegisterListener)(PluginHandle listener, const char* sender, void (*handler)(SKSEMessage*));
    };

    struct SKSETrampolineInterface
    {
        std::uint32_t interfaceVersion;
        void* (*AllocateFromBranchPool)(PluginHandle plugin, std::size_t size);
        void* (*AllocateFromLocalPool)(PluginHandle plugin, std::size_t size);
    };

    struct SKSEPluginVersionData
    {
        static constexpr std::uint32_t kVersion = 1;

        // versionIndependenceEx flags (matches ianpatt/skse64 PluginAPI.h)
        static constexpr std::uint32_t kVersionIndependentEx_NoStructUse = 1u << 0;

        // versionIndependence flags (matches ianpatt/skse64 PluginAPI.h)
        static constexpr std::uint32_t kVersionIndependent_AddressLibraryPostAE = 1u << 0;
        static constexpr std::uint32_t kVersionIndependent_Signatures = 1u << 1;
        static constexpr std::uint32_t kVersionIndependent_StructsPost629 = 1u << 2;

        std::uint32_t dataVersion;
        std::uint32_t pluginVersion;
        char name[256];
        char author[256];
        char supportEmail[252];
        std::uint32_t versionIndependenceEx;
        std::uint32_t versionIndependence;
        std::uint32_t compatibleVersions[16];
        std::uint32_t seVersionRequired;
    };
    static_assert(sizeof(SKSEPluginVersionData) == 0x350);

    // SKSE interface IDs
    inline constexpr std::uint32_t kInterface_Messaging = 5;
    inline constexpr std::uint32_t kInterface_Trampoline = 7;

    // SKSE message types
    inline constexpr std::uint32_t kMessage_PostLoad = 0;
    inline constexpr std::uint32_t kMessage_PostPostLoad = 1;
    inline constexpr std::uint32_t kMessage_PreLoadGame = 2;
    inline constexpr std::uint32_t kMessage_PostLoadGame = 3;
    inline constexpr std::uint32_t kMessage_SaveGame = 4;
    inline constexpr std::uint32_t kMessage_DeleteGame = 5;
    inline constexpr std::uint32_t kMessage_InputLoaded = 6;
    inline constexpr std::uint32_t kMessage_NewGame = 7;
    inline constexpr std::uint32_t kMessage_DataLoaded = 8;

    constexpr std::uint32_t MakeRuntimeVersion(
        std::uint32_t major, std::uint32_t minor, std::uint32_t build, std::uint32_t sub = 0) noexcept
    {
        return ((major & 0xFFu) << 24) | ((minor & 0xFFu) << 16) | ((build & 0xFFFu) << 4) | (sub & 0xFu);
    }

    constexpr std::uint32_t MakePluginVersion(
        std::uint32_t major, std::uint32_t minor, std::uint32_t patch, std::uint32_t build = 0) noexcept
    {
        return ((major & 0xFFu) << 24) | ((minor & 0xFFu) << 16) | ((patch & 0xFFu) << 8) | (build & 0xFFu);
    }

    // Skyrim VR 1.4.15 as reported by SKSEVR 2.0.12 ("SKSEVR runtime: initialize (version = 2.0.12 010400F1 ...)").
    // Its low nibble is 1, so it must be excluded before the GOG sub-version test below.
    inline constexpr std::uint32_t kRuntime_VR_1_4_15 = 0x010400F1u;

    constexpr bool IsVRRuntime(std::uint32_t runtimeVersion) noexcept
    {
        return runtimeVersion == kRuntime_VR_1_4_15;
    }

    constexpr bool IsGogRuntimeSubversion(std::uint32_t runtimeVersion) noexcept
    {
        return !IsVRRuntime(runtimeVersion) && (runtimeVersion & 0xFu) == 1u;
    }

    inline constexpr std::uint32_t kRuntime_1_5_97 = MakeRuntimeVersion(1, 5, 97, 0);
    inline constexpr std::uint32_t kRuntime_1_6_0 = MakeRuntimeVersion(1, 6, 0, 0);
    inline constexpr std::uint32_t kRuntime_1_8_0 = MakeRuntimeVersion(1, 8, 0, 0);

    constexpr bool IsSupportedRuntimeVersion(std::uint32_t runtimeVersion) noexcept
    {
        return runtimeVersion == kRuntime_1_5_97 || IsVRRuntime(runtimeVersion) ||
               (runtimeVersion >= kRuntime_1_6_0 && runtimeVersion < kRuntime_1_8_0);
    }

    inline constexpr std::uint32_t kPluginVersion = MakePluginVersion(1, 0, 1, 0);
    inline constexpr const char* kPluginVersionString = "1.0.1-vrprep";
}  // namespace sco::skse

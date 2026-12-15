cmake_minimum_required(VERSION 3.21)
project(SkyrimCPUOptimizations VERSION 1.0.1 LANGUAGES CXX)

option(SCO_BUILD_TESTS "Build automated C++ unit and real-binary matcher tests" ON)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(MSVC)
    # Static CRT (/MT) keeps the SKSE DLL self-contained with zero VC redistributable dependency.
    set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>")
endif()

function(sco_apply_compiler_flags target)
    if(MSVC)
        target_compile_options(${target} PRIVATE
            /W4 /WX /permissive- /Zc:preprocessor /Zi
            $<$<CONFIG:Release>:/O2>
        )
        target_compile_definitions(${target} PRIVATE _CRT_SECURE_NO_WARNINGS)
        get_target_property(_target_type ${target} TYPE)
        if(NOT _target_type STREQUAL "STATIC_LIBRARY")
            target_link_options(${target} PRIVATE
                /DEBUG
                "/PDBALTPATH:$<TARGET_PDB_FILE_NAME:${target}>"
                $<$<CONFIG:Release>:/OPT:REF /OPT:ICF>
            )
        endif()
    endif()
endfunction()

# ---- Modular static library (linked by both SkyrimCPUOptimizations.dll and CTest suites) ----
add_library(sco_modules STATIC
    src/lighting/bslight_fast_attach.cpp
    src/culling/occlusion_plane_cache.cpp
    src/shaders/shader_lookup_cache.cpp
    src/culling/culling_fast_paths.cpp
    src/scene/scene_traversal_fast.cpp
    src/scene/transform_sse.cpp
    src/render/dynamic_vb_cache.cpp
    src/sync/bsrwlock_read_fast.cpp
)
target_include_directories(sco_modules PUBLIC src)
sco_apply_compiler_flags(sco_modules)

# ---- Universal SKSE64 plugin DLL ----
add_library(SkyrimCPUOptimizations SHARED
    src/entry.cpp
)
target_link_libraries(SkyrimCPUOptimizations PRIVATE sco_modules ole32 shell32)
sco_apply_compiler_flags(SkyrimCPUOptimizations)

# ---- Automated unit and real-binary verification tests ----
if(SCO_BUILD_TESTS)
    enable_testing()

    add_executable(test_cpu_cores tests/test_cpu_cores.cpp)
    target_link_libraries(test_cpu_cores PRIVATE sco_modules ole32 shell32)
    sco_apply_compiler_flags(test_cpu_cores)
    add_test(NAME test_cpu_cores COMMAND test_cpu_cores)

    add_executable(test_binary_matchers tests/test_binary_matchers.cpp)
    target_link_libraries(test_binary_matchers PRIVATE sco_modules ole32 shell32)
    sco_apply_compiler_flags(test_binary_matchers)
    add_test(NAME test_binary_matchers COMMAND test_binary_matchers)
endif()

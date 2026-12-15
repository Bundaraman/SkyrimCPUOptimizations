# Skyrim CPU Optimizations

Heavily modded Skyrim spends most of its frame time on the main render and culling threads, even on fast CPUs. I built `SkyrimCPUOptimizations.dll` while profiling cities in LoreRim and Nolvus Awakening to cut down twelve of the biggest CPU hotspots without changing visuals or touching save files.

One DLL covers Skyrim SE 1.5.97, AE 1.6.x, and AE 1.7.x, both Steam and GOG. It needs no Address Library, no CommonLib, no ESP, and no scripts. You can add or remove it mid-playthrough.

Every hook checks the full target function body in `SkyrimSE.exe` at load time, including exact struct offsets and instruction boundaries. If another plugin already patched a function or a future update changes its layout, only that hook skips itself while the rest keep running. The four cache hooks also verify sampled hits against vanilla results during play and turn themselves off if anything ever disagrees.

## What it changes

1. **BSLightFastAttach.** Skips linked-list walks in `BSLight::AddGeometry` when the geometry already tracks that light in its `BSLightData` array, updating the active index in place. Sampled hits check against the vanilla linked list.
2. **OcclusionPlaneCache.** Caches `BSOcclusionPlane::BuildFrustum` per thread when a plane is clean. It checks exact camera coordinates, plane corners, flags, and all 84 output bytes with SSE2, and verifies sampled hits against vanilla `BuildFrustum`.
3. **ShaderLookupCache.** Places a lazily allocated per-thread 2-way by 2048 vertex and pixel shader cache plus an MRU slot in front of `BSShader::SetShader`. It installs at `kDataLoaded` with atomic call-site patches and calls the live resolved `SetVS` and `SetPS` targets so earlier rendering plugins stay in the chain. Table count or pointer changes invalidate slots automatically.
4. **BSCullingProcessFastCtor.** Replaces the 4,096-entry lock-free queue setup loop in `BSCullingProcess` construction, avoiding 8,192 `LOCK CMPXCHG` instructions and a redundant 32 KB clear per culler.
5. **FastGeometryCollector.** Cuts five redundant `AsGeometry` virtual calls per child down to one, skips hidden nodes early, and prefetches the next child's vtable, bounds, and shader property.
6. **NiNodeOnVisiblePrefetch.** Uses a direct tail call for single-child `NiNode` traversal and prefetches upcoming child cache lines at `+0x00`, `+0xE4`, and `+0x120` in the multi-child loop while reloading the child array across callbacks.
7. **FastFrustumCull.** Replaces `BSMultiBoundAABB::TestFrustum` with hoisted center and extent loads across active frustum planes, keeping vanilla NaN culling behavior.
8. **DynamicVBFrameCache.** Reuses identical dynamic vertex buffer uploads within the same frame across shadow, depth, and main passes in a 4,096-slot table. It tracks ring-buffer wraps and load transitions, and checks sampled hits with an order-sensitive hash.
9. **NiTransformMulSSE.** Replaces scalar `NiTransform::operator*` with an SSE4.1 version that handles aliased outputs safely. Requires CPU SSE4.1.
10. **NiCullProcessFastSSE.** Replaces `NiCullingProcess::Process` with a `_BitScanForward` active-plane loop that always restores the saved plane mask after `OnVisible`.
11. **NiAVObjectUpdateWorldDataSSE.** Uses 16-byte SSE transform copies and direct-to-destination transform multiplies in `NiAVObject::UpdateWorldData`. Requires CPU SSE4.1.
12. **BSRWLockReadFast.** Detours `BSReadWriteLock::LockForRead` during single-threaded `SKSEPlugin_Load` to an unwind-registered leaf fast path that reads the thread ID from `gs:[0x48]`, then falls back to a compiled slow path with 16 `PAUSE` retries before `Sleep`.

## Configuration

`Data\SKSE\Plugins\SkyrimCPUOptimizations.ini` is optional. All twelve hooks default to `1` and can be turned off individually with `0`.

Logs go to `Documents\My Games\Skyrim Special Edition\SKSE\SkyrimCPUOptimizations.log`, or `Skyrim Special Edition GOG` on GOG.

## Compatibility

Matcher tests verify all twelve hooks on real SE 1.5.97, AE 1.6.1170, and AE 1.7.104 binaries, and live gameplay tests verified all twelve hooks with 37,057 audited checks and 0 mismatches on LoreRim AE 1.6.1170 and Nolvus Awakening SE 1.5.97 with ENB. VR and SE builds older than 1.5.97 are skipped cleanly.

Every hook verifies the full target body and skips itself if another plugin already modified it. `ShaderLookupCache` installs at `kDataLoaded` and calls the live `SetVS` and `SetPS` targets present at that point. Any plugin hooking `SetVS` or `SetPS` after `kDataLoaded` would need `ShaderLookupCache=0`.

## Building and testing

Requires Visual Studio 2022 with C++ desktop tools, CMake 3.21+, and Python 3 with `pefile` for packaging checks.

```powershell
.\build.ps1
.\package.ps1
```

Optional real-binary matcher tests read paths from `SCO_TEST_EXE_1597`, `SCO_TEST_EXE_161170` or `SCO_TEST_DUMP_DIR_161170`, and `SCO_TEST_EXE_17104`. Set `SCO_REQUIRE_REAL_BINARIES=1` to fail if any fixture is missing.

## License

MIT License. See [LICENSE](LICENSE).

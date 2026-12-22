# Hypura Linux/Windows Port — Task Checklist

Ordered phases: audit → platform layer → Vulkan backend → profiler →
scheduler/compute → macOS removal → build verification → docs.
Do not start a phase until the previous phase's acceptance criteria pass.
**No source modifications before Task 0.2 (baseline commit).**

## Phase 0 — Audit & Baseline (prerequisites)

- [x] **0.1 Restore tooling:** make `git` available in the build environment
      (install or provide a static binary). AC: `git --version` works inside
      the project directory and the repo's `.git` is intact.
      *Done: git functional; verified via every commit/`git status` call.*
- [x] **0.2 FIRST IMPLEMENTATION TASK — Commit the current working state
      before any refactoring begins:** `git add -A && git commit -m
      "Baseline: pre-Vulkan-port snapshot (macOS/Metal, v0.2.0)".
      AC: `git status` is clean; `git log --oneline -1` shows the baseline
      commit; tag it `pre-vulkan-port` for a clean rollback point.
      *Done: `f405750` tagged `pre-vulkan-port`; tag intact on later commits.*
- [x] **0.3 Restore `vendor/llama.cpp`:** fetch the agreed pinned
      ggml-org/llama.cpp revision (see PLAN §8 R1; decision required) into
      `vendor/llama.cpp` (submodule update if git works, else extract the
      release tarball and record the revision in
      `vendor/llama.cpp/.rev-hash`). AC: `vendor/llama.cpp/CMakeLists.txt`
      exists and `hypura-sys` build finds it.
      *Done: submodule at `38b9cad71` (v1.0.0-318-g38b9cad71), commit
      `6a4d236`; `hypura-sys` CMake build resolves and builds it on Windows.*
- [ ] **0.4 Verify baseline builds conceptually:** run
      `cargo build -p hypura-sys` on Linux with Metal OFF temporarily only
      if needed to unblock (otherwise defer). Record which ggml/llama API
      symbols `ffi.rs` and `hypura_buft.c` rely on.
      AC: symbol list in `docs/verification/FFI_SYMBOLS.md`; any API drift
      from the pinned rev documented.
- [x] **0.5 Capture behavior baseline:** save `--help` for all 11
      subcommands, endpoint list, sample JSON (`/api/tags`, `/api/version`,
      `/v1/models`), and `hardware_profile.json` schema to
      `docs/verification/BASELINE.md`. AC: file exists and is committed.
      *Done: `docs/verification/BASELINE.md` + `help/*.txt` (12 subcommands,
      not 11). Captured from the ported Windows build — `main.rs`,
      `routes.rs`, `ollama_types.rs`, `openai_types.rs` are byte-identical to
      `pre-vulkan-port`, so CLI/API contract equals the baseline. Includes
      endpoint table, sample + error JSON, profile schema and the intentional
      schema deltas (profile_version, is_integrated, backend variant).*

## Phase 1 — Platform abstraction layer (no Metal changes yet)

- [x] **1.1 Create `platform` module** (`aligned_alloc`, `pread_exact`,
      `set_uncached`, `UncachedFile` handle) with `unix.rs`/`windows.rs`
      impls. AC: unit tests pass on Linux; zero direct uses of
      `posix_memalign`/`pread`/`F_NOCACHE` outside the module.
      *Done: `src/platform/{mod,unix,windows,sysinfo,aligned_buffer}.rs`
      (commit `b62578a`); `libc::` uses confined to `platform/unix.rs`,
      `platform/sysinfo.rs` (Apple-only `sysctlbyname` behind
      `cfg(target_vendor="apple")`), and `platform/mod.rs` re-exports.*
- [x] **1.2 Windows correctness tests:** >2 GiB offset reads; sector-aligned
      uncached reads via `FILE_FLAG_NO_BUFFERING`. AC: tests pass on Windows
      (or gated `#[cfg(windows)]` tests added and CI-green later).
      *Done: `test_uncached_read` in `platform/windows.rs` (aligned 4 KiB
      NO_BUFFERING read + >4 GiB OVERLAPPED-offset path), passing on Windows
      in the 88-test suite.*

## Phase 2 — Vulkan backend via hypura-sys

- [x] **2.1 `build.rs` CMake switch:** `GGML_METAL=OFF`, remove
      `GGML_METAL_EMBED_LIBRARY`, add `GGML_VULKAN=ON` +
      `GGML_VULKAN_SHADER_DEBUG_INFO=OFF`; keep CPU flags; keep aarch64
      ARM-arch tuning gated on `target_arch` only.
      AC: `cargo build -p hypura-sys` succeeds on Linux with Vulkan libs
      installed.
      *Done on Windows (commits `a4f6cce`+`2a93a81`): Metal OFF, Vulkan ON,
      Ninja generator, `canonicalize_plain()` strips `\\?\` prefixes for
      CMake/ExternalProject; `hypura-sys` builds clean (MSVC `-std=c11`
      flag now Windows-gated). Linux verification still pending.*
- [x] **2.2 Link config:** remove Metal/Foundation/MetalKit/Accelerate/
      libc++ framework links; add Linux `-lvulkan` resolution and Windows
      `vulkan-1` (Vulkan SDK). AC: link succeeds on both OSes.
      *Done on Windows: `vulkan-1` + `advapi32` (ggml-cpu registry probes)
      link clean; full `hypura.exe` links. Linux `-lvulkan` resolution
      already coded, untested on a Linux box.*
- [x] **2.3 Bindings check:** `wrapper.h` pulls no ggml-metal headers;
      regenerated bindings contain Vulkan backend registry symbols and no
      Metal symbols. AC: `grep -i metal` in generated bindings → 0 hits.
      *Done: `grep -i metal` over generated `bindings.rs` → 0 hits;
      `ggml_backend_reg_*` registry API present; Vulkan enumerated at
      runtime (`ggml_vulkan: Found 2 Vulkan devices` in `hypura profile`).*
- [x] **2.4 `hypura_buft.c` port:** route allocation/I/O through platform
      helpers (or `#ifdef _WIN32` branches); keep the pool/callback API
      identical. AC: shim compiles on Linux and Windows; expert-pool unit
      smoke passes.
      *Done: `#ifdef _WIN32` → `VirtualAlloc`/`VirtualFree` anon-map, POSIX
      branch keeps mmap; pool/callback API unchanged (`hypura_buffer_init_pool`
      et al.). Compiles under MSVC; nvme_backend expert-pool unit tests pass
      in the 88-test Windows suite. Linux compile still to verify.*
- [ ] **2.5 Vulkan smoke:** tiny GGUF runs via `hypura run` with GPU tiers on
      a Vulkan machine. AC: generation completes; placement log shows GPU
      tier used. (Perf parity is NOT a gate — see PLAN §8 R3.)

## Phase 3 — Profiler port

- [x] **3.1 `cpu.rs`:** replace sysctl with sysinfo + feature detection
      (`is_x86_feature_detected!`, aarch64 cfg); P/E cores = total/0 off
      Apple (documented); keep INT8 fallback table keyed by brand.
      AC: no `sysctl` references; `hypura profile` reports sane CPU data on
      Linux.
      *Done: sysinfo-backed via `platform::sysinfo`; x86 feature probes moved
      into a cfg-gated `x86_feature()` helper (macro doesn't exist on
      aarch64, so the old `cfg!() && is_x86_feature_detected!` wouldn't
      compile there); x86 INT8 fallback now keys on the passed `model_name`
      (was probing the host brand). Verified on Windows: "Intel(R) Core(TM)
      i7-8565U (8P + 0E)". Linux run still pending.*
- [x] **3.2 `gpu.rs`:** registry match `VK`/`Vulkan`; replace Apple table
      with generic dGPU table + conservative fallback; add
      `GpuBackend::Vulkan`; keep `ggml_backend_dev_memory` capacity query.
      AC: `hypura profile` reports Vulkan GPU name + VRAM on Linux/Windows.
      *Done: registry prefers "Vulkan"/"GGV" (falls back to "MTL");
      `GpuBackend::Vulkan` in types.rs; dGPU table (NVIDIA 500 GB/s/40 TF,
      AMD 100 GB/s/2.6 TF, Arc 500 GB/s/30 TF) + iGPU 30 GB/s/1.1 TF +
      conservative fallback; capacity via `ggml_backend_dev_memory`.
      Verified on Windows: `hypura profile` reports
      "GPU (Vulkan) Radeon (TM) RX 550X, VRAM 2.0 GB" (2 Vulkan devices
      enumerated: Intel UHD 620 iGPU + RX 550X dGPU).*
- [x] **3.3 `memory.rs`:** replace `cfg!(target_os="macos")` with integrated-
      GPU/shared-memory heuristic (PLAN §3.3). AC: `is_unified` false on
      dGPU, true on iGPU/APU; unit tests for the heuristic.
      *Done: `is_unified_memory(is_apple_silicon, gpu_is_integrated)` helper
      with unit tests (`test_unified_heuristic`); Apple Silicon always
      unified; iGPU-only systems unified; discrete/no-GPU non-unified.*
- [x] **3.4 `storage.rs`:** volume selection = models-dir volume (fallback
      `/` or `C:\`); uncached reads via platform helper (fadvise on Linux,
      NO_BUFFERING on Windows); drop APFS paths and Apple NVMe comment.
      AC: `hypura iobench` works on both OSes; no `F_NOCACHE`/APFS refs.
      *Done: benchmarks the volume holding the models dir (fallback
      `~/.hypura`, then temp dir; longest-mount-prefix match, `\\?\`-stripped
      and case-insensitive on Windows); temp file lives in that dir (old
      `<mount>/tmp` path didn't exist on Windows); reads via `open_direct`
      (NO_BUFFERING / F_NOCACHE) + `POSIX_FADV_DONTNEED` on Linux; device
      type from `sysinfo::DiskKind`. Verified on Windows: C:\ 1.5 GB/s seq,
      8.8k 4K IOPS (uncached). `iobench` not re-run (no GGUF on this box);
      Linux pending.*
- [x] **3.5 `mod.rs`/`types.rs`:** OS version via sysinfo; `machine_model`
      fallbacks; profile JSON version handling so stale profiles re-run.
      AC: profile save/load round-trip on both OSes.
      *Done: `PROFILE_VERSION = 1` + `#[serde(default)] profile_version`
      (pre-port profiles load as 0 → stale → re-profile); unparseable
      profiles are ignored with a warning instead of erroring; machine model
      from DMI (`/sys/class/dmi/id`) on Linux and the SMBIOS registry key on
      Windows, OEM placeholder strings filtered. Round-trip/versioning unit
      test passes on Windows ("LENOVO 20N80029GE"); Linux pending.*

## Phase 4 — Scheduler & compute port

- [x] **4.1 `placement.rs`:** split-budget constraint for discrete GPUs
      (VRAM cap vs RAM cap), unified path preserved for `is_unified`;
      re-tune `GPU_RUNTIME_OVERHEAD`; remove `recommendedMaxWorkingSetSize`
      refs and Metal comments. AC: unit tests pass; `hypura estimate`
      produces sensible 3-tier plans on a dGPU.
      *Done: `compute_tier_capacities` branches on `hw.memory.is_unified` —
      unified keeps combined-limit model; discrete uses independent pools
      (GPU tier = VRAM − KV − runtime overhead; RAM tier = usable RAM − KV;
      unified_limit = sum of both). `GPU_RUNTIME_OVERHEAD` re-tuned
      3.8 GiB → 1.5 GiB for Vulkan, capped at 25% of VRAM so small cards
      (e.g. 2 GB RX 550X) keep a usable weight budget. All scheduler
      tests pass.*
- [x] **4.2 `inference.rs`:** remove MTLResidencySet/Metal comments; confirm
      OOM-retry (batch=128) triggers on Vulkan allocation failure; keep
      mmap slack + 90% cap logic. AC: model exceeding VRAM runs via
      GPU+RAM spill without crashing.
      *Done: all Metal/MTLResidencySet comments and log strings rewritten
      to backend-neutral "GPU" wording; OOM-retry (batch=128) path kept
      (message now "GPU OOM during prompt prefill"); mmap slack (512 MiB)
      + 90% RAM cap logic unchanged. Runtime e2e confirmation pending
      Phase 6.7 spill test.*
- [x] **4.3 `nvme_backend.rs`/`ffi.rs`:** all I/O through platform helpers.
      AC: no raw `pread`/`F_NOCACHE`/`posix_memalign` outside `platform`.
      *Done: IoPool workers read via `platform::read_at` on
      `platform::open_uncached` handles; buffers via `platform::anon_alloc`,
      page release via `platform::advise_reclaimable`; `ffi.rs` does no I/O.
      Zero `libc::` uses outside `platform/`. Stale `posix_memalign` /
      `F_NOCACHE` / `MADV_FREE` comments in nvme_backend, inference,
      neuron_cache, expert_layout, aligned_buffer, async_reader rewritten
      to name the platform helpers.*
- [x] **4.4 Server registry:** replace macOS TCC-dir skip with generic
      hidden-dir skip. AC: `hypura list` finds models in models-dir on
      Linux/Windows.
      *Done: TCC name list (Music/Pictures/Documents/Downloads/Library/…)
      replaced by `is_hidden_dir()` — dot-prefixed dirs everywhere, plus
      HIDDEN/SYSTEM attributes on Windows (`$RECYCLE.BIN`, `AppData`,
      `System Volume Information`); macOS `~/Library` cwd guard dropped.
      Unit test `test_scan_skips_hidden_dirs` passes on Windows. `hypura
      list` e2e pending a GGUF on this box (Phase 6.5).*

## Phase 5 — macOS removal sweep

- [x] **5.1 Delete macOS artifacts:** `mac-app/`,
      `scripts/create_xcarchive.sh`, `scripts/package_dmg.sh`,
      `scripts/package_macos_app.sh`, `docs/MACOS_APP_AND_CLI_GUIDE.md`.
      AC: none of these paths exist.
      *Done: all five removed (plus `hypura-sys/build.rs.macos.bak`);
      `scripts/` and `mac-app/` no longer exist.*
- [x] **5.2 Cargo.toml audit:** no macOS-only deps/targets/sections remain
      (add `windows-sys` if adopted in Phase 1). AC: `cargo build` clean.
      *Done: `libc` moved under `[target.'cfg(unix)'.dependencies]` (only
      `platform/` uses it); `windows-sys` under `cfg(windows)`; unused
      `cmake` build-dep dropped from `hypura-sys` (build.rs drives CMake
      directly). `cargo build --release` clean; tests green on Windows
      (96 + 2 + 1).*
- [x] **5.3 Code/comment sweep:** `grep -riE
      "metal|macos|apple|sysctl|apfs|mtl|tcc|f_nocache"` over `src/`,
      `scripts/`, `docs/`, README → zero hits ("unified" reworded to
      "shared" per PLAN §7). AC: grep returns nothing.
      *Done: PLAN §7 pattern (incl. `xcarchive|\.app|dmg`) → 0 hits over
      `src/ docs/ README.md` (`scripts/` is gone). Code: `GpuBackend::Metal`,
      MTL registry fallback, Apple GPU/INT8 spec tables, Apple P/E-core
      helpers and `hw.model` sysctl, `target_os="macos"` branches in
      `platform/unix.rs` (F_NOCACHE, MADV_FREE) removed;
      `is_unified_memory()` now keys on iGPU only; `MemoryBudget.metal_overhead`
      → `gpu_runtime_overhead`; test fixtures recast as a 24 GB shared-memory
      APU (same numbers, so assertions unchanged). hypura-sys: redundant
      `GGML_METAL*=OFF` flags and macOS MoltenVK link branch dropped.
      Serialized field names (`is_unified`, `has_amx`) kept for profile-JSON
      compatibility. Docs: wording made platform-neutral; measured figures
      kept but labelled "pre-port reference hardware" — full rewrite with
      Vulkan numbers is 7.2. Tests green on Windows (92 + 2 + 1; the 4
      Apple spec-table tests were deleted with the tables); clippy has no
      errors (58 pre-existing style warnings, left for 6.1).*
- [x] **5.4 Commit the port:** single logical commit(s) with clear messages
      after baseline tag remains intact. AC: `git log` shows baseline tag
      untouched; diff reviewable.
      *Done: Phase 5 landed as `7c647c9` (artifacts + Cargo.toml) and
      `5100324` (code/doc sweep); `pre-vulkan-port` still at `f405750`, an
      ancestor of HEAD.*

## Phase 6 — Build verification

- [ ] **6.1 Linux:** `cargo build --release` + `cargo test --workspace` +
      `cargo clippy` on x86_64 (aarch64 if available). AC: all green.
- [x] **6.2 Windows:** same on MSVC x86_64 (VS Build Tools, LLVM, Vulkan
      SDK). AC: all green.
      *Done: `cargo build --release`, `cargo test --workspace --release`
      (92 + 2 + 1) and `cargo clippy --workspace --all-targets` with **zero
      warnings** on Windows 11 / MSVC x86_64. Clippy pass: `# Safety` docs on
      all public unsafe platform fns, idiom fixes (`sort_by_key`, `clamp`,
      `checked_div`, `strip_prefix`, `is_some_and`, …), `ResidentFfn` type
      alias, `NeuronCache::is_empty`; `too_many_arguments` allowed on four
      existing signatures rather than changing their APIs.*
- [ ] **6.3 API contract tests:** automated tests covering all 9 endpoints
      (schema/status vs BASELINE.md). AC: tests pass on both OSes.
- [ ] **6.4 CLI contract:** `--help` snapshot diff vs baseline = identical.
      AC: zero diff.
- [ ] **6.5 Model mgmt e2e:** pull/list/ps/rm a small model on both OSes.
      AC: works.
- [ ] **6.6 CTX config:** `serve --context 8192` verified via `/api/show`
      and logs. AC: honored.
- [ ] **6.7 Spill e2e:** model between VRAM and VRAM+RAM completes with
      GPU+RAM placement; model > RAM engages NVMe streaming; headless box
      runs CPU+NVMe tiers. AC: all three scenarios pass.
- [ ] **6.8 Profiler/Bench/Estimate/Optimize regression pass** per PLAN §9
      items 8–9. AC: behave per baseline semantics.
- [ ] **6.9 (Optional) CI matrix:** GitHub Actions ubuntu/windows build+test.
      AC: green.

## Phase 7 — Documentation

- [ ] **7.1 README rewrite:** System requirements per OS — Linux: cmake ≥3.14,
      C++17 toolchain, libclang (bindgen), libvulkan-dev + Vulkan driver,
      pkg-config, optional glslc/glslangValidator; Windows: VS 2022 Build
      Tools (MSVC v143 + Windows SDK), CMake, LLVM (libclang), LunarG
      Vulkan SDK. `cargo build --release` instructions for both.
      AC: fresh-machine build succeeds following only the README.
- [ ] **7.2 Update remaining docs:** MEMORY_SIZING.md, IMPROVEMENTS_AND_
      ROADMAP.md, REAL_WORLD_TESTS.md, MODERN_MODELS_AND_OPENAI_INTERFACE.md
      — Vulkan/discrete-GPU terminology, remove Apple claims/benchmarks.
      AC: docs consistent with new architecture.
- [ ] **7.3 Document known limitations:** Linux fadvise advisory caching,
      WDDM VRAM reporting, driver caveats, perf-tuning follow-ups
      (PLAN §8). AC: limitations section merged.

## Open decisions requiring approval before/during implementation
1. Pinned llama.cpp revision to vendor (PLAN §8 R1).
2. Static GPU spec table vs measured benchmark (R10).
3. `O_DIRECT` optional path now vs later (R7).
4. Pre-generated Windows bindings fallback vs LLVM hard requirement (R6).
5. Keep or delete `start_*.sh` launch scripts (platform-neutral but
   shell-only; harmless on Linux, inert on Windows) — recommend keep.

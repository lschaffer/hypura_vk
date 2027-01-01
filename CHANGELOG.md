# Changelog

All notable changes to the **Hypura** project are documented in this file.

---

## [0.2.1] - 2027-01-01

### MoE models larger than VRAM, faster prefill, agent prompt cache

Measured on a rented RTX 5090 32 GB (84 GB RAM, 48 cores, CUDA build).

- **Auto-sized prefill batch:** 2048 on GPUs with ≥20 GB, 1024 on ≥12 GB,
  else 512, halved while the attention scratch for the context would exceed
  5% of VRAM; partially offloaded models keep 512. Override with `--batch`,
  the dashboard / tray settings, a model profile or `HYPURA_BATCH`. Qwen 4
  35B-A3B on an RTX 5090 (CUDA): prefill **8,200–9,600 → 11,100–13,700
  tok/s**; a 154K-token prompt at 256K context prefills in 14 s (batch 1024).
- **MoE models larger than VRAM on discrete GPUs:** all layers go to the GPU
  and only the routed-expert tensors of the first layers stay in RAM (as few
  as fit; like llama.cpp's `--n-cpu-moe`), instead of splitting whole layers.
  Decode threads are capped at 8 in this layout, since every RAM-expert layer
  is a GPU↔CPU hand-off that synchronises all threads; prefill keeps every
  core (`HYPURA_THREADS` / `HYPURA_THREADS_BATCH` override;
  `HYPURA_MOE_CPU_EXPERTS=0` restores the layer split). RTX 5090 32 GB +
  84 GB RAM, 48 cores:
  - Mistral 5 Nano 95B-A7B Q4_K_M (53 GB), 32K prompt: prefill
    **154 → 317 tok/s**, decode **15.9 → 39.8 tok/s**.
  - Qwen3.8-Flash-Next 125B-A6B (119 GB): decode **12.5 → 20.6 tok/s**.
- **GPU prefill for the MoE layout (CUDA):** large prefill micro-batches
  stream the RAM experts to the GPU (llama.cpp `op_offload`, ubatch from the
  auto batch size) with VRAM reserved for it when choosing the expert split
  (ubatch 4096 without a reserve ran out of memory). Mistral 5 Nano: prefill
  **317 → 1,700–1,740 tok/s**, decode 39.8 → 36–37 tok/s (one more expert
  layer in RAM). Off by default on Vulkan, which offloads decode ops too
  (decode 27.9 → 17.8 tok/s); `HYPURA_OP_OFFLOAD=1` / `0` forces it.
- **Prompt cache survives context growth:** the per-request KV context grows
  with the conversation, and each resize threw away the cached prefix, so agent
  turns re-prefilled everything. The prefix is now carried into the new
  context, which also grows in larger steps. Hybrid recurrent models (Qwen 4,
  Nemotron-style) checkpoint 32 tokens before the generation prompt, which the
  next turn re-renders differently. 3-turn agent chat (23K → 38K tokens):
  Mistral 5 Nano **131 → 33 s**, later turns prefill only the new tokens.
- **Prompts longer than the context are rejected** with HTTP 400
  `context_length_exceeded` (OpenAI error format; Ollama endpoints return
  `{"error": …}`) before anything is prefilled. They used to be cut from the
  start, silently dropping the system prompt and tool definitions (an agent
  sent 169K tokens to a 128K context and waited ~100 s for a broken answer).

---

## [0.2.0] - 2026-12-30

### 🐧 Linux, CUDA & rented GPUs — Qwen 4 at 90 tok/s on a 24 GB MIG slice

Validated on a RunPod RTX PRO 6000 Blackwell MIG 1g.24gb pod (CUDA 13.2):
Qwen 4 35B-A3B Q4_K_M runs with all 42 layers on the GPU at **88–90 tok/s**
generation and **~2,800–3,200 tok/s** prefill, driving the CumulusAI agent app
(Windows) through an SSH tunnel. Demo: <https://youtu.be/9K1WtFl19i4>.

#### Build & platforms

- **Linux build** fixed and documented: link `libstdc++` (not `libc++`) on
  Linux; Ubuntu 24.04 package list (`glslc`, `spirv-headers`);
  `scripts/linux_setup.sh` installs deps + Rust, checks Vulkan/CUDA and builds.
- **Optional CUDA backend:** `HYPURA_GPU_BACKEND=cuda` (default arch `native`,
  `CMAKE_CUDA_ARCHITECTURES` overrides). Works on MIG slices, which do not
  support Vulkan.
- **llama.cpp 38b9cad71 → 80d05b1e6** (same as upstream Hypura 0.3.8): Qwen 4
  (`qwen4exp` graph, `qwen4` pre-tokenizer). The new Vulkan backend's runtime
  shader codegen needs `shaderc_combined`, now linked when built.
- **Containers:** RAM and CPU limits come from cgroups (a 31 GB / 6.8-CPU pod
  was profiled as 1 TB / 256 cores); `cmake --build` gets an explicit job count
  (it ran ~100 nvcc jobs and the OOM killer took down the server).
- **Threads** default to physical cores (all logical CPUs: 0.3 vs 20 tok/s in
  WSL2); `HYPURA_THREADS` overrides.

#### Placement & performance

- GPU budget reserves the real sliding-window KV size (Gemma 3/4) and scales
  the runtime reserve with VRAM on discrete cards (8%, ≥1.5 GB; was a fixed
  3.8 GB that left 4.7 GB of a 24 GB card idle).
- Hybrid recurrent / linear-attention models detected from GGUF metadata
  (`full_attention_interval`, `recurrent_layers`, `ssm.*`) instead of a name
  list. Qwen 4: 40 → 42 GPU layers incl. `output.weight`; **51 → 90 tok/s**
  generation, **765 → 3,200 tok/s** prefill.
- Experimental `HYPURA_OP_OFFLOAD=1` (prefill op-offload on discrete GPUs).
#### Chat, reasoning & sampling

- **Model-embedded chat templates:** families without a built-in prompt format
  render the GGUF `tokenizer.chat_template` with minijinja (fixes
  muse-glimmer); `<atem:function_calls>` tool calls are parsed.
  `HYPURA_CHAT_TEMPLATE=gguf|builtin`.
- **Thinking as `reasoning_content`** (streamed and non-streamed); unclosed
  thinking never leaks into `content`; Harmony `to=self … <|eom|>` recognised.
- **Thinking budget:** when the model has thought for the budget, Hypura closes
  its reasoning block so it answers (qwen4 had spent all 8,092 `max_tokens`
  thinking on a 46K-token tool result and returned nothing).
  `HYPURA_REASONING_BUDGET`, or reasoning effort low/medium/high.
- **Prefill progress in the SSE stream** in upstream's format
  (`[Hypura] Prefill: …` as `reasoning_content` + `hypura_status`).
- **UTF-8 fix:** emoji split across tokens were decoded piece by piece and
  became `�`; pieces are now reassembled. A stream-filter panic on emoji near a
  tag boundary (which silently ended streams) is fixed.
- **Sampling:** `presence_penalty` / `frequency_penalty` follow OpenAI
  semantics (presence was misused as `repeat_penalty`); `repeat_penalty`
  defaults to 1.0 (was 1.1, damaging tables/JSON); requests may send `top_k`,
  `min_p`, `repeat_penalty`; profiles hold per-model sampling defaults.

#### Server & UI

- **Web dashboard** at `/dashboard` (status with live prefill/generation
  progress, load/unload, profiles incl. sampling, runtime settings, live log),
  with `/api/hypura/{load,settings,logs}`. Status answers immediately while a
  model loads; tier bars show where llama.cpp actually put the weights.
- **Windows tray:** live log window (auto-scroll, clear, copy, keep on top)
  replaces opening Notepad; dashboard shows in-flight progress; **Open Web
  Dashboard** (tray menu + dashboard button), with a hint when the port is one
  browsers block. Default port **6000 → 8700** for new installs (browsers
  refuse 6000; 8600 is left to `pod_tunnel.ps1`); saved settings keep their port.
- **Windows release packaging:** `packaging/windows/build_windows_release.ps1`
  builds a signed MSIX (tray app + `hypura.exe`, self-contained .NET,
  app-local VC++ runtime, Start-menu entry, `hypura` execution alias), the
  self-signed `.cer`, `Install-Hypura.ps1` and a portable zip for GitHub
  Releases.
- **Pod tooling:** `scripts/start_hypura.sh` (start/stop/status/log on a pod)
  and `scripts/pod_tunnel.ps1` (SSH tunnel on port 8600 with auto-reconnect —
  Chrome blocks port 6000).

### 🪟 Windows/Vulkan Port — Milestone 2, Tray App & Upstream Sync

#### Upstream 0.2.8 → 0.3.8 sync, steps 1–2 (see `docs/UPSTREAM_SYNC.md`)

- **Fix:** `intercept_router_output` read the MoE router tensor's `data`
  pointer directly, which on Vulkan is device memory (garbage expert IDs or
  a crash). Router IDs are now copied via `ggml_backend_tensor_get` when the
  tensor has a backend buffer. Expert cap raised 64 → 4096 (Qwen 4 has 256),
  plus I32 type and `ggml_nbytes` bounds checks.
- **Compact sliding-window KV caches** (`swa_full = false`): SWA layers
  allocate window + ubatch cells instead of the full context (Gemma 4 26B at
  48K: ~5.1 GiB → ~200 MiB). `HYPURA_SWA_FULL=1` restores the old behaviour.
- **`GGML_CPU_REPACK=ON`**: interleaved CPU kernels. Only takes effect on
  CPU-only setups; with a Vulkan device present llama.cpp keeps CPU weights in
  the GPU host buffer type.

#### Windows tray app (`ui/HypuraTray`, Avalonia, .NET 10)

- Tray icon coloured by server state; single instance; spawns
  `hypura serve` (port 6000) in a `KILL_ON_JOB_CLOSE` Job Object, logging to
  `%LOCALAPPDATA%\Hypura\logs\hypura.log`; detects an already running server.
- Dashboard (status, tok/s, expert cache hit rate, GPU/RAM/NVMe tier bars,
  Unload, start/stop), Models tab with per-model profile editor, Settings
  saved to `%LOCALAPPDATA%\Hypura\tray.json`.
- Models folder picker; an empty models dir falls back to `models\` next to
  `hypura.exe`.

#### Server

- `GET /api/hypura/status`, `POST /api/hypura/unload` and
  `GET/POST/DELETE /api/hypura/profiles` (per-model `context_size`,
  `kv_quant`, `reasoning_effort` in `~/.hypura/profiles.json`, override with
  `HYPURA_PROFILES_PATH`).
- Registry skips hidden directories generically.

#### Vulkan scheduling & profiler

- `GpuBackend::Vulkan` profiler; split-budget placement for discrete GPUs
  (GPU tier = VRAM − KV − runtime overhead, RAM tier independent); runtime
  overhead capped at 25% of VRAM so small cards keep a usable weight budget.
- Profiler: storage benchmark on the models-dir volume with uncached reads,
  machine model from DMI / SMBIOS, `PROFILE_VERSION` so pre-port profiles
  re-run.

#### Cleanup

- macOS/Metal code paths, artifacts and terminology removed; workspace is
  clippy-clean and `cargo fmt`-formatted.

---

## [0.2.0-windows-vulkan.1] - 2026-12-15

### 🪟 Windows/Vulkan Port — Milestone 1

First release of the Windows port. The macOS/Metal backend is replaced by a
**Vulkan** backend (via llama.cpp `GGML_VULKAN=ON`), and all OS-specific
primitives moved behind a new platform abstraction layer. The crate version
stays `0.2.0`; this is a platform-milestone tag.

#### Platform abstraction layer (`src/platform/`)

- New `platform` module isolating every OS-specific primitive behind a common
  API with `unix.rs` / `windows.rs` implementations:
  - `aligned_alloc` / `aligned_free` — `posix_memalign` vs `_aligned_malloc`
  - `open_direct` / `open_uncached` / `read_at` — `F_NOCACHE` + `pread` vs
    `FILE_FLAG_NO_BUFFERING` + `FILE_FLAG_SEQUENTIAL_SCAN` + `ReadFile`
    with `OVERLAPPED` (owned `UncachedFile` handle wrapper on Windows)
  - `anon_alloc` / `anon_free` — `mmap(MAP_ANON|MAP_PRIVATE)` vs
    `VirtualAlloc(MEM_RESERVE|MEM_COMMIT, PAGE_READWRITE)`
  - `advise_reclaimable` — `MADV_FREE`/`MADV_DONTNEED` vs `DiscardVirtualMemory`
  - `sysinfo` — CPU/RAM/hardware detection (brand string via registry on
    Windows, `sysctl` on macOS, `/proc` on Linux)
- Zero direct uses of `posix_memalign`/`pread`/`F_NOCACHE` remain in
  `src/` outside the platform layer.

#### llama.cpp / hypura-sys

- Vendored llama.cpp submodule refreshed to `38b9cad71`; CMake config now
  `-DGGML_METAL=OFF -DGGML_VULKAN=ON -DGGML_CPU=ON`, linking static
  `llama`, `ggml`, `ggml-base`, `ggml-cpu`, `ggml-vulkan` + dynamic
  `vulkan-1` (Windows) / `libvulkan` (Linux/macOS).
- `hypura_buft.c` (custom GGML buffer type) ported: `#ifdef _WIN32` branches
  use `VirtualAlloc`/`VirtualFree` for the demand-zero anon mappings; pool/
  callback API unchanged. MSVC-safe build (no `-std=c11` flag on Windows).
- Build links `advapi32` for `ggml-cpu`'s registry-based CPU brand probe.

#### Path & environment portability

- `HOME` → `HOME`/`USERPROFILE` fallback everywhere (model dirs, Ollama dir,
  co-activation stats); removed hardcoded `/Volumes/RealtekData/models`
  fallbacks from `model/pull.rs` and `server/registry.rs`.
- Registry cwd-scan guard now filesystem-root aware (`/` on Unix, `C:\` on
  Windows) and skips `~/Library` only on non-Windows.
- Profiler storage detection handles drive-letter mount points (`C:\`).

#### Verification

- `cargo build` green on Windows (MSVC), Vulkan link OK.
- `cargo test` on Windows: **88 passed / 0 failed** (two consecutive runs,
  cold 43.22 s / warm 17.81 s), including platform `sysinfo` sanity tests.
- `hypura.exe --version` and CLI help verified.

#### Known limitations (Windows)

- Direct-I/O reads require sector-aligned offsets/sizes/buffers;
  `open_uncached` (page-cached) path used where alignment is not guaranteed —
  functional parity, perf parity is a follow-up (see `tasks.md` Phase 2.5).
- WDDM VRAM reporting may under/over-report on some drivers.
- `tasks.md` phases 3–7 (profiler polish, scheduler/compute tuning, e2e
  regression, full docs sweep) remain open.

---

## [0.2.8] - 2026-11-24

### 🚀 Ollama Registry Pull, `llama.cpp` Upgrade & Inkling 2 Mini Support

#### 1. Ollama Registry & Hugging Face Tree API Pull (`src/model/pull.rs`, `src/cli/pull.rs`, `src/server/routes.rs`)
* Added `resolve_pull_spec_async` so `hypura pull` and `POST /api/pull` can download any GGUF model directly from the **Ollama Registry** (`registry.ollama.ai`) by bare `model` / `model:tag` or `namespace/model:tag`.
* Added clear detection and guidance when an Ollama registry tag uses per-tensor format (`application/vnd.ollama.image.tensor`) instead of GGUF.
* Added live **Hugging Face Tree API** resolution for `owner/repo:quant` queries (auto-selecting exact `.gguf` files, skipping `mmproj` and non-first shards, and stripping `-GGUF` suffixes on fallback filenames).

#### 2. Submodule Upgrade to `llama.cpp` `51831d47d` (`vendor/llama.cpp`)
* Upgraded `vendor/llama.cpp` from `b12086` (`749db7f03`) to `51831d47d` (post-`b12653`), adding native **Metal NVFP4** support (`#32825`), **Inkling 2 Mini** looped-transformer support (`#32694`, `#32704`), and fused DeepSeek-V4 / GLM MoE routing on Metal.

#### 3. Modern GGUF Quant Block Sizes & MoE `.scale` Handling (`src/model/gguf.rs`, `src/model/tensor_role.rs`)
* Added exact GGML block sizes for `TQ1_0 (34)`, `TQ2_0 (35)`, `MXFP4 (39)`, `NVFP4 (40)`, `Q1_0 (41)`, `Q2_0 (42)`, and `F8_E4M3 (43)` so 2026 quantized models report accurate memory sizes and stay in unified memory instead of spilling to NVMe.
* Restricted `is_fused_expert_tensor()` to `.weight` tensors only so tiny `.scale` / `.input_scale` / `.bias` auxiliary tensors remain resident on Metal GPU.

#### 4. Inkling 2 Mini Chat/Tool Template, Thinking Control & Stability (`src/server/chat.rs`, `src/server/streaming.rs`, `src/server/openai_types.rs`, `src/compute/ffi.rs`, `src/compute/inference.rs`)
* Added native Inkling 2 chat & tool-calling formatting (`<|message_system|>`, `<|message_user|>`, `<|message_model|>`, `<|message_tool|>`, `tool_declare<|content_xml|>`, `<|content_invoke_tool_json|>`) and stream filtering for `<|content_thinking|>...<|end_message|>`.
* Added `think` and `reasoning_effort` request fields on `OpenAIChatCompletionRequest` so `"think": false` / `"reasoning_effort": "none"` emits `Thinking effort level: 0`.
* Automatically disables `llama.cpp` graph reuse (`LLAMA_GRAPH_REUSE_DISABLE=1`) for `inkling2*` architectures to avoid a `GGML_ASSERT(i1 >= 0 && i1 < ne1)` crash in `ggml_compute_forward_set_rows` on full-ubatch prefills, and offloads all expanded logical layers (`999`) for looped architectures.
* **Hardware Requirement Note — Inkling 2 Mini (`inkling2_loop`)**: Requires **32 GB+ Unified Memory** (RAM) for practical speed. On 24 GB Macs, its 15.5 GB weights + 48 looped layers' F16 KV cache (2.6–5.1 GB at 16k–32k) + Metal compute buffers exceed the ~18.6 GB GPU working set, forcing partial CPU offload (~235 graph splits, ~7–8 tok/s prefill). For 24 GB Macs, use `lklimek/gemma4-text:26b-a4b-it-qat`, `devstral-small-2`, `ministral-3:14b`, or `qwen3:14b`.

---

## [0.2.7] - 2026-11-12

### 🐛 Multi-Shard GGUF & Sparse MoE Reasoning Fixes

#### 1. Multi-Shard Split GGUF Native Mmap Support (`src/model/gguf.rs`, `src/scheduler/placement.rs`, `src/compute/inference.rs`)
* Added `GgufFile::is_split()` detecting multi-file GGUF partitions (`split.count > 1`, `split.no`, or `*-00001-of-00004.gguf`).
* Fixed GGUF header parsing for 16-bit metadata fields (`Uint16` / `Int16` in `as_u32()`).
* Bypassed single-file streaming controllers (`try_expert_streaming_assign`, `try_dense_ffn_streaming_assign`) for split models, automatically remapping `StorageTier::Nvme` to `StorageTier::Ram` so `llama.cpp` natively memory-maps all split shards.
* Prevented `Hypura_NVMe` custom buffer type from performing single-descriptor `pread` on multi-shard files, which previously caused uninitialized all-zero weights and incoherent token soup across MoE layers.
* Updated `select_partial_offload_strategy_with_plan` to enforce `PartialOffloadStrategy::StandardMmap` for split models, eliminating 38+ GiB virtual memory allocation spikes caused by cross-shard intra-file offset differences.

#### 2. Submodule Upgrade to `llama.cpp` b12086 (`vendor/llama.cpp`)
* Upgraded `vendor/llama.cpp` submodule to official release `b12086` (`749db7f03`), preserving custom GLM-4 MLA support while adding official upstream support for `Q2_0` (type 42) and direct QSA attention selection (`build_qsa_sel`).
* Resolves attention-mask matrix corruption during autoregressive decoding on hybrid SSM/MoE architectures (such as `Qwen 3.8 Flash Next` / `qwen3next`).

#### 3. ModelManager Idle Reaper In-Flight Request Protection (`src/server/manager.rs`)
* Updated `maybe_unload_idle` to verify active request locks and reference counts (`Arc::strong_count(&active.loaded) > 1 || active.loaded.try_lock().is_err()`).
* Postpones the idle timeout timestamp (`active.last_used = Instant::now()`) while long prompt prefill or token generation requests are actively executing.
* Fixed case-insensitive model name matching in `get_or_load` so requests can match active models regardless of capitalization.
* Increased default `IDLE_TIMEOUT` in `start_qwen_flash.sh` to 1800s (30 minutes).

#### 4. Model Library Management: Pull, Rm, and Runtime Directory Overrides (`src/model/pull.rs`, `src/cli/pull.rs`, `src/cli/rm.rs`, `src/server/routes.rs`)
* **CLI `hypura pull <model>` & Ollama `POST /api/pull`**: Added model downloading with live resume (`curl -C - -L`), progress bar, speed reporting, and Ollama-compatible NDJSON streaming (`{"status": "downloading", "total": ..., "completed": ...}`).
* **Model Alias Resolution**: Resolves top 2026/2025 coding & tool-calling models (`gemma-4:26b`, `gemma-4:31b`, `qwen3.8:27b`, `qwen2.5-coder:32b`, `mistral-small:24b`, `deepseek-coder-v2-lite`), arbitrary HuggingFace repos (`owner/repo:quant`), and direct GGUF URLs.
* **CLI `hypura rm <model>` & Ollama `DELETE /api/delete`**: Safely removes model files (and all multi-shard parts) from the library, automatically unloads active instances if needed, and refreshes the model registry.
* **Runtime Models Directory Overrides**: Default models library can be overridden at runtime via `--models-dir` CLI flag, `models_dir` JSON parameter in `/api/pull` & `/api/delete`, `HYPURA_MODELS_DIR` environment variable, or automatic fallback to `/Volumes/RealtekData/models`.

#### 5. Native macOS Settings Window & Permission Protection (`mac-app/HypuraMenuApp.swift`, `src/server/registry.rs`)
* **macOS Settings / Preferences Window**: Added AppKit preferences window to `Hypura.app` with folder browser (`NSOpenPanel`), port input, context size dropdown (`32k`, `16k`, `8k`, `4k`), idle timeout, KV quantization (`q8_0`, `q4_0`, `f16`), server start/stop/restart controls, and persistent storage via `UserDefaults`.
* **TCC Permission Protection**: Prevented recursive scanning of `$HOME` when launched via Finder/LaunchServices, explicitly skipping macOS protected user folders (`Music`, `Pictures`, `Movies`, `Library`, etc.) to eliminate Apple Music/Media authorization dialogs.
* **Automatic Ollama Storage Discovery**: Automatically detects and resolves `/Volumes/RealtekData/OllamaModels` and `~/.ollama/models` symlinks, discovering existing installed models out-of-the-box.

---

## [0.2.6] - 2026-11-08

### 🐛 Bug Fixes & Agentic Coding Optimizations

#### 1. Quantized KV Cache Scaling in Metal GPU Budget (`src/compute/inference.rs`, `src/scheduler/placement.rs`)
* Fixed `compute_gpu_budget` subtracting unquantized FP16 KV memory at 16k–128k contexts instead of applying the auto-selected `Q4_0` ($0.28\times$ at $\ge 32\text{k}$ or $> 4\text{ GiB}$ raw KV) and `Q8_0` ($0.53\times$ at $\ge 16\text{k}$ or $> 500\text{ MiB}$ raw KV) multipliers.
* Restores ~5–7.5 GiB of Metal GPU layer offload budget for 26B–30B models (e.g., Gemma 4 26B) on 24 GB / 32 GB Apple Silicon Macs at 32k+ default context.

#### 2. Persistent Context & In-Memory Prompt Prefix KV Reuse (`src/compute/inference.rs`, `src/compute/ffi.rs`)
* Added persistent `CachedSession` on `LoadedModel` to reuse `LlamaContext` and cached token prefixes across consecutive HTTP requests instead of rebuilding the context from token 0 on every turn.
* Added `LlamaModel::n_swa`, `LlamaContext::clear_memory`, and `LlamaContext::trim_kv_to_prefix` with sliding-window attention (`n_swa`) and hybrid recurrent cache validation (`llama_memory_seq_rm` / `llama_memory_seq_pos_min`), cleanly falling back to full sequence reset when partial suffix removal is unsupported.
* Dramatically accelerates multi-turn coding-agent workflows that resend 10k–25k system + tool-schema tokens on every request.

#### 3. Streaming Keep-Alive Heartbeats & Proxy Anti-Buffering (`src/server/streaming.rs`, `src/server/routes.rs`)
* Added 15-second SSE `: keep-alive` comments (`sse_openai_chat_stream`, `sse_openai_completion_stream`) and empty NDJSON delta heartbeats (`ndjson_chat_stream`, `ndjson_generate_stream`) throughout prompt prefill, `<|channel>thought` / `<think>` stripping, and buffered `tool_calls` generation.
* Added `Cache-Control: no-cache`, `Connection: keep-alive`, and `X-Accel-Buffering: no` response headers across all streaming endpoints to prevent 120-second idle read timeouts over Tailscale Funnel, reverse proxies, and coding-agent HTTP clients.

#### 4. Immediate Client Disconnect Cancellation (`src/server/streaming.rs`, `src/compute/inference.rs`, `src/server/routes.rs`)
* Monitored `tx.closed()` inside all streaming tasks so dropped client connections immediately close the token channel even while thought or tool-call output is being buffered.
* Added `token_tx.is_closed()` checks on acquiring the model mutex and before each 512-token `ctx.decode` prefill batch so cancelled requests abort within seconds and release `LoadedModel` for subsequent requests.

#### 5. OpenAI `/v1/chat/completions` Tool-Call Wire Spec Compliance (`src/server/openai_types.rs`, `src/server/streaming.rs`, `src/server/routes.rs`)
* Added required `"index"` field (`0, 1, ...`) to streamed `delta.tool_calls[]` items in `sse_openai_chat_stream` and separated the `delta.tool_calls` chunk (`finish_reason: null`) from the final `finish_reason: "tool_calls"` chunk so strict OpenAI SDKs and coding agents execute multi-turn tool loops reliably.
* Fixed non-streaming `v1_chat_completions_handler` returning `finish_reason: "stop"` instead of `"tool_calls"` when `tool_calls` are present, set `message.content` to `null` on pure tool-call turns, added multi-part array `content` / string-or-array `stop` deserialization, and preserved `tool_call_id` → `tool_name` mapping across turns.
* Replaced duplicated prefix buffering with unified `ChatStreamFilter` so `<think>`, `<|channel>thought`, `[THINK]`, ```` ```json ````, and mid-stream `<tool_call>` / `[TOOL_CALLS]` / `<TOOLCALL>` tags never leak into streamed `content` deltas.

#### 6. Native Multi-Turn Tool Calling for Qwen 3.5/3.8, Gemma 4, Nemotron 30B & Mistral Small 3.x (`src/server/chat.rs`, `src/compute/inference.rs`)
* **Qwen 3.5 / 3.8 & Qwen3-Coder**: Added native XML `<tool_call><function=...><parameter=...>...</parameter></function></tool_call>` prompt & multi-turn history formatting, grouped `<tool_response>` turns, and `<think>` prefill tracking.
* **Gemma 4 (26B / 31B)**: Added native `<|turn>system\n<|think|>...<|tool>declaration:...<tool|><turn|>` declarations, open-turn `<|tool_response>response:...<tool_response|>` multi-turn grouping, and RFC-8259 JSON escaping for `<|"|>...<|"|>` string arguments containing quotes or code.
* **NVIDIA Nemotron-3 30B & Nano v2**: Fixed `"nemo"` substring misrouting `"nemotron"` to Mistral `[INST]`; added dedicated ChatML XML `<function>` and `<TOOLCALL>[...]</TOOLCALL>` formatting and parsing.
* **Mistral Small 3.1/3.2 (24B/26B) & Ministral 3**: Added `[SYSTEM_PROMPT]`, `[TOOL_CALLS]name[CALL_ID]id9[ARGS]{...}` (with 9-char alphanumeric call ID normalization), `[TOOL_RESULTS]id9[TOOL_CONTENT]...[/TOOL_RESULTS]`, and `[THINK]...[/THINK]` stripping/parsing.
* **CoT-Safe Early Stop (`should_stop_early`)**: Prevented hypothetical `</function>` or `</tool_call>` mentions inside active `<think>`, `<|channel>thought`, or `[THINK]` reasoning blocks from prematurely terminating generation before the real tool call is emitted.

#### 7. Metal Unified-Memory Residency & OOM Prevention on 27B–32B Partial GPU Offload (`src/compute/inference.rs`, `src/compute/ffi.rs`, `src/scheduler/placement.rs`)
* **Prevented Whole-File `MTLResidencySet` Wiring (`select_partial_offload_strategy`)**: During partial GPU offload (e.g., 34/65 layers of Qwen 3.8 27B on a 24 GB Mac), `output_norm` / tied `token_embd` at offset `0` plus `blk.63` at the end of the GGUF previously caused `llama.cpp`'s `get_mapping_range` to wire the entire ~17.2 GiB GGUF into Metal GPU residency (`kIOGPUCommandBufferCallbackErrorOutOfMemory`). Overriding output head tensors onto the CPU buffer type (or disabling `mmap` when layers are interleaved) restricts Metal residency wiring strictly to the offloaded GPU slice (~8.3 GiB).
* **Eliminated 400+ CPU↔Metal Graph Splits (`op_offload = false`, `n_ubatch = 256`)**: Disabled `op_offload` and capped `n_ubatch` on partially offloaded models so CPU layers run cleanly on Apple Accelerate/AMX without staging gigabytes of CPU weights through Metal command buffers during prefill.
* **Complete Gated Delta Net / SSM Hybrid Headroom (`qwen35`, `qwen3next`, `nemotron_h`) & Metal Error Recovery**: Added missing hybrid architectures to `is_ssm_hybrid`, pre-allocated `CachedSession` up to `min(n_ctx, 32768)` on Turn 1 to avoid mid-session context teardowns, and immediately dropped/recreated poisoned `LlamaContext` instances (`ctx->has_error`) with an automatic `batch=128` retry on GPU OOM (`code -3`).

#### 8. Multi-Turn Sequence State Checkpointing & Hybrid SSM Prompt Prefix Reuse (`src/compute/inference.rs`, `src/compute/ffi.rs`, `src/server/chat.rs`, `src/server/routes.rs`)
* **Prompt State Checkpointing**: Added `save_state_to_memory` and `load_state_from_memory` in `LlamaContext` wrapping `llama_state_get_size`, `llama_state_get_data`, and `llama_state_set_data` to checkpoint evaluated sequence states in memory after prefill.
* **Hybrid SSM Zero-Prefill Recovery**: On hybrid recurrent models (Qwen 3.5/3.8 Gated Delta Net, Gemma 4) where `llama_memory_recurrent` rejects `seq_rm` for suffix deletion, automatically restores matching prefix state checkpoints from `CachedSession.checkpoints` in $<1\text{ms}$ instead of wiping memory and re-evaluating thousands of prompt tokens from token 0.
* **Chat Prompt Prefix Stability**: Maintained consistent `<think>` formatting in `format_qwen_chat_prompt` across turns so multi-turn assistant messages match prompt history exactly without token divergence.
* **Non-Streaming Prefill Duration Warning**: Logged early ETA warnings when non-streaming requests with large prompts ($>12,000$ characters) arrive to advise operators on appropriate client socket timeouts ($\ge 300\text{s}$).

#### 9. Sparse N-Gram Embedding Tiering & Idle Memory TTL (`src/model/tensor_role.rs`, `src/scheduler/placement.rs`, `src/compute/inference.rs`, `src/server/manager.rs`, `src/cli/serve.rs`, `src/main.rs`)
* **Sparse N-Gram & MTP Recognition**: Added `TensorRole::NgramEmbedding` and `TensorRole::MultiTokenPrediction` to classify massive sparse lookup tables (e.g. Qwen 3.8 Flash Next's 51B parameter N-gram table) and speculative draft heads.
* **Host RAM/NVMe Embedding Placement**: Automatically routed N-gram lookup tables to `StorageTier::Ram` / `StorageTier::Nvme` and excluded them from GPU working-set calculations, saving 25–35 GiB of GPU VRAM on massive 180B-class models.
* **Metal Residency Protection**: Overrode N-gram embedding tensors to the CPU buffer type in `select_partial_offload_strategy_with_plan` to prevent them from being wired into Metal GPU residency collections.
* **Idle Memory Reclamation (`--idle-timeout`)**: Added `--idle-timeout <secs>` CLI flag to `hypura serve` to automatically unload models and release all Metal unified memory allocations when inactive.

#### 10. Native Jinja Template Execution & Qwen 3.8 Flash Next Startup Automation (`src/compute/ffi.rs`, `src/main.rs`, `start_qwen_flash.sh`)
* **Built-in Chat Template Execution (`LlamaModel::apply_chat_template`)**: Bound `llama_chat_apply_template` to format conversation turns with 100% fidelity using `llama.cpp`'s native C++ template engine when custom or model-embedded templates are present. Added verification unit test `test_llama_chat_apply_template`.
* **Flexible CLI Model Selection**: Added `-m, --model <NAME>` flag support in addition to positional arguments for `hypura serve` to prevent unexpected argument errors with complex parameter orders.
* **Qwen 3.8 Flash Next Turnkey Launcher (`start_qwen_flash.sh`)**: Added production startup script configuring 32k context, 600s idle memory timeout, `q8_0` KV quantization, external model directory mapping, and Tailscale Funnel endpoint display.

#### 11. Multi-Shard GGUF Discovery, Qwen 3.8 Flash Next Architecture & Q2_0 Quantization Support (`src/model/gguf.rs`, `src/server/registry.rs`, `src/server/manager.rs`, `src/compute/ffi.rs`, `vendor/llama.cpp`)
* **Multi-Shard GGUF Parsing & Metadata Aggregation (`src/model/gguf.rs`)**: Extended `GgufFile::open` to detect multi-part sharded models (`*-00001-of-0000X.gguf`) and automatically parse companion shard headers (`00002..=X`), providing the ILP scheduler with full visibility into all 176.9B parameters and 1200+ tensors across shards.
* **Recursive Model Discovery & Folder Aliasing (`src/server/registry.rs`)**: Implemented recursive scanning (up to depth 4) to find models stored in nested subdirectories (e.g. `qwen3.8-flash-next/UD-IQ3_XXS/`), added `is_non_first_shard` filter to register only the primary shard, computed cumulative multi-shard disk footprint (e.g. 77.9 GB total instead of 10 MB for the first header shard), and automatically registered parent folder aliases.
* **Dynamic Model Manager Resolution (`src/server/manager.rs`)**: Updated initial model pre-warming in `ModelManager::new` to use `get_or_load` instead of direct file path loading, allowing short alias names (e.g. `qwen3.8-flash-next`) to resolve correctly against the registry.
* **Qwen 3.8 Flash Next (`qwen4exp`) & Q2_0 Engine Support (`vendor/llama.cpp`, `src/compute/ffi.rs`)**:
  * Upgraded `vendor/llama.cpp` to official `b11048` featuring full support for Alibaba's `qwen4exp` architecture (sparse Gated Delta Net, hyper-connections, QSA indexer, and PLE n-gram table embeddings).
  * Enabled native support for `GGML_TYPE_Q2_0` (type ID 42) dynamically quantized expert tensors (`blk.*.ffn_down_exps.weight`) across CPU and Apple Silicon Metal shaders.
  * Adapted `hypura` FFI bindings to use `load_mode` (memory-mapping) and 5-argument penalty sampler initialization. Verified end-to-end inference and token generation.

---

## [0.2.5] - 2026-10-06

### ✨ Features & Enhancements

#### 1. Dynamic Context Scaling for Agentic Coding (64k–128k tokens)
* **Context Parameter in CLI & API (`src/main.rs`, `src/cli/estimate.rs`):**
  * Added `-c, --context <N>` (with visible alias `--ctx-size`, default: 8192) to `hypura estimate <model>` to inspect layer offload trade-offs and KV memory consumption upfront.
  * Standardized visible alias `--ctx-size` across `hypura run` and `hypura serve` to match Ollama/OpenAI API flags.
  * Updated `hypura estimate` terminal output to display the auto-selected KV quantization format (`FP16`, `Q8_0`, `Q4_0`).

#### 2. Adaptive 4-Bit & 8-Bit KV Cache Quantization (`src/scheduler/placement.rs`)
* **Auto-Selected Quantization (`compute_kv_cache_plan`):**
  * Automatically switches to `Q4_0` for contexts $\ge 32\text{k}$ tokens or when FP16 KV cache exceeds 4 GB (saving ~72% memory).
  * Automatically switches to `Q8_0` for contexts $\ge 16\text{k}$ tokens or when memory headroom is constrained (saving ~47% memory).
* **Quantized Headroom Accounting (`compute_tier_capacities`):**
  * Scaled KV headroom reservation by the actual quantization factor ($0.28\times$ for Q4_0, $0.53\times$ for Q8_0) during placement calculation, preventing premature eviction of model layers to disk while keeping Metal working sets safe.

#### 3. KV Cache & Context Disk Serialization (`src/compute/ffi.rs`, `src/cache/kv_cache.rs`)
* Added `save_state_to_file` and `load_state_from_file` to `LlamaContext`, bridging to `llama_state_save_file` and `llama_state_load_file`.
* Added `save_to_disk` and `restore_from_disk` in `KvCacheManager` for checkpointing long agent prompts and restoring sessions across restarts.

#### 4. Startup Script Flexibility & CLI Parameter Forwarding (`start_hypura_funnel.sh`)
* Added dynamic option parsing supporting `-c / --context / --ctx-size`, `-p / --port`, and arbitrary trailing Hypura CLI flags.
* Default baseline context increased to **32k** (`32768`) for modern long-horizon agent coding workloads.
* Supports runtime environment variables `HYPURA_CONTEXT`, `HYPURA_PORT`, and `HYPURA_EXTRA_ARGS`.
* **Usage Examples:**
  ```bash
  # Launch with 64k context window (all models dynamic on-demand)
  ./start_hypura_funnel.sh -c 65536

  # Launch a specific model pre-warmed with 128k context on port 8080
  ./start_hypura_funnel.sh qwen2.5-coder-32b -c 131072 -p 8080

  # Pass custom scan directories or extra flags through to hypura serve
  ./start_hypura_funnel.sh -c 65536 --models-dir /Volumes/Models/gguf
  ```

---

## [0.2.4] - 2026-09-09

### ✨ Features & Enhancements

#### 1. Full OpenAI-Compatible API Support (`/v1/*` and direct route aliases)
* Added standard OpenAI endpoints to allow seamless drop-in integration with tools like **TealKit**, **Cursor**, **Cline**, **Continue.dev**, **LangChain**, and official OpenAI SDKs:
  * `GET /v1/models` and `GET /models` — lists all discovered local and Ollama models in OpenAI model object format.
  * `POST /v1/chat/completions` and `POST /chat/completions` — supports single responses, structured `tool_calls` output, thought/reasoning channel stripping, and Server-Sent Events (SSE) streaming (`stream: true`).
  * `POST /v1/completions` and `POST /completions` — text completion with SSE streaming.
* Defined standard request and response data structures in `src/server/openai_types.rs`.
* Implemented Server-Sent Events streaming handlers (`sse_openai_chat_stream`, `sse_openai_completion_stream`) in `src/server/streaming.rs`.

#### 2. Metal Memory & Context Overflow Protections
* **Strict Memory Capacity Check for Sparse MoE (`src/scheduler/placement.rs`):** Ensured `try_sparse_moe_mmap` verifies that the total mapped model size strictly fits within the unified memory ceiling, preventing Metal `kIOGPUCommandBufferCallbackErrorOutOfMemory` command buffer failures.
* **Safety Prompt Windowing (`src/compute/inference.rs`):** Added automatic prompt truncation when massive tool outputs exceed the context capacity, preventing `failed to find a memory slot for batch` / unrecoverable KV cache exhaustion.
* **Effective Context Clamping (`src/compute/inference.rs`):** Capped `effective_ctx` to the server's configured context boundary (`config.n_ctx`) so multi-turn tool outputs do not trigger unbounded memory allocation.

#### 3. Dynamic KV Cache & Adaptive GPU Layer Offload
* **Dynamic Context Scaling (`src/server/manager.rs`):** Replaced static `default_context` clamp with dynamic scaling bounded by the model's native context limit (`metadata.context_length`), allowing client requests (`num_ctx`) to safely expand up to 16k, 32k, or native model context.
* **Adaptive Layer Placement on Context Expansion:** When an incoming request demands more context than currently loaded (`needed_ctx > active.context_size`), `ModelManager` dynamically recomputes the placement plan (`compute_placement_with_context`), automatically offloading fewer layers to GPU if needed to fit the expanded KV cache within the Metal working set without OOM.
* **OpenAI API Context Option Support (`src/server/openai_types.rs`, `src/server/routes.rs`):** Added `num_ctx` and `options` parsing to `OpenAIChatCompletionRequest` and `OpenAICompletionRequest`, passing client-requested context lengths directly to the dynamic model manager.
* **Startup Script Default Updated (`start_hypura_funnel.sh`):** Increased default context from 8k to 16k (`CONTEXT="${HYPURA_CONTEXT:-16384}"`) so server startup budgets GPU memory for 16k context upfront.

#### 4. Modern 14B–30B Model Optimization & Evaluation
* Authored comprehensive analysis and evaluation guide for modern 2026 models in **[docs/MODERN_MODELS_AND_OPENAI_INTERFACE.md](docs/MODERN_MODELS_AND_OPENAI_INTERFACE.md)**.
* Detailed performance and tier placement guidelines for 24GB & 32GB Apple Silicon Mac mini Pro models (M4 Pro / M5 / M6).

#### 5. CLI & Startup Banner Updates
* Updated `hypura serve` console output and `start_hypura_funnel.sh` startup script to display both Ollama and OpenAI endpoint availability.
* Added `.gitignore` rules for benchmark JSON results, test logs, and temporary documentation screenshots.

---

## [0.2.3] - 2026-08-29

### 🎥 Real-World Agent Demos & Verification
* 📺 **CumulusAI + Hypura: Gemma 4 26B Checks Datalogger Flash Space:** [https://youtu.be/6BRQYrkONqg](https://youtu.be/6BRQYrkONqg)
  *(Diagnostic check of remote meteorological station datalogger storage via cloud API).*
* 📺 **CumulusAI + Hypura: Run an Oversized Qwen 3.8 27B on Mac mini M4 Pro – Stations, Reasoning & Charts:** [https://youtu.be/brzBlL2LutQ](https://youtu.be/brzBlL2LutQ)
  *(Multi-station weather telemetry query, temperature filtering, reasoning, and chart formatting on 24GB Unified RAM).*
* Detailed benchmark summary available in **[docs/REAL_WORLD_TESTS.md](docs/REAL_WORLD_TESTS.md)**.

### ✨ Features & Enhancements

#### 1. Full CORS Middleware Support (`src/server/routes.rs`)
* Integrated `tower-http` CORS layer allowing browser-based web applications (such as web clients for CumulusAI, OpenWebUI, or custom agent frontends) to connect over local network or remote HTTPS tunnels (e.g. Tailscale Funnel).
* Automatically handles browser preflight `OPTIONS` requests and configures `Access-Control-Allow-Origin: *`, `Access-Control-Allow-Methods`, and `Access-Control-Allow-Headers`.
* Fully supports cross-origin chunked NDJSON streaming (`/api/chat`, `/api/generate`).

#### 2. Stream Chunk Deduplication (`src/server/streaming.rs`)
* Fixed the final streaming chunk (`done: true`) to emit an empty delta string (`message.content = ""`) in compliance with the Ollama streaming protocol.
* **Fixes UI Duplication:** Prevents web and desktop chat interfaces from duplicating the generated message or tables at the end of streaming.

#### 3. Multi-Model Native Tool Calling & Chat Formatting (`src/server/chat.rs`)
* **Qwen (2.5 & 3.8 27B):** Added XML and ChatML parameter extraction with reasoning/think tag isolation to prevent parameter cross-contamination and over-execution loops.
* **Mistral & Ministral (Small 24B, Ministral 3 14B):** Added native `[INST]`, `[AVAILABLE_TOOLS]`, and `[TOOL_RESULTS]` format support.
* **Gemma (4-26B & 4-31B):** Added `<start_of_turn>` / `<end_of_turn>` and `<|tool_call|>` support with automatic thought channel filtering (`<|channel>thought...<channel|>`).
* **IBM Granite (4.1 30B):** Structured turn boundaries and stop sequence detection.
* **GLM-4:** Added native GLM-4 prompt template and tool observation formatting.

#### 4. GLM-4 MoE Lite Architecture & Multi-Head Latent Attention (MLA) Support
* Implemented `LLM_ARCH_GLM4MOELITE` support across the model loader, compute graph, and RoPE.
* Optimized KV cache sizing for compressed MLA dimensions (576 dims per token), maximizing GPU layer offloading (up to 45/48 layers on 24GB Unified RAM).

#### 5. Metal Memory Headroom & SSM Hybrid Stability (`src/compute/inference.rs`, `src/scheduler/placement.rs`)
* **SSM / Gated Delta Net Headroom:** Added automatic architecture detection and scaled the Metal safety headroom (up to 5.8 GB) for hybrid SSM models (Gemma 4, Gated Delta Net, Mamba) on unified memory machines.
* **Eliminates Metal OOM:** Resolves `kIOGPUCommandBufferCallbackErrorOutOfMemory` command buffer failures on 24GB Apple Silicon Macs when evaluating models with 180+ compute graph splits.
* **Dynamic Context Headroom:** Automatically scales `effective_ctx` for large multi-turn tool payloads (tested with 25KB+ tool responses) to prevent KV cache saturation.

#### 6. Multi-Turn Resident Model Caching (`src/server/manager.rs`)
* Retains active models in memory between multi-turn tool execution steps without redundant reloads.
* Enforces server context limits to safeguard against client requests requesting oversized context windows.

---

## [0.2.2] - 2026-08-20

### ✨ Features & Bug Fixes

#### 1. Sampler State Synchronization (`llama_sampler_accept`)
* Integrated `llama_sampler_accept` into `LlamaSampler::sample()` to ensure newly sampled tokens are registered in the sampler chain.
* **Fixes Repetition Loops:** Resolves infinite word repeating loops (`type, type, type...`) during tool call generation on models like Qwen 2.5 / 3.8.

#### 2. Max 90% Unified Memory Limit Guard
* Added a hard 90% physical system memory limit (`(hw.memory.total_bytes * 0.90)`) for Metal GPU offloading (`compute_gpu_budget`) and RAM keep-resident mode (`load_model`).
* Prevents total memory exhaustion and system instability on Apple Silicon Macs (e.g. 24GB M-series).

#### 3. Expanded Native Tool Call Format Support (Mistral 24B & Qwen)
* Added support for `[TOOL_CALLS] [...]` array structures (standard Mistral v3 / Mistral 24B tool calling format) in `parse_tool_calls`.
* Reverted experimental `muse-glimmer` additions to maintain clean macOS compatibility.

---

## [0.2.1] - 2026-08-16

### 🚀 Major Highlights & Real-World Agent Demo
* **Demonstration & Verification:** Tested and validated with the **[Tealkit Agentic App](https://github.com/lschaffer/tealkit)** (Windows native application running on Windows 11) connected over local LAN to the **Hypura engine running on a Mac mini**.
* **Hardware & Engine:** Ran 100% locally on **Apple Silicon Mac mini M4 Pro (24 GB Unified RAM)** with **`devstral-small-2:24b`** (Mistral 3 architecture) with a **12k context window** under full Metal GPU acceleration.
* 🎥 **Video Demo:** Watch the cross-platform agentic workflow in action on YouTube: **[https://youtu.be/i28xrFum3KM](https://youtu.be/i28xrFum3KM)**

---

### ✨ Features & Enhancements

#### 1. Dynamic On-Demand Multi-Model Serving (`hypura serve`)
* `hypura serve` can now start as a dynamic background daemon without specifying a model upfront.
* Models are loaded on-demand when client requests arrive at `/api/generate` or `/api/chat`.
* Automatically hot-swaps models in GPU/Unified memory when the client selects a different model.
* Caches active models for instant response times on subsequent requests.

#### 2. Zero-Copy Ollama Model Sharing (`src/server/registry.rs`)
* Hypura automatically discovers all models installed in Ollama (`~/.ollama/models` or `$OLLAMA_MODELS`) by parsing manifests and mapping directly to `blobs/sha256-*` GGUF files.
* **Zero disk duplication:** Access all your downloaded Ollama models seamlessly without copying or manual symlinking.

#### 3. Native Ollama & OpenAI Tool Calling Support (`src/server/chat.rs`)
* Added full native tool calling parser and JSON schema prompt formatting.
* Supports Gemma 4 channel syntax (`<|tool_call>call:func{...}<tool_call|>`), standard ChatML JSON/XML tool calls, and OpenAI function calling structures.
* Automatically filters internal thought tokens (`<|channel>thought...<channel|>`) to ensure clean responses for client agents (Cline, Roo Code, Tealkit, Open WebUI).

#### 4. Dynamic Context Sizing & Auto-Expanding KV Cache
* Added `num_ctx` support in `GenerateOptions` and client request payloads.
* Context size is dynamically tokenized and allocated per-request (`effective_ctx = (prompt_len + max_tokens).max(config.n_ctx)`).
* Prevents `KV cache full / failed to find a memory slot` errors when prompts contain large tool schemas or long multi-turn conversations.

#### 5. New CLI Commands & Monitoring APIs
* **`hypura list` (`src/cli/list.rs`):** Displays all available local and Ollama models with parameter counts, quantization levels, architectures, and sizes.
* **`hypura ps` (`src/cli/ps.rs`):** CLI tool to inspect active models loaded in memory, context sizes, and GPU offload status.
* **`GET /api/ps` (`src/server/routes.rs`):** Standard Ollama-compatible process status endpoint.

#### 6. Multimodal GGUF LLM Loading Support
* Patched `llama.cpp` loader (`llama_model_loader::done_getting_tensors`) to tolerate unmapped multimodal vision/audio encoder tensors.
* Enables single-file loading of unified multimodal GGUF models (e.g. Mistral-Small 3.2 24B / Pixtral, Gemma 4) directly for text generation and tool calling.

#### 7. Tailscale Funnel & Public HTTPS Script (`start_hypura_funnel.sh`)
* Added automated startup script with background Tailscale Funnel configuration (`tailscale funnel --bg --yes 6000`).
* Displays public HTTPS endpoints (`https://<mac>.<tailnet>.ts.net`) for remote agent access over SSL.

---

### 📚 Documentation
* Added **[docs/MEMORY_SIZING.md](docs/MEMORY_SIZING.md)**: Detailed memory breakdown tables, KV cache calculation formulas, and context window sizing for Apple Silicon Unified RAM architectures.

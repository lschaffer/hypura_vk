# Upstream sync: lschaffer/hypura 0.2.8 → 0.3.8

This fork was cut from upstream **0.2.8** (`090cfc8`, 2026-11-24). Upstream is
now at **0.3.8**: roughly 5,000 lines across 23 files. Most of it is portable
Rust/server code; two items need Windows-specific work.

llama.cpp upgrades (upstream pin `80d05b1e6`, ours `38b9cad71`) are tracked
separately under PLAN R1 and are not a prerequisite for anything below.

## Tasks (suggested order)

### 1. Router-read bug fix — done
- [x] `intercept_router_output` copies router IDs via `ggml_backend_tensor_get`
      when the tensor has a backend buffer (Vulkan device memory is not
      host-readable). Upstream 0.2.10.
- [x] Expert cap 64 → 4096 (Qwen 4 has 256), I32 type check and
      `ggml_nbytes` bounds check. Upstream 0.3.1.

### 2. KV / build settings — done
- [x] `swa_full = false` (0.3.4). Gemma 4 12B @ 2K ctx: SWA cache is 1280 cells
      instead of 2048; Gemma 4 26B @ 48K: ~5.1 GiB → ~200 MiB.
      `HYPURA_SWA_FULL=1` restores the old behaviour.
- [x] `GGML_CPU_REPACK=ON`. Note: when a Vulkan device is present llama.cpp
      prefers the GPU host buffer type over CPU extra buffer types, so repack
      only kicks in on CPU-only machines (or with `no_host`). Harmless otherwise.

### 3. Generation robustness
- [ ] Repetition (DRY) sampler + runaway-loop detector (0.3.5, 0.3.7)
- [ ] Context-overflow handling: reserve room for the answer, keep system
      prompt + tools, stop cleanly at `n_ctx` (0.3.1)
- [ ] Default `max_tokens` 512 → 8192; accept `max_completion_tokens` (0.3.8)
- [ ] Tool-call parser: no crash on truncated `<tool_call>`, don't silently
      drop unparseable calls (0.3.1, 0.3.4)
- [ ] Qwen 4 and Muse Glimmer chat/tool templates in `chat.rs` (0.2.10, 0.3.7)
- [ ] Classify `per_layer_token_embd` / `engram` tensors; warn when a models
      dir can't be read

### 4. Thinking budget + prefill progress
- [ ] Thinking budget per effort level; full "thinking off" detection on `/v1`
      and `/api/chat` (0.3.8) — makes profile `reasoning_effort` work
- [ ] Live prefill progress in `/api/hypura/status` + streamed to clients
      (0.3.2) — fills `prefill_progress: null`
- [ ] Matching tray settings (Thinking Budget, Prefill Batch selectors)

### 5. Disk prompt-prefix cache
- [ ] Port `src/cache/disk_kv.rs` (549 lines, built on
      `llama_state_seq_save_file`) (0.3.0, 0.3.2, 0.3.7)

### 6. Prompt-lookup speculative decoding
- [ ] Port from `inference.rs` (0.2.9, 0.3.0, 0.3.3). llama.cpp APIs only;
      ~2x on code with no quality loss.

### 7. Expert-streaming upgrades (Windows allocator)
- [ ] Fewer GPU sync points (labelled Metal-only upstream; should apply to
      Vulkan)
- [ ] Async prefetch
- [ ] Virtual pool for all layers. Needs a reserve-then-commit-on-touch
      allocator: our `anon_alloc` reserves and commits at once, and Windows
      charges committed memory against RAM + pagefile immediately. Map
      `MADV_FREE` to `advise_reclaimable`.

## Needs adapting before enabling
- Larger prefill batches (2048/1024, `HYPURA_PREFILL_UBATCH`): compute buffers
  grow with batch size; 4 GB GPUs need a lower default.
- Flash attention forced on with quantized KV (+ fallback): verify on Vulkan.
- Hybrid GPU budget constants (0.3.0, 0.3.2): port the structure
  (`HYPURA_GPU_POOL_HEADROOM_MB`), not Apple's numbers.

## Skipped / separate decisions
- Mac-only: Accelerate BLAS, Metal budgets, macOS privacy prompts,
  Homebrew/DMG/Xcode packaging.
- Vision (`libmtmd`): portable but needs mtmd + wuffs static libs. Optional.
- Mac app features for the tray (Keep on Top, Allow LAN, log Clear with
  colour codes stripped): mostly already in UI_PLAN.

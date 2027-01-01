use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use serde::{Deserialize, Serialize};
use tokio::sync::mpsc;

use crate::compute::ffi::*;
use crate::compute::nvme_backend::{
    build_override_patterns, eval_callback, HypuraBuftController, LayerStatus, PrefetchState,
};
use crate::model::gguf::GgufFile;
use crate::model::metadata::ModelMetadata;
use crate::model::tensor_role::TensorRole;
use crate::profiler::types::HardwareProfile;
use crate::scheduler::types::*;
use crate::telemetry::metrics::{TelemetryEmitter, TelemetryEvent};

/// A token emitted during generation.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GeneratedToken {
    pub text: String,
    pub token_id: i32,
    pub tok_per_sec: f64,
    pub is_eog: bool,
}

/// Configuration for an inference session.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct InferenceConfig {
    pub n_ctx: u32,
    /// Prompt tokens per decode call during prefill (see [`auto_prefill_batch`]).
    pub n_batch: u32,
    /// Micro-batch size; `None` = derived from `n_batch` and GPU residency.
    #[serde(default)]
    pub n_ubatch: Option<u32>,
    pub n_threads: i32,
    pub sampling: SamplingParams,
    /// Let llama.cpp run large-batch matmuls of CPU-resident layers on the GPU,
    /// streaming weights over PCIe (experimental; see `should_op_offload_partial`).
    pub op_offload_partial: bool,
    /// Tensors forced onto the CPU buffer type at load (see [`moe_cpu_experts_layout`]).
    #[serde(default)]
    pub cpu_tensor_override: Option<String>,
}

impl Default for InferenceConfig {
    fn default() -> Self {
        Self {
            n_ctx: 4096,
            n_batch: env_u32("HYPURA_BATCH").unwrap_or(512),
            n_ubatch: None,
            n_threads: num_performance_cores(),
            sampling: SamplingParams::default(),
            op_offload_partial: false,
            cpu_tensor_override: None,
        }
    }
}

/// Discrete-GPU layout for MoE models that don't fit in VRAM (llama.cpp's
/// `--n-cpu-moe`): every layer goes to the GPU, but the routed-expert tensors
/// of the first `cpu_layers` layers stay in RAM, as few as the budget allows.
/// Attention, shared experts and the KV cache then run on the GPU for all
/// layers; the CPU only computes the few active experts of those layers.
/// Default thread cap under [`moe_cpu_experts_layout`] (`HYPURA_THREADS` overrides).
pub const MOE_CPU_EXPERTS_MAX_THREADS: i32 = 8;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MoeCpuExperts {
    pub n_gpu_layers: i32,
    pub cpu_layers: u32,
    pub override_regex: String,
}

pub fn moe_cpu_experts_layout(
    gguf: &GgufFile,
    metadata: &ModelMetadata,
    hw: &HardwareProfile,
    gpu_budget_bytes: u64,
) -> Option<MoeCpuExperts> {
    let discrete = hw.gpu.as_ref().is_some_and(|g| !g.is_integrated) && !hw.memory.is_unified;
    if !metadata.is_moe
        || !discrete
        || gguf.is_split()
        || gguf.total_tensor_bytes() <= gpu_budget_bytes
        || std::env::var("HYPURA_MOE_CPU_EXPERTS").as_deref() == Ok("0")
    {
        return None;
    }
    let max_layer = gguf.tensors.iter().filter_map(|t| t.layer_index).max()?;
    let num_layers = max_layer + 1;

    // GPU bytes: every non-expert layer tensor + the output head, plus expert
    // tensors per layer. Token embeddings and sparse N-gram / PLE tables are
    // looked up on the CPU by llama.cpp anyway.
    let mut fixed: u64 = 0;
    let mut experts = vec![0u64; num_layers as usize];
    let mut cpu_always: Vec<&str> = Vec::new();
    for t in &gguf.tensors {
        let role = TensorRole::from_name(&t.name);
        match (t.layer_index, role) {
            (_, TensorRole::NgramEmbedding) => cpu_always.push(&t.name),
            (Some(l), TensorRole::MoeFusedExperts) => experts[l as usize] += t.size_bytes,
            (Some(_), _) => fixed += t.size_bytes,
            (None, _) if t.name.starts_with("output") => fixed += t.size_bytes,
            (None, _) => {}
        }
    }
    let mut gpu_bytes = fixed + experts.iter().sum::<u64>();
    let mut cpu_layers = 0u32;
    while gpu_bytes > gpu_budget_bytes {
        if cpu_layers == num_layers {
            return None; // Not even attention + shared weights fit.
        }
        gpu_bytes -= experts[cpu_layers as usize];
        cpu_layers += 1;
    }
    if cpu_layers == 0 {
        // Only CPU-side tables (e.g. Qwen 4's 13 GB per-layer embeddings) made the
        // file larger than VRAM: the regular path keeps the model fully on the GPU
        // with full batches and threads.
        return None;
    }

    let names: Vec<String> = gguf
        .tensors
        .iter()
        .filter(|t| {
            cpu_always.contains(&t.name.as_str())
                || (t.layer_index.is_some_and(|l| l < cpu_layers)
                    && TensorRole::from_name(&t.name) == TensorRole::MoeFusedExperts)
        })
        .map(|t| escape_regex_literal(&t.name))
        .collect();
    Some(MoeCpuExperts {
        n_gpu_layers: num_layers as i32 + 1,
        cpu_layers,
        override_regex: format!("^({})$", names.join("|")),
    })
}

/// Prefill batch size for a model that is entirely on the GPU. Larger batches
/// speed up prompt processing on big GPUs (Qwen 4 35B-A3B on an RTX 5090: 512 →
/// 2048 = +36-43% prefill, 4096 only +1-2% more), but the attention mask and
/// flash-attention scratch grow with `ubatch × n_ctx`, so the batch shrinks for
/// very long contexts (kept under ~5% of VRAM, with 2× margin). Partially
/// offloaded models keep 512 (their ubatch is capped separately).
pub fn auto_prefill_batch(hw: &HardwareProfile, n_ctx: u32, fully_on_gpu: bool) -> u32 {
    let vram = hw.gpu.as_ref().map_or(0, |g| g.vram_bytes);
    if !fully_on_gpu || vram == 0 {
        return 512;
    }
    const GIB: u64 = 1 << 30;
    let mut batch: u32 = if vram >= 20 * GIB {
        2048
    } else if vram >= 12 * GIB {
        1024
    } else {
        512
    };
    let scratch = |b: u32| b as u64 * n_ctx as u64 * 2 * 2; // f16 mask, 2x margin
    while batch > 512 && scratch(batch) > vram / 20 {
        batch /= 2;
    }
    batch
}

/// Positive integer from an environment variable (tuning overrides).
fn env_u32(name: &str) -> Option<u32> {
    std::env::var(name)
        .ok()
        .and_then(|v| v.trim().parse::<u32>().ok())
        .filter(|&v| v > 0)
}

/// `n_ubatch` used for partially offloaded models (with or without `op_offload`).
pub const PARTIAL_OFFLOAD_UBATCH: u32 = 256;

/// VRAM the GPU compute buffer needs under `op_offload` with CPU-resident
/// weights. llama.cpp reserves for the worst case (`n_outputs = n_ubatch`), so
/// the output matmul is offloaded too: its weight (often an ~0.8 GiB tied
/// `token_embd`) is copied to VRAM next to `n_ubatch` rows of f32 logits.
/// Each offloaded layer matmul also stages its weight; the largest layer bounds it.
pub fn op_offload_compute_reserve(gguf: &GgufFile, metadata: &ModelMetadata, n_ubatch: u32) -> u64 {
    let output_weight = gguf
        .tensors
        .iter()
        .find(|t| t.name == "output.weight")
        .or_else(|| gguf.tensors.iter().find(|t| t.name == "token_embd.weight"))
        .map_or(0, |t| t.size_bytes);
    let mut layer_bytes: std::collections::HashMap<u32, u64> = std::collections::HashMap::new();
    for t in &gguf.tensors {
        if let Some(l) = t.layer_index {
            *layer_bytes.entry(l).or_default() += t.size_bytes;
        }
    }
    let largest_layer = layer_bytes.values().copied().max().unwrap_or(0);
    let logits = n_ubatch as u64 * metadata.vocab_size as u64 * 4;
    output_weight + logits + largest_layer + 64 * 1024 * 1024
}

/// VRAM for GPU prefill in the MoE RAM-expert layout: each offloaded expert
/// matmul stages one expert tensor in VRAM, plus activations that
/// grow with the micro-batch. Prompt prefill only requests the last token's
/// logits, so no `n_ubatch × vocab` buffer (2 GiB for Mistral 5 Nano's 262K
/// vocab). Part of the need is already covered by the runtime reserve: Mistral
/// 5 Nano at ubatch 2048 peaked at 30.2 of 32.6 GB without any extra reserve.
pub fn moe_prefill_offload_reserve(gguf: &GgufFile, n_ubatch: u32) -> u64 {
    let largest_expert = gguf
        .tensors
        .iter()
        .filter(|t| TensorRole::from_name(&t.name) == TensorRole::MoeFusedExperts)
        .map(|t| t.size_bytes)
        .max()
        .unwrap_or(0);
    largest_expert + n_ubatch as u64 * 128 * 1024
}

/// Whether this hardware/model can use `op_offload` with a partially offloaded
/// model (CPU-layer matmuls run on the GPU, weights streamed over PCIe). Only
/// discrete GPUs: unified memory gains nothing (same pool), and hybrid
/// recurrent models explode into ~100 graph splits. Opt-in; see `ModelManager`.
pub fn should_op_offload_partial(hw: &HardwareProfile, metadata: &ModelMetadata) -> bool {
    hw.gpu.as_ref().is_some_and(|g| !g.is_integrated)
        && !hw.memory.is_unified
        && !metadata.is_moe
        && !metadata.is_linear_attn_hybrid()
}

/// Prompt prefill progress streamed to the client during long prompt evaluations
/// so it can show progress instead of silence (same shape as upstream Hypura's
/// `hypura_status`). `phase`: `"cache_hit"`, `"prefill"`, or `"prefill_done"`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PrefillProgress {
    pub phase: String,
    pub processed_tokens: usize,
    pub total_tokens: usize,
    pub reused_tokens: usize,
    pub percent: f64,
    pub tok_per_sec: f64,
    pub elapsed_secs: f64,
    pub eta_secs: f64,
}

impl PrefillProgress {
    fn new(phase: &str, processed: usize, total: usize, reused: usize, started: Instant) -> Self {
        let elapsed = started.elapsed().as_secs_f64();
        let tok_per_sec = if elapsed > 0.0 {
            processed as f64 / elapsed
        } else {
            0.0
        };
        let eta = if tok_per_sec > 0.0 {
            total.saturating_sub(processed) as f64 / tok_per_sec
        } else {
            0.0
        };
        Self {
            phase: phase.into(),
            processed_tokens: processed,
            total_tokens: total,
            reused_tokens: reused,
            percent: if total > 0 {
                processed as f64 / total as f64 * 100.0
            } else {
                100.0
            },
            tok_per_sec,
            elapsed_secs: elapsed,
            eta_secs: eta,
        }
    }
}

/// Result returned after generation completes.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GenerationResult {
    pub text: String,
    pub tokens_generated: u32,
    pub prompt_tokens: u32,
    pub tok_per_sec_avg: f64,
    pub prompt_eval_ms: f64,
    pub perf: PerfData,
}

/// In-memory serialized state checkpoint of a completed prompt prefill or turn boundary.
#[derive(Clone)]
struct StateCheckpoint {
    tokens: Vec<i32>,
    state_bytes: Arc<Vec<u8>>,
}

/// A prompt longer than the loaded context. Returned to clients as an error
/// instead of cutting the start of the prompt, which drops the system prompt and
/// tool definitions (an agent sent 169K tokens to a 128K context).
#[derive(Debug, Clone)]
pub struct ContextLengthExceeded {
    pub prompt_tokens: usize,
    pub max_prompt_tokens: usize,
    pub n_ctx: u32,
}

impl std::fmt::Display for ContextLengthExceeded {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "This model's context is {} tokens, but the prompt has {} tokens (at most {} fit, leaving room for the answer). Shorten the conversation or restart the server with a larger --context.",
            self.n_ctx, self.prompt_tokens, self.max_prompt_tokens
        )
    }
}

impl std::error::Error for ContextLengthExceeded {}

/// Tokens kept free for the answer when checking prompt length.
const MIN_ANSWER_TOKENS: u32 = 64;

/// Checks that `prompt` fits the loaded context (see [`ContextLengthExceeded`]).
pub fn check_prompt_fits(loaded: &LoadedModel, prompt: &str) -> Result<(), ContextLengthExceeded> {
    let prompt_tokens = loaded.model.tokenize(prompt, true, true).len();
    let max_prompt_tokens = loaded.config.n_ctx.saturating_sub(MIN_ANSWER_TOKENS) as usize;
    if prompt_tokens > max_prompt_tokens {
        return Err(ContextLengthExceeded {
            prompt_tokens,
            max_prompt_tokens,
            n_ctx: loaded.config.n_ctx,
        });
    }
    Ok(())
}

/// Prompt tokens left after the prefill checkpoint (covers the generation prompt).
const CHECKPOINT_TAIL_TOKENS: usize = 32;

/// Snapshot the session state for `tokens` so later turns that share this prefix
/// restore it instead of re-prefilling from token 0. Keeps the 4 newest.
fn save_checkpoint(session: &mut CachedSession, tokens: &[i32]) {
    match session.ctx.save_state_to_memory() {
        Ok(bytes) => {
            if session.checkpoints.len() >= 4 {
                session.checkpoints.remove(0);
            }
            session.checkpoints.push(StateCheckpoint {
                tokens: tokens.to_vec(),
                state_bytes: Arc::new(bytes),
            });
            tracing::debug!(
                "Saved state checkpoint for {} tokens ({} checkpoints in cache)",
                tokens.len(),
                session.checkpoints.len()
            );
        }
        Err(e) => tracing::debug!("Could not save state checkpoint: {e}"),
    }
}

/// Persistent inference context & token history cached across HTTP requests for prefix KV reuse.
struct CachedSession {
    ctx: LlamaContext,
    n_ctx: u32,
    tokens: Vec<i32>,
    checkpoints: Vec<StateCheckpoint>,
}

/// A loaded model that can serve multiple generation requests.
///
/// Holds the llama.cpp backend, model, persistent KV session, and NVMe scheduling state.
/// Note: `cached_session` is declared first so `LlamaContext` drops before `LlamaModel`.
pub struct LoadedModel {
    cached_session: Option<CachedSession>,
    pub _backend: LlamaBackend,
    pub model: LlamaModel,
    pub config: InferenceConfig,
    pub n_gpu_layers: i32,
    pub all_layers_on_gpu: bool,
    pub model_name: String,
    pub kv_quantization: Option<crate::scheduler::types::KvQuantization>,
    // NVMe scheduling state (None when all tensors fit in GPU+RAM)
    _controller: Option<Box<HypuraBuftController>>,
    prefetch_state: Option<Arc<PrefetchState>>,
    _keep_resident: bool,
}

impl LoadedModel {
    /// Expert (neuron) cache hit rate when NVMe expert streaming is active.
    pub fn expert_cache_hit_rate(&self) -> Option<f64> {
        self.prefetch_state
            .as_ref()
            .map(|p| p.expert_cache_hit_rate())
    }
}

/// Strategy for loading a non-NVMe model onto GPU + CPU without over-wiring unified memory.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PartialOffloadStrategy {
    /// Standard zero-copy mmap without overrides.
    StandardMmap { all_layers_on_gpu: bool },
    /// Keep zero-copy mmap enabled, overriding only the non-contiguous output-head tensor(s)
    /// (e.g. tied `token_embd.weight` at file offset 0) onto the CPU buffer type while keeping
    /// any output-head tensors contiguous with the GPU layers (e.g. `output_norm.weight` or
    /// `output.weight` at the end of the file) on GPU.
    MmapWithCpuOutputOverride { override_regex: String },
    /// Disable mmap (`use_mmap = false`) when GPU-assigned tensors are interleaved with
    /// >512 MiB of CPU tensors inside the GGUF file, forcing the GPU backend to allocate exact GPU bytes.
    NoMmapExactAlloc,
}

fn escape_regex_literal(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 4);
    for c in s.chars() {
        if matches!(
            c,
            '.' | '+' | '*' | '?' | '^' | '$' | '(' | ')' | '[' | ']' | '{' | '}' | '|' | '\\'
        ) {
            out.push('\\');
        }
        out.push(c);
    }
    out
}

/// Inspect GGUF tensor file offsets to prevent `llama.cpp`'s `get_mapping_range` from
/// wiring the entire GGUF file into GPU residency during partial GPU offload.
pub fn select_partial_offload_strategy(
    gguf: &GgufFile,
    n_gpu_layers: i32,
) -> PartialOffloadStrategy {
    select_partial_offload_strategy_with_plan(gguf, n_gpu_layers, None)
}

pub fn select_partial_offload_strategy_with_plan(
    gguf: &GgufFile,
    n_gpu_layers: i32,
    plan: Option<&PlacementPlan>,
) -> PartialOffloadStrategy {
    let max_layer = match gguf.tensors.iter().filter_map(|t| t.layer_index).max() {
        Some(m) => m,
        None => {
            return PartialOffloadStrategy::StandardMmap {
                all_layers_on_gpu: n_gpu_layers > 0,
            }
        }
    };

    let num_layers = (max_layer + 1) as i32;
    let total_offloadable = num_layers + 1; // repeating layers + output layer

    if n_gpu_layers <= 0 || gguf.is_split() {
        return PartialOffloadStrategy::StandardMmap {
            all_layers_on_gpu: false,
        };
    }

    let has_ram_spill =
        plan.is_some_and(|p| p.tier_assignments.values().any(|t| *t != StorageTier::Gpu));

    if n_gpu_layers >= total_offloadable && !has_ram_spill {
        return PartialOffloadStrategy::StandardMmap {
            all_layers_on_gpu: true,
        };
    }

    // Partial GPU offload: llama.cpp assigns layers [i_gpu_start .. num_layers-1] + output to GPU.
    let i_gpu_start = (num_layers + 1 - n_gpu_layers).max(0) as u32;
    let mut rep_bytes: u64 = 0;
    let mut rep_min = u64::MAX;
    let mut rep_max = 0u64;

    for t in &gguf.tensors {
        if let Some(l) = t.layer_index {
            if l >= i_gpu_start {
                rep_bytes += t.size_bytes;
                rep_min = rep_min.min(t.offset);
                rep_max = rep_max.max(t.offset.saturating_add(t.size_bytes));
            }
        }
    }

    if rep_bytes == 0 || rep_min >= rep_max {
        return PartialOffloadStrategy::StandardMmap {
            all_layers_on_gpu: false,
        };
    }

    const MAX_MMAP_SLACK_BYTES: u64 = 512 * 1024 * 1024; // 512 MiB
    let span_without_output = rep_max.saturating_sub(rep_min);
    if span_without_output > rep_bytes.saturating_add(MAX_MMAP_SLACK_BYTES) {
        tracing::info!(
            "Partial GPU offload ({}/{} layers): GGUF GPU tensors span {:.2} GiB for {:.2} GiB weights; disabling mmap for exact GPU allocation",
            n_gpu_layers,
            total_offloadable,
            span_without_output as f64 / (1u64 << 30) as f64,
            rep_bytes as f64 / (1u64 << 30) as f64,
        );
        return PartialOffloadStrategy::NoMmapExactAlloc;
    }

    let has_explicit_output = gguf.tensors.iter().any(|t| t.name == "output.weight");
    let mut output_candidates: Vec<&crate::model::gguf::TensorInfo> = gguf
        .tensors
        .iter()
        .filter(|t| {
            t.layer_index.is_none()
                && (t.name.starts_with("output.")
                    || t.name.starts_with("output_norm.")
                    || (!has_explicit_output && t.name == "token_embd.weight"))
        })
        .collect();

    // Sort output candidates by distance to [rep_min .. rep_max] so contiguous tensors at the
    // end of the GGUF file are absorbed into the GPU mmap range first.
    output_candidates.sort_by_key(|t| {
        let t_end = t.offset.saturating_add(t.size_bytes);
        if t.offset >= rep_max {
            t.offset - rep_max
        } else {
            rep_min.saturating_sub(t_end)
        }
    });

    let mut cur_bytes = rep_bytes;
    let mut cur_min = rep_min;
    let mut cur_max = rep_max;
    let mut all_min = rep_min;
    let mut all_max = rep_max;
    let mut non_contiguous_names: Vec<String> = Vec::new();

    for t in output_candidates {
        let t_end = t.offset.saturating_add(t.size_bytes);
        all_min = all_min.min(t.offset);
        all_max = all_max.max(t_end);

        let cand_min = cur_min.min(t.offset);
        let cand_max = cur_max.max(t_end);
        let cand_bytes = cur_bytes.saturating_add(t.size_bytes);
        let cand_span = cand_max.saturating_sub(cand_min);

        // When all repeating layers fit on GPU (`i_gpu_start == 0`) but the model has a RAM spill,
        // keep large (`>= 128 MiB`) output / tied-embedding tensors on CPU so the GPU only wires
        // the repeating layers (`~14.06 GiB` on Qwen 3.8 27B instead of `15.65 GiB`).
        let force_cpu_for_budget = has_ram_spill && t.size_bytes >= 128 * 1024 * 1024;

        if !force_cpu_for_budget && cand_span <= cand_bytes.saturating_add(MAX_MMAP_SLACK_BYTES) {
            cur_min = cand_min;
            cur_max = cand_max;
            cur_bytes = cand_bytes;
        } else {
            non_contiguous_names.push(t.name.clone());
        }
    }

    // Ensure any sparse N-gram / PLE embedding tables (e.g. Qwen 3.8 Flash Next 51B table)
    // are explicitly overridden onto the CPU buffer type so they are never wired into GPU residency.
    for t in &gguf.tensors {
        let name_lower = t.name.to_ascii_lowercase();
        if (name_lower.contains("ngram")
            || name_lower.contains("ple_")
            || name_lower.contains("n_gram"))
            && !non_contiguous_names.contains(&t.name)
        {
            non_contiguous_names.push(t.name.clone());
        }
    }

    if non_contiguous_names.is_empty() {
        PartialOffloadStrategy::StandardMmap {
            all_layers_on_gpu: n_gpu_layers >= total_offloadable,
        }
    } else {
        let escaped: Vec<String> = non_contiguous_names
            .iter()
            .map(|n| escape_regex_literal(n))
            .collect();
        let override_regex = format!("^({})$", escaped.join("|"));
        let kept_span = cur_max.saturating_sub(cur_min);
        let full_span = all_max.saturating_sub(all_min);
        tracing::info!(
            "Partial GPU offload ({}/{} layers): overriding {:?} to CPU so the GPU wires {:.2} GiB instead of {:.2} GiB via mmap",
            n_gpu_layers,
            total_offloadable,
            non_contiguous_names,
            kept_span as f64 / (1u64 << 30) as f64,
            full_span as f64 / (1u64 << 30) as f64,
        );
        PartialOffloadStrategy::MmapWithCpuOutputOverride { override_regex }
    }
}

fn load_non_nvme_llama_model(
    model_path: &Path,
    n_gpu_layers: i32,
    gguf: &GgufFile,
    plan: &PlacementPlan,
    cpu_tensor_override: Option<&str>,
) -> anyhow::Result<(LlamaModel, bool)> {
    let strategy = match cpu_tensor_override {
        Some(regex) => PartialOffloadStrategy::MmapWithCpuOutputOverride {
            override_regex: regex.to_string(),
        },
        None => select_partial_offload_strategy_with_plan(gguf, n_gpu_layers, Some(plan)),
    };
    match strategy {
        PartialOffloadStrategy::StandardMmap { all_layers_on_gpu } => {
            let model = LlamaModel::load(model_path, n_gpu_layers, true)?;
            Ok((model, all_layers_on_gpu))
        }
        PartialOffloadStrategy::MmapWithCpuOutputOverride { override_regex } => {
            let cpu_buft = unsafe { hypura_sys::ggml_backend_cpu_buffer_type() };
            let pattern = std::ffi::CString::new(override_regex)?;
            let overrides = [
                hypura_sys::llama_model_tensor_buft_override {
                    pattern: pattern.as_ptr(),
                    buft: cpu_buft,
                },
                hypura_sys::llama_model_tensor_buft_override {
                    pattern: std::ptr::null(),
                    buft: std::ptr::null_mut(),
                },
            ];
            let model = LlamaModel::load_with_overrides(
                model_path,
                n_gpu_layers,
                true,
                overrides.as_ptr(),
            )?;
            Ok((model, false))
        }
        PartialOffloadStrategy::NoMmapExactAlloc => {
            let model = LlamaModel::load(model_path, n_gpu_layers, false)?;
            Ok((model, false))
        }
    }
}

// SAFETY: All access to LoadedModel is serialized under std::sync::Mutex
// and only happens from spawn_blocking threads.
unsafe impl Send for LoadedModel {}

impl Drop for LoadedModel {
    fn drop(&mut self) {
        // Free LlamaContext before stopping the NVMe I/O pool or freeing LlamaModel
        self.cached_session = None;
        if let Some(ref state) = self.prefetch_state {
            state.stop_io_pool();
        }
    }
}

/// Parameters for `generate_from_loaded`.
pub struct GenerateFromLoadedParams<'a> {
    pub prompt: &'a str,
    pub sampling: &'a SamplingParams,
    pub token_tx: mpsc::UnboundedSender<GeneratedToken>,
    pub telemetry: Arc<TelemetryEmitter>,
    /// Per-request prefill progress for streaming clients (`None` = not wanted).
    pub progress_tx: Option<mpsc::UnboundedSender<PrefillProgress>>,
}

/// Load a model once for repeated generation (server use case).
///
/// Extracts the model loading logic from `generate_with_nvme_scheduling` so the
/// heavy work (GGUF parse, placement, buffer setup, model load, prefetch init)
/// happens once at startup.
pub fn load_model(
    model_path: &Path,
    config: &InferenceConfig,
    n_gpu_layers: i32,
    plan: &PlacementPlan,
    gguf: &GgufFile,
) -> anyhow::Result<LoadedModel> {
    let backend = LlamaBackend::init();

    let has_nvme = !gguf.is_split()
        && plan
            .tier_assignments
            .values()
            .any(|t| *t == StorageTier::Nvme);

    // Derive model name from GGUF metadata or filename
    let model_name = gguf
        .get_string("general.name")
        .map(|s| s.to_string())
        .unwrap_or_else(|| {
            model_path
                .file_stem()
                .map(|s| s.to_string_lossy().to_string())
                .unwrap_or_else(|| "unknown".into())
        });

    if !has_nvme {
        let (model, all_layers_on_gpu) =
            load_non_nvme_llama_model(
                model_path,
                n_gpu_layers,
                gguf,
                plan,
                config.cpu_tensor_override.as_deref(),
            )?;
        return Ok(LoadedModel {
            cached_session: None,
            _backend: backend,
            model,
            config: config.clone(),
            n_gpu_layers,
            all_layers_on_gpu,
            model_name,
            kv_quantization: plan.kv_cache_plan.kv_quantization,
            _controller: None,
            prefetch_state: None,
            _keep_resident: false,
        });
    }

    // NVMe path: create custom buffer type
    let controller = HypuraBuftController::new(model_path, gguf);
    let (_patterns, overrides) =
        build_override_patterns(plan, gguf, controller.buft_ptr(), n_gpu_layers);

    let nvme_count = plan
        .tier_assignments
        .values()
        .filter(|t| **t == StorageTier::Nvme)
        .count();
    tracing::info!("NVMe scheduling: {nvme_count} tensors on custom buffer type");

    let expert_streaming = plan.inference_mode == InferenceMode::ExpertStreaming;
    let dense_ffn_streaming = plan.inference_mode == InferenceMode::DenseFfnStreaming;
    let any_streaming = expert_streaming || dense_ffn_streaming;

    // Expert/dense-FFN streaming: use_mmap=false so the backend creates individual GPU buffers
    // for resident tensors instead of one giant buffer for the entire model file.
    let use_mmap = !any_streaming;
    if dense_ffn_streaming {
        controller.enable_dense_ffn_scratch(gguf);
    }

    let model =
        LlamaModel::load_with_overrides(model_path, n_gpu_layers, use_mmap, overrides.as_ptr())?;

    let num_layers = model.n_layers() as u32;

    let nvme_layers: std::collections::HashSet<u32> = gguf
        .tensors
        .iter()
        .filter(|t| plan.tier_assignments.get(&t.name) == Some(&StorageTier::Nvme))
        .filter_map(|t| t.layer_index)
        .collect();

    let prefetch_state = controller.build_prefetch_state(gguf, num_layers, nvme_layers);

    // Determine keep-resident mode
    let total_ram = total_physical_memory();
    let nvme_bytes: u64 = gguf
        .tensors
        .iter()
        .filter(|t| plan.tier_assignments.get(&t.name) == Some(&StorageTier::Nvme))
        .map(|t| t.size_bytes)
        .sum();

    let model_total_bytes = gguf.total_tensor_bytes();
    let buffer_bytes: u64 = gguf
        .tensors
        .iter()
        .filter(|t| {
            let tier = plan.tier_assignments.get(&t.name);
            tier == Some(&StorageTier::Nvme) || tier == Some(&StorageTier::Ram)
        })
        .map(|t| t.size_bytes)
        .sum();
    let gpu_bytes = model_total_bytes.saturating_sub(buffer_bytes);
    let gpu_committed_estimate = gpu_bytes * 60 / 100;
    let runtime_overhead: u64 = 5 * (1 << 29);
    let estimated_committed = gpu_committed_estimate + buffer_bytes + runtime_overhead;
    let headroom: u64 = 4 * (1 << 30);

    // Enforce 90% maximum shared memory limit (leave 10% for OS/system safety)
    let max_ram_limit = (total_ram as f64 * 0.90) as u64;
    let effective_max_ram = max_ram_limit.min(total_ram.saturating_sub(headroom));

    let keep_resident =
        !any_streaming && nvme_bytes > 0 && (estimated_committed + nvme_bytes) <= effective_max_ram;

    let should_preload = keep_resident
        && (estimated_committed + nvme_bytes) <= effective_max_ram.saturating_sub(2 * (1 << 30));

    if any_streaming {
        let metadata_for_budget = ModelMetadata::from_gguf(gguf).ok();
        let head_dim = metadata_for_budget
            .as_ref()
            .map(|m| {
                if m.num_heads > 0 {
                    m.embedding_dim as u64 / m.num_heads as u64
                } else {
                    0
                }
            })
            .unwrap_or(0);
        let num_kv_heads = metadata_for_budget
            .as_ref()
            .map(|m| m.num_kv_heads)
            .unwrap_or(0);
        let memory_budget = MemoryBudget::compute(
            total_ram,
            gpu_bytes,
            false,
            num_layers,
            num_kv_heads,
            head_dim,
            config.n_ctx,
            plan.kv_cache_plan.kv_quantization,
        );
        if expert_streaming {
            let num_experts = gguf.get_u32("expert_count").unwrap_or(8);
            let expert_slot_size = gguf
                .tensors
                .iter()
                .filter(|t| matches!(TensorRole::from_name(&t.name), TensorRole::MoeFusedExperts))
                .map(|t| t.size_bytes)
                .max()
                .unwrap_or(1);
            let num_slots = memory_budget.pool_slots(expert_slot_size, 6, 18);
            let pool = controller.activate_expert_pool(gguf, num_experts, num_slots)?;
            *prefetch_state.expert_pool.lock().unwrap() = Some(pool);
            let tensor_ptrs = controller.take_tensor_ptrs();
            let state_mut = unsafe { &mut *(Arc::as_ptr(&prefetch_state) as *mut PrefetchState) };
            state_mut.fused_tensor_ptrs = tensor_ptrs;
            prefetch_state
                .expert_streaming
                .store(true, std::sync::atomic::Ordering::Relaxed);
        } else if dense_ffn_streaming {
            let ffn_slot_size = gguf
                .tensors
                .iter()
                .filter(|t| {
                    matches!(
                        TensorRole::from_name(&t.name),
                        TensorRole::FfnGate | TensorRole::FfnUp | TensorRole::FfnDown
                    )
                })
                .map(|t| t.size_bytes)
                .max()
                .unwrap_or(1);
            let num_slots = memory_budget.pool_slots(ffn_slot_size, 6, 24);
            let pool = controller.activate_dense_ffn_pool(gguf, num_slots)?;
            let lookahead = ((num_slots / 3).saturating_sub(1)).max(1) as u32;
            *prefetch_state.expert_pool.lock().unwrap() = Some(pool);
            let tensor_ptrs = controller.take_tensor_ptrs();
            let state_mut = unsafe { &mut *(Arc::as_ptr(&prefetch_state) as *mut PrefetchState) };
            state_mut.fused_tensor_ptrs = tensor_ptrs;
            state_mut.dense_ffn_lookahead = lookahead;
            prefetch_state
                .dense_ffn_streaming
                .store(true, std::sync::atomic::Ordering::Relaxed);
        }
    } else {
        if keep_resident {
            tracing::info!(
                "NVMe keep-resident mode: {:.2} GB NVMe spill, est. committed {:.1}/{:.1} GB",
                nvme_bytes as f64 / (1u64 << 30) as f64,
                (estimated_committed + nvme_bytes) as f64 / (1u64 << 30) as f64,
                total_ram as f64 / (1u64 << 30) as f64,
            );
        } else if nvme_bytes > 0 {
            tracing::info!(
                "NVMe streaming mode: {:.2} GB NVMe spill",
                nvme_bytes as f64 / (1u64 << 30) as f64,
            );
        }
        prefetch_state
            .keep_nvme_resident
            .store(keep_resident, std::sync::atomic::Ordering::Relaxed);
    }

    // Start multi-threaded I/O pool
    let num_io_workers = (num_performance_cores() as usize / 2).clamp(2, 4);
    prefetch_state.start_io_pool(num_io_workers)?;

    if should_preload {
        prefetch_state.preload_ram_layers();
    } else if keep_resident {
        tracing::info!(
            "Skipping preload: model {:.1} GB exceeds preload threshold (will load lazily)",
            model_total_bytes as f64 / (1u64 << 30) as f64,
        );
    }

    // Initial NVMe prefetch (skip in pool modes where slots load on demand)
    if !any_streaming {
        prefetch_state.prefetch_all_nvme();
    }

    if keep_resident {
        prefetch_state
            .prefetch_enabled
            .store(false, std::sync::atomic::Ordering::Relaxed);
    }

    Ok(LoadedModel {
        cached_session: None,
        _backend: backend,
        model,
        config: config.clone(),
        n_gpu_layers,
        all_layers_on_gpu: false,
        model_name,
        kv_quantization: plan.kv_cache_plan.kv_quantization,
        _controller: Some(controller),
        prefetch_state: Some(prefetch_state),
        _keep_resident: keep_resident,
    })
}

/// Helper: find matching closing bracket `]` accounting for strings and nesting
pub fn find_matching_bracket(s: &str) -> Option<usize> {
    let start = s.find('[')?;
    let mut depth = 0;
    let mut in_string = false;
    let mut escape = false;

    for (i, c) in s[start..].char_indices() {
        if escape {
            escape = false;
            continue;
        }
        if c == '\\' {
            escape = true;
            continue;
        }
        if c == '"' {
            in_string = !in_string;
            continue;
        }
        if in_string {
            continue;
        }
        if c == '[' {
            depth += 1;
        } else if c == ']' {
            depth -= 1;
            if depth == 0 {
                return Some(start + i + 1);
            }
        }
    }
    None
}

/// Helper: find matching closing brace `}` accounting for strings and nesting
pub fn find_matching_brace(s: &str) -> Option<usize> {
    let start = s.find('{')?;
    let mut depth = 0;
    let mut in_string = false;
    let mut escape = false;

    for (i, c) in s[start..].char_indices() {
        if escape {
            escape = false;
            continue;
        }
        if c == '\\' {
            escape = true;
            continue;
        }
        if c == '"' {
            in_string = !in_string;
            continue;
        }
        if in_string {
            continue;
        }
        if c == '{' {
            depth += 1;
        } else if c == '}' {
            depth -= 1;
            if depth == 0 {
                return Some(start + i + 1);
            }
        }
    }
    None
}

/// Extract the portion of `text` that follows all closed reasoning/thought blocks.
/// Returns `None` if an opening thought tag has been emitted without its closing tag yet
/// (meaning the model is actively thinking and must NOT be cut off by tool-call heuristics).
fn post_thought_slice(mut text: &str) -> Option<&str> {
    let thought_pairs = [
        ("<|channel>thought", "<channel|>"),
        ("<|channel|>thought", "<|end|>"),
        ("<|channel|>thought", "<channel|>"),
        ("<|channel|>analysis", "<|end|>"),
        ("<|thought>", "<thought|>"),
        ("<|thought>", "</thought|>"),
        ("<thought>", "</thought>"),
        ("<think>", "</think>"),
        ("[THINK]", "[/THINK]"),
    ];

    loop {
        let trimmed = text.trim_start();
        let mut matched_pair = false;
        for (open_tag, close_tag) in thought_pairs {
            if let Some(after_open) = trimmed.strip_prefix(open_tag) {
                if let Some(close_idx) = after_open.find(close_tag) {
                    text = &after_open[close_idx + close_tag.len()..];
                    matched_pair = true;
                    break;
                }
                // Also handle <|channel|>thought closed by either <|end|> or <channel|>
                if open_tag == "<|channel|>thought" {
                    if let Some(alt_idx) = after_open.find("<channel|>") {
                        text = &after_open[alt_idx + "<channel|>".len()..];
                        matched_pair = true;
                        break;
                    }
                }
                return None;
            }
        }
        if !matched_pair {
            return Some(text);
        }
    }
}

/// Check if generation should terminate early due to stop tokens, turn boundaries, or tool call completion.
pub fn should_stop_early(generated_text: &str, custom_stops: &[String]) -> bool {
    // 1. User/client-specified stop sequences
    for stop in custom_stops {
        if !stop.is_empty() && generated_text.contains(stop.as_str()) {
            return true;
        }
    }

    // 2. ChatML, Qwen & Nemotron stop / turn boundary tokens
    if generated_text.contains("<|im_end|>")
        || generated_text.contains("<|im_start|>")
        || generated_text.contains("<|endoftext|>")
        || generated_text.contains("<|eot_id|>")
        || generated_text.contains("<SPECIAL_12>")
        || generated_text.contains("<SPECIAL_11>")
    {
        return true;
    }

    // 3. Mistral stop / turn boundary tokens
    if generated_text.contains("</s>")
        || generated_text.contains("[INST]")
        || generated_text.contains("[AVAILABLE_TOOLS]")
        || generated_text.contains("[/TOOL_CALLS]")
        || generated_text.contains("[TOOL_RESULTS]")
    {
        return true;
    }

    // 4. Granite & Gemma stop / turn boundary tokens
    if generated_text.contains("<|end_of_text|>")
        || generated_text.contains("<|end_of_turn|>")
        || generated_text.contains("<|start_of_role|>")
        || generated_text.contains("<end_of_turn>")
        || generated_text.contains("<start_of_turn>")
        || generated_text.contains("<turn|>")
        || generated_text.contains("<|turn|>")
    {
        return true;
    }

    // Only inspect content AFTER any completed reasoning/thought channel.
    // While the model is inside an unclosed thought block (`None`), never trigger
    // tool-call closure stops on hypothetical XML/JSON tags mentioned during CoT.
    let Some(after_thought) = post_thought_slice(generated_text) else {
        return false;
    };

    // 5. Tool call closure tags or complete JSON tool call objects
    if after_thought.contains("</tool_call>")
        || after_thought.contains("</tool__call>")
        || after_thought.contains("</toolcall>")
        || after_thought.contains("</TOOLCALL>")
        || after_thought.contains("<tool_call|>")
        || after_thought.contains("<call|>")
        || (!after_thought.contains("<tool_call>") && after_thought.contains("</function>"))
        || after_thought.contains("[/TOOL_CALLS]")
        || (after_thought.contains("<|tool_call|>")
            && (after_thought.ends_with('}') || after_thought.ends_with(']')))
    {
        return true;
    }

    let trimmed = after_thought.trim_start();

    // Check complete [TOOL_CALLS] [...] / [TOOL_CALLS] {...} / [TOOL_CALLS]name[ARGS]{...} syntax
    if let Some(tc_idx) = trimmed.rfind("[TOOL_CALLS]") {
        let after_tc = trimmed[tc_idx + "[TOOL_CALLS]".len()..].trim_start();
        if after_tc.starts_with('[') {
            if let Some(bracket_len) = find_matching_bracket(after_tc) {
                let candidate = &after_tc[..bracket_len];
                if candidate.contains("\"name\"")
                    && serde_json::from_str::<serde_json::Value>(candidate).is_ok()
                {
                    return true;
                }
            }
        } else if after_tc.starts_with('{') {
            if let Some(brace_len) = find_matching_brace(after_tc) {
                let candidate = &after_tc[..brace_len];
                if candidate.contains("\"name\"")
                    && serde_json::from_str::<serde_json::Value>(candidate).is_ok()
                {
                    return true;
                }
            }
        } else if let Some(args_idx) = after_tc.find("[ARGS]") {
            let after_args = after_tc[args_idx + "[ARGS]".len()..].trim_start();
            if after_args.starts_with('{') {
                if let Some(brace_len) = find_matching_brace(after_args) {
                    let trailing = &after_args[brace_len..];
                    // Allow chained `[TOOL_CALLS]fn2...` or `</s>`, but stop if model starts
                    // emitting prose lines after closing the JSON arguments object.
                    if trailing.starts_with("\n\n") {
                        return true;
                    }
                }
            }
        }
    }

    // Check complete raw JSON array [ {"name": ...} ]
    if trimmed.starts_with('[')
        && !trimmed.starts_with("[TOOL_CALLS]")
        && !trimmed.starts_with("[INST]")
        && !trimmed.starts_with("[AVAILABLE_TOOLS]")
        && !trimmed.starts_with("[THINK]")
    {
        if let Some(bracket_len) = find_matching_bracket(trimmed) {
            let candidate = &trimmed[..bracket_len];
            if candidate.contains("\"name\"")
                && serde_json::from_str::<serde_json::Value>(candidate).is_ok()
            {
                return true;
            }
        }
    }

    // Check complete raw JSON object { "name": ... }
    if trimmed.starts_with('{') {
        if let Some(brace_len) = find_matching_brace(trimmed) {
            let candidate = &trimmed[..brace_len];
            if candidate.contains("\"name\"")
                && serde_json::from_str::<serde_json::Value>(candidate).is_ok()
            {
                return true;
            }
        }
    }

    // 6. Prevent reasoning over-thinking loops (e.g. model finished thinking, gave answer, then reopened <think>)
    if after_thought.contains("<think>")
        || after_thought.contains("<thought>")
        || after_thought.contains("[THINK]")
    {
        let had_closed_thought = generated_text.contains("</think>")
            || generated_text.contains("</thought>")
            || generated_text.contains("[/THINK]")
            || generated_text.contains("<channel|>");
        if had_closed_thought {
            return true;
        }
    }

    false
}

fn create_loaded_context(
    loaded: &LoadedModel,
    alloc_ctx: u32,
    n_batch: u32,
    n_ubatch: u32,
    n_threads: i32,
    op_offload: bool,
) -> anyhow::Result<LlamaContext> {
    if let Some(ref prefetch_state) = loaded.prefetch_state {
        let state_ptr = Arc::into_raw(prefetch_state.clone()) as *mut std::ffi::c_void;
        let ctx_res = LlamaContext::new_with_options(
            &loaded.model,
            alloc_ctx,
            n_batch,
            n_ubatch,
            n_threads,
            Some(eval_callback),
            state_ptr,
            loaded.kv_quantization,
            op_offload,
        );
        // Immediately convert back to avoid leak — the PrefetchState is kept alive
        // by the Arc in LoadedModel, not by this raw pointer.
        unsafe {
            Arc::from_raw(state_ptr as *const PrefetchState);
        }
        ctx_res
    } else {
        LlamaContext::new_with_options(
            &loaded.model,
            alloc_ctx,
            n_batch,
            n_ubatch,
            n_threads,
            None,
            std::ptr::null_mut(),
            loaded.kv_quantization,
            op_offload,
        )
    }
}

/// Generate text from a pre-loaded model.
///
/// Reuses a persistent `LlamaContext` and cached prompt KV prefix across requests
/// when compatible, and aborts promptly if the HTTP client disconnects.
pub fn generate_from_loaded(
    loaded: &mut LoadedModel,
    params: GenerateFromLoadedParams<'_>,
) -> anyhow::Result<GenerationResult> {
    let GenerateFromLoadedParams {
        prompt,
        sampling,
        token_tx,
        telemetry,
        progress_tx,
    } = params;
    let send_progress = |p: PrefillProgress| {
        if let Some(tx) = &progress_tx {
            let _ = tx.send(p);
        }
    };

    if token_tx.is_closed() {
        anyhow::bail!("Generation cancelled: client disconnected before start");
    }

    let n_ctx_limit = loaded.config.n_ctx;
    let n_batch = loaded.config.n_batch;
    let n_threads = loaded.config.n_threads;
    // Disable `op_offload` during partial GPU offload (`!loaded.all_layers_on_gpu`):
    // on hybrid recurrent/attention models (like Qwen 3.5 / 3.8 27B), `op_offload = true`
    // bounces individual matmuls inside CPU layers back and forth across CPU<->GPU,
    // exploding `graph splits` from 3 to 99 and inflating the GPU compute buffer from
    // ~83 MiB to >1.24 GiB. With `GGML_CPU_ARM_ARCH=armv8.6-a+dotprod+fp16+i8mm`, CPU layers
    // execute directly on ARM64 NEON `i8mm` / `dotprod` with only 3 graph splits.
    // Exception: opt-in `op_offload_partial` on discrete GPUs (faster prefill, slower decode).
    let op_offload = loaded.all_layers_on_gpu || loaded.config.op_offload_partial;
    // Partial offload keeps ubatch at 256: under `op_offload` the worst-case logits
    // buffer (`n_ubatch * vocab * 4`) lives in VRAM, which small cards can't spare.
    // `HYPURA_UBATCH` > config (set by the manager) > derived from n_batch.
    let default_ubatch = env_u32("HYPURA_UBATCH")
        .or(loaded.config.n_ubatch)
        .map(|u| u.min(n_batch))
        .unwrap_or(if loaded.all_layers_on_gpu {
            n_batch
        } else {
            n_batch.min(PARTIAL_OFFLOAD_UBATCH)
        });

    let tokens = loaded.model.tokenize(prompt, true, true);
    let prompt_len = tokens.len() as u32;
    anyhow::ensure!(!tokens.is_empty(), "Prompt tokenized to zero tokens");

    // Dynamic context calculation: keep within config.n_ctx bounds to ensure
    // KV cache allocations stay within the reserved GPU working set limit.
    let gen_headroom = sampling.max_tokens.clamp(512, 4096);
    let effective_ctx = (prompt_len + gen_headroom).min(n_ctx_limit).max(1024);

    let need_new_ctx = loaded
        .cached_session
        .as_ref()
        .is_none_or(|s| s.n_ctx < effective_ctx);

    if need_new_ctx {
        // Growing context: keep the cached prefix in host memory so it survives the
        // rebuild. Agent prompts grow every turn (35K -> 43K tokens), and each
        // rebuild used to re-prefill everything (Mistral 5 Nano: ~2 min per turn).
        let carried = loaded.cached_session.take().and_then(|s| {
            if s.tokens.is_empty() {
                return None;
            }
            match s.ctx.save_seq_state() {
                Ok(state) => Some((s.tokens, s.checkpoints, state)),
                Err(e) => {
                    tracing::warn!("Could not keep the cached prefix across the context resize: {e}");
                    None
                }
            }
            // The old context (and its GPU KV buffers) is freed here, before the new
            // one is created, so both never coexist.
        });

        // Pre-allocate up to min(n_ctx_limit, 32768) right from Turn 1 (since
        // `compute_gpu_budget` already reserved the KV headroom for `n_ctx_limit`),
        // avoiding repeated mid-session context teardown + full re-prefill as
        // coding-agent prompts grow from 2k -> 14k -> 24k tokens. Past that, grow
        // by half the needed size so a growing conversation resizes rarely.
        let alloc_ctx = effective_ctx
            .saturating_add((effective_ctx / 2).max(4096))
            .max(n_ctx_limit.min(32768))
            .min(n_ctx_limit)
            .max(effective_ctx);

        let ctx = match create_loaded_context(
            loaded,
            alloc_ctx,
            n_batch,
            default_ubatch,
            n_threads,
            op_offload,
        ) {
            Ok(ctx) => ctx,
            Err(e) if op_offload && !loaded.all_layers_on_gpu => {
                // The VRAM estimate in `op_offload_compute_reserve` was short;
                // keep serving without prefill offload for this model.
                tracing::warn!(
                    "Context creation with op_offload failed ({e}); retrying without prefill GPU offload"
                );
                loaded.config.op_offload_partial = false;
                create_loaded_context(loaded, alloc_ctx, n_batch, default_ubatch, n_threads, false)?
            }
            Err(e) => return Err(e),
        };

        let mut session = CachedSession {
            ctx,
            n_ctx: alloc_ctx,
            tokens: Vec::new(),
            checkpoints: Vec::new(),
        };
        if let Some((tokens, checkpoints, state)) = carried {
            let t0 = Instant::now();
            match session.ctx.load_seq_state(&state) {
                Ok(()) => {
                    tracing::info!(
                        "Context resized to {alloc_ctx}: kept {} cached tokens ({:.0} MiB state, {:.2}s)",
                        tokens.len(),
                        state.len() as f64 / (1u64 << 20) as f64,
                        t0.elapsed().as_secs_f64()
                    );
                    session.tokens = tokens;
                    session.checkpoints = checkpoints;
                }
                Err(e) => {
                    tracing::warn!("Context resized to {alloc_ctx}: cached prefix lost ({e})");
                    session.ctx.clear_memory();
                }
            }
        }
        loaded.cached_session = Some(session);
    }

    let mut sampler = LlamaSampler::new(sampling);

    // Prefetch NVMe layers before prompt eval
    if let Some(ref state) = loaded.prefetch_state {
        if !state
            .expert_streaming
            .load(std::sync::atomic::Ordering::Relaxed)
            && !state
                .dense_ffn_streaming
                .load(std::sync::atomic::Ordering::Relaxed)
        {
            state.prefetch_all_nvme();
        }
    }

    // Process prompt (ensure prompt fits within effective context minus generation headroom)
    let max_prompt_tokens = effective_ctx.saturating_sub(MIN_ANSWER_TOKENS) as usize;
    let eval_tokens = if tokens.len() > max_prompt_tokens {
        tracing::warn!(
            "Prompt length ({} tokens) exceeds context limit ({}). Truncating prompt from the beginning...",
            tokens.len(),
            max_prompt_tokens
        );
        &tokens[tokens.len() - max_prompt_tokens..]
    } else {
        &tokens[..]
    };

    let n_swa = loaded.model.n_swa();

    // Reuse longest valid common token prefix already present in KV memory,
    // leaving at least 1 token to decode so logits are freshly computed for sampling.
    let mut reused_len = {
        let session = loaded.cached_session.as_mut().unwrap();
        let common_len = session
            .tokens
            .iter()
            .zip(eval_tokens.iter())
            .take_while(|(a, b)| a == b)
            .count();
        let desired_reuse = common_len.min(eval_tokens.len().saturating_sub(1));
        let kept = session.ctx.trim_kv_to_prefix(desired_reuse, n_swa);
        session.tokens.truncate(kept);
        kept
    };

    // If live KV memory could not be partially rolled back (common on hybrid SSM / recurrent
    // architectures like Qwen 3.5/3.8 or Gemma 4, where `llama_memory_recurrent` rejects `seq_rm`),
    // check if a saved checkpoint matches an exact prefix of `eval_tokens`.
    if reused_len == 0 {
        let session = loaded.cached_session.as_mut().unwrap();
        let mut best_idx = None;
        let mut best_len = 0;
        for (idx, cp) in session.checkpoints.iter().enumerate() {
            let mlen = cp
                .tokens
                .iter()
                .zip(eval_tokens.iter())
                .take_while(|(a, b)| a == b)
                .count();
            if mlen == cp.tokens.len() && mlen < eval_tokens.len() && mlen > best_len {
                best_len = mlen;
                best_idx = Some(idx);
            }
        }
        if let Some(idx) = best_idx {
            let cp = session.checkpoints[idx].clone();
            session.ctx.clear_memory();
            match session.ctx.load_state_from_memory(&cp.state_bytes) {
                Ok(()) => {
                    session.tokens = cp.tokens.clone();
                    reused_len = best_len;
                    tracing::info!(
                        "Restored sequence state checkpoint #{}/{} (reused {}/{} prefix tokens in <1ms without re-prefill)",
                        idx + 1,
                        session.checkpoints.len(),
                        reused_len,
                        eval_tokens.len()
                    );
                }
                Err(e) => {
                    tracing::warn!(
                        "Failed to restore sequence state checkpoint: {e}; clearing context"
                    );
                    session.ctx.clear_memory();
                    session.tokens.clear();
                }
            }
        }
    }

    let tokens_to_decode = eval_tokens.len().saturating_sub(reused_len);
    let session_n_ctx = loaded
        .cached_session
        .as_ref()
        .map(|s| s.n_ctx)
        .unwrap_or(effective_ctx);
    tracing::info!(
        "Prefilling {} prompt tokens (reused {}/{} cached prefix tokens, ctx={}, batch={}, ubatch={}, threads={}/{} decode/prefill, op_offload={})...",
        tokens_to_decode,
        reused_len,
        eval_tokens.len(),
        session_n_ctx,
        n_batch,
        default_ubatch,
        n_threads,
        batch_threads().max(n_threads),
        loaded.all_layers_on_gpu || loaded.config.op_offload_partial
    );

    let _progress = telemetry.begin_request(tokens_to_decode as u32, reused_len as u32);
    let prompt_start = Instant::now();
    if reused_len > 0 {
        send_progress(PrefillProgress::new(
            "cache_hit",
            0,
            tokens_to_decode,
            reused_len,
            prompt_start,
        ));
    }
    send_progress(PrefillProgress::new(
        "prefill",
        0,
        tokens_to_decode,
        reused_len,
        prompt_start,
    ));
    let batch_size = n_batch as usize;
    let mut prefill_err: Option<anyhow::Error> = None;
    {
        let session = loaded.cached_session.as_mut().unwrap();
        let mut decoded_so_far = 0usize;
        // Checkpoint a little before the end: the tail is the generation prompt
        // (`<|im_start|>assistant\n<think>\n`), which the next turn's history renders
        // differently (thinking stripped), so a full-prompt checkpoint never matches.
        // Matters for hybrid recurrent models (Qwen 4), whose KV can't be rolled back.
        let split_at = eval_tokens
            .len()
            .saturating_sub(CHECKPOINT_TAIL_TOKENS)
            .max(reused_len);
        let chunks = eval_tokens[reused_len..split_at]
            .chunks(batch_size)
            .chain(eval_tokens[split_at..].chunks(batch_size));
        for chunk in chunks {
            if session.tokens.len() == split_at && split_at > reused_len {
                save_checkpoint(session, &eval_tokens[..split_at]);
            }
            if token_tx.is_closed() {
                tracing::info!("Client disconnected during prompt prefill; aborting generation");
                anyhow::bail!("Generation cancelled: client disconnected");
            }
            let chunk_start = Instant::now();
            if let Err(e) = session.ctx.decode(chunk) {
                prefill_err = Some(e);
                break;
            }
            session.tokens.extend_from_slice(chunk);
            decoded_so_far += chunk.len();
            telemetry.set_prefill_done(decoded_so_far as u32);
            if decoded_so_far < tokens_to_decode {
                send_progress(PrefillProgress::new(
                    "prefill",
                    decoded_so_far,
                    tokens_to_decode,
                    reused_len,
                    prompt_start,
                ));
            }
            if tokens_to_decode > batch_size {
                let chunk_secs = chunk_start.elapsed().as_secs_f64().max(1e-6);
                let total_secs = prompt_start.elapsed().as_secs_f64().max(1e-6);
                tracing::info!(
                    "Prefill progress: {}/{} tokens (chunk {:.1} tok/s, avg {:.1} tok/s, {:.1}s elapsed)",
                    decoded_so_far,
                    tokens_to_decode,
                    chunk.len() as f64 / chunk_secs,
                    decoded_so_far as f64 / total_secs,
                    total_secs
                );
            }
        }
    }

    if let Some(first_err) = prefill_err {
        // Destroy poisoned LlamaContext immediately (ggml backends latch `ctx->has_error = true`
        // after a failed command submission and require recreating the backend to recover).
        loaded.cached_session = None;

        let is_oom_code = first_err.to_string().contains("-3");
        if !token_tx.is_closed() && is_oom_code && default_ubatch > 128 {
            let fallback_batch = n_batch.min(128);
            tracing::warn!(
                "GPU OOM during prompt prefill ({first_err}); recreating backend with conservative batch=128 and retrying once..."
            );
            let retry_ctx = create_loaded_context(
                loaded,
                effective_ctx,
                fallback_batch,
                fallback_batch,
                n_threads,
                false,
            )?;
            loaded.cached_session = Some(CachedSession {
                ctx: retry_ctx,
                n_ctx: effective_ctx,
                tokens: Vec::new(),
                checkpoints: Vec::new(),
            });
            let session = loaded.cached_session.as_mut().unwrap();
            for chunk in eval_tokens.chunks(fallback_batch as usize) {
                if token_tx.is_closed() {
                    anyhow::bail!("Generation cancelled: client disconnected");
                }
                if let Err(retry_err) = session.ctx.decode(chunk) {
                    loaded.cached_session = None;
                    return Err(retry_err);
                }
                session.tokens.extend_from_slice(chunk);
            }
        } else {
            return Err(first_err);
        }
    }
    let prompt_ms = prompt_start.elapsed().as_secs_f64() * 1000.0;
    let prefill_tps = if prompt_ms > 0.0 {
        (tokens_to_decode as f64) / (prompt_ms / 1000.0)
    } else {
        0.0
    };
    send_progress(PrefillProgress::new(
        "prefill_done",
        tokens_to_decode,
        tokens_to_decode,
        reused_len,
        prompt_start,
    ));
    // Close the channel so the stream stops waiting for progress.
    drop(progress_tx);
    tracing::info!(
        "Prompt prefill complete: {} tokens in {:.2}s ({:.1} tok/s); starting token generation (max_tokens={})...",
        tokens_to_decode,
        prompt_ms / 1000.0,
        prefill_tps,
        sampling.max_tokens
    );

    if token_tx.is_closed() {
        tracing::info!("Client disconnected after prompt prefill; aborting generation");
        anyhow::bail!("Generation cancelled: client disconnected");
    }

    // Generation loop
    let mut generated_text = if prompt.ends_with("<think>\n") {
        "<think>\n".to_string()
    } else {
        String::new()
    };
    let mut n_generated: u32 = 0;
    // Emoji/CJK can span tokens; hold partial UTF-8 until complete.
    let mut utf8 = crate::compute::ffi::Utf8Assembler::default();
    let gen_start = Instant::now();
    let mut decode_err: Option<anyhow::Error> = None;
    // Tokens spent inside the leading reasoning block (thinking budget).
    let mut thinking_tokens: u32 = 0;
    let mut budget_closed = false;

    {
        let session = loaded.cached_session.as_mut().unwrap();
        for _ in 0..sampling.max_tokens {
            let token_id = sampler.sample(&mut session.ctx, -1);
            let is_eog = loaded.model.is_eog(token_id);
            let is_control = loaded.model.is_control(token_id);
            let piece = utf8.push(&loaded.model.token_to_piece_bytes(token_id));

            n_generated += 1;
            generated_text.push_str(&piece);

            let elapsed = gen_start.elapsed().as_secs_f64();
            let tok_per_sec = if elapsed > 0.0 {
                n_generated as f64 / elapsed
            } else {
                0.0
            };

            if n_generated == 1 || n_generated.is_multiple_of(32) {
                let tail_preview: String = generated_text
                    .chars()
                    .rev()
                    .take(80)
                    .collect::<Vec<_>>()
                    .into_iter()
                    .rev()
                    .collect();
                tracing::info!(
                    "Generating token #{}: {:.1} tok/s ({:.1}s elapsed) — tail: {:?}",
                    n_generated,
                    tok_per_sec,
                    elapsed,
                    tail_preview
                );
            }

            telemetry.emit(TelemetryEvent::TokenGenerated {
                tok_per_sec,
                token: piece.clone(),
            });
            telemetry.set_generated(n_generated);

            if token_tx
                .send(GeneratedToken {
                    text: piece.clone(),
                    token_id,
                    tok_per_sec,
                    is_eog,
                })
                .is_err()
            {
                tracing::info!(
                    "Client closed stream after {} generated tokens ({:.1}s); stopping generation",
                    n_generated,
                    elapsed
                );
                break;
            }

            if is_eog {
                break;
            }

            if is_control
                && (piece.contains("end")
                    || piece.contains("im_end")
                    || piece.contains("eot")
                    || piece.contains("stop")
                    || piece.contains("start_of_role")
                    || piece.contains("im_start")
                    || piece.contains("INST"))
            {
                break;
            }

            if should_stop_early(&generated_text, &sampling.stop_sequences) {
                break;
            }

            if let Err(e) = session.ctx.decode(&[token_id]) {
                decode_err = Some(e);
                break;
            }
            session.tokens.push(token_id);

            // Thinking budget: once the model has thought for `reasoning_budget`
            // tokens, close its reasoning block itself so the remaining tokens go
            // to the answer (otherwise long agent turns can spend all of
            // max_tokens thinking and return no content).
            if let (Some(budget), false) = (sampling.reasoning_budget, budget_closed) {
                if let Some(close_tag) =
                    crate::server::streaming::open_thought_close_tag(&generated_text)
                {
                    thinking_tokens += 1;
                    if thinking_tokens >= budget {
                        budget_closed = true;
                        let inject = if close_tag.starts_with("</") {
                            format!("\n{close_tag}\n\n")
                        } else {
                            close_tag.to_string()
                        };
                        tracing::info!(
                            "Reasoning budget of {budget} tokens reached; closing the thinking block ({close_tag:?})"
                        );
                        let close_tokens = loaded.model.tokenize(&inject, false, true);
                        if let Err(e) = session.ctx.decode(&close_tokens) {
                            decode_err = Some(e);
                            break;
                        }
                        session.tokens.extend_from_slice(&close_tokens);
                        generated_text.push_str(&inject);
                        let _ = token_tx.send(GeneratedToken {
                            text: inject,
                            token_id: close_tokens.last().copied().unwrap_or(0),
                            tok_per_sec,
                            is_eog: false,
                        });
                    }
                } else if generated_text.trim_start().len() > 48 {
                    // Thinking ended, or never started (past the longest open tag,
                    // e.g. `<|start|>assistant to=self<|message|>`).
                    budget_closed = true;
                }
            }
        }
    }

    if let Some(e) = decode_err {
        // Destroy poisoned LlamaContext so the next request gets a fresh GPU backend
        loaded.cached_session = None;
        return Err(e);
    }

    // Bytes of a character cut off by max_tokens / end of turn.
    let tail = utf8.finish();
    if !tail.is_empty() {
        generated_text.push_str(&tail);
        let _ = token_tx.send(GeneratedToken {
            text: tail,
            token_id: 0,
            tok_per_sec: 0.0,
            is_eog: false,
        });
    }

    let perf = loaded.cached_session.as_ref().unwrap().ctx.perf();
    let total_gen_time = gen_start.elapsed().as_secs_f64();
    let avg_tps = if total_gen_time > 0.0 {
        n_generated as f64 / total_gen_time
    } else {
        0.0
    };
    let summary_preview: String = generated_text.chars().take(160).collect();
    tracing::info!(
        "Generation finished: {} tokens in {:.2}s ({:.1} tok/s, prefill {:.2}s) — start: {:?}",
        n_generated,
        total_gen_time,
        avg_tps,
        prompt_ms / 1000.0,
        summary_preview
    );

    Ok(GenerationResult {
        text: generated_text,
        tokens_generated: n_generated,
        prompt_tokens: prompt_len,
        tok_per_sec_avg: avg_tps,
        prompt_eval_ms: prompt_ms,
        perf,
    })
}

/// Compute GPU budget for model weights (bytes) after reserving space for
/// KV cache and compute buffers within the GPU working set.
pub fn compute_gpu_budget(
    hw: &HardwareProfile,
    metadata: &ModelMetadata,
    context_length: u32,
) -> u64 {
    let raw_vram = hw.gpu.as_ref().map_or(0, |g| g.vram_bytes);
    let max_memory_limit = (hw.memory.total_bytes as f64 * 0.90) as u64;
    let gpu_working_set = raw_vram.min(max_memory_limit);

    // KV cache on GPU: for MLA models (like GLM-4 MoE Lite, DeepSeek), KV is compressed (576 dims per token)
    let arch_lower = metadata.architecture.to_lowercase();
    let is_mla = arch_lower.contains("glm4moe")
        || arch_lower.contains("deepseek2")
        || arch_lower.contains("deepseek3");

    let raw_kv_on_gpu = if is_mla {
        // 576 bytes per layer * Q8_0 (1 byte/elem) * layers * context
        576 * metadata.num_layers as u64 * context_length as u64
    } else {
        // Sliding-window aware (Gemma 3/4 SWA layers only cache ~n_swa tokens).
        metadata.kv_bytes_f16(context_length)
    };

    let is_linear_attn_hybrid = metadata.is_linear_attn_hybrid();

    // Scale GPU KV reservation by the auto-selected KV cache quantization (Q4_0 / Q8_0),
    // matching compute_tier_capacities and compute_kv_cache_plan in placement.rs.
    let kv_scale = if is_mla {
        1.0 // already compressed above
    } else if context_length >= 32768 || raw_kv_on_gpu > (4u64 << 30) {
        0.28 // Q4_0
    } else if context_length >= 16384 || raw_kv_on_gpu > (500 * (1 << 20)) {
        0.53 // Q8_0
    } else {
        1.0 // F16
    };
    // Linear-attention / Mamba hybrids (e.g. Qwen 3.5/3.8 with full_attention_interval=4,
    // Nemotron-H) only allocate KV cache on ~1/4 of layers plus ~160 MiB of fixed R/S state.
    let kv_on_gpu = if is_linear_attn_hybrid {
        ((raw_kv_on_gpu as f64 * kv_scale * 0.28) as u64) + 160 * 1024 * 1024
    } else {
        (raw_kv_on_gpu as f64 * kv_scale) as u64
    };

    let base_overhead: u64 = if hw.memory.total_bytes <= 24 * 1024 * 1024 * 1024 {
        // On constrained machines reserve 3.6 GB for GPU compute buffers + safety
        // margin (conservative baseline; Vulkan runtime scratch is typically
        // smaller). Keeps large repeating-layer blocks on GPU
        // while letting big tied embeddings spill to CPU.
        3600 * 1024 * 1024
    } else {
        3800 * 1024 * 1024
    };
    // Discrete cards have their own VRAM pool and CUDA/Vulkan compute buffers are
    // small with flash attention (Qwen 4 35B-A3B at 64k ctx: ~0.2 GB compute +
    // 0.2 GB KV on a 24 GB card, where 3.8 GB left 4.7 GB of VRAM idle and kept
    // output.weight on the CPU). Reserve 8% of VRAM, at least 1.5 GB, at most the
    // conservative constant, and never more than 25% (small 2-4 GB cards).
    let runtime_overhead = if hw.memory.is_unified {
        base_overhead
    } else {
        (gpu_working_set * 8 / 100)
            .max(1536 * 1024 * 1024)
            .min(base_overhead)
            .min(gpu_working_set / 4)
    };

    gpu_working_set
        .saturating_sub(kv_on_gpu)
        .saturating_sub(runtime_overhead)
}

/// Derive `n_gpu_layers` from a PlacementPlan.
///
/// In expert-streaming mode, expert tensors are on the Hypura NVMe buffer (not GPU),
/// so they don't count against GPU working set or the NVMe-layer cutoff. All layers
/// can be offloaded to the GPU — the eval_callback loads expert data on demand.
///
/// In other modes, caps at the minimum of:
/// 1. The first NVMe layer (layers with NVMe tensors must stay on CPU)
/// 2. The GPU working set capacity
pub fn gpu_layers_from_placement(
    plan: &PlacementPlan,
    gguf: &GgufFile,
    gpu_budget_bytes: u64,
) -> i32 {
    let is_looped_arch = gguf
        .get_string("general.architecture")
        .is_some_and(|a| a.contains("loop"));

    // SparseMoeMmap: if model fits entirely in GPU, offload all layers. If not,
    // offload as many layers as fit in the GPU budget rather than falling back to CPU-only (ngl=0).
    if plan.inference_mode == InferenceMode::SparseMoeMmap {
        let total_bytes = gguf.total_tensor_bytes();
        if total_bytes <= gpu_budget_bytes {
            if is_looped_arch {
                return 999; // Looped models expand physical layers into more logical layers in llama.cpp
            }
            let max_layer = gguf
                .tensors
                .iter()
                .filter_map(|t| t.layer_index)
                .max()
                .unwrap_or(0);
            return max_layer as i32 + 1 + 1; // all layers + output
        }
        // Fall through to compute max fitting layers within gpu_budget_bytes below
    }

    let expert_streaming = plan.inference_mode == InferenceMode::ExpertStreaming;
    let dense_ffn_streaming = plan.inference_mode == InferenceMode::DenseFfnStreaming;
    let mut max_layer: i32 = -1;
    let mut first_nvme_layer: Option<u32> = None;

    // Compute per-layer sizes (excluding streamed tensors from GPU budget)
    let mut layer_sizes: std::collections::BTreeMap<u32, u64> = std::collections::BTreeMap::new();

    for t in &gguf.tensors {
        if let Some(layer_idx) = t.layer_index {
            max_layer = max_layer.max(layer_idx as i32);

            // In streaming modes, NVMe-streamed tensors go to the Hypura pool buffer,
            // not backend shared buffers — don't count them for GPU budget/NVMe cutoff.
            if expert_streaming {
                let role = TensorRole::from_name(&t.name);
                if matches!(role, TensorRole::MoeFusedExperts) {
                    continue;
                }
            }
            if dense_ffn_streaming {
                let role = TensorRole::from_name(&t.name);
                if matches!(
                    role,
                    TensorRole::FfnGate | TensorRole::FfnUp | TensorRole::FfnDown
                ) {
                    continue;
                }
            }

            *layer_sizes.entry(layer_idx).or_default() += t.size_bytes;
            if plan.tier_assignments.get(&t.name) == Some(&StorageTier::Nvme) {
                first_nvme_layer = Some(match first_nvme_layer {
                    Some(existing) => existing.min(layer_idx),
                    None => layer_idx,
                });
            }
        }
    }

    if max_layer < 0 {
        return 0;
    }

    // Cap by NVMe cutoff (layers with NVMe tensors must stay on CPU)
    let from_plan = match first_nvme_layer {
        Some(nvme_start) => nvme_start as i32,
        None => max_layer + 1 + 1,
    };

    let total_layer_bytes: u64 = layer_sizes.values().sum();
    let non_layer_gpu_size: u64 = gguf
        .tensors
        .iter()
        .filter(|t| t.layer_index.is_none())
        .map(|t| t.size_bytes)
        .sum();

    // If all repeating layers + non-layer tensors fit in the GPU budget, offload everything (+1 for output).
    if total_layer_bytes.saturating_add(non_layer_gpu_size) <= gpu_budget_bytes {
        if is_looped_arch && first_nvme_layer.is_none() {
            return 999; // Offload all expanded logical layers (e.g. 49/49 for inkling2_loop)
        }
        return from_plan.min(max_layer + 1 + 1);
    }

    // Partial GPU offload: `select_partial_offload_strategy` (`MmapWithCpuOutputOverride`) keeps
    // `output.weight`, `output_norm.weight`, and `token_embd.weight` on CPU so they consume 0 bytes
    // of GPU buffer memory. Sum repeating layers from the top (`max_layer` down to `0`, matching
    // `llama.cpp`'s `i_gpu_start..=max_layer` assignment order) up to `gpu_budget_bytes`.
    let mut cumulative: u64 = 0;
    let mut fitting_repeating: i32 = 0;
    for (&_layer_idx, &size) in layer_sizes.iter().rev() {
        if cumulative.saturating_add(size) <= gpu_budget_bytes {
            cumulative += size;
            fitting_repeating += 1;
        } else {
            break;
        }
    }

    // In `llama.cpp`, `n_gpu_layers` includes the output slot (`i_gpu_start = num_layers + 1 - ngl`),
    // so `fitting_repeating + 1` offloads `fitting_repeating` repeating layers while our CPU buffer
    // override keeps the non-fitting output / tied-embedding tensor on CPU.
    let from_capacity = if fitting_repeating > 0 {
        (fitting_repeating + 1).min(max_layer + 2)
    } else {
        0
    };

    from_plan.min(from_capacity)
}

/// Run inference on a blocking thread. Streams tokens via `token_tx`.
pub fn generate_blocking(
    model_path: &Path,
    prompt: &str,
    config: &InferenceConfig,
    n_gpu_layers: i32,
    token_tx: mpsc::UnboundedSender<GeneratedToken>,
    telemetry: Arc<TelemetryEmitter>,
) -> anyhow::Result<GenerationResult> {
    let _backend = LlamaBackend::init();

    let model = LlamaModel::load(model_path, n_gpu_layers, true)?;
    let mut ctx = LlamaContext::new(&model, config.n_ctx, config.n_batch, config.n_threads)?;
    let mut sampler = LlamaSampler::new(&config.sampling);

    // Tokenize prompt
    let tokens = model.tokenize(prompt, true, true);
    let prompt_len = tokens.len() as u32;
    anyhow::ensure!(!tokens.is_empty(), "Prompt tokenized to zero tokens");

    // Process prompt
    let prompt_start = Instant::now();
    // Decode in batches if prompt is longer than n_batch
    let batch_size = config.n_batch as usize;
    for chunk in tokens.chunks(batch_size) {
        ctx.decode(chunk)?;
    }
    let prompt_ms = prompt_start.elapsed().as_secs_f64() * 1000.0;

    // Generation loop
    let mut generated_text = if prompt.ends_with("<think>\n") {
        "<think>\n".to_string()
    } else {
        String::new()
    };
    let mut n_generated: u32 = 0;
    // Emoji/CJK can span tokens; hold partial UTF-8 until complete.
    let mut utf8 = crate::compute::ffi::Utf8Assembler::default();
    let gen_start = Instant::now();

    for _ in 0..config.sampling.max_tokens {
        let token_id = sampler.sample(&mut ctx, -1);
        let is_eog = model.is_eog(token_id);
        let is_control = model.is_control(token_id);
        let piece = utf8.push(&model.token_to_piece_bytes(token_id));

        n_generated += 1;
        generated_text.push_str(&piece);

        let elapsed = gen_start.elapsed().as_secs_f64();
        let tok_per_sec = if elapsed > 0.0 {
            n_generated as f64 / elapsed
        } else {
            0.0
        };

        telemetry.emit(TelemetryEvent::TokenGenerated {
            tok_per_sec,
            token: piece.clone(),
        });

        let gen_token = GeneratedToken {
            text: piece.clone(),
            token_id,
            tok_per_sec,
            is_eog,
        };

        if token_tx.send(gen_token).is_err() {
            break;
        }

        if is_eog {
            break;
        }

        if is_control
            && (piece.contains("end")
                || piece.contains("im_end")
                || piece.contains("eot")
                || piece.contains("stop")
                || piece.contains("start_of_role")
                || piece.contains("im_start")
                || piece.contains("INST"))
        {
            break;
        }

        if should_stop_early(&generated_text, &config.sampling.stop_sequences) {
            break;
        }

        ctx.decode(&[token_id])?;
    }

    let perf = ctx.perf();
    let total_gen_time = gen_start.elapsed().as_secs_f64();
    let avg_tps = if total_gen_time > 0.0 {
        n_generated as f64 / total_gen_time
    } else {
        0.0
    };

    Ok(GenerationResult {
        text: generated_text,
        tokens_generated: n_generated,
        prompt_tokens: prompt_len,
        tok_per_sec_avg: avg_tps,
        prompt_eval_ms: prompt_ms,
        perf,
    })
}

/// Run inference with NVMe-aware tensor scheduling.
/// Uses custom buffer type for NVMe-tier tensors + cb_eval for layer tracking.
#[allow(clippy::too_many_arguments)]
pub fn generate_with_nvme_scheduling(
    model_path: &Path,
    prompt: &str,
    config: &InferenceConfig,
    n_gpu_layers: i32,
    plan: &PlacementPlan,
    gguf: &GgufFile,
    token_tx: mpsc::UnboundedSender<GeneratedToken>,
    telemetry: Arc<TelemetryEmitter>,
) -> anyhow::Result<GenerationResult> {
    let _backend = LlamaBackend::init();

    // Check if there are any NVMe tensors
    let has_nvme = !gguf.is_split()
        && plan
            .tier_assignments
            .values()
            .any(|t| *t == StorageTier::Nvme);

    if !has_nvme {
        let mut loaded = load_model(model_path, config, n_gpu_layers, plan, gguf)?;
        return generate_from_loaded(
            &mut loaded,
            GenerateFromLoadedParams {
                prompt,
                sampling: &config.sampling,
                token_tx,
                telemetry,
                progress_tx: None,
            },
        );
    }

    // Create custom buffer type for NVMe-tier tensors
    let controller = HypuraBuftController::new(model_path, gguf);
    let (_patterns, overrides) =
        build_override_patterns(plan, gguf, controller.buft_ptr(), n_gpu_layers);

    let nvme_count = plan
        .tier_assignments
        .values()
        .filter(|t| **t == StorageTier::Nvme)
        .count();
    tracing::info!("NVMe scheduling: {nvme_count} tensors on custom buffer type");

    // Expert/dense-FFN streaming: use_mmap=false so the backend creates individual GPU buffers
    // for resident tensors instead of one giant buffer for the entire model file.
    let use_mmap = !matches!(
        plan.inference_mode,
        InferenceMode::ExpertStreaming | InferenceMode::DenseFfnStreaming
    );

    // Dense FFN streaming: redirect FFN tensor fread to a small scratch buffer during
    // model loading. Without this, fread commits ~22 GB of anonymous mmap pages for
    // FFN tensors, causing OOM on 32 GB machines.
    if plan.inference_mode == InferenceMode::DenseFfnStreaming {
        controller.enable_dense_ffn_scratch(gguf);
    }

    let model =
        LlamaModel::load_with_overrides(model_path, n_gpu_layers, use_mmap, overrides.as_ptr())?;

    // Build prefetch state with layer groupings and file offsets
    let num_layers = model.n_layers() as u32;

    // Determine which layers are NVMe (released after use) vs RAM (loaded once, kept)
    let nvme_layers: std::collections::HashSet<u32> = gguf
        .tensors
        .iter()
        .filter(|t| plan.tier_assignments.get(&t.name) == Some(&StorageTier::Nvme))
        .filter_map(|t| t.layer_index)
        .collect();

    let prefetch_state = controller.build_prefetch_state(gguf, num_layers, nvme_layers);

    // Determine if NVMe layers can stay resident in physical memory.
    // When the NVMe spill is modest relative to total RAM, we keep NVMe-tier data
    // loaded after the first forward pass — eliminating all NVMe I/O for subsequent
    // tokens. This is the key optimization for "barely overflows" models like
    // Mixtral 30.9GB on 32GB: the 2GB NVMe spill stays resident, so only the first
    // forward pass incurs NVMe I/O.
    let total_ram = total_physical_memory();
    let nvme_bytes: u64 = gguf
        .tensors
        .iter()
        .filter(|t| plan.tier_assignments.get(&t.name) == Some(&StorageTier::Nvme))
        .map(|t| t.size_bytes)
        .sum();
    // Keep-resident mode: keep NVMe data loaded after the first forward pass,
    // eliminating all NVMe I/O for subsequent tokens.
    //
    // Estimate actual committed memory: GPU layers via mmap commit ~60% of their
    // size on shared-memory systems (demand paging), our buffer commits its full allocation,
    // plus ~2.5 GB for KV cache + GPU runtime overhead.
    //
    // Keep-resident when: estimated_committed + nvme_bytes fits in RAM with 4 GB
    // headroom for page cache. This lets small-spill models (Mixtral 2 GB on 32 GB)
    // stay resident while large-spill models (Llama 70B, 16 GB NVMe) use streaming.
    let model_total_bytes = gguf.total_tensor_bytes();
    let buffer_bytes: u64 = gguf
        .tensors
        .iter()
        .filter(|t| {
            let tier = plan.tier_assignments.get(&t.name);
            tier == Some(&StorageTier::Nvme) || tier == Some(&StorageTier::Ram)
        })
        .map(|t| t.size_bytes)
        .sum();
    let gpu_bytes = model_total_bytes.saturating_sub(buffer_bytes);
    let gpu_committed_estimate = gpu_bytes * 60 / 100; // ~60% committed via mmap
    let runtime_overhead: u64 = 5 * (1 << 29); // ~2.5 GB for KV cache + GPU runtime
    let estimated_committed = gpu_committed_estimate + buffer_bytes + runtime_overhead;
    let headroom: u64 = 4 * (1 << 30); // 4 GB for page cache + system

    let keep_resident =
        nvme_bytes > 0 && (estimated_committed + nvme_bytes) <= total_ram.saturating_sub(headroom);

    // Preloading is separate: only preload when estimated committed memory
    // (including all buffer layers pre-loaded) fits with 6 GB headroom.
    let should_preload = keep_resident
        && (estimated_committed + nvme_bytes) <= total_ram.saturating_sub(6 * (1 << 30));

    if keep_resident {
        tracing::info!(
            "NVMe keep-resident mode: {:.2} GB NVMe spill, est. committed {:.1}/{:.1} GB",
            nvme_bytes as f64 / (1u64 << 30) as f64,
            (estimated_committed + nvme_bytes) as f64 / (1u64 << 30) as f64,
            total_ram as f64 / (1u64 << 30) as f64,
        );
    } else if nvme_bytes > 0 {
        tracing::info!(
            "NVMe streaming mode: {:.2} GB NVMe spill, est. committed {:.1} GB + {:.1} GB NVMe > {:.1} GB limit",
            nvme_bytes as f64 / (1u64 << 30) as f64,
            estimated_committed as f64 / (1u64 << 30) as f64,
            nvme_bytes as f64 / (1u64 << 30) as f64,
            total_ram.saturating_sub(headroom) as f64 / (1u64 << 30) as f64,
        );
    }
    let expert_streaming = plan.inference_mode == InferenceMode::ExpertStreaming;
    let dense_ffn_streaming = plan.inference_mode == InferenceMode::DenseFfnStreaming;
    let any_streaming = expert_streaming || dense_ffn_streaming;

    // Unified memory budget for pool sizing and residency decisions.
    // Streaming modes use use_mmap=false → GPU tensors 100% committed.
    let metadata_for_budget = ModelMetadata::from_gguf(gguf).ok();
    let head_dim = metadata_for_budget
        .as_ref()
        .map(|m| {
            if m.num_heads > 0 {
                m.embedding_dim as u64 / m.num_heads as u64
            } else {
                0
            }
        })
        .unwrap_or(0);
    let num_kv_heads = metadata_for_budget
        .as_ref()
        .map(|m| m.num_kv_heads)
        .unwrap_or(0);

    let memory_budget = MemoryBudget::compute(
        total_ram,
        gpu_bytes,
        !any_streaming, // use_mmap=false for streaming modes
        num_layers,
        num_kv_heads,
        head_dim,
        config.n_ctx,
        plan.kv_cache_plan.kv_quantization,
    );

    tracing::info!(
        "Memory budget: {:.1} GB committed ({:.1} GPU + {:.1} KV + {:.1} runtime + {:.1} OS), {:.1} GB available",
        memory_budget.total_committed as f64 / 1e9,
        memory_budget.gpu_committed as f64 / 1e9,
        memory_budget.kv_cache_bytes as f64 / 1e9,
        memory_budget.gpu_runtime_overhead as f64 / 1e9,
        memory_budget.os_overhead as f64 / 1e9,
        memory_budget.available as f64 / 1e9,
    );

    if expert_streaming {
        // Expert-streaming: non-expert tensors on GPU, experts on NVMe buffer.
        let num_experts = gguf.get_u32("expert_count").unwrap_or(8);
        // Dynamic pool slots: each slot = largest fused expert tensor (~385 MB for Mixtral).
        // Min 6 (2 layers × 3 tensors), max 18 (6 layers).
        let expert_slot_size = gguf
            .tensors
            .iter()
            .filter(|t| matches!(TensorRole::from_name(&t.name), TensorRole::MoeFusedExperts))
            .map(|t| t.size_bytes)
            .max()
            .unwrap_or(1);
        let num_slots = memory_budget.pool_slots(expert_slot_size, 6, 18);
        let pool = controller.activate_expert_pool(gguf, num_experts, num_slots)?;
        let memory_budget = memory_budget.with_pool(pool.pool_size as u64);
        tracing::info!(
            "Expert-streaming mode: {:.2} GB expert tensors on NVMe, {:.0} MB pool ({} slots), {:.1} GB available",
            nvme_bytes as f64 / (1u64 << 30) as f64,
            pool.pool_size as f64 / 1e6,
            pool.num_slots,
            memory_budget.available as f64 / 1e9,
        );

        *prefetch_state.expert_pool.lock().unwrap() = Some(pool);
        let tensor_ptrs = controller.take_tensor_ptrs();
        let state_mut = unsafe { &mut *(Arc::as_ptr(&prefetch_state) as *mut PrefetchState) };
        state_mut.fused_tensor_ptrs = tensor_ptrs;

        prefetch_state
            .expert_streaming
            .store(true, std::sync::atomic::Ordering::Relaxed);
    } else if dense_ffn_streaming {
        // Dense FFN-streaming: attention+norms on GPU, FFN on NVMe pool buffer.
        // Dynamic pool slots: each slot = largest FFN tensor (~193 MB for Llama 70B).
        // Min 6 (2 layers × 3 tensors), max 24 (8 layers).
        let ffn_slot_size = gguf
            .tensors
            .iter()
            .filter(|t| {
                matches!(
                    TensorRole::from_name(&t.name),
                    TensorRole::FfnGate | TensorRole::FfnUp | TensorRole::FfnDown
                )
            })
            .map(|t| t.size_bytes)
            .max()
            .unwrap_or(1);
        let num_slots = memory_budget.pool_slots(ffn_slot_size, 6, 24);
        let pool = controller.activate_dense_ffn_pool(gguf, num_slots)?;
        let _memory_budget = memory_budget.with_pool(pool.pool_size as u64);
        tracing::info!(
            "Dense FFN-streaming mode: {:.2} GB FFN tensors on NVMe, {:.0} MB pool ({} slots), {:.1} GB available",
            nvme_bytes as f64 / (1u64 << 30) as f64,
            pool.pool_size as f64 / 1e6,
            pool.num_slots,
            _memory_budget.available as f64 / 1e9,
        );

        // Prefetch lookahead = (pool_slots / 3) - 1 (reserve current layer)
        let lookahead = ((num_slots / 3).saturating_sub(1)).max(1) as u32;
        *prefetch_state.expert_pool.lock().unwrap() = Some(pool);
        let tensor_ptrs = controller.take_tensor_ptrs();
        let state_mut = unsafe { &mut *(Arc::as_ptr(&prefetch_state) as *mut PrefetchState) };
        state_mut.fused_tensor_ptrs = tensor_ptrs;
        state_mut.dense_ffn_lookahead = lookahead;

        prefetch_state
            .dense_ffn_streaming
            .store(true, std::sync::atomic::Ordering::Relaxed);
    } else {
        prefetch_state
            .keep_nvme_resident
            .store(keep_resident, std::sync::atomic::Ordering::Relaxed);
    }

    // Start multi-threaded I/O pool (opens per-worker uncached handles)
    let num_io_workers = (num_performance_cores() as usize / 2).clamp(2, 4);
    prefetch_state.start_io_pool(num_io_workers)?;

    // Only preload when the full model fits with 6 GB headroom.
    // For "barely overflows" models (Mixtral on 32GB), skip preloading —
    // layers will be loaded lazily via ensure_layer_loaded on first use,
    // then kept resident (not released) for subsequent tokens.
    // Expert-streaming never preloads — experts are loaded on demand.
    let any_streaming = expert_streaming || dense_ffn_streaming;
    if !any_streaming && should_preload {
        prefetch_state.preload_ram_layers();
    } else if keep_resident && !any_streaming {
        tracing::info!(
            "Skipping preload: model {:.1} GB exceeds preload threshold {:.1} GB (will load lazily)",
            model_total_bytes as f64 / (1u64 << 30) as f64,
            (total_ram.saturating_sub(6 * (1 << 30))) as f64 / (1u64 << 30) as f64,
        );
    }

    let nvme_tensor_count = prefetch_state.tensor_map.len();
    let nvme_layer_count = prefetch_state.layer_regions.len();
    tracing::info!("Prefetch state: {nvme_tensor_count} tensors across {nvme_layer_count} layers");

    // Pass PrefetchState to cb_eval callback
    let state_ptr = Arc::into_raw(prefetch_state.clone()) as *mut std::ffi::c_void;

    let kv_quant = plan.kv_cache_plan.kv_quantization;
    // Expert-streaming with use_mmap=false + pool buffer keeps GPU working set small
    // enough for full batch size. No n_batch reduction needed.
    let effective_batch = config.n_batch;
    let mut ctx = LlamaContext::new_with_callback_and_kv(
        &model,
        config.n_ctx,
        effective_batch,
        config.n_threads,
        Some(eval_callback),
        state_ptr,
        kv_quant,
    )?;

    let mut sampler = LlamaSampler::new(&config.sampling);

    // KV cache manager for windowed compaction (Phase 3b)
    let mut kv_manager = if plan.kv_cache_plan.warm_window_tokens > 0 {
        Some(crate::cache::kv_cache::KvCacheManager::new(
            plan.kv_cache_plan.hot_window_tokens,
        ))
    } else {
        None
    };

    // Tokenize prompt
    let tokens = model.tokenize(prompt, true, true);
    let prompt_len = tokens.len() as u32;
    anyhow::ensure!(!tokens.is_empty(), "Prompt tokenized to zero tokens");

    // Enable I/O tracing for streaming/expert-streaming diagnostics.
    if !keep_resident || any_streaming {
        prefetch_state.enable_trace();
    }

    // Hybrid residency: keep first N layers' FFN permanently in RAM.
    // Uses the unified MemoryBudget (already accounts for GPU, KV, runtime, OS, pool).
    if dense_ffn_streaming {
        let pool_size = prefetch_state
            .expert_pool
            .lock()
            .unwrap()
            .as_ref()
            .map_or(0, |p| p.pool_size as u64);
        let budget = MemoryBudget::compute(
            total_ram,
            gpu_bytes,
            false, // use_mmap=false for dense FFN streaming
            num_layers,
            num_kv_heads,
            head_dim,
            config.n_ctx,
            plan.kv_cache_plan.kv_quantization,
        )
        .with_pool(pool_size);
        let resident_budget = budget.available;

        // Compute per-layer FFN size from first layer with layouts
        let per_layer_ffn: u64 = prefetch_state
            .dense_ffn_layouts
            .values()
            .next()
            .map(|layouts| layouts.iter().map(|l| l.size as u64).sum())
            .unwrap_or(0);

        if let Some(max_resident) = resident_budget.checked_div(per_layer_ffn) {
            let max_resident = max_resident as u32;
            // Cap conservatively: the GPU runtime needs significant headroom for
            // compute buffers, KV cache, and page cache. With tight RAM, many
            // resident layers cause memory pressure that slows GPU compute more
            // than the I/O savings. Scale with available memory.
            let num_resident = max_resident.min(num_layers / 4);
            // Only activate residency when available memory is >50% of total RAM.
            // Residency needs abundant headroom — GPU compute buffers, KV cache,
            // and page cache all compete with resident data; on 32 GB machines
            // even 7 GB of resident data causes measurable compute slowdown.
            let min_available_for_residency = total_ram * 75 / 100;
            if num_resident >= 4 && budget.available > min_available_for_residency {
                if let Some((base, size, layers, offsets)) =
                    prefetch_state.activate_resident_ffn(num_resident)
                {
                    let state_mut =
                        unsafe { &mut *(Arc::as_ptr(&prefetch_state) as *mut PrefetchState) };
                    state_mut.resident_ffn_base = base;
                    state_mut.resident_ffn_size = size;
                    state_mut.resident_ffn_layers = layers;
                    state_mut.resident_ffn_offsets = offsets;
                }
            }
        }
    }

    // Eagerly prefetch NVMe layers before the first forward pass.
    if expert_streaming {
        prefetch_state.warm_cache_from_coactivation();
    } else if dense_ffn_streaming {
        // Pre-load the first streaming layers' FFN data so the initial eval_callback
        // doesn't stall. Skip resident layers (already loaded).
        let first_streaming = prefetch_state.resident_ffn_layers.len() as u32;
        for layer in first_streaming..(first_streaming + 4).min(num_layers) {
            if prefetch_state.dense_ffn_layouts.contains_key(&layer) {
                prefetch_state.prefetch_dense_ffn(layer);
            }
        }
    } else {
        prefetch_state.prefetch_all_nvme();
    }

    if keep_resident && !any_streaming {
        // Keep-resident mode: disable the eval callback immediately. Layer data
        // is provided by llama.cpp's own mmap mechanism (use_mmap=true) — our
        // buffer's anonymous pages are overlaid with mmap file pages during
        // model loading. Calling pread would REPLACE these efficient file-backed
        // pages with anonymous pages, increasing memory pressure.
        //
        // The prefetch_all_nvme above still runs to ensure NVMe layers are loaded
        // via pread (those might not have mmap pages committed). The callback is
        // disabled so it won't block the forward pass.
        tracing::info!("Keep-resident mode; disabling eval callback");
        prefetch_state
            .prefetch_enabled
            .store(false, std::sync::atomic::Ordering::Relaxed);
    }

    // Process prompt
    let prompt_start = Instant::now();
    let prompt_batch = effective_batch as usize;
    for chunk in tokens.chunks(prompt_batch) {
        ctx.decode(chunk)?;
    }
    let prompt_ms = prompt_start.elapsed().as_secs_f64() * 1000.0;

    // Set KV cache manager position after prompt processing
    if let Some(ref mut kv_mgr) = kv_manager {
        kv_mgr.set_position(prompt_len);
    }

    // Generation loop with active prefetch/release
    let mut generated_text = String::new();
    let mut n_generated: u32 = 0;
    // Emoji/CJK can span tokens; hold partial UTF-8 until complete.
    let mut utf8 = crate::compute::ffi::Utf8Assembler::default();
    let gen_start = Instant::now();

    for _ in 0..config.sampling.max_tokens {
        let token_id = sampler.sample(&mut ctx, -1);
        let is_eog = model.is_eog(token_id);
        let is_control = model.is_control(token_id);
        let piece = utf8.push(&model.token_to_piece_bytes(token_id));

        n_generated += 1;
        generated_text.push_str(&piece);

        let elapsed = gen_start.elapsed().as_secs_f64();
        let tok_per_sec = if elapsed > 0.0 {
            n_generated as f64 / elapsed
        } else {
            0.0
        };

        telemetry.emit(TelemetryEvent::TokenGenerated {
            tok_per_sec,
            token: piece.clone(),
        });

        if token_tx
            .send(GeneratedToken {
                text: piece.clone(),
                token_id,
                tok_per_sec,
                is_eog,
            })
            .is_err()
        {
            break;
        }

        if is_eog {
            break;
        }

        if is_control
            && (piece.contains("end")
                || piece.contains("im_end")
                || piece.contains("eot")
                || piece.contains("stop")
                || piece.contains("start_of_role")
                || piece.contains("im_start")
                || piece.contains("INST"))
        {
            break;
        }

        if should_stop_early(&generated_text, &config.sampling.stop_sequences) {
            break;
        }

        // KV cache compaction for long-context inference
        if let Some(ref mut kv_mgr) = kv_manager {
            kv_mgr.advance(&ctx);
        }

        // In standard streaming mode, request NVMe layers before next forward pass.
        // Keep-resident and expert-streaming modes don't need this — keep-resident
        // has all data loaded, expert-streaming loads experts via eval_callback.
        if !keep_resident && !any_streaming {
            prefetch_state.prefetch_all_nvme();
        }

        // Dense FFN-streaming: pre-submit early STREAMING layer prefetches before the
        // next forward pass. At the token boundary, the I/O pipe goes idle. Priming
        // the first streaming layers keeps the pipe busy through the sampling gap.
        // Resident layers are skipped (always ready).
        if dense_ffn_streaming {
            let first_streaming = prefetch_state.resident_ffn_layers.len() as u32;
            let status = prefetch_state.layer_status.lock().unwrap();
            let mut to_prefetch = Vec::new();
            for layer in first_streaming..(first_streaming + 4).min(num_layers) {
                if !prefetch_state.dense_ffn_layouts.contains_key(&layer) {
                    continue;
                }
                let s = status.get(&layer).copied();
                if s != Some(LayerStatus::Loaded) && s != Some(LayerStatus::Loading) {
                    to_prefetch.push(layer);
                }
            }
            drop(status);
            for layer in to_prefetch {
                prefetch_state.prefetch_dense_ffn(layer);
            }
        }

        let decode_start = std::time::Instant::now();
        ctx.decode(&[token_id])?;
        let decode_ms = decode_start.elapsed().as_secs_f64() * 1000.0;
        prefetch_state.record_decode(decode_ms);
    }

    // Print I/O trace summary (streaming mode only)
    prefetch_state.print_trace_summary();

    // Stop I/O pool and clean up
    prefetch_state.stop_io_pool();

    // Clean up the Arc we leaked into the callback
    unsafe {
        Arc::from_raw(state_ptr as *const PrefetchState);
    }

    let perf = ctx.perf();
    let total_gen_time = gen_start.elapsed().as_secs_f64();
    let avg_tps = if total_gen_time > 0.0 {
        n_generated as f64 / total_gen_time
    } else {
        0.0
    };

    Ok(GenerationResult {
        text: generated_text,
        tokens_generated: n_generated,
        prompt_tokens: prompt_len,
        tok_per_sec_avg: avg_tps,
        prompt_eval_ms: prompt_ms,
        perf,
    })
}

/// Query total physical RAM (platform layer).
fn total_physical_memory() -> u64 {
    let bytes = crate::platform::sysinfo::total_physical_memory();
    if bytes == 0 {
        32 * (1 << 30)
    } else {
        bytes
    }
}

/// Compute threads for llama.cpp: physical cores (llama.cpp's own default),
/// overridable with `HYPURA_THREADS`. Using every logical CPU lets ggml's
/// spin-waiting workers stall on preempted siblings: Qwen2.5 0.5B on a 4C/8T
/// i7-8565U under WSL2 decoded at 0.3 tok/s with 8 threads vs 17 with 2.
/// Native Windows on the same CPU measured equal at 4 and 8 threads.
fn num_performance_cores() -> i32 {
    if let Some(n) = std::env::var("HYPURA_THREADS")
        .ok()
        .and_then(|v| v.parse::<i32>().ok())
        .filter(|&n| n > 0)
    {
        return n;
    }
    let logical = std::thread::available_parallelism()
        .map(|n| n.get() as i32)
        .unwrap_or(4);
    // `available_parallelism` honours cgroup quotas / affinity (containers);
    // never exceed it.
    sysinfo::System::new()
        .physical_core_count()
        .map(|n| (n as i32).min(logical))
        .unwrap_or(logical)
        .max(1)
}

/// Prefill (batch) threads: `HYPURA_THREADS_BATCH`, else the default thread count.
pub fn batch_threads() -> i32 {
    env_u32("HYPURA_THREADS_BATCH")
        .map(|n| n as i32)
        .unwrap_or_else(num_performance_cores)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    use crate::model::gguf::{GgmlType, TensorInfo};

    fn make_gguf(layers: u32, tensors_per_layer: u32) -> GgufFile {
        let mut tensors = Vec::new();
        for l in 0..layers {
            for i in 0..tensors_per_layer {
                let name = format!("blk.{l}.tensor_{i}.weight");
                tensors.push(TensorInfo {
                    name,
                    dimensions: vec![4096, 4096],
                    dtype: GgmlType::Q4K,
                    offset: 0,
                    size_bytes: 1 << 26,
                    layer_index: Some(l),
                });
            }
        }
        GgufFile {
            version: 3,
            metadata: Default::default(),
            tensors,
            data_offset: 0,
        }
    }

    fn make_plan(assignments: HashMap<String, StorageTier>) -> PlacementPlan {
        PlacementPlan {
            model_id: "test".into(),
            hardware_profile_hash: "".into(),
            tier_assignments: assignments,
            prefetch_schedule: PrefetchSchedule {
                layer_prefetches: vec![],
            },
            estimated_tok_per_sec: 0.0,
            estimated_time_to_first_token: 0.0,
            kv_cache_plan: KvCachePlan {
                hot_window_tokens: 0,
                warm_window_tokens: 0,
                hot_tier: StorageTier::Gpu,
                warm_tier: StorageTier::Ram,
                hot_bytes: 0,
                warm_bytes: 0,
                kv_quantization: None,
            },
            experience_tier: ExperienceTier::Fast,
            inference_mode: InferenceMode::FullStreaming,
        }
    }

    #[test]
    fn test_gpu_layers_offloads_all() {
        // On unified memory, all layers should be GPU-offloaded
        // regardless of individual tensor tier assignments
        let gguf = make_gguf(10, 3);
        let mut assignments = HashMap::new();
        for t in &gguf.tensors {
            assignments.insert(t.name.clone(), StorageTier::Gpu);
        }
        let plan = make_plan(assignments);
        // 10 layers (0-9) + 1 output = 11
        assert_eq!(gpu_layers_from_placement(&plan, &gguf, u64::MAX), 11);
    }

    #[test]
    fn test_gpu_layers_mixed_tiers_stops_at_nvme() {
        // Only offload layers before the first NVMe layer
        // Layers 0-5 on GPU, layers 6-9 on NVMe
        let gguf = make_gguf(10, 3);
        let mut assignments = HashMap::new();
        for t in &gguf.tensors {
            let tier = if t.layer_index.unwrap() < 6 {
                StorageTier::Gpu
            } else {
                StorageTier::Nvme
            };
            assignments.insert(t.name.clone(), tier);
        }
        let plan = make_plan(assignments);
        // Layers 0-5 on GPU (6 layers)
        assert_eq!(gpu_layers_from_placement(&plan, &gguf, u64::MAX), 6);
    }

    #[test]
    fn test_gpu_layers_empty() {
        let gguf = GgufFile {
            version: 3,
            metadata: Default::default(),
            tensors: vec![],
            data_offset: 0,
        };
        let plan = make_plan(HashMap::new());
        assert_eq!(gpu_layers_from_placement(&plan, &gguf, u64::MAX), 0);
    }

    #[test]
    fn test_should_stop_early() {
        let empty_stops: Vec<String> = vec![];
        // ChatML / Qwen
        assert!(should_stop_early(
            "Here is the answer.<|im_end|>",
            &empty_stops
        ));
        assert!(should_stop_early(
            "Here is the answer.\n<|im_start|>user",
            &empty_stops
        ));
        // Mistral
        assert!(should_stop_early("Result: 42</s>", &empty_stops));
        assert!(should_stop_early("Result: 42\n[INST]", &empty_stops));
        // Granite
        assert!(should_stop_early("Result: 42<|end_of_text|>", &empty_stops));
        assert!(should_stop_early(
            "Result: 42<|start_of_role|>user",
            &empty_stops
        ));
        // Tool call closure
        assert!(should_stop_early(
            "<tool_call>\n{\"name\": \"test\", \"arguments\": {}}\n</tool_call>",
            &empty_stops
        ));
        // Tool call partial should NOT stop
        assert!(!should_stop_early(
            "[TOOL_CALLS][\n   {\n     \"name\":",
            &empty_stops
        ));
        assert!(!should_stop_early(
            "[TOOL_CALLS][\n   {\n     \"name\": \"get_devices_by_name\",\n     \"arguments\": {",
            &empty_stops
        ));
        // Complete [TOOL_CALLS] array should stop
        assert!(should_stop_early("[TOOL_CALLS][\n   {\n     \"name\": \"get_devices_by_name\",\n     \"arguments\": {}\n   }\n]", &empty_stops));
        // Thinking loop prevention
        assert!(should_stop_early(
            "<think>analyzing</think>\nDone!\n<think>wait",
            &empty_stops
        ));
        // Custom stop
        let custom_stops = vec!["### Human:".to_string()];
        assert!(should_stop_early("Done.\n### Human:", &custom_stops));
        // Normal text should not stop
        assert!(!should_stop_early(
            "Here are 3 weather stations with the lowest temperature:\n1. Station A",
            &empty_stops
        ));
    }

    #[test]
    fn test_compute_gpu_budget_applies_kv_quantization_at_32k() {
        use crate::profiler::types::{
            CpuProfile, GpuBackend, GpuProfile, MemoryProfile, SystemInfo,
        };
        use chrono::Utc;

        let hw = HardwareProfile {
            profile_version: crate::profiler::types::PROFILE_VERSION,
            timestamp: Utc::now(),
            system: SystemInfo {
                os: "linux".into(),
                arch: "x86_64".into(),
                machine_model: "Test APU board".into(),
                total_cores: 14,
            },
            memory: MemoryProfile {
                total_bytes: 24 * (1 << 30),
                available_bytes: 20 * (1 << 30),
                bandwidth_bytes_per_sec: 273_000_000_000,
                is_unified: true,
            },
            gpu: Some(GpuProfile {
                name: "AMD Radeon 890M".into(),
                vram_bytes: 19069 * 1024 * 1024, // 19069 MiB shared GPU working set on a 24 GB APU
                bandwidth_bytes_per_sec: 273_000_000_000,
                fp16_tflops: 20.0,
                backend: GpuBackend::Vulkan,
                is_integrated: true,
            }),
            storage: vec![],
            cpu: CpuProfile {
                model_name: "AMD Ryzen AI 9 HX 370".into(),
                cores_performance: 14,
                cores_efficiency: 0,
                has_amx: false,
                has_neon: false,
                has_avx512: true,
                has_avx2: true,
                int8_gflops: 1000.0,
            },
        };

        // 26B Gemma-class metadata where unquantized 32k FP16 KV would be ~6.44 GiB
        let meta = ModelMetadata {
            architecture: "gemma4".into(),
            parameter_count: 26_000_000_000,
            context_length: 131072,
            embedding_dim: 4096,
            num_layers: 42,
            num_heads: 32,
            num_kv_heads: 16,
            vocab_size: 262144,
            quantization: Some("Q4_K_M".into()),
            is_moe: false,
            num_experts: None,
            num_experts_used: None,
            kv_layout: None,
            linear_attn_hybrid: false,
        };

        let budget_32k = compute_gpu_budget(&hw, &meta, 32768);
        // Raw FP16 KV at 32k here is 10.5 GiB, which previously crushed GPU budget down to ~2.4 GiB.
        // With Q4_0 KV scaling (0.28x -> ~2.94 GiB), GPU budget stays above 9.5 GiB on 24 GB M4 Pro.
        assert!(
            budget_32k > (95 * (1 << 30)) / 10,
            "Expected > 9.5 GiB GPU budget at 32k context with Q4_0 KV, got {} bytes",
            budget_32k
        );
    }

    fn discrete_hw(vram_gib: u64) -> HardwareProfile {
        use crate::profiler::types::{
            CpuProfile, GpuBackend, GpuProfile, MemoryProfile, SystemInfo,
        };
        HardwareProfile {
            profile_version: crate::profiler::types::PROFILE_VERSION,
            timestamp: chrono::Utc::now(),
            system: SystemInfo {
                os: "linux".into(),
                arch: "x86_64".into(),
                machine_model: "test".into(),
                total_cores: 16,
            },
            memory: MemoryProfile {
                total_bytes: 64 << 30,
                available_bytes: 48 << 30,
                bandwidth_bytes_per_sec: 50_000_000_000,
                is_unified: false,
            },
            gpu: Some(GpuProfile {
                name: "NVIDIA GeForce RTX 5090".into(),
                vram_bytes: vram_gib << 30,
                bandwidth_bytes_per_sec: 1_000_000_000_000,
                fp16_tflops: 100.0,
                backend: GpuBackend::Cuda,
                is_integrated: false,
            }),
            storage: vec![],
            cpu: CpuProfile {
                model_name: "test".into(),
                cores_performance: 16,
                cores_efficiency: 0,
                has_amx: false,
                has_neon: false,
                has_avx512: false,
                has_avx2: true,
                int8_gflops: 100.0,
            },
        }
    }

    #[test]
    fn test_moe_cpu_experts_layout_keeps_fewest_expert_layers_in_ram() {
        // 4 layers: 1 GiB attention + 3 GiB experts each; 6 GiB budget.
        let mut tensors = Vec::new();
        for l in 0..4u32 {
            for (name, gib) in [("attn_qkv", 1u64), ("ffn_up_exps", 2), ("ffn_down_exps", 1)] {
                tensors.push(TensorInfo {
                    name: format!("blk.{l}.{name}.weight"),
                    dimensions: vec![4096, 4096],
                    dtype: GgmlType::Q4K,
                    offset: 0,
                    size_bytes: gib << 30,
                    layer_index: Some(l),
                });
            }
        }
        let gguf = GgufFile {
            version: 3,
            metadata: Default::default(),
            tensors,
            data_offset: 0,
        };
        let meta = ModelMetadata {
            architecture: "qwen4exp".into(),
            parameter_count: 0,
            context_length: 4096,
            embedding_dim: 4096,
            num_layers: 4,
            num_heads: 32,
            num_kv_heads: 8,
            vocab_size: 1000,
            quantization: None,
            is_moe: true,
            num_experts: Some(64),
            num_experts_used: Some(4),
            kv_layout: None,
            linear_attn_hybrid: false,
        };

        // 4 GiB attention + 3 GiB experts per GPU layer <= 7 GiB: one layer's
        // experts stay on the GPU, those of layers 0-2 go to RAM.
        let layout = moe_cpu_experts_layout(&gguf, &meta, &discrete_hw(32), 7 << 30).unwrap();
        assert_eq!(layout.n_gpu_layers, 5);
        assert_eq!(layout.cpu_layers, 3);
        assert!(layout.override_regex.contains(r"blk\.2\.ffn_down_exps\.weight"));
        assert!(!layout.override_regex.contains(r"blk\.3\."));
        assert!(!layout.override_regex.contains("attn"));

        // Everything fits, dense model, or unified memory: no override.
        assert!(moe_cpu_experts_layout(&gguf, &meta, &discrete_hw(32), 16 << 30).is_none());
        let dense = ModelMetadata { is_moe: false, ..meta.clone() };
        assert!(moe_cpu_experts_layout(&gguf, &dense, &discrete_hw(32), 7 << 30).is_none());
        let mut apu = discrete_hw(32);
        apu.memory.is_unified = true;
        assert!(moe_cpu_experts_layout(&gguf, &meta, &apu, 7 << 30).is_none());
        // Not even attention fits.
        assert!(moe_cpu_experts_layout(&gguf, &meta, &discrete_hw(32), 3 << 30).is_none());

        // Qwen 4: a large CPU-side N-gram table makes the file exceed VRAM while
        // all GPU weights fit, so the regular fully-on-GPU path must be kept.
        let mut with_ngram = gguf.clone();
        with_ngram.tensors.push(TensorInfo {
            name: "blk.0.ngram_embd.weight".into(),
            dimensions: vec![4096, 4096],
            dtype: GgmlType::Q4K,
            offset: 0,
            size_bytes: 8 << 30,
            layer_index: Some(0),
        });
        assert!(moe_cpu_experts_layout(&with_ngram, &meta, &discrete_hw(32), 16 << 30).is_none());
    }

    #[test]
    fn test_auto_prefill_batch_by_vram_and_context() {
        let rtx5090 = discrete_hw(32);
        assert_eq!(auto_prefill_batch(&rtx5090, 65536, true), 2048);
        assert_eq!(auto_prefill_batch(&rtx5090, 131072, true), 2048);
        // 256K context: attention scratch would exceed 5% of VRAM at 2048.
        assert_eq!(auto_prefill_batch(&rtx5090, 262144, true), 1024);
        // Partially offloaded models keep 512.
        assert_eq!(auto_prefill_batch(&rtx5090, 8192, false), 512);
        assert_eq!(auto_prefill_batch(&discrete_hw(16), 32768, true), 1024);
        assert_eq!(auto_prefill_batch(&discrete_hw(8), 8192, true), 512);
    }

    #[test]
    fn test_small_discrete_gpu_gets_budget_and_op_offload() {
        use crate::model::metadata::KvLayout;
        use crate::profiler::types::{
            CpuProfile, GpuBackend, GpuProfile, MemoryProfile, SystemInfo,
        };
        use chrono::Utc;

        // i7-8565U laptop + Radeon RX 550X (2 GB VRAM), 48 GB RAM.
        let mut hw = HardwareProfile {
            profile_version: crate::profiler::types::PROFILE_VERSION,
            timestamp: Utc::now(),
            system: SystemInfo {
                os: "windows".into(),
                arch: "x86_64".into(),
                machine_model: "Test laptop".into(),
                total_cores: 8,
            },
            memory: MemoryProfile {
                total_bytes: 48 * (1 << 30),
                available_bytes: 20 * (1 << 30),
                bandwidth_bytes_per_sec: 15_000_000_000,
                is_unified: false,
            },
            gpu: Some(GpuProfile {
                name: "Radeon (TM) RX 550X".into(),
                vram_bytes: 2 * (1 << 30),
                bandwidth_bytes_per_sec: 100_000_000_000,
                fp16_tflops: 2.6,
                backend: GpuBackend::Vulkan,
                is_integrated: false,
            }),
            storage: vec![],
            cpu: CpuProfile {
                model_name: "Intel(R) Core(TM) i7-8565U".into(),
                cores_performance: 8,
                cores_efficiency: 0,
                has_amx: false,
                has_neon: false,
                has_avx512: false,
                has_avx2: true,
                int8_gflops: 3.0,
            },
        };

        // Gemma 4 12B: 8 global layers (1 KV head, 512-dim) + 40 SWA layers
        // (8 KV heads, 256-dim, window 1024).
        let meta = ModelMetadata {
            architecture: "gemma4".into(),
            parameter_count: 12_000_000_000,
            context_length: 262144,
            embedding_dim: 3840,
            num_layers: 48,
            num_heads: 16,
            num_kv_heads: 8,
            vocab_size: 262144,
            quantization: Some("Q4_K".into()),
            is_moe: false,
            num_experts: None,
            num_experts_used: None,
            kv_layout: Some(KvLayout {
                full_bytes_per_token: 8 * (512 + 512) * 2,
                swa_bytes_per_token: 40 * 8 * (256 + 256) * 2,
                sliding_window: 1024,
            }),
            linear_attn_hybrid: false,
        };

        // Previously 0: a fixed 3.6 GB runtime reservation swallowed the 2 GB card.
        let budget = compute_gpu_budget(&hw, &meta, 8192);
        assert!(
            budget > 1 << 30,
            "expected > 1 GiB weight budget on a 2 GB dGPU, got {budget}"
        );

        assert!(should_op_offload_partial(&hw, &meta));
        let mut hybrid = meta.clone();
        hybrid.architecture = "qwen35".into();
        assert!(!should_op_offload_partial(&hw, &hybrid));
        hw.memory.is_unified = true;
        assert!(!should_op_offload_partial(&hw, &meta));
    }

    #[test]
    fn test_should_stop_early_ignores_tool_tags_inside_thought_blocks() {
        // Hypothetical </function> and </tool_call> inside unclosed <think> must NOT abort generation
        let mid_think =
            "<think>\nShould use <tool_call><function=read_file></function></tool_call> next...";
        assert!(!should_stop_early(mid_think, &[]));

        // Once </think> closes, tags mentioned INSIDE <think> still must NOT abort before the real call
        let just_closed_think = "<think>\nShould use <tool_call><function=read_file></function></tool_call></think>\n<tool_call>\n<function=read_file>\n";
        assert!(!should_stop_early(just_closed_think, &[]));

        // Once the real post-thought </tool_call> closes, stop immediately
        let finished_call = "<think>\nShould use <function=read_file></function></think>\n<tool_call>\n<function=read_file>\n<parameter=path>\nCargo.toml\n</parameter>\n</function>\n</tool_call>";
        assert!(should_stop_early(finished_call, &[]));
    }

    #[test]
    fn test_select_partial_offload_strategy_prevents_whole_file_gpu_mmap() {
        use crate::model::gguf::{GgmlType, TensorInfo};

        // Simulate Qwen 3.8 27B GGUF layout (tied embeddings at offset 0, output_norm right after,
        // followed by 64 layers of ~260 MiB each = ~17.6 GiB total).
        let mut tensors = Vec::new();
        let mut offset = 0u64;
        let embd_size = 1024 * 1024 * 1024; // 1 GiB
        tensors.push(TensorInfo {
            name: "token_embd.weight".into(),
            dimensions: vec![5120, 151936],
            dtype: GgmlType::Q4K,
            offset,
            size_bytes: embd_size,
            layer_index: None,
        });
        offset += embd_size;

        tensors.push(TensorInfo {
            name: "output_norm.weight".into(),
            dimensions: vec![5120],
            dtype: GgmlType::F32,
            offset,
            size_bytes: 20480,
            layer_index: None,
        });
        offset += 20480;

        let layer_bytes = 260 * 1024 * 1024; // 260 MiB
        for l in 0..64u32 {
            tensors.push(TensorInfo {
                name: format!("blk.{l}.ffn_down.weight"),
                dimensions: vec![5120, 25600],
                dtype: GgmlType::Q4K,
                offset,
                size_bytes: layer_bytes,
                layer_index: Some(l),
            });
            offset += layer_bytes;
        }

        let gguf = GgufFile {
            version: 3,
            metadata: Default::default(),
            tensors,
            data_offset: 4096,
        };

        // Full GPU offload (65 = 64 layers + output) -> standard mmap
        assert_eq!(
            select_partial_offload_strategy(&gguf, 65),
            PartialOffloadStrategy::StandardMmap {
                all_layers_on_gpu: true
            }
        );

        // Partial GPU offload (34/65 layers): without overriding output/tied token_embd onto CPU,
        // Without this, get_mapping_range would span [0 .. 17.6 GiB] and trigger GPU OOM!
        assert_eq!(
            select_partial_offload_strategy(&gguf, 34),
            PartialOffloadStrategy::MmapWithCpuOutputOverride {
                override_regex: "^(output_norm\\.weight|token_embd\\.weight)$".into(),
            }
        );

        // When `output_norm.weight` is at the end of the file (contiguous with `blk.63`) and only
        // tied `token_embd.weight` is at offset 0, ONLY `token_embd.weight` is overridden to CPU
        // so `output_norm.weight` stays on GPU and `CPU_Mapped` does not span the whole file.
        let mut trailing_norm_gguf = gguf.clone();
        trailing_norm_gguf.tensors[1].offset = offset;
        assert_eq!(
            select_partial_offload_strategy(&trailing_norm_gguf, 34),
            PartialOffloadStrategy::MmapWithCpuOutputOverride {
                override_regex: "^(token_embd\\.weight)$".into(),
            }
        );

        // Now simulate a wildly interleaved GGUF where >512 MiB of CPU layers sit inside the GPU slice
        let mut interleaved = gguf.clone();
        // Swap offsets of blk.0..blk.3 (1.04 GiB of CPU layers) with blk.40..blk.43 (inside GPU slice)
        for i in 0..4usize {
            let cpu_idx = 2 + i;
            let gpu_idx = 2 + 40 + i;
            let tmp = interleaved.tensors[cpu_idx].offset;
            interleaved.tensors[cpu_idx].offset = interleaved.tensors[gpu_idx].offset;
            interleaved.tensors[gpu_idx].offset = tmp;
        }
        assert_eq!(
            select_partial_offload_strategy(&interleaved, 34),
            PartialOffloadStrategy::NoMmapExactAlloc
        );
    }

    #[test]
    fn test_qwen35_and_nemotron_h_use_ssm_hybrid_overhead() {
        use crate::profiler::types::{
            CpuProfile, GpuBackend, GpuProfile, MemoryProfile, SystemInfo,
        };
        use chrono::Utc;

        let hw = HardwareProfile {
            profile_version: crate::profiler::types::PROFILE_VERSION,
            timestamp: Utc::now(),
            system: SystemInfo {
                os: "linux".into(),
                arch: "x86_64".into(),
                machine_model: "Test APU board".into(),
                total_cores: 14,
            },
            memory: MemoryProfile {
                total_bytes: 24 * (1 << 30),
                available_bytes: 18 * (1 << 30),
                bandwidth_bytes_per_sec: 273_000_000_000,
                is_unified: true,
            },
            gpu: Some(GpuProfile {
                name: "AMD Radeon 890M".into(),
                vram_bytes: 19069 * 1024 * 1024,
                bandwidth_bytes_per_sec: 273_000_000_000,
                fp16_tflops: 20.0,
                backend: GpuBackend::Vulkan,
                is_integrated: true,
            }),
            storage: vec![],
            cpu: CpuProfile {
                model_name: "AMD Ryzen AI 9 HX 370".into(),
                cores_performance: 14,
                cores_efficiency: 0,
                has_amx: false,
                has_neon: false,
                has_avx512: true,
                has_avx2: true,
                int8_gflops: 1000.0,
            },
        };

        let make_meta = |arch: &str| ModelMetadata {
            architecture: arch.into(),
            parameter_count: 27_000_000_000,
            context_length: 262144,
            embedding_dim: 5120,
            num_layers: 64,
            num_heads: 24,
            num_kv_heads: 4,
            vocab_size: 248320,
            quantization: Some("Q4_K_M".into()),
            is_moe: false,
            num_experts: None,
            num_experts_used: None,
            kv_layout: None,
            linear_attn_hybrid: false,
        };

        let dense_llama_budget = compute_gpu_budget(&hw, &make_meta("llama"), 32768);
        let qwen35_budget = compute_gpu_budget(&hw, &make_meta("qwen35"), 32768);
        let nemotron_h_budget = compute_gpu_budget(&hw, &make_meta("nemotron_h"), 32768);

        // Linear-attention hybrids (`qwen35`, `nemotron_h`) only allocate KV cache on ~1/4 of layers
        // plus ~160 MiB of fixed R/S state, yielding >1 GiB more GPU weight budget than a 64-layer full-attention model.
        assert!(qwen35_budget > dense_llama_budget + 1024 * 1024 * 1024);
        assert_eq!(qwen35_budget, nemotron_h_budget);

        // Verify `gpu_layers_from_placement` does NOT subtract CPU-resident non-layer tensors
        // (`token_embd.weight` + `output.weight` ≈ 3.8 GiB) during partial offload, allowing ~57/65
        // repeating layers (`n_gpu_layers = 58`) on GPU instead of 31.
        let mut tensors = Vec::new();
        tensors.push(TensorInfo {
            name: "token_embd.weight".into(),
            dimensions: vec![5120, 248320],
            dtype: GgmlType::Q4K,
            offset: 0,
            size_bytes: 1900 * 1024 * 1024,
            layer_index: None,
        });
        tensors.push(TensorInfo {
            name: "output.weight".into(),
            dimensions: vec![5120, 248320],
            dtype: GgmlType::Q6K,
            offset: 1900 * 1024 * 1024,
            size_bytes: 1900 * 1024 * 1024,
            layer_index: None,
        });
        let mut assignments = HashMap::new();
        assignments.insert("token_embd.weight".into(), StorageTier::Ram);
        assignments.insert("output.weight".into(), StorageTier::Ram);
        for l in 0..65u32 {
            let name = format!("blk.{l}.ffn_down.weight");
            tensors.push(TensorInfo {
                name: name.clone(),
                dimensions: vec![5120, 25600],
                dtype: GgmlType::Q4K,
                offset: (3800 + l as u64 * 221) * 1024 * 1024,
                size_bytes: 221 * 1024 * 1024,
                layer_index: Some(l),
            });
            assignments.insert(
                name,
                if l < 31 {
                    StorageTier::Gpu
                } else {
                    StorageTier::Ram
                },
            );
        }
        let gguf = GgufFile {
            version: 3,
            metadata: Default::default(),
            tensors,
            data_offset: 4096,
        };
        let plan = make_plan(assignments);
        let ngl = gpu_layers_from_placement(&plan, &gguf, qwen35_budget);
        assert_eq!(
            ngl, 66,
            "Expected all 65 repeating layers + output slot (ngl=66) for Qwen 3.8 27B on 24 GB M4 Pro, got {ngl}"
        );
        assert_eq!(
            select_partial_offload_strategy_with_plan(&gguf, ngl, Some(&plan)),
            PartialOffloadStrategy::MmapWithCpuOutputOverride {
                override_regex: "^(output\\.weight)$".into(),
            }
        );
    }

    #[test]
    fn test_checkpoint_prefix_matching() {
        let checkpoints = [
            StateCheckpoint {
                tokens: vec![101, 102, 103, 104],
                state_bytes: Arc::new(vec![1, 2, 3]),
            },
            StateCheckpoint {
                tokens: vec![101, 102, 103, 104, 201, 202, 203],
                state_bytes: Arc::new(vec![4, 5, 6]),
            },
        ];

        // Case 1: Prompt is an extension of Turn 2 -> matches Turn 2 checkpoint (len=7)
        let eval_turn3 = vec![101, 102, 103, 104, 201, 202, 203, 301, 302];
        let mut best_idx = None;
        let mut best_len = 0;
        for (idx, cp) in checkpoints.iter().enumerate() {
            let mlen = cp
                .tokens
                .iter()
                .zip(eval_turn3.iter())
                .take_while(|(a, b)| a == b)
                .count();
            if mlen == cp.tokens.len() && mlen < eval_turn3.len() && mlen > best_len {
                best_len = mlen;
                best_idx = Some(idx);
            }
        }
        assert_eq!(best_idx, Some(1));
        assert_eq!(best_len, 7);

        // Case 2: Prompt branches off Turn 1 -> matches Turn 1 checkpoint (len=4)
        let eval_branch = [101, 102, 103, 104, 999, 1000];
        let mut best_idx = None;
        let mut best_len = 0;
        for (idx, cp) in checkpoints.iter().enumerate() {
            let mlen = cp
                .tokens
                .iter()
                .zip(eval_branch.iter())
                .take_while(|(a, b)| a == b)
                .count();
            if mlen == cp.tokens.len() && mlen < eval_branch.len() && mlen > best_len {
                best_len = mlen;
                best_idx = Some(idx);
            }
        }
        assert_eq!(best_idx, Some(0));
        assert_eq!(best_len, 4);

        // Case 3: Prompt completely differs -> no checkpoint matches (reused_len = 0)
        let eval_different = [555, 666, 777];
        let mut best_idx = None;
        let mut best_len = 0;
        for (idx, cp) in checkpoints.iter().enumerate() {
            let mlen = cp
                .tokens
                .iter()
                .zip(eval_different.iter())
                .take_while(|(a, b)| a == b)
                .count();
            if mlen == cp.tokens.len() && mlen < eval_different.len() && mlen > best_len {
                best_len = mlen;
                best_idx = Some(idx);
            }
        }
        assert_eq!(best_idx, None);
        assert_eq!(best_len, 0);
    }
}

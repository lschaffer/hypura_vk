use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use crate::compute::inference::{
    auto_prefill_batch, compute_gpu_budget, gpu_layers_from_placement, load_model,
    moe_cpu_experts_layout, moe_prefill_offload_reserve, MOE_CPU_EXPERTS_MAX_THREADS,
    op_offload_compute_reserve, should_op_offload_partial, InferenceConfig, LoadedModel,
    PARTIAL_OFFLOAD_UBATCH,
};
use crate::model::gguf::GgufFile;
use crate::profiler;
use crate::scheduler::types::StorageTier;
use crate::server::ollama_types::GgufInfo;
use crate::server::profiles::{ModelProfile, ModelProfileStore};
use crate::server::registry::{ModelRegistry, RegisteredModel};

pub struct ActiveModel {
    pub name: String,
    pub path: PathBuf,
    pub loaded: Arc<std::sync::Mutex<LoadedModel>>,
    pub gguf_info: GgufInfo,
    pub context_size: u32,
    pub last_used: Instant,
    pub entry: RegisteredModel,
    pub n_gpu_layers: i32,
    pub gpu_bytes: u64,
    pub ram_bytes: u64,
    pub nvme_bytes: u64,
    pub inference_mode: String,
    /// Prefill batch in use and where it came from ("profile", "server", "env", "auto").
    pub n_batch: u32,
    pub batch_source: &'static str,
}

pub struct ModelManager {
    pub registry: ModelRegistry,
    pub active_model: Option<ActiveModel>,
    pub default_context: u32,
    pub default_kv_quant: Option<crate::scheduler::types::KvQuantization>,
    /// Server-wide prefill batch (`None` = auto-detect per model and GPU).
    pub default_batch: Option<u32>,
    pub profiles: ModelProfileStore,
    pub last_gen_tok_per_sec: f64,
    pub last_prefill_tok_per_sec: f64,
}

impl ModelManager {
    pub fn new(
        registry: ModelRegistry,
        default_context: u32,
        initial_model_path: Option<&str>,
        default_kv_quant: Option<crate::scheduler::types::KvQuantization>,
        default_batch: Option<u32>,
    ) -> anyhow::Result<Self> {
        let mut manager = Self {
            registry,
            active_model: None,
            default_context,
            default_kv_quant,
            default_batch,
            profiles: ModelProfileStore::load(),
            last_gen_tok_per_sec: 0.0,
            last_prefill_tok_per_sec: 0.0,
        };

        if let Some(initial_name_or_path) = initial_model_path {
            manager.get_or_load(initial_name_or_path, Some(default_context))?;
        }

        Ok(manager)
    }

    /// Load or reuse an active model based on request model name and context size.
    /// If an active model is loaded but requested context exceeds its loaded capacity,
    /// dynamically reloads the model with adapted layer offloading to fit GPU memory.
    pub fn get_or_load(
        &mut self,
        requested_name: &str,
        requested_ctx: Option<u32>,
    ) -> anyhow::Result<(Arc<std::sync::Mutex<LoadedModel>>, String, GgufInfo)> {
        // 1. Check if an active model matches requested_name
        let active_match = self
            .active_model
            .as_ref()
            .map(|active| {
                let a_lower = active.name.to_lowercase();
                let r_lower = requested_name.to_lowercase();
                a_lower == r_lower
                    || requested_name.is_empty()
                    || a_lower.starts_with(&r_lower)
                    || r_lower.starts_with(&a_lower)
                    || active.path == std::path::Path::new(requested_name)
            })
            .unwrap_or(false);

        if active_match {
            let active = self.active_model.as_mut().unwrap();
            let max_model_ctx = if active.entry.metadata.context_length > 0 {
                active.entry.metadata.context_length
            } else {
                131072
            };

            // Desired context: prefer explicit request, then model profile, then server default;
            // always clamp to the model's native maximum context length.
            let profile_ctx = self
                .profiles
                .resolve(&active.name)
                .and_then(|p| p.context_size);
            let needed_ctx = requested_ctx
                .or(profile_ctx)
                .unwrap_or(self.default_context)
                .min(max_model_ctx);

            // If current model context capacity already covers the needed context, reuse it directly
            if active.context_size >= needed_ctx {
                active.last_used = Instant::now();
                return Ok((
                    active.loaded.clone(),
                    active.name.clone(),
                    active.gguf_info.clone(),
                ));
            }

            // Otherwise, we need to adapt layer placement to the larger context!
            tracing::info!(
                "Adapting active model '{}' context capacity: current {} -> requested {} (recalculating GPU layer offload)",
                active.name,
                active.context_size,
                needed_ctx
            );
            let entry = active.entry.clone();
            return self.load_model_entry(&entry, needed_ctx);
        }

        // 2. Resolve model path from registry or direct path
        let resolved = if let Some(reg_model) = self.registry.resolve_model(requested_name) {
            reg_model.clone()
        } else if Path::new(requested_name).exists() {
            // Direct file path fallback
            let p = Path::new(requested_name);
            let file_size = std::fs::metadata(p).map(|m| m.len()).unwrap_or(0);
            let gguf = GgufFile::open(p)?;
            let metadata = crate::model::metadata::ModelMetadata::from_gguf(&gguf)?;
            RegisteredModel {
                name: p
                    .file_stem()
                    .map(|s| s.to_string_lossy().to_string())
                    .unwrap_or_else(|| "model".into()),
                path: p.to_path_buf(),
                source: "Direct".into(),
                size: file_size,
                metadata,
            }
        } else {
            anyhow::bail!(
                "Model '{}' not found. Run 'hypura list' to see available models.",
                requested_name
            );
        };

        let max_model_ctx = if resolved.metadata.context_length > 0 {
            resolved.metadata.context_length
        } else {
            131072
        };
        let profile_ctx = self
            .profiles
            .resolve(&resolved.name)
            .and_then(|p| p.context_size);
        let target_context = requested_ctx
            .or(profile_ctx)
            .unwrap_or(self.default_context)
            .min(max_model_ctx);

        // 3. Unload old model and load the requested model
        self.load_model_entry(&resolved, target_context)
    }

    /// Load a model from a RegisteredModel entry
    fn load_model_entry(
        &mut self,
        model_entry: &RegisteredModel,
        context_size: u32,
    ) -> anyhow::Result<(Arc<std::sync::Mutex<LoadedModel>>, String, GgufInfo)> {
        // Drop current model first to reclaim GPU memory
        self.active_model = None;

        tracing::info!(
            "Loading model '{}' ({}) with context {}...",
            model_entry.name,
            model_entry.path.display(),
            context_size
        );

        let gguf = GgufFile::open(&model_entry.path)?;
        let hardware = match profiler::load_cached_profile()? {
            Some(p) if !profiler::is_profile_stale(&p) => p,
            _ => {
                let p = profiler::run_full_profile()?;
                let _ = profiler::save_profile(&p);
                p
            }
        };

        let profile_kv = self
            .profiles
            .resolve(&model_entry.name)
            .and_then(|p| p.parsed_kv_quant());
        let effective_kv_quant = profile_kv.or(self.default_kv_quant);

        let plan = crate::scheduler::placement::compute_placement_with_context_and_kv_quant(
            &gguf,
            &hardware,
            context_size,
            effective_kv_quant,
        )?;
        let mut gpu_bytes = 0u64;
        let mut ram_bytes = 0u64;
        let mut nvme_bytes = 0u64;
        for t in &gguf.tensors {
            match plan.tier_assignments.get(&t.name) {
                Some(StorageTier::Gpu) | None => gpu_bytes += t.size_bytes,
                Some(StorageTier::Ram) => ram_bytes += t.size_bytes,
                Some(StorageTier::Nvme) => nvme_bytes += t.size_bytes,
            }
        }
        let inference_mode = format!("{:?}", plan.inference_mode);

        let mut gpu_budget = compute_gpu_budget(&hardware, &model_entry.metadata, context_size);
        // Experimental, opt-in (`HYPURA_OP_OFFLOAD=1`): prefill GPU offload for models
        // that don't fit in VRAM. llama.cpp's `op_offload` is fixed per context, so it
        // also applies to decode, where Vulkan offloads ops over the host KV cache every
        // token. RX 550X + Gemma 4 12B: prefill 4.7 -> 9.7 tok/s, decode 0.37 -> 0.03
        // tok/s. Needs a per-batch toggle in llama.cpp before it can be on by default.
        // NVMe-tiered models stream weights through the eval callback; never offload.
        let op_offload_partial = nvme_bytes == 0
            && gguf.total_tensor_bytes() > gpu_budget
            && std::env::var("HYPURA_OP_OFFLOAD").as_deref() == Ok("1")
            && should_op_offload_partial(&hardware, &model_entry.metadata);
        if op_offload_partial {
            // Prefill speed matters more than a few resident layers: on a small card
            // the op_offload compute buffer may leave no room for layers at all.
            let reserve =
                op_offload_compute_reserve(&gguf, &model_entry.metadata, PARTIAL_OFFLOAD_UBATCH);
            gpu_budget = gpu_budget.saturating_sub(reserve);
            tracing::info!(
                "Prefill op_offload enabled: reserving {:.2} GiB VRAM for its compute buffer ({:.2} GiB left for layers)",
                reserve as f64 / (1u64 << 30) as f64,
                gpu_budget as f64 / (1u64 << 30) as f64
            );
        }
        let mut moe_layout = (nvme_bytes == 0 && !op_offload_partial)
            .then(|| {
                moe_cpu_experts_layout(&gguf, &model_entry.metadata, &hardware, gpu_budget)
            })
            .flatten();
        // Prefill streams the RAM experts to the GPU in large micro-batches
        // (llama.cpp `op_offload`). Mistral 5 Nano 95B-A7B on an RTX 5090, CUDA:
        // prefill 334 -> 1,732 tok/s at ubatch 2048, decode 38 -> 36 tok/s. Vulkan
        // offloads decode ops too (prefill 291 -> 780, decode 27.9 -> 17.8), so
        // there it is opt-in. Its compute buffer needs VRAM (ubatch 4096 ran out
        // of memory), so the expert split is recomputed with that reserve.
        // `HYPURA_OP_OFFLOAD=1` / `0` forces it on / off.
        let moe_gpu_prefill = match std::env::var("HYPURA_OP_OFFLOAD").as_deref() {
            Ok("1") => true,
            Ok("0") => false,
            _ => crate::profiler::gpu::is_cuda_build(),
        };
        let moe_prefill_ubatch = (moe_layout.is_some() && moe_gpu_prefill)
            .then(|| auto_prefill_batch(&hardware, context_size, true));
        if let Some(ubatch) = moe_prefill_ubatch {
            let reserve = moe_prefill_offload_reserve(&gguf, ubatch);
            moe_layout = moe_cpu_experts_layout(
                &gguf,
                &model_entry.metadata,
                &hardware,
                gpu_budget.saturating_sub(reserve),
            )
            .or(moe_layout);
        }
        let n_gpu_layers = match &moe_layout {
            Some(layout) => {
                tracing::info!(
                    "MoE layout: all layers on GPU, routed experts of the first {} layers in RAM{}",
                    layout.cpu_layers,
                    moe_prefill_ubatch.map_or(String::new(), |u| format!(
                        "; prefill on GPU (ubatch {u})"
                    ))
                );
                layout.n_gpu_layers
            }
            None => gpu_layers_from_placement(&plan, &gguf, gpu_budget),
        };

        let mut config = InferenceConfig {
            n_ctx: context_size,
            op_offload_partial,
            ..InferenceConfig::default()
        };
        if let Some(layout) = moe_layout {
            // Each token hands over GPU -> CPU -> GPU once per RAM-expert layer, and
            // every hand-over is a barrier across all CPU threads. 125B-A6B on a
            // 48-core VM: 48 threads 4.3, 24: 9.5, 12: 15.9, 8: 20.6 tok/s.
            if std::env::var_os("HYPURA_THREADS").is_none() {
                config.n_threads = config.n_threads.min(MOE_CPU_EXPERTS_MAX_THREADS);
            }
            config.cpu_tensor_override = Some(layout.override_regex);
            config.op_offload_partial = moe_prefill_ubatch.is_some();
        }

        let log_mark = crate::telemetry::logbuf::next_seq();
        let mut loaded = load_model(&model_entry.path, &config, n_gpu_layers, &plan, &gguf)?;

        // Prefill batch: model profile > server setting > HYPURA_BATCH > auto
        // (GPU size, context length and whether the model is fully on the GPU).
        let profile_batch = self
            .profiles
            .resolve(&model_entry.name)
            .and_then(|p| p.batch);
        let env_batch = std::env::var("HYPURA_BATCH")
            .ok()
            .and_then(|v| v.trim().parse::<u32>().ok())
            .filter(|&v| v > 0);
        let (n_batch, batch_source) = match (profile_batch, self.default_batch, env_batch) {
            (Some(b), _, _) => (b, "profile"),
            (None, Some(b), _) => (b, "server"),
            (None, None, Some(b)) => (b, "env"),
            (None, None, None) => (
                moe_prefill_ubatch.unwrap_or_else(|| {
                    auto_prefill_batch(&hardware, context_size, loaded.all_layers_on_gpu)
                }),
                "auto",
            ),
        };
        let n_batch = n_batch.clamp(32, 8192);
        loaded.config.n_batch = n_batch;
        // The MoE GPU-prefill micro-batch never exceeds what its VRAM reserve covers.
        loaded.config.n_ubatch = match moe_prefill_ubatch {
            Some(ubatch) => Some(n_batch.min(ubatch)),
            None => loaded.all_layers_on_gpu.then_some(n_batch),
        };
        tracing::info!(
            "Prefill batch {n_batch} ({batch_source}; ctx {context_size}, {})",
            if loaded.all_layers_on_gpu {
                "fully on GPU"
            } else if moe_prefill_ubatch.is_some() {
                "RAM experts streamed to GPU for prefill"
            } else {
                "partial offload, ubatch capped"
            }
        );
        // Report where llama.cpp actually put the weights (e.g. Qwen 4's per-layer
        // embedding tables stay in host memory even when the plan says GPU).
        if let Some((gpu, ram, nvme)) = crate::telemetry::logbuf::model_buffer_tiers_since(log_mark)
        {
            gpu_bytes = gpu;
            ram_bytes = ram;
            nvme_bytes = nvme;
        }
        let gguf_info = model_entry.to_gguf_info();
        let loaded_arc = Arc::new(std::sync::Mutex::new(loaded));

        self.active_model = Some(ActiveModel {
            name: model_entry.name.clone(),
            path: model_entry.path.clone(),
            loaded: loaded_arc.clone(),
            gguf_info: gguf_info.clone(),
            context_size,
            last_used: Instant::now(),
            entry: model_entry.clone(),
            n_gpu_layers,
            gpu_bytes,
            ram_bytes,
            nvme_bytes,
            inference_mode,
            n_batch,
            batch_source,
        });

        tracing::info!(
            "Model '{}' loaded successfully ({} layers offloaded to GPU)",
            model_entry.name,
            n_gpu_layers
        );

        Ok((loaded_arc, model_entry.name.clone(), gguf_info))
    }

    /// Load a model directly by file path
    #[allow(dead_code)]
    fn load_model_by_path(
        &mut self,
        path: &Path,
        context_size: u32,
    ) -> anyhow::Result<(Arc<std::sync::Mutex<LoadedModel>>, String, GgufInfo)> {
        let file_size = std::fs::metadata(path).map(|m| m.len()).unwrap_or(0);
        let gguf = GgufFile::open(path)?;
        let metadata = crate::model::metadata::ModelMetadata::from_gguf(&gguf)?;
        let name = path
            .file_stem()
            .map(|s| s.to_string_lossy().to_string())
            .unwrap_or_else(|| "model".into());

        let entry = RegisteredModel {
            name,
            path: path.to_path_buf(),
            source: "Direct".into(),
            size: file_size,
            metadata,
        };

        self.load_model_entry(&entry, context_size)
    }

    /// Immediately unload the active model if no request is currently running.
    pub fn unload_active(&mut self) -> Result<bool, &'static str> {
        let Some(ref active) = self.active_model else {
            return Ok(false);
        };
        let is_busy = Arc::strong_count(&active.loaded) > 1 || active.loaded.try_lock().is_err();
        if is_busy {
            return Err("Model is currently busy serving a request");
        }
        tracing::info!("Unloading active model '{}' on user request", active.name);
        self.active_model = None;
        Ok(true)
    }

    pub fn profile_for(&self, model_name: &str) -> Option<ModelProfile> {
        self.profiles.resolve(model_name).cloned()
    }

    pub fn record_perf(&mut self, gen_tps: f64, prefill_tps: f64) {
        if gen_tps > 0.0 {
            self.last_gen_tok_per_sec = gen_tps;
        }
        if prefill_tps > 0.0 {
            self.last_prefill_tok_per_sec = prefill_tps;
        }
    }

    /// Check if the active model has been idle for longer than `idle_timeout` and unload it if so.
    /// Returns true if a model was unloaded.
    pub fn maybe_unload_idle(&mut self, idle_timeout: std::time::Duration) -> bool {
        if let Some(ref mut active) = self.active_model {
            // Ensure we never unload a model while a request is in flight:
            // 1. Arc::strong_count(&active.loaded) > 1 means an active route handler currently holds a reference.
            // 2. active.loaded.try_lock().is_err() means a thread is actively executing inference inside the lock.
            let is_busy =
                Arc::strong_count(&active.loaded) > 1 || active.loaded.try_lock().is_err();
            if is_busy {
                active.last_used = Instant::now();
                return false;
            }

            if active.last_used.elapsed() >= idle_timeout {
                tracing::info!(
                    "Active model '{}' has been idle for {:.1}s (timeout: {:.1}s); unloading to reclaim unified memory",
                    active.name,
                    active.last_used.elapsed().as_secs_f64(),
                    idle_timeout.as_secs_f64()
                );
                self.active_model = None;
                return true;
            }
        }
        false
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_maybe_unload_idle_timeout() {
        let registry = ModelRegistry::new(None, None);
        let mut manager = ModelManager {
            registry,
            active_model: None,
            default_context: 2048,
            default_kv_quant: None,
            default_batch: None,
            profiles: ModelProfileStore::default(),
            last_gen_tok_per_sec: 0.0,
            last_prefill_tok_per_sec: 0.0,
        };

        // No model loaded -> returns false
        assert!(!manager.maybe_unload_idle(std::time::Duration::from_secs(60)));
    }

    #[test]
    fn test_unload_and_perf_without_model() {
        let mut manager = ModelManager {
            registry: ModelRegistry::new(None, None),
            active_model: None,
            default_context: 2048,
            default_kv_quant: None,
            default_batch: None,
            profiles: ModelProfileStore::default(),
            last_gen_tok_per_sec: 0.0,
            last_prefill_tok_per_sec: 0.0,
        };

        // Nothing loaded -> nothing to unload, not an error.
        assert_eq!(manager.unload_active(), Ok(false));

        // Zero readings never overwrite the last real measurement.
        manager.record_perf(12.5, 300.0);
        manager.record_perf(0.0, 0.0);
        assert_eq!(manager.last_gen_tok_per_sec, 12.5);
        assert_eq!(manager.last_prefill_tok_per_sec, 300.0);
    }
}

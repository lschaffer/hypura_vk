use serde::{Deserialize, Serialize};

use crate::model::gguf::{GgufFile, GgufValue};

/// Unified model metadata extracted from any supported format.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelMetadata {
    pub architecture: String,
    pub parameter_count: u64,
    pub context_length: u32,
    pub embedding_dim: u32,
    pub num_layers: u32,
    pub num_heads: u32,
    pub num_kv_heads: u32,
    pub vocab_size: u32,
    pub quantization: Option<String>,
    pub is_moe: bool,
    pub num_experts: Option<u32>,
    pub num_experts_used: Option<u32>,
    /// Per-token KV footprint split into full-attention and sliding-window
    /// layers. `None` when the model has no sliding-window attention (or the
    /// pattern can't be determined), in which case callers fall back to the
    /// uniform `layers * kv_heads * head_dim` estimate.
    #[serde(default)]
    pub kv_layout: Option<KvLayout>,
    /// Hybrid recurrent / linear-attention model (only every Nth layer keeps a KV
    /// cache), detected from GGUF keys such as `full_attention_interval`,
    /// `attention.recurrent_layers` or `ssm.*` (Qwen 3.5/3.8/4, Mamba hybrids).
    #[serde(default)]
    pub linear_attn_hybrid: bool,
}

/// Architectures known to be hybrid recurrent / linear-attention models, for
/// GGUFs that lack the metadata keys used by the detection in `from_gguf`.
pub fn is_linear_attn_hybrid_arch(architecture: &str) -> bool {
    let arch_lower = architecture.to_lowercase();
    arch_lower.contains("qwen35")
        || arch_lower.contains("qwen3next")
        || arch_lower.contains("qwen4")
        || arch_lower.contains("nemotron_h")
        || arch_lower.contains("falcon-h1")
        || arch_lower.contains("granitehybrid")
        || arch_lower.contains("plamo2")
        || arch_lower.contains("delta")
        || arch_lower.contains("mamba")
        || arch_lower.contains("rwkv")
        || arch_lower.contains("jamba")
}

/// F16 KV bytes per context token, split by attention type.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct KvLayout {
    pub full_bytes_per_token: u64,
    pub swa_bytes_per_token: u64,
    pub sliding_window: u32,
}

impl KvLayout {
    /// F16 KV cache bytes at `context_length`. llama.cpp sizes the SWA cache at
    /// `n_swa + n_ubatch` cells; 512 covers the largest ubatch Hypura uses.
    pub fn kv_bytes(&self, context_length: u32) -> u64 {
        let swa_cells = context_length.min(self.sliding_window.saturating_add(512)) as u64;
        self.full_bytes_per_token * context_length as u64 + self.swa_bytes_per_token * swa_cells
    }
}

impl ModelMetadata {
    /// Hybrid recurrent / linear-attention model (metadata or known architecture).
    pub fn is_linear_attn_hybrid(&self) -> bool {
        self.linear_attn_hybrid || is_linear_attn_hybrid_arch(&self.architecture)
    }

    /// F16 KV cache bytes for `context_length` tokens across all layers.
    pub fn kv_bytes_f16(&self, context_length: u32) -> u64 {
        if let Some(layout) = self.kv_layout {
            return layout.kv_bytes(context_length);
        }
        if self.num_heads == 0 || self.embedding_dim == 0 {
            return 0;
        }
        let head_dim = self.embedding_dim as u64 / self.num_heads as u64;
        // 2 (key+value) * layers * kv_heads * head_dim * 2 (FP16 bytes) * context
        2 * self.num_layers as u64 * self.num_kv_heads as u64 * head_dim * 2 * context_length as u64
    }

    /// Extract metadata from a parsed GGUF file.
    pub fn from_gguf(gguf: &GgufFile) -> anyhow::Result<Self> {
        let arch = gguf
            .get_string("general.architecture")
            .unwrap_or("unknown")
            .to_string();

        let num_layers = gguf
            .get_u32(&format!("{arch}.block_count"))
            .or_else(|| gguf.get_u32("block_count"))
            .unwrap_or(0);

        let embedding_dim = gguf
            .get_u32(&format!("{arch}.embedding_length"))
            .or_else(|| gguf.get_u32("embedding_length"))
            .unwrap_or(0);

        let num_heads = gguf
            .get_u32(&format!("{arch}.attention.head_count"))
            .or_else(|| gguf.get_u32("attention.head_count"))
            .unwrap_or(0);

        // Some architectures (e.g. gemma4) encode `attention.head_count_kv` as a
        // per-layer array instead of a scalar — different layers can have
        // different KV head counts (mixed full / sliding-window attention).
        // Fall back to the array case and take the maximum so KV cache
        // reservation stays conservative (over-reserves rather than under).
        let num_kv_heads = gguf
            .get_u32(&format!("{arch}.attention.head_count_kv"))
            .or_else(|| gguf.get_u32("attention.head_count_kv"))
            .or_else(|| {
                gguf.get_u32_array("attention.head_count_kv")
                    .and_then(|arr| arr.into_iter().max())
            })
            .unwrap_or(num_heads);

        let vocab_size = gguf
            .get_u32(&format!("{arch}.vocab_size"))
            .or_else(|| gguf.get_u32("vocab_size"))
            .unwrap_or(0);

        let context_length = gguf
            .get_u32(&format!("{arch}.context_length"))
            .or_else(|| gguf.get_u32("context_length"))
            .unwrap_or(0);

        let num_experts = gguf
            .get_u32(&format!("{arch}.expert_count"))
            .or_else(|| gguf.get_u32("expert_count"));

        let num_experts_used = gguf
            .get_u32(&format!("{arch}.expert_used_count"))
            .or_else(|| gguf.get_u32("expert_used_count"));

        let is_moe = num_experts.is_some_and(|n| n > 1);

        // Determine quantization from the dominant tensor type
        let quantization = detect_quantization(gguf);

        // Estimate parameter count from tensor sizes and quantization
        let parameter_count = estimate_parameters(gguf);

        let kv_layout = detect_kv_layout(gguf, &arch, num_layers, num_heads, embedding_dim);

        let linear_attn_hybrid = [
            "full_attention_interval",
            "attention.recurrent_layers",
            "ssm.state_size",
            "ssm.inner_size",
        ]
        .iter()
        .any(|k| gguf.get_metadata(&format!("{arch}.{k}")).is_some());

        Ok(Self {
            architecture: arch,
            parameter_count,
            context_length,
            embedding_dim,
            num_layers,
            num_heads,
            num_kv_heads,
            vocab_size,
            quantization,
            is_moe,
            num_experts,
            num_experts_used,
            kv_layout,
            linear_attn_hybrid,
        })
    }
}

/// Derive the sliding-window KV layout from GGUF metadata (Gemma 3/4 style
/// interleaved local/global attention). Returns `None` for models without SWA.
fn detect_kv_layout(
    gguf: &GgufFile,
    arch: &str,
    num_layers: u32,
    num_heads: u32,
    embedding_dim: u32,
) -> Option<KvLayout> {
    let sliding_window = gguf
        .get_u32(&format!("{arch}.attention.sliding_window"))
        .filter(|&w| w > 0)?;
    if num_layers == 0 || num_heads == 0 {
        return None;
    }
    let n = num_layers as usize;

    // Which layers use the sliding window: explicit bool array (Gemma 4), an
    // integer period where every Nth layer is global, or Gemma 3's fixed 6.
    let pattern_key = format!("{arch}.attention.sliding_window_pattern");
    let is_swa: Vec<bool> = match gguf.get_metadata(&pattern_key) {
        Some(GgufValue::Array(items)) => items
            .iter()
            .map(|v| match v {
                GgufValue::Bool(b) => Some(*b),
                other => other.as_u32().map(|x| x != 0),
            })
            .collect::<Option<Vec<_>>>()?,
        Some(v) => {
            let period = v.as_u32().filter(|&p| p > 0)? as usize;
            (0..n).map(|il| (il + 1) % period != 0).collect()
        }
        None if arch == "gemma3" => (0..n).map(|il| (il + 1) % 6 != 0).collect(),
        None => return None,
    };
    if is_swa.len() != n {
        return None;
    }

    let kv_heads_key = format!("{arch}.attention.head_count_kv");
    let kv_heads: Vec<u64> = match gguf.get_u32(&kv_heads_key) {
        Some(h) => vec![h as u64; n],
        None => gguf
            .get_u32_array(&kv_heads_key)
            .filter(|a| a.len() == n)
            .map(|a| a.into_iter().map(u64::from).collect())
            .unwrap_or_else(|| vec![num_heads as u64; n]),
    };

    let default_head = (embedding_dim / num_heads) as u64;
    let key = |k: &str| {
        gguf.get_u32(&format!("{arch}.attention.{k}"))
            .map(u64::from)
    };
    let k_full = key("key_length").unwrap_or(default_head);
    let v_full = key("value_length").unwrap_or(k_full);
    let k_swa = key("key_length_swa").unwrap_or(k_full);
    let v_swa = key("value_length_swa").unwrap_or(v_full);

    let mut layout = KvLayout {
        full_bytes_per_token: 0,
        swa_bytes_per_token: 0,
        sliding_window,
    };
    for (il, &swa) in is_swa.iter().enumerate() {
        // F16: 2 bytes per element.
        if swa {
            layout.swa_bytes_per_token += kv_heads[il] * (k_swa + v_swa) * 2;
        } else {
            layout.full_bytes_per_token += kv_heads[il] * (k_full + v_full) * 2;
        }
    }
    Some(layout)
}

fn detect_quantization(gguf: &GgufFile) -> Option<String> {
    // Find the most common tensor dtype (excluding small tensors like norms)
    let mut type_counts = std::collections::HashMap::new();
    for t in &gguf.tensors {
        if t.size_bytes > 1024 * 1024 {
            // Only consider tensors > 1MB
            *type_counts.entry(format!("{:?}", t.dtype)).or_insert(0u32) += 1;
        }
    }
    type_counts
        .into_iter()
        .max_by_key(|(_, count)| *count)
        .map(|(dtype, _)| dtype)
}

fn estimate_parameters(gguf: &GgufFile) -> u64 {
    // Sum up total elements across all tensors
    gguf.tensors
        .iter()
        .map(|t| t.dimensions.iter().product::<u64>())
        .sum()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn swa_layout_caps_sliding_layers_at_window() {
        // Gemma 4 12B shape: 8 global + 40 sliding-window layers.
        let layout = KvLayout {
            full_bytes_per_token: 8 * (512 + 512) * 2,
            swa_bytes_per_token: 40 * 8 * (256 + 256) * 2,
            sliding_window: 1024,
        };
        let at_8k = layout.kv_bytes(8192);
        // 128 MiB global + 320 KiB/token * 1536 SWA cells = 608 MiB.
        assert_eq!(at_8k, 128 * (1 << 20) + 480 * (1 << 20));
        // SWA part stops growing past the window; only global layers scale.
        assert_eq!(layout.kv_bytes(16384) - at_8k, 128 * (1 << 20));
        // Short contexts don't reserve the full window.
        assert_eq!(layout.kv_bytes(512), 512 * (16384 + 327680));
    }
}

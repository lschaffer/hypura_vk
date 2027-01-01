use std::collections::HashMap;
use std::path::PathBuf;

use serde::{Deserialize, Serialize};

use crate::scheduler::types::KvQuantization;

/// Per-model configuration defaults persisted in `~/.hypura/profiles.json`.
#[derive(Debug, Clone, Serialize, Deserialize, Default, PartialEq)]
pub struct ModelProfile {
    /// Preferred context size (e.g. `16384`, `32768`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub context_size: Option<u32>,
    /// Preferred KV cache quantization (`"auto"`, `"f16"`, `"q8_0"`, `"q4_0"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kv_quant: Option<String>,
    /// Preferred reasoning effort (`"off"`, `"low"`, `"medium"`, `"high"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning_effort: Option<String>,
    /// Optional explicit multimodal projector GGUF path (`mmproj-*.gguf`).
    /// Stored for API compatibility with upstream; this fork has no vision
    /// support yet, so it is not used at load time.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mmproj_path: Option<String>,
    /// Sampling defaults for this model (used when the request doesn't set
    /// them), e.g. the model's official values from its Ollama/HF card.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub temperature: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub top_p: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub top_k: Option<i32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_p: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub presence_penalty: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub frequency_penalty: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub repeat_penalty: Option<f32>,
    /// Prefill batch size for this model (`None` = server setting / auto).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub batch: Option<u32>,
}

impl ModelProfile {
    pub fn parsed_kv_quant(&self) -> Option<KvQuantization> {
        match self
            .kv_quant
            .as_deref()
            .map(|s| s.to_ascii_lowercase())
            .as_deref()
        {
            Some("f16") => Some(KvQuantization::F16),
            Some("q8_0") | Some("q8") => Some(KvQuantization::Q8_0),
            Some("q4_0") | Some("q4") => Some(KvQuantization::Q4_0),
            _ => None,
        }
    }

    pub fn is_empty(&self) -> bool {
        self.context_size.is_none()
            && self
                .kv_quant
                .as_deref()
                .is_none_or(|s| s.is_empty() || s.eq_ignore_ascii_case("auto"))
            && self
                .reasoning_effort
                .as_deref()
                .is_none_or(|s| s.is_empty() || s.eq_ignore_ascii_case("default"))
            && self.mmproj_path.as_deref().is_none_or(|s| s.is_empty())
            && self.temperature.is_none()
            && self.top_p.is_none()
            && self.top_k.is_none()
            && self.min_p.is_none()
            && self.presence_penalty.is_none()
            && self.frequency_penalty.is_none()
            && self.repeat_penalty.is_none()
            && self.batch.is_none()
    }

    /// Apply this profile's sampling defaults to `s` (request values override
    /// them afterwards).
    pub fn apply_sampling_defaults(&self, s: &mut crate::compute::ffi::SamplingParams) {
        if let Some(v) = self.temperature {
            s.temperature = v;
        }
        if let Some(v) = self.top_p {
            s.top_p = v;
        }
        if let Some(v) = self.top_k {
            s.top_k = v;
        }
        if let Some(v) = self.min_p {
            s.min_p = v;
        }
        if let Some(v) = self.presence_penalty {
            s.presence_penalty = v;
        }
        if let Some(v) = self.frequency_penalty {
            s.frequency_penalty = v;
        }
        if let Some(v) = self.repeat_penalty {
            s.repeat_penalty = v;
        }
    }
}

/// Manages per-model profiles on disk at `~/.hypura/profiles.json`.
#[derive(Debug, Clone, Default)]
pub struct ModelProfileStore {
    path: PathBuf,
    profiles: HashMap<String, ModelProfile>,
}

impl ModelProfileStore {
    pub fn default_path() -> PathBuf {
        std::env::var_os("HYPURA_PROFILES_PATH")
            .map(PathBuf::from)
            .unwrap_or_else(|| {
                std::env::var_os("HOME")
                    .or_else(|| std::env::var_os("USERPROFILE"))
                    .map(PathBuf::from)
                    .unwrap_or_else(|| PathBuf::from("."))
                    .join(".hypura")
                    .join("profiles.json")
            })
    }

    pub fn load() -> Self {
        Self::load_from(Self::default_path())
    }

    pub fn load_from(path: PathBuf) -> Self {
        let profiles = std::fs::read_to_string(&path)
            .ok()
            .and_then(|s| serde_json::from_str::<HashMap<String, ModelProfile>>(&s).ok())
            .unwrap_or_default();
        Self { path, profiles }
    }

    pub fn save(&self) -> anyhow::Result<()> {
        if let Some(parent) = self.path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let json = serde_json::to_string_pretty(&self.profiles)?;
        std::fs::write(&self.path, json)?;
        Ok(())
    }

    pub fn all(&self) -> &HashMap<String, ModelProfile> {
        &self.profiles
    }

    /// Look up a profile by exact model name, case-insensitive match, or prefix match.
    /// Among several prefix matches the longest key wins, so the result does not
    /// depend on `HashMap` iteration order.
    pub fn resolve(&self, model_name: &str) -> Option<&ModelProfile> {
        if let Some(p) = self.profiles.get(model_name) {
            return Some(p);
        }
        let needle = model_name.to_ascii_lowercase();
        self.profiles
            .iter()
            .filter(|(k, _)| {
                let kl = k.to_ascii_lowercase();
                needle.starts_with(&kl) || kl.starts_with(&needle)
            })
            .max_by(|(a, _), (b, _)| a.len().cmp(&b.len()).then_with(|| b.cmp(a)))
            .map(|(_, v)| v)
    }

    pub fn upsert(&mut self, model_name: String, profile: ModelProfile) -> anyhow::Result<()> {
        if profile.is_empty() {
            self.profiles.remove(&model_name);
        } else {
            self.profiles.insert(model_name, profile);
        }
        self.save()
    }

    pub fn remove(&mut self, model_name: &str) -> anyhow::Result<bool> {
        let removed = self.profiles.remove(model_name).is_some();
        if removed {
            self.save()?;
        }
        Ok(removed)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_profile_store_roundtrip_and_resolve() {
        let tmp =
            std::env::temp_dir().join(format!("hypura_profiles_test_{}.json", std::process::id()));
        let _ = std::fs::remove_file(&tmp);

        let mut store = ModelProfileStore::load_from(tmp.clone());
        store
            .upsert(
                "qwen4-35b-a3b-q4_k_m".into(),
                ModelProfile {
                    context_size: Some(16384),
                    kv_quant: Some("q8_0".into()),
                    reasoning_effort: Some("low".into()),
                    temperature: Some(1.0),
                    top_k: Some(20),
                    ..Default::default()
                },
            )
            .unwrap();

        let reloaded = ModelProfileStore::load_from(tmp.clone());
        let p = reloaded
            .resolve("Qwen4-35B-A3B-Q4_K_M")
            .expect("expected profile");
        assert_eq!(p.context_size, Some(16384));
        assert_eq!(p.parsed_kv_quant(), Some(KvQuantization::Q8_0));
        assert_eq!(p.reasoning_effort.as_deref(), Some("low"));
        let mut s = crate::compute::ffi::SamplingParams::default();
        p.apply_sampling_defaults(&mut s);
        assert_eq!((s.temperature, s.top_k), (1.0, 20));

        let _ = std::fs::remove_file(&tmp);
    }

    #[test]
    fn test_resolve_prefers_longest_prefix() {
        let mut store = ModelProfileStore::default();
        let ctx = |n| ModelProfile {
            context_size: Some(n),
            ..Default::default()
        };
        store.profiles.insert("qwen".into(), ctx(4096));
        store.profiles.insert("qwen4-35b".into(), ctx(16384));

        assert_eq!(
            store.resolve("qwen4-35b-a3b:q4").unwrap().context_size,
            Some(16384)
        );
        assert_eq!(store.resolve("Qwen2-7b").unwrap().context_size, Some(4096));
        assert!(store.resolve("llama3").is_none());
    }

    #[test]
    fn test_empty_profile_upsert_removes() {
        let tmp = std::env::temp_dir().join(format!(
            "hypura_profiles_empty_test_{}.json",
            std::process::id()
        ));
        let mut store = ModelProfileStore::load_from(tmp.clone());
        store
            .upsert(
                "m".into(),
                ModelProfile {
                    context_size: Some(8192),
                    ..Default::default()
                },
            )
            .unwrap();
        store
            .upsert(
                "m".into(),
                ModelProfile {
                    kv_quant: Some("auto".into()),
                    ..Default::default()
                },
            )
            .unwrap();
        assert!(store.all().is_empty());
        let _ = std::fs::remove_file(&tmp);
    }
}

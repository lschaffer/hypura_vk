pub mod cpu;
pub mod gpu;
pub mod memory;
pub mod storage;
pub mod types;

use std::path::PathBuf;

use chrono::Utc;

use crate::profiler::types::{HardwareProfile, SystemInfo, PROFILE_VERSION};

/// Run the full hardware profiling suite.
pub fn run_full_profile() -> anyhow::Result<HardwareProfile> {
    tracing::info!("Profiling CPU...");
    let cpu = cpu::profile_cpu()?;

    tracing::info!("Profiling GPU...");
    let gpu = gpu::profile_gpu()?;

    tracing::info!("Profiling memory...");
    let memory_profile = memory::profile_memory_with_gpu(gpu.clone())?;

    tracing::info!("Profiling storage...");
    let storage = storage::profile_storage()?;

    let total_cores = crate::platform::sysinfo::total_logical_cores();
    let machine_model = crate::platform::sysinfo::machine_model();

    let system = SystemInfo {
        os: format!("{} {}", std::env::consts::OS, os_version()),
        arch: std::env::consts::ARCH.to_string(),
        machine_model,
        total_cores,
    };

    Ok(HardwareProfile {
        profile_version: PROFILE_VERSION,
        timestamp: Utc::now(),
        system,
        memory: memory_profile,
        gpu,
        storage,
        cpu,
    })
}

/// Returns the path to `~/.hypura/`, creating it if necessary.
pub fn profile_dir() -> anyhow::Result<PathBuf> {
    let dir = dirs_path();
    if !dir.exists() {
        std::fs::create_dir_all(&dir)?;
    }
    Ok(dir)
}

/// Save a hardware profile to `~/.hypura/hardware_profile.json`.
pub fn save_profile(profile: &HardwareProfile) -> anyhow::Result<PathBuf> {
    let dir = profile_dir()?;
    let path = dir.join("hardware_profile.json");
    let json = serde_json::to_string_pretty(profile)?;
    std::fs::write(&path, json)?;
    Ok(path)
}

/// Load a cached hardware profile, if one exists. A profile that no longer
/// parses (schema from an older build) is treated as absent so callers
/// re-profile instead of failing.
pub fn load_cached_profile() -> anyhow::Result<Option<HardwareProfile>> {
    let path = dirs_path().join("hardware_profile.json");
    if !path.exists() {
        return Ok(None);
    }
    let json = std::fs::read_to_string(&path)?;
    match serde_json::from_str::<HardwareProfile>(&json) {
        Ok(profile) => Ok(Some(profile)),
        Err(e) => {
            tracing::warn!(
                "Ignoring unreadable hardware profile {}: {e}",
                path.display()
            );
            Ok(None)
        }
    }
}

/// Returns true if the profile is older than 30 days or was written by a
/// profiler with a different [`PROFILE_VERSION`].
pub fn is_profile_stale(profile: &HardwareProfile) -> bool {
    if profile.profile_version != PROFILE_VERSION {
        return true;
    }
    let age = Utc::now() - profile.timestamp;
    age.num_days() > 30
}

fn dirs_path() -> PathBuf {
    // USERPROFILE is the Windows equivalent of HOME; fall back to temp
    // directories per-OS before giving up.
    let home = std::env::var("HOME")
        .or_else(|_| std::env::var("USERPROFILE"))
        .unwrap_or_else(|_| {
            if cfg!(windows) {
                std::env::temp_dir().display().to_string()
            } else {
                "/tmp".into()
            }
        });
    PathBuf::from(home).join(".hypura")
}

fn os_version() -> String {
    crate::platform::sysinfo::os_version()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_profile_round_trip_and_versioning() {
        let p = HardwareProfile {
            profile_version: PROFILE_VERSION,
            timestamp: Utc::now(),
            system: SystemInfo {
                os: "test".into(),
                arch: "x86_64".into(),
                machine_model: "Unknown".into(),
                total_cores: 8,
            },
            memory: types::MemoryProfile {
                total_bytes: 16 << 30,
                available_bytes: 8 << 30,
                bandwidth_bytes_per_sec: 20_000_000_000,
                is_unified: false,
            },
            gpu: None,
            storage: vec![],
            cpu: types::CpuProfile {
                model_name: "Test CPU".into(),
                cores_performance: 8,
                cores_efficiency: 0,
                has_amx: false,
                has_neon: false,
                has_avx512: false,
                has_avx2: true,
                int8_gflops: 3.0,
            },
        };
        let json = serde_json::to_string(&p).unwrap();
        let back: HardwareProfile = serde_json::from_str(&json).unwrap();
        assert_eq!(back.profile_version, PROFILE_VERSION);
        assert!(!is_profile_stale(&back));

        // Pre-port profiles have no version field -> version 0 -> stale.
        let mut v: serde_json::Value = serde_json::from_str(&json).unwrap();
        v.as_object_mut().unwrap().remove("profile_version");
        let old: HardwareProfile = serde_json::from_value(v).unwrap();
        assert_eq!(old.profile_version, 0);
        assert!(is_profile_stale(&old));
    }
}

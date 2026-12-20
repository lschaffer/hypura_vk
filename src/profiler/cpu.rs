use crate::profiler::types::CpuProfile;
use crate::platform::sysinfo as plat;

pub fn profile_cpu() -> anyhow::Result<CpuProfile> {
    let model_name = plat::cpu_model_name();

    // P/E split is Apple-only; elsewhere all cores count as "performance"
    // and cores_efficiency is 0.
    let total_cores = plat::total_logical_cores();
    let cores_performance = plat::performance_cores().unwrap_or(total_cores);
    let cores_efficiency = plat::efficiency_cores();

    let is_apple_silicon = cfg!(target_arch = "aarch64") && model_name.contains("Apple");

    let int8_gflops = estimate_int8_gflops(&model_name);

    Ok(CpuProfile {
        model_name,
        cores_performance,
        cores_efficiency,
        has_amx: is_apple_silicon,
        has_neon: cfg!(target_arch = "aarch64"),
        has_avx512: x86_feature("avx512f"),
        has_avx2: x86_feature("avx2"),
        int8_gflops,
    })
}

/// Runtime x86 feature probe; always false on non-x86 targets (the
/// `is_x86_feature_detected!` macro does not exist there).
fn x86_feature(name: &str) -> bool {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        match name {
            "avx512f" => std::arch::is_x86_feature_detected!("avx512f"),
            "avx2" => std::arch::is_x86_feature_detected!("avx2"),
            _ => false,
        }
    }
    #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
    {
        let _ = name;
        false
    }
}

fn estimate_int8_gflops(model_name: &str) -> f64 {
    // Ordered specific-first so "M4 Max" matches before "M4"
    let specs: &[(&str, f64)] = &[
        ("M5 Ultra", 44.0),
        ("M5 Max", 22.0),
        ("M5 Pro", 11.0),
        ("M5", 5.5),
        ("M4 Ultra", 40.0),
        ("M4 Max", 20.0),
        ("M4 Pro", 10.0),
        ("M4", 5.0),
        ("M3 Ultra", 32.0),
        ("M3 Max", 16.0),
        ("M3 Pro", 8.0),
        ("M3", 4.0),
        ("M2 Ultra", 24.0),
        ("M2 Max", 12.0),
        ("M2 Pro", 6.0),
        ("M2", 3.0),
        ("M1 Ultra", 20.0),
        ("M1 Max", 10.0),
        ("M1 Pro", 4.0),
        ("M1", 2.0),
    ];

    for (pattern, gflops) in specs {
        if model_name.contains(pattern) {
            return *gflops;
        }
    }

    // x86 fallback: rough per-core INT8 throughput heuristic keyed on brand.
    let has_any = |patterns: &[&str]| patterns.iter().any(|p| model_name.contains(p));
    if has_any(&["AMD", "Ryzen", "EPYC"]) {
        return 4.0;
    }
    if has_any(&["Intel", "Core", "Xeon"]) {
        return 3.0;
    }

    tracing::warn!("Unknown CPU model '{model_name}', using conservative INT8 GFLOPS estimate");
    2.0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_estimate_apple() {
        assert_eq!(estimate_int8_gflops("Apple M2 Pro"), 6.0);
        assert_eq!(estimate_int8_gflops("Apple M2"), 3.0);
        assert_eq!(estimate_int8_gflops("Apple M1 Max"), 10.0);
    }

    #[test]
    fn test_estimate_x86() {
        assert_eq!(estimate_int8_gflops("AMD Ryzen 9 7950X"), 4.0);
        assert_eq!(estimate_int8_gflops("Intel(R) Core(TM) i7-8550U"), 3.0);
        assert_eq!(estimate_int8_gflops("Mystery RISC-V"), 2.0);
    }

    #[test]
    fn test_profile_cpu_sane() {
        let p = profile_cpu().unwrap();
        assert!(!p.model_name.is_empty());
        assert!(p.cores_performance >= 1);
        if cfg!(target_arch = "x86_64") {
            // Any modern x86-64 target the app supports has AVX2.
            assert!(p.has_avx2);
        }
    }
}

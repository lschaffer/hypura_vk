use std::ffi::CStr;

use crate::profiler::types::{GpuBackend, GpuProfile};

struct AppleSiliconSpec {
    pattern: &'static str,
    bandwidth_gb_s: f64,
    fp16_tflops: f64,
}

// Ordered specific-first: "M2 Max" before "M2"
const APPLE_SILICON_SPECS: &[AppleSiliconSpec] = &[
    AppleSiliconSpec { pattern: "M5 Ultra", bandwidth_gb_s: 900.0, fp16_tflops: 40.0 },
    AppleSiliconSpec { pattern: "M5 Max",   bandwidth_gb_s: 600.0, fp16_tflops: 20.0 },
    AppleSiliconSpec { pattern: "M5 Pro",   bandwidth_gb_s: 300.0, fp16_tflops: 10.0 },
    AppleSiliconSpec { pattern: "M5",       bandwidth_gb_s: 120.0, fp16_tflops: 4.5  },
    AppleSiliconSpec { pattern: "M4 Ultra", bandwidth_gb_s: 819.0, fp16_tflops: 36.0 },
    AppleSiliconSpec { pattern: "M4 Max",   bandwidth_gb_s: 546.0, fp16_tflops: 18.0 },
    AppleSiliconSpec { pattern: "M4 Pro",   bandwidth_gb_s: 273.0, fp16_tflops: 9.0  },
    AppleSiliconSpec { pattern: "M4",       bandwidth_gb_s: 120.0, fp16_tflops: 4.0  },
    AppleSiliconSpec { pattern: "M3 Ultra", bandwidth_gb_s: 800.0, fp16_tflops: 28.0 },
    AppleSiliconSpec { pattern: "M3 Max",   bandwidth_gb_s: 400.0, fp16_tflops: 14.0 },
    AppleSiliconSpec { pattern: "M3 Pro",   bandwidth_gb_s: 150.0, fp16_tflops: 7.0  },
    AppleSiliconSpec { pattern: "M3",       bandwidth_gb_s: 100.0, fp16_tflops: 3.5  },
    AppleSiliconSpec { pattern: "M2 Ultra", bandwidth_gb_s: 800.0, fp16_tflops: 27.2 },
    AppleSiliconSpec { pattern: "M2 Max",   bandwidth_gb_s: 400.0, fp16_tflops: 13.6 },
    AppleSiliconSpec { pattern: "M2 Pro",   bandwidth_gb_s: 200.0, fp16_tflops: 6.8  },
    AppleSiliconSpec { pattern: "M2",       bandwidth_gb_s: 100.0, fp16_tflops: 3.6  },
    AppleSiliconSpec { pattern: "M1 Ultra", bandwidth_gb_s: 800.0, fp16_tflops: 20.8 },
    AppleSiliconSpec { pattern: "M1 Max",   bandwidth_gb_s: 400.0, fp16_tflops: 10.4 },
    AppleSiliconSpec { pattern: "M1 Pro",   bandwidth_gb_s: 200.0, fp16_tflops: 5.2  },
    AppleSiliconSpec { pattern: "M1",       bandwidth_gb_s: 68.25, fp16_tflops: 2.6  },
];

pub fn profile_gpu() -> anyhow::Result<Option<GpuProfile>> {
    // Prefer the Vulkan backend when available; fall back to Metal on macOS.
    // The ggml backend registry enumerates whatever backends were compiled in —
    // on the Windows/Linux port that is Vulkan (+ CPU).
    let (backend_kind, name, vram_bytes, is_igpu) = match query_gpu_device() {
        Ok(v) => v,
        Err(e) => {
            tracing::debug!("No GPU detected: {e}");
            return Ok(None);
        }
    };

    tracing::info!(
        "GPU detected: {name} ({backend_kind:?}, {}, {:.1} GiB device memory)",
        if is_igpu { "integrated" } else { "discrete" },
        vram_bytes as f64 / (1024.0 * 1024.0 * 1024.0)
    );

    let (bandwidth, tflops) = estimate_gpu_specs(&name, backend_kind.clone(), is_igpu);

    Ok(Some(GpuProfile {
        name,
        vram_bytes,
        bandwidth_bytes_per_sec: bandwidth,
        fp16_tflops: tflops,
        backend: backend_kind,
        is_integrated: is_igpu,
    }))
}

/// Query the ggml backend registry for the first available accelerator device.
///
/// Tries the Vulkan backend first ("Vulkan" / "GGV" registration names), then
/// falls back to Metal ("MTL" / "Metal"). Returns the backend kind, the device
/// description (GPU name), total device memory, and whether the device is an
/// integrated GPU (device type GGML_BACKEND_DEVICE_TYPE_IGPU).
fn query_gpu_device(
) -> anyhow::Result<(GpuBackend, String, u64, bool)> {
    unsafe {
        hypura_sys::llama_backend_init();
    }

    let result = (|| -> anyhow::Result<(GpuBackend, String, u64, bool)> {
        let reg_count = unsafe { hypura_sys::ggml_backend_reg_count() };
        let mut found: Option<(GpuBackend, hypura_sys::ggml_backend_reg_t)> = None;

        for i in 0..reg_count {
            let r = unsafe { hypura_sys::ggml_backend_reg_get(i) };
            if r.is_null() {
                continue;
            }
            let name_ptr = unsafe { hypura_sys::ggml_backend_reg_name(r) };
            if name_ptr.is_null() {
                continue;
            }
            let name = unsafe { CStr::from_ptr(name_ptr) }.to_string_lossy();
            // Metal registers as "MTL", Vulkan as "Vulkan" (or "GGV" on some builds).
            if name.contains("Vulkan") || name.contains("GGV") {
                found = Some((GpuBackend::Vulkan, r));
                break;
            }
            if name.contains("MTL") || name.contains("Metal") {
                // Keep as fallback; prefer Vulkan if a later reg matches.
                found = found.or(Some((GpuBackend::Metal, r)));
            }
        }

        let (backend_kind, reg) = found.ok_or_else(|| anyhow::anyhow!("No GPU backend found"))?;

        let dev_count = unsafe { hypura_sys::ggml_backend_reg_dev_count(reg) };
        anyhow::ensure!(dev_count > 0, "No devices found for {backend_kind:?} backend");

        // Prefer a real GPU device (skip CPU devices registered under the same
        // backend); remember the first IGPU as a fallback for iGPU-only systems.
        let mut device: hypura_sys::ggml_backend_dev_t = std::ptr::null_mut();
        let mut igpu_device: hypura_sys::ggml_backend_dev_t = std::ptr::null_mut();
        for i in 0..dev_count {
            let d = unsafe { hypura_sys::ggml_backend_reg_dev_get(reg, i) };
            if d.is_null() {
                continue;
            }
            match unsafe { hypura_sys::ggml_backend_dev_type(d) } {
                hypura_sys::ggml_backend_dev_type_GGML_BACKEND_DEVICE_TYPE_GPU => {
                    device = d;
                    break;
                }
                hypura_sys::ggml_backend_dev_type_GGML_BACKEND_DEVICE_TYPE_IGPU => {
                    if igpu_device.is_null() {
                        igpu_device = d;
                    }
                }
                _ => {}
            }
        }
        let is_igpu = device.is_null();
        if device.is_null() {
            device = igpu_device;
        }
        anyhow::ensure!(!device.is_null(), "No GPU/IGPU device found in {backend_kind:?} backend");

        // Get device description (GPU name)
        let desc_ptr = unsafe { hypura_sys::ggml_backend_dev_description(device) };
        let name = if desc_ptr.is_null() {
            format!("Unknown {backend_kind:?} GPU")
        } else {
            unsafe { CStr::from_ptr(desc_ptr) }.to_string_lossy().to_string()
        };

        // Get device memory
        let mut free: usize = 0;
        let mut total: usize = 0;
        unsafe {
            hypura_sys::ggml_backend_dev_memory(device, &mut free, &mut total);
        }

        Ok((backend_kind, name, total as u64, is_igpu))
    })();

    unsafe {
        hypura_sys::llama_backend_free();
    }

    result
}

/// Estimate bandwidth / TFLOPS for a GPU by name. Apple Silicon parts use the
/// exact spec table; known discrete/iGPU vendors use published peak figures;
/// unknown devices get conservative estimates.
fn estimate_gpu_specs(name: &str, backend: GpuBackend, is_igpu: bool) -> (u64, f64) {
    if let Some(spec) = lookup_apple_silicon(name) {
        return ((spec.bandwidth_gb_s * 1e9) as u64, spec.fp16_tflops);
    }

    let lower = name.to_lowercase();

    // Discrete GPUs (fp16 TFLOPS ≈ tensor/FP16 rate, bandwidth = peak bus BW).
    // Estimates are deliberately conservative — most modern parts are faster —
    // so the scheduler may slightly underestimate GPU tier throughput but will
    // not over-commit layers to a slow card.
    if lower.contains("rtx") || lower.contains("geforce") || lower.contains("nvidia") {
        return (500_000_000_000, 40.0);
    }
    if lower.contains("radeon") || lower.contains("amd") {
        // Covers the low-end RX 550X class upward; higher cards only benefit.
        return (100_000_000_000, 2.6);
    }
    if lower.contains("arc") {
        return (500_000_000_000, 30.0);
    }

    // Integrated GPUs — "VRAM" is shared system memory; effective bandwidth is
    // roughly DDR4/LPDDR4x bandwidth, not GPU L2/HBM bandwidth.
    if is_igpu || lower.contains("intel") || lower.contains("iris") || lower.contains("uhd") || lower.contains("vega") {
        return (30_000_000_000, 1.1);
    }

    let _ = backend;
    tracing::warn!("Unknown GPU '{name}', using conservative estimates");
    (68_250_000_000, 2.6)
}



fn lookup_apple_silicon(name: &str) -> Option<&'static AppleSiliconSpec> {
    APPLE_SILICON_SPECS.iter().find(|spec| name.contains(spec.pattern))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_lookup_specificity() {
        let spec = lookup_apple_silicon("Apple M2 Max").unwrap();
        assert_eq!(spec.pattern, "M2 Max");
        assert!((spec.fp16_tflops - 13.6).abs() < 0.01);

        let spec = lookup_apple_silicon("Apple M2").unwrap();
        assert_eq!(spec.pattern, "M2");

        let spec = lookup_apple_silicon("Apple M1 Pro").unwrap();
        assert_eq!(spec.pattern, "M1 Pro");
    }

    #[test]
    fn test_lookup_unknown() {
        assert!(lookup_apple_silicon("NVIDIA RTX 4090").is_none());
    }

    #[test]
    fn test_profile_gpu_returns_some() {
        let gpu = profile_gpu().unwrap();
        // On Apple Silicon and Vulkan-capable Windows/Linux machines we should
        // get a GPU; on headless CI boxes None is acceptable.
        if cfg!(target_arch = "aarch64") || cfg!(target_os = "windows") {
            assert!(gpu.is_some());
            let gpu = gpu.unwrap();
            assert!(!gpu.name.is_empty());
            assert!(gpu.vram_bytes > 0);
        }
    }

    #[test]
    fn test_estimate_apple_silicon_exact() {
        let (bw, tflops) = estimate_gpu_specs("Apple M4 Pro", GpuBackend::Metal, false);
        assert_eq!(bw, 273_000_000_000);
        assert!((tflops - 9.0).abs() < 0.01);
    }

    #[test]
    fn test_estimate_intel_igpu_conservative() {
        let (bw, tflops) = estimate_gpu_specs("Intel(R) Iris(R) Xe Graphics", GpuBackend::Vulkan, true);
        assert_eq!(bw, 30_000_000_000);
        assert!((tflops - 1.1).abs() < 0.01);

        let (bw2, _) = estimate_gpu_specs("Intel(R) UHD Graphics 770", GpuBackend::Vulkan, false);
        assert_eq!(bw2, 30_000_000_000);
    }

    #[test]
    fn test_estimate_discrete_amd_conservative() {
        let (bw, tflops) = estimate_gpu_specs("Radeon (TM) RX 550X", GpuBackend::Vulkan, false);
        assert_eq!(bw, 100_000_000_000);
        assert!((tflops - 2.6).abs() < 0.01);
    }

    #[test]
    fn test_estimate_unknown_fallback() {
        let (bw, tflops) = estimate_gpu_specs("Exotic GPU 9000", GpuBackend::Vulkan, false);
        assert_eq!(bw, 68_250_000_000);
        assert!((tflops - 2.6).abs() < 0.01);
    }
}

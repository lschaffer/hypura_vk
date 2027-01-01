use std::ffi::CStr;

use crate::profiler::types::{GpuBackend, GpuProfile};

pub fn profile_gpu() -> anyhow::Result<Option<GpuProfile>> {
    // The ggml backend registry enumerates whatever backends were compiled in —
    // Vulkan or CUDA (`HYPURA_GPU_BACKEND` at build time), plus CPU.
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

    let (bandwidth, tflops) = estimate_gpu_specs(&name, is_igpu);

    Ok(Some(GpuProfile {
        name,
        vram_bytes,
        bandwidth_bytes_per_sec: bandwidth,
        fp16_tflops: tflops,
        backend: backend_kind,
        is_integrated: is_igpu,
    }))
}

/// Whether this binary was built with the CUDA backend. Unlike `GpuProfile::backend`
/// it never comes from a cached profile (Vulkan and CUDA builds share the cache).
pub fn is_cuda_build() -> bool {
    let reg_count = unsafe { hypura_sys::ggml_backend_reg_count() };
    (0..reg_count).any(|i| {
        let r = unsafe { hypura_sys::ggml_backend_reg_get(i) };
        if r.is_null() {
            return false;
        }
        let name_ptr = unsafe { hypura_sys::ggml_backend_reg_name(r) };
        !name_ptr.is_null() && unsafe { CStr::from_ptr(name_ptr) }.to_string_lossy().contains("CUDA")
    })
}

/// Query the ggml backend registry for the first available accelerator device.
///
/// Looks for the compiled-in GPU backend: Vulkan ("Vulkan" / "GGV") or CUDA.
/// Returns the backend kind, the device
/// description (GPU name), total device memory, and whether the device is an
/// integrated GPU (device type GGML_BACKEND_DEVICE_TYPE_IGPU).
fn query_gpu_device() -> anyhow::Result<(GpuBackend, String, u64, bool)> {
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
            // Vulkan registers as "Vulkan" (or "GGV" on some builds); CUDA as "CUDA".
            if name.contains("Vulkan") || name.contains("GGV") {
                found = Some((GpuBackend::Vulkan, r));
                break;
            }
            if name.contains("CUDA") {
                found = Some((GpuBackend::Cuda, r));
                break;
            }
        }

        let (backend_kind, reg) = found.ok_or_else(|| anyhow::anyhow!("No GPU backend found"))?;

        let dev_count = unsafe { hypura_sys::ggml_backend_reg_dev_count(reg) };
        anyhow::ensure!(
            dev_count > 0,
            "No devices found for {backend_kind:?} backend"
        );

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
                hypura_sys::ggml_backend_dev_type_GGML_BACKEND_DEVICE_TYPE_IGPU
                    if igpu_device.is_null() =>
                {
                    igpu_device = d;
                }
                _ => {}
            }
        }
        let is_igpu = device.is_null();
        if device.is_null() {
            device = igpu_device;
        }
        anyhow::ensure!(
            !device.is_null(),
            "No GPU/IGPU device found in {backend_kind:?} backend"
        );

        // Get device description (GPU name)
        let desc_ptr = unsafe { hypura_sys::ggml_backend_dev_description(device) };
        let name = if desc_ptr.is_null() {
            format!("Unknown {backend_kind:?} GPU")
        } else {
            unsafe { CStr::from_ptr(desc_ptr) }
                .to_string_lossy()
                .to_string()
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

/// Estimate bandwidth / TFLOPS for a GPU by name. Known discrete/iGPU vendors
/// use published peak figures; unknown devices get conservative estimates.
fn estimate_gpu_specs(name: &str, is_igpu: bool) -> (u64, f64) {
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
    if is_igpu
        || lower.contains("intel")
        || lower.contains("iris")
        || lower.contains("uhd")
        || lower.contains("vega")
    {
        return (30_000_000_000, 1.1);
    }

    tracing::warn!("Unknown GPU '{name}', using conservative estimates");
    (68_250_000_000, 2.6)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_profile_gpu_returns_some() {
        let gpu = profile_gpu().unwrap();
        // On Vulkan-capable Windows machines we should get a GPU; on headless
        // CI boxes None is acceptable.
        if cfg!(target_os = "windows") {
            assert!(gpu.is_some());
            let gpu = gpu.unwrap();
            assert!(!gpu.name.is_empty());
            assert!(gpu.vram_bytes > 0);
        }
    }

    #[test]
    fn test_estimate_intel_igpu_conservative() {
        let (bw, tflops) = estimate_gpu_specs("Intel(R) Iris(R) Xe Graphics", true);
        assert_eq!(bw, 30_000_000_000);
        assert!((tflops - 1.1).abs() < 0.01);

        let (bw2, _) = estimate_gpu_specs("Intel(R) UHD Graphics 770", false);
        assert_eq!(bw2, 30_000_000_000);
    }

    #[test]
    fn test_estimate_discrete_amd_conservative() {
        let (bw, tflops) = estimate_gpu_specs("Radeon (TM) RX 550X", false);
        assert_eq!(bw, 100_000_000_000);
        assert!((tflops - 2.6).abs() < 0.01);
    }

    #[test]
    fn test_estimate_unknown_fallback() {
        let (bw, tflops) = estimate_gpu_specs("Exotic GPU 9000", false);
        assert_eq!(bw, 68_250_000_000);
        assert!((tflops - 2.6).abs() < 0.01);
    }
}

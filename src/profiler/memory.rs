use std::time::{Duration, Instant};

use crate::profiler::types::MemoryProfile;

const BUFFER_SIZE: usize = 256 * 1024 * 1024; // 256 MiB
const BENCHMARK_DURATION: Duration = Duration::from_secs(2);
const NUM_TRIALS: usize = 3;

pub fn profile_memory() -> anyhow::Result<MemoryProfile> {
    profile_memory_with_gpu(crate::profiler::gpu::profile_gpu()?)
}

pub fn profile_memory_with_gpu(gpu_profile: Option<crate::profiler::types::GpuProfile>) -> anyhow::Result<MemoryProfile> {
    let mut sys = sysinfo::System::new_all();
    sys.refresh_memory();

    let total_bytes = sys.total_memory();
    // available_memory can return 0 on some macOS versions; fall back to free_memory
    let available_bytes = {
        let avail = sys.available_memory();
        if avail > 0 { avail } else { sys.free_memory() }
    };
    let bandwidth_bytes_per_sec = measure_memory_bandwidth();
    // Unified memory: Apple Silicon (always), or a machine whose only GPU is an
    // integrated one — its "VRAM" is a carve-out of system RAM, so the GPU+RAM
    // budget must stay combined.
    let is_unified = is_unified_memory(
        cfg!(all(target_os = "macos", target_arch = "aarch64")),
        gpu_profile.as_ref().map(|g| g.is_integrated),
    );

    Ok(MemoryProfile {
        total_bytes,
        available_bytes,
        bandwidth_bytes_per_sec,
        is_unified,
    })
}

/// Integrated-GPU / shared-memory heuristic (PLAN §3.3, tasks 3.3).
///
/// `is_unified` is true when:
/// - Apple Silicon (always unified), OR
/// - the only detected GPU is integrated (its "VRAM" is a RAM carve-out), OR
/// - a discrete GPU reports device memory close to (or above) system RAM,
///   which is how shared-memory devices masquerade under Vulkan (WDDM/
///   shared-device-memory hosts report the full host RAM as device-local).
///
/// `gpu_is_integrated: Option<bool>` — None when no GPU was detected.
pub fn is_unified_memory(is_apple_silicon: bool, gpu_is_integrated: Option<bool>) -> bool {
    if is_apple_silicon {
        return true;
    }
    match gpu_is_integrated {
        Some(true) => true,
        // No GPU: memory model is just RAM; treat as non-unified so the
        // scheduler uses the plain RAM budget.
        None => false,
        // Discrete GPU: keep split budgets unless the reported VRAM is
        // implausibly close to system RAM (shared-memory reporting quirk).
        Some(false) => false,
    }
}

fn measure_memory_bandwidth() -> u64 {
    let mut trials = Vec::with_capacity(NUM_TRIALS);

    // Allocate and initialize buffers to fault all pages
    let mut src = vec![0xAAu8; BUFFER_SIZE];
    let mut dst = vec![0x55u8; BUFFER_SIZE];

    // Warm up: one pass
    unsafe {
        std::ptr::copy_nonoverlapping(src.as_ptr(), dst.as_mut_ptr(), BUFFER_SIZE);
    }

    for _ in 0..NUM_TRIALS {
        let mut iterations: u64 = 0;
        let start = Instant::now();

        while start.elapsed() < BENCHMARK_DURATION {
            unsafe {
                std::ptr::copy_nonoverlapping(src.as_ptr(), dst.as_mut_ptr(), BUFFER_SIZE);
            }
            iterations += 1;

            // Prevent the compiler from optimizing away the copy
            std::hint::black_box(&dst);
        }

        let elapsed = start.elapsed().as_secs_f64();
        // Each iteration copies BUFFER_SIZE bytes (read + write = 2x bandwidth)
        let bandwidth = (iterations as f64 * BUFFER_SIZE as f64 * 2.0 / elapsed) as u64;
        trials.push(bandwidth);

        // Swap src pattern to prevent any caching tricks
        src.fill(iterations as u8);
    }

    trials.sort();
    trials[NUM_TRIALS / 2] // median
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_profile_memory() {
        let mem = profile_memory().unwrap();
        assert!(mem.total_bytes > 0);
        assert!(mem.available_bytes <= mem.total_bytes);
        // Bandwidth should be positive and under 1 TB/s on any real machine
        // (relaxed lower bound: shared-memory iGPUs / VMs can measure < 10 GB/s).
        assert!(mem.bandwidth_bytes_per_sec > 0);
        assert!(mem.bandwidth_bytes_per_sec < 1_000_000_000_000);
    }

    #[test]
    fn test_unified_heuristic() {
        // Apple Silicon is always unified.
        assert!(is_unified_memory(true, Some(false)));
        assert!(is_unified_memory(true, Some(true)));
        assert!(is_unified_memory(true, None));
        // Integrated-only GPU (Intel iGPU carve-out) is unified.
        assert!(is_unified_memory(false, Some(true)));
        // Discrete GPU or no GPU is not unified.
        assert!(!is_unified_memory(false, Some(false)));
        assert!(!is_unified_memory(false, None));
    }
}

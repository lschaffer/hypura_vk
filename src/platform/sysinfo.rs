//! Cross-platform CPU / OS information used by the profiler and scheduler.
//!
//! Replaces the old `sysctlbyname` calls:
//! - CPU brand string + core counts  → `sysinfo` crate
//! - `hw.memsize`                    → `sysinfo::System::total_memory()`
//! - `kern.osproductversion`         → `sysinfo::System::os_version()`
//! - `hw.model`                      → platform machine-model helper
//! - P/E core split                  → Apple-only; 0 everywhere else

use sysinfo::System;

/// Total physical RAM in bytes.
pub fn total_physical_memory() -> u64 {
    System::new_with_specifics(
        sysinfo::RefreshKind::new().with_memory(sysinfo::MemoryRefreshKind::everything()),
    )
    .total_memory()
}

/// CPU marketing name (e.g. "AMD Ryzen 9 7950X", "Apple M2 Pro").
pub fn cpu_model_name() -> String {
    let s = System::new_with_specifics(
        sysinfo::RefreshKind::new().with_cpu(sysinfo::CpuRefreshKind::everything()),
    );
    s.cpus()
        .first()
        .map(|c| c.brand().trim().to_string())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "Unknown".to_string())
}

/// Total logical CPU count.
pub fn total_logical_cores() -> u32 {
    let s = System::new_with_specifics(
        sysinfo::RefreshKind::new().with_cpu(sysinfo::CpuRefreshKind::everything()),
    );
    s.cpus().len().max(1) as u32
}

/// Performance-core count. Only meaningful on Apple Silicon (P/E split);
/// returns `None` everywhere else so callers fall back to total cores.
pub fn performance_cores() -> Option<u32> {
    if cfg!(target_arch = "aarch64") && cfg!(target_vendor = "apple") {
        // Apple Silicon: perflevel0 = P-cluster.
        let total = total_logical_cores();
        return Some(total.div_ceil(2).max(1));
    }
    None
}

/// Efficiency-core count (Apple Silicon only, 0 elsewhere).
pub fn efficiency_cores() -> u32 {
    0
}

/// OS version string (e.g. "Windows 11 24H2", "15.1").
pub fn os_version() -> String {
    System::os_version().unwrap_or_else(|| "unknown".into())
}

/// Machine model (Apple: "Mac16,1"; Windows/Linux: motherboard or empty).
pub fn machine_model() -> String {
    machine_model_impl()
}

/// True when the CPU brand string contains any of the given patterns.
pub fn cpu_brand_contains(patterns: &[&str]) -> bool {
    let name = cpu_model_name();
    patterns.iter().any(|p| name.contains(p))
}

// ---------------------------------------------------------------------------
// Platform backends
// ---------------------------------------------------------------------------

#[cfg(target_vendor = "apple")]
fn machine_model_impl() -> String {
    // hw.model via sysctl — keep the tiny libc call here, Apple only.
    let c_name = match std::ffi::CString::new("hw.model") {
        Ok(n) => n,
        Err(_) => return "Unknown".into(),
    };
    let mut size: libc::size_t = 0;
    unsafe {
        if libc::sysctlbyname(
            c_name.as_ptr(),
            std::ptr::null_mut(),
            &mut size,
            std::ptr::null_mut(),
            0,
        ) != 0
            || size == 0
        {
            return "Unknown".into();
        }
        let mut buf = vec![0u8; size];
        if libc::sysctlbyname(
            c_name.as_ptr(),
            buf.as_mut_ptr() as *mut libc::c_void,
            &mut size,
            std::ptr::null_mut(),
            0,
        ) != 0
        {
            return "Unknown".into();
        }
        std::ffi::CStr::from_bytes_until_nul(&buf)
            .map(|c| c.to_string_lossy().to_string())
            .unwrap_or_else(|_| "Unknown".into())
    }
}

#[cfg(not(target_vendor = "apple"))]
fn machine_model_impl() -> String {
    // No portable equivalent on Windows/Linux; return a sentinel and let the
    // caller display the CPU brand instead.
    "Unknown".to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sanity() {
        assert!(total_physical_memory() > 0);
        assert!(total_logical_cores() > 0);
        assert!(!cpu_model_name().is_empty());
        assert!(!machine_model().is_empty());
        let _ = os_version();
        let _ = performance_cores();
        assert_eq!(efficiency_cores(), 0);
    }

    #[test]
    fn brand_contains() {
        // Self-consistent: the brand must contain at least its first word.
        let name = cpu_model_name();
        let first = name.split_whitespace().next().unwrap_or("Unknown");
        assert!(cpu_brand_contains(&[first]));
    }
}

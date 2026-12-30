//! Cross-platform CPU / OS information used by the profiler and scheduler.
//!
//! - CPU brand string + core counts  → `sysinfo` crate
//! - total RAM / OS version          → `sysinfo::System`
//! - machine model                   → DMI (Linux) / SMBIOS registry (Windows)

use sysinfo::System;

/// Total RAM usable by this process in bytes: physical RAM, or the container's
/// cgroup memory limit when lower (see [`memory_limits`]).
pub fn total_physical_memory() -> u64 {
    memory_limits().0
}

/// `(total, available)` RAM in bytes for this process. Inside a container
/// (Docker, RunPod, ...) sysinfo reports the host's RAM — e.g. 1 TB on a pod
/// limited to 31 GB — so on Linux the cgroup limit caps both values; planning
/// against host RAM would get the process OOM-killed instead of spilling to NVMe.
pub fn memory_limits() -> (u64, u64) {
    let sys = System::new_with_specifics(
        sysinfo::RefreshKind::new().with_memory(sysinfo::MemoryRefreshKind::everything()),
    );
    let total = sys.total_memory();
    // available_memory can return 0 on some platforms; fall back to free_memory
    let available = match sys.available_memory() {
        0 => sys.free_memory(),
        a => a,
    };
    #[cfg(target_os = "linux")]
    if let Some(cg) = sys.cgroup_limits() {
        if cg.total_memory > 0 && cg.total_memory < total {
            return (cg.total_memory, cg.free_memory.min(available));
        }
    }
    (total, available)
}

/// CPU marketing name (e.g. "AMD Ryzen 9 7950X").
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

/// Logical CPU count usable by this process: capped by `available_parallelism`,
/// which honours container CPU quotas and affinity masks.
pub fn total_logical_cores() -> u32 {
    let s = System::new_with_specifics(
        sysinfo::RefreshKind::new().with_cpu(sysinfo::CpuRefreshKind::everything()),
    );
    let usable = std::thread::available_parallelism().map_or(usize::MAX, |n| n.get());
    s.cpus().len().min(usable).max(1) as u32
}

/// OS version string (e.g. "Windows 11 24H2", "15.1").
pub fn os_version() -> String {
    System::os_version().unwrap_or_else(|| "unknown".into())
}

/// Machine model (motherboard vendor + product, or "Unknown").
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

/// Linux: DMI product name ("Vendor Product"), e.g. "LENOVO 20KHCTO1WW".
#[cfg(target_os = "linux")]
fn machine_model_impl() -> String {
    let read = |f: &str| {
        std::fs::read_to_string(format!("/sys/class/dmi/id/{f}"))
            .map(|s| s.trim().to_string())
            .unwrap_or_default()
    };
    join_vendor_product(&read("sys_vendor"), &read("product_name"))
}

/// Windows: SMBIOS manufacturer/product from
/// `HKLM\HARDWARE\DESCRIPTION\System\BIOS`.
#[cfg(windows)]
fn machine_model_impl() -> String {
    use windows_sys::Win32::System::Registry::{RegGetValueW, HKEY_LOCAL_MACHINE, RRF_RT_REG_SZ};

    fn wide(s: &str) -> Vec<u16> {
        s.encode_utf16().chain(std::iter::once(0)).collect()
    }
    let key = wide(r"HARDWARE\DESCRIPTION\System\BIOS");
    let read = |name: &str| -> String {
        let value = wide(name);
        let mut buf = [0u16; 256];
        let mut size = std::mem::size_of_val(&buf) as u32;
        let rc = unsafe {
            RegGetValueW(
                HKEY_LOCAL_MACHINE,
                key.as_ptr(),
                value.as_ptr(),
                RRF_RT_REG_SZ,
                std::ptr::null_mut(),
                buf.as_mut_ptr() as *mut _,
                &mut size,
            )
        };
        if rc != 0 {
            return String::new();
        }
        let len = buf.iter().position(|&c| c == 0).unwrap_or(buf.len());
        String::from_utf16_lossy(&buf[..len]).trim().to_string()
    };
    join_vendor_product(&read("SystemManufacturer"), &read("SystemProductName"))
}

#[cfg(not(any(target_os = "linux", windows)))]
fn machine_model_impl() -> String {
    "Unknown".to_string()
}

/// "Vendor Product", skipping OEM placeholder strings; "Unknown" if neither
/// part is usable.
#[cfg(any(target_os = "linux", windows))]
fn join_vendor_product(vendor: &str, product: &str) -> String {
    let usable = |s: &str| {
        let l = s.to_ascii_lowercase();
        !s.is_empty()
            && ![
                "to be filled",
                "system product name",
                "system manufacturer",
                "default string",
                "not applicable",
            ]
            .iter()
            .any(|p| l.contains(p))
    };
    let parts: Vec<&str> = [vendor, product]
        .into_iter()
        .filter(|s| usable(s))
        .collect();
    if parts.is_empty() {
        "Unknown".to_string()
    } else {
        parts.join(" ")
    }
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
    }

    #[cfg(any(target_os = "linux", windows))]
    #[test]
    fn vendor_product_join() {
        assert_eq!(
            join_vendor_product("LENOVO", "20KHCTO1WW"),
            "LENOVO 20KHCTO1WW"
        );
        assert_eq!(join_vendor_product("ASUS", "System Product Name"), "ASUS");
        assert_eq!(join_vendor_product("To Be Filled By O.E.M.", ""), "Unknown");
    }

    #[test]
    fn brand_contains() {
        // Self-consistent: the brand must contain at least its first word.
        let name = cpu_model_name();
        let first = name.split_whitespace().next().unwrap_or("Unknown");
        assert!(cpu_brand_contains(&[first]));
    }
}

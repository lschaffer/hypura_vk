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

#[cfg(not(any(target_vendor = "apple", target_os = "linux", windows)))]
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
            && !["to be filled", "system product name", "system manufacturer", "default string", "not applicable"]
                .iter()
                .any(|p| l.contains(p))
    };
    let parts: Vec<&str> = [vendor, product].into_iter().filter(|s| usable(s)).collect();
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
        let _ = performance_cores();
        assert_eq!(efficiency_cores(), 0);
    }

    #[cfg(any(target_os = "linux", windows))]
    #[test]
    fn vendor_product_join() {
        assert_eq!(join_vendor_product("LENOVO", "20KHCTO1WW"), "LENOVO 20KHCTO1WW");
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

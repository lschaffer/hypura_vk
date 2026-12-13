use std::io::Write;
use std::time::Instant;

use crate::platform::aligned_buffer::{aligned_alloc, aligned_free};
use crate::profiler::types::{BandwidthCurve, StorageProfile, StorageType};

const BLOCK_SIZES: &[usize] = &[4096, 65536, 131072, 1_048_576, 4_194_304];
const SEQUENTIAL_PASSES: usize = 3;
const RANDOM_IOPS_READS: usize = 10_000;

pub fn profile_storage() -> anyhow::Result<Vec<StorageProfile>> {
    let disks = sysinfo::Disks::new_with_refreshed_list();
    let mut profiles = Vec::new();

    // Candidate roots: the models-dir volume first, then the OS root.
    let mut mounts: Vec<String> = Vec::new();
    for disk in disks.list() {
        let mount = disk.mount_point().to_string_lossy().to_string();
        #[cfg(target_os = "windows")]
        let is_root = mount.len() >= 2 && mount.as_bytes()[1] == b':';
        #[cfg(not(target_os = "windows"))]
        let is_root = mount == "/";
        if is_root {
            mounts.push(mount);
        }
    }
    if mounts.is_empty() {
        anyhow::bail!("No root volume found");
    }

    for mount in &mounts {
        let disk = disks
            .list()
            .iter()
            .find(|d| d.mount_point().to_string_lossy() == *mount);
        let Some(disk) = disk else { continue };

        let device_path = disk.name().to_string_lossy().to_string();
        let capacity_bytes = disk.total_space();
        let free_bytes = disk.available_space();

        tracing::info!("Benchmarking storage at {mount}...");

        let (sequential_read, random_read_iops) = match benchmark_storage(mount, free_bytes) {
            Ok(result) => result,
            Err(e) => {
                tracing::warn!("Storage benchmark failed for {mount}: {e}");
                continue;
            }
        };

        profiles.push(StorageProfile {
            device_path,
            mount_point: mount.clone(),
            device_type: StorageType::NvmePcie,
            capacity_bytes,
            free_bytes,
            sequential_read,
            random_read_iops,
            pcie_gen: None,
            wear_level: None,
        });

        break; // Only benchmark the first root volume
    }

    anyhow::ensure!(!profiles.is_empty(), "No storage devices found to benchmark");
    Ok(profiles)
}

fn benchmark_storage(mount_point: &str, free_bytes: u64) -> anyhow::Result<(BandwidthCurve, u64)> {
    // Size temp file: 1 GiB if space allows, 256 MiB otherwise
    let file_size: usize = if free_bytes > 5 * (1 << 30) {
        1 << 30 // 1 GiB
    } else {
        256 << 20 // 256 MiB
    };

    // Create temp file with data
    let temp_dir = std::path::PathBuf::from(mount_point).join("tmp");
    let temp_path = temp_dir.join(".hypura_bench_tmp");

    // Write test data
    {
        let mut f = std::fs::File::create(&temp_path)?;
        let pattern = vec![0xA5u8; 1 << 20]; // 1 MiB pattern
        let chunks = file_size / pattern.len();
        for _ in 0..chunks {
            f.write_all(&pattern)?;
        }
        f.sync_all()?;
    }

    let result = (|| -> anyhow::Result<(BandwidthCurve, u64)> {
        let sequential = benchmark_sequential(&temp_path, file_size)?;
        let iops = benchmark_random_4k(&temp_path, file_size)?;
        Ok((sequential, iops))
    })();

    let _ = std::fs::remove_file(&temp_path);

    result
}

fn benchmark_sequential(
    path: &std::path::Path,
    file_size: usize,
) -> anyhow::Result<BandwidthCurve> {
    let mut points = Vec::new();
    let mut peak_sequential: u64 = 0;

    for &block_size in BLOCK_SIZES {
        if block_size > file_size {
            continue;
        }

        let mut trial_bandwidths = Vec::with_capacity(SEQUENTIAL_PASSES);

        for _ in 0..SEQUENTIAL_PASSES {
            let file = crate::platform::open_uncached(path)?;
            let buf = unsafe { aligned_alloc(block_size, 4096)? };
            let mut total_read: usize = 0;

            let start = Instant::now();
            while total_read < file_size {
                let to_read = block_size.min(file_size - total_read);
                let n = crate::platform::read_at(&file, buf, to_read, total_read as u64);
                if n <= 0 {
                    break;
                }
                total_read += n as usize;
            }
            let elapsed = start.elapsed().as_secs_f64();

            crate::platform::close_file(file);
            unsafe { aligned_free(buf) };

            if elapsed > 0.0 {
                let bandwidth = (total_read as f64 / elapsed) as u64;
                trial_bandwidths.push(bandwidth);
            }
        }

        if !trial_bandwidths.is_empty() {
            trial_bandwidths.sort();
            let median = trial_bandwidths[trial_bandwidths.len() / 2];
            points.push((block_size as u64, median));
            peak_sequential = peak_sequential.max(median);
        }
    }

    Ok(BandwidthCurve {
        points,
        peak_sequential,
    })
}

fn benchmark_random_4k(
    path: &std::path::Path,
    file_size: usize,
) -> anyhow::Result<u64> {
    let file = crate::platform::open_uncached(path)?;
    let buf = unsafe { aligned_alloc(4096, 4096)? };
    let max_offset = (file_size / 4096) as u64;

    // Simple LCG for pseudo-random offsets (avoids rand crate dependency)
    let mut rng_state: u64 = 0xDEAD_BEEF_CAFE_BABEu64;

    let start = Instant::now();
    for _ in 0..RANDOM_IOPS_READS {
        rng_state = rng_state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let block_idx = (rng_state >> 32) % max_offset;
        let offset = block_idx * 4096;

        let n = crate::platform::read_at(&file, buf, 4096, offset);
        if n <= 0 {
            break;
        }
    }
    let elapsed = start.elapsed().as_secs_f64();

    crate::platform::close_file(file);
    unsafe { aligned_free(buf) };

    let iops = if elapsed > 0.0 {
        (RANDOM_IOPS_READS as f64 / elapsed) as u64
    } else {
        0
    };

    Ok(iops)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_profile_storage() {
        let profiles = profile_storage().unwrap();
        assert!(!profiles.is_empty());
        let p = &profiles[0];
        assert!(p.capacity_bytes > 0);
        assert!(p.sequential_read.peak_sequential > 10_000_000); // > 10 MB/s (relaxed for CI disks)
        assert!(p.random_read_iops > 0);
    }
}

use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::Instant;

use crate::platform::aligned_buffer::{aligned_alloc, aligned_free};
use crate::profiler::types::{BandwidthCurve, StorageProfile, StorageType};

const BLOCK_SIZES: &[usize] = &[4096, 65536, 131072, 1_048_576, 4_194_304];
const SEQUENTIAL_PASSES: usize = 3;
const RANDOM_IOPS_READS: usize = 10_000;

pub fn profile_storage() -> anyhow::Result<Vec<StorageProfile>> {
    let disks = sysinfo::Disks::new_with_refreshed_list();

    // Benchmark the volume that holds the models dir (that's where tensors
    // stream from); fall back to the hypura profile dir, then the temp dir.
    let bench_dir = bench_dir();
    let disk = find_volume(&disks, &bench_dir)
        .ok_or_else(|| anyhow::anyhow!("No volume found for {}", bench_dir.display()))?;

    let mount = disk.mount_point().to_string_lossy().to_string();
    let device_path = disk.name().to_string_lossy().to_string();
    let capacity_bytes = disk.total_space();
    let free_bytes = disk.available_space();
    let device_type = match disk.kind() {
        sysinfo::DiskKind::SSD => StorageType::NvmePcie,
        sysinfo::DiskKind::HDD => StorageType::Sata,
        _ => StorageType::Unknown,
    };

    tracing::info!(
        "Benchmarking storage at {mount} (via {})...",
        bench_dir.display()
    );

    let (sequential_read, random_read_iops) = benchmark_storage(&bench_dir, free_bytes)?;

    Ok(vec![StorageProfile {
        device_path,
        mount_point: mount,
        device_type,
        capacity_bytes,
        free_bytes,
        sequential_read,
        random_read_iops,
        pcie_gen: None,
        wear_level: None,
    }])
}

/// Writable directory on the volume we want to benchmark.
fn bench_dir() -> PathBuf {
    let models = crate::model::pull::detect_default_models_dir();
    if models.is_dir() {
        return models;
    }
    crate::profiler::profile_dir().unwrap_or_else(|_| std::env::temp_dir())
}

/// Disk whose mount point is the longest prefix of `dir`.
fn find_volume<'a>(disks: &'a sysinfo::Disks, dir: &Path) -> Option<&'a sysinfo::Disk> {
    let target = normalize_path(&std::fs::canonicalize(dir).unwrap_or_else(|_| dir.to_path_buf()));
    disks
        .list()
        .iter()
        .filter(|d| target.starts_with(&normalize_path(d.mount_point())))
        .max_by_key(|d| d.mount_point().as_os_str().len())
}

/// Comparable path string: strips the Windows `\\?\` verbatim prefix and
/// lowercases (Windows paths are case-insensitive).
fn normalize_path(p: &Path) -> String {
    let s = p.to_string_lossy();
    if cfg!(windows) {
        s.trim_start_matches(r"\\?\").to_lowercase()
    } else {
        s.into_owned()
    }
}

fn benchmark_storage(dir: &Path, free_bytes: u64) -> anyhow::Result<(BandwidthCurve, u64)> {
    // Size temp file: 1 GiB if space allows, 256 MiB otherwise
    let file_size: usize = if free_bytes > 5 * (1 << 30) {
        1 << 30 // 1 GiB
    } else {
        256 << 20 // 256 MiB
    };

    let temp_path = dir.join(".hypura_bench_tmp");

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

/// Open for cache-bypassing reads: `FILE_FLAG_NO_BUFFERING` on Windows;
/// on Linux the file's pages are evicted with
/// `POSIX_FADV_DONTNEED` (advisory) so reads hit the device.
fn open_bench_file(path: &Path, file_size: usize) -> anyhow::Result<crate::platform::FileHandle> {
    let file = crate::platform::open_direct(path)?;
    #[cfg(unix)]
    crate::platform::drop_cache_range(file, 0, file_size);
    #[cfg(not(unix))]
    let _ = file_size;
    Ok(file)
}

fn benchmark_sequential(path: &Path, file_size: usize) -> anyhow::Result<BandwidthCurve> {
    let mut points = Vec::new();
    let mut peak_sequential: u64 = 0;

    for &block_size in BLOCK_SIZES {
        if block_size > file_size {
            continue;
        }

        let mut trial_bandwidths = Vec::with_capacity(SEQUENTIAL_PASSES);

        for _ in 0..SEQUENTIAL_PASSES {
            let file = open_bench_file(path, file_size)?;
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

fn benchmark_random_4k(path: &Path, file_size: usize) -> anyhow::Result<u64> {
    let file = open_bench_file(path, file_size)?;
    let buf = unsafe { aligned_alloc(4096, 4096)? };
    let max_offset = (file_size / 4096) as u64;

    // Simple LCG for pseudo-random offsets (avoids rand crate dependency)
    let mut rng_state: u64 = 0xDEAD_BEEF_CAFE_BABEu64;

    let start = Instant::now();
    for _ in 0..RANDOM_IOPS_READS {
        rng_state = rng_state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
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

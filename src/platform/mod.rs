//! Platform abstraction layer for OS-specific primitives.
//!
//! Everything that used to be `posix_memalign` / `pread` / `fcntl(F_NOCACHE)` /
//! `mmap(MAP_ANON)` / `madvise(MADV_FREE)` / `sysctl` lives behind this module.
//! The public API is identical on all platforms; only the backends differ.
//!
//! - `unix.rs`    — POSIX backend (macOS / Linux)
//! - `windows.rs` — Win32 backend (FILE_FLAG_NO_BUFFERING, VirtualAlloc, …)
//!
//! File handles: [`open_uncached`] / [`open_direct`] / [`open_baseline`] all
//! return a [`FileHandle`] that can be read positionally with [`read_at`] and
//! released with [`close_file`].
//!
//! Semantics per platform:
//!
//! | helper            | macOS / Linux                     | Windows                              |
//! |-------------------|-----------------------------------|--------------------------------------|
//! | `open_baseline`   | plain `open`                      | plain `CreateFileW`                  |
//! | `open_uncached`   | `F_NOCACHE` (macOS) / plain (Linux)| `FILE_FLAG_SEQUENTIAL_SCAN` (buffered)|
//! | `open_direct`     | `F_NOCACHE` (macOS) / plain (Linux)| `FILE_FLAG_NO_BUFFERING` (aligned!)  |
//!
//! On Windows, `open_direct` requires sector-aligned offsets, sizes and
//! buffers; `open_uncached` accepts arbitrary offsets (uses the page cache,
//! which the OS reclaims under memory pressure — functional parity, see
//! tasks.md Phase 2.5: perf parity is not a gate).

pub mod aligned_buffer;
pub mod sysinfo;

/// Platform file handle (raw fd on Unix, owned Win32 handle wrapper on Windows).
#[cfg(unix)]
pub type FileHandle = i32;

#[cfg(windows)]
pub type FileHandle = std::sync::Arc<windows::UncachedFile>;

#[cfg(unix)]
pub mod unix;
#[cfg(unix)]
pub use unix::{
    advise_reclaimable, aligned_alloc_impl, aligned_free_impl, anon_alloc, anon_free,
    drop_cache_range, open_baseline, open_direct, open_uncached, pread,
};

/// Baseline (page-cached) open for Unix callers too.
#[cfg(unix)]
pub fn open_baseline_unix(path: &std::path::Path) -> std::io::Result<FileHandle> {
    open_baseline(path)
}

#[cfg(windows)]
pub mod windows;
#[cfg(windows)]
pub use windows::{
    advise_reclaimable, aligned_alloc_impl, aligned_free_impl, anon_alloc, anon_free,
    open_baseline, open_direct, open_uncached, pread, UncachedFile,
};

/// Positioned read against a [`FileHandle`] (pread semantics; does not move a
/// shared cursor). Returns bytes read or `-1` on error (0 = EOF).
pub fn read_at(file: &FileHandle, dst: *mut u8, size: usize, offset: u64) -> isize {
    #[cfg(unix)]
    {
        unsafe { pread(*file, dst, size, offset) }
    }
    #[cfg(windows)]
    {
        match file.read_at(dst, size.min(i32::MAX as usize) as u32, offset) {
            Ok(n) => n as isize,
            Err(_) => -1,
        }
    }
}

/// Release a [`FileHandle`].
pub fn close_file(file: FileHandle) {
    #[cfg(unix)]
    {
        unsafe {
            libc::close(file);
        }
    }
    #[cfg(windows)]
    {
        drop(file); // Arc<UncachedFile> closes on last reference
    }
}

/// Aligned allocation used by every direct-I/O buffer in the codebase.
pub unsafe fn aligned_alloc(size: usize, alignment: usize) -> std::io::Result<*mut u8> {
    aligned_alloc_impl(size, alignment)
}

/// Free a pointer from [`aligned_alloc`].
pub unsafe fn aligned_free(ptr: *mut u8) {
    aligned_free_impl(ptr)
}

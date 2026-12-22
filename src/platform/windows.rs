//! Win32 backend for the platform abstraction layer.
//!
//! Mapping from Unix primitives:
//! - `posix_memalign`            → `_aligned_malloc` / `_aligned_free` (crtdbg)
//! - `pread`                     → `ReadFile` with OVERLAPPED (positional,
//!   does not move the file pointer)
//! - uncached reads              → `FILE_FLAG_NO_BUFFERING` + `FILE_FLAG_SEQUENTIAL_SCAN`
//!   at `CreateFileW` time (no post-hoc equivalent on Windows)
//! - `mmap(MAP_ANON|MAP_PRIVATE)`→ `VirtualAlloc(MEM_RESERVE|MEM_COMMIT, PAGE_READWRITE)`
//! - `munmap`                    → `VirtualFree(MEM_RELEASE)`
//! - `madvise(MADV_DONTNEED)`    → `DiscardVirtualMemory` (Win8+) with
//!   `VirtualFree(MEM_DECOMMIT)` fallback
//! - total RAM                   → `GlobalMemoryStatusEx`

use std::io;
use std::os::windows::io::AsRawHandle;
use std::path::{Path, PathBuf};

use windows_sys::Win32::Foundation::{
    GetLastError, HANDLE, INVALID_HANDLE_VALUE, NO_ERROR,
};
use windows_sys::Win32::Storage::FileSystem::{
    ReadFile, FILE_FLAG_NO_BUFFERING, FILE_FLAG_SEQUENTIAL_SCAN, FILE_SHARE_READ,
    FILE_SHARE_WRITE, OPEN_EXISTING,
};
use windows_sys::Win32::System::Memory::{
    DiscardVirtualMemory, VirtualAlloc, VirtualFree, MEM_DECOMMIT, MEM_RELEASE,
    MEM_RESERVE, MEM_COMMIT, PAGE_READWRITE,
};

// ---------------------------------------------------------------------------
// Aligned allocation
// ---------------------------------------------------------------------------

// _aligned_malloc / _aligned_free live in the UCRT; declare them directly to
// avoid pulling in an extra -sys crate.
unsafe extern "system" {
    fn _aligned_malloc(size: usize, alignment: usize) -> *mut u8;
    fn _aligned_free(ptr: *mut u8);
}

/// # Safety
/// `alignment` must be a power of two; free only with [`aligned_free_impl`].
pub unsafe fn aligned_alloc_impl(size: usize, alignment: usize) -> io::Result<*mut u8> {
    let p = _aligned_malloc(size, alignment);
    if p.is_null() {
        return Err(io::Error::new(
            io::ErrorKind::OutOfMemory,
            "_aligned_malloc failed",
        ));
    }
    Ok(p)
}

/// # Safety
/// `ptr` must be null or come from [`aligned_alloc_impl`] and not be freed yet.
pub unsafe fn aligned_free_impl(ptr: *mut u8) {
    if !ptr.is_null() {
        _aligned_free(ptr);
    }
}

// ---------------------------------------------------------------------------
// Positional reads
// ---------------------------------------------------------------------------

/// Open a file for uncached (direct) reads.
///
/// Windows has no post-open cache-bypass switch, so the flags must be
/// supplied at `CreateFileW` time. `FILE_FLAG_NO_BUFFERING` requires that all
/// reads be sector-aligned (offset, length, and buffer alignment); callers use
/// the `align_to_sector` helper when needed.
pub struct UncachedFile {
    handle: HANDLE,
    #[allow(dead_code)] // kept for diagnostics / future reopen logic
    path: PathBuf,
    no_buffering: bool,
}

impl UncachedFile {
    /// Open with `FILE_FLAG_NO_BUFFERING` (sector-aligned I/O required).
    pub fn open(path: &Path) -> io::Result<Self> {
        Self::open_with(path, true)
    }

    /// Open with `FILE_FLAG_NO_BUFFERING` (`no_buffering = true`) or as a
    /// buffered sequential-scan file (`false`).
    pub fn open_with(path: &Path, no_buffering: bool) -> io::Result<Self> {
        use std::os::windows::ffi::OsStrExt;
        let wide: Vec<u16> = path
            .as_os_str()
            .encode_wide()
            .chain(std::iter::once(0))
            .collect();

        let mut flags = FILE_FLAG_SEQUENTIAL_SCAN;
        if no_buffering {
            flags |= FILE_FLAG_NO_BUFFERING;
        }

        let handle = unsafe {
            windows_sys::Win32::Storage::FileSystem::CreateFileW(
                wide.as_ptr(),
                windows_sys::Win32::Storage::FileSystem::FILE_GENERIC_READ,
                FILE_SHARE_READ | FILE_SHARE_WRITE,
                std::ptr::null(),
                OPEN_EXISTING,
                flags,
                std::ptr::null_mut() as _,
            )
        };
        if handle == INVALID_HANDLE_VALUE {
            return Err(io::Error::last_os_error());
        }

        Ok(Self {
            handle,
            path: path.to_path_buf(),
            no_buffering,
        })
    }

    pub fn handle(&self) -> HANDLE {
        self.handle
    }

    pub fn is_no_buffering(&self) -> bool {
        self.no_buffering
    }

    /// Positional read (pread equivalent). Does not move the file pointer.
    /// Returns bytes read (0 = EOF).
    pub fn read_at(&self, dst: *mut u8, size: u32, offset: u64) -> io::Result<usize> {
        let mut overlapped: windows_sys::Win32::System::IO::OVERLAPPED = unsafe {
            std::mem::zeroed()
        };
        overlapped.Anonymous.Anonymous.Offset = (offset & 0xFFFF_FFFF) as u32;
        overlapped.Anonymous.Anonymous.OffsetHigh = (offset >> 32) as u32;

        let mut read: u32 = 0;
        let ok = unsafe {
            ReadFile(
                self.handle,
                dst as *mut _,
                size,
                &mut read,
                &mut overlapped,
            )
        };
        if ok == 0 {
            let err = unsafe { GetLastError() };
            match err {
                234 => return Ok(read as usize), // ERROR_MORE_DATA: partial read
                // ERROR_HANDLE_EOF: positional read starting at/past EOF
                38 => return Ok(0),
                // ERROR_BROKEN_PIPE and other benign partial-completion cases
                _ => return Err(io::Error::from_raw_os_error(err as i32)),
            }
        }
        Ok(read as usize)
    }

    /// Loop until `size` bytes are read or EOF.
    ///
    /// # Safety
    /// `dst` must point to a writable buffer of at least `size` bytes for the
    /// lifetime of this call.
    pub unsafe fn read_exact_at(&self, mut dst: *mut u8, mut size: usize, mut offset: u64) -> io::Result<usize> {
        let mut total = 0usize;
        while size > 0 {
            let chunk = size.min(u32::MAX as usize) as u32;
            let n = self.read_at(dst, chunk, offset)?;
            if n == 0 {
                break;
            }
            total += n;
            dst = dst.add(n);
            offset += n as u64;
            size -= n;
        }
        Ok(total)
    }
}

impl Drop for UncachedFile {
    fn drop(&mut self) {
        unsafe {
            windows_sys::Win32::Foundation::CloseHandle(self.handle);
        }
    }
}

unsafe impl Send for UncachedFile {}
unsafe impl Sync for UncachedFile {}

/// Open a plain cached file handle (posix `open` equivalent).
pub fn open_cached(path: &Path) -> io::Result<HANDLE> {
    let file = std::fs::File::open(path)?;
    let handle = file.as_raw_handle() as HANDLE;
    std::mem::forget(file); // caller closes via close_handle
    Ok(handle)
}

/// Close a raw HANDLE previously returned by [`open_cached`].
///
/// # Safety
/// `handle` must be a valid, open handle that is not used after this call.
pub unsafe fn close_handle(handle: HANDLE) {
    windows_sys::Win32::Foundation::CloseHandle(handle);
}

/// Open a plain (cached) file as a `FileHandle` (close via Arc drop).
/// Matches the Unix `open_baseline` -> raw fd shape.
pub fn open_baseline(path: &Path) -> io::Result<std::sync::Arc<UncachedFile>> {
    Ok(std::sync::Arc::new(UncachedFile::open_with(path, false)?))
}

/// Open with `FILE_FLAG_SEQUENTIAL_SCAN` (buffered; close via Arc drop).
/// Bypass-friendly streaming while staying safe for unaligned I/O. True uncached reads use [`open_direct`].
pub fn open_uncached(path: &Path) -> io::Result<std::sync::Arc<UncachedFile>> {
    Ok(std::sync::Arc::new(UncachedFile::open_with(path, false)?))
}

/// Open with `FILE_FLAG_NO_BUFFERING` (uncached; offsets/sizes/buffers must
/// be sector-aligned). Close via Arc drop.
pub fn open_direct(path: &Path) -> io::Result<std::sync::Arc<UncachedFile>> {
    Ok(std::sync::Arc::new(UncachedFile::open(path)?))
}

/// pread on a raw handle (used where the file was opened cached).
///
/// # Safety
/// `handle` must be an open file handle and `dst` must be valid for writes of
/// `size` bytes.
pub unsafe fn pread(handle: HANDLE, dst: *mut u8, size: u32, offset: u64) -> isize {
    let mut overlapped: windows_sys::Win32::System::IO::OVERLAPPED = std::mem::zeroed();
    overlapped.Anonymous.Anonymous.Offset = (offset & 0xFFFF_FFFF) as u32;
    overlapped.Anonymous.Anonymous.OffsetHigh = (offset >> 32) as u32;

    let mut read: u32 = 0;
    let ok = ReadFile(handle, dst as *mut _, size, &mut read, &mut overlapped);
    if ok == 0 {
        let err = GetLastError();
        if err == NO_ERROR || err == 234 {
            return read as isize;
        }
        return -1;
    }
    read as isize
}

/// Round a size up to the volume's allocation granularity for
/// `FILE_FLAG_NO_BUFFERING` reads (fallback: 4096).
pub fn align_up(v: usize, align: usize) -> usize {
    v.div_ceil(align) * align
}

// ---------------------------------------------------------------------------
// Anonymous memory
// ---------------------------------------------------------------------------

/// `VirtualAlloc` equivalent of `mmap(MAP_ANON | MAP_PRIVATE)`.
///
/// # Safety
/// The returned region must be released with [`anon_free`] only.
pub unsafe fn anon_alloc(size: usize) -> io::Result<*mut u8> {
    let p = VirtualAlloc(
        std::ptr::null(),
        size,
        MEM_RESERVE | MEM_COMMIT,
        PAGE_READWRITE,
    );
    if p.is_null() {
        return Err(io::Error::last_os_error());
    }
    Ok(p as *mut u8)
}

/// Release an anonymous mapping made by [`anon_alloc`].
///
/// # Safety
/// `ptr` must be null or a live region from [`anon_alloc`]; it must not be
/// accessed afterwards.
pub unsafe fn anon_free(ptr: *mut u8, _size: usize) {
    if !ptr.is_null() {
        VirtualFree(ptr as _, 0, MEM_RELEASE);
    }
}

/// Advise the OS that a range can be reclaimed under pressure
/// (`DiscardVirtualMemory`, Win8+; falls back to decommit/recommit).
///
/// # Safety
/// `[ptr, ptr + size)` must lie within a live [`anon_alloc`] region; its
/// contents are undefined afterwards.
pub unsafe fn advise_reclaimable(ptr: *mut u8, size: usize) {
    if ptr.is_null() || size == 0 {
        return;
    }
    let ok = DiscardVirtualMemory(ptr as _, size);
    if ok != 0 {
        // Fallback: decommit + recommit (pages become zero-on-touch).
        if VirtualFree(ptr as _, size, MEM_DECOMMIT) != 0 {
            let _ = VirtualAlloc(
                ptr as _,
                size,
                MEM_COMMIT,
                PAGE_READWRITE,
            );
        }
    }
}

// ---------------------------------------------------------------------------
// System info
// ---------------------------------------------------------------------------

/// Total physical RAM in bytes (`GlobalMemoryStatusEx`, replaces `hw.memsize`).
/// Delegates to the platform sysinfo helper to keep one source of truth.
pub fn total_physical_memory() -> u64 {
    super::sysinfo::total_physical_memory()
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_aligned_malloc() {
        unsafe {
            let p = aligned_alloc_impl(4096, 4096).unwrap();
            assert!(!p.is_null());
            assert_eq!(p as usize % 4096, 0);
            *p = 0xAA;
            aligned_free_impl(p);
        }
    }

    #[test]
    fn test_anon_alloc_roundtrip() {
        unsafe {
            let size = 8 * 1024 * 1024;
            let p = anon_alloc(size).unwrap();
            assert!(!p.is_null());
            assert_eq!(p as usize % 4096, 0);
            std::ptr::write_bytes(p, 0xAB, 4096);
            assert_eq!(*p, 0xAB);
            advise_reclaimable(p, size);
            anon_free(p, size);
        }
    }

    #[test]
    fn test_total_memory() {
        assert!(total_physical_memory() > 0);
    }

    #[test]
    fn test_uncached_read() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("t.bin");
        std::fs::write(&path, vec![0x5Au8; 1 << 20]).unwrap();

        let f = UncachedFile::open(&path).unwrap();
        assert!(f.is_no_buffering());

        // NO_BUFFERING needs aligned buffer/size; page-size chunk is safe.
        let buf = unsafe { aligned_alloc_impl(4096, 4096) }.unwrap();
        let n = unsafe { f.read_exact_at(buf, 4096, 0) }.unwrap();
        assert_eq!(n, 4096);
        assert_eq!(unsafe { *buf }, 0x5A);
        unsafe { aligned_free_impl(buf) };

        // >4 GiB-offset path uses the same OVERLAPPED split; can't test the
        // actual 4 GiB offset cheaply, but exercise a high 32-bit offset.
        let f2 = UncachedFile::open(&path).unwrap();
        let buf2 = unsafe { aligned_alloc_impl(4096, 4096) }.unwrap();
        let n2 = unsafe { f2.read_exact_at(buf2, 4096, (1u64 << 32) + 4096) }.unwrap();
        assert_eq!(n2, 0); // past EOF
        unsafe { aligned_free_impl(buf2) };
    }
}

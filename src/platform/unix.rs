//! POSIX backend (Linux).

use std::io;
use std::os::unix::io::AsRawFd;
use std::path::Path;

/// `posix_memalign` + `libc::free`.
pub unsafe fn aligned_alloc_impl(size: usize, alignment: usize) -> io::Result<*mut u8> {
    let mut ptr: *mut libc::c_void = std::ptr::null_mut();
    let ret = libc::posix_memalign(&mut ptr, alignment, size);
    if ret != 0 {
        return Err(io::Error::from_raw_os_error(ret));
    }
    Ok(ptr as *mut u8)
}

pub unsafe fn aligned_free_impl(ptr: *mut u8) {
    if !ptr.is_null() {
        libc::free(ptr as *mut libc::c_void);
    }
}

/// Positioned read that does not advance the file cursor.
pub unsafe fn pread(fd: i32, dst: *mut u8, size: usize, offset: u64) -> isize {
    libc::pread(fd, dst as *mut libc::c_void, size, offset as libc::off_t)
}

/// Open a plain (cached) file and leak the fd. Close with `libc::close`.
pub fn open_baseline(path: &Path) -> io::Result<i32> {
    let file = std::fs::File::open(path)?;
    let fd = file.as_raw_fd();
    std::mem::forget(file);
    Ok(fd)
}

/// Open a file for streaming reads. Linux has no per-fd cache bypass short of
/// `O_DIRECT`, so this is a plain fd; callers should use [`drop_cache_range`]
/// after reads.
pub fn open_uncached(path: &Path) -> io::Result<i32> {
    open_direct(path)
}

/// Same as [`open_uncached`] (kept for API parity with the Windows backend,
/// where the direct variant additionally requires sector-aligned I/O).
pub fn open_direct(path: &Path) -> io::Result<i32> {
    let file = std::fs::File::open(path)?;
    let fd = file.as_raw_fd();
    std::mem::forget(file); // fd stays valid; closed via close_file
    Ok(fd)
}

/// Linux: drop pages we just read from the page cache (advisory).
pub fn drop_cache_range(_fd: i32, _offset: u64, _len: usize) {
    #[cfg(target_os = "linux")]
    unsafe {
        libc::posix_fadvise(
            _fd,
            _offset as libc::off_t,
            _len as libc::off_t,
            libc::POSIX_FADV_DONTNEED,
        );
    }
}

/// Anonymous memory reservation with page semantics.
/// Unix: `mmap(MAP_ANON | MAP_PRIVATE)`.
pub unsafe fn anon_alloc(size: usize) -> io::Result<*mut u8> {
    let p = libc::mmap(
        std::ptr::null_mut(),
        size,
        libc::PROT_READ | libc::PROT_WRITE,
        libc::MAP_ANON | libc::MAP_PRIVATE,
        -1,
        0,
    );
    if p == libc::MAP_FAILED {
        return Err(io::Error::last_os_error());
    }
    Ok(p as *mut u8)
}

/// Release an anonymous mapping made by [`anon_alloc`].
pub unsafe fn anon_free(ptr: *mut u8, size: usize) {
    if !ptr.is_null() {
        libc::munmap(ptr as *mut libc::c_void, size);
    }
}

/// Advise the kernel that a range can be reclaimed (`MADV_DONTNEED`;
/// `MADV_FREE` is not honoured by Linux reclaim the way Hypura needs).
pub unsafe fn advise_reclaimable(ptr: *mut u8, size: usize) {
    if !ptr.is_null() {
        #[cfg(target_os = "linux")]
        libc::madvise(ptr as *mut libc::c_void, size, libc::MADV_DONTNEED);
    }
}

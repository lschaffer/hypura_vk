//! Page-aligned allocation primitive.

/// Allocate `size` bytes with the given alignment (must be a power of two,
/// typically the OS page size). Returns a valid non-null pointer or panics /
/// errors on failure. Free with [`aligned_free`].
///
/// - Unix: `posix_memalign` + `free`
/// - Windows: `aligned_malloc` (`_aligned_malloc`) + `_aligned_free`
pub unsafe fn aligned_alloc(size: usize, alignment: usize) -> std::io::Result<*mut u8> {
    crate::platform::aligned_alloc_impl(size, alignment)
}

/// Free a pointer obtained from [`aligned_alloc`].
pub unsafe fn aligned_free(ptr: *mut u8) {
    crate::platform::aligned_free_impl(ptr)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrip() {
        unsafe {
            let p = aligned_alloc(4096, 4096).expect("alloc failed");
            assert!(!p.is_null());
            assert_eq!(p as usize % 4096, 0);
            *p = 0xAA;
            assert_eq!(*p, 0xAA);
            aligned_free(p);
        }
    }

    #[test]
    fn large_roundtrip() {
        unsafe {
            let size = 256 * 1024 * 1024;
            let p = aligned_alloc(size, 4096).expect("alloc failed");
            std::ptr::write_bytes(p, 0, size);
            aligned_free(p);
        }
    }
}

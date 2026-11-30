#![cfg(any(target_os = "windows", target_os = "macos"))]

use std::ffi::c_void;
use std::ptr;

use scan::memory::{Access, Address, MemoryError, MemoryMap, ProcessMemory};

/// Page protections the tests apply.
#[derive(Clone, Copy)]
enum Protection {
    ReadOnly,
    NoAccess,
    #[cfg(target_os = "windows")]
    Guarded,
}

#[cfg(target_os = "windows")]
mod platform {
    use std::ffi::c_void;
    use std::io;
    use std::mem::MaybeUninit;

    use windows::Win32::System::Memory::{
        VirtualAlloc, VirtualFree, VirtualProtect, MEM_COMMIT, MEM_RELEASE, MEM_RESERVE,
        PAGE_GUARD, PAGE_NOACCESS, PAGE_PROTECTION_FLAGS, PAGE_READONLY, PAGE_READWRITE,
    };
    use windows::Win32::System::SystemInformation::{GetSystemInfo, SYSTEM_INFO};

    use super::Protection;

    pub fn page_size() -> usize {
        let mut info = MaybeUninit::<SYSTEM_INFO>::uninit();
        // SAFETY: `info` is correctly sized writable output storage.
        unsafe { GetSystemInfo(info.as_mut_ptr()) };
        // SAFETY: GetSystemInfo initializes the complete structure.
        unsafe { info.assume_init() }.dwPageSize as usize
    }

    /// Maps fresh private read-write pages, returning null on failure.
    pub fn allocate(len: usize) -> *mut c_void {
        // SAFETY: requests a fresh private mapping with no address hint.
        unsafe { VirtualAlloc(None, len, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) }
    }

    /// # Safety
    ///
    /// The range must lie within a live allocation from [`allocate`].
    pub unsafe fn protect(
        address: *mut c_void,
        len: usize,
        protection: Protection,
    ) -> io::Result<()> {
        let protection = match protection {
            Protection::ReadOnly => PAGE_READONLY,
            Protection::NoAccess => PAGE_NOACCESS,
            Protection::Guarded => PAGE_READWRITE | PAGE_GUARD,
        };
        let mut old = PAGE_PROTECTION_FLAGS::default();
        // SAFETY: delegated to the caller.
        unsafe { VirtualProtect(address, len, protection, &mut old) }
            .map_err(|_| io::Error::last_os_error())
    }

    /// # Safety
    ///
    /// `base` must be a live allocation from [`allocate`], released once.
    pub unsafe fn free(base: *mut c_void, _len: usize) -> io::Result<()> {
        // SAFETY: delegated to the caller; MEM_RELEASE requires size zero.
        unsafe { VirtualFree(base, 0, MEM_RELEASE) }.map_err(|_| io::Error::last_os_error())
    }
}

#[cfg(target_os = "macos")]
mod platform {
    use std::ffi::c_void;
    use std::io;

    use super::Protection;

    pub fn page_size() -> usize {
        // SAFETY: sysconf has no pointer arguments or memory side effects.
        let page_size = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
        usize::try_from(page_size).expect("sysconf(_SC_PAGESIZE) failed")
    }

    /// Maps fresh private read-write pages, returning null on failure.
    pub fn allocate(len: usize) -> *mut c_void {
        // SAFETY: requests a fresh anonymous private mapping with no address hint.
        let base = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                len,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_PRIVATE | libc::MAP_ANON,
                -1,
                0,
            )
        };
        if base == libc::MAP_FAILED {
            std::ptr::null_mut()
        } else {
            base
        }
    }

    /// # Safety
    ///
    /// The range must lie within a live allocation from [`allocate`].
    pub unsafe fn protect(
        address: *mut c_void,
        len: usize,
        protection: Protection,
    ) -> io::Result<()> {
        let protection = match protection {
            Protection::ReadOnly => libc::PROT_READ,
            Protection::NoAccess => libc::PROT_NONE,
        };
        // SAFETY: delegated to the caller.
        let result = unsafe { libc::mprotect(address, len, protection) };
        if result == 0 {
            Ok(())
        } else {
            Err(io::Error::last_os_error())
        }
    }

    /// # Safety
    ///
    /// `base` must be a live allocation of `len` bytes from [`allocate`],
    /// released once.
    pub unsafe fn free(base: *mut c_void, len: usize) -> io::Result<()> {
        // SAFETY: delegated to the caller.
        let result = unsafe { libc::munmap(base, len) };
        if result == 0 {
            Ok(())
        } else {
            Err(io::Error::last_os_error())
        }
    }
}

/// Fresh private read-write pages, released on drop.
struct ScratchPages {
    base: *mut c_void,
    page_size: usize,
    pages: usize,
}

impl ScratchPages {
    fn new(pages: usize) -> Self {
        let page_size = platform::page_size();
        let len = page_size.checked_mul(pages).expect("scratch mapping size");
        let base = platform::allocate(len);
        assert!(
            !base.is_null(),
            "page allocation failed: {}",
            std::io::Error::last_os_error()
        );
        Self {
            base,
            page_size,
            pages,
        }
    }

    fn len(&self) -> usize {
        self.page_size * self.pages
    }

    fn address(&self, offset: usize) -> Address {
        assert!(offset < self.len());
        Address::new(self.base as usize + offset)
    }

    fn protect(&self, page: usize, protection: Protection) {
        assert!(page < self.pages);
        let address = self.base.wrapping_byte_add(page * self.page_size);
        // SAFETY: the requested page is contained by this live allocation.
        unsafe { platform::protect(address, self.page_size, protection) }
            .expect("page protection failed");
    }

    /// Unmaps the pages and returns their former base address.
    fn release(mut self) -> Address {
        let base = std::mem::replace(&mut self.base, ptr::null_mut());
        // SAFETY: `base` is this live allocation, and clearing the field keeps
        // drop from releasing it again.
        unsafe { platform::free(base, self.len()) }.expect("page release failed");
        Address::new(base as usize)
    }
}

impl Drop for ScratchPages {
    fn drop(&mut self) {
        if !self.base.is_null() {
            // SAFETY: this is the live allocation, released at most once.
            let _ = unsafe { platform::free(self.base, self.len()) };
        }
    }
}

#[test]
fn stable_readable_writable_page_supports_scoped_copies() {
    let pages = ScratchPages::new(1);
    let address = pages.address(0);
    let memory = ProcessMemory::new();
    let value = 0x1122_3344_5566_7788_u64;

    // SAFETY: the scratch allocation remains live, writable, and exclusively
    // controlled by this test for both copies.
    let copied = unsafe {
        memory.with_scope(|scope| {
            scope.write_bytes_from(address, &value.to_ne_bytes())?;
            scope.read_value::<u64>(address)
        })
    };

    assert_eq!(copied, Ok(value));
    let region = memory.region_containing(address).unwrap();
    assert!(region.access.contains(Access::READ | Access::WRITE));
}

#[test]
fn read_only_page_rejects_scoped_writes_before_copying() {
    let pages = ScratchPages::new(1);
    pages.protect(0, Protection::ReadOnly);
    let address = pages.address(0);
    let memory = ProcessMemory::new();
    let region = memory.region_containing(address).unwrap();

    assert!(region.access.contains(Access::READ));
    assert!(!region.access.contains(Access::WRITE));
    // SAFETY: the scratch page stays live and unchanged; the write must be
    // rejected by preflight rather than fault.
    let written = unsafe { memory.with_scope(|scope| scope.write_bytes_from(address, &[1])) };
    assert!(matches!(written, Err(MemoryError::PermissionDenied { .. })));
}

#[inline(never)]
fn executable_probe() {}

#[test]
fn executable_image_reports_execute_permission() {
    let address = Address::new(executable_probe as *const () as usize);
    let region = ProcessMemory::new().region_containing(address).unwrap();

    assert!(region.range.contains(address));
    assert!(region.access.contains(Access::EXECUTE));
}

#[test]
fn inaccessible_page_rejects_cross_boundary_scoped_reads() {
    let pages = ScratchPages::new(2);
    pages.protect(1, Protection::NoAccess);
    let inaccessible = pages.address(pages.page_size);
    let crossing = pages.address(pages.page_size - 1);
    let memory = ProcessMemory::new();

    let inaccessible_region = memory.region_containing(inaccessible).unwrap();
    assert!(inaccessible_region.access.is_empty());
    // SAFETY: both scratch pages stay live and unchanged; the read must be
    // rejected by preflight rather than fault.
    let read = unsafe { memory.with_scope(|scope| scope.read_value::<u16>(crossing)) };
    assert!(matches!(
        read,
        Err(MemoryError::PermissionDenied { address, .. }) if address == inaccessible
    ));
}

#[test]
fn released_page_is_reported_unmapped() {
    #[cfg(target_os = "macos")]
    {
        const ISOLATED: &str = "SCAN_ISOLATED_UNMAPPED_PAGE_TEST";
        if std::env::var_os(ISOLATED).is_none() {
            // After munmap, sibling tests and test-harness threads can reuse
            // the address for mappings or stack guards. Query in a separate
            // process running only this test, with no sibling test threads.
            let output = std::process::Command::new(std::env::current_exe().unwrap())
                .args([
                    "--exact",
                    "released_page_is_reported_unmapped",
                    "--test-threads=1",
                    "--nocapture",
                ])
                .env(ISOLATED, "1")
                .output()
                .expect("start isolated unmapped-page test");
            assert!(
                output.status.success(),
                "isolated unmapped-page test failed ({}):\n{}\n{}",
                output.status,
                String::from_utf8_lossy(&output.stdout),
                String::from_utf8_lossy(&output.stderr),
            );
            return;
        }
    }

    let address = ScratchPages::new(1).release();
    let result = ProcessMemory::new().region_containing(address);
    assert!(
        matches!(result, Err(MemoryError::Unmapped { address: rejected }) if rejected == address),
        "released address {address:?}: {result:?}"
    );
}

#[cfg(target_os = "windows")]
#[test]
fn guarded_page_rejects_scoped_reads_without_touching_it() {
    let pages = ScratchPages::new(1);
    pages.protect(0, Protection::Guarded);
    let address = pages.address(0);
    let memory = ProcessMemory::new();
    let region = memory.region_containing(address).unwrap();

    assert!(region.access.is_empty());
    // SAFETY: the scratch page stays live; the read must be rejected by
    // preflight, since touching a guard page would raise an exception.
    let read = unsafe { memory.with_scope(|scope| scope.read_value::<u8>(address)) };
    assert!(matches!(read, Err(MemoryError::PermissionDenied { .. })));
}

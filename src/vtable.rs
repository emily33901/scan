//! Discovery of C++ virtual-function tables.
//!
//! Vtables carry no length, so discovery walks function entries from the
//! address point until the first word that does not point into the module's
//! code section. That word is usually the next table's RTTI or offset-to-top
//! metadata, but can be arbitrary read-only data such as string bytes.
//! The object vptr, ABI prefix, and every function entry are copied into owned
//! storage.

use std::mem::size_of;

use thiserror::Error;

use crate::function::{ExecutableAddress, ExecutablePolicy, FunctionError};
use crate::memory::{Address, AddressRange, DirectMemoryAccess, DirectMemoryScope, MemoryError};

const WORD: usize = size_of::<usize>();

/// Supported 64-bit C++ ABI address-point layouts.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum CxxAbi {
    /// Microsoft x64: one complete-object-locator word precedes the table.
    Msvc64,
    /// Itanium x64: offset-to-top and type-info words precede the table.
    Itanium64,
}

impl CxxAbi {
    /// Number of pointer-sized words before the vtable address point.
    pub const fn prefix_words(self) -> usize {
        match self {
            Self::Msvc64 => 1,
            Self::Itanium64 => 2,
        }
    }

    /// ABI used by supported native hook targets.
    pub const fn native() -> Option<Self> {
        #[cfg(all(target_os = "windows", target_arch = "x86_64", target_env = "msvc"))]
        {
            Some(Self::Msvc64)
        }
        #[cfg(all(
            not(all(target_os = "windows", target_arch = "x86_64", target_env = "msvc")),
            target_os = "macos",
            any(target_arch = "x86_64", target_arch = "aarch64")
        ))]
        {
            Some(Self::Itanium64)
        }
        #[cfg(not(any(
            all(target_os = "windows", target_arch = "x86_64", target_env = "msvc"),
            all(
                target_os = "macos",
                any(target_arch = "x86_64", target_arch = "aarch64")
            )
        )))]
        {
            None
        }
    }
}

/// What to discover: the table layout, the slot the caller needs, and the code
/// section whose bounds delimit the table.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct VTableSpec {
    pub abi: CxxAbi,
    pub slot: usize,
    pub code_section: AddressRange,
}

/// Owned result of a vtable discovery operation.
#[derive(Clone, Debug)]
pub struct DiscoveredVTable {
    object: Address,
    address_point: Address,
    abi: CxxAbi,
    prefix: Box<[usize]>,
    entries: Box<[ExecutableAddress]>,
    requested_slot: usize,
}

impl DiscoveredVTable {
    pub const fn object(&self) -> Address {
        self.object
    }

    pub const fn address_point(&self) -> Address {
        self.address_point
    }

    pub const fn abi(&self) -> CxxAbi {
        self.abi
    }

    /// Copied ABI words in address order, from the lowest address to `-1`.
    pub fn prefix(&self) -> &[usize] {
        &self.prefix
    }

    /// Copied and validated function entries.
    pub fn entries(&self) -> &[ExecutableAddress] {
        &self.entries
    }

    pub const fn requested_slot(&self) -> usize {
        self.requested_slot
    }

    pub fn requested_entry(&self) -> &ExecutableAddress {
        // Construction checks the requested slot against the owned entry count.
        &self.entries[self.requested_slot]
    }
}

/// Identifies which copied vtable component failed.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum VTableRead {
    ObjectVptr,
    Prefix { index: usize },
    Entry { slot: usize },
}

/// Failures from vtable discovery.
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum VTableError {
    #[error("failed to copy {read:?}")]
    Read {
        read: VTableRead,
        #[source]
        source: MemoryError,
    },
    #[error("vtable entry {slot} at {address} failed executable validation")]
    InvalidExecutable {
        slot: usize,
        address: Address,
        #[source]
        source: FunctionError,
    },
    #[error("requested vtable slot {slot} is outside discovered length {len}")]
    SlotOutOfRange { slot: usize, len: usize },
}

/// Discovers and copies a vtable through an established direct-memory scope.
pub fn discover<M: DirectMemoryAccess + ?Sized>(
    scope: &DirectMemoryScope<'_, M>,
    object: Address,
    spec: VTableSpec,
) -> Result<DiscoveredVTable, VTableError> {
    let read_word = |address: Result<Address, MemoryError>, read| {
        address
            .and_then(|address| scope.read_value::<usize>(address))
            .map_err(|source| VTableError::Read { read, source })
    };

    let address_point = Address::new(read_word(Ok(object), VTableRead::ObjectVptr)?);

    let prefix_words = spec.abi.prefix_words();
    let prefix = (0..prefix_words)
        .map(|index| {
            let address = address_point.checked_sub((prefix_words - index) * WORD);
            read_word(address, VTableRead::Prefix { index })
        })
        .collect::<Result<_, _>>()?;

    let mut entries = Vec::new();
    loop {
        let slot = entries.len();
        let address = address_point.checked_add(slot * WORD);
        let entry = Address::new(read_word(address, VTableRead::Entry { slot })?);
        if !spec.code_section.contains(entry) {
            break;
        }

        let executable =
            ExecutableAddress::from_scope(scope, entry, ExecutablePolicy::AnyExecutable).map_err(
                |source| VTableError::InvalidExecutable {
                    slot,
                    address: entry,
                    source,
                },
            )?;
        entries.push(executable);
    }

    if spec.slot >= entries.len() {
        return Err(VTableError::SlotOutOfRange {
            slot: spec.slot,
            len: entries.len(),
        });
    }

    Ok(DiscoveredVTable {
        object,
        address_point,
        abi: spec.abi,
        prefix,
        entries: entries.into_boxed_slice(),
        requested_slot: spec.slot,
    })
}
#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicUsize, Ordering};

    use super::*;
    use crate::memory::{Access, MemoryMap, MemoryRegion, RegionKind, DEFAULT_MAX_REGIONS};

    const NEVER_FAIL: usize = usize::MAX;

    /// Word following a vtable in one Ableton binary: UTF-16 string data.
    const UTF16_TAIL: usize = 0x006e_0049_0070_006d;
    const FIRST: usize = 0x1000;
    const LAST: usize = 0x1fff;

    fn code_section() -> AddressRange {
        AddressRange::new(Address::new(FIRST), LAST - FIRST + 1).unwrap()
    }

    struct FakeMemory {
        regions: Vec<MemoryRegion>,
        reads: AtomicUsize,
        fail_read_at: usize,
    }

    impl FakeMemory {
        unsafe fn copy(&self, address: Address, output: &mut [u8]) -> Result<(), MemoryError> {
            let read = self.reads.fetch_add(1, Ordering::Relaxed);
            if read == self.fail_read_at {
                return Err(MemoryError::PartialRead {
                    expected: output.len(),
                    actual: 0,
                });
            }
            let range = address.checked_range(output.len())?;
            self.check_range(range, Access::READ, DEFAULT_MAX_REGIONS)?;
            // SAFETY: test regions are built only over the fixture's live Box
            // allocations, and check_range rejects every other source.
            unsafe {
                std::ptr::copy(
                    address.get() as *const u8,
                    output.as_mut_ptr(),
                    output.len(),
                )
            };
            Ok(())
        }
    }

    impl MemoryMap for FakeMemory {
        fn region_containing(&self, address: Address) -> Result<MemoryRegion, MemoryError> {
            self.regions
                .iter()
                .copied()
                .find(|region| region.contains(address))
                .ok_or(MemoryError::Unmapped { address })
        }
    }

    impl DirectMemoryAccess for FakeMemory {
        unsafe fn read_bytes_into(
            &self,
            address: Address,
            output: &mut [u8],
        ) -> Result<(), MemoryError> {
            // SAFETY: delegated to this test backend's caller.
            unsafe { self.copy(address, output) }
        }

        unsafe fn write_bytes_from(
            &self,
            address: Address,
            _bytes: &[u8],
        ) -> Result<(), MemoryError> {
            Err(MemoryError::PermissionDenied {
                address,
                required: Access::WRITE,
                actual: Access::READ,
            })
        }
    }

    struct Fixture {
        _layout: Box<[usize]>,
        _object: Box<usize>,
        memory: FakeMemory,
        object: Address,
        address_point: Address,
    }

    impl Fixture {
        /// Lays out `prefix` then `table`, mapping every table word that points
        /// into the code section as executable.
        fn new(prefix: &[usize], table: &[usize]) -> Self {
            let layout: Box<[usize]> = prefix.iter().chain(table).copied().collect();
            let address_point = Address::new(layout[prefix.len()..].as_ptr() as usize);
            let object = Box::new(address_point.get());
            let object_address = Address::new(&raw const *object as usize);

            let mut regions = vec![
                region(
                    Address::new(layout.as_ptr() as usize),
                    layout.len() * WORD,
                    Access::READ,
                ),
                region(object_address, WORD, Access::READ),
            ];
            regions.extend(
                table
                    .iter()
                    .map(|&word| Address::new(word))
                    .filter(|&entry| code_section().contains(entry))
                    .map(|entry| region(entry, 1, Access::READ | Access::EXECUTE)),
            );

            Self {
                _layout: layout,
                _object: object,
                memory: FakeMemory {
                    regions,
                    reads: AtomicUsize::new(0),
                    fail_read_at: NEVER_FAIL,
                },
                object: object_address,
                address_point,
            }
        }

        fn msvc(table: &[usize]) -> Self {
            Self::new(&[0xaaaa], table)
        }

        fn discover(&self, abi: CxxAbi, slot: usize) -> Result<DiscoveredVTable, VTableError> {
            let spec = VTableSpec {
                abi,
                slot,
                code_section: code_section(),
            };
            // SAFETY: every region describes a live fixture allocation.
            unsafe {
                crate::memory::with_direct_memory_scope(&self.memory, |scope| {
                    discover(scope, self.object, spec)
                })
            }
        }
    }

    fn region(start: Address, len: usize, access: Access) -> MemoryRegion {
        MemoryRegion {
            range: AddressRange::new(start, len).unwrap(),
            access,
            kind: RegionKind::Private,
            module: None,
        }
    }

    #[test]
    fn copies_prefix_and_entries_up_to_the_first_non_code_word() {
        let fixture = Fixture::msvc(&[FIRST, LAST, UTF16_TAIL]);
        let found = fixture.discover(CxxAbi::Msvc64, 1).unwrap();

        assert_eq!(found.address_point(), fixture.address_point);
        assert_eq!(found.prefix(), &[0xaaaa]);
        assert_eq!(found.entries().len(), 2);
        assert_eq!(found.requested_entry().address(), Address::new(LAST));
    }

    #[test]
    fn metadata_of_the_following_table_ends_the_walk() {
        // MSVC: next table's locator pointer. Itanium: next offset-to-top.
        for tail in [0xaaaa, 0, (-40isize) as usize] {
            let fixture = Fixture::msvc(&[FIRST, tail, LAST]);
            assert_eq!(
                fixture.discover(CxxAbi::Msvc64, 0).unwrap().entries().len(),
                1
            );
        }
    }

    #[test]
    fn copies_itanium_prefix() {
        let fixture = Fixture::new(&[0, 0xbbbb], &[FIRST, 0]);
        let found = fixture.discover(CxxAbi::Itanium64, 0).unwrap();
        assert_eq!(found.prefix(), &[0, 0xbbbb]);
        assert_eq!(found.entries().len(), 1);
    }

    #[test]
    fn requested_slot_must_have_been_discovered() {
        let fixture = Fixture::msvc(&[FIRST, LAST, UTF16_TAIL]);
        assert!(matches!(
            fixture.discover(CxxAbi::Msvc64, 2),
            Err(VTableError::SlotOutOfRange { slot: 2, len: 2 })
        ));
    }

    #[test]
    fn code_section_entry_must_be_executable() {
        let mut fixture = Fixture::msvc(&[FIRST, LAST, UTF16_TAIL]);
        fixture
            .memory
            .regions
            .iter_mut()
            .find(|region| region.contains(Address::new(LAST)))
            .unwrap()
            .access = Access::READ;

        assert!(matches!(
            fixture.discover(CxxAbi::Msvc64, 0),
            Err(VTableError::InvalidExecutable { slot: 1, address, .. })
                if address == Address::new(LAST)
        ));
    }

    #[test]
    fn table_running_off_its_mapping_is_a_read_error() {
        let fixture = Fixture::msvc(&[FIRST, LAST]);
        assert!(matches!(
            fixture.discover(CxxAbi::Msvc64, 0),
            Err(VTableError::Read {
                read: VTableRead::Entry { slot: 2 },
                ..
            })
        ));
    }

    #[test]
    fn propagates_a_partial_entry_read_with_context() {
        let mut fixture = Fixture::msvc(&[FIRST, UTF16_TAIL]);
        fixture.memory.fail_read_at = 2;
        assert!(matches!(
            fixture.discover(CxxAbi::Msvc64, 0),
            Err(VTableError::Read {
                read: VTableRead::Entry { slot: 0 },
                source: MemoryError::PartialRead { .. }
            })
        ));
    }
}

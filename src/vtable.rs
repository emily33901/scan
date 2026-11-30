//! C++ virtual-function table slots and table discovery.
//!
//! Vtables carry no length, so discovery walks function entries from the
//! address point until the first word that does not point into the module's
//! code section. That word is usually the next table's RTTI or offset-to-top
//! metadata, but can be arbitrary read-only data such as string bytes.
//! The ABI prefix and every function entry are copied into owned storage.

use std::mem::size_of;

use thiserror::Error;

use crate::function::{ExecutableAddress, ExecutablePolicy, FunctionError};
use crate::memory::{Address, AddressRange, DirectMemoryAccess, DirectMemoryScope, MemoryError};

const WORD: usize = size_of::<usize>();

/// A pointer-sized slot index in a virtual-function table.
#[derive(Clone, Copy, Debug, Default, Eq, Hash, Ord, PartialEq, PartialOrd)]
#[repr(transparent)]
pub struct VTableSlot(usize);

impl VTableSlot {
    pub const fn new(index: usize) -> Self {
        Self(index)
    }

    pub fn from_byte_offset(offset: usize) -> Result<Self, VTableError> {
        if offset % WORD != 0 {
            return Err(VTableError::MisalignedOffset {
                offset,
                pointer_width: WORD,
            });
        }
        Ok(Self(offset / WORD))
    }

    pub const fn index(self) -> usize {
        self.0
    }
}

/// Supported 64-bit C++ ABI address-point layouts.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
#[allow(dead_code, reason = "each target constructs only its native ABI")]
pub(crate) enum CxxAbi {
    /// Microsoft x64: one complete-object-locator word precedes the table.
    Msvc64,
    /// Itanium x64: offset-to-top and type-info words precede the table.
    Itanium64,
}

impl CxxAbi {
    /// Number of pointer-sized words before the vtable address point.
    pub(crate) const fn prefix_words(self) -> usize {
        match self {
            Self::Msvc64 => 1,
            Self::Itanium64 => 2,
        }
    }

    /// ABI used by supported native hook targets.
    pub(crate) const fn native() -> Option<Self> {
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

/// Owned result of a vtable discovery operation.
#[derive(Clone, Debug)]
pub(crate) struct DiscoveredVTable {
    address_point: Address,
    prefix: Box<[usize]>,
    entries: Box<[ExecutableAddress]>,
}

impl DiscoveredVTable {
    pub(crate) const fn address_point(&self) -> Address {
        self.address_point
    }

    /// Copied ABI words in address order, from the lowest address to `-1`.
    pub(crate) fn prefix(&self) -> &[usize] {
        &self.prefix
    }

    /// Copied and validated function entries.
    pub(crate) fn entries(&self) -> &[ExecutableAddress] {
        &self.entries
    }
}

/// Identifies which copied vtable component failed.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum VTableRead {
    Prefix { index: usize },
    Entry { slot: usize },
}

/// Failures from vtable slot conversion and discovery.
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum VTableError {
    #[error("vtable byte offset {offset} is not divisible by pointer width {pointer_width}")]
    MisalignedOffset { offset: usize, pointer_width: usize },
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
}

/// Copies the table at `address_point` through an established direct-memory
/// scope, ending at the first entry outside `code_section`.
pub(crate) fn discover<M: DirectMemoryAccess + ?Sized>(
    scope: &DirectMemoryScope<'_, M>,
    address_point: Address,
    abi: CxxAbi,
    code_section: AddressRange,
) -> Result<DiscoveredVTable, VTableError> {
    let read_word = |address: Result<Address, MemoryError>, read| {
        address
            .and_then(|address| scope.read_value::<usize>(address))
            .map_err(|source| VTableError::Read { read, source })
    };

    let prefix_words = abi.prefix_words();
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
        if !code_section.contains(entry) {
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

    Ok(DiscoveredVTable {
        address_point,
        prefix,
        entries: entries.into_boxed_slice(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::memory::testing::FakeMemory;
    use crate::memory::{with_direct_memory_scope, Access, PlatformOperation, RegionKind};

    /// Word following a vtable in one Ableton binary: UTF-16 string data.
    const UTF16_TAIL: usize = 0x006e_0049_0070_006d;
    const FIRST: usize = 0x1000;
    const LAST: usize = 0x1fff;
    const LAYOUT: usize = 0x8000;

    fn code_section() -> AddressRange {
        AddressRange::new(Address::new(FIRST), LAST - FIRST + 1).unwrap()
    }

    struct Fixture {
        memory: FakeMemory,
        address_point: Address,
    }

    impl Fixture {
        /// Lays out `prefix` then `table` at `LAYOUT`, mapping every table word
        /// that points into the code section as executable.
        fn new(prefix: &[usize], table: &[usize]) -> Self {
            let memory = FakeMemory::new();
            let words: Vec<usize> = prefix.iter().chain(table).copied().collect();
            map(&memory, LAYOUT, bytemuck::cast_slice(&words), Access::READ);
            for &entry in table
                .iter()
                .filter(|&&word| code_section().contains(Address::new(word)))
            {
                map(&memory, entry, &[0], Access::READ | Access::EXECUTE);
            }
            Self {
                memory,
                address_point: Address::new(LAYOUT + prefix.len() * WORD),
            }
        }

        fn msvc(table: &[usize]) -> Self {
            Self::new(&[0xaaaa], table)
        }

        fn discover(&self, abi: CxxAbi) -> Result<DiscoveredVTable, VTableError> {
            // SAFETY: FakeMemory copies only from its own synthetic storage.
            unsafe {
                with_direct_memory_scope(&self.memory, |scope| {
                    discover(scope, self.address_point, abi, code_section())
                })
            }
        }
    }

    fn map(memory: &FakeMemory, start: usize, bytes: &[u8], access: Access) {
        memory
            .map(
                Address::new(start),
                bytes,
                access,
                RegionKind::Private,
                None,
            )
            .unwrap();
    }

    #[test]
    fn slots_convert_from_pointer_aligned_byte_offsets() {
        assert_eq!(VTableSlot::from_byte_offset(WORD * 3).unwrap().index(), 3);
        assert!(matches!(
            VTableSlot::from_byte_offset(WORD + 1),
            Err(VTableError::MisalignedOffset { .. })
        ));
    }

    #[test]
    fn copies_prefix_and_entries_up_to_the_first_non_code_word() {
        let fixture = Fixture::msvc(&[FIRST, LAST, UTF16_TAIL]);
        let found = fixture.discover(CxxAbi::Msvc64).unwrap();

        assert_eq!(found.address_point(), fixture.address_point);
        assert_eq!(found.prefix(), &[0xaaaa]);
        assert_eq!(found.entries().len(), 2);
        assert_eq!(found.entries()[1].address(), Address::new(LAST));
    }

    #[test]
    fn metadata_of_the_following_table_ends_the_walk() {
        // MSVC: next table's locator pointer. Itanium: next offset-to-top.
        for tail in [0xaaaa, 0, (-40isize) as usize] {
            let fixture = Fixture::msvc(&[FIRST, tail, LAST]);
            assert_eq!(fixture.discover(CxxAbi::Msvc64).unwrap().entries().len(), 1);
        }
    }

    #[test]
    fn copies_itanium_prefix() {
        let fixture = Fixture::new(&[0, 0xbbbb], &[FIRST, 0]);
        let found = fixture.discover(CxxAbi::Itanium64).unwrap();
        assert_eq!(found.prefix(), &[0, 0xbbbb]);
        assert_eq!(found.entries().len(), 1);
    }

    #[test]
    fn code_section_entry_must_be_executable() {
        let fixture = Fixture::msvc(&[FIRST, LAST, UTF16_TAIL]);
        fixture
            .memory
            .set_access(Address::new(LAST), Access::READ)
            .unwrap();

        assert!(matches!(
            fixture.discover(CxxAbi::Msvc64),
            Err(VTableError::InvalidExecutable { slot: 1, address, .. })
                if address == Address::new(LAST)
        ));
    }

    #[test]
    fn table_running_off_its_mapping_is_a_read_error() {
        let fixture = Fixture::msvc(&[FIRST, LAST]);
        assert!(matches!(
            fixture.discover(CxxAbi::Msvc64),
            Err(VTableError::Read {
                read: VTableRead::Entry { slot: 2 },
                ..
            })
        ));
    }

    #[test]
    fn propagates_a_partial_entry_read_with_context() {
        let fixture = Fixture::msvc(&[FIRST, UTF16_TAIL]);
        // Read 1 copies the prefix word; read 2 is the first entry.
        fixture
            .memory
            .fail_on(
                PlatformOperation::Read,
                2,
                MemoryError::PartialRead {
                    expected: WORD,
                    actual: 0,
                },
            )
            .unwrap();
        assert!(matches!(
            fixture.discover(CxxAbi::Msvc64),
            Err(VTableError::Read {
                read: VTableRead::Entry { slot: 0 },
                source: MemoryError::PartialRead { .. }
            })
        ));
    }
}

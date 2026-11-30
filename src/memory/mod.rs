//! Checked address arithmetic and current-process memory access.
//!
//! Foreign memory is only ever copied, never borrowed, and only inside a scope.
//! [`ProcessMemory::with_scope`] (or [`with_direct_memory_scope`] for another
//! backend) hands a closure a [`DirectMemoryScope`]. That unsafe call is the
//! one place the caller promises what a mapping query can't prove: every range
//! the closure copies stays allocated, mapped, permitted, and initialized from
//! its preflight until its copy completes.
//!
//! Inside the scope every copy is safe to request. The scope first walks the
//! complete range through the backend's [`MemoryMap`], rejecting gaps,
//! missing permissions, and walks longer than a region bound, and only then
//! asks the [`DirectMemoryAccess`] backend for a raw byte copy. The scope's
//! lifetime brand keeps it, and anything borrowing it, inside the closure.

use std::fmt;
use std::marker::PhantomData;
use std::mem::{size_of, MaybeUninit};
use std::ptr;
use std::rc::Rc;

use bitflags::bitflags;
use thiserror::Error;

/// An address in the current process.
///
/// Zero is representable so that copied pointer values can be inspected before
/// an operation explicitly requires them to be non-null.
#[derive(Clone, Copy, Default, Eq, Hash, Ord, PartialEq, PartialOrd)]
#[repr(transparent)]
pub struct Address(usize);

impl Address {
    pub const NULL: Self = Self(0);

    pub const fn new(value: usize) -> Self {
        Self(value)
    }

    pub const fn get(self) -> usize {
        self.0
    }

    pub const fn is_null(self) -> bool {
        self.0 == 0
    }

    pub fn require_non_null(self) -> Result<Self, MemoryError> {
        if self.is_null() {
            Err(MemoryError::NullAddress)
        } else {
            Ok(self)
        }
    }

    pub fn checked_add(self, offset: usize) -> Result<Self, MemoryError> {
        self.0
            .checked_add(offset)
            .map(Self)
            .ok_or(MemoryError::AddressOverflow)
    }

    pub fn checked_sub(self, offset: usize) -> Result<Self, MemoryError> {
        self.0
            .checked_sub(offset)
            .map(Self)
            .ok_or(MemoryError::AddressOverflow)
    }

    pub fn checked_add_signed(self, offset: i64) -> Result<Self, MemoryError> {
        let magnitude =
            usize::try_from(offset.unsigned_abs()).map_err(|_| MemoryError::AddressOverflow)?;
        let value = if offset >= 0 {
            self.0.checked_add(magnitude)
        } else {
            self.0.checked_sub(magnitude)
        };
        value.map(Self).ok_or(MemoryError::AddressOverflow)
    }

    pub fn checked_range(self, len: usize) -> Result<AddressRange, MemoryError> {
        AddressRange::new(self, len)
    }

    pub fn is_aligned_to(self, alignment: usize) -> Result<bool, MemoryError> {
        validate_alignment(alignment)?;
        Ok(self.0 & (alignment - 1) == 0)
    }

    pub fn require_alignment(self, alignment: usize) -> Result<Self, MemoryError> {
        if self.is_aligned_to(alignment)? {
            Ok(self)
        } else {
            Err(MemoryError::Misaligned {
                address: self,
                alignment,
            })
        }
    }
}

impl From<usize> for Address {
    fn from(value: usize) -> Self {
        Self(value)
    }
}

impl From<Address> for usize {
    fn from(value: Address) -> Self {
        value.0
    }
}

impl fmt::Debug for Address {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Address({self:#x})")
    }
}

impl fmt::Display for Address {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{:#x}", self.0)
    }
}

impl fmt::LowerHex for Address {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::LowerHex::fmt(&self.0, f)
    }
}

/// A non-empty half-open address range.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub struct AddressRange {
    start: Address,
    end: Address,
}

impl AddressRange {
    pub fn new(start: Address, len: usize) -> Result<Self, MemoryError> {
        if len == 0 {
            return Err(MemoryError::ZeroLength);
        }
        let end = start.checked_add(len)?;
        Ok(Self { start, end })
    }

    pub fn from_bounds(start: Address, end: Address) -> Result<Self, MemoryError> {
        if end <= start {
            return if end == start {
                Err(MemoryError::ZeroLength)
            } else {
                Err(MemoryError::AddressOverflow)
            };
        }
        Ok(Self { start, end })
    }

    pub const fn start(self) -> Address {
        self.start
    }

    pub const fn end(self) -> Address {
        self.end
    }

    pub const fn len(self) -> usize {
        self.end.0 - self.start.0
    }

    pub const fn is_empty(self) -> bool {
        false
    }

    pub const fn contains(self, address: Address) -> bool {
        self.start.0 <= address.0 && address.0 < self.end.0
    }

    pub const fn contains_range(self, other: Self) -> bool {
        self.start.0 <= other.start.0 && other.end.0 <= self.end.0
    }

    pub const fn overlaps(self, other: Self) -> bool {
        self.start.0 < other.end.0 && other.start.0 < self.end.0
    }
}

bitflags! {
    /// Permissions required from or reported for a memory region.
    #[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
    pub struct Access: u8 {
        const READ = 1 << 0;
        const WRITE = 1 << 1;
        const EXECUTE = 1 << 2;
    }
}

/// Platform-neutral classification of a memory mapping.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum RegionKind {
    Private,
    Image,
    Mapped,
    Shared,
    Unknown,
}

/// Stable identity assigned to a discovered module snapshot.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
#[repr(transparent)]
pub struct ModuleId(pub u64);

/// A single contiguous memory mapping returned by a backend.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct MemoryRegion {
    pub range: AddressRange,
    pub access: Access,
    pub kind: RegionKind,
    pub module: Option<ModuleId>,
}

impl MemoryRegion {
    pub const fn contains(self, address: Address) -> bool {
        self.range.contains(address)
    }
}

#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum PlatformOperation {
    Query,
    Read,
    Write,
}

/// Failures produced by checked address and memory operations.
#[derive(Debug, Error, Clone, Eq, PartialEq)]
#[non_exhaustive]
pub enum MemoryError {
    #[error("null address is not valid for this operation")]
    NullAddress,
    #[error("address arithmetic overflow or underflow")]
    AddressOverflow,
    #[error("zero-length memory operations are not supported")]
    ZeroLength,
    #[error("alignment {alignment} is not a nonzero power of two")]
    InvalidAlignment { alignment: usize },
    #[error("address {address} is not aligned to {alignment}")]
    Misaligned { address: Address, alignment: usize },
    #[error("requested length {requested} exceeds limit {limit}")]
    LengthExceeded { requested: usize, limit: usize },
    #[error("range traversal exceeded its {limit}-region limit")]
    RegionLimitExceeded { limit: usize },
    #[error("address {address} is not mapped")]
    Unmapped { address: Address },
    #[error("range at {address} requires {required:?}, but region has {actual:?}")]
    PermissionDenied {
        address: Address,
        required: Access,
        actual: Access,
    },
    #[error("mapping query for {address} did not return a containing, advancing region")]
    NonProgressingRegion { address: Address },
    #[error("read transferred {actual} of {expected} bytes")]
    PartialRead { expected: usize, actual: usize },
    #[error("write transferred {actual} of {expected} bytes")]
    PartialWrite { expected: usize, actual: usize },
    #[error("source range {source_range:?} overlaps destination range {destination:?}")]
    OverlappingRanges {
        source_range: AddressRange,
        destination: AddressRange,
    },
    #[error("string was not terminated within {max_len} bytes")]
    UnterminatedString { max_len: usize },
    #[error("invalid value for {context}")]
    InvalidValue { context: &'static str },
    #[error("{operation:?} is unsupported on this platform")]
    UnsupportedPlatform { operation: PlatformOperation },
    #[error("platform {operation:?} failed with code {code}")]
    Platform {
        operation: PlatformOperation,
        code: i64,
    },
}

pub fn validate_alignment(alignment: usize) -> Result<(), MemoryError> {
    if alignment == 0 || !alignment.is_power_of_two() {
        Err(MemoryError::InvalidAlignment { alignment })
    } else {
        Ok(())
    }
}

/// Supplies point-in-time mapping information for current-process addresses.
pub trait MemoryMap: Send + Sync {
    fn region_containing(&self, address: Address) -> Result<MemoryRegion, MemoryError>;

    /// Checks that every byte of `range` is mapped with `required` access,
    /// walking at most `max_regions` mappings.
    fn check_range(
        &self,
        range: AddressRange,
        required: Access,
        max_regions: usize,
    ) -> Result<(), MemoryError> {
        RegionWalk::new(range, required, max_regions, |address| {
            self.region_containing(address)
        })
        .try_for_each(|chunk| chunk.map(drop))
    }
}

/// Walks the mappings covering a range in address order.
///
/// Each item is the part of the range inside one mapping that grants the
/// required access. The walk ends after the range is covered or at the first
/// error: a gap, a missing permission, a region that doesn't contain the
/// cursor, or more than `max_regions` mappings.
struct RegionWalk<F> {
    region_containing: F,
    required: Access,
    end: Address,
    cursor: Option<Address>,
    visited: usize,
    max_regions: usize,
}

impl<F> RegionWalk<F>
where
    F: FnMut(Address) -> Result<MemoryRegion, MemoryError>,
{
    fn new(
        range: AddressRange,
        required: Access,
        max_regions: usize,
        region_containing: F,
    ) -> Self {
        Self {
            region_containing,
            required,
            end: range.end(),
            cursor: Some(range.start()),
            visited: 0,
            max_regions,
        }
    }

    fn chunk_at(&mut self, cursor: Address) -> Result<AddressRange, MemoryError> {
        if self.visited == self.max_regions {
            return Err(MemoryError::RegionLimitExceeded {
                limit: self.max_regions,
            });
        }
        self.visited += 1;

        let region = (self.region_containing)(cursor)?;
        if !region.contains(cursor) {
            return Err(MemoryError::NonProgressingRegion { address: cursor });
        }
        if !region.access.contains(self.required) {
            return Err(MemoryError::PermissionDenied {
                address: cursor,
                required: self.required,
                actual: region.access,
            });
        }

        // Non-empty: the region contains the cursor, and the cursor is
        // always below the end of the walked range.
        Ok(AddressRange {
            start: cursor,
            end: region.range.end().min(self.end),
        })
    }
}

impl<F> Iterator for RegionWalk<F>
where
    F: FnMut(Address) -> Result<MemoryRegion, MemoryError>,
{
    type Item = Result<AddressRange, MemoryError>;

    fn next(&mut self) -> Option<Self::Item> {
        let cursor = self.cursor.take()?;
        let chunk = self.chunk_at(cursor);
        if let Ok(chunk) = chunk {
            self.cursor = (chunk.end() < self.end).then_some(chunk.end());
        }
        Some(chunk)
    }
}

/// Raw byte copies for a backend whose mappings [`MemoryMap`] describes.
///
/// Backends only copy. [`DirectMemoryScope`] owns preflight: each scoped copy
/// walks its complete range with [`MemoryMap::check_range`] first (bounded by
/// the caller's `max_regions` where an API takes one, [`DEFAULT_MAX_REGIONS`]
/// otherwise) and calls these methods only for a range that passed, so a
/// backend never re-walks it.
///
/// # Safety
///
/// Implementations must not construct references from `address`, and must
/// copy exactly the requested bytes or report an error.
pub trait DirectMemoryAccess: MemoryMap {
    /// Copies exactly `output.len()` bytes from `address` into `output`.
    ///
    /// # Safety
    ///
    /// The full source range must be mapped, readable, initialized, valid for
    /// raw copying, and properly synchronized through the operation.
    unsafe fn read_bytes_into(
        &self,
        address: Address,
        output: &mut [u8],
    ) -> Result<(), MemoryError>;

    /// Copies exactly `bytes.len()` bytes to `address`.
    ///
    /// # Safety
    ///
    /// The full destination range must be mapped, writable, valid for raw
    /// copying, and properly synchronized. Replacing the bytes must preserve
    /// all foreign program invariants.
    unsafe fn write_bytes_from(&self, address: Address, bytes: &[u8]) -> Result<(), MemoryError>;
}

/// Default bound for a complete-range mapping walk.
pub const DEFAULT_MAX_REGIONS: usize = 1_024;

/// The production memory backend for the current process.
#[derive(Clone, Copy, Debug, Default)]
pub struct ProcessMemory {
    _private: (),
}

impl ProcessMemory {
    pub const fn new() -> Self {
        Self { _private: () }
    }

    /// Runs `operation` with a direct-access scope over the current process.
    ///
    /// # Safety
    ///
    /// The contract of [`with_direct_memory_scope`] applies.
    pub unsafe fn with_scope<R>(
        &self,
        operation: impl for<'scope> FnOnce(&mut DirectMemoryScope<'scope, Self>) -> R,
    ) -> R {
        // SAFETY: delegated to this method's caller.
        unsafe { with_direct_memory_scope(self, operation) }
    }
}

impl DirectMemoryAccess for ProcessMemory {
    unsafe fn read_bytes_into(
        &self,
        address: Address,
        output: &mut [u8],
    ) -> Result<(), MemoryError> {
        // SAFETY: the caller keeps the source range mapped, readable, and
        // initialized through this overlap-tolerant byte copy.
        unsafe {
            ptr::copy(
                address.get() as *const u8,
                output.as_mut_ptr(),
                output.len(),
            )
        };
        Ok(())
    }

    unsafe fn write_bytes_from(&self, address: Address, bytes: &[u8]) -> Result<(), MemoryError> {
        // SAFETY: the caller keeps the destination range mapped and writable
        // and guarantees the semantic validity of the write.
        unsafe { ptr::copy(bytes.as_ptr(), address.get() as *mut u8, bytes.len()) };
        Ok(())
    }
}

#[cfg(not(any(target_os = "windows", target_os = "macos")))]
impl MemoryMap for ProcessMemory {
    fn region_containing(&self, _address: Address) -> Result<MemoryRegion, MemoryError> {
        Err(MemoryError::UnsupportedPlatform {
            operation: PlatformOperation::Query,
        })
    }
}

/// Runs `operation` in a fresh direct-access scope over `memory`.
///
/// The scope is invariant in its lifetime and can't leave `operation` or cross
/// threads. Every copy through it preflights its range against `memory`'s
/// mappings before the backend copies.
///
/// # Safety
///
/// Preflight is a snapshot, so the caller guarantees the rest: every range
/// `operation` copies, including ranges derived from copied data, must stay
/// allocated, mapped, permitted, initialized where read, valid for raw access,
/// and properly synchronized from its preflight until its copy completes.
pub unsafe fn with_direct_memory_scope<M, R>(
    memory: &M,
    operation: impl for<'scope> FnOnce(&mut DirectMemoryScope<'scope, M>) -> R,
) -> R
where
    M: DirectMemoryAccess + ?Sized,
{
    let mut scope = DirectMemoryScope {
        memory,
        _brand: PhantomData,
        _not_send_sync: PhantomData,
    };
    operation(&mut scope)
}

/// A non-escaping capability for checked direct access.
///
/// The higher-ranked scope brand prevents the scope from escaping:
///
/// ```compile_fail
/// use scan::memory::{DirectMemoryScope, ProcessMemory};
///
/// fn escape(memory: &ProcessMemory) -> &DirectMemoryScope<'static> {
///     unsafe { memory.with_scope(|scope| &*scope) }
/// }
/// ```
pub struct DirectMemoryScope<'scope, M: ?Sized = ProcessMemory> {
    memory: &'scope M,
    _brand: PhantomData<fn(&'scope ()) -> &'scope ()>,
    _not_send_sync: PhantomData<Rc<()>>,
}

impl<M: DirectMemoryAccess + ?Sized> DirectMemoryScope<'_, M> {
    pub const fn memory(&self) -> &M {
        self.memory
    }

    pub fn check_range(
        &self,
        range: AddressRange,
        required: Access,
        max_regions: usize,
    ) -> Result<(), MemoryError> {
        self.memory.check_range(range, required, max_regions)
    }

    /// Copies exactly `output.len()` bytes from a readable range.
    pub fn read_bytes_into(&self, address: Address, output: &mut [u8]) -> Result<(), MemoryError> {
        self.read_bytes_within(address, output, DEFAULT_MAX_REGIONS)
    }

    /// Like [`Self::read_bytes_into`], walking at most `max_regions` mappings.
    pub(crate) fn read_bytes_within(
        &self,
        address: Address,
        output: &mut [u8],
        max_regions: usize,
    ) -> Result<(), MemoryError> {
        let source = address.checked_range(output.len())?;
        self.check_range(source, Access::READ, max_regions)?;
        self.copy_checked(source, output)
    }

    /// Copies `source`, which the caller has just checked readable, into a
    /// buffer of the same length.
    fn copy_checked(&self, source: AddressRange, output: &mut [u8]) -> Result<(), MemoryError> {
        let destination = Address::new(output.as_mut_ptr() as usize).checked_range(output.len())?;
        if source.overlaps(destination) {
            return Err(MemoryError::OverlappingRanges {
                source_range: source,
                destination,
            });
        }
        // SAFETY: `source` passed preflight and the scope's creator keeps it
        // stable through the copy; it doesn't overlap the Rust output borrow.
        unsafe { self.memory.read_bytes_into(source.start(), output) }
    }

    /// Copies a value from a readable range.
    ///
    /// Types with invalid bit patterns are rejected at compile time:
    ///
    /// ```compile_fail
    /// use scan::memory::{Address, ProcessMemory};
    ///
    /// unsafe {
    ///     ProcessMemory::new().with_scope(|scope| {
    ///         let _: bool = scope.read_value(Address::new(1)).unwrap();
    ///     })
    /// }
    /// ```
    pub fn read_value<T: bytemuck::AnyBitPattern>(
        &self,
        address: Address,
    ) -> Result<T, MemoryError> {
        let mut value = MaybeUninit::<T>::uninit();
        // SAFETY: MaybeUninit<T> is writable byte storage of `size_of::<T>()`.
        let output = unsafe {
            std::slice::from_raw_parts_mut(value.as_mut_ptr().cast::<u8>(), size_of::<T>())
        };
        self.read_bytes_into(address, output)?;
        // SAFETY: the exact successful copy initialized every byte and T accepts
        // every initialized bit pattern.
        Ok(unsafe { value.assume_init() })
    }

    /// Copies a native-width pointer value without dereferencing it.
    pub fn read_address(&self, address: Address) -> Result<Address, MemoryError> {
        self.read_value::<usize>(address).map(Address::new)
    }

    /// Copies `bytes` to a writable range.
    ///
    /// # Safety
    ///
    /// Replacing these foreign bytes must preserve host program invariants.
    pub unsafe fn write_bytes_from(
        &mut self,
        address: Address,
        bytes: &[u8],
    ) -> Result<(), MemoryError> {
        let destination = address.checked_range(bytes.len())?;
        self.check_range(destination, Access::WRITE, DEFAULT_MAX_REGIONS)?;
        // SAFETY: `destination` passed preflight and the scope's creator keeps
        // it stable through the copy; semantic validity is delegated to this
        // method's caller.
        unsafe { self.memory.write_bytes_from(address, bytes) }
    }
}

#[cfg(any(test, feature = "test-support"))]
pub mod testing;

pub mod read;
pub use read::{ReadError, ReadLimits};

pub mod span;
pub use span::{EmptySpanPolicy, ForeignSpan, ForeignSpanError, ForeignVectorLayout};

#[cfg(target_os = "macos")]
mod macos;
#[cfg(target_os = "windows")]
mod windows;

#[cfg(test)]
mod tests {
    use super::testing::FakeMemory;
    use super::*;
    use proptest::prelude::*;

    #[test]
    fn checked_address_arithmetic_rejects_overflow() {
        assert_eq!(
            Address::new(usize::MAX).checked_add(1),
            Err(MemoryError::AddressOverflow)
        );
        assert_eq!(
            Address::NULL.checked_sub(1),
            Err(MemoryError::AddressOverflow)
        );
        assert_eq!(
            Address::NULL.checked_add_signed(-1),
            Err(MemoryError::AddressOverflow)
        );
    }

    #[test]
    fn ranges_are_non_empty_and_half_open() {
        assert_eq!(
            AddressRange::new(Address::new(4), 0),
            Err(MemoryError::ZeroLength)
        );
        let range = AddressRange::new(Address::new(4), 4).unwrap();
        assert!(range.contains(Address::new(4)));
        assert!(range.contains(Address::new(7)));
        assert!(!range.contains(Address::new(8)));
    }

    #[test]
    fn alignment_must_be_a_nonzero_power_of_two() {
        assert_eq!(
            Address::new(8).is_aligned_to(0),
            Err(MemoryError::InvalidAlignment { alignment: 0 })
        );
        assert_eq!(
            Address::new(8).is_aligned_to(3),
            Err(MemoryError::InvalidAlignment { alignment: 3 })
        );
        assert!(Address::new(8).is_aligned_to(8).unwrap());
        assert!(!Address::new(9).is_aligned_to(8).unwrap());
    }

    /// Maps zero-filled regions given as `(start, len, access)`.
    fn regions(layout: &[(usize, usize, Access)]) -> FakeMemory {
        let memory = FakeMemory::new();
        for &(start, len, access) in layout {
            memory
                .map(
                    Address::new(start),
                    vec![0; len],
                    access,
                    RegionKind::Private,
                    None,
                )
                .unwrap();
        }
        memory
    }

    #[test]
    fn complete_range_walks_adjacent_regions() {
        let map = regions(&[
            (0x1000, 0x10, Access::READ),
            (0x1010, 0x10, Access::READ | Access::WRITE),
        ]);
        let requested = AddressRange::new(Address::new(0x1008), 0x18).unwrap();
        assert_eq!(map.check_range(requested, Access::READ, 2), Ok(()));
        assert_eq!(
            map.check_range(requested, Access::WRITE, 2),
            Err(MemoryError::PermissionDenied {
                address: Address::new(0x1008),
                required: Access::WRITE,
                actual: Access::READ,
            })
        );
    }

    #[test]
    fn complete_range_rejects_gaps_and_region_limit() {
        let map = regions(&[(0x1000, 0x10, Access::READ), (0x1020, 0x10, Access::READ)]);
        let requested = AddressRange::new(Address::new(0x1008), 0x20).unwrap();
        assert_eq!(
            map.check_range(requested, Access::READ, 2),
            Err(MemoryError::Unmapped {
                address: Address::new(0x1010)
            })
        );

        let adjacent = regions(&[(0x1000, 0x10, Access::READ), (0x1010, 0x10, Access::READ)]);
        let requested = AddressRange::new(Address::new(0x1008), 0x10).unwrap();
        assert_eq!(
            adjacent.check_range(requested, Access::READ, 1),
            Err(MemoryError::RegionLimitExceeded { limit: 1 })
        );
        assert_eq!(
            adjacent.check_range(requested, Access::READ, 0),
            Err(MemoryError::RegionLimitExceeded { limit: 0 })
        );
    }

    #[test]
    fn scoped_reads_preflight_before_the_backend_copies() {
        let memory = regions(&[(0x1000, 4, Access::READ), (0x1004, 4, Access::empty())]);
        let result = unsafe {
            with_direct_memory_scope(&memory, |scope| {
                scope.read_value::<u64>(Address::new(0x1000))
            })
        };

        assert_eq!(
            result,
            Err(MemoryError::PermissionDenied {
                address: Address::new(0x1004),
                required: Access::READ,
                actual: Access::empty(),
            })
        );
        let log: Vec<_> = memory
            .access_log()
            .iter()
            .map(|entry| (entry.operation, entry.address))
            .collect();
        assert_eq!(
            log,
            [
                (PlatformOperation::Query, Address::new(0x1000)),
                (PlatformOperation::Query, Address::new(0x1004)),
            ]
        );
    }

    #[test]
    fn scoped_copy_reads_owned_values() {
        let memory = FakeMemory::new();
        memory
            .map(
                Address::new(0x1000),
                0x1122_3344_u32.to_ne_bytes(),
                Access::READ,
                RegionKind::Private,
                None,
            )
            .unwrap();
        let copied = unsafe {
            with_direct_memory_scope(&memory, |scope| {
                scope.read_value::<u32>(Address::new(0x1000))
            })
        };
        assert_eq!(copied, Ok(0x1122_3344));
    }

    #[test]
    fn scoped_copy_rejects_output_overlap() {
        // The fake never dereferences, so a mapping at the output buffer's own
        // address is only a number; the scope must still refuse the overlap.
        let mut bytes = [1_u8, 2, 3, 4];
        let address = Address::new(bytes.as_ptr() as usize);
        let memory = regions(&[(address.get(), bytes.len(), Access::READ)]);
        let result = unsafe {
            with_direct_memory_scope(&memory, |scope| scope.read_bytes_into(address, &mut bytes))
        };
        assert!(matches!(result, Err(MemoryError::OverlappingRanges { .. })));
    }

    #[cfg(any(target_os = "windows", target_os = "macos"))]
    #[test]
    fn process_memory_copies_stable_values_through_a_scope() {
        let mut value = 0x0102_0304_u32;
        let address = Address::new(&raw mut value as usize);
        // SAFETY: `value` stays live, initialized, and exclusively accessed by
        // this scope for both copies, and every bit pattern is a valid `u32`.
        let copied = unsafe {
            ProcessMemory::new().with_scope(|scope| {
                scope.write_bytes_from(address, &9_u32.to_ne_bytes())?;
                scope.read_value::<u32>(address)
            })
        };
        assert_eq!(copied, Ok(9));
    }

    proptest! {
        #[test]
        fn checked_add_matches_wide_integer_model(base: usize, offset: usize) {
            let expected = (base as u128)
                .checked_add(offset as u128)
                .filter(|value| *value <= usize::MAX as u128)
                .map(|value| value as usize);
            let actual = Address::new(base).checked_add(offset).ok().map(Address::get);
            prop_assert_eq!(actual, expected);
        }

        #[test]
        fn checked_sub_matches_wide_integer_model(base: usize, offset: usize) {
            let expected = (base as u128)
                .checked_sub(offset as u128)
                .map(|value| value as usize);
            let actual = Address::new(base).checked_sub(offset).ok().map(Address::get);
            prop_assert_eq!(actual, expected);
        }

        #[test]
        fn checked_signed_add_matches_wide_integer_model(base: usize, offset: i64) {
            let expected = (base as i128)
                .checked_add(offset as i128)
                .filter(|value| *value >= 0 && *value <= usize::MAX as i128)
                .map(|value| value as usize);
            let actual = Address::new(base)
                .checked_add_signed(offset)
                .ok()
                .map(Address::get);
            prop_assert_eq!(actual, expected);
        }

        #[test]
        fn ranges_match_half_open_wide_model(start: usize, len in 0usize..4096, probe: usize) {
            let expected_end = (start as u128)
                .checked_add(len as u128)
                .filter(|end| len != 0 && *end <= usize::MAX as u128);
            let actual = AddressRange::new(Address::new(start), len);
            match expected_end {
                Some(end) => {
                    let range = actual.expect("wide model predicted a representable range");
                    prop_assert_eq!(range.end().get(), end as usize);
                    let expected_contains = start <= probe && (probe as u128) < end;
                    prop_assert_eq!(range.contains(Address::new(probe)), expected_contains);
                }
                None => prop_assert!(actual.is_err()),
            }
        }
    }
}

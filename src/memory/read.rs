//! Bounded copied reads into owned storage.

use std::collections::TryReserveError;

use thiserror::Error;

use super::{Access, Address, DirectMemoryAccess, DirectMemoryScope, MemoryError, RegionWalk};

/// Caller-controlled bounds for an allocating memory read.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ReadLimits {
    /// Largest owned buffer a read may allocate.
    pub max_allocation: usize,
    /// Largest number of mappings a read may traverse.
    pub max_regions: usize,
}

impl ReadLimits {
    pub const fn new(max_allocation: usize, max_regions: usize) -> Self {
        Self {
            max_allocation,
            max_regions,
        }
    }

    /// Reserves an empty buffer able to hold `len` bytes.
    fn reserve(self, len: usize) -> Result<Vec<u8>, ReadError> {
        if len > self.max_allocation {
            return Err(MemoryError::LengthExceeded {
                requested: len,
                limit: self.max_allocation,
            }
            .into());
        }
        let mut bytes = Vec::new();
        bytes
            .try_reserve_exact(len)
            .map_err(|source| ReadError::Allocation {
                requested: len,
                source,
            })?;
        Ok(bytes)
    }
}

/// Failure from a bounded read which may allocate owned storage.
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum ReadError {
    #[error(transparent)]
    Memory(#[from] MemoryError),
    #[error("failed to reserve {requested} bytes for a copied memory read")]
    Allocation {
        requested: usize,
        #[source]
        source: TryReserveError,
    },
}

impl<M: DirectMemoryAccess + ?Sized> DirectMemoryScope<'_, M> {
    /// Copies a bounded range into owned storage.
    pub fn read_owned_bytes(
        &self,
        address: Address,
        len: usize,
        limits: ReadLimits,
    ) -> Result<Vec<u8>, ReadError> {
        let mut bytes = limits.reserve(len)?;
        bytes.resize(len, 0);
        self.read_bytes_within(address, &mut bytes, limits.max_regions)?;
        Ok(bytes)
    }

    /// Copies a bounded, NUL-terminated byte string, excluding the NUL.
    ///
    /// The string may end before `max_len` and before the mapping that would
    /// cover all of it, so each mapping is checked and copied in turn.
    pub fn read_c_string_bytes(
        &self,
        address: Address,
        max_len: usize,
        limits: ReadLimits,
    ) -> Result<Vec<u8>, ReadError> {
        let mut bytes = limits.reserve(max_len)?;
        let range = address.checked_range(max_len)?;
        let chunks = RegionWalk::new(range, Access::READ, limits.max_regions, |address| {
            self.memory().region_containing(address)
        });

        for chunk in chunks {
            let chunk = chunk?;
            let start = bytes.len();
            bytes.resize(start + chunk.len(), 0);
            self.copy_checked(chunk, &mut bytes[start..])?;

            if let Some(nul) = bytes[start..].iter().position(|&byte| byte == 0) {
                bytes.truncate(start + nul);
                return Ok(bytes);
            }
        }

        Err(MemoryError::UnterminatedString { max_len }.into())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::memory::testing::FakeMemory;
    use crate::memory::{with_direct_memory_scope, PlatformOperation, RegionKind};

    const BASE: Address = Address::new(0x1000);
    const LIMITS: ReadLimits = ReadLimits::new(64, 4);

    fn scoped<R>(
        memory: &FakeMemory,
        operation: impl FnOnce(&DirectMemoryScope<'_, FakeMemory>) -> R,
    ) -> R {
        // SAFETY: FakeMemory copies only from its own synthetic storage.
        unsafe { with_direct_memory_scope(memory, |scope| operation(scope)) }
    }

    /// Maps `bytes` at `BASE` as two readable regions split at `split`.
    fn segmented(bytes: &[u8], split: usize) -> FakeMemory {
        let memory = FakeMemory::new();
        let (head, tail) = bytes.split_at(split);
        let tail_start = BASE.checked_add(split).unwrap();
        for (start, part) in [(BASE, head), (tail_start, tail)] {
            if !part.is_empty() {
                memory
                    .map(start, part, Access::READ, RegionKind::Private, None)
                    .unwrap();
            }
        }
        memory
    }

    fn at(offset: usize) -> Address {
        BASE.checked_add(offset).unwrap()
    }

    #[test]
    fn reads_unaligned_values_across_mappings() {
        let mut bytes = vec![0xff];
        bytes.extend_from_slice(&0x1122_3344_u32.to_ne_bytes());
        bytes.extend_from_slice(&0usize.to_ne_bytes());
        bytes.extend_from_slice(b"hello\0");
        let memory = segmented(&bytes, 3);

        scoped(&memory, |scope| {
            assert_eq!(scope.read_value::<u32>(at(1)).unwrap(), 0x1122_3344);
            assert_eq!(scope.read_address(at(5)).unwrap(), Address::NULL);
            assert_eq!(
                scope
                    .read_owned_bytes(at(1), 4, ReadLimits::new(4, 2))
                    .unwrap(),
                0x1122_3344_u32.to_ne_bytes()
            );
            let string = at(5 + size_of::<usize>());
            assert_eq!(
                scope
                    .read_c_string_bytes(string, 6, ReadLimits::new(6, 1))
                    .unwrap(),
                b"hello"
            );
        });
    }

    #[test]
    fn owned_reads_honor_the_region_limit() {
        let memory = segmented(b"abcdef", 3);
        assert!(matches!(
            scoped(&memory, |scope| scope.read_owned_bytes(
                BASE,
                6,
                ReadLimits::new(6, 1)
            )),
            Err(ReadError::Memory(MemoryError::RegionLimitExceeded {
                limit: 1
            }))
        ));
    }

    #[test]
    fn reports_partial_bounded_string_copy() {
        let memory = segmented(b"abc\0", 4);
        memory.partial_on(PlatformOperation::Read, 1, 2).unwrap();

        assert!(matches!(
            scoped(&memory, |scope| scope.read_c_string_bytes(
                BASE,
                4,
                ReadLimits::new(4, 1)
            )),
            Err(ReadError::Memory(MemoryError::PartialRead {
                expected: 4,
                actual: 2
            }))
        ));
    }

    #[test]
    fn allocation_is_checked_before_copy() {
        let memory = segmented(b"abcdef", 3);
        let error = scoped(&memory, |scope| {
            scope.read_owned_bytes(BASE, 6, ReadLimits::new(5, 2))
        })
        .unwrap_err();
        assert!(matches!(
            error,
            ReadError::Memory(MemoryError::LengthExceeded {
                requested: 6,
                limit: 5
            })
        ));
        assert!(memory.access_log().is_empty());
    }

    #[test]
    fn c_string_can_end_at_or_cross_a_mapping_boundary() {
        let ending = segmented(b"abc\0tail", 4);
        let crossing = segmented(b"abcdef\0tail", 3);

        assert_eq!(
            scoped(&ending, |scope| scope.read_c_string_bytes(BASE, 4, LIMITS)).unwrap(),
            b"abc"
        );
        assert_eq!(
            scoped(&crossing, |scope| scope
                .read_c_string_bytes(BASE, 8, LIMITS))
            .unwrap(),
            b"abcdef"
        );
    }

    #[test]
    fn c_string_supports_empty_and_one_byte_values() {
        let memory = segmented(b"\0x\0", 1);
        scoped(&memory, |scope| {
            assert_eq!(scope.read_c_string_bytes(BASE, 3, LIMITS).unwrap(), b"");
            assert_eq!(scope.read_c_string_bytes(at(1), 2, LIMITS).unwrap(), b"x");
        });
    }

    #[test]
    fn c_string_reports_unterminated_and_region_limit() {
        let memory = segmented(b"abcdef", 3);
        scoped(&memory, |scope| {
            assert!(matches!(
                scope.read_c_string_bytes(BASE, 6, LIMITS),
                Err(ReadError::Memory(MemoryError::UnterminatedString {
                    max_len: 6
                }))
            ));
            assert!(matches!(
                scope.read_c_string_bytes(BASE, 6, ReadLimits::new(6, 1)),
                Err(ReadError::Memory(MemoryError::RegionLimitExceeded {
                    limit: 1
                }))
            ));
        });
    }
}

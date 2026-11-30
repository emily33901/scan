//! Validated, non-borrowing views of foreign contiguous containers.

use std::mem::{align_of, size_of};

use thiserror::Error;

use super::{
    validate_alignment, Access, Address, DirectMemoryAccess, DirectMemoryScope, MemoryError,
    DEFAULT_MAX_REGIONS,
};

/// Accepted representations of an empty foreign vector.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum EmptySpanPolicy {
    /// Accept either all-null metadata or equal, non-null begin/end pointers.
    #[default]
    AllowNullOrNonNull,
    /// Require every present pointer field to be null.
    RequireNull,
    /// Require non-null begin/end pointers and every present pointer non-null.
    RequireNonNull,
}

/// Describes the pointer fields and element contract of a foreign vector.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ForeignVectorLayout {
    pub begin_offset: i64,
    pub end_offset: i64,
    pub capacity_offset: Option<i64>,
    pub element_size: usize,
    pub element_alignment: usize,
    pub max_elements: usize,
    pub empty_policy: EmptySpanPolicy,
}

/// A validated snapshot of foreign vector metadata.
///
/// This type deliberately does not borrow or confer reference validity on the
/// element storage. Reconstruct it to refresh the container metadata.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ForeignSpan {
    begin: Address,
    byte_len: usize,
    element_size: usize,
    element_alignment: usize,
    access: Access,
}

impl ForeignSpan {
    /// Copies and validates vector metadata under an established direct scope.
    pub fn from_scope<M: DirectMemoryAccess + ?Sized>(
        scope: &DirectMemoryScope<'_, M>,
        vector: Address,
        layout: ForeignVectorLayout,
        access: Access,
    ) -> Result<Self, ForeignSpanError> {
        let read_pointer = |offset: i64, field: &'static str| {
            vector
                .checked_add_signed(offset)
                .and_then(|address| scope.read_address(address))
                .map_err(|source| ForeignSpanError::Metadata { field, source })
        };
        let begin = read_pointer(layout.begin_offset, "begin")?;
        let end = read_pointer(layout.end_offset, "end")?;
        let capacity = layout
            .capacity_offset
            .map(|offset| read_pointer(offset, "capacity"))
            .transpose()?;
        Self::validate(scope, begin, end, capacity, layout, access)
    }

    fn validate<M: DirectMemoryAccess + ?Sized>(
        scope: &DirectMemoryScope<'_, M>,
        begin: Address,
        end: Address,
        capacity: Option<Address>,
        layout: ForeignVectorLayout,
        access: Access,
    ) -> Result<Self, ForeignSpanError> {
        if layout.element_size == 0 {
            return Err(ForeignSpanError::ZeroElementSize);
        }
        validate_alignment(layout.element_alignment)?;
        let empty = Self {
            begin,
            byte_len: 0,
            element_size: layout.element_size,
            element_alignment: layout.element_alignment,
            access,
        };

        let pointers = [Some(begin), Some(end), capacity];
        let all_null = pointers.iter().flatten().all(|pointer| pointer.is_null());
        let any_null = pointers.iter().flatten().any(|pointer| pointer.is_null());
        if any_null && !all_null {
            return Err(ForeignSpanError::MixedNullMetadata);
        }
        if all_null {
            return match layout.empty_policy {
                EmptySpanPolicy::RequireNonNull => Err(ForeignSpanError::EmptyPolicyViolation {
                    policy: layout.empty_policy,
                }),
                _ => Ok(empty),
            };
        }
        if layout.empty_policy == EmptySpanPolicy::RequireNull && begin == end {
            return Err(ForeignSpanError::EmptyPolicyViolation {
                policy: layout.empty_policy,
            });
        }

        let byte_len = end
            .get()
            .checked_sub(begin.get())
            .ok_or(ForeignSpanError::ReversedPointers { begin, end })?;
        if let Some(capacity) = capacity {
            if capacity < end {
                return Err(ForeignSpanError::CapacityBeforeEnd { end, capacity });
            }
            let capacity_bytes = capacity.get() - begin.get();
            if capacity_bytes % layout.element_size != 0 {
                return Err(ForeignSpanError::IndivisibleCapacity {
                    bytes: capacity_bytes,
                    element_size: layout.element_size,
                });
            }
            let capacity_elements = capacity_bytes / layout.element_size;
            if capacity_elements > layout.max_elements {
                return Err(ForeignSpanError::ElementLimitExceeded {
                    elements: capacity_elements,
                    limit: layout.max_elements,
                });
            }
        }
        if byte_len % layout.element_size != 0 {
            return Err(ForeignSpanError::IndivisibleLength {
                bytes: byte_len,
                element_size: layout.element_size,
            });
        }
        for pointer in pointers.into_iter().flatten() {
            pointer.require_alignment(layout.element_alignment)?;
        }

        let span = Self { byte_len, ..empty };
        if span.len() > layout.max_elements {
            return Err(ForeignSpanError::ElementLimitExceeded {
                elements: span.len(),
                limit: layout.max_elements,
            });
        }
        if byte_len != 0 {
            scope.check_range(begin.checked_range(byte_len)?, access, DEFAULT_MAX_REGIONS)?;
        }
        Ok(span)
    }

    pub const fn len(self) -> usize {
        self.byte_len / self.element_size
    }

    pub const fn is_empty(self) -> bool {
        self.byte_len == 0
    }

    pub const fn byte_len(self) -> usize {
        self.byte_len
    }

    /// Copies one element under an established direct scope.
    pub fn read_scoped<T: bytemuck::AnyBitPattern, M: DirectMemoryAccess + ?Sized>(
        self,
        scope: &DirectMemoryScope<'_, M>,
        index: usize,
    ) -> Result<T, ForeignSpanError> {
        let address = self.element_address::<T>(index, Access::READ)?;
        Ok(scope.read_value(address)?)
    }

    /// Performs one exact scoped transfer for the entire span.
    ///
    /// # Safety
    ///
    /// Replacing all element bytes must preserve host program invariants.
    pub unsafe fn write_all_scoped<M: DirectMemoryAccess + ?Sized>(
        self,
        scope: &mut DirectMemoryScope<'_, M>,
        bytes: &[u8],
    ) -> Result<(), ForeignSpanError> {
        self.check_access(Access::WRITE)?;
        if bytes.len() != self.byte_len {
            return Err(ForeignSpanError::BulkLengthMismatch {
                expected: self.byte_len,
                actual: bytes.len(),
            });
        }
        if bytes.is_empty() {
            return Ok(());
        }
        // SAFETY: the transfer exactly covers the span validated as writable,
        // and the caller guarantees that replacing all element bytes preserves
        // host invariants.
        unsafe { scope.write_bytes_from(self.begin, bytes) }?;
        Ok(())
    }

    fn element_address<T>(
        self,
        index: usize,
        required: Access,
    ) -> Result<Address, ForeignSpanError> {
        self.check_type::<T>()?;
        self.check_access(required)?;
        if index >= self.len() {
            return Err(ForeignSpanError::IndexOutOfBounds {
                index,
                len: self.len(),
            });
        }
        // `index * element_size` is below `byte_len`, so it can't overflow.
        Ok(self.begin.checked_add(index * self.element_size)?)
    }

    fn check_type<T>(self) -> Result<(), ForeignSpanError> {
        let actual_size = size_of::<T>();
        if actual_size != self.element_size {
            return Err(ForeignSpanError::ElementSizeMismatch {
                declared: self.element_size,
                actual: actual_size,
            });
        }
        // Both alignments are powers of two.
        let actual_alignment = align_of::<T>();
        if self.element_alignment % actual_alignment != 0 {
            return Err(ForeignSpanError::ElementAlignmentMismatch {
                declared: self.element_alignment,
                required: actual_alignment,
            });
        }
        Ok(())
    }

    fn check_access(self, required: Access) -> Result<(), ForeignSpanError> {
        if self.access.contains(required) {
            Ok(())
        } else {
            Err(ForeignSpanError::AccessNotValidated {
                required,
                validated: self.access,
            })
        }
    }
}

/// Errors produced while validating or accessing a foreign span.
#[derive(Clone, Debug, Eq, Error, PartialEq)]
#[non_exhaustive]
pub enum ForeignSpanError {
    #[error("failed to read foreign vector {field} metadata")]
    Metadata {
        field: &'static str,
        #[source]
        source: MemoryError,
    },
    #[error("foreign span memory validation failed")]
    Memory(#[from] MemoryError),
    #[error("foreign vector element size must be nonzero")]
    ZeroElementSize,
    #[error("foreign vector metadata mixes null and non-null pointers")]
    MixedNullMetadata,
    #[error("empty vector metadata violates {policy:?}")]
    EmptyPolicyViolation { policy: EmptySpanPolicy },
    #[error("foreign vector end {end} precedes begin {begin}")]
    ReversedPointers { begin: Address, end: Address },
    #[error("foreign vector capacity {capacity} precedes end {end}")]
    CapacityBeforeEnd { end: Address, capacity: Address },
    #[error("foreign vector length {bytes} is not divisible by element size {element_size}")]
    IndivisibleLength { bytes: usize, element_size: usize },
    #[error("foreign vector capacity {bytes} is not divisible by element size {element_size}")]
    IndivisibleCapacity { bytes: usize, element_size: usize },
    #[error("foreign span contains {elements} elements, exceeding limit {limit}")]
    ElementLimitExceeded { elements: usize, limit: usize },
    #[error("typed access size {actual} does not match declared element size {declared}")]
    ElementSizeMismatch { declared: usize, actual: usize },
    #[error("declared alignment {declared} does not satisfy typed alignment {required}")]
    ElementAlignmentMismatch { declared: usize, required: usize },
    #[error("element index {index} is outside span length {len}")]
    IndexOutOfBounds { index: usize, len: usize },
    #[error("span was validated for {validated:?}, not required access {required:?}")]
    AccessNotValidated { required: Access, validated: Access },
    #[error("bulk write length {actual} does not equal span byte length {expected}")]
    BulkLengthMismatch { expected: usize, actual: usize },
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::memory::testing::FakeMemory;
    use crate::memory::{with_direct_memory_scope, PlatformOperation, RegionKind};

    const VECTOR: Address = Address::new(0x1000);
    const ELEMENTS: usize = 0x2000;

    fn scoped<R>(
        memory: &FakeMemory,
        operation: impl FnOnce(&mut DirectMemoryScope<'_, FakeMemory>) -> R,
    ) -> R {
        // SAFETY: FakeMemory copies only to and from its own synthetic storage.
        unsafe { with_direct_memory_scope(memory, operation) }
    }

    fn span_from(
        memory: &FakeMemory,
        layout: ForeignVectorLayout,
        access: Access,
    ) -> Result<ForeignSpan, ForeignSpanError> {
        scoped(memory, |scope| {
            ForeignSpan::from_scope(scope, VECTOR, layout, access)
        })
    }

    /// Maps `metadata` words at `VECTOR` and `elements` at `ELEMENTS`.
    fn vector(metadata: &[usize], elements: &[u32], element_access: Access) -> FakeMemory {
        let memory = FakeMemory::new();
        map(
            &memory,
            VECTOR.get(),
            bytemuck::cast_slice(metadata),
            Access::READ,
        );
        if !elements.is_empty() {
            map(
                &memory,
                ELEMENTS,
                bytemuck::cast_slice(elements),
                element_access,
            );
        }
        memory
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

    /// Metadata words for a vector of `len` and `capacity` `u32`s at `ELEMENTS`.
    fn words(len: usize, capacity: usize) -> [usize; 3] {
        [ELEMENTS, ELEMENTS + 4 * len, ELEMENTS + 4 * capacity]
    }

    fn layout() -> ForeignVectorLayout {
        ForeignVectorLayout {
            begin_offset: 0,
            end_offset: size_of::<usize>() as i64,
            capacity_offset: Some((2 * size_of::<usize>()) as i64),
            element_size: size_of::<u32>(),
            element_alignment: align_of::<u32>(),
            max_elements: 4,
            empty_policy: EmptySpanPolicy::AllowNullOrNonNull,
        }
    }

    #[test]
    fn scoped_construction_and_indexed_reads_are_bounded() {
        let memory = vector(&words(3, 4), &[10, 20, 30], Access::READ);
        scoped(&memory, |scope| {
            let span = ForeignSpan::from_scope(scope, VECTOR, layout(), Access::READ).unwrap();
            assert_eq!(span.len(), 3);
            assert_eq!(span.byte_len(), 12);
            assert_eq!(span.read_scoped::<u32, _>(scope, 2).unwrap(), 30);
            assert!(matches!(
                span.read_scoped::<u32, _>(scope, 3),
                Err(ForeignSpanError::IndexOutOfBounds { index: 3, len: 3 })
            ));
            assert!(matches!(
                span.read_scoped::<u16, _>(scope, 0),
                Err(ForeignSpanError::ElementSizeMismatch { .. })
            ));
        });
    }

    #[test]
    fn empty_policy_and_null_combinations_are_explicit() {
        let memory = vector(&[0; 3], &[], Access::READ);
        assert!(span_from(&memory, layout(), Access::READ)
            .unwrap()
            .is_empty());

        let mut require_non_null = layout();
        require_non_null.empty_policy = EmptySpanPolicy::RequireNonNull;
        assert!(matches!(
            span_from(&memory, require_non_null, Access::READ),
            Err(ForeignSpanError::EmptyPolicyViolation { .. })
        ));

        let mixed = vector(&[0, 4, 4], &[], Access::READ);
        assert_eq!(
            span_from(&mixed, layout(), Access::READ),
            Err(ForeignSpanError::MixedNullMetadata)
        );
    }

    #[test]
    fn non_null_empty_encodings_follow_the_selected_policy() {
        let memory = vector(&words(0, 0), &[], Access::READ);
        for policy in [
            EmptySpanPolicy::AllowNullOrNonNull,
            EmptySpanPolicy::RequireNonNull,
        ] {
            let requested = ForeignVectorLayout {
                empty_policy: policy,
                ..layout()
            };
            assert!(span_from(&memory, requested, Access::READ)
                .unwrap()
                .is_empty());
        }

        let require_null = ForeignVectorLayout {
            empty_policy: EmptySpanPolicy::RequireNull,
            ..layout()
        };
        assert_eq!(
            span_from(&memory, require_null, Access::READ),
            Err(ForeignSpanError::EmptyPolicyViolation {
                policy: EmptySpanPolicy::RequireNull
            })
        );

        let no_capacity = ForeignVectorLayout {
            capacity_offset: None,
            ..require_null
        };
        let null_pair = vector(&[0; 2], &[], Access::READ);
        assert!(span_from(&null_pair, no_capacity, Access::READ)
            .unwrap()
            .is_empty());
    }

    #[test]
    fn inconsistent_metadata_is_rejected() {
        let start = Address::new(ELEMENTS);
        let at = |offset: usize| Address::new(ELEMENTS + offset);
        let cases = [
            (
                [ELEMENTS + 4, ELEMENTS, ELEMENTS + 8],
                ForeignSpanError::ReversedPointers {
                    begin: at(4),
                    end: start,
                },
            ),
            (
                [ELEMENTS, ELEMENTS + 3, ELEMENTS + 8],
                ForeignSpanError::IndivisibleLength {
                    bytes: 3,
                    element_size: 4,
                },
            ),
            (
                [ELEMENTS, ELEMENTS + 8, ELEMENTS + 4],
                ForeignSpanError::CapacityBeforeEnd {
                    end: at(8),
                    capacity: at(4),
                },
            ),
            (
                [ELEMENTS, ELEMENTS + 4, ELEMENTS + 6],
                ForeignSpanError::IndivisibleCapacity {
                    bytes: 6,
                    element_size: 4,
                },
            ),
            (
                words(2, 5),
                ForeignSpanError::ElementLimitExceeded {
                    elements: 5,
                    limit: 4,
                },
            ),
            (
                [ELEMENTS + 1, ELEMENTS + 5, ELEMENTS + 9],
                ForeignSpanError::Memory(MemoryError::Misaligned {
                    address: at(1),
                    alignment: 4,
                }),
            ),
        ];
        for (metadata, expected) in cases {
            let memory = vector(&metadata, &[1, 2, 3], Access::READ);
            assert_eq!(
                span_from(&memory, layout(), Access::READ),
                Err(expected),
                "{metadata:x?}"
            );
        }

        let no_capacity = ForeignVectorLayout {
            capacity_offset: None,
            max_elements: 1,
            ..layout()
        };
        let memory = vector(&words(2, 2), &[1, 2], Access::READ);
        assert_eq!(
            span_from(&memory, no_capacity, Access::READ),
            Err(ForeignSpanError::ElementLimitExceeded {
                elements: 2,
                limit: 1
            })
        );
    }

    #[test]
    fn invalid_layouts_are_rejected() {
        let memory = vector(&words(1, 1), &[1], Access::READ);
        let zero_size = ForeignVectorLayout {
            element_size: 0,
            ..layout()
        };
        assert_eq!(
            span_from(&memory, zero_size, Access::READ),
            Err(ForeignSpanError::ZeroElementSize)
        );
        let bad_alignment = ForeignVectorLayout {
            element_alignment: 3,
            ..layout()
        };
        assert_eq!(
            span_from(&memory, bad_alignment, Access::READ),
            Err(ForeignSpanError::Memory(MemoryError::InvalidAlignment {
                alignment: 3
            }))
        );
    }

    #[test]
    fn complete_range_rejects_gaps_and_permission_changes() {
        let adjacent = vector(&words(3, 3), &[10], Access::READ);
        map(&adjacent, ELEMENTS + 4, &[0; 8], Access::READ);
        assert!(span_from(&adjacent, layout(), Access::READ).is_ok());

        let gap = vector(&words(3, 3), &[10], Access::READ);
        map(&gap, ELEMENTS + 8, &[0; 4], Access::READ);
        assert_eq!(
            span_from(&gap, layout(), Access::READ),
            Err(ForeignSpanError::Memory(MemoryError::Unmapped {
                address: Address::new(ELEMENTS + 4)
            }))
        );

        let read_only = vector(&words(3, 3), &[10, 20, 30], Access::READ);
        assert!(matches!(
            span_from(&read_only, layout(), Access::READ | Access::WRITE),
            Err(ForeignSpanError::Memory(
                MemoryError::PermissionDenied { .. }
            ))
        ));
    }

    #[test]
    fn access_rechecks_mapping_after_construction() {
        let memory = vector(&words(3, 3), &[10, 20, 30], Access::READ);
        scoped(&memory, |scope| {
            let span = ForeignSpan::from_scope(scope, VECTOR, layout(), Access::READ).unwrap();
            memory
                .set_access(Address::new(ELEMENTS), Access::empty())
                .unwrap();
            assert!(matches!(
                span.read_scoped::<u32, _>(scope, 0),
                Err(ForeignSpanError::Memory(
                    MemoryError::PermissionDenied { .. }
                ))
            ));
        });
    }

    #[test]
    fn write_access_and_exact_bulk_length_are_enforced() {
        let memory = vector(&words(3, 4), &[10, 20, 30], Access::READ | Access::WRITE);
        let read_only = span_from(&memory, layout(), Access::READ).unwrap();
        assert!(matches!(
            scoped(&memory, |scope| unsafe {
                read_only.write_all_scoped(scope, &[0; 12])
            }),
            Err(ForeignSpanError::AccessNotValidated { .. })
        ));

        let span = span_from(&memory, layout(), Access::READ | Access::WRITE).unwrap();
        assert!(matches!(
            scoped(&memory, |scope| unsafe {
                span.write_all_scoped(scope, &[0; 4])
            }),
            Err(ForeignSpanError::BulkLengthMismatch { .. })
        ));

        let replacement = [1_u32, 2, 3];
        scoped(&memory, |scope| unsafe {
            span.write_all_scoped(scope, bytemuck::cast_slice(&replacement))
        })
        .unwrap();
        assert_eq!(
            memory.snapshot(Address::new(ELEMENTS), 12).unwrap(),
            bytemuck::cast_slice::<u32, u8>(&replacement)
        );

        memory.partial_on(PlatformOperation::Write, 2, 5).unwrap();
        assert_eq!(
            scoped(&memory, |scope| unsafe {
                span.write_all_scoped(scope, &[0; 12])
            }),
            Err(ForeignSpanError::Memory(MemoryError::PartialWrite {
                expected: 12,
                actual: 5,
            }))
        );
    }

    #[test]
    fn unreadable_metadata_identifies_the_field() {
        let memory = FakeMemory::new();
        map(
            &memory,
            VECTOR.get(),
            &[0; 3 * size_of::<usize>()],
            Access::empty(),
        );
        assert!(matches!(
            span_from(&memory, layout(), Access::READ),
            Err(ForeignSpanError::Metadata {
                field: "begin",
                source: MemoryError::PermissionDenied { .. }
            })
        ));
    }
}

//! Checked executable addresses and typed callable intent.
//!
//! These wrappers validate the mapping that exists at the time of each check.
//! They do not pin code, select an ABI, or prove that a module will remain
//! loaded. Callers must therefore validate again immediately before converting
//! an address to a callable value.

use std::fmt;
use std::marker::PhantomData;
use std::mem::{align_of, size_of};

use thiserror::Error;

use crate::memory::{
    Access, Address, AddressRange, DirectMemoryAccess, DirectMemoryScope, MemoryError, ModuleId,
};
use crate::module::{LoadedModule, Section};

/// Alignment required for an instruction address on the current target.
///
/// AArch64 instructions are four-byte aligned. x86 and x86-64 permit an
/// instruction to begin at any byte address.
#[cfg(target_arch = "aarch64")]
const EXECUTABLE_ADDRESS_ALIGNMENT: usize = 4;

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
const EXECUTABLE_ADDRESS_ALIGNMENT: usize = 1;

#[cfg(not(any(target_arch = "aarch64", target_arch = "x86", target_arch = "x86_64")))]
const EXECUTABLE_ADDRESS_ALIGNMENT: usize = align_of::<usize>();

/// Additional membership required of an executable address.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
#[non_exhaustive]
pub enum ExecutablePolicy {
    /// Permit any currently executable mapping, including private JIT memory.
    #[default]
    AnyExecutable,
    /// Require membership in a section proven to belong to parsed module
    /// metadata. The opaque proof cannot be assembled from an arbitrary range.
    ExecutableSection(ExecutableSectionPolicy),
}

impl ExecutablePolicy {
    /// Builds a policy from an executable section in parsed module metadata.
    ///
    /// `section` must be an element of `module.sections`, not merely a caller-
    /// supplied value with equal fields. The returned policy owns only copied
    /// snapshot identity and must still be revalidated at use time.
    pub fn for_executable_section(
        module: &LoadedModule,
        section: &Section,
    ) -> Result<Self, FunctionError> {
        let belongs_to_module = module
            .sections
            .iter()
            .any(|candidate| std::ptr::eq(candidate, section));
        if !belongs_to_module || !module.contains_range(section.range) {
            return Err(FunctionError::SectionNotInModule {
                module: module.id,
                range: section.range,
            });
        }
        if !section.is_executable() {
            return Err(FunctionError::SectionNotExecutable {
                module: module.id,
                range: section.range,
            });
        }
        Ok(Self::ExecutableSection(ExecutableSectionPolicy {
            module: module.id,
            range: section.range,
        }))
    }
}

/// Opaque proof that a range came from an executable section in parsed module
/// metadata.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ExecutableSectionPolicy {
    module: ModuleId,
    range: AddressRange,
}

/// An address that satisfied an executable policy when last validated.
///
/// This value is a copied address, not a lease on its mapping. Use one of the
/// `revalidate_*` methods immediately before converting or calling it.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ExecutableAddress {
    address: Address,
    policy: ExecutablePolicy,
}

impl ExecutableAddress {
    /// Validates an address under an established direct-memory scope.
    pub fn from_scope<M: DirectMemoryAccess + ?Sized>(
        scope: &DirectMemoryScope<'_, M>,
        address: Address,
        policy: ExecutablePolicy,
    ) -> Result<Self, FunctionError> {
        let executable = Self { address, policy };
        executable.revalidate_scope(scope)?;
        Ok(executable)
    }

    pub const fn address(self) -> Address {
        self.address
    }

    /// Rechecks current permissions and policy under a direct-memory scope.
    pub fn revalidate_scope<M: DirectMemoryAccess + ?Sized>(
        &self,
        scope: &DirectMemoryScope<'_, M>,
    ) -> Result<(), FunctionError> {
        let address = self
            .address
            .require_non_null()?
            .require_alignment(EXECUTABLE_ADDRESS_ALIGNMENT)?;
        scope.check_range(address.checked_range(1)?, Access::EXECUTE, 1)?;

        match self.policy {
            ExecutablePolicy::ExecutableSection(section) if !section.range.contains(address) => {
                Err(FunctionError::AddressOutsideSection {
                    address,
                    module: section.module,
                    range: section.range,
                })
            }
            _ => Ok(()),
        }
    }
}

/// An executable address tagged with the intended callable signature.
///
/// `Signature` is documentary until the unsafe conversion boundary. Rust has
/// no stable trait implemented only by function-pointer types, so callers must
/// choose a function pointer with the correct ABI and signature.
pub struct FunctionAddress<Signature> {
    executable: ExecutableAddress,
    _signature: PhantomData<fn() -> Signature>,
}

impl<Signature> FunctionAddress<Signature> {
    pub const fn new(executable: ExecutableAddress) -> Self {
        Self {
            executable,
            _signature: PhantomData,
        }
    }

    pub const fn executable(self) -> ExecutableAddress {
        self.executable
    }

    pub const fn address(self) -> Address {
        self.executable.address()
    }

    /// Converts the address into a function-pointer value.
    ///
    /// # Safety
    ///
    /// `Signature` must be a function-pointer type of pointer width with the
    /// exact ABI and signature of the target. The mapping must have been
    /// revalidated immediately before conversion and remain live and executable
    /// through every call. Calling the result remains unsafe whenever the
    /// function-pointer type or the target function requires it.
    pub unsafe fn into_callable(self) -> Result<Signature, FunctionError>
    where
        Signature: Copy,
    {
        let actual = size_of::<Signature>();
        let expected = size_of::<usize>();
        if actual != expected || align_of::<Signature>() > align_of::<usize>() {
            return Err(FunctionError::InvalidSignatureLayout {
                size: actual,
                alignment: align_of::<Signature>(),
                pointer_size: expected,
                pointer_alignment: align_of::<usize>(),
            });
        }
        let address = self.address().get();
        // SAFETY: layout was checked above. The remaining validity requirements
        // are delegated to this method's caller because stable Rust cannot
        // express a function-pointer-only bound.
        Ok(unsafe { std::mem::transmute_copy::<usize, Signature>(&address) })
    }
}

impl<Signature> Copy for FunctionAddress<Signature> {}

impl<Signature> Clone for FunctionAddress<Signature> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<Signature> fmt::Debug for FunctionAddress<Signature> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_tuple("FunctionAddress")
            .field(&self.executable)
            .finish()
    }
}

impl<Signature> From<ExecutableAddress> for FunctionAddress<Signature> {
    fn from(executable: ExecutableAddress) -> Self {
        Self::new(executable)
    }
}

/// Failures while validating or representing callable addresses.
#[derive(Clone, Debug, Error, Eq, PartialEq)]
#[non_exhaustive]
pub enum FunctionError {
    #[error("executable-address memory validation failed")]
    Memory {
        #[from]
        source: MemoryError,
    },

    #[error("address {address} is outside section {range:?} of module {module:?}")]
    AddressOutsideSection {
        address: Address,
        module: ModuleId,
        range: AddressRange,
    },

    #[error("range {range:?} is not the selected section of module {module:?}")]
    SectionNotInModule {
        module: ModuleId,
        range: AddressRange,
    },
    #[error("section {range:?} of module {module:?} is not executable")]
    SectionNotExecutable {
        module: ModuleId,
        range: AddressRange,
    },

    #[error(
        "callable signature layout ({size} bytes, alignment {alignment}) does not match pointer layout ({pointer_size} bytes, alignment {pointer_alignment})"
    )]
    InvalidSignatureLayout {
        size: usize,
        alignment: usize,
        pointer_size: usize,
        pointer_alignment: usize,
    },
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::memory::testing::FakeMemory;
    use crate::memory::{with_direct_memory_scope, RegionKind};
    use crate::module::{ImageFormat, SectionKind};
    use std::path::PathBuf;

    const IMAGE: Address = Address::new(0x1_0000);
    const IN_TEXT: Address = Address::new(0x1_0100);

    fn image() -> AddressRange {
        IMAGE.checked_range(0x1000).unwrap()
    }

    fn scoped<R>(
        memory: &FakeMemory,
        operation: impl FnOnce(&DirectMemoryScope<'_, FakeMemory>) -> R,
    ) -> R {
        // SAFETY: FakeMemory copies only from its own synthetic storage.
        unsafe { with_direct_memory_scope(memory, |scope| operation(scope)) }
    }

    fn validated(
        memory: &FakeMemory,
        address: Address,
        policy: ExecutablePolicy,
    ) -> Result<ExecutableAddress, FunctionError> {
        scoped(memory, |scope| {
            ExecutableAddress::from_scope(scope, address, policy)
        })
    }

    /// Maps the whole fixture image as one region with `access`.
    fn memory(access: Access) -> FakeMemory {
        let memory = FakeMemory::new();
        memory
            .map(
                IMAGE,
                vec![0; image().len()],
                access,
                RegionKind::Private,
                None,
            )
            .unwrap();
        memory
    }

    fn parsed_module() -> LoadedModule {
        LoadedModule {
            id: ModuleId(7),
            path: PathBuf::from("fixture"),
            image: image(),
            mapped_ranges: vec![image()],
            format: ImageFormat::Pe,
            sections: vec![Section {
                name: ".text".to_owned(),
                range: AddressRange::new(Address::new(0x1_0080), 0x100).unwrap(),
                access: Access::READ | Access::EXECUTE,
                kind: SectionKind::Code,
            }],
        }
    }

    #[test]
    fn default_policy_accepts_private_executable_memory() {
        let memory = memory(Access::READ | Access::EXECUTE);
        assert!(validated(&memory, IN_TEXT, ExecutablePolicy::default()).is_ok());
    }

    #[test]
    fn validation_rejects_null_and_non_executable_addresses() {
        let memory = memory(Access::READ);
        assert_eq!(
            validated(&memory, Address::NULL, ExecutablePolicy::AnyExecutable),
            Err(FunctionError::Memory {
                source: MemoryError::NullAddress
            })
        );
        assert!(matches!(
            validated(&memory, IN_TEXT, ExecutablePolicy::AnyExecutable),
            Err(FunctionError::Memory {
                source: MemoryError::PermissionDenied { .. }
            })
        ));
    }

    #[test]
    fn section_policy_requires_membership_in_the_section() {
        let parsed = parsed_module();
        let policy =
            ExecutablePolicy::for_executable_section(&parsed, &parsed.sections[0]).unwrap();
        // Production mapping backends do not need to synthesize module IDs or
        // classify mappings as images for copied module proof to remain useful.
        let memory = memory(Access::EXECUTE);
        assert!(validated(&memory, IN_TEXT, policy).is_ok());

        let outside = Address::new(0x1_0200);
        assert!(validated(&memory, outside, ExecutablePolicy::AnyExecutable).is_ok());
        assert_eq!(
            validated(&memory, outside, policy),
            Err(FunctionError::AddressOutsideSection {
                address: outside,
                module: ModuleId(7),
                range: parsed.sections[0].range,
            })
        );
    }

    #[test]
    fn arbitrary_private_range_cannot_be_mislabeled_as_a_module_section() {
        let parsed = parsed_module();
        let copied_section = parsed.sections[0].clone();
        assert!(matches!(
            ExecutablePolicy::for_executable_section(&parsed, &copied_section),
            Err(FunctionError::SectionNotInModule { .. })
        ));
    }

    #[test]
    fn revalidation_observes_lost_execute_permission() {
        let memory = memory(Access::EXECUTE);
        let address = validated(&memory, IN_TEXT, ExecutablePolicy::AnyExecutable).unwrap();
        memory.set_access(IN_TEXT, Access::READ).unwrap();
        assert!(matches!(
            scoped(&memory, |scope| address.revalidate_scope(scope)),
            Err(FunctionError::Memory {
                source: MemoryError::PermissionDenied { .. }
            })
        ));
    }

    #[test]
    fn function_address_records_signature_without_claiming_an_abi() {
        type Callback = unsafe extern "C" fn(usize) -> usize;

        let memory = memory(Access::EXECUTE);
        let executable = validated(&memory, IN_TEXT, ExecutablePolicy::AnyExecutable).unwrap();
        let function = FunctionAddress::<Callback>::new(executable);
        assert_eq!(function.address(), IN_TEXT);
    }
}

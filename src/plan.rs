//! Live-memory adapter for portable address-resolution plans.

use std::ops::Range;

use scan_plan::{Permission, PlanMemory, ReadPurpose};

use crate::memory::{
    Access, Address, AddressRange, DirectMemoryAccess, DirectMemoryScope, MemoryError,
};
use crate::module::{LoadedModule, Section};

/// The module a plan evaluation is scoped to. Adapters given one answer
/// [`PlanMemory::module_contains`] and [`PlanMemory::code_section`].
#[derive(Clone, Copy, Debug)]
pub struct PlanModule<'a> {
    module: &'a LoadedModule,
    code_section: &'a Section,
}

impl<'a> PlanModule<'a> {
    pub const fn new(module: &'a LoadedModule, code_section: &'a Section) -> Self {
        Self {
            module,
            code_section,
        }
    }

    fn contains(self, address: u64) -> bool {
        usize::try_from(address)
            .is_ok_and(|address| self.module.contains_address(Address::new(address)))
    }

    fn code_section(self) -> Range<u64> {
        let range = self.code_section.range;
        range.start().get() as u64..range.end().get() as u64
    }
}

/// Adapts a branded direct-memory scope to [`PlanMemory`].
pub struct ScopedPlanMemory<'a, 'scope, M: ?Sized> {
    scope: &'a DirectMemoryScope<'scope, M>,
    max_regions_per_read: usize,
    module: Option<PlanModule<'a>>,
}

impl<'a, 'scope, M: DirectMemoryAccess + ?Sized> ScopedPlanMemory<'a, 'scope, M> {
    pub const fn new(scope: &'a DirectMemoryScope<'scope, M>, max_regions_per_read: usize) -> Self {
        Self {
            scope,
            max_regions_per_read,
            module: None,
        }
    }

    /// Scopes module and code-section assertions to `module`.
    pub const fn with_module(mut self, module: PlanModule<'a>) -> Self {
        self.module = Some(module);
        self
    }
}

impl<M: DirectMemoryAccess + ?Sized> PlanMemory for ScopedPlanMemory<'_, '_, M> {
    type Error = MemoryError;

    /// Unmapped, denied, unrepresentable, and region-limited ranges all answer `false`.
    fn has_permission(&self, range: Range<u64>, permission: Permission) -> Option<bool> {
        let access = match permission {
            Permission::Read => Access::READ,
            Permission::Write => Access::WRITE,
            Permission::Execute => Access::EXECUTE,
        };
        let permitted = checked_address(range.start)
            .and_then(|start| AddressRange::from_bounds(start, checked_address(range.end)?))
            .and_then(|range| {
                self.scope
                    .check_range(range, access, self.max_regions_per_read)
            });
        Some(permitted.is_ok())
    }

    fn module_contains(&self, address: u64) -> Option<bool> {
        self.module.map(|module| module.contains(address))
    }

    fn code_section(&self) -> Option<Range<u64>> {
        self.module.map(PlanModule::code_section)
    }

    fn read_exact(
        &self,
        target_address: u64,
        _purpose: ReadPurpose,
        destination: &mut [u8],
    ) -> Result<(), Self::Error> {
        let address = checked_address(target_address)?;
        self.scope.check_range(
            address.checked_range(destination.len())?,
            Access::READ,
            self.max_regions_per_read,
        )?;
        self.scope.read_bytes_into(address, destination)
    }
}

fn checked_address(address: u64) -> Result<Address, MemoryError> {
    usize::try_from(address)
        .map(Address::new)
        .map_err(|_| MemoryError::AddressOverflow)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::memory::testing::FakeMemory;
    use crate::memory::{with_direct_memory_scope, MemoryRegion, ModuleId, RegionKind};
    use crate::module::{ImageFormat, SectionKind};
    use scan_plan::{
        Assertion, ByteOrder, EvaluationErrorCause, IntegerWidth, Limits, Plan, PointerWidth, Step,
        TargetArchitecture, TargetContext, Value, ValueKind,
    };

    const BASE: Address = Address::new(0x1000);
    const CONTEXT: TargetContext = TargetContext {
        architecture: TargetArchitecture::X86_64,
        pointer_width: PointerWidth::U64,
        byte_order: ByteOrder::Little,
    };

    fn memory(bytes: &[u8]) -> FakeMemory {
        let memory = FakeMemory::new();
        memory
            .map_region(
                MemoryRegion {
                    range: BASE.checked_range(bytes.len()).unwrap(),
                    access: Access::READ,
                    kind: RegionKind::Private,
                    module: None,
                },
                bytes,
            )
            .unwrap();
        memory
    }

    fn evaluate(
        memory: &FakeMemory,
        plan: &Plan,
        module: Option<PlanModule<'_>>,
    ) -> Result<Value, EvaluationErrorCause<MemoryError>> {
        // SAFETY: FakeMemory owns stable initialized storage for the scope.
        unsafe {
            with_direct_memory_scope(memory, |scope| {
                let adapter = ScopedPlanMemory::new(scope, 1);
                let adapter = match module {
                    Some(module) => adapter.with_module(module),
                    None => adapter,
                };
                plan.evaluate(&adapter, BASE.get() as u64, CONTEXT, Limits::default())
                    .map_err(|error| error.cause)
            })
        }
    }

    #[test]
    fn reads_through_the_scope() {
        let plan = Plan::new(
            ValueKind::Unsigned,
            vec![Step::ReadUnsigned {
                offset: 0,
                width: IntegerWidth::U16,
            }],
        );
        assert_eq!(
            evaluate(&memory(&[0x34, 0x12]), &plan, None).unwrap(),
            Value::Unsigned(0x1234)
        );
    }

    #[test]
    fn read_range_honors_region_limit() {
        let memory = memory(&[0; 4]);
        memory
            .map(
                BASE.checked_add(4).unwrap(),
                [0; 4],
                Access::READ,
                RegionKind::Private,
                None,
            )
            .unwrap();
        let plan = Plan::new(
            ValueKind::Unsigned,
            vec![Step::ReadUnsigned {
                offset: 0,
                width: IntegerWidth::U64,
            }],
        );
        assert!(matches!(
            evaluate(&memory, &plan, None),
            Err(EvaluationErrorCause::Memory(
                MemoryError::RegionLimitExceeded { limit: 1 }
            ))
        ));
    }

    #[test]
    fn answers_assertion_facts_from_module_and_mappings() {
        let memory = memory(&[0; 0x20]);
        let module = LoadedModule {
            id: ModuleId(7),
            path: "fixture".into(),
            image: BASE.checked_range(0x20).unwrap(),
            mapped_ranges: vec![BASE.checked_range(0x20).unwrap()],
            format: ImageFormat::Pe,
            sections: vec![Section {
                name: ".text".to_owned(),
                range: AddressRange::new(BASE, 0x10).unwrap(),
                access: Access::READ | Access::EXECUTE,
                kind: SectionKind::Code,
            }],
        };
        let plan_module = Some(PlanModule::new(&module, &module.sections[0]));
        let check = |module, offset: i64, assertion| {
            let plan = Plan::new(
                ValueKind::Address,
                vec![Step::Add { offset }, Step::Assert(assertion)],
            );
            evaluate(&memory, &plan, module)
        };

        assert!(check(plan_module, 0, Assertion::InCodeSection).is_ok());
        assert!(matches!(
            check(plan_module, 0x10, Assertion::InCodeSection),
            Err(EvaluationErrorCause::AssertionFailed { .. })
        ));
        assert!(check(plan_module, 0x1f, Assertion::ModuleRange).is_ok());
        assert!(check(plan_module, 0x20, Assertion::ModuleRange).is_err());
        assert!(check(plan_module, 0, Assertion::Readable(0x20)).is_ok());
        assert!(matches!(
            check(plan_module, 0, Assertion::Readable(0x21)),
            Err(EvaluationErrorCause::AssertionFailed { .. })
        ));
        assert!(check(plan_module, 0, Assertion::Writable(1)).is_err());
        assert!(matches!(
            check(None, 0, Assertion::InCodeSection),
            Err(EvaluationErrorCause::UnsupportedAssertion)
        ));
    }
}

pub mod thunk;

use std::{
    collections::HashMap,
    mem::size_of,
    sync::{
        atomic::{AtomicPtr, Ordering},
        LazyLock,
    },
};

use crate::{
    function::FunctionError,
    memory::{
        Access, Address, AddressRange, MemoryError, MemoryMap, ProcessMemory, DEFAULT_MAX_REGIONS,
    },
    vtable::{discover, CxxAbi, DiscoveredVTable, VTableError, VTableSlot},
};
use parking_lot::Mutex;
use thiserror::Error;
use thunk::{
    DispatchControl, ThunkablePostHook, ThunkablePreHook, TrampolineError, TrampolineStorage,
};

const WORD: usize = size_of::<*const ()>();

#[derive(Debug, Error)]
pub enum HookError {
    #[error("vtable slot {slot} is outside table length {len}")]
    SlotOutOfRange { slot: usize, len: usize },
    #[error("vtable slot {slot} on instance {instance:#x} is already hooked")]
    DuplicateHook { instance: usize, slot: usize },
    #[error("instance vptr changed: expected {expected:#x}, found {actual:#x}")]
    VptrConflict { expected: usize, actual: usize },
    #[error("vtable hooking is unsupported on this target")]
    UnsupportedTarget,
    #[error("failed to initialize trampoline JIT: {0}")]
    JitInitialization(String),
    #[error("failed to compile trampoline: {0}")]
    JitCompilation(String),
    #[error("failed to finalize trampoline: {0}")]
    JitFinalization(String),
    #[error("object vptr at {address} failed validation")]
    Memory {
        address: Address,
        #[source]
        source: MemoryError,
    },
    #[error("vtable discovery failed: {0}")]
    VTable(#[from] VTableError),
    #[error("original function in slot {slot} at {address} failed revalidation")]
    Function {
        slot: usize,
        address: Address,
        #[source]
        source: FunctionError,
    },
}

pub type HookResult<T> = std::result::Result<T, HookError>;

fn map_trampoline_error(error: TrampolineError) -> HookError {
    match error {
        TrampolineError::Initialization(message) => HookError::JitInitialization(message),
        TrampolineError::Compilation(message) => HookError::JitCompilation(message),
        TrampolineError::Finalization(message) => HookError::JitFinalization(message),
    }
}

fn current_abi() -> HookResult<CxxAbi> {
    CxxAbi::native().ok_or(HookError::UnsupportedTarget)
}

/// Loads the vptr of `instance` after checking that its cell is a readable,
/// writable, pointer-aligned word and that it holds a non-null, aligned table.
///
/// # Safety
///
/// `instance` must denote a live vptr cell compatible with
/// `AtomicPtr<*const ()>` whenever its mapping passes the checks.
unsafe fn load_vptr(instance: *mut ()) -> HookResult<*const *const ()> {
    let address = Address::new(instance as usize);
    let vptr_error = |source| HookError::Memory { address, source };

    address
        .require_non_null()
        .and_then(|address| address.require_alignment(WORD))
        .and_then(|address| address.checked_range(WORD))
        .and_then(|cell| {
            ProcessMemory::new().check_range(
                cell,
                Access::READ | Access::WRITE,
                DEFAULT_MAX_REGIONS,
            )
        })
        .map_err(vptr_error)?;
    // SAFETY: the caller guarantees that `instance` denotes a live, atomic-
    // compatible vptr cell, and the checks above establish that it is aligned
    // and currently readable and writable.
    let cell = unsafe { &*instance.cast::<AtomicPtr<*const ()>>() };
    let table = cell.load(Ordering::Acquire).cast_const();

    Address::new(table as usize)
        .require_non_null()
        .and_then(|table| table.require_alignment(WORD))
        .map_err(vptr_error)?;
    Ok(table)
}

#[derive(Clone, Debug)]
struct ClonedVtable {
    storage: Box<[*const ()]>,
    prefix_entries: usize,
}

impl ClonedVtable {
    fn from_discovered(discovered: &DiscoveredVTable) -> Self {
        let prefix = discovered.prefix().iter().map(|&word| word as *const ());
        let entries = discovered
            .entries()
            .iter()
            .map(|entry| entry.address().get() as *const ());
        Self {
            storage: prefix.chain(entries).collect(),
            prefix_entries: discovered.prefix().len(),
        }
    }

    fn address_point(&self) -> *const *const () {
        self.storage[self.prefix_entries..].as_ptr()
    }

    fn set_entry(&mut self, slot: VTableSlot, function: *const ()) {
        self.storage[self.prefix_entries + slot.index()] = function;
    }
}

/// Hook state for one object. Table generations and dispatch contexts are
/// retained for process lifetime because callers may still be executing
/// through an old vptr or trampoline.
struct InstanceState {
    instance: *mut (),
    discovered: DiscoveredVTable,
    generations: Vec<ClonedVtable>,
    slots: HashMap<VTableSlot, Box<dyn DispatchControl>>,
}

// SAFETY: raw addresses in `InstanceState` refer to process-lifetime hook state
// under the public installation contract. All mutation and foreign vptr access
// is serialized through the registry mutex.
unsafe impl Send for InstanceState {}

impl InstanceState {
    unsafe fn new(instance: *mut (), code_section: AddressRange) -> HookResult<Self> {
        // SAFETY: `new` inherits the caller's live, aligned, atomic-vptr-cell
        // contract and forwards the same instance address unchanged.
        let table = unsafe { load_vptr(instance)? };
        let abi = current_abi()?;
        // SAFETY: the caller guarantees that the ABI prefix and examined
        // entries remain valid and stable while discovery copies them.
        let discovered = unsafe {
            ProcessMemory::new().with_scope(|scope| {
                discover(scope, Address::new(table as usize), abi, code_section)
            })
        }?;
        Ok(Self {
            instance,
            discovered,
            generations: Vec::new(),
            slots: HashMap::new(),
        })
    }

    /// Routes `slot` through a new trampoline by publishing a new table
    /// generation. Every foreign table read was completed when this instance
    /// was first discovered; later installs clone only owned generations.
    unsafe fn install(
        &mut self,
        slot: VTableSlot,
        make_dispatch: impl FnOnce(*const ()) -> Box<dyn DispatchControl>,
    ) -> HookResult<()> {
        if self.slots.contains_key(&slot) {
            return Err(HookError::DuplicateHook {
                instance: self.instance as usize,
                slot: slot.index(),
            });
        }
        let entries = self.discovered.entries();
        let Some(&original) = entries.get(slot.index()) else {
            return Err(HookError::SlotOutOfRange {
                slot: slot.index(),
                len: entries.len(),
            });
        };

        let expected = self.latest_table();
        // SAFETY: the public contract keeps the same object's atomic vptr cell
        // live, aligned, mapped, and synchronized throughout installation.
        let actual = unsafe { load_vptr(self.instance)? };
        if actual != expected {
            return Err(HookError::VptrConflict {
                expected: expected as usize,
                actual: actual as usize,
            });
        }

        // SAFETY: the installation contract keeps each captured original
        // function loaded and stable while hooks can dispatch through it.
        unsafe { ProcessMemory::new().with_scope(|scope| original.revalidate_scope(scope)) }
            .map_err(|source| HookError::Function {
                slot: slot.index(),
                address: original.address(),
                source,
            })?;

        let context = make_dispatch(original.address().get() as *const ());
        let trampoline = TrampolineStorage::global()
            .map_err(map_trampoline_error)?
            .make_trampoline(&*context)
            .map_err(map_trampoline_error)?;
        let mut generation = self
            .generations
            .last()
            .cloned()
            .unwrap_or_else(|| ClonedVtable::from_discovered(&self.discovered));
        generation.set_entry(slot, trampoline);

        // Reserve before publishing so bookkeeping cannot fail afterwards.
        self.generations.reserve(1);
        self.slots.reserve(1);
        self.compare_exchange_vptr(expected, generation.address_point())?;
        self.generations.push(generation);
        self.slots.insert(slot, context);
        Ok(())
    }

    fn latest_table(&self) -> *const *const () {
        self.generations.last().map_or(
            self.discovered.address_point().get() as *const *const (),
            ClonedVtable::address_point,
        )
    }

    fn compare_exchange_vptr(
        &self,
        expected: *const *const (),
        replacement: *const *const (),
    ) -> HookResult<()> {
        // SAFETY: `InstanceState` is created only under the hook installation
        // contract, which keeps this live, aligned vptr cell valid for atomic
        // publication for process lifetime.
        let cell = unsafe { &*self.instance.cast::<AtomicPtr<*const ()>>() };
        cell.compare_exchange(
            expected.cast_mut(),
            replacement.cast_mut(),
            Ordering::AcqRel,
            Ordering::Acquire,
        )
        .map(drop)
        .map_err(|actual| HookError::VptrConflict {
            expected: expected as usize,
            actual: actual as usize,
        })
    }
}

/// Hooked instances keyed by object address.
static INSTANCES: LazyLock<Mutex<HashMap<usize, InstanceState>>> = LazyLock::new(Default::default);

unsafe fn install<T: 'static>(
    instance: *mut T,
    slot: VTableSlot,
    code_section: AddressRange,
    make_dispatch: impl FnOnce(*const ()) -> Box<dyn DispatchControl>,
) -> HookResult<()> {
    let key = instance as usize;
    let mut instances = INSTANCES.lock();
    if let Some(state) = instances.get_mut(&key) {
        // SAFETY: delegated from the public installers.
        return unsafe { state.install(slot, make_dispatch) };
    }

    // SAFETY: delegated from the public installers.
    let mut state = unsafe { InstanceState::new(instance.cast(), code_section)? };
    instances.reserve(1);
    // SAFETY: delegated from the public installers.
    unsafe { state.install(slot, make_dispatch)? };
    instances.insert(key, state);
    Ok(())
}

/// Installs a pre-hook on `instance`'s vtable `slot`, which runs before the
/// captured original function.
///
/// Hooks live for the rest of the process. The original is invoked exactly
/// once, even if the pre-hook panics. A panic permanently disables the
/// handler. Nested and concurrent entries bypass the handler without blocking
/// and call the original directly. Panic containment requires an unwind panic
/// strategy; native faults and foreign exceptions are not caught.
///
/// The first successful install on an instance discovers its table, ending at
/// the first word outside `code_section`; `code_section` is ignored for later
/// slots on that instance.
///
/// Supported arguments and returns are pointers/references, `f32`, `f64`,
/// `usize`, `isize`, and 8/16/32-bit integers. Arguments must be `Copy`.
/// Aggregate, vector, variadic, hidden-sret, and custom ABI forms are not
/// currently supported.
///
/// # Safety
///
/// `instance` must be non-null, pointer-aligned, and identify a live object
/// whose first word is layout- and alignment-compatible with
/// `AtomicPtr<*const ()>`. That vptr cell must stay mapped, readable,
/// writable, protection-stable, and synchronized through discovery and
/// publication, and the object must remain alive while hooked. The original
/// vtable ABI prefix and every examined table word must remain allocated,
/// readable, initialized, and unchanged until discovery has copied them. The
/// original module and every captured function must remain loaded and
/// executable while the hook can dispatch. The callback's shared reference
/// assumes foreign code does not mutate the object incompatibly while it runs.
/// On Itanium targets, the class must not require vcall or vbase offsets
/// before the copied offset-to-top and typeinfo words. During installation,
/// host vptr access must either be quiescent or use atomic operations
/// compatible with scan's atomic load and compare-exchange.
pub unsafe fn install_pre_hook<R: 'static, T: 'static, Args: 'static>(
    instance: *mut T,
    slot: VTableSlot,
    code_section: AddressRange,
    f: impl ThunkablePreHook<R, T, Args>,
) -> HookResult<()> {
    // SAFETY: installation validated `original` as the executable vtable entry
    // for this advertised hook ABI; the rest of the contract is the caller's.
    unsafe {
        install(instance, slot, code_section, |original| {
            f.into_dispatch(original)
        })
    }
}

/// Installs a post-transform hook which runs after the captured original.
///
/// The original is invoked exactly once before the handler. The handler
/// receives its captured return value and may replace it. Its return type
/// must be `Copy` so a panicking handler can fall back to the original value.
/// Nested and concurrent entries bypass the handler without blocking and
/// return the captured original result directly. A handler panic permanently
/// disables the handler and returns the original result.
///
/// # Safety
///
/// This has the same installation, object lifetime, vptr, ABI, module, and
/// synchronization requirements as [`install_pre_hook`]. In addition, the
/// receiver and any pointer or reference arguments supplied to the handler
/// must remain valid after the original returns. The transformed return value
/// must satisfy the hooked method's foreign ABI and semantic contract.
pub unsafe fn install_post_hook<R: Copy + 'static, T: 'static, Args: 'static>(
    instance: *mut T,
    slot: VTableSlot,
    code_section: AddressRange,
    f: impl ThunkablePostHook<R, T, Args>,
) -> HookResult<()> {
    // SAFETY: installation validated `original` as the executable vtable entry
    // for this advertised hook ABI; the rest of the contract is the caller's.
    unsafe {
        install(instance, slot, code_section, |original| {
            f.into_dispatch(original)
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{ptr, sync::atomic::AtomicU32, sync::Arc};

    #[test]
    fn vptr_cell_must_be_non_null_aligned_and_representable() {
        let cases = [
            (0, MemoryError::NullAddress),
            (
                1,
                MemoryError::Misaligned {
                    address: Address::new(1),
                    alignment: WORD,
                },
            ),
            (
                usize::MAX - (usize::MAX % WORD),
                MemoryError::AddressOverflow,
            ),
        ];
        for (instance, expected) in cases {
            let error = unsafe { load_vptr(instance as *mut ()) }.unwrap_err();
            assert!(
                matches!(&error, HookError::Memory { address, source }
                    if address.get() == instance && *source == expected),
                "{error:?}"
            );
        }
    }

    #[repr(C)]
    struct HookTarget {
        vptr: *const *const (),
        calls: AtomicU32,
    }

    unsafe extern "C" fn original_zero(this: *mut HookTarget, value: u32) -> u32 {
        unsafe { &*this }.calls.fetch_add(1, Ordering::Relaxed);
        value + 10
    }

    unsafe extern "C" fn original_one(this: *mut HookTarget, value: u32) -> u32 {
        unsafe { &*this }.calls.fetch_add(1, Ordering::Relaxed);
        value + 20
    }

    unsafe extern "C" fn replacement_one(this: *mut HookTarget, value: u32) -> u32 {
        unsafe { &*this }.calls.fetch_add(1, Ordering::Relaxed);
        value + 30
    }

    fn leak_target() -> *mut HookTarget {
        let prefix = current_abi().unwrap().prefix_words();
        let mut layout = vec![ptr::null(); prefix];
        layout.extend([
            original_zero as *const (),
            original_one as *const (),
            ptr::null(),
        ]);
        let layout = Box::leak(layout.into_boxed_slice());
        let vptr = layout[prefix..].as_ptr();
        Box::into_raw(Box::new(HookTarget {
            vptr,
            calls: AtomicU32::new(0),
        }))
    }

    /// Smallest range covering every function a fixture table can hold.
    fn code_section() -> AddressRange {
        let functions = [
            original_zero as *const () as usize,
            original_one as *const () as usize,
            replacement_one as *const () as usize,
        ];
        let start = *functions.iter().min().unwrap();
        let end = *functions.iter().max().unwrap() + 1;
        AddressRange::from_bounds(Address::new(start), Address::new(end)).unwrap()
    }

    /// Installs a pre-hook that does nothing on `slot`.
    unsafe fn install_noop(target: *mut HookTarget, slot: usize) -> HookResult<()> {
        unsafe {
            install_pre_hook::<u32, _, _>(
                target,
                VTableSlot::new(slot),
                code_section(),
                |_: &HookTarget, _: u32| {},
            )
        }
    }

    unsafe fn call_slot(target: *mut HookTarget, slot: usize, value: u32) -> u32 {
        unsafe { call_table_slot(target, (*target).vptr, slot, value) }
    }

    unsafe fn call_table_slot(
        target: *mut HookTarget,
        table: *const *const (),
        slot: usize,
        value: u32,
    ) -> u32 {
        let function: unsafe extern "C" fn(*mut HookTarget, u32) -> u32 =
            unsafe { std::mem::transmute(*table.add(slot)) };
        unsafe { function(target, value) }
    }

    #[test]
    fn multiple_slots_publish_immutable_generations() {
        let target = leak_target();
        unsafe { install_noop(target, 0) }.unwrap();
        let first_vptr = unsafe { (*target).vptr };
        let original_slot_one = unsafe { *first_vptr.add(1) };
        unsafe { install_noop(target, 1) }.unwrap();
        let second_vptr = unsafe { (*target).vptr };

        assert_ne!(first_vptr, second_vptr);
        assert_eq!(unsafe { *first_vptr.add(1) }, original_slot_one);
        assert_ne!(unsafe { *second_vptr.add(1) }, original_slot_one);
        assert_eq!(unsafe { call_slot(target, 0, 1) }, 11);
        assert_eq!(unsafe { call_slot(target, 1, 2) }, 22);
        assert_eq!(unsafe { call_table_slot(target, first_vptr, 0, 3) }, 13);
        assert_eq!(unsafe { call_table_slot(target, first_vptr, 1, 4) }, 24);
    }

    #[test]
    fn post_hook_transforms_captured_original_result() {
        let target = leak_target();
        unsafe {
            install_post_hook::<u32, _, _>(
                target,
                VTableSlot::new(0),
                code_section(),
                |this: &HookTarget, value: u32, original_result: u32| {
                    assert_eq!(this.calls.load(Ordering::Relaxed), 1);
                    assert_eq!(value, 3);
                    assert_eq!(original_result, 13);
                    original_result + 100
                },
            )
        }
        .unwrap();

        assert_eq!(unsafe { call_slot(target, 0, 3) }, 113);
        assert_eq!(unsafe { &*target }.calls.load(Ordering::Relaxed), 1);
    }

    #[test]
    fn later_installs_use_the_owned_discovery_snapshot() {
        let target = leak_target();
        let original_table = unsafe { (*target).vptr };
        unsafe { install_noop(target, 0) }.unwrap();

        // The original table is foreign writable storage in this fixture. A
        // later install must not use this changed word as its captured original.
        unsafe {
            original_table
                .cast_mut()
                .add(1)
                .write(replacement_one as *const ())
        };
        unsafe { install_noop(target, 1) }.unwrap();

        assert_eq!(unsafe { call_slot(target, 1, 2) }, 22);
    }

    #[test]
    fn duplicate_slot_is_rejected() {
        let target = leak_target();
        unsafe { install_noop(target, 0) }.unwrap();
        let error = unsafe { install_noop(target, 0) }.unwrap_err();
        assert!(matches!(error, HookError::DuplicateHook { slot: 0, .. }));
    }

    #[test]
    fn concurrent_duplicate_installation_has_one_winner() {
        let target = leak_target() as usize;
        let start = Arc::new(std::sync::Barrier::new(3));
        let threads: Vec<_> = (0..2)
            .map(|_| {
                let start = Arc::clone(&start);
                std::thread::spawn(move || {
                    start.wait();
                    unsafe { install_noop(target as *mut HookTarget, 0) }
                })
            })
            .collect();
        start.wait();
        let results: Vec<_> = threads
            .into_iter()
            .map(|thread| thread.join().unwrap())
            .collect();
        assert_eq!(results.iter().filter(|result| result.is_ok()).count(), 1);
        assert_eq!(
            results
                .iter()
                .filter(|result| matches!(result, Err(HookError::DuplicateHook { .. })))
                .count(),
            1
        );
    }

    #[test]
    fn failed_first_install_leaves_no_managed_instance() {
        let target = leak_target();
        let original = unsafe { (*target).vptr };
        let error = unsafe { install_noop(target, 2) }.unwrap_err();

        assert!(matches!(
            error,
            HookError::SlotOutOfRange { slot: 2, len: 2 }
        ));
        assert_eq!(unsafe { (*target).vptr }, original);
        assert!(!INSTANCES.lock().contains_key(&(target as usize)));
    }

    #[test]
    fn install_thread_exit_preserves_hook() {
        let target = leak_target();
        let target_address = target as usize;
        std::thread::spawn(move || {
            let target = target_address as *mut HookTarget;
            unsafe {
                install_pre_hook::<u32, _, _>(
                    target,
                    VTableSlot::new(0),
                    code_section(),
                    |this: &HookTarget, _: u32| {
                        this.calls.fetch_add(100, Ordering::Relaxed);
                    },
                )
            }
            .unwrap();
        })
        .join()
        .unwrap();

        assert_eq!(unsafe { call_slot(target, 0, 3) }, 13);
        assert_eq!(unsafe { &*target }.calls.load(Ordering::Relaxed), 101);
    }

    #[test]
    fn dispatch_does_not_lock_registry() {
        let target = leak_target();
        unsafe { install_noop(target, 0) }.unwrap();
        let _registry_guard = INSTANCES.lock();
        assert_eq!(unsafe { call_slot(target, 0, 4) }, 14);
    }

    #[test]
    fn publication_conflict_leaves_foreign_vptr_unchanged() {
        let target = leak_target();
        let original = unsafe { (*target).vptr };
        unsafe { install_noop(target, 0) }.unwrap();
        let first_generation = unsafe { (*target).vptr };
        unsafe { (*target).vptr = original };

        let error = unsafe { install_noop(target, 1) }.unwrap_err();

        assert!(matches!(error, HookError::VptrConflict { .. }));
        assert_eq!(unsafe { (*target).vptr }, original);
        assert_eq!(
            unsafe { call_table_slot(target, first_generation, 0, 7) },
            17
        );
    }
}

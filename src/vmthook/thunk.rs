use std::{
    panic::{catch_unwind, AssertUnwindSafe},
    ptr,
    sync::{
        atomic::{AtomicBool, Ordering},
        OnceLock,
    },
};

use cranelift::prelude::*;
use cranelift_jit::{JITBuilder, JITModule};
use cranelift_module::{Module, ModuleError};
use parking_lot::Mutex;
use paste::paste;
use thiserror::Error;

/// Failure to generate a hook trampoline.
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum TrampolineError {
    #[error("failed to initialize the trampoline JIT: {0}")]
    Initialization(String),
    #[error("failed to compile a trampoline")]
    Compilation(#[source] Box<ModuleError>),
    #[error("failed to finalize a trampoline")]
    Finalization(#[source] Box<ModuleError>),
}

mod sealed {
    pub trait Abi {}
    pub trait PreHook<R, T, Args> {}
    pub trait PostHook<R, T, Args> {}
}

/// Internal dispatch contract for [`crate::install_pre_hook`].
///
/// This trait is public only because it occurs in the public constructor's
/// bounds. Implementations are sealed to closures with one of the supported
/// hook ABIs.
#[doc(hidden)]
pub trait ThunkablePreHook<R, T, Args>:
    sealed::PreHook<R, T, Args> + Send + Sync + 'static
where
    R: 'static,
    T: 'static,
    Args: 'static,
{
    unsafe fn into_dispatch(self, original: *const ()) -> Dispatch;
}

/// Internal dispatch contract for [`crate::install_post_hook`].
///
/// This trait is public only because it occurs in the public constructor's
/// bounds. Implementations are sealed to closures with one of the supported
/// hook ABIs.
#[doc(hidden)]
pub trait ThunkablePostHook<R, T, Args>:
    sealed::PostHook<R, T, Args> + Send + Sync + 'static
where
    R: Copy + 'static,
    T: 'static,
    Args: 'static,
{
    unsafe fn into_dispatch(self, original: *const ()) -> Dispatch;
}

/// A boxed hook context and the `extern "C"` dispatcher that receives it.
///
/// The dispatcher takes a pointer to the context followed by the hooked
/// method's own parameters, so a trampoline only prepends the context.
#[doc(hidden)]
pub struct Dispatch {
    context: Box<dyn Send + Sync>,
    dispatcher: *const (),
    original_signature: fn(&JITModule) -> Signature,
}

impl Dispatch {
    /// # Safety
    ///
    /// `original` must be a function of type `F`, and `dispatcher` an
    /// `extern "C"` function taking `*const DispatchContext<F, H>` followed by
    /// `F`'s parameters and returning `F`'s result.
    unsafe fn new<F: HookFn, H: Send + Sync + 'static>(
        original: *const (),
        handler: H,
        dispatcher: *const (),
    ) -> Self {
        // SAFETY: the caller guarantees that `original` is a function of type
        // `F`, which is a pointer-sized function pointer.
        let original = unsafe { std::mem::transmute_copy::<*const (), F>(&original) };
        Self {
            context: Box::new(DispatchContext {
                state: DispatchState::default(),
                original,
                handler,
            }),
            dispatcher,
            original_signature: F::signature,
        }
    }

    fn context_address(&self) -> *const () {
        ptr::from_ref(&*self.context).cast()
    }
}

/// What a dispatcher needs: the captured original and the handler.
struct DispatchContext<F, H> {
    state: DispatchState,
    original: F,
    handler: H,
}

/// An `extern "C"` method pointer type a hook can wrap.
trait HookFn: Copy + Send + Sync + 'static {
    /// The method's Cranelift signature.
    fn signature(module: &JITModule) -> Signature;
}

struct BusyGuard<'a>(&'a AtomicBool);

impl Drop for BusyGuard<'_> {
    fn drop(&mut self) {
        self.0.store(false, Ordering::Release);
    }
}

#[derive(Default)]
struct DispatchState {
    /// Set once a handler panics; the handler never runs again.
    panicked: AtomicBool,
    /// Held while a handler and its original run, so nested and concurrent
    /// entries bypass the handler without blocking.
    busy: AtomicBool,
}

impl DispatchState {
    /// Claims the handler for one dispatch, or `None` to call only the original.
    fn enter(&self) -> Option<BusyGuard<'_>> {
        self.busy
            .compare_exchange(false, true, Ordering::Acquire, Ordering::Relaxed)
            .ok()?;
        let guard = BusyGuard(&self.busy);
        (!self.panicked.load(Ordering::Acquire)).then_some(guard)
    }

    /// Runs a claimed handler, permanently disabling it if it panics.
    fn run<T>(&self, handler: impl FnOnce() -> T) -> Option<T> {
        catch_unwind(AssertUnwindSafe(handler))
            .map_err(|payload| {
                self.panicked.store(true, Ordering::Release);
                // A panic payload may itself panic while being dropped. Never
                // let that second panic cross the generated extern boundary.
                std::mem::forget(payload);
            })
            .ok()
    }
}

macro_rules! impl_hooks {
    ($($arg:ident: $Arg:ident),*) => {
        paste! {
            type [<RawMethod $($Arg)*>]<R, T, $($Arg,)*> = unsafe extern "C" fn(*mut T, $($Arg,)*) -> R;

            impl<R, T, $($Arg,)*> HookFn for [<RawMethod $($Arg)*>]<R, T, $($Arg,)*>
            where
                R: AsCraneliftAbi + 'static,
                T: 'static,
                $($Arg: AsCraneliftAbi + 'static,)*
            {
                fn signature(module: &JITModule) -> Signature {
                    let pointer = module.target_config().pointer_type();
                    let mut signature = module.make_signature();
                    signature.params.push(AbiParam::new(pointer));
                    $(signature.params.push($Arg::as_cranelift_abi(pointer));)*
                    signature.returns.push(R::as_cranelift_abi(pointer));
                    signature
                }
            }

            impl<R, T, $($Arg,)* H> sealed::PreHook<R, T, ($($Arg,)*)> for H
            where
                H: Fn(&T, $($Arg,)*),
            {}

            impl<R, T, $($Arg,)* H> ThunkablePreHook<R, T, ($($Arg,)*)> for H
            where
                R: AsCraneliftAbi + 'static,
                T: 'static,
                $($Arg: Copy + AsCraneliftAbi + 'static,)*
                H: Fn(&T, $($Arg,)*) + Send + Sync + 'static,
            {
                unsafe fn into_dispatch(self, original: *const ()) -> Dispatch {
                    unsafe extern "C" fn dispatch<R, T, $($Arg,)* H>(
                        context: *const DispatchContext<[<RawMethod $($Arg)*>]<R, T, $($Arg,)*>, H>,
                        this: *mut T,
                        $($arg: $Arg,)*
                    ) -> R
                    where
                        $($Arg: Copy,)*
                        H: Fn(&T, $($Arg,)*),
                    {
                        // SAFETY: every trampoline embeds the address of its boxed
                        // context, which the hook registry keeps alive for the rest
                        // of the process.
                        let context = unsafe { &*context };
                        // The guard lives until after the original returns, so
                        // original-driven reentry bypasses the handler too.
                        let busy = context.state.enter();
                        if busy.is_some() {
                            context.state.run(|| {
                                // SAFETY: the hooked ABI requires `this` to designate
                                // a live `T` for the call. The busy guard admits only
                                // one handler, and the handler contract permits
                                // shared, non-mutating access only.
                                (context.handler)(unsafe { &*this }, $($arg,)*)
                            });
                        }
                        // SAFETY: `original` was built from the executable vtable
                        // entry for this exact advertised ABI, and the receiver and
                        // arguments are forwarded unchanged.
                        unsafe { (context.original)(this, $($arg,)*) }
                    }

                    // SAFETY: the caller guarantees that `original` has this hook's
                    // signature, which `dispatch` extends with the context pointer.
                    unsafe {
                        Dispatch::new::<[<RawMethod $($Arg)*>]<R, T, $($Arg,)*>, H>(
                            original,
                            self,
                            dispatch::<R, T, $($Arg,)* H> as *const (),
                        )
                    }
                }
            }

            impl<R, T, $($Arg,)* H> sealed::PostHook<R, T, ($($Arg,)*)> for H
            where
                H: Fn(&T, $($Arg,)* R) -> R,
            {}

            impl<R, T, $($Arg,)* H> ThunkablePostHook<R, T, ($($Arg,)*)> for H
            where
                R: Copy + AsCraneliftAbi + 'static,
                T: 'static,
                $($Arg: Copy + AsCraneliftAbi + 'static,)*
                H: Fn(&T, $($Arg,)* R) -> R + Send + Sync + 'static,
            {
                unsafe fn into_dispatch(self, original: *const ()) -> Dispatch {
                    unsafe extern "C" fn dispatch<R, T, $($Arg,)* H>(
                        context: *const DispatchContext<[<RawMethod $($Arg)*>]<R, T, $($Arg,)*>, H>,
                        this: *mut T,
                        $($arg: $Arg,)*
                    ) -> R
                    where
                        R: Copy,
                        $($Arg: Copy,)*
                        H: Fn(&T, $($Arg,)* R) -> R,
                    {
                        // SAFETY: as in the pre-hook dispatcher.
                        let context = unsafe { &*context };
                        // The guard lives through the original and the transform,
                        // so reentry from either bypasses the handler.
                        let busy = context.state.enter();
                        // SAFETY: as in the pre-hook dispatcher. The result is
                        // copied so a panicking handler can fall back to it.
                        let original_result = unsafe { (context.original)(this, $($arg,)*) };
                        if busy.is_none() {
                            return original_result;
                        }
                        context
                            .state
                            .run(|| {
                                // SAFETY: the post-hook contract requires `this` to
                                // designate a live `T` after the original returns.
                                // The busy guard admits only one handler, and the
                                // handler contract permits shared, non-mutating
                                // access only.
                                (context.handler)(unsafe { &*this }, $($arg,)* original_result)
                            })
                            .unwrap_or(original_result)
                    }

                    // SAFETY: the caller guarantees that `original` has this hook's
                    // signature, which `dispatch` extends with the context pointer.
                    unsafe {
                        Dispatch::new::<[<RawMethod $($Arg)*>]<R, T, $($Arg,)*>, H>(
                            original,
                            self,
                            dispatch::<R, T, $($Arg,)* H> as *const (),
                        )
                    }
                }
            }
        }
    };
}
impl_hooks!();
impl_hooks!(a: A);
impl_hooks!(a: A, b: B);
impl_hooks!(a: A, b: B, c: C);
impl_hooks!(a: A, b: B, c: C, d: D);
impl_hooks!(a: A, b: B, c: C, d: D, e: E);

pub(super) struct TrampolineStorage {
    module: Mutex<JITModule>,
}

impl TrampolineStorage {
    pub(super) fn global() -> Result<&'static Self, TrampolineError> {
        static STORAGE: OnceLock<Result<TrampolineStorage, String>> = OnceLock::new();
        STORAGE
            .get_or_init(|| {
                let builder = JITBuilder::new(cranelift_module::default_libcall_names())
                    .map_err(|error| error.to_string())?;
                Ok(Self {
                    module: Mutex::new(JITModule::new(builder)),
                })
            })
            .as_ref()
            .map_err(|message| TrampolineError::Initialization(message.clone()))
    }

    /// Compiles a function with the hooked method's signature that calls the
    /// dispatcher with the context prepended to its arguments.
    pub(super) fn make_trampoline(
        &self,
        dispatch: &Dispatch,
    ) -> Result<*const (), TrampolineError> {
        let mut module = self.module.lock();
        let pointer = module.target_config().pointer_type();
        let original_signature = (dispatch.original_signature)(&module);
        let mut dispatcher_signature = original_signature.clone();
        dispatcher_signature
            .params
            .insert(0, AbiParam::new(pointer));

        let mut ctx = module.make_context();
        ctx.func.signature = original_signature;
        let mut builder_context = FunctionBuilderContext::new();
        let mut builder = FunctionBuilder::new(&mut ctx.func, &mut builder_context);
        let block = builder.create_block();
        builder.append_block_params_for_function_params(block);
        builder.switch_to_block(block);
        builder.seal_block(block);
        let context = builder
            .ins()
            .iconst(pointer, dispatch.context_address() as i64);
        let dispatcher = builder.ins().iconst(pointer, dispatch.dispatcher as i64);
        let arguments: Vec<Value> = std::iter::once(context)
            .chain(builder.block_params(block).iter().copied())
            .collect();
        let dispatcher_signature = builder.import_signature(dispatcher_signature);
        let call = builder
            .ins()
            .call_indirect(dispatcher_signature, dispatcher, &arguments);
        let results = builder.inst_results(call).to_vec();
        builder.ins().return_(&results);
        builder.finalize();

        let function = module
            .declare_anonymous_function(&ctx.func.signature)
            .map_err(|error| TrampolineError::Compilation(Box::new(error)))?;
        module
            .define_function(function, &mut ctx)
            .map_err(|error| TrampolineError::Compilation(Box::new(error)))?;
        module
            .finalize_definitions()
            .map_err(|error| TrampolineError::Finalization(Box::new(error)))?;
        Ok(module.get_finalized_function(function).cast())
    }
}

/// Scalar and pointer types a hook can pass through a trampoline.
pub trait AsCraneliftAbi: sealed::Abi {
    /// This type's Cranelift parameter on a target with `pointer`-typed
    /// pointers.
    fn as_cranelift_abi(pointer: Type) -> AbiParam;
}

/// Implements [`AsCraneliftAbi`] for `<generics> type => |pointer| param;`
/// entries. The generic list is mandatory (`<>` when empty) so it can't be
/// mistaken for the start of a qualified type.
macro_rules! cranelift_abi {
    ($(<$($generic:ident)?> $t:ty => |$pointer:ident| $abi:expr;)*) => {$(
        impl<$($generic)?> sealed::Abi for $t {}
        impl<$($generic)?> AsCraneliftAbi for $t {
            fn as_cranelift_abi($pointer: Type) -> AbiParam {
                $abi
            }
        }
    )*};
}

cranelift_abi! {
    <T> *const T => |pointer| AbiParam::new(pointer);
    <T> *mut T => |pointer| AbiParam::new(pointer);
    <T> &T => |pointer| AbiParam::new(pointer);
    <T> &mut T => |pointer| AbiParam::new(pointer);
    <> usize => |pointer| AbiParam::new(pointer);
    <> isize => |pointer| AbiParam::new(pointer);
    <> f32 => |_pointer| AbiParam::new(types::F32);
    <> f64 => |_pointer| AbiParam::new(types::F64);
    <> u32 => |_pointer| AbiParam::new(types::I32);
    <> i32 => |_pointer| AbiParam::new(types::I32);
    <> u16 => |_pointer| AbiParam::new(types::I16).uext();
    <> i16 => |_pointer| AbiParam::new(types::I16).sext();
    <> u8 => |_pointer| AbiParam::new(types::I8).uext();
    <> i8 => |_pointer| AbiParam::new(types::I8).sext();
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::alloc::{GlobalAlloc, Layout, System};
    use std::cell::Cell;
    use std::sync::{
        atomic::{AtomicU32, AtomicUsize},
        Arc, Barrier,
    };

    struct ThreadTrackingAllocator;

    thread_local! {
        static TRACK_ALLOCATIONS: Cell<bool> = const { Cell::new(false) };
        static ALLOCATION_COUNT: Cell<usize> = const { Cell::new(0) };
    }

    fn record_allocation() {
        if TRACK_ALLOCATIONS.get() {
            ALLOCATION_COUNT.set(ALLOCATION_COUNT.get() + 1);
        }
    }

    unsafe impl GlobalAlloc for ThreadTrackingAllocator {
        unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
            record_allocation();
            unsafe { System.alloc(layout) }
        }

        unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
            record_allocation();
            unsafe { System.alloc_zeroed(layout) }
        }

        unsafe fn realloc(&self, pointer: *mut u8, layout: Layout, size: usize) -> *mut u8 {
            record_allocation();
            unsafe { System.realloc(pointer, layout, size) }
        }

        unsafe fn dealloc(&self, pointer: *mut u8, layout: Layout) {
            unsafe { System.dealloc(pointer, layout) }
        }
    }

    #[global_allocator]
    static TEST_ALLOCATOR: ThreadTrackingAllocator = ThreadTrackingAllocator;

    fn allocations_during<T>(operation: impl FnOnce() -> T) -> (T, usize) {
        ALLOCATION_COUNT.set(0);
        TRACK_ALLOCATIONS.set(true);
        let result = operation();
        TRACK_ALLOCATIONS.set(false);
        (result, ALLOCATION_COUNT.get())
    }

    #[derive(Default)]
    struct Target {
        original_calls: AtomicU32,
    }

    impl Target {
        fn original_calls(&self) -> u32 {
            self.original_calls.load(Ordering::Relaxed)
        }
    }

    unsafe extern "C" fn original(this: *mut Target, argument: u32) -> u32 {
        unsafe { &*this }
            .original_calls
            .fetch_add(1, Ordering::Relaxed);
        argument + 1
    }

    type Hooked = unsafe extern "C" fn(*mut Target, u32) -> u32;

    fn pre_dispatch(handler: impl Fn(&Target, u32) + Send + Sync + 'static) -> Dispatch {
        unsafe {
            <_ as ThunkablePreHook<u32, Target, (u32,)>>::into_dispatch(
                handler,
                original as *const (),
            )
        }
    }

    fn post_dispatch(
        handler: impl Fn(&Target, u32, u32) -> u32 + Send + Sync + 'static,
    ) -> Dispatch {
        unsafe {
            <_ as ThunkablePostHook<u32, Target, (u32,)>>::into_dispatch(
                handler,
                original as *const (),
            )
        }
    }

    /// JIT-compiles a trampoline for `dispatch`, typed as the hooked method `F`.
    unsafe fn compile<F: Copy>(dispatch: &Dispatch) -> F {
        let trampoline = TrampolineStorage::global()
            .unwrap()
            .make_trampoline(dispatch)
            .unwrap();
        unsafe { std::mem::transmute_copy(&trampoline) }
    }

    fn call(hooked: Hooked, target: &Target, argument: u32) -> u32 {
        unsafe { hooked(ptr::from_ref(target).cast_mut(), argument) }
    }

    #[derive(Clone, Copy, Debug)]
    enum Kind {
        Pre,
        Post,
    }

    impl Kind {
        const ALL: [Self; 2] = [Self::Pre, Self::Post];

        /// Hooks `original` with `body`; the post-hook adds 100 to its result.
        fn hook(self, body: impl Fn(&Target) + Send + Sync + 'static) -> Dispatch {
            match self {
                Self::Pre => pre_dispatch(move |this, _| body(this)),
                Self::Post => post_dispatch(move |this, _, result| {
                    body(this);
                    result + 100
                }),
            }
        }

        /// What a handler that runs to completion adds to the original result.
        fn bonus(self) -> u32 {
            match self {
                Self::Pre => 0,
                Self::Post => 100,
            }
        }
    }

    #[test]
    fn pre_hook_runs_handler_then_original() {
        let observed = Arc::new(AtomicU32::new(0));
        let dispatch = pre_dispatch({
            let observed = Arc::clone(&observed);
            move |this, argument| {
                assert_eq!(this.original_calls(), 0);
                observed.store(argument, Ordering::Relaxed);
            }
        });
        let hooked: Hooked = unsafe { compile(&dispatch) };
        let target = Target::default();

        assert_eq!(call(hooked, &target, 41), 42);
        assert_eq!(observed.load(Ordering::Relaxed), 41);
        assert_eq!(target.original_calls(), 1);
    }

    #[test]
    fn post_hook_runs_original_then_transforms_result() {
        let handler_calls = Arc::new(AtomicU32::new(0));
        let dispatch = post_dispatch({
            let handler_calls = Arc::clone(&handler_calls);
            move |this, argument, original_result| {
                assert_eq!(this.original_calls(), 1);
                assert_eq!(argument, 41);
                assert_eq!(original_result, 42);
                handler_calls.fetch_add(1, Ordering::Relaxed);
                original_result + 100
            }
        });
        let hooked: Hooked = unsafe { compile(&dispatch) };
        let target = Target::default();

        assert_eq!(call(hooked, &target, 41), 142);
        assert_eq!(target.original_calls(), 1);
        assert_eq!(handler_calls.load(Ordering::Relaxed), 1);
    }

    #[test]
    fn handler_panic_disables_it_and_calls_original_once() {
        for kind in Kind::ALL {
            let handler_calls = Arc::new(AtomicU32::new(0));
            let dispatch = kind.hook({
                let handler_calls = Arc::clone(&handler_calls);
                move |_| {
                    handler_calls.fetch_add(1, Ordering::Relaxed);
                    panic!("expected {kind:?} hook panic");
                }
            });
            let hooked: Hooked = unsafe { compile(&dispatch) };
            let target = Target::default();

            assert_eq!(call(hooked, &target, 1), 2, "{kind:?}");
            assert_eq!(call(hooked, &target, 2), 3, "{kind:?}");
            assert_eq!(handler_calls.load(Ordering::Relaxed), 1, "{kind:?}");
            assert_eq!(target.original_calls(), 2, "{kind:?}");
        }
    }

    #[test]
    fn panic_payload_destructor_cannot_escape_dispatch() {
        struct PanicsOnDrop;
        impl Drop for PanicsOnDrop {
            fn drop(&mut self) {
                panic!("panic payload destructor");
            }
        }

        let dispatch = pre_dispatch(|_, _| std::panic::panic_any(PanicsOnDrop));
        let hooked: Hooked = unsafe { compile(&dispatch) };
        let target = Target::default();

        assert_eq!(call(hooked, &target, 7), 8);
        assert_eq!(target.original_calls(), 1);
    }

    #[test]
    fn concurrent_entry_bypasses_without_waiting() {
        for kind in Kind::ALL {
            let entered = Arc::new(Barrier::new(2));
            let release = Arc::new(Barrier::new(2));
            let handler_calls = Arc::new(AtomicU32::new(0));
            let dispatch = kind.hook({
                let (entered, release) = (Arc::clone(&entered), Arc::clone(&release));
                let handler_calls = Arc::clone(&handler_calls);
                move |_| {
                    handler_calls.fetch_add(1, Ordering::Relaxed);
                    entered.wait();
                    release.wait();
                }
            });
            let hooked: Hooked = unsafe { compile(&dispatch) };
            let target = Target::default();

            std::thread::scope(|scope| {
                let first = scope.spawn(|| call(hooked, &target, 10));
                entered.wait();
                assert_eq!(call(hooked, &target, 20), 21, "{kind:?}");
                release.wait();
                assert_eq!(first.join().unwrap(), 11 + kind.bonus(), "{kind:?}");
            });

            assert_eq!(handler_calls.load(Ordering::Relaxed), 1, "{kind:?}");
            assert_eq!(target.original_calls(), 2, "{kind:?}");
        }
    }

    #[test]
    fn nested_entry_bypasses_handler_and_calls_original() {
        for kind in Kind::ALL {
            let reentry = Arc::new(OnceLock::<Hooked>::new());
            let handler_calls = Arc::new(AtomicU32::new(0));
            let nested_result = Arc::new(AtomicU32::new(0));
            let dispatch = kind.hook({
                let reentry = Arc::clone(&reentry);
                let handler_calls = Arc::clone(&handler_calls);
                let nested_result = Arc::clone(&nested_result);
                move |this| {
                    handler_calls.fetch_add(1, Ordering::Relaxed);
                    let result = call(*reentry.get().unwrap(), this, 40);
                    nested_result.store(result, Ordering::Relaxed);
                }
            });
            let hooked: Hooked = unsafe { compile(&dispatch) };
            reentry.set(hooked).unwrap();
            let target = Target::default();

            assert_eq!(call(hooked, &target, 1), 2 + kind.bonus(), "{kind:?}");
            assert_eq!(nested_result.load(Ordering::Relaxed), 41, "{kind:?}");
            assert_eq!(handler_calls.load(Ordering::Relaxed), 1, "{kind:?}");
            assert_eq!(target.original_calls(), 2, "{kind:?}");
        }
    }

    #[test]
    fn warmed_trampoline_dispatch_makes_no_allocations() {
        for kind in Kind::ALL {
            let dispatch = kind.hook(|_| {});
            let hooked: Hooked = unsafe { compile(&dispatch) };
            let target = Target::default();
            assert_eq!(call(hooked, &target, 0), 1 + kind.bonus(), "{kind:?}");

            let (result, allocations) = allocations_during(|| call(hooked, &target, 41));

            assert_eq!(result, 42 + kind.bonus(), "{kind:?}");
            assert_eq!(allocations, 0, "{kind:?}");
        }
    }

    #[test]
    fn jit_trampolines_bake_distinct_contexts() {
        let counting = |counter: &Arc<AtomicU32>| {
            let counter = Arc::clone(counter);
            pre_dispatch(move |_, argument| counter.store(argument, Ordering::Relaxed))
        };
        let first_calls = Arc::new(AtomicU32::new(0));
        let second_calls = Arc::new(AtomicU32::new(0));
        let first = counting(&first_calls);
        let second = counting(&second_calls);
        let first_hooked: Hooked = unsafe { compile(&first) };
        let second_hooked: Hooked = unsafe { compile(&second) };
        let target = Target::default();

        assert_eq!(call(first_hooked, &target, 30), 31);
        assert_eq!(call(second_hooked, &target, 40), 41);
        assert_eq!(first_calls.load(Ordering::Relaxed), 30);
        assert_eq!(second_calls.load(Ordering::Relaxed), 40);
        assert_eq!(target.original_calls(), 2);
    }

    #[test]
    fn jit_preserves_narrow_signed_arguments_and_returns() {
        struct NarrowTarget;
        unsafe extern "C" fn narrow_original(_: *mut NarrowTarget, value: i8) -> i8 {
            value.wrapping_sub(1)
        }
        let dispatch = unsafe {
            <_ as ThunkablePreHook<i8, NarrowTarget, (i8,)>>::into_dispatch(
                |_: &NarrowTarget, _: i8| {},
                narrow_original as *const (),
            )
        };
        let hooked: unsafe extern "C" fn(*mut NarrowTarget, i8) -> i8 =
            unsafe { compile(&dispatch) };

        assert_eq!(unsafe { hooked(&mut NarrowTarget, -100) }, -101);
    }

    #[test]
    fn jit_round_trips_advertised_scalar_and_pointer_types() {
        struct AbiTarget;

        macro_rules! assert_round_trip {
            ($type:ty, $value:expr) => {{
                unsafe extern "C" fn original(_: *mut AbiTarget, value: $type) -> $type {
                    value
                }
                let dispatch = unsafe {
                    <_ as ThunkablePreHook<$type, AbiTarget, ($type,)>>::into_dispatch(
                        |_: &AbiTarget, _: $type| {},
                        original as *const (),
                    )
                };
                let hooked: unsafe extern "C" fn(*mut AbiTarget, $type) -> $type =
                    unsafe { compile(&dispatch) };
                assert_eq!(unsafe { hooked(&mut AbiTarget, $value) }, $value);
            }};
        }

        assert_round_trip!(u8, 201);
        assert_round_trip!(i8, -101);
        assert_round_trip!(u16, 50_001);
        assert_round_trip!(i16, -20_001);
        assert_round_trip!(u32, 3_000_000_001);
        assert_round_trip!(i32, -2_000_000_001);
        assert_round_trip!(usize, usize::MAX / 3);
        assert_round_trip!(isize, isize::MIN / 3);
        assert_round_trip!(f32, -123.25);
        assert_round_trip!(f64, 987_654.125);
        assert_round_trip!(*const u8, ptr::without_provenance(0x1234));
        assert_round_trip!(*mut u8, ptr::without_provenance_mut(0x5678));
    }

    #[test]
    fn jit_round_trips_zero_and_five_argument_arities() {
        #[derive(Default)]
        struct AbiTarget {
            observed: AtomicUsize,
        }

        unsafe extern "C" fn zero_original(_: *mut AbiTarget) -> isize {
            -77
        }
        let zero = unsafe {
            <_ as ThunkablePreHook<isize, AbiTarget, ()>>::into_dispatch(
                |_: &AbiTarget| {},
                zero_original as *const (),
            )
        };
        let zero_hooked: unsafe extern "C" fn(*mut AbiTarget) -> isize = unsafe { compile(&zero) };
        let mut target = AbiTarget::default();
        assert_eq!(unsafe { zero_hooked(&mut target) }, -77);

        fn sum(small: u8, signed: i16, wide: usize, float: f32, pointer: *const u8) -> usize {
            small as usize
                + signed.unsigned_abs() as usize
                + wide
                + float as usize
                + pointer as usize
        }
        unsafe extern "C" fn mixed_original(
            _: *mut AbiTarget,
            small: u8,
            signed: i16,
            wide: usize,
            float: f32,
            pointer: *const u8,
        ) -> usize {
            sum(small, signed, wide, float, pointer)
        }
        let mixed = unsafe {
            <_ as ThunkablePreHook<usize, AbiTarget, (u8, i16, usize, f32, *const u8)>>::into_dispatch(
                |this: &AbiTarget, small: u8, signed: i16, wide: usize, float: f32, pointer: *const u8| {
                    this.observed
                        .store(sum(small, signed, wide, float, pointer), Ordering::Relaxed);
                },
                mixed_original as *const (),
            )
        };
        type Mixed = unsafe extern "C" fn(*mut AbiTarget, u8, i16, usize, f32, *const u8) -> usize;
        let mixed_hooked: Mixed = unsafe { compile(&mixed) };
        let pointer = ptr::without_provenance(0x9000);
        let expected = 7 + 13 + 29 + 3 + pointer as usize;

        assert_eq!(
            unsafe { mixed_hooked(&mut target, 7, -13, 29, 3.5, pointer) },
            expected
        );
        assert_eq!(target.observed.load(Ordering::Relaxed), expected);
    }
}

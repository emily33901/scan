//! Portable, bounded evaluation of typed binary address-resolution plans.

mod aarch64;
mod x86_64;

use std::error::Error as StdError;
use std::ops::Range;

use thiserror::Error;

/// The only schema version this crate writes or accepts.
pub const SCHEMA_VERSION: u32 = 2;

/// Applies a recipe's signed match offset to a raw target address.
pub fn apply_match_offset(raw_match: u64, match_offset: i64) -> Result<u64, MatchOffsetError> {
    raw_match
        .checked_add_signed(match_offset)
        .ok_or(MatchOffsetError {
            raw_match,
            match_offset,
        })
}

/// The raw match and signed offset do not identify a target address.
#[derive(Clone, Copy, Debug, Eq, Error, PartialEq)]
#[error("match offset {match_offset} overflows raw match address {raw_match:#x}")]
#[non_exhaustive]
pub struct MatchOffsetError {
    pub raw_match: u64,
    pub match_offset: i64,
}

#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "snake_case"))]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum TargetArchitecture {
    X86_64,
    Aarch64,
}

#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "snake_case"))]
/// Discriminants are sizes in bytes.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum PointerWidth {
    U32 = 4,
    U64 = 8,
}

impl PointerWidth {
    const fn bytes(self) -> usize {
        self as usize
    }
}

#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "snake_case"))]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ByteOrder {
    Little,
    Big,
}

#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(deny_unknown_fields))]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct TargetContext {
    pub architecture: TargetArchitecture,
    pub pointer_width: PointerWidth,
    pub byte_order: ByteOrder,
}

impl TargetContext {
    /// Whether a real target matches. AArch64 has big-endian and ILP32
    /// variants and x86-64 has x32, but no x86-64 target is big-endian.
    const fn is_supported(self) -> bool {
        !matches!(
            (self.architecture, self.byte_order),
            (TargetArchitecture::X86_64, ByteOrder::Big)
        )
    }
}

#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "snake_case"))]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ValueKind {
    Address,
    Signed,
    Unsigned,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Value {
    Address(u64),
    Signed(i64),
    Unsigned(u64),
}

impl Value {
    pub const fn kind(self) -> ValueKind {
        match self {
            Self::Address(_) => ValueKind::Address,
            Self::Signed(_) => ValueKind::Signed,
            Self::Unsigned(_) => ValueKind::Unsigned,
        }
    }

    pub fn into_address(self) -> Result<u64, ValueKind> {
        match self {
            Self::Address(value) => Ok(value),
            other => Err(other.kind()),
        }
    }
}

#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "snake_case"))]
/// Discriminants are sizes in bytes.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum IntegerWidth {
    U8 = 1,
    U16 = 2,
    U32 = 4,
    U64 = 8,
}

impl IntegerWidth {
    const fn bytes(self) -> usize {
        self as usize
    }
}

#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "snake_case"))]
/// Discriminants are sizes in bytes.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SignedIntegerWidth {
    I8 = 1,
    I16 = 2,
    I32 = 4,
    I64 = 8,
}

impl SignedIntegerWidth {
    const fn bytes(self) -> usize {
        self as usize
    }
}

#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(
    feature = "serde",
    serde(rename_all = "snake_case", deny_unknown_fields)
)]
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum Assertion {
    /// The integer value of the current value is a multiple of this power of two.
    Aligned(usize),
    IntegerRange {
        min: i64,
        max: i64,
    },
    /// This many bytes from the current address are readable.
    Readable(usize),
    /// This many bytes from the current address are writable.
    Writable(usize),
    /// The current address is executable and instruction-aligned for the target.
    Executable,
    /// The current address lies in the module this evaluation is scoped to.
    ModuleRange,
    /// The current address lies in that module's selected code section.
    InCodeSection,
    /// The current address starts an instruction in the selected code section.
    /// Only fixed-width targets can prove this without decoding.
    InstructionBoundary,
    /// The current address holds this NUL-terminated string.
    StringValue {
        value: String,
        #[cfg_attr(feature = "serde", serde(default))]
        encoding: StringEncoding,
    },
}

#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "snake_case"))]
#[derive(Clone, Copy, Default, Debug, Eq, PartialEq)]
pub enum StringEncoding {
    #[default]
    Utf8,
    Utf16Le,
}

#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(
    feature = "serde",
    serde(rename_all = "snake_case", deny_unknown_fields)
)]
#[derive(Clone, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum Step {
    Assert(Assertion),
    Add {
        offset: i64,
    },
    ReadPointer {
        offset: i64,
        width: PointerWidth,
    },
    ReadUnsigned {
        offset: i64,
        width: IntegerWidth,
    },
    /// Reads a target-endian scalar and sign extends it to i64.
    ReadSigned {
        offset: i64,
        width: SignedIntegerWidth,
    },
    UnsignedToAddress {},
    /// Resolves a decoded RIP-relative disp32 from the end of the instruction.
    /// The caller supplies validated decoder metadata; this does not decode an opcode.
    X86ResolvePcRelative {
        displacement_offset: u64,
        instruction_length: u64,
    },
    X86FollowDirectBranch {},
    Arm64ReadImmediate {},
    Arm64ResolveImmediateRelative {},
    Arm64ResolvePageOffset {
        instruction_offset: u64,
    },
    Arm64FollowDirectBranch {},
}

impl Step {
    /// The step's schema name, as it is keyed on the wire.
    pub const fn name(&self) -> &'static str {
        match self {
            Self::Assert(_) => "assert",
            Self::Add { .. } => "add",
            Self::ReadPointer { .. } => "read_pointer",
            Self::ReadUnsigned { .. } => "read_unsigned",
            Self::ReadSigned { .. } => "read_signed",
            Self::UnsignedToAddress {} => "unsigned_to_address",
            Self::X86ResolvePcRelative { .. } => "x86_resolve_pc_relative",
            Self::X86FollowDirectBranch {} => "x86_follow_direct_branch",
            Self::Arm64ReadImmediate {} => "arm64_read_immediate",
            Self::Arm64ResolveImmediateRelative {} => "arm64_resolve_immediate_relative",
            Self::Arm64ResolvePageOffset { .. } => "arm64_resolve_page_offset",
            Self::Arm64FollowDirectBranch {} => "arm64_follow_direct_branch",
        }
    }

    const fn required_architecture(&self) -> Option<TargetArchitecture> {
        match self {
            Self::X86ResolvePcRelative { .. } | Self::X86FollowDirectBranch {} => {
                Some(TargetArchitecture::X86_64)
            }
            Self::Arm64ReadImmediate {}
            | Self::Arm64ResolveImmediateRelative {}
            | Self::Arm64ResolvePageOffset { .. }
            | Self::Arm64FollowDirectBranch {} => Some(TargetArchitecture::Aarch64),
            _ => None,
        }
    }
}

/// A versioned plan with an explicitly declared terminal value type.
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(deny_unknown_fields))]
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Plan {
    schema_version: SchemaVersion,
    pub result: ValueKind,
    pub steps: Vec<Step>,
}

/// A plan's `schema_version` field: written as [`SCHEMA_VERSION`], and any
/// other version is rejected on read.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct SchemaVersion;

#[cfg(feature = "serde")]
impl serde::Serialize for SchemaVersion {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_u32(SCHEMA_VERSION)
    }
}

#[cfg(feature = "serde")]
impl<'de> serde::Deserialize<'de> for SchemaVersion {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let version = <u32 as serde::Deserialize>::deserialize(deserializer)?;
        if version != SCHEMA_VERSION {
            return Err(serde::de::Error::custom(format_args!(
                "unsupported schema version {version}; expected {SCHEMA_VERSION}"
            )));
        }
        Ok(Self)
    }
}

impl Plan {
    pub fn new(result: ValueKind, steps: Vec<Step>) -> Self {
        Self {
            schema_version: SchemaVersion,
            result,
            steps,
        }
    }

    pub const fn schema_version(&self) -> u32 {
        SCHEMA_VERSION
    }

    pub fn evaluate<M: PlanMemory + ?Sized>(
        &self,
        memory: &M,
        start: u64,
        context: TargetContext,
        limits: Limits,
    ) -> Result<Value, EvaluationError<M::Error>> {
        evaluate(self, memory, start, context, limits)
    }
}

/// Describes why the evaluator is requesting target bytes.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum ReadPurpose {
    Instruction,
    Pointer,
    Unsigned,
    Signed,
    /// Bytes compared by a [`Assertion::StringValue`] assertion.
    String,
}

/// A memory permission required by an assertion.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Permission {
    Read,
    Write,
    Execute,
}

/// Checked access to the target's virtual address space, plus the facts that
/// assertions are evaluated against.
///
/// Only [`read_exact`](Self::read_exact) is required. A backend that cannot
/// answer a fact query keeps the default, and assertions that need that fact
/// fail with [`EvaluationErrorCause::UnsupportedAssertion`].
pub trait PlanMemory {
    type Error: StdError + 'static;

    fn read_exact(
        &self,
        target_address: u64,
        purpose: ReadPurpose,
        destination: &mut [u8],
    ) -> Result<(), Self::Error>;

    /// Whether every byte of `range` is mapped with `permission`.
    ///
    /// `Some(false)` means the backend could not show the whole range is
    /// permitted. That includes its own lookup failing or exceeding a bound,
    /// so a permission assertion fails rather than surfacing a memory error.
    fn has_permission(&self, _range: Range<u64>, _permission: Permission) -> Option<bool> {
        None
    }

    /// Whether `address` lies in the module this evaluation is scoped to.
    fn module_contains(&self, _address: u64) -> Option<bool> {
        None
    }

    /// The address range of the scoped module's selected code section.
    fn code_section(&self) -> Option<Range<u64>> {
        None
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Limits {
    pub max_steps: usize,
    pub max_instruction_bytes: usize,
    pub max_reads: usize,
    pub max_read_bytes: usize,
}

impl Default for Limits {
    fn default() -> Self {
        Self {
            max_steps: 128,
            max_instruction_bytes: 4_096,
            max_reads: 1_024,
            max_read_bytes: 64 * 1_024,
        }
    }
}

#[derive(Debug, Error)]
#[error("{}: {cause}", failed_at(.step))]
pub struct EvaluationError<E: StdError + 'static> {
    /// The failing step's index and [name](Step::name), or `None` when the
    /// plan as a whole is rejected (its context, step count, or result kind).
    pub step: Option<(usize, &'static str)>,
    #[source]
    pub cause: EvaluationErrorCause<E>,
}

fn failed_at(step: &Option<(usize, &'static str)>) -> String {
    match step {
        Some((index, name)) => format!("plan step {index} ({name}) failed"),
        None => "plan rejected".to_owned(),
    }
}

#[derive(Debug, Error)]
#[non_exhaustive]
pub enum EvaluationErrorCause<E: StdError + 'static> {
    #[error("plan has {actual} steps, exceeding limit {limit}")]
    StepLimitExceeded { actual: usize, limit: usize },
    #[error("instruction reads used {actual} bytes, exceeding limit {limit}")]
    InstructionByteLimitExceeded { actual: usize, limit: usize },
    #[error("memory reads used {actual} operations, exceeding limit {limit}")]
    ReadLimitExceeded { actual: usize, limit: usize },
    #[error("memory reads used {actual} bytes, exceeding limit {limit}")]
    ReadByteLimitExceeded { actual: usize, limit: usize },
    /// A step needs a different kind of input, or the plan produced a
    /// different kind than it declares.
    #[error("expected {expected:?} value, but got {actual:?}")]
    KindMismatch {
        expected: ValueKind,
        actual: ValueKind,
    },
    #[error("address calculation overflowed")]
    AddressOverflow,
    #[error(
        "disp32 at offset {displacement_offset} is outside x86 instruction length {instruction_length} (1..={max})",
        max = x86_64::MAX_INSTRUCTION_LENGTH
    )]
    InvalidPcRelativeField {
        displacement_offset: u64,
        instruction_length: u64,
    },
    #[error("unsupported target context: {0:?}")]
    UnsupportedTargetContext(TargetContext),
    #[error("null pointer read")]
    NullPointer,
    #[error("pointer width {width:?} does not match target width {target:?}")]
    PointerWidthMismatch {
        width: PointerWidth,
        target: PointerWidth,
    },
    #[error("operation requires {required:?}, but target architecture is {actual:?}")]
    UnsupportedArchitecture {
        required: TargetArchitecture,
        actual: TargetArchitecture,
    },
    #[error("target memory provider cannot answer this assertion")]
    UnsupportedAssertion,
    #[error("assertion {assertion:?} does not hold for {value:?}")]
    AssertionFailed { assertion: Assertion, value: Value },
    #[error("memory access failed")]
    Memory(#[source] E),
    #[error("instruction decoding failed")]
    Instruction(#[from] InstructionError),
}

#[derive(Debug, Error, Clone, Eq, PartialEq)]
#[non_exhaustive]
pub enum InstructionError {
    #[error("unsupported instruction opcode {opcode:#010x}")]
    UnsupportedOpcode { opcode: u32 },
    #[error("ADRP destination x{adrp_destination} does not match pair base x{pair_base}")]
    RegisterMismatch { adrp_destination: u8, pair_base: u8 },
    #[error("ADRP destination is the zero register")]
    AdrpToZeroRegister,
    #[error("instruction address calculation overflowed")]
    AddressOverflow,
}

/// A running total that must stay within its limit.
struct Budget {
    used: usize,
    limit: usize,
}

impl Budget {
    const fn new(limit: usize) -> Self {
        Self { used: 0, limit }
    }

    /// Adds `amount`, or reports the would-be total via `exceeded(actual, limit)`.
    fn spend<E: StdError + 'static>(
        &mut self,
        amount: usize,
        exceeded: fn(usize, usize) -> EvaluationErrorCause<E>,
    ) -> Result<(), EvaluationErrorCause<E>> {
        let used = self.used.saturating_add(amount);
        if used > self.limit {
            return Err(exceeded(used, self.limit));
        }
        self.used = used;
        Ok(())
    }
}

struct Evaluation<'a, M: ?Sized> {
    memory: &'a M,
    context: TargetContext,
    reads: Budget,
    read_bytes: Budget,
    instruction_bytes: Budget,
}

impl<M: PlanMemory + ?Sized> Evaluation<'_, M> {
    fn new(memory: &M, context: TargetContext, limits: Limits) -> Evaluation<'_, M> {
        Evaluation {
            memory,
            context,
            reads: Budget::new(limits.max_reads),
            read_bytes: Budget::new(limits.max_read_bytes),
            instruction_bytes: Budget::new(limits.max_instruction_bytes),
        }
    }

    fn step(&mut self, value: Value, step: &Step) -> Result<Value, EvaluationErrorCause<M::Error>> {
        let architecture = self.context.architecture;
        if let Some(required) = step
            .required_architecture()
            .filter(|&required| required != architecture)
        {
            return Err(EvaluationErrorCause::UnsupportedArchitecture {
                required,
                actual: architecture,
            });
        }

        let address = require_address(value);
        Ok(match *step {
            Step::Assert(ref assertion) => {
                if !self.assertion_holds(value, assertion)? {
                    return Err(EvaluationErrorCause::AssertionFailed {
                        assertion: assertion.clone(),
                        value,
                    });
                }
                value
            }
            Step::Add { offset } => Value::Address(checked_add_signed(address?, offset)?),
            Step::ReadPointer { offset, width } => {
                Value::Address(self.read_pointer(checked_add_signed(address?, offset)?, width)?)
            }
            Step::ReadUnsigned { offset, width } => Value::Unsigned(self.read_data(
                checked_add_signed(address?, offset)?,
                ReadPurpose::Unsigned,
                width.bytes(),
            )?),
            Step::ReadSigned { offset, width } => {
                let raw = self.read_data(
                    checked_add_signed(address?, offset)?,
                    ReadPurpose::Signed,
                    width.bytes(),
                )?;
                Value::Signed(sign_extend(raw, 8 * width.bytes() as u32))
            }
            Step::UnsignedToAddress {} => match value {
                Value::Unsigned(value) => Value::Address(value),
                other => {
                    return Err(EvaluationErrorCause::KindMismatch {
                        expected: ValueKind::Unsigned,
                        actual: other.kind(),
                    })
                }
            },
            Step::X86ResolvePcRelative {
                displacement_offset,
                instruction_length,
            } => {
                let address = address?;
                let field = x86_64::pc_relative_field(displacement_offset, instruction_length)
                    .ok_or(EvaluationErrorCause::InvalidPcRelativeField {
                        displacement_offset,
                        instruction_length,
                    })?;
                Value::Address(self.resolve_x86_relative(address, field)?)
            }
            Step::X86FollowDirectBranch {} => Value::Address(self.follow_x86_branch(address?)?),
            Step::Arm64ReadImmediate {} => {
                Value::Signed(aarch64::instruction_immediate(self.read_a64(address?)?)?)
            }
            Step::Arm64ResolveImmediateRelative {} => {
                let address = address?;
                let immediate = aarch64::instruction_immediate(self.read_a64(address)?)?;
                Value::Address(checked_add_signed(address, immediate)?)
            }
            Step::Arm64ResolvePageOffset { instruction_offset } => {
                let first_address = checked_add(address?, instruction_offset)?;
                let first = self.read_a64(first_address)?;
                let second = self.read_a64(checked_add(first_address, 4)?)?;
                Value::Address(aarch64::page_pair_target(first_address, first, second)?)
            }
            Step::Arm64FollowDirectBranch {} => {
                let address = address?;
                Value::Address(aarch64::direct_branch_target(
                    address,
                    self.read_a64(address)?,
                )?)
            }
        })
    }

    fn assertion_holds(
        &mut self,
        value: Value,
        assertion: &Assertion,
    ) -> Result<bool, EvaluationErrorCause<M::Error>> {
        let integer = match value {
            Value::Address(value) | Value::Unsigned(value) => i128::from(value),
            Value::Signed(value) => i128::from(value),
        };
        let address = require_address(value);
        Ok(match *assertion {
            Assertion::Aligned(alignment) => {
                alignment.is_power_of_two() && integer % alignment as i128 == 0
            }
            Assertion::IntegerRange { min, max } => {
                (i128::from(min)..=i128::from(max)).contains(&integer)
            }
            Assertion::Readable(len) => self.has_permission(address?, len, Permission::Read)?,
            Assertion::Writable(len) => self.has_permission(address?, len, Permission::Write)?,
            Assertion::Executable => {
                let address = address?;
                self.has_permission(address, 1, Permission::Execute)?
                    && self.instruction_aligned(address)
            }
            Assertion::ModuleRange => self
                .memory
                .module_contains(address?)
                .ok_or(EvaluationErrorCause::UnsupportedAssertion)?,
            Assertion::InCodeSection => self.code_section()?.contains(&address?),
            Assertion::InstructionBoundary => {
                let address = address?;
                match self.context.architecture {
                    // Variable-length instructions cannot be proven without decoding.
                    TargetArchitecture::X86_64 => {
                        return Err(EvaluationErrorCause::UnsupportedAssertion)
                    }
                    TargetArchitecture::Aarch64 => {
                        self.code_section()?.contains(&address) && self.instruction_aligned(address)
                    }
                }
            }
            Assertion::StringValue {
                ref value,
                encoding,
            } => self.string_equals(address?, value, encoding)?,
        })
    }

    /// Reads into `output`, charging every budget the read counts against.
    fn read(
        &mut self,
        address: u64,
        purpose: ReadPurpose,
        output: &mut [u8],
    ) -> Result<(), EvaluationErrorCause<M::Error>> {
        // The range's exclusive end must be addressable.
        checked_add(address, output.len() as u64)?;
        if purpose == ReadPurpose::Instruction {
            self.instruction_bytes
                .spend(output.len(), |actual, limit| {
                    EvaluationErrorCause::InstructionByteLimitExceeded { actual, limit }
                })?;
        }
        self.reads
            .spend(1, |actual, limit| EvaluationErrorCause::ReadLimitExceeded {
                actual,
                limit,
            })?;
        self.read_bytes.spend(output.len(), |actual, limit| {
            EvaluationErrorCause::ReadByteLimitExceeded { actual, limit }
        })?;
        self.memory
            .read_exact(address, purpose, output)
            .map_err(EvaluationErrorCause::Memory)
    }

    /// Reads an unsigned scalar of `len` (at most 8) bytes stored in `order`.
    fn read_scalar(
        &mut self,
        address: u64,
        purpose: ReadPurpose,
        len: usize,
        order: ByteOrder,
    ) -> Result<u64, EvaluationErrorCause<M::Error>> {
        let mut bytes = [0; 8];
        match order {
            ByteOrder::Little => {
                self.read(address, purpose, &mut bytes[..len])?;
                Ok(u64::from_le_bytes(bytes))
            }
            ByteOrder::Big => {
                self.read(address, purpose, &mut bytes[8 - len..])?;
                Ok(u64::from_be_bytes(bytes))
            }
        }
    }

    fn read_data(
        &mut self,
        address: u64,
        purpose: ReadPurpose,
        len: usize,
    ) -> Result<u64, EvaluationErrorCause<M::Error>> {
        self.read_scalar(address, purpose, len, self.context.byte_order)
    }

    fn read_pointer(
        &mut self,
        address: u64,
        width: PointerWidth,
    ) -> Result<u64, EvaluationErrorCause<M::Error>> {
        if width != self.context.pointer_width {
            return Err(EvaluationErrorCause::PointerWidthMismatch {
                width,
                target: self.context.pointer_width,
            });
        }
        match self.read_data(address, ReadPurpose::Pointer, width.bytes())? {
            0 => Err(EvaluationErrorCause::NullPointer),
            pointer => Ok(pointer),
        }
    }

    /// Reads an instruction field. x86-64 and A64 both encode instructions
    /// little-endian, whatever the target's data byte order.
    fn read_instruction(
        &mut self,
        address: u64,
        len: usize,
    ) -> Result<u64, EvaluationErrorCause<M::Error>> {
        self.read_scalar(address, ReadPurpose::Instruction, len, ByteOrder::Little)
    }

    fn read_a64(&mut self, address: u64) -> Result<u32, EvaluationErrorCause<M::Error>> {
        Ok(self.read_instruction(address, 4)? as u32)
    }

    fn follow_x86_branch(&mut self, address: u64) -> Result<u64, EvaluationErrorCause<M::Error>> {
        let mut next = address;
        let branch = x86_64::decode_direct_branch(|| -> Result<u8, EvaluationErrorCause<_>> {
            let byte = self.read_instruction(next, 1)?;
            next = checked_add(next, 1)?;
            Ok(byte as u8)
        })?;
        self.resolve_x86_relative(address, branch)
    }

    /// Resolves a signed displacement relative to its instruction's end.
    fn resolve_x86_relative(
        &mut self,
        address: u64,
        field: x86_64::RelativeField,
    ) -> Result<u64, EvaluationErrorCause<M::Error>> {
        // Validate the full instruction origin before accessing target memory.
        let origin = checked_add(address, field.instruction_length)?;
        let raw = self.read_instruction(checked_add(address, field.offset)?, field.width)?;
        checked_add_signed(origin, sign_extend(raw, 8 * field.width as u32))
    }

    fn has_permission(
        &self,
        address: u64,
        len: usize,
        permission: Permission,
    ) -> Result<bool, EvaluationErrorCause<M::Error>> {
        let end = checked_add(address, len as u64)?;
        self.memory
            .has_permission(address..end, permission)
            .ok_or(EvaluationErrorCause::UnsupportedAssertion)
    }

    fn code_section(&self) -> Result<Range<u64>, EvaluationErrorCause<M::Error>> {
        self.memory
            .code_section()
            .ok_or(EvaluationErrorCause::UnsupportedAssertion)
    }

    fn instruction_aligned(&self, address: u64) -> bool {
        match self.context.architecture {
            TargetArchitecture::X86_64 => true,
            TargetArchitecture::Aarch64 => address % 4 == 0,
        }
    }

    fn string_equals(
        &mut self,
        address: u64,
        expected: &str,
        encoding: StringEncoding,
    ) -> Result<bool, EvaluationErrorCause<M::Error>> {
        let (mut expected, terminator) = match encoding {
            StringEncoding::Utf8 => (expected.as_bytes().to_vec(), 1),
            StringEncoding::Utf16Le => (
                expected.encode_utf16().flat_map(u16::to_le_bytes).collect(),
                2,
            ),
        };
        expected.resize(expected.len() + terminator, 0);

        let mut actual = vec![0; expected.len()];
        self.read(address, ReadPurpose::String, &mut actual)?;
        Ok(actual == expected)
    }
}

fn evaluate<M: PlanMemory + ?Sized>(
    plan: &Plan,
    memory: &M,
    start: u64,
    context: TargetContext,
    limits: Limits,
) -> Result<Value, EvaluationError<M::Error>> {
    let rejected = |cause| EvaluationError { step: None, cause };
    if !context.is_supported() {
        return Err(rejected(EvaluationErrorCause::UnsupportedTargetContext(
            context,
        )));
    }
    if plan.steps.len() > limits.max_steps {
        return Err(rejected(EvaluationErrorCause::StepLimitExceeded {
            actual: plan.steps.len(),
            limit: limits.max_steps,
        }));
    }

    let mut evaluation = Evaluation::new(memory, context, limits);
    let mut value = Value::Address(start);
    for (index, step) in plan.steps.iter().enumerate() {
        value = evaluation
            .step(value, step)
            .map_err(|cause| EvaluationError {
                step: Some((index, step.name())),
                cause,
            })?;
    }

    if value.kind() != plan.result {
        return Err(rejected(EvaluationErrorCause::KindMismatch {
            expected: plan.result,
            actual: value.kind(),
        }));
    }
    Ok(value)
}

/// The address in `value`, for operations that need one.
fn require_address<E: StdError + 'static>(value: Value) -> Result<u64, EvaluationErrorCause<E>> {
    value
        .into_address()
        .map_err(|actual| EvaluationErrorCause::KindMismatch {
            expected: ValueKind::Address,
            actual,
        })
}

fn checked_add<E: StdError + 'static>(
    address: u64,
    offset: u64,
) -> Result<u64, EvaluationErrorCause<E>> {
    address
        .checked_add(offset)
        .ok_or(EvaluationErrorCause::AddressOverflow)
}

fn checked_add_signed<E: StdError + 'static>(
    address: u64,
    offset: i64,
) -> Result<u64, EvaluationErrorCause<E>> {
    address
        .checked_add_signed(offset)
        .ok_or(EvaluationErrorCause::AddressOverflow)
}

/// Sign extends the low `bits` bits of `value`.
pub(crate) fn sign_extend(value: u64, bits: u32) -> i64 {
    let shift = u64::BITS - bits;
    ((value << shift) as i64) >> shift
}

#[cfg(test)]
mod tests {
    use std::cell::RefCell;

    use super::*;

    const BASE: u64 = 0x1000;

    #[derive(Clone, Copy, Debug, Error)]
    #[error("address is outside test memory")]
    struct TestMemoryError;

    struct TestMemory(Vec<u8>);

    /// The test module spans `BASE..MODULE_END`; its code section is the first
    /// `CODE_LEN` bytes. Only bytes backed by the memory vector are readable.
    const MODULE_END: u64 = BASE + 0x100;
    const CODE_LEN: u64 = 0x10;

    impl PlanMemory for TestMemory {
        type Error = TestMemoryError;

        fn has_permission(&self, range: Range<u64>, permission: Permission) -> Option<bool> {
            let granted = match permission {
                Permission::Read => BASE..BASE + self.0.len() as u64,
                Permission::Execute => BASE..BASE + CODE_LEN,
                Permission::Write => 0..0,
            };
            Some(range.start >= granted.start && range.end <= granted.end)
        }

        fn module_contains(&self, address: u64) -> Option<bool> {
            Some((BASE..MODULE_END).contains(&address))
        }

        fn code_section(&self) -> Option<Range<u64>> {
            Some(BASE..BASE + CODE_LEN)
        }

        fn read_exact(
            &self,
            target_address: u64,
            _purpose: ReadPurpose,
            destination: &mut [u8],
        ) -> Result<(), Self::Error> {
            let offset = target_address
                .checked_sub(BASE)
                .and_then(|offset| usize::try_from(offset).ok())
                .ok_or(TestMemoryError)?;
            let end = offset
                .checked_add(destination.len())
                .ok_or(TestMemoryError)?;
            destination.copy_from_slice(self.0.get(offset..end).ok_or(TestMemoryError)?);
            Ok(())
        }
    }

    struct TrackingMemory {
        inner: TestMemory,
        purposes: RefCell<Vec<ReadPurpose>>,
    }

    impl PlanMemory for TrackingMemory {
        type Error = TestMemoryError;

        fn read_exact(
            &self,
            target_address: u64,
            purpose: ReadPurpose,
            destination: &mut [u8],
        ) -> Result<(), Self::Error> {
            self.inner
                .read_exact(target_address, purpose, destination)?;
            self.purposes.borrow_mut().push(purpose);
            Ok(())
        }
    }

    fn context(architecture: TargetArchitecture) -> TargetContext {
        TargetContext {
            architecture,
            pointer_width: PointerWidth::U64,
            byte_order: ByteOrder::Little,
        }
    }

    #[test]
    fn inline_assertion_observes_current_value_before_next_step() {
        let check = Step::Assert(Assertion::ModuleRange);
        let add = Step::Add { offset: -1 };
        let run = |steps| run(&[], TargetArchitecture::X86_64, ValueKind::Address, steps);
        assert_eq!(
            run(vec![check.clone(), add.clone()]).unwrap(),
            Value::Address(BASE - 1)
        );
        let error = run(vec![add, check]).unwrap_err();
        assert_eq!(error.step, Some((1, "assert")));
        assert_eq!(
            error.to_string(),
            "plan step 1 (assert) failed: assertion ModuleRange does not hold for Address(4095)"
        );
        assert!(matches!(
            error.cause,
            EvaluationErrorCause::AssertionFailed {
                assertion: Assertion::ModuleRange,
                value: Value::Address(address),
            } if address == BASE - 1
        ));
    }

    fn assert_at(
        bytes: &[u8],
        architecture: TargetArchitecture,
        start: u64,
        assertion: Assertion,
    ) -> Result<Value, EvaluationErrorCause<TestMemoryError>> {
        Plan::new(ValueKind::Address, vec![Step::Assert(assertion)])
            .evaluate(
                &TestMemory(bytes.to_vec()),
                start,
                context(architecture),
                Limits::default(),
            )
            .map_err(|error| error.cause)
    }

    fn holds(result: Result<Value, EvaluationErrorCause<TestMemoryError>>) -> bool {
        match result {
            Ok(_) => true,
            Err(EvaluationErrorCause::AssertionFailed { .. } | EvaluationErrorCause::Memory(_)) => {
                false
            }
            Err(other) => panic!("assertion could not be evaluated: {other}"),
        }
    }

    #[test]
    fn value_assertions_need_no_backend_facts() {
        let memory = TrackingMemory {
            inner: TestMemory(vec![]),
            purposes: RefCell::new(Vec::new()),
        };
        let evaluate = |start, assertion| {
            Plan::new(ValueKind::Address, vec![Step::Assert(assertion)]).evaluate(
                &memory,
                start,
                context(TargetArchitecture::X86_64),
                Limits::default(),
            )
        };
        assert!(evaluate(0x1008, Assertion::Aligned(8)).is_ok());
        assert!(evaluate(0x1004, Assertion::Aligned(8)).is_err());
        assert!(evaluate(0x1004, Assertion::Aligned(3)).is_err());
        assert!(evaluate(5, Assertion::IntegerRange { min: 0, max: 5 }).is_ok());
        assert!(evaluate(6, Assertion::IntegerRange { min: 0, max: 5 }).is_err());

        let signed = run(
            &[0xf8],
            TargetArchitecture::X86_64,
            ValueKind::Signed,
            vec![
                Step::ReadSigned {
                    offset: 0,
                    width: SignedIntegerWidth::I8,
                },
                Step::Assert(Assertion::IntegerRange { min: -8, max: -8 }),
                Step::Assert(Assertion::Aligned(8)),
            ],
        );
        assert_eq!(signed.unwrap(), Value::Signed(-8));

        let unsupported = evaluate(BASE, Assertion::InCodeSection).unwrap_err();
        assert!(matches!(
            unsupported.cause,
            EvaluationErrorCause::UnsupportedAssertion
        ));
    }

    #[test]
    fn address_assertions_reject_scalar_values() {
        let error = run(
            &[1],
            TargetArchitecture::X86_64,
            ValueKind::Unsigned,
            vec![
                Step::ReadUnsigned {
                    offset: 0,
                    width: IntegerWidth::U8,
                },
                Step::Assert(Assertion::InCodeSection),
            ],
        )
        .unwrap_err();
        assert!(matches!(
            error.cause,
            EvaluationErrorCause::KindMismatch {
                expected: ValueKind::Address,
                actual: ValueKind::Unsigned
            }
        ));
    }

    #[test]
    fn module_and_section_assertions_use_backend_ranges() {
        let x86 = TargetArchitecture::X86_64;
        assert!(holds(assert_at(&[], x86, BASE, Assertion::InCodeSection)));
        assert!(!holds(assert_at(
            &[],
            x86,
            BASE + CODE_LEN,
            Assertion::InCodeSection
        )));
        assert!(holds(assert_at(
            &[],
            x86,
            BASE + CODE_LEN,
            Assertion::ModuleRange
        )));
        assert!(!holds(assert_at(
            &[],
            x86,
            MODULE_END,
            Assertion::ModuleRange
        )));
    }

    #[test]
    fn permission_assertions_cover_the_whole_range() {
        let x86 = TargetArchitecture::X86_64;
        assert!(holds(assert_at(&[0; 8], x86, BASE, Assertion::Readable(8))));
        assert!(!holds(assert_at(
            &[0; 8],
            x86,
            BASE,
            Assertion::Readable(9)
        )));
        assert!(!holds(assert_at(
            &[0; 8],
            x86,
            BASE,
            Assertion::Writable(1)
        )));
        assert!(holds(assert_at(&[], x86, BASE + 1, Assertion::Executable)));
        assert!(!holds(assert_at(
            &[],
            x86,
            BASE + CODE_LEN,
            Assertion::Executable
        )));

        let overflow = assert_at(&[], x86, u64::MAX, Assertion::Readable(2)).unwrap_err();
        assert!(matches!(overflow, EvaluationErrorCause::AddressOverflow));
    }

    #[test]
    fn instruction_assertions_follow_target_architecture() {
        let arm = TargetArchitecture::Aarch64;
        assert!(holds(assert_at(&[], arm, BASE + 4, Assertion::Executable)));
        assert!(!holds(assert_at(&[], arm, BASE + 2, Assertion::Executable)));
        assert!(holds(assert_at(
            &[],
            arm,
            BASE + 4,
            Assertion::InstructionBoundary
        )));
        assert!(!holds(assert_at(
            &[],
            arm,
            BASE + 2,
            Assertion::InstructionBoundary
        )));
        assert!(!holds(assert_at(
            &[],
            arm,
            BASE + CODE_LEN,
            Assertion::InstructionBoundary
        )));

        let x86 = assert_at(
            &[],
            TargetArchitecture::X86_64,
            BASE,
            Assertion::InstructionBoundary,
        );
        assert!(matches!(
            x86.unwrap_err(),
            EvaluationErrorCause::UnsupportedAssertion
        ));
    }

    #[test]
    fn string_assertions_compare_terminated_encodings() {
        let x86 = TargetArchitecture::X86_64;
        let utf8 = |value: &str| Assertion::StringValue {
            value: value.to_owned(),
            encoding: StringEncoding::Utf8,
        };
        assert!(holds(assert_at(b"Live\0", x86, BASE, utf8("Live"))));
        assert!(!holds(assert_at(b"Live 12\0", x86, BASE, utf8("Live"))));
        assert!(!holds(assert_at(b"Live", x86, BASE, utf8("Live"))));

        let utf16: Vec<u8> = "Live\0".encode_utf16().flat_map(u16::to_le_bytes).collect();
        let assertion = Assertion::StringValue {
            value: "Live".to_owned(),
            encoding: StringEncoding::Utf16Le,
        };
        assert!(holds(assert_at(&utf16, x86, BASE, assertion)));
    }

    fn run(
        bytes: &[u8],
        architecture: TargetArchitecture,
        result: ValueKind,
        steps: Vec<Step>,
    ) -> Result<Value, EvaluationError<TestMemoryError>> {
        Plan::new(result, steps).evaluate(
            &TestMemory(bytes.to_vec()),
            BASE,
            context(architecture),
            Limits::default(),
        )
    }

    #[test]
    fn empty_plan_returns_start_address() {
        assert_eq!(
            run(&[], TargetArchitecture::X86_64, ValueKind::Address, vec![]).unwrap(),
            Value::Address(BASE)
        );
    }

    #[test]
    fn signed_reads_preserve_width_endianness_and_offsets() {
        for (width, little) in [
            (SignedIntegerWidth::I8, vec![0x80]),
            (SignedIntegerWidth::I16, (-128_i16).to_le_bytes().to_vec()),
            (SignedIntegerWidth::I32, (-128_i32).to_le_bytes().to_vec()),
            (SignedIntegerWidth::I64, (-128_i64).to_le_bytes().to_vec()),
        ] {
            for byte_order in [ByteOrder::Little, ByteOrder::Big] {
                let mut bytes = little.clone();
                if byte_order == ByteOrder::Big {
                    bytes.reverse();
                }
                bytes.insert(0, 0x90);
                let memory = TrackingMemory {
                    inner: TestMemory(bytes),
                    purposes: RefCell::new(Vec::new()),
                };
                let plan = Plan::new(
                    ValueKind::Signed,
                    vec![Step::ReadSigned { offset: -1, width }],
                );
                assert_eq!(
                    plan.evaluate(
                        &memory,
                        BASE + 2,
                        TargetContext {
                            byte_order,
                            ..context(TargetArchitecture::Aarch64)
                        },
                        Limits::default()
                    )
                    .unwrap(),
                    Value::Signed(-128)
                );
                assert_eq!(*memory.purposes.borrow(), [ReadPurpose::Signed]);
            }
        }
        for value in [i64::MIN, i64::MAX, 0, 1] {
            assert_eq!(
                run(
                    &value.to_le_bytes(),
                    TargetArchitecture::X86_64,
                    ValueKind::Signed,
                    vec![Step::ReadSigned {
                        offset: 0,
                        width: SignedIntegerWidth::I64
                    }]
                )
                .unwrap(),
                Value::Signed(value)
            );
        }
    }

    #[test]
    fn pc_relative_origin_includes_trailing_immediate() {
        // cmp dword ptr [rip-16], 1: displacement ends at byte 6, instruction at 7.
        let bytes = [0x83, 0x3d, 0xf0, 0xff, 0xff, 0xff, 0x01];
        assert_eq!(
            run(
                &bytes,
                TargetArchitecture::X86_64,
                ValueKind::Address,
                vec![Step::X86ResolvePcRelative {
                    displacement_offset: 2,
                    instruction_length: 7
                }]
            )
            .unwrap(),
            Value::Address(BASE - 9)
        );
    }

    #[test]
    fn rejects_invalid_pc_relative_fields_before_reading() {
        for (displacement_offset, instruction_length) in [(0, 0), (0, 16), (3, 6), (u64::MAX, 7)] {
            let error = run(
                &[],
                TargetArchitecture::X86_64,
                ValueKind::Address,
                vec![Step::X86ResolvePcRelative {
                    displacement_offset,
                    instruction_length,
                }],
            )
            .unwrap_err();
            assert_eq!(error.step, Some((0, "x86_resolve_pc_relative")));
            assert!(matches!(
                error.cause,
                EvaluationErrorCause::InvalidPcRelativeField { .. }
            ));
        }
        let error = run(
            &[],
            TargetArchitecture::Aarch64,
            ValueKind::Address,
            vec![Step::X86ResolvePcRelative {
                displacement_offset: 2,
                instruction_length: 7,
            }],
        )
        .unwrap_err();
        assert!(matches!(
            error.cause,
            EvaluationErrorCause::UnsupportedArchitecture { .. }
        ));
        let error = run(
            &[0; 5],
            TargetArchitecture::X86_64,
            ValueKind::Address,
            vec![Step::X86ResolvePcRelative {
                displacement_offset: 2,
                instruction_length: 7,
            }],
        )
        .unwrap_err();
        assert!(matches!(error.cause, EvaluationErrorCause::Memory(_)));
    }

    #[test]
    fn new_steps_check_address_arithmetic_and_value_kinds() {
        for (start, step) in [
            (
                0,
                Step::ReadSigned {
                    offset: -1,
                    width: SignedIntegerWidth::I8,
                },
            ),
            (
                u64::MAX,
                Step::ReadSigned {
                    offset: 0,
                    width: SignedIntegerWidth::I32,
                },
            ),
            (
                u64::MAX - 3,
                Step::X86ResolvePcRelative {
                    displacement_offset: 0,
                    instruction_length: 4,
                },
            ),
        ] {
            let error = Plan::new(ValueKind::Address, vec![step])
                .evaluate(
                    &TestMemory(vec![]),
                    start,
                    context(TargetArchitecture::X86_64),
                    Limits::default(),
                )
                .unwrap_err();
            assert!(matches!(error.cause, EvaluationErrorCause::AddressOverflow));
        }
        let error = run(
            &i32::MIN.to_le_bytes(),
            TargetArchitecture::X86_64,
            ValueKind::Address,
            vec![Step::X86ResolvePcRelative {
                displacement_offset: 0,
                instruction_length: 4,
            }],
        )
        .unwrap_err();
        assert!(matches!(error.cause, EvaluationErrorCause::AddressOverflow));
        let read = Step::ReadSigned {
            offset: 0,
            width: SignedIntegerWidth::I8,
        };
        let error = run(
            &[0xff],
            TargetArchitecture::X86_64,
            ValueKind::Signed,
            vec![read.clone(), Step::Add { offset: 1 }],
        )
        .unwrap_err();
        assert!(matches!(
            error.cause,
            EvaluationErrorCause::KindMismatch {
                expected: ValueKind::Address,
                actual: ValueKind::Signed
            }
        ));
        let error = run(
            &[0xff],
            TargetArchitecture::X86_64,
            ValueKind::Unsigned,
            vec![read],
        )
        .unwrap_err();
        assert!(matches!(
            error.cause,
            EvaluationErrorCause::KindMismatch {
                actual: ValueKind::Signed,
                ..
            }
        ));
    }

    #[test]
    fn new_steps_obey_read_budgets() {
        for step in [
            Step::ReadSigned {
                offset: 0,
                width: SignedIntegerWidth::I32,
            },
            Step::X86ResolvePcRelative {
                displacement_offset: 0,
                instruction_length: 4,
            },
        ] {
            for limits in [
                Limits {
                    max_reads: 0,
                    ..Limits::default()
                },
                Limits {
                    max_read_bytes: 3,
                    ..Limits::default()
                },
            ] {
                let error = run_with_limits(&[0; 4], vec![step.clone()], limits).unwrap_err();
                assert!(matches!(
                    error.cause,
                    EvaluationErrorCause::ReadLimitExceeded { .. }
                        | EvaluationErrorCause::ReadByteLimitExceeded { .. }
                ));
            }
        }
        let error = run_with_limits(
            &[0; 4],
            vec![Step::X86ResolvePcRelative {
                displacement_offset: 0,
                instruction_length: 4,
            }],
            Limits {
                max_instruction_bytes: 3,
                ..Limits::default()
            },
        )
        .unwrap_err();
        assert!(matches!(
            error.cause,
            EvaluationErrorCause::InstructionByteLimitExceeded { .. }
        ));
    }

    #[cfg(feature = "serde")]
    #[test]
    fn one_key_toml_steps_round_trip_and_evaluate() {
        let source = r#"schema_version = 2
result = "address"
steps = [
    { x86_resolve_pc_relative = { displacement_offset = 2, instruction_length = 7 } },
    { add = { offset = 0 } },
]
"#;
        let plan: Plan = toml::from_str(source).unwrap();
        assert_eq!(
            plan.evaluate(
                &TestMemory(vec![0x83, 0x3d, 0xf0, 0xff, 0xff, 0xff, 1]),
                BASE,
                context(TargetArchitecture::X86_64),
                Limits::default()
            )
            .unwrap(),
            Value::Address(BASE - 9)
        );
        for plan in [
            Plan::new(
                ValueKind::Signed,
                vec![Step::ReadSigned {
                    offset: -1,
                    width: SignedIntegerWidth::I8,
                }],
            ),
            Plan::new(
                ValueKind::Address,
                vec![Step::X86ResolvePcRelative {
                    displacement_offset: 2,
                    instruction_length: 7,
                }],
            ),
        ] {
            let encoded = toml::to_string(&plan).unwrap();
            assert_eq!(toml::from_str::<Plan>(&encoded).unwrap(), plan);
            let encoded = serde_json::to_string(&plan).unwrap();
            assert_eq!(serde_json::from_str::<Plan>(&encoded).unwrap(), plan);
        }
    }

    #[test]
    fn applies_signed_match_offsets_with_checked_target_arithmetic() {
        assert_eq!(apply_match_offset(BASE, 7).unwrap(), BASE + 7);
        assert_eq!(apply_match_offset(BASE, -7).unwrap(), BASE - 7);

        let underflow = apply_match_offset(0, -1).unwrap_err();
        assert_eq!(underflow.raw_match, 0);
        assert_eq!(underflow.match_offset, -1);

        let overflow = apply_match_offset(u64::MAX, 1).unwrap_err();
        assert_eq!(overflow.raw_match, u64::MAX);
        assert_eq!(overflow.match_offset, 1);
        assert!(apply_match_offset(0, i64::MIN).is_err());
    }

    #[test]
    fn evaluates_typed_reads_and_explicit_conversion() {
        let pointer = 0x1234_u64.to_le_bytes();
        assert_eq!(
            run(
                &pointer,
                TargetArchitecture::X86_64,
                ValueKind::Address,
                vec![Step::ReadPointer {
                    offset: 0,
                    width: PointerWidth::U64,
                }],
            )
            .unwrap(),
            Value::Address(0x1234)
        );
        assert_eq!(
            run(
                &[0x34, 0x12],
                TargetArchitecture::X86_64,
                ValueKind::Address,
                vec![
                    Step::ReadUnsigned {
                        offset: 0,
                        width: IntegerWidth::U16,
                    },
                    Step::UnsignedToAddress {},
                ],
            )
            .unwrap(),
            Value::Address(0x1234)
        );
    }

    #[test]
    fn identifies_each_memory_read_purpose() {
        let mut bytes = vec![0; 13];
        bytes[4..12].copy_from_slice(&(BASE + 12).to_le_bytes());
        bytes[12] = 7;
        let memory = TrackingMemory {
            inner: TestMemory(bytes),
            purposes: RefCell::new(Vec::new()),
        };
        let value = Plan::new(
            ValueKind::Unsigned,
            vec![
                Step::X86ResolvePcRelative {
                    displacement_offset: 0,
                    instruction_length: 4,
                },
                Step::ReadPointer {
                    offset: 0,
                    width: PointerWidth::U64,
                },
                Step::ReadUnsigned {
                    offset: 0,
                    width: IntegerWidth::U8,
                },
            ],
        )
        .evaluate(
            &memory,
            BASE,
            context(TargetArchitecture::X86_64),
            Limits::default(),
        )
        .unwrap();

        assert_eq!(value, Value::Unsigned(7));
        assert_eq!(
            *memory.purposes.borrow(),
            [
                ReadPurpose::Instruction,
                ReadPurpose::Pointer,
                ReadPurpose::Unsigned,
            ]
        );
    }

    #[test]
    fn resolves_cross_architecture_instructions() {
        assert_eq!(
            run(
                &(-8_i32).to_le_bytes(),
                TargetArchitecture::X86_64,
                ValueKind::Address,
                vec![Step::X86ResolvePcRelative {
                    displacement_offset: 0,
                    instruction_length: 4,
                }],
            )
            .unwrap(),
            Value::Address(0x0ffc)
        );
        assert_eq!(
            run(
                &0x97ff_ffff_u32.to_le_bytes(),
                TargetArchitecture::Aarch64,
                ValueKind::Address,
                vec![Step::Arm64FollowDirectBranch {}],
            )
            .unwrap(),
            Value::Address(0x0ffc)
        );
    }

    #[test]
    fn reports_architecture_kind_pointer_and_null_errors() {
        let architecture = run(
            &[0; 4],
            TargetArchitecture::X86_64,
            ValueKind::Signed,
            vec![Step::Arm64ReadImmediate {}],
        )
        .unwrap_err();
        assert!(matches!(
            architecture.cause,
            EvaluationErrorCause::UnsupportedArchitecture { .. }
        ));

        let kind = run(
            &[1],
            TargetArchitecture::X86_64,
            ValueKind::Address,
            vec![Step::ReadUnsigned {
                offset: 0,
                width: IntegerWidth::U8,
            }],
        )
        .unwrap_err();
        assert!(matches!(
            kind.cause,
            EvaluationErrorCause::KindMismatch { .. }
        ));

        let null = run(
            &[0; 8],
            TargetArchitecture::X86_64,
            ValueKind::Address,
            vec![Step::ReadPointer {
                offset: 0,
                width: PointerWidth::U64,
            }],
        )
        .unwrap_err();
        assert!(matches!(null.cause, EvaluationErrorCause::NullPointer));

        let width = Plan::new(
            ValueKind::Address,
            vec![Step::ReadPointer {
                offset: 0,
                width: PointerWidth::U32,
            }],
        )
        .evaluate(
            &TestMemory(vec![1; 8]),
            BASE,
            context(TargetArchitecture::X86_64),
            Limits::default(),
        )
        .unwrap_err();
        assert!(matches!(
            width.cause,
            EvaluationErrorCause::PointerWidthMismatch { .. }
        ));

        let range = Plan::new(
            ValueKind::Unsigned,
            vec![Step::ReadUnsigned {
                offset: 0,
                width: IntegerWidth::U16,
            }],
        )
        .evaluate(
            &TestMemory(vec![]),
            u64::MAX,
            context(TargetArchitecture::X86_64),
            Limits::default(),
        )
        .unwrap_err();
        assert!(matches!(range.cause, EvaluationErrorCause::AddressOverflow));
    }

    #[test]
    fn enforces_whole_plan_limits() {
        let plan = Plan::new(
            ValueKind::Address,
            vec![Step::Add { offset: 1 }, Step::Add { offset: 1 }],
        );
        let error = plan
            .evaluate(
                &TestMemory(vec![]),
                BASE,
                context(TargetArchitecture::X86_64),
                Limits {
                    max_steps: 1,
                    ..Limits::default()
                },
            )
            .unwrap_err();
        assert!(matches!(
            error.cause,
            EvaluationErrorCause::StepLimitExceeded { .. }
        ));

        let instruction = run_with_limits(
            &[0; 4],
            vec![Step::X86ResolvePcRelative {
                displacement_offset: 0,
                instruction_length: 4,
            }],
            Limits {
                max_instruction_bytes: 3,
                ..Limits::default()
            },
        );
        assert!(matches!(
            instruction.unwrap_err().cause,
            EvaluationErrorCause::InstructionByteLimitExceeded { .. }
        ));

        let reads = run_with_limits(
            &[1],
            vec![Step::ReadUnsigned {
                offset: 0,
                width: IntegerWidth::U8,
            }],
            Limits {
                max_reads: 0,
                ..Limits::default()
            },
        );
        assert!(matches!(
            reads.unwrap_err().cause,
            EvaluationErrorCause::ReadLimitExceeded { .. }
        ));
    }

    fn run_with_limits(
        bytes: &[u8],
        steps: Vec<Step>,
        limits: Limits,
    ) -> Result<Value, EvaluationError<TestMemoryError>> {
        Plan::new(ValueKind::Unsigned, steps).evaluate(
            &TestMemory(bytes.to_vec()),
            BASE,
            context(TargetArchitecture::X86_64),
            limits,
        )
    }

    #[cfg(feature = "serde")]
    #[test]
    fn step_names_match_their_wire_keys() {
        let steps = [
            Step::Assert(Assertion::Executable),
            Step::Add { offset: 0 },
            Step::ReadPointer {
                offset: 0,
                width: PointerWidth::U64,
            },
            Step::ReadUnsigned {
                offset: 0,
                width: IntegerWidth::U8,
            },
            Step::ReadSigned {
                offset: 0,
                width: SignedIntegerWidth::I8,
            },
            Step::UnsignedToAddress {},
            Step::X86ResolvePcRelative {
                displacement_offset: 0,
                instruction_length: 4,
            },
            Step::X86FollowDirectBranch {},
            Step::Arm64ReadImmediate {},
            Step::Arm64ResolveImmediateRelative {},
            Step::Arm64ResolvePageOffset {
                instruction_offset: 0,
            },
            Step::Arm64FollowDirectBranch {},
        ];
        for step in steps {
            let encoded = serde_json::to_value(&step).unwrap();
            let keys: Vec<_> = encoded.as_object().unwrap().keys().collect();
            assert_eq!(keys, [step.name()]);
        }
    }

    #[cfg(feature = "serde")]
    #[test]
    fn serialized_plans_lead_with_the_schema_version() {
        let plan = Plan::new(ValueKind::Address, vec![Step::Add { offset: 1 }]);
        assert_eq!(
            serde_json::to_string(&plan).unwrap(),
            r#"{"schema_version":2,"result":"address","steps":[{"add":{"offset":1}}]}"#
        );
        assert_eq!(
            toml::to_string(&plan).unwrap(),
            "schema_version = 2\nresult = \"address\"\n\n[[steps]]\n\n[steps.add]\noffset = 1\n"
        );
    }

    #[cfg(feature = "serde")]
    #[test]
    fn serde_is_versioned_snake_case_and_strict() {
        let json = r#"{
            "schema_version": 2,
            "result": "address",
            "steps": [{"x86_resolve_pc_relative":{"displacement_offset":1,"instruction_length":5}}]
        }"#;
        let plan: Plan = serde_json::from_str(json).unwrap();
        assert_eq!(plan.schema_version(), SCHEMA_VERSION);
        assert_eq!(
            serde_json::to_value(&plan).unwrap()["steps"][0]["x86_resolve_pc_relative"]
                ["instruction_length"],
            5
        );

        for invalid in [
            json.replace("\"schema_version\": 2", "\"schema_version\": 1"),
            json.replace("\"schema_version\": 2,", ""),
            json.replace(
                "\"result\": \"address\"",
                "\"result\": \"address\", \"extra\": true",
            ),
            json.replace(
                "\"instruction_length\":5",
                "\"instruction_length\":5, \"extra\": true",
            ),
            json.replace("x86_resolve_pc_relative", "unknown_action"),
        ] {
            assert!(serde_json::from_str::<Plan>(&invalid).is_err(), "{invalid}");
        }
    }
}

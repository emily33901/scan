#![cfg(feature = "serde")]

use scan_plan::{
    apply_match_offset, Limits, Plan, PlanMemory, ReadPurpose, TargetContext, Value, ValueKind,
};
use serde::Deserialize;
use thiserror::Error;

#[derive(Debug, Deserialize)]
struct Corpus {
    cases: Vec<Case>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Case {
    name: String,
    context: TargetContext,
    raw_match: u64,
    #[serde(default)]
    match_offset: i64,
    #[serde(default)]
    memory: FixtureMemory,
    plan: Plan,
    #[serde(default)]
    limits: Limits,
    expected: Expected,
}

#[derive(Debug, Deserialize)]
#[serde(tag = "outcome", rename_all = "snake_case", deny_unknown_fields)]
enum Expected {
    Value {
        kind: ValueKind,
        value: serde_json::Value,
    },
    /// `cause` is the [`scan_plan::EvaluationErrorCause`] variant name, and
    /// `step` is `null` when the plan as a whole is rejected.
    Error {
        step: Option<usize>,
        cause: String,
    },
    MatchOffsetError,
}

/// Byte ranges mapped at fixed addresses.
#[derive(Debug, Default, Deserialize)]
#[serde(transparent)]
struct FixtureMemory(Vec<MemoryRange>);

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct MemoryRange {
    address: u64,
    bytes: Vec<u8>,
}

#[derive(Clone, Copy, Debug, Error)]
#[error("address is outside fixture memory")]
struct FixtureMemoryError;

impl PlanMemory for FixtureMemory {
    type Error = FixtureMemoryError;

    fn read_exact(
        &self,
        address: u64,
        _purpose: ReadPurpose,
        destination: &mut [u8],
    ) -> Result<(), Self::Error> {
        let source = self
            .0
            .iter()
            .find_map(|range| {
                let start = usize::try_from(address.checked_sub(range.address)?).ok()?;
                range
                    .bytes
                    .get(start..start.checked_add(destination.len())?)
            })
            .ok_or(FixtureMemoryError)?;
        destination.copy_from_slice(source);
        Ok(())
    }
}

fn expected_value(kind: ValueKind, value: &serde_json::Value) -> Value {
    match kind {
        ValueKind::Address => Value::Address(value.as_u64().expect("address fixture value")),
        ValueKind::Signed => Value::Signed(value.as_i64().expect("signed fixture value")),
        ValueKind::Unsigned => Value::Unsigned(value.as_u64().expect("unsigned fixture value")),
    }
}

/// The variant name of an enum value, from its derived `Debug` output.
fn variant_name(value: &impl std::fmt::Debug) -> String {
    let debug = format!("{value:?}");
    debug
        .split(['(', ' '])
        .next()
        .unwrap_or_default()
        .to_owned()
}

#[test]
fn canonical_golden_cases() {
    let corpus: Corpus = serde_json::from_str(include_str!("fixtures/canonical.json"))
        .expect("canonical fixture corpus must deserialize");

    for case in corpus.cases {
        let name = &case.name;
        let start = apply_match_offset(case.raw_match, case.match_offset);
        let (start, expected) = match (start, case.expected) {
            (Err(_), Expected::MatchOffsetError) => continue,
            (Ok(start), expected) => (start, expected),
            (Err(error), _) => panic!("{name}: unexpected match offset error: {error}"),
        };

        let actual = case
            .plan
            .evaluate(&case.memory, start, case.context, case.limits);
        match expected {
            Expected::Value { kind, value } => assert_eq!(
                actual.unwrap_or_else(|error| panic!("{name}: {error}")),
                expected_value(kind, &value),
                "{name}"
            ),
            Expected::Error { step, cause } => {
                let error = actual.expect_err(name);
                assert_eq!(error.step.map(|(index, _)| index), step, "{name}");
                assert_eq!(variant_name(&error.cause), cause, "{name}");
            }
            Expected::MatchOffsetError => panic!("{name}: match offset should overflow"),
        }
    }
}

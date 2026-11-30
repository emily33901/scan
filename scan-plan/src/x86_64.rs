//! Pure x86-64 relative-control-flow decoding.

use crate::InstructionError;

/// The architectural maximum length of one x86-64 instruction.
pub(crate) const MAX_INSTRUCTION_LENGTH: u64 = 15;

/// Width of a RIP-relative displacement field.
const DISP32_WIDTH: usize = 4;

/// Introduces a two-byte opcode.
const TWO_BYTE_ESCAPE: u8 = 0x0f;

/// A signed displacement inside an instruction, relative to the instruction's end.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct RelativeField {
    pub(crate) offset: u64,
    pub(crate) width: usize,
    pub(crate) instruction_length: u64,
}

/// Validates caller-supplied disp32 metadata: the field must lie wholly within
/// an instruction of architecturally possible length.
pub(crate) fn pc_relative_field(
    displacement_offset: u64,
    instruction_length: u64,
) -> Option<RelativeField> {
    let fits = (1..=MAX_INSTRUCTION_LENGTH).contains(&instruction_length)
        && displacement_offset
            .checked_add(DISP32_WIDTH as u64)
            .is_some_and(|end| end <= instruction_length);
    fits.then_some(RelativeField {
        offset: displacement_offset,
        width: DISP32_WIDTH,
        instruction_length,
    })
}

/// Decodes a supported direct branch, pulling opcode bytes from `next_byte` as
/// needed. Returns where its displacement lies; the displacement itself is not read.
pub(crate) fn decode_direct_branch<E: From<InstructionError>>(
    mut next_byte: impl FnMut() -> Result<u8, E>,
) -> Result<RelativeField, E> {
    let (opcode, opcode_len) = match next_byte()? {
        TWO_BYTE_ESCAPE => (u16::from_be_bytes([TWO_BYTE_ESCAPE, next_byte()?]), 2),
        first => (u16::from(first), 1),
    };
    let width = match opcode {
        // call, jmp, and jcc with rel32
        0xe8 | 0xe9 | 0x0f80..=0x0f8f => 4,
        // jmp, jcc, loop*, and jrcxz with rel8
        0xeb | 0x70..=0x7f | 0xe0..=0xe3 => 1,
        _ => {
            return Err(InstructionError::UnsupportedOpcode {
                opcode: u32::from(opcode),
            }
            .into())
        }
    };
    Ok(RelativeField {
        offset: opcode_len,
        width,
        instruction_length: opcode_len + width as u64,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn decode(bytes: &[u8]) -> Result<RelativeField, InstructionError> {
        let mut bytes = bytes.iter().copied();
        decode_direct_branch(|| Ok(bytes.next().expect("decoder reads only opcode bytes")))
    }

    fn field(offset: u64, width: usize) -> RelativeField {
        RelativeField {
            offset,
            width,
            instruction_length: offset + width as u64,
        }
    }

    #[test]
    fn locates_direct_branch_displacements() {
        assert_eq!(decode(&[0xe8]), Ok(field(1, 4)));
        assert_eq!(decode(&[0xe9]), Ok(field(1, 4)));
        assert_eq!(decode(&[0xeb]), Ok(field(1, 1)));
        assert_eq!(decode(&[0x74]), Ok(field(1, 1)));
        assert_eq!(decode(&[0xe3]), Ok(field(1, 1)));
        assert_eq!(decode(&[0x0f, 0x85]), Ok(field(2, 4)));
    }

    #[test]
    fn reports_the_whole_unsupported_opcode() {
        assert_eq!(
            decode(&[0x90]),
            Err(InstructionError::UnsupportedOpcode { opcode: 0x90 })
        );
        assert_eq!(
            decode(&[0x0f, 0x05]),
            Err(InstructionError::UnsupportedOpcode { opcode: 0x0f05 })
        );
    }

    #[test]
    fn pc_relative_field_must_fit_an_instruction() {
        assert_eq!(
            pc_relative_field(2, 7),
            Some(RelativeField {
                offset: 2,
                width: 4,
                instruction_length: 7,
            })
        );
        assert_eq!(pc_relative_field(0, 4), Some(field(0, 4)));
        for (offset, length) in [(0, 0), (0, 16), (3, 6), (u64::MAX, 7)] {
            assert_eq!(pc_relative_field(offset, length), None);
        }
    }
}

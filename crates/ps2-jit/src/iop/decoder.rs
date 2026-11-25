//! R3000A (MIPS I) Basic-Block Decoder and Load-Delay / HLE Stub Classifier (`IopJit`).
//!
//! Primary source references (`FETCHED`, clean-room):
//! - `ps2tek` (`local/ps2tek/index.html` `#iophardware` L3129): 32-bit MIPS I ISA.
//! - `ps2autotests` (`tests/cpu/iop/{alu,branch,branchdelay,hilodelay,lsu,lsudelay,muldiv}.c`):
//!   * 1-instruction load delay slot (`LB`/`LBU`/`LH`/`LHU`/`LW`/`LWL`/`LWR`/`MFC0`).
//!   * Branch-in-delay-slot sequences (`branchdelay.irx`) fall back cleanly to exact single-step.
//!   * HLE `.iop.import` stubs (`jr $ra; addiu $zero, $zero, idx`) terminate blocks before `jr $ra`.

use ps2_core::bus::{Bus, BIOS_SIZE, IOP_RAM_SIZE};
use ps2_core::iop::hle::{IOP_HLE_IRQ_RETURN_RA, IOP_HLE_THREAD_EXIT_RA, MIPS_JR_RA};
use ps2_core::iop::IOP_HLE_EXIT_RA;

/// Maximum instructions fused into a single compiled R3000A basic block (TigerStyle cap; sized
/// to fit comfortably inside a `32`-cycle `IopTimeslice` without tail-fragmenting recompiles).
pub const MAX_IOP_BLOCK_INSNS: usize = 24;

/// Decoded 32-bit MIPS I instruction inside an IOP basic block.
#[derive(Copy, Clone, Debug)]
pub struct DecodedIopInsn {
    pub pc: u32,
    pub word: u32,
}

impl DecodedIopInsn {
    #[inline(always)]
    pub const fn op(self) -> u8 {
        (self.word >> 26) as u8
    }
    #[inline(always)]
    pub const fn rs(self) -> u8 {
        ((self.word >> 21) & 0x1F) as u8
    }
    #[inline(always)]
    pub const fn rt(self) -> u8 {
        ((self.word >> 16) & 0x1F) as u8
    }
    #[inline(always)]
    pub const fn rd(self) -> u8 {
        ((self.word >> 11) & 0x1F) as u8
    }
    #[inline(always)]
    pub const fn sa(self) -> u8 {
        ((self.word >> 6) & 0x1F) as u8
    }
    #[inline(always)]
    pub const fn funct(self) -> u8 {
        (self.word & 0x3F) as u8
    }
    #[inline(always)]
    pub const fn imm16(self) -> u16 {
        (self.word & 0xFFFF) as u16
    }
    #[inline(always)]
    pub const fn simm16(self) -> i32 {
        (self.imm16() as i16) as i32
    }
    #[inline(always)]
    pub const fn target26(self) -> u32 {
        self.word & 0x03FF_FFFF
    }
}

/// Control-flow terminator of a decoded R3000A basic block.
#[derive(Copy, Clone, Debug)]
pub enum IopBlockTail {
    /// Block hit `MAX_IOP_BLOCK_INSNS`, page/region boundary, HLE stub, or non-compilable opcode.
    Fallthrough(u32),
    /// Static unconditional jump (`J`, `JAL`) with fused delay-slot instruction.
    StaticJump {
        jump: DecodedIopInsn,
        delay: DecodedIopInsn,
        target: u32,
    },
    /// Indirect jump (`JR`, `JALR`) with fused delay-slot instruction.
    IndirectJump {
        jump: DecodedIopInsn,
        delay: DecodedIopInsn,
    },
    /// Conditional branch (`BEQ`, `BNE`, `BLEZ`, `BGTZ`, `BLTZ`, `BGEZ`, `BLTZAL`, `BGEZAL`)
    /// with fused delay-slot instruction.
    CondBranch {
        branch: DecodedIopInsn,
        delay: DecodedIopInsn,
        taken_target: u32,
        not_taken_target: u32,
    },
}

/// Fully decoded R3000A basic block ready for x86-64 lowering.
#[derive(Clone, Debug)]
pub struct DecodedIopBlock {
    pub entry_pc: u32,
    /// Physical offset in 2 MiB IOP RAM if compiled from RAM (`None` for BIOS ROM).
    pub ram_phys_addr: Option<u32>,
    /// Straight-line instructions prior to the terminating branch/jump (if any).
    pub insns: Vec<DecodedIopInsn>,
    pub tail: IopBlockTail,
    /// Exact worst-case IOP cycle count executed by this block (1 per instruction).
    pub max_insns: u16,
    /// Total guest byte length (`max_insns * 4`) for 256-byte SMC granule registration.
    pub guest_byte_len: u16,
}

#[inline(always)]
const fn iop_paddr(vaddr: u32) -> u32 {
    if vaddr >= 0xC000_0000 {
        vaddr
    } else {
        vaddr & 0x1FFF_FFFF
    }
}

/// Pure, side-effect-free peek of an executable IOP instruction word (2 MiB IOP RAM or 4 MiB BIOS ROM).
#[inline]
pub fn peek_executable_iop_word(bus: &Bus, vaddr: u32) -> Option<(u32, Option<u32>)> {
    if (vaddr & 3) != 0 {
        return None;
    }
    let paddr = iop_paddr(vaddr);
    if paddr < 0x0080_0000 {
        let off = (paddr as usize) & (IOP_RAM_SIZE - 4);
        let word = u32::from_le_bytes([
            bus.iop_ram[off],
            bus.iop_ram[off + 1],
            bus.iop_ram[off + 2],
            bus.iop_ram[off + 3],
        ]);
        Some((word, Some(off as u32)))
    } else if (0x1FC0_0000..=0x1FFF_FFFC).contains(&paddr) {
        let off = (paddr as usize) & (BIOS_SIZE - 4);
        let word = u32::from_le_bytes([
            bus.bios[off],
            bus.bios[off + 1],
            bus.bios[off + 2],
            bus.bios[off + 3],
        ]);
        Some((word, None))
    } else {
        None
    }
}

/// Return `true` if `word` is an R3000A branch or jump instruction.
#[inline(always)]
pub const fn is_branch_or_jump(word: u32) -> bool {
    let op = (word >> 26) as u8;
    let funct = (word & 0x3F) as u8;
    matches!(op, 0x01..=0x07) || (op == 0x00 && matches!(funct, 0x08 | 0x09))
}

/// Return `true` if `word` must run via single-step interpreter (`SYSCALL`, `BREAK`, `MTC0`, `RFE`,
/// or unimplemented opcode).
#[inline(always)]
pub const fn must_interp_single_step(word: u32) -> bool {
    let op = (word >> 26) as u8;
    let rs = ((word >> 21) & 0x1F) as u8;
    let funct = (word & 0x3F) as u8;
    match op {
        0x00 => {
            matches!(funct, 0x0C | 0x0D)
                || !matches!(
                    funct,
                    0x00 | 0x02
                        | 0x03
                        | 0x04
                        | 0x06
                        | 0x07
                        | 0x08
                        | 0x09
                        | 0x10
                        | 0x11
                        | 0x12
                        | 0x13
                        | 0x18
                        | 0x19
                        | 0x1A
                        | 0x1B
                        | 0x20
                        | 0x21
                        | 0x22
                        | 0x23
                        | 0x24
                        | 0x25
                        | 0x26
                        | 0x27
                        | 0x2A
                        | 0x2B
                )
        }
        0x01..=0x0F => false,
        0x10 => rs != 0x00, // `MFC0` is JIT-compiled; `MTC0`/`RFE`/unknown exit to interpreter
        0x20..=0x26 | 0x28..=0x2B | 0x2E => false,
        _ => true,
    }
}

/// Return `Some(rt)` if `word` is an R3000A delayed load targeting non-zero GPR `rt`
/// (`LB`/`LBU`/`LH`/`LHU`/`LW`/`LWL`/`LWR`/`MFC0`).
#[inline(always)]
pub const fn delayed_load_dest(word: u32) -> Option<u8> {
    let op = (word >> 26) as u8;
    let rs = ((word >> 21) & 0x1F) as u8;
    let rt = ((word >> 16) & 0x1F) as u8;
    if rt == 0 {
        return None;
    }
    match op {
        0x20..=0x26 => Some(rt),
        0x10 if rs == 0x00 => Some(rt),
        _ => None,
    }
}

/// Return `Some(reg)` if `word` unconditionally writes GPR `reg` (`1..=31`) when it executes
/// without trapping — used by the static R3000A load-delay overwrite cancellation tracker.
#[inline(always)]
pub const fn written_gpr_dest(word: u32) -> Option<u8> {
    let op = (word >> 26) as u8;
    let rs = ((word >> 21) & 0x1F) as u8;
    let rt = ((word >> 16) & 0x1F) as u8;
    let rd = ((word >> 11) & 0x1F) as u8;
    let funct = (word & 0x3F) as u8;
    let reg = match op {
        0x00 => match funct {
            0x00 | 0x02 | 0x03 | 0x04 | 0x06 | 0x07 | 0x09 | 0x10 | 0x12 | 0x20 | 0x21 | 0x22
            | 0x23 | 0x24 | 0x25 | 0x26 | 0x27 | 0x2A | 0x2B => rd,
            _ => 0,
        },
        0x01 => {
            if (rt & 0x1E) == 0x10 {
                31 // `BLTZAL` / `BGEZAL` unconditionally write `$ra`
            } else {
                0
            }
        }
        0x03 => 31, // `JAL`
        0x08..=0x0F | 0x20..=0x26 => rt,
        0x10 if rs == 0x00 => rt, // `MFC0`
        _ => 0,
    };
    if reg == 0 {
        None
    } else {
        Some(reg)
    }
}

#[inline]
fn is_hle_stop_pc(bus: &Bus, pc: u32, word: u32) -> bool {
    if matches!(
        pc,
        IOP_HLE_EXIT_RA | IOP_HLE_THREAD_EXIT_RA | IOP_HLE_IRQ_RETURN_RA
    ) {
        return true;
    }
    if word == MIPS_JR_RA {
        if let Some((next_word, _)) = peek_executable_iop_word(bus, pc.wrapping_add(4)) {
            if (next_word & 0xFFFF_0000) == 0x2400_0000 {
                return true;
            }
        }
    }
    false
}

/// Decode a single R3000A basic block starting at `entry_pc`.
///
/// Returns `None` if `entry_pc` cannot be compiled (misaligned, non-executable, HLE sentinel/import
/// stub, `SYSCALL`/`BREAK`/`MTC0`/`RFE`, or branch-in-delay-slot sequence).
pub fn decode_iop_block(bus: &Bus, entry_pc: u32, hle_mode: bool) -> Option<DecodedIopBlock> {
    let (_, entry_ram_phys) = peek_executable_iop_word(bus, entry_pc)?;
    let mut insns = Vec::with_capacity(16);
    let mut cur_pc = entry_pc;

    while insns.len() < MAX_IOP_BLOCK_INSNS {
        let Some((word, cur_ram_phys)) = peek_executable_iop_word(bus, cur_pc) else {
            break;
        };
        if cur_ram_phys.is_some() != entry_ram_phys.is_some() {
            break;
        }
        if hle_mode && is_hle_stop_pc(bus, cur_pc, word) {
            break;
        }
        if must_interp_single_step(word) {
            break;
        }

        let decoded = DecodedIopInsn { pc: cur_pc, word };

        if is_branch_or_jump(word) {
            let delay_pc = cur_pc.wrapping_add(4);
            let Some((delay_word, delay_ram_phys)) = peek_executable_iop_word(bus, delay_pc) else {
                break;
            };
            if delay_ram_phys.is_some() != entry_ram_phys.is_some() {
                break;
            }
            // Guardrail #3: fall back cleanly on branch-in-delay-slot (`branchdelay.irx`),
            // HLE import/sentinel in delay slot, or `SYSCALL`/`BREAK`/`MTC0`/`RFE` in delay slot.
            if is_branch_or_jump(delay_word)
                || must_interp_single_step(delay_word)
                || (hle_mode && is_hle_stop_pc(bus, delay_pc, delay_word))
            {
                break;
            }

            let delay = DecodedIopInsn {
                pc: delay_pc,
                word: delay_word,
            };
            let op = decoded.op();
            let funct = decoded.funct();
            let tail = if op == 0x00 && matches!(funct, 0x08 | 0x09) {
                IopBlockTail::IndirectJump {
                    jump: decoded,
                    delay,
                }
            } else if matches!(op, 0x02 | 0x03) {
                let target = (delay_pc & 0xF000_0000) | (decoded.target26() << 2);
                IopBlockTail::StaticJump {
                    jump: decoded,
                    delay,
                    target,
                }
            } else {
                let taken_target = delay_pc.wrapping_add((decoded.simm16() as u32).wrapping_shl(2));
                let not_taken_target = cur_pc.wrapping_add(8);
                IopBlockTail::CondBranch {
                    branch: decoded,
                    delay,
                    taken_target,
                    not_taken_target,
                }
            };

            let max_insns = (insns.len() + 2) as u16;
            return Some(DecodedIopBlock {
                entry_pc,
                ram_phys_addr: entry_ram_phys,
                insns,
                tail,
                max_insns,
                guest_byte_len: max_insns.saturating_mul(4),
            });
        }

        insns.push(decoded);
        cur_pc = cur_pc.wrapping_add(4);
    }

    if insns.is_empty() {
        return None;
    }

    // Avoid artificial block-boundary pending loads on ceiling splits so fallthrough direct links
    // stay enabled (`pending_load_reg == 0` at block exit).
    if insns.len() > 1 && delayed_load_dest(insns[insns.len() - 1].word).is_some() {
        let popped = insns.pop()?;
        cur_pc = popped.pc;
    }

    let max_insns = insns.len() as u16;
    Some(DecodedIopBlock {
        entry_pc,
        ram_phys_addr: entry_ram_phys,
        insns,
        tail: IopBlockTail::Fallthrough(cur_pc),
        max_insns,
        guest_byte_len: max_insns.saturating_mul(4),
    })
}

//! R5900 Emotion Engine Basic-Block Decoder for `ps2-jit`.
//!
//! Decodes a contiguous sequence of up to [`MAX_BLOCK_INSNS`] guest EE instructions within a
//! single 4 KB virtual page (`entry_pc >> 12`), terminating cleanly at branches, jumps,
//! delay-slot boundaries, exceptions, `COP0`/`COP2`/`CACHE`, or HLE sentinel boundaries.
//!
//! Primary clean-room references:
//! - `ps2tek` (`local/ps2tek/index.html` `#eeinstructions`, `FETCHED`).
//! - `ps2autotests` (`tests/cpu/ee/{alu,branch,branchdelay,lsu,muldiv}.cpp`, `FETCHED`).

use ps2_common::vmem::GUEST_PAGE_SHIFT;
use ps2_core::bus::{Bus, BIOS_SIZE, EE_RAM_SIZE, SCRATCHPAD_SIZE};
use ps2_core::ee::{EE_HLE_IRQ_RETURN_RA, EE_HLE_THREAD_EXIT_RA};
use ps2_core::mmu::{TranslatedAddr, VtlbTarget};

/// Hard upper bound on instructions decoded into a single JIT basic block (TigerStyle bound).
pub const MAX_BLOCK_INSNS: usize = 64;

/// High-level classification of a single 32-bit R5900 instruction for basic-block formation.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum InsnClass {
    /// Non-branch instruction eligible for native x86-64 lowering or inline non-terminating fallback.
    Linear,
    /// Native non-likely branch or jump (`J`, `JAL`, `JR`, `JALR`, `BEQ`, `BNE`, `BLEZ`, `BGTZ`,
    /// `BLTZ`, `BGEZ`, `BLTZAL`, `BGEZAL`).
    NativeBranch,
    /// Native Branch Likely (`BEQL`, `BNEL`, `BLEZL`, `BGTZL`, `BLTZL`, `BGEZL`, `BLTZALL`, `BGEZALL`).
    NativeBranchLikely,
    /// Coprocessor branch (`BC0*`, `BC1*`, `BC2*`): handled via fallback and terminates block so
    /// the delay slot executes cleanly in the outer loop.
    FallbackBranch,
    /// Non-branch instruction that must terminate the block immediately after executing
    /// (`SYSCALL`, `BREAK`, `CACHE`, `COP0`, `COP2`, `LWC1`/`SWC1` not needed to terminate unless I/O,
    /// `LQC2`/`SQC2` may stall VU0, traps `TGE*`/`TLT*`/`TEQ*`/`TNE*`, or reserved opcodes).
    Terminator,
}

/// Decoded guest instruction inside a [`DecodedBlock`].
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct DecodedInsn {
    pub pc: u32,
    pub raw: u32,
    pub class: InsnClass,
}

/// How a [`DecodedBlock`] ends.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum BlockTail {
    /// Reached `MAX_BLOCK_INSNS`, a 4 KB page boundary, an HLE sentinel, a `SYSCALL` (in HLE mode),
    /// or a [`InsnClass::Terminator`] / [`InsnClass::FallbackBranch`] without a fused delay slot.
    Linear { next_pc: u32 },
    /// Ended with a [`InsnClass::NativeBranch`] or [`InsnClass::NativeBranchLikely`] paired with
    /// an inline non-branch delay-slot instruction on the same 4 KB page.
    BranchWithDelaySlot {
        branch: DecodedInsn,
        delay_slot: DecodedInsn,
        is_likely: bool,
    },
}

/// Decoded single-page R5900 basic block ready for native x86-64 code generation.
#[derive(Clone, Debug)]
pub struct DecodedBlock {
    /// Guest virtual address of the first instruction in the block (always 4-byte aligned).
    pub entry_pc: u32,
    /// 4 KB guest virtual page index (`entry_pc >> 12`).
    pub virt_page: u32,
    /// Backing physical byte address in Main RDRAM (`0..32 MiB`) if code resides in Main RDRAM,
    /// else `None` (e.g., BIOS ROM or Scratchpad).
    pub ram_phys_addr: Option<u32>,
    /// Linear body instructions executed strictly before [`Self::tail`].
    pub body: Vec<DecodedInsn>,
    /// Block terminator (linear fallthrough or fused branch + delay slot).
    pub tail: BlockTail,
    /// Worst-case EE instruction count executed by this block (used to guarantee exact cycle
    /// alignment against `cycle_countdown` scheduler boundaries).
    pub max_insns: u16,
}

/// Pure, side-effect-free code fetch from `Ram`, `Bios`, or `Scratchpad` via `bus.vtlb`.
///
/// Returns `None` for unaligned addresses or non-executable targets (`Mmio`, `VuMem`, `IopRam`,
/// `Unmapped`), forcing the caller to fall back cleanly to the interpreter.
#[inline]
pub fn peek_executable_word(bus: &Bus, vaddr: u32) -> Option<(u32, Option<u32>)> {
    if (vaddr & 3) != 0 {
        return None;
    }
    let TranslatedAddr { target, offset } = bus.vtlb.translate(vaddr);
    let off = offset as usize;
    match target {
        VtlbTarget::Ram => {
            let idx = off & (EE_RAM_SIZE - 4);
            let word = u32::from_le_bytes([
                bus.ram[idx],
                bus.ram[idx + 1],
                bus.ram[idx + 2],
                bus.ram[idx + 3],
            ]);
            Some((word, Some(idx as u32)))
        }
        VtlbTarget::Bios => {
            let idx = off & (BIOS_SIZE - 4);
            let word = u32::from_le_bytes([
                bus.bios[idx],
                bus.bios[idx + 1],
                bus.bios[idx + 2],
                bus.bios[idx + 3],
            ]);
            Some((word, None))
        }
        VtlbTarget::Scratchpad => {
            let idx = off & (SCRATCHPAD_SIZE - 4);
            let word = u32::from_le_bytes([
                bus.scratchpad[idx],
                bus.scratchpad[idx + 1],
                bus.scratchpad[idx + 2],
                bus.scratchpad[idx + 3],
            ]);
            Some((word, None))
        }
        VtlbTarget::IopRam | VtlbTarget::VuMem | VtlbTarget::Mmio | VtlbTarget::Unmapped => None,
    }
}

/// Classify a 32-bit R5900 instruction word for basic-block boundary detection.
#[inline]
pub const fn classify_instr(instr: u32) -> InsnClass {
    let opcode = instr >> 26;
    let rs = (instr >> 21) & 0x1F;
    let rt = (instr >> 16) & 0x1F;
    let funct = instr & 0x3F;

    match opcode {
        // SPECIAL
        0x00 => match funct {
            0x08 | 0x09 => InsnClass::NativeBranch,      // JR, JALR
            0x0C | 0x0D => InsnClass::Terminator,        // SYSCALL, BREAK
            0x30..=0x34 | 0x36 => InsnClass::Terminator, // TGE, TGEU, TLT, TLTU, TEQ, TNE
            _ => InsnClass::Linear,
        },
        // REGIMM
        0x01 => match rt {
            0x00 | 0x01 | 0x10 | 0x11 => InsnClass::NativeBranch, // BLTZ, BGEZ, BLTZAL, BGEZAL
            0x02 | 0x03 | 0x12 | 0x13 => InsnClass::NativeBranchLikely, // BLTZL, BGEZL, BLTZALL, BGEZALL
            0x08..=0x0C | 0x0E => InsnClass::Terminator,                // T*I traps
            0x18 | 0x19 => InsnClass::Linear,                           // MTSAB, MTSAH
            _ => InsnClass::Terminator,
        },
        // J, JAL, BEQ, BNE, BLEZ, BGTZ
        0x02..=0x07 => InsnClass::NativeBranch,
        // BEQL, BNEL, BLEZL, BGTZL
        0x14..=0x17 => InsnClass::NativeBranchLikely,
        // COP0 (always flushes / may alter TLB, interrupts, or ERET)
        0x10 => {
            if rs == 0x08 {
                InsnClass::FallbackBranch // BC0*
            } else {
                InsnClass::Terminator
            }
        }
        // COP1 (FPU)
        0x11 => {
            if rs == 0x08 {
                match rt {
                    0x00 | 0x01 => InsnClass::NativeBranch,       // BC1F, BC1T
                    0x02 | 0x03 => InsnClass::NativeBranchLikely, // BC1FL, BC1TL
                    _ => InsnClass::Terminator,                   // Reserved BC1 sub-op -> RI
                }
            } else {
                InsnClass::Linear
            }
        }
        // COP2 (VU0 Macro / may interlock or start VU0)
        0x12 => {
            if rs == 0x08 {
                InsnClass::FallbackBranch // BC2*
            } else {
                InsnClass::Terminator
            }
        }
        // CACHE (may invalidate I-cache), LQC2/SQC2 (VU0 interlock)
        0x2F | 0x36 | 0x3E => InsnClass::Terminator,
        // Standard scalar ALU, shifts, MMI, loads, stores, LWC1, SWC1, PREF
        0x08..=0x0F | 0x18..=0x1C | 0x1E..=0x2E | 0x31 | 0x33 | 0x37 | 0x39 | 0x3F => {
            InsnClass::Linear
        }
        // Reserved opcodes raise RI exception
        _ => InsnClass::Terminator,
    }
}

/// Return `true` if `instr` is a `SYSCALL` (`opcode == 0x00, funct == 0x0C`).
#[inline(always)]
pub const fn is_syscall(instr: u32) -> bool {
    (instr >> 26) == 0 && (instr & 0x3F) == 0x0C
}

/// Decode a single-page R5900 basic block starting at `entry_pc`.
///
/// Returns `None` if `entry_pc` cannot be fetched from executable memory (`Ram`/`Bios`/`Scratchpad`),
/// or if `hle_mode` is `true` and `entry_pc` is an HLE sentinel or `SYSCALL`.
pub fn decode_block(bus: &Bus, entry_pc: u32, hle_mode: bool) -> Option<DecodedBlock> {
    if (entry_pc & 3) != 0 {
        return None;
    }
    if hle_mode && (entry_pc == EE_HLE_THREAD_EXIT_RA || entry_pc == EE_HLE_IRQ_RETURN_RA) {
        return None;
    }
    let watch_pc = bus.armed_guest_entry_pc();
    if watch_pc == Some(entry_pc) {
        return None;
    }

    let entry_page = entry_pc >> GUEST_PAGE_SHIFT;
    let (_, ram_phys_addr) = peek_executable_word(bus, entry_pc)?;
    let mut body = Vec::with_capacity(16);
    let mut cur_pc = entry_pc;

    while body.len() < MAX_BLOCK_INSNS {
        if (cur_pc >> GUEST_PAGE_SHIFT) != entry_page {
            break;
        }
        if hle_mode && (cur_pc == EE_HLE_THREAD_EXIT_RA || cur_pc == EE_HLE_IRQ_RETURN_RA) {
            break;
        }
        if watch_pc == Some(cur_pc) {
            break;
        }
        let Some((raw, _)) = peek_executable_word(bus, cur_pc) else {
            break;
        };
        if hle_mode && is_syscall(raw) {
            break;
        }

        let class = classify_instr(raw);
        let decoded = DecodedInsn {
            pc: cur_pc,
            raw,
            class,
        };

        match class {
            InsnClass::Linear => {
                body.push(decoded);
                cur_pc = cur_pc.wrapping_add(4);
            }
            InsnClass::Terminator | InsnClass::FallbackBranch => {
                body.push(decoded);
                cur_pc = cur_pc.wrapping_add(4);
                break;
            }
            InsnClass::NativeBranch | InsnClass::NativeBranchLikely => {
                let is_likely = matches!(class, InsnClass::NativeBranchLikely);
                let delay_pc = cur_pc.wrapping_add(4);
                let delay_same_page = (delay_pc >> GUEST_PAGE_SHIFT) == entry_page;
                let delay_not_sentinel = !hle_mode
                    || (delay_pc != EE_HLE_THREAD_EXIT_RA && delay_pc != EE_HLE_IRQ_RETURN_RA);
                let delay_not_watch = watch_pc != Some(delay_pc);
                let room_for_pair = body.len() + 2 <= MAX_BLOCK_INSNS;

                if delay_same_page && delay_not_sentinel && delay_not_watch && room_for_pair {
                    if let Some((delay_raw, _)) = peek_executable_word(bus, delay_pc) {
                        let delay_class = classify_instr(delay_raw);
                        // Fuse delay slot when it is a non-branch linear instruction (never fuse
                        // branch-in-delay-slot or HLE SYSCALL; those fall through cleanly to the
                        // exact interpreter step on `in_delay_slot == true`).
                        if matches!(delay_class, InsnClass::Linear)
                            && !(hle_mode && is_syscall(delay_raw))
                        {
                            let delay_slot = DecodedInsn {
                                pc: delay_pc,
                                raw: delay_raw,
                                class: delay_class,
                            };
                            let max_insns = (body.len() + 2) as u16;
                            return Some(DecodedBlock {
                                entry_pc,
                                virt_page: entry_page,
                                ram_phys_addr,
                                body,
                                tail: BlockTail::BranchWithDelaySlot {
                                    branch: decoded,
                                    delay_slot,
                                    is_likely,
                                },
                                max_insns,
                            });
                        }
                    }
                }

                // Cannot fuse delay slot (cross-page, branch-in-delay-slot, HLE SYSCALL/sentinel,
                // or terminator in delay slot): emit the branch itself via fallback terminator so
                // `in_delay_slot = true` is preserved cleanly for the next interpreter step.
                body.push(DecodedInsn {
                    pc: cur_pc,
                    raw,
                    class: InsnClass::FallbackBranch,
                });
                cur_pc = cur_pc.wrapping_add(4);
                break;
            }
        }
    }

    if body.is_empty() {
        return None;
    }

    let max_insns = body.len() as u16;
    Some(DecodedBlock {
        entry_pc,
        virt_page: entry_page,
        ram_phys_addr,
        body,
        tail: BlockTail::Linear { next_pc: cur_pc },
        max_insns,
    })
}

/// Lightweight single-pass basic-block analysis for GPR register allocation and COP1 guard emission.
#[derive(Clone, Debug, Default)]
pub struct BlockAnalysis {
    /// Approximate scalar 32/64-bit use count per EE GPR (`0..32`; `$zero` stays `0`).
    pub scalar_uses: [u16; 32],
    /// Bitmask of EE GPRs read or written as 128-bit vectors (`LQ`/`SQ`/128-bit MMI).
    pub vec128_mask: u32,
    /// `true` if any instruction in the block (body, branch, or fused delay slot) touches `COP1`.
    pub has_cop1: bool,
}

impl BlockAnalysis {
    #[inline]
    fn note_scalar(&mut self, reg: usize, weight: u16) {
        if reg != 0 && reg < 32 {
            self.scalar_uses[reg] = self.scalar_uses[reg].saturating_add(weight);
        }
    }

    #[inline]
    fn note_vec128(&mut self, reg: usize) {
        if reg != 0 && reg < 32 {
            self.vec128_mask |= 1u32 << reg;
        }
    }

    fn scan_insn(&mut self, raw: u32) {
        if raw == 0 {
            return;
        }
        let opcode = raw >> 26;
        let rs = ((raw >> 21) & 0x1F) as usize;
        let rt = ((raw >> 16) & 0x1F) as usize;
        let rd = ((raw >> 11) & 0x1F) as usize;
        let funct = raw & 0x3F;

        match opcode {
            0x00 => match funct {
                0x00 | 0x02 | 0x03 | 0x38 | 0x3A | 0x3B | 0x3C | 0x3E | 0x3F => {
                    self.note_scalar(rt, 1);
                    self.note_scalar(rd, 1);
                }
                0x08 | 0x09 => {
                    self.note_scalar(rs, 1);
                    if funct == 0x09 {
                        self.note_scalar(rd, 1);
                    }
                }
                0x10 | 0x12 | 0x28 => self.note_scalar(rd, 1),
                0x11 | 0x13 | 0x29 => self.note_scalar(rs, 1),
                0x18..=0x1B => {
                    self.note_scalar(rs, 1);
                    self.note_scalar(rt, 1);
                    if funct == 0x18 || funct == 0x19 {
                        self.note_scalar(rd, 1);
                    }
                }
                0x04
                | 0x06
                | 0x07
                | 0x0A
                | 0x0B
                | 0x14
                | 0x16
                | 0x17
                | 0x20..=0x27
                | 0x2A..=0x2F => {
                    self.note_scalar(rs, 1);
                    self.note_scalar(rt, 1);
                    self.note_scalar(rd, 1);
                }
                _ => {}
            },
            0x01 => {
                self.note_scalar(rs, 1);
                if matches!(rt, 0x10..=0x13) {
                    self.note_scalar(31, 1);
                }
            }
            0x03 => self.note_scalar(31, 1),
            0x04 | 0x05 | 0x14 | 0x15 => {
                self.note_scalar(rs, 1);
                self.note_scalar(rt, 1);
            }
            0x06 | 0x07 | 0x16 | 0x17 => self.note_scalar(rs, 1),
            0x08..=0x0E | 0x18 | 0x19 => {
                self.note_scalar(rs, 1);
                self.note_scalar(rt, 1);
            }
            0x0F => self.note_scalar(rt, 1),
            0x11 => {
                self.has_cop1 = true;
                if matches!(rs, 0x00 | 0x02 | 0x04 | 0x06) {
                    self.note_scalar(rt, 1);
                }
            }
            0x1C => match funct {
                0x00 | 0x01 | 0x18 | 0x19 | 0x20 | 0x21 => {
                    self.note_scalar(rs, 1);
                    self.note_scalar(rt, 1);
                    self.note_scalar(rd, 1);
                }
                0x04 => {
                    self.note_scalar(rs, 1);
                    self.note_scalar(rd, 1);
                }
                0x10 | 0x12 => self.note_scalar(rd, 1),
                0x11 | 0x13 => self.note_scalar(rs, 1),
                0x1A | 0x1B => {
                    self.note_scalar(rs, 1);
                    self.note_scalar(rt, 1);
                }
                0x30 => self.note_vec128(rd),
                0x31 => self.note_vec128(rs),
                0x34 | 0x36 | 0x37 | 0x3C | 0x3E | 0x3F => {
                    self.note_vec128(rt);
                    self.note_vec128(rd);
                }
                0x08 | 0x09 | 0x28 | 0x29 => {
                    self.note_vec128(rs);
                    self.note_vec128(rt);
                    self.note_vec128(rd);
                }
                _ => {}
            },
            // LQ / SQ: base `rs` is scalar address, `rt` is 128-bit payload.
            0x1E | 0x1F => {
                self.note_scalar(rs, 2);
                self.note_vec128(rt);
            }
            // Scalar loads & stores (weight base pointer slightly higher).
            0x20..=0x2B | 0x2C | 0x2D | 0x37 | 0x3F => {
                self.note_scalar(rs, 2);
                self.note_scalar(rt, 1);
            }
            // LWC1 / SWC1
            0x31 | 0x39 => {
                self.has_cop1 = true;
                self.note_scalar(rs, 2);
            }
            _ => {}
        }
    }
}

/// Analyze a [`DecodedBlock`] in a single linear pass ($O(N)$, $N \le 64$).
#[must_use]
pub fn analyze_block(block: &DecodedBlock) -> BlockAnalysis {
    let mut analysis = BlockAnalysis::default();
    for insn in &block.body {
        analysis.scan_insn(insn.raw);
    }
    if let BlockTail::BranchWithDelaySlot {
        branch, delay_slot, ..
    } = block.tail
    {
        analysis.scan_insn(branch.raw);
        analysis.scan_insn(delay_slot.raw);
    }
    analysis
}

/// Hard upper bound on instructions inside a statically proven pure MMIO idle-poll loop.
pub const MAX_IDLE_POLL_INSNS: usize = 16;

/// Statically verified pure, side-effect-free, iteration-idempotent MMIO poll loop anchored at its
/// sole whitelisted MMIO load `load_pc` (which exits `jit_slow_read` at `post_pc`).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct IdlePollLoopInfo {
    /// Guest virtual PC of the sole whitelisted MMIO load instruction.
    pub load_pc: u32,
    /// Guest virtual PC immediately after `load_pc` (`load_pc + 4`, or branch target if `load_pc`
    /// occupies the backward branch's delay slot).
    pub post_pc: u32,
    /// Inclusive minimum guest virtual PC in the stay-in-loop instruction sequence.
    pub min_pc: u32,
    /// Inclusive maximum guest virtual PC in the stay-in-loop instruction sequence.
    pub max_pc: u32,
    /// Exact interpreter-equivalent EE cycles executed per complete stay-in-loop iteration
    /// (including `load_pc`, branches, and executed delay slots — zero invented MMIO penalty).
    pub loop_cycles: u16,
}

#[derive(Copy, Clone)]
struct PureBranchInfo {
    target_pc: u32,
    src_mask: u32,
    is_likely: bool,
    is_unconditional: bool,
}

#[inline(always)]
const fn gpr_bit(reg: usize) -> u32 {
    if reg == 0 || reg >= 32 {
        0
    } else {
        1u32 << reg
    }
}

#[inline]
const fn pure_scalar_load_io(raw: u32) -> Option<(usize, usize)> {
    let opcode = raw >> 26;
    let rs = ((raw >> 21) & 0x1F) as usize;
    let rt = ((raw >> 16) & 0x1F) as usize;
    match opcode {
        0x20 | 0x21 | 0x23 | 0x24 | 0x25 | 0x27 | 0x37 => Some((rs, rt)),
        _ => None,
    }
}

/// Classify a pure, non-trapping, non-memory, non-branch R5900 instruction into `(src_mask, dst)`.
#[inline]
const fn pure_non_branch_op_io(raw: u32) -> Option<(u32, usize)> {
    if raw == 0 {
        return Some((0, 0));
    }
    let opcode = raw >> 26;
    let rs = ((raw >> 21) & 0x1F) as usize;
    let rt = ((raw >> 16) & 0x1F) as usize;
    let rd = ((raw >> 11) & 0x1F) as usize;
    let funct = raw & 0x3F;

    match opcode {
        // SPECIAL
        0x00 => match funct {
            // SYNC (pure 1-cycle ordering NOP on EE)
            0x0F => Some((0, 0)),
            // Shift immediate (32-bit & 64-bit)
            0x00 | 0x02 | 0x03 | 0x38 | 0x3A | 0x3B | 0x3C | 0x3E | 0x3F => Some((gpr_bit(rt), rd)),
            // Non-trapping register-register ALU & variable shifts
            0x04 | 0x06 | 0x07 | 0x14 | 0x16 | 0x17 | 0x21 | 0x23 | 0x24 | 0x25 | 0x26 | 0x27
            | 0x2A | 0x2B | 0x2D | 0x2F => Some((gpr_bit(rs) | gpr_bit(rt), rd)),
            // Conditional moves preserve `rd` when condition is false, so `rd` is also an input.
            0x0A | 0x0B => Some((gpr_bit(rs) | gpr_bit(rt) | gpr_bit(rd), rd)),
            _ => None,
        },
        // Non-trapping immediate ALU
        0x09 | 0x0A | 0x0B | 0x0C | 0x0D | 0x0E | 0x19 => Some((gpr_bit(rs), rt)),
        // LUI
        0x0F => Some((0, rt)),
        // PREF (pure cache hint NOP)
        0x33 => Some((0, 0)),
        _ => None,
    }
}

/// Classify a pure branch or `J` instruction (excluding `*AL`/`JAL`/`JR`/`JALR` and traps).
#[inline]
const fn pure_branch_info(pc: u32, raw: u32) -> Option<PureBranchInfo> {
    let opcode = raw >> 26;
    let rs = ((raw >> 21) & 0x1F) as usize;
    let rt = ((raw >> 16) & 0x1F) as usize;
    let simm16 = ((raw & 0xFFFF) as i16) as i32;
    let rel_target = pc.wrapping_add(4).wrapping_add((simm16 << 2) as u32);

    match opcode {
        // J
        0x02 => {
            let target_pc = (pc.wrapping_add(4) & 0xF000_0000) | ((raw & 0x03FF_FFFF) << 2);
            Some(PureBranchInfo {
                target_pc,
                src_mask: 0,
                is_likely: false,
                is_unconditional: true,
            })
        }
        // REGIMM: BLTZ / BGEZ / BLTZL / BGEZL (no *AL link ops)
        0x01 => match rt {
            0x00 => Some(PureBranchInfo {
                target_pc: rel_target,
                src_mask: gpr_bit(rs),
                is_likely: false,
                is_unconditional: false,
            }),
            0x01 => Some(PureBranchInfo {
                target_pc: rel_target,
                src_mask: gpr_bit(rs),
                is_likely: false,
                is_unconditional: rs == 0,
            }),
            0x02 => Some(PureBranchInfo {
                target_pc: rel_target,
                src_mask: gpr_bit(rs),
                is_likely: true,
                is_unconditional: false,
            }),
            0x03 => Some(PureBranchInfo {
                target_pc: rel_target,
                src_mask: gpr_bit(rs),
                is_likely: true,
                is_unconditional: rs == 0,
            }),
            _ => None,
        },
        // BEQ / BNE / BLEZ / BGTZ
        0x04 => Some(PureBranchInfo {
            target_pc: rel_target,
            src_mask: gpr_bit(rs) | gpr_bit(rt),
            is_likely: false,
            is_unconditional: rs == rt,
        }),
        0x05 => Some(PureBranchInfo {
            target_pc: rel_target,
            src_mask: gpr_bit(rs) | gpr_bit(rt),
            is_likely: false,
            is_unconditional: false,
        }),
        0x06 => Some(PureBranchInfo {
            target_pc: rel_target,
            src_mask: gpr_bit(rs),
            is_likely: false,
            is_unconditional: rs == 0,
        }),
        0x07 => Some(PureBranchInfo {
            target_pc: rel_target,
            src_mask: gpr_bit(rs),
            is_likely: false,
            is_unconditional: false,
        }),
        // BEQL / BNEL / BLEZL / BGTZL
        0x14 => Some(PureBranchInfo {
            target_pc: rel_target,
            src_mask: gpr_bit(rs) | gpr_bit(rt),
            is_likely: true,
            is_unconditional: rs == rt,
        }),
        0x15 => Some(PureBranchInfo {
            target_pc: rel_target,
            src_mask: gpr_bit(rs) | gpr_bit(rt),
            is_likely: true,
            is_unconditional: false,
        }),
        0x16 => Some(PureBranchInfo {
            target_pc: rel_target,
            src_mask: gpr_bit(rs),
            is_likely: true,
            is_unconditional: rs == 0,
        }),
        0x17 => Some(PureBranchInfo {
            target_pc: rel_target,
            src_mask: gpr_bit(rs),
            is_likely: true,
            is_unconditional: false,
        }),
        _ => None,
    }
}

/// Statically prove that a whitelisted MMIO load at `load_pc` (exiting to `post_pc`) belongs to a
/// pure, side-effect-free, iteration-idempotent single-page poll loop of constant length
/// `loop_cycles <= MAX_IDLE_POLL_INSNS`.
///
/// Handles:
/// - Single-block loops ending in a conditional backward branch + delay slot,
/// - Loops whose sole MMIO load sits inside the backward branch's delay slot,
/// - Two-block loops containing up to 2 non-taken conditional exit branches before a backward
///   branch/`J` back-edge.
///
/// Rejects any loop with stores, extra loads, traps/overflow-trapping ops, `HI`/`LO`/`COP0`/
/// `COP1`/`COP2`/`MMI`/`SYSCALL`/`BREAK`, loop counters or accumulators (`live_in & written != 0`),
/// or pointer chasing (`load_rs` dependent on loaded `load_rt`).
pub fn analyze_idle_poll_loop(bus: &Bus, load_pc: u32, post_pc: u32) -> Option<IdlePollLoopInfo> {
    if (load_pc & 3) != 0 || (post_pc & 3) != 0 {
        return None;
    }
    let load_page = load_pc >> GUEST_PAGE_SHIFT;
    if (post_pc >> GUEST_PAGE_SHIFT) != load_page {
        return None;
    }
    let (load_raw, _) = peek_executable_word(bus, load_pc)?;
    let (load_rs, load_rt) = pure_scalar_load_io(load_raw)?;

    // Ordered `(src_mask, dst_reg)` for every instruction executed strictly between `post_pc` and
    // `load_pc` along one complete stay-in-loop iteration.
    let mut op_io = [(0u32, 0usize); MAX_IDLE_POLL_INSNS];
    let mut op_len = 0usize;
    let mut exit_targets = [0u32; 2];
    let mut exit_count = 0usize;

    let mut min_pc = load_pc;
    let mut max_pc = load_pc;
    let mut took_back_edge = false;
    let mut cur_pc = post_pc;

    let load_in_delay_slot = post_pc <= load_pc;
    let delay_slot_branch_pc = if load_in_delay_slot {
        let bpc = load_pc.checked_sub(4)?;
        if (bpc >> GUEST_PAGE_SHIFT) != load_page {
            return None;
        }
        let (braw, _) = peek_executable_word(bus, bpc)?;
        let binfo = pure_branch_info(bpc, braw)?;
        if binfo.target_pc != post_pc {
            return None;
        }
        Some(bpc)
    } else {
        if post_pc != load_pc.wrapping_add(4) {
            return None;
        }
        None
    };

    let mut steps = 0usize;
    while steps < MAX_IDLE_POLL_INSNS {
        steps += 1;
        if (cur_pc >> GUEST_PAGE_SHIFT) != load_page {
            return None;
        }
        if cur_pc == load_pc {
            if !took_back_edge {
                return None;
            }
            break;
        }

        let (raw, _) = peek_executable_word(bus, cur_pc)?;
        min_pc = min_pc.min(cur_pc);
        max_pc = max_pc.max(cur_pc);

        if let Some(br) = pure_branch_info(cur_pc, raw) {
            if Some(cur_pc) == delay_slot_branch_pc {
                // Closing the delay-slot-load loop: `branch` executes, followed immediately by
                // `load_pc` in its delay slot.
                if op_len + 1 >= MAX_IDLE_POLL_INSNS {
                    return None;
                }
                op_io[op_len] = (br.src_mask, 0);
                op_len += 1;
                took_back_edge = true;
                cur_pc = load_pc;
                continue;
            }

            let delay_pc = cur_pc.wrapping_add(4);
            if (delay_pc >> GUEST_PAGE_SHIFT) != load_page {
                return None;
            }

            if !took_back_edge
                && br.target_pc <= load_pc
                && (br.target_pc >> GUEST_PAGE_SHIFT) == load_page
            {
                // Taken backward branch / jump closing the loop back toward `load_pc`.
                let (delay_raw, _) = peek_executable_word(bus, delay_pc)?;
                let delay_io = pure_non_branch_op_io(delay_raw)?;
                if op_len + 2 >= MAX_IDLE_POLL_INSNS {
                    return None;
                }
                op_io[op_len] = (br.src_mask, 0);
                op_io[op_len + 1] = delay_io;
                op_len += 2;
                max_pc = max_pc.max(delay_pc);
                took_back_edge = true;
                cur_pc = br.target_pc;
            } else if !took_back_edge && !br.is_unconditional && exit_count < exit_targets.len() {
                // Non-taken conditional exit branch along the stay-in-loop path.
                exit_targets[exit_count] = br.target_pc;
                exit_count += 1;
                if br.is_likely {
                    // Branch Likely not taken nullifies the delay slot in 1 cycle total.
                    if op_len + 1 >= MAX_IDLE_POLL_INSNS {
                        return None;
                    }
                    op_io[op_len] = (br.src_mask, 0);
                    op_len += 1;
                } else {
                    let (delay_raw, _) = peek_executable_word(bus, delay_pc)?;
                    let delay_io = pure_non_branch_op_io(delay_raw)?;
                    if op_len + 2 >= MAX_IDLE_POLL_INSNS {
                        return None;
                    }
                    op_io[op_len] = (br.src_mask, 0);
                    op_io[op_len + 1] = delay_io;
                    op_len += 2;
                    max_pc = max_pc.max(delay_pc);
                }
                cur_pc = cur_pc.wrapping_add(8);
            } else {
                return None;
            }
        } else {
            let io = pure_non_branch_op_io(raw)?;
            if op_len + 1 >= MAX_IDLE_POLL_INSNS {
                return None;
            }
            op_io[op_len] = io;
            op_len += 1;
            cur_pc = cur_pc.wrapping_add(4);
        }
    }

    if !took_back_edge || cur_pc != load_pc {
        return None;
    }

    // Total cycles = all non-load executed instructions + the sole MMIO load itself.
    let loop_cycles = (op_len + 1) as u16;
    if loop_cycles < 2 || usize::from(loop_cycles) > MAX_IDLE_POLL_INSNS {
        return None;
    }

    // Ensure every conditional exit branch genuinely leaves `[min_pc..=max_pc]` (no internal
    // variable-length diamond branches inside the loop).
    for &target in &exit_targets[..exit_count] {
        if target >= min_pc && target <= max_pc {
            return None;
        }
    }

    // Formal 2-mask iteration-idempotency proof over `[op_io[0..op_len], load_pc]`:
    // 1. At `post_pc`, `$zero` is constant and `load_rt` was freshly written by `load_pc`.
    // 2. Every live-in GPR read before being defined in this rotated iteration must NEVER be
    //    overwritten anywhere in the loop (`(live_in_mask & written_mask) == 0`), forbidding all
    //    timeout counters, accumulators, and address-incrementing loops.
    // 3. `load_rs` at `load_pc` must NOT depend on `load_rt` from `post_pc` (`val_dep_mask`),
    //    forbidding pointer chasing (`lw $v0, 0($v0)`) while still allowing base rematerialization
    //    (`lui $v0, 0x1000; lw $v0, -0x1000($v0)`).
    let mut defined_mask = 1u32 | gpr_bit(load_rt);
    let mut live_in_mask = 0u32;
    let mut written_mask = gpr_bit(load_rt);
    let mut val_dep_mask = gpr_bit(load_rt);

    for &(src_mask, dst) in &op_io[..op_len] {
        live_in_mask |= src_mask & !defined_mask;
        if dst != 0 {
            let bit = gpr_bit(dst);
            defined_mask |= bit;
            written_mask |= bit;
            if (src_mask & val_dep_mask) != 0 {
                val_dep_mask |= bit;
            } else {
                val_dep_mask &= !bit;
            }
        }
    }

    let load_rs_bit = gpr_bit(load_rs);
    if (val_dep_mask & load_rs_bit) != 0 {
        return None;
    }
    live_in_mask |= load_rs_bit & !defined_mask;

    if (live_in_mask & written_mask) != 0 {
        return None;
    }

    Some(IdlePollLoopInfo {
        load_pc,
        post_pc,
        min_pc,
        max_pc,
        loop_cycles,
    })
}

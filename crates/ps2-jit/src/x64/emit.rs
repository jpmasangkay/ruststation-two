//! x86-64 Machine-Code Lowering for Decoded R5900 Basic Blocks (`dynasmrt`).
//!
//! Register contract inside every compiled block (identical across Windows x64 and SysV AMD64):
//! - `rbp`: `*mut EeCpuState` (64-byte aligned; scalar fields in `0x00..0x40`, `gpr` at `0x40`)
//! - `r12`: `*mut Bus`
//! - `r13`: `fastmem_base: *mut u8` (null when fastmem is disabled or `vtlb` diverges)
//! - `r14`: `*const u64` (`code_page_bitmap: [u64; 128]`, 1 KiB fixed heap address)
//! - `r15`: branch/jump post-delay-slot target PC (`r15d`) during fused delay-slot execution
//! - `rbx`: callee-saved guest effective `vaddr` (`ebx`) across fastmem store slow paths
//! - `rax, rcx, rdx, rdi, rsi, r8, r9, r10, r11, xmm0`: volatile scratch registers
//!   (the shared trampoline saves `rdi`/`rsi` on Windows x64 as well as all standard callee-saved GPRs).
//! - Stack alignment: `rsp % 16 == 8` inside block bodies (`call block_entry` from trampoline).
//!   Every `extern "C"` helper call uses `emit_call_c4`, reserving 40 bytes on Win64 (`32B` shadow
//!   + `8B` alignment) or 8 bytes on SysV so `rsp % 16 == 0` at every `call` site.

use std::mem::offset_of;

use dynasmrt::x64::X64Relocation;
use dynasmrt::{dynasm, DynamicLabel, DynasmApi, DynasmLabelApi, VecAssembler};
use ps2_core::ee::EeCpuState;
use rustc_hash::FxHashSet;

use crate::cache::RelativeFaultSite;
use crate::decoder::{BlockTail, DecodedBlock, DecodedInsn, InsnClass};
use crate::helpers::{
    jit_div_signed, jit_div_unsigned, jit_exec_fallback, jit_raise_overflow, jit_slow_read,
    jit_slow_write, jit_smc_hit, SlowReadKind, SlowWriteKind, SLOW_WRITE_CONTINUE_CHECK_SMC,
    SLOW_WRITE_EXIT_BLOCK,
};

const OFF_PC: i32 = offset_of!(EeCpuState, pc) as i32;
const OFF_NEXT_PC: i32 = offset_of!(EeCpuState, next_pc) as i32;
const OFF_CYCLE_COUNTDOWN: i32 = offset_of!(EeCpuState, cycle_countdown) as i32;
const OFF_SA: i32 = offset_of!(EeCpuState, sa) as i32;
const OFF_IN_DELAY_SLOT: i32 = offset_of!(EeCpuState, in_delay_slot) as i32;
const OFF_HI_LO64: i32 = offset_of!(EeCpuState, hi) as i32;
const OFF_LO_LO64: i32 = offset_of!(EeCpuState, lo) as i32;
const OFF_GPR: i32 = offset_of!(EeCpuState, gpr) as i32;

#[inline(always)]
const fn gpr_off(reg: usize) -> i32 {
    OFF_GPR + ((reg & 31) as i32) * 16
}

#[inline(always)]
const fn branch_target(instr_pc: u32, simm16: i32) -> u32 {
    instr_pc
        .wrapping_add(4)
        .wrapping_add((simm16 as u32).wrapping_shl(2))
}

/// Assembled position-independent x86-64 bytes and relative fastmem fault sites for one block.
pub struct EmittedBlock {
    pub code: Vec<u8>,
    pub fault_sites: Vec<RelativeFaultSite>,
}

/// Deferred cold stub emitted at the tail of a compiled block (keeps hot path compact and branch-predicted).
enum ColdStub {
    SlowRead {
        label: DynamicLabel,
        done_label: DynamicLabel,
        fault_offset: Option<usize>,
        rt: u8,
        kind: SlowReadKind,
        instr_pc: u32,
        insns_before: u16,
        was_in_delay_slot: bool,
    },
    SlowWrite {
        label: DynamicLabel,
        smc_check_label: DynamicLabel,
        done_label: DynamicLabel,
        fault_offset: Option<usize>,
        rt: u8,
        kind: SlowWriteKind,
        instr_pc: u32,
        insns_before: u16,
        was_in_delay_slot: bool,
    },
    SmcHit {
        label: DynamicLabel,
        instr_pc: u32,
        insns_completed: u16,
        was_in_delay_slot: bool,
    },
    Overflow {
        label: DynamicLabel,
        instr_pc: u32,
        insns_before: u16,
        was_in_delay_slot: bool,
    },
}

struct BlockEmitter<'a> {
    ops: VecAssembler<X64Relocation>,
    exit_committed_label: DynamicLabel,
    cold_stubs: Vec<ColdStub>,
    known_slow_pcs: &'a FxHashSet<u32>,
    unaccounted_insns: u16,
}

impl<'a> BlockEmitter<'a> {
    fn new(known_slow_pcs: &'a FxHashSet<u32>) -> Self {
        let mut ops = VecAssembler::<X64Relocation>::new(0);
        let exit_committed_label = ops.new_dynamic_label();
        Self {
            ops,
            exit_committed_label,
            cold_stubs: Vec::new(),
            known_slow_pcs,
            unaccounted_insns: 0,
        }
    }

    #[inline]
    fn load_gpr64_rax(&mut self, reg: usize) {
        if reg == 0 {
            dynasm!(self.ops ; .arch x64 ; xor eax, eax);
        } else {
            let off = gpr_off(reg);
            dynasm!(self.ops ; .arch x64 ; mov rax, QWORD [rbp + off]);
        }
    }

    #[inline]
    fn load_gpr64_rcx(&mut self, reg: usize) {
        if reg == 0 {
            dynasm!(self.ops ; .arch x64 ; xor ecx, ecx);
        } else {
            let off = gpr_off(reg);
            dynasm!(self.ops ; .arch x64 ; mov rcx, QWORD [rbp + off]);
        }
    }

    #[inline]
    fn load_gpr32_eax(&mut self, reg: usize) {
        if reg == 0 {
            dynasm!(self.ops ; .arch x64 ; xor eax, eax);
        } else {
            let off = gpr_off(reg);
            dynasm!(self.ops ; .arch x64 ; mov eax, DWORD [rbp + off]);
        }
    }

    #[inline]
    fn load_gpr32_ecx(&mut self, reg: usize) {
        if reg == 0 {
            dynasm!(self.ops ; .arch x64 ; xor ecx, ecx);
        } else {
            let off = gpr_off(reg);
            dynasm!(self.ops ; .arch x64 ; mov ecx, DWORD [rbp + off]);
        }
    }

    #[inline]
    fn load_gpr32_ebx(&mut self, reg: usize) {
        if reg == 0 {
            dynasm!(self.ops ; .arch x64 ; xor ebx, ebx);
        } else {
            let off = gpr_off(reg);
            dynasm!(self.ops ; .arch x64 ; mov ebx, DWORD [rbp + off]);
        }
    }

    #[inline]
    fn store_gpr64_from_rax(&mut self, reg: usize) {
        if reg != 0 {
            let off = gpr_off(reg);
            dynasm!(self.ops ; .arch x64 ; mov QWORD [rbp + off], rax);
        }
    }

    #[inline]
    fn store_gpr_sext32_from_eax(&mut self, reg: usize) {
        if reg != 0 {
            let off = gpr_off(reg);
            dynasm!(self.ops
                ; .arch x64
                ; movsxd rax, eax
                ; mov QWORD [rbp + off], rax
            );
        }
    }

    /// Invoke an `extern "C"` helper taking `(rbp, r12, r8, r9)` (4 args) where the caller has
    /// already placed `arg2` in `r8` and `arg3` in `r9`. Clobbers volatile registers; return value
    /// lands in `rax`.
    fn emit_call_c4(&mut self, fn_addr: usize) {
        #[cfg(windows)]
        dynasm!(self.ops
            ; .arch x64
            ; mov rcx, rbp
            ; mov rdx, r12
            // r8 and r9 already hold arg2 and arg3 on Win64!
            ; mov rax, QWORD fn_addr as i64
            ; sub rsp, 40
            ; call rax
            ; add rsp, 40
        );
        #[cfg(not(windows))]
        dynasm!(self.ops
            ; .arch x64
            ; mov rdi, rbp
            ; mov rsi, r12
            ; mov rdx, r8
            ; mov rcx, r9
            ; mov rax, QWORD fn_addr as i64
            ; sub rsp, 8
            ; call rax
            ; add rsp, 8
        );
    }

    /// Invoke an `extern "C"` helper taking `(rbp, r8d, r9d)` (3 args: `cpu`, `n`, `d`).
    fn emit_call_c3_u32(&mut self, fn_addr: usize) {
        #[cfg(windows)]
        dynasm!(self.ops
            ; .arch x64
            ; mov rcx, rbp
            ; mov edx, r8d
            ; mov r8d, r9d
            ; mov rax, QWORD fn_addr as i64
            ; sub rsp, 40
            ; call rax
            ; add rsp, 40
        );
        #[cfg(not(windows))]
        dynasm!(self.ops
            ; .arch x64
            ; mov rdi, rbp
            ; mov esi, r8d
            ; mov edx, r9d
            ; mov rax, QWORD fn_addr as i64
            ; sub rsp, 8
            ; call rax
            ; add rsp, 8
        );
    }

    /// Emit `pc_and_after` into `r8` (or `r9`) where `default_after` is `instr_pc + 4` normally or
    /// `r15d` when executing inside a fused delay slot.
    fn load_pc_and_after_r9(&mut self, instr_pc: u32, was_in_delay_slot: bool) {
        if was_in_delay_slot {
            dynasm!(self.ops
                ; .arch x64
                ; mov r9d, r15d
                ; shl r9, 32
                ; mov eax, instr_pc as i32
                ; or r9, rax
            );
        } else {
            let packed = u64::from(instr_pc) | (u64::from(instr_pc.wrapping_add(4)) << 32);
            dynasm!(self.ops
                ; .arch x64
                ; mov r9, QWORD packed as i64
            );
        }
    }

    /// Emit a fallback call to [`jit_exec_fallback`]. Always resets `self.unaccounted_insns = 0`
    /// because the helper deducts `insns_before + 1` itself.
    fn emit_fallback(&mut self, insn: DecodedInsn, was_in_delay_slot: bool, force_exit: bool) {
        let insns_before = self.unaccounted_insns;
        let instr_and_meta = u64::from(insn.raw)
            | (u64::from(insns_before) << 32)
            | (u64::from(was_in_delay_slot) << 48);

        if was_in_delay_slot {
            dynasm!(self.ops
                ; .arch x64
                ; mov r8d, r15d
                ; shl r8, 32
                ; mov eax, insn.pc as i32
                ; or r8, rax
                ; mov r9, QWORD instr_and_meta as i64
            );
        } else {
            let pc_and_after = u64::from(insn.pc) | (u64::from(insn.pc.wrapping_add(4)) << 32);
            dynasm!(self.ops
                ; .arch x64
                ; mov r8, QWORD pc_and_after as i64
                ; mov r9, QWORD instr_and_meta as i64
            );
        }

        self.emit_call_c4(jit_exec_fallback as *const () as usize);
        self.unaccounted_insns = 0;

        if force_exit {
            dynasm!(self.ops ; .arch x64 ; jmp =>self.exit_committed_label);
        } else {
            dynasm!(self.ops
                ; .arch x64
                ; test eax, eax
                ; jnz =>self.exit_committed_label
            );
        }
    }

    fn emit_fastmem_load(
        &mut self,
        insn: DecodedInsn,
        rs: usize,
        rt: usize,
        simm16: i32,
        kind: SlowReadKind,
        was_in_delay_slot: bool,
    ) {
        let slow_label = self.ops.new_dynamic_label();
        let done_label = self.ops.new_dynamic_label();

        // Effective 32-bit virtual address zero-extended into `rcx`.
        self.load_gpr32_ecx(rs);
        if simm16 != 0 {
            dynasm!(self.ops ; .arch x64 ; add ecx, simm16);
        }

        let fault_offset = if self.known_slow_pcs.contains(&insn.pc) {
            if matches!(kind, SlowReadKind::Lq) {
                dynasm!(self.ops ; .arch x64 ; and ecx, -16);
            }
            dynasm!(self.ops
                ; .arch x64
                ; jmp =>slow_label
                ; =>done_label
            );
            None
        } else {
            let align_mask: i8 = match kind {
                SlowReadKind::Lh | SlowReadKind::Lhu => 1,
                SlowReadKind::Lw | SlowReadKind::Lwu => 3,
                SlowReadKind::Ld => 7,
                SlowReadKind::Lb | SlowReadKind::Lbu | SlowReadKind::Lq => 0,
            };
            if align_mask != 0 {
                dynasm!(self.ops
                    ; .arch x64
                    ; test cl, align_mask
                    ; jnz =>slow_label
                );
            } else if matches!(kind, SlowReadKind::Lq) {
                dynasm!(self.ops ; .arch x64 ; and ecx, -16);
            }

            dynasm!(self.ops
                ; .arch x64
                ; test r13, r13
                ; jz =>slow_label
            );

            let fault_offset = self.ops.offset().0;
            match kind {
                SlowReadKind::Lb => dynasm!(self.ops ; .arch x64 ; movsx rax, BYTE [r13 + rcx]),
                SlowReadKind::Lbu => dynasm!(self.ops ; .arch x64 ; movzx eax, BYTE [r13 + rcx]),
                SlowReadKind::Lh => dynasm!(self.ops ; .arch x64 ; movsx rax, WORD [r13 + rcx]),
                SlowReadKind::Lhu => dynasm!(self.ops ; .arch x64 ; movzx eax, WORD [r13 + rcx]),
                SlowReadKind::Lw => dynasm!(self.ops ; .arch x64 ; movsxd rax, DWORD [r13 + rcx]),
                SlowReadKind::Lwu => dynasm!(self.ops ; .arch x64 ; mov eax, DWORD [r13 + rcx]),
                SlowReadKind::Ld => dynasm!(self.ops ; .arch x64 ; mov rax, QWORD [r13 + rcx]),
                SlowReadKind::Lq => dynasm!(self.ops ; .arch x64 ; movdqu xmm0, [r13 + rcx]),
            }

            if rt != 0 {
                let off = gpr_off(rt);
                if matches!(kind, SlowReadKind::Lq) {
                    dynasm!(self.ops ; .arch x64 ; movdqu [rbp + off], xmm0);
                } else {
                    dynasm!(self.ops ; .arch x64 ; mov QWORD [rbp + off], rax);
                }
            }
            dynasm!(self.ops ; .arch x64 ; =>done_label);
            Some(fault_offset)
        };

        self.cold_stubs.push(ColdStub::SlowRead {
            label: slow_label,
            done_label,
            fault_offset,
            rt: rt as u8,
            kind,
            instr_pc: insn.pc,
            insns_before: self.unaccounted_insns,
            was_in_delay_slot,
        });
        self.unaccounted_insns += 1;
    }

    fn emit_fastmem_store(
        &mut self,
        insn: DecodedInsn,
        rs: usize,
        rt: usize,
        simm16: i32,
        kind: SlowWriteKind,
        was_in_delay_slot: bool,
    ) {
        let slow_label = self.ops.new_dynamic_label();
        let smc_check_label = self.ops.new_dynamic_label();
        let smc_hit_label = self.ops.new_dynamic_label();
        let done_label = self.ops.new_dynamic_label();

        // Effective 32-bit virtual address zero-extended into callee-saved `rbx` (`ebx`).
        self.load_gpr32_ebx(rs);
        if simm16 != 0 {
            dynasm!(self.ops ; .arch x64 ; add ebx, simm16);
        }

        let fault_offset = if self.known_slow_pcs.contains(&insn.pc) {
            if matches!(kind, SlowWriteKind::Sq) {
                dynasm!(self.ops ; .arch x64 ; and ebx, -16);
            }
            dynasm!(self.ops ; .arch x64 ; jmp =>slow_label);
            None
        } else {
            let align_mask: i8 = match kind {
                SlowWriteKind::Sh => 1,
                SlowWriteKind::Sw => 3,
                SlowWriteKind::Sd => 7,
                SlowWriteKind::Sb | SlowWriteKind::Sq => 0,
            };
            if align_mask != 0 {
                dynasm!(self.ops
                    ; .arch x64
                    ; test bl, align_mask
                    ; jnz =>slow_label
                );
            } else if matches!(kind, SlowWriteKind::Sq) {
                dynasm!(self.ops ; .arch x64 ; and ebx, -16);
            }

            dynasm!(self.ops
                ; .arch x64
                ; test r13, r13
                ; jz =>slow_label
            );

            // Preload store payload BEFORE the faulting fastmem store instruction.
            match kind {
                SlowWriteKind::Sb | SlowWriteKind::Sh | SlowWriteKind::Sw => {
                    self.load_gpr32_eax(rt)
                }
                SlowWriteKind::Sd => self.load_gpr64_rax(rt),
                SlowWriteKind::Sq => {
                    if rt == 0 {
                        dynasm!(self.ops ; .arch x64 ; pxor xmm0, xmm0);
                    } else {
                        let off = gpr_off(rt);
                        dynasm!(self.ops ; .arch x64 ; movdqu xmm0, [rbp + off]);
                    }
                }
            }

            // Guardrail #1: Execute the fastmem store FIRST so MMIO/BIOS-ROM/unmapped writes trap to
            // VEH before touching `code_page_bitmap`.
            let fault_offset = self.ops.offset().0;
            match kind {
                SlowWriteKind::Sb => dynasm!(self.ops ; .arch x64 ; mov BYTE [r13 + rbx], al),
                SlowWriteKind::Sh => dynasm!(self.ops ; .arch x64 ; mov WORD [r13 + rbx], ax),
                SlowWriteKind::Sw => dynasm!(self.ops ; .arch x64 ; mov DWORD [r13 + rbx], eax),
                SlowWriteKind::Sd => dynasm!(self.ops ; .arch x64 ; mov QWORD [r13 + rbx], rax),
                SlowWriteKind::Sq => dynasm!(self.ops ; .arch x64 ; movdqu [r13 + rbx], xmm0),
            }
            Some(fault_offset)
        };

        // Guardrail #1 inline 4 KB `code_page_bitmap` check:
        // - Bit 30 (`0x4000_0000`) is 1 ONLY for Scratchpad (`0x7000_0000..=0x7000_3FFF`) and 0 for
        //   all 5 RDRAM aliases (`0x00..`, `0x20..`, `0x30..`, `0x80..`, `0xA0..`).
        // - `(ebx & 0x01FF_FFFF) >> 12` is strictly bounded in `0..8192` (`128 x 64` bits).
        dynasm!(self.ops
            ; .arch x64
            ; =>smc_check_label
            ; test ebx, 0x4000_0000
            ; jnz =>done_label
            ; mov eax, ebx
            ; and eax, 0x01FF_FFFF
            ; shr eax, 12
            ; bt QWORD [r14], rax
            ; jc =>smc_hit_label
            ; =>done_label
        );

        let insns_before = self.unaccounted_insns;
        self.cold_stubs.push(ColdStub::SlowWrite {
            label: slow_label,
            smc_check_label,
            done_label,
            fault_offset,
            rt: rt as u8,
            kind,
            instr_pc: insn.pc,
            insns_before,
            was_in_delay_slot,
        });
        self.cold_stubs.push(ColdStub::SmcHit {
            label: smc_hit_label,
            instr_pc: insn.pc,
            insns_completed: insns_before + 1,
            was_in_delay_slot,
        });
        self.unaccounted_insns += 1;
    }

    fn emit_linear_insn(&mut self, insn: DecodedInsn, was_in_delay_slot: bool) {
        if insn.raw == 0 {
            // Architectural `NOP` (`sll $zero, $zero, 0`).
            self.unaccounted_insns += 1;
            return;
        }

        if !matches!(insn.class, InsnClass::Linear) {
            self.emit_fallback(insn, was_in_delay_slot, true);
            return;
        }

        let raw = insn.raw;
        let opcode = raw >> 26;
        let rs = ((raw >> 21) & 0x1F) as usize;
        let rt = ((raw >> 16) & 0x1F) as usize;
        let rd = ((raw >> 11) & 0x1F) as usize;
        let shamt = ((raw >> 6) & 0x1F) as i8;
        let funct = raw & 0x3F;
        let imm16 = (raw & 0xFFFF) as u16;
        let simm16 = (imm16 as i16) as i32;

        match opcode {
            // SPECIAL (0x00)
            0x00 => match funct {
                // SLL
                0x00 => {
                    if rd != 0 {
                        self.load_gpr32_eax(rt);
                        if shamt != 0 {
                            dynasm!(self.ops ; .arch x64 ; shl eax, shamt);
                        }
                        self.store_gpr_sext32_from_eax(rd);
                    }
                    self.unaccounted_insns += 1;
                }
                // SRL
                0x02 => {
                    if rd != 0 {
                        self.load_gpr32_eax(rt);
                        if shamt != 0 {
                            dynasm!(self.ops ; .arch x64 ; shr eax, shamt);
                        }
                        self.store_gpr_sext32_from_eax(rd);
                    }
                    self.unaccounted_insns += 1;
                }
                // SRA
                0x03 => {
                    if rd != 0 {
                        self.load_gpr32_eax(rt);
                        if shamt != 0 {
                            dynasm!(self.ops ; .arch x64 ; sar eax, shamt);
                        }
                        self.store_gpr_sext32_from_eax(rd);
                    }
                    self.unaccounted_insns += 1;
                }
                // SLLV
                0x04 => {
                    if rd != 0 {
                        self.load_gpr32_eax(rt);
                        self.load_gpr32_ecx(rs);
                        dynasm!(self.ops ; .arch x64 ; shl eax, cl);
                        self.store_gpr_sext32_from_eax(rd);
                    }
                    self.unaccounted_insns += 1;
                }
                // SRLV
                0x06 => {
                    if rd != 0 {
                        self.load_gpr32_eax(rt);
                        self.load_gpr32_ecx(rs);
                        dynasm!(self.ops ; .arch x64 ; shr eax, cl);
                        self.store_gpr_sext32_from_eax(rd);
                    }
                    self.unaccounted_insns += 1;
                }
                // SRAV
                0x07 => {
                    if rd != 0 {
                        self.load_gpr32_eax(rt);
                        self.load_gpr32_ecx(rs);
                        dynasm!(self.ops ; .arch x64 ; sar eax, cl);
                        self.store_gpr_sext32_from_eax(rd);
                    }
                    self.unaccounted_insns += 1;
                }
                // MOVZ
                0x0A => {
                    if rd != 0 {
                        let skip = self.ops.new_dynamic_label();
                        self.load_gpr64_rcx(rt);
                        dynasm!(self.ops ; .arch x64 ; test rcx, rcx ; jnz =>skip);
                        self.load_gpr64_rax(rs);
                        self.store_gpr64_from_rax(rd);
                        dynasm!(self.ops ; .arch x64 ; =>skip);
                    }
                    self.unaccounted_insns += 1;
                }
                // MOVN
                0x0B => {
                    if rd != 0 {
                        let skip = self.ops.new_dynamic_label();
                        self.load_gpr64_rcx(rt);
                        dynasm!(self.ops ; .arch x64 ; test rcx, rcx ; jz =>skip);
                        self.load_gpr64_rax(rs);
                        self.store_gpr64_from_rax(rd);
                        dynasm!(self.ops ; .arch x64 ; =>skip);
                    }
                    self.unaccounted_insns += 1;
                }
                // SYNC
                0x0F => {
                    self.unaccounted_insns += 1;
                }
                // MFHI
                0x10 => {
                    if rd != 0 {
                        dynasm!(self.ops ; .arch x64 ; mov rax, QWORD [rbp + OFF_HI_LO64]);
                        self.store_gpr64_from_rax(rd);
                    }
                    self.unaccounted_insns += 1;
                }
                // MTHI
                0x11 => {
                    self.load_gpr64_rax(rs);
                    dynasm!(self.ops ; .arch x64 ; mov QWORD [rbp + OFF_HI_LO64], rax);
                    self.unaccounted_insns += 1;
                }
                // MFLO
                0x12 => {
                    if rd != 0 {
                        dynasm!(self.ops ; .arch x64 ; mov rax, QWORD [rbp + OFF_LO_LO64]);
                        self.store_gpr64_from_rax(rd);
                    }
                    self.unaccounted_insns += 1;
                }
                // MTLO
                0x13 => {
                    self.load_gpr64_rax(rs);
                    dynasm!(self.ops ; .arch x64 ; mov QWORD [rbp + OFF_LO_LO64], rax);
                    self.unaccounted_insns += 1;
                }
                // DSLLV
                0x14 => {
                    if rd != 0 {
                        self.load_gpr64_rax(rt);
                        self.load_gpr32_ecx(rs);
                        dynasm!(self.ops ; .arch x64 ; shl rax, cl);
                        self.store_gpr64_from_rax(rd);
                    }
                    self.unaccounted_insns += 1;
                }
                // DSRLV
                0x16 => {
                    if rd != 0 {
                        self.load_gpr64_rax(rt);
                        self.load_gpr32_ecx(rs);
                        dynasm!(self.ops ; .arch x64 ; shr rax, cl);
                        self.store_gpr64_from_rax(rd);
                    }
                    self.unaccounted_insns += 1;
                }
                // DSRAV
                0x17 => {
                    if rd != 0 {
                        self.load_gpr64_rax(rt);
                        self.load_gpr32_ecx(rs);
                        dynasm!(self.ops ; .arch x64 ; sar rax, cl);
                        self.store_gpr64_from_rax(rd);
                    }
                    self.unaccounted_insns += 1;
                }
                // MULT rd, rs, rt (3-operand R5900 signed multiply)
                0x18 => {
                    self.load_gpr32_eax(rs);
                    self.load_gpr32_ecx(rt);
                    dynasm!(self.ops
                        ; .arch x64
                        ; movsxd rax, eax
                        ; movsxd rcx, ecx
                        ; imul rax, rcx
                        ; movsxd rdx, eax
                        ; mov QWORD [rbp + OFF_LO_LO64], rdx
                        ; sar rax, 32
                        ; mov QWORD [rbp + OFF_HI_LO64], rax
                    );
                    if rd != 0 {
                        let off = gpr_off(rd);
                        dynasm!(self.ops ; .arch x64 ; mov QWORD [rbp + off], rdx);
                    }
                    self.unaccounted_insns += 1;
                }
                // MULTU rd, rs, rt (3-operand R5900 unsigned multiply)
                0x19 => {
                    self.load_gpr32_eax(rs);
                    self.load_gpr32_ecx(rt);
                    dynasm!(self.ops
                        ; .arch x64
                        ; imul rax, rcx
                        ; movsxd rdx, eax
                        ; mov QWORD [rbp + OFF_LO_LO64], rdx
                        ; sar rax, 32
                        ; mov QWORD [rbp + OFF_HI_LO64], rax
                    );
                    if rd != 0 {
                        let off = gpr_off(rd);
                        dynasm!(self.ops ; .arch x64 ; mov QWORD [rbp + off], rdx);
                    }
                    self.unaccounted_insns += 1;
                }
                // DIV rs, rt
                0x1A => {
                    self.load_gpr32_eax(rs);
                    self.load_gpr32_ecx(rt);
                    dynasm!(self.ops ; .arch x64 ; mov r8d, eax ; mov r9d, ecx);
                    self.emit_call_c3_u32(jit_div_signed as *const () as usize);
                    self.unaccounted_insns += 1;
                }
                // DIVU rs, rt
                0x1B => {
                    self.load_gpr32_eax(rs);
                    self.load_gpr32_ecx(rt);
                    dynasm!(self.ops ; .arch x64 ; mov r8d, eax ; mov r9d, ecx);
                    self.emit_call_c3_u32(jit_div_unsigned as *const () as usize);
                    self.unaccounted_insns += 1;
                }
                // ADD (traps on 32-bit signed overflow even if rd == 0)
                0x20 => {
                    let ov_label = self.ops.new_dynamic_label();
                    self.load_gpr32_eax(rs);
                    self.load_gpr32_ecx(rt);
                    dynasm!(self.ops ; .arch x64 ; add eax, ecx ; jo =>ov_label);
                    self.store_gpr_sext32_from_eax(rd);
                    self.cold_stubs.push(ColdStub::Overflow {
                        label: ov_label,
                        instr_pc: insn.pc,
                        insns_before: self.unaccounted_insns,
                        was_in_delay_slot,
                    });
                    self.unaccounted_insns += 1;
                }
                // ADDU
                0x21 => {
                    if rd != 0 {
                        self.load_gpr32_eax(rs);
                        self.load_gpr32_ecx(rt);
                        dynasm!(self.ops ; .arch x64 ; add eax, ecx);
                        self.store_gpr_sext32_from_eax(rd);
                    }
                    self.unaccounted_insns += 1;
                }
                // SUB (traps on 32-bit signed overflow even if rd == 0)
                0x22 => {
                    let ov_label = self.ops.new_dynamic_label();
                    self.load_gpr32_eax(rs);
                    self.load_gpr32_ecx(rt);
                    dynasm!(self.ops ; .arch x64 ; sub eax, ecx ; jo =>ov_label);
                    self.store_gpr_sext32_from_eax(rd);
                    self.cold_stubs.push(ColdStub::Overflow {
                        label: ov_label,
                        instr_pc: insn.pc,
                        insns_before: self.unaccounted_insns,
                        was_in_delay_slot,
                    });
                    self.unaccounted_insns += 1;
                }
                // SUBU
                0x23 => {
                    if rd != 0 {
                        self.load_gpr32_eax(rs);
                        self.load_gpr32_ecx(rt);
                        dynasm!(self.ops ; .arch x64 ; sub eax, ecx);
                        self.store_gpr_sext32_from_eax(rd);
                    }
                    self.unaccounted_insns += 1;
                }
                // AND
                0x24 => {
                    if rd != 0 {
                        self.load_gpr64_rax(rs);
                        self.load_gpr64_rcx(rt);
                        dynasm!(self.ops ; .arch x64 ; and rax, rcx);
                        self.store_gpr64_from_rax(rd);
                    }
                    self.unaccounted_insns += 1;
                }
                // OR
                0x25 => {
                    if rd != 0 {
                        self.load_gpr64_rax(rs);
                        self.load_gpr64_rcx(rt);
                        dynasm!(self.ops ; .arch x64 ; or rax, rcx);
                        self.store_gpr64_from_rax(rd);
                    }
                    self.unaccounted_insns += 1;
                }
                // XOR
                0x26 => {
                    if rd != 0 {
                        self.load_gpr64_rax(rs);
                        self.load_gpr64_rcx(rt);
                        dynasm!(self.ops ; .arch x64 ; xor rax, rcx);
                        self.store_gpr64_from_rax(rd);
                    }
                    self.unaccounted_insns += 1;
                }
                // NOR
                0x27 => {
                    if rd != 0 {
                        self.load_gpr64_rax(rs);
                        self.load_gpr64_rcx(rt);
                        dynasm!(self.ops ; .arch x64 ; or rax, rcx ; not rax);
                        self.store_gpr64_from_rax(rd);
                    }
                    self.unaccounted_insns += 1;
                }
                // MFSA
                0x28 => {
                    if rd != 0 {
                        dynasm!(self.ops
                            ; .arch x64
                            ; mov eax, DWORD [rbp + OFF_SA]
                            ; and eax, 0xF
                        );
                        self.store_gpr64_from_rax(rd);
                    }
                    self.unaccounted_insns += 1;
                }
                // MTSA
                0x29 => {
                    self.load_gpr32_eax(rs);
                    dynasm!(self.ops
                        ; .arch x64
                        ; and eax, 0xF
                        ; mov DWORD [rbp + OFF_SA], eax
                    );
                    self.unaccounted_insns += 1;
                }
                // SLT
                0x2A => {
                    if rd != 0 {
                        self.load_gpr64_rax(rs);
                        self.load_gpr64_rcx(rt);
                        dynasm!(self.ops
                            ; .arch x64
                            ; cmp rax, rcx
                            ; setl al
                            ; movzx eax, al
                        );
                        self.store_gpr64_from_rax(rd);
                    }
                    self.unaccounted_insns += 1;
                }
                // SLTU
                0x2B => {
                    if rd != 0 {
                        self.load_gpr64_rax(rs);
                        self.load_gpr64_rcx(rt);
                        dynasm!(self.ops
                            ; .arch x64
                            ; cmp rax, rcx
                            ; setb al
                            ; movzx eax, al
                        );
                        self.store_gpr64_from_rax(rd);
                    }
                    self.unaccounted_insns += 1;
                }
                // DADD (traps on 64-bit signed overflow even if rd == 0)
                0x2C => {
                    let ov_label = self.ops.new_dynamic_label();
                    self.load_gpr64_rax(rs);
                    self.load_gpr64_rcx(rt);
                    dynasm!(self.ops ; .arch x64 ; add rax, rcx ; jo =>ov_label);
                    self.store_gpr64_from_rax(rd);
                    self.cold_stubs.push(ColdStub::Overflow {
                        label: ov_label,
                        instr_pc: insn.pc,
                        insns_before: self.unaccounted_insns,
                        was_in_delay_slot,
                    });
                    self.unaccounted_insns += 1;
                }
                // DADDU
                0x2D => {
                    if rd != 0 {
                        self.load_gpr64_rax(rs);
                        self.load_gpr64_rcx(rt);
                        dynasm!(self.ops ; .arch x64 ; add rax, rcx);
                        self.store_gpr64_from_rax(rd);
                    }
                    self.unaccounted_insns += 1;
                }
                // DSUB (traps on 64-bit signed overflow even if rd == 0)
                0x2E => {
                    let ov_label = self.ops.new_dynamic_label();
                    self.load_gpr64_rax(rs);
                    self.load_gpr64_rcx(rt);
                    dynasm!(self.ops ; .arch x64 ; sub rax, rcx ; jo =>ov_label);
                    self.store_gpr64_from_rax(rd);
                    self.cold_stubs.push(ColdStub::Overflow {
                        label: ov_label,
                        instr_pc: insn.pc,
                        insns_before: self.unaccounted_insns,
                        was_in_delay_slot,
                    });
                    self.unaccounted_insns += 1;
                }
                // DSUBU
                0x2F => {
                    if rd != 0 {
                        self.load_gpr64_rax(rs);
                        self.load_gpr64_rcx(rt);
                        dynasm!(self.ops ; .arch x64 ; sub rax, rcx);
                        self.store_gpr64_from_rax(rd);
                    }
                    self.unaccounted_insns += 1;
                }
                // DSLL
                0x38 => {
                    if rd != 0 {
                        self.load_gpr64_rax(rt);
                        if shamt != 0 {
                            dynasm!(self.ops ; .arch x64 ; shl rax, shamt);
                        }
                        self.store_gpr64_from_rax(rd);
                    }
                    self.unaccounted_insns += 1;
                }
                // DSRL
                0x3A => {
                    if rd != 0 {
                        self.load_gpr64_rax(rt);
                        if shamt != 0 {
                            dynasm!(self.ops ; .arch x64 ; shr rax, shamt);
                        }
                        self.store_gpr64_from_rax(rd);
                    }
                    self.unaccounted_insns += 1;
                }
                // DSRA
                0x3B => {
                    if rd != 0 {
                        self.load_gpr64_rax(rt);
                        if shamt != 0 {
                            dynasm!(self.ops ; .arch x64 ; sar rax, shamt);
                        }
                        self.store_gpr64_from_rax(rd);
                    }
                    self.unaccounted_insns += 1;
                }
                // DSLL32
                0x3C => {
                    if rd != 0 {
                        let s = shamt + 32;
                        self.load_gpr64_rax(rt);
                        dynasm!(self.ops ; .arch x64 ; shl rax, s);
                        self.store_gpr64_from_rax(rd);
                    }
                    self.unaccounted_insns += 1;
                }
                // DSRL32
                0x3E => {
                    if rd != 0 {
                        let s = shamt + 32;
                        self.load_gpr64_rax(rt);
                        dynasm!(self.ops ; .arch x64 ; shr rax, s);
                        self.store_gpr64_from_rax(rd);
                    }
                    self.unaccounted_insns += 1;
                }
                // DSRA32
                0x3F => {
                    if rd != 0 {
                        let s = shamt + 32;
                        self.load_gpr64_rax(rt);
                        dynasm!(self.ops ; .arch x64 ; sar rax, s);
                        self.store_gpr64_from_rax(rd);
                    }
                    self.unaccounted_insns += 1;
                }
                // Reserved SPECIAL funct -> fallback raises RI
                _ => self.emit_fallback(insn, was_in_delay_slot, false),
            },

            // REGIMM linear ops (MTSAB, MTSAH)
            0x01 => match rt {
                0x18 => {
                    self.load_gpr32_eax(rs);
                    dynasm!(self.ops
                        ; .arch x64
                        ; xor eax, simm16
                        ; and eax, 0xF
                        ; mov DWORD [rbp + OFF_SA], eax
                    );
                    self.unaccounted_insns += 1;
                }
                0x19 => {
                    self.load_gpr32_eax(rs);
                    dynasm!(self.ops
                        ; .arch x64
                        ; xor eax, simm16
                        ; and eax, 0x7
                        ; shl eax, 1
                        ; mov DWORD [rbp + OFF_SA], eax
                    );
                    self.unaccounted_insns += 1;
                }
                _ => self.emit_fallback(insn, was_in_delay_slot, false),
            },

            // ADDI (traps on 32-bit signed overflow even if rt == 0)
            0x08 => {
                let ov_label = self.ops.new_dynamic_label();
                self.load_gpr32_eax(rs);
                dynasm!(self.ops ; .arch x64 ; add eax, simm16 ; jo =>ov_label);
                self.store_gpr_sext32_from_eax(rt);
                self.cold_stubs.push(ColdStub::Overflow {
                    label: ov_label,
                    instr_pc: insn.pc,
                    insns_before: self.unaccounted_insns,
                    was_in_delay_slot,
                });
                self.unaccounted_insns += 1;
            }
            // ADDIU
            0x09 => {
                if rt != 0 {
                    self.load_gpr32_eax(rs);
                    if simm16 != 0 {
                        dynasm!(self.ops ; .arch x64 ; add eax, simm16);
                    }
                    self.store_gpr_sext32_from_eax(rt);
                }
                self.unaccounted_insns += 1;
            }
            // SLTI
            0x0A => {
                if rt != 0 {
                    self.load_gpr64_rax(rs);
                    dynasm!(self.ops
                        ; .arch x64
                        ; cmp rax, simm16
                        ; setl al
                        ; movzx eax, al
                    );
                    self.store_gpr64_from_rax(rt);
                }
                self.unaccounted_insns += 1;
            }
            // SLTIU
            0x0B => {
                if rt != 0 {
                    self.load_gpr64_rax(rs);
                    dynasm!(self.ops
                        ; .arch x64
                        ; cmp rax, simm16
                        ; setb al
                        ; movzx eax, al
                    );
                    self.store_gpr64_from_rax(rt);
                }
                self.unaccounted_insns += 1;
            }
            // ANDI
            0x0C => {
                if rt != 0 {
                    let zimm = i32::from(imm16);
                    self.load_gpr64_rax(rs);
                    dynasm!(self.ops ; .arch x64 ; and rax, zimm);
                    self.store_gpr64_from_rax(rt);
                }
                self.unaccounted_insns += 1;
            }
            // ORI
            0x0D => {
                if rt != 0 {
                    let zimm = i32::from(imm16);
                    self.load_gpr64_rax(rs);
                    if zimm != 0 {
                        dynasm!(self.ops ; .arch x64 ; or rax, zimm);
                    }
                    self.store_gpr64_from_rax(rt);
                }
                self.unaccounted_insns += 1;
            }
            // XORI
            0x0E => {
                if rt != 0 {
                    let zimm = i32::from(imm16);
                    self.load_gpr64_rax(rs);
                    if zimm != 0 {
                        dynasm!(self.ops ; .arch x64 ; xor rax, zimm);
                    }
                    self.store_gpr64_from_rax(rt);
                }
                self.unaccounted_insns += 1;
            }
            // LUI
            0x0F => {
                if rt != 0 {
                    let val = (u32::from(imm16) << 16) as i32;
                    dynasm!(self.ops ; .arch x64 ; mov eax, val);
                    self.store_gpr_sext32_from_eax(rt);
                }
                self.unaccounted_insns += 1;
            }
            // DADDI (traps on 64-bit signed overflow even if rt == 0)
            0x18 => {
                let ov_label = self.ops.new_dynamic_label();
                self.load_gpr64_rax(rs);
                dynasm!(self.ops ; .arch x64 ; add rax, simm16 ; jo =>ov_label);
                self.store_gpr64_from_rax(rt);
                self.cold_stubs.push(ColdStub::Overflow {
                    label: ov_label,
                    instr_pc: insn.pc,
                    insns_before: self.unaccounted_insns,
                    was_in_delay_slot,
                });
                self.unaccounted_insns += 1;
            }
            // DADDIU
            0x19 => {
                if rt != 0 {
                    self.load_gpr64_rax(rs);
                    if simm16 != 0 {
                        dynasm!(self.ops ; .arch x64 ; add rax, simm16);
                    }
                    self.store_gpr64_from_rax(rt);
                }
                self.unaccounted_insns += 1;
            }
            // Fastmem aligned loads
            0x1E => {
                self.emit_fastmem_load(insn, rs, rt, simm16, SlowReadKind::Lq, was_in_delay_slot)
            }
            0x20 => {
                self.emit_fastmem_load(insn, rs, rt, simm16, SlowReadKind::Lb, was_in_delay_slot)
            }
            0x21 => {
                self.emit_fastmem_load(insn, rs, rt, simm16, SlowReadKind::Lh, was_in_delay_slot)
            }
            0x23 => {
                self.emit_fastmem_load(insn, rs, rt, simm16, SlowReadKind::Lw, was_in_delay_slot)
            }
            0x24 => {
                self.emit_fastmem_load(insn, rs, rt, simm16, SlowReadKind::Lbu, was_in_delay_slot)
            }
            0x25 => {
                self.emit_fastmem_load(insn, rs, rt, simm16, SlowReadKind::Lhu, was_in_delay_slot)
            }
            0x27 => {
                self.emit_fastmem_load(insn, rs, rt, simm16, SlowReadKind::Lwu, was_in_delay_slot)
            }
            0x37 => {
                self.emit_fastmem_load(insn, rs, rt, simm16, SlowReadKind::Ld, was_in_delay_slot)
            }

            // Fastmem aligned stores + inline 4 KB SMC check
            0x1F => {
                self.emit_fastmem_store(insn, rs, rt, simm16, SlowWriteKind::Sq, was_in_delay_slot)
            }
            0x28 => {
                self.emit_fastmem_store(insn, rs, rt, simm16, SlowWriteKind::Sb, was_in_delay_slot)
            }
            0x29 => {
                self.emit_fastmem_store(insn, rs, rt, simm16, SlowWriteKind::Sh, was_in_delay_slot)
            }
            0x2B => {
                self.emit_fastmem_store(insn, rs, rt, simm16, SlowWriteKind::Sw, was_in_delay_slot)
            }
            0x3F => {
                self.emit_fastmem_store(insn, rs, rt, simm16, SlowWriteKind::Sd, was_in_delay_slot)
            }

            // PREF
            0x33 => {
                self.unaccounted_insns += 1;
            }

            // MMI (0x1C), COP1 linear (0x11), unaligned loads/stores (LDL/LDR/LWL/LWR/SWL/SDL/SDR/SWR), LWC1/SWC1
            _ => self.emit_fallback(insn, was_in_delay_slot, false),
        }
    }

    fn emit_branch_with_delay_slot(
        &mut self,
        branch: DecodedInsn,
        delay_slot: DecodedInsn,
        is_likely: bool,
    ) {
        let raw = branch.raw;
        let opcode = raw >> 26;
        let rs = ((raw >> 21) & 0x1F) as usize;
        let rt = ((raw >> 16) & 0x1F) as usize;
        let rd = ((raw >> 11) & 0x1F) as usize;
        let funct = raw & 0x3F;
        let simm16 = ((raw & 0xFFFF) as i16) as i32;

        let fallthrough_pc = branch.pc.wrapping_add(8);
        let b_target = branch_target(branch.pc, simm16);
        let j_target = (branch.pc.wrapping_add(4) & 0xF000_0000) | ((raw & 0x03FF_FFFF) << 2);

        let mut nullified_label: Option<DynamicLabel> = None;

        if !is_likely {
            match opcode {
                // SPECIAL JR / JALR
                0x00 => {
                    // Read `rs` into `r15d` BEFORE writing `rd` (handles `jalr $t0, $t0`).
                    if rs == 0 {
                        dynasm!(self.ops ; .arch x64 ; xor r15d, r15d);
                    } else {
                        let off = gpr_off(rs);
                        dynasm!(self.ops ; .arch x64 ; mov r15d, DWORD [rbp + off]);
                    }
                    if funct == 0x09 && rd != 0 {
                        dynasm!(self.ops ; .arch x64 ; mov eax, fallthrough_pc as i32);
                        self.store_gpr_sext32_from_eax(rd);
                    }
                }
                // J / JAL
                0x02 | 0x03 => {
                    dynasm!(self.ops ; .arch x64 ; mov r15d, j_target as i32);
                    if opcode == 0x03 {
                        dynasm!(self.ops ; .arch x64 ; mov eax, fallthrough_pc as i32);
                        self.store_gpr_sext32_from_eax(31);
                    }
                }
                // BEQ / BNE
                0x04 | 0x05 => {
                    self.load_gpr64_rax(rs);
                    self.load_gpr64_rcx(rt);
                    dynasm!(self.ops
                        ; .arch x64
                        ; mov r15d, fallthrough_pc as i32
                        ; mov edx, b_target as i32
                        ; cmp rax, rcx
                    );
                    if opcode == 0x04 {
                        dynasm!(self.ops ; .arch x64 ; cmove r15d, edx);
                    } else {
                        dynasm!(self.ops ; .arch x64 ; cmovne r15d, edx);
                    }
                }
                // BLEZ / BGTZ
                0x06 | 0x07 => {
                    self.load_gpr64_rax(rs);
                    dynasm!(self.ops
                        ; .arch x64
                        ; mov r15d, fallthrough_pc as i32
                        ; mov edx, b_target as i32
                        ; cmp rax, 0
                    );
                    if opcode == 0x06 {
                        dynasm!(self.ops ; .arch x64 ; cmovle r15d, edx);
                    } else {
                        dynasm!(self.ops ; .arch x64 ; cmovg r15d, edx);
                    }
                }
                // REGIMM: BLTZ (0x00), BGEZ (0x01), BLTZAL (0x10), BGEZAL (0x11)
                0x01 => {
                    // Evaluate condition BEFORE writing link `$ra` (in case `rs == 31`).
                    self.load_gpr64_rax(rs);
                    dynasm!(self.ops
                        ; .arch x64
                        ; mov r15d, fallthrough_pc as i32
                        ; mov edx, b_target as i32
                        ; test rax, rax
                    );
                    if (rt & 1) == 0 {
                        // BLTZ / BLTZAL (i64 < 0 -> SF == 1)
                        dynasm!(self.ops ; .arch x64 ; cmovs r15d, edx);
                    } else {
                        // BGEZ / BGEZAL (i64 >= 0 -> SF == 0)
                        dynasm!(self.ops ; .arch x64 ; cmovns r15d, edx);
                    }
                    if rt >= 0x10 {
                        dynasm!(self.ops ; .arch x64 ; mov eax, fallthrough_pc as i32);
                        self.store_gpr_sext32_from_eax(31);
                    }
                }
                _ => unreachable!("non-branch opcode in emit_branch_with_delay_slot"),
            }
        } else {
            let nl = self.ops.new_dynamic_label();
            nullified_label = Some(nl);
            match opcode {
                // BEQL / BNEL
                0x14 | 0x15 => {
                    self.load_gpr64_rax(rs);
                    self.load_gpr64_rcx(rt);
                    dynasm!(self.ops ; .arch x64 ; cmp rax, rcx);
                    if opcode == 0x14 {
                        dynasm!(self.ops ; .arch x64 ; jne =>nl);
                    } else {
                        dynasm!(self.ops ; .arch x64 ; je =>nl);
                    }
                }
                // BLEZL / BGTZL
                0x16 | 0x17 => {
                    self.load_gpr64_rax(rs);
                    dynasm!(self.ops ; .arch x64 ; cmp rax, 0);
                    if opcode == 0x16 {
                        dynasm!(self.ops ; .arch x64 ; jg =>nl);
                    } else {
                        dynasm!(self.ops ; .arch x64 ; jle =>nl);
                    }
                }
                // REGIMM: BLTZL (0x02), BGEZL (0x03), BLTZALL (0x12), BGEZALL (0x13)
                0x01 => {
                    // Read `rs` BEFORE unconditionally writing `$ra` for `*ALL` (`interpreter.rs` L1686-1705).
                    self.load_gpr64_rax(rs);
                    if rt >= 0x10 {
                        let off_ra = gpr_off(31);
                        dynasm!(self.ops
                            ; .arch x64
                            ; mov edx, fallthrough_pc as i32
                            ; movsxd rdx, edx
                            ; mov QWORD [rbp + off_ra], rdx
                        );
                    }
                    dynasm!(self.ops ; .arch x64 ; test rax, rax);
                    if (rt & 1) == 0 {
                        dynasm!(self.ops ; .arch x64 ; jns =>nl);
                    } else {
                        dynasm!(self.ops ; .arch x64 ; js =>nl);
                    }
                }
                _ => unreachable!("non-likely opcode in emit_branch_with_delay_slot"),
            }
            dynasm!(self.ops ; .arch x64 ; mov r15d, b_target as i32);
        }

        // Branch instruction itself accounts for 1 EE cycle.
        self.unaccounted_insns += 1;
        let unaccounted_through_branch = self.unaccounted_insns;

        // Emit delay slot on the taken / non-nullified path (`was_in_delay_slot = true`, `default_after = r15d`).
        self.emit_linear_insn(delay_slot, true);

        // Normal post-delay-slot epilogue: `pc = r15d`, `next_pc = r15d + 4`, `in_delay_slot = false`.
        let rem_taken = i32::from(self.unaccounted_insns);
        dynasm!(self.ops
            ; .arch x64
            ; mov DWORD [rbp + OFF_PC], r15d
            ; lea eax, [r15 + 4]
            ; mov DWORD [rbp + OFF_NEXT_PC], eax
            ; mov BYTE [rbp + OFF_IN_DELAY_SLOT], 0
        );
        if rem_taken > 0 {
            dynasm!(self.ops ; .arch x64 ; sub DWORD [rbp + OFF_CYCLE_COUNTDOWN], rem_taken);
        }
        dynasm!(self.ops ; .arch x64 ; xor eax, eax ; ret);

        // Nullified Branch Likely epilogue: skip delay slot (do NOT count delay slot cycle!).
        if let Some(nl) = nullified_label {
            let next_after_skip = fallthrough_pc.wrapping_add(4);
            let rem_nullified = i32::from(unaccounted_through_branch);
            dynasm!(self.ops
                ; .arch x64
                ; =>nl
                ; mov DWORD [rbp + OFF_PC], fallthrough_pc as i32
                ; mov DWORD [rbp + OFF_NEXT_PC], next_after_skip as i32
                ; mov BYTE [rbp + OFF_IN_DELAY_SLOT], 0
            );
            if rem_nullified > 0 {
                dynasm!(self.ops
                    ; .arch x64
                    ; sub DWORD [rbp + OFF_CYCLE_COUNTDOWN], rem_nullified
                );
            }
            dynasm!(self.ops ; .arch x64 ; xor eax, eax ; ret);
        }
    }

    fn emit_cold_stubs_and_finalize(mut self) -> Result<EmittedBlock, dynasmrt::DynasmError> {
        let mut fault_sites = Vec::new();
        let stubs = std::mem::take(&mut self.cold_stubs);

        dynasm!(self.ops
            ; .arch x64
            ; =>self.exit_committed_label
            ; mov eax, 1
            ; ret
        );

        for stub in stubs {
            match stub {
                ColdStub::SlowRead {
                    label,
                    done_label,
                    fault_offset,
                    rt,
                    kind,
                    instr_pc,
                    insns_before,
                    was_in_delay_slot,
                } => {
                    let resume_offset = self.ops.offset().0;
                    if let Some(fault_offset) = fault_offset {
                        fault_sites.push(RelativeFaultSite {
                            fault_offset,
                            resume_offset,
                            instr_pc,
                        });
                    }
                    let meta_hi = (u64::from(rt) << 32)
                        | (u64::from(kind as u8) << 40)
                        | (u64::from(was_in_delay_slot) << 47)
                        | (u64::from(insns_before) << 48);
                    dynasm!(self.ops
                        ; .arch x64
                        ; =>label
                        // `ecx` holds the 32-bit zero-extended guest `vaddr`.
                        ; mov r8d, ecx
                        ; mov rax, QWORD meta_hi as i64
                        ; or r8, rax
                    );
                    self.load_pc_and_after_r9(instr_pc, was_in_delay_slot);
                    self.emit_call_c4(jit_slow_read as *const () as usize);
                    dynasm!(self.ops
                        ; .arch x64
                        ; test eax, eax
                        ; jnz =>self.exit_committed_label
                        ; jmp =>done_label
                    );
                }
                ColdStub::SlowWrite {
                    label,
                    smc_check_label,
                    done_label,
                    fault_offset,
                    rt,
                    kind,
                    instr_pc,
                    insns_before,
                    was_in_delay_slot,
                } => {
                    let resume_offset = self.ops.offset().0;
                    if let Some(fault_offset) = fault_offset {
                        fault_sites.push(RelativeFaultSite {
                            fault_offset,
                            resume_offset,
                            instr_pc,
                        });
                    }
                    let meta_hi = (u64::from(rt) << 32)
                        | (u64::from(kind as u8) << 40)
                        | (u64::from(was_in_delay_slot) << 47)
                        | (u64::from(insns_before) << 48);
                    dynasm!(self.ops
                        ; .arch x64
                        ; =>label
                        // `ebx` holds the 32-bit zero-extended guest `vaddr` (callee-saved).
                        ; mov r8d, ebx
                        ; mov rax, QWORD meta_hi as i64
                        ; or r8, rax
                    );
                    self.load_pc_and_after_r9(instr_pc, was_in_delay_slot);
                    self.emit_call_c4(jit_slow_write as *const () as usize);
                    dynasm!(self.ops
                        ; .arch x64
                        ; cmp eax, SLOW_WRITE_EXIT_BLOCK as i32
                        ; je =>self.exit_committed_label
                        ; cmp eax, SLOW_WRITE_CONTINUE_CHECK_SMC as i32
                        ; je =>smc_check_label
                        ; jmp =>done_label
                    );
                }
                ColdStub::SmcHit {
                    label,
                    instr_pc,
                    insns_completed,
                    was_in_delay_slot,
                } => {
                    let insns_hi = u64::from(insns_completed) << 32;
                    dynasm!(self.ops
                        ; .arch x64
                        ; =>label
                        // `eax` holds physical 4 KB RDRAM page index (`0..8192`).
                        ; mov r8d, eax
                        ; mov rdx, QWORD insns_hi as i64
                        ; or r8, rdx
                    );
                    if was_in_delay_slot {
                        dynasm!(self.ops ; .arch x64 ; mov r9d, r15d);
                    } else {
                        let next_pc = instr_pc.wrapping_add(4);
                        dynasm!(self.ops ; .arch x64 ; mov r9d, next_pc as i32);
                    }
                    self.emit_call_c4(jit_smc_hit as *const () as usize);
                    dynasm!(self.ops ; .arch x64 ; jmp =>self.exit_committed_label);
                }
                ColdStub::Overflow {
                    label,
                    instr_pc,
                    insns_before,
                    was_in_delay_slot,
                } => {
                    let pc_and_meta = u64::from(instr_pc)
                        | (u64::from(insns_before) << 32)
                        | (u64::from(was_in_delay_slot) << 48);
                    dynasm!(self.ops
                        ; .arch x64
                        ; =>label
                        ; mov r8, QWORD pc_and_meta as i64
                    );
                    if was_in_delay_slot {
                        dynasm!(self.ops ; .arch x64 ; mov r9d, r15d);
                    } else {
                        let next_pc = instr_pc.wrapping_add(4);
                        dynasm!(self.ops ; .arch x64 ; mov r9d, next_pc as i32);
                    }
                    self.emit_call_c4(jit_raise_overflow as *const () as usize);
                    dynasm!(self.ops ; .arch x64 ; jmp =>self.exit_committed_label);
                }
            }
        }

        self.ops.commit()?;
        let code = self.ops.finalize()?;
        Ok(EmittedBlock { code, fault_sites })
    }
}

/// Compile a decoded R5900 basic block into position-independent x86-64 machine code.
pub fn emit_block(
    block: &DecodedBlock,
    known_slow_pcs: &FxHashSet<u32>,
) -> Result<EmittedBlock, dynasmrt::DynasmError> {
    let mut emitter = BlockEmitter::new(known_slow_pcs);

    for &insn in &block.body {
        emitter.emit_linear_insn(insn, false);
    }

    match block.tail {
        BlockTail::Linear { next_pc } => {
            // Only emit fallthrough epilogue if the last body instruction didn't force-exit.
            let ended_with_force_exit = block
                .body
                .last()
                .is_some_and(|i| !matches!(i.class, InsnClass::Linear));
            if !ended_with_force_exit {
                let next_next = next_pc.wrapping_add(4);
                let rem = i32::from(emitter.unaccounted_insns);
                dynasm!(emitter.ops
                    ; .arch x64
                    ; mov DWORD [rbp + OFF_PC], next_pc as i32
                    ; mov DWORD [rbp + OFF_NEXT_PC], next_next as i32
                    ; mov BYTE [rbp + OFF_IN_DELAY_SLOT], 0
                );
                if rem > 0 {
                    dynasm!(emitter.ops
                        ; .arch x64
                        ; sub DWORD [rbp + OFF_CYCLE_COUNTDOWN], rem
                    );
                }
                dynasm!(emitter.ops ; .arch x64 ; xor eax, eax ; ret);
            }
        }
        BlockTail::BranchWithDelaySlot {
            branch,
            delay_slot,
            is_likely,
        } => {
            emitter.emit_branch_with_delay_slot(branch, delay_slot, is_likely);
        }
    }

    emitter.emit_cold_stubs_and_finalize()
}

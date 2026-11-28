//! x86-64 Machine-Code Lowering for Decoded R5900 Basic Blocks (`dynasmrt`).
//!
//! Register contract inside every compiled block (identical across Windows x64 and SysV AMD64):
//! - `rbp`: `*mut EeCpuState` (64-byte aligned; scalar fields in `0x00..0x40`, `gpr` at `0x40`)
//! - `r12`: `*mut Bus`
//! - `r13`: `fastmem_base: *mut u8` (null when fastmem is disabled or `vtlb` diverges)
//! - `r14`: `*const u64` (`code_page_bitmap: [u64; 128]`, 1 KiB fixed heap address)
//! - `r15`: branch/jump post-delay-slot target PC (`r15d`) during fused delay-slot execution
//! - `rbx`: callee-saved guest effective `vaddr` (`ebx`) across fastmem store slow paths
//! - `rsi, rdi, r8, r9, r10, r11`: 6-slot basic-block 64-bit GPR register allocation pool
//!   (saved/restored on Windows by `JitTrampoline`; flushed/invalidated before `extern "C"` calls)
//! - `rax, rcx, rdx`: instruction-local scalar scratch registers
//! - `xmm0..xmm5`: volatile 128-bit SIMD scratch registers (never touches Win64 callee-saved `xmm6..xmm15`)
//! - Stack alignment: `rsp % 16 == 8` inside block bodies (`call checked_entry` from `JitTrampoline`,
//!   preserved across all direct-link `jmp rel32` and inline `JR`/`JALR` tail-jumps):
//!   - `[rsp + 8]`  = `l1_table: *const L1BlockEntry`
//!   - `[rsp + 24]` = `saved_host_mxcsr: u32`
//!   - `[rsp + 28]` = `guest_mxcsr: u32` (`0xFFC0`)

use std::mem::offset_of;

use dynasmrt::x64::X64Relocation;
use dynasmrt::{dynasm, DynamicLabel, DynasmApi, DynasmLabelApi, VecAssembler};
use ps2_common::ps2float::Fcr31Flags;
use ps2_core::ee::{cop0_reg, EeCpuState};
use rustc_hash::FxHashSet;

use crate::cache::{RelativeFaultSite, RelativeLinkSite, L1_CACHE_MASK, NOP5};
use crate::cpu_features::HostCpuFeatures;
use crate::decoder::{analyze_block, BlockTail, DecodedBlock, DecodedInsn, InsnClass};
use crate::helpers::{
    jit_div_signed, jit_div_unsigned, jit_exec_fallback, jit_raise_overflow, jit_slow_read,
    jit_slow_write, jit_smc_hit, SlowReadKind, SlowWriteKind, SLOW_WRITE_CONTINUE_CHECK_SMC,
    SLOW_WRITE_EXIT_BLOCK,
};
use crate::JitFpuMode;

use super::regalloc::{GprRegAlloc, RegAllocSnapshot};

pub(super) const OFF_PC: i32 = offset_of!(EeCpuState, pc) as i32;
pub(super) const OFF_NEXT_PC: i32 = offset_of!(EeCpuState, next_pc) as i32;
pub(super) const OFF_CYCLE_COUNTDOWN: i32 = offset_of!(EeCpuState, cycle_countdown) as i32;
pub(super) const OFF_SA: i32 = offset_of!(EeCpuState, sa) as i32;
pub(super) const OFF_IN_DELAY_SLOT: i32 = offset_of!(EeCpuState, in_delay_slot) as i32;
pub(super) const OFF_FCR31: i32 = offset_of!(EeCpuState, fcr31) as i32;
pub(super) const OFF_FACC: i32 = offset_of!(EeCpuState, facc) as i32;
pub(super) const OFF_FCR0: i32 = offset_of!(EeCpuState, fcr0) as i32;
pub(super) const OFF_HI_LO64: i32 = offset_of!(EeCpuState, hi) as i32;
pub(super) const OFF_HI_HI64: i32 = OFF_HI_LO64 + 8;
pub(super) const OFF_LO_LO64: i32 = offset_of!(EeCpuState, lo) as i32;
pub(super) const OFF_LO_HI64: i32 = OFF_LO_LO64 + 8;
pub(super) const OFF_GPR: i32 = offset_of!(EeCpuState, gpr) as i32;
pub(super) const OFF_FPR: i32 = offset_of!(EeCpuState, fpr) as i32;
pub(super) const OFF_COP0_STATUS: i32 =
    offset_of!(EeCpuState, cop0_regs) as i32 + (cop0_reg::STATUS as i32) * 4;

const FCR31_COND_BIT: i32 = Fcr31Flags::C.bits() as i32;

#[inline(always)]
pub(super) const fn gpr_off(reg: usize) -> i32 {
    OFF_GPR + ((reg & 31) as i32) * 16
}

#[inline(always)]
pub(super) const fn fpr_off(reg: usize) -> i32 {
    OFF_FPR + ((reg & 31) as i32) * 4
}

#[inline(always)]
const fn branch_target(instr_pc: u32, simm16: i32) -> u32 {
    instr_pc
        .wrapping_add(4)
        .wrapping_add((simm16 as u32).wrapping_shl(2))
}

/// Assembled position-independent x86-64 bytes, fastmem fault sites, and patchable direct-link
/// exit sites for one compiled EE basic block.
pub struct EmittedBlock {
    pub code: Vec<u8>,
    pub fault_sites: Vec<RelativeFaultSite>,
    pub link_sites: Vec<RelativeLinkSite>,
}

/// Deferred cold stub emitted at the tail of a compiled block (keeps hot path compact and branch-predicted).
pub(super) enum ColdStub {
    SlowRead {
        label: DynamicLabel,
        done_label: DynamicLabel,
        fault_offset: Option<usize>,
        rt: u8,
        kind: SlowReadKind,
        instr_pc: u32,
        insns_before: u16,
        was_in_delay_slot: bool,
        pre_dirty: RegAllocSnapshot,
        post_live: RegAllocSnapshot,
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
        pre_dirty: RegAllocSnapshot,
        pre_live: RegAllocSnapshot,
    },
    SmcHit {
        label: DynamicLabel,
        kind: SlowWriteKind,
        instr_pc: u32,
        insns_completed: u16,
        was_in_delay_slot: bool,
        dirty_regs: RegAllocSnapshot,
    },
    Overflow {
        label: DynamicLabel,
        instr_pc: u32,
        insns_before: u16,
        was_in_delay_slot: bool,
        dirty_regs: RegAllocSnapshot,
    },
    Cu1Unusable {
        label: DynamicLabel,
        insn: DecodedInsn,
        insns_before: u16,
        was_in_delay_slot: bool,
        dirty_regs: RegAllocSnapshot,
    },
}

pub(super) struct BlockEmitter<'a> {
    pub(super) ops: VecAssembler<X64Relocation>,
    pub(super) exit_committed_label: DynamicLabel,
    budget_bailout_label: DynamicLabel,
    entry_pc: u32,
    pub(super) cold_stubs: Vec<ColdStub>,
    link_sites: Vec<RelativeLinkSite>,
    known_slow_pcs: &'a FxHashSet<u32>,
    pub(super) features: HostCpuFeatures,
    pub(super) fpu_mode: JitFpuMode,
    pub(super) regalloc: GprRegAlloc,
    pub(super) cu1_checked_in_block: bool,
    pub(super) unaccounted_insns: u16,
}

impl<'a> BlockEmitter<'a> {
    fn new(
        block: &DecodedBlock,
        known_slow_pcs: &'a FxHashSet<u32>,
        features: HostCpuFeatures,
        fpu_mode: JitFpuMode,
    ) -> Self {
        let analysis = analyze_block(block);
        let regalloc = GprRegAlloc::from_analysis(&analysis);
        let mut ops = VecAssembler::<X64Relocation>::new(0);
        let exit_committed_label = ops.new_dynamic_label();
        let budget_bailout_label = ops.new_dynamic_label();

        // `checked_entry` (offset 0): verifies `cycle_countdown >= block.max_insns` before
        // executing any body instruction so direct-linked blocks and inline `JR` tail-jumps never
        // overshoot scheduled hardware events or `COP0.Compare`.
        let max_insns = i32::from(block.max_insns);
        dynasm!(ops
            ; .arch x64
            ; cmp DWORD [rbp + OFF_CYCLE_COUNTDOWN], max_insns
            ; jl =>budget_bailout_label
        );

        Self {
            ops,
            exit_committed_label,
            budget_bailout_label,
            entry_pc: block.entry_pc,
            cold_stubs: Vec::with_capacity(8),
            link_sites: Vec::with_capacity(2),
            known_slow_pcs,
            features,
            fpu_mode,
            regalloc,
            cu1_checked_in_block: false,
            unaccounted_insns: 0,
        }
    }

    #[inline]
    pub(super) fn load_gpr64_rax(&mut self, reg: usize) {
        if reg == 0 {
            dynasm!(self.ops ; .arch x64 ; xor eax, eax);
        } else if let Some(h) = self.regalloc.ensure_read(&mut self.ops, reg) {
            dynasm!(self.ops ; .arch x64 ; mov rax, Rq(h));
        } else {
            let off = gpr_off(reg);
            dynasm!(self.ops ; .arch x64 ; mov rax, QWORD [rbp + off]);
        }
    }

    #[inline]
    pub(super) fn load_gpr64_rcx(&mut self, reg: usize) {
        if reg == 0 {
            dynasm!(self.ops ; .arch x64 ; xor ecx, ecx);
        } else if let Some(h) = self.regalloc.ensure_read(&mut self.ops, reg) {
            dynasm!(self.ops ; .arch x64 ; mov rcx, Rq(h));
        } else {
            let off = gpr_off(reg);
            dynasm!(self.ops ; .arch x64 ; mov rcx, QWORD [rbp + off]);
        }
    }

    #[inline]
    pub(super) fn load_gpr64_rdx(&mut self, reg: usize) {
        if reg == 0 {
            dynasm!(self.ops ; .arch x64 ; xor edx, edx);
        } else if let Some(h) = self.regalloc.ensure_read(&mut self.ops, reg) {
            dynasm!(self.ops ; .arch x64 ; mov rdx, Rq(h));
        } else {
            let off = gpr_off(reg);
            dynasm!(self.ops ; .arch x64 ; mov rdx, QWORD [rbp + off]);
        }
    }

    #[inline]
    pub(super) fn load_gpr32_eax(&mut self, reg: usize) {
        if reg == 0 {
            dynasm!(self.ops ; .arch x64 ; xor eax, eax);
        } else if let Some(h) = self.regalloc.ensure_read(&mut self.ops, reg) {
            dynasm!(self.ops ; .arch x64 ; mov eax, Rd(h));
        } else {
            let off = gpr_off(reg);
            dynasm!(self.ops ; .arch x64 ; mov eax, DWORD [rbp + off]);
        }
    }

    #[inline]
    pub(super) fn load_gpr32_ecx(&mut self, reg: usize) {
        if reg == 0 {
            dynasm!(self.ops ; .arch x64 ; xor ecx, ecx);
        } else if let Some(h) = self.regalloc.ensure_read(&mut self.ops, reg) {
            dynasm!(self.ops ; .arch x64 ; mov ecx, Rd(h));
        } else {
            let off = gpr_off(reg);
            dynasm!(self.ops ; .arch x64 ; mov ecx, DWORD [rbp + off]);
        }
    }

    #[inline]
    pub(super) fn store_gpr64_from_rax(&mut self, reg: usize) {
        if reg == 0 {
            return;
        }
        if let Some(h) = self.regalloc.prepare_write(reg) {
            dynasm!(self.ops ; .arch x64 ; mov Rq(h), rax);
        } else {
            let off = gpr_off(reg);
            dynasm!(self.ops ; .arch x64 ; mov QWORD [rbp + off], rax);
        }
    }

    #[inline]
    pub(super) fn store_gpr_sext32_from_eax(&mut self, reg: usize) {
        if reg == 0 {
            return;
        }
        if let Some(h) = self.regalloc.prepare_write(reg) {
            dynasm!(self.ops ; .arch x64 ; movsxd Rq(h), eax);
        } else {
            let off = gpr_off(reg);
            dynasm!(self.ops
                ; .arch x64
                ; movsxd rax, eax
                ; mov QWORD [rbp + off], rax
            );
        }
    }

    #[inline]
    pub(super) fn prepare_vec128_read(&mut self, reg: usize) {
        self.regalloc.flush_gpr(&mut self.ops, reg);
    }

    #[inline]
    pub(super) fn finish_vec128_write(&mut self, reg: usize) {
        self.regalloc.invalidate_gpr(reg);
    }

    #[inline]
    pub(super) fn flush_and_invalidate_all_gprs(&mut self) {
        self.regalloc.flush_and_invalidate_all(&mut self.ops);
    }

    /// Call an `extern "C"` function at `fn_addr` with caller-prepared ABI argument registers,
    /// maintaining 16-byte stack alignment and temporarily restoring host `MXCSR` when in
    /// [`JitFpuMode::FastHostClamp`] so RTZ/FTZ/DAZ never leaks into Rust code.
    pub(super) fn emit_call_c_raw(&mut self, fn_addr: usize) {
        let restore_mxcsr = matches!(self.fpu_mode, JitFpuMode::FastHostClamp);
        #[cfg(windows)]
        {
            dynasm!(self.ops
                ; .arch x64
                ; mov rax, QWORD fn_addr as i64
                ; sub rsp, 40
            );
            if restore_mxcsr {
                dynasm!(self.ops ; .arch x64 ; ldmxcsr DWORD [rsp + 64]);
            }
            dynasm!(self.ops ; .arch x64 ; call rax);
            if restore_mxcsr {
                dynasm!(self.ops ; .arch x64 ; ldmxcsr DWORD [rsp + 68]);
            }
            dynasm!(self.ops ; .arch x64 ; add rsp, 40);
        }
        #[cfg(not(windows))]
        {
            dynasm!(self.ops
                ; .arch x64
                ; mov rax, QWORD fn_addr as i64
                ; sub rsp, 8
            );
            if restore_mxcsr {
                dynasm!(self.ops ; .arch x64 ; ldmxcsr DWORD [rsp + 32]);
            }
            dynasm!(self.ops ; .arch x64 ; call rax);
            if restore_mxcsr {
                dynasm!(self.ops ; .arch x64 ; ldmxcsr DWORD [rsp + 36]);
            }
            dynasm!(self.ops ; .arch x64 ; add rsp, 8);
        }
    }

    /// Invoke an `extern "C"` helper taking `(rbp, r12, r8, r9)` (4 args) where the caller has
    /// already placed `arg2` in `r8` and `arg3` in `r9`. Clobbers volatile registers; return value
    /// lands in `rax`.
    pub(super) fn emit_call_c4(&mut self, fn_addr: usize) {
        #[cfg(windows)]
        dynasm!(self.ops
            ; .arch x64
            ; mov rcx, rbp
            ; mov rdx, r12
            // r8 and r9 already hold arg2 and arg3 on Win64!
        );
        #[cfg(not(windows))]
        dynasm!(self.ops
            ; .arch x64
            ; mov rdi, rbp
            ; mov rsi, r12
            ; mov rdx, r8
            ; mov rcx, r9
        );
        self.emit_call_c_raw(fn_addr);
    }

    /// Emit `pc_and_after` into `r9` where `default_after` is `instr_pc + 4` normally or `r15d`
    /// when executing inside a fused delay slot.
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

    /// Emit a fallback call to [`jit_exec_fallback`]. Flushes and invalidates all allocated GPRs
    /// first and always resets `self.unaccounted_insns = 0` because the helper deducts
    /// `insns_before + 1` itself.
    pub(super) fn emit_fallback(
        &mut self,
        insn: DecodedInsn,
        was_in_delay_slot: bool,
        force_exit: bool,
    ) {
        self.flush_and_invalidate_all_gprs();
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

    /// Emit a patchable 5-byte `NOP5` direct-link exit slot immediately preceding its unlinked
    /// lazy-link epilogue (`OFF_PC = target_pc`, `r15d = self.entry_pc`, `eax = 2`, `ret`).
    ///
    /// Expects all dirty allocated GPRs to already be flushed and `cycle_countdown` already updated.
    fn emit_direct_link_exit(&mut self, target_pc: u32) {
        let patch_offset = self.ops.offset().0;
        let next_pc = target_pc.wrapping_add(4);
        let src_pc = self.entry_pc;
        dynasm!(self.ops
            ; .arch x64
            ; .bytes NOP5
            ; mov DWORD [rbp + OFF_PC], target_pc as i32
            ; mov DWORD [rbp + OFF_NEXT_PC], next_pc as i32
            ; mov BYTE [rbp + OFF_IN_DELAY_SLOT], 0
            ; mov r15d, src_pc as i32
            ; mov eax, 2
            ; ret
        );
        self.link_sites.push(RelativeLinkSite {
            patch_offset,
            target_pc,
        });
    }

    /// Emit inline L1 table tail-jump dispatch for `JR`/`JALR` (target PC in `r15d`).
    ///
    /// Guardrail #2: rejects any unaligned `r15d` (`test r15b, 3`) and compares the full 32-bit
    /// `r15d` against the L1 tag (where empty slots hold `0xFFFF_FFFF`) so unaligned `AdEL` targets
    /// and HLE sentinels always miss cleanly while keeping stack alignment identical across `jmp`.
    fn emit_indirect_l1_exit(&mut self) {
        let miss = self.ops.new_dynamic_label();
        let l1_mask = L1_CACHE_MASK as i32;
        dynasm!(self.ops
            ; .arch x64
            ; test r15b, 3
            ; jnz =>miss
            ; mov ecx, r15d
            ; shr ecx, 2
            ; and ecx, l1_mask
            ; shl ecx, 4
            ; mov rdx, QWORD [rsp + 8]
            ; cmp DWORD [rdx + rcx], r15d
            ; jne =>miss
            ; jmp QWORD [rdx + rcx + 8]
            ; =>miss
            ; mov DWORD [rbp + OFF_PC], r15d
            ; lea eax, [r15 + 4]
            ; mov DWORD [rbp + OFF_NEXT_PC], eax
            ; mov BYTE [rbp + OFF_IN_DELAY_SLOT], 0
            ; xor eax, eax
            ; ret
        );
    }

    pub(super) fn emit_fastmem_load(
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
        if rs != 0 {
            if let Some(hs) = self.regalloc.ensure_read(&mut self.ops, rs) {
                if simm16 != 0 {
                    dynasm!(self.ops ; .arch x64 ; lea ecx, [Rq(hs) + simm16]);
                } else {
                    dynasm!(self.ops ; .arch x64 ; mov ecx, Rd(hs));
                }
            } else {
                let off = gpr_off(rs);
                dynasm!(self.ops ; .arch x64 ; mov ecx, DWORD [rbp + off]);
                if simm16 != 0 {
                    dynasm!(self.ops ; .arch x64 ; add ecx, simm16);
                }
            }
        } else {
            dynasm!(self.ops ; .arch x64 ; mov ecx, simm16);
        }

        // Snapshot dirty registers BEFORE `rt` is updated so cold stubs flush exact pre-load state.
        let pre_dirty = self.regalloc.snapshot_dirty();

        let fault_offset = if self.known_slow_pcs.contains(&insn.pc) {
            if matches!(kind, SlowReadKind::Lq) {
                dynasm!(self.ops ; .arch x64 ; and ecx, -16);
            }
            dynasm!(self.ops ; .arch x64 ; jmp =>slow_label);
            // Advance regalloc state to match what `=>done_label` expects after `post_live` reload.
            match kind {
                SlowReadKind::Lq => self.finish_vec128_write(rt),
                SlowReadKind::Fpr => {}
                _ => {
                    let _ = self.regalloc.prepare_write(rt);
                }
            }
            dynasm!(self.ops ; .arch x64 ; =>done_label);
            None
        } else {
            let align_mask: i8 = match kind {
                SlowReadKind::Lh | SlowReadKind::Lhu => 1,
                SlowReadKind::Lw | SlowReadKind::Lwu | SlowReadKind::Fpr => 3,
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

            let direct_ht = if matches!(kind, SlowReadKind::Lq | SlowReadKind::Fpr) || rt == 0 {
                None
            } else {
                self.regalloc.assigned_host(rt)
            };

            let fault_offset = self.ops.offset().0;
            if let Some(ht) = direct_ht {
                match kind {
                    SlowReadKind::Lb => {
                        dynasm!(self.ops ; .arch x64 ; movsx Rq(ht), BYTE [r13 + rcx])
                    }
                    SlowReadKind::Lbu => {
                        dynasm!(self.ops ; .arch x64 ; movzx Rd(ht), BYTE [r13 + rcx])
                    }
                    SlowReadKind::Lh => {
                        dynasm!(self.ops ; .arch x64 ; movsx Rq(ht), WORD [r13 + rcx])
                    }
                    SlowReadKind::Lhu => {
                        dynasm!(self.ops ; .arch x64 ; movzx Rd(ht), WORD [r13 + rcx])
                    }
                    SlowReadKind::Lw => {
                        dynasm!(self.ops ; .arch x64 ; movsxd Rq(ht), DWORD [r13 + rcx])
                    }
                    SlowReadKind::Lwu => {
                        dynasm!(self.ops ; .arch x64 ; mov Rd(ht), DWORD [r13 + rcx])
                    }
                    SlowReadKind::Ld => {
                        dynasm!(self.ops ; .arch x64 ; mov Rq(ht), QWORD [r13 + rcx])
                    }
                    SlowReadKind::Lq | SlowReadKind::Fpr => unreachable!(),
                }
                let _ = self.regalloc.prepare_write(rt);
            } else {
                match kind {
                    SlowReadKind::Lb => dynasm!(self.ops ; .arch x64 ; movsx rax, BYTE [r13 + rcx]),
                    SlowReadKind::Lbu => {
                        dynasm!(self.ops ; .arch x64 ; movzx eax, BYTE [r13 + rcx])
                    }
                    SlowReadKind::Lh => dynasm!(self.ops ; .arch x64 ; movsx rax, WORD [r13 + rcx]),
                    SlowReadKind::Lhu => {
                        dynasm!(self.ops ; .arch x64 ; movzx eax, WORD [r13 + rcx])
                    }
                    SlowReadKind::Lw => {
                        dynasm!(self.ops ; .arch x64 ; movsxd rax, DWORD [r13 + rcx])
                    }
                    SlowReadKind::Lwu | SlowReadKind::Fpr => {
                        dynasm!(self.ops ; .arch x64 ; mov eax, DWORD [r13 + rcx])
                    }
                    SlowReadKind::Ld => dynasm!(self.ops ; .arch x64 ; mov rax, QWORD [r13 + rcx]),
                    SlowReadKind::Lq => dynasm!(self.ops ; .arch x64 ; movdqu xmm0, [r13 + rcx]),
                }

                match kind {
                    SlowReadKind::Fpr => {
                        let off = fpr_off(rt);
                        dynasm!(self.ops ; .arch x64 ; mov DWORD [rbp + off], eax);
                    }
                    SlowReadKind::Lq => {
                        if rt != 0 {
                            let off = gpr_off(rt);
                            dynasm!(self.ops ; .arch x64 ; movdqu [rbp + off], xmm0);
                            self.finish_vec128_write(rt);
                        }
                    }
                    _ => {
                        if rt != 0 {
                            let off = gpr_off(rt);
                            dynasm!(self.ops ; .arch x64 ; mov QWORD [rbp + off], rax);
                        }
                    }
                }
            }
            dynasm!(self.ops ; .arch x64 ; =>done_label);
            Some(fault_offset)
        };

        // Guardrail #1: `post_live` includes `rt` if allocated as a scalar GPR so a non-exiting
        // slow load reloads the newly written `[rbp + gpr_off(rt)]` directly into `rt`'s host reg.
        let post_live = self.regalloc.snapshot_live();

        self.cold_stubs.push(ColdStub::SlowRead {
            label: slow_label,
            done_label,
            fault_offset,
            rt: rt as u8,
            kind,
            instr_pc: insn.pc,
            insns_before: self.unaccounted_insns,
            was_in_delay_slot,
            pre_dirty,
            post_live,
        });
        self.unaccounted_insns += 1;
    }

    pub(super) fn emit_fastmem_store(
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

        // For 128-bit `SQ`, flush `rt` first so `[rbp + gpr_off(rt)]` holds coherent 128-bit data.
        if matches!(kind, SlowWriteKind::Sq) {
            self.prepare_vec128_read(rt);
        }

        // Effective 32-bit virtual address zero-extended into callee-saved `rbx` (`ebx`).
        if rs != 0 {
            if let Some(hs) = self.regalloc.ensure_read(&mut self.ops, rs) {
                if simm16 != 0 {
                    dynasm!(self.ops ; .arch x64 ; lea ebx, [Rq(hs) + simm16]);
                } else {
                    dynasm!(self.ops ; .arch x64 ; mov ebx, Rd(hs));
                }
            } else {
                let off = gpr_off(rs);
                dynasm!(self.ops ; .arch x64 ; mov ebx, DWORD [rbp + off]);
                if simm16 != 0 {
                    dynasm!(self.ops ; .arch x64 ; add ebx, simm16);
                }
            }
        } else {
            dynasm!(self.ops ; .arch x64 ; mov ebx, simm16);
        }

        let pre_dirty = self.regalloc.snapshot_dirty();

        let fault_offset = if self.known_slow_pcs.contains(&insn.pc) {
            if matches!(kind, SlowWriteKind::Sq) {
                dynasm!(self.ops ; .arch x64 ; and ebx, -16);
            }
            dynasm!(self.ops ; .arch x64 ; jmp =>slow_label);
            None
        } else {
            let align_mask: i8 = match kind {
                SlowWriteKind::Sh => 1,
                SlowWriteKind::Sw | SlowWriteKind::Fpr => 3,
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

            // Fast direct store from allocated host GPR for `Sw`/`Sd` (zero `eax`/`rax` bounce).
            let direct_ht = if matches!(kind, SlowWriteKind::Sw | SlowWriteKind::Sd) && rt != 0 {
                self.regalloc.ensure_read(&mut self.ops, rt)
            } else {
                None
            };

            if let Some(ht) = direct_ht {
                let fault_offset = self.ops.offset().0;
                match kind {
                    SlowWriteKind::Sw => {
                        dynasm!(self.ops ; .arch x64 ; mov DWORD [r13 + rbx], Rd(ht))
                    }
                    SlowWriteKind::Sd => {
                        dynasm!(self.ops ; .arch x64 ; mov QWORD [r13 + rbx], Rq(ht))
                    }
                    _ => unreachable!(),
                }
                Some(fault_offset)
            } else {
                // Preload store payload BEFORE the faulting fastmem store instruction.
                // Note: `load_gpr*{rt}` may lazily mark an allocated `rt` as `loaded` in `regalloc`;
                // capturing `post_live` AFTER this branch ensures `SlowWrite` reloads `rt` too before
                // rejoining `=>smc_check_label` / `=>done_label`.
                match kind {
                    SlowWriteKind::Sb | SlowWriteKind::Sh | SlowWriteKind::Sw => {
                        self.load_gpr32_eax(rt)
                    }
                    SlowWriteKind::Sd => self.load_gpr64_rax(rt),
                    SlowWriteKind::Fpr => {
                        let off = fpr_off(rt);
                        dynasm!(self.ops ; .arch x64 ; mov eax, DWORD [rbp + off]);
                    }
                    SlowWriteKind::Sq => {
                        if rt == 0 {
                            dynasm!(self.ops ; .arch x64 ; pxor xmm0, xmm0);
                        } else {
                            let off = gpr_off(rt);
                            dynasm!(self.ops ; .arch x64 ; movdqu xmm0, [rbp + off]);
                        }
                    }
                }

                // Execute fastmem store FIRST so MMIO/BIOS-ROM/unmapped writes trap before SMC bitmap.
                let fault_offset = self.ops.offset().0;
                match kind {
                    SlowWriteKind::Sb => dynasm!(self.ops ; .arch x64 ; mov BYTE [r13 + rbx], al),
                    SlowWriteKind::Sh => dynasm!(self.ops ; .arch x64 ; mov WORD [r13 + rbx], ax),
                    SlowWriteKind::Sw | SlowWriteKind::Fpr => {
                        dynasm!(self.ops ; .arch x64 ; mov DWORD [r13 + rbx], eax)
                    }
                    SlowWriteKind::Sd => dynasm!(self.ops ; .arch x64 ; mov QWORD [r13 + rbx], rax),
                    SlowWriteKind::Sq => dynasm!(self.ops ; .arch x64 ; movdqu [r13 + rbx], xmm0),
                }
                Some(fault_offset)
            }
        };

        // Snapshot all `loaded` GPRs AFTER `load_gpr*{rt}` so `SlowWrite` restores exact fast-path
        // regalloc live state (including `rt` if its first use in this block was the fast store).
        let post_live = self.regalloc.snapshot_live();

        // Inline 256-byte `code_page_bitmap` check (skips Scratchpad via bit 30, indexes `[u64; 2048]`).
        let smc_shift = ps2_common::SMC_GRANULE_SHIFT as i8;
        dynasm!(self.ops
            ; .arch x64
            ; =>smc_check_label
            ; test ebx, 0x4000_0000
            ; jnz =>done_label
            ; mov eax, ebx
            ; and eax, 0x01FF_FFFF
            ; shr eax, smc_shift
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
            pre_dirty,
            pre_live: post_live,
        });
        self.cold_stubs.push(ColdStub::SmcHit {
            label: smc_hit_label,
            kind,
            instr_pc: insn.pc,
            insns_completed: insns_before + 1,
            was_in_delay_slot,
            dirty_regs: pre_dirty,
        });
        self.unaccounted_insns += 1;
    }

    fn emit_linear_insn(&mut self, insn: DecodedInsn, was_in_delay_slot: bool) {
        if insn.raw == 0 {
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
                // SLL / SRL / SRA
                0x00 | 0x02 | 0x03 => {
                    if rd != 0 {
                        self.load_gpr32_eax(rt);
                        if shamt != 0 {
                            match funct {
                                0x00 => dynasm!(self.ops ; .arch x64 ; shl eax, shamt),
                                0x02 => dynasm!(self.ops ; .arch x64 ; shr eax, shamt),
                                0x03 => dynasm!(self.ops ; .arch x64 ; sar eax, shamt),
                                _ => unreachable!(),
                            }
                        }
                        self.store_gpr_sext32_from_eax(rd);
                    }
                    self.unaccounted_insns += 1;
                }
                // SLLV / SRLV / SRAV
                0x04 | 0x06 | 0x07 => {
                    if rd != 0 {
                        self.load_gpr32_eax(rt);
                        self.load_gpr32_ecx(rs);
                        match funct {
                            0x04 => dynasm!(self.ops ; .arch x64 ; shl eax, cl),
                            0x06 => dynasm!(self.ops ; .arch x64 ; shr eax, cl),
                            0x07 => dynasm!(self.ops ; .arch x64 ; sar eax, cl),
                            _ => unreachable!(),
                        }
                        self.store_gpr_sext32_from_eax(rd);
                    }
                    self.unaccounted_insns += 1;
                }
                // MOVZ / MOVN (branchless `cmov` — 100% regalloc-safe!)
                0x0A | 0x0B => {
                    if rd != 0 {
                        self.load_gpr64_rax(rd);
                        self.load_gpr64_rcx(rs);
                        self.load_gpr64_rdx(rt);
                        dynasm!(self.ops ; .arch x64 ; test rdx, rdx);
                        if funct == 0x0A {
                            dynasm!(self.ops ; .arch x64 ; cmovz rax, rcx);
                        } else {
                            dynasm!(self.ops ; .arch x64 ; cmovnz rax, rcx);
                        }
                        self.store_gpr64_from_rax(rd);
                    }
                    self.unaccounted_insns += 1;
                }
                // SYNC
                0x0F => {
                    self.unaccounted_insns += 1;
                }
                // MFHI / MFLO
                0x10 | 0x12 => {
                    if rd != 0 {
                        let off = if funct == 0x10 {
                            OFF_HI_LO64
                        } else {
                            OFF_LO_LO64
                        };
                        dynasm!(self.ops ; .arch x64 ; mov rax, QWORD [rbp + off]);
                        self.store_gpr64_from_rax(rd);
                    }
                    self.unaccounted_insns += 1;
                }
                // MTHI / MTLO
                0x11 | 0x13 => {
                    let off = if funct == 0x11 {
                        OFF_HI_LO64
                    } else {
                        OFF_LO_LO64
                    };
                    self.load_gpr64_rax(rs);
                    dynasm!(self.ops ; .arch x64 ; mov QWORD [rbp + off], rax);
                    self.unaccounted_insns += 1;
                }
                // DSLLV / DSRLV / DSRAV
                0x14 | 0x16 | 0x17 => {
                    if rd != 0 {
                        self.load_gpr64_rax(rt);
                        self.load_gpr32_ecx(rs);
                        match funct {
                            0x14 => dynasm!(self.ops ; .arch x64 ; shl rax, cl),
                            0x16 => dynasm!(self.ops ; .arch x64 ; shr rax, cl),
                            0x17 => dynasm!(self.ops ; .arch x64 ; sar rax, cl),
                            _ => unreachable!(),
                        }
                        self.store_gpr64_from_rax(rd);
                    }
                    self.unaccounted_insns += 1;
                }
                // MULT / MULTU
                0x18 | 0x19 => {
                    self.load_gpr32_eax(rs);
                    self.load_gpr32_ecx(rt);
                    if funct == 0x18 {
                        dynasm!(self.ops ; .arch x64 ; movsxd rax, eax ; movsxd rcx, ecx);
                    }
                    dynasm!(self.ops
                        ; .arch x64
                        ; imul rax, rcx
                        ; movsxd rdx, eax
                        ; mov QWORD [rbp + OFF_LO_LO64], rdx
                        ; sar rax, 32
                        ; mov QWORD [rbp + OFF_HI_LO64], rax
                        ; mov rax, rdx
                    );
                    self.store_gpr64_from_rax(rd);
                    self.unaccounted_insns += 1;
                }
                // DIV / DIVU
                0x1A | 0x1B => {
                    let helper = if funct == 0x1A {
                        jit_div_signed as *const () as usize
                    } else {
                        jit_div_unsigned as *const () as usize
                    };
                    self.load_gpr32_eax(rs);
                    self.load_gpr32_ecx(rt);
                    self.flush_and_invalidate_all_gprs();
                    #[cfg(windows)]
                    dynasm!(self.ops
                        ; .arch x64
                        ; mov r8d, ecx
                        ; mov edx, eax
                        ; mov rcx, rbp
                    );
                    #[cfg(not(windows))]
                    dynasm!(self.ops
                        ; .arch x64
                        ; mov edx, ecx
                        ; mov esi, eax
                        ; mov rdi, rbp
                    );
                    self.emit_call_c_raw(helper);
                    self.unaccounted_insns += 1;
                }
                // ADD / SUB (32-bit signed overflow trapping)
                0x20 | 0x22 => {
                    let ov_label = self.ops.new_dynamic_label();
                    self.load_gpr32_eax(rs);
                    self.load_gpr32_ecx(rt);
                    let dirty_regs = self.regalloc.snapshot_dirty();
                    if funct == 0x20 {
                        dynasm!(self.ops ; .arch x64 ; add eax, ecx ; jo =>ov_label);
                    } else {
                        dynasm!(self.ops ; .arch x64 ; sub eax, ecx ; jo =>ov_label);
                    }
                    self.store_gpr_sext32_from_eax(rd);
                    self.cold_stubs.push(ColdStub::Overflow {
                        label: ov_label,
                        instr_pc: insn.pc,
                        insns_before: self.unaccounted_insns,
                        was_in_delay_slot,
                        dirty_regs,
                    });
                    self.unaccounted_insns += 1;
                }
                // ADDU / SUBU
                0x21 | 0x23 => {
                    if rd != 0 {
                        self.load_gpr32_eax(rs);
                        self.load_gpr32_ecx(rt);
                        if funct == 0x21 {
                            dynasm!(self.ops ; .arch x64 ; add eax, ecx);
                        } else {
                            dynasm!(self.ops ; .arch x64 ; sub eax, ecx);
                        }
                        self.store_gpr_sext32_from_eax(rd);
                    }
                    self.unaccounted_insns += 1;
                }
                // AND / OR / XOR / NOR
                0x24..=0x27 => {
                    if rd != 0 {
                        self.load_gpr64_rax(rs);
                        self.load_gpr64_rcx(rt);
                        match funct {
                            0x24 => dynasm!(self.ops ; .arch x64 ; and rax, rcx),
                            0x25 => dynasm!(self.ops ; .arch x64 ; or rax, rcx),
                            0x26 => dynasm!(self.ops ; .arch x64 ; xor rax, rcx),
                            0x27 => dynasm!(self.ops ; .arch x64 ; or rax, rcx ; not rax),
                            _ => unreachable!(),
                        }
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
                // SLT / SLTU
                0x2A | 0x2B => {
                    if rd != 0 {
                        self.load_gpr64_rax(rs);
                        self.load_gpr64_rcx(rt);
                        dynasm!(self.ops ; .arch x64 ; cmp rax, rcx);
                        if funct == 0x2A {
                            dynasm!(self.ops ; .arch x64 ; setl al ; movzx eax, al);
                        } else {
                            dynasm!(self.ops ; .arch x64 ; setb al ; movzx eax, al);
                        }
                        self.store_gpr64_from_rax(rd);
                    }
                    self.unaccounted_insns += 1;
                }
                // DADD / DSUB (64-bit signed overflow trapping)
                0x2C | 0x2E => {
                    let ov_label = self.ops.new_dynamic_label();
                    self.load_gpr64_rax(rs);
                    self.load_gpr64_rcx(rt);
                    let dirty_regs = self.regalloc.snapshot_dirty();
                    if funct == 0x2C {
                        dynasm!(self.ops ; .arch x64 ; add rax, rcx ; jo =>ov_label);
                    } else {
                        dynasm!(self.ops ; .arch x64 ; sub rax, rcx ; jo =>ov_label);
                    }
                    self.store_gpr64_from_rax(rd);
                    self.cold_stubs.push(ColdStub::Overflow {
                        label: ov_label,
                        instr_pc: insn.pc,
                        insns_before: self.unaccounted_insns,
                        was_in_delay_slot,
                        dirty_regs,
                    });
                    self.unaccounted_insns += 1;
                }
                // DADDU / DSUBU
                0x2D | 0x2F => {
                    if rd != 0 {
                        self.load_gpr64_rax(rs);
                        self.load_gpr64_rcx(rt);
                        if funct == 0x2D {
                            dynasm!(self.ops ; .arch x64 ; add rax, rcx);
                        } else {
                            dynasm!(self.ops ; .arch x64 ; sub rax, rcx);
                        }
                        self.store_gpr64_from_rax(rd);
                    }
                    self.unaccounted_insns += 1;
                }
                // DSLL / DSRL / DSRA / DSLL32 / DSRL32 / DSRA32
                0x38 | 0x3A | 0x3B | 0x3C | 0x3E | 0x3F => {
                    if rd != 0 {
                        let s = if funct >= 0x3C { shamt + 32 } else { shamt };
                        self.load_gpr64_rax(rt);
                        if s != 0 {
                            match funct {
                                0x38 | 0x3C => dynasm!(self.ops ; .arch x64 ; shl rax, s),
                                0x3A | 0x3E => dynasm!(self.ops ; .arch x64 ; shr rax, s),
                                0x3B | 0x3F => dynasm!(self.ops ; .arch x64 ; sar rax, s),
                                _ => unreachable!(),
                            }
                        }
                        self.store_gpr64_from_rax(rd);
                    }
                    self.unaccounted_insns += 1;
                }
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

            // ADDI
            0x08 => {
                let ov_label = self.ops.new_dynamic_label();
                self.load_gpr32_eax(rs);
                let dirty_regs = self.regalloc.snapshot_dirty();
                dynasm!(self.ops ; .arch x64 ; add eax, simm16 ; jo =>ov_label);
                self.store_gpr_sext32_from_eax(rt);
                self.cold_stubs.push(ColdStub::Overflow {
                    label: ov_label,
                    instr_pc: insn.pc,
                    insns_before: self.unaccounted_insns,
                    was_in_delay_slot,
                    dirty_regs,
                });
                self.unaccounted_insns += 1;
            }
            // ADDIU (in-place register fast path when `rs == rt` and allocated!)
            0x09 => {
                if rt != 0 {
                    if rs == rt {
                        if let Some(h) = self.regalloc.ensure_read(&mut self.ops, rs) {
                            let _ = self.regalloc.prepare_write(rt);
                            if simm16 != 0 {
                                dynasm!(self.ops
                                    ; .arch x64
                                    ; add Rd(h), simm16
                                    ; movsxd Rq(h), Rd(h)
                                );
                            } else {
                                dynasm!(self.ops ; .arch x64 ; movsxd Rq(h), Rd(h));
                            }
                            self.unaccounted_insns += 1;
                            return;
                        }
                    }
                    self.load_gpr32_eax(rs);
                    if simm16 != 0 {
                        dynasm!(self.ops ; .arch x64 ; add eax, simm16);
                    }
                    self.store_gpr_sext32_from_eax(rt);
                }
                self.unaccounted_insns += 1;
            }
            // SLTI / SLTIU
            0x0A | 0x0B => {
                if rt != 0 {
                    self.load_gpr64_rax(rs);
                    dynasm!(self.ops ; .arch x64 ; cmp rax, simm16);
                    if opcode == 0x0A {
                        dynasm!(self.ops ; .arch x64 ; setl al ; movzx eax, al);
                    } else {
                        dynasm!(self.ops ; .arch x64 ; setb al ; movzx eax, al);
                    }
                    self.store_gpr64_from_rax(rt);
                }
                self.unaccounted_insns += 1;
            }
            // ANDI / ORI / XORI
            0x0C..=0x0E => {
                if rt != 0 {
                    let zimm = i32::from(imm16);
                    self.load_gpr64_rax(rs);
                    match opcode {
                        0x0C => dynasm!(self.ops ; .arch x64 ; and rax, zimm),
                        0x0D if zimm != 0 => dynasm!(self.ops ; .arch x64 ; or rax, zimm),
                        0x0E if zimm != 0 => dynasm!(self.ops ; .arch x64 ; xor rax, zimm),
                        _ => {}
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
            // COP1 linear (0x11)
            0x11 => self.emit_cop1(insn, was_in_delay_slot),
            // DADDI
            0x18 => {
                let ov_label = self.ops.new_dynamic_label();
                self.load_gpr64_rax(rs);
                let dirty_regs = self.regalloc.snapshot_dirty();
                dynasm!(self.ops ; .arch x64 ; add rax, simm16 ; jo =>ov_label);
                self.store_gpr64_from_rax(rt);
                self.cold_stubs.push(ColdStub::Overflow {
                    label: ov_label,
                    instr_pc: insn.pc,
                    insns_before: self.unaccounted_insns,
                    was_in_delay_slot,
                    dirty_regs,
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
            // MMI (0x1C)
            0x1C => self.emit_mmi(insn, was_in_delay_slot),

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
            0x31 => self.emit_lwc1(insn, rs, rt, simm16, was_in_delay_slot),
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
            0x39 => self.emit_swc1(insn, rs, rt, simm16, was_in_delay_slot),
            0x3F => {
                self.emit_fastmem_store(insn, rs, rt, simm16, SlowWriteKind::Sd, was_in_delay_slot)
            }

            // PREF
            0x33 => {
                self.unaccounted_insns += 1;
            }

            // Unaligned loads/stores (LDL/LDR/LWL/LWR/SWL/SDL/SDR/SWR) & rare fallbacks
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

        enum ExitKind {
            Indirect,
            StaticSingle(u32),
            StaticCond { taken: u32, fallthrough: u32 },
        }

        let mut nullified_label: Option<DynamicLabel> = None;
        let exit_kind: ExitKind;

        if !is_likely {
            match opcode {
                // SPECIAL JR / JALR
                0x00 => {
                    // Read `rs` into `r15d` BEFORE writing `rd` (handles `jalr $t0, $t0`).
                    self.load_gpr32_eax(rs);
                    dynasm!(self.ops ; .arch x64 ; mov r15d, eax);
                    if funct == 0x09 && rd != 0 {
                        dynasm!(self.ops ; .arch x64 ; mov eax, fallthrough_pc as i32);
                        self.store_gpr_sext32_from_eax(rd);
                    }
                    exit_kind = ExitKind::Indirect;
                }
                // J / JAL
                0x02 | 0x03 => {
                    dynasm!(self.ops ; .arch x64 ; mov r15d, j_target as i32);
                    if opcode == 0x03 {
                        dynasm!(self.ops ; .arch x64 ; mov eax, fallthrough_pc as i32);
                        self.store_gpr_sext32_from_eax(31);
                    }
                    exit_kind = ExitKind::StaticSingle(j_target);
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
                    exit_kind = if b_target == fallthrough_pc {
                        ExitKind::StaticSingle(b_target)
                    } else {
                        ExitKind::StaticCond {
                            taken: b_target,
                            fallthrough: fallthrough_pc,
                        }
                    };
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
                    exit_kind = if b_target == fallthrough_pc {
                        ExitKind::StaticSingle(b_target)
                    } else {
                        ExitKind::StaticCond {
                            taken: b_target,
                            fallthrough: fallthrough_pc,
                        }
                    };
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
                        dynasm!(self.ops ; .arch x64 ; cmovs r15d, edx);
                    } else {
                        dynasm!(self.ops ; .arch x64 ; cmovns r15d, edx);
                    }
                    if rt >= 0x10 {
                        dynasm!(self.ops ; .arch x64 ; mov eax, fallthrough_pc as i32);
                        self.store_gpr_sext32_from_eax(31);
                    }
                    exit_kind = if b_target == fallthrough_pc {
                        ExitKind::StaticSingle(b_target)
                    } else {
                        ExitKind::StaticCond {
                            taken: b_target,
                            fallthrough: fallthrough_pc,
                        }
                    };
                }
                // COP1 BC1F (rt=0) / BC1T (rt=1)
                0x11 => {
                    self.ensure_cu1_usable(branch, false);
                    dynasm!(self.ops
                        ; .arch x64
                        ; mov r15d, fallthrough_pc as i32
                        ; mov edx, b_target as i32
                        ; test DWORD [rbp + OFF_FCR31], FCR31_COND_BIT
                    );
                    if rt == 0 {
                        dynasm!(self.ops ; .arch x64 ; cmovz r15d, edx);
                    } else {
                        dynasm!(self.ops ; .arch x64 ; cmovnz r15d, edx);
                    }
                    exit_kind = if b_target == fallthrough_pc {
                        ExitKind::StaticSingle(b_target)
                    } else {
                        ExitKind::StaticCond {
                            taken: b_target,
                            fallthrough: fallthrough_pc,
                        }
                    };
                }
                _ => unreachable!("non-branch opcode in emit_branch_with_delay_slot"),
            }
        } else {
            // Branch Likely: evaluate condition and flush dirty allocated GPRs BEFORE jumping to
            // `=>nl` so both taken and nullified paths share clean, identical memory state!
            let nl = self.ops.new_dynamic_label();
            nullified_label = Some(nl);
            match opcode {
                // BEQL / BNEL
                0x14 | 0x15 => {
                    self.load_gpr64_rax(rs);
                    self.load_gpr64_rcx(rt);
                    self.regalloc.flush_all_dirty(&mut self.ops);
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
                    self.regalloc.flush_all_dirty(&mut self.ops);
                    dynasm!(self.ops ; .arch x64 ; cmp rax, 0);
                    if opcode == 0x16 {
                        dynasm!(self.ops ; .arch x64 ; jg =>nl);
                    } else {
                        dynasm!(self.ops ; .arch x64 ; jle =>nl);
                    }
                }
                // REGIMM: BLTZL (0x02), BGEZL (0x03), BLTZALL (0x12), BGEZALL (0x13)
                0x01 => {
                    // Read `rs` BEFORE unconditionally writing `$ra` for `*ALL`.
                    self.load_gpr64_rcx(rs);
                    if rt >= 0x10 {
                        dynasm!(self.ops ; .arch x64 ; mov eax, fallthrough_pc as i32);
                        self.store_gpr_sext32_from_eax(31);
                    }
                    self.regalloc.flush_all_dirty(&mut self.ops);
                    dynasm!(self.ops ; .arch x64 ; test rcx, rcx);
                    if (rt & 1) == 0 {
                        dynasm!(self.ops ; .arch x64 ; jns =>nl);
                    } else {
                        dynasm!(self.ops ; .arch x64 ; js =>nl);
                    }
                }
                // COP1 BC1FL (rt=2) / BC1TL (rt=3)
                0x11 => {
                    self.ensure_cu1_usable(branch, false);
                    self.regalloc.flush_all_dirty(&mut self.ops);
                    dynasm!(self.ops
                        ; .arch x64
                        ; test DWORD [rbp + OFF_FCR31], FCR31_COND_BIT
                    );
                    if rt == 2 {
                        dynasm!(self.ops ; .arch x64 ; jnz =>nl);
                    } else {
                        dynasm!(self.ops ; .arch x64 ; jz =>nl);
                    }
                }
                _ => unreachable!("non-likely opcode in emit_branch_with_delay_slot"),
            }
            dynasm!(self.ops ; .arch x64 ; mov r15d, b_target as i32);
            exit_kind = ExitKind::StaticSingle(b_target);
        }

        // Branch instruction itself accounts for 1 EE cycle.
        self.unaccounted_insns += 1;
        let unaccounted_through_branch = self.unaccounted_insns;

        // Emit delay slot on the taken / non-nullified path (`was_in_delay_slot = true`, `default_after = r15d`).
        self.emit_linear_insn(delay_slot, true);

        // Flush any dirty GPRs modified in the body or delay slot before exiting/chaining.
        self.regalloc.flush_all_dirty(&mut self.ops);

        let rem_taken = i32::from(self.unaccounted_insns);
        if rem_taken > 0 {
            dynasm!(self.ops ; .arch x64 ; sub DWORD [rbp + OFF_CYCLE_COUNTDOWN], rem_taken);
        }

        match exit_kind {
            ExitKind::Indirect => self.emit_indirect_l1_exit(),
            ExitKind::StaticSingle(target_pc) => self.emit_direct_link_exit(target_pc),
            ExitKind::StaticCond { taken, fallthrough } => {
                let fall_label = self.ops.new_dynamic_label();
                dynasm!(self.ops
                    ; .arch x64
                    ; cmp r15d, taken as i32
                    ; jne =>fall_label
                );
                self.emit_direct_link_exit(taken);
                dynasm!(self.ops ; .arch x64 ; =>fall_label);
                self.emit_direct_link_exit(fallthrough);
            }
        }

        // Nullified Branch Likely epilogue (dirty GPRs were already flushed before jumping to `nl`):
        // skip delay slot without charging its cycle, then direct-link to `fallthrough_pc`.
        if let Some(nl) = nullified_label {
            let rem_nullified = i32::from(unaccounted_through_branch);
            dynasm!(self.ops ; .arch x64 ; =>nl);
            if rem_nullified > 0 {
                dynasm!(self.ops
                    ; .arch x64
                    ; sub DWORD [rbp + OFF_CYCLE_COUNTDOWN], rem_nullified
                );
            }
            self.emit_direct_link_exit(fallthrough_pc);
        }
    }

    fn emit_cold_stubs_and_finalize(mut self) -> Result<EmittedBlock, dynasmrt::DynasmError> {
        let mut fault_sites = Vec::new();
        let stubs = std::mem::take(&mut self.cold_stubs);
        let entry_pc = self.entry_pc;
        let entry_next = entry_pc.wrapping_add(4);

        // Budget bailout stub (`checked_entry` when `cycle_countdown < block.max_insns`):
        // commits `OFF_PC` and returns `eax = 1` so `JitTrampoline` returns straight to Rust.
        dynasm!(self.ops
            ; .arch x64
            ; =>self.budget_bailout_label
            ; mov DWORD [rbp + OFF_PC], entry_pc as i32
            ; mov DWORD [rbp + OFF_NEXT_PC], entry_next as i32
            ; mov BYTE [rbp + OFF_IN_DELAY_SLOT], 0
            ; mov eax, 1
            ; ret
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
                    pre_dirty,
                    post_live,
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
                    dynasm!(self.ops ; .arch x64 ; =>label);
                    // Flush all pre-load dirty allocated GPRs before touching `r8`/`r9` or calling Rust.
                    pre_dirty.emit_flush(&mut self.ops);
                    dynasm!(self.ops
                        ; .arch x64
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
                    );
                    // Non-exiting slow read: reload all post-load live GPRs (including newly loaded `rt`!).
                    post_live.emit_reload(&mut self.ops);
                    dynasm!(self.ops ; .arch x64 ; jmp =>done_label);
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
                    pre_dirty,
                    pre_live,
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
                    dynasm!(self.ops ; .arch x64 ; =>label);
                    // Flush all pre-store dirty allocated GPRs so `jit_slow_write` reads exact `rt`
                    // and any early exit leaves all prior dirty registers committed in memory.
                    pre_dirty.emit_flush(&mut self.ops);
                    dynasm!(self.ops
                        ; .arch x64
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
                    );
                    pre_live.emit_reload(&mut self.ops);
                    dynasm!(self.ops
                        ; .arch x64
                        ; cmp eax, SLOW_WRITE_CONTINUE_CHECK_SMC as i32
                        ; je =>smc_check_label
                        ; jmp =>done_label
                    );
                }
                ColdStub::SmcHit {
                    label,
                    kind,
                    instr_pc,
                    insns_completed,
                    was_in_delay_slot,
                    dirty_regs,
                } => {
                    let insns_hi = u64::from(insns_completed) << 32;
                    let width_code: u32 = match kind {
                        SlowWriteKind::Sb => 0,
                        SlowWriteKind::Sh => 1,
                        SlowWriteKind::Sw | SlowWriteKind::Fpr => 2,
                        SlowWriteKind::Sd => 3,
                        SlowWriteKind::Sq => 4,
                    };
                    let width_tag = (width_code << 25) as i32;
                    dynasm!(self.ops ; .arch x64 ; =>label);
                    // On entry, `ebx` still holds the exact 32-bit guest `vaddr` on BOTH fastmem
                    // and `SlowWrite -> smc_check_label` paths, and `eax` holds `granule_idx`.
                    // Flush dirty regs first (uses only `rbp` + `ALLOC_HOST_GPRS`, preserving
                    // `ebx`/`eax`/`r15d`).
                    dirty_regs.emit_flush(&mut self.ops);
                    dynasm!(self.ops
                        ; .arch x64
                        // Pack `(phys_addr = ebx & 0x01FF_FFFF) | (width_code << 25)` into
                        // callee-saved `ebx` across `jit_smc_hit`.
                        ; and ebx, 0x01FF_FFFF
                        ; or ebx, width_tag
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
                    dynasm!(self.ops
                        ; .arch x64
                        ; mov r15d, ebx
                        ; mov eax, 3
                        ; ret
                    );
                }
                ColdStub::Overflow {
                    label,
                    instr_pc,
                    insns_before,
                    was_in_delay_slot,
                    dirty_regs,
                } => {
                    let pc_and_meta = u64::from(instr_pc)
                        | (u64::from(insns_before) << 32)
                        | (u64::from(was_in_delay_slot) << 48);
                    dynasm!(self.ops ; .arch x64 ; =>label);
                    dirty_regs.emit_flush(&mut self.ops);
                    dynasm!(self.ops
                        ; .arch x64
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
                ColdStub::Cu1Unusable {
                    label,
                    insn,
                    insns_before,
                    was_in_delay_slot,
                    dirty_regs,
                } => {
                    let instr_and_meta = u64::from(insn.raw)
                        | (u64::from(insns_before) << 32)
                        | (u64::from(was_in_delay_slot) << 48);
                    dynasm!(self.ops ; .arch x64 ; =>label);
                    dirty_regs.emit_flush(&mut self.ops);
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
                        let pc_and_after =
                            u64::from(insn.pc) | (u64::from(insn.pc.wrapping_add(4)) << 32);
                        dynasm!(self.ops
                            ; .arch x64
                            ; mov r8, QWORD pc_and_after as i64
                            ; mov r9, QWORD instr_and_meta as i64
                        );
                    }
                    self.emit_call_c4(jit_exec_fallback as *const () as usize);
                    dynasm!(self.ops ; .arch x64 ; jmp =>self.exit_committed_label);
                }
            }
        }

        self.ops.commit()?;
        let code = self.ops.finalize()?;
        Ok(EmittedBlock {
            code,
            fault_sites,
            link_sites: self.link_sites,
        })
    }
}

/// Compile a decoded R5900 basic block into position-independent x86-64 machine code specialized
/// for `(features, fpu_mode)`.
pub fn emit_block(
    block: &DecodedBlock,
    known_slow_pcs: &FxHashSet<u32>,
    features: HostCpuFeatures,
    fpu_mode: JitFpuMode,
) -> Result<EmittedBlock, dynasmrt::DynasmError> {
    let mut emitter = BlockEmitter::new(block, known_slow_pcs, features, fpu_mode);

    for &insn in &block.body {
        emitter.emit_linear_insn(insn, false);
    }

    match block.tail {
        BlockTail::Linear { next_pc } => {
            let ended_with_force_exit = block
                .body
                .last()
                .is_some_and(|i| !matches!(i.class, InsnClass::Linear));
            if !ended_with_force_exit {
                emitter.regalloc.flush_all_dirty(&mut emitter.ops);
                let rem = i32::from(emitter.unaccounted_insns);
                if rem > 0 {
                    dynasm!(emitter.ops
                        ; .arch x64
                        ; sub DWORD [rbp + OFF_CYCLE_COUNTDOWN], rem
                    );
                }
                emitter.emit_direct_link_exit(next_pc);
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

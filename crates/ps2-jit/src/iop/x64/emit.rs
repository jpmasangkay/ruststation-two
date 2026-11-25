//! x86-64 Machine-Code Lowering for Decoded R3000A (MIPS I) Basic Blocks (`dynasmrt`).
//!
//! Register contract inside every compiled IOP block (identical on Windows x64 and SysV AMD64):
//! - `rbp`: `*mut IopCpuState` (`#[repr(C, align(64))]`)
//! - `r12`: `*mut Bus`
//! - `r13`: `iop_ram_ptr: *mut u8` (`2 MiB` IOP Main RAM)
//! - `r14`: `smc_bitmap_ptr: *const u64` (`1 KiB` 256-byte IOP RAM code-granule bitmap)
//! - `r15`: branch/jump post-delay-slot target PC (`r15d`) or link/SMC metadata on exit
//! - `rbx`: callee-saved in-flight R3000A `PendingLoad` 32-bit value (`ebx`)
//! - `rax, rcx, rdx, r8, r9, r10, r11`: instruction-local volatile scratch registers
//! - Stack slots (`rsp % 16 == 8` at block entry):
//!   - `[rsp + 8]`  = `l1_table: *const L1BlockEntry`
//!   - `[rsp + 16]` = `executed_blocks: u64`
//!   - `[rsp + 24]` = `bios_rom_ptr: *const u8` (`4 MiB` System BIOS ROM)

use std::mem::offset_of;

use dynasmrt::x64::X64Relocation;
use dynasmrt::{dynasm, DynamicLabel, DynasmApi, DynasmLabelApi, VecAssembler};
use ps2_core::iop::{IopCop0, IopCpuState};

use crate::cache::{RelativeLinkSite, NOP5};
use crate::iop::cache::{IOP_CODE_GRANULE_SHIFT, IOP_L1_MASK};
use crate::iop::decoder::{
    delayed_load_dest, written_gpr_dest, DecodedIopBlock, DecodedIopInsn, IopBlockTail,
};
use crate::iop::helpers::{
    iop_div_signed, iop_div_unsigned, iop_raise_overflow, iop_slow_read, iop_slow_write,
    IopSlowReadKind, IopSlowWriteKind,
};

const OFF_PC: i32 = offset_of!(IopCpuState, pc) as i32;
const OFF_NEXT_PC: i32 = offset_of!(IopCpuState, next_pc) as i32;
const OFF_CYCLE_COUNTDOWN: i32 = offset_of!(IopCpuState, cycle_countdown) as i32;
const OFF_HI: i32 = offset_of!(IopCpuState, hi) as i32;
const OFF_LO: i32 = offset_of!(IopCpuState, lo) as i32;
const OFF_PENDING_LOAD_VAL: i32 = offset_of!(IopCpuState, pending_load_val) as i32;
const OFF_PENDING_LOAD_REG: i32 = offset_of!(IopCpuState, pending_load_reg) as i32;
const OFF_IN_DELAY_SLOT: i32 = offset_of!(IopCpuState, in_delay_slot) as i32;
const OFF_CYCLE_COUNT: i32 = offset_of!(IopCpuState, cycle_count) as i32;
const OFF_GPR: i32 = offset_of!(IopCpuState, gpr) as i32;
const OFF_COP0: i32 = offset_of!(IopCpuState, cop0) as i32;

const OFF_COP0_BPC: i32 = OFF_COP0 + offset_of!(IopCop0, bpc) as i32;
const OFF_COP0_BDA: i32 = OFF_COP0 + offset_of!(IopCop0, bda) as i32;
const OFF_COP0_JUMPDEST: i32 = OFF_COP0 + offset_of!(IopCop0, jumpdest) as i32;
const OFF_COP0_DCIC: i32 = OFF_COP0 + offset_of!(IopCop0, dcic) as i32;
const OFF_COP0_BADVADDR: i32 = OFF_COP0 + offset_of!(IopCop0, bad_vaddr) as i32;
const OFF_COP0_BDAM: i32 = OFF_COP0 + offset_of!(IopCop0, bdam) as i32;
const OFF_COP0_BPCM: i32 = OFF_COP0 + offset_of!(IopCop0, bpcm) as i32;
const OFF_COP0_STATUS: i32 = OFF_COP0 + offset_of!(IopCop0, status) as i32;
const OFF_COP0_CAUSE: i32 = OFF_COP0 + offset_of!(IopCop0, cause) as i32;
const OFF_COP0_EPC: i32 = OFF_COP0 + offset_of!(IopCop0, epc) as i32;
const OFF_COP0_PRID: i32 = OFF_COP0 + offset_of!(IopCop0, prid) as i32;

const STACK_L1_TABLE: i32 = 8;
const STACK_EXECUTED_BLOCKS: i32 = 16;
const STACK_BIOS_ROM_PTR: i32 = 24;

#[inline(always)]
const fn gpr_off(reg: u8) -> i32 {
    OFF_GPR + ((reg & 31) as i32) * 4
}

/// Assembled position-independent x86-64 bytes and patchable direct-link sites for one IOP block.
pub struct EmittedIopBlock {
    pub code: Vec<u8>,
    pub link_sites: Vec<RelativeLinkSite>,
}

enum ColdStub {
    SlowRead {
        label: DynamicLabel,
        done_label: DynamicLabel,
        rt: u8,
        prev_reg: u8,
        kind: IopSlowReadKind,
        instr_pc: u32,
        insns_before: u16,
        was_in_delay_slot: bool,
    },
    SlowWrite {
        label: DynamicLabel,
        done_label: DynamicLabel,
        rt: u8,
        prev_reg: u8,
        kind: IopSlowWriteKind,
        instr_pc: u32,
        insns_before: u16,
        was_in_delay_slot: bool,
    },
    SmcHit {
        label: DynamicLabel,
        instr_pc: u32,
        insns_completed: u16,
        prev_reg: u8,
        was_in_delay_slot: bool,
    },
    Overflow {
        label: DynamicLabel,
        instr_pc: u32,
        prev_reg: u8,
        insns_before: u16,
        was_in_delay_slot: bool,
    },
}

struct IopBlockEmitter {
    ops: VecAssembler<X64Relocation>,
    exit_committed_label: DynamicLabel,
    budget_bailout_label: DynamicLabel,
    entry_pc: u32,
    hle_mode: bool,
    pending_reg: Option<u8>,
    cold_stubs: Vec<ColdStub>,
    link_sites: Vec<RelativeLinkSite>,
}

impl IopBlockEmitter {
    fn new(entry_pc: u32, hle_mode: bool) -> Self {
        let mut ops = VecAssembler::<X64Relocation>::new(0);
        let exit_committed_label = ops.new_dynamic_label();
        let budget_bailout_label = ops.new_dynamic_label();
        Self {
            ops,
            exit_committed_label,
            budget_bailout_label,
            entry_pc,
            hle_mode,
            pending_reg: None,
            cold_stubs: Vec::new(),
            link_sites: Vec::new(),
        }
    }

    #[inline]
    fn emit_call_c4(&mut self, func_ptr: usize) {
        let addr = func_ptr as i64;
        #[cfg(windows)]
        dynasm!(self.ops
            ; .arch x64
            ; sub rsp, 40
            ; mov rax, QWORD addr
            ; call rax
            ; add rsp, 40
        );
        #[cfg(not(windows))]
        dynasm!(self.ops
            ; .arch x64
            ; sub rsp, 8
            ; mov rax, QWORD addr
            ; call rax
            ; add rsp, 8
        );
    }

    #[inline]
    fn emit_load_gpr_eax(&mut self, reg: u8) {
        if reg == 0 {
            dynasm!(self.ops ; .arch x64 ; xor eax, eax);
        } else {
            let off = gpr_off(reg);
            dynasm!(self.ops ; .arch x64 ; mov eax, DWORD [rbp + off]);
        }
    }

    #[inline]
    fn emit_load_gpr_ecx(&mut self, reg: u8) {
        if reg == 0 {
            dynasm!(self.ops ; .arch x64 ; xor ecx, ecx);
        } else {
            let off = gpr_off(reg);
            dynasm!(self.ops ; .arch x64 ; mov ecx, DWORD [rbp + off]);
        }
    }

    #[inline]
    fn emit_load_gpr_edx(&mut self, reg: u8) {
        if reg == 0 {
            dynasm!(self.ops ; .arch x64 ; xor edx, edx);
        } else {
            let off = gpr_off(reg);
            dynasm!(self.ops ; .arch x64 ; mov edx, DWORD [rbp + off]);
        }
    }

    #[inline]
    fn emit_store_gpr_eax(&mut self, reg: u8) {
        if reg != 0 {
            let off = gpr_off(reg);
            dynasm!(self.ops ; .arch x64 ; mov DWORD [rbp + off], eax);
        }
    }

    /// Commit any previous delayed load unless the current instruction wrote to the same register,
    /// then advance `self.pending_reg` to `next_pending` (with new pending value in `eax` if Some).
    fn finish_insn_load_delay(&mut self, written: Option<u8>, next_pending: Option<u8>) {
        if let Some(prev) = self.pending_reg {
            if written != Some(prev) {
                let off = gpr_off(prev);
                dynasm!(self.ops ; .arch x64 ; mov DWORD [rbp + off], ebx);
            }
        }
        if next_pending.is_some() {
            dynasm!(self.ops ; .arch x64 ; mov ebx, eax);
        }
        self.pending_reg = next_pending;
    }

    /// Emit inline fast path for 2 MiB IOP RAM + 4 MiB BIOS ROM loads, jumping to `SlowRead` on
    /// misalignment, Scratchpad, or MMIO. Leaves loaded 32-bit value in `eax`.
    #[allow(clippy::too_many_arguments)]
    fn emit_fast_load(
        &mut self,
        rs: u8,
        rt: u8,
        simm: i32,
        kind: IopSlowReadKind,
        instr_pc: u32,
        insns_before: u16,
        was_in_delay_slot: bool,
    ) {
        let slow_label = self.ops.new_dynamic_label();
        let done_label = self.ops.new_dynamic_label();
        let not_ram_label = self.ops.new_dynamic_label();

        // Compute guest `vaddr` in `edx`.
        self.emit_load_gpr_edx(rs);
        if simm != 0 {
            dynasm!(self.ops ; .arch x64 ; add edx, simm);
        }

        // Alignment check (`AdEL`).
        match kind {
            IopSlowReadKind::Lh | IopSlowReadKind::Lhu => {
                dynasm!(self.ops ; .arch x64 ; test dl, 1 ; jnz =>slow_label);
            }
            IopSlowReadKind::Lw => {
                dynasm!(self.ops ; .arch x64 ; test dl, 3 ; jnz =>slow_label);
            }
            _ => {}
        }

        // Physical address check: `vaddr < 0xC000_0000` -> `paddr = vaddr & 0x1FFF_FFFF`.
        dynasm!(self.ops
            ; .arch x64
            ; cmp edx, 0xC000_0000u32 as i32
            ; jae =>slow_label
            ; mov eax, edx
            ; and eax, 0x1FFF_FFFF
            ; cmp eax, 0x0080_0000
            ; jae =>not_ram_label
            ; and eax, 0x001F_FFFF
        );

        match kind {
            IopSlowReadKind::Lb => {
                dynasm!(self.ops ; .arch x64 ; movsx eax, BYTE [r13 + rax]);
            }
            IopSlowReadKind::Lbu => {
                dynasm!(self.ops ; .arch x64 ; movzx eax, BYTE [r13 + rax]);
            }
            IopSlowReadKind::Lh => {
                dynasm!(self.ops ; .arch x64 ; movsx eax, WORD [r13 + rax]);
            }
            IopSlowReadKind::Lhu => {
                dynasm!(self.ops ; .arch x64 ; movzx eax, WORD [r13 + rax]);
            }
            IopSlowReadKind::Lw => {
                dynasm!(self.ops ; .arch x64 ; mov eax, DWORD [r13 + rax]);
            }
            IopSlowReadKind::Lwl | IopSlowReadKind::Lwr => unreachable!(),
        }

        dynasm!(self.ops
            ; .arch x64
            ; jmp =>done_label
            ; =>not_ram_label
            ; cmp eax, 0x1FC0_0000
            ; jb =>slow_label
            ; and eax, 0x003F_FFFF
            ; mov rcx, QWORD [rsp + STACK_BIOS_ROM_PTR]
        );

        match kind {
            IopSlowReadKind::Lb => {
                dynasm!(self.ops ; .arch x64 ; movsx eax, BYTE [rcx + rax]);
            }
            IopSlowReadKind::Lbu => {
                dynasm!(self.ops ; .arch x64 ; movzx eax, BYTE [rcx + rax]);
            }
            IopSlowReadKind::Lh => {
                dynasm!(self.ops ; .arch x64 ; movsx eax, WORD [rcx + rax]);
            }
            IopSlowReadKind::Lhu => {
                dynasm!(self.ops ; .arch x64 ; movzx eax, WORD [rcx + rax]);
            }
            IopSlowReadKind::Lw => {
                dynasm!(self.ops ; .arch x64 ; mov eax, DWORD [rcx + rax]);
            }
            IopSlowReadKind::Lwl | IopSlowReadKind::Lwr => unreachable!(),
        }

        dynasm!(self.ops ; .arch x64 ; =>done_label);

        self.cold_stubs.push(ColdStub::SlowRead {
            label: slow_label,
            done_label,
            rt,
            prev_reg: self.pending_reg.unwrap_or(0),
            kind,
            instr_pc,
            insns_before,
            was_in_delay_slot,
        });
    }

    /// Emit inline fast path for 2 MiB IOP RAM stores with 256-byte SMC bitmap check (`r14`),
    /// routing misaligned, Scratchpad, BIOS, and MMIO stores to `SlowWrite`.
    #[allow(clippy::too_many_arguments)]
    fn emit_fast_store(
        &mut self,
        rs: u8,
        rt: u8,
        simm: i32,
        kind: IopSlowWriteKind,
        instr_pc: u32,
        insns_before: u16,
        was_in_delay_slot: bool,
    ) {
        let slow_label = self.ops.new_dynamic_label();
        let smc_label = self.ops.new_dynamic_label();
        let done_label = self.ops.new_dynamic_label();

        self.emit_load_gpr_edx(rs);
        if simm != 0 {
            dynasm!(self.ops ; .arch x64 ; add edx, simm);
        }

        match kind {
            IopSlowWriteKind::Sh => {
                dynasm!(self.ops ; .arch x64 ; test dl, 1 ; jnz =>slow_label);
            }
            IopSlowWriteKind::Sw => {
                dynasm!(self.ops ; .arch x64 ; test dl, 3 ; jnz =>slow_label);
            }
            _ => {}
        }

        dynasm!(self.ops
            ; .arch x64
            ; cmp edx, 0xC000_0000u32 as i32
            ; jae =>slow_label
            ; mov eax, edx
            ; and eax, 0x1FFF_FFFF
            ; cmp eax, 0x0080_0000
            ; jae =>slow_label
            ; and eax, 0x001F_FFFF
        );

        self.emit_load_gpr_ecx(rt);
        match kind {
            IopSlowWriteKind::Sb => {
                dynasm!(self.ops ; .arch x64 ; mov BYTE [r13 + rax], cl);
            }
            IopSlowWriteKind::Sh => {
                dynasm!(self.ops ; .arch x64 ; mov WORD [r13 + rax], cx);
            }
            IopSlowWriteKind::Sw => {
                dynasm!(self.ops ; .arch x64 ; mov DWORD [r13 + rax], ecx);
            }
            IopSlowWriteKind::Swl | IopSlowWriteKind::Swr => unreachable!(),
        }

        // 256-byte SMC granule check (`1 KiB` bitmap at `r14`).
        let shift = IOP_CODE_GRANULE_SHIFT as i8;
        dynasm!(self.ops
            ; .arch x64
            ; shr eax, shift
            ; bt QWORD [r14], rax
            ; jc =>smc_label
            ; =>done_label
        );

        let prev_reg = self.pending_reg.unwrap_or(0);
        self.cold_stubs.push(ColdStub::SlowWrite {
            label: slow_label,
            done_label,
            rt,
            prev_reg,
            kind,
            instr_pc,
            insns_before,
            was_in_delay_slot,
        });
        self.cold_stubs.push(ColdStub::SmcHit {
            label: smc_label,
            instr_pc,
            insns_completed: insns_before + 1,
            prev_reg,
            was_in_delay_slot,
        });
    }

    /// Lower one non-branch R3000A instruction (straight-line body or fused branch delay slot).
    fn emit_non_branch(
        &mut self,
        insn: DecodedIopInsn,
        insns_before: u16,
        was_in_delay_slot: bool,
    ) {
        let op = insn.op();
        let rs = insn.rs();
        let rt = insn.rt();
        let rd = insn.rd();
        let sa = insn.sa();
        let funct = insn.funct();
        let imm16 = insn.imm16();
        let simm = insn.simm16();

        let written = written_gpr_dest(insn.word);
        let next_pending = delayed_load_dest(insn.word);

        match op {
            // SPECIAL (0x00)
            0x00 => match funct {
                // SLL
                0x00 => {
                    if insn.word != 0 {
                        self.emit_load_gpr_eax(rt);
                        if sa != 0 {
                            dynasm!(self.ops ; .arch x64 ; shl eax, sa as i8);
                        }
                        self.emit_store_gpr_eax(rd);
                    }
                }
                // SRL
                0x02 => {
                    self.emit_load_gpr_eax(rt);
                    if sa != 0 {
                        dynasm!(self.ops ; .arch x64 ; shr eax, sa as i8);
                    }
                    self.emit_store_gpr_eax(rd);
                }
                // SRA
                0x03 => {
                    self.emit_load_gpr_eax(rt);
                    if sa != 0 {
                        dynasm!(self.ops ; .arch x64 ; sar eax, sa as i8);
                    }
                    self.emit_store_gpr_eax(rd);
                }
                // SLLV
                0x04 => {
                    self.emit_load_gpr_eax(rt);
                    self.emit_load_gpr_ecx(rs);
                    dynasm!(self.ops ; .arch x64 ; shl eax, cl);
                    self.emit_store_gpr_eax(rd);
                }
                // SRLV
                0x06 => {
                    self.emit_load_gpr_eax(rt);
                    self.emit_load_gpr_ecx(rs);
                    dynasm!(self.ops ; .arch x64 ; shr eax, cl);
                    self.emit_store_gpr_eax(rd);
                }
                // SRAV
                0x07 => {
                    self.emit_load_gpr_eax(rt);
                    self.emit_load_gpr_ecx(rs);
                    dynasm!(self.ops ; .arch x64 ; sar eax, cl);
                    self.emit_store_gpr_eax(rd);
                }
                // MFHI
                0x10 => {
                    dynasm!(self.ops ; .arch x64 ; mov eax, DWORD [rbp + OFF_HI]);
                    self.emit_store_gpr_eax(rd);
                }
                // MTHI
                0x11 => {
                    self.emit_load_gpr_eax(rs);
                    dynasm!(self.ops ; .arch x64 ; mov DWORD [rbp + OFF_HI], eax);
                }
                // MFLO
                0x12 => {
                    dynasm!(self.ops ; .arch x64 ; mov eax, DWORD [rbp + OFF_LO]);
                    self.emit_store_gpr_eax(rd);
                }
                // MTLO
                0x13 => {
                    self.emit_load_gpr_eax(rs);
                    dynasm!(self.ops ; .arch x64 ; mov DWORD [rbp + OFF_LO], eax);
                }
                // MULT (signed 32x32 -> 64)
                0x18 => {
                    self.emit_load_gpr_eax(rs);
                    self.emit_load_gpr_ecx(rt);
                    dynasm!(self.ops
                        ; .arch x64
                        ; imul ecx
                        ; mov DWORD [rbp + OFF_LO], eax
                        ; mov DWORD [rbp + OFF_HI], edx
                    );
                }
                // MULTU (unsigned 32x32 -> 64)
                0x19 => {
                    self.emit_load_gpr_eax(rs);
                    self.emit_load_gpr_ecx(rt);
                    dynasm!(self.ops
                        ; .arch x64
                        ; mul ecx
                        ; mov DWORD [rbp + OFF_LO], eax
                        ; mov DWORD [rbp + OFF_HI], edx
                    );
                }
                // DIV / DIVU (exact R3000A edge cases)
                0x1A | 0x1B => {
                    let helper = if funct == 0x1A {
                        iop_div_signed as *const () as usize
                    } else {
                        iop_div_unsigned as *const () as usize
                    };
                    self.emit_load_gpr_eax(rs);
                    self.emit_load_gpr_ecx(rt);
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
                    self.emit_call_c4(helper);
                }
                // ADD (signed overflow traps)
                0x20 => {
                    let ov_label = self.ops.new_dynamic_label();
                    self.emit_load_gpr_eax(rs);
                    self.emit_load_gpr_ecx(rt);
                    dynasm!(self.ops ; .arch x64 ; add eax, ecx ; jo =>ov_label);
                    self.emit_store_gpr_eax(rd);
                    self.cold_stubs.push(ColdStub::Overflow {
                        label: ov_label,
                        instr_pc: insn.pc,
                        prev_reg: self.pending_reg.unwrap_or(0),
                        insns_before,
                        was_in_delay_slot,
                    });
                }
                // ADDU
                0x21 => {
                    self.emit_load_gpr_eax(rs);
                    if rt != 0 {
                        let off = gpr_off(rt);
                        dynasm!(self.ops ; .arch x64 ; add eax, DWORD [rbp + off]);
                    }
                    self.emit_store_gpr_eax(rd);
                }
                // SUB (signed overflow traps)
                0x22 => {
                    let ov_label = self.ops.new_dynamic_label();
                    self.emit_load_gpr_eax(rs);
                    self.emit_load_gpr_ecx(rt);
                    dynasm!(self.ops ; .arch x64 ; sub eax, ecx ; jo =>ov_label);
                    self.emit_store_gpr_eax(rd);
                    self.cold_stubs.push(ColdStub::Overflow {
                        label: ov_label,
                        instr_pc: insn.pc,
                        prev_reg: self.pending_reg.unwrap_or(0),
                        insns_before,
                        was_in_delay_slot,
                    });
                }
                // SUBU
                0x23 => {
                    self.emit_load_gpr_eax(rs);
                    if rt != 0 {
                        let off = gpr_off(rt);
                        dynasm!(self.ops ; .arch x64 ; sub eax, DWORD [rbp + off]);
                    }
                    self.emit_store_gpr_eax(rd);
                }
                // AND
                0x24 => {
                    self.emit_load_gpr_eax(rs);
                    if rt == 0 {
                        dynasm!(self.ops ; .arch x64 ; xor eax, eax);
                    } else {
                        let off = gpr_off(rt);
                        dynasm!(self.ops ; .arch x64 ; and eax, DWORD [rbp + off]);
                    }
                    self.emit_store_gpr_eax(rd);
                }
                // OR
                0x25 => {
                    self.emit_load_gpr_eax(rs);
                    if rt != 0 {
                        let off = gpr_off(rt);
                        dynasm!(self.ops ; .arch x64 ; or eax, DWORD [rbp + off]);
                    }
                    self.emit_store_gpr_eax(rd);
                }
                // XOR
                0x26 => {
                    self.emit_load_gpr_eax(rs);
                    if rt != 0 {
                        let off = gpr_off(rt);
                        dynasm!(self.ops ; .arch x64 ; xor eax, DWORD [rbp + off]);
                    }
                    self.emit_store_gpr_eax(rd);
                }
                // NOR
                0x27 => {
                    self.emit_load_gpr_eax(rs);
                    if rt != 0 {
                        let off = gpr_off(rt);
                        dynasm!(self.ops ; .arch x64 ; or eax, DWORD [rbp + off]);
                    }
                    dynasm!(self.ops ; .arch x64 ; not eax);
                    self.emit_store_gpr_eax(rd);
                }
                // SLT
                0x2A => {
                    self.emit_load_gpr_eax(rs);
                    self.emit_load_gpr_ecx(rt);
                    dynasm!(self.ops ; .arch x64 ; cmp eax, ecx ; setl al ; movzx eax, al);
                    self.emit_store_gpr_eax(rd);
                }
                // SLTU
                0x2B => {
                    self.emit_load_gpr_eax(rs);
                    self.emit_load_gpr_ecx(rt);
                    dynasm!(self.ops ; .arch x64 ; cmp eax, ecx ; setb al ; movzx eax, al);
                    self.emit_store_gpr_eax(rd);
                }
                _ => unreachable!("decoder filters unimplemented IOP SPECIAL funct"),
            },

            // ADDI (signed overflow traps)
            0x08 => {
                let ov_label = self.ops.new_dynamic_label();
                self.emit_load_gpr_eax(rs);
                dynasm!(self.ops ; .arch x64 ; add eax, simm ; jo =>ov_label);
                self.emit_store_gpr_eax(rt);
                self.cold_stubs.push(ColdStub::Overflow {
                    label: ov_label,
                    instr_pc: insn.pc,
                    prev_reg: self.pending_reg.unwrap_or(0),
                    insns_before,
                    was_in_delay_slot,
                });
            }
            // ADDIU
            0x09 => {
                if rs == 0 {
                    dynasm!(self.ops ; .arch x64 ; mov eax, simm);
                } else {
                    self.emit_load_gpr_eax(rs);
                    if simm != 0 {
                        dynasm!(self.ops ; .arch x64 ; add eax, simm);
                    }
                }
                self.emit_store_gpr_eax(rt);
            }
            // SLTI
            0x0A => {
                self.emit_load_gpr_eax(rs);
                dynasm!(self.ops ; .arch x64 ; cmp eax, simm ; setl al ; movzx eax, al);
                self.emit_store_gpr_eax(rt);
            }
            // SLTIU
            0x0B => {
                self.emit_load_gpr_eax(rs);
                dynasm!(self.ops ; .arch x64 ; cmp eax, simm ; setb al ; movzx eax, al);
                self.emit_store_gpr_eax(rt);
            }
            // ANDI
            0x0C => {
                self.emit_load_gpr_eax(rs);
                dynasm!(self.ops ; .arch x64 ; and eax, imm16 as i32);
                self.emit_store_gpr_eax(rt);
            }
            // ORI
            0x0D => {
                if rs == 0 {
                    dynasm!(self.ops ; .arch x64 ; mov eax, imm16 as i32);
                } else {
                    self.emit_load_gpr_eax(rs);
                    if imm16 != 0 {
                        dynasm!(self.ops ; .arch x64 ; or eax, imm16 as i32);
                    }
                }
                self.emit_store_gpr_eax(rt);
            }
            // XORI
            0x0E => {
                self.emit_load_gpr_eax(rs);
                if imm16 != 0 {
                    dynasm!(self.ops ; .arch x64 ; xor eax, imm16 as i32);
                }
                self.emit_store_gpr_eax(rt);
            }
            // LUI
            0x0F => {
                let shifted = ((imm16 as u32) << 16) as i32;
                dynasm!(self.ops ; .arch x64 ; mov eax, shifted);
                self.emit_store_gpr_eax(rt);
            }
            // MFC0 (delayed load on R3000A)
            0x10 => {
                let cop0_off = match rd {
                    3 => Some(OFF_COP0_BPC),
                    5 => Some(OFF_COP0_BDA),
                    6 => Some(OFF_COP0_JUMPDEST),
                    7 => Some(OFF_COP0_DCIC),
                    8 => Some(OFF_COP0_BADVADDR),
                    9 => Some(OFF_COP0_BDAM),
                    11 => Some(OFF_COP0_BPCM),
                    12 => Some(OFF_COP0_STATUS),
                    13 => Some(OFF_COP0_CAUSE),
                    14 => Some(OFF_COP0_EPC),
                    15 => Some(OFF_COP0_PRID),
                    _ => None,
                };
                if let Some(off) = cop0_off {
                    dynasm!(self.ops ; .arch x64 ; mov eax, DWORD [rbp + off]);
                } else {
                    dynasm!(self.ops ; .arch x64 ; xor eax, eax);
                }
            }
            // LB / LH / LW / LBU / LHU
            0x20 => self.emit_fast_load(
                rs,
                rt,
                simm,
                IopSlowReadKind::Lb,
                insn.pc,
                insns_before,
                was_in_delay_slot,
            ),
            0x21 => self.emit_fast_load(
                rs,
                rt,
                simm,
                IopSlowReadKind::Lh,
                insn.pc,
                insns_before,
                was_in_delay_slot,
            ),
            0x23 => self.emit_fast_load(
                rs,
                rt,
                simm,
                IopSlowReadKind::Lw,
                insn.pc,
                insns_before,
                was_in_delay_slot,
            ),
            0x24 => self.emit_fast_load(
                rs,
                rt,
                simm,
                IopSlowReadKind::Lbu,
                insn.pc,
                insns_before,
                was_in_delay_slot,
            ),
            0x25 => self.emit_fast_load(
                rs,
                rt,
                simm,
                IopSlowReadKind::Lhu,
                insn.pc,
                insns_before,
                was_in_delay_slot,
            ),
            // LWL / LWR (merge against in-flight pending load if targeting same `rt`)
            0x22 | 0x26 => {
                let kind = if op == 0x22 {
                    IopSlowReadKind::Lwl
                } else {
                    IopSlowReadKind::Lwr
                };
                let slow_label = self.ops.new_dynamic_label();
                let done_label = self.ops.new_dynamic_label();
                self.emit_load_gpr_edx(rs);
                if simm != 0 {
                    dynasm!(self.ops ; .arch x64 ; add edx, simm);
                }
                dynasm!(self.ops ; .arch x64 ; jmp =>slow_label ; =>done_label);
                self.cold_stubs.push(ColdStub::SlowRead {
                    label: slow_label,
                    done_label,
                    rt,
                    prev_reg: self.pending_reg.unwrap_or(0),
                    kind,
                    instr_pc: insn.pc,
                    insns_before,
                    was_in_delay_slot,
                });
            }
            // SB / SH / SW
            0x28 => self.emit_fast_store(
                rs,
                rt,
                simm,
                IopSlowWriteKind::Sb,
                insn.pc,
                insns_before,
                was_in_delay_slot,
            ),
            0x29 => self.emit_fast_store(
                rs,
                rt,
                simm,
                IopSlowWriteKind::Sh,
                insn.pc,
                insns_before,
                was_in_delay_slot,
            ),
            0x2B => self.emit_fast_store(
                rs,
                rt,
                simm,
                IopSlowWriteKind::Sw,
                insn.pc,
                insns_before,
                was_in_delay_slot,
            ),
            // SWL / SWR
            0x2A | 0x2E => {
                let kind = if op == 0x2A {
                    IopSlowWriteKind::Swl
                } else {
                    IopSlowWriteKind::Swr
                };
                let slow_label = self.ops.new_dynamic_label();
                let done_label = self.ops.new_dynamic_label();
                self.emit_load_gpr_edx(rs);
                if simm != 0 {
                    dynasm!(self.ops ; .arch x64 ; add edx, simm);
                }
                dynasm!(self.ops ; .arch x64 ; jmp =>slow_label ; =>done_label);
                self.cold_stubs.push(ColdStub::SlowWrite {
                    label: slow_label,
                    done_label,
                    rt,
                    prev_reg: self.pending_reg.unwrap_or(0),
                    kind,
                    instr_pc: insn.pc,
                    insns_before,
                    was_in_delay_slot,
                });
            }
            _ => unreachable!("decoder filters unimplemented IOP opcodes"),
        }

        self.finish_insn_load_delay(written, next_pending);
    }

    fn emit_block_epilogue_and_static_link(&mut self, target_pc: u32, block_insns: u16) {
        let next_after = target_pc.wrapping_add(4);
        let insns_i32 = i32::from(block_insns);
        let has_pending_at_exit = self.pending_reg.is_some();

        dynasm!(self.ops
            ; .arch x64
            ; mov DWORD [rbp + OFF_PC], target_pc as i32
            ; mov DWORD [rbp + OFF_NEXT_PC], next_after as i32
            ; mov BYTE [rbp + OFF_IN_DELAY_SLOT], 0
            ; sub DWORD [rbp + OFF_CYCLE_COUNTDOWN], insns_i32
            ; add QWORD [rbp + OFF_CYCLE_COUNT], insns_i32
        );

        if let Some(preg) = self.pending_reg {
            // Delay slot was a load: persist pending load and return cleanly to trampoline (NO direct link!).
            dynasm!(self.ops
                ; .arch x64
                ; mov BYTE [rbp + OFF_PENDING_LOAD_REG], preg as i8
                ; mov DWORD [rbp + OFF_PENDING_LOAD_VAL], ebx
                ; mov eax, 1
                ; ret
            );
            return;
        }

        debug_assert!(!has_pending_at_exit);
        let entry_pc = self.entry_pc as i32;
        dynasm!(self.ops
            ; .arch x64
            ; cmp DWORD [rbp + OFF_CYCLE_COUNTDOWN], 0
            ; jle =>self.exit_committed_label
        );

        // Patchable 5-byte `NOP5` <-> `jmp rel32` direct-link slot.
        let patch_offset = self.ops.offset().0;
        self.ops.extend(&NOP5);
        self.link_sites.push(RelativeLinkSite {
            patch_offset,
            target_pc,
        });

        // Unlinked fallback: return code `2` + `r15d = self.entry_pc` so `IopJit` lazily links
        // the edge on the 2nd visit (avoiding Windows `FlushInstructionCache` on cold 1-shot blocks).
        dynasm!(self.ops
            ; .arch x64
            ; mov r15d, entry_pc
            ; mov eax, 2
            ; ret
        );
    }

    fn emit_block_epilogue_indirect(&mut self, block_insns: u16) {
        let insns_i32 = i32::from(block_insns);
        dynasm!(self.ops
            ; .arch x64
            ; mov DWORD [rbp + OFF_PC], r15d
            ; lea eax, [r15 + 4]
            ; mov DWORD [rbp + OFF_NEXT_PC], eax
            ; mov BYTE [rbp + OFF_IN_DELAY_SLOT], 0
            ; sub DWORD [rbp + OFF_CYCLE_COUNTDOWN], insns_i32
            ; add QWORD [rbp + OFF_CYCLE_COUNT], insns_i32
        );

        if let Some(preg) = self.pending_reg {
            dynasm!(self.ops
                ; .arch x64
                ; mov BYTE [rbp + OFF_PENDING_LOAD_REG], preg as i8
                ; mov DWORD [rbp + OFF_PENDING_LOAD_VAL], ebx
                ; mov eax, 1
                ; ret
            );
            return;
        }

        // Inline L1 lookup for `JR`/`JALR` (zero trampoline round-trip on L1 hit).
        let l1_mask = IOP_L1_MASK as i32;
        dynasm!(self.ops
            ; .arch x64
            ; mov eax, DWORD [rbp + OFF_CYCLE_COUNTDOWN]
            ; test eax, eax
            ; jle =>self.exit_committed_label
            ; test r15b, 3
            ; jnz =>self.exit_committed_label
            ; mov ecx, r15d
            ; shr ecx, 2
            ; and ecx, l1_mask
            ; shl ecx, 4
            ; mov r8, QWORD [rsp + STACK_L1_TABLE]
            ; cmp DWORD [r8 + rcx], r15d
            ; jne =>self.exit_committed_label
            ; movzx edx, WORD [r8 + rcx + 4]
            ; cmp eax, edx
            ; jl =>self.exit_committed_label
            ; mov rax, QWORD [r8 + rcx + 8]
            ; inc QWORD [rsp + STACK_EXECUTED_BLOCKS]
            ; jmp rax
        );
    }

    fn emit_cold_stubs(&mut self) {
        let stubs = std::mem::take(&mut self.cold_stubs);
        for stub in stubs {
            match stub {
                ColdStub::SlowRead {
                    label,
                    done_label,
                    rt,
                    prev_reg,
                    kind,
                    instr_pc,
                    insns_before,
                    was_in_delay_slot,
                } => {
                    // `edx` holds guest `vaddr`, `ebx` holds `prev_val`, `r15d` holds branch target if delay slot.
                    let meta_hi: u64 = (u64::from(rt) << 32)
                        | (u64::from(prev_reg) << 37)
                        | (u64::from(kind as u8) << 42)
                        | (u64::from(was_in_delay_slot) << 46)
                        | (u64::from(self.hle_mode) << 47)
                        | (u64::from(insns_before) << 48);
                    let meta_hi_i64 = meta_hi as i64;
                    let pc_i32 = instr_pc as i32;
                    let helper = iop_slow_read as *const () as usize;

                    dynasm!(self.ops ; .arch x64 ; =>label);
                    if was_in_delay_slot {
                        // Persist branch target into `cpu.next_pc` so HLE bailout/exception preserves it.
                        dynasm!(self.ops ; .arch x64 ; mov DWORD [rbp + OFF_NEXT_PC], r15d);
                    }
                    #[cfg(windows)]
                    dynasm!(self.ops
                        ; .arch x64
                        ; mov r8d, edx
                        ; mov rax, QWORD meta_hi_i64
                        ; or r8, rax
                        ; mov r9d, ebx
                        ; shl r9, 32
                        ; mov eax, pc_i32
                        ; or r9, rax
                        ; mov rcx, rbp
                        ; mov rdx, r12
                    );
                    #[cfg(not(windows))]
                    dynasm!(self.ops
                        ; .arch x64
                        ; mov eax, edx
                        ; mov rdx, QWORD meta_hi_i64
                        ; or rdx, rax
                        ; mov ecx, ebx
                        ; shl rcx, 32
                        ; mov eax, pc_i32
                        ; or rcx, rax
                        ; mov rdi, rbp
                        ; mov rsi, r12
                    );
                    self.emit_call_c4(helper);
                    dynasm!(self.ops
                        ; .arch x64
                        ; test eax, eax
                        ; jnz =>self.exit_committed_label
                        ; shr rax, 32
                        ; jmp =>done_label
                    );
                }
                ColdStub::SlowWrite {
                    label,
                    done_label,
                    rt,
                    prev_reg,
                    kind,
                    instr_pc,
                    insns_before,
                    was_in_delay_slot,
                } => {
                    let meta_hi: u64 = (u64::from(rt) << 32)
                        | (u64::from(prev_reg) << 37)
                        | (u64::from(kind as u8) << 42)
                        | (u64::from(was_in_delay_slot) << 46)
                        | (u64::from(self.hle_mode) << 47)
                        | (u64::from(insns_before) << 48);
                    let meta_hi_i64 = meta_hi as i64;
                    let pc_i32 = instr_pc as i32;
                    let helper = iop_slow_write as *const () as usize;

                    dynasm!(self.ops ; .arch x64 ; =>label);
                    if was_in_delay_slot {
                        dynasm!(self.ops ; .arch x64 ; mov DWORD [rbp + OFF_NEXT_PC], r15d);
                    }
                    #[cfg(windows)]
                    dynasm!(self.ops
                        ; .arch x64
                        ; mov r8d, edx
                        ; mov rax, QWORD meta_hi_i64
                        ; or r8, rax
                        ; mov r9d, ebx
                        ; shl r9, 32
                        ; mov eax, pc_i32
                        ; or r9, rax
                        ; mov rcx, rbp
                        ; mov rdx, r12
                    );
                    #[cfg(not(windows))]
                    dynasm!(self.ops
                        ; .arch x64
                        ; mov eax, edx
                        ; mov rdx, QWORD meta_hi_i64
                        ; or rdx, rax
                        ; mov ecx, ebx
                        ; shl rcx, 32
                        ; mov eax, pc_i32
                        ; or rcx, rax
                        ; mov rdi, rbp
                        ; mov rsi, r12
                    );
                    self.emit_call_c4(helper);
                    dynasm!(self.ops
                        ; .arch x64
                        ; test eax, eax
                        ; jnz =>self.exit_committed_label
                        ; jmp =>done_label
                    );
                }
                ColdStub::SmcHit {
                    label,
                    instr_pc,
                    insns_completed,
                    prev_reg,
                    was_in_delay_slot,
                } => {
                    // `eax` holds the 256-byte IOP RAM granule index (`0..8192`).
                    let completed_i32 = i32::from(insns_completed);
                    let next_pc = instr_pc.wrapping_add(4);
                    let next_next_pc = instr_pc.wrapping_add(8);
                    dynasm!(self.ops ; .arch x64 ; =>label);
                    if prev_reg != 0 {
                        let off = gpr_off(prev_reg);
                        dynasm!(self.ops ; .arch x64 ; mov DWORD [rbp + off], ebx);
                    }
                    dynasm!(self.ops
                        ; .arch x64
                        ; mov BYTE [rbp + OFF_PENDING_LOAD_REG], 0
                        ; mov BYTE [rbp + OFF_IN_DELAY_SLOT], 0
                        ; sub DWORD [rbp + OFF_CYCLE_COUNTDOWN], completed_i32
                        ; add QWORD [rbp + OFF_CYCLE_COUNT], completed_i32
                    );
                    if was_in_delay_slot {
                        dynasm!(self.ops
                            ; .arch x64
                            ; mov DWORD [rbp + OFF_PC], r15d
                            ; lea ecx, [r15 + 4]
                            ; mov DWORD [rbp + OFF_NEXT_PC], ecx
                        );
                    } else {
                        dynasm!(self.ops
                            ; .arch x64
                            ; mov DWORD [rbp + OFF_PC], next_pc as i32
                            ; mov DWORD [rbp + OFF_NEXT_PC], next_next_pc as i32
                        );
                    }
                    // Return code `3` with `r15d = granule_idx` so `IopJit` invalidates the granule.
                    dynasm!(self.ops
                        ; .arch x64
                        ; mov r15d, eax
                        ; mov eax, 3
                        ; ret
                    );
                }
                ColdStub::Overflow {
                    label,
                    instr_pc,
                    prev_reg,
                    insns_before,
                    was_in_delay_slot,
                } => {
                    let meta: u64 = u64::from(prev_reg)
                        | (u64::from(was_in_delay_slot) << 8)
                        | (u64::from(insns_before) << 16);
                    let meta_i64 = meta as i64;
                    let pc_i32 = instr_pc as i32;
                    let helper = iop_raise_overflow as *const () as usize;

                    dynasm!(self.ops ; .arch x64 ; =>label);
                    #[cfg(windows)]
                    dynasm!(self.ops
                        ; .arch x64
                        ; mov rcx, rbp
                        ; mov edx, pc_i32
                        ; mov r8, QWORD meta_i64
                        ; mov r9d, ebx
                    );
                    #[cfg(not(windows))]
                    dynasm!(self.ops
                        ; .arch x64
                        ; mov rdi, rbp
                        ; mov esi, pc_i32
                        ; mov rdx, QWORD meta_i64
                        ; mov ecx, ebx
                    );
                    self.emit_call_c4(helper);
                    dynasm!(self.ops ; .arch x64 ; jmp =>self.exit_committed_label);
                }
            }
        }
    }
}

/// Emit native x86-64 code for a decoded R3000A basic block.
pub fn emit_iop_block(block: &DecodedIopBlock, hle_mode: bool) -> Result<EmittedIopBlock, String> {
    let mut em = IopBlockEmitter::new(block.entry_pc, hle_mode);
    let max_insns_i32 = i32::from(block.max_insns);

    // Block-entry cycle-budget guard (reached on direct-linked tail jumps so `cycle_countdown`
    // never overshoots scheduled events or `IopTimeslice` boundaries).
    dynasm!(em.ops
        ; .arch x64
        ; cmp DWORD [rbp + OFF_CYCLE_COUNTDOWN], max_insns_i32
        ; jl =>em.budget_bailout_label
    );

    // Emit straight-line body instructions.
    for (idx, &insn) in block.insns.iter().enumerate() {
        em.emit_non_branch(insn, idx as u16, false);
    }

    let body_len = block.insns.len() as u16;

    // Emit control-flow tail + fused delay slot.
    match block.tail {
        IopBlockTail::Fallthrough(next_pc) => {
            em.emit_block_epilogue_and_static_link(next_pc, block.max_insns);
        }
        IopBlockTail::StaticJump {
            jump,
            delay,
            target,
        } => {
            let written = written_gpr_dest(jump.word);
            if jump.op() == 0x03 {
                // `JAL`: writes `$ra = jump.pc + 8` before delay slot executes (`branchdelay.c`).
                let link = jump.pc.wrapping_add(8) as i32;
                let ra_off = gpr_off(31);
                dynasm!(em.ops ; .arch x64 ; mov DWORD [rbp + ra_off], link);
            }
            em.finish_insn_load_delay(written, None);
            dynasm!(em.ops ; .arch x64 ; mov r15d, target as i32);
            em.emit_non_branch(delay, body_len + 1, true);
            em.emit_block_epilogue_and_static_link(target, block.max_insns);
        }
        IopBlockTail::IndirectJump { jump, delay } => {
            // Read jump target from `rs` BEFORE `JALR` writes `rd` (handles `jalr $r, $r`) and
            // BEFORE any pending load commits!
            let rs = jump.rs();
            let rd = jump.rd();
            let written = written_gpr_dest(jump.word);
            if rs == 0 {
                dynasm!(em.ops ; .arch x64 ; xor r15d, r15d);
            } else {
                let off = gpr_off(rs);
                dynasm!(em.ops ; .arch x64 ; mov r15d, DWORD [rbp + off]);
            }
            if jump.funct() == 0x09 && rd != 0 {
                let link = jump.pc.wrapping_add(8) as i32;
                let rd_off = gpr_off(rd);
                dynasm!(em.ops ; .arch x64 ; mov DWORD [rbp + rd_off], link);
            }
            em.finish_insn_load_delay(written, None);
            em.emit_non_branch(delay, body_len + 1, true);
            em.emit_block_epilogue_indirect(block.max_insns);
        }
        IopBlockTail::CondBranch {
            branch,
            delay,
            taken_target,
            not_taken_target,
        } => {
            let op = branch.op();
            let rs = branch.rs();
            let rt = branch.rt();
            let written = written_gpr_dest(branch.word);
            let taken_label = em.ops.new_dynamic_label();

            // Evaluate branch condition against pre-commit GPRs.
            match op {
                // REGIMM: BLTZ / BGEZ / BLTZAL / BGEZAL
                0x01 => {
                    let is_bgez = (rt & 1) != 0;
                    let is_link = (rt & 0x1E) == 0x10;
                    em.emit_load_gpr_eax(rs);
                    if is_link {
                        let link = branch.pc.wrapping_add(8) as i32;
                        let ra_off = gpr_off(31);
                        dynasm!(em.ops ; .arch x64 ; mov DWORD [rbp + ra_off], link);
                    }
                    dynasm!(em.ops ; .arch x64 ; test eax, eax);
                    if is_bgez {
                        dynasm!(em.ops ; .arch x64 ; jns =>taken_label);
                    } else {
                        dynasm!(em.ops ; .arch x64 ; js =>taken_label);
                    }
                }
                // BEQ
                0x04 => {
                    em.emit_load_gpr_eax(rs);
                    em.emit_load_gpr_ecx(rt);
                    dynasm!(em.ops ; .arch x64 ; cmp eax, ecx ; je =>taken_label);
                }
                // BNE
                0x05 => {
                    em.emit_load_gpr_eax(rs);
                    em.emit_load_gpr_ecx(rt);
                    dynasm!(em.ops ; .arch x64 ; cmp eax, ecx ; jne =>taken_label);
                }
                // BLEZ
                0x06 => {
                    em.emit_load_gpr_eax(rs);
                    dynasm!(em.ops ; .arch x64 ; test eax, eax ; jle =>taken_label);
                }
                // BGTZ
                0x07 => {
                    em.emit_load_gpr_eax(rs);
                    dynasm!(em.ops ; .arch x64 ; test eax, eax ; jg =>taken_label);
                }
                _ => unreachable!("unexpected IOP branch op"),
            }

            // Commit/cancel any load delay entering the branch on BOTH paths cleanly!
            let saved_pending = em.pending_reg;

            // Not-taken path:
            em.finish_insn_load_delay(written, None);
            dynasm!(em.ops ; .arch x64 ; mov r15d, not_taken_target as i32);
            em.emit_non_branch(delay, body_len + 1, true);
            em.emit_block_epilogue_and_static_link(not_taken_target, block.max_insns);

            // Taken path:
            dynasm!(em.ops ; .arch x64 ; =>taken_label);
            em.pending_reg = saved_pending;
            em.finish_insn_load_delay(written, None);
            dynasm!(em.ops ; .arch x64 ; mov r15d, taken_target as i32);
            em.emit_non_branch(delay, body_len + 1, true);
            em.emit_block_epilogue_and_static_link(taken_target, block.max_insns);
        }
    }

    // Shared bailout & committed-exit tails.
    dynasm!(em.ops
        ; .arch x64
        ; =>em.budget_bailout_label
        ; mov eax, 1
        ; ret
        ; =>em.exit_committed_label
        ; mov eax, 1
        ; ret
    );

    em.emit_cold_stubs();

    em.ops
        .commit()
        .map_err(|err| format!("IOP block commit failed: {err}"))?;
    let code = em
        .ops
        .finalize()
        .map_err(|err| format!("IOP block finalize failed: {err}"))?;

    Ok(EmittedIopBlock {
        code,
        link_sites: em.link_sites,
    })
}

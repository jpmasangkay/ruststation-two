//! Native x86-64 `COP1` (EE Single-Precision FPU) Lowering with Compile-Time `JitFpuMode`
//! Specialization (`Exact` vs `FastHostClamp`).
//!
//! Architecture & safety invariants:
//! - Uses ONLY volatile **`xmm0..xmm5`** (never touches Win64 callee-saved `xmm6..xmm15`).
//! - Emits a single per-block `COP0.Status.CU1` check before the first COP1 instruction in any
//!   block (`MTC0`/`ERET` terminate blocks so `CU1` is invariant inside a block).
//! - Always-exact native ops (`LWC1`, `SWC1`, `MFC1`, `MTC1`, `CFC1`, `CTC1`, `MOV.S`, `ABS.S`,
//!   `NEG.S`, `MAX.S`, `MIN.S`, `C.F.S`, `C.EQ.S`, `C.LT.S`, `C.LE.S`, `CVT.W.S`, `CVT.S.W`, and
//!   `BC1F`/`BC1T`/`BC1FL`/`BC1TL`) preserve 100% bit-exact parity with `ps2float` in both modes.
//! - Compile-time specialization (`self.fpu_mode` — zero runtime branches in emitted code):
//!   - [`JitFpuMode::Exact`]: invokes thin value-returning `ps2float` leaf helpers (`jit_fpu_*`).
//!   - [`JitFpuMode::FastHostClamp`]: emits native x86-64 scalar SSE ops under `MXCSR = 0xFFC0`
//!     (`RTZ | FTZ | DAZ | masked exceptions`) with branchless `±0x7F7F_FFFF` clamping.

use dynasmrt::{dynasm, DynasmApi, DynasmLabelApi};
use ps2_common::ps2float::Fcr31Flags;
use ps2_core::ee::{EE_COP1_FCR31_DEFAULT, FCR31_WRITABLE_MASK};

use crate::decoder::DecodedInsn;
use crate::helpers::{
    jit_fpu_add, jit_fpu_div, jit_fpu_madd, jit_fpu_msub, jit_fpu_mul, jit_fpu_rsqrt, jit_fpu_sqrt,
    jit_fpu_sub, SlowReadKind, SlowWriteKind,
};
use crate::JitFpuMode;

use super::emit::{
    fpr_off, BlockEmitter, ColdStub, OFF_COP0_STATUS, OFF_FACC, OFF_FCR0, OFF_FCR31,
};

const COP0_STATUS_CU1: i32 = (1u32 << 29) as i32;
const FCR31_CAUSE_CLEAR_MASK: i32 = (!Fcr31Flags::CAUSE_MASK.bits()) as i32;
const FCR31_COND_BIT: i32 = Fcr31Flags::C.bits() as i32;

impl BlockEmitter<'_> {
    /// Emit a single per-block `COP0.Status.CU1` usability guard before the first COP1 instruction.
    ///
    /// If `CU1 == 0`, jumps to a cold stub that flushes dirty allocated GPRs and delegates the
    /// faulting COP1 instruction to `jit_exec_fallback` (raising `CoprocessorUnusable` with exact
    /// `EPC`, `Cause.CE = 1`, `Cause.BD`, and `cycle_countdown`).
    pub(super) fn ensure_cu1_usable(&mut self, insn: DecodedInsn, was_in_delay_slot: bool) {
        if self.cu1_checked_in_block {
            return;
        }
        self.cu1_checked_in_block = true;
        let cold_label = self.ops.new_dynamic_label();
        dynasm!(self.ops
            ; .arch x64
            ; test DWORD [rbp + OFF_COP0_STATUS], COP0_STATUS_CU1
            ; jz =>cold_label
        );
        self.cold_stubs.push(ColdStub::Cu1Unusable {
            label: cold_label,
            insn,
            insns_before: self.unaccounted_insns,
            was_in_delay_slot,
            dirty_regs: self.regalloc.snapshot_dirty(),
        });
    }

    /// Lower `LWC1 ft, offset(rs)` (`opcode == 0x31`) via fastmem + VEH slow path.
    pub(super) fn emit_lwc1(
        &mut self,
        insn: DecodedInsn,
        rs: usize,
        ft: usize,
        simm16: i32,
        was_in_delay_slot: bool,
    ) {
        self.ensure_cu1_usable(insn, was_in_delay_slot);
        self.emit_fastmem_load(insn, rs, ft, simm16, SlowReadKind::Fpr, was_in_delay_slot);
    }

    /// Lower `SWC1 ft, offset(rs)` (`opcode == 0x39`) via fastmem + inline 4 KB SMC check.
    pub(super) fn emit_swc1(
        &mut self,
        insn: DecodedInsn,
        rs: usize,
        ft: usize,
        simm16: i32,
        was_in_delay_slot: bool,
    ) {
        self.ensure_cu1_usable(insn, was_in_delay_slot);
        self.emit_fastmem_store(insn, rs, ft, simm16, SlowWriteKind::Fpr, was_in_delay_slot);
    }

    /// Lower a linear `COP1` (`opcode == 0x11`, `fmt != 0x08`) instruction.
    pub(super) fn emit_cop1(&mut self, insn: DecodedInsn, was_in_delay_slot: bool) {
        let raw = insn.raw;
        let fmt = ((raw >> 21) & 0x1F) as usize;
        let ft = ((raw >> 16) & 0x1F) as usize;
        let fs = ((raw >> 11) & 0x1F) as usize;
        let fd = ((raw >> 6) & 0x1F) as usize;
        let funct = raw & 0x3F;

        match fmt {
            // MFC1 rt, fs (0x00)
            0x00 => {
                self.ensure_cu1_usable(insn, was_in_delay_slot);
                if ft != 0 {
                    let off = fpr_off(fs);
                    dynasm!(self.ops ; .arch x64 ; mov eax, DWORD [rbp + off]);
                    self.store_gpr_sext32_from_eax(ft);
                }
                self.unaccounted_insns += 1;
            }
            // CFC1 rt, fs (0x02): 0..=15 -> FCR0, 16..=31 -> FCR31
            0x02 => {
                self.ensure_cu1_usable(insn, was_in_delay_slot);
                if ft != 0 {
                    let off = if (fs & 16) == 0 { OFF_FCR0 } else { OFF_FCR31 };
                    dynasm!(self.ops ; .arch x64 ; mov eax, DWORD [rbp + off]);
                    self.store_gpr_sext32_from_eax(ft);
                }
                self.unaccounted_insns += 1;
            }
            // MTC1 rt, fs (0x04)
            0x04 => {
                self.ensure_cu1_usable(insn, was_in_delay_slot);
                self.load_gpr32_eax(ft);
                let off = fpr_off(fs);
                dynasm!(self.ops ; .arch x64 ; mov DWORD [rbp + off], eax);
                self.unaccounted_insns += 1;
            }
            // CTC1 rt, fs (0x06): only fs == 31 writes FCR31
            0x06 => {
                self.ensure_cu1_usable(insn, was_in_delay_slot);
                if fs == 31 {
                    self.load_gpr32_eax(ft);
                    dynasm!(self.ops
                        ; .arch x64
                        ; and eax, FCR31_WRITABLE_MASK as i32
                        ; or eax, EE_COP1_FCR31_DEFAULT as i32
                        ; mov DWORD [rbp + OFF_FCR31], eax
                    );
                }
                self.unaccounted_insns += 1;
            }
            // Single-precision `.S` (fmt == 0x10)
            0x10 => self.emit_cop1_s(insn, ft, fs, fd, funct, was_in_delay_slot),
            // Fixed-point `.W` (fmt == 0x14): CVT.S.W (0x20)
            0x14 if funct == 0x20 => {
                self.ensure_cu1_usable(insn, was_in_delay_slot);
                self.emit_cvt_s_w(fs, fd);
                self.unaccounted_insns += 1;
            }
            // Reserved COP1 fmt / funct -> fallback raises RI
            _ => self.emit_fallback(insn, was_in_delay_slot, false),
        }
    }

    /// Lower `CVT.S.W fd, fs` (`i32 -> PS2 f32` truncated toward zero, no `FCR31` change).
    fn emit_cvt_s_w(&mut self, fs: usize, fd: usize) {
        let src_off = fpr_off(fs);
        let dst_off = fpr_off(fd);
        if matches!(self.fpu_mode, JitFpuMode::FastHostClamp) {
            // Host MXCSR is already RTZ (`0xFFC0`), so `cvtsi2ss` matches `ps2float::cvt_s_w` bit-for-bit.
            dynasm!(self.ops
                ; .arch x64
                ; cvtsi2ss xmm0, DWORD [rbp + src_off]
                ; movss DWORD [rbp + dst_off], xmm0
            );
            return;
        }

        // Exact integer lowering strictly inside `{rax, rcx, rdx, xmm0}` (never touches regalloc
        // pool `rsi, rdi, r8..r11`, zero MXCSR dependency, 100% bit-exact for all `2^32` `i32`s).
        let done = self.ops.new_dynamic_label();
        let shift_right = self.ops.new_dynamic_label();
        let pack = self.ops.new_dynamic_label();
        dynasm!(self.ops
            ; .arch x64
            ; mov eax, DWORD [rbp + src_off]
            ; test eax, eax
            ; jz =>done
            ; mov edx, eax
            ; and edx, 0x8000_0000u32 as i32   // sign = w & 0x8000_0000
            ; movd xmm0, edx                   // save sign bit in xmm0
            ; mov ecx, eax
            ; sar ecx, 31
            ; xor eax, ecx
            ; sub eax, ecx                     // mag = w.unsigned_abs() (handles i32::MIN -> 0x8000_0000)
            ; bsr ecx, eax                     // msb in 0..=31
            ; lea edx, [rcx + 127]
            ; shl edx, 23                      // (127 + msb) << 23
            ; movd xmm1, edx
            ; por xmm0, xmm1                   // xmm0 = sign | ((127 + msb) << 23)
            ; cmp ecx, 23
            ; ja =>shift_right
            ; neg ecx
            ; add ecx, 23                      // 23 - msb
            ; shl eax, cl
            ; jmp =>pack
            ; =>shift_right
            ; sub ecx, 23                      // msb - 23
            ; shr eax, cl
            ; =>pack
            ; and eax, 0x007F_FFFF
            ; movd edx, xmm0
            ; or eax, edx
            ; =>done
            ; mov DWORD [rbp + dst_off], eax
        );
    }

    /// Lower `CVT.W.S fd, fs` (`PS2 f32 -> i32` truncated toward zero with exact sign-bit saturation).
    ///
    /// Guardrail #3: inspects the **source** float's sign bit whenever `cvttss2si` returns
    /// `0x8000_0000` (`+exp 0xFF` / `>= +2^31` -> `0x7FFF_FFFF`; `-2^31` / `-exp 0xFF` -> `0x8000_0000`).
    fn emit_cvt_w_s(&mut self, fs: usize, fd: usize) {
        let src_off = fpr_off(fs);
        let dst_off = fpr_off(fd);
        let done = self.ops.new_dynamic_label();
        dynasm!(self.ops
            ; .arch x64
            ; mov edx, DWORD [rbp + src_off]
            ; movd xmm0, edx
            ; cvttss2si eax, xmm0
            ; cmp eax, 0x8000_0000u32 as i32
            ; jne =>done
            ; test edx, edx
            ; js =>done
            ; mov eax, 0x7FFF_FFFF
            ; =>done
            ; mov DWORD [rbp + dst_off], eax
        );
    }

    /// Lower `MAX.S` (`is_max == true`) or `MIN.S` (`is_max == false`) via exact signed-magnitude
    /// integer ordering (`+0.0 > -0.0`, exponent `0xFF` ordered normally) + clear `FCR31` cause bits.
    fn emit_minmax_s(&mut self, fs: usize, ft: usize, fd: usize, is_max: bool) {
        let fs_off = fpr_off(fs);
        let ft_off = fpr_off(ft);
        let fd_off = fpr_off(fd);
        // Transform `x` -> `order(x) = x ^ ((x >> 31) & 0x7FFF_FFFF)` strictly using `{rax, rcx, rdx}` + xmm0/xmm1.
        dynasm!(self.ops
            ; .arch x64
            ; mov eax, DWORD [rbp + fs_off]
            ; mov edx, eax
            ; sar edx, 31
            ; and edx, 0x7FFF_FFFF
            ; xor edx, eax                     // edx = order(a)
            ; mov ecx, DWORD [rbp + ft_off]
            ; movd xmm0, ecx                   // save raw b in xmm0
            ; movd xmm1, eax                   // save raw a in xmm1
            ; mov eax, ecx
            ; sar eax, 31
            ; and eax, 0x7FFF_FFFF
            ; xor eax, ecx                     // eax = order(b)
            ; movd ecx, xmm0                   // ecx = raw b
            ; cmp edx, eax
            ; movd eax, xmm1                   // eax = raw a (doesn't touch flags!)
        );
        if is_max {
            dynasm!(self.ops ; .arch x64 ; cmovl eax, ecx);
        } else {
            dynasm!(self.ops ; .arch x64 ; cmovg eax, ecx);
        }
        dynasm!(self.ops
            ; .arch x64
            ; mov DWORD [rbp + fd_off], eax
            ; and DWORD [rbp + OFF_FCR31], FCR31_CAUSE_CLEAR_MASK
        );
    }

    /// Lower `C.EQ.S` (`0x32`), `C.LT.S` (`0x34`), `C.LE.S` (`0x36`) via exact denormal-to-`+0.0`
    /// flush + signed-magnitude comparison (updates only `FCR31.C`, never modifies `I/D/O/U`).
    fn emit_cmp_s(&mut self, fs: usize, ft: usize, funct: u32) {
        let fs_off = fpr_off(fs);
        let ft_off = fpr_off(ft);
        // Flush exponent-0 (denormal / ±0.0) to `+0.0` (`0`) so `+0.0 == -0.0` holds identically.
        dynasm!(self.ops
            ; .arch x64
            ; xor ecx, ecx
            ; mov eax, DWORD [rbp + fs_off]
            ; test eax, 0x7F80_0000
            ; cmovz eax, ecx
            ; mov edx, eax
            ; sar edx, 31
            ; and edx, 0x7FFF_FFFF
            ; xor edx, eax                     // edx = order(flush0(a))
            ; mov eax, DWORD [rbp + ft_off]
            ; test eax, 0x7F80_0000
            ; cmovz eax, ecx
            ; mov ecx, eax
            ; sar ecx, 31
            ; and ecx, 0x7FFF_FFFF
            ; xor ecx, eax                     // ecx = order(flush0(b))
            ; cmp edx, ecx
        );
        match funct {
            0x32 => dynasm!(self.ops ; .arch x64 ; sete al),
            0x34 => dynasm!(self.ops ; .arch x64 ; setl al),
            0x36 => dynasm!(self.ops ; .arch x64 ; setle al),
            _ => unreachable!(),
        }
        dynasm!(self.ops
            ; .arch x64
            ; movzx eax, al
            ; shl eax, 23
            ; mov ecx, DWORD [rbp + OFF_FCR31]
            ; and ecx, !FCR31_COND_BIT
            ; or ecx, eax
            ; mov DWORD [rbp + OFF_FCR31], ecx
        );
    }

    /// Call a pure value-returning 2-arg exact `ps2float` leaf helper `(a: u32, b: u32) -> u64`,
    /// writing `bits` to `[rbp + dst_off]` and merging `flags` into `FCR31`.
    fn emit_exact_fpu_binop(&mut self, helper: usize, a_off: i32, b_off: i32, dst_off: i32) {
        self.flush_and_invalidate_all_gprs();
        #[cfg(windows)]
        dynasm!(self.ops
            ; .arch x64
            ; mov ecx, DWORD [rbp + a_off]
            ; mov edx, DWORD [rbp + b_off]
        );
        #[cfg(not(windows))]
        dynasm!(self.ops
            ; .arch x64
            ; mov edi, DWORD [rbp + a_off]
            ; mov esi, DWORD [rbp + b_off]
        );
        self.emit_call_c_raw(helper);
        dynasm!(self.ops
            ; .arch x64
            ; mov DWORD [rbp + dst_off], eax
            ; shr rax, 32
            ; mov ecx, DWORD [rbp + OFF_FCR31]
            ; and ecx, FCR31_CAUSE_CLEAR_MASK
            ; or ecx, eax
            ; mov DWORD [rbp + OFF_FCR31], ecx
        );
    }

    /// Call a pure value-returning 1-arg exact `ps2float` leaf helper (`SQRT.S`).
    fn emit_exact_fpu_unary(&mut self, helper: usize, t_off: i32, dst_off: i32) {
        self.flush_and_invalidate_all_gprs();
        #[cfg(windows)]
        dynasm!(self.ops ; .arch x64 ; mov ecx, DWORD [rbp + t_off]);
        #[cfg(not(windows))]
        dynasm!(self.ops ; .arch x64 ; mov edi, DWORD [rbp + t_off]);
        self.emit_call_c_raw(helper);
        dynasm!(self.ops
            ; .arch x64
            ; mov DWORD [rbp + dst_off], eax
            ; shr rax, 32
            ; mov ecx, DWORD [rbp + OFF_FCR31]
            ; and ecx, FCR31_CAUSE_CLEAR_MASK
            ; or ecx, eax
            ; mov DWORD [rbp + OFF_FCR31], ecx
        );
    }

    /// Call a pure value-returning 3-arg exact `ps2float` leaf helper (`MADD.S`/`MSUB.S`).
    fn emit_exact_fpu_mac(&mut self, helper: usize, fs_off: i32, ft_off: i32, dst_off: i32) {
        self.flush_and_invalidate_all_gprs();
        #[cfg(windows)]
        dynasm!(self.ops
            ; .arch x64
            ; mov ecx, DWORD [rbp + OFF_FACC]
            ; mov edx, DWORD [rbp + fs_off]
            ; mov r8d, DWORD [rbp + ft_off]
        );
        #[cfg(not(windows))]
        dynasm!(self.ops
            ; .arch x64
            ; mov edi, DWORD [rbp + OFF_FACC]
            ; mov esi, DWORD [rbp + fs_off]
            ; mov edx, DWORD [rbp + ft_off]
        );
        self.emit_call_c_raw(helper);
        dynasm!(self.ops
            ; .arch x64
            ; mov DWORD [rbp + dst_off], eax
            ; shr rax, 32
            ; mov ecx, DWORD [rbp + OFF_FCR31]
            ; and ecx, FCR31_CAUSE_CLEAR_MASK
            ; or ecx, eax
            ; mov DWORD [rbp + OFF_FCR31], ecx
        );
    }

    /// Clamp a 32-bit float in `eax` from exponent `0xFF` (`NaN`/`±Inf`) to `(sign) | 0x7F7F_FFFF`
    /// and leave the clamped result in `Rx(xmm)` (`FastHostClamp` input/output sanitizer).
    fn emit_fast_clamp_from_mem(&mut self, xmm: u8, mem_off: i32) {
        let x = super::regalloc::HostXmm(xmm);
        // Branchless integer clamp strictly using `{rax, rcx, rdx}`:
        // Compute clamped fallback `edx` BEFORE `cmp` so `and`/`or` never clobber `ZF` for `cmove`!
        dynasm!(self.ops
            ; .arch x64
            ; mov eax, DWORD [rbp + mem_off]
            ; mov edx, eax
            ; and edx, 0x8000_0000u32 as i32
            ; or edx, 0x7F7F_FFFF
            ; mov ecx, eax
            ; and ecx, 0x7F80_0000
            ; cmp ecx, 0x7F80_0000
            ; cmove eax, edx
            ; movd Rx(x), eax
        );
    }

    /// Clamp `xmm0` (`NaN`/`±Inf` -> `(sign) | 0x7F7F_FFFF`) and store to `[rbp + dst_off]`.
    fn emit_fast_clamp_store_xmm0(&mut self, dst_off: i32) {
        dynasm!(self.ops
            ; .arch x64
            ; movd eax, xmm0
            ; mov edx, eax
            ; and edx, 0x8000_0000u32 as i32
            ; or edx, 0x7F7F_FFFF
            ; mov ecx, eax
            ; and ecx, 0x7F80_0000
            ; cmp ecx, 0x7F80_0000
            ; cmove eax, edx
            ; mov DWORD [rbp + dst_off], eax
            ; and DWORD [rbp + OFF_FCR31], FCR31_CAUSE_CLEAR_MASK
        );
    }

    fn emit_cop1_s(
        &mut self,
        insn: DecodedInsn,
        ft: usize,
        fs: usize,
        fd: usize,
        funct: u32,
        was_in_delay_slot: bool,
    ) {
        if !matches!(
            funct,
            0x00..=0x07
                | 0x16
                | 0x18..=0x1A
                | 0x1C..=0x1F
                | 0x24
                | 0x28
                | 0x29
                | 0x30
                | 0x32
                | 0x34
                | 0x36
        ) {
            self.emit_fallback(insn, was_in_delay_slot, false);
            return;
        }

        self.ensure_cu1_usable(insn, was_in_delay_slot);

        let fs_off = fpr_off(fs);
        let ft_off = fpr_off(ft);
        let fd_off = fpr_off(fd);

        match funct {
            // Always-exact ops (identical in both `Exact` and `FastHostClamp`)
            0x05 => {
                // ABS.S
                dynasm!(self.ops
                    ; .arch x64
                    ; mov eax, DWORD [rbp + fs_off]
                    ; and eax, 0x7FFF_FFFF
                    ; mov DWORD [rbp + fd_off], eax
                    ; and DWORD [rbp + OFF_FCR31], FCR31_CAUSE_CLEAR_MASK
                );
            }
            0x06 => {
                // MOV.S
                dynasm!(self.ops
                    ; .arch x64
                    ; mov eax, DWORD [rbp + fs_off]
                    ; mov DWORD [rbp + fd_off], eax
                );
            }
            0x07 => {
                // NEG.S
                dynasm!(self.ops
                    ; .arch x64
                    ; mov eax, DWORD [rbp + fs_off]
                    ; xor eax, 0x8000_0000u32 as i32
                    ; mov DWORD [rbp + fd_off], eax
                    ; and DWORD [rbp + OFF_FCR31], FCR31_CAUSE_CLEAR_MASK
                );
            }
            0x24 => self.emit_cvt_w_s(fs, fd),
            0x28 => self.emit_minmax_s(fs, ft, fd, true),
            0x29 => self.emit_minmax_s(fs, ft, fd, false),
            0x30 => {
                // C.F.S
                dynasm!(self.ops ; .arch x64 ; and DWORD [rbp + OFF_FCR31], !FCR31_COND_BIT);
            }
            0x32 | 0x34 | 0x36 => self.emit_cmp_s(fs, ft, funct),

            // Arithmetic ops specialized at compile time via `self.fpu_mode`
            0x00 | 0x01 | 0x02 | 0x03 | 0x04 | 0x16 | 0x18 | 0x19 | 0x1A | 0x1C | 0x1D | 0x1E
            | 0x1F => match self.fpu_mode {
                JitFpuMode::Exact => match funct {
                    0x00 => self.emit_exact_fpu_binop(
                        jit_fpu_add as *const () as usize,
                        fs_off,
                        ft_off,
                        fd_off,
                    ),
                    0x01 => self.emit_exact_fpu_binop(
                        jit_fpu_sub as *const () as usize,
                        fs_off,
                        ft_off,
                        fd_off,
                    ),
                    0x02 => self.emit_exact_fpu_binop(
                        jit_fpu_mul as *const () as usize,
                        fs_off,
                        ft_off,
                        fd_off,
                    ),
                    0x03 => self.emit_exact_fpu_binop(
                        jit_fpu_div as *const () as usize,
                        fs_off,
                        ft_off,
                        fd_off,
                    ),
                    0x04 => self.emit_exact_fpu_unary(
                        jit_fpu_sqrt as *const () as usize,
                        ft_off,
                        fd_off,
                    ),
                    0x16 => self.emit_exact_fpu_binop(
                        jit_fpu_rsqrt as *const () as usize,
                        fs_off,
                        ft_off,
                        fd_off,
                    ),
                    0x18 => self.emit_exact_fpu_binop(
                        jit_fpu_add as *const () as usize,
                        fs_off,
                        ft_off,
                        OFF_FACC,
                    ),
                    0x19 => self.emit_exact_fpu_binop(
                        jit_fpu_sub as *const () as usize,
                        fs_off,
                        ft_off,
                        OFF_FACC,
                    ),
                    0x1A => self.emit_exact_fpu_binop(
                        jit_fpu_mul as *const () as usize,
                        fs_off,
                        ft_off,
                        OFF_FACC,
                    ),
                    0x1C => self.emit_exact_fpu_mac(
                        jit_fpu_madd as *const () as usize,
                        fs_off,
                        ft_off,
                        fd_off,
                    ),
                    0x1D => self.emit_exact_fpu_mac(
                        jit_fpu_msub as *const () as usize,
                        fs_off,
                        ft_off,
                        fd_off,
                    ),
                    0x1E => self.emit_exact_fpu_mac(
                        jit_fpu_madd as *const () as usize,
                        fs_off,
                        ft_off,
                        OFF_FACC,
                    ),
                    0x1F => self.emit_exact_fpu_mac(
                        jit_fpu_msub as *const () as usize,
                        fs_off,
                        ft_off,
                        OFF_FACC,
                    ),
                    _ => unreachable!(),
                },
                JitFpuMode::FastHostClamp => match funct {
                    0x00 | 0x18 => {
                        let dst = if funct == 0x00 { fd_off } else { OFF_FACC };
                        self.emit_fast_clamp_from_mem(0, fs_off);
                        self.emit_fast_clamp_from_mem(1, ft_off);
                        dynasm!(self.ops ; .arch x64 ; addss xmm0, xmm1);
                        self.emit_fast_clamp_store_xmm0(dst);
                    }
                    0x01 | 0x19 => {
                        let dst = if funct == 0x01 { fd_off } else { OFF_FACC };
                        self.emit_fast_clamp_from_mem(0, fs_off);
                        self.emit_fast_clamp_from_mem(1, ft_off);
                        dynasm!(self.ops ; .arch x64 ; subss xmm0, xmm1);
                        self.emit_fast_clamp_store_xmm0(dst);
                    }
                    0x02 | 0x1A => {
                        let dst = if funct == 0x02 { fd_off } else { OFF_FACC };
                        self.emit_fast_clamp_from_mem(0, fs_off);
                        self.emit_fast_clamp_from_mem(1, ft_off);
                        dynasm!(self.ops ; .arch x64 ; mulss xmm0, xmm1);
                        self.emit_fast_clamp_store_xmm0(dst);
                    }
                    0x03 => {
                        // DIV.S: preserve exact sign on 0/0 or x/0 saturation via clamped inputs
                        let non_zero = self.ops.new_dynamic_label();
                        let done = self.ops.new_dynamic_label();
                        dynasm!(self.ops
                            ; .arch x64
                            ; mov eax, DWORD [rbp + ft_off]
                            ; test eax, 0x7F80_0000
                            ; jnz =>non_zero
                            ; xor eax, DWORD [rbp + fs_off]
                            ; and eax, 0x8000_0000u32 as i32
                            ; or eax, 0x7F7F_FFFF
                            ; mov DWORD [rbp + fd_off], eax
                            ; and DWORD [rbp + OFF_FCR31], FCR31_CAUSE_CLEAR_MASK
                            ; jmp =>done
                            ; =>non_zero
                        );
                        self.emit_fast_clamp_from_mem(0, fs_off);
                        self.emit_fast_clamp_from_mem(1, ft_off);
                        dynasm!(self.ops ; .arch x64 ; divss xmm0, xmm1);
                        self.emit_fast_clamp_store_xmm0(fd_off);
                        dynasm!(self.ops ; .arch x64 ; =>done);
                    }
                    0x04 => {
                        // SQRT.S: sqrt(|ft|)
                        self.emit_fast_clamp_from_mem(0, ft_off);
                        dynasm!(self.ops
                            ; .arch x64
                            ; movd eax, xmm0
                            ; and eax, 0x7FFF_FFFF
                            ; movd xmm0, eax
                            ; sqrtss xmm0, xmm0
                        );
                        self.emit_fast_clamp_store_xmm0(fd_off);
                    }
                    0x16 => {
                        // RSQRT.S: fs / sqrt(|ft|)
                        let non_zero = self.ops.new_dynamic_label();
                        let done = self.ops.new_dynamic_label();
                        dynasm!(self.ops
                            ; .arch x64
                            ; mov eax, DWORD [rbp + ft_off]
                            ; test eax, 0x7F80_0000
                            ; jnz =>non_zero
                            ; mov eax, DWORD [rbp + fs_off]
                            ; and eax, 0x8000_0000u32 as i32
                            ; or eax, 0x7F7F_FFFF
                            ; mov DWORD [rbp + fd_off], eax
                            ; and DWORD [rbp + OFF_FCR31], FCR31_CAUSE_CLEAR_MASK
                            ; jmp =>done
                            ; =>non_zero
                        );
                        self.emit_fast_clamp_from_mem(0, fs_off);
                        self.emit_fast_clamp_from_mem(1, ft_off);
                        dynasm!(self.ops
                            ; .arch x64
                            ; movd eax, xmm1
                            ; and eax, 0x7FFF_FFFF
                            ; movd xmm1, eax
                            ; sqrtss xmm1, xmm1
                            ; divss xmm0, xmm1
                        );
                        self.emit_fast_clamp_store_xmm0(fd_off);
                        dynasm!(self.ops ; .arch x64 ; =>done);
                    }
                    // Two-stage MADD/MSUB (`acc ± clamp(fs * ft)`), never fused FMA
                    0x1C..=0x1F => {
                        let dst = if funct == 0x1C || funct == 0x1D {
                            fd_off
                        } else {
                            OFF_FACC
                        };
                        let is_sub = funct == 0x1D || funct == 0x1F;
                        self.emit_fast_clamp_from_mem(1, fs_off);
                        self.emit_fast_clamp_from_mem(2, ft_off);
                        dynasm!(self.ops
                            ; .arch x64
                            ; mulss xmm1, xmm2
                            ; movd eax, xmm1
                            ; mov edx, eax
                            ; and edx, 0x8000_0000u32 as i32
                            ; or edx, 0x7F7F_FFFF
                            ; mov ecx, eax
                            ; and ecx, 0x7F80_0000
                            ; cmp ecx, 0x7F80_0000
                            ; cmove eax, edx
                            ; movd xmm1, eax
                        );
                        self.emit_fast_clamp_from_mem(0, OFF_FACC);
                        if is_sub {
                            dynasm!(self.ops ; .arch x64 ; subss xmm0, xmm1);
                        } else {
                            dynasm!(self.ops ; .arch x64 ; addss xmm0, xmm1);
                        }
                        self.emit_fast_clamp_store_xmm0(dst);
                    }
                    _ => unreachable!(),
                },
            },
            _ => unreachable!(),
        }

        self.unaccounted_insns += 1;
    }
}

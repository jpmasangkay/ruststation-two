//! Runtime-Dispatched `SSE2` -> `SSE4.1` -> `AVX2` Native x86-64 Lowering for R5900 `MMI`
//! (`opcode == 0x1C`).
//!
//! ABI & microarchitecture invariants:
//! - Uses ONLY volatile **`xmm0..xmm5`** (never touches Windows x64 callee-saved `xmm6..xmm15`).
//! - Uses strictly **128-bit `xmm`** encodings (even under `AVX2`) so upper 128-bit `ymm` halves
//!   are never dirtied — zero AVX-to-SSE transition stalls on Intel Coffee Lake / Tier A.
//! - Synchronizes cleanly with `GprRegAlloc` via `prepare_vec128_read` / `finish_vec128_write`.
//!
//! Clean-room references:
//! - `ps2tek` (`local/ps2tek/index.html` `#eeinstructions`)
//! - `crates/ps2-core/src/ee/mmi.rs` & `ps2autotests` (`tests/cpu/ee_simd/*.expected`)

use dynasmrt::{dynasm, DynasmApi, DynasmLabelApi};

use crate::decoder::DecodedInsn;
use crate::helpers::{jit_div1_signed, jit_div1_unsigned};

use super::emit::{
    gpr_off, BlockEmitter, OFF_HI_HI64, OFF_HI_LO64, OFF_LO_HI64, OFF_LO_LO64, OFF_SA,
};
use super::regalloc::HostXmm;

// Signed `i8` shuffle immediates for `dynasm!` (proc-macro rejects unsuffixed literals > 127).
const SHUF_88: i8 = 0x88u8 as i8;
const SHUF_C6: i8 = 0xC6u8 as i8;
const SHUF_C9: i8 = 0xC9u8 as i8;
const SHUF_D8: i8 = 0xD8u8 as i8;
const SHUF_DD: i8 = 0xDDu8 as i8;

impl BlockEmitter<'_> {
    #[inline]
    fn load_vec128_xmm(&mut self, xmm: u8, gpr: usize) {
        let x = HostXmm(xmm);
        if gpr == 0 {
            dynasm!(self.ops ; .arch x64 ; pxor Rx(x), Rx(x));
        } else {
            self.prepare_vec128_read(gpr);
            let off = gpr_off(gpr);
            dynasm!(self.ops ; .arch x64 ; movdqa Rx(x), [rbp + off]);
        }
    }

    #[inline]
    fn store_vec128_xmm(&mut self, gpr: usize, xmm: u8) {
        if gpr != 0 {
            let x = HostXmm(xmm);
            let off = gpr_off(gpr);
            dynasm!(self.ops ; .arch x64 ; movdqa [rbp + off], Rx(x));
            self.finish_vec128_write(gpr);
        }
    }

    /// Broadcast a 32-bit immediate into all 4 lanes of `Rx(xmm)`.
    #[inline]
    fn broadcast_u32_xmm(&mut self, xmm: u8, imm: u32) {
        let x = HostXmm(xmm);
        dynasm!(self.ops
            ; .arch x64
            ; mov eax, imm as i32
            ; movd Rx(x), eax
            ; pshufd Rx(x), Rx(x), 0x00
        );
    }

    /// Lower an `MMI` (`opcode == 0x1C`) instruction natively or via fallback for rare/reserved ops.
    pub(super) fn emit_mmi(&mut self, insn: DecodedInsn, was_in_delay_slot: bool) {
        let raw = insn.raw;
        let rs = ((raw >> 21) & 0x1F) as usize;
        let rt = ((raw >> 16) & 0x1F) as usize;
        let rd = ((raw >> 11) & 0x1F) as usize;
        let shamt = (raw >> 6) & 0x1F;
        let funct = raw & 0x3F;

        match funct {
            // MADD rd, rs, rt (0x00) / MADD1 rd, rs, rt (0x20)
            0x00 | 0x20 => {
                let (lo_off, hi_off) = if funct == 0x00 {
                    (OFF_LO_LO64, OFF_HI_LO64)
                } else {
                    (OFF_LO_HI64, OFF_HI_HI64)
                };
                self.load_gpr32_eax(rs);
                self.load_gpr32_ecx(rt);
                dynasm!(self.ops
                    ; .arch x64
                    ; movsxd rax, eax
                    ; movsxd rcx, ecx
                    ; imul rax, rcx
                    ; mov edx, DWORD [rbp + hi_off]
                    ; shl rdx, 32
                    ; mov ecx, DWORD [rbp + lo_off]
                    ; or rdx, rcx
                    ; add rax, rdx
                    ; mov rdx, rax
                    ; shr rdx, 32
                    ; movsxd rdx, edx
                    ; mov QWORD [rbp + hi_off], rdx
                    ; movsxd rcx, eax
                    ; mov QWORD [rbp + lo_off], rcx
                );
                self.store_gpr_sext32_from_eax(rd);
                self.unaccounted_insns += 1;
            }
            // MADDU rd, rs, rt (0x01) / MADDU1 rd, rs, rt (0x21)
            0x01 | 0x21 => {
                let (lo_off, hi_off) = if funct == 0x01 {
                    (OFF_LO_LO64, OFF_HI_LO64)
                } else {
                    (OFF_LO_HI64, OFF_HI_HI64)
                };
                self.load_gpr32_eax(rs);
                self.load_gpr32_ecx(rt);
                dynasm!(self.ops
                    ; .arch x64
                    ; imul rax, rcx
                    ; mov edx, DWORD [rbp + hi_off]
                    ; shl rdx, 32
                    ; mov ecx, DWORD [rbp + lo_off]
                    ; or rdx, rcx
                    ; add rax, rdx
                    ; mov rdx, rax
                    ; shr rdx, 32
                    ; movsxd rdx, edx
                    ; mov QWORD [rbp + hi_off], rdx
                    ; movsxd rcx, eax
                    ; mov QWORD [rbp + lo_off], rcx
                );
                self.store_gpr_sext32_from_eax(rd);
                self.unaccounted_insns += 1;
            }
            // PLZCW rd, rs (0x04)
            0x04 => {
                if rd != 0 {
                    // For each 32-bit word `w`: `inv = if (w as i32) < 0 { !w } else { w }`;
                    // `res = inv.leading_zeros() - 1` (`31` when `inv == 0`, else `30 - bsr(inv)`).
                    // Note: `cmovz` MUST execute immediately after `bsr` (before `sub` clobbers ZF).
                    self.load_gpr64_rax(rs);
                    dynasm!(self.ops
                        ; .arch x64
                        // Low word (bits 0..31) -> ecx
                        ; mov ecx, eax
                        ; mov edx, ecx
                        ; sar edx, 31
                        ; xor ecx, edx
                        ; bsr edx, ecx
                        ; mov ecx, -1
                        ; cmovz edx, ecx
                        ; mov ecx, 30
                        ; sub ecx, edx
                        // High word (bits 32..63) -> rax
                        ; shr rax, 32
                        ; mov edx, eax
                        ; sar edx, 31
                        ; xor eax, edx
                        ; bsr edx, eax
                        ; mov eax, -1
                        ; cmovz edx, eax
                        ; mov eax, 30
                        ; sub eax, edx
                        ; shl rax, 32
                        ; or rax, rcx
                    );
                    self.store_gpr64_from_rax(rd);
                }
                self.unaccounted_insns += 1;
            }
            // MMI0 (0x08)
            0x08 => self.emit_mmi0(insn, rs, rt, rd, shamt, was_in_delay_slot),
            // MMI2 (0x09)
            0x09 => self.emit_mmi2(insn, rs, rt, rd, shamt, was_in_delay_slot),
            // MFHI1 rd (0x10)
            0x10 => {
                if rd != 0 {
                    dynasm!(self.ops ; .arch x64 ; mov rax, QWORD [rbp + OFF_HI_HI64]);
                    self.store_gpr64_from_rax(rd);
                }
                self.unaccounted_insns += 1;
            }
            // MTHI1 rs (0x11)
            0x11 => {
                self.load_gpr64_rax(rs);
                dynasm!(self.ops ; .arch x64 ; mov QWORD [rbp + OFF_HI_HI64], rax);
                self.unaccounted_insns += 1;
            }
            // MFLO1 rd (0x12)
            0x12 => {
                if rd != 0 {
                    dynasm!(self.ops ; .arch x64 ; mov rax, QWORD [rbp + OFF_LO_HI64]);
                    self.store_gpr64_from_rax(rd);
                }
                self.unaccounted_insns += 1;
            }
            // MTLO1 rs (0x13)
            0x13 => {
                self.load_gpr64_rax(rs);
                dynasm!(self.ops ; .arch x64 ; mov QWORD [rbp + OFF_LO_HI64], rax);
                self.unaccounted_insns += 1;
            }
            // MULT1 rd, rs, rt (0x18)
            0x18 => {
                self.load_gpr32_eax(rs);
                self.load_gpr32_ecx(rt);
                dynasm!(self.ops
                    ; .arch x64
                    ; movsxd rax, eax
                    ; movsxd rcx, ecx
                    ; imul rax, rcx
                    ; mov rdx, rax
                    ; shr rdx, 32
                    ; movsxd rdx, edx
                    ; mov QWORD [rbp + OFF_HI_HI64], rdx
                    ; movsxd rcx, eax
                    ; mov QWORD [rbp + OFF_LO_HI64], rcx
                );
                self.store_gpr_sext32_from_eax(rd);
                self.unaccounted_insns += 1;
            }
            // MULTU1 rd, rs, rt (0x19)
            0x19 => {
                self.load_gpr32_eax(rs);
                self.load_gpr32_ecx(rt);
                dynasm!(self.ops
                    ; .arch x64
                    ; imul rax, rcx
                    ; mov rdx, rax
                    ; shr rdx, 32
                    ; movsxd rdx, edx
                    ; mov QWORD [rbp + OFF_HI_HI64], rdx
                    ; movsxd rcx, eax
                    ; mov QWORD [rbp + OFF_LO_HI64], rcx
                );
                self.store_gpr_sext32_from_eax(rd);
                self.unaccounted_insns += 1;
            }
            // DIV1 / DIVU1 (0x1A / 0x1B)
            0x1A | 0x1B => {
                let helper = if funct == 0x1A {
                    jit_div1_signed as *const () as usize
                } else {
                    jit_div1_unsigned as *const () as usize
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
            // MMI1 (0x28)
            0x28 => self.emit_mmi1(insn, rs, rt, rd, shamt, was_in_delay_slot),
            // MMI3 (0x29)
            0x29 => self.emit_mmi3(insn, rs, rt, rd, shamt, was_in_delay_slot),
            // PMFHL (0x30)
            0x30 => self.emit_pmfhl(insn, rd, shamt, was_in_delay_slot),
            // PMTHL.LW rs (0x31, shamt == 0)
            0x31 if shamt == 0 => {
                self.prepare_vec128_read(rs);
                if rs == 0 {
                    dynasm!(self.ops
                        ; .arch x64
                        ; mov DWORD [rbp + OFF_LO_LO64], 0
                        ; mov DWORD [rbp + OFF_HI_LO64], 0
                        ; mov DWORD [rbp + OFF_LO_HI64], 0
                        ; mov DWORD [rbp + OFF_HI_HI64], 0
                    );
                } else {
                    let off = gpr_off(rs);
                    dynasm!(self.ops
                        ; .arch x64
                        ; mov eax, DWORD [rbp + off]
                        ; mov DWORD [rbp + OFF_LO_LO64], eax
                        ; mov eax, DWORD [rbp + off + 4]
                        ; mov DWORD [rbp + OFF_HI_LO64], eax
                        ; mov eax, DWORD [rbp + off + 8]
                        ; mov DWORD [rbp + OFF_LO_HI64], eax
                        ; mov eax, DWORD [rbp + off + 12]
                        ; mov DWORD [rbp + OFF_HI_HI64], eax
                    );
                }
                self.unaccounted_insns += 1;
            }
            // PSLLH / PSRLH / PSRAH (0x34 / 0x36 / 0x37)
            0x34 | 0x36 | 0x37 => {
                if rd != 0 {
                    let s = (shamt & 0xF) as i8;
                    self.load_vec128_xmm(0, rt);
                    if s != 0 {
                        match funct {
                            0x34 => dynasm!(self.ops ; .arch x64 ; psllw xmm0, s),
                            0x36 => dynasm!(self.ops ; .arch x64 ; psrlw xmm0, s),
                            0x37 => dynasm!(self.ops ; .arch x64 ; psraw xmm0, s),
                            _ => unreachable!(),
                        }
                    }
                    self.store_vec128_xmm(rd, 0);
                }
                self.unaccounted_insns += 1;
            }
            // PSLLW / PSRLW / PSRAW (0x3C / 0x3E / 0x3F)
            0x3C | 0x3E | 0x3F => {
                if rd != 0 {
                    let s = shamt as i8;
                    self.load_vec128_xmm(0, rt);
                    if s != 0 {
                        match funct {
                            0x3C => dynasm!(self.ops ; .arch x64 ; pslld xmm0, s),
                            0x3E => dynasm!(self.ops ; .arch x64 ; psrld xmm0, s),
                            0x3F => dynasm!(self.ops ; .arch x64 ; psrad xmm0, s),
                            _ => unreachable!(),
                        }
                    }
                    self.store_vec128_xmm(rd, 0);
                }
                self.unaccounted_insns += 1;
            }
            _ => self.emit_fallback(insn, was_in_delay_slot, false),
        }
    }

    fn emit_mmi0(
        &mut self,
        insn: DecodedInsn,
        rs: usize,
        rt: usize,
        rd: usize,
        shamt: u32,
        was_in_delay_slot: bool,
    ) {
        if !matches!(
            shamt,
            0x00..=0x0A | 0x10..=0x1B | 0x1E | 0x1F
        ) {
            self.emit_fallback(insn, was_in_delay_slot, false);
            return;
        }
        if rd == 0 {
            self.unaccounted_insns += 1;
            return;
        }

        match shamt {
            // PADDW / PSUBW / PCGTW / PADDH / PSUBH / PCGTH / PMAXH / PADDB / PSUBB / PCGTB /
            // PADDSH / PSUBSH / PADDSB / PSUBSB
            0x00 | 0x01 | 0x02 | 0x04 | 0x05 | 0x06 | 0x07 | 0x08 | 0x09 | 0x0A | 0x14 | 0x15
            | 0x18 | 0x19 => {
                self.load_vec128_xmm(0, rs);
                self.load_vec128_xmm(1, rt);
                match shamt {
                    0x00 => dynasm!(self.ops ; .arch x64 ; paddd xmm0, xmm1),
                    0x01 => dynasm!(self.ops ; .arch x64 ; psubd xmm0, xmm1),
                    0x02 => dynasm!(self.ops ; .arch x64 ; pcmpgtd xmm0, xmm1),
                    0x04 => dynasm!(self.ops ; .arch x64 ; paddw xmm0, xmm1),
                    0x05 => dynasm!(self.ops ; .arch x64 ; psubw xmm0, xmm1),
                    0x06 => dynasm!(self.ops ; .arch x64 ; pcmpgtw xmm0, xmm1),
                    0x07 => dynasm!(self.ops ; .arch x64 ; pmaxsw xmm0, xmm1),
                    0x08 => dynasm!(self.ops ; .arch x64 ; paddb xmm0, xmm1),
                    0x09 => dynasm!(self.ops ; .arch x64 ; psubb xmm0, xmm1),
                    0x0A => dynasm!(self.ops ; .arch x64 ; pcmpgtb xmm0, xmm1),
                    0x14 => dynasm!(self.ops ; .arch x64 ; paddsw xmm0, xmm1),
                    0x15 => dynasm!(self.ops ; .arch x64 ; psubsw xmm0, xmm1),
                    0x18 => dynasm!(self.ops ; .arch x64 ; paddsb xmm0, xmm1),
                    0x19 => dynasm!(self.ops ; .arch x64 ; psubsb xmm0, xmm1),
                    _ => unreachable!(),
                }
                self.store_vec128_xmm(rd, 0);
            }
            // PMAXW (0x03) — runtime dispatched SSE4.1/AVX2 vs SSE2
            0x03 => {
                self.load_vec128_xmm(0, rs);
                self.load_vec128_xmm(1, rt);
                if self.features.avx2 {
                    dynasm!(self.ops ; .arch x64 ; vpmaxsd xmm0, xmm0, xmm1);
                } else if self.features.sse4_1 {
                    dynasm!(self.ops ; .arch x64 ; pmaxsd xmm0, xmm1);
                } else {
                    dynasm!(self.ops
                        ; .arch x64
                        ; movdqa xmm2, xmm0
                        ; pcmpgtd xmm2, xmm1
                        ; pand xmm0, xmm2
                        ; pandn xmm2, xmm1
                        ; por xmm0, xmm2
                    );
                }
                self.store_vec128_xmm(rd, 0);
            }
            // PADDSW (0x10) / PSUBSW (0x11) — exact branchless 32-bit signed saturation
            0x10 | 0x11 => {
                self.load_vec128_xmm(1, rs); // a
                self.load_vec128_xmm(2, rt); // b
                self.broadcast_u32_xmm(5, 0x7FFF_FFFF);
                if shamt == 0x10 {
                    // sum = a + b; ov_sign = ~(a ^ b) & (a ^ sum) (sign bit = 1 on signed overflow)
                    dynasm!(self.ops
                        ; .arch x64
                        ; movdqa xmm3, xmm1
                        ; paddd xmm3, xmm2      // xmm3 = sum
                        ; movdqa xmm4, xmm1
                        ; pxor xmm4, xmm2       // a ^ b
                        ; movdqa xmm0, xmm1
                        ; pxor xmm0, xmm3       // a ^ sum
                        ; pandn xmm4, xmm0      // xmm4 = ~(a ^ b) & (a ^ sum)
                    );
                } else {
                    // diff = a - b; ov_sign = (a ^ b) & (a ^ diff) (sign bit = 1 on signed overflow)
                    dynasm!(self.ops
                        ; .arch x64
                        ; movdqa xmm3, xmm1
                        ; psubd xmm3, xmm2      // xmm3 = diff
                        ; movdqa xmm4, xmm1
                        ; pxor xmm4, xmm2       // a ^ b
                        ; movdqa xmm0, xmm1
                        ; pxor xmm0, xmm3       // a ^ diff
                        ; pand xmm4, xmm0       // xmm4 = (a ^ b) & (a ^ diff)
                    );
                }
                // sat = (a >> 31) ^ 0x7FFF_FFFF  (+ -> 0x7FFF_FFFF, - -> 0x8000_0000)
                dynasm!(self.ops
                    ; .arch x64
                    ; psrad xmm1, 31
                    ; pxor xmm1, xmm5           // xmm1 = sat
                    ; psrad xmm4, 31            // xmm4 = all-1s mask on overflow lanes
                );
                if self.features.sse4_1 {
                    dynasm!(self.ops
                        ; .arch x64
                        ; movdqa xmm0, xmm4
                        ; movdqa xmm2, xmm3
                        ; pblendvb xmm2, xmm1   // implicitly uses xmm0 as blend mask
                    );
                    self.store_vec128_xmm(rd, 2);
                } else {
                    dynasm!(self.ops
                        ; .arch x64
                        ; pand xmm1, xmm4
                        ; pandn xmm4, xmm3
                        ; por xmm1, xmm4
                    );
                    self.store_vec128_xmm(rd, 1);
                }
            }
            // PEXTLW / PEXTLH / PEXTLB (0x12 / 0x16 / 0x1A): even lanes from `rt`, odd from `rs`
            0x12 | 0x16 | 0x1A => {
                self.load_vec128_xmm(0, rt);
                self.load_vec128_xmm(1, rs);
                match shamt {
                    0x12 => dynasm!(self.ops ; .arch x64 ; punpckldq xmm0, xmm1),
                    0x16 => dynasm!(self.ops ; .arch x64 ; punpcklwd xmm0, xmm1),
                    0x1A => dynasm!(self.ops ; .arch x64 ; punpcklbw xmm0, xmm1),
                    _ => unreachable!(),
                }
                self.store_vec128_xmm(rd, 0);
            }
            // PPACW (0x13): [rt.w0, rt.w2, rs.w0, rs.w2]
            0x13 => {
                self.load_vec128_xmm(0, rt);
                self.load_vec128_xmm(1, rs);
                dynasm!(self.ops ; .arch x64 ; shufps xmm0, xmm1, SHUF_88);
                self.store_vec128_xmm(rd, 0);
            }
            // PPACH (0x17): [rt.h0, rt.h2, rt.h4, rt.h6, rs.h0, rs.h2, rs.h4, rs.h6]
            0x17 => {
                self.load_vec128_xmm(0, rt);
                self.load_vec128_xmm(1, rs);
                dynasm!(self.ops
                    ; .arch x64
                    ; pslld xmm0, 16
                    ; psrad xmm0, 16
                    ; pslld xmm1, 16
                    ; psrad xmm1, 16
                    ; packssdw xmm0, xmm1
                );
                self.store_vec128_xmm(rd, 0);
            }
            // PPACB (0x1B): [rt.b0, rt.b2, ..., rt.b14, rs.b0, ..., rs.b14]
            0x1B => {
                self.load_vec128_xmm(0, rt);
                self.load_vec128_xmm(1, rs);
                self.broadcast_u32_xmm(2, 0x00FF_00FF);
                dynasm!(self.ops
                    ; .arch x64
                    ; pand xmm0, xmm2
                    ; pand xmm1, xmm2
                    ; packuswb xmm0, xmm1
                );
                self.store_vec128_xmm(rd, 0);
            }
            // PEXT5 (0x1E)
            0x1E => {
                self.load_vec128_xmm(0, rt);
                self.broadcast_u32_xmm(4, 0x0000_00F8);
                dynasm!(self.ops
                    ; .arch x64
                    ; movdqa xmm1, xmm0
                    ; pslld xmm1, 3
                    ; pand xmm1, xmm4          // R: bits 3..7
                    ; movdqa xmm2, xmm0
                    ; pslld xmm2, 6
                    ; pslld xmm4, 8            // 0x0000_F800
                    ; pand xmm2, xmm4          // G: bits 11..15
                    ; por xmm1, xmm2
                    ; movdqa xmm2, xmm0
                    ; pslld xmm2, 9
                    ; pslld xmm4, 8            // 0x00F8_0000
                    ; pand xmm2, xmm4          // B: bits 19..23
                    ; por xmm1, xmm2
                    ; pslld xmm0, 16
                );
                self.broadcast_u32_xmm(4, 0x8000_0000);
                dynasm!(self.ops
                    ; .arch x64
                    ; pand xmm0, xmm4          // A: bit 31
                    ; por xmm1, xmm0
                );
                self.store_vec128_xmm(rd, 1);
            }
            // PPAC5 (0x1F)
            0x1F => {
                self.load_vec128_xmm(0, rt);
                self.broadcast_u32_xmm(4, 0x0000_001F);
                dynasm!(self.ops
                    ; .arch x64
                    ; movdqa xmm1, xmm0
                    ; psrld xmm1, 3
                    ; pand xmm1, xmm4          // R: bits 0..4
                    ; movdqa xmm2, xmm0
                    ; psrld xmm2, 6
                    ; pslld xmm4, 5            // 0x0000_03E0
                    ; pand xmm2, xmm4          // G: bits 5..9
                    ; por xmm1, xmm2
                    ; movdqa xmm2, xmm0
                    ; psrld xmm2, 9
                    ; pslld xmm4, 5            // 0x0000_7C00
                    ; pand xmm2, xmm4          // B: bits 10..14
                    ; por xmm1, xmm2
                    ; psrld xmm0, 16
                );
                self.broadcast_u32_xmm(4, 0x0000_8000);
                dynasm!(self.ops
                    ; .arch x64
                    ; pand xmm0, xmm4          // A: bit 15
                    ; por xmm1, xmm0
                );
                self.store_vec128_xmm(rd, 1);
            }
            _ => unreachable!(),
        }
        self.unaccounted_insns += 1;
    }

    fn emit_mmi1(
        &mut self,
        insn: DecodedInsn,
        rs: usize,
        rt: usize,
        rd: usize,
        shamt: u32,
        was_in_delay_slot: bool,
    ) {
        if !matches!(
            shamt,
            0x01..=0x07 | 0x0A | 0x10..=0x12 | 0x14..=0x16 | 0x18..=0x1B
        ) {
            self.emit_fallback(insn, was_in_delay_slot, false);
            return;
        }
        if rd == 0 {
            self.unaccounted_insns += 1;
            return;
        }

        match shamt {
            // PABSW (0x01) — saturates `i32::MIN` (`0x8000_0000`) to `i32::MAX` (`0x7FFF_FFFF`)
            0x01 => {
                self.load_vec128_xmm(0, rt);
                if self.features.avx2 {
                    dynasm!(self.ops
                        ; .arch x64
                        ; vpabsd xmm0, xmm0
                        ; vpsrad xmm1, xmm0, 31
                        ; vpaddd xmm0, xmm0, xmm1
                    );
                } else if self.features.ssse3 {
                    dynasm!(self.ops
                        ; .arch x64
                        ; pabsd xmm0, xmm0
                        ; movdqa xmm1, xmm0
                        ; psrad xmm1, 31
                        ; paddd xmm0, xmm1
                    );
                } else {
                    dynasm!(self.ops
                        ; .arch x64
                        ; movdqa xmm1, xmm0
                        ; psrad xmm1, 31
                        ; pxor xmm0, xmm1
                        ; psubd xmm0, xmm1
                        ; movdqa xmm1, xmm0
                        ; psrad xmm1, 31
                        ; paddd xmm0, xmm1
                    );
                }
                self.store_vec128_xmm(rd, 0);
            }
            // PABSH (0x05) — saturates `i16::MIN` (`0x8000`) to `i16::MAX` (`0x7FFF`)
            0x05 => {
                self.load_vec128_xmm(0, rt);
                if self.features.avx2 {
                    dynasm!(self.ops
                        ; .arch x64
                        ; vpabsw xmm0, xmm0
                        ; vpsraw xmm1, xmm0, 15
                        ; vpaddw xmm0, xmm0, xmm1
                    );
                } else if self.features.ssse3 {
                    dynasm!(self.ops
                        ; .arch x64
                        ; pabsw xmm0, xmm0
                        ; movdqa xmm1, xmm0
                        ; psraw xmm1, 15
                        ; paddw xmm0, xmm1
                    );
                } else {
                    dynasm!(self.ops
                        ; .arch x64
                        ; movdqa xmm1, xmm0
                        ; psraw xmm1, 15
                        ; pxor xmm0, xmm1
                        ; psubw xmm0, xmm1
                        ; movdqa xmm1, xmm0
                        ; psraw xmm1, 15
                        ; paddw xmm0, xmm1
                    );
                }
                self.store_vec128_xmm(rd, 0);
            }
            // PCEQW / PCEQH / PMINH / PCEQB / PADDUH / PSUBUH / PADDUB / PSUBUB
            0x02 | 0x06 | 0x07 | 0x0A | 0x14 | 0x15 | 0x18 | 0x19 => {
                self.load_vec128_xmm(0, rs);
                self.load_vec128_xmm(1, rt);
                match shamt {
                    0x02 => dynasm!(self.ops ; .arch x64 ; pcmpeqd xmm0, xmm1),
                    0x06 => dynasm!(self.ops ; .arch x64 ; pcmpeqw xmm0, xmm1),
                    0x07 => dynasm!(self.ops ; .arch x64 ; pminsw xmm0, xmm1),
                    0x0A => dynasm!(self.ops ; .arch x64 ; pcmpeqb xmm0, xmm1),
                    0x14 => dynasm!(self.ops ; .arch x64 ; paddusw xmm0, xmm1),
                    0x15 => dynasm!(self.ops ; .arch x64 ; psubusw xmm0, xmm1),
                    0x18 => dynasm!(self.ops ; .arch x64 ; paddusb xmm0, xmm1),
                    0x19 => dynasm!(self.ops ; .arch x64 ; psubusb xmm0, xmm1),
                    _ => unreachable!(),
                }
                self.store_vec128_xmm(rd, 0);
            }
            // PMINW (0x03) — runtime dispatched SSE4.1/AVX2 vs SSE2
            0x03 => {
                self.load_vec128_xmm(0, rs);
                self.load_vec128_xmm(1, rt);
                if self.features.avx2 {
                    dynasm!(self.ops ; .arch x64 ; vpminsd xmm0, xmm0, xmm1);
                } else if self.features.sse4_1 {
                    dynasm!(self.ops ; .arch x64 ; pminsd xmm0, xmm1);
                } else {
                    dynasm!(self.ops
                        ; .arch x64
                        ; movdqa xmm2, xmm1
                        ; pcmpgtd xmm2, xmm0
                        ; pand xmm0, xmm2
                        ; pandn xmm2, xmm1
                        ; por xmm0, xmm2
                    );
                }
                self.store_vec128_xmm(rd, 0);
            }
            // PADSBH (0x04): low 4 halfwords = rs - rt, high 4 halfwords = rs + rt
            0x04 => {
                self.load_vec128_xmm(0, rs);
                self.load_vec128_xmm(1, rt);
                dynasm!(self.ops
                    ; .arch x64
                    ; movdqa xmm2, xmm0
                    ; psubw xmm0, xmm1
                    ; paddw xmm2, xmm1
                    ; shufpd xmm0, xmm2, 0x02 // low 64 of xmm0, high 64 of xmm2
                );
                self.store_vec128_xmm(rd, 0);
            }
            // PADDUW (0x10) — unsigned 32-bit saturating add
            0x10 => {
                self.load_vec128_xmm(0, rs); // a
                self.load_vec128_xmm(1, rt); // b
                if self.features.avx2 {
                    dynasm!(self.ops
                        ; .arch x64
                        ; vpcmpeqd xmm2, xmm2, xmm2
                        ; vpxor xmm2, xmm0, xmm2      // ~a
                        ; vpminud xmm1, xmm1, xmm2    // min(b, ~a)
                        ; vpaddd xmm0, xmm0, xmm1     // a + min(b, ~a)
                    );
                } else if self.features.sse4_1 {
                    dynasm!(self.ops
                        ; .arch x64
                        ; pcmpeqd xmm2, xmm2
                        ; pxor xmm2, xmm0             // ~a
                        ; pminud xmm1, xmm2           // min(b, ~a)
                        ; paddd xmm0, xmm1
                    );
                } else {
                    // SSE2: unsigned compare via sign-bit flip (`x ^ 0x8000_0000`)
                    self.broadcast_u32_xmm(3, 0x8000_0000);
                    dynasm!(self.ops
                        ; .arch x64
                        ; pcmpeqd xmm2, xmm2
                        ; pxor xmm2, xmm0             // ~a
                        ; movdqa xmm4, xmm1
                        ; pxor xmm4, xmm3             // b ^ sign
                        ; movdqa xmm5, xmm2
                        ; pxor xmm5, xmm3             // (~a) ^ sign
                        ; pcmpgtd xmm4, xmm5          // mask = (b >_u ~a)
                        ; pand xmm2, xmm4
                        ; pandn xmm4, xmm1
                        ; por xmm2, xmm4              // min_u(b, ~a)
                        ; paddd xmm0, xmm2
                    );
                }
                self.store_vec128_xmm(rd, 0);
            }
            // PSUBUW (0x11) — unsigned 32-bit saturating sub
            0x11 => {
                self.load_vec128_xmm(0, rs); // a
                self.load_vec128_xmm(1, rt); // b
                if self.features.avx2 {
                    dynasm!(self.ops
                        ; .arch x64
                        ; vpmaxud xmm0, xmm0, xmm1
                        ; vpsubd xmm0, xmm0, xmm1
                    );
                } else if self.features.sse4_1 {
                    dynasm!(self.ops
                        ; .arch x64
                        ; pmaxud xmm0, xmm1
                        ; psubd xmm0, xmm1
                    );
                } else {
                    self.broadcast_u32_xmm(3, 0x8000_0000);
                    dynasm!(self.ops
                        ; .arch x64
                        ; movdqa xmm2, xmm0
                        ; pxor xmm2, xmm3             // a ^ sign
                        ; movdqa xmm4, xmm1
                        ; pxor xmm4, xmm3             // b ^ sign
                        ; pcmpgtd xmm2, xmm4          // mask = (a >_u b)
                        ; psubd xmm0, xmm1
                        ; pand xmm0, xmm2             // zero out underflowing lanes
                    );
                }
                self.store_vec128_xmm(rd, 0);
            }
            // PEXTUW / PEXTUH / PEXTUB (0x12 / 0x16 / 0x1A)
            0x12 | 0x16 | 0x1A => {
                self.load_vec128_xmm(0, rt);
                self.load_vec128_xmm(1, rs);
                match shamt {
                    0x12 => dynasm!(self.ops ; .arch x64 ; punpckhdq xmm0, xmm1),
                    0x16 => dynasm!(self.ops ; .arch x64 ; punpckhwd xmm0, xmm1),
                    0x1A => dynasm!(self.ops ; .arch x64 ; punpckhbw xmm0, xmm1),
                    _ => unreachable!(),
                }
                self.store_vec128_xmm(rd, 0);
            }
            // QFSRV (0x1B): `(rt >> (sa*8)) | (rs << (128 - sa*8))` via 32-byte stack window
            0x1B => {
                self.load_vec128_xmm(0, rt);
                self.load_vec128_xmm(1, rs);
                dynasm!(self.ops
                    ; .arch x64
                    ; sub rsp, 40
                    ; movdqu [rsp + 0], xmm0
                    ; movdqu [rsp + 16], xmm1
                    ; mov eax, DWORD [rbp + OFF_SA]
                    ; and eax, 0xF
                    ; movdqu xmm0, [rsp + rax]
                    ; add rsp, 40
                );
                self.store_vec128_xmm(rd, 0);
            }
            _ => unreachable!(),
        }
        self.unaccounted_insns += 1;
    }

    /// Compute 8 exact 32-bit signed halfword products `a.i16[i] * b.i16[i]` into
    /// `xmm2 = [p0, p1, p2, p3]` and `xmm4 = [p4, p5, p6, p7]` (clobbers `xmm0..xmm4`).
    fn emit_mul8_i16_to_i32(&mut self, rs: usize, rt: usize) {
        self.load_vec128_xmm(0, rs);
        self.load_vec128_xmm(1, rt);
        dynasm!(self.ops
            ; .arch x64
            ; movdqa xmm2, xmm0
            ; pmullw xmm2, xmm1      // low 16 bits of p0..p7
            ; movdqa xmm3, xmm0
            ; pmulhw xmm3, xmm1      // high 16 bits of p0..p7
            ; movdqa xmm4, xmm2
            ; punpcklwd xmm2, xmm3   // [p0, p1, p2, p3]
            ; punpckhwd xmm4, xmm3   // [p4, p5, p6, p7]
        );
    }

    fn emit_mmi2(
        &mut self,
        insn: DecodedInsn,
        rs: usize,
        rt: usize,
        rd: usize,
        shamt: u32,
        was_in_delay_slot: bool,
    ) {
        match shamt {
            // PMADDW (0x00) / PMSUBW (0x04) / PMULTW (0x0C)
            0x00 | 0x04 | 0x0C => {
                self.emit_pmul_word_pair(rs, rt, rd, shamt, true);
                self.unaccounted_insns += 1;
            }
            // PSLLVW (0x02) / PSRLVW (0x03) — 2 lanes (w0, w2) sign-extended to 64 bits
            0x02 | 0x03 => {
                if rd != 0 {
                    self.emit_pshift_vw(rs, rt, rd, shamt);
                }
                self.unaccounted_insns += 1;
            }
            // PMFHI (0x08) / PMFLO (0x09)
            0x08 | 0x09 => {
                if rd != 0 {
                    let src_off = if shamt == 0x08 {
                        OFF_HI_LO64
                    } else {
                        OFF_LO_LO64
                    };
                    dynasm!(self.ops ; .arch x64 ; movdqa xmm0, [rbp + src_off]);
                    self.store_vec128_xmm(rd, 0);
                }
                self.unaccounted_insns += 1;
            }
            // PINTH (0x0A): even lanes = rt.h[0..4], odd lanes = rs.h[4..8]
            0x0A => {
                if rd != 0 {
                    self.load_vec128_xmm(0, rt);
                    self.load_vec128_xmm(1, rs);
                    dynasm!(self.ops
                        ; .arch x64
                        ; psrldq xmm1, 8
                        ; punpcklwd xmm0, xmm1
                    );
                    self.store_vec128_xmm(rd, 0);
                }
                self.unaccounted_insns += 1;
            }
            // PCPYLD (0x0E): [rt.lo64, rs.lo64]
            0x0E => {
                if rd != 0 {
                    self.load_vec128_xmm(0, rt);
                    self.load_vec128_xmm(1, rs);
                    dynasm!(self.ops ; .arch x64 ; punpcklqdq xmm0, xmm1);
                    self.store_vec128_xmm(rd, 0);
                }
                self.unaccounted_insns += 1;
            }
            // PMADDH (0x10) / PMSUBH (0x14)
            0x10 | 0x14 => {
                self.emit_mul8_i16_to_i32(rs, rt);
                // delta_lo = [p0, p1, p4, p5], delta_hi = [p2, p3, p6, p7]
                dynasm!(self.ops
                    ; .arch x64
                    ; movdqa xmm0, xmm2
                    ; punpcklqdq xmm0, xmm4
                    ; movdqa xmm1, xmm2
                    ; punpckhqdq xmm1, xmm4
                    ; movdqa xmm2, [rbp + OFF_LO_LO64]
                    ; movdqa xmm3, [rbp + OFF_HI_LO64]
                );
                if shamt == 0x10 {
                    dynasm!(self.ops
                        ; .arch x64
                        ; paddd xmm2, xmm0
                        ; paddd xmm3, xmm1
                    );
                } else {
                    dynasm!(self.ops
                        ; .arch x64
                        ; psubd xmm2, xmm0
                        ; psubd xmm3, xmm1
                    );
                }
                dynasm!(self.ops
                    ; .arch x64
                    ; movdqa [rbp + OFF_LO_LO64], xmm2
                    ; movdqa [rbp + OFF_HI_LO64], xmm3
                );
                if rd != 0 {
                    // rd = [LO.w0, HI.w0, LO.w2, HI.w2]
                    dynasm!(self.ops
                        ; .arch x64
                        ; shufps xmm2, xmm3, SHUF_88
                        ; pshufd xmm2, xmm2, SHUF_D8
                    );
                    self.store_vec128_xmm(rd, 2);
                }
                self.unaccounted_insns += 1;
            }
            // PHMADH (0x11)
            0x11 => {
                self.emit_mul8_i16_to_i32(rs, rt);
                // xmm0 = a, xmm1 = b, xmm2 = [p0,p1,p2,p3], xmm4 = [p4,p5,p6,p7]
                dynasm!(self.ops
                    ; .arch x64
                    ; pmaddwd xmm0, xmm1       // r = [p0+p1, p2+p3, p4+p5, p6+p7]
                    ; shufps xmm2, xmm4, SHUF_DD  // p_odd = [p1, p3, p5, p7]
                    ; pshufd xmm3, xmm0, SHUF_D8  // [r0, r2, r1, r3]
                    ; pshufd xmm2, xmm2, SHUF_D8  // [p1, p5, p3, p7]
                    ; movdqa xmm4, xmm3
                    ; punpckldq xmm3, xmm2     // LO = [r0, p1, r2, p5]
                    ; punpckhdq xmm4, xmm2     // HI = [r1, p3, r3, p7]
                    ; movdqa [rbp + OFF_LO_LO64], xmm3
                    ; movdqa [rbp + OFF_HI_LO64], xmm4
                );
                self.store_vec128_xmm(rd, 0);
                self.unaccounted_insns += 1;
            }
            // PAND (0x12) / PXOR (0x13)
            0x12 | 0x13 => {
                if rd != 0 {
                    self.load_vec128_xmm(0, rs);
                    self.load_vec128_xmm(1, rt);
                    if shamt == 0x12 {
                        dynasm!(self.ops ; .arch x64 ; pand xmm0, xmm1);
                    } else {
                        dynasm!(self.ops ; .arch x64 ; pxor xmm0, xmm1);
                    }
                    self.store_vec128_xmm(rd, 0);
                }
                self.unaccounted_insns += 1;
            }
            // PHMSBH (0x15) — upper words of LO/HI hold `!p[2*i+1]` (`mmi.rs` L870-871)
            0x15 => {
                self.emit_mul8_i16_to_i32(rs, rt);
                dynasm!(self.ops
                    ; .arch x64
                    ; movdqa xmm0, xmm2
                    ; shufps xmm0, xmm4, SHUF_88  // p_even = [p0, p2, p4, p6]
                    ; shufps xmm2, xmm4, SHUF_DD  // p_odd  = [p1, p3, p5, p7]
                    ; movdqa xmm1, xmm2
                    ; psubd xmm1, xmm0         // r = [p1-p0, p3-p2, p5-p4, p7-p6]
                    ; pcmpeqd xmm5, xmm5
                    ; pxor xmm2, xmm5          // !p_odd = [!p1, !p3, !p5, !p7]
                    ; pshufd xmm3, xmm1, SHUF_D8  // [r0, r2, r1, r3]
                    ; pshufd xmm2, xmm2, SHUF_D8  // [!p1, !p5, !p3, !p7]
                    ; movdqa xmm4, xmm3
                    ; punpckldq xmm3, xmm2     // LO = [r0, !p1, r2, !p5]
                    ; punpckhdq xmm4, xmm2     // HI = [r1, !p3, r3, !p7]
                    ; movdqa [rbp + OFF_LO_LO64], xmm3
                    ; movdqa [rbp + OFF_HI_LO64], xmm4
                );
                self.store_vec128_xmm(rd, 1);
                self.unaccounted_insns += 1;
            }
            // PEXEH (0x1A) / PREVH (0x1B) / PEXEW (0x1E) / PROT3W (0x1F)
            0x1A | 0x1B | 0x1E | 0x1F => {
                if rd != 0 {
                    self.load_vec128_xmm(0, rt);
                    match shamt {
                        0x1A => dynasm!(self.ops
                            ; .arch x64
                            ; pshuflw xmm0, xmm0, SHUF_C6
                            ; pshufhw xmm0, xmm0, SHUF_C6
                        ),
                        0x1B => dynasm!(self.ops
                            ; .arch x64
                            ; pshuflw xmm0, xmm0, 0x1B
                            ; pshufhw xmm0, xmm0, 0x1B
                        ),
                        0x1E => dynasm!(self.ops ; .arch x64 ; pshufd xmm0, xmm0, SHUF_C6),
                        0x1F => dynasm!(self.ops ; .arch x64 ; pshufd xmm0, xmm0, SHUF_C9),
                        _ => unreachable!(),
                    }
                    self.store_vec128_xmm(rd, 0);
                }
                self.unaccounted_insns += 1;
            }
            // PMULTH (0x1C)
            0x1C => {
                self.emit_mul8_i16_to_i32(rs, rt);
                dynasm!(self.ops
                    ; .arch x64
                    ; movdqa xmm0, xmm2
                    ; punpcklqdq xmm0, xmm4    // LO = [p0, p1, p4, p5]
                    ; movdqa xmm1, xmm2
                    ; punpckhqdq xmm1, xmm4    // HI = [p2, p3, p6, p7]
                    ; movdqa [rbp + OFF_LO_LO64], xmm0
                    ; movdqa [rbp + OFF_HI_LO64], xmm1
                );
                if rd != 0 {
                    dynasm!(self.ops ; .arch x64 ; shufps xmm2, xmm4, SHUF_88);
                    self.store_vec128_xmm(rd, 2);
                }
                self.unaccounted_insns += 1;
            }
            // PDIVW (0x0D), PDIVBW (0x1D), reserved
            _ => self.emit_fallback(insn, was_in_delay_slot, false),
        }
    }

    fn emit_mmi3(
        &mut self,
        insn: DecodedInsn,
        rs: usize,
        rt: usize,
        rd: usize,
        shamt: u32,
        was_in_delay_slot: bool,
    ) {
        match shamt {
            // PMADDUW (0x00) / PMULTUW (0x0C)
            0x00 | 0x0C => {
                self.emit_pmul_word_pair(rs, rt, rd, shamt, false);
                self.unaccounted_insns += 1;
            }
            // PSRAVW (0x03) — 2 lanes (w0, w2) arithmetic right shift sign-extended to 64 bits
            0x03 => {
                if rd != 0 {
                    self.emit_pshift_vw(rs, rt, rd, 0x13);
                }
                self.unaccounted_insns += 1;
            }
            // PMTHI (0x08) / PMTLO (0x09)
            0x08 | 0x09 => {
                let dst_off = if shamt == 0x08 {
                    OFF_HI_LO64
                } else {
                    OFF_LO_LO64
                };
                self.load_vec128_xmm(0, rs);
                dynasm!(self.ops ; .arch x64 ; movdqa [rbp + dst_off], xmm0);
                self.unaccounted_insns += 1;
            }
            // PINTEH (0x0A): even halfwords from `rt` in even slots, `rs` in odd slots
            0x0A => {
                if rd != 0 {
                    self.load_vec128_xmm(0, rt);
                    self.load_vec128_xmm(1, rs);
                    self.broadcast_u32_xmm(2, 0x0000_FFFF);
                    dynasm!(self.ops
                        ; .arch x64
                        ; pand xmm0, xmm2
                        ; pslld xmm1, 16
                        ; por xmm0, xmm1
                    );
                    self.store_vec128_xmm(rd, 0);
                }
                self.unaccounted_insns += 1;
            }
            // PCPYUD (0x0E): [rs.hi64, rt.hi64]
            0x0E => {
                if rd != 0 {
                    self.load_vec128_xmm(0, rs);
                    self.load_vec128_xmm(1, rt);
                    dynasm!(self.ops ; .arch x64 ; punpckhqdq xmm0, xmm1);
                    self.store_vec128_xmm(rd, 0);
                }
                self.unaccounted_insns += 1;
            }
            // POR (0x12) / PNOR (0x13)
            0x12 | 0x13 => {
                if rd != 0 {
                    self.load_vec128_xmm(0, rs);
                    self.load_vec128_xmm(1, rt);
                    dynasm!(self.ops ; .arch x64 ; por xmm0, xmm1);
                    if shamt == 0x13 {
                        dynasm!(self.ops
                            ; .arch x64
                            ; pcmpeqd xmm2, xmm2
                            ; pxor xmm0, xmm2
                        );
                    }
                    self.store_vec128_xmm(rd, 0);
                }
                self.unaccounted_insns += 1;
            }
            // PEXCH (0x1A) / PCPYH (0x1B) / PEXCW (0x1E)
            0x1A | 0x1B | 0x1E => {
                if rd != 0 {
                    self.load_vec128_xmm(0, rt);
                    match shamt {
                        0x1A => dynasm!(self.ops
                            ; .arch x64
                            ; pshuflw xmm0, xmm0, SHUF_D8
                            ; pshufhw xmm0, xmm0, SHUF_D8
                        ),
                        0x1B => dynasm!(self.ops
                            ; .arch x64
                            ; pshuflw xmm0, xmm0, 0x00
                            ; pshufhw xmm0, xmm0, 0x00
                        ),
                        0x1E => dynasm!(self.ops ; .arch x64 ; pshufd xmm0, xmm0, SHUF_D8),
                        _ => unreachable!(),
                    }
                    self.store_vec128_xmm(rd, 0);
                }
                self.unaccounted_insns += 1;
            }
            // PDIVUW (0x0D), reserved
            _ => self.emit_fallback(insn, was_in_delay_slot, false),
        }
    }

    /// Lower `PSLLVW` (`mode == 0x02`), `PSRLVW` (`mode == 0x03`), `PSRAVW` (`mode == 0x13`).
    ///
    /// Guardrail #3: preserves exact 2-lane (`w0`, `w2`) 32-to-64-bit sign extension on all tiers
    /// (including `AVX2` via `vpshufd 0x08` + `vpmovsxdq`).
    fn emit_pshift_vw(&mut self, rs: usize, rt: usize, rd: usize, mode: u32) {
        if self.features.avx2 {
            self.load_vec128_xmm(0, rt);
            self.load_vec128_xmm(1, rs);
            self.broadcast_u32_xmm(2, 0x1F);
            dynasm!(self.ops ; .arch x64 ; vpand xmm1, xmm1, xmm2);
            match mode {
                0x02 => dynasm!(self.ops ; .arch x64 ; vpsllvd xmm0, xmm0, xmm1),
                0x03 => dynasm!(self.ops ; .arch x64 ; vpsrlvd xmm0, xmm0, xmm1),
                0x13 => dynasm!(self.ops ; .arch x64 ; vpsravd xmm0, xmm0, xmm1),
                _ => unreachable!(),
            }
            // Pack [w0, w2] into low 64 bits and sign-extend each 32-bit lane to 64 bits.
            dynasm!(self.ops
                ; .arch x64
                ; vpshufd xmm0, xmm0, 0x08
                ; vpmovsxdq xmm0, xmm0
            );
            self.store_vec128_xmm(rd, 0);
            return;
        }

        // SSE2 / SSE4.1 exact 2-half scalar path (half 0 writes bytes 0..8, half 1 reads bytes 8..12).
        self.prepare_vec128_read(rs);
        self.prepare_vec128_read(rt);
        let rd_off = gpr_off(rd);
        for half in 0..2i32 {
            let byte_off = half * 8;
            if rs == 0 {
                dynasm!(self.ops ; .arch x64 ; xor ecx, ecx);
            } else {
                let off = gpr_off(rs) + byte_off;
                dynasm!(self.ops ; .arch x64 ; mov ecx, DWORD [rbp + off]);
            }
            if rt == 0 {
                dynasm!(self.ops ; .arch x64 ; xor eax, eax);
            } else {
                let off = gpr_off(rt) + byte_off;
                dynasm!(self.ops ; .arch x64 ; mov eax, DWORD [rbp + off]);
            }
            match mode {
                0x02 => dynasm!(self.ops ; .arch x64 ; shl eax, cl),
                0x03 => dynasm!(self.ops ; .arch x64 ; shr eax, cl),
                0x13 => dynasm!(self.ops ; .arch x64 ; sar eax, cl),
                _ => unreachable!(),
            }
            dynasm!(self.ops
                ; .arch x64
                ; movsxd rax, eax
                ; mov QWORD [rbp + rd_off + byte_off], rax
            );
        }
        self.finish_vec128_write(rd);
    }

    /// Lower 2-lane 32x32->64 word multiply/madd/msub (`PMULTW`, `PMULTUW`, `PMADDW`, `PMADDUW`,
    /// `PMSUBW`) matching `mmi.rs` exactly (`w0` and `w2`, writing `LO`/`HI` 64-bit sign-extended
    /// halves and `rd` as `[lo0, hi0, lo1, hi1]`).
    fn emit_pmul_word_pair(&mut self, rs: usize, rt: usize, rd: usize, shamt: u32, signed: bool) {
        self.prepare_vec128_read(rs);
        self.prepare_vec128_read(rt);
        let rd_off = gpr_off(rd);
        for half in 0..2i32 {
            let byte_off = half * 8;
            let lo_off = OFF_LO_LO64 + byte_off;
            let hi_off = OFF_HI_LO64 + byte_off;
            if rs == 0 {
                dynasm!(self.ops ; .arch x64 ; xor eax, eax);
            } else {
                let off = gpr_off(rs) + byte_off;
                if signed {
                    dynasm!(self.ops ; .arch x64 ; movsxd rax, DWORD [rbp + off]);
                } else {
                    dynasm!(self.ops ; .arch x64 ; mov eax, DWORD [rbp + off]);
                }
            }
            if rt == 0 {
                dynasm!(self.ops ; .arch x64 ; xor ecx, ecx);
            } else {
                let off = gpr_off(rt) + byte_off;
                if signed {
                    dynasm!(self.ops ; .arch x64 ; movsxd rcx, DWORD [rbp + off]);
                } else {
                    dynasm!(self.ops ; .arch x64 ; mov ecx, DWORD [rbp + off]);
                }
            }
            dynasm!(self.ops ; .arch x64 ; imul rax, rcx);
            if shamt == 0x00 || shamt == 0x04 {
                dynasm!(self.ops
                    ; .arch x64
                    ; mov edx, DWORD [rbp + hi_off]
                    ; shl rdx, 32
                    ; mov ecx, DWORD [rbp + lo_off]
                    ; or rdx, rcx
                );
                if shamt == 0x00 {
                    dynasm!(self.ops ; .arch x64 ; add rax, rdx);
                } else {
                    dynasm!(self.ops ; .arch x64 ; sub rdx, rax ; mov rax, rdx);
                }
            }
            dynasm!(self.ops
                ; .arch x64
                ; mov rdx, rax
                ; shr rdx, 32
                ; movsxd rdx, edx
                ; mov QWORD [rbp + hi_off], rdx
                ; movsxd rcx, eax
                ; mov QWORD [rbp + lo_off], rcx
            );
            if rd != 0 {
                dynasm!(self.ops ; .arch x64 ; mov QWORD [rbp + rd_off + byte_off], rax);
            }
        }
        if rd != 0 {
            self.finish_vec128_write(rd);
        }
    }

    /// Lower `PMFHL.{LW, UW, SLW, LH, SH}` (`opcode == 0x1C, funct == 0x30`).
    fn emit_pmfhl(&mut self, insn: DecodedInsn, rd: usize, shamt: u32, was_in_delay_slot: bool) {
        if shamt > 4 {
            self.emit_fallback(insn, was_in_delay_slot, false);
            return;
        }
        if rd == 0 {
            self.unaccounted_insns += 1;
            return;
        }
        match shamt {
            // PMFHL.LW: [lo.w0, hi.w0, lo.w2, hi.w2]
            0x00 => {
                dynasm!(self.ops
                    ; .arch x64
                    ; movdqa xmm0, [rbp + OFF_LO_LO64]
                    ; movdqa xmm1, [rbp + OFF_HI_LO64]
                    ; shufps xmm0, xmm1, SHUF_88
                    ; pshufd xmm0, xmm0, SHUF_D8
                );
                self.store_vec128_xmm(rd, 0);
            }
            // PMFHL.UW: [lo.w1, hi.w1, lo.w3, hi.w3]
            0x01 => {
                dynasm!(self.ops
                    ; .arch x64
                    ; movdqa xmm0, [rbp + OFF_LO_LO64]
                    ; movdqa xmm1, [rbp + OFF_HI_LO64]
                    ; shufps xmm0, xmm1, SHUF_DD
                    ; pshufd xmm0, xmm0, SHUF_D8
                );
                self.store_vec128_xmm(rd, 0);
            }
            // PMFHL.SLW: clamp 64-bit `(hi.w0<<32)|lo.w0` and `(hi.w2<<32)|lo.w2` to `[i32::MIN, i32::MAX]`
            0x02 => {
                let rd_off = gpr_off(rd);
                for half in 0..2i32 {
                    let byte_off = half * 8;
                    let lo_off = OFF_LO_LO64 + byte_off;
                    let hi_off = OFF_HI_LO64 + byte_off;
                    let in_range = self.ops.new_dynamic_label();
                    dynasm!(self.ops
                        ; .arch x64
                        ; mov edx, DWORD [rbp + hi_off]
                        ; shl rdx, 32
                        ; mov eax, DWORD [rbp + lo_off]
                        ; or rax, rdx
                        ; movsxd rcx, eax
                        ; cmp rax, rcx
                        ; je =>in_range
                        ; sar rax, 63
                        ; xor rax, 0x7FFF_FFFF
                        ; =>in_range
                        ; mov QWORD [rbp + rd_off + byte_off], rax
                    );
                }
                self.finish_vec128_write(rd);
            }
            // PMFHL.LH: low 16 bits of [lo0, lo1, hi0, hi1, lo2, lo3, hi2, hi3]
            0x03 => {
                dynasm!(self.ops
                    ; .arch x64
                    ; movdqa xmm0, [rbp + OFF_LO_LO64]
                    ; movdqa xmm2, [rbp + OFF_HI_LO64]
                    ; movdqa xmm1, xmm0
                    ; punpcklqdq xmm0, xmm2
                    ; punpckhqdq xmm1, xmm2
                    ; pslld xmm0, 16
                    ; psrad xmm0, 16
                    ; pslld xmm1, 16
                    ; psrad xmm1, 16
                    ; packssdw xmm0, xmm1
                );
                self.store_vec128_xmm(rd, 0);
            }
            // PMFHL.SH: signed 32->16 clamp of [lo0, lo1, hi0, hi1, lo2, lo3, hi2, hi3]
            0x04 => {
                dynasm!(self.ops
                    ; .arch x64
                    ; movdqa xmm0, [rbp + OFF_LO_LO64]
                    ; movdqa xmm2, [rbp + OFF_HI_LO64]
                    ; movdqa xmm1, xmm0
                    ; punpcklqdq xmm0, xmm2
                    ; punpckhqdq xmm1, xmm2
                    ; packssdw xmm0, xmm1
                );
                self.store_vec128_xmm(rd, 0);
            }
            _ => unreachable!(),
        }
        self.unaccounted_insns += 1;
    }
}

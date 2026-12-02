//! x86-64 VLIW Dual-Issue & Runtime `SSE2`/`SSE4.1`/`AVX2+FMA` Lowering for `VU0` / `VU1`
//! Microprograms (`dynasmrt`).
//!
//! Register contract (matches [`super::VuTrampoline`]):
//! - `rbp`: `*mut VuState` (`vf[0..32]` at `0x000..0x200`, `acc` at `0x200`, `vi` at `0x210`)
//! - `r12`: `data_mem_ptr: *mut u8` (`4 KiB` VU0 / `16 KiB` VU1)
//! - `r13d`: `data_qwc_mask: u32` (`0x0FF0` / `0x3FF0`)
//! - `r14d`: `cycles_remaining: i32`
//! - `r15`: `*mut VuRunCtx`
//! - `rbx`: callee-saved scratch (`ebx` holds `packed_mac` or saved pre-LIW state across calls)
//! - `xmm0..xmm5`: volatile 128-bit SIMD scratch (Win64 ABI safe; never touches `xmm6..xmm15`)
//! - Stack slots inside compiled code (`rsp % 16 == 8`):
//!   - `[rsp + 8..24]`  = saved pre-LIW `vs` (`16`-byte aligned)
//!   - `[rsp + 24..40]` = saved pre-LIW `vt` (`16`-byte aligned)
//!   - `[rsp + 40]`     = `saved_host_mxcsr: u32` (`FastHostClamp` only)
//!   - `[rsp + 44]`     = `guest_mxcsr: u32` (`FastHostClamp` only)

use std::mem::offset_of;

use dynasmrt::x64::X64Relocation;
use dynasmrt::{dynasm, DynamicLabel, DynasmApi, DynasmLabelApi, VecAssembler};
use ps2_core::vu::pipeline::VuPipeline;
use ps2_core::vu::{VuState, VuUnit};

use crate::cpu_features::HostCpuFeatures;
use crate::vu::cfg::{classify_lower_branch, simm11_u16, VuBranchTarget, VuCfg, VuLiwInfo};
use crate::vu::helpers::{
    vu_consume_stalls, vu_lower_efu, vu_lower_fdiv, vu_shift_mac_queue, vu_tick_fdiv_efu,
    vu_upper_clip, vu_upper_cvt, vu_upper_exact_direct, vu_upper_exact_saved,
};
use crate::vu::liveness::{LiwFlagPlan, VuLiveness};
use crate::vu::x64::VuRunCtx;
use crate::JitFpuMode;

const OFF_VF: i32 = offset_of!(VuState, vf) as i32;
const OFF_ACC: i32 = offset_of!(VuState, acc) as i32;
const OFF_VI: i32 = offset_of!(VuState, vi) as i32;
const OFF_STATUS_FLAG: i32 = offset_of!(VuState, status_flag) as i32;
const OFF_MAC_FLAG: i32 = offset_of!(VuState, mac_flag) as i32;
const OFF_CLIP_FLAG: i32 = offset_of!(VuState, clip_flag) as i32;
const OFF_R: i32 = offset_of!(VuState, r) as i32;
const OFF_I: i32 = offset_of!(VuState, i) as i32;
const OFF_Q: i32 = offset_of!(VuState, q) as i32;
const OFF_P: i32 = offset_of!(VuState, p) as i32;
const OFF_TPC: i32 = offset_of!(VuState, tpc) as i32;
const OFF_RUNNING: i32 = offset_of!(VuState, running) as i32;
const OFF_FINISH_AFTER_SLOT: i32 = offset_of!(VuState, finish_after_slot) as i32;
const OFF_BRANCH_DELAY_ACTIVE: i32 = offset_of!(VuState, branch_delay_active) as i32;
const OFF_BRANCH_DELAY_TARGET: i32 = offset_of!(VuState, branch_delay_target) as i32;

const OFF_PIPE: i32 = offset_of!(VuState, pipeline) as i32;
const OFF_PIPE_FMAC0: i32 = OFF_PIPE + offset_of!(VuPipeline, fmac_pipe) as i32;
const OFF_PIPE_FMAC1: i32 = OFF_PIPE_FMAC0 + 2;
const OFF_PIPE_FMAC2: i32 = OFF_PIPE_FMAC0 + 4;
const OFF_PIPE_CLIP0: i32 = OFF_PIPE + offset_of!(VuPipeline, clip_queue) as i32;
const OFF_PIPE_CLIP1: i32 = OFF_PIPE_CLIP0 + 4;
const OFF_PIPE_CLIP2: i32 = OFF_PIPE_CLIP0 + 8;
const OFF_PIPE_CLIP_LATEST: i32 = OFF_PIPE + offset_of!(VuPipeline, clip_latest) as i32;
const OFF_PIPE_FDIV_CYCLES: i32 = OFF_PIPE + offset_of!(VuPipeline, fdiv_cycles) as i32;
const OFF_PIPE_EFU_CYCLES: i32 = OFF_PIPE + offset_of!(VuPipeline, efu_cycles) as i32;

const OFF_CTX_VIF_TOP: i32 = offset_of!(VuRunCtx, vif_top) as i32;
const OFF_CTX_VIF_ITOP: i32 = offset_of!(VuRunCtx, vif_itop) as i32;
const OFF_CTX_M_BIT_HIT: i32 = offset_of!(VuRunCtx, m_bit_hit) as i32;
const OFF_CTX_HAS_XGKICK: i32 = offset_of!(VuRunCtx, has_xgkick) as i32;
const OFF_CTX_XGKICK_ADDR: i32 = offset_of!(VuRunCtx, xgkick_addr) as i32;

const STACK_SAVED_VS: i32 = 8;
const STACK_SAVED_VT: i32 = 24;
const STACK_SAVED_HOST_MXCSR: i32 = 40;
const STACK_GUEST_MXCSR: i32 = 44;

const SHUF_MR32: i8 = 0x39u8 as i8; // [y, z, w, x]
const SHUF_XXXX: i8 = 0x00;
const SHUF_YYYY: i8 = 0x55;
const SHUF_ZZZZ: i8 = 0xAAu8 as i8;
const SHUF_WWWW: i8 = 0xFFu8 as i8;
const SHUF_OPM_A: i8 = 0xC9u8 as i8; // [y, z, x, w]
const SHUF_OPM_B: i8 = 0xD2u8 as i8; // [z, x, y, w]

#[inline(always)]
const fn vf_off(reg: usize) -> i32 {
    OFF_VF + ((reg & 31) as i32) * 16
}

#[inline(always)]
const fn vi_off(reg: usize) -> i32 {
    OFF_VI + ((reg & 15) as i32) * 2
}

/// Convert VU 4-bit `dest` mask (`bit3=X, bit2=Y, bit1=Z, bit0=W`) to x86 `blendps` mask
/// (`bit0=X, bit1=Y, bit2=Z, bit3=W`) where `1` selects the NEW value.
#[inline(always)]
const fn vu_dest_to_x86_blend_mask(dest: u8) -> u8 {
    let x = (dest >> 3) & 1;
    let y = (dest >> 2) & 1;
    let z = (dest >> 1) & 1;
    let w = dest & 1;
    x | (y << 1) | (z << 2) | (w << 3)
}

/// Assembled x86-64 bytes and per-PC native entry table for one compiled VU microprogram.
pub struct EmittedVuProgram {
    pub code: Vec<u8>,
    pub entry_offsets: Box<[u32]>,
}

struct VuEmitter<'a> {
    ops: VecAssembler<X64Relocation>,
    cfg: &'a VuCfg,
    liveness: &'a VuLiveness,
    features: HostCpuFeatures,
    fpu_mode: JitFpuMode,
    pc_labels: Vec<Option<DynamicLabel>>,
    is_vu1: bool,
}

impl<'a> VuEmitter<'a> {
    fn new(
        cfg: &'a VuCfg,
        liveness: &'a VuLiveness,
        features: HostCpuFeatures,
        fpu_mode: JitFpuMode,
    ) -> Self {
        let mut ops = VecAssembler::<X64Relocation>::new(0);
        let max_liws = cfg.unit.max_liws();
        let mut pc_labels = vec![None; max_liws];
        for &pc in &cfg.reachable_pcs {
            let idx = usize::from(pc);
            if cfg.liws[idx].is_normal_entry && !cfg.liws[idx].is_exotic {
                pc_labels[idx] = Some(ops.new_dynamic_label());
            }
        }
        Self {
            ops,
            cfg,
            liveness,
            features,
            fpu_mode,
            pc_labels,
            is_vu1: matches!(cfg.unit, VuUnit::Vu1),
        }
    }

    /// Invoke an `extern "C"` helper safely with 16-byte stack alignment (`rsp % 16 == 0` at `call`),
    /// temporarily restoring host `MXCSR` in `FastHostClamp` mode so Rust helpers run under IEEE defaults.
    fn emit_call_helper(&mut self, func_ptr: usize) {
        let addr = func_ptr as i64;
        if self.fpu_mode == JitFpuMode::FastHostClamp {
            dynasm!(self.ops ; .arch x64 ; ldmxcsr DWORD [rsp + STACK_SAVED_HOST_MXCSR]);
        }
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
        if self.fpu_mode == JitFpuMode::FastHostClamp {
            dynasm!(self.ops ; .arch x64 ; ldmxcsr DWORD [rsp + STACK_GUEST_MXCSR]);
        }
    }

    #[inline]
    fn emit_load_vi_eax(&mut self, reg: usize) {
        if (reg & 15) == 0 {
            dynasm!(self.ops ; .arch x64 ; xor eax, eax);
        } else {
            let off = vi_off(reg);
            dynasm!(self.ops ; .arch x64 ; movzx eax, WORD [rbp + off]);
        }
    }

    #[inline]
    fn emit_load_vi_ecx(&mut self, reg: usize) {
        if (reg & 15) == 0 {
            dynasm!(self.ops ; .arch x64 ; xor ecx, ecx);
        } else {
            let off = vi_off(reg);
            dynasm!(self.ops ; .arch x64 ; movzx ecx, WORD [rbp + off]);
        }
    }

    #[inline]
    fn emit_store_vi_ax(&mut self, reg: usize) {
        if (reg & 15) != 0 {
            let off = vi_off(reg);
            dynasm!(self.ops ; .arch x64 ; mov WORD [rbp + off], ax);
        }
    }

    /// Store 4-lane vector in `xmm0` to `[rbp + base_off]` honoring VU 4-bit `dest` mask (`XYZW`)
    /// using runtime-dispatched `AVX2` -> `SSE4.1` -> `SSE2` instructions.
    fn emit_store_xmm0_masked(&mut self, base_off: i32, dest: u8) {
        if dest == 0 {
            return;
        }
        if dest == 0xF {
            if self.features.avx2 {
                dynasm!(self.ops ; .arch x64 ; vmovaps OWORD [rbp + base_off], xmm0);
            } else {
                dynasm!(self.ops ; .arch x64 ; movaps OWORD [rbp + base_off], xmm0);
            }
            return;
        }
        // Single-lane fast path (`.x`, `.y`, `.z`, `.w`): 1 instruction!
        let lane_idx = match dest {
            0b1000 => Some(0i8),
            0b0100 => Some(1i8),
            0b0010 => Some(2i8),
            0b0001 => Some(3i8),
            _ => None,
        };
        if let Some(lane) = lane_idx {
            let off = base_off + i32::from(lane) * 4;
            if lane == 0 {
                if self.features.avx2 {
                    dynasm!(self.ops ; .arch x64 ; vmovss DWORD [rbp + off], xmm0);
                } else {
                    dynasm!(self.ops ; .arch x64 ; movss DWORD [rbp + off], xmm0);
                }
            } else if self.features.avx2 {
                dynasm!(self.ops ; .arch x64 ; vextractps DWORD [rbp + off], xmm0, lane);
            } else if self.features.sse4_1 {
                dynasm!(self.ops ; .arch x64 ; extractps DWORD [rbp + off], xmm0, lane);
            } else {
                let shuf = match lane {
                    1 => SHUF_YYYY,
                    2 => SHUF_ZZZZ,
                    _ => SHUF_WWWW,
                };
                dynasm!(self.ops
                    ; .arch x64
                    ; pshufd xmm1, xmm0, shuf
                    ; movss DWORD [rbp + off], xmm1
                );
            }
            return;
        }

        // Multi-lane partial mask (`blendps` on SSE4.1/AVX2, scalar extract on SSE2).
        // Note: Intentionally emit legacy SSE4.1 `blendps` rather than VEX `vblendps` on AVX2
        // hosts. `dynasm-5.1.0` (`gen_opmap.rs` `vblendps` with `ENC_MR`) encodes 3-register
        // `vblendps dst, src1, src2, imm8` as `(r, m, v)` instead of Intel `RVMI` `(r, v, m)`,
        // swapping `src1`/`src2` and inverting the blend mask. Because all JIT VEX ops use 128-bit
        // `xmm` (`VEX.L = 0`), upper `ymm` halves remain zeroed with no AVX/SSE transition stall.
        // Re-verify upstream `vblendps` encoding before switching if upgrading `dynasm`.
        let x86_mask = vu_dest_to_x86_blend_mask(dest) as i8;
        if self.features.sse4_1 {
            dynasm!(self.ops
                ; .arch x64
                ; movaps xmm1, OWORD [rbp + base_off]
                ; blendps xmm1, xmm0, x86_mask
                ; movaps OWORD [rbp + base_off], xmm1
            );
        } else {
            // Portable SSE2 fallback: store enabled lanes cleanly.
            for lane in 0..4usize {
                if (dest & (1 << (3 - lane))) != 0 {
                    let off = base_off + (lane as i32) * 4;
                    if lane == 0 {
                        dynasm!(self.ops ; .arch x64 ; movss DWORD [rbp + off], xmm0);
                    } else {
                        let shuf = match lane {
                            1 => SHUF_YYYY,
                            2 => SHUF_ZZZZ,
                            _ => SHUF_WWWW,
                        };
                        dynasm!(self.ops
                            ; .arch x64
                            ; pshufd xmm1, xmm0, shuf
                            ; movss DWORD [rbp + off], xmm1
                        );
                    }
                }
            }
        }
    }

    /// Emit 100% bit-exact PS2 signed-magnitude float `MAX` or `MINI` on `xmm0` vs `xmm1`,
    /// writing the result into `xmm0` (`ps2float::max`/`min`: `+0.0 > -0.0`, `exp == 0xFF` valid).
    fn emit_ps2_minmax_xmm0_xmm1(&mut self, is_max: bool) {
        // Convert 32-bit sign-magnitude lanes to order-preserving signed `i32` keys:
        //   key(x) = x ^ ((x >> 31) & 0x7FFF_FFFF)
        // Uses volatile `xmm0..xmm5` only (`xmm0` = a, `xmm1` = b).
        dynasm!(self.ops
            ; .arch x64
            ; mov eax, 0x7FFF_FFFF
            ; movd xmm5, eax
            ; pshufd xmm5, xmm5, 0
            // xmm2 = key(a)
            ; movdqa xmm2, xmm0
            ; psrad xmm2, 31
            ; pand xmm2, xmm5
            ; pxor xmm2, xmm0
            // xmm3 = key(b)
            ; movdqa xmm3, xmm1
            ; psrad xmm3, 31
            ; pand xmm3, xmm5
            ; pxor xmm3, xmm1
        );
        if is_max {
            // mask = (key(a) > key(b)) ? 0xFFFF_FFFF : 0
            dynasm!(self.ops ; .arch x64 ; pcmpgtd xmm2, xmm3);
        } else {
            // mask = (key(b) > key(a)) ? 0xFFFF_FFFF : 0 (pick a if a < b)
            dynasm!(self.ops ; .arch x64 ; pcmpgtd xmm3, xmm2 ; movdqa xmm2, xmm3);
        }
        // Select: xmm0 = (xmm0 & mask) | (xmm1 & !mask).
        if self.features.sse4_1 {
            // `blendvps` uses sign bit of `xmm0` as mask on SSE4.1 -> use portable `pand`/`pandn`/`por`
            // (3 cycles, 0 extra moves, works identically on SSE2/SSE4.1/AVX2!).
            dynasm!(self.ops
                ; .arch x64
                ; pand xmm0, xmm2
                ; pandn xmm2, xmm1
                ; por xmm0, xmm2
            );
        } else {
            dynasm!(self.ops
                ; .arch x64
                ; pand xmm0, xmm2
                ; pandn xmm2, xmm1
                ; por xmm0, xmm2
            );
        }
    }

    /// Branchless `±0x7F7F_FFFF` vector clamp of `xmm0` (`FastHostClamp` mode) using `xmm3..xmm5`.
    fn emit_fast_clamp_xmm0(&mut self) {
        dynasm!(self.ops
            ; .arch x64
            ; mov eax, 0x7FFF_FFFF
            ; movd xmm3, eax
            ; pshufd xmm3, xmm3, 0
            ; mov eax, 0x7F7F_FFFF
            ; movd xmm4, eax
            ; pshufd xmm4, xmm4, 0
            ; mov eax, 0x8000_0000u32 as i32
            ; movd xmm5, eax
            ; pshufd xmm5, xmm5, 0
            // xmm2 = abs(xmm0), check abs(xmm0) > 0x7F7F_FFFF (Inf/NaN)
            ; movdqa xmm2, xmm0
            ; pand xmm2, xmm3
            ; pcmpgtd xmm2, xmm4
            // clamped = (xmm0 & sign_mask) | 0x7F7F_FFFF
            ; pand xmm5, xmm0
            ; por xmm5, xmm4
            // select clamped where mask == 1
            ; pand xmm5, xmm2
            ; pandn xmm2, xmm0
            ; movdqa xmm0, xmm2
            ; por xmm0, xmm5
        );
    }

    /// Compute 16-bit `MAC` flag in `ebx` (`0x0001_0000 | mac`) from 4-lane vector `xmm0` masked by
    /// VU `dest` (`FastHostClamp` mode). Note: only `Z` (`bits 3:0`) and `S` (`bits 7:4`) are exact
    /// from post-clamp `xmm0`; `O` is flagged on `abs == 0x7F7F_FFFF`.
    fn emit_fast_mac_from_xmm0(&mut self, dest: u8) {
        // Compute Sx..Sw (`movmskps` gives bit0=X..bit3=W -> reverse to bit3=X..bit0=W) and Zx..Zw.
        // Compact 16-entry nibble bit-reversal lookup via arithmetic (0 memory loads).
        let dest_i32 = i32::from(dest & 0xF);
        dynasm!(self.ops
            ; .arch x64
            // Sign mask in `ecx` (bit0=X, bit1=Y, bit2=Z, bit3=W)
            ; movmskps ecx, xmm0
            // Zero mask in `edx`: (xmm0 & 0x7FFF_FFFF) == 0
            ; mov eax, 0x7FFF_FFFF
            ; movd xmm3, eax
            ; pshufd xmm3, xmm3, 0
            ; movdqa xmm2, xmm0
            ; pand xmm2, xmm3
            ; pxor xmm4, xmm4
            ; pcmpeqd xmm2, xmm4
            ; movmskps edx, xmm2
            // Bit-reverse low 4 bits of `ecx` (sign) and `edx` (zero) to match VU `X=bit3..W=bit0`
            // Using `ebx = 0x0001_0000` accumulator.
            ; mov ebx, 0x0001_0000
        );
        // Unrolled 4-lane bit placement (tiny, branchless, masks by `dest`).
        for lane in 0..4u8 {
            if (dest & (1 << (3 - lane))) != 0 {
                let z_bit = 1i32 << (3 - lane);
                let s_bit = z_bit << 4;
                dynasm!(self.ops
                    ; .arch x64
                    ; bt edx, lane as i8
                    ; lea eax, [rbx + z_bit]
                    ; cmovc ebx, eax
                    ; bt ecx, lane as i8
                    ; lea eax, [rbx + s_bit]
                    ; cmovc ebx, eax
                );
            }
        }
        let _ = dest_i32;
    }

    /// Load `vs` into `xmm0` and `vt` (or broadcast lane) into `xmm1` from `vu.vf` or pre-LIW stack.
    fn emit_load_upper_vs(&mut self, fs: usize, has_vf_conflict: bool) {
        if has_vf_conflict {
            dynasm!(self.ops ; .arch x64 ; movaps xmm0, OWORD [rsp + STACK_SAVED_VS]);
        } else {
            let off = vf_off(fs);
            dynasm!(self.ops ; .arch x64 ; movaps xmm0, OWORD [rbp + off]);
        }
    }

    fn emit_load_upper_vt(&mut self, ft: usize, has_vf_conflict: bool) {
        if has_vf_conflict {
            dynasm!(self.ops ; .arch x64 ; movaps xmm1, OWORD [rsp + STACK_SAVED_VT]);
        } else {
            let off = vf_off(ft);
            dynasm!(self.ops ; .arch x64 ; movaps xmm1, OWORD [rbp + off]);
        }
    }

    fn emit_load_upper_vt_bc(&mut self, ft: usize, bc: usize, has_vf_conflict: bool) {
        let lane_byte_off = (bc as i32) * 4;
        if self.features.avx2 {
            if has_vf_conflict {
                let off = STACK_SAVED_VT + lane_byte_off;
                dynasm!(self.ops ; .arch x64 ; vbroadcastss xmm1, DWORD [rsp + off]);
            } else {
                let off = vf_off(ft) + lane_byte_off;
                dynasm!(self.ops ; .arch x64 ; vbroadcastss xmm1, DWORD [rbp + off]);
            }
        } else {
            let shuf = match bc {
                0 => SHUF_XXXX,
                1 => SHUF_YYYY,
                2 => SHUF_ZZZZ,
                _ => SHUF_WWWW,
            };
            if has_vf_conflict {
                dynasm!(self.ops ; .arch x64 ; pshufd xmm1, OWORD [rsp + STACK_SAVED_VT], shuf);
            } else {
                let off = vf_off(ft);
                dynasm!(self.ops ; .arch x64 ; pshufd xmm1, OWORD [rbp + off], shuf);
            }
        }
    }

    fn emit_load_scalar_broadcast_xmm1(&mut self, state_off: i32) {
        if self.features.avx2 {
            dynasm!(self.ops ; .arch x64 ; vbroadcastss xmm1, DWORD [rbp + state_off]);
        } else {
            dynasm!(self.ops
                ; .arch x64
                ; movss xmm1, DWORD [rbp + state_off]
                ; pshufd xmm1, xmm1, SHUF_XXXX
            );
        }
    }

    /// Emit Upper instruction for `liw`, placing `packed_mac` (`(has_mac << 16) | mac`) into `ebx`
    /// if `plan.compute_mac == true` (otherwise `ebx = 0`).
    fn emit_upper(&mut self, liw: &VuLiwInfo, plan: LiwFlagPlan, has_vf_conflict: bool) {
        let upper = liw.upper;
        let dest = ((upper >> 21) & 0xF) as u8;
        let ft = ((upper >> 16) & 0x1F) as usize;
        let fs = ((upper >> 11) & 0x1F) as usize;
        let fd = ((upper >> 6) & 0x1F) as usize;
        let funct6 = upper & 0x3F;
        let bc = (upper & 3) as usize;
        let op11 = upper & 0x7FF;

        if !plan.compute_mac && plan.shift_mac_queue {
            dynasm!(self.ops ; .arch x64 ; xor ebx, ebx);
        }

        // Fast-handle NOP (`0x2FF`) with zero instructions!
        if funct6 >= 0x3C && op11 == 0x2FF {
            return;
        }

        // Fast-handle bit-exact native SIMD Upper ops (identical in BOTH `Exact` and `FastHostClamp`):
        // - `ABS` (`0x1FD`)
        if funct6 >= 0x3C && op11 == 0x1FD {
            if ft != 0 && dest != 0 {
                self.emit_load_upper_vs(fs, has_vf_conflict);
                dynasm!(self.ops
                    ; .arch x64
                    ; mov eax, 0x7FFF_FFFF
                    ; movd xmm1, eax
                    ; pshufd xmm1, xmm1, 0
                    ; pand xmm0, xmm1
                );
                self.emit_store_xmm0_masked(vf_off(ft), dest);
            }
            return;
        }

        // - `MAXbc` (`0x10..=0x13`), `MINIbc` (`0x14..=0x17`), `MAXi` (`0x1D`), `MINIi` (`0x1F`),
        //   `MAX` (`0x2B`), `MINI` (`0x2F`): 100% bit-exact PS2 signed-magnitude SIMD!
        if matches!(funct6, 0x10..=0x17 | 0x1D | 0x1F | 0x2B | 0x2F) {
            if fd != 0 && dest != 0 {
                self.emit_load_upper_vs(fs, has_vf_conflict);
                let is_max = matches!(funct6, 0x10..=0x13 | 0x1D | 0x2B);
                match funct6 {
                    0x10..=0x17 => self.emit_load_upper_vt_bc(ft, bc, has_vf_conflict),
                    0x1D | 0x1F => self.emit_load_scalar_broadcast_xmm1(OFF_I),
                    _ => self.emit_load_upper_vt(ft, has_vf_conflict),
                }
                self.emit_ps2_minmax_xmm0_xmm1(is_max);
                self.emit_store_xmm0_masked(vf_off(fd), dest);
            }
            return;
        }

        // - `CLIP` (`0x1FF`): elided completely if `!plan.compute_clip`!
        if funct6 >= 0x3C && op11 == 0x1FF {
            if !plan.compute_clip {
                return;
            }
            let helper = vu_upper_clip as *const () as usize;
            let upper_i32 = upper as i32;
            #[cfg(windows)]
            {
                dynasm!(self.ops
                    ; .arch x64
                    ; mov rcx, rbp
                    ; mov edx, upper_i32
                );
                if has_vf_conflict {
                    dynasm!(self.ops ; .arch x64 ; lea r8, [rsp + STACK_SAVED_VS]);
                } else {
                    dynasm!(self.ops ; .arch x64 ; xor r8d, r8d);
                }
            }
            #[cfg(not(windows))]
            {
                dynasm!(self.ops
                    ; .arch x64
                    ; mov rdi, rbp
                    ; mov esi, upper_i32
                );
                if has_vf_conflict {
                    dynasm!(self.ops ; .arch x64 ; lea rdx, [rsp + STACK_SAVED_VS]);
                } else {
                    dynasm!(self.ops ; .arch x64 ; xor edx, edx);
                }
            }
            self.emit_call_helper(helper);
            return;
        }

        // - `ITOF*` (`0x13C..=0x13F`) & `FTOI*` (`0x17C..=0x17F`): exact helper (handles exp 0xFF & scaling).
        if funct6 >= 0x3C && matches!(op11, 0x13C..=0x13F | 0x17C..=0x17F) {
            if ft == 0 || dest == 0 {
                return;
            }
            let helper = vu_upper_cvt as *const () as usize;
            let upper_i32 = upper as i32;
            #[cfg(windows)]
            {
                dynasm!(self.ops ; .arch x64 ; mov rcx, rbp ; mov edx, upper_i32);
                if has_vf_conflict {
                    dynasm!(self.ops ; .arch x64 ; lea r8, [rsp + STACK_SAVED_VS]);
                } else {
                    dynasm!(self.ops ; .arch x64 ; xor r8d, r8d);
                }
            }
            #[cfg(not(windows))]
            {
                dynasm!(self.ops ; .arch x64 ; mov rdi, rbp ; mov esi, upper_i32);
                if has_vf_conflict {
                    dynasm!(self.ops ; .arch x64 ; lea rdx, [rsp + STACK_SAVED_VS]);
                } else {
                    dynasm!(self.ops ; .arch x64 ; xor edx, edx);
                }
            }
            self.emit_call_helper(helper);
            return;
        }

        // - FMAC arithmetic ops (`ADD*`, `SUB*`, `MUL*`, `MADD*`, `MSUB*`, `ADDA*`, `SUBA*`,
        //   `MULA*`, `MADDA*`, `MSUBA*`, `OPMULA`, `OPMSUB`):
        //   Compile-time specialization on `self.fpu_mode` (zero hot-loop runtime branches!).
        if self.fpu_mode == JitFpuMode::FastHostClamp
            && self.try_emit_upper_fmac_fast_simd(liw, plan, has_vf_conflict)
        {
            return;
        }

        // Default `JitFpuMode::Exact` (100% bit-exact `ps2float` including 1-guard-bit truncation
        // & `mul_vu_rtz`, skipping flag work when `!plan.compute_mac`).
        if !liw.upper_writes_mac {
            return;
        }
        // Skip dead write to `VF00` when `!plan.compute_mac` AND destination is `VF00` (not `ACC`)!
        let writes_acc = funct6 >= 0x3C;
        if !writes_acc && fd == 0 && !plan.compute_mac {
            return;
        }
        if dest == 0 && !plan.compute_mac {
            return;
        }

        let upper_i32 = upper as i32;
        let compute_mac_i32 = i32::from(plan.compute_mac);
        if has_vf_conflict {
            let helper = vu_upper_exact_saved as *const () as usize;
            #[cfg(windows)]
            dynasm!(self.ops
                ; .arch x64
                ; mov rcx, rbp
                ; mov edx, upper_i32
                ; lea r8, [rsp + STACK_SAVED_VS]
                ; mov r9d, compute_mac_i32
            );
            #[cfg(not(windows))]
            dynasm!(self.ops
                ; .arch x64
                ; mov rdi, rbp
                ; mov esi, upper_i32
                ; lea rdx, [rsp + STACK_SAVED_VS]
                ; mov ecx, compute_mac_i32
            );
            self.emit_call_helper(helper);
        } else {
            let helper = vu_upper_exact_direct as *const () as usize;
            #[cfg(windows)]
            dynasm!(self.ops
                ; .arch x64
                ; mov rcx, rbp
                ; mov edx, upper_i32
                ; mov r8d, compute_mac_i32
            );
            #[cfg(not(windows))]
            dynasm!(self.ops
                ; .arch x64
                ; mov rdi, rbp
                ; mov esi, upper_i32
                ; mov edx, compute_mac_i32
            );
            self.emit_call_helper(helper);
        }
        if plan.compute_mac {
            dynasm!(self.ops ; .arch x64 ; mov ebx, eax);
        }
    }

    /// Native 4-lane `SSE2`/`SSE4.1`/`AVX2+FMA` lowering for FMAC ops in `JitFpuMode::FastHostClamp`.
    fn try_emit_upper_fmac_fast_simd(
        &mut self,
        liw: &VuLiwInfo,
        plan: LiwFlagPlan,
        has_vf_conflict: bool,
    ) -> bool {
        let upper = liw.upper;
        let dest = ((upper >> 21) & 0xF) as u8;
        let ft = ((upper >> 16) & 0x1F) as usize;
        let fs = ((upper >> 11) & 0x1F) as usize;
        let fd = ((upper >> 6) & 0x1F) as usize;
        let funct6 = upper & 0x3F;
        let bc = (upper & 3) as usize;
        let op11 = upper & 0x7FF;

        enum FastKind {
            Add,
            Sub,
            Mul,
            Madd,
            Msub,
            OpMula,
            OpMsub,
        }
        enum RhsSrc {
            Vt,
            VtBc,
            Q,
            I,
        }

        let (kind, rhs, to_acc) = match funct6 {
            0x00..=0x03 => (FastKind::Add, RhsSrc::VtBc, false),
            0x04..=0x07 => (FastKind::Sub, RhsSrc::VtBc, false),
            0x08..=0x0B => (FastKind::Madd, RhsSrc::VtBc, false),
            0x0C..=0x0F => (FastKind::Msub, RhsSrc::VtBc, false),
            0x18..=0x1B => (FastKind::Mul, RhsSrc::VtBc, false),
            0x1C => (FastKind::Mul, RhsSrc::Q, false),
            0x1E => (FastKind::Mul, RhsSrc::I, false),
            0x20 => (FastKind::Add, RhsSrc::Q, false),
            0x21 => (FastKind::Madd, RhsSrc::Q, false),
            0x22 => (FastKind::Add, RhsSrc::I, false),
            0x23 => (FastKind::Madd, RhsSrc::I, false),
            0x24 => (FastKind::Sub, RhsSrc::Q, false),
            0x25 => (FastKind::Msub, RhsSrc::Q, false),
            0x26 => (FastKind::Sub, RhsSrc::I, false),
            0x27 => (FastKind::Msub, RhsSrc::I, false),
            0x28 => (FastKind::Add, RhsSrc::Vt, false),
            0x29 => (FastKind::Madd, RhsSrc::Vt, false),
            0x2A => (FastKind::Mul, RhsSrc::Vt, false),
            0x2C => (FastKind::Sub, RhsSrc::Vt, false),
            0x2D => (FastKind::Msub, RhsSrc::Vt, false),
            0x2E => (FastKind::OpMsub, RhsSrc::Vt, false),
            0x3C..=0x3F => match op11 {
                0x03C..=0x03F => (FastKind::Add, RhsSrc::VtBc, true),
                0x07C..=0x07F => (FastKind::Sub, RhsSrc::VtBc, true),
                0x0BC..=0x0BF => (FastKind::Madd, RhsSrc::VtBc, true),
                0x0FC..=0x0FF => (FastKind::Msub, RhsSrc::VtBc, true),
                0x1BC..=0x1BF => (FastKind::Mul, RhsSrc::VtBc, true),
                0x1FC => (FastKind::Mul, RhsSrc::Q, true),
                0x1FE => (FastKind::Mul, RhsSrc::I, true),
                0x23C => (FastKind::Add, RhsSrc::Q, true),
                0x23D => (FastKind::Madd, RhsSrc::Q, true),
                0x23E => (FastKind::Add, RhsSrc::I, true),
                0x23F => (FastKind::Madd, RhsSrc::I, true),
                0x27C => (FastKind::Sub, RhsSrc::Q, true),
                0x27D => (FastKind::Msub, RhsSrc::Q, true),
                0x27E => (FastKind::Sub, RhsSrc::I, true),
                0x27F => (FastKind::Msub, RhsSrc::I, true),
                0x2BC => (FastKind::Add, RhsSrc::Vt, true),
                0x2BD => (FastKind::Madd, RhsSrc::Vt, true),
                0x2BE => (FastKind::Mul, RhsSrc::Vt, true),
                0x2FC => (FastKind::Sub, RhsSrc::Vt, true),
                0x2FD => (FastKind::Msub, RhsSrc::Vt, true),
                0x2FE => (FastKind::OpMula, RhsSrc::Vt, true),
                _ => return false,
            },
            _ => return false,
        };

        let eff_dest = match kind {
            FastKind::OpMula => 0b1110,
            FastKind::OpMsub => dest & 0b1110,
            _ => dest,
        };
        if !to_acc && fd == 0 && !plan.compute_mac {
            return true;
        }
        if eff_dest == 0 && !plan.compute_mac {
            return true;
        }

        self.emit_load_upper_vs(fs, has_vf_conflict);
        match rhs {
            RhsSrc::Vt => self.emit_load_upper_vt(ft, has_vf_conflict),
            RhsSrc::VtBc => self.emit_load_upper_vt_bc(ft, bc, has_vf_conflict),
            RhsSrc::Q => self.emit_load_scalar_broadcast_xmm1(OFF_Q),
            RhsSrc::I => self.emit_load_scalar_broadcast_xmm1(OFF_I),
        }

        match kind {
            FastKind::Add => {
                if self.features.avx2 {
                    dynasm!(self.ops ; .arch x64 ; vaddps xmm0, xmm0, xmm1);
                } else {
                    dynasm!(self.ops ; .arch x64 ; addps xmm0, xmm1);
                }
            }
            FastKind::Sub => {
                if self.features.avx2 {
                    dynasm!(self.ops ; .arch x64 ; vsubps xmm0, xmm0, xmm1);
                } else {
                    dynasm!(self.ops ; .arch x64 ; subps xmm0, xmm1);
                }
            }
            FastKind::Mul => {
                if self.features.avx2 {
                    dynasm!(self.ops ; .arch x64 ; vmulps xmm0, xmm0, xmm1);
                } else {
                    dynasm!(self.ops ; .arch x64 ; mulps xmm0, xmm1);
                }
            }
            FastKind::Madd => {
                if self.features.avx2 {
                    dynasm!(self.ops
                        ; .arch x64
                        ; vmulps xmm0, xmm0, xmm1
                        ; vaddps xmm0, xmm0, OWORD [rbp + OFF_ACC]
                    );
                } else {
                    dynasm!(self.ops
                        ; .arch x64
                        ; mulps xmm0, xmm1
                        ; addps xmm0, OWORD [rbp + OFF_ACC]
                    );
                }
            }
            FastKind::Msub => {
                if self.features.avx2 {
                    dynasm!(self.ops
                        ; .arch x64
                        ; vmulps xmm0, xmm0, xmm1
                        ; vmovaps xmm2, OWORD [rbp + OFF_ACC]
                        ; vsubps xmm0, xmm2, xmm0
                    );
                } else {
                    dynasm!(self.ops
                        ; .arch x64
                        ; mulps xmm0, xmm1
                        ; movaps xmm2, OWORD [rbp + OFF_ACC]
                        ; subps xmm2, xmm0
                        ; movaps xmm0, xmm2
                    );
                }
            }
            FastKind::OpMula => {
                dynasm!(self.ops
                    ; .arch x64
                    ; pshufd xmm0, xmm0, SHUF_OPM_A
                    ; pshufd xmm1, xmm1, SHUF_OPM_B
                    ; mulps xmm0, xmm1
                );
            }
            FastKind::OpMsub => {
                dynasm!(self.ops
                    ; .arch x64
                    ; pshufd xmm0, xmm0, SHUF_OPM_A
                    ; pshufd xmm1, xmm1, SHUF_OPM_B
                    ; mulps xmm0, xmm1
                    ; movaps xmm2, OWORD [rbp + OFF_ACC]
                    ; subps xmm2, xmm0
                    ; movaps xmm0, xmm2
                );
            }
        }

        self.emit_fast_clamp_xmm0();
        if to_acc {
            self.emit_store_xmm0_masked(OFF_ACC, eff_dest);
        } else if fd != 0 {
            self.emit_store_xmm0_masked(vf_off(fd), eff_dest);
        }
        if plan.compute_mac {
            self.emit_fast_mac_from_xmm0(eff_dest);
        }
        true
    }

    /// Emit Lower non-branch instruction (`!has_i_bit`).
    fn emit_lower_non_branch(&mut self, liw: &VuLiwInfo) {
        let lower = liw.lower;
        let dest = ((lower >> 21) & 0xF) as u8;
        let ft = ((lower >> 16) & 0x1F) as usize;
        let fs = ((lower >> 11) & 0x1F) as usize;
        let fd = ((lower >> 6) & 0x1F) as usize;
        let it = ft & 0xF;
        let is = fs & 0xF;
        let id = fd & 0xF;

        if (lower & 0x8000_0000) != 0 {
            // Lower Type 1/3/4/5 (`bit 31 == 1`)
            let funct = lower & 0x3F;
            let op11 = lower & 0x7FF;

            // `VU1` EFU opcodes (`exec_efu_op`) take priority when `is_vu1`.
            if self.is_vu1 && funct >= 0x3C && liw.efu_latency > 0 {
                let helper = vu_lower_efu as *const () as usize;
                let lower_i32 = lower as i32;
                #[cfg(windows)]
                dynasm!(self.ops ; .arch x64 ; mov rcx, rbp ; mov edx, lower_i32);
                #[cfg(not(windows))]
                dynasm!(self.ops ; .arch x64 ; mov rdi, rbp ; mov esi, lower_i32);
                self.emit_call_helper(helper);
                return;
            }

            match funct {
                // VIADD
                0x30 => {
                    self.emit_load_vi_eax(is);
                    self.emit_load_vi_ecx(it);
                    dynasm!(self.ops ; .arch x64 ; add eax, ecx);
                    self.emit_store_vi_ax(id);
                }
                // VISUB
                0x31 => {
                    self.emit_load_vi_eax(is);
                    self.emit_load_vi_ecx(it);
                    dynasm!(self.ops ; .arch x64 ; sub eax, ecx);
                    self.emit_store_vi_ax(id);
                }
                // VIADDI
                0x32 => {
                    let raw = (fd & 0x1F) as i8;
                    let simm5 = i32::from((raw << 3) >> 3);
                    self.emit_load_vi_eax(is);
                    if simm5 != 0 {
                        dynasm!(self.ops ; .arch x64 ; add eax, simm5);
                    }
                    self.emit_store_vi_ax(it);
                }
                // VIAND
                0x34 => {
                    self.emit_load_vi_eax(is);
                    self.emit_load_vi_ecx(it);
                    dynasm!(self.ops ; .arch x64 ; and eax, ecx);
                    self.emit_store_vi_ax(id);
                }
                // VIOR
                0x35 => {
                    self.emit_load_vi_eax(is);
                    self.emit_load_vi_ecx(it);
                    dynasm!(self.ops ; .arch x64 ; or eax, ecx);
                    self.emit_store_vi_ax(id);
                }
                0x3C..=0x3F => match op11 {
                    // MOVE.dest ft, fs
                    0x33C => {
                        if ft != 0 && dest != 0 {
                            let off = vf_off(fs);
                            dynasm!(self.ops ; .arch x64 ; movaps xmm0, OWORD [rbp + off]);
                            self.emit_store_xmm0_masked(vf_off(ft), dest);
                        }
                    }
                    // MR32.dest ft, fs
                    0x33D => {
                        if ft != 0 && dest != 0 {
                            let off = vf_off(fs);
                            dynasm!(self.ops ; .arch x64 ; pshufd xmm0, OWORD [rbp + off], SHUF_MR32);
                            self.emit_store_xmm0_masked(vf_off(ft), dest);
                        }
                    }
                    // LQI.dest ft, (is++)
                    0x37C => {
                        self.emit_load_vi_eax(is);
                        dynasm!(self.ops
                            ; .arch x64
                            ; mov ecx, eax
                            ; shl eax, 4
                            ; and eax, r13d
                            ; movaps xmm0, OWORD [r12 + rax]
                        );
                        if ft != 0 && dest != 0 {
                            self.emit_store_xmm0_masked(vf_off(ft), dest);
                        }
                        if is != 0 {
                            dynasm!(self.ops ; .arch x64 ; lea eax, [rcx + 1]);
                            self.emit_store_vi_ax(is);
                        }
                    }
                    // SQI.dest fs, (it++)
                    0x37D => {
                        self.emit_load_vi_eax(it);
                        self.emit_store_vf_to_data_mem(fs, dest);
                        if it != 0 {
                            self.emit_load_vi_eax(it);
                            dynasm!(self.ops ; .arch x64 ; add eax, 1);
                            self.emit_store_vi_ax(it);
                        }
                    }
                    // LQD.dest ft, (--is)
                    0x37E => {
                        self.emit_load_vi_eax(is);
                        dynasm!(self.ops ; .arch x64 ; sub eax, 1 ; movzx eax, ax);
                        self.emit_store_vi_ax(is);
                        if ft != 0 && dest != 0 {
                            dynasm!(self.ops
                                ; .arch x64
                                ; shl eax, 4
                                ; and eax, r13d
                                ; movaps xmm0, OWORD [r12 + rax]
                            );
                            self.emit_store_xmm0_masked(vf_off(ft), dest);
                        }
                    }
                    // SQD.dest fs, (--it)
                    0x37F => {
                        self.emit_load_vi_eax(it);
                        dynasm!(self.ops ; .arch x64 ; sub eax, 1 ; movzx eax, ax);
                        self.emit_store_vi_ax(it);
                        self.emit_store_vf_to_data_mem(fs, dest);
                    }
                    // DIV / SQRT / RSQRT
                    0x3BC..=0x3BE => {
                        let helper = vu_lower_fdiv as *const () as usize;
                        let lower_i32 = lower as i32;
                        #[cfg(windows)]
                        dynasm!(self.ops ; .arch x64 ; mov rcx, rbp ; mov edx, lower_i32);
                        #[cfg(not(windows))]
                        dynasm!(self.ops ; .arch x64 ; mov rdi, rbp ; mov esi, lower_i32);
                        self.emit_call_helper(helper);
                    }
                    // WAITQ / WAITP (stalls already handled pre-LIW)
                    0x3BF | 0x7BF => {}
                    // MTIR it, fs[fsf]
                    0x3FC => {
                        let fsf = ((lower >> 21) & 3) as i32;
                        let off = vf_off(fs) + fsf * 4;
                        dynasm!(self.ops ; .arch x64 ; movzx eax, WORD [rbp + off]);
                        self.emit_store_vi_ax(it);
                    }
                    // MFIR.dest ft, is
                    0x3FD => {
                        if ft != 0 && dest != 0 {
                            if is == 0 {
                                dynasm!(self.ops ; .arch x64 ; xor eax, eax);
                            } else {
                                let off = vi_off(is);
                                dynasm!(self.ops ; .arch x64 ; movsx eax, WORD [rbp + off]);
                            }
                            dynasm!(self.ops
                                ; .arch x64
                                ; movd xmm0, eax
                                ; pshufd xmm0, xmm0, 0
                            );
                            self.emit_store_xmm0_masked(vf_off(ft), dest);
                        }
                    }
                    // ILWR.dest it, (is)
                    0x3FE => {
                        self.emit_load_vi_eax(is);
                        self.emit_load_vi_from_data_mem(it, dest);
                    }
                    // ISWR.dest it, (is)
                    0x3FF => {
                        self.emit_load_vi_eax(is);
                        self.emit_store_vi_to_data_mem(it, dest);
                    }
                    // RNEXT.dest ft
                    0x43C => {
                        dynasm!(self.ops
                            ; .arch x64
                            ; mov eax, DWORD [rbp + OFF_R]
                            ; mov ecx, eax
                            ; shr ecx, 4
                            ; mov edx, eax
                            ; shr edx, 22
                            ; xor ecx, edx
                            ; and ecx, 1
                            ; shl eax, 1
                            ; xor eax, ecx
                            ; and eax, 0x007F_FFFF
                            ; mov DWORD [rbp + OFF_R], eax
                        );
                        if ft != 0 && dest != 0 {
                            dynasm!(self.ops
                                ; .arch x64
                                ; or eax, 0x3F80_0000
                                ; movd xmm0, eax
                                ; pshufd xmm0, xmm0, 0
                            );
                            self.emit_store_xmm0_masked(vf_off(ft), dest);
                        }
                    }
                    // RGET.dest ft
                    0x43D => {
                        if ft != 0 && dest != 0 {
                            dynasm!(self.ops
                                ; .arch x64
                                ; mov eax, DWORD [rbp + OFF_R]
                                ; and eax, 0x007F_FFFF
                                ; or eax, 0x3F80_0000
                                ; movd xmm0, eax
                                ; pshufd xmm0, xmm0, 0
                            );
                            self.emit_store_xmm0_masked(vf_off(ft), dest);
                        }
                    }
                    // RINIT R, fs[fsf]
                    0x43E => {
                        let fsf = ((lower >> 21) & 3) as i32;
                        let off = vf_off(fs) + fsf * 4;
                        dynasm!(self.ops
                            ; .arch x64
                            ; mov eax, DWORD [rbp + off]
                            ; and eax, 0x007F_FFFF
                            ; mov DWORD [rbp + OFF_R], eax
                        );
                    }
                    // RXOR R, fs[fsf]
                    0x43F => {
                        let fsf = ((lower >> 21) & 3) as i32;
                        let off = vf_off(fs) + fsf * 4;
                        dynasm!(self.ops
                            ; .arch x64
                            ; mov eax, DWORD [rbp + off]
                            ; xor eax, DWORD [rbp + OFF_R]
                            ; and eax, 0x007F_FFFF
                            ; mov DWORD [rbp + OFF_R], eax
                        );
                    }
                    // MFP.dest ft, P
                    0x67C => {
                        if ft != 0 && dest != 0 {
                            dynasm!(self.ops
                                ; .arch x64
                                ; movss xmm0, DWORD [rbp + OFF_P]
                                ; pshufd xmm0, xmm0, 0
                            );
                            self.emit_store_xmm0_masked(vf_off(ft), dest);
                        }
                    }
                    // XTOP it (`VU1` only)
                    0x6BC => {
                        if self.is_vu1 {
                            dynasm!(self.ops
                                ; .arch x64
                                ; movzx eax, WORD [r15 + OFF_CTX_VIF_TOP]
                                ; and eax, 0x03FF
                            );
                            self.emit_store_vi_ax(it);
                        }
                    }
                    // XITOP it
                    0x6BD => {
                        dynasm!(self.ops
                            ; .arch x64
                            ; movzx eax, WORD [r15 + OFF_CTX_VIF_ITOP]
                            ; and eax, 0x03FF
                        );
                        self.emit_store_vi_ax(it);
                    }
                    // XGKICK is (`VU1` only): records `xgkick_addr` in `VuRunCtx`; caller exits after post-LIW pipeline.
                    0x6FC if self.is_vu1 => {
                        self.emit_load_vi_eax(is);
                        dynasm!(self.ops
                            ; .arch x64
                            ; and eax, 0x03FF
                            ; mov WORD [r15 + OFF_CTX_XGKICK_ADDR], ax
                            ; mov BYTE [r15 + OFF_CTX_HAS_XGKICK], 1
                        );
                    }
                    _ => {}
                },
                _ => {}
            }
            return;
        }

        // Lower Type 7/8/9 (`bit 31 == 0`) non-branch ops.
        let op7 = (lower >> 25) & 0x7F;
        let simm11 = simm11_u16(lower);
        let imm15 = ((lower & 0x7FF) | (((lower >> 21) & 0xF) << 11)) as u16;
        let imm12 = ((lower & 0x7FF) | (((lower >> 21) & 0x1) << 11)) as u16;
        let imm24 = lower & 0x00FF_FFFF;

        match op7 {
            // LQ.dest ft, imm11(is)
            0x00 => {
                if ft != 0 && dest != 0 {
                    self.emit_load_vi_eax(is);
                    if simm11 != 0 {
                        dynasm!(self.ops ; .arch x64 ; add eax, i32::from(simm11));
                    }
                    dynasm!(self.ops
                        ; .arch x64
                        ; shl eax, 4
                        ; and eax, r13d
                        ; movaps xmm0, OWORD [r12 + rax]
                    );
                    self.emit_store_xmm0_masked(vf_off(ft), dest);
                }
            }
            // SQ.dest fs, imm11(it)
            0x01 => {
                self.emit_load_vi_eax(it);
                if simm11 != 0 {
                    dynasm!(self.ops ; .arch x64 ; add eax, i32::from(simm11));
                }
                self.emit_store_vf_to_data_mem(fs, dest);
            }
            // ILW.dest it, imm11(is)
            0x04 => {
                self.emit_load_vi_eax(is);
                if simm11 != 0 {
                    dynasm!(self.ops ; .arch x64 ; add eax, i32::from(simm11));
                }
                self.emit_load_vi_from_data_mem(it, dest);
            }
            // ISW.dest it, imm11(is)
            0x05 => {
                self.emit_load_vi_eax(is);
                if simm11 != 0 {
                    dynasm!(self.ops ; .arch x64 ; add eax, i32::from(simm11));
                }
                self.emit_store_vi_to_data_mem(it, dest);
            }
            // IADDIU it, is, imm15
            0x08 => {
                self.emit_load_vi_eax(is);
                dynasm!(self.ops ; .arch x64 ; add eax, i32::from(imm15));
                self.emit_store_vi_ax(it);
            }
            // ISUBIU it, is, imm15
            0x09 => {
                self.emit_load_vi_eax(is);
                dynasm!(self.ops ; .arch x64 ; sub eax, i32::from(imm15));
                self.emit_store_vi_ax(it);
            }
            // FCEQ vi01, imm24
            0x10 => {
                dynasm!(self.ops
                    ; .arch x64
                    ; mov eax, DWORD [rbp + OFF_CLIP_FLAG]
                    ; and eax, 0x00FF_FFFF
                    ; cmp eax, imm24 as i32
                    ; sete al
                    ; movzx eax, al
                );
                self.emit_store_vi_ax(1);
            }
            // FCSET imm24 (handled with same-LIW `CLIP` rule after Upper if `upper_is_clip`)
            0x11 => {
                if !liw.upper_is_clip {
                    let v = imm24 as i32;
                    dynasm!(self.ops
                        ; .arch x64
                        ; mov DWORD [rbp + OFF_CLIP_FLAG], v
                        ; mov DWORD [rbp + OFF_PIPE_CLIP0], v
                        ; mov DWORD [rbp + OFF_PIPE_CLIP1], v
                        ; mov DWORD [rbp + OFF_PIPE_CLIP2], v
                        ; mov DWORD [rbp + OFF_PIPE_CLIP_LATEST], v
                    );
                }
            }
            // FCAND vi01, imm24
            0x12 => {
                dynasm!(self.ops
                    ; .arch x64
                    ; test DWORD [rbp + OFF_CLIP_FLAG], imm24 as i32
                    ; setnz al
                    ; movzx eax, al
                );
                self.emit_store_vi_ax(1);
            }
            // FCOR vi01, imm24
            0x13 => {
                dynasm!(self.ops
                    ; .arch x64
                    ; mov eax, DWORD [rbp + OFF_CLIP_FLAG]
                    ; or eax, imm24 as i32
                    ; and eax, 0x00FF_FFFF
                    ; cmp eax, 0x00FF_FFFF
                    ; sete al
                    ; movzx eax, al
                );
                self.emit_store_vi_ax(1);
            }
            // FSEQ it, imm12
            0x14 => {
                dynasm!(self.ops
                    ; .arch x64
                    ; movzx eax, WORD [rbp + OFF_STATUS_FLAG]
                    ; and eax, 0x0FFF
                    ; cmp eax, i32::from(imm12)
                    ; sete al
                    ; movzx eax, al
                );
                self.emit_store_vi_ax(it);
            }
            // FSSET imm12
            0x15 => {
                let sticky = i32::from(imm12 & 0x0FC0);
                dynasm!(self.ops
                    ; .arch x64
                    ; movzx eax, WORD [rbp + OFF_STATUS_FLAG]
                    ; and eax, 0x003F
                    ; or eax, sticky
                    ; mov WORD [rbp + OFF_STATUS_FLAG], ax
                );
            }
            // FSAND it, imm12
            0x16 => {
                dynasm!(self.ops
                    ; .arch x64
                    ; movzx eax, WORD [rbp + OFF_STATUS_FLAG]
                    ; and eax, i32::from(imm12)
                );
                self.emit_store_vi_ax(it);
            }
            // FSOR it, imm12
            0x17 => {
                dynasm!(self.ops
                    ; .arch x64
                    ; movzx eax, WORD [rbp + OFF_STATUS_FLAG]
                    ; or eax, i32::from(imm12)
                    ; and eax, 0x0FFF
                );
                self.emit_store_vi_ax(it);
            }
            // FMEQ it, is
            0x18 => {
                self.emit_load_vi_ecx(is);
                dynasm!(self.ops
                    ; .arch x64
                    ; movzx eax, WORD [rbp + OFF_MAC_FLAG]
                    ; cmp eax, ecx
                    ; sete al
                    ; movzx eax, al
                );
                self.emit_store_vi_ax(it);
            }
            // FMAND it, is
            0x1A => {
                self.emit_load_vi_ecx(is);
                dynasm!(self.ops
                    ; .arch x64
                    ; movzx eax, WORD [rbp + OFF_MAC_FLAG]
                    ; and eax, ecx
                );
                self.emit_store_vi_ax(it);
            }
            // FMOR it, is
            0x1B => {
                self.emit_load_vi_ecx(is);
                dynasm!(self.ops
                    ; .arch x64
                    ; movzx eax, WORD [rbp + OFF_MAC_FLAG]
                    ; or eax, ecx
                );
                self.emit_store_vi_ax(it);
            }
            // FCGET it
            0x1C => {
                dynasm!(self.ops
                    ; .arch x64
                    ; mov eax, DWORD [rbp + OFF_CLIP_FLAG]
                    ; and eax, 0x0FFF
                );
                self.emit_store_vi_ax(it);
            }
            _ => {}
        }
    }

    /// Store `vf[fs]` to `[r12 + ((eax << 4) & r13d)]` honoring `dest`.
    fn emit_store_vf_to_data_mem(&mut self, fs: usize, dest: u8) {
        if dest == 0 {
            return;
        }
        let vf = vf_off(fs);
        dynasm!(self.ops
            ; .arch x64
            ; shl eax, 4
            ; and eax, r13d
        );
        if dest == 0xF {
            dynasm!(self.ops
                ; .arch x64
                ; movaps xmm0, OWORD [rbp + vf]
                ; movaps OWORD [r12 + rax], xmm0
            );
            return;
        }
        for lane in 0..4usize {
            if (dest & (1 << (3 - lane))) != 0 {
                let l_off = (lane as i32) * 4;
                let src_off = vf + l_off;
                dynasm!(self.ops
                    ; .arch x64
                    ; mov ecx, DWORD [rbp + src_off]
                    ; mov DWORD [r12 + rax + l_off], ecx
                );
            }
        }
    }

    /// Load `vi[it]` from `[r12 + ((eax << 4) & r13d) + lane_off]` honoring `dest`.
    fn emit_load_vi_from_data_mem(&mut self, it: usize, dest: u8) {
        if (it & 15) == 0 {
            return;
        }
        let lane_off = if (dest & 0b1000) != 0 {
            0
        } else if (dest & 0b0100) != 0 {
            4
        } else if (dest & 0b0010) != 0 {
            8
        } else if (dest & 0b0001) != 0 {
            12
        } else {
            return;
        };
        dynasm!(self.ops
            ; .arch x64
            ; shl eax, 4
            ; and eax, r13d
            ; movzx ecx, WORD [r12 + rax + lane_off]
        );
        let dst = vi_off(it);
        dynasm!(self.ops ; .arch x64 ; mov WORD [rbp + dst], cx);
    }

    /// Store zero-extended `vi[it]` to `[r12 + ((eax << 4) & r13d) + lane_off]` for each enabled lane.
    fn emit_store_vi_to_data_mem(&mut self, it: usize, dest: u8) {
        if dest == 0 {
            return;
        }
        self.emit_load_vi_ecx(it);
        dynasm!(self.ops
            ; .arch x64
            ; shl eax, 4
            ; and eax, r13d
        );
        for lane in 0..4usize {
            if (dest & (1 << (3 - lane))) != 0 {
                let l_off = (lane as i32) * 4;
                dynasm!(self.ops ; .arch x64 ; mov DWORD [r12 + rax + l_off], ecx);
            }
        }
    }

    /// Emit post-LIW pipeline shifts: `fmac_pipe` (if any FMAC VF write exists), `clip_queue`
    /// (ONLY if `plan.shift_clip_queue`), `mac_queue` (ONLY if `plan.shift_mac_queue`), and
    /// `fdiv_cycles`/`efu_cycles` (ONLY if `cfg.has_fdiv`/`cfg.has_efu`).
    fn emit_post_liw_pipeline(&mut self, liw: &VuLiwInfo, plan: LiwFlagPlan) {
        // 1. Shift 3-stage FMAC hazard pipe (6 bytes).
        if self.cfg.has_any_fmac_vf_write {
            let packed_fmac =
                u16::from(liw.upper_fmac_write.0) | (u16::from(liw.upper_fmac_write.1) << 8);
            dynasm!(self.ops
                ; .arch x64
                ; mov eax, DWORD [rbp + OFF_PIPE_FMAC0]
                ; mov DWORD [rbp + OFF_PIPE_FMAC1], eax
                ; mov WORD [rbp + OFF_PIPE_FMAC0], packed_fmac as i16
            );
        }

        // 2. Shift 4-cycle CLIP queue ONLY if `plan.shift_clip_queue` (Guardrail #2).
        if plan.shift_clip_queue {
            dynasm!(self.ops
                ; .arch x64
                ; mov eax, DWORD [rbp + OFF_PIPE_CLIP2]
                ; mov DWORD [rbp + OFF_CLIP_FLAG], eax
                ; mov eax, DWORD [rbp + OFF_PIPE_CLIP1]
                ; mov DWORD [rbp + OFF_PIPE_CLIP2], eax
                ; mov eax, DWORD [rbp + OFF_PIPE_CLIP0]
                ; mov DWORD [rbp + OFF_PIPE_CLIP1], eax
                ; mov eax, DWORD [rbp + OFF_PIPE_CLIP_LATEST]
                ; mov DWORD [rbp + OFF_PIPE_CLIP0], eax
            );
        }

        // 3. Shift 4-cycle MAC/Status queue ONLY if `plan.shift_mac_queue` (Guardrail #2).
        if plan.shift_mac_queue {
            let helper = vu_shift_mac_queue as *const () as usize;
            #[cfg(windows)]
            dynasm!(self.ops ; .arch x64 ; mov rcx, rbp ; mov edx, ebx);
            #[cfg(not(windows))]
            dynasm!(self.ops ; .arch x64 ; mov rdi, rbp ; mov esi, ebx);
            self.emit_call_helper(helper);
        }

        // 4. Tick active `FDIV`/`EFU` countdowns ONLY when the microprogram actually uses them!
        if self.cfg.has_fdiv || self.cfg.has_efu {
            let skip = self.ops.new_dynamic_label();
            let tick = self.ops.new_dynamic_label();
            if self.cfg.has_fdiv {
                dynasm!(self.ops ; .arch x64 ; cmp BYTE [rbp + OFF_PIPE_FDIV_CYCLES], 0 ; jne =>tick);
            }
            if self.cfg.has_efu {
                dynasm!(self.ops ; .arch x64 ; cmp BYTE [rbp + OFF_PIPE_EFU_CYCLES], 0 ; jne =>tick);
            }
            dynasm!(self.ops ; .arch x64 ; jmp =>skip ; =>tick);
            let helper = vu_tick_fdiv_efu as *const () as usize;
            #[cfg(windows)]
            dynasm!(self.ops ; .arch x64 ; mov rcx, rbp);
            #[cfg(not(windows))]
            dynasm!(self.ops ; .arch x64 ; mov rdi, rbp);
            self.emit_call_helper(helper);
            dynasm!(self.ops ; .arch x64 ; =>skip);
        }
    }

    /// Emit pre-LIW cycle budget + FMAC/FDIV/EFU stall guard for `liw` at `pc`.
    /// On stall exhaustion or budget == 0, writes `vu.tpc = pc` and returns to trampoline.
    fn emit_pre_liw_budget_and_stalls(&mut self, pc: u16, liw: &VuLiwInfo) {
        let yield_here = self.ops.new_dynamic_label();
        let ready = self.ops.new_dynamic_label();

        dynasm!(self.ops
            ; .arch x64
            ; test r14d, r14d
            ; jle =>yield_here
        );

        let needs_fmac_check = self.cfg.has_any_fmac_vf_write && liw.reads_any_vf;
        let needs_fdiv_check = liw.fdiv_latency > 0 || liw.is_waitq;
        let needs_efu_check = liw.efu_latency > 0 || liw.is_waitp;

        if needs_fmac_check || needs_fdiv_check || needs_efu_check {
            let do_stall = self.ops.new_dynamic_label();
            let ready_after_stall = self.ops.new_dynamic_label();
            // Fast inline bypass when all relevant pipeline hazard units are idle!
            if needs_fmac_check {
                dynasm!(self.ops
                    ; .arch x64
                    ; cmp DWORD [rbp + OFF_PIPE_FMAC0], 0
                    ; jne =>do_stall
                    ; cmp WORD [rbp + OFF_PIPE_FMAC2], 0
                    ; jne =>do_stall
                );
            }
            if needs_fdiv_check {
                dynasm!(self.ops ; .arch x64 ; cmp BYTE [rbp + OFF_PIPE_FDIV_CYCLES], 0 ; jne =>do_stall);
            }
            if needs_efu_check {
                dynasm!(self.ops ; .arch x64 ; cmp BYTE [rbp + OFF_PIPE_EFU_CYCLES], 0 ; jne =>do_stall);
            }
            dynasm!(self.ops ; .arch x64 ; jmp =>ready ; =>do_stall);

            let ul_packed = (u64::from(liw.lower) | (u64::from(liw.upper) << 32)) as i64;
            let ibit_hi = (u64::from(liw.has_i_bit) << 32) as i64;
            let helper = vu_consume_stalls as *const () as usize;
            #[cfg(windows)]
            dynasm!(self.ops
                ; .arch x64
                ; mov rcx, rbp
                ; mov rdx, QWORD ul_packed
                ; mov r8d, r14d
                ; mov rax, QWORD ibit_hi
                ; or r8, rax
            );
            #[cfg(not(windows))]
            dynasm!(self.ops
                ; .arch x64
                ; mov rdi, rbp
                ; mov rsi, QWORD ul_packed
                ; mov edx, r14d
                ; mov rax, QWORD ibit_hi
                ; or rdx, rax
            );
            self.emit_call_helper(helper);
            dynasm!(self.ops
                ; .arch x64
                ; test eax, 0x8000_0000u32 as i32
                ; jz =>ready_after_stall
                ; xor r14d, r14d
                ; mov WORD [rbp + OFF_TPC], pc as i16
                ; ret
                ; =>ready_after_stall
                ; sub r14d, eax
                ; test r14d, r14d
                ; jle =>yield_here
            );
        }

        dynasm!(self.ops
            ; .arch x64
            ; jmp =>ready
            ; =>yield_here
            ; mov WORD [rbp + OFF_TPC], pc as i16
            ; ret
            ; =>ready
            ; sub r14d, 1
        );
    }

    /// Emit Upper + Lower + post-LIW pipeline for a single non-branch LIW (or the non-branch
    /// execution body of a branch LIW after branch evaluation).
    fn emit_liw_body(&mut self, liw: &VuLiwInfo, plan: LiwFlagPlan) {
        if liw.has_m_bit {
            dynasm!(self.ops ; .arch x64 ; mov BYTE [r15 + OFF_CTX_M_BIT_HIT], 1);
        }

        if liw.has_i_bit {
            // `LOI`: Upper reads previous `I` first, THEN `vu.i = lower` (`triace.cpp`).
            self.emit_upper(liw, plan, false);
            dynasm!(self.ops ; .arch x64 ; mov DWORD [rbp + OFF_I], liw.lower as i32);
            self.emit_post_liw_pipeline(liw, plan);
            return;
        }

        // Check whether Lower overwrites a VF register read by Upper (`fs` or `ft`).
        let upper_fs = ((liw.upper >> 11) & 0x1F) as usize;
        let upper_ft = ((liw.upper >> 16) & 0x1F) as usize;
        let has_vf_conflict = liw
            .lower_vf_write
            .is_some_and(|w| usize::from(w) == upper_fs || usize::from(w) == upper_ft);

        if has_vf_conflict {
            let fs_off = vf_off(upper_fs);
            let ft_off = vf_off(upper_ft);
            dynasm!(self.ops
                ; .arch x64
                ; movaps xmm0, OWORD [rbp + fs_off]
                ; movaps OWORD [rsp + STACK_SAVED_VS], xmm0
                ; movaps xmm0, OWORD [rbp + ft_off]
                ; movaps OWORD [rsp + STACK_SAVED_VT], xmm0
            );
        }

        // Execute Lower first (so Lower reads pre-LIW registers and Upper wins on any conflict!).
        if !liw.lower_is_branch {
            self.emit_lower_non_branch(liw);
        }

        // Handle same-LIW `CLIP + FCSET`: `CLIP` shifts old `clip_latest` -> `new_clip`, then
        // `FCSET` sets `clip_flag` and `clip_queue[0..2]` while `clip_latest` becomes `new_clip`.
        if liw.upper_is_clip && liw.lower_is_fcset {
            self.emit_upper(liw, plan, has_vf_conflict);
            let fcset_val = (liw.lower & 0x00FF_FFFF) as i32;
            dynasm!(self.ops
                ; .arch x64
                ; mov DWORD [rbp + OFF_CLIP_FLAG], fcset_val
                ; mov DWORD [rbp + OFF_PIPE_CLIP0], fcset_val
                ; mov DWORD [rbp + OFF_PIPE_CLIP1], fcset_val
                ; mov DWORD [rbp + OFF_PIPE_CLIP2], fcset_val
            );
            self.emit_post_liw_pipeline(liw, plan);
            return;
        }

        self.emit_upper(liw, plan, has_vf_conflict);
        self.emit_post_liw_pipeline(liw, plan);
    }

    /// Emit an inline delay-slot LIW execution (used for branch delay slots and `E`-bit delay slots),
    /// yielding cleanly into `branch_delay_active` / `finish_after_slot` if `r14d == 0` before it!
    fn emit_inline_delay_slot(
        &mut self,
        delay_pc: u16,
        next_after_delay: Option<u16>,
        is_e_exit: bool,
        is_indirect_jump: bool,
    ) {
        let d_idx = usize::from(delay_pc);
        let d_liw = self.cfg.liws[d_idx];
        let d_plan = self.liveness.plans[d_idx];

        // If `r14d == 0` right before the delay slot, persist architectural delay-slot state and
        // yield cleanly (1 exact interpreter cycle will finish the delay slot on the next slice).
        let yield_before_slot = self.ops.new_dynamic_label();
        let run_slot = self.ops.new_dynamic_label();
        dynasm!(self.ops
            ; .arch x64
            ; test r14d, r14d
            ; jle =>yield_before_slot
            ; jmp =>run_slot
            ; =>yield_before_slot
            ; mov WORD [rbp + OFF_TPC], delay_pc as i16
        );
        if is_e_exit {
            dynasm!(self.ops ; .arch x64 ; mov BYTE [rbp + OFF_FINISH_AFTER_SLOT], 1);
        } else if is_indirect_jump {
            // `r11w` holds indirect target PC.
            dynasm!(self.ops
                ; .arch x64
                ; mov BYTE [rbp + OFF_BRANCH_DELAY_ACTIVE], 1
                ; mov WORD [rbp + OFF_BRANCH_DELAY_TARGET], r11w
            );
        } else if let Some(target) = next_after_delay {
            dynasm!(self.ops
                ; .arch x64
                ; mov BYTE [rbp + OFF_BRANCH_DELAY_ACTIVE], 1
                ; mov WORD [rbp + OFF_BRANCH_DELAY_TARGET], target as i16
            );
        }
        dynasm!(self.ops ; .arch x64 ; ret ; =>run_slot);

        // Check stalls for the delay slot itself!
        if (self.cfg.has_any_fmac_vf_write && d_liw.reads_any_vf)
            || d_liw.fdiv_latency > 0
            || d_liw.efu_latency > 0
            || d_liw.is_waitq
            || d_liw.is_waitp
        {
            let do_stall = self.ops.new_dynamic_label();
            let slot_after_stall = self.ops.new_dynamic_label();
            let slot_ready = self.ops.new_dynamic_label();
            if self.cfg.has_any_fmac_vf_write && d_liw.reads_any_vf {
                dynasm!(self.ops
                    ; .arch x64
                    ; cmp DWORD [rbp + OFF_PIPE_FMAC0], 0
                    ; jne =>do_stall
                    ; cmp WORD [rbp + OFF_PIPE_FMAC2], 0
                    ; jne =>do_stall
                );
            }
            if d_liw.fdiv_latency > 0 || d_liw.is_waitq {
                dynasm!(self.ops ; .arch x64 ; cmp BYTE [rbp + OFF_PIPE_FDIV_CYCLES], 0 ; jne =>do_stall);
            }
            if d_liw.efu_latency > 0 || d_liw.is_waitp {
                dynasm!(self.ops ; .arch x64 ; cmp BYTE [rbp + OFF_PIPE_EFU_CYCLES], 0 ; jne =>do_stall);
            }
            dynasm!(self.ops ; .arch x64 ; jmp =>slot_ready ; =>do_stall);

            // Preserve `r11w` (indirect jump target) across helper call if needed!
            if is_indirect_jump {
                dynasm!(self.ops ; .arch x64 ; mov WORD [rbp + OFF_BRANCH_DELAY_TARGET], r11w);
            }
            let ul_packed = (u64::from(d_liw.lower) | (u64::from(d_liw.upper) << 32)) as i64;
            let ibit_hi = (u64::from(d_liw.has_i_bit) << 32) as i64;
            let helper = vu_consume_stalls as *const () as usize;
            #[cfg(windows)]
            dynasm!(self.ops
                ; .arch x64
                ; mov rcx, rbp
                ; mov rdx, QWORD ul_packed
                ; mov r8d, r14d
                ; mov rax, QWORD ibit_hi
                ; or r8, rax
            );
            #[cfg(not(windows))]
            dynasm!(self.ops
                ; .arch x64
                ; mov rdi, rbp
                ; mov rsi, QWORD ul_packed
                ; mov edx, r14d
                ; mov rax, QWORD ibit_hi
                ; or rdx, rax
            );
            self.emit_call_helper(helper);
            if is_indirect_jump {
                dynasm!(self.ops ; .arch x64 ; movzx r11d, WORD [rbp + OFF_BRANCH_DELAY_TARGET]);
            }
            dynasm!(self.ops
                ; .arch x64
                ; test eax, 0x8000_0000u32 as i32
                ; jz =>slot_after_stall
                ; xor r14d, r14d
                ; jmp =>yield_before_slot
                ; =>slot_after_stall
                ; sub r14d, eax
                ; test r14d, r14d
                ; jle =>yield_before_slot
                ; =>slot_ready
            );
        }

        dynasm!(self.ops ; .arch x64 ; sub r14d, 1);

        // Save indirect target in `vu.branch_delay_target` across `emit_liw_body` (volatile `r11`!).
        if is_indirect_jump {
            dynasm!(self.ops ; .arch x64 ; mov WORD [rbp + OFF_BRANCH_DELAY_TARGET], r11w);
        }
        self.emit_liw_body(&d_liw, d_plan);

        if is_e_exit {
            let after_tpc = delay_pc.wrapping_add(1) & self.cfg.tpc_mask;
            dynasm!(self.ops
                ; .arch x64
                ; mov WORD [rbp + OFF_TPC], after_tpc as i16
                ; mov BYTE [rbp + OFF_RUNNING], 0
                ; mov BYTE [rbp + OFF_FINISH_AFTER_SLOT], 0
                ; ret
            );
            return;
        }

        if is_indirect_jump {
            dynasm!(self.ops
                ; .arch x64
                ; movzx eax, WORD [rbp + OFF_BRANCH_DELAY_TARGET]
                ; mov WORD [rbp + OFF_TPC], ax
                ; mov BYTE [rbp + OFF_BRANCH_DELAY_ACTIVE], 0
                ; ret
            );
            return;
        }

        let target = next_after_delay.unwrap_or(delay_pc.wrapping_add(1) & self.cfg.tpc_mask);
        if d_liw.lower_is_xgkick || d_liw.has_m_bit {
            dynasm!(self.ops
                ; .arch x64
                ; mov WORD [rbp + OFF_TPC], target as i16
                ; ret
            );
        } else if let Some(lbl) = self.pc_labels[usize::from(target)] {
            dynasm!(self.ops ; .arch x64 ; jmp =>lbl);
        } else {
            dynasm!(self.ops
                ; .arch x64
                ; mov WORD [rbp + OFF_TPC], target as i16
                ; ret
            );
        }
    }

    fn emit_pc(&mut self, pc: u16, entry_offsets: &mut [u32]) {
        let idx = usize::from(pc);
        let Some(lbl) = self.pc_labels[idx] else {
            return;
        };
        let liw = self.cfg.liws[idx];
        let plan = self.liveness.plans[idx];

        dynasm!(self.ops ; .arch x64 ; =>lbl);
        entry_offsets[idx] = self.ops.offset().0 as u32;

        self.emit_pre_liw_budget_and_stalls(pc, &liw);

        let delay_pc = pc.wrapping_add(1) & self.cfg.tpc_mask;
        let tpc_mask = self.cfg.tpc_mask;

        if liw.has_e_bit {
            self.emit_liw_body(&liw, plan);
            // If `E`-bit LIW also had `XGKICK` or `VU0` `M`-bit, persist `finish_after_slot = 1`
            // and return to `Bus::step_timers_with_vu` immediately so `XGKICK` kicks on this cycle!
            if liw.lower_is_xgkick || liw.has_m_bit {
                dynasm!(self.ops
                    ; .arch x64
                    ; mov WORD [rbp + OFF_TPC], delay_pc as i16
                    ; mov BYTE [rbp + OFF_FINISH_AFTER_SLOT], 1
                    ; ret
                );
            } else {
                self.emit_inline_delay_slot(delay_pc, None, true, false);
            }
            return;
        }

        let branch = classify_lower_branch(liw.lower, liw.has_i_bit, delay_pc, tpc_mask);
        match branch {
            VuBranchTarget::None => {
                self.emit_liw_body(&liw, plan);
                if liw.lower_is_xgkick || liw.has_m_bit {
                    dynasm!(self.ops
                        ; .arch x64
                        ; mov WORD [rbp + OFF_TPC], delay_pc as i16
                        ; ret
                    );
                } else if let Some(next_lbl) = self.pc_labels[usize::from(delay_pc)] {
                    dynasm!(self.ops ; .arch x64 ; jmp =>next_lbl);
                } else {
                    dynasm!(self.ops
                        ; .arch x64
                        ; mov WORD [rbp + OFF_TPC], delay_pc as i16
                        ; ret
                    );
                }
            }
            VuBranchTarget::Unconditional(target) => {
                let op7 = (liw.lower >> 25) & 0x7F;
                if op7 == 0x21 {
                    // `BAL it, imm11`: writes link `delay_pc + 1` before delay slot.
                    let it = ((liw.lower >> 16) & 0xF) as usize;
                    let link = delay_pc.wrapping_add(1) & tpc_mask;
                    if it != 0 {
                        let off = vi_off(it);
                        dynasm!(self.ops ; .arch x64 ; mov WORD [rbp + off], link as i16);
                    }
                }
                self.emit_liw_body(&liw, plan);
                if liw.has_m_bit {
                    dynasm!(self.ops
                        ; .arch x64
                        ; mov WORD [rbp + OFF_TPC], delay_pc as i16
                        ; mov BYTE [rbp + OFF_BRANCH_DELAY_ACTIVE], 1
                        ; mov WORD [rbp + OFF_BRANCH_DELAY_TARGET], target as i16
                        ; ret
                    );
                } else {
                    self.emit_inline_delay_slot(delay_pc, Some(target), false, false);
                }
            }
            VuBranchTarget::Indirect => {
                let op7 = (liw.lower >> 25) & 0x7F;
                let it = ((liw.lower >> 16) & 0xF) as usize;
                let is = ((liw.lower >> 11) & 0xF) as usize;
                // Read target from `vi[is]` BEFORE `JALR` writes `vi[it]` (`vu_jalr_same_reg`)!
                self.emit_load_vi_eax(is);
                dynasm!(self.ops
                    ; .arch x64
                    ; and eax, i32::from(tpc_mask)
                    ; mov WORD [rbp + OFF_BRANCH_DELAY_TARGET], ax
                );
                if op7 == 0x25 && it != 0 {
                    let link = delay_pc.wrapping_add(1) & tpc_mask;
                    let off = vi_off(it);
                    dynasm!(self.ops ; .arch x64 ; mov WORD [rbp + off], link as i16);
                }
                self.emit_liw_body(&liw, plan);
                dynasm!(self.ops ; .arch x64 ; movzx r11d, WORD [rbp + OFF_BRANCH_DELAY_TARGET]);
                if liw.has_m_bit {
                    dynasm!(self.ops
                        ; .arch x64
                        ; mov WORD [rbp + OFF_TPC], delay_pc as i16
                        ; mov BYTE [rbp + OFF_BRANCH_DELAY_ACTIVE], 1
                        ; ret
                    );
                } else {
                    self.emit_inline_delay_slot(delay_pc, None, false, true);
                }
            }
            VuBranchTarget::Conditional(target) => {
                let op7 = (liw.lower >> 25) & 0x7F;
                let it = ((liw.lower >> 16) & 0xF) as usize;
                let is = ((liw.lower >> 11) & 0xF) as usize;
                let fallthrough = pc.wrapping_add(2) & tpc_mask;
                let taken_lbl = self.ops.new_dynamic_label();

                // Evaluate branch condition against pre-LIW `VI` registers BEFORE `emit_liw_body`
                // (note: Upper never writes `VI`, and `emit_liw_body` skips Lower for branches,
                // so `VI` is unchanged across `emit_liw_body`!).
                match op7 {
                    0x28 => {
                        // IBEQ
                        self.emit_load_vi_eax(it);
                        self.emit_load_vi_ecx(is);
                        dynasm!(self.ops ; .arch x64 ; cmp ax, cx ; je =>taken_lbl);
                    }
                    0x29 => {
                        // IBNE
                        self.emit_load_vi_eax(it);
                        self.emit_load_vi_ecx(is);
                        dynasm!(self.ops ; .arch x64 ; cmp ax, cx ; jne =>taken_lbl);
                    }
                    0x2C => {
                        // IBLTZ
                        self.emit_load_vi_eax(is);
                        dynasm!(self.ops ; .arch x64 ; test ax, ax ; js =>taken_lbl);
                    }
                    0x2D => {
                        // IBGTZ
                        self.emit_load_vi_eax(is);
                        dynasm!(self.ops ; .arch x64 ; cmp ax, 0 ; jg =>taken_lbl);
                    }
                    0x2E => {
                        // IBLEZ
                        self.emit_load_vi_eax(is);
                        dynasm!(self.ops ; .arch x64 ; cmp ax, 0 ; jle =>taken_lbl);
                    }
                    0x2F => {
                        // IBGEZ
                        self.emit_load_vi_eax(is);
                        dynasm!(self.ops ; .arch x64 ; test ax, ax ; jns =>taken_lbl);
                    }
                    _ => unreachable!(),
                }

                // Not-taken path:
                self.emit_liw_body(&liw, plan);
                if liw.has_m_bit {
                    dynasm!(self.ops
                        ; .arch x64
                        ; mov WORD [rbp + OFF_TPC], delay_pc as i16
                        ; ret
                    );
                } else if let Some(d_lbl) = self.pc_labels[usize::from(delay_pc)] {
                    // Not-taken falls straight into normal delay slot PC (`delay_pc -> fallthrough`)!
                    dynasm!(self.ops ; .arch x64 ; jmp =>d_lbl);
                } else {
                    self.emit_inline_delay_slot(delay_pc, Some(fallthrough), false, false);
                }

                // Taken path:
                dynasm!(self.ops ; .arch x64 ; =>taken_lbl);
                self.emit_liw_body(&liw, plan);
                if liw.has_m_bit {
                    dynasm!(self.ops
                        ; .arch x64
                        ; mov WORD [rbp + OFF_TPC], delay_pc as i16
                        ; mov BYTE [rbp + OFF_BRANCH_DELAY_ACTIVE], 1
                        ; mov WORD [rbp + OFF_BRANCH_DELAY_TARGET], target as i16
                        ; ret
                    );
                } else {
                    self.emit_inline_delay_slot(delay_pc, Some(target), false, false);
                }
            }
        }
    }
}

/// Emit native x86-64 code and per-PC entry offsets for a `VU0`/`VU1` microprogram CFG.
pub fn emit_vu_program(
    cfg: &VuCfg,
    liveness: &VuLiveness,
    features: HostCpuFeatures,
    fpu_mode: JitFpuMode,
) -> Result<EmittedVuProgram, String> {
    let mut em = VuEmitter::new(cfg, liveness, features, fpu_mode);
    let mut entry_offsets = vec![u32::MAX; cfg.unit.max_liws()].into_boxed_slice();

    for &pc in &cfg.reachable_pcs {
        em.emit_pc(pc, &mut entry_offsets);
    }

    em.ops
        .commit()
        .map_err(|err| format!("VU microprogram commit failed: {err}"))?;
    let code = em
        .ops
        .finalize()
        .map_err(|err| format!("VU microprogram finalize failed: {err}"))?;

    Ok(EmittedVuProgram {
        code,
        entry_offsets,
    })
}

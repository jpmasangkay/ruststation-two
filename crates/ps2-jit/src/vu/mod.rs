//! `VU0` / `VU1` x86-64 Micro-JIT with Whole-CFG 4-Cycle Flag Liveness (`VuJit`).
//!
//! Implements [`ps2_core::vu::VuMicroRunner`] via static dispatch (monomorphized — zero `dyn Trait`,
//! zero `unsafe` in `ps2-core`, zero heap allocations in the hot execution loop).

pub mod cache;
pub mod cfg;
pub mod helpers;
pub mod liveness;
#[cfg(target_arch = "x86_64")]
pub mod x64;

use ps2_core::vu::micro::{step_micro_liw_with_io, VuMicroIo, VuMicroStepOutcome};
use ps2_core::vu::{VuMicroRunner, VuRunnerTelemetry, VuState, VuUnit};

use crate::cpu_features::HostCpuFeatures;
use crate::JitFpuMode;

pub use cache::{VuCodeCache, VuJitStats};
pub use liveness::{analyze_vu_liveness, LiwFlagPlan, VuLiveness};

/// Configuration flags for [`VuJit`].
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct VuJitConfig {
    /// Compile-time FMAC lowering mode (`Exact` by default; `FastHostClamp` opt-in).
    pub fpu_mode: JitFpuMode,
    /// Optional host SIMD feature clamp for `SSE2` / `SSE4.1` / `AVX2` parity tests.
    pub feature_clamp: Option<HostCpuFeatures>,
    /// When `false` (default, Decision #2), `VU1` `E`-bit exit liveness treats `MAC`/`Status`/`CLIP`
    /// as dead-out unless read inside the microprogram (matching hardware EE unobservability and
    /// enabling full dead-flag elision on `OSDSYS` and 3D shaders). Set to `true` for synthetic
    /// unit tests that directly inspect `vu1.status_flag` / `vu1.mac_flag` after `E`-bit.
    pub exact_vu1_exit_flags: bool,
}

impl Default for VuJitConfig {
    fn default() -> Self {
        Self {
            fpu_mode: JitFpuMode::Exact,
            feature_clamp: None,
            exact_vu1_exit_flags: false,
        }
    }
}

/// `VU0` / `VU1` x86-64 Microprogram Dynamic Recompiler runtime.
pub struct VuJit {
    config: VuJitConfig,
    features: HostCpuFeatures,
    cache: VuCodeCache,
    #[cfg(target_arch = "x86_64")]
    trampoline: Option<x64::VuTrampoline>,
    #[cfg(target_arch = "x86_64")]
    trampoline_failed: bool,
}

impl Default for VuJit {
    fn default() -> Self {
        Self::new(VuJitConfig::default())
    }
}

impl VuJit {
    #[must_use]
    pub fn new(config: VuJitConfig) -> Self {
        let detected = HostCpuFeatures::detect();
        let features = match config.feature_clamp {
            Some(cap) => detected.clamp_to(cap),
            None => detected,
        };
        Self {
            config,
            features,
            cache: VuCodeCache::new(),
            #[cfg(target_arch = "x86_64")]
            trampoline: None,
            #[cfg(target_arch = "x86_64")]
            trampoline_failed: false,
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[inline]
    fn ensure_trampoline(&mut self) -> bool {
        if self.trampoline.is_some() {
            return true;
        }
        if self.trampoline_failed {
            return false;
        }
        match x64::VuTrampoline::try_new() {
            Ok(t) => {
                self.trampoline = Some(t);
                true
            }
            Err(err) => {
                tracing::warn!(%err, "VuJit trampoline allocation failed; falling back to interpreter");
                self.trampoline_failed = true;
                false
            }
        }
    }

    #[inline]
    pub const fn stats(&self) -> VuJitStats {
        self.cache.stats
    }

    #[inline]
    pub fn is_native_active(&self) -> bool {
        #[cfg(target_arch = "x86_64")]
        {
            !self.trampoline_failed
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            false
        }
    }

    pub fn invalidate_all(&mut self) {
        self.cache.invalidate_all();
    }

    #[cfg(target_arch = "x86_64")]
    fn compile_and_lookup(
        &mut self,
        unit: VuUnit,
        pc: u16,
        code_mem: &[u8],
        code_epoch: u64,
    ) -> Option<*const u8> {
        if let Some(ptr) = self.cache.lookup_entry_ptr(unit, pc, code_mem, code_epoch) {
            return Some(ptr);
        }

        let start_tpc = pc & unit.tpc_mask();
        let vu_cfg = cfg::build_vu_cfg(unit, code_mem, start_tpc);
        let liveness = liveness::analyze_vu_liveness(&vu_cfg, self.config.exact_vu1_exit_flags);
        let emitted = match x64::emit::emit_vu_program(
            &vu_cfg,
            &liveness,
            self.features,
            self.config.fpu_mode,
        ) {
            Ok(e) => e,
            Err(err) => {
                tracing::warn!(?unit, tpc = start_tpc, %err, "VuJit emit failed");
                return None;
            }
        };
        match self.cache.insert_program(
            unit,
            start_tpc,
            code_epoch,
            vu_cfg.content_hash,
            vu_cfg.reachable_pcs,
            emitted.entry_offsets,
            &emitted.code,
            liveness.fmac_flags_elided,
            liveness.fmac_flags_kept,
        ) {
            Ok(entry_ptr) => entry_ptr,
            Err(err) => {
                tracing::warn!(?unit, tpc = start_tpc, %err, "VuJit cache insert failed");
                None
            }
        }
    }

    #[inline]
    fn add_cycles(&mut self, unit: VuUnit, jit: u32, interp: u32) {
        match unit {
            VuUnit::Vu0 => {
                self.cache.stats.vu0_jit_cycles += u64::from(jit);
                self.cache.stats.vu0_interp_cycles += u64::from(interp);
            }
            VuUnit::Vu1 => {
                self.cache.stats.vu1_jit_cycles += u64::from(jit);
                self.cache.stats.vu1_interp_cycles += u64::from(interp);
            }
        }
    }
}

impl VuMicroRunner for VuJit {
    fn run_vu_cycles(
        &mut self,
        unit: VuUnit,
        vu: &mut VuState,
        code_mem: &[u8],
        data_mem: &mut [u8],
        code_epoch: u64,
        io: VuMicroIo,
        max_cycles: u32,
    ) -> (u32, VuMicroStepOutcome) {
        let tpc_mask = unit.tpc_mask();
        #[cfg(not(target_arch = "x86_64"))]
        {
            let mut consumed = 0u32;
            while consumed < max_cycles && vu.running && !vu.xgkick_stall {
                let out = step_micro_liw_with_io(vu, code_mem, data_mem, tpc_mask, io);
                consumed += 1;
                if out.xgkick_addr.is_some() || out.m_bit_hit || !vu.running {
                    self.add_cycles(unit, 0, consumed);
                    return (consumed, out);
                }
            }
            self.add_cycles(unit, 0, consumed);
            (consumed, VuMicroStepOutcome::NONE)
        }
        #[cfg(target_arch = "x86_64")]
        {
            if max_cycles == 0 || !vu.running || vu.xgkick_stall || !self.ensure_trampoline() {
                let mut consumed = 0u32;
                while consumed < max_cycles && vu.running && !vu.xgkick_stall {
                    let out = step_micro_liw_with_io(vu, code_mem, data_mem, tpc_mask, io);
                    consumed += 1;
                    if out.xgkick_addr.is_some() || out.m_bit_hit || !vu.running {
                        self.add_cycles(unit, 0, consumed);
                        return (consumed, out);
                    }
                }
                self.add_cycles(unit, 0, consumed);
                return (consumed, VuMicroStepOutcome::NONE);
            }

            let data_qwc_mask = (data_mem.len().saturating_sub(1) & !0xF) as u32;
            let mut total_consumed = 0u32;

            while total_consumed < max_cycles && vu.running && !vu.xgkick_stall {
                // Finish any pending mid-delay-slot or mid-stall transition via exact single-step
                // before jumping into a normal compiled LIW entry point.
                if vu.branch_delay_active
                    || vu.finish_after_slot
                    || vu.pipeline.stall_cycles_remaining > 0
                {
                    let out = step_micro_liw_with_io(vu, code_mem, data_mem, tpc_mask, io);
                    total_consumed += 1;
                    self.add_cycles(unit, 0, 1);
                    if out.xgkick_addr.is_some() || out.m_bit_hit || !vu.running {
                        return (total_consumed, out);
                    }
                    continue;
                }

                let cur_pc = vu.tpc & tpc_mask;
                let Some(entry_ptr) = self.compile_and_lookup(unit, cur_pc, code_mem, code_epoch)
                else {
                    let out = step_micro_liw_with_io(vu, code_mem, data_mem, tpc_mask, io);
                    total_consumed += 1;
                    self.add_cycles(unit, 0, 1);
                    if out.xgkick_addr.is_some() || out.m_bit_hit || !vu.running {
                        return (total_consumed, out);
                    }
                    continue;
                };

                let rem = max_cycles - total_consumed;
                let mut ctx = x64::VuRunCtx {
                    data_mem_ptr: data_mem.as_mut_ptr(),
                    data_qwc_mask,
                    initial_cycles: rem,
                    vif_top: io.vif_top,
                    vif_itop: io.vif_itop,
                    is_vu1: u8::from(io.is_vu1),
                    m_bit_hit: 0,
                    has_xgkick: 0,
                    _pad: 0,
                    xgkick_addr: 0,
                    _pad2: 0,
                    remaining_cycles: rem as i32,
                };

                let Some(ref trampoline) = self.trampoline else {
                    break;
                };

                // SAFETY: `entry_ptr` points to a live compiled microprogram inside `self.cache`'s
                // W^X slab; `vu` and `data_mem` are uniquely borrowed for this call.
                unsafe {
                    trampoline.run(vu, &mut ctx, entry_ptr, self.config.fpu_mode);
                }

                let ran = (rem as i32 - ctx.remaining_cycles).max(0) as u32;
                total_consumed += ran;
                self.add_cycles(unit, ran, 0);

                if ctx.has_xgkick != 0 || ctx.m_bit_hit != 0 || !vu.running {
                    let out = VuMicroStepOutcome {
                        xgkick_addr: if ctx.has_xgkick != 0 {
                            Some(ctx.xgkick_addr)
                        } else {
                            None
                        },
                        m_bit_hit: ctx.m_bit_hit != 0,
                        fdiv_flags: None,
                    };
                    return (total_consumed, out);
                }

                // Defensive progress guard: if native code returned without consuming a cycle
                // (e.g., exotic branch-in-delay-slot), step 1 cycle via interpreter.
                if ran == 0 && total_consumed < max_cycles {
                    let out = step_micro_liw_with_io(vu, code_mem, data_mem, tpc_mask, io);
                    total_consumed += 1;
                    self.add_cycles(unit, 0, 1);
                    if out.xgkick_addr.is_some() || out.m_bit_hit || !vu.running {
                        return (total_consumed, out);
                    }
                }
            }

            (total_consumed, VuMicroStepOutcome::NONE)
        }
    }

    #[inline]
    fn vu1_telemetry(&self) -> VuRunnerTelemetry {
        let s = self.cache.stats;
        VuRunnerTelemetry {
            vu1_programs_compiled: s.vu1_programs_compiled,
            vu1_jit_cycles: s.vu1_jit_cycles,
            vu1_interp_cycles: s.vu1_interp_cycles,
            vu1_flags_elided: s.vu1_flags_elided,
            vu1_flags_kept: s.vu1_flags_kept,
            epoch_hash_hits: s.epoch_hash_hits,
            epoch_recompiles: s.epoch_recompiles,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ps2_common::Reg128;
    use ps2_core::vu::VuInterpreterRunner;

    fn vf_splat(v: f32) -> Reg128 {
        let b = v.to_bits();
        Reg128::from_u32x4(b, b, b, b)
    }

    fn vf_lanes(lanes: [u32; 4]) -> Reg128 {
        Reg128::from_u32x4(lanes[0], lanes[1], lanes[2], lanes[3])
    }

    const UPPER_NOP: u32 = 0x0000_02FF;
    const UPPER_NOP_E: u32 = 0x4000_02FF;
    const UPPER_NOP_M: u32 = 0x2000_02FF;
    const LOWER_NOP: u32 = 0x8000_033C;

    const fn u_add(dest: u32, fd: u32, fs: u32, ft: u32) -> u32 {
        (dest << 21) | (ft << 16) | (fs << 11) | (fd << 6) | 0x28
    }
    const fn u_sub(dest: u32, fd: u32, fs: u32, ft: u32) -> u32 {
        (dest << 21) | (ft << 16) | (fs << 11) | (fd << 6) | 0x2C
    }
    const fn u_mul(dest: u32, fd: u32, fs: u32, ft: u32) -> u32 {
        (dest << 21) | (ft << 16) | (fs << 11) | (fd << 6) | 0x2A
    }
    const fn u_addi(dest: u32, fd: u32, fs: u32) -> u32 {
        (dest << 21) | (fs << 11) | (fd << 6) | 0x22
    }
    const fn u_adda(dest: u32, fs: u32, ft: u32) -> u32 {
        (dest << 21) | (ft << 16) | (fs << 11) | 0x2BC
    }
    const fn u_madd(dest: u32, fd: u32, fs: u32, ft: u32) -> u32 {
        (dest << 21) | (ft << 16) | (fs << 11) | (fd << 6) | 0x29
    }
    const fn u_msub(dest: u32, fd: u32, fs: u32, ft: u32) -> u32 {
        (dest << 21) | (ft << 16) | (fs << 11) | (fd << 6) | 0x2D
    }
    const fn u_abs(dest: u32, ft: u32, fs: u32) -> u32 {
        (dest << 21) | (ft << 16) | (fs << 11) | 0x1FD
    }
    const fn u_max(dest: u32, fd: u32, fs: u32, ft: u32) -> u32 {
        (dest << 21) | (ft << 16) | (fs << 11) | (fd << 6) | 0x2B
    }
    const fn u_mini(dest: u32, fd: u32, fs: u32, ft: u32) -> u32 {
        (dest << 21) | (ft << 16) | (fs << 11) | (fd << 6) | 0x2F
    }
    const fn u_clip(fs: u32, ft: u32) -> u32 {
        (0xE << 21) | (ft << 16) | (fs << 11) | 0x1FF
    }
    const fn u_itof0(dest: u32, ft: u32, fs: u32) -> u32 {
        (dest << 21) | (ft << 16) | (fs << 11) | 0x13C
    }
    const fn u_ftoi0(dest: u32, ft: u32, fs: u32) -> u32 {
        (dest << 21) | (ft << 16) | (fs << 11) | 0x17C
    }

    const fn l_lq(dest: u32, ft: u32, is: u32, imm11: i16) -> u32 {
        (dest << 21) | (ft << 16) | (is << 11) | ((imm11 as u32) & 0x7FF)
    }
    const fn l_sq(dest: u32, fs: u32, it: u32, imm11: i16) -> u32 {
        (0x01 << 25) | (dest << 21) | (it << 16) | (fs << 11) | ((imm11 as u32) & 0x7FF)
    }
    const fn l_iaddiu(it: u32, is: u32, imm15: u32) -> u32 {
        (0x08 << 25) | (((imm15 >> 11) & 0xF) << 21) | (it << 16) | (is << 11) | (imm15 & 0x7FF)
    }
    const fn l_fmand(it: u32, is: u32) -> u32 {
        (0x1A << 25) | (it << 16) | (is << 11)
    }
    const fn l_fsand(it: u32, imm12: u32) -> u32 {
        (0x14 << 25) | (((imm12 >> 11) & 1) << 21) | (it << 16) | (imm12 & 0x7FF)
    }
    const fn l_ibne(it: u32, is: u32, imm11: i16) -> u32 {
        (0x29 << 25) | (it << 16) | (is << 11) | ((imm11 as u32) & 0x7FF)
    }
    const fn l_move(dest: u32, ft: u32, fs: u32) -> u32 {
        (0x40 << 25) | (dest << 21) | (ft << 16) | (fs << 11) | 0x33C
    }
    const fn l_mr32(dest: u32, ft: u32, fs: u32) -> u32 {
        (0x40 << 25) | (dest << 21) | (ft << 16) | (fs << 11) | 0x33D
    }
    const fn l_div(fs: u32, fsf: u32, ft: u32, ftf: u32) -> u32 {
        (0x40 << 25) | (ftf << 23) | (fsf << 21) | (ft << 16) | (fs << 11) | 0x3BC
    }
    const fn l_waitq() -> u32 {
        (0x40 << 25) | 0x3BF
    }
    const fn l_esqrt(fs: u32, fsf: u32) -> u32 {
        (0x40 << 25) | (fsf << 21) | (fs << 11) | 0x73D
    }
    const fn l_waitp() -> u32 {
        (0x40 << 25) | 0x7BF
    }
    const fn l_xtop(it: u32) -> u32 {
        (0x40 << 25) | (it << 16) | 0x6BC
    }
    const fn l_xitop(it: u32) -> u32 {
        (0x40 << 25) | (it << 16) | 0x6BD
    }
    const fn l_xgkick(is: u32) -> u32 {
        (0x40 << 25) | (is << 11) | 0x6FC
    }

    fn write_vu_liws(code_mem: &mut [u8], liws: &[(u32, u32)]) {
        for (pc, &(upper, lower)) in liws.iter().enumerate() {
            let off = pc * 8;
            code_mem[off..off + 4].copy_from_slice(&lower.to_le_bytes());
            code_mem[off + 4..off + 8].copy_from_slice(&upper.to_le_bytes());
        }
    }

    fn assert_vu_state_parity(
        a: &VuState,
        b: &VuState,
        data_a: &[u8],
        data_b: &[u8],
        check_flags: bool,
        label: &str,
    ) {
        assert_eq!(a.vf, b.vf, "{label}: vf mismatch");
        assert_eq!(a.acc, b.acc, "{label}: acc mismatch");
        assert_eq!(a.vi, b.vi, "{label}: vi mismatch");
        assert_eq!(a.q, b.q, "{label}: q mismatch");
        assert_eq!(a.p, b.p, "{label}: p mismatch");
        assert_eq!(a.r, b.r, "{label}: r mismatch");
        assert_eq!(a.i, b.i, "{label}: i mismatch");
        assert_eq!(a.tpc, b.tpc, "{label}: tpc mismatch");
        assert_eq!(a.running, b.running, "{label}: running mismatch");
        assert_eq!(
            a.xgkick_stall, b.xgkick_stall,
            "{label}: xgkick_stall mismatch"
        );
        assert_eq!(data_a, data_b, "{label}: data_mem mismatch");
        if check_flags {
            assert_eq!(a.mac_flag, b.mac_flag, "{label}: mac_flag mismatch");
            assert_eq!(
                a.status_flag, b.status_flag,
                "{label}: status_flag mismatch"
            );
            assert_eq!(a.clip_flag, b.clip_flag, "{label}: clip_flag mismatch");
        }
    }

    #[test]
    fn vu_liveness_4cycle_pipeline_kill_safety_and_shift_preservation() {
        let mut code = vec![0u8; 16 * 1024];

        // Program A: `ADD; MUL; SUB; NOP; FMAND; E` -> ADD is 4 cycles before FMAND (MUST be live!),
        // and intermediate cycles MUST keep `shift_mac_queue == true` (Guardrail #2).
        let prog_a = [
            (u_add(0xF, 1, 2, 3), LOWER_NOP), // 0: ADD
            (u_mul(0xF, 4, 2, 3), LOWER_NOP), // 1: MUL
            (u_sub(0xF, 5, 2, 3), LOWER_NOP), // 2: SUB
            (UPPER_NOP, LOWER_NOP),           // 3: NOP
            (UPPER_NOP, l_fmand(1, 2)),       // 4: FMAND
            (UPPER_NOP_E, LOWER_NOP),         // 5: E
            (UPPER_NOP, LOWER_NOP),           // 6: delay slot
        ];
        write_vu_liws(&mut code, &prog_a);
        let cfg_a = cfg::build_vu_cfg(VuUnit::Vu1, &code, 0);
        let live_a = analyze_vu_liveness(&cfg_a, false);
        assert!(
            live_a.plans[0].compute_mac,
            "ADD 4 cycles before FMAND MUST stay live"
        );
        assert!(
            live_a.plans[1].shift_mac_queue,
            "intermediate cycle 1 must shift mac_queue"
        );
        assert!(
            live_a.plans[2].shift_mac_queue,
            "intermediate cycle 2 must shift mac_queue"
        );
        assert!(
            live_a.plans[3].shift_mac_queue,
            "intermediate cycle 3 must shift mac_queue"
        );

        // Program B: `ADD; SUB; NOP; NOP; NOP; FMAND; E` -> ADD is 5 cycles before FMAND (dead!),
        // while SUB is 4 cycles before FMAND (live!) and all 3 NOPs keep `shift_mac_queue = true`.
        let prog_b = [
            (u_add(0xF, 1, 2, 3), LOWER_NOP), // 0: ADD (5 cycles before FMAND -> DEAD!)
            (u_sub(0xF, 5, 2, 3), LOWER_NOP), // 1: SUB (4 cycles before FMAND -> LIVE!)
            (UPPER_NOP, LOWER_NOP),           // 2: NOP
            (UPPER_NOP, LOWER_NOP),           // 3: NOP
            (UPPER_NOP, LOWER_NOP),           // 4: NOP
            (UPPER_NOP, l_fmand(1, 2)),       // 5: FMAND
            (UPPER_NOP_E, LOWER_NOP),         // 6: E
            (UPPER_NOP, LOWER_NOP),           // 7: delay slot
        ];
        write_vu_liws(&mut code, &prog_b);
        let cfg_b = cfg::build_vu_cfg(VuUnit::Vu1, &code, 0);
        let live_b = analyze_vu_liveness(&cfg_b, false);
        assert!(
            !live_b.plans[0].compute_mac,
            "ADD 5 cycles before FMAND must be elided"
        );
        assert!(
            live_b.plans[1].compute_mac,
            "SUB 4 cycles before FMAND must stay live"
        );
        assert!(live_b.plans[2].shift_mac_queue);
        assert!(live_b.plans[3].shift_mac_queue);
        assert!(live_b.plans[4].shift_mac_queue);

        // Program C: `ADD; SUB; NOP; NOP; NOP; NOP; FSAND; E` -> sticky `Status[9:6]` means ADD
        // can NEVER be killed by SUB because FSAND reads sticky bits!
        let prog_c = [
            (u_add(0xF, 1, 2, 3), LOWER_NOP), // 0: ADD (sticky live!)
            (u_sub(0xF, 5, 2, 3), LOWER_NOP), // 1: SUB
            (UPPER_NOP, LOWER_NOP),           // 2
            (UPPER_NOP, LOWER_NOP),           // 3
            (UPPER_NOP, LOWER_NOP),           // 4
            (UPPER_NOP, LOWER_NOP),           // 5
            (UPPER_NOP, l_fsand(1, 0x0FFF)),  // 6: FSAND reads sticky bits!
            (UPPER_NOP_E, LOWER_NOP),         // 7
            (UPPER_NOP, LOWER_NOP),           // 8
        ];
        write_vu_liws(&mut code, &prog_c);
        let cfg_c = cfg::build_vu_cfg(VuUnit::Vu1, &code, 0);
        let live_c = analyze_vu_liveness(&cfg_c, false);
        assert!(
            live_c.plans[0].compute_mac,
            "sticky FSAND must keep earlier ADD live"
        );

        // Program D (`OSDSYS`-style): dead FMAC -> live SUB -> 3 non-FMAC cycles -> FMAND -> IBNE -> E.
        let prog_d = [
            (u_add(0xF, 4, 2, 3), l_iaddiu(1, 0, 0x00F0)), // 0: dead ADD + vi1 = 0x00F0 (S mask)
            (u_sub(0xF, 5, 2, 3), LOWER_NOP), // 1: live SUB (vf2 - vf3 < 0 -> S bits set!)
            (UPPER_NOP, LOWER_NOP),           // 2: shift cycle 1
            (UPPER_NOP, LOWER_NOP),           // 3: shift cycle 2
            (UPPER_NOP, LOWER_NOP),           // 4: shift cycle 3
            (UPPER_NOP, l_fmand(2, 1)),       // 5: vi2 = mac_flag & 0x00F0 (non-zero!)
            (UPPER_NOP, l_ibne(2, 0, 2)),     // 6: ibne vi2, vi0, +2 -> pc 9
            (UPPER_NOP, LOWER_NOP),           // 7: delay slot
            (UPPER_NOP, l_iaddiu(3, 0, 0xBAD)), // 8: skipped when FMAND sees S bits!
            (UPPER_NOP_E, l_iaddiu(3, 0, 0x777)), // 9: vi3 = 0x777 + E
            (UPPER_NOP, LOWER_NOP),           // 10: E delay slot
        ];
        write_vu_liws(&mut code, &prog_d);
        let mut vu_i = VuState::new();
        let mut vu_j = VuState::new();
        for vu in [&mut vu_i, &mut vu_j] {
            vu.vf[2] = vf_splat(1.0);
            vu.vf[3] = vf_splat(5.0);
            vu.running = true;
        }
        let mut data_i = vec![0u8; 16 * 1024];
        let mut data_j = vec![0u8; 16 * 1024];
        let mut interp = VuInterpreterRunner;
        let mut jit = VuJit::new(VuJitConfig::default());
        let io_vu1 = VuMicroIo {
            is_vu1: true,
            ..VuMicroIo::default()
        };
        let (ci, oi) =
            interp.run_vu_cycles(VuUnit::Vu1, &mut vu_i, &code, &mut data_i, 1, io_vu1, 64);
        let (cj, oj) = jit.run_vu_cycles(VuUnit::Vu1, &mut vu_j, &code, &mut data_j, 1, io_vu1, 64);
        assert_eq!(ci, cj);
        assert_eq!(oi, oj);
        assert_vu_state_parity(&vu_i, &vu_j, &data_i, &data_j, false, "osdsys_fmand");
        assert_eq!(vu_j.vi[3], 0x777);
        if jit.is_native_active() {
            assert!(jit.stats().vu1_flags_elided >= 1);
            assert!(jit.stats().vu1_flags_kept >= 1);
        }

        // Program E (Decision #2): VU1 program with zero flag readers elides 100% of FMAC flags
        // when `exact_vu1_exit_flags == false`, and keeps them when `exact_vu1_exit_flags == true`.
        let prog_e = [
            (u_add(0xF, 1, 2, 3), LOWER_NOP),
            (u_mul(0xF, 4, 2, 3), LOWER_NOP),
            (UPPER_NOP_E, LOWER_NOP),
            (UPPER_NOP, LOWER_NOP),
        ];
        write_vu_liws(&mut code, &prog_e);
        let cfg_e = cfg::build_vu_cfg(VuUnit::Vu1, &code, 0);
        let live_default = analyze_vu_liveness(&cfg_e, false);
        let live_exact = analyze_vu_liveness(&cfg_e, true);
        assert_eq!(live_default.fmac_flags_kept, 0);
        assert_eq!(live_default.fmac_flags_elided, 2);
        assert!(live_exact.fmac_flags_kept > 0);
    }

    #[test]
    fn vu_jit_vliw_conflict_loi_ebit_mbit_differential() {
        let mut code = vec![0u8; 4096];
        // 0: Upper ADD vf01, vf01, vf02 + Lower LQ vf01, 0(vi00) -> Upper wins vf01 & reads OLD vf01!
        // 1: Upper ADD vf03, vf04, vf02 + Lower LQ vf04, 1(vi00) -> Upper reads OLD vf04, Lower writes NEW vf04!
        // 2: I-bit ADDi vf05, vf02 (reads OLD vu.i = 10.0) + LOI 20.0!
        // 3: ADDi vf06, vf02 (reads NEW vu.i = 20.0!)
        // 4: M-bit NOP (VU0 interlock yield!)
        // 5: E-bit + delay slot SQ vf01, 2(vi00)
        let liws = [
            (u_add(0xF, 1, 1, 2), l_lq(0xF, 1, 0, 0)),
            (u_add(0xF, 3, 4, 2), l_lq(0xF, 4, 0, 1)),
            (u_addi(0xF, 5, 2) | 0x8000_0000, 20.0f32.to_bits()),
            (u_addi(0xF, 6, 2), LOWER_NOP),
            (UPPER_NOP_M, LOWER_NOP),
            (UPPER_NOP_E, LOWER_NOP),
            (UPPER_NOP, l_sq(0xF, 1, 0, 2)),
        ];
        write_vu_liws(&mut code, &liws);

        for slice_cap in [64u32, 1u32] {
            let mut vu_i = VuState::new();
            let mut vu_j = VuState::new();
            let mut data_i = vec![0u8; 4096];
            let mut data_j = vec![0u8; 4096];
            for (vu, data) in [(&mut vu_i, &mut data_i), (&mut vu_j, &mut data_j)] {
                vu.vf[1] = vf_splat(1.0);
                vu.vf[2] = vf_splat(2.0);
                vu.vf[4] = vf_splat(3.0);
                vu.i = 10.0f32.to_bits();
                vu.running = true;
                for lane in 0..4 {
                    data[lane * 4..lane * 4 + 4].copy_from_slice(&99.0f32.to_bits().to_le_bytes());
                    data[16 + lane * 4..16 + lane * 4 + 4]
                        .copy_from_slice(&42.0f32.to_bits().to_le_bytes());
                }
            }

            let mut interp = VuInterpreterRunner;
            let mut jit = VuJit::new(VuJitConfig::default());
            let mut saw_m_bit = false;
            for _ in 0..32 {
                if !vu_i.running && !vu_j.running {
                    break;
                }
                let (ci, oi) = interp.run_vu_cycles(
                    VuUnit::Vu0,
                    &mut vu_i,
                    &code,
                    &mut data_i,
                    1,
                    VuMicroIo::default(),
                    slice_cap,
                );
                let (cj, oj) = jit.run_vu_cycles(
                    VuUnit::Vu0,
                    &mut vu_j,
                    &code,
                    &mut data_j,
                    1,
                    VuMicroIo::default(),
                    slice_cap,
                );
                assert_eq!(ci, cj, "slice_cap={slice_cap} cycle mismatch");
                assert_eq!(oi, oj, "slice_cap={slice_cap} outcome mismatch");
                if oj.m_bit_hit {
                    saw_m_bit = true;
                }
            }
            assert!(saw_m_bit);
            assert!(!vu_j.running);
            assert_vu_state_parity(&vu_i, &vu_j, &data_i, &data_j, true, "vliw_loi_ebit_mbit");
            assert_eq!(vu_j.vf[1], vf_splat(3.0)); // Upper won (1+2=3, NOT 99)
            assert_eq!(vu_j.vf[3], vf_splat(5.0)); // Upper read OLD vf04 (3+2=5)
            assert_eq!(vu_j.vf[4], vf_splat(42.0)); // Lower updated vf04
            assert_eq!(vu_j.vf[5], vf_splat(12.0)); // Read OLD I=10
            assert_eq!(vu_j.vf[6], vf_splat(22.0)); // Read NEW I=20
        }
    }

    #[test]
    fn vu_jit_fmac_raw_stalls_fdiv_efu_and_xgkick() {
        let mut code = vec![0u8; 16 * 1024];
        let liws = [
            // FMAC RAW stall (vf01 written at pc 0, read immediately at pc 1 -> 3-cycle stall!)
            (u_add(0xF, 1, 2, 3), l_xtop(1)), // 0: vf1 = vf2 + vf3, vi1 = vif_top
            (u_mul(0xF, 4, 1, 2), l_xitop(2)), // 1: RAW stall on vf1 + vi2 = vif_itop
            (UPPER_NOP, l_div(2, 0, 3, 0)),   // 2: Q = vf2.x / vf3.x (7 cycles)
            (UPPER_NOP, l_waitq()),           // 3: stall until Q ready
            (UPPER_NOP, l_esqrt(3, 0)),       // 4: P = sqrt(vf3.x) (VU1 EFU)
            (UPPER_NOP, l_waitp()),           // 5: stall until P ready
            (UPPER_NOP, l_xgkick(1)),         // 6: XGKICK vi1 (returns xgkick_addr!)
            (UPPER_NOP, l_xgkick(2)),         // 7: 2nd XGKICK after stall released
            (UPPER_NOP_E, LOWER_NOP),         // 8: E
            (UPPER_NOP, LOWER_NOP),           // 9: delay slot
        ];
        write_vu_liws(&mut code, &liws);

        for slice_cap in [64u32, 2u32] {
            let mut vu_i = VuState::new();
            let mut vu_j = VuState::new();
            for vu in [&mut vu_i, &mut vu_j] {
                vu.vf[2] = vf_splat(8.0);
                vu.vf[3] = vf_splat(4.0);
                vu.running = true;
            }
            let mut data_i = vec![0u8; 16 * 1024];
            let mut data_j = vec![0u8; 16 * 1024];
            let mut interp = VuInterpreterRunner;
            let mut jit = VuJit::new(VuJitConfig {
                exact_vu1_exit_flags: true,
                ..VuJitConfig::default()
            });
            let mut kicks_i = Vec::new();
            let mut kicks_j = Vec::new();
            let io = VuMicroIo {
                vif_top: 0x0123,
                vif_itop: 0x0045,
                is_vu1: true,
            };
            let mut tested_stall_gate = false;
            for _ in 0..64 {
                if !vu_i.running && !vu_j.running {
                    break;
                }
                let (ci, oi) = interp.run_vu_cycles(
                    VuUnit::Vu1,
                    &mut vu_i,
                    &code,
                    &mut data_i,
                    1,
                    io,
                    slice_cap,
                );
                let (cj, oj) =
                    jit.run_vu_cycles(VuUnit::Vu1, &mut vu_j, &code, &mut data_j, 1, io, slice_cap);
                assert_eq!(ci, cj, "slice_cap={slice_cap}: cycle mismatch");
                assert_eq!(oi, oj, "slice_cap={slice_cap}: outcome mismatch");
                if let Some(addr) = oi.xgkick_addr {
                    kicks_i.push(addr);
                }
                if let Some(addr) = oj.xgkick_addr {
                    kicks_j.push(addr);
                    if !tested_stall_gate {
                        // Simulate active GIF transfer stalling VU1: both runners must consume 0 cycles.
                        vu_i.xgkick_stall = true;
                        vu_j.xgkick_stall = true;
                        let (si, soi) = interp.run_vu_cycles(
                            VuUnit::Vu1,
                            &mut vu_i,
                            &code,
                            &mut data_i,
                            1,
                            io,
                            slice_cap,
                        );
                        let (sj, soj) = jit.run_vu_cycles(
                            VuUnit::Vu1,
                            &mut vu_j,
                            &code,
                            &mut data_j,
                            1,
                            io,
                            slice_cap,
                        );
                        assert_eq!((si, soi), (0, VuMicroStepOutcome::NONE));
                        assert_eq!((sj, soj), (0, VuMicroStepOutcome::NONE));
                        vu_i.xgkick_stall = false;
                        vu_j.xgkick_stall = false;
                        tested_stall_gate = true;
                    }
                }
            }
            assert!(tested_stall_gate);
            assert_eq!(kicks_i, vec![0x0123, 0x0045]);
            assert_eq!(kicks_j, vec![0x0123, 0x0045]);
            assert!(!vu_j.running);
            assert_vu_state_parity(
                &vu_i,
                &vu_j,
                &data_i,
                &data_j,
                true,
                "stalls_fdiv_efu_xgkick",
            );
            assert_eq!(vu_j.vi[1], 0x0123);
            assert_eq!(vu_j.vi[2], 0x0045);
            assert_eq!(f32::from_bits(vu_j.q), 2.0);
        }
    }

    #[test]
    fn vu_jit_epoch_content_hash_hit_and_recompilation() {
        let mut code = vec![0u8; 16 * 1024];
        let liws_v1 = [
            (u_add(0xF, 1, 2, 3), LOWER_NOP),
            (UPPER_NOP_E, LOWER_NOP),
            (UPPER_NOP, LOWER_NOP),
        ];
        write_vu_liws(&mut code, &liws_v1);

        let mut jit = VuJit::new(VuJitConfig::default());
        let mut data = vec![0u8; 16 * 1024];
        let mut vu = VuState::new();
        vu.vf[2] = vf_splat(3.0);
        vu.vf[3] = vf_splat(4.0);
        vu.running = true;
        let io_vu1 = VuMicroIo {
            is_vu1: true,
            ..VuMicroIo::default()
        };

        let _ = jit.run_vu_cycles(VuUnit::Vu1, &mut vu, &code, &mut data, 1, io_vu1, 16);
        assert_eq!(vu.vf[1], vf_splat(7.0));

        // Bump `code_epoch` to 2 WITHOUT mutating reachable code -> must hit content-hash fast path!
        vu.tpc = 0;
        vu.running = true;
        let _ = jit.run_vu_cycles(VuUnit::Vu1, &mut vu, &code, &mut data, 2, io_vu1, 16);
        if jit.is_native_active() {
            assert_eq!(jit.stats().epoch_hash_hits, 1);
            assert_eq!(jit.stats().epoch_recompiles, 0);
        }

        // Now mutate PC 0 (`ADD` -> `MUL`) and bump `code_epoch` to 3 -> must recompile!
        let liws_v2 = [
            (u_mul(0xF, 1, 2, 3), LOWER_NOP),
            (UPPER_NOP_E, LOWER_NOP),
            (UPPER_NOP, LOWER_NOP),
        ];
        write_vu_liws(&mut code, &liws_v2);
        vu.tpc = 0;
        vu.running = true;
        let _ = jit.run_vu_cycles(VuUnit::Vu1, &mut vu, &code, &mut data, 3, io_vu1, 16);
        assert_eq!(vu.vf[1], vf_splat(12.0));
        if jit.is_native_active() {
            assert_eq!(jit.stats().epoch_recompiles, 1);
        }
    }

    #[test]
    fn vu_jit_simd_tier_parity_sse2_sse41_avx2_and_fast_host_clamp() {
        let mut code = vec![0u8; 4096];
        let liws = [
            (u_adda(0xF, 1, 2), l_move(0xF, 10, 1)),
            (u_madd(0xD, 3, 1, 2), l_mr32(0xF, 11, 2)),
            (u_msub(0x7, 4, 2, 1), LOWER_NOP),
            (u_abs(0xF, 5, 6), LOWER_NOP),
            (u_max(0xF, 7, 1, 6), LOWER_NOP),
            (u_mini(0xF, 8, 1, 6), LOWER_NOP),
            (u_clip(1, 2), LOWER_NOP),
            (u_itof0(0xF, 12, 13), LOWER_NOP),
            (u_ftoi0(0xF, 14, 1), LOWER_NOP),
            (UPPER_NOP_E, l_sq(0xB, 3, 0, 0)),
            (UPPER_NOP, LOWER_NOP),
        ];
        write_vu_liws(&mut code, &liws);

        let init_state = || {
            let mut vu = VuState::new();
            vu.vf[1] = vf_lanes([
                1.5f32.to_bits(),
                (-2.25f32).to_bits(),
                0.0f32.to_bits(),
                (-0.0f32).to_bits(),
            ]);
            vu.vf[2] = vf_lanes([
                3.0f32.to_bits(),
                4.0f32.to_bits(),
                (-0.0f32).to_bits(),
                2.0f32.to_bits(),
            ]);
            vu.vf[6] = vf_lanes([
                (-10.0f32).to_bits(),
                0xFF7F_FFFF,
                (-0.0f32).to_bits(),
                0.0f32.to_bits(),
            ]);
            vu.vf[13] = vf_lanes([12, (-7i32) as u32, 0, 1024]);
            vu.running = true;
            vu
        };

        let mut vu_ref = init_state();
        let mut data_ref = vec![0u8; 4096];
        let mut interp = VuInterpreterRunner;
        let _ = interp.run_vu_cycles(
            VuUnit::Vu0,
            &mut vu_ref,
            &code,
            &mut data_ref,
            1,
            VuMicroIo::default(),
            64,
        );

        let tiers = [
            HostCpuFeatures::SSE2_ONLY,
            HostCpuFeatures {
                sse2: true,
                ssse3: true,
                sse4_1: true,
                avx2: false,
                fma: false,
            },
            HostCpuFeatures {
                sse2: true,
                ssse3: true,
                sse4_1: true,
                avx2: true,
                fma: true,
            },
        ];
        for tier in tiers {
            let mut vu_j = init_state();
            let mut data_j = vec![0u8; 4096];
            let mut jit = VuJit::new(VuJitConfig {
                fpu_mode: JitFpuMode::Exact,
                feature_clamp: Some(tier),
                exact_vu1_exit_flags: true,
            });
            let _ = jit.run_vu_cycles(
                VuUnit::Vu0,
                &mut vu_j,
                &code,
                &mut data_j,
                1,
                VuMicroIo::default(),
                64,
            );
            assert_vu_state_parity(&vu_ref, &vu_j, &data_ref, &data_j, true, tier.tier_label());
        }

        // Also sanity-check opt-in `JitFpuMode::FastHostClamp`: finite vector math matches &
        // overflow clamps to `±0x7F7F_FFFF` cleanly without corrupting host MXCSR!
        let mut vu_fast = init_state();
        let mut data_fast = vec![0u8; 4096];
        let mut jit_fast = VuJit::new(VuJitConfig {
            fpu_mode: JitFpuMode::FastHostClamp,
            feature_clamp: None,
            exact_vu1_exit_flags: false,
        });
        let _ = jit_fast.run_vu_cycles(
            VuUnit::Vu0,
            &mut vu_fast,
            &code,
            &mut data_fast,
            1,
            VuMicroIo::default(),
            64,
        );
        assert_eq!(vu_fast.vf[5], vu_ref.vf[5]); // ABS exact
        assert_eq!(vu_fast.vf[7], vu_ref.vf[7]); // MAX exact (+0.0 > -0.0)
        assert_eq!(vu_fast.vf[8], vu_ref.vf[8]); // MINI exact
        assert_eq!(vu_fast.clip_flag, vu_ref.clip_flag);
    }
}

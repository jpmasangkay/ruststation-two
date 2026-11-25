//! Vector Units (`VU0` and `VU1`) state and micro/macro execution support.

pub mod efu;
pub mod micro;
pub mod pipeline;
pub mod state;

pub use micro::{VuMicroIo, VuMicroStepOutcome};
pub use state::{VuState, DEST_W, DEST_X, DEST_Y, DEST_Z, VF00_VALUE, VU_REVISION_ID};

/// `VU0` microprogram counter mask in 8-byte LIW units (`4 KB / 8 = 512` instructions, `0x01FF`).
pub const VU0_TPC_MASK: u16 = 0x01FF;
/// `VU1` microprogram counter mask in 8-byte LIW units (`16 KB / 8 = 2048` instructions, `0x07FF`).
pub const VU1_TPC_MASK: u16 = 0x07FF;

/// Identifies which Vector Unit is executing a microprogram.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum VuUnit {
    Vu0 = 0,
    Vu1 = 1,
}

impl VuUnit {
    /// Return the 8-byte LIW instruction counter mask (`0x01FF` for `VU0`, `0x07FF` for `VU1`).
    #[inline(always)]
    pub const fn tpc_mask(self) -> u16 {
        match self {
            Self::Vu0 => VU0_TPC_MASK,
            Self::Vu1 => VU1_TPC_MASK,
        }
    }

    /// Return the total number of 64-bit LIW slots in micro memory (`512` for `VU0`, `2048` for `VU1`).
    #[inline(always)]
    pub const fn max_liws(self) -> usize {
        match self {
            Self::Vu0 => 512,
            Self::Vu1 => 2048,
        }
    }
}

/// Lightweight telemetry snapshot exported by a [`VuMicroRunner`] implementation (e.g. `VuJit`
/// running on Thread 2 inside `MTVU`).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct VuRunnerTelemetry {
    pub vu1_programs_compiled: u64,
    pub vu1_jit_cycles: u64,
    pub vu1_interp_cycles: u64,
    pub vu1_flags_elided: u64,
    pub vu1_flags_kept: u64,
    pub epoch_hash_hits: u64,
    pub epoch_recompiles: u64,
}

/// Static-dispatch (monomorphized) runner seam for `VU0`/`VU1` microprogram execution.
///
/// Implemented by [`VuInterpreterRunner`] (zero-sized default inside `ps2-core`) and by
/// `ps2_jit::VuJit` without introducing `dyn Trait`, `unsafe` in `ps2-core`, or cyclic crate edges.
pub trait VuMicroRunner {
    /// Execute up to `max_cycles` VU cycles on `vu`, stopping early when `vu` halts
    /// (`!vu.running`), hits `xgkick_stall`, emits `XGKICK`, or hits `VU0`'s `M`-bit.
    ///
    /// Returns `(cycles_consumed, outcome)`.
    #[allow(clippy::too_many_arguments)]
    fn run_vu_cycles(
        &mut self,
        unit: VuUnit,
        vu: &mut VuState,
        code_mem: &[u8],
        data_mem: &mut [u8],
        code_epoch: u64,
        io: VuMicroIo,
        max_cycles: u32,
    ) -> (u32, VuMicroStepOutcome);

    /// Optional `VU1` JIT/interpreter telemetry snapshot (default zero for interpreter).
    #[inline]
    fn vu1_telemetry(&self) -> VuRunnerTelemetry {
        VuRunnerTelemetry::default()
    }
}

/// Zero-sized reference interpreter implementation of [`VuMicroRunner`].
#[derive(Copy, Clone, Debug, Default)]
pub struct VuInterpreterRunner;

impl VuMicroRunner for VuInterpreterRunner {
    #[inline]
    fn run_vu_cycles(
        &mut self,
        unit: VuUnit,
        vu: &mut VuState,
        code_mem: &[u8],
        data_mem: &mut [u8],
        _code_epoch: u64,
        io: VuMicroIo,
        max_cycles: u32,
    ) -> (u32, VuMicroStepOutcome) {
        let tpc_mask = unit.tpc_mask();
        let mut consumed = 0u32;
        while consumed < max_cycles && vu.running && !vu.xgkick_stall {
            let out = micro::step_micro_liw_with_io(vu, code_mem, data_mem, tpc_mask, io);
            consumed += 1;
            if out.xgkick_addr.is_some() || out.m_bit_hit || !vu.running {
                return (consumed, out);
            }
        }
        (consumed, VuMicroStepOutcome::NONE)
    }
}

#[cfg(test)]
mod tests {
    use super::micro::*;
    use super::*;
    use ps2_common::Reg128;

    #[test]
    fn vu_state_vf00_and_vi00_hardwired() {
        let mut vu = VuState::new();
        assert_eq!(vu.read_vf(0), VF00_VALUE);
        assert_eq!(vu.read_vf_lane(0, 3), 0x3F80_0000);
        vu.write_vf(0, Reg128::from_u128(0xDEAD_BEEF));
        vu.write_vf_lane(0, 0, 0x1234_5678);
        assert_eq!(vu.read_vf(0), VF00_VALUE);

        assert_eq!(vu.read_vi(0), 0);
        vu.write_vi(0, 0xFFFF);
        assert_eq!(vu.read_vi(0), 0);
    }

    #[test]
    fn vu_integer_ops_and_ilwr_iswr() {
        let mut vu = VuState::new();
        let mut data_mem = vec![0u8; 0x1000];
        vu.write_vi(2, 0xDEAD);
        vu.write_vi(3, 0xFFFF);
        exec_viadd(&mut vu, 1, 2, 3);
        assert_eq!(vu.read_vi(1), 0xDEAC);

        exec_visub(&mut vu, 1, 2, 3);
        assert_eq!(vu.read_vi(1), 0xDEAE);

        exec_viaddi(&mut vu, 1, 0, 0x10); // -16 in 5-bit signed
        assert_eq!(vu.read_vi(1), 0xFFF0);

        vu.write_vi(4, 2); // qword address 2 -> byte 32
        vu.write_vi(5, 0x1338);
        exec_iswr(&vu, &mut data_mem, DEST_Y, 5, 4);
        exec_ilwr(&mut vu, &data_mem, DEST_Y, 6, 4);
        assert_eq!(vu.read_vi(6), 0x1338);
    }

    #[test]
    fn vu_micro_e_bit_delay_slot_sets_tpc() {
        let mut vu = VuState::new();
        let mut code_mem = vec![0u8; 0x1000];
        let mut data_mem = vec![0u8; 0x1000];
        // Place E-bit at instruction index 0x1D (byte offset 0xE8, upper word at 0xEC)
        code_mem[0xEC..0xF0].copy_from_slice(&UPPER_BIT_E.to_le_bytes());

        vu.start_micro(0, VU0_TPC_MASK);
        while vu.running {
            step_micro_liw(&mut vu, &code_mem, &mut data_mem, VU0_TPC_MASK);
        }
        assert_eq!(vu.tpc, 0x001F);
    }

    #[test]
    fn vu_loi_reads_previous_i_and_upper_wins_same_cycle_vf_conflict() {
        let mut vu = VuState::new();
        let mut code_mem = vec![0u8; 0x1000];
        let mut data_mem = vec![0u8; 0x1000];

        // Preload I = 2.0f (0x4000_0000), VF01.x = 3.0f (0x4040_0000).
        vu.i = 0x4000_0000;
        vu.write_vf_lane(1, 0, 0x4040_0000);

        // LIW 0: Upper = ADDi.x vf02, vf01, I (dest=X=0b1000, fs=1, fd=2, funct=0x22) | UPPER_BIT_I;
        //        Lower = 5.0f (0x40A0_0000).
        // Upper must read previous I (2.0f -> 3.0 + 2.0 = 5.0f = 0x40A0_0000), then I becomes 5.0f.
        let upper0 = UPPER_BIT_I | (0b1000 << 21) | (1 << 11) | (2 << 6) | 0x22;
        let lower0 = 0x40A0_0000u32;
        code_mem[0..4].copy_from_slice(&lower0.to_le_bytes());
        code_mem[4..8].copy_from_slice(&upper0.to_le_bytes());

        // LIW 1: Upper = ADDi.x vf03, vf02, I (5.0 + 5.0 = 10.0f = 0x4120_0000);
        //        Lower = MOVE.xy vf03, vf01 (bit 31=1, dest=XY=0b1100, ft=3, fs=1, op11=0x33C).
        // On lane X both write vf03.x -> Upper wins (10.0f); on lane Y only Lower writes vf03.y (0.0f).
        vu.write_vf_lane(1, 1, 0x3F80_0000); // VF01.y = 1.0f
        let upper1 = UPPER_BIT_E | (0b1000 << 21) | (2 << 11) | (3 << 6) | 0x22;
        let lower1: u32 = 0x8000_0000 | (0b1100 << 21) | (3 << 16) | (1 << 11) | 0x33C;
        code_mem[8..12].copy_from_slice(&lower1.to_le_bytes());
        code_mem[12..16].copy_from_slice(&upper1.to_le_bytes());

        vu.start_micro(0, VU0_TPC_MASK);
        while vu.running {
            step_micro_liw(&mut vu, &code_mem, &mut data_mem, VU0_TPC_MASK);
        }
        assert_eq!(vu.i, 0x40A0_0000);
        assert_eq!(vu.read_vf_lane(2, 0), 0x40A0_0000);
        assert_eq!(vu.read_vf_lane(3, 0), 0x4120_0000); // Upper won on X
        assert_eq!(vu.read_vf_lane(3, 1), 0x3F80_0000); // Lower wrote Y
    }

    #[test]
    fn vu_jalr_same_reg_and_r_lfsr_operations() {
        let mut vu = VuState::new();
        let mut data_mem = vec![0u8; 0x1000];

        // JALR vi01, vi01 at TPC=2 (delay_slot_tpc=3): target is old vi01 (6), vi01 becomes 4.
        vu.write_vi(1, 6);
        let jalr = (0x25 << 25) | (1 << 16) | (1 << 11);
        exec_micro_lower_type789(&mut vu, &mut data_mem, jalr, 3, VU0_TPC_MASK);
        assert!(vu.branch_delay_active);
        assert_eq!(vu.branch_delay_target, 6);
        assert_eq!(vu.read_vi(1), 4);

        // RINIT, RXOR, RGET, RNEXT via shared lower ops
        vu.write_vf_lane(1, 0, 0x3FA3_4567);
        let rinit = 0x8000_0000 | (1 << 11) | 0x43E; // RINIT R, vf01.x
        exec_shared_lower_op(&mut vu, &mut data_mem, rinit);
        assert_eq!(vu.r, 0x0023_4567);

        let rget = 0x8000_0000 | (0b1111 << 21) | (2 << 16) | 0x43D; // RGET.xyzw vf02
        exec_shared_lower_op(&mut vu, &mut data_mem, rget);
        assert_eq!(vu.read_vf_lane(2, 0), 0x3FA3_4567);

        let rnext = 0x8000_0000 | (0b1111 << 21) | (3 << 16) | 0x43C; // RNEXT.xyzw vf03
        exec_shared_lower_op(&mut vu, &mut data_mem, rnext);
        assert_eq!(vu.read_vf_lane(3, 0), 0x3FC6_8ACE);
    }

    #[test]
    fn vu_pipeline_clip_4_cycle_latency_and_fdiv_raw_stall() {
        let mut vu = VuState::new();
        let mut code_mem = vec![0u8; 0x1000];
        let mut data_mem = vec![0u8; 0x1000];

        // VF01 = (2.0, 2.0, 2.0, 2.0) -> CLIP(VF01, VF00) produces +x, +y, +z = 0x15.
        vu.write_vf(
            1,
            Reg128::from_u32x4(0x4000_0000, 0x4000_0000, 0x4000_0000, 0x4000_0000),
        );
        // VF16.w = 4.0 -> DIV(VF00.w, VF16.w) = 1.0 / 4.0 = 0.25 (0x3E80_0000), latency 7.
        vu.write_vf_lane(16, 3, 0x4080_0000);
        vu.q = 0x3F80_0000; // Initial Q = 1.0f

        let clip_vf01_vf00: u32 = (0b1110 << 21) | (1 << 11) | 0x1FF;
        let nop_upper: u32 = 0x0000_02FF;
        let fcget = |it: u32| -> u32 { (0x1C << 25) | (it << 16) };
        let nop_lower: u32 = 0x8000_033C; // MOVE with dest=0

        // LIW 0..4: CLIP at LIW 0 with FCGET(vi01..vi05) across LIW 0..4.
        // vi01..vi04 must read 0x0000; vi05 (4 cycles after LIW 0) must read 0x0015.
        let liws = [
            (clip_vf01_vf00, fcget(1)),
            (nop_upper, fcget(2)),
            (nop_upper, fcget(3)),
            (nop_upper, fcget(4)),
            (UPPER_BIT_E | nop_upper, fcget(5)),
            (nop_upper, nop_lower),
        ];
        for (i, &(u, l)) in liws.iter().enumerate() {
            code_mem[i * 8..i * 8 + 4].copy_from_slice(&l.to_le_bytes());
            code_mem[i * 8 + 4..i * 8 + 8].copy_from_slice(&u.to_le_bytes());
        }

        vu.start_micro(0, VU0_TPC_MASK);
        while vu.running {
            step_micro_liw(&mut vu, &code_mem, &mut data_mem, VU0_TPC_MASK);
        }
        assert_eq!(vu.read_vi(1), 0x0000);
        assert_eq!(vu.read_vi(2), 0x0000);
        assert_eq!(vu.read_vi(3), 0x0000);
        assert_eq!(vu.read_vi(4), 0x0000);
        assert_eq!(vu.read_vi(5), 0x0015);
    }

    #[test]
    fn vu1_xtop_xitop_xgkick_and_stall_pause_resume() {
        let mut vu = VuState::new();
        let mut code_mem = vec![0u8; 0x4000];
        let mut data_mem = vec![0u8; 0x4000];

        let nop_upper: u32 = 0x0000_02FF;
        let nop_lower: u32 = 0x8000_033C;
        let xtop = |it: u32| -> u32 { 0x8000_0000 | (it << 16) | 0x6BC };
        let xitop = |it: u32| -> u32 { 0x8000_0000 | (it << 16) | 0x6BD };
        let xgkick = |is: u32| -> u32 { 0x8000_0000 | (is << 11) | 0x6FC };
        let iaddiu = |it: u32, is: u32, imm15: u32| -> u32 {
            (0x08 << 25) | (((imm15 >> 11) & 0xF) << 21) | (it << 16) | (is << 11) | (imm15 & 0x7FF)
        };

        // Program:
        // 0: XTOP vi01          (loads VIF1.TOP & 0x3FF -> 0x155)
        // 1: XITOP vi02         (loads VIF1.ITOP & 0x3FF -> 0x2AA)
        // 2: XTOP vi00          (must leave vi00 == 0)
        // 3: XGKICK vi01        (kicks 0x155)
        // 4: IADDIU vi03, vi00, 0x0077 (stalls if xgkick_stall set after LIW 3)
        // 5: E-bit NOP / NOP
        let liws = [
            (nop_upper, xtop(1)),
            (nop_upper, xitop(2)),
            (nop_upper, xtop(0)),
            (nop_upper, xgkick(1)),
            (nop_upper, iaddiu(3, 0, 0x0077)),
            (UPPER_BIT_E | nop_upper, nop_lower),
            (nop_upper, nop_lower),
        ];
        for (i, &(u, l)) in liws.iter().enumerate() {
            code_mem[i * 8..i * 8 + 4].copy_from_slice(&l.to_le_bytes());
            code_mem[i * 8 + 4..i * 8 + 8].copy_from_slice(&u.to_le_bytes());
        }

        // First confirm VU0 (`is_vu1 = false`) ignores XTOP and XGKICK, while honoring XITOP.
        let io_vu0 = VuMicroIo {
            vif_top: 0x0D55,
            vif_itop: 0x0EAA,
            is_vu1: false,
        };
        vu.start_micro(0, VU0_TPC_MASK);
        for _ in 0..4 {
            let out =
                step_micro_liw_with_io(&mut vu, &code_mem, &mut data_mem, VU0_TPC_MASK, io_vu0);
            assert_eq!(out, VuMicroStepOutcome::NONE);
        }
        assert_eq!(vu.read_vi(1), 0); // XTOP ignored on VU0
        assert_eq!(vu.read_vi(2), 0x02AA); // XITOP honored & masked to 10 bits on VU0

        // Now run on VU1 (`is_vu1 = true`): verify XTOP, XITOP, XGKICK, and xgkick_stall.
        let io_vu1 = VuMicroIo {
            vif_top: 0x0D55,  // masks to 0x155
            vif_itop: 0x0EAA, // masks to 0x2AA
            is_vu1: true,
        };
        vu.reset_unit();
        vu.start_micro(0, VU1_TPC_MASK);
        assert_eq!(
            step_micro_liw_with_io(&mut vu, &code_mem, &mut data_mem, VU1_TPC_MASK, io_vu1),
            VuMicroStepOutcome::NONE
        );
        assert_eq!(vu.read_vi(1), 0x0155);
        assert_eq!(
            step_micro_liw_with_io(&mut vu, &code_mem, &mut data_mem, VU1_TPC_MASK, io_vu1),
            VuMicroStepOutcome::NONE
        );
        assert_eq!(vu.read_vi(2), 0x02AA);
        assert_eq!(
            step_micro_liw_with_io(&mut vu, &code_mem, &mut data_mem, VU1_TPC_MASK, io_vu1),
            VuMicroStepOutcome::NONE
        );
        assert_eq!(vu.read_vi(0), 0);

        let kick_out =
            step_micro_liw_with_io(&mut vu, &code_mem, &mut data_mem, VU1_TPC_MASK, io_vu1);
        assert_eq!(kick_out.xgkick_addr, Some(0x0155));
        assert_eq!(vu.tpc, 4);

        // Simulate second-XGKICK stall: LIW 4 must NOT execute while `xgkick_stall == true`.
        vu.xgkick_stall = true;
        assert_eq!(
            step_micro_liw_with_io(&mut vu, &code_mem, &mut data_mem, VU1_TPC_MASK, io_vu1),
            VuMicroStepOutcome::NONE
        );
        assert_eq!(vu.tpc, 4);
        assert_eq!(vu.read_vi(3), 0);

        // Clearing stall resumes LIW 4 and finishes via E-bit delay slot.
        vu.xgkick_stall = false;
        while vu.running {
            let _ = step_micro_liw_with_io(&mut vu, &code_mem, &mut data_mem, VU1_TPC_MASK, io_vu1);
        }
        assert_eq!(vu.read_vi(3), 0x0077);
        assert_eq!(vu.tpc, 7);
    }

    #[test]
    fn vu_pipeline_mac_and_status_4_cycle_delay_unmasked_clear_and_fsset() {
        let mut vu = VuState::new();
        let mut code_mem = vec![0u8; 0x1000];
        let mut data_mem = vec![0u8; 0x1000];

        // VF01 = (+0.0, -2.0, 1e-30, 1e35), VF02 = (+0.0, -1.0, 1e-30, 1e35)
        // MUL.xyzw VF00, VF01, VF02 (fd == 0 must STILL update MAC/Status!):
        //  X: +0.0 * +0.0 = +0.0 -> Zx (bit 3)
        //  Y: -2.0 * -1.0 = +2.0 -> no flags; let's use +2.0 * -1.0 = -2.0 -> Sy (bit 6)
        //  Z: 1e-30 * 1e-30 -> underflow +0.0 -> Uz (bit 9) | Zz (bit 1)
        //  W: 1e35 * 1e35 -> overflow +MAX -> Ow (bit 12)
        // Expected MAC = 0x124A (Ow=0x1000 | Uz=0x0200 | Sy=0x0040 | Zx=0x0008 | Zz=0x0002).
        // Expected Status = non-sticky (Z|S|U|O = 0x000F) | sticky (ZS|SS|US|OS = 0x03C0) = 0x03CF.
        vu.write_vf(
            1,
            Reg128::from_u32x4(
                0x0000_0000,
                2.0f32.to_bits(),
                1e-30f32.to_bits(),
                1e35f32.to_bits(),
            ),
        );
        vu.write_vf(
            2,
            Reg128::from_u32x4(
                0x0000_0000,
                (-1.0f32).to_bits(),
                1e-30f32.to_bits(),
                1e35f32.to_bits(),
            ),
        );

        let nop_upper: u32 = 0x0000_02FF;
        let nop_lower: u32 = 0x8000_033C;
        // MUL.xyzw vf00, vf01, vf02 (funct6 = 0x2A, dest = 0xF, fd = 0, fs = 1, ft = 2)
        let mul_vf00: u32 = (0b1111 << 21) | (2 << 16) | (1 << 11) | 0x2A;
        // ADD.x vf03, vf00, vf00 (dest = X only -> clears Y/Z/W MAC bits, sets Zx = 0x0008 only)
        let add_x_only: u32 = (0b1000 << 21) | (3 << 6) | 0x28;
        let fmor = |it: u32, is: u32| -> u32 { (0x1B << 25) | (it << 16) | (is << 11) };
        let fsor = |it: u32, imm12: u32| -> u32 {
            (0x17 << 25) | (((imm12 >> 11) & 1) << 21) | (it << 16) | (imm12 & 0x7FF)
        };
        let fsset =
            |imm12: u32| -> u32 { (0x15 << 25) | (((imm12 >> 11) & 1) << 21) | (imm12 & 0x7FF) };

        let liws = [
            (mul_vf00, fmor(1, 0)),                // LIW 0: MAC not visible yet (0)
            (nop_upper, fmor(2, 0)),               // LIW 1: delay 1 -> 0
            (nop_upper, fmor(3, 0)),               // LIW 2: delay 2 -> 0
            (nop_upper, fmor(4, 0)),               // LIW 3: delay 3 -> 0
            (add_x_only, fmor(5, 0)),              // LIW 4: delay 4 -> 0x124A!
            (nop_upper, fsor(6, 0)),               // LIW 5: Status = 0x03CF
            (nop_upper, fsset(0x0000)),            // LIW 6: clear sticky bits immediately
            (nop_upper, fsor(7, 0)), // LIW 7: non-sticky 0x000F preserved, sticky cleared!
            (nop_upper, fmor(8, 0)), // LIW 8: 4 cycles after add_x_only -> Zx only (0x0008)
            (UPPER_BIT_E | nop_upper, fsor(9, 0)), // LIW 9: Status = Z|ZS = 0x0041
            (nop_upper, nop_lower),
        ];
        for (i, &(u, l)) in liws.iter().enumerate() {
            code_mem[i * 8..i * 8 + 4].copy_from_slice(&l.to_le_bytes());
            code_mem[i * 8 + 4..i * 8 + 8].copy_from_slice(&u.to_le_bytes());
        }

        vu.start_micro(0, VU0_TPC_MASK);
        while vu.running {
            step_micro_liw(&mut vu, &code_mem, &mut data_mem, VU0_TPC_MASK);
        }
        assert_eq!(vu.read_vi(1), 0x0000);
        assert_eq!(vu.read_vi(2), 0x0000);
        assert_eq!(vu.read_vi(3), 0x0000);
        assert_eq!(vu.read_vi(4), 0x0000);
        assert_eq!(vu.read_vi(5), 0x124A);
        assert_eq!(vu.read_vi(6), 0x03CF);
        assert_eq!(vu.read_vi(7), 0x000F);
        assert_eq!(vu.read_vi(8), 0x0008);
        assert_eq!(vu.read_vi(9), 0x0041);
    }

    #[test]
    fn vu_fdiv_flags_and_per_cycle_stall_consumption() {
        let mut vu = VuState::new();
        let mut code_mem = vec![0u8; 0x1000];
        let mut data_mem = vec![0u8; 0x1000];

        // VF01 = (0.0, 1.0, -4.0, 0.0)
        vu.write_vf(
            1,
            Reg128::from_u32x4(0x0000_0000, 1.0f32.to_bits(), (-4.0f32).to_bits(), 0),
        );
        let nop_upper: u32 = 0x0000_02FF;
        let nop_lower: u32 = 0x8000_033C;
        // DIV Q, vf01.y, vf01.x (1.0 / 0.0 -> D=1, DS=1; ft_field=x=0, fs_field=y=1)
        let div_by_zero: u32 = 0x8000_0000 | (1 << 21) | (1 << 16) | (1 << 11) | 0x3BC;
        let waitq: u32 = 0x8000_03BF;
        // SQRT Q, vf01.z (sqrt(-4.0) -> I=1, IS=1, D=0, DS preserved=1)
        let sqrt_neg: u32 = 0x8000_0000 | (2 << 23) | (1 << 16) | 0x3BD;
        let fsor = |it: u32, imm12: u32| -> u32 {
            (0x17 << 25) | (((imm12 >> 11) & 1) << 21) | (it << 16) | (imm12 & 0x7FF)
        };

        let liws = [
            (nop_upper, div_by_zero), // 1 cycle (+ 6 WAITQ stall cycles next)
            (nop_upper, waitq),       // 6 stall cycles + 1 issue cycle
            (nop_upper, fsor(1, 0)),  // reads D|DS = 0x0820
            (nop_upper, sqrt_neg),    // 1 cycle (+ 6 WAITQ stall cycles next)
            (nop_upper, waitq),       // 6 stall cycles + 1 issue cycle
            (UPPER_BIT_E | nop_upper, fsor(2, 0)), // reads I|IS|DS = 0x0C10
            (nop_upper, nop_lower),
        ];
        for (i, &(u, l)) in liws.iter().enumerate() {
            code_mem[i * 8..i * 8 + 4].copy_from_slice(&l.to_le_bytes());
            code_mem[i * 8 + 4..i * 8 + 8].copy_from_slice(&u.to_le_bytes());
        }

        vu.start_micro(0, VU0_TPC_MASK);
        let mut cycles = 0u32;
        while vu.running {
            step_micro_liw(&mut vu, &code_mem, &mut data_mem, VU0_TPC_MASK);
            cycles += 1;
        }
        // 7 LIWs + 6 (first WAITQ) + 6 (second WAITQ) = 19 real VU cycles!
        assert_eq!(cycles, 19);
        assert_eq!(vu.read_vi(1), 0x0820);
        assert_eq!(vu.read_vi(2), 0x0C10);

        // Verify COP2 macro ops also update MAC/Status immediately.
        vu.reset_unit();
        vu.write_vf(1, Reg128::from_u32x4((-3.0f32).to_bits(), 0, 0, 0));
        // VADD.x vf02, vf01, vf00 -> -3.0 + 0.0 = -3.0 (Sx = 0x0080, Status = S|SS = 0x0082)
        let vadd_x = (0b1000 << 21) | (1 << 11) | (2 << 6) | 0x28;
        exec_macro_op(&mut vu, &mut data_mem, vadd_x);
        assert_eq!(vu.mac_flag, 0x0080);
        assert_eq!(vu.status_flag, 0x0082);
    }
}

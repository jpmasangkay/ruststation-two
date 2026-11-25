//! Emotion Engine (MIPS R5900) `COP2` (`VU0` Macro Mode & Control/Data Transfers).
//!
//! Primary source references:
//! - `ps2tek` (`https://psi-rockin.github.io/ps2tek/#eeinstructions` & `#vumacro`, `FETCHED`):
//!   * `LQC2` (`0x36`) and `SQC2` (`0x3E`) load/store 128-bit quadwords between EE virtual
//!     memory (with low 4 address bits masked to `0`) and `VU0` `vf00..vf31`.
//!   * `QMFC2` (`fmt = 0x01`), `CFC2` (`fmt = 0x02`), `QMTC2` (`fmt = 0x05`), `CTC2` (`fmt = 0x06`),
//!     `BC2F/T/FL/TL` (`fmt = 0x08`), and `COP2 Special1/Special2` (`bit 25 = 1`).
//!   * Bit 0 (`.I`) on `QMFC2`/`CFC2`/`QMTC2`/`CTC2` interlocks with `VU0`, waiting for any
//!     running `VU0` microprogram to finish before transferring.
//! - `ps2autotests` (`tests/cpu/vu0_macro/integer.cpp` & `transfer.cpp`, `FETCHED`):
//!   * Verifies `LQC2`/`SQC2` offset/alignment behavior, `VF00` hardwired constant, `CFC2`
//!     32-to-64-bit sign extension preserving upper 64 bits of `GPR[rt]`, `CTC2` register masks
//!     for `vi00..vi31`, `VCALLMS` + `CFC2.I` interlock + `TPC` (`vi26`), and macro integer ops.

use crate::bus::Bus;

use super::cop0::{cause_bits, cop0_reg, status_bits, Level1ExceptionCode};
use super::interpreter::{branch_target, StepOutcome};
use super::state::EeCpuState;

impl EeCpuState {
    /// Check whether `COP2` is usable (`COP0.Status.CU2` bit 30 set); if not, raise a
    /// Level 1 `CoprocessorUnusable` exception with `Cause.CE = 2`.
    #[inline(always)]
    fn check_cop2_usable(&mut self) -> bool {
        if (self.cop0_regs[cop0_reg::STATUS] & status_bits::CU2) == 0 {
            self.cop0_regs[cop0_reg::CAUSE] =
                (self.cop0_regs[cop0_reg::CAUSE] & !cause_bits::CE_MASK) | (2 << 28);
            self.raise_level1_exception(Level1ExceptionCode::CoprocessorUnusable, false);
            return false;
        }
        true
    }

    /// Proportional `COP2` interlock (`.I` bit 0 on `QMFC2`/`CFC2`/`QMTC2`/`CTC2`).
    ///
    /// Advances EE `COP0.Count`, EE timers, `Scheduler`, and `VU0`/`VU1` 1:1 until `VU0` halts
    /// (or hits `UPPER_BIT_M` on write interlocks `QMTC2.I`/`CTC2.I`, `ps2tek` L2840, `FETCHED`).
    fn wait_vu0_interlock_with_vu<R: crate::vu::VuMicroRunner>(
        &mut self,
        bus: &mut Bus,
        allow_m_bit: bool,
        vu_runner: &mut R,
    ) {
        const MAX_VU0_INTERLOCK_CYCLES: u32 = 65_536;
        if !bus.vu0.running {
            return;
        }
        self.flush_batch_before_io_with_vu(bus, vu_runner);
        let mut waited = 0u32;
        while bus.vu0.running && waited < MAX_VU0_INTERLOCK_CYCLES {
            if !bus.vu1.running && !bus.vu0.xgkick_stall {
                let rem_cap = MAX_VU0_INTERLOCK_CYCLES - waited;
                let sched_delta = bus
                    .scheduler
                    .next_event_cycle
                    .saturating_sub(bus.scheduler.current_ee_cycle);
                let mut chunk = if sched_delta == 0 {
                    1
                } else {
                    sched_delta.min(u64::from(rem_cap)) as u32
                };
                let status = self.cop0_regs[cop0_reg::STATUS];
                let timer_deliverable = (status
                    & (status_bits::IE | status_bits::EIE | status_bits::IM_TIMER))
                    == (status_bits::IE | status_bits::EIE | status_bits::IM_TIMER)
                    && (status & (status_bits::EXL | status_bits::ERL)) == 0;
                if timer_deliverable {
                    let diff = self.cop0_regs[cop0_reg::COMPARE]
                        .wrapping_sub(self.cop0_regs[cop0_reg::COUNT]);
                    if diff > 0 && diff < chunk {
                        chunk = diff;
                    }
                }
                let chunk = chunk.max(1);
                let (vu0_code, rest) = bus.vu_mem.split_at_mut(0x4000);
                let io0 = crate::vu::VuMicroIo {
                    vif_top: 0,
                    vif_itop: bus.vif0.itop,
                    is_vu1: false,
                };
                let (ran, out0) = vu_runner.run_vu_cycles(
                    crate::vu::VuUnit::Vu0,
                    &mut bus.vu0,
                    &vu0_code[..0x1000],
                    &mut rest[..0x1000],
                    bus.vu0_code_epoch,
                    io0,
                    chunk,
                );
                let ran = ran.max(1);
                bus.last_vu0_m_bit_hit = out0.m_bit_hit;
                if ran > 1 {
                    bus.advance_scheduler_only(ran - 1);
                }
                if !bus.vu0.running {
                    bus.step_vifs();
                    bus.schedule_dmac_tick_if_needed();
                }
                bus.advance_scheduler_only(1);
                self.advance_cop0_count(ran);
                waited += ran;
                if allow_m_bit && bus.last_vu0_m_bit_hit {
                    break;
                }
            } else {
                self.advance_cop0_count(1);
                bus.step_timers_with_vu(1, vu_runner);
                waited += 1;
                if allow_m_bit && bus.last_vu0_m_bit_hit {
                    break;
                }
            }
        }
        if self.batch_start_countdown > 0 {
            self.batch_extra_cycles = self.batch_extra_cycles.saturating_add(waited);
        } else {
            self.cycle_countdown = self.cycle_countdown.saturating_sub(waited as i32);
        }
    }

    /// Execute `LQC2 vt, offset(base)` (`opcode == 0x36`).
    pub(super) fn execute_lqc2_with_vu<R: crate::vu::VuMicroRunner>(
        &mut self,
        rs: usize,
        vt: usize,
        simm16: i32,
        bus: &mut Bus,
        vu_runner: &mut R,
    ) -> StepOutcome {
        if !self.check_cop2_usable() {
            return StepOutcome::ExceptionOrEret;
        }
        let vaddr = self.gpr_u32(rs).wrapping_add(simm16 as u32) & !0xF;
        self.flush_batch_if_io_with_vu(vaddr, bus, vu_runner);
        let val = bus.read128(vaddr);
        bus.vu0.write_vf(vt, val);
        StepOutcome::Normal
    }

    /// Execute `SQC2 vt, offset(base)` (`opcode == 0x3E`).
    pub(super) fn execute_sqc2_with_vu<R: crate::vu::VuMicroRunner>(
        &mut self,
        rs: usize,
        vt: usize,
        simm16: i32,
        bus: &mut Bus,
        vu_runner: &mut R,
    ) -> StepOutcome {
        if !self.check_cop2_usable() {
            return StepOutcome::ExceptionOrEret;
        }
        let vaddr = self.gpr_u32(rs).wrapping_add(simm16 as u32) & !0xF;
        self.flush_batch_if_io_with_vu(vaddr, bus, vu_runner);
        let val = bus.vu0.read_vf(vt);
        bus.write128(vaddr, val);
        StepOutcome::Normal
    }

    /// Execute `LQC2` with the reference VU interpreter (test helper).
    #[cfg(test)]
    pub(super) fn execute_lqc2(
        &mut self,
        rs: usize,
        vt: usize,
        simm16: i32,
        bus: &mut Bus,
    ) -> StepOutcome {
        let mut interp = crate::vu::VuInterpreterRunner;
        self.execute_lqc2_with_vu(rs, vt, simm16, bus, &mut interp)
    }

    /// Execute `SQC2` with the reference VU interpreter (test helper).
    #[cfg(test)]
    pub(super) fn execute_sqc2(
        &mut self,
        rs: usize,
        vt: usize,
        simm16: i32,
        bus: &mut Bus,
    ) -> StepOutcome {
        let mut interp = crate::vu::VuInterpreterRunner;
        self.execute_sqc2_with_vu(rs, vt, simm16, bus, &mut interp)
    }

    /// Execute a `COP2` (`opcode == 0x12`) instruction with the reference VU interpreter.
    #[cfg(test)]
    pub(super) fn execute_cop2(
        &mut self,
        instr: u32,
        instr_pc: u32,
        simm16: i32,
        bus: &mut Bus,
    ) -> StepOutcome {
        let mut interp = crate::vu::VuInterpreterRunner;
        self.execute_cop2_with_vu(instr, instr_pc, simm16, bus, &mut interp)
    }

    /// Execute a `COP2` (`opcode == 0x12`) instruction with a monomorphized [`crate::vu::VuMicroRunner`].
    pub(super) fn execute_cop2_with_vu<R: crate::vu::VuMicroRunner>(
        &mut self,
        instr: u32,
        instr_pc: u32,
        simm16: i32,
        bus: &mut Bus,
        vu_runner: &mut R,
    ) -> StepOutcome {
        self.flush_batch_before_io_with_vu(bus, vu_runner);
        if !self.check_cop2_usable() {
            return StepOutcome::ExceptionOrEret;
        }

        let fmt = (instr >> 21) & 0x1F;
        let rt = ((instr >> 16) & 0x1F) as usize;
        let fs = ((instr >> 11) & 0x1F) as usize;
        let interlock = (instr & 1) != 0;

        match fmt {
            // QMFC2[.I] rt, fs
            0x01 => {
                if interlock {
                    self.wait_vu0_interlock_with_vu(bus, false, vu_runner);
                }
                let val = bus.vu0.read_vf(fs);
                self.set_gpr_128(rt, val);
                StepOutcome::Normal
            }
            // CFC2[.I] rt, fs
            0x02 => {
                if interlock {
                    self.wait_vu0_interlock_with_vu(bus, false, vu_runner);
                }
                bus.sync_mtvu_for_cfc2(fs);
                let val = bus.read_cfc2(fs);
                self.set_gpr_sext32(rt, val as i32);
                StepOutcome::Normal
            }
            // QMTC2[.I] rt, fs
            0x05 => {
                if interlock {
                    self.wait_vu0_interlock_with_vu(bus, true, vu_runner);
                }
                let val = self.gpr_128(rt);
                bus.vu0.write_vf(fs, val);
                StepOutcome::Normal
            }
            // CTC2[.I] rt, fs
            0x06 => {
                if interlock {
                    self.wait_vu0_interlock_with_vu(bus, true, vu_runner);
                }
                let val = self.gpr_u32(rt);
                bus.write_ctc2(fs, val);
                StepOutcome::Normal
            }
            // BC2F / BC2T / BC2FL / BC2TL
            0x08 => {
                let cond = bus.vu0.running;
                let target = branch_target(instr_pc, simm16);
                match rt & 0x3 {
                    // BC2F
                    0 => {
                        if !cond {
                            StepOutcome::BranchTaken(target)
                        } else {
                            StepOutcome::BranchNotTaken
                        }
                    }
                    // BC2T
                    1 => {
                        if cond {
                            StepOutcome::BranchTaken(target)
                        } else {
                            StepOutcome::BranchNotTaken
                        }
                    }
                    // BC2FL
                    2 => {
                        if !cond {
                            StepOutcome::BranchTaken(target)
                        } else {
                            StepOutcome::BranchLikelyNullified
                        }
                    }
                    // BC2TL
                    3 => {
                        if cond {
                            StepOutcome::BranchTaken(target)
                        } else {
                            StepOutcome::BranchLikelyNullified
                        }
                    }
                    _ => unreachable!(),
                }
            }
            // COP2 Special1 / Special2 (bit 25 == 1)
            0x10..=0x1F => {
                let funct = instr & 0x3F;
                match funct {
                    // VCALLMS imm15
                    0x38 => {
                        let imm15 = ((instr >> 6) & 0x7FFF) as u16;
                        bus.start_vu0_micro(imm15);
                    }
                    // VCALLMSR
                    0x39 => {
                        let start = bus.vu0.cmsar0;
                        bus.start_vu0_micro(start);
                    }
                    _ => {
                        bus.exec_vu0_macro(instr);
                    }
                }
                StepOutcome::Normal
            }
            _ => {
                self.raise_level1_exception(Level1ExceptionCode::ReservedInstruction, false);
                StepOutcome::ExceptionOrEret
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vu::VF00_VALUE;
    use ps2_common::Reg128;

    #[test]
    fn cop2_cfc2_sign_extends_and_ctc2_masks_control_regs() {
        let mut cpu = EeCpuState::new();
        let mut bus = Bus::new();

        // Set GPR[1] = 0xFFFF_FFFF
        cpu.set_gpr_sext32(1, -1);
        // Set GPR[2] = 0x1234_5678 in all 4 lanes
        cpu.set_gpr_128(
            2,
            Reg128::from_u32x4(0x1234_5678, 0x1234_5678, 0x1234_5678, 0x1234_5678),
        );

        // CTC2 $1, vi21 (fmt = 0x06, rt = 1, fs = 21)
        let ctc2_vi21 = (0x12 << 26) | (0x06 << 21) | (1 << 16) | (21 << 11);
        cpu.execute_cop2(ctc2_vi21, 0x0010_0000, 0, &mut bus);
        assert_eq!(bus.read_cfc2(21), 0xFFFF_FFFF);

        // CFC2 $2, vi21 -> sign-extends low 32 bits into bits 32..63 and preserves bits 64..127
        let cfc2_vi21 = (0x12 << 26) | (0x02 << 21) | (2 << 16) | (21 << 11);
        cpu.execute_cop2(cfc2_vi21, 0x0010_0004, 0, &mut bus);
        assert_eq!(
            cpu.gpr_128(2),
            Reg128::from_u32x4(0xFFFF_FFFF, 0xFFFF_FFFF, 0x1234_5678, 0x1234_5678)
        );

        // Check CTC2 register masks
        let expected_masks = [
            (0usize, 0x0000_0000u32),
            (1, 0x0000_FFFF),
            (16, 0x0000_0FC0),
            (17, 0x0000_0000),
            (18, 0x00FF_FFFF),
            (19, 0x0000_2E30),
            (20, 0x007F_FFFF),
            (21, 0xFFFF_FFFF),
            (22, 0xFFFF_FFFF),
            (23, 0x0000_0000),
            (24, 0x0000_0C0C),
            (25, 0x0000_0000),
            (27, 0x0000_FFFF),
            (28, 0x0000_0000),
            (30, 0x0000_0000),
        ];
        for (reg, expected) in expected_masks {
            bus.write_ctc2(reg, 0xFFFF_FFFF);
            assert_eq!(bus.read_cfc2(reg), expected, "mismatch on vi{reg}");
        }
    }

    #[test]
    fn cop2_lqc2_sqc2_mask_low_4_address_bits_and_protect_vf00() {
        let mut cpu = EeCpuState::new();
        let mut bus = Bus::new();

        let pattern = Reg128::from_u32x4(0x2345_6789, 0xABCD_EF01, 0xBEEF_DEAD, 0xC0DE_C0DE);
        bus.write128(0x0010_0100, pattern);

        // Set base register $4 = 0x0010_0107 (unaligned low 4 bits)
        cpu.set_gpr_sext32(4, 0x0010_0107);
        cpu.execute_lqc2(4, 1, 0, &mut bus);
        assert_eq!(bus.vu0.read_vf(1), pattern);

        // LQC2 into $vf0 must leave $vf0 untouched
        cpu.execute_lqc2(4, 0, 0, &mut bus);
        assert_eq!(bus.vu0.read_vf(0), VF00_VALUE);

        // SQC2 from $vf1 to unaligned $4 + 0x10
        cpu.execute_sqc2(4, 1, 16, &mut bus);
        assert_eq!(bus.read128(0x0010_0110), pattern);
    }

    #[test]
    fn cop2_interlock_advances_ee_cycles_proportionally_and_releases_write_on_m_bit() {
        let mut cpu = EeCpuState::new();
        let mut bus = Bus::new();

        // Program 1 at VU0 TPC=0 (byte offset 0x00):
        // 4 NOP/NOP LIWs, LIW 2 has E-bit (`1 << 30`), LIW 3 is E-bit delay slot -> 4 cycles total.
        // Upper NOP = 0x0000_02FF, Lower NOP = 0x8000_033C.
        let vu0_prog1 = [
            (0x8000_033Cu32, 0x0000_02FFu32),
            (0x8000_033C, 0x0000_02FF),
            (0x8000_033C, 0x4000_02FF), // E-bit on LIW 2
            (0x8000_033C, 0x0000_02FF), // delay slot -> halts after cycle 4
        ];
        for (i, &(lo, hi)) in vu0_prog1.iter().enumerate() {
            let base = 0x1100_0000 + (i as u32) * 8;
            bus.write32(base, lo);
            bus.write32(base + 4, hi);
        }

        // EE code at 0x0010_0000:
        //   0x00: VCALLMS 0        (0x4A00_0038)
        //   0x04: CFC2.I $t0, vi26 (0x4848_D001: fmt=2, rt=8, fs=26, I=1)
        let vcallms0 = (0x12 << 26) | (0x10 << 21) | 0x38;
        let cfc2_i_tpc = (0x12 << 26) | (0x02 << 21) | (8 << 16) | (26 << 11) | 1;
        bus.write32(0x0010_0000, vcallms0);
        bus.write32(0x0010_0004, cfc2_i_tpc);
        cpu.pc = 0x0010_0000;
        cpu.next_pc = 0x0010_0004;

        let ran = cpu.run_batch(&mut bus, 2);
        // VCALLMS takes 1 cycle (VU0 executes LIW 0 during that cycle), then CFC2.I stalls for
        // the remaining 3 VU0 cycles (LIWs 1, 2, 3) plus 1 cycle for CFC2.I itself = 5 total.
        assert!(!bus.vu0.running);
        assert_eq!(ran, 5);
        assert_eq!(bus.scheduler.current_ee_cycle, 5);
        assert_eq!(cpu.cop0_regs[cop0_reg::COUNT], 5);
        assert_eq!(cpu.gpr_u32(8), 4); // TPC after 4 LIWs

        // Program 2 at VU0 TPC=8 (byte offset 0x40):
        // LIW 8: NOP, LIW 9: M-bit (`1 << 29`), LIW 10: E-bit, LIW 11: delay slot.
        // QMTC2.I must release on M-bit (LIW 9) while VU0 is STILL running!
        let vu0_prog2 = [
            (0x8000_033Cu32, 0x0000_02FFu32),
            (0x8000_033C, 0x2000_02FF), // M-bit on LIW 9
            (0x8000_033C, 0x4000_02FF), // E-bit on LIW 10
            (0x8000_033C, 0x0000_02FF), // delay slot
        ];
        for (i, &(lo, hi)) in vu0_prog2.iter().enumerate() {
            let base = 0x1100_0040 + (i as u32) * 8;
            bus.write32(base, lo);
            bus.write32(base + 4, hi);
        }

        let payload = Reg128::from_u32x4(0x1111_1111, 0x2222_2222, 0x3333_3333, 0x4444_4444);
        cpu.set_gpr_128(9, payload);
        bus.start_vu0_micro(8);
        let qmtc2_i_vf5 = (0x12 << 26) | (0x05 << 21) | (9 << 16) | (5 << 11) | 1;
        let cyc_before = bus.scheduler.current_ee_cycle;
        cpu.execute_cop2(qmtc2_i_vf5, 0x0010_0008, 0, &mut bus);
        // Released right after LIW 9 (2 VU cycles), while VU0 is still running LIW 10..11!
        assert_eq!(bus.scheduler.current_ee_cycle - cyc_before, 2);
        assert!(bus.vu0.running);
        assert_eq!(bus.vu0.read_vf(5), payload);
    }
}

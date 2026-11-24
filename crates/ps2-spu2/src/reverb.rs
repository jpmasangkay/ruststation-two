//! SPU2 24 kHz digital reverb processor (IIR + 4-tap Comb + 2-stage All-Pass delay lines).
//!
//! Primary clean-room sources (`FETCHED`):
//! - `ps2sdk` (`AFL-2.0`, `common/include/spu2_mmio_hwport.h`, `iop/sound/libsd/include/spu2regs.h`):
//!   22 halfword delay-offset registers (`0x2E4..=0x33B`), `ESA` (`0x2E0`), `EEA` (`0x33C`),
//!   and 10 signed 16-bit coefficient registers (`0x774..=0x787` Core 0 / `0x79C..=0x7AF` Core 1).
//! - `Play!` (`BSD-2-Clause`, `Source/iop/Iop_SpuBase.cpp::UpdateReverb`):
//!   24 kHz IIR input smoothing, 4-comb accumulation, dual all-pass feedback stages,
//!   and modular `[ESA..=EEA]` ring buffer addressing.

use crate::SPU2_RAM_HALFWORDS;

/// Indices into [`ReverbState::addrs`] matching the exact MMIO layout at `0x2E4..=0x33B` (`4` bytes each).
pub mod rev_addr {
    pub const FB_SRC_A: usize = 0; // 0x2E4 (APF1_SIZE)
    pub const FB_SRC_B: usize = 1; // 0x2E8 (APF2_SIZE)
    pub const IIR_DEST_A0: usize = 2; // 0x2EC (SAME_L_DST)
    pub const IIR_DEST_A1: usize = 3; // 0x2F0 (SAME_R_DST)
    pub const ACC_SRC_A0: usize = 4; // 0x2F4 (COMB1_L_SRC)
    pub const ACC_SRC_A1: usize = 5; // 0x2F8 (COMB1_R_SRC)
    pub const ACC_SRC_B0: usize = 6; // 0x2FC (COMB2_L_SRC)
    pub const ACC_SRC_B1: usize = 7; // 0x300 (COMB2_R_SRC)
    pub const IIR_SRC_A0: usize = 8; // 0x304 (SAME_L_SRC)
    pub const IIR_SRC_A1: usize = 9; // 0x308 (SAME_R_SRC)
    pub const IIR_DEST_B0: usize = 10; // 0x30C (DIFF_L_DST)
    pub const IIR_DEST_B1: usize = 11; // 0x310 (DIFF_R_DST)
    pub const ACC_SRC_C0: usize = 12; // 0x314 (COMB3_L_SRC)
    pub const ACC_SRC_C1: usize = 13; // 0x318 (COMB3_R_SRC)
    pub const ACC_SRC_D0: usize = 14; // 0x31C (COMB4_L_SRC)
    pub const ACC_SRC_D1: usize = 15; // 0x320 (COMB4_R_SRC)
    pub const IIR_SRC_B1: usize = 16; // 0x324 (DIFF_L_SRC)
    pub const IIR_SRC_B0: usize = 17; // 0x328 (DIFF_R_SRC)
    pub const MIX_DEST_A0: usize = 18; // 0x32C (APF1_L_DST)
    pub const MIX_DEST_A1: usize = 19; // 0x330 (APF1_R_DST)
    pub const MIX_DEST_B0: usize = 20; // 0x334 (APF2_L_DST)
    pub const MIX_DEST_B1: usize = 21; // 0x338 (APF2_R_DST)
    pub const COUNT: usize = 22;
}

/// Indices into [`ReverbState::coefs`] matching `0x774..=0x787` (Core 0) / `0x79C..=0x7AF` (Core 1).
pub mod rev_coef {
    pub const IIR_ALPHA: usize = 0; // 0x774 (IIR_VOL)
    pub const ACC_COEF_A: usize = 1; // 0x776 (COMB1_VOL)
    pub const ACC_COEF_B: usize = 2; // 0x778 (COMB2_VOL)
    pub const ACC_COEF_C: usize = 3; // 0x77A (COMB3_VOL)
    pub const ACC_COEF_D: usize = 4; // 0x77C (COMB4_VOL)
    pub const IIR_COEF: usize = 5; // 0x77E (WALL_VOL)
    pub const FB_ALPHA: usize = 6; // 0x780 (APF1_VOL)
    pub const FB_X: usize = 7; // 0x782 (APF2_VOL)
    pub const IN_COEF_L: usize = 8; // 0x784 (IN_COEF_L)
    pub const IN_COEF_R: usize = 9; // 0x786 (IN_COEF_R)
    pub const COUNT: usize = 10;
}

const RAM_HW_MASK: u32 = (SPU2_RAM_HALFWORDS as u32) - 1;

/// Per-core SPU2 digital reverb registers and 24 kHz ring-buffer state.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct ReverbState {
    /// `A_ESA` (`0x2E0`): Effect work area start address (20-bit halfword address).
    pub esa: u32,
    /// `A_EEA` (`0x33C`): Effect work area end address (20-bit halfword address, low 16 bits `0xFFFF`).
    pub eea: u32,
    /// Raw `A_EEA_HI` halfword written (`0x33C`) for exact readback.
    pub eea_raw: u16,
    /// Raw `unk33e` halfword (`0x33E`) for round-trip readback.
    pub eea_lo_raw: u16,
    /// 22 reverb delay-line offset registers (`0x2E4..=0x33B`, 20-bit halfword offsets).
    pub addrs: [u32; rev_addr::COUNT],
    /// 10 signed 16-bit reverb filter coefficients (`0x774..=0x787` / `0x79C..=0x7AF`).
    pub coefs: [i16; rev_coef::COUNT],
    /// Active halfword cursor inside `[esa, eea]` (advances +1 halfword per 24 kHz tick).
    pub curr_addr: u32,
    /// 48 kHz sample tick parity (`ticks & 1` drives the 24 kHz DSP pass).
    pub ticks: u32,
    /// Cached wet stereo output from the most recent 24 kHz reverb step.
    pub wet_out: [i16; 2],
}

impl Default for ReverbState {
    fn default() -> Self {
        Self::new(0)
    }
}

impl ReverbState {
    /// Reset reverb state (`ESA = 0`, `EEA = 0x0FFF_F` for Core 0 or `0x1FFF_F` for Core 1).
    pub const fn new(core_id: u8) -> Self {
        let eea_hi = if core_id == 0 { 0x000E } else { 0x000F };
        Self {
            esa: 0,
            eea: ((eea_hi as u32) << 16) | 0xFFFF,
            eea_raw: eea_hi,
            eea_lo_raw: 0,
            addrs: [0; rev_addr::COUNT],
            coefs: [0; rev_coef::COUNT],
            curr_addr: 0,
            ticks: 0,
            wet_out: [0, 0],
        }
    }

    /// Update `ESA` (`hi` or `lo` halfword) and reset `curr_addr = esa` (`Play!` `Iop_SpuBase.cpp`, `FETCHED`).
    #[inline]
    pub fn set_esa_hi(&mut self, val: u16) {
        self.esa = (self.esa & 0x0000_FFFF) | (u32::from(val & 0x000F) << 16);
        self.curr_addr = self.esa;
    }

    #[inline]
    pub fn set_esa_lo(&mut self, val: u16) {
        self.esa = (self.esa & 0x000F_0000) | u32::from(val);
        self.curr_addr = self.esa;
    }

    /// Update `EEA` (`A_EEA_HI`, `0x33C`: upper 4 bits of 20-bit halfword end address; low 16 bits = `0xFFFF`).
    #[inline]
    pub fn set_eea_hi(&mut self, val: u16) {
        self.eea_raw = val;
        self.eea = (u32::from(val & 0x000F) << 16) | 0xFFFF;
        if self.curr_addr < self.esa || self.curr_addr > self.eea {
            self.curr_addr = self.esa;
        }
    }

    #[inline(always)]
    pub const fn read_addr_hi(&self, idx: usize) -> u16 {
        ((self.addrs[idx] >> 16) & 0x000F) as u16
    }

    #[inline(always)]
    pub const fn read_addr_lo(&self, idx: usize) -> u16 {
        (self.addrs[idx] & 0xFFFF) as u16
    }

    #[inline]
    pub fn write_addr_hi(&mut self, idx: usize, val: u16) {
        self.addrs[idx] = (self.addrs[idx] & 0x0000_FFFF) | (u32::from(val & 0x000F) << 16);
    }

    #[inline]
    pub fn write_addr_lo(&mut self, idx: usize, val: u16) {
        self.addrs[idx] = (self.addrs[idx] & 0x000F_0000) | u32::from(val);
    }

    /// Map a signed relative halfword offset into the modular reverb buffer `[esa..=eea]`.
    /// Uses O(1) modular arithmetic (zero unbounded loops).
    #[inline]
    fn resolve_addr(&self, rel_offset: i32) -> u32 {
        let span = self.eea.saturating_sub(self.esa).saturating_add(1);
        if span == 0 {
            return self.esa & RAM_HW_MASK;
        }
        let base_in_buf = self.curr_addr.saturating_sub(self.esa) % span;
        let shifted = (i64::from(base_in_buf) + i64::from(rel_offset)).rem_euclid(i64::from(span));
        self.esa.wrapping_add(shifted as u32) & RAM_HW_MASK
    }

    #[inline]
    fn coef_f32(&self, idx: usize) -> f32 {
        f32::from(self.coefs[idx]) / 32_768.0
    }

    #[inline]
    fn read_sample(&self, ram: &[u16], rel_offset: i32, irqa_check: &mut impl FnMut(u32)) -> f32 {
        let addr = self.resolve_addr(rel_offset);
        irqa_check(addr);
        f32::from(ram[addr as usize] as i16)
    }

    #[inline]
    fn write_sample(
        &self,
        ram: &mut [u16],
        rel_offset: i32,
        val: f32,
        irqa_check: &mut impl FnMut(u32),
    ) {
        let addr = self.resolve_addr(rel_offset);
        irqa_check(addr);
        let clamped = val.clamp(f32::from(i16::MIN), f32::from(i16::MAX)) as i16;
        ram[addr as usize] = clamped as u16;
    }

    /// Step the SPU2 reverb engine by one 48 kHz sample tick (`psx-spx` SPU Reverb Formula &
    /// `Play!` `Iop_SpuBase.cpp::UpdateReverb`, `BSD-2-Clause`, `FETCHED`).
    ///
    /// When `esa < eea`, runs the 24 kHz DSP pass on every odd tick, checking `irqa_check(hw_addr)`
    /// on every RAM access; RAM writes are gated by `effect_enable` (`CORE_ATTR.7`) so disabling
    /// `EFFECT_ENABLE` steps read-only without corrupting SPU2 RAM or freezing `wet_out` on stale DC.
    /// Returns the wet stereo pair `(left, right)` before `EVOL_L`/`EVOL_R` scaling.
    pub fn step(
        &mut self,
        input_l: i16,
        input_r: i16,
        effect_enable: bool,
        ram: &mut [u16],
        mut irqa_check: impl FnMut(u32),
    ) -> [i16; 2] {
        let valid_area = self.esa < self.eea;

        if valid_area && (self.ticks & 1) == 1 {
            let in_l = f32::from(input_l) * 0.5;
            let in_r = f32::from(input_r) * 0.5;

            let iir_coef = self.coef_f32(rev_coef::IIR_COEF);
            let in_coef_l = self.coef_f32(rev_coef::IN_COEF_L);
            let in_coef_r = self.coef_f32(rev_coef::IN_COEF_R);
            let iir_alpha = self.coef_f32(rev_coef::IIR_ALPHA);

            let iir_in_a0 = self.read_sample(
                ram,
                self.addrs[rev_addr::IIR_SRC_A0] as i32,
                &mut irqa_check,
            ) * iir_coef
                + in_l * in_coef_l;
            let iir_in_a1 = self.read_sample(
                ram,
                self.addrs[rev_addr::IIR_SRC_A1] as i32,
                &mut irqa_check,
            ) * iir_coef
                + in_r * in_coef_r;
            let iir_in_b0 = self.read_sample(
                ram,
                self.addrs[rev_addr::IIR_SRC_B1] as i32,
                &mut irqa_check,
            ) * iir_coef
                + in_l * in_coef_l;
            let iir_in_b1 = self.read_sample(
                ram,
                self.addrs[rev_addr::IIR_SRC_B0] as i32,
                &mut irqa_check,
            ) * iir_coef
                + in_r * in_coef_r;

            let iir_a0 = iir_in_a0 * iir_alpha
                + self.read_sample(
                    ram,
                    self.addrs[rev_addr::IIR_DEST_A0] as i32,
                    &mut irqa_check,
                ) * (1.0 - iir_alpha);
            let iir_a1 = iir_in_a1 * iir_alpha
                + self.read_sample(
                    ram,
                    self.addrs[rev_addr::IIR_DEST_A1] as i32,
                    &mut irqa_check,
                ) * (1.0 - iir_alpha);
            let iir_b0 = iir_in_b0 * iir_alpha
                + self.read_sample(
                    ram,
                    self.addrs[rev_addr::IIR_DEST_B0] as i32,
                    &mut irqa_check,
                ) * (1.0 - iir_alpha);
            let iir_b1 = iir_in_b1 * iir_alpha
                + self.read_sample(
                    ram,
                    self.addrs[rev_addr::IIR_DEST_B1] as i32,
                    &mut irqa_check,
                ) * (1.0 - iir_alpha);

            if effect_enable {
                // `+1` halfword = `+1` 16-bit sample (`+2` bytes in Play!).
                self.write_sample(
                    ram,
                    (self.addrs[rev_addr::IIR_DEST_A0] as i32).wrapping_add(1),
                    iir_a0,
                    &mut irqa_check,
                );
                self.write_sample(
                    ram,
                    (self.addrs[rev_addr::IIR_DEST_A1] as i32).wrapping_add(1),
                    iir_a1,
                    &mut irqa_check,
                );
                self.write_sample(
                    ram,
                    (self.addrs[rev_addr::IIR_DEST_B0] as i32).wrapping_add(1),
                    iir_b0,
                    &mut irqa_check,
                );
                self.write_sample(
                    ram,
                    (self.addrs[rev_addr::IIR_DEST_B1] as i32).wrapping_add(1),
                    iir_b1,
                    &mut irqa_check,
                );
            }

            let acc_a = self.coef_f32(rev_coef::ACC_COEF_A);
            let acc_b = self.coef_f32(rev_coef::ACC_COEF_B);
            let acc_c = self.coef_f32(rev_coef::ACC_COEF_C);
            let acc_d = self.coef_f32(rev_coef::ACC_COEF_D);

            let acc0 = self.read_sample(
                ram,
                self.addrs[rev_addr::ACC_SRC_A0] as i32,
                &mut irqa_check,
            ) * acc_a
                + self.read_sample(
                    ram,
                    self.addrs[rev_addr::ACC_SRC_B0] as i32,
                    &mut irqa_check,
                ) * acc_b
                + self.read_sample(
                    ram,
                    self.addrs[rev_addr::ACC_SRC_C0] as i32,
                    &mut irqa_check,
                ) * acc_c
                + self.read_sample(
                    ram,
                    self.addrs[rev_addr::ACC_SRC_D0] as i32,
                    &mut irqa_check,
                ) * acc_d;
            let acc1 = self.read_sample(
                ram,
                self.addrs[rev_addr::ACC_SRC_A1] as i32,
                &mut irqa_check,
            ) * acc_a
                + self.read_sample(
                    ram,
                    self.addrs[rev_addr::ACC_SRC_B1] as i32,
                    &mut irqa_check,
                ) * acc_b
                + self.read_sample(
                    ram,
                    self.addrs[rev_addr::ACC_SRC_C1] as i32,
                    &mut irqa_check,
                ) * acc_c
                + self.read_sample(
                    ram,
                    self.addrs[rev_addr::ACC_SRC_D1] as i32,
                    &mut irqa_check,
                ) * acc_d;

            let fb_src_a = self.addrs[rev_addr::FB_SRC_A] as i32;
            let fb_src_b = self.addrs[rev_addr::FB_SRC_B] as i32;
            let mix_a0 = self.addrs[rev_addr::MIX_DEST_A0] as i32;
            let mix_a1 = self.addrs[rev_addr::MIX_DEST_A1] as i32;
            let mix_b0 = self.addrs[rev_addr::MIX_DEST_B0] as i32;
            let mix_b1 = self.addrs[rev_addr::MIX_DEST_B1] as i32;

            let fb_alpha = self.coef_f32(rev_coef::FB_ALPHA);
            let fb_x = self.coef_f32(rev_coef::FB_X);

            // Schroeder All-Pass Filter 1 (`psx-spx` SPU Reverb Formula):
            //   [mAPF1] = acc - vAPF1 * [mAPF1 - dAPF1]
            //   out1    = [mAPF1] * vAPF1 + [mAPF1 - dAPF1]
            // Reading `[mAPF1 - dAPF1]` after writing `[mAPF1]` preserves both normal delayed
            // operation (`dAPF1 > 0`, including `vAPF1 == 0`) and zero-delay pass-through (`dAPF1 == 0`).
            let fb_a0_pre = self.read_sample(ram, mix_a0.wrapping_sub(fb_src_a), &mut irqa_check);
            let fb_a1_pre = self.read_sample(ram, mix_a1.wrapping_sub(fb_src_a), &mut irqa_check);
            let apf1_l =
                (acc0 - fb_a0_pre * fb_alpha).clamp(f32::from(i16::MIN), f32::from(i16::MAX));
            let apf1_r =
                (acc1 - fb_a1_pre * fb_alpha).clamp(f32::from(i16::MIN), f32::from(i16::MAX));
            if effect_enable {
                self.write_sample(ram, mix_a0, apf1_l, &mut irqa_check);
                self.write_sample(ram, mix_a1, apf1_r, &mut irqa_check);
            }
            let fb_a0_post = if fb_src_a == 0 && effect_enable {
                apf1_l
            } else {
                fb_a0_pre
            };
            let fb_a1_post = if fb_src_a == 0 && effect_enable {
                apf1_r
            } else {
                fb_a1_pre
            };
            let apf1_out_l = apf1_l * fb_alpha + fb_a0_post;
            let apf1_out_r = apf1_r * fb_alpha + fb_a1_post;

            // Schroeder All-Pass Filter 2 (`psx-spx` SPU Reverb Formula):
            //   [mAPF2] = out1 - vAPF2 * [mAPF2 - dAPF2]
            //   out2    = [mAPF2] * vAPF2 + [mAPF2 - dAPF2]
            let fb_b0_pre = self.read_sample(ram, mix_b0.wrapping_sub(fb_src_b), &mut irqa_check);
            let fb_b1_pre = self.read_sample(ram, mix_b1.wrapping_sub(fb_src_b), &mut irqa_check);
            let apf2_l =
                (apf1_out_l - fb_b0_pre * fb_x).clamp(f32::from(i16::MIN), f32::from(i16::MAX));
            let apf2_r =
                (apf1_out_r - fb_b1_pre * fb_x).clamp(f32::from(i16::MIN), f32::from(i16::MAX));
            if effect_enable {
                self.write_sample(ram, mix_b0, apf2_l, &mut irqa_check);
                self.write_sample(ram, mix_b1, apf2_r, &mut irqa_check);
            }
            let fb_b0_post = if fb_src_b == 0 && effect_enable {
                apf2_l
            } else {
                fb_b0_pre
            };
            let fb_b1_post = if fb_src_b == 0 && effect_enable {
                apf2_r
            } else {
                fb_b1_pre
            };
            let out_l = apf2_l * fb_x + fb_b0_post;
            let out_r = apf2_r * fb_x + fb_b1_post;

            self.wet_out = [
                out_l.clamp(f32::from(i16::MIN), f32::from(i16::MAX)) as i16,
                out_r.clamp(f32::from(i16::MIN), f32::from(i16::MAX)) as i16,
            ];

            self.curr_addr = if self.curr_addr >= self.eea {
                self.esa
            } else {
                self.curr_addr.wrapping_add(1)
            };
        } else if !valid_area {
            self.wet_out = [0, 0];
        }

        self.ticks = self.ticks.wrapping_add(1);
        self.wet_out
    }
}

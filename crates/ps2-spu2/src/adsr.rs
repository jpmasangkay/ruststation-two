//! Hardware SPU2 ADSR envelope generator and voice volume sweep engine.
//!
//! Primary clean-room sources (`FETCHED`):
//! - `Play!` (`BSD-2-Clause`, `Source/iop/Iop_SpuBase.cpp` & `Iop_SpuBase.h`):
//!   `ADSR1`/`ADSR2` bitfield layouts, 160-entry logarithmic ADSR rate delta table,
//!   `Attack -> Decay -> Sustain -> Release -> Stopped` state transitions, and
//!   direct/sweep channel volume computation (`VOLL`/`VOLR` -> `VOLXL`/`VOLXR`).
//! - `ps2sdk` (`AFL-2.0`, `common/include/spu2_mmio_hwport.h`): `VP_VOLL`, `VP_VOLR`,
//!   `VP_ADSR1`, `VP_ADSR2`, `VP_ENVX`, `VP_VOLXL`, `VP_VOLXR`.

/// Maximum 31-bit fixed-point envelope / volume amplitude (`ENVX = 0x7FFF`).
pub const MAX_ADSR_VOLUME: i32 = 0x7FFF_FFFF;

/// ADSR envelope phase for a single SPU2 voice.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub enum AdsrPhase {
    #[default]
    Stopped,
    Attack,
    Decay,
    Sustain,
    Release,
}

/// Build the 160-entry ADSR envelope step table (`Play!` `Iop_SpuBase.cpp`, `BSD-2-Clause`, `FETCHED`).
const fn build_adsr_log_table() -> [i32; 160] {
    let mut table = [0i32; 160];
    let mut value: u32 = 3;
    let mut col_inc: u32 = 1;
    let mut col: u32 = 0;
    let mut i = 32usize;
    while i < 160 {
        if value < 0x3FFF_FFFF {
            value = value.saturating_add(col_inc);
            col += 1;
            if col == 5 {
                col = 1;
                col_inc <<= 1;
            }
        } else {
            value = 0x3FFF_FFFF;
        }
        table[i] = value as i32;
        i += 1;
    }
    table
}

const ADSR_LOG_TABLE: [i32; 160] = build_adsr_log_table();
const EXP_LOG_INDEX: [i32; 8] = [0, 4, 6, 8, 9, 10, 11, 12];

#[inline(always)]
const fn adsr_delta(raw_index: i32) -> i32 {
    // `Play!` `Iop_SpuBase.cpp::GetAdsrDelta` (`BSD-2-Clause`, `FETCHED`) offsets by `+32`
    // so negative shifted rates (`-32..=-1`) map into the zeroed `[0..32]` guard region and
    // active rates (`0..=127`) map into `[32..=159]`.
    let idx = raw_index + 32;
    if idx <= 0 {
        0
    } else if idx >= 159 {
        ADSR_LOG_TABLE[159]
    } else {
        ADSR_LOG_TABLE[idx as usize]
    }
}

/// Linear increase volume sweep step table (`Play!` `Iop_SpuBase.cpp`, `BSD-2-Clause`, `FETCHED`).
#[rustfmt::skip]
const LINEAR_INC_SWEEP_DELTAS: [u32; 128] = [
    0x3A0CC55E, 0x305FF9CE, 0x2976D61E, 0x203FFBDE, 0x1D0662AF, 0x182FFCE7, 0x1359971F, 0x101FFDEF,
    0x0DD2475F, 0x0C17FE73, 0x0A0233AF, 0x080FFEF7, 0x07144A05, 0x060BFF39, 0x050119D7, 0x03F9DC6C,
    0x037F3A27, 0x02FE04E5, 0x026B32E3, 0x01EF5BE9, 0x01B514DD, 0x018712AA, 0x01430F6B, 0x0100385E,
    0x00E129C7, 0x00BE85CF, 0x00A187B5, 0x00801C2F, 0x007094E3, 0x00607F9E, 0x004FE588, 0x003DEB7D,
    0x00392824, 0x00318930, 0x00271B77, 0x00204E57, 0x001B851B, 0x0017F80F, 0x00141506, 0x0010272B,
    0x000E0504, 0x000BFC07, 0x000A0A83, 0x0007FD5A, 0x0006C140, 0x00063126, 0x0004F41E, 0x0003E925,
    0x000389CC, 0x0002F8DF, 0x00027A0F, 0x0002021A, 0x0001C4E6, 0x00017C6F, 0x00014267, 0x0001010D,
    0x0000DFC9, 0x0000C023, 0x00009E83, 0x00007ECF, 0x00006FE4, 0x00005F1B, 0x00004F41, 0x00003F67,
    0x000037F2, 0x00002F8D, 0x000027A0, 0x0000203D, 0x00001BF9, 0x00001814, 0x00001405, 0x00000FD9,
    0x00000D96, 0x00000BE3, 0x00000A02, 0x000007EC, 0x0000070B, 0x000005F1, 0x00000501, 0x000003F6,
    0x00000385, 0x00000304, 0x00000280, 0x00000200, 0x000001BE, 0x0000017F, 0x00000140, 0x00000100,
    0x000000DF, 0x000000BF, 0x000000A0, 0x00000080, 0x0000006F, 0x0000005F, 0x00000050, 0x00000040,
    0x00000037, 0x0000002F, 0x00000028, 0x00000020, 0x0000001B, 0x00000017, 0x00000014, 0x00000010,
    0x0000000D, 0x0000000B, 0x0000000A, 0x00000008, 0x00000000, 0x00000000, 0x00000000, 0x00000000,
    0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000,
    0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000,
];

/// Linear decrease volume sweep step table (`Play!` `Iop_SpuBase.cpp`, `BSD-2-Clause`, `FETCHED`).
#[rustfmt::skip]
const LINEAR_DEC_SWEEP_DELTAS: [u32; 128] = [
    0x488FF6B5, 0x3A0CC55E, 0x305FF9CE, 0x2976D61E, 0x203FFBDE, 0x1D0662AF, 0x182FFCE7, 0x1359971F,
    0x101FFDEF, 0x0DD2475F, 0x0C17FE73, 0x0A0233AF, 0x080FFEF7, 0x07144A05, 0x060BFF39, 0x050119D7,
    0x03F9DC6C, 0x037F3A27, 0x02FE04E5, 0x026B32E3, 0x01EF5BE9, 0x01B514DD, 0x018712AA, 0x01430F6B,
    0x0100385E, 0x00E129C7, 0x00BE85CF, 0x00A187B5, 0x00801C2F, 0x007094E3, 0x00607F9E, 0x004FE588,
    0x003DEB7D, 0x00392824, 0x00318930, 0x00271B77, 0x00204E57, 0x001B851B, 0x0017F80F, 0x00141506,
    0x0010272B, 0x000E0504, 0x000BFC07, 0x000A0A83, 0x0007FD5A, 0x0006C140, 0x00063126, 0x0004F41E,
    0x0003E925, 0x000389CC, 0x0002F8DF, 0x00027A0F, 0x0002021A, 0x0001C4E6, 0x00017C6F, 0x00014267,
    0x0001010D, 0x0000DFC9, 0x0000C023, 0x00009E83, 0x00007ECF, 0x00006FE4, 0x00005F1B, 0x00004F41,
    0x00003F67, 0x000037F2, 0x00002F8D, 0x000027A0, 0x0000203D, 0x00001BF9, 0x00001814, 0x00001405,
    0x00000FD9, 0x00000D96, 0x00000BE3, 0x00000A02, 0x000007EC, 0x0000070B, 0x000005F1, 0x00000501,
    0x000003F6, 0x00000385, 0x00000304, 0x00000280, 0x00000200, 0x000001BE, 0x0000017F, 0x00000140,
    0x00000100, 0x000000DF, 0x000000BF, 0x000000A0, 0x00000080, 0x0000006F, 0x0000005F, 0x00000050,
    0x00000040, 0x00000037, 0x0000002F, 0x00000028, 0x00000020, 0x0000001B, 0x00000017, 0x00000014,
    0x00000010, 0x0000000D, 0x0000000B, 0x0000000A, 0x00000000, 0x00000000, 0x00000000, 0x00000000,
    0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000,
    0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000,
];

/// Per-voice ADSR envelope registers and runtime level state.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct AdsrState {
    /// `VP_ADSR1`: `[3:0]` sustain level, `[7:4]` decay rate, `[14:8]` attack rate, `[15]` attack mode (0=lin, 1=exp).
    pub adsr1: u16,
    /// `VP_ADSR2`: `[4:0]` release rate, `[5]` release mode (0=lin, 1=exp), `[12:6]` sustain rate,
    /// `[14]` sustain direction (0=inc, 1=dec), `[15]` sustain mode (0=lin, 1=exp).
    pub adsr2: u16,
    /// Active ADSR phase.
    pub phase: AdsrPhase,
    /// 31-bit fixed-point envelope level (`0..=0x7FFF_FFFF`; `ENVX = (level >> 16) as u16`).
    pub level: i32,
}

impl AdsrState {
    #[inline(always)]
    pub const fn envx(&self) -> u16 {
        ((self.level >> 16) & 0x7FFF) as u16
    }

    #[inline(always)]
    pub fn set_envx(&mut self, val: u16) {
        self.level = i32::from(val & 0x7FFF) << 16;
    }

    #[inline(always)]
    pub fn key_on(&mut self) {
        self.phase = AdsrPhase::Attack;
        self.level = 0;
    }

    #[inline(always)]
    pub fn key_off(&mut self) {
        if self.phase != AdsrPhase::Stopped {
            self.phase = AdsrPhase::Release;
        }
    }

    #[inline(always)]
    pub fn stop(&mut self) {
        self.phase = AdsrPhase::Stopped;
        self.level = 0;
    }

    /// Advance the ADSR envelope by one 48 kHz sample tick (`Play!` `Iop_SpuBase.cpp`, `FETCHED`).
    #[inline]
    pub fn step(&mut self) {
        let mut level = self.level;
        match self.phase {
            AdsrPhase::Stopped => {
                self.level = 0;
                return;
            }
            AdsrPhase::Attack => {
                let attack_rate = i32::from((self.adsr1 >> 8) & 0x7F);
                let attack_exp = (self.adsr1 & 0x8000) != 0;
                let idx = if !attack_exp || level < 0x6000_0000 {
                    (attack_rate ^ 0x7F) - 0x10
                } else {
                    (attack_rate ^ 0x7F) - 0x18
                };
                let delta = adsr_delta(idx);
                if level > MAX_ADSR_VOLUME - delta {
                    level = MAX_ADSR_VOLUME;
                    self.phase = AdsrPhase::Decay;
                } else {
                    level += delta;
                }
            }
            AdsrPhase::Decay => {
                let decay_rate = i32::from((self.adsr1 >> 4) & 0x0F);
                let sustain_level = u32::from(self.adsr1 & 0x0F);
                let bucket = ((level as u32) >> 28) & 0x07;
                let delta =
                    adsr_delta(4 * (decay_rate ^ 0x1F) - 0x18 + EXP_LOG_INDEX[bucket as usize]);
                level = (level - delta).max(0);
                if (((level as u32) >> 27) & 0x0F) <= sustain_level {
                    self.phase = AdsrPhase::Sustain;
                }
            }
            AdsrPhase::Sustain => {
                let sustain_rate = i32::from((self.adsr2 >> 6) & 0x7F);
                let sustain_dec = (self.adsr2 & 0x4000) != 0;
                let sustain_exp = (self.adsr2 & 0x8000) != 0;
                if !sustain_dec {
                    let idx = if !sustain_exp || level < 0x6000_0000 {
                        (sustain_rate ^ 0x7F) - 0x10
                    } else {
                        (sustain_rate ^ 0x7F) - 0x18
                    };
                    let delta = adsr_delta(idx);
                    level = level.saturating_add(delta);
                } else {
                    let delta = if !sustain_exp {
                        adsr_delta((sustain_rate ^ 0x7F) - 0x0F)
                    } else {
                        let bucket = ((level as u32) >> 28) & 0x07;
                        adsr_delta((sustain_rate ^ 0x7F) - 0x1B + EXP_LOG_INDEX[bucket as usize])
                    };
                    level = (level - delta).max(0);
                }
            }
            AdsrPhase::Release => {
                let release_rate = i32::from(self.adsr2 & 0x1F);
                let release_exp = (self.adsr2 & 0x0020) != 0;
                let delta = if !release_exp {
                    adsr_delta(4 * (release_rate ^ 0x1F) - 0x0C)
                } else {
                    let bucket = ((level as u32) >> 28) & 0x07;
                    adsr_delta(4 * (release_rate ^ 0x1F) - 0x18 + EXP_LOG_INDEX[bucket as usize])
                };
                if level <= delta {
                    level = 0;
                    self.phase = AdsrPhase::Stopped;
                } else {
                    level -= delta;
                }
            }
        }
        self.level = level;
    }
}

/// Compute one step of a voice/master volume register (`VOLL`/`VOLR`/`MVOLL`/`MVOLR`) in 31-bit
/// fixed-point representation (`Play!` `Iop_SpuBase.cpp::ComputeChannelVolume`, `FETCHED`).
#[inline]
pub fn step_volume(reg: u16, current_abs: i32) -> i32 {
    if (reg & 0x8000) == 0 {
        // Direct signed 15-bit volume mode (`bits 0..=14`, shifted left by 1 into 16-bit signed, then << 16).
        let signed15 = ((reg << 1) as i16) >> 1;
        i32::from(signed15) << 17
    } else {
        // Sweep mode (`bit 15 = 1`, `bit 14 = exp`, `bit 13 = decrease`, `bit 12 = phase`, `bits 6:0 = rate`).
        let exp = (reg & 0x4000) != 0;
        let dec = (reg & 0x2000) != 0;
        let rate = usize::from(reg & 0x7F);
        let updated = if !exp {
            if dec {
                current_abs.saturating_sub(LINEAR_DEC_SWEEP_DELTAS[rate] as i32)
            } else {
                current_abs.saturating_add(LINEAR_INC_SWEEP_DELTAS[rate] as i32)
            }
        } else if dec {
            // Hardware exponential decrease (`psx-spx` SPU Volume Sweep, `FETCHED`):
            // `rate = 0` is fastest and `rate = 0x7F` is slowest (`0` delta); effective step scales
            // proportionally with `current_abs` (`(base_delta * current_abs) >> 31`).
            let base_delta = LINEAR_DEC_SWEEP_DELTAS[rate];
            if base_delta == 0 || current_abs <= 0 {
                current_abs.max(0)
            } else {
                let scaled = ((u64::from(base_delta) * (current_abs as u64)) >> 31)
                    .max(1)
                    .min(current_abs as u64) as i32;
                current_abs - scaled
            }
        } else {
            let delta = if current_abs < 0x6000_0000 {
                LINEAR_INC_SWEEP_DELTAS[rate] as i32
            } else {
                (LINEAR_INC_SWEEP_DELTAS[rate] >> 2) as i32
            };
            current_abs.saturating_add(delta)
        };
        updated.clamp(0, MAX_ADSR_VOLUME)
    }
}

/// Convert a direct volume register write (`bit 15 == 0`) into its immediate 31-bit signed level.
#[inline(always)]
pub const fn direct_volume_abs(reg: u16) -> i32 {
    let signed15 = ((reg << 1) as i16) >> 1;
    (signed15 as i32) << 17
}

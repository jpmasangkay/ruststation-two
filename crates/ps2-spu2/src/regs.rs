//! SPU2 `0x1F90_0000..=0x1F90_07FF` MMIO register decode (`16`-bit and `32`-bit).
//!
//! Primary clean-room sources (`FETCHED`):
//! - `ps2sdk` (`AFL-2.0`): `common/include/spu2_mmio_hwport.h`, `iop/sound/libsd/include/spu2regs.h`.
//! - `Play!` (`BSD-2-Clause`): `Source/iop/Iop_Spu2.{h,cpp}`, `Source/iop/Iop_Spu2_Core.{h,cpp}`.
//!
//! Primary-source conflict resolved:
//! - `local/ps2tek/index.html` L291–292 places `KON`/`KOFF` at `0x190`/`0x194`, colliding with
//!   `VMIXR`/`VMIXER`. Both `ps2sdk` (`spu2_mmio_hwport.h`, `spu2regs.h`) and `Play!`
//!   (`Iop_Spu2_Core.h`) unanimously confirm `0x190 = VMIXR`, `0x194 = VMIXER`, `0x198 = MMIX`,
//!   `0x19A = CORE_ATTR`, `0x19C = IRQA`, **`0x1A0 = KON`**, **`0x1A4 = KOFF`**.
//!
//! Invariant: ALL MMIO reads (`read16`, `read32`) are strictly pure `&self` and never advance
//! time or mutate SPU2 state.

use crate::adsr::direct_volume_abs;
use crate::core::{Spu2Core, VOICES_PER_CORE};
use crate::reverb::{rev_addr, rev_coef};
use crate::Spu2;

impl Spu2 {
    /// Read a 16-bit SPU2 register at byte offset `offset` within `0x1F90_0000..=0x1F90_0FFF`.
    /// Offsets `>= 0x0800` (second 2 KB `SSBUS` window `0x1F90_0800..=0x1F90_0FFF` mapped by
    /// `InitSpu2()` in `ps2sdk` `freesd.c` L115, `FETCHED`) return `0` without aliasing Core 0
    /// (`Play!` `CSpu2::ProcessRegisterAccess`, `FETCHED`).
    /// Strictly pure `&self` (never mutates state or advances audio time).
    pub fn read16(&self, offset: u16) -> u16 {
        if offset >= 0x0800 {
            return 0;
        }
        let off = offset & 0x07FE;
        if off < 0x0760 {
            let core_idx = usize::from((off >> 10) & 1);
            let reg = off & 0x03FE;
            read_core_reg(&self.cores[core_idx], reg)
        } else if off < 0x07B0 {
            let rel = off - 0x0760;
            let (core_idx, sub) = if rel < 0x28 {
                (0, rel)
            } else {
                (1, rel - 0x28)
            };
            read_core_extra_reg(&self.cores[core_idx], sub)
        } else {
            match off {
                0x07C0 => self.spdif_out,
                0x07C2 => {
                    let c0 = u16::from(self.cores[0].irq_pending) << 2;
                    let c1 = u16::from(self.cores[1].irq_pending) << 3;
                    (self.spdif_irqinfo & !0x000C) | c0 | c1
                }
                0x07C4 => self.spdif_unk7c4,
                0x07C6 => self.spdif_mode,
                0x07C8 => self.spdif_media,
                0x07CA => self.spdif_unk7ca,
                0x07CC => self.spdif_copy,
                _ => 0,
            }
        }
    }

    /// Read a 32-bit little-endian pair of adjacent SPU2 registers. Strictly pure `&self`.
    #[inline]
    pub fn read32(&self, offset: u16) -> u32 {
        let lo = u32::from(self.read16(offset));
        let hi = u32::from(self.read16(offset.wrapping_add(2)));
        lo | (hi << 16)
    }

    /// Write a 16-bit SPU2 register at byte offset `offset` within `0x1F90_0000..=0x1F90_0FFF`.
    /// Offsets `>= 0x0800` are ignored without aliasing Core 0 (`Play!` `Iop_Spu2.cpp`, `FETCHED`).
    /// Returns `true` if the write triggered a new `IRQA` interrupt edge (`IopIrqFlags::SPU2`).
    pub fn write16(&mut self, offset: u16, val: u16) -> bool {
        if offset >= 0x0800 {
            return false;
        }
        let off = offset & 0x07FE;
        if off < 0x0760 {
            let core_idx = usize::from((off >> 10) & 1);
            let reg = off & 0x03FE;
            write_core_reg(&mut self.cores[core_idx], &mut self.ram, reg, val)
        } else if off < 0x07B0 {
            let rel = off - 0x0760;
            let (core_idx, sub) = if rel < 0x28 {
                (0, rel)
            } else {
                (1, rel - 0x28)
            };
            write_core_extra_reg(&mut self.cores[core_idx], sub, val);
            false
        } else {
            match off {
                0x07C0 => self.spdif_out = val,
                0x07C2 => {
                    self.spdif_irqinfo = val;
                    if (val & 0x0004) == 0 {
                        self.cores[0].irq_pending = false;
                    }
                    if (val & 0x0008) == 0 {
                        self.cores[1].irq_pending = false;
                    }
                }
                0x07C4 => self.spdif_unk7c4 = val,
                0x07C6 => self.spdif_mode = val,
                0x07C8 => self.spdif_media = val,
                0x07CA => self.spdif_unk7ca = val,
                0x07CC => self.spdif_copy = val,
                _ => {}
            }
            false
        }
    }

    /// Write a 32-bit little-endian value as two sequential 16-bit SPU2 register writes.
    #[inline]
    pub fn write32(&mut self, offset: u16, val: u32) -> bool {
        let e0 = self.write16(offset, (val & 0xFFFF) as u16);
        let e1 = self.write16(offset.wrapping_add(2), (val >> 16) as u16);
        e0 || e1
    }
}

fn read_core_reg(core: &Spu2Core, reg: u16) -> u16 {
    if reg < 0x0180 {
        let voice = usize::from(reg >> 4);
        if voice >= VOICES_PER_CORE {
            return 0;
        }
        let v = &core.voices[voice];
        return match reg & 0x0E {
            0x00 => v.vol_l,
            0x02 => v.vol_r,
            0x04 => v.pitch,
            0x06 => v.adsr.adsr1,
            0x08 => v.adsr.adsr2,
            0x0A => v.adsr.envx(),
            0x0C => v.volxl(),
            0x0E => v.volxr(),
            _ => 0,
        };
    }

    if (0x01C0..0x02E0).contains(&reg) {
        let rel = reg - 0x01C0;
        let voice = usize::from(rel / 12);
        let field = rel % 12;
        if voice >= VOICES_PER_CORE {
            return 0;
        }
        let v = &core.voices[voice];
        return match field {
            0x00 => ((v.ssa >> 16) & 0x000F) as u16,
            0x02 => (v.ssa & 0xFFFF) as u16,
            0x04 => ((v.lsax >> 16) & 0x000F) as u16,
            0x06 => (v.lsax & 0xFFFF) as u16,
            0x08 => ((v.nax >> 16) & 0x000F) as u16,
            0x0A => (v.nax & 0xFFFF) as u16,
            _ => 0,
        };
    }

    if (0x02E4..0x033C).contains(&reg) {
        let rel = reg - 0x02E4;
        let idx = usize::from(rel >> 2);
        if idx < rev_addr::COUNT {
            return if (rel & 2) == 0 {
                core.reverb.read_addr_hi(idx)
            } else {
                core.reverb.read_addr_lo(idx)
            };
        }
    }

    match reg {
        0x0180 => (core.pmon & 0xFFFF) as u16,
        0x0182 => ((core.pmon >> 16) & 0xFF) as u16,
        0x0184 => (core.non & 0xFFFF) as u16,
        0x0186 => ((core.non >> 16) & 0xFF) as u16,
        0x0188 => (core.vmixl & 0xFFFF) as u16,
        0x018A => ((core.vmixl >> 16) & 0xFF) as u16,
        0x018C => (core.vmixel & 0xFFFF) as u16,
        0x018E => ((core.vmixel >> 16) & 0xFF) as u16,
        0x0190 => (core.vmixr & 0xFFFF) as u16,
        0x0192 => ((core.vmixr >> 16) & 0xFF) as u16,
        0x0194 => (core.vmixer & 0xFFFF) as u16,
        0x0196 => ((core.vmixer >> 16) & 0xFF) as u16,
        0x0198 => core.mmix,
        0x019A => core.attr,
        0x019C => ((core.irqa >> 16) & 0x000F) as u16,
        0x019E => (core.irqa & 0xFFFF) as u16,
        0x01A0 => (core.kon & 0xFFFF) as u16,
        0x01A2 => ((core.kon >> 16) & 0xFF) as u16,
        0x01A4 => (core.koff & 0xFFFF) as u16,
        0x01A6 => ((core.koff >> 16) & 0xFF) as u16,
        0x01A8 => ((core.tsa >> 16) & 0x000F) as u16,
        0x01AA => (core.tsa & 0xFFFF) as u16,
        0x01AC => 0,
        0x01AE => core.unk1ae,
        0x01B0 => core.admas,
        0x02E0 => ((core.reverb.esa >> 16) & 0x000F) as u16,
        0x02E2 => (core.reverb.esa & 0xFFFF) as u16,
        0x033C => core.reverb.eea_raw,
        0x033E => core.reverb.eea_lo_raw,
        0x0340 => (core.endx & 0xFFFF) as u16,
        0x0342 => ((core.endx >> 16) & 0xFF) as u16,
        0x0344 => core.statx,
        _ => 0,
    }
}

fn write_core_reg(core: &mut Spu2Core, ram: &mut [u16], reg: u16, val: u16) -> bool {
    if reg < 0x0180 {
        let voice = usize::from(reg >> 4);
        if voice >= VOICES_PER_CORE {
            return false;
        }
        let v = &mut core.voices[voice];
        match reg & 0x0E {
            0x00 => {
                v.vol_l = val;
                if (val & 0x8000) == 0 {
                    v.vol_l_abs = direct_volume_abs(val);
                }
            }
            0x02 => {
                v.vol_r = val;
                if (val & 0x8000) == 0 {
                    v.vol_r_abs = direct_volume_abs(val);
                }
            }
            0x04 => v.pitch = val,
            0x06 => v.adsr.adsr1 = val,
            0x08 => v.adsr.adsr2 = val,
            0x0A => v.adsr.set_envx(val),
            0x0C => v.vol_l_abs = i32::from(val as i16) << 16,
            0x0E => v.vol_r_abs = i32::from(val as i16) << 16,
            _ => {}
        }
        return false;
    }

    if (0x01C0..0x02E0).contains(&reg) {
        let rel = reg - 0x01C0;
        let voice = usize::from(rel / 12);
        let field = rel % 12;
        if voice >= VOICES_PER_CORE {
            return false;
        }
        let v = &mut core.voices[voice];
        match field {
            0x00 => v.ssa = (v.ssa & 0x0000_FFFF) | (u32::from(val & 0x000F) << 16),
            0x02 => v.ssa = (v.ssa & 0x000F_0000) | u32::from(val),
            0x04 => {
                v.lsax = (v.lsax & 0x0000_FFFF) | (u32::from(val & 0x000F) << 16);
                v.lsax_set_externally = true;
            }
            0x06 => {
                v.lsax = (v.lsax & 0x000F_0000) | u32::from(val);
                v.lsax_set_externally = true;
            }
            0x08 => v.nax = (v.nax & 0x0000_FFFF) | (u32::from(val & 0x000F) << 16),
            0x0A => v.nax = (v.nax & 0x000F_0000) | u32::from(val),
            _ => {}
        }
        return false;
    }

    if (0x02E4..0x033C).contains(&reg) {
        let rel = reg - 0x02E4;
        let idx = usize::from(rel >> 2);
        if idx < rev_addr::COUNT {
            if (rel & 2) == 0 {
                core.reverb.write_addr_hi(idx, val);
            } else {
                core.reverb.write_addr_lo(idx, val);
            }
        }
        return false;
    }

    match reg {
        0x0180 => core.pmon = (core.pmon & 0x00FF_0000) | u32::from(val),
        0x0182 => core.pmon = (core.pmon & 0x0000_FFFF) | (u32::from(val & 0xFF) << 16),
        0x0184 => core.non = (core.non & 0x00FF_0000) | u32::from(val),
        0x0186 => core.non = (core.non & 0x0000_FFFF) | (u32::from(val & 0xFF) << 16),
        0x0188 => core.vmixl = (core.vmixl & 0x00FF_0000) | u32::from(val),
        0x018A => core.vmixl = (core.vmixl & 0x0000_FFFF) | (u32::from(val & 0xFF) << 16),
        0x018C => core.vmixel = (core.vmixel & 0x00FF_0000) | u32::from(val),
        0x018E => core.vmixel = (core.vmixel & 0x0000_FFFF) | (u32::from(val & 0xFF) << 16),
        0x0190 => core.vmixr = (core.vmixr & 0x00FF_0000) | u32::from(val),
        0x0192 => core.vmixr = (core.vmixr & 0x0000_FFFF) | (u32::from(val & 0xFF) << 16),
        0x0194 => core.vmixer = (core.vmixer & 0x00FF_0000) | u32::from(val),
        0x0196 => core.vmixer = (core.vmixer & 0x0000_FFFF) | (u32::from(val & 0xFF) << 16),
        0x0198 => core.mmix = val,
        0x019A => return core.write_attr(val, ram),
        0x019C => core.irqa = (core.irqa & 0x0000_FFFF) | (u32::from(val & 0x000F) << 16),
        0x019E => core.irqa = (core.irqa & 0x000F_0000) | u32::from(val),
        // `KON_HI` (`0x1A0`) triggers voices `0..15`; `KON_LO` (`0x1A2`) triggers voices `16..23`.
        0x01A0 => core.apply_kon(u32::from(val)),
        0x01A2 => core.apply_kon(u32::from(val & 0xFF) << 16),
        0x01A4 => core.apply_koff(u32::from(val)),
        0x01A6 => core.apply_koff(u32::from(val & 0xFF) << 16),
        0x01A8 => core.tsa = (core.tsa & 0x0000_FFFF) | (u32::from(val & 0x000F) << 16),
        0x01AA => core.tsa = (core.tsa & 0x000F_0000) | u32::from(val),
        0x01AC => return core.push_io_fifo(val, ram),
        0x01AE => core.unk1ae = val,
        0x01B0 => core.write_admas(val),
        0x02E0 => core.reverb.set_esa_hi(val),
        0x02E2 => core.reverb.set_esa_lo(val),
        0x033C => core.reverb.set_eea_hi(val),
        0x033E => core.reverb.eea_lo_raw = val,
        0x0340 | 0x0342 => {
            // Any write to `ENDX` clears the end flags (`Play!` `Iop_Spu2_Core.cpp` L240, `freesd.c` L345).
            core.endx = 0;
        }
        0x0344 => {}
        _ => {}
    }
    false
}

fn read_core_extra_reg(core: &Spu2Core, sub: u16) -> u16 {
    match sub {
        0x00 => core.mvoll,
        0x02 => core.mvolr,
        0x04 => core.evoll,
        0x06 => core.evolr,
        0x08 => core.avoll,
        0x0A => core.avolr,
        0x0C => core.bvoll,
        0x0E => core.bvolr,
        0x10 => core.mvolxl(),
        0x12 => core.mvolxr(),
        0x14..=0x26 => {
            let idx = usize::from((sub - 0x14) >> 1);
            if idx < rev_coef::COUNT {
                core.reverb.coefs[idx] as u16
            } else {
                0
            }
        }
        _ => 0,
    }
}

fn write_core_extra_reg(core: &mut Spu2Core, sub: u16, val: u16) {
    match sub {
        0x00 => core.write_mvoll(val),
        0x02 => core.write_mvolr(val),
        0x04 => core.evoll = val,
        0x06 => core.evolr = val,
        0x08 => core.avoll = val,
        0x0A => core.avolr = val,
        0x0C => core.bvoll = val,
        0x0E => core.bvolr = val,
        0x10 => core.mvoll_abs = i32::from(val as i16) << 16,
        0x12 => core.mvolr_abs = i32::from(val as i16) << 16,
        0x14..=0x26 => {
            let idx = usize::from((sub - 0x14) >> 1);
            if idx < rev_coef::COUNT {
                core.reverb.coefs[idx] = val as i16;
            }
        }
        _ => {}
    }
}

//! Expansion Bay Controller (`DEV9`, `0x1F80_1460..=0x1F80_147F`) and Launch-Model
//! Early DVE I2C Bridge (`0x1A00_0000..=0x1A00_001F`).
//!
//! Primary clean-room sources (`FETCHED`):
//! - `ps2sdk` (`AFL-2.0`):
//!   * `common/include/dev9regs.h`: 16 16-bit registers at `0x1F80_1460..=0x1F80_147E`,
//!     `DEV9_R_POWER` (`0x1F80_146C`), `DEV9_R_REV` (`0x1F80_146E`, `0x20` CXD9566 PCMCIA vs
//!     `0x30` CXD9611 Expansion Bay).
//!   * `iop/dev9/dev9/src/ps2dev9.c`: `expbay_device_probe()` checks `(DEV9_R_1462 & 0x01) != 0`
//!     for "no device attached", and `pcmcia_device_probe()` checks `(DEV9_R_1462 & 0x03) != 0`
//!     for "no card inserted".
//!   * `iop/system/ssbusc/include/ssbusc.h`: `0x1F80_141C` is `SSBUSC_DEV_DEV9M` (device 11)
//!     timing/configuration register.
//! - `local/ps2tek/index.html` (L53, L3171): DEV9 expansion port overview.
//!
//! Hardware notes (`H-DEV9-01`, `H-DVE-01`):
//! - `SPD` (`0x1400_0000` EE / `0x1000_xxxx` IOP), `AIF` (`0x1800_0000`), and `0x1A00_0020..`
//!   remain strictly fail-fast until expansion HDD/Ethernet emulation is implemented.

/// CXD9566 PCMCIA controller revision (`SCPH-10000` / `ProtoKernel`, `ps2sdk` `dev9regs.h`).
pub const DEV9_REV_CXD9566_PCMCIA: u16 = 0x0022;

/// CXD9611 Expansion Bay controller revision (`FatDsp` / `SlimDragon`, `ps2sdk` `dev9regs.h`).
pub const DEV9_REV_CXD9611_EXPBAY: u16 = 0x0032;

/// `DEV9` expansion slot controller registers (`0x1F80_1460..=0x1F80_147F`).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct Dev9Controller {
    /// Hardware revision returned by read-only `0x1F80_146E` (`DEV9_R_REV`).
    pub rev: u16,
    /// 16 halfword register slots covering `0x1F80_1460..=0x1F80_147E`.
    regs: [u16; 16],
}

impl Default for Dev9Controller {
    fn default() -> Self {
        Self::new()
    }
}

impl Dev9Controller {
    /// Initialize `DEV9` with CXD9611 Expansion Bay revision and no device attached.
    #[inline]
    pub const fn new() -> Self {
        Self {
            rev: DEV9_REV_CXD9611_EXPBAY,
            regs: [0; 16],
        }
    }

    /// Select PCMCIA (`ProtoKernel`) vs Expansion Bay (`FatDsp`/`SlimDragon`) hardware revision.
    #[inline]
    pub fn set_proto_kernel(&mut self, is_proto: bool) {
        self.rev = if is_proto {
            DEV9_REV_CXD9566_PCMCIA
        } else {
            DEV9_REV_CXD9611_EXPBAY
        };
    }

    /// Read a 16-bit `DEV9` register at byte offset `offset` (`0x00..=0x1E`). Strictly pure `&self`.
    #[inline]
    pub const fn read16(&self, offset: u32) -> u16 {
        let idx = ((offset & 0x1E) >> 1) as usize;
        match idx {
            // `0x1F80_1462` (`DEV9_R_1462`): bits 0..=1 = 1 -> "no HDD / Network Adapter / PC Card".
            1 => self.regs[1] | 0x0003,
            // `0x1F80_146E` (`DEV9_R_REV`): read-only revision ID.
            7 => self.rev,
            _ => self.regs[idx],
        }
    }

    /// Read a 32-bit pair of adjacent `DEV9` halfwords. Strictly pure `&self`.
    #[inline]
    pub const fn read32(&self, offset: u32) -> u32 {
        let base = offset & 0x1C;
        let lo = self.read16(base) as u32;
        let hi = self.read16(base + 2) as u32;
        lo | (hi << 16)
    }

    /// Read an 8-bit byte from `DEV9` MMIO. Strictly pure `&self`.
    #[inline]
    pub const fn read8(&self, offset: u32) -> u8 {
        let hw = self.read16(offset & !1);
        let shift = (offset & 1) * 8;
        ((hw >> shift) & 0xFF) as u8
    }

    /// Write a 16-bit `DEV9` register at byte offset `offset` (`0x00..=0x1E`).
    #[inline]
    pub fn write16(&mut self, offset: u32, val: u16) {
        let idx = ((offset & 0x1E) >> 1) as usize;
        if idx == 7 {
            // `0x1F80_146E` (`DEV9_R_REV`) is read-only.
            return;
        }
        self.regs[idx] = val;
    }

    /// Write a 32-bit value to two adjacent `DEV9` halfwords.
    #[inline]
    pub fn write32(&mut self, offset: u32, val: u32) {
        let base = offset & 0x1C;
        self.write16(base, (val & 0xFFFF) as u16);
        self.write16(base + 2, (val >> 16) as u16);
    }

    /// Write an 8-bit byte into a `DEV9` halfword register.
    #[inline]
    pub fn write8(&mut self, offset: u32, val: u8) {
        let aligned = offset & 0x1E;
        let cur = self.read16(aligned);
        let shift = (offset & 1) * 8;
        let next = (cur & !(0xFFu16 << shift)) | (u16::from(val) << shift);
        self.write16(aligned, next);
    }
}

/// Launch-model `SCPH-10000` (`ProtoKernel`) DVE I2C Bridge (`0x1A00_0000..=0x1A00_001F`, `H-DVE-01`).
///
/// Accessed by the launch EE kernel during `# Initialize GS ...` (`0x1A00_0008 = 0x0003`) and
/// `dve_read_reg` / `dve_write_reg` (bracketing `SSBUSC_DEV_DEV9M` delay `0x1F80_141C = 0x001A_1055`,
/// driving `0x00` start/len, `0x02` I2C slave `0x42`/`0x43`, `0x06` W1C status polled until non-zero,
/// and `0x10`/`0x12` data bytes).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct EarlyDveI2c {
    /// `0x1A00_0000`: I2C transfer command/length (`bit 7 = start`, `bits 3:0 = byte count`).
    pub ctrl: u16,
    /// `0x1A00_0002`: I2C slave address (`0x42` = DVE write, `0x43` = DVE read).
    pub slave_addr: u16,
    /// `0x1A00_0006`: Status / completion flag (W1C; bit 0 set on transaction completion).
    pub status: u16,
    /// `0x1A00_0008`: Reset / control latch (`0x0003` written during `# Initialize GS ...`).
    pub reset_ctrl: u16,
    /// `0x1A00_0010`: I2C data byte 0 (register index on write, read result on read).
    pub data0: u16,
    /// `0x1A00_0012`: I2C data byte 1 (register payload on 2-byte write).
    pub data1: u16,
    /// Remaining 16-bit slots inside the 32-byte `0x1A00_0000..=0x1A00_001F` window.
    raw: [u16; 16],
    /// Selected DVE register index for subsequent I2C read/write transfers.
    dve_index: u8,
    /// 256-byte DVE register file so `dve_write_reg` -> `dve_read_reg` round-trips cleanly.
    dve_regs: [u8; 256],
}

impl Default for EarlyDveI2c {
    fn default() -> Self {
        Self::new()
    }
}

impl EarlyDveI2c {
    #[inline]
    pub const fn new() -> Self {
        Self {
            ctrl: 0,
            slave_addr: 0,
            status: 0,
            reset_ctrl: 0,
            data0: 0,
            data1: 0,
            raw: [0; 16],
            dve_index: 0,
            dve_regs: [0; 256],
        }
    }

    /// Read a 16-bit register within `0x1A00_0000..=0x1A00_001F`. Strictly pure `&self`.
    #[inline]
    pub const fn read16(&self, offset: u32) -> u16 {
        match offset & 0x1E {
            0x00 => self.ctrl,
            0x02 => self.slave_addr,
            0x06 => self.status,
            0x08 => self.reset_ctrl,
            0x10 => self.data0,
            0x12 => self.data1,
            off => self.raw[(off >> 1) as usize],
        }
    }

    /// Read a 32-bit pair from `0x1A00_0000..=0x1A00_001F`. Strictly pure `&self`.
    #[inline]
    pub const fn read32(&self, offset: u32) -> u32 {
        let base = offset & 0x1C;
        let lo = self.read16(base) as u32;
        let hi = self.read16(base + 2) as u32;
        lo | (hi << 16)
    }

    /// Read an 8-bit byte from `0x1A00_0000..=0x1A00_001F`. Strictly pure `&self`.
    #[inline]
    pub const fn read8(&self, offset: u32) -> u8 {
        let hw = self.read16(offset & !1);
        let shift = (offset & 1) * 8;
        ((hw >> shift) & 0xFF) as u8
    }

    /// Write a 16-bit register within `0x1A00_0000..=0x1A00_001F`.
    #[inline]
    pub fn write16(&mut self, offset: u32, val: u16) {
        let off = offset & 0x1E;
        self.raw[(off >> 1) as usize] = val;
        match off {
            0x00 => {
                self.ctrl = val;
                if (val & 0x0080) != 0 {
                    let count = val & 0x000F;
                    if (self.slave_addr & 1) == 0 {
                        // I2C master write (e.g., slave 0x42): byte 0 = index, optional byte 1 = value.
                        self.dve_index = (self.data0 & 0xFF) as u8;
                        if count >= 2 {
                            self.dve_regs[usize::from(self.dve_index)] = (self.data1 & 0xFF) as u8;
                        }
                    } else {
                        // I2C master read (e.g., slave 0x43): return addressed DVE register byte.
                        self.data0 = u16::from(self.dve_regs[usize::from(self.dve_index)]);
                    }
                    self.status |= 0x0001;
                }
            }
            0x02 => self.slave_addr = val,
            0x06 => self.status &= !val,
            0x08 => self.reset_ctrl = val,
            0x10 => self.data0 = val,
            0x12 => self.data1 = val,
            _ => {}
        }
    }

    /// Write a 32-bit pair into `0x1A00_0000..=0x1A00_001F`.
    #[inline]
    pub fn write32(&mut self, offset: u32, val: u32) {
        let base = offset & 0x1C;
        self.write16(base, (val & 0xFFFF) as u16);
        self.write16(base + 2, (val >> 16) as u16);
    }

    /// Write an 8-bit byte into `0x1A00_0000..=0x1A00_001F`.
    #[inline]
    pub fn write8(&mut self, offset: u32, val: u8) {
        let aligned = offset & 0x1E;
        let cur = self.read16(aligned);
        let shift = (offset & 1) * 8;
        let next = (cur & !(0xFFu16 << shift)) | (u16::from(val) << shift);
        self.write16(aligned, next);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dev9_reports_no_device_and_preserves_readonly_revision() {
        let mut dev9 = Dev9Controller::new();
        assert_eq!(dev9.read16(0x0E), DEV9_REV_CXD9611_EXPBAY);
        assert_eq!(dev9.read16(0x02) & 0x0003, 0x0003);

        // Revision is read-only; bits 0..=1 of 1462 stay set ("no device").
        dev9.write16(0x0E, 0xFFFF);
        assert_eq!(dev9.read16(0x0E), DEV9_REV_CXD9611_EXPBAY);
        dev9.write16(0x02, 0x0000);
        assert_eq!(dev9.read16(0x02) & 0x0003, 0x0003);

        // Reset pulse registers (1470/1472) round-trip cleanly.
        dev9.write16(0x12, 0x0001);
        dev9.write16(0x10, 0x0000);
        assert_eq!(dev9.read16(0x12), 0x0001);
        assert_eq!(dev9.read16(0x10), 0x0000);

        // ProtoKernel switches to CXD9566 PCMCIA revision.
        dev9.set_proto_kernel(true);
        assert_eq!(dev9.read16(0x0E), DEV9_REV_CXD9566_PCMCIA);
    }

    #[test]
    fn early_dve_i2c_handles_gs_init_write_and_reg_roundtrip() {
        let mut dve = EarlyDveI2c::new();
        dve.write16(0x08, 0x0003);
        assert_eq!(dve.read16(0x08), 0x0003);

        // Write DVE register 0x45 = 0xAB via 2-byte I2C transaction (slave 0x42).
        dve.write16(0x06, 0x0003); // clear status
        assert_eq!(dve.read16(0x06), 0);
        dve.write16(0x02, 0x0042);
        dve.write16(0x10, 0x0045);
        dve.write16(0x12, 0x00AB);
        dve.write16(0x00, 0x0082);
        assert_ne!(dve.read16(0x06), 0, "status poll must complete immediately");

        // Read back DVE register 0x45: select index via 0x42, then read via 0x43.
        dve.write16(0x06, 0x0003);
        dve.write16(0x02, 0x0042);
        dve.write16(0x10, 0x0045);
        dve.write16(0x00, 0x0081);
        assert_ne!(dve.read16(0x06), 0);

        dve.write16(0x06, 0x0003);
        dve.write16(0x02, 0x0043);
        dve.write16(0x00, 0x0081);
        assert_ne!(dve.read16(0x06), 0);
        assert_eq!(dve.read16(0x10) & 0xFF, 0xAB);
    }
}

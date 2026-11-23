//! Image Processing Unit (`IPU`) Core Control & Init Registers (`0x1000_2000..=0x1000_203F`).
//!
//! Primary clean-room sources (`FETCHED`):
//! - `local/ps2tek/index.html` (`#ipu`, lines 2935–3140):
//!   * `0x1000_2000` (`IPU_CMD`, 64-bit): Command issue (`[31:28]` opcode, `[27:0]` option) and
//!     result/busy read (`[31:0]` result, bit 63 = busy).
//!   * `0x1000_2010` (`IPU_CTRL`, 32-bit): `IFC[3:0]`, `OFC[7:4]`, `CBP[13:8]`, `ECD[14]`,
//!     `SCD[15]`, writable config `IDP[17:16]`, `AS[20]`, `IVF[21]`, `QST[22]`, `MP1[23]`
//!     (`0x00F3_0000`), `PCT[26:24]`, write-only `RST[30]` (resets FIFOs/state and raises
//!     `IntcFlags::IPU` if busy), `BUSY[31]`.
//!   * `0x1000_2020` (`IPU_BP`, 32-bit R/O): `BP[6:0] | (IFC[3:0] << 8) | (FP[1:0] << 16)`.
//!   * `0x1000_2030` (`IPU_TOP`, 64-bit R/O): next 32 bits of bitstream `[31:0]` + bit 63 busy
//!     when `< 32` bits are buffered in the input FIFO.
//! - `ps2sdk` (`AFL-2.0`, `common/include/ee_regs.h`): `A_EE_IPU_CMD..A_EE_IPU_TOP`.
//! - `Play!` (`BSD-2-Clause`, `Source/ee/IPU.cpp` lines 1–311): `BCLR`/`SETTH`/`RST`/`IPU_TOP`
//!   register semantics.
//!
//! Full MPEG-2 macroblock decoding commands (`BDEC`/`IDEC`/`VDEC`/`FDEC`/`SETIQ`/`SETVQ`/`CSC`/`PACK`)
//! and EE DMAC Ch 3/4 (`fromIPU`/`toIPU`) are deferred to Phase 3a Step 4 and remain strictly fail-fast.

/// Writable configuration bitmask in `IPU_CTRL` (`IDP[17:16]`, `AS[20]`, `IVF[21]`, `QST[22]`, `MP1[23]`;
/// `ps2tek` `#ipu` L2985–2991, `FETCHED`).
const IPU_CTRL_WRITABLE_MASK: u32 = 0x00F3_0000;

/// Result of writing to `IPU_CMD` (`0x1000_2000`).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum IpuCmdOutcome {
    /// Command executed cleanly (`BCLR` / `SETTH`).
    Completed,
    /// Deferred MPEG-2 decode command encountered; caller records fail-fast error.
    UnimplementedOpcode(u8),
}

/// Core control and initialization state of the Emotion Engine `IPU` (`0x1000_2000..=0x1000_203F`).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct IpuUnit {
    /// Writable config bits in `IPU_CTRL` (`IDP`, `AS`, `IVF`, `QST`, `MP1`).
    pub ctrl_config: u32,
    /// Input FIFO quadword count (`IFC`, `0..=8`).
    pub ifc: u8,
    /// Output FIFO quadword count (`OFC`, `0..=8`).
    pub ofc: u8,
    /// Coded Block Pattern (`CBP`, 6 bits).
    pub cbp: u8,
    /// Error Code Detected (`ECD`, bit 14 of `IPU_CTRL`).
    pub ecd: bool,
    /// Start Code Detected (`SCD`, bit 15 of `IPU_CTRL`).
    pub scd: bool,
    /// Picture Type (`PCT`, 3 bits).
    pub pct: u8,
    /// Bit pointer within the current 128-bit input quadword (`BP`, `0..=127`).
    pub bp: u8,
    /// Internal input FIFO buffer count (`FP`, `0..=2`).
    pub fp: u8,
    /// `SETTH` threshold 0 (`TH0`, 9 bits).
    pub th0: u16,
    /// `SETTH` threshold 1 (`TH1`, 9 bits).
    pub th1: u16,
    /// Last 32-bit `IPU_CMD` output result.
    pub cmd_result: u32,
    /// `IPU` command busy flag (`IPU_CTRL.31` & `IPU_CMD.63`).
    pub busy: bool,
    /// Next 32 bits staged for `IPU_TOP` (`0x1000_2030`).
    pub top_word: u32,
    /// Number of valid bits currently buffered in the input FIFO (`< 32` => `IPU_TOP.63 = 1`).
    pub in_fifo_bits: u32,
}

impl IpuUnit {
    #[inline]
    pub const fn new() -> Self {
        Self {
            ctrl_config: 0,
            ifc: 0,
            ofc: 0,
            cbp: 0,
            ecd: false,
            scd: false,
            pct: 0,
            bp: 0,
            fp: 0,
            th0: 0,
            th1: 0,
            cmd_result: 0,
            busy: false,
            top_word: 0,
            in_fifo_bits: 0,
        }
    }

    /// Read 64-bit `IPU_CMD` (`0x1000_2000`). Strictly pure `&self`.
    #[inline(always)]
    pub const fn read_cmd64(&self) -> u64 {
        (self.cmd_result as u64) | ((self.busy as u64) << 63)
    }

    /// Read 32-bit `IPU_CTRL` (`0x1000_2010`). Strictly pure `&self`.
    #[inline(always)]
    pub const fn read_ctrl(&self) -> u32 {
        (self.ifc as u32 & 0x0F)
            | (((self.ofc as u32) & 0x0F) << 4)
            | (((self.cbp as u32) & 0x3F) << 8)
            | ((self.ecd as u32) << 14)
            | ((self.scd as u32) << 15)
            | (self.ctrl_config & IPU_CTRL_WRITABLE_MASK)
            | (((self.pct as u32) & 0x07) << 24)
            | ((self.busy as u32) << 31)
    }

    /// Read 32-bit `IPU_BP` (`0x1000_2020`). Strictly pure `&self`.
    #[inline(always)]
    pub const fn read_bp(&self) -> u32 {
        (self.bp as u32 & 0x7F)
            | (((self.ifc as u32) & 0x0F) << 8)
            | (((self.fp as u32) & 0x03) << 16)
    }

    /// Read 64-bit `IPU_TOP` (`0x1000_2030`). Strictly pure `&self`.
    #[inline(always)]
    pub const fn read_top64(&self) -> u64 {
        let top_busy = self.in_fifo_bits < 32;
        (self.top_word as u64) | ((top_busy as u64) << 63)
    }

    /// Read a 32-bit register within `0x1000_2000..=0x1000_203F`. Strictly pure `&self`.
    #[inline]
    pub const fn read32(&self, paddr: u32) -> u32 {
        match paddr & 0x3C {
            0x00 => self.read_cmd64() as u32,
            0x04 => (self.read_cmd64() >> 32) as u32,
            0x10 => self.read_ctrl(),
            0x20 => self.read_bp(),
            0x30 => self.read_top64() as u32,
            0x34 => (self.read_top64() >> 32) as u32,
            _ => 0,
        }
    }

    /// Read a 64-bit register within `0x1000_2000..=0x1000_203F`. Strictly pure `&self`.
    #[inline]
    pub const fn read64(&self, paddr: u32) -> u64 {
        match paddr & 0x38 {
            0x00 => self.read_cmd64(),
            0x10 => self.read_ctrl() as u64,
            0x20 => self.read_bp() as u64,
            0x30 => self.read_top64(),
            _ => 0,
        }
    }

    /// Write `IPU_CTRL` (`0x1000_2010`).
    ///
    /// Returns `true` if `RST` (bit 30) interrupted an executing command and should assert
    /// EE `IntcFlags::IPU` (`ps2tek` `#ipu` L2995, `FETCHED`).
    #[inline]
    pub fn write_ctrl(&mut self, val: u32) -> bool {
        self.ctrl_config = val & IPU_CTRL_WRITABLE_MASK;
        if (val & (1 << 30)) != 0 {
            let was_busy = self.busy;
            self.ifc = 0;
            self.ofc = 0;
            self.cbp = 0;
            self.ecd = false;
            self.scd = false;
            self.bp = 0;
            self.fp = 0;
            self.th0 = 0;
            self.th1 = 0;
            self.busy = false;
            self.top_word = 0;
            self.in_fifo_bits = 0;
            return was_busy;
        }
        false
    }

    /// Write `IPU_CMD` (`0x1000_2000`, lower 32 bits carry `[31:28]` opcode and `[27:0]` option).
    #[inline]
    pub fn write_cmd(&mut self, val: u32) -> IpuCmdOutcome {
        let opcode = ((val >> 28) & 0x0F) as u8;
        let opt = val & 0x0FFF_FFFF;
        self.ecd = false;
        self.scd = false;
        match opcode {
            // `0x00` `BCLR`: Clear input FIFO and set bit pointer `BP = opt & 0x7F` (`ps2tek` L3026).
            0x00 => {
                self.ifc = 0;
                self.fp = 0;
                self.bp = (opt & 0x7F) as u8;
                self.in_fifo_bits = 0;
                self.top_word = 0;
                self.busy = false;
                IpuCmdOutcome::Completed
            }
            // `0x09` `SETTH`: Set `TH0[8:0]` and `TH1[24:16]` thresholds (`ps2tek` L3130).
            0x09 => {
                self.th0 = (opt & 0x1FF) as u16;
                self.th1 = ((opt >> 16) & 0x1FF) as u16;
                self.busy = false;
                IpuCmdOutcome::Completed
            }
            other => IpuCmdOutcome::UnimplementedOpcode(other),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ipu_ctrl_reset_bclr_setth_and_top_busy_semantics() {
        let mut ipu = IpuUnit::new();

        // Empty input FIFO reports `IPU_TOP` busy bit 63 = 1.
        assert_ne!(ipu.read_top64() & (1u64 << 63), 0);
        assert_eq!(ipu.read_ctrl(), 0);
        assert_eq!(ipu.read_bp(), 0);

        // `BCLR` (`0x00`) sets BP = opt & 0x7F and clears ECD/SCD.
        ipu.ecd = true;
        ipu.scd = true;
        assert_eq!(ipu.write_cmd(0x0000_0025), IpuCmdOutcome::Completed);
        assert_eq!(ipu.read_bp(), 0x25);
        assert_eq!(ipu.read_ctrl() & ((1 << 14) | (1 << 15)), 0);

        // `SETTH` (`0x09`) sets TH0 and TH1.
        assert_eq!(ipu.write_cmd(0x9012_0034), IpuCmdOutcome::Completed);
        assert_eq!(ipu.th0, 0x034);
        assert_eq!(ipu.th1, 0x012);

        // `IPU_CTRL` writable mask + `RST` (bit 30) resets BP/TH0/TH1 and raises IRQ iff busy.
        ipu.busy = true;
        assert!(ipu.write_ctrl((1 << 30) | 0x00F3_0000));
        assert!(!ipu.busy);
        assert_eq!(ipu.read_bp(), 0);
        assert_eq!(ipu.th0, 0);
        assert_eq!(ipu.th1, 0);
        assert_eq!(ipu.read_ctrl(), 0x00F3_0000);
        assert!(!ipu.write_ctrl(1 << 30));

        // Deferred MPEG-2 decode command (`BDEC` = `0x02`) reports explicit unimplemented opcode.
        assert_eq!(
            ipu.write_cmd(0x2000_0000),
            IpuCmdOutcome::UnimplementedOpcode(0x02)
        );
    }
}

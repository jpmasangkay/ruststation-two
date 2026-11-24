//! Image Processing Unit (`IPU`) Core Control, Init Tables, & Input FIFO (`0x1000_2000..=0x1000_203F`, `0x1000_7010`).
//!
//! Primary clean-room sources (`FETCHED`):
//! - `local/ps2tek/index.html` (`#iomaps` L136–137, `#ipu` L2935–3140):
//!   * `0x1000_2000` (`IPU_CMD`, 64-bit): Command issue (`[31:28]` opcode, `[27:0]` option) and
//!     result/busy read (`[31:0]` result, bit 63 = busy).
//!   * `0x1000_2010` (`IPU_CTRL`, 32-bit): `IFC[3:0]`, `OFC[7:4]`, `CBP[13:8]`, `ECD[14]`,
//!     `SCD[15]`, writable config `IDP[17:16]`, `AS[20]`, `IVF[21]`, `QST[22]`, `MP1[23]`
//!     (`0x00F3_0000`), `PCT[26:24]`, write-only `RST[30]` (resets FIFOs/state and raises
//!     `IntcFlags::IPU` if busy), `BUSY[31]`.
//!   * `0x1000_2020` (`IPU_BP`, 32-bit R/O): `BP[6:0] | (IFC[3:0] << 8) | (FP[1:0] << 16)`.
//!   * `0x1000_2030` (`IPU_TOP`, 64-bit R/O): next 32 bits of bitstream `[31:0]` + bit 63 busy
//!     when `< 32` bits are buffered in the input FIFO.
//!   * `0x1000_7010` (`IPU_in_FIFO`, 128-bit W): 8-QWC (`128`-byte) bitstream input FIFO.
//! - `ps2sdk` (`AFL-2.0`, `common/include/ee_regs.h`): `A_EE_IPU_CMD..A_EE_IPU_TOP`, `A_EE_IPU_in_FIFO`.
//! - `Play!` (`BSD-2-Clause`, `Source/ee/IPU.cpp` lines 1–311, `CSETIQCommand`, `CSETVQCommand`):
//!   `BCLR`/`SETTH`/`RST`/`IPU_TOP`, `0x05` `SETIQ` (`64` bytes into intra/non-intra matrix selected
//!   by bit 27 `IQM`), and `0x06` `SETVQ` (`16` × 16-bit = `32` bytes VQ CLUT; resolving `ps2tek`
//!   L3068's typo where `06h` is misprinted as `SETIQ`).
//!
//! Full MPEG-2 macroblock decoding commands (`IDEC`/`BDEC`/`VDEC`/`FDEC`/`CSC`/`PACK`)
//! and EE DMAC Ch 3/4 (`fromIPU`/`toIPU`) are deferred to Phase 3a Step 5 and remain strictly fail-fast.

use ps2_common::Reg128;

/// Capacity of the `IPU_in_FIFO` (`0x1000_7010`) in bytes (`8` quadwords = `128` bytes; `ps2tek` `#ipu` L2968).
pub const IPU_IN_FIFO_BYTES: usize = 128;

/// Writable configuration bitmask in `IPU_CTRL` (`IDP[17:16]`, `AS[20]`, `IVF[21]`, `QST[22]`, `MP1[23]`;
/// `ps2tek` `#ipu` L2985–2991, `FETCHED`).
const IPU_CTRL_WRITABLE_MASK: u32 = 0x00F3_0000;

/// Result of writing to `IPU_CMD` (`0x1000_2000`).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum IpuCmdOutcome {
    /// Command executed cleanly (`BCLR` / `SETIQ` / `SETVQ` / `SETTH`).
    Completed,
    /// Deferred MPEG-2 decode command encountered; caller records fail-fast error.
    UnimplementedOpcode(u8),
}

/// Core control, quantization/VQ tables, and input FIFO state of the EE `IPU` (`0x1000_2000..=0x1000_203F`, `0x1000_7010`).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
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
    /// 8-QWC (`128`-byte) bounded ring buffer backing `0x1000_7010` (`IPU_in_FIFO`).
    in_fifo: [u8; IPU_IN_FIFO_BYTES],
    in_fifo_head: u8,
    in_fifo_len: u8,
    /// Intra quantization matrix (`SETIQ` with `IQM == 0`, 64 bytes).
    pub intra_iq: [u8; 64],
    /// Non-intra quantization matrix (`SETIQ` with `IQM == 1`, 64 bytes).
    pub non_intra_iq: [u8; 64],
    /// Vector quantization 16-entry RGB16 CLUT (`SETVQ`, 32 bytes).
    pub vq_clut: [u16; 16],
}

impl Default for IpuUnit {
    fn default() -> Self {
        Self::new()
    }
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
            in_fifo: [0; IPU_IN_FIFO_BYTES],
            in_fifo_head: 0,
            in_fifo_len: 0,
            intra_iq: [0; 64],
            non_intra_iq: [0; 64],
            vq_clut: [0; 16],
        }
    }

    #[inline]
    fn clear_in_fifo(&mut self, new_bp: u8) {
        self.in_fifo_head = 0;
        self.in_fifo_len = 0;
        self.ifc = 0;
        self.fp = 0;
        self.bp = new_bp & 0x7F;
        self.in_fifo_bits = 0;
        self.top_word = 0;
    }

    #[inline]
    fn refresh_fifo_metrics(&mut self) {
        debug_assert!(usize::from(self.in_fifo_len) <= IPU_IN_FIFO_BYTES);
        let len = usize::from(self.in_fifo_len);
        self.ifc = len.div_ceil(16).min(8) as u8;
        self.in_fifo_bits = (len as u32)
            .saturating_mul(8)
            .saturating_sub(u32::from(self.bp & 7));
        if len >= 4 {
            let mut b = [0u8; 4];
            for (i, slot) in b.iter_mut().enumerate() {
                let idx = (usize::from(self.in_fifo_head) + i) % IPU_IN_FIFO_BYTES;
                *slot = self.in_fifo[idx];
            }
            self.top_word = u32::from_le_bytes(b);
        } else {
            self.top_word = 0;
        }
    }

    /// Push raw bytes into the 8-QWC (`128`-byte) `IPU_in_FIFO` (`0x1000_7010`).
    #[inline]
    pub fn push_in_fifo_bytes(&mut self, bytes: &[u8]) {
        let free = IPU_IN_FIFO_BYTES.saturating_sub(usize::from(self.in_fifo_len));
        let count = bytes.len().min(free);
        let mut tail =
            (usize::from(self.in_fifo_head) + usize::from(self.in_fifo_len)) % IPU_IN_FIFO_BYTES;
        for &b in &bytes[..count] {
            self.in_fifo[tail] = b;
            tail = (tail + 1) % IPU_IN_FIFO_BYTES;
        }
        self.in_fifo_len += count as u8;
        self.refresh_fifo_metrics();
    }

    /// Push one 128-bit quadword written to `0x1000_7010` (`IPU_in_FIFO`).
    #[inline]
    pub fn push_in_fifo_qwc(&mut self, qwc: Reg128) {
        let bytes = qwc.as_u128().to_le_bytes();
        self.push_in_fifo_bytes(&bytes);
    }

    /// Push a 64-bit doubleword written to `0x1000_7010` (`IPU_in_FIFO`).
    #[inline]
    pub fn push_in_fifo_u64(&mut self, val: u64) {
        self.push_in_fifo_bytes(&val.to_le_bytes());
    }

    /// Push a 32-bit word written to `0x1000_7010` (`IPU_in_FIFO`).
    #[inline]
    pub fn push_in_fifo_u32(&mut self, val: u32) {
        self.push_in_fifo_bytes(&val.to_le_bytes());
    }

    #[inline]
    fn pop_in_fifo_byte(&mut self) -> u8 {
        if self.in_fifo_len == 0 {
            return 0;
        }
        let b = self.in_fifo[usize::from(self.in_fifo_head)];
        self.in_fifo_head = ((usize::from(self.in_fifo_head) + 1) % IPU_IN_FIFO_BYTES) as u8;
        self.in_fifo_len -= 1;
        b
    }

    #[inline]
    fn advance_bits(&mut self, fb_bits: u8) {
        let total_bits = u16::from(self.bp & 7) + u16::from(fb_bits & 0x3F);
        let byte_skip = usize::from(total_bits / 8);
        for _ in 0..byte_skip {
            let _ = self.pop_in_fifo_byte();
        }
        self.bp = ((u16::from(self.bp & !7) + total_bits) & 0x7F) as u8;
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
            self.clear_in_fifo(0);
            self.ofc = 0;
            self.cbp = 0;
            self.ecd = false;
            self.scd = false;
            self.th0 = 0;
            self.th1 = 0;
            self.busy = false;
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
            // `0x00` `BCLR`: Clear input FIFO and set bit pointer `BP = opt & 0x7F` (`ps2tek` L3020).
            0x00 => {
                self.clear_in_fifo((opt & 0x7F) as u8);
                self.busy = false;
                IpuCmdOutcome::Completed
            }
            // `0x05` `SETIQ`: Load 64-byte Intra (`IQM=0`) or Non-Intra (`IQM=1`) quantization matrix
            // from `IPU_in_FIFO` (`ps2tek` L3061–3066 & `Play!` `CSETIQCommand`, `FETCHED`).
            0x05 => {
                self.advance_bits((opt & 0x3F) as u8);
                let is_non_intra = (opt & (1 << 27)) != 0;
                let mut table = [0u8; 64];
                for slot in &mut table {
                    *slot = self.pop_in_fifo_byte();
                }
                if is_non_intra {
                    self.non_intra_iq = table;
                } else {
                    self.intra_iq = table;
                }
                self.refresh_fifo_metrics();
                self.busy = false;
                IpuCmdOutcome::Completed
            }
            // `0x06` `SETVQ`: Load 16-entry RGB16 VQ CLUT (`32` bytes = `2` QWCs) from `IPU_in_FIFO`
            // (`Play!` `CSETVQCommand`, `FETCHED`; correcting `ps2tek` L3068 `SETIQ` header typo).
            0x06 => {
                let mut clut = [0u16; 16];
                for entry in &mut clut {
                    let lo = self.pop_in_fifo_byte();
                    let hi = self.pop_in_fifo_byte();
                    *entry = u16::from_le_bytes([lo, hi]);
                }
                self.vq_clut = clut;
                self.refresh_fifo_metrics();
                self.busy = false;
                IpuCmdOutcome::Completed
            }
            // `0x09` `SETTH`: Set `TH0[8:0]` and `TH1[24:16]` thresholds (`ps2tek` L3088).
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

    #[test]
    fn ipu_in_fifo_setiq_and_setvq_match_ee_kernel_init_sequence() {
        let mut ipu = IpuUnit::new();

        // Push 8 QWCs (128 B): first 64 B = 1..=64 (intra), next 64 B = 101..=164 (non-intra).
        for q in 0..8u8 {
            let mut bytes = [0u8; 16];
            for (i, slot) in bytes.iter_mut().enumerate() {
                *slot = if q < 4 {
                    q * 16 + (i as u8) + 1
                } else {
                    100 + (q - 4) * 16 + (i as u8) + 1
                };
            }
            ipu.push_in_fifo_qwc(Reg128::from_u128(u128::from_le_bytes(bytes)));
        }
        assert_eq!(ipu.ifc, 8);
        assert_eq!(ipu.read_top64() & (1u64 << 63), 0); // >= 32 bits available -> not busy
        assert_eq!(ipu.read_top64() as u32, 0x0403_0201);

        // SETIQ IQM=0 (0x5000_0000) consumes 4 QWCs (64 B), leaving IFC=4.
        assert_eq!(ipu.write_cmd(0x5000_0000), IpuCmdOutcome::Completed);
        assert_eq!(ipu.ifc, 4);
        assert_eq!(ipu.intra_iq[0], 1);
        assert_eq!(ipu.intra_iq[63], 64);

        // SETIQ IQM=1 (0x5800_0000) consumes the remaining 4 QWCs (64 B), leaving IFC=0.
        assert_eq!(ipu.write_cmd(0x5800_0000), IpuCmdOutcome::Completed);
        assert_eq!(ipu.ifc, 0);
        assert_eq!(ipu.non_intra_iq[0], 101);
        assert_eq!(ipu.non_intra_iq[63], 164);
        assert_ne!(ipu.read_top64() & (1u64 << 63), 0);

        // Push 2 QWCs (32 B = 16 u16 entries) and run SETVQ (0x6000_0000).
        let mut clut_bytes = [0u8; 32];
        for idx in 0..16usize {
            let val = 0x8000u16 | (idx as u16 * 0x0101);
            let le = val.to_le_bytes();
            clut_bytes[idx * 2] = le[0];
            clut_bytes[idx * 2 + 1] = le[1];
        }
        ipu.push_in_fifo_qwc(Reg128::from_u128(u128::from_le_bytes(
            clut_bytes[0..16].try_into().unwrap(),
        )));
        ipu.push_in_fifo_qwc(Reg128::from_u128(u128::from_le_bytes(
            clut_bytes[16..32].try_into().unwrap(),
        )));
        assert_eq!(ipu.ifc, 2);
        assert_eq!(ipu.write_cmd(0x6000_0000), IpuCmdOutcome::Completed);
        assert_eq!(ipu.ifc, 0);
        assert_eq!(ipu.vq_clut[0], 0x8000);
        assert_eq!(ipu.vq_clut[15], 0x8F0F);
    }
}

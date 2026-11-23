//! Sub-System Interface (`SIF`) memory-mapped registers (`0x1000_F200..=0x1000_F260` on EE,
//! `0x1D00_0000..=0x1D00_0060` on IOP) and bidirectional 32-word `SIF0`/`SIF1` FIFOs.
//!
//! Primary clean-room sources (`FETCHED`):
//! - `ps2tek` (`local/ps2tek/index.html` L4209–4290, `#sif`, `#sifregisters`, `#sifdma`):
//!   * `0x1000_F200` / `0x1D00_0000` (`SIF_MSCOM`): EE -> IOP communication word (EE R/W, IOP R).
//!   * `0x1000_F210` / `0x1D00_0010` (`SIF_SMCOM`): IOP -> EE communication word (EE R, IOP R/W).
//!   * `0x1000_F220` / `0x1D00_0020` (`SIF_MSFLG`): EE write sets bits (`|=`), IOP write clears bits (`&= !`).
//!   * `0x1000_F230` / `0x1D00_0030` (`SIF_SMFLG`): EE write clears bits (`&= !`), IOP write sets bits (`|=`).
//!   * `0x1000_F240` / `0x1D00_0040` (`SIF_CTRL`): control/handshake bits (`0x20` SIF0, `0x40` SIF1,
//!     `0x80` SIF2, `0x100` EE side flag, `0xF000_0002` baseline; `H-SIF-01`).
//!   * `0x1000_F260` / `0x1D00_0060` (`SIF_BD6`): boot/status register.
//! - `ps2sdk` (`AFL-2.0`, `common/include/sif_mmio_hwport.h`, `iop/system/sifman/src/sifman.c`):
//!   confirms `0xBD00_0000` IOP register map, `0x20`/`0x40`/`0x80` toggle/enable discipline on
//!   `controlreg`, and `unk60` (`SIF_BD6`) check during `SIFMAN._start`.

/// Fixed 32-word (128-byte = 8 QWC) hardware capacity of each SIF DMA FIFO (`SIF0` and `SIF1`).
pub const SIF_FIFO_WORDS: usize = 32;

/// Fixed-capacity allocation-free 32-bit word ring buffer for `SIF0` / `SIF1`.
#[derive(Clone, Debug, PartialEq, Eq)]
struct WordFifo32 {
    buf: [u32; SIF_FIFO_WORDS],
    head: usize,
    len: usize,
}

impl Default for WordFifo32 {
    fn default() -> Self {
        Self::new()
    }
}

impl WordFifo32 {
    const fn new() -> Self {
        Self {
            buf: [0; SIF_FIFO_WORDS],
            head: 0,
            len: 0,
        }
    }

    #[inline(always)]
    const fn len(&self) -> usize {
        self.len
    }

    #[inline(always)]
    const fn free(&self) -> usize {
        SIF_FIFO_WORDS - self.len
    }

    #[inline]
    fn push(&mut self, word: u32) -> bool {
        if self.len >= SIF_FIFO_WORDS {
            return false;
        }
        let tail = (self.head + self.len) & (SIF_FIFO_WORDS - 1);
        self.buf[tail] = word;
        self.len += 1;
        true
    }

    #[inline]
    fn pop(&mut self) -> Option<u32> {
        if self.len == 0 {
            return None;
        }
        let w = self.buf[self.head];
        self.head = (self.head + 1) & (SIF_FIFO_WORDS - 1);
        self.len -= 1;
        Some(w)
    }
}

/// Sub-System Interface (`SIF`) register file and bidirectional 32-word `SIF0`/`SIF1` FIFOs.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SifRegs {
    /// `0x1000_F200` / `0x1D00_0000` (`SIF_MSCOM`): EE -> IOP communication register.
    pub mscom: u32,
    /// `0x1000_F210` / `0x1D00_0010` (`SIF_SMCOM`): IOP -> EE communication register.
    pub smcom: u32,
    /// `0x1000_F220` / `0x1D00_0020` (`SIF_MSFLG`): EE -> IOP flags (`EE` sets, `IOP` clears).
    pub msflg: u32,
    /// `0x1000_F230` / `0x1D00_0030` (`SIF_SMFLG`): IOP -> EE flags (`IOP` sets, `EE` clears).
    pub smflg: u32,
    /// `0x1000_F240` / `0x1D00_0040` (`SIF_CTRL`): Control/handshake register (`H-SIF-01`).
    pub ctrl: u32,
    /// `0x1000_F260` / `0x1D00_0060` (`SIF_BD6`): Boot/status register.
    pub bd6: u32,
    /// 32-word `SIF0` FIFO (`IOP DMA Ch 9` -> `EE DMA Ch 5`).
    sif0_fifo: WordFifo32,
    /// 32-word `SIF1` FIFO (`EE DMA Ch 6` -> `IOP DMA Ch 10`).
    sif1_fifo: WordFifo32,
}

impl Default for SifRegs {
    fn default() -> Self {
        Self::new()
    }
}

impl SifRegs {
    /// Create a newly reset [`SifRegs`] register block and empty FIFOs.
    pub const fn new() -> Self {
        Self {
            mscom: 0,
            smcom: 0,
            msflg: 0,
            smflg: 0,
            ctrl: 0xF000_0002,
            bd6: 0,
            sif0_fifo: WordFifo32::new(),
            sif1_fifo: WordFifo32::new(),
        }
    }

    // -------------------------------------------------------------------------
    // SIF0 (IOP -> EE) and SIF1 (EE -> IOP) 32-word FIFO accessors
    // -------------------------------------------------------------------------

    #[inline(always)]
    pub const fn sif0_len(&self) -> usize {
        self.sif0_fifo.len()
    }

    #[inline(always)]
    pub const fn sif0_free(&self) -> usize {
        self.sif0_fifo.free()
    }

    #[inline]
    pub fn sif0_push_word(&mut self, word: u32) -> bool {
        self.sif0_fifo.push(word)
    }

    #[inline]
    pub fn sif0_pop_word(&mut self) -> Option<u32> {
        self.sif0_fifo.pop()
    }

    #[inline(always)]
    pub const fn sif1_len(&self) -> usize {
        self.sif1_fifo.len()
    }

    #[inline(always)]
    pub const fn sif1_free(&self) -> usize {
        self.sif1_fifo.free()
    }

    #[inline]
    pub fn sif1_push_word(&mut self, word: u32) -> bool {
        self.sif1_fifo.push(word)
    }

    #[inline]
    pub fn sif1_pop_word(&mut self) -> Option<u32> {
        self.sif1_fifo.pop()
    }

    // -------------------------------------------------------------------------
    // EE-side MMIO (`0x1000_F200..=0x1000_F260`)
    // -------------------------------------------------------------------------

    /// Read a 32-bit SIF register from the Emotion Engine side (`0x1000_F200..=0x1000_F260`).
    #[inline]
    pub fn read32_ee(&self, paddr: u32) -> u32 {
        match paddr {
            0x1000_F200 => self.mscom,
            0x1000_F210 => self.smcom,
            0x1000_F220 => self.msflg,
            0x1000_F230 => self.smflg,
            // EE sees bit 8 (`0x100`) set alongside baseline `0xF000_0002` (`ps2tek` L4254–4257).
            0x1000_F240 => (self.ctrl & 0x0FFF_FFFF) | 0xF000_0102,
            0x1000_F260 => self.bd6,
            _ => {
                tracing::trace!(
                    paddr = format_args!("0x{paddr:08X}"),
                    "Unhandled SIF read32_ee"
                );
                0
            }
        }
    }

    /// Write a 32-bit SIF register from the Emotion Engine side (`0x1000_F200..=0x1000_F260`).
    #[inline]
    pub fn write32_ee(&mut self, paddr: u32, val: u32) {
        match paddr {
            0x1000_F200 => self.mscom = val,
            0x1000_F210 => {
                // Read-only from EE (`ps2tek` `#sif`).
            }
            0x1000_F220 => self.msflg |= val,
            0x1000_F230 => self.smflg &= !val,
            0x1000_F240 => {
                // Handshake bits 5..=7 (`0x20` SIF0, `0x40` SIF1, `0x80` SIF2) toggle/clear cleanly (`H-SIF-01`).
                if (val & 0x100) == 0 {
                    self.ctrl &= !(val & 0xE0);
                } else {
                    self.ctrl |= val & 0xE0;
                }
            }
            0x1000_F260 => self.bd6 = val,
            _ => {
                tracing::trace!(
                    paddr = format_args!("0x{paddr:08X}"),
                    val = format_args!("0x{val:08X}"),
                    "Unhandled SIF write32_ee"
                );
            }
        }
    }

    // -------------------------------------------------------------------------
    // IOP-side MMIO (`0x1D00_0000..=0x1D00_0060`)
    // -------------------------------------------------------------------------

    /// Read a 32-bit SIF register from the IOP side (`0x1D00_0000..=0x1D00_0060`).
    #[inline]
    pub fn read32_iop(&self, paddr: u32) -> u32 {
        match paddr & 0xFF {
            0x00 => self.mscom,
            0x10 => self.smcom,
            0x20 => self.msflg,
            0x30 => self.smflg,
            // IOP sees bit 8 (`0x100`) cleared (`ps2tek` L4256).
            0x40 => (self.ctrl & 0x0FFF_FEFF) | 0xF000_0002,
            0x60 => self.bd6,
            _ => {
                tracing::trace!(
                    paddr = format_args!("0x{paddr:08X}"),
                    "Unhandled SIF read32_iop"
                );
                0
            }
        }
    }

    /// Write a 32-bit SIF register from the IOP side (`0x1D00_0000..=0x1D00_0060`).
    #[inline]
    pub fn write32_iop(&mut self, paddr: u32, val: u32) {
        match paddr & 0xFF {
            0x00 => {
                // `MSCOM` is read-only from IOP (`ps2tek` L4230).
            }
            0x10 => self.smcom = val,
            0x20 => self.msflg &= !val,
            0x30 => self.smflg |= val,
            0x40 => {
                // `ps2sdk` `sifman.c` L182, 215, 273: IOP writes `0x20`/`0x40`/`0x80` only when clear
                // to toggle/set SIF0/SIF1/SIF2 handshake flags (`H-SIF-01`).
                self.ctrl ^= val & 0xE0;
            }
            0x60 => self.bd6 = val,
            _ => {
                tracing::trace!(
                    paddr = format_args!("0x{paddr:08X}"),
                    val = format_args!("0x{val:08X}"),
                    "Unhandled SIF write32_iop"
                );
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sif_ee_and_iop_register_read_write_semantics() {
        let mut sif = SifRegs::new();

        // MSCOM is read/write on EE, read-only on IOP.
        sif.write32_ee(0x1000_F200, 0x0012_3450);
        sif.write32_iop(0x1D00_0000, 0xBAD0_0000);
        assert_eq!(sif.read32_ee(0x1000_F200), 0x0012_3450);
        assert_eq!(sif.read32_iop(0x1D00_0000), 0x0012_3450);

        // SMCOM is read/write on IOP, read-only on EE.
        sif.write32_iop(0x1D00_0010, 0x0008_0000);
        sif.write32_ee(0x1000_F210, 0xDEAD_BEEF);
        assert_eq!(sif.read32_ee(0x1000_F210), 0x0008_0000);
        assert_eq!(sif.read32_iop(0x1D00_0010), 0x0008_0000);

        // MSFLG: EE sets bits, IOP clears bits.
        sif.write32_ee(0x1000_F220, 0x0001_0000);
        sif.write32_ee(0x1000_F220, 0x0002_0000);
        assert_eq!(sif.read32_iop(0x1D00_0020), 0x0003_0000);
        sif.write32_iop(0x1D00_0020, 0x0001_0000);
        assert_eq!(sif.read32_ee(0x1000_F220), 0x0002_0000);

        // SMFLG: IOP sets bits, EE clears bits.
        sif.write32_iop(0x1D00_0030, 0x0003_0000);
        assert_eq!(sif.read32_ee(0x1000_F230), 0x0003_0000);
        sif.write32_ee(0x1000_F230, 0x0001_0000);
        assert_eq!(sif.read32_iop(0x1D00_0030), 0x0002_0000);

        // SIF_CTRL: bit 8 differs between EE and IOP; IOP toggles 0x20/0x40.
        assert_ne!(sif.read32_ee(0x1000_F240) & 0x100, 0);
        assert_eq!(sif.read32_iop(0x1D00_0040) & 0x100, 0);
        sif.write32_iop(0x1D00_0040, 0x40);
        assert_ne!(sif.read32_iop(0x1D00_0040) & 0x40, 0);
        sif.write32_iop(0x1D00_0040, 0x20);
        assert_eq!(sif.read32_iop(0x1D00_0040) & 0x60, 0x60);
    }

    #[test]
    fn sif_fifos_respect_32_word_capacity() {
        let mut sif = SifRegs::new();
        for i in 0..SIF_FIFO_WORDS as u32 {
            assert!(sif.sif0_push_word(i));
            assert!(sif.sif1_push_word(i + 100));
        }
        assert!(!sif.sif0_push_word(999));
        assert!(!sif.sif1_push_word(999));
        assert_eq!(sif.sif0_free(), 0);
        assert_eq!(sif.sif1_free(), 0);
        for i in 0..SIF_FIFO_WORDS as u32 {
            assert_eq!(sif.sif0_pop_word(), Some(i));
            assert_eq!(sif.sif1_pop_word(), Some(i + 100));
        }
        assert_eq!(sif.sif0_pop_word(), None);
        assert_eq!(sif.sif1_pop_word(), None);
    }
}

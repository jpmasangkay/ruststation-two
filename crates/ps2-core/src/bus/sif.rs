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

use std::collections::VecDeque;
use std::fmt;
use std::io;

/// Fixed 32-word (128-byte = 8 QWC) hardware capacity of each SIF DMA FIFO (`SIF0` and `SIF1`).
pub const SIF_FIFO_WORDS: usize = 32;

/// Maximum chronological entries retained in the opt-in `SIF` ring-tail trace (`--trace-sif`).
pub const MAX_SIF_TRACE_ENTRIES: usize = 4_096;

/// Number of preceding trace events snapshotted before the first anomalous IOP `SIF1` `ReadTag`.
pub const SIF_ANOMALY_PRE_CONTEXT: usize = 64;

/// Number of following trace events captured after the first anomalous IOP `SIF1` `ReadTag`.
pub const SIF_ANOMALY_POST_CONTEXT: usize = 32;

/// Upper bound on valid IOP `SIF1` word count (`2 MiB` IOP RAM = `524,288` 32-bit words).
pub const MAX_VALID_IOP_SIF1_WORDS: u32 = 524_288;

/// Exclusive upper bound of canonical 2 MiB IOP RAM physical addresses (`0x0020_0000`).
pub const IOP_RAM_VALID_ADDR_LIMIT: u32 = 0x0020_0000;

/// Hard fail-fast diagnostic error raised when IOP `DMA Ch 10` (`SIF1`) decodes a `ReadTag`
/// whose word count exceeds the entire 2 MiB IOP RAM ([`MAX_VALID_IOP_SIF1_WORDS`] = `524,288`).
///
/// Halts `Ch 10` immediately before touching IOP RAM so a `SIF1` stream desync cannot silently
/// corrupt IOP memory.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct InvalidIopSif1TagError {
    pub ee_cycle: u64,
    pub w0: u32,
    pub w1: u32,
    pub w2: u32,
    pub w3: u32,
    pub raw_madr: u32,
    pub words: u32,
}

/// Structured diagnostic latched when IOP `DMA Ch 10` (`SIF1`) decodes a `ReadTag` with an
/// unaligned (`(addr & 3) != 0`) or mirrored/out-of-2-MiB (`addr >= 0x0020_0000`) destination
/// address while `words <= MAX_VALID_IOP_SIF1_WORDS`.
///
/// Hardware `& 0x001F_FFFC` masking is applied while preserving the total count and first
/// occurrence details for both `--trace-sif` and `--dump-hw-state`.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct IopSif1AddrDiagnostic {
    pub count: u64,
    pub first_ee_cycle: u64,
    pub first_w0: u32,
    pub first_w1: u32,
    pub first_w2: u32,
    pub first_w3: u32,
    pub first_raw_madr: u32,
    pub first_masked_madr: u32,
    pub first_words: u32,
}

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

/// CPU side originating a `SIF` register write.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum SifSide {
    Ee,
    Iop,
}

/// Single chronological event recorded by opt-in [`SifTraceLog`] (`--trace-sif`).
///
/// Strictly records register values, DMA tag metadata, and FIFO fill counts (never payload bytes).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum SifTraceKind {
    /// EE read of `D6_CHCR` (`0x1000_C400`); consecutive identical reads coalesce via `repeat_count`.
    EeD6ChcrRead {
        val: u32,
        qwc: u32,
        tadr: u32,
        sif1_fifo: u8,
        repeat_count: u32,
    },
    /// EE write to `D6` (`SIF1`, `0x1000_C400..=0x1000_C430`).
    EeD6RegWrite {
        offset: u8,
        val: u32,
        chcr: u32,
        madr: u32,
        qwc: u32,
        tadr: u32,
        sif1_fifo: u8,
    },
    /// EE `D6` (`SIF1`) Source Chain DMAtag decoded during `step_sif1_channel`.
    EeD6ChainTag {
        tadr: u32,
        tag_id: u8,
        qwc: u16,
        madr: u32,
        next_tadr: u32,
        tte: bool,
        tag_irq: bool,
        end_chain: bool,
        tte_lo: u32,
        tte_hi: u32,
        sif1_fifo: u8,
    },
    /// EE `D6` (`SIF1`) pushed 2-word `TTE` tag metadata (`[lo, hi, 0, 0]`) into `sif1_fifo`.
    EeD6PushTte {
        lo: u32,
        hi: u32,
        sif1_fifo_after: u8,
    },
    /// EE `D6` (`SIF1`) channel completed (`CHCR.STR` cleared to `0`).
    EeD6Complete {
        madr: u32,
        tadr: u32,
        chcr: u32,
        sif1_fifo: u8,
    },
    /// IOP write to `DMA Ch 10` (`SIF1`, `0x1F80_1530..=0x1F80_153C`) or aux `0x1F80_1564`.
    IopCh10RegWrite {
        paddr: u32,
        val: u32,
        madr: u32,
        bcr: u32,
        chcr: u32,
        tadr: u32,
        sif1_fifo: u8,
        prev_phase: u8,
        prev_words_left: u32,
        prev_pad_left: u8,
    },
    /// IOP `Ch 10` (`SIF1`) popped a 4-word tag in `IopSifDmaPhase::ReadTag`.
    IopSif1ReadTag {
        w0: u32,
        w1: u32,
        w2: u32,
        w3: u32,
        madr: u32,
        words_left: u32,
        pad_left: u8,
        tag_irq: bool,
        tag_end: bool,
        sif1_fifo_before: u8,
        sif1_fifo_after: u8,
        anomalous: bool,
    },
    /// IOP `Ch 10` (`SIF1`) finished a tag (`words_left == 0 && pad_left == 0`).
    IopSif1TagDone {
        madr: u32,
        tag_irq: bool,
        tag_end: bool,
        chcr_after: u32,
        sif1_fifo: u8,
    },
    /// Write to `SIF` mailbox/flag/control registers (`MSCOM`/`SMCOM`/`MSFLG`/`SMFLG`/`CTRL`).
    SifRegWrite {
        side: SifSide,
        offset: u8,
        val: u32,
        mscom: u32,
        smcom: u32,
        msflg: u32,
        smflg: u32,
        ctrl: u32,
        sif1_fifo: u8,
    },
}

/// Timestamped, monotonically sequenced entry in [`SifTraceLog`].
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct SifTraceEvent {
    pub seq: u64,
    pub ee_cycle: u64,
    pub kind: SifTraceKind,
}

fn ee_d6_reg_name(offset: u8) -> &'static str {
    match offset {
        0x00 => "CHCR",
        0x10 => "MADR",
        0x20 => "QWC",
        0x30 => "TADR",
        0x40 => "ASR0",
        0x50 => "ASR1",
        0x80 => "SADR",
        _ => "REG",
    }
}

fn iop_ch10_reg_name(paddr: u32) -> &'static str {
    if paddr == 0x1F80_1564 {
        return "AUX_A";
    }
    match paddr & 0xF {
        0x0 => "MADR",
        0x4 => "BCR",
        0x8 => "CHCR",
        0xC => "TADR",
        _ => "REG",
    }
}

fn sif_reg_name(offset: u8) -> &'static str {
    match offset {
        0x00 => "MSCOM",
        0x10 => "SMCOM",
        0x20 => "MSFLG",
        0x30 => "SMFLG",
        0x40 => "CTRL",
        0x60 => "BD6",
        _ => "REG",
    }
}

fn iop_phase_name(phase: u8) -> &'static str {
    match phase {
        0 => "Idle",
        1 => "ReadTag",
        2 => "TransferData",
        _ => "Unknown",
    }
}

impl fmt::Display for SifTraceEvent {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "#{:<8} [{:>12}] ", self.seq, self.ee_cycle)?;
        match self.kind {
            SifTraceKind::EeD6ChcrRead {
                val,
                qwc,
                tadr,
                sif1_fifo,
                repeat_count,
            } => {
                if repeat_count > 1 {
                    write!(
                        f,
                        "EE_D6_R CHCR=0x{val:08X} (qwc=0x{qwc:04X} tadr=0x{tadr:08X} sif1={sif1_fifo}w x{repeat_count})"
                    )
                } else {
                    write!(
                        f,
                        "EE_D6_R CHCR=0x{val:08X} (qwc=0x{qwc:04X} tadr=0x{tadr:08X} sif1={sif1_fifo}w)"
                    )
                }
            }
            SifTraceKind::EeD6RegWrite {
                offset,
                val,
                chcr,
                madr,
                qwc,
                tadr,
                sif1_fifo,
            } => write!(
                f,
                "EE_D6_W {:<4}=0x{val:08X} (chcr=0x{chcr:08X} madr=0x{madr:08X} qwc=0x{qwc:04X} tadr=0x{tadr:08X} sif1={sif1_fifo}w)",
                ee_d6_reg_name(offset)
            ),
            SifTraceKind::EeD6ChainTag {
                tadr,
                tag_id,
                qwc,
                madr,
                next_tadr,
                tte,
                tag_irq,
                end_chain,
                tte_lo,
                tte_hi,
                sif1_fifo,
            } => write!(
                f,
                "EE_D6_TAG tadr=0x{tadr:08X} id={tag_id} qwc={qwc} madr=0x{madr:08X} next=0x{next_tadr:08X} tte={tte} irq={tag_irq} end={end_chain} tte64=[0x{tte_lo:08X},0x{tte_hi:08X}] sif1={sif1_fifo}w"
            ),
            SifTraceKind::EeD6PushTte {
                lo,
                hi,
                sif1_fifo_after,
            } => write!(
                f,
                "EE_D6_TTE [0x{lo:08X}, 0x{hi:08X}, 0, 0] sif1={sif1_fifo_after}w"
            ),
            SifTraceKind::EeD6Complete {
                madr,
                tadr,
                chcr,
                sif1_fifo,
            } => write!(
                f,
                "EE_D6_DONE madr=0x{madr:08X} tadr=0x{tadr:08X} chcr=0x{chcr:08X} sif1={sif1_fifo}w"
            ),
            SifTraceKind::IopCh10RegWrite {
                paddr,
                val,
                madr,
                bcr,
                chcr,
                tadr,
                sif1_fifo,
                prev_phase,
                prev_words_left,
                prev_pad_left,
            } => write!(
                f,
                "IOP_CH10_W {:<5}=0x{val:08X} (madr=0x{madr:08X} bcr=0x{bcr:08X} chcr=0x{chcr:08X} tadr=0x{tadr:08X} sif1={sif1_fifo}w prev={}[w={prev_words_left},p={prev_pad_left}])",
                iop_ch10_reg_name(paddr),
                iop_phase_name(prev_phase)
            ),
            SifTraceKind::IopSif1ReadTag {
                w0,
                w1,
                w2,
                w3,
                madr,
                words_left,
                pad_left,
                tag_irq,
                tag_end,
                sif1_fifo_before,
                sif1_fifo_after,
                anomalous,
            } => {
                let flag = if anomalous { " [ANOMALOUS]" } else { "" };
                write!(
                    f,
                    "IOP_SIF1_TAG w=[0x{w0:08X},0x{w1:08X},0x{w2:08X},0x{w3:08X}] -> madr=0x{madr:08X} words={words_left} pad={pad_left} irq={tag_irq} end={tag_end} sif1={sif1_fifo_before}w->{sif1_fifo_after}w{flag}"
                )
            }
            SifTraceKind::IopSif1TagDone {
                madr,
                tag_irq,
                tag_end,
                chcr_after,
                sif1_fifo,
            } => write!(
                f,
                "IOP_SIF1_DONE madr=0x{madr:08X} irq={tag_irq} end={tag_end} chcr=0x{chcr_after:08X} sif1={sif1_fifo}w"
            ),
            SifTraceKind::SifRegWrite {
                side,
                offset,
                val,
                mscom,
                smcom,
                msflg,
                smflg,
                ctrl,
                sif1_fifo,
            } => {
                let tag = match side {
                    SifSide::Ee => "EE",
                    SifSide::Iop => "IOP",
                };
                write!(
                    f,
                    "SIF_{tag}_W {:<5}=0x{val:08X} (mscom=0x{mscom:08X} smcom=0x{smcom:08X} msflg=0x{msflg:08X} smflg=0x{smflg:08X} ctrl=0x{ctrl:08X} sif1={sif1_fifo}w)",
                    sif_reg_name(offset)
                )
            }
        }
    }
}

/// Latched first anomalous IOP `SIF1` `ReadTag` (`(madr & 3) != 0 || words > 524_288`) together
/// with its surrounding pre/post context window so a busy ring tail cannot evict the origin.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FirstSifAnomaly {
    pub trigger: SifTraceEvent,
    pub pre_context: Vec<SifTraceEvent>,
    pub post_context: Vec<SifTraceEvent>,
}

/// Exact `SIF1` (`EE D6 -> sif1_fifo -> IOP Ch 10`) word conservation & per-transfer accounting.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct Sif1ConservationStats {
    pub ee_d6_qwc_sent: u64,
    pub ee_d6_tte_qwc_sent: u64,
    pub ee_d6_dropped_qwc: u64,
    pub iop_tag_words_popped: u64,
    pub iop_data_words_consumed: u64,
    pub iop_pad_words_consumed: u64,
    pub sif1_fifo_in_flight: u64,
    pub iop_transfers_completed: u64,
    pub per_transfer_violations: u64,
    pub fifo_conservation_violations: u64,
}

impl Sif1ConservationStats {
    /// Total 32-bit words pushed by EE `D6` into `sif1_fifo`.
    #[inline(always)]
    pub const fn ee_words_sent(&self) -> u64 {
        self.ee_d6_qwc_sent
            .saturating_add(self.ee_d6_tte_qwc_sent)
            .saturating_mul(4)
    }

    /// Total 32-bit words accounted for on the IOP consumer side plus live `sif1_fifo` occupancy.
    #[inline(always)]
    pub const fn iop_plus_fifo_words(&self) -> u64 {
        self.iop_tag_words_popped
            .saturating_add(self.iop_data_words_consumed)
            .saturating_add(self.iop_pad_words_consumed)
            .saturating_add(self.sif1_fifo_in_flight)
    }

    /// Return `true` if exact global `SIF1` word conservation holds right now.
    #[inline(always)]
    pub const fn fifo_balanced(&self) -> bool {
        self.ee_words_sent() == self.iop_plus_fifo_words()
    }

    /// Total conservation + per-transfer accounting violations observed.
    #[inline(always)]
    pub const fn total_violations(&self) -> u64 {
        self.per_transfer_violations
            .saturating_add(self.fifo_conservation_violations)
            .saturating_add(if self.fifo_balanced() { 0 } else { 1 })
    }
}

/// Summary statistics returned after flushing [`SifTraceLog`].
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct SifTraceSummary {
    pub total_events: u64,
    pub tail_retained: usize,
    pub tail_dropped: u64,
    pub first_anomaly_seq: Option<u64>,
    pub first_anomaly_cycle: Option<u64>,
    pub conservation: Sif1ConservationStats,
    pub violations: u64,
}

/// Bounded ring-tail chronological trace log for `SIF` / `EE D6` / `IOP Ch 10` (opt-in only).
///
/// Retains the most recent [`MAX_SIF_TRACE_ENTRIES`] (`4,096`) entries in chronological order
/// while permanently latching the first anomalous IOP `SIF1` `ReadTag` plus its preceding
/// [`SIF_ANOMALY_PRE_CONTEXT`] (`64`) and following [`SIF_ANOMALY_POST_CONTEXT`] (`32`) events.
#[derive(Clone, Debug, Default)]
pub struct SifTraceLog {
    events: VecDeque<SifTraceEvent>,
    next_seq: u64,
    dropped: u64,
    first_anomaly: Option<FirstSifAnomaly>,
    conservation: Sif1ConservationStats,
    /// Remaining declared QWCs of the active EE `D6` chain tag (detects silently dropped QWCs).
    ee_active_tag_qwc_remaining: u32,
    /// Active IOP `SIF1` transfer accounting (`Some((expected_data, expected_pad, consumed_data, consumed_pad))`).
    iop_active_transfer: Option<(u32, u8, u32, u8)>,
}

impl SifTraceLog {
    /// Construct a new empty bounded `SIF` trace log.
    pub fn new() -> Self {
        Self {
            events: VecDeque::with_capacity(MAX_SIF_TRACE_ENTRIES.min(256)),
            next_seq: 1,
            dropped: 0,
            first_anomaly: None,
            conservation: Sif1ConservationStats::default(),
            ee_active_tag_qwc_remaining: 0,
            iop_active_transfer: None,
        }
    }

    /// Return `true` if a decoded IOP `SIF1` `ReadTag` is anomalous (unaligned `madr`,
    /// out-of-2-MiB `madr >= 0x0020_0000`, or `words > MAX_VALID_IOP_SIF1_WORDS`).
    #[inline(always)]
    pub const fn is_anomalous_read_tag(madr: u32, words: u32) -> bool {
        (madr & 3) != 0 || madr >= IOP_RAM_VALID_ADDR_LIMIT || words > MAX_VALID_IOP_SIF1_WORDS
    }

    /// Account for one EE `D6` data QWC (`4` words) pushed into `sif1_fifo` (no ring entry).
    #[inline]
    pub fn account_ee_d6_qwc_sent(&mut self) {
        self.conservation.ee_d6_qwc_sent = self.conservation.ee_d6_qwc_sent.saturating_add(1);
        if self.ee_active_tag_qwc_remaining > 0 {
            self.ee_active_tag_qwc_remaining -= 1;
        }
    }

    /// Account for one EE `D6` `TTE` quadword (`[lo, hi, 0, 0]`, `4` words) pushed into `sif1_fifo`.
    #[inline]
    pub fn account_ee_d6_tte_sent(&mut self) {
        self.conservation.ee_d6_tte_qwc_sent =
            self.conservation.ee_d6_tte_qwc_sent.saturating_add(1);
    }

    /// Account for `data_words` + `pad_words` popped by IOP `Ch 10` (`SIF1`) in `TransferData`.
    #[inline]
    pub fn account_iop_sif1_words_consumed(&mut self, data_words: u32, pad_words: u8) {
        self.conservation.iop_data_words_consumed = self
            .conservation
            .iop_data_words_consumed
            .saturating_add(u64::from(data_words));
        self.conservation.iop_pad_words_consumed = self
            .conservation
            .iop_pad_words_consumed
            .saturating_add(u64::from(pad_words));
        if let Some((_, _, ref mut c_data, ref mut c_pad)) = self.iop_active_transfer {
            *c_data = c_data.saturating_add(data_words);
            *c_pad = c_pad.saturating_add(pad_words);
        } else if data_words > 0 || pad_words > 0 {
            self.conservation.per_transfer_violations =
                self.conservation.per_transfer_violations.saturating_add(1);
        }
    }

    /// Record a coalesced EE `D6_CHCR` (`0x1000_C400`) read (polling loops coalesce into 1 slot).
    pub fn record_ee_d6_chcr_read(
        &mut self,
        ee_cycle: u64,
        val: u32,
        qwc: u32,
        tadr: u32,
        sif1_fifo: u8,
    ) {
        if let Some(last) = self.events.back_mut() {
            if let SifTraceKind::EeD6ChcrRead {
                val: prev_val,
                qwc: prev_qwc,
                tadr: prev_tadr,
                sif1_fifo: prev_fifo,
                ref mut repeat_count,
            } = last.kind
            {
                if prev_val == val && prev_qwc == qwc && prev_tadr == tadr && prev_fifo == sif1_fifo
                {
                    *repeat_count = repeat_count.saturating_add(1);
                    return;
                }
            }
        }
        self.record(
            ee_cycle,
            SifTraceKind::EeD6ChcrRead {
                val,
                qwc,
                tadr,
                sif1_fifo,
                repeat_count: 1,
            },
        );
    }

    /// Record one event with a monotonic sequence number, latching the first anomalous
    /// `IopSif1ReadTag` and its pre/post context window and updating conservation accounting.
    pub fn record(&mut self, ee_cycle: u64, kind: SifTraceKind) {
        match kind {
            SifTraceKind::EeD6RegWrite { offset, qwc, .. } => {
                // Explicit EE CPU write to `D6_QWC` (`0x1000_C420`, e.g. `SifSetDma` rewriting
                // a paused mid-`REFE` tag into a `REF` for the remaining QWCs and resetting
                // `D6_QWC = 0` + `D6_TADR -= 16`) intentionally replaces the remaining tag QWC.
                if offset == 0x20 {
                    self.ee_active_tag_qwc_remaining = qwc;
                }
            }
            SifTraceKind::EeD6ChainTag { qwc, .. } => {
                if self.ee_active_tag_qwc_remaining > 0 {
                    self.conservation.ee_d6_dropped_qwc = self
                        .conservation
                        .ee_d6_dropped_qwc
                        .saturating_add(u64::from(self.ee_active_tag_qwc_remaining));
                    self.conservation.per_transfer_violations =
                        self.conservation.per_transfer_violations.saturating_add(1);
                }
                self.ee_active_tag_qwc_remaining = u32::from(qwc);
            }
            SifTraceKind::EeD6Complete { sif1_fifo, .. } => {
                if self.ee_active_tag_qwc_remaining > 0 {
                    self.conservation.ee_d6_dropped_qwc = self
                        .conservation
                        .ee_d6_dropped_qwc
                        .saturating_add(u64::from(self.ee_active_tag_qwc_remaining));
                    self.conservation.per_transfer_violations =
                        self.conservation.per_transfer_violations.saturating_add(1);
                    self.ee_active_tag_qwc_remaining = 0;
                }
                self.conservation.sif1_fifo_in_flight = u64::from(sif1_fifo);
                if !self.conservation.fifo_balanced() {
                    self.conservation.fifo_conservation_violations = self
                        .conservation
                        .fifo_conservation_violations
                        .saturating_add(1);
                }
            }
            SifTraceKind::IopSif1ReadTag {
                words_left,
                pad_left,
                sif1_fifo_after,
                ..
            } => {
                if self.iop_active_transfer.is_some() {
                    self.conservation.per_transfer_violations =
                        self.conservation.per_transfer_violations.saturating_add(1);
                }
                self.conservation.iop_tag_words_popped =
                    self.conservation.iop_tag_words_popped.saturating_add(4);
                if words_left > MAX_VALID_IOP_SIF1_WORDS {
                    // Fail-fast guard halts `ch10` immediately before entering `TransferData`.
                    self.iop_active_transfer = None;
                    self.conservation.per_transfer_violations =
                        self.conservation.per_transfer_violations.saturating_add(1);
                } else {
                    self.iop_active_transfer = Some((words_left, pad_left, 0, 0));
                }
                self.conservation.sif1_fifo_in_flight = u64::from(sif1_fifo_after);
                if !self.conservation.fifo_balanced() {
                    self.conservation.fifo_conservation_violations = self
                        .conservation
                        .fifo_conservation_violations
                        .saturating_add(1);
                }
            }
            SifTraceKind::IopSif1TagDone { sif1_fifo, .. } => {
                if let Some((exp_d, exp_p, got_d, got_p)) = self.iop_active_transfer.take() {
                    let aligned_total = (4u64
                        .saturating_add(u64::from(exp_d))
                        .saturating_add(u64::from(exp_p)))
                        & 3
                        == 0;
                    if got_d != exp_d || got_p != exp_p || !aligned_total {
                        self.conservation.per_transfer_violations =
                            self.conservation.per_transfer_violations.saturating_add(1);
                    }
                    self.conservation.iop_transfers_completed =
                        self.conservation.iop_transfers_completed.saturating_add(1);
                } else {
                    self.conservation.per_transfer_violations =
                        self.conservation.per_transfer_violations.saturating_add(1);
                }
                self.conservation.sif1_fifo_in_flight = u64::from(sif1_fifo);
                if !self.conservation.fifo_balanced() {
                    self.conservation.fifo_conservation_violations = self
                        .conservation
                        .fifo_conservation_violations
                        .saturating_add(1);
                }
            }
            SifTraceKind::IopCh10RegWrite {
                paddr,
                val,
                prev_phase,
                prev_words_left,
                prev_pad_left,
                ..
            } => {
                // Disarming `ch10` mid-transfer (`TransferData` with remaining words) aborts an open tag.
                if (paddr & 0xF) == 0x8
                    && (val & (1 << 24)) == 0
                    && prev_phase == 2
                    && (prev_words_left > 0 || prev_pad_left > 0)
                {
                    self.iop_active_transfer = None;
                    self.conservation.per_transfer_violations =
                        self.conservation.per_transfer_violations.saturating_add(1);
                }
            }
            _ => {}
        }

        let seq = self.next_seq;
        self.next_seq = self.next_seq.saturating_add(1);
        let ev = SifTraceEvent {
            seq,
            ee_cycle,
            kind,
        };

        let is_trigger = matches!(
            kind,
            SifTraceKind::IopSif1ReadTag {
                anomalous: true,
                ..
            }
        );
        if is_trigger && self.first_anomaly.is_none() {
            let skip = self.events.len().saturating_sub(SIF_ANOMALY_PRE_CONTEXT);
            let pre_context = self.events.iter().skip(skip).copied().collect();
            self.first_anomaly = Some(FirstSifAnomaly {
                trigger: ev,
                pre_context,
                post_context: Vec::with_capacity(SIF_ANOMALY_POST_CONTEXT),
            });
        } else if let Some(ref mut anomaly) = self.first_anomaly {
            if anomaly.post_context.len() < SIF_ANOMALY_POST_CONTEXT {
                anomaly.post_context.push(ev);
            }
        }

        if self.events.len() >= MAX_SIF_TRACE_ENTRIES {
            let _ = self.events.pop_front();
            self.dropped = self.dropped.saturating_add(1);
        }
        self.events.push_back(ev);
    }

    /// Return summary counters for this trace log, reconciled against the live `sif1_fifo_len`.
    pub fn summary(&self, sif1_fifo_len: usize) -> SifTraceSummary {
        let mut cons = self.conservation;
        cons.sif1_fifo_in_flight = sif1_fifo_len as u64;
        let violations = cons.total_violations();
        SifTraceSummary {
            total_events: self.next_seq.saturating_sub(1),
            tail_retained: self.events.len(),
            tail_dropped: self.dropped,
            first_anomaly_seq: self.first_anomaly.as_ref().map(|a| a.trigger.seq),
            first_anomaly_cycle: self.first_anomaly.as_ref().map(|a| a.trigger.ee_cycle),
            conservation: cons,
            violations,
        }
    }

    /// Borrow the latched first anomaly, if any.
    pub fn first_anomaly(&self) -> Option<&FirstSifAnomaly> {
        self.first_anomaly.as_ref()
    }

    /// Borrow retained ring-tail events in chronological order.
    pub fn events(&self) -> &VecDeque<SifTraceEvent> {
        &self.events
    }

    /// Write the full human-readable trace report (conservation summary + guard diagnostics +
    /// latched anomaly + ring tail) to `writer`, using `sif1_fifo_len` as the live `SIF1` FIFO
    /// occupancy at stop.
    pub fn write_report<W: io::Write>(
        &self,
        writer: &mut W,
        sif1_fifo_len: usize,
        addr_diag: Option<&IopSif1AddrDiagnostic>,
        tag_error: Option<&InvalidIopSif1TagError>,
    ) -> io::Result<SifTraceSummary> {
        let sum = self.summary(sif1_fifo_len);
        let c = sum.conservation;
        writeln!(
            writer,
            "# ps2-autotest --trace-sif (LLE register/tag/FIFO trace only; no payload bytes; SIF RPC bind/call IDs omitted in LLE)"
        )?;
        writeln!(
            writer,
            "# summary: total_events={} tail_retained={} tail_dropped={} first_anomaly_seq={:?} first_anomaly_cycle={:?} violations={}",
            sum.total_events,
            sum.tail_retained,
            sum.tail_dropped,
            sum.first_anomaly_seq,
            sum.first_anomaly_cycle,
            sum.violations,
        )?;
        writeln!(
            writer,
            "# conservation: ee_d6_qwc_sent={} ee_d6_tte_qwc_sent={} (ee_words={}) | iop_tag_words={} iop_data_words={} iop_pad_words={} sif1_fifo_in_flight={} (iop_plus_fifo={}) | iop_transfers={} ee_d6_dropped_qwc={} per_transfer_violations={} fifo_violations={} violations={}",
            c.ee_d6_qwc_sent,
            c.ee_d6_tte_qwc_sent,
            c.ee_words_sent(),
            c.iop_tag_words_popped,
            c.iop_data_words_consumed,
            c.iop_pad_words_consumed,
            c.sif1_fifo_in_flight,
            c.iop_plus_fifo_words(),
            c.iop_transfers_completed,
            c.ee_d6_dropped_qwc,
            c.per_transfer_violations,
            c.fifo_conservation_violations,
            sum.violations,
        )?;
        match tag_error {
            Some(err) => writeln!(
                writer,
                "# tag_error: cycle={} raw_madr=0x{:08X} words={} w=[0x{:08X},0x{:08X},0x{:08X},0x{:08X}]",
                err.ee_cycle, err.raw_madr, err.words, err.w0, err.w1, err.w2, err.w3
            )?,
            None => writeln!(writer, "# tag_error: None")?,
        }
        match addr_diag {
            Some(diag) => writeln!(
                writer,
                "# addr_diag: count={} first_cycle={} raw_madr=0x{:08X} masked_madr=0x{:08X} words={} w=[0x{:08X},0x{:08X},0x{:08X},0x{:08X}]",
                diag.count,
                diag.first_ee_cycle,
                diag.first_raw_madr,
                diag.first_masked_madr,
                diag.first_words,
                diag.first_w0,
                diag.first_w1,
                diag.first_w2,
                diag.first_w3,
            )?,
            None => writeln!(writer, "# addr_diag: None")?,
        }
        if let Some(ref anomaly) = self.first_anomaly {
            writeln!(
                writer,
                "\n=== FIRST ANOMALOUS IOP SIF1 ReadTag (seq={}, ee_cycle={}, pre={}, post={}) ===",
                anomaly.trigger.seq,
                anomaly.trigger.ee_cycle,
                anomaly.pre_context.len(),
                anomaly.post_context.len()
            )?;
            for ev in &anomaly.pre_context {
                writeln!(writer, "    {ev}")?;
            }
            writeln!(writer, ">>> {}", anomaly.trigger)?;
            for ev in &anomaly.post_context {
                writeln!(writer, "    {ev}")?;
            }
        }
        writeln!(
            writer,
            "\n=== RING TAIL (retained={} of cap={}, dropped={}) ===",
            self.events.len(),
            MAX_SIF_TRACE_ENTRIES,
            self.dropped
        )?;
        for ev in &self.events {
            writeln!(writer, "    {ev}")?;
        }
        writer.flush()?;
        Ok(sum)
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

    #[test]
    fn sif_trace_log_bounds_ring_tail_and_preserves_first_anomaly_context() {
        let mut log = SifTraceLog::new();
        assert!(!SifTraceLog::is_anomalous_read_tag(0x0001_E740, 4));
        assert!(!SifTraceLog::is_anomalous_read_tag(
            0x0000_0000,
            MAX_VALID_IOP_SIF1_WORDS
        ));
        assert!(SifTraceLog::is_anomalous_read_tag(0x0001_E743, 4));
        assert!(SifTraceLog::is_anomalous_read_tag(0x0020_0000, 4));
        assert!(SifTraceLog::is_anomalous_read_tag(
            0x0001_E740,
            MAX_VALID_IOP_SIF1_WORDS + 1
        ));

        // Push 100 normal events before the first anomaly.
        for i in 0..100u64 {
            log.record(
                i * 10,
                SifTraceKind::SifRegWrite {
                    side: SifSide::Ee,
                    offset: 0x20,
                    val: i as u32,
                    mscom: 0,
                    smcom: 0x0001_E740,
                    msflg: 0,
                    smflg: 0,
                    ctrl: 0xF000_0062,
                    sif1_fifo: 0,
                },
            );
        }

        // Record first anomalous ReadTag (seq=101).
        log.record(
            1_010,
            SifTraceKind::IopSif1ReadTag {
                w0: 0xC049_0003,
                w1: 0x0075_0001,
                w2: 0,
                w3: 0,
                madr: 0x0049_0003,
                words_left: 0x0075_0001,
                pad_left: 3,
                tag_irq: true,
                tag_end: true,
                sif1_fifo_before: 4,
                sif1_fifo_after: 0,
                anomalous: true,
            },
        );

        // Push a second anomalous ReadTag plus 5,000 trailing events so the 4,096-entry ring tail
        // completely evicts seq 1..101.
        log.record(
            1_020,
            SifTraceKind::IopSif1ReadTag {
                w0: 0xC000_0001,
                w1: 0x0080_0000,
                w2: 0,
                w3: 0,
                madr: 0x0000_0001,
                words_left: 0x0080_0000,
                pad_left: 0,
                tag_irq: true,
                tag_end: true,
                sif1_fifo_before: 4,
                sif1_fifo_after: 0,
                anomalous: true,
            },
        );
        for i in 0..5_000u64 {
            log.record(
                2_000 + i,
                SifTraceKind::EeD6Complete {
                    madr: 0x0010_0000,
                    tadr: 0x0010_0010,
                    chcr: 0x0000_0084,
                    sif1_fifo: 0,
                },
            );
        }

        let sum = log.summary(0);
        assert_eq!(sum.total_events, 5_102);
        assert_eq!(sum.tail_retained, MAX_SIF_TRACE_ENTRIES);
        assert_eq!(sum.tail_dropped, 5_102 - MAX_SIF_TRACE_ENTRIES as u64);
        assert_eq!(sum.first_anomaly_seq, Some(101));
        assert_eq!(sum.first_anomaly_cycle, Some(1_010));
        assert_eq!(
            log.events().front().map(|e| e.seq),
            Some(sum.tail_dropped + 1)
        );
        assert_eq!(log.events().back().map(|e| e.seq), Some(5_102));

        let anomaly = log.first_anomaly().expect("first anomaly latched");
        assert_eq!(anomaly.trigger.seq, 101);
        assert_eq!(anomaly.pre_context.len(), SIF_ANOMALY_PRE_CONTEXT);
        assert_eq!(anomaly.pre_context.first().map(|e| e.seq), Some(37));
        assert_eq!(anomaly.pre_context.last().map(|e| e.seq), Some(100));
        assert_eq!(anomaly.post_context.len(), SIF_ANOMALY_POST_CONTEXT);
        assert_eq!(anomaly.post_context.first().map(|e| e.seq), Some(102));

        let mut report = Vec::new();
        let written_sum = log
            .write_report(&mut report, 0, None, None)
            .expect("write report");
        assert_eq!(written_sum, sum);
        let text = String::from_utf8(report).expect("utf8");
        assert!(text.contains("FIRST ANOMALOUS IOP SIF1 ReadTag (seq=101"));
        assert!(text.contains(">>> #101"));
        assert!(text.contains("[ANOMALOUS]"));
        assert!(text.contains("RING TAIL (retained=4096"));
    }

    #[test]
    fn sif_trace_conservation_invariant_and_d6_chcr_read_coalescing() {
        let mut log = SifTraceLog::new();

        // Coalesced identical D6_CHCR reads consume only 1 ring slot.
        for cyc in 0..5u64 {
            log.record_ee_d6_chcr_read(100 + cyc, 0x3000_0084, 3, 0x0002_1370, 0);
        }
        assert_eq!(log.events().len(), 1);
        assert!(matches!(
            log.events().front().map(|e| e.kind),
            Some(SifTraceKind::EeD6ChcrRead {
                val: 0x3000_0084,
                repeat_count: 5,
                ..
            })
        ));

        // Clean padded transfer: EE D6 sends 1 QWC header + 2 QWC payload (12 words);
        // IOP pops 4 tag words + 5 data words + 3 pad words = 12 words.
        log.record(
            200,
            SifTraceKind::EeD6ChainTag {
                tadr: 0x0002_1000,
                tag_id: 0,
                qwc: 3,
                madr: 0x0002_2000,
                next_tadr: 0x0002_1010,
                tte: false,
                tag_irq: false,
                end_chain: true,
                tte_lo: 0,
                tte_hi: 0,
                sif1_fifo: 0,
            },
        );
        log.account_ee_d6_qwc_sent();
        log.record(
            202,
            SifTraceKind::IopSif1ReadTag {
                w0: 0xC001_0000,
                w1: 5,
                w2: 0,
                w3: 0,
                madr: 0x0001_0000,
                words_left: 5,
                pad_left: 3,
                tag_irq: true,
                tag_end: true,
                sif1_fifo_before: 4,
                sif1_fifo_after: 0,
                anomalous: false,
            },
        );
        log.account_ee_d6_qwc_sent();
        log.account_ee_d6_qwc_sent();
        log.account_iop_sif1_words_consumed(4, 0);
        log.account_iop_sif1_words_consumed(1, 3);
        log.record(
            210,
            SifTraceKind::EeD6Complete {
                madr: 0x0002_2030,
                tadr: 0x0002_1010,
                chcr: 0x0000_0084,
                sif1_fifo: 0,
            },
        );
        log.record(
            210,
            SifTraceKind::IopSif1TagDone {
                madr: 0x0001_0014,
                tag_irq: true,
                tag_end: true,
                chcr_after: 0x4000_0300,
                sif1_fifo: 0,
            },
        );

        let clean = log.summary(0);
        assert_eq!(clean.violations, 0);
        assert_eq!(clean.conservation.ee_words_sent(), 12);
        assert_eq!(clean.conservation.iop_plus_fifo_words(), 12);
        assert_eq!(clean.conservation.iop_tag_words_popped, 4);
        assert_eq!(clean.conservation.iop_data_words_consumed, 5);
        assert_eq!(clean.conservation.iop_pad_words_consumed, 3);
        assert_eq!(clean.conservation.ee_d6_dropped_qwc, 0);

        // Explicit CPU `D6_QWC = 0` write (mid-`REFE` rewrite into `REF` for remaining QWC)
        // resets `ee_active_tag_qwc_remaining` cleanly without flagging a dropped-QWC violation.
        log.record(
            220,
            SifTraceKind::EeD6ChainTag {
                tadr: 0x0002_1010,
                tag_id: 0,
                qwc: 2,
                madr: 0x0002_2100,
                next_tadr: 0x0002_1020,
                tte: false,
                tag_irq: false,
                end_chain: true,
                tte_lo: 0,
                tte_hi: 0,
                sif1_fifo: 0,
            },
        );
        log.account_ee_d6_qwc_sent(); // 1 of 2 sent before pause
        log.record(
            224,
            SifTraceKind::EeD6RegWrite {
                offset: 0x20,
                val: 0,
                chcr: 0x0000_0084,
                madr: 0x0002_2110,
                qwc: 0,
                tadr: 0x0002_1020,
                sif1_fifo: 4,
            },
        );
        log.record(
            226,
            SifTraceKind::EeD6ChainTag {
                tadr: 0x0002_1010,
                tag_id: 3,
                qwc: 1,
                madr: 0x0002_2110,
                next_tadr: 0x0002_1020,
                tte: false,
                tag_irq: false,
                end_chain: false,
                tte_lo: 0,
                tte_hi: 0,
                sif1_fifo: 4,
            },
        );
        log.account_ee_d6_qwc_sent(); // remaining 1 sent via rewritten REF tag
        log.record(
            228,
            SifTraceKind::IopSif1ReadTag {
                w0: 0xC001_0020,
                w1: 4,
                w2: 0,
                w3: 0,
                madr: 0x0001_0020,
                words_left: 4,
                pad_left: 0,
                tag_irq: true,
                tag_end: true,
                sif1_fifo_before: 8,
                sif1_fifo_after: 4,
                anomalous: false,
            },
        );
        log.account_iop_sif1_words_consumed(4, 0);
        log.record(
            230,
            SifTraceKind::IopSif1TagDone {
                madr: 0x0001_0030,
                tag_irq: true,
                tag_end: true,
                chcr_after: 0x4000_0300,
                sif1_fifo: 0,
            },
        );
        assert_eq!(log.summary(0).violations, 0);
        assert_eq!(log.summary(0).conservation.ee_d6_dropped_qwc, 0);

        // Non-zero live FIFO makes conservation imbalanced when EE/IOP already balanced at 0.
        assert_eq!(log.summary(4).violations, 1);

        // Dropping QWCs (starting a new EE tag with remaining QWC > 0) flags a violation.
        log.record(
            300,
            SifTraceKind::EeD6ChainTag {
                tadr: 0x0002_1010,
                tag_id: 3,
                qwc: 4,
                madr: 0x0002_3000,
                next_tadr: 0x0002_1020,
                tte: false,
                tag_irq: false,
                end_chain: false,
                tte_lo: 0,
                tte_hi: 0,
                sif1_fifo: 0,
            },
        );
        log.account_ee_d6_qwc_sent(); // Only 1 of 4 sent before next tag!
        log.record(
            310,
            SifTraceKind::EeD6ChainTag {
                tadr: 0x0002_1020,
                tag_id: 0,
                qwc: 1,
                madr: 0x0002_3100,
                next_tadr: 0x0002_1030,
                tte: false,
                tag_irq: false,
                end_chain: true,
                tte_lo: 0,
                tte_hi: 0,
                sif1_fifo: 4,
            },
        );
        let dropped = log.summary(4);
        assert_eq!(dropped.conservation.ee_d6_dropped_qwc, 3);
        assert!(dropped.violations >= 1);

        // Report formatting includes structured `tag_error` and `addr_diag` headers.
        let diag = IopSif1AddrDiagnostic {
            count: 2,
            first_ee_cycle: 400,
            first_w0: 0xC021_9503,
            first_w1: 4,
            first_w2: 0,
            first_w3: 0,
            first_raw_madr: 0x0021_9503,
            first_masked_madr: 0x0001_9500,
            first_words: 4,
        };
        let err = InvalidIopSif1TagError {
            ee_cycle: 500,
            w0: 0xC048_F0F3,
            w1: 0x0074_F3F1,
            w2: 0,
            w3: 0,
            raw_madr: 0x0048_F0F3,
            words: 0x0074_F3F1,
        };
        let mut out = Vec::new();
        log.write_report(&mut out, 4, Some(&diag), Some(&err))
            .expect("write report");
        let text = String::from_utf8(out).expect("utf8");
        assert!(text.contains("# tag_error: cycle=500 raw_madr=0x0048F0F3 words=7664625"));
        assert!(text.contains(
            "# addr_diag: count=2 first_cycle=400 raw_madr=0x00219503 masked_madr=0x00019500 words=4"
        ));
    }
}

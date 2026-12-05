//! Emotion Engine 10-Channel DMA Controller (`DMAC`, `0x1000_8000..=0x1000_E060`, `0x1000_F520`, `0x1000_F590`).
//!
//! Primary source references:
//! - `ps2tek` (`https://psi-rockin.github.io/ps2tek/#dmac`, `#dmacchannels`, `#dmactags`, `#dmacio`):
//!   * 10 channels (`0: VIF0`, `1: VIF1`, `2: GIF`, `3: fromIPU`, `4: toIPU`, `5: SIF0`,
//!     `6: SIF1`, `7: SIF2`, `8: fromSPR`, `9: toSPR`).
//!   * Global control/status registers: `D_CTRL` (`0x1000_E000`), `D_STAT` (`0x1000_E010`),
//!     `D_PCR` (`0x1000_E020`), `D_SQWC` (`0x1000_E030`), `D_RBSR` (`0x1000_E040`),
//!     `D_RBOR` (`0x1000_E050`), `D_STADR` (`0x1000_E060`), `D_ENABLER` (`0x1000_F520`),
//!     and `D_ENABLEW` (`0x1000_F590`).
//!   * DMAC runs on `BUSCLK` (`147.456 MHz` = `1/2` EE clock), transferring one 128-bit quadword
//!     per `BUSCLK` cycle (`2` EE cycles per QWC).
//! - `ps2autotests` (`local/ps2autotests/tests/dma/`):
//!   * `dma/dmac/cpcond.{cpp,expected}`: `CPCOND0` (`BC0F`/`BC0T`) is `((!D_PCR | D_STAT) & 0x3FF) == 0x3FF`.
//!   * `dma/dmac/tagintr.{cpp,expected}`: Source-chain `REF`/`END` tag handling, `CHCR.TAG` (`bits 16..=31`),
//!     `TADR` advancement (`END` leaves `TADR` pointing at the `END` tag), and `CHCR.TIE` + `tag.IRQ` termination.
//!   * `dma/spr/normal.{cpp,expected}`: `fromSPR` (`D8`) and `toSPR` (`D9`) `SADR` masking (`& 0x3FF0`)
//!     and wraparound modulo 16 KB, and `MADR` clearing bit 31 (`& 0x7FFF_FFF0`).
//!   * `dma/spr/chain.{cpp,expected}`: `toSPR` Source Chain (`REFE` with `QWC == 0` transfers `0` quadwords)
//!     and `SADR` alignment masking (`& 0x3FF0`).
//!   * `dma/spr/interleave.{cpp,expected}`: `D_SQWC` 8-bit `SQWC`/`TQWC` masking (`& 0x00FF_00FF`),
//!     and interleaved slice transfers (`TQWC` quadwords transferred followed by `SQWC * 16` byte skip
//!     on `MADR` after every slice, including the final slice).

use crate::bus::gs_stub::GsPrivilegedStub;
use crate::bus::ipu::IpuUnit;
use crate::bus::sif::SifRegs;
use crate::gif::GifUnit;
use crate::scheduler::{HardwareEventKind, Scheduler};
use crate::vif::VifUnit;

use super::{EE_RAM_SIZE, SCRATCHPAD_SIZE};

/// Number of architectural EE DMAC channels (`D0..=D9`).
pub const DMAC_CHANNEL_COUNT: usize = 10;

/// Maximum number of source/destination chain tags processed in a single transfer before stopping
/// to guard against malformed infinite self-referential tag loops.
const MAX_CHAIN_TAGS_PER_TRANSFER: usize = 65_536;

/// Channel indices (`ps2tek` `#dmacchannels`).
pub mod dmac_ch {
    pub const VIF0: usize = 0;
    pub const VIF1: usize = 1;
    pub const GIF: usize = 2;
    pub const FROM_IPU: usize = 3;
    pub const TO_IPU: usize = 4;
    pub const SIF0: usize = 5;
    pub const SIF1: usize = 6;
    pub const SIF2: usize = 7;
    pub const FROM_SPR: usize = 8;
    pub const TO_SPR: usize = 9;
}

/// `CHCR` bit masks (`ps2tek` `#dmacchannels`).
pub mod chcr_bits {
    /// Bit 0: Direction (`0` = to memory, `1` = from memory; fixed in hardware for most channels).
    pub const DIR: u32 = 1 << 0;
    /// Bits `2..=3`: Transfer mode (`0` = Normal, `1` = Chain, `2` = Interleave).
    pub const MOD_MASK: u32 = 0b11 << 2;
    ///Bits `4..=5`: Address stack pointer (`0..=2` for `ASR0`/`ASR1`).
    pub const ASP_MASK: u32 = 0b11 << 4;
    /// Bit 6: Tag Transfer Enable (`TTE`).
    pub const TTE: u32 = 1 << 6;
    /// Bit 7: Tag Interrupt Enable (`TIE`).
    pub const TIE: u32 = 1 << 7;
    /// Bit 8: Start / Busy (`STR`).
    pub const STR: u32 = 1 << 8;
    /// Bits `16..=31`: Upper 16 bits of most recently read DMATag (`TAG`).
    pub const TAG_MASK: u32 = 0xFFFF_0000;
    /// Mask of architectural writable/readable `CHCR` bits (`0xFFFF_01FD`: bit 1 and bits `9..=15` are `0`).
    pub const WRITABLE_MASK: u32 = 0xFFFF_01FD;
}

/// `D_CTRL` (`0x1000_E000`) bit masks (`ps2tek` `#dmacio`).
pub mod d_ctrl_bits {
    /// Bit 0: Master DMA Enable (`DMAE`).
    pub const DMAE: u32 = 1 << 0;
    /// Bit 1: Cycle Stealing / Release Enable (`RELE`).
    pub const RELE: u32 = 1 << 1;
    /// Bits `2..=3`: Memory FIFO Drain Channel (`0..1` = None, `2` = VIF1, `3` = GIF).
    pub const MFD_MASK: u32 = 0b11 << 2;
    /// Bits `4..=5`: Stall Control Source Channel (`0` = None, `1` = SIF0, `2` = fromSPR, `3` = fromIPU).
    pub const STS_MASK: u32 = 0b11 << 4;
    /// Bits `6..=7`: Stall Control Drain Channel (`0` = None, `1` = VIF1, `2` = GIF, `3` = SIF1).
    pub const STD_MASK: u32 = 0b11 << 6;
}

/// `D_STAT` (`0x1000_E010`) bit masks (`ps2tek` `#dmacio`).
pub mod d_stat_bits {
    /// Bits `0..=9`: Channel Interrupt Status (`CIS0..CIS9`, Write-1-to-Clear).
    pub const CIS_MASK: u32 = 0x03FF;
    /// Bit 13: DMA Stall Interrupt Status (`SIS`, Write-1-to-Clear).
    pub const SIS: u32 = 1 << 13;
    /// Bit 14: MFIFO Empty Interrupt Status (`MEIS`, Write-1-to-Clear).
    pub const MEIS: u32 = 1 << 14;
    /// Bit 15: Bus Error Interrupt Status (`BEIS`, Write-1-to-Clear).
    pub const BEIS: u32 = 1 << 15;
    /// Mask of all Write-1-to-Clear status bits in the lower 16 bits (`CIS0..9 | SIS | MEIS | BEIS`).
    pub const STATUS_W1C_MASK: u32 = 0xE3FF;
    /// Bits `16..=25`: Channel Interrupt Mask (`CIM0..CIM9`, Write-1-to-Toggle).
    pub const CIM_MASK: u32 = 0x03FF << 16;
    /// Bit 29: DMA Stall Interrupt Mask (`SIM`, Write-1-to-Toggle).
    pub const SIM: u32 = 1 << 29;
    /// Bit 30: MFIFO Empty Interrupt Mask (`MEIM`, Write-1-to-Toggle).
    pub const MEIM: u32 = 1 << 30;
    /// Mask of all Write-1-to-Toggle mask bits in the upper 16 bits (`CIM0..9 | SIM | MEIM`).
    pub const MASK_W1T_MASK: u32 = 0x63FF_0000;
}

/// Details of an attempted DMA transfer on a peripheral channel (`0..=7`) that is not yet wired in Task 5.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct UnimplementedDmaTransfer {
    /// DMAC channel index (`0..=7`).
    pub channel: u8,
    /// Human-readable channel name (`"VIF0"`, `"VIF1"`, `"GIF"`, `"fromIPU"`, `"toIPU"`, `"SIF0"`, `"SIF1"`, `"SIF2"`).
    pub channel_name: &'static str,
    /// `CHCR` value written to start the transfer.
    pub chcr: u32,
    /// `MADR` value at transfer start.
    pub madr: u32,
    /// `QWC` value at transfer start.
    pub qwc: u32,
    /// `TADR` value at transfer start.
    pub tadr: u32,
}

/// Per-channel EE DMAC register set (`CHCR`, `MADR`, `QWC`, `TADR`, `ASR0`, `ASR1`, `SADR`).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct DmaChannel {
    /// `+0x00`: Channel Control Register (`CHCR`).
    pub chcr: u32,
    /// `+0x10`: Memory Address Register (`MADR`, 16-byte aligned).
    pub madr: u32,
    /// `+0x20`: Quadword Count Register (`QWC`, 16-bit).
    pub qwc: u32,
    /// `+0x30`: Tag Address Register (`TADR`, 16-byte aligned).
    pub tadr: u32,
    /// `+0x40`: Address Stack Register 0 (`ASR0`, 16-byte aligned).
    pub asr0: u32,
    /// `+0x50`: Address Stack Register 1 (`ASR1`, 16-byte aligned).
    pub asr1: u32,
    /// `+0x80`: Scratchpad Address Register (`SADR`, 16-byte aligned within 16 KB: `& 0x3FF0`).
    pub sadr: u32,
}

impl DmaChannel {
    /// Human-readable hardware name for channel `index` (`0..=9`).
    #[inline]
    pub const fn name(index: usize) -> &'static str {
        match index {
            0 => "VIF0",
            1 => "VIF1",
            2 => "GIF",
            3 => "fromIPU",
            4 => "toIPU",
            5 => "SIF0",
            6 => "SIF1",
            7 => "SIF2",
            8 => "fromSPR",
            9 => "toSPR",
            _ => "UNKNOWN",
        }
    }

    /// Transfer mode field `CHCR.MOD` (`bits 2..=3`: `0` = Normal, `1` = Chain, `2` = Interleave).
    #[inline(always)]
    pub const fn mode(&self) -> u32 {
        (self.chcr & chcr_bits::MOD_MASK) >> 2
    }

    /// Call stack pointer `CHCR.ASP` (`bits 4..=5`: `0..=2`).
    #[inline(always)]
    pub const fn asp(&self) -> u32 {
        (self.chcr & chcr_bits::ASP_MASK) >> 4
    }

    /// Set `CHCR.ASP` (`bits 4..=5`).
    #[inline(always)]
    pub fn set_asp(&mut self, asp: u32) {
        self.chcr = (self.chcr & !chcr_bits::ASP_MASK) | ((asp & 0b11) << 4);
    }

    /// Tag Interrupt Enable flag `CHCR.TIE` (bit 7).
    #[inline(always)]
    pub const fn tie(&self) -> bool {
        (self.chcr & chcr_bits::TIE) != 0
    }

    /// Tag Transfer Enable flag `CHCR.TTE` (bit 6).
    #[inline(always)]
    pub const fn tte(&self) -> bool {
        (self.chcr & chcr_bits::TTE) != 0
    }
}

/// Per-channel state for scheduler-driven incremental FIFO DMA transfers (`VIF0`, `VIF1`, `GIF`).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
enum FifoDmaPhase {
    #[default]
    Idle,
    /// Source Chain (`MOD == 1`): ready to fetch next DMAtag from `TADR`.
    ReadTag,
    /// Source Chain (`MOD == 1`, `CHCR.TTE == 1`): waiting to send tag bits `64..=127` to FIFO.
    SendTte { lo: u32, hi: u32 },
    /// Streaming `ch.qwc` 128-bit quadwords from `ch.madr` (RDRAM or Scratchpad via bit 31).
    TransferData,
}

/// Resumable DMAC transfer cursor for `D0` (`VIF0`), `D1` (`VIF1`), `D2` (`GIF`), `D3`/`D4` (`IPU`), and `D5`/`D6` (`SIF`).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
struct FifoDmaState {
    phase: FifoDmaPhase,
    chain_end: bool,
    /// `true` when the active Source Chain tag payload resides inside the MFIFO ring buffer
    /// (`CNT`/`NEXT`/`CALL`/`RET`/`END`) and must wrap via `D_RBOR | (addr & D_RBSR)`; `false`
    /// for external indirect payloads (`REF`/`REFE`/`REFS`) or non-MFIFO transfers.
    madr_in_mfifo: bool,
    /// `true` when this channel is paused on an MFIFO-empty (`MEIS`) or `REFS` (`SIS`) stall
    /// so `can_step` returns `false` without spinning `DmacTick` until woken by `D8` or `D_STADR`.
    stalled: bool,
}

/// Static-dispatch adapter for scheduler-driven 128-bit peripheral FIFO targets (`VIF0`, `VIF1`, `GIF`, `MTVU`).
pub(crate) trait DmaFifoSink {
    fn supports_tte(&self) -> bool;
    fn can_accept_qwc(&self) -> bool;
    fn push_dma_qwc(&mut self, qwc: ps2_common::Reg128);
    fn can_accept_tte(&self) -> bool;
    fn push_dma_tte(&mut self, lo: u32, hi: u32);
}

impl DmaFifoSink for VifUnit {
    #[inline(always)]
    fn supports_tte(&self) -> bool {
        true
    }

    #[inline(always)]
    fn can_accept_qwc(&self) -> bool {
        VifUnit::can_accept_qwc(self)
    }

    #[inline(always)]
    fn push_dma_qwc(&mut self, qwc: ps2_common::Reg128) {
        VifUnit::push_dma_qwc(self, qwc);
    }

    #[inline(always)]
    fn can_accept_tte(&self) -> bool {
        VifUnit::can_accept_tte(self)
    }

    #[inline(always)]
    fn push_dma_tte(&mut self, lo: u32, hi: u32) {
        VifUnit::push_dma_tte(self, lo, hi);
    }
}

impl DmaFifoSink for GifUnit {
    #[inline(always)]
    fn supports_tte(&self) -> bool {
        false
    }

    #[inline(always)]
    fn can_accept_qwc(&self) -> bool {
        GifUnit::can_accept_path3_qwc(self)
    }

    #[inline(always)]
    fn push_dma_qwc(&mut self, qwc: ps2_common::Reg128) {
        let _ = GifUnit::push_path3_qwc(self, qwc);
    }

    #[inline(always)]
    fn can_accept_tte(&self) -> bool {
        false
    }

    #[inline(always)]
    fn push_dma_tte(&mut self, _lo: u32, _hi: u32) {}
}

impl DmaFifoSink for SifRegs {
    #[inline(always)]
    fn supports_tte(&self) -> bool {
        true
    }

    #[inline(always)]
    fn can_accept_qwc(&self) -> bool {
        self.sif1_free() >= 4
    }

    #[inline(always)]
    fn push_dma_qwc(&mut self, qwc: ps2_common::Reg128) {
        let [w0, w1, w2, w3] = *qwc.u32_lanes();
        let _ = self.sif1_push_word(w0);
        let _ = self.sif1_push_word(w1);
        let _ = self.sif1_push_word(w2);
        let _ = self.sif1_push_word(w3);
    }

    #[inline(always)]
    fn can_accept_tte(&self) -> bool {
        self.sif1_free() >= 4
    }

    #[inline(always)]
    fn push_dma_tte(&mut self, lo: u32, hi: u32) {
        let _ = self.sif1_push_word(lo);
        let _ = self.sif1_push_word(hi);
        let _ = self.sif1_push_word(0);
        let _ = self.sif1_push_word(0);
    }
}

impl DmaFifoSink for IpuUnit {
    #[inline(always)]
    fn supports_tte(&self) -> bool {
        false
    }

    #[inline(always)]
    fn can_accept_qwc(&self) -> bool {
        self.in_fifo_free_qwc() > 0
    }

    #[inline(always)]
    fn push_dma_qwc(&mut self, qwc: ps2_common::Reg128) {
        self.push_in_fifo_qwc(qwc);
    }

    #[inline(always)]
    fn can_accept_tte(&self) -> bool {
        false
    }

    #[inline(always)]
    fn push_dma_tte(&mut self, _lo: u32, _hi: u32) {}
}

/// Outcome of advancing one Source Chain tag via [`EeDmac::step_source_chain_tag`].
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum SourceChainTagStep {
    /// `REFS` (`D_STAT.SIS`) or MFIFO empty (`D_STAT.MEIS`) stall; channel remains active (`STR = 1`).
    Stalled,
    /// DMAtag parsed and channel `CHCR.TAG` / `QWC` / `MADR` / `TADR` / `ASR` updated.
    Advanced {
        tte_lo: u32,
        tte_hi: u32,
        qwc: u32,
        end_chain: bool,
        madr_in_mfifo: bool,
    },
}

/// Maximum number of `D2` (`GIF`) Source-Chain `TTE = 1` tags retained inline for diagnostics
/// (zero heap allocations in the DMAC hot path).
pub const MAX_RECORDED_GIF_TTE_TAGS: usize = 32;

/// Observed `D2` (`GIF`) Source-Chain `TTE = 1` DMAtag metadata (`H-DMAC-GIF-TTE-01`).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct GifTteTagRecord {
    /// Physical/scratchpad tag address (`D2_TADR`) where the tag was read.
    pub tadr: u32,
    /// 3-bit Source Chain tag ID (`bits 28..=30`).
    pub tag_id: u8,
    /// Tag quadword count (`bits 0..=15`).
    pub qwc: u16,
    /// Ignored upper 64 bits (`bits 64..=127`) of the DMAtag (`tte_lo | (tte_hi << 32)`).
    pub upper64: u64,
}

/// Optional single-beat trace record emitted by `D6` (`SIF1`) when `--trace-sif` is enabled.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum Sif1EeStepTrace {
    ChainTag {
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
        pushed_tte_inline: bool,
    },
    PushTte {
        lo: u32,
        hi: u32,
    },
    PushQwc,
}

/// Emotion Engine 10-Channel DMA Controller (`DMAC`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EeDmac {
    /// Per-channel register banks (`D0..=D9`).
    pub channels: [DmaChannel; DMAC_CHANNEL_COUNT],
    /// `0x1000_E000` (`D_CTRL`): DMAC Control Register (initialized to `D_CTRL_DMAE = 1`).
    pub d_ctrl: u32,
    /// `0x1000_E010` (`D_STAT`): DMAC Interrupt Status & Mask Register.
    pub d_stat: u32,
    /// `0x1000_E020` (`D_PCR`): DMAC Priority & `CPCOND0` Control Register.
    pub d_pcr: u32,
    /// `0x1000_E030` (`D_SQWC`): Interleave Skip (`bits 0..=7`) & Transfer (`bits 16..=23`) Quadword Counts.
    pub d_sqwc: u32,
    /// `0x1000_E040` (`D_RBSR`): MFIFO Ringbuffer Size Register (`16`-byte aligned mask).
    // TODO(verify): MFIFO ringbuffer address wrap logic when VIF1/GIF drain channels are implemented in Phase 2.
    pub d_rbsr: u32,
    /// `0x1000_E050` (`D_RBOR`): MFIFO Ringbuffer Offset Register (`16`-byte aligned base).
    pub d_rbor: u32,
    /// `0x1000_E060` (`D_STADR`): Stall Address Register (`16`-byte aligned).
    pub d_stadr: u32,
    /// `0x1000_F500`: Undocumented EE DMAC/bus management configuration latch written with `0x1` during early BIOS reset.
    // TODO(verify): `ps2tek` (`#dmacio`) documents `0x1000_F520` (`D_ENABLER`) and `0x1000_F590` (`D_ENABLEW`)
    // in the `0x1000_F5xx` block, but omits `0x1000_F500`; verify exact bit semantics on silicon.
    pub d_f500: u32,
    /// `0x1000_F510`: EE `VU0` watchdog / core-coprocessor control latch (`H-EE-F510-01`, `GUESS`).
    /// Written with `0` alongside clearing `INTC` bit 14 (`VU0WD`, `ps2tek` `#eeintc` L3122) during `# Initialize VU0 ...`.
    pub d_f510: u32,
    /// `0x1000_F520` (`D_ENABLER`) / `0x1000_F590` (`D_ENABLEW`): Master DMA hold/suspend register
    /// (initialized to `0x1201` per `ps2tek` `https://psi-rockin.github.io/ps2tek/#dmacio`).
    pub d_enable: u32,
    /// Pending unimplemented peripheral DMA transfer error (channels `0..=7`), if triggered by guest code.
    pub unimplemented_transfer: Option<UnimplementedDmaTransfer>,
    /// Incremental BUSCLK state for scheduler-driven FIFO channels (`VIF0`, `VIF1`, `GIF`, `SIF0`, `SIF1`).
    fifo_dma: [FifoDmaState; DMAC_CHANNEL_COUNT],
    /// 256-byte RDRAM granule dirty bitmap (`131,072` bits = `2,048 x u64` = `16 KiB`) marked
    /// whenever DMAC writes to EE Main RDRAM (`fromSPR`, `fromIPU`, `SIF0`, `VIF1` GS readback)
    /// for `ps2-jit` SMC coherence (shared [`ps2_common::SMC_GRANULE_SHIFT`]).
    pub ram_write_dirty_bitmap: Box<[u64; ps2_common::EE_SMC_BITMAP_WORDS]>,
    /// Second-level summary bitmap (`32 x u64` = `256` B, 1 bit per word in
    /// [`Self::ram_write_dirty_bitmap`]) so `Bus::drain_smc_dirty_granules` visits only dirty words.
    pub ram_write_dirty_summary: [u64; ps2_common::EE_SMC_SUMMARY_WORDS],
    /// Fast summary flag indicating whether any bit in [`Self::ram_write_dirty_bitmap`] is set.
    pub ram_write_dirty_any: bool,
    /// Bounded diagnostic log of `D2` (`GIF`) Source-Chain `TTE = 1` tags (`H-DMAC-GIF-TTE-01`).
    gif_tte_tags: [GifTteTagRecord; MAX_RECORDED_GIF_TTE_TAGS],
    gif_tte_tags_len: usize,
    gif_tte_tags_total: u64,
    /// Opt-in flag set by `Bus::enable_sif_trace()` so `D6` (`SIF1`) tags/TTE beats are captured
    /// with zero overhead when tracing is off.
    sif1_trace_enabled: bool,
    last_sif1_trace: Option<Sif1EeStepTrace>,
}

impl Default for EeDmac {
    fn default() -> Self {
        Self::new()
    }
}

impl EeDmac {
    /// Create a newly initialized [`EeDmac`].
    pub fn new() -> Self {
        Self {
            channels: [DmaChannel {
                chcr: 0,
                madr: 0,
                qwc: 0,
                tadr: 0,
                asr0: 0,
                asr1: 0,
                sadr: 0,
            }; DMAC_CHANNEL_COUNT],
            d_ctrl: d_ctrl_bits::DMAE,
            d_stat: 0,
            d_pcr: 0,
            d_sqwc: 0,
            d_rbsr: 0,
            d_rbor: 0,
            d_stadr: 0,
            d_f500: 0,
            d_f510: 0,
            d_enable: 0x1201,
            unimplemented_transfer: None,
            fifo_dma: [FifoDmaState {
                phase: FifoDmaPhase::Idle,
                chain_end: false,
                madr_in_mfifo: false,
                stalled: false,
            }; DMAC_CHANNEL_COUNT],
            ram_write_dirty_bitmap: Box::new([0; ps2_common::EE_SMC_BITMAP_WORDS]),
            ram_write_dirty_summary: [0; ps2_common::EE_SMC_SUMMARY_WORDS],
            ram_write_dirty_any: false,
            gif_tte_tags: [GifTteTagRecord {
                tadr: 0,
                tag_id: 0,
                qwc: 0,
                upper64: 0,
            }; MAX_RECORDED_GIF_TTE_TAGS],
            gif_tte_tags_len: 0,
            gif_tte_tags_total: 0,
            sif1_trace_enabled: false,
            last_sif1_trace: None,
        }
    }

    /// Enable or disable single-beat `D6` (`SIF1`) tag/TTE capture for opt-in `--trace-sif`.
    #[inline]
    pub fn set_sif1_trace_enabled(&mut self, enabled: bool) {
        self.sif1_trace_enabled = enabled;
        if !enabled {
            self.last_sif1_trace = None;
        }
    }

    /// Take the latest `D6` (`SIF1`) tag/TTE step trace event, if any.
    #[inline]
    pub fn take_last_sif1_trace(&mut self) -> Option<Sif1EeStepTrace> {
        self.last_sif1_trace.take()
    }

    /// Return the bounded inline slice of observed `D2` (`GIF`) Source-Chain `TTE = 1` tags.
    #[inline]
    pub fn gif_tte_tags(&self) -> &[GifTteTagRecord] {
        &self.gif_tte_tags[..self.gif_tte_tags_len]
    }

    /// Return the total count of `D2` (`GIF`) Source-Chain `TTE = 1` tags observed.
    #[inline(always)]
    pub const fn gif_tte_tags_total(&self) -> u64 {
        self.gif_tte_tags_total
    }

    /// Record a single aligned DMA write into EE Main RDRAM at physical byte offset `ram_off`
    /// (`SMC_GRANULE_SIZE`-granular) for JIT SMC tracking.
    #[inline(always)]
    fn mark_ram_dirty(&mut self, ram_off: usize) {
        let granule = (ram_off & (EE_RAM_SIZE - 1)) >> ps2_common::SMC_GRANULE_SHIFT;
        let word = granule >> 6;
        self.ram_write_dirty_bitmap[word] |= 1u64 << (granule & 63);
        self.ram_write_dirty_summary[word >> 6] |= 1u64 << (word & 63);
        self.ram_write_dirty_any = true;
    }

    /// Record an arbitrary (possibly unaligned, mid-granule, or 32 MiB-wrapping) byte range
    /// `[start_off, start_off + byte_len)` in EE Main RDRAM as dirty for JIT SMC tracking.
    pub fn mark_ram_dirty_range(&mut self, start_off: usize, byte_len: usize) {
        if byte_len == 0 {
            return;
        }
        let mut rem = byte_len.min(EE_RAM_SIZE);
        let mut cur = start_off & (EE_RAM_SIZE - 1);
        loop {
            self.mark_ram_dirty(cur);
            let bytes_to_boundary =
                ps2_common::SMC_GRANULE_SIZE - (cur & (ps2_common::SMC_GRANULE_SIZE - 1));
            if rem <= bytes_to_boundary {
                break;
            }
            rem -= bytes_to_boundary;
            cur = (cur + bytes_to_boundary) & (EE_RAM_SIZE - 1);
        }
    }

    /// Return the active MFIFO drain channel from `D_CTRL.MFD` (`bits 2..=3`: `2 = VIF1`, `3 = GIF`,
    /// `0..=1 = None`, `ps2tek` `#dmacio` / `#dmacmfifo` L1609, L1777, `FETCHED`).
    #[inline(always)]
    pub const fn mfifo_drain_channel(&self) -> Option<usize> {
        match (self.d_ctrl & d_ctrl_bits::MFD_MASK) >> 2 {
            2 => Some(dmac_ch::VIF1),
            3 => Some(dmac_ch::GIF),
            _ => None,
        }
    }

    /// Return `true` when MFIFO ring buffering is enabled (`D_CTRL.MFD` is `VIF1` or `GIF`).
    #[inline(always)]
    pub const fn is_mfifo_active(&self) -> bool {
        self.mfifo_drain_channel().is_some()
    }

    /// Return `true` when `ch_idx` is currently draining the MFIFO ring buffer (configured in
    /// `D_CTRL.MFD` and operating in Source Chain mode `MOD == 1`, `ps2tek` `#dmacmfifo` L1779).
    #[inline(always)]
    pub const fn is_mfifo_drain(&self, ch_idx: usize) -> bool {
        match self.mfifo_drain_channel() {
            Some(drain) => drain == ch_idx && self.channels[ch_idx].mode() == 1,
            None => false,
        }
    }

    /// Wrap an EE RDRAM address into the MFIFO ring buffer: `D_RBOR | (addr & D_RBSR)`
    /// (`ps2tek` `#dmacmfifo` L1777–1784 & `Play!` `Dmac_Channel.cpp` L182–183, L552–554, `FETCHED`).
    #[inline(always)]
    pub const fn wrap_mfifo(&self, addr: u32) -> u32 {
        let rbor = self.d_rbor & 0x7FFF_FFF0;
        let rbsr = self.d_rbsr & 0x7FFF_FFF0;
        rbor | (addr & rbsr)
    }

    /// Wake any FIFO channels paused on MFIFO-empty (`MEIS`) or `REFS` (`SIS`) stalls.
    #[inline]
    fn clear_channel_stalls(&mut self) {
        for state in &mut self.fifo_dma {
            state.stalled = false;
        }
    }

    /// Returns `true` if the DMAC `INT1` interrupt line (`COP0.Cause.IP3`, bit 11) is currently asserted.
    ///
    /// Reference: `ps2tek` (`https://psi-rockin.github.io/ps2tek/#dmacio`):
    /// `INT1` is asserted when any status bit in `D_STAT[14:0]` (`CIS0..9`, `SIS`, `MEIS`) and its
    /// corresponding mask bit in `D_STAT[30:16]` (`CIM0..9`, `SIM`, `MEIM`) are both `1`, or when
    /// `BEIS` (bit 15) is `1`.
    #[inline(always)]
    pub const fn int1_pending(&self) -> bool {
        let status = self.d_stat & 0x7FFF;
        let mask = (self.d_stat >> 16) & 0x7FFF;
        (status & mask) != 0 || (self.d_stat & d_stat_bits::BEIS) != 0
    }

    /// Evaluate the `CPCOND0` condition signal tested by `BC0F` / `BC0T` / `BC0FL` / `BC0TL`.
    ///
    /// Primary source references:
    /// - `ps2tek` (`https://psi-rockin.github.io/ps2tek/#dmacio`):
    ///   `D_PCR` bits `0..=9` (`CPC0..CPC9`) enable channel completion status checks for `CPCOND0`.
    /// - `ps2autotests` (`local/ps2autotests/tests/dma/dmac/cpcond.cpp` & `cpcond.expected` lines 2..7):
    ///   `CPCOND0` is `1` (`true`) when every channel enabled in `D_PCR.CPC0..9` has its corresponding
    ///   `D_STAT.CIS0..9` bit set (`((!d_pcr | d_stat) & 0x3FF) == 0x3FF`).
    #[inline(always)]
    pub const fn cpcond0(&self) -> bool {
        ((!self.d_pcr | self.d_stat) & d_stat_bits::CIS_MASK) == d_stat_bits::CIS_MASK
    }

    /// Complete a scheduled DMA transfer on `channel` (`0..=9`), clearing `CHCR.STR` and setting `D_STAT.CIS[channel]`.
    #[inline]
    pub fn complete_channel(&mut self, channel: usize) {
        if let Some(ch) = self.channels.get_mut(channel) {
            ch.chcr &= !chcr_bits::STR;
            self.d_stat |= 1u32 << (channel as u32);
        }
    }

    /// Map a physical MMIO address in `0x1000_8000..=0x1000_DFFF` to `(channel_index, reg_offset)`.
    #[inline]
    pub const fn decode_channel_addr(paddr: u32) -> Option<(usize, u32)> {
        let base = paddr & 0xFFFF_FC00;
        let offset = paddr & 0x3FF;
        if offset > 0xFF {
            return None;
        }
        let ch = match base {
            0x1000_8000 => Some(dmac_ch::VIF0),
            0x1000_9000 => Some(dmac_ch::VIF1),
            0x1000_A000 => Some(dmac_ch::GIF),
            0x1000_B000 => Some(dmac_ch::FROM_IPU),
            0x1000_B400 => Some(dmac_ch::TO_IPU),
            0x1000_C000 => Some(dmac_ch::SIF0),
            0x1000_C400 => Some(dmac_ch::SIF1),
            0x1000_C800 => Some(dmac_ch::SIF2),
            0x1000_D000 => Some(dmac_ch::FROM_SPR),
            0x1000_D400 => Some(dmac_ch::TO_SPR),
            _ => None,
        };
        match ch {
            Some(idx) => Some((idx, offset)),
            None => None,
        }
    }

    /// Read a 32-bit DMAC register at `paddr` (`0x1000_8000..=0x1000_E060` or `0x1000_F520` / `0x1000_F590`).
    pub fn read32(&self, paddr: u32) -> u32 {
        match paddr {
            0x1000_8000..=0x1000_DFFF => {
                if let Some((ch_idx, offset)) = Self::decode_channel_addr(paddr) {
                    let ch = &self.channels[ch_idx];
                    match offset {
                        0x00 => ch.chcr,
                        0x10 => ch.madr,
                        0x20 => ch.qwc & 0xFFFF,
                        0x30 => ch.tadr,
                        0x40 => ch.asr0,
                        0x50 => ch.asr1,
                        0x80 => ch.sadr,
                        _ => 0,
                    }
                } else {
                    0
                }
            }
            0x1000_E000 => self.d_ctrl,
            0x1000_E010 => self.d_stat,
            0x1000_E020 => self.d_pcr,
            0x1000_E030 => self.d_sqwc,
            0x1000_E040 => self.d_rbsr,
            0x1000_E050 => self.d_rbor,
            0x1000_E060 => self.d_stadr,
            0x1000_F500 => self.d_f500,
            0x1000_F510 => self.d_f510,
            0x1000_F520 | 0x1000_F590 => self.d_enable,
            _ => 0,
        }
    }

    /// Write a 32-bit DMAC register at `paddr` (`0x1000_8000..=0x1000_E060` or `0x1000_F500` / `0x1000_F510` / `0x1000_F590`),
    /// starting and scheduling any triggered DMA transfer.
    pub fn write32(
        &mut self,
        paddr: u32,
        val: u32,
        ram: &mut [u8],
        scratchpad: &mut [u8],
        scheduler: &mut Scheduler,
    ) {
        match paddr {
            0x1000_8000..=0x1000_DFFF => {
                if let Some((ch_idx, offset)) = Self::decode_channel_addr(paddr) {
                    self.write_channel_reg(ch_idx, offset, val, ram, scratchpad, scheduler);
                }
            }
            0x1000_E000 => {
                let was_enabled = self.dma_enabled();
                self.d_ctrl = val;
                self.clear_channel_stalls();
                if !was_enabled && self.dma_enabled() {
                    self.resume_suspended_channels(ram, scratchpad, scheduler);
                }
            }
            0x1000_E010 => {
                // Low 16 bits (`0xE3FF`) are Write-1-to-Clear; high 16 bits (`0x63FF_0000`) are Write-1-to-Toggle
                // (`ps2tek` `https://psi-rockin.github.io/ps2tek/#dmacio` & `dma/dmac/cpcond.cpp` line 62).
                let clear_bits = val & d_stat_bits::STATUS_W1C_MASK;
                let toggle_bits = val & d_stat_bits::MASK_W1T_MASK;
                self.d_stat = (self.d_stat & !clear_bits) ^ toggle_bits;
            }
            0x1000_E020 => {
                self.d_pcr = val;
            }
            0x1000_E030 => {
                // `SQWC` (`bits 0..=7`) and `TQWC` (`bits 16..=23`) are 8-bit fields
                // (`ps2autotests` `dma/spr/interleave.expected` lines 240, 259, 299).
                self.d_sqwc = val & 0x00FF_00FF;
            }
            0x1000_E040 => {
                self.d_rbsr = val & !0xF;
                self.clear_channel_stalls();
            }
            0x1000_E050 => {
                self.d_rbor = val & !0xF;
                self.clear_channel_stalls();
            }
            0x1000_E060 => {
                self.d_stadr = val & !0xF;
                self.clear_channel_stalls();
            }
            0x1000_F500 => {
                self.d_f500 = val;
            }
            0x1000_F510 => {
                self.d_f510 = val;
            }
            0x1000_F520 => {
                // `D_ENABLER` is read-only (`ps2tek` `#dmacio`).
            }
            0x1000_F590 => {
                let was_enabled = self.dma_enabled();
                self.d_enable = val;
                if !was_enabled && self.dma_enabled() {
                    self.resume_suspended_channels(ram, scratchpad, scheduler);
                }
            }
            _ => {}
        }
    }

    /// Kick any channels whose `CHCR.STR` was set while DMAC was globally disabled/suspended,
    /// without resetting the cursor of FIFO channels paused mid-transfer (`phase != Idle`).
    fn resume_suspended_channels(
        &mut self,
        ram: &mut [u8],
        scratchpad: &mut [u8],
        scheduler: &mut Scheduler,
    ) {
        for ch_idx in 0..DMAC_CHANNEL_COUNT {
            if (self.channels[ch_idx].chcr & chcr_bits::STR) == 0 {
                continue;
            }
            let is_fifo_ch = ch_idx <= dmac_ch::SIF1;
            if is_fifo_ch && self.fifo_dma[ch_idx].phase != FifoDmaPhase::Idle {
                scheduler.cancel_by_kind(HardwareEventKind::DmacTick);
                scheduler.schedule(2, HardwareEventKind::DmacTick);
            } else {
                self.start_channel_transfer(ch_idx, ram, scratchpad, scheduler);
            }
        }
    }

    fn write_channel_reg(
        &mut self,
        ch_idx: usize,
        offset: u32,
        val: u32,
        ram: &mut [u8],
        scratchpad: &mut [u8],
        scheduler: &mut Scheduler,
    ) {
        match offset {
            0x00 => {
                let was_running = (self.channels[ch_idx].chcr & chcr_bits::STR) != 0;
                if was_running {
                    // `Play!` `Dmac_Channel.cpp` L85–92 (`FETCHED`, BSD-2-Clause):
                    // While `CHCR.STR == 1` (channel active), CPU writes to `Dn_CHCR` only update
                    // `STR` (bit 8), preserving `TAG` (`[31:16]`), `MOD`, `TIE`, `TTE`, `ASP`, and `DIR`.
                    let ch = &mut self.channels[ch_idx];
                    ch.chcr = (ch.chcr & !chcr_bits::STR) | (val & chcr_bits::STR);
                    if (ch.chcr & chcr_bits::STR) == 0 {
                        scheduler
                            .cancel_by_kind(HardwareEventKind::DmacChannelComplete(ch_idx as u8));
                        if ch_idx < self.fifo_dma.len() {
                            self.fifo_dma[ch_idx] = FifoDmaState::default();
                        }
                    } else if ch_idx <= dmac_ch::SIF1
                        && self.fifo_dma[ch_idx].phase != FifoDmaPhase::Idle
                    {
                        if self.dma_enabled() {
                            scheduler.cancel_by_kind(HardwareEventKind::DmacTick);
                            scheduler.schedule(2, HardwareEventKind::DmacTick);
                        }
                    } else {
                        self.start_channel_transfer(ch_idx, ram, scratchpad, scheduler);
                    }
                } else {
                    let ch = &mut self.channels[ch_idx];
                    ch.chcr = val & chcr_bits::WRITABLE_MASK;
                    if (ch.chcr & chcr_bits::STR) != 0 {
                        self.start_channel_transfer(ch_idx, ram, scratchpad, scheduler);
                    }
                }
            }
            0x10 => {
                // Channels 8 (`fromSPR`) and 9 (`toSPR`) ignore bit 31 (`0x8000_0000`, the SPR selection bit)
                // as well as low bits `0..=3` (`dma/spr/normal.expected` lines 21..27).
                let mask = if ch_idx == dmac_ch::FROM_SPR || ch_idx == dmac_ch::TO_SPR {
                    0x7FFF_FFF0
                } else {
                    !0xF
                };
                self.channels[ch_idx].madr = val & mask;
                if ch_idx == dmac_ch::FROM_SPR {
                    self.clear_channel_stalls();
                }
            }
            0x20 => {
                self.channels[ch_idx].qwc = val & 0xFFFF;
            }
            0x30 => {
                self.channels[ch_idx].tadr = val & !0xF;
                self.fifo_dma[ch_idx].stalled = false;
            }
            0x40 => {
                self.channels[ch_idx].asr0 = val & !0xF;
            }
            0x50 => {
                self.channels[ch_idx].asr1 = val & !0xF;
            }
            0x80 => {
                // `SADR` is a 14-bit quadword-aligned offset within the 16 KB Scratchpad (`& 0x3FF0`)
                // (`dma/spr/normal.expected` lines 3..19 & `dma/spr/chain.expected` lines 3..19).
                self.channels[ch_idx].sadr = val & 0x3FF0;
            }
            _ => {}
        }
    }

    /// Return `true` when EE DMAC master enable is active (`D_CTRL.DMAE == 1` and `D_ENABLE.CPND == 0`).
    #[inline(always)]
    pub const fn dma_enabled(&self) -> bool {
        (self.d_ctrl & d_ctrl_bits::DMAE) != 0 && (self.d_enable & (1 << 16)) == 0
    }

    /// Return `true` when channel `ch_idx` currently has `CHCR.STR == 1`.
    #[inline(always)]
    pub const fn is_channel_active(&self, ch_idx: usize) -> bool {
        ch_idx < DMAC_CHANNEL_COUNT && (self.channels[ch_idx].chcr & chcr_bits::STR) != 0
    }

    /// Return `true` when any FIFO channel (`VIF0`, `VIF1`, `GIF`, `fromIPU`, `toIPU`, `SIF0`, or `SIF1`)
    /// currently has `CHCR.STR == 1`.
    #[inline(always)]
    pub const fn has_active_fifo_transfer(&self) -> bool {
        ((self.channels[dmac_ch::VIF0].chcr
            | self.channels[dmac_ch::VIF1].chcr
            | self.channels[dmac_ch::GIF].chcr
            | self.channels[dmac_ch::FROM_IPU].chcr
            | self.channels[dmac_ch::TO_IPU].chcr
            | self.channels[dmac_ch::SIF0].chcr
            | self.channels[dmac_ch::SIF1].chcr)
            & chcr_bits::STR)
            != 0
    }

    #[inline]
    fn fifo_channel_can_step_inner<S: DmaFifoSink>(&self, ch_idx: usize, sink: &S) -> bool {
        let state = &self.fifo_dma[ch_idx];
        if state.stalled {
            return false;
        }
        let ch = &self.channels[ch_idx];
        match state.phase {
            FifoDmaPhase::Idle => false,
            FifoDmaPhase::ReadTag => true,
            FifoDmaPhase::SendTte { .. } => sink.supports_tte() && sink.can_accept_tte(),
            FifoDmaPhase::TransferData => ch.qwc == 0 || sink.can_accept_qwc(),
        }
    }

    /// Return `true` if `ch_idx` (`VIF0` or `VIF1`) is active and not currently blocked on VIF FIFO,
    /// `REFS`, or `GS -> EE` readback readiness (`D1 DIR == 0`, `VIF1_STAT.FDR == 1`, `GS_BUSDIR == 1`).
    #[inline]
    pub fn vif_channel_can_step(
        &self,
        ch_idx: usize,
        vif: &VifUnit,
        gs: &GsPrivilegedStub,
    ) -> bool {
        self.vif_channel_can_step_with_sink(ch_idx, vif, vif.fdr, gs)
    }

    /// Generic static-dispatch variant of [`Self::vif_channel_can_step`] supporting async `MTVU`.
    pub(crate) fn vif_channel_can_step_with_sink<S: DmaFifoSink>(
        &self,
        ch_idx: usize,
        sink: &S,
        vif1_fdr: bool,
        gs: &GsPrivilegedStub,
    ) -> bool {
        if !self.dma_enabled() || ch_idx > dmac_ch::VIF1 {
            return false;
        }
        let ch = &self.channels[ch_idx];
        if (ch.chcr & chcr_bits::STR) == 0 {
            return false;
        }
        if ch_idx == dmac_ch::VIF1 {
            if (ch.chcr & chcr_bits::DIR) == 0 {
                // Hardware `GS -> EE` Local-to-Host VRAM readback travels `GS -> GIF (BUSDIR=1) ->
                // VIF1 (FDR=1) -> DMAC D1 (DIR=0, MOD=0)` (`ps2tek` `#dmacio`, `Play! Vif1.cpp`, `FETCHED`).
                return vif1_fdr
                    && gs.busdir_gs_to_ee()
                    && ch.mode() == 0
                    && (ch.qwc == 0 || gs.is_local_to_host_active());
            }
            if vif1_fdr {
                return false;
            }
        }
        self.fifo_channel_can_step_inner(ch_idx, sink)
    }

    /// Return `true` if `D2` (`GIF` `PATH3`) is active and can transfer a beat to the `PATH3` FIFO.
    pub fn gif_channel_can_step(&self, gif: &GifUnit) -> bool {
        if !self.dma_enabled() {
            return false;
        }
        let ch = &self.channels[dmac_ch::GIF];
        if (ch.chcr & chcr_bits::STR) == 0 {
            return false;
        }
        // On PS2 hardware `D2` (`GIF`) is unidirectional `EE -> GS`; `CHCR.DIR` is ignored
        // (effective only on `VIF1` and `SIF2` per `ps2tek` `#dmacio` L1554–1555; `Play!`
        // `Dmac_Channel.cpp`, `FETCHED`).
        // `H-DMAC-GIF-TTE-01` (`GUESS`; matches `Play!` `GIF.cpp` L494–498): `D2` allows `TTE = 1`
        // in Source Chain mode and ignores DMAtag bits `64..127` (`GifUnit::supports_tte() == false`).
        if ch.mode() > 1 {
            return false;
        }
        self.fifo_channel_can_step_inner(dmac_ch::GIF, gif)
    }

    /// Return `true` if `D3` (`fromIPU`, `IPU_out_FIFO -> EE RAM/SPR`) is active and can pull a QWC.
    pub fn from_ipu_channel_can_step(&self, ipu: &IpuUnit) -> bool {
        if !self.dma_enabled() {
            return false;
        }
        let ch = &self.channels[dmac_ch::FROM_IPU];
        if (ch.chcr & chcr_bits::STR) == 0 || ch.mode() != 0 {
            return false;
        }
        ch.qwc == 0 || ipu.out_fifo_qwc() > 0
    }

    /// Return `true` if `D4` (`toIPU`, `EE RAM/SPR -> IPU_in_FIFO`) is active and can push a tag/QWC.
    pub fn to_ipu_channel_can_step(&self, ipu: &IpuUnit) -> bool {
        if !self.dma_enabled() {
            return false;
        }
        let ch = &self.channels[dmac_ch::TO_IPU];
        if (ch.chcr & chcr_bits::STR) == 0 || ch.mode() > 1 {
            return false;
        }
        self.fifo_channel_can_step_inner(dmac_ch::TO_IPU, ipu)
    }

    /// Advance `D3` (`fromIPU`, `0x1000_B000`) by at most one BUSCLK beat (`1` QWC from `IPU_out_FIFO`
    /// into EE RDRAM or Scratchpad via bit 31). Updates `D_STADR` when `D_CTRL.STS == 3` (`fromIPU`)
    /// and sets `D_STAT.CIS3` on completion (`ps2tek` `#dmacio`, `ps2sdk` `libmpeg_core.c` L618).
    pub fn step_from_ipu_channel(
        &mut self,
        ipu: &mut IpuUnit,
        ram: &mut [u8],
        scratchpad: &mut [u8],
    ) -> bool {
        if !self.dma_enabled() {
            return false;
        }
        let ch_idx = dmac_ch::FROM_IPU;
        if (self.channels[ch_idx].chcr & chcr_bits::STR) == 0 {
            self.fifo_dma[ch_idx] = FifoDmaState::default();
            return false;
        }
        if self.channels[ch_idx].mode() != 0 {
            return false;
        }
        let qwc_left = self.channels[ch_idx].qwc;
        if qwc_left == 0 {
            self.complete_channel(ch_idx);
            self.fifo_dma[ch_idx] = FifoDmaState::default();
            return true;
        }
        let Some(qwc) = ipu.pop_out_fifo_qwc() else {
            return false;
        };
        let dst_addr = self.channels[ch_idx].madr;
        write_dest_qwc(ram, scratchpad, dst_addr, qwc);
        if (dst_addr & 0x8000_0000) == 0 {
            self.mark_ram_dirty(dst_addr as usize);
        }

        let update_stadr_sts = ((self.d_ctrl & d_ctrl_bits::STS_MASK) >> 4) == 3;
        let (new_madr, done_qwc) = {
            let ch = &mut self.channels[ch_idx];
            let spr_bit = dst_addr & 0x8000_0000;
            ch.madr = spr_bit | (dst_addr.wrapping_add(16) & 0x7FFF_FFF0);
            ch.qwc = qwc_left - 1;
            (ch.madr & 0x7FFF_FFF0, ch.qwc == 0)
        };
        if update_stadr_sts {
            self.d_stadr = new_madr;
            self.clear_channel_stalls();
        }
        if done_qwc {
            self.complete_channel(ch_idx);
            self.fifo_dma[ch_idx] = FifoDmaState::default();
        }
        true
    }

    /// Advance `D4` (`toIPU`, `0x1000_B400`) by at most one BUSCLK beat (`1` source-chain tag or
    /// `1` QWC into `IPU_in_FIFO`), raising `D_STAT.CIS4` on completion.
    pub fn step_to_ipu_channel(
        &mut self,
        ipu: &mut IpuUnit,
        ram: &[u8],
        scratchpad: &[u8],
    ) -> bool {
        if !self.dma_enabled() {
            return false;
        }
        let ch = &self.channels[dmac_ch::TO_IPU];
        if (ch.chcr & chcr_bits::STR) == 0 {
            self.fifo_dma[dmac_ch::TO_IPU] = FifoDmaState::default();
            return false;
        }
        if ch.mode() > 1 {
            return false;
        }
        self.step_fifo_channel_inner(dmac_ch::TO_IPU, ipu, ram, scratchpad)
    }

    /// Return `true` if `D5` (`SIF0`, `IOP -> EE`) is active and has enough words in `sif0_fifo`
    /// to read a 2-word Destination Chain tag or a 4-word quadword.
    pub fn sif0_channel_can_step(&self, sif: &SifRegs) -> bool {
        if !self.dma_enabled() {
            return false;
        }
        let ch = &self.channels[dmac_ch::SIF0];
        if (ch.chcr & chcr_bits::STR) == 0 || ch.mode() > 1 {
            return false;
        }
        if ch.mode() == 0 {
            return ch.qwc == 0 || sif.sif0_len() >= 4;
        }
        match self.fifo_dma[dmac_ch::SIF0].phase {
            FifoDmaPhase::Idle | FifoDmaPhase::ReadTag => sif.sif0_len() >= 4,
            FifoDmaPhase::TransferData => ch.qwc == 0 || sif.sif0_len() >= 4,
            FifoDmaPhase::SendTte { .. } => false,
        }
    }

    /// Return `true` if `D6` (`SIF1`, `EE -> IOP`) is active and can push a tag/QWC into `sif1_fifo`.
    pub fn sif1_channel_can_step(&self, sif: &SifRegs) -> bool {
        if !self.dma_enabled() {
            return false;
        }
        let ch = &self.channels[dmac_ch::SIF1];
        if (ch.chcr & chcr_bits::STR) == 0 || ch.mode() > 1 {
            return false;
        }
        self.fifo_channel_can_step_inner(dmac_ch::SIF1, sif)
    }

    /// Advance `D5` (`SIF0`, `IOP -> EE`) by at most one BUSCLK beat (`1` destination tag or `1` QWC).
    ///
    /// Supports Destination Chain (`MOD == 1`, reading 2-word EE DMATags `[tag_lo, tag_addr]`
    /// pushed by IOP DMA Ch 9 into `sif0_fifo`) and Normal mode (`MOD == 0`). Updates `D_STADR`
    /// when `D_CTRL.STS == 1` (`SIF0`) and raises `D_STAT.CIS5` on completion.
    pub fn step_sif0_channel(
        &mut self,
        sif: &mut SifRegs,
        ram: &mut [u8],
        scratchpad: &mut [u8],
    ) -> bool {
        if !self.dma_enabled() {
            return false;
        }
        let ch_idx = dmac_ch::SIF0;
        if (self.channels[ch_idx].chcr & chcr_bits::STR) == 0 {
            self.fifo_dma[ch_idx] = FifoDmaState::default();
            return false;
        }
        let mode = self.channels[ch_idx].mode();
        if mode > 1 {
            return false;
        }
        if self.fifo_dma[ch_idx].phase == FifoDmaPhase::Idle {
            self.fifo_dma[ch_idx] = self.initial_fifo_dma_state(ch_idx);
        }

        let update_stadr_sts = ((self.d_ctrl & d_ctrl_bits::STS_MASK) >> 4) == 1;
        match self.fifo_dma[ch_idx].phase {
            FifoDmaPhase::Idle | FifoDmaPhase::SendTte { .. } => false,
            FifoDmaPhase::ReadTag => {
                if sif.sif0_len() < 4 {
                    return false;
                }
                let (Some(tag_lo), Some(tag_addr), Some(_pad0), Some(_pad1)) = (
                    sif.sif0_pop_word(),
                    sif.sif0_pop_word(),
                    sif.sif0_pop_word(),
                    sif.sif0_pop_word(),
                ) else {
                    return false;
                };
                let qwc = tag_lo & 0xFFFF;
                let tag_id = (tag_lo >> 28) & 0x7;
                let tag_irq = (tag_lo & (1 << 31)) != 0;

                let end_chain = {
                    let ch = &mut self.channels[ch_idx];
                    ch.chcr = (ch.chcr & !chcr_bits::TAG_MASK) | (tag_lo & chcr_bits::TAG_MASK);
                    ch.qwc = qwc;
                    ch.madr = tag_addr & 0xFFFF_FFF0;
                    tag_id == 7 || (ch.tie() && tag_irq)
                };
                if qwc == 0 && tag_id == 0 && update_stadr_sts {
                    self.d_stadr = self.channels[ch_idx].madr & 0x7FFF_FFF0;
                    self.clear_channel_stalls();
                }
                self.fifo_dma[ch_idx].chain_end = end_chain;
                self.finish_or_advance_after_tag(ch_idx, qwc, end_chain);
                true
            }
            FifoDmaPhase::TransferData => {
                let qwc_left = self.channels[ch_idx].qwc;
                if qwc_left == 0 {
                    if self.fifo_dma[ch_idx].chain_end {
                        self.complete_channel(ch_idx);
                        self.fifo_dma[ch_idx] = FifoDmaState::default();
                    } else {
                        self.fifo_dma[ch_idx].phase = FifoDmaPhase::ReadTag;
                    }
                    return true;
                }
                if sif.sif0_len() < 4 {
                    return false;
                }
                let (Some(w0), Some(w1), Some(w2), Some(w3)) = (
                    sif.sif0_pop_word(),
                    sif.sif0_pop_word(),
                    sif.sif0_pop_word(),
                    sif.sif0_pop_word(),
                ) else {
                    return false;
                };
                let qwc = ps2_common::Reg128::from_u32x4(w0, w1, w2, w3);
                let dst_addr = self.channels[ch_idx].madr;
                write_dest_qwc(ram, scratchpad, dst_addr, qwc);
                if (dst_addr & 0x8000_0000) == 0 {
                    self.mark_ram_dirty(dst_addr as usize);
                }

                let (is_cnts_or_normal, new_madr, done_qwc) = {
                    let ch = &mut self.channels[ch_idx];
                    let spr_bit = dst_addr & 0x8000_0000;
                    ch.madr = spr_bit | (dst_addr.wrapping_add(16) & 0x7FFF_FFF0);
                    ch.qwc = qwc_left - 1;
                    let cnts = mode == 0 || ((ch.chcr >> 28) & 0x7) == 0;
                    (cnts, ch.madr & 0x7FFF_FFF0, ch.qwc == 0)
                };
                if update_stadr_sts && is_cnts_or_normal {
                    self.d_stadr = new_madr;
                    self.clear_channel_stalls();
                }
                if done_qwc {
                    if self.fifo_dma[ch_idx].chain_end {
                        self.complete_channel(ch_idx);
                        self.fifo_dma[ch_idx] = FifoDmaState::default();
                    } else {
                        self.fifo_dma[ch_idx].phase = FifoDmaPhase::ReadTag;
                    }
                }
                true
            }
        }
    }

    /// Advance `D6` (`SIF1`, `EE -> IOP`) by at most one BUSCLK beat (`1` source-chain tag, `TTE`, or `1` QWC).
    pub fn step_sif1_channel(&mut self, sif: &mut SifRegs, ram: &[u8], scratchpad: &[u8]) -> bool {
        if !self.dma_enabled() {
            return false;
        }
        let ch = &self.channels[dmac_ch::SIF1];
        if (ch.chcr & chcr_bits::STR) == 0 {
            self.fifo_dma[dmac_ch::SIF1] = FifoDmaState::default();
            return false;
        }
        if ch.mode() > 1 {
            return false;
        }
        self.step_fifo_channel_inner(dmac_ch::SIF1, sif, ram, scratchpad)
    }

    /// Advance `ch_idx` (`dmac_ch::VIF0` or `dmac_ch::VIF1`) by at most one BUSCLK beat (`1` tag or `1` QWC).
    ///
    /// For `D1` (`VIF1`) with `CHCR.DIR == 0`, `VIF1_STAT.FDR == 1`, and `GS_BUSDIR == 1`, pulls
    /// `1` QWC per BUSCLK (`2` EE cycles) from [`GsPrivilegedStub::read_local_to_host_qwc`] into EE
    /// RDRAM or Scratchpad (bit 31) and raises `D_STAT.CIS1` on completion.
    ///
    /// Returns `true` if the channel advanced or completed (so another BUSCLK tick may be needed),
    /// or `false` if blocked (DMAC disabled/suspended, VIF FIFO full, `REFS` stall, or GS readback not ready).
    #[inline]
    pub fn step_vif_channel(
        &mut self,
        ch_idx: usize,
        vif: &mut VifUnit,
        gs: &mut GsPrivilegedStub,
        ram: &mut [u8],
        scratchpad: &mut [u8],
    ) -> bool {
        let vif1_fdr = vif.fdr;
        self.step_vif_channel_with_sink(ch_idx, vif, vif1_fdr, gs, ram, scratchpad)
    }

    /// Generic static-dispatch variant of [`Self::step_vif_channel`] supporting async `MTVU`.
    pub(crate) fn step_vif_channel_with_sink<S: DmaFifoSink>(
        &mut self,
        ch_idx: usize,
        sink: &mut S,
        vif1_fdr: bool,
        gs: &mut GsPrivilegedStub,
        ram: &mut [u8],
        scratchpad: &mut [u8],
    ) -> bool {
        if !self.dma_enabled() || ch_idx > dmac_ch::VIF1 {
            return false;
        }
        if (self.channels[ch_idx].chcr & chcr_bits::STR) == 0 {
            self.fifo_dma[ch_idx] = FifoDmaState::default();
            return false;
        }
        if ch_idx == dmac_ch::VIF1 {
            if (self.channels[ch_idx].chcr & chcr_bits::DIR) == 0 {
                if !vif1_fdr || !gs.busdir_gs_to_ee() || self.channels[ch_idx].mode() != 0 {
                    return false;
                }
                return self.step_gs_readback_channel(dmac_ch::VIF1, gs, ram, scratchpad);
            }
            if vif1_fdr {
                return false;
            }
        }
        self.step_fifo_channel_inner(ch_idx, sink, ram, scratchpad)
    }

    /// Pull one 128-bit quadword from an active GS `Local -> Host` (`TRXDIR == 1`) transfer into
    /// EE RDRAM or Scratchpad (when `MADR` bit 31 is set), advancing `MADR += 16` and `QWC -= 1`.
    fn step_gs_readback_channel(
        &mut self,
        ch_idx: usize,
        gs: &mut GsPrivilegedStub,
        ram: &mut [u8],
        scratchpad: &mut [u8],
    ) -> bool {
        let qwc_left = self.channels[ch_idx].qwc;
        if qwc_left == 0 {
            self.complete_channel(ch_idx);
            self.fifo_dma[ch_idx] = FifoDmaState::default();
            return true;
        }
        let Some(qwc) = gs.read_local_to_host_qwc() else {
            return false;
        };
        let dst_addr = self.channels[ch_idx].madr;
        write_dest_qwc(ram, scratchpad, dst_addr, qwc);
        if (dst_addr & 0x8000_0000) == 0 {
            self.mark_ram_dirty(dst_addr as usize);
        }

        let ch = &mut self.channels[ch_idx];
        let spr_bit = dst_addr & 0x8000_0000;
        ch.madr = spr_bit | (dst_addr.wrapping_add(16) & 0x7FFF_FFF0);
        ch.qwc = qwc_left - 1;
        if ch.qwc == 0 {
            self.complete_channel(ch_idx);
            self.fifo_dma[ch_idx] = FifoDmaState::default();
        }
        true
    }

    /// Advance `D2` (`GIF` `PATH3`) by at most one BUSCLK beat (`1` source-chain tag or `1` QWC).
    pub fn step_gif_channel(&mut self, gif: &mut GifUnit, ram: &[u8], scratchpad: &[u8]) -> bool {
        if !self.dma_enabled() {
            return false;
        }
        let ch = &self.channels[dmac_ch::GIF];
        if (ch.chcr & chcr_bits::STR) == 0 {
            self.fifo_dma[dmac_ch::GIF] = FifoDmaState::default();
            return false;
        }
        // On PS2 hardware `D2` (`GIF`) is unidirectional `EE -> GS`; `CHCR.DIR` is ignored
        // (effective only on `VIF1` and `SIF2` per `ps2tek` `#dmacio` L1554–1555; `Play!`
        // `Dmac_Channel.cpp`, `FETCHED`).
        // `H-DMAC-GIF-TTE-01` (`GUESS`; matches `Play!` `GIF.cpp` L494–498): `D2` allows `TTE = 1`
        // in Source Chain mode and ignores DMAtag bits `64..127` (`GifUnit::supports_tte() == false`).
        if ch.mode() > 1 {
            return false;
        }
        gif.on_path3_dma_start();
        let progressed = self.step_fifo_channel_inner(dmac_ch::GIF, gif, ram, scratchpad);
        if (self.channels[dmac_ch::GIF].chcr & chcr_bits::STR) == 0 {
            gif.on_path3_dma_end();
        }
        progressed
    }

    fn step_fifo_channel_inner<S: DmaFifoSink>(
        &mut self,
        ch_idx: usize,
        sink: &mut S,
        ram: &[u8],
        scratchpad: &[u8],
    ) -> bool {
        // Recover phase if channel was already busy (`STR == 1`) before `start_channel_transfer` ran.
        if self.fifo_dma[ch_idx].phase == FifoDmaPhase::Idle {
            self.fifo_dma[ch_idx] = self.initial_fifo_dma_state(ch_idx);
        }

        match self.fifo_dma[ch_idx].phase {
            FifoDmaPhase::Idle => false,
            FifoDmaPhase::ReadTag => {
                let tag_tadr = self.channels[ch_idx].tadr;
                match self.step_source_chain_tag(ch_idx, true, ram, scratchpad) {
                    SourceChainTagStep::Stalled => {
                        self.fifo_dma[ch_idx].stalled = true;
                        false
                    }
                    SourceChainTagStep::Advanced {
                        tte_lo,
                        tte_hi,
                        qwc,
                        end_chain,
                        madr_in_mfifo,
                    } => {
                        self.fifo_dma[ch_idx].stalled = false;
                        self.fifo_dma[ch_idx].chain_end = end_chain;
                        self.fifo_dma[ch_idx].madr_in_mfifo = madr_in_mfifo;
                        let mut pushed_tte_inline = false;
                        if sink.supports_tte() && self.channels[ch_idx].tte() {
                            if sink.can_accept_tte() {
                                sink.push_dma_tte(tte_lo, tte_hi);
                                pushed_tte_inline = true;
                                self.finish_or_advance_after_tag(ch_idx, qwc, end_chain);
                            } else {
                                self.fifo_dma[ch_idx].phase = FifoDmaPhase::SendTte {
                                    lo: tte_lo,
                                    hi: tte_hi,
                                };
                            }
                        } else {
                            if ch_idx == dmac_ch::GIF && self.channels[ch_idx].tte() {
                                let tag_id = ((self.channels[ch_idx].chcr >> 28) & 0x7) as u8;
                                let upper64 = u64::from(tte_lo) | (u64::from(tte_hi) << 32);
                                tracing::debug!(
                                    tadr = format_args!("0x{tag_tadr:08X}"),
                                    tag_id,
                                    qwc,
                                    upper64 = format_args!("0x{upper64:016X}"),
                                    "DMAC D2 (GIF) Source Chain TTE=1 tag ignored upper 64 bits (H-DMAC-GIF-TTE-01)"
                                );
                                self.gif_tte_tags_total = self.gif_tte_tags_total.saturating_add(1);
                                if self.gif_tte_tags_len < MAX_RECORDED_GIF_TTE_TAGS {
                                    self.gif_tte_tags[self.gif_tte_tags_len] = GifTteTagRecord {
                                        tadr: tag_tadr,
                                        tag_id,
                                        qwc: qwc as u16,
                                        upper64,
                                    };
                                    self.gif_tte_tags_len += 1;
                                }
                            }
                            self.finish_or_advance_after_tag(ch_idx, qwc, end_chain);
                        }
                        if ch_idx == dmac_ch::SIF1 && self.sif1_trace_enabled {
                            let ch = &self.channels[ch_idx];
                            let tag_id = ((ch.chcr >> 28) & 0x7) as u8;
                            let tag_irq = (ch.chcr & (1 << 31)) != 0;
                            self.last_sif1_trace = Some(Sif1EeStepTrace::ChainTag {
                                tadr: tag_tadr,
                                tag_id,
                                qwc: qwc as u16,
                                madr: ch.madr,
                                next_tadr: ch.tadr,
                                tte: ch.tte(),
                                tag_irq,
                                end_chain,
                                tte_lo,
                                tte_hi,
                                pushed_tte_inline,
                            });
                        }
                        true
                    }
                }
            }
            FifoDmaPhase::SendTte { lo, hi } => {
                if !sink.supports_tte() || !sink.can_accept_tte() {
                    return false;
                }
                sink.push_dma_tte(lo, hi);
                if ch_idx == dmac_ch::SIF1 && self.sif1_trace_enabled {
                    self.last_sif1_trace = Some(Sif1EeStepTrace::PushTte { lo, hi });
                }
                let qwc = self.channels[ch_idx].qwc;
                let end_chain = self.fifo_dma[ch_idx].chain_end;
                self.finish_or_advance_after_tag(ch_idx, qwc, end_chain);
                true
            }
            FifoDmaPhase::TransferData => {
                let qwc_left = self.channels[ch_idx].qwc;
                if qwc_left == 0 {
                    if self.fifo_dma[ch_idx].chain_end {
                        self.complete_channel(ch_idx);
                        self.fifo_dma[ch_idx] = FifoDmaState::default();
                    } else {
                        self.fifo_dma[ch_idx].phase = FifoDmaPhase::ReadTag;
                    }
                    return true;
                }
                if !sink.can_accept_qwc() {
                    return false;
                }
                let wrap_data = self.is_mfifo_drain(ch_idx) && self.fifo_dma[ch_idx].madr_in_mfifo;
                let src_addr = if wrap_data {
                    let wrapped = self.wrap_mfifo(self.channels[ch_idx].madr);
                    let d8_madr = self.wrap_mfifo(self.channels[dmac_ch::FROM_SPR].madr);
                    if wrapped == d8_madr {
                        self.d_stat |= d_stat_bits::MEIS;
                        self.fifo_dma[ch_idx].stalled = true;
                        return false;
                    }
                    wrapped
                } else {
                    self.channels[ch_idx].madr
                };
                self.fifo_dma[ch_idx].stalled = false;
                let qwc_bytes = read_source_qwc(ram, scratchpad, src_addr, !wrap_data);
                let qwc = ps2_common::Reg128::from_u128(u128::from_le_bytes(qwc_bytes));
                sink.push_dma_qwc(qwc);
                if ch_idx == dmac_ch::SIF1 && self.sif1_trace_enabled {
                    self.last_sif1_trace = Some(Sif1EeStepTrace::PushQwc);
                }

                let next_madr = if wrap_data {
                    self.wrap_mfifo(src_addr.wrapping_add(16))
                } else {
                    // Preserve bit 31 Scratchpad selector across sequential QWC increments.
                    let spr_bit = src_addr & 0x8000_0000;
                    spr_bit | (src_addr.wrapping_add(16) & 0x7FFF_FFF0)
                };
                let ch = &mut self.channels[ch_idx];
                ch.madr = next_madr;
                ch.qwc = qwc_left - 1;
                if ch.qwc == 0 {
                    if self.fifo_dma[ch_idx].chain_end {
                        self.complete_channel(ch_idx);
                        self.fifo_dma[ch_idx] = FifoDmaState::default();
                    } else {
                        self.fifo_dma[ch_idx].phase = FifoDmaPhase::ReadTag;
                    }
                }
                true
            }
        }
    }

    #[inline]
    fn finish_or_advance_after_tag(&mut self, ch_idx: usize, qwc: u32, end_chain: bool) {
        if qwc > 0 {
            self.fifo_dma[ch_idx].phase = FifoDmaPhase::TransferData;
        } else if end_chain {
            self.complete_channel(ch_idx);
            self.fifo_dma[ch_idx] = FifoDmaState::default();
        } else {
            self.fifo_dma[ch_idx].phase = FifoDmaPhase::ReadTag;
        }
    }

    /// Derive whether a Source Chain transfer starting/resuming with `QWC > 0` ends after
    /// draining the remaining quadwords, based on `CHCR[31:16]` (`TAG`)
    /// (`ps2tek` `#dmactags` L1764–1768, `FETCHED`): `REFE` (`0`), `END` (`7`), or `TIE && IRQ`.
    #[inline(always)]
    const fn source_chain_end_from_chcr(ch: &DmaChannel) -> bool {
        let tag_id = (ch.chcr >> 28) & 0x7;
        let tag_irq = (ch.chcr & (1 << 31)) != 0;
        tag_id == 0 || tag_id == 7 || (ch.tie() && tag_irq)
    }

    /// Derive whether a Destination Chain transfer (`D5` `SIF0` or `D8` `fromSPR`) starting/resuming
    /// with `QWC > 0` ends after draining the remaining quadwords, based on `CHCR[31:16]` (`TAG`)
    /// (`Play!` `Dmac_Channel.cpp` L466–508 & `ps2tek` `#dmactags`, `FETCHED`): `END` (`7`) or `TIE && IRQ`.
    #[inline(always)]
    const fn dest_chain_end_from_chcr(ch: &DmaChannel) -> bool {
        let tag_id = (ch.chcr >> 28) & 0x7;
        let tag_irq = (ch.chcr & (1 << 31)) != 0;
        tag_id == 7 || (ch.tie() && tag_irq)
    }

    /// Compute the initial [`FifoDmaState`] when starting or resuming a FIFO channel (`D0..=D6`).
    ///
    /// In Chain mode (`MOD == 1`) with `QWC > 0`, drains the remaining quadwords before fetching
    /// the next tag and derives `chain_end` from `CHCR[31:16]` (`ps2tek` `#dmactags` L1764–1768,
    /// `Play!` `Dmac_Channel.cpp` L96–101 & L466–508, `FETCHED`).
    #[inline]
    fn initial_fifo_dma_state(&self, ch_idx: usize) -> FifoDmaState {
        let ch = &self.channels[ch_idx];
        let is_chain = ch.mode() == 1;
        if !is_chain {
            return FifoDmaState {
                phase: FifoDmaPhase::TransferData,
                chain_end: true,
                madr_in_mfifo: false,
                stalled: false,
            };
        }
        if ch.qwc > 0 {
            let is_dest_chain = ch_idx == dmac_ch::SIF0;
            let chain_end = if is_dest_chain {
                Self::dest_chain_end_from_chcr(ch)
            } else {
                Self::source_chain_end_from_chcr(ch)
            };
            let tag_id = (ch.chcr >> 28) & 0x7;
            // `ps2tek` `#dmacmfifo` L1782 (`FETCHED`): for an MFIFO drain channel, `MADR`
            // wraps inside the MFIFO ring unless the active tag is indirect (`REFE`/`REF`/`REFS`).
            let madr_in_mfifo =
                !is_dest_chain && self.is_mfifo_drain(ch_idx) && !matches!(tag_id, 0 | 3 | 4);
            FifoDmaState {
                phase: FifoDmaPhase::TransferData,
                chain_end,
                madr_in_mfifo,
                stalled: false,
            }
        } else {
            FifoDmaState {
                phase: FifoDmaPhase::ReadTag,
                chain_end: false,
                madr_in_mfifo: false,
                stalled: false,
            }
        }
    }

    fn start_channel_transfer(
        &mut self,
        ch_idx: usize,
        ram: &mut [u8],
        scratchpad: &mut [u8],
        scheduler: &mut Scheduler,
    ) {
        if ch_idx <= dmac_ch::SIF1 {
            self.fifo_dma[ch_idx] = self.initial_fifo_dma_state(ch_idx);
        }

        // Check master DMA enable (`D_CTRL.DMAE`) and master suspend (`D_ENABLE.CPND` bit 16).
        if !self.dma_enabled() {
            return;
        }

        // Cancel any previously scheduled completion event for this channel.
        scheduler.cancel_by_kind(HardwareEventKind::DmacChannelComplete(ch_idx as u8));

        match ch_idx {
            dmac_ch::VIF0 | dmac_ch::VIF1 => {
                let ch = &self.channels[ch_idx];
                // On `VIF1`, `DIR == 0` (`GS -> EE` VRAM readback) is supported in Normal mode (`MOD == 0`).
                if ch_idx == dmac_ch::VIF1 && (ch.chcr & chcr_bits::DIR) == 0 && ch.mode() != 0 {
                    self.fifo_dma[ch_idx] = FifoDmaState::default();
                    self.unimplemented_transfer = Some(UnimplementedDmaTransfer {
                        channel: ch_idx as u8,
                        channel_name: DmaChannel::name(ch_idx),
                        chcr: ch.chcr,
                        madr: ch.madr,
                        qwc: ch.qwc,
                        tadr: ch.tadr,
                    });
                    return;
                }
                // Scheduler-driven 1 QWC per BUSCLK (2 EE cycles): transfer runs incrementally
                // in `step_vif_channel` and honors VIF FIFO backpressure mid-packet.
                scheduler.cancel_by_kind(HardwareEventKind::DmacTick);
                scheduler.schedule(2, HardwareEventKind::DmacTick);
            }
            dmac_ch::GIF => {
                let ch = &self.channels[ch_idx];
                // On PS2 hardware `D2` (`GIF`) is unidirectional `EE -> GS`: `CHCR.DIR` is ignored
                // (effective only on `VIF1` and `SIF2` per `ps2tek` `#dmacio` L1554–1555 and `Play!`
                // `Dmac_Channel.cpp`, `FETCHED`; `GS -> EE` readback uses `D1`).
                // `H-DMAC-GIF-TTE-01` (`GUESS`; matches `Play!` `GIF.cpp` L494–498): `TTE = 1` in
                // Source Chain mode (`chcr = 0x0000_0145`, issued by retail `PS2LOGO`) is permitted
                // and ignores DMAtag bits `64..127` while logging them for verification.
                if ch.mode() > 1 {
                    self.fifo_dma[ch_idx] = FifoDmaState::default();
                    self.unimplemented_transfer = Some(UnimplementedDmaTransfer {
                        channel: ch_idx as u8,
                        channel_name: DmaChannel::name(ch_idx),
                        chcr: ch.chcr,
                        madr: ch.madr,
                        qwc: ch.qwc,
                        tadr: ch.tadr,
                    });
                    return;
                }
                scheduler.cancel_by_kind(HardwareEventKind::DmacTick);
                scheduler.schedule(2, HardwareEventKind::DmacTick);
            }
            dmac_ch::FROM_IPU => {
                let ch = &self.channels[ch_idx];
                // `fromIPU` (`D3`) supports Normal mode (`MOD == 0`) only (`ps2tek` `#dmacio`,
                // `libmpeg_core.c` L620, `Play!` `DMAC.cpp`).
                if ch.mode() != 0 {
                    self.fifo_dma[ch_idx] = FifoDmaState::default();
                    self.unimplemented_transfer = Some(UnimplementedDmaTransfer {
                        channel: ch_idx as u8,
                        channel_name: DmaChannel::name(ch_idx),
                        chcr: ch.chcr,
                        madr: ch.madr,
                        qwc: ch.qwc,
                        tadr: ch.tadr,
                    });
                    return;
                }
                scheduler.cancel_by_kind(HardwareEventKind::DmacTick);
                scheduler.schedule(2, HardwareEventKind::DmacTick);
            }
            dmac_ch::TO_IPU => {
                let ch = &self.channels[ch_idx];
                if ch.mode() > 1 {
                    self.fifo_dma[ch_idx] = FifoDmaState::default();
                    self.unimplemented_transfer = Some(UnimplementedDmaTransfer {
                        channel: ch_idx as u8,
                        channel_name: DmaChannel::name(ch_idx),
                        chcr: ch.chcr,
                        madr: ch.madr,
                        qwc: ch.qwc,
                        tadr: ch.tadr,
                    });
                    return;
                }
                scheduler.cancel_by_kind(HardwareEventKind::DmacTick);
                scheduler.schedule(2, HardwareEventKind::DmacTick);
            }
            dmac_ch::SIF0 | dmac_ch::SIF1 => {
                let ch = &self.channels[ch_idx];
                if ch.mode() > 1 {
                    self.fifo_dma[ch_idx] = FifoDmaState::default();
                    self.unimplemented_transfer = Some(UnimplementedDmaTransfer {
                        channel: ch_idx as u8,
                        channel_name: DmaChannel::name(ch_idx),
                        chcr: ch.chcr,
                        madr: ch.madr,
                        qwc: ch.qwc,
                        tadr: ch.tadr,
                    });
                    return;
                }
                scheduler.cancel_by_kind(HardwareEventKind::DmacTick);
                scheduler.schedule(2, HardwareEventKind::DmacTick);
            }
            dmac_ch::FROM_SPR => {
                let (bus_cycles, stalled) = self.execute_from_spr(ram, scratchpad);
                if !stalled {
                    // Schedule completion at 2 EE cycles per BUSCLK (`ps2tek` `#dmac`).
                    let ee_cycles = u64::from(bus_cycles.max(1)) * 2;
                    scheduler.schedule(
                        ee_cycles,
                        HardwareEventKind::DmacChannelComplete(ch_idx as u8),
                    );
                }
            }
            dmac_ch::TO_SPR => {
                let (bus_cycles, stalled) = self.execute_to_spr(ram, scratchpad);
                if !stalled {
                    let ee_cycles = u64::from(bus_cycles.max(1)) * 2;
                    scheduler.schedule(
                        ee_cycles,
                        HardwareEventKind::DmacChannelComplete(ch_idx as u8),
                    );
                }
            }
            _ => {
                // Channel 7 (`SIF2`) is not yet wired; record an explicit unimplemented-transfer error.
                let ch = &self.channels[ch_idx];
                self.unimplemented_transfer = Some(UnimplementedDmaTransfer {
                    channel: ch_idx as u8,
                    channel_name: DmaChannel::name(ch_idx),
                    chcr: ch.chcr,
                    madr: ch.madr,
                    qwc: ch.qwc,
                    tadr: ch.tadr,
                });
            }
        }
    }

    /// Execute `D8` (`fromSPR`: Scratchpad -> RDRAM) in Normal (`0`), Destination Chain (`1`),
    /// or Interleave (`2`) mode. Returns `(bus_cycles, stalled)`.
    fn execute_from_spr(&mut self, ram: &mut [u8], scratchpad: &mut [u8]) -> (u32, bool) {
        let mode = self.channels[dmac_ch::FROM_SPR].mode();
        let update_stadr = ((self.d_ctrl & d_ctrl_bits::STS_MASK) >> 4) == 2;

        match mode {
            // Normal mode (`MOD == 0`)
            0 => {
                let count = self.channels[dmac_ch::FROM_SPR].qwc & 0xFFFF;
                self.transfer_slice_from_spr(count, ram, scratchpad, update_stadr);
                (count.max(1), false)
            }
            // Destination Chain mode (`MOD == 1`, `ps2tek` `#dmactags`, `Play!` `Dmac_Channel.cpp` L466–508)
            1 => {
                let mut total_bus_cycles = 0u32;
                let initial_qwc = self.channels[dmac_ch::FROM_SPR].qwc & 0xFFFF;
                if initial_qwc > 0 {
                    let ch = &self.channels[dmac_ch::FROM_SPR];
                    let is_cnts = ((ch.chcr >> 28) & 0x7) == 0;
                    let end_after_resume = Self::dest_chain_end_from_chcr(ch);
                    self.transfer_slice_from_spr(
                        initial_qwc,
                        ram,
                        scratchpad,
                        update_stadr && is_cnts,
                    );
                    total_bus_cycles = total_bus_cycles.saturating_add(initial_qwc);
                    if end_after_resume {
                        return (total_bus_cycles.max(1), false);
                    }
                }
                for _ in 0..MAX_CHAIN_TAGS_PER_TRANSFER {
                    let sadr = (self.channels[dmac_ch::FROM_SPR].sadr & 0x3FF0) as usize;
                    let tag_lo = read_le_u32(scratchpad, sadr);
                    let tag_addr = read_le_u32(scratchpad, sadr + 4);
                    self.channels[dmac_ch::FROM_SPR].sadr =
                        (self.channels[dmac_ch::FROM_SPR].sadr.wrapping_add(16)) & 0x3FF0;

                    let qwc = tag_lo & 0xFFFF;
                    let tag_id = (tag_lo >> 28) & 0x7;
                    let tag_irq = (tag_lo & (1 << 31)) != 0;

                    let ch = &mut self.channels[dmac_ch::FROM_SPR];
                    ch.chcr = (ch.chcr & !chcr_bits::TAG_MASK) | (tag_lo & chcr_bits::TAG_MASK);
                    ch.qwc = qwc;
                    ch.madr = tag_addr & 0x7FFF_FFF0;

                    // Tag IDs on `fromSPR` (`ps2tek` `#dmactags`):
                    // 0 = CNTS (transfers QWC quadwords and updates D_STADR if STS == fromSPR)
                    // 1 = CNT  (transfers QWC quadwords)
                    // 7 = END  (transfers QWC quadwords and finishes chain)
                    let is_cnts = tag_id == 0;
                    self.transfer_slice_from_spr(qwc, ram, scratchpad, update_stadr && is_cnts);
                    total_bus_cycles = total_bus_cycles.saturating_add(1 + qwc);

                    let stop_on_irq = self.channels[dmac_ch::FROM_SPR].tie() && tag_irq;
                    if tag_id == 7 || stop_on_irq {
                        break;
                    }
                }
                (total_bus_cycles.max(1), false)
            }
            // Interleave mode (`MOD == 2`, `dma/spr/interleave.expected`)
            2 => {
                let sqwc = self.d_sqwc & 0xFF;
                let tqwc = (self.d_sqwc >> 16) & 0xFF;
                let mut remaining = self.channels[dmac_ch::FROM_SPR].qwc & 0xFFFF;
                let total_qwc = remaining;

                if tqwc == 0 {
                    self.transfer_slice_from_spr(remaining, ram, scratchpad, update_stadr);
                } else {
                    while remaining > 0 {
                        let slice = remaining.min(tqwc);
                        self.transfer_slice_from_spr(slice, ram, scratchpad, update_stadr);
                        remaining -= slice;
                        // Advance MADR by `SQWC * 16` at the end of every TQWC slice
                        // (`ps2autotests` `dma/spr/interleave.expected`).
                        let skip_bytes = sqwc.wrapping_mul(16);
                        let ch = &mut self.channels[dmac_ch::FROM_SPR];
                        ch.madr = ch.madr.wrapping_add(skip_bytes) & 0x7FFF_FFF0;
                    }
                }
                (total_qwc.max(1), false)
            }
            _ => (1, false),
        }
    }

    /// Execute `D9` (`toSPR`: RDRAM -> Scratchpad) in Normal (`0`), Source Chain (`1`),
    /// or Interleave (`2`) mode. Returns `(bus_cycles, stalled)`.
    fn execute_to_spr(&mut self, ram: &[u8], scratchpad: &mut [u8]) -> (u32, bool) {
        let mode = self.channels[dmac_ch::TO_SPR].mode();

        match mode {
            // Normal mode (`MOD == 0`)
            0 => {
                let count = self.channels[dmac_ch::TO_SPR].qwc & 0xFFFF;
                self.transfer_slice_to_spr(count, ram, scratchpad);
                (count.max(1), false)
            }
            // Source Chain mode (`MOD == 1`, `ps2tek` `#dmactags`, `dma/dmac/tagintr.expected`, `dma/spr/chain.expected`)
            1 => self.execute_source_chain_to_spr(ram, scratchpad),
            // Interleave mode (`MOD == 2`, `dma/spr/interleave.expected`)
            2 => {
                let sqwc = self.d_sqwc & 0xFF;
                let tqwc = (self.d_sqwc >> 16) & 0xFF;
                let mut remaining = self.channels[dmac_ch::TO_SPR].qwc & 0xFFFF;
                let total_qwc = remaining;

                if tqwc == 0 {
                    self.transfer_slice_to_spr(remaining, ram, scratchpad);
                } else {
                    while remaining > 0 {
                        let slice = remaining.min(tqwc);
                        self.transfer_slice_to_spr(slice, ram, scratchpad);
                        remaining -= slice;
                        // Advance MADR by `SQWC * 16` at the end of every TQWC slice
                        // (`ps2autotests` `dma/spr/interleave.expected`).
                        let skip_bytes = sqwc.wrapping_mul(16);
                        let ch = &mut self.channels[dmac_ch::TO_SPR];
                        ch.madr = ch.madr.wrapping_add(skip_bytes) & 0x7FFF_FFF0;
                    }
                }
                (total_qwc.max(1), false)
            }
            _ => (1, false),
        }
    }

    /// Shared Source Chain tag walker used by `toSPR` (`D9`), `VIF0` (`D0`), `VIF1` (`D1`),
    /// `GIF` (`D2`), `toIPU` (`D4`), and `SIF1` (`D6`), including MFIFO ring-buffer drain
    /// (`D_CTRL.MFD`, `D_RBSR`, `D_RBOR`, `D_STAT.MEIS`) and `REFS` stall control (`D_CTRL.STD`,
    /// `D_STADR`, `D_STAT.SIS`).
    fn step_source_chain_tag(
        &mut self,
        ch_idx: usize,
        allow_spr_src: bool,
        ram: &[u8],
        scratchpad: &[u8],
    ) -> SourceChainTagStep {
        let is_mfifo = self.is_mfifo_drain(ch_idx);
        let d8_madr = if is_mfifo {
            self.wrap_mfifo(self.channels[dmac_ch::FROM_SPR].madr)
        } else {
            0
        };
        let addr_mask = if allow_spr_src && !is_mfifo {
            0xFFFF_FFF0
        } else {
            0x7FFF_FFF0
        };
        let tadr = if is_mfifo {
            let wrapped = self.wrap_mfifo(self.channels[ch_idx].tadr);
            self.channels[ch_idx].tadr = wrapped;
            if wrapped == d8_madr {
                self.d_stat |= d_stat_bits::MEIS;
                return SourceChainTagStep::Stalled;
            }
            wrapped
        } else {
            self.channels[ch_idx].tadr & addr_mask
        };
        let tag_bytes = read_source_qwc(ram, scratchpad, tadr, allow_spr_src && !is_mfifo);
        let tag_lo = read_le_u32(&tag_bytes, 0);
        let tag_addr_raw = read_le_u32(&tag_bytes, 4);
        let tag_addr = tag_addr_raw
            & if allow_spr_src {
                0xFFFF_FFF0
            } else {
                0x7FFF_FFF0
            };
        let tte_lo = read_le_u32(&tag_bytes, 8);
        let tte_hi = read_le_u32(&tag_bytes, 12);

        let qwc = tag_lo & 0xFFFF;
        let tag_id = (tag_lo >> 28) & 0x7;
        let tag_irq = (tag_lo & (1 << 31)) != 0;

        // Stall check on `REFS` (`tag_id == 4`) when stall control drain is active (`ps2tek` `#dmacio`
        // L1617–1621 & `Play!` `Dmac_Channel.cpp` L263–277: `STD` applies strictly to `1 = VIF1`,
        // `2 = GIF`, `3 = SIF1`): if the transfer region exceeds `D_STADR`, set `D_STAT.SIS` and pause.
        let std_val = (self.d_ctrl & d_ctrl_bits::STD_MASK) >> 6;
        let stall_drain_enabled = (ch_idx == dmac_ch::VIF1 && std_val == 1)
            || (ch_idx == dmac_ch::GIF && std_val == 2)
            || (ch_idx == dmac_ch::SIF1 && std_val == 3);
        if tag_id == 4 && stall_drain_enabled && (tag_addr & 0x8000_0000) == 0 {
            let end_addr = tag_addr.wrapping_add(qwc.wrapping_mul(16));
            if end_addr > self.d_stadr {
                self.d_stat |= d_stat_bits::SIS;
                return SourceChainTagStep::Stalled;
            }
        }

        // Latch upper 16 bits of the tag into `CHCR[31:16]` and set `QWC`.
        {
            let ch = &mut self.channels[ch_idx];
            ch.chcr = (ch.chcr & !chcr_bits::TAG_MASK) | (tag_lo & chcr_bits::TAG_MASK);
            ch.qwc = qwc;
        }

        let spr_bit = if is_mfifo { 0 } else { tadr & 0x8000_0000 };
        let next_seq = if is_mfifo {
            self.wrap_mfifo(tadr.wrapping_add(16))
        } else {
            spr_bit | (tadr.wrapping_add(16) & 0x7FFF_FFF0)
        };
        let mut end_chain = false;
        let madr_in_mfifo = is_mfifo && !matches!(tag_id, 0 | 3 | 4);
        match tag_id {
            // 0: REFE — transfer `QWC` qwords from `ADDR`, `TADR += 16`, then end chain.
            0 => {
                let ch = &mut self.channels[ch_idx];
                ch.madr = tag_addr;
                ch.tadr = next_seq;
                end_chain = true;
            }
            // 1: CNT — transfer `QWC` qwords following the tag (`TADR + 16`), `TADR = MADR + QWC * 16`.
            1 => {
                let next_tadr = if is_mfifo {
                    self.wrap_mfifo(next_seq.wrapping_add(qwc.wrapping_mul(16)))
                } else {
                    spr_bit | (next_seq.wrapping_add(qwc.wrapping_mul(16)) & 0x7FFF_FFF0)
                };
                let ch = &mut self.channels[ch_idx];
                ch.madr = next_seq;
                ch.tadr = next_tadr;
            }
            // 2: NEXT — transfer `QWC` qwords following the tag (`TADR + 16`), `TADR = ADDR`.
            2 => {
                let next_tadr = if is_mfifo {
                    self.wrap_mfifo(tag_addr)
                } else {
                    tag_addr
                };
                let ch = &mut self.channels[ch_idx];
                ch.madr = next_seq;
                ch.tadr = next_tadr;
            }
            // 3: REF / 4: REFS — transfer `QWC` qwords from `ADDR`, `TADR += 16`.
            3 | 4 => {
                let ch = &mut self.channels[ch_idx];
                ch.madr = tag_addr;
                ch.tadr = next_seq;
            }
            // 5: CALL — transfer `QWC` qwords following the tag (`TADR + 16`), push `MADR + QWC * 16`
            //    onto `ASR0`/`ASR1` (up to depth 2), and set `TADR = ADDR` (`ps2tek` `#dmactags`).
            5 => {
                let ret_addr = if is_mfifo {
                    self.wrap_mfifo(next_seq.wrapping_add(qwc.wrapping_mul(16)))
                } else {
                    spr_bit | (next_seq.wrapping_add(qwc.wrapping_mul(16)) & 0x7FFF_FFF0)
                };
                let target = if is_mfifo {
                    self.wrap_mfifo(tag_addr)
                } else {
                    tag_addr
                };
                let ch = &mut self.channels[ch_idx];
                ch.madr = next_seq;
                match ch.asp() {
                    0 => {
                        ch.asr0 = ret_addr;
                        ch.set_asp(1);
                        ch.tadr = target;
                    }
                    1 => {
                        ch.asr1 = ret_addr;
                        ch.set_asp(2);
                        ch.tadr = target;
                    }
                    _ => {
                        // Stack overflow (`ASP == 2`): terminate chain after transferring `QWC`.
                        end_chain = true;
                    }
                }
            }
            // 6: RET — transfer `QWC` qwords following the tag (`TADR + 16`), pop `TADR` from `ASR1`/`ASR0`
            //    or end chain if `ASP == 0` (`ps2tek` `#dmactags`).
            6 => {
                let d_rbor = self.d_rbor;
                let d_rbsr = self.d_rbsr;
                let ch = &mut self.channels[ch_idx];
                ch.madr = next_seq;
                match ch.asp() {
                    2 => {
                        let popped = ch.asr1;
                        ch.set_asp(1);
                        ch.tadr = if is_mfifo {
                            d_rbor | (popped & d_rbsr)
                        } else {
                            popped
                        };
                    }
                    1 => {
                        let popped = ch.asr0;
                        ch.set_asp(0);
                        ch.tadr = if is_mfifo {
                            d_rbor | (popped & d_rbsr)
                        } else {
                            popped
                        };
                    }
                    _ => {
                        end_chain = true;
                    }
                }
            }
            // 7: END — transfer `QWC` qwords following the tag (`TADR + 16`), leave `TADR` unchanged,
            //    and end chain (`ps2autotests` `dma/dmac/tagintr.expected` lines 5, 7, 9: `TADR offset: 00000020`).
            7 => {
                let ch = &mut self.channels[ch_idx];
                ch.madr = next_seq;
                end_chain = true;
            }
            _ => unreachable!(),
        }

        // `ps2tek` `#dmacmfifo` L1783–1784 & `Play!` `Dmac_Channel.cpp` L556–560:
        // On indirect tags (`REFE`/`REF`/`REFS`), advancing `TADR += 16` into `D8_MADR` still
        // asserts `D_STAT.MEIS` while allowing the external payload (`madr_in_mfifo == false`)
        // to complete without stalling.
        if is_mfifo && matches!(tag_id, 0 | 3 | 4) && self.channels[ch_idx].tadr == d8_madr {
            self.d_stat |= d_stat_bits::MEIS;
        }

        let stop_on_irq = self.channels[ch_idx].tie() && tag_irq;
        SourceChainTagStep::Advanced {
            tte_lo,
            tte_hi,
            qwc,
            end_chain: end_chain || stop_on_irq,
            madr_in_mfifo,
        }
    }

    /// Execute Source Chain mode on `D9` (`toSPR`), supporting all 8 architectural DMATag IDs
    /// via [`Self::step_source_chain_tag`].
    fn execute_source_chain_to_spr(&mut self, ram: &[u8], scratchpad: &mut [u8]) -> (u32, bool) {
        let mut total_bus_cycles = 0u32;

        let initial_qwc = self.channels[dmac_ch::TO_SPR].qwc & 0xFFFF;
        if initial_qwc > 0 {
            let end_after_resume =
                Self::source_chain_end_from_chcr(&self.channels[dmac_ch::TO_SPR]);
            self.transfer_slice_to_spr(initial_qwc, ram, scratchpad);
            total_bus_cycles = total_bus_cycles.saturating_add(initial_qwc);
            if end_after_resume {
                return (total_bus_cycles.max(1), false);
            }
        }

        for _ in 0..MAX_CHAIN_TAGS_PER_TRANSFER {
            match self.step_source_chain_tag(dmac_ch::TO_SPR, false, ram, scratchpad) {
                SourceChainTagStep::Stalled => return (total_bus_cycles.max(1), true),
                SourceChainTagStep::Advanced { qwc, end_chain, .. } => {
                    self.transfer_slice_to_spr(qwc, ram, scratchpad);
                    total_bus_cycles = total_bus_cycles.saturating_add(1 + qwc);
                    if end_chain {
                        break;
                    }
                }
            }
        }

        (total_bus_cycles.max(1), false)
    }

    /// Copy `count` 128-bit quadwords from `Scratchpad[SADR]` to `RDRAM[MADR]`, wrapping `SADR`
    /// modulo 16 KB (`& 0x3FF0`) after each quadword (`dma/spr/normal.expected` lines 30..35), and
    /// wrapping `MADR` through `D_RBOR | (MADR & D_RBSR)` when MFIFO is active (`D_CTRL.MFD >= 2`).
    fn transfer_slice_from_spr(
        &mut self,
        count: u32,
        ram: &mut [u8],
        scratchpad: &[u8],
        update_stadr: bool,
    ) {
        let wrap_mfifo = self.is_mfifo_active();
        let rbor = self.d_rbor & 0x7FFF_FFF0;
        let rbsr = self.d_rbsr & 0x7FFF_FFF0;
        let final_madr = {
            let ch = &mut self.channels[dmac_ch::FROM_SPR];
            let dirty_bitmap = &mut self.ram_write_dirty_bitmap;
            let dirty_summary = &mut self.ram_write_dirty_summary;
            let mut wrote_any = false;
            for _ in 0..count {
                let spr_off = (ch.sadr as usize) & (SCRATCHPAD_SIZE - 16);
                let dst_madr = if wrap_mfifo {
                    rbor | (ch.madr & rbsr)
                } else {
                    ch.madr & 0x7FFF_FFF0
                };
                let ram_off = (dst_madr as usize) & (EE_RAM_SIZE - 16);
                ram[ram_off..ram_off + 16].copy_from_slice(&scratchpad[spr_off..spr_off + 16]);
                let granule = ram_off >> ps2_common::SMC_GRANULE_SHIFT;
                let word = granule >> 6;
                dirty_bitmap[word] |= 1u64 << (granule & 63);
                dirty_summary[word >> 6] |= 1u64 << (word & 63);
                wrote_any = true;
                ch.sadr = ch.sadr.wrapping_add(16) & 0x3FF0;
                ch.madr = if wrap_mfifo {
                    rbor | (dst_madr.wrapping_add(16) & rbsr)
                } else {
                    dst_madr.wrapping_add(16) & 0x7FFF_FFF0
                };
                ch.qwc = ch.qwc.wrapping_sub(1) & 0xFFFF;
            }
            if wrote_any {
                self.ram_write_dirty_any = true;
            }
            ch.madr
        };
        if update_stadr {
            self.d_stadr = final_madr;
        }
        if wrap_mfifo || update_stadr {
            self.clear_channel_stalls();
        }
    }

    /// Copy `count` 128-bit quadwords from `RDRAM[MADR]` to `Scratchpad[SADR]`, wrapping `SADR`
    /// modulo 16 KB (`& 0x3FF0`) after each quadword (`dma/spr/normal.expected` lines 30..35).
    fn transfer_slice_to_spr(&mut self, count: u32, ram: &[u8], scratchpad: &mut [u8]) {
        let ch = &mut self.channels[dmac_ch::TO_SPR];
        for _ in 0..count {
            let ram_off = (ch.madr as usize) & (EE_RAM_SIZE - 16);
            let spr_off = (ch.sadr as usize) & (SCRATCHPAD_SIZE - 16);
            scratchpad[spr_off..spr_off + 16].copy_from_slice(&ram[ram_off..ram_off + 16]);
            ch.sadr = ch.sadr.wrapping_add(16) & 0x3FF0;
            ch.madr = ch.madr.wrapping_add(16) & 0x7FFF_FFF0;
            ch.qwc = ch.qwc.wrapping_sub(1) & 0xFFFF;
        }
    }
}

/// Read one 16-byte aligned quadword from EE RAM or Scratchpad (`bit 31` when `allow_spr`).
#[inline]
fn read_source_qwc(ram: &[u8], scratchpad: &[u8], addr: u32, allow_spr: bool) -> [u8; 16] {
    let mut out = [0u8; 16];
    if allow_spr && (addr & 0x8000_0000) != 0 {
        let off = (addr as usize) & (SCRATCHPAD_SIZE - 16);
        out.copy_from_slice(&scratchpad[off..off + 16]);
    } else {
        let off = (addr as usize) & (EE_RAM_SIZE - 16);
        out.copy_from_slice(&ram[off..off + 16]);
    }
    out
}

/// Write one 16-byte aligned quadword to EE RAM or Scratchpad (`bit 31` selects 16 KB Scratchpad).
#[inline]
fn write_dest_qwc(ram: &mut [u8], scratchpad: &mut [u8], addr: u32, qwc: ps2_common::Reg128) {
    let bytes = qwc.0.to_le_bytes();
    if (addr & 0x8000_0000) != 0 {
        let off = (addr as usize) & (SCRATCHPAD_SIZE - 16);
        scratchpad[off..off + 16].copy_from_slice(&bytes);
    } else {
        let off = (addr as usize) & (EE_RAM_SIZE - 16);
        ram[off..off + 16].copy_from_slice(&bytes);
    }
}

#[inline(always)]
fn read_le_u32(buf: &[u8], offset: usize) -> u32 {
    u32::from_le_bytes([
        buf[offset],
        buf[offset + 1],
        buf[offset + 2],
        buf[offset + 3],
    ])
}

#[cfg(test)]
mod tests {
    use super::*;

    fn write_dmatag(ram: &mut [u8], offset: u32, qwc: u16, id: u32, irq: bool, addr: u32) {
        let lo = u32::from(qwc) | ((id & 0x7) << 28) | if irq { 1 << 31 } else { 0 };
        let off = offset as usize;
        ram[off..off + 4].copy_from_slice(&lo.to_le_bytes());
        ram[off + 4..off + 8].copy_from_slice(&addr.to_le_bytes());
        ram[off + 8..off + 16].fill(0);
    }

    #[test]
    fn dmac_call_ret_two_level_stack_and_zero_qwc_tags() {
        let mut dmac = EeDmac::new();
        let mut ram = vec![0u8; EE_RAM_SIZE];
        let mut spr = vec![0u8; SCRATCHPAD_SIZE];
        let mut sched = Scheduler::new();

        // Build a 2-level nested CALL/RET chain in RAM:
        // 0x1000: CALL (id=5, qwc=0) -> target sub1 at 0x2000 (pushes ASR0 = 0x1010, ASP = 1)
        // 0x1010: END  (id=7, qwc=1) -> payload at 0x1020 (transfers 1 qword, ends chain with TADR = 0x1010)
        // 0x2000: CALL (id=5, qwc=1) -> payload at 0x2010, target sub2 at 0x3000 (pushes ASR1 = 0x2020, ASP = 2)
        // 0x2020: RET  (id=6, qwc=0) -> pops ASR0 (0x1010), ASP = 0
        // 0x3000: RET  (id=6, qwc=1) -> payload at 0x3010, pops ASR1 (0x2020), ASP = 1
        write_dmatag(&mut ram, 0x1000, 0, 5, false, 0x2000);
        write_dmatag(&mut ram, 0x1010, 1, 7, false, 0);
        ram[0x1020..0x1024].copy_from_slice(&0x3333_3333u32.to_le_bytes());

        write_dmatag(&mut ram, 0x2000, 1, 5, false, 0x3000);
        ram[0x2010..0x2014].copy_from_slice(&0x1111_1111u32.to_le_bytes());
        write_dmatag(&mut ram, 0x2020, 0, 6, false, 0);

        write_dmatag(&mut ram, 0x3000, 1, 6, false, 0);
        ram[0x3010..0x3014].copy_from_slice(&0x2222_2222u32.to_le_bytes());

        // Start toSPR (`0x1000_D400`) in Chain mode (`MOD = 1`, `STR = 1`).
        dmac.write32(0x1000_D430, 0x1000, &mut ram, &mut spr, &mut sched); // TADR = 0x1000
        dmac.write32(0x1000_D480, 0x0000, &mut ram, &mut spr, &mut sched); // SADR = 0x0000
        dmac.write32(
            0x1000_D400,
            (1 << 2) | chcr_bits::STR,
            &mut ram,
            &mut spr,
            &mut sched,
        );

        // Verify ASP returned to 0, ASR0 = 0x1010, ASR1 = 0x2020, TADR = 0x1010 (END tag), SADR = 0x0030 (3 qwords).
        let ch9 = &dmac.channels[dmac_ch::TO_SPR];
        assert_eq!(ch9.asp(), 0);
        assert_eq!(ch9.asr0, 0x1010);
        assert_eq!(ch9.asr1, 0x2020);
        assert_eq!(ch9.tadr, 0x1010);
        assert_eq!(ch9.sadr, 0x0030);
        assert_eq!(read_le_u32(&spr, 0x00), 0x1111_1111);
        assert_eq!(read_le_u32(&spr, 0x10), 0x2222_2222);
        assert_eq!(read_le_u32(&spr, 0x20), 0x3333_3333);
    }

    #[test]
    fn dmac_stall_control_refs_and_dst_cnts() {
        use crate::vif::{VifKind, VifUnit};

        let mut dmac = EeDmac::new();
        let mut ram = vec![0u8; EE_RAM_SIZE];
        let mut spr = vec![0u8; SCRATCHPAD_SIZE];
        let mut sched = Scheduler::new();
        let mut vif1 = VifUnit::new(VifKind::Vif1);
        let mut gs = GsPrivilegedStub::new();

        // Enable STS = fromSPR (2 << 4) and STD = VIF1 (1 << 6) in D_CTRL, with D_STADR = 0x4000.
        dmac.write32(
            0x1000_E000,
            d_ctrl_bits::DMAE | (2 << 4) | (1 << 6),
            &mut ram,
            &mut spr,
            &mut sched,
        );
        dmac.write32(0x1000_E060, 0x4000, &mut ram, &mut spr, &mut sched);

        // Place a REFS tag (id=4, qwc=2, addr=0x4000) at TADR=0x1000 for VIF1 (`STD = 1`):
        // end_addr = 0x4020 > D_STADR (0x4000) -> stalls on D_STADR!
        write_dmatag(&mut ram, 0x1000, 2, 4, false, 0x4000);
        dmac.write32(0x1000_9030, 0x1000, &mut ram, &mut spr, &mut sched);
        dmac.write32(
            0x1000_9000,
            chcr_bits::DIR | (1 << 2) | chcr_bits::STR,
            &mut ram,
            &mut spr,
            &mut sched,
        );
        assert!(!dmac.step_vif_channel(dmac_ch::VIF1, &mut vif1, &mut gs, &mut ram, &mut spr));

        // Verify D_STAT.SIS (bit 13) is set and VIF1 remains busy (STR == 1) without transferring.
        assert_ne!(dmac.d_stat & d_stat_bits::SIS, 0);
        assert_ne!(dmac.channels[dmac_ch::VIF1].chcr & chcr_bits::STR, 0);
        assert_eq!(dmac.channels[dmac_ch::VIF1].qwc, 0);

        // Now run a fromSPR Destination Chain with DST_CNTS (id=0, qwc=2, addr=0x4000) to advance D_STADR to 0x4020.
        write_dmatag(&mut spr, 0x0100, 2, 0, false, 0x4000);
        write_dmatag(&mut spr, 0x0130, 0, 7, false, 0x4020);
        dmac.write32(0x1000_D080, 0x0100, &mut ram, &mut spr, &mut sched);
        dmac.write32(
            0x1000_D000,
            (1 << 2) | chcr_bits::STR,
            &mut ram,
            &mut spr,
            &mut sched,
        );
        assert_eq!(dmac.d_stadr, 0x4020);

        // With D_STADR advanced to 0x4020, VIF1 REFS now unblocks and reads the tag cleanly.
        assert!(dmac.step_vif_channel(dmac_ch::VIF1, &mut vif1, &mut gs, &mut ram, &mut spr));
        assert_eq!(dmac.channels[dmac_ch::VIF1].qwc, 2);
    }

    #[test]
    fn dmac_unimplemented_peripheral_channel_records_explicit_error() {
        let mut dmac = EeDmac::new();
        let mut ram = vec![0u8; EE_RAM_SIZE];
        let mut spr = vec![0u8; SCRATCHPAD_SIZE];
        let mut sched = Scheduler::new();

        // Attempt to start a SIF2 (channel 7, 0x1000_C800) transfer.
        dmac.write32(0x1000_C810, 0x0010_0000, &mut ram, &mut spr, &mut sched);
        dmac.write32(0x1000_C820, 4, &mut ram, &mut spr, &mut sched);
        dmac.write32(0x1000_C800, chcr_bits::STR, &mut ram, &mut spr, &mut sched);

        assert_eq!(
            dmac.unimplemented_transfer,
            Some(UnimplementedDmaTransfer {
                channel: 7,
                channel_name: "SIF2",
                chcr: chcr_bits::STR,
                madr: 0x0010_0000,
                qwc: 4,
                tadr: 0,
            })
        );

        // `fromIPU` (channel 3) Chain mode (`MOD == 1`) is hardware-unsupported and stays fail-fast.
        dmac.unimplemented_transfer = None;
        dmac.write32(0x1000_B010, 0x0010_0000, &mut ram, &mut spr, &mut sched);
        dmac.write32(0x1000_B020, 4, &mut ram, &mut spr, &mut sched);
        dmac.write32(
            0x1000_B000,
            (1 << 2) | chcr_bits::STR,
            &mut ram,
            &mut spr,
            &mut sched,
        );
        assert_eq!(
            dmac.unimplemented_transfer,
            Some(UnimplementedDmaTransfer {
                channel: 3,
                channel_name: "fromIPU",
                chcr: (1 << 2) | chcr_bits::STR,
                madr: 0x0010_0000,
                qwc: 4,
                tadr: 0,
            })
        );
    }

    #[test]
    fn dmac_gif_d2_backpressure_source_chain_and_unimplemented_dir0() {
        let mut dmac = EeDmac::new();
        let mut ram = vec![0u8; EE_RAM_SIZE];
        let mut spr = vec![0u8; SCRATCHPAD_SIZE];
        let mut sched = Scheduler::new();
        let mut gif = GifUnit::new();

        // Fill `D2` chain with 18 QWCs via two tags (`CNT` 10 + `END` 8) to exercise 16-QWC backpressure.
        let tadr = 0x1000usize;
        let payload2 = tadr + 16 + 10 * 16;
        // Tag 0: CNT QWC=10
        let tag0_lo = 10u32 | (1u32 << 28);
        ram[tadr..tadr + 4].copy_from_slice(&tag0_lo.to_le_bytes());
        ram[tadr + 4..tadr + 8].copy_from_slice(&0u32.to_le_bytes());
        for i in 0..10u32 {
            let off = tadr + 16 + (i as usize) * 16;
            ram[off..off + 4].copy_from_slice(&(0x100 + i).to_le_bytes());
        }
        // Tag 1 at `payload2`: END QWC=8
        let tag1_lo = 8u32 | (7u32 << 28);
        ram[payload2..payload2 + 4].copy_from_slice(&tag1_lo.to_le_bytes());
        ram[payload2 + 4..payload2 + 8].copy_from_slice(&0u32.to_le_bytes());
        for i in 0..8u32 {
            let off = payload2 + 16 + (i as usize) * 16;
            ram[off..off + 4].copy_from_slice(&(0x200 + i).to_le_bytes());
        }

        dmac.write32(0x1000_A030, tadr as u32, &mut ram, &mut spr, &mut sched);
        dmac.write32(
            0x1000_A000,
            chcr_bits::DIR | (1 << 2) | chcr_bits::STR,
            &mut ram,
            &mut spr,
            &mut sched,
        );

        // Read Tag 0 + push 10 QWCs + read Tag 1 + push 6 QWCs = 18 steps fill PATH3 16-QWC FIFO,
        // then step 19 stalls cleanly on backpressure!
        for _ in 0..18 {
            assert!(dmac.step_gif_channel(&mut gif, &ram, &spr));
        }
        assert_eq!(gif.path3_fifo_len(), 16);
        assert!(!dmac.gif_channel_can_step(&gif));
        assert!(!dmac.step_gif_channel(&mut gif, &ram, &spr));
        assert_ne!(dmac.channels[dmac_ch::GIF].chcr & chcr_bits::STR, 0);

        // Stop D2 (`STR: 1 -> 0`) before reconfiguring: starting D2 in Interleave mode (`MOD == 2`) stays fail-fast.
        dmac.write32(0x1000_A000, 0, &mut ram, &mut spr, &mut sched);
        dmac.write32(
            0x1000_A000,
            (2 << 2) | chcr_bits::STR,
            &mut ram,
            &mut spr,
            &mut sched,
        );
        assert_eq!(dmac.unimplemented_transfer.map(|u| u.channel), Some(2));
    }

    #[test]
    fn dmac_gif_ignores_chcr_dir_in_normal_and_chain_modes_and_rejects_interleave() {
        use crate::bus::gs_stub::GsPrivilegedStub;
        use crate::bus::intc::EeIntc;
        use crate::gif::GifUnit;

        // Helper: run a D2 (`GIF`) transfer with the requested `(mode, dir)` and return
        // `(final_madr, final_tadr, final_qwc, d_stat_cis2, gs_writes)`.
        let run_d2_case = |mode: u32, dir: u32| -> (u32, u32, u32, bool, u64) {
            let mut dmac = EeDmac::new();
            let mut ram = vec![0u8; EE_RAM_SIZE];
            let mut spr = vec![0u8; SCRATCHPAD_SIZE];
            let mut sched = Scheduler::new();
            let mut gif = GifUnit::new();
            let mut gs = GsPrivilegedStub::new();
            let mut intc = EeIntc::new();

            // Build a 2-QWC PACKED A+D GIF packet setting `TEXFLUSH` (`0x3F`).
            let gif_tag_lo: u64 = 1 | (1 << 15) | (1 << 60); // NLOOP=1, EOP=1, NREG=1, PACKED
            let gif_tag_hi: u64 = 0x0E; // A+D
            let ad_data_lo: u64 = 0x1234_5678_9ABC_DEF0;
            let ad_data_hi: u64 = 0x3F; // TEXFLUSH

            let base = 0x2000usize;
            if mode == 0 {
                // Normal mode: 2 QWCs directly at `MADR = 0x2000`.
                ram[base..base + 8].copy_from_slice(&gif_tag_lo.to_le_bytes());
                ram[base + 8..base + 16].copy_from_slice(&gif_tag_hi.to_le_bytes());
                ram[base + 16..base + 24].copy_from_slice(&ad_data_lo.to_le_bytes());
                ram[base + 24..base + 32].copy_from_slice(&ad_data_hi.to_le_bytes());

                dmac.write32(0x1000_A010, base as u32, &mut ram, &mut spr, &mut sched);
                dmac.write32(0x1000_A020, 2, &mut ram, &mut spr, &mut sched);
            } else {
                // Source Chain mode: `END` DMAtag (`id=7, qwc=2`) at `TADR = 0x2000`, followed by 2 QWCs.
                let tag_lo: u32 = 2 | (7 << 28);
                ram[base..base + 4].copy_from_slice(&tag_lo.to_le_bytes());
                ram[base + 16..base + 24].copy_from_slice(&gif_tag_lo.to_le_bytes());
                ram[base + 24..base + 32].copy_from_slice(&gif_tag_hi.to_le_bytes());
                ram[base + 32..base + 40].copy_from_slice(&ad_data_lo.to_le_bytes());
                ram[base + 40..base + 48].copy_from_slice(&ad_data_hi.to_le_bytes());

                dmac.write32(0x1000_A030, base as u32, &mut ram, &mut spr, &mut sched);
                dmac.write32(0x1000_A020, 0, &mut ram, &mut spr, &mut sched);
            }

            let chcr = (dir & 1) | ((mode & 3) << 2) | chcr_bits::STR;
            dmac.write32(0x1000_A000, chcr, &mut ram, &mut spr, &mut sched);
            assert!(
                dmac.unimplemented_transfer.is_none(),
                "D2 mode={mode} dir={dir} must not fail fast"
            );
            assert!(dmac.gif_channel_can_step(&gif));

            for _ in 0..16 {
                if !dmac.is_channel_active(dmac_ch::GIF) {
                    break;
                }
                assert!(dmac.step_gif_channel(&mut gif, &ram, &spr));
            }
            assert!(!dmac.is_channel_active(dmac_ch::GIF));
            for _ in 0..16 {
                let _ = gif.step(&mut gs, &mut intc);
            }
            let ch = &dmac.channels[dmac_ch::GIF];
            (
                ch.madr,
                ch.tadr,
                ch.qwc,
                (dmac.d_stat & (1 << dmac_ch::GIF)) != 0,
                gs.internal_write_count,
            )
        };

        // 1. Normal mode (`MOD = 0`): `DIR = 0` (`0x0100`) and `DIR = 1` (`0x0101`) behave identically.
        let norm_dir0 = run_d2_case(0, 0);
        let norm_dir1 = run_d2_case(0, 1);
        assert_eq!(norm_dir0, norm_dir1);
        assert_eq!(norm_dir0, (0x2020, 0, 0, true, 1));

        // 2. Source Chain mode (`MOD = 1`): `DIR = 0` (`0x0104`, retail *Persona 4*) and `DIR = 1` (`0x0105`) behave identically.
        let chain_dir0 = run_d2_case(1, 0);
        let chain_dir1 = run_d2_case(1, 1);
        assert_eq!(chain_dir0, chain_dir1);
        assert_eq!(chain_dir0, (0x2030, 0x2000, 0, true, 1));

        // 3. Interleave mode (`MOD = 2`): stays fail-fast for both `DIR = 0` and `DIR = 1`.
        for dir in [0u32, 1u32] {
            let mut dmac = EeDmac::new();
            let mut ram = vec![0u8; EE_RAM_SIZE];
            let mut spr = vec![0u8; SCRATCHPAD_SIZE];
            let mut sched = Scheduler::new();
            let chcr = dir | (2 << 2) | chcr_bits::STR;
            dmac.write32(0x1000_A000, chcr, &mut ram, &mut spr, &mut sched);
            assert_eq!(
                dmac.unimplemented_transfer.map(|u| (u.channel, u.chcr)),
                Some((2, chcr))
            );
        }
    }

    #[test]
    fn dmac_vif0_fifo_backpressure_stalls_and_resumes_mid_packet() {
        use crate::vif::{VifKind, VifUnit};
        use crate::vu::VuState;

        let mut dmac = EeDmac::new();
        let mut ram = vec![0u8; EE_RAM_SIZE];
        let mut spr = vec![0u8; SCRATCHPAD_SIZE];
        let mut sched = Scheduler::new();
        let mut vif0 = VifUnit::new(VifKind::Vif0);
        let mut gs = GsPrivilegedStub::new();
        let mut vu0 = VuState::new();
        let mut vu0_micro = vec![0u8; 0x1000];
        let mut vu0_data = vec![0u8; 0x1000];

        // Pack 20 QWCs in RAM: `NOP(I)` followed by `STMASK` (triggers `VIS` stall at word 1),
        // followed by 19 more QWCs ending with `MARK(0xCAFE)`.
        let q0 = [0x8000_0000u32, 0x20 << 24, 0x1234_5678, 0];
        for (i, w) in q0.iter().enumerate() {
            ram[0x1000 + i * 4..0x1004 + i * 4].copy_from_slice(&w.to_le_bytes());
        }
        for q in 1..20u32 {
            let base = 0x1000 + (q as usize) * 16;
            let w0 = if q == 19 { (0x07u32 << 24) | 0xCAFE } else { 0 };
            ram[base..base + 4].copy_from_slice(&w0.to_le_bytes());
        }

        dmac.write32(0x1000_8010, 0x1000, &mut ram, &mut spr, &mut sched); // MADR
        dmac.write32(0x1000_8020, 20, &mut ram, &mut spr, &mut sched); // QWC = 20
        dmac.write32(
            0x1000_8000,
            chcr_bits::STR | chcr_bits::DIR,
            &mut ram,
            &mut spr,
            &mut sched,
        );

        // Must NOT transfer synchronously! Scheduler holds `DmacTick` for cycle 2.
        assert_eq!(dmac.channels[dmac_ch::VIF0].qwc, 20);
        assert_eq!(sched.pop_due_event(), None);
        sched.advance(2);
        assert_eq!(
            sched.pop_due_event(),
            Some(crate::scheduler::ScheduledEvent {
                trigger_cycle: 2,
                kind: HardwareEventKind::DmacTick
            })
        );

        // Step DMAC beat by beat alongside VIF0:
        // `work_words` holds 4 QWCs (QWCs 0..3) and `dma_fifo` holds 8 QWCs (QWCs 4..11).
        // Starting at QWC 12, DMAC must stall mid-packet with `STR == 1` and `QWC == 8`.
        for _ in 0..30 {
            dmac.step_vif_channel(dmac_ch::VIF0, &mut vif0, &mut gs, &mut ram, &mut spr);
            vif0.step(&mut vu0, &mut vu0_micro, &mut vu0_data, None);
        }
        assert!(vif0.stat_vis);
        assert_eq!(vif0.fqc(), 8);
        assert_eq!(dmac.channels[dmac_ch::VIF0].qwc, 8);
        assert_ne!(dmac.channels[dmac_ch::VIF0].chcr & chcr_bits::STR, 0);

        // Clear `VIS` via `FBRST.STC`, resume ticking, and confirm packet completes mid-stream!
        vif0.write32(0x1000_3810, 0x08);
        for _ in 0..30 {
            vif0.step(&mut vu0, &mut vu0_micro, &mut vu0_data, None);
            dmac.step_vif_channel(dmac_ch::VIF0, &mut vif0, &mut gs, &mut ram, &mut spr);
        }
        vif0.step(&mut vu0, &mut vu0_micro, &mut vu0_data, None);
        assert_eq!(dmac.channels[dmac_ch::VIF0].qwc, 0);
        assert_eq!(dmac.channels[dmac_ch::VIF0].chcr & chcr_bits::STR, 0);
        assert_ne!(dmac.d_stat & 1, 0);
        assert_eq!(vif0.mask, 0x1234_5678);
        assert_eq!(vif0.mark, 0xCAFE);
    }

    #[test]
    fn dmac_vif1_chain_tte_and_scratchpad_bit31_source() {
        use crate::gif::GifUnit;
        use crate::vif::{VifKind, VifUnit};
        use crate::vu::VuState;

        let mut dmac = EeDmac::new();
        let mut ram = vec![0u8; EE_RAM_SIZE];
        let mut spr = vec![0u8; SCRATCHPAD_SIZE];
        let mut sched = Scheduler::new();
        let mut vif1 = VifUnit::new(VifKind::Vif1);
        let mut gs = GsPrivilegedStub::new();
        let mut vu1 = VuState::new();
        let mut vu1_micro = vec![0u8; 0x4000];
        let mut vu1_data = vec![0u8; 0x4000];
        let mut gif = GifUnit::new();

        // Place DMAtag in Scratchpad at offset `0x0100` (`TADR = 0x8000_0100`):
        // `END` (id=7, qwc=1), TTE words = `[STCYCL(0x0101), UNPACK V4-32 NUM=1 addr=4]`,
        // payload immediately after in Scratchpad at `0x0110` = `[0x11, 0x22, 0x33, 0x44]`.
        let lo = 1u32 | (7u32 << 28);
        let tte0 = (0x01u32 << 24) | 0x0101;
        let tte1 = (0x6Cu32 << 24) | (1u32 << 16) | 4;
        spr[0x0100..0x0104].copy_from_slice(&lo.to_le_bytes());
        spr[0x0104..0x0108].copy_from_slice(&0u32.to_le_bytes());
        spr[0x0108..0x010C].copy_from_slice(&tte0.to_le_bytes());
        spr[0x010C..0x0110].copy_from_slice(&tte1.to_le_bytes());
        for (i, v) in [0x11u32, 0x22, 0x33, 0x44].iter().enumerate() {
            spr[0x0110 + i * 4..0x0114 + i * 4].copy_from_slice(&v.to_le_bytes());
        }

        dmac.write32(0x1000_9030, 0x8000_0100, &mut ram, &mut spr, &mut sched); // TADR in SPR
        dmac.write32(
            0x1000_9000,
            chcr_bits::DIR | (1 << 2) | chcr_bits::TTE | chcr_bits::STR,
            &mut ram,
            &mut spr,
            &mut sched,
        );

        for _ in 0..8 {
            dmac.step_vif_channel(dmac_ch::VIF1, &mut vif1, &mut gs, &mut ram, &mut spr);
            vif1.step(&mut vu1, &mut vu1_micro, &mut vu1_data, Some(&mut gif));
        }

        assert_eq!(dmac.channels[dmac_ch::VIF1].chcr & chcr_bits::STR, 0);
        assert_ne!(dmac.d_stat & (1 << 1), 0);
        assert_eq!(vif1.cycle, 0x0101);
        for i in 0..4usize {
            let word = read_le_u32(&vu1_data, 4 * 16 + i * 4);
            assert_eq!(word, [0x11u32, 0x22, 0x33, 0x44][i]);
        }
    }

    #[test]
    fn dmac_vif1_d1_dir0_gs_local_to_host_readback_rdram_and_scratchpad() {
        use crate::bus::gs_stub::gs_reg;
        use crate::bus::intc::EeIntc;
        use crate::vif::{VifKind, VifUnit};
        use ps2_gs::PixelFormat;

        let mut dmac = EeDmac::new();
        let mut ram = vec![0u8; EE_RAM_SIZE];
        let mut spr = vec![0u8; SCRATCHPAD_SIZE];
        let mut sched = Scheduler::new();
        let mut vif1 = VifUnit::new(VifKind::Vif1);
        let mut gs = GsPrivilegedStub::new();
        let mut intc = EeIntc::new();

        // Populate a 4x2 PSMCT32 region at (2, 1) in GS VRAM (`FBP=0, FBW=1`).
        let expected: [u32; 8] = [
            0x8011_2233,
            0x8044_5566,
            0x8077_8899,
            0x80AA_BBCC,
            0x80DE_AD01,
            0x80BE_EF02,
            0x80CA_FE03,
            0x80BA_BE04,
        ];
        for (idx, &px) in expected.iter().enumerate() {
            let x = 2 + (idx as u32 % 4);
            let y = 1 + (idx as u32 / 4);
            gs.core
                .vram
                .write_pixel_raw(PixelFormat::Psmct32, 0, 1, x, y, px);
        }

        // Configure GS Local -> Host (`TRXDIR = 1`): SBP=0, SBW=1, SPSM=PSMCT32, SSA=(2,1), RR=(4x2).
        assert!(gs.write_internal_reg(gs_reg::BITBLTBUF, 1 << 16, &mut intc));
        assert!(gs.write_internal_reg(gs_reg::TRXPOS, (1u64 << 16) | 2u64, &mut intc));
        assert!(gs.write_internal_reg(gs_reg::TRXREG, (2u64 << 32) | 4u64, &mut intc));
        assert!(gs.write_internal_reg(gs_reg::TRXDIR, 1, &mut intc));
        assert!(gs.is_local_to_host_active());

        // Arm D1 (`VIF1`) with DIR=0, MOD=0, MADR=0x2000, QWC=2 (`8` 32-bit pixels = 2 QWCs).
        dmac.write32(0x1000_9010, 0x2000, &mut ram, &mut spr, &mut sched);
        dmac.write32(0x1000_9020, 2, &mut ram, &mut spr, &mut sched);
        dmac.write32(0x1000_9000, chcr_bits::STR, &mut ram, &mut spr, &mut sched);

        // Must stall while VIF1_STAT.FDR == 0 and GS_BUSDIR == 0!
        assert!(!dmac.vif_channel_can_step(dmac_ch::VIF1, &vif1, &gs));
        assert!(!dmac.step_vif_channel(dmac_ch::VIF1, &mut vif1, &mut gs, &mut ram, &mut spr));

        // Setting FDR=1 alone still stalls while GS_BUSDIR == 0.
        vif1.write32(0x1000_3C00, 1 << 23);
        assert!(!dmac.vif_channel_can_step(dmac_ch::VIF1, &vif1, &gs));

        // Setting GS_BUSDIR=1 unblocks `1 QWC / BUSCLK` readback into EE RDRAM.
        gs.write64(0x1200_1040, 1);
        assert!(dmac.vif_channel_can_step(dmac_ch::VIF1, &vif1, &gs));

        // Beat 1 transfers QWC 0 (4 pixels), keeping STR=1, QWC=1, MADR=0x2010.
        assert!(dmac.step_vif_channel(dmac_ch::VIF1, &mut vif1, &mut gs, &mut ram, &mut spr));
        assert_eq!(dmac.channels[dmac_ch::VIF1].qwc, 1);
        assert_eq!(dmac.channels[dmac_ch::VIF1].madr, 0x2010);
        assert_ne!(dmac.channels[dmac_ch::VIF1].chcr & chcr_bits::STR, 0);

        // Beat 2 transfers QWC 1 (4 pixels), clears STR, sets D_STAT.CIS1, and advances MADR=0x2020.
        assert!(dmac.step_vif_channel(dmac_ch::VIF1, &mut vif1, &mut gs, &mut ram, &mut spr));
        assert_eq!(dmac.channels[dmac_ch::VIF1].qwc, 0);
        assert_eq!(dmac.channels[dmac_ch::VIF1].madr, 0x2020);
        assert_eq!(dmac.channels[dmac_ch::VIF1].chcr & chcr_bits::STR, 0);
        assert_ne!(dmac.d_stat & (1 << 1), 0);
        for (i, &exp) in expected.iter().enumerate() {
            assert_eq!(read_le_u32(&ram, 0x2000 + i * 4), exp);
        }

        // Verify Scratchpad destination (`MADR` bit 31 = 0x8000_0200) with unaligned 3x1 `PSMCT24`
        // (`9` bytes -> 1 QWC zero-padded tail).
        gs.core
            .vram
            .write_pixel_raw(PixelFormat::Psmct24, 0, 1, 0, 0, 0x0011_2233);
        gs.core
            .vram
            .write_pixel_raw(PixelFormat::Psmct24, 0, 1, 1, 0, 0x0044_5566);
        gs.core
            .vram
            .write_pixel_raw(PixelFormat::Psmct24, 0, 1, 2, 0, 0x0077_8899);
        assert!(gs.write_internal_reg(gs_reg::BITBLTBUF, (1u64 << 24) | (1u64 << 16), &mut intc));
        assert!(gs.write_internal_reg(gs_reg::TRXPOS, 0, &mut intc));
        assert!(gs.write_internal_reg(gs_reg::TRXREG, (1u64 << 32) | 3u64, &mut intc));
        assert!(gs.write_internal_reg(gs_reg::TRXDIR, 1, &mut intc));

        dmac.write32(0x1000_E010, 1 << 1, &mut ram, &mut spr, &mut sched); // Clear CIS1
        dmac.write32(0x1000_9010, 0x8000_0200, &mut ram, &mut spr, &mut sched);
        dmac.write32(0x1000_9020, 1, &mut ram, &mut spr, &mut sched);
        dmac.write32(0x1000_9000, chcr_bits::STR, &mut ram, &mut spr, &mut sched);
        assert!(dmac.step_vif_channel(dmac_ch::VIF1, &mut vif1, &mut gs, &mut ram, &mut spr));
        assert_eq!(dmac.channels[dmac_ch::VIF1].madr, 0x8000_0210); // Bit 31 preserved!
        assert_ne!(dmac.d_stat & (1 << 1), 0);
        assert_eq!(
            &spr[0x0200..0x0210],
            &[0x33, 0x22, 0x11, 0x66, 0x55, 0x44, 0x99, 0x88, 0x77, 0, 0, 0, 0, 0, 0, 0]
        );
    }

    #[test]
    fn dmac_mfifo_ring_wrap_empty_stall_meis_and_indirect_ref() {
        use crate::bus::intc::EeIntc;
        use crate::gif::GifUnit;

        let mut dmac = EeDmac::new();
        let mut ram = vec![0u8; EE_RAM_SIZE];
        let mut spr = vec![0u8; SCRATCHPAD_SIZE];
        let mut sched = Scheduler::new();
        let mut gif = GifUnit::new();
        let mut gs = GsPrivilegedStub::new();
        let mut intc = EeIntc::new();

        // Configure 64-byte (`4` QWC) MFIFO ring at `D_RBOR = 0x4000`, `D_RBSR = 0x30` (size - 16),
        // `D_CTRL.MFD = 3` (`GIF` drain) + `DMAE = 1`.
        dmac.write32(0x1000_E040, 0x0030, &mut ram, &mut spr, &mut sched);
        dmac.write32(0x1000_E050, 0x4000, &mut ram, &mut spr, &mut sched);
        dmac.write32(
            0x1000_E000,
            d_ctrl_bits::DMAE | (3 << 2),
            &mut ram,
            &mut spr,
            &mut sched,
        );

        // Start GIF (`D2`) at `TADR = 0x4030` while `D8_MADR = 0x4030` (empty MFIFO!).
        dmac.write32(0x1000_D010, 0x4030, &mut ram, &mut spr, &mut sched);
        dmac.write32(0x1000_A030, 0x4030, &mut ram, &mut spr, &mut sched);
        dmac.write32(
            0x1000_A000,
            chcr_bits::DIR | (1 << 2) | chcr_bits::STR,
            &mut ram,
            &mut spr,
            &mut sched,
        );

        // First step detects `TADR == D8_MADR`, asserts `D_STAT.MEIS`, keeps `STR = 1`, and stalls.
        assert!(!dmac.step_gif_channel(&mut gif, &ram, &spr));
        assert_ne!(dmac.d_stat & d_stat_bits::MEIS, 0);
        assert!(dmac.is_channel_active(dmac_ch::GIF));
        assert!(!dmac.gif_channel_can_step(&gif)); // No busy-spin while stalled!

        // Clear MEIS. Stage a 3-QWC packet in Scratchpad that wraps across `0x4030 -> 0x4000 -> 0x4010`:
        //   QWC 0 (`0x4030`): CNT tag (`id = 1`, `qwc = 2`)
        //   QWC 1 (`0x4000`): GIFtag (NLOOP=1, EOP=1, FLG=0 PACKED, NREG=1, REGS=0xE A+D)
        //   QWC 2 (`0x4010`): A+D payload (addr=0x4E DTHE, data=1)
        dmac.write32(
            0x1000_E010,
            d_stat_bits::MEIS,
            &mut ram,
            &mut spr,
            &mut sched,
        );
        spr[0x00..0x04].copy_from_slice(&((1u32 << 28) | 2u32).to_le_bytes());
        spr[0x10..0x18].copy_from_slice(&(1u64 | (1u64 << 15) | (1u64 << 60)).to_le_bytes());
        spr[0x18..0x20].copy_from_slice(&0xEu64.to_le_bytes());
        spr[0x20..0x28].copy_from_slice(&1u64.to_le_bytes());
        spr[0x28..0x30].copy_from_slice(&0x4Eu64.to_le_bytes());

        // Transfer 3 QWCs via `D8` (`fromSPR`) into MFIFO: `D8_MADR` wraps `0x4030 -> 0x4020`.
        dmac.write32(0x1000_D080, 0x0000, &mut ram, &mut spr, &mut sched);
        dmac.write32(0x1000_D020, 3, &mut ram, &mut spr, &mut sched);
        dmac.write32(0x1000_D000, chcr_bits::STR, &mut ram, &mut spr, &mut sched);
        assert_eq!(dmac.channels[dmac_ch::FROM_SPR].madr, 0x4020);
        assert!(dmac.gif_channel_can_step(&gif)); // Woken by D8!

        // Drain the wrapped `CNT` tag + 2 inline QWCs (`0x4000` and `0x4010`) into GIF!
        assert!(dmac.step_gif_channel(&mut gif, &ram, &spr)); // ReadTag at 0x4030 -> MADR=0x4000, TADR=0x4020
        assert_eq!(dmac.channels[dmac_ch::GIF].madr, 0x4000);
        assert_eq!(dmac.channels[dmac_ch::GIF].tadr, 0x4020);
        assert!(dmac.step_gif_channel(&mut gif, &ram, &spr)); // QWC 1 at 0x4000 -> MADR=0x4010
        assert!(dmac.step_gif_channel(&mut gif, &ram, &spr)); // QWC 2 at 0x4010 -> MADR=0x4020
                                                              // Next ReadTag at `TADR = 0x4020 == D8_MADR` stalls again with `MEIS`.
        assert!(!dmac.step_gif_channel(&mut gif, &ram, &spr));
        assert_ne!(dmac.d_stat & d_stat_bits::MEIS, 0);

        // Now push a 1-QWC `REFE` tag at `0x4020` pointing to EXTERNAL RAM `0x8000` (outside MFIFO!)
        // with `QWC = 2`. `D8_MADR` becomes `0x4030`; `REFE` advances `TADR` to `0x4030 == D8_MADR`,
        // raising `MEIS` while STILL transferring both external QWCs from `0x8000..0x8020` cleanly!
        dmac.write32(
            0x1000_E010,
            d_stat_bits::MEIS,
            &mut ram,
            &mut spr,
            &mut sched,
        );
        ram[0x8000..0x8008].copy_from_slice(&(1u64 | (1u64 << 15) | (1u64 << 60)).to_le_bytes());
        ram[0x8008..0x8010].copy_from_slice(&0xEu64.to_le_bytes());
        ram[0x8010..0x8018].copy_from_slice(&0x1234u64.to_le_bytes());
        ram[0x8018..0x8020].copy_from_slice(&0x46u64.to_le_bytes()); // TEST_1

        spr[0x30..0x34].copy_from_slice(&2u32.to_le_bytes()); // REFE (id = 0), qwc = 2
        spr[0x34..0x38].copy_from_slice(&0x8000u32.to_le_bytes());
        dmac.write32(0x1000_D080, 0x0030, &mut ram, &mut spr, &mut sched);
        dmac.write32(0x1000_D020, 1, &mut ram, &mut spr, &mut sched);
        dmac.write32(0x1000_D000, chcr_bits::STR, &mut ram, &mut spr, &mut sched);
        assert_eq!(dmac.channels[dmac_ch::FROM_SPR].madr, 0x4030);

        assert!(dmac.step_gif_channel(&mut gif, &ram, &spr)); // REFE read at 0x4020 -> TADR=0x4030 (MEIS!), MADR=0x8000
        assert_ne!(dmac.d_stat & d_stat_bits::MEIS, 0);
        assert_eq!(dmac.channels[dmac_ch::GIF].madr, 0x8000);
        assert!(dmac.step_gif_channel(&mut gif, &ram, &spr)); // External QWC 0 from 0x8000 (NOT wrapped!)
        assert_eq!(dmac.channels[dmac_ch::GIF].madr, 0x8010);
        assert!(dmac.step_gif_channel(&mut gif, &ram, &spr)); // External QWC 1 from 0x8010 -> completes!
        assert!(!dmac.is_channel_active(dmac_ch::GIF));
        assert_ne!(dmac.d_stat & (1 << dmac_ch::GIF), 0);

        // Drain GIF FIFO into GS and confirm both packets executed cleanly.
        for _ in 0..8 {
            let _ = gif.step(&mut gs, &mut intc);
        }
        assert_eq!(gs.internal_write_count, 2);
    }

    #[test]
    fn dmac_std_refs_stall_and_wakeup_on_d_stadr_update() {
        use crate::vif::{VifKind, VifUnit};

        let mut dmac = EeDmac::new();
        let mut ram = vec![0u8; EE_RAM_SIZE];
        let mut spr = vec![0u8; SCRATCHPAD_SIZE];
        let mut sched = Scheduler::new();
        let mut vif1 = VifUnit::new(VifKind::Vif1);
        let mut gs = GsPrivilegedStub::new();

        // Enable `STD = 1` (`VIF1` stall drain) + `STS = 2` (`fromSPR` stall source).
        dmac.write32(
            0x1000_E000,
            d_ctrl_bits::DMAE | (2 << 4) | (1 << 6),
            &mut ram,
            &mut spr,
            &mut sched,
        );
        dmac.write32(0x1000_E060, 0x3000, &mut ram, &mut spr, &mut sched); // D_STADR = 0x3000

        // Chain at `0x2000`: REFS (`id = 4`, `qwc = 1`, `addr = 0x3000` -> end `0x3010 > 0x3000`!) followed by END (`0x2010`, `qwc = 0`).
        ram[0x2000..0x2004].copy_from_slice(&((4u32 << 28) | 1u32).to_le_bytes());
        ram[0x2004..0x2008].copy_from_slice(&0x3000u32.to_le_bytes());
        ram[0x2010..0x2014].copy_from_slice(&(7u32 << 28).to_le_bytes());

        // Start VIF1 Source Chain at `TADR = 0x2000`.
        dmac.write32(0x1000_9030, 0x2000, &mut ram, &mut spr, &mut sched);
        dmac.write32(
            0x1000_9000,
            chcr_bits::DIR | (1 << 2) | chcr_bits::STR,
            &mut ram,
            &mut spr,
            &mut sched,
        );

        // Must stall with `D_STAT.SIS` set and `vif_channel_can_step == false`.
        assert!(!dmac.step_vif_channel(dmac_ch::VIF1, &mut vif1, &mut gs, &mut ram, &mut spr));
        assert_ne!(dmac.d_stat & d_stat_bits::SIS, 0);
        assert!(!dmac.vif_channel_can_step(dmac_ch::VIF1, &vif1, &gs));

        // Run `D8` (`fromSPR`) writing 1 QWC at `0x3000` -> updates `D_STADR = 0x3010` and wakes `VIF1`!
        dmac.write32(0x1000_D010, 0x3000, &mut ram, &mut spr, &mut sched);
        dmac.write32(0x1000_D020, 1, &mut ram, &mut spr, &mut sched);
        dmac.write32(0x1000_D000, chcr_bits::STR, &mut ram, &mut spr, &mut sched);
        assert_eq!(dmac.d_stadr, 0x3010);
        assert!(dmac.vif_channel_can_step(dmac_ch::VIF1, &vif1, &gs));

        // VIF1 resumes and completes REFS + END cleanly.
        assert!(dmac.step_vif_channel(dmac_ch::VIF1, &mut vif1, &mut gs, &mut ram, &mut spr)); // ReadTag REFS
        assert!(dmac.step_vif_channel(dmac_ch::VIF1, &mut vif1, &mut gs, &mut ram, &mut spr)); // TransferData 1 QWC
        assert!(dmac.step_vif_channel(dmac_ch::VIF1, &mut vif1, &mut gs, &mut ram, &mut spr)); // ReadTag END (qwc=0) -> complete
        assert!(!dmac.is_channel_active(dmac_ch::VIF1));
    }

    #[test]
    fn dmac_gif_chain_tte1_ignores_upper64_and_records_tag() {
        use crate::bus::intc::EeIntc;

        let mut dmac = EeDmac::new();
        let mut ram = vec![0u8; EE_RAM_SIZE];
        let mut spr = vec![0u8; SCRATCHPAD_SIZE];
        let mut sched = Scheduler::new();
        let mut gif = GifUnit::new();
        let mut gs = GsPrivilegedStub::new();
        let mut intc = EeIntc::new();

        // Tag 0 at 0x2000: CNT (id=1, qwc=2) with non-zero upper64 sentinel 0xDEAD_BEEF_CAFE_BABE.
        ram[0x2000..0x2008].copy_from_slice(&0x0000_0000_1000_0002u64.to_le_bytes());
        ram[0x2008..0x2010].copy_from_slice(&0xDEAD_BEEF_CAFE_BABEu64.to_le_bytes());
        // 2 QWCs: GIFtag(NLOOP=1, EOP=0, PACKED, NREG=1, A+D) + FOGCOL = 0x112233.
        ram[0x2010..0x2018].copy_from_slice(&(1u64 | (1u64 << 60)).to_le_bytes());
        ram[0x2018..0x2020].copy_from_slice(&0xEu64.to_le_bytes());
        ram[0x2020..0x2028].copy_from_slice(&0x0011_2233u64.to_le_bytes());
        ram[0x2028..0x2030].copy_from_slice(&0x3Du64.to_le_bytes()); // FOGCOL

        // Tag 1 at 0x2030: END (id=7, qwc=2) with non-zero upper64 sentinel 0x1122_3344_5566_7788.
        ram[0x2030..0x2038].copy_from_slice(&0x0000_0000_7000_0002u64.to_le_bytes());
        ram[0x2038..0x2040].copy_from_slice(&0x1122_3344_5566_7788u64.to_le_bytes());
        // 2 QWCs: GIFtag(NLOOP=1, EOP=1, PACKED, NREG=1, A+D) + LABEL = 0x0000_00FF_0000_00A5.
        ram[0x2040..0x2048].copy_from_slice(&(1u64 | (1u64 << 15) | (1u64 << 60)).to_le_bytes());
        ram[0x2048..0x2050].copy_from_slice(&0xEu64.to_le_bytes());
        ram[0x2050..0x2058].copy_from_slice(&0x0000_00FF_0000_00A5u64.to_le_bytes());
        ram[0x2058..0x2060].copy_from_slice(&0x62u64.to_le_bytes()); // LABEL

        // Kick D2 with chcr = 0x0000_0145 (DIR=1, MOD=1 [Chain], TTE=1, STR=1).
        dmac.write32(0x1000_A020, 0, &mut ram, &mut spr, &mut sched);
        dmac.write32(0x1000_A030, 0x2000, &mut ram, &mut spr, &mut sched);
        dmac.write32(0x1000_A000, 0x0000_0145, &mut ram, &mut spr, &mut sched);

        assert!(dmac.unimplemented_transfer.is_none());
        assert!(dmac.gif_channel_can_step(&gif));

        for _ in 0..16 {
            if !dmac.is_channel_active(dmac_ch::GIF) {
                break;
            }
            assert!(dmac.step_gif_channel(&mut gif, &ram, &spr));
        }
        assert!(!dmac.is_channel_active(dmac_ch::GIF));
        assert_ne!(dmac.d_stat & (1 << dmac_ch::GIF), 0);

        for _ in 0..16 {
            let _ = gif.step(&mut gs, &mut intc);
        }
        assert_eq!(gs.internal_write_count, 2);
        assert_eq!(gs.core.internal_reg(0x3D), 0x0011_2233);
        assert_eq!(gs.siglblid >> 32, 0xA5);

        assert_eq!(dmac.gif_tte_tags_total(), 2);
        assert_eq!(
            dmac.gif_tte_tags(),
            &[
                GifTteTagRecord {
                    tadr: 0x2000,
                    tag_id: 1,
                    qwc: 2,
                    upper64: 0xDEAD_BEEF_CAFE_BABE,
                },
                GifTteTagRecord {
                    tadr: 0x2030,
                    tag_id: 7,
                    qwc: 2,
                    upper64: 0x1122_3344_5566_7788,
                },
            ]
        );
    }

    #[test]
    fn dmac_mark_ram_dirty_range_handles_unaligned_mid_granule_start_end_and_wrap() {
        let drain = |bus: &mut crate::bus::Bus| -> Vec<u32> {
            let mut out = Vec::new();
            bus.drain_smc_dirty_granules(|g| out.push(g));
            out
        };

        let mut bus = crate::bus::Bus::new();

        // 1. Zero length marks nothing.
        bus.dmac.mark_ram_dirty_range(0x10F0, 0);
        assert!(!bus.has_smc_dirty_granules());
        assert!(drain(&mut bus).is_empty());

        // 2. Mid-granule start (`0x10F0`) ending on exact granule boundary (`0x10FF`, len=16):
        //    only granule `0x10` (`0x1000..0x10FF`).
        bus.dmac.mark_ram_dirty_range(0x10F0, 16);
        assert_eq!(drain(&mut bus), vec![0x10]);

        // 3. Unaligned 16-byte range crossing one boundary (`0x10F8..0x1108`): granules `0x10`, `0x11`.
        bus.dmac.mark_ram_dirty_range(0x10F8, 16);
        assert_eq!(drain(&mut bus), vec![0x10, 0x11]);

        // 4. Multi-granule range starting mid-granule (`0x1083`) and ending mid-granule (`0x1327`):
        //    must mark ONLY `{0x10, 0x11, 0x12, 0x13}` (never `0x0F` or `0x14`).
        bus.dmac.mark_ram_dirty_range(0x1083, 0x1327 - 0x1083 + 1);
        assert_eq!(drain(&mut bus), vec![0x10, 0x11, 0x12, 0x13]);

        // 5. Wraparound across 32 MiB RDRAM end (`0x01FF_FF80`, len `0x100` -> `0x01FF_FF80..0x0200_0080`):
        //    must mark last granule `(32 MiB / 256) - 1 = 131_071` and granule `0`.
        let last_granule = ((EE_RAM_SIZE >> ps2_common::SMC_GRANULE_SHIFT) - 1) as u32;
        bus.dmac.mark_ram_dirty_range(EE_RAM_SIZE - 0x80, 0x100);
        assert_eq!(drain(&mut bus), vec![0, last_granule]);
        assert!(!bus.has_smc_dirty_granules());
    }

    #[test]
    fn dmac_str1_chcr_write_only_updates_str_preserving_tag() {
        let mut dmac = EeDmac::new();
        let mut ram = vec![0u8; 0x10000];
        let mut spr = vec![0u8; SCRATCHPAD_SIZE];
        let mut sched = Scheduler::new();
        dmac.write32(
            0x1000_E000,
            d_ctrl_bits::DMAE,
            &mut ram,
            &mut spr,
            &mut sched,
        );

        // Set up D6 (`SIF1`) in chain mode with `TAG = 0x3000` (`REF`) and `QWC = 3`.
        dmac.write32(0x1000_C410, 0x0000_2000, &mut ram, &mut spr, &mut sched);
        dmac.write32(0x1000_C420, 3, &mut ram, &mut spr, &mut sched);
        dmac.write32(0x1000_C430, 0x0000_1000, &mut ram, &mut spr, &mut sched);
        dmac.write32(0x1000_C400, 0x3000_0184, &mut ram, &mut spr, &mut sched);
        assert_eq!(dmac.read32(0x1000_C400), 0x3000_0184);

        // Writing `0x0000_0000` while `STR == 1` only clears `STR`, preserving `TAG=0x3000` & `0x84`.
        dmac.write32(0x1000_C400, 0x0000_0000, &mut ram, &mut spr, &mut sched);
        assert_eq!(dmac.read32(0x1000_C400), 0x3000_0084);
        assert_eq!(dmac.read32(0x1000_C420), 3);

        // While `STR == 0`, CPU writes update all writable CHCR fields normally.
        dmac.write32(0x1000_C400, 0x7000_0004, &mut ram, &mut spr, &mut sched);
        assert_eq!(dmac.read32(0x1000_C400), 0x7000_0004);
    }

    #[test]
    fn dmac_chain_resume_with_nonzero_qwc_handles_ref_refe_end_and_sif0() {
        let mut ram = vec![0u8; 0x20000];
        let mut spr = vec![0u8; SCRATCHPAD_SIZE];
        let mut sched = Scheduler::new();

        // Write 4 distinct quadwords at `0x4000..0x4040` and a poison tag at `0x5000` that must
        // NOT be fetched when resuming mid-REFE or mid-END.
        for q in 0..4u32 {
            let base = 0x4000 + (q as usize) * 16;
            for w in 0..4u32 {
                ram[base + (w as usize) * 4..base + (w as usize) * 4 + 4]
                    .copy_from_slice(&(0xA000_0000 | (q << 8) | w).to_le_bytes());
            }
        }
        // Poison tag at `0x5000`: REF 2 qwords from `0x6000` (should only run when non-end).
        ram[0x5000..0x5004].copy_from_slice(&((3u32 << 28) | 2).to_le_bytes());
        ram[0x5004..0x5008].copy_from_slice(&0x6000u32.to_le_bytes());
        // Final END tag at `0x5010` with QWC=0.
        ram[0x5010..0x5014].copy_from_slice(&(7u32 << 28).to_le_bytes());
        for q in 0..2u32 {
            let base = 0x6000 + (q as usize) * 16;
            for w in 0..4u32 {
                ram[base + (w as usize) * 4..base + (w as usize) * 4 + 4]
                    .copy_from_slice(&(0xB000_0000 | (q << 8) | w).to_le_bytes());
            }
        }

        // 1. Mid-REFE (`TAG=0x0000`) resume with `QWC=2` on `D6` (`SIF1`): must drain 2 QWCs and
        //    stop WITHOUT fetching the tag at `TADR=0x5000` (`ps2tek` `#dmactags` L1764–1768).
        {
            let mut dmac = EeDmac::new();
            let mut sif = SifRegs::new();
            dmac.write32(
                0x1000_E000,
                d_ctrl_bits::DMAE,
                &mut ram,
                &mut spr,
                &mut sched,
            );
            dmac.write32(0x1000_C410, 0x4000, &mut ram, &mut spr, &mut sched);
            dmac.write32(0x1000_C420, 2, &mut ram, &mut spr, &mut sched);
            dmac.write32(0x1000_C430, 0x5000, &mut ram, &mut spr, &mut sched);
            dmac.write32(0x1000_C400, 0x0000_0184, &mut ram, &mut spr, &mut sched);

            for _ in 0..16 {
                if !dmac.is_channel_active(dmac_ch::SIF1) {
                    break;
                }
                assert!(dmac.step_sif1_channel(&mut sif, &ram, &spr));
            }
            assert!(!dmac.is_channel_active(dmac_ch::SIF1));
            assert_eq!(dmac.read32(0x1000_C430), 0x5000, "TADR must stay untouched");
            assert_eq!(sif.sif1_len(), 8); // Exactly 2 QWCs = 8 words
            assert_eq!(sif.sif1_pop_word(), Some(0xA000_0000));
        }

        // 2. Mid-END (`TAG=0x7000`) resume with `QWC=2` on `D1` (`VIF1`): drains 2 QWCs and stops.
        {
            let mut dmac = EeDmac::new();
            let mut vif1 = VifUnit::new(crate::vif::VifKind::Vif1);
            let mut gs = GsPrivilegedStub::new();
            dmac.write32(
                0x1000_E000,
                d_ctrl_bits::DMAE,
                &mut ram,
                &mut spr,
                &mut sched,
            );
            // Put 2 QWCs of VIF NOPs at `0x4100`.
            ram[0x4100..0x4120].fill(0);
            dmac.write32(0x1000_9010, 0x4100, &mut ram, &mut spr, &mut sched);
            dmac.write32(0x1000_9020, 2, &mut ram, &mut spr, &mut sched);
            dmac.write32(0x1000_9030, 0x5000, &mut ram, &mut spr, &mut sched);
            dmac.write32(0x1000_9000, 0x7000_0105, &mut ram, &mut spr, &mut sched);

            for _ in 0..16 {
                if !dmac.is_channel_active(dmac_ch::VIF1) {
                    break;
                }
                assert!(dmac.step_vif_channel(
                    dmac_ch::VIF1,
                    &mut vif1,
                    &mut gs,
                    &mut ram,
                    &mut spr
                ));
            }
            assert!(!dmac.is_channel_active(dmac_ch::VIF1));
            assert_eq!(dmac.read32(0x1000_9010), 0x4120);
            assert_eq!(dmac.read32(0x1000_9030), 0x5000);
        }

        // 3. Mid-REF (`TAG=0x3000`) resume with `QWC=2` on `D6` (`SIF1`): drains 2 QWCs from
        //    `0x4000`, THEN fetches `0x5000` (REF 2 QWCs from `0x6000`) and `0x5010` (END 0).
        {
            let mut dmac = EeDmac::new();
            let mut sif = SifRegs::new();
            dmac.write32(
                0x1000_E000,
                d_ctrl_bits::DMAE,
                &mut ram,
                &mut spr,
                &mut sched,
            );
            dmac.write32(0x1000_C410, 0x4000, &mut ram, &mut spr, &mut sched);
            dmac.write32(0x1000_C420, 2, &mut ram, &mut spr, &mut sched);
            dmac.write32(0x1000_C430, 0x5000, &mut ram, &mut spr, &mut sched);
            dmac.write32(0x1000_C400, 0x3000_0184, &mut ram, &mut spr, &mut sched);

            for _ in 0..16 {
                if !dmac.is_channel_active(dmac_ch::SIF1) {
                    break;
                }
                assert!(dmac.step_sif1_channel(&mut sif, &ram, &spr));
            }
            assert!(!dmac.is_channel_active(dmac_ch::SIF1));
            assert_eq!(sif.sif1_len(), 16); // 2 resumed + 2 fetched QWCs = 16 words
            let mut words = Vec::new();
            while let Some(w) = sif.sif1_pop_word() {
                words.push(w);
            }
            assert_eq!(words[0], 0xA000_0000);
            assert_eq!(words[4], 0xA000_0100);
            assert_eq!(words[8], 0xB000_0000);
            assert_eq!(words[12], 0xB000_0100);
        }

        // 4. `D5` (`SIF0` Destination Chain) start with `QWC=1` and non-end `TAG=0x1000` (`CNT`):
        //    drains 1 QWC into `MADR=0x7000`, then pops an `END` dest tag from `sif0_fifo`
        //    writing 1 QWC into `0x7100`.
        {
            let mut dmac = EeDmac::new();
            let mut sif = SifRegs::new();
            dmac.write32(
                0x1000_E000,
                d_ctrl_bits::DMAE,
                &mut ram,
                &mut spr,
                &mut sched,
            );
            // Push 1 resumed payload QWC + 1 END dest tag (`qwc=1, addr=0x7100`) + 1 payload QWC.
            for w in [0x1111_0000u32, 0x1111_0001, 0x1111_0002, 0x1111_0003] {
                assert!(sif.sif0_push_word(w));
            }
            for w in [(7u32 << 28) | 1, 0x7100, 0, 0] {
                assert!(sif.sif0_push_word(w));
            }
            for w in [0x2222_0000u32, 0x2222_0001, 0x2222_0002, 0x2222_0003] {
                assert!(sif.sif0_push_word(w));
            }

            dmac.write32(0x1000_C010, 0x7000, &mut ram, &mut spr, &mut sched);
            dmac.write32(0x1000_C020, 1, &mut ram, &mut spr, &mut sched);
            dmac.write32(0x1000_C000, 0x1000_0104, &mut ram, &mut spr, &mut sched);

            for _ in 0..16 {
                if !dmac.is_channel_active(dmac_ch::SIF0) {
                    break;
                }
                assert!(dmac.step_sif0_channel(&mut sif, &mut ram, &mut spr));
            }
            assert!(!dmac.is_channel_active(dmac_ch::SIF0));
            assert_eq!(sif.sif0_len(), 0);
            assert_eq!(read_le_u32(&ram, 0x7000), 0x1111_0000);
            assert_eq!(read_le_u32(&ram, 0x7100), 0x2222_0000);
        }
    }

    #[test]
    fn dmac_spr_chain_start_with_nonzero_qwc_drains_before_fetching_tag() {
        let mut dmac = EeDmac::new();
        let mut ram = vec![0u8; 0x20000];
        let mut spr = vec![0u8; SCRATCHPAD_SIZE];
        let mut sched = Scheduler::new();
        dmac.write32(
            0x1000_E000,
            d_ctrl_bits::DMAE,
            &mut ram,
            &mut spr,
            &mut sched,
        );

        // 1. `D9` (`toSPR` Source Chain) with `QWC=1` and non-end `TAG=0x3000` (`REF`):
        //    drains 1 QWC from `MADR=0x2000` to `SPR[0x0000]`, then fetches `END` tag at
        //    `TADR=0x2100` carrying 1 inline QWC at `0x2110` into `SPR[0x0010]`.
        ram[0x2000..0x2004].copy_from_slice(&0xCAFE_0001u32.to_le_bytes());
        ram[0x2100..0x2104].copy_from_slice(&((7u32 << 28) | 1).to_le_bytes());
        ram[0x2110..0x2114].copy_from_slice(&0xCAFE_0002u32.to_le_bytes());
        dmac.write32(0x1000_D480, 0x0000, &mut ram, &mut spr, &mut sched);
        dmac.write32(0x1000_D410, 0x2000, &mut ram, &mut spr, &mut sched);
        dmac.write32(0x1000_D420, 1, &mut ram, &mut spr, &mut sched);
        dmac.write32(0x1000_D430, 0x2100, &mut ram, &mut spr, &mut sched);
        dmac.write32(0x1000_D400, 0x3000_0105, &mut ram, &mut spr, &mut sched);
        assert_eq!(read_le_u32(&spr, 0x0000), 0xCAFE_0001);
        assert_eq!(read_le_u32(&spr, 0x0010), 0xCAFE_0002);
        dmac.complete_channel(dmac_ch::TO_SPR);

        // 2. `D9` (`toSPR` Source Chain) with `QWC=1` and `TAG=0x0000` (`REFE`):
        //    drains 1 QWC from `0x2000` to `SPR[0x0040]` and stops without fetching `TADR=0x2100`.
        spr[0x0050..0x0054].copy_from_slice(&0xDEAD_BEEFu32.to_le_bytes());
        dmac.write32(0x1000_D480, 0x0040, &mut ram, &mut spr, &mut sched);
        dmac.write32(0x1000_D410, 0x2000, &mut ram, &mut spr, &mut sched);
        dmac.write32(0x1000_D420, 1, &mut ram, &mut spr, &mut sched);
        dmac.write32(0x1000_D430, 0x2100, &mut ram, &mut spr, &mut sched);
        dmac.write32(0x1000_D400, 0x0000_0105, &mut ram, &mut spr, &mut sched);
        assert_eq!(read_le_u32(&spr, 0x0040), 0xCAFE_0001);
        assert_eq!(read_le_u32(&spr, 0x0050), 0xDEAD_BEEF);
        dmac.complete_channel(dmac_ch::TO_SPR);

        // 3. `D8` (`fromSPR` Dest Chain) with `QWC=1` and `TAG=0x1000` (`CNT`):
        //    drains 1 QWC from `SPR[0x0100]` to `RAM[0x3000]`, then reads `END` dest tag at
        //    `SPR[0x0110]` (`qwc=1, addr=0x3100`) and copies `SPR[0x0120]` to `RAM[0x3100]`.
        spr[0x0100..0x0104].copy_from_slice(&0xFACE_0001u32.to_le_bytes());
        spr[0x0110..0x0114].copy_from_slice(&((7u32 << 28) | 1).to_le_bytes());
        spr[0x0114..0x0118].copy_from_slice(&0x3100u32.to_le_bytes());
        spr[0x0120..0x0124].copy_from_slice(&0xFACE_0002u32.to_le_bytes());
        dmac.write32(0x1000_D080, 0x0100, &mut ram, &mut spr, &mut sched);
        dmac.write32(0x1000_D010, 0x3000, &mut ram, &mut spr, &mut sched);
        dmac.write32(0x1000_D020, 1, &mut ram, &mut spr, &mut sched);
        dmac.write32(0x1000_D000, 0x1000_0104, &mut ram, &mut spr, &mut sched);
        assert_eq!(read_le_u32(&ram, 0x3000), 0xFACE_0001);
        assert_eq!(read_le_u32(&ram, 0x3100), 0xFACE_0002);
        dmac.complete_channel(dmac_ch::FROM_SPR);

        // 4. `D8` (`fromSPR` Dest Chain) with `QWC=1` and `TAG=0x7000` (`END`):
        //    drains 1 QWC from `SPR[0x0100]` to `RAM[0x3200]` and stops without reading `SPR[0x0110]`.
        ram[0x3100..0x3104].copy_from_slice(&0x5555_AAAAu32.to_le_bytes());
        dmac.write32(0x1000_D080, 0x0100, &mut ram, &mut spr, &mut sched);
        dmac.write32(0x1000_D010, 0x3200, &mut ram, &mut spr, &mut sched);
        dmac.write32(0x1000_D020, 1, &mut ram, &mut spr, &mut sched);
        dmac.write32(0x1000_D000, 0x7000_0104, &mut ram, &mut spr, &mut sched);
        assert_eq!(read_le_u32(&ram, 0x3200), 0xFACE_0001);
        assert_eq!(read_le_u32(&ram, 0x3100), 0x5555_AAAA);
    }
}

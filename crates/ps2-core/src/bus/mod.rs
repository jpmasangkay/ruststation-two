//! Emotion Engine System Bus, Physical/Virtual Memory Dispatch, and Core I/O Map.
//!
//! Primary source references:
//! - `ps2tek` (`https://psi-rockin.github.io/ps2tek/#memorymap` & `https://psi-rockin.github.io/ps2tek/#iomaps`):
//!   * `0x0000_0000..=0x01FF_FFFF`: 32 MB Main RDRAM (`8`/`16`/`32`/`64`/`128`-bit).
//!   * `0x1000_0000..=0x1000_FFFF`: 64 KB EE I/O Registers (`Timers`, `INTC`, `DMAC`, `SIF`, `MCH`, `KPUTCHAR`).
//!   * `0x1100_0000..=0x1100_FFFF`: 64 KB VU0/VU1 Micro & Data Memory window:
//!     - `0x1100_0000..=0x1100_0FFF`: 4 KB VU0 Micro Memory (`ps2tek` `#memorymap`).
//!     - `0x1100_4000..=0x1100_4FFF`: 4 KB VU0 Data Memory (`ps2tek` `#memorymap`).
//!     - `0x1100_8000..=0x1100_BFFF`: 16 KB VU1 Micro Memory (`ps2tek` `#memorymap`).
//!     - `0x1100_C000..=0x1100_FFFF`: 16 KB VU1 Data Memory (`ps2tek` `#memorymap`).
//!   * `0x1200_0000..=0x1200_1FFF`: 8 KB GS Privileged Registers (`64`-bit slots).
//!   * `0x1C00_0000..=0x1C1F_FFFF`: 2 MB IOP Main RAM mirror.
//!   * `0x1FC0_0000..=0x1FFF_FFFF`: 4 MB System BIOS ROM (Read-Only).
//!   * `0x7000_0000..=0x7000_3FFF`: 16 KB Scratchpad SRAM (`8`/`16`/`32`/`64`/`128`-bit).

pub mod dev9;
pub mod dmac;
pub mod gs_stub;
pub mod intc;
pub mod iop_timers;
pub mod ipu;
pub mod rdram_mch;
pub mod sif;
pub mod sio2;
pub mod timers;

use ps2_cdvd::bios::{BiosGeneration, EROM_EARLY_PHYS_BASE, ROM1_PHYS_BASE, ROM2_PHYS_BASE};
use ps2_cdvd::{BiosCompanions, BiosInfo, CdvdController, VideoMode};
use ps2_common::{FastmemArena, GuestMemory, Reg128, VmemConfig};
use ps2_spu2::core::ADMA_BLOCK_HALFWORDS;
use ps2_spu2::Spu2;

use crate::gif::GifUnit;
use crate::mmu::{Tlb, TlbEntry, TranslatedAddr, Vtlb, VtlbTarget};
use crate::mtgs::{MtgsStats, MtgsSyncReason};
use crate::mtvu::{
    MtvuDmaSink, MtvuHandle, MtvuInitState, MtvuNoProgressError, MtvuQuerySink, MtvuStats,
    MtvuSyncReason, MtvuWaitPhase, GIF_FLAG_IMT, GIF_FLAG_PATH3_ACTIVE, GIF_FLAG_PATH3_BUSY,
    GIF_FLAG_PATH3_IMAGE, GIF_FLAG_PAUSED,
};
use crate::scheduler::{
    HardwareEventKind, Scheduler, IOP_TIMESLICE_EE_CYCLES, SPU2_BATCH_EE_CYCLES,
    SPU2_SAMPLE_EE_CYCLES,
};
use crate::vif::{VifKind, VifUnit};
use crate::vu::micro::{exec_macro_op, VuMicroIo};
use crate::vu::{
    VuInterpreterRunner, VuMicroRunner, VuState, VuUnit, VU0_TPC_MASK, VU1_TPC_MASK, VU_REVISION_ID,
};

pub use dev9::{Dev9Controller, EarlyDveI2c};
pub use dmac::{DmaChannel, EeDmac, GifTteTagRecord, Sif1EeStepTrace, UnimplementedDmaTransfer};
pub use gs_stub::GsPrivilegedStub;
pub use intc::{EeIntc, IntcFlags, IopIntc, IopIrqFlags};
pub use iop_timers::IopTimers;
pub use ipu::{IpuCmdOutcome, IpuStepResult, IpuUnit};
pub use rdram_mch::RdramMch;
pub use sif::{
    FirstSifAnomaly, InvalidIopSif1TagError, IopSif1AddrDiagnostic, Sif1ConservationStats, SifRegs,
    SifSide, SifTraceEvent, SifTraceKind, SifTraceLog, SifTraceSummary, IOP_RAM_VALID_ADDR_LIMIT,
    MAX_SIF_TRACE_ENTRIES, MAX_VALID_IOP_SIF1_WORDS,
};
pub use sio2::{
    Ds2Button, DualShock2InputSnapshot, DualShock2State, MemCardError, Sio2Controller,
    Sio2MemCardSlot, DS2_STICK_CENTER, MC_IMAGE_SIZE,
};
pub use timers::EeTimers;

/// 32 MB Main RDRAM size in bytes (`ps2tek` `#memorymap`, `FETCHED`).
pub const EE_RAM_SIZE: usize = 32 * 1024 * 1024;
/// 16 KB Scratchpad SRAM size in bytes (`ps2tek` `#memorymap`, `FETCHED`).
pub const SCRATCHPAD_SIZE: usize = 16 * 1024;
/// 4 MB System BIOS ROM size in bytes (`ps2tek` `#memorymap`, `FETCHED`).
pub const BIOS_SIZE: usize = 4 * 1024 * 1024;
/// 2 MB IOP Main RAM size in bytes (`ps2tek` `#memorymap`, `FETCHED`).
pub const IOP_RAM_SIZE: usize = 2 * 1024 * 1024;
/// 1 KB IOP Scratchpad SRAM size in bytes (`0x1F80_0000..=0x1F80_03FF`, `ps2tek` `#memorymap`, `FETCHED`).
pub const IOP_SCRATCHPAD_SIZE: usize = 1024;
/// 64 KB VU0/1 memory window (`ps2tek` `#memorymap`, `FETCHED`).
pub const VU_MEM_WINDOW_SIZE: usize = 64 * 1024;

/// Emotion Engine on-chip Serial I/O (`EE_SIO` / UART, `0x1000_F100..=0x1000_F1C0`).
///
/// Primary source references (`FETCHED`):
/// - `ps2tek` (`https://psi-rockin.github.io/ps2tek/#iomaps`, `local/ps2tek/index.html` line 212):
///   * `0x1000_F180` (`KPUTCHAR` / `SIO_TXFIFO`, 8-bit): kernel serial console character output.
/// - `ps2sdk` (`ee/kernel/include/sio.h` & `ee/kernel/src/sio.c`, `FETCHED`):
///   * `0x1000_F100` (`SIO_LCR`): Line Control Register.
///   * `0x1000_F110` (`SIO_LSR`): Line Status Register.
///   * `0x1000_F120` (`SIO_IER`): Interrupt Enable Register.
///   * `0x1000_F130` (`SIO_ISR`): Interrupt Status Register (`sio_putc` polls `(_lw(SIO_ISR) & 0xf000) == 0x8000`
///     for TX FIFO full; `0` = ready to transmit; bits `0..=2` write-1-to-clear).
///   * `0x1000_F140` (`SIO_FCR`): FIFO Control Register.
///   * `0x1000_F150` (`SIO_BGR`): Baud Rate Generator Register.
///   * `0x1000_F180` (`SIO_TXFIFO`): Transmit FIFO.
///   * `0x1000_F1C0` (`SIO_RXFIFO`): Receive FIFO.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct EeSio {
    /// `0x1000_F100` (`SIO_LCR`): Line Control Register.
    pub lcr: u32,
    /// `0x1000_F110` (`SIO_LSR`): Line Status Register.
    pub lsr: u32,
    /// `0x1000_F120` (`SIO_IER`): Interrupt Enable Register.
    pub ier: u32,
    /// `0x1000_F130` (`SIO_ISR`): Interrupt Status Register.
    pub isr: u32,
    /// `0x1000_F140` (`SIO_FCR`): FIFO Control Register.
    pub fcr: u32,
    /// `0x1000_F150` (`SIO_BGR`): Baud Rate Generator Register.
    pub bgr: u32,
    /// `0x1000_F1C0` (`SIO_RXFIFO`): Receive FIFO.
    pub rxfifo: u32,
}

/// R3000A IOP Sub-System Bus Controller (`SSBUSC`) and Memory Control registers.
///
/// Primary source references (`FETCHED`):
/// - `ps2sdk` (`iop/system/ssbusc/include/ssbusc.h`, `iop/system/ssbusc/src/ssbusc.c`,
///   `common/include/iop_regs.h`, and `common/include/iop_mmio_hwport.h`, `FETCHED`):
///   * `0x1F80_1000..=0x1F80_1020`: `ssbus1_mmio_hwport_t` device base and delay/configuration
///     registers (`0x1F80_1010` = `BIOS_ROM` delay/size; bit 12 `0x1000` is `ATYP` [`0 = 8-bit`, `1 = 16-bit`],
///     preserved via read-modify-write during IOP BIOS boot at `PC = 0xBFC0_20C4`).
///   * `0x1F80_1060`: `A_PS1_RAM_SIZE` (`RAM_SIZE` register).
///   * `0x1F80_1400..=0x1F80_1420`: `ssbus2_mmio_hwport_t` extended PS2 `SSBUSC` base/delay registers.
// TODO(verify): `ps2tek` (`FETCHED`) omits the IOP `SSBUSC` timing/delay register bitfields (`0x1F80_1000..=0x1F80_1020`,
// `0x1F80_1060`, `0x1F80_1400..=0x1F80_1420`); verified against `ps2sdk` `iop/system/ssbusc/include/ssbusc.h` (`FETCHED`).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct IopSsbusc {
    /// `0x1F80_1000..=0x1F80_1023` (`9` words: `EXP1_BASE` .. `COM_DELAY`).
    pub memctrl1: [u32; 9],
    /// `0x1F80_1060` (`RAM_SIZE`).
    pub ram_size: u32,
    /// `0x1F80_1400..=0x1F80_1423` (`9` words: PS2 extended `SSBUSC` base/delay registers).
    pub ssbus_ext: [u32; 9],
}

/// Per-channel R3000A IOP DMA Controller registers (`Dn_MADR`, `Dn_BCR`, `Dn_CHCR`, `Dn_TADR`).
///
/// Primary source references (`FETCHED`):
/// - `ps2tek` (`https://psi-rockin.github.io/ps2tek/#iopdma`, `local/ps2tek/index.html` lines 3970-4050).
/// - `ps2sdk` (`iop/system/dmacman/src/dmacman.c` lines 20-73, 108-340).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct IopDmacChannel {
    /// `Dn_MADR` (`+0x0`): Start address in IOP RAM (24-bit, `0x00FF_FFFF` mask).
    pub madr: u32,
    /// `Dn_BCR` (`+0x4`): Block Control Register (`[15:0]` block size in words, `[31:16]` block count).
    pub bcr: u32,
    /// `Dn_CHCR` (`+0x8`): Channel Control Register (bit `24` = start/busy).
    pub chcr: u32,
    /// `Dn_TADR` (`+0xC`): Tag Address Register in IOP RAM (24-bit, used in chain mode on `SPU`, `SIF0`, `SIF1`).
    pub tadr: u32,
}

/// Incremental transfer phase for IOP DMA channels `9` (`SIF0`) and `10` (`SIF1`).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub enum IopSifDmaPhase {
    #[default]
    Idle,
    /// Chain mode (`MOD == 3`): waiting to fetch next IOP chain tag (`TADR` on Ch 9 or `sif1_fifo` on Ch 10).
    ReadTag,
    /// Streaming `words_left` payload words + `pad_left` QWC-alignment words.
    TransferData,
}

/// Resumable state for IOP DMA `SIF0` (Ch 9) and `SIF1` (Ch 10).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct IopSifDmaState {
    pub phase: IopSifDmaPhase,
    pub words_left: u32,
    pub pad_left: u8,
    pub tag_irq: bool,
    pub tag_end: bool,
}

/// R3000A IOP DMA Controller channel, priority, and interrupt control registers
/// (`0x1F80_1080..=0x1F80_10F4`, `0x1F80_1500..=0x1F80_157C`, `0x1F80_15F0`).
///
/// Primary source references (`FETCHED`):
/// - `ps2tek` (`https://psi-rockin.github.io/ps2tek/#iopdma`, `local/ps2tek/index.html` lines 3965-4118):
///   * `0x1F80_1080..=0x1F80_10EC`: Channels `0..6` (`MDECin`, `MDECout`, `SIF2`, `CDVD`, `SPU1`, `PIO`, `OTC`).
///   * `0x1F80_10F0` (`DPCR`): DMA Priority/Enable for channels 0..6 (initial value on PS2 reset: `0x0777_7777`).
///   * `0x1F80_10F4` (`DICR`): DMA Interrupt Register for channels 0..6 (bits `24..=30` write-1-to-clear,
///     bit `31` = `DICR.15 | (DICR.23 && (DICR.24..30 || DICR2.24..29))` when `DMACINTEN.0 == 1`).
///   * `0x1F80_1500..=0x1F80_155C`: Channels `7..12` (`SPU2`, `DEV9`, `SIF0`, `SIF1`, `SIO2in`, `SIO2out`).
///   * `0x1F80_1570` (`DPCR2`): DMA Priority/Enable 2 for channels 7..12.
///   * `0x1F80_1574` (`DICR2`): DMA Interrupt Register 2 for channels 7..12 (bits `24..=29` write-1-to-clear).
///   * `0x1F80_1578` (`DMACEN`): Global DMA Enable (bit `0`: `0` = all transfers disabled, `1` = enabled).
///   * `0x1F80_157C` (`DMACINTEN`): Global DMA Interrupt Control (bit `0`: when `0`, master interrupt flag is `0`
///     except for bus error; bit `1`: when `1`, IRQ 3 is masked from INTC).
/// - `ps2sdk` (`iop/system/dmacman/src/dmacman.c` lines 59-64, 342-401, 453-474, `FETCHED`):
///   * `0x1F80_1560`, `0x1F80_1564`, `0x1F80_1568`: `dmac_channel_9_4_9_a` (`SIF0`), `dmac_channel_A_4_9_a` (`SIF1`),
///     `dmac_channel_4_4_9_a` (`SPU`).
///   * `0x1F80_15F0` (`DPCR3`): DMA Priority/Enable 3 for `FDMA0..2`.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct IopDmacControl {
    /// Per-channel register banks for IOP DMA channels `0..12`.
    pub channels: [IopDmacChannel; 13],
    /// `0x1F80_1560..=0x1F80_1568`: Auxiliary registers for `SIF0` (`[0]`), `SIF1` (`[1]`), and `SPU` (`[2]`).
    pub ch_aux_4_9_a: [u32; 3],
    /// `0x1F80_10F0` (`DPCR`): DMA Priority/Enable (`0..6`).
    pub dpcr: u32,
    /// `0x1F80_10F4` (`DICR`): DMA Interrupt Register (`0..6`).
    pub dicr: u32,
    /// `0x1F80_1570` (`DPCR2`): DMA Priority/Enable 2 (`7..12`).
    pub dpcr2: u32,
    /// `0x1F80_1574` (`DICR2`): DMA Interrupt Register 2 (`7..12`).
    pub dicr2: u32,
    /// `0x1F80_15F0` (`DPCR3`): DMA Priority/Enable 3 (`FDMA0..2`).
    pub dpcr3: u32,
    /// `0x1F80_1578` (`DMACEN`): Global DMA Enable.
    pub dmacen: u32,
    /// `0x1F80_157C` (`DMACINTEN`): Global DMA Interrupt Control.
    pub dmacinten: u32,
    /// Incremental chain/normal transfer cursor for IOP DMA Ch 9 (`SIF0`).
    pub sif0_state: IopSifDmaState,
    /// Incremental chain/normal transfer cursor for IOP DMA Ch 10 (`SIF1`).
    pub sif1_state: IopSifDmaState,
    /// Remaining 32-bit words in active IOP DMA Ch 4 (`[0]`, SPU2 Core 0) and Ch 7 (`[1]`, SPU2 Core 1).
    pub spu2_words_left: [u32; 2],
}

impl Default for IopDmacControl {
    fn default() -> Self {
        Self::new()
    }
}

impl IopDmacControl {
    /// Initialize IOP DMA control registers to PS2 power-on defaults (`ps2tek` `#iopdma` line 4066, `FETCHED`).
    #[inline]
    pub const fn new() -> Self {
        Self {
            channels: [IopDmacChannel {
                madr: 0,
                bcr: 0,
                chcr: 0,
                tadr: 0,
            }; 13],
            ch_aux_4_9_a: [0; 3],
            dpcr: 0x0777_7777,
            dicr: 0,
            dpcr2: 0,
            dicr2: 0,
            dpcr3: 0,
            dmacen: 0,
            // `0x1F80_157C` (`DMACINTEN`) resets to `1` (`bit 0 = 1` channel IRQs enabled,
            // `bit 1 = 0` `IRQ 3` unmasked; neither `RESET`, `INTRMAN`, nor `DMACMAN` writes
            // `0x1F80_157C` during IOP boot, `ps2sdk` `dmacman.c` & `intrman.c`, `FETCHED`).
            dmacinten: 1,
            sif0_state: IopSifDmaState {
                phase: IopSifDmaPhase::Idle,
                words_left: 0,
                pad_left: 0,
                tag_irq: false,
                tag_end: false,
            },
            sif1_state: IopSifDmaState {
                phase: IopSifDmaPhase::Idle,
                words_left: 0,
                pad_left: 0,
                tag_irq: false,
                tag_end: false,
            },
            spu2_words_left: [0; 2],
        }
    }

    /// Return `true` when channel `ch` (`0..=12`) has its `DPCR`/`DPCR2` enable bit (`bit 3`) set.
    #[inline(always)]
    pub const fn is_channel_enabled(&self, ch: usize) -> bool {
        if ch < 7 {
            (self.dpcr & (1u32 << (ch * 4 + 3))) != 0
        } else if ch < 13 {
            (self.dpcr2 & (1u32 << ((ch - 7) * 4 + 3))) != 0
        } else {
            false
        }
    }

    /// Read a per-channel register (`MADR`, `BCR`, `CHCR`, `TADR`) for channel `ch` (`0..12`).
    #[inline]
    pub const fn read_channel_reg(&self, ch: usize, reg_offset: u32) -> u32 {
        let c = &self.channels[ch];
        match reg_offset & 0xC {
            0x0 => c.madr,
            0x4 => c.bcr,
            0x8 => c.chcr,
            0xC => c.tadr,
            _ => 0,
        }
    }

    /// Write a per-channel register (`MADR`, `BCR`, `CHCR`, `TADR`) for channel `ch` (`0..12`).
    /// Returns `true` if `Dn_CHCR` bit 24 (`Start/Busy`) was written as `1`.
    #[inline]
    pub fn write_channel_reg(&mut self, ch: usize, reg_offset: u32, val: u32) -> bool {
        match reg_offset & 0xC {
            0x0 => {
                self.channels[ch].madr = val & 0x00FF_FFFF;
                false
            }
            0x4 => {
                self.channels[ch].bcr = val;
                false
            }
            0x8 => {
                self.channels[ch].chcr = val;
                let started = (val & (1 << 24)) != 0;
                if ch == 9 || ch == 10 {
                    let bcr = self.channels[ch].bcr;
                    let init_state = if !started {
                        IopSifDmaState::default()
                    } else {
                        let mode = (val >> 9) & 3;
                        // `ps2sdk` `sifman.c` L179 & L300 (`FETCHED`):
                        // - SIF0 (Ch 9) Source Chain uses `0x0100_0701` (`mode == 3`, `bit 8 == 1`).
                        // - SIF1 (Ch 10) Destination Chain uses `0x4100_0300` (`mode == 1`, `bit 8 == 1`),
                        //   whereas Slice mode (`sceSifDma1Transfer`, L418) uses `0x0100_0200` (`bit 8 == 0`).
                        let is_chain =
                            mode == 3 || (ch == 10 && mode == 1 && (val & (1 << 8)) != 0);
                        if is_chain {
                            IopSifDmaState {
                                phase: IopSifDmaPhase::ReadTag,
                                words_left: 0,
                                pad_left: 0,
                                tag_irq: false,
                                tag_end: false,
                            }
                        } else {
                            let raw_blk_size = bcr & 0xFFFF;
                            let blk_size = if raw_blk_size == 0 {
                                0x1_0000
                            } else {
                                raw_blk_size
                            };
                            let blk_count = if mode == 0 { 1 } else { (bcr >> 16) & 0xFFFF };
                            let words = blk_size.saturating_mul(blk_count);
                            let pad = if ch == 9 {
                                ((4 - (words & 3)) & 3) as u8
                            } else {
                                0
                            };
                            IopSifDmaState {
                                phase: IopSifDmaPhase::TransferData,
                                words_left: words,
                                pad_left: pad,
                                tag_irq: false,
                                tag_end: true,
                            }
                        }
                    };
                    if ch == 9 {
                        self.sif0_state = init_state;
                    } else {
                        self.sif1_state = init_state;
                    }
                } else if ch == 4 || ch == 7 {
                    let spu_core = usize::from(ch == 7);
                    if !started {
                        self.spu2_words_left[spu_core] = 0;
                    } else {
                        let bcr = self.channels[ch].bcr;
                        let mode = (val >> 9) & 3;
                        let raw_blk_size = bcr & 0xFFFF;
                        let blk_size = if raw_blk_size == 0 {
                            0x1_0000
                        } else {
                            raw_blk_size
                        };
                        let blk_count = if mode == 0 { 1 } else { (bcr >> 16) & 0xFFFF };
                        self.spu2_words_left[spu_core] = blk_size.saturating_mul(blk_count);
                    }
                }
                started
            }
            0xC => {
                self.channels[ch].tadr = val & 0x00FF_FFFF;
                false
            }
            _ => false,
        }
    }

    /// Conditionally set the channel's interrupt flag in `DICR`/`DICR2` (`ps2tek` `#iopdma` L4091–4105):
    /// - For a completion interrupt (`is_tag_irq == false`): only raises the flag if the channel's
    ///   interrupt mask bit (`DICR[16..22]` or `DICR2[16..21]`) is `1`.
    /// - For a chain tag IRQ (`is_tag_irq == true`): raises the flag if `DICR2[ch]` (`TQE`) is `1`,
    ///   independently of the channel's transfer interrupt mask (`ps2tek` L4100).
    ///
    /// Returns `true` if IOP `IRQ 3` (`IopIrqFlags::DMA`) is now asserted.
    #[inline]
    pub fn raise_channel_irq(&mut self, ch: usize, is_tag_irq: bool) -> bool {
        if ch < 7 {
            let enabled = if is_tag_irq {
                (self.dicr2 & (1u32 << ch)) != 0
            } else {
                (self.dicr & (1u32 << (16 + ch))) != 0
            };
            if enabled {
                self.dicr |= 1u32 << (24 + ch);
            }
        } else if ch < 13 {
            let sub = ch - 7;
            let enabled = if is_tag_irq {
                (self.dicr2 & (1u32 << ch)) != 0
            } else {
                (self.dicr2 & (1u32 << (16 + sub))) != 0
            };
            if enabled {
                self.dicr2 |= 1u32 << (24 + sub);
            }
        }
        self.recompute_master_flag();
        self.irq3_asserted()
    }

    /// Recompute `DICR.31` master interrupt flag (`ps2tek` `#iopdma` lines 4093-4094, 4116, `FETCHED`).
    #[inline]
    pub fn recompute_master_flag(&mut self) {
        let bus_err = (self.dicr & (1 << 15)) != 0;
        let ch_int_enabled = (self.dmacinten & 1) != 0 && (self.dicr & (1 << 23)) != 0;
        let any_ch_flag = ((self.dicr >> 24) & 0x7F) != 0 || ((self.dicr2 >> 24) & 0x3F) != 0;
        if bus_err || (ch_int_enabled && any_ch_flag) {
            self.dicr |= 1 << 31;
        } else {
            self.dicr &= !(1 << 31);
        }
    }

    /// Returns `true` if `DICR.31` is set and `DMACINTEN.1` does not mask `IRQ 3` (`ps2tek` `#iopdma` lines 4093, 4117, `FETCHED`).
    #[inline(always)]
    pub const fn irq3_asserted(&self) -> bool {
        (self.dicr & (1 << 31)) != 0 && (self.dmacinten & 2) == 0
    }

    /// Write `DICR` (`0x1F80_10F4`), clearing bits `24..=30` where `1` is written (`ps2tek` `#iopdma` line 4091, `FETCHED`).
    #[inline]
    pub fn write_dicr(&mut self, val: u32) {
        const RW_MASK: u32 = 0x00FF_807F;
        const W1C_MASK: u32 = 0x7F00_0000;
        let cleared_flags = (self.dicr & W1C_MASK) & !(val & W1C_MASK);
        self.dicr = (val & RW_MASK) | cleared_flags;
        self.recompute_master_flag();
    }

    /// Write `DICR2` (`0x1F80_1574`), clearing bits `24..=29` where `1` is written (`ps2tek` `#iopdma` line 4104, `FETCHED`).
    #[inline]
    pub fn write_dicr2(&mut self, val: u32) {
        const RW_MASK: u32 = 0x003F_1FFF;
        const W1C_MASK: u32 = 0x3F00_0000;
        let cleared_flags = (self.dicr2 & W1C_MASK) & !(val & W1C_MASK);
        self.dicr2 = (val & RW_MASK) | cleared_flags;
        self.recompute_master_flag();
    }
}

/// Diagnostic error recorded when the EE accesses an unimplemented hardware register.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct UnimplementedEeRegister {
    /// Physical EE address (`0x1000_0000..=0x1FFF_FFFF`).
    pub paddr: u32,
    /// Access width in bytes (`1`, `2`, `4`, or `8`).
    pub width: u8,
    /// `true` if the access was a write, `false` if a read.
    pub is_write: bool,
    /// Value written (low 32 bits, or `0` for reads).
    pub value: u32,
}

/// Diagnostic error recorded when the IOP accesses an unimplemented hardware register.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct UnimplementedIopRegister {
    /// Physical IOP address.
    pub paddr: u32,
    /// Access width in bytes (`1`, `2`, or `4`).
    pub width: u8,
    /// `true` if the access was a write, `false` if a read.
    pub is_write: bool,
    /// Value written (or `0` for reads).
    pub value: u32,
}

// TODO(verify): 4x mirroring of 4 KB VU0 Micro (0x1100_0000..=0x1100_3FFF) and 4 KB VU0 Data
// (0x1100_4000..=0x1100_7FFF) across the 16 KB windows is not explicitly stated in ps2tek #memorymap.
/// Returns `true` if two COP0 [`TlbEntry`] virtual address ranges overlap.
#[inline]
const fn tlb_entries_overlap(a: &TlbEntry, b: &TlbEntry) -> bool {
    let a_start = a.even_vbase() as u64;
    let a_span = if a.is_scratchpad() {
        SCRATCHPAD_SIZE as u64
    } else {
        (a.page_size_bytes() as u64) * 2
    };
    let b_start = b.even_vbase() as u64;
    let b_span = if b.is_scratchpad() {
        SCRATCHPAD_SIZE as u64
    } else {
        (b.page_size_bytes() as u64) * 2
    };
    a_start < b_start + b_span && b_start < a_start + a_span
}

/// Normalize a 16-bit offset within `0x1100_0000..=0x1100_FFFF` to account for 4 KB VU0 Micro/Data mirroring.
#[inline(always)]
const fn normalize_vu_mem_offset(offset: u32) -> usize {
    let off = (offset & 0xFFFF) as usize;
    if off < 0x4000 {
        off & 0x0FFF // VU0 Micro: 4 KB mirrored across 0x0000..=0x3FFF
    } else if off < 0x8000 {
        0x4000 | (off & 0x0FFF) // VU0 Data: 4 KB mirrored across 0x4000..=0x7FFF
    } else {
        off // VU1 Micro (0x8000..=0xBFFF) & VU1 Data (0xC000..=0xFFFF): 16 KB each
    }
}

/// Emotion Engine System Bus and backing memory arrays.
pub struct Bus {
    /// 32 MB Main RDRAM (`0x0000_0000..=0x01FF_FFFF`), backed by either a heap allocation or a
    /// canonical shared-mapping view into [`Self::fastmem_arena`].
    pub ram: GuestMemory,
    /// 16 KB Scratchpad SRAM (`0x7000_0000..=0x7000_3FFF`).
    pub scratchpad: GuestMemory,
    /// 4 MB System BIOS ROM (`0x1FC0_0000..=0x1FFF_FFFF`).
    pub bios: GuestMemory,
    /// Optional 4 GiB OS virtual-memory fastmem arena backing `ram`, `scratchpad`, and `bios`
    /// with coherent multi-segment aliases for `ps2-jit`.
    pub fastmem_arena: Option<FastmemArena>,
    /// 256-byte RDRAM granule dirty bitmap (`131,072` bits = `2,048 x u64` = `16 KiB`) marked by
    /// `Bus::write*` RDRAM writes for `ps2-jit` self-modifying-code (SMC) invalidation
    /// (shared [`ps2_common::SMC_GRANULE_SHIFT`]).
    pub smc_dirty_bitmap: Box<[u64; ps2_common::EE_SMC_BITMAP_WORDS]>,
    /// Second-level summary bitmap (`32 x u64` = `256` B, 1 bit per word in
    /// [`Self::smc_dirty_bitmap`]) so [`Self::drain_smc_dirty_granules`] scans only dirty words.
    pub smc_dirty_summary: [u64; ps2_common::EE_SMC_SUMMARY_WORDS],
    /// Fast summary flag indicating whether any bit in [`Self::smc_dirty_bitmap`] is set.
    pub smc_dirty_any: bool,
    /// 256-byte IOP RAM granule dirty bitmap (`8,192` bits = `128 x u64` = `1 KiB` covering 2 MiB
    /// IOP RAM) marked by all IOP RAM writes (EE mirror, IOP DMA, `Bus::iop_write*`) for `IopJit`.
    pub iop_smc_dirty_bitmap: [u64; 128],
    /// Fast summary flag indicating whether any bit in [`Self::iop_smc_dirty_bitmap`] is set.
    pub iop_smc_dirty_any: bool,
    /// Monotonic invalidation epoch bumped on every write to `VU0` micro memory (`0x1100_0000` / `VIF0 MPG`).
    pub vu0_code_epoch: u64,
    /// Monotonic invalidation epoch bumped on every write to `VU1` micro memory (`0x1100_8000` / `VIF1 MPG`).
    pub vu1_code_epoch: u64,
    /// 2 MB IOP Main RAM (`0x1C00_0000..=0x1C1F_FFFF` on EE, `0x0000_0000..=0x001F_FFFF` on IOP).
    pub iop_ram: Box<[u8]>,
    /// 1 KB IOP Scratchpad SRAM (`0x1F80_0000..=0x1F80_03FF` on IOP, `ps2tek` `#memorymap`).
    pub iop_scratchpad: Box<[u8]>,
    /// 64 KB VU0/VU1 Micro & Data memory window (`0x1100_0000..=0x1100_FFFF`).
    pub vu_mem: Box<[u8]>,
    /// Vector Unit 0 (`VU0`) architectural state (`COP2` macro + micro mode).
    pub vu0: VuState,
    /// Vector Unit 1 (`VU1`) architectural state (micro mode).
    pub vu1: VuState,
    /// Architectural 48-entry COP0 TLB.
    pub tlb: Tlb,
    /// Software 4 KB virtual-to-physical page table (`1,048,576` entries).
    pub vtlb: Vtlb,
    /// EE 16-bit Hardware Timers (`TIM0..TIM3`, `0x1000_0000..=0x1000_1FFF`).
    pub timers: EeTimers,
    /// EE Image Processing Unit core control/init registers (`IPU`, `0x1000_2000..=0x1000_203F`).
    pub ipu: IpuUnit,
    /// EE Interrupt Controller (`0x1000_F000` / `0x1000_F010`).
    pub intc: EeIntc,
    /// EE Serial I/O (`EE_SIO`, `0x1000_F100..=0x1000_F1C0`).
    pub sio: EeSio,
    /// RDRAM initialization handshake registers (`0x1000_F430` / `0x1000_F440`).
    pub rdram_mch: RdramMch,
    /// GS Privileged Registers (`0x1200_0000..=0x1200_1FFF`).
    pub gs: GsPrivilegedStub,
    /// EE 10-Channel DMA Controller (`0x1000_8000..=0x1000_E060`, `0x1000_F520`, `0x1000_F590`).
    pub dmac: EeDmac,
    /// Sub-System Interface (`SIF`) registers (`0x1000_F200..=0x1000_F260`).
    pub sif: SifRegs,
    /// IOP Sub-System Bus Controller (`SSBUSC`, `0x1F80_1000..=0x1F80_1020`, `0x1F80_1060`, `0x1F80_1400..=0x1F80_1420`).
    pub iop_ssbusc: IopSsbusc,
    /// IOP Interrupt Controller (`I_STAT` `0x1F80_1070`, `I_MASK` `0x1F80_1074`, `I_CTRL` `0x1F80_1078`).
    pub iop_intc: IopIntc,
    /// IOP Hardware Timers (`T0..T5`, `0x1F80_1100..=0x1F80_112F`, `0x1F80_1480..=0x1F80_14C3`).
    pub iop_timers: IopTimers,
    /// IOP Serial I/O 2 controller (`0x1F80_8200..=0x1F80_8283`, DualShock 2 + Memory Card slots).
    pub sio2: Sio2Controller,
    /// Expansion Bay controller (`DEV9`, `0x1F80_1460..=0x1F80_147F`, no HDD/Net Adapter attached).
    pub dev9: Dev9Controller,
    /// Launch-model `SCPH-10000` early DVE I2C bridge (`0x1A00_0000..=0x1A00_001F`, `H-DVE-01`).
    pub early_dve: EarlyDveI2c,
    /// Dual-core Sound Processing Unit 2 (`SPU2`, `0x1F90_0000..=0x1F90_07FF`, 48 voices, 2 MiB RAM).
    pub spu2: Spu2,
    /// Last EE scheduler cycle up to which [`Self::spu2`] was synchronized (`6,144`-cycle quanta).
    spu2_last_ee_cycle: u64,
    /// IOP DMA Controller global priority and interrupt registers (`0x1F80_10F0..=0x1F80_10F4`, `0x1F80_1570..=0x1F80_157C`).
    pub iop_dmac: IopDmacControl,
    /// IOP `0x1F80_1450` (`GM_IF` in `ps2sdk` `common/include/iop_regs.h` & `iop/system/intrman/src/intrman.c`, `FETCHED`):
    /// IOP mode & CPU type register (`0` on reset = PS2 mode / MIPS R3000A); bit 1 (`0x02`) rising
    /// edge triggers EE `IntcFlags::SBUS` (`sceSifIntrMain`, `ps2sdk` `sifman.c`).
    // TODO(verify): `ps2tek` `#ps1drv` line 5095 (`FETCHED`) writes `1F801570.3` (a digit-transposition typo for
    // `1F801450.3`); `ps2sdk` `iop/system/intrman/src/intrman.c` lines 51-65 (`FETCHED`) confirms `0x1F80_1450` bit 3
    // (`0x08`) selects PS1 (`1`) vs PS2 (`0`) IOP bootstrap mode.
    pub iop_gm_if: u32,
    /// IOP `0x1F80_1454`: Secondary SBUS/GM_IF control latch (`ps2sdk` `iop_mmio_hwport.h`, `FETCHED`).
    pub iop_sbus_ctrl1: u32,
    /// Shared EE/IOP `0x1F80_3204` (`BOARDINF` hardware board revision register, `ps2sdk` `boardinf.c` /
    /// `eeconf.c`, `FETCHED`; defaulted to `0x60` across retail BIOSes in Step 2, `H-BOARDINF-01`).
    pub board_info: u8,
    /// Shared EE/IOP `0x1F80_3218` (`eeconf` DVE/board configuration latch, `ps2sdk` `eeconf.c` L156, `FETCHED`).
    pub dve_latch: u8,
    /// IOP Expansion Region 2 POST2 diagnostic status latch (`0x1F80_2070`, `ps2sdk` `common/include/iop_mmio_hwport.h`, `FETCHED`).
    // TODO(verify): `ps2tek` (`FETCHED`) omits `0x1F80_2070` (`A_IOP_UNK_2070` / `HW_POST2`); written by the IOP BIOS
    // boot table (`PC = 0xBFC0_20E8`, `val = 0x0000_00FC`) as a power-on self-test status latch.
    pub iop_post2: u32,
    /// IOP `KSEG2` Cache Control registers (`0xFFFE_0130..=0xFFFE_014F`, `ps2tek` `#memorymap` line 106, `FETCHED`).
    // TODO(verify): `ps2tek` `#memorymap` line 106 (`FETCHED`) lists `FFFE0000h (KSEG2) Cache control` without
    // per-offset bitfields (`0xFFFE_0130` `BIU_CONFIG` and `0xFFFE_0140..=0xFFFE_014F`).
    pub iop_cache_ctrl: [u32; 8],
    /// CDVD optical drive controller & Mechacon/NVM interface (`0x1F40_2000..=0x1F40_203A`).
    pub cdvd: CdvdController,
    /// Parsed `ROMVER` metadata for the currently loaded 4 MB BIOS image (if valid `ROMDIR` found).
    pub bios_info: Option<BiosInfo>,
    /// Optional `rom1:` DVD Player ROM mapped at `0x1E00_0000` (`ps2sdk` `adddrv.c`, `FETCHED`).
    pub rom1: Option<Box<[u8]>>,
    /// Optional `rom2:` Chinese font/boot ROM mapped at `0x1E40_0000` (`ps2sdk` `addrom2.c`, `FETCHED`).
    pub rom2: Option<Box<[u8]>>,
    /// Optional `erom:` Encrypted DVD Player ROM (`0x1E04_0000` or `0x1E08_0000`, `ps2sdk` `eromdrv.c`).
    pub erom: Option<Box<[u8]>>,
    /// Active physical base address of `self.erom`.
    erom_phys_base: u32,
    /// Graphics Synthesizer Interface (`GIF`, `0x1000_3000..=0x1000_30AF`, `0x1000_6000..=0x1000_6FFF`).
    pub gif: GifUnit,
    /// Vector Unit Interface 0 (`VIF0`, `0x1000_3800..=0x1000_3970`, `0x1000_4000..=0x1000_4FFF`).
    pub vif0: VifUnit,
    /// Vector Unit Interface 1 (`VIF1`, `0x1000_3C00..=0x1000_3D70`, `0x1000_5000..=0x1000_5FFF`).
    pub vif1: VifUnit,
    /// Optional asynchronous Thread-2 `MTVU` worker owning `VIF1` + `VU1` (`None` = synchronous oracle).
    mtvu: Option<MtvuHandle>,
    /// When `true` (while `self.mtvu.is_some()`), `MTVU` is fenced into scheduler-paced Thread-1
    /// execution because `DMAC D2` / `GIF PATH3` is active; exits strictly on full quiescence
    /// via [`MtvuCmd::RestoreState`] -> [`MtvuAck::RestoreStateAck`].
    mtvu_d2_paced: bool,
    /// Overflow `VIF1` words staged on Thread 2 prior to entering `mtvu_d2_paced`, drained in
    /// exact stream order into `self.vif1` before subsequent `D1` QWCs.
    mtvu_fenced_staged_words: std::collections::VecDeque<u32>,
    /// Test-only mutation-check hook disabling `enter_mtvu_d2_fence()` to prove differential
    /// fuzz tests fail non-vacuously without the `D2` fence (compiled out in non-test builds).
    #[cfg(test)]
    pub(crate) mtvu_disable_d2_fence_for_test: bool,
    /// Central event-driven hardware scheduler (`294.912 MHz` EE cycle timebase).
    pub scheduler: Scheduler,
    /// Tracks whether a `HardwareEventKind::DmacTick` is currently queued in `scheduler`.
    dmac_tick_scheduled: bool,
    /// Tracks whether a `HardwareEventKind::GifTick` is currently queued in `scheduler`.
    gif_tick_scheduled: bool,
    /// When `true` (coupled EE+IOP BIOS/game mode), [`HardwareEventKind::IopTimeslice`] recurs every
    /// `IOP_TIMESLICE_EE_CYCLES` (`256` EE = `32` IOP cycles) and flags [`Self::iop_timeslice_due`].
    pub iop_coupled_enabled: bool,
    /// Set by [`HardwareEventKind::IopTimeslice`] when a coupled IOP timeslice is due.
    pub iop_timeslice_due: bool,
    /// Set when EE writes `SIF` control/FIFO registers (`0x1000_F200..=0x1000_F260`) to wake IOP early.
    pub sif_wakeup_iop: bool,
    /// Set during [`Self::step_timers`] when `VU0` executes an LIW with `UPPER_BIT_M` (`bit 29`).
    pub last_vu0_m_bit_hit: bool,
    /// Monotonic generation counter incremented by EE `CACHE` (`0x2F`) I-cache invalidation ops
    /// (`0x07` `IXIN`, `0x0B` `IHIN`, `0x0C` `BFH`), ready for Phase 3b `ps2-jit` code-cache invalidation.
    pub icache_invalidate_epoch: u64,
    /// Most recent `(vaddr, cache_op)` passed to [`Self::notify_ee_icache_invalidate`].
    pub last_icache_invalidate: (u32, u8),
    /// Captured EE/IOP serial & console stdout bytes (`KPUTCHAR` `0x1000_F180` + HLE stdout, `ps2tek` `#iomaps`, `FETCHED`).
    pub stdout_buffer: Vec<u8>,
    /// Diagnostic error set if the EE reads or writes an unimplemented EE MMIO register.
    pub pending_ee_mmio_error: Option<UnimplementedEeRegister>,
    /// Diagnostic error set if the IOP reads or writes an unimplemented IOP MMIO register.
    pub pending_iop_mmio_error: Option<UnimplementedIopRegister>,
    /// Diagnostic error set if an `MTVU` push/sync/flush loop hits its no-progress ceiling
    /// (e.g., `GIF` paused, `GS_CSR.SIGNAL` stall, or `MSKPATH3` / `D2` stall).
    pub pending_mtvu_error: Option<MtvuNoProgressError>,
    /// Optional opt-in `--fast-boot` config (`EELOAD` `rom0:OSDSYS` -> `BOOT2` substitution).
    /// Default is `None` (OFF), preserving 100% unmodified retail LLE `OSDSYS` boot.
    pub fast_boot: Option<FastBootConfig>,
    /// Fail-fast diagnostic error latched if `--fast-boot` encounters an unrecognized `EELOAD`
    /// CRT0 layout at runtime (no silent fallback).
    pub pending_fast_boot_error: Option<String>,
    /// Optional exact guest `BOOT2` ELF entry-PC watchpoint (`--stop-on-guest-boot` /
    /// `--stop-after-guest-vblanks`).
    pub guest_entry_watch: Option<GuestEntryWatch>,
    /// Optional opt-in bounded ring-tail `SIF` / `D6` / `IOP Ch 10` trace log (`--trace-sif`).
    /// `None` by default (zero allocation and zero overhead when disabled).
    pub sif_trace: Option<Box<SifTraceLog>>,
    /// Fail-fast diagnostic error latched when IOP `DMA Ch 10` (`SIF1`) decodes a `ReadTag`
    /// with `words > MAX_VALID_IOP_SIF1_WORDS` (`524,288` = 2 MiB IOP RAM). Halts `Ch 10`
    /// immediately before modifying IOP RAM.
    pub pending_sif1_tag_error: Option<InvalidIopSif1TagError>,
    /// Structured diagnostic latched when IOP `DMA Ch 10` (`SIF1`) decodes a `ReadTag` with an
    /// unaligned (`(addr & 3) != 0`) or mirrored/out-of-2-MiB (`addr >= 0x0020_0000`) address
    /// while `words <= MAX_VALID_IOP_SIF1_WORDS`.
    pub iop_sif1_addr_diag: Option<IopSif1AddrDiagnostic>,
    /// Deferred mid-run SW GS `.gs` dump recorder waiting for a quiescent GIF/GS boundary at or
    /// after `requested_start_vblank` (`None` = zero cost).
    pending_gs_recorder: Option<PendingGsRecorder>,
    /// Latched I/O error if deferred mid-run `.gs` snapshot header emission failed.
    pending_gs_recorder_error: Option<std::io::Error>,
}

/// Armed deferred mid-run `.gs` recorder waiting for a clean SW GS + GIF boundary.
///
/// Invariants:
/// - **Zero guest cycle perturbation:** arming, deferring, or attaching a recorder never alters
///   EE/IOP cycles, scheduler deadlines, DMAC/VIF/GIF arbitration, or guest-visible GS state.
/// - **Bit-exact replay parity:** attachment waits until `gif.is_all_paths_idle()`,
///   `!gs.is_host_to_local_active()`, `!gs.is_local_to_host_active()`, and either
///   `gs.is_vertex_queue_empty()` or (after observing GIF/transfer quiescence with leftover
///   strip/fan tail vertices) immediately prior to a non-empty `PACKED`/`REGLIST` `PRE == 1`
///   GIFtag that resets `PRIM` and clears the vertex queue before any vertex kick.
struct PendingGsRecorder {
    writer: Box<dyn std::io::Write + Send>,
    crc: u32,
    requested_start_vblank: u64,
    max_frames: Option<u32>,
    /// Latched `true` once `gif.is_all_paths_idle() && !gs.is_host_to_local_active() &&
    /// !gs.is_local_to_host_active()` was observed at/after `requested_start_vblank` while
    /// `gs.is_vertex_queue_empty()` was `false` (e.g., leftover `TriangleStrip` tail vertices).
    was_idle_except_vertex_queue: bool,
}

/// Opt-in exact guest `BOOT2` ELF entry-PC watchpoint.
///
/// Latches [`Self::triggered`] on the exact EE instruction execution at [`Self::entry_pc`],
/// optionally requiring [`ps2_cdvd::CdvdController::watched_lsn_hit`] so earlier BIOS stages
/// (such as `OSDSYS` or `PS2LOGO`) executing at the same virtual address never false-trigger.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct GuestEntryWatch {
    /// Expected `e_entry` virtual PC of the guest `BOOT2` ELF (4-byte aligned).
    pub entry_pc: u32,
    /// When `true`, ignore executions at `entry_pc` until `bus.cdvd.watched_lsn_hit()` is `true`.
    pub require_watched_lsn: bool,
    /// Latches `true` on the first qualifying execution of `entry_pc`.
    pub triggered: bool,
}

/// Virtual load address of retail `rom0:EELOAD` in EE `KUSEG` user memory.
pub const EELOAD_BASE_VADDR: u32 = 0x0008_2000;
/// Exact `SYSCALL 0x3D` (`SetupHeap`) PC in retail `EELOAD` CRT0 across all 3 PS2 BIOS families.
pub const EELOAD_SETUP_HEAP_SYSCALL_PC: u32 = 0x0008_2080;
/// Offset from `_args` base to the NUL-terminated string payload buffer (`argc: u32` + `argv[16]`).
pub const EELOAD_ARGS_PAYLOAD_OFFSET: u32 = 0x44;
/// Maximum accepted ASCII byte length for a `SYSTEM.CNF` `BOOT2` target path in `--fast-boot`.
pub const EELOAD_ARGS_MAX_TARGET_BYTES: usize = 240;

/// Validated retail BIOS `EELOAD` metadata produced by [`validate_bios_for_fast_boot`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ValidatedFastBootBios {
    /// Parsed `ROMVER` identity.
    pub bios_info: ps2_cdvd::BiosInfo,
    /// Decoded `EELOAD` `_args` base address (`0x0008_BE00` / `0x0009_3280` / `0x0009_3200`).
    pub args_base: u32,
    /// Decoded `EELOAD` `main` virtual PC (`0x0008_2220` / `0x0008_2388`).
    pub main_pc: u32,
    /// Virtual address of the `u32` pointer slot in `EELOAD`'s `$s4` table pointing to `"rom0:OSDSYS\0"`.
    pub osdsys_slot_addr: u32,
}

/// Opt-in `--fast-boot` state (`EELOAD` cold-boot `rom0:OSDSYS` -> `BOOT2` substitution, default OFF).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FastBootConfig {
    /// Target `BOOT2` path from `SYSTEM.CNF` (e.g., `"cdrom0:\\TEST.ELF;1"`).
    pub target_path: String,
    /// Validated BIOS `ROMVER` string from `parse_bios_info`.
    pub bios_romver: String,
    /// Expected `_args` base address decoded from BIOS `ROMDIR/EELOAD` at startup (`0` skips
    /// startup address pinning in synthetic unit tests).
    pub expected_args_addr: u32,
    /// Expected `EELOAD` `main` PC decoded from BIOS `ROMDIR/EELOAD` at startup (`0` skips
    /// startup PC pinning in synthetic unit tests).
    pub expected_main_pc: u32,
    /// Expected `$s4` `rom0:OSDSYS` pointer slot address decoded at startup (`0` skips pinning).
    pub expected_osdsys_slot_addr: u32,
    /// Strictly one-shot latch: `true` after `EELOAD`'s cold-boot target slot has been patched once.
    pub triggered: bool,
    /// Dynamically decoded `_args` base address holding the written `BOOT2` string (`+0x44`).
    pub patched_args_addr: Option<u32>,
    /// Dynamically decoded `EELOAD` `main` target PC observed during the one-shot patch.
    pub patched_main_pc: Option<u32>,
    /// Dynamically decoded `$s4` pointer slot patched from `"rom0:OSDSYS"` to `BOOT2`.
    pub patched_slot_addr: Option<u32>,
}

/// Validate the exact retail `EELOAD` CRT0 instruction signature (`0x0008_2040`/`0x0008_2054`
/// `SetupThread` `$a3 = _args` and `0x0008_207C..=0x0008_20A0` `SetupHeap` -> `FlushCache` ->
/// `EI` -> `lui/addiu $v0, _args` -> `lw $a0, 0($v0)` -> `jal main` -> `addiu $a1, $v0, 4`).
///
/// Returns `Ok((args_base, main_pc))` on exact match or a clear error naming the first mismatch
/// (zero silent fallback).
pub fn validate_eeload_crt0_words(
    setup_thread_a3_pair: (u32, u32),
    crt0_7c_to_a0: &[u32; 10],
) -> Result<(u32, u32), String> {
    let checks: [(usize, u32, u32, &str); 10] = [
        (
            0,
            0xFFFF_FFFF,
            0x2403_003D,
            "0x0008207C addiu $v1, $zero, 0x3D",
        ),
        (
            1,
            0xFFFF_FFFF,
            0x0000_000C,
            "0x00082080 syscall (SetupHeap)",
        ),
        (2, 0xFC00_0000, 0x0C00_0000, "0x00082084 jal FlushCache"),
        (
            3,
            0xFFFF_FFFF,
            0x0000_202D,
            "0x00082088 daddu $a0, $zero, $zero",
        ),
        (4, 0xFFFF_FFFF, 0x4200_0038, "0x0008208C ei"),
        (5, 0xFFFF_0000, 0x3C02_0000, "0x00082090 lui $v0, hi(_args)"),
        (
            6,
            0xFFFF_0000,
            0x2442_0000,
            "0x00082094 addiu $v0, $v0, lo(_args)",
        ),
        (7, 0xFFFF_FFFF, 0x8C44_0000, "0x00082098 lw $a0, 0($v0)"),
        (8, 0xFC00_0000, 0x0C00_0000, "0x0008209C jal main"),
        (9, 0xFFFF_FFFF, 0x2445_0004, "0x000820A0 addiu $a1, $v0, 4"),
    ];
    for (idx, mask, expected, desc) in checks {
        let word = crt0_7c_to_a0[idx];
        if (word & mask) != expected {
            return Err(format!(
                "unrecognized EELOAD CRT0 layout: expected {desc}, got 0x{word:08X}"
            ));
        }
    }
    let (w40, w54) = setup_thread_a3_pair;
    if (w40 & 0xFFFF_0000) != 0x3C07_0000 || (w54 & 0xFFFF_0000) != 0x24E7_0000 {
        return Err(format!(
            "unrecognized EELOAD SetupThread $a3 pair at 0x00082040/0x00082054: got (0x{w40:08X}, 0x{w54:08X})"
        ));
    }

    let decode_lui_addiu = |lui_w: u32, addiu_w: u32| -> u32 {
        let hi = (lui_w & 0xFFFF) << 16;
        let lo = ((addiu_w & 0xFFFF) as i16) as i32 as u32;
        hi.wrapping_add(lo)
    };
    let args_base = decode_lui_addiu(crt0_7c_to_a0[5], crt0_7c_to_a0[6]);
    let setup_thread_args = decode_lui_addiu(w40, w54);
    if args_base != setup_thread_args {
        return Err(format!(
            "EELOAD _args mismatch between SetupThread $a3 (0x{setup_thread_args:08X}) and main caller (0x{args_base:08X})"
        ));
    }
    if (args_base & 3) != 0 || !(EELOAD_BASE_VADDR..0x01FF_FE00).contains(&args_base) {
        return Err(format!(
            "decoded EELOAD _args address 0x{args_base:08X} is misaligned or outside user RDRAM"
        ));
    }
    let main_pc = (crt0_7c_to_a0[8] & 0x03FF_FFFF) << 2;
    if !(0x0008_20A4..0x000A_0000).contains(&main_pc) {
        return Err(format!(
            "decoded EELOAD main PC 0x{main_pc:08X} is outside expected EELOAD code window"
        ));
    }
    Ok((args_base, main_pc))
}

/// Locate the `$s4` default-boot pointer table address (`lui $s4, hi; addiu $s4, $s4, lo`)
/// inside `EELOAD` `main`'s first 16 instructions (`main_prologue`).
pub fn decode_eeload_s4_table_addr(main_prologue: &[u32; 16]) -> Result<u32, String> {
    let mut hi_opt: Option<u32> = None;
    for &w in main_prologue {
        if (w & 0xFFFF_0000) == 0x3C14_0000 {
            hi_opt = Some((w & 0xFFFF) << 16);
        } else if (w & 0xFFFF_0000) == 0x2694_0000 {
            if let Some(hi) = hi_opt {
                let lo = ((w & 0xFFFF) as i16) as i32 as u32;
                let addr = hi.wrapping_add(lo);
                if (addr & 3) == 0 && (EELOAD_BASE_VADDR..0x01FF_FFE0).contains(&addr) {
                    return Ok(addr);
                }
                return Err(format!(
                    "decoded EELOAD $s4 boot table address 0x{addr:08X} is misaligned or out of range"
                ));
            }
        }
    }
    Err(
        "could not locate lui/addiu $s4 default-boot pointer table in EELOAD main prologue"
            .to_owned(),
    )
}

/// Validate a 4 MiB PS2 BIOS ROM image for `--fast-boot` at startup before executing any cycles:
/// confirms valid `ROMVER` identity (non-unknown region), extracts `ROMDIR/EELOAD`, verifies the
/// exact CRT0 opcode signature, verifies `EELOAD` `main`'s `argc < 2` / `char** argv` prologue,
/// and locates the exact `$s4[0..=1]` pointer slot referencing `"rom0:OSDSYS\0"`.
pub fn validate_bios_for_fast_boot(bios_bytes: &[u8]) -> Result<ValidatedFastBootBios, String> {
    let info = ps2_cdvd::parse_bios_info(bios_bytes)
        .map_err(|e| format!("--fast-boot BIOS ROMVER validation failed: {e}"))?;
    if matches!(info.region, ps2_cdvd::BiosRegion::Unknown(_)) {
        return Err(format!(
            "--fast-boot rejected unrecognized BIOS ROMVER region in {:?}",
            info.romver_str()
        ));
    }
    let eeload_entry = ps2_cdvd::find_romdir_file(bios_bytes, "EELOAD")
        .map_err(|e| format!("--fast-boot could not locate ROMDIR/EELOAD: {e}"))?;
    let eeload_end = eeload_entry
        .offset
        .checked_add(eeload_entry.file_size as usize)
        .ok_or_else(|| "--fast-boot EELOAD ROMDIR range overflow".to_owned())?;
    if eeload_end > bios_bytes.len() || (eeload_entry.file_size as usize) < 0xA4 {
        return Err(format!(
            "--fast-boot EELOAD payload truncated (size={} B)",
            eeload_entry.file_size
        ));
    }
    let eeload = &bios_bytes[eeload_entry.offset..eeload_end];
    let read_le_u32 = |off: usize| -> Result<u32, String> {
        let slice = eeload
            .get(off..off + 4)
            .ok_or_else(|| format!("--fast-boot EELOAD out-of-bounds read at +0x{off:X}"))?;
        Ok(u32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]))
    };
    let setup_a3 = (read_le_u32(0x40)?, read_le_u32(0x54)?);
    let mut crt0 = [0u32; 10];
    for (i, slot) in crt0.iter_mut().enumerate() {
        *slot = read_le_u32(0x7C + i * 4)?;
    }
    let (args_base, main_pc) = validate_eeload_crt0_words(setup_a3, &crt0)
        .map_err(|e| format!("--fast-boot (ROMVER={}): {e}", info.romver_str()))?;

    // Verify `EELOAD` `main` checks `argc < 2` (`slti $v0, $s2, 2`) and advances `argv` by 4 bytes
    // (`addiu $s1, $s1, 4`) within its first 32 instructions, confirming the `char* argv[]` table.
    let main_off = (main_pc - EELOAD_BASE_VADDR) as usize;
    let mut main_prologue = [0u32; 16];
    let mut saw_argc_lt_2 = false;
    let mut saw_argv_advance = false;
    for (i, slot) in main_prologue.iter_mut().enumerate() {
        if let Ok(w) = read_le_u32(main_off + i * 4) {
            *slot = w;
            if w == 0x2A42_0002 {
                saw_argc_lt_2 = true;
            }
            if w == 0x2631_0004 {
                saw_argv_advance = true;
            }
        }
    }
    for i in 16..32usize {
        if let Ok(w) = read_le_u32(main_off + i * 4) {
            if w == 0x2A42_0002 {
                saw_argc_lt_2 = true;
            }
            if w == 0x2631_0004 {
                saw_argv_advance = true;
            }
        }
    }
    if !saw_argc_lt_2 || !saw_argv_advance {
        return Err(format!(
            "--fast-boot (ROMVER={}): EELOAD main at 0x{main_pc:08X} does not match expected argc<2 / char** argv prologue (saw_argc_lt_2={saw_argc_lt_2}, saw_argv_advance={saw_argv_advance})",
            info.romver_str()
        ));
    }

    let s4_table_addr = decode_eeload_s4_table_addr(&main_prologue)
        .map_err(|e| format!("--fast-boot (ROMVER={}): {e}", info.romver_str()))?;
    let s4_off = (s4_table_addr - EELOAD_BASE_VADDR) as usize;
    let mut osdsys_slot_addr: Option<u32> = None;
    for idx in 0..2usize {
        let ptr = read_le_u32(s4_off + idx * 4)?;
        if ptr >= EELOAD_BASE_VADDR {
            let str_off = (ptr - EELOAD_BASE_VADDR) as usize;
            if let Some(bytes) = eeload.get(str_off..str_off + 12) {
                if bytes == b"rom0:OSDSYS\0" {
                    osdsys_slot_addr = Some(s4_table_addr.wrapping_add((idx as u32) * 4));
                    break;
                }
            }
        }
    }
    let osdsys_slot_addr = osdsys_slot_addr.ok_or_else(|| {
        format!(
            "--fast-boot (ROMVER={}): EELOAD $s4 table at 0x{s4_table_addr:08X} did not contain a \"rom0:OSDSYS\" pointer in slots [0..=1]",
            info.romver_str()
        )
    })?;

    Ok(ValidatedFastBootBios {
        bios_info: info,
        args_base,
        main_pc,
        osdsys_slot_addr,
    })
}

impl Default for Bus {
    fn default() -> Self {
        Self::new()
    }
}

impl Bus {
    /// Allocate and initialize the PS2 system bus using standard heap-backed memory (no 4 GiB
    /// fastmem arena reservation). Use [`Self::new_with_vmem`] when running with `ps2-jit`.
    pub fn new() -> Self {
        Self::new_with_vmem(VmemConfig {
            enable_os_fastmem: false,
        })
    }

    /// Allocate and initialize the PS2 system bus with the requested [`VmemConfig`].
    ///
    /// When `config.enable_os_fastmem` is `true`, attempts to reserve a 4 GiB OS virtual-memory
    /// [`FastmemArena`] and backs `ram`, `scratchpad`, and `bios` with coherent shared views into
    /// that arena. Gracefully falls back to heap-backed [`GuestMemory::Owned`] if the host OS
    /// rejects the reservation.
    pub fn new_with_vmem(config: VmemConfig) -> Self {
        let (ram, scratchpad, bios, fastmem_arena) = if config.enable_os_fastmem {
            match FastmemArena::try_new() {
                Ok(arena) => {
                    let ram = arena.ram_memory();
                    let scratchpad = arena.scratchpad_memory();
                    let bios = arena.bios_memory();
                    (ram, scratchpad, bios, Some(arena))
                }
                Err(err) => {
                    tracing::warn!(
                        %err,
                        "Fastmem 4 GiB arena unavailable; falling back to software vtlb"
                    );
                    (
                        GuestMemory::new_zeroed(EE_RAM_SIZE),
                        GuestMemory::new_zeroed(SCRATCHPAD_SIZE),
                        GuestMemory::new_zeroed(BIOS_SIZE),
                        None,
                    )
                }
            }
        } else {
            (
                GuestMemory::new_zeroed(EE_RAM_SIZE),
                GuestMemory::new_zeroed(SCRATCHPAD_SIZE),
                GuestMemory::new_zeroed(BIOS_SIZE),
                None,
            )
        };

        Self {
            ram,
            scratchpad,
            bios,
            fastmem_arena,
            smc_dirty_bitmap: Box::new([0; ps2_common::EE_SMC_BITMAP_WORDS]),
            smc_dirty_summary: [0; ps2_common::EE_SMC_SUMMARY_WORDS],
            smc_dirty_any: false,
            iop_smc_dirty_bitmap: [0; 128],
            iop_smc_dirty_any: false,
            vu0_code_epoch: 0,
            vu1_code_epoch: 0,
            iop_ram: vec![0u8; IOP_RAM_SIZE].into_boxed_slice(),
            iop_scratchpad: vec![0u8; IOP_SCRATCHPAD_SIZE].into_boxed_slice(),
            vu_mem: vec![0u8; VU_MEM_WINDOW_SIZE].into_boxed_slice(),
            vu0: VuState::new(),
            vu1: VuState::new(),
            tlb: Tlb::new(),
            vtlb: Vtlb::new(),
            timers: EeTimers::new(),
            ipu: IpuUnit::new(),
            intc: EeIntc::new(),
            sio: EeSio::default(),
            rdram_mch: RdramMch::new(),
            gs: GsPrivilegedStub::new(),
            dmac: EeDmac::new(),
            sif: SifRegs::new(),
            iop_ssbusc: IopSsbusc::default(),
            iop_intc: IopIntc::new(),
            iop_timers: IopTimers::new(),
            sio2: Sio2Controller::new(),
            dev9: Dev9Controller::new(),
            early_dve: EarlyDveI2c::new(),
            spu2: Spu2::new(),
            spu2_last_ee_cycle: 0,
            iop_dmac: IopDmacControl::new(),
            iop_gm_if: 0,
            iop_sbus_ctrl1: 0,
            board_info: 0x60,
            dve_latch: 0,
            iop_post2: 0,
            iop_cache_ctrl: [0; 8],
            cdvd: CdvdController::new(),
            bios_info: None,
            rom1: None,
            rom2: None,
            erom: None,
            erom_phys_base: EROM_EARLY_PHYS_BASE,
            gif: GifUnit::new(),
            vif0: VifUnit::new(VifKind::Vif0),
            vif1: VifUnit::new(VifKind::Vif1),
            mtvu: None,
            mtvu_d2_paced: false,
            mtvu_fenced_staged_words: std::collections::VecDeque::new(),
            #[cfg(test)]
            mtvu_disable_d2_fence_for_test: false,
            scheduler: Scheduler::new(),
            dmac_tick_scheduled: false,
            gif_tick_scheduled: false,
            iop_coupled_enabled: false,
            iop_timeslice_due: false,
            sif_wakeup_iop: false,
            last_vu0_m_bit_hit: false,
            icache_invalidate_epoch: 0,
            last_icache_invalidate: (0, 0),
            stdout_buffer: Vec::new(),
            pending_ee_mmio_error: None,
            pending_iop_mmio_error: None,
            pending_mtvu_error: None,
            fast_boot: None,
            pending_fast_boot_error: None,
            guest_entry_watch: None,
            sif_trace: None,
            pending_sif1_tag_error: None,
            iop_sif1_addr_diag: None,
            pending_gs_recorder: None,
            pending_gs_recorder_error: None,
        }
    }

    /// Enable the opt-in bounded ring-tail `SIF` / `EE D6` / `IOP Ch 10` trace log (`--trace-sif`).
    pub fn enable_sif_trace(&mut self) {
        if self.sif_trace.is_none() {
            self.sif_trace = Some(Box::new(SifTraceLog::new()));
        }
        self.dmac.set_sif1_trace_enabled(true);
    }

    #[cold]
    fn record_sif_reg_write(&mut self, side: SifSide, paddr: u32, val: u32) {
        let Some(ref mut trace) = self.sif_trace else {
            return;
        };
        let off = (paddr & 0xFF) as u8;
        if matches!(off, 0x00 | 0x10 | 0x20 | 0x30 | 0x40) {
            trace.record(
                self.scheduler.current_ee_cycle,
                SifTraceKind::SifRegWrite {
                    side,
                    offset: off,
                    val,
                    mscom: self.sif.mscom,
                    smcom: self.sif.smcom,
                    msflg: self.sif.msflg,
                    smflg: self.sif.smflg,
                    ctrl: self.sif.ctrl,
                    sif1_fifo: self.sif.sif1_len() as u8,
                },
            );
        }
    }

    #[cold]
    fn record_ee_d6_chcr_read(&mut self, val: u32) {
        let Some(ref mut trace) = self.sif_trace else {
            return;
        };
        let ch = &self.dmac.channels[dmac::dmac_ch::SIF1];
        trace.record_ee_d6_chcr_read(
            self.scheduler.current_ee_cycle,
            val,
            ch.qwc,
            ch.tadr,
            self.sif.sif1_len() as u8,
        );
    }

    #[cold]
    fn record_ee_d6_reg_write(&mut self, paddr: u32, val: u32) {
        let Some(ref mut trace) = self.sif_trace else {
            return;
        };
        let ch = &self.dmac.channels[dmac::dmac_ch::SIF1];
        trace.record(
            self.scheduler.current_ee_cycle,
            SifTraceKind::EeD6RegWrite {
                offset: (paddr & 0xFF) as u8,
                val,
                chcr: ch.chcr,
                madr: ch.madr,
                qwc: ch.qwc,
                tadr: ch.tadr,
                sif1_fifo: self.sif.sif1_len() as u8,
            },
        );
    }

    #[cold]
    fn record_iop_ch10_reg_write(&mut self, paddr: u32, val: u32, prev_state: IopSifDmaState) {
        let Some(ref mut trace) = self.sif_trace else {
            return;
        };
        let prev_phase = match prev_state.phase {
            IopSifDmaPhase::Idle => 0,
            IopSifDmaPhase::ReadTag => 1,
            IopSifDmaPhase::TransferData => 2,
        };
        let ch = &self.iop_dmac.channels[10];
        trace.record(
            self.scheduler.current_ee_cycle,
            SifTraceKind::IopCh10RegWrite {
                paddr,
                val,
                madr: ch.madr,
                bcr: ch.bcr,
                chcr: ch.chcr,
                tadr: ch.tadr,
                sif1_fifo: self.sif.sif1_len() as u8,
                prev_phase,
                prev_words_left: prev_state.words_left,
                prev_pad_left: prev_state.pad_left,
            },
        );
    }

    #[cold]
    fn record_ee_d6_step_trace(&mut self, d6_was_active: bool) {
        let Some(ref mut trace) = self.sif_trace else {
            return;
        };
        let cycle = self.scheduler.current_ee_cycle;
        let fifo = self.sif.sif1_len() as u8;
        if let Some(ev) = self.dmac.take_last_sif1_trace() {
            match ev {
                Sif1EeStepTrace::ChainTag {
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
                    pushed_tte_inline,
                } => {
                    trace.record(
                        cycle,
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
                            sif1_fifo: fifo,
                        },
                    );
                    if pushed_tte_inline {
                        trace.account_ee_d6_tte_sent();
                        trace.record(
                            cycle,
                            SifTraceKind::EeD6PushTte {
                                lo: tte_lo,
                                hi: tte_hi,
                                sif1_fifo_after: fifo,
                            },
                        );
                    }
                }
                Sif1EeStepTrace::PushTte { lo, hi } => {
                    trace.account_ee_d6_tte_sent();
                    trace.record(
                        cycle,
                        SifTraceKind::EeD6PushTte {
                            lo,
                            hi,
                            sif1_fifo_after: fifo,
                        },
                    );
                }
                Sif1EeStepTrace::PushQwc => {
                    trace.account_ee_d6_qwc_sent();
                }
            }
        }
        if d6_was_active && !self.dmac.is_channel_active(dmac::dmac_ch::SIF1) {
            let ch = &self.dmac.channels[dmac::dmac_ch::SIF1];
            trace.record(
                cycle,
                SifTraceKind::EeD6Complete {
                    madr: ch.madr,
                    tadr: ch.tadr,
                    chcr: ch.chcr,
                    sif1_fifo: fifo,
                },
            );
        }
    }

    /// Apply an active-high (`1 = pressed`) [`DualShock2InputSnapshot`] to `SIO2` controller
    /// `port` (`0` or `1`), inverting button polarity to active-low at the `SIO2` wire boundary.
    #[inline]
    pub fn set_pad_input(&mut self, port: usize, snapshot: DualShock2InputSnapshot) {
        self.sio2.set_pad_input(port, snapshot);
    }

    /// Arm an exact EE exec-at-entry watchpoint for `entry_pc`.
    ///
    /// When `require_watched_lsn` is `true`, executions at `entry_pc` are ignored until
    /// [`ps2_cdvd::CdvdController::watched_lsn_hit`] has latched (preventing `PS2LOGO` / `OSDSYS`
    /// false triggers at shared user-RAM load addresses such as `0x0010_0008`).
    pub fn watch_guest_entry_pc(&mut self, entry_pc: u32, require_watched_lsn: bool) {
        self.guest_entry_watch = Some(GuestEntryWatch {
            entry_pc,
            require_watched_lsn,
            triggered: false,
        });
    }

    /// Return `Some(entry_pc)` while a guest entry watchpoint is armed and has not yet triggered.
    #[inline(always)]
    pub const fn armed_guest_entry_pc(&self) -> Option<u32> {
        match self.guest_entry_watch {
            Some(watch) if !watch.triggered => Some(watch.entry_pc),
            _ => None,
        }
    }

    /// Return `true` once the armed [`GuestEntryWatch`] has latched.
    #[inline(always)]
    pub const fn guest_entry_triggered(&self) -> bool {
        matches!(self.guest_entry_watch, Some(watch) if watch.triggered)
    }

    /// Observe an EE instruction executing at `instr_pc` and latch [`Self::guest_entry_watch`]
    /// if `instr_pc == entry_pc` and its optional CDVD boot-ELF sector watchpoint has hit.
    #[cold]
    pub fn note_ee_exec_pc(&mut self, instr_pc: u32) {
        if let Some(ref mut watch) = self.guest_entry_watch {
            if !watch.triggered
                && instr_pc == watch.entry_pc
                && (!watch.require_watched_lsn || self.cdvd.watched_lsn_hit())
            {
                watch.triggered = true;
            }
        }
    }

    /// Arm opt-in `--fast-boot` (`EELOAD` `rom0:OSDSYS` -> `BOOT2` substitution, strictly one-shot).
    ///
    /// Validates `target_path` (non-empty printable ASCII `<= 240` bytes starting with `cdrom0:`)
    /// and confirms loaded BIOS `ROMVER` identity when `expected_romver` is non-empty.
    pub fn enable_fast_boot(
        &mut self,
        target_path: &str,
        expected_romver: &str,
        expected_args_addr: u32,
        expected_main_pc: u32,
        expected_osdsys_slot_addr: u32,
    ) -> Result<(), String> {
        let trimmed = target_path.trim();
        if trimmed.is_empty() || trimmed.len() > EELOAD_ARGS_MAX_TARGET_BYTES {
            return Err(format!(
                "--fast-boot invalid BOOT2 path length {} (expected 1..={EELOAD_ARGS_MAX_TARGET_BYTES})",
                trimmed.len()
            ));
        }
        if !trimmed.bytes().all(|b| (0x20..=0x7E).contains(&b)) {
            return Err(format!(
                "--fast-boot BOOT2 path contains non-ASCII or control bytes: {trimmed:?}"
            ));
        }
        if !trimmed
            .get(..7)
            .is_some_and(|p| p.eq_ignore_ascii_case("cdrom0:"))
        {
            return Err(format!(
                "--fast-boot requires a cdrom0: BOOT2 path, got {trimmed:?}"
            ));
        }
        if !expected_romver.is_empty() {
            let loaded_romver = self
                .bios_info
                .as_ref()
                .map(ps2_cdvd::BiosInfo::romver_str)
                .unwrap_or_default();
            if loaded_romver != expected_romver {
                return Err(format!(
                    "--fast-boot BIOS ROMVER mismatch: validated {expected_romver:?}, loaded {loaded_romver:?}"
                ));
            }
        }
        self.pending_fast_boot_error = None;
        self.fast_boot = Some(FastBootConfig {
            target_path: trimmed.to_owned(),
            bios_romver: expected_romver.to_owned(),
            expected_args_addr,
            expected_main_pc,
            expected_osdsys_slot_addr,
            triggered: false,
            patched_args_addr: None,
            patched_main_pc: None,
            patched_slot_addr: None,
        });
        Ok(())
    }

    /// Return the 4 GiB fastmem arena base pointer when the arena is active and no `KUSEG`
    /// fastmem-window page currently diverges in [`Self::vtlb`]; returns null otherwise so
    /// compiled JIT blocks route cleanly through the software `vtlb` slow path.
    #[inline(always)]
    pub fn fastmem_base_ptr(&self) -> *mut u8 {
        match self.fastmem_arena {
            Some(ref arena) if self.vtlb.fastmem_divergent_pages() == 0 => arena.base_ptr(),
            _ => std::ptr::null_mut(),
        }
    }

    /// Record a write to EE Main RDRAM at physical offset `offset` (256-byte granule) for JIT SMC
    /// invalidation.
    #[inline(always)]
    pub fn mark_ram_smc_dirty(&mut self, offset: u32) {
        let granule = ((offset as usize) & (EE_RAM_SIZE - 1)) >> ps2_common::SMC_GRANULE_SHIFT;
        let word = granule >> 6;
        self.smc_dirty_bitmap[word] |= 1u64 << (granule & 63);
        self.smc_dirty_summary[word >> 6] |= 1u64 << (word & 63);
        self.smc_dirty_any = true;
    }

    /// Record an arbitrary (possibly unaligned, mid-granule, or 32 MiB-wrapping) byte range
    /// `[start_off, start_off + byte_len)` in EE Main RDRAM as dirty for JIT SMC invalidation.
    pub fn mark_ram_smc_dirty_range(&mut self, start_off: u32, byte_len: usize) {
        if byte_len == 0 {
            return;
        }
        let mut rem = byte_len.min(EE_RAM_SIZE);
        let mut cur = (start_off as usize) & (EE_RAM_SIZE - 1);
        loop {
            self.mark_ram_smc_dirty(cur as u32);
            let bytes_to_boundary =
                ps2_common::SMC_GRANULE_SIZE - (cur & (ps2_common::SMC_GRANULE_SIZE - 1));
            if rem <= bytes_to_boundary {
                break;
            }
            rem -= bytes_to_boundary;
            cur = (cur + bytes_to_boundary) & (EE_RAM_SIZE - 1);
        }
    }

    /// Record a write to IOP Main RAM at physical offset `offset` (256-byte granule) for `IopJit` SMC.
    #[inline(always)]
    pub fn mark_iop_ram_smc_dirty(&mut self, offset: u32) {
        let granule = ((offset as usize) & (IOP_RAM_SIZE - 1)) >> ps2_common::SMC_GRANULE_SHIFT;
        self.iop_smc_dirty_bitmap[granule >> 6] |= 1u64 << (granule & 63);
        self.iop_smc_dirty_any = true;
    }

    /// Return `true` if any Bus/DMA/EE-mirror write has dirtied an IOP RAM 256-byte granule.
    #[inline(always)]
    pub const fn has_iop_smc_dirty_granules(&self) -> bool {
        self.iop_smc_dirty_any
    }

    /// Drain all dirtied 256-byte IOP RAM granule indices (`0..8192`), invoking `on_dirty(granule)`.
    pub fn drain_iop_smc_dirty_granules(&mut self, mut on_dirty: impl FnMut(u32)) {
        if !self.iop_smc_dirty_any {
            return;
        }
        self.iop_smc_dirty_any = false;
        for (word_idx, slot) in self.iop_smc_dirty_bitmap.iter_mut().enumerate() {
            let mut bits = *slot;
            if bits == 0 {
                continue;
            }
            *slot = 0;
            while bits != 0 {
                let tz = bits.trailing_zeros();
                let granule_idx = ((word_idx as u32) << 6) | tz;
                on_dirty(granule_idx);
                bits &= bits - 1;
            }
        }
    }

    /// Bump the `VU0` or `VU1` micro-memory epoch if a normalized `0x1100_xxxx` write hit code RAM.
    #[inline(always)]
    fn mark_vu_mem_code_dirty(&mut self, norm_off: usize) {
        if norm_off < 0x4000 {
            self.vu0_code_epoch = self.vu0_code_epoch.wrapping_add(1);
        } else if (0x8000..0xC000).contains(&norm_off) {
            self.vu1_code_epoch = self.vu1_code_epoch.wrapping_add(1);
        }
    }

    /// Explicitly bump `vu0_code_epoch` or `vu1_code_epoch` (useful for tests writing `vu_mem` directly).
    #[inline(always)]
    pub fn bump_vu_code_epoch(&mut self, unit: VuUnit) {
        match unit {
            VuUnit::Vu0 => self.vu0_code_epoch = self.vu0_code_epoch.wrapping_add(1),
            VuUnit::Vu1 => self.vu1_code_epoch = self.vu1_code_epoch.wrapping_add(1),
        }
    }

    // -------------------------------------------------------------------------
    // Lock-free MTVU (Thread 2) lifecycle, non-blocking poll, and hard sync
    // -------------------------------------------------------------------------

    /// Spawn and attach Thread 2 (`MTVU`) running `VIF1` + `VU1` via the statically monomorphized
    /// `VuMicroRunner` constructed on Thread 2 by `make_runner`.
    ///
    /// Copies current `vif1`, `vu1`, `VU1` micro/data memory (`0x8000..0x10000`), and
    /// `vu1_code_epoch` into Thread 2. If an `MTVU` worker is already attached, detaches it cleanly
    /// first.
    pub fn attach_mtvu<R, F>(&mut self, make_runner: F) -> std::io::Result<()>
    where
        R: VuMicroRunner,
        F: FnOnce() -> R + Send + 'static,
    {
        if self.mtvu.is_some() {
            self.detach_mtvu();
        }
        let mut vu1_code_mem = Box::new([0u8; 0x4000]);
        let mut vu1_data_mem = Box::new([0u8; 0x4000]);
        vu1_code_mem.copy_from_slice(&self.vu_mem[0x8000..0xC000]);
        vu1_data_mem.copy_from_slice(&self.vu_mem[0xC000..0x10000]);
        let init = MtvuInitState {
            vif1: self.vif1.clone(),
            vu1: self.vu1.clone(),
            vu1_code_mem,
            vu1_data_mem,
            vu1_code_epoch: self.vu1_code_epoch,
        };
        let handle = MtvuHandle::spawn(make_runner, init)?;
        handle.publish_gif_flags(Self::encode_mtvu_gif_flags(&self.gif, &self.dmac));
        self.mtvu_fenced_staged_words.clear();
        let fence_disabled = {
            #[cfg(test)]
            {
                self.mtvu_disable_d2_fence_for_test
            }
            #[cfg(not(test))]
            {
                false
            }
        };
        if self.is_d2_path3_active() && !fence_disabled {
            let mut h = handle;
            h.stats.d2_fence_entries = h.stats.d2_fence_entries.saturating_add(1);
            self.mtvu = Some(h);
            self.mtvu_d2_paced = true;
        } else {
            self.mtvu = Some(handle);
            self.mtvu_d2_paced = false;
        }
        Ok(())
    }

    /// Return `true` when asynchronous `MTVU` (Thread 2) is currently attached.
    #[inline(always)]
    pub const fn is_mtvu_active(&self) -> bool {
        self.mtvu.is_some()
    }

    /// Return `true` when `MTVU` is attached and currently fenced to scheduler-paced Thread-1
    /// execution while `D2`/`PATH3` (or overlapping `D1`/`VIF1`/`VU1`/`GIF`) drains to quiescence.
    #[inline(always)]
    pub const fn is_mtvu_d2_fenced(&self) -> bool {
        self.mtvu.is_some() && self.mtvu_d2_paced
    }

    /// Return `true` when `VIF1`/`VU1` work should route asynchronously to Thread 2 (`MTVU`
    /// attached and not currently inside the `D2`/`PATH3` scheduler-paced fence).
    #[inline(always)]
    const fn is_mtvu_async_routing(&self) -> bool {
        self.mtvu.is_some() && !self.mtvu_d2_paced
    }

    /// Return `true` when `DMAC D2` (`GIF`) or `GIF PATH3` currently has active, queued, or
    /// interrupted (`IMT` `IP3`) work (never triggers on bare `GIF_MODE.IMT == 1`).
    #[inline(always)]
    fn is_d2_path3_active(&self) -> bool {
        self.dmac.is_channel_active(dmac::dmac_ch::GIF)
            || self.gif.is_path3_active()
            || self.gif.has_path3_queued()
            || self.gif.is_ip3()
    }

    /// Strict quiescent exit predicate for the `D2`/`PATH3` `MTVU` fence: exits ONLY when
    /// `D2`/`PATH3`, `D1` channel, pre-fence staged `VIF1` words, `VIF1` FIFO/decoder/stalls/VGW,
    /// `VU1`, and `GIF` `PATH1`/`PATH2` are ALL completely idle.
    #[inline]
    fn can_exit_mtvu_d2_fence(&self) -> bool {
        !self.is_d2_path3_active()
            && !self.dmac.is_channel_active(dmac::dmac_ch::VIF1)
            && self.mtvu_fenced_staged_words.is_empty()
            && self.vif1.is_idle()
            && !self.vif1.is_waiting_on_gif()
            && !self.vu1.running
            && !self.gif.is_path1_or_path2_busy()
    }

    /// Enter scheduler-paced Thread-1 `MTVU` fence on `D2`/`PATH3` activity, syncing any in-flight
    /// Thread-2 work back to Thread 1 before switching ownership.
    fn enter_mtvu_d2_fence(&mut self) {
        #[cfg(test)]
        if self.mtvu_disable_d2_fence_for_test {
            return;
        }
        if !self.is_mtvu_async_routing() {
            return;
        }
        let enter_start = std::time::Instant::now();
        let skip_sync = match self.mtvu.as_mut() {
            Some(mtvu) => {
                if mtvu.take_vif1_irq() {
                    self.intc.raise_irq(IntcFlags::VIF1);
                }
                mtvu.can_skip_idle_sync()
            }
            None => return,
        };
        if !skip_sync
            && self
                .sync_mtvu_reason_checked(MtvuSyncReason::GifPath3OrReg)
                .is_err()
        {
            return;
        }
        if let Some(ref mut mtvu) = self.mtvu {
            if mtvu.last_sync_path1_active() {
                // Keep Thread 2 owning an unclosed `EOP == 0` `XGKICK` continuation cursor until closed.
                return;
            }
            let elapsed_ns = enter_start.elapsed().as_nanos().min(u128::from(u64::MAX)) as u64;
            mtvu.stats.d2_fence_entries = mtvu.stats.d2_fence_entries.saturating_add(1);
            mtvu.stats.d2_fence_enter_ns = mtvu.stats.d2_fence_enter_ns.saturating_add(elapsed_ns);
            self.mtvu_d2_paced = true;
        }
    }

    /// Exit the `D2`/`PATH3` `MTVU` fence once all paths are strictly quiescent, handing Thread 1's
    /// architectural `VIF1`/`VU1`/memory state back to Thread 2 via `RestoreState` -> `RestoreStateAck`.
    fn exit_mtvu_d2_fence(&mut self) {
        if !self.mtvu_d2_paced || !self.can_exit_mtvu_d2_fence() {
            return;
        }
        let Some(mut mtvu) = self.mtvu.take() else {
            self.mtvu_d2_paced = false;
            return;
        };
        let vif1_src = &self.vif1;
        let vu1_src = &self.vu1;
        let vu_mem_src = &self.vu_mem;
        let vu1_epoch = self.vu1_code_epoch;
        let res = mtvu.restore_state_and_ack(|buf| {
            buf.vif1 = vif1_src.clone();
            buf.vu1 = vu1_src.clone();
            buf.vu1_code_mem
                .copy_from_slice(&vu_mem_src[0x8000..0xC000]);
            buf.vu1_data_mem
                .copy_from_slice(&vu_mem_src[0xC000..0x10000]);
            buf.vu1_code_epoch = vu1_epoch;
            buf.staged_words.clear();
        });
        mtvu.publish_gif_flags(Self::encode_mtvu_gif_flags(&self.gif, &self.dmac));
        self.mtvu = Some(mtvu);
        match res {
            Ok(()) => {
                self.mtvu_d2_paced = false;
            }
            Err(err) => {
                self.record_mtvu_error(err);
            }
        }
    }

    #[inline]
    fn drain_fenced_staged_words_into_vif1(&mut self) -> bool {
        let mut moved = false;
        while let Some(&word) = self.mtvu_fenced_staged_words.front() {
            if self.vif1.push_cpu_fifo_word(word) {
                let _ = self.mtvu_fenced_staged_words.pop_front();
                moved = true;
            } else {
                break;
            }
        }
        moved
    }

    #[inline]
    fn push_fenced_or_direct_vif1_word(&mut self, word: u32) {
        const MAX_FENCED_STAGED_WORDS: usize = 65_536;
        if !self.mtvu_fenced_staged_words.is_empty() {
            let _ = self.drain_fenced_staged_words_into_vif1();
        }
        if self.mtvu_fenced_staged_words.is_empty() {
            let _ = self.vif1.push_cpu_fifo_word(word);
        } else if self.mtvu_fenced_staged_words.len() < MAX_FENCED_STAGED_WORDS {
            self.mtvu_fenced_staged_words.push_back(word);
        }
    }

    #[inline]
    fn push_fenced_or_direct_vif1_qwc(&mut self, qwc: Reg128) {
        if !self.mtvu_fenced_staged_words.is_empty() {
            let _ = self.drain_fenced_staged_words_into_vif1();
        }
        if self.mtvu_fenced_staged_words.is_empty() {
            let _ = self.vif1.push_cpu_fifo_qwc(qwc);
        } else {
            let lo = qwc.lo_u64();
            let hi = qwc.hi_u64();
            self.push_fenced_or_direct_vif1_word(lo as u32);
            self.push_fenced_or_direct_vif1_word((lo >> 32) as u32);
            self.push_fenced_or_direct_vif1_word(hi as u32);
            self.push_fenced_or_direct_vif1_word((hi >> 32) as u32);
        }
    }

    /// Return `true` when `MTVU` (Thread 2) is either detached or provably idle with zero
    /// unacknowledged in-flight commands, zero unread `MtvuGifRing` events, zero pending `VIF1`
    /// IRQs, and no active `PATH1`/`PATH2` GIF burst awaiting flush (or, while `D2`-fenced,
    /// Thread-1 `VU1`/`VIF1`/`PATH1`/`PATH2` are idle).
    #[inline]
    pub fn is_mtvu_idle(&mut self) -> bool {
        if self.mtvu_d2_paced {
            return !self.vu1.running
                && self.vif1.is_idle()
                && !self.vif1.is_waiting_on_gif()
                && self.mtvu_fenced_staged_words.is_empty()
                && !self.gif.is_path1_or_path2_busy();
        }
        let Some(ref mut mtvu) = self.mtvu else {
            return true;
        };
        !mtvu.has_inflight_work()
            && !mtvu.is_vif1_irq_pending()
            && !self.gif.is_path1_or_path2_busy()
    }

    #[cfg(test)]
    pub(crate) fn mtvu_ref(&self) -> Option<&MtvuHandle> {
        self.mtvu.as_ref()
    }

    /// Return current cumulative `MTVU` statistics (if attached). Call [`Self::sync_mtvu`] first
    /// to ensure Thread 2's latest `VU1` counters and `VuRunnerTelemetry` are reflected.
    #[inline]
    pub fn mtvu_stats(&self) -> Option<MtvuStats> {
        self.mtvu.as_ref().map(|m| m.stats)
    }

    /// Perform a hard synchronization barrier with Thread 2, draining all emitted `PATH1`/`PATH2`
    /// events into `GifUnit`/`GsPrivilegedStub` and copying `VIF1`/`VU1` state back to Thread 1.
    pub fn sync_mtvu(&mut self) {
        if self.is_mtvu_async_routing() {
            self.sync_mtvu_reason(MtvuSyncReason::Explicit);
        }
    }

    /// Perform a hard synchronization barrier with Thread 2, returning any diagnostic no-progress
    /// error encountered instead of spinning indefinitely.
    pub fn try_sync_mtvu(&mut self) -> Result<(), MtvuNoProgressError> {
        if self.is_mtvu_async_routing() {
            self.sync_mtvu_reason_checked(MtvuSyncReason::Explicit)
        } else {
            Ok(())
        }
    }

    /// Take and clear the first recorded `MTVU` no-progress diagnostic error, if any.
    #[inline]
    pub fn take_mtvu_error(&mut self) -> Option<MtvuNoProgressError> {
        self.pending_mtvu_error.take()
    }

    #[inline]
    fn record_mtvu_error(&mut self, err: MtvuNoProgressError) {
        if self.pending_mtvu_error.is_none() {
            self.pending_mtvu_error = Some(err);
        }
    }

    /// Synchronize Thread 2, shut it down cleanly, join the worker thread, and return final stats.
    pub fn detach_mtvu(&mut self) -> Option<MtvuStats> {
        self.mtvu.as_ref()?;
        if !self.mtvu_d2_paced {
            self.sync_mtvu_reason(MtvuSyncReason::Explicit);
        }
        self.mtvu_d2_paced = false;
        self.mtvu_fenced_staged_words.clear();
        let handle = self.mtvu.take()?;
        let stats = handle.stats;
        drop(handle);
        Some(stats)
    }

    /// Synchronize `MTVU` before an EE `CFC2` read of `VPU-STAT` (`$29`), skipping the hard SPSC
    /// round-trip when Thread 2 is provably idle with an up-to-date Thread-1 snapshot (while
    /// keeping `take_vif1_irq()` active).
    #[inline]
    pub fn sync_mtvu_for_cfc2(&mut self, reg: usize) {
        if (reg & 0x1F) == 29 && self.is_mtvu_async_routing() {
            self.sync_mtvu_unless_idle(MtvuSyncReason::Cfc2VpuStat);
        }
    }

    // -------------------------------------------------------------------------
    // Lock-free MTGS (Thread 3) lifecycle & hard sync
    // -------------------------------------------------------------------------

    /// Spawn and attach Thread 3 (`MTGS`) executing `ps2-gs` asynchronously over lock-free SPSC rings.
    pub fn attach_mtgs(&mut self) -> std::io::Result<()> {
        self.gs.attach_mtgs()
    }

    /// Spawn and attach Thread 3 (`MTGS`) owning an explicit [`ps2_gs::GsBackend`] (`Sw` or `Vulkan`).
    pub fn attach_mtgs_with_backend(&mut self, backend: ps2_gs::GsBackend) -> std::io::Result<()> {
        self.gs.attach_mtgs_with_backend(backend)
    }

    /// Spawn and attach Thread 3 (`MTGS`) backed by headless Vulkan 1.1 with explicit [`ps2_gs::BlendAccuracy`].
    pub fn attach_mtgs_vulkan(&mut self, accuracy: ps2_gs::BlendAccuracy) -> Result<(), String> {
        self.gs.attach_mtgs_vulkan(accuracy)
    }

    /// Read an RGBA8 surface rectangle from the active GS backend (via `MTGS` if attached).
    pub fn readout_surface_rgba8(
        &mut self,
        bp_blocks: u32,
        bw: u32,
        format: ps2_gs::PixelFormat,
        width: u32,
        height: u32,
    ) -> Result<Vec<u8>, String> {
        if self.is_mtvu_async_routing() {
            self.sync_mtvu_reason_checked(MtvuSyncReason::Explicit)
                .map_err(|err| err.to_string())?;
        }
        self.gs
            .readout_surface_rgba8(bp_blocks, bw, format, width, height)
    }

    /// Return `true` when asynchronous `MTGS` (Thread 3) is currently attached.
    #[inline(always)]
    pub const fn is_mtgs_active(&self) -> bool {
        self.gs.is_mtgs_active()
    }

    /// Enable or disable opt-in coarse GPU work & backpressure wall-time profiling on `MTGS`.
    pub fn set_gs_profile_timing(&mut self, enable: bool) {
        self.gs.set_profile_timing(enable);
    }

    /// Return cumulative `MTGS` statistics (if attached).
    #[inline]
    pub fn mtgs_stats(&self) -> Option<MtgsStats> {
        self.gs.mtgs_stats()
    }

    /// Synchronize `MTVU` (if attached) followed by `MTGS` (if attached) so all queued `VU1 -> GIF -> GS`
    /// work has completed cleanly.
    pub fn sync_mtgs(&mut self) {
        if self.is_mtvu_async_routing() {
            self.sync_mtvu_reason(MtvuSyncReason::Explicit);
        }
        self.gs.sync_mtgs(MtgsSyncReason::Explicit);
    }

    /// Drain all queued `MTGS` work, move SW `GsState` back to Thread 1, join Thread 3, and return stats.
    pub fn detach_mtgs(&mut self) -> Option<MtgsStats> {
        if self.is_mtvu_async_routing() {
            self.sync_mtvu_reason(MtvuSyncReason::Explicit);
        }
        self.gs.detach_mtgs()
    }

    /// Attach a streaming Blueprint §7 `.gs` dump recorder to the GS immediately from boot state.
    pub fn attach_gs_recorder(
        &mut self,
        writer: Box<dyn std::io::Write + Send>,
        crc: u32,
    ) -> std::io::Result<()> {
        self.pending_gs_recorder = None;
        self.pending_gs_recorder_error = None;
        self.gs.attach_gs_recorder(writer, crc)
    }

    /// Schedule a streaming Blueprint §7 `.gs` dump recorder to attach at or after
    /// `start_vblank` (`0` = immediate boot-start capture) with an optional bounded
    /// `max_frames` (`1..=10_000`) VSync cap.
    ///
    /// Mid-run captures (`start_vblank > 0`) require synchronous SW GS (rejecting active `MTGS` /
    /// Vulkan), sync `MTVU` (if attached) upon reaching `start_vblank`, and defer attachment until
    /// `gif.is_all_paths_idle()`, `!gs.is_host_to_local_active()`, `!gs.is_local_to_host_active()`,
    /// and an empty GS vertex queue (or immediately prior to a `PRE == 1` GIFtag resetting `PRIM`
    /// after observing GIF/transfer quiescence with leftover strip/fan tail vertices).
    ///
    /// Scheduling or attaching a recorder causes **0 guest cycle perturbation** and preserves
    /// frame-for-frame bit parity (`window[i] == full[actual_start_vblank + i]`).
    pub fn schedule_gs_recorder(
        &mut self,
        writer: Box<dyn std::io::Write + Send>,
        crc: u32,
        start_vblank: u64,
        max_frames: Option<u32>,
    ) -> std::io::Result<()> {
        if let Some(limit) = max_frames {
            if limit == 0 || limit > crate::gs_dump::MAX_RECORD_GS_FRAMES {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::InvalidInput,
                    format!(
                        "record-gs-frames {limit} out of supported range 1..={}",
                        crate::gs_dump::MAX_RECORD_GS_FRAMES
                    ),
                ));
            }
        }
        if start_vblank > 0 && self.gs.is_mtgs_active() {
            return Err(std::io::Error::new(
                std::io::ErrorKind::Unsupported,
                "mid-run .gs capture (--record-gs-start-vblank > 0) requires synchronous SW GS (omit --mtgs/--vulkan)",
            ));
        }
        self.pending_gs_recorder = None;
        self.pending_gs_recorder_error = None;

        if start_vblank == 0 && self.gs.vblank_count == 0 {
            if self.gs.is_mtgs_active() {
                return self
                    .gs
                    .attach_gs_recorder_with_limit(writer, crc, max_frames);
            }
            if self.gif.is_all_paths_idle()
                && !self.gs.is_host_to_local_active()
                && !self.gs.is_local_to_host_active()
                && self.gs.is_vertex_queue_empty()
            {
                return self
                    .gs
                    .attach_gs_recorder_from_sw_snapshot(writer, crc, 0, 0, max_frames);
            }
        }

        self.pending_gs_recorder = Some(PendingGsRecorder {
            writer,
            crc,
            requested_start_vblank: start_vblank,
            max_frames,
            was_idle_except_vertex_queue: false,
        });
        if self.gs.vblank_count >= start_vblank {
            self.try_attach_pending_gs_recorder_at_vblank();
            if let Some(err) = self.pending_gs_recorder_error.take() {
                return Err(err);
            }
        }
        Ok(())
    }

    /// Return `true` if a `.gs` dump recorder is currently attached and active.
    #[inline(always)]
    pub const fn is_gs_recorder_attached(&self) -> bool {
        self.gs.is_gs_recorder_attached()
    }

    /// Return `true` if a mid-run `.gs` recorder is armed and still awaiting `start_vblank` or quiescence.
    #[inline(always)]
    pub const fn is_gs_recorder_pending(&self) -> bool {
        self.pending_gs_recorder.is_some()
    }

    /// Return `true` once an attached `.gs` recorder has completed its `--record-gs-frames` cap.
    #[inline(always)]
    pub fn is_gs_record_complete(&self) -> bool {
        self.gs.is_gs_record_complete()
    }

    /// Inspect live statistics of the currently attached `.gs` recorder (if any).
    #[inline]
    pub fn gs_record_stats(&self) -> Option<crate::gs_dump::GsDumpRecordStats> {
        self.gs.gs_record_stats()
    }

    /// Take any I/O error latched while attempting deferred mid-run `.gs` snapshot attachment.
    #[inline]
    pub fn take_pending_gs_recorder_error(&mut self) -> Option<std::io::Error> {
        self.pending_gs_recorder_error.take()
    }

    /// Sync `MTVU` (if active) at/after `requested_start_vblank` and try attaching a pending
    /// mid-run `.gs` recorder if GIF/GS state is strictly quiescent.
    #[cold]
    fn try_attach_pending_gs_recorder_at_vblank(&mut self) {
        let due = self
            .pending_gs_recorder
            .as_ref()
            .is_some_and(|p| self.gs.vblank_count >= p.requested_start_vblank);
        if !due {
            return;
        }
        if self.is_mtvu_async_routing() {
            self.sync_mtvu_reason(MtvuSyncReason::Explicit);
        }
        self.try_attach_pending_gs_recorder_if_quiescent();
    }

    /// Attach a pending mid-run `.gs` recorder when `vblank_count >= requested_start_vblank` and
    /// GIF paths, GS host/local transfers, and the GS vertex queue are all quiescent.
    #[cold]
    fn try_attach_pending_gs_recorder_if_quiescent(&mut self) {
        let Some(ref mut pending) = self.pending_gs_recorder else {
            return;
        };
        if self.gs.vblank_count < pending.requested_start_vblank {
            return;
        }
        if !self.gif.is_all_paths_idle()
            || self.gs.is_host_to_local_active()
            || self.gs.is_local_to_host_active()
        {
            return;
        }
        if !self.gs.is_vertex_queue_empty() {
            // Remember that GIF + transfers were completely quiescent at/after start_vblank while
            // leftover strip/fan tail vertices remained in the vertex queue.
            pending.was_idle_except_vertex_queue = true;
            return;
        }
        self.commit_pending_gs_recorder();
    }

    /// Attach a pending mid-run `.gs` recorder immediately BEFORE a GIF beat when GIF/transfers
    /// were already observed quiescent with leftover strip/fan tail vertices (`queue_len > 0`) and
    /// the next beat is a `PACKED`/`REGLIST` `PRE == 1` GIFtag that resets `PRIM` and clears the
    /// vertex queue before any vertex kick can read it.
    #[cold]
    fn try_attach_pending_gs_recorder_before_gif_step(&mut self, mtvu_async: bool) {
        let vu1_slice = if mtvu_async {
            None
        } else {
            Some(&self.vu_mem[0xC000..0x10000])
        };
        let ready = match self.pending_gs_recorder.as_ref() {
            Some(p) => {
                self.gs.vblank_count >= p.requested_start_vblank
                    && p.was_idle_except_vertex_queue
                    && !self.gs.is_host_to_local_active()
                    && !self.gs.is_local_to_host_active()
                    && self
                        .gif
                        .next_step_resets_prim_from_idle(&self.gs, vu1_slice)
            }
            None => false,
        };
        if ready {
            self.commit_pending_gs_recorder();
        }
    }

    #[cold]
    fn commit_pending_gs_recorder(&mut self) {
        let Some(pending) = self.pending_gs_recorder.take() else {
            return;
        };
        let actual_vb = self.gs.vblank_count;
        if let Err(err) = self.gs.attach_gs_recorder_from_sw_snapshot(
            pending.writer,
            pending.crc,
            pending.requested_start_vblank,
            actual_vb,
            pending.max_frames,
        ) {
            self.pending_gs_recorder_error = Some(err);
        }
    }

    /// Sync `MTVU` (if active), flush buffered GIF/display records, and detach the active `.gs` recorder.
    pub fn finish_gs_recorder(
        &mut self,
    ) -> Option<std::io::Result<crate::gs_dump::GsDumpRecordStats>> {
        if self.is_mtvu_async_routing() {
            self.sync_mtvu_reason(MtvuSyncReason::Explicit);
        }
        self.pending_gs_recorder = None;
        if let Some(err) = self.pending_gs_recorder_error.take() {
            let _ = self.gs.finish_gs_recorder();
            return Some(Err(err));
        }
        self.gs.finish_gs_recorder()
    }

    #[inline(always)]
    fn encode_mtvu_gif_flags(gif: &GifUnit, dmac: &EeDmac) -> u8 {
        let mut flags = 0u8;
        if gif.is_paused() {
            flags |= GIF_FLAG_PAUSED;
        }
        let path3_active = gif.is_path3_active();
        if path3_active {
            flags |= GIF_FLAG_PATH3_ACTIVE;
        }
        if path3_active
            || (!gif.is_path3_masked()
                && (gif.is_path3_busy() || dmac.is_channel_active(dmac::dmac_ch::GIF)))
        {
            flags |= GIF_FLAG_PATH3_BUSY;
        }
        if gif.path3_image_active() {
            flags |= GIF_FLAG_PATH3_IMAGE;
        }
        if gif.is_imt() {
            flags |= GIF_FLAG_IMT;
        }
        flags
    }

    #[inline(always)]
    fn publish_mtvu_gif_flags(&self) {
        if let Some(ref mtvu) = self.mtvu {
            mtvu.publish_gif_flags(Self::encode_mtvu_gif_flags(&self.gif, &self.dmac));
        }
    }

    /// Drain ready events from `mtvu`'s `MtvuGifRing` into `gif`, optionally stepping `gif` (and
    /// active `PATH3` `DMAC D2` strictly while `gif.is_path3_active()`, stopping at `EOP`) when
    /// blocked on the Packet-Boundary Barrier or queue backpressure (preventing circular wait).
    ///
    /// Returns `(any_progress, pushed_to_gif)`.
    #[allow(clippy::too_many_arguments)]
    fn pump_mtvu_gif_fields(
        mtvu: &mut MtvuHandle,
        gif: &mut GifUnit,
        gs: &mut GsPrivilegedStub,
        intc: &mut EeIntc,
        dmac: &mut EeDmac,
        ram: &[u8],
        scratchpad: &[u8],
        step_gif_on_block: bool,
    ) -> (bool, bool) {
        if mtvu.take_vif1_irq() {
            intc.raise_irq(IntcFlags::VIF1);
        }
        let mut any_progress = false;
        let mut any_pushed_to_gif = false;
        let max_iters = if step_gif_on_block { 4096usize } else { 1usize };
        for _ in 0..max_iters {
            let drain = mtvu.drain_gif_events_into(gif);
            any_progress |= drain.popped_any;
            any_pushed_to_gif |= drain.pushed_to_gif;
            if !step_gif_on_block || !drain.blocked {
                break;
            }
            let outcome = gif.step_with_vu1_mem(None, gs, intc);
            if outcome.progressed {
                any_progress = true;
                mtvu.publish_gif_flags(Self::encode_mtvu_gif_flags(gif, dmac));
                continue;
            }
            // Blocker #3B fix: if `GIF` stalled because non-`IMT` `PATH3` is mid-packet with an
            // empty `path3_queue` while `DMAC D2` is still active, step `D2` strictly while
            // `gif.is_path3_active()` so the active `PATH3` packet completes to `EOP` (routing
            // any `D2` completion `CHCR.STR`/`D_STAT.CIS2` updates through `step_gif_channel`).
            if gif.is_path3_active() && dmac.is_channel_active(dmac::dmac_ch::GIF) {
                let d2_prog = dmac.step_gif_channel(gif, ram, scratchpad);
                mtvu.publish_gif_flags(Self::encode_mtvu_gif_flags(gif, dmac));
                if d2_prog {
                    any_progress = true;
                    continue;
                }
            }
            break;
        }
        if any_progress {
            mtvu.publish_gif_flags(Self::encode_mtvu_gif_flags(gif, dmac));
        }
        (any_progress, any_pushed_to_gif)
    }

    /// Opportunistically poll `MTVU` without blocking: forward any `VIF1` IRQ, drain ready
    /// `MtvuGifRing` packets into `GifUnit`, and reschedule `GifTick`/`DmacTick` when unblocked.
    #[inline]
    fn poll_mtvu_nonblocking(&mut self) {
        if !self.is_mtvu_async_routing() {
            return;
        }
        let pushed = if let Some(mut mtvu) = self.mtvu.take() {
            let (_prog, pushed_to_gif) = Self::pump_mtvu_gif_fields(
                &mut mtvu,
                &mut self.gif,
                &mut self.gs,
                &mut self.intc,
                &mut self.dmac,
                &self.ram,
                &self.scratchpad,
                false,
            );
            self.mtvu = Some(mtvu);
            pushed_to_gif
        } else {
            false
        };
        if pushed {
            self.schedule_gif_tick_if_needed();
        }
        if !self.dmac_tick_scheduled
            && (self.dmac.is_channel_active(dmac::dmac_ch::VIF1)
                || self.dmac.is_channel_active(dmac::dmac_ch::GIF))
        {
            self.schedule_dmac_tick_if_needed();
        }
    }

    /// Skip a hard `MTVU` sync on read-only status polls (`VIF1` register reads, `CFC2 $29`
    /// `VPU-STAT`) whenever Thread 1's snapshot is already provably synchronized and Thread 2 was
    /// completely idle, while always keeping `take_vif1_irq()` forwarding active.
    #[inline]
    fn sync_mtvu_unless_idle(&mut self, reason: MtvuSyncReason) {
        if !self.is_mtvu_async_routing() {
            return;
        }
        let skip = match self.mtvu.as_mut() {
            Some(mtvu) => {
                if mtvu.take_vif1_irq() {
                    self.intc.raise_irq(IntcFlags::VIF1);
                }
                mtvu.can_skip_idle_sync()
            }
            None => true,
        };
        if !skip {
            self.sync_mtvu_reason(reason);
        }
    }

    /// Sync `MTVU` only if Thread 2 has unacknowledged in-flight commands or unread `MtvuGifRing`
    /// events (or queued `PATH1`/`PATH2` packets still awaiting GS flush for GS-visible barriers).
    #[inline]
    fn sync_mtvu_if_inflight(&mut self, reason: MtvuSyncReason) {
        if !self.is_mtvu_async_routing() {
            return;
        }
        let needs_sync = match self.mtvu.as_mut() {
            Some(mtvu) => {
                mtvu.has_inflight_work()
                    || (matches!(
                        reason,
                        MtvuSyncReason::GsPrivileged
                            | MtvuSyncReason::D1Readback
                            | MtvuSyncReason::VBlank
                            | MtvuSyncReason::Explicit
                    ) && self.gif.is_path1_or_path2_busy())
            }
            None => false,
        };
        if needs_sync {
            self.sync_mtvu_reason(reason);
        }
    }

    /// Unconditionally execute a hard lock-free `MTVU` sync barrier, recording any diagnostic
    /// no-progress error into `self.pending_mtvu_error`.
    #[inline]
    fn sync_mtvu_reason(&mut self, reason: MtvuSyncReason) {
        let _ = self.sync_mtvu_reason_checked(reason);
    }

    /// Unconditionally execute a hard lock-free `MTVU` sync barrier, apply the architectural
    /// snapshot back to `self.vif1`/`self.vu1`/`self.vu_mem[0x8000..0x10000]`, and drain ready
    /// `MtvuGifRing` bursts into `GifUnit` (flushing `PATH1`/`PATH2` into `GS` for GS-visible barriers).
    fn sync_mtvu_reason_checked(
        &mut self,
        reason: MtvuSyncReason,
    ) -> Result<(), MtvuNoProgressError> {
        if !self.is_mtvu_async_routing() {
            return Ok(());
        }
        let Some(mut mtvu) = self.mtvu.take() else {
            return Ok(());
        };
        let gif = &mut self.gif;
        let gs = &mut self.gs;
        let intc = &mut self.intc;
        let dmac = &mut self.dmac;
        let ram = &self.ram;
        let scratchpad = &self.scratchpad;
        let vif1_dst = &mut self.vif1;
        let vu1_dst = &mut self.vu1;
        let vu_mem_dst = &mut self.vu_mem;
        let vu1_epoch_dst = &mut self.vu1_code_epoch;
        let staged_dst = &mut self.mtvu_fenced_staged_words;

        let sync_res = mtvu.sync_and_apply(
            reason,
            |m| Self::pump_mtvu_gif_fields(m, gif, gs, intc, dmac, ram, scratchpad, true).0,
            |snap| {
                *vif1_dst = snap.vif1.clone();
                *vu1_dst = snap.vu1.clone();
                vu_mem_dst[0x8000..0xC000].copy_from_slice(&snap.vu1_code_mem);
                vu_mem_dst[0xC000..0x10000].copy_from_slice(&snap.vu1_data_mem);
                *vu1_epoch_dst = snap.vu1_code_epoch;
                staged_dst.clear();
                if !snap.staged_words.is_empty() {
                    staged_dst.extend(snap.staged_words.iter().copied());
                }
            },
        );
        if let Err(err) = sync_res {
            if mtvu.take_vif1_irq() {
                intc.raise_irq(IntcFlags::VIF1);
            }
            mtvu.publish_gif_flags(Self::encode_mtvu_gif_flags(gif, dmac));
            self.mtvu = Some(mtvu);
            self.record_mtvu_error(err);
            self.schedule_gif_tick_if_needed();
            self.schedule_dmac_tick_if_needed();
            return Err(err);
        }

        let flush_to_gs = matches!(
            reason,
            MtvuSyncReason::GsPrivileged
                | MtvuSyncReason::D1Readback
                | MtvuSyncReason::VBlank
                | MtvuSyncReason::Explicit
        );
        // Drain all remaining `MtvuGifRing` events (stepping GIF across Packet-Boundary Barriers
        // and pumping active `PATH3` `D2` strictly to `EOP`), and for GS-visible barriers flush
        // `PATH1`/`PATH2` completely into `GS` unless paused or `SIGNAL`-stalled.
        let mut flush_iters = 0usize;
        let mut no_progress_iters = 0u32;
        let mut flush_err: Option<MtvuNoProgressError> = None;
        const MAX_SYNC_GIF_FLUSH_ITERS: usize = 65_536;
        const MAX_FLUSH_NO_PROGRESS_ITERS: u32 = 4;
        while flush_iters < MAX_SYNC_GIF_FLUSH_ITERS {
            let (pumped, _) =
                Self::pump_mtvu_gif_fields(&mut mtvu, gif, gs, intc, dmac, ram, scratchpad, true);
            let need_step = mtvu.has_gif_events() || (flush_to_gs && gif.is_path1_or_path2_busy());
            if !need_step {
                break;
            }
            let outcome = gif.step_with_vu1_mem(None, gs, intc);
            let mut stepped = outcome.progressed;
            if !stepped && gif.is_path3_active() && dmac.is_channel_active(dmac::dmac_ch::GIF) {
                stepped = dmac.step_gif_channel(gif, ram, scratchpad);
            }
            mtvu.publish_gif_flags(Self::encode_mtvu_gif_flags(gif, dmac));
            if pumped || stepped {
                no_progress_iters = 0;
            } else {
                no_progress_iters = no_progress_iters.saturating_add(1);
                if no_progress_iters >= MAX_FLUSH_NO_PROGRESS_ITERS {
                    if mtvu.has_gif_events() {
                        let err = mtvu
                            .make_no_progress_error(MtvuWaitPhase::SyncGifFlush, no_progress_iters);
                        mtvu.last_error = Some(err);
                        tracing::error!(
                            %err,
                            "MTVU post-sync GIF flush hit no-progress limit with unread MtvuGifRing events"
                        );
                        flush_err = Some(err);
                    }
                    break;
                }
            }
            flush_iters += 1;
        }
        if flush_err.is_none() && flush_iters >= MAX_SYNC_GIF_FLUSH_ITERS && mtvu.has_gif_events() {
            let err = mtvu.make_no_progress_error(MtvuWaitPhase::SyncGifFlush, flush_iters as u32);
            mtvu.last_error = Some(err);
            tracing::error!(%err, "MTVU post-sync GIF flush exceeded iteration bound");
            flush_err = Some(err);
        }
        if mtvu.take_vif1_irq() {
            intc.raise_irq(IntcFlags::VIF1);
        }
        mtvu.publish_gif_flags(Self::encode_mtvu_gif_flags(gif, dmac));
        self.mtvu = Some(mtvu);
        if let Some(err) = flush_err {
            self.record_mtvu_error(err);
            self.schedule_gif_tick_if_needed();
            self.schedule_dmac_tick_if_needed();
            return Err(err);
        }
        self.schedule_gif_tick_if_needed();
        self.schedule_dmac_tick_if_needed();
        Ok(())
    }

    /// Synchronize `MTVU` during `GIF_CTRL.RST = 1` on a paused/`SIGNAL`-stalled `GIF`, discarding
    /// pre-reset `MtvuGifRing` events so Thread 2 unblocks without leaking pre-reset packets to `GS`.
    fn sync_mtvu_discard_gif(&mut self, reason: MtvuSyncReason) -> Result<(), MtvuNoProgressError> {
        if !self.is_mtvu_async_routing() {
            return Ok(());
        }
        let Some(mut mtvu) = self.mtvu.take() else {
            return Ok(());
        };
        let intc = &mut self.intc;
        let vif1_dst = &mut self.vif1;
        let vu1_dst = &mut self.vu1;
        let vu_mem_dst = &mut self.vu_mem;
        let vu1_epoch_dst = &mut self.vu1_code_epoch;

        let res = mtvu.sync_and_apply(
            reason,
            |m| {
                if m.take_vif1_irq() {
                    intc.raise_irq(IntcFlags::VIF1);
                }
                m.discard_gif_events()
            },
            |snap| {
                *vif1_dst = snap.vif1.clone();
                *vu1_dst = snap.vu1.clone();
                vu_mem_dst[0x8000..0xC000].copy_from_slice(&snap.vu1_code_mem);
                vu_mem_dst[0xC000..0x10000].copy_from_slice(&snap.vu1_data_mem);
                *vu1_epoch_dst = snap.vu1_code_epoch;
            },
        );
        let _ = mtvu.discard_gif_events();
        if mtvu.take_vif1_irq() {
            intc.raise_irq(IntcFlags::VIF1);
        }
        self.mtvu = Some(mtvu);
        if let Err(err) = res {
            self.record_mtvu_error(err);
            return Err(err);
        }
        Ok(())
    }

    #[inline]
    fn push_mtvu_vu1_mem_write(&mut self, offset: u16, len: u8, data: Reg128) {
        debug_assert!(self.is_mtvu_async_routing());
        if let Some(mut mtvu) = self.mtvu.take() {
            let gif = &mut self.gif;
            let gs = &mut self.gs;
            let intc = &mut self.intc;
            let dmac = &mut self.dmac;
            let ram = &self.ram;
            let scratchpad = &self.scratchpad;
            let res = mtvu.push_vu1_mem_write(offset, len, data, |m| {
                Self::pump_mtvu_gif_fields(m, gif, gs, intc, dmac, ram, scratchpad, true).0
            });
            self.mtvu = Some(mtvu);
            if let Err(err) = res {
                self.record_mtvu_error(err);
            }
        }
    }

    /// Return a stable raw pointer to the 2 MiB IOP Main RAM buffer for `IopJit` inline fast paths.
    #[inline(always)]
    pub fn iop_ram_mut_ptr(&mut self) -> *mut u8 {
        self.iop_ram.as_mut_ptr()
    }

    /// Return a stable raw pointer to the 4 MiB System BIOS ROM buffer for `IopJit` read fast paths.
    #[inline(always)]
    pub fn bios_ptr(&self) -> *const u8 {
        self.bios.as_ptr()
    }

    /// Return `true` if `vaddr` maps to an IOP MMIO peripheral register (outside IOP RAM,
    /// IOP Scratchpad, and BIOS ROM) that can mutate `IopIntc`, timers, DMAC, SIF, CDVD, SIO2, or SPU2.
    #[inline(always)]
    pub const fn is_iop_mmio_vaddr(vaddr: u32) -> bool {
        let paddr = Self::iop_translate_addr(vaddr);
        !matches!(
            paddr,
            0x0000_0000..=0x007F_FFFF | 0x1F80_0000..=0x1F80_03FF | 0x1FC0_0000..=0x1FFF_FFFF
        )
    }

    /// Return `true` if any Bus or DMAC write has dirtied an EE RDRAM 256-byte granule since the
    /// last drain.
    #[inline(always)]
    pub const fn has_smc_dirty_granules(&self) -> bool {
        self.smc_dirty_any || self.dmac.ram_write_dirty_any
    }

    /// Drain all dirtied 256-byte EE RDRAM granule indices (`0..131_072`) from both Bus and DMAC
    /// bitmaps in `O(dirty words)` using the second-level summary bitmaps, invoking
    /// `on_dirty_granule(granule_idx)` for each set bit.
    pub fn drain_smc_dirty_granules(&mut self, mut on_dirty_granule: impl FnMut(u32)) {
        if !self.smc_dirty_any && !self.dmac.ram_write_dirty_any {
            return;
        }
        self.smc_dirty_any = false;
        self.dmac.ram_write_dirty_any = false;
        for sum_idx in 0..ps2_common::EE_SMC_SUMMARY_WORDS {
            let mut sum_bits =
                self.smc_dirty_summary[sum_idx] | self.dmac.ram_write_dirty_summary[sum_idx];
            if sum_bits == 0 {
                continue;
            }
            self.smc_dirty_summary[sum_idx] = 0;
            self.dmac.ram_write_dirty_summary[sum_idx] = 0;
            while sum_bits != 0 {
                let sum_tz = sum_bits.trailing_zeros() as usize;
                let word_idx = (sum_idx << 6) | sum_tz;
                sum_bits &= sum_bits - 1;
                let mut bits =
                    self.smc_dirty_bitmap[word_idx] | self.dmac.ram_write_dirty_bitmap[word_idx];
                if bits == 0 {
                    continue;
                }
                self.smc_dirty_bitmap[word_idx] = 0;
                self.dmac.ram_write_dirty_bitmap[word_idx] = 0;
                while bits != 0 {
                    let tz = bits.trailing_zeros();
                    let granule_idx = ((word_idx as u32) << 6) | tz;
                    on_dirty_granule(granule_idx);
                    bits &= bits - 1;
                }
            }
        }
    }

    /// Load a 4 MB BIOS image into `self.bios`, parsing `ROMVER` (when present) and configuring
    /// `self.cdvd` with matching clean-room NVM/Mechacon defaults.
    pub fn load_bios(&mut self, bios_bytes: &[u8]) -> Result<(), &'static str> {
        if bios_bytes.len() != BIOS_SIZE {
            return Err("BIOS image must be exactly 4 MB (4,194,304 bytes)");
        }
        self.bios.copy_from_slice(bios_bytes);
        self.bios_info = ps2_cdvd::parse_bios_info(bios_bytes).ok();
        if let Some(ref info) = self.bios_info {
            self.cdvd.configure_for_bios(info, None);
            self.dev9
                .set_proto_kernel(info.generation == BiosGeneration::ProtoKernel);
            self.scheduler
                .set_video_pal(info.video_mode == VideoMode::Pal);
        }
        Ok(())
    }

    /// Attach optional BIOS companion images (`.mec`, `.nvm`, `.rom1`, `.rom2`, `.erom`).
    pub fn load_bios_companions(&mut self, companions: &BiosCompanions) {
        self.rom1 = companions.rom1.clone();
        self.rom2 = companions.rom2.clone();
        self.erom = companions.erom.clone();
        self.erom_phys_base = companions.erom_phys_base(self.bios_info.as_ref());

        if let Some(ref info) = self.bios_info {
            self.cdvd.configure_for_bios(info, Some(companions));
        } else {
            if let Some(mec) = companions.mec {
                self.cdvd.nvm.mechacon_version = mec;
                self.cdvd.nvm.loaded_from_mec_file = true;
            }
            if let Some(nvm) = companions.nvm {
                self.cdvd.nvm.data = nvm;
                self.cdvd.nvm.loaded_from_nvm_file = true;
            }
        }
    }

    /// Read a byte from the optional extended ROM window (`0x1E00_0000..=0x1E7F_FFFF`: `rom1:`,
    /// `erom:`, `rom2:`), returning `0xFF` (open-bus unpopulated flash) for unpopulated regions.
    #[inline]
    fn read_ext_rom_byte(&self, paddr: u32) -> u8 {
        if let Some(ref rom1) = self.rom1 {
            if paddr >= ROM1_PHYS_BASE {
                let off = (paddr - ROM1_PHYS_BASE) as usize;
                if off < rom1.len() {
                    return rom1[off];
                }
            }
        }
        if let Some(ref erom) = self.erom {
            if paddr >= self.erom_phys_base {
                let off = (paddr - self.erom_phys_base) as usize;
                if off < erom.len() {
                    return erom[off];
                }
            }
        }
        if let Some(ref rom2) = self.rom2 {
            if paddr >= ROM2_PHYS_BASE {
                let off = (paddr - ROM2_PHYS_BASE) as usize;
                if off < rom2.len() {
                    return rom2[off];
                }
            }
        }
        0xFF
    }

    #[inline]
    fn read_ext_rom16(&self, paddr: u32) -> u16 {
        let aligned = paddr & !1;
        let b0 = self.read_ext_rom_byte(aligned);
        let b1 = self.read_ext_rom_byte(aligned.wrapping_add(1));
        u16::from_le_bytes([b0, b1])
    }

    #[inline]
    fn read_ext_rom32(&self, paddr: u32) -> u32 {
        let aligned = paddr & !3;
        let b0 = self.read_ext_rom_byte(aligned);
        let b1 = self.read_ext_rom_byte(aligned.wrapping_add(1));
        let b2 = self.read_ext_rom_byte(aligned.wrapping_add(2));
        let b3 = self.read_ext_rom_byte(aligned.wrapping_add(3));
        u32::from_le_bytes([b0, b1, b2, b3])
    }

    /// Write a COP0 TLB entry at `index` (`0..48`) and synchronize the software `vtlb`,
    /// unmapping any virtual pages previously owned by the displaced entry and restoring
    /// surviving overlapping entries before applying `entry`.
    pub fn set_tlb_entry(&mut self, index: usize, entry: TlbEntry) {
        if index >= self.tlb.entries.len() {
            return;
        }
        let old = self.tlb.entries[index];
        let had_mapping = old.is_scratchpad() || old.even_valid() || old.odd_valid();
        self.tlb.entries[index] = entry;
        if had_mapping {
            self.vtlb.unmap_tlb_entry(&old);
            // Re-apply any surviving valid TLB entries overlapping `old` (bounded to 48 entries).
            for (i, other) in self.tlb.entries.iter().enumerate() {
                if i != index
                    && (other.is_scratchpad() || other.even_valid() || other.odd_valid())
                    && tlb_entries_overlap(&old, other)
                {
                    self.vtlb.map_tlb_entry(other);
                }
            }
        }
        self.vtlb.map_tlb_entry(&entry);
    }

    /// Read an 8-bit byte from guest virtual address `vaddr`.
    #[inline]
    pub fn read8(&mut self, vaddr: u32) -> u8 {
        let TranslatedAddr { target, offset } = self.vtlb.translate(vaddr);
        match target {
            VtlbTarget::Ram => self.ram[(offset as usize) & (EE_RAM_SIZE - 1)],
            VtlbTarget::Scratchpad => self.scratchpad[(offset as usize) & (SCRATCHPAD_SIZE - 1)],
            VtlbTarget::Bios => self.bios[(offset as usize) & (BIOS_SIZE - 1)],
            VtlbTarget::IopRam => self.iop_ram[(offset as usize) & (IOP_RAM_SIZE - 1)],
            VtlbTarget::VuMem => {
                let norm = normalize_vu_mem_offset(offset);
                if norm >= 0x8000 && self.is_mtvu_async_routing() {
                    self.sync_mtvu_reason(MtvuSyncReason::Vu1MemRead);
                }
                self.vu_mem[norm]
            }
            VtlbTarget::Mmio => self.read_mmio8(offset),
            VtlbTarget::Unmapped => {
                self.record_unimplemented_ee_reg(vaddr, 1, false, 0);
                0
            }
        }
    }

    /// Read a 16-bit little-endian halfword from guest virtual address `vaddr`.
    #[inline]
    pub fn read16(&mut self, vaddr: u32) -> u16 {
        let TranslatedAddr { target, offset } = self.vtlb.translate(vaddr);
        match target {
            VtlbTarget::Ram => read_le_u16(&self.ram, (offset as usize) & (EE_RAM_SIZE - 2)),
            VtlbTarget::Scratchpad => {
                read_le_u16(&self.scratchpad, (offset as usize) & (SCRATCHPAD_SIZE - 2))
            }
            VtlbTarget::Bios => read_le_u16(&self.bios, (offset as usize) & (BIOS_SIZE - 2)),
            VtlbTarget::IopRam => {
                read_le_u16(&self.iop_ram, (offset as usize) & (IOP_RAM_SIZE - 2))
            }
            VtlbTarget::VuMem => {
                let norm = normalize_vu_mem_offset(offset & !1);
                if norm >= 0x8000 && self.is_mtvu_async_routing() {
                    self.sync_mtvu_reason(MtvuSyncReason::Vu1MemRead);
                }
                read_le_u16(&self.vu_mem, norm)
            }
            VtlbTarget::Mmio => self.read_mmio16(offset & !1),
            VtlbTarget::Unmapped => {
                self.record_unimplemented_ee_reg(vaddr, 2, false, 0);
                0
            }
        }
    }

    /// Read a 32-bit little-endian word from guest virtual address `vaddr`.
    #[inline]
    pub fn read32(&mut self, vaddr: u32) -> u32 {
        let TranslatedAddr { target, offset } = self.vtlb.translate(vaddr);
        match target {
            VtlbTarget::Ram => read_le_u32(&self.ram, (offset as usize) & (EE_RAM_SIZE - 4)),
            VtlbTarget::Scratchpad => {
                read_le_u32(&self.scratchpad, (offset as usize) & (SCRATCHPAD_SIZE - 4))
            }
            VtlbTarget::Bios => read_le_u32(&self.bios, (offset as usize) & (BIOS_SIZE - 4)),
            VtlbTarget::IopRam => {
                read_le_u32(&self.iop_ram, (offset as usize) & (IOP_RAM_SIZE - 4))
            }
            VtlbTarget::VuMem => {
                let norm = normalize_vu_mem_offset(offset & !3);
                if norm >= 0x8000 && self.is_mtvu_async_routing() {
                    self.sync_mtvu_reason(MtvuSyncReason::Vu1MemRead);
                }
                read_le_u32(&self.vu_mem, norm)
            }
            VtlbTarget::Mmio => self.read_mmio32(offset & !3),
            VtlbTarget::Unmapped => {
                self.record_unimplemented_ee_reg(vaddr, 4, false, 0);
                0
            }
        }
    }

    /// Read a 64-bit little-endian doubleword from guest virtual address `vaddr`.
    #[inline]
    pub fn read64(&mut self, vaddr: u32) -> u64 {
        let TranslatedAddr { target, offset } = self.vtlb.translate(vaddr);
        match target {
            VtlbTarget::Ram => read_le_u64(&self.ram, (offset as usize) & (EE_RAM_SIZE - 8)),
            VtlbTarget::Scratchpad => {
                read_le_u64(&self.scratchpad, (offset as usize) & (SCRATCHPAD_SIZE - 8))
            }
            VtlbTarget::Bios => read_le_u64(&self.bios, (offset as usize) & (BIOS_SIZE - 8)),
            VtlbTarget::IopRam => {
                read_le_u64(&self.iop_ram, (offset as usize) & (IOP_RAM_SIZE - 8))
            }
            VtlbTarget::VuMem => {
                let norm = normalize_vu_mem_offset(offset & !7);
                if norm >= 0x8000 && self.is_mtvu_async_routing() {
                    self.sync_mtvu_reason(MtvuSyncReason::Vu1MemRead);
                }
                read_le_u64(&self.vu_mem, norm)
            }
            VtlbTarget::Mmio => self.read_mmio64(offset & !7),
            VtlbTarget::Unmapped => {
                self.record_unimplemented_ee_reg(vaddr, 8, false, 0);
                0
            }
        }
    }

    /// Read a 128-bit quadword (`LQ`) from guest virtual address `vaddr`.
    ///
    /// Reference: `ps2tek` ("EE Core Instruction Set -> LQ"):
    /// `LQ` silently masks the lowest 4 bits of the effective address (`vaddr & !0xF`).
    #[inline]
    pub fn read128(&mut self, vaddr: u32) -> Reg128 {
        let aligned = vaddr & !0xF;
        let TranslatedAddr { target, offset } = self.vtlb.translate(aligned);
        match target {
            VtlbTarget::Ram => read_le_reg128(&self.ram, (offset as usize) & (EE_RAM_SIZE - 16)),
            VtlbTarget::Scratchpad => {
                read_le_reg128(&self.scratchpad, (offset as usize) & (SCRATCHPAD_SIZE - 16))
            }
            VtlbTarget::Bios => read_le_reg128(&self.bios, (offset as usize) & (BIOS_SIZE - 16)),
            VtlbTarget::IopRam => {
                read_le_reg128(&self.iop_ram, (offset as usize) & (IOP_RAM_SIZE - 16))
            }
            VtlbTarget::VuMem => {
                let norm = normalize_vu_mem_offset(offset & !0xF);
                if norm >= 0x8000 && self.is_mtvu_async_routing() {
                    self.sync_mtvu_reason(MtvuSyncReason::Vu1MemRead);
                }
                read_le_reg128(&self.vu_mem, norm)
            }
            VtlbTarget::Mmio => {
                let addr = offset & !0xF;
                match addr {
                    0x1000_4000..=0x1000_5FFF => Reg128::ZERO,
                    0x1000_6000..=0x1000_6FFF => {
                        if self.gs.busdir_gs_to_ee() {
                            // TODO(verify): `ps2tek` is silent on GS->EE VRAM readback FIFO contents.
                            self.record_unimplemented_ee_reg(addr, 16, false, 0);
                        }
                        Reg128::ZERO
                    }
                    0x1000_7000 => {
                        let qwc = self.ipu.pop_out_fifo_qwc().unwrap_or(Reg128::ZERO);
                        let _ = self.step_ipu();
                        self.schedule_dmac_tick_if_needed();
                        qwc
                    }
                    _ => {
                        let lo = self.read_mmio64(addr);
                        let hi = self.read_mmio64(addr.wrapping_add(8));
                        Reg128::from_u64_pair(lo, hi)
                    }
                }
            }
            VtlbTarget::Unmapped => {
                tracing::debug!(vaddr = format_args!("0x{vaddr:08X}"), "Unmapped read128");
                Reg128::ZERO
            }
        }
    }

    /// Write an 8-bit byte to guest virtual address `vaddr`.
    #[inline]
    pub fn write8(&mut self, vaddr: u32, val: u8) {
        let TranslatedAddr { target, offset } = self.vtlb.translate(vaddr);
        match target {
            VtlbTarget::Ram => {
                self.ram[(offset as usize) & (EE_RAM_SIZE - 1)] = val;
                self.mark_ram_smc_dirty(offset);
            }
            VtlbTarget::Scratchpad => {
                self.scratchpad[(offset as usize) & (SCRATCHPAD_SIZE - 1)] = val;
            }
            VtlbTarget::IopRam => {
                self.iop_ram[(offset as usize) & (IOP_RAM_SIZE - 1)] = val;
                self.mark_iop_ram_smc_dirty(offset);
            }
            VtlbTarget::VuMem => {
                let norm = normalize_vu_mem_offset(offset);
                if norm >= 0x8000 && self.is_mtvu_async_routing() {
                    self.push_mtvu_vu1_mem_write(
                        (norm - 0x8000) as u16,
                        1,
                        Reg128::from_u64_pair(u64::from(val), 0),
                    );
                } else {
                    self.vu_mem[norm] = val;
                    self.mark_vu_mem_code_dirty(norm);
                }
            }
            VtlbTarget::Bios => {
                tracing::debug!(
                    vaddr = format_args!("0x{vaddr:08X}"),
                    "Ignored write8 to BIOS ROM"
                );
            }
            VtlbTarget::Mmio => self.write_mmio8(offset, val),
            VtlbTarget::Unmapped => {
                self.record_unimplemented_ee_reg(vaddr, 1, true, u32::from(val));
            }
        }
    }

    /// Write a 16-bit little-endian halfword to guest virtual address `vaddr`.
    #[inline]
    pub fn write16(&mut self, vaddr: u32, val: u16) {
        let TranslatedAddr { target, offset } = self.vtlb.translate(vaddr);
        match target {
            VtlbTarget::Ram => {
                write_le_u16(&mut self.ram, (offset as usize) & (EE_RAM_SIZE - 2), val);
                self.mark_ram_smc_dirty(offset);
            }
            VtlbTarget::Scratchpad => write_le_u16(
                &mut self.scratchpad,
                (offset as usize) & (SCRATCHPAD_SIZE - 2),
                val,
            ),
            VtlbTarget::IopRam => {
                write_le_u16(
                    &mut self.iop_ram,
                    (offset as usize) & (IOP_RAM_SIZE - 2),
                    val,
                );
                self.mark_iop_ram_smc_dirty(offset);
            }
            VtlbTarget::VuMem => {
                let norm = normalize_vu_mem_offset(offset & !1);
                if norm >= 0x8000 && self.is_mtvu_async_routing() {
                    self.push_mtvu_vu1_mem_write(
                        (norm - 0x8000) as u16,
                        2,
                        Reg128::from_u64_pair(u64::from(val), 0),
                    );
                } else {
                    write_le_u16(&mut self.vu_mem, norm, val);
                    self.mark_vu_mem_code_dirty(norm);
                }
            }
            VtlbTarget::Bios => {
                tracing::debug!(
                    vaddr = format_args!("0x{vaddr:08X}"),
                    "Ignored write16 to BIOS ROM"
                );
            }
            VtlbTarget::Mmio => self.write_mmio16(offset & !1, val),
            VtlbTarget::Unmapped => {
                self.record_unimplemented_ee_reg(vaddr, 2, true, u32::from(val));
            }
        }
    }

    /// Write a 32-bit little-endian word to guest virtual address `vaddr`.
    #[inline]
    pub fn write32(&mut self, vaddr: u32, val: u32) {
        let TranslatedAddr { target, offset } = self.vtlb.translate(vaddr);
        match target {
            VtlbTarget::Ram => {
                write_le_u32(&mut self.ram, (offset as usize) & (EE_RAM_SIZE - 4), val);
                self.mark_ram_smc_dirty(offset);
            }
            VtlbTarget::Scratchpad => write_le_u32(
                &mut self.scratchpad,
                (offset as usize) & (SCRATCHPAD_SIZE - 4),
                val,
            ),
            VtlbTarget::IopRam => {
                write_le_u32(
                    &mut self.iop_ram,
                    (offset as usize) & (IOP_RAM_SIZE - 4),
                    val,
                );
                self.mark_iop_ram_smc_dirty(offset);
            }
            VtlbTarget::VuMem => {
                let norm = normalize_vu_mem_offset(offset & !3);
                if norm >= 0x8000 && self.is_mtvu_async_routing() {
                    self.push_mtvu_vu1_mem_write(
                        (norm - 0x8000) as u16,
                        4,
                        Reg128::from_u64_pair(u64::from(val), 0),
                    );
                } else {
                    write_le_u32(&mut self.vu_mem, norm, val);
                    self.mark_vu_mem_code_dirty(norm);
                }
            }
            VtlbTarget::Bios => {
                tracing::debug!(
                    vaddr = format_args!("0x{vaddr:08X}"),
                    "Ignored write32 to BIOS ROM"
                );
            }
            VtlbTarget::Mmio => self.write_mmio32(offset & !3, val),
            VtlbTarget::Unmapped => {
                self.record_unimplemented_ee_reg(vaddr, 4, true, val);
            }
        }
    }

    /// Write a 64-bit little-endian doubleword to guest virtual address `vaddr`.
    #[inline]
    pub fn write64(&mut self, vaddr: u32, val: u64) {
        let TranslatedAddr { target, offset } = self.vtlb.translate(vaddr);
        match target {
            VtlbTarget::Ram => {
                write_le_u64(&mut self.ram, (offset as usize) & (EE_RAM_SIZE - 8), val);
                self.mark_ram_smc_dirty(offset);
            }
            VtlbTarget::Scratchpad => write_le_u64(
                &mut self.scratchpad,
                (offset as usize) & (SCRATCHPAD_SIZE - 8),
                val,
            ),
            VtlbTarget::IopRam => {
                write_le_u64(
                    &mut self.iop_ram,
                    (offset as usize) & (IOP_RAM_SIZE - 8),
                    val,
                );
                self.mark_iop_ram_smc_dirty(offset);
            }
            VtlbTarget::VuMem => {
                let norm = normalize_vu_mem_offset(offset & !7);
                if norm >= 0x8000 && self.is_mtvu_async_routing() {
                    self.push_mtvu_vu1_mem_write(
                        (norm - 0x8000) as u16,
                        8,
                        Reg128::from_u64_pair(val, 0),
                    );
                } else {
                    write_le_u64(&mut self.vu_mem, norm, val);
                    self.mark_vu_mem_code_dirty(norm);
                }
            }
            VtlbTarget::Bios => {
                tracing::debug!(
                    vaddr = format_args!("0x{vaddr:08X}"),
                    "Ignored write64 to BIOS ROM"
                );
            }
            VtlbTarget::Mmio => self.write_mmio64(offset & !7, val),
            VtlbTarget::Unmapped => {
                self.record_unimplemented_ee_reg(vaddr, 8, true, val as u32);
            }
        }
    }

    /// Write a 128-bit quadword (`SQ`) to guest virtual address `vaddr`.
    ///
    /// Reference: `ps2tek` ("EE Core Instruction Set -> SQ"):
    /// `SQ` silently masks the lowest 4 bits of the effective address (`vaddr & !0xF`).
    #[inline]
    pub fn write128(&mut self, vaddr: u32, val: Reg128) {
        let aligned = vaddr & !0xF;
        let TranslatedAddr { target, offset } = self.vtlb.translate(aligned);
        match target {
            VtlbTarget::Ram => {
                write_le_reg128(&mut self.ram, (offset as usize) & (EE_RAM_SIZE - 16), val);
                self.mark_ram_smc_dirty(offset);
            }
            VtlbTarget::Scratchpad => write_le_reg128(
                &mut self.scratchpad,
                (offset as usize) & (SCRATCHPAD_SIZE - 16),
                val,
            ),
            VtlbTarget::IopRam => {
                write_le_reg128(
                    &mut self.iop_ram,
                    (offset as usize) & (IOP_RAM_SIZE - 16),
                    val,
                );
                self.mark_iop_ram_smc_dirty(offset);
            }
            VtlbTarget::VuMem => {
                let norm = normalize_vu_mem_offset(offset & !0xF);
                if norm >= 0x8000 && self.is_mtvu_async_routing() {
                    self.push_mtvu_vu1_mem_write((norm - 0x8000) as u16, 16, val);
                } else {
                    write_le_reg128(&mut self.vu_mem, norm, val);
                    self.mark_vu_mem_code_dirty(norm);
                }
            }
            VtlbTarget::Bios => {
                tracing::debug!(
                    vaddr = format_args!("0x{vaddr:08X}"),
                    "Ignored write128 to BIOS ROM"
                );
            }
            VtlbTarget::Mmio => {
                let addr = offset & !0xF;
                match addr {
                    0x1000_4000..=0x1000_4FFF => {
                        let _ = self.vif0.push_cpu_fifo_qwc(val);
                        self.step_vifs();
                        self.schedule_dmac_tick_if_needed();
                    }
                    0x1000_5000..=0x1000_5FFF => {
                        if self.is_mtvu_async_routing() {
                            if let Some(mut mtvu) = self.mtvu.take() {
                                let gif = &mut self.gif;
                                let gs = &mut self.gs;
                                let intc = &mut self.intc;
                                let dmac = &mut self.dmac;
                                let ram = &self.ram;
                                let scratchpad = &self.scratchpad;
                                let res = mtvu.push_vif1_qwc(val, |m| {
                                    Self::pump_mtvu_gif_fields(
                                        m, gif, gs, intc, dmac, ram, scratchpad, true,
                                    )
                                    .0
                                });
                                self.mtvu = Some(mtvu);
                                if let Err(err) = res {
                                    self.record_mtvu_error(err);
                                }
                                self.poll_mtvu_nonblocking();
                                self.schedule_gif_tick_if_needed();
                            }
                        } else {
                            self.push_fenced_or_direct_vif1_qwc(val);
                            self.step_vifs();
                            self.schedule_dmac_tick_if_needed();
                            self.schedule_gif_tick_if_needed();
                        }
                    }
                    0x1000_6000..=0x1000_6FFF => {
                        if self.gs.busdir_gs_to_ee() {
                            // TODO(verify): `GS_BUSDIR == 1` reverses FIFO to GS->EE; CPU writes unsupported.
                            self.record_unimplemented_ee_reg(addr, 16, true, val.lo_u64() as u32);
                        } else {
                            if self.is_mtvu_async_routing() {
                                self.enter_mtvu_d2_fence();
                            }
                            let _ = self.gif.push_path3_qwc(val);
                            self.publish_mtvu_gif_flags();
                            self.schedule_gif_tick_if_needed();
                        }
                    }
                    0x1000_7010 => {
                        self.ipu.push_in_fifo_qwc(val);
                        let _ = self.step_ipu();
                        self.schedule_dmac_tick_if_needed();
                    }
                    _ => {
                        self.write_mmio64(addr, val.lo_u64());
                        self.write_mmio64(addr.wrapping_add(8), val.hi_u64());
                    }
                }
            }
            VtlbTarget::Unmapped => {
                self.record_unimplemented_ee_reg(vaddr, 16, true, val.lo_u64() as u32);
            }
        }
    }

    /// Fast-path test for whether an EE virtual address translates to an I/O-sensitive or unmapped
    /// region (`Mmio`, `VuMem`, `IopRam`, or `Unmapped`) that must flush pending batch cycles
    /// before executing the load/store.
    #[inline(always)]
    pub fn is_ee_io_vaddr(&self, vaddr: u32) -> bool {
        if (vaddr & 0x5E00_0000) == 0 && !self.vtlb.has_low_non_ram_mapping() {
            return false;
        }
        matches!(
            self.vtlb.translate(vaddr).target,
            VtlbTarget::Mmio | VtlbTarget::VuMem | VtlbTarget::IopRam | VtlbTarget::Unmapped
        )
    }

    /// Enable recurring coupled-mode [`HardwareEventKind::IopTimeslice`] (`256` EE = `32` IOP cycles).
    pub fn enable_iop_timeslice(&mut self) {
        self.iop_coupled_enabled = true;
        self.iop_timeslice_due = false;
        self.scheduler
            .cancel_by_kind(HardwareEventKind::IopTimeslice);
        let next = self
            .scheduler
            .current_ee_cycle
            .saturating_add(IOP_TIMESLICE_EE_CYCLES);
        self.scheduler
            .schedule_at(next, HardwareEventKind::IopTimeslice);
    }

    /// Zero-overhead EE `CACHE` (`0x2F`) invalidation hook for Phase 3b `ps2-jit` code-cache coherence.
    ///
    /// Primary clean-room sources:
    /// - `ps2tek` (`local/ps2tek/index.html` `#eecop0caches` L1044–1079, `FETCHED`): 16 KB 2-way
    ///   128-line 64B I-cache, 8 KB 2-way 64-line 64B D-cache.
    /// - `ps2sdk` (`ee/kernel/src/kernel.S` L705–823, `FETCHED`): D-cache ops `0x10` (`DXLTG`),
    ///   `0x14` (`DXWBIN`), `0x16` (`DXIN`), `0x18` (`DHWBIN`).
    /// - R5900 ISA (`SEARCH-ONLY`): I-cache invalidation ops `0x07` (`IXIN`), `0x0B` (`IHIN`), `0x0C` (`BFH`).
    #[inline]
    pub fn notify_ee_icache_invalidate(&mut self, vaddr: u32, cache_op: u8) {
        if matches!(cache_op, 0x07 | 0x0B | 0x0C) {
            self.icache_invalidate_epoch = self.icache_invalidate_epoch.wrapping_add(1);
            self.last_icache_invalidate = (vaddr, cache_op);
        }
    }

    /// Advance active `VU0`/`VU1` microprograms (using the reference interpreter) and the central
    /// hardware [`Scheduler`] by `ee_cycles`.
    #[inline]
    pub fn step_timers(&mut self, ee_cycles: u32) {
        let mut interp = VuInterpreterRunner;
        self.step_timers_with_vu(ee_cycles, &mut interp);
    }

    /// Advance active `VU0`/`VU1` microprograms via a monomorphized [`VuMicroRunner`] and the
    /// central hardware [`Scheduler`] by `ee_cycles`, dispatching due `EeTimer`, `IopTimer`,
    /// `DMAC`, `GIF`, `CDVD`, `SPU2`, `HBlank`, `VBlank`, and `IopTimeslice` events.
    #[inline]
    pub fn step_timers_with_vu<R: VuMicroRunner>(&mut self, ee_cycles: u32, vu_runner: &mut R) {
        self.last_vu0_m_bit_hit = false;
        if self.is_mtvu_async_routing() && self.is_d2_path3_active() {
            self.enter_mtvu_d2_fence();
        }
        let fenced_now = self.mtvu_d2_paced;
        if let Some(ref mut mtvu) = self.mtvu {
            mtvu.record_ee_cycles(u64::from(ee_cycles), fenced_now);
        }
        let mtvu_async = self.is_mtvu_async_routing();
        if self.vu0.running || (!mtvu_async && self.vu1.running) {
            let vu0_was_running = self.vu0.running;
            let vu1_was_running = !mtvu_async && self.vu1.running;
            let mut vu1_kicked_path1 = false;
            // Both VU0 and VU1 run at `294.912 MHz` (1:1 with the EE core; `ps2tek` `#vuarchitecture`, `FETCHED`).
            let mut rem0 = ee_cycles;
            while rem0 > 0 && self.vu0.running && !self.vu0.xgkick_stall {
                let (vu0_code, rest) = self.vu_mem.split_at_mut(0x4000);
                let io0 = VuMicroIo {
                    vif_top: 0,
                    vif_itop: self.vif0.itop,
                    is_vu1: false,
                };
                let (ran, out0) = vu_runner.run_vu_cycles(
                    VuUnit::Vu0,
                    &mut self.vu0,
                    &vu0_code[..0x1000],
                    &mut rest[..0x1000],
                    self.vu0_code_epoch,
                    io0,
                    rem0,
                );
                if out0.m_bit_hit {
                    self.last_vu0_m_bit_hit = true;
                }
                if ran == 0 {
                    break;
                }
                rem0 = rem0.saturating_sub(ran);
            }

            if !mtvu_async {
                let mut rem1 = ee_cycles;
                while rem1 > 0 && self.vu1.running && !self.vu1.xgkick_stall {
                    let (_, vu1_half) = self.vu_mem.split_at_mut(0x8000);
                    let (vu1_code, vu1_data) = vu1_half.split_at_mut(0x4000);
                    let io1 = VuMicroIo {
                        vif_top: self.vif1.top,
                        vif_itop: self.vif1.itop,
                        is_vu1: true,
                    };
                    let (ran, outcome) = vu_runner.run_vu_cycles(
                        VuUnit::Vu1,
                        &mut self.vu1,
                        vu1_code,
                        vu1_data,
                        self.vu1_code_epoch,
                        io1,
                        rem1,
                    );
                    if let Some(addr) = outcome.xgkick_addr {
                        let should_stall = self.gif.kick_path1_xgkick(addr);
                        if should_stall && self.vu1.running {
                            self.vu1.xgkick_stall = true;
                        }
                        vu1_kicked_path1 = true;
                    }
                    if ran == 0 {
                        break;
                    }
                    rem1 = rem1.saturating_sub(ran);
                }
            }

            if vu1_kicked_path1 {
                self.schedule_gif_tick_if_needed();
            }
            if (vu0_was_running && !self.vu0.running) || (vu1_was_running && !self.vu1.running) {
                self.step_vifs();
                self.schedule_dmac_tick_if_needed();
            }
        }
        if mtvu_async {
            self.poll_mtvu_nonblocking();
        }
        self.advance_scheduler_only(ee_cycles);
        if self.mtvu_d2_paced && self.can_exit_mtvu_d2_fence() {
            self.exit_mtvu_d2_fence();
        }
    }

    /// Advance the central hardware [`Scheduler`] by `ee_cycles` and dispatch all due events
    /// without stepping `VU0`/`VU1` (used by [`Self::step_timers_with_vu`] and batched `VU0` interlock).
    #[inline]
    pub(crate) fn advance_scheduler_only(&mut self, ee_cycles: u32) {
        self.scheduler.advance(u64::from(ee_cycles));
        while let Some(event) = self.scheduler.pop_due_event() {
            match event.kind {
                HardwareEventKind::IopTimeslice => {
                    if self.iop_coupled_enabled {
                        self.iop_timeslice_due = true;
                        let next = event.trigger_cycle.saturating_add(IOP_TIMESLICE_EE_CYCLES);
                        self.scheduler
                            .schedule_at(next, HardwareEventKind::IopTimeslice);
                    }
                }
                HardwareEventKind::DmacChannelComplete(ch) => {
                    self.dmac.complete_channel(usize::from(ch));
                    if usize::from(ch) == dmac::dmac_ch::FROM_SPR {
                        self.schedule_dmac_tick_at_if_needed(event.trigger_cycle + 2);
                    }
                }
                HardwareEventKind::DmacTick => {
                    self.dmac_tick_scheduled = false;
                    let progressed = self.tick_dmac_once();
                    if self.pending_gs_recorder.is_some() {
                        self.try_attach_pending_gs_recorder_if_quiescent();
                    }
                    let next_cycle = event.trigger_cycle + 2;
                    if !self.dmac_tick_scheduled && progressed && self.can_any_fifo_dma_progress() {
                        self.dmac_tick_scheduled = true;
                        self.scheduler
                            .schedule_at(next_cycle, HardwareEventKind::DmacTick);
                    }
                    self.schedule_gif_tick_at_if_needed(next_cycle);
                }
                HardwareEventKind::GifTick => {
                    self.gif_tick_scheduled = false;
                    let mtvu_async = self.is_mtvu_async_routing();
                    if self.pending_gs_recorder.is_some() {
                        self.try_attach_pending_gs_recorder_before_gif_step(mtvu_async);
                    }
                    let vu1_slice = if mtvu_async {
                        None
                    } else {
                        Some(&self.vu_mem[0xC000..0x10000])
                    };
                    let outcome =
                        self.gif
                            .step_with_vu1_mem(vu1_slice, &mut self.gs, &mut self.intc);
                    if outcome.path1_stall_released {
                        self.vu1.xgkick_stall = false;
                    }
                    if mtvu_async {
                        self.poll_mtvu_nonblocking();
                        self.publish_mtvu_gif_flags();
                    }
                    if self.pending_gs_recorder.is_some() {
                        self.try_attach_pending_gs_recorder_if_quiescent();
                    }
                    if outcome.progressed {
                        let next_cycle = event.trigger_cycle + 2;
                        self.step_vifs();
                        self.schedule_dmac_tick_at_if_needed(next_cycle);
                        let vu1_slice_after = if self.is_mtvu_async_routing() {
                            None
                        } else {
                            Some(&self.vu_mem[0xC000..0x10000])
                        };
                        if !self.gif_tick_scheduled
                            && self.gif.can_step_with_vu1_mem(&self.gs, vu1_slice_after)
                        {
                            self.gif_tick_scheduled = true;
                            self.scheduler
                                .schedule_at(next_cycle, HardwareEventKind::GifTick);
                        } else if !self.gif_tick_scheduled && self.gs.is_mtgs_active() {
                            self.gs.flush_mtgs_batch();
                        }
                    } else if self.gs.is_mtgs_active() {
                        self.gs.flush_mtgs_batch();
                    }
                }
                HardwareEventKind::CdvdNcmdComplete => {
                    self.cdvd.set_trace_cycle(event.trigger_cycle);
                    match self.cdvd.complete_pending_ncmd() {
                        ps2_cdvd::NcmdStepOutcome::Idle => {}
                        ps2_cdvd::NcmdStepOutcome::Completed { has_error } => {
                            if has_error {
                                // Cleanly disarm any pre-armed Ch 3 transfer on NoDisc / read error so
                                // `CHCR.24` never remains permanently wedged (`cdvdman.c` L4333, L5620).
                                self.abort_cdvd_dma_if_armed();
                            }
                            self.iop_intc.raise_irq(IopIrqFlags::CDVD);
                        }
                        ps2_cdvd::NcmdStepOutcome::DataStaged => {
                            // Data-read N-commands (`ReadCd`, `ReadDvd`, `GetToc`) keep `N_STATUS = BUSY`
                            // and defer `IRQ2` (`CDVD`) until IOP DMA Ch 3 drains `staged_remaining()` to 0
                            // inside `try_run_cdvd_dma()`.
                            let _ = self.try_run_cdvd_dma();
                        }
                    }
                }
                HardwareEventKind::Spu2Batch => {
                    self.sync_spu2();
                    let next = event.trigger_cycle.saturating_add(SPU2_BATCH_EE_CYCLES);
                    self.scheduler
                        .schedule_at(next, HardwareEventKind::Spu2Batch);
                }
                HardwareEventKind::HBlank => {
                    self.timers
                        .on_hblank(event.trigger_cycle, &mut self.intc, &mut self.scheduler);
                    self.iop_timers
                        .on_hblank(event.trigger_cycle, &mut self.iop_intc);
                    self.gs.on_hblank();
                    if (self.gs.imr & (1 << 10)) == 0 {
                        self.intc.raise_irq(IntcFlags::GS);
                    }
                    let next = event
                        .trigger_cycle
                        .saturating_add(self.scheduler.hblank_ee_cycles());
                    self.scheduler.schedule_at(next, HardwareEventKind::HBlank);
                }
                HardwareEventKind::VBlankStart => {
                    if self.is_mtvu_async_routing() {
                        self.sync_mtvu_if_inflight(MtvuSyncReason::VBlank);
                    }
                    self.timers.on_vblank_start(
                        event.trigger_cycle,
                        &mut self.intc,
                        &mut self.scheduler,
                    );
                    self.gs.on_vblank_start();
                    if self.pending_gs_recorder.is_some() {
                        self.try_attach_pending_gs_recorder_at_vblank();
                    }
                    if (self.gs.imr & (1 << 11)) == 0 {
                        self.intc.raise_irq(IntcFlags::GS);
                    }
                    self.intc.raise_irq(IntcFlags::VBLANK_START);
                    self.iop_intc.raise_irq(IopIrqFlags::VBLANK_START);
                    let next = event
                        .trigger_cycle
                        .saturating_add(self.scheduler.vblank_ee_cycles());
                    self.scheduler
                        .schedule_at(next, HardwareEventKind::VBlankEnd);
                }
                HardwareEventKind::VBlankEnd => {
                    self.timers.on_vblank_end(
                        event.trigger_cycle,
                        &mut self.intc,
                        &mut self.scheduler,
                    );
                    self.intc.raise_irq(IntcFlags::VBLANK_END);
                    self.iop_intc.raise_irq(IopIrqFlags::VBLANK_END);
                    let next = event
                        .trigger_cycle
                        .saturating_add(self.scheduler.active_frame_ee_cycles());
                    self.scheduler
                        .schedule_at(next, HardwareEventKind::VBlankStart);
                }
                HardwareEventKind::EeTimer(idx) => {
                    self.timers.on_timer_event(
                        usize::from(idx),
                        event.trigger_cycle,
                        &mut self.intc,
                        &mut self.scheduler,
                    );
                }
                HardwareEventKind::IopTimer(idx) => {
                    self.iop_timers.on_timer_event(
                        usize::from(idx),
                        event.trigger_cycle,
                        &mut self.iop_intc,
                        &mut self.scheduler,
                    );
                }
            }
        }
    }

    /// Advance both `VIF0` and `VIF1` decoders/FIFOs and forward `INT` interrupts to `INTC`.
    #[inline]
    pub fn step_vifs(&mut self) {
        let (vu0_half, _vu1_half) = self.vu_mem.split_at_mut(0x8000);
        let (vu0_code_space, vu0_data_space) = vu0_half.split_at_mut(0x4000);

        if self.vif0.step(
            &mut self.vu0,
            &mut vu0_code_space[..0x1000],
            &mut vu0_data_space[..0x1000],
            None,
        ) {
            self.intc.raise_irq(IntcFlags::VIF0);
        }
        if self.vif0.take_micro_mem_written() {
            self.vu0_code_epoch = self.vu0_code_epoch.wrapping_add(1);
        }
        if self.is_mtvu_async_routing() {
            self.poll_mtvu_nonblocking();
            return;
        }
        if !self.mtvu_fenced_staged_words.is_empty() {
            let _ = self.drain_fenced_staged_words_into_vif1();
        }
        let (_, vu1_half) = self.vu_mem.split_at_mut(0x8000);
        let (vu1_micro, vu1_data) = vu1_half.split_at_mut(0x4000);
        if self
            .vif1
            .step(&mut self.vu1, vu1_micro, vu1_data, Some(&mut self.gif))
        {
            self.intc.raise_irq(IntcFlags::VIF1);
        }
        if self.vif1.take_micro_mem_written() {
            self.vu1_code_epoch = self.vu1_code_epoch.wrapping_add(1);
        }
    }

    /// Return `true` if IOP DMA Ch 9 (`SIF0`, `IOP -> EE`) can advance on the next BUSCLK beat.
    #[inline]
    fn iop_sif0_can_step(&self) -> bool {
        if (self.iop_dmac.dmacen & 1) == 0 || !self.iop_dmac.is_channel_enabled(9) {
            return false;
        }
        let ch9 = &self.iop_dmac.channels[9];
        if (ch9.chcr & (1 << 24)) == 0 {
            return false;
        }
        match self.iop_dmac.sif0_state.phase {
            IopSifDmaPhase::Idle => false,
            IopSifDmaPhase::ReadTag => {
                let extra_tag = (ch9.chcr & (1 << 8)) != 0;
                !extra_tag || self.sif.sif0_free() >= 4
            }
            IopSifDmaPhase::TransferData => {
                let st = self.iop_dmac.sif0_state;
                (st.words_left == 0 && st.pad_left == 0) || self.sif.sif0_free() > 0
            }
        }
    }

    /// Advance IOP DMA Ch 9 (`SIF0`, `IOP -> EE`) by at most 1 tag or 4 words (`1` QWC).
    fn step_iop_sif0(&mut self) -> bool {
        if (self.iop_dmac.dmacen & 1) == 0 || !self.iop_dmac.is_channel_enabled(9) {
            return false;
        }
        let chcr = self.iop_dmac.channels[9].chcr;
        if (chcr & (1 << 24)) == 0 {
            self.iop_dmac.sif0_state = IopSifDmaState::default();
            return false;
        }
        match self.iop_dmac.sif0_state.phase {
            IopSifDmaPhase::Idle => false,
            IopSifDmaPhase::ReadTag => {
                let extra_tag = (chcr & (1 << 8)) != 0;
                if extra_tag && self.sif.sif0_free() < 4 {
                    return false;
                }
                let tadr = self.iop_dmac.channels[9].tadr;
                let off0 = (tadr as usize) & (IOP_RAM_SIZE - 4);
                let off1 = (tadr.wrapping_add(4) as usize) & (IOP_RAM_SIZE - 4);
                let w0 = read_le_u32(&self.iop_ram, off0);
                let w1 = read_le_u32(&self.iop_ram, off1);
                if extra_tag {
                    let off2 = (tadr.wrapping_add(8) as usize) & (IOP_RAM_SIZE - 4);
                    let off3 = (tadr.wrapping_add(12) as usize) & (IOP_RAM_SIZE - 4);
                    let w2 = read_le_u32(&self.iop_ram, off2);
                    let w3 = read_le_u32(&self.iop_ram, off3);
                    let _ = self.sif.sif0_push_word(w2);
                    let _ = self.sif.sif0_push_word(w3);
                    let _ = self.sif.sif0_push_word(0);
                    let _ = self.sif.sif0_push_word(0);
                    self.iop_dmac.channels[9].tadr = tadr.wrapping_add(16) & 0x00FF_FFFF;
                } else {
                    self.iop_dmac.channels[9].tadr = tadr.wrapping_add(8) & 0x00FF_FFFF;
                }

                let addr = w0 & 0x00FF_FFFF;
                let tag_irq = (w0 & (1 << 30)) != 0;
                let tag_end = (w0 & (1 << 31)) != 0;
                let words = w1 & 0x00FF_FFFF;
                let pad = ((4 - (words & 3)) & 3) as u8;
                self.iop_dmac.channels[9].madr = addr;
                self.iop_dmac.sif0_state = IopSifDmaState {
                    phase: IopSifDmaPhase::TransferData,
                    words_left: words,
                    pad_left: pad,
                    tag_irq,
                    tag_end,
                };
                if words == 0 && pad == 0 {
                    self.finish_iop_sif_tag(9);
                }
                true
            }
            IopSifDmaPhase::TransferData => {
                let mut st = self.iop_dmac.sif0_state;
                if st.words_left == 0 && st.pad_left == 0 {
                    self.finish_iop_sif_tag(9);
                    return true;
                }
                let mut pushed = 0u32;
                let mut madr = self.iop_dmac.channels[9].madr;
                while pushed < 4
                    && self.sif.sif0_free() > 0
                    && (st.words_left > 0 || st.pad_left > 0)
                {
                    if st.words_left > 0 {
                        let off = (madr as usize) & (IOP_RAM_SIZE - 4);
                        let w = read_le_u32(&self.iop_ram, off);
                        let _ = self.sif.sif0_push_word(w);
                        madr = madr.wrapping_add(4) & 0x00FF_FFFF;
                        st.words_left -= 1;
                    } else {
                        let _ = self.sif.sif0_push_word(0);
                        st.pad_left -= 1;
                    }
                    pushed += 1;
                }
                if pushed == 0 {
                    return false;
                }
                self.iop_dmac.channels[9].madr = madr;
                self.iop_dmac.sif0_state = st;
                if st.words_left == 0 && st.pad_left == 0 {
                    self.finish_iop_sif_tag(9);
                }
                true
            }
        }
    }

    /// Return `true` if IOP DMA Ch 10 (`SIF1`, `EE -> IOP`) can advance on the next BUSCLK beat.
    #[inline]
    fn iop_sif1_can_step(&self) -> bool {
        if (self.iop_dmac.dmacen & 1) == 0 || !self.iop_dmac.is_channel_enabled(10) {
            return false;
        }
        let ch10 = &self.iop_dmac.channels[10];
        if (ch10.chcr & (1 << 24)) == 0 {
            return false;
        }
        match self.iop_dmac.sif1_state.phase {
            IopSifDmaPhase::Idle => false,
            IopSifDmaPhase::ReadTag => self.sif.sif1_len() >= 4,
            IopSifDmaPhase::TransferData => {
                let st = self.iop_dmac.sif1_state;
                (st.words_left == 0 && st.pad_left == 0) || self.sif.sif1_len() > 0
            }
        }
    }

    /// Advance IOP DMA Ch 10 (`SIF1`, `EE -> IOP`) by at most 1 tag or 4 words (`1` QWC).
    fn step_iop_sif1(&mut self) -> bool {
        if (self.iop_dmac.dmacen & 1) == 0 || !self.iop_dmac.is_channel_enabled(10) {
            return false;
        }
        let chcr = self.iop_dmac.channels[10].chcr;
        if (chcr & (1 << 24)) == 0 {
            self.iop_dmac.sif1_state = IopSifDmaState::default();
            return false;
        }
        match self.iop_dmac.sif1_state.phase {
            IopSifDmaPhase::Idle => false,
            IopSifDmaPhase::ReadTag => {
                // Every EE -> SIF1 beat is 128-bit (4 words): retail EE `KERNEL` `SifSetDma`
                // (`CHCR = 0x0184`, `TTE = 0`) places `[iop_addr | flags, iop_words, _, _]` in a
                // full 16-byte quadword ahead of the payload quadwords. Discard upper words `w2, w3`.
                if self.sif.sif1_len() < 4 {
                    return false;
                }
                let sif1_fifo_before = self.sif.sif1_len() as u8;
                let (Some(w0), Some(w1), Some(w2), Some(w3)) = (
                    self.sif.sif1_pop_word(),
                    self.sif.sif1_pop_word(),
                    self.sif.sif1_pop_word(),
                    self.sif.sif1_pop_word(),
                ) else {
                    return false;
                };
                let raw_addr = w0 & 0x00FF_FFFF;
                let tag_irq = (w0 & (1 << 30)) != 0;
                let tag_end = (w0 & (1 << 31)) != 0;
                let words = w1 & 0x00FF_FFFF;
                let pad = ((4 - (words & 3)) & 3) as u8;
                if let Some(ref mut trace) = self.sif_trace {
                    trace.record(
                        self.scheduler.current_ee_cycle,
                        SifTraceKind::IopSif1ReadTag {
                            w0,
                            w1,
                            w2,
                            w3,
                            madr: raw_addr,
                            words_left: words,
                            pad_left: pad,
                            tag_irq,
                            tag_end,
                            sif1_fifo_before,
                            sif1_fifo_after: self.sif.sif1_len() as u8,
                            anomalous: SifTraceLog::is_anomalous_read_tag(raw_addr, words),
                        },
                    );
                }
                if words > MAX_VALID_IOP_SIF1_WORDS {
                    // Fail-fast guard: a word count exceeding the entire 2 MiB IOP RAM indicates
                    // `SIF1` stream desync. Halt `Ch 10` immediately without modifying IOP RAM.
                    self.pending_sif1_tag_error = Some(InvalidIopSif1TagError {
                        ee_cycle: self.scheduler.current_ee_cycle,
                        w0,
                        w1,
                        w2,
                        w3,
                        raw_madr: raw_addr,
                        words,
                    });
                    self.iop_dmac.channels[10].chcr &= !(1 << 24);
                    self.iop_dmac.sif1_state = IopSifDmaState::default();
                    return false;
                }
                let masked_addr = raw_addr & 0x001F_FFFC;
                if (raw_addr & 3) != 0 || raw_addr >= IOP_RAM_VALID_ADDR_LIMIT {
                    match self.iop_sif1_addr_diag {
                        Some(ref mut diag) => {
                            diag.count = diag.count.saturating_add(1);
                        }
                        None => {
                            self.iop_sif1_addr_diag = Some(IopSif1AddrDiagnostic {
                                count: 1,
                                first_ee_cycle: self.scheduler.current_ee_cycle,
                                first_w0: w0,
                                first_w1: w1,
                                first_w2: w2,
                                first_w3: w3,
                                first_raw_madr: raw_addr,
                                first_masked_madr: masked_addr,
                                first_words: words,
                            });
                        }
                    }
                }
                self.iop_dmac.channels[10].madr = masked_addr;
                self.iop_dmac.sif1_state = IopSifDmaState {
                    phase: IopSifDmaPhase::TransferData,
                    words_left: words,
                    pad_left: pad,
                    tag_irq,
                    tag_end,
                };
                if words == 0 && pad == 0 {
                    self.finish_iop_sif_tag(10);
                }
                true
            }
            IopSifDmaPhase::TransferData => {
                let mut st = self.iop_dmac.sif1_state;
                if st.words_left == 0 && st.pad_left == 0 {
                    self.finish_iop_sif_tag(10);
                    return true;
                }
                let mut popped = 0u32;
                let mut data_popped = 0u32;
                let mut pad_popped = 0u8;
                let mut madr = self.iop_dmac.channels[10].madr;
                while popped < 4 && (st.words_left > 0 || st.pad_left > 0) {
                    let Some(w) = self.sif.sif1_pop_word() else {
                        break;
                    };
                    if st.words_left > 0 {
                        let off = (madr as usize) & (IOP_RAM_SIZE - 4);
                        write_le_u32(&mut self.iop_ram, off, w);
                        self.mark_iop_ram_smc_dirty(off as u32);
                        madr = madr.wrapping_add(4) & 0x00FF_FFFF;
                        st.words_left -= 1;
                        data_popped += 1;
                    } else {
                        st.pad_left -= 1;
                        pad_popped += 1;
                    }
                    popped += 1;
                }
                if popped == 0 {
                    return false;
                }
                if let Some(ref mut trace) = self.sif_trace {
                    trace.account_iop_sif1_words_consumed(data_popped, pad_popped);
                }
                self.iop_dmac.channels[10].madr = madr;
                self.iop_dmac.sif1_state = st;
                if st.words_left == 0 && st.pad_left == 0 {
                    self.finish_iop_sif_tag(10);
                }
                true
            }
        }
    }

    #[inline]
    fn finish_iop_sif_tag(&mut self, ch: usize) {
        let st = if ch == 9 {
            self.iop_dmac.sif0_state
        } else {
            self.iop_dmac.sif1_state
        };
        if st.tag_irq && self.iop_dmac.raise_channel_irq(ch, true) {
            self.iop_intc.raise_irq(IopIrqFlags::DMA);
        }
        if st.tag_end {
            self.iop_dmac.channels[ch].chcr &= !(1 << 24);
            if ch == 9 {
                self.iop_dmac.sif0_state = IopSifDmaState::default();
            } else {
                self.iop_dmac.sif1_state = IopSifDmaState::default();
            }
            if self.iop_dmac.raise_channel_irq(ch, false) {
                self.iop_intc.raise_irq(IopIrqFlags::DMA);
            }
        } else if ch == 9 {
            self.iop_dmac.sif0_state.phase = IopSifDmaPhase::ReadTag;
        } else {
            self.iop_dmac.sif1_state.phase = IopSifDmaPhase::ReadTag;
        }
        if ch == 10 {
            if let Some(ref mut trace) = self.sif_trace {
                let ch10 = &self.iop_dmac.channels[10];
                trace.record(
                    self.scheduler.current_ee_cycle,
                    SifTraceKind::IopSif1TagDone {
                        madr: ch10.madr,
                        tag_irq: st.tag_irq,
                        tag_end: st.tag_end,
                        chcr_after: ch10.chcr,
                        sif1_fifo: self.sif.sif1_len() as u8,
                    },
                );
            }
        }
    }

    /// Execute IOP DMA Ch 11 (`SIO2in`: IOP RAM -> `Sio2Controller` TX FIFO) when enabled & armed.
    fn try_run_sio2_dma_in(&mut self) {
        if (self.iop_dmac.dmacen & 1) == 0 || !self.iop_dmac.is_channel_enabled(11) {
            return;
        }
        let ch11 = self.iop_dmac.channels[11];
        if (ch11.chcr & (1 << 24)) == 0 {
            return;
        }
        let mode = (ch11.chcr >> 9) & 3;
        let raw_blk = ch11.bcr & 0xFFFF;
        let blk_size = if raw_blk == 0 { 0x1_0000 } else { raw_blk };
        let blk_count = if mode == 0 {
            1
        } else {
            (ch11.bcr >> 16) & 0xFFFF
        };
        let total_words = blk_size
            .saturating_mul(blk_count)
            .min((sio2::SIO2_FIFO_CAPACITY / 4) as u32);
        let mut madr = ch11.madr;
        for _ in 0..total_words {
            let off = (madr as usize) & (IOP_RAM_SIZE - 4);
            for b in 0..4usize {
                self.sio2.push_tx_byte(self.iop_ram[off + b]);
            }
            madr = madr.wrapping_add(4) & 0x00FF_FFFF;
        }
        self.iop_dmac.channels[11].madr = madr;
        self.iop_dmac.channels[11].bcr &= 0xFFFF;
        self.iop_dmac.channels[11].chcr &= !(1 << 24);
        if self.iop_dmac.raise_channel_irq(11, false) {
            self.iop_intc.raise_irq(IopIrqFlags::DMA);
        }
    }

    /// Execute IOP DMA Ch 12 (`SIO2out`: `Sio2Controller` RX FIFO -> IOP RAM) once a batch has
    /// produced RX data (`force_after_batch == true` right after `SIO2_CTRL.0` executes a batch,
    /// or `rx_available() > 0` if armed after the batch).
    fn try_run_sio2_dma_out(&mut self, force_after_batch: bool) {
        if (self.iop_dmac.dmacen & 1) == 0 || !self.iop_dmac.is_channel_enabled(12) {
            return;
        }
        let ch12 = self.iop_dmac.channels[12];
        if (ch12.chcr & (1 << 24)) == 0 {
            return;
        }
        if !force_after_batch && self.sio2.rx_available() == 0 {
            return;
        }
        let mode = (ch12.chcr >> 9) & 3;
        let raw_blk = ch12.bcr & 0xFFFF;
        let blk_size = if raw_blk == 0 { 0x1_0000 } else { raw_blk };
        let blk_count = if mode == 0 {
            1
        } else {
            (ch12.bcr >> 16) & 0xFFFF
        };
        let total_words = blk_size
            .saturating_mul(blk_count)
            .min((IOP_RAM_SIZE / 4) as u32);
        let mut madr = ch12.madr;
        for _ in 0..total_words {
            let off = (madr as usize) & (IOP_RAM_SIZE - 4);
            for b in 0..4usize {
                self.iop_ram[off + b] = self.sio2.pop_rx_byte();
            }
            self.mark_iop_ram_smc_dirty(off as u32);
            madr = madr.wrapping_add(4) & 0x00FF_FFFF;
        }
        self.iop_dmac.channels[12].madr = madr;
        self.iop_dmac.channels[12].bcr &= 0xFFFF;
        self.iop_dmac.channels[12].chcr &= !(1 << 24);
        if self.iop_dmac.raise_channel_irq(12, false) {
            self.iop_intc.raise_irq(IopIrqFlags::DMA);
        }
    }

    /// Disarm IOP DMA Ch 3 (`CDVD`) without modifying IOP RAM when an N-command aborts (`BREAK`)
    /// or fails (`NoDisc` / `IPI`).
    #[inline]
    fn abort_cdvd_dma_if_armed(&mut self) {
        let ch3 = self.iop_dmac.channels[3];
        if (ch3.chcr & (1 << 24)) != 0 {
            self.iop_dmac.channels[3].chcr &= !(1 << 24);
            let rem = self.cdvd.staged_remaining();
            self.cdvd.record_dma3_event(
                self.scheduler.current_ee_cycle,
                ps2_cdvd::CdvdDma3TraceKind::Abort,
                ch3.madr,
                ch3.bcr,
                ch3.chcr,
                0,
                rem,
                false,
            );
        }
    }

    /// Execute IOP DMA Ch 3 (`CDVD` `0x1F80_10B0`: `CdvdController` staged sector/ToC buffer -> IOP RAM)
    /// when globally enabled, channel-enabled in `DPCR.15`, armed (`CHCR.24 == 1`), and staged data is ready.
    ///
    /// Primary clean-room sources (`FETCHED`):
    /// - `ps2tek` (`local/ps2tek/index.html` `#iopdma` L3976, L3990–4029, L4060, L4081–4118).
    /// - `ps2sdk` (`iop/cdvd/cdvdman/src/cdvdman.c` L5566–5648, L5991–6077): `cdvdman_setdma3`
    ///   pre-arms `CHCR(3) = 0x4100_0200` (`DIR = 0`, `MOD = 1` Slice, `STR = 1`) before writing `N_CMD`,
    ///   and `intrh_dma_3` re-arms `CHCR(3)` for subsequent chunks without issuing a new N-command.
    fn try_run_cdvd_dma(&mut self) -> bool {
        if (self.iop_dmac.dmacen & 1) == 0 || !self.iop_dmac.is_channel_enabled(3) {
            return false;
        }
        let ch3 = self.iop_dmac.channels[3];
        if (ch3.chcr & (1 << 24)) == 0 {
            return false;
        }
        let mode = (ch3.chcr >> 9) & 3;
        if (ch3.chcr & 1) != 0 || mode > 1 {
            return false;
        }
        if self.cdvd.staged_remaining() == 0 {
            return false;
        }

        let raw_blk = ch3.bcr & 0xFFFF;
        let blk_size = if raw_blk == 0 { 0x1_0000 } else { raw_blk };
        let blk_count = if mode == 0 {
            1
        } else {
            (ch3.bcr >> 16) & 0xFFFF
        };
        let total_words = blk_size
            .saturating_mul(blk_count)
            .min((IOP_RAM_SIZE / 4) as u32);
        let step_bytes = if (ch3.chcr & 2) != 0 {
            (-4i32) as u32
        } else {
            4
        };

        let mut madr = ch3.madr;
        for _ in 0..total_words {
            let word = self.cdvd.read_dma_word().unwrap_or(0);
            let off = (madr as usize) & (IOP_RAM_SIZE - 4);
            write_le_u32(&mut self.iop_ram, off, word);
            self.mark_iop_ram_smc_dirty(off as u32);
            madr = madr.wrapping_add(step_bytes) & 0x00FF_FFFF;
        }

        self.iop_dmac.channels[3].madr = madr;
        self.iop_dmac.channels[3].bcr &= 0xFFFF;
        self.iop_dmac.channels[3].chcr &= !(1 << 24);
        let irq3 = self.iop_dmac.raise_channel_irq(3, false);
        if irq3 {
            self.iop_intc.raise_irq(IopIrqFlags::DMA);
        }
        let rem = self.cdvd.staged_remaining();
        let now = self.scheduler.current_ee_cycle;
        self.cdvd.record_dma3_event(
            now,
            ps2_cdvd::CdvdDma3TraceKind::Transfer,
            ch3.madr,
            ch3.bcr,
            ch3.chcr,
            total_words,
            rem,
            irq3,
        );
        if rem == 0 {
            self.cdvd.set_trace_cycle(now);
            if self.cdvd.finish_data_ncmd_if_drained() {
                self.iop_intc.raise_irq(IopIrqFlags::CDVD);
            }
        }
        true
    }

    /// Advance [`Self::spu2`] up to `self.scheduler.current_ee_cycle` in exact `6,144`-EE-cycle
    /// (`48 kHz`) quanta, servicing pending ADMA double-buffer refills and propagating `IRQ9`.
    ///
    /// Invariant: NEVER invoked from MMIO read handlers (reads stay strictly pure `&self`);
    /// called only from `HardwareEventKind::Spu2Batch`, SPU2 MMIO writes, and IOP DMA Ch 4/7 starts.
    fn sync_spu2(&mut self) {
        let now = self.scheduler.current_ee_cycle;
        let elapsed = now.saturating_sub(self.spu2_last_ee_cycle);
        let samples = elapsed / SPU2_SAMPLE_EE_CYCLES;
        if samples == 0 {
            return;
        }
        self.spu2_last_ee_cycle = self
            .spu2_last_ee_cycle
            .saturating_add(samples.saturating_mul(SPU2_SAMPLE_EE_CYCLES));
        let mut remaining = samples.min(u64::from(ps2_spu2::MAX_STEP_SAMPLES));
        while remaining > 0 {
            let chunk = remaining.min(128) as u32;
            if self.spu2.step_samples(chunk) {
                self.iop_intc.raise_irq(IopIrqFlags::SPU2);
            }
            self.try_run_spu2_dma(0);
            self.try_run_spu2_dma(1);
            remaining -= u64::from(chunk);
        }
    }

    /// Execute or advance IOP DMA Ch 4 (`core_idx = 0`, Core 0) or Ch 7 (`core_idx = 1`, Core 1)
    /// when globally enabled, channel-enabled in `DPCR`/`DPCR2`, and armed (`CHCR.24 == 1`).
    fn try_run_spu2_dma(&mut self, core_idx: usize) {
        if core_idx >= 2 {
            return;
        }
        let ch = if core_idx == 0 { 4 } else { 7 };
        if (self.iop_dmac.dmacen & 1) == 0 || !self.iop_dmac.is_channel_enabled(ch) {
            return;
        }
        let chcr = self.iop_dmac.channels[ch].chcr;
        if (chcr & (1 << 24)) == 0 {
            return;
        }
        let dir_iop_to_spu = (chcr & 1) != 0;

        // AutoDMA streaming write (`ADMAS` bit `core_idx`): pace 1024-byte blocks into MEMIN double buffers.
        if dir_iop_to_spu && self.spu2.cores[core_idx].is_adma_write_active() {
            let mut madr = self.iop_dmac.channels[ch].madr;
            let mut words_left = self.iop_dmac.spu2_words_left[core_idx];
            // Bounded to at most 2 double-buffer slots per refill pass.
            for _ in 0..2 {
                if words_left == 0 || !self.spu2.adma_needs_block(core_idx) {
                    break;
                }
                let mut block = [0u16; ADMA_BLOCK_HALFWORDS];
                let block_words = words_left.min((ADMA_BLOCK_HALFWORDS / 2) as u32) as usize;
                for w_idx in 0..block_words {
                    let off = (madr as usize) & (IOP_RAM_SIZE - 4);
                    let w = read_le_u32(&self.iop_ram, off);
                    block[w_idx * 2] = (w & 0xFFFF) as u16;
                    block[w_idx * 2 + 1] = (w >> 16) as u16;
                    madr = madr.wrapping_add(4) & 0x00FF_FFFF;
                }
                if self.spu2.adma_push_block(core_idx, &block) {
                    self.iop_intc.raise_irq(IopIrqFlags::SPU2);
                }
                words_left -= block_words as u32;
            }
            self.iop_dmac.channels[ch].madr = madr;
            self.iop_dmac.spu2_words_left[core_idx] = words_left;
            if words_left == 0 {
                self.iop_dmac.channels[ch].bcr &= 0xFFFF;
                self.iop_dmac.channels[ch].chcr &= !(1 << 24);
                if self.iop_dmac.raise_channel_irq(ch, false) {
                    self.iop_intc.raise_irq(IopIrqFlags::DMA);
                }
            }
            return;
        }

        // Normal / Slice Voice DMA (`IOP <-> SPU2 RAM` via `TSA`) or ADMA read.
        let total_words = self.iop_dmac.spu2_words_left[core_idx].min((IOP_RAM_SIZE / 4) as u32);
        let mut madr = self.iop_dmac.channels[ch].madr;
        let mut irq_edge = false;
        if dir_iop_to_spu {
            for _ in 0..total_words {
                let off = (madr as usize) & (IOP_RAM_SIZE - 4);
                let w = read_le_u32(&self.iop_ram, off);
                irq_edge |= self.spu2.dma_write_halfword(core_idx, (w & 0xFFFF) as u16);
                irq_edge |= self.spu2.dma_write_halfword(core_idx, (w >> 16) as u16);
                madr = madr.wrapping_add(4) & 0x00FF_FFFF;
            }
        } else {
            for _ in 0..total_words {
                let (lo, e0) = self.spu2.dma_read_halfword(core_idx);
                let (hi, e1) = self.spu2.dma_read_halfword(core_idx);
                irq_edge |= e0 || e1;
                let w = u32::from(lo) | (u32::from(hi) << 16);
                let off = (madr as usize) & (IOP_RAM_SIZE - 4);
                write_le_u32(&mut self.iop_ram, off, w);
                self.mark_iop_ram_smc_dirty(off as u32);
                madr = madr.wrapping_add(4) & 0x00FF_FFFF;
            }
        }
        if irq_edge {
            self.iop_intc.raise_irq(IopIrqFlags::SPU2);
        }
        self.iop_dmac.channels[ch].madr = madr;
        self.iop_dmac.spu2_words_left[core_idx] = 0;
        self.iop_dmac.channels[ch].bcr &= 0xFFFF;
        self.iop_dmac.channels[ch].chcr &= !(1 << 24);
        self.spu2.mark_voice_dma_complete(core_idx);
        if self.iop_dmac.raise_channel_irq(ch, false) {
            self.iop_intc.raise_irq(IopIrqFlags::DMA);
        }
    }

    /// Check if IOP DMA Ch 4 or Ch 7 is armed & enabled, syncing SPU2 before starting if so.
    fn maybe_wake_spu2_dmas(&mut self) {
        if (self.iop_dmac.dmacen & 1) == 0 {
            return;
        }
        let c0_ready = self.iop_dmac.is_channel_enabled(4)
            && (self.iop_dmac.channels[4].chcr & (1 << 24)) != 0;
        let c1_ready = self.iop_dmac.is_channel_enabled(7)
            && (self.iop_dmac.channels[7].chcr & (1 << 24)) != 0;
        if c0_ready || c1_ready {
            self.sync_spu2();
            if c0_ready {
                self.try_run_spu2_dma(0);
            }
            if c1_ready {
                self.try_run_spu2_dma(1);
            }
        }
    }

    /// Advance any active incremental `IPU` command, asserting `IntcFlags::IPU` on completion.
    #[inline]
    fn step_ipu(&mut self) -> bool {
        match self.ipu.step() {
            IpuStepResult::Idle => false,
            IpuStepResult::InProgress { progressed } => progressed,
            IpuStepResult::Completed => {
                self.intc.raise_irq(IntcFlags::IPU);
                true
            }
        }
    }

    /// Advance scheduler-driven peripheral DMAC channels (`VIF0`, `VIF1`, `GIF`, `fromIPU`, `toIPU`,
    /// `SIF0`, `SIF1`) and active `IPU` decoding by 1 BUSCLK beat.
    #[inline]
    fn tick_dmac_once(&mut self) -> bool {
        let mut progressed = false;
        progressed |= self.dmac.step_vif_channel(
            dmac::dmac_ch::VIF0,
            &mut self.vif0,
            &mut self.gs,
            &mut self.ram,
            &mut self.scratchpad,
        );
        if self.is_mtvu_async_routing() && self.is_d2_path3_active() {
            self.enter_mtvu_d2_fence();
        }
        if self.is_mtvu_async_routing() {
            if let Some(mut mtvu) = self.mtvu.take() {
                let d1_was_active = self.dmac.is_channel_active(dmac::dmac_ch::VIF1);
                let mut sink = MtvuDmaSink {
                    handle: &mut mtvu,
                    pushed_any: false,
                };
                let d1_prog = self.dmac.step_vif_channel_with_sink(
                    dmac::dmac_ch::VIF1,
                    &mut sink,
                    self.vif1.fdr,
                    &mut self.gs,
                    &mut self.ram,
                    &mut self.scratchpad,
                );
                let pushed_any = sink.pushed_any;
                let d1_still_active = self.dmac.is_channel_active(dmac::dmac_ch::VIF1);
                if pushed_any && d1_was_active && !d1_still_active {
                    mtvu.wake_worker_burst();
                }
                self.mtvu = Some(mtvu);
                progressed |= d1_prog;
            }
        } else {
            if !self.mtvu_fenced_staged_words.is_empty() {
                progressed |= self.drain_fenced_staged_words_into_vif1();
            }
            if self.mtvu_fenced_staged_words.is_empty() {
                progressed |= self.dmac.step_vif_channel(
                    dmac::dmac_ch::VIF1,
                    &mut self.vif1,
                    &mut self.gs,
                    &mut self.ram,
                    &mut self.scratchpad,
                );
            }
        }
        let d2_prog = self
            .dmac
            .step_gif_channel(&mut self.gif, &self.ram, &self.scratchpad);
        if d2_prog && self.is_mtvu_async_routing() {
            self.publish_mtvu_gif_flags();
        }
        progressed |= d2_prog;
        progressed |= self
            .dmac
            .step_to_ipu_channel(&mut self.ipu, &self.ram, &self.scratchpad);
        progressed |= self.step_ipu();
        progressed |=
            self.dmac
                .step_from_ipu_channel(&mut self.ipu, &mut self.ram, &mut self.scratchpad);
        progressed |= self.step_ipu();
        progressed |= self.step_iop_sif0();
        progressed |=
            self.dmac
                .step_sif0_channel(&mut self.sif, &mut self.ram, &mut self.scratchpad);
        let d6_was_active =
            self.sif_trace.is_some() && self.dmac.is_channel_active(dmac::dmac_ch::SIF1);
        progressed |= self
            .dmac
            .step_sif1_channel(&mut self.sif, &self.ram, &self.scratchpad);
        if self.sif_trace.is_some() {
            self.record_ee_d6_step_trace(d6_was_active);
        }
        progressed |= self.step_iop_sif1();
        self.step_vifs();
        progressed
    }

    #[inline]
    fn can_any_fifo_dma_progress(&self) -> bool {
        let vif1_can_step = if self.is_mtvu_async_routing() {
            if let Some(ref mtvu) = self.mtvu {
                let sink = MtvuQuerySink(mtvu);
                self.dmac.vif_channel_can_step_with_sink(
                    dmac::dmac_ch::VIF1,
                    &sink,
                    self.vif1.fdr,
                    &self.gs,
                )
            } else {
                false
            }
        } else if !self.mtvu_fenced_staged_words.is_empty() {
            self.vif1.can_accept_qwc()
        } else {
            self.dmac
                .vif_channel_can_step(dmac::dmac_ch::VIF1, &self.vif1, &self.gs)
        };
        self.dmac
            .vif_channel_can_step(dmac::dmac_ch::VIF0, &self.vif0, &self.gs)
            || vif1_can_step
            || self.dmac.gif_channel_can_step(&self.gif)
            || self.dmac.from_ipu_channel_can_step(&self.ipu)
            || self.dmac.to_ipu_channel_can_step(&self.ipu)
            || self.ipu.can_step()
            || self.iop_sif0_can_step()
            || self.dmac.sif0_channel_can_step(&self.sif)
            || self.dmac.sif1_channel_can_step(&self.sif)
            || self.iop_sif1_can_step()
    }

    /// Schedule the next BUSCLK `DmacTick` if an active `VIF`/`GIF` DMA can currently make progress.
    #[inline]
    pub(crate) fn schedule_dmac_tick_if_needed(&mut self) {
        self.schedule_dmac_tick_at_if_needed(self.scheduler.current_ee_cycle.saturating_add(2));
    }

    #[inline]
    fn schedule_dmac_tick_at_if_needed(&mut self, trigger_cycle: u64) {
        if !self.dmac_tick_scheduled && self.can_any_fifo_dma_progress() {
            self.dmac_tick_scheduled = true;
            self.scheduler
                .schedule_at(trigger_cycle, HardwareEventKind::DmacTick);
        }
    }

    /// Schedule the next BUSCLK `GifTick` if `GIF` currently has unblocked work for `GS`.
    #[inline]
    fn schedule_gif_tick_if_needed(&mut self) {
        self.schedule_gif_tick_at_if_needed(self.scheduler.current_ee_cycle.saturating_add(2));
    }

    #[inline]
    fn schedule_gif_tick_at_if_needed(&mut self, trigger_cycle: u64) {
        let vu1_slice = if self.is_mtvu_async_routing() {
            None
        } else {
            Some(&self.vu_mem[0xC000..0x10000])
        };
        if !self.gif_tick_scheduled && self.gif.can_step_with_vu1_mem(&self.gs, vu1_slice) {
            self.gif_tick_scheduled = true;
            self.scheduler
                .schedule_at(trigger_cycle, HardwareEventKind::GifTick);
        }
    }

    /// Execute a single `COP2` macro-mode instruction on `self.vu0`.
    #[inline]
    pub fn exec_vu0_macro(&mut self, instr: u32) {
        exec_macro_op(&mut self.vu0, &mut self.vu_mem[0x4000..0x5000], instr);
    }

    /// Start `VU0` microprogram execution at `start_tpc` (8-byte LIW instruction index).
    #[inline]
    pub fn start_vu0_micro(&mut self, start_tpc: u16) {
        self.vu0.start_micro(start_tpc, VU0_TPC_MASK);
    }

    /// Start `VU1` microprogram execution at `start_tpc` (8-byte LIW instruction index).
    #[inline]
    pub fn start_vu1_micro(&mut self, start_tpc: u16) {
        self.vu1.start_micro(start_tpc, VU1_TPC_MASK);
    }

    /// Read a 32-bit `COP2` control register (`vi00..vi31`) via `CFC2`.
    #[inline]
    pub const fn read_cfc2(&self, reg: usize) -> u32 {
        match reg & 0x1F {
            0 => 0,
            r @ 1..=15 => self.vu0.vi[r] as u32,
            16 => self.vu0.status_flag as u32,
            17 => self.vu0.mac_flag as u32,
            18 => self.vu0.clip_flag & 0x00FF_FFFF,
            19 => VU_REVISION_ID,
            20 => self.vu0.r & 0x007F_FFFF,
            21 => self.vu0.i,
            22 => self.vu0.q,
            23 => 0,
            24 => self.vu0.fbrst_ctrl as u32,
            25 => 0,
            26 => self.vu0.tpc as u32,
            27 => self.vu0.cmsar0 as u32,
            28 => 0,
            29 => (self.vu0.running as u32) | ((self.vu1.running as u32) << 8),
            30 => 0,
            31 => self.vu1.cmsar1 as u32,
            _ => 0,
        }
    }

    /// Write a 32-bit `COP2` control register (`vi00..vi31`) via `CTC2`.
    #[inline]
    pub fn write_ctc2(&mut self, reg: usize, val: u32) {
        match reg & 0x1F {
            0 => {}
            r @ 1..=15 => self.vu0.vi[r] = val as u16,
            16 => {
                let sticky = (val as u16) & 0x0FC0;
                self.vu0.status_flag = (self.vu0.status_flag & 0x003F) | sticky;
            }
            17 => {}
            18 => {
                self.vu0.clip_flag = val & 0x00FF_FFFF;
                self.vu0.pipeline.set_clip_flag(val);
            }
            19 => {}
            20 => self.vu0.r = val & 0x007F_FFFF,
            21 => self.vu0.i = val,
            22 => {
                self.vu0.q = val;
                self.vu0.pipeline.fdiv_cycles = 0;
            }
            23 => {}
            24 => self.vu0.fbrst_ctrl = (val as u16) & 0x0C0C,
            25 | 26 => {}
            27 => self.vu0.cmsar0 = val as u16,
            28 => {
                if (val & 0x0001) != 0 {
                    self.vu0.running = false;
                }
                if (val & 0x0002) != 0 {
                    self.vu0.reset_unit();
                }
                if (val & 0x0300) != 0 {
                    if self.is_mtvu_async_routing() {
                        if let Some(mut mtvu) = self.mtvu.take() {
                            let gif = &mut self.gif;
                            let gs = &mut self.gs;
                            let intc = &mut self.intc;
                            let dmac = &mut self.dmac;
                            let ram = &self.ram;
                            let scratchpad = &self.scratchpad;
                            let res = mtvu.push_vu1_fbrst(val as u16, |m| {
                                Self::pump_mtvu_gif_fields(
                                    m, gif, gs, intc, dmac, ram, scratchpad, true,
                                )
                                .0
                            });
                            self.mtvu = Some(mtvu);
                            if let Err(err) = res {
                                self.record_mtvu_error(err);
                            }
                            self.sync_mtvu_reason(MtvuSyncReason::Vif1Control);
                        }
                    } else {
                        if (val & 0x0100) != 0 {
                            self.vu1.running = false;
                        }
                        if (val & 0x0200) != 0 {
                            self.vu1.reset_unit();
                        }
                    }
                }
                if (val & 0x0303) != 0 {
                    self.step_vifs();
                    self.schedule_dmac_tick_if_needed();
                }
            }
            29 | 30 => {}
            31 => {
                self.vu1.cmsar1 = val as u16;
                if self.is_mtvu_async_routing() {
                    if let Some(mut mtvu) = self.mtvu.take() {
                        let gif = &mut self.gif;
                        let gs = &mut self.gs;
                        let intc = &mut self.intc;
                        let dmac = &mut self.dmac;
                        let ram = &self.ram;
                        let scratchpad = &self.scratchpad;
                        let res = mtvu.push_start_vu1_cmsar1(val as u16, |m| {
                            Self::pump_mtvu_gif_fields(
                                m, gif, gs, intc, dmac, ram, scratchpad, true,
                            )
                            .0
                        });
                        self.mtvu = Some(mtvu);
                        if let Err(err) = res {
                            self.record_mtvu_error(err);
                        }
                    }
                } else if !self.vu1.running {
                    self.start_vu1_micro(val as u16);
                }
            }
            _ => {}
        }
    }

    #[cold]
    fn read_mmio8(&mut self, paddr: u32) -> u8 {
        if (0x1E00_0000..=0x1E7F_FFFF).contains(&paddr) {
            return self.read_ext_rom_byte(paddr);
        }
        if (0x1A00_0000..=0x1A00_001F).contains(&paddr) {
            return self.early_dve.read8(paddr - 0x1A00_0000);
        }
        if (0x1F40_2000..=0x1F40_203F).contains(&paddr) {
            return self.ee_read_cdvd8(paddr);
        }
        if (0x1F80_1460..=0x1F80_147F).contains(&paddr) {
            return self.dev9.read8(paddr - 0x1F80_1460);
        }
        if matches!(paddr, 0x1F80_3800 | 0x1F80_3801) {
            return 0;
        }
        match paddr & !3 {
            0x1000_0000..=0x1000_1FFF
            | 0x1000_2000..=0x1000_203F
            | 0x1000_3000..=0x1000_30FF
            | 0x1000_3800..=0x1000_39FF
            | 0x1000_3C00..=0x1000_3DFF
            | 0x1000_4000..=0x1000_6FFF
            | 0x1000_8000..=0x1000_E060
            | 0x1000_F000
            | 0x1000_F010
            | 0x1000_F100
            | 0x1000_F110
            | 0x1000_F120
            | 0x1000_F130
            | 0x1000_F140
            | 0x1000_F150
            | 0x1000_F180
            | 0x1000_F1C0
            | 0x1000_F200..=0x1000_F260
            | 0x1000_F400..=0x1000_F4F0
            | 0x1000_F500
            | 0x1000_F510
            | 0x1000_F520
            | 0x1000_F590
            | 0x1200_0000..=0x1200_1FFF
            | 0x1D00_0000..=0x1D00_006F
            | 0x1F80_1400..=0x1F80_1423
            | 0x1F80_3204
            | 0x1F80_3218 => {
                let shift = (paddr & 3) * 8;
                ((self.read_mmio32(paddr & !3) >> shift) & 0xFF) as u8
            }
            _ => {
                self.record_unimplemented_ee_reg(paddr, 1, false, 0);
                0
            }
        }
    }

    #[cold]
    fn read_mmio16(&mut self, paddr: u32) -> u16 {
        if (0x1E00_0000..=0x1E7F_FFFF).contains(&paddr) {
            return self.read_ext_rom16(paddr);
        }
        if (0x1A00_0000..=0x1A00_001F).contains(&paddr) {
            return self.early_dve.read16(paddr - 0x1A00_0000);
        }
        if (0x1F40_2000..=0x1F40_203E).contains(&paddr) {
            let lo = u16::from(self.ee_read_cdvd8(paddr));
            let hi = u16::from(self.ee_read_cdvd8(paddr.wrapping_add(1)));
            return lo | (hi << 8);
        }
        if paddr == 0x1F80_3800 {
            // Retail PS2 EXP2 `BoardID` (`0x1F80_3800`, 16-bit read by `KERNEL` DECI2 banner
            // `CPUID=%x, BoardID=%x, ROMGEN=%04x-%04x, %dM`; unpopulated `0` on retail consoles,
            // `ps2sdk` `common/include/iop_mmio_hwport.h` `exp2_r2`, `FETCHED`).
            return 0;
        }
        if (0x1F80_1460..=0x1F80_147F).contains(&paddr) {
            return self.dev9.read16(paddr - 0x1F80_1460);
        }
        match paddr & !3 {
            0x1000_0000..=0x1000_1FFF
            | 0x1000_2000..=0x1000_203F
            | 0x1000_3000..=0x1000_30FF
            | 0x1000_3800..=0x1000_39FF
            | 0x1000_3C00..=0x1000_3DFF
            | 0x1000_4000..=0x1000_6FFF
            | 0x1000_8000..=0x1000_E060
            | 0x1000_F000
            | 0x1000_F010
            | 0x1000_F100
            | 0x1000_F110
            | 0x1000_F120
            | 0x1000_F130
            | 0x1000_F140
            | 0x1000_F150
            | 0x1000_F180
            | 0x1000_F1C0
            | 0x1000_F200..=0x1000_F260
            | 0x1000_F400..=0x1000_F4F0
            | 0x1000_F500
            | 0x1000_F510
            | 0x1000_F520
            | 0x1000_F590
            | 0x1200_0000..=0x1200_1FFF
            | 0x1D00_0000..=0x1D00_006F
            | 0x1F80_1400..=0x1F80_1423
            | 0x1F80_3204
            | 0x1F80_3218 => {
                let shift = (paddr & 2) * 8;
                ((self.read_mmio32(paddr & !3) >> shift) & 0xFFFF) as u16
            }
            _ => {
                self.record_unimplemented_ee_reg(paddr, 2, false, 0);
                0
            }
        }
    }

    #[cold]
    fn read_mmio32(&mut self, paddr: u32) -> u32 {
        if (0x1E00_0000..=0x1E7F_FFFF).contains(&paddr) {
            return self.read_ext_rom32(paddr);
        }
        match paddr {
            0x1000_0000..=0x1000_1FFF => self
                .timers
                .read32_at(paddr, self.scheduler.current_ee_cycle),
            0x1000_2000..=0x1000_203F => self.ipu.read32(paddr),
            0x1000_3000..=0x1000_30FF => {
                if self.is_mtvu_async_routing() {
                    self.sync_mtvu_if_inflight(MtvuSyncReason::GifPath3OrReg);
                }
                self.gif.read32(paddr, self.gs.busdir_gs_to_ee())
            }
            0x1000_3800..=0x1000_39FF => self.vif0.read32(paddr),
            0x1000_3C00..=0x1000_3DFF => {
                if self.is_mtvu_async_routing() {
                    self.sync_mtvu_unless_idle(MtvuSyncReason::Vif1RegRead);
                }
                self.vif1.read32(paddr)
            }
            0x1000_4000..=0x1000_5FFF => 0,
            0x1000_6000..=0x1000_6FFF => {
                if self.gs.busdir_gs_to_ee() {
                    self.record_unimplemented_ee_reg(paddr, 4, false, 0);
                }
                0
            }
            0x1000_7000..=0x1000_700C => {
                let val = self.ipu.pop_out_fifo_u32();
                let _ = self.step_ipu();
                self.schedule_dmac_tick_if_needed();
                val
            }
            0x1000_8000..=0x1000_E060 | 0x1000_F500 | 0x1000_F510 | 0x1000_F520 | 0x1000_F590 => {
                let val = self.dmac.read32(paddr);
                if paddr == 0x1000_C400 && self.sif_trace.is_some() {
                    self.record_ee_d6_chcr_read(val);
                }
                val
            }
            0x1000_F000 => {
                if self.is_mtvu_async_routing() {
                    self.poll_mtvu_nonblocking();
                }
                self.intc.read_stat()
            }
            0x1000_F010 => self.intc.read_mask(),
            0x1000_F100 => self.sio.lcr,
            0x1000_F110 => self.sio.lsr,
            0x1000_F120 => self.sio.ier,
            0x1000_F130 => self.sio.isr,
            0x1000_F140 => self.sio.fcr,
            0x1000_F150 => self.sio.bgr,
            0x1000_F180 => 0,
            0x1000_F1C0 => self.sio.rxfifo,
            0x1000_F200..=0x1000_F260 => self.sif.read32_ee(paddr),
            0x1000_F400..=0x1000_F4F0 if (paddr & 0xF) == 0 => self.rdram_mch.read32(paddr),
            0x1200_0000..=0x1200_1FFF => {
                if self.is_mtvu_async_routing() {
                    self.sync_mtvu_if_inflight(MtvuSyncReason::GsPrivileged);
                }
                self.gs.read32(paddr)
            }
            0x1A00_0000..=0x1A00_001F => self.early_dve.read32(paddr - 0x1A00_0000),
            0x1D00_0000..=0x1D00_006F => self.sif.read32_iop(paddr),
            0x1F40_2000..=0x1F40_203C => {
                let b0 = u32::from(self.ee_read_cdvd8(paddr));
                let b1 = u32::from(self.ee_read_cdvd8(paddr.wrapping_add(1)));
                let b2 = u32::from(self.ee_read_cdvd8(paddr.wrapping_add(2)));
                let b3 = u32::from(self.ee_read_cdvd8(paddr.wrapping_add(3)));
                b0 | (b1 << 8) | (b2 << 16) | (b3 << 24)
            }
            0x1F80_1400..=0x1F80_1423 => {
                self.iop_ssbusc.ssbus_ext[((paddr - 0x1F80_1400) >> 2) as usize]
            }
            0x1F80_1460..=0x1F80_147F => self.dev9.read32(paddr - 0x1F80_1460),
            0x1F80_3204 => u32::from(self.board_info),
            0x1F80_3218 => u32::from(self.dve_latch),
            0x1F80_3800 => 0,
            _ => {
                self.record_unimplemented_ee_reg(paddr, 4, false, 0);
                0
            }
        }
    }

    #[cold]
    fn read_mmio64(&mut self, paddr: u32) -> u64 {
        match paddr {
            0x1000_2000..=0x1000_203F => self.ipu.read64(paddr),
            0x1000_7000 | 0x1000_7008 => {
                let val = self.ipu.pop_out_fifo_u64();
                let _ = self.step_ipu();
                self.schedule_dmac_tick_if_needed();
                val
            }
            0x1200_0000..=0x1200_1FFF => {
                if self.is_mtvu_async_routing() {
                    self.sync_mtvu_if_inflight(MtvuSyncReason::GsPrivileged);
                }
                self.gs.read64(paddr)
            }
            _ => {
                let lo = u64::from(self.read_mmio32(paddr));
                let hi = u64::from(self.read_mmio32(paddr.wrapping_add(4)));
                lo | (hi << 32)
            }
        }
    }

    #[cold]
    fn write_mmio8(&mut self, paddr: u32, val: u8) {
        if (0x1E00_0000..=0x1E7F_FFFF).contains(&paddr) {
            tracing::debug!(
                paddr = format_args!("0x{paddr:08X}"),
                "EE ignored write8 to extended ROM window"
            );
            return;
        }
        if (0x1A00_0000..=0x1A00_001F).contains(&paddr) {
            self.early_dve.write8(paddr - 0x1A00_0000, val);
            return;
        }
        if (0x1F40_2000..=0x1F40_203F).contains(&paddr) {
            self.ee_write_cdvd8(paddr, val);
            return;
        }
        if (0x1F80_1460..=0x1F80_147F).contains(&paddr) {
            self.dev9.write8(paddr - 0x1F80_1460, val);
            return;
        }
        self.write_ee_subword_mmio(paddr, u32::from(val), 0xFF, 1);
    }

    #[cold]
    fn write_mmio16(&mut self, paddr: u32, val: u16) {
        if (0x1E00_0000..=0x1E7F_FFFF).contains(&paddr) {
            tracing::debug!(
                paddr = format_args!("0x{paddr:08X}"),
                "EE ignored write16 to extended ROM window"
            );
            return;
        }
        if (0x1A00_0000..=0x1A00_001F).contains(&paddr) {
            self.early_dve.write16(paddr - 0x1A00_0000, val);
            return;
        }
        if (0x1F40_2000..=0x1F40_203E).contains(&paddr) {
            self.ee_write_cdvd8(paddr, (val & 0xFF) as u8);
            self.ee_write_cdvd8(paddr.wrapping_add(1), (val >> 8) as u8);
            return;
        }
        if (0x1F80_1460..=0x1F80_147F).contains(&paddr) {
            self.dev9.write16(paddr - 0x1F80_1460, val);
            return;
        }
        self.write_ee_subword_mmio(paddr, u32::from(val), 0xFFFF, 2);
    }

    /// Dispatch a sub-word (`8`-bit or `16`-bit) EE MMIO write into the enclosing 32-bit register
    /// slot with exact little-endian byte-lane shifting and W1C/W1T-safe merging.
    #[cold]
    fn write_ee_subword_mmio(&mut self, paddr: u32, val: u32, lane_mask: u32, width: u8) {
        let aligned = paddr & !3;
        let shift = (paddr & 3) * 8;
        let shifted_val = val << shift;
        let shifted_mask = lane_mask << shift;

        match aligned {
            // `KPUTCHAR` / `SIO_TXFIFO`: only byte 0 emits a serial console character.
            0x1000_F180 => {
                if (paddr & 3) == 0 {
                    self.stdout_buffer.push((val & 0xFF) as u8);
                }
            }
            // Write-1-to-Clear / Write-1-to-Toggle / Write-1-to-Set / write-only trigger registers:
            // shift into the target byte lane and keep untouched lanes zero (never RMW).
            0x1000_2000
            | 0x1000_3000
            | 0x1000_3010
            | 0x1000_3810
            | 0x1000_3C10
            | 0x1000_4000..=0x1000_6FFF
            | 0x1000_7010..=0x1000_701C
            | 0x1000_E010
            | 0x1000_F000
            | 0x1000_F010
            | 0x1000_F130
            | 0x1000_F220
            | 0x1000_F230
            | 0x1000_F240
            | 0x1200_1000
            | 0x1D00_0020..=0x1D00_0043 => {
                self.write_mmio32(aligned, shifted_val);
            }
            // EE Timer `TN_MODE` (`0x1000_0010`, `0x0810`, `0x1010`, `0x1810`):
            // bits `0..=9` are R/W config while bits `10..=11` (`EQUF`/`OVFF`) are W1C.
            // Mask W1C bits to `0` in readback so sub-word writes to byte 0 never clear flags.
            0x1000_0010 | 0x1000_0810 | 0x1000_1010 | 0x1000_1810 => {
                let cur = self.read_mmio32(aligned) & !0x0000_0C00;
                let merged = (cur & !shifted_mask) | shifted_val;
                self.write_mmio32(aligned, merged);
            }
            // Standard 32-bit R/W EE MMIO registers (including `Dn_CHCR` byte 1 `STR`, `MADR`,
            // `QWC`, `D_CTRL`, `TIMn_COUNT`/`COMP`/`HOLD`, `SIO`, `SIF_MSCOM`, `MCH`, `GS`, `SSBUS2`).
            0x1000_0000..=0x1000_1FFF
            | 0x1000_2004..=0x1000_203F
            | 0x1000_3004..=0x1000_30FF
            | 0x1000_3800..=0x1000_39FF
            | 0x1000_3C00..=0x1000_3DFF
            | 0x1000_8000..=0x1000_E060
            | 0x1000_F100
            | 0x1000_F110
            | 0x1000_F120
            | 0x1000_F140
            | 0x1000_F150
            | 0x1000_F1C0
            | 0x1000_F200..=0x1000_F260
            | 0x1000_F500
            | 0x1000_F510
            | 0x1000_F520
            | 0x1000_F590
            | 0x1200_0000..=0x1200_1FFF
            | 0x1D00_0000..=0x1D00_006F
            | 0x1F80_1400..=0x1F80_1423
            | 0x1F80_3218 => {
                let cur = self.read_mmio32(aligned);
                let merged = (cur & !shifted_mask) | shifted_val;
                self.write_mmio32(aligned, merged);
            }
            0x1000_F400..=0x1000_F4F0 if (aligned & 0xF) == 0 => {
                let cur = self.read_mmio32(aligned);
                let merged = (cur & !shifted_mask) | shifted_val;
                self.write_mmio32(aligned, merged);
            }
            _ => self.record_unimplemented_ee_reg(paddr, width, true, val),
        }
    }

    #[cold]
    fn write_mmio32(&mut self, paddr: u32, val: u32) {
        if (0x1E00_0000..=0x1E7F_FFFF).contains(&paddr) {
            tracing::debug!(
                paddr = format_args!("0x{paddr:08X}"),
                "EE ignored write32 to extended ROM window"
            );
            return;
        }
        match paddr {
            0x1000_0000..=0x1000_1FFF => self.timers.write32_at(
                paddr,
                val,
                self.scheduler.current_ee_cycle,
                &mut self.intc,
                &mut self.scheduler,
            ),
            0x1000_2000..=0x1000_203F => match paddr & 0x3C {
                0x00 => match self.ipu.write_cmd(val) {
                    IpuCmdOutcome::Completed => {
                        self.intc.raise_irq(IntcFlags::IPU);
                        self.schedule_dmac_tick_if_needed();
                    }
                    IpuCmdOutcome::Pending => {
                        self.schedule_dmac_tick_if_needed();
                    }
                    IpuCmdOutcome::UnimplementedOpcode(_) => {
                        self.record_unimplemented_ee_reg(paddr, 4, true, val);
                    }
                },
                0x10 => {
                    if self.ipu.write_ctrl(val) {
                        self.intc.raise_irq(IntcFlags::IPU);
                    }
                    self.schedule_dmac_tick_if_needed();
                }
                _ => {}
            },
            0x1000_3000..=0x1000_30FF => {
                let is_ctrl = (paddr & 0xFF) == 0;
                let is_reset = is_ctrl && (val & 1) != 0;
                let is_unpause = is_ctrl && !is_reset && (val & (1 << 3)) == 0;
                let was_paused = self.gif.is_paused();
                let path3_dma_ongoing = self.dmac.is_channel_active(dmac::dmac_ch::GIF);

                if self.is_mtvu_async_routing() && was_paused && is_unpause {
                    // Blocker #3B fix: clear `GIF_CTRL.PSE` before syncing `MTVU` so a saturated
                    // `MtvuGifRing` accumulated while `GIF` was paused drains instead of deadlocking.
                    self.gif.write32(paddr, val, path3_dma_ongoing);
                    self.publish_mtvu_gif_flags();
                    self.sync_mtvu_if_inflight(MtvuSyncReason::GifPath3OrReg);
                } else if self.is_mtvu_async_routing()
                    && (was_paused || self.gs.signal_stalled())
                    && is_reset
                {
                    // Blocker #3B fix: `GIF_CTRL.RST = 1` on a paused or `SIGNAL`-stalled `GIF`
                    // resets `GIF` first and discards pre-reset `MtvuGifRing` events during sync
                    // so Thread 2 unblocks without leaking pre-reset packets to `GS`.
                    self.gif.write32(paddr, val, path3_dma_ongoing);
                    self.publish_mtvu_gif_flags();
                    let _ = self.sync_mtvu_discard_gif(MtvuSyncReason::GifPath3OrReg);
                    self.vu1.xgkick_stall = false;
                    self.gif.reset();
                    self.publish_mtvu_gif_flags();
                } else {
                    if self.is_mtvu_async_routing() {
                        self.sync_mtvu_if_inflight(MtvuSyncReason::GifPath3OrReg);
                    }
                    if is_reset {
                        self.vu1.xgkick_stall = false;
                    }
                    self.gif.write32(paddr, val, path3_dma_ongoing);
                    self.publish_mtvu_gif_flags();
                }
                self.step_vifs();
                self.schedule_dmac_tick_if_needed();
                self.schedule_gif_tick_if_needed();
            }
            0x1000_3800..=0x1000_39FF => {
                self.vif0.write32(paddr, val);
                self.step_vifs();
                self.schedule_dmac_tick_if_needed();
            }
            0x1000_3C00..=0x1000_3DFF => {
                if self.is_mtvu_async_routing() {
                    if let Some(mut mtvu) = self.mtvu.take() {
                        let needs_sync = (paddr & 0x03F0) == 0x000
                            || ((paddr & 0x03F0) == 0x010 && (val & 0x07) != 0);
                        let gif = &mut self.gif;
                        let gs = &mut self.gs;
                        let intc = &mut self.intc;
                        let dmac = &mut self.dmac;
                        let ram = &self.ram;
                        let scratchpad = &self.scratchpad;
                        let res = mtvu.push_vif1_reg(paddr, val, true, |m| {
                            Self::pump_mtvu_gif_fields(
                                m, gif, gs, intc, dmac, ram, scratchpad, true,
                            )
                            .0
                        });
                        self.mtvu = Some(mtvu);
                        if let Err(err) = res {
                            self.record_mtvu_error(err);
                        }
                        if needs_sync {
                            self.sync_mtvu_reason(MtvuSyncReason::Vif1Control);
                        } else {
                            self.poll_mtvu_nonblocking();
                        }
                        self.schedule_dmac_tick_if_needed();
                        self.schedule_gif_tick_if_needed();
                    }
                } else {
                    self.vif1.write32(paddr, val);
                    if (paddr & 0x03F0) == 0x010 && (val & 0x01) != 0 {
                        self.mtvu_fenced_staged_words.clear();
                    }
                    self.step_vifs();
                    self.schedule_dmac_tick_if_needed();
                    self.schedule_gif_tick_if_needed();
                }
            }
            0x1000_4000..=0x1000_4FFF => {
                let _ = self.vif0.push_cpu_fifo_word(val);
                self.step_vifs();
                self.schedule_dmac_tick_if_needed();
            }
            0x1000_5000..=0x1000_5FFF => {
                if self.is_mtvu_async_routing() {
                    if let Some(mut mtvu) = self.mtvu.take() {
                        let gif = &mut self.gif;
                        let gs = &mut self.gs;
                        let intc = &mut self.intc;
                        let dmac = &mut self.dmac;
                        let ram = &self.ram;
                        let scratchpad = &self.scratchpad;
                        let res = mtvu.push_vif1_word(val, |m| {
                            Self::pump_mtvu_gif_fields(
                                m, gif, gs, intc, dmac, ram, scratchpad, true,
                            )
                            .0
                        });
                        self.mtvu = Some(mtvu);
                        if let Err(err) = res {
                            self.record_mtvu_error(err);
                        }
                        self.poll_mtvu_nonblocking();
                        self.schedule_gif_tick_if_needed();
                    }
                } else {
                    self.push_fenced_or_direct_vif1_word(val);
                    self.step_vifs();
                    self.schedule_dmac_tick_if_needed();
                    self.schedule_gif_tick_if_needed();
                }
            }
            0x1000_6000..=0x1000_6FFF => {
                if self.gs.busdir_gs_to_ee() {
                    self.record_unimplemented_ee_reg(paddr, 4, true, val);
                }
            }
            0x1000_7010..=0x1000_701C => {
                self.ipu.push_in_fifo_u32(val);
                let _ = self.step_ipu();
                self.schedule_dmac_tick_if_needed();
            }
            0x1000_8000..=0x1000_E060 | 0x1000_F500 | 0x1000_F510 | 0x1000_F520 | 0x1000_F590 => {
                if paddr == 0x1000_9000 && (val & dmac::chcr_bits::STR) != 0 {
                    if (val & dmac::chcr_bits::DIR) == 0 {
                        if self.is_mtvu_async_routing() {
                            self.sync_mtvu_reason(MtvuSyncReason::D1Readback);
                        }
                        self.gs
                            .sync_mtgs_if_inflight(MtgsSyncReason::LocalToHostReadback);
                    } else if self.mtvu_d2_paced && self.can_exit_mtvu_d2_fence() {
                        self.exit_mtvu_d2_fence();
                    }
                } else if self.is_mtvu_async_routing()
                    && paddr == 0x1000_A000
                    && (val & dmac::chcr_bits::STR) != 0
                {
                    self.enter_mtvu_d2_fence();
                }
                self.dmac.write32(
                    paddr,
                    val,
                    &mut self.ram,
                    &mut self.scratchpad,
                    &mut self.scheduler,
                );
                if self.is_mtvu_async_routing() && self.is_d2_path3_active() {
                    self.enter_mtvu_d2_fence();
                }
                if self.sif_trace.is_some() && matches!(paddr, 0x1000_C400..=0x1000_C480) {
                    self.record_ee_d6_reg_write(paddr, val);
                }
                if paddr == 0x1000_A000 && self.is_mtvu_async_routing() {
                    self.publish_mtvu_gif_flags();
                }
                if (matches!(
                    paddr,
                    0x1000_8000
                        | 0x1000_9000
                        | 0x1000_A000
                        | 0x1000_B000
                        | 0x1000_B400
                        | 0x1000_C000
                        | 0x1000_C400
                ) && (val & dmac::chcr_bits::STR) != 0)
                    || matches!(paddr, 0x1000_E000 | 0x1000_F590)
                {
                    self.scheduler.cancel_by_kind(HardwareEventKind::DmacTick);
                    self.dmac_tick_scheduled = false;
                }
                self.schedule_dmac_tick_if_needed();
            }
            0x1000_F000 => self.intc.write_stat(val),
            0x1000_F010 => self.intc.write_mask(val),
            0x1000_F100 => self.sio.lcr = val,
            0x1000_F110 => self.sio.lsr = val,
            0x1000_F120 => self.sio.ier = val,
            0x1000_F130 => self.sio.isr &= !(val & 0x7),
            0x1000_F140 => self.sio.fcr = val,
            0x1000_F150 => self.sio.bgr = val,
            0x1000_F180 => self.stdout_buffer.push((val & 0xFF) as u8),
            0x1000_F1C0 => self.sio.rxfifo = val,
            0x1000_F200..=0x1000_F260 => {
                self.sif.write32_ee(paddr, val);
                if self.sif_trace.is_some() {
                    self.record_sif_reg_write(SifSide::Ee, paddr, val);
                }
                self.sif_wakeup_iop = true;
                if paddr == 0x1000_F240 {
                    self.schedule_dmac_tick_if_needed();
                }
            }
            0x1000_F400..=0x1000_F4F0 if (paddr & 0xF) == 0 => self.rdram_mch.write32(paddr, val),
            0x1200_0000..=0x1200_1FFF => {
                if self.is_mtvu_async_routing() {
                    self.sync_mtvu_if_inflight(MtvuSyncReason::GsPrivileged);
                }
                self.gs.write32(paddr, val);
                self.schedule_gif_tick_if_needed();
                self.schedule_dmac_tick_if_needed();
            }
            0x1A00_0000..=0x1A00_001F => {
                self.early_dve.write32(paddr - 0x1A00_0000, val);
            }
            0x1D00_0000..=0x1D00_006F => {
                self.sif.write32_iop(paddr, val);
                if self.sif_trace.is_some() {
                    self.record_sif_reg_write(SifSide::Ee, paddr, val);
                }
                self.sif_wakeup_iop = true;
                if (paddr & 0xFF) == 0x40 {
                    self.schedule_dmac_tick_if_needed();
                }
            }
            0x1F40_2000..=0x1F40_203C => {
                for (i, &b) in val.to_le_bytes().iter().enumerate() {
                    self.ee_write_cdvd8(paddr.wrapping_add(i as u32), b);
                }
            }
            0x1F80_1400..=0x1F80_1423 => {
                self.iop_ssbusc.ssbus_ext[((paddr - 0x1F80_1400) >> 2) as usize] = val;
            }
            0x1F80_1460..=0x1F80_147F => {
                self.dev9.write32(paddr - 0x1F80_1460, val);
            }
            0x1F80_3218 => {
                self.dve_latch = (val & 0xFF) as u8;
            }
            _ => {
                self.record_unimplemented_ee_reg(paddr, 4, true, val);
            }
        }
    }

    #[cold]
    fn write_mmio64(&mut self, paddr: u32, val: u64) {
        match paddr {
            0x1000_2000..=0x1000_203F => match paddr & 0x38 {
                0x00 => match self.ipu.write_cmd(val as u32) {
                    IpuCmdOutcome::Completed => {
                        self.intc.raise_irq(IntcFlags::IPU);
                        self.schedule_dmac_tick_if_needed();
                    }
                    IpuCmdOutcome::Pending => {
                        self.schedule_dmac_tick_if_needed();
                    }
                    IpuCmdOutcome::UnimplementedOpcode(_) => {
                        self.record_unimplemented_ee_reg(paddr, 8, true, val as u32);
                    }
                },
                0x10 => {
                    if self.ipu.write_ctrl(val as u32) {
                        self.intc.raise_irq(IntcFlags::IPU);
                    }
                    self.schedule_dmac_tick_if_needed();
                }
                _ => {}
            },
            0x1000_7010..=0x1000_7018 => {
                self.ipu.push_in_fifo_u64(val);
                let _ = self.step_ipu();
                self.schedule_dmac_tick_if_needed();
            }
            0x1200_0000..=0x1200_1FFF => {
                if self.is_mtvu_async_routing() {
                    self.sync_mtvu_if_inflight(MtvuSyncReason::GsPrivileged);
                }
                self.gs.write64(paddr, val);
                self.schedule_gif_tick_if_needed();
                self.schedule_dmac_tick_if_needed();
            }
            _ => {
                self.write_mmio32(paddr, val as u32);
                self.write_mmio32(paddr.wrapping_add(4), (val >> 32) as u32);
            }
        }
    }

    #[cold]
    fn record_unimplemented_ee_reg(&mut self, paddr: u32, width: u8, is_write: bool, value: u32) {
        tracing::warn!(
            paddr = format_args!("0x{paddr:08X}"),
            width,
            is_write,
            value = format_args!("0x{value:08X}"),
            "Unimplemented EE hardware register access"
        );
        if self.pending_ee_mmio_error.is_none() {
            self.pending_ee_mmio_error = Some(UnimplementedEeRegister {
                paddr,
                width,
                is_write,
                value,
            });
        }
    }

    // -------------------------------------------------------------------------
    // R3000A IOP Memory Map (`ps2tek` `#memorymap`)
    // - `0x0000_0000..=0x001F_FFFF` (mirrored across `0x0000_0000..=0x007F_FFFF` in KUSEG/KSEG0/KSEG1):
    //   2 MB IOP Main RAM.
    // - `0x1F80_0000..=0x1F80_03FF`: 1 KB IOP Scratchpad SRAM.
    // - `0x1FC0_0000..=0x1FFF_FFFF`: 4 MB System BIOS ROM (Read-Only).
    // - Any other IOP physical address raises `UnimplementedIopRegister`.
    // -------------------------------------------------------------------------

    /// Translate an R3000A IOP virtual address to its physical/bus address (`ps2tek` `#memorymap`).
    /// `KUSEG` (`0x0000_0000..=0x7FFF_FFFF`), `KSEG0` (`0x8000_0000..=0x9FFF_FFFF`), and
    /// `KSEG1` (`0xA000_0000..=0xBFFF_FFFF`) strip the top 3 segment bits; `KSEG2` (`0xC000_0000..=0xFFFF_FFFF`)
    /// preserves the full address (`0xFFFE_0130` Cache Control).
    #[inline(always)]
    const fn iop_translate_addr(vaddr: u32) -> u32 {
        if vaddr >= 0xC000_0000 {
            vaddr
        } else {
            vaddr & 0x1FFF_FFFF
        }
    }

    /// Read an 8-bit byte from shared SSBUS CDVD MMIO (`0x1F40_2000..=0x1F40_203F`) on EE.
    #[cold]
    fn ee_read_cdvd8(&mut self, paddr: u32) -> u8 {
        self.cdvd.set_trace_cycle(self.scheduler.current_ee_cycle);
        let offset = (paddr - 0x1F40_2000) as u8;
        match self.cdvd.read_reg(offset) {
            Ok(b) => b,
            Err(_) => {
                self.record_unimplemented_ee_reg(paddr, 1, false, 0);
                0
            }
        }
    }

    /// Write an 8-bit byte to shared SSBUS CDVD MMIO (`0x1F40_2000..=0x1F40_203F`) on EE.
    #[cold]
    fn ee_write_cdvd8(&mut self, paddr: u32, val: u8) {
        self.cdvd.set_trace_cycle(self.scheduler.current_ee_cycle);
        let offset = (paddr - 0x1F40_2000) as u8;
        match self.cdvd.write_reg(offset, val) {
            Ok(eff) => {
                if eff.cancel_ncmd {
                    self.scheduler
                        .cancel_by_kind(HardwareEventKind::CdvdNcmdComplete);
                    self.abort_cdvd_dma_if_armed();
                }
                if let Some(delay) = eff.schedule_ncmd_ee_cycles {
                    self.scheduler
                        .cancel_by_kind(HardwareEventKind::CdvdNcmdComplete);
                    self.scheduler
                        .schedule(delay, HardwareEventKind::CdvdNcmdComplete);
                }
                if eff.raise_cdvd_irq {
                    self.iop_intc.raise_irq(IopIrqFlags::CDVD);
                }
            }
            Err(_) => {
                self.record_unimplemented_ee_reg(paddr, 1, true, u32::from(val));
            }
        }
    }

    /// Read an 8-bit byte from CDVD MMIO (`0x1F40_2000..=0x1F40_203F`).
    #[cold]
    fn iop_read_cdvd8(&mut self, paddr: u32) -> u8 {
        self.cdvd.set_trace_cycle(self.scheduler.current_ee_cycle);
        let offset = (paddr - 0x1F40_2000) as u8;
        match self.cdvd.read_reg(offset) {
            Ok(b) => b,
            Err(_) => {
                self.record_unimplemented_iop_reg(paddr, 1, false, 0);
                0
            }
        }
    }

    /// Write an 8-bit byte to CDVD MMIO (`0x1F40_2000..=0x1F40_203F`), scheduling async N-command
    /// completion and asserting IOP `IRQ2` (`IopIrqFlags::CDVD`) when triggered.
    #[cold]
    fn iop_write_cdvd8(&mut self, paddr: u32, val: u8) {
        self.cdvd.set_trace_cycle(self.scheduler.current_ee_cycle);
        let offset = (paddr - 0x1F40_2000) as u8;
        match self.cdvd.write_reg(offset, val) {
            Ok(eff) => {
                if eff.cancel_ncmd {
                    self.scheduler
                        .cancel_by_kind(HardwareEventKind::CdvdNcmdComplete);
                    self.abort_cdvd_dma_if_armed();
                }
                if let Some(delay) = eff.schedule_ncmd_ee_cycles {
                    self.scheduler
                        .cancel_by_kind(HardwareEventKind::CdvdNcmdComplete);
                    self.scheduler
                        .schedule(delay, HardwareEventKind::CdvdNcmdComplete);
                }
                if eff.raise_cdvd_irq {
                    self.iop_intc.raise_irq(IopIrqFlags::CDVD);
                }
            }
            Err(_) => {
                self.record_unimplemented_iop_reg(paddr, 1, true, u32::from(val));
            }
        }
    }

    /// Read a 32-bit IOP timer register (`0x1F80_1100..=0x1F80_112F` or `0x1F80_1480..=0x1F80_14AF`).
    #[cold]
    fn iop_read_timer32(&mut self, paddr: u32) -> u32 {
        let Some((idx, reg)) = IopTimers::decode_addr(paddr) else {
            return 0;
        };
        let now = self.scheduler.current_ee_cycle;
        match reg & !3 {
            0x0 => self.iop_timers.read_count(idx, now),
            0x4 => self.iop_timers.read_mode(idx, now, &mut self.iop_intc),
            0x8 => self.iop_timers.read_target(idx),
            _ => 0,
        }
    }

    /// Read a 16-bit IOP timer register (`timrman.c` uses `lh`/`lhu` for `MODE` on all 6 timers).
    #[cold]
    fn iop_read_timer16(&mut self, paddr: u32) -> u16 {
        let Some((idx, reg)) = IopTimers::decode_addr(paddr) else {
            return 0;
        };
        let now = self.scheduler.current_ee_cycle;
        match reg & !1 {
            0x0 => (self.iop_timers.read_count(idx, now) & 0xFFFF) as u16,
            0x2 => (self.iop_timers.read_count(idx, now) >> 16) as u16,
            0x4 => (self.iop_timers.read_mode(idx, now, &mut self.iop_intc) & 0xFFFF) as u16,
            0x6 => 0,
            0x8 => (self.iop_timers.read_target(idx) & 0xFFFF) as u16,
            0xA => (self.iop_timers.read_target(idx) >> 16) as u16,
            _ => 0,
        }
    }

    /// Read an 8-bit IOP timer byte (uses pure `peek_mode` for non-zero bytes so sub-byte peeks
    /// do not double-clear `MODE` IRQ flags).
    #[cold]
    fn iop_read_timer8(&mut self, paddr: u32) -> u8 {
        let Some((idx, reg)) = IopTimers::decode_addr(paddr) else {
            return 0;
        };
        let now = self.scheduler.current_ee_cycle;
        let shift = (reg & 3) * 8;
        let word = match reg & !3 {
            0x0 => self.iop_timers.read_count(idx, now),
            0x4 => {
                if reg == 0x4 {
                    self.iop_timers.read_mode(idx, now, &mut self.iop_intc)
                } else {
                    self.iop_timers.peek_mode(idx)
                }
            }
            0x8 => self.iop_timers.read_target(idx),
            _ => 0,
        };
        ((word >> shift) & 0xFF) as u8
    }

    /// Write a 32-bit IOP timer register (`0x1F80_1100..=0x1F80_112F` or `0x1F80_1480..=0x1F80_14AF`).
    #[cold]
    fn iop_write_timer32(&mut self, paddr: u32, val: u32) {
        let Some((idx, reg)) = IopTimers::decode_addr(paddr) else {
            return;
        };
        let now = self.scheduler.current_ee_cycle;
        match reg & !3 {
            0x0 => {
                self.iop_timers
                    .write_count(idx, val, now, &mut self.iop_intc, &mut self.scheduler);
            }
            0x4 => {
                self.iop_timers
                    .write_mode(idx, val, now, &mut self.iop_intc, &mut self.scheduler);
            }
            0x8 => {
                self.iop_timers.write_target(
                    idx,
                    val,
                    now,
                    &mut self.iop_intc,
                    &mut self.scheduler,
                );
            }
            _ => {}
        }
    }

    /// Write a 16-bit IOP timer register directly without RMW reading `MODE`.
    #[cold]
    fn iop_write_timer16(&mut self, paddr: u32, val: u16) {
        let Some((idx, reg)) = IopTimers::decode_addr(paddr) else {
            return;
        };
        let now = self.scheduler.current_ee_cycle;
        match reg & !1 {
            0x0 => {
                let merged = if idx < 3 {
                    u32::from(val)
                } else {
                    (self.iop_timers.read_count(idx, now) & 0xFFFF_0000) | u32::from(val)
                };
                self.iop_timers.write_count(
                    idx,
                    merged,
                    now,
                    &mut self.iop_intc,
                    &mut self.scheduler,
                );
            }
            0x2 if idx >= 3 => {
                let merged =
                    (self.iop_timers.read_count(idx, now) & 0x0000_FFFF) | (u32::from(val) << 16);
                self.iop_timers.write_count(
                    idx,
                    merged,
                    now,
                    &mut self.iop_intc,
                    &mut self.scheduler,
                );
            }
            0x4 => {
                self.iop_timers.write_mode(
                    idx,
                    u32::from(val),
                    now,
                    &mut self.iop_intc,
                    &mut self.scheduler,
                );
            }
            0x8 => {
                let merged = if idx < 3 {
                    u32::from(val)
                } else {
                    (self.iop_timers.read_target(idx) & 0xFFFF_0000) | u32::from(val)
                };
                self.iop_timers.write_target(
                    idx,
                    merged,
                    now,
                    &mut self.iop_intc,
                    &mut self.scheduler,
                );
            }
            0xA if idx >= 3 => {
                let merged =
                    (self.iop_timers.read_target(idx) & 0x0000_FFFF) | (u32::from(val) << 16);
                self.iop_timers.write_target(
                    idx,
                    merged,
                    now,
                    &mut self.iop_intc,
                    &mut self.scheduler,
                );
            }
            _ => {}
        }
    }

    /// Write an 8-bit IOP timer register byte without triggering spurious `MODE` flag clears.
    #[cold]
    fn iop_write_timer8(&mut self, paddr: u32, val: u8) {
        let Some((idx, reg)) = IopTimers::decode_addr(paddr) else {
            return;
        };
        let now = self.scheduler.current_ee_cycle;
        let shift = (reg & 3) * 8;
        let mask = !(0xFFu32 << shift);
        match reg & !3 {
            0x0 => {
                let cur = self.iop_timers.read_count(idx, now);
                let next = (cur & mask) | (u32::from(val) << shift);
                self.iop_timers.write_count(
                    idx,
                    next,
                    now,
                    &mut self.iop_intc,
                    &mut self.scheduler,
                );
            }
            0x4 => {
                let cur = self.iop_timers.peek_mode(idx);
                let next = (cur & mask) | (u32::from(val) << shift);
                self.iop_timers
                    .write_mode(idx, next, now, &mut self.iop_intc, &mut self.scheduler);
            }
            0x8 => {
                let cur = self.iop_timers.read_target(idx);
                let next = (cur & mask) | (u32::from(val) << shift);
                self.iop_timers.write_target(
                    idx,
                    next,
                    now,
                    &mut self.iop_intc,
                    &mut self.scheduler,
                );
            }
            _ => {}
        }
    }

    /// Write a 32-bit SIO2 register, draining armed Ch 12 `SIO2out` DMA and raising IOP `IRQ 17`
    /// whenever `SIO2_CTRL.0` completes a batch.
    #[cold]
    fn iop_write_sio2_32(&mut self, paddr: u32, val: u32) {
        if self.sio2.write32(paddr, val) {
            self.try_run_sio2_dma_out(true);
            self.iop_intc.raise_irq(IopIrqFlags::SIO2);
        }
    }

    /// Read an 8-bit byte from the R3000A IOP virtual address space.
    #[inline]
    pub fn iop_read8(&mut self, vaddr: u32) -> u8 {
        let paddr = Self::iop_translate_addr(vaddr);
        match paddr {
            0x0000_0000..=0x007F_FFFF => self.iop_ram[(paddr as usize) & (IOP_RAM_SIZE - 1)],
            0x1D00_0000..=0x1D00_006F => {
                let shift = (paddr & 3) * 8;
                ((self.sif.read32_iop(paddr & !3) >> shift) & 0xFF) as u8
            }
            0x1E00_0000..=0x1E7F_FFFF => self.read_ext_rom_byte(paddr),
            0x1F40_2000..=0x1F40_203F => self.iop_read_cdvd8(paddr),
            0x1F80_0000..=0x1F80_03FF => {
                self.iop_scratchpad[(paddr as usize) & (IOP_SCRATCHPAD_SIZE - 1)]
            }
            0x1F80_1100..=0x1F80_112F | 0x1F80_1480..=0x1F80_14AF => self.iop_read_timer8(paddr),
            0x1F80_1460..=0x1F80_147F => self.dev9.read8(paddr - 0x1F80_1460),
            0x1F90_0000..=0x1F90_0FFF => {
                // Strictly pure `&self` read (never calls `sync_spu2()`).
                let hw = self.spu2.read16(((paddr - 0x1F90_0000) & !1) as u16);
                let shift = (paddr & 1) * 8;
                ((hw >> shift) & 0xFF) as u8
            }
            0x1F80_8260 => 0,
            0x1F80_8264 => self.sio2.pop_rx_byte(),
            0x1F80_8200..=0x1F80_8283 => {
                let shift = (paddr & 3) * 8;
                ((self.sio2.read32(paddr & !3) >> shift) & 0xFF) as u8
            }
            0x1F80_1000..=0x1F80_1023
            | 0x1F80_1060..=0x1F80_1063
            | 0x1F80_1070..=0x1F80_107B
            | 0x1F80_1080..=0x1F80_10F7
            | 0x1F80_1400..=0x1F80_1423
            | 0x1F80_1450..=0x1F80_1457
            | 0x1F80_14B0..=0x1F80_14C3
            | 0x1F80_1500..=0x1F80_157F
            | 0x1F80_15F0..=0x1F80_15F3
            | 0x1F80_2070..=0x1F80_2073
            | 0x1F80_3204..=0x1F80_3207
            | 0x1F80_3218..=0x1F80_321B
            | 0xFFFE_0130..=0xFFFE_014F => {
                let shift = (paddr & 3) * 8;
                let word = self.iop_read32(paddr & !3);
                ((word >> shift) & 0xFF) as u8
            }
            0x1FC0_0000..=0x1FFF_FFFF => self.bios[(paddr as usize) & (BIOS_SIZE - 1)],
            _ => {
                self.record_unimplemented_iop_reg(paddr, 1, false, 0);
                0
            }
        }
    }

    /// Read a 16-bit little-endian halfword from the R3000A IOP virtual address space.
    #[inline]
    pub fn iop_read16(&mut self, vaddr: u32) -> u16 {
        let paddr = Self::iop_translate_addr(vaddr);
        match paddr {
            0x0000_0000..=0x007F_FFFF => {
                read_le_u16(&self.iop_ram, (paddr as usize) & (IOP_RAM_SIZE - 2))
            }
            0x1D00_0000..=0x1D00_006F => {
                let shift = (paddr & 2) * 8;
                ((self.sif.read32_iop(paddr & !3) >> shift) & 0xFFFF) as u16
            }
            0x1E00_0000..=0x1E7F_FFFF => self.read_ext_rom16(paddr),
            0x1F40_2000..=0x1F40_203E => {
                let lo = u16::from(self.iop_read_cdvd8(paddr));
                let hi = u16::from(self.iop_read_cdvd8(paddr.wrapping_add(1)));
                lo | (hi << 8)
            }
            0x1F80_0000..=0x1F80_03FF => read_le_u16(
                &self.iop_scratchpad,
                (paddr as usize) & (IOP_SCRATCHPAD_SIZE - 2),
            ),
            0x1F80_1100..=0x1F80_112F | 0x1F80_1480..=0x1F80_14AF => self.iop_read_timer16(paddr),
            0x1F80_1460..=0x1F80_147F => self.dev9.read16(paddr - 0x1F80_1460),
            0x1F90_0000..=0x1F90_0FFF => {
                // Strictly pure `&self` read (never calls `sync_spu2()`).
                self.spu2.read16((paddr - 0x1F90_0000) as u16)
            }
            0x1F80_8200..=0x1F80_8283 => {
                let shift = (paddr & 2) * 8;
                ((self.sio2.read32(paddr & !3) >> shift) & 0xFFFF) as u16
            }
            0x1F80_1000..=0x1F80_1023
            | 0x1F80_1060..=0x1F80_1063
            | 0x1F80_1070..=0x1F80_107B
            | 0x1F80_1080..=0x1F80_10F7
            | 0x1F80_1400..=0x1F80_1423
            | 0x1F80_1450..=0x1F80_1457
            | 0x1F80_14B0..=0x1F80_14C3
            | 0x1F80_1500..=0x1F80_157F
            | 0x1F80_15F0..=0x1F80_15F3
            | 0x1F80_2070..=0x1F80_2073
            | 0x1F80_3204..=0x1F80_3207
            | 0x1F80_3218..=0x1F80_321B
            | 0xFFFE_0130..=0xFFFE_014F => {
                let shift = (paddr & 2) * 8;
                let word = self.iop_read32(paddr & !3);
                ((word >> shift) & 0xFFFF) as u16
            }
            0x1FC0_0000..=0x1FFF_FFFF => {
                read_le_u16(&self.bios, (paddr as usize) & (BIOS_SIZE - 2))
            }
            _ => {
                self.record_unimplemented_iop_reg(paddr, 2, false, 0);
                0
            }
        }
    }

    /// Read a 32-bit little-endian word from the R3000A IOP virtual address space.
    #[inline]
    pub fn iop_read32(&mut self, vaddr: u32) -> u32 {
        let paddr = Self::iop_translate_addr(vaddr);
        match paddr {
            0x0000_0000..=0x007F_FFFF => {
                read_le_u32(&self.iop_ram, (paddr as usize) & (IOP_RAM_SIZE - 4))
            }
            0x1D00_0000..=0x1D00_006F => self.sif.read32_iop(paddr),
            0x1E00_0000..=0x1E7F_FFFF => self.read_ext_rom32(paddr),
            0x1F40_2000..=0x1F40_203C => {
                let b0 = u32::from(self.iop_read_cdvd8(paddr));
                let b1 = u32::from(self.iop_read_cdvd8(paddr.wrapping_add(1)));
                let b2 = u32::from(self.iop_read_cdvd8(paddr.wrapping_add(2)));
                let b3 = u32::from(self.iop_read_cdvd8(paddr.wrapping_add(3)));
                b0 | (b1 << 8) | (b2 << 16) | (b3 << 24)
            }
            0x1F80_0000..=0x1F80_03FF => read_le_u32(
                &self.iop_scratchpad,
                (paddr as usize) & (IOP_SCRATCHPAD_SIZE - 4),
            ),
            0x1F80_1000..=0x1F80_1023 => {
                self.iop_ssbusc.memctrl1[((paddr - 0x1F80_1000) >> 2) as usize]
            }
            0x1F80_1060 => self.iop_ssbusc.ram_size,
            0x1F80_1070 => self.iop_intc.read_stat(),
            0x1F80_1074 => self.iop_intc.read_mask(),
            0x1F80_1078 => self.iop_intc.read_ctrl(),
            0x1F80_1080..=0x1F80_10EC => {
                let ch = ((paddr - 0x1F80_1080) >> 4) as usize;
                self.iop_dmac.read_channel_reg(ch, paddr & 0xF)
            }
            0x1F80_10F0 => self.iop_dmac.dpcr,
            0x1F80_10F4 => self.iop_dmac.dicr,
            0x1F80_1100..=0x1F80_112F | 0x1F80_1480..=0x1F80_14AF => self.iop_read_timer32(paddr),
            0x1F80_1400..=0x1F80_1423 => {
                self.iop_ssbusc.ssbus_ext[((paddr - 0x1F80_1400) >> 2) as usize]
            }
            0x1F80_1450 => self.iop_gm_if,
            0x1F80_1454 => self.iop_sbus_ctrl1,
            0x1F80_1460..=0x1F80_147F => self.dev9.read32(paddr - 0x1F80_1460),
            0x1F80_14B0..=0x1F80_14BF => {
                self.iop_timers.hold_regs[((paddr - 0x1F80_14B0) >> 2) as usize]
            }
            0x1F80_14C0 => self.iop_timers.hold_mode,
            0x1F80_1500..=0x1F80_155C => {
                let ch = 7 + (((paddr - 0x1F80_1500) >> 4) as usize);
                self.iop_dmac.read_channel_reg(ch, paddr & 0xF)
            }
            0x1F80_1560..=0x1F80_1568 => {
                self.iop_dmac.ch_aux_4_9_a[((paddr - 0x1F80_1560) >> 2) as usize]
            }
            0x1F80_1570 => self.iop_dmac.dpcr2,
            0x1F80_1574 => self.iop_dmac.dicr2,
            0x1F80_1578 => self.iop_dmac.dmacen,
            0x1F80_157C => self.iop_dmac.dmacinten,
            0x1F80_15F0 => self.iop_dmac.dpcr3,
            0x1F80_2070 => self.iop_post2,
            0x1F80_3204 => u32::from(self.board_info),
            0x1F80_3218 => u32::from(self.dve_latch),
            0x1F80_3800 => 0,
            0x1F80_8200..=0x1F80_8283 => self.sio2.read32(paddr),
            0x1F90_0000..=0x1F90_0FFF => {
                // Strictly pure `&self` read (never calls `sync_spu2()`).
                self.spu2.read32((paddr - 0x1F90_0000) as u16)
            }
            0xFFFE_0130..=0xFFFE_014F => self.iop_cache_ctrl[((paddr - 0xFFFE_0130) >> 2) as usize],
            0x1FC0_0000..=0x1FFF_FFFF => {
                read_le_u32(&self.bios, (paddr as usize) & (BIOS_SIZE - 4))
            }
            _ => {
                self.record_unimplemented_iop_reg(paddr, 4, false, 0);
                0
            }
        }
    }

    /// Write an 8-bit byte to the R3000A IOP virtual address space.
    #[inline]
    pub fn iop_write8(&mut self, vaddr: u32, val: u8) {
        let paddr = Self::iop_translate_addr(vaddr);
        match paddr {
            0x0000_0000..=0x007F_FFFF => {
                self.iop_ram[(paddr as usize) & (IOP_RAM_SIZE - 1)] = val;
                self.mark_iop_ram_smc_dirty(paddr);
            }
            0x1D00_0020..=0x1D00_0043 => {
                let shift = (paddr & 3) * 8;
                let aligned = paddr & !3;
                self.sif.write32_iop(aligned, u32::from(val) << shift);
                if (aligned & 0xFF) == 0x40 {
                    self.schedule_dmac_tick_if_needed();
                }
            }
            0x1D00_0000..=0x1D00_006F => {
                let shift = (paddr & 3) * 8;
                let aligned = paddr & !3;
                let word = self.sif.read32_iop(aligned);
                self.sif.write32_iop(
                    aligned,
                    (word & !(0xFF << shift)) | (u32::from(val) << shift),
                );
            }
            0x1E00_0000..=0x1E7F_FFFF => {
                tracing::debug!(
                    vaddr = format_args!("0x{vaddr:08X}"),
                    "IOP ignored write8 to extended ROM window"
                );
            }
            0x1F40_2000..=0x1F40_203F => {
                self.iop_write_cdvd8(paddr, val);
            }
            0x1F80_0000..=0x1F80_03FF => {
                self.iop_scratchpad[(paddr as usize) & (IOP_SCRATCHPAD_SIZE - 1)] = val;
            }
            0x1F80_1070..=0x1F80_1073 => {
                let shift = (paddr & 3) * 8;
                let mask32 = !(0xFFu32 << shift) | (u32::from(val) << shift);
                self.iop_intc.write_stat(mask32);
            }
            0x1F80_1078..=0x1F80_107B => {
                if (paddr & 3) == 0 {
                    self.iop_intc.write_ctrl(u32::from(val));
                }
            }
            0x1F80_1100..=0x1F80_112F | 0x1F80_1480..=0x1F80_14AF => {
                self.iop_write_timer8(paddr, val);
            }
            0x1F80_1460..=0x1F80_147F => {
                self.dev9.write8(paddr - 0x1F80_1460, val);
            }
            0x1F90_0000..=0x1F90_0FFF => {
                self.sync_spu2();
                let off = ((paddr - 0x1F90_0000) & !1) as u16;
                let cur = self.spu2.read16(off);
                let shift = (paddr & 1) * 8;
                let next = (cur & !(0xFFu16 << shift)) | (u16::from(val) << shift);
                if self.spu2.write16(off, next) {
                    self.iop_intc.raise_irq(IopIrqFlags::SPU2);
                }
                if off == 0x01B0 || off == 0x05B0 {
                    self.try_run_spu2_dma(usize::from(off == 0x05B0));
                }
            }
            0x1F80_3218 => {
                self.dve_latch = val;
            }
            0x1F80_8260 => {
                self.sio2.push_tx_byte(val);
            }
            0x1F80_8268 => {
                self.iop_write_sio2_32(0x1F80_8268, u32::from(val));
            }
            0x1F80_8280..=0x1F80_8283 => {
                let shift = (paddr & 3) * 8;
                self.iop_write_sio2_32(0x1F80_8280, u32::from(val) << shift);
            }
            0x1F80_8200..=0x1F80_827F => {
                let shift = (paddr & 3) * 8;
                let aligned = paddr & !3;
                let word = self.sio2.read32(aligned);
                self.iop_write_sio2_32(
                    aligned,
                    (word & !(0xFF << shift)) | (u32::from(val) << shift),
                );
            }
            0x1F80_10F4..=0x1F80_10F7 => {
                // `DICR` bits `24..=30` are W1C; clear them in readback so writing lower bytes
                // never spuriously acknowledges pending DMA channel flags.
                let shift = (paddr & 3) * 8;
                let word = self.iop_dmac.dicr & !0x7F00_0000;
                let merged = (word & !(0xFF << shift)) | (u32::from(val) << shift);
                self.iop_write32(0x1F80_10F4, merged);
            }
            0x1F80_1574..=0x1F80_1577 => {
                // `DICR2` bits `24..=29` are W1C; same non-clobbering mask as `DICR`.
                let shift = (paddr & 3) * 8;
                let word = self.iop_dmac.dicr2 & !0x3F00_0000;
                let merged = (word & !(0xFF << shift)) | (u32::from(val) << shift);
                self.iop_write32(0x1F80_1574, merged);
            }
            0x1F80_1000..=0x1F80_1023
            | 0x1F80_1060..=0x1F80_1063
            | 0x1F80_1074..=0x1F80_1077
            | 0x1F80_1080..=0x1F80_10F3
            | 0x1F80_1400..=0x1F80_1423
            | 0x1F80_1450..=0x1F80_1457
            | 0x1F80_14B0..=0x1F80_14C3
            | 0x1F80_1500..=0x1F80_1573
            | 0x1F80_1578..=0x1F80_157F
            | 0x1F80_15F0..=0x1F80_15F3
            | 0x1F80_2070..=0x1F80_2073
            | 0xFFFE_0130..=0xFFFE_014F => {
                let shift = (paddr & 3) * 8;
                let aligned = paddr & !3;
                let word = self.iop_read32(aligned);
                self.iop_write32(
                    aligned,
                    (word & !(0xFF << shift)) | (u32::from(val) << shift),
                );
            }
            0x1FC0_0000..=0x1FFF_FFFF => {
                tracing::debug!(
                    vaddr = format_args!("0x{vaddr:08X}"),
                    "IOP ignored write8 to BIOS ROM"
                );
            }
            _ => {
                self.record_unimplemented_iop_reg(paddr, 1, true, val as u32);
            }
        }
    }

    /// Write a 16-bit little-endian halfword to the R3000A IOP virtual address space.
    #[inline]
    pub fn iop_write16(&mut self, vaddr: u32, val: u16) {
        let paddr = Self::iop_translate_addr(vaddr);
        match paddr {
            0x0000_0000..=0x007F_FFFF => {
                write_le_u16(
                    &mut self.iop_ram,
                    (paddr as usize) & (IOP_RAM_SIZE - 2),
                    val,
                );
                self.mark_iop_ram_smc_dirty(paddr);
            }
            0x1D00_0020..=0x1D00_0043 => {
                let shift = (paddr & 2) * 8;
                let aligned = paddr & !3;
                self.sif.write32_iop(aligned, u32::from(val) << shift);
                if (aligned & 0xFF) == 0x40 {
                    self.schedule_dmac_tick_if_needed();
                }
            }
            0x1D00_0000..=0x1D00_006F => {
                let shift = (paddr & 2) * 8;
                let aligned = paddr & !3;
                let word = self.sif.read32_iop(aligned);
                self.sif.write32_iop(
                    aligned,
                    (word & !(0xFFFF << shift)) | (u32::from(val) << shift),
                );
            }
            0x1E00_0000..=0x1E7F_FFFF => {
                tracing::debug!(
                    vaddr = format_args!("0x{vaddr:08X}"),
                    "IOP ignored write16 to extended ROM window"
                );
            }
            0x1F40_2000..=0x1F40_203E => {
                self.iop_write_cdvd8(paddr, (val & 0xFF) as u8);
                self.iop_write_cdvd8(paddr.wrapping_add(1), (val >> 8) as u8);
            }
            0x1F80_0000..=0x1F80_03FF => {
                write_le_u16(
                    &mut self.iop_scratchpad,
                    (paddr as usize) & (IOP_SCRATCHPAD_SIZE - 2),
                    val,
                );
            }
            0x1F80_1070..=0x1F80_1073 => {
                let shift = (paddr & 2) * 8;
                let mask32 = !(0xFFFFu32 << shift) | (u32::from(val) << shift);
                self.iop_intc.write_stat(mask32);
            }
            0x1F80_1078..=0x1F80_107B => {
                if (paddr & 2) == 0 {
                    self.iop_intc.write_ctrl(u32::from(val));
                }
            }
            0x1F80_1100..=0x1F80_112F | 0x1F80_1480..=0x1F80_14AF => {
                self.iop_write_timer16(paddr, val);
            }
            0x1F80_1460..=0x1F80_147F => {
                self.dev9.write16(paddr - 0x1F80_1460, val);
            }
            0x1F90_0000..=0x1F90_0FFF => {
                self.sync_spu2();
                let off = (paddr - 0x1F90_0000) as u16;
                if self.spu2.write16(off, val) {
                    self.iop_intc.raise_irq(IopIrqFlags::SPU2);
                }
                if off == 0x01B0 || off == 0x05B0 {
                    self.try_run_spu2_dma(usize::from(off == 0x05B0));
                }
            }
            0x1F80_3218 => {
                self.dve_latch = (val & 0xFF) as u8;
            }
            0x1F80_8260 => {
                self.sio2.push_tx_byte((val & 0xFF) as u8);
            }
            0x1F80_8268 => {
                self.iop_write_sio2_32(0x1F80_8268, u32::from(val));
            }
            0x1F80_8280..=0x1F80_8283 => {
                let shift = (paddr & 2) * 8;
                self.iop_write_sio2_32(0x1F80_8280, u32::from(val) << shift);
            }
            0x1F80_8200..=0x1F80_827F => {
                let shift = (paddr & 2) * 8;
                let aligned = paddr & !3;
                let word = self.sio2.read32(aligned);
                self.iop_write_sio2_32(
                    aligned,
                    (word & !(0xFFFF << shift)) | (u32::from(val) << shift),
                );
            }
            0x1F80_10F4..=0x1F80_10F7 => {
                let shift = (paddr & 2) * 8;
                let word = self.iop_dmac.dicr & !0x7F00_0000;
                let merged = (word & !(0xFFFF << shift)) | (u32::from(val) << shift);
                self.iop_write32(0x1F80_10F4, merged);
            }
            0x1F80_1574..=0x1F80_1577 => {
                let shift = (paddr & 2) * 8;
                let word = self.iop_dmac.dicr2 & !0x3F00_0000;
                let merged = (word & !(0xFFFF << shift)) | (u32::from(val) << shift);
                self.iop_write32(0x1F80_1574, merged);
            }
            0x1F80_1000..=0x1F80_1023
            | 0x1F80_1060..=0x1F80_1063
            | 0x1F80_1074..=0x1F80_1077
            | 0x1F80_1080..=0x1F80_10F3
            | 0x1F80_1400..=0x1F80_1423
            | 0x1F80_1450..=0x1F80_1457
            | 0x1F80_14B0..=0x1F80_14C3
            | 0x1F80_1500..=0x1F80_1573
            | 0x1F80_1578..=0x1F80_157F
            | 0x1F80_15F0..=0x1F80_15F3
            | 0x1F80_2070..=0x1F80_2073
            | 0xFFFE_0130..=0xFFFE_014F => {
                let shift = (paddr & 2) * 8;
                let aligned = paddr & !3;
                let word = self.iop_read32(aligned);
                self.iop_write32(
                    aligned,
                    (word & !(0xFFFF << shift)) | (u32::from(val) << shift),
                );
            }
            0x1FC0_0000..=0x1FFF_FFFF => {
                tracing::debug!(
                    vaddr = format_args!("0x{vaddr:08X}"),
                    "IOP ignored write16 to BIOS ROM"
                );
            }
            _ => {
                self.record_unimplemented_iop_reg(paddr, 2, true, val as u32);
            }
        }
    }

    /// Write a 32-bit little-endian word to the R3000A IOP virtual address space.
    #[inline]
    pub fn iop_write32(&mut self, vaddr: u32, val: u32) {
        let paddr = Self::iop_translate_addr(vaddr);
        match paddr {
            0x0000_0000..=0x007F_FFFF => {
                write_le_u32(
                    &mut self.iop_ram,
                    (paddr as usize) & (IOP_RAM_SIZE - 4),
                    val,
                );
                self.mark_iop_ram_smc_dirty(paddr);
            }
            0x1D00_0000..=0x1D00_006F => {
                self.sif.write32_iop(paddr, val);
                if self.sif_trace.is_some() {
                    self.record_sif_reg_write(SifSide::Iop, paddr, val);
                }
                if (paddr & 0xFF) == 0x40 {
                    self.schedule_dmac_tick_if_needed();
                }
            }
            0x1E00_0000..=0x1E7F_FFFF => {
                tracing::debug!(
                    vaddr = format_args!("0x{vaddr:08X}"),
                    "IOP ignored write32 to extended ROM window"
                );
            }
            0x1F40_2000..=0x1F40_203C => {
                let bytes = val.to_le_bytes();
                for (i, &b) in bytes.iter().enumerate() {
                    self.iop_write_cdvd8(paddr.wrapping_add(i as u32), b);
                }
            }
            0x1F80_0000..=0x1F80_03FF => {
                write_le_u32(
                    &mut self.iop_scratchpad,
                    (paddr as usize) & (IOP_SCRATCHPAD_SIZE - 4),
                    val,
                );
            }
            0x1F80_1000..=0x1F80_1023 => {
                self.iop_ssbusc.memctrl1[((paddr - 0x1F80_1000) >> 2) as usize] = val;
            }
            0x1F80_1060 => {
                self.iop_ssbusc.ram_size = val;
            }
            0x1F80_1070 => {
                self.iop_intc.write_stat(val);
            }
            0x1F80_1074 => {
                self.iop_intc.write_mask(val);
            }
            0x1F80_1078 => {
                self.iop_intc.write_ctrl(val);
            }
            0x1F80_1080..=0x1F80_10EC => {
                let ch = ((paddr - 0x1F80_1080) >> 4) as usize;
                if self.iop_dmac.write_channel_reg(ch, paddr & 0xF, val) {
                    match ch {
                        3 => {
                            let ch3 = self.iop_dmac.channels[3];
                            let rem = self.cdvd.staged_remaining();
                            self.cdvd.record_dma3_event(
                                self.scheduler.current_ee_cycle,
                                ps2_cdvd::CdvdDma3TraceKind::Arm,
                                ch3.madr,
                                ch3.bcr,
                                ch3.chcr,
                                0,
                                rem,
                                false,
                            );
                            let mode = (val >> 9) & 3;
                            if (val & 1) != 0 || mode > 1 {
                                self.abort_cdvd_dma_if_armed();
                                self.record_unimplemented_iop_reg(paddr, 4, true, val);
                            } else {
                                let _ = self.try_run_cdvd_dma();
                            }
                        }
                        4 => {
                            self.sync_spu2();
                            self.try_run_spu2_dma(0);
                        }
                        _ => {
                            self.record_unimplemented_iop_reg(paddr, 4, true, val);
                        }
                    }
                }
            }
            0x1F80_10F0 => {
                self.iop_dmac.dpcr = val;
                let _ = self.try_run_cdvd_dma();
                self.maybe_wake_spu2_dmas();
            }
            0x1F80_10F4 => {
                self.iop_dmac.write_dicr(val);
                if self.iop_dmac.irq3_asserted() {
                    self.iop_intc.raise_irq(IopIrqFlags::DMA);
                }
            }
            0x1F80_1100..=0x1F80_112F | 0x1F80_1480..=0x1F80_14AF => {
                self.iop_write_timer32(paddr, val);
            }
            0x1F80_1400..=0x1F80_1423 => {
                self.iop_ssbusc.ssbus_ext[((paddr - 0x1F80_1400) >> 2) as usize] = val;
            }
            0x1F80_1450 => {
                let old = self.iop_gm_if;
                self.iop_gm_if = val;
                if (old & 0x2) == 0 && (val & 0x2) != 0 {
                    self.timers.on_sbus_irq(self.scheduler.current_ee_cycle);
                    self.intc.raise_irq(IntcFlags::SBUS);
                }
            }
            0x1F80_1454 => {
                self.iop_sbus_ctrl1 = val;
            }
            0x1F80_1460..=0x1F80_147F => {
                self.dev9.write32(paddr - 0x1F80_1460, val);
            }
            0x1F80_14B0..=0x1F80_14BF => {
                self.iop_timers.hold_regs[((paddr - 0x1F80_14B0) >> 2) as usize] = val;
            }
            0x1F80_14C0 => {
                self.iop_timers.hold_mode = val;
            }
            0x1F80_1500..=0x1F80_155C => {
                let ch = 7 + (((paddr - 0x1F80_1500) >> 4) as usize);
                let prev_sif1_state = self.iop_dmac.sif1_state;
                let started = self.iop_dmac.write_channel_reg(ch, paddr & 0xF, val);
                if ch == 10 && self.sif_trace.is_some() {
                    self.record_iop_ch10_reg_write(paddr, val, prev_sif1_state);
                }
                if started {
                    match ch {
                        7 => {
                            self.sync_spu2();
                            self.try_run_spu2_dma(1);
                        }
                        9 | 10 => {
                            self.schedule_dmac_tick_if_needed();
                        }
                        11 => {
                            self.try_run_sio2_dma_in();
                        }
                        12 => {
                            self.try_run_sio2_dma_out(false);
                        }
                        _ => {
                            self.record_unimplemented_iop_reg(paddr, 4, true, val);
                        }
                    }
                }
            }
            0x1F80_1560..=0x1F80_1568 => {
                self.iop_dmac.ch_aux_4_9_a[((paddr - 0x1F80_1560) >> 2) as usize] = val;
                if paddr == 0x1F80_1564 && self.sif_trace.is_some() {
                    let st = self.iop_dmac.sif1_state;
                    self.record_iop_ch10_reg_write(paddr, val, st);
                }
            }
            0x1F80_1570 => {
                self.iop_dmac.dpcr2 = val;
                self.maybe_wake_spu2_dmas();
                self.try_run_sio2_dma_in();
                self.try_run_sio2_dma_out(false);
                self.schedule_dmac_tick_if_needed();
            }
            0x1F80_1574 => {
                self.iop_dmac.write_dicr2(val);
                if self.iop_dmac.irq3_asserted() {
                    self.iop_intc.raise_irq(IopIrqFlags::DMA);
                }
            }
            0x1F80_1578 => {
                self.iop_dmac.dmacen = val & 1;
                let _ = self.try_run_cdvd_dma();
                self.maybe_wake_spu2_dmas();
                self.try_run_sio2_dma_in();
                self.try_run_sio2_dma_out(false);
                self.schedule_dmac_tick_if_needed();
            }
            0x1F80_157C => {
                self.iop_dmac.dmacinten = val & 3;
                self.iop_dmac.recompute_master_flag();
                if self.iop_dmac.irq3_asserted() {
                    self.iop_intc.raise_irq(IopIrqFlags::DMA);
                }
            }
            0x1F80_15F0 => {
                self.iop_dmac.dpcr3 = val;
            }
            0x1F80_2070 => {
                self.iop_post2 = val;
            }
            0x1F80_3218 => {
                self.dve_latch = (val & 0xFF) as u8;
            }
            0x1F80_8200..=0x1F80_8283 => {
                self.iop_write_sio2_32(paddr, val);
            }
            0x1F90_0000..=0x1F90_0FFF => {
                self.sync_spu2();
                let off = (paddr - 0x1F90_0000) as u16;
                if self.spu2.write32(off, val) {
                    self.iop_intc.raise_irq(IopIrqFlags::SPU2);
                }
                let base = off & !3;
                if base == 0x01B0 || base == 0x05B0 {
                    self.try_run_spu2_dma(usize::from(base == 0x05B0));
                }
            }
            0xFFFE_0130..=0xFFFE_014F => {
                self.iop_cache_ctrl[((paddr - 0xFFFE_0130) >> 2) as usize] = val;
            }
            0x1FC0_0000..=0x1FFF_FFFF => {
                tracing::debug!(
                    vaddr = format_args!("0x{vaddr:08X}"),
                    "IOP ignored write32 to BIOS ROM"
                );
            }
            _ => {
                self.record_unimplemented_iop_reg(paddr, 4, true, val);
            }
        }
    }

    #[cold]
    fn record_unimplemented_iop_reg(&mut self, paddr: u32, width: u8, is_write: bool, value: u32) {
        tracing::warn!(
            paddr = format_args!("0x{paddr:08X}"),
            width,
            is_write,
            value = format_args!("0x{value:08X}"),
            "Unimplemented IOP hardware register access"
        );
        if self.pending_iop_mmio_error.is_none() {
            self.pending_iop_mmio_error = Some(UnimplementedIopRegister {
                paddr,
                width,
                is_write,
                value,
            });
        }
    }
}

#[inline(always)]
fn read_le_u16(buf: &[u8], offset: usize) -> u16 {
    u16::from_le_bytes([buf[offset], buf[offset + 1]])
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

#[inline(always)]
fn read_le_u64(buf: &[u8], offset: usize) -> u64 {
    u64::from_le_bytes([
        buf[offset],
        buf[offset + 1],
        buf[offset + 2],
        buf[offset + 3],
        buf[offset + 4],
        buf[offset + 5],
        buf[offset + 6],
        buf[offset + 7],
    ])
}

#[inline(always)]
fn read_le_reg128(buf: &[u8], offset: usize) -> Reg128 {
    let lo = read_le_u64(buf, offset);
    let hi = read_le_u64(buf, offset + 8);
    Reg128::from_u64_pair(lo, hi)
}

#[inline(always)]
fn write_le_u16(buf: &mut [u8], offset: usize, val: u16) {
    let bytes = val.to_le_bytes();
    buf[offset] = bytes[0];
    buf[offset + 1] = bytes[1];
}

#[inline(always)]
fn write_le_u32(buf: &mut [u8], offset: usize, val: u32) {
    let bytes = val.to_le_bytes();
    buf[offset..offset + 4].copy_from_slice(&bytes);
}

#[inline(always)]
fn write_le_u64(buf: &mut [u8], offset: usize, val: u64) {
    let bytes = val.to_le_bytes();
    buf[offset..offset + 8].copy_from_slice(&bytes);
}

#[inline(always)]
fn write_le_reg128(buf: &mut [u8], offset: usize, val: Reg128) {
    write_le_u64(buf, offset, val.lo_u64());
    write_le_u64(buf, offset + 8, val.hi_u64());
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bus_ram_mirrors_and_scratchpad_access_widths() {
        let mut bus = Bus::new();

        // Write 32-bit via KUSEG cached (0x0010_0000), read back via KSEG0, KSEG1, Uncached (0x2010_0000), and UCAB (0x3010_0000).
        bus.write32(0x0010_0000, 0xDEAD_BEEF);
        assert_eq!(bus.read32(0x8010_0000), 0xDEAD_BEEF);
        assert_eq!(bus.read32(0xA010_0000), 0xDEAD_BEEF);
        assert_eq!(bus.read32(0x2010_0000), 0xDEAD_BEEF);
        assert_eq!(bus.read32(0x3010_0000), 0xDEAD_BEEF);
        assert_eq!(bus.read16(0x0010_0002), 0xDEAD);
        assert_eq!(bus.read8(0x0010_0000), 0xEF);

        // 128-bit LQ/SQ on Scratchpad (0x7000_0000) masks low 4 address bits (& !0xF).
        let qword = Reg128::from_u64_pair(0x0123_4567_89AB_CDEF, 0xFEDC_BA98_7654_3210);
        bus.write128(0x7000_0107, qword);
        assert_eq!(bus.read128(0x7000_0100), qword);
        assert_eq!(bus.read128(0x7000_010F), qword);
        assert_eq!(bus.read64(0x7000_0108), 0xFEDC_BA98_7654_3210);
    }

    #[test]
    fn bus_vu0_memory_mirroring_and_mmio_dispatch() {
        let mut bus = Bus::new();

        // VU0 Micro memory (4 KB at 0x1100_0000) mirrors across 0x1100_1000, 0x1100_2000, 0x1100_3000.
        bus.write32(0x1100_0120, 0xCAFE_BABE);
        assert_eq!(bus.read32(0x1100_1120), 0xCAFE_BABE);
        assert_eq!(bus.read32(0x1100_3120), 0xCAFE_BABE);

        // VU0 Data memory (4 KB at 0x1100_4000) mirrors across 0x1100_5000..0x1100_7FFF.
        bus.write32(0x1100_4080, 0x1234_5678);
        assert_eq!(bus.read32(0x1100_7080), 0x1234_5678);

        // GS Privileged CSR (0x1200_1000) VBlank flag set & write-1-to-clear.
        bus.gs.on_vblank_start();
        assert_ne!(bus.read64(0x1200_1000) & (1 << 3), 0);
        bus.write64(0x1200_1000, 1 << 3);
        assert_eq!(bus.read64(0x1200_1000) & (1 << 3), 0);

        // DMAC D_ENABLER (0x1000_F520) / D_ENABLEW (0x1000_F590).
        assert_eq!(bus.read32(0x1000_F520), 0x1201);
        bus.write32(0x1000_F590, 0x0001_1201);
        assert_eq!(bus.read32(0x1000_F520), 0x0001_1201);
    }

    #[test]
    fn iop_memory_map_ram_scratchpad_and_unimplemented_mmio_error() {
        let mut bus = Bus::new();

        // 2 MB IOP RAM mirrored across KUSEG (0x0001_0000), KSEG0 (0x8001_0000), and KSEG1 (0xA001_0000).
        bus.iop_write32(0x0001_0000, 0x1122_3344);
        assert_eq!(bus.iop_read32(0x8001_0000), 0x1122_3344);
        assert_eq!(bus.iop_read32(0xA001_0000), 0x1122_3344);
        assert_eq!(bus.iop_read16(0x0001_0002), 0x1122);
        assert_eq!(bus.iop_read8(0x0001_0000), 0x44);

        // 1 KB IOP Scratchpad at 0x1F80_0000..=0x1F80_03FF.
        bus.iop_write32(0x1F80_0100, 0xA5A5_5A5A);
        assert_eq!(bus.iop_read32(0x1F80_0100), 0xA5A5_5A5A);
        assert_eq!(bus.iop_read16(0x1F80_0102), 0xA5A5);

        // Unimplemented IOP hardware register (e.g., CDVD at 0x1F80_1800) records explicit error.
        assert_eq!(bus.pending_iop_mmio_error, None);
        bus.iop_write32(0xBF80_1800, 0x0000_0001);
        assert_eq!(
            bus.pending_iop_mmio_error,
            Some(UnimplementedIopRegister {
                paddr: 0x1F80_1800,
                width: 4,
                is_write: true,
                value: 1,
            })
        );
    }

    #[test]
    fn ee_f500_and_mch_f4xx_read_write_and_reset_semantics() {
        let mut bus = Bus::new();

        // EE 0x1000_F500 reset value is 0; R/W does not disturb D_ENABLER (0x1000_F520 = 0x1201).
        assert_eq!(bus.read32(0x1000_F500), 0);
        assert_eq!(bus.read32(0x1000_F520), 0x1201);
        bus.write32(0x1000_F500, 0x0000_0001);
        assert_eq!(bus.read32(0x1000_F500), 0x0000_0001);
        assert_eq!(bus.read8(0x1000_F500), 0x01);
        assert_eq!(bus.read32(0x1000_F520), 0x1201);

        // EE MCH 0x1000_F400..=0x1000_F4F0: `0x1000_F410` auto-clears busy bit 31 (`H-RDRAM-01`),
        // while other non-F430/F440 slots (e.g. `0x1000_F420`) round-trip 32-bit values.
        assert_eq!(bus.read32(0x1000_F410), 0);
        bus.write32(0x1000_F410, 0x8000_1234);
        assert_eq!(bus.read32(0x1000_F410), 0x0000_1234);
        bus.write32(0x1000_F420, 0x8000_0000);
        assert_eq!(bus.read32(0x1000_F420), 0x8000_0000);
        assert_eq!(bus.pending_ee_mmio_error, None);
    }

    #[test]
    fn ee_sio_registers_isr_w1c_and_txfifo_stdout_capture() {
        let mut bus = Bus::new();

        // Reset values are 0; SIO_ISR & 0xF000 != 0x8000 indicates TX FIFO ready.
        for addr in [
            0x1000_F100,
            0x1000_F110,
            0x1000_F120,
            0x1000_F130,
            0x1000_F140,
            0x1000_F150,
            0x1000_F180,
            0x1000_F1C0,
        ] {
            assert_eq!(bus.read32(addr), 0);
        }

        // R/W on LCR, LSR, IER, FCR, BGR, RXFIFO.
        bus.write32(0x1000_F100, 0x0000_0023);
        bus.write32(0x1000_F110, 0x0000_0007);
        bus.write32(0x1000_F120, 0x0000_0005);
        bus.write32(0x1000_F140, 0x0000_000F);
        bus.write32(0x1000_F150, 0x0000_004E);
        bus.write32(0x1000_F1C0, 0x0000_0055);
        assert_eq!(bus.read32(0x1000_F100), 0x23);
        assert_eq!(bus.read32(0x1000_F110), 0x07);
        assert_eq!(bus.read32(0x1000_F120), 0x05);
        assert_eq!(bus.read32(0x1000_F140), 0x0F);
        assert_eq!(bus.read32(0x1000_F150), 0x4E);
        assert_eq!(bus.read32(0x1000_F1C0), 0x55);

        // SIO_ISR (0x1000_F130): low 3 bits are write-1-to-clear.
        bus.sio.isr = 0b111;
        bus.write32(0x1000_F130, 0b101);
        assert_eq!(bus.read32(0x1000_F130), 0b010);

        // SIO_TXFIFO / KPUTCHAR (0x1000_F180): 8-bit and 32-bit writes append to stdout_buffer.
        bus.write8(0x1000_F180, b'A');
        bus.write32(0x1000_F180, u32::from(b'B'));
        assert_eq!(&bus.stdout_buffer, b"AB");
        assert_eq!(bus.read32(0x1000_F180), 0);
        assert_eq!(bus.pending_ee_mmio_error, None);
    }

    #[test]
    fn iop_gm_if_ssbusc_post2_and_kseg2_cache_ctrl_semantics() {
        let mut bus = Bus::new();

        // IOP GM_IF (0x1F80_1450): reset value 0 (bit 3 == 0 selects PS2 mode, bit 31 == 0 selects R3000A).
        assert_eq!(bus.iop_read32(0xBF80_1450), 0);
        bus.iop_write32(0xBF80_1450, 0x0000_00A5);
        assert_eq!(bus.iop_read32(0xBF80_1450), 0x0000_00A5);
        assert_eq!(bus.iop_read8(0xBF80_1450), 0xA5);

        // IOP SSBUSC memctrl1 (0x1F80_1000..=0x1F80_1020), ram_size (0x1F80_1060), and ssbus_ext (0x1F80_1400..=0x1F80_1420).
        // Verify ATYP bit 12 (0x1000) read-modify-write on 0xBF80_1010 (BIOS_ROM delay/size).
        assert_eq!(bus.iop_read32(0xBF80_1010), 0);
        bus.iop_write32(0xBF80_1010, 0x0000_1000);
        let at = bus.iop_read32(0xBF80_1010) & 0x1000;
        bus.iop_write32(0xBF80_1010, 0x0013_243F | at);
        assert_eq!(bus.iop_read32(0xBF80_1010), 0x0013_343F);

        bus.iop_write32(0xBF80_1060, 0x0000_0B88);
        assert_eq!(bus.iop_read32(0xBF80_1060), 0x0000_0B88);

        bus.iop_write32(0xBF80_1414, 0x0005_1234);
        assert_eq!(bus.iop_read32(0xBF80_1414), 0x0005_1234);

        // IOP POST2 (0x1F80_2070): 8-bit, 16-bit, and 32-bit R/W.
        assert_eq!(bus.iop_read32(0xBF80_2070), 0);
        bus.iop_write8(0xBF80_2070, 0xFC);
        assert_eq!(bus.iop_read8(0xBF80_2070), 0xFC);
        assert_eq!(bus.iop_read32(0xBF80_2070), 0x0000_00FC);

        // IOP KSEG2 Cache Control (0xFFFE_0130..=0xFFFE_014F): does not alias BIOS ROM (0x1FFE_0130).
        bus.bios[0x003E_0130..0x003E_0134].copy_from_slice(&0xDEAD_BEEFu32.to_le_bytes());
        assert_eq!(bus.iop_read32(0xFFFE_0130), 0);
        bus.iop_write32(0xFFFE_0130, 0x0001_E988);
        bus.iop_write32(0xFFFE_0144, 0x0000_0001);
        assert_eq!(bus.iop_read32(0xFFFE_0130), 0x0001_E988);
        assert_eq!(bus.iop_read32(0xFFFE_0144), 0x0000_0001);
        assert_eq!(bus.iop_read32(0xBFFE_0130), 0xDEAD_BEEF);
        assert_eq!(bus.pending_iop_mmio_error, None);
    }

    #[test]
    fn iop_dmac_control_and_intc_irq3_propagation() {
        let mut bus = Bus::new();

        // DPCR (0x1F80_10F0) resets to 0x0777_7777 on PS2 (`ps2tek` `#iopdma` line 4066);
        // DMACINTEN (0x1F80_157C) resets to 1 (`dmacman.c` / `intrman.c` boot invariant).
        assert_eq!(bus.iop_read32(0xBF80_10F0), 0x0777_7777);
        assert_eq!(bus.iop_read32(0xBF80_10F4), 0);
        assert_eq!(bus.iop_read32(0xBF80_1570), 0);
        assert_eq!(bus.iop_read32(0xBF80_1574), 0);
        assert_eq!(bus.iop_read32(0xBF80_1578), 0);
        assert_eq!(bus.iop_read32(0xBF80_157C), 1);

        // Simulate channel 0 interrupt flag set in DICR (bit 24) and channel 9 flag in DICR2 (bit 26).
        bus.iop_dmac.dicr = 1 << 24;
        bus.iop_dmac.dicr2 = 1 << 26;

        // Disable DMACINTEN.0 (0xBF80_157C = 0) while enabling DICR bit 23 -> DICR.31 stays 0.
        bus.iop_write32(0xBF80_157C, 0);
        bus.iop_write32(0xBF80_10F4, 1 << 23);
        assert_eq!(bus.iop_read32(0xBF80_10F4) & (1 << 31), 0);
        assert_eq!(bus.iop_read32(0xBF80_1070) & IopIrqFlags::DMA.bits(), 0);

        // Enable DMACINTEN bit 0 (0xBF80_157C = 1) -> DICR.31 becomes 1 and asserts IRQ3 in I_STAT (0xBF80_1070).
        bus.iop_write32(0xBF80_157C, 1);
        assert_ne!(bus.iop_read32(0xBF80_10F4) & (1 << 31), 0);
        assert_ne!(bus.iop_read32(0xBF80_1070) & IopIrqFlags::DMA.bits(), 0);

        // Write-1-to-clear channel 0 flag in DICR (bit 24); DICR.31 stays 1 because DICR2 bit 26 is still set.
        bus.iop_write32(0xBF80_10F4, (1 << 23) | (1 << 24));
        assert_eq!(bus.iop_read32(0xBF80_10F4) & (1 << 24), 0);
        assert_ne!(bus.iop_read32(0xBF80_10F4) & (1 << 31), 0);

        // Write-1-to-clear channel 9 flag in DICR2 (bit 26) -> DICR.31 clears to 0.
        bus.iop_write32(0xBF80_1574, 1 << 26);
        assert_eq!(bus.iop_read32(0xBF80_1574) & (1 << 26), 0);
        assert_eq!(bus.iop_read32(0xBF80_10F4) & (1 << 31), 0);
        assert_eq!(bus.pending_iop_mmio_error, None);
    }

    #[test]
    fn iop_dmac_channels_aux_and_dpcr3_semantics() {
        let mut bus = Bus::new();

        // DPCR3 (0x1F80_15F0) and auxiliary 4/9/A registers (0x1F80_1560..=0x1F80_1568).
        assert_eq!(bus.iop_read32(0xBF80_15F0), 0);
        bus.iop_write32(0xBF80_15F0, 0x0000_0777);
        assert_eq!(bus.iop_read32(0xBF80_15F0), 0x0000_0777);

        for (i, addr) in [0xBF80_1560u32, 0xBF80_1564, 0xBF80_1568]
            .into_iter()
            .enumerate()
        {
            assert_eq!(bus.iop_read32(addr), 0);
            let val = 0x1111_0000 | (i as u32);
            bus.iop_write32(addr, val);
            assert_eq!(bus.iop_read32(addr), val);
        }

        // Old channels 0..6 (0x1F80_1080..=0x1F80_10EC) and new channels 7..12 (0x1F80_1500..=0x1F80_155C).
        // Verify MADR and TADR mask to 24 bits (0x00FF_FFFF), BCR and CHCR store 32 bits, and CHCR bit 24 == 0 does not error.
        bus.iop_write32(0xBF80_10C0, 0xFF12_3456); // Ch 4 (SPU) MADR
        bus.iop_write32(0xBF80_10C4, 0x0010_0020); // Ch 4 (SPU) BCR
        bus.iop_write32(0xBF80_10C8, 0x0000_0601); // Ch 4 (SPU) CHCR (stopped)
        bus.iop_write32(0xBF80_10CC, 0xAB65_4320); // Ch 4 (SPU) TADR
        assert_eq!(bus.iop_read32(0xBF80_10C0), 0x0012_3456);
        assert_eq!(bus.iop_read32(0xBF80_10C4), 0x0010_0020);
        assert_eq!(bus.iop_read32(0xBF80_10C8), 0x0000_0601);
        assert_eq!(bus.iop_read32(0xBF80_10CC), 0x0065_4320);

        bus.iop_write32(0xBF80_1520, 0x9900_8000); // Ch 9 (SIF0) MADR
        bus.iop_write32(0xBF80_1524, 0x0001_0008); // Ch 9 (SIF0) BCR
        bus.iop_write32(0xBF80_1528, 0x0000_0701); // Ch 9 (SIF0) CHCR (stopped)
        bus.iop_write32(0xBF80_152C, 0xFE01_2340); // Ch 9 (SIF0) TADR
        assert_eq!(bus.iop_read32(0xBF80_1520), 0x0000_8000);
        assert_eq!(bus.iop_read32(0xBF80_1524), 0x0001_0008);
        assert_eq!(bus.iop_read32(0xBF80_1528), 0x0000_0701);
        assert_eq!(bus.iop_read32(0xBF80_152C), 0x0001_2340);
        assert_eq!(bus.pending_iop_mmio_error, None);
    }

    #[test]
    fn bus_vif0_and_vif1_scheduler_driven_dma_and_no_read_advances_time() {
        let mut bus = Bus::new();
        let ram_addr = 0x1000u32;

        // Place VIF0 packet in RDRAM: STCYCL(1,1), UNPACK V4-32 at VU0 Data[0] = [1, 2, 3, 4], MARK
        let packet = [
            (0x01u32 << 24) | 0x0101,    // STCYCL CL=1, WL=1
            (0x6Cu32 << 24) | (1 << 16), // UNPACK V4-32 NUM=1 addr=0
            1,
            2,
            3,
            4,
            (0x07u32 << 24) | 0xCAFE, // MARK 0xCAFE
            0,
        ];
        for (i, w) in packet.iter().enumerate() {
            bus.write32(0x8000_0000 | (ram_addr + (i as u32) * 4), *w);
        }

        // Program DMAC D0 (`VIF0`) Normal mode QWC=2
        bus.write32(0xB000_8010, ram_addr);
        bus.write32(0xB000_8020, 2);
        bus.write32(0xB000_8000, dmac::chcr_bits::STR | dmac::chcr_bits::DIR);

        // Poll `VIF0_STAT` and `VIF0_MARK` before any `step_timers`: must NOT advance time!
        let before_cycle = bus.scheduler.current_ee_cycle;
        for _ in 0..10 {
            assert_eq!(bus.read32(0xB000_3830), 0);
            let _ = bus.read32(0xB000_3800);
        }
        assert_eq!(bus.scheduler.current_ee_cycle, before_cycle);
        assert_eq!(bus.read32(0xB000_8020), 2); // QWC untouched until scheduler ticks

        // Step 6 EE cycles (3 BUSCLK beats): QWC 0..2 finish and update VU0 Data Mem + MARK
        bus.step_timers(6);
        assert_eq!(bus.read32(0xB000_3830), 0xCAFE);
        assert_eq!(bus.read32(0xB100_4000), 1);
        assert_eq!(bus.read32(0xB100_4004), 2);
        assert_eq!(bus.read32(0xB100_4008), 3);
        assert_eq!(bus.read32(0xB100_400C), 4);
        assert_eq!(bus.read32(0xB000_8020), 0);
        assert_eq!(bus.pending_ee_mmio_error, None);

        // Also test direct 128-bit `VIF1_FIFO` write forwarding `DIRECT` + `MSKPATH3` to `GifUnit`.
        bus.write128(
            0xB000_5000,
            Reg128::from_u32x4(
                (0x06u32 << 24) | 0x8000, // MSKPATH3(1)
                0,                        // NOP
                0,                        // NOP
                (0x50u32 << 24) | 1,      // DIRECT qwc=1 (payload begins at QWC 1)
            ),
        );
        bus.write128(0xB000_5000, Reg128::from_u32x4(10, 20, 30, 40));
        assert_eq!(bus.read32(0xB000_3020) & (1 << 1), 1 << 1); // `GIF_STAT.M3P == 1`
        assert_eq!(bus.gif.total_packets, 1);
        let meta = bus.gif.last_packet().expect("DIRECT packet stored");
        assert_eq!(
            bus.gif.read_packet_qwc(&meta, 0),
            Some(Reg128::from_u32x4(10, 20, 30, 40))
        );
    }

    #[test]
    fn bus_blocked_gif_path_never_advances_from_reads_and_writes_stay_event_driven() {
        let mut bus = Bus::new();

        // Pause GIF via `GIF_CTRL.PSE` (bit 3) and pre-set `GS_CSR.SIGNAL` (bit 0) -> stalled!
        bus.write32(0xB000_3000, 1 << 3);
        bus.write64(0xB200_1080, 0x1111_2222_0000_0000);
        // Set `GS_CSR.SIGNAL` via internal packet then block, OR pause + mask PATH3 via `M3R`:
        bus.write32(0xB000_3010, 1 << 0); // M3R=1 (masks PATH3)

        // Write a 3-QWC PATH3 packet into `GIF_FIFO` (`0xB000_6000`):
        // GIFtag (NLOOP=2, EOP=1, PACKED, NREG=1, A+D) + LABEL(0xAA, 0xFF) + LABEL(0xBB00, 0xFF00)
        let tag = Reg128::from_u64_pair(2 | (1 << 15) | (1 << 60), 0xE);
        let q1 = Reg128::from_u64_pair((0xFF << 32) | 0xAA, 0x62);
        let q2 = Reg128::from_u64_pair((0xFF00 << 32) | 0xBB00, 0x62);
        bus.write128(0xB000_6000, tag);
        bus.write128(0xB000_6000, q1);
        bus.write128(0xB000_6000, q2);

        // Register writes MUST NOT synchronously run GIF to completion.
        assert_eq!(bus.gif.path3_fifo_len(), 3);
        assert_eq!(bus.read64(0xB200_1080), 0x1111_2222_0000_0000);

        // Polling reads MUST NOT advance blocked GIF state or scheduler cycle.
        let before_cycle = bus.scheduler.current_ee_cycle;
        for _ in 0..50 {
            let _ = bus.read32(0xB000_3020); // GIF_STAT
            let _ = bus.read32(0xB000_3040); // GIF_TAG0
            let _ = bus.read64(0xB200_1000); // GS_CSR
            let _ = bus.read64(0xB200_1080); // GS_SIGLBLID
        }
        assert_eq!(bus.scheduler.current_ee_cycle, before_cycle);
        assert_eq!(bus.gif.path3_fifo_len(), 3);
        assert_eq!(bus.read64(0xB200_1080), 0x1111_2222_0000_0000);

        // Advancing time while blocked (`PSE=1, M3R=1`) still makes ZERO progress.
        bus.step_timers(100);
        assert_eq!(bus.gif.path3_fifo_len(), 3);
        assert_eq!(bus.read64(0xB200_1080), 0x1111_2222_0000_0000);

        // Unblock `PSE` and `M3R`: register writes alone STILL must NOT execute GIF synchronously!
        bus.write32(0xB000_3000, 0);
        bus.write32(0xB000_3010, 0);
        assert_eq!(bus.gif.path3_fifo_len(), 3);

        // Scheduler progresses strictly bounded: beat 1 -> tag only (0xAA not yet written);
        // beat 2 -> q1 (0xAA written), beat 3 -> q2 (0xBBAA written).
        bus.step_timers(2);
        assert_eq!(bus.gif.path3_fifo_len(), 2);
        assert_eq!(bus.read64(0xB200_1080), 0x1111_2222_0000_0000);

        bus.step_timers(2);
        assert_eq!(bus.gif.path3_fifo_len(), 1);
        assert_eq!(bus.read64(0xB200_1080), 0x1111_22AA_0000_0000);

        bus.step_timers(2);
        assert_eq!(bus.gif.path3_fifo_len(), 0);
        assert_eq!(bus.read64(0xB200_1080), 0x1111_BBAA_0000_0000);
    }

    #[test]
    fn bus_d2_gif_path3_signal_stall_unstalls_on_csr_clear() {
        let mut bus = Bus::new();

        // Build a 3-QWC DMA D2 packet in RAM at 0x4000:
        // GIFtag (NLOOP=2, EOP=1, PACKED, NREG=1, A+D), SIGNAL(0xF0, 0xF0), SIGNAL(0x05, 0x0F).
        let addr = 0x4000usize;
        let tag = Reg128::from_u64_pair(2 | (1 << 15) | (1 << 60), 0xE);
        let s1 = Reg128::from_u64_pair((0xF0 << 32) | 0xF0, 0x60);
        let s2 = Reg128::from_u64_pair((0x0F << 32) | 0x05, 0x60);
        for (i, q) in [tag, s1, s2].iter().enumerate() {
            bus.ram[addr + i * 16..addr + (i + 1) * 16].copy_from_slice(&q.0.to_le_bytes());
        }

        bus.write64(0xB200_1080, 0x1234_5678_0000_0000);
        bus.write32(0xB000_A010, addr as u32);
        bus.write32(0xB000_A020, 3);
        bus.write32(0xB000_A000, dmac::chcr_bits::STR | dmac::chcr_bits::DIR);

        // Advance past DMA + first SIGNAL; second SIGNAL must stall cleanly leaving FQC == 1!
        bus.step_timers(20);
        assert_eq!(bus.read32(0xB000_A000) & dmac::chcr_bits::STR, 0);
        assert_eq!(bus.read64(0xB200_1000) & 1, 1);
        assert_eq!(bus.read64(0xB200_1080), 0x1234_5678_0000_00F0);
        assert_eq!(bus.gif.path3_fifo_len(), 1);

        // Reads never unstall or advance it.
        for _ in 0..20 {
            let _ = bus.read64(0xB200_1000);
            let _ = bus.read32(0xB000_3020);
        }
        assert_eq!(bus.gif.path3_fifo_len(), 1);

        // Writing GS_CSR.SIGNAL=1 clears stall -> schedules GifTick -> processes s2 cleanly.
        bus.write64(0xB200_1000, 1);
        bus.step_timers(4);
        assert_eq!(bus.read64(0xB200_1000) & 1, 1);
        assert_eq!(bus.read64(0xB200_1080), 0x1234_5678_0000_00F5);
        assert_eq!(bus.gif.path3_fifo_len(), 0);
    }

    fn make_giftag_qwc(
        nloop: u16,
        eop: bool,
        pre: bool,
        prim: u16,
        flg: u8,
        nregs: u8,
        regs: u64,
    ) -> Reg128 {
        let mut lo = u64::from(nloop & 0x7FFF);
        if eop {
            lo |= 1 << 15;
        }
        if pre {
            lo |= 1 << 46;
        }
        lo |= u64::from(prim & 0x7FF) << 47;
        lo |= u64::from(flg & 0x3) << 58;
        lo |= u64::from(nregs & 0xF) << 60;
        Reg128::from_u64_pair(lo, regs)
    }

    #[test]
    fn bus_vu1_xgkick_e_bit_drain_and_second_kick_stall() {
        use crate::bus::gs_stub::gs_reg;
        use crate::vu::micro::UPPER_BIT_E;

        let mut bus = Bus::new();
        let nop_upper: u32 = 0x0000_02FF;
        let nop_lower: u32 = 0x8000_033C;
        let xgkick = |is: u32| -> u32 { 0x8000_0000 | (is << 11) | 0x6FC };
        let iaddiu = |it: u32, is: u32, imm15: u32| -> u32 {
            (0x08 << 25) | (((imm15 >> 11) & 0xF) << 21) | (it << 16) | (is << 11) | (imm15 & 0x7FF)
        };

        // Write a 4-QWC PACKED A+D GIF packet in VU1 Data Memory at QWC 0x010 (0xB100_C100):
        // tag (NLOOP=3, EOP=1) + 3 register writes (FOGCOL, CLAMP_1, LABEL).
        let p1 = [
            make_giftag_qwc(3, true, false, 0, 0, 1, 0xE),
            Reg128::from_u64_pair(0x0011_2233, u64::from(gs_reg::FOGCOL)),
            Reg128::from_u64_pair(0x0000_0005, u64::from(gs_reg::CLAMP_1)),
            Reg128::from_u64_pair((0xFFFFu64 << 32) | 0x1234, u64::from(gs_reg::LABEL)),
        ];
        for (i, q) in p1.iter().enumerate() {
            bus.write128(0xB100_C000 + (0x10 + i as u32) * 16, *q);
        }

        // Part 1: Single XGKICK immediately followed by E-bit.
        // VU1 halts (`vu1.running == false`) BEFORE PATH1 finishes draining; GIF PATH1 must
        // keep draining cleanly all the way to `EOP == 1`!
        let prog_e_bit = [
            (nop_upper, iaddiu(1, 0, 0x0010)),
            (UPPER_BIT_E | nop_upper, xgkick(1)),
            (nop_upper, nop_lower),
        ];
        for (i, &(u, l)) in prog_e_bit.iter().enumerate() {
            bus.write32(0xB100_8000 + (i as u32) * 8, l);
            bus.write32(0xB100_8004 + (i as u32) * 8, u);
        }
        bus.start_vu1_micro(0);
        // Step 6 EE cycles (3 VU steps): VU1 runs LIW 0..2 and halts via E-bit while PATH1 is mid-stream.
        bus.step_timers(6);
        assert!(!bus.vu1.running, "VU1 must have halted via E-bit");
        assert!(
            bus.gif.path1_stream_active(),
            "GIF PATH1 must still be draining after VU1 halted"
        );
        // Advance scheduler to finish draining all 4 QWCs to EOP == 1.
        bus.step_timers(16);
        assert!(!bus.gif.path1_stream_active());
        assert!(!bus.gif.is_any_path_busy());
        assert_eq!(bus.gs.internal_reg(gs_reg::FOGCOL), 0x0011_2233);
        assert_eq!(bus.gs.internal_reg(gs_reg::CLAMP_1), 0x0000_0005);
        assert_eq!(bus.gs.siglblid >> 32, 0x1234);

        // Part 2: Back-to-back XGKICK inside one VU1 microprogram.
        // Packet 2 at QWC 0x020 updates FOGCOL -> 0x0044_5566.
        let p2 = [
            make_giftag_qwc(1, true, false, 0, 0, 1, 0xE),
            Reg128::from_u64_pair(0x0044_5566, u64::from(gs_reg::FOGCOL)),
        ];
        for (i, q) in p2.iter().enumerate() {
            bus.write128(0xB100_C000 + (0x20 + i as u32) * 16, *q);
        }

        // Program:
        // 0: IADDIU vi01, vi00, 0x0010
        // 1: IADDIU vi02, vi00, 0x0020
        // 2: XGKICK vi01                (starts PATH1 packet 1 concurrently)
        // 3: XGKICK vi02                (queues packet 2 -> stalls LIW 4 until packet 1 EOP!)
        // 4: IADDIU vi05, vi00, 0x00AA  (sentinel proving stall happened BEFORE executing LIW 4)
        // 5: E-bit NOP / NOP
        let prog_two_kicks = [
            (nop_upper, iaddiu(1, 0, 0x0010)),
            (nop_upper, iaddiu(2, 0, 0x0020)),
            (nop_upper, xgkick(1)),
            (nop_upper, xgkick(2)),
            (nop_upper, iaddiu(5, 0, 0x00AA)),
            (UPPER_BIT_E | nop_upper, nop_lower),
            (nop_upper, nop_lower),
        ];
        for (i, &(u, l)) in prog_two_kicks.iter().enumerate() {
            bus.write32(0xB100_8000 + (i as u32) * 8, l);
            bus.write32(0xB100_8004 + (i as u32) * 8, u);
        }
        bus.vu1.reset_unit();
        bus.start_vu1_micro(0);

        // Step 2 EE cycles per BUSCLK beat (`1:1` 294.912 MHz EE/VU1 = 2 VU1 LIWs per BUSCLK):
        // - Beat 1 (EE +2): LIW 0 (`IADDIU vi01`), LIW 1 (`IADDIU vi02`)
        // - Beat 2 (EE +2): LIW 2 (`XGKICK vi01` schedules GifTick at +2), LIW 3 (`XGKICK vi02`
        //   queues kick 2 & sets `xgkick_stall = true`), then scheduler drains QWC 1/4 of p1
        for _ in 0..2 {
            bus.step_timers(2);
        }
        assert!(bus.vu1.running);
        assert!(bus.vu1.xgkick_stall);
        assert_eq!(bus.vu1.tpc, 4);
        assert_eq!(bus.vu1.read_vi(5), 0); // LIW 4 has NOT executed yet!

        // Beats 3 & 4 drain QWC 2/4 and 3/4 of p1: VU1 stays stalled at TPC=4 (`vi05 == 0`).
        for _ in 0..2 {
            bus.step_timers(2);
            assert!(bus.vu1.xgkick_stall);
            assert_eq!(bus.vu1.tpc, 4);
            assert_eq!(bus.vu1.read_vi(5), 0);
        }

        // Beat 5 drains QWC 4/4 (EOP == 1) of p1 -> promotes p2 and clears `xgkick_stall`!
        bus.step_timers(2);
        assert!(!bus.vu1.xgkick_stall);
        assert_eq!(bus.vu1.read_vi(5), 0); // LIW 4 runs on the next VU step after unstall.

        // Beat 6 runs LIW 4 (`IADDIU vi05, 0x00AA`) & LIW 5 (E-bit), and remaining beats finish p2.
        bus.step_timers(2);
        assert_eq!(bus.vu1.read_vi(5), 0x00AA);
        for _ in 0..8 {
            bus.step_timers(2);
        }
        assert!(!bus.vu1.running);
        assert!(!bus.vu1.xgkick_stall);
        assert!(!bus.gif.is_any_path_busy());
        assert_eq!(bus.gs.internal_reg(gs_reg::FOGCOL), 0x0044_5566);
    }

    #[test]
    fn bus_d1_vif1_vram_readback_wakes_on_fdr_and_busdir_toggle() {
        use crate::bus::gs_stub::gs_reg;
        use ps2_gs::PixelFormat;

        let mut bus = Bus::new();
        for x in 0..4u32 {
            bus.gs.core.vram.write_pixel_raw(
                PixelFormat::Psmct32,
                0,
                1,
                x,
                0,
                0x80A0_0000 | (x + 1),
            );
        }

        // Send TRXDIR=1 setup via GIF_FIFO (`PATH3`) and drain it.
        let setup = [
            make_giftag_qwc(4, true, false, 0, 0, 1, 0xE),
            Reg128::from_u64_pair(1u64 << 16, u64::from(gs_reg::BITBLTBUF)),
            Reg128::from_u64_pair(0, u64::from(gs_reg::TRXPOS)),
            Reg128::from_u64_pair((1u64 << 32) | 4u64, u64::from(gs_reg::TRXREG)),
            Reg128::from_u64_pair(1, u64::from(gs_reg::TRXDIR)),
        ];
        for q in setup {
            bus.write128(0xB000_6000, q);
        }
        bus.step_timers(12);
        assert!(bus.gs.is_local_to_host_active());

        // Case 1: Arm D1 DIR=0 BEFORE setting VIF1_STAT.FDR=1 and GS_BUSDIR=1.
        bus.write32(0xB000_9010, 0x0001_0000); // D1_MADR
        bus.write32(0xB000_9020, 1); // D1_QWC = 1 (4 pixels)
        bus.write32(0xB000_9000, dmac::chcr_bits::STR); // DIR=0, MOD=0, STR=1
        bus.step_timers(10);
        assert_eq!(bus.read32(0xB000_9020), 1); // Still stalled!

        // Toggle FDR=1 (still stalled while GS_BUSDIR == 0).
        bus.write32(0xB000_3C00, 1 << 23);
        bus.step_timers(10);
        assert_eq!(bus.read32(0xB000_9020), 1);

        // Toggle GS_BUSDIR=1 -> wakes D1 immediately and finishes readback with CIS1!
        bus.write64(0xB200_1040, 1);
        bus.step_timers(4);
        assert_eq!(bus.read32(0xB000_9000) & dmac::chcr_bits::STR, 0);
        assert_eq!(bus.read32(0xB000_9020), 0);
        assert_ne!(bus.read32(0xB000_E010) & (1 << 1), 0); // D_STAT.CIS1
        for x in 0..4u32 {
            assert_eq!(
                bus.read32(0x8001_0000 + x * 4),
                0x80A0_0000 | (x + 1),
                "pixel {x} mismatch"
            );
        }

        // Reset BUSDIR=0 and FDR=0, prepare a second TRXDIR=1 transfer.
        bus.write64(0xB200_1040, 0);
        bus.write32(0xB000_3C00, 0);
        bus.write32(0xB000_E010, 1 << 1); // W1C CIS1
        for q in setup {
            bus.write128(0xB000_6000, q);
        }
        bus.step_timers(12);
        assert!(bus.gs.is_local_to_host_active());

        // Case 2: Set GS_BUSDIR=1 and arm D1 DIR=0 BEFORE setting VIF1_STAT.FDR=1!
        bus.write64(0xB200_1040, 1);
        bus.write32(0xB000_9010, 0x0001_1000);
        bus.write32(0xB000_9020, 1);
        bus.write32(0xB000_9000, dmac::chcr_bits::STR);
        bus.step_timers(10);
        assert_eq!(bus.read32(0xB000_9020), 1); // Stalled waiting for FDR=1

        // Writing VIF1_STAT.FDR=1 must wake D1 immediately!
        bus.write32(0xB000_3C00, 1 << 23);
        bus.step_timers(4);
        assert_eq!(bus.read32(0xB000_9000) & dmac::chcr_bits::STR, 0);
        assert_eq!(bus.read32(0xB000_9020), 0);
        assert_ne!(bus.read32(0xB000_E010) & (1 << 1), 0);
        for x in 0..4u32 {
            assert_eq!(bus.read32(0x8001_1000 + x * 4), 0x80A0_0000 | (x + 1));
        }
        assert_eq!(bus.pending_ee_mmio_error, None);
        assert_eq!(bus.dmac.unimplemented_transfer, None);
    }

    #[test]
    fn bus_end_to_end_3d_pipeline_d1_vif1_vu1_xgkick_gs_raster_d1_readback() {
        use crate::bus::gs_stub::gs_reg;
        use crate::vu::micro::UPPER_BIT_E;

        let mut bus = Bus::new();

        // ---------------------------------------------------------------------
        // 1. Setup 64x64 PSMCT32 framebuffer (`FBP=0, FBW=1`), clear to #102030,
        //    and upload a 4x4 PSMCT32 two-tone texture at `TBP0=0x0040, TBW=1`.
        // ---------------------------------------------------------------------
        // A+D setup: PRMODECONT, FRAME_1, ZBUF_1 (ZMSK=1), XYOFFSET_1 (2048,2048),
        // SCISSOR_1 (0..=63), TEST_1 (ZTE=1, ZTST=ALWAYS), CLAMP_1 (CLAMP), TEX1_1 (NEAREST),
        // BITBLTBUF/TRXPOS/TRXREG/TRXDIR=0 for 4x4 texture at TBP0=0x0040, followed by IMAGE tag.
        let mut init_qwcs: Vec<Reg128> = vec![
            make_giftag_qwc(12, false, false, 0, 0, 1, 0xE),
            Reg128::from_u64_pair(1, u64::from(gs_reg::PRMODECONT)),
            Reg128::from_u64_pair(
                1u64 << 16, // FBP=0, FBW=1 (64px), PSMCT32
                u64::from(gs_reg::FRAME_1),
            ),
            Reg128::from_u64_pair(
                (1u64 << 32) | 0x0080, // ZBP=0x80, ZMSK=1
                u64::from(gs_reg::ZBUF_1),
            ),
            Reg128::from_u64_pair(
                (0x8000u64 << 32) | 0x8000u64, // XYOFFSET=(2048.0, 2048.0)
                u64::from(gs_reg::XYOFFSET_1),
            ),
            Reg128::from_u64_pair(
                (63u64 << 48) | (63u64 << 16), // SCISSOR=(0..=63, 0..=63)
                u64::from(gs_reg::SCISSOR_1),
            ),
            Reg128::from_u64_pair(
                (1u64 << 16) | (1u64 << 17), // ZTE=1, ZTST=ALWAYS(1)
                u64::from(gs_reg::TEST_1),
            ),
            Reg128::from_u64_pair(0x0005, u64::from(gs_reg::CLAMP_1)),
            Reg128::from_u64_pair(0, u64::from(gs_reg::TEX1_1)),
            Reg128::from_u64_pair(
                (1u64 << 48) | (0x0040u64 << 32), // DBP=0x40, DBW=1, DPSM=PSMCT32
                u64::from(gs_reg::BITBLTBUF),
            ),
            Reg128::from_u64_pair(0, u64::from(gs_reg::TRXPOS)),
            Reg128::from_u64_pair((4u64 << 32) | 4u64, u64::from(gs_reg::TRXREG)),
            Reg128::from_u64_pair(0, u64::from(gs_reg::TRXDIR)),
            // IMAGE upload of 4x4 texture (4 QWCs = 16 pixels): cols 0..1 = #C06040, cols 2..3 = #20A0E0.
            make_giftag_qwc(4, false, false, 0, 2, 1, 0),
        ];
        for _row in 0..4 {
            init_qwcs.push(Reg128::from_u32x4(
                0x8040_60C0,
                0x8040_60C0,
                0x80E0_A020,
                0x80E0_A020,
            ));
        }

        // Bind TEX0_1 (`TBP0=0x40, TBW=1, PSMCT32, TW=2 [4], TH=2 [4], TCC=1, TFX=0 Modulate`)
        // and draw 64x64 flat background clear sprite (`#102030`, `0x8030_2010`).
        let tex0_val = 0x0040u64 | (1u64 << 14) | (2u64 << 26) | (2u64 << 30) | (1u64 << 34);
        init_qwcs.push(make_giftag_qwc(5, true, false, 0, 0, 1, 0xE));
        init_qwcs.push(Reg128::from_u64_pair(tex0_val, u64::from(gs_reg::TEX0_1)));
        init_qwcs.push(Reg128::from_u64_pair(0x0006, u64::from(gs_reg::PRIM))); // Sprite flat
        init_qwcs.push(Reg128::from_u64_pair(
            0x3F80_0000_8030_2010u64,
            u64::from(gs_reg::RGBAQ),
        ));
        init_qwcs.push(Reg128::from_u64_pair(
            (0x8000u64 << 16) | 0x8000u64,
            u64::from(gs_reg::XYZ2),
        ));
        init_qwcs.push(Reg128::from_u64_pair(
            ((0x8000u64 + (64 << 4)) << 16) | (0x8000u64 + (64 << 4)),
            u64::from(gs_reg::XYZ2),
        ));

        // Send init packet via DMAC D2 (`PATH3`) Normal mode from EE RDRAM `0x0002_0000`.
        let init_ram = 0x0002_0000usize;
        for (i, q) in init_qwcs.iter().enumerate() {
            bus.ram[init_ram + i * 16..init_ram + (i + 1) * 16].copy_from_slice(&q.0.to_le_bytes());
        }
        bus.write32(0xB000_A010, init_ram as u32);
        bus.write32(0xB000_A020, init_qwcs.len() as u32);
        bus.write32(0xB000_A000, dmac::chcr_bits::STR | dmac::chcr_bits::DIR);
        for _ in 0..80 {
            bus.step_timers(2);
        }
        assert_eq!(bus.read32(0xB000_A000) & dmac::chcr_bits::STR, 0);
        assert!(!bus.gif.is_any_path_busy());

        // ---------------------------------------------------------------------
        // 2. Assemble VU1 vertex-transform microprogram (`MPG` upload via VIF1):
        //    Reads `TOP` via `XTOP vi01`, loads scale/offset (`[top+0]`, `[top+1]`),
        //    copies GIFtag (`[top+2]`) + 3 vertices' UV/RGBA, transforms 3 positions
        //    via `MUL` + `ADD` + `FTOI4` into `[top+16..top+25]`, executes `XGKICK`,
        //    and halts with `E`-bit.
        // ---------------------------------------------------------------------
        let nop_u: u32 = 0x0000_02FF;
        let nop_l: u32 = 0x8000_033C;
        let mul_xyzw = |fd: u32, fs: u32, ft: u32| -> u32 {
            (0xF << 21) | (ft << 16) | (fs << 11) | (fd << 6) | 0x2A
        };
        let add_xyzw = |fd: u32, fs: u32, ft: u32| -> u32 {
            (0xF << 21) | (ft << 16) | (fs << 11) | (fd << 6) | 0x28
        };
        let ftoi4_xyzw =
            |ft: u32, fs: u32| -> u32 { (0xF << 21) | (ft << 16) | (fs << 11) | 0x17D };
        let lq = |ft: u32, imm11: u32, is: u32| -> u32 {
            (0xF << 21) | (ft << 16) | (is << 11) | (imm11 & 0x7FF)
        };
        let sq = |fs: u32, imm11: u32, it: u32| -> u32 {
            (0x01 << 25) | (0xF << 21) | (it << 16) | (fs << 11) | (imm11 & 0x7FF)
        };
        let xtop = |it: u32| -> u32 { 0x8000_0000 | (it << 16) | 0x6BC };
        let xgkick = |is: u32| -> u32 { 0x8000_0000 | (is << 11) | 0x6FC };
        let iaddiu = |it: u32, is: u32, imm15: u32| -> u32 {
            (0x08 << 25) | (((imm15 >> 11) & 0xF) << 21) | (it << 16) | (is << 11) | (imm15 & 0x7FF)
        };

        let vu1_prog: &[(u32, u32)] = &[
            // Setup base pointers and load scale (vf01), offset (vf02), GIFtag (vf03).
            (nop_u, xtop(1)),
            (nop_u, iaddiu(2, 1, 16)), // vi02 = TOP + 16 (output GIF packet)
            (nop_u, lq(1, 0, 1)),      // vf01 = scale
            (nop_u, lq(2, 1, 1)),      // vf02 = offset (+2048.0, +2048.0, z, 0)
            (nop_u, lq(3, 2, 1)),      // vf03 = GIFtag
            (nop_u, sq(3, 0, 2)),      // [out+0] = GIFtag
            // Vertex 0: copy UV/RGBA, transform pos -> [out+3]
            (nop_u, lq(4, 3, 1)),
            (nop_u, sq(4, 1, 2)),
            (nop_u, lq(5, 4, 1)),
            (nop_u, sq(5, 2, 2)),
            (nop_u, lq(6, 5, 1)),
            (mul_xyzw(7, 6, 1), nop_l),
            (add_xyzw(8, 7, 2), nop_l),
            (ftoi4_xyzw(9, 8), nop_l),
            (nop_u, sq(9, 3, 2)),
            // Vertex 1: copy UV/RGBA, transform pos -> [out+6]
            (nop_u, lq(4, 6, 1)),
            (nop_u, sq(4, 4, 2)),
            (nop_u, lq(5, 7, 1)),
            (nop_u, sq(5, 5, 2)),
            (nop_u, lq(6, 8, 1)),
            (mul_xyzw(7, 6, 1), nop_l),
            (add_xyzw(8, 7, 2), nop_l),
            (ftoi4_xyzw(9, 8), nop_l),
            (nop_u, sq(9, 6, 2)),
            // Vertex 2: copy UV/RGBA, transform pos -> [out+9]
            (nop_u, lq(4, 9, 1)),
            (nop_u, sq(4, 7, 2)),
            (nop_u, lq(5, 10, 1)),
            (nop_u, sq(5, 8, 2)),
            (nop_u, lq(6, 11, 1)),
            (mul_xyzw(7, 6, 1), nop_l),
            (add_xyzw(8, 7, 2), nop_l),
            (ftoi4_xyzw(9, 8), nop_l),
            (nop_u, sq(9, 9, 2)),
            // Kick GIF PATH1 at `vi02` and halt cleanly via E-bit + delay slot.
            (UPPER_BIT_E | nop_u, xgkick(2)),
            (nop_u, nop_l),
        ];

        // Helper to push a 12-QWC triangle buffer (`scale`, `offset`, `GIFtag`, 3x `(UV, RGBA, pos)`).
        let pack_tri_buf = |scale: [f32; 4],
                            offset: [f32; 4],
                            rgba: [u32; 4],
                            verts: [([u32; 2], [f32; 3]); 3]|
         -> Vec<u32> {
            let mut words = Vec::with_capacity(12 * 4);
            for f in scale {
                words.push(f.to_bits());
            }
            for f in offset {
                words.push(f.to_bits());
            }
            // GIFtag: PACKED, NLOOP=3, EOP=1, PRE=1, PRIM=0x011B (Tri+Gouraud+TME+FST),
            // NREGS=3, REGS = [UV(3), RGBAQ(1), XYZ2(4)] -> 0x413.
            let tag = make_giftag_qwc(3, true, true, 0x011B, 0, 3, 0x413);
            words.extend_from_slice(tag.u32_lanes());
            for (uv_fp, pos) in verts {
                words.extend_from_slice(&[uv_fp[0], uv_fp[1], 0, 0]);
                words.extend_from_slice(&rgba);
                words.extend_from_slice(&[pos[0].to_bits(), pos[1].to_bits(), pos[2].to_bits(), 0]);
            }
            words
        };

        // Buffer 0 (Triangle A -> screen (4,4), (36,4), (4,36), unity white modulation)
        let tri_a = pack_tri_buf(
            [16.0, 16.0, 1.0, 1.0],
            [2052.0, 2052.0, 100.0, 0.0],
            [0x80, 0x80, 0x80, 0x80],
            [
                ([0, 0], [0.0, 0.0, 0.0]),
                ([64, 0], [2.0, 0.0, 0.0]),
                ([0, 64], [0.0, 2.0, 0.0]),
            ],
        );
        // Buffer 1 (Triangle B -> screen (38,36), (58,36), (38,56), tinted modulation)
        let tri_b = pack_tri_buf(
            [10.0, 10.0, 1.0, 1.0],
            [2086.0, 2084.0, 100.0, 0.0],
            [0x80, 0x40, 0x40, 0x80],
            [
                ([0, 0], [0.0, 0.0, 0.0]),
                ([64, 0], [2.0, 0.0, 0.0]),
                ([0, 64], [0.0, 2.0, 0.0]),
            ],
        );

        // ---------------------------------------------------------------------
        // 3. Build VIF1 command stream in EE RDRAM and transfer via DMAC D1 Source Chain:
        //    MPG (upload VU1 prog at 0) + BASE(0) + OFST(0x40) + STCYCL(1,1) +
        //    UNPACK V4-32 FLG=1 NUM=12 (Buffer 0) + MSCAL(0) +
        //    UNPACK V4-32 FLG=1 NUM=12 (Buffer 1) + MSCAL(0) + FLUSH.
        // ---------------------------------------------------------------------
        let mut vif_words: Vec<u32> = Vec::new();
        // MPG NUM = vu1_prog.len(), addr = 0 (`0x4A`)
        vif_words.push((0x4Au32 << 24) | ((vu1_prog.len() as u32) << 16));
        for &(u, l) in vu1_prog {
            vif_words.push(l);
            vif_words.push(u);
        }
        vif_words.push(0x03u32 << 24); // BASE = 0x000
        vif_words.push((0x02u32 << 24) | 0x0040); // OFST = 0x040
        vif_words.push((0x01u32 << 24) | 0x0101); // STCYCL CL=1, WL=1
                                                  // UNPACK V4-32 (`0x6C`), NUM=12, FLG=1 (bit 15 -> add TOPS = 0x000), addr=0
        vif_words.push((0x6Cu32 << 24) | (12u32 << 16) | (1u32 << 15));
        vif_words.extend_from_slice(&tri_a);
        vif_words.push(0x14u32 << 24); // MSCAL 0 (latches TOP=0, swaps DBF=1 -> TOPS=0x40, runs VU1)
                                       // UNPACK V4-32 (`0x6C`), NUM=12, FLG=1 (adds TOPS = 0x040!), addr=0
        vif_words.push((0x6Cu32 << 24) | (12u32 << 16) | (1u32 << 15));
        vif_words.extend_from_slice(&tri_b);
        vif_words.push(0x14u32 << 24); // MSCAL 0 (waits for VU1, latches TOP=0x40, runs VU1)
        vif_words.push(0x11u32 << 24); // FLUSH (waits for VU1 + GIF PATH1 to complete)
        while !vif_words.len().is_multiple_of(4) {
            vif_words.push(0); // Pad to QWC boundary with NOP
        }
        let vif_qwc = (vif_words.len() / 4) as u32;

        // Place DMAC D1 Source Chain (`END`, QWC = vif_qwc) at EE RDRAM `0x0003_0000`.
        let chain_ram = 0x0003_0000usize;
        let dmatag_lo = (vif_qwc & 0xFFFF) | (7u32 << 28); // END
        bus.ram[chain_ram..chain_ram + 4].copy_from_slice(&dmatag_lo.to_le_bytes());
        bus.ram[chain_ram + 4..chain_ram + 8].copy_from_slice(&0u32.to_le_bytes());
        for (i, w) in vif_words.iter().enumerate() {
            let off = chain_ram + 16 + i * 4;
            bus.ram[off..off + 4].copy_from_slice(&w.to_le_bytes());
        }

        // Launch DMAC D1 (`VIF1`) Source Chain (`DIR=1, MOD=1, STR=1`).
        bus.write32(0xB000_9030, chain_ram as u32);
        bus.write32(
            0xB000_9000,
            dmac::chcr_bits::DIR | (1 << 2) | dmac::chcr_bits::STR,
        );

        // Step deterministically until D1, VIF1, VU1, and GIF are completely idle.
        for _ in 0..600 {
            bus.step_timers(2);
            if (bus.read32(0xB000_9000) & dmac::chcr_bits::STR) == 0
                && bus.vif1.is_idle()
                && !bus.vu1.running
                && !bus.gif.is_any_path_busy()
            {
                break;
            }
        }
        assert_eq!(bus.read32(0xB000_9000) & dmac::chcr_bits::STR, 0);
        assert!(bus.vif1.is_idle());
        assert!(!bus.vu1.running);
        assert!(!bus.gif.is_any_path_busy());
        assert_eq!(bus.vif1.top, 0x0040); // Confirms second buffer TOP swap happened!

        // ---------------------------------------------------------------------
        // 4. Read back entire 64x64 PSMCT32 framebuffer (`1024` QWCs) into EE RDRAM
        //    at `0x0004_0000` via hardware `TRXDIR=1 + VIF1_STAT.FDR=1 + GS_BUSDIR=1 + DMAC D1 DIR=0`.
        // ---------------------------------------------------------------------
        let readback_setup = [
            make_giftag_qwc(4, true, false, 0, 0, 1, 0xE),
            Reg128::from_u64_pair(1u64 << 16, u64::from(gs_reg::BITBLTBUF)), // SBP=0, SBW=1, PSMCT32
            Reg128::from_u64_pair(0, u64::from(gs_reg::TRXPOS)),
            Reg128::from_u64_pair((64u64 << 32) | 64u64, u64::from(gs_reg::TRXREG)),
            Reg128::from_u64_pair(1, u64::from(gs_reg::TRXDIR)), // Local -> Host
        ];
        for q in readback_setup {
            bus.write128(0xB000_6000, q);
        }
        bus.step_timers(12);
        assert!(bus.gs.is_local_to_host_active());

        let fb_out_ram = 0x0004_0000u32;
        bus.write32(0xB000_E010, 1 << 1); // Clear D_STAT.CIS1
        bus.write32(0xB000_3C00, 1 << 23); // VIF1_STAT.FDR = 1 (VIF1 -> Mem)
        bus.write64(0xB200_1040, 1); // GS_BUSDIR = 1 (GS -> EE)
        bus.write32(0xB000_9010, fb_out_ram); // D1_MADR
        bus.write32(0xB000_9020, 1024); // D1_QWC = 64 * 64 * 4 / 16
        bus.write32(0xB000_9000, dmac::chcr_bits::STR); // DIR=0, MOD=0, STR=1

        for _ in 0..1100 {
            bus.step_timers(2);
            if (bus.read32(0xB000_9000) & dmac::chcr_bits::STR) == 0 {
                break;
            }
        }
        assert_eq!(bus.read32(0xB000_9000) & dmac::chcr_bits::STR, 0);
        assert_eq!(bus.read32(0xB000_9020), 0);
        assert_ne!(bus.read32(0xB000_E010) & (1 << 1), 0); // D_STAT.CIS1 set!

        // Restore normal EE -> GS bus direction.
        bus.write64(0xB200_1040, 0);
        bus.write32(0xB000_3C00, 0);

        let fb_pixel = |x: u32, y: u32| -> u32 {
            let off = (fb_out_ram as usize) + ((y * 64 + x) as usize) * 4;
            u32::from_le_bytes([
                bus.ram[off],
                bus.ram[off + 1],
                bus.ram[off + 2],
                bus.ram[off + 3],
            ])
        };

        // Assert exact pixels read back into EE RDRAM!
        // Background outside both triangles:
        assert_eq!(fb_pixel(60, 4), 0x8030_2010);
        assert_eq!(fb_pixel(2, 2), 0x8030_2010);
        // Triangle A (Buffer 0, TOP=0x000, textured unity modulation):
        assert_eq!(fb_pixel(8, 8), 0x8040_60C0); // Left half of 4x4 texture
        assert_eq!(fb_pixel(24, 6), 0x80E0_A020); // Right half of 4x4 texture
                                                  // Triangle B (Buffer 1, TOP=0x040, tinted modulation via double-buffered XTOP + XGKICK):
        assert_eq!(fb_pixel(40, 40), 0x8020_30C0); // Left half * (0x80, 0x40, 0x40) >> 7
        assert_eq!(fb_pixel(50, 38), 0x8070_5020); // Right half * (0x80, 0x40, 0x40) >> 7

        assert_eq!(bus.pending_ee_mmio_error, None);
        assert_eq!(bus.dmac.unimplemented_transfer, None);
    }

    #[test]
    fn iop_cdvd_mmio_async_ncmd_irq2_scmd_and_ext_rom_window() {
        let mut bus = Bus::new();

        // Unpopulated rom1/rom2/erom window returns 0xFF open-bus (Option A) without errors.
        assert_eq!(bus.iop_read8(0xBE00_0000), 0xFF);
        assert_eq!(bus.iop_read32(0xBE40_0000), 0xFFFF_FFFF);
        assert_eq!(bus.read32(0xBE00_0000), 0xFFFF_FFFF);
        assert_eq!(bus.pending_iop_mmio_error, None);
        assert_eq!(bus.pending_ee_mmio_error, None);

        // Attach synthetic companions and verify rom1/erom/rom2 + MEC override.
        let companions = BiosCompanions {
            mec: Some([0x02, 0x06, 0x00, 0x00]),
            nvm: None,
            rom1: Some(vec![0x12, 0x34, 0x56, 0x78].into_boxed_slice()),
            rom2: Some(vec![0xAA, 0xBB, 0xCC, 0xDD].into_boxed_slice()),
            erom: Some(vec![0xDE, 0xAD, 0xBE, 0xEF].into_boxed_slice()),
            ..BiosCompanions::default()
        };
        bus.load_bios_companions(&companions);
        assert_eq!(bus.iop_read32(0xBE00_0000), 0x7856_3412);
        assert_eq!(bus.iop_read32(0xBE04_0000), 0xEFBE_ADDE);
        assert_eq!(bus.iop_read32(0xBE40_0000), 0xDDCC_BBAA);

        // S-command 0x03:0x00 MechaconVersion via IOP MMIO (0xBF40_2016..=0xBF40_2018).
        assert_ne!(bus.iop_read8(0xBF40_2017) & 0x40, 0); // RFIFO empty
        bus.iop_write8(0xBF40_2017, 0x00);
        bus.iop_write8(0xBF40_2016, 0x03);
        let mut mv = [0u8; 4];
        for slot in &mut mv {
            assert_eq!(bus.iop_read8(0xBF40_2017) & 0x40, 0);
            *slot = bus.iop_read8(0xBF40_2018);
        }
        assert_eq!(mv, [0x02, 0x06, 0x00, 0x00]);
        assert_ne!(bus.iop_read8(0xBF40_2017) & 0x40, 0);

        // Async N-command (Standby = 0x02) -> busy until Scheduler fires CdvdNcmdComplete -> IRQ2.
        assert_eq!(bus.iop_read8(0xBF40_2005) & 0xC0, 0x40);
        bus.iop_write8(0xBF40_2004, 0x02);
        assert_eq!(bus.iop_read8(0xBF40_2005) & 0xC0, 0x80);
        assert_eq!(bus.iop_intc.read_stat() & IopIrqFlags::CDVD.bits(), 0);

        bus.step_timers(ps2_cdvd::controller::NCMD_QUICK_EE_CYCLES as u32);
        assert_eq!(bus.iop_read8(0xBF40_2005) & 0xC0, 0x40);
        assert_eq!(bus.iop_read8(0xBF40_2008), 0x02);
        assert_ne!(bus.iop_intc.read_stat() & IopIrqFlags::CDVD.bits(), 0);

        // W1C acknowledge CDVD I_STAT.
        bus.iop_write8(0xBF40_2008, 0x02);
        assert_eq!(bus.iop_read8(0xBF40_2008), 0x00);

        // Undocumented CDVD offset (0x1F40_2009) still fails fast cleanly.
        assert_eq!(bus.pending_iop_mmio_error, None);
        let _ = bus.iop_read8(0xBF40_2009);
        assert_eq!(
            bus.pending_iop_mmio_error,
            Some(UnimplementedIopRegister {
                paddr: 0x1F40_2009,
                width: 1,
                is_write: false,
                value: 0,
            })
        );
    }

    #[test]
    fn boardinf_3204_dve_3218_and_strict_fail_fast_3208() {
        let mut bus = Bus::new();

        // Option A default: 0x1F80_3204 returns 0x60 on both EE and IOP (8/16/32-bit).
        assert_eq!(bus.read8(0xBF80_3204), 0x60);
        assert_eq!(bus.read16(0xBF80_3204), 0x0060);
        assert_eq!(bus.read32(0xBF80_3204), 0x0000_0060);
        assert_eq!(bus.iop_read8(0xBF80_3204), 0x60);
        assert_eq!(bus.iop_read32(0xBF80_3204), 0x0000_0060);

        // 0x1F80_3218 DVE latch is shared R/W across EE and IOP.
        bus.iop_write8(0xBF80_3218, 0x5A);
        assert_eq!(bus.read8(0xBF80_3218), 0x5A);
        bus.write8(0xBF80_3218, 0xA5);
        assert_eq!(bus.iop_read8(0xBF80_3218), 0xA5);
        assert_eq!(bus.pending_ee_mmio_error, None);
        assert_eq!(bus.pending_iop_mmio_error, None);

        // Adjacent unmapped 0x1F80_3208 still fails fast on both CPUs.
        let _ = bus.read32(0xBF80_3208);
        assert_eq!(
            bus.pending_ee_mmio_error.map(|e| e.paddr),
            Some(0x1F80_3208)
        );
        let _ = bus.iop_read32(0xBF80_3208);
        assert_eq!(
            bus.pending_iop_mmio_error.map(|e| e.paddr),
            Some(0x1F80_3208)
        );
    }

    #[test]
    fn iop_timer_t5_mmio_scheduler_irq_and_hblank_vblank_recurrence() {
        let mut bus = Bus::new();

        // Program Timer 5 (`0xBF80_14A0`): 32-bit, target=4, prescale /8 (bits 13..=14 = 1 => 64 EE/tick),
        // zero-return + compare IRQ + repeat, using 16-bit write on MODE just like `timrman.c`.
        bus.iop_write32(0xBF80_14A8, 4);
        bus.iop_write16(
            0xBF80_14A4,
            (iop_timers::iop_timer_mode::ZERO_RETURN
                | iop_timers::iop_timer_mode::CMP_IRQ_EN
                | iop_timers::iop_timer_mode::REPEAT_IRQ
                | (1 << 13)) as u16,
        );
        assert_eq!(bus.iop_read32(0xBF80_14A0), 0);

        // Step 2 ticks (128 EE cycles): pure COUNT read returns 2, no IRQ yet.
        bus.step_timers(128);
        assert_eq!(bus.iop_read32(0xBF80_14A0), 2);
        assert_eq!(bus.iop_intc.read_stat() & IopIrqFlags::TMR5.bits(), 0);

        // Step 2 more ticks (total 256 EE cycles): compare match -> TMR5 IRQ + CMP flag set.
        bus.step_timers(128);
        assert_ne!(bus.iop_intc.read_stat() & IopIrqFlags::TMR5.bits(), 0);
        let mode_first = bus.iop_read16(0xBF80_14A4);
        assert_ne!(
            u32::from(mode_first) & iop_timers::iop_timer_mode::CMP_IRQ_FLAG,
            0
        );
        assert_ne!(
            u32::from(mode_first) & iop_timers::iop_timer_mode::IRQ_ENABLED,
            0
        );
        let mode_second = bus.iop_read16(0xBF80_14A4);
        assert_eq!(
            u32::from(mode_second) & iop_timers::iop_timer_mode::CMP_IRQ_FLAG,
            0
        );
        assert_ne!(
            u32::from(mode_second) & iop_timers::iop_timer_mode::IRQ_ENABLED,
            0
        );

        // Program Timer 1 (`0xBF80_1110`, HBlank-clocked) and verify HBlank event ticks it!
        bus.iop_write16(0xBF80_1118, 1);
        bus.iop_write16(
            0xBF80_1114,
            (iop_timers::iop_timer_mode::EXT_SIGNAL
                | iop_timers::iop_timer_mode::CMP_IRQ_EN
                | iop_timers::iop_timer_mode::ZERO_RETURN) as u16,
        );
        bus.step_timers(crate::scheduler::NTSC_HBLANK_EE_CYCLES as u32);
        assert_ne!(bus.iop_intc.read_stat() & IopIrqFlags::TMR1.bits(), 0);
        assert_eq!(bus.pending_iop_mmio_error, None);
    }

    #[test]
    fn sif0_sif1_bidirectional_dma_backpressure_and_ee_cop0_ip2_ip3() {
        use crate::ee::cop0::{cause_bits, cop0_reg};
        use crate::ee::EeCpuState;

        let mut bus = Bus::new();
        let ee = EeCpuState::new();

        // Enable IOP DMAC globally (`DMACEN=1`, `DMACINTEN=1`, `DICR.23=1`, Ch 9/10 enabled in `DPCR2`,
        // Ch 9 completion mask bit 18 + Ch 10 tag IRQ enable bit 10 in `DICR2`).
        bus.iop_write32(0xBF80_1578, 1);
        bus.iop_write32(0xBF80_157C, 1);
        bus.iop_write32(0xBF80_10F4, 1 << 23);
        bus.iop_write32(0xBF80_1570, (1 << 11) | (1 << 15));
        bus.iop_write32(0xBF80_1574, (1 << 18) | (1 << 19) | (1 << 10));

        // 1. Verify IOP 0x1F80_1450 bit 1 rising edge raises EE IntcFlags::SBUS -> COP0.Cause.IP2 (IP_INT0).
        bus.write32(0xB000_F010, IntcFlags::SBUS.bits()); // Toggle INTC_MASK.SBUS = 1
        assert_eq!(ee.read_cop0(cop0_reg::CAUSE, &bus) & cause_bits::IP_INT0, 0);
        bus.iop_write32(0xBF80_1450, 0x02);
        assert_ne!(bus.intc.read_stat() & IntcFlags::SBUS.bits(), 0);
        assert_ne!(ee.read_cop0(cop0_reg::CAUSE, &bus) & cause_bits::IP_INT0, 0);
        bus.write32(0xB000_F000, IntcFlags::SBUS.bits()); // W1C
        assert_eq!(ee.read_cop0(cop0_reg::CAUSE, &bus) & cause_bits::IP_INT0, 0);

        // 2. SIF0 (`IOP Ch 9 -> EE Ch 5`): transfer 45 words (non-QWC-aligned, >32-word FIFO capacity ->
        //    exercises backpressure & 3-word QWC zero-padding) from IOP RAM 0x0001_0000 to EE RAM 0x0005_0000!
        //    Arm EE Ch 5 FIRST while FIFO is empty to confirm receiver-armed-first wait.
        let payload_words = 45usize;
        let payload_qwc = payload_words.div_ceil(4) as u32; // 12 QWCs = 48 words
        for i in 0..payload_words {
            bus.iop_write32(0x0001_0000 + (i as u32) * 4, 0xA000_0000 | (i as u32));
        }
        // Build `sif_info_t` tag at IOP RAM 0x0000_8000:
        // w0 = src_addr | END | IRQ, w1 = 45 words, w2 = EE DestTag (END id=7, qwc=12), w3 = ee_dst 0x0005_0000.
        bus.iop_write32(0x0000_8000, 0x0001_0000 | (1 << 30) | (1 << 31));
        bus.iop_write32(0x0000_8004, payload_words as u32);
        bus.iop_write32(0x0000_8008, payload_qwc | (7 << 28));
        bus.iop_write32(0x0000_800C, 0x0005_0000);

        // Enable EE D_STAT.CIM5 (bit 21) and arm EE Ch 5 (`MOD=1`, `TIE=1`, `STR=1`) before IOP starts.
        bus.write32(0xB000_E010, 1 << 21);
        bus.write32(
            0xB000_C000,
            (1 << 2) | dmac::chcr_bits::TIE | dmac::chcr_bits::STR,
        );
        bus.step_timers(10);
        assert_ne!(bus.read32(0xB000_C000) & dmac::chcr_bits::STR, 0);
        assert_eq!(ee.read_cop0(cop0_reg::CAUSE, &bus) & cause_bits::IP_INT1, 0);

        // Start IOP Ch 9 (`TADR = 0x8000`, `CHCR = 0x0100_0701`: DIR=1, extra_tag=1, MOD=3, STR=1).
        bus.iop_write32(0xBF80_152C, 0x0000_8000);
        bus.iop_write32(0xBF80_1528, 0x0100_0701);
        for _ in 0..40 {
            bus.step_timers(2);
        }

        // Verify both sides completed, EE COP0.Cause.IP3 (IP_INT1) asserted via D_STAT.CIS5,
        // IOP DICR2 bit 26 & IRQ3 asserted, and all 45 words + 3 zero-pad words landed in EE RAM!
        assert_eq!(bus.read32(0xB000_C000) & dmac::chcr_bits::STR, 0);
        assert_eq!(bus.iop_read32(0xBF80_1528) & (1 << 24), 0);
        assert_ne!(bus.read32(0xB000_E010) & (1 << 5), 0); // D_STAT.CIS5
        assert_ne!(ee.read_cop0(cop0_reg::CAUSE, &bus) & cause_bits::IP_INT1, 0);
        assert_ne!(bus.iop_read32(0xBF80_1574) & (1 << 26), 0); // DICR2 ch 9 flag
        assert_ne!(bus.iop_intc.read_stat() & IopIrqFlags::DMA.bits(), 0);
        for i in 0..payload_words {
            assert_eq!(
                bus.read32(0x8005_0000 + (i as u32) * 4),
                0xA000_0000 | (i as u32)
            );
        }
        for pad_i in payload_words..48 {
            assert_eq!(bus.read32(0x8005_0000 + (pad_i as u32) * 4), 0);
        }

        // 3. SIF1 (`EE Ch 6 -> IOP Ch 10`): transfer 41 words (11 QWCs, >32-word FIFO capacity)
        //    using EE Source Chain `TTE=1` (`REF`/`END`) with IOP tag `IRQ=1, END=0` so IOP Ch 10
        //    raises `DICR2` bit 27 via `TQE` (bit 10) AND stays continuously armed!
        bus.write32(0xB000_E010, (1 << 5) | (1 << 21) | (1 << 22)); // W1C CIS5, toggle CIM5 off & CIM6 on
        bus.iop_write32(0xBF80_1574, (1 << 26) | (1 << 10)); // W1C ch 9 flag, keep TQE bit 10
        bus.iop_write32(0xBF80_1070, !IopIrqFlags::DMA.bits());
        assert_eq!(ee.read_cop0(cop0_reg::CAUSE, &bus) & cause_bits::IP_INT1, 0);

        let s1_words = 41usize;
        let s1_qwc = s1_words.div_ceil(4) as u32; // 11 QWCs
                                                  // EE Source Chain `REFE` (`id=0`) at 0x0006_0000 pointing to EE payload at 0x0006_1000,
                                                  // with TTE words `[iop_dst | IRQ(bit 30), s1_words]`.
        bus.write32(0x8006_0000, s1_qwc); // id=0 (REFE), qwc=11
        bus.write32(0x8006_0004, 0x0006_1000); // source addr
        bus.write32(0x8006_0008, 0x0002_0000 | (1 << 30)); // IOP dst=0x20000, IRQ=1, END=0
        bus.write32(0x8006_000C, s1_words as u32);
        for i in 0..s1_words {
            bus.write32(0x8006_1000 + (i as u32) * 4, 0xB000_0000 | (i as u32));
        }
        // Pre-fill sentinel at word 41 in IOP RAM to confirm 3 QWC pad words are discarded cleanly!
        bus.iop_write32(0x0002_0000 + (s1_words as u32) * 4, 0xDEAD_BEEF);

        // Arm IOP Ch 10 (`CHCR = 0x4100_0300`: MOD=3 chain, DIR=0, STR=1) first, then start EE Ch 6.
        bus.iop_write32(0xBF80_1538, 0x4100_0300);
        bus.write32(0xB000_C430, 0x0006_0000);
        bus.write32(
            0xB000_C400,
            dmac::chcr_bits::DIR | (1 << 2) | dmac::chcr_bits::TTE | dmac::chcr_bits::STR,
        );
        for _ in 0..40 {
            bus.step_timers(2);
        }

        // EE Ch 6 finished + D_STAT.CIS6 asserted COP0.Cause.IP3; IOP Ch 10 raised DICR2 bit 27 + IRQ3
        // AND remains armed (`STR == 1`) because `END == 0`!
        assert_eq!(bus.read32(0xB000_C400) & dmac::chcr_bits::STR, 0);
        assert_ne!(bus.read32(0xB000_E010) & (1 << 6), 0); // D_STAT.CIS6
        assert_ne!(ee.read_cop0(cop0_reg::CAUSE, &bus) & cause_bits::IP_INT1, 0);
        assert_ne!(bus.iop_read32(0xBF80_1538) & (1 << 24), 0); // Still armed for next SIF1 packet!
        assert_ne!(bus.iop_read32(0xBF80_1574) & (1 << 27), 0); // DICR2 ch 10 flag via TQE
        assert_ne!(bus.iop_intc.read_stat() & IopIrqFlags::DMA.bits(), 0);
        for i in 0..s1_words {
            assert_eq!(
                bus.iop_read32(0x0002_0000 + (i as u32) * 4),
                0xB000_0000 | (i as u32)
            );
        }
        assert_eq!(
            bus.iop_read32(0x0002_0000 + (s1_words as u32) * 4),
            0xDEAD_BEEF
        );
        assert_eq!(bus.pending_ee_mmio_error, None);
        assert_eq!(bus.pending_iop_mmio_error, None);
    }

    #[test]
    fn sio2_iop_dma_ch11_ch12_dualshock2_poll_and_irqs() {
        let mut bus = Bus::new();

        // Enable IOP DMAC globally + Ch 11/12 in DPCR2 + Ch 11/12 completion masks in DICR2.
        bus.iop_write32(0xBF80_1578, 1);
        bus.iop_write32(0xBF80_157C, 1);
        bus.iop_write32(0xBF80_10F4, 1 << 23);
        bus.iop_write32(0xBF80_1570, (1 << 19) | (1 << 23));
        bus.iop_write32(0xBF80_1574, (1 << 20) | (1 << 21));

        // Reset SIO2 FIFOs (`CTRL = 0x0C`) and program SEND3[0] for Port 0, 8 bytes TX/RX.
        bus.iop_write32(0xBF80_8268, 0x0C);
        bus.iop_write32(0xBF80_8200, (8 << 8) | (8 << 18));
        bus.iop_write32(0xBF80_8204, 0);

        // Place DualShock 2 `0x42` poll command in IOP RAM at 0x0003_0000 (2 words = 8 bytes).
        let tx = [0x01u8, 0x42, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00];
        bus.iop_ram[0x0003_0000..0x0003_0008].copy_from_slice(&tx);

        // Mirror `sio2man.c`: arm Ch 11 (SIO2in) AND Ch 12 (SIO2out) BEFORE writing `SIO2_CTRL |= 1`!
        bus.iop_write32(0xBF80_1540, 0x0003_0000);
        bus.iop_write32(0xBF80_1544, (1 << 16) | 2); // 1 block of 2 words
        bus.iop_write32(0xBF80_1548, 0x0100_0201); // Slice, DIR=1, STR=1 -> runs Ch 11 immediately

        bus.iop_write32(0xBF80_1550, 0x0003_0100);
        bus.iop_write32(0xBF80_1554, (1 << 16) | 2);
        bus.iop_write32(0xBF80_1558, 0x0100_0200); // Slice, DIR=0, STR=1 -> waits for CTRL.0!

        assert_eq!(bus.iop_read32(0xBF80_1548) & (1 << 24), 0); // Ch 11 done
        assert_ne!(bus.iop_read32(0xBF80_1558) & (1 << 24), 0); // Ch 12 still waiting!
        assert_eq!(bus.iop_intc.read_stat() & IopIrqFlags::SIO2.bits(), 0);

        // Execute SIO2 batch (`CTRL = 0x01`): drains Ch 12 into 0x0003_0100 and raises IRQ 17 + DMA Ch 12!
        bus.iop_write32(0xBF80_8268, 0x01);
        assert_eq!(bus.iop_read32(0xBF80_1558) & (1 << 24), 0);
        assert_eq!(bus.iop_read32(0xBF80_826C), sio2::SIO2_RECV1_CONNECTED);
        assert_ne!(bus.iop_intc.read_stat() & IopIrqFlags::SIO2.bits(), 0);
        assert_ne!(bus.iop_read32(0xBF80_1574) & (1 << 29), 0); // DICR2 Ch 12 flag
        assert_ne!(bus.iop_intc.read_stat() & IopIrqFlags::DMA.bits(), 0);

        // Verify DS2 neutral digital reply (`FF 41 5A FF FF FF FF FF`) landed in IOP RAM!
        assert_eq!(
            &bus.iop_ram[0x0003_0100..0x0003_0105],
            &[0xFF, 0x41, 0x5A, 0xFF, 0xFF]
        );
        assert_eq!(bus.pending_iop_mmio_error, None);
    }

    #[test]
    fn bus_dev9_early_dve_and_ipu_mmio_plus_fail_fast_boundaries() {
        let mut bus = Bus::new();

        // DEV9 `0x1F80_1460..=0x1F80_147F` accessible from both EE and IOP; reports no device attached.
        assert_eq!(bus.read16(0xBF80_146E), dev9::DEV9_REV_CXD9611_EXPBAY);
        assert_eq!(bus.iop_read16(0xBF80_1462) & 0x0003, 0x0003);
        bus.write16(0xBF80_1472, 1);
        bus.write16(0xBF80_1470, 0);
        assert_eq!(bus.iop_read16(0xBF80_1472), 1);

        // Early DVE I2C `0x1A00_0000..=0x1A00_001F` unblocks `0x1A00_0008` and I2C status polling.
        bus.write16(0xBA00_0008, 0x0003);
        assert_eq!(bus.read16(0xBA00_0008), 0x0003);
        bus.write16(0xBA00_0006, 0x0003);
        bus.write16(0xBA00_0002, 0x0042);
        bus.write16(0xBA00_0010, 0x0012);
        bus.write16(0xBA00_0012, 0x00CD);
        bus.write16(0xBA00_0000, 0x0082);
        assert_ne!(bus.read16(0xBA00_0006), 0);

        // IPU init registers `0x1000_2000..=0x1000_203F`: `RST`, `BCLR`, `IPU_BP`, `IPU_TOP`.
        bus.write64(0xB000_2000, 0x0000_0014); // BCLR BP=0x14
        assert_eq!(bus.read32(0xB000_2020), 0x14);
        assert_ne!(bus.read64(0xB000_2030) & (1u64 << 63), 0); // TOP busy when empty
        bus.ipu.busy = true;
        bus.write32(0xB000_2010, 1 << 30); // RST while busy raises EE IntcFlags::IPU
        assert_eq!(bus.read32(0xB000_2020), 0);
        assert_ne!(bus.intc.read_stat() & IntcFlags::IPU.bits(), 0);
        assert_eq!(bus.pending_ee_mmio_error, None);

        // `0x1A00_0020` outside the 32-byte EarlyDveI2c window remains strictly fail-fast.
        let _ = bus.read16(0xBA00_0020);
        assert_eq!(
            bus.pending_ee_mmio_error,
            Some(UnimplementedEeRegister {
                paddr: 0x1A00_0020,
                width: 2,
                is_write: false,
                value: 0,
            })
        );
    }

    #[test]
    fn spu2_pure_reads_voice_dma_ch4_ch7_and_timed_adma_streaming() {
        let mut bus = Bus::new();

        // Advance scheduler by 10 samples WITHOUT hitting a Spu2Batch (61,440 < 98,304 EE cycles):
        // reading SPU2 MMIO MUST NOT mutate state or advance `samples_generated`!
        bus.step_timers(61_440);
        assert_eq!(bus.spu2.samples_generated, 0);
        let _ = bus.iop_read16(0xBF90_0344);
        let _ = bus.iop_read32(0xBF90_07C0);
        assert_eq!(
            bus.spu2.samples_generated, 0,
            "SPU2 MMIO reads must stay strictly pure &self"
        );

        // Advance past first `Spu2Batch` (98,304 EE cycles = 16 samples).
        bus.step_timers(40_000);
        assert_eq!(bus.spu2.samples_generated, 16);

        // Enable IOP DMAC globally + Ch 4 (Core 0) & Ch 7 (Core 1) + IRQ masks.
        bus.iop_write32(0xBF80_1578, 1);
        bus.iop_write32(0xBF80_157C, 1);
        bus.iop_write32(0xBF80_10F0, 0x0777_7777 | (1 << 19)); // DPCR Ch 4 enable
        bus.iop_write32(0xBF80_10F4, (1 << 23) | (1 << 20)); // DICR master + Ch 4 mask
        bus.iop_write32(0xBF80_1570, 1 << 3); // DPCR2 Ch 7 enable
        bus.iop_write32(0xBF80_1574, 1 << 16); // DICR2 Ch 7 mask

        // Voice DMA Ch 4 (IOP -> SPU2 RAM at halfword 0x2800, 16 words = 64 bytes).
        for i in 0..16u32 {
            let w = 0x1000_0000 | (i * 0x0101);
            write_le_u32(&mut bus.iop_ram, 0x0004_0000 + (i as usize) * 4, w);
        }
        bus.iop_write16(0xBF90_01A8, 0x0000); // TSA_HI
        bus.iop_write16(0xBF90_01AA, 0x2800); // TSA_LO
        bus.iop_write16(0xBF90_019A, 0xC020); // CORE_ENABLE | UNMUTE | DMA_WRITE
        bus.iop_write32(0xBF80_10C0, 0x0004_0000); // Ch 4 MADR
        bus.iop_write32(0xBF80_10C4, (1 << 16) | 16); // 1 block x 16 words
        bus.iop_write32(0xBF80_10C8, 0x0100_0201); // Start, Slice, IOP->SPU2

        assert_eq!(bus.iop_read32(0xBF80_10C8) & (1 << 24), 0);
        assert_ne!(bus.iop_read16(0xBF90_0344) & 0x0080, 0); // STATX.7 DMA_READY
        assert_ne!(bus.iop_read32(0xBF80_10F4) & (1 << 28), 0); // DICR Ch 4 flag
        assert_ne!(bus.iop_intc.read_stat() & IopIrqFlags::DMA.bits(), 0);

        // Voice DMA Ch 7 (SPU2 RAM -> IOP RAM round-trip from halfword 0x2800).
        bus.iop_write16(0xBF90_05A8, 0x0000);
        bus.iop_write16(0xBF90_05AA, 0x2800);
        bus.iop_write16(0xBF90_059A, 0xC030); // CORE_ENABLE | UNMUTE | DMA_READ
        bus.iop_write32(0xBF80_1500, 0x0004_1000); // Ch 7 MADR
        bus.iop_write32(0xBF80_1504, (1 << 16) | 16);
        bus.iop_write32(0xBF80_1508, 0x0100_0200); // Start, Slice, SPU2->IOP
        assert_eq!(bus.iop_read32(0xBF80_1508) & (1 << 24), 0);
        assert_ne!(bus.iop_read32(0xBF80_1574) & (1 << 24), 0); // DICR2 Ch 7 flag
        for i in 0..16u32 {
            assert_eq!(
                bus.iop_read32(0x0004_1000 + i * 4),
                0x1000_0000 | (i * 0x0101)
            );
        }

        // Timed ADMA Streaming on Core 0 (3 blocks = 3,072 bytes = 768 words):
        // Starting Ch 4 fills 2 double buffers immediately and stays busy until 256 samples drain!
        bus.iop_write16(0xBF90_019A, 0xC000); // Core 0 ON + UNMUTE
        bus.iop_write16(0xBF90_0198, 0x00C0); // MMIX ADMA dry L/R
        bus.iop_write16(0xBF90_0760, 0x3FFF); // MVOLL
        bus.iop_write16(0xBF90_0762, 0x3FFF); // MVOLR
        bus.iop_write16(0xBF90_076C, 0x3FFF); // BVOLL
        bus.iop_write16(0xBF90_076E, 0x3FFF); // BVOLR
        bus.iop_write16(0xBF90_01B0, 0x0001); // ADMAS Core 0 start
        bus.iop_write32(0xBF80_10C0, 0x0005_0000);
        bus.iop_write32(0xBF80_10C4, (48 << 16) | 16); // 48 * 16 = 768 words = 3 ADMA blocks
        bus.iop_write32(0xBF80_10C8, 0x0100_0201);
        assert_ne!(
            bus.iop_read32(0xBF80_10C8) & (1 << 24),
            0,
            "3-block ADMA must stay active after filling the 2 initial double buffers"
        );
        // Step 256 samples (`256 * 6,144 = 1,572,864` EE cycles) -> buffer 0 empties, block 3 fills & completes DMA!
        for _ in 0..17 {
            bus.step_timers(98_304);
        }
        assert_eq!(
            bus.iop_read32(0xBF80_10C8) & (1 << 24),
            0,
            "3-block ADMA must complete cleanly after 256 samples drain buffer 0"
        );
        assert_eq!(bus.pending_iop_mmio_error, None);
    }

    #[test]
    fn ee_f510_dmac_enablew_resume_and_ipu_in_fifo_setiq_setvq() {
        let mut bus = Bus::new();

        // 1. `0x1000_F510` (`EE_F510` / VU0 watchdog control) resets to 0 and supports 32/16/8-bit R/W.
        assert_eq!(bus.read32(0xB000_F510), 0);
        bus.write32(0xB000_F510, 0x0000_0000);
        assert_eq!(bus.read32(0xB000_F510), 0);
        bus.write16(0xB000_F510, 0x1234);
        assert_eq!(bus.read16(0xB000_F510), 0x1234);
        bus.write8(0xB000_F510, 0x56);
        assert_eq!(bus.read32(0xB000_F510), 0x0000_1256);
        bus.write8(0xB000_F511, 0x78);
        assert_eq!(bus.read32(0xB000_F510), 0x0000_7856);
        assert_eq!(bus.pending_ee_mmio_error, None);

        // 2. `D_ENABLEW` (`0x1000_F590`) bit 16 suspends active EE DMA and resumes when cleared.
        bus.write32(0xB000_E000, 1); // D_CTRL.DMAE = 1
        bus.write32(0xB000_F590, 1 << 16); // D_ENABLEW suspend = 1
        assert_eq!(bus.read32(0xB000_F520), 1 << 16);
        // Place a 1-QWC EOP NLOOP=0 GIF tag at RDRAM 0x0001_0000 and arm GIF Ch 2 Normal mode.
        write_le_u64(&mut bus.ram, 0x0001_0000, 1 << 15); // EOP=1, NLOOP=0
        write_le_u64(&mut bus.ram, 0x0001_0008, 0);
        bus.write32(0xB000_A010, 0x0001_0000); // Ch 2 MADR
        bus.write32(0xB000_A020, 1); // Ch 2 QWC = 1
        bus.write32(0xB000_A000, 0x0000_0101); // Ch 2 CHCR: DIR=1, MOD=0, STR=1
        bus.step_timers(16);
        assert_ne!(
            bus.read32(0xB000_A000) & 0x100,
            0,
            "GIF Ch 2 must remain suspended across ticks while D_ENABLER bit 16 is set"
        );
        bus.write32(0xB000_F590, 0); // Resume DMAC!
        bus.step_timers(16);
        assert_eq!(
            bus.read32(0xB000_A000) & 0x100,
            0,
            "GIF Ch 2 must resume and complete when D_ENABLEW clears bit 16"
        );

        // 3. `# Initialize IPU` sequence via `0x1000_7010` (`IPU_in_FIFO`) + `SETIQ` + `SETVQ`.
        bus.write32(0xB000_2010, 1 << 30); // IPU_CTRL.RST
        for q in 0..4u8 {
            let base = q * 16;
            let lo = u64::from_le_bytes(std::array::from_fn(|i| base + (i as u8) + 1));
            let hi = u64::from_le_bytes(std::array::from_fn(|i| base + (i as u8) + 9));
            bus.write128(0xB000_7010, Reg128::from_u64_pair(lo, hi));
        }
        for q in 0..4u8 {
            let base = 0x80 + q * 16;
            let lo = u64::from_le_bytes(std::array::from_fn(|i| base + (i as u8)));
            let hi = u64::from_le_bytes(std::array::from_fn(|i| base + (i as u8) + 8));
            bus.write128(0xB000_7010, Reg128::from_u64_pair(lo, hi));
        }
        assert_eq!(bus.read32(0xB000_2010) & 0xF, 8); // IFC = 8 QWC
        bus.write64(0xB000_2000, 0x5000_0000); // SETIQ(IQM=0)
        bus.write64(0xB000_2000, 0x5800_0000); // SETIQ(IQM=1)
        assert_eq!(bus.ipu.intra_iq[0], 1);
        assert_eq!(bus.ipu.non_intra_iq[0], 0x80);
        bus.write128(0xB000_7010, Reg128::from_u64_pair(0x0002_0001_0004_0003, 0));
        bus.write128(0xB000_7010, Reg128::from_u64_pair(0, 0x7FFF_0010_0000_0000));
        bus.write64(0xB000_2000, 0x6000_0000); // SETVQ
        assert_eq!(bus.ipu.vq_clut[0], 0x0003);
        assert_eq!(bus.ipu.vq_clut[15], 0x7FFF);
        assert_eq!(bus.pending_ee_mmio_error, None);

        // 4. Undocumented `0x1000_F530` remains strictly fail-fast.
        let _ = bus.read32(0xB000_F530);
        assert_eq!(
            bus.pending_ee_mmio_error,
            Some(UnimplementedEeRegister {
                paddr: 0x1000_F530,
                width: 4,
                is_write: false,
                value: 0,
            })
        );
    }

    #[test]
    fn cdvd_iop_dma_ch3_prearm_multichunk_nodisc_disarm_and_fail_fast() {
        let mut bus = Bus::new();

        // Enable IOP DMAC globally + Ch 3 in DPCR (bit 15) + Ch 3 IRQ mask in DICR (bit 19).
        bus.iop_write32(0xBF80_1578, 1);
        bus.iop_write32(0xBF80_157C, 1);
        bus.iop_write32(0xBF80_10F0, 0x0777_7777 | (1 << 15));
        bus.iop_write32(0xBF80_10F4, (1 << 23) | (1 << 19));

        // 1. NoDisc safety: pre-arm Ch 3 before `GetToc` (`0x09`) with no disc inserted.
        // On N-cmd completion, `NoDisc` (`0x12`) must disarm Ch 3 cleanly so it never stays wedged.
        bus.iop_write8(0xBF40_2006, 0x00); // HOWTO
        bus.iop_write32(0xBF80_10B0, 0x0003_0000);
        bus.iop_write32(0xBF80_10B4, (32 << 16) | 8); // 256 words = 1024 B
        bus.iop_write32(0xBF80_10B8, 0x4100_0200); // Slice, DIR=0, STR=1, snoop bit 30
        assert_ne!(
            bus.iop_read32(0xBF80_10B8) & (1 << 24),
            0,
            "pre-armed Ch 3 must wait while staged_remaining == 0"
        );
        bus.iop_write8(0xBF40_2004, 0x09); // N-cmd GetToc (no disc)
        bus.step_timers(100_000); // Fire CdvdNcmdComplete (65,536 EE cycles)
        assert_eq!(bus.cdvd.last_error(), 0x12); // SCECdErNODISC
        assert_ne!(bus.iop_intc.read_stat() & IopIrqFlags::CDVD.bits(), 0);
        assert_eq!(
            bus.iop_read32(0xBF80_10B8) & (1 << 24),
            0,
            "NoDisc N-cmd error must disarm pre-armed Ch 3"
        );
        assert_eq!(
            bus.iop_read32(0xBF80_10F4) & (1 << 27),
            0,
            "Disarmed Ch 3 must not raise a spurious DMA completion IRQ"
        );
        bus.iop_write8(0xBF40_2008, 0x1F); // Ack CDVD I_STAT
        bus.iop_intc.write_stat(!IopIrqFlags::CDVD.bits());

        // 2. Mount 2-sector ISO and test `cdvdman.c` pre-armed + multi-chunk re-armed Slice DMA!
        let mut raw = vec![0u8; 2 * 2048];
        raw[0..4].copy_from_slice(&0xDEAD_C0DEu32.to_le_bytes());
        raw[2044..2048].copy_from_slice(&0x1111_2222u32.to_le_bytes());
        raw[2048..2052].copy_from_slice(&0xBEEF_CAFEu32.to_le_bytes());
        raw[4092..4096].copy_from_slice(&0x3333_4444u32.to_le_bytes());
        bus.cdvd.attach_disc(Box::new(
            ps2_cdvd::IsoImage::from_reader(std::io::Cursor::new(raw)).expect("iso"),
        ));

        // Pre-arm Ch 3 for 1 sector (512 words = 2048 B) BEFORE issuing 2-sector `ReadCd` (`0x06`).
        bus.iop_write8(0xBF40_2006, 128); // HOWTO = 128 B burst
        bus.iop_write32(0xBF80_10B0, 0x0003_1000);
        bus.iop_write32(0xBF80_10B4, (16 << 16) | 32); // 16 * 32 = 512 words = 2048 B
        bus.iop_write32(0xBF80_10B8, 0x4100_0200);
        for &b in &[0u8, 0, 0, 0, 2, 0, 0, 0, 0, 0, 0] {
            bus.iop_write8(0xBF40_2005, b); // LSN=0, count=2
        }
        bus.iop_write8(0xBF40_2004, 0x06); // ReadCd
        assert_ne!(bus.iop_read32(0xBF80_10B8) & (1 << 24), 0);

        // Advance past N-cmd read latency: Sector 0 drains into 0x0003_1000, raising DMA IRQ3 ONLY
        // (no premature CDVD IRQ2 while Sector 1 remains staged).
        bus.step_timers(120_000);
        assert_eq!(bus.iop_read32(0xBF80_10B8) & (1 << 24), 0);
        assert_eq!(bus.iop_read32(0xBF80_10B0), 0x0003_1800);
        assert_ne!(bus.iop_read32(0xBF80_10F4) & (1 << 27), 0); // DICR Ch 3 flag
        assert_ne!(bus.iop_intc.read_stat() & IopIrqFlags::DMA.bits(), 0);
        assert_eq!(bus.iop_intc.read_stat() & IopIrqFlags::CDVD.bits(), 0);
        assert_eq!(bus.iop_read8(0xBF40_2005) & 0xC0, 0x80); // Still BUSY awaiting Sector 1
        assert_eq!(bus.iop_read8(0xBF40_2008), 0x00);
        assert_eq!(bus.iop_read32(0x0003_1000), 0xDEAD_C0DE);
        assert_eq!(bus.iop_read32(0x0003_17FC), 0x1111_2222);
        assert_eq!(bus.cdvd.staged_remaining(), 2048);

        // Acknowledge DICR Ch 3 + IRQ3, then re-arm Ch 3 for Sector 1 (`intrh_dma_3` multi-chunk)!
        bus.iop_write32(0xBF80_10F4, (1 << 27) | (1 << 23) | (1 << 19));
        bus.iop_intc.write_stat(!IopIrqFlags::DMA.bits());
        bus.iop_write32(0xBF80_10B4, (16 << 16) | 32);
        bus.iop_write32(0xBF80_10B8, 0x4100_0200);
        assert_eq!(bus.iop_read32(0xBF80_10B8) & (1 << 24), 0);
        assert_eq!(bus.iop_read32(0x0003_1800), 0xBEEF_CAFE);
        assert_eq!(bus.iop_read32(0x0003_1FFC), 0x3333_4444);
        assert_eq!(bus.cdvd.staged_remaining(), 0);
        assert_ne!(bus.iop_read32(0xBF80_10F4) & (1 << 27), 0);
        assert_ne!(bus.iop_intc.read_stat() & IopIrqFlags::CDVD.bits(), 0);
        assert_eq!(bus.iop_read8(0xBF40_2005) & 0xC0, 0x40); // READY after final chunk
        assert_eq!(bus.iop_read8(0xBF40_2008), 0x03);
        assert_eq!(bus.pending_iop_mmio_error, None);

        // 3. Normal mode (`MOD=0`) drains `GetToc` (`2064` B = `516` words) cleanly; `DIR=1` fails fast.
        bus.iop_write8(0xBF40_2008, 0x1F);
        bus.iop_intc.write_stat(!IopIrqFlags::CDVD.bits());
        bus.iop_write8(0xBF40_2004, 0x09); // GetToc on DVD -> 2064 B
        bus.step_timers(100_000);
        assert_eq!(bus.cdvd.staged_remaining(), 2064);
        assert_eq!(bus.iop_intc.read_stat() & IopIrqFlags::CDVD.bits(), 0);
        bus.iop_write32(0xBF80_10B0, 0x0003_2000);
        bus.iop_write32(0xBF80_10B4, 516); // Normal mode BA=516 words
        bus.iop_write32(0xBF80_10B8, 0x0100_0000); // MOD=0, DIR=0, STR=1
        assert_eq!(bus.iop_read32(0xBF80_10B8) & (1 << 24), 0);
        assert_eq!(bus.cdvd.staged_remaining(), 0);
        assert_ne!(bus.iop_intc.read_stat() & IopIrqFlags::CDVD.bits(), 0);

        bus.iop_write32(0xBF80_10B8, 0x0100_0001); // Invalid DIR=1 (RAM -> CDVD)
        assert!(bus.pending_iop_mmio_error.is_some());
    }

    #[test]
    fn cdvd_multichunk_cnt17_readdvd_preserves_dicr19_until_final_chunk() {
        // Regression test for Phase 5 Step 5.0 (`CDVDFSV` `cnt=17` = `16 + 1` sector `ReadDvd`):
        // Premature `IRQ2` (`CDVD`) after chunk 0 caused `cdvdman_intr_cb` to call
        // `DisableIntr(IOP_IRQ_DMA_CDVD)` (clearing `DICR.19`) before chunk 1's DMA3 re-arm,
        // leaving chunk 1 with `irq3 = false` and stalling `CDVDFSV` in `sceCdSync(32)`.
        const SECTORS: usize = 32;
        const READ_LSN: u32 = 2;
        const READ_CNT: u32 = 17;
        const CHUNK0_SECTORS: u32 = 16;
        const CHUNK1_SECTORS: u32 = 1;
        const DVD_SECTOR_BYTES: usize = 2064;

        let mut bus = Bus::new();
        let mut raw = vec![0u8; SECTORS * 2048];
        for s in 0..SECTORS {
            let tag = 0x5034_0000u32 | (s as u32);
            let off = s * 2048;
            raw[off..off + 4].copy_from_slice(&tag.to_le_bytes());
        }
        bus.cdvd.attach_disc(Box::new(
            ps2_cdvd::IsoImage::from_reader(std::io::Cursor::new(raw)).expect("iso"),
        ));

        // Enable IOP DMAC globally, Ch 3 in DPCR (bit 15), and Ch 3 IRQ mask in DICR (bit 19).
        bus.iop_write32(0xBF80_1578, 1);
        bus.iop_write32(0xBF80_157C, 1);
        bus.iop_write32(0xBF80_10F0, 0x0777_7777 | (1 << 15));
        bus.iop_write32(0xBF80_10F4, (1 << 23) | (1 << 19));

        // Pre-arm DMA3 for chunk 0 (16 framed DVD sectors = 16 * 43 = 0x2B0 blocks * 12 words = 33,024 B)
        // matching `cdvdman_setdma3` (`HOWTO = 0x8C`, `BCR = 0x02B0_000C`, `CHCR = 0x4100_0200`).
        let buf_addr = 0x0003_46B8u32;
        bus.iop_write8(0xBF40_2006, 0x8C);
        bus.iop_write32(0xBF80_10B0, buf_addr);
        bus.iop_write32(0xBF80_10B4, ((CHUNK0_SECTORS * 43) << 16) | 12);
        bus.iop_write32(0xBF80_10B8, 0x4100_0200);

        // Issue `N-cmd 0x08 (ReadDvd)` for `lsn = 2, cnt = 17`.
        for &b in &READ_LSN.to_le_bytes() {
            bus.iop_write8(0xBF40_2005, b);
        }
        for &b in &READ_CNT.to_le_bytes() {
            bus.iop_write8(0xBF40_2005, b);
        }
        bus.iop_write8(0xBF40_2005, 0);
        bus.iop_write8(0xBF40_2005, 0);
        bus.iop_write8(0xBF40_2005, 0);
        bus.iop_write8(0xBF40_2004, 0x08);

        // Advance `NCMD_READ_EE_CYCLES`: chunk 0 (16 sectors) drains into IOP RAM.
        bus.step_timers(ps2_cdvd::controller::NCMD_READ_EE_CYCLES as u32);
        assert_eq!(bus.iop_read32(0xBF80_10B8) & (1 << 24), 0);
        assert_eq!(
            bus.cdvd.staged_remaining(),
            (CHUNK1_SECTORS as usize) * DVD_SECTOR_BYTES
        );
        // Verify chunk 0 first and last framed DVD sectors (12-byte header + user payload).
        assert_eq!(bus.iop_read32(buf_addr + 12), 0x5034_0000 | READ_LSN);
        let last_c0 = buf_addr + (CHUNK0_SECTORS - 1) * (DVD_SECTOR_BYTES as u32) + 12;
        assert_eq!(
            bus.iop_read32(last_c0),
            0x5034_0000 | (READ_LSN + CHUNK0_SECTORS - 1)
        );
        // DMA Ch 3 IRQ3 MUST fire for chunk 0, while CDVD IRQ2 MUST stay silent!
        assert_ne!(bus.iop_read32(0xBF80_10F4) & (1 << 27), 0);
        assert_ne!(bus.iop_intc.read_stat() & IopIrqFlags::DMA.bits(), 0);
        assert_eq!(
            bus.iop_intc.read_stat() & IopIrqFlags::CDVD.bits(),
            0,
            "CDVD IRQ2 must NOT fire while 1 sector remains staged"
        );
        assert_eq!(bus.iop_read8(0xBF40_2005) & 0xC0, 0x80); // N_STATUS = BUSY
        assert_eq!(bus.iop_read8(0xBF40_2008), 0x00); // CDVD I_STAT = 0
        assert_eq!(bus.iop_read8(0xBF40_200A), 0x06); // DRIVE_STATUS = READ

        // Model `intrh_dma_3` + `cdvdfsv_cb_read` (returns 0): ack DICR.27 + IRQ3 while keeping
        // `DICR.19 == 1` (since premature `cdvdman_intr_cb` never ran to call `DisableIntr`).
        bus.iop_write32(0xBF80_10F4, (1 << 27) | (1 << 23) | (1 << 19));
        bus.iop_intc.write_stat(!IopIrqFlags::DMA.bits());
        assert_ne!(bus.iop_read32(0xBF80_10F4) & (1 << 19), 0);

        // `CDVDFSV` re-arms DMA3 for chunk 1 (`1` sector = `0x002B_000C`, `CHCR = 0x4100_0200`).
        bus.iop_write32(0xBF80_10B8, 0);
        bus.iop_write32(0xBF80_10B0, buf_addr);
        bus.iop_write32(0xBF80_10B4, ((CHUNK1_SECTORS * 43) << 16) | 12);
        bus.iop_write32(0xBF80_10B8, 0x4100_0200);

        // Chunk 1 drains to 0 B -> BOTH DMA IRQ3 (`DICR.27`) and CDVD IRQ2 MUST now fire!
        assert_eq!(bus.iop_read32(0xBF80_10B8) & (1 << 24), 0);
        assert_eq!(bus.cdvd.staged_remaining(), 0);
        assert_eq!(
            bus.iop_read32(buf_addr + 12),
            0x5034_0000 | (READ_LSN + CHUNK0_SECTORS)
        );
        assert_ne!(
            bus.iop_read32(0xBF80_10F4) & (1 << 27),
            0,
            "chunk 1 must raise DICR.27 (irq3=true)"
        );
        assert_ne!(bus.iop_intc.read_stat() & IopIrqFlags::DMA.bits(), 0);
        assert_ne!(
            bus.iop_intc.read_stat() & IopIrqFlags::CDVD.bits(),
            0,
            "CDVD IRQ2 must fire once final chunk drains staged_remaining to 0"
        );
        assert_eq!(bus.iop_read8(0xBF40_2005) & 0xC0, 0x40); // N_STATUS = READY
        assert_eq!(bus.iop_read8(0xBF40_2008), 0x03); // DATA_READY | NCMD_COMPLETE
        assert_eq!(bus.iop_read8(0xBF40_200A), 0x0A); // DRIVE_STATUS = PAUSE

        // Model `cdvdman_intr_cb` disabling `DICR.19` AFTER final completion and acking IRQs.
        bus.iop_write32(0xBF80_10F4, (1 << 27) | (1 << 23)); // W1C bit 27, clear mask bit 19
        assert_eq!(bus.iop_read32(0xBF80_10F4) & (1 << 19), 0);
        bus.iop_write8(0xBF40_2008, 0x03);
        bus.iop_intc
            .write_stat(!(IopIrqFlags::CDVD | IopIrqFlags::DMA).bits());
        assert_eq!(bus.iop_read8(0xBF40_2008), 0x00);
        assert_eq!(bus.pending_iop_mmio_error, None);
    }

    #[test]
    fn cdvd_undrained_multichunk_read_recovers_via_break_new_ncmd_and_disarmed_dma3() {
        // Verify that an undrained multi-chunk data read never leaves `N_STATUS` permanently wedged
        // in `BUSY` across BREAK (`0x07`), a superseding N-command, disarmed DMA3 + re-arm / HOWTO,
        // or disc eject.
        let make_bus_with_undrained_2sec_read = |prearm_chunk0: bool| -> Bus {
            let mut bus = Bus::new();
            let raw = vec![0x5Au8; 4 * 2048];
            bus.cdvd.attach_disc(Box::new(
                ps2_cdvd::IsoImage::from_reader(std::io::Cursor::new(raw)).expect("iso"),
            ));
            bus.iop_write32(0xBF80_1578, 1);
            bus.iop_write32(0xBF80_157C, 1);
            bus.iop_write32(0xBF80_10F0, 0x0777_7777 | (1 << 15));
            bus.iop_write32(0xBF80_10F4, (1 << 23) | (1 << 19));
            if prearm_chunk0 {
                bus.iop_write8(0xBF40_2006, 0x8C);
                bus.iop_write32(0xBF80_10B0, 0x0003_4000);
                bus.iop_write32(0xBF80_10B4, (43 << 16) | 12); // 1 DVD sector = 2064 B
                bus.iop_write32(0xBF80_10B8, 0x4100_0200);
            }
            // ReadDvd LSN=0, cnt=2 (4128 B total).
            for &b in &[0u8, 0, 0, 0, 2, 0, 0, 0, 0, 0, 0] {
                bus.iop_write8(0xBF40_2005, b);
            }
            bus.iop_write8(0xBF40_2004, 0x08);
            bus.step_timers(ps2_cdvd::controller::NCMD_READ_EE_CYCLES as u32);
            assert!(bus.cdvd.staged_remaining() > 0);
            assert_eq!(bus.iop_read8(0xBF40_2005) & 0xC0, 0x80); // BUSY
            assert_eq!(bus.iop_read8(0xBF40_2008), 0x00); // I_STAT clear
            assert_eq!(bus.iop_intc.read_stat() & IopIrqFlags::CDVD.bits(), 0);
            bus
        };

        // 1. Recovery via BREAK (`0x1F40_2007`): clears BUSY, sets READY + SCECdErABRT + NCMD_COMPLETE, raises IRQ2.
        {
            let mut bus = make_bus_with_undrained_2sec_read(true);
            assert_eq!(bus.cdvd.staged_remaining(), 2064);
            bus.iop_write8(0xBF40_2007, 1);
            assert_eq!(bus.cdvd.staged_remaining(), 0);
            assert!(!bus.cdvd.is_awaiting_dma_completion());
            assert_eq!(bus.iop_read8(0xBF40_2005) & 0xC0, 0x40); // READY
            assert_eq!(bus.iop_read8(0xBF40_2006), 0x01); // SCECdErABRT
            assert_eq!(bus.iop_read8(0xBF40_2008), 0x02); // NCMD_COMPLETE
            assert_eq!(bus.iop_read8(0xBF40_200A), 0x0A); // PAUSE
            assert_ne!(bus.iop_intc.read_stat() & IopIrqFlags::CDVD.bits(), 0);
        }

        // 2. Recovery via superseding N-command (`Pause` `0x04`): drops undrained stream and completes cleanly.
        {
            let mut bus = make_bus_with_undrained_2sec_read(true);
            bus.iop_write8(0xBF40_2004, 0x04); // Pause
            assert_eq!(bus.cdvd.staged_remaining(), 0);
            assert_eq!(bus.iop_read8(0xBF40_2005) & 0xC0, 0x80); // BUSY for Pause
            bus.step_timers(ps2_cdvd::controller::NCMD_QUICK_EE_CYCLES as u32);
            assert_eq!(bus.iop_read8(0xBF40_2005) & 0xC0, 0x40); // READY
            assert_eq!(bus.iop_read8(0xBF40_2006), 0x00); // SCECdErNO
            assert_eq!(bus.iop_read8(0xBF40_2008), 0x02); // NCMD_COMPLETE
            assert_eq!(bus.iop_read8(0xBF40_200A), 0x0A); // PAUSE
            assert_ne!(bus.iop_intc.read_stat() & IopIrqFlags::CDVD.bits(), 0);
        }

        // 3. Disarmed DMA3 (`CHCR = 0` before N-cmd completion): stays BUSY/I_STAT=0 while staged,
        //    then recovers cleanly via (3a) later DMA3 arm, (3b) idle HOWTO, and (3c) eject_disc().
        {
            // 3a: Disarmed DMA3 -> later arm drains all 2 sectors and completes consistently.
            let mut bus = make_bus_with_undrained_2sec_read(false);
            assert_eq!(bus.cdvd.staged_remaining(), 4128);
            bus.iop_write32(0xBF80_10B8, 0); // Explicit disarm write
            assert_eq!(bus.iop_read8(0xBF40_2005) & 0xC0, 0x80); // Still BUSY awaiting drain/abort
            assert_eq!(bus.iop_read8(0xBF40_2008), 0x00);
            bus.iop_write32(0xBF80_10B0, 0x0003_4000);
            bus.iop_write32(0xBF80_10B4, ((2 * 43) << 16) | 12);
            bus.iop_write32(0xBF80_10B8, 0x4100_0200);
            assert_eq!(bus.cdvd.staged_remaining(), 0);
            assert_eq!(bus.iop_read8(0xBF40_2005) & 0xC0, 0x40); // READY
            assert_eq!(bus.iop_read8(0xBF40_2008), 0x03); // DATA_READY | NCMD_COMPLETE
            assert_ne!(bus.iop_intc.read_stat() & IopIrqFlags::CDVD.bits(), 0);

            // 3b: Disarmed DMA3 -> idle HOWTO (`0x06`) drops abandoned stream and restores READY/PAUSE.
            let mut bus = make_bus_with_undrained_2sec_read(false);
            bus.iop_write32(0xBF80_10B8, 0);
            bus.iop_write8(0xBF40_2006, 0x8C);
            assert_eq!(bus.cdvd.staged_remaining(), 0);
            assert!(!bus.cdvd.is_awaiting_dma_completion());
            assert_eq!(bus.iop_read8(0xBF40_2005) & 0xC0, 0x40); // READY (no BUSY wedge)
            assert_eq!(bus.iop_read8(0xBF40_2008), 0x00); // No spurious IRQ
            assert_eq!(bus.iop_read8(0xBF40_200A), 0x0A); // PAUSE

            // 3c: Disarmed DMA3 -> eject_disc() clears staged bytes and restores READY|ERROR/STOP.
            let mut bus = make_bus_with_undrained_2sec_read(false);
            bus.cdvd.eject_disc();
            assert_eq!(bus.cdvd.staged_remaining(), 0);
            assert!(!bus.cdvd.is_awaiting_dma_completion());
            assert_eq!(bus.iop_read8(0xBF40_2005), 0x41); // READY | ERROR (no BUSY wedge)
            assert_eq!(bus.iop_read8(0xBF40_2006), 0x12); // SCECdErNODISC
            assert_eq!(bus.iop_read8(0xBF40_200A), 0x00); // STOP
        }
    }

    #[test]
    fn osdsys_bringup_boardid_ee_cdvd_spu2_ext_and_sif1_no_tte_qwc_tag() {
        let mut bus = Bus::new();

        // 1. Retail `BoardID` (`0x1F80_3800`) reads 0 on EE/IOP; `0x1F80_3802` and writes stay fail-fast.
        assert_eq!(bus.read16(0xBF80_3800), 0);
        assert_eq!(bus.read32(0xBF80_3800), 0);
        assert_eq!(bus.iop_read32(0xBF80_3800), 0);
        assert_eq!(bus.pending_ee_mmio_error, None);
        let _ = bus.read16(0xBF80_3802);
        assert!(bus.pending_ee_mmio_error.take().is_some());
        bus.write16(0xBF80_3800, 1);
        assert!(bus.pending_ee_mmio_error.take().is_some());

        // 2. Shared SSBUS `CDVD` (`0x1F40_2000..=0x1F40_203F`) accessible from EE (`EELOAD` `0xBF40_2005`).
        assert_eq!(bus.read8(0xBF40_2005) & 0xC0, 0x40); // N_STATUS Ready, Test mode bit 4 == 0
        assert_eq!(bus.pending_ee_mmio_error, None);
        let _ = bus.read8(0xBF40_2009); // Undocumented CDVD offset stays fail-fast on EE too
        assert!(bus.pending_ee_mmio_error.take().is_some());

        // 3. Second 2 KB SSBUS SPU2 window (`0x1F90_0800..=0x1F90_0FFF`) handles `0x1F90_0B60`,
        //    while `0x1F90_1000` outside the two 2 KB windows stays fail-fast.
        bus.iop_write16(0xBF90_0760, 0x3FFF);
        bus.iop_write16(0xBF90_0B60, 0x0000);
        bus.iop_write16(0xBF90_0B62, 0x0000);
        assert_eq!(bus.iop_read16(0xBF90_0760), 0x3FFF);
        assert_eq!(bus.iop_read16(0xBF90_0B60), 0);
        assert_eq!(bus.pending_iop_mmio_error, None);
        let _ = bus.iop_read16(0xBF90_1000);
        assert!(bus.pending_iop_mmio_error.take().is_some());

        // 4. Retail EE `KERNEL` `SifSetDma` style `SIF1` (`CHCR = 0x0184`, `TTE = 0`, `DMACINTEN` reset = 1):
        //    IOP Destination-Chain tag occupies its own 128-bit quadword `[iop_dst | END, words, garbage, garbage]`
        //    ahead of the payload quadword, so `w2`/`w3` never overwrite `pkt->psize` in IOP RAM!
        bus.iop_write32(0xBF80_1578, 1); // DMACEN = 1 (note: DMACINTEN already resets to 1!)
        bus.iop_write32(0xBF80_10F4, 1 << 23);
        bus.iop_write32(0xBF80_1570, 1 << 15); // Ch 10 enable
        bus.iop_write32(0xBF80_1574, 1 << 19); // Ch 10 completion IRQ mask
        bus.iop_write32(0xBF80_1538, 0x4100_0300); // Arm IOP Ch 10 Dest-Chain

        // Staging buffer at EE RAM 0x0002_E340: QWC 0 = IOP tag + garbage w2/w3, QWC 1 = SIFCmdHeader (psize=16).
        bus.write32(0x8002_E340, 0x0001_9500 | (1 << 31)); // IOP dst = 0x19500, END = 1
        bus.write32(0x8002_E344, 4); // 4 words (16 B)
        bus.write32(0x8002_E348, 0xDEAD_0000); // Upper 64 bits of tag QWC must be discarded!
        bus.write32(0x8002_E34C, 0xBEEF_0000);
        bus.write32(0x8002_E350, 0x0000_0010); // pkt->psize = 16
        bus.write32(0x8002_E354, 0x0000_0000);
        bus.write32(0x8002_E358, 0x8000_0002); // SIF_CMD_INIT_CMD
        bus.write32(0x8002_E35C, 0x2008_C240);

        // EE Source-Chain `REFE` (`id=0, qwc=2`) at 0x0002_E140 with `CHCR = 0x0184` (`TTE = 0`)!
        bus.write32(0x8002_E140, 2); // REFE, QWC = 2
        bus.write32(0x8002_E144, 0x0002_E340);
        bus.write32(0xB000_E000, 1); // D_CTRL.DMAE = 1
        bus.write32(0xB000_C430, 0x0002_E140); // Ch 6 TADR
        bus.write32(0xB000_C400, 0x0000_0184); // STR=1, TIE=1, MOD=1, TTE=0
        for _ in 0..10 {
            bus.step_timers(2);
        }

        assert_eq!(bus.iop_read32(0xBF80_1538) & (1 << 24), 0);
        assert_ne!(bus.iop_intc.read_stat() & IopIrqFlags::DMA.bits(), 0);
        assert_eq!(bus.iop_read32(0x0001_9500), 0x0000_0010); // pkt->psize intact!
        assert_eq!(bus.iop_read32(0x0001_9508), 0x8000_0002); // SIF_CMD_INIT_CMD intact!
        assert_eq!(bus.iop_read32(0x0001_950C), 0x2008_C240);
    }

    #[test]
    fn sif_trace_captures_d6_ch10_and_sif_regs_with_zero_behavior_change() {
        let run_transfer = |enable_trace: bool| -> Bus {
            let mut bus = Bus::new();
            if enable_trace {
                bus.enable_sif_trace();
            }
            bus.write32(0xB000_F200, 0x0001_2340); // EE MSCOM
            bus.iop_write32(0xBD00_0010, 0x0001_9500); // IOP SMCOM

            bus.iop_write32(0xBF80_1578, 1); // DMACEN = 1
            bus.iop_write32(0xBF80_1570, 0x0000_8000); // DPCR2 enable Ch 10 (SIF1)
            bus.iop_write32(0xBF80_1574, 0x0088_0000); // DICR2 enable Ch 10 IRQ
            bus.iop_write32(0xBF80_1534, 0x0000_0020); // Ch 10 BCR
            bus.iop_write32(0xBF80_1538, 0x4100_0300); // Ch 10 CHCR: START | chain

            // Payload at 0x0002_E340: 16-byte IOP SIF1 tag + 16-byte payload (4 words).
            bus.write32(0x8002_E340, 0xC001_9500);
            bus.write32(0x8002_E344, 4);
            bus.write32(0x8002_E348, 0);
            bus.write32(0x8002_E34C, 0);
            bus.write32(0x8002_E350, 0x1111_2222);
            bus.write32(0x8002_E354, 0x3333_4444);
            bus.write32(0x8002_E358, 0x5555_6666);
            bus.write32(0x8002_E35C, 0x7777_8888);

            // EE D6 REFE chain tag at 0x0002_E140 (`qwc=2, TTE=0`).
            bus.write32(0x8002_E140, 2);
            bus.write32(0x8002_E144, 0x0002_E340);
            bus.write32(0xB000_E000, 1); // D_CTRL.DMAE = 1
            bus.write32(0xB000_C430, 0x0002_E140);
            bus.write32(0xB000_C400, 0x0000_0184);
            for _ in 0..10 {
                bus.step_timers(2);
            }
            bus
        };

        let plain = run_transfer(false);
        let traced = run_transfer(true);

        // Zero emulation behavior change when `--trace-sif` is enabled.
        assert_eq!(
            plain.iop_ram[0x19500..0x19510],
            traced.iop_ram[0x19500..0x19510]
        );
        assert_eq!(plain.sif.mscom, traced.sif.mscom);
        assert_eq!(plain.sif.smcom, traced.sif.smcom);
        assert_eq!(plain.iop_dmac.channels[10], traced.iop_dmac.channels[10]);
        assert_eq!(
            plain.dmac.channels[dmac::dmac_ch::SIF1],
            traced.dmac.channels[dmac::dmac_ch::SIF1]
        );

        let log = traced.sif_trace.as_ref().expect("sif_trace enabled");
        assert!(log.first_anomaly().is_none());
        let kinds = log.events();
        assert!(kinds.iter().any(|e| matches!(
            e.kind,
            SifTraceKind::SifRegWrite {
                side: SifSide::Ee,
                offset: 0x00,
                ..
            }
        )));
        assert!(kinds.iter().any(|e| matches!(
            e.kind,
            SifTraceKind::SifRegWrite {
                side: SifSide::Iop,
                offset: 0x10,
                ..
            }
        )));
        assert!(kinds.iter().any(|e| matches!(
            e.kind,
            SifTraceKind::IopCh10RegWrite {
                paddr: 0x1F80_1538,
                ..
            }
        )));
        assert!(kinds
            .iter()
            .any(|e| matches!(e.kind, SifTraceKind::EeD6RegWrite { offset: 0x00, .. })));
        assert!(kinds.iter().any(|e| matches!(
            e.kind,
            SifTraceKind::EeD6ChainTag {
                qwc: 2,
                end_chain: true,
                ..
            }
        )));
        assert!(kinds
            .iter()
            .any(|e| matches!(e.kind, SifTraceKind::EeD6Complete { .. })));
        assert!(kinds.iter().any(|e| matches!(
            e.kind,
            SifTraceKind::IopSif1ReadTag {
                madr: 0x0001_9500,
                words_left: 4,
                anomalous: false,
                ..
            }
        )));
        assert!(kinds
            .iter()
            .any(|e| matches!(e.kind, SifTraceKind::IopSif1TagDone { tag_end: true, .. })));
    }

    #[test]
    fn subword_mmio_writes_shift_lanes_and_preserve_w1c_w1t_and_adjacent_bytes() {
        let mut bus = Bus::new();

        // 1. EE `sb` to `D2_CHCR+2` and `D2_CHCR+1` while `STR == 0` merges lanes without
        //    clobbering adjacent bytes; while `STR == 1`, only `STR` (bit 8) is writable
        //    (`Play!` `Dmac_Channel.cpp` L85–92, `FETCHED`).
        bus.write32(0xB000_E000, 0); // Hold DMAC disabled while checking CHCR register merge
        bus.write32(0xB000_A000, 0x1234_0085); // TAG=0x1234, TIE=1, MOD=1, DIR=1, STR=0
                                               // Writing byte 2 (`0x1000_A002`) while `STR == 0` updates TAG low byte only.
        bus.write8(0xB000_A002, 0xAB);
        assert_eq!(bus.read32(0xB000_A000), 0x12AB_0085);
        // Writing byte 1 (`0x1000_A001`) sets bit 8 (`STR`) without clobbering bytes 0/2/3.
        bus.write8(0xB000_A001, 0x01);
        assert_eq!(bus.read32(0xB000_A000), 0x12AB_0185);
        // While `STR == 1`, writes to non-`STR` bytes (e.g. TAG byte 2) are ignored.
        bus.write8(0xB000_A002, 0xCD);
        assert_eq!(bus.read32(0xB000_A000), 0x12AB_0185);
        // Clearing `STR` via byte 1 preserves `TAG` and low control bits.
        bus.write8(0xB000_A001, 0x00);
        assert_eq!(bus.read32(0xB000_A000), 0x12AB_0085);

        // 2. EE `sh` to `D_STAT+2` (`0x1000_E012`) toggles mask bits `16..=30` without clearing CIS bits `0..=9`.
        bus.dmac.d_stat = 0x0000_0005; // CIS0 | CIS2 set, no masks
        bus.write16(0xB000_E012, 0x0003); // Toggle CIM0 | CIM1 (bits 16..17)
        assert_eq!(bus.read32(0xB000_E010), 0x0003_0005);
        // `sb` to `D_STAT+0` clears CIS0 without toggling CIM or clearing CIS2.
        bus.write8(0xB000_E010, 0x01);
        assert_eq!(bus.read32(0xB000_E010), 0x0003_0004);

        // 3. EE `sb` to `INTC_STAT+1` (`0x1000_F001`) clears TIM0 (bit 9) without clearing VBLANK_START (bit 2).
        bus.intc
            .raise_irq(IntcFlags::VBLANK_START | IntcFlags::TIM0);
        bus.write8(0xB000_F001, 1 << 1); // bit 9 = byte 1 bit 1
        assert_eq!(bus.intc.read_stat(), IntcFlags::VBLANK_START.bits());

        // 4. EE `sb` to `TIM0_MODE+0` preserves W1C `EQUF` (bit 10) while updating byte 0.
        bus.timers.channels[0].mode = timers::mode_bits::CUE | timers::mode_bits::EQUF;
        bus.write8(0xB000_0010, 0x81); // CLKS=1 | CUE
        assert_eq!(
            bus.timers
                .read32_at(0x1000_0010, bus.scheduler.current_ee_cycle),
            0x81 | timers::mode_bits::EQUF
        );

        // 5. `KPUTCHAR` only emits on byte 0 (`0x1000_F180`), not `0x1000_F182`.
        bus.stdout_buffer.clear();
        bus.write16(0xB000_F182, 0x0041);
        assert!(bus.stdout_buffer.is_empty());
        bus.write16(0xB000_F180, 0x0042);
        assert_eq!(bus.stdout_buffer, b"B");

        // 6. IOP `sb` to `DICR+0` does not spuriously W1C-clear pending `DICR` bits `24..=30`.
        bus.iop_dmac.dicr = (1 << 27) | (1 << 23) | (1 << 19);
        bus.iop_write8(0xBF80_10F4, 0x01);
        assert_ne!(bus.iop_dmac.dicr & (1 << 27), 0);
    }

    #[test]
    fn vu_micro_steps_one_to_one_with_ee_cycles_and_zero_on_zero_cycles() {
        let mut bus = Bus::new();
        // Write 16 NOP/NOP LIWs into VU0 micro memory (`0x1100_0000`), starting at TPC=0.
        // Upper NOP = 0x0000_02FF, Lower NOP = 0x8000_033C.
        for i in 0..16u32 {
            bus.write32(0x1100_0000 + i * 8, 0x8000_033C);
            bus.write32(0x1100_0000 + i * 8 + 4, 0x0000_02FF);
        }
        bus.start_vu0_micro(0);
        assert_eq!(bus.vu0.tpc, 0);

        // 0 EE cycles must execute 0 VU steps.
        bus.step_timers(0);
        assert_eq!(bus.vu0.tpc, 0);

        // 8 EE cycles must advance VU0 by 8 LIWs (294.912 MHz 1:1 with EE).
        bus.step_timers(8);
        assert_eq!(bus.vu0.tpc, 8);
    }

    #[test]
    fn tlb_overwrite_unmaps_stale_vtlb_pages_and_preserves_surviving_overlap() {
        let mut bus = Bus::new();

        // Map slot 0: 0x4000_0000..=0x4000_1FFF -> RAM 0x0010_0000..0x0010_1FFF.
        let entry_a = TlbEntry {
            page_mask: 0,
            entry_hi: 0x4000_0000,
            entry_lo0: (0x00100 << 6) | 0b0111,
            entry_lo1: (0x00101 << 6) | 0b0111,
        };
        bus.set_tlb_entry(0, entry_a);
        assert_eq!(bus.vtlb.translate(0x4000_0000).target, VtlbTarget::Ram);
        assert_eq!(bus.vtlb.translate(0x4000_1000).target, VtlbTarget::Ram);

        // Overwrite slot 0 with a new VA (0x4100_0000): old 0x4000_0000..0x4000_1FFF must become Unmapped!
        let entry_b = TlbEntry {
            page_mask: 0,
            entry_hi: 0x4100_0000,
            entry_lo0: (0x00200 << 6) | 0b0111,
            entry_lo1: (0x00201 << 6) | 0b0111,
        };
        bus.set_tlb_entry(0, entry_b);
        assert_eq!(bus.vtlb.translate(0x4000_0000).target, VtlbTarget::Unmapped);
        assert_eq!(bus.vtlb.translate(0x4000_1000).target, VtlbTarget::Unmapped);
        assert_eq!(bus.vtlb.translate(0x4100_0000).target, VtlbTarget::Ram);
        assert_eq!(bus.vtlb.translate(0x4100_0000).offset, 0x0020_0000);

        // If slot 1 also maps 0x4100_0000..0x4100_1FFF (e.g. surviving mapping), overwriting slot 0 restores slot 1.
        let entry_c = TlbEntry {
            page_mask: 0,
            entry_hi: 0x4100_0000,
            entry_lo0: (0x00300 << 6) | 0b0111,
            entry_lo1: (0x00301 << 6) | 0b0111,
        };
        bus.set_tlb_entry(1, entry_c);
        bus.set_tlb_entry(0, entry_a);
        assert_eq!(bus.vtlb.translate(0x4100_0000).target, VtlbTarget::Ram);
        assert_eq!(bus.vtlb.translate(0x4100_0000).offset, 0x0030_0000);
        assert_eq!(bus.vtlb.translate(0x4000_0000).target, VtlbTarget::Ram);
    }

    /// Encode a clean-room synthetic 2-macroblock `IDEC` MPEG-2 slice bitstream:
    /// MB 0 -> `Y = 235` (studio white `255, 255, 255`), MB 1 -> `Y = 16` (studio black `0, 0, 0`),
    /// followed by `0x0000_01B7` start code, padded to 16-byte QWCs.
    fn build_synthetic_idec_two_mb_stream() -> Vec<u8> {
        struct Bw {
            bytes: Vec<u8>,
            cur: u8,
            used: u8,
        }
        impl Bw {
            fn push(&mut self, val: u32, bits: u8) {
                for s in (0..bits).rev() {
                    self.cur = (self.cur << 1) | (((val >> s) & 1) as u8);
                    self.used += 1;
                    if self.used == 8 {
                        self.bytes.push(self.cur);
                        self.cur = 0;
                        self.used = 0;
                    }
                }
            }
            fn push_dc(&mut self, is_luma: bool, diff: i16) {
                let size = if diff == 0 {
                    0u8
                } else {
                    (16 - diff.unsigned_abs().leading_zeros()) as u8
                };
                let table = if is_luma {
                    ipu::tables::DC_SIZE_LUMA_TABLE
                } else {
                    ipu::tables::DC_SIZE_CHROMA_TABLE
                };
                let entry = table.iter().find(|e| e.value == u32::from(size)).unwrap();
                self.push(u32::from(entry.code), entry.bits);
                if size > 0 {
                    let raw = if diff > 0 {
                        diff as u32
                    } else {
                        (i32::from(diff) + (1 << size) - 1) as u32
                    };
                    self.push(raw, size);
                }
            }
        }
        let mut bw = Bw {
            bytes: Vec::new(),
            cur: 0,
            used: 0,
        };

        // MB 0: MBTYPE(I)=`1`, Y0..Y3 = 235 (+107 from 128), Cb/Cr = 128 (0)
        bw.push(0b1, 1);
        for d in [107i16, 0, 0, 0] {
            bw.push_dc(true, d);
            bw.push(0b10, 2); // Table 0 EOB
        }
        for _ in 0..2 {
            bw.push_dc(false, 0);
            bw.push(0b10, 2);
        }

        // MBAI = 1 (`1`), MB 1: MBTYPE(I)=`1`, Y0..Y3 = 16 (-219 from 235), Cb/Cr = 128 (0)
        bw.push(0b1, 1);
        bw.push(0b1, 1);
        for d in [-219i16, 0, 0, 0] {
            bw.push_dc(true, d);
            bw.push(0b10, 2);
        }
        for _ in 0..2 {
            bw.push_dc(false, 0);
            bw.push(0b10, 2);
        }

        // Align to byte boundary and emit `0x0000_01B7` start code.
        if bw.used != 0 {
            let pad = 8 - bw.used;
            bw.push(0, pad);
        }
        bw.push(0x0000_01B7, 32);
        while !bw.bytes.len().is_multiple_of(16) {
            bw.bytes.push(0);
        }
        bw.bytes
    }

    #[test]
    fn ee_dmac_d4_source_chain_ipu_idec_and_d3_from_ipu_end_to_end() {
        let mut bus = Bus::new();
        let stream = build_synthetic_idec_two_mb_stream();
        let total_qwc = (stream.len() / 16) as u16;
        assert!(total_qwc >= 1);

        // Place bitstream in RDRAM split across two Source Chain tags (`REF` + `END`) to exercise
        // D4 (`toIPU`) Source Chain mode alongside multi-QWC FIFO backpressure on D3 (`fromIPU`).
        let payload_addr = 0x0010_0000u32;
        let chain_addr = 0x0011_0000u32;
        let dst_addr = 0x0012_0000u32;
        let first_qwc = (total_qwc / 2).max(1);
        let second_qwc = total_qwc.saturating_sub(first_qwc);

        bus.ram[payload_addr as usize..payload_addr as usize + stream.len()]
            .copy_from_slice(&stream);

        // Tag 0 (`REF` = ID 3) at `chain_addr`: points to first slice of bitstream.
        let tag0_lo = u32::from(first_qwc) | (3u32 << 28);
        write_le_u32(&mut bus.ram, chain_addr as usize, tag0_lo);
        write_le_u32(&mut bus.ram, chain_addr as usize + 4, payload_addr);

        // Tag 1 (`END` = ID 7) at `chain_addr + 16`: inline remaining QWCs (if any) + trailing padding QWC.
        let end_qwc = second_qwc.max(1);
        let tag1_lo = u32::from(end_qwc) | (7u32 << 28);
        write_le_u32(&mut bus.ram, chain_addr as usize + 16, tag1_lo);
        write_le_u32(&mut bus.ram, chain_addr as usize + 20, 0);
        if second_qwc > 0 {
            let off = usize::from(first_qwc) * 16;
            bus.ram
                [chain_addr as usize + 32..chain_addr as usize + 32 + usize::from(second_qwc) * 16]
                .copy_from_slice(&stream[off..off + usize::from(second_qwc) * 16]);
        }

        // Enable DMAC with `STS = 3` (`fromIPU` updates `D_STADR`).
        bus.write32(0x1000_E000, dmac::d_ctrl_bits::DMAE | (3 << 4));
        // Clear any pending INTC/DMAC flags and reset IPU.
        bus.write32(0x1000_2010, 1 << 30);
        bus.write32(0x1000_F000, IntcFlags::IPU.bits());

        // Arm DMAC Ch 3 (`fromIPU`): 128 QWCs (2 RGBA32 macroblocks = 2048 B -> 16× the 8-QWC out_fifo).
        bus.write32(0x1000_B010, dst_addr);
        bus.write32(0x1000_B020, 128);
        bus.write32(0x1000_B000, dmac::chcr_bits::STR);

        // Arm DMAC Ch 4 (`toIPU`): Source Chain (`MOD = 1`, `DIR = 1`).
        bus.write32(0x1000_B430, chain_addr);
        bus.write32(0x1000_B420, 0);
        bus.write32(
            0x1000_B400,
            dmac::chcr_bits::STR | dmac::chcr_bits::DIR | (1 << 2),
        );

        // Issue `IDEC` (RGB32, QSC=4, FB=0).
        bus.write32(0x1000_2000, 0x1004_0000);

        // Step EE cycles via scheduler (`2` EE cycles per BUSCLK QWC beat).
        for _ in 0..400 {
            bus.step_timers(4);
            if (bus.read32(0x1000_B000) & dmac::chcr_bits::STR) == 0
                && (bus.read32(0x1000_2010) & (1 << 31)) == 0
            {
                break;
            }
        }

        assert!(bus.pending_ee_mmio_error.is_none());
        assert!(bus.dmac.unimplemented_transfer.is_none());
        assert_eq!(bus.read32(0x1000_B000) & dmac::chcr_bits::STR, 0);
        assert_eq!(bus.read32(0x1000_B400) & dmac::chcr_bits::STR, 0);
        let d_stat = bus.read32(0x1000_E010);
        assert_ne!(d_stat & (1 << 3), 0, "D_STAT.CIS3 must be set");
        assert_ne!(d_stat & (1 << 4), 0, "D_STAT.CIS4 must be set");
        assert_eq!(
            bus.read32(0x1000_E060),
            dst_addr + 2048,
            "D_CTRL.STS == 3 must advance D_STADR with fromIPU MADR"
        );
        assert_ne!(bus.intc.read_stat() & IntcFlags::IPU.bits(), 0);
        assert_ne!(bus.read32(0x1000_2010) & (1 << 15), 0, "IPU_CTRL.SCD set");

        // Verify all 256 pixels of MB 0 are studio white `(255,255,255,0x80)` and MB 1 are black `(0,0,0,0x80)`.
        for px in 0..256usize {
            let off0 = dst_addr as usize + px * 4;
            assert_eq!(&bus.ram[off0..off0 + 4], &[255, 255, 255, 0x80]);
            let off1 = dst_addr as usize + 1024 + px * 4;
            assert_eq!(&bus.ram[off1..off1 + 4], &[0, 0, 0, 0x80]);
        }
    }

    #[test]
    fn ee_dmac_d3_from_ipu_bdec_to_scratchpad_and_cpu_out_fifo_reads() {
        let mut bus = Bus::new();
        bus.write32(0x1000_E000, dmac::d_ctrl_bits::DMAE);

        // Build a single intra BDEC block stream with Y = 128, Cb = 128, Cr = 128 (IDP=0, Table 0):
        // Luma DC diff 0 (`100`) + EOB (`10`) × 4, Chroma DC diff 0 (`00`) + EOB (`10`) × 2.
        // Bits: `10010` × 4 (20 bits) + `0010` × 2 (8 bits) = 28 bits = 0x94A5_2200_0000...
        let mut src = [0u8; 16];
        let bits28: u32 = (0b10010 << 23)
            | (0b10010 << 18)
            | (0b10010 << 13)
            | (0b10010 << 8)
            | (0b0010 << 4)
            | 0b0010;
        let word0 = bits28 << 4;
        src[0..4].copy_from_slice(&word0.to_be_bytes());
        let src_addr = 0x0014_0000u32;
        bus.ram[src_addr as usize..src_addr as usize + 16].copy_from_slice(&src);

        // Mirror `ps2sdk` `libmpeg_core.c` `_MPEG_BDEC`: D3 writes `0x30` QWCs into Scratchpad `0x8000_0100`.
        let spr_off = 0x0100u32;
        bus.write32(0x1000_B010, 0x8000_0000 | spr_off);
        bus.write32(0x1000_B020, 0x30);
        bus.write32(0x1000_B000, dmac::chcr_bits::STR);

        // Feed bitstream via D4 (`toIPU` Normal mode).
        bus.write32(0x1000_B410, src_addr);
        bus.write32(0x1000_B420, 1);
        bus.write32(0x1000_B400, dmac::chcr_bits::STR | dmac::chcr_bits::DIR);

        // Issue `BDEC`: MBI=1, DCR=1, DT=0, QSC=4.
        bus.write32(0x1000_2000, 0x2C04_0000);

        for _ in 0..200 {
            bus.step_timers(4);
            if (bus.read32(0x1000_B000) & dmac::chcr_bits::STR) == 0 {
                break;
            }
        }
        assert_eq!(bus.read32(0x1000_B000) & dmac::chcr_bits::STR, 0);
        assert_ne!(bus.read32(0x1000_E010) & (1 << 3), 0);
        for i in 0..384usize {
            let off = spr_off as usize + i * 2;
            let val = i16::from_le_bytes([bus.scratchpad[off], bus.scratchpad[off + 1]]);
            assert_eq!(val, 128, "Scratchpad BDEC sample {i} mismatch");
        }

        // Verify direct EE CPU `LQ` (`read128`) & `LW` (`read32`) pops from `0x1000_7000` (`IPU_out_FIFO`),
        // and confirm pure `&self` reads on `0x1000_2000..=0x1000_203F` never pop `out_fifo`.
        bus.write32(0x1000_2010, 1 << 30); // RST
        bus.write32(0x1000_2000, 0x7000_0001); // CSC RGB32, MBC=1
                                               // Feed 384 bytes (24 QWCs) via CPU `SQ` (`write128`) to `0x1000_7010`: Y=235, Cb=128, Cr=128.
        let mut ycbcr = [0u8; 384];
        ycbcr[0..256].fill(235);
        ycbcr[256..384].fill(128);
        for &chunk in ycbcr.as_chunks::<16>().0 {
            let q = Reg128::from_u128(u128::from_le_bytes(chunk));
            bus.write128(0x1000_7010, q);
        }
        let ofc_before = (bus.read32(0x1000_2010) >> 4) & 0xF;
        assert_eq!(ofc_before, 8);
        // Pure control reads must NOT alter `OFC`.
        let _ = bus.read64(0x1000_2000);
        let _ = bus.read32(0x1000_2020);
        let _ = bus.read64(0x1000_2030);
        assert_eq!((bus.read32(0x1000_2010) >> 4) & 0xF, 8);

        // Drain all 64 QWCs (`1024` bytes) via EE CPU loads: first 63 via `LQ`, final QWC via 4× `LW`.
        for _ in 0..63 {
            let q = bus.read128(0x1000_7000);
            for lane in q.u32_lanes() {
                assert_eq!(*lane, 0x80FF_FFFF); // RGBA32 studio white (R=255, G=255, B=255, A=0x80)
            }
        }
        for _ in 0..4 {
            assert_eq!(bus.read32(0x1000_7000), 0x80FF_FFFF);
        }
        assert_eq!((bus.read32(0x1000_2010) >> 4) & 0xF, 0);
        assert_eq!(bus.read32(0x1000_2010) & (1 << 31), 0);
        assert!(bus.pending_ee_mmio_error.is_none());
    }

    #[test]
    fn ee_d6_sif1_mid_ref_pause_patch_and_resume_preserves_stream_conservation() {
        let mut bus = Bus::new();
        bus.enable_sif_trace();

        // Enable EE DMAC and IOP DMAC Ch 10 (`SIF1`, `EE -> IOP`).
        bus.write32(0x1000_E000, dmac::d_ctrl_bits::DMAE);
        bus.iop_write32(0x1F80_1578, 1); // DMACEN = 1
        bus.iop_write32(0x1F80_1570, 0x0000_8000); // DPCR2: enable Ch 10
        bus.iop_write32(0x1F80_1534, 0x0000_0020); // Ch 10 BCR
        bus.iop_write32(0x1F80_1538, 0x4100_0300); // Ch 10 CHCR: start chain receive

        // Build an EE D6 source chain mirroring retail `SifSetDma`:
        // - Tag 0 (`0x0002_1000`): REF qwc=5 from `0x0002_2000` (1 QWC IOP tag + 4 QWC payload = 16 words -> `0x0001_8000`, end=false)
        // - Tag 1 (`0x0002_1010`): REFE qwc=2 from `0x0002_2100` (1 QWC IOP tag + 1 QWC payload = 4 words -> `0x0001_9000`, end=true)
        // While Tag 0 still has `QWC = 3` remaining, pause D6 (`CHCR = 0`), verify `D6_CHCR == 0x3000_0084`,
        // patch Tag 1 from `REFE` (`0`) to `REF` (`3`), append Tag 2 (`REFE` qwc=2 -> `0x0001_9100`),
        // and resume by reading `D6_CHCR` and writing `chcr | 0x0184` (`0x3000_0184`).
        let mut write_ram_u32 = |addr: u32, val: u32| {
            let off = addr as usize;
            bus.ram[off..off + 4].copy_from_slice(&val.to_le_bytes());
        };
        // Tag 0 (`REF`, qwc=5, addr=0x22000)
        write_ram_u32(0x0002_1000, (3u32 << 28) | 5);
        write_ram_u32(0x0002_1004, 0x0002_2000);
        // Tag 1 initially `REFE` (qwc=2, addr=0x22100)
        write_ram_u32(0x0002_1010, 2);
        write_ram_u32(0x0002_1014, 0x0002_2100);

        // Payload 0: IOP tag (madr=0x18000, words=16, irq=false, end=false) + 16 words
        write_ram_u32(0x0002_2000, 0x0001_8000);
        write_ram_u32(0x0002_2004, 16);
        for i in 0..16u32 {
            write_ram_u32(0x0002_2010 + i * 4, 0x1000_0000 | i);
        }
        // Payload 1: IOP tag (madr=0x19000, words=4, irq=false, end=false after patch) + 4 words
        write_ram_u32(0x0002_2100, 0x0001_9000);
        write_ram_u32(0x0002_2104, 4);
        for i in 0..4u32 {
            write_ram_u32(0x0002_2110 + i * 4, 0x2000_0000 | i);
        }
        // Payload 2 (appended while paused): IOP tag (madr=0x19100, words=4, irq=true, end=true) + 4 words
        write_ram_u32(0x0002_2200, 0xC001_9100);
        write_ram_u32(0x0002_2204, 4);
        for i in 0..4u32 {
            write_ram_u32(0x0002_2210 + i * 4, 0x3000_0000 | i);
        }

        // Kick D6 chain from `TADR=0x0002_1000`, `QWC=0`, `CHCR=0x0000_0184`.
        bus.write32(0x1000_C420, 0);
        bus.write32(0x1000_C430, 0x0002_1000);
        bus.write32(0x1000_C400, 0x0000_0184);

        // Step just until Tag 0 has `QWC == 3` remaining (tag + 2 QWCs transferred).
        for _ in 0..20 {
            bus.step_timers(2);
            if bus.read32(0x1000_C420) == 3 {
                break;
            }
        }
        assert_eq!(bus.read32(0x1000_C420), 3);
        assert_eq!(bus.read32(0x1000_C400), 0x3000_0184);

        // Pause D6 via `CHCR = 0x0000_0000` while `STR == 1`: must preserve `TAG = 0x3000`.
        bus.write32(0x1000_C400, 0x0000_0000);
        let paused_chcr = bus.read32(0x1000_C400);
        assert_eq!(paused_chcr, 0x3000_0084);
        assert_eq!(bus.read32(0x1000_C420), 3);

        // Patch Tag 1 `REFE -> REF` and append Tag 2 `REFE`.
        bus.ram[0x0002_1010..0x0002_1014].copy_from_slice(&((3u32 << 28) | 2).to_le_bytes());
        bus.ram[0x0002_1020..0x0002_1024].copy_from_slice(&2u32.to_le_bytes());
        bus.ram[0x0002_1024..0x0002_1028].copy_from_slice(&0x0002_2200u32.to_le_bytes());

        // Resume D6 exactly like EE kernel `SifSetDma`: `read(D6_CHCR) | 0x0184`.
        bus.write32(0x1000_C400, paused_chcr | 0x0000_0184);

        for _ in 0..200 {
            bus.step_timers(2);
            if (bus.read32(0x1000_C400) & dmac::chcr_bits::STR) == 0
                && (bus.iop_dmac.channels[10].chcr & (1 << 24)) == 0
            {
                break;
            }
        }

        assert_eq!(bus.read32(0x1000_C400) & dmac::chcr_bits::STR, 0);
        assert_eq!(bus.iop_dmac.channels[10].chcr & (1 << 24), 0);
        assert!(bus.pending_sif1_tag_error.is_none());
        assert!(bus.iop_sif1_addr_diag.is_none());

        // Every payload word across all 3 tags arrived intact in IOP RAM.
        for i in 0..16u32 {
            assert_eq!(
                read_le_u32(&bus.iop_ram, (0x0001_8000 + i * 4) as usize),
                0x1000_0000 | i
            );
        }
        for i in 0..4u32 {
            assert_eq!(
                read_le_u32(&bus.iop_ram, (0x0001_9000 + i * 4) as usize),
                0x2000_0000 | i
            );
            assert_eq!(
                read_le_u32(&bus.iop_ram, (0x0001_9100 + i * 4) as usize),
                0x3000_0000 | i
            );
        }

        let log = bus.sif_trace.as_ref().expect("sif_trace enabled");
        let sum = log.summary(bus.sif.sif1_len());
        assert!(log.first_anomaly().is_none());
        assert_eq!(sum.violations, 0);
        assert_eq!(sum.conservation.ee_d6_dropped_qwc, 0);
        assert_eq!(sum.conservation.ee_words_sent(), 36);
        assert_eq!(sum.conservation.iop_plus_fifo_words(), 36);
    }

    #[test]
    fn iop_sif1_read_tag_guard_fails_fast_on_oversized_words_and_latches_unaligned_addr_diag() {
        // 1. Oversized `words = MAX_VALID_IOP_SIF1_WORDS + 1` (`524,289`) must fail fast,
        //    disarm `ch10`, and leave `iop_ram` completely untouched.
        {
            let mut bus = Bus::new();
            bus.enable_sif_trace();
            bus.iop_ram[0x0001_9500..0x0001_9520].fill(0x5A);

            assert!(bus.sif.sif1_push_word(0xC001_9500));
            assert!(bus.sif.sif1_push_word(MAX_VALID_IOP_SIF1_WORDS + 1));
            assert!(bus.sif.sif1_push_word(0xDEAD_BEEF));
            assert!(bus.sif.sif1_push_word(0xCAFE_BABE));
            // Push trailing payload words that must NOT be written into `iop_ram`.
            for w in [0x1111_1111u32, 0x2222_2222, 0x3333_3333, 0x4444_4444] {
                assert!(bus.sif.sif1_push_word(w));
            }

            bus.iop_write32(0x1F80_1578, 1);
            bus.iop_write32(0x1F80_1570, 0x0000_8000);
            bus.iop_write32(0x1F80_1534, 0x0000_0020);
            bus.iop_write32(0x1F80_1538, 0x4100_0300);

            bus.step_timers(16);

            let err = bus
                .pending_sif1_tag_error
                .expect("oversized words must latch pending_sif1_tag_error");
            assert_eq!(err.words, MAX_VALID_IOP_SIF1_WORDS + 1);
            assert_eq!(err.raw_madr, 0x0001_9500);
            assert_eq!(bus.iop_dmac.channels[10].chcr & (1 << 24), 0);
            assert_eq!(bus.iop_dmac.sif1_state.phase, IopSifDmaPhase::Idle);
            assert!(bus.iop_ram[0x0001_9500..0x0001_9520]
                .iter()
                .all(|&b| b == 0x5A));
            assert!(bus.iop_sif1_addr_diag.is_none());

            let log = bus.sif_trace.as_ref().expect("sif_trace enabled");
            assert!(log.first_anomaly().is_some());
            assert!(log.summary(bus.sif.sif1_len()).violations >= 1);
        }

        // 2. Unaligned/mirrored `madr` with valid `words = 4` must latch `iop_sif1_addr_diag`,
        //    keep first-occurrence metadata on repeated tags, and mask writes via `& 0x001F_FFFC`.
        {
            let mut bus = Bus::new();
            bus.enable_sif_trace();
            // First tag: mirrored & unaligned `0x0021_9503` -> masked `0x0001_9500`, end=false.
            for w in [
                0x0021_9503u32,
                4,
                0,
                0,
                0xAAAA_0001,
                0xAAAA_0002,
                0xAAAA_0003,
                0xAAAA_0004,
            ] {
                assert!(bus.sif.sif1_push_word(w));
            }
            // Second tag: unaligned `0x0001_9541` -> masked `0x0001_9540`, end=true.
            for w in [
                0x8001_9541u32,
                4,
                0,
                0,
                0xBBBB_0001,
                0xBBBB_0002,
                0xBBBB_0003,
                0xBBBB_0004,
            ] {
                assert!(bus.sif.sif1_push_word(w));
            }

            bus.iop_write32(0x1F80_1578, 1);
            bus.iop_write32(0x1F80_1570, 0x0000_8000);
            bus.iop_write32(0x1F80_1534, 0x0000_0020);
            bus.iop_write32(0x1F80_1538, 0x4100_0300);

            for _ in 0..40 {
                bus.step_timers(2);
                if (bus.iop_dmac.channels[10].chcr & (1 << 24)) == 0 {
                    break;
                }
            }

            assert!(bus.pending_sif1_tag_error.is_none());
            assert_eq!(bus.iop_dmac.channels[10].chcr & (1 << 24), 0);
            let diag = bus
                .iop_sif1_addr_diag
                .expect("unaligned/mirrored tag must latch iop_sif1_addr_diag");
            assert_eq!(diag.count, 2);
            assert_eq!(diag.first_raw_madr, 0x0021_9503);
            assert_eq!(diag.first_masked_madr, 0x0001_9500);
            assert_eq!(diag.first_words, 4);

            assert_eq!(read_le_u32(&bus.iop_ram, 0x0001_9500), 0xAAAA_0001);
            assert_eq!(read_le_u32(&bus.iop_ram, 0x0001_950C), 0xAAAA_0004);
            assert_eq!(read_le_u32(&bus.iop_ram, 0x0001_9540), 0xBBBB_0001);
            assert_eq!(read_le_u32(&bus.iop_ram, 0x0001_954C), 0xBBBB_0004);

            let log = bus.sif_trace.as_ref().expect("sif_trace enabled");
            let mut out = Vec::new();
            log.write_report(
                &mut out,
                bus.sif.sif1_len(),
                bus.iop_sif1_addr_diag.as_ref(),
                bus.pending_sif1_tag_error.as_ref(),
            )
            .expect("write report");
            let text = String::from_utf8(out).expect("utf8");
            assert!(text.contains(
                "# addr_diag: count=2 first_cycle=2 raw_madr=0x00219503 masked_madr=0x00019500 words=4"
            ));
        }
    }

    #[test]
    fn mid_run_gs_recorder_defers_across_mid_packet_trxdir0_and_vertex_queue_and_breaks_tristrip_deadlock(
    ) {
        use ps2_gs::gs_reg;
        use std::sync::{Arc, Mutex};

            #[derive(Clone, Default)]
            struct MemWriter(Arc<Mutex<Vec<u8>>>);
            impl std::io::Write for MemWriter {
                fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
                    self.0.lock().expect("lock").extend_from_slice(buf);
                    Ok(buf.len())
                }
                fn flush(&mut self) -> std::io::Result<()> {
                    Ok(())
                }
            }

            let step_to_next_vblank = |bus: &mut Bus| {
                let target = bus.gs.vblank_count + 1;
                let mut steps = 0usize;
                while bus.gs.vblank_count < target && steps < 2_000_000 {
                    bus.step_timers(4096);
                    steps += 1;
                }
                assert_eq!(bus.gs.vblank_count, target);
            };

            // Helper: PACKED A+D GIFtag (`NLOOP = n, EOP = 1, PRE = pre, PRIM = prim, REGS = 0xE`).
            let ad_tag = |nloop: u16, pre: bool, prim: u16| -> Reg128 {
                let lo = u64::from(nloop & 0x7FFF)
                    | (1u64 << 15) // EOP
                    | (u64::from(pre) << 46)
                    | (u64::from(prim & 0x7FF) << 47)
                    | (1u64 << 60); // NREG=1
                Reg128::from_u64_pair(lo, 0xE)
            };
            let ad_qwc =
                |reg: u8, data: u64| -> Reg128 { Reg128::from_u64_pair(data, u64::from(reg)) };

            // 1. Mid-packet GIF + active TRXDIR=0 deferral across start_vblank=1.
            let mut bus = Bus::new();
            let sink1 = MemWriter::default();
            bus.schedule_gs_recorder(Box::new(sink1.clone()), 0x1111_2222, 1, Some(2))
                .expect("schedule mid-run");
            assert!(bus.is_gs_recorder_pending());
            assert!(!bus.is_gs_recorder_attached());

            // Push an A+D packet starting a 2x1 PSMCT32 TRXDIR=0 upload (1 HWREG word needed),
            // PLUS start a 2-QWC IMAGE packet with only the GIFtag pushed (mid-packet!).
            bus.write128(0x1000_6000, ad_tag(4, false, 0));
            bus.write128(0x1000_6000, ad_qwc(gs_reg::BITBLTBUF, 1u64 << 48)); // DBW=1, PSMCT32
            bus.write128(0x1000_6000, ad_qwc(gs_reg::TRXPOS, 0));
            bus.write128(0x1000_6000, ad_qwc(gs_reg::TRXREG, 2 | (1u64 << 32))); // 2x1 px = 8B
            bus.write128(0x1000_6000, ad_qwc(gs_reg::TRXDIR, 0)); // Host->Local active
                                                                  // Step GIF so TRXDIR=0 is active, then push ONLY an IMAGE GIFtag (NLOOP=1, FLG=2, EOP=1)
                                                                  // without its payload QWC so GIF stays mid-packet across VBlank 1.
            for _ in 0..32 {
                bus.step_timers(4);
            }
            assert!(bus.gs.is_host_to_local_active());
            let img_tag = Reg128::from_u64_pair(1 | (1u64 << 15) | (2u64 << 58), 0);
            bus.write128(0x1000_6000, img_tag);
            for _ in 0..8 {
                bus.step_timers(4);
            }
            assert!(!bus.gif.is_all_paths_idle());

            // Advance to VBlank 1: MUST remain deferred because both GIF mid-packet and TRXDIR=0 are active.
            step_to_next_vblank(&mut bus);
            assert!(bus.is_gs_recorder_pending());
            assert!(!bus.is_gs_recorder_attached());

            // Supply the missing IMAGE payload QWC: finishes BOTH the IMAGE packet and TRXDIR=0!
            bus.write128(0x1000_6000, Reg128::from_u64_pair(0x8011_2233_8044_5566, 0));
            for _ in 0..16 {
                bus.step_timers(4);
            }
            assert!(bus.gif.is_all_paths_idle());
            assert!(!bus.gs.is_host_to_local_active());
            assert!(
                bus.is_gs_recorder_attached(),
                "recorder must attach as soon as mid-packet GIF + TRXDIR=0 finish"
            );
            assert_eq!(bus.gs_record_stats().expect("stats").actual_start_vblank, 1);

            // Emit 2 VBlanks -> hits max_frames=2 stop bound cleanly.
            step_to_next_vblank(&mut bus);
            assert!(!bus.is_gs_record_complete());
            step_to_next_vblank(&mut bus);
            assert!(bus.is_gs_record_complete());
            let st1 = bus
                .finish_gs_recorder()
                .expect("attached")
                .expect("finish ok");
            assert_eq!(st1.requested_start_vblank, 1);
            assert_eq!(st1.actual_start_vblank, 1);
            assert_eq!(st1.vsync_opcodes, 2);
            assert!(st1.completed_frame_limit);

            // 2. Vertex-queue deferral: split Sprite (PRE=0 continuation) stays deferred until vertex 2.
            let mut bus2 = Bus::new();
            bus2.schedule_gs_recorder(Box::new(MemWriter::default()), 0x3333_4444, 1, Some(1))
                .expect("schedule");
            bus2.write128(0x1000_6000, ad_tag(2, false, 0));
            bus2.write128(0x1000_6000, ad_qwc(gs_reg::PRIM, 6)); // Sprite
            bus2.write128(0x1000_6000, ad_qwc(gs_reg::XYZ2, 0)); // vertex 1 of 2
            for _ in 0..32 {
                bus2.step_timers(4);
            }
            assert!(bus2.gif.is_all_paths_idle());
            assert!(!bus2.gs.is_vertex_queue_empty());

            step_to_next_vblank(&mut bus2);
            assert!(
                bus2.is_gs_recorder_pending() && !bus2.is_gs_recorder_attached(),
                "incomplete Sprite vertex queue must defer attachment at start_vblank"
            );

            // Second packet (PRE=0) kicks vertex 2 -> Sprite completes, queue_len becomes 0 -> attaches!
            bus2.write128(0x1000_6000, ad_tag(1, false, 0));
            bus2.write128(0x1000_6000, ad_qwc(gs_reg::XYZ2, 0x0010_0010));
            for _ in 0..32 {
                bus2.step_timers(4);
            }
            assert!(bus2.gs.is_vertex_queue_empty());
            assert!(
                bus2.is_gs_recorder_attached(),
                "recorder must attach immediately after split Sprite clears vertex queue"
            );

            // 3. Leftover TriangleStrip tail (queue_len==2) breaks deadlock on next PRE=1 GIFtag.
            let mut bus3 = Bus::new();
            bus3.schedule_gs_recorder(Box::new(MemWriter::default()), 0x5555_6666, 1, Some(1))
                .expect("schedule");
            bus3.write128(0x1000_6000, ad_tag(3, true, 4)); // PRE=1, PRIM=TriangleStrip (4)
            bus3.write128(0x1000_6000, ad_qwc(gs_reg::XYZ2, 0));
            bus3.write128(0x1000_6000, ad_qwc(gs_reg::XYZ2, 0x0010_0000));
            bus3.write128(0x1000_6000, ad_qwc(gs_reg::XYZ2, 0x0000_0010));
            for _ in 0..32 {
                bus3.step_timers(4);
            }
            assert!(bus3.gif.is_all_paths_idle());
            assert!(!bus3.gs.is_vertex_queue_empty());

            step_to_next_vblank(&mut bus3);
            assert!(bus3.is_gs_recorder_pending());
            assert!(!bus3.is_gs_recorder_attached());

            // Next frame starts with another TriangleStrip (PRE=1): MUST attach right before the
            // PRE=1 GIFtag so the new strip is recorded without deadlocking on queue_len==2!
            bus3.write128(0x1000_6000, ad_tag(3, true, 4));
            bus3.write128(0x1000_6000, ad_qwc(gs_reg::XYZ2, 0x0020_0020));
            bus3.write128(0x1000_6000, ad_qwc(gs_reg::XYZ2, 0x0030_0020));
            bus3.write128(0x1000_6000, ad_qwc(gs_reg::XYZ2, 0x0020_0030));
            for _ in 0..32 {
                bus3.step_timers(4);
            }
            assert!(
                bus3.is_gs_recorder_attached(),
                "leftover TriangleStrip tail must attach cleanly before next PRE=1 GIFtag"
            );
            let st3 = bus3
                .finish_gs_recorder()
                .expect("attached")
                .expect("finish");
            assert_eq!(st3.actual_start_vblank, 1);
            assert_eq!(
                st3.qwcs_recorded, 4,
                "must record GIFtag + 3 vertices of new strip"
            );

            // 4. Mid-run snapshot rejects active MTGS fail-fast.
            let mut bus4 = Bus::new();
            bus4.attach_mtgs().expect("attach sw mtgs");
            let err = bus4
                .schedule_gs_recorder(Box::new(MemWriter::default()), 0x7777_8888, 1, Some(1))
                .expect_err("start_vblank > 0 must reject MTGS");
            assert_eq!(err.kind(), std::io::ErrorKind::Unsupported);
            let _ = bus4.detach_mtgs();
    }
}

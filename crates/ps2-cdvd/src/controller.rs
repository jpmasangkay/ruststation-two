//! PlayStation 2 CDVD hardware controller (`0x1F40_2000..=0x1F40_203A`).
//!
//! Primary clean-room sources (`FETCHED`):
//! - `ps2tek` (`local/ps2tek/index.html` L3159–3434): CDVD I/O ports, N-commands, S-commands,
//!   drive status & sticky flags, DVD 2064-byte sector format.
//! - `ps2sdk` (`AFL-2.0`, `common/include/dev5_mmio_hwport.h`, `common/include/iop_regs.h`,
//!   `iop/cdvd/cdvdman/src/cdvdman.c`): exact S-command wire layouts, `0x1F40_2005` ready/busy
//!   polling `(reg & 0xC0) == 0x40`, `0x1F40_2017` bits 5/6/7 FIFO protocol, `0x1F40_2018` result
//!   FIFO (correcting `ps2tek` L3348 typo), `0x40..=0x43` 15-byte + checksum config blocks, and
//!   key/decryption registers `0x20..=0x3A`.

use crate::bios::{BiosCompanions, BiosInfo};
use crate::disc::{DiscImage, DiscType, DVD_FRAMED_SECTOR_SIZE, USER_SECTOR_SIZE};
use crate::nvm::NvmState;
use crate::rtc::{FixedRtcClock, RtcClock, RtcTime};
use crate::CdvdError;

/// Capacity of the N-command parameter, S-command parameter, and S-command result FIFOs.
pub const CDVD_FIFO_CAPACITY: usize = 16;

/// Standard CD-ROM ToC DMA transfer payload size (`32 * 8 * 4 = 1024` bytes; `ps2sdk` `cdvdman.c` L6331–6332, `FETCHED`).
pub const CD_TOC_BYTES: usize = 1024;

/// Bounded number of sectors buffered per streaming chunk (`16 * 2352 B = 37.6 KiB`).
///
/// Multi-hundred-sector `ReadCd` / `ReadDvd` transfers stream through this fixed-size staging
/// window on demand during [`CdvdController::read_dma_word`] so large reads never truncate and
/// host memory stays bounded.
pub const STREAM_CHUNK_SECTORS: u32 = 16;

/// Deterministic EE-cycle completion latency for quick N-commands (`NOP`, `Standby`, `Pause`,
/// `Seek`, `ReadKey`, `H-CDVD-05` `GUESS`).
pub const NCMD_QUICK_EE_CYCLES: u64 = 4_096;

/// Deterministic EE-cycle completion latency for `Stop` / `GetToc` / `Read` (`H-CDVD-05` `GUESS`).
pub const NCMD_READ_EE_CYCLES: u64 = 16_384;

/// `0x1F40_2005` (`N_STATUS`) flags (`ps2tek` L3169–3178; `ps2sdk` `cdvdman.c` L2260, `FETCHED`).
mod n_status {
    pub const ERROR: u8 = 1 << 0;
    pub const READY: u8 = 1 << 6;
    pub const BUSY: u8 = 1 << 7;
}

/// `0x1F40_2008` (`CDVD I_STAT`) flags (`ps2tek` L3193–3198; `ps2sdk` `cdvdman.c` L4272–4318).
pub mod cdvd_istat {
    pub const DATA_READY: u8 = 1 << 0;
    pub const NCMD_COMPLETE: u8 = 1 << 1;
    pub const POWER_OFF: u8 = 1 << 2;
    pub const DISC_EJECTED: u8 = 1 << 3;
    pub const BS_POWER_DET: u8 = 1 << 4;
    pub const VALID_MASK: u8 = 0x1F;
}

/// `0x1F40_200A` (`DRIVE_STATUS`) states (`ps2tek` L3206–3212; `ps2sdk` `libcdvd-common.h`).
pub mod drive_stat {
    pub const STOP: u8 = 0x00;
    pub const SHELL_OPEN: u8 = 0x01;
    pub const SPIN: u8 = 0x02;
    pub const READ: u8 = 0x06;
    pub const PAUSE: u8 = 0x0A;
    pub const SEEK: u8 = 0x12;
    pub const ERROR: u8 = 0x20;
}

/// `0x1F40_2017` (`S_STATUS`) bits (`ps2tek` L3241–3245; `ps2sdk` `cdvdman.c` L5231–5275).
mod s_status {
    /// Bit 5 (`0x20`): Parameter FIFO ready / recovery ready (`cdvdman.c` L5273, `FETCHED`).
    pub const PARAM_READY: u8 = 1 << 5;
    /// Bit 6 (`0x40`): Result FIFO empty (`1` = empty, `0` = unread data available).
    pub const RFIFO_EMPTY: u8 = 1 << 6;
    /// Bit 7 (`0x80`): S-command busy.
    pub const BUSY: u8 = 1 << 7;
}

/// Side-effects returned by [`CdvdController::write_reg`] so `ps2-core` schedules events and
/// raises IOP `IRQ2` (`IopIrqFlags::CDVD`) cleanly without coupling `ps2-cdvd` to `Scheduler`.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct CdvdWriteEffect {
    /// If `Some(ee_cycles)`, schedule `HardwareEventKind::CdvdNcmdComplete` after `ee_cycles`.
    pub schedule_ncmd_ee_cycles: Option<u64>,
    /// If `true`, cancel any pending `HardwareEventKind::CdvdNcmdComplete` event (`BREAK`).
    pub cancel_ncmd: bool,
    /// If `true`, assert `IopIrqFlags::CDVD` (`IRQ2`) on IOP `INTC`.
    pub raise_cdvd_irq: bool,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum PendingNcmd {
    Nop,
    Standby,
    Stop,
    Pause,
    Seek {
        lsn: u32,
    },
    ReadCd {
        lsn: u32,
        count: u32,
        block_mode: u8,
    },
    ReadDvd {
        lsn: u32,
        count: u32,
    },
    GetToc,
    ReadKey,
    Unknown(u8),
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
struct ActiveReadStream {
    next_lsn: u32,
    remaining_sectors: u32,
    block_mode: u8,
    is_dvd: bool,
}

#[inline]
const fn cd_block_size(block_mode: u8) -> usize {
    match block_mode {
        1 => 2328,
        2 => 2340,
        _ => USER_SECTOR_SIZE,
    }
}

impl ActiveReadStream {
    #[inline]
    const fn sector_stride(self) -> usize {
        if self.is_dvd {
            DVD_FRAMED_SECTOR_SIZE
        } else {
            cd_block_size(self.block_mode)
        }
    }

    #[inline]
    const fn remaining_bytes(self) -> usize {
        (self.remaining_sectors as usize).saturating_mul(self.sector_stride())
    }
}

/// Clean-room PlayStation 2 CDVD hardware controller (`0x1F40_2000..=0x1F40_203A`).
pub struct CdvdController {
    /// `0x04`: Most recent N-command opcode.
    n_cmd: u8,
    /// `0x05` (R): N-command status (`0x40` = Drive Ready & idle).
    n_status: u8,
    /// `0x05` (W): N-command parameter FIFO.
    n_param_fifo: [u8; CDVD_FIFO_CAPACITY],
    n_param_len: u8,
    /// `0x06` (R): Last CDVD error code (`0x00` = `SCECdErNO`).
    error: u8,
    /// `0x06` (W): `CDVDreg_HOWTO` transfer mode latch (`ps2sdk` `cdvdman.c` L5640).
    howto: u8,
    /// `0x08` (R/W W1C): CDVD `I_STAT`.
    i_stat: u8,
    /// `0x0A` (R): Live drive status.
    drive_status: u8,
    /// `0x0B` (R): Sticky drive status (ORed across transitions; reset by S-cmd `0x05`).
    sticky_status: u8,
    /// `0x0F` (R): Detected disc type (`0x00` NoDisc, `0x12` PS2 CD, `0x14` PS2 DVD, etc.).
    disc_type: DiscType,
    /// `0x16`: Most recent S-command opcode.
    s_cmd: u8,
    /// `0x17` (W): S-command parameter FIFO.
    s_param_fifo: [u8; CDVD_FIFO_CAPACITY],
    s_param_len: u8,
    /// `0x18` (R): S-command result FIFO.
    s_result_fifo: [u8; CDVD_FIFO_CAPACITY],
    s_result_head: u8,
    s_result_len: u8,
    /// `0x20..=0x24`, `0x28..=0x2C`, `0x30..=0x34`: MagicGate / disc key registers.
    key_bytes: [u8; 15],
    /// `0x38`: `CDVDreg_KEYSTATE`.
    key_state: u8,
    /// `0x39`: `CDVDreg_KEYXOR`.
    key_xor: u8,
    /// `0x3A`: `CDVDreg_DEC` (`sceCdDecSet`).
    dec_ctrl: u8,
    /// Active N-command awaiting scheduler completion.
    pending_ncmd: Option<PendingNcmd>,
    /// Current optical head LSN position.
    current_lsn: u32,
    /// Staged sector payload populated by `ReadCd`, `ReadDvd`, or `GetToc`.
    sector_buffer: Vec<u8>,
    /// Current byte read cursor within `sector_buffer` for multi-chunk IOP DMA Ch 3 transfers.
    sector_read_offset: usize,
    /// Active streaming state for reads larger than [`STREAM_CHUNK_SECTORS`].
    active_read_stream: Option<ActiveReadStream>,
    /// Mechacon v5+ wake-up alarm latch (`S-cmd 0x21/0x22`, `ps2sdk` `cdvdman.c` L7755–7817, `FETCHED`).
    wakeup_time: [u8; 8],
    /// Mechacon v5+ IR remote bypass latch (`S-cmd 0x24 RcBypassCtl`, `ps2sdk` `cdvdman.c` L7873, `FETCHED`).
    rc_bypass_mode: u8,
    /// NVM EEPROM + Mechacon version manager.
    pub nvm: NvmState,
    /// Injectable deterministic RTC clock.
    rtc: Box<dyn RtcClock>,
    /// Optional mounted disc image.
    disc: Option<Box<dyn DiscImage>>,
}

impl Default for CdvdController {
    fn default() -> Self {
        Self::new()
    }
}

impl CdvdController {
    /// Construct a reset-initialized [`CdvdController`] with deterministic RTC and no disc.
    pub fn new() -> Self {
        Self {
            n_cmd: 0,
            n_status: n_status::READY,
            n_param_fifo: [0; CDVD_FIFO_CAPACITY],
            n_param_len: 0,
            error: 0,
            howto: 0,
            i_stat: 0,
            drive_status: drive_stat::STOP,
            sticky_status: drive_stat::STOP,
            disc_type: DiscType::NoDisc,
            s_cmd: 0,
            s_param_fifo: [0; CDVD_FIFO_CAPACITY],
            s_param_len: 0,
            s_result_fifo: [0; CDVD_FIFO_CAPACITY],
            s_result_head: 0,
            s_result_len: 0,
            key_bytes: [0; 15],
            key_state: 0,
            key_xor: 0,
            dec_ctrl: 0,
            pending_ncmd: None,
            current_lsn: 0,
            sector_buffer: Vec::new(),
            sector_read_offset: 0,
            active_read_stream: None,
            wakeup_time: [0xFF, 0, 0, 0, 0, 0, 0, 0],
            rc_bypass_mode: 0,
            nvm: NvmState::new_default(),
            rtc: Box::new(FixedRtcClock::default()),
            disc: None,
        }
    }

    /// Replace the RTC clock implementation (for deterministic tests or frontend time seeding).
    pub fn set_rtc_clock(&mut self, clock: Box<dyn RtcClock>) {
        self.rtc = clock;
    }

    /// Configure NVM and Mechacon version to match a loaded BIOS and optional companions.
    pub fn configure_for_bios(
        &mut self,
        bios_info: &BiosInfo,
        companions: Option<&BiosCompanions>,
    ) {
        self.nvm = NvmState::for_bios(bios_info, companions);
    }

    /// Mount an optical disc image into the drive (closing the tray and updating `0x0F`).
    pub fn attach_disc(&mut self, disc: Box<dyn DiscImage>) {
        self.clear_staged_sectors();
        self.disc_type = disc.disc_type();
        self.disc = Some(disc);
        self.current_lsn = 0;
        self.set_drive_status(drive_stat::PAUSE);
    }

    /// Eject the currently mounted disc image (if any).
    pub fn eject_disc(&mut self) {
        self.disc = None;
        self.disc_type = DiscType::NoDisc;
        self.clear_staged_sectors();
        self.set_drive_status(drive_stat::STOP);
    }

    /// Clear any staged sector/ToC payload, active read stream, and DMA read cursor.
    #[inline]
    pub fn clear_staged_sectors(&mut self) {
        self.sector_buffer.clear();
        self.sector_read_offset = 0;
        self.active_read_stream = None;
    }

    /// Access the unread staged sector bytes currently buffered in memory.
    pub fn staged_sector_bytes(&self) -> &[u8] {
        &self.sector_buffer[self.sector_read_offset..]
    }

    /// Number of unread staged bytes currently available for IOP DMA Channel 3 (`0x1F80_10B0`),
    /// including unbuffered tail sectors of an active streaming read.
    #[inline]
    pub fn staged_remaining(&self) -> usize {
        debug_assert!(self.sector_read_offset <= self.sector_buffer.len());
        let buffered = self
            .sector_buffer
            .len()
            .saturating_sub(self.sector_read_offset);
        let streamed = self
            .active_read_stream
            .map_or(0, ActiveReadStream::remaining_bytes);
        buffered.saturating_add(streamed)
    }

    /// Pop up to 4 staged bytes as a little-endian 32-bit word for IOP DMA Channel 3, advancing
    /// `sector_read_offset` and transparently refilling bounded chunks from `active_read_stream`
    /// so multi-chunk `intrh_dma_3` re-arms (`ps2sdk` `cdvdman.c` L5590–5601) stream arbitrarily
    /// large reads without truncation or re-issuing an N-command.
    #[inline]
    pub fn read_dma_word(&mut self) -> Option<u32> {
        debug_assert!(self.sector_read_offset <= self.sector_buffer.len());
        if self.sector_read_offset >= self.sector_buffer.len() {
            if self.active_read_stream.is_some() {
                if !self.refill_stream_chunk() {
                    return None;
                }
            } else {
                return None;
            }
        }
        let buffered_rem = self
            .sector_buffer
            .len()
            .saturating_sub(self.sector_read_offset);
        if buffered_rem == 0 {
            return None;
        }
        let take = buffered_rem.min(4);
        let mut bytes = [0u8; 4];
        bytes[..take].copy_from_slice(
            &self.sector_buffer[self.sector_read_offset..self.sector_read_offset + take],
        );
        self.sector_read_offset += take;
        if self.sector_read_offset >= self.sector_buffer.len() {
            self.sector_buffer.clear();
            self.sector_read_offset = 0;
        }
        Some(u32::from_le_bytes(bytes))
    }

    /// Last CDVD error code (`0x00` = `SCECdErNO`, `0x12` = `SCECdErNODISC`, etc.).
    #[inline]
    pub const fn last_error(&self) -> u8 {
        self.error
    }

    /// Current optical head LSN position.
    #[inline]
    pub const fn current_lsn(&self) -> u32 {
        self.current_lsn
    }

    /// Returns `true` if any unacknowledged CDVD interrupt flag is pending in `0x1F40_2008`.
    #[inline]
    pub const fn irq_pending(&self) -> bool {
        (self.i_stat & cdvd_istat::VALID_MASK) != 0
    }

    /// Update live drive status (`0x0A`) and OR into sticky status (`0x0B`).
    #[inline]
    fn set_drive_status(&mut self, status: u8) {
        self.drive_status = status;
        self.sticky_status |= status;
    }

    /// Read a byte from CDVD I/O port `0x1F40_2000 + offset`.
    pub fn read_reg(&mut self, offset: u8) -> Result<u8, CdvdError> {
        match offset {
            0x04 => Ok(self.n_cmd),
            0x05 => Ok(self.n_status),
            0x06 => Ok(self.error),
            0x07 => Ok(0),
            0x08 => Ok(self.i_stat & cdvd_istat::VALID_MASK),
            0x0A => Ok(self.drive_status),
            0x0B => Ok(self.sticky_status),
            0x0F => Ok(self.disc_type.as_u8()),
            0x16 => Ok(self.s_cmd),
            0x17 => {
                // Bit 7 = Busy (0: S-cmds complete synchronously),
                // Bit 6 = RFIFO empty (1 if no unread result bytes remain),
                // Bit 5 = Param FIFO ready (1: prevents hangs on cdvdman.c L5273).
                let mut status = s_status::PARAM_READY;
                if self.s_result_head >= self.s_result_len {
                    status |= s_status::RFIFO_EMPTY;
                }
                debug_assert!((status & s_status::BUSY) == 0);
                Ok(status)
            }
            0x18 => {
                if self.s_result_head < self.s_result_len {
                    let b = self.s_result_fifo[usize::from(self.s_result_head)];
                    self.s_result_head += 1;
                    Ok(b)
                } else {
                    Ok(0)
                }
            }
            0x20..=0x24 => Ok(self.key_bytes[usize::from(offset - 0x20)]),
            0x28..=0x2C => Ok(self.key_bytes[5 + usize::from(offset - 0x28)]),
            0x30..=0x34 => Ok(self.key_bytes[10 + usize::from(offset - 0x30)]),
            0x38 => Ok(self.key_state),
            0x39 => Ok(self.key_xor),
            0x3A => Ok(self.dec_ctrl),
            _ => Err(CdvdError::UnimplementedRegister {
                offset,
                is_write: false,
                value: 0,
            }),
        }
    }

    /// Write a byte to CDVD I/O port `0x1F40_2000 + offset`.
    pub fn write_reg(&mut self, offset: u8, val: u8) -> Result<CdvdWriteEffect, CdvdError> {
        let mut effect = CdvdWriteEffect::default();
        match offset {
            0x04 => {
                self.n_cmd = val;
                effect.schedule_ncmd_ee_cycles = Some(self.start_ncmd(val));
            }
            0x05 => {
                if usize::from(self.n_param_len) < CDVD_FIFO_CAPACITY {
                    self.n_param_fifo[usize::from(self.n_param_len)] = val;
                    self.n_param_len += 1;
                } else {
                    tracing::warn!("CDVD N-command param FIFO overflow (16-byte cap)");
                }
            }
            0x06 => {
                self.howto = val;
                if self.pending_ncmd.is_none() {
                    // `cdvdman_setdma3` (`cdvdman.c` L5640, `FETCHED`) writes `HOWTO` right before
                    // pre-arming Ch 3 for a new N-command; drop any unconsumed bytes from an older read.
                    self.clear_staged_sectors();
                }
            }
            0x07 => {
                // BREAK (`ps2tek` L3186, `ps2sdk` `iop_regs.h` L35): aborts active N-cmd and raises IRQ.
                self.pending_ncmd = None;
                self.n_param_len = 0;
                self.clear_staged_sectors();
                self.n_status = n_status::READY;
                self.error = 0x01; // SCECdErABRT
                self.i_stat |= cdvd_istat::NCMD_COMPLETE;
                if self.disc_type.is_present() {
                    self.set_drive_status(drive_stat::PAUSE);
                } else {
                    self.set_drive_status(drive_stat::STOP);
                }
                effect.cancel_ncmd = true;
                effect.raise_cdvd_irq = true;
            }
            0x08 => {
                // W1C acknowledge (`ps2tek` L3191).
                self.i_stat &= !(val & cdvd_istat::VALID_MASK);
            }
            0x16 => {
                self.s_cmd = val;
                self.execute_scmd(val);
            }
            0x17 => {
                if usize::from(self.s_param_len) < CDVD_FIFO_CAPACITY {
                    self.s_param_fifo[usize::from(self.s_param_len)] = val;
                    self.s_param_len += 1;
                } else {
                    tracing::warn!("CDVD S-command param FIFO overflow (16-byte cap)");
                }
            }
            0x38 => self.key_state = val,
            0x39 => self.key_xor = val,
            0x3A => self.dec_ctrl = val,
            _ => {
                return Err(CdvdError::UnimplementedRegister {
                    offset,
                    is_write: true,
                    value: val,
                });
            }
        }
        Ok(effect)
    }

    fn start_ncmd(&mut self, cmd: u8) -> u64 {
        let params_len = usize::from(self.n_param_len);
        let mut params = [0u8; CDVD_FIFO_CAPACITY];
        params[..params_len].copy_from_slice(&self.n_param_fifo[..params_len]);
        self.n_param_len = 0;
        self.clear_staged_sectors();

        self.error = 0;
        self.n_status = n_status::BUSY;

        let (pending, delay) = match cmd {
            0x00 | 0x01 => (PendingNcmd::Nop, NCMD_QUICK_EE_CYCLES),
            0x02 => {
                self.set_drive_status(drive_stat::SEEK);
                (PendingNcmd::Standby, NCMD_QUICK_EE_CYCLES)
            }
            0x03 => (PendingNcmd::Stop, NCMD_READ_EE_CYCLES),
            0x04 => (PendingNcmd::Pause, NCMD_QUICK_EE_CYCLES),
            0x05 => {
                let lsn = u32::from_le_bytes([params[0], params[1], params[2], params[3]]);
                self.set_drive_status(drive_stat::SEEK);
                (PendingNcmd::Seek { lsn }, NCMD_QUICK_EE_CYCLES)
            }
            0x06 => {
                let lsn = u32::from_le_bytes([params[0], params[1], params[2], params[3]]);
                let count = u32::from_le_bytes([params[4], params[5], params[6], params[7]]);
                let block_mode = params[10];
                self.set_drive_status(drive_stat::READ);
                (
                    PendingNcmd::ReadCd {
                        lsn,
                        count,
                        block_mode,
                    },
                    NCMD_READ_EE_CYCLES,
                )
            }
            0x08 => {
                let lsn = u32::from_le_bytes([params[0], params[1], params[2], params[3]]);
                let count = u32::from_le_bytes([params[4], params[5], params[6], params[7]]);
                self.set_drive_status(drive_stat::READ);
                (PendingNcmd::ReadDvd { lsn, count }, NCMD_READ_EE_CYCLES)
            }
            0x09 => {
                self.set_drive_status(drive_stat::READ);
                (PendingNcmd::GetToc, NCMD_READ_EE_CYCLES)
            }
            0x0C => (PendingNcmd::ReadKey, NCMD_QUICK_EE_CYCLES),
            other => {
                tracing::warn!(
                    cmd = format_args!("0x{other:02X}"),
                    "Unknown CDVD N-command"
                );
                (PendingNcmd::Unknown(other), NCMD_QUICK_EE_CYCLES)
            }
        };

        self.pending_ncmd = Some(pending);
        debug_assert!(self.pending_ncmd.is_some());
        debug_assert!((self.n_status & n_status::BUSY) != 0);
        delay
    }

    /// Complete the scheduled asynchronous N-command (`HardwareEventKind::CdvdNcmdComplete`).
    ///
    /// Returns `true` if `IopIrqFlags::CDVD` (`IRQ2`) should be asserted on IOP `INTC`.
    pub fn complete_pending_ncmd(&mut self) -> bool {
        let Some(cmd) = self.pending_ncmd.take() else {
            return false;
        };

        let mut is_data_read = false;
        match cmd {
            PendingNcmd::Nop => {}
            PendingNcmd::Standby => {
                self.current_lsn = 0;
                self.set_drive_status(drive_stat::PAUSE);
            }
            PendingNcmd::Stop => {
                self.current_lsn = 0;
                self.set_drive_status(drive_stat::STOP);
            }
            PendingNcmd::Pause => {
                self.set_drive_status(drive_stat::PAUSE);
            }
            PendingNcmd::Seek { lsn } => {
                if self.disc.is_some() {
                    self.current_lsn = lsn;
                    self.set_drive_status(drive_stat::PAUSE);
                } else {
                    self.error = 0x12; // SCECdErNODISC
                    self.set_drive_status(drive_stat::STOP);
                }
            }
            PendingNcmd::ReadCd {
                lsn,
                count,
                block_mode,
            } => {
                is_data_read = self.perform_cd_read(lsn, count, block_mode);
            }
            PendingNcmd::ReadDvd { lsn, count } => {
                is_data_read = self.perform_dvd_read(lsn, count);
            }
            PendingNcmd::GetToc => {
                self.clear_staged_sectors();
                if let Some(ref disc) = self.disc {
                    let toc_len = if self.disc_type.is_dvd() {
                        DVD_FRAMED_SECTOR_SIZE
                    } else {
                        CD_TOC_BYTES
                    };
                    self.sector_buffer.resize(toc_len, 0);
                    // Populate DVD dual-layer PTP descriptor when present (`ps2sdk` `cdvdman.c` L4361, L4384, `FETCHED`).
                    if self.disc_type.is_dvd() {
                        if let Some(l1_lsn) = disc.layer1_start_lsn() {
                            let encoded = l1_lsn.saturating_add(0x3_0000).saturating_sub(1);
                            self.sector_buffer[14] = 0x20;
                            self.sector_buffer[21] = ((encoded >> 16) & 0xFF) as u8;
                            self.sector_buffer[22] = ((encoded >> 8) & 0xFF) as u8;
                            self.sector_buffer[23] = (encoded & 0xFF) as u8;
                        }
                    }
                    self.set_drive_status(drive_stat::PAUSE);
                    is_data_read = true;
                } else {
                    self.error = 0x12; // SCECdErNODISC
                    self.set_drive_status(drive_stat::STOP);
                }
            }
            PendingNcmd::ReadKey => {
                // MagicGate disc-key authentication stub (satisfies clean-room boot checks).
                self.key_bytes.fill(0);
                self.key_state = 0x05;
                self.key_xor = 0;
            }
            PendingNcmd::Unknown(_) => {
                self.error = 0x10; // SCECdErCMD
            }
        }

        self.n_status = n_status::READY | if self.error != 0 { n_status::ERROR } else { 0 };
        self.i_stat |= cdvd_istat::NCMD_COMPLETE;
        if is_data_read && self.error == 0 {
            self.i_stat |= cdvd_istat::DATA_READY;
        }
        debug_assert!((self.n_status & n_status::BUSY) == 0);
        debug_assert!((self.n_status & n_status::READY) != 0);
        true
    }

    fn start_read_stream(&mut self, lsn: u32, count: u32, block_mode: u8, is_dvd: bool) -> bool {
        self.clear_staged_sectors();
        let Some(ref disc) = self.disc else {
            self.error = 0x12; // SCECdErNODISC
            self.set_drive_status(drive_stat::STOP);
            return false;
        };
        if count == 0 {
            self.set_drive_status(drive_stat::PAUSE);
            return true;
        }
        let total_sectors = u64::from(disc.sector_count());
        let end_lsn = u64::from(lsn).saturating_add(u64::from(count));
        if end_lsn > total_sectors {
            self.error = 0x20; // SCECdErIPI
            self.set_drive_status(drive_stat::PAUSE);
            return false;
        }

        self.active_read_stream = Some(ActiveReadStream {
            next_lsn: lsn,
            remaining_sectors: count,
            block_mode,
            is_dvd,
        });
        if !self.refill_stream_chunk() {
            return false;
        }
        self.set_drive_status(drive_stat::PAUSE);
        true
    }

    fn refill_stream_chunk(&mut self) -> bool {
        let Some(mut stream) = self.active_read_stream else {
            return false;
        };
        if stream.remaining_sectors == 0 {
            self.active_read_stream = None;
            return false;
        }
        let Some(ref mut disc) = self.disc else {
            self.clear_staged_sectors();
            self.error = 0x12; // SCECdErNODISC
            self.set_drive_status(drive_stat::STOP);
            return false;
        };

        let chunk = stream.remaining_sectors.min(STREAM_CHUNK_SECTORS);
        let stride = stream.sector_stride();
        self.sector_buffer.clear();
        self.sector_read_offset = 0;
        let needed = (chunk as usize) * stride;
        if self.sector_buffer.capacity() < needed {
            self.sector_buffer.reserve(needed);
        }

        if stream.is_dvd {
            let mut framed = [0u8; DVD_FRAMED_SECTOR_SIZE];
            for idx in 0..chunk {
                let cur = stream.next_lsn.saturating_add(idx);
                if disc.read_raw_sector(cur, &mut framed).is_err() {
                    self.clear_staged_sectors();
                    self.error = 0x20; // SCECdErIPI
                    self.set_drive_status(drive_stat::PAUSE);
                    return false;
                }
                self.sector_buffer.extend_from_slice(&framed);
                self.current_lsn = cur.saturating_add(1);
            }
        } else {
            let mut user = [0u8; USER_SECTOR_SIZE];
            let mut raw = [0u8; 2352];
            for idx in 0..chunk {
                let cur = stream.next_lsn.saturating_add(idx);
                let res = if stride == USER_SECTOR_SIZE {
                    disc.read_user_sector(cur, &mut user).map(|()| {
                        self.sector_buffer.extend_from_slice(&user);
                    })
                } else {
                    disc.read_raw_sector(cur, &mut raw).map(|n| {
                        let start = if n >= 2352 { 2352 - stride } else { 0 };
                        let avail = n.saturating_sub(start).min(stride);
                        self.sector_buffer
                            .extend_from_slice(&raw[start..start + avail]);
                        if avail < stride {
                            self.sector_buffer
                                .resize(self.sector_buffer.len() + (stride - avail), 0);
                        }
                    })
                };
                if res.is_err() {
                    self.clear_staged_sectors();
                    self.error = 0x20; // SCECdErIPI
                    self.set_drive_status(drive_stat::PAUSE);
                    return false;
                }
                self.current_lsn = cur.saturating_add(1);
            }
        }

        stream.next_lsn = stream.next_lsn.saturating_add(chunk);
        stream.remaining_sectors -= chunk;
        self.active_read_stream = if stream.remaining_sectors > 0 {
            Some(stream)
        } else {
            None
        };
        debug_assert_eq!(self.sector_buffer.len(), needed);
        true
    }

    fn perform_cd_read(&mut self, lsn: u32, count: u32, block_mode: u8) -> bool {
        self.start_read_stream(lsn, count, block_mode, false)
    }

    fn perform_dvd_read(&mut self, lsn: u32, count: u32) -> bool {
        self.start_read_stream(lsn, count, 0, true)
    }

    fn push_s_result(&mut self, bytes: &[u8]) {
        let count = bytes.len().min(CDVD_FIFO_CAPACITY);
        self.s_result_fifo[..count].copy_from_slice(&bytes[..count]);
        self.s_result_head = 0;
        self.s_result_len = count as u8;
    }

    /// Execute a synchronous CDVD S-command (`0x1F40_2016` write; `ps2sdk` `cdvdman.c`, `FETCHED`).
    fn execute_scmd(&mut self, cmd: u8) {
        let plen = usize::from(self.s_param_len);
        let mut params = [0u8; CDVD_FIFO_CAPACITY];
        params[..plen].copy_from_slice(&self.s_param_fifo[..plen]);
        self.s_param_len = 0;
        self.s_result_head = 0;
        self.s_result_len = 0;

        match cmd {
            // 0x03 Subcommand prefix (`cdvdman.c` L7364–7439, `FETCHED`)
            0x03 => {
                let sub = if plen > 0 { params[0] } else { 0 };
                match sub {
                    // 0x03:0x00 MechaconVersion (4 bytes)
                    0x00 => {
                        let mv = self.nvm.mechacon_version;
                        self.push_s_result(&mv);
                    }
                    // 0x03:0x44 WriteConsoleID ([0x44, id[8]] -> [status=0])
                    0x44 => {
                        if plen >= 9 {
                            let mut id = [0u8; 8];
                            id.copy_from_slice(&params[1..9]);
                            self.nvm.write_console_id(&id);
                            self.push_s_result(&[0x00]);
                        } else {
                            self.push_s_result(&[0x80]);
                        }
                    }
                    // 0x03:0x45 ReadConsoleID ([0x45] -> [status=0, id[8]])
                    0x45 => {
                        let id = self.nvm.read_console_id();
                        let mut out = [0u8; 9];
                        out[0] = 0x00;
                        out[1..9].copy_from_slice(&id);
                        self.push_s_result(&out);
                    }
                    // 0x03:0xFD RenewalDate (`cdvdman.c` L7408, `H-CDVD-03` `GUESS`)
                    0xFD => {
                        self.push_s_result(&[0x00, 0x04, 0x06, 0x14, 0x00]);
                    }
                    other => {
                        tracing::warn!(
                            sub = format_args!("0x{other:02X}"),
                            plen,
                            "Unhandled CDVD S-command 0x03 subcommand"
                        );
                        self.push_s_result(&[0x80]);
                    }
                }
            }
            // 0x05 UpdateStickyFlags (`ps2tek` L3366)
            0x05 => {
                self.sticky_status = self.drive_status;
                self.push_s_result(&[0x00]);
            }
            // 0x06 TrayReq (`cdvdman.c` L8026, `FETCHED`): param 0=open, 1=close
            0x06 => {
                let req = if plen > 0 { params[0] } else { 1 };
                if req == 0 {
                    self.set_drive_status(drive_stat::SHELL_OPEN);
                } else if self.disc.is_some() {
                    self.set_drive_status(drive_stat::PAUSE);
                } else {
                    self.set_drive_status(drive_stat::STOP);
                }
                self.push_s_result(&[0x00]);
            }
            // 0x08 ReadRTC (`ps2tek` L3374, `cdvdman.c` L7938, `FETCHED`)
            0x08 => {
                let bytes = self.rtc.now().to_cdvd_bytes();
                self.push_s_result(&bytes);
            }
            // 0x09 WriteRTC (`cdvdman.c` L7971: 7 bytes; `ps2tek` L3394: 8 bytes)
            0x09 => match RtcTime::from_cdvd_write_params(&params[..plen]) {
                Ok(t) => {
                    self.rtc.set(t);
                    self.push_s_result(&[0x00]);
                }
                Err(_) => {
                    tracing::warn!(plen, "CDVD WriteRTC received invalid timestamp");
                    self.push_s_result(&[0x80]);
                }
            },
            // 0x0A ReadNVM (`cdvdman.c` L7974–7986, `FETCHED`): [addr_hi, addr_lo] -> [stat, hi, lo]
            0x0A => {
                if plen >= 2 {
                    let addr = u16::from_be_bytes([params[0], params[1]]);
                    if let Some(word) = self.nvm.read_word_be(addr) {
                        let b = word.to_be_bytes();
                        self.push_s_result(&[0x00, b[0], b[1]]);
                    } else {
                        self.push_s_result(&[0x80, 0x00, 0x00]);
                    }
                } else {
                    self.push_s_result(&[0x80, 0x00, 0x00]);
                }
            }
            // 0x0B WriteNVM (`cdvdman.c` L7989–8001, `FETCHED`): [addr_hi, addr_lo, d_hi, d_lo] -> [stat]
            0x0B => {
                if plen >= 4 {
                    let addr = u16::from_be_bytes([params[0], params[1]]);
                    let val = u16::from_be_bytes([params[2], params[3]]);
                    let st = if self.nvm.write_word_be(addr, val) {
                        0x00
                    } else {
                        0x80
                    };
                    self.push_s_result(&[st]);
                } else {
                    self.push_s_result(&[0x80]);
                }
            }
            // 0x0C SetHDMode (`cdvdman.c` L8608, `FETCHED`)
            0x0C => {
                self.push_s_result(&[0x00]);
            }
            // 0x12 ReadILinkID (`cdvdman.c` L7268, `FETCHED`)
            0x12 => {
                let id = self.nvm.read_ilink_id();
                let mut out = [0u8; 9];
                out[0] = 0x00;
                out[1..9].copy_from_slice(&id);
                self.push_s_result(&out);
            }
            // 0x13 WriteILinkID (`cdvdman.c` L7323, `FETCHED`)
            0x13 => {
                if plen >= 8 {
                    let mut id = [0u8; 8];
                    id.copy_from_slice(&params[..8]);
                    self.nvm.write_ilink_id(&id);
                    self.push_s_result(&[0x00]);
                } else {
                    self.push_s_result(&[0x80]);
                }
            }
            // 0x15 ForbidDVD (`ps2tek` L3414, `cdvdman.c` L7494, `FETCHED`)
            0x15 => {
                self.push_s_result(&[0x05]);
            }
            // 0x17 ReadModelName (`cdvdman.c` L7301, `FETCHED`): [offset (0|8)] -> [stat, name[8]]
            0x17 => {
                let off = if plen > 0 { params[0] } else { 0 };
                let half = self.nvm.read_model_name_half(off);
                let mut out = [0u8; 9];
                out[0] = 0x00;
                out[1..9].copy_from_slice(&half);
                self.push_s_result(&out);
            }
            // 0x18 WriteModelName (`cdvdman.c` L7343, `FETCHED`): [offset, data[8]] -> [stat]
            0x18 => {
                if plen >= 9 {
                    let mut half = [0u8; 8];
                    half.copy_from_slice(&params[1..9]);
                    self.nvm.write_model_name_half(params[0], &half);
                    self.push_s_result(&[0x00]);
                } else {
                    self.push_s_result(&[0x80]);
                }
            }
            // 0x19 ForbidRead (`cdvdman.c` L7518, `FETCHED`)
            0x19 => {
                self.push_s_result(&[0x00]);
            }
            // 0x1A BootCertify (`cdvdman.c` L7521, `H-CDVD-03` `GUESS`)
            0x1A => {
                self.push_s_result(&[0x01]);
            }
            // 0x1B CancelPOffRdy (`cdvdman.c` L7536, `FETCHED`)
            0x1B => {
                self.push_s_result(&[0x00]);
            }
            // 0x21 WriteWakeUpTime (`cdvdman.c` L7755–7782, `FETCHED`): 8-byte alarm -> [stat]
            0x21 => {
                if plen >= 8 {
                    self.wakeup_time.copy_from_slice(&params[..8]);
                    self.push_s_result(&[0x00]);
                } else {
                    self.push_s_result(&[0x80]);
                }
            }
            // 0x22 ReadWakeUpTime (`cdvdman.c` L7785–7817, `FETCHED`): [] -> [stat, reason, alarm[8]]
            0x22 => {
                let mut out = [0u8; 10];
                out[0] = 0x00; // stat = OK
                out[1] = 0x00; // wakeupreason = normal power-on
                out[2..10].copy_from_slice(&self.wakeup_time);
                self.push_s_result(&out);
            }
            // 0x24 RcBypassCtl (`cdvdman.c` L7873, `FETCHED`): [mode] -> [stat]
            0x24 => {
                if plen >= 1 {
                    self.rc_bypass_mode = params[0];
                    self.push_s_result(&[0x00]);
                } else {
                    self.push_s_result(&[0x80]);
                }
            }
            // 0x36 ReadRegionParams (`cdvdman.c` L7890, `H-CDVD-03` `GUESS`)
            0x36 => {
                let rp = self.nvm.read_region_params();
                let mut out = [0u8; 15];
                out[0] = 0x00;
                out[1..13].copy_from_slice(&rp);
                self.push_s_result(&out);
            }
            // 0x40 OpenConfig (`cdvdman.c` L8484–8509, `FETCHED`)
            0x40 => {
                if plen >= 3 {
                    let st = self.nvm.open_config(params[0], params[1], params[2]);
                    self.push_s_result(&[st]);
                } else {
                    self.push_s_result(&[0x80]);
                }
            }
            // 0x41 ReadConfig (`cdvdman.c` L8529–8540, `FETCHED`: 15 bytes + 8-bit sum checksum)
            0x41 => {
                let block = self.nvm.read_config_block();
                self.push_s_result(&block);
            }
            // 0x42 WriteConfig (`cdvdman.c` L8569–8580, `FETCHED`: 15 bytes + 8-bit sum checksum)
            0x42 => {
                if plen >= 16 {
                    let mut block = [0u8; 16];
                    block.copy_from_slice(&params[..16]);
                    let st = self.nvm.write_config_block(&block);
                    self.push_s_result(&[st]);
                } else {
                    self.push_s_result(&[0x80]);
                }
            }
            // 0x43 CloseConfig (`cdvdman.c` L8517–8526, `FETCHED`)
            0x43 => {
                let st = self.nvm.close_config();
                self.push_s_result(&[st]);
            }
            other => {
                tracing::warn!(
                    cmd = format_args!("0x{other:02X}"),
                    plen,
                    "Unhandled CDVD S-command"
                );
                self.push_s_result(&[0x80]);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::io::Cursor;

    use super::*;
    use crate::disc::IsoImage;
    use crate::nvm::config_block_checksum;

    fn send_scmd(ctrl: &mut CdvdController, cmd: u8, params: &[u8]) -> Vec<u8> {
        // Verify result FIFO is empty before starting.
        assert_ne!(ctrl.read_reg(0x17).unwrap() & s_status::RFIFO_EMPTY, 0);
        assert_ne!(ctrl.read_reg(0x17).unwrap() & s_status::PARAM_READY, 0);
        for &b in params {
            ctrl.write_reg(0x17, b).unwrap();
        }
        ctrl.write_reg(0x16, cmd).unwrap();
        let mut out = Vec::new();
        while (ctrl.read_reg(0x17).unwrap() & s_status::RFIFO_EMPTY) == 0 {
            out.push(ctrl.read_reg(0x18).unwrap());
        }
        out
    }

    #[test]
    fn scmd_mechacon_rtc_sticky_forbid_and_config_roundtrip() {
        let mut ctrl = CdvdController::new();

        // 0x03:0x00 MechaconVersion
        let mv = send_scmd(&mut ctrl, 0x03, &[0x00]);
        assert_eq!(mv, vec![0x00, 0x01, 0x01, 0x00]);

        // 0x08 ReadRTC default launch date (2000-03-04 00:00:00)
        let rtc = send_scmd(&mut ctrl, 0x08, &[]);
        assert_eq!(rtc, vec![0x00, 0x00, 0x00, 0x00, 0x00, 0x04, 0x03, 0x00]);

        // 0x09 WriteRTC (7-byte ps2sdk payload) & read back
        let w = send_scmd(&mut ctrl, 0x09, &[0x59, 0x58, 0x23, 0x00, 0x15, 0x11, 0x26]);
        assert_eq!(w, vec![0x00]);

        // 0x22 ReadWakeUpTime default (10 bytes, disabled alarm 0xFF) + 0x21 WriteWakeUpTime round-trip
        let wu0 = send_scmd(&mut ctrl, 0x22, &[]);
        assert_eq!(wu0, vec![0x00, 0x00, 0xFF, 0, 0, 0, 0, 0, 0, 0]);
        assert_eq!(
            send_scmd(
                &mut ctrl,
                0x21,
                &[0x30, 0x15, 0x08, 0x24, 0x11, 0x26, 0x34, 0x12]
            ),
            vec![0x00]
        );
        assert_eq!(
            send_scmd(&mut ctrl, 0x22, &[]),
            vec![0x00, 0x00, 0x30, 0x15, 0x08, 0x24, 0x11, 0x26, 0x34, 0x12]
        );
        assert_eq!(send_scmd(&mut ctrl, 0x24, &[0x01]), vec![0x00]);
        assert_eq!(w, vec![0x00]);
        assert_eq!(
            send_scmd(&mut ctrl, 0x08, &[]),
            vec![0x00, 0x59, 0x58, 0x23, 0x00, 0x15, 0x11, 0x26]
        );

        // 0x15 ForbidDVD returns [0x05]
        assert_eq!(send_scmd(&mut ctrl, 0x15, &[]), vec![0x05]);

        // 0x06 TrayReq open -> sticky tracks bit 0 even after close; 0x05 clears sticky
        assert_eq!(send_scmd(&mut ctrl, 0x06, &[0]), vec![0x00]);
        assert_eq!(ctrl.read_reg(0x0A).unwrap(), drive_stat::SHELL_OPEN);
        assert_eq!(send_scmd(&mut ctrl, 0x06, &[1]), vec![0x00]);
        assert_eq!(ctrl.read_reg(0x0A).unwrap(), drive_stat::STOP);
        assert_eq!(ctrl.read_reg(0x0B).unwrap(), drive_stat::SHELL_OPEN);
        assert_eq!(send_scmd(&mut ctrl, 0x05, &[]), vec![0x00]);
        assert_eq!(ctrl.read_reg(0x0B).unwrap(), drive_stat::STOP);

        // 0x40/0x41/0x43 OpenConfig/ReadConfig/CloseConfig checksum check
        assert_eq!(send_scmd(&mut ctrl, 0x40, &[0, 1, 1]), vec![0x00]);
        let blk = send_scmd(&mut ctrl, 0x41, &[]);
        assert_eq!(blk.len(), 16);
        assert_eq!(blk[15], config_block_checksum(&blk[..15]));
        assert_eq!(send_scmd(&mut ctrl, 0x43, &[]), vec![0x00]);
    }

    #[test]
    fn ncmd_ready_busy_break_read_dvd_and_fail_fast_unimplemented_offset() {
        let mut ctrl = CdvdController::new();
        assert_eq!(ctrl.read_reg(0x05).unwrap() & 0xC0, 0x40); // Ready & idle

        // Mount a 4-sector ISO
        let mut raw = vec![0u8; 4 * USER_SECTOR_SIZE];
        raw[USER_SECTOR_SIZE] = 0xDE;
        raw[USER_SECTOR_SIZE + 1] = 0xAD;
        ctrl.attach_disc(Box::new(
            IsoImage::from_reader(Cursor::new(raw)).expect("iso"),
        ));
        assert_eq!(ctrl.read_reg(0x0F).unwrap(), DiscType::Ps2Dvd.as_u8());

        // ReadDvd LSN=1, count=1
        for &b in &[1u8, 0, 0, 0, 1, 0, 0, 0] {
            ctrl.write_reg(0x05, b).unwrap();
        }
        let eff = ctrl.write_reg(0x04, 0x08).unwrap();
        assert!(eff.schedule_ncmd_ee_cycles.is_some());
        assert_eq!(ctrl.read_reg(0x05).unwrap() & 0xC0, 0x80); // Busy

        // Complete via scheduler callback
        assert!(ctrl.complete_pending_ncmd());
        assert_eq!(ctrl.read_reg(0x05).unwrap() & 0xC0, 0x40); // Ready again
        assert_eq!(ctrl.read_reg(0x08).unwrap(), 0x03); // DataReady | NcmdComplete
        assert_eq!(ctrl.staged_sector_bytes().len(), DVD_FRAMED_SECTOR_SIZE);
        assert_eq!(ctrl.staged_sector_bytes()[12], 0xDE);
        assert_eq!(ctrl.staged_sector_bytes()[13], 0xAD);

        // W1C acknowledge I_STAT
        ctrl.write_reg(0x08, 0x03).unwrap();
        assert_eq!(ctrl.read_reg(0x08).unwrap(), 0x00);

        // BREAK cancels active N-cmd
        let _ = ctrl.write_reg(0x04, 0x00).unwrap();
        let brk = ctrl.write_reg(0x07, 1).unwrap();
        assert!(brk.cancel_ncmd);
        assert!(brk.raise_cdvd_irq);
        assert_eq!(ctrl.read_reg(0x06).unwrap(), 0x01); // SCECdErABRT

        // Undocumented offset fails fast
        assert!(matches!(
            ctrl.read_reg(0x09),
            Err(CdvdError::UnimplementedRegister {
                offset: 0x09,
                is_write: false,
                value: 0,
            })
        ));
    }

    #[test]
    fn get_toc_sizes_nodisc_error_and_multichunk_dma_cursor() {
        let mut ctrl = CdvdController::new();

        // 1. GetToc with NoDisc reports SCECdErNODISC (0x12), N_STATUS = 0x41, and stages 0 bytes.
        let _ = ctrl.write_reg(0x04, 0x09).unwrap();
        assert!(ctrl.complete_pending_ncmd());
        assert_eq!(ctrl.last_error(), 0x12);
        assert_eq!(ctrl.read_reg(0x05).unwrap(), 0x41);
        assert_eq!(ctrl.read_reg(0x08).unwrap(), cdvd_istat::NCMD_COMPLETE);
        assert_eq!(ctrl.staged_remaining(), 0);
        ctrl.write_reg(0x08, 0x1F).unwrap();

        // 2. Mount DVD -> GetToc stages 2064 bytes; HOWTO write when idle clears stale buffer.
        let mut raw = vec![0u8; 2 * USER_SECTOR_SIZE];
        raw[0..4].copy_from_slice(&0xCAFE_BABEu32.to_le_bytes());
        raw[USER_SECTOR_SIZE..USER_SECTOR_SIZE + 4].copy_from_slice(&0x1357_2468u32.to_le_bytes());
        ctrl.attach_disc(Box::new(
            IsoImage::from_reader(Cursor::new(raw)).expect("iso"),
        ));
        let _ = ctrl.write_reg(0x04, 0x09).unwrap();
        assert!(ctrl.complete_pending_ncmd());
        assert_eq!(ctrl.last_error(), 0);
        assert_eq!(ctrl.staged_remaining(), DVD_FRAMED_SECTOR_SIZE);
        ctrl.write_reg(0x06, 128).unwrap(); // HOWTO write before next pre-arm clears stale bytes
        assert_eq!(ctrl.staged_remaining(), 0);

        // 3. ReadCd 2 sectors (4096 B) -> drain sector 0 via read_dma_word, then sector 1.
        for &b in &[0u8, 0, 0, 0, 2, 0, 0, 0, 0, 0, 0] {
            ctrl.write_reg(0x05, b).unwrap();
        }
        let _ = ctrl.write_reg(0x04, 0x06).unwrap();
        assert!(ctrl.complete_pending_ncmd());
        assert_eq!(ctrl.staged_remaining(), 2 * USER_SECTOR_SIZE);
        assert_eq!(ctrl.read_dma_word(), Some(0xCAFE_BABE));
        for _ in 1..(USER_SECTOR_SIZE / 4) {
            assert!(ctrl.read_dma_word().is_some());
        }
        assert_eq!(ctrl.staged_remaining(), USER_SECTOR_SIZE);
        assert_eq!(ctrl.read_dma_word(), Some(0x1357_2468));
        for _ in 1..(USER_SECTOR_SIZE / 4) {
            assert!(ctrl.read_dma_word().is_some());
        }
        assert_eq!(ctrl.staged_remaining(), 0);
        assert_eq!(ctrl.read_dma_word(), None);
    }

    #[test]
    fn streaming_reads_exceeding_256_sectors_transfer_without_truncation_and_clear_on_abort() {
        const SECTORS: u32 = 300;
        let mut raw = vec![0u8; (SECTORS as usize) * USER_SECTOR_SIZE];
        for s in 0..SECTORS {
            let tag = 0xA500_0000u32 | s;
            let off = (s as usize) * USER_SECTOR_SIZE;
            raw[off..off + 4].copy_from_slice(&tag.to_le_bytes());
        }

        let mut ctrl = CdvdController::new();
        ctrl.attach_disc(Box::new(
            IsoImage::from_reader(Cursor::new(raw.clone())).expect("iso"),
        ));

        // 1. ReadCd 300 sectors (> 256) streams in bounded 16-sector chunks with zero truncation.
        let count_bytes = SECTORS.to_le_bytes();
        for &b in &[
            0u8,
            0,
            0,
            0,
            count_bytes[0],
            count_bytes[1],
            count_bytes[2],
            count_bytes[3],
            0,
            0,
            0,
        ] {
            ctrl.write_reg(0x05, b).unwrap();
        }
        let _ = ctrl.write_reg(0x04, 0x06).unwrap();
        assert!(ctrl.complete_pending_ncmd());
        assert_eq!(ctrl.last_error(), 0);
        assert_eq!(
            ctrl.staged_remaining(),
            (SECTORS as usize) * USER_SECTOR_SIZE
        );
        assert!(
            ctrl.staged_sector_bytes().len() <= (STREAM_CHUNK_SECTORS as usize) * USER_SECTOR_SIZE,
            "buffered chunk must remain bounded"
        );

        let words_per_cd_sector = USER_SECTOR_SIZE / 4;
        for s in 0..SECTORS {
            let first = ctrl.read_dma_word().expect("sector tag word");
            assert_eq!(first, 0xA500_0000u32 | s, "sector {s} mismatch");
            for _ in 1..words_per_cd_sector {
                assert!(ctrl.read_dma_word().is_some());
            }
        }
        assert_eq!(ctrl.staged_remaining(), 0);
        assert_eq!(ctrl.read_dma_word(), None);

        // 2. ReadDvd 300 sectors (> 256) streams framed 2064-byte sectors without truncation.
        for &b in &[
            0u8,
            0,
            0,
            0,
            count_bytes[0],
            count_bytes[1],
            count_bytes[2],
            count_bytes[3],
        ] {
            ctrl.write_reg(0x05, b).unwrap();
        }
        let _ = ctrl.write_reg(0x04, 0x08).unwrap();
        assert!(ctrl.complete_pending_ncmd());
        assert_eq!(ctrl.last_error(), 0);
        assert_eq!(
            ctrl.staged_remaining(),
            (SECTORS as usize) * DVD_FRAMED_SECTOR_SIZE
        );
        let words_per_dvd_sector = DVD_FRAMED_SECTOR_SIZE / 4;
        for s in 0..SECTORS {
            // Header is 12 bytes (3 words), user data starts at word 3.
            let hdr0 = ctrl.read_dma_word().expect("dvd header word 0");
            let psn = s + 0x0003_0000;
            let expected_hdr0 = u32::from_le_bytes([
                0x20,
                ((psn >> 16) & 0xFF) as u8,
                ((psn >> 8) & 0xFF) as u8,
                (psn & 0xFF) as u8,
            ]);
            assert_eq!(hdr0, expected_hdr0, "DVD PSN header mismatch at sector {s}");
            let _ = ctrl.read_dma_word().expect("dvd header word 1");
            let _ = ctrl.read_dma_word().expect("dvd header word 2");
            let tag = ctrl.read_dma_word().expect("dvd payload tag");
            assert_eq!(
                tag,
                0xA500_0000u32 | s,
                "DVD payload mismatch at sector {s}"
            );
            for _ in 4..words_per_dvd_sector {
                assert!(ctrl.read_dma_word().is_some());
            }
        }
        assert_eq!(ctrl.staged_remaining(), 0);
        assert_eq!(ctrl.read_dma_word(), None);

        // 3. Aborting an active stream via BREAK, HOWTO (idle), start_ncmd, and eject_disc clears active_read_stream.
        let start_300_dvd = |c: &mut CdvdController| {
            for &b in &[
                0u8,
                0,
                0,
                0,
                count_bytes[0],
                count_bytes[1],
                count_bytes[2],
                count_bytes[3],
            ] {
                c.write_reg(0x05, b).unwrap();
            }
            let _ = c.write_reg(0x04, 0x08).unwrap();
            assert!(c.complete_pending_ncmd());
            assert!(c.read_dma_word().is_some());
            assert!(c.staged_remaining() > 0);
        };

        // 3a. BREAK (0x07)
        start_300_dvd(&mut ctrl);
        let _ = ctrl.write_reg(0x07, 1).unwrap();
        assert_eq!(ctrl.staged_remaining(), 0);
        assert_eq!(ctrl.read_dma_word(), None);

        // 3b. Idle HOWTO (0x06)
        start_300_dvd(&mut ctrl);
        let _ = ctrl.write_reg(0x06, 0x80).unwrap();
        assert_eq!(ctrl.staged_remaining(), 0);
        assert_eq!(ctrl.read_dma_word(), None);

        // 3c. New N-command (NOP 0x00)
        start_300_dvd(&mut ctrl);
        let _ = ctrl.write_reg(0x04, 0x00).unwrap();
        assert_eq!(ctrl.staged_remaining(), 0);
        assert_eq!(ctrl.read_dma_word(), None);
        assert!(ctrl.complete_pending_ncmd());

        // 3d. eject_disc()
        start_300_dvd(&mut ctrl);
        ctrl.eject_disc();
        assert_eq!(ctrl.staged_remaining(), 0);
        assert_eq!(ctrl.read_dma_word(), None);
    }
}

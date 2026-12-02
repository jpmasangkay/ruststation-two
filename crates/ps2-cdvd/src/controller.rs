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

use std::collections::VecDeque;
use std::fmt;

use crate::bios::{BiosCompanions, BiosInfo, BiosRegion};
use crate::disc::{DiscImage, DiscType, DVD_FRAMED_SECTOR_SIZE, USER_SECTOR_SIZE};
use crate::nvm::NvmState;
use crate::rtc::{FixedRtcClock, RtcClock, RtcTime};
use crate::CdvdError;

/// Maximum events retained by an opt-in [`CdvdTraceLog`] (`4,096` entries).
pub const MAX_CDVD_TRACE_ENTRIES: usize = 4_096;

/// Kind of IOP DMA Channel 3 (`CDVD`) event recorded in [`CdvdTraceLog`].
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum CdvdDma3TraceKind {
    /// Channel 3 `CHCR.24` armed by IOP (`cdvdman_setdma3` / `intrh_dma_3`).
    Arm,
    /// Staged sector/ToC payload transferred into IOP RAM.
    Transfer,
    /// Channel 3 disarmed without transfer (`NoDisc` / `IPI` / `BREAK` / invalid mode).
    Abort,
}

/// Chronological event recorded by an opt-in [`CdvdTraceLog`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CdvdTraceEvent {
    NcmdStart {
        ee_cycle: u64,
        cmd: u8,
        params: [u8; CDVD_FIFO_CAPACITY],
        params_len: u8,
        drive_status: u8,
        disc_type: u8,
    },
    NcmdComplete {
        ee_cycle: u64,
        cmd: u8,
        error: u8,
        i_stat: u8,
        drive_status: u8,
        staged_bytes: usize,
    },
    Scmd {
        ee_cycle: u64,
        cmd: u8,
        params: [u8; CDVD_FIFO_CAPACITY],
        params_len: u8,
        result: [u8; CDVD_FIFO_CAPACITY],
        result_len: u8,
    },
    RegWrite {
        ee_cycle: u64,
        offset: u8,
        val: u8,
    },
    StatusTransition {
        ee_cycle: u64,
        offset: u8,
        old_val: Option<u8>,
        new_val: u8,
    },
    Dma3 {
        ee_cycle: u64,
        kind: CdvdDma3TraceKind,
        madr: u32,
        bcr: u32,
        chcr: u32,
        words: u32,
        staged_rem: usize,
        irq3: bool,
    },
}

fn ncmd_name(cmd: u8) -> &'static str {
    match cmd {
        0x00 => "NOP",
        0x01 => "NOPsync",
        0x02 => "Standby",
        0x03 => "Stop",
        0x04 => "Pause",
        0x05 => "Seek",
        0x06 => "ReadCd",
        0x08 => "ReadDvd",
        0x09 => "GetToc",
        0x0C => "ReadKey",
        _ => "Unknown",
    }
}

fn scmd_name(cmd: u8, sub: Option<u8>) -> &'static str {
    match (cmd, sub) {
        (0x03, Some(0x00)) => "MechaconVersion",
        (0x03, Some(0x44)) => "WriteConsoleID",
        (0x03, Some(0x45)) => "ReadConsoleID",
        (0x03, Some(0xFD)) => "RenewalDate",
        (0x03, _) => "SubCmd03",
        (0x05, _) => "UpdateStickyFlags",
        (0x06, _) => "TrayReq",
        (0x08, _) => "ReadRTC",
        (0x09, _) => "WriteRTC",
        (0x0A, _) => "ReadNVM",
        (0x0B, _) => "WriteNVM",
        (0x0C, _) => "SetHDMode",
        (0x12, _) => "ReadILinkID",
        (0x13, _) => "WriteILinkID",
        (0x15, _) => "ForbidDVD",
        (0x17, _) => "ReadModelName",
        (0x18, _) => "WriteModelName",
        (0x19, _) => "ForbidRead",
        (0x1A, _) => "BootCertify",
        (0x1B, _) => "CancelPOffRdy",
        (0x1E, _) => "ReadRemote",
        (0x21, _) => "WriteWakeUpTime",
        (0x22, _) => "ReadWakeUpTime",
        (0x24, _) => "RcBypassCtl",
        (0x36, _) => "ReadRegionParams",
        (0x3B, _) => "TrayReqDragon",
        (0x40, _) => "OpenConfig",
        (0x41, _) => "ReadConfig",
        (0x42, _) => "WriteConfig",
        (0x43, _) => "CloseConfig",
        _ => "Unknown",
    }
}

fn fmt_hex_bytes(f: &mut fmt::Formatter<'_>, bytes: &[u8]) -> fmt::Result {
    f.write_str("[")?;
    for (idx, b) in bytes.iter().enumerate() {
        if idx > 0 {
            f.write_str(" ")?;
        }
        write!(f, "{b:02X}")?;
    }
    f.write_str("]")
}

impl fmt::Display for CdvdTraceEvent {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::NcmdStart {
                ee_cycle,
                cmd,
                params,
                params_len,
                drive_status,
                disc_type,
            } => {
                let n = usize::from(params_len).min(CDVD_FIFO_CAPACITY);
                let name = ncmd_name(cmd);
                write!(f, "[{ee_cycle:>12}] NCMD 0x{cmd:02X} ({name}) ")?;
                match cmd {
                    0x05 if n >= 4 => {
                        let lsn = u32::from_le_bytes([params[0], params[1], params[2], params[3]]);
                        write!(f, "lsn={lsn}")?;
                    }
                    0x06 if n >= 11 => {
                        let lsn = u32::from_le_bytes([params[0], params[1], params[2], params[3]]);
                        let cnt = u32::from_le_bytes([params[4], params[5], params[6], params[7]]);
                        write!(f, "lsn={lsn} cnt={cnt} mode={}", params[10])?;
                    }
                    0x08 if n >= 8 => {
                        let lsn = u32::from_le_bytes([params[0], params[1], params[2], params[3]]);
                        let cnt = u32::from_le_bytes([params[4], params[5], params[6], params[7]]);
                        write!(f, "lsn={lsn} cnt={cnt}")?;
                    }
                    _ => {
                        write!(f, "in=")?;
                        fmt_hex_bytes(f, &params[..n])?;
                    }
                }
                write!(f, " | stat=0x{drive_status:02X} type=0x{disc_type:02X}")
            }
            Self::NcmdComplete {
                ee_cycle,
                cmd,
                error,
                i_stat,
                drive_status,
                staged_bytes,
            } => write!(
                f,
                "[{ee_cycle:>12}] NCMD_DONE 0x{cmd:02X} ({}) err=0x{error:02X} istat=0x{i_stat:02X} stat=0x{drive_status:02X} staged={staged_bytes}B",
                ncmd_name(cmd)
            ),
            Self::Scmd {
                ee_cycle,
                cmd,
                params,
                params_len,
                result,
                result_len,
            } => {
                let pn = usize::from(params_len).min(CDVD_FIFO_CAPACITY);
                let rn = usize::from(result_len).min(CDVD_FIFO_CAPACITY);
                let sub = if pn > 0 { Some(params[0]) } else { None };
                write!(
                    f,
                    "[{ee_cycle:>12}] SCMD 0x{cmd:02X} ({}) in=",
                    scmd_name(cmd, sub)
                )?;
                fmt_hex_bytes(f, &params[..pn])?;
                f.write_str(" -> out=")?;
                fmt_hex_bytes(f, &result[..rn])
            }
            Self::RegWrite {
                ee_cycle,
                offset,
                val,
            } => {
                let reg = match offset {
                    0x06 => "HOWTO",
                    0x07 => "BREAK",
                    0x08 => "I_STAT_W1C",
                    0x38 => "KEYSTATE",
                    0x39 => "KEYXOR",
                    0x3A => "DEC",
                    _ => "REG",
                };
                write!(f, "[{ee_cycle:>12}] REG_W 0x{offset:02X} ({reg}) = 0x{val:02X}")
            }
            Self::StatusTransition {
                ee_cycle,
                offset,
                old_val,
                new_val,
            } => {
                let reg = match offset {
                    0x0A => "DRIVE_STATUS",
                    0x0B => "STICKY_STATUS",
                    0x0F => "DISC_TYPE",
                    0x38 => "KEYSTATE",
                    _ => "STAT",
                };
                match old_val {
                    Some(prev) => write!(
                        f,
                        "[{ee_cycle:>12}] STAT_R 0x{offset:02X} ({reg}): 0x{prev:02X} -> 0x{new_val:02X}"
                    ),
                    None => write!(
                        f,
                        "[{ee_cycle:>12}] STAT_R 0x{offset:02X} ({reg}): init=0x{new_val:02X}"
                    ),
                }
            }
            Self::Dma3 {
                ee_cycle,
                kind,
                madr,
                bcr,
                chcr,
                words,
                staged_rem,
                irq3,
            } => {
                let tag = match kind {
                    CdvdDma3TraceKind::Arm => "ARM",
                    CdvdDma3TraceKind::Transfer => "XFER",
                    CdvdDma3TraceKind::Abort => "ABORT",
                };
                write!(
                    f,
                    "[{ee_cycle:>12}] DMA3_{tag} madr=0x{madr:08X} bcr=0x{bcr:08X} chcr=0x{chcr:08X} words={words} ({}B) rem={staged_rem}B irq3={irq3}",
                    u64::from(words) * 4
                )
            }
        }
    }
}

/// Bounded ring-tail chronological trace log for CDVD MMIO & IOP DMA Ch 3 activity (opt-in only).
///
/// Retains the most recent [`MAX_CDVD_TRACE_ENTRIES`] events in chronological order while counting
/// evicted head entries in [`Self::dropped`], ensuring long LLE boots keep post-`IOPRP` activity.
#[derive(Clone, Debug, Default)]
pub struct CdvdTraceLog {
    events: VecDeque<CdvdTraceEvent>,
    dropped: u64,
    current_ee_cycle: u64,
    last_polled: [(u8, Option<u8>); 4],
}

impl CdvdTraceLog {
    /// Construct a new empty bounded ring-tail trace log.
    pub fn new() -> Self {
        Self {
            events: VecDeque::new(),
            dropped: 0,
            current_ee_cycle: 0,
            last_polled: [(0x0A, None), (0x0B, None), (0x0F, None), (0x38, None)],
        }
    }

    /// Update the EE cycle clock stamped onto subsequent trace entries.
    #[inline]
    pub fn set_ee_cycle(&mut self, ee_cycle: u64) {
        self.current_ee_cycle = ee_cycle;
    }

    /// Push one trace event, evicting the oldest entry once [`MAX_CDVD_TRACE_ENTRIES`] is reached.
    pub fn push(&mut self, event: CdvdTraceEvent) {
        if self.events.len() >= MAX_CDVD_TRACE_ENTRIES {
            let _ = self.events.pop_front();
            self.dropped = self.dropped.saturating_add(1);
        }
        self.events.push_back(event);
        debug_assert!(self.events.len() <= MAX_CDVD_TRACE_ENTRIES);
    }

    fn record_polled_status(&mut self, offset: u8, val: u8) {
        for (slot_off, prev) in &mut self.last_polled {
            if *slot_off == offset {
                if *prev != Some(val) {
                    let old_val = *prev;
                    *prev = Some(val);
                    let ee_cycle = self.current_ee_cycle;
                    self.push(CdvdTraceEvent::StatusTransition {
                        ee_cycle,
                        offset,
                        old_val,
                        new_val: val,
                    });
                }
                return;
            }
        }
    }

    /// Captured tail events in chronological order (at most [`MAX_CDVD_TRACE_ENTRIES`]).
    #[inline]
    pub fn events(&self) -> &VecDeque<CdvdTraceEvent> {
        &self.events
    }

    /// Number of oldest events evicted after exceeding [`MAX_CDVD_TRACE_ENTRIES`].
    #[inline]
    pub const fn dropped(&self) -> u64 {
        self.dropped
    }
}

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

/// Outcome of [`CdvdController::complete_pending_ncmd`].
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum NcmdStepOutcome {
    /// No asynchronous N-command was pending.
    Idle,
    /// The N-command completed immediately (non-data command, 0-sector read, or error);
    /// caller should assert `IopIrqFlags::CDVD` (`IRQ2`) and abort any armed DMA3 on error.
    Completed { has_error: bool },
    /// A data-read N-command (`ReadCd`, `ReadDvd`, `GetToc`) staged sector payload and awaits
    /// IOP DMA Channel 3 draining [`CdvdController::staged_remaining`] to `0` before
    /// [`CdvdController::finish_data_ncmd_if_drained`] transitions `READY` and asserts `IRQ2`.
    DataStaged,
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
    /// Data-read N-command opcode (`0x06`/`0x08`/`0x09`) whose sectors are staged and awaiting
    /// IOP DMA Channel 3 to drain [`Self::staged_remaining`] to `0` before raising `IRQ2`
    /// (`ps2tek` `#cdvd` L3337–3340; `ps2sdk` `cdvdman.c` L4328–4350 & L5566–5614, `FETCHED`).
    awaiting_dma_ncmd: Option<u8>,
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
    /// Parsed `SYSTEM.CNF` `(4-letter prefix, 5-digit serial)` for the mounted disc (`ReadKey`),
    /// or `None` when absent/unparseable (falling back to region default + serial `00001`).
    disc_serial: Option<([u8; 4], u32)>,
    /// Opt-in boxed trace log (`None` by default -> zero struct bloat & zero allocations).
    trace: Option<Box<CdvdTraceLog>>,
    /// Optional exact LSN watchpoint `[start, end)` used by callers to verify that a specific
    /// file extent (such as the guest `BOOT2` ELF) was actually read over CDVD, avoiding
    /// false-positives from coarse `current_lsn() > elf_lba` comparisons.
    watched_lsn_range: Option<(u32, u32)>,
    /// Set to `true` once any sector inside `watched_lsn_range` is staged by `ReadCd`/`ReadDvd`.
    watched_lsn_hit: bool,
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
            awaiting_dma_ncmd: None,
            current_lsn: 0,
            sector_buffer: Vec::new(),
            sector_read_offset: 0,
            active_read_stream: None,
            wakeup_time: [0xFF, 0, 0, 0, 0, 0, 0, 0],
            rc_bypass_mode: 0,
            nvm: NvmState::new_default(),
            rtc: Box::new(FixedRtcClock::default()),
            disc: None,
            disc_serial: None,
            trace: None,
            watched_lsn_range: None,
            watched_lsn_hit: false,
        }
    }

    /// Enable the opt-in bounded CDVD + IOP DMA Ch 3 trace log (`--trace-cdvd`).
    pub fn enable_trace(&mut self) {
        if self.trace.is_none() {
            self.trace = Some(Box::new(CdvdTraceLog::new()));
        }
    }

    /// Disable and drop the opt-in trace log.
    pub fn disable_trace(&mut self) {
        self.trace = None;
    }

    /// Access the opt-in trace log, if enabled.
    #[inline]
    pub fn trace_log(&self) -> Option<&CdvdTraceLog> {
        self.trace.as_deref()
    }

    /// Update the EE cycle timestamp used for subsequent trace entries (no-op when disabled).
    #[inline]
    pub fn set_trace_cycle(&mut self, ee_cycle: u64) {
        if let Some(ref mut log) = self.trace {
            log.set_ee_cycle(ee_cycle);
        }
    }

    /// Record an IOP DMA Channel 3 (`0x1F80_10B0..=0x1F80_10BC`) event when tracing is enabled.
    #[allow(clippy::too_many_arguments)]
    #[inline]
    pub fn record_dma3_event(
        &mut self,
        ee_cycle: u64,
        kind: CdvdDma3TraceKind,
        madr: u32,
        bcr: u32,
        chcr: u32,
        words: u32,
        staged_rem: usize,
        irq3: bool,
    ) {
        if let Some(ref mut log) = self.trace {
            log.set_ee_cycle(ee_cycle);
            log.push(CdvdTraceEvent::Dma3 {
                ee_cycle,
                kind,
                madr,
                bcr,
                chcr,
                words,
                staged_rem,
                irq3,
            });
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
    pub fn attach_disc(&mut self, mut disc: Box<dyn DiscImage>) {
        self.clear_staged_sectors();
        if self.awaiting_dma_ncmd.take().is_some() {
            self.n_status = n_status::READY;
        }
        self.disc_type = disc.disc_type();
        self.disc_serial = crate::iso9660::read_disc_serial_components(disc.as_mut());
        self.disc = Some(disc);
        self.current_lsn = 0;
        self.watched_lsn_hit = false;
        self.set_drive_status(drive_stat::PAUSE);
    }

    /// Arm an exact `[start_lsn, start_lsn + sector_count)` read watchpoint and clear its hit latch.
    pub fn watch_lsn_range(&mut self, start_lsn: u32, sector_count: u32) {
        let count = sector_count.max(1);
        self.watched_lsn_range = Some((start_lsn, start_lsn.saturating_add(count)));
        self.watched_lsn_hit = false;
    }

    /// Return `true` once a `ReadCd` or `ReadDvd` command has staged at least one sector within
    /// the armed [`Self::watch_lsn_range`].
    #[inline(always)]
    pub const fn watched_lsn_hit(&self) -> bool {
        self.watched_lsn_hit
    }

    /// Eject the currently mounted disc image (if any).
    pub fn eject_disc(&mut self) {
        self.disc = None;
        self.disc_serial = None;
        self.disc_type = DiscType::NoDisc;
        self.dec_ctrl = 0;
        self.key_bytes.fill(0);
        self.key_state = 0;
        self.key_xor = 0;
        self.watched_lsn_hit = false;
        if self.awaiting_dma_ncmd.take().is_some() {
            self.error = 0x12; // SCECdErNODISC
            self.n_status = n_status::READY | n_status::ERROR;
        }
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

    /// Most recent N-command opcode (`0x1F40_2004`, pure non-mutating inspection).
    #[inline]
    pub const fn n_cmd(&self) -> u8 {
        self.n_cmd
    }

    /// Current N-command status register (`0x1F40_2005`, pure non-mutating inspection).
    #[inline]
    pub const fn n_status(&self) -> u8 {
        self.n_status
    }

    /// Current CDVD `I_STAT` register (`0x1F40_2008`, pure non-mutating inspection).
    #[inline]
    pub const fn i_stat(&self) -> u8 {
        self.i_stat & cdvd_istat::VALID_MASK
    }

    /// Current live drive status register (`0x1F40_200A`, pure non-mutating inspection).
    #[inline]
    pub const fn drive_status(&self) -> u8 {
        self.drive_status
    }

    /// Current detected disc type (`0x1F40_200F`, pure non-mutating inspection).
    #[inline]
    pub const fn disc_type(&self) -> DiscType {
        self.disc_type
    }

    /// Current `CDVDreg_DEC` (`0x1F40_203A`) control byte (pure non-mutating inspection).
    #[inline]
    pub const fn dec_ctrl(&self) -> u8 {
        self.dec_ctrl
    }

    /// Returns `true` if a staged data-read N-command is awaiting IOP DMA Ch 3 drain.
    #[inline]
    pub const fn is_awaiting_dma_completion(&self) -> bool {
        self.awaiting_dma_ncmd.is_some()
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
        let val = match offset {
            0x04 => self.n_cmd,
            0x05 => self.n_status,
            0x06 => self.error,
            0x07 => 0,
            0x08 => self.i_stat & cdvd_istat::VALID_MASK,
            0x0A => self.drive_status,
            0x0B => self.sticky_status,
            0x0F => self.disc_type.as_u8(),
            // `ps2sdk` (`dev5_mmio_hwport.h` L40, `cdvdman.c` L3973–4011, `FETCHED`): read-only
            // low-nibble spindle error-recovery hint (`& 0x0F`); `0` = no step-down retry needed.
            0x13 => 0,
            0x16 => self.s_cmd,
            0x17 => {
                // Bit 7 = Busy (0: S-cmds complete synchronously),
                // Bit 6 = RFIFO empty (1 if no unread result bytes remain),
                // Bit 5 = Param FIFO ready (1: prevents hangs on cdvdman.c L5273).
                let mut status = s_status::PARAM_READY;
                if self.s_result_head >= self.s_result_len {
                    status |= s_status::RFIFO_EMPTY;
                }
                debug_assert!((status & s_status::BUSY) == 0);
                status
            }
            0x18 => {
                if self.s_result_head < self.s_result_len {
                    let b = self.s_result_fifo[usize::from(self.s_result_head)];
                    self.s_result_head += 1;
                    b
                } else {
                    0
                }
            }
            0x20..=0x24 => self.key_bytes[usize::from(offset - 0x20)],
            0x28..=0x2C => self.key_bytes[5 + usize::from(offset - 0x28)],
            0x30..=0x34 => self.key_bytes[10 + usize::from(offset - 0x30)],
            0x38 => self.key_state,
            0x39 => self.key_xor,
            0x3A => self.dec_ctrl,
            _ => {
                return Err(CdvdError::UnimplementedRegister {
                    offset,
                    is_write: false,
                    value: 0,
                });
            }
        };
        if let Some(ref mut log) = self.trace {
            if matches!(offset, 0x0A | 0x0B | 0x0F | 0x38) {
                log.record_polled_status(offset, val);
            }
        }
        Ok(val)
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
                if let Some(ref mut log) = self.trace {
                    let ee_cycle = log.current_ee_cycle;
                    log.push(CdvdTraceEvent::RegWrite {
                        ee_cycle,
                        offset,
                        val,
                    });
                }
                if self.pending_ncmd.is_none() {
                    // `cdvdman_setdma3` (`cdvdman.c` L5640, `FETCHED`) writes `HOWTO` right before
                    // pre-arming Ch 3 for a new N-command; drop any unconsumed bytes from an older read.
                    self.clear_staged_sectors();
                    if self.awaiting_dma_ncmd.take().is_some() {
                        self.n_status = n_status::READY;
                        if self.disc_type.is_present() {
                            self.set_drive_status(drive_stat::PAUSE);
                        } else {
                            self.set_drive_status(drive_stat::STOP);
                        }
                    }
                }
            }
            0x07 => {
                // BREAK (`ps2tek` L3186, `ps2sdk` `iop_regs.h` L35): aborts active N-cmd and raises IRQ.
                if let Some(ref mut log) = self.trace {
                    let ee_cycle = log.current_ee_cycle;
                    log.push(CdvdTraceEvent::RegWrite {
                        ee_cycle,
                        offset,
                        val,
                    });
                }
                self.pending_ncmd = None;
                self.awaiting_dma_ncmd = None;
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
                if let Some(ref mut log) = self.trace {
                    let ee_cycle = log.current_ee_cycle;
                    log.push(CdvdTraceEvent::RegWrite {
                        ee_cycle,
                        offset,
                        val,
                    });
                }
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
            0x38 => {
                self.key_state = val;
                if let Some(ref mut log) = self.trace {
                    let ee_cycle = log.current_ee_cycle;
                    log.push(CdvdTraceEvent::RegWrite {
                        ee_cycle,
                        offset,
                        val,
                    });
                }
            }
            0x39 => {
                self.key_xor = val;
                if let Some(ref mut log) = self.trace {
                    let ee_cycle = log.current_ee_cycle;
                    log.push(CdvdTraceEvent::RegWrite {
                        ee_cycle,
                        offset,
                        val,
                    });
                }
            }
            0x3A => {
                self.dec_ctrl = val;
                if let Some(ref mut log) = self.trace {
                    let ee_cycle = log.current_ee_cycle;
                    log.push(CdvdTraceEvent::RegWrite {
                        ee_cycle,
                        offset,
                        val,
                    });
                }
            }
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
        self.awaiting_dma_ncmd = None;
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
        if let Some(ref mut log) = self.trace {
            let ee_cycle = log.current_ee_cycle;
            log.push(CdvdTraceEvent::NcmdStart {
                ee_cycle,
                cmd,
                params,
                params_len: params_len as u8,
                drive_status: self.drive_status,
                disc_type: self.disc_type.as_u8(),
            });
        }
        debug_assert!(self.pending_ncmd.is_some());
        debug_assert!((self.n_status & n_status::BUSY) != 0);
        delay
    }

    fn record_ncmd_complete_trace(&mut self, cmd_opcode: u8, staged_bytes: usize) {
        if self.trace.is_some() {
            let error = self.error;
            let i_stat = self.i_stat;
            let drive_status = self.drive_status;
            if let Some(ref mut log) = self.trace {
                let ee_cycle = log.current_ee_cycle;
                log.push(CdvdTraceEvent::NcmdComplete {
                    ee_cycle,
                    cmd: cmd_opcode,
                    error,
                    i_stat,
                    drive_status,
                    staged_bytes,
                });
            }
        }
    }

    /// Complete the scheduled asynchronous N-command (`HardwareEventKind::CdvdNcmdComplete`).
    ///
    /// For non-data commands, 0-sector reads, and errors, transitions `N_STATUS` to `READY`, sets
    /// `CDVD I_STAT`, and returns [`NcmdStepOutcome::Completed`] so the bus raises IOP `IRQ2`.
    ///
    /// For successful data-read commands (`ReadCd`, `ReadDvd`, `GetToc`) with `staged_remaining() > 0`,
    /// keeps `N_STATUS = BUSY` / `DRIVE_STATUS = READ` and returns [`NcmdStepOutcome::DataStaged`]
    /// without raising `IRQ2` yet. Once IOP DMA Channel 3 drains the final chunk (`staged_remaining() == 0`),
    /// [`Self::finish_data_ncmd_if_drained`] transitions `READY` / `PAUSE` and signals `IRQ2`
    /// (`ps2tek` `#cdvd` L3337–3340; `ps2sdk` `cdvdman.c` L4328–4350 & L5566–5614, `FETCHED`).
    pub fn complete_pending_ncmd(&mut self) -> NcmdStepOutcome {
        let Some(cmd) = self.pending_ncmd.take() else {
            return NcmdStepOutcome::Idle;
        };

        let cmd_opcode = self.n_cmd;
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
                    let sector_count = disc.sector_count();
                    let layer1 = disc.layer1_start_lsn();
                    let toc_len = if self.disc_type.is_dvd() {
                        DVD_FRAMED_SECTOR_SIZE
                    } else {
                        CD_TOC_BYTES
                    };
                    self.sector_buffer.resize(toc_len, 0);
                    if self.disc_type.is_dvd() {
                        populate_dvd_toc(&mut self.sector_buffer, sector_count, layer1);
                    } else {
                        populate_cd_toc(&mut self.sector_buffer, sector_count);
                    }
                    is_data_read = true;
                } else {
                    self.error = 0x12; // SCECdErNODISC
                    self.set_drive_status(drive_stat::STOP);
                }
            }
            PendingNcmd::ReadKey => {
                // Clean-room PS2 disc key registers (`0x20..=0x24`, `0x30..=0x34`, `0x38 = 0x05`):
                // exact inverse of `ps2sdk` `cdvdman.c` L8361–8365 (`FETCHED`) using the mounted
                // disc's parsed `SYSTEM.CNF` `(prefix, serial_num)`, falling back to the
                // region-matched default prefix + serial `00001` only when absent (`H-CDVD-07`).
                if self.disc.is_some() {
                    let (prefix, serial_num) = self
                        .disc_serial
                        .unwrap_or_else(|| (default_region_serial_prefix(self.nvm.bios_region), 1));
                    self.key_bytes = encode_disc_readkey_bytes(prefix, serial_num);
                    self.key_state = 0x05;
                    self.key_xor = 0;
                } else {
                    self.key_bytes.fill(0);
                    self.key_state = 0x00;
                    self.key_xor = 0;
                    self.error = 0x12; // SCECdErNODISC
                }
            }
            PendingNcmd::Unknown(_) => {
                self.error = 0x10; // SCECdErCMD
            }
        }

        if is_data_read && self.error == 0 && self.staged_remaining() > 0 {
            self.awaiting_dma_ncmd = Some(cmd_opcode);
            debug_assert!((self.n_status & n_status::BUSY) != 0);
            debug_assert!(self.staged_remaining() > 0);
            return NcmdStepOutcome::DataStaged;
        }

        self.n_status = n_status::READY | if self.error != 0 { n_status::ERROR } else { 0 };
        self.i_stat |= cdvd_istat::NCMD_COMPLETE;
        if is_data_read && self.error == 0 {
            self.i_stat |= cdvd_istat::DATA_READY;
        }
        let staged_bytes = self.staged_remaining();
        self.record_ncmd_complete_trace(cmd_opcode, staged_bytes);
        debug_assert!((self.n_status & n_status::BUSY) == 0);
        debug_assert!((self.n_status & n_status::READY) != 0);
        NcmdStepOutcome::Completed {
            has_error: self.error != 0,
        }
    }

    /// Finalize an active staged data-read N-command (`ReadCd`, `ReadDvd`, `GetToc`) once IOP DMA
    /// Channel 3 has drained [`Self::staged_remaining`] to `0` (or a mid-stream disc error cleared
    /// the stream).
    ///
    /// Returns `true` when the N-command transitioned to `READY` and `IopIrqFlags::CDVD` (`IRQ2`)
    /// must be asserted on IOP `INTC`.
    pub fn finish_data_ncmd_if_drained(&mut self) -> bool {
        if self.staged_remaining() != 0 {
            return false;
        }
        let Some(cmd_opcode) = self.awaiting_dma_ncmd.take() else {
            return false;
        };
        if self.error == 0 {
            self.set_drive_status(drive_stat::PAUSE);
            self.n_status = n_status::READY;
            self.i_stat |= cdvd_istat::NCMD_COMPLETE | cdvd_istat::DATA_READY;
        } else {
            self.n_status = n_status::READY | n_status::ERROR;
            self.i_stat |= cdvd_istat::NCMD_COMPLETE;
        }
        self.record_ncmd_complete_trace(cmd_opcode, 0);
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
        self.refill_stream_chunk()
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
                if let Some((w_start, w_end)) = self.watched_lsn_range {
                    if cur >= w_start && cur < w_end {
                        self.watched_lsn_hit = true;
                    }
                }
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
                if let Some((w_start, w_end)) = self.watched_lsn_range {
                    if cur >= w_start && cur < w_end {
                        self.watched_lsn_hit = true;
                    }
                }
            }
        }

        if (self.dec_ctrl & 0x03) != 0 {
            let xor_key = self.key_bytes[4] ^ self.key_xor;
            apply_cdvd_dec_in_place(&mut self.sector_buffer, self.dec_ctrl, xor_key);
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
            // 0x1E ReadRemote (`sceRemote2Read`, Slim/Dragon built-in IR receiver, `H-CDVD-03` `SEARCH-ONLY`):
            // 0 params -> 5 bytes `[status=0x00, 0x14, key_lo, key_mid, key_hi]` (all-zero = idle).
            0x1E => {
                self.push_s_result(&[0x00, 0x14, 0x00, 0x00, 0x00]);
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
            // 0x36 ReadRegionParams (`ps2sdk` `cdvdman.c` L7878–7894, `FETCHED`):
            // 0 params -> 15 bytes: `[status=0x00, region_params[12], extra[2]]`.
            0x36 => {
                let rp = self.nvm.read_region_params();
                let mut out = [0u8; 15];
                out[0] = 0x00;
                out[1..13].copy_from_slice(&rp);
                self.push_s_result(&out);
            }
            // 0x3B TrayReqDragon (`ps2sdk` `cdvdman.c` L8045–8062, `FETCHED`):
            // Slim/Dragon Mechacon >= 6.02 tray open/close: `[mode]` -> `[status=0x00]`.
            0x3B => {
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

        if let Some(ref mut log) = self.trace {
            let ee_cycle = log.current_ee_cycle;
            log.push(CdvdTraceEvent::Scmd {
                ee_cycle,
                cmd,
                params,
                params_len: plen as u8,
                result: self.s_result_fifo,
                result_len: self.s_result_len,
            });
        }
    }
}

/// Apply hardware `CDVDreg_DEC` (`0x1F40_203A`) on-the-fly sector decryption in place.
///
/// Primary clean-room source (`ps2sdk` `AFL-2.0`, commit `b04e8973c8a9839d0653d87a8d30cc67fd3c3f05`, `FETCHED`):
/// - `common/include/dev5_mmio_hwport.h` L57 & L79 (`m_dev5_reg_024` XOR key, `CDVDreg_DEC`).
/// - `common/include/libcdvd-common.h` L712–720 (`enable_xor`, `enable_shift`, `shiftval`).
/// - `iop/cdvd/cdvdman/src/cdvdman.c` L8474 (`((shiftval & 7) << 4) | ((!!enable_xor) << 1) | (!!enable_shift)`)
///   and L6877–6880 (`cdvdman_syncdec` recovers the raw sector byte via `data.rotate_left(shift) ^ decxor`,
///   uniquely proving hardware forward order: XOR by `key[4]` first, then 8-bit `rotate_right(shift)`).
#[inline]
pub(crate) fn apply_cdvd_dec_in_place(buf: &mut [u8], dec_ctrl: u8, xor_key: u8) {
    let enable_shift = (dec_ctrl & 0x01) != 0;
    let enable_xor = (dec_ctrl & 0x02) != 0;
    let shift = u32::from((dec_ctrl >> 4) & 7);
    match (enable_xor, enable_shift && shift != 0) {
        (true, true) => {
            for b in buf.iter_mut() {
                *b = (*b ^ xor_key).rotate_right(shift);
            }
        }
        (true, false) => {
            for b in buf.iter_mut() {
                *b ^= xor_key;
            }
        }
        (false, true) => {
            for b in buf.iter_mut() {
                *b = b.rotate_right(shift);
            }
        }
        (false, false) => {}
    }
}

/// Clean-room 4-letter PS2 disc product prefix matched to `region` for `N-cmd 0x0C` (`ReadKey`,
/// `H-CDVD-07`) when no retail serial is present on the disc.
const fn default_region_serial_prefix(region: BiosRegion) -> [u8; 4] {
    match region {
        BiosRegion::Japan => *b"SLPS",
        BiosRegion::America => *b"SLUS",
        BiosRegion::Europe => *b"SLES",
        BiosRegion::China => *b"SCPM",
        BiosRegion::Asia => *b"SCPS",
        BiosRegion::Tool | BiosRegion::Unknown(_) => *b"SLPS",
    }
}

/// Pack a 4-letter 7-bit ASCII prefix (`SLUS`/`SLPS`/`SLES`) and 17-bit serial number into the
/// 15-byte CDVD key registers (`0x20..=0x24`, `0x28..=0x2C`, `0x30..=0x34`), forming the exact
/// inverse of `ps2sdk` `cdvdman.c` L8361–8365 (`FETCHED`), with `key[14]` bit 2 (`0x04`) set
/// (`H-CDVD-07`).
pub(crate) const fn encode_disc_readkey_bytes(prefix: [u8; 4], serial_num: u32) -> [u8; 15] {
    let c0 = prefix[0] & 0x7F;
    let c1 = prefix[1] & 0x7F;
    let c2 = prefix[2] & 0x7F;
    let c3 = prefix[3] & 0x7F;
    let num = serial_num & 0x1_FFFF;
    let mut key = [0u8; 15];
    key[0] = ((c3 & 0x01) << 7) | (((num >> 10) & 0x7F) as u8);
    key[1] = ((c2 & 0x03) << 6) | ((c3 >> 1) & 0x3F);
    key[2] = ((c1 & 0x07) << 5) | ((c2 >> 2) & 0x1F);
    key[3] = ((c0 & 0x0F) << 4) | ((c1 >> 3) & 0x0F);
    key[4] = (((num & 0x1F) as u8) << 3) | ((c0 >> 4) & 0x07);
    key[14] = ((((num >> 5) & 0x1F) as u8) << 3) | 0x04;
    key
}

/// Encode an integer `0..=99` as packed 2-digit BCD (clamped to `99`).
#[inline]
const fn to_bcd(val: u32) -> u8 {
    let clamped = if val > 99 { 99 } else { val };
    (((clamped / 10) << 4) | (clamped % 10)) as u8
}

/// Convert a logical sector number (`LSN`) into standard CD-ROM BCD `(minute, second, frame)` with
/// the `150`-frame (`00:02:00`) Track-1 pregap.
#[inline]
pub(crate) const fn lsn_to_bcd_msf(lsn: u32) -> (u8, u8, u8) {
    let total = lsn.saturating_add(150);
    let frame = total % 75;
    let total_secs = total / 75;
    let sec = total_secs % 60;
    let min = total_secs / 60;
    (to_bcd(min), to_bcd(sec), to_bcd(frame))
}

/// Populate a clean-room 2064-byte DVD `GetToc` (`N-cmd 0x09`) payload combining the 12-byte
/// Control Data Zone sector header (`PSN 0x02F200`) with ECMA-267 §29.1 Physical Format
/// Information (`toc[14]` layer/path and `toc[21..=23]` end PSN verified against `ps2sdk`
/// `cdvdman.c` L4361 & L4384, `FETCHED`).
fn populate_dvd_toc(buf: &mut [u8], sector_count: u32, layer1_start_lsn: Option<u32>) {
    debug_assert!(buf.len() >= DVD_FRAMED_SECTOR_SIZE);
    // 12-byte framed DVD Control Data sector header (Lead-in Control Data Zone start PSN 0x02F200).
    buf[0] = 0x24;
    buf[1] = 0x02;
    buf[2] = 0xF2;
    buf[3] = 0x00;

    // ECMA-267 §29.1 Physical Format Information at offset +12:
    buf[12] = 0x01; // Book type 0 (DVD-ROM), Part version 1
    buf[13] = 0x02; // 120mm disc, 10.08 Mbps max transfer rate
    buf[14] = if layer1_start_lsn.is_some() {
        0x21 // 2 layers (0x20), PTP (0x00), embossed data (0x01)
    } else {
        0x01 // 1 layer (0x00), PTP (0x00), embossed data (0x01)
    };
    buf[15] = 0x00; // Linear/track density
                    // Starting PSN of Data Area = 0x0003_0000
    buf[16] = 0x00;
    buf[17] = 0x03;
    buf[18] = 0x00;
    buf[19] = 0x00;
    // Ending PSN of Data Area (or Layer 0 for dual-layer PTP per cdvdman.c L4361)
    let end_lsn = layer1_start_lsn.unwrap_or_else(|| sector_count.max(1));
    let end_psn = end_lsn.saturating_add(0x0003_0000).saturating_sub(1);
    buf[20] = 0x00;
    buf[21] = ((end_psn >> 16) & 0xFF) as u8;
    buf[22] = ((end_psn >> 8) & 0xFF) as u8;
    buf[23] = (end_psn & 0xFF) as u8;
}

/// Populate a clean-room 1024-byte CD-ROM `GetToc` (`N-cmd 0x09`) payload with Red Book Q-channel
/// 10-byte descriptors (`0xA0` first track, `0xA1` last track, `0xA2` lead-out MSF, Track 1 at
/// `00:02:00`; `H-CDVD-06`, `SEARCH-ONLY`/`GUESS`).
fn populate_cd_toc(buf: &mut [u8], sector_count: u32) {
    debug_assert!(buf.len() >= CD_TOC_BYTES);
    let (lo_m, lo_s, lo_f) = lsn_to_bcd_msf(sector_count);
    // Entry 0 [0..10]: POINT 0xA0 — First track = 1, Disc type = 0x20 (CD-ROM XA Mode 2)
    buf[0] = 0x41;
    buf[2] = 0xA0;
    buf[7] = 0x01;
    buf[8] = 0x20;
    buf[9] = 0x00;
    // Entry 1 [10..20]: POINT 0xA1 — Last track = 1
    buf[10] = 0x41;
    buf[12] = 0xA1;
    buf[17] = 0x01;
    // Entry 2 [20..30]: POINT 0xA2 — Lead-out start MSF (BCD)
    buf[20] = 0x41;
    buf[22] = 0xA2;
    buf[27] = lo_m;
    buf[28] = lo_s;
    buf[29] = lo_f;
    // Entry 3 [30..40]: Track 01 start = 00:02:00 MSF (LSN 0)
    buf[30] = 0x41;
    buf[32] = 0x01;
    buf[37] = 0x00;
    buf[38] = 0x02;
    buf[39] = 0x00;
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

        // Stage via scheduler callback: stays BUSY/READ until DMA drains all staged bytes.
        assert_eq!(ctrl.complete_pending_ncmd(), NcmdStepOutcome::DataStaged);
        assert_eq!(ctrl.read_reg(0x05).unwrap() & 0xC0, 0x80); // Still busy awaiting DMA3 drain
        assert_eq!(ctrl.read_reg(0x0A).unwrap(), drive_stat::READ);
        assert_eq!(ctrl.read_reg(0x08).unwrap(), 0x00); // No premature IRQ2 while staged_remaining > 0
        assert!(!ctrl.finish_data_ncmd_if_drained());
        assert_eq!(ctrl.staged_sector_bytes().len(), DVD_FRAMED_SECTOR_SIZE);
        assert_eq!(ctrl.staged_sector_bytes()[12], 0xDE);
        assert_eq!(ctrl.staged_sector_bytes()[13], 0xAD);

        // Drain full DVD sector via DMA3 word reads, then finalize N-command.
        for _ in 0..(DVD_FRAMED_SECTOR_SIZE / 4) {
            assert!(ctrl.read_dma_word().is_some());
        }
        assert_eq!(ctrl.staged_remaining(), 0);
        assert!(ctrl.finish_data_ncmd_if_drained());
        assert!(!ctrl.finish_data_ncmd_if_drained()); // Idempotent once finalized
        assert_eq!(ctrl.read_reg(0x05).unwrap() & 0xC0, 0x40); // Ready again
        assert_eq!(ctrl.read_reg(0x0A).unwrap(), drive_stat::PAUSE);
        assert_eq!(ctrl.read_reg(0x08).unwrap(), 0x03); // DataReady | NcmdComplete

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
        assert_eq!(
            ctrl.complete_pending_ncmd(),
            NcmdStepOutcome::Completed { has_error: true }
        );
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
        assert_eq!(ctrl.complete_pending_ncmd(), NcmdStepOutcome::DataStaged);
        assert_eq!(ctrl.last_error(), 0);
        assert_eq!(ctrl.staged_remaining(), DVD_FRAMED_SECTOR_SIZE);
        ctrl.write_reg(0x06, 128).unwrap(); // HOWTO write before next pre-arm clears stale bytes
        assert_eq!(ctrl.staged_remaining(), 0);

        // 3. ReadCd 2 sectors (4096 B) -> drain sector 0 via read_dma_word, then sector 1.
        for &b in &[0u8, 0, 0, 0, 2, 0, 0, 0, 0, 0, 0] {
            ctrl.write_reg(0x05, b).unwrap();
        }
        let _ = ctrl.write_reg(0x04, 0x06).unwrap();
        assert_eq!(ctrl.complete_pending_ncmd(), NcmdStepOutcome::DataStaged);
        assert_eq!(ctrl.staged_remaining(), 2 * USER_SECTOR_SIZE);
        assert_eq!(ctrl.read_dma_word(), Some(0xCAFE_BABE));
        for _ in 1..(USER_SECTOR_SIZE / 4) {
            assert!(ctrl.read_dma_word().is_some());
        }
        assert_eq!(ctrl.staged_remaining(), USER_SECTOR_SIZE);
        assert!(
            !ctrl.finish_data_ncmd_if_drained(),
            "must NOT complete N-cmd while sector 1 remains"
        );
        assert_eq!(ctrl.read_dma_word(), Some(0x1357_2468));
        for _ in 1..(USER_SECTOR_SIZE / 4) {
            assert!(ctrl.read_dma_word().is_some());
        }
        assert_eq!(ctrl.staged_remaining(), 0);
        assert!(ctrl.finish_data_ncmd_if_drained());
        assert_eq!(ctrl.read_reg(0x08).unwrap(), 0x03);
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
        assert_eq!(ctrl.complete_pending_ncmd(), NcmdStepOutcome::DataStaged);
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
            if s + 1 < SECTORS {
                assert!(!ctrl.finish_data_ncmd_if_drained());
            }
        }
        assert_eq!(ctrl.staged_remaining(), 0);
        assert!(ctrl.finish_data_ncmd_if_drained());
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
        assert_eq!(ctrl.complete_pending_ncmd(), NcmdStepOutcome::DataStaged);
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
            if s + 1 < SECTORS {
                assert!(!ctrl.finish_data_ncmd_if_drained());
            }
        }
        assert_eq!(ctrl.staged_remaining(), 0);
        assert!(ctrl.finish_data_ncmd_if_drained());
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
            assert_eq!(c.complete_pending_ncmd(), NcmdStepOutcome::DataStaged);
            assert!(c.read_dma_word().is_some());
            assert!(c.staged_remaining() > 0);
        };

        // 3a. BREAK (0x07)
        start_300_dvd(&mut ctrl);
        let _ = ctrl.write_reg(0x07, 1).unwrap();
        assert_eq!(ctrl.staged_remaining(), 0);
        assert!(!ctrl.is_awaiting_dma_completion());
        assert_eq!(ctrl.read_dma_word(), None);

        // 3b. Idle HOWTO (0x06)
        start_300_dvd(&mut ctrl);
        let _ = ctrl.write_reg(0x06, 0x80).unwrap();
        assert_eq!(ctrl.staged_remaining(), 0);
        assert!(!ctrl.is_awaiting_dma_completion());
        assert_eq!(ctrl.read_dma_word(), None);

        // 3c. New N-command (NOP 0x00)
        start_300_dvd(&mut ctrl);
        let _ = ctrl.write_reg(0x04, 0x00).unwrap();
        assert_eq!(ctrl.staged_remaining(), 0);
        assert!(!ctrl.is_awaiting_dma_completion());
        assert_eq!(ctrl.read_dma_word(), None);
        assert_eq!(
            ctrl.complete_pending_ncmd(),
            NcmdStepOutcome::Completed { has_error: false }
        );

        // 3d. eject_disc()
        start_300_dvd(&mut ctrl);
        ctrl.eject_disc();
        assert_eq!(ctrl.staged_remaining(), 0);
        assert!(!ctrl.is_awaiting_dma_completion());
        assert_eq!(ctrl.read_dma_word(), None);
    }

    #[test]
    fn scmd_0x06_0x1a_0x36_0x3b_and_bios_region_fallback_work() {
        use crate::bios::{parse_bios_info_from_slice, BiosCompanions};

        // Verify BIOS region fallback on a companion .nvm whose 0x260 slot is zeroed.
        let cases = [
            (*b"0100JC20000117\n\0", b"JJjpnJJ\0\0\0\0\0"),
            (*b"0160AC20020207\n\0", b"AAengAA\0\0\0\0\0"),
            (*b"0200EC20040614\n\0", b"EEengEE\0\0\0\0\0"),
        ];
        for (romver, expected_rp) in cases {
            let mut rom = vec![0u8; 512];
            let entries: [(&[u8], u32); 4] = [
                (b"RESET", 64),
                (b"ROMDIR", 80),
                (b"EXTINFO", 16),
                (b"ROMVER", 16),
            ];
            for (i, &(name, size)) in entries.iter().enumerate() {
                let off = 0x40 + i * 16;
                rom[off..off + name.len()].copy_from_slice(name);
                rom[off + 12..off + 16].copy_from_slice(&size.to_le_bytes());
            }
            rom[0xA0..0xB0].copy_from_slice(&romver);
            let info = parse_bios_info_from_slice(&rom).expect("parse romver");
            let comp = BiosCompanions {
                nvm: Some([0u8; crate::nvm::NVM_SIZE]),
                ..BiosCompanions::default()
            };

            let mut ctrl = CdvdController::new();
            ctrl.configure_for_bios(&info, Some(&comp));

            // 0x36 ReadRegionParams -> 15 bytes: [0x00, region[12], 0x00, 0x00].
            let rp = send_scmd(&mut ctrl, 0x36, &[]);
            assert_eq!(rp.len(), 15);
            assert_eq!(rp[0], 0x00);
            assert_eq!(&rp[1..13], expected_rp);
            assert_eq!(&rp[13..15], &[0x00, 0x00]);

            // 0x1A BootCertify -> 4-byte romname -> 1-byte [0x01].
            let bc = send_scmd(&mut ctrl, 0x1A, &[0x01, 0x60, romver[4], b'C']);
            assert_eq!(bc, vec![0x01]);

            // 0x06 TrayReq & 0x3B TrayReqDragon -> 1-byte [0x00] and drive status update.
            assert_eq!(send_scmd(&mut ctrl, 0x06, &[0x00]), vec![0x00]);
            assert_eq!(ctrl.read_reg(0x0A).unwrap(), drive_stat::SHELL_OPEN);
            assert_eq!(send_scmd(&mut ctrl, 0x3B, &[0x01]), vec![0x00]);
            assert_eq!(ctrl.read_reg(0x0A).unwrap(), drive_stat::STOP);
        }
    }

    #[test]
    fn trace_log_deduplicates_status_polls_and_enforces_cap() {
        let mut ctrl = CdvdController::new();
        assert!(ctrl.trace_log().is_none());
        assert_eq!(
            std::mem::size_of::<Option<Box<CdvdTraceLog>>>(),
            std::mem::size_of::<usize>(),
            "boxed trace log must add only one pointer when disabled"
        );

        ctrl.enable_trace();
        ctrl.set_trace_cycle(100);
        // Repeated identical status reads produce only one StatusTransition entry.
        for _ in 0..10 {
            let _ = ctrl.read_reg(0x0A).unwrap();
            let _ = ctrl.read_reg(0x0F).unwrap();
        }
        assert_eq!(ctrl.trace_log().unwrap().events().len(), 2);

        // S-cmd & N-cmd + DMA3 events are logged chronologically with Display formatting.
        let _ = send_scmd(&mut ctrl, 0x05, &[]);
        ctrl.set_trace_cycle(200);
        let _ = ctrl.write_reg(0x04, 0x00).unwrap();
        assert_eq!(
            ctrl.complete_pending_ncmd(),
            NcmdStepOutcome::Completed { has_error: false }
        );
        ctrl.record_dma3_event(
            250,
            CdvdDma3TraceKind::Arm,
            0x1000,
            0x0001_0010,
            0x4100_0200,
            0,
            0,
            false,
        );

        let log = ctrl.trace_log().unwrap();
        assert_eq!(log.events().len(), 6);
        assert_eq!(log.dropped(), 0);
        let rendered: Vec<String> = log.events().iter().map(ToString::to_string).collect();
        assert!(rendered[2].contains("UpdateStickyFlags"));
        assert!(rendered[3].contains("NCMD 0x00 (NOP)"));
        assert!(rendered[5].contains("DMA3_ARM"));

        // Pushing beyond MAX_CDVD_TRACE_ENTRIES retains the newest ring-tail while counting dropped head entries.
        for i in 0..(MAX_CDVD_TRACE_ENTRIES + 5) {
            ctrl.record_dma3_event(
                1000 + i as u64,
                CdvdDma3TraceKind::Transfer,
                0,
                0,
                0,
                1,
                0,
                true,
            );
        }
        let log = ctrl.trace_log().unwrap();
        assert_eq!(log.events().len(), MAX_CDVD_TRACE_ENTRIES);
        assert_eq!(log.dropped(), 11);
        assert!(matches!(
            log.events().front(),
            Some(CdvdTraceEvent::Dma3 { ee_cycle: 1005, .. })
        ));
        let expected_last_cycle = 1000 + (MAX_CDVD_TRACE_ENTRIES as u64) + 4;
        assert!(matches!(
            log.events().back(),
            Some(CdvdTraceEvent::Dma3 { ee_cycle, .. }) if *ee_cycle == expected_last_cycle
        ));
    }

    #[test]
    fn readkey_encoding_roundtrips_ps2sdk_cdvdman_l8361_formula() {
        for (prefix, serial) in [
            (*b"SLUS", 1u32),
            (*b"SLPS", 20062u32),
            (*b"SLES", 54321u32),
            (*b"SCUS", 97328u32),
        ] {
            let key = encode_disc_readkey_bytes(prefix, serial);
            // Exact decode equations from `ps2sdk` `cdvdman.c` L8361–8365 (`FETCHED`):
            let c0 = (key[3] >> 4) | ((key[4] << 4) & 0x70);
            let c1 = (key[2] >> 5) | ((key[3] << 3) & 0x78);
            let c2 = (key[1] >> 6) | ((key[2] << 2) & 0x7C);
            let c3 = (key[0] >> 7) | ((key[1] << 1) & 0x7E);
            let decoded_num = u32::from(key[0] & 0x7F) << 10
                | u32::from(key[4] >> 3)
                | (u32::from(key[14] >> 3) << 5);
            assert_eq!([c0, c1, c2, c3], prefix);
            assert_eq!(decoded_num, serial);
            assert_eq!(key[14] & 0x07, 0x04);
        }
    }

    #[test]
    fn watched_lsn_range_distinguishes_exact_boot_elf_sector_from_higher_lsn() {
        let mut raw = vec![0u8; 272 * 2048];
        raw[260 * 2048] = 0x7F; // SLUS_000.01;1 at LSN 260
        raw[261 * 2048] = b'B'; // SYSTEM.CNF;1 at LSN 261
        let img = IsoImage::from_reader(Cursor::new(raw)).expect("iso");
        let mut ctrl = CdvdController::new();
        ctrl.attach_disc(Box::new(img));
        ctrl.watch_lsn_range(260, 1);
        assert!(!ctrl.watched_lsn_hit());

        // Read SYSTEM.CNF at LSN 261 (higher than watched LSN 260): current_lsn becomes 262,
        // but watched_lsn_hit MUST remain false (fixing the H-CDVD-08 SLUS_000.01 false-positive).
        for &b in &261u32.to_le_bytes() {
            ctrl.write_reg(0x05, b).unwrap();
        }
        for &b in &1u32.to_le_bytes() {
            ctrl.write_reg(0x05, b).unwrap();
        }
        ctrl.write_reg(0x05, 0).unwrap();
        ctrl.write_reg(0x05, 0).unwrap();
        ctrl.write_reg(0x05, 0).unwrap();
        let _ = ctrl.write_reg(0x04, 0x06).unwrap();
        assert_eq!(ctrl.complete_pending_ncmd(), NcmdStepOutcome::DataStaged);
        assert_eq!(ctrl.current_lsn(), 262);
        assert!(
            !ctrl.watched_lsn_hit(),
            "reading LSN 261 must NOT trigger watchpoint [260..261)"
        );

        // Now read LSN 260 itself -> watched_lsn_hit MUST flip true.
        for &b in &260u32.to_le_bytes() {
            ctrl.write_reg(0x05, b).unwrap();
        }
        for &b in &1u32.to_le_bytes() {
            ctrl.write_reg(0x05, b).unwrap();
        }
        ctrl.write_reg(0x05, 0).unwrap();
        ctrl.write_reg(0x05, 0).unwrap();
        ctrl.write_reg(0x05, 0).unwrap();
        let _ = ctrl.write_reg(0x04, 0x06).unwrap();
        assert_eq!(ctrl.complete_pending_ncmd(), NcmdStepOutcome::DataStaged);
        assert!(ctrl.watched_lsn_hit());
    }

    #[test]
    fn readkey_encodes_mounted_disc_system_cnf_serial_and_falls_back_when_absent() {
        use crate::iso9660::build_iso9660_level1_image;

        let decode_ctrl_key = |ctrl: &mut CdvdController| -> ([u8; 4], u32, u8) {
            for &b in &[0x00u8, 0x00, 0x00, 0x4B, 0x00, 0x00, 0x00] {
                ctrl.write_reg(0x05, b).unwrap();
            }
            let _ = ctrl.write_reg(0x04, 0x0C).unwrap(); // N-cmd ReadKey
            assert_eq!(
                ctrl.complete_pending_ncmd(),
                NcmdStepOutcome::Completed { has_error: false }
            );
            assert_eq!(ctrl.read_reg(0x38).unwrap(), 0x05);
            let k0 = ctrl.read_reg(0x20).unwrap();
            let k1 = ctrl.read_reg(0x21).unwrap();
            let k2 = ctrl.read_reg(0x22).unwrap();
            let k3 = ctrl.read_reg(0x23).unwrap();
            let k4 = ctrl.read_reg(0x24).unwrap();
            let k14 = ctrl.read_reg(0x34).unwrap();
            let c0 = (k3 >> 4) | ((k4 << 4) & 0x70);
            let c1 = (k2 >> 5) | ((k3 << 3) & 0x78);
            let c2 = (k1 >> 6) | ((k2 << 2) & 0x7C);
            let c3 = (k0 >> 7) | ((k1 << 1) & 0x7E);
            let num = u32::from(k0 & 0x7F) << 10 | u32::from(k4 >> 3) | (u32::from(k14 >> 3) << 5);
            ([c0, c1, c2, c3], num, k14)
        };

        let cases: &[(&str, BiosRegion, [u8; 4], u32)] = &[
            ("SLUS_217.82;1", BiosRegion::America, *b"SLUS", 21782),
            ("SLPM_669.78;1", BiosRegion::Japan, *b"SLPM", 66978),
            ("SLES_554.74;1", BiosRegion::Europe, *b"SLES", 55474),
            ("TEST.ELF;1", BiosRegion::America, *b"SLUS", 1),
            ("TEST.ELF;1", BiosRegion::Japan, *b"SLPS", 1),
            ("TEST.ELF;1", BiosRegion::Europe, *b"SLES", 1),
        ];

        for &(boot_file, region, expected_prefix, expected_num) in cases {
            let cnf = format!("BOOT2 = cdrom0:\\{boot_file}\r\nVER = 1.00\r\nVMODE = NTSC\r\n");
            let elf_stub = b"\x7FELFdummy";
            let iso_bytes = build_iso9660_level1_image(
                "TESTVOL",
                &[
                    ("SYSTEM.CNF;1", cnf.as_bytes()),
                    (boot_file, elf_stub.as_slice()),
                ],
                272,
            )
            .expect("synthetic iso");
            let img = IsoImage::from_reader(Cursor::new(iso_bytes)).expect("iso");
            let mut ctrl = CdvdController::new();
            ctrl.nvm.bios_region = region;
            ctrl.attach_disc(Box::new(img));

            let (prefix, num, k14) = decode_ctrl_key(&mut ctrl);
            assert_eq!(prefix, expected_prefix, "prefix mismatch for {boot_file}");
            assert_eq!(num, expected_num, "serial mismatch for {boot_file}");
            assert_eq!(k14 & 0x07, 0x04);

            // Eject clears `disc_serial`, so a subsequent raw disc falls back cleanly.
            ctrl.eject_disc();
            let raw_img = IsoImage::from_reader(Cursor::new(vec![0u8; 272 * 2048])).expect("raw");
            ctrl.attach_disc(Box::new(raw_img));
            let (fb_prefix, fb_num, _) = decode_ctrl_key(&mut ctrl);
            assert_eq!(fb_prefix, default_region_serial_prefix(region));
            assert_eq!(fb_num, 1);
        }
    }

    #[test]
    fn cdvd_dec_transform_matches_ps2sdk_syncdec_inverse_and_individual_bits() {
        let all_bytes: Vec<u8> = (0u8..=255).collect();
        let key4 = 0xB5u8;

        // DEC = 0x00 and DEC = 0x50 (enable bits 0/1 clear): exact passthrough.
        for &ctrl in &[0x00u8, 0x50u8, 0x01u8] {
            let mut buf = all_bytes.clone();
            apply_cdvd_dec_in_place(&mut buf, ctrl, key4);
            assert_eq!(buf, all_bytes, "DEC=0x{ctrl:02X} must be identity");
        }

        // Individual bit 1 (enable_xor only: DEC = 0x02 / 0x52).
        for &ctrl in &[0x02u8, 0x52u8] {
            let mut buf = all_bytes.clone();
            apply_cdvd_dec_in_place(&mut buf, ctrl, key4);
            for (orig, &out) in all_bytes.iter().zip(buf.iter()) {
                assert_eq!(out, orig ^ key4);
            }
        }

        // Individual bit 0 (enable_shift only: DEC = 0x31 -> rotate_right(3)).
        {
            let mut buf = all_bytes.clone();
            apply_cdvd_dec_in_place(&mut buf, 0x31, key4);
            for (orig, &out) in all_bytes.iter().zip(buf.iter()) {
                assert_eq!(out, orig.rotate_right(3));
            }
        }

        // Combined DEC = 0x53 (enable_xor=1, enable_shift=1, shift=5): exact inverse of ps2sdk
        // `cdvdman_syncdec` (`out.rotate_left(shift) ^ key4 == orig`) across all 256 byte values.
        for shift in 0u8..=7 {
            let ctrl = (shift << 4) | 0x03;
            let mut buf = all_bytes.clone();
            apply_cdvd_dec_in_place(&mut buf, ctrl, key4);
            for (&orig, &out) in all_bytes.iter().zip(buf.iter()) {
                assert_eq!(out, (orig ^ key4).rotate_right(u32::from(shift)));
                let recovered = out.rotate_left(u32::from(shift)) ^ key4;
                assert_eq!(
                    recovered, orig,
                    "syncdec roundtrip failed for shift={shift}"
                );
            }
        }
    }

    #[test]
    fn cdvd_dec_controller_read_passthrough_0x53_and_reset_on_zero_or_eject() {
        let mut raw_img = vec![0u8; 32 * USER_SECTOR_SIZE];
        let key4 = encode_disc_readkey_bytes(*b"SLUS", 21782)[4];
        // Pre-encrypt sector 0 with inverse of DEC=0x53 (`plain.rotate_left(5) ^ key4`).
        let mut expected_plain = vec![0u8; USER_SECTOR_SIZE];
        for (i, slot) in expected_plain.iter_mut().enumerate() {
            let plain = ((i * 37 + 11) & 0xFF) as u8;
            *slot = plain;
            raw_img[i] = plain.rotate_left(5) ^ key4;
        }
        let expected_raw = raw_img[..USER_SECTOR_SIZE].to_vec();

        let issue_read_cd_lsn0 = |ctrl: &mut CdvdController| -> Vec<u8> {
            for &b in &0u32.to_le_bytes() {
                ctrl.write_reg(0x05, b).unwrap();
            }
            for &b in &1u32.to_le_bytes() {
                ctrl.write_reg(0x05, b).unwrap();
            }
            ctrl.write_reg(0x05, 0).unwrap();
            ctrl.write_reg(0x05, 0).unwrap();
            ctrl.write_reg(0x05, 0).unwrap(); // 2048 B user sector
            let _ = ctrl.write_reg(0x04, 0x06).unwrap();
            assert_eq!(ctrl.complete_pending_ncmd(), NcmdStepOutcome::DataStaged);
            ctrl.staged_sector_bytes().to_vec()
        };

        let mut ctrl = CdvdController::new();
        ctrl.nvm.bios_region = BiosRegion::America;
        let img = IsoImage::from_reader(Cursor::new(raw_img.clone())).expect("iso");
        ctrl.attach_disc(Box::new(img));
        ctrl.disc_serial = Some((*b"SLUS", 21782));

        // Populate key_bytes[4] via N-cmd ReadKey.
        for &b in &[0x00u8, 0x00, 0x00, 0x4B, 0x00, 0x00, 0x00] {
            ctrl.write_reg(0x05, b).unwrap();
        }
        let _ = ctrl.write_reg(0x04, 0x0C).unwrap();
        assert_eq!(
            ctrl.complete_pending_ncmd(),
            NcmdStepOutcome::Completed { has_error: false }
        );
        assert_eq!(ctrl.read_reg(0x24).unwrap(), key4);

        // 1. DEC = 0x00 -> exact raw passthrough.
        assert_eq!(issue_read_cd_lsn0(&mut ctrl), expected_raw);

        // 2. DEC = 0x53 -> decrypted back to exact plaintext.
        let _ = ctrl.write_reg(0x3A, 0x53).unwrap();
        assert_eq!(ctrl.read_reg(0x3A).unwrap(), 0x53);
        assert_eq!(issue_read_cd_lsn0(&mut ctrl), expected_plain);

        // 3. Reset via DEC = 0x00 -> back to raw passthrough.
        let _ = ctrl.write_reg(0x3A, 0x00).unwrap();
        assert_eq!(issue_read_cd_lsn0(&mut ctrl), expected_raw);

        // 4. Enable DEC = 0x53 then eject disc -> DEC & key state reset cleanly.
        let _ = ctrl.write_reg(0x3A, 0x53).unwrap();
        ctrl.eject_disc();
        assert_eq!(ctrl.read_reg(0x3A).unwrap(), 0x00);
        assert_eq!(ctrl.read_reg(0x38).unwrap(), 0x00);
        assert_eq!(ctrl.read_reg(0x24).unwrap(), 0x00);

        let img2 = IsoImage::from_reader(Cursor::new(raw_img)).expect("iso2");
        ctrl.attach_disc(Box::new(img2));
        assert_eq!(issue_read_cd_lsn0(&mut ctrl), expected_raw);
    }

    #[test]
    fn cdvd_reg_013_read_returns_zero_and_write_fails_fast() {
        let mut ctrl = CdvdController::new();
        assert_eq!(ctrl.read_reg(0x13).unwrap(), 0);
        assert!(matches!(
            ctrl.write_reg(0x13, 0x05),
            Err(CdvdError::UnimplementedRegister {
                offset: 0x13,
                is_write: true,
                value: 0x05,
            })
        ));
    }
}

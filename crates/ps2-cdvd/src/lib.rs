//! PlayStation 2 CDVD controller, multi-BIOS `ROMVER`/NVM manager, and disc media reader.
//!
//! Clean-room, platform-independent implementation with `#![forbid(unsafe_code)]` and zero
//! third-party compression dependencies in Phase 3a Step 1.
//!
//! Primary clean-room sources referenced (`FETCHED`):
//! - `ps2tek` (`local/ps2tek/index.html`, `#cdvd`, `#biosfilestructure`)
//! - `ps2sdk` (`AFL-2.0`, `common/include/dev5_mmio_hwport.h`, `common/include/iop_regs.h`,
//!   `common/include/libcdvd-common.h`, `iop/cdvd/cdvdman/src/cdvdman.c`,
//!   `ee/kernel/include/osd_config.h`, `ee/kernel/src/osd_config.c`,
//!   `iop/fs/romdrv/src/romdrv.c`, `iop/fs/adddrv/src/adddrv.c`,
//!   `iop/fs/addrom2/src/addrom2.c`, `iop/fs/eromdrv/src/eromdrv.c`)
//! - `Play!` (`BSD-2-Clause`, `Source/OpticalMedia.cpp`, `Source/DiskUtils.cpp`,
//!   `Source/ISO9660/ISO9660.cpp`, `Source/iop/Iop_Cdvdman.cpp`)

#![forbid(unsafe_code)]

pub mod bios;
#[cfg(feature = "chd")]
pub mod chd;
pub mod controller;
#[cfg(feature = "cso")]
pub mod cso;
pub mod cue;
pub mod disc;
pub mod iso9660;
pub mod nvm;
pub mod rtc;

pub use bios::{
    discover_bios_companions, find_romdir_file, load_bios_companions, parse_bios_info,
    parse_bios_info_from_slice, BiosCompanionPaths, BiosCompanions, BiosGeneration, BiosInfo,
    BiosRegion, RomDirEntry, VideoMode, BIOS_ROM_SIZE,
};
#[cfg(feature = "chd")]
pub use chd::ChdImage;
pub use controller::{
    CdvdController, CdvdDma3TraceKind, CdvdTraceEvent, CdvdTraceLog, CdvdWriteEffect,
    NcmdStepOutcome, MAX_CDVD_TRACE_ENTRIES,
};
#[cfg(feature = "cso")]
pub use cso::{CsoCompression, CsoImage};
pub use cue::{BinCueImage, CueSheet, CueTrack, CueTrackMode};
pub use disc::{open_disc_image, CachedDiscImage, DiscImage, DiscType, IsoImage};
pub use iso9660::{
    build_iso9660_level1_image, crc32_ieee, crc32_ieee_update, extract_serial_from_boot_path,
    find_file, inspect_disc_boot_metadata, parse_elf32_entry_pc, parse_pvd, parse_system_cnf,
    read_file, DiscBootMetadata, Iso9660Entry, Iso9660Volume, SystemCnf, MAX_BOOT_ELF_CRC_BYTES,
    MAX_SYSTEM_CNF_BYTES, MIN_SYNTHETIC_ISO_SECTORS,
};
pub use nvm::{NvmLayout, NvmState, CONFIG_BLOCK_SIZE, NVM_SIZE};
pub use rtc::{FixedRtcClock, RtcClock, RtcTime};

use thiserror::Error;

/// Error type for all `ps2-cdvd` parsing, media, and register operations.
#[derive(Debug, Error)]
pub enum CdvdError {
    /// BIOS image did not match the expected 4 MiB ROM size.
    #[error("BIOS image must be exactly 4 MiB ({BIOS_ROM_SIZE} bytes), got {actual} bytes")]
    InvalidBiosSize { actual: usize },

    /// `ROMDIR` table (`RESET\0\0\0\0\0`) was not found in the BIOS image.
    #[error("ROMDIR signature ('RESET') not found in BIOS image")]
    RomDirNotFound,

    /// `ROMVER` entry was not present in the BIOS `ROMDIR` table.
    #[error("ROMVER entry not found in BIOS ROMDIR")]
    RomVerNotFound,

    /// `ROMVER` contents failed structural validation.
    #[error("invalid ROMVER payload in BIOS image")]
    InvalidRomVer,

    /// Companion file (`.mec` or `.nvm`) had an unexpected byte length.
    #[error("invalid {kind} companion file size: expected {expected} bytes, got {actual} bytes")]
    InvalidCompanionSize {
        kind: &'static str,
        actual: usize,
        expected: usize,
    },

    /// Companion ROM file (`.rom1`/`.rom2`/`.erom`) exceeded the maximum allowed mapping window.
    #[error("{kind} companion ROM too large: {actual} bytes exceeds max {max} bytes")]
    CompanionTooLarge {
        kind: &'static str,
        actual: usize,
        max: usize,
    },

    /// Requested logical sector number is outside the disc image bounds.
    #[error("sector LSN {lsn} out of range (disc has {count} sectors)")]
    SectorOutOfRange { lsn: u32, count: u32 },

    /// Caller-provided output buffer is smaller than the requested sector length.
    #[error("sector buffer too small: got {actual} bytes, need at least {required} bytes")]
    BufferTooSmall { actual: usize, required: usize },

    /// `.cue` sheet parsing failed on a specific line.
    #[error("invalid CUE sheet at line {line}: {reason}")]
    InvalidCueSheet { line: usize, reason: &'static str },

    /// ISO9660 volume or directory structure failed validation.
    #[error("invalid ISO9660 filesystem: {0}")]
    InvalidIso9660(&'static str),

    /// Requested file path was not found in the ISO9660 volume.
    #[error("ISO9660 file not found: {0}")]
    FileNotFound(String),

    /// Invalid RTC BCD or calendar field passed to `WriteRTC`.
    #[error("invalid RTC timestamp payload")]
    InvalidRtcTime,

    /// Access to an undocumented or unimplemented CDVD register offset (`0x1F40_2000 + offset`).
    #[error(
        "unimplemented CDVD register offset 0x{offset:02X} (is_write={is_write}, value=0x{value:02X})"
    )]
    UnimplementedRegister {
        offset: u8,
        is_write: bool,
        value: u8,
    },

    /// Compressed disc image (`.cso`, `.zso`, or `.chd`) failed header/codec validation.
    #[error("invalid {format} disc image: {reason}")]
    InvalidCompressedImage {
        format: &'static str,
        reason: String,
    },

    /// Disc image requires an optional compression codec feature that was disabled at compile time.
    #[error("disc format '{format}' requires Cargo feature '{feature}' on ps2-cdvd")]
    UnsupportedCodec {
        format: &'static str,
        feature: &'static str,
    },

    /// Underlying filesystem or stream I/O error.
    #[error("CDVD I/O error: {0}")]
    Io(#[from] std::io::Error),
}

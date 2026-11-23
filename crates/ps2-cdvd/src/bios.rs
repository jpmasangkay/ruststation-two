//! Multi-BIOS `ROMDIR` / `ROMVER` parser and case-insensitive companion file discovery.
//!
//! Primary clean-room sources (`FETCHED`):
//! - `ps2tek` (`local/ps2tek/index.html` L4585–4615, `#biosfilestructure`):
//!   `ROMDIR` starts at the `"RESET\0\0\0\0\0"` 16-byte entry, with all embedded files aligned to
//!   16-byte boundaries (`(size + 15) & !15`), and `"ROMVER"` contains a 16-byte ASCII descriptor
//!   (`VVVVRCYYYYMMDD\n`).
//! - `ps2sdk` (`AFL-2.0`, `iop/fs/romdrv/src/romdrv.c`, `iop/fs/romdrv/include/romdrv.h`,
//!   `ee/kernel/src/rom0_info.c`): confirms 16-byte `RomDirEntry` layout (`char name[10]`,
//!   `u16 ExtInfoEntrySize`, `u32 size`) and `ROMVER` 14-byte prefix interpretation.

use std::fs;
use std::path::{Path, PathBuf};

use crate::nvm::NVM_SIZE;
use crate::CdvdError;

/// Standard PlayStation 2 `rom0:` System BIOS size (`4 MiB`).
pub const BIOS_ROM_SIZE: usize = 4 * 1024 * 1024;

/// Maximum byte offset scanned for the `ROMDIR` `"RESET\0\0\0\0\0"` header (`256 KiB`,
/// matching `ps2sdk` `romdrv.c` `0xBFC0_0000..0xBFC4_0000` scan window).
pub const MAX_ROMDIR_SCAN_BYTES: usize = 256 * 1024;

/// Maximum number of 16-byte `ROMDIR` entries traversed before aborting.
pub const MAX_ROMDIR_ENTRIES: usize = 1024;

/// Expected size of a `.mec` Mechacon version companion file (`4` bytes).
pub const MEC_FILE_SIZE: usize = 4;

/// Maximum accepted size of an optional companion ROM image (`.rom1`, `.rom2`, `.erom`).
pub const MAX_COMPANION_ROM_SIZE: usize = 4 * 1024 * 1024;

/// Maximum directory entries inspected when scanning for case-insensitive BIOS companions.
pub const MAX_DIR_SCAN_ENTRIES: usize = 4096;

/// Physical mapping base of `rom1:` (`ps2sdk` `iop/fs/adddrv/src/adddrv.c`, `FETCHED`).
pub const ROM1_PHYS_BASE: u32 = 0x1E00_0000;

/// Physical mapping base of `rom2:` (`ps2sdk` `iop/fs/addrom2/src/addrom2.c`, `FETCHED`).
pub const ROM2_PHYS_BASE: u32 = 0x1E40_0000;

/// Early 256 KiB `rom1:` `erom:` offset (`SEARCH-ONLY` / `H-CDVD-04`).
pub const EROM_EARLY_PHYS_BASE: u32 = 0x1E04_0000;

/// DVD Player 3.11+ `erom:` offset (`ps2sdk` `iop/fs/eromdrv/src/eromdrv.c` L138, `FETCHED`).
pub const EROM_LATE_PHYS_BASE: u32 = 0x1E08_0000;

/// Console region parsed from `ROMVER[4]`.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum BiosRegion {
    /// `'J'` — Japan (`NTSC-J`).
    Japan,
    /// `'A'` — North America (`NTSC-U`).
    America,
    /// `'E'` — Europe / Oceania (`PAL`).
    Europe,
    /// `'C'` — Mainland China (`NTSC-C`).
    China,
    /// `'H'` — Asia (`NTSC-J` / Hong Kong).
    Asia,
    /// `'T'` or `'X'` — Development / Test / TOOL unit.
    Tool,
    /// Unrecognized region identifier byte.
    Unknown(u8),
}

impl BiosRegion {
    /// Parse region code byte from `ROMVER[4]`.
    #[inline]
    pub const fn from_byte(b: u8) -> Self {
        match b {
            b'J' | b'j' => Self::Japan,
            b'A' | b'a' => Self::America,
            b'E' | b'e' => Self::Europe,
            b'C' | b'c' => Self::China,
            b'H' | b'h' => Self::Asia,
            b'T' | b't' | b'X' | b'x' => Self::Tool,
            other => Self::Unknown(other),
        }
    }

    /// Default broadcast video timing standard for this region.
    #[inline]
    pub const fn video_mode(self) -> VideoMode {
        match self {
            Self::Europe => VideoMode::Pal,
            _ => VideoMode::Ntsc,
        }
    }

    /// Default `OSD_LANGUAGES` index (`ps2sdk` `ee/kernel/include/osd_config.h`, `FETCHED`).
    /// `0` = Japanese, `1` = English.
    #[inline]
    pub const fn default_osd_language(self) -> u8 {
        match self {
            Self::Japan => 0,
            _ => 1,
        }
    }

    /// Default signed timezone offset in minutes from GMT (`osd_config.c`, `FETCHED`).
    #[inline]
    pub const fn default_timezone_minutes(self) -> i16 {
        match self {
            Self::Japan | Self::Tool => 540, // JST (UTC+9)
            Self::America => -300,           // EST (UTC-5)
            Self::Europe => 0,               // UTC
            Self::China | Self::Asia => 480, // CST (UTC+8)
            Self::Unknown(_) => 0,
        }
    }

    /// Region byte encoded in synthesized Mechacon version byte 0 (`H-CDVD-01`, `GUESS`).
    #[inline]
    pub const fn mechacon_region_byte(self) -> u8 {
        match self {
            Self::Japan | Self::Asia => 0x00,
            Self::America => 0x01,
            Self::Europe => 0x02,
            Self::China => 0x04,
            Self::Tool | Self::Unknown(_) => 0x00,
        }
    }

    /// Short uppercase ASCII region tag for diagnostics.
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Japan => "Japan (NTSC-J)",
            Self::America => "Americas (NTSC-U)",
            Self::Europe => "Europe (PAL)",
            Self::China => "China (NTSC-C)",
            Self::Asia => "Asia (NTSC-J)",
            Self::Tool => "TOOL/Test",
            Self::Unknown(_) => "Unknown",
        }
    }
}

/// Television timing standard derived from `ROMVER`.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum VideoMode {
    /// `59.94 Hz` NTSC.
    Ntsc,
    /// `50.00 Hz` PAL.
    Pal,
}

impl VideoMode {
    /// Human-readable label.
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Ntsc => "NTSC (59.94 Hz)",
            Self::Pal => "PAL (50.00 Hz)",
        }
    }
}

/// Hardware/firmware generation derived from `ROMVER` BCD version.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum BiosGeneration {
    /// Early Japanese protokernel (`ROMVER < 0120`, e.g., `SCPH-10000`/`15000`;
    /// `ConfigParam.version == 0`, no `Config2Param`, early DSP Mechacon).
    ProtoKernel,
    /// Fat DSP Mechacon (`0120 <= ROMVER < 0190`, e.g., `SCPH-3000x`/`39001`;
    /// OSD2 `ConfigParam.version == 1`, `rom1:` DVD Player).
    FatDsp,
    /// Late Fat / Slim Dragon Mechacon (`ROMVER >= 0190`, e.g., `SCPH-5000x`/`70004`/`70012`;
    /// OSD2 extended `ConfigParam.version == 2`, Dragon Mechacon, `rom1:` + `erom:`).
    SlimDragon,
}

impl BiosGeneration {
    /// Classify a 4-digit BCD BIOS version (`0x0100`, `0x0160`, `0x0200`, etc.).
    #[inline]
    pub const fn from_version_bcd(version_bcd: u16) -> Self {
        if version_bcd < 0x0120 {
            Self::ProtoKernel
        } else if version_bcd < 0x0190 {
            Self::FatDsp
        } else {
            Self::SlimDragon
        }
    }

    /// Human-readable generation label.
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::ProtoKernel => "ProtoKernel (Early DSP Mechacon, OSD v0)",
            Self::FatDsp => "Fat (DSP Mechacon, OSD2 v1)",
            Self::SlimDragon => "Slim/Late (Dragon Mechacon, OSD2 v2)",
        }
    }
}

/// Parsed 16-byte `ROMDIR` entry plus its byte offset within the ROM image.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct RomDirEntry {
    /// NUL-padded ASCII entry name (up to 10 bytes).
    pub name: [u8; 10],
    /// Size of the corresponding `EXTINFO` metadata record in bytes.
    pub ext_info_size: u16,
    /// Payload size of the embedded file in bytes.
    pub file_size: u32,
    /// Starting byte offset of the file payload within the ROM image.
    pub offset: usize,
}

/// Parsed metadata from a PlayStation 2 `rom0:ROMVER` entry.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BiosInfo {
    /// Raw 16-byte `ROMVER` payload from the BIOS image.
    pub romver_raw: [u8; 16],
    /// 4-digit BCD version (`"0160"` -> `0x0160`).
    pub version_bcd: u16,
    /// Major version number (`"0160"` -> `1`).
    pub version_major: u8,
    /// Minor version number (`"0160"` -> `60`).
    pub version_minor: u8,
    /// Console region (`ROMVER[4]`).
    pub region: BiosRegion,
    /// Console type byte (`ROMVER[5]`: `'C'` retail CEX, `'D'` debug DEX, `'Z'` arcade, etc.).
    pub console_type: u8,
    /// ASCII `YYYYMMDD` build date (`ROMVER[6..14]`).
    pub build_date: [u8; 8],
    /// Default video standard (`NTSC` or `PAL`).
    pub video_mode: VideoMode,
    /// Hardware/OSD generation inferred from `version_bcd`.
    pub generation: BiosGeneration,
}

impl BiosInfo {
    /// Return a clean printable ASCII view of `ROMVER` (stripping trailing `\n` / `\0`).
    pub fn romver_str(&self) -> String {
        let trimmed_len = self
            .romver_raw
            .iter()
            .rposition(|&b| b != 0 && b != b'\n' && b != b'\r')
            .map_or(0, |idx| idx + 1);
        String::from_utf8_lossy(&self.romver_raw[..trimmed_len]).into_owned()
    }

    /// Return a printable `YYYY-MM-DD` date string.
    pub fn build_date_str(&self) -> String {
        let s = String::from_utf8_lossy(&self.build_date);
        if s.len() == 8 && s.bytes().all(|b| b.is_ascii_digit()) {
            format!("{}-{}-{}", &s[0..4], &s[4..6], &s[6..8])
        } else {
            s.into_owned()
        }
    }

    /// Derive a clean-room default model name string (up to 15 ASCII chars) for `sceCdRM`.
    pub fn default_model_name(&self) -> &'static str {
        match (self.generation, self.region) {
            (BiosGeneration::ProtoKernel, BiosRegion::Japan) => "SCPH-10000",
            (BiosGeneration::ProtoKernel, _) => "SCPH-10000",
            (BiosGeneration::FatDsp, BiosRegion::Japan) => "SCPH-39000",
            (BiosGeneration::FatDsp, BiosRegion::America) => "SCPH-39001",
            (BiosGeneration::FatDsp, BiosRegion::Europe) => "SCPH-39004",
            (BiosGeneration::FatDsp, _) => "SCPH-39000",
            (BiosGeneration::SlimDragon, BiosRegion::Japan) => "SCPH-70000",
            (BiosGeneration::SlimDragon, BiosRegion::America) => "SCPH-70012",
            (BiosGeneration::SlimDragon, BiosRegion::Europe) => "SCPH-70004",
            (BiosGeneration::SlimDragon, BiosRegion::China) => "SCPH-50009",
            (BiosGeneration::SlimDragon, _) => "SCPH-70000",
        }
    }
}

/// Locate a named entry inside a PlayStation 2 `ROMDIR` image (`rom0:`, `rom1:`, `rom2:`).
pub fn find_romdir_file(rom: &[u8], target_name: &str) -> Result<RomDirEntry, CdvdError> {
    const RESET_MAGIC: &[u8; 10] = b"RESET\0\0\0\0\0";

    if rom.len() < 16 {
        return Err(CdvdError::RomDirNotFound);
    }
    let scan_limit = rom.len().min(MAX_ROMDIR_SCAN_BYTES);
    let mut romdir_pos: Option<usize> = None;
    let mut off = 0usize;
    while off + 16 <= scan_limit {
        if &rom[off..off + 10] == RESET_MAGIC {
            romdir_pos = Some(off);
            break;
        }
        off += 16;
    }

    let start = romdir_pos.ok_or(CdvdError::RomDirNotFound)?;
    let target_bytes = target_name.as_bytes();
    if target_bytes.len() > 10 {
        return Err(CdvdError::RomVerNotFound);
    }
    let mut padded_target = [0u8; 10];
    padded_target[..target_bytes.len()].copy_from_slice(target_bytes);

    let mut file_offset = 0usize;
    for idx in 0..MAX_ROMDIR_ENTRIES {
        let entry_off = start + idx * 16;
        if entry_off + 16 > rom.len() {
            break;
        }
        let mut name = [0u8; 10];
        name.copy_from_slice(&rom[entry_off..entry_off + 10]);
        if name[0] == 0 {
            break;
        }
        let ext_info_size = u16::from_le_bytes([rom[entry_off + 10], rom[entry_off + 11]]);
        let file_size = u32::from_le_bytes([
            rom[entry_off + 12],
            rom[entry_off + 13],
            rom[entry_off + 14],
            rom[entry_off + 15],
        ]);
        if name == padded_target {
            let end = file_offset
                .checked_add(file_size as usize)
                .ok_or(CdvdError::InvalidRomVer)?;
            if end > rom.len() {
                return Err(CdvdError::InvalidRomVer);
            }
            return Ok(RomDirEntry {
                name,
                ext_info_size,
                file_size,
                offset: file_offset,
            });
        }
        let aligned = (file_size as usize)
            .checked_add(15)
            .map(|v| v & !15)
            .ok_or(CdvdError::InvalidRomVer)?;
        file_offset = file_offset
            .checked_add(aligned)
            .ok_or(CdvdError::InvalidRomVer)?;
    }

    Err(CdvdError::RomVerNotFound)
}

/// Parse `ROMVER` metadata from an arbitrary ROM slice (used both for full 4 MiB BIOS images
/// and compact synthetic ROM images in unit tests).
pub fn parse_bios_info_from_slice(rom: &[u8]) -> Result<BiosInfo, CdvdError> {
    let entry = find_romdir_file(rom, "ROMVER")?;
    if entry.file_size < 14 || entry.offset + 14 > rom.len() {
        return Err(CdvdError::InvalidRomVer);
    }

    let mut romver_raw = [0u8; 16];
    let copy_len = (entry.file_size as usize)
        .min(16)
        .min(rom.len() - entry.offset);
    romver_raw[..copy_len].copy_from_slice(&rom[entry.offset..entry.offset + copy_len]);

    let mut digits = [0u8; 4];
    for (i, slot) in digits.iter_mut().enumerate() {
        let b = romver_raw[i];
        if !b.is_ascii_digit() {
            return Err(CdvdError::InvalidRomVer);
        }
        *slot = b - b'0';
    }

    let version_bcd = (u16::from(digits[0]) << 12)
        | (u16::from(digits[1]) << 8)
        | (u16::from(digits[2]) << 4)
        | u16::from(digits[3]);
    let version_major = digits[0] * 10 + digits[1];
    let version_minor = digits[2] * 10 + digits[3];
    let region = BiosRegion::from_byte(romver_raw[4]);
    let console_type = romver_raw[5];
    let mut build_date = [0u8; 8];
    build_date.copy_from_slice(&romver_raw[6..14]);

    let video_mode = region.video_mode();
    let generation = BiosGeneration::from_version_bcd(version_bcd);

    Ok(BiosInfo {
        romver_raw,
        version_bcd,
        version_major,
        version_minor,
        region,
        console_type,
        build_date,
        video_mode,
        generation,
    })
}

/// Parse `ROMVER` metadata from a full 4 MiB PS2 BIOS image.
pub fn parse_bios_info(rom: &[u8]) -> Result<BiosInfo, CdvdError> {
    if rom.len() != BIOS_ROM_SIZE {
        return Err(CdvdError::InvalidBiosSize { actual: rom.len() });
    }
    parse_bios_info_from_slice(rom)
}

/// Discovered optional companion file paths adjacent to a BIOS `.bin` image.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct BiosCompanionPaths {
    pub mec: Option<PathBuf>,
    pub nvm: Option<PathBuf>,
    pub rom1: Option<PathBuf>,
    pub rom2: Option<PathBuf>,
    pub erom: Option<PathBuf>,
}

/// Loaded optional companion file payloads adjacent to a BIOS `.bin` image.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct BiosCompanions {
    pub mec: Option<[u8; MEC_FILE_SIZE]>,
    pub nvm: Option<[u8; NVM_SIZE]>,
    pub rom1: Option<Box<[u8]>>,
    pub rom2: Option<Box<[u8]>>,
    pub erom: Option<Box<[u8]>>,
    pub paths: BiosCompanionPaths,
}

impl BiosCompanions {
    /// Compute the physical base address of `erom:` (`H-CDVD-04`).
    ///
    /// `ps2sdk` `eromdrv.c` L138 (`FETCHED`) probes `0x1E08_0000` for DVD Player 3.11+ (512 KiB
    /// `rom1`), whereas earlier 256 KiB `rom1` models map `erom:` immediately after `rom1` at
    /// `0x1E04_0000`.
    pub fn erom_phys_base(&self, bios_info: Option<&BiosInfo>) -> u32 {
        if let Some(ref rom1) = self.rom1 {
            if rom1.len() <= 0x4_0000 {
                EROM_EARLY_PHYS_BASE
            } else {
                let aligned = (rom1.len() as u32 + 0xFFFF) & !0xFFFF;
                ROM1_PHYS_BASE.saturating_add(aligned)
            }
        } else if matches!(
            bios_info.map(|b| b.generation),
            Some(BiosGeneration::SlimDragon)
        ) {
            EROM_LATE_PHYS_BASE
        } else {
            EROM_EARLY_PHYS_BASE
        }
    }
}

/// Scan the directory containing `bios_path` for optional `.mec`, `.nvm`, `.rom1`, `.rom2`, and
/// `.erom` companion files using **case-insensitive** matching on both file stem and extension.
///
/// Works identically across Windows, Linux, and macOS regardless of `.bin`/`.BIN`/`.NVM`/`.ROM1`
/// casing.
pub fn discover_bios_companions(bios_path: &Path) -> BiosCompanionPaths {
    let mut found = BiosCompanionPaths::default();
    let Some(parent) = bios_path.parent() else {
        return found;
    };
    let parent_dir = if parent.as_os_str().is_empty() {
        Path::new(".")
    } else {
        parent
    };
    let Some(stem) = bios_path.file_stem().and_then(|s| s.to_str()) else {
        return found;
    };

    let Ok(read_dir) = fs::read_dir(parent_dir) else {
        return found;
    };

    // Collect and sort entries by filename for deterministic selection on case-sensitive filesystems.
    let mut candidates: Vec<PathBuf> = Vec::new();
    for entry in read_dir.take(MAX_DIR_SCAN_ENTRIES).flatten() {
        let path = entry.path();
        if path.is_file() {
            candidates.push(path);
        }
    }
    candidates.sort();

    for path in candidates {
        let Some(entry_stem) = path.file_stem().and_then(|s| s.to_str()) else {
            continue;
        };
        if !entry_stem.eq_ignore_ascii_case(stem) {
            continue;
        }
        let Some(ext) = path.extension().and_then(|e| e.to_str()) else {
            continue;
        };
        if ext.eq_ignore_ascii_case("mec") && found.mec.is_none() {
            found.mec = Some(path);
        } else if ext.eq_ignore_ascii_case("nvm") && found.nvm.is_none() {
            found.nvm = Some(path);
        } else if ext.eq_ignore_ascii_case("rom1") && found.rom1.is_none() {
            found.rom1 = Some(path);
        } else if ext.eq_ignore_ascii_case("rom2") && found.rom2.is_none() {
            found.rom2 = Some(path);
        } else if ext.eq_ignore_ascii_case("erom") && found.erom.is_none() {
            found.erom = Some(path);
        }
    }

    found
}

/// Discover and load all optional companion files adjacent to `bios_path`.
pub fn load_bios_companions(bios_path: &Path) -> Result<BiosCompanions, CdvdError> {
    let paths = discover_bios_companions(bios_path);
    let mut out = BiosCompanions {
        paths: paths.clone(),
        ..BiosCompanions::default()
    };

    if let Some(ref p) = paths.mec {
        let bytes = fs::read(p)?;
        if bytes.len() != MEC_FILE_SIZE {
            return Err(CdvdError::InvalidCompanionSize {
                kind: "MEC",
                actual: bytes.len(),
                expected: MEC_FILE_SIZE,
            });
        }
        let mut arr = [0u8; MEC_FILE_SIZE];
        arr.copy_from_slice(&bytes);
        out.mec = Some(arr);
    }

    if let Some(ref p) = paths.nvm {
        let bytes = fs::read(p)?;
        if bytes.len() != NVM_SIZE {
            return Err(CdvdError::InvalidCompanionSize {
                kind: "NVM",
                actual: bytes.len(),
                expected: NVM_SIZE,
            });
        }
        let mut arr = [0u8; NVM_SIZE];
        arr.copy_from_slice(&bytes);
        out.nvm = Some(arr);
    }

    if let Some(ref p) = paths.rom1 {
        out.rom1 = Some(read_bounded_rom(p, "ROM1")?);
    }
    if let Some(ref p) = paths.rom2 {
        out.rom2 = Some(read_bounded_rom(p, "ROM2")?);
    }
    if let Some(ref p) = paths.erom {
        out.erom = Some(read_bounded_rom(p, "EROM")?);
    }

    Ok(out)
}

fn read_bounded_rom(path: &Path, kind: &'static str) -> Result<Box<[u8]>, CdvdError> {
    let meta = fs::metadata(path)?;
    if meta.len() > MAX_COMPANION_ROM_SIZE as u64 {
        return Err(CdvdError::CompanionTooLarge {
            kind,
            actual: meta.len() as usize,
            max: MAX_COMPANION_ROM_SIZE,
        });
    }
    let bytes = fs::read(path)?;
    if bytes.len() > MAX_COMPANION_ROM_SIZE {
        return Err(CdvdError::CompanionTooLarge {
            kind,
            actual: bytes.len(),
            max: MAX_COMPANION_ROM_SIZE,
        });
    }
    Ok(bytes.into_boxed_slice())
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// Build a minimal synthetic ROM image containing `RESET`, `ROMDIR`, `EXTINFO`, and `ROMVER`.
    pub(crate) fn build_synthetic_rom(romver: &[u8; 16]) -> Vec<u8> {
        let mut rom = vec![0u8; 512];
        // RESET payload: 0x00..0x40 (64 bytes)
        // ROMDIR payload: 0x40..0x90 (5 entries * 16 = 80 bytes: RESET, ROMDIR, EXTINFO, ROMVER, NUL)
        // EXTINFO payload: 0x90..0xA0 (16 bytes)
        // ROMVER payload: 0xA0..0xB0 (16 bytes)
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
        rom[0xA0..0xB0].copy_from_slice(romver);
        rom
    }

    #[test]
    fn parses_all_four_bios_family_romvers() {
        let cases = [
            (
                *b"0100JC20000117\n\0",
                0x0100,
                BiosRegion::Japan,
                VideoMode::Ntsc,
                BiosGeneration::ProtoKernel,
                "SCPH-10000",
            ),
            (
                *b"0160AC20020426\n\0",
                0x0160,
                BiosRegion::America,
                VideoMode::Ntsc,
                BiosGeneration::FatDsp,
                "SCPH-39001",
            ),
            (
                *b"0200EC20040614\n\0",
                0x0200,
                BiosRegion::Europe,
                VideoMode::Pal,
                BiosGeneration::SlimDragon,
                "SCPH-70004",
            ),
            (
                *b"0200AC20040614\n\0",
                0x0200,
                BiosRegion::America,
                VideoMode::Ntsc,
                BiosGeneration::SlimDragon,
                "SCPH-70012",
            ),
        ];

        for (romver, ver_bcd, region, video, gen, model) in cases {
            let rom = build_synthetic_rom(&romver);
            let info = parse_bios_info_from_slice(&rom).expect("synthetic ROMVER should parse");
            assert_eq!(info.version_bcd, ver_bcd);
            assert_eq!(info.region, region);
            assert_eq!(info.video_mode, video);
            assert_eq!(info.generation, gen);
            assert_eq!(info.default_model_name(), model);
            assert_eq!(info.console_type, b'C');
        }
    }

    #[test]
    fn rejects_missing_romdir_and_bad_size() {
        let blank = vec![0u8; 256];
        assert!(matches!(
            parse_bios_info_from_slice(&blank),
            Err(CdvdError::RomDirNotFound)
        ));
        assert!(matches!(
            parse_bios_info(&blank),
            Err(CdvdError::InvalidBiosSize { actual: 256 })
        ));
    }

    #[test]
    fn discovers_and_loads_case_insensitive_companions() {
        let dir = std::env::temp_dir().join(format!("ps2_cdvd_bios_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("create temp dir");

        let bios_path = dir.join("SCPH-70012.BIN");
        fs::write(&bios_path, [0u8; 16]).expect("write stub bin");
        fs::write(dir.join("scph-70012.MEC"), [0x01, 0x06, 0x00, 0x00]).expect("write mec");
        fs::write(dir.join("Scph-70012.nvm"), [0x5Au8; NVM_SIZE]).expect("write nvm");
        fs::write(dir.join("SCPH-70012.RoM1"), [0x11u8; 64]).expect("write rom1");
        fs::write(dir.join("scph-70012.EROM"), [0x22u8; 32]).expect("write erom");
        fs::write(dir.join("other_bios.nvm"), [0xFFu8; NVM_SIZE]).expect("write unrelated nvm");

        let loaded = load_bios_companions(&bios_path).expect("load companions");
        assert_eq!(loaded.mec, Some([0x01, 0x06, 0x00, 0x00]));
        assert_eq!(loaded.nvm.map(|n| n[0]), Some(0x5A));
        assert_eq!(loaded.rom1.as_deref(), Some(&[0x11u8; 64][..]));
        assert_eq!(loaded.erom.as_deref(), Some(&[0x22u8; 32][..]));
        assert!(loaded.rom2.is_none());

        let _ = fs::remove_dir_all(&dir);
    }
}

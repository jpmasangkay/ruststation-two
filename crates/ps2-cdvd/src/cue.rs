//! Clean-room `.cue` sheet parser and `BIN/CUE` raw 2352-byte CD sector reader.
//!
//! Primary clean-room sources (`FETCHED`):
//! - `Play!` (`BSD-2-Clause`, `Source/DiskUtils.cpp` L75–155, `Source/OpticalMedia.cpp` L1–45):
//!   2352-byte CD-ROM XA Mode 2 Form 1 user data starts at byte offset `+24` (`0x18`), whereas
//!   Mode 1 raw user data starts at byte offset `+16` (`0x10`).

use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Component, Path, PathBuf};

use crate::disc::{DiscImage, DiscType};
use crate::CdvdError;

/// Maximum `.cue` lines parsed before failing fast.
pub const MAX_CUE_LINES: usize = 4096;

/// Maximum tracks allowed per `.cue` sheet (Red Book CD limit `1..=99`).
pub const MAX_CUE_TRACKS: usize = 99;

/// Raw CD-ROM sector length (`2352` bytes).
pub const RAW_CD_SECTOR_SIZE: usize = 2352;

/// 12-byte CD-ROM sync pattern at the beginning of every raw data sector.
pub const CD_SYNC_HEADER: [u8; 12] = [
    0x00, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0x00,
];

/// Data geometry of a parsed `.cue` track.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum CueTrackMode {
    /// `MODE2/2352`: 2352-byte raw sector, 2048-byte user data at offset `+24` (`0x18`).
    Mode2Raw2352,
    /// `MODE1/2352`: 2352-byte raw sector, 2048-byte user data at offset `+16` (`0x10`).
    Mode1Raw2352,
    /// `MODE1/2048` or `MODE2/2048`: 2048-byte cooked sector, user data at offset `0`.
    Cooked2048,
    /// `AUDIO`: 2352-byte CD-DA PCM audio track.
    Audio2352,
}

impl CueTrackMode {
    /// Sector stride in bytes inside the `.bin` backing file.
    #[inline]
    pub const fn sector_size(self) -> usize {
        match self {
            Self::Cooked2048 => 2048,
            Self::Mode2Raw2352 | Self::Mode1Raw2352 | Self::Audio2352 => RAW_CD_SECTOR_SIZE,
        }
    }

    /// Byte offset of the 2048-byte user data payload within a sector.
    #[inline]
    pub const fn user_data_offset(self) -> usize {
        match self {
            Self::Mode2Raw2352 => 24,
            Self::Mode1Raw2352 => 16,
            Self::Cooked2048 | Self::Audio2352 => 0,
        }
    }
}

/// Single parsed track record inside a [`CueSheet`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CueTrack {
    /// Track number (`1..=99`).
    pub number: u8,
    /// Filename specified by the enclosing `FILE` directive.
    pub file_name: String,
    /// Sector encoding mode.
    pub mode: CueTrackMode,
    /// `INDEX 01` starting frame offset (`MM:SS:FF` converted to LSN frames at 75 fps).
    pub index01_lba: u32,
}

/// Parsed `.cue` sheet descriptor.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CueSheet {
    /// Ordered list of tracks (`1..=99`).
    pub tracks: Vec<CueTrack>,
}

impl CueSheet {
    /// Parse a `.cue` sheet text document.
    pub fn parse(text: &str) -> Result<Self, CdvdError> {
        let mut tracks: Vec<CueTrack> = Vec::new();
        let mut current_file: Option<String> = None;

        for (idx, raw_line) in text.lines().enumerate() {
            let line_no = idx + 1;
            if line_no > MAX_CUE_LINES {
                return Err(CdvdError::InvalidCueSheet {
                    line: line_no,
                    reason: "CUE sheet exceeds maximum line limit",
                });
            }
            let line = raw_line.trim();
            if line.is_empty() || line.starts_with("REM ") || line.eq_ignore_ascii_case("REM") {
                continue;
            }

            let upper_prefix = line.split_whitespace().next().unwrap_or("");
            if upper_prefix.eq_ignore_ascii_case("FILE") {
                let (filename, filetype) = parse_file_directive(line, line_no)?;
                if !filetype.eq_ignore_ascii_case("BINARY") {
                    return Err(CdvdError::InvalidCueSheet {
                        line: line_no,
                        reason: "only BINARY FILE directives are supported",
                    });
                }
                let _ = validate_cue_relative_path(&filename, line_no)?;
                current_file = Some(filename);
            } else if upper_prefix.eq_ignore_ascii_case("TRACK") {
                if tracks.len() >= MAX_CUE_TRACKS {
                    return Err(CdvdError::InvalidCueSheet {
                        line: line_no,
                        reason: "CUE sheet exceeds 99-track CD limit",
                    });
                }
                let file_name = current_file.clone().ok_or(CdvdError::InvalidCueSheet {
                    line: line_no,
                    reason: "TRACK appeared before FILE directive",
                })?;
                let mut parts = line.split_whitespace();
                let _kw = parts.next();
                let num_str = parts.next().ok_or(CdvdError::InvalidCueSheet {
                    line: line_no,
                    reason: "missing track number",
                })?;
                let mode_str = parts.next().ok_or(CdvdError::InvalidCueSheet {
                    line: line_no,
                    reason: "missing track mode",
                })?;
                let number: u8 = num_str.parse().map_err(|_| CdvdError::InvalidCueSheet {
                    line: line_no,
                    reason: "invalid track number",
                })?;
                let mode = parse_track_mode(mode_str).ok_or(CdvdError::InvalidCueSheet {
                    line: line_no,
                    reason: "unsupported track mode",
                })?;
                tracks.push(CueTrack {
                    number,
                    file_name,
                    mode,
                    index01_lba: 0,
                });
            } else if upper_prefix.eq_ignore_ascii_case("INDEX") {
                let mut parts = line.split_whitespace();
                let _kw = parts.next();
                let idx_str = parts.next().ok_or(CdvdError::InvalidCueSheet {
                    line: line_no,
                    reason: "missing INDEX number",
                })?;
                let msf_str = parts.next().ok_or(CdvdError::InvalidCueSheet {
                    line: line_no,
                    reason: "missing INDEX MM:SS:FF timestamp",
                })?;
                let idx_num: u8 = idx_str.parse().map_err(|_| CdvdError::InvalidCueSheet {
                    line: line_no,
                    reason: "invalid INDEX number",
                })?;
                let lba = parse_msf(msf_str).ok_or(CdvdError::InvalidCueSheet {
                    line: line_no,
                    reason: "invalid MM:SS:FF timestamp",
                })?;
                if idx_num == 1 {
                    let track = tracks.last_mut().ok_or(CdvdError::InvalidCueSheet {
                        line: line_no,
                        reason: "INDEX appeared before TRACK",
                    })?;
                    track.index01_lba = lba;
                }
            }
        }

        if tracks.is_empty() {
            return Err(CdvdError::InvalidCueSheet {
                line: 1,
                reason: "CUE sheet defines no tracks",
            });
        }

        Ok(Self { tracks })
    }
}

fn parse_file_directive(line: &str, line_no: usize) -> Result<(String, String), CdvdError> {
    let rest = line[4..].trim();
    if let Some(after_open) = rest.strip_prefix('"') {
        let close_pos = after_open.find('"').ok_or(CdvdError::InvalidCueSheet {
            line: line_no,
            reason: "unterminated quoted filename in FILE directive",
        })?;
        let filename = after_open[..close_pos].to_owned();
        let filetype = after_open[close_pos + 1..].trim().to_owned();
        if filename.is_empty() || filetype.is_empty() {
            return Err(CdvdError::InvalidCueSheet {
                line: line_no,
                reason: "incomplete FILE directive",
            });
        }
        Ok((filename, filetype))
    } else {
        let mut parts = rest.split_whitespace();
        let filename = parts
            .next()
            .ok_or(CdvdError::InvalidCueSheet {
                line: line_no,
                reason: "missing filename in FILE directive",
            })?
            .to_owned();
        let filetype = parts
            .next()
            .ok_or(CdvdError::InvalidCueSheet {
                line: line_no,
                reason: "missing file type in FILE directive",
            })?
            .to_owned();
        Ok((filename, filetype))
    }
}

fn parse_track_mode(mode: &str) -> Option<CueTrackMode> {
    if mode.eq_ignore_ascii_case("MODE2/2352") {
        Some(CueTrackMode::Mode2Raw2352)
    } else if mode.eq_ignore_ascii_case("MODE1/2352") {
        Some(CueTrackMode::Mode1Raw2352)
    } else if mode.eq_ignore_ascii_case("MODE1/2048") || mode.eq_ignore_ascii_case("MODE2/2048") {
        Some(CueTrackMode::Cooked2048)
    } else if mode.eq_ignore_ascii_case("AUDIO") {
        Some(CueTrackMode::Audio2352)
    } else {
        None
    }
}

fn parse_msf(msf: &str) -> Option<u32> {
    let mut parts = msf.split(':');
    let m: u32 = parts.next()?.parse().ok()?;
    let s: u32 = parts.next()?.parse().ok()?;
    let f: u32 = parts.next()?.parse().ok()?;
    if parts.next().is_some() || s >= 60 || f >= 75 {
        return None;
    }
    Some((m * 60 + s) * 75 + f)
}

/// Random-access `BIN/CUE` (or raw 2352-byte `.bin`) CD image reader.
pub struct BinCueImage<R: Read + Seek + Send> {
    reader: R,
    mode: CueTrackMode,
    sector_count: u32,
    base_lba_offset: u32,
    disc_type: DiscType,
}

impl BinCueImage<File> {
    /// Open a `.cue` sheet and its referenced primary data track `.bin` file.
    pub fn open_cue(cue_path: &Path) -> Result<Self, CdvdError> {
        let cue_text = std::fs::read_to_string(cue_path)?;
        let sheet = CueSheet::parse(&cue_text)?;
        let data_track = sheet
            .tracks
            .iter()
            .find(|t| t.mode != CueTrackMode::Audio2352)
            .unwrap_or(&sheet.tracks[0]);

        let parent = cue_path.parent().unwrap_or_else(|| Path::new("."));
        let bin_path = resolve_cue_bin_path(parent, &data_track.file_name)?;
        let file = File::open(&bin_path)?;
        let has_audio = sheet
            .tracks
            .iter()
            .any(|t| t.mode == CueTrackMode::Audio2352);
        let mut img = Self::from_reader(file, data_track.mode, data_track.index01_lba)?;
        if has_audio {
            img.disc_type = DiscType::Ps2Cdda;
        }
        Ok(img)
    }
}

/// Validate that a `.cue` `FILE` reference is a safe, relative path inside the `.cue` directory.
///
/// Explicitly rejects `Component::ParentDir` (`..`), `Component::RootDir`, `Component::Prefix`,
/// drive-letter colons (`:`), NUL bytes, and cross-platform slash/backslash traversal segments
/// rather than silently stripping prefixes to a basename.
fn validate_cue_relative_path(referenced_name: &str, line_no: usize) -> Result<PathBuf, CdvdError> {
    let trimmed = referenced_name.trim();
    if trimmed.is_empty()
        || trimmed.contains('\0')
        || trimmed.contains(':')
        || trimmed.starts_with('/')
        || trimmed.starts_with('\\')
    {
        return Err(CdvdError::InvalidCueSheet {
            line: line_no,
            reason: "unsafe or absolute path in FILE directive",
        });
    }

    for seg in trimmed.split(['/', '\\']) {
        if seg == ".." {
            return Err(CdvdError::InvalidCueSheet {
                line: line_no,
                reason: "parent directory traversal ('..') is forbidden in FILE directive",
            });
        }
    }

    let mut clean = PathBuf::new();
    let mut normal_count = 0usize;
    for comp in Path::new(trimmed).components() {
        match comp {
            Component::Normal(part) => {
                clean.push(part);
                normal_count += 1;
            }
            Component::CurDir => {}
            Component::ParentDir | Component::RootDir | Component::Prefix(_) => {
                return Err(CdvdError::InvalidCueSheet {
                    line: line_no,
                    reason: "unsafe or absolute path in FILE directive",
                });
            }
        }
    }

    if normal_count == 0 {
        return Err(CdvdError::InvalidCueSheet {
            line: line_no,
            reason: "empty relative filename in FILE directive",
        });
    }

    Ok(clean)
}

fn resolve_cue_bin_path(parent: &Path, referenced_name: &str) -> Result<PathBuf, CdvdError> {
    let rel = validate_cue_relative_path(referenced_name, 1)?;
    let direct = parent.join(&rel);
    if direct.exists() {
        return Ok(direct);
    }

    // For a validated single-file relative name, allow case-insensitive matching within `parent`
    // (common for uppercase DOS/ISO filenames on case-sensitive Linux/macOS filesystems).
    if rel.components().count() == 1 {
        if let Some(base_name) = rel.file_name().and_then(|n| n.to_str()) {
            if let Ok(rd) = std::fs::read_dir(parent) {
                for entry in rd.take(crate::bios::MAX_DIR_SCAN_ENTRIES).flatten() {
                    if let Some(name) = entry.file_name().to_str() {
                        if name.eq_ignore_ascii_case(base_name) {
                            return Ok(entry.path());
                        }
                    }
                }
            }
        }
    }
    Ok(direct)
}

impl<R: Read + Seek + Send> BinCueImage<R> {
    /// Construct a `BinCueImage` over any `Read + Seek` stream (including `Cursor<Vec<u8>>`).
    pub fn from_reader(
        mut reader: R,
        mode: CueTrackMode,
        base_lba_offset: u32,
    ) -> Result<Self, CdvdError> {
        let byte_len = reader.seek(SeekFrom::End(0))?;
        let stride = mode.sector_size() as u64;
        let total_sectors = (byte_len / stride).min(u64::from(u32::MAX)) as u32;
        let sector_count = total_sectors.saturating_sub(base_lba_offset);
        Ok(Self {
            reader,
            mode,
            sector_count,
            base_lba_offset,
            disc_type: DiscType::Ps2Cd,
        })
    }

    /// Auto-detect raw 2352-byte Mode 2 XA vs Mode 1 layout on a standalone `.bin` stream by
    /// checking the CD sync header and ISO9660 `"CD001"` PVD at LSN 16.
    pub fn from_raw_bin(mut reader: R) -> Result<Self, CdvdError> {
        let byte_len = reader.seek(SeekFrom::End(0))?;
        if byte_len >= 17 * RAW_CD_SECTOR_SIZE as u64 {
            let mut sec16 = [0u8; RAW_CD_SECTOR_SIZE];
            reader.seek(SeekFrom::Start(16 * RAW_CD_SECTOR_SIZE as u64))?;
            reader.read_exact(&mut sec16)?;
            if sec16[0..12] == CD_SYNC_HEADER {
                if &sec16[24 + 1..24 + 6] == b"CD001" {
                    return Self::from_reader(reader, CueTrackMode::Mode2Raw2352, 0);
                }
                if &sec16[16 + 1..16 + 6] == b"CD001" {
                    return Self::from_reader(reader, CueTrackMode::Mode1Raw2352, 0);
                }
                // Default to Mode 2 XA for raw synced CD images.
                return Self::from_reader(reader, CueTrackMode::Mode2Raw2352, 0);
            }
        }
        Self::from_reader(reader, CueTrackMode::Cooked2048, 0)
    }

    /// Override detected [`DiscType`] (e.g. after inspecting `SYSTEM.CNF`).
    pub fn set_disc_type(&mut self, disc_type: DiscType) {
        self.disc_type = disc_type;
    }
}

impl<R: Read + Seek + Send> DiscImage for BinCueImage<R> {
    fn disc_type(&self) -> DiscType {
        self.disc_type
    }

    fn sector_size(&self) -> usize {
        self.mode.sector_size()
    }

    fn sector_count(&self) -> u32 {
        self.sector_count
    }

    fn layer1_start_lsn(&self) -> Option<u32> {
        None
    }

    fn read_user_sector(&mut self, lsn: u32, out: &mut [u8; 2048]) -> Result<(), CdvdError> {
        if lsn >= self.sector_count {
            return Err(CdvdError::SectorOutOfRange {
                lsn,
                count: self.sector_count,
            });
        }
        let physical_lsn = u64::from(self.base_lba_offset) + u64::from(lsn);
        let offset =
            physical_lsn * (self.mode.sector_size() as u64) + (self.mode.user_data_offset() as u64);
        self.reader.seek(SeekFrom::Start(offset))?;
        self.reader.read_exact(out)?;
        Ok(())
    }

    fn read_raw_sector(&mut self, lsn: u32, out: &mut [u8]) -> Result<usize, CdvdError> {
        if lsn >= self.sector_count {
            return Err(CdvdError::SectorOutOfRange {
                lsn,
                count: self.sector_count,
            });
        }
        let stride = self.mode.sector_size();
        if out.len() < stride {
            return Err(CdvdError::BufferTooSmall {
                actual: out.len(),
                required: stride,
            });
        }
        let physical_lsn = u64::from(self.base_lba_offset) + u64::from(lsn);
        let offset = physical_lsn * (stride as u64);
        self.reader.seek(SeekFrom::Start(offset))?;
        self.reader.read_exact(&mut out[..stride])?;
        Ok(stride)
    }
}

#[cfg(test)]
mod tests {
    use std::io::Cursor;

    use super::*;
    use crate::iso9660::{find_file, parse_pvd, parse_system_cnf, read_file, MAX_SYSTEM_CNF_BYTES};

    #[test]
    fn parses_cue_sheet_and_reads_mode2_2352_sectors() {
        let cue = r#"
            FILE "GAME_CD.BIN" BINARY
              TRACK 01 MODE2/2352
                INDEX 01 00:00:00
              TRACK 02 AUDIO
                INDEX 00 01:00:00
                INDEX 01 01:02:00
        "#;
        let sheet = CueSheet::parse(cue).expect("parse CUE");
        assert_eq!(sheet.tracks.len(), 2);
        assert_eq!(sheet.tracks[0].file_name, "GAME_CD.BIN");
        assert_eq!(sheet.tracks[0].mode, CueTrackMode::Mode2Raw2352);
        assert_eq!(sheet.tracks[0].index01_lba, 0);
        assert_eq!(sheet.tracks[1].mode, CueTrackMode::Audio2352);
        assert_eq!(sheet.tracks[1].index01_lba, 62 * 75);

        // Wrap a synthetic ISO inside 2352-byte Mode 2 XA sectors (user data at +24).
        let cnf = b"BOOT2 = cdrom0:\\SLPS_250.01;1\nVMODE = NTSC\n";
        let cooked = crate::iso9660::tests::build_synthetic_ps2_iso(cnf, b"ELF");
        let sectors = cooked.len() / 2048;
        let mut raw_bin = vec![0u8; sectors * RAW_CD_SECTOR_SIZE];
        for s in 0..sectors {
            let dst = &mut raw_bin[s * RAW_CD_SECTOR_SIZE..(s + 1) * RAW_CD_SECTOR_SIZE];
            dst[0..12].copy_from_slice(&CD_SYNC_HEADER);
            dst[15] = 2; // Mode 2
            dst[24..24 + 2048].copy_from_slice(&cooked[s * 2048..(s + 1) * 2048]);
        }

        let mut img = BinCueImage::from_raw_bin(Cursor::new(raw_bin)).expect("auto-detect raw BIN");
        assert_eq!(img.sector_size(), RAW_CD_SECTOR_SIZE);
        assert_eq!(img.disc_type(), DiscType::Ps2Cd);

        let vol = parse_pvd(&mut img).expect("parse PVD from Mode 2 XA");
        let entry = find_file(&mut img, &vol, "SYSTEM.CNF;1").expect("find SYSTEM.CNF");
        let bytes = read_file(&mut img, &entry, MAX_SYSTEM_CNF_BYTES).expect("read SYSTEM.CNF");
        let parsed = parse_system_cnf(&String::from_utf8_lossy(&bytes));
        assert_eq!(parsed.serial.as_deref(), Some("SLPS-25001"));
    }

    #[test]
    fn rejects_parent_dir_root_and_prefix_path_traversal_in_cue_files() {
        let parent = Path::new("virtual_cue_dir");
        let rejected = [
            "../secret.bin",
            "..\\secret.bin",
            "sub/../secret.bin",
            "sub\\..\\secret.bin",
            "/etc/passwd",
            "\\Windows\\System32\\foo.bin",
            "C:\\Windows\\foo.bin",
            "C:foo.bin",
            "\\\\server\\share\\foo.bin",
            ".",
            "",
        ];
        for bad in rejected {
            assert!(
                matches!(
                    resolve_cue_bin_path(parent, bad),
                    Err(CdvdError::InvalidCueSheet { .. })
                ),
                "expected Err(InvalidCueSheet) for {bad:?}"
            );
            if !bad.is_empty() {
                let cue = format!(
                    "FILE \"{bad}\" BINARY\n  TRACK 01 MODE2/2352\n    INDEX 01 00:00:00\n"
                );
                assert!(
                    matches!(
                        CueSheet::parse(&cue),
                        Err(CdvdError::InvalidCueSheet { .. })
                    ),
                    "CueSheet::parse must also reject unsafe FILE path {bad:?}"
                );
            }
        }

        // Valid relative paths stay cleanly confined inside `parent`.
        let ok = resolve_cue_bin_path(parent, "GAME_CD.BIN").expect("valid local filename");
        assert_eq!(ok, parent.join("GAME_CD.BIN"));
        let ok_sub =
            resolve_cue_bin_path(parent, "tracks/track01.bin").expect("valid relative subpath");
        assert_eq!(ok_sub, parent.join("tracks").join("track01.bin"));
    }
}

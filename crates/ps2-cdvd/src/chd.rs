//! MAME Compressed Hunks of Data (`.chd` v4/v5) random-access CD & DVD disc image reader.
//!
//! Primary clean-room sources (`FETCHED`):
//! - `Play!` (`BSD-2-Clause`, `Source/discimages/ChdImageStream.cpp` & `ChdCdImageStream.cpp`):
//!   * DVD CHD: `unit_bytes == 2048`, optional `DVD ` FourCC metadata (`0x4456_4420`), raw DVD
//!     sector framing via `frame_dvd_sector`.
//!   * CD CHD: `unit_bytes == 2448` (`2352` raw sector + `96` subcode), `CHT2` (`CdRomTrack2`)
//!     and `CHTR` (`CdRomTrack`) metadata parsing, 4-frame track alignment padding in the CHD
//!     hunk stream, Mode 1 (`+16`) / Mode 2 XA (`+24`) user-sector extraction, and big-endian ->
//!     little-endian 16-bit PCM byte-swapping on CDDA audio tracks.
//! - `chd` crate (`BSD-3-Clause`, pure Safe Rust `libchdr` port supporting v1–v5, LZMA/ZLIB/
//!   ZSTD/FLAC/HUFF/CDLZ/CDZL/CDFL/CDZS).

use std::fs::File;
use std::io::{BufReader, Read, Seek};
use std::path::Path;

use chd::header::Version;
use chd::metadata::{KnownMetadata, Metadata};
use chd::Chd;

use crate::cue::RAW_CD_SECTOR_SIZE;
use crate::disc::{
    detect_dvd_layer1_via_reader, frame_dvd_sector, DiscImage, DiscType, DVD_FRAMED_SECTOR_SIZE,
    USER_SECTOR_SIZE,
};
use crate::CdvdError;

/// CHD CD-ROM physical frame unit size (`2352` raw bytes + `96` subcode bytes = `2448` bytes).
pub const CHD_CD_FRAME_SIZE: usize = 2448;
/// Explicit upper bound on CHD hunk buffer allocation (`1 MiB`).
pub const MAX_CHD_HUNK_BYTES: usize = 1024 * 1024;
/// Explicit upper bound on parsed CD tracks (`99` Red Book max).
const MAX_CHD_CD_TRACKS: usize = 99;
/// FourCC metadata tag for DVD images (`"DVD "`, `Play! ChdCdImageStream.cpp` L7, `FETCHED`).
const DVD_METADATA_TAG: u32 = u32::from_be_bytes(*b"DVD ");

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum ChdTrackKind {
    Mode1Cooked,
    Mode1Raw,
    Mode2Raw,
    Audio,
}

impl ChdTrackKind {
    fn from_type_str(s: &str) -> Self {
        match s {
            "AUDIO" => Self::Audio,
            "MODE1_RAW" => Self::Mode1Raw,
            "MODE2_RAW" | "MODE2_FORM1" | "MODE2_FORM2" | "MODE2_FORM_MIX" => Self::Mode2Raw,
            _ => Self::Mode1Cooked,
        }
    }

    const fn user_offset(self) -> usize {
        match self {
            Self::Mode1Raw => 16,
            Self::Mode2Raw => 24,
            Self::Mode1Cooked | Self::Audio => 0,
        }
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
struct ChdCdTrack {
    start_lsn: u32,
    chd_start_frame: u32,
    frames: u32,
    kind: ChdTrackKind,
}

#[derive(Clone, Debug)]
enum ChdMediaLayout {
    Dvd,
    Cd { tracks: Vec<ChdCdTrack> },
}

/// Random-access MAME `.chd` (v4/v5) optical disc reader supporting both CD (`2448` B frames)
/// and DVD (`2048` B sectors).
pub struct ChdImage<R: Read + Seek + Send> {
    chd: Chd<R>,
    layout: ChdMediaLayout,
    unit_bytes: usize,
    units_per_hunk: u32,
    sector_count: u32,
    layer1_start: Option<u32>,
    disc_type: DiscType,
    hunk_buf: Vec<u8>,
    cmp_buf: Vec<u8>,
    cached_hunk: Option<u32>,
}

impl ChdImage<BufReader<File>> {
    /// Open a `.chd` file from disk wrapped in a [`BufReader`].
    pub fn open(path: &Path) -> Result<Self, CdvdError> {
        let file = File::open(path)?;
        Self::from_reader(BufReader::new(file))
    }
}

impl<R: Read + Seek + Send> ChdImage<R> {
    /// Open a `.chd` v4/v5 image over any `Read + Seek + Send` stream.
    pub fn from_reader(reader: R) -> Result<Self, CdvdError> {
        let mut chd = Chd::open(reader, None).map_err(|err| CdvdError::InvalidCompressedImage {
            format: "CHD",
            reason: format!("failed to open CHD stream: {err}"),
        })?;

        let version = chd.header().version();
        if !matches!(version, Version::ChdV4 | Version::ChdV5) {
            return Err(CdvdError::InvalidCompressedImage {
                format: "CHD",
                reason: format!(
                    "unsupported CHD version {} (expected v4 or v5)",
                    version as u32
                ),
            });
        }

        let hunk_bytes = chd.header().hunk_size() as usize;
        let unit_bytes = chd.header().unit_bytes() as usize;
        if hunk_bytes == 0
            || hunk_bytes > MAX_CHD_HUNK_BYTES
            || unit_bytes == 0
            || !hunk_bytes.is_multiple_of(unit_bytes)
        {
            return Err(CdvdError::InvalidCompressedImage {
                format: "CHD",
                reason: format!(
                    "invalid CHD geometry: hunk_bytes={hunk_bytes}, unit_bytes={unit_bytes}"
                ),
            });
        }
        let units_per_hunk = (hunk_bytes / unit_bytes) as u32;
        let header_units = chd.header().unit_count().min(u64::from(u32::MAX)) as u32;

        let metadatas: Vec<Metadata> =
            chd.metadata_refs()
                .try_into()
                .map_err(|err| CdvdError::InvalidCompressedImage {
                    format: "CHD",
                    reason: format!("failed to read CHD metadata: {err}"),
                })?;

        let (layout, sector_count, disc_type) =
            parse_chd_layout(&metadatas, unit_bytes, header_units)?;

        let hunk_buf = chd.get_hunksized_buffer();
        let mut img = Self {
            chd,
            layout,
            unit_bytes,
            units_per_hunk,
            sector_count,
            layer1_start: None,
            disc_type,
            hunk_buf,
            cmp_buf: Vec::new(),
            cached_hunk: None,
        };

        if matches!(img.layout, ChdMediaLayout::Dvd) {
            img.layer1_start = detect_dvd_layer1_via_reader(img.sector_count, |lsn, buf| {
                img.read_user_sector(lsn, buf)
            })?;
        }
        Ok(img)
    }

    /// Override detected [`DiscType`] (e.g. after inspecting `SYSTEM.CNF`).
    pub fn set_disc_type(&mut self, disc_type: DiscType) {
        self.disc_type = disc_type;
    }

    /// Decompress and cache `hunk_idx` into `self.hunk_buf`.
    fn load_hunk(&mut self, hunk_idx: u32) -> Result<(), CdvdError> {
        if self.cached_hunk == Some(hunk_idx) {
            return Ok(());
        }
        let mut hunk =
            self.chd
                .hunk(hunk_idx)
                .map_err(|err| CdvdError::InvalidCompressedImage {
                    format: "CHD",
                    reason: format!("failed to locate hunk {hunk_idx}: {err}"),
                })?;
        hunk.read_hunk_in(&mut self.cmp_buf, &mut self.hunk_buf)
            .map_err(|err| CdvdError::InvalidCompressedImage {
                format: "CHD",
                reason: format!("failed to decompress hunk {hunk_idx}: {err}"),
            })?;
        self.cached_hunk = Some(hunk_idx);
        Ok(())
    }

    /// Resolve a logical sector number into `(chd_physical_unit, track_kind)` for CD layouts.
    fn resolve_cd_unit(&self, lsn: u32) -> (u32, ChdTrackKind) {
        if let ChdMediaLayout::Cd { ref tracks } = self.layout {
            for t in tracks {
                let end = t.start_lsn.saturating_add(t.frames);
                if lsn >= t.start_lsn && lsn < end {
                    let rel = lsn - t.start_lsn;
                    return (t.chd_start_frame.saturating_add(rel), t.kind);
                }
            }
            if let Some(first) = tracks.first() {
                return (lsn, first.kind);
            }
        }
        (lsn, ChdTrackKind::Mode1Cooked)
    }

    /// Read a single `unit_bytes`-sized physical CHD unit slice by caching its owning hunk.
    fn read_unit_into(&mut self, unit_idx: u32, dst: &mut [u8]) -> Result<(), CdvdError> {
        let hunk_idx = unit_idx / self.units_per_hunk;
        let in_hunk = (unit_idx % self.units_per_hunk) as usize;
        let start = in_hunk * self.unit_bytes;
        let end = start + dst.len();
        self.load_hunk(hunk_idx)?;
        dst.copy_from_slice(&self.hunk_buf[start..end]);
        Ok(())
    }
}

fn parse_chd_layout(
    metadatas: &[Metadata],
    unit_bytes: usize,
    header_units: u32,
) -> Result<(ChdMediaLayout, u32, DiscType), CdvdError> {
    let mut cd_tracks: Vec<ChdCdTrack> = Vec::new();
    let mut has_dvd_tag = false;
    let mut logical_lsn = 0u32;
    let mut chd_pos = 0u32;

    for meta in metadatas {
        if meta.metatag == DVD_METADATA_TAG {
            has_dvd_tag = true;
            continue;
        }
        let is_cd_track = meta.metatag == KnownMetadata::CdRomTrack2 as u32
            || meta.metatag == KnownMetadata::CdRomTrack as u32;
        if is_cd_track && cd_tracks.len() < MAX_CHD_CD_TRACKS {
            let text = String::from_utf8_lossy(&meta.value);
            if let Some((kind, frames)) = parse_cd_track_metadata(&text) {
                cd_tracks.push(ChdCdTrack {
                    start_lsn: logical_lsn,
                    chd_start_frame: chd_pos,
                    frames,
                    kind,
                });
                logical_lsn = logical_lsn.saturating_add(frames);
                // CHD pads every CD track start in the physical hunk stream to a 4-frame boundary
                // (`Play! ChdCdImageStream.cpp` L103, `FETCHED`).
                chd_pos = chd_pos.saturating_add(frames);
                chd_pos = (chd_pos.saturating_add(3)) & !3;
            }
        }
    }

    if !cd_tracks.is_empty() {
        if unit_bytes != CHD_CD_FRAME_SIZE {
            return Err(CdvdError::InvalidCompressedImage {
                format: "CHD",
                reason: format!("CD CHD expected {CHD_CD_FRAME_SIZE}-byte units, got {unit_bytes}"),
            });
        }
        let has_audio = cd_tracks.iter().any(|t| t.kind == ChdTrackKind::Audio);
        let disc_type = if has_audio {
            DiscType::Ps2Cdda
        } else {
            DiscType::Ps2Cd
        };
        let total = if logical_lsn > 0 {
            logical_lsn
        } else {
            header_units
        };
        return Ok((ChdMediaLayout::Cd { tracks: cd_tracks }, total, disc_type));
    }

    if has_dvd_tag || unit_bytes == USER_SECTOR_SIZE {
        if unit_bytes != USER_SECTOR_SIZE {
            return Err(CdvdError::InvalidCompressedImage {
                format: "CHD",
                reason: format!("DVD CHD expected {USER_SECTOR_SIZE}-byte units, got {unit_bytes}"),
            });
        }
        return Ok((ChdMediaLayout::Dvd, header_units, DiscType::Ps2Dvd));
    }

    if unit_bytes == CHD_CD_FRAME_SIZE {
        // Fallback for CD CHDs lacking `CHT2`/`CHTR` tags (`Play! ChdCdImageStream.cpp` L122).
        return Ok((
            ChdMediaLayout::Cd {
                tracks: vec![ChdCdTrack {
                    start_lsn: 0,
                    chd_start_frame: 0,
                    frames: header_units,
                    kind: ChdTrackKind::Mode1Cooked,
                }],
            },
            header_units,
            DiscType::Ps2Cd,
        ));
    }

    Err(CdvdError::InvalidCompressedImage {
        format: "CHD",
        reason: format!("unsupported CHD unit_bytes {unit_bytes}"),
    })
}

/// Parse `TRACK:<n> TYPE:<t> SUBTYPE:<s> FRAMES:<f> ...` metadata text (`CHT2` / `CHTR`).
fn parse_cd_track_metadata(text: &str) -> Option<(ChdTrackKind, u32)> {
    let trimmed = text.trim_matches(|c: char| c == '\0' || c.is_ascii_whitespace());
    let mut track_type: Option<&str> = None;
    let mut frames: Option<u32> = None;

    for token in trimmed.split_ascii_whitespace() {
        if let Some(val) = token.strip_prefix("TYPE:") {
            track_type = Some(val);
        } else if let Some(val) = token.strip_prefix("FRAMES:") {
            frames = val.parse::<u32>().ok();
        }
    }

    Some((ChdTrackKind::from_type_str(track_type?), frames?))
}

impl<R: Read + Seek + Send> DiscImage for ChdImage<R> {
    fn disc_type(&self) -> DiscType {
        self.disc_type
    }

    fn sector_size(&self) -> usize {
        match self.layout {
            ChdMediaLayout::Dvd => USER_SECTOR_SIZE,
            ChdMediaLayout::Cd { .. } => RAW_CD_SECTOR_SIZE,
        }
    }

    fn sector_count(&self) -> u32 {
        self.sector_count
    }

    fn layer1_start_lsn(&self) -> Option<u32> {
        self.layer1_start
    }

    fn read_user_sector(
        &mut self,
        lsn: u32,
        out: &mut [u8; USER_SECTOR_SIZE],
    ) -> Result<(), CdvdError> {
        if lsn >= self.sector_count {
            return Err(CdvdError::SectorOutOfRange {
                lsn,
                count: self.sector_count,
            });
        }
        match self.layout {
            ChdMediaLayout::Dvd => self.read_unit_into(lsn, out),
            ChdMediaLayout::Cd { .. } => {
                let (unit_idx, kind) = self.resolve_cd_unit(lsn);
                let mut raw = [0u8; RAW_CD_SECTOR_SIZE];
                self.read_unit_into(unit_idx, &mut raw)?;
                let off = kind.user_offset();
                out.copy_from_slice(&raw[off..off + USER_SECTOR_SIZE]);
                Ok(())
            }
        }
    }

    fn read_raw_sector(&mut self, lsn: u32, out: &mut [u8]) -> Result<usize, CdvdError> {
        if lsn >= self.sector_count {
            return Err(CdvdError::SectorOutOfRange {
                lsn,
                count: self.sector_count,
            });
        }
        match self.layout {
            ChdMediaLayout::Dvd => {
                let mut user = [0u8; USER_SECTOR_SIZE];
                self.read_user_sector(lsn, &mut user)?;
                if out.len() >= DVD_FRAMED_SECTOR_SIZE {
                    let mut framed = [0u8; DVD_FRAMED_SECTOR_SIZE];
                    frame_dvd_sector(lsn, self.layer1_start, &user, &mut framed);
                    out[..DVD_FRAMED_SECTOR_SIZE].copy_from_slice(&framed);
                    Ok(DVD_FRAMED_SECTOR_SIZE)
                } else if out.len() >= USER_SECTOR_SIZE {
                    out[..USER_SECTOR_SIZE].copy_from_slice(&user);
                    Ok(USER_SECTOR_SIZE)
                } else {
                    Err(CdvdError::BufferTooSmall {
                        actual: out.len(),
                        required: USER_SECTOR_SIZE,
                    })
                }
            }
            ChdMediaLayout::Cd { .. } => {
                if out.len() < RAW_CD_SECTOR_SIZE {
                    return Err(CdvdError::BufferTooSmall {
                        actual: out.len(),
                        required: RAW_CD_SECTOR_SIZE,
                    });
                }
                let (unit_idx, kind) = self.resolve_cd_unit(lsn);
                self.read_unit_into(unit_idx, &mut out[..RAW_CD_SECTOR_SIZE])?;
                // CHD stores CDDA 16-bit PCM samples big-endian (`Play! ChdCdImageStream.cpp` L32).
                if kind == ChdTrackKind::Audio {
                    for pair in out[..RAW_CD_SECTOR_SIZE].as_chunks_mut::<2>().0 {
                        pair.swap(0, 1);
                    }
                }
                Ok(RAW_CD_SECTOR_SIZE)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::io::Cursor;

    use super::*;
    use crate::disc::IsoImage;
    use crate::iso9660::{find_file, parse_pvd, parse_system_cnf, read_file, MAX_SYSTEM_CNF_BYTES};

    /// Clean-room uncompressed CHD v5 binary fixture builder for read-only decoder tests
    /// (avoids enabling `chd`'s `encode` feature, which pulls in `flacenc` / `heapless`).
    fn build_uncompressed_chd_v5(
        data: &[u8],
        hunk_bytes: u32,
        unit_bytes: u32,
        metadata: &[([u8; 4], &[u8])],
    ) -> Vec<u8> {
        const HEADER_LEN: usize = 124;
        const META_HEADER_LEN: usize = 16;

        let hb = hunk_bytes as usize;
        assert!(hb > 0 && unit_bytes > 0);
        let logical_bytes = data.len() as u64;
        let num_hunks = data.len().div_ceil(hb);
        let map_offset = HEADER_LEN as u64;
        let map_bytes = num_hunks * 4;
        let meta_offset = if metadata.is_empty() {
            0u64
        } else {
            map_offset + (map_bytes as u64)
        };
        let meta_total_bytes: usize = metadata
            .iter()
            .map(|(_, payload)| META_HEADER_LEN + payload.len())
            .sum();
        let data_min_offset = HEADER_LEN + map_bytes + meta_total_bytes;
        let first_hunk_index = data_min_offset.div_ceil(hb);
        let data_start_offset = first_hunk_index * hb;

        let mut out = Vec::with_capacity(data_start_offset + num_hunks * hb);
        // 124-byte CHD v5 header (`MComprHD`, header_len=124, version=5, compressors=[0;4]).
        out.extend_from_slice(b"MComprHD");
        out.extend_from_slice(&(HEADER_LEN as u32).to_be_bytes());
        out.extend_from_slice(&5u32.to_be_bytes());
        out.extend_from_slice(&[0u8; 16]); // uncompressed: compressors = [0; 4]
        out.extend_from_slice(&logical_bytes.to_be_bytes());
        out.extend_from_slice(&map_offset.to_be_bytes());
        out.extend_from_slice(&meta_offset.to_be_bytes());
        out.extend_from_slice(&hunk_bytes.to_be_bytes());
        out.extend_from_slice(&unit_bytes.to_be_bytes());
        out.extend_from_slice(&[0u8; 60]); // raw_sha1, sha1, parent_sha1
        assert_eq!(out.len(), HEADER_LEN);

        // Uncompressed v5 hunk map: big-endian u32 hunk block offsets.
        for i in 0..num_hunks {
            let block_idx = (first_hunk_index + i) as u32;
            out.extend_from_slice(&block_idx.to_be_bytes());
        }

        // Metadata entries linked list.
        let mut cursor_off = meta_offset;
        for (idx, (tag, payload)) in metadata.iter().enumerate() {
            let entry_len = (META_HEADER_LEN + payload.len()) as u64;
            let next_off = if idx + 1 < metadata.len() {
                cursor_off + entry_len
            } else {
                0u64
            };
            let len_be = (payload.len() as u32).to_be_bytes();
            out.extend_from_slice(tag);
            out.push(0x01); // flags: checksummed/present
            out.extend_from_slice(&len_be[1..4]);
            out.extend_from_slice(&next_off.to_be_bytes());
            out.extend_from_slice(payload);
            cursor_off = next_off;
        }

        // Pad to first hunk boundary and write raw hunk payloads.
        assert!(out.len() <= data_start_offset);
        out.resize(data_start_offset, 0);
        out.extend_from_slice(data);
        out.resize(data_start_offset + num_hunks * hb, 0);
        out
    }

    fn build_synthetic_iso_24() -> Vec<u8> {
        let sector_count = 24usize;
        let mut iso = vec![0u8; sector_count * USER_SECTOR_SIZE];
        for s in 0..sector_count {
            let base = s * USER_SECTOR_SIZE;
            for i in 0..USER_SECTOR_SIZE {
                iso[base + i] = ((s.wrapping_mul(53) ^ i) & 0xFF) as u8;
            }
        }
        let pvd = &mut iso[16 * USER_SECTOR_SIZE..17 * USER_SECTOR_SIZE];
        pvd.fill(0);
        pvd[0] = 0x01;
        pvd[1..6].copy_from_slice(b"CD001");
        pvd[6] = 0x01;
        pvd[80..84].copy_from_slice(&(sector_count as u32).to_le_bytes());
        pvd[128..130].copy_from_slice(&(USER_SECTOR_SIZE as u16).to_le_bytes());
        pvd[156] = 34;
        pvd[158..162].copy_from_slice(&18u32.to_le_bytes());
        pvd[166..170].copy_from_slice(&(USER_SECTOR_SIZE as u32).to_le_bytes());
        pvd[156 + 25] = 0x02;
        pvd[156 + 32] = 1;

        let cnf_text = b"BOOT2 = cdrom0:\\SLES_501.23;1\r\nVER = 1.00\r\nVMODE = PAL\r\n";
        let root = &mut iso[18 * USER_SECTOR_SIZE..19 * USER_SECTOR_SIZE];
        root.fill(0);
        let name = b"SYSTEM.CNF;1";
        let rec_len = (33 + name.len() + 1) & !1;
        root[0] = rec_len as u8;
        root[2..6].copy_from_slice(&19u32.to_le_bytes());
        root[10..14].copy_from_slice(&(cnf_text.len() as u32).to_le_bytes());
        root[32] = name.len() as u8;
        root[33..33 + name.len()].copy_from_slice(name);

        let cnf_sec = &mut iso[19 * USER_SECTOR_SIZE..20 * USER_SECTOR_SIZE];
        cnf_sec.fill(0);
        cnf_sec[..cnf_text.len()].copy_from_slice(cnf_text);
        iso
    }

    #[test]
    fn chd_v5_dvd_roundtrip_matches_iso_and_extracts_system_cnf() {
        let raw_iso = build_synthetic_iso_24();
        let mut ref_iso = IsoImage::from_reader(Cursor::new(raw_iso.clone())).expect("ref iso");

        let chd_bytes = build_uncompressed_chd_v5(
            &raw_iso,
            4 * USER_SECTOR_SIZE as u32,
            USER_SECTOR_SIZE as u32,
            &[(DVD_METADATA_TAG.to_be_bytes(), b"DVD")],
        );

        let mut chd_img =
            ChdImage::from_reader(Cursor::new(chd_bytes)).expect("open synthetic DVD CHD");
        assert_eq!(chd_img.disc_type(), DiscType::Ps2Dvd);
        assert_eq!(chd_img.sector_size(), USER_SECTOR_SIZE);
        assert_eq!(chd_img.sector_count(), 24);

        for lsn in 0..24 {
            let mut exp = [0u8; USER_SECTOR_SIZE];
            let mut got = [0u8; USER_SECTOR_SIZE];
            ref_iso.read_user_sector(lsn, &mut exp).expect("ref read");
            chd_img.read_user_sector(lsn, &mut got).expect("chd read");
            assert_eq!(got, exp, "DVD CHD sector {lsn} mismatch");
        }

        let mut framed_exp = [0u8; DVD_FRAMED_SECTOR_SIZE];
        let mut framed_got = [0u8; DVD_FRAMED_SECTOR_SIZE];
        assert_eq!(
            ref_iso
                .read_raw_sector(16, &mut framed_exp)
                .expect("ref raw"),
            DVD_FRAMED_SECTOR_SIZE
        );
        assert_eq!(
            chd_img
                .read_raw_sector(16, &mut framed_got)
                .expect("chd raw"),
            DVD_FRAMED_SECTOR_SIZE
        );
        assert_eq!(framed_got, framed_exp);

        let vol = parse_pvd(&mut chd_img).expect("parse PVD from DVD CHD");
        let entry = find_file(&mut chd_img, &vol, "SYSTEM.CNF;1").expect("find SYSTEM.CNF");
        let cnf_raw = read_file(&mut chd_img, &entry, MAX_SYSTEM_CNF_BYTES).expect("read CNF");
        let parsed = parse_system_cnf(&String::from_utf8_lossy(&cnf_raw));
        assert_eq!(parsed.serial.as_deref(), Some("SLES-50123"));
    }

    #[test]
    fn chd_v5_cd_mode2_xa_and_cdda_track_alignment_and_byteswap_work() {
        // Track 1: 21 MODE2_RAW frames (padded to 24 physical frames in CHD stream).
        // Track 2: 2 AUDIO frames (big-endian PCM in CHD -> byte-swapped to LE on raw read).
        let raw_iso = build_synthetic_iso_24();
        let t1_frames = 21usize;
        let t1_padded = (t1_frames + 3) & !3; // 24 physical frames
        let t2_frames = 2usize;

        let mut chd_stream = Vec::with_capacity((t1_padded + t2_frames) * CHD_CD_FRAME_SIZE);
        for lsn in 0..t1_frames {
            let mut unit = [0u8; CHD_CD_FRAME_SIZE];
            // Mode 2 XA Form 1 header: sync (12 B) + MSF/mode (4 B) + subheader (8 B) + 2048 B user
            unit[0..12].copy_from_slice(&[
                0x00, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0x00,
            ]);
            unit[15] = 0x02;
            unit[24..24 + USER_SECTOR_SIZE]
                .copy_from_slice(&raw_iso[lsn * USER_SECTOR_SIZE..(lsn + 1) * USER_SECTOR_SIZE]);
            chd_stream.extend_from_slice(&unit);
        }
        // 3 padding frames between track 1 (21) and track 2 (starting at physical frame 24).
        chd_stream.resize(t1_padded * CHD_CD_FRAME_SIZE, 0);
        // Track 2: 2 CDDA frames storing big-endian 0x1234, 0xABCD repeating.
        for f in 0..t2_frames {
            let mut unit = [0u8; CHD_CD_FRAME_SIZE];
            let hi = 0x12u8.wrapping_add(f as u8);
            let lo = 0x34u8.wrapping_add(f as u8);
            for pair in unit[..RAW_CD_SECTOR_SIZE].as_chunks_mut::<2>().0 {
                pair[0] = hi;
                pair[1] = lo;
            }
            chd_stream.extend_from_slice(&unit);
        }

        let track1_meta = format!(
            "TRACK:1 TYPE:MODE2_RAW SUBTYPE:NONE FRAMES:{t1_frames} PREGAP:0 PGTYPE:MODE1 PGSUB:NONE POSTGAP:0\0"
        );
        let track2_meta = format!(
            "TRACK:2 TYPE:AUDIO SUBTYPE:NONE FRAMES:{t2_frames} PREGAP:0 PGTYPE:MODE1 PGSUB:NONE POSTGAP:0\0"
        );
        let chd_bytes = build_uncompressed_chd_v5(
            &chd_stream,
            (8 * CHD_CD_FRAME_SIZE) as u32,
            CHD_CD_FRAME_SIZE as u32,
            &[
                (*b"CHT2", track1_meta.as_bytes()),
                (*b"CHT2", track2_meta.as_bytes()),
            ],
        );

        let mut chd_img = ChdImage::from_reader(Cursor::new(chd_bytes)).expect("open CD CHD");
        assert_eq!(chd_img.disc_type(), DiscType::Ps2Cdda);
        assert_eq!(chd_img.sector_size(), RAW_CD_SECTOR_SIZE);
        assert_eq!(chd_img.sector_count(), (t1_frames + t2_frames) as u32);

        // Verify ISO9660 PVD & SYSTEM.CNF extraction from Mode 2 XA Track 1.
        let vol = parse_pvd(&mut chd_img).expect("parse CD CHD PVD");
        let entry = find_file(&mut chd_img, &vol, "SYSTEM.CNF;1").expect("find SYSTEM.CNF");
        let cnf_raw = read_file(&mut chd_img, &entry, MAX_SYSTEM_CNF_BYTES).expect("read CNF");
        let parsed = parse_system_cnf(&String::from_utf8_lossy(&cnf_raw));
        assert_eq!(parsed.serial.as_deref(), Some("SLES-50123"));

        // Verify Track 2 logical LSN 21 maps to physical frame 24 and byte-swaps BE -> LE PCM!
        let mut audio_raw = [0u8; RAW_CD_SECTOR_SIZE];
        let n = chd_img
            .read_raw_sector(t1_frames as u32, &mut audio_raw)
            .expect("read CDDA frame");
        assert_eq!(n, RAW_CD_SECTOR_SIZE);
        assert_eq!(&audio_raw[0..4], &[0x34, 0x12, 0x34, 0x12]);

        let n2 = chd_img
            .read_raw_sector((t1_frames + 1) as u32, &mut audio_raw)
            .expect("read second CDDA frame");
        assert_eq!(n2, RAW_CD_SECTOR_SIZE);
        assert_eq!(&audio_raw[0..4], &[0x35, 0x13, 0x35, 0x13]);
    }

    #[test]
    #[ignore = "local-only compressed CHD vs source ISO parity test; set PS2_TEST_CHD_PATH and PS2_TEST_ISO_PATH pointing into gitignored local/ and run with --release -- --ignored"]
    fn local_compressed_chd_matches_source_iso_sector_by_sector() {
        let chd_path = std::env::var_os("PS2_TEST_CHD_PATH")
            .expect("PS2_TEST_CHD_PATH must point to a local chdman-converted .chd file");
        let iso_path = std::env::var_os("PS2_TEST_ISO_PATH")
            .expect("PS2_TEST_ISO_PATH must point to the corresponding source .iso file");

        let mut chd_img = ChdImage::open(Path::new(&chd_path)).expect("open local compressed CHD");
        let mut iso_img = IsoImage::open(Path::new(&iso_path)).expect("open local source ISO");

        assert_eq!(chd_img.disc_type(), iso_img.disc_type());
        assert_eq!(chd_img.sector_size(), iso_img.sector_size());
        assert_eq!(chd_img.sector_count(), iso_img.sector_count());

        let total_sectors = iso_img.sector_count();
        assert!(total_sectors > 0, "source ISO must contain >= 1 sector");
        let max_sectors = std::env::var("PS2_TEST_CHD_MAX_SECTORS")
            .ok()
            .and_then(|s| s.parse::<u32>().ok())
            .filter(|&n| n > 0)
            .map_or(total_sectors, |n| n.min(total_sectors));

        let mut chd_sec = [0u8; USER_SECTOR_SIZE];
        let mut iso_sec = [0u8; USER_SECTOR_SIZE];
        for lsn in 0..max_sectors {
            iso_img
                .read_user_sector(lsn, &mut iso_sec)
                .unwrap_or_else(|e| panic!("ISO read_user_sector({lsn}) failed: {e}"));
            chd_img
                .read_user_sector(lsn, &mut chd_sec)
                .unwrap_or_else(|e| panic!("CHD read_user_sector({lsn}) failed: {e}"));
            assert_eq!(
                chd_sec, iso_sec,
                "compressed CHD user sector {lsn} diverged from source ISO"
            );
        }

        // Spot-check raw framed DVD/CD reads at start, PVD (LSN 16), and final checked sector.
        let mut chd_raw = [0u8; RAW_CD_SECTOR_SIZE];
        let mut iso_raw = [0u8; RAW_CD_SECTOR_SIZE];
        for lsn in [0u32, 16.min(max_sectors - 1), max_sectors - 1] {
            let n_iso = iso_img
                .read_raw_sector(lsn, &mut iso_raw)
                .unwrap_or_else(|e| panic!("ISO read_raw_sector({lsn}) failed: {e}"));
            let n_chd = chd_img
                .read_raw_sector(lsn, &mut chd_raw)
                .unwrap_or_else(|e| panic!("CHD read_raw_sector({lsn}) failed: {e}"));
            assert_eq!(n_chd, n_iso, "raw sector byte count mismatch at LSN {lsn}");
            assert_eq!(
                &chd_raw[..n_chd],
                &iso_raw[..n_iso],
                "compressed CHD raw sector {lsn} diverged from source ISO"
            );
        }

        // Verify ISO9660 boot metadata + boot ELF entry/CRC-32 parity.
        let iso_meta = crate::iso9660::inspect_disc_boot_metadata(&mut iso_img);
        let chd_meta = crate::iso9660::inspect_disc_boot_metadata(&mut chd_img);
        assert_eq!(chd_meta.boot_elf_entry_pc, iso_meta.boot_elf_entry_pc);
        assert_eq!(chd_meta.boot_elf_crc32, iso_meta.boot_elf_crc32);
    }
}

//! Unified random-access [`DiscImage`] trait, 2048-byte `IsoImage` reader, bounded sector cache,
//! and disc-type auto-detection.
//!
//! Primary clean-room sources (`FETCHED`):
//! - `ps2tek` (`local/ps2tek/index.html` L3219–3235, L3295–3308): `0x1F40_200F` disc type codes
//!   and 2064-byte `ReadDvd` sector header framing (`[vol+0x20, be24(lsn-vol_start+0x30000), 0;8,
//!   data;2048, 0;4]`).
//! - `Play!` (`BSD-2-Clause`, `Source/OpticalMedia.cpp` L1–160): single-layer DVD ceiling
//!   (`2,295,104` sectors) and dual-layer secondary PVD scan starting at 35% of disc size.

use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;

use crate::cue::BinCueImage;
use crate::iso9660::{find_file, parse_pvd, parse_system_cnf, read_file, MAX_SYSTEM_CNF_BYTES};
use crate::CdvdError;

/// Standard ISO / DVD user-data sector size (`2048` bytes).
pub const USER_SECTOR_SIZE: usize = 2048;

/// Framed DVD sector size returned by N-cmd `0x08 ReadDvd` (`ps2tek` L3301, `FETCHED`).
pub const DVD_FRAMED_SECTOR_SIZE: usize = 2064;

/// Maximum sector count of a single-layer DVD-5 (`Play!` `OpticalMedia.cpp` L5, `FETCHED`).
pub const DVD_SINGLE_LAYER_MAX_SECTORS: u32 = 2_295_104;

/// Bounded capacity (in 2048-byte sectors) of [`CachedDiscImage`] (`64 * 2 KiB = 128 KiB`).
pub const MAX_CACHED_SECTORS: usize = 64;

/// Maximum sectors scanned when locating a DVD-9 Layer 1 Primary Volume Descriptor.
const MAX_DUAL_LAYER_SCAN_SECTORS: u32 = 2_000_000;

/// PlayStation 2 `0x1F40_200F` (`CDVDreg_TYPE`) media type codes (`ps2tek` L3221–3234 & `ps2sdk`
/// `common/include/libcdvd-common.h`, `FETCHED`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub enum DiscType {
    /// `0x00` — No disc inserted.
    #[default]
    NoDisc = 0x00,
    /// `0x01` — Detecting disc type.
    Detecting = 0x01,
    /// `0x02` — Detecting CD.
    DetectingCd = 0x02,
    /// `0x03` — Detecting single-layer DVD.
    DetectingDvd = 0x03,
    /// `0x04` — Detecting dual-layer DVD.
    DetectingDvdDl = 0x04,
    /// `0x05` — Unknown disc type.
    Unknown = 0x05,
    /// `0x10` — PlayStation 1 CD.
    PsxCd = 0x10,
    /// `0x11` — PlayStation 1 CD with CDDA tracks.
    PsxCdda = 0x11,
    /// `0x12` — PlayStation 2 CD.
    Ps2Cd = 0x12,
    /// `0x13` — PlayStation 2 CD with CDDA tracks.
    Ps2Cdda = 0x13,
    /// `0x14` — PlayStation 2 DVD.
    Ps2Dvd = 0x14,
    /// `0xFC` — DVD-VR.
    DvdVr = 0xFC,
    /// `0xFD` — Audio CD (CDDA).
    Cdda = 0xFD,
    /// `0xFE` — DVD-Video movie disc.
    DvdV = 0xFE,
    /// `0xFF` — Illegal media.
    Illegal = 0xFF,
}

impl DiscType {
    /// Raw register byte exposed at `0x1F40_200F`.
    #[inline]
    pub const fn as_u8(self) -> u8 {
        self as u8
    }

    /// Returns `true` if this media type represents a DVD disc.
    #[inline]
    pub const fn is_dvd(self) -> bool {
        matches!(self, Self::Ps2Dvd | Self::DvdV | Self::DvdVr)
    }

    /// Returns `true` if a disc is present (i.e., not `NoDisc`).
    #[inline]
    pub const fn is_present(self) -> bool {
        !matches!(self, Self::NoDisc)
    }
}

/// Platform-independent random-access optical disc image abstraction.
///
/// Compressed formats (`.cso`, `.chd`) will implement this trait in Phase 3a Step 2 without
/// modifying `CdvdController` or `ps2-core`.
pub trait DiscImage: Send {
    /// Media type reported at `0x1F40_200F`.
    fn disc_type(&self) -> DiscType;
    /// Native backing sector size (`2048` for DVD/ISO, `2352` for raw CD).
    fn sector_size(&self) -> usize;
    /// Total readable sectors in this image.
    fn sector_count(&self) -> u32;
    /// Starting LSN of Layer 1 on a dual-layer DVD-9 (`None` for single-layer/CD).
    fn layer1_start_lsn(&self) -> Option<u32>;
    /// Read a 2048-byte user data sector at logical sector number `lsn`.
    fn read_user_sector(
        &mut self,
        lsn: u32,
        out: &mut [u8; USER_SECTOR_SIZE],
    ) -> Result<(), CdvdError>;
    /// Read a raw/framed sector (`2352` B for CD, `2064` B for DVD, or `2048` B fallback).
    fn read_raw_sector(&mut self, lsn: u32, out: &mut [u8]) -> Result<usize, CdvdError>;
}

/// Format a 2064-byte `ReadDvd` (`0x08`) framed sector per `ps2tek` L3303–3307 (`FETCHED`).
pub fn frame_dvd_sector(
    lsn: u32,
    layer1_start: Option<u32>,
    user_data: &[u8; USER_SECTOR_SIZE],
    out: &mut [u8; DVD_FRAMED_SECTOR_SIZE],
) {
    let (volume_num, rel_lsn) = match layer1_start {
        Some(l1) if lsn >= l1 => (1u8, lsn - l1),
        _ => (0u8, lsn),
    };
    let psn = rel_lsn.wrapping_add(0x0003_0000);
    out[0] = volume_num.wrapping_add(0x20);
    out[1] = ((psn >> 16) & 0xFF) as u8;
    out[2] = ((psn >> 8) & 0xFF) as u8;
    out[3] = (psn & 0xFF) as u8;
    out[4..12].fill(0);
    out[12..12 + USER_SECTOR_SIZE].copy_from_slice(user_data);
    out[12 + USER_SECTOR_SIZE..DVD_FRAMED_SECTOR_SIZE].fill(0);
}

/// Uncompressed 2048-byte/sector `.iso` disc image reader (DVD-5, DVD-9, or cooked CD).
pub struct IsoImage<R: Read + Seek + Send> {
    reader: R,
    sector_count: u32,
    layer1_start: Option<u32>,
    disc_type: DiscType,
}

impl IsoImage<File> {
    /// Open an uncompressed `.iso` file from disk.
    pub fn open(path: &Path) -> Result<Self, CdvdError> {
        let file = File::open(path)?;
        Self::from_reader(file)
    }
}

impl<R: Read + Seek + Send> IsoImage<R> {
    /// Construct an `IsoImage` over any `Read + Seek` stream (e.g. `File` or `Cursor<Vec<u8>>`).
    pub fn from_reader(mut reader: R) -> Result<Self, CdvdError> {
        let byte_len = reader.seek(SeekFrom::End(0))?;
        let sector_count = (byte_len / USER_SECTOR_SIZE as u64).min(u64::from(u32::MAX)) as u32;
        let layer1_start = detect_dvd_layer1(&mut reader, sector_count)?;
        Ok(Self {
            reader,
            sector_count,
            layer1_start,
            disc_type: DiscType::Ps2Dvd,
        })
    }

    /// Override detected [`DiscType`] (e.g. after checking `SYSTEM.CNF`).
    pub fn set_disc_type(&mut self, disc_type: DiscType) {
        self.disc_type = disc_type;
    }
}

fn detect_dvd_layer1<R: Read + Seek>(
    reader: &mut R,
    sector_count: u32,
) -> Result<Option<u32>, CdvdError> {
    if sector_count <= DVD_SINGLE_LAYER_MAX_SECTORS {
        return Ok(None);
    }
    // Heuristic from `Play!` `Source/OpticalMedia.cpp` L125–155 (`FETCHED`):
    // start scanning at 35% of image size for the secondary ISO9660 PVD (`\x01CD001\x01`).
    let start_lba = ((u64::from(sector_count) * 7) / 20) as u32;
    let end_lba = sector_count.min(start_lba.saturating_add(MAX_DUAL_LAYER_SCAN_SECTORS));
    let mut header = [0u8; 7];
    for lba in start_lba..end_lba {
        reader.seek(SeekFrom::Start(u64::from(lba) * USER_SECTOR_SIZE as u64))?;
        reader.read_exact(&mut header)?;
        if header == [0x01, b'C', b'D', b'0', b'0', b'1', 0x01] && lba >= 16 {
            return Ok(Some(lba - 16));
        }
    }
    Ok(None)
}

impl<R: Read + Seek + Send> DiscImage for IsoImage<R> {
    fn disc_type(&self) -> DiscType {
        self.disc_type
    }

    fn sector_size(&self) -> usize {
        USER_SECTOR_SIZE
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
        self.reader
            .seek(SeekFrom::Start(u64::from(lsn) * USER_SECTOR_SIZE as u64))?;
        self.reader.read_exact(out)?;
        Ok(())
    }

    fn read_raw_sector(&mut self, lsn: u32, out: &mut [u8]) -> Result<usize, CdvdError> {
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
}

/// Fixed-capacity direct-mapped sector cache wrapping any [`DiscImage`].
pub struct CachedDiscImage<D: DiscImage> {
    inner: D,
    tags: [Option<u32>; MAX_CACHED_SECTORS],
    sectors: Box<[[u8; USER_SECTOR_SIZE]; MAX_CACHED_SECTORS]>,
}

impl<D: DiscImage> CachedDiscImage<D> {
    /// Wrap `inner` in a bounded 64-sector (`128 KiB`) user-sector cache.
    pub fn new(inner: D) -> Self {
        Self {
            inner,
            tags: [None; MAX_CACHED_SECTORS],
            sectors: vec![[0u8; USER_SECTOR_SIZE]; MAX_CACHED_SECTORS]
                .into_boxed_slice()
                .try_into()
                .unwrap_or_else(|_| unreachable!("vec length matches MAX_CACHED_SECTORS")),
        }
    }
}

impl<D: DiscImage> DiscImage for CachedDiscImage<D> {
    fn disc_type(&self) -> DiscType {
        self.inner.disc_type()
    }

    fn sector_size(&self) -> usize {
        self.inner.sector_size()
    }

    fn sector_count(&self) -> u32 {
        self.inner.sector_count()
    }

    fn layer1_start_lsn(&self) -> Option<u32> {
        self.inner.layer1_start_lsn()
    }

    fn read_user_sector(
        &mut self,
        lsn: u32,
        out: &mut [u8; USER_SECTOR_SIZE],
    ) -> Result<(), CdvdError> {
        let slot = (lsn as usize) & (MAX_CACHED_SECTORS - 1);
        if self.tags[slot] == Some(lsn) {
            out.copy_from_slice(&self.sectors[slot]);
            return Ok(());
        }
        self.inner.read_user_sector(lsn, out)?;
        self.sectors[slot].copy_from_slice(out);
        self.tags[slot] = Some(lsn);
        Ok(())
    }

    fn read_raw_sector(&mut self, lsn: u32, out: &mut [u8]) -> Result<usize, CdvdError> {
        self.inner.read_raw_sector(lsn, out)
    }
}

/// Refine a disc's [`DiscType`] by inspecting its ISO9660 `SYSTEM.CNF` (`BOOT2` vs `BOOT`).
fn classify_disc_type(disc: &mut dyn DiscImage, default_type: DiscType) -> DiscType {
    let Ok(vol) = parse_pvd(disc) else {
        return default_type;
    };
    let Ok(entry) = find_file(disc, &vol, "SYSTEM.CNF;1") else {
        return default_type;
    };
    let Ok(raw) = read_file(disc, &entry, MAX_SYSTEM_CNF_BYTES) else {
        return default_type;
    };
    let cnf = parse_system_cnf(&String::from_utf8_lossy(&raw));
    if cnf.boot2.is_some() {
        if disc.sector_size() == USER_SECTOR_SIZE {
            // Cooked 2048-byte image: <= 360,000 sectors (~737 MB) could be PS2 CD or DVD;
            // default to PS2 DVD for `.iso` unless explicitly `.bin`/`.cue`.
            default_type
        } else if default_type == DiscType::Ps2Cdda {
            DiscType::Ps2Cdda
        } else {
            DiscType::Ps2Cd
        }
    } else if cnf.boot.is_some() {
        DiscType::PsxCd
    } else {
        default_type
    }
}

/// Open an uncompressed `.iso`, `.cue`, or `.bin` disc image from disk, auto-detecting its sector
/// geometry and PlayStation disc type.
pub fn open_disc_image(path: &Path) -> Result<Box<dyn DiscImage>, CdvdError> {
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();

    match ext.as_str() {
        "cue" => {
            let mut img = BinCueImage::open_cue(path)?;
            let default_type = img.disc_type();
            let detected = classify_disc_type(&mut img, default_type);
            img.set_disc_type(detected);
            Ok(Box::new(CachedDiscImage::new(img)))
        }
        "bin" => {
            let file = File::open(path)?;
            let mut img = BinCueImage::from_raw_bin(file)?;
            let default_type = img.disc_type();
            let detected = classify_disc_type(&mut img, default_type);
            img.set_disc_type(detected);
            Ok(Box::new(CachedDiscImage::new(img)))
        }
        _ => {
            let mut img = IsoImage::open(path)?;
            let detected = classify_disc_type(&mut img, DiscType::Ps2Dvd);
            img.set_disc_type(detected);
            Ok(Box::new(CachedDiscImage::new(img)))
        }
    }
}

#[cfg(test)]
mod tests {
    use std::io::Cursor;

    use super::*;

    #[test]
    fn dvd_framing_and_sector_cache_match_ps2tek() {
        let mut raw = vec![0u8; 4 * USER_SECTOR_SIZE];
        raw[2 * USER_SECTOR_SIZE] = 0xAA;
        raw[3 * USER_SECTOR_SIZE - 1] = 0x55;

        let iso = IsoImage::from_reader(Cursor::new(raw)).expect("create ISO");
        let mut cached = CachedDiscImage::new(iso);

        let mut user = [0u8; USER_SECTOR_SIZE];
        cached.read_user_sector(2, &mut user).expect("first read");
        assert_eq!(user[0], 0xAA);
        assert_eq!(user[USER_SECTOR_SIZE - 1], 0x55);

        // Second read hits cache cleanly.
        let mut user2 = [0u8; USER_SECTOR_SIZE];
        cached.read_user_sector(2, &mut user2).expect("cached read");
        assert_eq!(user, user2);

        // Raw read produces 2064-byte DVD header + payload + 4 zero EDC bytes.
        let mut framed = [0u8; DVD_FRAMED_SECTOR_SIZE];
        let n = cached.read_raw_sector(2, &mut framed).expect("raw read");
        assert_eq!(n, DVD_FRAMED_SECTOR_SIZE);
        assert_eq!(framed[0], 0x20); // volume 0 + 0x20
        assert_eq!(&framed[1..4], &[0x03, 0x00, 0x02]); // 0x30000 + 2 big-endian
        assert_eq!(framed[12], 0xAA);
        assert_eq!(framed[12 + USER_SECTOR_SIZE - 1], 0x55);
        assert_eq!(&framed[12 + USER_SECTOR_SIZE..], &[0, 0, 0, 0]);

        // Out-of-bounds read fails cleanly.
        assert!(matches!(
            cached.read_user_sector(4, &mut user),
            Err(CdvdError::SectorOutOfRange { lsn: 4, count: 4 })
        ));
    }
}

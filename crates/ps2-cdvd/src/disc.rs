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

/// Contiguous chunk size (512 sectors = 1 MiB) used by the DVD-9 fallback scan to avoid per-sector seeks.
const DUAL_LAYER_SCAN_CHUNK_SECTORS: usize = 512;

/// ISO9660 Primary Volume Descriptor magic signature (`\x01CD001\x01`).
const ISO9660_PVD_MAGIC: [u8; 7] = [0x01, b'C', b'D', b'0', b'0', b'1', 0x01];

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

/// Generic DVD-9 Layer-1 PVD detector over any sector reader closure (shared by `CsoImage` and `ChdImage`).
#[cfg(any(feature = "cso", feature = "chd"))]
pub(crate) fn detect_dvd_layer1_via_reader<F>(
    sector_count: u32,
    mut read_sector: F,
) -> Result<Option<u32>, CdvdError>
where
    F: FnMut(u32, &mut [u8; USER_SECTOR_SIZE]) -> Result<(), CdvdError>,
{
    if sector_count <= DVD_SINGLE_LAYER_MAX_SECTORS {
        return Ok(None);
    }

    let mut sector = [0u8; USER_SECTOR_SIZE];
    read_sector(16, &mut sector)?;
    if sector[0..7] == ISO9660_PVD_MAGIC {
        let l0_size = u32::from_le_bytes([sector[80], sector[81], sector[82], sector[83]]);
        if l0_size >= 16 && u64::from(l0_size) + 16 < u64::from(sector_count) {
            read_sector(l0_size + 16, &mut sector)?;
            if sector[0..7] == ISO9660_PVD_MAGIC {
                return Ok(Some(l0_size));
            }
        }
    }

    let start_lba = ((u64::from(sector_count) * 7) / 20) as u32;
    let end_lba = sector_count.min(start_lba.saturating_add(MAX_DUAL_LAYER_SCAN_SECTORS));
    for lba in start_lba..end_lba {
        read_sector(lba, &mut sector)?;
        if sector[0..7] == ISO9660_PVD_MAGIC && lba >= 16 {
            return Ok(Some(lba - 16));
        }
    }
    Ok(None)
}

fn detect_dvd_layer1<R: Read + Seek>(
    reader: &mut R,
    sector_count: u32,
) -> Result<Option<u32>, CdvdError> {
    if sector_count <= DVD_SINGLE_LAYER_MAX_SECTORS {
        return Ok(None);
    }

    // Fast O(1) path: inspect the Layer-0 ISO9660 PVD at LSN 16 for its little-endian
    // `volume_space_size` (bytes 80..84), then probe `l0_size + 16` directly (2 syscalls).
    let mut l0_pvd = [0u8; 84];
    reader.seek(SeekFrom::Start(16 * USER_SECTOR_SIZE as u64))?;
    reader.read_exact(&mut l0_pvd)?;
    if l0_pvd[0..7] == ISO9660_PVD_MAGIC {
        let l0_size = u32::from_le_bytes([l0_pvd[80], l0_pvd[81], l0_pvd[82], l0_pvd[83]]);
        if l0_size >= 16 && u64::from(l0_size) + 16 < u64::from(sector_count) {
            let cand_pvd_lba = l0_size + 16;
            let mut l1_hdr = [0u8; 7];
            reader.seek(SeekFrom::Start(
                u64::from(cand_pvd_lba) * USER_SECTOR_SIZE as u64,
            ))?;
            reader.read_exact(&mut l1_hdr)?;
            if l1_hdr == ISO9660_PVD_MAGIC {
                return Ok(Some(l0_size));
            }
        }
    }

    // Fallback heuristic from `Play!` `Source/OpticalMedia.cpp` L125–155 (`FETCHED`):
    // scan starting at 35% of image size using contiguous 1 MiB chunk reads (single seek).
    let start_lba = ((u64::from(sector_count) * 7) / 20) as u32;
    let end_lba = sector_count.min(start_lba.saturating_add(MAX_DUAL_LAYER_SCAN_SECTORS));
    if start_lba >= end_lba {
        return Ok(None);
    }

    reader.seek(SeekFrom::Start(
        u64::from(start_lba) * USER_SECTOR_SIZE as u64,
    ))?;
    let mut chunk_buf = vec![0u8; DUAL_LAYER_SCAN_CHUNK_SECTORS * USER_SECTOR_SIZE];
    let mut cur_lba = start_lba;
    while cur_lba < end_lba {
        let batch = ((end_lba - cur_lba) as usize).min(DUAL_LAYER_SCAN_CHUNK_SECTORS);
        let byte_len = batch * USER_SECTOR_SIZE;
        reader.read_exact(&mut chunk_buf[..byte_len])?;
        for i in 0..batch {
            let off = i * USER_SECTOR_SIZE;
            if chunk_buf[off..off + 7] == ISO9660_PVD_MAGIC {
                let found_lba = cur_lba + i as u32;
                if found_lba >= 16 {
                    return Ok(Some(found_lba - 16));
                }
            }
        }
        cur_lba += batch as u32;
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
        if self.inner.sector_size() == USER_SECTOR_SIZE {
            if out.len() < USER_SECTOR_SIZE {
                return Err(CdvdError::BufferTooSmall {
                    actual: out.len(),
                    required: USER_SECTOR_SIZE,
                });
            }
            let mut user = [0u8; USER_SECTOR_SIZE];
            self.read_user_sector(lsn, &mut user)?;
            if self.inner.disc_type().is_dvd() && out.len() >= DVD_FRAMED_SECTOR_SIZE {
                let mut framed = [0u8; DVD_FRAMED_SECTOR_SIZE];
                frame_dvd_sector(lsn, self.inner.layer1_start_lsn(), &user, &mut framed);
                out[..DVD_FRAMED_SECTOR_SIZE].copy_from_slice(&framed);
                Ok(DVD_FRAMED_SECTOR_SIZE)
            } else {
                out[..USER_SECTOR_SIZE].copy_from_slice(&user);
                Ok(USER_SECTOR_SIZE)
            }
        } else {
            self.inner.read_raw_sector(lsn, out)
        }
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

/// Open an optical disc image (`.iso`, `.cue`, `.bin`, `.cso`, `.zso`, or `.chd`) from disk,
/// auto-detecting its sector geometry and PlayStation disc type.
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
        "cso" | "zso" => {
            #[cfg(feature = "cso")]
            {
                let mut img = crate::cso::CsoImage::open(path)?;
                let detected = classify_disc_type(&mut img, DiscType::Ps2Dvd);
                img.set_disc_type(detected);
                Ok(Box::new(CachedDiscImage::new(img)))
            }
            #[cfg(not(feature = "cso"))]
            {
                Err(CdvdError::UnsupportedCodec {
                    format: "CSO/ZSO",
                    feature: "cso",
                })
            }
        }
        "chd" => {
            #[cfg(feature = "chd")]
            {
                let mut img = crate::chd::ChdImage::open(path)?;
                let default_type = img.disc_type();
                let detected = classify_disc_type(&mut img, default_type);
                img.set_disc_type(detected);
                Ok(Box::new(CachedDiscImage::new(img)))
            }
            #[cfg(not(feature = "chd"))]
            {
                Err(CdvdError::UnsupportedCodec {
                    format: "CHD",
                    feature: "chd",
                })
            }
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

    struct CountingDisc<D: DiscImage> {
        inner: D,
        user_reads: usize,
        raw_reads: usize,
    }

    impl<D: DiscImage> DiscImage for CountingDisc<D> {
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
            self.user_reads += 1;
            self.inner.read_user_sector(lsn, out)
        }
        fn read_raw_sector(&mut self, lsn: u32, out: &mut [u8]) -> Result<usize, CdvdError> {
            self.raw_reads += 1;
            self.inner.read_raw_sector(lsn, out)
        }
    }

    #[test]
    fn cached_disc_image_read_raw_sector_hits_cache_and_matches_iso_framing() {
        let mut raw = vec![0u8; 4 * USER_SECTOR_SIZE];
        raw[USER_SECTOR_SIZE] = 0x12;
        raw[USER_SECTOR_SIZE + 1] = 0x34;
        raw[2 * USER_SECTOR_SIZE - 1] = 0x99;

        let mut direct_iso = IsoImage::from_reader(Cursor::new(raw.clone())).expect("direct ISO");
        let mut expected_framed = [0u8; DVD_FRAMED_SECTOR_SIZE];
        assert_eq!(
            direct_iso
                .read_raw_sector(1, &mut expected_framed)
                .expect("direct raw read"),
            DVD_FRAMED_SECTOR_SIZE
        );

        let counting = CountingDisc {
            inner: IsoImage::from_reader(Cursor::new(raw)).expect("wrapped ISO"),
            user_reads: 0,
            raw_reads: 0,
        };
        let mut cached = CachedDiscImage::new(counting);

        let mut framed1 = [0u8; DVD_FRAMED_SECTOR_SIZE];
        let mut framed2 = [0u8; DVD_FRAMED_SECTOR_SIZE];
        assert_eq!(
            cached.read_raw_sector(1, &mut framed1).expect("first raw"),
            DVD_FRAMED_SECTOR_SIZE
        );
        assert_eq!(
            cached.read_raw_sector(1, &mut framed2).expect("second raw"),
            DVD_FRAMED_SECTOR_SIZE
        );
        assert_eq!(framed1, expected_framed);
        assert_eq!(framed2, expected_framed);
        assert_eq!(
            cached.inner.user_reads, 1,
            "second read_raw_sector must hit cache"
        );
        assert_eq!(
            cached.inner.raw_reads, 0,
            "2048-byte DVD read_raw_sector must route through user cache, not bypass it"
        );
    }

    struct SparseVirtualDvd9 {
        sector_count: u32,
        pos: u64,
        l0_pvd_volume_size: Option<u32>,
        l1_start: u32,
        seeks: usize,
        reads: usize,
    }

    impl Read for SparseVirtualDvd9 {
        fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
            self.reads += 1;
            let total_bytes = u64::from(self.sector_count) * USER_SECTOR_SIZE as u64;
            if self.pos >= total_bytes {
                return Ok(0);
            }
            let avail = (total_bytes - self.pos).min(buf.len() as u64) as usize;
            buf[..avail].fill(0);

            let write_pvd =
                |dst: &mut [u8], base_pos: u64, target_lba: u32, vol_size: Option<u32>| {
                    let pvd_start = u64::from(target_lba) * USER_SECTOR_SIZE as u64;
                    let pvd_end = pvd_start + 84;
                    let range_end = base_pos + dst.len() as u64;
                    if base_pos < pvd_end && range_end > pvd_start {
                        let mut pvd = [0u8; 84];
                        pvd[0..7].copy_from_slice(&ISO9660_PVD_MAGIC);
                        if let Some(vs) = vol_size {
                            pvd[80..84].copy_from_slice(&vs.to_le_bytes());
                        }
                        let lo = base_pos.max(pvd_start);
                        let hi = range_end.min(pvd_end);
                        let src_off = (lo - pvd_start) as usize;
                        let dst_off = (lo - base_pos) as usize;
                        let len = (hi - lo) as usize;
                        dst[dst_off..dst_off + len].copy_from_slice(&pvd[src_off..src_off + len]);
                    }
                };

            if let Some(vs) = self.l0_pvd_volume_size {
                write_pvd(&mut buf[..avail], self.pos, 16, Some(vs));
            }
            write_pvd(&mut buf[..avail], self.pos, self.l1_start + 16, None);

            self.pos += avail as u64;
            Ok(avail)
        }
    }

    impl Seek for SparseVirtualDvd9 {
        fn seek(&mut self, style: SeekFrom) -> std::io::Result<u64> {
            self.seeks += 1;
            let total_bytes = u64::from(self.sector_count) * USER_SECTOR_SIZE as u64;
            let next = match style {
                SeekFrom::Start(n) => n as i128,
                SeekFrom::End(n) => total_bytes as i128 + n as i128,
                SeekFrom::Current(n) => self.pos as i128 + n as i128,
            };
            if next < 0 {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::InvalidInput,
                    "negative seek",
                ));
            }
            self.pos = next as u64;
            Ok(self.pos)
        }
    }

    #[test]
    fn detect_dvd_layer1_uses_o1_pvd_fast_path_and_chunked_fallback() {
        // 1. Standard DVD-9 where Layer-0 PVD volume_space_size directly points to Layer 1.
        let mut fast_disc = SparseVirtualDvd9 {
            sector_count: 3_000_000,
            pos: 0,
            l0_pvd_volume_size: Some(1_500_000),
            l1_start: 1_500_000,
            seeks: 0,
            reads: 0,
        };
        let fast_sectors = fast_disc.sector_count;
        let l1 = detect_dvd_layer1(&mut fast_disc, fast_sectors).expect("fast probe");
        assert_eq!(l1, Some(1_500_000));
        assert_eq!(fast_disc.seeks, 2);
        assert_eq!(fast_disc.reads, 2);

        // 2. Non-standard DVD-9 where Layer-0 PVD is absent: fallback uses 1 MiB chunks & single seek.
        let l1_fallback_target = 1_051_000; // right after 35% of 3,000,000 (= 1,050,000)
        let mut scan_disc = SparseVirtualDvd9 {
            sector_count: 3_000_000,
            pos: 0,
            l0_pvd_volume_size: None,
            l1_start: l1_fallback_target,
            seeks: 0,
            reads: 0,
        };
        let scan_sectors = scan_disc.sector_count;
        let l1 = detect_dvd_layer1(&mut scan_disc, scan_sectors).expect("chunked scan");
        assert_eq!(l1, Some(l1_fallback_target));
        assert_eq!(
            scan_disc.seeks, 2,
            "1 seek for L0 PVD + 1 seek for chunked scan"
        );
        assert!(
            scan_disc.reads <= 4,
            "chunked scan should take only a few 1 MiB reads, got {}",
            scan_disc.reads
        );
    }
}

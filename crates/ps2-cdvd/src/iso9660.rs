//! ISO9660 primary volume descriptor, directory lookup, `SYSTEM.CNF` parser, and IEEE CRC32.
//!
//! Primary clean-room sources (`FETCHED`):
//! - ISO/IEC 9660 standard (PVD at LSN 16, `"CD001"`, little-endian LBA/size fields, directory
//!   records padded on sector boundaries).
//! - `Play!` (`BSD-2-Clause`, `Source/ISO9660/ISO9660.cpp`, `Source/DiskUtils.cpp` L290–360):
//!   confirms `SYSTEM.CNF;1` `BOOT2` key format (`cdrom0:\SLUS_XXX.XX;1`) and serial normalization.

use crate::disc::{DiscImage, DiscType};
use crate::CdvdError;

/// Primary Volume Descriptor logical sector number (`ISO 9660`).
pub const ISO9660_PVD_LSN: u32 = 16;

/// Maximum directory path components traversed during lookup.
pub const MAX_PATH_DEPTH: usize = 16;

/// Maximum sectors scanned in a single ISO9660 directory.
pub const MAX_DIR_SECTORS: u32 = 256;

/// Maximum `SYSTEM.CNF` file size read from disc (`4 KiB`).
pub const MAX_SYSTEM_CNF_BYTES: usize = 4096;

/// Maximum boot ELF bytes hashed for `DiscBootMetadata::boot_elf_crc32` (`16 MiB`).
pub const MAX_BOOT_ELF_CRC_BYTES: usize = 16 * 1024 * 1024;

/// Maximum files accepted in a single root directory by [`build_iso9660_level1_image`].
pub const MAX_SYNTHETIC_ISO_FILES: usize = 64;

/// Minimum sector count emitted by [`build_iso9660_level1_image`] (`272` sectors = `544 KiB`),
/// placing the Type-L Path Table at `LSN 257` so retail PS2 `CDVDMAN` (`CD_newmedia`:
/// `case SCECdPS2DVD: ptsector = 257`, `ps2sdk` `cdvdman.c` L2857–2864, `FETCHED`) resolves
/// `SYSTEM.CNF;1` and boot ELFs cleanly alongside standard ISO9660 PVD pointers.
pub const MIN_SYNTHETIC_ISO_SECTORS: u32 = 272;

/// Parsed ISO9660 Primary Volume Descriptor metadata.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Iso9660Volume {
    /// Volume identifier string (trimmed ASCII, up to 32 bytes).
    pub volume_id: String,
    /// Total logical blocks reported by the PVD.
    pub volume_space_size: u32,
    /// Logical sector number of the root directory extent.
    pub root_lba: u32,
    /// Byte length of the root directory extent.
    pub root_size: u32,
}

/// Parsed ISO9660 directory entry.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Iso9660Entry {
    /// Entry filename (version suffix `;1` stripped).
    pub name: String,
    /// Starting logical block address (LSN) of the file or directory.
    pub lba: u32,
    /// Byte size of the file or directory.
    pub size: u32,
    /// `true` if this entry is a subdirectory.
    pub is_dir: bool,
}

/// Parsed PlayStation 2 `SYSTEM.CNF` metadata.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SystemCnf {
    /// `BOOT2` executable path (PS2 games, e.g. `cdrom0:\SLUS_200.62;1`).
    pub boot2: Option<String>,
    /// `BOOT` executable path (PS1 games).
    pub boot: Option<String>,
    /// `VER` software version string.
    pub ver: Option<String>,
    /// `VMODE` video mode (`NTSC` or `PAL`).
    pub vmode: Option<String>,
    /// Normalized game serial extracted from `BOOT2` or `BOOT` (e.g. `SLUS-20062`).
    pub serial: Option<String>,
}

/// Complete clean-room disc boot metadata extracted from any [`DiscImage`] (`ISO`, `BIN+CUE`,
/// `CSO`, `ZSO`, `CHD`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DiscBootMetadata {
    /// Media type reported at `0x1F40_200F`.
    pub disc_type: DiscType,
    /// Total readable sectors in the image.
    pub sector_count: u32,
    /// Layer-1 start LSN on dual-layer DVD-9 images, if detected.
    pub layer1_start_lsn: Option<u32>,
    /// Parsed ISO9660 Primary Volume Descriptor, if present at LSN `16`.
    pub volume: Option<Iso9660Volume>,
    /// Parsed `SYSTEM.CNF;1`, if present on the volume.
    pub system_cnf: Option<SystemCnf>,
    /// Resolved `BOOT2` (or `BOOT`) executable entry on the volume, if found.
    pub boot_elf_entry: Option<Iso9660Entry>,
    /// IEEE 802.3 CRC-32 of the `BOOT2`/`BOOT` executable (bounded to [`MAX_BOOT_ELF_CRC_BYTES`]).
    pub boot_elf_crc32: Option<u32>,
    /// Little-endian MIPS `ELF32` `e_entry` virtual address from the boot executable header, if valid.
    pub boot_elf_entry_pc: Option<u32>,
}

/// Parse the ISO9660 Primary Volume Descriptor at LSN `16`.
pub fn parse_pvd(disc: &mut dyn DiscImage) -> Result<Iso9660Volume, CdvdError> {
    let mut sector = [0u8; 2048];
    disc.read_user_sector(ISO9660_PVD_LSN, &mut sector)?;

    if sector[0] != 0x01 || &sector[1..6] != b"CD001" || sector[6] != 0x01 {
        return Err(CdvdError::InvalidIso9660(
            "missing ISO9660 Primary Volume Descriptor at LSN 16",
        ));
    }

    let volume_id = String::from_utf8_lossy(&sector[40..72])
        .trim_matches(|c: char| c.is_ascii_whitespace() || c == '\0')
        .to_owned();
    let volume_space_size = u32::from_le_bytes([sector[80], sector[81], sector[82], sector[83]]);

    // Root directory record begins at PVD offset 156 (minimum 34 bytes).
    let root_len = usize::from(sector[156]);
    if root_len < 34 || 156 + root_len > 2048 {
        return Err(CdvdError::InvalidIso9660("invalid root directory record"));
    }
    let root_lba = u32::from_le_bytes([sector[158], sector[159], sector[160], sector[161]]);
    let root_size = u32::from_le_bytes([sector[166], sector[167], sector[168], sector[169]]);

    Ok(Iso9660Volume {
        volume_id,
        volume_space_size,
        root_lba,
        root_size,
    })
}

/// Strip leading `cdrom0:`, slashes, and trailing `;1` version suffix from an ISO9660 path.
fn normalize_iso_component(raw: &str) -> &str {
    let no_ver = raw.split(';').next().unwrap_or(raw);
    no_ver.trim()
}

/// Locate a file or subdirectory inside an ISO9660 volume (case-insensitive, supports `/` or `\`,
/// optional `cdrom0:` prefix, and optional `;1` version suffix).
pub fn find_file(
    disc: &mut dyn DiscImage,
    volume: &Iso9660Volume,
    raw_path: &str,
) -> Result<Iso9660Entry, CdvdError> {
    let trimmed = raw_path.trim();
    let without_dev = if trimmed.len() >= 7 && trimmed[..7].eq_ignore_ascii_case("cdrom0:") {
        &trimmed[7..]
    } else if trimmed.len() >= 6 && trimmed[..6].eq_ignore_ascii_case("cdrom:") {
        &trimmed[6..]
    } else {
        trimmed
    };

    let components: Vec<&str> = without_dev
        .split(['/', '\\'])
        .filter(|s| !s.is_empty())
        .collect();
    if components.is_empty() || components.len() > MAX_PATH_DEPTH {
        return Err(CdvdError::FileNotFound(raw_path.to_owned()));
    }

    let mut cur_lba = volume.root_lba;
    let mut cur_size = volume.root_size;

    for (depth, comp) in components.iter().enumerate() {
        let want = normalize_iso_component(comp);
        let entry = search_directory(disc, cur_lba, cur_size, want)?
            .ok_or_else(|| CdvdError::FileNotFound(raw_path.to_owned()))?;
        if depth + 1 == components.len() {
            return Ok(entry);
        }
        if !entry.is_dir {
            return Err(CdvdError::FileNotFound(raw_path.to_owned()));
        }
        cur_lba = entry.lba;
        cur_size = entry.size;
    }

    Err(CdvdError::FileNotFound(raw_path.to_owned()))
}

fn search_directory(
    disc: &mut dyn DiscImage,
    dir_lba: u32,
    dir_size: u32,
    want_name: &str,
) -> Result<Option<Iso9660Entry>, CdvdError> {
    let total_sectors = dir_size.div_ceil(2048).min(MAX_DIR_SECTORS);
    let mut sector = [0u8; 2048];

    for sec_idx in 0..total_sectors {
        let lsn = dir_lba
            .checked_add(sec_idx)
            .ok_or(CdvdError::InvalidIso9660("directory LSN overflow"))?;
        disc.read_user_sector(lsn, &mut sector)?;

        let mut off = 0usize;
        while off < 2048 {
            let rec_len = usize::from(sector[off]);
            if rec_len == 0 {
                // Remaining bytes of this sector are zero padding; advance to next sector.
                break;
            }
            if rec_len < 34 || off + rec_len > 2048 {
                return Err(CdvdError::InvalidIso9660("corrupt directory record length"));
            }
            let name_len = usize::from(sector[off + 32]);
            if 33 + name_len > rec_len {
                return Err(CdvdError::InvalidIso9660("corrupt directory entry name"));
            }
            let name_bytes = &sector[off + 33..off + 33 + name_len];
            // Skip "." (0x00) and ".." (0x01) special entries.
            if !(name_len == 1 && (name_bytes[0] == 0x00 || name_bytes[0] == 0x01)) {
                let raw_name = String::from_utf8_lossy(name_bytes);
                let clean_name = normalize_iso_component(&raw_name);
                if clean_name.eq_ignore_ascii_case(want_name) {
                    let lba = u32::from_le_bytes([
                        sector[off + 2],
                        sector[off + 3],
                        sector[off + 4],
                        sector[off + 5],
                    ]);
                    let size = u32::from_le_bytes([
                        sector[off + 10],
                        sector[off + 11],
                        sector[off + 12],
                        sector[off + 13],
                    ]);
                    let flags = sector[off + 25];
                    return Ok(Some(Iso9660Entry {
                        name: clean_name.to_owned(),
                        lba,
                        size,
                        is_dir: (flags & 0x02) != 0,
                    }));
                }
            }
            off += rec_len;
        }
    }

    Ok(None)
}

/// Read up to `max_bytes` from an ISO9660 file entry.
pub fn read_file(
    disc: &mut dyn DiscImage,
    entry: &Iso9660Entry,
    max_bytes: usize,
) -> Result<Vec<u8>, CdvdError> {
    let target_len = (entry.size as usize).min(max_bytes);
    let mut out = Vec::with_capacity(target_len);
    let mut sector = [0u8; 2048];
    let sectors_needed = target_len.div_ceil(2048);

    for i in 0..sectors_needed {
        let lsn = entry
            .lba
            .checked_add(i as u32)
            .ok_or(CdvdError::InvalidIso9660("file LSN overflow"))?;
        disc.read_user_sector(lsn, &mut sector)?;
        let take = (target_len - out.len()).min(2048);
        out.extend_from_slice(&sector[..take]);
    }

    Ok(out)
}

/// Parse PlayStation 2 `SYSTEM.CNF` key-value pairs (`BOOT2`, `BOOT`, `VER`, `VMODE`).
pub fn parse_system_cnf(text: &str) -> SystemCnf {
    let mut cnf = SystemCnf::default();
    for line in text.lines().take(256) {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let Some((key, val)) = trimmed.split_once('=') else {
            continue;
        };
        let key = key.trim();
        let val = val.trim();
        if key.eq_ignore_ascii_case("BOOT2") {
            cnf.boot2 = Some(val.to_owned());
        } else if key.eq_ignore_ascii_case("BOOT") {
            cnf.boot = Some(val.to_owned());
        } else if key.eq_ignore_ascii_case("VER") {
            cnf.ver = Some(val.to_owned());
        } else if key.eq_ignore_ascii_case("VMODE") {
            cnf.vmode = Some(val.to_owned());
        }
    }
    if let Some(boot_path) = cnf.boot2.as_ref().or(cnf.boot.as_ref()) {
        cnf.serial = extract_serial_from_boot_path(boot_path);
    }
    cnf
}

/// Extract a normalized PlayStation serial (`SLUS-20062`, `SCES-50001`, etc.) from a `SYSTEM.CNF`
/// `BOOT2` or `BOOT` path such as `cdrom0:\SLUS_200.62;1`.
pub fn extract_serial_from_boot_path(boot_path: &str) -> Option<String> {
    let filename = boot_path
        .rsplit(['\\', '/', ':'])
        .next()
        .map(normalize_iso_component)?;
    // Expect pattern `AAAA_NNN.NN` (11 chars) or `AAAA-NNNNN`.
    let bytes = filename.as_bytes();
    if bytes.len() == 11
        && bytes[0..4].iter().all(u8::is_ascii_alphabetic)
        && (bytes[4] == b'_' || bytes[4] == b'-')
        && bytes[5..8].iter().all(u8::is_ascii_digit)
        && bytes[8] == b'.'
        && bytes[9..11].iter().all(u8::is_ascii_digit)
    {
        let prefix = filename[0..4].to_ascii_uppercase();
        let part1 = &filename[5..8];
        let part2 = &filename[9..11];
        return Some(format!("{prefix}-{part1}{part2}"));
    }
    None
}

/// Parse a normalized `AAAA-NNNNN` PlayStation serial (e.g. `SLUS-21782`) into its 4-byte ASCII
/// prefix and 5-digit numeric serial component.
pub fn parse_serial_components(serial: &str) -> Option<([u8; 4], u32)> {
    let b = serial.as_bytes();
    if b.len() != 10
        || !b[0..4].iter().all(u8::is_ascii_uppercase)
        || b[4] != b'-'
        || !b[5..10].iter().all(u8::is_ascii_digit)
    {
        return None;
    }
    let prefix = [b[0], b[1], b[2], b[3]];
    let num = serial[5..10].parse::<u32>().ok()?;
    Some((prefix, num))
}

/// Inspect `SYSTEM.CNF;1` on a mounted [`DiscImage`] (PVD + root lookup only; no full ELF scan)
/// and return its parsed `(prefix, serial_num)` components for `N-cmd 0x0C` (`ReadKey`).
pub fn read_disc_serial_components(disc: &mut dyn DiscImage) -> Option<([u8; 4], u32)> {
    let vol = parse_pvd(disc).ok()?;
    let entry = find_file(disc, &vol, "SYSTEM.CNF;1").ok()?;
    let raw = read_file(disc, &entry, MAX_SYSTEM_CNF_BYTES).ok()?;
    let cnf = parse_system_cnf(&String::from_utf8_lossy(&raw));
    parse_serial_components(cnf.serial.as_deref()?)
}

/// Update a running IEEE 802.3 CRC-32 state (`0xEDB8_8320` reflected polynomial).
///
/// Pass `0xFFFF_FFFF` as the initial `state`, feed any number of chunks, and bitwise-invert (`!state`)
/// to obtain the final CRC-32 digest.
#[inline]
pub fn crc32_ieee_update(mut state: u32, bytes: &[u8]) -> u32 {
    for &b in bytes {
        state ^= u32::from(b);
        for _ in 0..8 {
            let mask = (state & 1).wrapping_neg();
            state = (state >> 1) ^ (0xEDB8_8320 & mask);
        }
    }
    state
}

/// Clean-room standard IEEE 802.3 CRC-32 (`0xEDB8_8320` reflected polynomial), useful for
/// computing boot ELF CRCs without pulling an external crate.
pub fn crc32_ieee(bytes: &[u8]) -> u32 {
    !crc32_ieee_update(0xFFFF_FFFF, bytes)
}

/// Parse `e_entry` from a little-endian 32-bit MIPS ELF (`ET_EXEC`, `EM_MIPS`) header slice.
#[inline]
pub fn parse_elf32_entry_pc(header: &[u8]) -> Option<u32> {
    if header.len() < 52 {
        return None;
    }
    if &header[0..4] != b"\x7FELF" || header[4] != 1 || header[5] != 1 {
        return None;
    }
    let e_type = u16::from_le_bytes([header[16], header[17]]);
    let e_machine = u16::from_le_bytes([header[18], header[19]]);
    if e_type != 2 || e_machine != 8 {
        return None;
    }
    Some(u32::from_le_bytes([
        header[24], header[25], header[26], header[27],
    ]))
}

/// Stream an ISO9660 file entry sector-by-sector (bounded to `max_bytes`, zero full-file heap
/// buffering) to compute its IEEE CRC-32 and optional MIPS ELF32 `e_entry`.
fn stream_boot_elf_crc_and_entry(
    disc: &mut dyn DiscImage,
    entry: &Iso9660Entry,
    max_bytes: usize,
) -> Result<(u32, Option<u32>), CdvdError> {
    let target_len = (entry.size as usize).min(max_bytes);
    let sectors_needed = target_len.div_ceil(2048);
    let mut sector = [0u8; 2048];
    let mut crc_state = 0xFFFF_FFFFu32;
    let mut entry_pc = None;
    let mut hashed = 0usize;

    for i in 0..sectors_needed {
        let lsn = entry
            .lba
            .checked_add(i as u32)
            .ok_or(CdvdError::InvalidIso9660("file LSN overflow"))?;
        disc.read_user_sector(lsn, &mut sector)?;
        let take = (target_len - hashed).min(2048);
        if i == 0 {
            entry_pc = parse_elf32_entry_pc(&sector[..take]);
        }
        crc_state = crc32_ieee_update(crc_state, &sector[..take]);
        hashed += take;
    }

    Ok((!crc_state, entry_pc))
}

/// Inspect a mounted [`DiscImage`] (`ISO`, `BIN+CUE`, `CSO`, `ZSO`, `CHD`) for its ISO9660 PVD,
/// `SYSTEM.CNF;1`, serial, `BOOT2`/`BOOT` ELF entry, `e_entry`, and IEEE CRC-32.
pub fn inspect_disc_boot_metadata(disc: &mut dyn DiscImage) -> DiscBootMetadata {
    let disc_type = disc.disc_type();
    let sector_count = disc.sector_count();
    let layer1_start_lsn = disc.layer1_start_lsn();

    let volume = parse_pvd(disc).ok();
    let system_cnf = volume.as_ref().and_then(|vol| {
        let entry = find_file(disc, vol, "SYSTEM.CNF;1").ok()?;
        let raw = read_file(disc, &entry, MAX_SYSTEM_CNF_BYTES).ok()?;
        Some(parse_system_cnf(&String::from_utf8_lossy(&raw)))
    });

    let boot_elf_entry = volume.as_ref().and_then(|vol| {
        let cnf = system_cnf.as_ref()?;
        let boot_path = cnf.boot2.as_deref().or(cnf.boot.as_deref())?;
        find_file(disc, vol, boot_path).ok()
    });

    let (boot_elf_crc32, boot_elf_entry_pc) = match boot_elf_entry.as_ref() {
        Some(entry) => match stream_boot_elf_crc_and_entry(disc, entry, MAX_BOOT_ELF_CRC_BYTES) {
            Ok((crc, pc)) => (Some(crc), pc),
            Err(_) => (None, None),
        },
        None => (None, None),
    };

    DiscBootMetadata {
        disc_type,
        sector_count,
        layer1_start_lsn,
        volume,
        system_cnf,
        boot_elf_entry,
        boot_elf_crc32,
        boot_elf_entry_pc,
    }
}

#[inline]
fn write_both_u16(dst: &mut [u8], off: usize, val: u16) {
    dst[off..off + 2].copy_from_slice(&val.to_le_bytes());
    dst[off + 2..off + 4].copy_from_slice(&val.to_be_bytes());
}

#[inline]
fn write_both_u32(dst: &mut [u8], off: usize, val: u32) {
    dst[off..off + 4].copy_from_slice(&val.to_le_bytes());
    dst[off + 4..off + 8].copy_from_slice(&val.to_be_bytes());
}

#[inline]
fn write_dir_record(
    dst: &mut [u8],
    off: usize,
    name: &[u8],
    lba: u32,
    size: u32,
    flags: u8,
) -> Result<usize, CdvdError> {
    let rec_len = (33 + name.len() + 1) & !1;
    if rec_len > 254 || off + rec_len > dst.len() {
        return Err(CdvdError::InvalidIso9660(
            "root directory exceeds single 2048-byte sector",
        ));
    }
    dst[off] = rec_len as u8;
    dst[off + 1] = 0; // extended attribute record length
    write_both_u32(dst, off + 2, lba);
    write_both_u32(dst, off + 10, size);
    // 7-byte ECMA-119 recording date/time: 2026-01-01 00:00:00 UTC
    dst[off + 18..off + 25].copy_from_slice(&[126, 1, 1, 0, 0, 0, 0]);
    dst[off + 25] = flags;
    dst[off + 26] = 0; // file unit size
    dst[off + 27] = 0; // interleave gap size
    write_both_u16(dst, off + 28, 1); // volume sequence number
    dst[off + 32] = name.len() as u8;
    dst[off + 33..off + 33 + name.len()].copy_from_slice(name);
    Ok(rec_len)
}

/// Build a clean-room, strictly conforming **ECMA-119 / ISO 9660 Level 1** disc image (`2048` B/sector).
///
/// Layout:
/// - `LSN 0..=15`: Zero-filled System Area (`32 KiB`, zero proprietary logo bytes).
/// - `LSN 16`: Primary Volume Descriptor (`"CD001"`, `"PLAYSTATION"` system ID, both-byte-order LE+BE
///   fields, `logical_block_size = 2048`, Type-L Path Table at `LSN 257`, Type-M at `LSN 258`, root
///   directory record at `LSN 259`).
/// - `LSN 17`: Volume Descriptor Set Terminator (`0xFF`, `"CD001"`, `0x01`).
/// - `LSN 257`: Type-L Path Table (little-endian root entry; matches retail PS2 `CDVDMAN` DVD
///   hardcoded `ptsector = 257` per `ps2sdk` `cdvdman.c` L2861, `FETCHED`).
/// - `LSN 258`: Type-M Path Table (big-endian root entry).
/// - `LSN 259`: Root Directory (`"."`, `".."`, and lexicographically sorted uppercase `;1` file entries).
/// - `LSN 260..`: 2048-byte-aligned file extents, padded to at least `min_sectors.max(272)`.
pub fn build_iso9660_level1_image(
    volume_id: &str,
    files: &[(&str, &[u8])],
    min_sectors: u32,
) -> Result<Vec<u8>, CdvdError> {
    if files.len() > MAX_SYNTHETIC_ISO_FILES {
        return Err(CdvdError::InvalidIso9660(
            "too many files for synthetic ISO9660 image",
        ));
    }

    let mut normalized: Vec<(String, &[u8])> = Vec::with_capacity(files.len());
    for &(raw_name, data) in files {
        let trimmed = raw_name.trim();
        if trimmed.is_empty()
            || trimmed.contains(['/', '\\', ':', '\0'])
            || data.len() > (u32::MAX as usize)
        {
            return Err(CdvdError::InvalidIso9660(
                "invalid synthetic ISO9660 filename",
            ));
        }
        let upper = trimmed.to_ascii_uppercase();
        let with_ver = if upper.contains(';') {
            upper
        } else {
            format!("{upper};1")
        };
        if with_ver.len() > 31 || !with_ver.is_ascii() {
            return Err(CdvdError::InvalidIso9660(
                "filename exceeds ISO9660 Level 1 limits",
            ));
        }
        normalized.push((with_ver, data));
    }

    // ECMA-119 §9.3 requires directory records to be sorted lexicographically by identifier.
    normalized.sort_by(|a, b| a.0.cmp(&b.0));
    for pair in normalized.windows(2) {
        if pair[0].0 == pair[1].0 {
            return Err(CdvdError::InvalidIso9660(
                "duplicate filename in synthetic ISO9660 root directory",
            ));
        }
    }

    const PVD_LSN: u32 = 16;
    const TERM_LSN: u32 = 17;
    // Retail PS2 `CDVDMAN` hardcodes `ptsector = 257` for `SCECdPS2DVD` (`ps2sdk` `cdvdman.c`
    // L2861, `FETCHED`), while CDs read `m_type_l_path_table` from the PVD; placing Type-L at 257
    // satisfies both ISO9660 PVD readers and retail PS2 DVD `CDVDMAN` simultaneously.
    const PATH_L_LSN: u32 = 257;
    const PATH_M_LSN: u32 = 258;
    const ROOT_DIR_LSN: u32 = 259;
    const FIRST_DATA_LSN: u32 = 260;

    let mut next_lba = FIRST_DATA_LSN;
    let mut placed: Vec<(String, u32, &[u8])> = Vec::with_capacity(normalized.len());
    for (name, data) in normalized {
        let sectors = (data.len().div_ceil(2048)).max(1) as u32;
        let lba = next_lba;
        next_lba = next_lba
            .checked_add(sectors)
            .ok_or(CdvdError::InvalidIso9660("synthetic ISO sector overflow"))?;
        placed.push((name, lba, data));
    }

    let total_sectors = next_lba.max(min_sectors.max(MIN_SYNTHETIC_ISO_SECTORS));
    let total_bytes =
        (total_sectors as usize)
            .checked_mul(2048)
            .ok_or(CdvdError::InvalidIso9660(
                "synthetic ISO byte size overflow",
            ))?;
    let mut img = vec![0u8; total_bytes];

    // LSN 16: Primary Volume Descriptor (ECMA-119 §8.4).
    let pvd = &mut img[(PVD_LSN as usize) * 2048..((PVD_LSN + 1) as usize) * 2048];
    pvd[0] = 0x01;
    pvd[1..6].copy_from_slice(b"CD001");
    pvd[6] = 0x01;
    // System Identifier [8..40] & Volume Identifier [40..72], space-padded ASCII.
    pvd[8..40].fill(b' ');
    pvd[8..19].copy_from_slice(b"PLAYSTATION");
    pvd[40..72].fill(b' ');
    let vol_clean: String = volume_id
        .trim()
        .chars()
        .take(32)
        .map(|c| {
            let up = c.to_ascii_uppercase();
            if up.is_ascii_alphanumeric() || up == '_' {
                up
            } else {
                '_'
            }
        })
        .collect();
    pvd[40..40 + vol_clean.len()].copy_from_slice(vol_clean.as_bytes());

    write_both_u32(pvd, 80, total_sectors);
    write_both_u16(pvd, 120, 1); // Volume Set Size
    write_both_u16(pvd, 124, 1); // Volume Sequence Number
    write_both_u16(pvd, 128, 2048); // Logical Block Size
    write_both_u32(pvd, 132, 10); // Path Table Size (root record = 10 bytes)
    pvd[140..144].copy_from_slice(&PATH_L_LSN.to_le_bytes());
    pvd[148..152].copy_from_slice(&PATH_M_LSN.to_be_bytes());
    let root_rec_len = write_dir_record(pvd, 156, &[0x00], ROOT_DIR_LSN, 2048, 0x02)?;
    debug_assert_eq!(root_rec_len, 34);

    // Space-padded ASCII identifier fields [190..813].
    pvd[190..813].fill(b' ');
    // Four 17-byte ECMA-119 date/time fields [813..881].
    const TIMESTAMP: &[u8; 17] = b"2026010100000000\0";
    pvd[813..830].copy_from_slice(TIMESTAMP);
    pvd[830..847].copy_from_slice(TIMESTAMP);
    pvd[847..864].copy_from_slice(b"0000000000000000\0");
    pvd[864..881].copy_from_slice(b"0000000000000000\0");
    pvd[881] = 0x01; // File Structure Version

    // LSN 17: Volume Descriptor Set Terminator (ECMA-119 §8.3).
    let term = &mut img[(TERM_LSN as usize) * 2048..((TERM_LSN + 1) as usize) * 2048];
    term[0] = 0xFF;
    term[1..6].copy_from_slice(b"CD001");
    term[6] = 0x01;

    // LSN 18: Type-L Path Table (LE).
    let pt_l = &mut img[(PATH_L_LSN as usize) * 2048..((PATH_L_LSN + 1) as usize) * 2048];
    pt_l[0] = 1; // directory identifier length
    pt_l[1] = 0; // extended attribute length
    pt_l[2..6].copy_from_slice(&ROOT_DIR_LSN.to_le_bytes());
    pt_l[6..8].copy_from_slice(&1u16.to_le_bytes()); // parent dir number = 1 (root)
    pt_l[8] = 0x00;
    pt_l[9] = 0x00;

    // LSN 19: Type-M Path Table (BE).
    let pt_m = &mut img[(PATH_M_LSN as usize) * 2048..((PATH_M_LSN + 1) as usize) * 2048];
    pt_m[0] = 1;
    pt_m[1] = 0;
    pt_m[2..6].copy_from_slice(&ROOT_DIR_LSN.to_be_bytes());
    pt_m[6..8].copy_from_slice(&1u16.to_be_bytes());
    pt_m[8] = 0x00;
    pt_m[9] = 0x00;

    // LSN 20: Root Directory ("." + ".." + sorted file entries).
    let root = &mut img[(ROOT_DIR_LSN as usize) * 2048..((ROOT_DIR_LSN + 1) as usize) * 2048];
    let mut off = 0usize;
    off += write_dir_record(root, off, &[0x00], ROOT_DIR_LSN, 2048, 0x02)?;
    off += write_dir_record(root, off, &[0x01], ROOT_DIR_LSN, 2048, 0x02)?;
    for (name, lba, data) in &placed {
        off += write_dir_record(root, off, name.as_bytes(), *lba, data.len() as u32, 0x00)?;
    }

    // LSN 21+: Contiguous file payloads.
    for (_, lba, data) in &placed {
        let start = (*lba as usize) * 2048;
        img[start..start + data.len()].copy_from_slice(data);
    }

    Ok(img)
}

#[cfg(test)]
pub(crate) mod tests {
    use std::io::Cursor;

    use super::*;
    use crate::disc::IsoImage;

    /// Build a clean-room synthetic ISO9660 Level 1 image containing `SYSTEM.CNF;1` and `SLUS_200.62;1`.
    pub(crate) fn build_synthetic_ps2_iso(system_cnf: &[u8], elf_bytes: &[u8]) -> Vec<u8> {
        build_iso9660_level1_image(
            "PS2_TEST",
            &[("SYSTEM.CNF;1", system_cnf), ("SLUS_200.62;1", elf_bytes)],
            MIN_SYNTHETIC_ISO_SECTORS,
        )
        .expect("build synthetic ISO9660 Level 1 image")
    }

    #[test]
    fn parses_pvd_system_cnf_serial_and_elf_crc32() {
        let cnf_bytes = b"BOOT2 = cdrom0:\\SLUS_200.62;1\r\nVER = 1.00\r\nVMODE = NTSC\r\n";
        let elf_bytes = b"123456789"; // standard IEEE CRC32 test vector = 0xCBF4_3926
        let iso_data = build_synthetic_ps2_iso(cnf_bytes, elf_bytes);
        // Verify strict ECMA-119 Terminator at LSN 17, Path Tables at 257/258 (matching retail PS2
        // DVD `CD_newmedia` hardcoded `ptsector = 257`), and both-byte-order fields.
        assert_eq!(iso_data[17 * 2048], 0xFF);
        assert_eq!(&iso_data[17 * 2048 + 1..17 * 2048 + 6], b"CD001");
        assert_eq!(iso_data[17 * 2048 + 6], 0x01);
        assert_eq!(
            u16::from_le_bytes([iso_data[16 * 2048 + 128], iso_data[16 * 2048 + 129]]),
            2048
        );
        assert_eq!(
            u16::from_be_bytes([iso_data[16 * 2048 + 130], iso_data[16 * 2048 + 131]]),
            2048
        );
        assert_eq!(
            u32::from_le_bytes([
                iso_data[257 * 2048 + 2],
                iso_data[257 * 2048 + 3],
                iso_data[257 * 2048 + 4],
                iso_data[257 * 2048 + 5],
            ]),
            259
        );
        assert_eq!(
            u32::from_be_bytes([
                iso_data[258 * 2048 + 2],
                iso_data[258 * 2048 + 3],
                iso_data[258 * 2048 + 4],
                iso_data[258 * 2048 + 5],
            ]),
            259
        );

        let mut iso = IsoImage::from_reader(Cursor::new(iso_data)).expect("open synthetic ISO");

        let vol = parse_pvd(&mut iso).expect("parse PVD");
        assert_eq!(vol.volume_id, "PS2_TEST");
        assert_eq!(vol.root_lba, 259);
        assert_eq!(vol.volume_space_size, MIN_SYNTHETIC_ISO_SECTORS);

        let meta = inspect_disc_boot_metadata(&mut iso);
        assert_eq!(meta.disc_type, DiscType::Ps2Dvd);
        assert_eq!(meta.sector_count, MIN_SYNTHETIC_ISO_SECTORS);
        let parsed = meta.system_cnf.expect("SYSTEM.CNF parsed");
        assert_eq!(parsed.boot2.as_deref(), Some("cdrom0:\\SLUS_200.62;1"));
        assert_eq!(parsed.ver.as_deref(), Some("1.00"));
        assert_eq!(parsed.vmode.as_deref(), Some("NTSC"));
        assert_eq!(parsed.serial.as_deref(), Some("SLUS-20062"));
        assert_eq!(meta.boot_elf_crc32, Some(0xCBF4_3926));
        assert_eq!(meta.boot_elf_entry_pc, None);
    }

    #[test]
    fn inspect_disc_boot_metadata_extracts_mips_elf32_entry_and_streaming_crc32() {
        let mut fake_elf = vec![0u8; 3000];
        fake_elf[0..4].copy_from_slice(b"\x7FELF");
        fake_elf[4] = 1; // ELFCLASS32
        fake_elf[5] = 1; // ELFDATA2LSB
        fake_elf[16..18].copy_from_slice(&2u16.to_le_bytes()); // ET_EXEC
        fake_elf[18..20].copy_from_slice(&8u16.to_le_bytes()); // EM_MIPS
        fake_elf[24..28].copy_from_slice(&0x0010_0000u32.to_le_bytes()); // e_entry
        let cnf = b"BOOT2 = cdrom0:\\TEST.ELF;1\r\nVER = 1.00\r\nVMODE = NTSC\r\n";

        let iso_bytes = build_iso9660_level1_image(
            "HOMEBREW",
            &[("TEST.ELF", &fake_elf), ("SYSTEM.CNF", cnf)],
            64,
        )
        .expect("build homebrew ISO");
        let mut iso = IsoImage::from_reader(Cursor::new(iso_bytes)).expect("open ISO");
        let meta = inspect_disc_boot_metadata(&mut iso);
        assert_eq!(meta.boot_elf_entry_pc, Some(0x0010_0000));
        assert_eq!(meta.boot_elf_crc32, Some(crc32_ieee(&fake_elf)));
        assert_eq!(meta.boot_elf_entry.as_ref().map(|e| e.size), Some(3000));
    }

    #[test]
    fn extracts_serial_from_nested_and_lowercase_paths() {
        assert_eq!(
            extract_serial_from_boot_path("cdrom0:\\SUBDIR\\sces_500.01;1").as_deref(),
            Some("SCES-50001")
        );
        assert_eq!(extract_serial_from_boot_path("cdrom0:\\BOOT.ELF;1"), None);
    }
}

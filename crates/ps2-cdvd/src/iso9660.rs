//! ISO9660 primary volume descriptor, directory lookup, `SYSTEM.CNF` parser, and IEEE CRC32.
//!
//! Primary clean-room sources (`FETCHED`):
//! - ISO/IEC 9660 standard (PVD at LSN 16, `"CD001"`, little-endian LBA/size fields, directory
//!   records padded on sector boundaries).
//! - `Play!` (`BSD-2-Clause`, `Source/ISO9660/ISO9660.cpp`, `Source/DiskUtils.cpp` L290–360):
//!   confirms `SYSTEM.CNF;1` `BOOT2` key format (`cdrom0:\SLUS_XXX.XX;1`) and serial normalization.

use crate::disc::DiscImage;
use crate::CdvdError;

/// Primary Volume Descriptor logical sector number (`ISO 9660`).
pub const ISO9660_PVD_LSN: u32 = 16;

/// Maximum directory path components traversed during lookup.
pub const MAX_PATH_DEPTH: usize = 16;

/// Maximum sectors scanned in a single ISO9660 directory.
pub const MAX_DIR_SECTORS: u32 = 256;

/// Maximum `SYSTEM.CNF` file size read from disc (`4 KiB`).
pub const MAX_SYSTEM_CNF_BYTES: usize = 4096;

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

/// Clean-room standard IEEE 802.3 CRC-32 (`0xEDB8_8320` reflected polynomial), useful for
/// computing boot ELF CRCs without pulling an external crate.
pub fn crc32_ieee(bytes: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for &b in bytes {
        crc ^= u32::from(b);
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0xEDB8_8320 & mask);
        }
    }
    !crc
}

#[cfg(test)]
pub(crate) mod tests {
    use std::io::Cursor;

    use super::*;
    use crate::disc::IsoImage;

    /// Build a minimal synthetic ISO9660 image with PVD at LSN 16, root dir at LSN 18,
    /// `SYSTEM.CNF;1` at LSN 19, and a dummy ELF at LSN 20.
    pub(crate) fn build_synthetic_ps2_iso(system_cnf: &[u8], elf_bytes: &[u8]) -> Vec<u8> {
        let mut img = vec![0u8; 24 * 2048];

        // LSN 16: Primary Volume Descriptor
        let pvd = &mut img[16 * 2048..17 * 2048];
        pvd[0] = 0x01;
        pvd[1..6].copy_from_slice(b"CD001");
        pvd[6] = 0x01;
        pvd[40..48].copy_from_slice(b"PS2_TEST");
        pvd[80..84].copy_from_slice(&24u32.to_le_bytes());
        // Root directory record at offset 156
        pvd[156] = 34;
        pvd[158..162].copy_from_slice(&18u32.to_le_bytes());
        pvd[166..170].copy_from_slice(&2048u32.to_le_bytes());
        pvd[181] = 0x02; // directory flag

        // LSN 18: Root Directory
        let root = &mut img[18 * 2048..19 * 2048];
        let mut off = 0usize;
        for &(name, lba, size) in &[
            (&b"SYSTEM.CNF;1"[..], 19u32, system_cnf.len() as u32),
            (&b"SLUS_200.62;1"[..], 20u32, elf_bytes.len() as u32),
        ] {
            let rec_len = (33 + name.len() + 1) & !1;
            root[off] = rec_len as u8;
            root[off + 2..off + 6].copy_from_slice(&lba.to_le_bytes());
            root[off + 10..off + 14].copy_from_slice(&size.to_le_bytes());
            root[off + 32] = name.len() as u8;
            root[off + 33..off + 33 + name.len()].copy_from_slice(name);
            off += rec_len;
        }

        // LSN 19: SYSTEM.CNF
        img[19 * 2048..19 * 2048 + system_cnf.len()].copy_from_slice(system_cnf);
        // LSN 20: Boot ELF payload
        img[20 * 2048..20 * 2048 + elf_bytes.len()].copy_from_slice(elf_bytes);

        img
    }

    #[test]
    fn parses_pvd_system_cnf_serial_and_elf_crc32() {
        let cnf_bytes = b"BOOT2 = cdrom0:\\SLUS_200.62;1\r\nVER = 1.00\r\nVMODE = NTSC\r\n";
        let elf_bytes = b"123456789"; // standard IEEE CRC32 test vector = 0xCBF4_3926
        let iso_data = build_synthetic_ps2_iso(cnf_bytes, elf_bytes);
        let mut iso = IsoImage::from_reader(Cursor::new(iso_data)).expect("open synthetic ISO");

        let vol = parse_pvd(&mut iso).expect("parse PVD");
        assert_eq!(vol.volume_id, "PS2_TEST");
        assert_eq!(vol.root_lba, 18);

        let cnf_entry = find_file(&mut iso, &vol, "system.cnf").expect("find SYSTEM.CNF");
        let cnf_raw = read_file(&mut iso, &cnf_entry, MAX_SYSTEM_CNF_BYTES).expect("read cnf");
        let parsed = parse_system_cnf(&String::from_utf8_lossy(&cnf_raw));
        assert_eq!(parsed.boot2.as_deref(), Some("cdrom0:\\SLUS_200.62;1"));
        assert_eq!(parsed.ver.as_deref(), Some("1.00"));
        assert_eq!(parsed.vmode.as_deref(), Some("NTSC"));
        assert_eq!(parsed.serial.as_deref(), Some("SLUS-20062"));

        let elf_entry =
            find_file(&mut iso, &vol, parsed.boot2.as_deref().unwrap()).expect("find boot ELF");
        let elf_read = read_file(&mut iso, &elf_entry, 64 * 1024).expect("read boot ELF");
        assert_eq!(crc32_ieee(&elf_read), 0xCBF4_3926);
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

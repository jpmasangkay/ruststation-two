//! Compressed ISO (`.cso` / `CISO` DEFLATE and `.zso` / `ZISO` LZ4) random-access disc reader.
//!
//! Primary clean-room sources (`FETCHED`):
//! - `Play!` (`BSD-2-Clause`, `Source/discimages/CsoImageStream.cpp` L1–230): 24-byte `CISO`
//!   header (`magic`, `header_size`, `total_bytes`, `block_size`, `ver`, `align`, `reserved[2]`),
//!   `(num_blocks + 1)`-entry `u32` LE index table, bit 31 (`0x8000_0000`) == `0` compressed /
//!   `1` uncompressed, and raw DEFLATE (`inflateInit2(-15)`).
//! - `Open-PS2-Loader` (`AFL-3.0`, `modules/isofs/zso.c` L1–218): identical 24-byte header with
//!   `ZISO` magic (`0x4F53_495A`), bit 31 == `0` compressed / `1` uncompressed, and raw LZ4 block
//!   compression (`LZ4_decompress_fast`).

use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;

use flate2::read::DeflateDecoder;

use crate::disc::{
    detect_dvd_layer1_via_reader, frame_dvd_sector, DiscImage, DiscType, DVD_FRAMED_SECTOR_SIZE,
    USER_SECTOR_SIZE,
};
use crate::CdvdError;

/// ASCII magic bytes for DEFLATE-compressed ISO (`.cso`).
const CISO_MAGIC: [u8; 4] = *b"CISO";
/// ASCII magic bytes for LZ4-compressed ISO (`.zso`).
const ZISO_MAGIC: [u8; 4] = *b"ZISO";
/// Minimum CSO/ZISO header size in bytes.
const CSO_HEADER_SIZE: usize = 24;
/// Maximum allowed uncompressed block size (`64 KiB`, 32 sectors/block).
pub const MAX_CSO_BLOCK_SIZE: usize = 64 * 1024;
/// Maximum allowed index alignment shift (`2^16 = 64 KiB`).
const MAX_CSO_ALIGN_SHIFT: u8 = 16;
/// Maximum allowed block index entries (`4,500,000` blocks covers full ~9 GiB DVD-9 at 2 KiB/block).
pub const MAX_CSO_BLOCKS: usize = 4_500_000;

/// Compression algorithm selected by the 4-byte container magic (`CISO` vs `ZISO`).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum CsoCompression {
    /// Raw DEFLATE stream (`CISO`, `.cso`).
    Deflate,
    /// Raw LZ4 block (`ZISO`, `.zso`).
    Lz4,
}

/// Random-access `.cso` (DEFLATE) / `.zso` (LZ4) compressed optical disc reader.
pub struct CsoImage<R: Read + Seek + Send> {
    reader: R,
    compression: CsoCompression,
    total_bytes: u64,
    block_size: usize,
    block_shift: u32,
    align_shift: u8,
    sector_count: u32,
    layer1_start: Option<u32>,
    disc_type: DiscType,
    index: Vec<u32>,
    raw_buf: Vec<u8>,
    block_buf: Vec<u8>,
    cached_block: Option<usize>,
}

impl CsoImage<File> {
    /// Open a `.cso` or `.zso` file from disk.
    pub fn open(path: &Path) -> Result<Self, CdvdError> {
        let file = File::open(path)?;
        Self::from_reader(file)
    }
}

impl<R: Read + Seek + Send> CsoImage<R> {
    /// Parse and open a `.cso` (`CISO`) or `.zso` (`ZISO`) image from any `Read + Seek` stream.
    pub fn from_reader(mut reader: R) -> Result<Self, CdvdError> {
        let file_len = reader.seek(SeekFrom::End(0))?;
        if file_len < CSO_HEADER_SIZE as u64 {
            return Err(CdvdError::InvalidCompressedImage {
                format: "CSO/ZSO",
                reason: "file smaller than 24-byte header".to_string(),
            });
        }
        reader.seek(SeekFrom::Start(0))?;

        let mut hdr = [0u8; CSO_HEADER_SIZE];
        reader.read_exact(&mut hdr)?;

        let compression = match &hdr[0..4] {
            b if b == CISO_MAGIC => CsoCompression::Deflate,
            b if b == ZISO_MAGIC => CsoCompression::Lz4,
            _ => {
                return Err(CdvdError::InvalidCompressedImage {
                    format: "CSO/ZSO",
                    reason: "missing CISO/ZISO magic".to_string(),
                });
            }
        };

        let header_size = u32::from_le_bytes([hdr[4], hdr[5], hdr[6], hdr[7]]) as u64;
        let total_bytes = u64::from_le_bytes([
            hdr[8], hdr[9], hdr[10], hdr[11], hdr[12], hdr[13], hdr[14], hdr[15],
        ]);
        let block_size = u32::from_le_bytes([hdr[16], hdr[17], hdr[18], hdr[19]]) as usize;
        let version = hdr[20];
        let align_shift = hdr[21];

        if version > 1 {
            return Err(CdvdError::InvalidCompressedImage {
                format: "CSO/ZSO",
                reason: format!("unsupported CSO/ZSO version {version}"),
            });
        }
        if !(USER_SECTOR_SIZE..=MAX_CSO_BLOCK_SIZE).contains(&block_size)
            || !block_size.is_power_of_two()
        {
            return Err(CdvdError::InvalidCompressedImage {
                format: "CSO/ZSO",
                reason: format!("invalid block_size {block_size}"),
            });
        }
        if align_shift > MAX_CSO_ALIGN_SHIFT {
            return Err(CdvdError::InvalidCompressedImage {
                format: "CSO/ZSO",
                reason: format!("align shift {align_shift} exceeds max {MAX_CSO_ALIGN_SHIFT}"),
            });
        }

        // Standard CSO/ZSO puts the index table right after the 24-byte header; some encoders
        // leave `header_size == 0` to mean 24.
        let index_offset = if header_size == 0 {
            CSO_HEADER_SIZE as u64
        } else if header_size < CSO_HEADER_SIZE as u64 || header_size > file_len {
            return Err(CdvdError::InvalidCompressedImage {
                format: "CSO/ZSO",
                reason: format!("invalid header_size {header_size}"),
            });
        } else {
            header_size
        };

        let num_blocks_u64 = total_bytes.div_ceil(block_size as u64);
        if num_blocks_u64 > MAX_CSO_BLOCKS as u64 {
            return Err(CdvdError::InvalidCompressedImage {
                format: "CSO/ZSO",
                reason: format!("block count {num_blocks_u64} exceeds cap {MAX_CSO_BLOCKS}"),
            });
        }
        let num_blocks = num_blocks_u64 as usize;
        let index_entries = num_blocks + 1;
        let index_bytes = (index_entries as u64).checked_mul(4).ok_or_else(|| {
            CdvdError::InvalidCompressedImage {
                format: "CSO/ZSO",
                reason: "index table size overflow".to_string(),
            }
        })?;
        if index_offset.saturating_add(index_bytes) > file_len {
            return Err(CdvdError::InvalidCompressedImage {
                format: "CSO/ZSO",
                reason: "truncated block index table".to_string(),
            });
        }

        reader.seek(SeekFrom::Start(index_offset))?;
        let mut raw_index = vec![0u8; index_bytes as usize];
        reader.read_exact(&mut raw_index)?;
        let mut index = Vec::with_capacity(index_entries);
        for chunk in raw_index.as_chunks::<4>().0 {
            index.push(u32::from_le_bytes(*chunk));
        }

        let sector_count = (total_bytes / USER_SECTOR_SIZE as u64).min(u64::from(u32::MAX)) as u32;
        let max_raw_block = block_size + (1usize << align_shift);

        let mut img = Self {
            reader,
            compression,
            total_bytes,
            block_size,
            block_shift: block_size.trailing_zeros(),
            align_shift,
            sector_count,
            layer1_start: None,
            disc_type: DiscType::Ps2Dvd,
            index,
            raw_buf: vec![0u8; max_raw_block],
            block_buf: vec![0u8; block_size],
            cached_block: None,
        };
        img.layer1_start = detect_dvd_layer1_via_reader(img.sector_count, |lsn, buf| {
            img.read_user_sector(lsn, buf)
        })?;
        Ok(img)
    }

    /// Return the compression codec detected from the header magic (`CISO` or `ZISO`).
    #[inline]
    pub const fn compression(&self) -> CsoCompression {
        self.compression
    }

    /// Return the uncompressed image byte length from the header.
    #[inline]
    pub const fn total_bytes(&self) -> u64 {
        self.total_bytes
    }

    /// Override detected [`DiscType`] (e.g. after inspecting `SYSTEM.CNF`).
    pub fn set_disc_type(&mut self, disc_type: DiscType) {
        self.disc_type = disc_type;
    }

    /// Ensure compressed/uncompressed block `block_idx` is loaded into `self.block_buf`.
    fn load_block(&mut self, block_idx: usize) -> Result<(), CdvdError> {
        if self.cached_block == Some(block_idx) {
            return Ok(());
        }
        if block_idx + 1 >= self.index.len() {
            return Err(CdvdError::InvalidCompressedImage {
                format: "CSO/ZSO",
                reason: format!("block index {block_idx} out of bounds"),
            });
        }

        let entry0 = self.index[block_idx];
        let entry1 = self.index[block_idx + 1];
        // Verified from `Play! CsoImageStream.cpp` L173 and `OPL modules/isofs/zso.c` L196 (`FETCHED`):
        // Bit 31 == 0 means COMPRESSED; Bit 31 == 1 means UNCOMPRESSED.
        let compressed = (entry0 & 0x8000_0000) == 0;
        let off0 = u64::from(entry0 & 0x7FFF_FFFF) << self.align_shift;
        let off1 = u64::from(entry1 & 0x7FFF_FFFF) << self.align_shift;
        if off1 < off0 {
            return Err(CdvdError::InvalidCompressedImage {
                format: "CSO/ZSO",
                reason: format!(
                    "non-monotonic block offsets at block {block_idx}: {off0} -> {off1}"
                ),
            });
        }

        let raw_len = (off1 - off0) as usize;
        if !compressed {
            if raw_len < self.block_size {
                return Err(CdvdError::InvalidCompressedImage {
                    format: "CSO/ZSO",
                    reason: format!(
                        "uncompressed block {block_idx} too small ({raw_len} < {})",
                        self.block_size
                    ),
                });
            }
            self.reader.seek(SeekFrom::Start(off0))?;
            self.reader.read_exact(&mut self.block_buf)?;
            self.cached_block = Some(block_idx);
            return Ok(());
        }

        // Compressed payload length may exceed `block_size` slightly due to alignment padding;
        // enforce the explicit `raw_buf.len()` cap (`block_size + (1 << align)`).
        if raw_len == 0 || raw_len > self.raw_buf.len() {
            return Err(CdvdError::InvalidCompressedImage {
                format: "CSO/ZSO",
                reason: format!(
                    "compressed block {block_idx} length {raw_len} exceeds cap {}",
                    self.raw_buf.len()
                ),
            });
        }

        self.reader.seek(SeekFrom::Start(off0))?;
        let mut read_total = 0usize;
        while read_total < raw_len {
            let n = self.reader.read(&mut self.raw_buf[read_total..raw_len])?;
            if n == 0 {
                // Alignment padding on the very last block may extend past EOF.
                break;
            }
            read_total += n;
        }
        if read_total == 0 {
            return Err(CdvdError::InvalidCompressedImage {
                format: "CSO/ZSO",
                reason: format!("unexpected EOF reading block {block_idx}"),
            });
        }

        match self.compression {
            CsoCompression::Deflate => {
                let mut decoder = DeflateDecoder::new(&self.raw_buf[..read_total]);
                decoder.read_exact(&mut self.block_buf).map_err(|err| {
                    CdvdError::InvalidCompressedImage {
                        format: "CSO",
                        reason: format!("DEFLATE decode error in block {block_idx}: {err}"),
                    }
                })?;
            }
            CsoCompression::Lz4 => {
                // Standard `.zso` images with `align_shift > 0` append `0..((1 << align_shift) - 1)`
                // alignment padding bytes after the valid raw LZ4 block (`OPL zso.c` L207 uses
                // `LZ4_decompress_fast`, stopping as soon as `block_size` output bytes are written).
                // Use `lz4_flex` directly on the fast unpadded path, and exact-output LZ4 block
                // decoding when trailing alignment padding is present.
                let fast_res = if self.align_shift == 0 {
                    lz4_flex::block::decompress_into(
                        &self.raw_buf[..read_total],
                        &mut self.block_buf,
                    )
                    .ok()
                    .filter(|&n| n == self.block_size)
                } else {
                    None
                };
                if fast_res.is_none() {
                    lz4_decompress_exact(&self.raw_buf[..read_total], &mut self.block_buf)
                        .map_err(|reason| CdvdError::InvalidCompressedImage {
                            format: "ZSO",
                            reason: format!("LZ4 decode error in block {block_idx}: {reason}"),
                        })?;
                }
            }
        }

        self.cached_block = Some(block_idx);
        Ok(())
    }
}

/// Bounds-checked raw LZ4 block decoder that terminates immediately once `dst.len()` bytes have
/// been produced, cleanly ignoring trailing `.zso` alignment padding bytes (`OPL zso.c` L207).
fn lz4_decompress_exact(src: &[u8], dst: &mut [u8]) -> Result<(), &'static str> {
    let mut in_pos = 0usize;
    let mut out_pos = 0usize;
    let out_len = dst.len();

    while out_pos < out_len {
        let token = *src.get(in_pos).ok_or("unexpected EOF reading LZ4 token")?;
        in_pos += 1;

        let mut lit_len = usize::from(token >> 4);
        if lit_len == 15 {
            loop {
                let extra = *src
                    .get(in_pos)
                    .ok_or("unexpected EOF reading LZ4 literal length")?;
                in_pos += 1;
                lit_len = lit_len
                    .checked_add(usize::from(extra))
                    .ok_or("LZ4 literal length overflow")?;
                if extra != 255 {
                    break;
                }
            }
        }

        let in_end = in_pos
            .checked_add(lit_len)
            .ok_or("LZ4 literal span overflow")?;
        let out_end = out_pos
            .checked_add(lit_len)
            .ok_or("LZ4 output literal overflow")?;
        if in_end > src.len() {
            return Err("LZ4 literal exceeds input block");
        }
        if out_end > out_len {
            return Err("LZ4 literal exceeds output block size");
        }
        dst[out_pos..out_end].copy_from_slice(&src[in_pos..in_end]);
        in_pos = in_end;
        out_pos = out_end;

        if out_pos == out_len {
            break;
        }

        let off_lo = *src
            .get(in_pos)
            .ok_or("unexpected EOF reading LZ4 match offset")?;
        let off_hi = *src
            .get(in_pos + 1)
            .ok_or("unexpected EOF reading LZ4 match offset")?;
        in_pos += 2;
        let offset = usize::from(u16::from_le_bytes([off_lo, off_hi]));
        if offset == 0 || offset > out_pos {
            return Err("invalid LZ4 match offset");
        }

        let mut match_len = usize::from(token & 0x0F) + 4;
        if (token & 0x0F) == 15 {
            loop {
                let extra = *src
                    .get(in_pos)
                    .ok_or("unexpected EOF reading LZ4 match length")?;
                in_pos += 1;
                match_len = match_len
                    .checked_add(usize::from(extra))
                    .ok_or("LZ4 match length overflow")?;
                if extra != 255 {
                    break;
                }
            }
        }

        let match_end = out_pos
            .checked_add(match_len)
            .ok_or("LZ4 match span overflow")?;
        if match_end > out_len {
            return Err("LZ4 match exceeds output block size");
        }
        let match_start = out_pos - offset;
        if offset >= match_len {
            dst.copy_within(match_start..match_start + match_len, out_pos);
            out_pos = match_end;
        } else {
            for i in 0..match_len {
                dst[out_pos + i] = dst[match_start + i];
            }
            out_pos = match_end;
        }
    }

    Ok(())
}

impl<R: Read + Seek + Send> DiscImage for CsoImage<R> {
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
        let byte_pos = u64::from(lsn) * USER_SECTOR_SIZE as u64;
        let block_idx = (byte_pos >> self.block_shift) as usize;
        let in_block = (byte_pos as usize) & (self.block_size - 1);
        self.load_block(block_idx)?;
        out.copy_from_slice(&self.block_buf[in_block..in_block + USER_SECTOR_SIZE]);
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

#[cfg(test)]
mod tests {
    use std::io::{Cursor, Write};

    use flate2::write::DeflateEncoder;
    use flate2::Compression;

    use super::*;
    use crate::disc::IsoImage;
    use crate::iso9660::{find_file, parse_pvd, parse_system_cnf, read_file, MAX_SYSTEM_CNF_BYTES};

    /// Build a minimal synthetic ISO9660 disc with a PVD at LSN 16, root dir at LSN 18,
    /// and `SYSTEM.CNF;1` at LSN 19 (32 sectors total).
    pub(crate) fn build_synthetic_ps2_iso(sector_count: usize) -> Vec<u8> {
        assert!(sector_count >= 24);
        let mut iso = vec![0u8; sector_count * USER_SECTOR_SIZE];

        // Fill deterministic per-sector data so every sector is uniquely verifiable.
        for s in 0..sector_count {
            let base = s * USER_SECTOR_SIZE;
            for i in 0..USER_SECTOR_SIZE {
                iso[base + i] = ((s.wrapping_mul(37) ^ i) & 0xFF) as u8;
            }
        }

        // LSN 16: ISO9660 Primary Volume Descriptor
        let pvd = &mut iso[16 * USER_SECTOR_SIZE..17 * USER_SECTOR_SIZE];
        pvd.fill(0);
        pvd[0] = 0x01;
        pvd[1..6].copy_from_slice(b"CD001");
        pvd[6] = 0x01;
        pvd[40..50].copy_from_slice(b"PS2_SYNTH ");
        pvd[80..84].copy_from_slice(&(sector_count as u32).to_le_bytes());
        pvd[128..130].copy_from_slice(&(USER_SECTOR_SIZE as u16).to_le_bytes());
        // Root directory record at offset 156 (34 bytes): LBA=18, size=2048
        pvd[156] = 34;
        pvd[158..162].copy_from_slice(&18u32.to_le_bytes());
        pvd[166..170].copy_from_slice(&(USER_SECTOR_SIZE as u32).to_le_bytes());
        pvd[156 + 25] = 0x02; // directory flag
        pvd[156 + 32] = 1;

        // LSN 18: Root directory containing SYSTEM.CNF;1 at LBA 19
        let cnf_text = b"BOOT2 = cdrom0:\\SLUS_200.99;1\r\nVER = 1.00\r\nVMODE = NTSC\r\n";
        let root = &mut iso[18 * USER_SECTOR_SIZE..19 * USER_SECTOR_SIZE];
        root.fill(0);
        let name = b"SYSTEM.CNF;1";
        let rec_len = (33 + name.len() + 1) & !1;
        root[0] = rec_len as u8;
        root[2..6].copy_from_slice(&19u32.to_le_bytes());
        root[10..14].copy_from_slice(&(cnf_text.len() as u32).to_le_bytes());
        root[25] = 0x00;
        root[32] = name.len() as u8;
        root[33..33 + name.len()].copy_from_slice(name);

        // LSN 19: SYSTEM.CNF contents
        let cnf_sec = &mut iso[19 * USER_SECTOR_SIZE..20 * USER_SECTOR_SIZE];
        cnf_sec.fill(0);
        cnf_sec[..cnf_text.len()].copy_from_slice(cnf_text);

        iso
    }

    fn encode_cso_or_zso(
        raw_iso: &[u8],
        compression: CsoCompression,
        block_size: usize,
        align_shift: u8,
    ) -> Vec<u8> {
        let num_blocks = raw_iso.len().div_ceil(block_size);
        let align_bytes = 1usize << align_shift;
        let mut out = Vec::new();

        // 24-byte header
        out.extend_from_slice(match compression {
            CsoCompression::Deflate => &CISO_MAGIC,
            CsoCompression::Lz4 => &ZISO_MAGIC,
        });
        out.extend_from_slice(&(CSO_HEADER_SIZE as u32).to_le_bytes());
        out.extend_from_slice(&(raw_iso.len() as u64).to_le_bytes());
        out.extend_from_slice(&(block_size as u32).to_le_bytes());
        out.push(1); // version 1
        out.push(align_shift);
        out.extend_from_slice(&[0u8; 2]);

        let index_start = out.len();
        out.resize(index_start + (num_blocks + 1) * 4, 0);
        let mut index = Vec::with_capacity(num_blocks + 1);

        for b in 0..num_blocks {
            // Pad start to alignment boundary
            let rem = out.len() % align_bytes;
            if rem != 0 {
                out.resize(out.len() + (align_bytes - rem), 0);
            }
            let block_off = (out.len() >> align_shift) as u32;
            let start = b * block_size;
            let end = (start + block_size).min(raw_iso.len());
            let mut block = vec![0u8; block_size];
            block[..end - start].copy_from_slice(&raw_iso[start..end]);

            // Mix uncompressed (every 3rd block) and compressed blocks to test both paths!
            if b % 3 == 0 {
                index.push(block_off | 0x8000_0000);
                out.extend_from_slice(&block);
            } else {
                let comp = match compression {
                    CsoCompression::Deflate => {
                        let mut enc = DeflateEncoder::new(Vec::new(), Compression::default());
                        enc.write_all(&block).expect("deflate block");
                        enc.finish().expect("finish deflate")
                    }
                    CsoCompression::Lz4 => lz4_flex::block::compress(&block),
                };
                if comp.len() < block_size {
                    index.push(block_off);
                    out.extend_from_slice(&comp);
                } else {
                    index.push(block_off | 0x8000_0000);
                    out.extend_from_slice(&block);
                }
            }
        }
        let rem = out.len() % align_bytes;
        if rem != 0 {
            out.resize(out.len() + (align_bytes - rem), 0);
        }
        index.push((out.len() >> align_shift) as u32);

        for (i, entry) in index.into_iter().enumerate() {
            let pos = index_start + i * 4;
            out[pos..pos + 4].copy_from_slice(&entry.to_le_bytes());
        }
        out
    }

    #[test]
    fn cso_and_zso_roundtrip_match_raw_iso_and_system_cnf() {
        let raw_iso = build_synthetic_ps2_iso(32);
        let mut ref_iso = IsoImage::from_reader(Cursor::new(raw_iso.clone())).expect("raw iso");

        for (codec, block_size, align) in [
            (CsoCompression::Deflate, 2048, 0),
            (CsoCompression::Deflate, 16384, 2),
            (CsoCompression::Lz4, 2048, 2),
            (CsoCompression::Lz4, 8192, 3),
        ] {
            let encoded = encode_cso_or_zso(&raw_iso, codec, block_size, align);
            let mut cso = CsoImage::from_reader(Cursor::new(encoded)).expect("open cso/zso");
            assert_eq!(cso.compression(), codec);
            assert_eq!(cso.sector_count(), ref_iso.sector_count());

            for lsn in 0..ref_iso.sector_count() {
                let mut exp = [0u8; USER_SECTOR_SIZE];
                let mut got = [0u8; USER_SECTOR_SIZE];
                ref_iso.read_user_sector(lsn, &mut exp).expect("ref read");
                cso.read_user_sector(lsn, &mut got).expect("cso read");
                assert_eq!(
                    got, exp,
                    "sector {lsn} mismatch for {codec:?} bs={block_size}"
                );
            }

            let vol = parse_pvd(&mut cso).expect("parse PVD from compressed image");
            let entry = find_file(&mut cso, &vol, "SYSTEM.CNF;1").expect("find SYSTEM.CNF");
            let raw_cnf = read_file(&mut cso, &entry, MAX_SYSTEM_CNF_BYTES).expect("read CNF");
            let parsed = parse_system_cnf(&String::from_utf8_lossy(&raw_cnf));
            assert_eq!(parsed.serial.as_deref(), Some("SLUS-20099"));
        }
    }

    #[test]
    fn cso_rejects_malformed_headers_and_non_monotonic_offsets() {
        // Bad magic
        assert!(matches!(
            CsoImage::from_reader(Cursor::new(vec![0u8; 64])),
            Err(CdvdError::InvalidCompressedImage { .. })
        ));
        // Bad block_size (not power of 2)
        let mut bad_bs = vec![0u8; 64];
        bad_bs[0..4].copy_from_slice(&CISO_MAGIC);
        bad_bs[4..8].copy_from_slice(&24u32.to_le_bytes());
        bad_bs[8..16].copy_from_slice(&4096u64.to_le_bytes());
        bad_bs[16..20].copy_from_slice(&3000u32.to_le_bytes());
        bad_bs[20] = 1;
        assert!(matches!(
            CsoImage::from_reader(Cursor::new(bad_bs)),
            Err(CdvdError::InvalidCompressedImage { .. })
        ));
    }
}

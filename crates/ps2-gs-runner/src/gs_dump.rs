//! Clean-room binary `.gs` and Zstd-compressed `.gs.zst` GS dump reader & synthetic encoder.
//!
//! Implements the exact binary stream layout defined in `docs/PS2_BLUEPRINT.md` §7
//! (`BLUEPRINT_GS_STATE_VERSION_V1 = 1`):
//! - Header: `u32 crc`, `u32 state_size`, `u32 state_version`, `[u64; 128]` internal GS registers,
//!   `4,194,304` bytes (`4 MiB`) swizzled eDRAM, and `8,192` bytes privileged registers.
//! - Opcodes: `0x00` Transfer (`PATH1`/`PATH2`/`PATH3`), `0x01` VSync (`Even`/`Odd`),
//!   `0x02` ReadFIFO2 (`LOCAL -> HOST` VRAM drain), `0x03` Privileged Register snapshot.
//!
//! External PCSX2 extended headers (`0xFFFF_FFFF` sentinel) and unverified `FreezeData` state
//! revisions are explicitly rejected fail-fast rather than guessed (`docs/GS_GUESSES.md` `G-037`).

use std::io::{Cursor, ErrorKind, Read, Write};
use std::str::FromStr;

use ps2_gs::vram::VRAM_SIZE_BYTES;
use ps2_gs::{
    GifStreamDecoder, GsState, GspCommand, GspSurfaceHint, PcrtFrame, Reg128, VsyncField,
    PRIVILEGED_REGS_SNAPSHOT_BYTES,
};
use thiserror::Error;

use crate::elf_emit::{normalize_gsp_to_priv_and_qwcs, ElfEmitError, NormalizedGspStream};

/// RFC 8878 Zstandard frame magic bytes (`0xFD2FB528` little-endian).
pub const ZSTD_FRAME_MAGIC: [u8; 4] = [0x28, 0xB5, 0x2F, 0xFD];

/// Sentinel used by external extended-header `.gs` dumps (`G-037`; rejected fail-fast).
pub const GS_DUMP_EXTENDED_MAGIC: u32 = 0xFFFF_FFFF;

/// Clean-room Blueprint §7 binary state schema version supported by `ps2-gs-runner`.
pub const BLUEPRINT_GS_STATE_VERSION_V1: u32 = 1;

/// Byte length of the serialized 128-entry raw internal GS register array (`128 * 8 = 1024`).
pub const GS_INTERNAL_REGS_BYTES: usize = 128 * 8;

/// Exact `state_size` for [`BLUEPRINT_GS_STATE_VERSION_V1`]:
/// `u32 state_version` (`4`) + `[u64; 128]` internal regs (`1024`) + `4 MiB` eDRAM (`4_194_304`).
pub const BLUEPRINT_STATE_SIZE_V1: u32 =
    4 + (GS_INTERNAL_REGS_BYTES as u32) + (VRAM_SIZE_BYTES as u32);

/// Explicit upper bound on total decompressed `.gs` stream size (`256 MiB`).
pub const MAX_GS_DUMP_BYTES: u64 = 256 * 1024 * 1024;

/// Explicit upper bound on opcode records executed in a single `.gs` replay.
pub const MAX_GS_DUMP_OPCODES: usize = 10_000_000;

/// Explicit upper bound on a single `0x00` Transfer payload (`64 MiB`).
pub const MAX_TRANSFER_BYTES: u32 = 64 * 1024 * 1024;

/// Explicit upper bound on a single `0x02` ReadFIFO2 request (`1,048,576` QWCs = `16 MiB`).
pub const MAX_READFIFO2_QWC: u32 = 1_048_576;

/// Binary `.gs` stream opcodes (`docs/PS2_BLUEPRINT.md` §7).
pub mod gs_opcode {
    pub const TRANSFER: u8 = 0x00;
    pub const VSYNC: u8 = 0x01;
    pub const READ_FIFO2: u8 = 0x02;
    pub const REGISTERS: u8 = 0x03;
}

/// Inclusive 0-based VSync frame index range (`--frame-range`).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct FrameRange {
    pub start: usize,
    pub end_inclusive: usize,
}

impl FrameRange {
    /// Return `true` when 0-based `frame_idx` falls inside this range.
    #[inline(always)]
    pub const fn contains(self, frame_idx: usize) -> bool {
        frame_idx >= self.start && frame_idx <= self.end_inclusive
    }
}

impl FromStr for FrameRange {
    type Err = String;

    fn from_str(spec: &str) -> Result<Self, Self::Err> {
        let trimmed = spec.trim();
        if trimmed.is_empty() {
            return Err("empty frame range".to_string());
        }
        if let Some((a, b)) = trimmed.split_once("..=") {
            let start = a
                .trim()
                .parse::<usize>()
                .map_err(|e| format!("invalid range start '{a}': {e}"))?;
            let end_inclusive = b
                .trim()
                .parse::<usize>()
                .map_err(|e| format!("invalid range end '{b}': {e}"))?;
            if start > end_inclusive {
                return Err(format!(
                    "frame range start ({start}) > end ({end_inclusive})"
                ));
            }
            return Ok(Self {
                start,
                end_inclusive,
            });
        }
        if let Some((a, b)) = trimmed.split_once("..") {
            let start = a
                .trim()
                .parse::<usize>()
                .map_err(|e| format!("invalid range start '{a}': {e}"))?;
            let end_excl = b
                .trim()
                .parse::<usize>()
                .map_err(|e| format!("invalid range end '{b}': {e}"))?;
            if end_excl == 0 || start >= end_excl {
                return Err(format!(
                    "exclusive frame range '{trimmed}' must have start < end"
                ));
            }
            return Ok(Self {
                start,
                end_inclusive: end_excl - 1,
            });
        }
        if let Some((a, b)) = trimmed.split_once('-') {
            let start = a
                .trim()
                .parse::<usize>()
                .map_err(|e| format!("invalid range start '{a}': {e}"))?;
            let end_inclusive = b
                .trim()
                .parse::<usize>()
                .map_err(|e| format!("invalid range end '{b}': {e}"))?;
            if start > end_inclusive {
                return Err(format!(
                    "frame range start ({start}) > end ({end_inclusive})"
                ));
            }
            return Ok(Self {
                start,
                end_inclusive,
            });
        }
        let single = trimmed
            .parse::<usize>()
            .map_err(|e| format!("invalid frame index '{trimmed}': {e}"))?;
        Ok(Self {
            start: single,
            end_inclusive: single,
        })
    }
}

/// Errors produced when parsing, validating, or replaying a `.gs` / `.gs.zst` dump.
#[derive(Debug, Error)]
pub enum GsDumpError {
    #[error("I/O error reading GS dump: {0}")]
    Io(#[from] std::io::Error),
    #[error("unexpected EOF while reading {0}")]
    UnexpectedEof(&'static str),
    #[error(
        "extended .gs header sentinel (0xFFFFFFFF) is not supported under clean-room Blueprint §7 \
         schema (see docs/GS_GUESSES.md G-037)"
    )]
    UnsupportedExtendedHeader,
    #[error(
        "unsupported .gs state schema: state_version={state_version}, state_size={state_size} \
         (expected clean-room Blueprint §7 state_version={BLUEPRINT_GS_STATE_VERSION_V1}, \
         state_size={BLUEPRINT_STATE_SIZE_V1}; see docs/GS_GUESSES.md G-037)"
    )]
    UnsupportedStateSchema { state_version: u32, state_size: u32 },
    #[error("decompressed .gs stream exceeded safety limit of {MAX_GS_DUMP_BYTES} bytes")]
    StreamLimitExceeded,
    #[error("opcode stream exceeded safety limit of {MAX_GS_DUMP_OPCODES} records")]
    OpcodeLimitExceeded,
    #[error("unknown .gs stream opcode 0x{0:02X}")]
    UnknownOpcode(u8),
    #[error("invalid Transfer GIF path {0} (expected 0=PATH1, 1=PATH2, or 2=PATH3)")]
    InvalidTransferPath(u8),
    #[error(
        "Transfer payload size {0} bytes is invalid (must be <= {MAX_TRANSFER_BYTES} and a multiple of 16)"
    )]
    InvalidTransferSize(u32),
    #[error("ReadFIFO2 size {0} QWCs exceeds safety limit {MAX_READFIFO2_QWC}")]
    ReadFifo2TooLarge(u32),
    #[error("invalid 8 KB privileged register snapshot length ({0} bytes)")]
    InvalidPrivSnapshotLen(usize),
    #[error("ELF/GSP normalization error while encoding synthetic .gs dump: {0}")]
    EncodeGsp(#[from] ElfEmitError),
}

/// One resolved VSync frame emitted by replaying a `.gs` / `.gs.zst` stream.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GsReplayFrame {
    pub frame_index: usize,
    pub field: VsyncField,
    pub frame: PcrtFrame,
}

/// Summary statistics from replaying a `.gs` / `.gs.zst` stream.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GsReplaySummary {
    pub crc: u32,
    pub state_version: u32,
    pub compressed_zstd: bool,
    pub transfer_count: usize,
    pub vsync_count: usize,
    pub read_fifo2_count: usize,
    pub read_fifo2_qwc_drained: usize,
    pub registers_count: usize,
    pub frames: Vec<GsReplayFrame>,
}

fn read_exact_or_eof<R: Read>(
    reader: &mut R,
    buf: &mut [u8],
    what: &'static str,
) -> Result<(), GsDumpError> {
    reader.read_exact(buf).map_err(|err| {
        if err.kind() == ErrorKind::UnexpectedEof {
            GsDumpError::UnexpectedEof(what)
        } else {
            GsDumpError::Io(err)
        }
    })
}

fn read_u8_or_eof<R: Read>(reader: &mut R, what: &'static str) -> Result<u8, GsDumpError> {
    let mut b = [0u8; 1];
    read_exact_or_eof(reader, &mut b, what)?;
    Ok(b[0])
}

fn read_u32_or_eof<R: Read>(reader: &mut R, what: &'static str) -> Result<u32, GsDumpError> {
    let mut b = [0u8; 4];
    read_exact_or_eof(reader, &mut b, what)?;
    Ok(u32::from_le_bytes(b))
}

/// Replay a `.gs` or Zstd-compressed `.gs.zst` binary stream from any [`Read`] source.
///
/// Automatically detects RFC 8878 Zstd frames from the leading 4 magic bytes (`0x28 0xB5 0x2F 0xFD`)
/// and enforces [`MAX_GS_DUMP_BYTES`] and [`MAX_GS_DUMP_OPCODES`] safety caps.
pub fn replay_gs_reader<R: Read>(
    mut reader: R,
    frame_range: Option<FrameRange>,
) -> Result<GsReplaySummary, GsDumpError> {
    let mut magic = [0u8; 4];
    read_exact_or_eof(&mut reader, &mut magic, "stream header magic/crc")?;
    let combined = Cursor::new(magic).chain(reader);

    if magic == ZSTD_FRAME_MAGIC {
        let decoder = zstd::stream::read::Decoder::new(combined)?;
        let mut bounded = decoder.take(MAX_GS_DUMP_BYTES.saturating_add(1));
        replay_uncompressed_gs_stream(&mut bounded, frame_range, true)
    } else {
        let mut bounded = combined.take(MAX_GS_DUMP_BYTES.saturating_add(1));
        replay_uncompressed_gs_stream(&mut bounded, frame_range, false)
    }
}

fn replay_uncompressed_gs_stream<R: Read>(
    reader: &mut std::io::Take<R>,
    frame_range: Option<FrameRange>,
    compressed_zstd: bool,
) -> Result<GsReplaySummary, GsDumpError> {
    let crc = read_u32_or_eof(reader, "header crc")?;
    if crc == GS_DUMP_EXTENDED_MAGIC {
        return Err(GsDumpError::UnsupportedExtendedHeader);
    }
    let state_size = read_u32_or_eof(reader, "header state_size")?;
    let state_version = read_u32_or_eof(reader, "header state_version")?;
    if state_version != BLUEPRINT_GS_STATE_VERSION_V1 || state_size != BLUEPRINT_STATE_SIZE_V1 {
        return Err(GsDumpError::UnsupportedStateSchema {
            state_version,
            state_size,
        });
    }

    let mut raw_regs_bytes = [0u8; GS_INTERNAL_REGS_BYTES];
    read_exact_or_eof(reader, &mut raw_regs_bytes, "header internal GS registers")?;
    let mut raw_regs = [0u64; 128];
    for (dst, chunk) in raw_regs.iter_mut().zip(raw_regs_bytes.chunks_exact(8)) {
        *dst = u64::from_le_bytes([
            chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6], chunk[7],
        ]);
    }

    let mut vram_bytes = vec![0u8; VRAM_SIZE_BYTES];
    read_exact_or_eof(reader, &mut vram_bytes, "header 4 MB eDRAM snapshot")?;

    let mut priv_bytes = vec![0u8; PRIVILEGED_REGS_SNAPSHOT_BYTES];
    read_exact_or_eof(
        reader,
        &mut priv_bytes,
        "header 8 KB privileged register snapshot",
    )?;

    let mut gs = GsState::new();
    if !gs.vram.load_bytes(&vram_bytes) {
        return Err(GsDumpError::UnexpectedEof("4 MB eDRAM snapshot"));
    }
    gs.hydrate_internal_regs_from_raw(&raw_regs);
    if !gs.load_privileged_snapshot(&priv_bytes) {
        return Err(GsDumpError::InvalidPrivSnapshotLen(priv_bytes.len()));
    }

    // Independent GIF stream decoders for PATH1 (0), PATH2 (1), and PATH3 (2).
    let mut decoders = [
        GifStreamDecoder::new(),
        GifStreamDecoder::new(),
        GifStreamDecoder::new(),
    ];

    let mut transfer_count = 0usize;
    let mut vsync_count = 0usize;
    let mut read_fifo2_count = 0usize;
    let mut read_fifo2_qwc_drained = 0usize;
    let mut registers_count = 0usize;
    let mut frames = Vec::new();
    let mut opcodes_seen = 0usize;
    let mut transfer_buf: Vec<u8> = Vec::new();

    loop {
        let mut op_byte = [0u8; 1];
        match reader.read(&mut op_byte)? {
            0 => break,
            _ => {
                if reader.limit() == 0 {
                    return Err(GsDumpError::StreamLimitExceeded);
                }
            }
        }
        opcodes_seen += 1;
        if opcodes_seen > MAX_GS_DUMP_OPCODES {
            return Err(GsDumpError::OpcodeLimitExceeded);
        }

        match op_byte[0] {
            gs_opcode::TRANSFER => {
                let path = read_u8_or_eof(reader, "Transfer path")?;
                if path > 2 {
                    return Err(GsDumpError::InvalidTransferPath(path));
                }
                let size_bytes = read_u32_or_eof(reader, "Transfer size_in_bytes")?;
                if size_bytes > MAX_TRANSFER_BYTES || (size_bytes & 15) != 0 {
                    return Err(GsDumpError::InvalidTransferSize(size_bytes));
                }
                transfer_buf.resize(size_bytes as usize, 0);
                read_exact_or_eof(reader, &mut transfer_buf, "Transfer GIF payload")?;
                if reader.limit() == 0 {
                    return Err(GsDumpError::StreamLimitExceeded);
                }
                let decoder = &mut decoders[usize::from(path)];
                for chunk in transfer_buf.chunks_exact(16) {
                    let lo = u64::from_le_bytes([
                        chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6],
                        chunk[7],
                    ]);
                    let hi = u64::from_le_bytes([
                        chunk[8], chunk[9], chunk[10], chunk[11], chunk[12], chunk[13], chunk[14],
                        chunk[15],
                    ]);
                    let _ = decoder.feed_qwc(&mut gs, Reg128::from_u64_pair(lo, hi));
                }
                transfer_count += 1;
            }
            gs_opcode::VSYNC => {
                let field_raw = read_u8_or_eof(reader, "VSync field")?;
                let field = VsyncField::from_raw(field_raw);
                let frame_index = vsync_count;
                vsync_count += 1;
                let want_frame = match frame_range {
                    None => true,
                    Some(r) => r.contains(frame_index),
                };
                if want_frame {
                    if let Some(frame) = gs.readout_pcrtc_frame(field) {
                        frames.push(GsReplayFrame {
                            frame_index,
                            field,
                            frame,
                        });
                    }
                }
            }
            gs_opcode::READ_FIFO2 => {
                let qwc_count = read_u32_or_eof(reader, "ReadFIFO2 size_in_qwords")?;
                if qwc_count > MAX_READFIFO2_QWC {
                    return Err(GsDumpError::ReadFifo2TooLarge(qwc_count));
                }
                for _ in 0..qwc_count {
                    if gs.read_local_to_host_qwc().is_some() {
                        read_fifo2_qwc_drained += 1;
                    } else {
                        break;
                    }
                }
                read_fifo2_count += 1;
            }
            gs_opcode::REGISTERS => {
                read_exact_or_eof(reader, &mut priv_bytes, "Registers 8 KB snapshot")?;
                if reader.limit() == 0 {
                    return Err(GsDumpError::StreamLimitExceeded);
                }
                if !gs.load_privileged_snapshot(&priv_bytes) {
                    return Err(GsDumpError::InvalidPrivSnapshotLen(priv_bytes.len()));
                }
                registers_count += 1;
            }
            other => return Err(GsDumpError::UnknownOpcode(other)),
        }
    }

    Ok(GsReplaySummary {
        crc,
        state_version,
        compressed_zstd,
        transfer_count,
        vsync_count,
        read_fifo2_count,
        read_fifo2_qwc_drained,
        registers_count,
        frames,
    })
}

/// Write a Blueprint §7 `.gs` header (`BLUEPRINT_GS_STATE_VERSION_V1`) from `initial_gs`.
pub fn write_gs_header<W: Write>(
    writer: &mut W,
    crc: u32,
    initial_gs: &GsState,
) -> Result<(), GsDumpError> {
    writer.write_all(&crc.to_le_bytes())?;
    writer.write_all(&BLUEPRINT_STATE_SIZE_V1.to_le_bytes())?;
    writer.write_all(&BLUEPRINT_GS_STATE_VERSION_V1.to_le_bytes())?;
    for &reg in &initial_gs.regs.raw {
        writer.write_all(&reg.to_le_bytes())?;
    }
    let mut vram_bytes = vec![0u8; VRAM_SIZE_BYTES];
    let _ = initial_gs.vram.write_bytes_to(&mut vram_bytes);
    writer.write_all(&vram_bytes)?;

    let mut priv_bytes = vec![0u8; PRIVILEGED_REGS_SNAPSHOT_BYTES];
    let _ = initial_gs
        .regs
        .write_privileged_snapshot_to(&mut priv_bytes);
    writer.write_all(&priv_bytes)?;
    Ok(())
}

/// Append a `0x00` Transfer opcode (`path` in `0..=2`, `qwcs` as `[lo, hi]` pairs).
pub fn write_gs_transfer<W: Write>(
    writer: &mut W,
    path: u8,
    qwcs: &[[u64; 2]],
) -> Result<(), GsDumpError> {
    if path > 2 {
        return Err(GsDumpError::InvalidTransferPath(path));
    }
    let size_bytes = u32::try_from(qwcs.len().saturating_mul(16))
        .map_err(|_| GsDumpError::InvalidTransferSize(u32::MAX))?;
    if size_bytes > MAX_TRANSFER_BYTES {
        return Err(GsDumpError::InvalidTransferSize(size_bytes));
    }
    writer.write_all(&[gs_opcode::TRANSFER, path])?;
    writer.write_all(&size_bytes.to_le_bytes())?;
    for &[lo, hi] in qwcs {
        writer.write_all(&lo.to_le_bytes())?;
        writer.write_all(&hi.to_le_bytes())?;
    }
    Ok(())
}

/// Append a `0x01` VSync opcode (`field = Even | Odd`).
pub fn write_gs_vsync<W: Write>(writer: &mut W, field: VsyncField) -> Result<(), GsDumpError> {
    writer.write_all(&[gs_opcode::VSYNC, field as u8])?;
    Ok(())
}

/// Append a `0x02` ReadFIFO2 opcode draining `qwc_count` quadwords from `LOCAL -> HOST`.
pub fn write_gs_readfifo2<W: Write>(writer: &mut W, qwc_count: u32) -> Result<(), GsDumpError> {
    if qwc_count > MAX_READFIFO2_QWC {
        return Err(GsDumpError::ReadFifo2TooLarge(qwc_count));
    }
    writer.write_all(&[gs_opcode::READ_FIFO2])?;
    writer.write_all(&qwc_count.to_le_bytes())?;
    Ok(())
}

/// Append a `0x03` Registers opcode (`8,192`-byte privileged register snapshot).
pub fn write_gs_registers<W: Write>(writer: &mut W, gs: &GsState) -> Result<(), GsDumpError> {
    let mut priv_bytes = vec![0u8; PRIVILEGED_REGS_SNAPSHOT_BYTES];
    let _ = gs.regs.write_privileged_snapshot_to(&mut priv_bytes);
    writer.write_all(&[gs_opcode::REGISTERS])?;
    writer.write_all(&priv_bytes)?;
    Ok(())
}

/// Encode a clean-room `.gsp` command stream into an uncompressed Blueprint §7 `.gs` binary dump.
pub fn encode_gsp_to_gs_bytes(
    commands: &[GspCommand],
    surface: &GspSurfaceHint,
    crc: u32,
) -> Result<Vec<u8>, GsDumpError> {
    let NormalizedGspStream {
        priv_writes,
        qwc_stream,
    } = normalize_gsp_to_priv_and_qwcs(commands, surface)?;
    let initial_gs = GsState::new();
    let mut priv_gs = GsState::new();
    for (off, val) in priv_writes {
        priv_gs.write_privileged_display(off, val);
    }

    let mut out = Vec::with_capacity(
        (BLUEPRINT_STATE_SIZE_V1 as usize)
            + PRIVILEGED_REGS_SNAPSHOT_BYTES * 2
            + qwc_stream.len() * 16
            + 64,
    );
    write_gs_header(&mut out, crc, &initial_gs)?;
    write_gs_registers(&mut out, &priv_gs)?;
    write_gs_transfer(&mut out, 2, &qwc_stream)?;
    write_gs_vsync(&mut out, VsyncField::Even)?;
    Ok(out)
}

/// Encode a clean-room `.gsp` command stream into a Zstd-compressed `.gs.zst` binary dump.
pub fn encode_gsp_to_gs_zst_bytes(
    commands: &[GspCommand],
    surface: &GspSurfaceHint,
    crc: u32,
    level: i32,
) -> Result<Vec<u8>, GsDumpError> {
    let raw = encode_gsp_to_gs_bytes(commands, surface, crc)?;
    let compressed = zstd::stream::encode_all(Cursor::new(raw), level)?;
    Ok(compressed)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    use ps2_gs::{execute_gsp_script, gs_reg, parse_gsp_script, PixelFormat};

    use crate::elf_emit::DisplaySetupRegs;
    use crate::{extract_rgb_image, DumpRect};

    fn repo_path(rel: &str) -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("..")
            .join(rel)
    }

    #[test]
    fn frame_range_parser_accepts_single_dash_inclusive_and_exclusive_forms() {
        assert_eq!(
            FrameRange::from_str("3").expect("single"),
            FrameRange {
                start: 3,
                end_inclusive: 3
            }
        );
        assert_eq!(
            FrameRange::from_str("1-4").expect("dash"),
            FrameRange {
                start: 1,
                end_inclusive: 4
            }
        );
        assert_eq!(
            FrameRange::from_str("2..=5").expect("inclusive"),
            FrameRange {
                start: 2,
                end_inclusive: 5
            }
        );
        assert_eq!(
            FrameRange::from_str("0..3").expect("exclusive"),
            FrameRange {
                start: 0,
                end_inclusive: 2
            }
        );
        assert!(FrameRange::from_str("5-2").is_err());
        assert!(FrameRange::from_str("2..2").is_err());
        assert!(FrameRange::from_str("").is_err());
    }

    #[test]
    fn pcrtc_readout_matches_direct_extract_rgb_for_render_fixtures_04_to_06() {
        let fixtures = [
            "tests/gs_render/04_sprite_flat.gsp",
            "tests/gs_render/05_triangle_flat.gsp",
            "tests/gs_render/06_triangle_gouraud.gsp",
        ];
        for rel in fixtures {
            let src = std::fs::read_to_string(repo_path(rel)).expect("read fixture");
            let mut gs = GsState::new();
            let hint = execute_gsp_script(&mut gs, &src)
                .expect("execute gsp")
                .expect("surface directive");
            DisplaySetupRegs::from_surface(&hint).apply_to_gs(&mut gs);

            let direct = extract_rgb_image(&gs, DumpRect::from(hint)).expect("direct rgb");
            let pcrtc = gs
                .readout_pcrtc_frame(VsyncField::Even)
                .expect("pcrtc readout");
            assert_eq!(pcrtc.width, direct.width, "{rel} width");
            assert_eq!(pcrtc.height, direct.height, "{rel} height");
            assert_eq!(pcrtc.rgb.len(), direct.pixels.len() * 3, "{rel} len");

            for (i, &[r, g, b]) in direct.pixels.iter().enumerate() {
                assert_eq!(
                    &pcrtc.rgb[i * 3..i * 3 + 3],
                    &[r, g, b],
                    "{rel} pixel mismatch at index {i}"
                );
            }
        }
    }

    #[test]
    fn synthetic_gs_and_gs_zst_roundtrip_match_direct_gsp_pngs_bit_exact() {
        let fixtures = [
            "tests/gs_render/04_sprite_flat.gsp",
            "tests/gs_render/05_triangle_flat.gsp",
            "tests/gs_render/06_triangle_gouraud.gsp",
            "tests/gs_render/10_tex_psmct32_uv_modulate.gsp",
            "tests/gs_render/20_tex_blend_fog_combo.gsp",
        ];

        for (idx, rel) in fixtures.iter().enumerate() {
            let src = std::fs::read_to_string(repo_path(rel)).expect("read fixture");
            let cmds = parse_gsp_script(&src).expect("parse gsp");
            let mut direct_gs = GsState::new();
            let hint = execute_gsp_script(&mut direct_gs, &src)
                .expect("execute gsp")
                .expect("surface");
            let direct = extract_rgb_image(&direct_gs, DumpRect::from(hint)).expect("direct rgb");
            let expected_rgb: Vec<u8> = direct.pixels.iter().flatten().copied().collect();

            let crc = 0x1000_0000 + idx as u32;
            let raw_gs = encode_gsp_to_gs_bytes(&cmds, &hint, crc).expect("encode .gs");
            let zst_gs = encode_gsp_to_gs_zst_bytes(&cmds, &hint, crc, 1).expect("encode .gs.zst");
            assert_eq!(&zst_gs[0..4], &ZSTD_FRAME_MAGIC);
            assert!(
                zst_gs.len() < raw_gs.len(),
                "Zstd should compress 4 MiB zeroed eDRAM cleanly"
            );

            for (label, bytes, expect_zst) in [(".gs", raw_gs, false), (".gs.zst", zst_gs, true)] {
                let summary = replay_gs_reader(Cursor::new(bytes), None).expect("replay");
                assert_eq!(summary.crc, crc);
                assert_eq!(summary.state_version, BLUEPRINT_GS_STATE_VERSION_V1);
                assert_eq!(summary.compressed_zstd, expect_zst);
                assert_eq!(summary.transfer_count, 1);
                assert_eq!(summary.vsync_count, 1);
                assert_eq!(summary.registers_count, 1);
                assert_eq!(summary.frames.len(), 1);
                let frame = &summary.frames[0].frame;
                assert_eq!((frame.width, frame.height), (direct.width, direct.height));
                assert_eq!(
                    frame.rgb, expected_rgb,
                    "{rel} ({label}) RGB parity mismatch"
                );
            }
        }
    }

    #[test]
    fn gs_dump_handles_multi_frame_range_readfifo2_and_midstream_registers_flip() {
        // Initial VRAM: page 0 = solid red (0x8000_00FF), page 1 = solid green (0x8000_FF00).
        let mut init_gs = GsState::new();
        for y in 0..2 {
            for x in 0..4 {
                init_gs
                    .vram
                    .write_pixel_raw(PixelFormat::Psmct32, 0, 1, x, y, 0x8000_00FF);
                init_gs
                    .vram
                    .write_pixel_raw(PixelFormat::Psmct32, 32, 1, x, y, 0x8000_FF00);
            }
        }
        let hint0 = GspSurfaceHint {
            bp_blocks: 0,
            bw: 1,
            format: PixelFormat::Psmct32,
            width: 4,
            height: 2,
        };
        DisplaySetupRegs::from_surface(&hint0).apply_to_gs(&mut init_gs);

        let mut page1_gs = GsState::new();
        let hint1 = GspSurfaceHint {
            bp_blocks: 32, // FBP = 1
            bw: 1,
            format: PixelFormat::Psmct32,
            width: 4,
            height: 2,
        };
        DisplaySetupRegs::from_surface(&hint1).apply_to_gs(&mut page1_gs);

        // Build stream:
        // - Header (page 0 visible)
        // - VSync frame 0 (Even -> red 4x2)
        // - Transfer PATH1 setting up TRXDIR=1 (4x2 = 2 QWCs) + ReadFIFO2(2)
        // - Registers opcode flipping DISPFB1 to page 1 (green)
        // - VSync frame 1 (Odd -> green 4x2)
        let mut stream = Vec::new();
        write_gs_header(&mut stream, 0xCAFE_BABE, &init_gs).expect("header");
        write_gs_vsync(&mut stream, VsyncField::Even).expect("vsync 0");

        let tag = 4u64 | (1u64 << 15) | (1u64 << 60);
        let setup_readback = [
            [tag, 0x0Eu64],
            [1u64 << 16, u64::from(gs_reg::BITBLTBUF)],
            [0u64, u64::from(gs_reg::TRXPOS)],
            [(2u64 << 32) | 4u64, u64::from(gs_reg::TRXREG)],
            [1u64, u64::from(gs_reg::TRXDIR)],
        ];
        write_gs_transfer(&mut stream, 0, &setup_readback).expect("path1 transfer");
        write_gs_readfifo2(&mut stream, 2).expect("readfifo2");
        write_gs_registers(&mut stream, &page1_gs).expect("registers flip");
        write_gs_vsync(&mut stream, VsyncField::Odd).expect("vsync 1");

        // Replay all frames first.
        let all = replay_gs_reader(Cursor::new(&stream), None).expect("replay all");
        assert_eq!(all.vsync_count, 2);
        assert_eq!(all.read_fifo2_count, 1);
        assert_eq!(all.read_fifo2_qwc_drained, 2);
        assert_eq!(all.registers_count, 1);
        assert_eq!(all.frames.len(), 2);
        assert_eq!(all.frames[0].field, VsyncField::Even);
        assert_eq!(&all.frames[0].frame.rgb[0..3], &[0xFF, 0x00, 0x00]);
        assert_eq!(all.frames[1].field, VsyncField::Odd);
        assert_eq!(&all.frames[1].frame.rgb[0..3], &[0x00, 0xFF, 0x00]);

        // Replay filtered to frame 1 only (`--frame-range 1`).
        let only_second = replay_gs_reader(
            Cursor::new(&stream),
            Some(FrameRange {
                start: 1,
                end_inclusive: 1,
            }),
        )
        .expect("replay range");
        assert_eq!(only_second.vsync_count, 2);
        assert_eq!(only_second.frames.len(), 1);
        assert_eq!(only_second.frames[0].frame_index, 1);
        assert_eq!(&only_second.frames[0].frame.rgb[0..3], &[0x00, 0xFF, 0x00]);
    }

    #[test]
    fn gs_dump_rejects_extended_magic_bad_version_truncated_and_unknown_opcode() {
        // Extended 0xFFFF_FFFF sentinel
        let ext = [0xFFu8; 16];
        assert!(matches!(
            replay_gs_reader(Cursor::new(&ext), None),
            Err(GsDumpError::UnsupportedExtendedHeader)
        ));

        // Unknown state_version = 9
        let mut bad_ver = Vec::new();
        bad_ver.extend_from_slice(&0x1234_5678u32.to_le_bytes());
        bad_ver.extend_from_slice(&BLUEPRINT_STATE_SIZE_V1.to_le_bytes());
        bad_ver.extend_from_slice(&9u32.to_le_bytes());
        assert!(matches!(
            replay_gs_reader(Cursor::new(&bad_ver), None),
            Err(GsDumpError::UnsupportedStateSchema {
                state_version: 9,
                ..
            })
        ));

        // Truncated header
        let mut trunc = Vec::new();
        trunc.extend_from_slice(&0u32.to_le_bytes());
        trunc.extend_from_slice(&BLUEPRINT_STATE_SIZE_V1.to_le_bytes());
        trunc.extend_from_slice(&BLUEPRINT_GS_STATE_VERSION_V1.to_le_bytes());
        trunc.extend_from_slice(&[0u8; 64]);
        assert!(matches!(
            replay_gs_reader(Cursor::new(&trunc), None),
            Err(GsDumpError::UnexpectedEof(_))
        ));

        // Valid header followed by unknown opcode 0x7F
        let gs = GsState::new();
        let mut bad_op = Vec::new();
        write_gs_header(&mut bad_op, 1, &gs).expect("header");
        bad_op.push(0x7F);
        assert!(matches!(
            replay_gs_reader(Cursor::new(&bad_op), None),
            Err(GsDumpError::UnknownOpcode(0x7F))
        ));
    }
}

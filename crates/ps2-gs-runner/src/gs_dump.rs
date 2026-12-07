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

use std::fs::{self, File};
use std::io::{self, BufWriter, Cursor, ErrorKind, Read, Write};
use std::path::Path;
use std::str::FromStr;
use std::time::Instant;

use ps2_gs::vram::{PixelFormat, VRAM_SIZE_BYTES};
use ps2_gs::{
    gs_reg, GifStreamDecoder, GsBackend, GsBackendTelemetry, GsState, GspCommand, GspSurfaceHint,
    PcrtFrame, Reg128, VsyncField, PRIVILEGED_REGS_SNAPSHOT_BYTES,
};
use thiserror::Error;

use crate::elf_emit::{
    normalize_gsp_to_priv_and_qwcs, DisplaySetupRegs, ElfEmitError, NormalizedGspStream,
};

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

/// File-backed stream writer supporting uncompressed `.gs` and Zstd-compressed `.gs.zst` outputs.
///
/// Automatically finalizes the RFC 8878 Zstandard frame on drop when writing `.gs.zst`.
pub enum GsDumpFileWriter {
    Raw(BufWriter<File>),
    Zstd(zstd::stream::write::AutoFinishEncoder<'static, BufWriter<File>>),
}

impl Write for GsDumpFileWriter {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        match self {
            Self::Raw(w) => w.write(buf),
            Self::Zstd(w) => w.write(buf),
        }
    }

    fn flush(&mut self) -> io::Result<()> {
        match self {
            Self::Raw(w) => w.flush(),
            Self::Zstd(w) => w.flush(),
        }
    }
}

/// Create a boxed streaming `.gs` / `.gs.zst` file writer (compressing automatically on `.zst`).
pub fn create_gs_dump_file_writer(path: &Path) -> io::Result<Box<dyn Write + Send>> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)?;
        }
    }
    let file = File::create(path)?;
    let buf = BufWriter::with_capacity(256 * 1024, file);
    let is_zst = path
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("zst"));
    if is_zst {
        let enc = zstd::stream::write::Encoder::new(buf, 1)?.auto_finish();
        Ok(Box::new(GsDumpFileWriter::Zstd(enc)))
    } else {
        Ok(Box::new(GsDumpFileWriter::Raw(buf)))
    }
}

/// Replay a `.gs` or Zstd-compressed `.gs.zst` binary stream from any [`Read`] source using the
/// reference software GS backend.
///
/// Automatically detects RFC 8878 Zstd frames from the leading 4 magic bytes (`0x28 0xB5 0x2F 0xFD`)
/// and enforces [`MAX_GS_DUMP_BYTES`] and [`MAX_GS_DUMP_OPCODES`] safety caps.
pub fn replay_gs_reader<R: Read>(
    reader: R,
    frame_range: Option<FrameRange>,
) -> Result<GsReplaySummary, GsDumpError> {
    let mut backend = GsBackend::new_sw();
    replay_gs_reader_with_backend(reader, &mut backend, frame_range)
}

/// Replay a `.gs` or Zstd-compressed `.gs.zst` binary stream onto an arbitrary [`GsBackend`]
/// (`Sw` or `Vulkan`), maintaining independent per-path `[GifStreamDecoder; 3]` state for
/// `PATH1` (`0`), `PATH2` (`1`), and `PATH3` (`2`).
pub fn replay_gs_reader_with_backend<R: Read>(
    mut reader: R,
    backend: &mut GsBackend,
    frame_range: Option<FrameRange>,
) -> Result<GsReplaySummary, GsDumpError> {
    let mut magic = [0u8; 4];
    read_exact_or_eof(&mut reader, &mut magic, "stream header magic/crc")?;
    let combined = Cursor::new(magic).chain(reader);

    if magic == ZSTD_FRAME_MAGIC {
        let decoder = zstd::stream::read::Decoder::new(combined)?;
        let mut bounded = decoder.take(MAX_GS_DUMP_BYTES.saturating_add(1));
        replay_uncompressed_gs_stream_with_backend(&mut bounded, backend, frame_range, true)
    } else {
        let mut bounded = combined.take(MAX_GS_DUMP_BYTES.saturating_add(1));
        replay_uncompressed_gs_stream_with_backend(&mut bounded, backend, frame_range, false)
    }
}

fn replay_uncompressed_gs_stream_with_backend<R: Read>(
    reader: &mut std::io::Take<R>,
    backend: &mut GsBackend,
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
    for (dst, chunk) in raw_regs.iter_mut().zip(raw_regs_bytes.as_chunks::<8>().0) {
        *dst = u64::from_le_bytes(*chunk);
    }

    let mut vram_bytes = vec![0u8; VRAM_SIZE_BYTES];
    read_exact_or_eof(reader, &mut vram_bytes, "header 4 MB eDRAM snapshot")?;

    let mut priv_bytes = vec![0u8; PRIVILEGED_REGS_SNAPSHOT_BYTES];
    read_exact_or_eof(
        reader,
        &mut priv_bytes,
        "header 8 KB privileged register snapshot",
    )?;

    backend.reset();
    if !backend.load_vram_bytes(&vram_bytes) {
        return Err(GsDumpError::UnexpectedEof("4 MB eDRAM snapshot"));
    }
    backend.hydrate_internal_regs_from_raw(&raw_regs);
    if !backend.load_privileged_snapshot(&priv_bytes) {
        return Err(GsDumpError::InvalidPrivSnapshotLen(priv_bytes.len()));
    }

    // Independent GIF stream decoders keyed by path: PATH1 (0), PATH2 (1), and PATH3 (2).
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
                for chunk in transfer_buf.as_chunks::<16>().0 {
                    let lo = u64::from_le_bytes([
                        chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6],
                        chunk[7],
                    ]);
                    let hi = u64::from_le_bytes([
                        chunk[8], chunk[9], chunk[10], chunk[11], chunk[12], chunk[13], chunk[14],
                        chunk[15],
                    ]);
                    let _ = decoder.feed_qwc_backend(backend, Reg128::from_u64_pair(lo, hi));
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
                backend.flush_frame_end();
                if want_frame {
                    if let Some(frame) = backend.readout_pcrtc_frame(field) {
                        frames.push(GsReplayFrame {
                            frame_index,
                            field,
                            frame,
                        });
                    }
                }
                backend.on_frame_end();
            }
            gs_opcode::READ_FIFO2 => {
                let qwc_count = read_u32_or_eof(reader, "ReadFIFO2 size_in_qwords")?;
                if qwc_count > MAX_READFIFO2_QWC {
                    return Err(GsDumpError::ReadFifo2TooLarge(qwc_count));
                }
                for _ in 0..qwc_count {
                    if backend.read_local_to_host_qwc().is_some() {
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
                if !backend.load_privileged_snapshot(&priv_bytes) {
                    return Err(GsDumpError::InvalidPrivSnapshotLen(priv_bytes.len()));
                }
                registers_count += 1;
            }
            other => return Err(GsDumpError::UnknownOpcode(other)),
        }
    }

    backend.flush();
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

/// Default frame count for `--emit-bench-gs` (`120` frames -> `104` measured after `16` warmup -> real `P50` & `P99`).
pub const DEFAULT_BENCH_FRAMES: usize = 120;
/// Default draws per frame for `--emit-bench-gs` (`default` profile).
pub const DEFAULT_BENCH_DRAWS_PER_FRAME: usize = 512;
/// Default frame count for `w3-approx` / `w4-approx` heavy synthetic profiles (`36` frames -> `20` measured after `16` warmup).
pub const HEAVY_BENCH_FRAMES: usize = 36;
/// Default draws per frame for `w3-approx` (`~12,000` mixed textured/blended draws, `0` `c_gt80` feedback).
pub const W3_APPROX_DRAWS_PER_FRAME: usize = 12_000;
/// Default textured draw fraction for `w3-approx`.
pub const W3_APPROX_TEXTURED_FRACTION: f32 = 0.75;
/// Default total draws per frame for `w4-approx` (`3,000` `c_gt80` feedback + `5,000` standard draws).
pub const W4_APPROX_DRAWS_PER_FRAME: usize = 8_000;
/// Default `c_gt80` feedback draws per frame for `w4-approx`.
pub const W4_APPROX_FEEDBACK_DRAWS_PER_FRAME: usize = 3_000;
/// Default textured draw fraction for `w4-approx`.
pub const W4_APPROX_TEXTURED_FRACTION: f32 = 0.60;
/// Default deterministic PRNG seed for `--emit-bench-gs` (`"PS2BENCH"`).
pub const DEFAULT_BENCH_SEED: u64 = 0x5053_3242_454E_4348;
/// Explicit upper bound on `--frames` for `--emit-bench-gs`.
pub const MAX_BENCH_FRAMES: usize = 10_000;
/// Explicit upper bound on `--draws-per-frame` for `--emit-bench-gs`.
pub const MAX_BENCH_DRAWS_PER_FRAME: usize = 32_768;

/// Built-in BIOS-free, game-data-free synthetic GPU benchmark profiles.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub enum BenchProfile {
    /// Balanced 6-class GS workload (`512` draws/frame across opaque, mipmap, dual-src, `rt_copy`,
    /// shader-folded channel shuffle, and `c_ad` feedback).
    #[default]
    Default,
    /// Heavy draw-count 3D approximation (`~12,000` mixed textured/blended draws/frame, `0` `c_gt80`
    /// feedback draws, `0` CPU readbacks; synthetic counts only, zero game data).
    W3Approx,
    /// Heavy `c_gt80` destination-feedback approximation (`~3,000` overlapping `c_gt80` feedback
    /// draws/frame + `5,000` standard mixed textured/blended draws/frame, `0` CPU readbacks;
    /// synthetic counts only, zero game data).
    W4Approx,
}

impl BenchProfile {
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Default => "default",
            Self::W3Approx => "w3-approx",
            Self::W4Approx => "w4-approx",
        }
    }

    #[inline]
    pub const fn default_frames(self) -> usize {
        match self {
            Self::Default => DEFAULT_BENCH_FRAMES,
            Self::W3Approx | Self::W4Approx => HEAVY_BENCH_FRAMES,
        }
    }

    #[inline]
    pub const fn default_draws_per_frame(self) -> usize {
        match self {
            Self::Default => DEFAULT_BENCH_DRAWS_PER_FRAME,
            Self::W3Approx => W3_APPROX_DRAWS_PER_FRAME,
            Self::W4Approx => W4_APPROX_DRAWS_PER_FRAME,
        }
    }

    #[inline]
    pub const fn default_textured_fraction(self) -> Option<f32> {
        match self {
            Self::Default => None,
            Self::W3Approx => Some(W3_APPROX_TEXTURED_FRACTION),
            Self::W4Approx => Some(W4_APPROX_TEXTURED_FRACTION),
        }
    }

    #[inline]
    pub const fn default_feedback_draws_per_frame(self) -> Option<usize> {
        match self {
            Self::Default => None,
            Self::W3Approx => Some(0),
            Self::W4Approx => Some(W4_APPROX_FEEDBACK_DRAWS_PER_FRAME),
        }
    }
}

/// Configuration for clean-room BIOS-free synthetic `.gs` / `.gs.zst` benchmark dump emission.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct BenchGsConfig {
    pub frames: usize,
    pub draws_per_frame: usize,
    pub seed: u64,
    pub profile: BenchProfile,
    /// Optional fraction (`0.0..=1.0`) of draws that are textured (`PRIM.TME = 1`).
    /// When `None` and `profile == Default` with `feedback_draws_per_frame == None`, emits the
    /// exact legacy 6-class `bench_synth` stream byte-for-byte.
    pub textured_fraction: Option<f32>,
    /// Optional count (`0..=draws_per_frame`) of overlapping `c_gt80` `ExactFeedback` draws/frame.
    pub feedback_draws_per_frame: Option<usize>,
}

impl Default for BenchGsConfig {
    fn default() -> Self {
        Self::for_profile(BenchProfile::Default)
    }
}

impl BenchGsConfig {
    /// Construct default configuration for a given synthetic [`BenchProfile`].
    #[must_use]
    pub const fn for_profile(profile: BenchProfile) -> Self {
        Self {
            frames: profile.default_frames(),
            draws_per_frame: profile.default_draws_per_frame(),
            seed: DEFAULT_BENCH_SEED,
            profile,
            textured_fraction: profile.default_textured_fraction(),
            feedback_draws_per_frame: profile.default_feedback_draws_per_frame(),
        }
    }
}

/// Summary returned by [`emit_synthetic_bench_gs`].
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct BenchEmitStats {
    pub crc: u32,
    pub frames: usize,
    pub draws_per_frame: usize,
    pub total_draws: usize,
    pub total_qwcs: usize,
}

/// Deterministic xorshift64* PRNG (clean-room, zero external dependencies).
#[derive(Copy, Clone, Debug)]
struct BenchRng(u64);

impl BenchRng {
    fn new(seed: u64) -> Self {
        let s = if seed == 0 {
            0x9E37_79B9_7F4A_7C15
        } else {
            seed
        };
        Self(s)
    }

    #[inline]
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    #[inline]
    fn range_u32(&mut self, bound: u32) -> u32 {
        debug_assert!(bound > 0);
        (self.next_u64() % u64::from(bound)) as u32
    }
}

#[inline]
fn pack_xyz2(x_px: u32, y_px: u32, z: u32) -> u64 {
    let x16 = ((x_px & 0x0FFF) << 4) as u64;
    let y16 = ((y_px & 0x0FFF) << 4) as u64;
    x16 | (y16 << 16) | (u64::from(z) << 32)
}

#[inline]
fn pack_rgbaq(r: u8, g: u8, b: u8, a: u8, q: f32) -> u64 {
    u64::from(r)
        | (u64::from(g) << 8)
        | (u64::from(b) << 16)
        | (u64::from(a) << 24)
        | (u64::from(q.to_bits()) << 32)
}

#[inline]
fn pack_uv(u_px: u32, v_px: u32) -> u64 {
    let u14 = ((u_px << 4) + 8) & 0x3FFF;
    let v14 = ((v_px << 4) + 8) & 0x3FFF;
    u64::from(u14) | (u64::from(v14) << 16)
}

#[inline]
fn pack_st(s: f32, t: f32) -> u64 {
    u64::from(s.to_bits()) | (u64::from(t.to_bits()) << 32)
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn pack_tex0(
    tbp0: u32,
    tbw: u32,
    psm: u8,
    tw: u32,
    th: u32,
    tcc: bool,
    tfx: u8,
    cbp: u32,
    cpsm: u8,
    cld: u8,
) -> u64 {
    u64::from(tbp0 & 0x3FFF)
        | (u64::from(tbw & 0x3F) << 14)
        | (u64::from(psm & 0x3F) << 20)
        | (u64::from(tw & 0xF) << 26)
        | (u64::from(th & 0xF) << 30)
        | (u64::from(tcc) << 34)
        | (u64::from(tfx & 0x3) << 35)
        | (u64::from(cbp & 0x3FFF) << 37)
        | (u64::from(cpsm & 0xF) << 51)
        | (u64::from(cld & 0x7) << 61)
}

fn push_ad_chunked(qwcs: &mut Vec<[u64; 2]>, pairs: &[[u64; 2]]) {
    const MAX_NLOOP: usize = 16_384;
    for chunk in pairs.chunks(MAX_NLOOP) {
        let tag_lo = (chunk.len() as u64) | (1u64 << 15) | (1u64 << 60);
        qwcs.push([tag_lo, 0x0Eu64]);
        qwcs.extend_from_slice(chunk);
    }
}

/// Emit a deterministic, BIOS-free Blueprint §7 `.gs` stream exercising opaque Gouraud triangles,
/// `DualSrc` alpha blending, `ExactFeedback` (`c_ad`) layers, bounds-proven `PSMCT32` RT
/// self-sampling (`rt_copy`), mipmapped bilinear textures, and GPU `ChannelShuffle` (`PSMT8H`).
pub fn emit_synthetic_bench_gs<W: Write>(
    writer: &mut W,
    cfg: BenchGsConfig,
) -> Result<BenchEmitStats, GsDumpError> {
    assert!(
        cfg.frames >= 1 && cfg.frames <= MAX_BENCH_FRAMES,
        "bench frames must be in 1..={MAX_BENCH_FRAMES}"
    );
    assert!(
        cfg.draws_per_frame >= 1 && cfg.draws_per_frame <= MAX_BENCH_DRAWS_PER_FRAME,
        "bench draws_per_frame must be in 1..={MAX_BENCH_DRAWS_PER_FRAME}"
    );
    if let Some(frac) = cfg.textured_fraction {
        assert!(
            frac.is_finite() && (0.0..=1.0).contains(&frac),
            "bench textured_fraction must be finite in 0.0..=1.0"
        );
    }
    if let Some(fb_draws) = cfg.feedback_draws_per_frame {
        assert!(
            fb_draws <= cfg.draws_per_frame,
            "bench feedback_draws_per_frame ({fb_draws}) must be <= draws_per_frame ({})",
            cfg.draws_per_frame
        );
    }
    let use_legacy_default = cfg.profile == BenchProfile::Default
        && cfg.textured_fraction.is_none()
        && cfg.feedback_draws_per_frame.is_none();

    const WIDTH: u32 = 640;
    const HEIGHT: u32 = 448;
    const FBW: u32 = 10; // 640 px
    const FBP_A: u32 = 0; // pages 0..140
    const FBP_B: u32 = 140; // pages 140..280
    const ZBP: u32 = 280; // pages 280..420
    const MIP0_TBP: u32 = 420 * 32; // 64x64 PSMCT32 (pages 420..422)
    const MIP1_TBP: u32 = 422 * 32; // 32x32 PSMCT32 (page 422)
    const MIP2_TBP: u32 = 423 * 32; // 16x16 PSMCT32 (page 423)
    const CLUT_CBP: u32 = 424 * 32; // 256-entry PSMCT32 CLUT (page 424)

    let mut rng = BenchRng::new(cfg.seed);
    let mut initial_gs = GsState::new();

    // Populate deterministic 3-level mipmap pyramid (`64x64`, `32x32`, `16x16`) in initial VRAM.
    for (tbp, dim, tint) in [
        (MIP0_TBP, 64u32, 0x20u32),
        (MIP1_TBP, 32u32, 0x60u32),
        (MIP2_TBP, 16u32, 0xA0u32),
    ] {
        for y in 0..dim {
            for x in 0..dim {
                let checker = ((x >> 2) ^ (y >> 2)) & 1;
                let r = (((x * 255) / dim) + if checker != 0 { 40 } else { 0 }).min(255);
                let g = (((y * 255) / dim) + tint).min(255);
                let b = ((rng.next_u64() & 0x3F) as u32 + 96).min(255);
                let px = r | (g << 8) | (b << 16) | (0x80u32 << 24);
                initial_gs
                    .vram
                    .write_pixel_raw(PixelFormat::Psmct32, tbp, 1, x, y, px);
            }
        }
    }

    // Populate deterministic 256-entry PSMCT32 CLUT (`16x16` CSM1) for `PSMT8H` ChannelShuffle.
    for idx in 0..256u32 {
        let block = idx / 32;
        let in_block = idx % 32;
        let sub_row = match in_block / 8 {
            0 => 0,
            1 => 2,
            2 => 1,
            _ => 3,
        };
        let x = (in_block & 7) + ((block & 1) * 8);
        let y = (block / 2) * 4 + sub_row;
        let r = idx.wrapping_mul(3) & 0xFF;
        let g = idx.wrapping_mul(5).wrapping_add(40) & 0xFF;
        let b = (255 - idx) & 0xFF;
        let px = r | (g << 8) | (b << 16) | (0x80u32 << 24);
        initial_gs
            .vram
            .write_pixel_raw(PixelFormat::Psmct32, CLUT_CBP, 1, x, y, px);
    }

    let make_disp_gs = |fbp: u32| -> GsState {
        let mut g = GsState::new();
        let hint = GspSurfaceHint {
            bp_blocks: fbp * 32,
            bw: FBW,
            format: PixelFormat::Psmct32,
            width: WIDTH,
            height: HEIGHT,
        };
        DisplaySetupRegs::from_surface(&hint).apply_to_gs(&mut g);
        g
    };
    let disp_a = make_disp_gs(FBP_A);
    let disp_b = make_disp_gs(FBP_B);
    initial_gs.regs.priv_display = disp_a.regs.priv_display;

    let base_crc = (cfg.seed as u32) ^ ((cfg.seed >> 32) as u32) ^ 0xB3C4_0001;
    let crc = if use_legacy_default {
        base_crc
    } else {
        let profile_tag: u32 = match cfg.profile {
            BenchProfile::Default => 0x0001_0000,
            BenchProfile::W3Approx => 0x0003_0000,
            BenchProfile::W4Approx => 0x0004_0000,
        };
        let tex_q = (cfg.textured_fraction.unwrap_or(0.5) * 1000.0).round() as u32;
        let fb_n = cfg.feedback_draws_per_frame.unwrap_or(0) as u32;
        base_crc ^ profile_tag ^ (tex_q << 4) ^ fb_n.rotate_left(11)
    };
    write_gs_header(writer, crc, &initial_gs)?;

    // Partition `draws_per_frame` across the 6 PS2 GS workload classes (legacy `default` mode).
    let d = cfg.draws_per_frame;
    let (n_opaque, n_mipmap, n_dualsrc, n_rt_copy, n_shuffle, n_feedback) = if !use_legacy_default {
        (0, 0, 0, 0, 0, 0)
    } else if d >= 6 {
        let n_shuffle = (d * 2 / 100).max(1);
        let n_mipmap = (d * 8 / 100).max(1);
        let n_rt_copy = (d * 10 / 100).max(1);
        let n_feedback = (d * 15 / 100).max(1);
        let n_dualsrc = (d * 25 / 100).max(1);
        let used = n_shuffle + n_mipmap + n_rt_copy + n_feedback + n_dualsrc;
        let n_opaque = d.saturating_sub(used).max(1);
        let total = n_opaque + used;
        let adj_opaque = if total > d {
            n_opaque.saturating_sub(total - d)
        } else {
            n_opaque + (d - total)
        };
        (
            adj_opaque, n_mipmap, n_dualsrc, n_rt_copy, n_shuffle, n_feedback,
        )
    } else {
        (d, 0, 0, 0, 0, 0)
    };

    let scissor_val = (u64::from(WIDTH - 1) << 16) | (u64::from(HEIGHT - 1) << 48);
    let ztest_always = (1u64 << 16) | (1u64 << 17); // ZTE=1, ZTST=1 (ALWAYS)
    let ztest_gequal = (1u64 << 16) | (2u64 << 17); // ZTE=1, ZTST=2 (GEQUAL)
    let alpha_dualsrc = 0x44u64; // (Cs - Cd) * As + Cd
    let alpha_one_one = 0x48u64; // Cs * As + Cd (exact ONE, ONE additive blend)
    let alpha_cad_feedback = 0x54u64; // (Cs - Cd) * Ad + Cd -> ExactFeedback c_ad
    let alpha_cgt80_feedback = (0x90u64 << 32) | 0x64u64; // (Cs - Cd) * FIX(0x90) + Cd -> ExactFeedback c_gt80
    let miptbp1_val =
        u64::from(MIP1_TBP) | (1u64 << 14) | (u64::from(MIP2_TBP) << 20) | (1u64 << 34);
    let tex0_mip = pack_tex0(MIP0_TBP, 1, 0, 6, 6, true, 0, 0, 0, 0);
    let tex0_levels = [
        pack_tex0(MIP0_TBP, 1, 0, 6, 6, true, 0, 0, 0, 0), // 64x64 PSMCT32
        pack_tex0(MIP1_TBP, 1, 0, 5, 5, true, 0, 0, 0, 0), // 32x32 PSMCT32
        pack_tex0(MIP2_TBP, 1, 0, 4, 4, true, 0, 0, 0, 0), // 16x16 PSMCT32
    ];
    // LCM=0, MXL=2, MMAG=1 (LINEAR), MMIN=5 (LINEAR_MIPMAP_LINEAR), MTBA=0
    let tex1_mip = (2u64 << 2) | (1u64 << 5) | (5u64 << 6);
    let tex1_bilinear = (1u64 << 5) | (1u64 << 6); // MXL=0, MMAG=1, MMIN=1

    let mut pairs: Vec<[u64; 2]> = Vec::with_capacity(d * 10 + 64);
    let mut qwcs: Vec<[u64; 2]> = Vec::with_capacity(d * 10 + 96);
    let mut total_qwcs = 0usize;

    for frame_idx in 0..cfg.frames {
        pairs.clear();
        qwcs.clear();
        let fbp = if (frame_idx & 1) == 0 { FBP_A } else { FBP_B };
        let frame_reg = u64::from(fbp) | (u64::from(FBW) << 16);
        let zbuf_reg = u64::from(ZBP);

        // 0. Frame setup + full-screen clear (`0..640 x 0..448`, `Z=0`, deterministic bg color).
        pairs.push([1, u64::from(gs_reg::PRMODECONT)]);
        pairs.push([1, u64::from(gs_reg::COLCLAMP)]);
        pairs.push([0, u64::from(gs_reg::DTHE)]);
        pairs.push([0, u64::from(gs_reg::PABE)]);
        pairs.push([0, u64::from(gs_reg::FBA_1)]);
        pairs.push([0, u64::from(gs_reg::SCANMSK)]);
        pairs.push([0, u64::from(gs_reg::XYOFFSET_1)]);
        pairs.push([scissor_val, u64::from(gs_reg::SCISSOR_1)]);
        pairs.push([frame_reg, u64::from(gs_reg::FRAME_1)]);
        pairs.push([zbuf_reg, u64::from(gs_reg::ZBUF_1)]);
        pairs.push([ztest_always, u64::from(gs_reg::TEST_1)]);
        pairs.push([6, u64::from(gs_reg::PRIM)]); // Opaque Sprite
        let bg_r = (16 + ((frame_idx * 3) & 0x1F)) as u8;
        let bg_g = (24 + ((frame_idx * 5) & 0x1F)) as u8;
        let bg_b = (48 + ((frame_idx * 7) & 0x3F)) as u8;
        pairs.push([
            pack_rgbaq(bg_r, bg_g, bg_b, 0x40, 1.0),
            u64::from(gs_reg::RGBAQ),
        ]);
        pairs.push([pack_xyz2(0, 0, 0), u64::from(gs_reg::XYZ2)]);
        pairs.push([pack_xyz2(WIDTH, HEIGHT, 0), u64::from(gs_reg::XYZ2)]);

        if !use_legacy_default {
            // Parameterized heavy profile (`w3-approx`, `w4-approx`, or custom `--textured-fraction`
            // / `--feedback-draws-per-frame`): synthetic counts only, zero game data, 0 CPU readbacks.
            let tex_frac = cfg.textured_fraction.unwrap_or(0.5);
            let n_fb = cfg.feedback_draws_per_frame.unwrap_or(0).min(d);
            let n_std = d.saturating_sub(n_fb);
            let n_std_tex = ((n_std as f64) * f64::from(tex_frac)).round() as usize;
            let n_std_tex = n_std_tex.min(n_std);
            let n_fb_tex = ((n_fb as f64) * f64::from(tex_frac)).round() as usize;
            let n_fb_tex = n_fb_tex.min(n_fb);

            pairs.push([ztest_gequal, u64::from(gs_reg::TEST_1)]);
            pairs.push([tex1_bilinear, u64::from(gs_reg::TEX1_1)]);
            pairs.push([0x5, u64::from(gs_reg::CLAMP_1)]); // CLAMP

            // A. Standard mixed textured/untextured `DualSrcFast` + `OneOne` draws.
            //    Alternate cached texture slots (`MIP0/1/2`) and blend modes so consecutive draws
            //    exercise realistic per-draw state changes without collapsing to 1 coalesced draw.
            let mut cur_tex_slot = usize::MAX;
            let mut cur_alpha = u64::MAX;
            let mut cur_prim = u64::MAX;
            let mut std_tex_emitted = 0usize;
            for i in 0..n_std {
                // Distribute textured draws evenly across `0..n_std` via Bresenham accumulator.
                let want_tex =
                    std_tex_emitted < n_std_tex && ((i + 1) * n_std_tex > std_tex_emitted * n_std);
                if want_tex {
                    std_tex_emitted += 1;
                }
                let use_one_one = (i % 16) == 15;
                let want_alpha = if use_one_one {
                    alpha_one_one
                } else {
                    alpha_dualsrc
                };
                if want_alpha != cur_alpha {
                    pairs.push([want_alpha, u64::from(gs_reg::ALPHA_1)]);
                    cur_alpha = want_alpha;
                }
                let want_prim = if want_tex {
                    // Triangle | IIP | TME | ABE
                    3 | (1 << 3) | (1 << 4) | (1 << 6)
                } else {
                    // Triangle | IIP | ABE (alternate with opaque on even/odd when all untextured)
                    if n_std_tex == 0 && (i & 1) == 1 && !use_one_one {
                        3 | (1 << 3)
                    } else {
                        3 | (1 << 3) | (1 << 6)
                    }
                };
                if want_prim != cur_prim {
                    pairs.push([want_prim, u64::from(gs_reg::PRIM)]);
                    cur_prim = want_prim;
                }
                if want_tex {
                    // Cycle cached mip textures every draw so `GsGeometryAssembler` emits distinct draws
                    // while staying 100% resident in `tex_cache` (`0` uploads, `0` readbacks).
                    let slot = i % tex0_levels.len();
                    if slot != cur_tex_slot {
                        pairs.push([tex0_levels[slot], u64::from(gs_reg::TEX0_1)]);
                        cur_tex_slot = slot;
                    }
                } else if n_std_tex == 0 {
                    cur_tex_slot = usize::MAX;
                }

                let cx = 24 + rng.range_u32(WIDTH - 48);
                let cy = 24 + rng.range_u32(HEIGHT - 48);
                let dx = 14 + rng.range_u32(44);
                let dy = 14 + rng.range_u32(44);
                let z = 0x0020_0000 + rng.range_u32(0x00C0_0000);
                let c = rng.next_u64();
                let a = (0x20 + (rng.next_u64() & 0x5F)) as u8; // 0x20..=0x7F (<= 0x80 DualSrc safe)
                let rgba = pack_rgbaq(c as u8, (c >> 8) as u8, (c >> 16) as u8, a, 1.0);
                pairs.push([rgba, u64::from(gs_reg::RGBAQ)]);
                if want_tex {
                    pairs.push([pack_st(0.0, 0.0), u64::from(gs_reg::ST)]);
                }
                pairs.push([
                    pack_xyz2(cx, cy.saturating_sub(dy / 2), z),
                    u64::from(gs_reg::XYZ2),
                ]);
                if want_tex {
                    pairs.push([pack_st(1.0, 0.0), u64::from(gs_reg::ST)]);
                }
                pairs.push([
                    pack_xyz2(cx.saturating_sub(dx / 2), (cy + dy / 2).min(HEIGHT - 1), z),
                    u64::from(gs_reg::XYZ2),
                ]);
                if want_tex {
                    pairs.push([pack_st(0.5, 1.0), u64::from(gs_reg::ST)]);
                }
                pairs.push([
                    pack_xyz2(
                        (cx + dx / 2).min(WIDTH - 1),
                        (cy + dy / 2).min(HEIGHT - 1),
                        z,
                    ),
                    u64::from(gs_reg::XYZ2),
                ]);
            }

            // B. Overlapping `c_gt80` `ExactFeedback` sprites (`ALPHA.C=2 (FIX), FIX=0x90 > 0x80`).
            //    Center-overlapping bounds guarantee each consecutive draw triggers a real feedback
            //    snapshot + render pass split (`FeedbackReason::CGt80`), mirroring heavy translucent
            //    overlay scenes while using purely synthetic counts and colors.
            if n_fb > 0 {
                pairs.push([ztest_always, u64::from(gs_reg::TEST_1)]);
                pairs.push([alpha_cgt80_feedback, u64::from(gs_reg::ALPHA_1)]);
                let mut fb_prim = u64::MAX;
                let mut fb_tex_slot = usize::MAX;
                let mut fb_tex_emitted = 0usize;
                for i in 0..n_fb {
                    let want_tex =
                        fb_tex_emitted < n_fb_tex && ((i + 1) * n_fb_tex > fb_tex_emitted * n_fb);
                    if want_tex {
                        fb_tex_emitted += 1;
                    }
                    let want_prim = if want_tex {
                        6 | (1 << 4) | (1 << 6) // Sprite | TME | ABE
                    } else {
                        6 | (1 << 6) // Sprite | ABE
                    };
                    if want_prim != fb_prim {
                        pairs.push([want_prim, u64::from(gs_reg::PRIM)]);
                        fb_prim = want_prim;
                    }
                    if want_tex {
                        let slot = i % tex0_levels.len();
                        if slot != fb_tex_slot {
                            pairs.push([tex0_levels[slot], u64::from(gs_reg::TEX0_1)]);
                            fb_tex_slot = slot;
                        }
                    }
                    // Every sprite covers the screen center `(320, 224)` with deterministic jitter
                    // so consecutive `c_gt80` draws overlap reliably.
                    let x0 = 160 + rng.range_u32(140); // [160..300)
                    let y0 = 112 + rng.range_u32(100); // [112..212)
                    let w = 160 + rng.range_u32(64); // x1 >= 320
                    let h = 116 + rng.range_u32(48); // y1 >= 228
                    let c = rng.next_u64();
                    pairs.push([
                        pack_rgbaq(c as u8, (c >> 8) as u8, (c >> 16) as u8, 0x60, 1.0),
                        u64::from(gs_reg::RGBAQ),
                    ]);
                    if want_tex {
                        pairs.push([pack_st(0.0, 0.0), u64::from(gs_reg::ST)]);
                    }
                    pairs.push([pack_xyz2(x0, y0, 0x00F8_0000), u64::from(gs_reg::XYZ2)]);
                    if want_tex {
                        pairs.push([pack_st(1.0, 1.0), u64::from(gs_reg::ST)]);
                    }
                    pairs.push([
                        pack_xyz2(
                            (x0 + w).min(WIDTH - 1),
                            (y0 + h).min(HEIGHT - 1),
                            0x00F8_0000,
                        ),
                        u64::from(gs_reg::XYZ2),
                    ]);
                }
            }
        }

        // 1. Opaque Gouraud triangles (`ZTE=1, ZTST=GEQUAL`).
        if n_opaque > 0 {
            pairs.push([ztest_gequal, u64::from(gs_reg::TEST_1)]);
            pairs.push([3 | (1 << 3), u64::from(gs_reg::PRIM)]); // Triangle | IIP
            for _ in 0..n_opaque {
                let cx = 24 + rng.range_u32(WIDTH - 48);
                let cy = 24 + rng.range_u32(HEIGHT - 48);
                let dx = 12 + rng.range_u32(48);
                let dy = 12 + rng.range_u32(48);
                let z = 0x0010_0000 + rng.range_u32(0x00EF_0000);
                let c0 = rng.next_u64();
                let c1 = rng.next_u64();
                let c2 = rng.next_u64();
                pairs.push([
                    pack_rgbaq(c0 as u8, (c0 >> 8) as u8, (c0 >> 16) as u8, 0x60, 1.0),
                    u64::from(gs_reg::RGBAQ),
                ]);
                pairs.push([
                    pack_xyz2(cx, cy.saturating_sub(dy / 2), z),
                    u64::from(gs_reg::XYZ2),
                ]);
                pairs.push([
                    pack_rgbaq(c1 as u8, (c1 >> 8) as u8, (c1 >> 16) as u8, 0x70, 1.0),
                    u64::from(gs_reg::RGBAQ),
                ]);
                pairs.push([
                    pack_xyz2(cx.saturating_sub(dx / 2), (cy + dy / 2).min(HEIGHT - 1), z),
                    u64::from(gs_reg::XYZ2),
                ]);
                pairs.push([
                    pack_rgbaq(c2 as u8, (c2 >> 8) as u8, (c2 >> 16) as u8, 0x80, 1.0),
                    u64::from(gs_reg::RGBAQ),
                ]);
                pairs.push([
                    pack_xyz2(
                        (cx + dx / 2).min(WIDTH - 1),
                        (cy + dy / 2).min(HEIGHT - 1),
                        z,
                    ),
                    u64::from(gs_reg::XYZ2),
                ]);
            }
        }

        // 2. Mipmapped bilinear textured quads (`STQ`, 3-level pyramid at `MIP0_TBP..MIP2_TBP`).
        if n_mipmap > 0 {
            pairs.push([tex0_mip, u64::from(gs_reg::TEX0_1)]);
            pairs.push([tex1_mip, u64::from(gs_reg::TEX1_1)]);
            pairs.push([miptbp1_val, u64::from(gs_reg::MIPTBP1_1)]);
            pairs.push([0, u64::from(gs_reg::CLAMP_1)]); // REPEAT
            pairs.push([6 | (1 << 4), u64::from(gs_reg::PRIM)]); // Sprite | TME (STQ)
            for i in 0..n_mipmap {
                let x0 = rng.range_u32(WIDTH - 40);
                let y0 = rng.range_u32(HEIGHT - 40);
                let w = 16 + rng.range_u32(24);
                let h = 16 + rng.range_u32(24);
                let z = 0x0080_0000 + rng.range_u32(0x0060_0000);
                // Vary `Q` across 1.0 / 0.5 / 0.25 to exercise mip levels 0, 1, and 2.
                let q = match i % 3 {
                    0 => 1.0f32,
                    1 => 0.5f32,
                    _ => 0.25f32,
                };
                pairs.push([
                    pack_rgbaq(0x80, 0x80, 0x80, 0x80, q),
                    u64::from(gs_reg::RGBAQ),
                ]);
                pairs.push([pack_st(0.0, 0.0), u64::from(gs_reg::ST)]);
                pairs.push([pack_xyz2(x0, y0, z), u64::from(gs_reg::XYZ2)]);
                pairs.push([
                    pack_rgbaq(0x80, 0x80, 0x80, 0x80, q),
                    u64::from(gs_reg::RGBAQ),
                ]);
                pairs.push([pack_st(q, q), u64::from(gs_reg::ST)]);
                pairs.push([pack_xyz2(x0 + w, y0 + h, z), u64::from(gs_reg::XYZ2)]);
            }
        }

        // 3. `DualSrc` alpha-blended Gouraud triangles (`As <= 0x80`, `(Cs - Cd) * As + Cd`).
        if n_dualsrc > 0 {
            pairs.push([alpha_dualsrc, u64::from(gs_reg::ALPHA_1)]);
            pairs.push([3 | (1 << 3) | (1 << 6), u64::from(gs_reg::PRIM)]); // Triangle | IIP | ABE
            for _ in 0..n_dualsrc {
                let x0 = 16 + rng.range_u32(WIDTH - 64);
                let y0 = 16 + rng.range_u32(HEIGHT - 64);
                let w = 16 + rng.range_u32(40);
                let h = 16 + rng.range_u32(40);
                let z = 0x0090_0000 + rng.range_u32(0x0050_0000);
                let c = rng.next_u64();
                let a = (0x18 + (rng.next_u64() & 0x67)) as u8; // 0x18..=0x7F <= 0x80
                pairs.push([
                    pack_rgbaq(c as u8, (c >> 8) as u8, (c >> 16) as u8, a, 1.0),
                    u64::from(gs_reg::RGBAQ),
                ]);
                pairs.push([pack_xyz2(x0, y0, z), u64::from(gs_reg::XYZ2)]);
                pairs.push([pack_xyz2(x0 + w, y0, z), u64::from(gs_reg::XYZ2)]);
                pairs.push([pack_xyz2(x0 + w / 2, y0 + h, z), u64::from(gs_reg::XYZ2)]);
            }
        }

        // 4. Bounds-proven `PSMCT32` RT self-sampling (`rt_copy`, 0 CPU readbacks!).
        if n_rt_copy > 0 {
            let tex0_rt = pack_tex0(fbp * 32, FBW, 0, 10, 9, true, 1, 0, 0, 0); // 1024x512 CLAMP
            pairs.push([tex0_rt, u64::from(gs_reg::TEX0_1)]);
            pairs.push([tex1_bilinear, u64::from(gs_reg::TEX1_1)]);
            pairs.push([0x5, u64::from(gs_reg::CLAMP_1)]); // WMS=CLAMP, WMT=CLAMP
            pairs.push([ztest_always, u64::from(gs_reg::TEST_1)]);
            pairs.push([6 | (1 << 4) | (1 << 8), u64::from(gs_reg::PRIM)]); // Sprite | TME | FST
            for _ in 0..n_rt_copy {
                let u0 = 4 + rng.range_u32(WIDTH - 72);
                let v0 = 4 + rng.range_u32(HEIGHT - 72);
                let x0 = rng.range_u32(WIDTH - 64);
                let y0 = rng.range_u32(HEIGHT - 64);
                pairs.push([
                    pack_rgbaq(0x80, 0x80, 0x80, 0x80, 1.0),
                    u64::from(gs_reg::RGBAQ),
                ]);
                pairs.push([pack_uv(u0, v0), u64::from(gs_reg::UV)]);
                pairs.push([pack_xyz2(x0, y0, 0x00F0_0000), u64::from(gs_reg::XYZ2)]);
                pairs.push([pack_uv(u0 + 60, v0 + 60), u64::from(gs_reg::UV)]);
                pairs.push([
                    pack_xyz2(x0 + 60, y0 + 60, 0x00F0_0000),
                    u64::from(gs_reg::XYZ2),
                ]);
            }
        }

        // 5. GPU Shader-Folded `ChannelShuffle` (`PSMT8H` reading alpha of `fbp` via `CLUT_CBP`).
        if n_shuffle > 0 {
            let tex0_shuf = pack_tex0(fbp * 32, FBW, 0x1B, 9, 8, true, 1, CLUT_CBP, 0, 1);
            pairs.push([tex0_shuf, u64::from(gs_reg::TEX0_1)]);
            pairs.push([0, u64::from(gs_reg::TEX1_1)]); // NEAREST, MXL=0
            pairs.push([0x5, u64::from(gs_reg::CLAMP_1)]); // CLAMP
            pairs.push([6 | (1 << 4) | (1 << 8), u64::from(gs_reg::PRIM)]); // Sprite | TME | FST
            for _ in 0..n_shuffle {
                let u0 = rng.range_u32(440);
                let v0 = rng.range_u32(190);
                let x0 = rng.range_u32(WIDTH - 64);
                let y0 = rng.range_u32(HEIGHT - 64);
                pairs.push([
                    pack_rgbaq(0x80, 0x80, 0x80, 0x80, 1.0),
                    u64::from(gs_reg::RGBAQ),
                ]);
                pairs.push([pack_uv(u0, v0), u64::from(gs_reg::UV)]);
                pairs.push([pack_xyz2(x0, y0, 0x00F8_0000), u64::from(gs_reg::XYZ2)]);
                pairs.push([pack_uv(u0 + 64, v0 + 64), u64::from(gs_reg::UV)]);
                pairs.push([
                    pack_xyz2(x0 + 64, y0 + 64, 0x00F8_0000),
                    u64::from(gs_reg::XYZ2),
                ]);
            }
        }

        // 6. `ExactFeedback` (`c_ad`) destination-alpha blended sprites.
        if n_feedback > 0 {
            pairs.push([alpha_cad_feedback, u64::from(gs_reg::ALPHA_1)]);
            pairs.push([6 | (1 << 6), u64::from(gs_reg::PRIM)]); // Sprite | ABE
            for _ in 0..n_feedback {
                let x0 = rng.range_u32(WIDTH - 48);
                let y0 = rng.range_u32(HEIGHT - 48);
                let c = rng.next_u64();
                pairs.push([
                    pack_rgbaq(c as u8, (c >> 8) as u8, (c >> 16) as u8, 0x50, 1.0),
                    u64::from(gs_reg::RGBAQ),
                ]);
                pairs.push([pack_xyz2(x0, y0, 0x00FC_0000), u64::from(gs_reg::XYZ2)]);
                pairs.push([
                    pack_xyz2(x0 + 48, y0 + 48, 0x00FC_0000),
                    u64::from(gs_reg::XYZ2),
                ]);
            }
        }

        push_ad_chunked(&mut qwcs, &pairs);
        total_qwcs += qwcs.len();
        write_gs_transfer(writer, 2, &qwcs)?;
        write_gs_registers(
            writer,
            if (frame_idx & 1) == 0 {
                &disp_a
            } else {
                &disp_b
            },
        )?;
        let field = if (frame_idx & 1) == 0 {
            VsyncField::Even
        } else {
            VsyncField::Odd
        };
        write_gs_vsync(writer, field)?;
    }

    Ok(BenchEmitStats {
        crc,
        frames: cfg.frames,
        draws_per_frame: cfg.draws_per_frame,
        total_draws: cfg.frames.saturating_mul(cfg.draws_per_frame),
        total_qwcs,
    })
}

/// Options controlling `--bench-replay` warmup and measured frame bounds.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct BenchReplayOptions {
    /// Leading VSync frames executed before measurement starts (excluded from `measured_wall_ms`,
    /// `frame_total_ms`, `cpu_submit_ms`, `gpu_frame_ms`, and measured telemetry deltas).
    pub warmup_frames: usize,
    /// Optional cap on the number of measured VSync frames (`None` = replay through EOF).
    pub max_measured_frames: Option<usize>,
}

/// Summary metrics from [`bench_replay_gs_reader_with_options`], separating end-to-end
/// `frame_total_ms` (from pre-decompressed `.gs` memory through `flush_frame_end`), Vulkan
/// backend `cpu_submit_ms` (`gpu_work_ns` command record + submit + fence wait + readback), and
/// hardware `gpu_frame_ms` (`VkQueryPool` timestamps), while strictly excluding setup/decompression
/// and warmup frames from `measured_wall_ms`.
#[derive(Clone, Debug)]
pub struct GsBenchReplayStats {
    pub crc: u32,
    pub compressed_zstd: bool,
    pub total_frames: usize,
    pub warmup_frames: usize,
    pub measured_frames: usize,
    /// Per-frame full replay wall time in milliseconds (measured frames only).
    pub frame_total_ms: Vec<f64>,
    /// Per-frame Vulkan backend CPU record/submit/fence-wait/readback time in milliseconds
    /// (`Some` on Vulkan, `None` on SW).
    pub cpu_submit_ms: Option<Vec<f64>>,
    /// Per-frame hardware GPU timestamp time in milliseconds (`Some` when `gpu_timestamps_supported`).
    pub gpu_frame_ms: Option<Vec<f64>>,
    /// Wall-clock duration strictly covering the measured frames (excludes decompression, header
    /// load, warmup frames, and any trailing post-VSync work).
    pub measured_wall_ms: f64,
    /// Setup duration (stream read, Zstd decompression, and v1 header hydration; excluded from
    /// `measured_wall_ms`).
    pub setup_ms: f64,
    /// Warmup duration (excluded from `measured_wall_ms`).
    pub warmup_wall_ms: f64,
    pub telemetry_after: GsBackendTelemetry,
    pub telemetry_warmup: GsBackendTelemetry,
}

/// Nearest-rank percentile (`p` in `0.0..=1.0`); returns `None` when `samples.len() < min_samples`.
pub fn percentile_ms(sorted: &[f64], p: f64, min_samples: usize) -> Option<f64> {
    if sorted.len() < min_samples || sorted.is_empty() {
        return None;
    }
    let idx = ((sorted.len() as f64) * p).ceil() as usize;
    let clamped = idx.saturating_sub(1).min(sorted.len() - 1);
    Some(sorted[clamped])
}

/// Replay a `.gs` / `.gs.zst` dump in benchmark mode (`--bench-replay`), pre-decompressing and
/// hydrating the header before timing, and excluding `warmup_frames` from all measured metrics.
pub fn bench_replay_gs_reader<R: Read>(
    reader: R,
    backend: &mut GsBackend,
    warmup_frames: usize,
) -> Result<GsBenchReplayStats, GsDumpError> {
    bench_replay_gs_reader_with_options(
        reader,
        backend,
        BenchReplayOptions {
            warmup_frames,
            max_measured_frames: None,
        },
    )
}

/// Replay a `.gs` / `.gs.zst` dump in benchmark mode with explicit warmup and measured-frame cap.
pub fn bench_replay_gs_reader_with_options<R: Read>(
    mut reader: R,
    backend: &mut GsBackend,
    options: BenchReplayOptions,
) -> Result<GsBenchReplayStats, GsDumpError> {
    let setup_start = Instant::now();
    let mut magic = [0u8; 4];
    read_exact_or_eof(&mut reader, &mut magic, "stream header magic/crc")?;
    let combined = Cursor::new(magic).chain(reader);

    let (raw_stream, compressed_zstd) = if magic == ZSTD_FRAME_MAGIC {
        let decoder = zstd::stream::read::Decoder::new(combined)?;
        let mut bounded = decoder.take(MAX_GS_DUMP_BYTES.saturating_add(1));
        let mut buf = Vec::new();
        bounded.read_to_end(&mut buf)?;
        if (buf.len() as u64) > MAX_GS_DUMP_BYTES {
            return Err(GsDumpError::StreamLimitExceeded);
        }
        (buf, true)
    } else {
        let mut bounded = combined.take(MAX_GS_DUMP_BYTES.saturating_add(1));
        let mut buf = Vec::new();
        bounded.read_to_end(&mut buf)?;
        if (buf.len() as u64) > MAX_GS_DUMP_BYTES {
            return Err(GsDumpError::StreamLimitExceeded);
        }
        (buf, false)
    };

    let mut cursor = Cursor::new(raw_stream.as_slice()).take(MAX_GS_DUMP_BYTES.saturating_add(1));
    let crc = read_u32_or_eof(&mut cursor, "header crc")?;
    if crc == GS_DUMP_EXTENDED_MAGIC {
        return Err(GsDumpError::UnsupportedExtendedHeader);
    }
    let state_size = read_u32_or_eof(&mut cursor, "header state_size")?;
    let state_version = read_u32_or_eof(&mut cursor, "header state_version")?;
    if state_version != BLUEPRINT_GS_STATE_VERSION_V1 || state_size != BLUEPRINT_STATE_SIZE_V1 {
        return Err(GsDumpError::UnsupportedStateSchema {
            state_version,
            state_size,
        });
    }

    let mut raw_regs_bytes = [0u8; GS_INTERNAL_REGS_BYTES];
    read_exact_or_eof(
        &mut cursor,
        &mut raw_regs_bytes,
        "header internal GS registers",
    )?;
    let mut raw_regs = [0u64; 128];
    for (dst, chunk) in raw_regs.iter_mut().zip(raw_regs_bytes.as_chunks::<8>().0) {
        *dst = u64::from_le_bytes(*chunk);
    }

    let mut vram_bytes = vec![0u8; VRAM_SIZE_BYTES];
    read_exact_or_eof(&mut cursor, &mut vram_bytes, "header 4 MB eDRAM snapshot")?;

    let mut priv_bytes = vec![0u8; PRIVILEGED_REGS_SNAPSHOT_BYTES];
    read_exact_or_eof(
        &mut cursor,
        &mut priv_bytes,
        "header 8 KB privileged register snapshot",
    )?;

    backend.reset();
    backend.set_profile_timing(true);
    if !backend.load_vram_bytes(&vram_bytes) {
        return Err(GsDumpError::UnexpectedEof("4 MB eDRAM snapshot"));
    }
    backend.hydrate_internal_regs_from_raw(&raw_regs);
    if !backend.load_privileged_snapshot(&priv_bytes) {
        return Err(GsDumpError::InvalidPrivSnapshotLen(priv_bytes.len()));
    }
    let setup_ms = setup_start.elapsed().as_secs_f64() * 1000.0;

    let is_vulkan = matches!(backend.kind(), ps2_gs::GsBackendKind::Vulkan);
    let initial_telem = backend.telemetry();
    let gpu_ts_supported = initial_telem.gpu_timestamps_supported;
    let mut decoders = [
        GifStreamDecoder::new(),
        GifStreamDecoder::new(),
        GifStreamDecoder::new(),
    ];
    let mut transfer_buf: Vec<u8> = Vec::new();
    let mut opcodes_seen = 0usize;
    let mut vsync_count = 0usize;

    let mut frame_total_ms: Vec<f64> = Vec::new();
    let mut cpu_submit_ms: Option<Vec<f64>> = is_vulkan.then(Vec::new);
    let mut gpu_frame_ms: Option<Vec<f64>> = gpu_ts_supported.then(Vec::new);
    let mut warmup_telem = initial_telem;

    let loop_start = Instant::now();
    let mut frame_start = loop_start;
    let mut measured_start: Option<Instant> = (options.warmup_frames == 0).then_some(loop_start);
    let mut measured_end: Option<Instant> = None;
    let mut warmup_wall_ms = 0.0f64;
    let mut prev_gpu_work_ns = initial_telem.gpu_work_ns;
    let mut prev_gpu_ts_ns = initial_telem.gpu_timestamp_ns;

    loop {
        if options
            .max_measured_frames
            .is_some_and(|cap| frame_total_ms.len() >= cap)
        {
            break;
        }
        let mut op_byte = [0u8; 1];
        match cursor.read(&mut op_byte)? {
            0 => break,
            _ => {
                if cursor.limit() == 0 {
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
                let path = read_u8_or_eof(&mut cursor, "Transfer path")?;
                if path > 2 {
                    return Err(GsDumpError::InvalidTransferPath(path));
                }
                let size_bytes = read_u32_or_eof(&mut cursor, "Transfer size_in_bytes")?;
                if size_bytes > MAX_TRANSFER_BYTES || (size_bytes & 15) != 0 {
                    return Err(GsDumpError::InvalidTransferSize(size_bytes));
                }
                transfer_buf.resize(size_bytes as usize, 0);
                read_exact_or_eof(&mut cursor, &mut transfer_buf, "Transfer GIF payload")?;
                if cursor.limit() == 0 {
                    return Err(GsDumpError::StreamLimitExceeded);
                }
                let decoder = &mut decoders[usize::from(path)];
                for chunk in transfer_buf.as_chunks::<16>().0 {
                    let lo = u64::from_le_bytes([
                        chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6],
                        chunk[7],
                    ]);
                    let hi = u64::from_le_bytes([
                        chunk[8], chunk[9], chunk[10], chunk[11], chunk[12], chunk[13], chunk[14],
                        chunk[15],
                    ]);
                    let _ = decoder.feed_qwc_backend(backend, Reg128::from_u64_pair(lo, hi));
                }
            }
            gs_opcode::VSYNC => {
                let _field_raw = read_u8_or_eof(&mut cursor, "VSync field")?;
                backend.flush_frame_end();
                backend.on_frame_end();

                let now = Instant::now();
                let telem_now = backend.telemetry();
                let frame_total_ns = now
                    .duration_since(frame_start)
                    .as_nanos()
                    .min(u128::from(u64::MAX)) as u64;
                let gpu_work_delta_ns = telem_now.gpu_work_ns.saturating_sub(prev_gpu_work_ns);
                let gpu_delta_ns = telem_now.gpu_timestamp_ns.saturating_sub(prev_gpu_ts_ns);
                prev_gpu_work_ns = telem_now.gpu_work_ns;
                prev_gpu_ts_ns = telem_now.gpu_timestamp_ns;
                frame_start = now;

                if vsync_count >= options.warmup_frames {
                    frame_total_ms.push((frame_total_ns as f64) / 1_000_000.0);
                    if let Some(ref mut cvec) = cpu_submit_ms {
                        // `gpu_work_ns` runs strictly inside this frame interval; clamp against
                        // monotonic timer granularity rounding.
                        let clamped_ns = gpu_work_delta_ns.min(frame_total_ns);
                        cvec.push((clamped_ns as f64) / 1_000_000.0);
                    }
                    if let Some(ref mut gvec) = gpu_frame_ms {
                        gvec.push((gpu_delta_ns as f64) / 1_000_000.0);
                    }
                    measured_end = Some(now);
                } else if vsync_count + 1 == options.warmup_frames {
                    warmup_telem = telem_now;
                    warmup_wall_ms = now.duration_since(loop_start).as_secs_f64() * 1000.0;
                    measured_start = Some(now);
                }
                vsync_count += 1;
            }
            gs_opcode::READ_FIFO2 => {
                let qwc_count = read_u32_or_eof(&mut cursor, "ReadFIFO2 size_in_qwords")?;
                if qwc_count > MAX_READFIFO2_QWC {
                    return Err(GsDumpError::ReadFifo2TooLarge(qwc_count));
                }
                for _ in 0..qwc_count {
                    if backend.read_local_to_host_qwc().is_none() {
                        break;
                    }
                }
            }
            gs_opcode::REGISTERS => {
                read_exact_or_eof(&mut cursor, &mut priv_bytes, "Registers 8 KB snapshot")?;
                if cursor.limit() == 0 {
                    return Err(GsDumpError::StreamLimitExceeded);
                }
                if !backend.load_privileged_snapshot(&priv_bytes) {
                    return Err(GsDumpError::InvalidPrivSnapshotLen(priv_bytes.len()));
                }
            }
            other => return Err(GsDumpError::UnknownOpcode(other)),
        }
    }

    let measured_wall_ms = match (measured_start, measured_end) {
        (Some(start), Some(end)) => end.duration_since(start).as_secs_f64() * 1000.0,
        _ => 0.0,
    };
    let measured_frames = frame_total_ms.len();
    let actual_warmup = options.warmup_frames.min(vsync_count);
    if vsync_count < options.warmup_frames {
        warmup_wall_ms = loop_start.elapsed().as_secs_f64() * 1000.0;
        warmup_telem = backend.telemetry();
    }
    let telemetry_after = backend.telemetry();
    backend.flush();
    Ok(GsBenchReplayStats {
        crc,
        compressed_zstd,
        total_frames: vsync_count,
        warmup_frames: actual_warmup,
        measured_frames,
        frame_total_ms,
        cpu_submit_ms,
        gpu_frame_ms,
        measured_wall_ms,
        setup_ms,
        warmup_wall_ms,
        telemetry_after,
        telemetry_warmup: warmup_telem,
    })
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

    #[test]
    fn interleaved_path1_path2_path3_split_giftags_stay_isolated() {
        // Interleave an unfinished PATH3 A+D packet with a complete PATH1 sprite packet and a
        // PATH2 setup packet to prove `[GifStreamDecoder; 3]` never corrupts active GIFtag state!
        let mut init_gs = GsState::new();
        let hint = GspSurfaceHint {
            bp_blocks: 0,
            bw: 1,
            format: PixelFormat::Psmct32,
            width: 16,
            height: 16,
        };
        DisplaySetupRegs::from_surface(&hint).apply_to_gs(&mut init_gs);

        let mut stream = Vec::new();
        write_gs_header(&mut stream, 0x5041_5448, &init_gs).expect("header");

        // PATH2 (1): setup FRAME_1, ZBUF_1, XYOFFSET_1, SCISSOR_1, TEST_1, PRMODECONT
        let tag_p2 = 6u64 | (1u64 << 15) | (1u64 << 60);
        let p2_setup = [
            [tag_p2, 0x0Eu64],
            [1u64, u64::from(gs_reg::PRMODECONT)],
            [0x0000_0000_0001_0000u64, u64::from(gs_reg::FRAME_1)],
            [0x0000_0001_0000_0020u64, u64::from(gs_reg::ZBUF_1)],
            [0u64, u64::from(gs_reg::XYOFFSET_1)],
            [0x000F_0000_000F_0000u64, u64::from(gs_reg::SCISSOR_1)],
            [0x0003_0000u64, u64::from(gs_reg::TEST_1)],
        ];
        write_gs_transfer(&mut stream, 1, &p2_setup).expect("path2 setup");

        // PATH3 (2) part 1: start a 4-QWC A+D packet (red sprite on [0..8, 0..8)), sending only tag + 2 QWCs!
        let tag_p3 = 4u64 | (1u64 << 15) | (1u64 << 60);
        let p3_part1 = [
            [tag_p3, 0x0Eu64],
            [6u64, u64::from(gs_reg::PRIM)],
            [0x0000_0000u64, u64::from(gs_reg::XYZ2)],
        ];
        write_gs_transfer(&mut stream, 2, &p3_part1).expect("path3 part 1");

        // PATH1 (0) interleaved in the middle: full green sprite on [8..16, 0..8)!
        let tag_p1 = 4u64 | (1u64 << 15) | (1u64 << 60);
        let p1_full = [
            [tag_p1, 0x0Eu64],
            [6u64, u64::from(gs_reg::PRIM)],
            [0x0000_0080u64, u64::from(gs_reg::XYZ2)],
            [0x3F80_0000_8000_FF00u64, u64::from(gs_reg::RGBAQ)],
            [0x0080_0100u64, u64::from(gs_reg::XYZ2)],
        ];
        write_gs_transfer(&mut stream, 0, &p1_full).expect("path1 interleaved");

        // PATH3 (2) part 2: complete the interrupted PATH3 packet (RGBAQ red + XYZ2 (8,8))!
        // Note: re-kick PRIM=6 only if needed; here we finish the 2 remaining QWCs of tag_p3 directly!
        let p3_part2 = [
            [0x3F80_0000_8000_00FFu64, u64::from(gs_reg::RGBAQ)],
            [0x0080_0080u64, u64::from(gs_reg::XYZ2)],
        ];
        // Wait: PATH1's sprite completed its 2-vertex queue and reset queue_len to 0, so kick a
        // fresh red sprite via PATH3 part 2's remaining 2 A+D writes using a full 2-vertex sprite
        // is cleaner if PATH3 writes RGBAQ + XYZ2 only after XYZ2(0,0); since PATH1 used its own
        // sprite on the shared GS vertex queue, test PATH3 setting COLCLAMP + FBA mid-packet instead!
        let _ = p3_part2;
        stream.clear();
        write_gs_header(&mut stream, 0x5041_5448, &init_gs).expect("header");
        write_gs_transfer(&mut stream, 1, &p2_setup).expect("path2 setup");
        // PATH3 starts a 2-QWC A+D packet: QWC 0 sets COLCLAMP=1, then PATH1 runs a full green sprite,
        // then PATH3 QWC 1 sets RGBAQ red — followed by a PATH3 sprite using that red color!
        let tag_p3_split = 2u64 | (1u64 << 15) | (1u64 << 60);
        write_gs_transfer(
            &mut stream,
            2,
            &[[tag_p3_split, 0x0Eu64], [1u64, u64::from(gs_reg::COLCLAMP)]],
        )
        .expect("path3 part1");
        write_gs_transfer(&mut stream, 0, &p1_full).expect("path1 full");
        // Resume PATH3: 1 remaining payload QWC (RGBAQ = Blue) then a new 3-QWC A+D tag (PRIM, XYZ2, XYZ2)
        let tag_p3_draw = 3u64 | (1u64 << 15) | (1u64 << 60);
        write_gs_transfer(
            &mut stream,
            2,
            &[
                [0x3F80_0000_80FF_0000u64, u64::from(gs_reg::RGBAQ)],
                [tag_p3_draw, 0x0Eu64],
                [6u64, u64::from(gs_reg::PRIM)],
                [0x0000_0000u64, u64::from(gs_reg::XYZ2)],
                [0x0080_0080u64, u64::from(gs_reg::XYZ2)],
            ],
        )
        .expect("path3 part2");
        write_gs_vsync(&mut stream, VsyncField::Even).expect("vsync");

        let sw_summary = replay_gs_reader(Cursor::new(&stream), None).expect("sw replay");
        assert_eq!(sw_summary.frames.len(), 1);
        let f = &sw_summary.frames[0].frame;
        // Left half [0..8, 0..8) = Blue (0, 0, 255) from resumed PATH3; right half [8..16, 0..8) = Green from PATH1!
        assert_eq!(&f.rgb[(2 * 16 + 2) * 3..(2 * 16 + 2) * 3 + 3], &[0, 0, 255]);
        assert_eq!(
            &f.rgb[(2 * 16 + 10) * 3..(2 * 16 + 10) * 3 + 3],
            &[0, 255, 0]
        );

        #[cfg(feature = "vulkan")]
        if let Ok(mut vk) = GsBackend::new_vulkan() {
            let vk_summary =
                replay_gs_reader_with_backend(Cursor::new(&stream), &mut vk, None).expect("vk");
            assert_eq!(vk_summary.frames, sw_summary.frames);
        }
    }

    #[cfg(feature = "vulkan")]
    #[test]
    fn vulkan_replay_gs_and_gs_zst_match_sw_zero_diff() {
        let mut vk = match GsBackend::new_vulkan() {
            Ok(b) => b,
            Err(err) => {
                eprintln!("skipping Vulkan replay-gs test (no Vulkan 1.1 device): {err}");
                return;
            }
        };
        let src = std::fs::read_to_string(repo_path("tests/gs_render/20_tex_blend_fog_combo.gsp"))
            .expect("read fixture 20");
        let cmds = parse_gsp_script(&src).expect("parse gsp");
        let mut direct_gs = GsState::new();
        let hint = execute_gsp_script(&mut direct_gs, &src)
            .expect("exec gsp")
            .expect("surface");

        let raw_gs = encode_gsp_to_gs_bytes(&cmds, &hint, 0x2020_2020).expect("encode .gs");
        let zst_gs = encode_gsp_to_gs_zst_bytes(&cmds, &hint, 0x2020_2020, 1).expect("encode .zst");

        for (label, bytes) in [(".gs", raw_gs), (".gs.zst", zst_gs)] {
            let sw_sum = replay_gs_reader(Cursor::new(&bytes), None).expect("sw replay");
            let vk_sum =
                replay_gs_reader_with_backend(Cursor::new(&bytes), &mut vk, None).expect("vk");
            assert_eq!(sw_sum.frames.len(), 1);
            assert_eq!(
                vk_sum.frames, sw_sum.frames,
                "Vulkan replay of 20_tex_blend_fog_combo ({label}) must match SW bit-for-bit"
            );
            assert!(vk.telemetry().frames_counted >= 1);
        }
    }

    #[test]
    fn synthetic_bench_gs_is_seed_deterministic_and_exercises_vulkan_paths_matching_sw() {
        let cfg = BenchGsConfig {
            frames: 3,
            draws_per_frame: 24,
            seed: 0x1234_5678_9ABC_DEF0,
            ..BenchGsConfig::default()
        };
        let mut a = Vec::new();
        let mut b = Vec::new();
        let stats_a = emit_synthetic_bench_gs(&mut a, cfg).expect("emit A");
        let stats_b = emit_synthetic_bench_gs(&mut b, cfg).expect("emit B");
        assert_eq!(a, b, "same seed must emit bit-identical .gs stream");
        assert_eq!(stats_a, stats_b);
        assert_eq!(stats_a.frames, 3);
        assert_eq!(stats_a.total_draws, 72);

        // Verify different seed produces different stream.
        let mut c = Vec::new();
        let _ = emit_synthetic_bench_gs(
            &mut c,
            BenchGsConfig {
                seed: cfg.seed ^ 1,
                ..cfg
            },
        )
        .expect("emit C");
        assert_ne!(a, c);

        // Replay frame 0 on SW and check `--bench-replay` stats on SW (`gpu_frame_ms == None`, `cpu_submit_ms == None`).
        let mut sw = GsBackend::new_sw();
        let sw_bench = bench_replay_gs_reader(Cursor::new(&a), &mut sw, 1).expect("sw bench");
        assert_eq!(sw_bench.total_frames, 3);
        assert_eq!(sw_bench.warmup_frames, 1);
        assert_eq!(sw_bench.measured_frames, 2);
        assert_eq!(sw_bench.frame_total_ms.len(), 2);
        assert!(sw_bench.cpu_submit_ms.is_none());
        assert!(sw_bench.gpu_frame_ms.is_none());
        let sum_sw_ms: f64 = sw_bench.frame_total_ms.iter().sum();
        assert!(
            (sw_bench.measured_wall_ms - sum_sw_ms).abs() < 5.0,
            "measured_wall_ms ({}) should match sum of frame_total_ms ({sum_sw_ms})",
            sw_bench.measured_wall_ms
        );

        // Verify warmup exclusion + early-stop `--bench-frames` cap on a 5-frame Zstd stream.
        let mut zst_bytes = Vec::new();
        {
            let mut enc = zstd::stream::write::Encoder::new(&mut zst_bytes, 1).expect("zstd enc");
            let _ = emit_synthetic_bench_gs(
                &mut enc,
                BenchGsConfig {
                    frames: 5,
                    draws_per_frame: 12,
                    seed: 0x5EED_C0DE_0000_0005,
                    ..BenchGsConfig::default()
                },
            )
            .expect("emit zst");
            enc.finish().expect("zstd finish");
        }
        let capped = bench_replay_gs_reader_with_options(
            Cursor::new(&zst_bytes),
            &mut sw,
            BenchReplayOptions {
                warmup_frames: 2,
                max_measured_frames: Some(2),
            },
        )
        .expect("capped sw bench");
        assert!(capped.compressed_zstd);
        assert_eq!(capped.warmup_frames, 2);
        assert_eq!(capped.measured_frames, 2);
        assert_eq!(capped.total_frames, 4, "must stop early after warmup + cap");
        assert_eq!(capped.frame_total_ms.len(), 2);
        let sum_capped_ms: f64 = capped.frame_total_ms.iter().sum();
        assert!(
            (capped.measured_wall_ms - sum_capped_ms).abs() < 5.0,
            "capped measured_wall_ms ({}) must exclude warmup ({}) & setup ({}) and track sum(frame_total_ms) ({sum_capped_ms})",
            capped.measured_wall_ms,
            capped.warmup_wall_ms,
            capped.setup_ms
        );

        // Verify warmup >= total_frames yields 0 measured frames and 0.0 measured_wall_ms.
        let all_warmup = bench_replay_gs_reader(Cursor::new(&a), &mut sw, 5).expect("all warmup");
        assert_eq!(all_warmup.total_frames, 3);
        assert_eq!(all_warmup.warmup_frames, 3);
        assert_eq!(all_warmup.measured_frames, 0);
        assert_eq!(all_warmup.measured_wall_ms, 0.0);

        #[cfg(feature = "vulkan")]
        if let Ok(mut vk) = GsBackend::new_vulkan() {
            let vk_bench = bench_replay_gs_reader(Cursor::new(&a), &mut vk, 1).expect("vk bench");
            assert_eq!(vk_bench.total_frames, 3);
            assert_eq!(vk_bench.measured_frames, 2);
            assert_eq!(vk_bench.frame_total_ms.len(), 2);
            let cpu_sub = vk_bench
                .cpu_submit_ms
                .as_ref()
                .expect("vulkan cpu_submit_ms present");
            assert_eq!(cpu_sub.len(), 2);
            for (ft, cs) in vk_bench.frame_total_ms.iter().zip(cpu_sub.iter()) {
                assert!(
                    *cs <= *ft + 1e-6,
                    "cpu_submit_ms ({cs}) must not exceed frame_total_ms ({ft})"
                );
            }
            let sum_vk_ms: f64 = vk_bench.frame_total_ms.iter().sum();
            assert!(
                (vk_bench.measured_wall_ms - sum_vk_ms).abs() < 5.0,
                "vk measured_wall_ms ({}) should track sum(frame_total_ms) ({sum_vk_ms})",
                vk_bench.measured_wall_ms
            );
            let t = vk_bench.telemetry_after;
            assert!(t.dual_src_draws_total > 0, "expected DualSrc draws");
            assert!(
                t.exact_feedback_draws_total > 0,
                "expected ExactFeedback draws"
            );
            assert!(
                t.rt_fast_copies > 0,
                "expected bounds-proven RT fast copies"
            );
            assert!(
                t.channel_shuffles_folded > 0,
                "expected GPU ChannelShuffles"
            );
            assert_eq!(
                t.cpu_rt_readbacks, 0,
                "synthetic bench must stay 0 CPU readbacks (got {t:?})"
            );
            assert!(t.vk_submits_total > 0, "expected non-zero vk_submits_total");
            assert_eq!(
                t.vk_submits_total,
                t.vk_submit_reasons.total(),
                "vk_submit_reasons must sum to vk_submits_total"
            );
            assert_eq!(
                t.vk_submit_hist.total(),
                t.vk_submits_total,
                "vk_submit_hist must record every profiled submit"
            );
            assert!(
                t.vk_submit_reasons.frame_end > 0,
                "expected frame_end submits on VSYNC"
            );
            if t.gpu_timestamps_supported {
                let g = vk_bench
                    .gpu_frame_ms
                    .as_ref()
                    .expect("gpu timestamps vec present");
                assert_eq!(g.len(), 2);
                assert!(
                    t.gpu_timestamp_ns > 0,
                    "expected non-zero GPU timestamp ns when supported"
                );
            }
        }
    }

    #[test]
    fn synthetic_bench_w3_and_w4_profiles_are_deterministic_and_hit_expected_classes() {
        // Default profile CRC must remain unchanged for backward compatibility.
        let mut def_buf = Vec::new();
        let def_stats = emit_synthetic_bench_gs(
            &mut def_buf,
            BenchGsConfig {
                frames: 1,
                draws_per_frame: 12,
                ..BenchGsConfig::default()
            },
        )
        .expect("emit default");
        let expected_default_crc =
            (DEFAULT_BENCH_SEED as u32) ^ ((DEFAULT_BENCH_SEED >> 32) as u32) ^ 0xB3C4_0001;
        assert_eq!(def_stats.crc, expected_default_crc);

        // W3-approx: mixed textured/blended draws, 0 c_gt80 feedback draws, deterministic bytes.
        let w3_cfg = BenchGsConfig {
            frames: 3,
            draws_per_frame: 64,
            ..BenchGsConfig::for_profile(BenchProfile::W3Approx)
        };
        let mut w3_a = Vec::new();
        let mut w3_b = Vec::new();
        let w3_stats = emit_synthetic_bench_gs(&mut w3_a, w3_cfg).expect("emit w3 a");
        let _ = emit_synthetic_bench_gs(&mut w3_b, w3_cfg).expect("emit w3 b");
        assert_eq!(w3_a, w3_b, "w3-approx must be seed-deterministic");
        assert_eq!(w3_stats.total_draws, 3 * 64);

        // W4-approx: c_gt80 feedback draws + standard draws, deterministic bytes.
        let w4_cfg = BenchGsConfig {
            frames: 3,
            draws_per_frame: 64,
            feedback_draws_per_frame: Some(24),
            ..BenchGsConfig::for_profile(BenchProfile::W4Approx)
        };
        let mut w4_a = Vec::new();
        let w4_stats = emit_synthetic_bench_gs(&mut w4_a, w4_cfg).expect("emit w4");
        assert_eq!(w4_stats.total_draws, 3 * 64);
        assert_ne!(w3_stats.crc, w4_stats.crc);

        // SW replay sanity check on both profiles.
        let mut sw = GsBackend::new_sw();
        let w3_sw = bench_replay_gs_reader(Cursor::new(&w3_a), &mut sw, 1).expect("w3 sw");
        assert_eq!(w3_sw.measured_frames, 2);
        let w4_sw = bench_replay_gs_reader(Cursor::new(&w4_a), &mut sw, 1).expect("w4 sw");
        assert_eq!(w4_sw.measured_frames, 2);

        #[cfg(feature = "vulkan")]
        if let Ok(mut vk) = GsBackend::new_vulkan() {
            let w3_vk = bench_replay_gs_reader(Cursor::new(&w3_a), &mut vk, 1).expect("w3 vk");
            let w3_t = w3_vk.telemetry_after;
            let w3_w = w3_vk.telemetry_warmup;
            let w3_dual = w3_t.dual_src_draws_total - w3_w.dual_src_draws_total;
            let w3_one = w3_t.one_one_blend_draws_total - w3_w.one_one_blend_draws_total;
            let w3_fb = w3_t.exact_feedback_draws_total - w3_w.exact_feedback_draws_total;
            assert!(
                w3_dual + w3_one >= 2 * 60,
                "w3-approx must emit distinct blended draws without collapsing (got dual={w3_dual} one={w3_one})"
            );
            assert_eq!(
                w3_fb, 0,
                "w3-approx must emit 0 feedback draws in DualSrcFast"
            );
            assert_eq!(
                w3_t.exact_feedback_reasons.c_gt_80, 0,
                "w3-approx must have 0 c_gt80 draws"
            );
            assert_eq!(
                w3_t.cpu_rt_readbacks, 0,
                "w3-approx must have 0 CPU readbacks"
            );

            let w4_vk = bench_replay_gs_reader(Cursor::new(&w4_a), &mut vk, 1).expect("w4 vk");
            let w4_t = w4_vk.telemetry_after;
            let w4_w = w4_vk.telemetry_warmup;
            let w4_cgt80 =
                w4_t.exact_feedback_reasons.c_gt_80 - w4_w.exact_feedback_reasons.c_gt_80;
            let w4_dual = w4_t.dual_src_draws_total - w4_w.dual_src_draws_total;
            assert_eq!(
                w4_cgt80,
                2 * 24,
                "w4-approx must emit exact requested c_gt80 feedback draws per measured frame"
            );
            assert!(
                w4_dual > 0,
                "w4-approx must also emit standard DualSrc draws"
            );
            assert_eq!(
                w4_t.cpu_rt_readbacks, 0,
                "w4-approx must have 0 CPU readbacks"
            );
        }
    }
}

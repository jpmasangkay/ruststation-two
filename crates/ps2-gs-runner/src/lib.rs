//! Reusable library interface for `ps2-gs-runner`: `.gsp` PNG dumping, standalone
//! R5900 ELF32 emission (`--emit-elf`), PCSX2 PNG diff comparison (`--compare-png`),
//! and clean-room binary `.gs` / `.gs.zst` dump replay (`--replay-gs`).

#![forbid(unsafe_code)]

pub mod elf_emit;
pub mod gs_dump;
pub mod png_diff;

use std::fs::{self, File};
use std::io::{BufReader, BufWriter, Write};
use std::path::PathBuf;
use std::str::FromStr;

use clap::{Parser, ValueEnum};
use ps2_gs::{
    execute_gsp_script, execute_gsp_script_backend, parse_gsp_script, run_vulkan_blend_sweep,
    BlendAccuracy, GsBackend, GsBackendError, GsState, GspParseError, GspSurfaceHint, PcrtFrame,
    PixelFormat,
};
use thiserror::Error;

use crate::elf_emit::{build_elf_from_gsp, disassemble_stub, ElfEmitError};
use crate::gs_dump::{
    bench_replay_gs_reader_with_options, create_gs_dump_file_writer, emit_synthetic_bench_gs,
    percentile_ms, replay_gs_reader_with_backend, BenchGsConfig, BenchProfile, BenchReplayOptions,
    FrameRange, GsBenchReplayStats, GsDumpError, DEFAULT_BENCH_SEED, MAX_BENCH_DRAWS_PER_FRAME,
    MAX_BENCH_FRAMES,
};
use crate::png_diff::{
    compare_rgb_images_with_limit, decode_png_rgb, write_rgb_png, PngDiffError, RgbImage,
    DEFAULT_MAX_MISMATCHES,
};

/// GS rendering backend selectable via `--backend`.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, ValueEnum)]
pub enum BackendArg {
    #[default]
    Sw,
    Vulkan,
}

/// Synthetic benchmark workload profile selectable via `--bench-profile`.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, ValueEnum)]
pub enum BenchProfileArg {
    #[default]
    Default,
    #[value(name = "w3-approx")]
    W3Approx,
    #[value(name = "w4-approx")]
    W4Approx,
}

impl From<BenchProfileArg> for BenchProfile {
    fn from(arg: BenchProfileArg) -> Self {
        match arg {
            BenchProfileArg::Default => Self::Default,
            BenchProfileArg::W3Approx => Self::W3Approx,
            BenchProfileArg::W4Approx => Self::W4Approx,
        }
    }
}

/// CLI arguments for `ps2-gs-runner`.
#[derive(Parser, Debug, Clone)]
#[command(
    name = "ps2-gs-runner",
    about = "Replay GS .gsp packet scripts, dump PNGs, emit test ELFs, or diff PCSX2 PNGs"
)]
pub struct Cli {
    /// GS rendering backend (`sw` reference rasterizer or `vulkan` 1.1 headless HW GS).
    #[arg(long, value_enum, default_value_t = BackendArg::Sw)]
    pub backend: BackendArg,

    /// List compatible Vulkan 1.1 physical devices (with `--gpu-index` indices) and exit.
    #[arg(long)]
    pub list_gpus: bool,

    /// Optional compatible Vulkan GPU index (from `--list-gpus`) overriding discrete-first selection.
    #[arg(long, value_name = "N")]
    pub gpu_index: Option<usize>,

    /// Force `BlendAccuracy::ExactFeedback` on the Vulkan backend instead of default `DualSrcFast` (requires `--backend vulkan`).
    #[arg(long)]
    pub vulkan_exact_blend: bool,

    /// Run standalone SW-oracle GPU alpha-blend sweep (`0` BIOS files needed; requires `--backend vulkan`).
    #[arg(long)]
    pub blend_sweep: bool,

    /// Compare `--backend` output against the reference `sw` GS oracle on every `.gsp` input.
    #[arg(long)]
    pub diff_sw: bool,

    /// Target framebuffer region `FBP,FBW,PSM,W,H` (`FBP` in pages, `FBW` in 64-px units).
    #[arg(long, value_name = "FBP,FBW,PSM,W,H")]
    pub rect: Option<DumpRect>,

    /// Explicit output file path (PNG in render mode, ELF in `--emit-elf` mode).
    #[arg(short = 'o', long, value_name = "OUT")]
    pub out: Option<PathBuf>,

    /// Output directory when `--out` is omitted.
    #[arg(long, default_value = "local/gs_out")]
    pub out_dir: PathBuf,

    /// Export 4-channel RGBA PNG instead of opaque RGB.
    #[arg(long)]
    pub rgba: bool,

    /// Integer nearest-neighbor upscale factor (`N >= 1`) applied to exported PNG dimensions.
    #[arg(long, default_value_t = 1, value_parser = parse_nonzero_scale, value_name = "N")]
    pub scale: u32,

    /// Emit a standalone PS2 ELF32 (`.elf`) instead of dumping a PNG.
    #[arg(long)]
    pub emit_elf: bool,

    /// Print R5900 disassembly of the generated ELF stub (valid with `--emit-elf`).
    #[arg(long)]
    pub disasm_stub: bool,

    /// Compare replayed `.gsp` output against an external reference PNG (e.g. PCSX2 screenshot).
    #[arg(long, value_name = "REF_PNG")]
    pub compare_png: Option<PathBuf>,

    /// Optional diff PNG output path (darkened reference + yellow ±1 / magenta >1 markers).
    #[arg(long, value_name = "DIFF_PNG")]
    pub diff_out: Option<PathBuf>,

    /// Maximum allowed absolute per-channel difference `max(|dR|,|dG|,|dB|)` in `--compare-png`.
    #[arg(long, default_value_t = 0, value_name = "N")]
    pub tolerance: u8,

    /// Maximum number of mismatched coordinates printed in `--compare-png` summaries.
    #[arg(long, default_value_t = DEFAULT_MAX_MISMATCHES, value_name = "N")]
    pub max_mismatches: usize,

    /// Replay a binary `.gs` or Zstd-compressed `.gs.zst` dump and export PCRTC VSync frames.
    #[arg(long, value_name = "GS_FILE")]
    pub replay_gs: Option<PathBuf>,

    /// Optional 0-based VSync frame index or range (`N`, `A-B`, `A..=B`, `A..B`) for `--replay-gs`.
    #[arg(long, value_name = "RANGE")]
    pub frame_range: Option<FrameRange>,

    /// Emit a deterministic BIOS-free synthetic `.gs` / `.gs.zst` GPU benchmark dump.
    #[arg(long, value_name = "OUT_GS")]
    pub emit_bench_gs: Option<PathBuf>,

    /// Synthetic benchmark workload profile for `--emit-bench-gs` (`default`, `w3-approx`, `w4-approx`).
    #[arg(long, value_enum, default_value_t = BenchProfileArg::Default)]
    pub bench_profile: BenchProfileArg,

    /// Number of VSync frames emitted by `--emit-bench-gs` (`1..=10000`; defaults per `--bench-profile`).
    #[arg(long, value_parser = parse_bench_frames, value_name = "N")]
    pub frames: Option<usize>,

    /// Number of GS draws per frame emitted by `--emit-bench-gs` (`1..=32768`; defaults per `--bench-profile`).
    #[arg(long, value_parser = parse_bench_draws, value_name = "N")]
    pub draws_per_frame: Option<usize>,

    /// Fraction of textured draws emitted by `--emit-bench-gs` (`0.0..=1.0`; defaults per `--bench-profile`).
    #[arg(long, value_parser = parse_unit_fraction, value_name = "FRAC")]
    pub textured_fraction: Option<f32>,

    /// Number of overlapping `c_gt80` `ExactFeedback` draws per frame emitted by `--emit-bench-gs` (`0..=draws-per-frame`).
    #[arg(long, value_parser = parse_bench_feedback_draws, value_name = "N")]
    pub feedback_draws_per_frame: Option<usize>,

    /// Deterministic PRNG seed (`u64`, decimal or `0x` hex) for `--emit-bench-gs`.
    #[arg(long, default_value_t = DEFAULT_BENCH_SEED, value_parser = parse_u64_lit, value_name = "U64")]
    pub seed: u64,

    /// Benchmark replaying a `.gs` / `.gs.zst` dump reporting CPU submit and GPU timestamp percentiles.
    #[arg(long, value_name = "GS_FILE")]
    pub bench_replay: Option<PathBuf>,

    /// Warmup VSync frames excluded from `--bench-replay` percentile statistics.
    #[arg(long, default_value_t = 16, value_name = "N")]
    pub warmup_frames: usize,

    /// Optional cap on the number of measured VSync frames in `--bench-replay` (`1..=10000`, e.g., `10` for Tier A `ExactFeedback`).
    #[arg(long, value_parser = parse_bench_frames, value_name = "N")]
    pub bench_frames: Option<usize>,

    /// One or more `.gsp` packet-stream script paths (omit when using `--replay-gs`, `--emit-bench-gs`, `--bench-replay`, `--list-gpus`, or `--blend-sweep`).
    #[arg(required_unless_present_any = ["replay_gs", "emit_bench_gs", "bench_replay", "list_gpus", "blend_sweep"])]
    pub inputs: Vec<PathBuf>,
}

/// Target VRAM rectangle specification matching `.gsp surface` / `--rect`.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct DumpRect {
    pub bp_blocks: u32,
    pub bw: u32,
    pub format: PixelFormat,
    pub width: u32,
    pub height: u32,
}

impl From<GspSurfaceHint> for DumpRect {
    fn from(h: GspSurfaceHint) -> Self {
        Self {
            bp_blocks: h.bp_blocks,
            bw: h.bw,
            format: h.format,
            width: h.width,
            height: h.height,
        }
    }
}

impl From<DumpRect> for GspSurfaceHint {
    fn from(r: DumpRect) -> Self {
        Self {
            bp_blocks: r.bp_blocks,
            bw: r.bw,
            format: r.format,
            width: r.width,
            height: r.height,
        }
    }
}

impl FromStr for DumpRect {
    type Err = String;

    fn from_str(spec: &str) -> Result<Self, Self::Err> {
        let parts: Vec<&str> = spec.split(',').map(str::trim).collect();
        if parts.len() != 5 {
            return Err("expected FBP,FBW,PSM,W,H (5 comma-separated fields)".to_string());
        }
        let fbp_pages = parse_u32_lit(parts[0])?;
        let bw = parse_u32_lit(parts[1])?;
        let format = parse_psm(parts[2])?;
        let width = parse_u32_lit(parts[3])?;
        let height = parse_u32_lit(parts[4])?;
        if bw == 0 || width == 0 || height == 0 {
            return Err("FBW, W, and H must all be non-zero".to_string());
        }
        Ok(Self {
            bp_blocks: fbp_pages * 32,
            bw,
            format,
            width,
            height,
        })
    }
}

/// Errors produced by `ps2-gs-runner`.
#[derive(Debug, Error)]
pub enum RunnerError {
    #[error("failed to read '{path}': {source}")]
    ReadFile {
        path: String,
        #[source]
        source: std::io::Error,
    },
    #[error("failed to parse .gsp script '{path}': {source}")]
    ParseGsp {
        path: String,
        #[source]
        source: GspParseError,
    },
    #[error("`--out` cannot be combined with multiple input scripts")]
    OutWithMultipleInputs,
    #[error("`--compare-png` requires exactly one input `.gsp` script")]
    CompareWithMultipleInputs,
    #[error("`--emit-elf` requires exactly one input `.gsp` script")]
    EmitWithMultipleInputs,
    #[error("`--emit-elf`, `--compare-png`, `--replay-gs`, `--emit-bench-gs`, `--bench-replay`, `--list-gpus`, and `--blend-sweep` cannot be combined")]
    ConflictingModes,
    #[error("`--blend-sweep` requires `--backend vulkan`")]
    BlendSweepRequiresVulkan,
    #[error("`--gpu-index` requires `--backend vulkan`")]
    GpuIndexRequiresVulkan,
    #[error("`--vulkan-exact-blend` requires `--backend vulkan`")]
    VulkanExactBlendRequiresVulkan,
    #[error("invalid `--emit-bench-gs` configuration: {0}")]
    InvalidBenchConfig(String),
    #[error(
        "GPU alpha-blend sweep failed: {failed_equations} equation(s) exceeded tolerance (overall max |hw - sw| = {overall_max_delta}, gt1 = {total_pixels_gt1}, exact_feedback = {exact_feedback_draws})"
    )]
    BlendSweepFailed {
        failed_equations: usize,
        overall_max_delta: u8,
        total_pixels_gt1: u64,
        exact_feedback_draws: u64,
    },
    #[error("`--out` cannot be combined with multiple exported frames ({0} frames)")]
    OutWithMultipleFrames(usize),
    #[error("no `--rect` supplied and '{0}' contains neither a valid `surface` directive nor an active FRAME_1/SCISSOR_1 rect")]
    MissingSurface(String),
    #[error("unsupported PNG dump pixel format {0:?} (expected 32/24/16-bit color/Z format)")]
    UnsupportedFormat(PixelFormat),
    #[error("invalid PNG scale factor {0} (must be >= 1 and fit u32 dimensions)")]
    InvalidScale(u32),
    #[error("I/O error writing '{path}': {source}")]
    WriteIo {
        path: String,
        #[source]
        source: std::io::Error,
    },
    #[error("PNG encoding error for '{path}': {source}")]
    PngEncode {
        path: String,
        #[source]
        source: png::EncodingError,
    },
    #[error("ELF emission error: {0}")]
    ElfEmit(#[from] ElfEmitError),
    #[error("GS dump replay error: {0}")]
    GsDump(#[from] GsDumpError),
    #[error("GS backend error: {0}")]
    Backend(#[from] GsBackendError),
    #[error("PNG comparison error: {0}")]
    PngCompare(#[from] PngDiffError),
    #[error(
        "PNG comparison exceeded tolerance {tolerance}: max per-channel delta was {max_delta} \
         ({mismatch_pixels} pixel(s) outside tolerance)"
    )]
    ToleranceExceeded {
        tolerance: u8,
        max_delta: u8,
        mismatch_pixels: usize,
    },
}

fn parse_nonzero_scale(token: &str) -> Result<u32, String> {
    let scale = parse_u32_lit(token)?;
    if scale == 0 {
        return Err("scale factor must be >= 1".to_string());
    }
    Ok(scale)
}

fn parse_u32_lit(token: &str) -> Result<u32, String> {
    let clean = token.replace('_', "");
    let res = if let Some(hex) = clean
        .strip_prefix("0x")
        .or_else(|| clean.strip_prefix("0X"))
    {
        u32::from_str_radix(hex, 16)
    } else {
        clean.parse::<u32>()
    };
    res.map_err(|e| format!("'{token}': {e}"))
}

fn parse_u64_lit(token: &str) -> Result<u64, String> {
    let clean = token.replace('_', "");
    let res = if let Some(hex) = clean
        .strip_prefix("0x")
        .or_else(|| clean.strip_prefix("0X"))
    {
        u64::from_str_radix(hex, 16)
    } else {
        clean.parse::<u64>()
    };
    res.map_err(|e| format!("'{token}': {e}"))
}

fn parse_bench_frames(token: &str) -> Result<usize, String> {
    let n = parse_u32_lit(token)? as usize;
    if n == 0 || n > MAX_BENCH_FRAMES {
        return Err(format!("frames must be in 1..={MAX_BENCH_FRAMES}"));
    }
    Ok(n)
}

fn parse_bench_draws(token: &str) -> Result<usize, String> {
    let n = parse_u32_lit(token)? as usize;
    if n == 0 || n > MAX_BENCH_DRAWS_PER_FRAME {
        return Err(format!(
            "draws-per-frame must be in 1..={MAX_BENCH_DRAWS_PER_FRAME}"
        ));
    }
    Ok(n)
}

fn parse_bench_feedback_draws(token: &str) -> Result<usize, String> {
    let n = parse_u32_lit(token)? as usize;
    if n > MAX_BENCH_DRAWS_PER_FRAME {
        return Err(format!(
            "feedback-draws-per-frame must be in 0..={MAX_BENCH_DRAWS_PER_FRAME}"
        ));
    }
    Ok(n)
}

fn parse_unit_fraction(token: &str) -> Result<f32, String> {
    let v: f32 = token
        .trim()
        .parse()
        .map_err(|e| format!("invalid fraction '{token}': {e}"))?;
    if !v.is_finite() || !(0.0..=1.0).contains(&v) {
        return Err(format!(
            "textured-fraction must be finite in 0.0..=1.0 (got '{token}')"
        ));
    }
    Ok(v)
}

fn parse_psm(token: &str) -> Result<PixelFormat, String> {
    match token.to_ascii_uppercase().as_str() {
        "PSMCT32" => Ok(PixelFormat::Psmct32),
        "PSMCT24" => Ok(PixelFormat::Psmct24),
        "PSMCT16" => Ok(PixelFormat::Psmct16),
        "PSMCT16S" => Ok(PixelFormat::Psmct16s),
        "PSMT8" | "PSMCT8" => Ok(PixelFormat::Psmt8),
        "PSMT4" | "PSMCT4" => Ok(PixelFormat::Psmt4),
        "PSMZ32" => Ok(PixelFormat::Psmz32),
        "PSMZ24" => Ok(PixelFormat::Psmz24),
        "PSMZ16" => Ok(PixelFormat::Psmz16),
        "PSMZ16S" => Ok(PixelFormat::Psmz16s),
        _ => {
            let v = parse_u32_lit(token).map_err(|e| format!("invalid PSM: {e}"))?;
            u8::try_from(v)
                .ok()
                .and_then(PixelFormat::from_raw)
                .ok_or_else(|| format!("unknown pixel format '{token}'"))
        }
    }
}

/// Convert a native GS VRAM pixel into 8-bit `[R, G, B, A]`.
pub fn decode_pixel_rgba8(raw: u32, format: PixelFormat) -> Result<[u8; 4], RunnerError> {
    match format {
        PixelFormat::Psmct32 | PixelFormat::Psmz32 => Ok([
            raw as u8,
            (raw >> 8) as u8,
            (raw >> 16) as u8,
            (raw >> 24) as u8,
        ]),
        PixelFormat::Psmct24 | PixelFormat::Psmz24 => {
            Ok([raw as u8, (raw >> 8) as u8, (raw >> 16) as u8, 0xFF])
        }
        PixelFormat::Psmct16
        | PixelFormat::Psmct16s
        | PixelFormat::Psmz16
        | PixelFormat::Psmz16s => {
            let r5 = (raw & 0x1F) as u8;
            let g5 = ((raw >> 5) & 0x1F) as u8;
            let b5 = ((raw >> 10) & 0x1F) as u8;
            let a1 = ((raw >> 15) & 1) as u8;
            Ok([
                (r5 << 3) | (r5 >> 2),
                (g5 << 3) | (g5 >> 2),
                (b5 << 3) | (b5 >> 2),
                if a1 != 0 { 0xFF } else { 0x00 },
            ])
        }
        other => Err(RunnerError::UnsupportedFormat(other)),
    }
}

/// Read a GS VRAM region into an opaque 8-bit [`RgbImage`].
pub fn extract_rgb_image(gs: &GsState, rect: DumpRect) -> Result<RgbImage, RunnerError> {
    let total = (rect.width as usize).saturating_mul(rect.height as usize);
    let mut pixels = Vec::with_capacity(total);
    for y in 0..rect.height {
        for x in 0..rect.width {
            let raw = gs
                .vram
                .read_pixel_raw(rect.format, rect.bp_blocks, rect.bw, x, y);
            let [r, g, b, _] = decode_pixel_rgba8(raw, rect.format)?;
            pixels.push([r, g, b]);
        }
    }
    Ok(RgbImage {
        width: rect.width,
        height: rect.height,
        pixels,
    })
}

/// Encode `rect` from `gs.vram` as an RGB or RGBA PNG with integer nearest-neighbor `scale`.
pub fn encode_framebuffer_png<W: Write>(
    gs: &GsState,
    rect: DumpRect,
    rgba: bool,
    scale: u32,
    writer: W,
    label: &str,
) -> Result<(), RunnerError> {
    if scale == 0 {
        return Err(RunnerError::InvalidScale(scale));
    }
    let out_w = rect
        .width
        .checked_mul(scale)
        .ok_or(RunnerError::InvalidScale(scale))?;
    let out_h = rect
        .height
        .checked_mul(scale)
        .ok_or(RunnerError::InvalidScale(scale))?;

    let channels = if rgba { 4 } else { 3 };
    let total = (out_w as usize)
        .checked_mul(out_h as usize)
        .and_then(|px| px.checked_mul(channels))
        .ok_or(RunnerError::InvalidScale(scale))?;
    let mut pixels = Vec::with_capacity(total);
    let mut scaled_row = Vec::with_capacity((out_w as usize) * channels);

    for y in 0..rect.height {
        scaled_row.clear();
        for x in 0..rect.width {
            let raw = gs
                .vram
                .read_pixel_raw(rect.format, rect.bp_blocks, rect.bw, x, y);
            let [r, g, b, a] = decode_pixel_rgba8(raw, rect.format)?;
            for _ in 0..scale {
                scaled_row.push(r);
                scaled_row.push(g);
                scaled_row.push(b);
                if rgba {
                    scaled_row.push(a);
                }
            }
        }
        for _ in 0..scale {
            pixels.extend_from_slice(&scaled_row);
        }
    }

    let mut encoder = png::Encoder::new(writer, out_w, out_h);
    encoder.set_color(if rgba {
        png::ColorType::Rgba
    } else {
        png::ColorType::Rgb
    });
    encoder.set_depth(png::BitDepth::Eight);
    let mut png_writer = encoder
        .write_header()
        .map_err(|source| RunnerError::PngEncode {
            path: label.to_string(),
            source,
        })?;
    png_writer
        .write_image_data(&pixels)
        .map_err(|source| RunnerError::PngEncode {
            path: label.to_string(),
            source,
        })?;
    Ok(())
}

/// Infer framebuffer dump dimensions from `FRAME_1` and `SCISSOR_1` when `surface` is absent.
pub fn infer_rect_from_state(gs: &GsState) -> Option<DumpRect> {
    let frame = gs.regs.ctx[0].frame;
    let scissor = gs.regs.ctx[0].scissor;
    let w = u32::from(scissor.scax1()).saturating_sub(u32::from(scissor.scax0())) + 1;
    let h = u32::from(scissor.scay1()).saturating_sub(u32::from(scissor.scay0())) + 1;
    let format = PixelFormat::from_raw(frame.psm_raw())?;
    if frame.fbw() == 0 || (scissor.scax0() == 0 && scissor.scax1() == 0) {
        return None;
    }
    Some(DumpRect {
        bp_blocks: frame.fbp() * 32,
        bw: frame.fbw(),
        format,
        width: w,
        height: h,
    })
}

fn resolve_dump_rect(
    explicit: Option<DumpRect>,
    surface_hint: Option<GspSurfaceHint>,
    gs: &GsState,
    input_str: &str,
) -> Result<DumpRect, RunnerError> {
    if let Some(rect) = explicit {
        Ok(rect)
    } else if let Some(hint) = surface_hint {
        Ok(hint.into())
    } else {
        infer_rect_from_state(gs).ok_or_else(|| RunnerError::MissingSurface(input_str.to_string()))
    }
}

fn ensure_parent_dir(path: &std::path::Path) -> Result<(), RunnerError> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent).map_err(|source| RunnerError::WriteIo {
                path: parent.display().to_string(),
                source,
            })?;
        }
    }
    Ok(())
}

fn resolve_output_path(cli: &Cli, input_path: &std::path::Path, default_ext: &str) -> PathBuf {
    if let Some(explicit_out) = &cli.out {
        explicit_out.clone()
    } else {
        let stem = input_path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("frame");
        cli.out_dir.join(format!("{stem}.{default_ext}"))
    }
}

fn run_emit_elf(cli: &Cli) -> Result<(), RunnerError> {
    if cli.inputs.len() != 1 {
        return Err(RunnerError::EmitWithMultipleInputs);
    }
    let input_path = &cli.inputs[0];
    let input_str = input_path.display().to_string();
    let src = fs::read_to_string(input_path).map_err(|source| RunnerError::ReadFile {
        path: input_str.clone(),
        source,
    })?;

    let cmds = parse_gsp_script(&src).map_err(|source| RunnerError::ParseGsp {
        path: input_str.clone(),
        source,
    })?;

    let mut gs = GsState::new();
    let surface_hint =
        execute_gsp_script(&mut gs, &src).map_err(|source| RunnerError::ParseGsp {
            path: input_str.clone(),
            source,
        })?;
    let rect = resolve_dump_rect(cli.rect, surface_hint, &gs, &input_str)?;
    let hint: GspSurfaceHint = rect.into();
    let elf = build_elf_from_gsp(&cmds, &hint)?;

    let out_path = resolve_output_path(cli, input_path, "elf");
    ensure_parent_dir(&out_path)?;
    fs::write(&out_path, &elf.bytes).map_err(|source| RunnerError::WriteIo {
        path: out_path.display().to_string(),
        source,
    })?;

    println!(
        "wrote {} ({} bytes, {} priv writes, {} QWC)",
        out_path.display(),
        elf.bytes.len(),
        elf.priv_writes.len(),
        elf.qwc_stream.len()
    );
    if cli.disasm_stub {
        for line in disassemble_stub(&elf.stub_words) {
            println!("  {line}");
        }
    }
    Ok(())
}

fn run_compare_png(cli: &Cli, ref_path: &std::path::Path) -> Result<(), RunnerError> {
    if cli.inputs.len() != 1 {
        return Err(RunnerError::CompareWithMultipleInputs);
    }
    let input_path = &cli.inputs[0];
    let input_str = input_path.display().to_string();
    let src = fs::read_to_string(input_path).map_err(|source| RunnerError::ReadFile {
        path: input_str.clone(),
        source,
    })?;

    let mut gs = GsState::new();
    let surface_hint =
        execute_gsp_script(&mut gs, &src).map_err(|source| RunnerError::ParseGsp {
            path: input_str.clone(),
            source,
        })?;
    let rect = resolve_dump_rect(cli.rect, surface_hint, &gs, &input_str)?;
    let expected = extract_rgb_image(&gs, rect)?;

    let ref_str = ref_path.display().to_string();
    let ref_file = File::open(ref_path).map_err(|source| PngDiffError::Io {
        path: ref_str.clone(),
        source,
    })?;
    let reference = decode_png_rgb(BufReader::new(ref_file), &ref_str)?;
    let report = compare_rgb_images_with_limit(&expected, &reference, cli.max_mismatches)?;

    println!("{}", report.format_summary());

    if let Some(diff_path) = &cli.diff_out {
        ensure_parent_dir(diff_path)?;
        write_rgb_png(&report.diff_image, &diff_path.display().to_string())?;
        println!("wrote diff {}", diff_path.display());
    }

    let max_delta = report.max_channel_delta();
    if max_delta > cli.tolerance {
        let mismatch_pixels = report.pixels_exceeding(cli.tolerance);
        return Err(RunnerError::ToleranceExceeded {
            tolerance: cli.tolerance,
            max_delta,
            mismatch_pixels,
        });
    }

    Ok(())
}

/// Encode a raw RGBA8 buffer (`width * height * 4`) as an RGB or RGBA PNG with nearest-neighbor `scale`.
pub fn encode_rgba8_png<W: Write>(
    rgba_buf: &[u8],
    width: u32,
    height: u32,
    rgba: bool,
    scale: u32,
    writer: W,
    label: &str,
) -> Result<(), RunnerError> {
    if scale == 0 {
        return Err(RunnerError::InvalidScale(scale));
    }
    let out_w = width
        .checked_mul(scale)
        .ok_or(RunnerError::InvalidScale(scale))?;
    let out_h = height
        .checked_mul(scale)
        .ok_or(RunnerError::InvalidScale(scale))?;

    let channels = if rgba { 4 } else { 3 };
    let total = (out_w as usize)
        .checked_mul(out_h as usize)
        .and_then(|px| px.checked_mul(channels))
        .ok_or(RunnerError::InvalidScale(scale))?;
    let mut pixels = Vec::with_capacity(total);
    let mut scaled_row = Vec::with_capacity((out_w as usize) * channels);

    for y in 0..(height as usize) {
        scaled_row.clear();
        let row_start = y * (width as usize) * 4;
        for x in 0..(width as usize) {
            let idx = row_start + x * 4;
            let r = rgba_buf[idx];
            let g = rgba_buf[idx + 1];
            let b = rgba_buf[idx + 2];
            let a = rgba_buf[idx + 3];
            for _ in 0..scale {
                scaled_row.push(r);
                scaled_row.push(g);
                scaled_row.push(b);
                if rgba {
                    scaled_row.push(a);
                }
            }
        }
        for _ in 0..scale {
            pixels.extend_from_slice(&scaled_row);
        }
    }

    let mut encoder = png::Encoder::new(writer, out_w, out_h);
    encoder.set_color(if rgba {
        png::ColorType::Rgba
    } else {
        png::ColorType::Rgb
    });
    encoder.set_depth(png::BitDepth::Eight);
    let mut png_writer = encoder
        .write_header()
        .map_err(|source| RunnerError::PngEncode {
            path: label.to_string(),
            source,
        })?;
    png_writer
        .write_image_data(&pixels)
        .map_err(|source| RunnerError::PngEncode {
            path: label.to_string(),
            source,
        })?;
    Ok(())
}

/// Convert a flat RGBA8 buffer into an opaque [`RgbImage`].
pub fn rgba8_to_rgb_image(rgba_buf: &[u8], width: u32, height: u32) -> RgbImage {
    let total = (width as usize).saturating_mul(height as usize);
    let mut pixels = Vec::with_capacity(total);
    for px in rgba_buf.as_chunks::<4>().0.iter().take(total) {
        pixels.push([px[0], px[1], px[2]]);
    }
    RgbImage {
        width,
        height,
        pixels,
    }
}

fn create_backend(
    kind: BackendArg,
    gpu_index: Option<usize>,
    vulkan_exact_blend: bool,
) -> Result<GsBackend, RunnerError> {
    match kind {
        BackendArg::Sw => {
            if gpu_index.is_some() {
                return Err(RunnerError::GpuIndexRequiresVulkan);
            }
            if vulkan_exact_blend {
                return Err(RunnerError::VulkanExactBlendRequiresVulkan);
            }
            Ok(GsBackend::new_sw())
        }
        BackendArg::Vulkan => {
            let accuracy = if vulkan_exact_blend {
                BlendAccuracy::ExactFeedback
            } else {
                BlendAccuracy::DualSrcFast
            };
            Ok(GsBackend::new_vulkan_with_gpu_index(accuracy, gpu_index)?)
        }
    }
}

/// Inclusive pixel bounding box `(x0, y0)..=(x1, y1)` for diff reporting.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
struct PixelBbox {
    x0: u32,
    y0: u32,
    x1: u32,
    y1: u32,
}

impl PixelBbox {
    fn include(&mut self, x: u32, y: u32) {
        self.x0 = self.x0.min(x);
        self.y0 = self.y0.min(y);
        self.x1 = self.x1.max(x);
        self.y1 = self.y1.max(y);
    }

    fn format_opt(bbox: Option<Self>) -> String {
        match bbox {
            Some(b) => format!("({},{})..=({},{})", b.x0, b.y0, b.x1, b.y1),
            None => "none".to_string(),
        }
    }
}

/// Per-frame RGB comparison statistics including changed-pixel bounding boxes.
#[derive(Copy, Clone, Debug, PartialEq)]
struct FrameRgbDiffMetrics {
    total_px: usize,
    exact: usize,
    pm1: usize,
    gt1: usize,
    exact_pct: f64,
    mae: f64,
    rmse: f64,
    diff_bbox: Option<PixelBbox>,
    gt1_bbox: Option<PixelBbox>,
}

fn compute_frame_rgb_diff_metrics(actual: &RgbImage, sw: &RgbImage) -> FrameRgbDiffMetrics {
    debug_assert_eq!(actual.width, sw.width);
    debug_assert_eq!(actual.height, sw.height);
    debug_assert_eq!(actual.pixels.len(), sw.pixels.len());

    let width = actual.width.max(1) as usize;
    let total_px = actual.pixels.len();
    let mut exact = 0usize;
    let mut pm1 = 0usize;
    let mut gt1 = 0usize;
    let mut sum_abs = 0u64;
    let mut sum_sq = 0u64;
    let mut diff_bbox: Option<PixelBbox> = None;
    let mut gt1_bbox: Option<PixelBbox> = None;

    for (idx, (&a, &b)) in actual.pixels.iter().zip(sw.pixels.iter()).enumerate() {
        let dr = u64::from(a[0].abs_diff(b[0]));
        let dg = u64::from(a[1].abs_diff(b[1]));
        let db = u64::from(a[2].abs_diff(b[2]));
        let m = dr.max(dg).max(db);
        if m == 0 {
            exact += 1;
        } else {
            let x = (idx % width) as u32;
            let y = (idx / width) as u32;
            match &mut diff_bbox {
                Some(bb) => bb.include(x, y),
                None => {
                    diff_bbox = Some(PixelBbox {
                        x0: x,
                        y0: y,
                        x1: x,
                        y1: y,
                    });
                }
            }
            if m == 1 {
                pm1 += 1;
            } else {
                gt1 += 1;
                match &mut gt1_bbox {
                    Some(bb) => bb.include(x, y),
                    None => {
                        gt1_bbox = Some(PixelBbox {
                            x0: x,
                            y0: y,
                            x1: x,
                            y1: y,
                        });
                    }
                }
            }
        }
        sum_abs += dr + dg + db;
        sum_sq += dr * dr + dg * dg + db * db;
    }

    let exact_pct = if total_px > 0 {
        (exact as f64) * 100.0 / (total_px as f64)
    } else {
        100.0
    };
    let denom = (total_px.saturating_mul(3)).max(1) as f64;
    let mae = (sum_abs as f64) / denom;
    let rmse = ((sum_sq as f64) / denom).sqrt();

    FrameRgbDiffMetrics {
        total_px,
        exact,
        pm1,
        gt1,
        exact_pct,
        mae,
        rmse,
        diff_bbox,
        gt1_bbox,
    }
}

fn format_vk_telemetry_line(telem: &ps2_gs::GsBackendTelemetry) -> String {
    let avg_fb = if telem.frames_counted > 0 {
        (telem.exact_feedback_draws_total as f64) / (telem.frames_counted as f64)
    } else {
        0.0
    };
    let fb = telem.exact_feedback_reasons;
    let rb = telem.cpu_rb_reasons;
    let tr = telem.tex_in_rt_reasons;
    format!(
        "vk-telemetry: dual_src={}, one_one={}, exact_feedback={} (avg={avg_fb:.2}/frame, max={}/frame, last={}) [blend_eq={}, c_gt80={}, c_ad={}, pabe={}, date={}, colclamp0={}, dthe16={}, fbmsk={}, afail_rgb={}, forced={}], shuffles={}, rt_copy={}, z_clear={}, rp={}, cpu_rb={} [tex_rt={}, depth_tex={}, clut={}, trx0={}, trx12={}, fmt_sw={}, pcrtc={}, surf={}], tex_rt_reasons=[fmt={}, subpage={}, diff_fbp={}, bw={}, dim={}, partial={}], z32_lossy={}, pipelines={}, disk_cache_hit={} ({}B)",
        telem.dual_src_draws_total,
        telem.one_one_blend_draws_total,
        telem.exact_feedback_draws_total,
        telem.exact_feedback_draws_max_frame,
        telem.exact_feedback_draws_last_frame,
        fb.blend_eq,
        fb.c_gt_80,
        fb.c_ad,
        fb.pabe,
        fb.date,
        fb.colclamp0,
        fb.dthe_16bit,
        fb.bitwise_fbmsk,
        fb.afail_rgb_only,
        fb.forced_exact,
        telem.channel_shuffles_folded,
        telem.rt_fast_copies,
        telem.depth_clear_fast_paths,
        telem.render_passes_total,
        telem.cpu_rt_readbacks,
        rb.tex_in_rt,
        rb.depth_as_tex,
        rb.clut_from_rt,
        rb.trxdir_0,
        rb.trxdir_1_2,
        rb.format_switch,
        rb.pcrtc_fallback,
        rb.surface_readout,
        tr.fmt_mismatch,
        tr.subpage_tbp,
        tr.different_fbp,
        tr.bw_mismatch,
        tr.dim_exceeds_rt,
        tr.partial_owner,
        telem.psmz32_lossy_readbacks,
        telem.pipelines_compiled,
        telem.pipeline_cache_loaded_from_disk,
        telem.pipeline_cache_loaded_bytes,
    )
}

/// Result of comparing a backend's RGBA8 output against the reference SW GS oracle.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct BackendDiffSummary {
    pub width: u32,
    pub height: u32,
    pub total_pixels: usize,
    pub diff_pixels: usize,
    pub rgb_diff_pixels: usize,
    pub alpha_diff_pixels: usize,
    pub max_channel_delta: u8,
    pub max_rgb_delta: u8,
    pub max_alpha_delta: u8,
}

/// Compare two flat RGBA8 images of identical dimensions (`width * height * 4` bytes).
pub fn compare_rgba8_buffers(
    actual: &[u8],
    expected: &[u8],
    width: u32,
    height: u32,
) -> BackendDiffSummary {
    let total_pixels = (width as usize).saturating_mul(height as usize);
    let mut diff_pixels = 0usize;
    let mut rgb_diff_pixels = 0usize;
    let mut alpha_diff_pixels = 0usize;
    let mut max_rgb_delta = 0u8;
    let mut max_alpha_delta = 0u8;

    for (a, e) in actual
        .as_chunks::<4>()
        .0
        .iter()
        .zip(expected.as_chunks::<4>().0.iter())
        .take(total_pixels)
    {
        let dr = a[0].abs_diff(e[0]);
        let dg = a[1].abs_diff(e[1]);
        let db = a[2].abs_diff(e[2]);
        let da = a[3].abs_diff(e[3]);
        let rgb_d = dr.max(dg).max(db);
        if rgb_d > 0 {
            rgb_diff_pixels += 1;
            max_rgb_delta = max_rgb_delta.max(rgb_d);
        }
        if da > 0 {
            alpha_diff_pixels += 1;
            max_alpha_delta = max_alpha_delta.max(da);
        }
        if rgb_d > 0 || da > 0 {
            diff_pixels += 1;
        }
    }

    BackendDiffSummary {
        width,
        height,
        total_pixels,
        diff_pixels,
        rgb_diff_pixels,
        alpha_diff_pixels,
        max_channel_delta: max_rgb_delta.max(max_alpha_delta),
        max_rgb_delta,
        max_alpha_delta,
    }
}

fn run_diff_sw(cli: &Cli) -> Result<(), RunnerError> {
    if cli.diff_out.is_some() && cli.inputs.len() > 1 {
        return Err(RunnerError::CompareWithMultipleInputs);
    }
    let mut target_backend = create_backend(cli.backend, cli.gpu_index, cli.vulkan_exact_blend)?;
    let backend_label = match cli.backend {
        BackendArg::Sw => "sw",
        BackendArg::Vulkan => "vulkan",
    };

    let mut worst_max_delta = 0u8;
    let mut total_exceeding = 0usize;

    for input_path in &cli.inputs {
        let input_str = input_path.display().to_string();
        let src = fs::read_to_string(input_path).map_err(|source| RunnerError::ReadFile {
            path: input_str.clone(),
            source,
        })?;

        let mut sw_gs = GsState::new();
        let surface_hint =
            execute_gsp_script(&mut sw_gs, &src).map_err(|source| RunnerError::ParseGsp {
                path: input_str.clone(),
                source,
            })?;
        let rect = resolve_dump_rect(cli.rect, surface_hint, &sw_gs, &input_str)?;

        target_backend.reset();
        let _ = execute_gsp_script_backend(&mut target_backend, &src).map_err(|source| {
            RunnerError::ParseGsp {
                path: input_str.clone(),
                source,
            }
        })?;

        let sw_rgba = ps2_gs::readout_sw_surface_rgba8(
            &sw_gs,
            rect.bp_blocks,
            rect.bw,
            rect.format,
            rect.width,
            rect.height,
        )?;
        let actual_rgba = target_backend.readout_surface_rgba8(
            rect.bp_blocks,
            rect.bw,
            rect.format,
            rect.width,
            rect.height,
        )?;

        let summary = compare_rgba8_buffers(&actual_rgba, &sw_rgba, rect.width, rect.height);
        println!(
            "[{backend_label} vs sw] {input_str} ({}x{}): diff_pixels={}/{} (rgb_diff={}, alpha_diff={}), max_channel_delta={} (rgb={}, alpha={})",
            summary.width,
            summary.height,
            summary.diff_pixels,
            summary.total_pixels,
            summary.rgb_diff_pixels,
            summary.alpha_diff_pixels,
            summary.max_channel_delta,
            summary.max_rgb_delta,
            summary.max_alpha_delta,
        );

        let actual_rgb = rgba8_to_rgb_image(&actual_rgba, rect.width, rect.height);
        let sw_rgb = rgba8_to_rgb_image(&sw_rgba, rect.width, rect.height);
        let rgb_report = compare_rgb_images_with_limit(&actual_rgb, &sw_rgb, cli.max_mismatches)?;
        if summary.diff_pixels > 0 && rgb_report.pixels_exceeding(0) > 0 {
            println!("{}", rgb_report.format_summary());
        }
        if let Some(diff_path) = &cli.diff_out {
            ensure_parent_dir(diff_path)?;
            write_rgb_png(&rgb_report.diff_image, &diff_path.display().to_string())?;
            println!("wrote diff {}", diff_path.display());
        }

        if summary.max_channel_delta > cli.tolerance {
            worst_max_delta = worst_max_delta.max(summary.max_channel_delta);
            total_exceeding += summary.diff_pixels;
        }
    }

    if worst_max_delta > cli.tolerance {
        return Err(RunnerError::ToleranceExceeded {
            tolerance: cli.tolerance,
            max_delta: worst_max_delta,
            mismatch_pixels: total_exceeding,
        });
    }
    Ok(())
}

fn run_render_pngs(cli: &Cli) -> Result<(), RunnerError> {
    if cli.out.is_some() && cli.inputs.len() > 1 {
        return Err(RunnerError::OutWithMultipleInputs);
    }

    let mut backend = create_backend(cli.backend, cli.gpu_index, cli.vulkan_exact_blend)?;

    for input_path in &cli.inputs {
        let input_str = input_path.display().to_string();
        let src = fs::read_to_string(input_path).map_err(|source| RunnerError::ReadFile {
            path: input_str.clone(),
            source,
        })?;

        backend.reset();
        let surface_hint = execute_gsp_script_backend(&mut backend, &src).map_err(|source| {
            RunnerError::ParseGsp {
                path: input_str.clone(),
                source,
            }
        })?;

        let rect = if let Some(rect) = cli.rect {
            rect
        } else if let Some(hint) = surface_hint {
            hint.into()
        } else if let Some(sw) = backend.as_sw() {
            infer_rect_from_state(sw)
                .ok_or_else(|| RunnerError::MissingSurface(input_str.clone()))?
        } else {
            let mut tmp = GsState::new();
            let _ = execute_gsp_script(&mut tmp, &src);
            infer_rect_from_state(&tmp)
                .ok_or_else(|| RunnerError::MissingSurface(input_str.clone()))?
        };

        let out_path = resolve_output_path(cli, input_path, "png");
        ensure_parent_dir(&out_path)?;

        let out_str = out_path.display().to_string();
        let file = File::create(&out_path).map_err(|source| RunnerError::WriteIo {
            path: out_str.clone(),
            source,
        })?;
        let rgba_buf = backend.readout_surface_rgba8(
            rect.bp_blocks,
            rect.bw,
            rect.format,
            rect.width,
            rect.height,
        )?;
        encode_rgba8_png(
            &rgba_buf,
            rect.width,
            rect.height,
            cli.rgba,
            cli.scale,
            BufWriter::new(file),
            &out_str,
        )?;
        println!("wrote {}", out_path.display());
    }

    Ok(())
}

/// Encode a resolved [`PcrtFrame`] as an RGB888 PNG with integer nearest-neighbor `scale`.
pub fn encode_pcrtc_frame_png<W: Write>(
    frame: &PcrtFrame,
    scale: u32,
    writer: W,
    label: &str,
) -> Result<(), RunnerError> {
    if scale == 0 {
        return Err(RunnerError::InvalidScale(scale));
    }
    let out_w = frame
        .width
        .checked_mul(scale)
        .ok_or(RunnerError::InvalidScale(scale))?;
    let out_h = frame
        .height
        .checked_mul(scale)
        .ok_or(RunnerError::InvalidScale(scale))?;

    let total = (out_w as usize)
        .checked_mul(out_h as usize)
        .and_then(|px| px.checked_mul(3))
        .ok_or(RunnerError::InvalidScale(scale))?;
    let mut pixels = Vec::with_capacity(total);
    let mut scaled_row = Vec::with_capacity((out_w as usize) * 3);

    for y in 0..(frame.height as usize) {
        scaled_row.clear();
        let row_start = y * (frame.width as usize) * 3;
        for x in 0..(frame.width as usize) {
            let idx = row_start + x * 3;
            let r = frame.rgb[idx];
            let g = frame.rgb[idx + 1];
            let b = frame.rgb[idx + 2];
            for _ in 0..scale {
                scaled_row.push(r);
                scaled_row.push(g);
                scaled_row.push(b);
            }
        }
        for _ in 0..scale {
            pixels.extend_from_slice(&scaled_row);
        }
    }

    let mut encoder = png::Encoder::new(writer, out_w, out_h);
    encoder.set_color(png::ColorType::Rgb);
    encoder.set_depth(png::BitDepth::Eight);
    let mut png_writer = encoder
        .write_header()
        .map_err(|source| RunnerError::PngEncode {
            path: label.to_string(),
            source,
        })?;
    png_writer
        .write_image_data(&pixels)
        .map_err(|source| RunnerError::PngEncode {
            path: label.to_string(),
            source,
        })?;
    Ok(())
}

fn gs_dump_stem(path: &std::path::Path) -> String {
    let name = path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("gs_dump");
    if let Some(s) = name.strip_suffix(".gs.zst") {
        s.to_string()
    } else if let Some(s) = name.strip_suffix(".gs") {
        s.to_string()
    } else {
        path.file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("gs_dump")
            .to_string()
    }
}

fn pcrtc_frame_to_rgb_image(frame: &PcrtFrame) -> RgbImage {
    let total = (frame.width as usize).saturating_mul(frame.height as usize);
    let mut pixels = Vec::with_capacity(total);
    for px in frame.rgb.as_chunks::<3>().0.iter().take(total) {
        pixels.push(*px);
    }
    RgbImage {
        width: frame.width,
        height: frame.height,
        pixels,
    }
}

fn run_replay_gs(cli: &Cli, gs_path: &std::path::Path) -> Result<(), RunnerError> {
    let path_str = gs_path.display().to_string();
    let backend_label = match cli.backend {
        BackendArg::Sw => "sw",
        BackendArg::Vulkan => "vulkan",
    };
    let mut target_backend = create_backend(cli.backend, cli.gpu_index, cli.vulkan_exact_blend)?;
    let file = File::open(gs_path).map_err(|source| RunnerError::ReadFile {
        path: path_str.clone(),
        source,
    })?;
    let summary =
        replay_gs_reader_with_backend(BufReader::new(file), &mut target_backend, cli.frame_range)?;
    let telem = target_backend.telemetry();

    if cli.diff_sw {
        let sw_file = File::open(gs_path).map_err(|source| RunnerError::ReadFile {
            path: path_str,
            source,
        })?;
        let mut sw_backend = GsBackend::new_sw();
        let sw_summary = replay_gs_reader_with_backend(
            BufReader::new(sw_file),
            &mut sw_backend,
            cli.frame_range,
        )?;
        if cli.diff_out.is_some() && summary.frames.len() > 1 {
            return Err(RunnerError::OutWithMultipleFrames(summary.frames.len()));
        }
        if summary.frames.len() != sw_summary.frames.len() {
            return Err(RunnerError::ToleranceExceeded {
                tolerance: cli.tolerance,
                max_delta: u8::MAX,
                mismatch_pixels: summary.frames.len().abs_diff(sw_summary.frames.len()),
            });
        }

        let mut worst_max_delta = 0u8;
        let mut total_exceeding = 0usize;
        for (actual_entry, sw_entry) in summary.frames.iter().zip(sw_summary.frames.iter()) {
            let actual_rgb = pcrtc_frame_to_rgb_image(&actual_entry.frame);
            let sw_rgb = pcrtc_frame_to_rgb_image(&sw_entry.frame);
            let report = compare_rgb_images_with_limit(&actual_rgb, &sw_rgb, cli.max_mismatches)?;

            let metrics = compute_frame_rgb_diff_metrics(&actual_rgb, &sw_rgb);
            let max_delta = report.max_channel_delta();
            let bbox_str = PixelBbox::format_opt(metrics.diff_bbox);
            let gt1_bbox_suffix = match metrics.gt1_bbox {
                Some(bb) => format!(", gt1_bbox={}", PixelBbox::format_opt(Some(bb))),
                None => String::new(),
            };

            let actual_hash = actual_entry.frame.fnv1a64_rgb_hash();
            let sw_hash = sw_entry.frame.fnv1a64_rgb_hash();

            println!(
                "[{backend_label} vs sw] {} frame {} ({}x{}, field {:?}, fnv1a64=0x{actual_hash:016X}, sw_fnv1a64=0x{sw_hash:016X}): exact={}/{} ({:.4}%), pm1={}, gt1={}, bbox={bbox_str}{gt1_bbox_suffix}, max_channel_delta={max_delta}, MAE={:.4}, RMSE={:.4}",
                gs_path.display(),
                actual_entry.frame_index,
                actual_entry.frame.width,
                actual_entry.frame.height,
                actual_entry.field,
                metrics.exact,
                metrics.total_px,
                metrics.exact_pct,
                metrics.pm1,
                metrics.gt1,
                metrics.mae,
                metrics.rmse,
            );

            if let Some(diff_path) = &cli.diff_out {
                ensure_parent_dir(diff_path)?;
                write_rgb_png(&report.diff_image, &diff_path.display().to_string())?;
                println!("wrote diff {}", diff_path.display());
            }

            if max_delta > cli.tolerance {
                worst_max_delta = worst_max_delta.max(max_delta);
                total_exceeding += report.pixels_exceeding(cli.tolerance);
            }
        }

        let blend_suffix = if matches!(cli.backend, BackendArg::Vulkan) {
            if cli.vulkan_exact_blend {
                ", blend=exact"
            } else {
                ", blend=dual_src"
            }
        } else {
            ""
        };
        println!(
            "replayed {} [backend={backend_label}{blend_suffix}, diff-sw] (crc=0x{:08X}, v{}, zstd={}, transfers={}, vsyncs={}, readfifo2={} [{} QWC], regs={}, compared={})",
            gs_path.display(),
            summary.crc,
            summary.state_version,
            summary.compressed_zstd,
            summary.transfer_count,
            summary.vsync_count,
            summary.read_fifo2_count,
            summary.read_fifo2_qwc_drained,
            summary.registers_count,
            summary.frames.len()
        );
        if matches!(cli.backend, BackendArg::Vulkan) {
            println!("{}", format_vk_telemetry_line(&telem));
        }

        if worst_max_delta > cli.tolerance {
            return Err(RunnerError::ToleranceExceeded {
                tolerance: cli.tolerance,
                max_delta: worst_max_delta,
                mismatch_pixels: total_exceeding,
            });
        }
        return Ok(());
    }

    if cli.out.is_some() && summary.frames.len() > 1 {
        return Err(RunnerError::OutWithMultipleFrames(summary.frames.len()));
    }

    let stem = gs_dump_stem(gs_path);
    for entry in &summary.frames {
        let out_path = if let Some(explicit_out) = &cli.out {
            explicit_out.clone()
        } else {
            cli.out_dir
                .join(format!("{stem}_frame_{:04}.png", entry.frame_index))
        };
        ensure_parent_dir(&out_path)?;
        let out_str = out_path.display().to_string();
        let out_file = File::create(&out_path).map_err(|source| RunnerError::WriteIo {
            path: out_str.clone(),
            source,
        })?;
        let frame_hash = entry.frame.fnv1a64_rgb_hash();
        encode_pcrtc_frame_png(&entry.frame, cli.scale, BufWriter::new(out_file), &out_str)?;
        println!(
            "wrote {} ({}x{}, frame {}, field {:?}, fnv1a64=0x{frame_hash:016X})",
            out_path.display(),
            entry.frame.width,
            entry.frame.height,
            entry.frame_index,
            entry.field
        );
    }

    let blend_suffix = if matches!(cli.backend, BackendArg::Vulkan) {
        if cli.vulkan_exact_blend {
            ", blend=exact"
        } else {
            ", blend=dual_src"
        }
    } else {
        ""
    };
    println!(
        "replayed {} [backend={backend_label}{blend_suffix}] (crc=0x{:08X}, v{}, zstd={}, transfers={}, vsyncs={}, readfifo2={} [{} QWC], regs={}, exported={})",
        gs_path.display(),
        summary.crc,
        summary.state_version,
        summary.compressed_zstd,
        summary.transfer_count,
        summary.vsync_count,
        summary.read_fifo2_count,
        summary.read_fifo2_qwc_drained,
        summary.registers_count,
        summary.frames.len()
    );
    if matches!(cli.backend, BackendArg::Vulkan) {
        println!("{}", format_vk_telemetry_line(&telem));
    }
    Ok(())
}

fn format_pct_opt(opt: Option<f64>) -> String {
    match opt {
        Some(v) => format!("{v:.3}ms"),
        None => "n/a".to_string(),
    }
}

/// Extract strictly the basename of a `.gs` / `.gs.zst` path so benchmark output never leaks full
/// host directory paths (handles both `/` and `\` separators across platforms).
pub fn dump_display_filename(path: &std::path::Path) -> String {
    let raw = path.to_string_lossy();
    let base = raw
        .rsplit(['/', '\\'])
        .find(|seg| !seg.is_empty())
        .unwrap_or("<gs_dump>");
    base.to_owned()
}

fn format_series_stats(samples: Option<&[f64]>) -> (String, String, String, String) {
    let Some(vals) = samples else {
        return (
            "n/a".to_string(),
            "n/a".to_string(),
            "n/a".to_string(),
            "n/a".to_string(),
        );
    };
    if vals.is_empty() {
        return (
            "n/a".to_string(),
            "n/a".to_string(),
            "n/a".to_string(),
            "n/a".to_string(),
        );
    }
    let mut sorted = vals.to_vec();
    sorted.sort_by(|a, b| a.total_cmp(b));
    let p50 = format_pct_opt(percentile_ms(&sorted, 0.50, 1));
    let p99 = format_pct_opt(percentile_ms(&sorted, 0.99, 100));
    let p999 = format_pct_opt(percentile_ms(&sorted, 0.999, 1000));
    let max = format_pct_opt(sorted.last().copied());
    (p50, p99, p999, max)
}

fn format_bench_replay_summary_line(
    gs_path: &std::path::Path,
    backend_label: &str,
    stats: &GsBenchReplayStats,
) -> String {
    let dump_name = dump_display_filename(gs_path);
    let (ft_p50, ft_p99, ft_p999, ft_max) = format_series_stats(Some(&stats.frame_total_ms));
    let (cs_p50, cs_p99, cs_p999, cs_max) = format_series_stats(stats.cpu_submit_ms.as_deref());
    let (gt_p50, gt_p99, gt_p999, gt_max) = format_series_stats(stats.gpu_frame_ms.as_deref());
    format!(
        "BENCH-REPLAY | dump={dump_name} | backend={backend_label} | crc=0x{:08X} | zstd={} | frames={} (warmup={}, total={}) | measured_wall={:.1}ms (setup={:.1}ms, warmup_wall={:.1}ms) | frame_total: P50={ft_p50} P99={ft_p99} P99.9={ft_p999} max={ft_max} | cpu_submit: P50={cs_p50} P99={cs_p99} P99.9={cs_p999} max={cs_max} | gpu_ts: P50={gt_p50} P99={gt_p99} P99.9={gt_p999} max={gt_max}",
        stats.crc,
        stats.compressed_zstd,
        stats.measured_frames,
        stats.warmup_frames,
        stats.total_frames,
        stats.measured_wall_ms,
        stats.setup_ms,
        stats.warmup_wall_ms,
    )
}

fn resolve_bench_gs_config(cli: &Cli) -> Result<BenchGsConfig, RunnerError> {
    let profile: BenchProfile = cli.bench_profile.into();
    let base = BenchGsConfig::for_profile(profile);
    let frames = cli.frames.unwrap_or(base.frames);
    let draws_per_frame = cli.draws_per_frame.unwrap_or(base.draws_per_frame);
    let textured_fraction = cli.textured_fraction.or(base.textured_fraction);
    let feedback_draws_per_frame = cli
        .feedback_draws_per_frame
        .or(base.feedback_draws_per_frame);
    if let Some(fb) = feedback_draws_per_frame {
        if fb > draws_per_frame {
            return Err(RunnerError::InvalidBenchConfig(format!(
                "--feedback-draws-per-frame ({fb}) exceeds --draws-per-frame ({draws_per_frame})"
            )));
        }
    }
    Ok(BenchGsConfig {
        frames,
        draws_per_frame,
        seed: cli.seed,
        profile,
        textured_fraction,
        feedback_draws_per_frame,
    })
}

fn run_emit_bench_gs(cli: &Cli, out_path: &std::path::Path) -> Result<(), RunnerError> {
    let cfg = resolve_bench_gs_config(cli)?;
    let mut writer =
        create_gs_dump_file_writer(out_path).map_err(|source| RunnerError::WriteIo {
            path: out_path.display().to_string(),
            source,
        })?;
    let stats = emit_synthetic_bench_gs(&mut writer, cfg)?;
    writer.flush().map_err(|source| RunnerError::WriteIo {
        path: out_path.display().to_string(),
        source,
    })?;
    drop(writer);
    let size_bytes = fs::metadata(out_path).map(|m| m.len()).unwrap_or(0);
    let tex_str = cfg
        .textured_fraction
        .map_or_else(|| "legacy".to_owned(), |f| format!("{f:.2}"));
    let fb_str = cfg
        .feedback_draws_per_frame
        .map_or_else(|| "legacy".to_owned(), |n| n.to_string());
    println!(
        "wrote {} ({size_bytes}B, profile={}, crc=0x{:08X}, frames={}, draws_per_frame={}, tex_frac={tex_str}, c_gt80_per_frame={fb_str}, total_draws={}, qwcs={}, seed=0x{:016X})",
        out_path.display(),
        cfg.profile.as_str(),
        stats.crc,
        stats.frames,
        stats.draws_per_frame,
        stats.total_draws,
        stats.total_qwcs,
        cli.seed,
    );
    Ok(())
}

fn run_bench_replay(cli: &Cli, gs_path: &std::path::Path) -> Result<(), RunnerError> {
    if cli.bench_frames.is_some() && cli.frame_range.is_some() {
        return Err(RunnerError::ConflictingModes);
    }
    let options = if let Some(range) = cli.frame_range {
        BenchReplayOptions {
            warmup_frames: range.start,
            max_measured_frames: Some(range.end_inclusive.saturating_sub(range.start) + 1),
        }
    } else {
        BenchReplayOptions {
            warmup_frames: cli.warmup_frames,
            max_measured_frames: cli.bench_frames,
        }
    };
    let path_str = gs_path.display().to_string();
    let backend_label = match cli.backend {
        BackendArg::Sw => "sw",
        BackendArg::Vulkan => "vulkan",
    };
    let host_env = ps2_common::host_env::detect_host_env();
    let mut backend = create_backend(cli.backend, cli.gpu_index, cli.vulkan_exact_blend)?;
    let file = File::open(gs_path).map_err(|source| RunnerError::ReadFile {
        path: path_str.clone(),
        source,
    })?;
    let stats = bench_replay_gs_reader_with_options(BufReader::new(file), &mut backend, options)?;

    println!("BENCH-REPLAY-HOST | {}", host_env.format_compact_line());
    if let Some(gpu) = backend.vulkan_gpu_info() {
        let (maj, min, patch) = gpu.api_version;
        println!(
            "BENCH-REPLAY-GPU | gpu_index={} | name=\"{}\" | type={} | id=0x{:04X}:0x{:04X} | vk={maj}.{min}.{patch} | vram={}MiB | dual_src={} | pixel_interlock={} | gpu_ts={} | default={}",
            gpu.index,
            gpu.name,
            gpu.device_type,
            gpu.vendor_id,
            gpu.device_id,
            gpu.vram_mib,
            gpu.dual_src_blend,
            gpu.pixel_interlock,
            gpu.gpu_timestamps,
            gpu.selected_by_default,
        );
    }
    println!(
        "{}",
        format_bench_replay_summary_line(gs_path, backend_label, &stats)
    );

    if matches!(cli.backend, BackendArg::Vulkan) {
        let t = stats.telemetry_after;
        let w = stats.telemetry_warmup;
        let dual_src = t
            .dual_src_draws_total
            .saturating_sub(w.dual_src_draws_total);
        let one_one = t
            .one_one_blend_draws_total
            .saturating_sub(w.one_one_blend_draws_total);
        let exact_fb = t
            .exact_feedback_draws_total
            .saturating_sub(w.exact_feedback_draws_total);
        let c_gt80 = t
            .exact_feedback_reasons
            .c_gt_80
            .saturating_sub(w.exact_feedback_reasons.c_gt_80);
        let c_ad = t
            .exact_feedback_reasons
            .c_ad
            .saturating_sub(w.exact_feedback_reasons.c_ad);
        let shuffles = t
            .channel_shuffles_folded
            .saturating_sub(w.channel_shuffles_folded);
        let rt_copy = t.rt_fast_copies.saturating_sub(w.rt_fast_copies);
        let z_clear = t
            .depth_clear_fast_paths
            .saturating_sub(w.depth_clear_fast_paths);
        let z32_lossy = t
            .psmz32_lossy_readbacks
            .saturating_sub(w.psmz32_lossy_readbacks);
        let rp = t.render_passes_total.saturating_sub(w.render_passes_total);
        let cpu_rb = t.cpu_rt_readbacks.saturating_sub(w.cpu_rt_readbacks);
        let tex_rt = t
            .cpu_rb_reasons
            .tex_in_rt
            .saturating_sub(w.cpu_rb_reasons.tex_in_rt);
        let depth_tex = t
            .cpu_rb_reasons
            .depth_as_tex
            .saturating_sub(w.cpu_rb_reasons.depth_as_tex);
        let tr_fmt = t
            .tex_in_rt_reasons
            .fmt_mismatch
            .saturating_sub(w.tex_in_rt_reasons.fmt_mismatch);
        let tr_subpage = t
            .tex_in_rt_reasons
            .subpage_tbp
            .saturating_sub(w.tex_in_rt_reasons.subpage_tbp);
        let tr_diff_fbp = t
            .tex_in_rt_reasons
            .different_fbp
            .saturating_sub(w.tex_in_rt_reasons.different_fbp);
        let tr_bw = t
            .tex_in_rt_reasons
            .bw_mismatch
            .saturating_sub(w.tex_in_rt_reasons.bw_mismatch);
        let tr_dim = t
            .tex_in_rt_reasons
            .dim_exceeds_rt
            .saturating_sub(w.tex_in_rt_reasons.dim_exceeds_rt);
        let tr_partial = t
            .tex_in_rt_reasons
            .partial_owner
            .saturating_sub(w.tex_in_rt_reasons.partial_owner);
        let submits = t.vk_submits_total.saturating_sub(w.vk_submits_total);
        let sub_reasons = t.vk_submit_reasons.saturating_sub(w.vk_submit_reasons);
        let sub_ns = t.vk_queue_submit_ns.saturating_sub(w.vk_queue_submit_ns);
        let wait_ns = t.vk_fence_wait_ns.saturating_sub(w.vk_fence_wait_ns);
        let sub_hist = t.vk_submit_hist.saturating_sub(w.vk_submit_hist);
        let submits_per_f = if stats.measured_frames > 0 {
            (submits as f64) / (stats.measured_frames as f64)
        } else {
            0.0
        };
        let sub_ms_per_f = if stats.measured_frames > 0 {
            (sub_ns as f64) / ((stats.measured_frames as f64) * 1_000_000.0)
        } else {
            0.0
        };
        let wait_ms_per_f = if stats.measured_frames > 0 {
            (wait_ns as f64) / ((stats.measured_frames as f64) * 1_000_000.0)
        } else {
            0.0
        };
        let avg_sub_us = if submits > 0 {
            (sub_ns as f64) / ((submits as f64) * 1000.0)
        } else {
            0.0
        };
        let avg_wait_us = if submits > 0 {
            (wait_ns as f64) / ((submits as f64) * 1000.0)
        } else {
            0.0
        };
        let blend_mode = if cli.vulkan_exact_blend {
            "exact"
        } else {
            "dual_src"
        };
        println!(
            "BENCH-REPLAY-VK | blend={blend_mode} | measured_deltas: dual_src={dual_src} one_one={one_one} exact_feedback={exact_fb} [c_gt80={c_gt80} c_ad={c_ad}] shuffles={shuffles} rt_copy={rt_copy} z_clear={z_clear} rp={rp} cpu_rb={cpu_rb} [tex_rt={tex_rt} depth_tex={depth_tex}] tex_rt_reasons=[fmt={tr_fmt} subpage={tr_subpage} diff_fbp={tr_diff_fbp} bw={tr_bw} dim={tr_dim} partial={tr_partial}] z32_lossy={z32_lossy} | pipelines={} disk_cache_hit={} ({}B) | gpu_ts_supported={}",
            t.pipelines_compiled,
            t.pipeline_cache_loaded_from_disk,
            t.pipeline_cache_loaded_bytes,
            t.gpu_timestamps_supported,
        );
        println!(
            "BENCH-REPLAY-SUBMIT | vk_submits={submits} ({submits_per_f:.2}/f) | vkQueueSubmit={:.2}ms ({sub_ms_per_f:.3}ms/f, {avg_sub_us:.1}us/sub) | vkWaitForFences={:.2}ms ({wait_ms_per_f:.3}ms/f, {avg_wait_us:.1}us/sub) | reasons=[readback={}, feedback_copy={}, upload={}, frame_end={}, flush={}] | hist=[{}]",
            (sub_ns as f64) / 1_000_000.0,
            (wait_ns as f64) / 1_000_000.0,
            sub_reasons.readback,
            sub_reasons.feedback_copy,
            sub_reasons.upload,
            sub_reasons.frame_end,
            sub_reasons.flush,
            sub_hist.format_compact(),
        );
    }

    Ok(())
}

fn run_list_gpus() -> Result<(), RunnerError> {
    let gpus = GsBackend::enumerate_vulkan_gpus()?;
    if gpus.is_empty() {
        println!("No Vulkan 1.1 compatible graphics GPUs found.");
        return Ok(());
    }
    println!("Compatible Vulkan 1.1 GPUs ({} found):", gpus.len());
    for gpu in &gpus {
        let (maj, min, patch) = gpu.api_version;
        let def = if gpu.selected_by_default {
            " [default]"
        } else {
            ""
        };
        println!(
            "  [{idx}] {name}{def} | type={ty} | id=0x{vid:04X}:0x{did:04X} | vk={maj}.{min}.{patch} | vram={vram}MiB | dual_src={ds} | indep_blend={ib} | pixel_interlock={pi} | gpu_ts={ts}",
            idx = gpu.index,
            name = gpu.name,
            ty = gpu.device_type,
            vid = gpu.vendor_id,
            did = gpu.device_id,
            vram = gpu.vram_mib,
            ds = gpu.dual_src_blend,
            ib = gpu.independent_blend,
            pi = gpu.pixel_interlock,
            ts = gpu.gpu_timestamps,
        );
    }
    Ok(())
}

fn run_blend_sweep(cli: &Cli) -> Result<(), RunnerError> {
    if !matches!(cli.backend, BackendArg::Vulkan) {
        return Err(RunnerError::BlendSweepRequiresVulkan);
    }
    let host_env = ps2_common::host_env::detect_host_env();
    let report = run_vulkan_blend_sweep(cli.gpu_index)?;
    let (maj, min, patch) = report.gpu.api_version;
    println!("BLEND-SWEEP-HOST | {}", host_env.format_compact_line());
    println!(
        "BLEND-SWEEP-GPU | gpu_index={} | name=\"{}\" | type={} | id=0x{:04X}:0x{:04X} | vk={maj}.{min}.{patch} | vram={}MiB | dual_src={} | pixel_interlock={} | gpu_ts={}",
        report.gpu.index,
        report.gpu.name,
        report.gpu.device_type,
        report.gpu.vendor_id,
        report.gpu.device_id,
        report.gpu.vram_mib,
        report.gpu.dual_src_blend,
        report.gpu.pixel_interlock,
        report.gpu.gpu_timestamps,
    );
    let mut failed_equations = 0usize;
    for eq in &report.equations {
        let status = if eq.passed { "PASS" } else { "FAIL" };
        if !eq.passed {
            failed_equations += 1;
        }
        println!(
            "  eq(A={}, B={}, D={}) | hw_blend={:<15?} | weights={:>2} | max |hw - sw| = {} (allowed <= {}) | gt1={} | {}",
            eq.a,
            eq.b,
            eq.d,
            eq.hw_blend,
            eq.weights_tested,
            eq.max_abs_delta,
            eq.max_allowed_delta,
            eq.pixels_gt1,
            status,
        );
    }
    println!(
        "BLEND-SWEEP-SUMMARY | equations={} | cases={} | overall_max |hw - sw| = {} | total_gt1={} | dual_src_draws={} | one_one_draws={} | exact_feedback_draws={} | status={}",
        report.equations.len(),
        report.total_cases,
        report.overall_max_delta,
        report.total_pixels_gt1,
        report.dual_src_draws,
        report.one_one_draws,
        report.exact_feedback_draws,
        if report.all_passed { "PASS" } else { "FAIL" },
    );
    if !report.all_passed {
        return Err(RunnerError::BlendSweepFailed {
            failed_equations,
            overall_max_delta: report.overall_max_delta,
            total_pixels_gt1: report.total_pixels_gt1,
            exact_feedback_draws: report.exact_feedback_draws,
        });
    }
    Ok(())
}

/// Dispatch CLI execution in render, `--diff-sw`, `--emit-elf`, `--compare-png`, `--replay-gs`,
/// `--emit-bench-gs`, `--bench-replay`, `--list-gpus`, or `--blend-sweep` mode.
pub fn run_cli(cli: Cli) -> Result<(), RunnerError> {
    let primary_modes = usize::from(cli.emit_elf)
        + usize::from(cli.compare_png.is_some())
        + usize::from(cli.replay_gs.is_some())
        + usize::from(cli.emit_bench_gs.is_some())
        + usize::from(cli.bench_replay.is_some())
        + usize::from(cli.list_gpus)
        + usize::from(cli.blend_sweep);
    let diff_conflict = cli.diff_sw
        && (cli.emit_elf
            || cli.compare_png.is_some()
            || cli.emit_bench_gs.is_some()
            || cli.bench_replay.is_some()
            || cli.list_gpus
            || cli.blend_sweep);
    let standalone_mode = cli.replay_gs.is_some()
        || cli.emit_bench_gs.is_some()
        || cli.bench_replay.is_some()
        || cli.list_gpus
        || cli.blend_sweep;
    if cli.vulkan_exact_blend && !matches!(cli.backend, BackendArg::Vulkan) {
        return Err(RunnerError::VulkanExactBlendRequiresVulkan);
    }
    let exact_blend_conflict = cli.vulkan_exact_blend
        && (cli.list_gpus
            || cli.blend_sweep
            || cli.emit_elf
            || cli.emit_bench_gs.is_some()
            || cli.compare_png.is_some());
    if primary_modes > 1
        || diff_conflict
        || exact_blend_conflict
        || (standalone_mode && !cli.inputs.is_empty())
        || (cli.list_gpus && cli.gpu_index.is_some())
    {
        return Err(RunnerError::ConflictingModes);
    }
    if cli.list_gpus {
        run_list_gpus()
    } else if cli.blend_sweep {
        run_blend_sweep(&cli)
    } else if let Some(out_path) = &cli.emit_bench_gs {
        run_emit_bench_gs(&cli, out_path)
    } else if let Some(gs_path) = &cli.bench_replay {
        run_bench_replay(&cli, gs_path)
    } else if let Some(gs_path) = &cli.replay_gs {
        run_replay_gs(&cli, gs_path)
    } else if cli.emit_elf {
        run_emit_elf(&cli)
    } else if let Some(ref_path) = &cli.compare_png {
        run_compare_png(&cli, ref_path)
    } else if cli.diff_sw {
        run_diff_sw(&cli)
    } else {
        run_render_pngs(&cli)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    fn decode_png_bytes(data: &[u8]) -> (png::OutputInfo, Vec<u8>) {
        let decoder = png::Decoder::new(Cursor::new(data));
        let mut reader = decoder.read_info().expect("valid png header");
        let mut buf = vec![0; reader.output_buffer_size()];
        let info = reader.next_frame(&mut buf).expect("valid png frame");
        buf.truncate(info.buffer_size());
        (info, buf)
    }

    #[test]
    fn parse_dump_rect_accepts_named_and_numeric_formats() {
        let r = DumpRect::from_str("2,5,PSMCT32,320,240").expect("valid rect");
        assert_eq!(
            r,
            DumpRect {
                bp_blocks: 64,
                bw: 5,
                format: PixelFormat::Psmct32,
                width: 320,
                height: 240,
            }
        );

        let r16 = DumpRect::from_str("0x1,1,0x02,16,8").expect("hex rect");
        assert_eq!(r16.bp_blocks, 32);
        assert_eq!(r16.format, PixelFormat::Psmct16);

        assert!(DumpRect::from_str("0,1,PSMCT32,0,10").is_err());
        assert!(DumpRect::from_str("bad").is_err());
    }

    #[test]
    fn encode_framebuffer_png_roundtrips_32_24_and_16bit_pixels() {
        let script = "\
            surface 0 1 PSMCT32 4 4
            reg PRMODECONT 1
            reg FRAME_1 0x00000000_00010000
            reg SCISSOR_1 0x00030000_00030000
            reg TEST_1 0x00030000
            reg PRIM 6
            reg XYZ2 0x00000000_00000000
            reg RGBAQ 0x3F800000_801122FF
            reg XYZ2 0x00000000_00200020
        ";
        let mut gs = GsState::new();
        let hint = execute_gsp_script(&mut gs, script)
            .expect("gsp")
            .expect("surface");
        let rect: DumpRect = hint.into();

        let mut rgb_png = Vec::new();
        encode_framebuffer_png(&gs, rect, false, 1, &mut rgb_png, "test_rgb").expect("encode rgb");
        let (info, rgb_pixels) = decode_png_bytes(&rgb_png);
        assert_eq!(info.width, 4);
        assert_eq!(info.height, 4);
        assert_eq!(info.color_type, png::ColorType::Rgb);
        assert_eq!(&rgb_pixels[0..3], &[0xFF, 0x22, 0x11]);
        assert_eq!(&rgb_pixels[5 * 3..5 * 3 + 3], &[0xFF, 0x22, 0x11]);
        assert_eq!(
            &rgb_pixels[(4 * 2 + 2) * 3..(4 * 2 + 2) * 3 + 3],
            &[0x00, 0x00, 0x00]
        );

        let mut rgba_png = Vec::new();
        encode_framebuffer_png(&gs, rect, true, 1, &mut rgba_png, "test_rgba")
            .expect("encode rgba");
        let (info_a, rgba_pixels) = decode_png_bytes(&rgba_png);
        assert_eq!(info_a.color_type, png::ColorType::Rgba);
        assert_eq!(&rgba_pixels[0..4], &[0xFF, 0x22, 0x11, 0x80]);

        let mut gs16 = GsState::new();
        gs16.vram
            .write_page_pixel_raw(PixelFormat::Psmct16, 0, 1, 0, 0, 0x801F);
        let rect16 = DumpRect {
            bp_blocks: 0,
            bw: 1,
            format: PixelFormat::Psmct16,
            width: 2,
            height: 2,
        };
        let mut png16 = Vec::new();
        encode_framebuffer_png(&gs16, rect16, true, 1, &mut png16, "test_16").expect("encode 16");
        let (_, pixels16) = decode_png_bytes(&png16);
        assert_eq!(&pixels16[0..4], &[0xFF, 0x00, 0x00, 0xFF]);
    }

    #[test]
    fn nearest_neighbor_scale_replicates_pixels_and_rejects_zero() {
        let mut gs = GsState::new();
        gs.vram
            .write_page_pixel_raw(PixelFormat::Psmct32, 0, 1, 0, 0, 0x4433_2211);
        gs.vram
            .write_page_pixel_raw(PixelFormat::Psmct32, 0, 1, 1, 0, 0x8877_6655);
        gs.vram
            .write_page_pixel_raw(PixelFormat::Psmct32, 0, 1, 0, 1, 0xCCBB_AA99);
        gs.vram
            .write_page_pixel_raw(PixelFormat::Psmct32, 0, 1, 1, 1, 0x00FF_EEDD);

        let rect = DumpRect {
            bp_blocks: 0,
            bw: 1,
            format: PixelFormat::Psmct32,
            width: 2,
            height: 2,
        };
        let mut png_scaled = Vec::new();
        encode_framebuffer_png(&gs, rect, true, 3, &mut png_scaled, "test_scale3")
            .expect("encode 3x");
        let (info, px) = decode_png_bytes(&png_scaled);
        assert_eq!(info.width, 6);
        assert_eq!(info.height, 6);
        assert_eq!(info.color_type, png::ColorType::Rgba);

        for sy in 0..6u32 {
            for sx in 0..6u32 {
                let expected = match (sx / 3, sy / 3) {
                    (0, 0) => [0x11, 0x22, 0x33, 0x44],
                    (1, 0) => [0x55, 0x66, 0x77, 0x88],
                    (0, 1) => [0x99, 0xAA, 0xBB, 0xCC],
                    (1, 1) => [0xDD, 0xEE, 0xFF, 0x00],
                    _ => unreachable!(),
                };
                let idx = ((sy * 6 + sx) * 4) as usize;
                assert_eq!(&px[idx..idx + 4], &expected, "pixel ({sx}, {sy})");
            }
        }

        let mut png_zero = Vec::new();
        assert!(matches!(
            encode_framebuffer_png(&gs, rect, false, 0, &mut png_zero, "test_zero"),
            Err(RunnerError::InvalidScale(0))
        ));
        assert!(Cli::try_parse_from(["ps2-gs-runner", "--scale", "0", "dummy.gsp"]).is_err());
        let parsed = Cli::try_parse_from([
            "ps2-gs-runner",
            "--emit-elf",
            "-o",
            "local/pcsx2/04.elf",
            "dummy.gsp",
        ])
        .expect("emit-elf cli");
        assert!(parsed.emit_elf);
        assert_eq!(parsed.out, Some(PathBuf::from("local/pcsx2/04.elf")));
        assert_eq!(parsed.max_mismatches, DEFAULT_MAX_MISMATCHES);

        let parsed_cmp = Cli::try_parse_from([
            "ps2-gs-runner",
            "--compare-png",
            "ref.png",
            "--max-mismatches",
            "64",
            "dummy.gsp",
        ])
        .expect("compare-png max-mismatches cli");
        assert_eq!(parsed_cmp.max_mismatches, 64);

        let parsed_gs = Cli::try_parse_from([
            "ps2-gs-runner",
            "--replay-gs",
            "local/sample.gs.zst",
            "--frame-range",
            "0-2",
            "--out-dir",
            "local/frames",
        ])
        .expect("replay-gs cli");
        assert_eq!(
            parsed_gs.replay_gs,
            Some(PathBuf::from("local/sample.gs.zst"))
        );
        assert_eq!(
            parsed_gs.frame_range,
            Some(FrameRange {
                start: 0,
                end_inclusive: 2,
            })
        );
        assert!(parsed_gs.inputs.is_empty());

        let parsed_emit = Cli::try_parse_from([
            "ps2-gs-runner",
            "--emit-bench-gs",
            "local/bench.gs.zst",
            "--frames",
            "120",
            "--draws-per-frame",
            "512",
            "--seed",
            "0xDEAD_BEEF",
        ])
        .expect("emit-bench-gs cli");
        assert_eq!(
            parsed_emit.emit_bench_gs,
            Some(PathBuf::from("local/bench.gs.zst"))
        );
        assert_eq!(parsed_emit.frames, Some(120));
        assert_eq!(parsed_emit.draws_per_frame, Some(512));
        assert_eq!(parsed_emit.seed, 0xDEAD_BEEF);

        let parsed_bench = Cli::try_parse_from([
            "ps2-gs-runner",
            "--bench-replay",
            "local/bench.gs.zst",
            "--backend",
            "vulkan",
            "--gpu-index",
            "1",
            "--warmup-frames",
            "16",
        ])
        .expect("bench-replay cli with gpu-index");
        assert_eq!(
            parsed_bench.bench_replay,
            Some(PathBuf::from("local/bench.gs.zst"))
        );
        assert_eq!(parsed_bench.backend, BackendArg::Vulkan);
        assert_eq!(parsed_bench.gpu_index, Some(1));
        assert_eq!(parsed_bench.warmup_frames, 16);

        let parsed_list = Cli::try_parse_from(["ps2-gs-runner", "--list-gpus"])
            .expect("--list-gpus should parse without inputs");
        assert!(parsed_list.list_gpus);
        assert!(parsed_list.inputs.is_empty());

        let parsed_sweep = Cli::try_parse_from([
            "ps2-gs-runner",
            "--blend-sweep",
            "--backend",
            "vulkan",
            "--gpu-index",
            "0",
        ])
        .expect("--blend-sweep --backend vulkan --gpu-index 0 should parse");
        assert!(parsed_sweep.blend_sweep);
        assert_eq!(parsed_sweep.backend, BackendArg::Vulkan);
        assert_eq!(parsed_sweep.gpu_index, Some(0));

        // Validation guards: --blend-sweep & --gpu-index require --backend vulkan; modes conflict.
        let sw_sweep = Cli::try_parse_from(["ps2-gs-runner", "--blend-sweep"])
            .expect("default sw --blend-sweep parses");
        assert!(matches!(
            run_cli(sw_sweep),
            Err(RunnerError::BlendSweepRequiresVulkan)
        ));
        let sw_gpu_idx = Cli::try_parse_from(["ps2-gs-runner", "--gpu-index", "0", "dummy.gsp"])
            .expect("sw --gpu-index parses");
        assert!(matches!(
            run_cli(sw_gpu_idx),
            Err(RunnerError::GpuIndexRequiresVulkan)
        ));
        let conflict = Cli::try_parse_from(["ps2-gs-runner", "--list-gpus", "--blend-sweep"])
            .expect("conflicting modes parse");
        assert!(matches!(
            run_cli(conflict),
            Err(RunnerError::ConflictingModes)
        ));

        // --vulkan-exact-blend parsing and validation guards.
        let parsed_exact_replay = Cli::try_parse_from([
            "ps2-gs-runner",
            "--replay-gs",
            "local/sample.gs.zst",
            "--backend",
            "vulkan",
            "--vulkan-exact-blend",
            "--diff-sw",
        ])
        .expect("--replay-gs --backend vulkan --vulkan-exact-blend parses");
        assert!(parsed_exact_replay.vulkan_exact_blend);
        assert_eq!(parsed_exact_replay.backend, BackendArg::Vulkan);
        assert!(parsed_exact_replay.diff_sw);

        let parsed_exact_bench = Cli::try_parse_from([
            "ps2-gs-runner",
            "--bench-replay",
            "local/sample.gs.zst",
            "--backend",
            "vulkan",
            "--vulkan-exact-blend",
        ])
        .expect("--bench-replay --backend vulkan --vulkan-exact-blend parses");
        assert!(parsed_exact_bench.vulkan_exact_blend);

        let sw_exact_render =
            Cli::try_parse_from(["ps2-gs-runner", "--vulkan-exact-blend", "dummy.gsp"])
                .expect("sw --vulkan-exact-blend parses");
        assert!(matches!(
            run_cli(sw_exact_render),
            Err(RunnerError::VulkanExactBlendRequiresVulkan)
        ));
        let sw_exact_replay = Cli::try_parse_from([
            "ps2-gs-runner",
            "--replay-gs",
            "local/sample.gs.zst",
            "--vulkan-exact-blend",
        ])
        .expect("sw replay --vulkan-exact-blend parses");
        assert!(matches!(
            run_cli(sw_exact_replay),
            Err(RunnerError::VulkanExactBlendRequiresVulkan)
        ));
        let exact_conflict = Cli::try_parse_from([
            "ps2-gs-runner",
            "--backend",
            "vulkan",
            "--vulkan-exact-blend",
            "--blend-sweep",
        ])
        .expect("vk blend-sweep --vulkan-exact-blend parses");
        assert!(matches!(
            run_cli(exact_conflict),
            Err(RunnerError::ConflictingModes)
        ));
    }

    #[test]
    fn frame_rgb_diff_metrics_tracks_exact_pm1_gt1_and_bboxes() {
        let base = RgbImage {
            width: 4,
            height: 3,
            pixels: vec![[10, 20, 30]; 12],
        };
        let mut actual = base.clone();
        // Exact match has no bbox.
        let m_eq = compute_frame_rgb_diff_metrics(&actual, &base);
        assert_eq!(m_eq.exact, 12);
        assert_eq!(m_eq.pm1, 0);
        assert_eq!(m_eq.gt1, 0);
        assert_eq!(m_eq.diff_bbox, None);
        assert_eq!(m_eq.gt1_bbox, None);
        assert_eq!(PixelBbox::format_opt(m_eq.diff_bbox), "none");

        // Pixel (1, 0): pm1 diff (+1 on R); pixel (3, 2): gt1 diff (+5 on B); pixel (2, 1): gt1 diff (-3 on G).
        actual.pixels[1] = [11, 20, 30];
        actual.pixels[4 + 2] = [10, 17, 30];
        actual.pixels[2 * 4 + 3] = [10, 20, 35];
        let m = compute_frame_rgb_diff_metrics(&actual, &base);
        assert_eq!(m.total_px, 12);
        assert_eq!(m.exact, 9);
        assert_eq!(m.pm1, 1);
        assert_eq!(m.gt1, 2);
        assert_eq!(
            m.diff_bbox,
            Some(PixelBbox {
                x0: 1,
                y0: 0,
                x1: 3,
                y1: 2,
            })
        );
        assert_eq!(
            m.gt1_bbox,
            Some(PixelBbox {
                x0: 2,
                y0: 1,
                x1: 3,
                y1: 2,
            })
        );
        assert_eq!(PixelBbox::format_opt(m.diff_bbox), "(1,0)..=(3,2)");
    }

    #[test]
    fn format_vk_telemetry_line_includes_tex_rt_reasons_breakdown() {
        let t = ps2_gs::GsBackendTelemetry {
            cpu_rt_readbacks: 21,
            cpu_rb_reasons: ps2_gs::CpuReadbackBreakdown {
                tex_in_rt: 21,
                ..Default::default()
            },
            tex_in_rt_reasons: ps2_gs::TexInRtBreakdown {
                fmt_mismatch: 1,
                subpage_tbp: 2,
                different_fbp: 3,
                bw_mismatch: 4,
                dim_exceeds_rt: 5,
                partial_owner: 6,
            },
            ..Default::default()
        };
        let line = format_vk_telemetry_line(&t);
        assert!(
            line.contains("tex_rt_reasons=[fmt=1, subpage=2, diff_fbp=3, bw=4, dim=5, partial=6]"),
            "unexpected telemetry line: {line}"
        );
    }

    #[test]
    fn bench_replay_summary_line_strips_host_paths_and_reports_frame_total() {
        assert_eq!(
            dump_display_filename(std::path::Path::new(
                r"C:\Users\SecretUser\Documents\local\p4_win_3d.gs.zst"
            )),
            "p4_win_3d.gs.zst"
        );
        assert_eq!(
            dump_display_filename(std::path::Path::new(
                "/home/alice/emulator/local/bench_synth.gs.zst"
            )),
            "bench_synth.gs.zst"
        );
        let stats = GsBenchReplayStats {
            crc: 0xB3C4_002B,
            compressed_zstd: true,
            total_frames: 26,
            warmup_frames: 16,
            measured_frames: 10,
            frame_total_ms: vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0],
            cpu_submit_ms: Some(vec![0.5; 10]),
            gpu_frame_ms: Some(vec![0.25; 10]),
            measured_wall_ms: 55.0,
            setup_ms: 12.3,
            warmup_wall_ms: 40.0,
            telemetry_after: ps2_gs::GsBackendTelemetry::default(),
            telemetry_warmup: ps2_gs::GsBackendTelemetry::default(),
        };
        let line = format_bench_replay_summary_line(
            std::path::Path::new(r"C:\Users\SecretUser\local\p4_win_feedback.gs.zst"),
            "vulkan",
            &stats,
        );
        assert!(line.contains("dump=p4_win_feedback.gs.zst"), "line={line}");
        assert!(
            !line.contains("SecretUser") && !line.contains("C:\\") && !line.contains("local\\"),
            "benchmark output must never leak host directory paths: {line}"
        );
        assert!(line.contains("measured_wall=55.0ms"), "line={line}");
        assert!(
            line.contains("frame_total: P50=5.000ms P99=n/a P99.9=n/a max=10.000ms"),
            "line={line}"
        );
        assert!(
            line.contains("cpu_submit: P50=0.500ms P99=n/a P99.9=n/a max=0.500ms"),
            "line={line}"
        );
        assert!(
            line.contains("gpu_ts: P50=0.250ms P99=n/a P99.9=n/a max=0.250ms"),
            "line={line}"
        );
    }

    #[test]
    fn bench_profile_cli_parsing_and_validation() {
        let w3 = Cli::try_parse_from([
            "ps2-gs-runner",
            "--emit-bench-gs",
            "local/bench_w3_synth.gs.zst",
            "--bench-profile",
            "w3-approx",
        ])
        .expect("w3-approx parses");
        let w3_cfg = resolve_bench_gs_config(&w3).expect("w3 config resolves");
        assert_eq!(w3_cfg.profile, BenchProfile::W3Approx);
        assert_eq!(w3_cfg.draws_per_frame, 12_000);
        assert_eq!(w3_cfg.feedback_draws_per_frame, Some(0));
        assert_eq!(w3_cfg.textured_fraction, Some(0.75));

        let w4 = Cli::try_parse_from([
            "ps2-gs-runner",
            "--emit-bench-gs",
            "local/bench_w4_synth.gs.zst",
            "--bench-profile",
            "w4-approx",
        ])
        .expect("w4-approx parses");
        let w4_cfg = resolve_bench_gs_config(&w4).expect("w4 config resolves");
        assert_eq!(w4_cfg.profile, BenchProfile::W4Approx);
        assert_eq!(w4_cfg.draws_per_frame, 8_000);
        assert_eq!(w4_cfg.feedback_draws_per_frame, Some(3_000));
        assert_eq!(w4_cfg.textured_fraction, Some(0.60));

        // Reject out-of-range textured-fraction and feedback > draws.
        assert!(Cli::try_parse_from([
            "ps2-gs-runner",
            "--emit-bench-gs",
            "local/bad.gs",
            "--textured-fraction",
            "1.5",
        ])
        .is_err());
        assert!(Cli::try_parse_from([
            "ps2-gs-runner",
            "--emit-bench-gs",
            "local/bad.gs",
            "--textured-fraction",
            "NaN",
        ])
        .is_err());
        let bad_fb = Cli::try_parse_from([
            "ps2-gs-runner",
            "--emit-bench-gs",
            "local/bad.gs",
            "--draws-per-frame",
            "100",
            "--feedback-draws-per-frame",
            "200",
        ])
        .expect("parses before cross-field check");
        assert!(matches!(
            resolve_bench_gs_config(&bad_fb),
            Err(RunnerError::InvalidBenchConfig(_))
        ));
    }
}

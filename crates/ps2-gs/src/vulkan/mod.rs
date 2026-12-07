//! Headless Vulkan 1.1 (`ash`) hardware GS backend (Phase 4 Steps 1–3: core geometry,
//! epoch-tagged `8 KiB` page `GsTextureCache`, full PS2 fragment pipeline with Dual-Source
//! Blending & bbox-tracked Destination-Feedback, GPU Shader-Folded Channel Shuffles, and
//! Vulkan `PCRTC` scanout).
//!
//! All `unsafe` Vulkan FFI calls in `ps2-gs` are strictly confined inside `crates/ps2-gs/src/vulkan/`.

pub mod caps;
mod context;
mod pipeline;
pub mod pipeline_cache_disk;
pub mod shaders;
pub mod shuffle;
mod target;
pub mod tex_cache;

use std::path::PathBuf;

use ash::vk;
use gpu_allocator::MemoryLocation;
use ps2_common::Reg128;
use rustc_hash::FxHashMap;
use thiserror::Error;

use crate::backend::{
    readout_vram_surface_rgba8, BlendSweepEquationResult, BlendSweepReport, CpuReadbackReason,
    GsBackendTelemetry, TexInRtReason, VkSubmitReason, VulkanGpuInfo,
};
use crate::fragment::{apply_alpha_blend, apply_dither_and_colclamp};
use crate::geometry::{
    bbox_union, bboxes_overlap, classify_alpha_blend, z_to_ndc, BlendAccuracy, ChannelShuffleMode,
    GsGeometryAssembler, KickOptions, ShuffleDrawState, MAX_RENDER_TARGET_DIM,
};
use crate::pcrtc::{self, PcrtFrame, VsyncField};
use crate::raster::{expand_rgb5551_to_rgba32, pack_rgba32_to_rgb5551};
use crate::regs::{gs_reg, AlphaReg, DimxReg, DispFbReg, GsRegs, PrimReg, PrimitiveType, TexAReg};
use crate::texture::{mip_level_info, ClutCache};
use crate::transfer::{TransferMode, TransferState};
use crate::vram::{
    compute_page_mask, GsVram, PageMask, PixelFormat, BLOCKS_PER_PAGE, PAGE_BYTES, VRAM_PAGES,
    VRAM_SIZE_BYTES,
};

pub use caps::VulkanCaps;
use context::VulkanContext;
use pipeline::{GsPushConstants, PipelineCache};
use shuffle::{detect_channel_shuffle, ClutTexturePool};
use target::{
    cmd_image_barrier, color_subresource_layers, depth_subresource_layers, ColorTarget,
    DepthTarget, GpuBuffer,
};
use tex_cache::{
    compute_clut_page_mask, encode_texa_key, ResolvedPalette, RtCopyRect, RtCopySpec,
    DESC_VIEW_SLOTS, MAX_MIP_LEVELS, MAX_STAGING_UPLOAD_BYTES,
};
pub use tex_cache::{GsTextureCache, TexCacheKey, TexCacheStats, VramPageTable};

/// Explicit upper bound on cached color/depth offscreen targets.
const MAX_OFFSCREEN_TARGETS: usize = 64;
/// Upper bound on evicted Source Pool textures held until the open command buffer submits.
const MAX_DEFERRED_TEX_DESTROYS: usize = 64;
/// Upper bound on evicted CLUT textures held until the open command buffer submits.
const MAX_DEFERRED_CLUT_DESTROYS: usize = 16;
/// Exact `D32_SFLOAT` NDC value of `0x00FF_FFFF` (`2^24 - 1`), the maximum `PSMZ24` depth value.
const MAX_24BIT_Z_NDC: f32 = (0x00FF_FFFFu32 as f64 / 4_294_967_296.0) as f32;

#[inline]
const fn align_up_u64(val: u64, align: u64) -> u64 {
    debug_assert!(align.is_power_of_two());
    (val + (align - 1)) & !(align - 1)
}

/// Cold diagnostic metadata captured only when `profile_timing` is enabled and
/// `tracing` `DEBUG` is active for target `ps2_gs::tex_rt`.
#[derive(Copy, Clone, Debug)]
struct TexRtDiagInfo {
    tex_fmt: PixelFormat,
    tbp: u32,
    tbw: u32,
    dst_fbp: u32,
    prim_type: crate::regs::PrimitiveType,
    fst: bool,
    active_mxl: u8,
    lvl: u8,
    bilinear: bool,
    mip_w: u32,
    mip_h: u32,
    wms: u8,
    wmt: u8,
    minu: u16,
    maxu: u16,
    minv: u16,
    maxv: u16,
    uv_bounds: Option<((i32, i32), (i32, i32))>,
    level_mask: PageMask,
}

/// Errors produced by the Vulkan 1.1 hardware GS backend.
#[derive(Debug, Error)]
pub enum VulkanGsError {
    #[error("failed to load Vulkan runtime library: {0}")]
    Loader(String),
    #[error("Vulkan loader API version 0x{0:08X} is older than required Vulkan 1.1")]
    UnsupportedVulkanVersion(u32),
    #[error("no Vulkan 1.1 graphics physical device available")]
    NoSuitableDevice,
    #[error("invalid Vulkan GPU index {requested} ({available} compatible device(s) available)")]
    InvalidGpuIndex { requested: usize, available: usize },
    #[error("Vulkan call `{0}` failed: {1:?}")]
    VkCall(&'static str, vk::Result),
    #[error("GPU memory allocation failed: {0}")]
    Allocation(String),
    #[error("WGSL/SPIR-V shader compilation failed: {0}")]
    ShaderCompile(String),
    #[error("unsupported surface format for Vulkan readback: {0:?}")]
    UnsupportedFormat(PixelFormat),
}

/// Headless Vulkan 1.1 hardware Graphics Synthesizer backend.
pub struct VulkanGsBackend {
    ctx: VulkanContext,
    pipelines: PipelineCache,
    tex_cache: GsTextureCache,
    clut_pool: ClutTexturePool,
    page_table: VramPageTable,
    regs: GsRegs,
    clut: ClutCache,
    clut_epoch: u64,
    cached_palette: Option<((u64, u64, bool, u64), ResolvedPalette)>,
    blend_accuracy: BlendAccuracy,
    assembler: GsGeometryAssembler,
    color_targets: FxHashMap<u32, ColorTarget>,
    depth_targets: FxHashMap<u32, DepthTarget>,
    framebuffers: FxHashMap<(u64, u64, u32, u32), vk::Framebuffer>,
    vertex_buf: Option<GpuBuffer>,
    vertex_buf_cursor: u64,
    readback_buf: Option<GpuBuffer>,
    rt_upload_buf: Option<GpuBuffer>,
    rt_upload_cursor: u64,
    /// Authoritative CPU-side 4 MiB swizzled eDRAM mirror kept coherent via `page_table`.
    edram: GsVram,
    transfer: TransferState,
    /// Coarse `HOST_TO_LOCAL` (`TRXDIR=0`) dirty region finalized on completion or next use.
    pending_host_to_local: Option<(PageMask, PixelFormat)>,
    batch_read_pages: PageMask,
    batch_write_pages: PageMask,
    batch_color_write_pages: PageMask,
    batch_depth_write_pages: PageMask,
    /// Incremented after each recorded phase inside the open command buffer.
    phase_id: u64,
    /// Incremented only after `vkWaitForFences` completes on the open command buffer.
    submit_epoch: u64,
    open_cmd_had_draws: bool,
    open_cmd_had_feedback_copy: bool,
    texflush_count: u64,
    pipeline_cache_path: Option<PathBuf>,
    exact_feedback_draws_cur_frame: u64,
    exact_feedback_draws_last_frame: u64,
    exact_feedback_draws_max_frame: u64,
    depth_clear_fast_paths: u64,
    psmz32_lossy_readbacks: u64,
    frames_counted: u64,
    profile_timing: bool,
    in_timed_gpu_op: bool,
    gpu_work_ns: u64,
}

// Compile-time guarantee that `VulkanGsBackend` can move into Thread 3 (`MTGS`).
const _: fn() = || {
    fn assert_send<T: Send>() {}
    assert_send::<VulkanGsBackend>();
};

impl VulkanGsBackend {
    /// Enumerate all Vulkan 1.1 compatible graphics GPUs in stable index order without creating a
    /// logical device.
    pub fn enumerate_gpus() -> Result<Vec<VulkanGpuInfo>, VulkanGsError> {
        VulkanContext::enumerate_gpus()
    }

    /// Initialize a headless Vulkan 1.1 context with default [`BlendAccuracy::DualSrcFast`].
    pub fn new() -> Result<Self, VulkanGsError> {
        Self::new_with_gpu_index(BlendAccuracy::DualSrcFast, None)
    }

    /// Initialize a headless Vulkan 1.1 context with an explicit [`BlendAccuracy`] mode and
    /// default OS `VkPipelineCache` disk persistence path.
    pub fn new_with_accuracy(blend_accuracy: BlendAccuracy) -> Result<Self, VulkanGsError> {
        Self::new_with_gpu_index(blend_accuracy, None)
    }

    /// Initialize a headless Vulkan 1.1 context with an explicit [`BlendAccuracy`] mode, default
    /// OS `VkPipelineCache` disk persistence path, and optional `gpu_index` override (`None` keeps
    /// discrete-first selection).
    pub fn new_with_gpu_index(
        blend_accuracy: BlendAccuracy,
        gpu_index: Option<usize>,
    ) -> Result<Self, VulkanGsError> {
        Self::new_with_options(
            blend_accuracy,
            pipeline_cache_disk::default_pipeline_cache_path(),
            gpu_index,
        )
    }

    /// Initialize a headless Vulkan 1.1 context with an explicit [`BlendAccuracy`] mode and
    /// optional on-disk `VkPipelineCache` path (`None` disables disk persistence).
    pub fn new_with_cache_path(
        blend_accuracy: BlendAccuracy,
        pipeline_cache_path: Option<PathBuf>,
    ) -> Result<Self, VulkanGsError> {
        Self::new_with_options(blend_accuracy, pipeline_cache_path, None)
    }

    /// Initialize a headless Vulkan 1.1 context with explicit [`BlendAccuracy`], optional disk
    /// `VkPipelineCache` path, and optional compatible-device `gpu_index` override.
    pub fn new_with_options(
        blend_accuracy: BlendAccuracy,
        pipeline_cache_path: Option<PathBuf>,
        gpu_index: Option<usize>,
    ) -> Result<Self, VulkanGsError> {
        let mut ctx = VulkanContext::new_with_gpu_index(gpu_index)?;
        let pipelines = PipelineCache::new(&ctx.device, &ctx.caps, pipeline_cache_path.as_deref())?;
        let tex_cache = match GsTextureCache::new(&mut ctx) {
            Ok(tc) => tc,
            Err(err) => {
                let mut p = pipelines;
                p.destroy(&ctx.device);
                return Err(err);
            }
        };
        Ok(Self {
            ctx,
            pipelines,
            tex_cache,
            clut_pool: ClutTexturePool::new(),
            page_table: VramPageTable::new(),
            regs: GsRegs::new(),
            clut: ClutCache::new(),
            clut_epoch: 1,
            cached_palette: None,
            blend_accuracy,
            assembler: GsGeometryAssembler::new(),
            color_targets: FxHashMap::default(),
            depth_targets: FxHashMap::default(),
            framebuffers: FxHashMap::default(),
            vertex_buf: None,
            vertex_buf_cursor: 0,
            readback_buf: None,
            rt_upload_buf: None,
            rt_upload_cursor: 0,
            edram: GsVram::new(),
            transfer: TransferState::new(),
            pending_host_to_local: None,
            batch_read_pages: PageMask::EMPTY,
            batch_write_pages: PageMask::EMPTY,
            batch_color_write_pages: PageMask::EMPTY,
            batch_depth_write_pages: PageMask::EMPTY,
            phase_id: 1,
            submit_epoch: 1,
            open_cmd_had_draws: false,
            open_cmd_had_feedback_copy: false,
            texflush_count: 0,
            pipeline_cache_path,
            exact_feedback_draws_cur_frame: 0,
            exact_feedback_draws_last_frame: 0,
            exact_feedback_draws_max_frame: 0,
            depth_clear_fast_paths: 0,
            psmz32_lossy_readbacks: 0,
            frames_counted: 0,
            profile_timing: false,
            in_timed_gpu_op: false,
            gpu_work_ns: 0,
        })
    }

    /// Enable or disable opt-in coarse GPU submission/readback wall-time + hardware GPU timestamp profiling.
    #[inline]
    pub fn set_profile_timing(&mut self, enable: bool) {
        self.profile_timing = enable;
        self.ctx.set_profile_gpu_timestamps(enable);
    }

    #[inline]
    pub fn blend_accuracy(&self) -> BlendAccuracy {
        self.blend_accuracy
    }

    #[inline]
    pub fn set_blend_accuracy(&mut self, accuracy: BlendAccuracy) {
        self.blend_accuracy = accuracy;
    }

    #[inline]
    pub fn caps(&self) -> &VulkanCaps {
        &self.ctx.caps
    }

    /// Return backend-agnostic metadata for the active physical device.
    pub fn gpu_info(&self) -> VulkanGpuInfo {
        self.ctx
            .caps
            .to_gpu_info(self.ctx.gpu_index, self.ctx.selected_by_default)
    }

    /// Run the standalone SW-oracle GPU alpha-blend sweep across all statically safe PS2 blend
    /// equations (`DualSrcFast` path, 256×256 full `(Cd, Cs)` grid per weight) on the selected
    /// Vulkan GPU (`gpu_index = None` keeps discrete-first selection).
    pub fn run_blend_sweep(gpu_index: Option<usize>) -> Result<BlendSweepReport, VulkanGsError> {
        let mut vk = Self::new_with_options(BlendAccuracy::DualSrcFast, None, gpu_index)?;
        let gpu = vk.gpu_info();
        let dual_src_cap = vk.caps().dual_src_blend;

        // Upload two 256x256 PSMCT32 textures ONCE:
        // - bg_tex (TBP=0x800, TBW=4): pixel (x, y) = RGBA(x, x, x, 0x40) -> sets Cd = x
        // - fg_tex (TBP=0xC00, TBW=4): pixel (x, y) = RGBA(y, y, y, 0x40) -> sets Cs = y
        let upload_ramp = |vk: &mut VulkanGsBackend, dbp: u32, horizontal: bool| {
            vk.write_internal_reg(gs_reg::BITBLTBUF, (u64::from(dbp) << 32) | (4u64 << 48));
            vk.write_internal_reg(gs_reg::TRXPOS, 0);
            vk.write_internal_reg(gs_reg::TRXREG, (256u64 << 32) | 256u64);
            vk.write_internal_reg(gs_reg::TRXDIR, 0);
            for y in 0..256u32 {
                for x in (0..256u32).step_by(2) {
                    let v0 = if horizontal { x } else { y };
                    let v1 = if horizontal { x + 1 } else { y };
                    let p0 = 0x4000_0000 | (v0 << 16) | (v0 << 8) | v0;
                    let p1 = 0x4000_0000 | (v1 << 16) | (v1 << 8) | v1;
                    vk.write_internal_reg(gs_reg::HWREG, (u64::from(p1) << 32) | u64::from(p0));
                }
            }
        };
        upload_ramp(&mut vk, 0x800, true);
        upload_ramp(&mut vk, 0xC00, false);

        vk.write_internal_reg(gs_reg::PRMODECONT, 1);
        vk.write_internal_reg(gs_reg::FRAME_1, 0x0000_0000_0004_0000); // FBP=0, FBW=4, PSMCT32
        vk.write_internal_reg(gs_reg::ZBUF_1, 0x0000_0001_0000_0020); // ZBP=32, ZMSK=1
        vk.write_internal_reg(gs_reg::XYOFFSET_1, 0);
        vk.write_internal_reg(gs_reg::SCISSOR_1, 0x00FF_0000_00FF_0000); // 256x256
        vk.write_internal_reg(gs_reg::TEST_1, 0x0003_0000); // ZTE=1, ZTST=ALWAYS
        vk.write_internal_reg(gs_reg::COLCLAMP, 1);
        vk.write_internal_reg(gs_reg::TEX1_1, 0); // Nearest
        vk.write_internal_reg(gs_reg::CLAMP_1, 0x5); // Clamp S & T

        // TEX0_1: TBP0, TBW=4, PSMCT32(0), TW=8(256), TH=8(256), TCC=0(RGB -> alpha from RGBAQ.A), TFX=1(Decal)
        let tex0_bg: u64 = 0x800 | (4u64 << 14) | (8u64 << 26) | (8u64 << 30) | (1u64 << 35);
        let tex0_fg: u64 = 0xC00 | (4u64 << 14) | (8u64 << 26) | (8u64 << 30) | (1u64 << 35);

        let pack_alpha = |a: u8, b: u8, c: u8, d: u8, fix: u8| -> AlphaReg {
            AlphaReg(
                u64::from(a & 3)
                    | (u64::from(b & 3) << 2)
                    | (u64::from(c & 3) << 4)
                    | (u64::from(d & 3) << 6)
                    | (u64::from(fix) << 32),
            )
        };

        let mut equations = Vec::with_capacity(27);
        let mut total_cases = 0usize;
        let mut overall_max_delta = 0u8;
        let mut total_pixels_gt1 = 0u64;
        let mut all_passed = true;

        for a in 0u8..3 {
            for b in 0u8..3 {
                for d in 0u8..3 {
                    let probe_alpha = pack_alpha(a, b, 2, d, 0x40);
                    let probe_cls = classify_alpha_blend(
                        probe_alpha,
                        true,
                        false,
                        false,
                        0,
                        0x80,
                        dual_src_cap,
                        BlendAccuracy::DualSrcFast,
                    );
                    if probe_cls.needs_dst_feedback {
                        continue;
                    }

                    let uses_dual_src = probe_cls.hw_blend.uses_dual_src();
                    // Test weights:
                    // - Dual-Source modes (`8` eqs × `12` weights = `96` cases):
                    //   `FIX`: `0x00, 0x01, 0x3F, 0x40, 0x41, 0x7F, 0x80`
                    //   `As` : `0x00, 0x3F, 0x41, 0x7F, 0x80`
                    // - Exact non-Dual-Source modes (`16` eqs × `16` weights = `256` cases;
                    //   `AddOneOne`, `RevSubOneOne`, `ShaderOnly`, `ForceZeroRgb`, `a == b`):
                    //   `FIX`: `0x00, 0x01, 0x3F, 0x40, 0x41, 0x7F, 0x80, 0xC0, 0xFF`
                    //   `As` : `0x3F, 0x40, 0x41, 0x7F, 0x80, 0xC0, 0xFF`
                    // Total on `dualSrcBlend`-capable GPUs: `96 + 256 = 352` cases.
                    let test_points: &[(u8, u8)] = if uses_dual_src {
                        &[
                            (2, 0x00),
                            (2, 0x01),
                            (2, 0x3F),
                            (2, 0x40),
                            (2, 0x41),
                            (2, 0x7F),
                            (2, 0x80),
                            (0, 0x00),
                            (0, 0x3F),
                            (0, 0x41),
                            (0, 0x7F),
                            (0, 0x80),
                        ]
                    } else {
                        &[
                            (2, 0x00),
                            (2, 0x01),
                            (2, 0x3F),
                            (2, 0x40),
                            (2, 0x41),
                            (2, 0x7F),
                            (2, 0x80),
                            (2, 0xC0),
                            (2, 0xFF),
                            (0, 0x3F),
                            (0, 0x40),
                            (0, 0x41),
                            (0, 0x7F),
                            (0, 0x80),
                            (0, 0xC0),
                            (0, 0xFF),
                        ]
                    };

                    let mut eq_max_delta = 0u8;
                    let mut eq_gt1 = 0u64;
                    let mut eq_passed = true;
                    let eq_max_allowed = if uses_dual_src { 1u8 } else { 0u8 };

                    for &(c_sel, c_val) in test_points {
                        let fix = if c_sel == 2 { c_val } else { 0 };
                        let alpha = pack_alpha(a, b, c_sel, d, fix);
                        let case_max_allowed = if uses_dual_src && c_val != 0x00 && c_val != 0x80 {
                            1u8
                        } else {
                            0u8
                        };

                        // Draw unblended background `Cd = x` across 256x256.
                        vk.write_internal_reg(gs_reg::TEX0_1, tex0_bg);
                        vk.write_internal_reg(gs_reg::PRIM, 0x0116); // Sprite, TME=1, FST=1, ABE=0
                        vk.write_internal_reg(gs_reg::RGBAQ, 0x3F80_0000_8080_8080);
                        vk.write_internal_reg(gs_reg::UV, 0);
                        vk.write_internal_reg(gs_reg::XYZ2, 0);
                        vk.write_internal_reg(gs_reg::UV, 0x1000_1000);
                        vk.write_internal_reg(gs_reg::XYZ2, 0x1000_1000);

                        // Draw blended foreground `Cs = y` with `ALPHA_1` and `As = c_val`.
                        vk.write_internal_reg(gs_reg::ALPHA_1, alpha.0);
                        vk.write_internal_reg(gs_reg::TEX0_1, tex0_fg);
                        vk.write_internal_reg(gs_reg::PRIM, 0x0156); // Sprite, TME=1, FST=1, ABE=1
                        let rgbaq = 0x3F80_0000_0080_8080u64 | (u64::from(c_val) << 24);
                        vk.write_internal_reg(gs_reg::RGBAQ, rgbaq);
                        vk.write_internal_reg(gs_reg::UV, 0);
                        vk.write_internal_reg(gs_reg::XYZ2, 0);
                        vk.write_internal_reg(gs_reg::UV, 0x1000_1000);
                        vk.write_internal_reg(gs_reg::XYZ2, 0x1000_1000);

                        let px = vk.readout_surface_rgba8(0, 4, PixelFormat::Psmct32, 256, 256)?;

                        let mut case_max_delta = 0u8;
                        let mut case_gt1 = 0u64;
                        for y in 0..256usize {
                            let cs = y as u8;
                            let row_off = y * 256 * 4;
                            for x in 0..256usize {
                                let cd = x as u8;
                                let sw_i = apply_alpha_blend(
                                    alpha,
                                    [cs, cs, cs],
                                    c_val,
                                    [cd, cd, cd],
                                    0x40,
                                );
                                let sw = apply_dither_and_colclamp(
                                    sw_i,
                                    false,
                                    DimxReg(0),
                                    true,
                                    false,
                                    x as u32,
                                    y as u32,
                                )[0];
                                let hw = px[row_off + x * 4];
                                let dlt = sw.abs_diff(hw);
                                if dlt > case_max_delta {
                                    case_max_delta = dlt;
                                }
                                if dlt > 1 {
                                    case_gt1 += 1;
                                }
                            }
                        }

                        if case_max_delta > case_max_allowed || case_gt1 != 0 {
                            eq_passed = false;
                        }
                        eq_max_delta = eq_max_delta.max(case_max_delta);
                        eq_gt1 = eq_gt1.saturating_add(case_gt1);
                        total_cases += 1;
                    }

                    overall_max_delta = overall_max_delta.max(eq_max_delta);
                    total_pixels_gt1 = total_pixels_gt1.saturating_add(eq_gt1);
                    if !eq_passed {
                        all_passed = false;
                    }
                    equations.push(BlendSweepEquationResult {
                        a,
                        b,
                        d,
                        hw_blend: probe_cls.hw_blend,
                        uses_dual_src,
                        weights_tested: test_points.len(),
                        max_abs_delta: eq_max_delta,
                        max_allowed_delta: eq_max_allowed,
                        pixels_gt1: eq_gt1,
                        passed: eq_passed,
                    });
                }
            }
        }

        vk.on_frame_end();
        let telem = vk.telemetry();
        if telem.exact_feedback_draws_total != 0 {
            all_passed = false;
        }
        Ok(BlendSweepReport {
            gpu,
            equations,
            total_cases,
            overall_max_delta,
            total_pixels_gt1,
            exact_feedback_draws: telem.exact_feedback_draws_total,
            dual_src_draws: telem.dual_src_draws_total,
            one_one_draws: telem.one_one_blend_draws_total,
            all_passed,
        })
    }

    #[inline]
    pub fn regs(&self) -> &GsRegs {
        &self.regs
    }

    #[inline]
    pub fn tex_cache_stats(&self) -> TexCacheStats {
        self.tex_cache.stats()
    }

    #[inline]
    pub fn texflush_count(&self) -> u64 {
        self.texflush_count
    }

    #[inline]
    pub fn pipeline_cache_discarded_reason(&self) -> Option<&'static str> {
        self.pipelines.discarded_reason
    }

    /// Explicitly persist the active `VkPipelineCache` blob atomically to disk when dirty.
    ///
    /// Never called inside hot [`Self::flush`]; invoked explicitly on shutdown/tests and in [`Drop`].
    pub fn save_pipeline_cache(&mut self) -> std::io::Result<usize> {
        let Some(ref path) = self.pipeline_cache_path else {
            return Ok(0);
        };
        self.pipelines.save_to_disk(&self.ctx.device, path, false)
    }

    /// Latch per-frame `ExactFeedback` draw counters at an explicit frame boundary.
    pub fn on_frame_end(&mut self) {
        let cur = self.exact_feedback_draws_cur_frame;
        self.exact_feedback_draws_last_frame = cur;
        self.exact_feedback_draws_max_frame = self.exact_feedback_draws_max_frame.max(cur);
        self.exact_feedback_draws_cur_frame = 0;
        self.frames_counted = self.frames_counted.saturating_add(1);
    }

    /// Snapshot live Vulkan GS telemetry counters.
    #[inline]
    pub fn telemetry(&self) -> GsBackendTelemetry {
        debug_assert_eq!(
            self.tex_cache.feedback_draws,
            self.tex_cache.feedback_reasons.total()
        );
        debug_assert_eq!(
            self.tex_cache.cpu_rt_readbacks,
            self.tex_cache.cpu_rb_reasons.total()
        );
        debug_assert_eq!(
            self.tex_cache.tex_in_rt_reasons.total(),
            self.tex_cache.cpu_rb_reasons.tex_in_rt
        );
        let sub = self.ctx.submit_telemetry();
        debug_assert_eq!(sub.submits_total, sub.reasons.total());
        GsBackendTelemetry {
            dual_src_draws_total: self.tex_cache.dual_src_draws,
            one_one_blend_draws_total: self.tex_cache.one_one_blend_draws,
            exact_feedback_draws_total: self.tex_cache.feedback_draws,
            exact_feedback_draws_cur_frame: self.exact_feedback_draws_cur_frame,
            exact_feedback_draws_last_frame: self.exact_feedback_draws_last_frame,
            exact_feedback_draws_max_frame: self.exact_feedback_draws_max_frame,
            exact_feedback_reasons: self.tex_cache.feedback_reasons,
            channel_shuffles_folded: self.tex_cache.channel_shuffles_folded,
            rt_fast_copies: self.tex_cache.rt_fast_copies,
            depth_clear_fast_paths: self.depth_clear_fast_paths,
            psmz32_lossy_readbacks: self.psmz32_lossy_readbacks,
            render_passes_total: self.tex_cache.render_passes_total,
            cpu_rt_readbacks: self.tex_cache.cpu_rt_readbacks,
            cpu_rb_reasons: self.tex_cache.cpu_rb_reasons,
            tex_in_rt_reasons: self.tex_cache.tex_in_rt_reasons,
            pipelines_compiled: self.pipelines.pipelines_compiled,
            pipeline_cache_loaded_from_disk: self.pipelines.loaded_from_disk,
            pipeline_cache_loaded_bytes: self.pipelines.loaded_bytes,
            pipeline_cache_saved_bytes: self.pipelines.saved_bytes,
            frames_counted: self.frames_counted,
            gpu_work_ns: self.gpu_work_ns,
            gpu_timestamps_supported: self.ctx.supports_gpu_timestamps(),
            gpu_timestamp_ns: self.ctx.gpu_timestamp_ns(),
            vk_submits_total: sub.submits_total,
            vk_submit_reasons: sub.reasons,
            vk_queue_submit_ns: sub.queue_submit_ns,
            vk_fence_wait_ns: sub.fence_wait_ns,
            vk_submit_hist: sub.hist,
        }
    }

    /// Load a 4 MiB swizzled eDRAM snapshot into the Vulkan backend, marking only non-zero
    /// `8 KiB` pages `cpu_dirty` so zero-initialized snapshots avoid redundant uploads.
    pub fn load_vram_bytes(&mut self, src: &[u8]) -> bool {
        if src.len() != VRAM_SIZE_BYTES {
            return false;
        }
        self.pending_host_to_local = None;
        self.assembler.reset();
        self.assembler.on_prim_write(self.regs.prim);
        self.batch_read_pages = PageMask::EMPTY;
        self.batch_write_pages = PageMask::EMPTY;
        self.batch_color_write_pages = PageMask::EMPTY;
        self.batch_depth_write_pages = PageMask::EMPTY;
        self.ctx.discard_open_cmd();
        self.vertex_buf_cursor = 0;
        self.rt_upload_cursor = 0;
        self.open_cmd_had_draws = false;
        self.open_cmd_had_feedback_copy = false;
        self.destroy_all_targets();
        self.page_table.reset();
        self.tex_cache.reset(&mut self.ctx);
        self.clut_pool.reset(&mut self.ctx);
        self.cached_palette = None;

        if !self.edram.load_bytes(src) {
            return false;
        }
        let mut non_zero_pages = PageMask::EMPTY;
        for page in 0..VRAM_PAGES {
            let start = page * PAGE_BYTES;
            let slice = &src[start..start + PAGE_BYTES];
            if slice.iter().any(|&b| b != 0) {
                non_zero_pages.set(page);
            }
        }
        if !non_zero_pages.is_empty() {
            self.page_table
                .mark_cpu_written(non_zero_pages, PixelFormat::Psmct32);
        }
        true
    }

    /// Hydrate internal registers from a 128-entry raw register snapshot without triggering kicks,
    /// re-syncing the 1 KiB CLUT cache cleanly from the already-loaded `edram` snapshot.
    pub fn hydrate_internal_regs_from_raw(&mut self, raw: &[u64; 128]) {
        self.regs.hydrate_from_raw(raw);
        self.assembler.on_prim_write(self.regs.prim);
        self.clut.hydrate_from_regs(&self.regs, &self.edram);
        self.clut_epoch = self.clut_epoch.wrapping_add(1).max(1);
        self.cached_palette = None;
    }

    /// Load an 8,192-byte privileged GS register MMIO snapshot (`0x1200_0000..=0x1200_1FFF`).
    pub fn load_privileged_snapshot(&mut self, regs_8k: &[u8]) -> bool {
        self.regs.load_privileged_snapshot(regs_8k)
    }

    #[cfg(test)]
    pub fn set_tex_cache_limits_for_test(&mut self, max_entries: usize, max_bytes: u64) {
        self.tex_cache.set_limits_for_test(max_entries, max_bytes);
    }

    #[inline]
    pub fn is_pcrtc_active(&self) -> bool {
        pcrtc::is_active(&self.regs.priv_display)
    }

    /// Reset registers, queued geometry, 4 MiB eDRAM mirror, page table, texture cache, and targets.
    pub fn reset(&mut self) {
        self.regs = GsRegs::new();
        self.clut.reset();
        self.clut_epoch = 1;
        self.cached_palette = None;
        self.assembler.reset();
        self.edram.clear();
        self.transfer.reset();
        self.page_table.reset();
        self.pending_host_to_local = None;
        self.batch_read_pages = PageMask::EMPTY;
        self.batch_write_pages = PageMask::EMPTY;
        self.batch_color_write_pages = PageMask::EMPTY;
        self.batch_depth_write_pages = PageMask::EMPTY;
        self.phase_id = 1;
        self.submit_epoch = 1;
        self.vertex_buf_cursor = 0;
        self.rt_upload_cursor = 0;
        self.open_cmd_had_draws = false;
        self.open_cmd_had_feedback_copy = false;
        self.texflush_count = 0;
        self.exact_feedback_draws_cur_frame = 0;
        self.exact_feedback_draws_last_frame = 0;
        self.exact_feedback_draws_max_frame = 0;
        self.depth_clear_fast_paths = 0;
        self.psmz32_lossy_readbacks = 0;
        self.frames_counted = 0;
        self.gpu_work_ns = 0;
        self.ctx.discard_open_cmd();
        self.ctx.reset_profiling_counters();
        self.tex_cache.reset(&mut self.ctx);
        self.clut_pool.reset(&mut self.ctx);
        self.destroy_all_targets();
    }

    pub fn write_internal_reg(&mut self, reg: u8, data: u64) {
        self.regs.write_internal(reg, data);
        match reg {
            gs_reg::PRIM => {
                self.assembler.on_prim_write(self.regs.prim);
            }
            gs_reg::TEX0_1 | gs_reg::TEX2_1 => {
                self.handle_tex_reg_write(0);
            }
            gs_reg::TEX0_2 | gs_reg::TEX2_2 => {
                self.handle_tex_reg_write(1);
            }
            gs_reg::TEXFLUSH => {
                self.finalize_pending_host_to_local();
                self.texflush_count = self.texflush_count.wrapping_add(1);
            }
            gs_reg::XYZF2 => {
                self.handle_vertex_kick(data, true, true);
            }
            gs_reg::XYZ2 => {
                self.handle_vertex_kick(data, false, true);
            }
            gs_reg::XYZF3 => {
                self.handle_vertex_kick(data, true, false);
            }
            gs_reg::XYZ3 => {
                self.handle_vertex_kick(data, false, false);
            }
            gs_reg::TRXDIR => {
                self.handle_trxdir(data as u8);
            }
            gs_reg::HWREG => {
                self.transfer.write_hwreg(&mut self.edram, data);
                if self.transfer.mode() == TransferMode::Idle {
                    self.finalize_pending_host_to_local();
                }
            }
            _ => {}
        }
    }

    pub fn write_privileged_display(&mut self, offset: u32, data: u64) {
        self.regs.write_privileged_display(offset, data);
    }

    #[inline]
    pub fn is_local_to_host_active(&self) -> bool {
        self.transfer.is_local_to_host_active()
    }

    #[inline]
    pub fn read_local_to_host_qwc(&mut self) -> Option<Reg128> {
        self.transfer.read_local_to_host_qwc(&self.edram)
    }

    pub fn readout_pcrtc_frame(&mut self, field: VsyncField) -> Option<PcrtFrame> {
        self.finalize_pending_host_to_local();
        let _ = self.record_pending_batch();

        let priv_display = self.regs.priv_display;
        let Some(layout) = pcrtc::resolve_display_layout(&priv_display) else {
            let _ = self.submit_open_cmd_and_cleanup(VkSubmitReason::FrameEnd);
            return None;
        };
        let pmode = priv_display.pmode;

        // Classify each active circuit (`RC1`, `RC2`): Fast Direct GPU `ColorTarget` vs eDRAM.
        let mut union_resolve_mask = PageMask::EMPTY;
        let mut needs_edram_fallback = false;

        let classify_circuit =
            |dispfb: DispFbReg,
             rect: pcrtc::PcrtCircuitRect,
             page_table: &VramPageTable,
             color_targets: &FxHashMap<u32, ColorTarget>|
             -> (Option<PixelFormat>, PageMask, Option<(u32, u32, u32)>) {
                let Some(psm) = PixelFormat::from_raw(dispfb.psm_raw()) else {
                    return (None, PageMask::EMPTY, None);
                };
                let src_h = if layout.interlaced_field {
                    rect.height.saturating_mul(2)
                } else {
                    rect.height
                };
                let mask = compute_page_mask(
                    dispfb.fbp() * BLOCKS_PER_PAGE,
                    dispfb.fbw(),
                    psm,
                    u32::from(dispfb.dbx()),
                    u32::from(dispfb.dby()),
                    rect.width,
                    src_h,
                );
                let is_32_or_24 = matches!(
                    psm,
                    PixelFormat::Psmct32
                        | PixelFormat::Psmct24
                        | PixelFormat::Psmz32
                        | PixelFormat::Psmz24
                );
                if is_32_or_24
                    && !mask.intersects(page_table.cpu_dirty_mask())
                    && !mask.intersects(page_table.depth_gpu_dirty_mask())
                {
                    let (owners, owner_len) = page_table.gpu_dirty_owners(mask);
                    if owner_len == 1 && u32::from(owners[0]) == dispfb.fbp() {
                        if let Some(t) = color_targets.get(&dispfb.fbp()) {
                            if t.fbw == dispfb.fbw() {
                                return (Some(psm), mask, Some((dispfb.fbp(), t.width, t.height)));
                            }
                        }
                    }
                }
                (Some(psm), mask, None)
            };

        let c1_info = layout.rect1.map(|r1| {
            let (psm, mask, direct) = classify_circuit(
                priv_display.dispfb1,
                r1,
                &self.page_table,
                &self.color_targets,
            );
            if direct.is_none()
                && (mask.intersects(self.page_table.gpu_dirty_mask())
                    || mask.intersects(self.page_table.depth_gpu_dirty_mask()))
            {
                needs_edram_fallback = true;
                union_resolve_mask.union_assign(mask);
            }
            (r1, psm, direct)
        });
        let c2_info = layout.rect2.map(|r2| {
            let (psm, mask, direct) = classify_circuit(
                priv_display.dispfb2,
                r2,
                &self.page_table,
                &self.color_targets,
            );
            if direct.is_none()
                && (mask.intersects(self.page_table.gpu_dirty_mask())
                    || mask.intersects(self.page_table.depth_gpu_dirty_mask()))
            {
                needs_edram_fallback = true;
                union_resolve_mask.union_assign(mask);
            }
            (r2, psm, direct)
        });

        let any_direct = c1_info.is_some_and(|(_, _, d)| d.is_some())
            || c2_info.is_some_and(|(_, _, d)| d.is_some());

        if needs_edram_fallback || !any_direct {
            let has_color = union_resolve_mask.intersects(self.page_table.gpu_dirty_mask());
            let has_depth = union_resolve_mask.intersects(self.page_table.depth_gpu_dirty_mask());
            if has_color || has_depth {
                if has_color {
                    let _ = self.resolve_gpu_dirty_pages_to_edram(
                        union_resolve_mask,
                        CpuReadbackReason::PcrtcFallback,
                    );
                }
                if has_depth {
                    let _ = self.resolve_gpu_dirty_depth_pages_to_edram(
                        union_resolve_mask,
                        None,
                        CpuReadbackReason::PcrtcFallback,
                    );
                }
            } else {
                let _ = self.submit_open_cmd_and_cleanup(VkSubmitReason::FrameEnd);
            }
            return pcrtc::readout_frame(&self.regs.priv_display, &self.edram, field);
        }

        // Fast Direct GPU `ColorTarget` PCRTC scanout (zero 4 MiB eDRAM swizzle round-trip!).
        let read_circuit_gpu = |backend: &mut Self,
                                dispfb: DispFbReg,
                                rect: pcrtc::PcrtCircuitRect,
                                psm: PixelFormat,
                                fbp: u32|
         -> Option<Vec<u8>> {
            let src_h = if layout.interlaced_field {
                rect.height.saturating_mul(2)
            } else {
                rect.height
            };
            let dbx = u32::from(dispfb.dbx());
            let dby = u32::from(dispfb.dby());
            let (img, src_w, src_img_h) = backend
                .color_targets
                .get(&fbp)
                .map(|t| (t.image, t.width, t.height))?;
            backend
                .readback_color_target_subrect(
                    img, src_w, src_img_h, psm, dbx, dby, rect.width, src_h,
                )
                .ok()
        };

        let rc1_buf = match c1_info {
            Some((r1, Some(psm), Some((fbp, _, _)))) => Some((
                r1,
                psm,
                read_circuit_gpu(self, priv_display.dispfb1, r1, psm, fbp)?,
            )),
            _ => None,
        };
        let rc2_buf = match c2_info {
            Some((r2, Some(psm), Some((fbp, _, _)))) => Some((
                r2,
                psm,
                read_circuit_gpu(self, priv_display.dispfb2, r2, psm, fbp)?,
            )),
            _ => None,
        };

        let total_bytes = (layout.width as usize)
            .checked_mul(layout.height as usize)?
            .checked_mul(3)?;
        let mut rgb = Vec::with_capacity(total_bytes);
        let bg = [
            priv_display.bgcolor.r(),
            priv_display.bgcolor.g(),
            priv_display.bgcolor.b(),
        ];
        let use_bg = pmode.slbg();
        let use_const_alp = pmode.mmod();
        let const_alp = pmode.alp();

        let sample_buf = |buf: &[u8], rect_w: u32, psm: PixelFormat, lx: u32, ly: u32| -> [u8; 4] {
            let row = if layout.interlaced_field {
                ly.saturating_mul(2).saturating_add(field as u32)
            } else {
                ly
            };
            let idx = ((row as usize) * (rect_w as usize) + (lx as usize)) * 4;
            if idx + 4 > buf.len() {
                return [0, 0, 0, 0];
            }
            let a = if matches!(psm, PixelFormat::Psmct24 | PixelFormat::Psmz24) {
                0x80
            } else {
                buf[idx + 3]
            };
            [buf[idx], buf[idx + 1], buf[idx + 2], a]
        };

        // Fast single-circuit `EN2`-only scanout (retail `OSDSYS` hot path!).
        if layout.rect1.is_none() {
            if let Some((r2, psm2, ref buf2)) = rc2_buf {
                if !layout.interlaced_field
                    && layout.base_x == r2.x
                    && layout.base_y == r2.y
                    && layout.width == r2.width
                    && layout.height == r2.height
                {
                    for px in buf2.as_chunks::<4>().0 {
                        rgb.extend_from_slice(&px[..3]);
                    }
                    debug_assert_eq!(rgb.len(), total_bytes);
                    return Some(PcrtFrame {
                        width: layout.width,
                        height: layout.height,
                        rgb,
                    });
                }
                let _ = psm2;
            }
        }

        for oy in 0..layout.height {
            let sy = layout.base_y.saturating_add(oy);
            for ox in 0..layout.width {
                let sx = layout.base_x.saturating_add(ox);

                let c1 = layout.rect1.and_then(|r1| {
                    if sx >= r1.x
                        && sx < r1.x.saturating_add(r1.width)
                        && sy >= r1.y
                        && sy < r1.y.saturating_add(r1.height)
                    {
                        if let Some((_, psm1, ref buf1)) = rc1_buf {
                            Some(sample_buf(buf1, r1.width, psm1, sx - r1.x, sy - r1.y))
                        } else {
                            // Pure-eDRAM RC1 (zero GPU-dirty pages).
                            let row_off = if layout.interlaced_field {
                                (sy - r1.y).wrapping_mul(2).wrapping_add(field as u32)
                            } else {
                                sy - r1.y
                            };
                            let psm = PixelFormat::from_raw(priv_display.dispfb1.psm_raw())?;
                            let raw = self.edram.read_pixel_raw(
                                psm,
                                priv_display.dispfb1.fbp() * BLOCKS_PER_PAGE,
                                priv_display.dispfb1.fbw(),
                                u32::from(priv_display.dispfb1.dbx()).wrapping_add(sx - r1.x),
                                u32::from(priv_display.dispfb1.dby()).wrapping_add(row_off),
                            );
                            Some(decode_edram_pcrtc_rgba(psm, raw))
                        }
                    } else {
                        None
                    }
                });

                let c2 = layout.rect2.and_then(|r2| {
                    if sx >= r2.x
                        && sx < r2.x.saturating_add(r2.width)
                        && sy >= r2.y
                        && sy < r2.y.saturating_add(r2.height)
                    {
                        if let Some((_, psm2, ref buf2)) = rc2_buf {
                            Some(sample_buf(buf2, r2.width, psm2, sx - r2.x, sy - r2.y))
                        } else {
                            let row_off = if layout.interlaced_field {
                                (sy - r2.y).wrapping_mul(2).wrapping_add(field as u32)
                            } else {
                                sy - r2.y
                            };
                            let psm = PixelFormat::from_raw(priv_display.dispfb2.psm_raw())?;
                            let raw = self.edram.read_pixel_raw(
                                psm,
                                priv_display.dispfb2.fbp() * BLOCKS_PER_PAGE,
                                priv_display.dispfb2.fbw(),
                                u32::from(priv_display.dispfb2.dbx()).wrapping_add(sx - r2.x),
                                u32::from(priv_display.dispfb2.dby()).wrapping_add(row_off),
                            );
                            Some(decode_edram_pcrtc_rgba(psm, raw))
                        }
                    } else {
                        None
                    }
                });

                let out = match (c1, c2) {
                    (Some(p1), opt_p2) => {
                        let secondary = if use_bg {
                            bg
                        } else {
                            opt_p2.map_or([0, 0, 0], |p2| [p2[0], p2[1], p2[2]])
                        };
                        let alpha = if use_const_alp { const_alp } else { p1[3] };
                        pcrtc::merge_rgb_with_alpha([p1[0], p1[1], p1[2]], secondary, alpha)
                    }
                    (None, Some(p2)) => [p2[0], p2[1], p2[2]],
                    (None, None) => bg,
                };
                rgb.extend_from_slice(&out);
            }
        }

        debug_assert_eq!(rgb.len(), total_bytes);
        Some(PcrtFrame {
            width: layout.width,
            height: layout.height,
            rgb,
        })
    }

    /// Finalize any pending `HOST_TO_LOCAL` transfer into `page_table` (coarse once-per-transfer
    /// coherence, also safe if a transfer was truncated before receiving all `RRW * RRH` pixels).
    #[inline]
    fn finalize_pending_host_to_local(&mut self) {
        if let Some((dst_mask, dst_fmt)) = self.pending_host_to_local.take() {
            self.page_table.mark_cpu_written(dst_mask, dst_fmt);
        }
    }

    fn handle_tex_reg_write(&mut self, ctxt: usize) {
        self.finalize_pending_host_to_local();
        let tex0 = self.regs.ctx[ctxt].tex0;
        let reloaded = self.clut.will_reload(tex0);
        if reloaded {
            let clut_mask = compute_clut_page_mask(tex0, self.regs.texclut);
            if clut_mask.intersects(self.batch_write_pages) {
                let _ = self.record_pending_batch();
            }
            if clut_mask.intersects(self.page_table.gpu_dirty_mask()) {
                let _ =
                    self.resolve_gpu_dirty_pages_to_edram(clut_mask, CpuReadbackReason::ClutFromRt);
            }
            if clut_mask.intersects(self.page_table.depth_gpu_dirty_mask()) {
                let _ = self.resolve_gpu_dirty_depth_pages_to_edram(
                    clut_mask,
                    None,
                    CpuReadbackReason::ClutFromRt,
                );
            }
        }
        self.clut.sync_clut(tex0, self.regs.texclut, &self.edram);
        if reloaded {
            self.clut_epoch = self.clut_epoch.wrapping_add(1).max(1);
            self.cached_palette = None;
        }
    }

    fn handle_trxdir(&mut self, trxdir: u8) {
        self.finalize_pending_host_to_local();
        let dir = trxdir & 0x3;
        let rrw = u32::from(self.regs.trxreg.rrw());
        let rrh = u32::from(self.regs.trxreg.rrh());

        if dir == 3 || rrw == 0 || rrh == 0 {
            self.transfer
                .start_trxdir(&self.regs, &mut self.edram, trxdir);
            return;
        }

        match dir {
            0 => {
                // HOST_TO_LOCAL: flush overlapping batches & resolve GPU-dirty destination pages
                // ONCE up front, then mark CPU-dirty when the transfer finishes (or lazily).
                let Some(dst_fmt) = PixelFormat::from_raw(self.regs.bitbltbuf.dpsm_raw()) else {
                    self.transfer
                        .start_trxdir(&self.regs, &mut self.edram, trxdir);
                    return;
                };
                let dst_mask = compute_page_mask(
                    self.regs.bitbltbuf.dbp(),
                    self.regs.bitbltbuf.dbw(),
                    dst_fmt,
                    u32::from(self.regs.trxpos.dsax()),
                    u32::from(self.regs.trxpos.dsay()),
                    rrw,
                    rrh,
                );
                if dst_mask.intersects(self.batch_read_pages.union(self.batch_write_pages)) {
                    let _ = self.record_pending_batch();
                }
                if dst_mask.intersects(self.page_table.gpu_dirty_mask()) {
                    let _ =
                        self.resolve_gpu_dirty_pages_to_edram(dst_mask, CpuReadbackReason::TrxDir0);
                }
                // Guardrail #2: resolve GPU-dirty depth pages BEFORE partial/overlapping CPU writes
                // into `edram`, while skipping upper-8-only (`PSMT8H`/`PSMT4HL`/`PSMT4HH`) writes
                // over `PSMZ24` so bits `[23:0]` stay GPU-resident with zero readback.
                if self
                    .page_table
                    .intersects_conflicting_depth_gpu_dirty(dst_mask, dst_fmt)
                {
                    let _ = self.resolve_gpu_dirty_depth_pages_to_edram(
                        dst_mask,
                        Some(dst_fmt),
                        CpuReadbackReason::TrxDir0,
                    );
                }
                self.transfer
                    .start_trxdir(&self.regs, &mut self.edram, trxdir);
                if self.transfer.mode() == TransferMode::HostToLocal {
                    self.pending_host_to_local = Some((dst_mask, dst_fmt));
                }
            }
            1 => {
                // LOCAL_TO_HOST: record overlapping phase + resolve GPU-dirty source pages to `edram` before readback.
                if let Some(src_fmt) = PixelFormat::from_raw(self.regs.bitbltbuf.spsm_raw()) {
                    let src_mask = compute_page_mask(
                        self.regs.bitbltbuf.sbp(),
                        self.regs.bitbltbuf.sbw(),
                        src_fmt,
                        u32::from(self.regs.trxpos.ssax()),
                        u32::from(self.regs.trxpos.ssay()),
                        rrw,
                        rrh,
                    );
                    if src_mask.intersects(self.batch_write_pages) {
                        let _ = self.record_pending_batch();
                    }
                    if src_mask.intersects(self.page_table.gpu_dirty_mask()) {
                        let _ = self.resolve_gpu_dirty_pages_to_edram(
                            src_mask,
                            CpuReadbackReason::TrxDir12,
                        );
                    }
                    if self
                        .page_table
                        .intersects_conflicting_depth_gpu_dirty(src_mask, src_fmt)
                    {
                        let _ = self.resolve_gpu_dirty_depth_pages_to_edram(
                            src_mask,
                            Some(src_fmt),
                            CpuReadbackReason::TrxDir12,
                        );
                    }
                }
                self.transfer
                    .start_trxdir(&self.regs, &mut self.edram, trxdir);
            }
            2 => {
                // LOCAL_TO_LOCAL: resolve GPU-dirty src/dst pages into `edram`, execute exact
                // `TransferState` blit, and mark `dst_mask` CPU-dirty.
                let src_opt = PixelFormat::from_raw(self.regs.bitbltbuf.spsm_raw());
                let dst_opt = PixelFormat::from_raw(self.regs.bitbltbuf.dpsm_raw());
                if let (Some(src_fmt), Some(dst_fmt)) = (src_opt, dst_opt) {
                    if src_fmt.bpp() == dst_fmt.bpp() {
                        let src_mask = compute_page_mask(
                            self.regs.bitbltbuf.sbp(),
                            self.regs.bitbltbuf.sbw(),
                            src_fmt,
                            u32::from(self.regs.trxpos.ssax()),
                            u32::from(self.regs.trxpos.ssay()),
                            rrw,
                            rrh,
                        );
                        let dst_mask = compute_page_mask(
                            self.regs.bitbltbuf.dbp(),
                            self.regs.bitbltbuf.dbw(),
                            dst_fmt,
                            u32::from(self.regs.trxpos.dsax()),
                            u32::from(self.regs.trxpos.dsay()),
                            rrw,
                            rrh,
                        );
                        let both = src_mask.union(dst_mask);
                        if both.intersects(self.batch_write_pages)
                            || dst_mask.intersects(self.batch_read_pages)
                        {
                            let _ = self.record_pending_batch();
                        }
                        if both.intersects(self.page_table.gpu_dirty_mask()) {
                            let _ = self.resolve_gpu_dirty_pages_to_edram(
                                both,
                                CpuReadbackReason::TrxDir12,
                            );
                        }
                        if self
                            .page_table
                            .intersects_conflicting_depth_gpu_dirty(src_mask, src_fmt)
                        {
                            let _ = self.resolve_gpu_dirty_depth_pages_to_edram(
                                src_mask,
                                Some(src_fmt),
                                CpuReadbackReason::TrxDir12,
                            );
                        }
                        if self
                            .page_table
                            .intersects_conflicting_depth_gpu_dirty(dst_mask, dst_fmt)
                        {
                            let _ = self.resolve_gpu_dirty_depth_pages_to_edram(
                                dst_mask,
                                Some(dst_fmt),
                                CpuReadbackReason::TrxDir12,
                            );
                        }
                        self.transfer
                            .start_trxdir(&self.regs, &mut self.edram, trxdir);
                        self.page_table.mark_cpu_written(dst_mask, dst_fmt);
                        return;
                    }
                }
                self.transfer
                    .start_trxdir(&self.regs, &mut self.edram, trxdir);
            }
            _ => {}
        }
    }

    fn handle_vertex_kick(&mut self, xyz_raw: u64, has_fog: bool, drawing_kick: bool) {
        if !self.assembler.will_emit_draw(drawing_kick) {
            if self.assembler.vertex_kick_with_options(
                &self.regs,
                xyz_raw,
                has_fog,
                drawing_kick,
                KickOptions::default(),
            ) {
                let _ = self.record_pending_batch();
            }
            return;
        }

        self.finalize_pending_host_to_local();

        let eff_prim = self.regs.effective_prim();
        let ctxt = eff_prim.ctxt();
        if self.try_z_clear_via_color_alias(ctxt, eff_prim, xyz_raw, has_fog) {
            return;
        }

        let ctx_regs = self.regs.ctx[ctxt];
        let dst_frame = ctx_regs.frame;
        let dst_fbp = dst_frame.fbp();
        let dst_fbw = dst_frame.fbw();
        let dst_psm_opt = PixelFormat::from_raw(dst_frame.psm_raw());
        let zbp = ctx_regs.zbuf.zbp();
        let z_psm =
            PixelFormat::from_zbuf_raw(ctx_regs.zbuf.zsm_raw()).unwrap_or(PixelFormat::Psmz32);
        let is_line = matches!(
            self.assembler.prim_type(),
            PrimitiveType::Line | PrimitiveType::LineStrip
        );
        let (depth_cmp, base_depth_write) =
            crate::geometry::resolve_depth_state(&ctx_regs, is_line && eff_prim.aa1());
        let z_active = depth_cmp != crate::geometry::DepthCompareOp::Never
            && (depth_cmp != crate::geometry::DepthCompareOp::Always || base_depth_write);

        // Flush any queued batch BEFORE emitting this draw when:
        // (1) Color target switches bit-depth (32 <-> 16),
        // (2) Active depth target switches `(z_psm, fbw)`, OR
        // (3) Cross-plane aliasing occurs within the pending batch (`batch_depth_write_pages`
        //     overlaps this draw's color target, or `batch_color_write_pages` overlaps this draw's
        //     active depth target).
        if !self.assembler.is_batch_empty() {
            let mut must_flush = dst_psm_opt.is_some_and(|dst_psm| {
                self.color_targets
                    .get(&dst_fbp)
                    .is_some_and(|t| t.fb_psm.storage_bpp() != dst_psm.storage_bpp())
            });
            if !must_flush && z_active {
                let compat = |old_z_psm: PixelFormat, old_fbw: u32| -> bool {
                    if dst_fbw != 0 && old_fbw != dst_fbw {
                        return false;
                    }
                    if old_z_psm == z_psm {
                        return true;
                    }
                    matches!(
                        (old_z_psm, z_psm),
                        (PixelFormat::Psmz32, PixelFormat::Psmz24)
                            | (PixelFormat::Psmz24, PixelFormat::Psmz32)
                    ) && self.depth_targets.get(&zbp).is_none_or(|dt| {
                        !dt.has_upper8_z
                            && !dt
                                .dirty_pages
                                .intersects(self.page_table.non_depth_written_mask())
                    })
                };
                must_flush = self
                    .depth_targets
                    .get(&zbp)
                    .is_some_and(|dt| !compat(dt.z_psm, dt.fbw))
                    || self.assembler.draws().iter().any(|d| {
                        d.pipeline.depth_write
                            && d.target.zbp == zbp
                            && !compat(d.target.z_psm, d.target.fbw)
                    });
            }
            if !must_flush
                && (!self.batch_depth_write_pages.is_empty()
                    || (z_active && !self.batch_color_write_pages.is_empty()))
            {
                let sc = ctx_regs.scissor;
                let sc_w = i32::from(sc.scax1()) - i32::from(sc.scax0()) + 1;
                let sc_h = i32::from(sc.scay1()) - i32::from(sc.scay0()) + 1;
                if sc_w > 0 && sc_h > 0 {
                    if !self.batch_depth_write_pages.is_empty() {
                        if let Some(dst_psm) = dst_psm_opt {
                            let dst_sc_mask = compute_page_mask(
                                dst_fbp * BLOCKS_PER_PAGE,
                                dst_fbw,
                                dst_psm,
                                u32::from(sc.scax0()),
                                u32::from(sc.scay0()),
                                sc_w as u32,
                                sc_h as u32,
                            );
                            if dst_sc_mask.intersects(self.batch_depth_write_pages) {
                                must_flush = true;
                            }
                        }
                    }
                    if !must_flush && z_active && !self.batch_color_write_pages.is_empty() {
                        let z_sc_mask = compute_page_mask(
                            zbp * BLOCKS_PER_PAGE,
                            dst_fbw,
                            z_psm,
                            u32::from(sc.scax0()),
                            u32::from(sc.scay0()),
                            sc_w as u32,
                            sc_h as u32,
                        );
                        if z_sc_mask.intersects(self.batch_color_write_pages) {
                            must_flush = true;
                        }
                    }
                }
            }
            if must_flush {
                let _ = self.record_pending_batch();
            }
        }

        let (tex_binding_id, max_tex_alpha, shuffle, psmct24_texa_expand) = if eff_prim.tme() {
            let (pv_buf, pv_len) = self
                .assembler
                .preview_primitive_vertices(&self.regs, xyz_raw, has_fog);
            match self.prepare_texture_chain_for_context(ctxt, dst_fbp, eff_prim, &pv_buf[..pv_len])
            {
                Ok(res) => res,
                Err(err) => {
                    tracing::error!(error = %err, "Failed to prepare Vulkan texture chain");
                    (0, 0xFF, None, None)
                }
            }
        } else {
            (0, 0xFF, None, None)
        };

        let prev_draws_len = self.assembler.draws().len();
        let prev_vertices_len = self.assembler.vertices().len();
        let opts = KickOptions {
            tex_binding_id,
            max_tex_alpha,
            dual_src_blend_cap: self.ctx.caps.dual_src_blend,
            blend_accuracy: self.blend_accuracy,
            shuffle,
            psmct24_texa_expand,
        };
        let should_flush = self.assembler.vertex_kick_with_options(
            &self.regs,
            xyz_raw,
            has_fog,
            drawing_kick,
            opts,
        );

        let new_draws_len = self.assembler.draws().len();
        let emitted_count =
            if self.assembler.vertices().len() > prev_vertices_len && new_draws_len > 0 {
                if new_draws_len > prev_draws_len {
                    (new_draws_len - prev_draws_len).min(2)
                } else {
                    1
                }
            } else {
                0
            };
        let mut emitted_buf = [None; 2];
        for (slot, idx) in ((new_draws_len - emitted_count)..new_draws_len).enumerate() {
            emitted_buf[slot] = Some(self.assembler.draws()[idx]);
        }

        if emitted_count > 0 && shuffle.is_some() {
            self.tex_cache.channel_shuffle_strips += 1;
            if new_draws_len > prev_draws_len {
                self.tex_cache.channel_shuffles_folded += 1;
            }
        }

        for draw in emitted_buf.into_iter().flatten() {
            let bbox = draw.bbox;
            let color_touches_rt = draw.pipeline.color_write_mask != 0
                || draw.frag_state.needs_dst_feedback
                || draw.frag_state.test.date();
            if color_touches_rt {
                let rt_mask = compute_page_mask(
                    draw.target.fbp * BLOCKS_PER_PAGE,
                    draw.target.fbw,
                    draw.target.fb_psm,
                    bbox[0],
                    bbox[1],
                    bbox[2] - bbox[0] + 1,
                    bbox[3] - bbox[1] + 1,
                );
                // Non-fast-path color draw aliasing a GPU-dirty DepthTarget: resolve depth into
                // `edram` first (marking `rt_mask` `cpu_dirty`) so `sync_target_before_draw`
                // uploads exact depth bits underneath partial/blended color draws.
                if rt_mask.intersects(self.page_table.depth_gpu_dirty_mask()) {
                    if let Err(err) = self.resolve_gpu_dirty_depth_pages_to_edram(
                        rt_mask,
                        None,
                        CpuReadbackReason::FormatSwitch,
                    ) {
                        tracing::error!(
                            error = %err,
                            "Failed to resolve overlapping DepthTarget before ColorTarget draw"
                        );
                    }
                }
                let format_depth_switch = self
                    .color_targets
                    .get(&draw.target.fbp)
                    .is_some_and(|t| t.fb_psm.storage_bpp() != draw.target.fb_psm.storage_bpp());
                let has_cpu_dirty = rt_mask.intersects(self.page_table.cpu_dirty_mask());
                if format_depth_switch || has_cpu_dirty {
                    if let Err(err) = self.sync_target_before_draw(
                        draw.target.fbp,
                        draw.target.fbw,
                        draw.target.fb_psm,
                        draw.min_fb_width,
                        draw.min_fb_height,
                        rt_mask,
                        format_depth_switch,
                    ) {
                        tracing::error!(error = %err, "Failed to sync CPU-dirty pages into ColorTarget");
                    }
                }
                if draw.pipeline.color_write_mask != 0 {
                    self.batch_write_pages.union_assign(rt_mask);
                    self.batch_color_write_pages.union_assign(rt_mask);
                } else {
                    self.batch_read_pages.union_assign(rt_mask);
                }
            }

            let z_reads = draw.pipeline.depth_compare != crate::geometry::DepthCompareOp::Always;
            if z_reads || draw.pipeline.depth_write {
                let z_mask = compute_page_mask(
                    draw.target.zbp * BLOCKS_PER_PAGE,
                    draw.target.fbw,
                    draw.target.z_psm,
                    bbox[0],
                    bbox[1],
                    bbox[2] - bbox[0] + 1,
                    bbox[3] - bbox[1] + 1,
                );
                let z_format_switch = if let Some(dt) = self.depth_targets.get(&draw.target.zbp) {
                    if draw.target.fbw != 0 && dt.fbw != draw.target.fbw {
                        true
                    } else if dt.z_psm == draw.target.z_psm {
                        false
                    } else {
                        // `PSMZ32` and `PSMZ24` share identical `LUT_Z32` 32-bit storage layout and
                        // identical `D32_SFLOAT` values when bits `[31:24]` are provably zero.
                        let lossless_32_24 = match (dt.z_psm, draw.target.z_psm) {
                            (PixelFormat::Psmz32, PixelFormat::Psmz24) => {
                                !dt.has_upper8_z
                                    && !dt
                                        .dirty_pages
                                        .intersects(self.page_table.non_depth_written_mask())
                            }
                            (PixelFormat::Psmz24, PixelFormat::Psmz32) => {
                                !z_mask.intersects(self.page_table.non_depth_written_mask())
                            }
                            _ => false,
                        };
                        if lossless_32_24 {
                            let retag_mask = dt.dirty_pages.union(z_mask);
                            if let Some(dt_mut) = self.depth_targets.get_mut(&draw.target.zbp) {
                                dt_mut.z_psm = draw.target.z_psm;
                            }
                            self.page_table.retag_depth_format(
                                retag_mask,
                                draw.target.zbp,
                                draw.target.z_psm,
                            );
                            false
                        } else {
                            true
                        }
                    }
                } else {
                    false
                };
                let has_z_cpu_dirty = z_mask.intersects(self.page_table.depth_cpu_dirty_mask());
                let has_color_overlap = z_mask.intersects(self.page_table.gpu_dirty_mask());
                if z_format_switch || has_z_cpu_dirty || has_color_overlap {
                    if let Err(err) = self.sync_depth_target_before_draw(
                        draw.target.zbp,
                        draw.target.fbw,
                        draw.target.z_psm,
                        draw.min_fb_width,
                        draw.min_fb_height,
                        z_mask,
                        z_format_switch,
                    ) {
                        tracing::error!(
                            error = %err,
                            "Failed to sync CPU/color-dirty pages into DepthTarget"
                        );
                    }
                }
                if z_reads {
                    self.batch_read_pages.union_assign(z_mask);
                }
                if draw.pipeline.depth_write {
                    self.batch_write_pages.union_assign(z_mask);
                    self.batch_depth_write_pages.union_assign(z_mask);
                }
            }
        }

        if should_flush {
            let _ = self.record_pending_batch();
        }
    }

    /// Detect a full-target constant-color `Sprite` clear targeting an active `DepthTarget`
    /// (`FRAME.FBP == ZBP`) and execute it via `vkCmdClearDepthStencilImage` with zero CPU
    /// readback (Guardrail #1).
    ///
    /// Because PS2 `PSMZ32`/`PSMZ24`/`PSMZ16`/`PSMZ16S` page block tables differ from their
    /// `PSMCT*` counterparts strictly by a page-internal quadrant swap (`vram.rs`), any
    /// page-aligned constant-color sprite clear is bijectively invariant across the alias.
    fn try_z_clear_via_color_alias(
        &mut self,
        ctxt: usize,
        eff_prim: PrimReg,
        xyz_raw: u64,
        has_fog: bool,
    ) -> bool {
        if self.assembler.prim_type() != PrimitiveType::Sprite {
            return false;
        }
        // Guardrail #1: flat, untextured, unblended, unfogged, un-antialiased, no alpha/dest test,
        // no scanmask, and depth test disabled or ALWAYS without a conflicting Z write.
        if eff_prim.iip() || eff_prim.tme() || eff_prim.abe() || eff_prim.fge() || eff_prim.aa1() {
            return false;
        }
        let ctx = self.regs.ctx[ctxt];
        if ctx.test.ate() || ctx.test.date() || self.regs.scanmsk.msk() != 0 {
            return false;
        }
        if ctx.test.zte() && ctx.test.ztst() != 1 {
            return false;
        }
        let dst_fbp = ctx.frame.fbp();
        let dst_fbw = ctx.frame.fbw();
        if dst_fbw == 0 {
            return false;
        }
        if ctx.test.zte() && !ctx.zbuf.zmsk() && ctx.zbuf.zbp() == dst_fbp {
            return false;
        }
        let Some(fb_psm) = PixelFormat::from_raw(ctx.frame.psm_raw()) else {
            return false;
        };

        // Determine target depth format & current dimensions from an existing `DepthTarget(dst_fbp)`
        // or the active `ZBUF` register when `ZBUF.ZBP == FRAME.FBP` (frame-0 clear before draw).
        let (z_psm, z_fbw, cur_w, cur_h) = if let Some(dt) = self.depth_targets.get(&dst_fbp) {
            (dt.z_psm, dt.fbw, dt.width, dt.height)
        } else if ctx.zbuf.zbp() == dst_fbp {
            let Some(zfmt) = PixelFormat::from_zbuf_raw(ctx.zbuf.zsm_raw()) else {
                return false;
            };
            (zfmt, dst_fbw, 0, 0)
        } else {
            return false;
        };
        if dst_fbw != z_fbw {
            return false;
        }

        let (pv_buf, pv_len) = self
            .assembler
            .preview_primitive_vertices(&self.regs, xyz_raw, has_fog);
        if pv_len != 2 {
            return false;
        }
        let v0 = pv_buf[0];
        let v1 = pv_buf[1];

        // Pack clear value using exact GS pixel bit-layout and verify mask/format compatibility.
        let fbmsk = ctx.frame.fbmsk();
        let fba_bit = if ctx.fba { 0x80u8 } else { 0 };
        let (clear_depth, full_word_overwrite) = match (fb_psm, z_psm) {
            (PixelFormat::Psmct32, PixelFormat::Psmz32) if fbmsk == 0 => {
                let a = v1.a | fba_bit;
                let val32 = u32::from(v1.r)
                    | (u32::from(v1.g) << 8)
                    | (u32::from(v1.b) << 16)
                    | (u32::from(a) << 24);
                (z_to_ndc(val32, PixelFormat::Psmz32), true)
            }
            (PixelFormat::Psmct32, PixelFormat::Psmz24) if fbmsk == 0xFF00_0000 => {
                let val24 = u32::from(v1.r) | (u32::from(v1.g) << 8) | (u32::from(v1.b) << 16);
                (z_to_ndc(val24, PixelFormat::Psmz24), false)
            }
            (PixelFormat::Psmct24, PixelFormat::Psmz24) if (fbmsk & 0x00FF_FFFF) == 0 => {
                let val24 = u32::from(v1.r) | (u32::from(v1.g) << 8) | (u32::from(v1.b) << 16);
                (z_to_ndc(val24, PixelFormat::Psmz24), false)
            }
            (PixelFormat::Psmct16, PixelFormat::Psmz16)
            | (PixelFormat::Psmct16s, PixelFormat::Psmz16s)
                if fbmsk == 0 && !self.regs.dthe =>
            {
                let a = v1.a | fba_bit;
                let rgba32 = u32::from(v1.r)
                    | (u32::from(v1.g) << 8)
                    | (u32::from(v1.b) << 16)
                    | (u32::from(a) << 24);
                let val16 = u32::from(pack_rgba32_to_rgb5551(rgba32));
                (z_to_ndc(val16, z_psm), true)
            }
            _ => return false,
        };

        // Guardrail #1: exact `SCISSOR`-clipped sprite rect must cover full `[0..target.w, 0..target.h)`
        // and be whole-page aligned so quadrant swaps are bijectively invariant with zero leftovers.
        let ofx = i32::from(ctx.xyoffset.ofx_raw());
        let ofy = i32::from(ctx.xyoffset.ofy_raw());
        let x0_fp = i32::from(v0.x_raw) - ofx;
        let y0_fp = i32::from(v0.y_raw) - ofy;
        let x1_fp = i32::from(v1.x_raw) - ofx;
        let y1_fp = i32::from(v1.y_raw) - ofy;
        let min_x_fp = x0_fp.min(x1_fp);
        let max_x_fp = x0_fp.max(x1_fp);
        let min_y_fp = y0_fp.min(y1_fp);
        let max_y_fp = y0_fp.max(y1_fp);
        if min_x_fp >= max_x_fp || min_y_fp >= max_y_fp {
            return false;
        }
        // Pixel center `x*16 + 8` lies in `[min_x_fp, max_x_fp)` iff
        // `x >= (min_x_fp + 7).div_euclid(16)` and `x <= (max_x_fp - 9).div_euclid(16)`.
        let first_x = (min_x_fp + 7).div_euclid(16);
        let last_x = (max_x_fp - 9).div_euclid(16);
        let first_y = (min_y_fp + 7).div_euclid(16);
        let last_y = (max_y_fp - 9).div_euclid(16);
        let clip_x0 = first_x.max(i32::from(ctx.scissor.scax0()));
        let clip_x1 = last_x.min(i32::from(ctx.scissor.scax1()));
        let clip_y0 = first_y.max(i32::from(ctx.scissor.scay0()));
        let clip_y1 = last_y.min(i32::from(ctx.scissor.scay1()));
        if clip_x0 != 0 || clip_y0 != 0 || clip_x1 < 0 || clip_y1 < 0 {
            return false;
        }
        let clip_w = (clip_x1 + 1) as u32;
        let clip_h = (clip_y1 + 1) as u32;
        let (page_w, page_h) = z_psm.page_size();
        if clip_w < cur_w
            || clip_h < cur_h
            || clip_w < page_w
            || clip_h < page_h
            || !clip_w.is_multiple_of(page_w)
            || !clip_h.is_multiple_of(page_h)
            || clip_w > z_fbw * 64
            || clip_w > MAX_RENDER_TARGET_DIM
            || clip_h > MAX_RENDER_TARGET_DIM
        {
            return false;
        }

        let z_mask = compute_page_mask(
            dst_fbp * BLOCKS_PER_PAGE,
            z_fbw,
            z_psm,
            0,
            0,
            clip_w,
            clip_h,
        );
        if z_mask.intersects(self.batch_read_pages.union(self.batch_write_pages))
            && self.record_pending_batch().is_err()
        {
            return false;
        }

        // Preserve `[31:24]` (`PSMT8H`) from any GPU-dirty ColorTarget before clearing its ownership
        // on a 24-bit Z clear (`FBMSK=0xFF00_0000` / `PSMCT24`).
        if !full_word_overwrite
            && z_mask.intersects(self.page_table.gpu_dirty_mask())
            && self
                .resolve_gpu_dirty_pages_to_edram(z_mask, CpuReadbackReason::FormatSwitch)
                .is_err()
        {
            return false;
        }

        // Clear stale `ColorTarget` GPU ownership on overwritten depth pages (Guardrail #1).
        self.page_table
            .clear_color_ownership_on_depth_clear(z_mask, full_word_overwrite);
        for ct in self.color_targets.values_mut() {
            ct.dirty_pages.subtract_assign(z_mask);
        }

        if self
            .ensure_depth_target(dst_fbp, clip_w, clip_h, z_fbw, z_psm)
            .is_err()
        {
            return false;
        }
        let record_ok = self
            .depth_targets
            .get(&dst_fbp)
            .is_some_and(|dt| dt.record_clear_depth(&self.ctx, clear_depth).is_ok());
        if !record_ok {
            return false;
        }
        if let Some(dt) = self.depth_targets.get_mut(&dst_fbp) {
            dt.fbw = z_fbw;
            dt.z_psm = z_psm;
            dt.dirty_pages.union_assign(z_mask);
            if clear_depth == 0.0 {
                dt.non_zero_pages = PageMask::EMPTY;
                dt.has_upper8_z = false;
            } else {
                dt.non_zero_pages.union_assign(z_mask);
                if z_psm == PixelFormat::Psmz32 && clear_depth > MAX_24BIT_Z_NDC {
                    dt.has_upper8_z = true;
                }
            }
            dt.bump_write_gen();
        }
        self.page_table
            .mark_gpu_depth_written(z_mask, dst_fbp, z_psm);
        self.depth_clear_fast_paths = self.depth_clear_fast_paths.saturating_add(1);

        // Consume the 2nd Sprite vertex without emitting a redundant color draw.
        let _ = self.assembler.vertex_kick_with_options(
            &self.regs,
            xyz_raw,
            has_fog,
            false,
            KickOptions::default(),
        );
        true
    }

    /// Synchronize a `ColorTarget` when its bit-depth format switches or `rt_mask` contains
    /// `cpu_dirty` pages that must be visible beneath the newly queued draw.
    #[allow(clippy::too_many_arguments)]
    fn sync_target_before_draw(
        &mut self,
        fbp: u32,
        fbw: u32,
        fb_psm: PixelFormat,
        min_w: u32,
        min_h: u32,
        rt_mask: PageMask,
        format_depth_switch: bool,
    ) -> Result<(), VulkanGsError> {
        // Resolve any GPU-dirty pages from *other* overlapping targets or prior incompatible format.
        if format_depth_switch {
            if let Some(t) = self.color_targets.get(&fbp) {
                if !t.dirty_pages.is_empty() {
                    let old_dirty = t.dirty_pages;
                    self.resolve_color_target_to_edram(fbp, CpuReadbackReason::FormatSwitch)?;
                    // Re-upload old_dirty pages in the new format below.
                    self.page_table.mark_cpu_written(old_dirty, fb_psm);
                }
            }
        }
        let req_w = min_w.clamp(64, MAX_RENDER_TARGET_DIM);
        let req_h = min_h.clamp(32, MAX_RENDER_TARGET_DIM);
        self.ensure_color_target(fbp, req_w, req_h, fbw, fb_psm)?;
        if let Some(target) = self.color_targets.get_mut(&fbp) {
            target.fbw = fbw;
            target.fb_psm = fb_psm;
        }

        let dirty_to_upload = PageMask(core::array::from_fn(|i| {
            rt_mask.0[i] & self.page_table.cpu_dirty_mask().0[i]
        }));
        if dirty_to_upload.is_empty() {
            return Ok(());
        }

        self.upload_edram_pages_to_color_target(fbp, fbw, fb_psm, dirty_to_upload)?;
        self.page_table.mark_cpu_synced_to_rt(dirty_to_upload, fbp);
        Ok(())
    }

    /// Upload specific `8 KiB` page tiles from `self.edram` into `ColorTarget(fbp)` so CPU writes
    /// remain intact underneath subsequent GPU draws.
    fn upload_edram_pages_to_color_target(
        &mut self,
        fbp: u32,
        fbw: u32,
        fb_psm: PixelFormat,
        pages: PageMask,
    ) -> Result<(), VulkanGsError> {
        let Some((target_w, target_h)) = self.color_targets.get(&fbp).map(|t| (t.width, t.height))
        else {
            return Ok(());
        };
        let (page_w, page_h) = fb_psm.page_size();
        let bw_pixels = fbw.max(1) * 64;
        let pages_per_row = (bw_pixels / page_w).max(1);

        let mut staging_bytes = Vec::new();
        let mut rects: Vec<(u64, u32, u32, u32, u32)> = Vec::new();

        pages.for_each_page(|p| {
            let rel = (p as u32).wrapping_sub(fbp) & (VRAM_PAGES as u32 - 1);
            let tile_x = (rel % pages_per_row) * page_w;
            let tile_y = (rel / pages_per_row) * page_h;
            if tile_x >= target_w || tile_y >= target_h {
                return;
            }
            let copy_w = page_w.min(target_w - tile_x);
            let copy_h = page_h.min(target_h - tile_y);
            let offset = staging_bytes.len() as u64;
            staging_bytes.reserve((copy_w as usize) * (copy_h as usize) * 4);
            for dy in 0..copy_h {
                for dx in 0..copy_w {
                    let raw =
                        self.edram
                            .read_page_pixel_raw(fb_psm, fbp, fbw, tile_x + dx, tile_y + dy);
                    let rgba32 = match fb_psm {
                        PixelFormat::Psmct32 | PixelFormat::Psmz32 => raw,
                        PixelFormat::Psmct24 | PixelFormat::Psmz24 => {
                            // Preserve upper 8H byte from shared 32-bit word in target alpha.
                            let full_fmt = if matches!(fb_psm, PixelFormat::Psmct24) {
                                PixelFormat::Psmct32
                            } else {
                                PixelFormat::Psmz32
                            };
                            self.edram.read_page_pixel_raw(
                                full_fmt,
                                fbp,
                                fbw,
                                tile_x + dx,
                                tile_y + dy,
                            )
                        }
                        PixelFormat::Psmct16
                        | PixelFormat::Psmct16s
                        | PixelFormat::Psmz16
                        | PixelFormat::Psmz16s => expand_rgb5551_to_rgba32(raw as u16),
                        _ => 0,
                    };
                    staging_bytes.extend_from_slice(&rgba32.to_le_bytes());
                }
            }
            rects.push((offset, tile_x, tile_y, copy_w, copy_h));
        });

        if rects.is_empty() {
            return Ok(());
        }

        let req_bytes = staging_bytes.len() as u64;
        if self.ctx.is_cmd_open() && !self.can_fit_rt_upload(req_bytes) {
            self.submit_open_cmd_and_cleanup(VkSubmitReason::Flush)?;
        }
        let base_off = self.rt_upload_cursor;
        let end_off = base_off.saturating_add(req_bytes);
        self.ensure_rt_upload_buffer(end_off)?;
        if let Some(ref mut buf) = self.rt_upload_buf {
            buf.write_bytes_at(base_off, &staging_bytes)?;
        }
        self.rt_upload_cursor = align_up_u64(end_off, 16);
        let src_buf = self
            .rt_upload_buf
            .as_ref()
            .ok_or_else(|| VulkanGsError::Allocation("rt upload buffer missing".to_owned()))?
            .buffer;
        let target = &self.color_targets[&fbp];
        self.ctx.record_into_cmd(|device, cmd| {
            target.cmd_upload_rects_from_buffer(device, cmd, src_buf, base_off, &rects);
            Ok(())
        })?;
        if let Some(target) = self.color_targets.get_mut(&fbp) {
            target.bump_write_gen();
            for &(_, x, y, w, h) in &rects {
                if w > 0 && h > 0 {
                    target.mark_dirty_since_snap([x, y, x + w - 1, y + h - 1]);
                }
            }
        }
        Ok(())
    }

    /// Synchronize a `DepthTarget` when its `(z_psm, fbw)` switches, `z_mask` overlaps a
    /// GPU-dirty `ColorTarget`, or `z_mask` contains `depth_cpu_dirty` pages that must be
    /// uploaded from `self.edram` before the newly queued draw reads or writes depth.
    #[allow(clippy::too_many_arguments)]
    fn sync_depth_target_before_draw(
        &mut self,
        zbp: u32,
        fbw: u32,
        z_psm: PixelFormat,
        min_w: u32,
        min_h: u32,
        z_mask: PageMask,
        z_format_switch: bool,
    ) -> Result<(), VulkanGsError> {
        if z_mask.intersects(self.page_table.gpu_dirty_mask()) {
            self.resolve_gpu_dirty_pages_to_edram(z_mask, CpuReadbackReason::FormatSwitch)?;
        }
        if z_format_switch {
            if let Some(old_dirty) = self.depth_targets.get(&zbp).map(|dt| dt.dirty_pages) {
                if !old_dirty.is_empty() {
                    self.resolve_depth_target_to_edram(zbp, CpuReadbackReason::FormatSwitch)?;
                }
                self.page_table
                    .mark_depth_cpu_dirty(old_dirty.union(z_mask));
            } else {
                self.page_table.mark_depth_cpu_dirty(z_mask);
            }
        }
        let (page_w, page_h) = z_psm.page_size();
        let align_dim = |val: u32, step: u32| -> u32 {
            let aligned = val.max(step).div_ceil(step).saturating_mul(step);
            aligned.clamp(step, MAX_RENDER_TARGET_DIM)
        };
        let req_w = align_dim(min_w, page_w);
        let req_h = align_dim(min_h, page_h);
        // Guardrail #3: `ensure_depth_target` preserves `depth_cpu_dirty` across initial creation
        // and target growth so all dirty tiles in `z_mask` upload below.
        self.ensure_depth_target(zbp, req_w, req_h, fbw, z_psm)?;
        if let Some(dt) = self.depth_targets.get_mut(&zbp) {
            dt.fbw = fbw;
            dt.z_psm = z_psm;
        }

        let dirty_to_upload = PageMask(core::array::from_fn(|i| {
            z_mask.0[i] & self.page_table.depth_cpu_dirty_mask().0[i]
        }));
        if dirty_to_upload.is_empty() {
            return Ok(());
        }

        let uploaded_full =
            self.upload_edram_pages_to_depth_target(zbp, fbw, z_psm, dirty_to_upload)?;
        self.page_table
            .mark_cpu_synced_to_depth(uploaded_full, zbp, z_psm);
        Ok(())
    }

    /// Upload specific `8 KiB` depth page tiles from `self.edram` into `DepthTarget(zbp)` as
    /// `D32_SFLOAT` via `z_to_ndc`, returning the mask of pages completely covered and synced.
    fn upload_edram_pages_to_depth_target(
        &mut self,
        zbp: u32,
        fbw: u32,
        z_psm: PixelFormat,
        pages: PageMask,
    ) -> Result<PageMask, VulkanGsError> {
        let Some((target_w, target_h)) = self.depth_targets.get(&zbp).map(|t| (t.width, t.height))
        else {
            return Ok(PageMask::EMPTY);
        };
        let (page_w, page_h) = z_psm.page_size();
        let bw_pixels = fbw.max(1) * 64;
        let pages_per_row = (bw_pixels / page_w).max(1);

        let mut staging_bytes = Vec::new();
        let mut rects: Vec<(u64, u32, u32, u32, u32)> = Vec::new();
        let mut uploaded_full = PageMask::EMPTY;
        let mut uploaded_nonzero = PageMask::EMPTY;
        let mut uploaded_zero = PageMask::EMPTY;
        let mut uploaded_upper8 = false;

        pages.for_each_page(|p| {
            let rel = (p as u32).wrapping_sub(zbp) & (VRAM_PAGES as u32 - 1);
            let tile_x = (rel % pages_per_row) * page_w;
            let tile_y = (rel / pages_per_row) * page_h;
            if tile_x >= target_w || tile_y >= target_h {
                return;
            }
            let copy_w = page_w.min(target_w - tile_x);
            let copy_h = page_h.min(target_h - tile_y);
            let offset = staging_bytes.len() as u64;
            staging_bytes.reserve((copy_w as usize) * (copy_h as usize) * 4);
            let mut page_nonzero = false;
            for dy in 0..copy_h {
                for dx in 0..copy_w {
                    let raw =
                        self.edram
                            .read_page_pixel_raw(z_psm, zbp, fbw, tile_x + dx, tile_y + dy);
                    let ndc = z_to_ndc(raw, z_psm);
                    if ndc != 0.0 {
                        page_nonzero = true;
                        if z_psm == PixelFormat::Psmz32 && ndc > MAX_24BIT_Z_NDC {
                            uploaded_upper8 = true;
                        }
                    }
                    staging_bytes.extend_from_slice(&ndc.to_le_bytes());
                }
            }
            rects.push((offset, tile_x, tile_y, copy_w, copy_h));
            if copy_w == page_w && copy_h == page_h {
                uploaded_full.set(p);
                if page_nonzero {
                    uploaded_nonzero.set(p);
                } else {
                    uploaded_zero.set(p);
                }
            } else if page_nonzero {
                uploaded_nonzero.set(p);
            }
        });

        if rects.is_empty() {
            return Ok(PageMask::EMPTY);
        }

        let req_bytes = staging_bytes.len() as u64;
        if self.ctx.is_cmd_open() && !self.can_fit_rt_upload(req_bytes) {
            self.submit_open_cmd_and_cleanup(VkSubmitReason::Flush)?;
        }
        let base_off = self.rt_upload_cursor;
        let end_off = base_off.saturating_add(req_bytes);
        self.ensure_rt_upload_buffer(end_off)?;
        if let Some(ref mut buf) = self.rt_upload_buf {
            buf.write_bytes_at(base_off, &staging_bytes)?;
        }
        self.rt_upload_cursor = align_up_u64(end_off, 16);
        let src_buf = self
            .rt_upload_buf
            .as_ref()
            .ok_or_else(|| VulkanGsError::Allocation("rt upload buffer missing".to_owned()))?
            .buffer;
        let target = &self.depth_targets[&zbp];
        self.ctx.record_into_cmd(|device, cmd| {
            target.cmd_upload_rects_from_buffer(device, cmd, src_buf, base_off, &rects);
            Ok(())
        })?;
        if let Some(target) = self.depth_targets.get_mut(&zbp) {
            target.non_zero_pages.subtract_assign(uploaded_zero);
            target.non_zero_pages.union_assign(uploaded_nonzero);
            if uploaded_upper8 {
                target.has_upper8_z = true;
            }
            target.bump_write_gen();
        }
        Ok(uploaded_full)
    }

    /// Return `true` iff every `8 KiB` page in `mask` is provably all-zero bytes (`0x0000_0000`)
    /// across both `edram` and active GPU targets (either virgin VRAM or a zero-cleared
    /// `DepthTarget` page with no prior non-depth writes).
    fn all_pages_provably_zero(&self, mask: PageMask) -> bool {
        if self.page_table.all_pages_virgin(mask) {
            return true;
        }
        if mask.intersects(self.page_table.cpu_dirty_mask())
            || mask.intersects(self.page_table.gpu_dirty_mask())
            || mask.intersects(self.page_table.depth_cpu_dirty_mask())
            || mask.intersects(self.page_table.non_depth_written_mask())
        {
            return false;
        }
        let mut ok = true;
        mask.for_each_page(|p| {
            let st = self.page_table.page(p);
            let zbp = if st.depth_gpu_dirty {
                u32::from(st.owner_zbp)
            } else if st.write_epoch != 0 {
                u32::from(st.coherent_zbp)
            } else {
                return;
            };
            if !self
                .depth_targets
                .get(&zbp)
                .is_some_and(|dt| !dt.non_zero_pages.contains(p))
            {
                ok = false;
            }
        });
        ok
    }

    /// Cached palette snapshot avoiding redundant 256-entry CLUT hashing across consecutive sprites.
    fn resolve_palette_cached(
        &mut self,
        tex0: crate::regs::Tex0Reg,
        texa: crate::regs::TexAReg,
        is_idtex4: bool,
    ) -> ResolvedPalette {
        let key = (tex0.0, texa.0, is_idtex4, self.clut_epoch);
        if let Some((cached_key, ref pal)) = self.cached_palette {
            if cached_key == key {
                return pal.clone();
            }
        }
        let pal = ResolvedPalette::from_clut(tex0, texa, &self.clut, is_idtex4);
        self.cached_palette = Some((key, pal.clone()));
        pal
    }

    /// Resolve every mip level `0..=active_mxl` (or detect a zero-CPU-readback GPU Channel Shuffle)
    /// and return `(tex_binding_id, max_tex_alpha, Option<ShuffleDrawState>, Option<TexAReg>)`.
    #[allow(clippy::type_complexity)]
    fn prepare_texture_chain_for_context(
        &mut self,
        ctxt: usize,
        dst_fbp: u32,
        eff_prim: crate::regs::PrimReg,
        prim_verts: &[crate::raster::GsVertex],
    ) -> Result<(u32, u8, Option<ShuffleDrawState>, Option<TexAReg>), VulkanGsError> {
        let ctx_regs = self.regs.ctx[ctxt];
        let tex0 = ctx_regs.tex0;
        let tex1 = ctx_regs.tex1;
        let texa = self.regs.texa;
        let prim_type = self.assembler.prim_type();
        let Some(tex_fmt) = PixelFormat::from_raw(tex0.psm_raw()) else {
            let dummy = self.tex_cache.dummy_view();
            return Ok((
                self.tex_cache
                    .register_batch_binding([dummy; MAX_MIP_LEVELS]),
                0xFF,
                None,
                None,
            ));
        };

        let active_mxl = if (2..=5).contains(&tex1.mmin()) {
            tex1.mxl().min(6)
        } else {
            0
        };

        let rt_fmt_ok = |fb_psm: PixelFormat| -> bool {
            match tex_fmt {
                PixelFormat::Psmct32 => fb_psm == PixelFormat::Psmct32,
                PixelFormat::Psmct24 => {
                    matches!(fb_psm, PixelFormat::Psmct32 | PixelFormat::Psmct24)
                }
                _ => false,
            }
        };

        // Compute total mip page footprint and worst-case staging bytes across `0..=active_mxl`.
        // When a `PSMCT32`/`PSMCT24` mip level targets an existing same-stride RT and all sampled
        // texels (including bilinear `±1` taps and `CLAMP` wrap modes) are proven inside the
        // bounded GPU-copyable window (`rt_w x rt_h` or page-aligned `+64 x +32` overflow),
        // tighten its hazard mask to the exact touched pages so unrelated targets do not trigger
        // false mid-batch flushes / RP breaks.
        let mut union_hazard_mask = PageMask::EMPTY;
        let mut worst_case_upload_bytes = 0usize;
        let mut level_masks = [PageMask::EMPTY; MAX_MIP_LEVELS];
        for lvl in 0..=active_mxl {
            let mip = mip_level_info(&ctx_regs, lvl);
            let full_mask =
                compute_page_mask(mip.tbp, mip.tbw, tex_fmt, 0, 0, mip.width, mip.height);
            level_masks[usize::from(lvl)] = full_mask;

            let hazard_mask = if matches!(tex_fmt, PixelFormat::Psmct32 | PixelFormat::Psmct24)
                && (mip.tbp & (BLOCKS_PER_PAGE - 1)) == 0
            {
                let fbp = mip.tbp / BLOCKS_PER_PAGE;
                match self.color_targets.get(&fbp) {
                    Some(t) if rt_fmt_ok(t.fb_psm) && t.fbw == mip.tbw => {
                        let fbw = t.fbw.max(1);
                        let can_wrap =
                            t.width == fbw * 64 && t.height >= 32 && (t.height & 31) == 0;
                        let max_w = if can_wrap { t.width + 64 } else { t.width };
                        let max_h = if can_wrap { t.height + 32 } else { t.height };
                        if let Some((cw, ch)) = prove_sampled_texels_bounds(
                            prim_type, eff_prim, &ctx_regs, prim_verts, lvl, mip.width, mip.height,
                            t.width, t.height, max_w, max_h,
                        ) {
                            compute_page_mask(mip.tbp, mip.tbw, tex_fmt, 0, 0, cw, ch)
                        } else {
                            full_mask
                        }
                    }
                    _ => full_mask,
                }
            } else {
                full_mask
            };
            union_hazard_mask.union_assign(hazard_mask);
            worst_case_upload_bytes = worst_case_upload_bytes
                .saturating_add((mip.width as usize) * (mip.height as usize) * 4);
        }

        // Record pending batch into the open command buffer (NO `vkQueueSubmit`) if:
        // (1) Tex-in-RT mid-batch hazard (`union_hazard_mask` overlaps `batch_write_pages`), OR
        // (2) Pending staging buffer would exceed `MAX_STAGING_UPLOAD_BYTES`.
        // Note: A `self_sample` Channel Shuffle (`src_fbp == dst_fbp`) records prior draws if needed
        // so `page_table` reflects GPU ownership before detection!
        if union_hazard_mask.intersects(self.batch_write_pages)
            || self
                .tex_cache
                .pending_upload_bytes_len()
                .saturating_add(worst_case_upload_bytes)
                > MAX_STAGING_UPLOAD_BYTES
        {
            self.record_pending_batch()?;
        }

        // Pre-detect GPU Shader-Folded Channel Shuffle (`PSMT8H`/`PSMT8`/`PSMCT16` over 32-bit RT)
        // BEFORE any CPU eDRAM readback occurs (`0` CPU readbacks!).
        if active_mxl == 0 {
            if let Some(shuffle) = detect_channel_shuffle(
                prim_type,
                tex0,
                tex1,
                texa,
                tex_fmt,
                level_masks[0],
                dst_fbp,
                &self.page_table,
                &self.color_targets,
            ) {
                let dummy = self.tex_cache.dummy_view();
                let mut views = [dummy; MAX_MIP_LEVELS];
                let max_tex_alpha = match shuffle.mode {
                    ChannelShuffleMode::Psmt8h | ChannelShuffleMode::Psmt8 => {
                        let pal = self.resolve_palette_cached(tex0, texa, false);
                        let clut_view = self.clut_pool.prepare_clut(
                            &mut self.ctx,
                            &pal,
                            self.phase_id,
                            self.submit_epoch,
                        )?;
                        views[1] = clut_view;
                        pal.max_alpha
                    }
                    ChannelShuffleMode::Psmct16 => texa.ta0().max(texa.ta1()),
                };
                self.batch_read_pages.union_assign(level_masks[0]);
                let id = self.tex_cache.register_batch_binding(views);
                return Ok((id, max_tex_alpha, Some(shuffle), None));
            }
        }

        // Snapshot active CLUT once for paletted formats (shared across all mip levels).
        let palette = match tex_fmt {
            PixelFormat::Psmt8 | PixelFormat::Psmt8h => {
                Some(self.resolve_palette_cached(tex0, texa, false))
            }
            PixelFormat::Psmt4 | PixelFormat::Psmt4hl | PixelFormat::Psmt4hh => {
                Some(self.resolve_palette_cached(tex0, texa, true))
            }
            _ => None,
        };
        let clut_hash = palette.as_ref().map_or(0, |p| p.hash);
        let texa_key = if palette.is_some() {
            0
        } else {
            encode_texa_key(tex_fmt, texa)
        };

        let mut views = [self.tex_cache.dummy_view(); MAX_MIP_LEVELS];
        let mut max_tex_alpha = 0u8;
        let mut effective_read_mask = PageMask::EMPTY;
        let mut psmct24_texa_expand: Option<TexAReg> = None;
        for lvl in 0..=active_mxl {
            let mip = mip_level_info(&ctx_regs, lvl);
            let level_mask = level_masks[usize::from(lvl)];
            let key = TexCacheKey {
                tbp: mip.tbp,
                tbw: mip.tbw,
                psm: tex_fmt,
                width: mip.width,
                height: mip.height,
                clut_hash,
                texa_key,
            };

            let mut used_fast_rt_copy = false;
            let mut edram_key = key;
            let mut edram_mask = level_mask;
            if level_mask.intersects(self.page_table.gpu_dirty_mask()) {
                enum RtCopyPlan {
                    FastCopy {
                        spec: RtCopySpec,
                        copy_w: u32,
                        copy_h: u32,
                        copy_mask: PageMask,
                    },
                    CleanEdramSubrect {
                        copy_w: u32,
                        copy_h: u32,
                        copy_mask: PageMask,
                    },
                    FallbackEdram(TexInRtReason),
                }

                let plan = if !matches!(tex_fmt, PixelFormat::Psmct32 | PixelFormat::Psmct24) {
                    RtCopyPlan::FallbackEdram(TexInRtReason::FmtMismatch)
                } else if (mip.tbp & (BLOCKS_PER_PAGE - 1)) != 0 {
                    RtCopyPlan::FallbackEdram(TexInRtReason::SubpageTbp)
                } else {
                    let fbp = mip.tbp / BLOCKS_PER_PAGE;
                    match self.color_targets.get(&fbp) {
                        None => RtCopyPlan::FallbackEdram(TexInRtReason::DifferentFbp),
                        Some(t) if !rt_fmt_ok(t.fb_psm) => {
                            RtCopyPlan::FallbackEdram(TexInRtReason::FmtMismatch)
                        }
                        Some(t) if t.fbw != mip.tbw => {
                            RtCopyPlan::FallbackEdram(TexInRtReason::BwMismatch)
                        }
                        Some(t) => {
                            let fbw = t.fbw.max(1);
                            let can_wrap =
                                t.width == fbw * 64 && t.height >= 32 && (t.height & 31) == 0;
                            let max_w = if can_wrap { t.width + 64 } else { t.width };
                            let max_h = if can_wrap { t.height + 32 } else { t.height };
                            let bounded = if t.width >= mip.width && t.height >= mip.height {
                                Some((mip.width, mip.height))
                            } else {
                                prove_sampled_texels_bounds(
                                    prim_type, eff_prim, &ctx_regs, prim_verts, lvl, mip.width,
                                    mip.height, t.width, t.height, max_w, max_h,
                                )
                            };
                            match bounded {
                                None => RtCopyPlan::FallbackEdram(TexInRtReason::DimExceedsRt),
                                Some((copy_w, copy_h))
                                    if copy_w <= t.width && copy_h <= t.height =>
                                {
                                    let copy_mask = compute_page_mask(
                                        mip.tbp, mip.tbw, tex_fmt, 0, 0, copy_w, copy_h,
                                    );
                                    if !copy_mask.intersects(self.page_table.gpu_dirty_mask()) {
                                        RtCopyPlan::CleanEdramSubrect {
                                            copy_w,
                                            copy_h,
                                            copy_mask,
                                        }
                                    } else if self
                                        .page_table
                                        .pages_coherent_or_virgin_for_rt(copy_mask, fbp, tex_fmt)
                                    {
                                        RtCopyPlan::FastCopy {
                                            spec: RtCopySpec {
                                                primary_image: t.image,
                                                primary_write_gen: t.write_gen,
                                                primary_rects: [
                                                    RtCopyRect {
                                                        src_x: 0,
                                                        src_y: 0,
                                                        dst_x: 0,
                                                        dst_y: 0,
                                                        width: copy_w,
                                                        height: copy_h,
                                                    },
                                                    RtCopyRect::default(),
                                                ],
                                                primary_count: 1,
                                                sibling_image: None,
                                                sibling_write_gen: 0,
                                                sibling_rects: [RtCopyRect::default(); 3],
                                                sibling_count: 0,
                                                clear_zero_first: false,
                                            },
                                            copy_w,
                                            copy_h,
                                            copy_mask,
                                        }
                                    } else {
                                        RtCopyPlan::FallbackEdram(TexInRtReason::PartialOwner)
                                    }
                                }
                                Some((copy_w, copy_h)) => {
                                    // Bounded PS2 `64x32` page-wrapped GPU RT copy (`<= rt_w+64 x rt_h+32`).
                                    debug_assert!(can_wrap);
                                    let extra_w = copy_w.saturating_sub(t.width);
                                    let extra_h = copy_h.saturating_sub(t.height);
                                    debug_assert!(extra_w <= 64 && extra_h <= 32);
                                    let rt_rows = t.height / 32;
                                    let sibling_fbp =
                                        (fbp + rt_rows * fbw) & (VRAM_PAGES as u32 - 1);
                                    let primary_mask = compute_page_mask(
                                        fbp * BLOCKS_PER_PAGE,
                                        fbw,
                                        tex_fmt,
                                        0,
                                        0,
                                        t.width,
                                        t.height,
                                    );
                                    let mut sibling_mask = PageMask::EMPTY;
                                    if extra_w > 0 {
                                        sibling_mask.set(sibling_fbp as usize);
                                    }
                                    if extra_h > 0 {
                                        for px in 0..fbw {
                                            sibling_mask.set(
                                                ((sibling_fbp + px) as usize) & (VRAM_PAGES - 1),
                                            );
                                        }
                                    }
                                    if extra_w > 0 && extra_h > 0 {
                                        sibling_mask
                                            .set(((sibling_fbp + fbw) as usize) & (VRAM_PAGES - 1));
                                    }
                                    let copy_mask = primary_mask.union(sibling_mask);
                                    debug_assert_eq!(
                                        copy_mask,
                                        compute_page_mask(
                                            mip.tbp, mip.tbw, tex_fmt, 0, 0, copy_w, copy_h
                                        )
                                    );

                                    if !copy_mask.intersects(self.page_table.gpu_dirty_mask()) {
                                        RtCopyPlan::CleanEdramSubrect {
                                            copy_w,
                                            copy_h,
                                            copy_mask,
                                        }
                                    } else if !self.page_table.pages_coherent_or_virgin_for_rt(
                                        primary_mask,
                                        fbp,
                                        tex_fmt,
                                    ) {
                                        RtCopyPlan::FallbackEdram(TexInRtReason::PartialOwner)
                                    } else {
                                        // Primary regions: main body + optional right-upper page wrap.
                                        let mut primary_rects = [RtCopyRect::default(); 2];
                                        primary_rects[0] = RtCopyRect {
                                            src_x: 0,
                                            src_y: 0,
                                            dst_x: 0,
                                            dst_y: 0,
                                            width: t.width,
                                            height: t.height,
                                        };
                                        let mut primary_count = 1u8;
                                        if extra_w > 0 && t.height > 32 {
                                            primary_rects[1] = RtCopyRect {
                                                src_x: 0,
                                                src_y: 32,
                                                dst_x: t.width,
                                                dst_y: 0,
                                                width: extra_w,
                                                height: t.height - 32,
                                            };
                                            primary_count = 2;
                                        }

                                        if self.all_pages_provably_zero(sibling_mask) {
                                            // Case S1: overflow pages are provably all-zero VRAM (virgin or zero-cleared Z).
                                            RtCopyPlan::FastCopy {
                                                spec: RtCopySpec {
                                                    primary_image: t.image,
                                                    primary_write_gen: t.write_gen,
                                                    primary_rects,
                                                    primary_count,
                                                    sibling_image: None,
                                                    sibling_write_gen: 0,
                                                    sibling_rects: [RtCopyRect::default(); 3],
                                                    sibling_count: 0,
                                                    clear_zero_first: true,
                                                },
                                                copy_w,
                                                copy_h,
                                                copy_mask,
                                            }
                                        } else if sibling_fbp != fbp
                                            && self.page_table.pages_coherent_or_virgin_for_rt(
                                                sibling_mask,
                                                sibling_fbp,
                                                tex_fmt,
                                            )
                                        {
                                            // Case S2: overflow pages live in a coherent sibling `ColorTarget`.
                                            match self.color_targets.get(&sibling_fbp) {
                                                Some(sib)
                                                    if rt_fmt_ok(sib.fb_psm)
                                                        && sib.fbw == fbw
                                                        && (extra_w == 0
                                                            || (sib.width >= extra_w
                                                                && sib.height >= 32))
                                                        && (extra_h == 0
                                                            || (sib.width >= t.width
                                                                && sib.height >= extra_h))
                                                        && (extra_w == 0
                                                            || extra_h == 0
                                                            || (sib.width >= extra_w
                                                                && sib.height >= 32 + extra_h)) =>
                                                {
                                                    let mut sib_rects = [RtCopyRect::default(); 3];
                                                    let mut sib_count = 0usize;
                                                    if extra_w > 0 {
                                                        // Right-lower `[rt_w..req_w, rt_h-32..rt_h)` -> `sib[0..extra_w, 0..32)`
                                                        sib_rects[sib_count] = RtCopyRect {
                                                            src_x: 0,
                                                            src_y: 0,
                                                            dst_x: t.width,
                                                            dst_y: t.height - 32,
                                                            width: extra_w,
                                                            height: 32,
                                                        };
                                                        sib_count += 1;
                                                    }
                                                    if extra_h > 0 {
                                                        // Bottom `[0..rt_w, rt_h..req_h)` -> `sib[0..rt_w, 0..extra_h)`
                                                        sib_rects[sib_count] = RtCopyRect {
                                                            src_x: 0,
                                                            src_y: 0,
                                                            dst_x: 0,
                                                            dst_y: t.height,
                                                            width: t.width,
                                                            height: extra_h,
                                                        };
                                                        sib_count += 1;
                                                    }
                                                    if extra_w > 0 && extra_h > 0 {
                                                        // Bottom-right corner `[rt_w..req_w, rt_h..req_h)` -> `sib[0..extra_w, 32..32+extra_h)`
                                                        sib_rects[sib_count] = RtCopyRect {
                                                            src_x: 0,
                                                            src_y: 32,
                                                            dst_x: t.width,
                                                            dst_y: t.height,
                                                            width: extra_w,
                                                            height: extra_h,
                                                        };
                                                        sib_count += 1;
                                                    }
                                                    RtCopyPlan::FastCopy {
                                                        spec: RtCopySpec {
                                                            primary_image: t.image,
                                                            primary_write_gen: t.write_gen,
                                                            primary_rects,
                                                            primary_count,
                                                            sibling_image: Some(sib.image),
                                                            sibling_write_gen: sib.write_gen,
                                                            sibling_rects: sib_rects,
                                                            sibling_count: sib_count as u8,
                                                            clear_zero_first: false,
                                                        },
                                                        copy_w,
                                                        copy_h,
                                                        copy_mask,
                                                    }
                                                }
                                                _ => RtCopyPlan::FallbackEdram(
                                                    TexInRtReason::DimExceedsRt,
                                                ),
                                            }
                                        } else {
                                            RtCopyPlan::FallbackEdram(TexInRtReason::DimExceedsRt)
                                        }
                                    }
                                }
                            }
                        }
                    }
                };

                match plan {
                    RtCopyPlan::FastCopy {
                        spec,
                        copy_w,
                        copy_h,
                        copy_mask,
                    } => {
                        // Raw `PSMCT32` copy shared across `PSMCT32` and shader-expanded `PSMCT24`.
                        let copy_key = TexCacheKey {
                            psm: PixelFormat::Psmct32,
                            texa_key: 0,
                            width: copy_w,
                            height: copy_h,
                            ..key
                        };
                        let digest = self.page_table.epoch_digest(copy_mask);
                        let (view, ma) = self.tex_cache.prepare_from_rt_copy(
                            &mut self.ctx,
                            spec,
                            copy_key,
                            copy_mask,
                            digest,
                            self.phase_id,
                            self.submit_epoch,
                        )?;
                        views[usize::from(lvl)] = view;
                        if tex_fmt == PixelFormat::Psmct24 {
                            psmct24_texa_expand = Some(texa);
                            max_tex_alpha = max_tex_alpha.max(texa.ta0());
                        } else {
                            max_tex_alpha = max_tex_alpha.max(ma);
                        }
                        effective_read_mask.union_assign(copy_mask);
                        used_fast_rt_copy = true;
                    }
                    RtCopyPlan::CleanEdramSubrect {
                        copy_w,
                        copy_h,
                        copy_mask,
                    } => {
                        edram_key = TexCacheKey {
                            width: copy_w,
                            height: copy_h,
                            ..key
                        };
                        edram_mask = copy_mask;
                    }
                    RtCopyPlan::FallbackEdram(tex_rt_reason) => {
                        let diag = (self.profile_timing
                            && tracing::enabled!(target: "ps2_gs::tex_rt", tracing::Level::DEBUG))
                        .then(|| {
                            let clamp = ctx_regs.clamp;
                            let bilinear = if lvl == 0 {
                                tex1.mmag() != 0 || matches!(tex1.mmin(), 1 | 4 | 5)
                            } else {
                                matches!(tex1.mmin(), 4 | 5)
                            };
                            let uv_bounds = compute_level_texel_bounds(
                                prim_type,
                                eff_prim,
                                &ctx_regs,
                                prim_verts,
                                u32::from(lvl),
                                mip.width,
                                mip.height,
                            );
                            TexRtDiagInfo {
                                tex_fmt,
                                tbp: mip.tbp,
                                tbw: mip.tbw,
                                dst_fbp,
                                prim_type,
                                fst: eff_prim.fst(),
                                active_mxl,
                                lvl,
                                bilinear,
                                mip_w: mip.width,
                                mip_h: mip.height,
                                wms: clamp.wms(),
                                wmt: clamp.wmt(),
                                minu: clamp.minu(),
                                maxu: clamp.maxu(),
                                minv: clamp.minv(),
                                maxv: clamp.maxv(),
                                uv_bounds,
                                level_mask,
                            }
                        });
                        self.resolve_gpu_dirty_pages_to_edram_with_tex_reason(
                            level_mask,
                            CpuReadbackReason::TexInRtCrossFmt,
                            Some(tex_rt_reason),
                            diag,
                        )?;
                    }
                }
            }

            if !used_fast_rt_copy {
                // Depth-as-Texture Stage 1: before reading `edram_mask` from `self.edram`, check
                // for conflicting GPU-dirty depth pages. First tighten overly-wide power-of-two
                // mip bounds (e.g. `OSDSYS` sampling `640x224` `FBP=70` as `1024x256` adjacent to
                // `ZBP=140`) so untouched sibling depth pages never cause spurious readbacks.
                if self
                    .page_table
                    .intersects_conflicting_depth_gpu_dirty(edram_mask, tex_fmt)
                {
                    if let Some((tight_w, tight_h)) = prove_sampled_texels_bounds(
                        prim_type, eff_prim, &ctx_regs, prim_verts, lvl, mip.width, mip.height, 1,
                        1, mip.width, mip.height,
                    ) {
                        if tight_w < edram_key.width || tight_h < edram_key.height {
                            let tight_mask = compute_page_mask(
                                mip.tbp, mip.tbw, tex_fmt, 0, 0, tight_w, tight_h,
                            );
                            if !self
                                .page_table
                                .intersects_conflicting_depth_gpu_dirty(tight_mask, tex_fmt)
                            {
                                edram_key = TexCacheKey {
                                    width: tight_w,
                                    height: tight_h,
                                    ..edram_key
                                };
                                edram_mask = tight_mask;
                            }
                        }
                    }
                    if self
                        .page_table
                        .intersects_conflicting_depth_gpu_dirty(edram_mask, tex_fmt)
                    {
                        self.resolve_gpu_dirty_depth_pages_to_edram(
                            edram_mask,
                            Some(tex_fmt),
                            CpuReadbackReason::DepthAsTex,
                        )?;
                    }
                }
                let digest = self.page_table.epoch_digest(edram_mask);
                let (view, ma) = self.tex_cache.prepare_from_edram(
                    &mut self.ctx,
                    &self.edram,
                    edram_key,
                    edram_mask,
                    digest,
                    texa,
                    palette.as_ref(),
                    self.phase_id,
                    self.submit_epoch,
                )?;
                views[usize::from(lvl)] = view;
                max_tex_alpha = max_tex_alpha.max(ma);
                effective_read_mask.union_assign(edram_mask);
            }
        }

        self.batch_read_pages.union_assign(effective_read_mask);
        Ok((
            self.tex_cache.register_batch_binding(views),
            max_tex_alpha,
            None,
            psmct24_texa_expand,
        ))
    }

    /// Resolve every GPU-dirty `ColorTarget` owning pages inside `mask` back into `self.edram`.
    fn resolve_gpu_dirty_pages_to_edram(
        &mut self,
        mask: PageMask,
        reason: CpuReadbackReason,
    ) -> Result<(), VulkanGsError> {
        self.resolve_gpu_dirty_pages_to_edram_with_tex_reason(mask, reason, None, None)
    }

    fn resolve_gpu_dirty_pages_to_edram_with_tex_reason(
        &mut self,
        mask: PageMask,
        reason: CpuReadbackReason,
        tex_rt_reason: Option<TexInRtReason>,
        diag: Option<TexRtDiagInfo>,
    ) -> Result<(), VulkanGsError> {
        let (owners, len) = self.page_table.gpu_dirty_owners(mask);
        for &owner in &owners[..len] {
            self.resolve_color_target_to_edram_with_tex_reason(
                u32::from(owner),
                reason,
                tex_rt_reason,
                diag,
            )?;
        }
        Ok(())
    }

    /// Read back a GPU-dirty `ColorTarget(fbp)` and swizzle ONLY its `dirty_pages` tiles back
    /// into `self.edram`, preserving untouched sibling pages (e.g. textures sharing page 1 in `14`).
    fn resolve_color_target_to_edram(
        &mut self,
        fbp: u32,
        reason: CpuReadbackReason,
    ) -> Result<(), VulkanGsError> {
        self.resolve_color_target_to_edram_with_tex_reason(fbp, reason, None, None)
    }

    fn resolve_color_target_to_edram_with_tex_reason(
        &mut self,
        fbp: u32,
        reason: CpuReadbackReason,
        tex_rt_reason: Option<TexInRtReason>,
        diag: Option<TexRtDiagInfo>,
    ) -> Result<(), VulkanGsError> {
        if !self.profile_timing || self.in_timed_gpu_op {
            return self.resolve_color_target_to_edram_inner(fbp, reason, tex_rt_reason, diag);
        }
        self.in_timed_gpu_op = true;
        let t0 = std::time::Instant::now();
        let res = self.resolve_color_target_to_edram_inner(fbp, reason, tex_rt_reason, diag);
        self.gpu_work_ns = self
            .gpu_work_ns
            .saturating_add(t0.elapsed().as_nanos() as u64);
        self.in_timed_gpu_op = false;
        res
    }

    fn resolve_color_target_to_edram_inner(
        &mut self,
        fbp: u32,
        reason: CpuReadbackReason,
        tex_rt_reason: Option<TexInRtReason>,
        diag: Option<TexRtDiagInfo>,
    ) -> Result<(), VulkanGsError> {
        let Some((src_image, width, height, fbw, fb_psm, has_32bit_alpha, dirty_pages)) =
            self.color_targets.get(&fbp).map(|t| {
                (
                    t.image,
                    t.width,
                    t.height,
                    t.fbw,
                    t.fb_psm,
                    t.has_32bit_alpha,
                    t.dirty_pages,
                )
            })
        else {
            return Ok(());
        };
        if dirty_pages.is_empty() || width == 0 || height == 0 {
            return Ok(());
        }

        self.tex_cache.cpu_rt_readbacks += 1;
        self.tex_cache.cpu_rb_reasons.record(reason);
        if let Some(tr) = tex_rt_reason {
            self.tex_cache.tex_in_rt_reasons.record(tr);
            if let Some(d) = diag {
                let all_gpu_owned = self.page_table.all_pages_gpu_owned_by(d.level_mask, fbp);
                let all_gpu_or_virgin =
                    self.page_table
                        .pages_coherent_or_virgin_for_rt(d.level_mask, fbp, d.tex_fmt);
                tracing::debug!(
                    target: "ps2_gs::tex_rt",
                    reason = ?tr,
                    fb_psm = ?fb_psm,
                    tex_fmt = ?d.tex_fmt,
                    fbp,
                    tbp = d.tbp,
                    fbw,
                    tbw = d.tbw,
                    dst_fbp = d.dst_fbp,
                    prim = ?d.prim_type,
                    fst = d.fst,
                    mxl = d.active_mxl,
                    lvl = d.lvl,
                    bilinear = d.bilinear,
                    rt_w = width,
                    rt_h = height,
                    mip_w = d.mip_w,
                    mip_h = d.mip_h,
                    wms = d.wms,
                    wmt = d.wmt,
                    minu = d.minu,
                    maxu = d.maxu,
                    minv = d.minv,
                    maxv = d.maxv,
                    uv_bounds = ?d.uv_bounds,
                    all_gpu_owned,
                    all_gpu_or_virgin,
                    "tex_rt fallback readback"
                );
            }
        }
        let staging_bytes = u64::from(width) * u64::from(height) * 4;
        self.ensure_readback_buffer(staging_bytes)?;
        let dst_buf = self
            .readback_buf
            .as_ref()
            .ok_or_else(|| VulkanGsError::Allocation("readback buffer missing".to_owned()))?
            .buffer;

        self.ctx.record_into_cmd(|device, cmd| {
            cmd_image_barrier(
                device,
                cmd,
                src_image,
                vk::ImageAspectFlags::COLOR,
                vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                vk::AccessFlags::COLOR_ATTACHMENT_WRITE,
                vk::AccessFlags::TRANSFER_READ,
                vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
                vk::PipelineStageFlags::TRANSFER,
            );
            let region = vk::BufferImageCopy::default()
                .buffer_offset(0)
                .buffer_row_length(width)
                .buffer_image_height(height)
                .image_subresource(color_subresource_layers())
                .image_offset(vk::Offset3D { x: 0, y: 0, z: 0 })
                .image_extent(vk::Extent3D {
                    width,
                    height,
                    depth: 1,
                });
            // SAFETY: `src_image` is in `TRANSFER_SRC_OPTIMAL` and `dst_buf` fits `staging_bytes`.
            unsafe {
                device.cmd_copy_image_to_buffer(
                    cmd,
                    src_image,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    dst_buf,
                    &[region],
                );
            }
            cmd_image_barrier(
                device,
                cmd,
                src_image,
                vk::ImageAspectFlags::COLOR,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                vk::AccessFlags::TRANSFER_READ,
                vk::AccessFlags::COLOR_ATTACHMENT_READ | vk::AccessFlags::COLOR_ATTACHMENT_WRITE,
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
            );
            Ok(())
        })?;
        self.submit_open_cmd_and_cleanup(VkSubmitReason::Readback)?;

        let raw = self
            .readback_buf
            .as_ref()
            .ok_or_else(|| VulkanGsError::Allocation("readback buffer missing".to_owned()))?
            .read_bytes(staging_bytes as usize)?;

        let write_fmt = if has_32bit_alpha && matches!(fb_psm, PixelFormat::Psmct24) {
            PixelFormat::Psmct32
        } else if has_32bit_alpha && matches!(fb_psm, PixelFormat::Psmz24) {
            PixelFormat::Psmz32
        } else {
            fb_psm
        };

        let (page_w, page_h) = write_fmt.page_size();
        let bw_pixels = fbw.max(1) * 64;
        let pages_per_row = (bw_pixels / page_w).max(1);
        let row_stride = (width as usize) * 4;

        dirty_pages.for_each_page(|p| {
            let rel = (p as u32).wrapping_sub(fbp) & (VRAM_PAGES as u32 - 1);
            let tile_x = (rel % pages_per_row) * page_w;
            let tile_y = (rel / pages_per_row) * page_h;
            if tile_x >= width || tile_y >= height {
                return;
            }
            let copy_w = page_w.min(width - tile_x);
            let copy_h = page_h.min(height - tile_y);
            for dy in 0..copy_h {
                let y = tile_y + dy;
                let row_off = (y as usize) * row_stride;
                for dx in 0..copy_w {
                    let x = tile_x + dx;
                    let off = row_off + (x as usize) * 4;
                    let rgba32 =
                        u32::from_le_bytes([raw[off], raw[off + 1], raw[off + 2], raw[off + 3]]);
                    match write_fmt {
                        PixelFormat::Psmct32 | PixelFormat::Psmz32 => {
                            self.edram
                                .write_page_pixel_raw(write_fmt, fbp, fbw, x, y, rgba32);
                        }
                        PixelFormat::Psmct24 | PixelFormat::Psmz24 => {
                            self.edram.write_page_pixel_raw(
                                write_fmt,
                                fbp,
                                fbw,
                                x,
                                y,
                                rgba32 & 0x00FF_FFFF,
                            );
                        }
                        PixelFormat::Psmct16
                        | PixelFormat::Psmct16s
                        | PixelFormat::Psmz16
                        | PixelFormat::Psmz16s => {
                            let packed = u32::from(pack_rgba32_to_rgb5551(rgba32));
                            self.edram
                                .write_page_pixel_raw(write_fmt, fbp, fbw, x, y, packed);
                        }
                        _ => {}
                    }
                }
            }
        });

        self.page_table
            .mark_gpu_color_resolved_to_cpu(dirty_pages, fbp);
        self.page_table
            .mark_depth_cpu_dirty_preserving_epoch(dirty_pages);
        if let Some(t) = self.color_targets.get_mut(&fbp) {
            t.dirty_pages = PageMask::EMPTY;
            t.has_32bit_alpha = false;
        }
        Ok(())
    }

    /// Resolve every conflicting GPU-dirty `DepthTarget` owning pages inside `mask` back into
    /// `self.edram`. Upper-8-only callers (`PSMT8H`/`PSMT4HL`/`PSMT4HH`) skip `PSMZ24` owners
    /// (Guardrail #2).
    fn resolve_gpu_dirty_depth_pages_to_edram(
        &mut self,
        mask: PageMask,
        fmt_opt: Option<PixelFormat>,
        reason: CpuReadbackReason,
    ) -> Result<(), VulkanGsError> {
        let upper8_only = fmt_opt.is_some_and(tex_cache::is_upper8_only_format);
        let (owners, len) = self.page_table.depth_gpu_dirty_owners(mask);
        for &owner in &owners[..len] {
            let zbp = u32::from(owner);
            if upper8_only
                && self
                    .depth_targets
                    .get(&zbp)
                    .is_some_and(|dt| dt.z_psm == PixelFormat::Psmz24)
            {
                continue;
            }
            self.resolve_depth_target_to_edram(zbp, reason)?;
        }
        Ok(())
    }

    /// Read back a GPU-dirty `DepthTarget(zbp)` (`D32_SFLOAT`) and swizzle ONLY its `dirty_pages`
    /// tiles back into `self.edram` under its active `z_psm`, preserving `[31:24]` (`PSMT8H`) on
    /// `PSMZ24` and logging `G-038` lossy `PSMZ32` (`> 2^24`) readbacks.
    fn resolve_depth_target_to_edram(
        &mut self,
        zbp: u32,
        reason: CpuReadbackReason,
    ) -> Result<(), VulkanGsError> {
        if !self.profile_timing || self.in_timed_gpu_op {
            return self.resolve_depth_target_to_edram_inner(zbp, reason);
        }
        self.in_timed_gpu_op = true;
        let t0 = std::time::Instant::now();
        let res = self.resolve_depth_target_to_edram_inner(zbp, reason);
        self.gpu_work_ns = self
            .gpu_work_ns
            .saturating_add(t0.elapsed().as_nanos() as u64);
        self.in_timed_gpu_op = false;
        res
    }

    fn resolve_depth_target_to_edram_inner(
        &mut self,
        zbp: u32,
        reason: CpuReadbackReason,
    ) -> Result<(), VulkanGsError> {
        let Some((src_image, width, height, fbw, z_psm, dirty_pages)) = self
            .depth_targets
            .get(&zbp)
            .map(|t| (t.image, t.width, t.height, t.fbw, t.z_psm, t.dirty_pages))
        else {
            return Ok(());
        };
        if dirty_pages.is_empty() || width == 0 || height == 0 {
            return Ok(());
        }

        self.tex_cache.cpu_rt_readbacks += 1;
        self.tex_cache.cpu_rb_reasons.record(reason);

        let staging_bytes = u64::from(width) * u64::from(height) * 4;
        self.ensure_readback_buffer(staging_bytes)?;
        let dst_buf = self
            .readback_buf
            .as_ref()
            .ok_or_else(|| VulkanGsError::Allocation("readback buffer missing".to_owned()))?
            .buffer;

        self.ctx.record_into_cmd(|device, cmd| {
            cmd_image_barrier(
                device,
                cmd,
                src_image,
                vk::ImageAspectFlags::DEPTH,
                vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_READ
                    | vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_WRITE,
                vk::AccessFlags::TRANSFER_READ,
                vk::PipelineStageFlags::EARLY_FRAGMENT_TESTS
                    | vk::PipelineStageFlags::LATE_FRAGMENT_TESTS,
                vk::PipelineStageFlags::TRANSFER,
            );
            let region = vk::BufferImageCopy::default()
                .buffer_offset(0)
                .buffer_row_length(width)
                .buffer_image_height(height)
                .image_subresource(depth_subresource_layers())
                .image_offset(vk::Offset3D { x: 0, y: 0, z: 0 })
                .image_extent(vk::Extent3D {
                    width,
                    height,
                    depth: 1,
                });
            // SAFETY: `src_image` is `D32_SFLOAT` in `TRANSFER_SRC_OPTIMAL`, `depth_subresource_layers()`
            // selects the `DEPTH` aspect, and `dst_buf` fits `width * height * 4` bytes.
            unsafe {
                device.cmd_copy_image_to_buffer(
                    cmd,
                    src_image,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    dst_buf,
                    &[region],
                );
            }
            cmd_image_barrier(
                device,
                cmd,
                src_image,
                vk::ImageAspectFlags::DEPTH,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                vk::AccessFlags::TRANSFER_READ,
                vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_READ
                    | vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_WRITE,
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::EARLY_FRAGMENT_TESTS
                    | vk::PipelineStageFlags::LATE_FRAGMENT_TESTS,
            );
            Ok(())
        })?;
        self.submit_open_cmd_and_cleanup(VkSubmitReason::Readback)?;

        let raw = self
            .readback_buf
            .as_ref()
            .ok_or_else(|| VulkanGsError::Allocation("readback buffer missing".to_owned()))?
            .read_bytes(staging_bytes as usize)?;

        let (page_w, page_h) = z_psm.page_size();
        let bw_pixels = fbw.max(1) * 64;
        let pages_per_row = (bw_pixels / page_w).max(1);
        let row_stride = (width as usize) * 4;
        let mut lossy_psmz32_px: u64 = 0;
        let mut max_lossy_z: u32 = 0;

        dirty_pages.for_each_page(|p| {
            let rel = (p as u32).wrapping_sub(zbp) & (VRAM_PAGES as u32 - 1);
            let tile_x = (rel % pages_per_row) * page_w;
            let tile_y = (rel / pages_per_row) * page_h;
            if tile_x >= width || tile_y >= height {
                return;
            }
            let copy_w = page_w.min(width - tile_x);
            let copy_h = page_h.min(height - tile_y);
            for dy in 0..copy_h {
                let y = tile_y + dy;
                let row_off = (y as usize) * row_stride;
                for dx in 0..copy_w {
                    let x = tile_x + dx;
                    let off = row_off + (x as usize) * 4;
                    let d =
                        f32::from_le_bytes([raw[off], raw[off + 1], raw[off + 2], raw[off + 3]]);
                    let d_clamped = if d.is_finite() {
                        d.clamp(0.0, 1.0)
                    } else {
                        0.0
                    };
                    let z_u32 = (f64::from(d_clamped) * 4_294_967_296.0)
                        .round()
                        .clamp(0.0, 4_294_967_295.0) as u32;
                    match z_psm {
                        PixelFormat::Psmz32 => {
                            if z_u32 > 0x0100_0000 {
                                lossy_psmz32_px += 1;
                                max_lossy_z = max_lossy_z.max(z_u32);
                            }
                            self.edram.write_page_pixel_raw(
                                PixelFormat::Psmz32,
                                zbp,
                                fbw,
                                x,
                                y,
                                z_u32,
                            );
                        }
                        PixelFormat::Psmz24 => {
                            self.edram.write_page_pixel_raw(
                                PixelFormat::Psmz24,
                                zbp,
                                fbw,
                                x,
                                y,
                                z_u32 & 0x00FF_FFFF,
                            );
                        }
                        PixelFormat::Psmz16 | PixelFormat::Psmz16s => {
                            self.edram
                                .write_page_pixel_raw(z_psm, zbp, fbw, x, y, z_u32 & 0xFFFF);
                        }
                        _ => {}
                    }
                }
            }
        });

        if lossy_psmz32_px > 0 {
            self.psmz32_lossy_readbacks = self.psmz32_lossy_readbacks.saturating_add(1);
            tracing::debug!(
                target: "ps2_gs::depth",
                zbp,
                fbw,
                width,
                height,
                reason = ?reason,
                lossy_psmz32_px,
                max_lossy_z = format_args!("0x{max_lossy_z:08X}"),
                "G-038: PSMZ32 depth readback contained values > 2^24 (D32_SFLOAT quantization region)"
            );
        }

        self.page_table
            .mark_gpu_depth_resolved_to_cpu(dirty_pages, zbp);
        self.page_table
            .mark_color_cpu_dirty_preserving_epoch(dirty_pages);
        if let Some(dt) = self.depth_targets.get_mut(&zbp) {
            dt.dirty_pages = PageMask::EMPTY;
        }
        Ok(())
    }

    /// Record any queued draws/transfers and submit + fence-wait the open command buffer.
    pub fn flush(&mut self) -> Result<(), VulkanGsError> {
        self.flush_with_base_reason(VkSubmitReason::Flush)
    }

    /// Identical to [`Self::flush`], attributing any resulting Vulkan submit to
    /// [`VkSubmitReason::FrameEnd`].
    pub fn flush_frame_end(&mut self) -> Result<(), VulkanGsError> {
        self.flush_with_base_reason(VkSubmitReason::FrameEnd)
    }

    fn flush_with_base_reason(&mut self, base_reason: VkSubmitReason) -> Result<(), VulkanGsError> {
        if !self.profile_timing || self.in_timed_gpu_op {
            self.record_pending_batch_inner()?;
            return self.submit_open_cmd_and_cleanup(base_reason);
        }
        self.in_timed_gpu_op = true;
        let t0 = std::time::Instant::now();
        let res = self
            .record_pending_batch_inner()
            .and_then(|()| self.submit_open_cmd_and_cleanup(base_reason));
        self.gpu_work_ns = self
            .gpu_work_ns
            .saturating_add(t0.elapsed().as_nanos() as u64);
        self.in_timed_gpu_op = false;
        res
    }

    /// Submit and fence-wait the open command buffer (no-op if not open), resetting per-submit
    /// host-visible buffer ring cursors, descriptor pool, and draining deferred destroys.
    fn submit_open_cmd_and_cleanup(
        &mut self,
        base_reason: VkSubmitReason,
    ) -> Result<(), VulkanGsError> {
        if !self.ctx.is_cmd_open() {
            return Ok(());
        }
        let reason = match base_reason {
            VkSubmitReason::Readback => VkSubmitReason::Readback,
            VkSubmitReason::FrameEnd => VkSubmitReason::FrameEnd,
            VkSubmitReason::Upload => VkSubmitReason::Upload,
            VkSubmitReason::Flush | VkSubmitReason::FeedbackCopy => {
                if self.open_cmd_had_feedback_copy {
                    VkSubmitReason::FeedbackCopy
                } else if !self.open_cmd_had_draws {
                    VkSubmitReason::Upload
                } else {
                    VkSubmitReason::Flush
                }
            }
        };
        let res = self.ctx.submit_open_cmd(reason);
        self.vertex_buf_cursor = 0;
        self.rt_upload_cursor = 0;
        self.open_cmd_had_draws = false;
        self.open_cmd_had_feedback_copy = false;
        res?;
        self.tex_cache.on_submit_completed(&mut self.ctx)?;
        self.clut_pool.on_submit_completed(&mut self.ctx);
        self.submit_epoch = self.submit_epoch.wrapping_add(1).max(1);
        Ok(())
    }

    /// Record all currently queued draws, texture uploads, CLUT uploads, RT copies, and feedback
    /// snapshots into the open command buffer WITHOUT submitting or waiting on a fence (except
    /// when a ring/descriptor/resize capacity cap forces a clean flush first).
    fn record_pending_batch(&mut self) -> Result<(), VulkanGsError> {
        if !self.profile_timing || self.in_timed_gpu_op {
            return self.record_pending_batch_inner();
        }
        self.in_timed_gpu_op = true;
        let t0 = std::time::Instant::now();
        let res = self.record_pending_batch_inner();
        self.gpu_work_ns = self
            .gpu_work_ns
            .saturating_add(t0.elapsed().as_nanos() as u64);
        self.in_timed_gpu_op = false;
        res
    }

    fn record_pending_batch_inner(&mut self) -> Result<(), VulkanGsError> {
        if self.assembler.is_batch_empty()
            && !self.tex_cache.has_pending_transfers()
            && !self.clut_pool.has_pending_uploads()
        {
            return Ok(());
        }

        // 1. Pre-warm targets, lazy feedback copies, framebuffers, and pipelines FIRST so any
        //    existing-target resize cleanly submits the open command buffer BEFORE we claim
        //    disjoint sub-ranges in host-visible vertex/staging/CLUT rings or descriptor pool.
        let draw_count = self.assembler.draws().len();
        for i in 0..draw_count {
            let draw = self.assembler.draws()[i];
            let req_w = draw.min_fb_width.clamp(64, MAX_RENDER_TARGET_DIM);
            let req_h = draw.min_fb_height.clamp(32, MAX_RENDER_TARGET_DIM);

            let cur_cw = self
                .color_targets
                .get(&draw.target.fbp)
                .map_or(0, |t| t.width);
            let cur_ch = self
                .color_targets
                .get(&draw.target.fbp)
                .map_or(0, |t| t.height);
            let cur_dw = self
                .depth_targets
                .get(&draw.target.zbp)
                .map_or(0, |t| t.width);
            let cur_dh = self
                .depth_targets
                .get(&draw.target.zbp)
                .map_or(0, |t| t.height);

            let unified_w = req_w.max(cur_cw).max(cur_dw);
            let unified_h = req_h.max(cur_ch).max(cur_dh);
            self.ensure_color_target(
                draw.target.fbp,
                unified_w,
                unified_h,
                draw.target.fbw,
                draw.target.fb_psm,
            )?;
            self.ensure_depth_target(
                draw.target.zbp,
                unified_w,
                unified_h,
                draw.target.fbw,
                draw.target.z_psm,
            )?;
            if draw.frag_state.needs_dst_feedback
                || draw.shuffle_state.is_some_and(|s| s.self_sample)
            {
                if let Some(target) = self.color_targets.get_mut(&draw.target.fbp) {
                    target.ensure_feedback_copy(&mut self.ctx)?;
                }
            }
            self.pipelines
                .get_or_create(&self.ctx.device, draw.pipeline)?;
        }
        // Pass 1b: create/verify framebuffers AFTER all target resizes finish, because resizing a
        // shared `fbp`/`zbp` invalidates earlier framebuffer keys referencing the old `ImageView`.
        for i in 0..draw_count {
            let draw = self.assembler.draws()[i];
            self.ensure_framebuffer(draw.target.fbp, draw.target.zbp)?;
        }

        // 2. Enforce disjoint CPU->GPU write caps on all host-visible rings, descriptor pool, and
        //    deferred destroys before writing any bytes or allocating descriptors for this phase.
        let vbytes_len = core::mem::size_of_val(self.assembler.vertices()) as u64;
        let tex_bytes = self.tex_cache.pending_upload_bytes_len() as u64;
        let clut_bytes = self.clut_pool.pending_upload_bytes_len() as u64;
        let needs_cap_flush = self.ctx.is_cmd_open()
            && ((vbytes_len > 0 && !self.can_fit_vertices(vbytes_len))
                || (tex_bytes > 0 && !self.tex_cache.can_fit_staging(tex_bytes))
                || (clut_bytes > 0 && !self.clut_pool.can_fit_staging(clut_bytes))
                || (draw_count > 0 && self.tex_cache.desc_sets_remaining() < draw_count as u32)
                || self.tex_cache.deferred_destroy_count() >= MAX_DEFERRED_TEX_DESTROYS
                || self.clut_pool.deferred_destroy_count() >= MAX_DEFERRED_CLUT_DESTROYS);
        if needs_cap_flush {
            self.submit_open_cmd_and_cleanup(VkSubmitReason::Flush)?;
        }

        // Pin all textures/CLUTs referenced by this phase to the active submit epoch so later
        // phases inside the same open command buffer cannot evict them before submission.
        self.tex_cache.commit_phase_pins(self.submit_epoch);
        self.clut_pool.commit_phase_pins(self.submit_epoch);

        // 3. Upload coalesced vertices, texture staging bytes, and shuffle CLUT staging bytes
        //    into strictly disjoint `[cursor..cursor+len)` sub-ranges.
        let mut vb_offset = 0u64;
        if vbytes_len > 0 {
            vb_offset = self.vertex_buf_cursor;
            let end_off = vb_offset.saturating_add(vbytes_len);
            self.ensure_vertex_buffer(end_off)?;
            let vbytes: &[u8] = bytemuck::cast_slice(self.assembler.vertices());
            if let Some(ref mut vb) = self.vertex_buf {
                vb.write_bytes_at(vb_offset, vbytes)?;
            }
            self.vertex_buf_cursor = align_up_u64(end_off, 16);
        }
        self.tex_cache.upload_staging_buffer(&mut self.ctx)?;
        self.clut_pool.upload_staging_buffer(&mut self.ctx)?;

        // 4. Allocate/deduplicate 8-binding descriptor sets from the per-submit descriptor pool.
        let dummy = self.tex_cache.dummy_view();
        let mut draw_desc_sets: Vec<Option<vk::DescriptorSet>> = Vec::with_capacity(draw_count);
        for i in 0..draw_count {
            let draw = self.assembler.draws()[i];
            let needs_desc = draw.pipeline.shader_variant.is_textured_or_shuffle()
                || draw.frag_state.needs_dst_feedback;
            if !needs_desc {
                draw_desc_sets.push(None);
                continue;
            }
            let mut views = [dummy; DESC_VIEW_SLOTS];
            if let Some(shuf) = draw.shuffle_state {
                // Slot 0 = `src_rt` (or its `feedback_copy` when `self_sample` per Guardrail #3).
                if let Some(src_t) = self.color_targets.get(&shuf.src_fbp) {
                    views[0] = if shuf.self_sample {
                        src_t.feedback_copy.as_ref().map_or(dummy, |fc| fc.view)
                    } else {
                        src_t.view
                    };
                }
                if let Some(tex) = draw.tex_state {
                    if let Some(bviews) = self.tex_cache.batch_binding_views(tex.tex_binding_id) {
                        views[1] = bviews[1];
                    }
                }
            } else if let Some(tex) = draw.tex_state {
                if let Some(bviews) = self.tex_cache.batch_binding_views(tex.tex_binding_id) {
                    views[..MAX_MIP_LEVELS].copy_from_slice(&bviews);
                }
            }
            if draw.frag_state.needs_dst_feedback {
                if let Some(dst_t) = self.color_targets.get(&draw.target.fbp) {
                    views[7] = dst_t.feedback_copy.as_ref().map_or(dummy, |fc| fc.view);
                }
            }
            let set = self.tex_cache.get_or_alloc_descriptor_set(
                &self.ctx.device,
                self.pipelines.tex_desc_set_layout,
                views,
            )?;
            draw_desc_sets.push(Some(set));
        }

        // 5. Plan segmented RenderPassRuns handling `(fbp, zbp)`, bbox-overlap feedback snapshots
        //    (persisting `ColorTarget::dirty_since_snap` across phases!), and Guardrail #3
        //    external `src_fbp != dst_fbp` Channel Shuffle layout transitions.
        struct RenderPassRun {
            fbp: u32,
            zbp: u32,
            start: usize,
            end: usize,
            snap_bbox: Option<[u32; 4]>,
            shuffle_srcs: Vec<u32>,
        }

        let draws = self.assembler.draws();
        let mut runs: Vec<RenderPassRun> = Vec::new();
        let mut fb_initialized: FxHashMap<u32, bool> = FxHashMap::default();
        for (&fbp, t) in &self.color_targets {
            fb_initialized.insert(
                fbp,
                t.feedback_copy.as_ref().is_some_and(|fc| fc.initialized),
            );
        }

        let clamp_rect = |r: [u32; 4], b: [u32; 4]| -> [u32; 4] {
            [
                r[0].min(b[2]),
                r[1].min(b[3]),
                r[2].min(b[2]),
                r[3].min(b[3]),
            ]
        };

        for (i, draw) in draws.iter().enumerate() {
            let fbp = draw.target.fbp;
            let zbp = draw.target.zbp;
            let t_bounds = self.color_targets.get(&fbp).map_or([0, 0, 63, 31], |t| {
                [0, 0, t.width.saturating_sub(1), t.height.saturating_sub(1)]
            });
            let reads_fb_copy = draw.frag_state.needs_dst_feedback
                || draw.shuffle_state.is_some_and(|s| s.self_sample);
            let req_snap_rect = if draw.shuffle_state.is_some_and(|s| s.self_sample) {
                t_bounds
            } else {
                draw.bbox
            };
            let ext_shuffle_src = draw
                .shuffle_state
                .filter(|s| !s.self_sample)
                .map(|s| s.src_fbp);

            let is_fb_init = fb_initialized.get(&fbp).copied().unwrap_or(false);
            let cur_dirty = self
                .color_targets
                .get(&fbp)
                .map_or(Some(t_bounds), |t| t.dirty_since_snap);
            let needs_fresh_snap = reads_fb_copy
                && (!is_fb_init || cur_dirty.is_some_and(|d| bboxes_overlap(d, req_snap_rect)));

            let can_extend = if let Some(last_run) = runs.last() {
                last_run.fbp == fbp && last_run.zbp == zbp && !needs_fresh_snap
            } else {
                false
            };

            if can_extend {
                if let Some(last_run) = runs.last_mut() {
                    last_run.end = i + 1;
                    if let Some(src_fbp) = ext_shuffle_src {
                        if !last_run.shuffle_srcs.contains(&src_fbp) {
                            last_run.shuffle_srcs.push(src_fbp);
                        }
                    }
                }
            } else {
                let mut shuffle_srcs = Vec::new();
                if let Some(src_fbp) = ext_shuffle_src {
                    shuffle_srcs.push(src_fbp);
                }
                let snap_bbox = if needs_fresh_snap {
                    if let Some(t) = self.color_targets.get_mut(&fbp) {
                        t.dirty_since_snap = None;
                    }
                    fb_initialized.insert(fbp, true);
                    Some(if !is_fb_init {
                        t_bounds
                    } else {
                        clamp_rect(cur_dirty.unwrap_or(t_bounds), t_bounds)
                    })
                } else {
                    None
                };
                runs.push(RenderPassRun {
                    fbp,
                    zbp,
                    start: i,
                    end: i + 1,
                    snap_bbox,
                    shuffle_srcs,
                });
            }

            // Record this draw's color write into `ColorTarget::dirty_since_snap` so any future
            // overlapping feedback/self-shuffle draw (same phase or later phase!) snapshots it.
            if draw.pipeline.color_write_mask != 0 {
                if let Some(t) = self.color_targets.get_mut(&fbp) {
                    t.dirty_since_snap = Some(match t.dirty_since_snap {
                        Some(prev) => bbox_union(prev, draw.bbox),
                        None => draw.bbox,
                    });
                }
            }
        }

        let vb_handle = self.vertex_buf.as_ref().map(|vb| vb.buffer);

        // 6. Append pre-pass transfers + segmented render passes into the open command buffer.
        let render_pass = self.pipelines.render_pass;
        let pipeline_layout = self.pipelines.pipeline_layout;
        let color_targets = &mut self.color_targets;
        let depth_targets = &self.depth_targets;
        let framebuffers = &self.framebuffers;
        let pipelines = &mut self.pipelines;
        let tex_cache = &self.tex_cache;
        let clut_pool = &self.clut_pool;

        let had_draws = !runs.is_empty();
        let had_feedback_copy = runs.iter().any(|r| r.snap_bbox.is_some());

        self.ctx.record_into_cmd(|device, cmd| {
            // Phase A: staging texture uploads, zero-readback PSMCT32 RT copies, & 256x1 CLUT uploads.
            tex_cache.record_pending_transfers(device, cmd);
            clut_pool.record_pending_uploads(device, cmd);

            // Phase B: segmented render passes with snapshot copies & Guardrail #3 shuffle barriers.
            if let Some(vb) = vb_handle {
                for run in &runs {
                    // 1) Snapshot `ColorTarget -> feedback_copy` outside render pass when needed.
                    if let Some(snap_bbox) = run.snap_bbox {
                        if let Some(ct) = color_targets.get_mut(&run.fbp) {
                            ct.cmd_copy_bbox_to_feedback(device, cmd, snap_bbox);
                        }
                    }

                    // 2) Guardrail #3: transition external `src_fbp != dst_fbp` shuffle sources to
                    //    `SHADER_READ_ONLY_OPTIMAL` outside the render pass.
                    for &src_fbp in &run.shuffle_srcs {
                        if let Some(src_ct) = color_targets.get(&src_fbp) {
                            src_ct.cmd_transition_to_shader_read(device, cmd);
                        }
                    }

                    let color = &color_targets[&run.fbp];
                    let depth = &depth_targets[&run.zbp];
                    let rt_w = color.width.min(depth.width);
                    let rt_h = color.height.min(depth.height);
                    let fb_key = (
                        vk::Handle::as_raw(color.view),
                        vk::Handle::as_raw(depth.view),
                        rt_w,
                        rt_h,
                    );
                    let fb = framebuffers[&fb_key];

                    let rp_begin = vk::RenderPassBeginInfo::default()
                        .render_pass(render_pass)
                        .framebuffer(fb)
                        .render_area(vk::Rect2D {
                            offset: vk::Offset2D { x: 0, y: 0 },
                            extent: vk::Extent2D {
                                width: rt_w,
                                height: rt_h,
                            },
                        });
                    let viewport = vk::Viewport {
                        x: 0.0,
                        y: 0.0,
                        width: rt_w as f32,
                        height: rt_h as f32,
                        min_depth: 0.0,
                        max_depth: 1.0,
                    };

                    // SAFETY: `cmd` is recording; `render_pass`, `fb`, and `vb[vb_offset..]` are
                    // live and protected until `submit_open_cmd_and_cleanup`.
                    unsafe {
                        device.cmd_begin_render_pass(cmd, &rp_begin, vk::SubpassContents::INLINE);
                        device.cmd_set_viewport(cmd, 0, &[viewport]);
                        device.cmd_bind_vertex_buffers(cmd, 0, &[vb], &[vb_offset]);
                    }

                    let mut active_pipe = None;
                    let mut active_desc: Option<vk::DescriptorSet> = None;
                    let mut last_pc: Option<[u8; core::mem::size_of::<GsPushConstants>()]> = None;

                    for idx in run.start..run.end {
                        let draw = draws[idx];
                        if active_pipe != Some(draw.pipeline) {
                            let pipe = pipelines.get_or_create(device, draw.pipeline)?;
                            // SAFETY: `pipe` was created for `render_pass` and `pipeline_layout`.
                            unsafe {
                                device.cmd_bind_pipeline(
                                    cmd,
                                    vk::PipelineBindPoint::GRAPHICS,
                                    pipe,
                                );
                            }
                            active_pipe = Some(draw.pipeline);
                        }

                        if let Some(desc_set) = draw_desc_sets[idx] {
                            if active_desc != Some(desc_set) {
                                // SAFETY: `desc_set` was allocated for `pipeline_layout` set 0.
                                unsafe {
                                    device.cmd_bind_descriptor_sets(
                                        cmd,
                                        vk::PipelineBindPoint::GRAPHICS,
                                        pipeline_layout,
                                        0,
                                        &[desc_set],
                                        &[],
                                    );
                                }
                                active_desc = Some(desc_set);
                            }
                        }

                        let pc = if let Some(tex) = draw.tex_state {
                            GsPushConstants::textured(
                                rt_w,
                                rt_h,
                                tex,
                                draw.frag_state,
                                draw.shuffle_state,
                            )
                        } else {
                            GsPushConstants::non_textured(rt_w, rt_h, draw.frag_state)
                        };
                        let bytes: [u8; core::mem::size_of::<GsPushConstants>()] =
                            *bytemuck::bytes_of(&pc)
                                .as_chunks::<72>()
                                .0
                                .first()
                                .unwrap_or(&[0u8; 72]);
                        if last_pc != Some(bytes) {
                            // SAFETY: `pipeline_layout` declares 72-byte `VERTEX|FRAGMENT` push constants.
                            unsafe {
                                device.cmd_push_constants(
                                    cmd,
                                    pipeline_layout,
                                    vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT,
                                    0,
                                    &bytes,
                                );
                            }
                            last_pc = Some(bytes);
                        }

                        let sc_x = draw.scissor.x.max(0) as u32;
                        let sc_y = draw.scissor.y.max(0) as u32;
                        if sc_x < rt_w && sc_y < rt_h {
                            let sc_w = draw.scissor.width.min(rt_w - sc_x);
                            let sc_h = draw.scissor.height.min(rt_h - sc_y);
                            if sc_w > 0 && sc_h > 0 {
                                let scissor = vk::Rect2D {
                                    offset: vk::Offset2D {
                                        x: sc_x as i32,
                                        y: sc_y as i32,
                                    },
                                    extent: vk::Extent2D {
                                        width: sc_w,
                                        height: sc_h,
                                    },
                                };
                                // SAFETY: `scissor` is within `rt_w x rt_h` and vertex range fits `vb[vb_offset..]`.
                                unsafe {
                                    device.cmd_set_scissor(cmd, 0, &[scissor]);
                                    device.cmd_draw(
                                        cmd,
                                        draw.vertex_count,
                                        1,
                                        draw.first_vertex,
                                        0,
                                    );
                                }
                            }
                        }
                    }

                    // SAFETY: Matches `cmd_begin_render_pass` above.
                    unsafe {
                        device.cmd_end_render_pass(cmd);
                    }

                    // 3) Guardrail #3: restore external shuffle sources back to `COLOR_ATTACHMENT_OPTIMAL`.
                    for &src_fbp in &run.shuffle_srcs {
                        if let Some(src_ct) = color_targets.get(&src_fbp) {
                            src_ct.cmd_transition_from_shader_read(device, cmd);
                        }
                    }
                }
            }
            Ok(())
        })?;

        self.open_cmd_had_draws |= had_draws;
        self.open_cmd_had_feedback_copy |= had_feedback_copy;

        // 7. Mark rendered target page footprints GPU-dirty and update blend/feedback telemetry.
        self.tex_cache.render_passes_total = self
            .tex_cache
            .render_passes_total
            .saturating_add(runs.len() as u64);
        for draw in self.assembler.draws() {
            if draw.pipeline.hw_blend.uses_dual_src() {
                self.tex_cache.dual_src_draws += 1;
            } else if draw.pipeline.hw_blend.uses_one_one() {
                self.tex_cache.one_one_blend_draws += 1;
            }
            if draw.frag_state.needs_dst_feedback {
                self.tex_cache.feedback_draws += 1;
                self.tex_cache
                    .feedback_reasons
                    .record(draw.frag_state.feedback_reason);
                self.exact_feedback_draws_cur_frame =
                    self.exact_feedback_draws_cur_frame.saturating_add(1);
            }
            if draw.pipeline.color_write_mask != 0 {
                let bbox = draw.bbox;
                let rt_mask = compute_page_mask(
                    draw.target.fbp * BLOCKS_PER_PAGE,
                    draw.target.fbw,
                    draw.target.fb_psm,
                    bbox[0],
                    bbox[1],
                    bbox[2] - bbox[0] + 1,
                    bbox[3] - bbox[1] + 1,
                );
                self.page_table.mark_gpu_color_written(
                    rt_mask,
                    draw.target.fbp,
                    draw.target.fb_psm,
                );
                if let Some(target) = self.color_targets.get_mut(&draw.target.fbp) {
                    target.fbw = draw.target.fbw;
                    target.fb_psm = draw.target.fb_psm;
                    target.dirty_pages.union_assign(rt_mask);
                    target.bump_write_gen();
                    if matches!(
                        draw.target.fb_psm,
                        PixelFormat::Psmct32 | PixelFormat::Psmz32
                    ) && (draw.pipeline.color_write_mask & 0x8) != 0
                    {
                        target.has_32bit_alpha = true;
                    }
                }
            }
            if draw.pipeline.depth_write {
                let bbox = draw.bbox;
                let z_mask = compute_page_mask(
                    draw.target.zbp * BLOCKS_PER_PAGE,
                    draw.target.fbw,
                    draw.target.z_psm,
                    bbox[0],
                    bbox[1],
                    bbox[2] - bbox[0] + 1,
                    bbox[3] - bbox[1] + 1,
                );
                let all_verts = self.assembler.vertices();
                let v_start = draw.first_vertex as usize;
                let v_end = v_start
                    .saturating_add(draw.vertex_count as usize)
                    .min(all_verts.len());
                let draw_verts = &all_verts[v_start..v_end];
                let all_z_zero = draw_verts.iter().all(|v| v.z_ndc == 0.0);
                let has_upper8_z = draw.target.z_psm == PixelFormat::Psmz32
                    && draw_verts.iter().any(|v| v.z_ndc > MAX_24BIT_Z_NDC);

                self.page_table
                    .mark_gpu_depth_written(z_mask, draw.target.zbp, draw.target.z_psm);
                if let Some(dt) = self.depth_targets.get_mut(&draw.target.zbp) {
                    dt.fbw = draw.target.fbw;
                    dt.z_psm = draw.target.z_psm;
                    dt.dirty_pages.union_assign(z_mask);
                    if all_z_zero {
                        let is_full_zero_clear = draw.pipeline.depth_compare
                            == crate::geometry::DepthCompareOp::Always
                            && draw.frag_state.scanmsk.msk() == 0
                            && !draw.frag_state.test.ate()
                            && !draw.frag_state.test.date()
                            && draw.pipeline.topology
                                == crate::geometry::GeomTopology::TriangleList
                            && draw.scissor.x <= 0
                            && draw.scissor.y <= 0
                            && draw.scissor.x.saturating_add(draw.scissor.width as i32)
                                >= dt.width as i32
                            && draw.scissor.y.saturating_add(draw.scissor.height as i32)
                                >= dt.height as i32
                            && draw_verts.len() == 6
                            && draw_verts[0].pos_xy[0] <= 0.0
                            && draw_verts[0].pos_xy[1] <= 0.0
                            && draw_verts[1].pos_xy[0] >= dt.width as f32
                            && draw_verts[1].pos_xy[1] <= 0.0
                            && draw_verts[2].pos_xy[0] <= 0.0
                            && draw_verts[2].pos_xy[1] >= dt.height as f32
                            && draw_verts[3].pos_xy == draw_verts[1].pos_xy
                            && draw_verts[4].pos_xy[0] >= dt.width as f32
                            && draw_verts[4].pos_xy[1] >= dt.height as f32
                            && draw_verts[5].pos_xy == draw_verts[2].pos_xy;
                        if is_full_zero_clear {
                            dt.non_zero_pages = PageMask::EMPTY;
                            dt.has_upper8_z = false;
                        }
                    } else {
                        dt.non_zero_pages.union_assign(z_mask);
                        if has_upper8_z {
                            dt.has_upper8_z = true;
                        }
                    }
                    dt.bump_write_gen();
                }
            }
        }

        // 8. Clear per-phase queues only (descriptor pool, ring cursors, and deferred destroys
        //    remain alive until `submit_open_cmd_and_cleanup` waits on the GPU fence).
        self.assembler.clear_batch();
        self.tex_cache.finish_phase();
        self.clut_pool.finish_phase();
        self.batch_read_pages = PageMask::EMPTY;
        self.batch_write_pages = PageMask::EMPTY;
        self.batch_color_write_pages = PageMask::EMPTY;
        self.batch_depth_write_pages = PageMask::EMPTY;
        self.phase_id = self.phase_id.wrapping_add(1).max(1);
        Ok(())
    }

    /// Read back an RGBA8 (`width * height * 4` bytes) rectangle coherently from GPU target(s)
    /// and/or the 4 MiB eDRAM mirror.
    pub fn readout_surface_rgba8(
        &mut self,
        bp_blocks: u32,
        bw: u32,
        format: PixelFormat,
        width: u32,
        height: u32,
    ) -> Result<Vec<u8>, VulkanGsError> {
        if !matches!(
            format,
            PixelFormat::Psmct32
                | PixelFormat::Psmct24
                | PixelFormat::Psmct16
                | PixelFormat::Psmct16s
                | PixelFormat::Psmz32
                | PixelFormat::Psmz24
                | PixelFormat::Psmz16
                | PixelFormat::Psmz16s
        ) {
            return Err(VulkanGsError::UnsupportedFormat(format));
        }

        self.finalize_pending_host_to_local();
        self.record_pending_batch()?;

        let total_bytes = (width as usize)
            .saturating_mul(height as usize)
            .saturating_mul(4);
        if total_bytes == 0 {
            self.submit_open_cmd_and_cleanup(VkSubmitReason::Flush)?;
            return Ok(Vec::new());
        }

        let surf_mask = compute_page_mask(bp_blocks, bw, format, 0, 0, width, height);
        let has_gpu_color = surf_mask.intersects(self.page_table.gpu_dirty_mask());
        let has_gpu_depth = surf_mask.intersects(self.page_table.depth_gpu_dirty_mask());

        // Case 1: Pure eDRAM (zero GPU-dirty color or depth pages, e.g. `01`..`03` transfer fixtures).
        if !has_gpu_color && !has_gpu_depth {
            self.submit_open_cmd_and_cleanup(VkSubmitReason::Flush)?;
            return readout_vram_surface_rgba8(&self.edram, bp_blocks, bw, format, width, height)
                .map_err(|_| VulkanGsError::UnsupportedFormat(format));
        }

        // Case 2: Fast direct ColorTarget readout when aligned 32/24-bit surface is wholly owned
        // by one ColorTarget with zero CPU-dirty sibling pages and zero GPU-dirty depth pages.
        let is_32_or_24 = matches!(
            format,
            PixelFormat::Psmct32 | PixelFormat::Psmct24 | PixelFormat::Psmz32 | PixelFormat::Psmz24
        );
        if has_gpu_color
            && !has_gpu_depth
            && is_32_or_24
            && (bp_blocks & (BLOCKS_PER_PAGE - 1)) == 0
            && !surf_mask.intersects(self.page_table.cpu_dirty_mask())
        {
            let fbp = bp_blocks / BLOCKS_PER_PAGE;
            let (owners, owner_len) = self.page_table.gpu_dirty_owners(surf_mask);
            if owner_len == 1 && u32::from(owners[0]) == fbp {
                if let Some((src_image, src_w, src_h, t_fbw)) = self
                    .color_targets
                    .get(&fbp)
                    .map(|t| (t.image, t.width, t.height, t.fbw))
                {
                    if t_fbw == bw {
                        return self.readback_color_target_direct(
                            src_image, src_w, src_h, format, width, height,
                        );
                    }
                }
            }
        }

        // Case 3: Mixed GPU-dirty + CPU-dirty sibling pages (e.g. `14_tex_texa_aem_csm2_cld` page 1),
        // GPU-dirty depth targets, `PSMCT16`/`PSMCT16S`, sub-page offset, or multi-target overlap:
        // resolve GPU-dirty targets selectively into `edram` and read through the reference decoder.
        if has_gpu_color {
            self.resolve_gpu_dirty_pages_to_edram(surf_mask, CpuReadbackReason::SurfaceReadout)?;
        }
        if has_gpu_depth {
            self.resolve_gpu_dirty_depth_pages_to_edram(
                surf_mask,
                Some(format),
                CpuReadbackReason::SurfaceReadout,
            )?;
        }
        readout_vram_surface_rgba8(&self.edram, bp_blocks, bw, format, width, height)
            .map_err(|_| VulkanGsError::UnsupportedFormat(format))
    }

    #[allow(clippy::too_many_arguments)]
    fn readback_color_target_subrect(
        &mut self,
        src_image: vk::Image,
        src_w: u32,
        src_h: u32,
        format: PixelFormat,
        offset_x: u32,
        offset_y: u32,
        width: u32,
        height: u32,
    ) -> Result<Vec<u8>, VulkanGsError> {
        let total_bytes = (width as usize)
            .saturating_mul(height as usize)
            .saturating_mul(4);
        let mut out = vec![0u8; total_bytes];
        if offset_x >= src_w || offset_y >= src_h {
            self.submit_open_cmd_and_cleanup(VkSubmitReason::Flush)?;
            return Ok(out);
        }
        let copy_w = width.min(src_w - offset_x);
        let copy_h = height.min(src_h - offset_y);
        if copy_w == 0 || copy_h == 0 {
            self.submit_open_cmd_and_cleanup(VkSubmitReason::Flush)?;
            return Ok(out);
        }

        let staging_bytes = u64::from(copy_w) * u64::from(copy_h) * 4;
        self.ensure_readback_buffer(staging_bytes)?;
        let dst_buf = self
            .readback_buf
            .as_ref()
            .ok_or_else(|| VulkanGsError::Allocation("readback buffer missing".to_owned()))?
            .buffer;

        self.ctx.record_into_cmd(|device, cmd| {
            cmd_image_barrier(
                device,
                cmd,
                src_image,
                vk::ImageAspectFlags::COLOR,
                vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                vk::AccessFlags::COLOR_ATTACHMENT_WRITE,
                vk::AccessFlags::TRANSFER_READ,
                vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
                vk::PipelineStageFlags::TRANSFER,
            );
            let region = vk::BufferImageCopy::default()
                .buffer_offset(0)
                .buffer_row_length(copy_w)
                .buffer_image_height(copy_h)
                .image_subresource(color_subresource_layers())
                .image_offset(vk::Offset3D {
                    x: offset_x as i32,
                    y: offset_y as i32,
                    z: 0,
                })
                .image_extent(vk::Extent3D {
                    width: copy_w,
                    height: copy_h,
                    depth: 1,
                });
            // SAFETY: `src_image` is in `TRANSFER_SRC_OPTIMAL`, offset+extent is in bounds,
            // and `dst_buf` fits `staging_bytes`.
            unsafe {
                device.cmd_copy_image_to_buffer(
                    cmd,
                    src_image,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    dst_buf,
                    &[region],
                );
            }
            cmd_image_barrier(
                device,
                cmd,
                src_image,
                vk::ImageAspectFlags::COLOR,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                vk::AccessFlags::TRANSFER_READ,
                vk::AccessFlags::COLOR_ATTACHMENT_READ | vk::AccessFlags::COLOR_ATTACHMENT_WRITE,
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
            );
            Ok(())
        })?;
        self.submit_open_cmd_and_cleanup(VkSubmitReason::Readback)?;

        let raw = self
            .readback_buf
            .as_ref()
            .ok_or_else(|| VulkanGsError::Allocation("readback buffer missing".to_owned()))?
            .read_bytes(staging_bytes as usize)?;

        let src_row_bytes = (copy_w as usize) * 4;
        let dst_row_bytes = (width as usize) * 4;
        for y in 0..(copy_h as usize) {
            let s0 = y * src_row_bytes;
            let d0 = y * dst_row_bytes;
            out[d0..d0 + src_row_bytes].copy_from_slice(&raw[s0..s0 + src_row_bytes]);
        }

        if matches!(format, PixelFormat::Psmct24 | PixelFormat::Psmz24) {
            for px in out.as_chunks_mut::<4>().0 {
                px[3] = 0xFF;
            }
        }
        Ok(out)
    }

    fn readback_color_target_direct(
        &mut self,
        src_image: vk::Image,
        src_w: u32,
        src_h: u32,
        format: PixelFormat,
        width: u32,
        height: u32,
    ) -> Result<Vec<u8>, VulkanGsError> {
        self.readback_color_target_subrect(src_image, src_w, src_h, format, 0, 0, width, height)
    }

    #[inline]
    fn can_fit_vertices(&self, bytes: u64) -> bool {
        self.vertex_buf
            .as_ref()
            .is_none_or(|b| self.vertex_buf_cursor.saturating_add(bytes) <= b.size_bytes)
    }

    #[inline]
    fn can_fit_rt_upload(&self, bytes: u64) -> bool {
        self.rt_upload_buf
            .as_ref()
            .is_none_or(|b| self.rt_upload_cursor.saturating_add(bytes) <= b.size_bytes)
    }

    fn ensure_vertex_buffer(&mut self, required_bytes: u64) -> Result<(), VulkanGsError> {
        let needs_alloc = match &self.vertex_buf {
            Some(buf) => buf.size_bytes < required_bytes,
            None => true,
        };
        if !needs_alloc {
            return Ok(());
        }
        debug_assert!(
            self.vertex_buf.is_none() || !self.ctx.is_cmd_open(),
            "cannot reallocate active vertex buffer while command buffer is open"
        );
        if let Some(mut old) = self.vertex_buf.take() {
            old.destroy(&mut self.ctx);
        }
        let alloc_size = required_bytes.max(1024 * 1024).next_power_of_two();
        self.vertex_buf = Some(GpuBuffer::new(
            &mut self.ctx,
            "ps2_gs_vertex_buf",
            alloc_size,
            vk::BufferUsageFlags::VERTEX_BUFFER,
            MemoryLocation::CpuToGpu,
        )?);
        Ok(())
    }

    fn ensure_readback_buffer(&mut self, required_bytes: u64) -> Result<(), VulkanGsError> {
        let needs_alloc = match &self.readback_buf {
            Some(buf) => buf.size_bytes < required_bytes,
            None => true,
        };
        if !needs_alloc {
            return Ok(());
        }
        if let Some(mut old) = self.readback_buf.take() {
            old.destroy(&mut self.ctx);
        }
        let alloc_size = required_bytes.max(64 * 1024).next_power_of_two();
        self.readback_buf = Some(GpuBuffer::new(
            &mut self.ctx,
            "ps2_gs_readback_buf",
            alloc_size,
            vk::BufferUsageFlags::TRANSFER_DST,
            MemoryLocation::GpuToCpu,
        )?);
        Ok(())
    }

    fn ensure_rt_upload_buffer(&mut self, required_bytes: u64) -> Result<(), VulkanGsError> {
        let needs_alloc = match &self.rt_upload_buf {
            Some(buf) => buf.size_bytes < required_bytes,
            None => true,
        };
        if !needs_alloc {
            return Ok(());
        }
        debug_assert!(
            self.rt_upload_buf.is_none() || !self.ctx.is_cmd_open(),
            "cannot reallocate active rt upload buffer while command buffer is open"
        );
        if let Some(mut old) = self.rt_upload_buf.take() {
            old.destroy(&mut self.ctx);
        }
        let alloc_size = required_bytes.max(512 * 1024).next_power_of_two();
        self.rt_upload_buf = Some(GpuBuffer::new(
            &mut self.ctx,
            "ps2_gs_rt_upload_buf",
            alloc_size,
            vk::BufferUsageFlags::TRANSFER_SRC,
            MemoryLocation::CpuToGpu,
        )?);
        Ok(())
    }

    fn ensure_color_target(
        &mut self,
        fbp: u32,
        min_w: u32,
        min_h: u32,
        fbw: u32,
        fb_psm: PixelFormat,
    ) -> Result<(), VulkanGsError> {
        if let Some(existing) = self.color_targets.get(&fbp) {
            if existing.width >= min_w && existing.height >= min_h {
                return Ok(());
            }
        }
        let is_resize = self.color_targets.contains_key(&fbp);
        if is_resize && self.ctx.is_cmd_open() {
            // Submit any prior work referencing the old target before copying & destroying it.
            self.submit_open_cmd_and_cleanup(VkSubmitReason::Flush)?;
        }
        let (new_w, new_h) = if let Some(existing) = self.color_targets.get(&fbp) {
            (existing.width.max(min_w), existing.height.max(min_h))
        } else {
            debug_assert!(self.color_targets.len() < MAX_OFFSCREEN_TARGETS);
            (min_w, min_h)
        };
        let mut new_target = ColorTarget::new(&mut self.ctx, new_w, new_h, fbw, fb_psm)?;
        if let Some(mut old) = self.color_targets.remove(&fbp) {
            // `ColorTarget::new` recorded the zero-clear into the open cmdbuf; `copy_into` appends
            // the preserve copy and submits+waits synchronously so `old` can be destroyed safely.
            old.copy_into(&self.ctx, &new_target)?;
            new_target.fbw = old.fbw;
            new_target.fb_psm = old.fb_psm;
            new_target.has_32bit_alpha = old.has_32bit_alpha;
            new_target.dirty_pages = old.dirty_pages;
            new_target.write_gen = old.write_gen.wrapping_add(1).max(1);
            self.invalidate_framebuffers_for_view(vk::Handle::as_raw(old.view));
            old.destroy(&mut self.ctx);
        }
        self.color_targets.insert(fbp, new_target);
        Ok(())
    }

    fn ensure_depth_target(
        &mut self,
        zbp: u32,
        min_w: u32,
        min_h: u32,
        fbw: u32,
        z_psm: PixelFormat,
    ) -> Result<(), VulkanGsError> {
        if let Some(existing) = self.depth_targets.get(&zbp) {
            if existing.width >= min_w && existing.height >= min_h {
                return Ok(());
            }
        }
        let is_resize = self.depth_targets.contains_key(&zbp);
        if is_resize && self.ctx.is_cmd_open() {
            self.submit_open_cmd_and_cleanup(VkSubmitReason::Flush)?;
        }
        let (new_w, new_h) = if let Some(existing) = self.depth_targets.get(&zbp) {
            (existing.width.max(min_w), existing.height.max(min_h))
        } else {
            debug_assert!(self.depth_targets.len() < MAX_OFFSCREEN_TARGETS);
            (min_w, min_h)
        };
        // Guardrail #3: creating/growing a `DepthTarget` clears its newly allocated GPU image to
        // `0.0` without touching `page_table.depth_cpu_dirty`, so pre-existing `TRXDIR=0` depth
        // pages remain dirty and upload cleanly before any draw reads or writes them.
        let mut new_target = DepthTarget::new(&mut self.ctx, new_w, new_h, fbw, z_psm)?;
        if let Some(mut old) = self.depth_targets.remove(&zbp) {
            old.copy_into(&self.ctx, &new_target)?;
            new_target.fbw = old.fbw;
            new_target.z_psm = old.z_psm;
            new_target.dirty_pages = old.dirty_pages;
            new_target.non_zero_pages = old.non_zero_pages;
            new_target.has_upper8_z = old.has_upper8_z;
            new_target.write_gen = old.write_gen.wrapping_add(1).max(1);
            self.invalidate_framebuffers_for_view(vk::Handle::as_raw(old.view));
            old.destroy(&mut self.ctx);
        }
        self.depth_targets.insert(zbp, new_target);
        Ok(())
    }

    fn ensure_framebuffer(&mut self, fbp: u32, zbp: u32) -> Result<(), VulkanGsError> {
        let color = &self.color_targets[&fbp];
        let depth = &self.depth_targets[&zbp];
        let w = color.width.min(depth.width);
        let h = color.height.min(depth.height);
        let key = (
            vk::Handle::as_raw(color.view),
            vk::Handle::as_raw(depth.view),
            w,
            h,
        );
        if self.framebuffers.contains_key(&key) {
            return Ok(());
        }
        let attachments = [color.view, depth.view];
        let fb_info = vk::FramebufferCreateInfo::default()
            .render_pass(self.pipelines.render_pass)
            .attachments(&attachments)
            .width(w)
            .height(h)
            .layers(1);
        // SAFETY: `color.view` and `depth.view` match `render_pass` attachments 0 and 1 and
        // cover at least `w x h`.
        let fb = unsafe { self.ctx.device.create_framebuffer(&fb_info, None) }
            .map_err(|err| VulkanGsError::VkCall("vkCreateFramebuffer", err))?;
        self.framebuffers.insert(key, fb);
        Ok(())
    }

    fn invalidate_framebuffers_for_view(&mut self, raw_view: u64) {
        let mut to_remove = Vec::new();
        for &key in self.framebuffers.keys() {
            if key.0 == raw_view || key.1 == raw_view {
                to_remove.push(key);
            }
        }
        for key in to_remove {
            if let Some(fb) = self.framebuffers.remove(&key) {
                // SAFETY: GPU work using `fb` completed in `submit_and_wait`.
                unsafe {
                    self.ctx.device.destroy_framebuffer(fb, None);
                }
            }
        }
    }

    fn destroy_all_targets(&mut self) {
        // SAFETY: Wait for GPU idle before destroying framebuffers and offscreen targets.
        unsafe {
            let _ = self.ctx.device.device_wait_idle();
            for (_, fb) in self.framebuffers.drain() {
                self.ctx.device.destroy_framebuffer(fb, None);
            }
        }
        let color_keys: Vec<u32> = self.color_targets.keys().copied().collect();
        for k in color_keys {
            if let Some(mut t) = self.color_targets.remove(&k) {
                t.destroy(&mut self.ctx);
            }
        }
        let depth_keys: Vec<u32> = self.depth_targets.keys().copied().collect();
        for k in depth_keys {
            if let Some(mut t) = self.depth_targets.remove(&k) {
                t.destroy(&mut self.ctx);
            }
        }
    }
}

impl Drop for VulkanGsBackend {
    fn drop(&mut self) {
        self.ctx.discard_open_cmd();
        // SAFETY: Ensure GPU is idle and all device resources / allocations are freed before
        // `VulkanContext::drop` destroys `gpu-allocator` and `vk::Device`.
        unsafe {
            let _ = self.ctx.device.device_wait_idle();
        }
        if let Some(ref path) = self.pipeline_cache_path {
            if let Err(err) = self.pipelines.save_to_disk(&self.ctx.device, path, false) {
                tracing::warn!(
                    path = %path.display(),
                    error = %err,
                    "Failed to persist Vulkan VkPipelineCache on drop"
                );
            }
        }
        self.destroy_all_targets();
        self.tex_cache.destroy(&mut self.ctx);
        self.clut_pool.destroy(&mut self.ctx);
        if let Some(mut vb) = self.vertex_buf.take() {
            vb.destroy(&mut self.ctx);
        }
        if let Some(mut rb) = self.readback_buf.take() {
            rb.destroy(&mut self.ctx);
        }
        if let Some(mut ub) = self.rt_upload_buf.take() {
            ub.destroy(&mut self.ctx);
        }
        self.pipelines.destroy(&self.ctx.device);
    }
}

/// Compute the required copy extent `req_dim <= mip_size.min(max_copy_dim)` along one axis such
/// that every post-clamp texel index at mip level `lvl` lies strictly inside `[0, req_dim)`,
/// matching `gs_tex.wgsl::apply_clamp_coord` for all 4 `CLAMP` modes.
///
/// On `REPEAT` (`mode == 0`), requires `lo >= 0` AFTER the bilinear `-8` shift (Guardrail #2) so
/// negative wraparound to `mip_size - 1` safely falls back to `edram`.
#[allow(clippy::too_many_arguments)]
#[inline]
fn prove_axis_req_dim(
    mode: u8,
    mip_size: u32,
    rt_dim: u32,
    max_copy_dim: u32,
    min_val: u32,
    max_val: u32,
    lvl: u32,
    coord_range: Option<(i32, i32)>,
) -> Option<u32> {
    debug_assert!(mip_size >= 1 && rt_dim >= 1 && max_copy_dim >= rt_dim);
    if mip_size <= rt_dim {
        return Some(mip_size);
    }
    let cap = mip_size.min(max_copy_dim);
    let mask = mip_size - 1;
    let min_l = min_val >> lvl;
    let max_l = max_val >> lvl;
    let finalize = |max_coord: u32| -> Option<u32> {
        if max_coord < cap {
            Some(if max_coord < rt_dim {
                rt_dim
            } else {
                max_coord + 1
            })
        } else {
            None
        }
    };
    match mode & 3 {
        // `REPEAT`: `coord & mask`. Negative coords wrap to `mip_size - 1 >= rt_dim`!
        0 => {
            let (lo, hi) = coord_range?;
            if lo < 0 || hi < lo {
                return None;
            }
            finalize(hi as u32)
        }
        // `CLAMP`: `clamp(coord, 0, mask)`. Negatives clamp safely to `0`.
        1 => {
            let (_lo, hi) = coord_range?;
            if hi >= cap as i32 {
                return None;
            }
            finalize(hi.max(0) as u32)
        }
        // `REGION_CLAMP`: `min(max_l, max(coord, min_l)) & mask`.
        2 => {
            if max_l < cap && max_l < mip_size {
                return finalize(max_l);
            }
            let (lo, hi) = coord_range?;
            if lo < 0 || hi < lo || (hi as u32) >= cap || min_l >= cap || min_l >= mip_size {
                return None;
            }
            finalize((hi as u32).max(min_l))
        }
        // `REGION_REPEAT`: `((coord & min_l) | max_l) & mask`.
        _ => {
            let upper = (min_l | max_l) & mask;
            if upper < cap {
                return finalize(upper);
            }
            let (lo, hi) = coord_range?;
            if hi < lo || (i64::from(hi) - i64::from(lo)) > 2048 {
                return None;
            }
            let mut max_out = 0u32;
            for c in lo..=hi {
                let out = (((c as u32) & min_l) | max_l) & mask;
                if out >= cap {
                    return None;
                }
                max_out = max_out.max(out);
            }
            finalize(max_out)
        }
    }
}

/// Compute conservative pre-clamp integer texel bounds `((u_lo, u_hi), (v_lo, v_hi))` for `lvl`,
/// including the exact bilinear `±1` texel tap window (`u0 = (u_fp - 8) >> 4`, `u1 = u0 + 1`)
/// whenever bilinear filtering can execute at `lvl`. Returns `None` if bounds cannot be proven
/// (e.g. non-finite/zero/mixed-sign `Q`).
fn compute_level_texel_bounds(
    prim_type: crate::regs::PrimitiveType,
    eff_prim: crate::regs::PrimReg,
    ctx_regs: &crate::regs::ContextRegs,
    prim_verts: &[crate::raster::GsVertex],
    lvl: u32,
    mip_w: u32,
    mip_h: u32,
) -> Option<((i32, i32), (i32, i32))> {
    if prim_verts.is_empty() {
        return None;
    }
    let tex1 = ctx_regs.tex1;
    let uses_bilinear = if lvl == 0 {
        tex1.mmag() != 0 || matches!(tex1.mmin(), 1 | 4 | 5)
    } else {
        matches!(tex1.mmin(), 4 | 5)
    };
    let tw = ctx_regs.tex0.tw_log2().min(10);
    let th = ctx_regs.tex0.th_log2().min(10);
    let u_shift = lvl.min(tw);
    let v_shift = lvl.min(th);

    if eff_prim.fst() {
        // `UV` (12.4 fixed-point): linearly interpolated across vertices.
        let (u_fp_lo, u_fp_hi, v_fp_lo, v_fp_hi) =
            if matches!(prim_type, crate::regs::PrimitiveType::Sprite) && prim_verts.len() >= 2 {
                let v0 = prim_verts[0];
                let v1 = prim_verts[1];
                let x0_fp = i32::from(v0.x_raw) - i32::from(ctx_regs.xyoffset.ofx_raw());
                let y0_fp = i32::from(v0.y_raw) - i32::from(ctx_regs.xyoffset.ofy_raw());
                let x1_fp = i32::from(v1.x_raw) - i32::from(ctx_regs.xyoffset.ofx_raw());
                let y1_fp = i32::from(v1.y_raw) - i32::from(ctx_regs.xyoffset.ofy_raw());
                let (min_x_fp, max_x_fp, left_u, right_u) = if x0_fp <= x1_fp {
                    (x0_fp, x1_fp, f64::from(v0.u_raw), f64::from(v1.u_raw))
                } else {
                    (x1_fp, x0_fp, f64::from(v1.u_raw), f64::from(v0.u_raw))
                };
                let (min_y_fp, max_y_fp, top_v, bot_v) = if y0_fp <= y1_fp {
                    (y0_fp, y1_fp, f64::from(v0.v_raw), f64::from(v1.v_raw))
                } else {
                    (y1_fp, y0_fp, f64::from(v1.v_raw), f64::from(v0.v_raw))
                };
                if min_x_fp >= max_x_fp || min_y_fp >= max_y_fp {
                    return None;
                }
                let x0 = f64::from(min_x_fp) / 16.0;
                let x1 = f64::from(max_x_fp) / 16.0;
                let y0 = f64::from(min_y_fp) / 16.0;
                let y1 = f64::from(max_y_fp) / 16.0;
                // Half-open covered pixel-center bounds clamped to `SCISSOR`.
                let scax0 = f64::from(ctx_regs.scissor.scax0());
                let scax1 = f64::from(ctx_regs.scissor.scax1());
                let scay0 = f64::from(ctx_regs.scissor.scay0());
                let scay1 = f64::from(ctx_regs.scissor.scay1());
                let px_first = x0.ceil().max(scax0);
                let px_last = (x1.ceil() - 1.0).min(scax1);
                let py_first = y0.ceil().max(scay0);
                let py_last = (y1.ceil() - 1.0).min(scay1);
                if px_first > px_last || py_first > py_last {
                    // Fully clipped sprite draws zero fragments -> vacuously contained.
                    return Some(((0, 0), (0, 0)));
                }
                // Match `vs_main` (`+0.5` pixel-center offset) and `raster.rs` (`IntegerCenter`):
                // fragment center `(px + 0.5, py + 0.5)` evaluates `in.pos_xy` at integer `(px, py)`.
                let tx0 = ((px_first - x0) / (x1 - x0)).clamp(0.0, 1.0);
                let tx1 = ((px_last - x0) / (x1 - x0)).clamp(0.0, 1.0);
                let ty0 = ((py_first - y0) / (y1 - y0)).clamp(0.0, 1.0);
                let ty1 = ((py_last - y0) / (y1 - y0)).clamp(0.0, 1.0);
                let ua = left_u + tx0 * (right_u - left_u);
                let ub = left_u + tx1 * (right_u - left_u);
                let va = top_v + ty0 * (bot_v - top_v);
                let vb = top_v + ty1 * (bot_v - top_v);
                // Exact integer UV at vertex boundary (`t == 0.0` or `t == 1.0`, matching
                // `gs_tex.wgsl`'s `floor(u_in + 0.0001)`), plus ±0.05 sub-texel slack on interior
                // interpolated endpoints to absorb GPU `f32` interpolator ULP jitter.
                let u_lo = if (tx0 == 0.0 && ua <= ub) || (tx1 == 1.0 && ub <= ua) {
                    ua.min(ub).floor() as i32
                } else {
                    (ua.min(ub) - 0.05).floor() as i32
                };
                let u_hi = if (tx0 == 0.0 && ua >= ub) || (tx1 == 1.0 && ub >= ua) {
                    ua.max(ub).ceil() as i32
                } else {
                    (ua.max(ub) + 0.05).ceil() as i32
                };
                let v_lo = if (ty0 == 0.0 && va <= vb) || (ty1 == 1.0 && vb <= va) {
                    va.min(vb).floor() as i32
                } else {
                    (va.min(vb) - 0.05).floor() as i32
                };
                let v_hi = if (ty0 == 0.0 && va >= vb) || (ty1 == 1.0 && vb >= va) {
                    va.max(vb).ceil() as i32
                } else {
                    (va.max(vb) + 0.05).ceil() as i32
                };
                (u_lo, u_hi, v_lo, v_hi)
            } else {
                let mut u_min = i32::MAX;
                let mut u_max = i32::MIN;
                let mut v_min = i32::MAX;
                let mut v_max = i32::MIN;
                for v in prim_verts {
                    u_min = u_min.min(i32::from(v.u_raw));
                    u_max = u_max.max(i32::from(v.u_raw));
                    v_min = v_min.min(i32::from(v.v_raw));
                    v_max = v_max.max(i32::from(v.v_raw));
                }
                (u_min - 2, u_max + 2, v_min - 2, v_max + 2)
            };

        if uses_bilinear {
            let u0_lo = ((u_fp_lo >> u_shift) - 8) >> 4;
            let u1_hi = (((u_fp_hi >> u_shift) - 8) >> 4) + 1;
            let v0_lo = ((v_fp_lo >> v_shift) - 8) >> 4;
            let v1_hi = (((v_fp_hi >> v_shift) - 8) >> 4) + 1;
            Some(((u0_lo, u1_hi), (v0_lo, v1_hi)))
        } else {
            let iu_lo = (u_fp_lo >> u_shift) >> 4;
            let iu_hi = (u_fp_hi >> u_shift) >> 4;
            let iv_lo = (v_fp_lo >> v_shift) >> 4;
            let iv_hi = (v_fp_hi >> v_shift) >> 4;
            Some(((iu_lo, iu_hi), (iv_lo, iv_hi)))
        }
    } else {
        // `STQ`: require finite `S, T, Q` and (for non-Sprite perspective interpolation) strictly
        // same-sign non-zero `Q` across all vertices so `S/Q` and `T/Q` are convex.
        let is_sprite = matches!(prim_type, crate::regs::PrimitiveType::Sprite);
        let mut q_sign: Option<bool> = None;
        let mut u_min = f64::INFINITY;
        let mut u_max = f64::NEG_INFINITY;
        let mut v_min = f64::INFINITY;
        let mut v_max = f64::NEG_INFINITY;
        for v in prim_verts {
            let s = f32::from_bits(v.s_bits);
            let t = f32::from_bits(v.t_bits);
            let q = f32::from_bits(v.q_bits);
            let q_exp = (v.q_bits >> 23) & 0xFF;
            if !s.is_finite() || !t.is_finite() || !q.is_finite() || q == 0.0 || q_exp == 0xFF {
                return None;
            }
            if !is_sprite {
                let pos = q > 0.0;
                if let Some(prev) = q_sign {
                    if prev != pos {
                        return None;
                    }
                } else {
                    q_sign = Some(pos);
                }
            }
            let un = f64::from(s) / f64::from(q);
            let vn = f64::from(t) / f64::from(q);
            if !un.is_finite() || !vn.is_finite() {
                return None;
            }
            u_min = u_min.min(un);
            u_max = u_max.max(un);
            v_min = v_min.min(vn);
            v_max = v_max.max(vn);
        }
        let u_tex_min = u_min * f64::from(mip_w);
        let u_tex_max = u_max * f64::from(mip_w);
        let v_tex_min = v_min * f64::from(mip_h);
        let v_tex_max = v_max * f64::from(mip_h);
        if !u_tex_min.is_finite()
            || !u_tex_max.is_finite()
            || !v_tex_min.is_finite()
            || !v_tex_max.is_finite()
            || u_tex_min.abs() > 65_536.0
            || u_tex_max.abs() > 65_536.0
            || v_tex_min.abs() > 65_536.0
            || v_tex_max.abs() > 65_536.0
        {
            return None;
        }
        if uses_bilinear {
            let u_fp_lo = (u_tex_min * 16.0 - 2.0).floor() as i32;
            let u_fp_hi = (u_tex_max * 16.0 + 2.0).ceil() as i32;
            let v_fp_lo = (v_tex_min * 16.0 - 2.0).floor() as i32;
            let v_fp_hi = (v_tex_max * 16.0 + 2.0).ceil() as i32;
            let u0_lo = (u_fp_lo - 8) >> 4;
            let u1_hi = ((u_fp_hi - 8) >> 4) + 1;
            let v0_lo = (v_fp_lo - 8) >> 4;
            let v1_hi = ((v_fp_hi - 8) >> 4) + 1;
            Some(((u0_lo, u1_hi), (v0_lo, v1_hi)))
        } else {
            let iu_lo = (u_tex_min - 0.01).floor() as i32;
            let iu_hi = (u_tex_max + 0.01).floor() as i32;
            let iv_lo = (v_tex_min - 0.01).floor() as i32;
            let iv_hi = (v_tex_max + 0.01).floor() as i32;
            Some(((iu_lo, iu_hi), (iv_lo, iv_hi)))
        }
    }
}

/// Prove whether every texel sampled by `prim_verts` at mip level `lvl` (after `CLAMP` wrap modes
/// and bilinear `±1` taps) is guaranteed to fall within `[0, copy_w) x [0, copy_h)` where
/// `copy_w <= mip_w.min(max_copy_w)` and `copy_h <= mip_h.min(max_copy_h)`. Returns `None`
/// whenever containment cannot be mathematically proven (triggering safe `edram` fallback).
#[allow(clippy::too_many_arguments)]
fn prove_sampled_texels_bounds(
    prim_type: crate::regs::PrimitiveType,
    eff_prim: crate::regs::PrimReg,
    ctx_regs: &crate::regs::ContextRegs,
    prim_verts: &[crate::raster::GsVertex],
    lvl: u8,
    mip_w: u32,
    mip_h: u32,
    rt_w: u32,
    rt_h: u32,
    max_copy_w: u32,
    max_copy_h: u32,
) -> Option<(u32, u32)> {
    if rt_w == 0 || rt_h == 0 || mip_w == 0 || mip_h == 0 {
        return None;
    }
    let lvl_u32 = u32::from(lvl);
    let clamp = ctx_regs.clamp;
    let bounds = compute_level_texel_bounds(
        prim_type, eff_prim, ctx_regs, prim_verts, lvl_u32, mip_w, mip_h,
    );
    let u_range = bounds.map(|(u, _)| u);
    let v_range = bounds.map(|(_, v)| v);
    let copy_w = prove_axis_req_dim(
        clamp.wms(),
        mip_w,
        rt_w,
        max_copy_w,
        u32::from(clamp.minu()),
        u32::from(clamp.maxu()),
        lvl_u32,
        u_range,
    )?;
    let copy_h = prove_axis_req_dim(
        clamp.wmt(),
        mip_h,
        rt_h,
        max_copy_h,
        u32::from(clamp.minv()),
        u32::from(clamp.maxv()),
        lvl_u32,
        v_range,
    )?;
    Some((copy_w, copy_h))
}

#[inline]
const fn decode_edram_pcrtc_rgba(psm: PixelFormat, raw: u32) -> [u8; 4] {
    match psm {
        PixelFormat::Psmct32 | PixelFormat::Psmz32 => [
            raw as u8,
            (raw >> 8) as u8,
            (raw >> 16) as u8,
            (raw >> 24) as u8,
        ],
        PixelFormat::Psmct24 | PixelFormat::Psmz24 => {
            [raw as u8, (raw >> 8) as u8, (raw >> 16) as u8, 0x80]
        }
        PixelFormat::Psmct16
        | PixelFormat::Psmct16s
        | PixelFormat::Psmz16
        | PixelFormat::Psmz16s => {
            let r = ((raw & 0x1F) as u8) << 3;
            let g = (((raw >> 5) & 0x1F) as u8) << 3;
            let b = (((raw >> 10) & 0x1F) as u8) << 3;
            let a = if ((raw >> 15) & 1) != 0 { 0x80 } else { 0x00 };
            [r, g, b, a]
        }
        _ => [0, 0, 0, 0],
    }
}

#[cfg(test)]
mod tests {
    use crate::backend::GsBackend;
    use crate::packet::execute_gsp_script_backend;
    use crate::pcrtc::VsyncField;
    use crate::regs::gs_reg;
    use crate::vram::{PixelFormat, BLOCKS_PER_PAGE};

    fn try_vulkan_backend() -> Option<GsBackend> {
        match GsBackend::new_vulkan() {
            Ok(b) => Some(b),
            Err(err) => {
                eprintln!("skipping Vulkan GPU test (no Vulkan 1.1 device): {err}");
                None
            }
        }
    }

    fn assert_gsp_matches_sw(script: &str, label: &str) {
        let Some(mut vk) = try_vulkan_backend() else {
            return;
        };
        let mut sw = GsBackend::new_sw();
        let hint_sw = execute_gsp_script_backend(&mut sw, script)
            .expect("sw gsp")
            .expect("surface");
        let hint_vk = execute_gsp_script_backend(&mut vk, script)
            .expect("vk gsp")
            .expect("surface");
        assert_eq!(hint_sw, hint_vk);

        let px_sw = sw
            .readout_surface_rgba8(
                hint_sw.bp_blocks,
                hint_sw.bw,
                hint_sw.format,
                hint_sw.width,
                hint_sw.height,
            )
            .expect("sw readout");
        let px_vk = vk
            .readout_surface_rgba8(
                hint_vk.bp_blocks,
                hint_vk.bw,
                hint_vk.format,
                hint_vk.width,
                hint_vk.height,
            )
            .expect("vk readout");
        assert_eq!(
            px_sw, px_vk,
            "{label}: Vulkan output must match SW GS bit-for-bit"
        );
    }

    #[test]
    fn headless_vulkan_bootstrap_draws_subpixel_sprite_and_reads_back_exact_rgba() {
        let script = "\
            surface 0 1 PSMCT32 64 32
            reg PRMODECONT 1
            reg FRAME_1 0x0000_0000_0001_0000
            reg ZBUF_1 0x0000_0000_0000_0030
            reg XYOFFSET_1 0
            reg SCISSOR_1 0x001F_0000_003F_0000
            reg TEST_1 0x0003_0000
            reg PRIM 6
            reg XYZ2 0x0040_0040
            reg RGBAQ 0x3F800000_801122EE
            reg XYZ2 0x00C0_00C0
            reg XYZ2 0x0040_0148
            reg RGBAQ 0x3F800000_80AA5533
            reg XYZ2 0x0080_0188
        ";
        assert_gsp_matches_sw(script, "subpixel sprite");
    }

    #[test]
    fn tex_in_rt_same_format_psmct32_fast_copy_and_cross_format_psmt8h_and_psmct16_match_sw() {
        let Some(mut vk) = try_vulkan_backend() else {
            return;
        };
        let mut sw = GsBackend::new_sw();

        // 1. Render colored pattern to offscreen FBP=10 (TBP0=320=0x140) in PSMCT32 (64x32),
        //    then sample FBP=10 directly as PSMCT32 (triggers zero-readback vkCmdCopyImage fast path!)
        //    AND sample the exact same FBP=10 as PSMT8H (cross-format resolve + CLUT decode!).
        // 2. Also render to offscreen FBP=12 (TBP0=384=0x180) in PSMCT16, then sample as PSMCT16
        //    with TEXA (TA0=0x20, AEM=1, TA1=0xC0) into FBP=0!
        let script = "\
            surface 0 1 PSMCT32 64 32
            reg PRMODECONT 1
            reg XYOFFSET_1 0
            reg SCISSOR_1 0x001F_0000_003F_0000
            reg ZBUF_1 0x0000_0001_0000_0030
            reg TEST_1 0x0003_0000

            # Upload 16x16 PSMCT32 CLUT at CBP=0x200 (page 16): entry 0x02 = CYAN (0,240,240,0x80)
            qwc 0x1000_0000_0000_8004 0xE
            qwc 0x0001_0200_0000_0000 0x50
            qwc 0x0000_0000_0000_0000 0x51
            qwc 0x0000_0001_0000_0004 0x52
            qwc 0x0000_0000_0000_0000 0x53
            qwc 0x0800_0000_0000_8001 0x0
            qwc32 0x80000000 0x801020F0 0x80F0F000 0x80FF00FF

            # Render offscreen PSMCT32 target at FBP=10 (0x0A), FBW=1:
            # Left [0..8, 0..8) RGBA=(0x40,0x80,0xC0,0x02), Right [8..16, 0..8) RGBA=(0xE0,0x30,0x10,0x03)
            reg FRAME_1 0x0000_0000_0001_000A
            reg PRIM 6
            reg RGBAQ 0x3F800000_02C08040
            reg XYZ2 0x0000_0000
            reg XYZ2 0x0080_0080
            reg RGBAQ 0x3F800000_031030E0
            reg XYZ2 0x0000_0080
            reg XYZ2 0x0080_0100

            # Render offscreen PSMCT16 target at FBP=12 (0x0C), FBW=1:
            # [0..8, 0..8) R=0xFF,G=0,B=0,A=0x80 (bit15=1); [8..16, 0..8) black A=0 (AEM -> alpha 0)
            reg FRAME_1 0x0000_0000_0201_000C
            reg RGBAQ 0x3F800000_800000FF
            reg XYZ2 0x0000_0000
            reg XYZ2 0x0080_0080
            reg RGBAQ 0x3F800000_00000000
            reg XYZ2 0x0000_0080
            reg XYZ2 0x0080_0100

            # Switch to main FBP=0 (PSMCT32) and clear to #102030 (A=0x80)
            reg FRAME_1 0x0000_0000_0001_0000
            reg RGBAQ 0x3F800000_80302010
            reg XYZ2 0x0000_0000
            reg XYZ2 0x0200_0400

            # A) Sample FBP=10 (TBP0=0x140) as PSMCT32 64x32 (TW=6, TH=5, Decal, TCC=1) -> fast GPU RT copy!
            reg TEXFLUSH 0
            reg TEX1_1 0
            reg CLAMP_1 0x5
            reg TEX0_1 0x0000_000D_5800_4140
            reg PRIM 0x0116
            reg RGBAQ 0x3F800000_80808080
            reg UV 0x0000_0000
            reg XYZ2 0x0000_0000
            reg UV 0x0080_0100
            reg XYZ2 0x0080_0100

            # B) Sample FBP=10 (TBP0=0x140) as PSMT8H (0x1B) with CBP=0x200, CLD=1 -> cross-format resolve!
            reg TEX0_1 0x2000_400D_59B0_4140
            reg UV 0x0000_0000
            reg XYZ2 0x0000_0140
            reg UV 0x0080_0100
            reg XYZ2 0x0080_0240

            # C) Sample FBP=12 (TBP0=0x180) as PSMCT16 (0x02) with TEXA (TA0=0x20, AEM=1, TA1=0xC0)
            reg TEXA 0x0000_00C0_0000_8020
            reg TEX0_1 0x0000_000D_5820_4180
            reg UV 0x0000_0000
            reg XYZ2 0x0100_0000
            reg UV 0x0080_0100
            reg XYZ2 0x0180_0100
        ";

        let h_sw = execute_gsp_script_backend(&mut sw, script)
            .expect("sw gsp")
            .expect("surface");
        let h_vk = execute_gsp_script_backend(&mut vk, script)
            .expect("vk gsp")
            .expect("surface");

        let px_sw = sw
            .readout_surface_rgba8(
                h_sw.bp_blocks,
                h_sw.bw,
                h_sw.format,
                h_sw.width,
                h_sw.height,
            )
            .expect("sw");
        let px_vk = vk
            .readout_surface_rgba8(
                h_vk.bp_blocks,
                h_vk.bw,
                h_vk.format,
                h_vk.width,
                h_vk.height,
            )
            .expect("vk");
        assert_eq!(
            px_sw, px_vk,
            "Tex-in-RT (PSMCT32 + PSMT8H + PSMCT16) mismatch"
        );

        if let GsBackend::Vulkan(ref v) = vk {
            assert!(
                v.tex_cache_stats().rt_fast_copies >= 1,
                "expected PSMCT32 Tex-in-RT fast GPU copy path to fire"
            );
        }
    }

    #[test]
    fn tex_in_rt_same_target_self_sampling_matches_sw() {
        // Draw left half [0..16, 0..16) of FBP=0, then sample FBP=0 into right half [32..48, 0..16)
        // of the exact same FBP=0!
        let script = "\
            surface 0 1 PSMCT32 64 32
            reg PRMODECONT 1
            reg FRAME_1 0x0000_0000_0001_0000
            reg ZBUF_1 0x0000_0001_0000_0030
            reg XYOFFSET_1 0
            reg SCISSOR_1 0x001F_0000_003F_0000
            reg TEST_1 0x0003_0000

            reg PRIM 6
            reg RGBAQ 0x3F800000_80112233
            reg XYZ2 0x0000_0000
            reg XYZ2 0x0200_0400

            reg RGBAQ 0x3F800000_8020E040
            reg XYZ2 0x0000_0000
            reg XYZ2 0x0100_0100

            # Sample FBP=0 (TBP0=0, 64x32 PSMCT32, Decal, TCC=1) onto [32..48, 0..16) of FBP=0
            reg TEXFLUSH 0
            reg TEX1_1 0
            reg CLAMP_1 0x5
            reg TEX0_1 0x0000_000D_5800_4000
            reg PRIM 0x0116
            reg RGBAQ 0x3F800000_80808080
            reg UV 0x0000_0000
            reg XYZ2 0x0000_0200
            reg UV 0x0100_0100
            reg XYZ2 0x0100_0300
        ";
        assert_gsp_matches_sw(script, "same-target self-sampling");
    }

    #[test]
    fn trxdir_local_to_host_and_local_to_local_on_gpu_dirty_target_match_sw() {
        let Some(mut vk) = try_vulkan_backend() else {
            return;
        };
        let mut sw = GsBackend::new_sw();

        // Draw into FBP=0, copy [0..8, 0..4) via TRXDIR=2 (Local->Local) to DBP=0x100 (page 8),
        // sample page 8 back into [16..24, 0..4) of FBP=0, then read back [0..24, 0..4) via TRXDIR=1!
        let script = "\
            surface 0 1 PSMCT32 64 32
            reg PRMODECONT 1
            reg FRAME_1 0x0000_0000_0001_0000
            reg ZBUF_1 0x0000_0001_0000_0030
            reg XYOFFSET_1 0
            reg SCISSOR_1 0x001F_0000_003F_0000
            reg TEST_1 0x0003_0000

            reg PRIM 6
            reg RGBAQ 0x3F800000_80AA4422
            reg XYZ2 0x0000_0000
            reg XYZ2 0x0040_0080

            # Local -> Local (TRXDIR=2): SBP=0, SBW=1 -> DBP=0x100 (page 8), DBW=1, 8x4 PSMCT32
            reg BITBLTBUF 0x0001_0100_0001_0000
            reg TRXPOS 0
            reg TRXREG 0x0000_0004_0000_0008
            reg TRXDIR 2

            # Sample DBP=0x100 (8x4, TW=3, TH=2, Decal, TCC=1) onto [16..24, 0..4)
            reg TEXFLUSH 0
            reg TEX1_1 0
            reg CLAMP_1 0x5
            reg TEX0_1 0x0000_000C_8C00_4100
            reg PRIM 0x0116
            reg RGBAQ 0x3F800000_80808080
            reg UV 0x0000_0000
            reg XYZ2 0x0000_0100
            reg UV 0x0040_0080
            reg XYZ2 0x0040_0180
        ";

        execute_gsp_script_backend(&mut sw, script).expect("sw");
        execute_gsp_script_backend(&mut vk, script).expect("vk");

        // Trigger TRXDIR=1 (Local -> Host) readback of [0..24, 0..4) (24*4 = 96 pixels = 24 QWC)
        for backend in [&mut sw, &mut vk] {
            backend.write_internal_reg(gs_reg::BITBLTBUF, 0x0000_0000_0001_0000);
            backend.write_internal_reg(gs_reg::TRXPOS, 0);
            backend.write_internal_reg(gs_reg::TRXREG, 0x0000_0004_0000_0018);
            backend.write_internal_reg(gs_reg::TRXDIR, 1);
            assert!(backend.is_local_to_host_active());
        }

        let mut sw_qwc = Vec::new();
        while let Some(q) = sw.read_local_to_host_qwc() {
            sw_qwc.push(q);
        }
        let mut vk_qwc = Vec::new();
        while let Some(q) = vk.read_local_to_host_qwc() {
            vk_qwc.push(q);
        }
        assert_eq!(sw_qwc.len(), 24);
        assert_eq!(sw_qwc, vk_qwc, "TRXDIR=1 GPU-dirty readback QWC mismatch");
    }

    #[test]
    fn tex1_mtba_auto_mipmap_matches_sw() {
        // Upload 8x8 PSMCT32 L0 at TBP0=0x100 (Red) and 4x4 L1 immediately after at TBP0 + 1 = 0x101 (Green)!
        // Note: 8*8*32/8 = 256 bytes = 1 block -> MTBA auto-places L1 at TBP1 = 0x101!
        let script = "\
            surface 0 1 PSMCT32 64 32
            reg PRMODECONT 1
            reg FRAME_1 0x0000_0000_0001_0000
            reg ZBUF_1 0x0000_0001_0000_0030
            reg XYOFFSET_1 0
            reg SCISSOR_1 0x001F_0000_003F_0000
            reg TEST_1 0x0003_0000

            # L0 (8x8 Red) at DBP=0x100 (16 QWC)
            qwc 0x1000_0000_0000_8004 0xE
            qwc 0x0001_0100_0000_0000 0x50
            qwc 0x0000_0000_0000_0000 0x51
            qwc 0x0000_0008_0000_0008 0x52
            qwc 0x0000_0000_0000_0000 0x53
            qwc 0x0800_0000_0000_8010 0x0
            qwc32 0x801010F0 0x801010F0 0x801010F0 0x801010F0
            qwc32 0x801010F0 0x801010F0 0x801010F0 0x801010F0
            qwc32 0x801010F0 0x801010F0 0x801010F0 0x801010F0
            qwc32 0x801010F0 0x801010F0 0x801010F0 0x801010F0
            qwc32 0x801010F0 0x801010F0 0x801010F0 0x801010F0
            qwc32 0x801010F0 0x801010F0 0x801010F0 0x801010F0
            qwc32 0x801010F0 0x801010F0 0x801010F0 0x801010F0
            qwc32 0x801010F0 0x801010F0 0x801010F0 0x801010F0
            qwc32 0x801010F0 0x801010F0 0x801010F0 0x801010F0
            qwc32 0x801010F0 0x801010F0 0x801010F0 0x801010F0
            qwc32 0x801010F0 0x801010F0 0x801010F0 0x801010F0
            qwc32 0x801010F0 0x801010F0 0x801010F0 0x801010F0
            qwc32 0x801010F0 0x801010F0 0x801010F0 0x801010F0
            qwc32 0x801010F0 0x801010F0 0x801010F0 0x801010F0
            qwc32 0x801010F0 0x801010F0 0x801010F0 0x801010F0
            qwc32 0x801010F0 0x801010F0 0x801010F0 0x801010F0

            # L1 (4x4 Green) at DBP=0x101 (4 QWC)
            qwc 0x1000_0000_0000_8004 0xE
            qwc 0x0001_0101_0000_0000 0x50
            qwc 0x0000_0000_0000_0000 0x51
            qwc 0x0000_0004_0000_0004 0x52
            qwc 0x0000_0000_0000_0000 0x53
            qwc 0x0800_0000_0000_8004 0x0
            qwc32 0x8010F010 0x8010F010 0x8010F010 0x8010F010
            qwc32 0x8010F010 0x8010F010 0x8010F010 0x8010F010
            qwc32 0x8010F010 0x8010F010 0x8010F010 0x8010F010
            qwc32 0x8010F010 0x8010F010 0x8010F010 0x8010F010

            # Enable MTBA=1 (bit 9 = 0x200), LCM=1, MXL=1, MMIN=2 (NEAREST_MIPMAP_NEAREST), K=1.0 (0x10)
            reg TEX1_1 0x0000_0010_0000_0285
            # Writing TEX0_1 triggers MTBA auto-update of MIPTBP1_1! (TBP0=0x100, TBW=1, 8x8, Decal, TCC=1)
            reg TEX0_1 0x0000_000C_CC00_4100
            reg CLAMP_1 0x5
            reg PRIM 0x0116
            reg RGBAQ 0x3F800000_80808080
            reg UV 0x0000_0000
            reg XYZ2 0x0000_0000
            reg UV 0x0080_0080
            reg XYZ2 0x0100_0100
        ";
        assert_gsp_matches_sw(script, "TEX1.MTBA=1 auto-mipmap");
    }

    #[test]
    fn texture_cache_lru_eviction_respects_cap_and_preserves_exact_pixels() {
        let Some(mut vk) = try_vulkan_backend() else {
            return;
        };
        let mut sw = GsBackend::new_sw();
        if let GsBackend::Vulkan(ref mut v) = vk {
            // Tiny 4-entry / 256-byte cap forces continuous LRU evictions across 10 distinct textures.
            v.set_tex_cache_limits_for_test(4, 256);
        }

        let init = "\
            reg PRMODECONT 1
            reg FRAME_1 0x0000_0000_0001_0000
            reg ZBUF_1 0x0000_0001_0000_0030
            reg XYOFFSET_1 0
            reg SCISSOR_1 0x001F_0000_003F_0000
            reg TEST_1 0x0003_0000
            reg TEX1_1 0
            reg CLAMP_1 0x5
        ";
        execute_gsp_script_backend(&mut sw, init).expect("sw init");
        execute_gsp_script_backend(&mut vk, init).expect("vk init");

        // Upload & draw 10 distinct 4x4 (64-byte) textures across flushes, forcing >= 6 evictions.
        for i in 0..10u32 {
            let tbp = 0x100 + i * 32;
            let color = 0x8000_0000 | ((i * 25) << 16) | ((250 - i * 20) << 8) | (20 + i * 20);
            let x0 = (i % 8) * 8;
            let y0 = (i / 8) * 8;
            let tex0 = u64::from(tbp)
                | (1u64 << 14)
                | (2u64 << 26)
                | (2u64 << 30)
                | (1u64 << 34)
                | (1u64 << 35);
            let step = format!(
                "\
                qwc 0x1000_0000_0000_8004 0xE
                qwc 0x{:016X} 0x50
                qwc 0x0000_0000_0000_0000 0x51
                qwc 0x0000_0004_0000_0004 0x52
                qwc 0x0000_0000_0000_0000 0x53
                qwc 0x0800_0000_0000_8004 0x0
                qwc32 0x{color:08X} 0x{color:08X} 0x{color:08X} 0x{color:08X}
                qwc32 0x{color:08X} 0x{color:08X} 0x{color:08X} 0x{color:08X}
                qwc32 0x{color:08X} 0x{color:08X} 0x{color:08X} 0x{color:08X}
                qwc32 0x{color:08X} 0x{color:08X} 0x{color:08X} 0x{color:08X}
                reg TEX0_1 0x{tex0:016X}
                reg PRIM 0x0116
                reg RGBAQ 0x3F800000_80808080
                reg UV 0x0000_0000
                reg XYZ2 0x{:08X}
                reg UV 0x0040_0040
                reg XYZ2 0x{:08X}
                ",
                (u64::from(tbp) << 32) | (1u64 << 48),
                ((y0 * 16) << 16) | (x0 * 16),
                (((y0 + 4) * 16) << 16) | ((x0 + 4) * 16),
            );
            execute_gsp_script_backend(&mut sw, &step).expect("sw step");
            execute_gsp_script_backend(&mut vk, &step).expect("vk step");
            vk.flush();
        }

        if let GsBackend::Vulkan(ref v) = vk {
            let st = v.tex_cache_stats();
            assert!(
                st.entries <= 4,
                "entries {} exceeded test cap 4",
                st.entries
            );
            assert!(
                st.bytes_used <= 256,
                "bytes_used {} exceeded test cap 256",
                st.bytes_used
            );
            assert!(
                st.evictions >= 6,
                "expected >= 6 evictions, got {}",
                st.evictions
            );
        }

        let px_sw = sw
            .readout_surface_rgba8(0, 1, PixelFormat::Psmct32, 64, 32)
            .expect("sw readout");
        let px_vk = vk
            .readout_surface_rgba8(0, 1, PixelFormat::Psmct32, 64, 32)
            .expect("vk readout");
        assert_eq!(px_sw, px_vk, "LRU eviction altered rendered pixels");
    }

    #[test]
    fn tex_in_rt_psmct24_resolves_via_edram_applying_texa_without_leaking_upper_8h_alpha() {
        let Some(mut vk) = try_vulkan_backend() else {
            return;
        };
        let mut sw = GsBackend::new_sw();

        // Render offscreen FBP=10 (TBP0=0x140) in PSMCT32 with stale alpha=0xAB:
        //   [0..8, 0..8)  = non-black RGB (0x30, 0x60, 0x90) + A=0xAB -> as PSMCT24 must get TA0=0x44!
        //   [8..16, 0..8) = black RGB (0, 0, 0) + A=0xAB              -> as PSMCT24 with AEM=1 must get A=0x00!
        // Also tests a truncated HOST_TO_LOCAL upload to page 18 (2 pixels sent out of 4x4) lazily
        // finalized before sampling!
        let script = "\
            surface 0 1 PSMCT32 64 32
            reg PRMODECONT 1
            reg XYOFFSET_1 0
            reg SCISSOR_1 0x001F_0000_003F_0000
            reg ZBUF_1 0x0000_0001_0000_0030
            reg TEST_1 0x0003_0000

            # Render FBP=10 as PSMCT32 with upper byte 0xAB
            reg FRAME_1 0x0000_0000_0001_000A
            reg PRIM 6
            reg RGBAQ 0x3F800000_AB906030
            reg XYZ2 0x0000_0000
            reg XYZ2 0x0080_0080
            reg RGBAQ 0x3F800000_AB000000
            reg XYZ2 0x0000_0080
            reg XYZ2 0x0080_0100

            # Truncated HOST_TO_LOCAL (4x4 PSMCT32 at DBP=0x240 page 18, only 1 HWREG = 2 pixels written!)
            reg BITBLTBUF 0x0001_0240_0000_0000
            reg TRXPOS 0
            reg TRXREG 0x0000_0004_0000_0004
            reg TRXDIR 0
            reg HWREG 0x8010F020_80F02010

            # Switch to FBP=0, sample FBP=10 as PSMCT24 (PSM=0x01) with TEXA (TA0=0x44, AEM=1)
            reg FRAME_1 0x0000_0000_0001_0000
            reg TEXA 0x0000_0000_0000_8044
            reg TEX1_1 0
            reg CLAMP_1 0x5
            reg TEX0_1 0x0000_000D_5810_4140
            reg PRIM 0x0116
            reg RGBAQ 0x3F800000_80808080
            reg UV 0x0000_0000
            reg XYZ2 0x0000_0000
            reg UV 0x0080_0100
            reg XYZ2 0x0080_0100

            # Sample truncated HOST_TO_LOCAL texture (DBP=0x240, 4x4 PSMCT32, Decal, TCC=1) onto [24..28, 0..4)
            reg TEX0_1 0x0000_000C_8800_4240
            reg UV 0x0000_0000
            reg XYZ2 0x0000_0180
            reg UV 0x0040_0040
            reg XYZ2 0x0040_01C0
        ";

        let h_sw = execute_gsp_script_backend(&mut sw, script)
            .expect("sw gsp")
            .expect("surface");
        let h_vk = execute_gsp_script_backend(&mut vk, script)
            .expect("vk gsp")
            .expect("surface");
        let px_sw = sw
            .readout_surface_rgba8(
                h_sw.bp_blocks,
                h_sw.bw,
                h_sw.format,
                h_sw.width,
                h_sw.height,
            )
            .expect("sw");
        let px_vk = vk
            .readout_surface_rgba8(
                h_vk.bp_blocks,
                h_vk.bw,
                h_vk.format,
                h_vk.width,
                h_vk.height,
            )
            .expect("vk");
        assert_eq!(
            px_sw, px_vk,
            "PSMCT24 Tex-in-RT (TEXA TA0/AEM) and truncated HOST_TO_LOCAL must match SW GS bit-for-bit"
        );
        if let GsBackend::Vulkan(ref v) = vk {
            let stats = v.tex_cache_stats();
            assert!(
                stats.rt_fast_copies >= 1,
                "PSMCT24 Tex-in-RT should use zero-readback GPU fast copy with shader TEXA expansion"
            );
            assert_eq!(
                stats.cpu_rt_readbacks, 0,
                "PSMCT24 Tex-in-RT must incur 0 CPU readbacks"
            );
        }
    }

    #[test]
    fn phase4_step3_fragment_pipeline_fixtures_17_to_20_and_secondary_16bit_match_sw_zero_diff() {
        if try_vulkan_backend().is_none() {
            return;
        }
        let manifest_dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
        let root = manifest_dir
            .parent()
            .and_then(|p| p.parent())
            .expect("workspace root");
        let fixtures = [
            "17_alpha_blend_colclamp.gsp",
            "18_alpha_test_date_fba.gsp",
            "19_fog_dither_scanmsk.gsp",
            "20_tex_blend_fog_combo.gsp",
        ];
        for name in fixtures {
            let path = root.join("tests").join("gs_render").join(name);
            let script = std::fs::read_to_string(&path).expect("read fixture");
            assert_gsp_matches_sw(&script, name);
        }

        // Verify secondary PSMCT16 surfaces on fixtures 09 (sub-byte FBMSK), 18 (DATE+FBA), 19 (DTHE+DIMX).
        let secondary_checks: &[(&str, u32, u32, PixelFormat, u32, u32)] = &[
            (
                "09_fbmsk_psm16_24_adc.gsp",
                2 * BLOCKS_PER_PAGE,
                1,
                PixelFormat::Psmct16,
                16,
                16,
            ),
            (
                "18_alpha_test_date_fba.gsp",
                16 * BLOCKS_PER_PAGE,
                1,
                PixelFormat::Psmct16,
                16,
                16,
            ),
            (
                "19_fog_dither_scanmsk.gsp",
                16 * BLOCKS_PER_PAGE,
                1,
                PixelFormat::Psmct16,
                16,
                16,
            ),
        ];
        for &(name, bp, bw, fmt, w, h) in secondary_checks {
            let path = root.join("tests").join("gs_render").join(name);
            let script = std::fs::read_to_string(&path).expect("read secondary fixture");
            let mut sw = GsBackend::new_sw();
            let mut vk = try_vulkan_backend().expect("vk");
            execute_gsp_script_backend(&mut sw, &script).expect("sw exec");
            execute_gsp_script_backend(&mut vk, &script).expect("vk exec");
            let px_sw = sw.readout_surface_rgba8(bp, bw, fmt, w, h).expect("sw");
            let px_vk = vk.readout_surface_rgba8(bp, bw, fmt, w, h).expect("vk");
            assert_eq!(
                px_sw, px_vk,
                "secondary 16-bit surface mismatch on {name} (bp={bp}, fmt={fmt:?})"
            );
        }
    }

    #[test]
    fn hazards_h1_alpha_gt_80_h2_overlapping_afail_h3_psmct24_date_and_g023_flat_fog_match_sw() {
        if try_vulkan_backend().is_none() {
            return;
        }
        // Exercises:
        // - H1: C = As = 0xFF (> 0x80) SrcOver and C = FIX = 0xC0 (> 0x80) blends (must use exact feedback, never UNORM clamp).
        // - H2: 2-pass overlapping AFAIL (FB_ONLY, ZB_ONLY, RGB_ONLY) + PSMCT16 RGB_ONLY -> FB_ONLY (G-024).
        // - H3: PSMCT24 shared-bit-31 DATE + ALPHA C=Ad=0x80 (G-025) + self-overlapping DATE flip.
        // - G-023: Flat-shaded (IIP=0) triangle & line linear Q8 fog interpolation.
        let script = "\
            surface 0 1 PSMCT32 64 32
            reg PRMODECONT 1
            reg XYOFFSET_1 0
            reg SCISSOR_1 0x001F_0000_003F_0000
            reg FRAME_1 0x0000_0000_0001_0000
            reg ZBUF_1 0x0000_0000_0000_0030
            reg TEST_1 0x0003_0000
            reg COLCLAMP 1

            # Clear 64x32 to RGBA(0x40, 0x60, 0x80, 0x20), Z=100
            reg PRIM 6
            reg RGBAQ 0x3F800000_20806040
            reg XYZ2 0x00000064_0000_0000
            reg XYZ2 0x00000064_0200_0400

            # H1a: As = 0xFF (> 0x80) SrcOver (A=0, B=1, C=0, D=1) over [0..16, 0..16)
            reg ALPHA_1 0x0000_0000_0000_0044
            reg PRIM 0x0046
            reg RGBAQ 0x3F800000_FF20A0E0
            reg XYZ2 0x00000080_0000_0000
            reg XYZ2 0x00000080_0100_0100

            # H1b: FIX = 0xC0 (> 0x80) with (Cs - Cd)*FIX + Cd over [16..32, 0..16)
            reg ALPHA_1 0x0000_00C0_0000_0064
            reg RGBAQ 0x3F800000_6030C090
            reg XYZ2 0x00000080_0000_0100
            reg XYZ2 0x00000080_0100_0200

            # H2: 2-pass ATE (ATST=GEQUAL, AREF=0x80) with AFAIL=RGB_ONLY (3), then ZB_ONLY (2), then FB_ONLY (1)
            # Draw 1: A=0x40 fails ATE -> RGB_ONLY writes RGB=(0xE0,0x40,0x10), preserves old A=0x20 & Z=100
            reg TEST_1 0x0003_C80D
            reg PRIM 6
            reg RGBAQ 0x3F800000_401040E0
            reg XYZ2 0x00000200_0000_0200
            reg XYZ2 0x00000200_0100_0300
            # Draw 2: A=0x40 fails ATE -> ZB_ONLY (AFAIL=2) writes Z=300 over [36..44, 4..12)
            reg TEST_1 0x0003_880D
            reg RGBAQ 0x3F800000_40FFFFFF
            reg XYZ2 0x0000012C_0040_0240
            reg XYZ2 0x0000012C_00C0_02C0
            # Draw 3: ZTST=GEQUAL, Z=200 over [32..48, 0..16): passes outside [36..44, 4..12) (Z=100), fails inside (Z=300)!
            reg TEST_1 0x0007_0000
            reg RGBAQ 0x3F800000_8011DD55
            reg XYZ2 0x000000C8_0000_0200
            reg XYZ2 0x000000C8_0100_0300

            # H3a: Self-overlapping DATE flip on [48..64, 0..16):
            #   First flip alpha bit 7 ON for [52..60, 4..12), then draw DATE(DATM=1) over [48..64, 0..16).
            reg TEST_1 0x0003_0000
            reg RGBAQ 0x3F800000_80556677
            reg XYZ2 0x00000064_0040_0340
            reg XYZ2 0x00000064_00C0_03C0
            reg TEST_1 0x0003_C000
            reg RGBAQ 0x3F800000_10AABBCC
            reg XYZ2 0x00000064_0000_0300
            reg XYZ2 0x00000064_0100_0400

            # H3b: PSMCT24 mode on FBP=0 over [48..64, 16..32):
            #   Write bit-31 (alpha=0x80) via PSMCT32 on [52..60, 20..28), then switch to PSMCT24
            #   and test DATE(DATM=1) + ALPHA C=Ad (=0x80 per G-025) over [48..64, 16..32).
            reg TEST_1 0x0003_0000
            reg RGBAQ 0x3F800000_80224466
            reg XYZ2 0x00000064_0140_0340
            reg XYZ2 0x00000064_01C0_03C0
            reg FRAME_1 0x0000_0000_0101_0000
            reg TEST_1 0x0003_C000
            reg ALPHA_1 0x0000_0000_0000_0054
            reg PRIM 0x0046
            reg RGBAQ 0x3F800000_40EE8822
            reg XYZ2 0x00000064_0100_0300
            reg XYZ2 0x00000064_0200_0400

            # G-023: Flat-shaded (IIP=0, FGE=1) triangle over [0..32, 16..32) with varying per-vertex fog!
            reg FRAME_1 0x0000_0000_0001_0000
            reg TEST_1 0x0003_0000
            reg FOGCOL 0x00E04020
            reg PRIM 0x0023
            reg RGBAQ 0x3F800000_802080E0
            reg XYZF2 0x00000064_0100_0000
            reg XYZF2 0x80000064_0100_0200
            reg XYZF2 0xFF000064_0200_0100
        ";
        assert_gsp_matches_sw(script, "H1/H2/H3/G-023 hazards");
    }

    #[test]
    fn gpu_channel_shuffles_psmt8_psmt8h_psmct16_and_self_sample_match_sw_with_zero_cpu_readbacks()
    {
        let Some(mut vk) = try_vulkan_backend() else {
            return;
        };
        let mut sw = GsBackend::new_sw();

        // Build a 64x32 PSMCT32 render target at FBP=10 (TBP=0x140) with a rich Gouraud gradient,
        // upload a non-trivial 256-entry PSMCT32 CLUT at CBP=0x280, then perform:
        // 1) 8 vertical strips (8 px wide) sampling FBP=10 as PSMT8 (TBW=1, TBP=0x140) -> FBP=0 [0..64, 0..8)
        // 2) 4 vertical strips (16 px wide) sampling FBP=10 as PSMCT16 (TBW=1, TBP=0x140, TEXA) -> FBP=0 [0..64, 8..16)
        // 3) Fullscreen PSMT8H (TBW=1, TBP=0x140) extracting Alpha channel -> FBP=0 [0..64, 16..24)
        // 4) Self-sample PSMT8H (`src_fbp == dst_fbp == 0`) -> FBP=0 [0..64, 24..32)
        // Assert: 0 diff pixels vs SW, 0 CPU RT readbacks, and >= 3 folded shuffles!
        let mut script = String::from(
            "\
            surface 0 1 PSMCT32 64 32
            reg PRMODECONT 1
            reg XYOFFSET_1 0
            reg SCISSOR_1 0x001F_0000_003F_0000
            reg ZBUF_1 0x0000_0001_0000_0030
            reg TEST_1 0x0003_0000
            reg TEX1_1 0
            reg CLAMP_1 0x5
            reg TEXA 0x0000_0090_0000_8030

            # Upload 256-entry PSMCT32 CLUT (16x16 = 64 QWC) at DBP=0x280, DBW=1
            reg BITBLTBUF 0x0001_0280_0000_0000
            reg TRXPOS 0
            reg TRXREG 0x0000_0010_0000_0010
            reg TRXDIR 0
            ",
        );
        for i in (0..256u32).step_by(2) {
            let entry = |idx: u32| -> u32 {
                let r = (idx.wrapping_mul(3) ^ 0x5A) & 0xFF;
                let g = (255 - idx) & 0xFF;
                let b = (idx.wrapping_mul(7).wrapping_add(19)) & 0xFF;
                let a = (idx >> 1) & 0xFF;
                (a << 24) | (b << 16) | (g << 8) | r
            };
            let lo = u64::from(entry(i));
            let hi = u64::from(entry(i + 1));
            script.push_str(&format!("reg HWREG 0x{:016X}\n", (hi << 32) | lo));
        }
        // Render gradient into FBP=10 (64x32 PSMCT32)
        script.push_str(
            "\
            reg FRAME_1 0x0000_0000_0001_000A
            reg PRIM 0x000B
            reg RGBAQ 0x3F800000_10FF2010
            reg XYZ2 0x0000_0000
            reg RGBAQ 0x3F800000_7010FF40
            reg XYZ2 0x0000_0400
            reg RGBAQ 0x3F800000_E04010FF
            reg XYZ2 0x0200_0000
            reg RGBAQ 0x3F800000_C0FFE030
            reg XYZ2 0x0200_0400

            # Switch destination to FBP=0 (64x32 PSMCT32)
            reg FRAME_1 0x0000_0000_0001_0000
            ",
        );

        // 1) PSMT8 (PSM=0x13) with CBP=0x280, CPSM=0, CSM=0, CLD=1, 128x64 (TW=7, TH=6), Decal, TCC=1
        //    8 vertical 8-px strips -> FBP=0 [0..64, 0..8)
        let tex0_t8: u64 = 0x140
            | (1u64 << 14)
            | (0x13u64 << 20)
            | (7u64 << 26)
            | (6u64 << 30)
            | (1u64 << 34)
            | (1u64 << 35)
            | (0x280u64 << 37)
            | (1u64 << 61);
        script.push_str(&format!(
            "reg TEX0_1 0x{tex0_t8:016X}\nreg PRIM 0x0116\nreg RGBAQ 0x3F800000_80808080\n"
        ));
        for s in 0..8u32 {
            let x0 = s * 8;
            let x1 = x0 + 8;
            let u0 = s * 16;
            let u1 = u0 + 8;
            script.push_str(&format!(
                "reg UV 0x{:08X}\nreg XYZ2 0x{:08X}\nreg UV 0x{:08X}\nreg XYZ2 0x{:08X}\n",
                u0 * 16,
                x0 * 16,
                (8 * 16) << 16 | (u1 * 16),
                (8 * 16) << 16 | (x1 * 16),
            ));
        }

        // 2) PSMCT16 (PSM=0x02), 64x64 (TW=6, TH=6), Decal, TCC=1
        //    4 vertical 16-px strips -> FBP=0 [0..64, 8..16)
        let tex0_16: u64 = 0x140
            | (1u64 << 14)
            | (0x02u64 << 20)
            | (6u64 << 26)
            | (6u64 << 30)
            | (1u64 << 34)
            | (1u64 << 35);
        script.push_str(&format!("reg TEX0_1 0x{tex0_16:016X}\n"));
        for s in 0..4u32 {
            let x0 = s * 16;
            let x1 = x0 + 16;
            script.push_str(&format!(
                "reg UV 0x{:08X}\nreg XYZ2 0x{:08X}\nreg UV 0x{:08X}\nreg XYZ2 0x{:08X}\n",
                (8 * 16) << 16 | (x0 * 16),
                (8 * 16) << 16 | (x0 * 16),
                (16 * 16) << 16 | (x1 * 16),
                (16 * 16) << 16 | (x1 * 16),
            ));
        }

        // 3) PSMT8H (PSM=0x1B) from FBP=10 (TBP=0x140), 64x32 (TW=6, TH=5) -> FBP=0 [0..64, 16..24)
        let tex0_8h: u64 = 0x140
            | (1u64 << 14)
            | (0x1Bu64 << 20)
            | (6u64 << 26)
            | (5u64 << 30)
            | (1u64 << 34)
            | (1u64 << 35)
            | (0x280u64 << 37)
            | (1u64 << 61);
        script.push_str(&format!(
            "reg TEX0_1 0x{tex0_8h:016X}\n\
             reg UV 0x{:08X}\nreg XYZ2 0x{:08X}\nreg UV 0x{:08X}\nreg XYZ2 0x{:08X}\n",
            0u32,
            (16 * 16) << 16,
            (8 * 16) << 16 | (64 * 16),
            (24 * 16) << 16 | (64 * 16),
        ));

        // 4) Self-sample PSMT8H (`src_fbp == dst_fbp == 0`, TBP=0x000) reading [0..64, 0..8) -> [0..64, 24..32)
        let tex0_self_8h: u64 = (1u64 << 14)
            | (0x1Bu64 << 20)
            | (6u64 << 26)
            | (5u64 << 30)
            | (1u64 << 34)
            | (1u64 << 35)
            | (0x280u64 << 37)
            | (1u64 << 61);
        script.push_str(&format!(
            "reg TEX0_1 0x{tex0_self_8h:016X}\n\
             reg UV 0x{:08X}\nreg XYZ2 0x{:08X}\nreg UV 0x{:08X}\nreg XYZ2 0x{:08X}\n",
            0u32,
            (24 * 16) << 16,
            (8 * 16) << 16 | (64 * 16),
            (32 * 16) << 16 | (64 * 16),
        ));

        execute_gsp_script_backend(&mut sw, &script).expect("sw shuffle");
        execute_gsp_script_backend(&mut vk, &script).expect("vk shuffle");
        vk.flush();

        if let GsBackend::Vulkan(ref v) = vk {
            let st = v.tex_cache_stats();
            assert_eq!(
                st.cpu_rt_readbacks, 0,
                "GPU Channel Shuffles must perform 0 CPU RT readbacks, got {}",
                st.cpu_rt_readbacks
            );
            assert!(
                st.channel_shuffles_folded >= 4,
                "expected >= 4 folded channel shuffles (PSMT8 + PSMCT16 + PSMT8H + self-8H), got {}",
                st.channel_shuffles_folded
            );
            assert!(
                st.channel_shuffle_strips >= 14,
                "expected >= 14 shuffle strips (8 + 4 + 1 + 1), got {}",
                st.channel_shuffle_strips
            );
        }

        let px_sw = sw
            .readout_surface_rgba8(0, 1, PixelFormat::Psmct32, 64, 32)
            .expect("sw");
        let px_vk = vk
            .readout_surface_rgba8(0, 1, PixelFormat::Psmct32, 64, 32)
            .expect("vk");
        assert_eq!(
            px_sw, px_vk,
            "GPU Channel Shuffles (PSMT8, PSMCT16, PSMT8H, self-sample) must match SW GS bit-for-bit"
        );
    }

    #[test]
    fn vulkan_pcrtc_readout_matches_sw_across_circuits_merge_modes_formats_and_interlace() {
        let Some(mut vk) = try_vulkan_backend() else {
            return;
        };
        let mut sw = GsBackend::new_sw();

        // Render two distinct surfaces:
        // - FBP=0 (64x32 PSMCT32): gradient with varying alpha (for MMOD=0 per-pixel alpha merge)
        // - FBP=8 (64x32 PSMCT16): solid RGB5551 sprite + CPU-uploaded corner
        let setup = "\
            reg PRMODECONT 1
            reg XYOFFSET_1 0
            reg SCISSOR_1 0x001F_0000_003F_0000
            reg ZBUF_1 0x0000_0001_0000_0030
            reg TEST_1 0x0003_0000

            # FBP=0 PSMCT32 gradient
            reg FRAME_1 0x0000_0000_0001_0000
            reg PRIM 0x000B
            reg RGBAQ 0x3F800000_201040F0
            reg XYZ2 0x0000_0000
            reg RGBAQ 0x3F800000_60F02010
            reg XYZ2 0x0000_0400
            reg RGBAQ 0x3F800000_8010F030
            reg XYZ2 0x0200_0000
            reg RGBAQ 0x3F800000_40E0C020
            reg XYZ2 0x0200_0400

            # FBP=8 PSMCT16 sprite
            reg FRAME_1 0x0000_0000_0201_0008
            reg PRIM 6
            reg RGBAQ 0x3F800000_8030A0E0
            reg XYZ2 0x0000_0000
            reg XYZ2 0x0200_0400
        ";
        execute_gsp_script_backend(&mut sw, setup).expect("sw setup");
        execute_gsp_script_backend(&mut vk, setup).expect("vk setup");

        let write_priv = |sw: &mut GsBackend, vk: &mut GsBackend, off: u32, val: u64| {
            sw.write_privileged_display(off, val);
            vk.write_privileged_display(off, val);
        };

        // Helper to pack DISPLAY1/2 (DX, DY, MAGH, MAGV, DW, DH).
        let pack_disp = |dx: u64, dy: u64, magh: u64, magv: u64, dw: u64, dh: u64| -> u64 {
            dx | (dy << 12) | (magh << 23) | (magv << 27) | (dw << 32) | (dh << 44)
        };
        // Helper to pack DISPFB1/2 (FBP, FBW, PSM, DBX, DBY).
        let pack_dispfb = |fbp: u64, fbw: u64, psm: u64, dbx: u64, dby: u64| -> u64 {
            fbp | (fbw << 9) | (psm << 15) | (dbx << 32) | (dby << 43)
        };

        write_priv(&mut sw, &mut vk, 0x00E0, 0x0033_2211); // BGCOLOR R=0x11, G=0x22, B=0x33
        write_priv(&mut sw, &mut vk, 0x0070, pack_dispfb(0, 1, 0, 0, 0)); // DISPFB1: FBP=0, FBW=1, PSMCT32
        write_priv(&mut sw, &mut vk, 0x0080, pack_disp(0, 0, 0, 0, 31, 15)); // DISPLAY1: 32x16
        write_priv(&mut sw, &mut vk, 0x0090, pack_dispfb(8, 1, 2, 4, 2)); // DISPFB2: FBP=8, FBW=1, PSMCT16, DBX=4, DBY=2
        write_priv(&mut sw, &mut vk, 0x00A0, pack_disp(8, 4, 0, 0, 31, 15)); // DISPLAY2: offset (8,4), 32x16

        let cases: &[(u64, u64, VsyncField, &str)] = &[
            (0x0001, 0x0, VsyncField::Even, "EN1-only progressive"),
            (
                0x0002,
                0x0,
                VsyncField::Even,
                "EN2-only PSMCT16 progressive",
            ),
            (
                (0x40u64 << 8) | 0x0003,
                0x0,
                VsyncField::Even,
                "EN1+EN2 MMOD=0 (alpha1) SLBG=0",
            ),
            (
                (0x40u64 << 8) | (1 << 6) | 0x0003,
                0x0,
                VsyncField::Even,
                "EN1+EN2 MMOD=1 (ALP=0x40) SLBG=0",
            ),
            (
                (0x60u64 << 8) | (1 << 7) | (1 << 6) | 0x0003,
                0x0,
                VsyncField::Even,
                "EN1+EN2 MMOD=1 SLBG=1 (BGCOLOR)",
            ),
            (0x0001, 0x1, VsyncField::Odd, "EN1 INT=1 FFMD=0 (Field) Odd"),
            (
                0x0003,
                0x3,
                VsyncField::Odd,
                "EN1+EN2 INT=1 FFMD=1 (Frame) Odd",
            ),
        ];

        for &(pmode, smode2, field, label) in cases {
            write_priv(&mut sw, &mut vk, 0x0000, pmode);
            write_priv(&mut sw, &mut vk, 0x0020, smode2);
            let f_sw = sw.readout_pcrtc_frame(field);
            let f_vk = vk.readout_pcrtc_frame(field);
            assert_eq!(f_sw, f_vk, "PCRTC mismatch on case: {label}");
        }
    }

    #[test]
    fn vk_pipeline_cache_disk_cold_warm_and_tampered_recovery() {
        use super::VulkanGsBackend;
        use crate::geometry::BlendAccuracy;

        let dir =
            std::env::temp_dir().join(format!("ps2_gs_vk_pcache_gpu_test_{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        let cache_path = dir.join("vk_pipeline_cache.bin");
        let _ = std::fs::remove_file(&cache_path);

        let draw_and_verify = |vk: &mut VulkanGsBackend| {
            vk.write_internal_reg(gs_reg::PRMODECONT, 1);
            vk.write_internal_reg(gs_reg::FRAME_1, 0x0000_0000_0001_0000);
            vk.write_internal_reg(gs_reg::ZBUF_1, 0x0000_0001_0000_0020);
            vk.write_internal_reg(gs_reg::XYOFFSET_1, 0);
            vk.write_internal_reg(gs_reg::SCISSOR_1, 0x001F_0000_003F_0000);
            vk.write_internal_reg(gs_reg::TEST_1, 0x0003_0000);
            vk.write_internal_reg(gs_reg::COLCLAMP, 1);
            vk.write_internal_reg(gs_reg::PRIM, 6);
            vk.write_internal_reg(gs_reg::RGBAQ, 0x3F80_0000_8011_22EE);
            vk.write_internal_reg(gs_reg::XYZ2, 0x0000_0000);
            vk.write_internal_reg(gs_reg::XYZ2, 0x0080_0080);
            vk.flush().expect("flush");
            let px = vk
                .readout_surface_rgba8(0, 1, PixelFormat::Psmct32, 8, 8)
                .expect("readout");
            assert_eq!(&px[0..4], &[0xEE, 0x22, 0x11, 0x80]);
        };

        // 1. Cold run: missing cache -> compile -> explicit save_pipeline_cache() -> verify file.
        {
            let mut vk = match VulkanGsBackend::new_with_cache_path(
                BlendAccuracy::DualSrcFast,
                Some(cache_path.clone()),
            ) {
                Ok(b) => b,
                Err(err) => {
                    eprintln!("skipping Vulkan GPU cache test (no Vulkan 1.1 device): {err}");
                    let _ = std::fs::remove_dir_all(&dir);
                    return;
                }
            };
            let t0 = vk.telemetry();
            assert!(!t0.pipeline_cache_loaded_from_disk);
            assert_eq!(t0.pipeline_cache_loaded_bytes, 0);
            draw_and_verify(&mut vk);
            assert!(vk.telemetry().pipelines_compiled >= 1);
            let saved = vk.save_pipeline_cache().expect("save_pipeline_cache");
            assert!(
                saved > 0,
                "expected non-empty VkPipelineCache saved to disk"
            );
            assert!(cache_path.exists());
        }

        // 2. Warm run: reload from disk -> verify loaded_from_disk == true & bytes > 0.
        {
            let mut vk = VulkanGsBackend::new_with_cache_path(
                BlendAccuracy::DualSrcFast,
                Some(cache_path.clone()),
            )
            .expect("warm vk init");
            let t = vk.telemetry();
            assert!(
                t.pipeline_cache_loaded_from_disk,
                "expected warm reload from persisted VkPipelineCache"
            );
            assert!(t.pipeline_cache_loaded_bytes > 0);
            assert!(vk.pipeline_cache_discarded_reason().is_none());
            draw_and_verify(&mut vk);
        }

        // 3. Tampered run: corrupt outer pipeline_cache_uuid byte -> must discard cleanly & succeed!
        {
            let mut bytes = std::fs::read(&cache_path).expect("read cache");
            assert!(bytes.len() > 32);
            bytes[24] ^= 0xFF;
            std::fs::write(&cache_path, &bytes).expect("write tampered cache");

            let mut vk = VulkanGsBackend::new_with_cache_path(
                BlendAccuracy::DualSrcFast,
                Some(cache_path.clone()),
            )
            .expect("tampered cache must not fail init");
            let t = vk.telemetry();
            assert!(!t.pipeline_cache_loaded_from_disk);
            assert!(vk.pipeline_cache_discarded_reason().is_some());
            draw_and_verify(&mut vk);
        }

        // Verify no leftover `.tmp.*` files remain in `dir`.
        for entry in std::fs::read_dir(&dir).expect("read_dir").flatten() {
            let name = entry.file_name().to_string_lossy().into_owned();
            assert!(!name.contains(".tmp."), "leftover temp file found: {name}");
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn gpu_dualsrc_and_one_one_blend_sweep_all_safe_equations_match_sw_within_bound() {
        use super::VulkanGsBackend;

        let report = match VulkanGsBackend::run_blend_sweep(None) {
            Ok(r) => r,
            Err(err) => {
                eprintln!("skipping Vulkan GPU blend sweep (no Vulkan 1.1 device): {err}");
                return;
            }
        };

        for eq in &report.equations {
            assert!(
                eq.passed && eq.max_abs_delta <= eq.max_allowed_delta && eq.pixels_gt1 == 0,
                "GPU blend ({},{},*,{}) hw_blend={:?}: max_delta={} (allowed {}), gt1={}",
                eq.a,
                eq.b,
                eq.d,
                eq.hw_blend,
                eq.max_abs_delta,
                eq.max_allowed_delta,
                eq.pixels_gt1
            );
        }
        assert!(report.all_passed);
        assert_eq!(
            report.exact_feedback_draws, 0,
            "statically safe GPU blend sweep must trigger 0 ExactFeedback draws"
        );
        if report.gpu.dual_src_blend {
            assert_eq!(
                report.total_cases, 352,
                "expected 352 GPU blend sweep cases on dualSrcBlend-capable GPU, got {}",
                report.total_cases
            );
            assert!(
                report.dual_src_draws > 0,
                "expected hardware dual-source draws to execute on dualSrcBlend-capable GPU"
            );
        } else {
            assert!(
                report.total_cases >= 256,
                "expected >= 256 non-dual-source GPU blend sweep cases, got {}",
                report.total_cases
            );
        }
    }

    #[test]
    fn vulkan_enumerate_gpus_and_invalid_index_error() {
        use super::{VulkanGsBackend, VulkanGsError};
        use crate::geometry::BlendAccuracy;

        let Ok(gpus) = VulkanGsBackend::enumerate_gpus() else {
            return;
        };
        if gpus.is_empty() {
            return;
        }
        assert_eq!(
            gpus.iter().filter(|g| g.selected_by_default).count(),
            1,
            "exactly one enumerated GPU must be marked selected_by_default"
        );
        for (idx, g) in gpus.iter().enumerate() {
            assert_eq!(g.index, idx);
        }
        let default_idx = gpus
            .iter()
            .position(|g| g.selected_by_default)
            .expect("default gpu");
        let chosen =
            VulkanGsBackend::new_with_options(BlendAccuracy::DualSrcFast, None, Some(default_idx))
                .expect("explicit default gpu_index should initialize");
        assert_eq!(chosen.gpu_info().index, default_idx);
        assert_eq!(chosen.gpu_info().name, gpus[default_idx].name);

        let oob = gpus.len() + 7;
        match VulkanGsBackend::new_with_options(BlendAccuracy::DualSrcFast, None, Some(oob)) {
            Err(VulkanGsError::InvalidGpuIndex {
                requested,
                available,
            }) => {
                assert_eq!(requested, oob);
                assert_eq!(available, gpus.len());
            }
            Ok(_) => panic!("out-of-bounds gpu_index {oob} must fail"),
            Err(other) => panic!("expected InvalidGpuIndex, got {other}"),
        }
    }

    #[test]
    fn tex_in_rt_dim_exceeds_contained_clamp_region_wrap_bilinear_and_write_gen_match_sw() {
        // Headless Vulkan vs SW GS fixture (`0` diff px) where `ColorTarget(FBP=0)` is `64x32`
        // (`FBW=1`) while `TEX0` declares oversized power-of-two `128x64` (`TW=7, TH=6, TBW=1`):
        // (1) Contained `CLAMP`, (2) Contained `REGION_CLAMP` with edge bilinear,
        // (3) Contained `REGION_REPEAT` wrap (`(MINU|MAXU)=63 < 64`, `(MINV|MAXV)=31 < 32`),
        // (4) Interior bilinear under `REPEAT`, AND
        // (5) Subsequent RT write bumps `write_gen`, forcing a fresh GPU copy (never stale cache!)
        // — ALL with `cpu_rb == 0` and `0` diff pixels vs SW GS!
        let Some(mut vk) = try_vulkan_backend() else {
            return;
        };
        let mut sw = GsBackend::new_sw();

        let tex0_128x64_fbp0: u64 = (1u64 << 14) // TBW=1 (64 px)
            | (7u64 << 26) // TW=7 (128)
            | (6u64 << 30) // TH=6 (64)
            | (1u64 << 34) // TCC=1
            | (1u64 << 35); // TFX=DECAL
        let clamp_edge = 0x5u64; // WMS=CLAMP(1), WMT=CLAMP(1)
        let clamp_region_clamp = 2u64
            | (2u64 << 2)
            | (63u64 << 14) // MAXU=63
            | (31u64 << 34); // MAXV=31
        let clamp_region_repeat = 3u64
            | (3u64 << 2)
            | (0x1Fu64 << 4) // MINU=0x1F
            | (0x20u64 << 14) // MAXU=0x20 -> (0x1F|0x20)=63 < 64
            | (0x0Fu64 << 24) // MINV=0x0F
            | (0x10u64 << 34); // MAXV=0x10 -> (0x0F|0x10)=31 < 32
        let tex1_bilinear: u64 = (1u64 << 5) | (1u64 << 6); // MMAG=1, MMIN=1

        let setup_src_rt = |b: &mut GsBackend, c_left: u32, c_right: u32| {
            b.write_internal_reg(gs_reg::PRMODECONT, 1);
            b.write_internal_reg(gs_reg::FRAME_1, 1u64 << 16); // FBP=0, FBW=1, PSMCT32
            b.write_internal_reg(gs_reg::ZBUF_1, 0x0000_0001_0000_0030);
            b.write_internal_reg(gs_reg::XYOFFSET_1, 0);
            b.write_internal_reg(gs_reg::SCISSOR_1, (31u64 << 48) | (63u64 << 16));
            b.write_internal_reg(gs_reg::TEST_1, 0x0003_0000);
            b.write_internal_reg(gs_reg::PRIM, 6);
            // Left half [0..32, 0..32) = c_left
            b.write_internal_reg(gs_reg::RGBAQ, 0x3F80_0000_0000_0000 | u64::from(c_left));
            b.write_internal_reg(gs_reg::XYZ2, 0);
            b.write_internal_reg(gs_reg::XYZ2, (32u64 << 20) | (32u64 << 4));
            // Right half [32..64, 0..32) = c_right
            b.write_internal_reg(gs_reg::RGBAQ, 0x3F80_0000_0000_0000 | u64::from(c_right));
            b.write_internal_reg(gs_reg::XYZ2, 32u64 << 4);
            b.write_internal_reg(gs_reg::XYZ2, (32u64 << 20) | (64u64 << 4));
        };

        let sample_sprite = |b: &mut GsBackend,
                             dst_fbp: u32,
                             tex1: u64,
                             clamp: u64,
                             u0_fp: u16,
                             v0_fp: u16,
                             u1_fp: u16,
                             v1_fp: u16,
                             x0: u16,
                             y0: u16,
                             x1: u16,
                             y1: u16| {
            b.write_internal_reg(gs_reg::FRAME_1, u64::from(dst_fbp) | (1u64 << 16));
            b.write_internal_reg(gs_reg::SCISSOR_1, (31u64 << 48) | (63u64 << 16));
            b.write_internal_reg(gs_reg::TEXFLUSH, 0);
            b.write_internal_reg(gs_reg::TEX1_1, tex1);
            b.write_internal_reg(gs_reg::CLAMP_1, clamp);
            b.write_internal_reg(gs_reg::TEX0_1, tex0_128x64_fbp0);
            b.write_internal_reg(gs_reg::PRIM, 0x0116); // Sprite + TME + FST
            b.write_internal_reg(gs_reg::RGBAQ, 0x3F80_0000_8080_8080);
            b.write_internal_reg(gs_reg::UV, u64::from(u0_fp) | (u64::from(v0_fp) << 16));
            b.write_internal_reg(gs_reg::XYZ2, (u64::from(x0) << 4) | (u64::from(y0) << 20));
            b.write_internal_reg(gs_reg::UV, u64::from(u1_fp) | (u64::from(v1_fp) << 16));
            b.write_internal_reg(gs_reg::XYZ2, (u64::from(x1) << 4) | (u64::from(y1) << 20));
        };

        for b in [&mut sw, &mut vk] {
            setup_src_rt(b, 0x8020_40E0, 0x80E0_8020);
            // Draw into dst FBP=4 (pages 4..5, separate from FBP=0):
            // Q1 [0..16, 0..16): Contained CLAMP (nearest, u=[2, 60], v=[2, 28])
            sample_sprite(
                b,
                4,
                0,
                clamp_edge,
                2 * 16,
                2 * 16,
                60 * 16,
                28 * 16,
                0,
                0,
                16,
                16,
            );
            // Q2 [16..32, 0..16): Contained REGION_CLAMP with full-edge bilinear (u=[0, 64], v=[0, 32])
            sample_sprite(
                b,
                4,
                tex1_bilinear,
                clamp_region_clamp,
                0,
                0,
                64 * 16,
                32 * 16,
                16,
                0,
                32,
                16,
            );
            // Q3 [32..48, 0..16): Contained REGION_REPEAT wrap (u=[0, 128] wraps into [32..63])
            sample_sprite(
                b,
                4,
                0,
                clamp_region_repeat,
                0,
                0,
                128 * 16,
                64 * 16,
                32,
                0,
                48,
                16,
            );
            // Q4 [48..64, 0..16): Interior bilinear under REPEAT (u=[2, 60], v=[2, 28])
            sample_sprite(
                b,
                4,
                tex1_bilinear,
                0,
                2 * 16,
                2 * 16,
                60 * 16,
                28 * 16,
                48,
                0,
                64,
                16,
            );
        }

        let telem1 = vk.telemetry();
        assert_eq!(
            telem1.cpu_rt_readbacks, 0,
            "contained dim-exceeds-RT draws must perform 0 CPU readbacks (got {:?})",
            telem1.cpu_rb_reasons
        );
        assert!(
            telem1.rt_fast_copies >= 1,
            "expected >= 1 GPU RT fast copy for contained dim-exceeds-RT draws"
        );
        let rt_copies_after_pass1 = telem1.rt_fast_copies;

        // Pass 2: Overwrite FBP=0 with completely different colors and re-sample into [0..64, 16..32)
        // of FBP=4 using the exact same TexCacheKey — `write_gen` MUST force a fresh GPU RT copy!
        for b in [&mut sw, &mut vk] {
            setup_src_rt(b, 0x80F0_1090, 0x8010_D0F0);
            sample_sprite(
                b,
                4,
                tex1_bilinear,
                clamp_region_clamp,
                0,
                0,
                64 * 16,
                32 * 16,
                0,
                16,
                64,
                32,
            );
        }

        let telem2 = vk.telemetry();
        assert_eq!(
            telem2.cpu_rt_readbacks, 0,
            "write_gen refresh must still perform 0 CPU readbacks"
        );
        assert!(
            telem2.rt_fast_copies > rt_copies_after_pass1,
            "subsequent RT write must bump write_gen and force a fresh GPU RT copy ({} -> {})",
            rt_copies_after_pass1,
            telem2.rt_fast_copies
        );

        let sw_px = sw
            .readout_surface_rgba8(4 * BLOCKS_PER_PAGE, 1, PixelFormat::Psmct32, 64, 32)
            .expect("sw readout");
        let vk_px = vk
            .readout_surface_rgba8(4 * BLOCKS_PER_PAGE, 1, PixelFormat::Psmct32, 64, 32)
            .expect("vk readout");
        assert_eq!(
            vk_px, sw_px,
            "contained dim-exceeds-RT GPU fast-copy + write_gen refresh must have 0 diff px vs SW GS"
        );
    }

    #[test]
    fn tex_in_rt_dim_exceeds_edge_bilinear_and_repeat_wrap_fallback_to_edram_match_sw() {
        // Headless Vulkan vs SW GS fixture (`0` diff px) verifying SAFE `edram` fallback
        // (`cpu_rb >= 1`, `dim_exceeds_rt >= 1`) whenever sampling crosses `t.width = 64` on a
        // `64x32` RT declared as `128x64` (`TW=7, TH=6, TBW=1`):
        // (1) Out-of-RT bilinear at edge (`u = 63.5`, `CLAMP`, `MMAG=1` -> `u1 = 64 >= 64`), and
        // (2) `REPEAT` wrap crossing `t.width` (`u = [60, 72]`, `WMS=REPEAT`, nearest).
        let Some(mut vk) = try_vulkan_backend() else {
            return;
        };
        let mut sw = GsBackend::new_sw();

        let tex0_128x64_fbp0: u64 =
            (1u64 << 14) | (7u64 << 26) | (6u64 << 30) | (1u64 << 34) | (1u64 << 35);
        let tex1_bilinear: u64 = (1u64 << 5) | (1u64 << 6);

        let run_case = |b: &mut GsBackend, use_bilinear_edge: bool| {
            // Seed page 1 (`TBP=32`, right next to `FBP=0` page 0) via `TRXDIR=0` with bright
            // cyan so texels at `u >= 64` (which wrap into page 1 under `TBW=1`) are distinctly
            // non-zero and differ from `FBP=0`'s red pixels!
            b.write_internal_reg(gs_reg::BITBLTBUF, (1u64 << 48) | (32u64 << 32)); // DBP=32, DBW=1, PSMCT32
            b.write_internal_reg(gs_reg::TRXPOS, 0);
            b.write_internal_reg(gs_reg::TRXREG, (32u64 << 32) | 64u64);
            b.write_internal_reg(gs_reg::TRXDIR, 0);
            for _ in 0..(64 * 32 / 2) {
                b.write_internal_reg(gs_reg::HWREG, 0x80FF_FF00_80FF_FF00);
            }

            // Render red into `ColorTarget(FBP=0, 64x32)`.
            b.write_internal_reg(gs_reg::PRMODECONT, 1);
            b.write_internal_reg(gs_reg::FRAME_1, 1u64 << 16);
            b.write_internal_reg(gs_reg::ZBUF_1, 0x0000_0001_0000_0030);
            b.write_internal_reg(gs_reg::XYOFFSET_1, 0);
            b.write_internal_reg(gs_reg::SCISSOR_1, (31u64 << 48) | (63u64 << 16));
            b.write_internal_reg(gs_reg::TEST_1, 0x0003_0000);
            b.write_internal_reg(gs_reg::PRIM, 6);
            b.write_internal_reg(gs_reg::RGBAQ, 0x3F80_0000_8010_20F0);
            b.write_internal_reg(gs_reg::XYZ2, 0);
            b.write_internal_reg(gs_reg::XYZ2, (32u64 << 20) | (64u64 << 4));

            // Sample into `FBP=8` (separate pages 8..9):
            b.write_internal_reg(gs_reg::FRAME_1, 8u64 | (1u64 << 16));
            b.write_internal_reg(gs_reg::TEXFLUSH, 0);
            b.write_internal_reg(gs_reg::TEX0_1, tex0_128x64_fbp0);
            b.write_internal_reg(gs_reg::PRIM, 0x0116);
            b.write_internal_reg(gs_reg::RGBAQ, 0x3F80_0000_8080_8080);
            if use_bilinear_edge {
                // Edge bilinear under CLAMP (`u = [62.0, 64.0]` -> `u1 = 64 >= t.width = 64`).
                b.write_internal_reg(gs_reg::TEX1_1, tex1_bilinear);
                b.write_internal_reg(gs_reg::CLAMP_1, 0x5);
                b.write_internal_reg(gs_reg::UV, (4u64 * 16) << 16 | (62u64 * 16));
                b.write_internal_reg(gs_reg::XYZ2, 0);
                b.write_internal_reg(gs_reg::UV, (20u64 * 16) << 16 | (64u64 * 16));
                b.write_internal_reg(gs_reg::XYZ2, (16u64 << 20) | (16u64 << 4));
            } else {
                // Nearest `REPEAT` crossing `t.width = 64` (`u = [60.0, 72.0]`).
                b.write_internal_reg(gs_reg::TEX1_1, 0);
                b.write_internal_reg(gs_reg::CLAMP_1, 0);
                b.write_internal_reg(gs_reg::UV, (4u64 * 16) << 16 | (60u64 * 16));
                b.write_internal_reg(gs_reg::XYZ2, 0);
                b.write_internal_reg(gs_reg::UV, (20u64 * 16) << 16 | (72u64 * 16));
                b.write_internal_reg(gs_reg::XYZ2, (16u64 << 20) | (16u64 << 4));
            }
        };

        // Case A: Out-of-RT bilinear at right edge (`u1 = 64 >= 64`).
        run_case(&mut sw, true);
        run_case(&mut vk, true);
        let telem_a = vk.telemetry();
        assert!(
            telem_a.cpu_rt_readbacks >= 1 && telem_a.tex_in_rt_reasons.dim_exceeds_rt >= 1,
            "out-of-RT edge bilinear must safely fall back to edram (got rb={}, tex_rt={:?})",
            telem_a.cpu_rt_readbacks,
            telem_a.tex_in_rt_reasons
        );
        let sw_a = sw
            .readout_surface_rgba8(8 * BLOCKS_PER_PAGE, 1, PixelFormat::Psmct32, 16, 16)
            .expect("sw a");
        let vk_a = vk
            .readout_surface_rgba8(8 * BLOCKS_PER_PAGE, 1, PixelFormat::Psmct32, 16, 16)
            .expect("vk a");
        assert_eq!(
            vk_a, sw_a,
            "edge bilinear edram fallback must match SW GS 0 diff px"
        );

        // Case B: `REPEAT` wrap crossing `t.width = 64`.
        sw.reset();
        vk.reset();
        run_case(&mut sw, false);
        run_case(&mut vk, false);
        let telem_b = vk.telemetry();
        assert!(
            telem_b.cpu_rt_readbacks >= 1 && telem_b.tex_in_rt_reasons.dim_exceeds_rt >= 1,
            "REPEAT crossing t.width must safely fall back to edram (got rb={}, tex_rt={:?})",
            telem_b.cpu_rt_readbacks,
            telem_b.tex_in_rt_reasons
        );
        let sw_b = sw
            .readout_surface_rgba8(8 * BLOCKS_PER_PAGE, 1, PixelFormat::Psmct32, 16, 16)
            .expect("sw b");
        let vk_b = vk
            .readout_surface_rgba8(8 * BLOCKS_PER_PAGE, 1, PixelFormat::Psmct32, 16, 16)
            .expect("vk b");
        assert_eq!(
            vk_b, sw_b,
            "REPEAT wrap edram fallback must match SW GS 0 diff px"
        );
    }

    #[test]
    fn vk_submit_telemetry_counts_reasons_and_histogram_match() {
        let mut vk = GsBackend::new_vulkan().expect("Vulkan 1.1 device");
        vk.set_profile_timing(true);
        let t0 = vk.telemetry();

        vk.write_internal_reg(gs_reg::PRMODECONT, 1);
        vk.write_internal_reg(gs_reg::FRAME_1, 1u64 << 16);
        vk.write_internal_reg(gs_reg::ZBUF_1, (1u64 << 32) | 0x20);
        vk.write_internal_reg(gs_reg::SCISSOR_1, (63u64 << 16) | (31u64 << 48));
        vk.write_internal_reg(gs_reg::TEST_1, 0x0003_0000);
        vk.write_internal_reg(gs_reg::PRIM, 6);
        vk.write_internal_reg(gs_reg::RGBAQ, 0x3F80_0000_8011_2233);
        vk.write_internal_reg(gs_reg::XYZ2, 0);
        vk.write_internal_reg(gs_reg::XYZ2, (32u64 << 20) | (64u64 << 4));
        vk.flush_frame_end();
        vk.on_frame_end();
        let _ = vk
            .readout_surface_rgba8(0, 1, PixelFormat::Psmct32, 64, 32)
            .expect("readout");

        let t1 = vk.telemetry();
        let d_submits = t1.vk_submits_total.saturating_sub(t0.vk_submits_total);
        let d_reasons = t1.vk_submit_reasons.saturating_sub(t0.vk_submit_reasons);
        let d_hist = t1.vk_submit_hist.saturating_sub(t0.vk_submit_hist);

        assert_eq!(d_submits, d_reasons.total());
        assert_eq!(d_submits, d_hist.total());
        assert_eq!(d_reasons.frame_end, 1);
        assert_eq!(d_reasons.readback, 1);
        // Initial target clears are batched into the FrameEnd submit (0 separate upload submits).
        assert_eq!(d_reasons.upload, 0);
        assert_eq!(d_submits, 2);
    }

    #[test]
    fn command_buffer_batching_fuses_multi_phase_rt_copy_feedback_and_shuffle_into_single_submit() {
        let Some(mut vk) = try_vulkan_backend() else {
            return;
        };
        let mut sw = GsBackend::new_sw();
        vk.set_profile_timing(true);

        // Run a multi-phase frame exercising:
        // (1) Target clears + draw into FBP=0 (64x32 PSMCT32),
        // (2) Phase 2: `rt_copy` from FBP=0 -> FBP=4 (same-key RT copy),
        // (3) Phase 3: Overwrite FBP=0 with a different color (bumps write_gen),
        // (4) Phase 4: Re-sample FBP=0 -> FBP=4 with the EXACT SAME `TexCacheKey` (tests cross-phase
        //     in-place `CachedTexture` reuse + `SHADER_READ_ONLY -> TRANSFER_DST` barrier!),
        // (5) Phase 5: ExactFeedback draw (`COLCLAMP=0` + `ABE=1` on overlapping bbox in FBP=4),
        // (6) Phase 6: External GPU Channel Shuffle (`PSMT8H` from FBP=0 -> FBP=8)
        // — ALL batched into `vk_submits == 1` (`FrameEnd`) with `0` diff px vs SW GS!
        let run_frame = |b: &mut GsBackend| {
            // Seed 256-entry CLUT at CBP=640 (page 20) via TRXDIR=0 before GPU draws start.
            b.write_internal_reg(gs_reg::BITBLTBUF, (1u64 << 48) | (640u64 << 32));
            b.write_internal_reg(gs_reg::TRXPOS, 0);
            b.write_internal_reg(gs_reg::TRXREG, (16u64 << 32) | 16u64);
            b.write_internal_reg(gs_reg::TRXDIR, 0);
            for i in 0..128u32 {
                let c0 =
                    0x8000_0000 | ((i * 2) & 0xFF) | (((255 - i * 2) & 0xFF) << 8) | (0x40 << 16);
                let c1 = 0x8000_0000
                    | ((i * 2 + 1) & 0xFF)
                    | (((254 - i * 2) & 0xFF) << 8)
                    | (0x90 << 16);
                b.write_internal_reg(gs_reg::HWREG, u64::from(c0) | (u64::from(c1) << 32));
            }

            let tex0_ct32_fbp0: u64 =
                (1u64 << 14) | (6u64 << 26) | (5u64 << 30) | (1u64 << 34) | (1u64 << 35);
            let tex0_t8h_fbp0: u64 = (1u64 << 14)
                | (0x1Bu64 << 20) // PSMT8H
                | (6u64 << 26)
                | (5u64 << 30)
                | (1u64 << 34)
                | (1u64 << 35)
                | (640u64 << 37)
                | (1u64 << 61); // CLD=1

            b.write_internal_reg(gs_reg::PRMODECONT, 1);
            b.write_internal_reg(gs_reg::ZBUF_1, 0x0000_0001_0000_0030);
            b.write_internal_reg(gs_reg::XYOFFSET_1, 0);
            b.write_internal_reg(gs_reg::SCISSOR_1, (31u64 << 48) | (63u64 << 16));
            b.write_internal_reg(gs_reg::TEST_1, 0x0003_0000);
            b.write_internal_reg(gs_reg::COLCLAMP, 1);

            // Phase 1: Fill FBP=0 with (0x20, 0x40, 0xA0, 0x15).
            b.write_internal_reg(gs_reg::FRAME_1, 1u64 << 16);
            b.write_internal_reg(gs_reg::PRIM, 6);
            b.write_internal_reg(gs_reg::RGBAQ, 0x3F80_0000_15A0_4020);
            b.write_internal_reg(gs_reg::XYZ2, 0);
            b.write_internal_reg(gs_reg::XYZ2, (32u64 << 20) | (64u64 << 4));

            // Phase 2: Sample FBP=0 -> FBP=4 left half [0..32, 0..32) (rt_copy #1).
            b.write_internal_reg(gs_reg::FRAME_1, 4u64 | (1u64 << 16));
            b.write_internal_reg(gs_reg::TEXFLUSH, 0);
            b.write_internal_reg(gs_reg::TEX1_1, 0);
            b.write_internal_reg(gs_reg::CLAMP_1, 0x5);
            b.write_internal_reg(gs_reg::TEX0_1, tex0_ct32_fbp0);
            b.write_internal_reg(gs_reg::PRIM, 0x0116);
            b.write_internal_reg(gs_reg::RGBAQ, 0x3F80_0000_8080_8080);
            b.write_internal_reg(gs_reg::UV, 0);
            b.write_internal_reg(gs_reg::XYZ2, 0);
            b.write_internal_reg(gs_reg::UV, (32u64 << 20) | (32u64 << 4));
            b.write_internal_reg(gs_reg::XYZ2, (32u64 << 20) | (32u64 << 4));

            // Phase 3: Overwrite FBP=0 with (0xC0, 0x30, 0x10, 0x42).
            b.write_internal_reg(gs_reg::FRAME_1, 1u64 << 16);
            b.write_internal_reg(gs_reg::PRIM, 6);
            b.write_internal_reg(gs_reg::RGBAQ, 0x3F80_0000_4210_30C0);
            b.write_internal_reg(gs_reg::XYZ2, 0);
            b.write_internal_reg(gs_reg::XYZ2, (32u64 << 20) | (64u64 << 4));

            // Phase 4: Re-sample FBP=0 -> FBP=4 right half [32..64, 0..32) (same TexCacheKey -> in-place reuse!).
            b.write_internal_reg(gs_reg::FRAME_1, 4u64 | (1u64 << 16));
            b.write_internal_reg(gs_reg::TEXFLUSH, 0);
            b.write_internal_reg(gs_reg::TEX0_1, tex0_ct32_fbp0);
            b.write_internal_reg(gs_reg::PRIM, 0x0116);
            b.write_internal_reg(gs_reg::UV, 0);
            b.write_internal_reg(gs_reg::XYZ2, 32u64 << 4);
            b.write_internal_reg(gs_reg::UV, (32u64 << 20) | (32u64 << 4));
            b.write_internal_reg(gs_reg::XYZ2, (32u64 << 20) | (64u64 << 4));

            // Phase 5: Overlapping ExactFeedback (`COLCLAMP=0`, `ABE=1`) draw on FBP=4 [16..48, 8..24).
            b.write_internal_reg(gs_reg::COLCLAMP, 0);
            b.write_internal_reg(gs_reg::ALPHA_1, 0x0000_0080_0000_0044); // (Cs-Cd)*As/128+Cd
            b.write_internal_reg(gs_reg::PRIM, 0x0046); // Sprite + ABE
            b.write_internal_reg(gs_reg::RGBAQ, 0x3F80_0000_4055_6677);
            b.write_internal_reg(gs_reg::XYZ2, (8u64 << 20) | (16u64 << 4));
            b.write_internal_reg(gs_reg::XYZ2, (24u64 << 20) | (48u64 << 4));
            b.write_internal_reg(gs_reg::COLCLAMP, 1);

            // Phase 6: External GPU Channel Shuffle (`PSMT8H` of FBP=0 -> FBP=8).
            b.write_internal_reg(gs_reg::FRAME_1, 8u64 | (1u64 << 16));
            b.write_internal_reg(gs_reg::TEXFLUSH, 0);
            b.write_internal_reg(gs_reg::TEX0_1, tex0_t8h_fbp0);
            b.write_internal_reg(gs_reg::PRIM, 0x0116);
            b.write_internal_reg(gs_reg::RGBAQ, 0x3F80_0000_8080_8080);
            b.write_internal_reg(gs_reg::UV, 0);
            b.write_internal_reg(gs_reg::XYZ2, 0);
            b.write_internal_reg(gs_reg::UV, (32u64 << 20) | (64u64 << 4));
            b.write_internal_reg(gs_reg::XYZ2, (32u64 << 20) | (64u64 << 4));
        };

        let t0 = vk.telemetry();
        run_frame(&mut sw);
        run_frame(&mut vk);
        vk.flush_frame_end();
        vk.on_frame_end();
        let t1 = vk.telemetry();

        let d_submits = t1.vk_submits_total.saturating_sub(t0.vk_submits_total);
        let d_reasons = t1.vk_submit_reasons.saturating_sub(t0.vk_submit_reasons);
        assert_eq!(
            d_submits, 1,
            "all 6 multi-phase passes must fuse into 1 FrameEnd submit (got {d_submits}, {d_reasons:?})"
        );
        assert_eq!(d_reasons.frame_end, 1);
        assert_eq!(t1.cpu_rt_readbacks, 0);
        assert!(t1.rt_fast_copies >= 2);
        assert!(t1.exact_feedback_draws_total >= 1);
        assert!(t1.channel_shuffles_folded >= 1);

        let sw_f4 = sw
            .readout_surface_rgba8(4 * BLOCKS_PER_PAGE, 1, PixelFormat::Psmct32, 64, 32)
            .expect("sw f4");
        let vk_f4 = vk
            .readout_surface_rgba8(4 * BLOCKS_PER_PAGE, 1, PixelFormat::Psmct32, 64, 32)
            .expect("vk f4");
        assert_eq!(
            vk_f4, sw_f4,
            "batched FBP=4 (rt_copy reuse + ExactFeedback) must match SW GS 0 diff px"
        );

        let sw_f8 = sw
            .readout_surface_rgba8(8 * BLOCKS_PER_PAGE, 1, PixelFormat::Psmct32, 64, 32)
            .expect("sw f8");
        let vk_f8 = vk
            .readout_surface_rgba8(8 * BLOCKS_PER_PAGE, 1, PixelFormat::Psmct32, 64, 32)
            .expect("vk f8");
        assert_eq!(
            vk_f8, sw_f8,
            "batched FBP=8 (ChannelShuffle) must match SW GS 0 diff px"
        );
    }

    #[test]
    fn command_buffer_batching_flushes_cleanly_on_vertex_ring_capacity_overflow() {
        let Some(mut vk) = try_vulkan_backend() else {
            return;
        };
        let mut sw = GsBackend::new_sw();
        vk.set_profile_timing(true);

        // Phase 1: 16 sprites into FBP=0, followed by a Tex-in-RT draw (hazard records Phase 1
        // into the open cmdbuf, allocating the initial 1 MiB vertex ring with `cmd_open == true`).
        // Phase 2: 5,000 sprites (>1 MiB vertices) exceeds the open 1 MiB vertex ring, forcing a
        // clean mid-frame `Flush` submit + idle reallocation + `FrameEnd` submit with 0 corruption!
        let run_stress = |b: &mut GsBackend| {
            let tex0_ct32_fbp0: u64 =
                (1u64 << 14) | (6u64 << 26) | (5u64 << 30) | (1u64 << 34) | (1u64 << 35);
            b.write_internal_reg(gs_reg::PRMODECONT, 1);
            b.write_internal_reg(gs_reg::FRAME_1, 1u64 << 16);
            b.write_internal_reg(gs_reg::ZBUF_1, 0x0000_0001_0000_0030);
            b.write_internal_reg(gs_reg::XYOFFSET_1, 0);
            b.write_internal_reg(gs_reg::SCISSOR_1, (31u64 << 48) | (63u64 << 16));
            b.write_internal_reg(gs_reg::TEST_1, 0x0003_0000);
            b.write_internal_reg(gs_reg::PRIM, 6);
            for i in 0..16u32 {
                let x = i * 2;
                let col = 0x8000_0000 | ((i * 11) & 0xFF) | (0x44 << 8) | (0x88 << 16);
                b.write_internal_reg(gs_reg::RGBAQ, 0x3F80_0000_0000_0000 | u64::from(col));
                b.write_internal_reg(gs_reg::XYZ2, u64::from(x) << 4);
                b.write_internal_reg(gs_reg::XYZ2, (16u64 << 20) | (u64::from(x + 2) << 4));
            }
            // Hazard phase boundary: sample FBP=0 into FBP=4 so Phase 1 records into open cmdbuf.
            b.write_internal_reg(gs_reg::FRAME_1, 4u64 | (1u64 << 16));
            b.write_internal_reg(gs_reg::TEXFLUSH, 0);
            b.write_internal_reg(gs_reg::TEX1_1, 0);
            b.write_internal_reg(gs_reg::CLAMP_1, 0x5);
            b.write_internal_reg(gs_reg::TEX0_1, tex0_ct32_fbp0);
            b.write_internal_reg(gs_reg::PRIM, 0x0116);
            b.write_internal_reg(gs_reg::RGBAQ, 0x3F80_0000_8080_8080);
            b.write_internal_reg(gs_reg::UV, 0);
            b.write_internal_reg(gs_reg::XYZ2, 0);
            b.write_internal_reg(gs_reg::UV, (32u64 << 20) | (64u64 << 4));
            b.write_internal_reg(gs_reg::XYZ2, (32u64 << 20) | (64u64 << 4));

            // Phase 2: 7,000 sprites back into FBP=0 (>1 MiB vertices -> overflows 1 MiB ring!).
            b.write_internal_reg(gs_reg::FRAME_1, 1u64 << 16);
            b.write_internal_reg(gs_reg::PRIM, 6);
            for i in 0..7_000u32 {
                let x = i & 63;
                let y = (i >> 6) & 31;
                let col = 0x8000_0000
                    | ((i * 7) & 0xFF)
                    | (((i * 13) & 0xFF) << 8)
                    | (((i * 19) & 0xFF) << 16);
                b.write_internal_reg(gs_reg::RGBAQ, 0x3F80_0000_0000_0000 | u64::from(col));
                b.write_internal_reg(gs_reg::XYZ2, (u64::from(y) << 20) | (u64::from(x) << 4));
                b.write_internal_reg(
                    gs_reg::XYZ2,
                    (u64::from(y + 1) << 20) | (u64::from(x + 1) << 4),
                );
            }
        };

        let t0 = vk.telemetry();
        run_stress(&mut sw);
        run_stress(&mut vk);
        vk.flush_frame_end();
        vk.on_frame_end();
        let t1 = vk.telemetry();
        let d_submits = t1.vk_submits_total.saturating_sub(t0.vk_submits_total);
        let d_reasons = t1.vk_submit_reasons.saturating_sub(t0.vk_submit_reasons);
        assert!(
            d_submits >= 2 && d_reasons.flush >= 1 && d_reasons.frame_end == 1,
            "vertex ring overflow must exercise >=1 cap flush + FrameEnd (got {d_submits}, {d_reasons:?})"
        );
        let sw_px0 = sw
            .readout_surface_rgba8(0, 1, PixelFormat::Psmct32, 64, 32)
            .expect("sw stress f0");
        let vk_px0 = vk
            .readout_surface_rgba8(0, 1, PixelFormat::Psmct32, 64, 32)
            .expect("vk stress f0");
        assert_eq!(
            vk_px0, sw_px0,
            "cap-overflow flushed FBP=0 must match SW GS 0 diff px"
        );
        let sw_px4 = sw
            .readout_surface_rgba8(4 * BLOCKS_PER_PAGE, 1, PixelFormat::Psmct32, 64, 32)
            .expect("sw stress f4");
        let vk_px4 = vk
            .readout_surface_rgba8(4 * BLOCKS_PER_PAGE, 1, PixelFormat::Psmct32, 64, 32)
            .expect("vk stress f4");
        assert_eq!(
            vk_px4, sw_px4,
            "cap-overflow flushed FBP=4 must match SW GS 0 diff px"
        );
    }

    #[test]
    fn tex_in_rt_psmct24_shader_texa_aem_and_ta0_variants_match_sw_zero_readback() {
        // Verify GPU fast-copy `PSMCT32 -> PSMCT24` applies `TEXA` (`TA0` + `AEM`, `TA1` ignored
        // for 24-bit) per texel inside `gs_tex.wgsl::fetch_mip_texel` BEFORE bilinear filtering —
        // never leaking non-zero RT alpha (`0xAB`, `0xFF`, `0x17`) — across `AEM ∈ {0,1}`,
        // `TA0 ∈ {0x40, 0x80, 0xFF}`, nearest & bilinear, with `cpu_rb == 0` and `0` diff px!
        let Some(mut vk) = try_vulkan_backend() else {
            return;
        };
        let mut sw = GsBackend::new_sw();

        let tex0_ct24_fbp10: u64 = 320u64 // TBP0=320 (FBP=10)
            | (1u64 << 14) // TBW=1
            | (0x01u64 << 20) // PSMCT24
            | (6u64 << 26) // TW=6 (64)
            | (5u64 << 30) // TH=5 (32)
            | (1u64 << 34) // TCC=1
            | (1u64 << 35); // TFX=DECAL

        let cases: &[(u8, bool, bool)] = &[
            (0x40, false, false),
            (0x40, true, false),
            (0x80, false, true),
            (0x80, true, true),
            (0xFF, false, true),
            (0xFF, true, true),
        ];

        for &(ta0, aem, bilinear) in cases {
            sw.reset();
            vk.reset();
            // Include non-zero TA1 (0x33) to confirm 24-bit ignores TA1 and uses TA0 only.
            let texa_val = u64::from(ta0) | (u64::from(aem) << 15) | (0x33u64 << 32);
            let tex1_val = if bilinear {
                (1u64 << 5) | (1u64 << 6)
            } else {
                0
            };

            for b in [&mut sw, &mut vk] {
                b.write_internal_reg(gs_reg::PRMODECONT, 1);
                b.write_internal_reg(gs_reg::ZBUF_1, 0x0000_0001_0000_0030);
                b.write_internal_reg(gs_reg::XYOFFSET_1, 0);
                b.write_internal_reg(gs_reg::SCISSOR_1, (31u64 << 48) | (63u64 << 16));
                b.write_internal_reg(gs_reg::TEST_1, 0x0003_0000);
                // Render FBP=10 as PSMCT32 with non-zero RT alphas (`0xAB`, `0xFF`, `0x17`)
                // and both black `(0,0,0)` and non-black RGB tiles adjacent for bilinear edge test!
                b.write_internal_reg(gs_reg::FRAME_1, 10u64 | (1u64 << 16));
                b.write_internal_reg(gs_reg::PRIM, 6);
                // [0..32, 0..16): non-black RGB + RT alpha = 0xAB
                b.write_internal_reg(gs_reg::RGBAQ, 0x3F80_0000_AB90_6030);
                b.write_internal_reg(gs_reg::XYZ2, 0);
                b.write_internal_reg(gs_reg::XYZ2, (16u64 << 20) | (32u64 << 4));
                // [32..64, 0..16): black RGB (0,0,0) + RT alpha = 0xFF
                b.write_internal_reg(gs_reg::RGBAQ, 0x3F80_0000_FF00_0000);
                b.write_internal_reg(gs_reg::XYZ2, 32u64 << 4);
                b.write_internal_reg(gs_reg::XYZ2, (16u64 << 20) | (64u64 << 4));
                // [0..64, 16..32): mixed RGB + RT alpha = 0x17
                b.write_internal_reg(gs_reg::RGBAQ, 0x3F80_0000_1722_88EE);
                b.write_internal_reg(gs_reg::XYZ2, 16u64 << 20);
                b.write_internal_reg(gs_reg::XYZ2, (32u64 << 20) | (64u64 << 4));

                // Sample FBP=10 as PSMCT24 into FBP=0 (including sub-texel shift for bilinear mix across black/non-black!)
                b.write_internal_reg(gs_reg::FRAME_1, 1u64 << 16);
                b.write_internal_reg(gs_reg::TEXFLUSH, 0);
                b.write_internal_reg(gs_reg::TEXA, texa_val);
                b.write_internal_reg(gs_reg::TEX1_1, tex1_val);
                b.write_internal_reg(gs_reg::CLAMP_1, 0x5);
                b.write_internal_reg(gs_reg::TEX0_1, tex0_ct24_fbp10);
                b.write_internal_reg(gs_reg::PRIM, 0x0116);
                b.write_internal_reg(gs_reg::RGBAQ, 0x3F80_0000_8080_8080);
                b.write_internal_reg(gs_reg::UV, (4u64 << 16) | 4u64);
                b.write_internal_reg(gs_reg::XYZ2, 0);
                b.write_internal_reg(gs_reg::UV, ((31u64 * 16 + 12) << 16) | (63u64 * 16 + 12));
                b.write_internal_reg(gs_reg::XYZ2, (32u64 << 20) | (64u64 << 4));
            }

            let telem = vk.telemetry();
            assert_eq!(
                telem.cpu_rt_readbacks, 0,
                "PSMCT24 case (ta0={ta0:#x}, aem={aem}, bilinear={bilinear}) must have 0 CPU readbacks"
            );
            assert!(
                telem.rt_fast_copies >= 1,
                "PSMCT24 case (ta0={ta0:#x}, aem={aem}, bilinear={bilinear}) must use GPU RT fast copy"
            );

            let sw_px = sw
                .readout_surface_rgba8(0, 1, PixelFormat::Psmct32, 64, 32)
                .expect("sw readout");
            let vk_px = vk
                .readout_surface_rgba8(0, 1, PixelFormat::Psmct32, 64, 32)
                .expect("vk readout");
            assert_eq!(
                vk_px, sw_px,
                "PSMCT24 TEXA mismatch (ta0={ta0:#x}, aem={aem}, bilinear={bilinear})"
            );
        }
    }

    #[test]
    fn tex_in_rt_page_wrapped_640x224_corner_bilinear_and_sibling_fbp_match_sw_zero_readback() {
        // Guardrail #2: Verify exact `640x224` (`FBW=10`) primary `FBP=0` + adjacent `640x224`
        // sibling `FBP=70` GPU page-wrapped fast-copy covering ALL 5 sub-regions including the
        // bottom-right corner `[640..642, 224..225)` mapped to `sibling_fbp` at `[0..2, 32..33)`!
        // Tests both `PSMCT32` (`CLAMP`) and `PSMCT24` (`REPEAT`, `u=[0..641], v=[0..224]`) with
        // bilinear ON: `cpu_rb == 0`, `0` diff px vs SW GS!
        let Some(mut vk) = try_vulkan_backend() else {
            return;
        };
        let mut sw = GsBackend::new_sw();

        let tex0_1024x256_ct32: u64 =
            (10u64 << 14) | (10u64 << 26) | (8u64 << 30) | (1u64 << 34) | (1u64 << 35);
        let tex0_1024x256_ct24: u64 = (10u64 << 14)
            | (0x01u64 << 20)
            | (10u64 << 26)
            | (8u64 << 30)
            | (1u64 << 34)
            | (1u64 << 35);
        let tex1_bilinear: u64 = (1u64 << 5) | (1u64 << 6);

        let setup_640x224_pair = |b: &mut GsBackend| {
            b.write_internal_reg(gs_reg::PRMODECONT, 1);
            b.write_internal_reg(gs_reg::ZBUF_1, 140u64 | (1u64 << 32)); // ZBP=140, ZMSK=1
            b.write_internal_reg(gs_reg::XYOFFSET_1, 0);
            b.write_internal_reg(gs_reg::SCISSOR_1, (223u64 << 48) | (639u64 << 16));
            b.write_internal_reg(gs_reg::TEST_1, 0x0003_0000);
            b.write_internal_reg(gs_reg::TEXA, 0x80u64 | (1u64 << 15)); // TA0=0x80, AEM=1

            // Primary FBP=0 (pages 0..70, 640x224): distinct colors across 32-px page rows so
            // right-upper page wrap `[640..642, 0..192) -> primary[0..2, 32..224)` is verified!
            b.write_internal_reg(gs_reg::FRAME_1, 10u64 << 16);
            b.write_internal_reg(gs_reg::PRIM, 6);
            b.write_internal_reg(gs_reg::RGBAQ, 0x3F80_0000_9030_50C0);
            b.write_internal_reg(gs_reg::XYZ2, 0);
            b.write_internal_reg(gs_reg::XYZ2, (112u64 << 20) | (640u64 << 4));
            b.write_internal_reg(gs_reg::RGBAQ, 0x3F80_0000_B0D0_2080);
            b.write_internal_reg(gs_reg::XYZ2, 112u64 << 20);
            b.write_internal_reg(gs_reg::XYZ2, (224u64 << 20) | (640u64 << 4));

            // Sibling FBP=70 (pages 70..140, 640x224): distinct colors on row 0..32 (pages 70..79)
            // AND row 32..64 (page 80 = bottom-right corner `(640, 224)` -> `sibling (0, 32)`!)
            b.write_internal_reg(gs_reg::FRAME_1, 70u64 | (10u64 << 16));
            b.write_internal_reg(gs_reg::RGBAQ, 0x3F80_0000_C010_F0E0);
            b.write_internal_reg(gs_reg::XYZ2, 0);
            b.write_internal_reg(gs_reg::XYZ2, (32u64 << 20) | (640u64 << 4));
            b.write_internal_reg(gs_reg::RGBAQ, 0x3F80_0000_D0FF_2010);
            b.write_internal_reg(gs_reg::XYZ2, 32u64 << 20);
            b.write_internal_reg(gs_reg::XYZ2, (64u64 << 20) | (640u64 << 4));
        };

        for b in [&mut sw, &mut vk] {
            setup_640x224_pair(b);

            // Draw 1 (D1-style `PSMCT32`, `CLAMP`, bilinear, 64x64 corner sprite over
            // `u=[578.0..642.0], v=[161.0..225.0]` — exact dyadic step sampling main body,
            // right-upper wrap `primary[0..2, 32..224)`, right-lower `sibling[0..2, 0..32)`,
            // bottom strip `sibling[578..640, 0..1)`, AND bottom-right corner `sibling[0..2, 32..33)`!)
            b.write_internal_reg(gs_reg::FRAME_1, 210u64 | (10u64 << 16));
            b.write_internal_reg(gs_reg::TEXFLUSH, 0);
            b.write_internal_reg(gs_reg::TEX1_1, tex1_bilinear);
            b.write_internal_reg(gs_reg::CLAMP_1, 0x5);
            b.write_internal_reg(gs_reg::TEX0_1, tex0_1024x256_ct32);
            b.write_internal_reg(gs_reg::PRIM, 0x0116);
            b.write_internal_reg(gs_reg::RGBAQ, 0x3F80_0000_8080_8080);
            b.write_internal_reg(gs_reg::UV, ((161u64 * 16 + 4) << 16) | (578u64 * 16 + 4));
            b.write_internal_reg(gs_reg::XYZ2, 0);
            b.write_internal_reg(gs_reg::UV, ((225u64 * 16 + 4) << 16) | (642u64 * 16 + 4));
            b.write_internal_reg(gs_reg::XYZ2, (64u64 << 20) | (64u64 << 4));

            // Draw 2 (F2-style `PSMCT24`, `REPEAT`, bilinear, full `640x224` span shifted right by
            // +1.0 texel (`u=[1.5..641.5], v=[0.5..224.5]`) AND corner `64x64` PSMCT24 check!)
            b.write_internal_reg(gs_reg::FRAME_1, 280u64 | (10u64 << 16));
            b.write_internal_reg(gs_reg::TEXFLUSH, 0);
            b.write_internal_reg(gs_reg::CLAMP_1, 0x0);
            b.write_internal_reg(gs_reg::TEX0_1, tex0_1024x256_ct24);
            b.write_internal_reg(gs_reg::UV, ((161u64 * 16 + 12) << 16) | (578u64 * 16 + 12));
            b.write_internal_reg(gs_reg::XYZ2, 0);
            b.write_internal_reg(gs_reg::UV, ((225u64 * 16 + 12) << 16) | (642u64 * 16 + 12));
            b.write_internal_reg(gs_reg::XYZ2, (64u64 << 20) | (64u64 << 4));
        }

        let telem = vk.telemetry();
        assert_eq!(
            telem.cpu_rt_readbacks, 0,
            "640x224 page-wrapped D1 + F2 draws must perform 0 CPU readbacks (got {:?})",
            telem.cpu_rb_reasons
        );
        assert!(
            telem.rt_fast_copies >= 2,
            "expected >= 2 page-wrapped GPU RT fast copies (got {})",
            telem.rt_fast_copies
        );

        let sw_210 = sw
            .readout_surface_rgba8(210 * BLOCKS_PER_PAGE, 10, PixelFormat::Psmct32, 64, 64)
            .expect("sw 210");
        let vk_210 = vk
            .readout_surface_rgba8(210 * BLOCKS_PER_PAGE, 10, PixelFormat::Psmct32, 64, 64)
            .expect("vk 210");
        assert_eq!(
            vk_210, sw_210,
            "640x224 D1 page-wrapped corner bilinear must match SW GS 0 diff px"
        );

        let sw_280 = sw
            .readout_surface_rgba8(280 * BLOCKS_PER_PAGE, 10, PixelFormat::Psmct32, 64, 64)
            .expect("sw 280");
        let vk_280 = vk
            .readout_surface_rgba8(280 * BLOCKS_PER_PAGE, 10, PixelFormat::Psmct32, 64, 64)
            .expect("vk 280");
        assert_eq!(
            vk_280, sw_280,
            "640x224 F2 PSMCT24 page-wrapped corner bilinear must match SW GS 0 diff px"
        );

        // Negative test: overwrite sibling page 80 (`sibling[0..64, 32..64)`) via CPU `TRXDIR=0`
        // (`cpu_dirty`) and re-sample the corner -> MUST safely fall back to `edram` with 0 diff px!
        for b in [&mut sw, &mut vk] {
            b.write_internal_reg(gs_reg::BITBLTBUF, (10u64 << 48) | ((80u64 * 32) << 32));
            b.write_internal_reg(gs_reg::TRXPOS, 0);
            b.write_internal_reg(gs_reg::TRXREG, (32u64 << 32) | 64u64);
            b.write_internal_reg(gs_reg::TRXDIR, 0);
            for _ in 0..(64 * 32 / 2) {
                b.write_internal_reg(gs_reg::HWREG, 0x8033_EE11_8033_EE11);
            }
            b.write_internal_reg(gs_reg::FRAME_1, 210u64 | (10u64 << 16));
            b.write_internal_reg(gs_reg::TEXFLUSH, 0);
            b.write_internal_reg(gs_reg::CLAMP_1, 0x5);
            b.write_internal_reg(gs_reg::TEX0_1, tex0_1024x256_ct32);
            b.write_internal_reg(gs_reg::PRIM, 0x0116);
            b.write_internal_reg(gs_reg::UV, ((161u64 * 16 + 4) << 16) | (578u64 * 16 + 4));
            b.write_internal_reg(gs_reg::XYZ2, 0);
            b.write_internal_reg(gs_reg::UV, ((225u64 * 16 + 4) << 16) | (642u64 * 16 + 4));
            b.write_internal_reg(gs_reg::XYZ2, (64u64 << 20) | (64u64 << 4));
        }
        assert!(
            vk.telemetry().cpu_rt_readbacks >= 1,
            "cpu_dirty sibling corner page must trigger safe eDRAM fallback"
        );
        let sw_neg = sw
            .readout_surface_rgba8(210 * BLOCKS_PER_PAGE, 10, PixelFormat::Psmct32, 64, 64)
            .expect("sw neg");
        let vk_neg = vk
            .readout_surface_rgba8(210 * BLOCKS_PER_PAGE, 10, PixelFormat::Psmct32, 64, 64)
            .expect("vk neg");
        assert_eq!(
            vk_neg, sw_neg,
            "cpu_dirty sibling corner fallback must match SW GS 0 diff px"
        );
    }

    #[test]
    fn tex_in_rt_seeded_random_uv_sweep_matches_sw_zero_diff() {
        // Seeded randomized property test sweeping UV windows, `REPEAT`/`CLAMP`/`REGION_CLAMP`/
        // `REGION_REPEAT`, nearest & bilinear, negative `REPEAT` wrap (Guardrail #2), page-boundary
        // crossings, and `PSMCT32` vs `PSMCT24` (`TEXA` variants) against SW GS (`0` diff px).
        let Some(mut vk) = try_vulkan_backend() else {
            return;
        };
        let mut sw = GsBackend::new_sw();

        // Setup 128x64 (`FBW=2`, pages 0..4) primary RT + 128x64 (`FBW=2`, pages 4..8) sibling RT,
        // sampled as oversized `256x128` (`TW=8, TH=7, TBW=2`) into `FBP=16`.
        let tex0_base: u64 =
            (2u64 << 14) | (8u64 << 26) | (7u64 << 30) | (1u64 << 34) | (1u64 << 35);
        let setup_rts = |b: &mut GsBackend| {
            b.write_internal_reg(gs_reg::PRMODECONT, 1);
            b.write_internal_reg(gs_reg::ZBUF_1, 32u64 | (1u64 << 32));
            b.write_internal_reg(gs_reg::XYOFFSET_1, 0);
            b.write_internal_reg(gs_reg::SCISSOR_1, (63u64 << 48) | (127u64 << 16));
            b.write_internal_reg(gs_reg::TEST_1, 0x0003_0000);
            // Primary FBP=0 (128x64) with 4 distinct quadrants including black tile for AEM check
            b.write_internal_reg(gs_reg::FRAME_1, 2u64 << 16);
            b.write_internal_reg(gs_reg::PRIM, 6);
            for (i, &(x0, y0, x1, y1, col)) in [
                (0u64, 0u64, 64u64, 32u64, 0xA510_40D0u64),
                (64, 0, 128, 32, 0xE200_0000),
                (0, 32, 64, 64, 0x77E0_9020),
                (64, 32, 128, 64, 0xFF30_C080),
            ]
            .iter()
            .enumerate()
            {
                let _ = i;
                b.write_internal_reg(gs_reg::RGBAQ, 0x3F80_0000_0000_0000 | col);
                b.write_internal_reg(gs_reg::XYZ2, (y0 << 20) | (x0 << 4));
                b.write_internal_reg(gs_reg::XYZ2, (y1 << 20) | (x1 << 4));
            }
            // Sibling FBP=4 (128x64) with distinct colors in row 0..32 AND row 32..64 (corner!)
            b.write_internal_reg(gs_reg::FRAME_1, 4u64 | (2u64 << 16));
            for &(x0, y0, x1, y1, col) in &[
                (0u64, 0u64, 64u64, 32u64, 0x55F0_1070u64),
                (64, 0, 128, 32, 0x9920_F040),
                (0, 32, 64, 64, 0xCC40_20F0),
                (64, 32, 128, 64, 0x3300_0000),
            ] {
                b.write_internal_reg(gs_reg::RGBAQ, 0x3F80_0000_0000_0000 | col);
                b.write_internal_reg(gs_reg::XYZ2, (y0 << 20) | (x0 << 4));
                b.write_internal_reg(gs_reg::XYZ2, (y1 << 20) | (x1 << 4));
            }
        };

        let mut rng: u64 = 0x5EED_4B52_CAFE_BEEF;
        let mut next_u32 = || -> u32 {
            rng = rng.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            (rng >> 32) as u32
        };

        let mut fast_copy_cases = 0u32;
        for case_idx in 0..40u32 {
            // Re-render RTs before each case so every case starts with genuinely GPU-dirty RTs
            // (so earlier fallback cases never mask later fast-copy coverage!).
            setup_rts(&mut sw);
            setup_rts(&mut vk);

            let is_ct24 = (next_u32() & 1) != 0;
            let bilinear = (next_u32() & 1) != 0;
            let wms = (next_u32() & 3) as u64;
            let wmt = (next_u32() & 3) as u64;
            let ta0 = match next_u32() % 3 {
                0 => 0x40u64,
                1 => 0x80u64,
                _ => 0xFFu64,
            };
            let aem = u64::from((next_u32() & 1) != 0);
            let texa = ta0 | (aem << 15);
            let tex0 = tex0_base | if is_ct24 { 0x01u64 << 20 } else { 0 };
            let tex1 = if bilinear {
                (1u64 << 5) | (1u64 << 6)
            } else {
                0
            };

            // Include edge cases: case 0 forces negative REPEAT bilinear wrap (`u0=0, v0=0`),
            // case 1 forces exact corner `(128, 64)` page wrap, remaining sweep randomized UV windows!
            let (u0_fp, v0_fp, u1_fp, v1_fp) = match case_idx {
                0 => (0u64, 0u64, 64 * 16, 32 * 16), // negative REPEAT wrap after -8 shift!
                1 => (124 * 16, 60 * 16, 132 * 16, 68 * 16), // corner wrap across sibling (0,32)
                2 => (0, 0, 200 * 16, 100 * 16),     // > +64/+32 overflow -> safe edram fallback
                _ => {
                    let u0 = u64::from(4 + (next_u32() % 130)) * 16 + u64::from(next_u32() & 15);
                    let v0 = u64::from(4 + (next_u32() % 64)) * 16 + u64::from(next_u32() & 15);
                    let du = u64::from(16 + (next_u32() % 48)) * 16;
                    let dv = u64::from(16 + (next_u32() % 32)) * 16;
                    (u0, v0, (u0 + du).min(188 * 16), (v0 + dv).min(92 * 16))
                }
            };
            let clamp_reg = if wms == 2 || wmt == 2 {
                // REGION_CLAMP within primary/sibling
                wms | (wmt << 2) | (8u64 << 4) | (135u64 << 14) | (4u64 << 24) | (67u64 << 34)
            } else if wms == 3 || wmt == 3 {
                // REGION_REPEAT within [0..127] x [0..63]
                wms | (wmt << 2)
                    | (0x3Fu64 << 4)
                    | (0x40u64 << 14)
                    | (0x1Fu64 << 24)
                    | (0x20u64 << 34)
            } else {
                wms | (wmt << 2)
            };

            let before_fc = vk.telemetry().rt_fast_copies;
            for b in [&mut sw, &mut vk] {
                b.write_internal_reg(gs_reg::FRAME_1, 16u64 | (2u64 << 16));
                b.write_internal_reg(gs_reg::TEXFLUSH, 0);
                b.write_internal_reg(gs_reg::TEXA, texa);
                b.write_internal_reg(gs_reg::TEX1_1, tex1);
                b.write_internal_reg(gs_reg::CLAMP_1, clamp_reg);
                b.write_internal_reg(gs_reg::TEX0_1, tex0);
                b.write_internal_reg(gs_reg::PRIM, 0x0116);
                b.write_internal_reg(gs_reg::RGBAQ, 0x3F80_0000_8080_8080);
                b.write_internal_reg(gs_reg::UV, (v0_fp << 16) | u0_fp);
                b.write_internal_reg(gs_reg::XYZ2, 0);
                b.write_internal_reg(gs_reg::UV, (v1_fp << 16) | u1_fp);
                b.write_internal_reg(gs_reg::XYZ2, (32u64 << 20) | (32u64 << 4));
            }
            if vk.telemetry().rt_fast_copies > before_fc {
                fast_copy_cases += 1;
            }

            let sw_px = sw
                .readout_surface_rgba8(16 * BLOCKS_PER_PAGE, 2, PixelFormat::Psmct32, 32, 32)
                .expect("sw sweep");
            let vk_px = vk
                .readout_surface_rgba8(16 * BLOCKS_PER_PAGE, 2, PixelFormat::Psmct32, 32, 32)
                .expect("vk sweep");
            assert_eq!(
                vk_px, sw_px,
                "randomized UV sweep case {case_idx} failed (ct24={is_ct24}, bilinear={bilinear}, wms={wms}, wmt={wmt}, uv=({u0_fp}..{u1_fp}, {v0_fp}..{v1_fp}))"
            );
        }
        assert!(
            fast_copy_cases >= 5,
            "expected randomized UV sweep to exercise >= 5 GPU fast-copy cases (got {fast_copy_cases})"
        );
    }

    /// Regression for retail `PS2LOGO` crash: two draws in the same batch sharing `ZBP` where the
    /// second draw enlarges `ZBP` (invalidating framebuffers referencing the old depth `ImageView`)
    /// must recreate framebuffers for ALL draws after resizes finish, matching SW GS bit-exact.
    #[test]
    fn shared_zbp_mid_batch_resize_recreates_earlier_framebuffer_without_panic() {
        let Some(mut vk) = try_vulkan_backend() else {
            return;
        };
        let mut sw = GsBackend::new_sw();

        for b in [&mut sw, &mut vk] {
            b.write_internal_reg(gs_reg::PRMODECONT, 1);
            // Shared ZBP = 140 (PSMZ32, ZMSK=0).
            b.write_internal_reg(gs_reg::ZBUF_1, 140);
            b.write_internal_reg(gs_reg::XYOFFSET_1, 0);
            b.write_internal_reg(gs_reg::TEST_1, (1u64 << 16) | (1u64 << 17)); // ZTE=1, ZTST=ALWAYS

            // Draw 0: FBP = 0, FBW = 1 (64x64) sharing ZBP = 140.
            b.write_internal_reg(gs_reg::FRAME_1, 1u64 << 16);
            b.write_internal_reg(gs_reg::SCISSOR_1, (63u64 << 16) | (63u64 << 48));
            b.write_internal_reg(gs_reg::PRIM, 0x0006); // flat Sprite
            b.write_internal_reg(gs_reg::RGBAQ, 0x3F80_0000_8010_20F0);
            b.write_internal_reg(gs_reg::XYZ2, 100u64 << 32);
            b.write_internal_reg(gs_reg::XYZ2, (64u64 << 4) | (64u64 << 20) | (100u64 << 32));

            // Draw 1 (same batch, NO flush in between!): FBP = 8, FBW = 2 (128x128) sharing ZBP = 140,
            // forcing `ensure_depth_target(140, 128, 128)` to resize and invalidate old ZBP views.
            b.write_internal_reg(gs_reg::FRAME_1, 8u64 | (2u64 << 16));
            b.write_internal_reg(gs_reg::SCISSOR_1, (127u64 << 16) | (127u64 << 48));
            b.write_internal_reg(gs_reg::RGBAQ, 0x3F80_0000_80E0_4020);
            b.write_internal_reg(gs_reg::XYZ2, 200u64 << 32);
            b.write_internal_reg(
                gs_reg::XYZ2,
                (128u64 << 4) | (128u64 << 20) | (200u64 << 32),
            );
        }

        let sw0 = sw
            .readout_surface_rgba8(0, 1, PixelFormat::Psmct32, 64, 64)
            .expect("sw0");
        let vk0 = vk
            .readout_surface_rgba8(0, 1, PixelFormat::Psmct32, 64, 64)
            .expect("vk0");
        assert_eq!(
            vk0, sw0,
            "FBP=0 64x64 mismatch after mid-batch shared ZBP resize"
        );

        let sw1 = sw
            .readout_surface_rgba8(8 * BLOCKS_PER_PAGE, 2, PixelFormat::Psmct32, 128, 128)
            .expect("sw1");
        let vk1 = vk
            .readout_surface_rgba8(8 * BLOCKS_PER_PAGE, 2, PixelFormat::Psmct32, 128, 128)
            .expect("vk1");
        assert_eq!(
            vk1, sw1,
            "FBP=8 128x128 mismatch after mid-batch shared ZBP resize"
        );
    }

    #[test]
    fn z_clear_via_color_alias_psmct32_to_psmz32_nonzero_value_and_stale_ct_clear_match_sw() {
        let Some(mut vk) = try_vulkan_backend() else {
            return;
        };
        let mut sw = GsBackend::new_sw();

        for b in [&mut sw, &mut vk] {
            b.write_internal_reg(gs_reg::PRMODECONT, 1);
            b.write_internal_reg(gs_reg::XYOFFSET_1, 0);
            b.write_internal_reg(gs_reg::SCISSOR_1, (63u64 << 16) | (31u64 << 48));

            // 1) Pre-populate page 16 as a GPU-dirty ColorTarget so Guardrail #1 stale-CT cleanup is exercised.
            b.write_internal_reg(gs_reg::FRAME_1, 16u64 | (1u64 << 16));
            b.write_internal_reg(gs_reg::ZBUF_1, 48u64 | (1u64 << 32));
            b.write_internal_reg(gs_reg::TEST_1, 0);
            b.write_internal_reg(gs_reg::PRIM, 6);
            b.write_internal_reg(gs_reg::RGBAQ, 0x3F80_0000_7766_5544);
            b.write_internal_reg(gs_reg::XYZ2, 0);
            b.write_internal_reg(gs_reg::XYZ2, (64u64 << 4) | (32u64 << 20));

            // 2) Clear ZBP=16 (PSMZ32) via color alias FRAME.FBP=16, PSMCT32, FBMSK=0 with non-zero RGBA:
            //    R=0x50, G=0x04, B=0x02, A=0x00 -> Z = 0x0002_0450.
            b.write_internal_reg(gs_reg::FRAME_1, 16u64 | (1u64 << 16));
            b.write_internal_reg(gs_reg::ZBUF_1, 16u64 | (1u64 << 32)); // ZBP=16, PSMZ32, ZMSK=1
            b.write_internal_reg(gs_reg::TEST_1, (1u64 << 16) | (1u64 << 17)); // ZTE=1, ZTST=ALWAYS
            b.write_internal_reg(gs_reg::PRIM, 6); // flat Sprite, IIP=0
            b.write_internal_reg(gs_reg::RGBAQ, 0x3F80_0000_0002_0450);
            b.write_internal_reg(gs_reg::XYZ2, 0);
            b.write_internal_reg(gs_reg::XYZ2, (64u64 << 4) | (32u64 << 20));

            // 3) Render to FBP=0 with ZBP=16 (PSMZ32), ZTST=GEQUAL (2) probing Z-1, Z, Z+1.
            b.write_internal_reg(gs_reg::FRAME_1, 1u64 << 16);
            b.write_internal_reg(gs_reg::ZBUF_1, 16u64); // ZBP=16, PSMZ32, ZMSK=0
            b.write_internal_reg(gs_reg::TEST_1, (1u64 << 16) | (2u64 << 17)); // ZTE=1, ZTST=GEQUAL
                                                                               // Fails (< 0x0002_0450) across full 64x32 -> must NOT draw green!
            b.write_internal_reg(gs_reg::RGBAQ, 0x3F80_0000_8000_FF00);
            b.write_internal_reg(gs_reg::XYZ2, 0x0002_044Fu64 << 32);
            b.write_internal_reg(
                gs_reg::XYZ2,
                (64u64 << 4) | (32u64 << 20) | (0x0002_044Fu64 << 32),
            );
            // Passes (> 0x0002_0450) on left half [0..32) -> red.
            b.write_internal_reg(gs_reg::RGBAQ, 0x3F80_0000_8000_00F0);
            b.write_internal_reg(gs_reg::XYZ2, 0x0002_0451u64 << 32);
            b.write_internal_reg(
                gs_reg::XYZ2,
                (32u64 << 4) | (32u64 << 20) | (0x0002_0451u64 << 32),
            );
            // Exact tie (== 0x0002_0450) on right half [32..64) -> blue.
            b.write_internal_reg(gs_reg::RGBAQ, 0x3F80_0000_80F0_1000);
            b.write_internal_reg(gs_reg::XYZ2, (32u64 << 4) | (0x0002_0450u64 << 32));
            b.write_internal_reg(
                gs_reg::XYZ2,
                (64u64 << 4) | (32u64 << 20) | (0x0002_0450u64 << 32),
            );
        }

        let telem_before = vk.telemetry();
        assert_eq!(telem_before.depth_clear_fast_paths, 1);
        assert_eq!(telem_before.cpu_rt_readbacks, 0);

        let sw_px = sw
            .readout_surface_rgba8(0, 1, PixelFormat::Psmct32, 64, 32)
            .expect("sw");
        let vk_px = vk
            .readout_surface_rgba8(0, 1, PixelFormat::Psmct32, 64, 32)
            .expect("vk");
        assert_eq!(vk_px, sw_px);
    }

    #[test]
    fn z_clear_via_color_alias_psmct32_fbmsk_ff000000_to_psmz24_preserves_psmt8h_zero_readback() {
        let Some(mut vk) = try_vulkan_backend() else {
            return;
        };
        let mut sw = GsBackend::new_sw();

        // Build deterministic 64x32 PSMT8H indices (2048 B = 256 u64) + 256-entry PSMCT32 CLUT (128 u64).
        let mut psmt8h_u64 = Vec::with_capacity(256);
        for w in 0..256u32 {
            let mut bytes = [0u8; 8];
            for (k, b) in bytes.iter_mut().enumerate() {
                *b = ((w * 8 + k as u32) as u8).wrapping_mul(3).wrapping_add(17);
            }
            psmt8h_u64.push(u64::from_le_bytes(bytes));
        }
        let mut clut_u64 = Vec::with_capacity(128);
        for w in 0..128u32 {
            let mut bytes = [0u8; 8];
            for k in 0..2u32 {
                let idx = w * 2 + k;
                let rgba = [
                    (idx & 0xFF) as u8,
                    ((idx.wrapping_mul(5)) & 0xFF) as u8,
                    ((idx.wrapping_mul(11) ^ 0x5A) & 0xFF) as u8,
                    0x80u8,
                ];
                bytes[(k as usize) * 4..(k as usize) * 4 + 4].copy_from_slice(&rgba);
            }
            clut_u64.push(u64::from_le_bytes(bytes));
        }

        for b in [&mut sw, &mut vk] {
            b.write_internal_reg(gs_reg::PRMODECONT, 1);
            b.write_internal_reg(gs_reg::XYOFFSET_1, 0);
            b.write_internal_reg(gs_reg::SCISSOR_1, (63u64 << 16) | (31u64 << 48));

            // 1) Upload PSMT8H into upper [31:24] of page 16 (DBP = 16*32, DBW = 1, DPSM = 0x1B).
            b.write_internal_reg(
                gs_reg::BITBLTBUF,
                ((16u64 * BLOCKS_PER_PAGE as u64) << 32) | (1u64 << 48) | (0x1Bu64 << 56),
            );
            b.write_internal_reg(gs_reg::TRXPOS, 0);
            b.write_internal_reg(gs_reg::TRXREG, 64u64 | (32u64 << 32));
            b.write_internal_reg(gs_reg::TRXDIR, 0);
            for &word in &psmt8h_u64 {
                b.write_internal_reg(gs_reg::HWREG, word);
            }
            // Upload 16x16 PSMCT32 CLUT at page 24 (DBP = 24*32, DBW = 1, DPSM = 0x00).
            b.write_internal_reg(
                gs_reg::BITBLTBUF,
                ((24u64 * BLOCKS_PER_PAGE as u64) << 32) | (1u64 << 48),
            );
            b.write_internal_reg(gs_reg::TRXPOS, 0);
            b.write_internal_reg(gs_reg::TRXREG, 16u64 | (16u64 << 32));
            b.write_internal_reg(gs_reg::TRXDIR, 0);
            for &word in &clut_u64 {
                b.write_internal_reg(gs_reg::HWREG, word);
            }

            // 2) Clear ZBP=16 (PSMZ24) via FRAME.FBP=16, PSMCT32, FBMSK=0xFF00_0000 with non-zero RGB
            //    R=0x34, G=0x12, B=0x05 (Z24 = 0x05_1234) and A=0xAA (must NOT clobber PSMT8H!).
            b.write_internal_reg(
                gs_reg::FRAME_1,
                16u64 | (1u64 << 16) | (0xFF00_0000u64 << 32),
            );
            b.write_internal_reg(gs_reg::ZBUF_1, 16u64 | (1u64 << 24) | (1u64 << 32)); // PSMZ24, ZMSK=1
            b.write_internal_reg(gs_reg::TEST_1, (1u64 << 16) | (1u64 << 17)); // ZTE=1, ZTST=ALWAYS
            b.write_internal_reg(gs_reg::PRIM, 6);
            b.write_internal_reg(gs_reg::RGBAQ, 0x3F80_0000_AA05_1234);
            b.write_internal_reg(gs_reg::XYZ2, 0);
            b.write_internal_reg(gs_reg::XYZ2, (64u64 << 4) | (32u64 << 20));

            // 3) Probe PSMZ24 GEQUAL at Z-1 (fails), Z (passes), Z+1 (passes) into FBP=0.
            b.write_internal_reg(gs_reg::FRAME_1, 1u64 << 16);
            b.write_internal_reg(gs_reg::ZBUF_1, 16u64 | (1u64 << 24)); // PSMZ24, ZMSK=0
            b.write_internal_reg(gs_reg::TEST_1, (1u64 << 16) | (2u64 << 17)); // ZTE=1, ZTST=GEQUAL
            b.write_internal_reg(gs_reg::RGBAQ, 0x3F80_0000_8000_FF00);
            b.write_internal_reg(gs_reg::XYZ2, 0x0005_1233u64 << 32);
            b.write_internal_reg(
                gs_reg::XYZ2,
                (64u64 << 4) | (32u64 << 20) | (0x0005_1233u64 << 32),
            );
            b.write_internal_reg(gs_reg::RGBAQ, 0x3F80_0000_8020_80E0);
            b.write_internal_reg(gs_reg::XYZ2, 0x0005_1234u64 << 32);
            b.write_internal_reg(
                gs_reg::XYZ2,
                (32u64 << 4) | (32u64 << 20) | (0x0005_1234u64 << 32),
            );
            b.write_internal_reg(gs_reg::RGBAQ, 0x3F80_0000_80E0_3020);
            b.write_internal_reg(gs_reg::XYZ2, (32u64 << 4) | (0x0005_1235u64 << 32));
            b.write_internal_reg(
                gs_reg::XYZ2,
                (64u64 << 4) | (32u64 << 20) | (0x0005_1235u64 << 32),
            );

            // 4) Sample PSMT8H from TBP=16*32 (CLUT CBP=24*32, CLD=1) into FBP=4 verifying [31:24] survived!
            b.write_internal_reg(gs_reg::FRAME_1, 4u64 | (1u64 << 16));
            b.write_internal_reg(gs_reg::TEST_1, 0);
            b.write_internal_reg(gs_reg::TEXFLUSH, 0);
            b.write_internal_reg(gs_reg::CLAMP_1, 0x5); // CLAMP/CLAMP
            let tex0 = (16u64 * BLOCKS_PER_PAGE as u64)
                | (1u64 << 14)
                | (0x1Bu64 << 20) // PSMT8H
                | (6u64 << 26)    // TW=64
                | (5u64 << 30)    // TH=32
                | (1u64 << 34)    // TCC=RGBA
                | (1u64 << 35)    // TFX=DECAL
                | ((24u64 * BLOCKS_PER_PAGE as u64) << 37)
                | (1u64 << 61); // CLD=1
            b.write_internal_reg(gs_reg::TEX0_1, tex0);
            b.write_internal_reg(gs_reg::PRIM, 0x0116); // Sprite + TME + FST
            b.write_internal_reg(gs_reg::RGBAQ, 0x3F80_0000_8080_8080);
            b.write_internal_reg(gs_reg::UV, 0);
            b.write_internal_reg(gs_reg::XYZ2, 0);
            b.write_internal_reg(gs_reg::UV, (32u64 << 20) | (64u64 << 4));
            b.write_internal_reg(gs_reg::XYZ2, (32u64 << 20) | (64u64 << 4));
        }

        let telem_before = vk.telemetry();
        assert_eq!(telem_before.depth_clear_fast_paths, 1);
        assert_eq!(telem_before.cpu_rt_readbacks, 0);

        let sw_z = sw
            .readout_surface_rgba8(0, 1, PixelFormat::Psmct32, 64, 32)
            .expect("sw_z");
        let vk_z = vk
            .readout_surface_rgba8(0, 1, PixelFormat::Psmct32, 64, 32)
            .expect("vk_z");
        assert_eq!(vk_z, sw_z, "PSMZ24 Z-test result mismatch");

        let sw_8h = sw
            .readout_surface_rgba8(4 * BLOCKS_PER_PAGE, 1, PixelFormat::Psmct32, 64, 32)
            .expect("sw_8h");
        let vk_8h = vk
            .readout_surface_rgba8(4 * BLOCKS_PER_PAGE, 1, PixelFormat::Psmct32, 64, 32)
            .expect("vk_8h");
        assert_eq!(
            vk_8h, sw_8h,
            "PSMT8H upper-8 plane corrupted by PSMZ24 clear"
        );
    }

    #[test]
    fn z_clear_via_color_alias_psmct16_to_psmz16_nonzero_value_matches_sw_zero_readback() {
        let Some(mut vk) = try_vulkan_backend() else {
            return;
        };
        let mut sw = GsBackend::new_sw();

        // R=0x48 (>>3 = 9), G=0x28 (>>3 = 5), B=0x18 (>>3 = 3), A=0x80 (bit15 = 1) -> RGB5551 = 0x8CA9 = 36009.
        for b in [&mut sw, &mut vk] {
            b.write_internal_reg(gs_reg::PRMODECONT, 1);
            b.write_internal_reg(gs_reg::XYOFFSET_1, 0);
            b.write_internal_reg(gs_reg::SCISSOR_1, (63u64 << 16) | (63u64 << 48));
            b.write_internal_reg(gs_reg::DTHE, 0);

            // Clear ZBP=16 (PSMZ16, 64x64 page) via FRAME.FBP=16, PSMCT16 (0x02), FBMSK=0.
            b.write_internal_reg(gs_reg::FRAME_1, 16u64 | (1u64 << 16) | (0x02u64 << 24));
            b.write_internal_reg(gs_reg::ZBUF_1, 16u64 | (2u64 << 24) | (1u64 << 32)); // PSMZ16, ZMSK=1
            b.write_internal_reg(gs_reg::TEST_1, (1u64 << 16) | (1u64 << 17)); // ZTE=1, ZTST=ALWAYS
            b.write_internal_reg(gs_reg::PRIM, 6);
            b.write_internal_reg(gs_reg::RGBAQ, 0x3F80_0000_8018_2848);
            b.write_internal_reg(gs_reg::XYZ2, 0);
            b.write_internal_reg(gs_reg::XYZ2, (64u64 << 4) | (64u64 << 20));

            // Probe PSMZ16 GEQUAL at 0x8CA8 (fails), 0x8CA9 (passes), 0x8CAA (passes) into FBP=0 (PSMCT32).
            b.write_internal_reg(gs_reg::FRAME_1, 1u64 << 16);
            b.write_internal_reg(gs_reg::ZBUF_1, 16u64 | (2u64 << 24)); // PSMZ16, ZMSK=0
            b.write_internal_reg(gs_reg::TEST_1, (1u64 << 16) | (2u64 << 17));
            b.write_internal_reg(gs_reg::RGBAQ, 0x3F80_0000_8000_FF00);
            b.write_internal_reg(gs_reg::XYZ2, 0x8CA8u64 << 32);
            b.write_internal_reg(
                gs_reg::XYZ2,
                (64u64 << 4) | (64u64 << 20) | (0x8CA8u64 << 32),
            );
            b.write_internal_reg(gs_reg::RGBAQ, 0x3F80_0000_80D0_4020);
            b.write_internal_reg(gs_reg::XYZ2, 0x8CA9u64 << 32);
            b.write_internal_reg(
                gs_reg::XYZ2,
                (32u64 << 4) | (64u64 << 20) | (0x8CA9u64 << 32),
            );
            b.write_internal_reg(gs_reg::RGBAQ, 0x3F80_0000_8020_50F0);
            b.write_internal_reg(gs_reg::XYZ2, (32u64 << 4) | (0x8CAAu64 << 32));
            b.write_internal_reg(
                gs_reg::XYZ2,
                (64u64 << 4) | (64u64 << 20) | (0x8CAAu64 << 32),
            );
        }

        let telem_before = vk.telemetry();
        assert_eq!(telem_before.depth_clear_fast_paths, 1);
        assert_eq!(telem_before.cpu_rt_readbacks, 0);

        let sw_px = sw
            .readout_surface_rgba8(0, 1, PixelFormat::Psmct32, 64, 64)
            .expect("sw");
        let vk_px = vk
            .readout_surface_rgba8(0, 1, PixelFormat::Psmct32, 64, 64)
            .expect("vk");
        assert_eq!(vk_px, sw_px);
    }

    #[test]
    fn trxdir0_depth_upload_across_psmz16_16s_24_32_and_target_expand_matches_sw() {
        let Some(mut vk) = try_vulkan_backend() else {
            return;
        };
        let mut sw = GsBackend::new_sw();

        let cases: &[(u32, u64, u64, u32, u32, u32)] = &[
            // (zbp, dpsm_raw, zsm_raw, w, h, z_mid)
            (16, 0x30, 0x0, 64, 32, 0x0002_3456), // PSMZ32
            (20, 0x31, 0x1, 64, 32, 0x00AB_CDEF), // PSMZ24
            (24, 0x32, 0x2, 64, 64, 0x0000_7654), // PSMZ16
            (28, 0x3A, 0xA, 64, 64, 0x0000_9ABC), // PSMZ16S
        ];

        // Part 1: TRXDIR=0 depth upload BEFORE DepthTarget exists across all 4 depth formats.
        for &(zbp, dpsm_raw, zsm_raw, w, h, z_mid) in cases {
            let mut raw_bytes = Vec::new();
            for _y in 0..h {
                for x in 0..w {
                    let z = if x < w / 2 { z_mid } else { z_mid - 2 };
                    match dpsm_raw {
                        0x30 => raw_bytes.extend_from_slice(&z.to_le_bytes()),
                        0x31 => raw_bytes.extend_from_slice(&z.to_le_bytes()[..3]),
                        0x32 | 0x3A => raw_bytes.extend_from_slice(&(z as u16).to_le_bytes()),
                        _ => unreachable!(),
                    }
                }
            }
            while !raw_bytes.len().is_multiple_of(8) {
                raw_bytes.push(0);
            }

            for b in [&mut sw, &mut vk] {
                b.write_internal_reg(gs_reg::PRMODECONT, 1);
                b.write_internal_reg(gs_reg::XYOFFSET_1, 0);
                b.write_internal_reg(
                    gs_reg::SCISSOR_1,
                    (u64::from(w - 1) << 16) | (u64::from(h - 1) << 48),
                );
                b.write_internal_reg(
                    gs_reg::BITBLTBUF,
                    ((u64::from(zbp) * BLOCKS_PER_PAGE as u64) << 32)
                        | (1u64 << 48)
                        | (dpsm_raw << 56),
                );
                b.write_internal_reg(gs_reg::TRXPOS, 0);
                b.write_internal_reg(gs_reg::TRXREG, u64::from(w) | (u64::from(h) << 32));
                b.write_internal_reg(gs_reg::TRXDIR, 0);
                for &chunk in raw_bytes.as_chunks::<8>().0 {
                    b.write_internal_reg(gs_reg::HWREG, u64::from_le_bytes(chunk));
                }

                // Clear color FBP=0, then probe Z=z_mid-1 (fails on left, passes on right) and Z=z_mid (passes both).
                b.write_internal_reg(gs_reg::FRAME_1, 1u64 << 16);
                b.write_internal_reg(
                    gs_reg::ZBUF_1,
                    u64::from(zbp) | (zsm_raw << 24) | (1u64 << 32),
                );
                b.write_internal_reg(gs_reg::TEST_1, 0);
                b.write_internal_reg(gs_reg::PRIM, 6);
                b.write_internal_reg(gs_reg::RGBAQ, 0x3F80_0000_8010_1010);
                b.write_internal_reg(gs_reg::XYZ2, 0);
                b.write_internal_reg(gs_reg::XYZ2, (u64::from(w) << 4) | (u64::from(h) << 20));

                b.write_internal_reg(gs_reg::ZBUF_1, u64::from(zbp) | (zsm_raw << 24));
                b.write_internal_reg(gs_reg::TEST_1, (1u64 << 16) | (2u64 << 17)); // ZTE=1, ZTST=GEQUAL
                b.write_internal_reg(gs_reg::RGBAQ, 0x3F80_0000_8020_D040);
                b.write_internal_reg(gs_reg::XYZ2, u64::from(z_mid - 1) << 32);
                b.write_internal_reg(
                    gs_reg::XYZ2,
                    (u64::from(w) << 4) | (u64::from(h) << 20) | (u64::from(z_mid - 1) << 32),
                );
                // Upper band [0..h/2) at z_mid must pass everywhere (even on left where stored == z_mid).
                b.write_internal_reg(gs_reg::RGBAQ, 0x3F80_0000_80F0_4020);
                b.write_internal_reg(gs_reg::XYZ2, u64::from(z_mid) << 32);
                b.write_internal_reg(
                    gs_reg::XYZ2,
                    (u64::from(w) << 4) | (u64::from(h / 2) << 20) | (u64::from(z_mid) << 32),
                );
            }

            let sw_px = sw
                .readout_surface_rgba8(0, 1, PixelFormat::Psmct32, w, h)
                .expect("sw");
            let vk_px = vk
                .readout_surface_rgba8(0, 1, PixelFormat::Psmct32, w, h)
                .expect("vk");
            assert_eq!(
                vk_px, sw_px,
                "TRXDIR=0 depth upload mismatch for dpsm=0x{dpsm_raw:02X}"
            );
        }

        // Part 2 (Guardrail #3): TRXDIR=0 populates 64x64 PSMZ32 (pages 40 & 41) before DepthTarget(40)
        // exists. First draw accesses only rows 0..32 (creates 64x32 target); second draw expands
        // target to 64x64 and MUST still upload page 41 (rows 32..64) while preserving page 40!
        let mut z_grow_words = Vec::with_capacity(64 * 64 / 2);
        for y in 0..64u32 {
            for x in (0..64u32).step_by(2) {
                let z0 = if y < 32 {
                    0x0003_0000u32
                } else {
                    0x0005_0000u32
                };
                let z1 = if x + 1 >= 32 { z0 + 0x100 } else { z0 };
                z_grow_words.push(u64::from(z0) | (u64::from(z1) << 32));
            }
        }
        for b in [&mut sw, &mut vk] {
            b.write_internal_reg(gs_reg::PRMODECONT, 1);
            b.write_internal_reg(gs_reg::XYOFFSET_1, 0);
            b.write_internal_reg(
                gs_reg::BITBLTBUF,
                ((40u64 * BLOCKS_PER_PAGE as u64) << 32) | (1u64 << 48) | (0x30u64 << 56),
            );
            b.write_internal_reg(gs_reg::TRXPOS, 0);
            b.write_internal_reg(gs_reg::TRXREG, 64u64 | (64u64 << 32));
            b.write_internal_reg(gs_reg::TRXDIR, 0);
            for &word in &z_grow_words {
                b.write_internal_reg(gs_reg::HWREG, word);
            }

            // Clear FBP=4 (64x64) with ZTE=0.
            b.write_internal_reg(gs_reg::FRAME_1, 4u64 | (1u64 << 16));
            b.write_internal_reg(gs_reg::SCISSOR_1, (63u64 << 16) | (63u64 << 48));
            b.write_internal_reg(gs_reg::TEST_1, 0);
            b.write_internal_reg(gs_reg::PRIM, 6);
            b.write_internal_reg(gs_reg::RGBAQ, 0x3F80_0000_8008_0808);
            b.write_internal_reg(gs_reg::XYZ2, 0);
            b.write_internal_reg(gs_reg::XYZ2, (64u64 << 4) | (64u64 << 20));

            // Draw 1: SCISSOR=64x32 creates DepthTarget(40) at 64x32 (syncs page 40, leaves page 41 dirty!).
            b.write_internal_reg(gs_reg::SCISSOR_1, (63u64 << 16) | (31u64 << 48));
            b.write_internal_reg(gs_reg::ZBUF_1, 40u64); // PSMZ32, ZMSK=0
            b.write_internal_reg(gs_reg::TEST_1, (1u64 << 16) | (2u64 << 17)); // ZTE=1, GEQUAL
            b.write_internal_reg(gs_reg::RGBAQ, 0x3F80_0000_8010_E030);
            b.write_internal_reg(gs_reg::XYZ2, 0x0003_0050u64 << 32);
            b.write_internal_reg(
                gs_reg::XYZ2,
                (64u64 << 4) | (32u64 << 20) | (0x0003_0050u64 << 32),
            );

            // Draw 2: SCISSOR=64x64 grows DepthTarget(40) to 64x64 and probes rows 32..64 at 0x0005_0050.
            b.write_internal_reg(gs_reg::SCISSOR_1, (63u64 << 16) | (63u64 << 48));
            b.write_internal_reg(gs_reg::RGBAQ, 0x3F80_0000_80E0_4010);
            b.write_internal_reg(gs_reg::XYZ2, (32u64 << 20) | (0x0005_0050u64 << 32));
            b.write_internal_reg(
                gs_reg::XYZ2,
                (64u64 << 4) | (64u64 << 20) | (0x0005_0050u64 << 32),
            );
            // Draw 3: Re-probe top rows 0..32 after resize to prove page 40 survived copy_into.
            b.write_internal_reg(gs_reg::RGBAQ, 0x3F80_0000_8040_20F0);
            b.write_internal_reg(gs_reg::XYZ2, 0x0003_00FFu64 << 32);
            b.write_internal_reg(
                gs_reg::XYZ2,
                (64u64 << 4) | (32u64 << 20) | (0x0003_00FFu64 << 32),
            );
        }

        let sw_grow = sw
            .readout_surface_rgba8(4 * BLOCKS_PER_PAGE, 1, PixelFormat::Psmct32, 64, 64)
            .expect("sw_grow");
        let vk_grow = vk
            .readout_surface_rgba8(4 * BLOCKS_PER_PAGE, 1, PixelFormat::Psmct32, 64, 64)
            .expect("vk_grow");
        assert_eq!(
            vk_grow, sw_grow,
            "Guardrail #3 depth target resize lost TRXDIR=0 page"
        );
    }

    #[test]
    fn trxdir0_partial_page_depth_and_psmt8h_isolation_matches_sw() {
        let Some(mut vk) = try_vulkan_backend() else {
            return;
        };
        let mut sw = GsBackend::new_sw();

        let mut psmt8h_u64 = Vec::with_capacity(256);
        for w in 0..256u32 {
            let mut bytes = [0u8; 8];
            for (k, b) in bytes.iter_mut().enumerate() {
                *b = ((w * 8 + k as u32) as u8).wrapping_mul(7).wrapping_add(13);
            }
            psmt8h_u64.push(u64::from_le_bytes(bytes));
        }
        let mut clut_u64 = Vec::with_capacity(128);
        for w in 0..128u32 {
            let mut bytes = [0u8; 8];
            for k in 0..2u32 {
                let idx = w * 2 + k;
                let rgba = [
                    (idx & 0xFF) as u8,
                    ((idx.wrapping_mul(3) ^ 0xA5) & 0xFF) as u8,
                    ((idx.wrapping_mul(9)) & 0xFF) as u8,
                    0x80u8,
                ];
                bytes[(k as usize) * 4..(k as usize) * 4 + 4].copy_from_slice(&rgba);
            }
            clut_u64.push(u64::from_le_bytes(bytes));
        }

        // Phase 1: Render GPU depth into ZBP=16 (PSMZ24), upload PSMT8H into page 16 (Guardrail #2:
        // MUST NOT trigger any depth readback!), then Z-test against ZBP=16.
        for b in [&mut sw, &mut vk] {
            b.write_internal_reg(gs_reg::PRMODECONT, 1);
            b.write_internal_reg(gs_reg::XYOFFSET_1, 0);
            b.write_internal_reg(gs_reg::SCISSOR_1, (63u64 << 16) | (31u64 << 48));

            // GPU depth write to ZBP=16 (PSMZ24): fill 64x32 with Z = 0x0006_0000.
            b.write_internal_reg(gs_reg::FRAME_1, 1u64 << 16);
            b.write_internal_reg(gs_reg::ZBUF_1, 16u64 | (1u64 << 24)); // PSMZ24, ZMSK=0
            b.write_internal_reg(gs_reg::TEST_1, (1u64 << 16) | (1u64 << 17)); // ZTE=1, ALWAYS
            b.write_internal_reg(gs_reg::PRIM, 6);
            b.write_internal_reg(gs_reg::RGBAQ, 0x3F80_0000_8010_2030);
            b.write_internal_reg(gs_reg::XYZ2, 0x0006_0000u64 << 32);
            b.write_internal_reg(
                gs_reg::XYZ2,
                (64u64 << 4) | (32u64 << 20) | (0x0006_0000u64 << 32),
            );

            // Upload PSMT8H to page 16 [31:24] and CLUT to page 24.
            b.write_internal_reg(
                gs_reg::BITBLTBUF,
                ((16u64 * BLOCKS_PER_PAGE as u64) << 32) | (1u64 << 48) | (0x1Bu64 << 56),
            );
            b.write_internal_reg(gs_reg::TRXPOS, 0);
            b.write_internal_reg(gs_reg::TRXREG, 64u64 | (32u64 << 32));
            b.write_internal_reg(gs_reg::TRXDIR, 0);
            for &word in &psmt8h_u64 {
                b.write_internal_reg(gs_reg::HWREG, word);
            }
            b.write_internal_reg(
                gs_reg::BITBLTBUF,
                ((24u64 * BLOCKS_PER_PAGE as u64) << 32) | (1u64 << 48),
            );
            b.write_internal_reg(gs_reg::TRXPOS, 0);
            b.write_internal_reg(gs_reg::TRXREG, 16u64 | (16u64 << 32));
            b.write_internal_reg(gs_reg::TRXDIR, 0);
            for &word in &clut_u64 {
                b.write_internal_reg(gs_reg::HWREG, word);
            }

            // Z-test GEQUAL at Z = 0x0005_FFFF (must fail everywhere!).
            b.write_internal_reg(gs_reg::TEST_1, (1u64 << 16) | (2u64 << 17));
            b.write_internal_reg(gs_reg::RGBAQ, 0x3F80_0000_8000_FF00);
            b.write_internal_reg(gs_reg::XYZ2, 0x0005_FFFFu64 << 32);
            b.write_internal_reg(
                gs_reg::XYZ2,
                (64u64 << 4) | (32u64 << 20) | (0x0005_FFFFu64 << 32),
            );
        }

        assert_eq!(
            vk.telemetry().cpu_rt_readbacks,
            0,
            "Guardrail #2 violated: PSMT8H TRXDIR=0 triggered a depth readback on PSMZ24"
        );

        // Phase 2: Partial-page 16x16 PSMZ24 TRXDIR=0 at (16, 8) writing Z = 0x0002_0000.
        // MUST resolve DepthTarget(16) -> edram BEFORE writing, preserving surrounding 0x0006_0000
        // depth pixels AND preserving [31:24] PSMT8H bytes!
        let mut partial_z24 = Vec::with_capacity(16 * 16 * 3);
        for _ in 0..(16 * 16) {
            partial_z24.extend_from_slice(&0x0002_0000u32.to_le_bytes()[..3]);
        }
        for b in [&mut sw, &mut vk] {
            b.write_internal_reg(
                gs_reg::BITBLTBUF,
                ((16u64 * BLOCKS_PER_PAGE as u64) << 32) | (1u64 << 48) | (0x31u64 << 56),
            );
            b.write_internal_reg(gs_reg::TRXPOS, (16u64 << 32) | (8u64 << 48));
            b.write_internal_reg(gs_reg::TRXREG, 16u64 | (16u64 << 32));
            b.write_internal_reg(gs_reg::TRXDIR, 0);
            for &chunk in partial_z24.as_chunks::<8>().0 {
                b.write_internal_reg(gs_reg::HWREG, u64::from_le_bytes(chunk));
            }

            // Probe GEQUAL at Z = 0x0004_0000 -> MUST pass ONLY inside [16..32, 8..24) where Z=0x0002_0000!
            b.write_internal_reg(gs_reg::FRAME_1, 1u64 << 16);
            b.write_internal_reg(gs_reg::ZBUF_1, 16u64 | (1u64 << 24));
            b.write_internal_reg(gs_reg::TEST_1, (1u64 << 16) | (2u64 << 17));
            b.write_internal_reg(gs_reg::PRIM, 6);
            b.write_internal_reg(gs_reg::RGBAQ, 0x3F80_0000_80F0_2080);
            b.write_internal_reg(gs_reg::XYZ2, 0x0004_0000u64 << 32);
            b.write_internal_reg(
                gs_reg::XYZ2,
                (64u64 << 4) | (32u64 << 20) | (0x0004_0000u64 << 32),
            );

            // Sample PSMT8H from page 16 into FBP=4 to confirm [31:24] survived both GPU Z-write and partial Z24 upload.
            b.write_internal_reg(gs_reg::FRAME_1, 4u64 | (1u64 << 16));
            b.write_internal_reg(gs_reg::TEST_1, 0);
            b.write_internal_reg(gs_reg::TEXFLUSH, 0);
            b.write_internal_reg(gs_reg::CLAMP_1, 0x5);
            let tex0 = (16u64 * BLOCKS_PER_PAGE as u64)
                | (1u64 << 14)
                | (0x1Bu64 << 20)
                | (6u64 << 26)
                | (5u64 << 30)
                | (1u64 << 34)
                | (1u64 << 35)
                | ((24u64 * BLOCKS_PER_PAGE as u64) << 37)
                | (1u64 << 61);
            b.write_internal_reg(gs_reg::TEX0_1, tex0);
            b.write_internal_reg(gs_reg::PRIM, 0x0116);
            b.write_internal_reg(gs_reg::RGBAQ, 0x3F80_0000_8080_8080);
            b.write_internal_reg(gs_reg::UV, 0);
            b.write_internal_reg(gs_reg::XYZ2, 0);
            b.write_internal_reg(gs_reg::UV, (32u64 << 20) | (64u64 << 4));
            b.write_internal_reg(gs_reg::XYZ2, (32u64 << 20) | (64u64 << 4));
        }

        assert_eq!(vk.telemetry().cpu_rb_reasons.trxdir_0, 1);

        let sw_fb = sw
            .readout_surface_rgba8(0, 1, PixelFormat::Psmct32, 64, 32)
            .expect("sw_fb");
        let vk_fb = vk
            .readout_surface_rgba8(0, 1, PixelFormat::Psmct32, 64, 32)
            .expect("vk_fb");
        assert_eq!(vk_fb, sw_fb, "partial-page PSMZ24 TRXDIR=0 Z-test mismatch");

        let sw_8h = sw
            .readout_surface_rgba8(4 * BLOCKS_PER_PAGE, 1, PixelFormat::Psmct32, 64, 32)
            .expect("sw_8h");
        let vk_8h = vk
            .readout_surface_rgba8(4 * BLOCKS_PER_PAGE, 1, PixelFormat::Psmct32, 64, 32)
            .expect("vk_8h");
        assert_eq!(
            vk_8h, sw_8h,
            "PSMT8H plane corrupted after partial PSMZ24 TRXDIR=0"
        );
    }

    #[test]
    fn vulkan_depth_write_trxdir1_readback_all_formats_and_g038_psmz32_clamp_match_sw() {
        let Some(mut vk) = try_vulkan_backend() else {
            return;
        };
        let mut sw = GsBackend::new_sw();

        let drain_lth = |b: &mut GsBackend| -> Vec<ps2_common::Reg128> {
            let mut out = Vec::new();
            while let Some(qwc) = b.read_local_to_host_qwc() {
                out.push(qwc);
            }
            out
        };

        // Exact formats: PSMZ16, PSMZ16S, PSMZ24, and PSMZ32 (<= 2^24).
        let exact_cases: &[(u32, u64, u64, u32, u32, u32, u32)] = &[
            (16, 0x32, 0x2, 64, 64, 0x0000_1234, 0x0000_FEDC),
            (20, 0x3A, 0xA, 64, 64, 0x0000_2468, 0x0000_ACE0),
            (24, 0x31, 0x1, 64, 32, 0x0012_3456, 0x00FE_DCBA),
            (28, 0x30, 0x0, 64, 32, 0x0010_2030, 0x00FF_FFFF),
        ];

        for &(zbp, spsm_raw, zsm_raw, w, h, z_left, z_right) in exact_cases {
            for b in [&mut sw, &mut vk] {
                b.write_internal_reg(gs_reg::PRMODECONT, 1);
                b.write_internal_reg(gs_reg::XYOFFSET_1, 0);
                b.write_internal_reg(
                    gs_reg::SCISSOR_1,
                    (u64::from(w - 1) << 16) | (u64::from(h - 1) << 48),
                );
                b.write_internal_reg(gs_reg::FRAME_1, 1u64 << 16);
                b.write_internal_reg(gs_reg::ZBUF_1, u64::from(zbp) | (zsm_raw << 24));
                b.write_internal_reg(gs_reg::TEST_1, (1u64 << 16) | (1u64 << 17)); // ZTE=1, ALWAYS
                b.write_internal_reg(gs_reg::PRIM, 6);
                b.write_internal_reg(gs_reg::RGBAQ, 0x3F80_0000_8040_4040);
                // Left half: z_left
                b.write_internal_reg(gs_reg::XYZ2, u64::from(z_left) << 32);
                b.write_internal_reg(
                    gs_reg::XYZ2,
                    (u64::from(w / 2) << 4) | (u64::from(h) << 20) | (u64::from(z_left) << 32),
                );
                // Right half: z_right
                b.write_internal_reg(
                    gs_reg::XYZ2,
                    (u64::from(w / 2) << 4) | (u64::from(z_right) << 32),
                );
                b.write_internal_reg(
                    gs_reg::XYZ2,
                    (u64::from(w) << 4) | (u64::from(h) << 20) | (u64::from(z_right) << 32),
                );

                // TRXDIR=1 (LOCAL_TO_HOST) reading full Z surface.
                b.write_internal_reg(
                    gs_reg::BITBLTBUF,
                    (u64::from(zbp) * BLOCKS_PER_PAGE as u64) | (1u64 << 16) | (spsm_raw << 24),
                );
                b.write_internal_reg(gs_reg::TRXPOS, 0);
                b.write_internal_reg(gs_reg::TRXREG, u64::from(w) | (u64::from(h) << 32));
                b.write_internal_reg(gs_reg::TRXDIR, 1);
            }

            let sw_qwc = drain_lth(&mut sw);
            let vk_qwc = drain_lth(&mut vk);
            assert!(!sw_qwc.is_empty());
            assert_eq!(
                vk_qwc, sw_qwc,
                "TRXDIR=1 GPU depth readback mismatch for spsm=0x{spsm_raw:02X}"
            );
        }
        assert_eq!(
            vk.telemetry().psmz32_lossy_readbacks,
            0,
            "values <= 2^24 must not be flagged as G-038 lossy"
        );

        // G-038 PSMZ32 > 2^24 edge case: Z = 0xFFFF_FFFF maps to 1.0_f32 and MUST clamp cleanly
        // back to 0xFFFF_FFFF (never overflow to 0) while incrementing `psmz32_lossy_readbacks`.
        for b in [&mut sw, &mut vk] {
            b.write_internal_reg(gs_reg::SCISSOR_1, (63u64 << 16) | (31u64 << 48));
            b.write_internal_reg(gs_reg::FRAME_1, 1u64 << 16);
            b.write_internal_reg(gs_reg::ZBUF_1, 32u64); // ZBP=32, PSMZ32, ZMSK=0
            b.write_internal_reg(gs_reg::TEST_1, (1u64 << 16) | (1u64 << 17));
            b.write_internal_reg(gs_reg::PRIM, 6);
            b.write_internal_reg(gs_reg::XYZ2, 0xFFFF_FFFFu64 << 32);
            b.write_internal_reg(
                gs_reg::XYZ2,
                (64u64 << 4) | (32u64 << 20) | (0xFFFF_FFFFu64 << 32),
            );
            b.write_internal_reg(
                gs_reg::BITBLTBUF,
                (32u64 * BLOCKS_PER_PAGE as u64) | (1u64 << 16) | (0x30u64 << 24),
            );
            b.write_internal_reg(gs_reg::TRXPOS, 0);
            b.write_internal_reg(gs_reg::TRXREG, 64u64 | (32u64 << 32));
            b.write_internal_reg(gs_reg::TRXDIR, 1);
        }
        let sw_max = drain_lth(&mut sw);
        let vk_max = drain_lth(&mut vk);
        assert_eq!(
            vk_max, sw_max,
            "PSMZ32 0xFFFF_FFFF readback failed to clamp"
        );
        assert!(
            vk.telemetry().psmz32_lossy_readbacks >= 1,
            "G-038 psmz32_lossy_readbacks counter must increment on > 2^24 readback"
        );
    }

    #[test]
    fn partial_blended_color_alias_onto_zbp_falls_back_coherently_to_edram_match_sw() {
        let Some(mut vk) = try_vulkan_backend() else {
            return;
        };
        let mut sw = GsBackend::new_sw();

        for b in [&mut sw, &mut vk] {
            b.write_internal_reg(gs_reg::PRMODECONT, 1);
            b.write_internal_reg(gs_reg::XYOFFSET_1, 0);
            b.write_internal_reg(gs_reg::SCISSOR_1, (63u64 << 16) | (31u64 << 48));
            b.write_internal_reg(gs_reg::COLCLAMP, 1);

            // 1) Write GPU depth into ZBP=16 (PSMZ32): left half = 0x0004_0000, right half = 0x0002_0000.
            b.write_internal_reg(gs_reg::FRAME_1, 1u64 << 16);
            b.write_internal_reg(gs_reg::ZBUF_1, 16u64); // PSMZ32, ZMSK=0
            b.write_internal_reg(gs_reg::TEST_1, (1u64 << 16) | (1u64 << 17)); // ZTE=1, ALWAYS
            b.write_internal_reg(gs_reg::PRIM, 6);
            b.write_internal_reg(gs_reg::RGBAQ, 0x3F80_0000_8010_1010);
            b.write_internal_reg(gs_reg::XYZ2, 0x0004_0000u64 << 32);
            b.write_internal_reg(
                gs_reg::XYZ2,
                (32u64 << 4) | (32u64 << 20) | (0x0004_0000u64 << 32),
            );
            b.write_internal_reg(gs_reg::XYZ2, (32u64 << 4) | (0x0002_0000u64 << 32));
            b.write_internal_reg(
                gs_reg::XYZ2,
                (64u64 << 4) | (32u64 << 20) | (0x0002_0000u64 << 32),
            );

            // 2) Draw a PARTIAL 16x16 alpha-blended color sprite onto FRAME.FBP=16 (PSMCT32) at (0, 0).
            //    This MUST NOT hit the full-target Z-clear fast path; instead it resolves DepthTarget(16)
            //    to edram, blends in PSMCT32 coordinates (quadrant-swapped vs PSMZ32!), and resolves back!
            //    ALPHA_1: A=0(Cs), B=2(0), C=2(FIX=0x80), D=1(Cd) -> Cs + Cd (exact integer addition!).
            b.write_internal_reg(gs_reg::FRAME_1, 16u64 | (1u64 << 16));
            b.write_internal_reg(gs_reg::ZBUF_1, 16u64 | (1u64 << 32)); // ZMSK=1
            b.write_internal_reg(gs_reg::TEST_1, 0);
            b.write_internal_reg(
                gs_reg::ALPHA_1,
                (2u64 << 2) | (2u64 << 4) | (1u64 << 6) | (0x80u64 << 32),
            );
            b.write_internal_reg(gs_reg::PRIM, 0x46); // Sprite + ABE=1
                                                      // Add B = +0x05 (adds +0x0005_0000 to the PSMCT32-aliased Z words in [0..16, 0..16)!).
            b.write_internal_reg(gs_reg::RGBAQ, 0x3F80_0000_0005_0000);
            b.write_internal_reg(gs_reg::XYZ2, 0);
            b.write_internal_reg(gs_reg::XYZ2, (16u64 << 4) | (16u64 << 20));

            // 3) Z-test full 64x32 against ZBP=16 at two thresholds (0x0003_0000 and 0x0006_0000)
            //    to verify the quadrant-swapped sub-region AND surrounding pixels match SW bit-exact!
            b.write_internal_reg(gs_reg::FRAME_1, 1u64 << 16);
            b.write_internal_reg(gs_reg::ZBUF_1, 16u64); // PSMZ32, ZMSK=0
            b.write_internal_reg(gs_reg::TEST_1, (1u64 << 16) | (2u64 << 17)); // ZTE=1, GEQUAL
            b.write_internal_reg(gs_reg::PRIM, 6);
            b.write_internal_reg(gs_reg::RGBAQ, 0x3F80_0000_8020_B0E0);
            b.write_internal_reg(gs_reg::XYZ2, 0x0003_0000u64 << 32);
            b.write_internal_reg(
                gs_reg::XYZ2,
                (64u64 << 4) | (32u64 << 20) | (0x0003_0000u64 << 32),
            );
            b.write_internal_reg(gs_reg::RGBAQ, 0x3F80_0000_80E0_3020);
            b.write_internal_reg(gs_reg::XYZ2, 0x0006_0000u64 << 32);
            b.write_internal_reg(
                gs_reg::XYZ2,
                (64u64 << 4) | (32u64 << 20) | (0x0006_0000u64 << 32),
            );
        }

        assert_eq!(vk.telemetry().depth_clear_fast_paths, 0);
        let sw_px = sw
            .readout_surface_rgba8(0, 1, PixelFormat::Psmct32, 64, 32)
            .expect("sw");
        let vk_px = vk
            .readout_surface_rgba8(0, 1, PixelFormat::Psmct32, 64, 32)
            .expect("vk");
        assert_eq!(
            vk_px, sw_px,
            "partial blended color alias onto ZBP diverged from SW GS"
        );
    }

    #[test]
    fn depth_as_texture_sampling_zbp_as_psmct32_and_psmt8h_matches_sw() {
        let Some(mut vk) = try_vulkan_backend() else {
            return;
        };
        let mut sw = GsBackend::new_sw();

        let mut psmt8h_u64 = Vec::with_capacity(256);
        for w in 0..256u32 {
            let mut bytes = [0u8; 8];
            for (k, b) in bytes.iter_mut().enumerate() {
                *b = ((w * 8 + k as u32) as u8).wrapping_mul(5).wrapping_add(3);
            }
            psmt8h_u64.push(u64::from_le_bytes(bytes));
        }
        let mut clut_u64 = Vec::with_capacity(128);
        for w in 0..128u32 {
            let mut bytes = [0u8; 8];
            for k in 0..2u32 {
                let idx = w * 2 + k;
                let rgba = [
                    (idx & 0xFF) as u8,
                    ((idx.wrapping_mul(7)) & 0xFF) as u8,
                    ((idx ^ 0x3C) & 0xFF) as u8,
                    0x80u8,
                ];
                bytes[(k as usize) * 4..(k as usize) * 4 + 4].copy_from_slice(&rgba);
            }
            clut_u64.push(u64::from_le_bytes(bytes));
        }

        // Phase 1: Upload PSMT8H + CLUT, render GPU depth into ZBP=16 (PSMZ24), and sample PSMT8H.
        // Guardrail #2: sampling PSMT8H from live PSMZ24 MUST incur ZERO GPU depth readbacks!
        for b in [&mut sw, &mut vk] {
            b.write_internal_reg(gs_reg::PRMODECONT, 1);
            b.write_internal_reg(gs_reg::XYOFFSET_1, 0);
            b.write_internal_reg(gs_reg::SCISSOR_1, (63u64 << 16) | (31u64 << 48));

            b.write_internal_reg(
                gs_reg::BITBLTBUF,
                ((16u64 * BLOCKS_PER_PAGE as u64) << 32) | (1u64 << 48) | (0x1Bu64 << 56),
            );
            b.write_internal_reg(gs_reg::TRXPOS, 0);
            b.write_internal_reg(gs_reg::TRXREG, 64u64 | (32u64 << 32));
            b.write_internal_reg(gs_reg::TRXDIR, 0);
            for &word in &psmt8h_u64 {
                b.write_internal_reg(gs_reg::HWREG, word);
            }
            b.write_internal_reg(
                gs_reg::BITBLTBUF,
                ((24u64 * BLOCKS_PER_PAGE as u64) << 32) | (1u64 << 48),
            );
            b.write_internal_reg(gs_reg::TRXPOS, 0);
            b.write_internal_reg(gs_reg::TRXREG, 16u64 | (16u64 << 32));
            b.write_internal_reg(gs_reg::TRXDIR, 0);
            for &word in &clut_u64 {
                b.write_internal_reg(gs_reg::HWREG, word);
            }

            // Write two distinct Z24 bands into ZBP=16.
            b.write_internal_reg(gs_reg::FRAME_1, 1u64 << 16);
            b.write_internal_reg(gs_reg::ZBUF_1, 16u64 | (1u64 << 24)); // PSMZ24, ZMSK=0
            b.write_internal_reg(gs_reg::TEST_1, (1u64 << 16) | (1u64 << 17)); // ZTE=1, ALWAYS
            b.write_internal_reg(gs_reg::PRIM, 6);
            b.write_internal_reg(gs_reg::RGBAQ, 0x3F80_0000_8010_1010);
            b.write_internal_reg(gs_reg::XYZ2, 0x0012_3456u64 << 32);
            b.write_internal_reg(
                gs_reg::XYZ2,
                (32u64 << 4) | (32u64 << 20) | (0x0012_3456u64 << 32),
            );
            b.write_internal_reg(gs_reg::XYZ2, (32u64 << 4) | (0x00AB_CDEFu64 << 32));
            b.write_internal_reg(
                gs_reg::XYZ2,
                (64u64 << 4) | (32u64 << 20) | (0x00AB_CDEFu64 << 32),
            );

            // Sample PSMT8H from TBP=16*32 into FBP=4.
            b.write_internal_reg(gs_reg::FRAME_1, 4u64 | (1u64 << 16));
            b.write_internal_reg(gs_reg::TEST_1, 0);
            b.write_internal_reg(gs_reg::TEXFLUSH, 0);
            b.write_internal_reg(gs_reg::CLAMP_1, 0x5);
            let tex0_8h = (16u64 * BLOCKS_PER_PAGE as u64)
                | (1u64 << 14)
                | (0x1Bu64 << 20)
                | (6u64 << 26)
                | (5u64 << 30)
                | (1u64 << 34)
                | (1u64 << 35)
                | ((24u64 * BLOCKS_PER_PAGE as u64) << 37)
                | (1u64 << 61);
            b.write_internal_reg(gs_reg::TEX0_1, tex0_8h);
            b.write_internal_reg(gs_reg::PRIM, 0x0116);
            b.write_internal_reg(gs_reg::RGBAQ, 0x3F80_0000_8080_8080);
            b.write_internal_reg(gs_reg::UV, 0);
            b.write_internal_reg(gs_reg::XYZ2, 0);
            b.write_internal_reg(gs_reg::UV, (32u64 << 20) | (64u64 << 4));
            b.write_internal_reg(gs_reg::XYZ2, (32u64 << 20) | (64u64 << 4));
        }

        assert_eq!(
            vk.telemetry().cpu_rt_readbacks,
            0,
            "PSMT8H sample over PSMZ24 must not trigger a GPU depth readback"
        );
        assert_eq!(vk.telemetry().cpu_rb_reasons.depth_as_tex, 0);

        // Phase 2: Sample ZBP=16 as PSMCT32 (Depth-as-Texture Stage 1) twice into FBP=8 and FBP=10.
        for b in [&mut sw, &mut vk] {
            b.write_internal_reg(gs_reg::TEXFLUSH, 0);
            let tex0_ct32 = (16u64 * BLOCKS_PER_PAGE as u64)
                | (1u64 << 14)
                | (6u64 << 26) // TW=64
                | (5u64 << 30) // TH=32
                | (1u64 << 34) // TCC=RGBA
                | (1u64 << 35); // TFX=DECAL
            b.write_internal_reg(gs_reg::TEX0_1, tex0_ct32);
            for dst_fbp in [8u64, 10u64] {
                b.write_internal_reg(gs_reg::FRAME_1, dst_fbp | (1u64 << 16));
                b.write_internal_reg(gs_reg::PRIM, 0x0116);
                b.write_internal_reg(gs_reg::UV, 0);
                b.write_internal_reg(gs_reg::XYZ2, 0);
                b.write_internal_reg(gs_reg::UV, (32u64 << 20) | (64u64 << 4));
                b.write_internal_reg(gs_reg::XYZ2, (32u64 << 20) | (64u64 << 4));
            }
        }

        // Exactly 1 DepthAsTex readback across both PSMCT32 samples (2nd hits tex_cache cleanly).
        assert_eq!(vk.telemetry().cpu_rb_reasons.depth_as_tex, 1);

        for fbp in [4u32, 8, 10] {
            let sw_px = sw
                .readout_surface_rgba8(fbp * BLOCKS_PER_PAGE, 1, PixelFormat::Psmct32, 64, 32)
                .expect("sw");
            let vk_px = vk
                .readout_surface_rgba8(fbp * BLOCKS_PER_PAGE, 1, PixelFormat::Psmct32, 64, 32)
                .expect("vk");
            assert_eq!(vk_px, sw_px, "Depth-as-Texture mismatch on FBP={fbp}");
        }
    }

    /// Deliberate LunarG Vulkan SyncVal positive-control probe (`#[ignore]` by default so routine
    /// tests and clean SyncVal runs stay at `0` errors).
    ///
    /// Executes `vkCmdFillBuffer(src)` followed immediately by `vkCmdCopyBuffer(src -> dst)` in
    /// the same command buffer with **no** intervening `TRANSFER_WRITE -> TRANSFER_READ` pipeline
    /// barrier. When run under `VK_INSTANCE_LAYERS=VK_LAYER_KHRONOS_validation` with
    /// `VK_KHRONOS_VALIDATION_VALIDATE_SYNC=true`, LunarG SyncVal MUST emit a
    /// `SYNC-HAZARD-READ-AFTER-WRITE` validation error, proving SyncVal is actively intercepting
    /// our Vulkan calls.
    #[test]
    #[ignore = "deliberate SyncVal hazard positive control; run explicitly under VK_LAYER_KHRONOS_validation + VALIDATE_SYNC=true"]
    fn vulkan_syncval_positive_control_missing_barrier_triggers_hazard() {
        use super::{GpuBuffer, VulkanContext, VulkanGsError};
        use crate::backend::VkSubmitReason;
        use ash::vk;
        use gpu_allocator::MemoryLocation;

        let mut ctx = match VulkanContext::new() {
            Ok(c) => c,
            Err(VulkanGsError::Loader(_) | VulkanGsError::NoSuitableDevice) => return,
            Err(other) => panic!("unexpected Vulkan init error: {other}"),
        };
        let mut src = GpuBuffer::new(
            &mut ctx,
            "syncval_pos_src",
            256,
            vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST,
            MemoryLocation::GpuOnly,
        )
        .expect("alloc src");
        let mut dst = GpuBuffer::new(
            &mut ctx,
            "syncval_pos_dst",
            256,
            vk::BufferUsageFlags::TRANSFER_DST,
            MemoryLocation::GpuOnly,
        )
        .expect("alloc dst");
        let src_h = src.buffer;
        let dst_h = dst.buffer;
        ctx.record_into_cmd(|device, cmd| {
            let region = vk::BufferCopy {
                src_offset: 0,
                dst_offset: 0,
                size: 256,
            };
            // SAFETY: Deliberate positive-control hazard: `src_h` and `dst_h` are valid 256-byte
            // device-local transfer buffers with matching `TRANSFER_SRC`/`TRANSFER_DST` usage;
            // omitting the `TRANSFER_WRITE -> TRANSFER_READ` barrier between `cmd_fill_buffer`
            // and `cmd_copy_buffer` intentionally triggers LunarG `SYNC-HAZARD-READ-AFTER-WRITE`
            // without undefined host memory behavior.
            unsafe {
                device.cmd_fill_buffer(cmd, src_h, 0, 256, 0xA5A5_A5A5);
                device.cmd_copy_buffer(cmd, src_h, dst_h, &[region]);
            }
            Ok(())
        })
        .expect("record positive-control hazard");
        ctx.submit_open_cmd(VkSubmitReason::Flush)
            .expect("submit positive-control hazard");
        src.destroy(&mut ctx);
        dst.destroy(&mut ctx);
    }
}

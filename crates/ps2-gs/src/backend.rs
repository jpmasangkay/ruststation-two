//! Static zero-overhead GS backend dispatch enum (`Sw` reference oracle vs `Vulkan` 1.1 HW GS).
//!
//! Zero `dyn Trait`, zero `unsafe`, and zero heap allocations per register write.

use ps2_common::Reg128;
use thiserror::Error;

use crate::geometry::{BlendAccuracy, FeedbackReason, HwBlendMode};
use crate::pcrtc::{PcrtFrame, VsyncField};
use crate::regs::GsRegs;
use crate::vram::PixelFormat;
use crate::GsState;

/// Metadata for a Vulkan 1.1 compatible physical device enumerated for headless HW GS execution.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VulkanGpuInfo {
    /// Stable 0-based index passed to `--gpu-index <N>` (among compatible Vulkan 1.1 devices).
    pub index: usize,
    pub name: String,
    pub device_type: &'static str,
    pub vendor_id: u32,
    pub device_id: u32,
    pub api_version: (u32, u32, u32),
    pub vram_mib: u64,
    pub dual_src_blend: bool,
    pub independent_blend: bool,
    pub pixel_interlock: bool,
    pub gpu_timestamps: bool,
    pub selected_by_default: bool,
}

/// Per-equation `(A, B, D)` summary produced by [`run_vulkan_blend_sweep`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BlendSweepEquationResult {
    pub a: u8,
    pub b: u8,
    pub d: u8,
    pub hw_blend: HwBlendMode,
    pub uses_dual_src: bool,
    pub weights_tested: usize,
    pub max_abs_delta: u8,
    pub max_allowed_delta: u8,
    pub pixels_gt1: u64,
    pub passed: bool,
}

/// Aggregate result of the standalone SW-oracle Vulkan GPU alpha-blend sweep.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BlendSweepReport {
    pub gpu: VulkanGpuInfo,
    pub equations: Vec<BlendSweepEquationResult>,
    pub total_cases: usize,
    pub overall_max_delta: u8,
    pub total_pixels_gt1: u64,
    pub exact_feedback_draws: u64,
    pub dual_src_draws: u64,
    pub one_one_draws: u64,
    pub all_passed: bool,
}

/// Selects which GS rendering implementation backs [`GsBackend`].
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum GsBackendKind {
    Sw,
    Vulkan,
}

/// Primary reason a GPU-dirty `ColorTarget` had to be resolved back to CPU `edram`.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum CpuReadbackReason {
    /// Cross-format or non-fast-copy Tex-in-RT sampling.
    TexInRtCrossFmt,
    /// `TEX0`/`TEX2` CLUT reload from GPU-dirty pages.
    ClutFromRt,
    /// `TRXDIR=0` (`HOST_TO_LOCAL`) overlapping GPU-dirty destination pages.
    TrxDir0,
    /// `TRXDIR=1` (`LOCAL_TO_HOST`) or `TRXDIR=2` (`LOCAL_TO_LOCAL`) transfer.
    TrxDir12,
    /// Target bit-depth switch (e.g. 32-bit <-> 16-bit) on the same `FBP`.
    FormatSwitch,
    /// PCRTC scanout eDRAM fallback (mixed CPU+GPU pages, 16-bit, or non-aligned target).
    PcrtcFallback,
    /// Direct surface readout (`readout_surface_rgba8`) eDRAM fallback.
    SurfaceReadout,
    /// `TEX0` sampling GPU-dirty `DepthTarget` pages (`Depth-as-Texture` Stage 1 coherent decode).
    DepthAsTex,
}

/// Primary fast-path rejection reason causing a `CpuReadbackReason::TexInRtCrossFmt` readback
/// (mutually exclusive per resolved `ColorTarget`; sums to `CpuReadbackBreakdown::tex_in_rt`).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum TexInRtReason {
    /// Texture format or render-target format is not `PSMCT32`.
    FmtMismatch,
    /// Texture base pointer `TBP` is not `8 KiB` page-aligned (`(tbp & 31) != 0`).
    SubpageTbp,
    /// Overlapping dirty pages belong to a sibling `ColorTarget` whose `FBP != TBP / 32`.
    DifferentFbp,
    /// Render target buffer width `FBW` does not match texture buffer width `TBW`.
    BwMismatch,
    /// Declared power-of-two texture dimensions exceed the GPU `ColorTarget` dimensions.
    DimExceedsRt,
    /// `level_mask` includes pages not currently GPU-owned by `ColorTarget(FBP)`.
    PartialOwner,
}

/// Per-reason breakdown summing to `CpuReadbackBreakdown::tex_in_rt`.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct TexInRtBreakdown {
    pub fmt_mismatch: u64,
    pub subpage_tbp: u64,
    pub different_fbp: u64,
    pub bw_mismatch: u64,
    pub dim_exceeds_rt: u64,
    pub partial_owner: u64,
}

impl TexInRtBreakdown {
    #[inline]
    pub fn record(&mut self, reason: TexInRtReason) {
        match reason {
            TexInRtReason::FmtMismatch => {
                self.fmt_mismatch = self.fmt_mismatch.saturating_add(1);
            }
            TexInRtReason::SubpageTbp => {
                self.subpage_tbp = self.subpage_tbp.saturating_add(1);
            }
            TexInRtReason::DifferentFbp => {
                self.different_fbp = self.different_fbp.saturating_add(1);
            }
            TexInRtReason::BwMismatch => {
                self.bw_mismatch = self.bw_mismatch.saturating_add(1);
            }
            TexInRtReason::DimExceedsRt => {
                self.dim_exceeds_rt = self.dim_exceeds_rt.saturating_add(1);
            }
            TexInRtReason::PartialOwner => {
                self.partial_owner = self.partial_owner.saturating_add(1);
            }
        }
    }

    #[inline]
    pub const fn total(self) -> u64 {
        self.fmt_mismatch
            + self.subpage_tbp
            + self.different_fbp
            + self.bw_mismatch
            + self.dim_exceeds_rt
            + self.partial_owner
    }
}

/// Per-reason mutually-exclusive counts summing to `GsBackendTelemetry::exact_feedback_draws_total`.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct ExactFeedbackBreakdown {
    pub blend_eq: u64,
    pub c_gt_80: u64,
    pub c_ad: u64,
    pub pabe: u64,
    pub date: u64,
    pub colclamp0: u64,
    pub dthe_16bit: u64,
    pub bitwise_fbmsk: u64,
    pub afail_rgb_only: u64,
    pub forced_exact: u64,
}

impl ExactFeedbackBreakdown {
    #[inline]
    pub fn record(&mut self, reason: FeedbackReason) {
        match reason {
            FeedbackReason::None => {}
            FeedbackReason::BlendEqOrNoCap => self.blend_eq = self.blend_eq.saturating_add(1),
            FeedbackReason::CGt80 => self.c_gt_80 = self.c_gt_80.saturating_add(1),
            FeedbackReason::CIsAd => self.c_ad = self.c_ad.saturating_add(1),
            FeedbackReason::Pabe => self.pabe = self.pabe.saturating_add(1),
            FeedbackReason::Date => self.date = self.date.saturating_add(1),
            FeedbackReason::ColclampZero => self.colclamp0 = self.colclamp0.saturating_add(1),
            FeedbackReason::DtheOr16Bit => self.dthe_16bit = self.dthe_16bit.saturating_add(1),
            FeedbackReason::BitwiseFbmsk => {
                self.bitwise_fbmsk = self.bitwise_fbmsk.saturating_add(1)
            }
            FeedbackReason::AfailRgbOnly => {
                self.afail_rgb_only = self.afail_rgb_only.saturating_add(1)
            }
            FeedbackReason::ForcedExact => self.forced_exact = self.forced_exact.saturating_add(1),
        }
    }

    #[inline]
    pub const fn total(self) -> u64 {
        self.blend_eq
            + self.c_gt_80
            + self.c_ad
            + self.pabe
            + self.date
            + self.colclamp0
            + self.dthe_16bit
            + self.bitwise_fbmsk
            + self.afail_rgb_only
            + self.forced_exact
    }
}

/// Per-reason mutually-exclusive counts summing to `GsBackendTelemetry::cpu_rt_readbacks`.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct CpuReadbackBreakdown {
    pub tex_in_rt: u64,
    pub clut_from_rt: u64,
    pub trxdir_0: u64,
    pub trxdir_1_2: u64,
    pub format_switch: u64,
    pub pcrtc_fallback: u64,
    pub surface_readout: u64,
    pub depth_as_tex: u64,
}

impl CpuReadbackBreakdown {
    #[inline]
    pub fn record(&mut self, reason: CpuReadbackReason) {
        match reason {
            CpuReadbackReason::TexInRtCrossFmt => self.tex_in_rt = self.tex_in_rt.saturating_add(1),
            CpuReadbackReason::ClutFromRt => {
                self.clut_from_rt = self.clut_from_rt.saturating_add(1)
            }
            CpuReadbackReason::TrxDir0 => self.trxdir_0 = self.trxdir_0.saturating_add(1),
            CpuReadbackReason::TrxDir12 => self.trxdir_1_2 = self.trxdir_1_2.saturating_add(1),
            CpuReadbackReason::FormatSwitch => {
                self.format_switch = self.format_switch.saturating_add(1)
            }
            CpuReadbackReason::PcrtcFallback => {
                self.pcrtc_fallback = self.pcrtc_fallback.saturating_add(1)
            }
            CpuReadbackReason::SurfaceReadout => {
                self.surface_readout = self.surface_readout.saturating_add(1)
            }
            CpuReadbackReason::DepthAsTex => {
                self.depth_as_tex = self.depth_as_tex.saturating_add(1)
            }
        }
    }

    #[inline]
    pub const fn total(self) -> u64 {
        self.tex_in_rt
            + self.clut_from_rt
            + self.trxdir_0
            + self.trxdir_1_2
            + self.format_switch
            + self.pcrtc_fallback
            + self.surface_readout
            + self.depth_as_tex
    }
}

/// Mutually-exclusive cause of a Vulkan `vkQueueSubmit` (+ `vkWaitForFences`) submission.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum VkSubmitReason {
    /// GPU -> CPU staging readback (`resolve_color_target_to_edram` or PCRTC/surface readout).
    Readback,
    /// Mid-frame draw-batch flush containing at least one `ExactFeedback` / self-shuffle snapshot copy.
    FeedbackCopy,
    /// CPU -> GPU upload, target zero-clear, or target resize copy.
    Upload,
    /// Explicit end-of-frame / VSync / PCRTC boundary draw flush.
    FrameEnd,
    /// Mid-frame draw-batch flush without a feedback snapshot (e.g. `tex_rt` hazard, `TRXDIR`, batch cap).
    Flush,
}

/// Per-reason Vulkan submission counts summing to `GsBackendTelemetry::vk_submits_total`.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct VkSubmitBreakdown {
    pub readback: u64,
    pub feedback_copy: u64,
    pub upload: u64,
    pub frame_end: u64,
    pub flush: u64,
}

impl VkSubmitBreakdown {
    #[inline]
    pub fn record(&mut self, reason: VkSubmitReason) {
        match reason {
            VkSubmitReason::Readback => self.readback = self.readback.saturating_add(1),
            VkSubmitReason::FeedbackCopy => {
                self.feedback_copy = self.feedback_copy.saturating_add(1)
            }
            VkSubmitReason::Upload => self.upload = self.upload.saturating_add(1),
            VkSubmitReason::FrameEnd => self.frame_end = self.frame_end.saturating_add(1),
            VkSubmitReason::Flush => self.flush = self.flush.saturating_add(1),
        }
    }

    #[inline]
    pub const fn total(self) -> u64 {
        self.readback + self.feedback_copy + self.upload + self.frame_end + self.flush
    }

    #[inline]
    pub const fn saturating_sub(self, earlier: Self) -> Self {
        Self {
            readback: self.readback.saturating_sub(earlier.readback),
            feedback_copy: self.feedback_copy.saturating_sub(earlier.feedback_copy),
            upload: self.upload.saturating_sub(earlier.upload),
            frame_end: self.frame_end.saturating_sub(earlier.frame_end),
            flush: self.flush.saturating_sub(earlier.flush),
        }
    }
}

/// Fixed 8-bucket log-scale histogram of per-submit `vkQueueSubmit + vkWaitForFences` wall time.
///
/// Buckets: `<25us`, `25-100us`, `100-250us`, `250-500us`, `0.5-1ms`, `1-2ms`, `2-5ms`, `>=5ms`.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct VkSubmitHistogram {
    pub buckets: [u64; 8],
}

impl VkSubmitHistogram {
    pub const LABELS: [&'static str; 8] = [
        "<25us",
        "25-100us",
        "100-250us",
        "250-500us",
        "0.5-1ms",
        "1-2ms",
        "2-5ms",
        ">=5ms",
    ];

    #[inline]
    pub fn record_ns(&mut self, elapsed_ns: u64) {
        let idx = if elapsed_ns < 25_000 {
            0
        } else if elapsed_ns < 100_000 {
            1
        } else if elapsed_ns < 250_000 {
            2
        } else if elapsed_ns < 500_000 {
            3
        } else if elapsed_ns < 1_000_000 {
            4
        } else if elapsed_ns < 2_000_000 {
            5
        } else if elapsed_ns < 5_000_000 {
            6
        } else {
            7
        };
        self.buckets[idx] = self.buckets[idx].saturating_add(1);
    }

    #[inline]
    pub const fn total(self) -> u64 {
        self.buckets[0]
            + self.buckets[1]
            + self.buckets[2]
            + self.buckets[3]
            + self.buckets[4]
            + self.buckets[5]
            + self.buckets[6]
            + self.buckets[7]
    }

    #[inline]
    pub const fn saturating_sub(self, earlier: Self) -> Self {
        Self {
            buckets: [
                self.buckets[0].saturating_sub(earlier.buckets[0]),
                self.buckets[1].saturating_sub(earlier.buckets[1]),
                self.buckets[2].saturating_sub(earlier.buckets[2]),
                self.buckets[3].saturating_sub(earlier.buckets[3]),
                self.buckets[4].saturating_sub(earlier.buckets[4]),
                self.buckets[5].saturating_sub(earlier.buckets[5]),
                self.buckets[6].saturating_sub(earlier.buckets[6]),
                self.buckets[7].saturating_sub(earlier.buckets[7]),
            ],
        }
    }

    pub fn format_compact(self) -> String {
        use core::fmt::Write as _;
        let mut s = String::new();
        for (i, label) in Self::LABELS.iter().enumerate() {
            if i > 0 {
                s.push(' ');
            }
            let _ = write!(s, "{label}={}", self.buckets[i]);
        }
        s
    }
}

/// Live hardware/software GS telemetry counters exposed across `MTGS` and CLI benchmarks.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct GsBackendTelemetry {
    /// Coalesced GPU draws using Vulkan `dualSrcBlend` (`AddOneSrc1A`, `AddOneInvSrc1A`, `SubOneSrc1A`, `RevSubOneSrc1A`).
    pub dual_src_draws_total: u64,
    /// Coalesced GPU draws using exact integer-precomputed Vulkan 1.0 `ONE, ONE` blends (`AddOneOne`, `RevSubOneOne`).
    pub one_one_blend_draws_total: u64,
    pub exact_feedback_draws_total: u64,
    pub exact_feedback_draws_cur_frame: u64,
    pub exact_feedback_draws_last_frame: u64,
    pub exact_feedback_draws_max_frame: u64,
    pub exact_feedback_reasons: ExactFeedbackBreakdown,
    pub channel_shuffles_folded: u64,
    pub rt_fast_copies: u64,
    /// Full-target Z-clear-via-color-alias (`FRAME.FBP == ZBP`) draws handled via
    /// `vkCmdClearDepthStencilImage` with zero CPU readback.
    pub depth_clear_fast_paths: u64,
    /// `G-038` diagnostic counter: number of `PSMZ32` `D32_SFLOAT` depth readbacks that observed
    /// quantized values `> 2^24` (`0x0100_0000`).
    pub psmz32_lossy_readbacks: u64,
    pub render_passes_total: u64,
    pub cpu_rt_readbacks: u64,
    pub cpu_rb_reasons: CpuReadbackBreakdown,
    pub tex_in_rt_reasons: TexInRtBreakdown,
    pub pipelines_compiled: u64,
    pub pipeline_cache_loaded_from_disk: bool,
    pub pipeline_cache_loaded_bytes: usize,
    pub pipeline_cache_saved_bytes: usize,
    pub frames_counted: u64,
    /// Cumulative coarse GPU submission/readback wall time on the backend thread (populated only
    /// when opt-in `set_profile_timing(true)` is enabled, e.g. `--bench-browser` / `--bench-replay`).
    pub gpu_work_ns: u64,
    /// `true` when the active GPU queue supports hardware timestamp queries (`timestampValidBits > 0`).
    pub gpu_timestamps_supported: bool,
    /// Cumulative hardware GPU execution time measured via Vulkan `TIMESTAMP` queries (populated
    /// when `set_profile_timing(true)` and `gpu_timestamps_supported == true`).
    pub gpu_timestamp_ns: u64,
    /// Total Vulkan `vkQueueSubmit` (+ `vkWaitForFences`) calls issued.
    pub vk_submits_total: u64,
    /// Mutually-exclusive per-reason Vulkan submission counts summing to `vk_submits_total`.
    pub vk_submit_reasons: VkSubmitBreakdown,
    /// Cumulative host wall time spent inside `vkQueueSubmit` (when `set_profile_timing(true)`).
    pub vk_queue_submit_ns: u64,
    /// Cumulative host wall time spent inside `vkWaitForFences` (when `set_profile_timing(true)`).
    pub vk_fence_wait_ns: u64,
    /// Per-submit `vkQueueSubmit + vkWaitForFences` duration histogram (when `set_profile_timing(true)`).
    pub vk_submit_hist: VkSubmitHistogram,
}

/// Errors produced when creating or reading back from a hardware [`GsBackend`].
#[derive(Debug, Error)]
pub enum GsBackendError {
    #[error(
        "Vulkan GS backend was requested, but ps2-gs was compiled without the `vulkan` feature"
    )]
    VulkanFeatureDisabled,
    #[error("unsupported surface readout pixel format {0:?}")]
    UnsupportedSurfaceFormat(PixelFormat),
    #[cfg(feature = "vulkan")]
    #[error("Vulkan GS backend error: {0}")]
    Vulkan(#[from] crate::vulkan::VulkanGsError),
}

/// Static dispatch enum wrapping either the reference SW GS (`GsState`) or the headless
/// Vulkan 1.1 hardware GS (`VulkanGsBackend`).
pub enum GsBackend {
    Sw(Box<GsState>),
    #[cfg(feature = "vulkan")]
    Vulkan(Box<crate::vulkan::VulkanGsBackend>),
}

impl Default for GsBackend {
    fn default() -> Self {
        Self::new_sw()
    }
}

impl GsBackend {
    /// Construct a reference software GS backend.
    pub fn new_sw() -> Self {
        Self::Sw(Box::default())
    }

    /// Wrap an existing software [`GsState`].
    pub fn from_sw(state: Box<GsState>) -> Self {
        Self::Sw(state)
    }

    /// Enumerate all Vulkan 1.1 compatible graphics physical devices suitable for HW GS execution.
    pub fn enumerate_vulkan_gpus() -> Result<Vec<VulkanGpuInfo>, GsBackendError> {
        #[cfg(feature = "vulkan")]
        {
            Ok(crate::vulkan::VulkanGsBackend::enumerate_gpus()?)
        }
        #[cfg(not(feature = "vulkan"))]
        {
            Err(GsBackendError::VulkanFeatureDisabled)
        }
    }

    /// Construct a headless Vulkan 1.1 hardware GS backend, failing fast if unavailable.
    pub fn new_vulkan() -> Result<Self, GsBackendError> {
        Self::new_vulkan_with_gpu_index(BlendAccuracy::DualSrcFast, None)
    }

    /// Construct a headless Vulkan 1.1 hardware GS backend with explicit [`BlendAccuracy`].
    pub fn new_vulkan_with_accuracy(accuracy: BlendAccuracy) -> Result<Self, GsBackendError> {
        Self::new_vulkan_with_gpu_index(accuracy, None)
    }

    /// Construct a headless Vulkan 1.1 hardware GS backend with explicit [`BlendAccuracy`] and
    /// optional physical-device override `gpu_index` (`None` keeps discrete-first selection).
    pub fn new_vulkan_with_gpu_index(
        accuracy: BlendAccuracy,
        gpu_index: Option<usize>,
    ) -> Result<Self, GsBackendError> {
        #[cfg(feature = "vulkan")]
        {
            Ok(Self::Vulkan(Box::new(
                crate::vulkan::VulkanGsBackend::new_with_gpu_index(accuracy, gpu_index)?,
            )))
        }
        #[cfg(not(feature = "vulkan"))]
        {
            let _ = (accuracy, gpu_index);
            Err(GsBackendError::VulkanFeatureDisabled)
        }
    }

    /// Metadata describing the active Vulkan GPU (`None` when running the reference SW GS).
    pub fn vulkan_gpu_info(&self) -> Option<VulkanGpuInfo> {
        match self {
            Self::Sw(_) => None,
            #[cfg(feature = "vulkan")]
            Self::Vulkan(vk) => Some(vk.gpu_info()),
        }
    }

    /// Construct a Vulkan 1.1 hardware GS backend if available, otherwise log a warning and
    /// fall back cleanly to the reference SW GS.
    pub fn new_vulkan_or_sw() -> Self {
        match Self::new_vulkan() {
            Ok(vk) => vk,
            Err(err) => {
                tracing::warn!(error = %err, "Vulkan 1.1 GS unavailable; falling back to SW GS");
                Self::new_sw()
            }
        }
    }

    /// Enable or disable opt-in coarse GPU submission/readback wall-time profiling (`false` by
    /// default so normal runs incur zero `Instant::now()` calls).
    #[inline]
    pub fn set_profile_timing(&mut self, enable: bool) {
        match self {
            Self::Sw(_) => {
                let _ = enable;
            }
            #[cfg(feature = "vulkan")]
            Self::Vulkan(vk) => vk.set_profile_timing(enable),
        }
    }

    #[inline]
    pub const fn kind(&self) -> GsBackendKind {
        match self {
            Self::Sw(_) => GsBackendKind::Sw,
            #[cfg(feature = "vulkan")]
            Self::Vulkan(_) => GsBackendKind::Vulkan,
        }
    }

    pub fn reset(&mut self) {
        match self {
            Self::Sw(sw) => sw.reset(),
            #[cfg(feature = "vulkan")]
            Self::Vulkan(vk) => vk.reset(),
        }
    }

    #[inline]
    pub fn write_internal_reg(&mut self, reg: u8, data: u64) {
        match self {
            Self::Sw(sw) => sw.write_internal_reg(reg, data),
            #[cfg(feature = "vulkan")]
            Self::Vulkan(vk) => vk.write_internal_reg(reg, data),
        }
    }

    #[inline]
    pub fn write_privileged_display(&mut self, offset: u32, data: u64) {
        match self {
            Self::Sw(sw) => sw.write_privileged_display(offset, data),
            #[cfg(feature = "vulkan")]
            Self::Vulkan(vk) => vk.write_privileged_display(offset, data),
        }
    }

    /// Flush any batched GPU geometry draws (no-op on SW GS).
    pub fn flush(&mut self) {
        match self {
            Self::Sw(_) => {}
            #[cfg(feature = "vulkan")]
            Self::Vulkan(vk) => {
                if let Err(err) = vk.flush() {
                    tracing::error!(error = %err, "Vulkan GS flush failed");
                }
            }
        }
    }

    /// Flush any batched GPU geometry draws at an explicit frame / VSync boundary (identical to
    /// [`Self::flush`], attributing any resulting Vulkan submit to [`VkSubmitReason::FrameEnd`]).
    pub fn flush_frame_end(&mut self) {
        match self {
            Self::Sw(_) => {}
            #[cfg(feature = "vulkan")]
            Self::Vulkan(vk) => {
                if let Err(err) = vk.flush_frame_end() {
                    tracing::error!(error = %err, "Vulkan GS frame-end flush failed");
                }
            }
        }
    }

    /// Latch per-frame telemetry counters at an explicit frame boundary (PCRTC VBlank or harness).
    pub fn on_frame_end(&mut self) {
        match self {
            Self::Sw(_) => {}
            #[cfg(feature = "vulkan")]
            Self::Vulkan(vk) => vk.on_frame_end(),
        }
    }

    /// Snapshot current backend telemetry counters (`Default` for SW GS).
    #[inline]
    pub fn telemetry(&self) -> GsBackendTelemetry {
        match self {
            Self::Sw(_) => GsBackendTelemetry::default(),
            #[cfg(feature = "vulkan")]
            Self::Vulkan(vk) => vk.telemetry(),
        }
    }

    /// Explicitly persist the Vulkan `VkPipelineCache` to disk (no-op on SW GS).
    pub fn save_pipeline_cache(&mut self) -> std::io::Result<usize> {
        match self {
            Self::Sw(_) => Ok(0),
            #[cfg(feature = "vulkan")]
            Self::Vulkan(vk) => vk.save_pipeline_cache(),
        }
    }

    /// Load a full 4 MiB swizzled eDRAM snapshot into the active GS backend.
    pub fn load_vram_bytes(&mut self, src: &[u8]) -> bool {
        match self {
            Self::Sw(sw) => sw.vram.load_bytes(src),
            #[cfg(feature = "vulkan")]
            Self::Vulkan(vk) => vk.load_vram_bytes(src),
        }
    }

    /// Hydrate internal GS registers from a 128-entry raw register snapshot without side-effect kicks.
    pub fn hydrate_internal_regs_from_raw(&mut self, raw: &[u64; 128]) {
        match self {
            Self::Sw(sw) => sw.hydrate_internal_regs_from_raw(raw),
            #[cfg(feature = "vulkan")]
            Self::Vulkan(vk) => vk.hydrate_internal_regs_from_raw(raw),
        }
    }

    /// Load an 8,192-byte privileged GS register MMIO snapshot (`0x1200_0000..=0x1200_1FFF`).
    pub fn load_privileged_snapshot(&mut self, regs_8k: &[u8]) -> bool {
        match self {
            Self::Sw(sw) => sw.load_privileged_snapshot(regs_8k),
            #[cfg(feature = "vulkan")]
            Self::Vulkan(vk) => vk.load_privileged_snapshot(regs_8k),
        }
    }

    #[inline]
    pub fn regs(&self) -> &GsRegs {
        match self {
            Self::Sw(sw) => &sw.regs,
            #[cfg(feature = "vulkan")]
            Self::Vulkan(vk) => vk.regs(),
        }
    }

    #[inline]
    pub fn is_pcrtc_active(&self) -> bool {
        match self {
            Self::Sw(sw) => sw.is_pcrtc_active(),
            #[cfg(feature = "vulkan")]
            Self::Vulkan(vk) => vk.is_pcrtc_active(),
        }
    }

    pub fn readout_pcrtc_frame(&mut self, field: VsyncField) -> Option<PcrtFrame> {
        match self {
            Self::Sw(sw) => sw.readout_pcrtc_frame(field),
            #[cfg(feature = "vulkan")]
            Self::Vulkan(vk) => vk.readout_pcrtc_frame(field),
        }
    }

    #[inline]
    pub fn is_local_to_host_active(&self) -> bool {
        match self {
            Self::Sw(sw) => sw.is_local_to_host_active(),
            #[cfg(feature = "vulkan")]
            Self::Vulkan(vk) => vk.is_local_to_host_active(),
        }
    }

    #[inline]
    pub fn read_local_to_host_qwc(&mut self) -> Option<Reg128> {
        match self {
            Self::Sw(sw) => sw.read_local_to_host_qwc(),
            #[cfg(feature = "vulkan")]
            Self::Vulkan(vk) => vk.read_local_to_host_qwc(),
        }
    }

    /// Read back an RGBA8 (`width * height * 4` bytes) rectangle from the active GS surface.
    pub fn readout_surface_rgba8(
        &mut self,
        bp_blocks: u32,
        bw: u32,
        format: PixelFormat,
        width: u32,
        height: u32,
    ) -> Result<Vec<u8>, GsBackendError> {
        match self {
            Self::Sw(sw) => readout_sw_surface_rgba8(sw, bp_blocks, bw, format, width, height),
            #[cfg(feature = "vulkan")]
            Self::Vulkan(vk) => Ok(vk.readout_surface_rgba8(bp_blocks, bw, format, width, height)?),
        }
    }

    #[inline]
    pub fn as_sw(&self) -> Option<&GsState> {
        match self {
            Self::Sw(sw) => Some(sw),
            #[cfg(feature = "vulkan")]
            Self::Vulkan(_) => None,
        }
    }

    #[inline]
    pub fn as_sw_mut(&mut self) -> Option<&mut GsState> {
        match self {
            Self::Sw(sw) => Some(sw),
            #[cfg(feature = "vulkan")]
            Self::Vulkan(_) => None,
        }
    }

    #[inline]
    pub fn into_sw(self) -> Option<Box<GsState>> {
        match self {
            Self::Sw(sw) => Some(sw),
            #[cfg(feature = "vulkan")]
            Self::Vulkan(_) => None,
        }
    }
}

/// Run the standalone SW-oracle GPU alpha-blend sweep across all statically safe PS2 blend
/// equations (`DualSrcFast` path, full 256×256 `(Cd, Cs)` coverage per weight) on the selected
/// Vulkan GPU (`gpu_index = None` keeps discrete-first selection).
pub fn run_vulkan_blend_sweep(
    gpu_index: Option<usize>,
) -> Result<BlendSweepReport, GsBackendError> {
    #[cfg(feature = "vulkan")]
    {
        Ok(crate::vulkan::VulkanGsBackend::run_blend_sweep(gpu_index)?)
    }
    #[cfg(not(feature = "vulkan"))]
    {
        let _ = gpu_index;
        Err(GsBackendError::VulkanFeatureDisabled)
    }
}

/// Read an RGBA8 (`width * height * 4` bytes) rectangle from SW [`GsState::vram`].
pub fn readout_sw_surface_rgba8(
    gs: &GsState,
    bp_blocks: u32,
    bw: u32,
    format: PixelFormat,
    width: u32,
    height: u32,
) -> Result<Vec<u8>, GsBackendError> {
    readout_vram_surface_rgba8(&gs.vram, bp_blocks, bw, format, width, height)
}

/// Read an RGBA8 (`width * height * 4` bytes) rectangle directly from swizzled [`crate::GsVram`].
pub fn readout_vram_surface_rgba8(
    vram: &crate::GsVram,
    bp_blocks: u32,
    bw: u32,
    format: PixelFormat,
    width: u32,
    height: u32,
) -> Result<Vec<u8>, GsBackendError> {
    let total = (width as usize)
        .saturating_mul(height as usize)
        .saturating_mul(4);
    let mut out = Vec::with_capacity(total);
    for y in 0..height {
        for x in 0..width {
            let raw = vram.read_pixel_raw(format, bp_blocks, bw, x, y);
            let px = match format {
                PixelFormat::Psmct32 | PixelFormat::Psmz32 => [
                    raw as u8,
                    (raw >> 8) as u8,
                    (raw >> 16) as u8,
                    (raw >> 24) as u8,
                ],
                PixelFormat::Psmct24 | PixelFormat::Psmz24 => {
                    [raw as u8, (raw >> 8) as u8, (raw >> 16) as u8, 0xFF]
                }
                PixelFormat::Psmct16
                | PixelFormat::Psmct16s
                | PixelFormat::Psmz16
                | PixelFormat::Psmz16s => {
                    let r5 = (raw & 0x1F) as u8;
                    let g5 = ((raw >> 5) & 0x1F) as u8;
                    let b5 = ((raw >> 10) & 0x1F) as u8;
                    let a1 = ((raw >> 15) & 1) as u8;
                    [
                        (r5 << 3) | (r5 >> 2),
                        (g5 << 3) | (g5 >> 2),
                        (b5 << 3) | (b5 >> 2),
                        if a1 != 0 { 0xFF } else { 0x00 },
                    ]
                }
                other => return Err(GsBackendError::UnsupportedSurfaceFormat(other)),
            };
            out.extend_from_slice(&px);
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vk_submit_breakdown_and_histogram_deltas_are_exact() {
        let mut b0 = VkSubmitBreakdown::default();
        b0.record(VkSubmitReason::Upload);
        b0.record(VkSubmitReason::FrameEnd);
        assert_eq!(b0.total(), 2);

        let mut b1 = b0;
        b1.record(VkSubmitReason::Readback);
        b1.record(VkSubmitReason::FeedbackCopy);
        b1.record(VkSubmitReason::Flush);
        b1.record(VkSubmitReason::FrameEnd);
        assert_eq!(b1.total(), 6);

        let delta = b1.saturating_sub(b0);
        assert_eq!(delta.readback, 1);
        assert_eq!(delta.feedback_copy, 1);
        assert_eq!(delta.upload, 0);
        assert_eq!(delta.frame_end, 1);
        assert_eq!(delta.flush, 1);
        assert_eq!(delta.total(), 4);

        let mut h0 = VkSubmitHistogram::default();
        h0.record_ns(10_000); // <25us
        h0.record_ns(50_000); // 25-100us

        let mut h1 = h0;
        for ns in [
            0, 24_999, 25_000, 100_000, 250_000, 500_000, 1_000_000, 2_000_000, 5_000_000,
        ] {
            h1.record_ns(ns);
        }
        let hd = h1.saturating_sub(h0);
        assert_eq!(hd.buckets, [2, 1, 1, 1, 1, 1, 1, 1]);
        assert_eq!(hd.total(), 9);
        assert!(hd.format_compact().contains("<25us=2"));
        assert!(hd.format_compact().contains(">=5ms=1"));
    }
}

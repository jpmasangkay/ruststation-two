//! Platform-independent PlayStation 2 Graphics Synthesizer (`ps2-gs`) reference state & renderer.
//!
//! All software GS modules forbid `unsafe` code (`#[forbid(unsafe_code)]`), have zero dependencies
//! on `ps2-core`, and implement deterministic fixed-point/integer rules. When the opt-in `vulkan`
//! Cargo feature is enabled, raw Vulkan 1.1 FFI calls are strictly isolated inside [`vulkan`].

#![deny(unsafe_code)]

#[forbid(unsafe_code)]
pub mod backend;
#[forbid(unsafe_code)]
pub mod coverage;
#[forbid(unsafe_code)]
pub mod fragment;
#[forbid(unsafe_code)]
pub mod geometry;
#[forbid(unsafe_code)]
pub mod packet;
#[forbid(unsafe_code)]
pub mod pcrtc;
#[forbid(unsafe_code)]
pub mod raster;
#[forbid(unsafe_code)]
pub mod regs;
#[forbid(unsafe_code)]
pub mod texture;
#[forbid(unsafe_code)]
pub mod transfer;
#[forbid(unsafe_code)]
pub mod vram;

#[cfg(feature = "vulkan")]
#[allow(unsafe_code)]
pub mod vulkan;

pub use backend::{
    readout_sw_surface_rgba8, run_vulkan_blend_sweep, BlendSweepEquationResult, BlendSweepReport,
    CpuReadbackBreakdown, CpuReadbackReason, ExactFeedbackBreakdown, GsBackend, GsBackendError,
    GsBackendKind, GsBackendTelemetry, TexInRtBreakdown, TexInRtReason, VkSubmitBreakdown,
    VkSubmitHistogram, VkSubmitReason, VulkanGpuInfo,
};
pub use coverage::{
    is_pixel_covered, is_pixel_covered_active, CoverageConvention, CoveragePrimitive,
    ACTIVE_COVERAGE,
};
pub use geometry::{
    BlendAccuracy, ChannelShuffleMode, DepthCompareOp, DualSrcSubmode, FeedbackReason,
    FragDrawState, FragPassMode, FragShaderVariant, GeomPipelineKey, GeomTopology, GsDrawCmd,
    GsGeometryAssembler, GsGpuVertex, HwBlendMode, KickOptions, RenderTargetDesc, ScissorRect,
    ShuffleDrawState, TexDrawState,
};
pub use packet::{
    decode_packed_qwc, execute_gsp_script, execute_gsp_script_backend, parse_gsp_script,
    GifDataFormat, GifStreamDecoder, GifTag, GspCommand, GspParseError, GspSurfaceHint,
    PackedDecodeOutcome,
};
pub use pcrtc::{PcrtCircuitRect, PcrtFrame, VsyncField, MAX_PCRTC_HEIGHT, MAX_PCRTC_WIDTH};
pub use raster::{GsVertex, RasterizerState};
pub use regs::{gs_reg, GsRegs, PRIVILEGED_REGS_SNAPSHOT_BYTES};
pub use texture::ClutCache;
pub use transfer::{TransferMode, TransferState};
pub use vram::{
    compute_page_mask, GsVram, PageMask, PixelFormat, PixelLocation, BLOCKS_PER_PAGE, PAGE_BYTES,
    VRAM_PAGES,
};

pub use ps2_common::Reg128;

/// Top-level GS device state (registers, 4 MB VRAM, transfers, rasterizer, display).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GsState {
    pub regs: GsRegs,
    pub vram: GsVram,
    pub transfer: TransferState,
    pub rasterizer: RasterizerState,
}

impl Default for GsState {
    fn default() -> Self {
        Self::new()
    }
}

impl GsState {
    pub fn new() -> Self {
        Self {
            regs: GsRegs::new(),
            vram: GsVram::new(),
            transfer: TransferState::new(),
            rasterizer: RasterizerState::new(),
        }
    }

    /// Clear registers, 4 MB VRAM, active transfers, and rasterizer state in place.
    pub fn reset(&mut self) {
        self.regs = GsRegs::new();
        self.vram.clear();
        self.transfer.reset();
        self.rasterizer.reset();
    }

    #[inline]
    pub fn internal_reg(&self, reg: u8) -> u64 {
        self.regs.raw[usize::from(reg & 0x7F)]
    }

    /// Apply a 64-bit internal GS register write (`0x00..=0x62`).
    pub fn write_internal_reg(&mut self, reg: u8, data: u64) {
        self.regs.write_internal(reg, data);
        match reg {
            gs_reg::PRIM => {
                self.rasterizer.on_prim_write(self.regs.prim);
            }
            gs_reg::XYZF2 => {
                self.rasterizer
                    .vertex_kick(&self.regs, &mut self.vram, data, true, true);
            }
            gs_reg::XYZ2 => {
                self.rasterizer
                    .vertex_kick(&self.regs, &mut self.vram, data, false, true);
            }
            gs_reg::XYZF3 => {
                self.rasterizer
                    .vertex_kick(&self.regs, &mut self.vram, data, true, false);
            }
            gs_reg::XYZ3 => {
                self.rasterizer
                    .vertex_kick(&self.regs, &mut self.vram, data, false, false);
            }
            gs_reg::TEX0_1 | gs_reg::TEX2_1 => {
                self.rasterizer.on_tex_reg_write(&self.regs, &self.vram, 0);
            }
            gs_reg::TEX0_2 | gs_reg::TEX2_2 => {
                self.rasterizer.on_tex_reg_write(&self.regs, &self.vram, 1);
            }
            gs_reg::TRXDIR => {
                self.transfer
                    .start_trxdir(&self.regs, &mut self.vram, data as u8);
            }
            gs_reg::HWREG => {
                self.transfer.write_hwreg(&mut self.vram, data);
            }
            _ => {}
        }
    }

    /// Update PCRTC privileged display registers (`0x1200_0000..=0x1200_00E0`).
    pub fn write_privileged_display(&mut self, offset: u32, data: u64) {
        self.regs.write_privileged_display(offset, data);
    }

    /// Hydrate internal registers from a `128`-entry raw register snapshot without side-effect kicks.
    pub fn hydrate_internal_regs_from_raw(&mut self, raw: &[u64; 128]) {
        self.regs.hydrate_from_raw(raw);
        self.rasterizer.on_prim_write(self.regs.prim);
    }

    /// Load an `8,192`-byte privileged GS register snapshot (`0x1200_0000..=0x1200_1FFF`).
    ///
    /// Returns `false` without mutating state if `regs_8k.len() != PRIVILEGED_REGS_SNAPSHOT_BYTES`.
    pub fn load_privileged_snapshot(&mut self, regs_8k: &[u8]) -> bool {
        self.regs.load_privileged_snapshot(regs_8k)
    }

    /// Return `true` if PCRTC display scanout (`EN1` or `EN2`) is active with non-zero dimensions.
    #[inline]
    pub const fn is_pcrtc_active(&self) -> bool {
        pcrtc::is_active(&self.regs.priv_display)
    }

    /// Resolve the displayed RGB888 PCRTC frame from `PMODE`/`SMODE2`/`DISPFB`/`DISPLAY`/`BGCOLOR`.
    pub fn readout_pcrtc_frame(&self, field: VsyncField) -> Option<PcrtFrame> {
        pcrtc::readout_frame(&self.regs.priv_display, &self.vram, field)
    }

    /// Return `true` when a `Local -> Host` (`TRXDIR == 1`) VRAM readback transfer is active.
    #[inline(always)]
    pub const fn is_local_to_host_active(&self) -> bool {
        self.transfer.is_local_to_host_active()
    }

    /// Read one 64-bit word from an active `Local -> Host` (`TRXDIR=1`) transfer.
    pub fn read_local_to_host_u64(&mut self) -> Option<u64> {
        self.transfer.read_local_to_host_u64(&self.vram)
    }

    /// Read one 128-bit quadword from an active `Local -> Host` (`TRXDIR=1`) transfer.
    pub fn read_local_to_host_qwc(&mut self) -> Option<Reg128> {
        self.transfer.read_local_to_host_qwc(&self.vram)
    }
}

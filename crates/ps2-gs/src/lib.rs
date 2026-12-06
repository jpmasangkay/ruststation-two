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
pub use pcrtc::{
    fnv1a64_rgb_bytes, PcrtCircuitRect, PcrtFrame, VsyncField, FNV1A64_OFFSET_BASIS, FNV1A64_PRIME,
    MAX_PCRTC_HEIGHT, MAX_PCRTC_WIDTH,
};
pub use raster::{GsVertex, RasterizerState};
pub use regs::{gs_reg, GsRegs, PRIVILEGED_REGS_SNAPSHOT_BYTES};
pub use texture::ClutCache;
pub use transfer::{TransferMode, TransferState};
pub use vram::{
    compute_page_mask, GsVram, PageMask, PixelFormat, PixelLocation, BLOCKS_PER_PAGE, PAGE_BYTES,
    VRAM_PAGES,
};

pub use ps2_common::Reg128;

/// Self-contained point-in-time snapshot of software [`GsState`] suitable for Blueprint §7 v1
/// `.gs` stream headers (`[u64; 128]` raw internal registers, `4 MiB` swizzled eDRAM, and `8 KiB`
/// privileged display registers).
///
/// Captures SW GS state only (Vulkan GPU-dirty snapshot is intentionally deferred; mid-run `.gs`
/// captures record from the reference SW GS oracle and replay on both SW and Vulkan).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GsStateSnapshot {
    pub raw_regs: [u64; 128],
    pub vram: Box<[u8]>,
    pub priv_regs: Box<[u8]>,
}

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

    /// Hydrate internal registers from a `128`-entry raw register snapshot without side-effect kicks,
    /// re-syncing the 1 KiB CLUT cache cleanly from `self.vram`.
    pub fn hydrate_internal_regs_from_raw(&mut self, raw: &[u64; 128]) {
        self.regs.hydrate_from_raw(raw);
        self.rasterizer.on_prim_write(self.regs.prim);
        self.rasterizer.hydrate_clut(&self.regs, &self.vram);
    }

    /// Capture a self-contained Blueprint §7 v1 snapshot of SW GS registers, `4 MiB` VRAM, and
    /// `8 KiB` privileged display registers without mutating live GS state.
    pub fn snapshot_state(&self) -> GsStateSnapshot {
        let mut raw_regs = self.regs.raw;
        // `XYZF2`/`XYZF3` updates active `regs.fog` without rewriting `raw[FOG]`; copy the live
        // active fog register into the snapshot so `hydrate_from_raw` restores identical state.
        raw_regs[usize::from(gs_reg::FOG)] = self.regs.fog.0;

        let mut vram = vec![0u8; vram::VRAM_SIZE_BYTES].into_boxed_slice();
        let vram_ok = self.vram.write_bytes_to(&mut vram);
        debug_assert!(vram_ok);

        let mut priv_regs = vec![0u8; PRIVILEGED_REGS_SNAPSHOT_BYTES].into_boxed_slice();
        let priv_ok = self.regs.write_privileged_snapshot_to(&mut priv_regs);
        debug_assert!(priv_ok);

        GsStateSnapshot {
            raw_regs,
            vram,
            priv_regs,
        }
    }

    /// Restore SW GS state from a [`GsStateSnapshot`] (`4 MiB` eDRAM, internal registers with
    /// CLUT cache re-sync, and `8 KiB` privileged display registers).
    ///
    /// Returns `false` without mutating state if snapshot buffer lengths are invalid.
    pub fn restore_snapshot(&mut self, snap: &GsStateSnapshot) -> bool {
        if snap.vram.len() != vram::VRAM_SIZE_BYTES
            || snap.priv_regs.len() != PRIVILEGED_REGS_SNAPSHOT_BYTES
        {
            return false;
        }
        self.reset();
        let vram_ok = self.vram.load_bytes(&snap.vram);
        debug_assert!(vram_ok);
        self.hydrate_internal_regs_from_raw(&snap.raw_regs);
        let priv_ok = self.load_privileged_snapshot(&snap.priv_regs);
        debug_assert!(priv_ok);
        vram_ok && priv_ok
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

    /// Return `true` when a `Host -> Local` (`TRXDIR == 0`) VRAM upload transfer is active.
    #[inline(always)]
    pub const fn is_host_to_local_active(&self) -> bool {
        self.transfer.is_host_to_local_active()
    }

    /// Return `true` when a `Local -> Host` (`TRXDIR == 1`) VRAM readback transfer is active.
    #[inline(always)]
    pub const fn is_local_to_host_active(&self) -> bool {
        self.transfer.is_local_to_host_active()
    }

    /// Return `true` when no incomplete or strip/fan tail vertices remain in the GS vertex queue.
    #[inline(always)]
    pub const fn is_vertex_queue_empty(&self) -> bool {
        self.rasterizer.is_vertex_queue_empty()
    }

    /// Return the current number of latched vertices in the GS vertex queue (`0..=2`).
    #[inline(always)]
    pub const fn vertex_queue_len(&self) -> u8 {
        self.rasterizer.vertex_queue_len()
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

#[cfg(test)]
mod snapshot_tests {
    use super::*;

    #[test]
    fn gs_state_snapshot_roundtrip_resyncs_clut_for_cld_zero_and_preserves_xyzf_fog() {
        let mut live = GsState::new();

        // Populate a PSMT8 texture at block 256 (tbp0=256, bw=1) and a PSMCT32 CSM1 CLUT at block 320.
        let tbp0_blocks = 256u32;
        let cbp_blocks = 320u32;
        for y in 0..8u32 {
            for x in 0..8u32 {
                live.vram.write_pixel_raw(
                    PixelFormat::Psmt8,
                    tbp0_blocks,
                    1,
                    x,
                    y,
                    (y * 8 + x) & 0xFF,
                );
            }
        }
        for i in 0..16u32 {
            for j in 0..16u32 {
                let idx = j * 16 + i;
                let color = 0x8000_0000
                    | (((idx * 3) & 0xFF) << 16)
                    | (((idx * 5) & 0xFF) << 8)
                    | ((idx * 7) & 0xFF);
                live.vram
                    .write_pixel_raw(PixelFormat::Psmct32, cbp_blocks, 1, i, j, color);
            }
        }

        // Load CLUT with CLD=2, then rewrite TEX0_1 with CLD=0 (reuse cached CLUT).
        let base_tex0 = u64::from(tbp0_blocks)
            | (1u64 << 14) // TBW = 1
            | ((PixelFormat::Psmt8 as u64) << 20)
            | (3u64 << 26) // TW = 8
            | (3u64 << 30) // TH = 8
            | (1u64 << 34) // TCC = RGBA
            | (1u64 << 35) // TFX = DECAL
            | (u64::from(cbp_blocks) << 37);
        live.write_internal_reg(gs_reg::TEX0_1, base_tex0 | (2u64 << 61));
        live.write_internal_reg(gs_reg::TEX0_1, base_tex0); // CLD = 0

        // Configure framebuffer, scissor, fog color, and update active fog via XYZF3 (then reset PRIM).
        live.write_internal_reg(gs_reg::PRMODECONT, 1);
        live.write_internal_reg(gs_reg::FRAME_1, 1u64 << 16); // FBP=0, FBW=1, PSMCT32
        live.write_internal_reg(gs_reg::SCISSOR_1, (7u64 << 16) | (7u64 << 48));
        live.write_internal_reg(gs_reg::TEST_1, 0x0003_0000);
        live.write_internal_reg(gs_reg::FOGCOL, 0x00AA_BBCC);
        live.write_internal_reg(gs_reg::PRIM, 6); // Sprite
        live.write_internal_reg(gs_reg::XYZF3, 0x42u64 << 56);
        assert!(!live.is_vertex_queue_empty());
        assert_eq!(live.vertex_queue_len(), 1);
        // Writing PRIM clears the vertex queue.
        live.write_internal_reg(gs_reg::PRIM, 6 | (1 << 4) | (1 << 5) | (1 << 8)); // Sprite + TME + FGE + FST
        assert!(live.is_vertex_queue_empty());

        // Set privileged display registers.
        live.write_privileged_display(0x0000, 0x0002); // PMODE EN2=1
        live.write_privileged_display(0x00E0, 0x0011_2233); // BGCOLOR

        let snap = live.snapshot_state();
        let mut restored = GsState::new();
        assert!(restored.restore_snapshot(&snap));
        assert_eq!(restored.regs.fog.f(), 0x42);

        // Draw an identical textured + fogged sprite on both live and restored WITHOUT rewriting TEX0_1.
        for gs in [&mut live, &mut restored] {
            gs.write_internal_reg(gs_reg::UV, 0);
            gs.write_internal_reg(gs_reg::XYZ2, 0);
            gs.write_internal_reg(gs_reg::UV, (8u64 << 4) | ((8u64 << 4) << 16));
            gs.write_internal_reg(gs_reg::XYZ2, (8u64 << 4) | ((8u64 << 4) << 16));
        }

        let live_rgba =
            readout_sw_surface_rgba8(&live, 0, 1, PixelFormat::Psmct32, 8, 8).expect("live");
        let rest_rgba =
            readout_sw_surface_rgba8(&restored, 0, 1, PixelFormat::Psmct32, 8, 8).expect("rest");
        assert_eq!(
            live_rgba, rest_rgba,
            "restored snapshot must render bit-identical CLUT-textured + fogged pixels with CLD=0"
        );
        // Ensure pixels are non-trivial (CLUT actually hydrated rather than zeroed).
        assert!(
            rest_rgba.iter().any(|&b| b != 0 && b != 0x80),
            "hydrated CLUT sprite must produce non-zero color pixels"
        );
    }
}

//! Headless Vulkan 1.1 (`ash`) hardware GS backend (Phase 4 Steps 1 & 2: core geometry +
//! epoch-tagged `8 KiB` page `GsTextureCache` & full texturing/CLUT/bilinear/mipmapping).
//!
//! All `unsafe` Vulkan FFI calls in `ps2-gs` are strictly confined inside `crates/ps2-gs/src/vulkan/`.

pub mod caps;
mod context;
mod pipeline;
pub mod shaders;
mod target;
pub mod tex_cache;

use ash::vk;
use gpu_allocator::MemoryLocation;
use ps2_common::Reg128;
use rustc_hash::FxHashMap;
use thiserror::Error;

use crate::backend::readout_vram_surface_rgba8;
use crate::geometry::{GsGeometryAssembler, MAX_RENDER_TARGET_DIM};
use crate::pcrtc::{self, PcrtFrame, VsyncField};
use crate::raster::{expand_rgb5551_to_rgba32, pack_rgba32_to_rgb5551};
use crate::regs::{gs_reg, GsRegs};
use crate::texture::{mip_level_info, ClutCache};
use crate::transfer::{TransferMode, TransferState};
use crate::vram::{compute_page_mask, GsVram, PageMask, PixelFormat, BLOCKS_PER_PAGE, VRAM_PAGES};

pub use caps::VulkanCaps;
use context::VulkanContext;
use pipeline::{GsPushConstants, PipelineCache};
use target::{cmd_image_barrier, color_subresource_layers, ColorTarget, DepthTarget, GpuBuffer};
use tex_cache::{
    compute_clut_page_mask, encode_texa_key, ResolvedPalette, MAX_MIP_LEVELS,
    MAX_STAGING_UPLOAD_BYTES,
};
pub use tex_cache::{GsTextureCache, TexCacheKey, TexCacheStats, VramPageTable};

/// Explicit upper bound on cached color/depth offscreen targets.
const MAX_OFFSCREEN_TARGETS: usize = 64;

/// Errors produced by the Vulkan 1.1 hardware GS backend.
#[derive(Debug, Error)]
pub enum VulkanGsError {
    #[error("failed to load Vulkan runtime library: {0}")]
    Loader(String),
    #[error("Vulkan loader API version 0x{0:08X} is older than required Vulkan 1.1")]
    UnsupportedVulkanVersion(u32),
    #[error("no Vulkan 1.1 graphics physical device available")]
    NoSuitableDevice,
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
    page_table: VramPageTable,
    regs: GsRegs,
    clut: ClutCache,
    assembler: GsGeometryAssembler,
    color_targets: FxHashMap<u32, ColorTarget>,
    depth_targets: FxHashMap<u32, DepthTarget>,
    framebuffers: FxHashMap<(u64, u64, u32, u32), vk::Framebuffer>,
    vertex_buf: Option<GpuBuffer>,
    readback_buf: Option<GpuBuffer>,
    rt_upload_buf: Option<GpuBuffer>,
    /// Authoritative CPU-side 4 MiB swizzled eDRAM mirror kept coherent via `page_table`.
    edram: GsVram,
    transfer: TransferState,
    /// Coarse `HOST_TO_LOCAL` (`TRXDIR=0`) dirty region finalized on completion or next use.
    pending_host_to_local: Option<(PageMask, PixelFormat)>,
    batch_read_pages: PageMask,
    batch_write_pages: PageMask,
    batch_id: u64,
    texflush_count: u64,
}

// Compile-time guarantee that `VulkanGsBackend` can move into Thread 3 (`MTGS`).
const _: fn() = || {
    fn assert_send<T: Send>() {}
    assert_send::<VulkanGsBackend>();
};

impl VulkanGsBackend {
    /// Initialize a headless Vulkan 1.1 context, probe GPU capabilities, compile shaders, and
    /// initialize the bounded LRU texture cache.
    pub fn new() -> Result<Self, VulkanGsError> {
        let mut ctx = VulkanContext::new()?;
        let pipelines = PipelineCache::new(&ctx.device)?;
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
            page_table: VramPageTable::new(),
            regs: GsRegs::new(),
            clut: ClutCache::new(),
            assembler: GsGeometryAssembler::new(),
            color_targets: FxHashMap::default(),
            depth_targets: FxHashMap::default(),
            framebuffers: FxHashMap::default(),
            vertex_buf: None,
            readback_buf: None,
            rt_upload_buf: None,
            edram: GsVram::new(),
            transfer: TransferState::new(),
            pending_host_to_local: None,
            batch_read_pages: PageMask::EMPTY,
            batch_write_pages: PageMask::EMPTY,
            batch_id: 1,
            texflush_count: 0,
        })
    }

    #[inline]
    pub fn caps(&self) -> &VulkanCaps {
        &self.ctx.caps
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
        self.assembler.reset();
        self.edram.clear();
        self.transfer.reset();
        self.page_table.reset();
        self.pending_host_to_local = None;
        self.batch_read_pages = PageMask::EMPTY;
        self.batch_write_pages = PageMask::EMPTY;
        self.batch_id = 1;
        self.texflush_count = 0;
        self.tex_cache.reset(&mut self.ctx);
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
        let _ = self.flush();
        pcrtc::readout_frame(&self.regs.priv_display, &self.edram, field)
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
        if self.clut.will_reload(tex0) {
            let clut_mask = compute_clut_page_mask(tex0, self.regs.texclut);
            if clut_mask.intersects(self.batch_write_pages) {
                let _ = self.flush();
            }
            if clut_mask.intersects(self.page_table.gpu_dirty_mask()) {
                let _ = self.resolve_gpu_dirty_pages_to_edram(clut_mask);
            }
        }
        self.clut.sync_clut(tex0, self.regs.texclut, &self.edram);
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
                    let _ = self.flush();
                }
                if dst_mask.intersects(self.page_table.gpu_dirty_mask()) {
                    let _ = self.resolve_gpu_dirty_pages_to_edram(dst_mask);
                }
                self.transfer
                    .start_trxdir(&self.regs, &mut self.edram, trxdir);
                if self.transfer.mode() == TransferMode::HostToLocal {
                    self.pending_host_to_local = Some((dst_mask, dst_fmt));
                }
            }
            1 => {
                // LOCAL_TO_HOST: flush + resolve GPU-dirty source pages to `edram` before readback.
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
                        let _ = self.flush();
                    }
                    if src_mask.intersects(self.page_table.gpu_dirty_mask()) {
                        let _ = self.resolve_gpu_dirty_pages_to_edram(src_mask);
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
                            let _ = self.flush();
                        }
                        if both.intersects(self.page_table.gpu_dirty_mask()) {
                            let _ = self.resolve_gpu_dirty_pages_to_edram(both);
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
            if self
                .assembler
                .vertex_kick_with_tex(&self.regs, xyz_raw, has_fog, drawing_kick, 0)
            {
                let _ = self.flush();
            }
            return;
        }

        self.finalize_pending_host_to_local();

        let eff_prim = self.regs.effective_prim();
        let ctxt = eff_prim.ctxt();
        let tex_binding_id = if eff_prim.tme() {
            match self.prepare_texture_chain_for_context(ctxt) {
                Ok(id) => id,
                Err(err) => {
                    tracing::error!(error = %err, "Failed to prepare Vulkan texture chain");
                    0
                }
            }
        } else {
            0
        };

        let prev_draws_len = self.assembler.draws().len();
        let prev_last_bbox = self.assembler.draws().last().map(|d| d.bbox);
        let should_flush = self.assembler.vertex_kick_with_tex(
            &self.regs,
            xyz_raw,
            has_fog,
            drawing_kick,
            tex_binding_id,
        );

        // Determine the exact pixel bounding box just emitted (if non-degenerate & inside scissor)
        // to handle CPU-dirty -> RT upload and incompatible format switches accurately.
        let emitted = self.assembler.draws().last().copied().filter(|d| {
            self.assembler.draws().len() > prev_draws_len || Some(d.bbox) != prev_last_bbox
        });
        if let Some(draw) = emitted {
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
            // If an existing ColorTarget on this FBP has a different bit depth (e.g. 32 <-> 16),
            // or if CPU-dirty pages overlap `rt_mask`, synchronize cleanly before this draw executes!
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
            self.batch_write_pages.union_assign(rt_mask);
        }

        if should_flush {
            let _ = self.flush();
        }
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
                    self.resolve_color_target_to_edram(fbp)?;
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
        self.page_table.mark_cpu_synced_to_rt(dirty_to_upload);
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

        self.ensure_rt_upload_buffer(staging_bytes.len() as u64)?;
        if let Some(ref mut buf) = self.rt_upload_buf {
            buf.write_bytes(&staging_bytes)?;
        }
        let src_buf = self
            .rt_upload_buf
            .as_ref()
            .ok_or_else(|| VulkanGsError::Allocation("rt upload buffer missing".to_owned()))?
            .buffer;
        let target = &self.color_targets[&fbp];
        self.ctx.submit_and_wait(|device, cmd| {
            for &(offset, x, y, w, h) in &rects {
                target.cmd_upload_rect_from_buffer(device, cmd, src_buf, offset, x, y, w, h);
            }
            Ok(())
        })?;
        Ok(())
    }

    /// Resolve every mip level `0..=active_mxl` for `ctxt` into the Source Pool and return the
    /// batch binding index for `GsGeometryAssembler::vertex_kick_with_tex`.
    fn prepare_texture_chain_for_context(&mut self, ctxt: usize) -> Result<u32, VulkanGsError> {
        let ctx_regs = self.regs.ctx[ctxt];
        let tex0 = ctx_regs.tex0;
        let tex1 = ctx_regs.tex1;
        let texa = self.regs.texa;
        let Some(tex_fmt) = PixelFormat::from_raw(tex0.psm_raw()) else {
            let dummy = self.tex_cache.dummy_view();
            return Ok(self
                .tex_cache
                .register_batch_binding([dummy; MAX_MIP_LEVELS]));
        };

        let active_mxl = if (2..=5).contains(&tex1.mmin()) {
            tex1.mxl().min(6)
        } else {
            0
        };

        // Compute total mip page footprint and worst-case staging bytes across `0..=active_mxl`.
        let mut union_tex_mask = PageMask::EMPTY;
        let mut worst_case_upload_bytes = 0usize;
        let mut level_masks = [PageMask::EMPTY; MAX_MIP_LEVELS];
        for lvl in 0..=active_mxl {
            let mip = mip_level_info(&ctx_regs, lvl);
            let m = compute_page_mask(mip.tbp, mip.tbw, tex_fmt, 0, 0, mip.width, mip.height);
            level_masks[usize::from(lvl)] = m;
            union_tex_mask.union_assign(m);
            worst_case_upload_bytes = worst_case_upload_bytes
                .saturating_add((mip.width as usize) * (mip.height as usize) * 4);
        }

        // Flush pending batch if:
        // (1) Tex-in-RT mid-batch hazard (`union_tex_mask` overlaps `batch_write_pages`), OR
        // (2) Pending staging buffer would exceed `MAX_STAGING_UPLOAD_BYTES`.
        if union_tex_mask.intersects(self.batch_write_pages)
            || self
                .tex_cache
                .pending_upload_bytes_len()
                .saturating_add(worst_case_upload_bytes)
                > MAX_STAGING_UPLOAD_BYTES
        {
            self.flush()?;
        }

        // Snapshot active CLUT once for paletted formats (shared across all mip levels).
        let palette = match tex_fmt {
            PixelFormat::Psmt8 | PixelFormat::Psmt8h => {
                Some(ResolvedPalette::from_clut(tex0, texa, &self.clut, false))
            }
            PixelFormat::Psmt4 | PixelFormat::Psmt4hl | PixelFormat::Psmt4hh => {
                Some(ResolvedPalette::from_clut(tex0, texa, &self.clut, true))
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
            if level_mask.intersects(self.page_table.gpu_dirty_mask()) {
                // Guardrail #1: zero-readback `vkCmdCopyImage` Tex-in-RT fast path is STRICTLY
                // restricted to aligned `PSMCT32 -> PSMCT32` targets so `PSMCT24` never leaks
                // stale upper-byte `8H`/`4HL`/`4HH` alpha bits!
                let fast_src_image =
                    if tex_fmt == PixelFormat::Psmct32 && (mip.tbp & (BLOCKS_PER_PAGE - 1)) == 0 {
                        let fbp = mip.tbp / BLOCKS_PER_PAGE;
                        self.color_targets.get(&fbp).and_then(|t| {
                            if t.fb_psm == PixelFormat::Psmct32
                                && t.fbw == mip.tbw
                                && t.width >= mip.width
                                && t.height >= mip.height
                                && self.page_table.all_pages_gpu_owned_by(level_mask, fbp)
                            {
                                Some(t.image)
                            } else {
                                None
                            }
                        })
                    } else {
                        None
                    };

                if let Some(src_rt_image) = fast_src_image {
                    let digest = self.page_table.epoch_digest(level_mask);
                    views[usize::from(lvl)] = self.tex_cache.prepare_from_rt_copy(
                        &mut self.ctx,
                        src_rt_image,
                        key,
                        level_mask,
                        digest,
                        self.batch_id,
                    )?;
                    used_fast_rt_copy = true;
                } else {
                    // Cross-format (`PSMCT24`, `PSMCT16`, `PSMT8H`/`4HL`/`4HH`), sub-page, or
                    // partially-CPU-dirty Tex-in-RT: resolve owning GPU targets back into `edram`.
                    self.resolve_gpu_dirty_pages_to_edram(level_mask)?;
                }
            }

            if !used_fast_rt_copy {
                let digest = self.page_table.epoch_digest(level_mask);
                views[usize::from(lvl)] = self.tex_cache.prepare_from_edram(
                    &mut self.ctx,
                    &self.edram,
                    key,
                    level_mask,
                    digest,
                    texa,
                    palette.as_ref(),
                    self.batch_id,
                )?;
            }
        }

        self.batch_read_pages.union_assign(union_tex_mask);
        Ok(self.tex_cache.register_batch_binding(views))
    }

    /// Resolve every GPU-dirty `ColorTarget` owning pages inside `mask` back into `self.edram`.
    fn resolve_gpu_dirty_pages_to_edram(&mut self, mask: PageMask) -> Result<(), VulkanGsError> {
        let (owners, len) = self.page_table.gpu_dirty_owners(mask);
        for &owner in &owners[..len] {
            self.resolve_color_target_to_edram(u32::from(owner))?;
        }
        Ok(())
    }

    /// Read back a GPU-dirty `ColorTarget(fbp)` and swizzle ONLY its `dirty_pages` tiles back
    /// into `self.edram`, preserving untouched sibling pages (e.g. textures sharing page 1 in `14`).
    fn resolve_color_target_to_edram(&mut self, fbp: u32) -> Result<(), VulkanGsError> {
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

        let staging_bytes = u64::from(width) * u64::from(height) * 4;
        self.ensure_readback_buffer(staging_bytes)?;
        let dst_buf = self
            .readback_buf
            .as_ref()
            .ok_or_else(|| VulkanGsError::Allocation("readback buffer missing".to_owned()))?
            .buffer;

        self.ctx.submit_and_wait(|device, cmd| {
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
        if let Some(t) = self.color_targets.get_mut(&fbp) {
            t.dirty_pages = PageMask::EMPTY;
            t.has_32bit_alpha = false;
        }
        Ok(())
    }

    /// Submit all batched texture uploads, Tex-in-RT copies, and geometry/textured draws to Vulkan.
    pub fn flush(&mut self) -> Result<(), VulkanGsError> {
        if self.assembler.is_batch_empty() && !self.tex_cache.has_pending_transfers() {
            return Ok(());
        }

        // 1. Upload coalesced vertices and texture staging bytes into host-visible buffers.
        if !self.assembler.vertices().is_empty() {
            let vbytes_len = core::mem::size_of_val(self.assembler.vertices()) as u64;
            self.ensure_vertex_buffer(vbytes_len)?;
            let vbytes: &[u8] = bytemuck::cast_slice(self.assembler.vertices());
            if let Some(ref mut vb) = self.vertex_buf {
                vb.write_bytes(vbytes)?;
            }
        }
        self.tex_cache.upload_staging_buffer(&mut self.ctx)?;

        // 2. Pre-warm color/depth targets, framebuffers, pipelines, and deduplicated descriptor sets.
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
            self.ensure_depth_target(draw.target.zbp, unified_w, unified_h)?;
            self.ensure_framebuffer(draw.target.fbp, draw.target.zbp)?;
            self.pipelines
                .get_or_create(&self.ctx.device, draw.pipeline)?;
        }

        self.tex_cache
            .build_batch_descriptor_sets(&self.ctx.device, self.pipelines.tex_desc_set_layout)?;

        let vb_handle = self.vertex_buf.as_ref().map(|vb| vb.buffer);

        // 3. Record pre-pass texture uploads/copies + grouped render passes in ONE command buffer.
        let draws = self.assembler.draws();
        let render_pass = self.pipelines.render_pass;
        let pipeline_layout = self.pipelines.pipeline_layout;
        let color_targets = &self.color_targets;
        let depth_targets = &self.depth_targets;
        let framebuffers = &self.framebuffers;
        let pipelines = &mut self.pipelines;
        let tex_cache = &self.tex_cache;

        self.ctx.submit_and_wait(|device, cmd| {
            // Phase A: staging texture uploads + zero-readback PSMCT32 Tex-in-RT GPU copies.
            tex_cache.record_pending_transfers(device, cmd);

            // Phase B: grouped render passes per contiguous `(fbp, zbp)` run.
            if let Some(vb) = vb_handle {
                let mut idx = 0usize;
                while idx < draws.len() {
                    let fbp = draws[idx].target.fbp;
                    let zbp = draws[idx].target.zbp;
                    let color = &color_targets[&fbp];
                    let depth = &depth_targets[&zbp];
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

                    // SAFETY: `cmd` is recording; `render_pass`, `fb`, and `vb` are live and
                    // synchronized by `submit_and_wait`.
                    unsafe {
                        device.cmd_begin_render_pass(cmd, &rp_begin, vk::SubpassContents::INLINE);
                        device.cmd_set_viewport(cmd, 0, &[viewport]);
                        device.cmd_bind_vertex_buffers(cmd, 0, &[vb], &[0]);
                    }

                    let mut active_pipe = None;
                    let mut active_desc: Option<vk::DescriptorSet> = None;
                    let mut last_pc: Option<[u8; core::mem::size_of::<GsPushConstants>()]> = None;

                    while idx < draws.len()
                        && draws[idx].target.fbp == fbp
                        && draws[idx].target.zbp == zbp
                    {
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

                        if let Some(tex) = draw.tex_state {
                            if let Some(desc_set) =
                                tex_cache.batch_descriptor_set(tex.tex_binding_id)
                            {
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
                            let pc = GsPushConstants::textured(rt_w, rt_h, tex);
                            let bytes: [u8; core::mem::size_of::<GsPushConstants>()] =
                                *bytemuck::bytes_of(&pc)
                                    .as_chunks::<48>()
                                    .0
                                    .first()
                                    .unwrap_or(&[0u8; 48]);
                            if last_pc != Some(bytes) {
                                // SAFETY: `pipeline_layout` declares 48-byte `VERTEX|FRAGMENT` push constants.
                                unsafe {
                                    device.cmd_push_constants(
                                        cmd,
                                        pipeline_layout,
                                        vk::ShaderStageFlags::VERTEX
                                            | vk::ShaderStageFlags::FRAGMENT,
                                        0,
                                        &bytes,
                                    );
                                }
                                last_pc = Some(bytes);
                            }
                        } else {
                            let pc = GsPushConstants::non_textured(rt_w, rt_h);
                            let bytes: [u8; core::mem::size_of::<GsPushConstants>()] =
                                *bytemuck::bytes_of(&pc)
                                    .as_chunks::<48>()
                                    .0
                                    .first()
                                    .unwrap_or(&[0u8; 48]);
                            if last_pc != Some(bytes) {
                                // SAFETY: `pipeline_layout` declares 48-byte `VERTEX|FRAGMENT` push constants.
                                unsafe {
                                    device.cmd_push_constants(
                                        cmd,
                                        pipeline_layout,
                                        vk::ShaderStageFlags::VERTEX
                                            | vk::ShaderStageFlags::FRAGMENT,
                                        0,
                                        &bytes,
                                    );
                                }
                                last_pc = Some(bytes);
                            }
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
                                // SAFETY: `scissor` is within `rt_w x rt_h` and vertex range fits `vb`.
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

                        idx += 1;
                    }

                    // SAFETY: Matches `cmd_begin_render_pass` above.
                    unsafe {
                        device.cmd_end_render_pass(cmd);
                    }
                }
            }
            Ok(())
        })?;

        // 4. Mark rendered target page footprints GPU-dirty in `page_table` and on each `ColorTarget`.
        for draw in self.assembler.draws() {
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
            self.page_table
                .mark_gpu_color_written(rt_mask, draw.target.fbp, draw.target.fb_psm);
            if let Some(target) = self.color_targets.get_mut(&draw.target.fbp) {
                target.fbw = draw.target.fbw;
                target.fb_psm = draw.target.fb_psm;
                target.dirty_pages.union_assign(rt_mask);
                if matches!(
                    draw.target.fb_psm,
                    PixelFormat::Psmct32 | PixelFormat::Psmz32
                ) && (draw.pipeline.color_write_mask & 0x8) != 0
                {
                    target.has_32bit_alpha = true;
                }
            }
        }

        // 5. Clear batch state and destroy any evicted textures now that the GPU is idle.
        self.assembler.clear_batch();
        self.tex_cache.finish_batch(&mut self.ctx);
        self.batch_read_pages = PageMask::EMPTY;
        self.batch_write_pages = PageMask::EMPTY;
        self.batch_id = self.batch_id.wrapping_add(1).max(1);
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
        self.flush()?;

        let total_bytes = (width as usize)
            .saturating_mul(height as usize)
            .saturating_mul(4);
        if total_bytes == 0 {
            return Ok(Vec::new());
        }

        let surf_mask = compute_page_mask(bp_blocks, bw, format, 0, 0, width, height);

        // Case 1: Pure eDRAM (zero GPU-dirty pages, e.g. `01`..`03` transfer fixtures).
        if !surf_mask.intersects(self.page_table.gpu_dirty_mask()) {
            return readout_vram_surface_rgba8(&self.edram, bp_blocks, bw, format, width, height)
                .map_err(|_| VulkanGsError::UnsupportedFormat(format));
        }

        // Case 2: Fast direct ColorTarget readout when aligned 32/24-bit surface is wholly owned
        // by one ColorTarget with zero CPU-dirty sibling pages (e.g. `04`..`13`, `15`..`22`).
        let is_32_or_24 = matches!(
            format,
            PixelFormat::Psmct32 | PixelFormat::Psmct24 | PixelFormat::Psmz32 | PixelFormat::Psmz24
        );
        if is_32_or_24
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
        // `PSMCT16`/`PSMCT16S`, sub-page offset, or multi-target overlap: resolve GPU-dirty pages
        // selectively into `edram` and read through the exact reference swizzle decoder.
        self.resolve_gpu_dirty_pages_to_edram(surf_mask)?;
        readout_vram_surface_rgba8(&self.edram, bp_blocks, bw, format, width, height)
            .map_err(|_| VulkanGsError::UnsupportedFormat(format))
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
        let total_bytes = (width as usize)
            .saturating_mul(height as usize)
            .saturating_mul(4);
        let mut out = vec![0u8; total_bytes];
        let copy_w = width.min(src_w);
        let copy_h = height.min(src_h);
        if copy_w == 0 || copy_h == 0 {
            return Ok(out);
        }

        let staging_bytes = u64::from(copy_w) * u64::from(copy_h) * 4;
        self.ensure_readback_buffer(staging_bytes)?;
        let dst_buf = self
            .readback_buf
            .as_ref()
            .ok_or_else(|| VulkanGsError::Allocation("readback buffer missing".to_owned()))?
            .buffer;

        self.ctx.submit_and_wait(|device, cmd| {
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
                .image_offset(vk::Offset3D { x: 0, y: 0, z: 0 })
                .image_extent(vk::Extent3D {
                    width: copy_w,
                    height: copy_h,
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

    fn ensure_vertex_buffer(&mut self, required_bytes: u64) -> Result<(), VulkanGsError> {
        let needs_alloc = match &self.vertex_buf {
            Some(buf) => buf.size_bytes < required_bytes,
            None => true,
        };
        if !needs_alloc {
            return Ok(());
        }
        if let Some(mut old) = self.vertex_buf.take() {
            old.destroy(&mut self.ctx);
        }
        let alloc_size = required_bytes.max(64 * 1024).next_power_of_two();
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
        if let Some(mut old) = self.rt_upload_buf.take() {
            old.destroy(&mut self.ctx);
        }
        let alloc_size = required_bytes.max(64 * 1024).next_power_of_two();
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
        let (new_w, new_h) = if let Some(existing) = self.color_targets.get(&fbp) {
            (existing.width.max(min_w), existing.height.max(min_h))
        } else {
            debug_assert!(self.color_targets.len() < MAX_OFFSCREEN_TARGETS);
            (min_w, min_h)
        };
        let mut new_target = ColorTarget::new(&mut self.ctx, new_w, new_h, fbw, fb_psm)?;
        if let Some(mut old) = self.color_targets.remove(&fbp) {
            old.copy_into(&self.ctx, &new_target)?;
            new_target.fbw = old.fbw;
            new_target.fb_psm = old.fb_psm;
            new_target.has_32bit_alpha = old.has_32bit_alpha;
            new_target.dirty_pages = old.dirty_pages;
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
    ) -> Result<(), VulkanGsError> {
        if let Some(existing) = self.depth_targets.get(&zbp) {
            if existing.width >= min_w && existing.height >= min_h {
                return Ok(());
            }
        }
        let (new_w, new_h) = if let Some(existing) = self.depth_targets.get(&zbp) {
            (existing.width.max(min_w), existing.height.max(min_h))
        } else {
            debug_assert!(self.depth_targets.len() < MAX_OFFSCREEN_TARGETS);
            (min_w, min_h)
        };
        let new_target = DepthTarget::new(&mut self.ctx, new_w, new_h)?;
        if let Some(mut old) = self.depth_targets.remove(&zbp) {
            old.copy_into(&self.ctx, &new_target)?;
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
        // SAFETY: Ensure GPU is idle and all device resources / allocations are freed before
        // `VulkanContext::drop` destroys `gpu-allocator` and `vk::Device`.
        unsafe {
            let _ = self.ctx.device.device_wait_idle();
        }
        self.destroy_all_targets();
        self.tex_cache.destroy(&mut self.ctx);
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

#[cfg(test)]
mod tests {
    use crate::backend::GsBackend;
    use crate::packet::execute_gsp_script_backend;
    use crate::regs::gs_reg;
    use crate::vram::PixelFormat;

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
            assert_eq!(
                v.tex_cache_stats().rt_fast_copies,
                0,
                "PSMCT24 Tex-in-RT must NOT use zero-readback PSMCT32 fast GPU copy"
            );
        }
    }
}

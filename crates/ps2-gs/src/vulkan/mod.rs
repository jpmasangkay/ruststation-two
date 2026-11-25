//! Headless Vulkan 1.1 (`ash`) hardware GS backend (Phase 4 Step 1: core geometry pipeline).
//!
//! All `unsafe` Vulkan FFI calls in `ps2-gs` are strictly confined inside `crates/ps2-gs/src/vulkan/`.

pub mod caps;
mod context;
mod pipeline;
pub mod shaders;
mod target;

use ash::vk;
use gpu_allocator::MemoryLocation;
use ps2_common::Reg128;
use rustc_hash::FxHashMap;
use thiserror::Error;

use crate::geometry::{GsGeometryAssembler, MAX_RENDER_TARGET_DIM};
use crate::pcrtc::{self, PcrtFrame, VsyncField};
use crate::regs::{gs_reg, GsRegs};
use crate::transfer::TransferState;
use crate::vram::{GsVram, PixelFormat};

pub use caps::VulkanCaps;
use context::VulkanContext;
use pipeline::{GeomPushConstants, PipelineCache};
use target::{cmd_image_barrier, color_subresource_layers, ColorTarget, DepthTarget, GpuBuffer};

/// Explicit upper bound on cached color/depth offscreen targets in Phase 4 Step 1.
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
    regs: GsRegs,
    assembler: GsGeometryAssembler,
    color_targets: FxHashMap<u32, ColorTarget>,
    depth_targets: FxHashMap<u32, DepthTarget>,
    framebuffers: FxHashMap<(u64, u64, u32, u32), vk::Framebuffer>,
    vertex_buf: Option<GpuBuffer>,
    readback_buf: Option<GpuBuffer>,
    /// CPU-side shadow VRAM + transfer state for `TRXDIR`/`HWREG` coherence prior to Step 2's
    /// 8 KiB page-granular texture cache.
    transfer_vram: GsVram,
    transfer: TransferState,
}

// Compile-time guarantee that `VulkanGsBackend` can move into Thread 3 (`MTGS`).
const _: fn() = || {
    fn assert_send<T: Send>() {}
    assert_send::<VulkanGsBackend>();
};

impl VulkanGsBackend {
    /// Initialize a headless Vulkan 1.1 context, probe GPU capabilities, and compile core shaders.
    pub fn new() -> Result<Self, VulkanGsError> {
        let ctx = VulkanContext::new()?;
        let pipelines = PipelineCache::new(&ctx.device)?;
        Ok(Self {
            ctx,
            pipelines,
            regs: GsRegs::new(),
            assembler: GsGeometryAssembler::new(),
            color_targets: FxHashMap::default(),
            depth_targets: FxHashMap::default(),
            framebuffers: FxHashMap::default(),
            vertex_buf: None,
            readback_buf: None,
            transfer_vram: GsVram::new(),
            transfer: TransferState::new(),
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
    pub fn is_pcrtc_active(&self) -> bool {
        pcrtc::is_active(&self.regs.priv_display)
    }

    /// Reset registers, queued geometry, and offscreen targets back to zero-initialized state.
    pub fn reset(&mut self) {
        self.regs = GsRegs::new();
        self.assembler.reset();
        self.transfer_vram.clear();
        self.transfer.reset();
        self.destroy_all_targets();
    }

    pub fn write_internal_reg(&mut self, reg: u8, data: u64) {
        self.regs.write_internal(reg, data);
        match reg {
            gs_reg::PRIM => {
                self.assembler.on_prim_write(self.regs.prim);
            }
            gs_reg::XYZF2 => {
                if self.assembler.vertex_kick(&self.regs, data, true, true) {
                    let _ = self.flush();
                }
            }
            gs_reg::XYZ2 => {
                if self.assembler.vertex_kick(&self.regs, data, false, true) {
                    let _ = self.flush();
                }
            }
            gs_reg::XYZF3 => {
                if self.assembler.vertex_kick(&self.regs, data, true, false) {
                    let _ = self.flush();
                }
            }
            gs_reg::XYZ3 => {
                if self.assembler.vertex_kick(&self.regs, data, false, false) {
                    let _ = self.flush();
                }
            }
            gs_reg::TRXDIR => {
                self.transfer
                    .start_trxdir(&self.regs, &mut self.transfer_vram, data as u8);
            }
            gs_reg::HWREG => {
                self.transfer.write_hwreg(&mut self.transfer_vram, data);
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
        self.transfer.read_local_to_host_qwc(&self.transfer_vram)
    }

    pub fn readout_pcrtc_frame(&mut self, field: VsyncField) -> Option<PcrtFrame> {
        let _ = self.flush();
        pcrtc::readout_frame(&self.regs.priv_display, &self.transfer_vram, field)
    }

    /// Submit all batched non-textured geometry draws to Vulkan and wait for completion.
    pub fn flush(&mut self) -> Result<(), VulkanGsError> {
        if self.assembler.is_batch_empty() {
            return Ok(());
        }

        // 1. Upload coalesced vertex slice to host-visible vertex buffer.
        let vbytes_len = core::mem::size_of_val(self.assembler.vertices()) as u64;
        self.ensure_vertex_buffer(vbytes_len)?;
        let vbytes: &[u8] = bytemuck::cast_slice(self.assembler.vertices());
        if let Some(ref mut vb) = self.vertex_buf {
            vb.write_bytes(vbytes)?;
        }

        // 2. Compute required `(width, height)` per `(fbp, zbp)` and pre-warm targets, framebuffers,
        //    and graphics pipelines before beginning command buffer recording.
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
            self.ensure_color_target(draw.target.fbp, unified_w, unified_h)?;
            self.ensure_depth_target(draw.target.zbp, unified_w, unified_h)?;
            self.ensure_framebuffer(draw.target.fbp, draw.target.zbp)?;
            self.pipelines
                .get_or_create(&self.ctx.device, draw.pipeline)?;
        }

        let vb_handle = self
            .vertex_buf
            .as_ref()
            .ok_or_else(|| VulkanGsError::Allocation("vertex buffer missing".to_owned()))?
            .buffer;

        // 3. Record grouped render passes (one render pass per contiguous `(fbp, zbp)` run).
        let draws = self.assembler.draws();
        let render_pass = self.pipelines.render_pass;
        let pipeline_layout = self.pipelines.pipeline_layout;
        let color_targets = &self.color_targets;
        let depth_targets = &self.depth_targets;
        let framebuffers = &self.framebuffers;
        let pipelines = &mut self.pipelines;

        self.ctx.submit_and_wait(|device, cmd| {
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
                let pc = GeomPushConstants {
                    rt_size: [rt_w as f32, rt_h as f32],
                    half_pixel_offset: 0.5,
                    _pad: 0.0,
                };

                // SAFETY: `cmd` is recording; `render_pass`, `fb`, `vb_handle`, and `pipeline_layout`
                // are live and synchronized by `submit_and_wait`.
                unsafe {
                    device.cmd_begin_render_pass(cmd, &rp_begin, vk::SubpassContents::INLINE);
                    device.cmd_set_viewport(cmd, 0, &[viewport]);
                    device.cmd_bind_vertex_buffers(cmd, 0, &[vb_handle], &[0]);
                    device.cmd_push_constants(
                        cmd,
                        pipeline_layout,
                        vk::ShaderStageFlags::VERTEX,
                        0,
                        bytemuck::bytes_of(&pc),
                    );
                }

                let mut active_pipe = None;
                while idx < draws.len()
                    && draws[idx].target.fbp == fbp
                    && draws[idx].target.zbp == zbp
                {
                    let draw = draws[idx];
                    if active_pipe != Some(draw.pipeline) {
                        let pipe = pipelines.get_or_create(device, draw.pipeline)?;
                        // SAFETY: `pipe` was created for `render_pass` and `pipeline_layout`.
                        unsafe {
                            device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, pipe);
                        }
                        active_pipe = Some(draw.pipeline);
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
                            // SAFETY: `scissor` is strictly within `rt_w x rt_h` and vertex range
                            // `[first_vertex .. first_vertex + vertex_count]` fits in `vb_handle`.
                            unsafe {
                                device.cmd_set_scissor(cmd, 0, &[scissor]);
                                device.cmd_draw(cmd, draw.vertex_count, 1, draw.first_vertex, 0);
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
            Ok(())
        })?;

        self.assembler.clear_batch();
        Ok(())
    }

    /// Read back an RGBA8 (`width * height * 4` bytes) rectangle from the offscreen Vulkan target
    /// matching `bp_blocks / 32`.
    pub fn readout_surface_rgba8(
        &mut self,
        bp_blocks: u32,
        _bw: u32,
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
        ) {
            return Err(VulkanGsError::UnsupportedFormat(format));
        }

        self.flush()?;

        let total_bytes = (width as usize)
            .saturating_mul(height as usize)
            .saturating_mul(4);
        let mut out = vec![0u8; total_bytes];
        if total_bytes == 0 {
            return Ok(out);
        }

        let fbp = bp_blocks / 32;
        let Some((src_image, src_w, src_h)) = self
            .color_targets
            .get(&fbp)
            .map(|t| (t.image, t.width, t.height))
        else {
            if matches!(format, PixelFormat::Psmct24 | PixelFormat::Psmz24) {
                for px in out.as_chunks_mut::<4>().0 {
                    px[3] = 0xFF;
                }
            }
            return Ok(out);
        };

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
            // SAFETY: `src_image` is in `TRANSFER_SRC_OPTIMAL` and `dst_buf` has `>= staging_bytes`.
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

    fn ensure_color_target(
        &mut self,
        fbp: u32,
        min_w: u32,
        min_h: u32,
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
        let new_target = ColorTarget::new(&mut self.ctx, new_w, new_h)?;
        if let Some(mut old) = self.color_targets.remove(&fbp) {
            old.copy_into(&self.ctx, &new_target)?;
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
        if let Some(mut vb) = self.vertex_buf.take() {
            vb.destroy(&mut self.ctx);
        }
        if let Some(mut rb) = self.readback_buf.take() {
            rb.destroy(&mut self.ctx);
        }
        self.pipelines.destroy(&self.ctx.device);
    }
}

#[cfg(test)]
mod tests {
    use crate::backend::GsBackend;
    use crate::packet::execute_gsp_script_backend;

    #[test]
    fn headless_vulkan_bootstrap_draws_subpixel_sprite_and_reads_back_exact_rgba() {
        let mut vk = match GsBackend::new_vulkan() {
            Ok(b) => b,
            Err(err) => {
                // Gracefully skip on GPU-less CI while still exercising compilation.
                eprintln!("skipping Vulkan GPU test (no Vulkan 1.1 device): {err}");
                return;
            }
        };

        // Test both integer sprite [4,4]..[12,12] and subpixel sprite [20.5,4.0]..[24.5,8.0]
        // (under IntegerCenter coverage, [20.5, 24.5) covers exact integer x in 21..=24).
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
            "Vulkan sprite + subpixel sprite must match SW GS bit-for-bit"
        );
    }
}

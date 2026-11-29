//! GPU Shader-Folded Channel Shuffle pre-detector, exact inverse-swizzle verification helpers,
//! and bounded `256×1` `R8G8B8A8_UNORM` GPU CLUT texture pool (`0` CPU readbacks).
//!
//! Matches `gs_shuffle.wgsl` and `crates/ps2-gs/src/vram.rs` (`BLOCK_32`, `BLOCK_16`, `COL_32`,
//! `COL_16`, `T8_WORD_TABLE`).

use ash::vk;
use gpu_allocator::vulkan::{Allocation, AllocationCreateDesc, AllocationScheme};
use gpu_allocator::MemoryLocation;
use rustc_hash::FxHashMap;

use crate::geometry::{ChannelShuffleMode, ShuffleDrawState};
use crate::regs::{PrimitiveType, Tex0Reg, Tex1Reg, TexAReg};
use crate::vram::{PageMask, PixelFormat, BLOCKS_PER_PAGE};

use super::context::VulkanContext;
use super::target::{
    cmd_image_barrier, color_subresource_layers, color_subresource_range, ColorTarget, GpuBuffer,
};
use super::tex_cache::{ResolvedPalette, VramPageTable};
use super::VulkanGsError;

/// Explicit cap on cached `256×1` RGBA8 GPU CLUT textures (`64 × 1 KiB = 64 KiB` max VRAM).
pub const MAX_CLUT_TEXTURES: usize = 64;

/// `BLOCK_T8` (`4 rows x 8 cols`) matching `vram.rs::BLOCK_32` and `gs_shuffle.wgsl`.
pub const BLOCK_T8: [u32; 32] = [
    0, 1, 4, 5, 16, 17, 20, 21, 2, 3, 6, 7, 18, 19, 22, 23, 8, 9, 12, 13, 24, 25, 28, 29, 10, 11,
    14, 15, 26, 27, 30, 31,
];

/// `BLOCK_16` (`8 rows x 4 cols`) matching `vram.rs::BLOCK_16` and `gs_shuffle.wgsl`.
pub const BLOCK_16: [u32; 32] = [
    0, 2, 8, 10, 1, 3, 9, 11, 4, 6, 12, 14, 5, 7, 13, 15, 16, 18, 24, 26, 17, 19, 25, 27, 20, 22,
    28, 30, 21, 23, 29, 31,
];

/// Inverse block map `block_id -> (blk32_y << 3) | blk32_x` matching `gs_shuffle.wgsl`.
pub const INV_BLOCK_32: [u32; 32] = [
    0, 1, 8, 9, 2, 3, 10, 11, 16, 17, 24, 25, 18, 19, 26, 27, 4, 5, 12, 13, 6, 7, 14, 15, 20, 21,
    28, 29, 22, 23, 30, 31,
];

/// Exact inverse swizzle from a `PSMT8` (`128×64` page) texel `(tu, tv)` to `(sx, sy, channel)`
/// in the underlying `PSMCT32` (`64×32` page) target — identical formula to `gs_shuffle.wgsl`.
#[inline]
pub const fn inverse_swizzle_psmt8_to_ct32(
    tu: u32,
    tv: u32,
    tex_tbw: u32,
    src_fbw: u32,
) -> (u32, u32, u32) {
    let bw_px_t8 = (if tex_tbw == 0 { 1 } else { tex_tbw }) * 64;
    let pages_per_row_t8 = if (bw_px_t8 >> 7) == 0 {
        1
    } else {
        bw_px_t8 >> 7
    };
    let pages_per_row_32 = if src_fbw == 0 { 1 } else { src_fbw };
    let page_idx = (tu >> 7) + (tv >> 6) * pages_per_row_t8;
    let src_page_x = page_idx % pages_per_row_32;
    let src_page_y = page_idx / pages_per_row_32;

    let lx = tu & 127;
    let ly = tv & 63;
    let block = BLOCK_T8[((ly >> 4) * 8 + (lx >> 4)) as usize];
    let inv = INV_BLOCK_32[block as usize];
    let blk32_x = inv & 7;
    let blk32_y = inv >> 3;

    let bx = lx & 15;
    let by = ly & 15;
    let col = by >> 2;
    let tbl = ((by >> 1) & 1) ^ (col & 1);
    let sx_in_blk = (bx & 7) ^ (tbl << 2);
    let sy_in_blk = (col << 1) | (by & 1);

    let sx = src_page_x * 64 + blk32_x * 8 + sx_in_blk;
    let sy = src_page_y * 32 + blk32_y * 8 + sy_in_blk;
    let channel = ((bx & 8) >> 2) | ((by & 2) >> 1);
    (sx, sy, channel)
}

/// Exact inverse swizzle from a `PSMCT16` (`64×64` page) texel `(tu, tv)` to `(sx, sy, is_hi16)`
/// in the underlying `PSMCT32` (`64×32` page) target — identical formula to `gs_shuffle.wgsl`.
#[inline]
pub const fn inverse_swizzle_ct16_to_ct32(
    tu: u32,
    tv: u32,
    tex_tbw: u32,
    src_fbw: u32,
) -> (u32, u32, bool) {
    let pages_per_row_16 = if tex_tbw == 0 { 1 } else { tex_tbw };
    let pages_per_row_32 = if src_fbw == 0 { 1 } else { src_fbw };
    let page_idx = (tu >> 6) + (tv >> 6) * pages_per_row_16;
    let src_page_x = page_idx % pages_per_row_32;
    let src_page_y = page_idx / pages_per_row_32;

    let lx = tu & 63;
    let ly = tv & 63;
    let block = BLOCK_16[((ly >> 3) * 4 + (lx >> 4)) as usize];
    let inv = INV_BLOCK_32[block as usize];
    let blk32_x = inv & 7;
    let blk32_y = inv >> 3;

    let bx = lx & 15;
    let by = ly & 7;
    let sx = src_page_x * 64 + blk32_x * 8 + (bx & 7);
    let sy = src_page_y * 32 + blk32_y * 8 + by;
    let is_hi16 = ((bx >> 3) & 1) != 0;
    (sx, sy, is_hi16)
}

/// Detect whether the active textured draw can execute as a zero-CPU-readback GPU Channel Shuffle.
///
/// Triggers when a `Sprite` samples a page-aligned, 100% GPU-dirty 32-bit `ColorTarget`
/// (`PSMCT32` or `PSMCT24`) aliased as `PSMT8H`, `PSMT8`, or `PSMCT16` without mipmapping.
#[allow(clippy::too_many_arguments)]
pub fn detect_channel_shuffle(
    prim_type: PrimitiveType,
    tex0: Tex0Reg,
    tex1: Tex1Reg,
    texa: TexAReg,
    tex_fmt: PixelFormat,
    level_mask: PageMask,
    dst_fbp: u32,
    page_table: &VramPageTable,
    color_targets: &FxHashMap<u32, ColorTarget>,
) -> Option<ShuffleDrawState> {
    if prim_type != PrimitiveType::Sprite {
        return None;
    }
    if tex1.mmin() > 1 {
        return None;
    }
    let mode = match tex_fmt {
        PixelFormat::Psmt8h => ChannelShuffleMode::Psmt8h,
        PixelFormat::Psmt8 => ChannelShuffleMode::Psmt8,
        PixelFormat::Psmct16 => ChannelShuffleMode::Psmct16,
        _ => return None,
    };
    if (tex0.tbp0() & (BLOCKS_PER_PAGE - 1)) != 0 {
        return None;
    }
    if !level_mask.intersects(page_table.gpu_dirty_mask())
        || page_table.intersects_conflicting_depth_gpu_dirty(level_mask, tex_fmt)
    {
        return None;
    }
    let src_fbp = tex0.tbp0() / BLOCKS_PER_PAGE;
    if !page_table.all_pages_gpu_owned_by(level_mask, src_fbp) {
        return None;
    }
    let src_target = color_targets.get(&src_fbp)?;
    if !matches!(
        src_target.fb_psm,
        PixelFormat::Psmct32 | PixelFormat::Psmct24
    ) {
        return None;
    }
    // `PSMT8H` reads bits 24..31; safe on `PSMCT32` and on `PSMCT24` whose `.a` preserves 8H.
    Some(ShuffleDrawState {
        mode,
        src_fbp,
        src_fbw: src_target.fbw,
        tex_tbw: tex0.tbw(),
        texa,
        self_sample: src_fbp == dst_fbp,
    })
}

struct CachedClutTex {
    image: vk::Image,
    view: vk::ImageView,
    allocation: Option<Allocation>,
    lru_tick: u64,
    pinned_phase: u64,
    pinned_submit: u64,
}

impl CachedClutTex {
    fn new(
        ctx: &mut VulkanContext,
        lru_tick: u64,
        pinned_phase: u64,
        pinned_submit: u64,
    ) -> Result<Self, VulkanGsError> {
        let image_info = vk::ImageCreateInfo::default()
            .image_type(vk::ImageType::TYPE_2D)
            .format(vk::Format::R8G8B8A8_UNORM)
            .extent(vk::Extent3D {
                width: 256,
                height: 1,
                depth: 1,
            })
            .mip_levels(1)
            .array_layers(1)
            .samples(vk::SampleCountFlags::TYPE_1)
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST)
            .sharing_mode(vk::SharingMode::EXCLUSIVE)
            .initial_layout(vk::ImageLayout::UNDEFINED);

        // SAFETY: `ctx.device` is valid and `256x1` RGBA8 is guaranteed supported in Vulkan 1.1.
        let image = unsafe { ctx.device.create_image(&image_info, None) }
            .map_err(|err| VulkanGsError::VkCall("vkCreateImage(clut)", err))?;
        // SAFETY: `image` was created by `ctx.device`.
        let reqs = unsafe { ctx.device.get_image_memory_requirements(image) };
        let alloc = ctx
            .allocator_mut()?
            .allocate(&AllocationCreateDesc {
                name: "ps2_gs_shuffle_clut",
                requirements: reqs,
                location: MemoryLocation::GpuOnly,
                linear: false,
                allocation_scheme: AllocationScheme::GpuAllocatorManaged,
            })
            .map_err(|err| {
                // SAFETY: Clean up `image` on allocation failure.
                unsafe { ctx.device.destroy_image(image, None) };
                VulkanGsError::Allocation(err.to_string())
            })?;
        // SAFETY: `alloc` satisfies `reqs` and remains alive until `destroy`.
        if let Err(err) = unsafe {
            ctx.device
                .bind_image_memory(image, alloc.memory(), alloc.offset())
        } {
            let _ = ctx.allocator_mut().and_then(|a| {
                a.free(alloc)
                    .map_err(|e| VulkanGsError::Allocation(e.to_string()))
            });
            // SAFETY: Clean up `image` on bind failure.
            unsafe { ctx.device.destroy_image(image, None) };
            return Err(VulkanGsError::VkCall("vkBindImageMemory(clut)", err));
        }

        let view_info = vk::ImageViewCreateInfo::default()
            .image(image)
            .view_type(vk::ImageViewType::TYPE_2D)
            .format(vk::Format::R8G8B8A8_UNORM)
            .subresource_range(color_subresource_range());
        // SAFETY: `image` is bound to valid device memory.
        let view = match unsafe { ctx.device.create_image_view(&view_info, None) } {
            Ok(v) => v,
            Err(err) => {
                let _ = ctx.allocator_mut().and_then(|a| {
                    a.free(alloc)
                        .map_err(|e| VulkanGsError::Allocation(e.to_string()))
                });
                // SAFETY: Clean up `image` on view creation failure.
                unsafe { ctx.device.destroy_image(image, None) };
                return Err(VulkanGsError::VkCall("vkCreateImageView(clut)", err));
            }
        };

        Ok(Self {
            image,
            view,
            allocation: Some(alloc),
            lru_tick,
            pinned_phase,
            pinned_submit,
        })
    }

    fn destroy(&mut self, ctx: &mut VulkanContext) {
        // SAFETY: GPU is idle before destroying CLUT view/image and freeing device memory.
        unsafe {
            ctx.device.destroy_image_view(self.view, None);
            ctx.device.destroy_image(self.image, None);
        }
        if let Some(alloc) = self.allocation.take() {
            if let Ok(allocator) = ctx.allocator_mut() {
                let _ = allocator.free(alloc);
            }
        }
    }
}

#[derive(Copy, Clone, Debug)]
struct PendingClutUpload {
    dst_image: vk::Image,
    staging_offset: u64,
}

/// Bounded LRU pool of `256×1` RGBA8 GPU CLUT images for `PSMT8`/`PSMT8H` Channel Shuffles.
pub struct ClutTexturePool {
    entries: FxHashMap<u64, CachedClutTex>,
    lru_clock: u64,
    staging_buf: Option<GpuBuffer>,
    staging_gpu_cursor: u64,
    pending_bytes: Vec<u8>,
    pending_uploads: Vec<PendingClutUpload>,
    phase_pinned_keys: Vec<u64>,
    deferred_destroys: Vec<CachedClutTex>,
}

impl ClutTexturePool {
    pub fn new() -> Self {
        Self {
            entries: FxHashMap::default(),
            lru_clock: 1,
            staging_buf: None,
            staging_gpu_cursor: 0,
            pending_bytes: Vec::with_capacity(8 * 1024),
            pending_uploads: Vec::with_capacity(8),
            phase_pinned_keys: Vec::with_capacity(8),
            deferred_destroys: Vec::new(),
        }
    }

    #[inline]
    pub fn has_pending_uploads(&self) -> bool {
        !self.pending_uploads.is_empty()
    }

    #[inline]
    pub fn pending_upload_bytes_len(&self) -> usize {
        self.pending_bytes.len()
    }

    #[inline]
    pub fn can_fit_staging(&self, bytes: u64) -> bool {
        self.staging_buf
            .as_ref()
            .is_none_or(|b| self.staging_gpu_cursor.saturating_add(bytes) <= b.size_bytes)
    }

    #[inline]
    pub fn deferred_destroy_count(&self) -> usize {
        self.deferred_destroys.len()
    }

    pub fn commit_phase_pins(&mut self, submit_epoch: u64) {
        for &k in &self.phase_pinned_keys {
            if let Some(entry) = self.entries.get_mut(&k) {
                entry.pinned_submit = submit_epoch;
            }
        }
    }

    /// Return (or allocate + stage upload for) a `256×1` GPU texture containing `palette`.
    pub fn prepare_clut(
        &mut self,
        ctx: &mut VulkanContext,
        palette: &ResolvedPalette,
        phase_id: u64,
        submit_epoch: u64,
    ) -> Result<vk::ImageView, VulkanGsError> {
        self.lru_clock = self.lru_clock.wrapping_add(1).max(1);
        let tick = self.lru_clock;

        if let Some(entry) = self.entries.get_mut(&palette.hash) {
            entry.lru_tick = tick;
            entry.pinned_phase = phase_id;
            entry.pinned_submit = submit_epoch;
            let view = entry.view;
            if self.phase_pinned_keys.last().copied() != Some(palette.hash) {
                self.phase_pinned_keys.push(palette.hash);
            }
            return Ok(view);
        }

        while self.entries.len() >= MAX_CLUT_TEXTURES {
            let victim = self
                .entries
                .iter()
                .filter(|(_, e)| e.pinned_phase != phase_id && e.pinned_submit != submit_epoch)
                .min_by_key(|(_, e)| e.lru_tick)
                .map(|(&k, _)| k);
            let Some(victim_key) = victim else {
                break;
            };
            if let Some(old) = self.entries.remove(&victim_key) {
                self.deferred_destroys.push(old);
            }
        }

        let tex = CachedClutTex::new(ctx, tick, phase_id, submit_epoch)?;
        let image = tex.image;
        let view = tex.view;
        self.entries.insert(palette.hash, tex);
        if self.phase_pinned_keys.last().copied() != Some(palette.hash) {
            self.phase_pinned_keys.push(palette.hash);
        }

        let offset = self.pending_bytes.len() as u64;
        self.pending_bytes.reserve(256 * 4);
        for px in &palette.entries {
            self.pending_bytes.extend_from_slice(px);
        }
        self.pending_uploads.push(PendingClutUpload {
            dst_image: image,
            staging_offset: offset,
        });
        Ok(view)
    }

    pub fn upload_staging_buffer(&mut self, ctx: &mut VulkanContext) -> Result<(), VulkanGsError> {
        if self.pending_bytes.is_empty() {
            return Ok(());
        }
        let req = self.pending_bytes.len() as u64;
        let base_offset = self.staging_gpu_cursor;
        let end_offset = base_offset.saturating_add(req);
        let needs_alloc = match &self.staging_buf {
            Some(b) => b.size_bytes < end_offset,
            None => true,
        };
        if needs_alloc {
            debug_assert!(
                self.staging_buf.is_none() || !ctx.is_cmd_open(),
                "cannot reallocate active CLUT staging buffer while command buffer is open"
            );
            if let Some(mut old) = self.staging_buf.take() {
                old.destroy(ctx);
            }
            let alloc_size = end_offset.max(64 * 1024).next_power_of_two();
            self.staging_buf = Some(GpuBuffer::new(
                ctx,
                "ps2_gs_clut_staging_buf",
                alloc_size,
                vk::BufferUsageFlags::TRANSFER_SRC,
                MemoryLocation::CpuToGpu,
            )?);
        }
        if let Some(ref mut buf) = self.staging_buf {
            buf.write_bytes_at(base_offset, &self.pending_bytes)?;
        }
        if base_offset > 0 {
            for up in &mut self.pending_uploads {
                up.staging_offset = up.staging_offset.saturating_add(base_offset);
            }
        }
        self.staging_gpu_cursor = (end_offset + 15) & !15;
        Ok(())
    }

    pub fn record_pending_uploads(&self, device: &ash::Device, cmd: vk::CommandBuffer) {
        let Some(ref staging) = self.staging_buf else {
            return;
        };
        for up in &self.pending_uploads {
            cmd_image_barrier(
                device,
                cmd,
                up.dst_image,
                vk::ImageAspectFlags::COLOR,
                vk::ImageLayout::UNDEFINED,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                vk::AccessFlags::empty(),
                vk::AccessFlags::TRANSFER_WRITE,
                vk::PipelineStageFlags::TOP_OF_PIPE,
                vk::PipelineStageFlags::TRANSFER,
            );
            let region = vk::BufferImageCopy::default()
                .buffer_offset(up.staging_offset)
                .buffer_row_length(256)
                .buffer_image_height(1)
                .image_subresource(color_subresource_layers())
                .image_offset(vk::Offset3D { x: 0, y: 0, z: 0 })
                .image_extent(vk::Extent3D {
                    width: 256,
                    height: 1,
                    depth: 1,
                });
            // SAFETY: `up.dst_image` is in `TRANSFER_DST_OPTIMAL` and `staging.buffer` holds 1024 B.
            unsafe {
                device.cmd_copy_buffer_to_image(
                    cmd,
                    staging.buffer,
                    up.dst_image,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    &[region],
                );
            }
            cmd_image_barrier(
                device,
                cmd,
                up.dst_image,
                vk::ImageAspectFlags::COLOR,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                vk::AccessFlags::TRANSFER_WRITE,
                vk::AccessFlags::SHADER_READ,
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::FRAGMENT_SHADER,
            );
        }
    }

    pub fn finish_phase(&mut self) {
        self.pending_bytes.clear();
        self.pending_uploads.clear();
        self.phase_pinned_keys.clear();
    }

    pub fn on_submit_completed(&mut self, ctx: &mut VulkanContext) {
        self.staging_gpu_cursor = 0;
        for mut old in self.deferred_destroys.drain(..) {
            old.destroy(ctx);
        }
    }

    pub fn reset(&mut self, ctx: &mut VulkanContext) {
        // SAFETY: Wait for GPU idle before destroying pooled CLUT textures.
        unsafe {
            let _ = ctx.device.device_wait_idle();
        }
        self.finish_phase();
        self.on_submit_completed(ctx);
        let keys: Vec<u64> = self.entries.keys().copied().collect();
        for k in keys {
            if let Some(mut tex) = self.entries.remove(&k) {
                tex.destroy(ctx);
            }
        }
        self.lru_clock = 1;
    }

    pub fn destroy(&mut self, ctx: &mut VulkanContext) {
        self.reset(ctx);
        if let Some(mut sb) = self.staging_buf.take() {
            sb.destroy(ctx);
        }
    }
}

impl Default for ClutTexturePool {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vram::GsVram;

    #[test]
    fn full_page_psmt8_and_psmct16_inverse_swizzles_are_100_percent_bijective_with_gs_vram() {
        // Guardrail #1: Prove `gs_shuffle.wgsl`'s exact `BLOCK_T8 -> INV_BLOCK_32` (`PSMT8`) and
        // `BLOCK_16 -> INV_BLOCK_32` (`PSMCT16`) inverse swizzles match `GsVram` across ALL 8,192
        // bytes of a full multi-page surface (2x2 pages = 32,768 bytes)!
        let mut vram = GsVram::new();
        // Fill 128x64 `PSMCT32` (2x2 pages, FBW=2) with unique deterministic bytes at every pixel.
        for sy in 0..64u32 {
            for sx in 0..128u32 {
                let r = (sx * 3 + sy * 7 + 1) & 0xFF;
                let g = (sx * 5 + sy * 11 + 37) & 0xFF;
                let b = (sx * 13 + sy * 17 + 73) & 0xFF;
                let a = (sx * 19 + sy * 23 + 129) & 0xFF;
                let word = r | (g << 8) | (b << 16) | (a << 24);
                vram.write_pixel_raw(PixelFormat::Psmct32, 0, 2, sx, sy, word);
            }
        }

        // 1. Verify ALL 8,192 bytes of page 0 AND multi-page `PSMT8` (256x128, TBW=4 => 2 pages/row).
        let mut seen_t8_bytes = vec![false; 8192];
        for tv in 0..128u32 {
            for tu in 0..256u32 {
                let expected = vram.read_pixel_raw(PixelFormat::Psmt8, 0, 4, tu, tv);
                let (sx, sy, ch) = inverse_swizzle_psmt8_to_ct32(tu, tv, 4, 2);
                let ct32 = vram.read_pixel_raw(PixelFormat::Psmct32, 0, 2, sx, sy);
                let got = (ct32 >> (ch * 8)) & 0xFF;
                assert_eq!(
                    got, expected,
                    "PSMT8 inverse swizzle mismatch at ({tu},{tv}) -> ({sx},{sy},ch={ch})"
                );
                if tu < 128 && tv < 64 {
                    let byte_idx = ((sy * 64 + sx) * 4 + ch) as usize;
                    assert!(!seen_t8_bytes[byte_idx], "duplicate byte {byte_idx}");
                    seen_t8_bytes[byte_idx] = true;
                }
            }
        }
        assert!(
            seen_t8_bytes.iter().all(|&b| b),
            "PSMT8 inverse swizzle missed bytes in full 8 KiB page"
        );

        // 2. Verify ALL 4,096 halfwords (8,192 bytes) of page 0 AND multi-page `PSMCT16` (128x128, TBW=2).
        let mut seen_16_hw = vec![false; 4096];
        for tv in 0..128u32 {
            for tu in 0..128u32 {
                let expected = vram.read_pixel_raw(PixelFormat::Psmct16, 0, 2, tu, tv);
                let (sx, sy, is_hi16) = inverse_swizzle_ct16_to_ct32(tu, tv, 2, 2);
                let ct32 = vram.read_pixel_raw(PixelFormat::Psmct32, 0, 2, sx, sy);
                let got = if is_hi16 {
                    (ct32 >> 16) & 0xFFFF
                } else {
                    ct32 & 0xFFFF
                };
                assert_eq!(
                    got, expected,
                    "PSMCT16 inverse swizzle mismatch at ({tu},{tv}) -> ({sx},{sy},hi={is_hi16})"
                );
                if tu < 64 && tv < 64 {
                    let hw_idx = ((sy * 64 + sx) * 2 + u32::from(is_hi16)) as usize;
                    assert!(!seen_16_hw[hw_idx], "duplicate halfword {hw_idx}");
                    seen_16_hw[hw_idx] = true;
                }
            }
        }
        assert!(
            seen_16_hw.iter().all(|&b| b),
            "PSMCT16 inverse swizzle missed halfwords in full 8 KiB page"
        );
    }
}

//! Offscreen Vulkan 1.1 color/depth render targets and host-visible vertex/readback buffers.
//!
//! Every newly allocated color target is explicitly zero-cleared to `(0, 0, 0, 0)` and every newly
//! allocated `D32_SFLOAT` depth target is explicitly cleared to `0.0`, matching zero-initialized
//! PS2 GS VRAM.

use ash::vk;
use gpu_allocator::vulkan::{Allocation, AllocationCreateDesc, AllocationScheme};
use gpu_allocator::MemoryLocation;

use crate::backend::VkSubmitReason;
use crate::vram::{PageMask, PixelFormat};

use super::context::VulkanContext;
use super::VulkanGsError;

/// Lazily allocated GPU-only snapshot mirror of a [`ColorTarget`] used by the Accurate
/// Destination-Feedback path (`DATE`, `C=Ad`, `PABE`, `COLCLAMP=0`, bitwise `FBMSK`, `PSMCT16`
/// blending) and self-sampling Channel Shuffles (`src_fbp == dst_fbp`).
pub struct FeedbackCopy {
    pub image: vk::Image,
    pub view: vk::ImageView,
    pub allocation: Option<Allocation>,
    pub width: u32,
    pub height: u32,
    pub initialized: bool,
}

impl FeedbackCopy {
    pub fn new(ctx: &mut VulkanContext, width: u32, height: u32) -> Result<Self, VulkanGsError> {
        debug_assert!(width > 0 && height > 0);
        let image_info = vk::ImageCreateInfo::default()
            .image_type(vk::ImageType::TYPE_2D)
            .format(vk::Format::R8G8B8A8_UNORM)
            .extent(vk::Extent3D {
                width,
                height,
                depth: 1,
            })
            .mip_levels(1)
            .array_layers(1)
            .samples(vk::SampleCountFlags::TYPE_1)
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST)
            .sharing_mode(vk::SharingMode::EXCLUSIVE)
            .initial_layout(vk::ImageLayout::UNDEFINED);

        // SAFETY: `ctx.device` is valid and `width/height > 0`.
        let image = unsafe { ctx.device.create_image(&image_info, None) }
            .map_err(|err| VulkanGsError::VkCall("vkCreateImage(feedback)", err))?;
        // SAFETY: `image` belongs to `ctx.device`.
        let reqs = unsafe { ctx.device.get_image_memory_requirements(image) };
        let alloc = ctx
            .allocator_mut()?
            .allocate(&AllocationCreateDesc {
                name: "ps2_gs_feedback_copy",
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
        // SAFETY: `alloc` satisfies `reqs` and remains owned until `destroy()`.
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
            return Err(VulkanGsError::VkCall("vkBindImageMemory(feedback)", err));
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
                // SAFETY: Clean up `image` on view failure.
                unsafe { ctx.device.destroy_image(image, None) };
                return Err(VulkanGsError::VkCall("vkCreateImageView(feedback)", err));
            }
        };
        Ok(Self {
            image,
            view,
            allocation: Some(alloc),
            width,
            height,
            initialized: false,
        })
    }

    pub fn destroy(&mut self, ctx: &mut VulkanContext) {
        // SAFETY: Caller guarantees GPU is idle before freeing feedback view/image/memory.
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

/// Offscreen `VK_FORMAT_R8G8B8A8_UNORM` color target corresponding to a PS2 GS `FBP`.
pub struct ColorTarget {
    pub image: vk::Image,
    pub view: vk::ImageView,
    pub allocation: Option<Allocation>,
    pub width: u32,
    pub height: u32,
    /// Last `FRAME.FBW` (in 64-px units) used when rendering into this target.
    pub fbw: u32,
    /// Active pixel format of this target (`PSMCT32`, `PSMCT24`, `PSMCT16`, `PSMCT16S`, ...).
    pub fb_psm: PixelFormat,
    /// True if any 32-bit write populated this target's alpha channel since its last eDRAM resolve.
    pub has_32bit_alpha: bool,
    /// Page footprint currently GPU-dirty on this target.
    pub dirty_pages: PageMask,
    /// Monotonic non-zero generation counter incremented on every GPU draw, CPU tile upload, or
    /// target resize touching this target's pixels (keyed by GPU RT fast-copy cache entries).
    pub write_gen: u64,
    /// Inclusive `[x0, y0, x1, y1]` superset of pixels modified on `self.image` since the last
    /// `feedback_copy` snapshot (`None` when `feedback_copy` is globally coherent with `self.image`).
    pub dirty_since_snap: Option<[u32; 4]>,
    /// Lazily allocated destination snapshot mirror (`0` VRAM until feedback or self-shuffle runs).
    pub feedback_copy: Option<FeedbackCopy>,
}

impl ColorTarget {
    pub fn new(
        ctx: &mut VulkanContext,
        width: u32,
        height: u32,
        fbw: u32,
        fb_psm: PixelFormat,
    ) -> Result<Self, VulkanGsError> {
        debug_assert!(width > 0 && height > 0);
        let image_info = vk::ImageCreateInfo::default()
            .image_type(vk::ImageType::TYPE_2D)
            .format(vk::Format::R8G8B8A8_UNORM)
            .extent(vk::Extent3D {
                width,
                height,
                depth: 1,
            })
            .mip_levels(1)
            .array_layers(1)
            .samples(vk::SampleCountFlags::TYPE_1)
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(
                vk::ImageUsageFlags::COLOR_ATTACHMENT
                    | vk::ImageUsageFlags::SAMPLED
                    | vk::ImageUsageFlags::TRANSFER_SRC
                    | vk::ImageUsageFlags::TRANSFER_DST,
            )
            .sharing_mode(vk::SharingMode::EXCLUSIVE)
            .initial_layout(vk::ImageLayout::UNDEFINED);

        // SAFETY: `ctx.device` is valid and `image_info` specifies valid 2D RGBA8 parameters.
        let image = unsafe { ctx.device.create_image(&image_info, None) }
            .map_err(|err| VulkanGsError::VkCall("vkCreateImage(color)", err))?;

        // SAFETY: `image` was just created from `ctx.device`.
        let reqs = unsafe { ctx.device.get_image_memory_requirements(image) };
        let alloc = ctx
            .allocator_mut()?
            .allocate(&AllocationCreateDesc {
                name: "ps2_gs_color_target",
                requirements: reqs,
                location: MemoryLocation::GpuOnly,
                linear: false,
                allocation_scheme: AllocationScheme::GpuAllocatorManaged,
            })
            .map_err(|err| {
                // SAFETY: Clean up `image` if memory allocation failed.
                unsafe { ctx.device.destroy_image(image, None) };
                VulkanGsError::Allocation(err.to_string())
            })?;

        // SAFETY: `alloc` satisfies `reqs` and remains owned by `ColorTarget` until `destroy()`.
        if let Err(err) = unsafe {
            ctx.device
                .bind_image_memory(image, alloc.memory(), alloc.offset())
        } {
            let _ = ctx.allocator_mut().and_then(|a| {
                a.free(alloc)
                    .map_err(|e| VulkanGsError::Allocation(e.to_string()))
            });
            // SAFETY: Clean up `image` after bind failure.
            unsafe { ctx.device.destroy_image(image, None) };
            return Err(VulkanGsError::VkCall("vkBindImageMemory(color)", err));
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
                // SAFETY: Clean up `image` after view creation failure.
                unsafe { ctx.device.destroy_image(image, None) };
                return Err(VulkanGsError::VkCall("vkCreateImageView(color)", err));
            }
        };

        let mut target = Self {
            image,
            view,
            allocation: Some(alloc),
            width,
            height,
            fbw,
            fb_psm,
            has_32bit_alpha: false,
            dirty_pages: PageMask::EMPTY,
            write_gen: 1,
            dirty_since_snap: Some([0, 0, width.saturating_sub(1), height.saturating_sub(1)]),
            feedback_copy: None,
        };
        if let Err(err) = target.record_clear_to_zero(ctx) {
            target.destroy(ctx);
            return Err(err);
        }
        Ok(target)
    }

    /// Advance this target's non-zero write-generation counter (`>= 1`, `0` reserved for eDRAM).
    #[inline]
    pub fn bump_write_gen(&mut self) {
        self.write_gen = self.write_gen.wrapping_add(1).max(1);
    }

    /// Mark inclusive rectangle `rect` dirty relative to `feedback_copy`.
    #[inline]
    pub fn mark_dirty_since_snap(&mut self, rect: [u32; 4]) {
        self.dirty_since_snap = Some(match self.dirty_since_snap {
            Some(prev) => [
                prev[0].min(rect[0]),
                prev[1].min(rect[1]),
                prev[2].max(rect[2]),
                prev[3].max(rect[3]),
            ],
            None => rect,
        });
    }

    /// Lazily allocate (or resize) the matching-dimensions GPU-only [`FeedbackCopy`] snapshot image.
    pub fn ensure_feedback_copy(
        &mut self,
        ctx: &mut VulkanContext,
    ) -> Result<vk::ImageView, VulkanGsError> {
        let needs_new = match &self.feedback_copy {
            Some(fc) => fc.width != self.width || fc.height != self.height,
            None => true,
        };
        if needs_new {
            if let Some(mut old) = self.feedback_copy.take() {
                debug_assert!(
                    !ctx.is_cmd_open(),
                    "cannot destroy active feedback copy while command buffer is open"
                );
                old.destroy(ctx);
            }
            self.feedback_copy = Some(FeedbackCopy::new(ctx, self.width, self.height)?);
            self.dirty_since_snap = Some([
                0,
                0,
                self.width.saturating_sub(1),
                self.height.saturating_sub(1),
            ]);
        }
        let view = self
            .feedback_copy
            .as_ref()
            .ok_or_else(|| VulkanGsError::Allocation("feedback copy missing".to_owned()))?
            .view;
        Ok(view)
    }

    /// Record a GPU-only `vkCmdCopyImage` of inclusive `bbox` (or full image on first initialization)
    /// from `self.image` (`COLOR_ATTACHMENT_OPTIMAL`) into `feedback_copy` (`SHADER_READ_ONLY_OPTIMAL`).
    ///
    /// Leaves `self.image` back in `COLOR_ATTACHMENT_OPTIMAL` and `feedback_copy` in
    /// `SHADER_READ_ONLY_OPTIMAL`. Must be called OUTSIDE any active render pass.
    pub fn cmd_copy_bbox_to_feedback(
        &mut self,
        device: &ash::Device,
        cmd: vk::CommandBuffer,
        bbox: [u32; 4],
    ) {
        let Some(ref mut fb) = self.feedback_copy else {
            return;
        };
        let (x0, y0, copy_w, copy_h, old_fb_layout, src_fb_stage, src_fb_access) =
            if !fb.initialized {
                (
                    0u32,
                    0u32,
                    self.width,
                    self.height,
                    vk::ImageLayout::UNDEFINED,
                    vk::PipelineStageFlags::TOP_OF_PIPE,
                    vk::AccessFlags::empty(),
                )
            } else {
                let x0 = bbox[0].min(self.width.saturating_sub(1));
                let y0 = bbox[1].min(self.height.saturating_sub(1));
                let x1 = bbox[2].min(self.width.saturating_sub(1));
                let y1 = bbox[3].min(self.height.saturating_sub(1));
                if x0 > x1 || y0 > y1 {
                    return;
                }
                (
                    x0,
                    y0,
                    x1 - x0 + 1,
                    y1 - y0 + 1,
                    vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                    vk::PipelineStageFlags::FRAGMENT_SHADER,
                    vk::AccessFlags::SHADER_READ,
                )
            };

        cmd_image_barrier(
            device,
            cmd,
            self.image,
            vk::ImageAspectFlags::COLOR,
            vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
            vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
            vk::AccessFlags::COLOR_ATTACHMENT_WRITE,
            vk::AccessFlags::TRANSFER_READ,
            vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
            vk::PipelineStageFlags::TRANSFER,
        );
        cmd_image_barrier(
            device,
            cmd,
            fb.image,
            vk::ImageAspectFlags::COLOR,
            old_fb_layout,
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            src_fb_access,
            vk::AccessFlags::TRANSFER_WRITE,
            src_fb_stage,
            vk::PipelineStageFlags::TRANSFER,
        );
        let region = vk::ImageCopy::default()
            .src_subresource(color_subresource_layers())
            .src_offset(vk::Offset3D {
                x: x0 as i32,
                y: y0 as i32,
                z: 0,
            })
            .dst_subresource(color_subresource_layers())
            .dst_offset(vk::Offset3D {
                x: x0 as i32,
                y: y0 as i32,
                z: 0,
            })
            .extent(vk::Extent3D {
                width: copy_w,
                height: copy_h,
                depth: 1,
            });
        // SAFETY: `self.image` and `fb.image` are distinct images of equal size in transfer layouts
        // and `[x0..x0+copy_w, y0..y0+copy_h]` lies strictly within `width x height`.
        unsafe {
            device.cmd_copy_image(
                cmd,
                self.image,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                fb.image,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                &[region],
            );
        }
        cmd_image_barrier(
            device,
            cmd,
            self.image,
            vk::ImageAspectFlags::COLOR,
            vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
            vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
            vk::AccessFlags::TRANSFER_READ,
            vk::AccessFlags::COLOR_ATTACHMENT_READ | vk::AccessFlags::COLOR_ATTACHMENT_WRITE,
            vk::PipelineStageFlags::TRANSFER,
            vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
        );
        cmd_image_barrier(
            device,
            cmd,
            fb.image,
            vk::ImageAspectFlags::COLOR,
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
            vk::AccessFlags::TRANSFER_WRITE,
            vk::AccessFlags::SHADER_READ,
            vk::PipelineStageFlags::TRANSFER,
            vk::PipelineStageFlags::FRAGMENT_SHADER,
        );
        fb.initialized = true;
    }

    /// Transition `self.image` from `COLOR_ATTACHMENT_OPTIMAL` to `SHADER_READ_ONLY_OPTIMAL`
    /// outside a render pass for zero-copy `src_fbp != dst_fbp` Channel Shuffle sampling (Guardrail #3).
    pub fn cmd_transition_to_shader_read(&self, device: &ash::Device, cmd: vk::CommandBuffer) {
        cmd_image_barrier(
            device,
            cmd,
            self.image,
            vk::ImageAspectFlags::COLOR,
            vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
            vk::AccessFlags::COLOR_ATTACHMENT_WRITE,
            vk::AccessFlags::SHADER_READ,
            vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
            vk::PipelineStageFlags::FRAGMENT_SHADER,
        );
    }

    /// Transition `self.image` back from `SHADER_READ_ONLY_OPTIMAL` to `COLOR_ATTACHMENT_OPTIMAL`
    /// after a Channel Shuffle render pass completes (Guardrail #3).
    pub fn cmd_transition_from_shader_read(&self, device: &ash::Device, cmd: vk::CommandBuffer) {
        cmd_image_barrier(
            device,
            cmd,
            self.image,
            vk::ImageAspectFlags::COLOR,
            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
            vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
            vk::AccessFlags::SHADER_READ,
            vk::AccessFlags::COLOR_ATTACHMENT_READ | vk::AccessFlags::COLOR_ATTACHMENT_WRITE,
            vk::PipelineStageFlags::FRAGMENT_SHADER,
            vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
        );
    }

    /// Record a batch of staging buffer -> image tile uploads into `self.image` with ONE pair of
    /// `COLOR_ATTACHMENT_OPTIMAL <-> TRANSFER_DST_OPTIMAL` pipeline barriers.
    pub fn cmd_upload_rects_from_buffer(
        &self,
        device: &ash::Device,
        cmd: vk::CommandBuffer,
        src_buf: vk::Buffer,
        base_buf_offset: u64,
        rects: &[(u64, u32, u32, u32, u32)],
    ) {
        let mut regions: Vec<vk::BufferImageCopy> = Vec::with_capacity(rects.len());
        for &(offset, dst_x, dst_y, copy_w, copy_h) in rects {
            if copy_w == 0 || copy_h == 0 || dst_x >= self.width || dst_y >= self.height {
                continue;
            }
            let w = copy_w.min(self.width - dst_x);
            let h = copy_h.min(self.height - dst_y);
            regions.push(
                vk::BufferImageCopy::default()
                    .buffer_offset(base_buf_offset.saturating_add(offset))
                    .buffer_row_length(copy_w)
                    .buffer_image_height(copy_h)
                    .image_subresource(color_subresource_layers())
                    .image_offset(vk::Offset3D {
                        x: dst_x as i32,
                        y: dst_y as i32,
                        z: 0,
                    })
                    .image_extent(vk::Extent3D {
                        width: w,
                        height: h,
                        depth: 1,
                    }),
            );
        }
        if regions.is_empty() {
            return;
        }
        cmd_image_barrier(
            device,
            cmd,
            self.image,
            vk::ImageAspectFlags::COLOR,
            vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            vk::AccessFlags::COLOR_ATTACHMENT_WRITE,
            vk::AccessFlags::TRANSFER_WRITE,
            vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
            vk::PipelineStageFlags::TRANSFER,
        );
        // SAFETY: `self.image` is in `TRANSFER_DST_OPTIMAL` and caller verified `src_buf` holds
        // every tile's `copy_w * copy_h * 4` bytes starting at `base_buf_offset + offset`.
        unsafe {
            device.cmd_copy_buffer_to_image(
                cmd,
                src_buf,
                self.image,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                &regions,
            );
        }
        cmd_image_barrier(
            device,
            cmd,
            self.image,
            vk::ImageAspectFlags::COLOR,
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
            vk::AccessFlags::TRANSFER_WRITE,
            vk::AccessFlags::COLOR_ATTACHMENT_READ | vk::AccessFlags::COLOR_ATTACHMENT_WRITE,
            vk::PipelineStageFlags::TRANSFER,
            vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
        );
    }

    /// Record zero-clear of target pixels to `(0, 0, 0, 0)` into the open command buffer and leave
    /// layout in `COLOR_ATTACHMENT_OPTIMAL` (batched without a dedicated `vkQueueSubmit`).
    pub fn record_clear_to_zero(&self, ctx: &VulkanContext) -> Result<(), VulkanGsError> {
        let range = color_subresource_range();
        let clear = vk::ClearColorValue {
            float32: [0.0, 0.0, 0.0, 0.0],
        };
        ctx.record_into_cmd(|device, cmd| {
            cmd_image_barrier(
                device,
                cmd,
                self.image,
                vk::ImageAspectFlags::COLOR,
                vk::ImageLayout::UNDEFINED,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                vk::AccessFlags::empty(),
                vk::AccessFlags::TRANSFER_WRITE,
                vk::PipelineStageFlags::TOP_OF_PIPE,
                vk::PipelineStageFlags::TRANSFER,
            );
            // SAFETY: `self.image` is in `TRANSFER_DST_OPTIMAL` with `TRANSFER_DST` usage.
            unsafe {
                device.cmd_clear_color_image(
                    cmd,
                    self.image,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    &clear,
                    &[range],
                );
            }
            cmd_image_barrier(
                device,
                cmd,
                self.image,
                vk::ImageAspectFlags::COLOR,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                vk::AccessFlags::TRANSFER_WRITE,
                vk::AccessFlags::COLOR_ATTACHMENT_READ | vk::AccessFlags::COLOR_ATTACHMENT_WRITE,
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
            );
            Ok(())
        })
    }

    /// Preserve existing pixels when growing the target to `(new_w, new_h)`.
    pub fn copy_into(&self, ctx: &VulkanContext, dst: &ColorTarget) -> Result<(), VulkanGsError> {
        let copy_w = self.width.min(dst.width);
        let copy_h = self.height.min(dst.height);
        ctx.submit_and_wait_with_reason(VkSubmitReason::Upload, |device, cmd| {
            cmd_image_barrier(
                device,
                cmd,
                self.image,
                vk::ImageAspectFlags::COLOR,
                vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                vk::AccessFlags::COLOR_ATTACHMENT_WRITE,
                vk::AccessFlags::TRANSFER_READ,
                vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
                vk::PipelineStageFlags::TRANSFER,
            );
            cmd_image_barrier(
                device,
                cmd,
                dst.image,
                vk::ImageAspectFlags::COLOR,
                vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                vk::AccessFlags::COLOR_ATTACHMENT_WRITE,
                vk::AccessFlags::TRANSFER_WRITE,
                vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
                vk::PipelineStageFlags::TRANSFER,
            );
            let region = vk::ImageCopy::default()
                .src_subresource(color_subresource_layers())
                .dst_subresource(color_subresource_layers())
                .extent(vk::Extent3D {
                    width: copy_w,
                    height: copy_h,
                    depth: 1,
                });
            // SAFETY: Both images are in matching transfer layouts and `copy_w`/`copy_h` are in bounds.
            unsafe {
                device.cmd_copy_image(
                    cmd,
                    self.image,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    dst.image,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    &[region],
                );
            }
            cmd_image_barrier(
                device,
                cmd,
                dst.image,
                vk::ImageAspectFlags::COLOR,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                vk::AccessFlags::TRANSFER_WRITE,
                vk::AccessFlags::COLOR_ATTACHMENT_READ | vk::AccessFlags::COLOR_ATTACHMENT_WRITE,
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
            );
            Ok(())
        })
    }

    pub fn destroy(&mut self, ctx: &mut VulkanContext) {
        if let Some(mut fb) = self.feedback_copy.take() {
            fb.destroy(ctx);
        }
        // SAFETY: Caller ensures GPU is idle (`submit_and_wait` or `device_wait_idle`) before
        // destroying views, images, and freeing backing memory.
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

/// Offscreen `VK_FORMAT_D32_SFLOAT` depth target corresponding to a PS2 GS `ZBP`.
pub struct DepthTarget {
    pub image: vk::Image,
    pub view: vk::ImageView,
    pub allocation: Option<Allocation>,
    pub width: u32,
    pub height: u32,
    pub fbw: u32,
    pub z_psm: PixelFormat,
    /// `8 KiB` eDRAM pages written on the GPU since the last CPU readback/clear.
    pub dirty_pages: PageMask,
    /// Conservative mask of `8 KiB` pages in this depth target that may hold non-zero (`> 0.0`)
    /// depth values. Pages outside this mask are provably `0.0` (`0x0000_0000`).
    pub non_zero_pages: PageMask,
    /// `true` when any `PSMZ32` write/clear/upload may have placed a non-zero byte in bits `[31:24]`
    /// (`z > 0x00FF_FFFF`), preventing lossless in-place `PSMZ32 -> PSMZ24` format retagging.
    pub has_upper8_z: bool,
    /// Monotonic generation bumped on every GPU depth write/clear/upload/resize.
    pub write_gen: u64,
}

impl DepthTarget {
    pub fn new(
        ctx: &mut VulkanContext,
        width: u32,
        height: u32,
        fbw: u32,
        z_psm: PixelFormat,
    ) -> Result<Self, VulkanGsError> {
        debug_assert!(width > 0 && height > 0);
        let image_info = vk::ImageCreateInfo::default()
            .image_type(vk::ImageType::TYPE_2D)
            .format(vk::Format::D32_SFLOAT)
            .extent(vk::Extent3D {
                width,
                height,
                depth: 1,
            })
            .mip_levels(1)
            .array_layers(1)
            .samples(vk::SampleCountFlags::TYPE_1)
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(
                vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT
                    | vk::ImageUsageFlags::TRANSFER_SRC
                    | vk::ImageUsageFlags::TRANSFER_DST,
            )
            .sharing_mode(vk::SharingMode::EXCLUSIVE)
            .initial_layout(vk::ImageLayout::UNDEFINED);

        // SAFETY: `ctx.device` is valid and `D32_SFLOAT` is mandated by Vulkan 1.1 for depth targets.
        let image = unsafe { ctx.device.create_image(&image_info, None) }
            .map_err(|err| VulkanGsError::VkCall("vkCreateImage(depth)", err))?;

        // SAFETY: `image` was created from `ctx.device`.
        let reqs = unsafe { ctx.device.get_image_memory_requirements(image) };
        let alloc = ctx
            .allocator_mut()?
            .allocate(&AllocationCreateDesc {
                name: "ps2_gs_depth_target",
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

        // SAFETY: `alloc` satisfies `reqs` and remains alive until `destroy()`.
        if let Err(err) = unsafe {
            ctx.device
                .bind_image_memory(image, alloc.memory(), alloc.offset())
        } {
            let _ = ctx.allocator_mut().and_then(|a| {
                a.free(alloc)
                    .map_err(|e| VulkanGsError::Allocation(e.to_string()))
            });
            // SAFETY: Clean up `image` after bind failure.
            unsafe { ctx.device.destroy_image(image, None) };
            return Err(VulkanGsError::VkCall("vkBindImageMemory(depth)", err));
        }

        let view_info = vk::ImageViewCreateInfo::default()
            .image(image)
            .view_type(vk::ImageViewType::TYPE_2D)
            .format(vk::Format::D32_SFLOAT)
            .subresource_range(depth_subresource_range());
        // SAFETY: `image` is bound to valid device memory.
        let view = match unsafe { ctx.device.create_image_view(&view_info, None) } {
            Ok(v) => v,
            Err(err) => {
                let _ = ctx.allocator_mut().and_then(|a| {
                    a.free(alloc)
                        .map_err(|e| VulkanGsError::Allocation(e.to_string()))
                });
                // SAFETY: Clean up `image` after view creation failure.
                unsafe { ctx.device.destroy_image(image, None) };
                return Err(VulkanGsError::VkCall("vkCreateImageView(depth)", err));
            }
        };

        let mut target = Self {
            image,
            view,
            allocation: Some(alloc),
            width,
            height,
            fbw,
            z_psm,
            dirty_pages: PageMask::EMPTY,
            non_zero_pages: PageMask::EMPTY,
            has_upper8_z: false,
            write_gen: 1,
        };
        if let Err(err) = target.record_clear_to_zero(ctx) {
            target.destroy(ctx);
            return Err(err);
        }
        Ok(target)
    }

    #[inline]
    pub fn bump_write_gen(&mut self) {
        self.write_gen = self.write_gen.wrapping_add(1).max(1);
    }

    /// Record clear of `D32_SFLOAT` depth buffer to `0.0` (PS2 reversed-Z far value) into the open
    /// command buffer and transition from `UNDEFINED` to `DEPTH_STENCIL_ATTACHMENT_OPTIMAL`.
    pub fn record_clear_to_zero(&self, ctx: &VulkanContext) -> Result<(), VulkanGsError> {
        let range = depth_subresource_range();
        let clear = vk::ClearDepthStencilValue {
            depth: 0.0,
            stencil: 0,
        };
        ctx.record_into_cmd(|device, cmd| {
            cmd_image_barrier(
                device,
                cmd,
                self.image,
                vk::ImageAspectFlags::DEPTH,
                vk::ImageLayout::UNDEFINED,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                vk::AccessFlags::empty(),
                vk::AccessFlags::TRANSFER_WRITE,
                vk::PipelineStageFlags::TOP_OF_PIPE,
                vk::PipelineStageFlags::TRANSFER,
            );
            // SAFETY: `self.image` is in `TRANSFER_DST_OPTIMAL` with `TRANSFER_DST` usage.
            unsafe {
                device.cmd_clear_depth_stencil_image(
                    cmd,
                    self.image,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    &clear,
                    &[range],
                );
            }
            cmd_image_barrier(
                device,
                cmd,
                self.image,
                vk::ImageAspectFlags::DEPTH,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                vk::AccessFlags::TRANSFER_WRITE,
                vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_READ
                    | vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_WRITE,
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::EARLY_FRAGMENT_TESTS
                    | vk::PipelineStageFlags::LATE_FRAGMENT_TESTS,
            );
            Ok(())
        })
    }

    /// Record a full-target `vkCmdClearDepthStencilImage` clear to `clear_depth` (`[0.0, 1.0]`)
    /// directly inside the open batched command buffer (outside render passes), transitioning
    /// `DEPTH_STENCIL_ATTACHMENT_OPTIMAL -> TRANSFER_DST_OPTIMAL -> DEPTH_STENCIL_ATTACHMENT_OPTIMAL`.
    pub fn record_clear_depth(
        &self,
        ctx: &VulkanContext,
        clear_depth: f32,
    ) -> Result<(), VulkanGsError> {
        debug_assert!((0.0..=1.0).contains(&clear_depth));
        let range = depth_subresource_range();
        let clear = vk::ClearDepthStencilValue {
            depth: clear_depth,
            stencil: 0,
        };
        ctx.record_into_cmd(|device, cmd| {
            cmd_image_barrier(
                device,
                cmd,
                self.image,
                vk::ImageAspectFlags::DEPTH,
                vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_READ
                    | vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_WRITE,
                vk::AccessFlags::TRANSFER_WRITE,
                vk::PipelineStageFlags::EARLY_FRAGMENT_TESTS
                    | vk::PipelineStageFlags::LATE_FRAGMENT_TESTS,
                vk::PipelineStageFlags::TRANSFER,
            );
            // SAFETY: `self.image` is in `TRANSFER_DST_OPTIMAL` with `TRANSFER_DST` usage and
            // `cmd` is recording outside any render pass.
            unsafe {
                device.cmd_clear_depth_stencil_image(
                    cmd,
                    self.image,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    &clear,
                    &[range],
                );
            }
            cmd_image_barrier(
                device,
                cmd,
                self.image,
                vk::ImageAspectFlags::DEPTH,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                vk::AccessFlags::TRANSFER_WRITE,
                vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_READ
                    | vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_WRITE,
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::EARLY_FRAGMENT_TESTS
                    | vk::PipelineStageFlags::LATE_FRAGMENT_TESTS,
            );
            Ok(())
        })
    }

    /// Record a batch of staging `f32` (`D32_SFLOAT`) buffer -> depth-image tile uploads into
    /// `self.image` (outside render passes) with exact `DEPTH_STENCIL_ATTACHMENT_OPTIMAL <->
    /// TRANSFER_DST_OPTIMAL` barriers.
    pub fn cmd_upload_rects_from_buffer(
        &self,
        device: &ash::Device,
        cmd: vk::CommandBuffer,
        src_buf: vk::Buffer,
        base_buf_offset: u64,
        rects: &[(u64, u32, u32, u32, u32)],
    ) {
        let mut regions: Vec<vk::BufferImageCopy> = Vec::with_capacity(rects.len());
        for &(offset, dst_x, dst_y, copy_w, copy_h) in rects {
            if copy_w == 0 || copy_h == 0 || dst_x >= self.width || dst_y >= self.height {
                continue;
            }
            let w = copy_w.min(self.width - dst_x);
            let h = copy_h.min(self.height - dst_y);
            let buf_off = base_buf_offset.saturating_add(offset);
            debug_assert!(buf_off.is_multiple_of(4));
            regions.push(
                vk::BufferImageCopy::default()
                    .buffer_offset(buf_off)
                    .buffer_row_length(copy_w)
                    .buffer_image_height(copy_h)
                    .image_subresource(depth_subresource_layers())
                    .image_offset(vk::Offset3D {
                        x: dst_x as i32,
                        y: dst_y as i32,
                        z: 0,
                    })
                    .image_extent(vk::Extent3D {
                        width: w,
                        height: h,
                        depth: 1,
                    }),
            );
        }
        if regions.is_empty() {
            return;
        }
        cmd_image_barrier(
            device,
            cmd,
            self.image,
            vk::ImageAspectFlags::DEPTH,
            vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_READ
                | vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_WRITE,
            vk::AccessFlags::TRANSFER_WRITE,
            vk::PipelineStageFlags::EARLY_FRAGMENT_TESTS
                | vk::PipelineStageFlags::LATE_FRAGMENT_TESTS,
            vk::PipelineStageFlags::TRANSFER,
        );
        // SAFETY: `self.image` is `D32_SFLOAT` in `TRANSFER_DST_OPTIMAL`, `buf_off` is 4-byte
        // aligned, and caller verified `src_buf` holds `copy_w * copy_h * 4` bytes per tile.
        unsafe {
            device.cmd_copy_buffer_to_image(
                cmd,
                src_buf,
                self.image,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                &regions,
            );
        }
        cmd_image_barrier(
            device,
            cmd,
            self.image,
            vk::ImageAspectFlags::DEPTH,
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
            vk::AccessFlags::TRANSFER_WRITE,
            vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_READ
                | vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_WRITE,
            vk::PipelineStageFlags::TRANSFER,
            vk::PipelineStageFlags::EARLY_FRAGMENT_TESTS
                | vk::PipelineStageFlags::LATE_FRAGMENT_TESTS,
        );
    }

    /// Preserve existing depth values when growing the target to `(new_w, new_h)`.
    pub fn copy_into(&self, ctx: &VulkanContext, dst: &DepthTarget) -> Result<(), VulkanGsError> {
        let copy_w = self.width.min(dst.width);
        let copy_h = self.height.min(dst.height);
        ctx.submit_and_wait_with_reason(VkSubmitReason::Upload, |device, cmd| {
            cmd_image_barrier(
                device,
                cmd,
                self.image,
                vk::ImageAspectFlags::DEPTH,
                vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_WRITE,
                vk::AccessFlags::TRANSFER_READ,
                vk::PipelineStageFlags::LATE_FRAGMENT_TESTS,
                vk::PipelineStageFlags::TRANSFER,
            );
            cmd_image_barrier(
                device,
                cmd,
                dst.image,
                vk::ImageAspectFlags::DEPTH,
                vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_WRITE,
                vk::AccessFlags::TRANSFER_WRITE,
                vk::PipelineStageFlags::LATE_FRAGMENT_TESTS,
                vk::PipelineStageFlags::TRANSFER,
            );
            let region = vk::ImageCopy::default()
                .src_subresource(depth_subresource_layers())
                .dst_subresource(depth_subresource_layers())
                .extent(vk::Extent3D {
                    width: copy_w,
                    height: copy_h,
                    depth: 1,
                });
            // SAFETY: Both depth images are in transfer layouts and `copy_w`/`copy_h` are in bounds.
            unsafe {
                device.cmd_copy_image(
                    cmd,
                    self.image,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    dst.image,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    &[region],
                );
            }
            cmd_image_barrier(
                device,
                cmd,
                dst.image,
                vk::ImageAspectFlags::DEPTH,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                vk::AccessFlags::TRANSFER_WRITE,
                vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_READ
                    | vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_WRITE,
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::EARLY_FRAGMENT_TESTS
                    | vk::PipelineStageFlags::LATE_FRAGMENT_TESTS,
            );
            Ok(())
        })
    }

    pub fn destroy(&mut self, ctx: &mut VulkanContext) {
        // SAFETY: GPU is idle before destroying depth view/image and freeing backing allocation.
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

/// Host-visible Vulkan buffer for vertex upload (`CpuToGpu`) or RGBA8 readback (`GpuToCpu`).
pub struct GpuBuffer {
    pub buffer: vk::Buffer,
    pub allocation: Option<Allocation>,
    pub size_bytes: u64,
}

impl GpuBuffer {
    pub fn new(
        ctx: &mut VulkanContext,
        name: &'static str,
        size_bytes: u64,
        usage: vk::BufferUsageFlags,
        location: MemoryLocation,
    ) -> Result<Self, VulkanGsError> {
        let size = size_bytes.max(256);
        let info = vk::BufferCreateInfo::default()
            .size(size)
            .usage(usage)
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        // SAFETY: `ctx.device` is valid and `size > 0`.
        let buffer = unsafe { ctx.device.create_buffer(&info, None) }
            .map_err(|err| VulkanGsError::VkCall("vkCreateBuffer", err))?;

        // SAFETY: `buffer` was created from `ctx.device`.
        let reqs = unsafe { ctx.device.get_buffer_memory_requirements(buffer) };
        let alloc = ctx
            .allocator_mut()?
            .allocate(&AllocationCreateDesc {
                name,
                requirements: reqs,
                location,
                linear: true,
                allocation_scheme: AllocationScheme::GpuAllocatorManaged,
            })
            .map_err(|err| {
                // SAFETY: Clean up `buffer` on allocation failure.
                unsafe { ctx.device.destroy_buffer(buffer, None) };
                VulkanGsError::Allocation(err.to_string())
            })?;

        // SAFETY: `alloc` satisfies `reqs` and remains alive until `destroy()`.
        if let Err(err) = unsafe {
            ctx.device
                .bind_buffer_memory(buffer, alloc.memory(), alloc.offset())
        } {
            let _ = ctx.allocator_mut().and_then(|a| {
                a.free(alloc)
                    .map_err(|e| VulkanGsError::Allocation(e.to_string()))
            });
            // SAFETY: Clean up `buffer` after bind failure.
            unsafe { ctx.device.destroy_buffer(buffer, None) };
            return Err(VulkanGsError::VkCall("vkBindBufferMemory", err));
        }

        Ok(Self {
            buffer,
            allocation: Some(alloc),
            size_bytes: size,
        })
    }

    pub fn write_bytes_at(&mut self, offset: u64, bytes: &[u8]) -> Result<(), VulkanGsError> {
        let alloc = self
            .allocation
            .as_mut()
            .ok_or_else(|| VulkanGsError::Allocation("buffer allocation missing".to_owned()))?;
        let slice = alloc
            .mapped_slice_mut()
            .ok_or_else(|| VulkanGsError::Allocation("buffer is not host-mapped".to_owned()))?;
        let start = usize::try_from(offset).map_err(|_| {
            VulkanGsError::Allocation(format!("buffer write offset overflow ({offset})"))
        })?;
        let end = start.checked_add(bytes.len()).ok_or_else(|| {
            VulkanGsError::Allocation(format!(
                "buffer write end overflow ({start} + {})",
                bytes.len()
            ))
        })?;
        if end > slice.len() {
            return Err(VulkanGsError::Allocation(format!(
                "buffer write overflow ({end} > {})",
                slice.len()
            )));
        }
        slice[start..end].copy_from_slice(bytes);
        Ok(())
    }

    pub fn read_bytes(&self, len: usize) -> Result<&[u8], VulkanGsError> {
        let alloc = self
            .allocation
            .as_ref()
            .ok_or_else(|| VulkanGsError::Allocation("buffer allocation missing".to_owned()))?;
        let slice = alloc
            .mapped_slice()
            .ok_or_else(|| VulkanGsError::Allocation("buffer is not host-mapped".to_owned()))?;
        if len > slice.len() {
            return Err(VulkanGsError::Allocation(format!(
                "buffer read overflow ({len} > {})",
                slice.len()
            )));
        }
        Ok(&slice[..len])
    }

    pub fn destroy(&mut self, ctx: &mut VulkanContext) {
        // SAFETY: GPU is idle before destroying `buffer` and freeing its allocation.
        unsafe {
            ctx.device.destroy_buffer(self.buffer, None);
        }
        if let Some(alloc) = self.allocation.take() {
            if let Ok(allocator) = ctx.allocator_mut() {
                let _ = allocator.free(alloc);
            }
        }
    }
}

#[inline]
pub fn color_subresource_range() -> vk::ImageSubresourceRange {
    vk::ImageSubresourceRange::default()
        .aspect_mask(vk::ImageAspectFlags::COLOR)
        .base_mip_level(0)
        .level_count(1)
        .base_array_layer(0)
        .layer_count(1)
}

#[inline]
pub fn depth_subresource_range() -> vk::ImageSubresourceRange {
    vk::ImageSubresourceRange::default()
        .aspect_mask(vk::ImageAspectFlags::DEPTH)
        .base_mip_level(0)
        .level_count(1)
        .base_array_layer(0)
        .layer_count(1)
}

#[inline]
pub fn color_subresource_layers() -> vk::ImageSubresourceLayers {
    vk::ImageSubresourceLayers::default()
        .aspect_mask(vk::ImageAspectFlags::COLOR)
        .mip_level(0)
        .base_array_layer(0)
        .layer_count(1)
}

#[inline]
pub fn depth_subresource_layers() -> vk::ImageSubresourceLayers {
    vk::ImageSubresourceLayers::default()
        .aspect_mask(vk::ImageAspectFlags::DEPTH)
        .mip_level(0)
        .base_array_layer(0)
        .layer_count(1)
}

#[allow(clippy::too_many_arguments)]
pub fn cmd_image_barrier(
    device: &ash::Device,
    cmd: vk::CommandBuffer,
    image: vk::Image,
    aspect: vk::ImageAspectFlags,
    old_layout: vk::ImageLayout,
    new_layout: vk::ImageLayout,
    src_access: vk::AccessFlags,
    dst_access: vk::AccessFlags,
    src_stage: vk::PipelineStageFlags,
    dst_stage: vk::PipelineStageFlags,
) {
    let barrier = vk::ImageMemoryBarrier::default()
        .src_access_mask(src_access)
        .dst_access_mask(dst_access)
        .old_layout(old_layout)
        .new_layout(new_layout)
        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .image(image)
        .subresource_range(
            vk::ImageSubresourceRange::default()
                .aspect_mask(aspect)
                .base_mip_level(0)
                .level_count(1)
                .base_array_layer(0)
                .layer_count(1),
        );
    // SAFETY: `cmd` is in recording state and `image` belongs to `device`.
    unsafe {
        device.cmd_pipeline_barrier(
            cmd,
            src_stage,
            dst_stage,
            vk::DependencyFlags::empty(),
            &[],
            &[],
            &[barrier],
        );
    }
}

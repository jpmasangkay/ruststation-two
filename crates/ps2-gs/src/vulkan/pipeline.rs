//! Render pass, descriptor set layout, 48-byte push constants, and bounded `GeomPipelineKey` cache.

use ash::vk;
use bytemuck::{Pod, Zeroable};
use rustc_hash::FxHashMap;

use crate::geometry::{DepthCompareOp, GeomPipelineKey, GeomTopology, GsGpuVertex, TexDrawState};

use super::shaders::{compile_wgsl_to_spirv, GS_GEOM_WGSL, GS_TEX_WGSL};
use super::VulkanGsError;

/// Number of static mip-level `SAMPLED_IMAGE` bindings in `@group(0)` (`0..=6`).
pub const MIP_DESCRIPTOR_BINDINGS: u32 = 7;

/// Explicit upper bound on cached graphics pipelines (`2 topo * 4 depth * 2 write * 16 masks * 2 tex`).
const MAX_CACHED_PIPELINES: usize = 512;

/// 48-byte push-constant block shared by `gs_geom.wgsl` and `gs_tex.wgsl` (`var<immediate> pc`).
///
/// Fits comfortably inside Vulkan 1.1's guaranteed `128`-byte `maxPushConstantsSize` minimum,
/// leaving `80` bytes of headroom for Phase 4 Step 3 fragment controls.
#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub struct GsPushConstants {
    pub rt_size: [f32; 2],
    pub half_pixel_offset: f32,
    pub flags: u32,
    pub tex_size_log2: [u32; 2],
    pub clamp_min: [u32; 2],
    pub clamp_max: [u32; 2],
    pub lod_k: f32,
    pub sprite_q: f32,
}

// Compile-time ABI guard matching both `gs_geom.wgsl` and `gs_tex.wgsl` `struct PushConstants`.
const _: () = {
    assert!(core::mem::size_of::<GsPushConstants>() == 48);
    assert!(core::mem::align_of::<GsPushConstants>() == 4);
    assert!(core::mem::offset_of!(GsPushConstants, rt_size) == 0);
    assert!(core::mem::offset_of!(GsPushConstants, half_pixel_offset) == 8);
    assert!(core::mem::offset_of!(GsPushConstants, flags) == 12);
    assert!(core::mem::offset_of!(GsPushConstants, tex_size_log2) == 16);
    assert!(core::mem::offset_of!(GsPushConstants, clamp_min) == 24);
    assert!(core::mem::offset_of!(GsPushConstants, clamp_max) == 32);
    assert!(core::mem::offset_of!(GsPushConstants, lod_k) == 40);
    assert!(core::mem::offset_of!(GsPushConstants, sprite_q) == 44);
};

impl GsPushConstants {
    /// Construct push constants for a non-textured geometry draw.
    #[inline]
    pub const fn non_textured(rt_w: u32, rt_h: u32) -> Self {
        Self {
            rt_size: [rt_w as f32, rt_h as f32],
            half_pixel_offset: 0.5,
            flags: 0,
            tex_size_log2: [0, 0],
            clamp_min: [0, 0],
            clamp_max: [0, 0],
            lod_k: 0.0,
            sprite_q: 1.0,
        }
    }

    /// Construct push constants for a textured draw from [`TexDrawState`].
    #[inline]
    pub fn textured(rt_w: u32, rt_h: u32, tex: TexDrawState) -> Self {
        let mut flags = 1u32; // bit 0: TME = 1
        flags |= u32::from(tex.fst) << 1;
        flags |= u32::from(tex.tex0.tcc()) << 2;
        flags |= u32::from(tex.tex0.tfx() & 0x3) << 3;
        flags |= u32::from(tex.tex1.lcm() & 0x1) << 5;
        flags |= u32::from(tex.tex1.mmag() & 0x1) << 6;
        flags |= u32::from(tex.tex1.mmin() & 0x7) << 7;
        flags |= u32::from(tex.tex1.mxl().min(6) & 0x7) << 10;
        flags |= u32::from(tex.tex1.l() & 0x3) << 13;
        flags |= u32::from(tex.clamp.wms() & 0x3) << 15;
        flags |= u32::from(tex.clamp.wmt() & 0x3) << 17;
        flags |= u32::from(tex.is_sprite_stq) << 19;

        Self {
            rt_size: [rt_w as f32, rt_h as f32],
            half_pixel_offset: 0.5,
            flags,
            tex_size_log2: [tex.tex0.tw_log2().min(10), tex.tex0.th_log2().min(10)],
            clamp_min: [u32::from(tex.clamp.minu()), u32::from(tex.clamp.minv())],
            clamp_max: [u32::from(tex.clamp.maxu()), u32::from(tex.clamp.maxv())],
            lod_k: f32::from(tex.tex1.k_raw()) / 16.0,
            sprite_q: f32::from_bits(tex.sprite_q_bits),
        }
    }
}

/// Owns the shared GS offscreen render pass, 7-binding mip descriptor set layout, pipeline layout,
/// SPIR-V shader modules (`gs_geom` + `gs_tex`), and lazily specialized graphics pipelines.
pub struct PipelineCache {
    pub render_pass: vk::RenderPass,
    pub tex_desc_set_layout: vk::DescriptorSetLayout,
    pub pipeline_layout: vk::PipelineLayout,
    geom_shader_module: vk::ShaderModule,
    tex_shader_module: vk::ShaderModule,
    pipelines: FxHashMap<GeomPipelineKey, vk::Pipeline>,
}

impl PipelineCache {
    pub fn new(device: &ash::Device) -> Result<Self, VulkanGsError> {
        let geom_spv = compile_wgsl_to_spirv(GS_GEOM_WGSL)?;
        let geom_info = vk::ShaderModuleCreateInfo::default().code(&geom_spv);
        // SAFETY: `geom_spv` is validated SPIR-V 1.3 produced by `naga`.
        let geom_shader_module = unsafe { device.create_shader_module(&geom_info, None) }
            .map_err(|err| VulkanGsError::VkCall("vkCreateShaderModule(geom)", err))?;

        let tex_spv = match compile_wgsl_to_spirv(GS_TEX_WGSL) {
            Ok(w) => w,
            Err(err) => {
                // SAFETY: Clean up `geom_shader_module` on shader compile failure.
                unsafe { device.destroy_shader_module(geom_shader_module, None) };
                return Err(err);
            }
        };
        let tex_info = vk::ShaderModuleCreateInfo::default().code(&tex_spv);
        // SAFETY: `tex_spv` is validated SPIR-V 1.3 produced by `naga`.
        let tex_shader_module = match unsafe { device.create_shader_module(&tex_info, None) } {
            Ok(m) => m,
            Err(err) => {
                // SAFETY: Clean up `geom_shader_module` on failure.
                unsafe { device.destroy_shader_module(geom_shader_module, None) };
                return Err(VulkanGsError::VkCall("vkCreateShaderModule(tex)", err));
            }
        };

        let attachments = [
            vk::AttachmentDescription::default()
                .format(vk::Format::R8G8B8A8_UNORM)
                .samples(vk::SampleCountFlags::TYPE_1)
                .load_op(vk::AttachmentLoadOp::LOAD)
                .store_op(vk::AttachmentStoreOp::STORE)
                .stencil_load_op(vk::AttachmentLoadOp::DONT_CARE)
                .stencil_store_op(vk::AttachmentStoreOp::DONT_CARE)
                .initial_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                .final_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL),
            vk::AttachmentDescription::default()
                .format(vk::Format::D32_SFLOAT)
                .samples(vk::SampleCountFlags::TYPE_1)
                .load_op(vk::AttachmentLoadOp::LOAD)
                .store_op(vk::AttachmentStoreOp::STORE)
                .stencil_load_op(vk::AttachmentLoadOp::DONT_CARE)
                .stencil_store_op(vk::AttachmentStoreOp::DONT_CARE)
                .initial_layout(vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL)
                .final_layout(vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL),
        ];

        let color_ref = [vk::AttachmentReference::default()
            .attachment(0)
            .layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)];
        let depth_ref = vk::AttachmentReference::default()
            .attachment(1)
            .layout(vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL);

        let subpass = [vk::SubpassDescription::default()
            .pipeline_bind_point(vk::PipelineBindPoint::GRAPHICS)
            .color_attachments(&color_ref)
            .depth_stencil_attachment(&depth_ref)];

        let dependency = [vk::SubpassDependency::default()
            .src_subpass(vk::SUBPASS_EXTERNAL)
            .dst_subpass(0)
            .src_stage_mask(
                vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT
                    | vk::PipelineStageFlags::EARLY_FRAGMENT_TESTS
                    | vk::PipelineStageFlags::LATE_FRAGMENT_TESTS
                    | vk::PipelineStageFlags::TRANSFER,
            )
            .src_access_mask(
                vk::AccessFlags::COLOR_ATTACHMENT_WRITE
                    | vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_WRITE
                    | vk::AccessFlags::TRANSFER_WRITE,
            )
            .dst_stage_mask(
                vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT
                    | vk::PipelineStageFlags::EARLY_FRAGMENT_TESTS
                    | vk::PipelineStageFlags::LATE_FRAGMENT_TESTS
                    | vk::PipelineStageFlags::FRAGMENT_SHADER,
            )
            .dst_access_mask(
                vk::AccessFlags::COLOR_ATTACHMENT_READ
                    | vk::AccessFlags::COLOR_ATTACHMENT_WRITE
                    | vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_READ
                    | vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_WRITE
                    | vk::AccessFlags::SHADER_READ,
            )];

        let rp_info = vk::RenderPassCreateInfo::default()
            .attachments(&attachments)
            .subpasses(&subpass)
            .dependencies(&dependency);
        // SAFETY: `device` is valid and attachment references match `attachments[0..2]`.
        let render_pass = match unsafe { device.create_render_pass(&rp_info, None) } {
            Ok(rp) => rp,
            Err(err) => {
                // SAFETY: Clean up shader modules on failure.
                unsafe {
                    device.destroy_shader_module(tex_shader_module, None);
                    device.destroy_shader_module(geom_shader_module, None);
                }
                return Err(VulkanGsError::VkCall("vkCreateRenderPass", err));
            }
        };

        let bindings: [vk::DescriptorSetLayoutBinding<'_>; MIP_DESCRIPTOR_BINDINGS as usize] =
            core::array::from_fn(|i| {
                vk::DescriptorSetLayoutBinding::default()
                    .binding(i as u32)
                    .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
                    .descriptor_count(1)
                    .stage_flags(vk::ShaderStageFlags::FRAGMENT)
            });
        let dsl_info = vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings);
        // SAFETY: `device` is valid and `bindings` contains 7 static Vulkan 1.1 `SAMPLED_IMAGE`s.
        let tex_desc_set_layout =
            match unsafe { device.create_descriptor_set_layout(&dsl_info, None) } {
                Ok(l) => l,
                Err(err) => {
                    // SAFETY: Clean up created handles on failure.
                    unsafe {
                        device.destroy_render_pass(render_pass, None);
                        device.destroy_shader_module(tex_shader_module, None);
                        device.destroy_shader_module(geom_shader_module, None);
                    }
                    return Err(VulkanGsError::VkCall("vkCreateDescriptorSetLayout", err));
                }
            };

        let set_layouts = [tex_desc_set_layout];
        let push_range = [vk::PushConstantRange::default()
            .stage_flags(vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT)
            .offset(0)
            .size(core::mem::size_of::<GsPushConstants>() as u32)];
        let layout_info = vk::PipelineLayoutCreateInfo::default()
            .set_layouts(&set_layouts)
            .push_constant_ranges(&push_range);
        // SAFETY: `device` is valid and 48-byte push constant fits Vulkan 1.1's 128-byte minimum.
        let pipeline_layout = match unsafe { device.create_pipeline_layout(&layout_info, None) } {
            Ok(l) => l,
            Err(err) => {
                // SAFETY: Clean up already-created objects on failure.
                unsafe {
                    device.destroy_descriptor_set_layout(tex_desc_set_layout, None);
                    device.destroy_render_pass(render_pass, None);
                    device.destroy_shader_module(tex_shader_module, None);
                    device.destroy_shader_module(geom_shader_module, None);
                }
                return Err(VulkanGsError::VkCall("vkCreatePipelineLayout", err));
            }
        };

        Ok(Self {
            render_pass,
            tex_desc_set_layout,
            pipeline_layout,
            geom_shader_module,
            tex_shader_module,
            pipelines: FxHashMap::default(),
        })
    }

    /// Retrieve or compile a graphics pipeline matching `key`.
    pub fn get_or_create(
        &mut self,
        device: &ash::Device,
        key: GeomPipelineKey,
    ) -> Result<vk::Pipeline, VulkanGsError> {
        if let Some(&pipe) = self.pipelines.get(&key) {
            return Ok(pipe);
        }
        debug_assert!(self.pipelines.len() < MAX_CACHED_PIPELINES);

        let module = if key.textured {
            self.tex_shader_module
        } else {
            self.geom_shader_module
        };
        let stages = [
            vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::VERTEX)
                .module(module)
                .name(c"vs_main"),
            vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::FRAGMENT)
                .module(module)
                .name(c"fs_main"),
        ];

        let binding = [vk::VertexInputBindingDescription::default()
            .binding(0)
            .stride(core::mem::size_of::<GsGpuVertex>() as u32)
            .input_rate(vk::VertexInputRate::VERTEX)];
        let all_attrs = [
            vk::VertexInputAttributeDescription::default()
                .location(0)
                .binding(0)
                .format(vk::Format::R32G32_SFLOAT)
                .offset(core::mem::offset_of!(GsGpuVertex, pos_xy) as u32),
            vk::VertexInputAttributeDescription::default()
                .location(1)
                .binding(0)
                .format(vk::Format::R32_SFLOAT)
                .offset(core::mem::offset_of!(GsGpuVertex, z_ndc) as u32),
            vk::VertexInputAttributeDescription::default()
                .location(2)
                .binding(0)
                .format(vk::Format::R8G8B8A8_UNORM)
                .offset(core::mem::offset_of!(GsGpuVertex, rgba) as u32),
            vk::VertexInputAttributeDescription::default()
                .location(3)
                .binding(0)
                .format(vk::Format::R32G32B32_SFLOAT)
                .offset(core::mem::offset_of!(GsGpuVertex, tex_stq) as u32),
        ];
        let attrs = if key.textured {
            &all_attrs[..]
        } else {
            &all_attrs[..3]
        };
        let vertex_input = vk::PipelineVertexInputStateCreateInfo::default()
            .vertex_binding_descriptions(&binding)
            .vertex_attribute_descriptions(attrs);

        let topology = match key.topology {
            GeomTopology::TriangleList => vk::PrimitiveTopology::TRIANGLE_LIST,
            GeomTopology::LineList => vk::PrimitiveTopology::LINE_LIST,
        };
        let input_assembly = vk::PipelineInputAssemblyStateCreateInfo::default()
            .topology(topology)
            .primitive_restart_enable(false);

        let viewport_state = vk::PipelineViewportStateCreateInfo::default()
            .viewport_count(1)
            .scissor_count(1);

        let rasterizer = vk::PipelineRasterizationStateCreateInfo::default()
            .depth_clamp_enable(false)
            .rasterizer_discard_enable(false)
            .polygon_mode(vk::PolygonMode::FILL)
            .cull_mode(vk::CullModeFlags::NONE)
            .front_face(vk::FrontFace::CLOCKWISE)
            .depth_bias_enable(false)
            .line_width(1.0);

        let multisample = vk::PipelineMultisampleStateCreateInfo::default()
            .rasterization_samples(vk::SampleCountFlags::TYPE_1);

        let depth_compare_op = match key.depth_compare {
            DepthCompareOp::Never => vk::CompareOp::NEVER,
            DepthCompareOp::Always => vk::CompareOp::ALWAYS,
            DepthCompareOp::GreaterOrEqual => vk::CompareOp::GREATER_OR_EQUAL,
            DepthCompareOp::Greater => vk::CompareOp::GREATER,
        };
        let depth_stencil = vk::PipelineDepthStencilStateCreateInfo::default()
            .depth_test_enable(true)
            .depth_write_enable(key.depth_write)
            .depth_compare_op(depth_compare_op)
            .depth_bounds_test_enable(false)
            .stencil_test_enable(false);

        let mut write_mask = vk::ColorComponentFlags::empty();
        if (key.color_write_mask & 0x1) != 0 {
            write_mask |= vk::ColorComponentFlags::R;
        }
        if (key.color_write_mask & 0x2) != 0 {
            write_mask |= vk::ColorComponentFlags::G;
        }
        if (key.color_write_mask & 0x4) != 0 {
            write_mask |= vk::ColorComponentFlags::B;
        }
        if (key.color_write_mask & 0x8) != 0 {
            write_mask |= vk::ColorComponentFlags::A;
        }
        let blend_attachment = [vk::PipelineColorBlendAttachmentState::default()
            .blend_enable(false)
            .color_write_mask(write_mask)];
        let color_blend =
            vk::PipelineColorBlendStateCreateInfo::default().attachments(&blend_attachment);

        let dynamic_states = [vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR];
        let dynamic = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dynamic_states);

        let create_info = [vk::GraphicsPipelineCreateInfo::default()
            .stages(&stages)
            .vertex_input_state(&vertex_input)
            .input_assembly_state(&input_assembly)
            .viewport_state(&viewport_state)
            .rasterization_state(&rasterizer)
            .multisample_state(&multisample)
            .depth_stencil_state(&depth_stencil)
            .color_blend_state(&color_blend)
            .dynamic_state(&dynamic)
            .layout(self.pipeline_layout)
            .render_pass(self.render_pass)
            .subpass(0)];

        // SAFETY: All referenced descriptors, shader modules, `pipeline_layout`, and `render_pass`
        // are valid and owned by `self`.
        let pipes = unsafe {
            device.create_graphics_pipelines(vk::PipelineCache::null(), &create_info, None)
        }
        .map_err(|(_, err)| VulkanGsError::VkCall("vkCreateGraphicsPipelines", err))?;

        let pipe = pipes[0];
        self.pipelines.insert(key, pipe);
        Ok(pipe)
    }

    pub fn destroy(&mut self, device: &ash::Device) {
        // SAFETY: Caller ensures GPU is idle before destroying pipelines, layouts, render pass, modules.
        unsafe {
            for (_, pipe) in self.pipelines.drain() {
                device.destroy_pipeline(pipe, None);
            }
            device.destroy_pipeline_layout(self.pipeline_layout, None);
            device.destroy_descriptor_set_layout(self.tex_desc_set_layout, None);
            device.destroy_render_pass(self.render_pass, None);
            device.destroy_shader_module(self.tex_shader_module, None);
            device.destroy_shader_module(self.geom_shader_module, None);
        }
    }
}

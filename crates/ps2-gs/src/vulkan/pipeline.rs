//! Render pass, pipeline layout, push constants, and bounded `GeomPipelineKey` cache.

use ash::vk;
use bytemuck::{Pod, Zeroable};
use rustc_hash::FxHashMap;

use crate::geometry::{DepthCompareOp, GeomPipelineKey, GeomTopology, GsGpuVertex};

use super::shaders::{compile_wgsl_to_spirv, GS_GEOM_WGSL};
use super::VulkanGsError;

/// Explicit upper bound on cached graphics pipelines (`2 topologies * 4 depth * 2 write * 16 masks`).
const MAX_CACHED_PIPELINES: usize = 256;

/// 16-byte push-constant block matching `gs_geom.wgsl` (`var<immediate> pc: PushConstants`).
#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub struct GeomPushConstants {
    pub rt_size: [f32; 2],
    pub half_pixel_offset: f32,
    pub _pad: f32,
}

/// Owns the shared GS offscreen render pass, pipeline layout, SPIR-V shader module, and
/// lazily specialized graphics pipelines.
pub struct PipelineCache {
    pub render_pass: vk::RenderPass,
    pub pipeline_layout: vk::PipelineLayout,
    shader_module: vk::ShaderModule,
    pipelines: FxHashMap<GeomPipelineKey, vk::Pipeline>,
}

impl PipelineCache {
    pub fn new(device: &ash::Device) -> Result<Self, VulkanGsError> {
        let spv_words = compile_wgsl_to_spirv(GS_GEOM_WGSL)?;
        let shader_info = vk::ShaderModuleCreateInfo::default().code(&spv_words);
        // SAFETY: `spv_words` is validated SPIR-V 1.3 produced by `naga`.
        let shader_module = unsafe { device.create_shader_module(&shader_info, None) }
            .map_err(|err| VulkanGsError::VkCall("vkCreateShaderModule", err))?;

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
                    | vk::PipelineStageFlags::LATE_FRAGMENT_TESTS,
            )
            .src_access_mask(
                vk::AccessFlags::COLOR_ATTACHMENT_WRITE
                    | vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_WRITE,
            )
            .dst_stage_mask(
                vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT
                    | vk::PipelineStageFlags::EARLY_FRAGMENT_TESTS
                    | vk::PipelineStageFlags::LATE_FRAGMENT_TESTS,
            )
            .dst_access_mask(
                vk::AccessFlags::COLOR_ATTACHMENT_READ
                    | vk::AccessFlags::COLOR_ATTACHMENT_WRITE
                    | vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_READ
                    | vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_WRITE,
            )];

        let rp_info = vk::RenderPassCreateInfo::default()
            .attachments(&attachments)
            .subpasses(&subpass)
            .dependencies(&dependency);
        // SAFETY: `device` is valid and attachment references match `attachments[0..2]`.
        let render_pass = match unsafe { device.create_render_pass(&rp_info, None) } {
            Ok(rp) => rp,
            Err(err) => {
                // SAFETY: Clean up `shader_module` on failure.
                unsafe { device.destroy_shader_module(shader_module, None) };
                return Err(VulkanGsError::VkCall("vkCreateRenderPass", err));
            }
        };

        let push_range = [vk::PushConstantRange::default()
            .stage_flags(vk::ShaderStageFlags::VERTEX)
            .offset(0)
            .size(core::mem::size_of::<GeomPushConstants>() as u32)];
        let layout_info = vk::PipelineLayoutCreateInfo::default().push_constant_ranges(&push_range);
        // SAFETY: `device` is valid and 16-byte push constant fits Vulkan 1.1's 128-byte minimum.
        let pipeline_layout = match unsafe { device.create_pipeline_layout(&layout_info, None) } {
            Ok(l) => l,
            Err(err) => {
                // SAFETY: Clean up already-created objects on failure.
                unsafe {
                    device.destroy_render_pass(render_pass, None);
                    device.destroy_shader_module(shader_module, None);
                }
                return Err(VulkanGsError::VkCall("vkCreatePipelineLayout", err));
            }
        };

        Ok(Self {
            render_pass,
            pipeline_layout,
            shader_module,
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

        let stages = [
            vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::VERTEX)
                .module(self.shader_module)
                .name(c"vs_main"),
            vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::FRAGMENT)
                .module(self.shader_module)
                .name(c"fs_main"),
        ];

        let binding = [vk::VertexInputBindingDescription::default()
            .binding(0)
            .stride(core::mem::size_of::<GsGpuVertex>() as u32)
            .input_rate(vk::VertexInputRate::VERTEX)];
        let attrs = [
            vk::VertexInputAttributeDescription::default()
                .location(0)
                .binding(0)
                .format(vk::Format::R32G32_SFLOAT)
                .offset(0),
            vk::VertexInputAttributeDescription::default()
                .location(1)
                .binding(0)
                .format(vk::Format::R32_SFLOAT)
                .offset(8),
            vk::VertexInputAttributeDescription::default()
                .location(2)
                .binding(0)
                .format(vk::Format::R8G8B8A8_UNORM)
                .offset(12),
        ];
        let vertex_input = vk::PipelineVertexInputStateCreateInfo::default()
            .vertex_binding_descriptions(&binding)
            .vertex_attribute_descriptions(&attrs);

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

        // SAFETY: All referenced descriptors, `shader_module`, `pipeline_layout`, and `render_pass`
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
        // SAFETY: Caller ensures GPU is idle before destroying pipelines, layout, render pass, module.
        unsafe {
            for (_, pipe) in self.pipelines.drain() {
                device.destroy_pipeline(pipe, None);
            }
            device.destroy_pipeline_layout(self.pipeline_layout, None);
            device.destroy_render_pass(self.render_pass, None);
            device.destroy_shader_module(self.shader_module, None);
        }
    }
}

//! Render pass, 8-binding descriptor set layout, 72-byte push constants, dual-source &
//! single-output shader modules, and bounded `GeomPipelineKey` cache.

use std::ffi::CStr;

use ash::vk;
use bytemuck::{Pod, Zeroable};
use rustc_hash::FxHashMap;

use crate::geometry::{
    DepthCompareOp, FragDrawState, FragShaderVariant, GeomPipelineKey, GeomTopology, GsGpuVertex,
    HwBlendMode, ShuffleDrawState, TexDrawState,
};

use super::caps::VulkanCaps;
use super::pipeline_cache_disk::{
    load_validated_pipeline_cache, save_pipeline_cache_atomic, PipelineCacheIdentity,
    PipelineCacheLoadOutcome, MAX_PIPELINE_CACHE_BYTES,
};
use super::shaders::{
    compile_wgsl_to_spirv, compose_dualsrc_wgsl, compose_geom_wgsl, compose_shuffle_wgsl,
    compose_tex_wgsl, compute_shader_bundle_hash, GS_GEOM_BODY_WGSL, GS_SHUFFLE_BODY_WGSL,
    GS_TEX_BODY_WGSL,
};
use super::VulkanGsError;

/// Total static `SAMPLED_IMAGE` bindings in `@group(0)` (`0..=6` mip/src/clut + `7` `dst_snap`).
pub const TOTAL_DESCRIPTOR_BINDINGS: u32 = 8;

/// Explicit upper bound on cached graphics pipelines.
const MAX_CACHED_PIPELINES: usize = 2048;

/// 72-byte push-constant block shared across all Phase 4 Step 3 shaders (`var<immediate> pc`).
///
/// Fits comfortably inside Vulkan 1.1's guaranteed `128`-byte `maxPushConstantsSize` minimum.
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
    pub frag_flags: u32,
    pub fogcol: u32,
    pub alpha_spec: u32,
    pub fbmsk: u32,
    pub dimx_lo: u32,
    pub dimx_hi: u32,
}

// Compile-time ABI guard matching `gs_frag_common.wgsl::PushConstants`.
const _: () = {
    assert!(core::mem::size_of::<GsPushConstants>() == 72);
    assert!(core::mem::align_of::<GsPushConstants>() == 4);
    assert!(core::mem::offset_of!(GsPushConstants, rt_size) == 0);
    assert!(core::mem::offset_of!(GsPushConstants, half_pixel_offset) == 8);
    assert!(core::mem::offset_of!(GsPushConstants, flags) == 12);
    assert!(core::mem::offset_of!(GsPushConstants, tex_size_log2) == 16);
    assert!(core::mem::offset_of!(GsPushConstants, clamp_min) == 24);
    assert!(core::mem::offset_of!(GsPushConstants, clamp_max) == 32);
    assert!(core::mem::offset_of!(GsPushConstants, lod_k) == 40);
    assert!(core::mem::offset_of!(GsPushConstants, sprite_q) == 44);
    assert!(core::mem::offset_of!(GsPushConstants, frag_flags) == 48);
    assert!(core::mem::offset_of!(GsPushConstants, fogcol) == 52);
    assert!(core::mem::offset_of!(GsPushConstants, alpha_spec) == 56);
    assert!(core::mem::offset_of!(GsPushConstants, fbmsk) == 60);
    assert!(core::mem::offset_of!(GsPushConstants, dimx_lo) == 64);
    assert!(core::mem::offset_of!(GsPushConstants, dimx_hi) == 68);
};

impl GsPushConstants {
    #[inline]
    fn pack_frag(frag: FragDrawState) -> (u32, u32, u32, u32, u32, u32) {
        let mut ff = 0u32;
        ff |= u32::from(frag.fge);
        ff |= u32::from(frag.scanmsk.msk() & 3) << 1;
        ff |= u32::from(frag.test.ate()) << 3;
        ff |= u32::from(frag.test.atst() & 7) << 4;
        // Effective AFAIL: 16-bit `RGB_ONLY` already promoted to `FB_ONLY` (`G-024`).
        let eff_afail = if frag.fb_kind == 2 && frag.test.afail() == 3 {
            1u8
        } else {
            frag.test.afail() & 3
        };
        ff |= u32::from(eff_afail) << 7;
        ff |= u32::from(frag.test.date()) << 9;
        ff |= u32::from(frag.test.datm() & 1) << 10;
        ff |= u32::from(frag.abe) << 11;
        ff |= u32::from(frag.pabe) << 12;
        ff |= u32::from(frag.dthe) << 13;
        ff |= u32::from(frag.colclamp) << 14;
        ff |= u32::from(frag.fba) << 15;
        ff |= u32::from(frag.fb_kind & 3) << 16;
        ff |= u32::from((frag.pass_mode as u8) & 7) << 18;
        ff |= u32::from((frag.dual_src_submode as u8) & 7) << 21;
        ff |= u32::from(frag.test.aref()) << 24;

        let fogcol = u32::from(frag.fogcol.fcr())
            | (u32::from(frag.fogcol.fcg()) << 8)
            | (u32::from(frag.fogcol.fcb()) << 16);

        let alpha_spec = u32::from(frag.alpha.a() & 3)
            | (u32::from(frag.alpha.b() & 3) << 2)
            | (u32::from(frag.alpha.c() & 3) << 4)
            | (u32::from(frag.alpha.d() & 3) << 6)
            | (u32::from(frag.alpha.fix()) << 8);

        let dimx_lo = frag.dimx.0 as u32;
        let dimx_hi = (frag.dimx.0 >> 32) as u32;

        (ff, fogcol, alpha_spec, frag.fbmsk, dimx_lo, dimx_hi)
    }

    /// Construct push constants for a non-textured draw.
    #[inline]
    pub fn non_textured(rt_w: u32, rt_h: u32, frag: FragDrawState) -> Self {
        let (frag_flags, fogcol, alpha_spec, fbmsk, dimx_lo, dimx_hi) = Self::pack_frag(frag);
        Self {
            rt_size: [rt_w as f32, rt_h as f32],
            half_pixel_offset: 0.5,
            flags: 0,
            tex_size_log2: [0, 0],
            clamp_min: [0, 0],
            clamp_max: [0, 0],
            lod_k: 0.0,
            sprite_q: 1.0,
            frag_flags,
            fogcol,
            alpha_spec,
            fbmsk,
            dimx_lo,
            dimx_hi,
        }
    }

    /// Construct push constants for a textured or Channel Shuffle draw.
    #[inline]
    pub fn textured(
        rt_w: u32,
        rt_h: u32,
        tex: TexDrawState,
        frag: FragDrawState,
        shuffle: Option<ShuffleDrawState>,
    ) -> Self {
        let mut flags = 1u32;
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
        if let Some(texa) = tex.psmct24_texa_expand {
            flags |= 1u32 << 20;
            flags |= u32::from(texa.aem()) << 21;
            flags |= u32::from(texa.ta0()) << 22;
        }

        let lod_k = if let Some(shuf) = shuffle {
            // Pack `TEXA` + `tex_tbw` + `src_fbw` + `mode` into unused `lod_k` (`MMIN <= 1`).
            let extra = u32::from(shuf.texa.ta0())
                | (u32::from(shuf.texa.ta1()) << 8)
                | (u32::from(shuf.texa.aem()) << 16)
                | ((shuf.tex_tbw & 0x3F) << 17)
                | ((shuf.src_fbw & 0x3F) << 23)
                | (u32::from((shuf.mode as u8) & 0x3) << 29);
            f32::from_bits(extra)
        } else {
            f32::from(tex.tex1.k_raw()) / 16.0
        };

        let (frag_flags, fogcol, alpha_spec, fbmsk, dimx_lo, dimx_hi) = Self::pack_frag(frag);
        Self {
            rt_size: [rt_w as f32, rt_h as f32],
            half_pixel_offset: 0.5,
            flags,
            tex_size_log2: [tex.tex0.tw_log2().min(10), tex.tex0.th_log2().min(10)],
            clamp_min: [u32::from(tex.clamp.minu()), u32::from(tex.clamp.minv())],
            clamp_max: [u32::from(tex.clamp.maxu()), u32::from(tex.clamp.maxv())],
            lod_k,
            sprite_q: f32::from_bits(tex.sprite_q_bits),
            frag_flags,
            fogcol,
            alpha_spec,
            fbmsk,
            dimx_lo,
            dimx_hi,
        }
    }
}

/// Owns the shared GS offscreen render pass, 8-binding descriptor set layout, pipeline layout,
/// SPIR-V shader modules, Vulkan `VkPipelineCache`, and lazily specialized graphics pipelines.
pub struct PipelineCache {
    pub render_pass: vk::RenderPass,
    pub tex_desc_set_layout: vk::DescriptorSetLayout,
    pub pipeline_layout: vk::PipelineLayout,
    vk_pipeline_cache: vk::PipelineCache,
    cache_identity: PipelineCacheIdentity,
    pub cache_dirty: bool,
    pub loaded_from_disk: bool,
    pub loaded_bytes: usize,
    pub saved_bytes: usize,
    pub discarded_reason: Option<&'static str>,
    pub pipelines_compiled: u64,
    geom_shader_module: vk::ShaderModule,
    tex_shader_module: vk::ShaderModule,
    shuffle_shader_module: vk::ShaderModule,
    geom_dualsrc_module: Option<vk::ShaderModule>,
    tex_dualsrc_module: Option<vk::ShaderModule>,
    shuffle_dualsrc_module: Option<vk::ShaderModule>,
    pipelines: FxHashMap<GeomPipelineKey, vk::Pipeline>,
}

fn create_module(
    device: &ash::Device,
    wgsl: &str,
    dual_src: bool,
    label: &'static str,
) -> Result<vk::ShaderModule, VulkanGsError> {
    let spv = compile_wgsl_to_spirv(wgsl, dual_src)?;
    let info = vk::ShaderModuleCreateInfo::default().code(&spv);
    // SAFETY: `spv` is validated SPIR-V 1.3 produced by `naga`.
    unsafe { device.create_shader_module(&info, None) }
        .map_err(|err| VulkanGsError::VkCall(label, err))
}

impl PipelineCache {
    pub fn new(
        device: &ash::Device,
        caps: &VulkanCaps,
        disk_cache_path: Option<&std::path::Path>,
    ) -> Result<Self, VulkanGsError> {
        let dual_src_blend = caps.dual_src_blend;
        let shader_hash =
            compute_shader_bundle_hash(dual_src_blend, core::mem::size_of::<GsPushConstants>());
        let cache_identity = PipelineCacheIdentity::from_caps(caps, shader_hash);

        let (initial_data, mut loaded_from_disk, mut loaded_bytes, mut discarded_reason) =
            match disk_cache_path {
                Some(path) => match load_validated_pipeline_cache(path, cache_identity) {
                    PipelineCacheLoadOutcome::Loaded(bytes) => {
                        let len = bytes.len();
                        tracing::info!(
                            path = %path.display(),
                            bytes = len,
                            "Loaded validated Vulkan VkPipelineCache from disk"
                        );
                        (bytes, true, len, None)
                    }
                    PipelineCacheLoadOutcome::Missing => (Vec::new(), false, 0, None),
                    PipelineCacheLoadOutcome::Discarded(reason) => {
                        tracing::warn!(
                            path = %path.display(),
                            reason,
                            "Discarded stale/invalid Vulkan VkPipelineCache; starting cold"
                        );
                        (Vec::new(), false, 0, Some(reason))
                    }
                },
                None => (Vec::new(), false, 0, None),
            };

        let mut created_modules: Vec<vk::ShaderModule> = Vec::with_capacity(6);
        let cleanup_modules = |mods: &[vk::ShaderModule]| {
            // SAFETY: Cleaning up shader modules created locally before returning an error.
            unsafe {
                for &m in mods {
                    device.destroy_shader_module(m, None);
                }
            }
        };

        let geom_shader_module = create_module(
            device,
            &compose_geom_wgsl(),
            false,
            "vkCreateShaderModule(geom)",
        )?;
        created_modules.push(geom_shader_module);

        let tex_shader_module = match create_module(
            device,
            &compose_tex_wgsl(),
            false,
            "vkCreateShaderModule(tex)",
        ) {
            Ok(m) => {
                created_modules.push(m);
                m
            }
            Err(e) => {
                cleanup_modules(&created_modules);
                return Err(e);
            }
        };

        let shuffle_shader_module = match create_module(
            device,
            &compose_shuffle_wgsl(),
            false,
            "vkCreateShaderModule(shuffle)",
        ) {
            Ok(m) => {
                created_modules.push(m);
                m
            }
            Err(e) => {
                cleanup_modules(&created_modules);
                return Err(e);
            }
        };

        let (geom_dualsrc_module, tex_dualsrc_module, shuffle_dualsrc_module) = if dual_src_blend {
            let g = match create_module(
                device,
                &compose_dualsrc_wgsl(GS_GEOM_BODY_WGSL, "geom_shade_source"),
                true,
                "vkCreateShaderModule(geom_dualsrc)",
            ) {
                Ok(m) => {
                    created_modules.push(m);
                    m
                }
                Err(e) => {
                    cleanup_modules(&created_modules);
                    return Err(e);
                }
            };
            let t = match create_module(
                device,
                &compose_dualsrc_wgsl(GS_TEX_BODY_WGSL, "tex_shade_source"),
                true,
                "vkCreateShaderModule(tex_dualsrc)",
            ) {
                Ok(m) => {
                    created_modules.push(m);
                    m
                }
                Err(e) => {
                    cleanup_modules(&created_modules);
                    return Err(e);
                }
            };
            let s = match create_module(
                device,
                &compose_dualsrc_wgsl(GS_SHUFFLE_BODY_WGSL, "shuffle_shade_source"),
                true,
                "vkCreateShaderModule(shuffle_dualsrc)",
            ) {
                Ok(m) => {
                    created_modules.push(m);
                    m
                }
                Err(e) => {
                    cleanup_modules(&created_modules);
                    return Err(e);
                }
            };
            (Some(g), Some(t), Some(s))
        } else {
            (None, None, None)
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
                cleanup_modules(&created_modules);
                return Err(VulkanGsError::VkCall("vkCreateRenderPass", err));
            }
        };

        let bindings: [vk::DescriptorSetLayoutBinding<'_>; TOTAL_DESCRIPTOR_BINDINGS as usize] =
            core::array::from_fn(|i| {
                vk::DescriptorSetLayoutBinding::default()
                    .binding(i as u32)
                    .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
                    .descriptor_count(1)
                    .stage_flags(vk::ShaderStageFlags::FRAGMENT)
            });
        let dsl_info = vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings);
        // SAFETY: `device` is valid and `bindings` declares 8 static Vulkan 1.1 `SAMPLED_IMAGE`s.
        let tex_desc_set_layout =
            match unsafe { device.create_descriptor_set_layout(&dsl_info, None) } {
                Ok(l) => l,
                Err(err) => {
                    // SAFETY: Clean up `render_pass` and modules on failure.
                    unsafe { device.destroy_render_pass(render_pass, None) };
                    cleanup_modules(&created_modules);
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
        // SAFETY: `device` is valid and 72-byte push constant fits Vulkan 1.1's 128-byte minimum.
        let pipeline_layout = match unsafe { device.create_pipeline_layout(&layout_info, None) } {
            Ok(l) => l,
            Err(err) => {
                // SAFETY: Clean up already-created objects on failure.
                unsafe {
                    device.destroy_descriptor_set_layout(tex_desc_set_layout, None);
                    device.destroy_render_pass(render_pass, None);
                }
                cleanup_modules(&created_modules);
                return Err(VulkanGsError::VkCall("vkCreatePipelineLayout", err));
            }
        };

        // Create `VkPipelineCache` seeded with validated disk data; if the driver rejects the
        // initial blob, discard cleanly and fall back to an empty cache without failing init.
        let vk_pipeline_cache = {
            let seeded_info = vk::PipelineCacheCreateInfo::default().initial_data(&initial_data);
            // SAFETY: `device` is valid and `initial_data` remains alive during the call.
            match unsafe { device.create_pipeline_cache(&seeded_info, None) } {
                Ok(c) => c,
                Err(err) if !initial_data.is_empty() => {
                    tracing::warn!(
                        error = ?err,
                        "Vulkan driver rejected seeded VkPipelineCache blob; retrying empty"
                    );
                    loaded_from_disk = false;
                    loaded_bytes = 0;
                    discarded_reason = Some("driver rejected seeded cache blob");
                    let empty_info = vk::PipelineCacheCreateInfo::default();
                    // SAFETY: `device` is valid.
                    match unsafe { device.create_pipeline_cache(&empty_info, None) } {
                        Ok(c) => c,
                        Err(err2) => {
                            // SAFETY: Clean up already-created objects on failure.
                            unsafe {
                                device.destroy_pipeline_layout(pipeline_layout, None);
                                device.destroy_descriptor_set_layout(tex_desc_set_layout, None);
                                device.destroy_render_pass(render_pass, None);
                            }
                            cleanup_modules(&created_modules);
                            return Err(VulkanGsError::VkCall("vkCreatePipelineCache", err2));
                        }
                    }
                }
                Err(err) => {
                    // SAFETY: Clean up already-created objects on failure.
                    unsafe {
                        device.destroy_pipeline_layout(pipeline_layout, None);
                        device.destroy_descriptor_set_layout(tex_desc_set_layout, None);
                        device.destroy_render_pass(render_pass, None);
                    }
                    cleanup_modules(&created_modules);
                    return Err(VulkanGsError::VkCall("vkCreatePipelineCache", err));
                }
            }
        };

        Ok(Self {
            render_pass,
            tex_desc_set_layout,
            pipeline_layout,
            vk_pipeline_cache,
            cache_identity,
            cache_dirty: false,
            loaded_from_disk,
            loaded_bytes,
            saved_bytes: 0,
            discarded_reason,
            pipelines_compiled: 0,
            geom_shader_module,
            tex_shader_module,
            shuffle_shader_module,
            geom_dualsrc_module,
            tex_dualsrc_module,
            shuffle_dualsrc_module,
            pipelines: FxHashMap::default(),
        })
    }

    fn resolve_module_and_fs_entry(
        &self,
        variant: FragShaderVariant,
    ) -> Result<(vk::ShaderModule, &'static CStr), VulkanGsError> {
        match variant {
            FragShaderVariant::GeomFast => Ok((self.geom_shader_module, c"fs_main")),
            FragShaderVariant::GeomDiscard => Ok((self.geom_shader_module, c"fs_main_discard")),
            FragShaderVariant::GeomFeedback => Ok((self.geom_shader_module, c"fs_main_feedback")),
            FragShaderVariant::GeomDualSrc => Ok((
                self.geom_dualsrc_module.ok_or_else(|| {
                    VulkanGsError::ShaderCompile("dualSrcBlend not enabled".to_owned())
                })?,
                c"fs_main_dualsrc",
            )),
            FragShaderVariant::GeomDualSrcDiscard => Ok((
                self.geom_dualsrc_module.ok_or_else(|| {
                    VulkanGsError::ShaderCompile("dualSrcBlend not enabled".to_owned())
                })?,
                c"fs_main_dualsrc_discard",
            )),
            FragShaderVariant::TexFast => Ok((self.tex_shader_module, c"fs_main")),
            FragShaderVariant::TexDiscard => Ok((self.tex_shader_module, c"fs_main_discard")),
            FragShaderVariant::TexFeedback => Ok((self.tex_shader_module, c"fs_main_feedback")),
            FragShaderVariant::TexDualSrc => Ok((
                self.tex_dualsrc_module.ok_or_else(|| {
                    VulkanGsError::ShaderCompile("dualSrcBlend not enabled".to_owned())
                })?,
                c"fs_main_dualsrc",
            )),
            FragShaderVariant::TexDualSrcDiscard => Ok((
                self.tex_dualsrc_module.ok_or_else(|| {
                    VulkanGsError::ShaderCompile("dualSrcBlend not enabled".to_owned())
                })?,
                c"fs_main_dualsrc_discard",
            )),
            FragShaderVariant::ShuffleFast => Ok((self.shuffle_shader_module, c"fs_main")),
            FragShaderVariant::ShuffleDiscard => {
                Ok((self.shuffle_shader_module, c"fs_main_discard"))
            }
            FragShaderVariant::ShuffleFeedback => {
                Ok((self.shuffle_shader_module, c"fs_main_feedback"))
            }
            FragShaderVariant::ShuffleDualSrc => Ok((
                self.shuffle_dualsrc_module.ok_or_else(|| {
                    VulkanGsError::ShaderCompile("dualSrcBlend not enabled".to_owned())
                })?,
                c"fs_main_dualsrc",
            )),
            FragShaderVariant::ShuffleDualSrcDiscard => Ok((
                self.shuffle_dualsrc_module.ok_or_else(|| {
                    VulkanGsError::ShaderCompile("dualSrcBlend not enabled".to_owned())
                })?,
                c"fs_main_dualsrc_discard",
            )),
        }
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

        let (module, fs_entry) = self.resolve_module_and_fs_entry(key.shader_variant)?;
        let stages = [
            vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::VERTEX)
                .module(module)
                .name(c"vs_main"),
            vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::FRAGMENT)
                .module(module)
                .name(fs_entry),
        ];

        let binding = [vk::VertexInputBindingDescription::default()
            .binding(0)
            .stride(core::mem::size_of::<GsGpuVertex>() as u32)
            .input_rate(vk::VertexInputRate::VERTEX)];

        let attr_pos = vk::VertexInputAttributeDescription::default()
            .location(0)
            .binding(0)
            .format(vk::Format::R32G32_SFLOAT)
            .offset(core::mem::offset_of!(GsGpuVertex, pos_xy) as u32);
        let attr_z = vk::VertexInputAttributeDescription::default()
            .location(1)
            .binding(0)
            .format(vk::Format::R32_SFLOAT)
            .offset(core::mem::offset_of!(GsGpuVertex, z_ndc) as u32);
        let attr_rgba = vk::VertexInputAttributeDescription::default()
            .location(2)
            .binding(0)
            .format(vk::Format::R8G8B8A8_UNORM)
            .offset(core::mem::offset_of!(GsGpuVertex, rgba) as u32);
        let attr_stq = vk::VertexInputAttributeDescription::default()
            .location(3)
            .binding(0)
            .format(vk::Format::R32G32B32_SFLOAT)
            .offset(core::mem::offset_of!(GsGpuVertex, tex_stq) as u32);
        let attr_fog = vk::VertexInputAttributeDescription::default()
            .location(4)
            .binding(0)
            .format(vk::Format::R32_SFLOAT)
            .offset(core::mem::offset_of!(GsGpuVertex, fog) as u32);

        let tex_attrs = [attr_pos, attr_z, attr_rgba, attr_stq, attr_fog];
        let geom_attrs = [attr_pos, attr_z, attr_rgba, attr_fog];
        let attrs = if key.shader_variant.needs_tex_vertex_attr() {
            &tex_attrs[..]
        } else {
            &geom_attrs[..]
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

        let blend_state = match key.hw_blend {
            HwBlendMode::Disabled => vk::PipelineColorBlendAttachmentState::default()
                .blend_enable(false)
                .color_write_mask(write_mask),
            HwBlendMode::AddOneOne => vk::PipelineColorBlendAttachmentState::default()
                .blend_enable(true)
                .color_blend_op(vk::BlendOp::ADD)
                .src_color_blend_factor(vk::BlendFactor::ONE)
                .dst_color_blend_factor(vk::BlendFactor::ONE)
                .alpha_blend_op(vk::BlendOp::ADD)
                .src_alpha_blend_factor(vk::BlendFactor::ONE)
                .dst_alpha_blend_factor(vk::BlendFactor::ZERO)
                .color_write_mask(write_mask),
            HwBlendMode::RevSubOneOne => vk::PipelineColorBlendAttachmentState::default()
                .blend_enable(true)
                .color_blend_op(vk::BlendOp::REVERSE_SUBTRACT)
                .src_color_blend_factor(vk::BlendFactor::ONE)
                .dst_color_blend_factor(vk::BlendFactor::ONE)
                .alpha_blend_op(vk::BlendOp::ADD)
                .src_alpha_blend_factor(vk::BlendFactor::ONE)
                .dst_alpha_blend_factor(vk::BlendFactor::ZERO)
                .color_write_mask(write_mask),
            HwBlendMode::AddOneSrc1A => vk::PipelineColorBlendAttachmentState::default()
                .blend_enable(true)
                .color_blend_op(vk::BlendOp::ADD)
                .src_color_blend_factor(vk::BlendFactor::ONE)
                .dst_color_blend_factor(vk::BlendFactor::SRC1_ALPHA)
                .alpha_blend_op(vk::BlendOp::ADD)
                .src_alpha_blend_factor(vk::BlendFactor::ONE)
                .dst_alpha_blend_factor(vk::BlendFactor::ZERO)
                .color_write_mask(write_mask),
            HwBlendMode::AddOneInvSrc1A => vk::PipelineColorBlendAttachmentState::default()
                .blend_enable(true)
                .color_blend_op(vk::BlendOp::ADD)
                .src_color_blend_factor(vk::BlendFactor::ONE)
                .dst_color_blend_factor(vk::BlendFactor::ONE_MINUS_SRC1_ALPHA)
                .alpha_blend_op(vk::BlendOp::ADD)
                .src_alpha_blend_factor(vk::BlendFactor::ONE)
                .dst_alpha_blend_factor(vk::BlendFactor::ZERO)
                .color_write_mask(write_mask),
            HwBlendMode::SubOneSrc1A => vk::PipelineColorBlendAttachmentState::default()
                .blend_enable(true)
                .color_blend_op(vk::BlendOp::SUBTRACT)
                .src_color_blend_factor(vk::BlendFactor::ONE)
                .dst_color_blend_factor(vk::BlendFactor::SRC1_ALPHA)
                .alpha_blend_op(vk::BlendOp::ADD)
                .src_alpha_blend_factor(vk::BlendFactor::ONE)
                .dst_alpha_blend_factor(vk::BlendFactor::ZERO)
                .color_write_mask(write_mask),
            HwBlendMode::RevSubOneSrc1A => vk::PipelineColorBlendAttachmentState::default()
                .blend_enable(true)
                .color_blend_op(vk::BlendOp::REVERSE_SUBTRACT)
                .src_color_blend_factor(vk::BlendFactor::ONE)
                .dst_color_blend_factor(vk::BlendFactor::SRC1_ALPHA)
                .alpha_blend_op(vk::BlendOp::ADD)
                .src_alpha_blend_factor(vk::BlendFactor::ONE)
                .dst_alpha_blend_factor(vk::BlendFactor::ZERO)
                .color_write_mask(write_mask),
        };
        let blend_attachment = [blend_state];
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

        // SAFETY: All referenced descriptors, shader modules, `vk_pipeline_cache`,
        // `pipeline_layout`, and `render_pass` are valid and owned by `self`.
        let pipes =
            unsafe { device.create_graphics_pipelines(self.vk_pipeline_cache, &create_info, None) }
                .map_err(|(_, err)| VulkanGsError::VkCall("vkCreateGraphicsPipelines", err))?;

        let pipe = pipes[0];
        self.pipelines.insert(key, pipe);
        self.pipelines_compiled = self.pipelines_compiled.saturating_add(1);
        self.cache_dirty = true;
        Ok(pipe)
    }

    /// Persist the driver's `VkPipelineCache` blob atomically to `path` when dirty (or `force`).
    ///
    /// Called only on explicit `save_pipeline_cache()` or `Drop` (never inside hot `flush()`).
    pub fn save_to_disk(
        &mut self,
        device: &ash::Device,
        path: &std::path::Path,
        force: bool,
    ) -> std::io::Result<usize> {
        if !force && !self.cache_dirty {
            return Ok(0);
        }
        // SAFETY: `device` and `vk_pipeline_cache` are valid and single-thread owned.
        let data = unsafe { device.get_pipeline_cache_data(self.vk_pipeline_cache) }
            .map_err(|err| std::io::Error::other(format!("vkGetPipelineCacheData: {err:?}")))?;
        if data.is_empty() || data.len() > MAX_PIPELINE_CACHE_BYTES {
            return Ok(0);
        }
        let written = save_pipeline_cache_atomic(path, self.cache_identity, &data)?;
        self.saved_bytes = written;
        self.cache_dirty = false;
        Ok(written)
    }

    pub fn destroy(&mut self, device: &ash::Device) {
        // SAFETY: Caller ensures GPU is idle before destroying pipelines, cache, layouts, render pass, modules.
        unsafe {
            for (_, pipe) in self.pipelines.drain() {
                device.destroy_pipeline(pipe, None);
            }
            device.destroy_pipeline_cache(self.vk_pipeline_cache, None);
            device.destroy_pipeline_layout(self.pipeline_layout, None);
            device.destroy_descriptor_set_layout(self.tex_desc_set_layout, None);
            device.destroy_render_pass(self.render_pass, None);
            if let Some(m) = self.shuffle_dualsrc_module.take() {
                device.destroy_shader_module(m, None);
            }
            if let Some(m) = self.tex_dualsrc_module.take() {
                device.destroy_shader_module(m, None);
            }
            if let Some(m) = self.geom_dualsrc_module.take() {
                device.destroy_shader_module(m, None);
            }
            device.destroy_shader_module(self.shuffle_shader_module, None);
            device.destroy_shader_module(self.tex_shader_module, None);
            device.destroy_shader_module(self.geom_shader_module, None);
        }
    }
}

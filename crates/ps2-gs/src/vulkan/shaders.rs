//! Pure-Rust WGSL -> SPIR-V shader composition & compilation via `naga` (zero C++/CMake/`shaderc`).
//!
//! Composes single-source `gs_frag_common.wgsl` with geometry (`gs_geom.wgsl`), textured
//! (`gs_tex.wgsl`), and channel-shuffle (`gs_shuffle.wgsl`) bodies, plus optional
//! `dual_source_blending` entry-point modules compiled ONLY when `VulkanCaps::dual_src_blend` is true.

use naga::back::spv;
use naga::front::wgsl;
use naga::valid::{Capabilities, ValidationFlags, Validator};

use super::VulkanGsError;

/// Shared PS2 fragment stages (`SCANMSK`, `FGE`, `ATE`, `DATE`, `ALPHA`/`PABE`, `DTHE`/`DIMX`, `COLCLAMP`, `FBA`, `FBMSK`).
pub const GS_FRAG_COMMON_WGSL: &str = include_str!("gs_frag_common.wgsl");

/// Non-textured GS shader body (`vs_main`, `fs_main`, `fs_main_discard`, `fs_main_feedback`).
pub const GS_GEOM_BODY_WGSL: &str = include_str!("gs_geom.wgsl");

/// Textured GS shader body (`7` mip bindings + `dst_snap`).
pub const GS_TEX_BODY_WGSL: &str = include_str!("gs_tex.wgsl");

/// GPU Shader-Folded Channel Shuffle body (`PSMT8H`, `PSMT8`, `PSMCT16` over 32-bit `ColorTarget`).
pub const GS_SHUFFLE_BODY_WGSL: &str = include_str!("gs_shuffle.wgsl");

/// Shared dual-source output helper appended only to `*_dualsrc` shader modules (`H1` / Guardrail #2).
const DUAL_SRC_HEADER_WGSL: &str = "enable dual_source_blending;\n";

const DUAL_SRC_FOOTER_TEMPLATE: &str = r#"
struct DualSrcOutput {
    @location(0) @blend_src(0) col0: vec4<f32>,
    @location(0) @blend_src(1) col1: vec4<f32>,
};

fn frag_finish_dualsrc(src_rgb: vec3<u32>, src_a: u32) -> DualSrcOutput {
    let a_sel = pc.alpha_spec & 3u;
    let c_sel = (pc.alpha_spec >> 4u) & 3u;
    let fix_val = (pc.alpha_spec >> 8u) & 0xFFu;
    let c_val = select(fix_val, src_a, c_sel == 0u);
    let w = f32(c_val) * (1.0 / 128.0);
    let submode = (pc.frag_flags >> 21u) & 7u;

    // Integer-quantize `col0` toward the PS2 `>> 7` floor direction so 8-bit UNORM ROP
    // quantization of both `col0` and `src1.a` never stacks into a ±2 LSB error:
    // - `CsFloatScaled` (`a_sel == 0` -> `+Cs*w`): floor `(Cs * C) >> 7`
    // - `CsFloatScaled` (`a_sel == 1` -> `Cd*w - Cs*w`): ceil `(Cs * C + 127) >> 7`
    // - `CsInvScaled` (`Cs*(1-w) + Cd*w`): floor `(Cs * (128 - C)) >> 7`
    var col0_u32: vec3<u32>;
    if (submode == 2u) {
        let bias = select(0u, 127u, a_sel == 1u);
        col0_u32 = (src_rgb * c_val + vec3<u32>(bias)) >> vec3<u32>(7u);
    } else if (submode == 3u) {
        col0_u32 = (src_rgb * (128u - c_val)) >> vec3<u32>(7u);
    } else if (submode == 4u) {
        col0_u32 = src_rgb;
    } else {
        col0_u32 = vec3<u32>(0u);
    }

    let out_a = f32(frag_apply_fba(src_a)) * (1.0 / 255.0);
    var out: DualSrcOutput;
    out.col0 = vec4<f32>(vec3<f32>(col0_u32) * (1.0 / 255.0), out_a);
    out.col1 = vec4<f32>(0.0, 0.0, 0.0, w);
    return out;
}

@fragment
fn fs_main_dualsrc(in: VsOutput) -> DualSrcOutput {
    let src = __SHADE_FN__(in);
    return frag_finish_dualsrc(src.rgb, src.a);
}

@fragment
fn fs_main_dualsrc_discard(in: VsOutput) -> DualSrcOutput {
    let py = u32(in.clip_pos.y);
    if (frag_scanmsk_rejects(py)) {
        discard;
    }
    let src = __SHADE_FN__(in);
    if (frag_ate_should_discard(src.a)) {
        discard;
    }
    return frag_finish_dualsrc(src.rgb, src.a);
}
"#;

/// Compose full WGSL source for the non-textured single-output module.
pub fn compose_geom_wgsl() -> String {
    format!("{GS_FRAG_COMMON_WGSL}\n{GS_GEOM_BODY_WGSL}")
}

/// Compose full WGSL source for the textured single-output module.
pub fn compose_tex_wgsl() -> String {
    format!("{GS_FRAG_COMMON_WGSL}\n{GS_TEX_BODY_WGSL}")
}

/// Compose full WGSL source for the GPU Channel Shuffle single-output module.
pub fn compose_shuffle_wgsl() -> String {
    format!("{GS_FRAG_COMMON_WGSL}\n{GS_SHUFFLE_BODY_WGSL}")
}

/// Compose full WGSL source for a dual-source-blending variant (`enable dual_source_blending;`).
pub fn compose_dualsrc_wgsl(body: &str, shade_fn: &str) -> String {
    let footer = DUAL_SRC_FOOTER_TEMPLATE.replace("__SHADE_FN__", shade_fn);
    format!("{DUAL_SRC_HEADER_WGSL}\n{GS_FRAG_COMMON_WGSL}\n{body}\n{footer}")
}

/// Compute a deterministic 64-bit FNV-1a digest over every WGSL shader source and ABI parameter
/// used to compile Vulkan graphics pipelines, invalidating stale on-disk `VkPipelineCache` blobs
/// automatically whenever any shader source or push-constant layout changes.
pub fn compute_shader_bundle_hash(dual_src_blend: bool, push_const_size: usize) -> u64 {
    const FNV_OFFSET: u64 = 0xCBF2_9CE4_8422_2325;
    const FNV_PRIME: u64 = 0x0000_0100_0000_01B3;
    let mut h = FNV_OFFSET;
    let mut feed = |bytes: &[u8]| {
        for &b in bytes {
            h ^= u64::from(b);
            h = h.wrapping_mul(FNV_PRIME);
        }
        // Domain separator between slices.
        h ^= 0xFF;
        h = h.wrapping_mul(FNV_PRIME);
    };
    feed(b"ps2-gs-shaders-v1");
    feed(GS_FRAG_COMMON_WGSL.as_bytes());
    feed(GS_GEOM_BODY_WGSL.as_bytes());
    feed(GS_TEX_BODY_WGSL.as_bytes());
    feed(GS_SHUFFLE_BODY_WGSL.as_bytes());
    feed(DUAL_SRC_HEADER_WGSL.as_bytes());
    feed(DUAL_SRC_FOOTER_TEMPLATE.as_bytes());
    feed(&[u8::from(dual_src_blend)]);
    feed(&(push_const_size as u64).to_le_bytes());
    h
}

/// Compile a WGSL source string into Vulkan 1.1 SPIR-V 1.3.
///
/// Explicitly disables `ADJUST_COORDINATE_SPACE` so Vulkan clip-space `+Y` points downward
/// (matching PS2 GS screen coordinates without a hidden Y-inversion).
pub fn compile_wgsl_to_spirv(
    wgsl_source: &str,
    dual_source_blending: bool,
) -> Result<Vec<u32>, VulkanGsError> {
    let module = wgsl::parse_str(wgsl_source)
        .map_err(|err| VulkanGsError::ShaderCompile(err.to_string()))?;

    let mut caps = Capabilities::IMMEDIATES;
    if dual_source_blending {
        caps |= Capabilities::DUAL_SOURCE_BLENDING;
    }
    let mut validator = Validator::new(ValidationFlags::all(), caps);
    let info = validator
        .validate(&module)
        .map_err(|err| VulkanGsError::ShaderCompile(err.to_string()))?;

    let options = spv::Options {
        lang_version: (1, 3),
        flags: spv::WriterFlags::LABEL_VARYINGS | spv::WriterFlags::CLAMP_FRAG_DEPTH,
        ..spv::Options::default()
    };

    spv::write_vec(&module, &info, &options, None)
        .map_err(|err| VulkanGsError::ShaderCompile(err.to_string()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_single_and_dual_source_wgsl_modules_compile_to_valid_spirv() {
        let geom = compile_wgsl_to_spirv(&compose_geom_wgsl(), false).expect("geom SPIR-V");
        assert!(geom.len() > 64);
        assert_eq!(geom[0], 0x0723_0203);

        let tex = compile_wgsl_to_spirv(&compose_tex_wgsl(), false).expect("tex SPIR-V");
        assert!(tex.len() > 128);
        assert_eq!(tex[0], 0x0723_0203);

        let shuf = compile_wgsl_to_spirv(&compose_shuffle_wgsl(), false).expect("shuffle SPIR-V");
        assert!(shuf.len() > 128);
        assert_eq!(shuf[0], 0x0723_0203);

        let geom_ds = compile_wgsl_to_spirv(
            &compose_dualsrc_wgsl(GS_GEOM_BODY_WGSL, "geom_shade_source"),
            true,
        )
        .expect("geom dualsrc SPIR-V");
        assert!(geom_ds.len() > 64);
        assert_eq!(geom_ds[0], 0x0723_0203);

        let tex_ds = compile_wgsl_to_spirv(
            &compose_dualsrc_wgsl(GS_TEX_BODY_WGSL, "tex_shade_source"),
            true,
        )
        .expect("tex dualsrc SPIR-V");
        assert!(tex_ds.len() > 128);
        assert_eq!(tex_ds[0], 0x0723_0203);

        let shuf_ds = compile_wgsl_to_spirv(
            &compose_dualsrc_wgsl(GS_SHUFFLE_BODY_WGSL, "shuffle_shade_source"),
            true,
        )
        .expect("shuffle dualsrc SPIR-V");
        assert!(shuf_ds.len() > 128);
        assert_eq!(shuf_ds[0], 0x0723_0203);
    }
}

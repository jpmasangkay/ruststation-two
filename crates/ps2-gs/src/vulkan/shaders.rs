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
    let c_sel = (pc.alpha_spec >> 4u) & 3u;
    let fix_val = (pc.alpha_spec >> 8u) & 0xFFu;
    let c_val = select(fix_val, src_a, c_sel == 0u);
    let w = f32(c_val) * (1.0 / 128.0);
    let cs_f = vec3<f32>(src_rgb) * (1.0 / 255.0);
    let submode = (pc.frag_flags >> 21u) & 7u;

    var col0_rgb: vec3<f32>;
    if (submode == 2u) {
        // `CsFloatScaled`: multiplied ONCE by `w` (e.g. SrcOver `Cs*w + Cd*(1-w)`).
        col0_rgb = cs_f * w;
    } else if (submode == 3u) {
        // `CsInvScaled`: `Cs*(1-w) + Cd*w`.
        col0_rgb = cs_f * (1.0 - w);
    } else if (submode == 4u) {
        // `CsUnscaled`: `Cs + Cd*w` or `Cs - Cd*w`.
        col0_rgb = cs_f;
    } else {
        // `ZeroSrc`: `Cd*w` or `Cd*(1-w)`.
        col0_rgb = vec3<f32>(0.0);
    }

    let out_a = f32(frag_apply_fba(src_a)) * (1.0 / 255.0);
    var out: DualSrcOutput;
    out.col0 = vec4<f32>(col0_rgb, out_a);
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

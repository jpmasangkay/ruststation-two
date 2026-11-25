//! Pure-Rust WGSL -> SPIR-V shader compilation via `naga` (zero C++/CMake/`shaderc` deps).

use naga::back::spv;
use naga::front::wgsl;
use naga::valid::{Capabilities, ValidationFlags, Validator};

use super::VulkanGsError;

/// Core non-textured Phase 4 Step 1 GS geometry shader (`vs_main` + `fs_main`).
pub const GS_GEOM_WGSL: &str = include_str!("gs_geom.wgsl");

/// Phase 4 Step 2 textured GS shader (`vs_main` + `fs_main`, 7 mip bindings + exact PS2 filtering).
pub const GS_TEX_WGSL: &str = include_str!("gs_tex.wgsl");

/// Compile a WGSL source string containing vertex/fragment entry points into Vulkan 1.1 SPIR-V 1.3.
///
/// Explicitly disables `ADJUST_COORDINATE_SPACE` so Vulkan clip-space `+Y` points downward
/// (matching PS2 GS screen coordinates without a hidden Y-inversion).
pub fn compile_wgsl_to_spirv(wgsl_source: &str) -> Result<Vec<u32>, VulkanGsError> {
    let module = wgsl::parse_str(wgsl_source)
        .map_err(|err| VulkanGsError::ShaderCompile(err.to_string()))?;

    let mut validator = Validator::new(ValidationFlags::all(), Capabilities::IMMEDIATES);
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
    fn gs_geom_wgsl_compiles_to_valid_spirv_magic() {
        let words = compile_wgsl_to_spirv(GS_GEOM_WGSL).expect("WGSL compiles to SPIR-V");
        assert!(words.len() > 16, "SPIR-V output should be non-trivial");
        assert_eq!(words[0], 0x0723_0203, "expected SPIR-V magic number");
    }

    #[test]
    fn gs_tex_wgsl_compiles_to_valid_spirv_magic() {
        let words = compile_wgsl_to_spirv(GS_TEX_WGSL).expect("gs_tex.wgsl compiles to SPIR-V");
        assert!(
            words.len() > 64,
            "textured SPIR-V output should be non-trivial"
        );
        assert_eq!(words[0], 0x0723_0203, "expected SPIR-V magic number");
    }
}

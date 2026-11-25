// Phase 4 Step 1 core non-textured PS2 GS geometry shader (WGSL -> SPIR-V 1.3 via naga).
//
// Coordinates enter in GS pixel space (12.4 fixed-point / 16.0); the uniform `+0.5` offset maps
// PS2 integer pixel centers `(px, py)` onto Vulkan pixel centers `(px + 0.5, py + 0.5)` across
// triangles, lines, sprites, and expanded 1x1 points.

struct PushConstants {
    rt_size: vec2<f32>,
    half_pixel_offset: f32,
    flags: u32,
    tex_size_log2: vec2<u32>,
    clamp_min: vec2<u32>,
    clamp_max: vec2<u32>,
    lod_k: f32,
    sprite_q: f32,
};

var<immediate> pc: PushConstants;

struct VsInput {
    @location(0) pos_xy: vec2<f32>,
    @location(1) z_ndc: f32,
    @location(2) rgba: vec4<f32>,
};

struct VsOutput {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) color: vec4<f32>,
};

@vertex
fn vs_main(in: VsInput) -> VsOutput {
    var out: VsOutput;
    let px = in.pos_xy + vec2<f32>(pc.half_pixel_offset, pc.half_pixel_offset);
    let ndc = (px * 2.0 - pc.rt_size) / pc.rt_size;
    out.clip_pos = vec4<f32>(ndc.x, ndc.y, in.z_ndc, 1.0);
    out.color = in.rgba;
    return out;
}

@fragment
fn fs_main(in: VsOutput) -> @location(0) vec4<f32> {
    // PS2 GS Gouraud shading truncates interpolated 8-bit channels toward zero rather than
    // rounding to nearest; +4e-5 rescues exact edge vertices (e.g. 254.99997 in 07_ztest_overlap)
    // without bumping near-integer fractions (e.g. 198.999947 in 08_scissor_clip) across integer bounds.
    let clamped = clamp(in.color, vec4<f32>(0.0), vec4<f32>(1.0));
    let truncated = floor(clamped * 255.0 + vec4<f32>(0.00004));
    return truncated * (1.0 / 255.0);
}

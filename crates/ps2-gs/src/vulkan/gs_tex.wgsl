// Phase 4 Step 2 textured PS2 GS shader (WGSL -> SPIR-V 1.3 via naga, Vulkan 1.1 core).
//
// Matches `crates/ps2-gs/src/texture.rs` (`G-017`..`G-022`, `G-030`..`G-033`):
// - 7 static `texture_2d<f32>` mip-level bindings (`@group(0) @binding(0..=6)`) accessed via
//   `textureLoad` (`OpImageFetch`, zero Vulkan 1.2 descriptor indexing, zero VkSampler rounding).
// - Screen-space linear interpolation (`@interpolate(linear)` with `clip_pos.w = 1.0`) and
//   per-fragment `S/Q, T/Q` division (plus pre-divided linear `Sprite` `ST/Q` + constant `v1.q`).
// - Exact integer `CLAMP_1/2` (4 modes + per-mip `>> level`), 4-bit `-0.5`-shifted post-CLUT
//   bilinear (`>> 8` floor), exact `LOD = log2(1/|Q|) * 2^L + K` (`LOD <= 0.0 -> MMAG`),
//   all 6 `MMIN` modes (`>> 4` trilinear floor), and integer `TFX 0..=3` x `TCC 0/1`.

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

@group(0) @binding(0) var tex_mip0: texture_2d<f32>;
@group(0) @binding(1) var tex_mip1: texture_2d<f32>;
@group(0) @binding(2) var tex_mip2: texture_2d<f32>;
@group(0) @binding(3) var tex_mip3: texture_2d<f32>;
@group(0) @binding(4) var tex_mip4: texture_2d<f32>;
@group(0) @binding(5) var tex_mip5: texture_2d<f32>;
@group(0) @binding(6) var tex_mip6: texture_2d<f32>;

struct VsInput {
    @location(0) pos_xy: vec2<f32>,
    @location(1) z_ndc: f32,
    @location(2) rgba: vec4<f32>,
    @location(3) tex_stq: vec3<f32>,
};

struct VsOutput {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) color: vec4<f32>,
    @location(1) @interpolate(linear) tex_stq: vec3<f32>,
};

@vertex
fn vs_main(in: VsInput) -> VsOutput {
    var out: VsOutput;
    let px = in.pos_xy + vec2<f32>(pc.half_pixel_offset, pc.half_pixel_offset);
    let ndc = (px * 2.0 - pc.rt_size) / pc.rt_size;
    out.clip_pos = vec4<f32>(ndc.x, ndc.y, in.z_ndc, 1.0);
    out.color = in.rgba;
    out.tex_stq = in.tex_stq;
    return out;
}

fn sanitize_q(q: f32) -> f32 {
    let exp = (bitcast<u32>(q) >> 23u) & 0xFFu;
    let is_bad = (q == 0.0) || (exp == 0xFFu);
    return select(q, 1.0, is_bad);
}

fn to_fp4_clamped(tex_coord: f32) -> i32 {
    let exp = (bitcast<u32>(tex_coord) >> 23u) & 0xFFu;
    if (exp == 0xFFu) {
        return 0;
    }
    let scaled = floor(tex_coord * 16.0 + 0.0001);
    return i32(clamp(scaled, -1048576.0, 1048576.0));
}

fn apply_clamp_coord(coord: i32, tex_size: u32, mode: u32, min_val: u32, max_val: u32) -> i32 {
    let mask = i32(tex_size) - 1;
    switch (mode & 3u) {
        case 0u: { // REPEAT
            return coord & mask;
        }
        case 1u: { // CLAMP
            return clamp(coord, 0, mask);
        }
        case 2u: { // REGION_CLAMP (safe even if min_val > max_val, matching texture.rs)
            let lo = i32(min_val);
            let hi = i32(max_val);
            let floor_lo = max(coord, lo);
            let clamped = min(hi, floor_lo);
            return clamped & mask;
        }
        default: { // REGION_REPEAT
            return ((coord & i32(min_val)) | i32(max_val)) & mask;
        }
    }
}

fn fetch_mip_texel(lvl: u32, u: i32, v: i32) -> vec4<u32> {
    let coord = vec2<i32>(u, v);
    var sample: vec4<f32>;
    switch (lvl) {
        case 0u: { sample = textureLoad(tex_mip0, coord, 0); }
        case 1u: { sample = textureLoad(tex_mip1, coord, 0); }
        case 2u: { sample = textureLoad(tex_mip2, coord, 0); }
        case 3u: { sample = textureLoad(tex_mip3, coord, 0); }
        case 4u: { sample = textureLoad(tex_mip4, coord, 0); }
        case 5u: { sample = textureLoad(tex_mip5, coord, 0); }
        default: { sample = textureLoad(tex_mip6, coord, 0); }
    }
    return vec4<u32>(round(clamp(sample, vec4<f32>(0.0), vec4<f32>(1.0)) * 255.0));
}

fn fetch_clamped_level_texel(lvl: u32, iu: i32, iv: i32) -> vec4<u32> {
    let tw = min(pc.tex_size_log2.x, 10u);
    let th = min(pc.tex_size_log2.y, 10u);
    let mip_w = max((1u << tw) >> lvl, 1u);
    let mip_h = max((1u << th) >> lvl, 1u);
    let wms = (pc.flags >> 15u) & 3u;
    let wmt = (pc.flags >> 17u) & 3u;
    let u = apply_clamp_coord(iu, mip_w, wms, pc.clamp_min.x >> lvl, pc.clamp_max.x >> lvl);
    let v = apply_clamp_coord(iv, mip_h, wmt, pc.clamp_min.y >> lvl, pc.clamp_max.y >> lvl);
    return fetch_mip_texel(lvl, u, v);
}

fn sample_level_nearest(lvl: u32, fst: u32, u_in: f32, v_in: f32) -> vec4<u32> {
    let tw = min(pc.tex_size_log2.x, 10u);
    let th = min(pc.tex_size_log2.y, 10u);
    var iu: i32;
    var iv: i32;
    if (fst != 0u) {
        let u_fp = i32(floor(u_in + 0.0001));
        let v_fp = i32(floor(v_in + 0.0001));
        let u_shift = min(lvl, tw);
        let v_shift = min(lvl, th);
        iu = (u_fp >> u_shift) >> 4u;
        iv = (v_fp >> v_shift) >> 4u;
    } else {
        let mip_w = max((1u << tw) >> lvl, 1u);
        let mip_h = max((1u << th) >> lvl, 1u);
        iu = i32(floor(u_in * f32(mip_w) + 0.00001));
        iv = i32(floor(v_in * f32(mip_h) + 0.00001));
    }
    return fetch_clamped_level_texel(lvl, iu, iv);
}

fn bilinear_blend_4bit(
    c00: vec4<u32>,
    c10: vec4<u32>,
    c01: vec4<u32>,
    c11: vec4<u32>,
    uf: u32,
    vf: u32,
) -> vec4<u32> {
    let u1 = uf & 15u;
    let u0 = 16u - u1;
    let v1 = vf & 15u;
    let v0 = 16u - v1;
    let acc = (u0 * v0) * c00 + (u1 * v0) * c10 + (u0 * v1) * c01 + (u1 * v1) * c11;
    return acc >> vec4<u32>(8u);
}

fn trilinear_blend_4bit(c0: vec4<u32>, c1: vec4<u32>, lf: u32) -> vec4<u32> {
    let w1 = lf & 15u;
    let w0 = 16u - w1;
    return (w0 * c0 + w1 * c1) >> vec4<u32>(4u);
}

fn sample_level_bilinear(lvl: u32, fst: u32, u_in: f32, v_in: f32) -> vec4<u32> {
    let tw = min(pc.tex_size_log2.x, 10u);
    let th = min(pc.tex_size_log2.y, 10u);
    var u_fp_l: i32;
    var v_fp_l: i32;
    if (fst != 0u) {
        let u_fp = i32(floor(u_in + 0.0001));
        let v_fp = i32(floor(v_in + 0.0001));
        let u_shift = min(lvl, tw);
        let v_shift = min(lvl, th);
        u_fp_l = u_fp >> u_shift;
        v_fp_l = v_fp >> v_shift;
    } else {
        let mip_w = max((1u << tw) >> lvl, 1u);
        let mip_h = max((1u << th) >> lvl, 1u);
        u_fp_l = to_fp4_clamped(u_in * f32(mip_w));
        v_fp_l = to_fp4_clamped(v_in * f32(mip_h));
    }

    // Signed i32 `-8` shift + arithmetic `>> 4u` / `& 15` match `div_euclid(16)` / `rem_euclid(16)`
    // even across negative coordinates (e.g. `u_fp_l = 0 -> u_sh = -8 -> u0 = -1, uf = 8`).
    let u_sh: i32 = u_fp_l - 8;
    let v_sh: i32 = v_fp_l - 8;
    let u0: i32 = u_sh >> 4u;
    let v0: i32 = v_sh >> 4u;
    let u1: i32 = u0 + 1;
    let v1: i32 = v0 + 1;
    let uf: u32 = u32(u_sh & 15);
    let vf: u32 = u32(v_sh & 15);

    let c00 = fetch_clamped_level_texel(lvl, u0, v0);
    let c10 = fetch_clamped_level_texel(lvl, u1, v0);
    let c01 = fetch_clamped_level_texel(lvl, u0, v1);
    let c11 = fetch_clamped_level_texel(lvl, u1, v1);
    return bilinear_blend_4bit(c00, c10, c01, c11, uf, vf);
}

fn compute_lod(q_for_lod: f32, lcm: u32, lod_l: u32) -> f32 {
    if (lcm != 0u) {
        return pc.lod_k;
    }
    let q_abs = abs(sanitize_q(q_for_lod));
    let inv_q = 1.0 / q_abs;
    let inv_exp = (bitcast<u32>(inv_q) >> 23u) & 0xFFu;
    let log_term = select(-log2(q_abs), log2(inv_q), inv_exp != 0xFFu);
    let scale = f32(1u << (lod_l & 3u));
    return log_term * scale + pc.lod_k;
}

fn sample_texture(fst: u32, u_in: f32, v_in: f32, q_lod: f32) -> vec4<u32> {
    let mmag = (pc.flags >> 6u) & 1u;
    let mmin = (pc.flags >> 7u) & 7u;

    if (mmag == 0u && mmin == 0u) {
        return sample_level_nearest(0u, fst, u_in, v_in);
    }

    let lcm = (pc.flags >> 5u) & 1u;
    let lod_l = (pc.flags >> 13u) & 3u;
    let q_eff = select(q_lod, 1.0, fst != 0u);
    let lod = compute_lod(q_eff, lcm, lod_l);

    if (lod <= 0.0) {
        if (mmag != 0u) {
            return sample_level_bilinear(0u, fst, u_in, v_in);
        }
        return sample_level_nearest(0u, fst, u_in, v_in);
    }

    let mxl = min((pc.flags >> 10u) & 7u, 6u);
    let lod_clamped = clamp(lod, 0.0, f32(mxl));

    switch (mmin) {
        case 0u: {
            return sample_level_nearest(0u, fst, u_in, v_in);
        }
        case 1u: {
            return sample_level_bilinear(0u, fst, u_in, v_in);
        }
        case 2u: {
            let lvl = min(u32(floor(lod_clamped)), mxl);
            return sample_level_nearest(lvl, fst, u_in, v_in);
        }
        case 3u: {
            let lod_fp = u32(floor(lod_clamped * 16.0));
            let l0 = min(lod_fp >> 4u, mxl);
            let l1 = min(l0 + 1u, mxl);
            let lf = lod_fp & 15u;
            let c0 = sample_level_nearest(l0, fst, u_in, v_in);
            if (l0 == l1 || lf == 0u) {
                return c0;
            }
            let c1 = sample_level_nearest(l1, fst, u_in, v_in);
            return trilinear_blend_4bit(c0, c1, lf);
        }
        case 4u: {
            let lvl = min(u32(floor(lod_clamped)), mxl);
            return sample_level_bilinear(lvl, fst, u_in, v_in);
        }
        case 5u: {
            let lod_fp = u32(floor(lod_clamped * 16.0));
            let l0 = min(lod_fp >> 4u, mxl);
            let l1 = min(l0 + 1u, mxl);
            let lf = lod_fp & 15u;
            let c0 = sample_level_bilinear(l0, fst, u_in, v_in);
            if (l0 == l1 || lf == 0u) {
                return c0;
            }
            let c1 = sample_level_bilinear(l1, fst, u_in, v_in);
            return trilinear_blend_4bit(c0, c1, lf);
        }
        default: {
            return sample_level_nearest(0u, fst, u_in, v_in);
        }
    }
}

fn apply_tfx(vc: vec4<u32>, tc: vec4<u32>, tfx: u32, tcc: u32) -> vec4<u32> {
    switch (tfx & 3u) {
        case 0u: { // Modulate
            let rgb = min((vc.rgb * tc.rgb) >> vec3<u32>(7u), vec3<u32>(255u));
            let a = select(vc.a, min((vc.a * tc.a) >> 7u, 255u), tcc != 0u);
            return vec4<u32>(rgb, a);
        }
        case 1u: { // Decal
            let a = select(vc.a, tc.a, tcc != 0u);
            return vec4<u32>(tc.rgb, a);
        }
        case 2u: { // Highlight
            let rgb = min(((vc.rgb * tc.rgb) >> vec3<u32>(7u)) + vec3<u32>(vc.a), vec3<u32>(255u));
            let a = select(vc.a, min(tc.a + vc.a, 255u), tcc != 0u);
            return vec4<u32>(rgb, a);
        }
        default: { // Highlight2
            let rgb = min(((vc.rgb * tc.rgb) >> vec3<u32>(7u)) + vec3<u32>(vc.a), vec3<u32>(255u));
            let a = select(vc.a, tc.a, tcc != 0u);
            return vec4<u32>(rgb, a);
        }
    }
}

@fragment
fn fs_main(in: VsOutput) -> @location(0) vec4<f32> {
    let clamped_v = clamp(in.color, vec4<f32>(0.0), vec4<f32>(1.0));
    let vc = vec4<u32>(floor(clamped_v * 255.0 + vec4<f32>(0.00004)));

    let fst = (pc.flags >> 1u) & 1u;
    let is_sprite_stq = (pc.flags >> 19u) & 1u;
    var u_in: f32;
    var v_in: f32;
    var q_lod: f32;

    if (fst != 0u) {
        u_in = in.tex_stq.x;
        v_in = in.tex_stq.y;
        q_lod = 1.0;
    } else if (is_sprite_stq != 0u) {
        u_in = in.tex_stq.x;
        v_in = in.tex_stq.y;
        q_lod = pc.sprite_q;
    } else {
        let q_eff = sanitize_q(in.tex_stq.z);
        u_in = in.tex_stq.x / q_eff;
        v_in = in.tex_stq.y / q_eff;
        q_lod = q_eff;
    }

    let tc = sample_texture(fst, u_in, v_in, q_lod);
    let tfx = (pc.flags >> 3u) & 3u;
    let tcc = (pc.flags >> 2u) & 1u;
    let out_u32 = apply_tfx(vc, tc, tfx, tcc);
    return vec4<f32>(out_u32) * (1.0 / 255.0);
}

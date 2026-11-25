// Phase 4 Step 3 GPU Shader-Folded Channel Shuffle shader body (prefixed with `gs_frag_common.wgsl`).
//
// Samples a GPU-resident 32-bit `ColorTarget` (`@binding(0)`) aliased as `PSMT8H`, `PSMT8`, or
// `PSMCT16` with zero CPU readbacks (`@binding(1)` holds the active `256x1` RGBA8 CLUT for
// `PSMT8H`/`PSMT8`, and `@binding(7)` holds `dst_snap` for feedback draws).
//
// Exact bijective inverse swizzle tables match `crates/ps2-gs/src/vram.rs` (`BLOCK_32`, `BLOCK_16`,
// `COL_32`, `COL_16`, `T8_WORD_TABLE`).

@group(0) @binding(0) var src_rt: texture_2d<f32>;
@group(0) @binding(1) var clut_tex: texture_2d<f32>;
@group(0) @binding(7) var dst_snap: texture_2d<f32>;

// `BLOCK_T8` (`4 rows x 8 cols`, indexed by `(ly / 16) * 8 + (lx / 16)`) matching `vram.rs::BLOCK_32`.
const BLOCK_T8: array<u32, 32> = array<u32, 32>(
     0u,  1u,  4u,  5u, 16u, 17u, 20u, 21u,
     2u,  3u,  6u,  7u, 18u, 19u, 22u, 23u,
     8u,  9u, 12u, 13u, 24u, 25u, 28u, 29u,
    10u, 11u, 14u, 15u, 26u, 27u, 30u, 31u,
);

// `BLOCK_16` (`8 rows x 4 cols`, indexed by `(ly / 8) * 4 + (lx / 16)`) matching `vram.rs::BLOCK_16`.
const BLOCK_16: array<u32, 32> = array<u32, 32>(
     0u,  2u,  8u, 10u,
     1u,  3u,  9u, 11u,
     4u,  6u, 12u, 14u,
     5u,  7u, 13u, 15u,
    16u, 18u, 24u, 26u,
    17u, 19u, 25u, 27u,
    20u, 22u, 28u, 30u,
    21u, 23u, 29u, 31u,
);

// Inverse map `block_id -> (blk32_y << 3) | blk32_x` for `PSMCT32` (`BLOCK_32[blk32_y][blk32_x] == block_id`).
const INV_BLOCK_32: array<u32, 32> = array<u32, 32>(
     0u,  1u,  8u,  9u,  2u,  3u, 10u, 11u,
    16u, 17u, 24u, 25u, 18u, 19u, 26u, 27u,
     4u,  5u, 12u, 13u,  6u,  7u, 14u, 15u,
    20u, 21u, 28u, 29u, 22u, 23u, 30u, 31u,
);

struct VsInput {
    @location(0) pos_xy: vec2<f32>,
    @location(1) z_ndc: f32,
    @location(2) rgba: vec4<f32>,
    @location(3) tex_stq: vec3<f32>,
    @location(4) fog: f32,
};

struct VsOutput {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) color: vec4<f32>,
    @location(1) @interpolate(linear) tex_stq: vec3<f32>,
    @location(2) @interpolate(linear) fog: f32,
};

@vertex
fn vs_main(in: VsInput) -> VsOutput {
    var out: VsOutput;
    let px = in.pos_xy + vec2<f32>(pc.half_pixel_offset, pc.half_pixel_offset);
    let ndc = (px * 2.0 - pc.rt_size) / pc.rt_size;
    out.clip_pos = vec4<f32>(ndc.x, ndc.y, in.z_ndc, 1.0);
    out.color = in.rgba;
    out.tex_stq = in.tex_stq;
    out.fog = in.fog;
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
        case 0u: { return coord & mask; }
        case 1u: { return clamp(coord, 0, mask); }
        case 2u: {
            let lo = i32(min_val);
            let hi = i32(max_val);
            return min(hi, max(coord, lo)) & mask;
        }
        default: { return ((coord & i32(min_val)) | i32(max_val)) & mask; }
    }
}

fn load_src_rt_u32(sx: u32, sy: u32) -> vec4<u32> {
    let dims = textureDimensions(src_rt);
    if (sx >= dims.x || sy >= dims.y) {
        return vec4<u32>(0u);
    }
    let sample = textureLoad(src_rt, vec2<i32>(i32(sx), i32(sy)), 0);
    return vec4<u32>(round(clamp(sample, vec4<f32>(0.0), vec4<f32>(1.0)) * 255.0));
}

fn load_clut_entry(idx: u32) -> vec4<u32> {
    let sample = textureLoad(clut_tex, vec2<i32>(i32(idx & 0xFFu), 0), 0);
    return vec4<u32>(round(clamp(sample, vec4<f32>(0.0), vec4<f32>(1.0)) * 255.0));
}

fn expand_rgb5551_texa(raw16: u32, extra: u32) -> vec4<u32> {
    let r = (raw16 & 0x1Fu) << 3u;
    let g = ((raw16 >> 5u) & 0x1Fu) << 3u;
    let b = ((raw16 >> 10u) & 0x1Fu) << 3u;
    let a1 = (raw16 >> 15u) & 1u;
    let ta0 = extra & 0xFFu;
    let ta1 = (extra >> 8u) & 0xFFu;
    let aem = (extra >> 16u) & 1u;
    var a: u32;
    if (a1 != 0u) {
        a = ta1;
    } else if (aem != 0u && r == 0u && g == 0u && b == 0u) {
        a = 0u;
    } else {
        a = ta0;
    }
    return vec4<u32>(r, g, b, a);
}

fn fetch_shuffled_texel(iu: i32, iv: i32) -> vec4<u32> {
    let tw = min(pc.tex_size_log2.x, 10u);
    let th = min(pc.tex_size_log2.y, 10u);
    let tex_w = 1u << tw;
    let tex_h = 1u << th;
    let wms = (pc.flags >> 15u) & 3u;
    let wmt = (pc.flags >> 17u) & 3u;
    let tu = u32(apply_clamp_coord(iu, tex_w, wms, pc.clamp_min.x, pc.clamp_max.x));
    let tv = u32(apply_clamp_coord(iv, tex_h, wmt, pc.clamp_min.y, pc.clamp_max.y));

    let extra = bitcast<u32>(pc.lod_k);
    let tex_tbw = (extra >> 17u) & 0x3Fu;
    let src_fbw = (extra >> 23u) & 0x3Fu;
    let mode = (extra >> 29u) & 3u;
    let pages_per_row_32 = max(src_fbw, 1u);

    if (mode == 1u) {
        // `PSMT8H` over `PSMCT32`: identical `64x32` page & block layout, reads byte 3 (alpha).
        let pages_per_row_8h = max(tex_tbw, 1u);
        let page_idx = (tu >> 6u) + (tv >> 5u) * pages_per_row_8h;
        let src_px = (page_idx % pages_per_row_32) * 64u + (tu & 63u);
        let src_py = (page_idx / pages_per_row_32) * 32u + (tv & 31u);
        let src_px_rgba = load_src_rt_u32(src_px, src_py);
        return load_clut_entry(src_px_rgba.a);
    }

    if (mode == 2u) {
        // `PSMT8` (`128x64` page) over `PSMCT32`/`PSMCT24` (`64x32` page):
        // Explicit `BLOCK_T8 -> INV_BLOCK_32` remap + exact `T8_WORD_TABLE <-> COL_32` XOR.
        let bw_px_t8 = max(tex_tbw, 1u) * 64u;
        let pages_per_row_t8 = max(bw_px_t8 >> 7u, 1u);
        let page_idx = (tu >> 7u) + (tv >> 6u) * pages_per_row_t8;
        let src_page_x = page_idx % pages_per_row_32;
        let src_page_y = page_idx / pages_per_row_32;

        let lx = tu & 127u;
        let ly = tv & 63u;
        let block = BLOCK_T8[(ly >> 4u) * 8u + (lx >> 4u)];
        let inv = INV_BLOCK_32[block];
        let blk32_x = inv & 7u;
        let blk32_y = inv >> 3u;

        let bx = lx & 15u;
        let by = ly & 15u;
        let col = by >> 2u;
        let tbl = ((by >> 1u) & 1u) ^ (col & 1u);
        let sx_in_blk = (bx & 7u) ^ (tbl << 2u);
        let sy_in_blk = (col << 1u) | (by & 1u);

        let sx = src_page_x * 64u + blk32_x * 8u + sx_in_blk;
        let sy = src_page_y * 32u + blk32_y * 8u + sy_in_blk;
        let channel = ((bx & 8u) >> 2u) | ((by & 2u) >> 1u);

        let src_px_rgba = load_src_rt_u32(sx, sy);
        var idx: u32 = src_px_rgba.r;
        if (channel == 1u) {
            idx = src_px_rgba.g;
        } else if (channel == 2u) {
            idx = src_px_rgba.b;
        } else if (channel == 3u) {
            idx = src_px_rgba.a;
        }
        return load_clut_entry(idx);
    }

    // `PSMCT16` (`64x64` page) over `PSMCT32`/`PSMCT24` (`64x32` page):
    // Explicit `BLOCK_16 -> INV_BLOCK_32` remap + `COL_16 <-> 2*COL_32 + {0,1}` halfword select.
    let pages_per_row_16 = max(tex_tbw, 1u);
    let page_idx = (tu >> 6u) + (tv >> 6u) * pages_per_row_16;
    let src_page_x = page_idx % pages_per_row_32;
    let src_page_y = page_idx / pages_per_row_32;

    let lx = tu & 63u;
    let ly = tv & 63u;
    let block = BLOCK_16[(ly >> 3u) * 4u + (lx >> 4u)];
    let inv = INV_BLOCK_32[block];
    let blk32_x = inv & 7u;
    let blk32_y = inv >> 3u;

    let bx = lx & 15u;
    let by = ly & 7u;
    let sx = src_page_x * 64u + blk32_x * 8u + (bx & 7u);
    let sy = src_page_y * 32u + blk32_y * 8u + by;
    let is_hi16 = (bx >> 3u) & 1u;

    let src_px_rgba = load_src_rt_u32(sx, sy);
    let raw16 = select(
        src_px_rgba.r | (src_px_rgba.g << 8u),
        src_px_rgba.b | (src_px_rgba.a << 8u),
        is_hi16 != 0u,
    );
    return expand_rgb5551_texa(raw16, extra);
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

fn sample_shuffled(fst: u32, u_in: f32, v_in: f32) -> vec4<u32> {
    let mmag = (pc.flags >> 6u) & 1u;
    let mmin = (pc.flags >> 7u) & 7u;
    let use_bilinear = (mmag != 0u) || (mmin == 1u);

    let tw = min(pc.tex_size_log2.x, 10u);
    let th = min(pc.tex_size_log2.y, 10u);
    let tex_w = 1u << tw;
    let tex_h = 1u << th;

    if (!use_bilinear) {
        var iu: i32;
        var iv: i32;
        if (fst != 0u) {
            iu = i32(floor(u_in + 0.0001)) >> 4u;
            iv = i32(floor(v_in + 0.0001)) >> 4u;
        } else {
            iu = i32(floor(u_in * f32(tex_w) + 0.00001));
            iv = i32(floor(v_in * f32(tex_h) + 0.00001));
        }
        return fetch_shuffled_texel(iu, iv);
    }

    var u_fp: i32;
    var v_fp: i32;
    if (fst != 0u) {
        u_fp = i32(floor(u_in + 0.0001));
        v_fp = i32(floor(v_in + 0.0001));
    } else {
        u_fp = to_fp4_clamped(u_in * f32(tex_w));
        v_fp = to_fp4_clamped(v_in * f32(tex_h));
    }
    let u_sh = u_fp - 8;
    let v_sh = v_fp - 8;
    let u0 = u_sh >> 4u;
    let v0 = v_sh >> 4u;
    let uf = u32(u_sh & 15);
    let vf = u32(v_sh & 15);
    let c00 = fetch_shuffled_texel(u0, v0);
    let c10 = fetch_shuffled_texel(u0 + 1, v0);
    let c01 = fetch_shuffled_texel(u0, v0 + 1);
    let c11 = fetch_shuffled_texel(u0 + 1, v0 + 1);
    return bilinear_blend_4bit(c00, c10, c01, c11, uf, vf);
}

fn apply_tfx(vc: vec4<u32>, tc: vec4<u32>, tfx: u32, tcc: u32) -> vec4<u32> {
    switch (tfx & 3u) {
        case 0u: {
            let rgb = min((vc.rgb * tc.rgb) >> vec3<u32>(7u), vec3<u32>(255u));
            let a = select(vc.a, min((vc.a * tc.a) >> 7u, 255u), tcc != 0u);
            return vec4<u32>(rgb, a);
        }
        case 1u: {
            let a = select(vc.a, tc.a, tcc != 0u);
            return vec4<u32>(tc.rgb, a);
        }
        case 2u: {
            let rgb = min(((vc.rgb * tc.rgb) >> vec3<u32>(7u)) + vec3<u32>(vc.a), vec3<u32>(255u));
            let a = select(vc.a, min(tc.a + vc.a, 255u), tcc != 0u);
            return vec4<u32>(rgb, a);
        }
        default: {
            let rgb = min(((vc.rgb * tc.rgb) >> vec3<u32>(7u)) + vec3<u32>(vc.a), vec3<u32>(255u));
            let a = select(vc.a, tc.a, tcc != 0u);
            return vec4<u32>(rgb, a);
        }
    }
}

fn shuffle_shade_source(in: VsOutput) -> vec4<u32> {
    let clamped_v = clamp(in.color, vec4<f32>(0.0), vec4<f32>(1.0));
    let vc = vec4<u32>(floor(clamped_v * 255.0 + vec4<f32>(0.00004)));

    let fst = (pc.flags >> 1u) & 1u;
    let is_sprite_stq = (pc.flags >> 19u) & 1u;
    var u_in: f32;
    var v_in: f32;
    if (fst != 0u || is_sprite_stq != 0u) {
        u_in = in.tex_stq.x;
        v_in = in.tex_stq.y;
    } else {
        let q_eff = sanitize_q(in.tex_stq.z);
        u_in = in.tex_stq.x / q_eff;
        v_in = in.tex_stq.y / q_eff;
    }

    let tc = sample_shuffled(fst, u_in, v_in);
    let tfx = (pc.flags >> 3u) & 3u;
    let tcc = (pc.flags >> 2u) & 1u;
    let tfx_rgba = apply_tfx(vc, tc, tfx, tcc);
    let fog_rgb = frag_apply_fog(tfx_rgba.rgb, in.fog);
    return vec4<u32>(fog_rgb, tfx_rgba.a);
}

@fragment
fn fs_main(in: VsOutput) -> @location(0) vec4<f32> {
    let px = u32(in.clip_pos.x);
    let py = u32(in.clip_pos.y);
    let src = shuffle_shade_source(in);
    return frag_finish_single(src.rgb, src.a, px, py);
}

@fragment
fn fs_main_discard(in: VsOutput) -> @location(0) vec4<f32> {
    let px = u32(in.clip_pos.x);
    let py = u32(in.clip_pos.y);
    if (frag_scanmsk_rejects(py)) {
        discard;
    }
    let src = shuffle_shade_source(in);
    if (frag_ate_should_discard(src.a)) {
        discard;
    }
    return frag_finish_single(src.rgb, src.a, px, py);
}

@fragment
fn fs_main_feedback(in: VsOutput) -> @location(0) vec4<f32> {
    let px = u32(in.clip_pos.x);
    let py = u32(in.clip_pos.y);
    if (frag_scanmsk_rejects(py)) {
        discard;
    }
    let src = shuffle_shade_source(in);
    if (frag_ate_should_discard(src.a)) {
        discard;
    }
    let dst_f = textureLoad(dst_snap, vec2<i32>(i32(px), i32(py)), 0);
    let dst_rgba = vec4<u32>(round(clamp(dst_f, vec4<f32>(0.0), vec4<f32>(1.0)) * 255.0));
    if (!frag_date_passed(dst_rgba.a)) {
        discard;
    }
    return frag_finish_feedback_inner(src.rgb, src.a, dst_rgba, px, py);
}

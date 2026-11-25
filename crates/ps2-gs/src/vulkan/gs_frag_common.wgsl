// Shared Phase 4 Step 3 PS2 GS per-fragment WGSL library (Vulkan 1.1 core, compiled via naga).
//
// Concatenated ahead of `gs_geom.wgsl`, `gs_tex.wgsl`, and `gs_shuffle.wgsl` by `shaders.rs`
// so `SCANMSK`, `FGE`/`FOGCOL`, `TEST.ATE`/`AFAIL`, `TEST.DATE`/`DATM`, `ALPHA`/`PABE`,
// `DTHE`/`DIMX`, `COLCLAMP`, `FBA`, bitwise `FBMSK`, and 16-bit quantization live in ONE place.

struct PushConstants {
    rt_size: vec2<f32>,
    half_pixel_offset: f32,
    flags: u32,
    tex_size_log2: vec2<u32>,
    clamp_min: vec2<u32>,
    clamp_max: vec2<u32>,
    lod_k: f32,
    sprite_q: f32,
    frag_flags: u32,
    fogcol: u32,
    alpha_spec: u32,
    fbmsk: u32,
    dimx_lo: u32,
    dimx_hi: u32,
};

var<immediate> pc: PushConstants;

fn frag_scanmsk_rejects(py: u32) -> bool {
    let msk = (pc.frag_flags >> 1u) & 3u;
    return (msk == 2u && (py & 1u) == 0u) || (msk == 3u && (py & 1u) != 0u);
}

fn frag_apply_fog(rgb: vec3<u32>, fog_in: f32) -> vec3<u32> {
    if ((pc.frag_flags & 1u) == 0u) {
        return rgb;
    }
    let fog_q8 = min(u32(floor((clamp(fog_in, 0.0, 255.0) + 0.00004) * 256.0)), 0xFF00u);
    let inv_f = 0x10000u - fog_q8;
    let fc = vec3<u32>(
        pc.fogcol & 0xFFu,
        (pc.fogcol >> 8u) & 0xFFu,
        (pc.fogcol >> 16u) & 0xFFu,
    );
    return (vec3<u32>(fog_q8) * rgb + vec3<u32>(inv_f) * fc) >> vec3<u32>(16u);
}

fn frag_ate_passed(src_a: u32) -> bool {
    let atst = (pc.frag_flags >> 4u) & 7u;
    let aref = (pc.frag_flags >> 24u) & 0xFFu;
    switch (atst) {
        case 0u: { return false; }
        case 1u: { return true; }
        case 2u: { return src_a < aref; }
        case 3u: { return src_a <= aref; }
        case 4u: { return src_a == aref; }
        case 5u: { return src_a >= aref; }
        case 6u: { return src_a > aref; }
        default: { return src_a != aref; }
    }
}

fn frag_ate_should_discard(src_a: u32) -> bool {
    let pass_mode = (pc.frag_flags >> 18u) & 7u;
    if (pass_mode == 1u || pass_mode == 2u) {
        return !frag_ate_passed(src_a);
    }
    if (pass_mode == 3u) {
        return frag_ate_passed(src_a);
    }
    return false;
}

fn frag_date_passed(dst_a: u32) -> bool {
    if ((pc.frag_flags & (1u << 9u)) == 0u) {
        return true;
    }
    let bit_set = (dst_a & 0x80u) != 0u;
    let datm = (pc.frag_flags >> 10u) & 1u;
    return select(!bit_set, bit_set, datm != 0u);
}

fn frag_select_abd(sel: u32, cs: vec3<u32>, cd: vec3<u32>) -> vec3<i32> {
    if (sel == 0u) {
        return vec3<i32>(cs);
    }
    if (sel == 1u) {
        return vec3<i32>(cd);
    }
    return vec3<i32>(0);
}

fn frag_alpha_blend_i32(src_rgb: vec3<u32>, src_a: u32, dst_rgb: vec3<u32>, dst_a: u32) -> vec3<i32> {
    let a_sel = pc.alpha_spec & 3u;
    let b_sel = (pc.alpha_spec >> 2u) & 3u;
    let c_sel = (pc.alpha_spec >> 4u) & 3u;
    let d_sel = (pc.alpha_spec >> 6u) & 3u;
    let fix_val = (pc.alpha_spec >> 8u) & 0xFFu;

    let a_vec = frag_select_abd(a_sel, src_rgb, dst_rgb);
    let b_vec = frag_select_abd(b_sel, src_rgb, dst_rgb);
    let d_vec = frag_select_abd(d_sel, src_rgb, dst_rgb);

    var c_val: i32 = 0;
    if (c_sel == 0u) {
        c_val = i32(src_a);
    } else if (c_sel == 1u) {
        c_val = i32(dst_a);
    } else if (c_sel == 2u) {
        c_val = i32(fix_val);
    }

    return (((a_vec - b_vec) * c_val) >> vec3<u32>(7u)) + d_vec;
}

fn frag_dither_and_colclamp(rgb_i32: vec3<i32>, px: u32, py: u32) -> vec3<u32> {
    var val = rgb_i32;
    if (((pc.frag_flags >> 13u) & 1u) != 0u) {
        let idx = ((py & 3u) * 4u) + (px & 3u);
        let word = select(pc.dimx_lo, pc.dimx_hi, idx >= 8u);
        let raw3 = i32((word >> ((idx & 7u) * 4u)) & 7u);
        let off = select(raw3, raw3 - 8, raw3 >= 4);
        val = val + vec3<i32>(off);
    }
    if (((pc.frag_flags >> 14u) & 1u) != 0u) {
        return vec3<u32>(clamp(val, vec3<i32>(0), vec3<i32>(255)));
    }
    return vec3<u32>(val & vec3<i32>(255));
}

fn frag_apply_fba(src_a: u32) -> u32 {
    let fba = (pc.frag_flags >> 15u) & 1u;
    return select(src_a, src_a | 0x80u, fba != 0u);
}

fn frag_quantize_if_16bit(rgba: vec4<u32>) -> vec4<u32> {
    let fb_kind = (pc.frag_flags >> 16u) & 3u;
    if (fb_kind == 2u) {
        return vec4<u32>(rgba.rgb & vec3<u32>(0xF8u), rgba.a & 0x80u);
    }
    return rgba;
}

fn frag_finish_single(src_rgb: vec3<u32>, src_a: u32, px: u32, py: u32) -> vec4<f32> {
    let submode = (pc.frag_flags >> 21u) & 7u;
    let out_a = frag_apply_fba(src_a);

    if (submode == 1u) {
        // Exact integer pre-scaled source term for Vulkan 1.0 `AddOneOne` / `RevSubOneOne`.
        // - `AddOneOne` (`A=0(Cs), B=2(0), D=1(Cd)`): `((Cs * C) >> 7) + Cd`
        // - `RevSubOneOne` (`A=2(0), B=0(Cs), D=1(Cd)`): `((-Cs * C) >> 7) + Cd == Cd - ((Cs * C + 127) >> 7)`
        let a_sel = pc.alpha_spec & 3u;
        let c_sel = (pc.alpha_spec >> 4u) & 3u;
        let fix_val = (pc.alpha_spec >> 8u) & 0xFFu;
        let c_val = select(fix_val, src_a, c_sel == 0u);
        let bias = select(0u, 127u, a_sel != 0u);
        let scaled = min((src_rgb * c_val + vec3<u32>(bias)) >> vec3<u32>(7u), vec3<u32>(255u));
        return vec4<f32>(vec4<u32>(scaled, out_a)) * (1.0 / 255.0);
    }

    var rgb_i32: vec3<i32>;
    if (submode == 6u) {
        // Zero-`Cd` shader-only blend (exact signed `i32` + `PABE` + `COLCLAMP`).
        let pabe = (pc.frag_flags >> 12u) & 1u;
        let do_blend = (pabe == 0u) || ((src_a & 0x80u) != 0u);
        rgb_i32 = select(
            vec3<i32>(src_rgb),
            frag_alpha_blend_i32(src_rgb, src_a, vec3<u32>(0u), 0u),
            do_blend,
        );
    } else if (submode == 7u) {
        rgb_i32 = vec3<i32>(0);
    } else {
        rgb_i32 = vec3<i32>(src_rgb);
    }

    let rgb_cc = frag_dither_and_colclamp(rgb_i32, px, py);
    let q = frag_quantize_if_16bit(vec4<u32>(rgb_cc, out_a));
    return vec4<f32>(q) * (1.0 / 255.0);
}

fn frag_finish_feedback_inner(
    src_rgb: vec3<u32>,
    src_a: u32,
    dst_rgba: vec4<u32>,
    px: u32,
    py: u32,
) -> vec4<f32> {
    let fb_kind = (pc.frag_flags >> 16u) & 3u;
    // `G-025`: `PSMCT24`/`PSMZ24` `DATE` uses shared bit 31 (`dst_rgba.a`), while `ALPHA C=Ad` uses `0x80`.
    let ad_for_blend = select(dst_rgba.a, 0x80u, fb_kind == 1u);

    let abe = (pc.frag_flags >> 11u) & 1u;
    let pabe = (pc.frag_flags >> 12u) & 1u;
    let do_blend = (abe != 0u) && ((pabe == 0u) || ((src_a & 0x80u) != 0u));
    let blended = select(
        vec3<i32>(src_rgb),
        frag_alpha_blend_i32(src_rgb, src_a, dst_rgba.rgb, ad_for_blend),
        do_blend,
    );

    let rgb_cc = frag_dither_and_colclamp(blended, px, py);
    var final_a = frag_apply_fba(src_a);
    let afail = (pc.frag_flags >> 7u) & 3u;
    let pass_mode = (pc.frag_flags >> 18u) & 7u;
    if ((pass_mode == 3u || pass_mode == 4u) && afail == 3u && fb_kind != 2u) {
        // `G-024`: 32-bit `AFAIL=RGB_ONLY` preserves destination alpha even when `FBA=1`.
        final_a = dst_rgba.a;
    }

    let new32 = rgb_cc.r | (rgb_cc.g << 8u) | (rgb_cc.b << 16u) | (final_a << 24u);
    let dst32 = dst_rgba.r | (dst_rgba.g << 8u) | (dst_rgba.b << 16u) | (dst_rgba.a << 24u);
    let m = pc.fbmsk;
    let masked = (new32 & (~m)) | (dst32 & m);
    var out_rgba = vec4<u32>(
        masked & 0xFFu,
        (masked >> 8u) & 0xFFu,
        (masked >> 16u) & 0xFFu,
        (masked >> 24u) & 0xFFu,
    );
    if (fb_kind == 1u) {
        // `PSMCT24` preserves shared upper 8H alpha byte in target `.a`.
        out_rgba.a = dst_rgba.a;
    }
    let q = frag_quantize_if_16bit(out_rgba);
    return vec4<f32>(q) * (1.0 / 255.0);
}

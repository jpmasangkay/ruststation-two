// Phase 4 Step 3 non-textured PS2 GS shader body (prefixed with `gs_frag_common.wgsl`).

@group(0) @binding(7) var dst_snap: texture_2d<f32>;

struct VsInput {
    @location(0) pos_xy: vec2<f32>,
    @location(1) z_ndc: f32,
    @location(2) rgba: vec4<f32>,
    @location(4) fog: f32,
};

struct VsOutput {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) color: vec4<f32>,
    @location(2) @interpolate(linear) fog: f32,
};

@vertex
fn vs_main(in: VsInput) -> VsOutput {
    var out: VsOutput;
    let px = in.pos_xy + vec2<f32>(pc.half_pixel_offset, pc.half_pixel_offset);
    let ndc = (px * 2.0 - pc.rt_size) / pc.rt_size;
    out.clip_pos = vec4<f32>(ndc.x, ndc.y, in.z_ndc, 1.0);
    out.color = in.rgba;
    out.fog = in.fog;
    return out;
}

fn geom_shade_source(in: VsOutput) -> vec4<u32> {
    let clamped = clamp(in.color, vec4<f32>(0.0), vec4<f32>(1.0));
    let vc = vec4<u32>(floor(clamped * 255.0 + vec4<f32>(0.00004)));
    let rgb = frag_apply_fog(vc.rgb, in.fog);
    return vec4<u32>(rgb, vc.a);
}

@fragment
fn fs_main(in: VsOutput) -> @location(0) vec4<f32> {
    let px = u32(in.clip_pos.x);
    let py = u32(in.clip_pos.y);
    let src = geom_shade_source(in);
    return frag_finish_single(src.rgb, src.a, px, py);
}

@fragment
fn fs_main_discard(in: VsOutput) -> @location(0) vec4<f32> {
    let px = u32(in.clip_pos.x);
    let py = u32(in.clip_pos.y);
    if (frag_scanmsk_rejects(py)) {
        discard;
    }
    let src = geom_shade_source(in);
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
    let src = geom_shade_source(in);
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

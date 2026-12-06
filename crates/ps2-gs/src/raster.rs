//! GS software rasterizer (`Phase 2b Step 2` + `Step 3a` nearest texturing + `Step 3b` per-fragment
//! pipeline + `Step 3c` bilinear filtering, mipmapping, and `AA1`).
//!
//! Implements vertex assembly (`XYZ2`/`XYZF2` draw kick, `XYZ3`/`XYZF3` vertex-only / ADC),
//! flat & Gouraud shading (`PRIM.IIP` / `PRMODECONT`), nearest/bilinear/mipmapped/trilinear textures
//! (`PRIM.TME`, `PRIM.FST` `UV`/`STQ`, `TEX0`/`TEX1`/`TEX2`/`MIPTBP1`/`MIPTBP2`/`TEXFLUSH`, `CLUT`
//! `CSM1`/`CSM2`/`TEXCLUT`/`CLD`/`CSA`, `CLAMP`, `TEXA`, `TCC`/`TFX`), fog (`PRIM.FGE`,
//! `FOG`/`XYZF2`/`XYZF3`, `FOGCOL`), alpha test (`TEST.ATE`/`ATST`/`AREF`/`AFAIL`), destination
//! alpha test (`TEST.DATE`/`DATM`), depth test (`ZBUF`, `TEST.ZTE`/`ZTST`/`ZMSK`), `PRIM.AA1` line
//! Z-write suppression (`G-034`), alpha blending (`PRIM.ABE`, `ALPHA_1/2`, `PABE`), dithering
//! (`DTHE`/`DIMX`), color clamping (`COLCLAMP`), alpha correction (`FBA_1/2`), scanline masking
//! (`SCANMSK`), `XYOFFSET`, `SCISSOR`, and `FRAME` (`FBMSK` + 32/24/16-bit formats).
//! All pixel coverage tests delegate exclusively to [`crate::coverage::is_pixel_covered_active`].

use tracing::warn;

use crate::coverage::{
    edge_fn, is_pixel_covered_active, pixel_sample_fp, snap_coord_to_pixel, CoveragePrimitive,
    ACTIVE_COVERAGE,
};
use crate::fragment::{
    apply_alpha_blend, apply_dither_and_colclamp, apply_fba, apply_fog_q8, eval_alpha_test,
    eval_dest_alpha_test, scanmsk_allows_y, should_alpha_blend,
};
use crate::regs::{
    ContextRegs, DimxReg, FogColReg, GsRegs, PrimReg, PrimitiveType, ScanMskReg, TexAReg, XyzReg,
};
use crate::texture::{apply_tfx, sample_texture, sanitize_q, ClutCache, TexSampleCoord};
use crate::vram::{GsVram, PixelFormat};

/// Latched per-vertex attributes captured on a GS vertex kick (`XYZ2/3` or `XYZF2/3`).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct GsVertex {
    pub x_raw: u16,
    pub y_raw: u16,
    pub z: u32,
    pub r: u8,
    pub g: u8,
    pub b: u8,
    pub a: u8,
    pub fog: u8,
    pub s_bits: u32,
    pub t_bits: u32,
    pub q_bits: u32,
    pub u_raw: u16,
    pub v_raw: u16,
}

impl GsVertex {
    fn from_regs(regs: &GsRegs, xyz_raw: u64, has_fog: bool) -> Self {
        let xyz = if has_fog {
            XyzReg::from_xyzf(xyz_raw)
        } else {
            XyzReg::from_xyz(xyz_raw)
        };
        Self {
            x_raw: xyz.x_raw,
            y_raw: xyz.y_raw,
            z: xyz.z,
            r: regs.rgbaq.r(),
            g: regs.rgbaq.g(),
            b: regs.rgbaq.b(),
            a: regs.rgbaq.a(),
            fog: xyz.fog.unwrap_or_else(|| regs.fog.f()),
            s_bits: regs.st.s_bits(),
            t_bits: regs.st.t_bits(),
            q_bits: regs.rgbaq.q_bits(),
            u_raw: regs.uv.u_raw(),
            v_raw: regs.uv.v_raw(),
        }
    }
}

/// Vertex assembly queue, CLUT cache, and software primitive rasterizer state.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RasterizerState {
    prim_type: PrimitiveType,
    queue: [GsVertex; 3],
    queue_len: u8,
    clut: ClutCache,
}

impl Default for RasterizerState {
    fn default() -> Self {
        Self::new()
    }
}

impl RasterizerState {
    pub const fn new() -> Self {
        Self {
            prim_type: PrimitiveType::Point,
            queue: [GsVertex {
                x_raw: 0,
                y_raw: 0,
                z: 0,
                r: 0,
                g: 0,
                b: 0,
                a: 0,
                fog: 0,
                s_bits: 0,
                t_bits: 0,
                q_bits: 0,
                u_raw: 0,
                v_raw: 0,
            }; 3],
            queue_len: 0,
            clut: ClutCache::new(),
        }
    }

    pub fn reset(&mut self) {
        *self = Self::new();
    }

    /// Number of latched vertices currently queued in the primitive assembler (`0..=2`).
    #[inline(always)]
    pub const fn vertex_queue_len(&self) -> u8 {
        self.queue_len
    }

    /// Return `true` when no incomplete or strip/fan tail vertices remain in the vertex queue.
    #[inline(always)]
    pub const fn is_vertex_queue_empty(&self) -> bool {
        self.queue_len == 0
    }

    /// Re-sync the 1 KiB CLUT cache from restored `regs` and `vram` after snapshot hydration.
    #[inline]
    pub fn hydrate_clut(&mut self, regs: &GsRegs, vram: &GsVram) {
        self.clut.hydrate_from_regs(regs, vram);
    }

    /// Update the cached CLUT when `TEX0_{1,2}` or `TEX2_{1,2}` is written.
    #[inline]
    pub fn on_tex_reg_write(&mut self, regs: &GsRegs, vram: &GsVram, ctxt: usize) {
        self.clut.sync_clut(regs.ctx[ctxt].tex0, regs.texclut, vram);
    }

    /// Update active primitive topology on a `PRIM` (`0x00`) write and clear pending vertices.
    ///
    /// Note (`Play! GSH_OpenGL.cpp` BSD-2): `PRMODE`/`PRMODECONT` alter attributes without resetting
    /// the vertex queue, whereas every `PRIM` write restarts primitive assembly.
    #[inline]
    pub fn on_prim_write(&mut self, prim: PrimReg) {
        self.prim_type = prim.prim_type();
        self.queue_len = 0;
    }

    /// Process a vertex kick (`XYZ2`/`XYZF2` with `drawing_kick = true`, `XYZ3`/`XYZF3` with `false`).
    pub fn vertex_kick(
        &mut self,
        regs: &GsRegs,
        vram: &mut GsVram,
        xyz_raw: u64,
        has_fog: bool,
        drawing_kick: bool,
    ) {
        let required: u8 = match self.prim_type {
            PrimitiveType::Point => 1,
            PrimitiveType::Line | PrimitiveType::LineStrip | PrimitiveType::Sprite => 2,
            PrimitiveType::Triangle | PrimitiveType::TriangleStrip | PrimitiveType::TriangleFan => {
                3
            }
            PrimitiveType::Reserved => return,
        };

        let vertex = GsVertex::from_regs(regs, xyz_raw, has_fog);
        let idx = usize::from(self.queue_len);
        if idx < self.queue.len() {
            self.queue[idx] = vertex;
            self.queue_len += 1;
        }

        if self.queue_len < required {
            return;
        }

        if drawing_kick {
            let eff_prim = regs.effective_prim();
            self.draw_assembled(regs, vram, eff_prim);
        }

        match self.prim_type {
            PrimitiveType::Point
            | PrimitiveType::Line
            | PrimitiveType::Triangle
            | PrimitiveType::Sprite => {
                self.queue_len = 0;
            }
            PrimitiveType::LineStrip => {
                self.queue[0] = self.queue[1];
                self.queue_len = 1;
            }
            PrimitiveType::TriangleStrip => {
                self.queue[0] = self.queue[1];
                self.queue[1] = self.queue[2];
                self.queue_len = 2;
            }
            PrimitiveType::TriangleFan => {
                self.queue[1] = self.queue[2];
                self.queue_len = 2;
            }
            PrimitiveType::Reserved => {
                self.queue_len = 0;
            }
        }
    }

    fn draw_assembled(&self, regs: &GsRegs, vram: &mut GsVram, eff_prim: PrimReg) {
        let ctx = &regs.ctx[eff_prim.ctxt()];
        let Some(fb_fmt) = PixelFormat::from_raw(ctx.frame.psm_raw()) else {
            warn!(
                psm = ctx.frame.psm_raw(),
                "ignoring draw to unknown FRAME.PSM"
            );
            return;
        };
        if !is_renderable_frame_format(fb_fmt) {
            warn!(?fb_fmt, "ignoring draw to non-renderable FRAME.PSM");
            return;
        }

        let scax0 = i32::from(ctx.scissor.scax0());
        let scax1 = i32::from(ctx.scissor.scax1());
        let scay0 = i32::from(ctx.scissor.scay0());
        let scay1 = i32::from(ctx.scissor.scay1());
        if scax0 > scax1 || scay0 > scay1 {
            return;
        }

        let target = RenderTarget {
            ctx,
            clut: &self.clut,
            texa: regs.texa,
            fogcol: regs.fogcol,
            scanmsk: regs.scanmsk,
            dimx: regs.dimx,
            scissor: [scax0, scax1, scay0, scay1],
            fb_fmt,
            z_fmt: PixelFormat::from_zbuf_raw(ctx.zbuf.zsm_raw()),
            tme: eff_prim.tme(),
            fst: eff_prim.fst(),
            fge: eff_prim.fge(),
            abe: eff_prim.abe(),
            aa1: eff_prim.aa1(),
            dthe: regs.dthe,
            colclamp: regs.colclamp,
            pabe: regs.pabe,
        };
        let gouraud = eff_prim.iip();

        match self.prim_type {
            PrimitiveType::Point => {
                raster_point(target, vram, self.queue[0]);
            }
            PrimitiveType::Line | PrimitiveType::LineStrip => {
                raster_line(target, vram, self.queue[0], self.queue[1], gouraud);
            }
            PrimitiveType::Sprite => {
                raster_sprite(target, vram, self.queue[0], self.queue[1]);
            }
            PrimitiveType::Triangle | PrimitiveType::TriangleStrip | PrimitiveType::TriangleFan => {
                raster_triangle(
                    target,
                    vram,
                    [self.queue[0], self.queue[1], self.queue[2]],
                    gouraud,
                );
            }
            PrimitiveType::Reserved => {}
        }
    }
}

#[inline]
const fn is_renderable_frame_format(fmt: PixelFormat) -> bool {
    matches!(
        fmt,
        PixelFormat::Psmct32
            | PixelFormat::Psmct24
            | PixelFormat::Psmct16
            | PixelFormat::Psmct16s
            | PixelFormat::Psmz32
            | PixelFormat::Psmz24
            | PixelFormat::Psmz16
            | PixelFormat::Psmz16s
    )
}

#[inline]
fn to_screen_fp(ctx: &ContextRegs, v: GsVertex) -> (i32, i32) {
    (
        i32::from(v.x_raw) - i32::from(ctx.xyoffset.ofx_raw()),
        i32::from(v.y_raw) - i32::from(ctx.xyoffset.ofy_raw()),
    )
}

#[inline]
fn clipped_bbox(
    min_x_fp: i32,
    max_x_fp: i32,
    min_y_fp: i32,
    max_y_fp: i32,
    scissor: [i32; 4],
) -> (i32, i32, i32, i32) {
    // Expand by +/- 1 pixel before applying exact coverage so bbox pruning never assumes a sample offset.
    let min_x = (min_x_fp.div_euclid(16) - 1).max(scissor[0]);
    let max_x = (max_x_fp.div_euclid(16) + 1).min(scissor[1]);
    let min_y = (min_y_fp.div_euclid(16) - 1).max(scissor[2]);
    let max_y = (max_y_fp.div_euclid(16) + 1).min(scissor[3]);
    (min_x, max_x, min_y, max_y)
}

#[inline]
const fn z_format_mask(fmt: PixelFormat) -> u32 {
    match fmt {
        PixelFormat::Psmz24 => 0x00FF_FFFF,
        PixelFormat::Psmz16 | PixelFormat::Psmz16s => 0x0000_FFFF,
        _ => 0xFFFF_FFFF,
    }
}

/// Convert 32-bit RGBA (`R | G<<8 | B<<16 | A<<24`) to GS 16-bit `RGBA5551` (`A1 B5 G5 R5`).
#[inline]
pub const fn pack_rgba32_to_rgb5551(rgba32: u32) -> u16 {
    let r5 = ((rgba32 >> 3) & 0x1F) as u16;
    let g5 = ((rgba32 >> 11) & 0x1F) as u16;
    let b5 = ((rgba32 >> 19) & 0x1F) as u16;
    let a1 = ((rgba32 >> 31) & 0x01) as u16;
    r5 | (g5 << 5) | (b5 << 10) | (a1 << 15)
}

/// Expand GS 16-bit `RGBA5551` back into 32-bit RGBA positions for `FBMSK` masking before format conversion.
#[inline]
pub const fn expand_rgb5551_to_rgba32(pixel16: u16) -> u32 {
    let raw = pixel16 as u32;
    let r8 = (raw & 0x1F) << 3;
    let g8 = ((raw >> 5) & 0x1F) << 3;
    let b8 = ((raw >> 10) & 0x1F) << 3;
    let a8 = ((raw >> 15) & 0x01) << 7;
    r8 | (g8 << 8) | (b8 << 16) | (a8 << 24)
}

#[inline]
const fn pack_rgba32(r: u8, g: u8, b: u8, a: u8) -> u32 {
    (r as u32) | ((g as u32) << 8) | ((b as u32) << 16) | ((a as u32) << 24)
}

#[inline]
fn lerp_u8(a: u8, b: u8, t: u128, steps: u128) -> u8 {
    (((steps - t) * u128::from(a) + t * u128::from(b)) / steps) as u8
}

#[inline]
fn lerp_u32(a: u32, b: u32, t: u128, steps: u128) -> u32 {
    (((steps - t) * u128::from(a) + t * u128::from(b)) / steps) as u32
}

#[inline]
fn bilerp_u8(a0: u8, a1: u8, a2: u8, w0: u128, w1: u128, w2: u128, denom: u128) -> u8 {
    ((w0 * u128::from(a0) + w1 * u128::from(a1) + w2 * u128::from(a2)) / denom) as u8
}

#[inline]
fn stq_to_coord(s: f64, t: f64, q: f64) -> TexSampleCoord {
    let q_eff = sanitize_q(q);
    TexSampleCoord::Stq {
        u_norm: s / q_eff,
        v_norm: t / q_eff,
        q: q_eff,
    }
}

#[inline]
fn vertex_stq_f64(v: GsVertex) -> (f64, f64, f64) {
    (
        f64::from(f32::from_bits(v.s_bits)),
        f64::from(f32::from_bits(v.t_bits)),
        f64::from(f32::from_bits(v.q_bits)),
    )
}

#[inline]
const fn is_16bit_frame_format(fmt: PixelFormat) -> bool {
    matches!(
        fmt,
        PixelFormat::Psmct16 | PixelFormat::Psmct16s | PixelFormat::Psmz16 | PixelFormat::Psmz16s
    )
}

#[inline]
fn read_fb_dst(
    vram: &GsVram,
    fb_fmt: PixelFormat,
    fbp: u32,
    fbw: u32,
    px: u32,
    py: u32,
) -> (u32, u32) {
    match fb_fmt {
        PixelFormat::Psmct32 | PixelFormat::Psmz32 => {
            let raw = vram.read_page_pixel_raw(fb_fmt, fbp, fbw, px, py);
            (raw, raw)
        }
        // `G-025` (adopted: matches PCSX2 v2.8.2 on Probe 21; hardware unconfirmed):
        // `PSMCT24`/`PSMZ24` share the 32-bit eDRAM word with `PSMCT32`/`PSMZ32`; `DATE`
        // evaluates bit 31 of that shared word (`raw32`), while `ALPHA C=Ad` resolves to `0x80`.
        PixelFormat::Psmct24 => {
            let raw32 = vram.read_page_pixel_raw(PixelFormat::Psmct32, fbp, fbw, px, py);
            (raw32, (raw32 & 0x00FF_FFFF) | 0x8000_0000)
        }
        PixelFormat::Psmz24 => {
            let raw32 = vram.read_page_pixel_raw(PixelFormat::Psmz32, fbp, fbw, px, py);
            (raw32, (raw32 & 0x00FF_FFFF) | 0x8000_0000)
        }
        PixelFormat::Psmct16
        | PixelFormat::Psmct16s
        | PixelFormat::Psmz16
        | PixelFormat::Psmz16s => {
            let raw = vram.read_page_pixel_raw(fb_fmt, fbp, fbw, px, py);
            (raw, expand_rgb5551_to_rgba32(raw as u16))
        }
        _ => (0, 0),
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn write_fb_pixel(
    vram: &mut GsVram,
    fb_fmt: PixelFormat,
    fbp: u32,
    fbw: u32,
    px: u32,
    py: u32,
    rgba32: u32,
    dst_rgba32: u32,
    fbmsk: u32,
) {
    let masked_32 = if fbmsk == 0 {
        rgba32
    } else {
        (rgba32 & !fbmsk) | (dst_rgba32 & fbmsk)
    };
    match fb_fmt {
        PixelFormat::Psmct32 | PixelFormat::Psmz32 => {
            vram.write_page_pixel_raw(fb_fmt, fbp, fbw, px, py, masked_32);
        }
        PixelFormat::Psmct24 | PixelFormat::Psmz24 => {
            vram.write_page_pixel_raw(fb_fmt, fbp, fbw, px, py, masked_32 & 0x00FF_FFFF);
        }
        PixelFormat::Psmct16
        | PixelFormat::Psmct16s
        | PixelFormat::Psmz16
        | PixelFormat::Psmz16s => {
            let packed_16 = u32::from(pack_rgba32_to_rgb5551(masked_32));
            vram.write_page_pixel_raw(fb_fmt, fbp, fbw, px, py, packed_16);
        }
        _ => {}
    }
}

#[derive(Copy, Clone)]
struct RenderTarget<'a> {
    ctx: &'a ContextRegs,
    clut: &'a ClutCache,
    texa: TexAReg,
    fogcol: FogColReg,
    scanmsk: ScanMskReg,
    dimx: DimxReg,
    scissor: [i32; 4],
    fb_fmt: PixelFormat,
    z_fmt: Option<PixelFormat>,
    tme: bool,
    fst: bool,
    fge: bool,
    abe: bool,
    aa1: bool,
    dthe: bool,
    colclamp: bool,
    pabe: bool,
}

#[derive(Copy, Clone)]
struct FragmentInput {
    px: u32,
    py: u32,
    vert_rgba: [u8; 4],
    tex_coord: Option<TexSampleCoord>,
    fog_q8: u32,
    z: u32,
    suppress_z_write: bool,
}

fn shade_fragment(target: RenderTarget<'_>, vram: &mut GsVram, frag: FragmentInput) {
    // 1. Scanline mask (`SCANMSK`, skips both FB and ZB).
    if !scanmsk_allows_y(target.scanmsk, frag.py) {
        return;
    }

    let ctx = target.ctx;
    let fbp = ctx.frame.fbp();
    let fbw = ctx.frame.fbw();
    let zbp = ctx.zbuf.zbp();

    // 2. Texture mapping & TFX (`PRIM.TME`, nearest/bilinear/mipmapping/trilinear).
    let src_rgba = match frag.tex_coord {
        Some(coord) => {
            let texel = sample_texture(vram, target.clut, ctx, target.texa, coord);
            let packed = apply_tfx(ctx.tex0, frag.vert_rgba, texel);
            [
                packed as u8,
                (packed >> 8) as u8,
                (packed >> 16) as u8,
                (packed >> 24) as u8,
            ]
        }
        None => frag.vert_rgba,
    };

    // 3. Fogging (`PRIM.FGE`, RGB only; alpha untouched, `G-023`).
    let src_rgb = if target.fge {
        apply_fog_q8(
            [src_rgba[0], src_rgba[1], src_rgba[2]],
            frag.fog_q8,
            target.fogcol,
        )
    } else {
        [src_rgba[0], src_rgba[1], src_rgba[2]]
    };
    let src_a = src_rgba[3];

    // 4. Alpha test (`TEST.ATE`/`ATST`/`AREF`/`AFAIL`).
    let mut mask = eval_alpha_test(ctx.test, src_a);
    if !mask.rgb && !mask.depth {
        return;
    }
    let is_16bit = is_16bit_frame_format(target.fb_fmt);
    // Sony GS User's Manual §3.7.3 (`SEARCH-ONLY`) & PCSX2 v2.8.2 (`G-024`): on 16-bit frame
    // targets (`PSMCT16`/`PSMCT16S`), `AFAIL=RGB_ONLY` behaves as `FB_ONLY` (writing bit 15
    // instead of preserving destination alpha), while 32-bit targets preserve destination alpha.
    if is_16bit && mask.rgb && !mask.alpha {
        mask.alpha = true;
    }

    // Read existing destination pixel once if needed by DATE, ABE, AFAIL=RGB_ONLY, or FBMSK.
    let blend_active = should_alpha_blend(target.abe, target.pabe, src_a);
    let fbmsk = ctx.frame.fbmsk();
    let write_fb = mask.rgb && fbmsk != 0xFFFF_FFFF;
    let needs_dst = ctx.test.date() || (write_fb && (blend_active || !mask.alpha || fbmsk != 0));
    let (dst_raw, dst_rgba32) = if needs_dst {
        read_fb_dst(vram, target.fb_fmt, fbp, fbw, frag.px, frag.py)
    } else {
        (0, 0)
    };

    // 5. Destination alpha test (`TEST.DATE`/`DATM`; failure suppresses both FB and ZB writes).
    if !eval_dest_alpha_test(ctx.test, target.fb_fmt, dst_raw) {
        return;
    }

    // 6. Depth test (`TEST.ZTE`/`ZTST` & `ZBUF.ZMSK`; failure suppresses both FB and ZB writes).
    if !ctx.test.zte() {
        mask.depth = false;
    } else {
        match ctx.test.ztst() {
            0 => return, // NEVER
            1 => {}      // ALWAYS
            2 | 3 => {
                if let Some(zf) = target.z_fmt {
                    let z_mask = z_format_mask(zf);
                    let test_z = frag.z & z_mask;
                    let buf_z = vram.read_page_pixel_raw(zf, zbp, fbw, frag.px, frag.py) & z_mask;
                    let passed = if ctx.test.ztst() == 2 {
                        test_z >= buf_z
                    } else {
                        test_z > buf_z
                    };
                    if !passed {
                        return;
                    }
                }
            }
            _ => {}
        }
        if ctx.zbuf.zmsk() || frag.suppress_z_write {
            mask.depth = false;
        }
    }

    // 7-12a. Alpha blend, dithering (`DTHE`/`DIMX`), `COLCLAMP`, `FBA`, `RGB_ONLY`, `FBMSK`, FB write.
    if write_fb {
        let dst_rgb = [
            dst_rgba32 as u8,
            (dst_rgba32 >> 8) as u8,
            (dst_rgba32 >> 16) as u8,
        ];
        let dst_a = (dst_rgba32 >> 24) as u8;
        let blended_rgb = if blend_active {
            apply_alpha_blend(ctx.alpha, src_rgb, src_a, dst_rgb, dst_a)
        } else {
            [
                i32::from(src_rgb[0]),
                i32::from(src_rgb[1]),
                i32::from(src_rgb[2]),
            ]
        };
        let final_rgb = apply_dither_and_colclamp(
            blended_rgb,
            target.dthe,
            target.dimx,
            target.colclamp,
            is_16bit,
            frag.px,
            frag.py,
        );
        let mut final_a = apply_fba(src_a, ctx.fba);
        if !mask.alpha {
            final_a = dst_a;
        }
        let rgba32 = pack_rgba32(final_rgb[0], final_rgb[1], final_rgb[2], final_a);
        write_fb_pixel(
            vram,
            target.fb_fmt,
            fbp,
            fbw,
            frag.px,
            frag.py,
            rgba32,
            dst_rgba32,
            fbmsk,
        );
    }

    // 12b. Z-buffer write (gated by `AFAIL`, `DATE`, `ZTE`, `ZTST`, `ZMSK`).
    if mask.depth {
        if let Some(zf) = target.z_fmt {
            let z_mask = z_format_mask(zf);
            vram.write_page_pixel_raw(zf, zbp, fbw, frag.px, frag.py, frag.z & z_mask);
        }
    }
}

fn raster_point(target: RenderTarget<'_>, vram: &mut GsVram, v: GsVertex) {
    let (x_fp, y_fp) = to_screen_fp(target.ctx, v);
    let prim = CoveragePrimitive::Point { x_fp, y_fp };
    let (min_x, max_x, min_y, max_y) = clipped_bbox(x_fp, x_fp, y_fp, y_fp, target.scissor);
    let vert_rgba = [v.r, v.g, v.b, v.a];
    let tex_coord = if target.tme {
        if target.fst {
            Some(TexSampleCoord::Uv {
                u_fp: i32::from(v.u_raw),
                v_fp: i32::from(v.v_raw),
            })
        } else {
            let (s, t, q) = vertex_stq_f64(v);
            Some(stq_to_coord(s, t, q))
        }
    } else {
        None
    };

    for py in min_y..=max_y {
        if !scanmsk_allows_y(target.scanmsk, py as u32) {
            continue;
        }
        for px in min_x..=max_x {
            if is_pixel_covered_active(&prim, px, py) {
                shade_fragment(
                    target,
                    vram,
                    FragmentInput {
                        px: px as u32,
                        py: py as u32,
                        vert_rgba,
                        tex_coord,
                        fog_q8: u32::from(v.fog) << 8,
                        z: v.z,
                        suppress_z_write: false,
                    },
                );
            }
        }
    }
}

fn raster_line(
    target: RenderTarget<'_>,
    vram: &mut GsVram,
    v0: GsVertex,
    v1: GsVertex,
    gouraud: bool,
) {
    let (x0_fp, y0_fp) = to_screen_fp(target.ctx, v0);
    let (x1_fp, y1_fp) = to_screen_fp(target.ctx, v1);
    let prim = CoveragePrimitive::Line {
        x0_fp,
        y0_fp,
        x1_fp,
        y1_fp,
    };

    let ix0 = snap_coord_to_pixel(x0_fp, ACTIVE_COVERAGE);
    let iy0 = snap_coord_to_pixel(y0_fp, ACTIVE_COVERAGE);
    let ix1 = snap_coord_to_pixel(x1_fp, ACTIVE_COVERAGE);
    let iy1 = snap_coord_to_pixel(y1_fp, ACTIVE_COVERAGE);
    let adx = ix1.abs_diff(ix0) as u128;
    let ady = iy1.abs_diff(iy0) as u128;
    let steps = adx.max(ady);
    let flat_rgba = [v1.r, v1.g, v1.b, v1.a];
    let (s0, t0, q0) = vertex_stq_f64(v0);
    let (s1, t1, q1) = vertex_stq_f64(v1);

    let (min_x, max_x, min_y, max_y) = clipped_bbox(
        x0_fp.min(x1_fp),
        x0_fp.max(x1_fp),
        y0_fp.min(y1_fp),
        y0_fp.max(y1_fp),
        target.scissor,
    );

    // Documented GS manual invariant (`SEARCH-ONLY`, `G-034`): `AA1 = 1` on `Line`/`LineStrip`
    // has coverage `< 0x80`, suppressing Z-buffer writes while keeping Z-test active.
    let suppress_z_write = target.aa1;

    for py in min_y..=max_y {
        if !scanmsk_allows_y(target.scanmsk, py as u32) {
            continue;
        }
        for px in min_x..=max_x {
            if !is_pixel_covered_active(&prim, px, py) {
                continue;
            }
            let (vert_rgba, z, fog_q8, tex_coord) = if steps == 0 {
                let uv = if target.tme {
                    if target.fst {
                        Some(TexSampleCoord::Uv {
                            u_fp: i32::from(v1.u_raw),
                            v_fp: i32::from(v1.v_raw),
                        })
                    } else {
                        Some(stq_to_coord(s1, t1, q1))
                    }
                } else {
                    None
                };
                (flat_rgba, v1.z, u32::from(v1.fog) << 8, uv)
            } else {
                let t = if adx >= ady {
                    px.abs_diff(ix0) as u128
                } else {
                    py.abs_diff(iy0) as u128
                };
                let z = lerp_u32(v0.z, v1.z, t, steps);
                // Always linearly interpolate fog across lines in Q8 fixed-point regardless of `PRIM.IIP` (`G-023`).
                let fog_q8 = (((steps - t) * (u128::from(v0.fog) << 8)
                    + t * (u128::from(v1.fog) << 8))
                    / steps) as u32;
                let vert_rgba = if gouraud {
                    [
                        lerp_u8(v0.r, v1.r, t, steps),
                        lerp_u8(v0.g, v1.g, t, steps),
                        lerp_u8(v0.b, v1.b, t, steps),
                        lerp_u8(v0.a, v1.a, t, steps),
                    ]
                } else {
                    flat_rgba
                };
                let uv = if target.tme {
                    if target.fst {
                        let s_den = steps as i128;
                        let st = t as i128;
                        let u_fp = ((s_den - st) * i128::from(v0.u_raw) + st * i128::from(v1.u_raw))
                            .div_euclid(s_den) as i32;
                        let v_fp = ((s_den - st) * i128::from(v0.v_raw) + st * i128::from(v1.v_raw))
                            .div_euclid(s_den) as i32;
                        Some(TexSampleCoord::Uv { u_fp, v_fp })
                    } else {
                        let frac = (t as f64) / (steps as f64);
                        let s = (1.0 - frac) * s0 + frac * s1;
                        let tc = (1.0 - frac) * t0 + frac * t1;
                        let q = (1.0 - frac) * q0 + frac * q1;
                        Some(stq_to_coord(s, tc, q))
                    }
                } else {
                    None
                };
                (vert_rgba, z, fog_q8, uv)
            };
            shade_fragment(
                target,
                vram,
                FragmentInput {
                    px: px as u32,
                    py: py as u32,
                    vert_rgba,
                    tex_coord,
                    fog_q8,
                    z,
                    suppress_z_write,
                },
            );
        }
    }
}

fn raster_sprite(target: RenderTarget<'_>, vram: &mut GsVram, v0: GsVertex, v1: GsVertex) {
    let (x0_fp, y0_fp) = to_screen_fp(target.ctx, v0);
    let (x1_fp, y1_fp) = to_screen_fp(target.ctx, v1);
    let (min_x_fp, max_x_fp, left_v, right_v) = if x0_fp <= x1_fp {
        (x0_fp, x1_fp, v0, v1)
    } else {
        (x1_fp, x0_fp, v1, v0)
    };
    let (min_y_fp, max_y_fp, top_v, bot_v) = if y0_fp <= y1_fp {
        (y0_fp, y1_fp, v0, v1)
    } else {
        (y1_fp, y0_fp, v1, v0)
    };

    let prim = CoveragePrimitive::Sprite {
        min_x_fp,
        min_y_fp,
        max_x_fp,
        max_y_fp,
    };
    let (min_x, max_x, min_y, max_y) =
        clipped_bbox(min_x_fp, max_x_fp, min_y_fp, max_y_fp, target.scissor);

    // `Play! GSH_OpenGL.cpp` / `GSH_Vulkan.cpp` (`BSD-2`, `FETCHED`): sprite uses final vertex `v1`'s color, Z & fog.
    let vert_rgba = [v1.r, v1.g, v1.b, v1.a];
    let z = v1.z;
    let fog_q8 = u32::from(v1.fog) << 8;
    let dx_fp = i64::from(max_x_fp) - i64::from(min_x_fp);
    let dy_fp = i64::from(max_y_fp) - i64::from(min_y_fp);
    let (sl, _, ql) = vertex_stq_f64(left_v);
    let (sr, _, qr) = vertex_stq_f64(right_v);
    let (_, tt, qt) = vertex_stq_f64(top_v);
    let (_, tb, qb) = vertex_stq_f64(bot_v);
    let u_left_norm = sl / sanitize_q(ql);
    let u_right_norm = sr / sanitize_q(qr);
    let v_top_norm = tt / sanitize_q(qt);
    let v_bot_norm = tb / sanitize_q(qb);
    let q_sprite = sanitize_q(f64::from(f32::from_bits(v1.q_bits)));

    for py in min_y..=max_y {
        if !scanmsk_allows_y(target.scanmsk, py as u32) {
            continue;
        }
        for px in min_x..=max_x {
            if !is_pixel_covered_active(&prim, px, py) {
                continue;
            }
            let tex_coord = if target.tme {
                let (cx_fp, cy_fp) = pixel_sample_fp(px, py, ACTIVE_COVERAGE);
                if target.fst {
                    let u_fp = i64::from(left_v.u_raw)
                        + ((cx_fp - i64::from(min_x_fp))
                            * (i64::from(right_v.u_raw) - i64::from(left_v.u_raw)))
                        .div_euclid(dx_fp);
                    let v_fp = i64::from(top_v.v_raw)
                        + ((cy_fp - i64::from(min_y_fp))
                            * (i64::from(bot_v.v_raw) - i64::from(top_v.v_raw)))
                        .div_euclid(dy_fp);
                    Some(TexSampleCoord::Uv {
                        u_fp: u_fp as i32,
                        v_fp: v_fp as i32,
                    })
                } else {
                    let fx = ((cx_fp - i64::from(min_x_fp)) as f64) / (dx_fp as f64);
                    let fy = ((cy_fp - i64::from(min_y_fp)) as f64) / (dy_fp as f64);
                    Some(TexSampleCoord::Stq {
                        u_norm: u_left_norm + fx * (u_right_norm - u_left_norm),
                        v_norm: v_top_norm + fy * (v_bot_norm - v_top_norm),
                        q: q_sprite,
                    })
                }
            } else {
                None
            };
            shade_fragment(
                target,
                vram,
                FragmentInput {
                    px: px as u32,
                    py: py as u32,
                    vert_rgba,
                    tex_coord,
                    fog_q8,
                    z,
                    suppress_z_write: false,
                },
            );
        }
    }
}

fn raster_triangle(
    target: RenderTarget<'_>,
    vram: &mut GsVram,
    mut verts: [GsVertex; 3],
    gouraud: bool,
) {
    // Capture provoking (last) vertex color before any CW vertex swap (`Play! GSH_OpenGL.cpp`).
    let flat_rgba = [verts[2].r, verts[2].g, verts[2].b, verts[2].a];

    let (x0_fp, y0_fp) = to_screen_fp(target.ctx, verts[0]);
    let (x1_fp, y1_fp) = to_screen_fp(target.ctx, verts[1]);
    let (x2_fp, y2_fp) = to_screen_fp(target.ctx, verts[2]);

    let prim = CoveragePrimitive::Triangle {
        x0_fp,
        y0_fp,
        x1_fp,
        y1_fp,
        x2_fp,
        y2_fp,
    };

    let (x0, y0) = (i64::from(x0_fp), i64::from(y0_fp));
    let (mut x1, mut y1) = (i64::from(x1_fp), i64::from(y1_fp));
    let (mut x2, mut y2) = (i64::from(x2_fp), i64::from(y2_fp));

    let mut area2 = edge_fn(x0, y0, x1, y1, x2, y2);
    if area2 == 0 {
        return;
    }
    if area2 < 0 {
        area2 = -area2;
        verts.swap(1, 2);
        core::mem::swap(&mut x1, &mut x2);
        core::mem::swap(&mut y1, &mut y2);
    }
    let denom = area2 as u128;
    let (s0, t0, q0) = vertex_stq_f64(verts[0]);
    let (s1, t1, q1) = vertex_stq_f64(verts[1]);
    let (s2, t2, q2) = vertex_stq_f64(verts[2]);

    let (min_x, max_x, min_y, max_y) = clipped_bbox(
        x0_fp.min(x1_fp).min(x2_fp),
        x0_fp.max(x1_fp).max(x2_fp),
        y0_fp.min(y1_fp).min(y2_fp),
        y0_fp.max(y1_fp).max(y2_fp),
        target.scissor,
    );

    for py in min_y..=max_y {
        if !scanmsk_allows_y(target.scanmsk, py as u32) {
            continue;
        }
        for px in min_x..=max_x {
            if !is_pixel_covered_active(&prim, px, py) {
                continue;
            }
            let (cx, cy) = pixel_sample_fp(px, py, ACTIVE_COVERAGE);
            let w0 = edge_fn(x1, y1, x2, y2, cx, cy).max(0) as u128;
            let w1 = edge_fn(x2, y2, x0, y0, cx, cy).max(0) as u128;
            let w2 = edge_fn(x0, y0, x1, y1, cx, cy).max(0) as u128;

            let z = ((w0 * u128::from(verts[0].z)
                + w1 * u128::from(verts[1].z)
                + w2 * u128::from(verts[2].z))
                / denom) as u32;

            // Always linearly interpolate fog across triangles in Q8 fixed-point regardless of `PRIM.IIP` (`G-023`).
            let fog_q8 = ((w0 * (u128::from(verts[0].fog) << 8)
                + w1 * (u128::from(verts[1].fog) << 8)
                + w2 * (u128::from(verts[2].fog) << 8))
                / denom) as u32;

            let vert_rgba = if gouraud {
                [
                    bilerp_u8(verts[0].r, verts[1].r, verts[2].r, w0, w1, w2, denom),
                    bilerp_u8(verts[0].g, verts[1].g, verts[2].g, w0, w1, w2, denom),
                    bilerp_u8(verts[0].b, verts[1].b, verts[2].b, w0, w1, w2, denom),
                    bilerp_u8(verts[0].a, verts[1].a, verts[2].a, w0, w1, w2, denom),
                ]
            } else {
                flat_rgba
            };

            let tex_coord = if target.tme {
                if target.fst {
                    let s_den = denom as i128;
                    let u_fp = (w0 as i128 * i128::from(verts[0].u_raw)
                        + w1 as i128 * i128::from(verts[1].u_raw)
                        + w2 as i128 * i128::from(verts[2].u_raw))
                    .div_euclid(s_den) as i32;
                    let v_fp = (w0 as i128 * i128::from(verts[0].v_raw)
                        + w1 as i128 * i128::from(verts[1].v_raw)
                        + w2 as i128 * i128::from(verts[2].v_raw))
                    .div_euclid(s_den) as i32;
                    Some(TexSampleCoord::Uv { u_fp, v_fp })
                } else {
                    let inv = 1.0 / (denom as f64);
                    let l0 = (w0 as f64) * inv;
                    let l1 = (w1 as f64) * inv;
                    let l2 = (w2 as f64) * inv;
                    let s = l0 * s0 + l1 * s1 + l2 * s2;
                    let t = l0 * t0 + l1 * t1 + l2 * t2;
                    let q = l0 * q0 + l1 * q1 + l2 * q2;
                    Some(stq_to_coord(s, t, q))
                }
            } else {
                None
            };

            shade_fragment(
                target,
                vram,
                FragmentInput {
                    px: px as u32,
                    py: py as u32,
                    vert_rgba,
                    tex_coord,
                    fog_q8,
                    z,
                    suppress_z_write: false,
                },
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use crate::regs::gs_reg;
    use crate::{GsState, PixelFormat};

    fn pack_xyz(x_px: i32, y_px: i32, z: u32) -> u64 {
        let x = ((x_px * 16) as u16) as u64;
        let y = ((y_px * 16) as u16) as u64;
        x | (y << 16) | (u64::from(z) << 32)
    }

    fn pack_xyz_fp(x_fp: i32, y_fp: i32, z: u32) -> u64 {
        let x = (x_fp as u16) as u64;
        let y = (y_fp as u16) as u64;
        x | (y << 16) | (u64::from(z) << 32)
    }

    fn pack_rgba(r: u8, g: u8, b: u8, a: u8) -> u64 {
        u64::from(r)
            | (u64::from(g) << 8)
            | (u64::from(b) << 16)
            | (u64::from(a) << 24)
            | (0x3F80_0000u64 << 32)
    }

    fn pack_scissor(x0: u64, x1: u64, y0: u64, y1: u64) -> u64 {
        x0 | (x1 << 16) | (y0 << 32) | (y1 << 48)
    }

    fn pack_frame(fbp: u64, fbw: u64, psm: u64, fbmsk: u64) -> u64 {
        fbp | (fbw << 16) | (psm << 24) | (fbmsk << 32)
    }

    fn pack_zbuf(zbp: u64, zsm: u64, zmsk: u64) -> u64 {
        zbp | (zsm << 24) | (zmsk << 32)
    }

    fn pack_test_z(zte: bool, ztst: u64) -> u64 {
        ((u64::from(zte)) << 16) | (ztst << 17)
    }

    fn setup_basic_32(gs: &mut GsState, w: u64, h: u64) {
        gs.write_internal_reg(gs_reg::PRMODECONT, 1);
        gs.write_internal_reg(gs_reg::FRAME_1, pack_frame(0, 1, 0x00, 0));
        gs.write_internal_reg(gs_reg::ZBUF_1, pack_zbuf(64, 0x00, 0));
        gs.write_internal_reg(gs_reg::SCISSOR_1, pack_scissor(0, w - 1, 0, h - 1));
        gs.write_internal_reg(gs_reg::XYOFFSET_1, 0);
        gs.write_internal_reg(gs_reg::TEST_1, pack_test_z(true, 1)); // ZTE=1, ZTST=ALWAYS
    }

    #[test]
    fn sprite_covers_half_open_rect_and_uses_last_vertex() {
        let mut gs = GsState::new();
        setup_basic_32(&mut gs, 16, 16);
        gs.write_internal_reg(gs_reg::PRIM, 6); // Sprite, CTXT=0
        gs.write_internal_reg(gs_reg::RGBAQ, pack_rgba(0x11, 0x22, 0x33, 0x44));
        gs.write_internal_reg(gs_reg::XYZ2, pack_xyz(2, 3, 10));
        gs.write_internal_reg(gs_reg::RGBAQ, pack_rgba(0xAA, 0xBB, 0xCC, 0x80));
        gs.write_internal_reg(gs_reg::XYZ2, pack_xyz(6, 5, 250));

        for y in 0..10u32 {
            for x in 0..10u32 {
                let got = gs
                    .vram
                    .read_page_pixel_raw(PixelFormat::Psmct32, 0, 1, x, y);
                let expected = if (2..6).contains(&x) && (3..5).contains(&y) {
                    0x80CC_BBAA
                } else {
                    0
                };
                assert_eq!(got, expected, "mismatch at ({x}, {y})");
                let got_z = gs
                    .vram
                    .read_page_pixel_raw(PixelFormat::Psmz32, 64, 1, x, y);
                let expected_z = if (2..6).contains(&x) && (3..5).contains(&y) {
                    250
                } else {
                    0
                };
                assert_eq!(got_z, expected_z, "z mismatch at ({x}, {y})");
            }
        }
    }

    #[test]
    fn small_triangles_follow_explicit_top_left_coverage_with_no_gaps_or_overdraw() {
        let mut gs = GsState::new();
        setup_basic_32(&mut gs, 16, 16);

        // Two triangles sharing diagonal (2,2)-(6,6) forming exact [2,6) x [2,6) square:
        // Upper-right tri (CW): (2,2), (6,2), (6,6) -> green (using IIP=0, last vtx color)
        // Lower-left tri (CCW): (2,2), (2,6), (6,6) -> blue
        gs.write_internal_reg(gs_reg::PRIM, 3); // Triangle, flat
        gs.write_internal_reg(gs_reg::RGBAQ, pack_rgba(0xFF, 0x00, 0x00, 0x80));
        gs.write_internal_reg(gs_reg::XYZ2, pack_xyz(2, 2, 100));
        gs.write_internal_reg(gs_reg::XYZ2, pack_xyz(6, 2, 100));
        gs.write_internal_reg(gs_reg::RGBAQ, pack_rgba(0x00, 0xFF, 0x00, 0x80));
        gs.write_internal_reg(gs_reg::XYZ2, pack_xyz(6, 6, 100));

        // Explicit hand-computed covered pixels for upper-right tri (2,2)-(6,2)-(6,6) at integer centers:
        // Edge (2,2)->(6,2) is top (dy=0,dx>0 -> included); edge (6,6)->(2,2) is left (dy<0 -> included!);
        // edge (6,2)->(6,6) is right (dy>0 -> excluded). Covers all (x, y) in [2,6)x[2,6) with x >= y:
        let tri1_expected: [(u32, u32); 10] = [
            (2, 2),
            (3, 2),
            (4, 2),
            (5, 2),
            (3, 3),
            (4, 3),
            (5, 3),
            (4, 4),
            (5, 4),
            (5, 5),
        ];
        for y in 0..8u32 {
            for x in 0..8u32 {
                let got = gs
                    .vram
                    .read_page_pixel_raw(PixelFormat::Psmct32, 0, 1, x, y);
                let exp = if tri1_expected.contains(&(x, y)) {
                    0x8000_FF00
                } else {
                    0
                };
                assert_eq!(got, exp, "tri1 pixel mismatch at ({x}, {y})");
            }
        }

        // Now draw lower-left triangle in CCW vertex order (2,2), (2,6), (6,6) with ALWAYS blue;
        // diagonal (2,2)->(6,6) goes down-right so it is non-top-left and excluded -> zero overdraw!
        gs.write_internal_reg(gs_reg::RGBAQ, pack_rgba(0xFF, 0x00, 0x00, 0x80));
        gs.write_internal_reg(gs_reg::XYZ2, pack_xyz(2, 2, 100));
        gs.write_internal_reg(gs_reg::XYZ2, pack_xyz(2, 6, 100));
        gs.write_internal_reg(gs_reg::RGBAQ, pack_rgba(0x00, 0x00, 0xFF, 0x80));
        gs.write_internal_reg(gs_reg::XYZ2, pack_xyz(6, 6, 100));

        for y in 0..8u32 {
            for x in 0..8u32 {
                let got = gs
                    .vram
                    .read_page_pixel_raw(PixelFormat::Psmct32, 0, 1, x, y);
                let exp = if tri1_expected.contains(&(x, y)) {
                    0x8000_FF00
                } else if (2..6).contains(&x) && (2..6).contains(&y) {
                    0x80FF_0000
                } else {
                    0
                };
                assert_eq!(got, exp, "shared-edge complement mismatch at ({x}, {y})");
            }
        }
    }

    #[test]
    fn gouraud_triangle_and_line_interpolate_rgb_and_z() {
        let mut gs = GsState::new();
        setup_basic_32(&mut gs, 16, 16);

        // Triangle with PRIM.IIP = 1: (0,0) red=(200,0,0,0x80) z=0, (8,0) green=(0,200,0,0x80) z=800,
        // (0,8) blue=(0,0,200,0x80) z=800.
        gs.write_internal_reg(gs_reg::PRIM, 3 | (1 << 3)); // Triangle + IIP
        gs.write_internal_reg(gs_reg::RGBAQ, pack_rgba(200, 0, 0, 0x80));
        gs.write_internal_reg(gs_reg::XYZ2, pack_xyz(0, 0, 0));
        gs.write_internal_reg(gs_reg::RGBAQ, pack_rgba(0, 200, 0, 0x80));
        gs.write_internal_reg(gs_reg::XYZ2, pack_xyz(8, 0, 800));
        gs.write_internal_reg(gs_reg::RGBAQ, pack_rgba(0, 0, 200, 0x80));
        gs.write_internal_reg(gs_reg::XYZ2, pack_xyz(0, 8, 800));

        // Sample (0,0): w0=1, w1=0, w2=0 -> RGB=(200,0,0), Z=0.
        assert_eq!(
            gs.vram
                .read_page_pixel_raw(PixelFormat::Psmct32, 0, 1, 0, 0),
            0x8000_00C8
        );
        assert_eq!(
            gs.vram
                .read_page_pixel_raw(PixelFormat::Psmz32, 64, 1, 0, 0),
            0
        );

        // Sample (4,0) on top edge: w0=1/2, w1=1/2, w2=0 -> RGB=(100,100,0), Z=400.
        assert_eq!(
            gs.vram
                .read_page_pixel_raw(PixelFormat::Psmct32, 0, 1, 4, 0),
            0x8000_6464
        );
        assert_eq!(
            gs.vram
                .read_page_pixel_raw(PixelFormat::Psmz32, 64, 1, 4, 0),
            400
        );

        // Sample (2,2): w0=1/2, w1=1/4, w2=1/4 -> RGB=(100,50,50), Z=400.
        assert_eq!(
            gs.vram
                .read_page_pixel_raw(PixelFormat::Psmct32, 0, 1, 2, 2),
            0x8032_3264
        );
        assert_eq!(
            gs.vram
                .read_page_pixel_raw(PixelFormat::Psmz32, 64, 1, 2, 2),
            400
        );
    }

    #[test]
    fn ztest_all_four_modes_and_zmsk() {
        let mut gs = GsState::new();
        setup_basic_32(&mut gs, 8, 8);

        let draw_1x1 = |gs: &mut GsState, x: i32, y: i32, z: u32, r: u8| {
            gs.write_internal_reg(gs_reg::PRIM, 6); // Sprite
            gs.write_internal_reg(gs_reg::XYZ2, pack_xyz(x, y, z));
            gs.write_internal_reg(gs_reg::RGBAQ, pack_rgba(r, 0, 0, 0x80));
            gs.write_internal_reg(gs_reg::XYZ2, pack_xyz(x + 1, y + 1, z));
        };

        // Initialize pixel (0,0) with ALWAYS: color R=10, Z=100.
        draw_1x1(&mut gs, 0, 0, 100, 10);
        assert_eq!(
            gs.vram
                .read_page_pixel_raw(PixelFormat::Psmct32, 0, 1, 0, 0)
                & 0xFF,
            10
        );

        // ZTST=0 (NEVER): neither color nor Z updates even with larger Z=500.
        gs.write_internal_reg(gs_reg::TEST_1, pack_test_z(true, 0));
        draw_1x1(&mut gs, 0, 0, 500, 20);
        assert_eq!(
            gs.vram
                .read_page_pixel_raw(PixelFormat::Psmct32, 0, 1, 0, 0)
                & 0xFF,
            10
        );
        assert_eq!(
            gs.vram
                .read_page_pixel_raw(PixelFormat::Psmz32, 64, 1, 0, 0),
            100
        );

        // ZTST=1 (ALWAYS) with ZMSK=1: color updates to 30, Z remains 100!
        gs.write_internal_reg(gs_reg::ZBUF_1, pack_zbuf(64, 0x00, 1));
        gs.write_internal_reg(gs_reg::TEST_1, pack_test_z(true, 1));
        draw_1x1(&mut gs, 0, 0, 50, 30);
        assert_eq!(
            gs.vram
                .read_page_pixel_raw(PixelFormat::Psmct32, 0, 1, 0, 0)
                & 0xFF,
            30
        );
        assert_eq!(
            gs.vram
                .read_page_pixel_raw(PixelFormat::Psmz32, 64, 1, 0, 0),
            100
        );

        // Unmask ZMSK=0. ZTST=2 (GEQUAL): Z=99 fails, Z=100 passes, Z=200 passes.
        gs.write_internal_reg(gs_reg::ZBUF_1, pack_zbuf(64, 0x00, 0));
        gs.write_internal_reg(gs_reg::TEST_1, pack_test_z(true, 2));
        draw_1x1(&mut gs, 0, 0, 99, 40);
        assert_eq!(
            gs.vram
                .read_page_pixel_raw(PixelFormat::Psmct32, 0, 1, 0, 0)
                & 0xFF,
            30
        );
        draw_1x1(&mut gs, 0, 0, 100, 45);
        assert_eq!(
            gs.vram
                .read_page_pixel_raw(PixelFormat::Psmct32, 0, 1, 0, 0)
                & 0xFF,
            45
        );
        draw_1x1(&mut gs, 0, 0, 200, 50);
        assert_eq!(
            gs.vram
                .read_page_pixel_raw(PixelFormat::Psmct32, 0, 1, 0, 0)
                & 0xFF,
            50
        );
        assert_eq!(
            gs.vram
                .read_page_pixel_raw(PixelFormat::Psmz32, 64, 1, 0, 0),
            200
        );

        // ZTST=3 (GREATER): Z=200 fails, Z=201 passes!
        gs.write_internal_reg(gs_reg::TEST_1, pack_test_z(true, 3));
        draw_1x1(&mut gs, 0, 0, 200, 60);
        assert_eq!(
            gs.vram
                .read_page_pixel_raw(PixelFormat::Psmct32, 0, 1, 0, 0)
                & 0xFF,
            50
        );
        draw_1x1(&mut gs, 0, 0, 201, 70);
        assert_eq!(
            gs.vram
                .read_page_pixel_raw(PixelFormat::Psmct32, 0, 1, 0, 0)
                & 0xFF,
            70
        );
        assert_eq!(
            gs.vram
                .read_page_pixel_raw(PixelFormat::Psmz32, 64, 1, 0, 0),
            201
        );
    }

    #[test]
    fn scissor_xyoffset_fbmsk_and_psm_16_24() {
        let mut gs = GsState::new();
        gs.write_internal_reg(gs_reg::PRMODECONT, 1);
        gs.write_internal_reg(gs_reg::ZBUF_1, pack_zbuf(64, 0x00, 1));
        gs.write_internal_reg(gs_reg::TEST_1, pack_test_z(false, 1));

        // 1. Scissor + XYOFFSET test in PSMCT24 preserving top byte 0xAB.
        gs.vram
            .write_page_pixel_raw(PixelFormat::Psmct32, 0, 1, 2, 2, 0xAB11_2233);
        gs.vram
            .write_page_pixel_raw(PixelFormat::Psmct32, 0, 1, 4, 2, 0xAB11_2233);
        // Set XYOFFSET = (100, 200) pixels, SCISSOR = [1..=3] x [2..=3]
        gs.write_internal_reg(gs_reg::XYOFFSET_1, (100 * 16) | ((200 * 16) << 32));
        gs.write_internal_reg(gs_reg::SCISSOR_1, pack_scissor(1, 3, 2, 3));
        // PSMCT24 (0x01) with FBMSK masking Green channel (0x0000_FF00).
        gs.write_internal_reg(gs_reg::FRAME_1, pack_frame(0, 1, 0x01, 0x0000_FF00));
        gs.write_internal_reg(gs_reg::PRIM, 6);
        gs.write_internal_reg(gs_reg::XYZ2, pack_xyz(100, 200, 0));
        gs.write_internal_reg(gs_reg::RGBAQ, pack_rgba(0x77, 0x88, 0x99, 0xFF));
        gs.write_internal_reg(gs_reg::XYZ2, pack_xyz(106, 206, 0));

        // (2,2) inside scissor: upper byte 0xAB preserved, G kept at 0x22, R=0x77, B=0x99!
        assert_eq!(
            gs.vram
                .read_page_pixel_raw(PixelFormat::Psmct32, 0, 1, 2, 2),
            0xAB99_2277
        );
        // (4,2) outside scissor: untouched!
        assert_eq!(
            gs.vram
                .read_page_pixel_raw(PixelFormat::Psmct32, 0, 1, 4, 2),
            0xAB11_2233
        );

        // 2. PSMCT16 with FBMSK applied before format conversion (`bit 63` preserves alpha bit 15).
        gs.write_internal_reg(gs_reg::FRAME_1, pack_frame(10, 1, 0x02, 0));
        gs.write_internal_reg(gs_reg::XYOFFSET_1, 0);
        gs.write_internal_reg(gs_reg::SCISSOR_1, pack_scissor(0, 7, 0, 7));
        gs.write_internal_reg(gs_reg::PRIM, 6);
        gs.write_internal_reg(gs_reg::XYZ2, pack_xyz(0, 0, 0));
        // R=0xFF(31), G=0x00(0), B=0x00(0), A=0x80(1) -> 0x801F
        gs.write_internal_reg(gs_reg::RGBAQ, pack_rgba(0xFF, 0x00, 0x00, 0x80));
        gs.write_internal_reg(gs_reg::XYZ2, pack_xyz(2, 2, 0));
        assert_eq!(
            gs.vram
                .read_page_pixel_raw(PixelFormat::Psmct16, 10, 1, 1, 1),
            0x801F
        );

        // Now mask R and alpha MSB (FBMSK = 0x8000_00FF), draw G=0xFF, A=0 -> R5=31, G5=31, B5=0, A1=1 -> 0x83FF!
        gs.write_internal_reg(gs_reg::FRAME_1, pack_frame(10, 1, 0x02, 0x8000_00FF));
        gs.write_internal_reg(gs_reg::XYZ2, pack_xyz(0, 0, 0));
        gs.write_internal_reg(gs_reg::RGBAQ, pack_rgba(0x00, 0xFF, 0x00, 0x00));
        gs.write_internal_reg(gs_reg::XYZ2, pack_xyz(2, 2, 0));
        assert_eq!(
            gs.vram
                .read_page_pixel_raw(PixelFormat::Psmct16, 10, 1, 1, 1),
            0x83FF
        );
    }

    #[test]
    fn strip_fan_line_point_and_adc_xyz3_rules() {
        let mut gs = GsState::new();
        setup_basic_32(&mut gs, 16, 16);

        // 1. Point snaps subpixel coordinates near integer center.
        gs.write_internal_reg(gs_reg::PRIM, 0); // Point
        gs.write_internal_reg(gs_reg::RGBAQ, pack_rgba(0x55, 0x66, 0x77, 0x80));
        // 2.25 -> snaps to x=2; 3.4 -> snaps to y=3
        gs.write_internal_reg(gs_reg::XYZ2, pack_xyz_fp(2 * 16 + 4, 3 * 16 + 6, 1));
        assert_eq!(
            gs.vram
                .read_page_pixel_raw(PixelFormat::Psmct32, 0, 1, 2, 3),
            0x8077_6655
        );

        // 2. LineStrip with ADC (XYZ3) skips masked segment without breaking subsequent vertex!
        gs.write_internal_reg(gs_reg::PRIM, 2); // LineStrip
        gs.write_internal_reg(gs_reg::RGBAQ, pack_rgba(0xEE, 0x00, 0x00, 0x80));
        gs.write_internal_reg(gs_reg::XYZ2, pack_xyz(0, 0, 1));
        gs.write_internal_reg(gs_reg::XYZ3, pack_xyz(4, 0, 1)); // ADC: culled segment (0,0)-(4,0)
        gs.write_internal_reg(gs_reg::XYZ2, pack_xyz(4, 3, 1)); // Drawn segment (4,0)-(4,3)
                                                                // Hand derivation (`IntegerCenterHalfOpenLine`): culled segment leaves (1,0)=0;
                                                                // half-open vertical segment (4,0)->(4,3) draws (4,0),(4,1),(4,2) and omits final (4,3).
        assert_eq!(
            gs.vram
                .read_page_pixel_raw(PixelFormat::Psmct32, 0, 1, 1, 0),
            0
        );
        for y in 0..3u32 {
            assert_eq!(
                gs.vram
                    .read_page_pixel_raw(PixelFormat::Psmct32, 0, 1, 4, y),
                0x8000_00EE,
                "line segment missing pixel (4,{y})"
            );
        }
        assert_eq!(
            gs.vram
                .read_page_pixel_raw(PixelFormat::Psmct32, 0, 1, 4, 3),
            0,
            "half-open line must omit final endpoint (4,3)"
        );

        // 3. TriangleFan keeps hub vertex v0=(8,8) across 4 kicks, with v3 using XYZ3 ADC.
        gs.write_internal_reg(gs_reg::PRIM, 5); // TriangleFan
        gs.write_internal_reg(gs_reg::RGBAQ, pack_rgba(0x10, 0x20, 0x30, 0x80));
        gs.write_internal_reg(gs_reg::XYZ2, pack_xyz(8, 8, 1)); // v0 hub
        gs.write_internal_reg(gs_reg::XYZ2, pack_xyz(12, 8, 1)); // v1
        gs.write_internal_reg(gs_reg::XYZ2, pack_xyz(12, 12, 1)); // v2 -> draws (v0, v1, v2)
                                                                  // Check pixel inside (v0,v1,v2): (11, 9)
        assert_eq!(
            gs.vram
                .read_page_pixel_raw(PixelFormat::Psmct32, 0, 1, 11, 9),
            0x8030_2010
        );
        // v3 with XYZ3: skips tri (8,8)-(12,12)-(8,12), shifts queue to [v0=(8,8), v3=(8,12)]!
        gs.write_internal_reg(gs_reg::RGBAQ, pack_rgba(0x90, 0x80, 0x70, 0x80));
        gs.write_internal_reg(gs_reg::XYZ3, pack_xyz(8, 12, 1));
        assert_eq!(
            gs.vram
                .read_page_pixel_raw(PixelFormat::Psmct32, 0, 1, 9, 11),
            0
        );
        // v4 with XYZ2: draws (v0=(8,8), v3=(8,12), v4=(6,10))! Pixel (7,10) is strictly inside!
        gs.write_internal_reg(gs_reg::RGBAQ, pack_rgba(0xAA, 0x55, 0x11, 0x80));
        gs.write_internal_reg(gs_reg::XYZ2, pack_xyz(6, 10, 1));
        assert_eq!(
            gs.vram
                .read_page_pixel_raw(PixelFormat::Psmct32, 0, 1, 7, 10),
            0x8011_55AA
        );
    }

    #[test]
    fn prmode_context2_gouraud_line_and_psmz16_truncation() {
        let mut gs = GsState::new();
        // Configure Context 2 (`FRAME_2`, `ZBUF_2`, `SCISSOR_2`, `TEST_2`), selected via `PRMODE` with `PRMODECONT=0`.
        gs.write_internal_reg(gs_reg::PRMODECONT, 0);
        gs.write_internal_reg(gs_reg::PRMODE, (1 << 3) | (1 << 9)); // IIP=1, CTXT=1
        gs.write_internal_reg(gs_reg::FRAME_2, pack_frame(20, 1, 0x0A, 0)); // PSMCT16S at page 20
        gs.write_internal_reg(gs_reg::ZBUF_2, pack_zbuf(80, 0x02, 0)); // PSMZ16 at page 80
        gs.write_internal_reg(gs_reg::SCISSOR_2, pack_scissor(0, 15, 0, 15));
        gs.write_internal_reg(gs_reg::XYOFFSET_2, 0);
        gs.write_internal_reg(gs_reg::TEST_2, pack_test_z(true, 1));

        // PRIM sets Line topology ONLY (`IIP=0, CTXT=0` ignored because `PRMODECONT=0`).
        gs.write_internal_reg(gs_reg::PRIM, 1); // Line
        gs.write_internal_reg(gs_reg::RGBAQ, pack_rgba(0, 0, 0, 0));
        gs.write_internal_reg(gs_reg::XYZF2, pack_xyz(0, 2, 0x12_0000)); // masked to 0x0000 in PSMZ16
        gs.write_internal_reg(gs_reg::RGBAQ, pack_rgba(248, 0, 248, 0x80));
        gs.write_internal_reg(gs_reg::XYZF2, pack_xyz(4, 2, 0x12_0400)); // masked to 0x0400

        // Midpoint x=2: R=124(15), G=0, B=124(15), A=0x40(0); Z = 0x12_0200 & 0xFFFF = 0x0200.
        // Half-open rule leaves final endpoint (4,2) unwritten (0).
        let got_mid = gs
            .vram
            .read_page_pixel_raw(PixelFormat::Psmct16s, 20, 1, 2, 2);
        assert_eq!(got_mid, 15 | (15 << 10));
        assert_eq!(
            gs.vram
                .read_page_pixel_raw(PixelFormat::Psmz16, 80, 1, 2, 2),
            0x0200
        );
        assert_eq!(
            gs.vram
                .read_page_pixel_raw(PixelFormat::Psmct16s, 20, 1, 4, 2),
            0
        );
    }

    #[test]
    fn textured_point_line_reversed_sprite_and_stq_zero_fallback() {
        let mut gs = GsState::new();
        setup_basic_32(&mut gs, 16, 16);
        // 4x4 PSMCT32 texture at block 64 (`TBP0=64`, `TBW=1`, `TW=2 (4px)`, `TH=2 (4px)`), Decal TCC=1.
        for ty in 0..4u32 {
            for tx in 0..4u32 {
                let c = 0x8000_0000 | (tx * 40 + 10) | ((ty * 50 + 20) << 8) | ((tx + ty) << 16);
                gs.vram
                    .write_pixel_raw(PixelFormat::Psmct32, 64, 1, tx, ty, c);
            }
        }
        let tex0 = 64u64 | (1 << 14) | (2 << 26) | (2 << 30) | (1 << 34) | (1 << 35); // Decal TCC=1
        gs.write_internal_reg(gs_reg::TEX0_1, tex0);
        gs.write_internal_reg(gs_reg::CLAMP_1, 0x05); // WMS=1 CLAMP, WMT=1 CLAMP

        // 1. Textured Point with FST=1 (`PRIM = Point | TME | FST` = 0 | 16 | 256 = 0x110) at UV=(2.0, 3.0).
        gs.write_internal_reg(gs_reg::PRIM, 0x110);
        gs.write_internal_reg(gs_reg::UV, (2 * 16) | ((3 * 16) << 16));
        gs.write_internal_reg(gs_reg::RGBAQ, pack_rgba(0xFF, 0xFF, 0xFF, 0x80));
        gs.write_internal_reg(gs_reg::XYZ2, pack_xyz(1, 1, 1));
        assert_eq!(
            gs.vram
                .read_page_pixel_raw(PixelFormat::Psmct32, 0, 1, 1, 1),
            gs.vram.read_pixel_raw(PixelFormat::Psmct32, 64, 1, 2, 3)
        );

        // 2. Textured Line with FST=0 ST/Q (`Q == 0` falls back to `1.0`): (4,1)->(8,1) s=0.0..1.0.
        gs.write_internal_reg(gs_reg::PRIM, 0x011); // Line | TME
        gs.write_internal_reg(
            gs_reg::ST,
            u64::from(0.0f32.to_bits() & !0xFF) | (u64::from(0.0f32.to_bits() & !0xFF) << 32),
        );
        gs.write_internal_reg(gs_reg::RGBAQ, 0x0080_8080); // Q=0 -> fallback 1.0
        gs.write_internal_reg(gs_reg::XYZ2, pack_xyz(4, 1, 1));
        gs.write_internal_reg(
            gs_reg::ST,
            u64::from(1.0f32.to_bits() & !0xFF) | (u64::from(0.0f32.to_bits() & !0xFF) << 32),
        );
        gs.write_internal_reg(gs_reg::RGBAQ, 0x0080_8080);
        gs.write_internal_reg(gs_reg::XYZ2, pack_xyz(8, 1, 1));
        // Half-open line draws x=4..7 (`s = 0, 0.25, 0.5, 0.75` -> texels `0, 1, 2, 3`) and leaves x=8 clear.
        for x in 4..8u32 {
            assert_eq!(
                gs.vram
                    .read_page_pixel_raw(PixelFormat::Psmct32, 0, 1, x, 1),
                gs.vram
                    .read_pixel_raw(PixelFormat::Psmct32, 64, 1, x - 4, 0)
            );
        }
        assert_eq!(
            gs.vram
                .read_page_pixel_raw(PixelFormat::Psmct32, 0, 1, 8, 1),
            0
        );

        // 3. Reversed-corner textured Sprite (`PRIM = 6 | 16 | 256 = 0x116`), 2x magnification `(12,12)->(4,4)` UV=(4,4)->(0,0).
        gs.write_internal_reg(gs_reg::PRIM, 0x116);
        gs.write_internal_reg(gs_reg::UV, (4 * 16) | ((4 * 16) << 16));
        gs.write_internal_reg(gs_reg::XYZ2, pack_xyz(12, 12, 1));
        gs.write_internal_reg(gs_reg::UV, 0);
        gs.write_internal_reg(gs_reg::XYZ2, pack_xyz(4, 4, 1));
        assert_eq!(
            gs.vram
                .read_page_pixel_raw(PixelFormat::Psmct32, 0, 1, 4, 4),
            gs.vram.read_pixel_raw(PixelFormat::Psmct32, 64, 1, 0, 0)
        );
        assert_eq!(
            gs.vram
                .read_page_pixel_raw(PixelFormat::Psmct32, 0, 1, 11, 11),
            gs.vram.read_pixel_raw(PixelFormat::Psmct32, 64, 1, 3, 3)
        );
    }

    fn pack_xyzf(x_px: i32, y_px: i32, z24: u32, fog: u8) -> u64 {
        let x = ((x_px * 16) as u16) as u64;
        let y = ((y_px * 16) as u16) as u64;
        x | (y << 16) | (u64::from(z24 & 0x00FF_FFFF) << 32) | (u64::from(fog) << 56)
    }

    #[allow(clippy::too_many_arguments)]
    fn pack_test_full(
        ate: bool,
        atst: u8,
        aref: u8,
        afail: u8,
        date: bool,
        datm: u8,
        zte: bool,
        ztst: u8,
    ) -> u64 {
        u64::from(ate)
            | (u64::from(atst & 0x7) << 1)
            | (u64::from(aref) << 4)
            | (u64::from(afail & 0x3) << 12)
            | (u64::from(date) << 14)
            | (u64::from(datm & 0x1) << 15)
            | (u64::from(zte) << 16)
            | (u64::from(ztst & 0x3) << 17)
    }

    fn pack_alpha_reg(a: u8, b: u8, c: u8, d: u8, fix: u8) -> u64 {
        u64::from(a & 3)
            | (u64::from(b & 3) << 2)
            | (u64::from(c & 3) << 4)
            | (u64::from(d & 3) << 6)
            | (u64::from(fix) << 32)
    }

    #[test]
    fn alpha_test_afail_modes_interact_with_ztest_date_and_fba() {
        let mut gs = GsState::new();
        setup_basic_32(&mut gs, 32, 32);

        // Seed [0..32, 0..32] with FB = 0x2233_4455 (A=0x22, bit7=0) and Z = 100.
        gs.write_internal_reg(
            gs_reg::TEST_1,
            pack_test_full(false, 1, 0, 0, false, 0, true, 1),
        );
        gs.write_internal_reg(gs_reg::PRIM, 6);
        gs.write_internal_reg(gs_reg::RGBAQ, pack_rgba(0x55, 0x44, 0x33, 0x22));
        gs.write_internal_reg(gs_reg::XYZ2, pack_xyz(0, 0, 100));
        gs.write_internal_reg(gs_reg::XYZ2, pack_xyz(32, 32, 100));

        // 1. AFAIL=KEEP (0) with ATST=GREATER (6), AREF=0x80, src A=0x40 (fails), Z=200 (passes GEQUAL):
        // Neither FB nor ZB updated.
        gs.write_internal_reg(
            gs_reg::TEST_1,
            pack_test_full(true, 6, 0x80, 0, false, 0, true, 2),
        );
        gs.write_internal_reg(gs_reg::RGBAQ, pack_rgba(0xAA, 0xBB, 0xCC, 0x40));
        gs.write_internal_reg(gs_reg::XYZ2, pack_xyz(0, 0, 200));
        gs.write_internal_reg(gs_reg::XYZ2, pack_xyz(4, 4, 200));
        assert_eq!(
            gs.vram
                .read_page_pixel_raw(PixelFormat::Psmct32, 0, 1, 1, 1),
            0x2233_4455
        );
        assert_eq!(
            gs.vram
                .read_page_pixel_raw(PixelFormat::Psmz32, 64, 1, 1, 1),
            100
        );

        // 2. AFAIL=FB_ONLY (1): Z=200 passes -> FB updated (including A), Z stays 100!
        gs.write_internal_reg(
            gs_reg::TEST_1,
            pack_test_full(true, 6, 0x80, 1, false, 0, true, 2),
        );
        gs.write_internal_reg(gs_reg::XYZ2, pack_xyz(4, 0, 200));
        gs.write_internal_reg(gs_reg::XYZ2, pack_xyz(8, 4, 200));
        assert_eq!(
            gs.vram
                .read_page_pixel_raw(PixelFormat::Psmct32, 0, 1, 5, 1),
            0x40CC_BBAA
        );
        assert_eq!(
            gs.vram
                .read_page_pixel_raw(PixelFormat::Psmz32, 64, 1, 5, 1),
            100
        );

        // 2b. AFAIL=FB_ONLY (1) when Z-test FAILS (Z=50 < 100): neither FB nor Z updated!
        gs.write_internal_reg(gs_reg::RGBAQ, pack_rgba(0xFF, 0x00, 0x00, 0x40));
        gs.write_internal_reg(gs_reg::XYZ2, pack_xyz(4, 0, 50));
        gs.write_internal_reg(gs_reg::XYZ2, pack_xyz(8, 4, 50));
        assert_eq!(
            gs.vram
                .read_page_pixel_raw(PixelFormat::Psmct32, 0, 1, 5, 1),
            0x40CC_BBAA
        );

        // 3. AFAIL=ZB_ONLY (2): Z=250 passes -> FB stays 0x2233_4455, Z becomes 250!
        gs.write_internal_reg(
            gs_reg::TEST_1,
            pack_test_full(true, 6, 0x80, 2, false, 0, true, 2),
        );
        gs.write_internal_reg(gs_reg::RGBAQ, pack_rgba(0x11, 0x22, 0x33, 0x40));
        gs.write_internal_reg(gs_reg::XYZ2, pack_xyz(8, 0, 250));
        gs.write_internal_reg(gs_reg::XYZ2, pack_xyz(12, 4, 250));
        assert_eq!(
            gs.vram
                .read_page_pixel_raw(PixelFormat::Psmct32, 0, 1, 9, 1),
            0x2233_4455
        );
        assert_eq!(
            gs.vram
                .read_page_pixel_raw(PixelFormat::Psmz32, 64, 1, 9, 1),
            250
        );

        // 4. AFAIL=RGB_ONLY (3) with FBA=1: RGB updated, dst alpha 0x22 preserved (NOT forced to 0xA2), Z stays 100!
        gs.write_internal_reg(gs_reg::FBA_1, 1);
        gs.write_internal_reg(
            gs_reg::TEST_1,
            pack_test_full(true, 6, 0x80, 3, false, 0, true, 2),
        );
        gs.write_internal_reg(gs_reg::RGBAQ, pack_rgba(0x10, 0x20, 0x30, 0x40));
        gs.write_internal_reg(gs_reg::XYZ2, pack_xyz(12, 0, 300));
        gs.write_internal_reg(gs_reg::XYZ2, pack_xyz(16, 4, 300));
        assert_eq!(
            gs.vram
                .read_page_pixel_raw(PixelFormat::Psmct32, 0, 1, 13, 1),
            0x2230_2010
        );
        assert_eq!(
            gs.vram
                .read_page_pixel_raw(PixelFormat::Psmz32, 64, 1, 13, 1),
            100
        );

        // 5. Passing ATE with FBA=1 sets alpha bit 7 (`0x40 | 0x80 = 0xC0`), then DATE DATM=1 passes ONLY where bit 7==1.
        gs.write_internal_reg(
            gs_reg::TEST_1,
            pack_test_full(true, 2, 0x80, 0, false, 0, true, 2),
        );
        gs.write_internal_reg(gs_reg::RGBAQ, pack_rgba(0x01, 0x02, 0x03, 0x40));
        gs.write_internal_reg(gs_reg::XYZ2, pack_xyz(16, 0, 200));
        gs.write_internal_reg(gs_reg::XYZ2, pack_xyz(20, 4, 200));
        assert_eq!(
            gs.vram
                .read_page_pixel_raw(PixelFormat::Psmct32, 0, 1, 17, 1),
            0xC003_0201
        );

        // DATE=1, DATM=1 (pass only if dst bit7==1) over [12..24, 0..4]: (13,1) has A=0x22 (fails -> unchanged),
        // (17,1) has A=0xC0 (passes -> updated + Z becomes 400).
        gs.write_internal_reg(gs_reg::FBA_1, 0);
        gs.write_internal_reg(
            gs_reg::TEST_1,
            pack_test_full(false, 1, 0, 0, true, 1, true, 2),
        );
        gs.write_internal_reg(gs_reg::RGBAQ, pack_rgba(0xEE, 0xDD, 0xCC, 0x10));
        gs.write_internal_reg(gs_reg::XYZ2, pack_xyz(12, 0, 400));
        gs.write_internal_reg(gs_reg::XYZ2, pack_xyz(24, 4, 400));
        assert_eq!(
            gs.vram
                .read_page_pixel_raw(PixelFormat::Psmct32, 0, 1, 13, 1),
            0x2230_2010
        );
        assert_eq!(
            gs.vram
                .read_page_pixel_raw(PixelFormat::Psmz32, 64, 1, 13, 1),
            100
        );
        assert_eq!(
            gs.vram
                .read_page_pixel_raw(PixelFormat::Psmct32, 0, 1, 17, 1),
            0x10CC_DDEE
        );
        assert_eq!(
            gs.vram
                .read_page_pixel_raw(PixelFormat::Psmz32, 64, 1, 17, 1),
            400
        );

        // 6. AFAIL=RGB_ONLY on PSMCT16 behaves as FB_ONLY (overwriting bit 15, matching GS Manual §3.7.3 + PCSX2 v2.8.2; `G-024`).
        gs.write_internal_reg(gs_reg::FRAME_1, pack_frame(16, 1, 0x02, 0)); // PSMCT16 page 16
        gs.write_internal_reg(
            gs_reg::TEST_1,
            pack_test_full(false, 1, 0, 0, false, 0, true, 1),
        );
        gs.write_internal_reg(gs_reg::RGBAQ, pack_rgba(0xF8, 0x00, 0x00, 0x80)); // A1=1, R5=31 -> 0x801F
        gs.write_internal_reg(gs_reg::XYZ2, pack_xyz(0, 0, 100));
        gs.write_internal_reg(gs_reg::XYZ2, pack_xyz(4, 4, 100));
        assert_eq!(
            gs.vram
                .read_page_pixel_raw(PixelFormat::Psmct16, 16, 1, 1, 1),
            0x801F
        );
        gs.write_internal_reg(
            gs_reg::TEST_1,
            pack_test_full(true, 0, 0, 3, false, 0, true, 1), // NEVER + RGB_ONLY
        );
        gs.write_internal_reg(gs_reg::FBA_1, 0);
        gs.write_internal_reg(gs_reg::RGBAQ, pack_rgba(0x00, 0xF8, 0x00, 0x00)); // G5=31, A1=0
        gs.write_internal_reg(gs_reg::XYZ2, pack_xyz(0, 0, 200));
        gs.write_internal_reg(gs_reg::XYZ2, pack_xyz(4, 4, 200));
        // Overwrites bit 15 -> 0 (`0x03E0`) and leaves Z at 100.
        assert_eq!(
            gs.vram
                .read_page_pixel_raw(PixelFormat::Psmct16, 16, 1, 1, 1),
            0x03E0
        );
        assert_eq!(
            gs.vram
                .read_page_pixel_raw(PixelFormat::Psmz32, 64, 1, 1, 1),
            100
        );
        // With FBA=1 and AFAIL=RGB_ONLY on PSMCT16, bit 15 is forced to 1 (`0x801F`) while Z stays 100.
        gs.write_internal_reg(gs_reg::FBA_1, 1);
        gs.write_internal_reg(gs_reg::RGBAQ, pack_rgba(0xF8, 0x00, 0x00, 0x00)); // R5=31, A1=0 -> FBA=1 sets bit 15
        gs.write_internal_reg(gs_reg::XYZ2, pack_xyz(0, 0, 250));
        gs.write_internal_reg(gs_reg::XYZ2, pack_xyz(4, 4, 250));
        assert_eq!(
            gs.vram
                .read_page_pixel_raw(PixelFormat::Psmct16, 16, 1, 1, 1),
            0x801F
        );
        assert_eq!(
            gs.vram
                .read_page_pixel_raw(PixelFormat::Psmz32, 64, 1, 1, 1),
            100
        );

        // 7. PSMCT24 `DATE` evaluates bit 31 of the shared 32-bit eDRAM word and `ALPHA C=Ad` resolves to `0x80` (`G-025`).
        gs.write_internal_reg(gs_reg::FBA_1, 0);
        gs.write_internal_reg(gs_reg::FRAME_1, pack_frame(0, 1, 0x00, 0)); // seed PSMCT32 word
        gs.write_internal_reg(
            gs_reg::TEST_1,
            pack_test_full(false, 1, 0, 0, false, 0, true, 1),
        );
        gs.write_internal_reg(gs_reg::RGBAQ, pack_rgba(40, 80, 120, 0xC0)); // shared upper byte 0xC0 (bit31=1)
        gs.write_internal_reg(gs_reg::XYZ2, pack_xyz(0, 8, 100));
        gs.write_internal_reg(gs_reg::XYZ2, pack_xyz(8, 12, 100));
        gs.write_internal_reg(gs_reg::FRAME_1, pack_frame(0, 1, 0x01, 0)); // switch to PSMCT24
                                                                           // DATE DATM=0 rejects because shared bit 31 == 1:
        gs.write_internal_reg(
            gs_reg::TEST_1,
            pack_test_full(false, 1, 0, 0, true, 0, true, 1),
        );
        gs.write_internal_reg(gs_reg::RGBAQ, pack_rgba(220, 60, 40, 0x10));
        gs.write_internal_reg(gs_reg::XYZ2, pack_xyz(0, 8, 200));
        gs.write_internal_reg(gs_reg::XYZ2, pack_xyz(4, 12, 200));
        assert_eq!(
            gs.vram
                .read_page_pixel_raw(PixelFormat::Psmct32, 0, 1, 1, 9),
            0xC078_5028
        );
        // ALPHA C=Ad (`(Cs - 0) * Ad >> 7`) uses Ad=0x80 (unity) while preserving shared upper byte 0xC0:
        gs.write_internal_reg(
            gs_reg::TEST_1,
            pack_test_full(false, 1, 0, 0, false, 0, true, 1),
        );
        gs.write_internal_reg(gs_reg::ALPHA_1, pack_alpha_reg(0, 2, 1, 2, 0));
        gs.write_internal_reg(gs_reg::PRIM, 6 | (1 << 6)); // Sprite | ABE
        gs.write_internal_reg(gs_reg::RGBAQ, pack_rgba(200, 160, 80, 0x10));
        gs.write_internal_reg(gs_reg::XYZ2, pack_xyz(4, 8, 200));
        gs.write_internal_reg(gs_reg::XYZ2, pack_xyz(8, 12, 200));
        assert_eq!(
            gs.vram
                .read_page_pixel_raw(PixelFormat::Psmct32, 0, 1, 5, 9),
            0xC050_A0C8
        );
    }

    #[test]
    fn alpha_blending_colclamp_pabe_and_16bit_dst_alpha_ad() {
        let mut gs = GsState::new();
        setup_basic_32(&mut gs, 32, 32);

        // Backdrop Cd = (200, 40, 100), Ad = 0x40.
        gs.write_internal_reg(gs_reg::PRIM, 6);
        gs.write_internal_reg(gs_reg::RGBAQ, pack_rgba(200, 40, 100, 0x40));
        gs.write_internal_reg(gs_reg::XYZ2, pack_xyz(0, 0, 1));
        gs.write_internal_reg(gs_reg::XYZ2, pack_xyz(32, 32, 1));

        // Additive (Cs - 0) * FIX(0x80) >> 7 + Cd with Cs=(100, 20, 200) -> raw (300, 60, 300).
        gs.write_internal_reg(gs_reg::ALPHA_1, pack_alpha_reg(0, 2, 2, 1, 0x80));
        gs.write_internal_reg(gs_reg::PRIM, 6 | (1 << 6)); // Sprite + ABE

        // COLCLAMP=1 -> clamps to (255, 60, 255), A = As = 0x55.
        gs.write_internal_reg(gs_reg::COLCLAMP, 1);
        gs.write_internal_reg(gs_reg::RGBAQ, pack_rgba(100, 20, 200, 0x55));
        gs.write_internal_reg(gs_reg::XYZ2, pack_xyz(0, 0, 1));
        gs.write_internal_reg(gs_reg::XYZ2, pack_xyz(4, 4, 1));
        assert_eq!(
            gs.vram
                .read_page_pixel_raw(PixelFormat::Psmct32, 0, 1, 1, 1),
            0x55FF_3CFF
        );

        // COLCLAMP=0 -> wraps & 0xFF: (44, 60, 44).
        gs.write_internal_reg(gs_reg::COLCLAMP, 0);
        gs.write_internal_reg(gs_reg::XYZ2, pack_xyz(4, 0, 1));
        gs.write_internal_reg(gs_reg::XYZ2, pack_xyz(8, 4, 1));
        assert_eq!(
            gs.vram
                .read_page_pixel_raw(PixelFormat::Psmct32, 0, 1, 5, 1),
            0x552C_3C2C
        );

        // PABE=1 with COLCLAMP=1: As=0x7F -> unblended (100, 20, 200); As=0x80 -> blended (255, 60, 255).
        gs.write_internal_reg(gs_reg::COLCLAMP, 1);
        gs.write_internal_reg(gs_reg::PABE, 1);
        gs.write_internal_reg(gs_reg::RGBAQ, pack_rgba(100, 20, 200, 0x7F));
        gs.write_internal_reg(gs_reg::XYZ2, pack_xyz(8, 0, 1));
        gs.write_internal_reg(gs_reg::XYZ2, pack_xyz(12, 4, 1));
        assert_eq!(
            gs.vram
                .read_page_pixel_raw(PixelFormat::Psmct32, 0, 1, 9, 1),
            0x7FC8_1464
        );
        gs.write_internal_reg(gs_reg::RGBAQ, pack_rgba(100, 20, 200, 0x80));
        gs.write_internal_reg(gs_reg::XYZ2, pack_xyz(12, 0, 1));
        gs.write_internal_reg(gs_reg::XYZ2, pack_xyz(16, 4, 1));
        assert_eq!(
            gs.vram
                .read_page_pixel_raw(PixelFormat::Psmct32, 0, 1, 13, 1),
            0x80FF_3CFF
        );

        // 16-bit destination alpha Ad unpacking (`G-026`, `FETCHED` Play! `a1 * 128` -> 0x80 unity):
        // C = Ad, A = Cs, B = 0, D = 0 -> (Cs * Ad) >> 7.
        gs.write_internal_reg(gs_reg::PABE, 0);
        gs.write_internal_reg(gs_reg::FRAME_1, pack_frame(16, 1, 0x02, 0)); // PSMCT16 page 16
        gs.write_internal_reg(gs_reg::PRIM, 6); // ABE=0 seed
        gs.write_internal_reg(gs_reg::RGBAQ, pack_rgba(0, 0, 0, 0x00)); // bit 15 = 0 -> Ad = 0x00
        gs.write_internal_reg(gs_reg::XYZ2, pack_xyz(0, 0, 1));
        gs.write_internal_reg(gs_reg::XYZ2, pack_xyz(4, 4, 1));
        gs.write_internal_reg(gs_reg::RGBAQ, pack_rgba(0, 0, 0, 0x80)); // bit 15 = 1 -> Ad = 0x80
        gs.write_internal_reg(gs_reg::XYZ2, pack_xyz(4, 0, 1));
        gs.write_internal_reg(gs_reg::XYZ2, pack_xyz(8, 4, 1));

        gs.write_internal_reg(gs_reg::ALPHA_1, pack_alpha_reg(0, 2, 1, 2, 0)); // Cs * Ad >> 7
        gs.write_internal_reg(gs_reg::PRIM, 6 | (1 << 6)); // Sprite + ABE
        gs.write_internal_reg(gs_reg::RGBAQ, pack_rgba(0xF8, 0x00, 0x00, 0x00)); // R5 = 31
        gs.write_internal_reg(gs_reg::XYZ2, pack_xyz(0, 0, 1));
        gs.write_internal_reg(gs_reg::XYZ2, pack_xyz(8, 4, 1));
        // Where dst bit 15 == 0 -> R = 0; where dst bit 15 == 1 -> Ad = 0x80 -> R = (248*128)>>7 = 248 -> R5=31.
        assert_eq!(
            gs.vram
                .read_page_pixel_raw(PixelFormat::Psmct16, 16, 1, 1, 1),
            0x0000
        );
        assert_eq!(
            gs.vram
                .read_page_pixel_raw(PixelFormat::Psmct16, 16, 1, 5, 1),
            0x001F
        );
    }

    #[test]
    fn fog_interpolates_on_triangles_and_lines_regardless_of_iip_and_uses_v1_on_sprite() {
        let mut gs = GsState::new();
        setup_basic_32(&mut gs, 32, 32);
        // FOGCOL = (200, 100, 0)
        gs.write_internal_reg(gs_reg::FOGCOL, 200 | (100 << 8));

        // 1. Flat Triangle (`PRIM = Triangle | FGE = 3 | 32 = 0x23`, IIP = 0):
        // Flat color from v2 = (0, 200, 200, 0x77); F interpolated from v0(0), v1(255), v2(0).
        gs.write_internal_reg(gs_reg::PRIM, 3 | (1 << 5));
        gs.write_internal_reg(gs_reg::RGBAQ, pack_rgba(255, 0, 0, 0x10));
        gs.write_internal_reg(gs_reg::XYZF2, pack_xyzf(0, 0, 1, 0));
        gs.write_internal_reg(gs_reg::RGBAQ, pack_rgba(0, 255, 0, 0x20));
        gs.write_internal_reg(gs_reg::XYZF2, pack_xyzf(16, 0, 1, 255));
        gs.write_internal_reg(gs_reg::RGBAQ, pack_rgba(0, 200, 200, 0x77));
        gs.write_internal_reg(gs_reg::XYZF2, pack_xyzf(0, 16, 1, 0));
        // At (0, 0): F=0 -> R=200, G=100, B=0, A=0x77 (preserved!).
        assert_eq!(
            gs.vram
                .read_page_pixel_raw(PixelFormat::Psmct32, 0, 1, 0, 0),
            0x7700_64C8
        );
        // At (1, 0): w1 = 1/16 -> sub-integer F = 15.9375 (fog_q8 = 4080, inv = 61456):
        // R=187, G=106, B=12 (proving Q8 sub-integer F; integer F=15 would give B=11).
        assert_eq!(
            gs.vram
                .read_page_pixel_raw(PixelFormat::Psmct32, 0, 1, 1, 0),
            0x770C_6ABB
        );
        // At (8, 0): w1 = 0.5 -> F = 127.5 (fog_q8 = 32640, inv = 32896): R=100, G=149, B=99, A=0x77.
        assert_eq!(
            gs.vram
                .read_page_pixel_raw(PixelFormat::Psmct32, 0, 1, 8, 0),
            0x7763_9564
        );

        // 2. Flat Line (`PRIM = Line | FGE = 1 | 32 = 0x21`, IIP=0) using `FOG` + `XYZ2` (`FOG` bits 56..=63):
        gs.write_internal_reg(gs_reg::PRIM, 1 | (1 << 5));
        gs.write_internal_reg(gs_reg::FOG, 0u64 << 56);
        gs.write_internal_reg(gs_reg::RGBAQ, pack_rgba(0, 0, 0, 0x55));
        gs.write_internal_reg(gs_reg::XYZ2, pack_xyz(0, 20, 1));
        gs.write_internal_reg(gs_reg::FOG, 255u64 << 56);
        gs.write_internal_reg(gs_reg::RGBAQ, pack_rgba(0, 200, 200, 0x66));
        gs.write_internal_reg(gs_reg::XYZ2, pack_xyz(8, 20, 1));
        // At (0, 20): F=0 -> (200, 100, 0, 0x66); at (4, 20): F=127.5 -> (100, 149, 99, 0x66).
        assert_eq!(
            gs.vram
                .read_page_pixel_raw(PixelFormat::Psmct32, 0, 1, 0, 20),
            0x6600_64C8
        );
        assert_eq!(
            gs.vram
                .read_page_pixel_raw(PixelFormat::Psmct32, 0, 1, 4, 20),
            0x6663_9564
        );

        // 3. Sprite (`PRIM = Sprite | FGE = 6 | 32 = 0x26`): uses provoking vertex v1.fog (128), ignoring v0.fog (0).
        gs.write_internal_reg(gs_reg::PRIM, 6 | (1 << 5));
        gs.write_internal_reg(gs_reg::RGBAQ, pack_rgba(255, 255, 255, 0x11));
        gs.write_internal_reg(gs_reg::XYZF2, pack_xyzf(16, 20, 1, 0));
        gs.write_internal_reg(gs_reg::RGBAQ, pack_rgba(40, 200, 160, 0x80));
        gs.write_internal_reg(gs_reg::XYZF2, pack_xyzf(24, 24, 1, 128));
        // F=128: R=(128*40+128*200)>>8=120, G=(128*200+128*100)>>8=150, B=(128*160)>>8=80.
        assert_eq!(
            gs.vram
                .read_page_pixel_raw(PixelFormat::Psmct32, 0, 1, 17, 21),
            0x8050_9678
        );
    }

    #[test]
    fn dither_dimx_on_psmct16_vs_psmct32_and_scanmsk_skips_fb_and_zb() {
        let mut gs = GsState::new();
        setup_basic_32(&mut gs, 32, 32);

        // DIMX: row 0 = [-4, +3, 0, 0] (`-4` = 0b100 = 4, `+3` = 0b011 = 3).
        let dimx_raw: u64 = 4u64 | (3u64 << 4);
        gs.write_internal_reg(gs_reg::DIMX, dimx_raw);
        gs.write_internal_reg(gs_reg::DTHE, 1);
        gs.write_internal_reg(gs_reg::COLCLAMP, 1);

        // 1. On PSMCT32, DTHE does NOT alter pixel value (`G-028`): R=100 stays 100 everywhere.
        gs.write_internal_reg(gs_reg::PRIM, 6);
        gs.write_internal_reg(gs_reg::RGBAQ, pack_rgba(100, 100, 100, 0x80));
        gs.write_internal_reg(gs_reg::XYZ2, pack_xyz(0, 0, 10));
        gs.write_internal_reg(gs_reg::XYZ2, pack_xyz(4, 4, 10));
        assert_eq!(
            gs.vram
                .read_page_pixel_raw(PixelFormat::Psmct32, 0, 1, 0, 0),
            0x8064_6464
        );
        assert_eq!(
            gs.vram
                .read_page_pixel_raw(PixelFormat::Psmct32, 0, 1, 1, 0),
            0x8064_6464
        );

        // 2. On PSMCT16, R=101: at (0,0) 101-4=97 -> 97>>3=12; at (1,0) 101+3=104 -> 104>>3=13!
        gs.write_internal_reg(gs_reg::FRAME_1, pack_frame(16, 1, 0x02, 0));
        gs.write_internal_reg(gs_reg::RGBAQ, pack_rgba(101, 101, 101, 0x80));
        gs.write_internal_reg(gs_reg::XYZ2, pack_xyz(0, 0, 10));
        gs.write_internal_reg(gs_reg::XYZ2, pack_xyz(4, 4, 10));
        let px00 = gs
            .vram
            .read_page_pixel_raw(PixelFormat::Psmct16, 16, 1, 0, 0);
        let px10 = gs
            .vram
            .read_page_pixel_raw(PixelFormat::Psmct16, 16, 1, 1, 0);
        assert_eq!(px00, 0x8000 | 12 | (12 << 5) | (12 << 10));
        assert_eq!(px10, 0x8000 | 13 | (13 << 5) | (13 << 10));

        // 3. SCANMSK=2 (skip even Y) & SCANMSK=3 (skip odd Y) skip BOTH FB and ZB on PSMCT32.
        gs.write_internal_reg(gs_reg::FRAME_1, pack_frame(0, 1, 0x00, 0));
        gs.write_internal_reg(gs_reg::DTHE, 0);
        gs.write_internal_reg(gs_reg::SCANMSK, 2); // prohibit even Y
        gs.write_internal_reg(gs_reg::RGBAQ, pack_rgba(0xAA, 0xBB, 0xCC, 0x80));
        gs.write_internal_reg(gs_reg::XYZ2, pack_xyz(8, 0, 500));
        gs.write_internal_reg(gs_reg::XYZ2, pack_xyz(12, 4, 500));
        // Even Y=0 skipped (both FB & Z stay 0); odd Y=1 written!
        assert_eq!(
            gs.vram
                .read_page_pixel_raw(PixelFormat::Psmct32, 0, 1, 9, 0),
            0
        );
        assert_eq!(
            gs.vram
                .read_page_pixel_raw(PixelFormat::Psmz32, 64, 1, 9, 0),
            0
        );
        assert_eq!(
            gs.vram
                .read_page_pixel_raw(PixelFormat::Psmct32, 0, 1, 9, 1),
            0x80CC_BBAA
        );
        assert_eq!(
            gs.vram
                .read_page_pixel_raw(PixelFormat::Psmz32, 64, 1, 9, 1),
            500
        );

        gs.write_internal_reg(gs_reg::SCANMSK, 3); // prohibit odd Y
        gs.write_internal_reg(gs_reg::RGBAQ, pack_rgba(0x11, 0x22, 0x33, 0x80));
        gs.write_internal_reg(gs_reg::XYZ2, pack_xyz(8, 0, 900));
        gs.write_internal_reg(gs_reg::XYZ2, pack_xyz(12, 4, 900));
        // Even Y=0 now written; odd Y=1 unchanged!
        assert_eq!(
            gs.vram
                .read_page_pixel_raw(PixelFormat::Psmct32, 0, 1, 9, 0),
            0x8033_2211
        );
        assert_eq!(
            gs.vram
                .read_page_pixel_raw(PixelFormat::Psmz32, 64, 1, 9, 0),
            900
        );
        assert_eq!(
            gs.vram
                .read_page_pixel_raw(PixelFormat::Psmct32, 0, 1, 9, 1),
            0x80CC_BBAA
        );
        assert_eq!(
            gs.vram
                .read_page_pixel_raw(PixelFormat::Psmz32, 64, 1, 9, 1),
            500
        );
    }

    #[test]
    fn bilinear_mipmap_and_aa1_line_z_suppress() {
        let mut gs = GsState::new();
        setup_basic_32(&mut gs, 64, 64);

        // 1. Magnified bilinear sprite (`MMAG=1`, `MMIN=0`, `LCM=1`, `K=-1.0` -> `LOD=-1.0 < 0`).
        // 2x2 PSMCT32 texture at TBP0=32: (0,0)=Red [240,0,0,128], (1,0)=Blue [0,0,240,128],
        // (0,1)=Green [0,240,0,128], (1,1)=White [240,240,240,128].
        gs.vram
            .write_pixel_raw(PixelFormat::Psmct32, 32, 1, 0, 0, 0x8000_00F0);
        gs.vram
            .write_pixel_raw(PixelFormat::Psmct32, 32, 1, 1, 0, 0x80F0_0000);
        gs.vram
            .write_pixel_raw(PixelFormat::Psmct32, 32, 1, 0, 1, 0x8000_F000);
        gs.vram
            .write_pixel_raw(PixelFormat::Psmct32, 32, 1, 1, 1, 0x80F0_F0F0);
        // TEX0_1: TBP0=32, TBW=1, PSM=0, TW=1 (2), TH=1 (2), TCC=1, TFX=1 (Decal).
        let tex0_bilin: u64 = 32 | (1 << 14) | (1 << 26) | (1 << 30) | (1 << 34) | (1 << 35);
        gs.write_internal_reg(gs_reg::TEX0_1, tex0_bilin);
        // TEX1_1: LCM=1, MXL=0, MMAG=1, MMIN=0, K=-16 (`0xFF0` in 12-bit signed 7.4).
        let tex1_mag: u64 = 1 | (1 << 5) | (0xFF0u64 << 32);
        gs.write_internal_reg(gs_reg::TEX1_1, tex1_mag);
        gs.write_internal_reg(gs_reg::CLAMP_1, 0x05); // CLAMP
        gs.write_internal_reg(gs_reg::PRIM, 0x0116); // Sprite | TME | FST
        gs.write_internal_reg(gs_reg::RGBAQ, pack_rgba(128, 128, 128, 128));
        gs.write_internal_reg(gs_reg::UV, 0);
        gs.write_internal_reg(gs_reg::XYZ2, pack_xyz(0, 0, 10));
        gs.write_internal_reg(gs_reg::UV, (32u64 << 16) | 32); // (2.0, 2.0)
        gs.write_internal_reg(gs_reg::XYZ2, pack_xyz(16, 16, 10));
        // At (px=8, py=4): u_fp = 16 (u=1.0 -> uf=8), v_fp = 8 (v=0.5 -> vf=0) -> 50/50 Red+Blue = [120,0,120,128].
        assert_eq!(
            gs.vram
                .read_page_pixel_raw(PixelFormat::Psmct32, 0, 1, 8, 4),
            0x8078_0078
        );
        // At (px=8, py=8): u_fp = 16 (uf=8), v_fp = 16 (vf=8) -> average of all 4 corners = [120,120,120,128].
        assert_eq!(
            gs.vram
                .read_page_pixel_raw(PixelFormat::Psmct32, 0, 1, 8, 8),
            0x8078_7878
        );

        // 2. Perspective ST/Q trilinear mipmapped triangle (`LCM=0, MXL=2, MMIN=5`, `Q=1.0..0.25`).
        // L0 (4x4 at TBP0=64)=Red, L1 (2x2 at TBP1=80)=Green, L2 (1x1 at TBP2=96)=Blue.
        for y in 0..4u32 {
            for x in 0..4u32 {
                gs.vram
                    .write_pixel_raw(PixelFormat::Psmct32, 64, 1, x, y, 0x8000_00F0);
            }
        }
        for y in 0..2u32 {
            for x in 0..2u32 {
                gs.vram
                    .write_pixel_raw(PixelFormat::Psmct32, 80, 1, x, y, 0x8000_F000);
            }
        }
        gs.vram
            .write_pixel_raw(PixelFormat::Psmct32, 96, 1, 0, 0, 0x80F0_0000);
        let tex0_mip: u64 = 64 | (1 << 14) | (2 << 26) | (2 << 30) | (1 << 34) | (1 << 35);
        gs.write_internal_reg(gs_reg::TEX0_1, tex0_mip);
        gs.write_internal_reg(
            gs_reg::MIPTBP1_1,
            80 | (1 << 14) | (96u64 << 20) | (1u64 << 34),
        );
        // TEX1_1: LCM=0, MXL=2, MMAG=0, MMIN=5 (LINEAR_MIPMAP_LINEAR), L=0, K=0.
        gs.write_internal_reg(gs_reg::TEX1_1, (2 << 2) | (5 << 6));
        gs.write_internal_reg(gs_reg::PRIM, 0x0013); // Triangle | TME | STQ
                                                     // Right triangle spanning x in [0..48], Q linearly from 1.0 at x=0 to 0.25 at x=48:
                                                     // Q(0)=1.0 (LOD=0 Red), Q(32)=0.5 (LOD=1 Green), Q(48)=0.25 (LOD=2 Blue).
        let pack_rgbaq = |q: f32| 0x8080_8080u64 | (u64::from(q.to_bits()) << 32);
        let pack_st = |s: f32, t: f32| u64::from(s.to_bits()) | (u64::from(t.to_bits()) << 32);
        gs.write_internal_reg(gs_reg::ST, pack_st(0.5, 0.5));
        gs.write_internal_reg(gs_reg::RGBAQ, pack_rgbaq(1.0));
        gs.write_internal_reg(gs_reg::XYZ2, pack_xyz(0, 20, 10));
        gs.write_internal_reg(gs_reg::ST, pack_st(0.125, 0.125));
        gs.write_internal_reg(gs_reg::RGBAQ, pack_rgbaq(0.25));
        gs.write_internal_reg(gs_reg::XYZ2, pack_xyz(48, 20, 10));
        gs.write_internal_reg(gs_reg::ST, pack_st(0.5, 0.5));
        gs.write_internal_reg(gs_reg::RGBAQ, pack_rgbaq(1.0));
        gs.write_internal_reg(gs_reg::XYZ2, pack_xyz(0, 44, 10));
        assert_eq!(
            gs.vram
                .read_page_pixel_raw(PixelFormat::Psmct32, 0, 1, 0, 20),
            0x8000_00F0
        ); // Q=1.0 -> LOD=0 -> Red
        assert_eq!(
            gs.vram
                .read_page_pixel_raw(PixelFormat::Psmct32, 0, 1, 32, 20),
            0x8000_F000
        ); // Q=0.5 -> LOD=1 -> Green
           // Midpoint x=16: Q = 0.75 -> LOD = log2(4/3) ≈ 0.4150 -> lf = floor(6.64) = 6 -> 10/16 Red + 6/16 Green = [150, 90, 0].
        assert_eq!(
            gs.vram
                .read_page_pixel_raw(PixelFormat::Psmct32, 0, 1, 16, 20),
            0x8000_5A96
        );

        // 3. `PRIM.AA1 = 1` on Line suppresses Z-buffer writes while keeping Z-test active (`G-034`).
        // Pre-fill Z=500 across row y=50..54 with TEST ZTE=1, ZTST=GEQUAL (2).
        gs.write_internal_reg(gs_reg::TEST_1, (1 << 16) | (2 << 17));
        gs.write_internal_reg(gs_reg::PRIM, 6); // Sprite
        gs.write_internal_reg(gs_reg::RGBAQ, pack_rgba(10, 20, 30, 0x80));
        gs.write_internal_reg(gs_reg::XYZ2, pack_xyz(0, 50, 500));
        gs.write_internal_reg(gs_reg::XYZ2, pack_xyz(20, 54, 500));
        assert_eq!(
            gs.vram
                .read_page_pixel_raw(PixelFormat::Psmz32, 64, 1, 5, 50),
            500
        );

        // AA1=1 Line at y=50 with Z=600 >= 500: passes Z-test (writes FB), suppresses Z-write (Z stays 500!).
        gs.write_internal_reg(gs_reg::PRIM, 1 | (1 << 7)); // Line | AA1
        gs.write_internal_reg(gs_reg::RGBAQ, pack_rgba(200, 100, 50, 0x80));
        gs.write_internal_reg(gs_reg::XYZ2, pack_xyz(2, 50, 600));
        gs.write_internal_reg(gs_reg::XYZ2, pack_xyz(12, 50, 600));
        assert_eq!(
            gs.vram
                .read_page_pixel_raw(PixelFormat::Psmct32, 0, 1, 5, 50),
            0x8032_64C8
        );
        assert_eq!(
            gs.vram
                .read_page_pixel_raw(PixelFormat::Psmz32, 64, 1, 5, 50),
            500
        );

        // AA1=1 Line at y=51 with Z=400 < 500: fails Z-test (writes neither FB nor Z).
        gs.write_internal_reg(gs_reg::RGBAQ, pack_rgba(255, 255, 255, 0x80));
        gs.write_internal_reg(gs_reg::XYZ2, pack_xyz(2, 51, 400));
        gs.write_internal_reg(gs_reg::XYZ2, pack_xyz(12, 51, 400));
        assert_eq!(
            gs.vram
                .read_page_pixel_raw(PixelFormat::Psmct32, 0, 1, 5, 51),
            0x801E_140A
        );
        assert_eq!(
            gs.vram
                .read_page_pixel_raw(PixelFormat::Psmz32, 64, 1, 5, 51),
            500
        );

        // Control: AA1=0 Line at y=52 with Z=600 >= 500 writes both FB and Z=600.
        gs.write_internal_reg(gs_reg::PRIM, 1); // Line (AA1=0)
        gs.write_internal_reg(gs_reg::RGBAQ, pack_rgba(200, 100, 50, 0x80));
        gs.write_internal_reg(gs_reg::XYZ2, pack_xyz(2, 52, 600));
        gs.write_internal_reg(gs_reg::XYZ2, pack_xyz(12, 52, 600));
        assert_eq!(
            gs.vram
                .read_page_pixel_raw(PixelFormat::Psmct32, 0, 1, 5, 52),
            0x8032_64C8
        );
        assert_eq!(
            gs.vram
                .read_page_pixel_raw(PixelFormat::Psmz32, 64, 1, 5, 52),
            600
        );
    }
}

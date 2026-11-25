//! Shared safe GS geometry assembly and draw-batch coalescing for hardware backends.
//!
//! Converts PS2 GS register state (`PRIM`/`PRMODE`/`PRMODECONT`, `RGBAQ`, `XYZ2`/`XYZ3`,
//! `XYZF2`/`XYZF3`, `XYOFFSET`, `SCISSOR`, `FRAME`, `ZBUF`, `TEST`) into flat, cache-friendly
//! GPU vertex streams (`TRIANGLE_LIST` / `LINE_LIST`) and coalesced [`GsDrawCmd`] batches:
//! - Strips (`LineStrip`, `TriangleStrip`) and fans (`TriangleFan`) are expanded into list
//!   topologies so `ADC` (`XYZ3`/`XYZF3`) suppresses individual primitives without GPU
//!   primitive-restart state.
//! - Points (`PRIM=0`) snap via [`crate::coverage::snap_coord_to_pixel`] and expand into
//!   vendor-independent `1×1` 2-triangle quads (avoiding SPIR-V `BuiltInPointSize`).
//! - Sprites (`PRIM=6`) expand into 2-triangle axis-aligned quads carrying last-vertex color/Z
//!   so a uniform `+0.5` pixel offset in the vertex shader matches `coverage::ACTIVE_COVERAGE`
//!   (`IntegerCenter`) on both integer and subpixel coordinates.
//! - Flat shading (`PRIM.IIP == 0`) replicates the provoking (last) vertex color onto all emitted
//!   vertices, avoiding any `VK_EXT_provoking_vertex` dependency.

use bytemuck::{Pod, Zeroable};

use crate::coverage::{edge_fn, snap_coord_to_pixel, ACTIVE_COVERAGE};
use crate::raster::GsVertex;
use crate::regs::{ContextRegs, GsRegs, PrimReg, PrimitiveType, XyzReg};
use crate::vram::PixelFormat;

/// Explicit upper bound on vertices queued in a single GPU batch before flushing.
pub const MAX_BATCH_VERTICES: usize = 65_536;
/// Explicit upper bound on coalesced draw commands queued before flushing.
pub const MAX_BATCH_DRAWS: usize = 4_096;
/// Explicit upper bound on inferred render-target width or height in pixels.
pub const MAX_RENDER_TARGET_DIM: u32 = 2048;

/// Tightly packed 16-byte GPU vertex consumed by hardware GS shaders.
///
/// Coordinates are stored in GS pixel space (12.4 fixed-point divided by `16.0`); the vertex
/// shader applies the uniform `+0.5` integer-center offset before NDC conversion.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct GsGpuVertex {
    pub pos_xy: [f32; 2],
    pub z_ndc: f32,
    pub rgba: [u8; 4],
}

/// Hardware primitive topology emitted by [`GsGeometryAssembler`].
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum GeomTopology {
    TriangleList = 0,
    LineList = 1,
}

/// Depth comparison function matching GS `TEST.ZTST` (reversed-Z: larger Z is closer).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum DepthCompareOp {
    Never = 0,
    Always = 1,
    GreaterOrEqual = 2,
    Greater = 3,
}

/// Compact hashable pipeline state key for Phase 4 Step 1 non-textured geometry.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct GeomPipelineKey {
    pub topology: GeomTopology,
    pub depth_compare: DepthCompareOp,
    pub depth_write: bool,
    /// 4-bit RGBA write-enable mask (`bit 0 = R`, `bit 1 = G`, `bit 2 = B`, `bit 3 = A`).
    pub color_write_mask: u8,
}

/// Exclusive scissor rectangle `(x, y, width, height)` converted from inclusive GS `SCISSOR`.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct ScissorRect {
    pub x: i32,
    pub y: i32,
    pub width: u32,
    pub height: u32,
}

/// Active framebuffer & depth-buffer addressing descriptor for a draw batch.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct RenderTargetDesc {
    /// Color framebuffer base page (`FRAME.FBP`, 8 KiB page index).
    pub fbp: u32,
    /// Color framebuffer stride in 64-pixel units (`FRAME.FBW`).
    pub fbw: u32,
    /// Color framebuffer pixel storage format (`FRAME.PSM`).
    pub fb_psm: PixelFormat,
    /// Depth buffer base page (`ZBUF.ZBP`, 8 KiB page index).
    pub zbp: u32,
    /// Depth buffer pixel storage format (`ZBUF.PSM`).
    pub z_psm: PixelFormat,
}

/// Single coalesced GPU draw command indexing into [`GsGeometryAssembler::vertices`].
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct GsDrawCmd {
    pub target: RenderTargetDesc,
    pub pipeline: GeomPipelineKey,
    pub scissor: ScissorRect,
    pub first_vertex: u32,
    pub vertex_count: u32,
    pub min_fb_width: u32,
    pub min_fb_height: u32,
}

/// Safe vertex queue + draw batch coalescer shared by hardware GS backends.
#[derive(Clone, Debug)]
pub struct GsGeometryAssembler {
    prim_type: PrimitiveType,
    queue: [GsVertex; 3],
    queue_len: u8,
    vertices: Vec<GsGpuVertex>,
    draws: Vec<GsDrawCmd>,
}

impl Default for GsGeometryAssembler {
    fn default() -> Self {
        Self::new()
    }
}

impl GsGeometryAssembler {
    pub fn new() -> Self {
        Self {
            prim_type: PrimitiveType::Point,
            queue: [GsVertex::default(); 3],
            queue_len: 0,
            vertices: Vec::with_capacity(4096),
            draws: Vec::with_capacity(256),
        }
    }

    pub fn reset(&mut self) {
        self.prim_type = PrimitiveType::Point;
        self.queue = [GsVertex::default(); 3];
        self.queue_len = 0;
        self.vertices.clear();
        self.draws.clear();
    }

    /// Clear queued vertices and draw commands after submitting a batch to the GPU,
    /// preserving the in-progress primitive vertex queue (`LineStrip`/`TriangleStrip`/`TriangleFan`).
    pub fn clear_batch(&mut self) {
        self.vertices.clear();
        self.draws.clear();
    }

    #[inline]
    pub fn is_batch_empty(&self) -> bool {
        self.draws.is_empty()
    }

    #[inline]
    pub fn vertices(&self) -> &[GsGpuVertex] {
        &self.vertices
    }

    #[inline]
    pub fn draws(&self) -> &[GsDrawCmd] {
        &self.draws
    }

    /// Update active primitive topology on a `PRIM` (`0x00`) write and clear pending vertices.
    #[inline]
    pub fn on_prim_write(&mut self, prim: PrimReg) {
        self.prim_type = prim.prim_type();
        self.queue_len = 0;
    }

    /// Process a vertex kick (`XYZ2`/`XYZF2` with `drawing_kick = true`, `XYZ3`/`XYZF3` with `false`).
    ///
    /// Returns `true` when the queued vertex or draw buffer reached its explicit cap and should
    /// be flushed by the owning GPU backend.
    pub fn vertex_kick(
        &mut self,
        regs: &GsRegs,
        xyz_raw: u64,
        has_fog: bool,
        drawing_kick: bool,
    ) -> bool {
        let required: u8 = match self.prim_type {
            PrimitiveType::Point => 1,
            PrimitiveType::Line | PrimitiveType::LineStrip | PrimitiveType::Sprite => 2,
            PrimitiveType::Triangle | PrimitiveType::TriangleStrip | PrimitiveType::TriangleFan => {
                3
            }
            PrimitiveType::Reserved => return false,
        };

        let vertex = latch_vertex(regs, xyz_raw, has_fog);
        let idx = usize::from(self.queue_len);
        if idx < self.queue.len() {
            self.queue[idx] = vertex;
            self.queue_len += 1;
        }

        if self.queue_len < required {
            return false;
        }

        if drawing_kick {
            let eff_prim = regs.effective_prim();
            self.emit_assembled(regs, eff_prim);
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

        self.vertices.len() + 6 >= MAX_BATCH_VERTICES || self.draws.len() >= MAX_BATCH_DRAWS
    }

    fn emit_assembled(&mut self, regs: &GsRegs, eff_prim: PrimReg) {
        let ctx = &regs.ctx[eff_prim.ctxt()];
        let Some(fb_psm) = PixelFormat::from_raw(ctx.frame.psm_raw()) else {
            return;
        };
        if !is_renderable_frame_format(fb_psm) {
            return;
        }

        let scax0 = i32::from(ctx.scissor.scax0());
        let scax1 = i32::from(ctx.scissor.scax1());
        let scay0 = i32::from(ctx.scissor.scay0());
        let scay1 = i32::from(ctx.scissor.scay1());
        if scax0 > scax1 || scay0 > scay1 {
            return;
        }

        let scissor = ScissorRect {
            x: scax0,
            y: scay0,
            width: (scax1 - scax0 + 1) as u32,
            height: (scay1 - scay0 + 1) as u32,
        };

        let z_psm = PixelFormat::from_zbuf_raw(ctx.zbuf.zsm_raw()).unwrap_or(PixelFormat::Psmz32);
        let target = RenderTargetDesc {
            fbp: ctx.frame.fbp(),
            fbw: ctx.frame.fbw(),
            fb_psm,
            zbp: ctx.zbuf.zbp(),
            z_psm,
        };

        let min_fb_width = (ctx.frame.fbw().max(1) * 64)
            .max((scax1 + 1) as u32)
            .min(MAX_RENDER_TARGET_DIM);
        let min_fb_height = round_up_32((scay1 + 1) as u32).min(MAX_RENDER_TARGET_DIM);

        let is_line = matches!(
            self.prim_type,
            PrimitiveType::Line | PrimitiveType::LineStrip
        );
        let suppress_z_write = is_line && eff_prim.aa1();
        let (depth_compare, depth_write) = resolve_depth_state(ctx, suppress_z_write);
        let color_write_mask = resolve_color_write_mask(fb_psm, ctx.frame.fbmsk());
        let gouraud = eff_prim.iip();

        match self.prim_type {
            PrimitiveType::Point => {
                let v = self.queue[0];
                let (x_fp, y_fp) = to_screen_fp(ctx, v);
                let px = snap_coord_to_pixel(x_fp, ACTIVE_COVERAGE);
                let py = snap_coord_to_pixel(y_fp, ACTIVE_COVERAGE);
                let z_ndc = z_to_ndc(v.z, z_psm);
                let rgba = [v.r, v.g, v.b, v.a];
                let x0 = px as f32;
                let y0 = py as f32;
                let x1 = (px + 1) as f32;
                let y1 = (py + 1) as f32;
                let quad = make_quad_vertices(x0, y0, x1, y1, z_ndc, rgba);
                let pipeline = GeomPipelineKey {
                    topology: GeomTopology::TriangleList,
                    depth_compare,
                    depth_write,
                    color_write_mask,
                };
                self.push_draw(
                    target,
                    pipeline,
                    scissor,
                    min_fb_width,
                    min_fb_height,
                    &quad,
                );
            }
            PrimitiveType::Sprite => {
                let v0 = self.queue[0];
                let v1 = self.queue[1];
                let (x0_fp, y0_fp) = to_screen_fp(ctx, v0);
                let (x1_fp, y1_fp) = to_screen_fp(ctx, v1);
                let min_x_fp = x0_fp.min(x1_fp);
                let max_x_fp = x0_fp.max(x1_fp);
                let min_y_fp = y0_fp.min(y1_fp);
                let max_y_fp = y0_fp.max(y1_fp);
                if min_x_fp >= max_x_fp || min_y_fp >= max_y_fp {
                    return;
                }
                let x0 = (min_x_fp as f32) * (1.0 / 16.0);
                let y0 = (min_y_fp as f32) * (1.0 / 16.0);
                let x1 = (max_x_fp as f32) * (1.0 / 16.0);
                let y1 = (max_y_fp as f32) * (1.0 / 16.0);
                // Last-vertex rule: sprite takes color and Z from `v1`.
                let z_ndc = z_to_ndc(v1.z, z_psm);
                let rgba = [v1.r, v1.g, v1.b, v1.a];
                let quad = make_quad_vertices(x0, y0, x1, y1, z_ndc, rgba);
                let pipeline = GeomPipelineKey {
                    topology: GeomTopology::TriangleList,
                    depth_compare,
                    depth_write,
                    color_write_mask,
                };
                self.push_draw(
                    target,
                    pipeline,
                    scissor,
                    min_fb_width,
                    min_fb_height,
                    &quad,
                );
            }
            PrimitiveType::Line | PrimitiveType::LineStrip => {
                let v0 = self.queue[0];
                let v1 = self.queue[1];
                let (x0_fp, y0_fp) = to_screen_fp(ctx, v0);
                let (x1_fp, y1_fp) = to_screen_fp(ctx, v1);
                let ix0 = snap_coord_to_pixel(x0_fp, ACTIVE_COVERAGE);
                let iy0 = snap_coord_to_pixel(y0_fp, ACTIVE_COVERAGE);
                let ix1 = snap_coord_to_pixel(x1_fp, ACTIVE_COVERAGE);
                let iy1 = snap_coord_to_pixel(y1_fp, ACTIVE_COVERAGE);
                if ix0 == ix1 && iy0 == iy1 {
                    return;
                }
                let c1 = [v1.r, v1.g, v1.b, v1.a];
                let c0 = if gouraud {
                    [v0.r, v0.g, v0.b, v0.a]
                } else {
                    c1
                };
                // Expand axis-aligned lines into vendor-independent 1px half-open quads so
                // GPU diamond-exit tie-breakers never drop start/corner pixels on `-X`/`-Y` spans.
                if iy0 == iy1 {
                    let (qx0, qx1, left_c, right_c, left_z, right_z) = if ix0 < ix1 {
                        (
                            ix0 as f32,
                            ix1 as f32,
                            c0,
                            c1,
                            z_to_ndc(v0.z, z_psm),
                            z_to_ndc(v1.z, z_psm),
                        )
                    } else {
                        (
                            (ix1 + 1) as f32,
                            (ix0 + 1) as f32,
                            c1,
                            c0,
                            z_to_ndc(v1.z, z_psm),
                            z_to_ndc(v0.z, z_psm),
                        )
                    };
                    let y0 = iy0 as f32;
                    let y1 = (iy0 + 1) as f32;
                    let tl = GsGpuVertex {
                        pos_xy: [qx0, y0],
                        z_ndc: left_z,
                        rgba: left_c,
                    };
                    let tr = GsGpuVertex {
                        pos_xy: [qx1, y0],
                        z_ndc: right_z,
                        rgba: right_c,
                    };
                    let br = GsGpuVertex {
                        pos_xy: [qx1, y1],
                        z_ndc: right_z,
                        rgba: right_c,
                    };
                    let bl = GsGpuVertex {
                        pos_xy: [qx0, y1],
                        z_ndc: left_z,
                        rgba: left_c,
                    };
                    let pipeline = GeomPipelineKey {
                        topology: GeomTopology::TriangleList,
                        depth_compare,
                        depth_write,
                        color_write_mask,
                    };
                    self.push_draw(
                        target,
                        pipeline,
                        scissor,
                        min_fb_width,
                        min_fb_height,
                        &[tl, tr, br, tl, br, bl],
                    );
                } else if ix0 == ix1 {
                    let (qy0, qy1, top_c, bot_c, top_z, bot_z) = if iy0 < iy1 {
                        (
                            iy0 as f32,
                            iy1 as f32,
                            c0,
                            c1,
                            z_to_ndc(v0.z, z_psm),
                            z_to_ndc(v1.z, z_psm),
                        )
                    } else {
                        (
                            (iy1 + 1) as f32,
                            (iy0 + 1) as f32,
                            c1,
                            c0,
                            z_to_ndc(v1.z, z_psm),
                            z_to_ndc(v0.z, z_psm),
                        )
                    };
                    let x0 = ix0 as f32;
                    let x1 = (ix0 + 1) as f32;
                    let tl = GsGpuVertex {
                        pos_xy: [x0, qy0],
                        z_ndc: top_z,
                        rgba: top_c,
                    };
                    let tr = GsGpuVertex {
                        pos_xy: [x1, qy0],
                        z_ndc: top_z,
                        rgba: top_c,
                    };
                    let br = GsGpuVertex {
                        pos_xy: [x1, qy1],
                        z_ndc: bot_z,
                        rgba: bot_c,
                    };
                    let bl = GsGpuVertex {
                        pos_xy: [x0, qy1],
                        z_ndc: bot_z,
                        rgba: bot_c,
                    };
                    let pipeline = GeomPipelineKey {
                        topology: GeomTopology::TriangleList,
                        depth_compare,
                        depth_write,
                        color_write_mask,
                    };
                    self.push_draw(
                        target,
                        pipeline,
                        scissor,
                        min_fb_width,
                        min_fb_height,
                        &[tl, tr, br, tl, br, bl],
                    );
                } else {
                    let seg = [
                        GsGpuVertex {
                            pos_xy: [ix0 as f32, iy0 as f32],
                            z_ndc: z_to_ndc(v0.z, z_psm),
                            rgba: c0,
                        },
                        GsGpuVertex {
                            pos_xy: [ix1 as f32, iy1 as f32],
                            z_ndc: z_to_ndc(v1.z, z_psm),
                            rgba: c1,
                        },
                    ];
                    let pipeline = GeomPipelineKey {
                        topology: GeomTopology::LineList,
                        depth_compare,
                        depth_write,
                        color_write_mask,
                    };
                    self.push_draw(target, pipeline, scissor, min_fb_width, min_fb_height, &seg);
                }
            }
            PrimitiveType::Triangle | PrimitiveType::TriangleStrip | PrimitiveType::TriangleFan => {
                let v0 = self.queue[0];
                let v1 = self.queue[1];
                let v2 = self.queue[2];
                let (x0_fp, y0_fp) = to_screen_fp(ctx, v0);
                let (x1_fp, y1_fp) = to_screen_fp(ctx, v1);
                let (x2_fp, y2_fp) = to_screen_fp(ctx, v2);
                let area2 = edge_fn(
                    i64::from(x0_fp),
                    i64::from(y0_fp),
                    i64::from(x1_fp),
                    i64::from(y1_fp),
                    i64::from(x2_fp),
                    i64::from(y2_fp),
                );
                if area2 == 0 {
                    return;
                }
                let c2 = [v2.r, v2.g, v2.b, v2.a];
                let (c0, c1) = if gouraud {
                    ([v0.r, v0.g, v0.b, v0.a], [v1.r, v1.g, v1.b, v1.a])
                } else {
                    (c2, c2)
                };
                let tri = [
                    GsGpuVertex {
                        pos_xy: [(x0_fp as f32) * (1.0 / 16.0), (y0_fp as f32) * (1.0 / 16.0)],
                        z_ndc: z_to_ndc(v0.z, z_psm),
                        rgba: c0,
                    },
                    GsGpuVertex {
                        pos_xy: [(x1_fp as f32) * (1.0 / 16.0), (y1_fp as f32) * (1.0 / 16.0)],
                        z_ndc: z_to_ndc(v1.z, z_psm),
                        rgba: c1,
                    },
                    GsGpuVertex {
                        pos_xy: [(x2_fp as f32) * (1.0 / 16.0), (y2_fp as f32) * (1.0 / 16.0)],
                        z_ndc: z_to_ndc(v2.z, z_psm),
                        rgba: c2,
                    },
                ];
                let pipeline = GeomPipelineKey {
                    topology: GeomTopology::TriangleList,
                    depth_compare,
                    depth_write,
                    color_write_mask,
                };
                self.push_draw(target, pipeline, scissor, min_fb_width, min_fb_height, &tri);
            }
            PrimitiveType::Reserved => {}
        }
    }

    fn push_draw(
        &mut self,
        target: RenderTargetDesc,
        pipeline: GeomPipelineKey,
        scissor: ScissorRect,
        min_fb_width: u32,
        min_fb_height: u32,
        verts: &[GsGpuVertex],
    ) {
        debug_assert!(!verts.is_empty());
        let first_vertex = self.vertices.len() as u32;
        let added = verts.len() as u32;
        self.vertices.extend_from_slice(verts);

        if let Some(last) = self.draws.last_mut() {
            if last.target == target
                && last.pipeline == pipeline
                && last.scissor == scissor
                && last.first_vertex + last.vertex_count == first_vertex
            {
                last.vertex_count += added;
                last.min_fb_width = last.min_fb_width.max(min_fb_width);
                last.min_fb_height = last.min_fb_height.max(min_fb_height);
                return;
            }
        }

        self.draws.push(GsDrawCmd {
            target,
            pipeline,
            scissor,
            first_vertex,
            vertex_count: added,
            min_fb_width,
            min_fb_height,
        });
    }
}

#[inline]
fn latch_vertex(regs: &GsRegs, xyz_raw: u64, has_fog: bool) -> GsVertex {
    let xyz = if has_fog {
        XyzReg::from_xyzf(xyz_raw)
    } else {
        XyzReg::from_xyz(xyz_raw)
    };
    GsVertex {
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
const fn round_up_32(v: u32) -> u32 {
    let clamped = if v == 0 { 32 } else { v };
    (clamped + 31) & !31
}

#[inline]
const fn z_format_mask(fmt: PixelFormat) -> u32 {
    match fmt {
        PixelFormat::Psmz24 => 0x00FF_FFFF,
        PixelFormat::Psmz16 | PixelFormat::Psmz16s => 0x0000_FFFF,
        _ => 0xFFFF_FFFF,
    }
}

/// Convert a GS integer Z coordinate to Vulkan `D32_SFLOAT` NDC `[0.0, 1.0]`.
///
/// Dividing by `2^32` shifts the IEEE-754 exponent by `-32` without rounding any mantissa bit
/// for all 24-bit Z values (`0..=16_777_215`), preserving strict monotonicity across `u32`.
#[inline]
pub fn z_to_ndc(z: u32, z_fmt: PixelFormat) -> f32 {
    let masked = z & z_format_mask(z_fmt);
    ((f64::from(masked) / 4_294_967_296.0) as f32).clamp(0.0, 1.0)
}

/// Derive Vulkan depth compare & write enable from GS `TEST.ZTE`/`ZTST` and `ZBUF.ZMSK`.
#[inline]
pub const fn resolve_depth_state(
    ctx: &ContextRegs,
    suppress_z_write: bool,
) -> (DepthCompareOp, bool) {
    if !ctx.test.zte() {
        return (DepthCompareOp::Always, false);
    }
    let op = match ctx.test.ztst() {
        0 => DepthCompareOp::Never,
        1 => DepthCompareOp::Always,
        2 => DepthCompareOp::GreaterOrEqual,
        _ => DepthCompareOp::Greater,
    };
    let write = !matches!(op, DepthCompareOp::Never) && !ctx.zbuf.zmsk() && !suppress_z_write;
    (op, write)
}

/// Map GS `FRAME.FBMSK` and pixel format (`PSMCT24` masks upper 8H alpha byte) to 4-bit RGBA mask.
#[inline]
pub const fn resolve_color_write_mask(fb_psm: PixelFormat, fbmsk: u32) -> u8 {
    if fbmsk == 0xFFFF_FFFF {
        return 0;
    }
    let mut mask = 0u8;
    if (fbmsk & 0x0000_00FF) != 0x0000_00FF {
        mask |= 0x1;
    }
    if (fbmsk & 0x0000_FF00) != 0x0000_FF00 {
        mask |= 0x2;
    }
    if (fbmsk & 0x00FF_0000) != 0x00FF_0000 {
        mask |= 0x4;
    }
    let is_24bit = matches!(fb_psm, PixelFormat::Psmct24 | PixelFormat::Psmz24);
    if !is_24bit && (fbmsk & 0xFF00_0000) != 0xFF00_0000 {
        mask |= 0x8;
    }
    mask
}

#[inline]
fn make_quad_vertices(
    x0: f32,
    y0: f32,
    x1: f32,
    y1: f32,
    z_ndc: f32,
    rgba: [u8; 4],
) -> [GsGpuVertex; 6] {
    let tl = GsGpuVertex {
        pos_xy: [x0, y0],
        z_ndc,
        rgba,
    };
    let tr = GsGpuVertex {
        pos_xy: [x1, y0],
        z_ndc,
        rgba,
    };
    let br = GsGpuVertex {
        pos_xy: [x1, y1],
        z_ndc,
        rgba,
    };
    let bl = GsGpuVertex {
        pos_xy: [x0, y1],
        z_ndc,
        rgba,
    };
    [tl, tr, br, tl, br, bl]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::regs::gs_reg;

    fn pack_xyz(x_fp: i32, y_fp: i32, z: u32) -> u64 {
        u64::from(x_fp as u16) | (u64::from(y_fp as u16) << 16) | (u64::from(z) << 32)
    }

    fn setup_regs() -> GsRegs {
        let mut regs = GsRegs::new();
        regs.write_internal(gs_reg::PRMODECONT, 1);
        regs.write_internal(gs_reg::FRAME_1, 0x0000_0000_0005_0000);
        regs.write_internal(gs_reg::ZBUF_1, 0x0000_0000_0000_0030);
        regs.write_internal(gs_reg::SCISSOR_1, 0x00EF_0000_013F_0000);
        regs.write_internal(gs_reg::TEST_1, 0x0005_0000); // ZTE=1, ZTST=GEQUAL
        regs
    }

    #[test]
    fn vertex_layout_is_16_bytes_zero_padding() {
        assert_eq!(core::mem::size_of::<GsGpuVertex>(), 16);
        assert_eq!(core::mem::align_of::<GsGpuVertex>(), 4);
    }

    #[test]
    fn sprite_uses_last_vertex_color_and_z_and_coalesces_batches() {
        let mut regs = setup_regs();
        let mut asm = GsGeometryAssembler::new();
        regs.write_internal(gs_reg::PRIM, 6);
        asm.on_prim_write(regs.prim);

        // Sprite 1: v0 has dummy red, v1 has green Z=500.
        regs.write_internal(gs_reg::RGBAQ, 0x3F80_0000_8000_00FF);
        asm.vertex_kick(&regs, pack_xyz(20 * 16, 10 * 16, 10), false, true);
        regs.write_internal(gs_reg::RGBAQ, 0x3F80_0000_8000_FF00);
        asm.vertex_kick(&regs, pack_xyz(28 * 16, 18 * 16, 500), false, true);

        // Sprite 2: subpixel [80.5, 84.5) x [10.0, 12.0), same state -> coalesces into 1 draw!
        asm.vertex_kick(&regs, pack_xyz(80 * 16 + 8, 10 * 16, 0), false, true);
        regs.write_internal(gs_reg::RGBAQ, 0x3F80_0000_80FF_0000);
        asm.vertex_kick(&regs, pack_xyz(84 * 16 + 8, 12 * 16, 900), false, true);

        assert_eq!(asm.draws().len(), 1);
        assert_eq!(asm.vertices().len(), 12);
        for v in &asm.vertices()[0..6] {
            assert_eq!(v.rgba, [0x00, 0xFF, 0x00, 0x80]);
            assert_eq!(v.z_ndc, z_to_ndc(500, PixelFormat::Psmz32));
        }
        assert_eq!(asm.vertices()[6].pos_xy, [80.5, 10.0]);
        assert_eq!(asm.vertices()[8].pos_xy, [84.5, 12.0]);
    }

    #[test]
    fn point_expands_to_snapped_1x1_quad_and_adc_skips_strip_triangle() {
        let mut regs = setup_regs();
        let mut asm = GsGeometryAssembler::new();

        // Point at (12.125, 4.25) -> snaps to (12, 4), quad [12..13, 4..5]
        regs.write_internal(gs_reg::PRIM, 0);
        asm.on_prim_write(regs.prim);
        regs.write_internal(gs_reg::RGBAQ, 0x3F80_0000_8012_3456);
        asm.vertex_kick(&regs, pack_xyz(0x00C2, 0x0044, 1), false, true);
        assert_eq!(asm.draws().len(), 1);
        assert_eq!(asm.vertices().len(), 6);
        assert_eq!(asm.vertices()[0].pos_xy, [12.0, 4.0]);
        assert_eq!(asm.vertices()[2].pos_xy, [13.0, 5.0]);

        // TriangleStrip with 4th vertex ADC (`drawing_kick = false`) and 5th vertex drawn
        regs.write_internal(gs_reg::PRIM, 4);
        asm.on_prim_write(regs.prim);
        asm.vertex_kick(&regs, pack_xyz(20 * 16, 4 * 16, 1), false, true);
        asm.vertex_kick(&regs, pack_xyz(28 * 16, 4 * 16, 1), false, true);
        regs.write_internal(gs_reg::RGBAQ, 0x3F80_0000_8000_FF00);
        asm.vertex_kick(&regs, pack_xyz(20 * 16, 12 * 16, 1), false, true); // tri 1
        asm.vertex_kick(&regs, pack_xyz(28 * 16, 12 * 16, 1), false, false); // ADC skip!
        regs.write_internal(gs_reg::RGBAQ, 0x3F80_0000_80FF_4020);
        asm.vertex_kick(&regs, pack_xyz(28 * 16, 20 * 16, 1), false, true); // tri 2

        // 6 point vertices + 2 triangles * 3 = 12 vertices total (coalesced into 1 draw!).
        assert_eq!(asm.draws().len(), 1);
        assert_eq!(asm.vertices().len(), 12);
        // Flat provoking vertex colors:
        assert_eq!(asm.vertices()[6].rgba, [0x00, 0xFF, 0x00, 0x80]);
        assert_eq!(asm.vertices()[9].rgba, [0x20, 0x40, 0xFF, 0x80]);
    }

    #[test]
    fn fbmsk_and_psmct24_map_to_expected_color_write_masks() {
        assert_eq!(resolve_color_write_mask(PixelFormat::Psmct32, 0), 0xF);
        assert_eq!(
            resolve_color_write_mask(PixelFormat::Psmct24, 0x0000_FF00),
            0x5 // R | B (G masked by FBMSK, A masked by PSMCT24)
        );
        assert_eq!(
            resolve_color_write_mask(PixelFormat::Psmct32, 0xFFFF_FFFF),
            0x0
        );
    }
}

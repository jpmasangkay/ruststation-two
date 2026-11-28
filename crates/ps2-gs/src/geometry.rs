//! Shared safe GS geometry assembly, full PS2 fragment/blend state classification, and draw-batch
//! coalescing for hardware backends (`#[forbid(unsafe_code)]`).
//!
//! Converts PS2 GS register state (`PRIM`/`PRMODE`/`PRMODECONT`, `RGBAQ`, `XYZ2`/`XYZ3`,
//! `XYZF2`/`XYZF3`, `FOG`, `FOGCOL`, `XYOFFSET`, `SCISSOR`, `FRAME`, `ZBUF`, `TEST`, `ALPHA`,
//! `PABE`, `DTHE`, `DIMX`, `COLCLAMP`, `FBA`, `SCANMSK`) into flat, cache-friendly GPU vertex
//! streams (`TRIANGLE_LIST` / `LINE_LIST`) and coalesced [`GsDrawCmd`] batches:
//! - Strips (`LineStrip`, `TriangleStrip`) and fans (`TriangleFan`) are expanded into list
//!   topologies so `ADC` (`XYZ3`/`XYZF3`) suppresses individual primitives without GPU
//!   primitive-restart state.
//! - Points (`PRIM=0`) snap via [`crate::coverage::snap_coord_to_pixel`] and expand into
//!   vendor-independent `1×1` 2-triangle quads (avoiding SPIR-V `BuiltInPointSize`).
//! - Sprites (`PRIM=6`) expand into 2-triangle axis-aligned quads carrying last-vertex color/Z/fog
//!   so a uniform `+0.5` pixel offset in the vertex shader matches `coverage::ACTIVE_COVERAGE`
//!   (`IntegerCenter`) on both integer and subpixel coordinates.
//! - Flat shading (`PRIM.IIP == 0`) replicates the provoking (last) vertex color onto all emitted
//!   vertices, avoiding any `VK_EXT_provoking_vertex` dependency, while fog `F` always linearly
//!   interpolates on `Line`/`Triangle` regardless of `IIP` (`G-023`).
//! - Complete 64/256-case `(A, B, C, D)` blend routing separates zero-barrier Dual-Source HW
//!   blending (`BlendAccuracy::DualSrcFast`, safe against `C > 0x80` UNORM clamping) from exact
//!   integer Destination-Feedback draws (`C = Ad`, `PABE`, `COLCLAMP = 0`, `DATE`, bitwise `FBMSK`,
//!   `PSMCT16` blending, and `AFAIL` 2-pass splits).

use bytemuck::{Pod, Zeroable};

use crate::coverage::{edge_fn, snap_coord_to_pixel, ACTIVE_COVERAGE};
use crate::raster::GsVertex;
use crate::regs::{
    AlphaReg, ClampReg, ContextRegs, DimxReg, FogColReg, GsRegs, PrimReg, PrimitiveType,
    ScanMskReg, TestReg, Tex0Reg, Tex1Reg, TexAReg, XyzReg,
};
use crate::texture::sanitize_q;
use crate::vram::PixelFormat;

/// Explicit upper bound on vertices queued in a single GPU batch before flushing.
pub const MAX_BATCH_VERTICES: usize = 65_536;
/// Explicit upper bound on coalesced draw commands queued before flushing.
pub const MAX_BATCH_DRAWS: usize = 4_096;
/// Explicit upper bound on inferred render-target width or height in pixels.
pub const MAX_RENDER_TARGET_DIM: u32 = 2048;

/// Tightly packed 32-byte GPU vertex consumed by hardware GS shaders.
///
/// Coordinates are stored in GS pixel space (12.4 fixed-point divided by `16.0`); the vertex
/// shader applies the uniform `+0.5` integer-center offset before NDC conversion.
/// `tex_stq` carries `[u_raw, v_raw, 1.0]` (`12.4` units) when `FST=1`, `[s, t, q]` for
/// non-sprite `FST=0`, and pre-divided `[s/q, t/q, 1.0]` for `Sprite` `FST=0`.
/// `fog` carries vertex fog `F` (`0.0..=255.0`), linearly interpolated on `Line`/`Triangle`
/// regardless of `PRIM.IIP` (`v1.fog` on `Sprite`, `v0.fog` on `Point`, `G-023`).
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct GsGpuVertex {
    pub pos_xy: [f32; 2],
    pub z_ndc: f32,
    pub rgba: [u8; 4],
    pub tex_stq: [f32; 3],
    pub fog: f32,
}

// Compile-time ABI guard matching Vulkan vertex input bindings in `pipeline.rs` and WGSL shaders.
const _: () = {
    assert!(core::mem::size_of::<GsGpuVertex>() == 32);
    assert!(core::mem::align_of::<GsGpuVertex>() == 4);
    assert!(core::mem::offset_of!(GsGpuVertex, pos_xy) == 0);
    assert!(core::mem::offset_of!(GsGpuVertex, z_ndc) == 8);
    assert!(core::mem::offset_of!(GsGpuVertex, rgba) == 12);
    assert!(core::mem::offset_of!(GsGpuVertex, tex_stq) == 16);
    assert!(core::mem::offset_of!(GsGpuVertex, fog) == 28);
};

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

/// Compile-time/initialization blending strategy for hardware GS backends (`H1`).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum BlendAccuracy {
    /// Default fast path: use hardware Vulkan Dual-Source Blending (zero barriers) for statically
    /// proven safe `C <= 0x80` single-`Cd` draws, routing recursive/unsafe blends to feedback.
    #[default]
    DualSrcFast = 0,
    /// Strict oracle mode: route all `Cd`-dependent blends through the exact integer feedback path.
    ExactFeedback = 1,
}

/// Fixed-function Vulkan RGB blending mode stored in [`GeomPipelineKey`].
///
/// Alpha attachment blending is ALWAYS `ADD(ONE, ZERO)` so post-`FBA` alpha writes cleanly while
/// `src1.a` drives RGB destination factors when Dual-Source Blending is active.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum HwBlendMode {
    #[default]
    Disabled = 0,
    /// `src0 * 1 + dst * 1` (standard Vulkan 1.0; exact integer `src0 = (Cs * C) >> 7`).
    AddOneOne = 1,
    /// `dst * 1 - src0 * 1` (standard Vulkan 1.0; exact integer `src0 = (Cs * C) >> 7`).
    RevSubOneOne = 2,
    /// `src0 * 1 + dst * src1.a` (`dualSrcBlend`).
    AddOneSrc1A = 3,
    /// `src0 * 1 + dst * (1 - src1.a)` (`dualSrcBlend`, e.g. `SrcOver`).
    AddOneInvSrc1A = 4,
    /// `src0 * 1 - dst * src1.a` (`dualSrcBlend`).
    SubOneSrc1A = 5,
    /// `dst * src1.a - src0 * 1` (`dualSrcBlend`).
    RevSubOneSrc1A = 6,
}

impl HwBlendMode {
    #[inline]
    pub const fn uses_dual_src(self) -> bool {
        matches!(
            self,
            Self::AddOneSrc1A | Self::AddOneInvSrc1A | Self::SubOneSrc1A | Self::RevSubOneSrc1A
        )
    }

    #[inline]
    pub const fn uses_one_one(self) -> bool {
        matches!(self, Self::AddOneOne | Self::RevSubOneOne)
    }
}

/// Primary reason a draw routed to the exact Destination-Feedback shader path (`needs_dst_feedback`).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum FeedbackReason {
    /// Draw does not use Destination-Feedback.
    #[default]
    None = 0,
    /// Blend equation with `> 1.0` coefficients (`(1,2,1)`, `(0,1,0)`, `(1,0,1)`) or no `dualSrcBlend` cap.
    BlendEqOrNoCap = 1,
    /// Blend weight `C > 0x80` (statically `FIX > 0x80` or conservative `max_src_alpha > 0x80`).
    CGt80 = 2,
    /// `ALPHA.C == 1` (`C = Ad`, reads destination alpha).
    CIsAd = 3,
    /// `PABE == 1` with destination-dependent blend.
    Pabe = 4,
    /// `TEST.DATE == 1` (destination alpha test).
    Date = 5,
    /// `COLCLAMP == 0` (wrapping 8-bit arithmetic instead of UNORM clamp).
    ColclampZero = 6,
    /// `DTHE == 1` (16-bit dither) or `PSMCT16`/`16S` target blending.
    DtheOr16Bit = 7,
    /// Non-byte-aligned bitwise `FRAME.FBMSK`.
    BitwiseFbmsk = 8,
    /// `TEST.AFAIL == RGB_ONLY` requiring destination preservation via feedback.
    AfailRgbOnly = 9,
    /// Explicitly forced via `BlendAccuracy::ExactFeedback` (`--vulkan-exact-blend`).
    ForcedExact = 10,
}

/// Shader-side blend source preparation mode packed into `GsPushConstants::frag_flags[21..=23]`.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum DualSrcSubmode {
    /// Normal pass-through `Cs` (no blend, or feedback shader evaluates full `ALPHA`).
    #[default]
    None = 0,
    /// Pre-compute exact integer `min((Cs * C) >> 7, 255)` into `src0` (`AddOneOne`/`RevSubOneOne`).
    CsIntScaled = 1,
    /// Pre-multiply `src0 = (Cs * C) / (128 * 255)` once, `src1.a = C / 128`.
    CsFloatScaled = 2,
    /// `src0 = (Cs * (128 - C)) / (128 * 255)`, `src1.a = C / 128` (`(Cd - Cs)*w + Cs`).
    CsInvScaled = 3,
    /// `src0 = Cs / 255`, `src1.a = C / 128` (`Cd*w + Cs` / `Cs - Cd*w`).
    CsUnscaled = 4,
    /// `src0 = 0`, `src1.a = C / 128` (`Cd*w` / `Cd*(1-w)`).
    ZeroSrc = 5,
    /// Zero-`Cd` blend evaluated in exact signed `i32` inside single-output shader (`HwBlendMode::Disabled`).
    ShaderOnly = 6,
    /// Constant `0` RGB output (`A==B, D==0` or `-Cd*w` with `COLCLAMP=1`).
    ForceZeroRgb = 7,
}

/// `TEST.ATE` fragment-shader gating role packed into `GsPushConstants::frag_flags[18..=20]`.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum FragPassMode {
    /// No per-fragment `ATE` discard.
    #[default]
    Normal = 0,
    /// Single-pass `AFAIL=KEEP`: discard if `!ate_pass`.
    AteKeep = 1,
    /// Pass 1 of 2-pass `AFAIL`: discard if `!ate_pass` (writes FB + ZB).
    AtePassOnly = 2,
    /// Pass 2 of 2-pass `AFAIL`: discard if `ate_pass` (reduced write mask).
    AteFailOnly = 3,
    /// `ATST=NEVER`: every fragment takes `AFAIL` without needing `discard`.
    AlwaysAteFail = 4,
}

/// Shader module + entry-point specialization in [`GeomPipelineKey`].
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum FragShaderVariant {
    GeomFast = 0,
    GeomDiscard = 1,
    GeomFeedback = 2,
    GeomDualSrc = 3,
    GeomDualSrcDiscard = 4,
    TexFast = 5,
    TexDiscard = 6,
    TexFeedback = 7,
    TexDualSrc = 8,
    TexDualSrcDiscard = 9,
    ShuffleFast = 10,
    ShuffleDiscard = 11,
    ShuffleFeedback = 12,
    ShuffleDualSrc = 13,
    ShuffleDualSrcDiscard = 14,
}

impl FragShaderVariant {
    #[inline]
    pub const fn needs_tex_vertex_attr(self) -> bool {
        !matches!(
            self,
            Self::GeomFast
                | Self::GeomDiscard
                | Self::GeomFeedback
                | Self::GeomDualSrc
                | Self::GeomDualSrcDiscard
        )
    }

    #[inline]
    pub const fn is_textured_or_shuffle(self) -> bool {
        self.needs_tex_vertex_attr()
    }

    #[inline]
    pub const fn is_shuffle(self) -> bool {
        matches!(
            self,
            Self::ShuffleFast
                | Self::ShuffleDiscard
                | Self::ShuffleFeedback
                | Self::ShuffleDualSrc
                | Self::ShuffleDualSrcDiscard
        )
    }

    #[inline]
    pub const fn uses_feedback(self) -> bool {
        matches!(
            self,
            Self::GeomFeedback | Self::TexFeedback | Self::ShuffleFeedback
        )
    }

    #[inline]
    pub const fn uses_dual_src(self) -> bool {
        matches!(
            self,
            Self::GeomDualSrc
                | Self::GeomDualSrcDiscard
                | Self::TexDualSrc
                | Self::TexDualSrcDiscard
                | Self::ShuffleDualSrc
                | Self::ShuffleDualSrcDiscard
        )
    }
}

/// Compact hashable pipeline state key for Phase 4 Vulkan pipelines.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct GeomPipelineKey {
    pub topology: GeomTopology,
    pub depth_compare: DepthCompareOp,
    pub depth_write: bool,
    /// 4-bit RGBA write-enable mask (`bit 0 = R`, `bit 1 = G`, `bit 2 = B`, `bit 3 = A`).
    pub color_write_mask: u8,
    pub shader_variant: FragShaderVariant,
    pub hw_blend: HwBlendMode,
}

/// Per-draw texture sampling state carried by [`GsDrawCmd`] when `PRIM.TME == 1`.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct TexDrawState {
    pub tex0: Tex0Reg,
    pub tex1: Tex1Reg,
    pub clamp: ClampReg,
    pub fst: bool,
    /// True for `Sprite` with `FST = 0` (`ST/Q`), where corners are pre-divided linearly and
    /// `TEX1.LCM = 0` LOD uses constant sanitized `v1.q` (`G-031`).
    pub is_sprite_stq: bool,
    /// IEEE-754 bits of sanitized `v1.q` (`f32`) when `is_sprite_stq == true` (else `1.0`).
    pub sprite_q_bits: u32,
    /// Opaque backend texture-chain binding slot within the current batch.
    pub tex_binding_id: u32,
    /// When `Some(texa)`, the textured fragment shader expands raw `PSMCT32` RT alpha with
    /// `PSMCT24` `TEXA` (`TA0` + `AEM`) per texel before bilinear/trilinear filtering.
    pub psmct24_texa_expand: Option<TexAReg>,
}

/// Aliased GPU channel-shuffle mode sampling a 32-bit `ColorTarget` directly in `gs_shuffle.wgsl`.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum ChannelShuffleMode {
    Psmt8h = 1,
    Psmt8 = 2,
    Psmct16 = 3,
}

/// Per-draw GPU Channel Shuffle descriptor carried by [`GsDrawCmd`] (zero CPU readbacks).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct ShuffleDrawState {
    pub mode: ChannelShuffleMode,
    /// Source 32-bit `ColorTarget` base page (`FBP`).
    pub src_fbp: u32,
    /// Source 32-bit `ColorTarget` stride in 64-px units (`FBW`).
    pub src_fbw: u32,
    /// Aliased texture stride in 64-px units (`TEX0.TBW`).
    pub tex_tbw: u32,
    /// `TEXA` register (`TA0`/`TA1`/`AEM`, used for `PSMCT16` expansion).
    pub texa: TexAReg,
    /// True when `src_fbp == dst_fbp` (requires `vkCmdCopyImage` snapshot before sampling).
    pub self_sample: bool,
}

/// Dynamic per-fragment GS state carried by [`GsDrawCmd`] and packed into 72-byte push constants.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct FragDrawState {
    pub scanmsk: ScanMskReg,
    pub fogcol: FogColReg,
    pub alpha: AlphaReg,
    pub test: TestReg,
    pub dimx: DimxReg,
    pub fbmsk: u32,
    pub fge: bool,
    pub abe: bool,
    pub pabe: bool,
    pub dthe: bool,
    pub colclamp: bool,
    pub fba: bool,
    /// `0` = 32-bit (`PSMCT32/Z32`), `1` = 24-bit (`PSMCT24/Z24`), `2` = 16-bit (`PSMCT16/16S/Z16/16S`).
    pub fb_kind: u8,
    pub pass_mode: FragPassMode,
    pub dual_src_submode: DualSrcSubmode,
    /// True if the fragment shader samples `@binding(7) dst_snap`.
    pub needs_dst_feedback: bool,
    /// Primary reason `needs_dst_feedback` was enabled (`FeedbackReason::None` when false).
    pub feedback_reason: FeedbackReason,
    /// True on 32-bit `AFAIL=RGB_ONLY` Pass 2 so destination alpha is preserved even when `FBA=1`.
    pub force_rgb_only: bool,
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

/// Backend context passed into [`GsGeometryAssembler::vertex_kick_with_options`].
#[derive(Copy, Clone, Debug)]
pub struct KickOptions {
    pub tex_binding_id: u32,
    /// Conservative upper bound on sampled texture alpha (`0..=255`) for `H1` `C <= 0x80` proof.
    pub max_tex_alpha: u8,
    /// True when the active Vulkan device supports `dualSrcBlend`.
    pub dual_src_blend_cap: bool,
    pub blend_accuracy: BlendAccuracy,
    pub shuffle: Option<ShuffleDrawState>,
    /// When `Some(texa)`, apply `PSMCT24` `TEXA` (`TA0` + `AEM`) inside `gs_tex.wgsl` per texel.
    pub psmct24_texa_expand: Option<TexAReg>,
}

impl Default for KickOptions {
    fn default() -> Self {
        Self {
            tex_binding_id: 0,
            max_tex_alpha: 0xFF,
            dual_src_blend_cap: false,
            blend_accuracy: BlendAccuracy::DualSrcFast,
            shuffle: None,
            psmct24_texa_expand: None,
        }
    }
}

/// Single coalesced GPU draw command indexing into [`GsGeometryAssembler::vertices`].
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct GsDrawCmd {
    pub target: RenderTargetDesc,
    pub pipeline: GeomPipelineKey,
    pub scissor: ScissorRect,
    pub tex_state: Option<TexDrawState>,
    pub shuffle_state: Option<ShuffleDrawState>,
    pub frag_state: FragDrawState,
    pub first_vertex: u32,
    pub vertex_count: u32,
    pub min_fb_width: u32,
    pub min_fb_height: u32,
    /// Inclusive scissor-clipped pixel bounding box `[x0, y0, x1, y1]` actually touched by this draw.
    pub bbox: [u32; 4],
    /// Disables coalescing across this draw (used on 2-pass `AFAIL` pairs to preserve painter's order).
    pub prevent_coalesce: bool,
}

/// Return `true` iff two inclusive pixel bounding boxes `[x0, y0, x1, y1]` overlap.
#[inline]
pub const fn bboxes_overlap(a: [u32; 4], b: [u32; 4]) -> bool {
    a[0] <= b[2] && b[0] <= a[2] && a[1] <= b[3] && b[1] <= a[3]
}

/// Return the tight inclusive union of two pixel bounding boxes `[x0, y0, x1, y1]`.
#[inline]
pub const fn bbox_union(a: [u32; 4], b: [u32; 4]) -> [u32; 4] {
    [
        if a[0] < b[0] { a[0] } else { b[0] },
        if a[1] < b[1] { a[1] } else { b[1] },
        if a[2] > b[2] { a[2] } else { b[2] },
        if a[3] > b[3] { a[3] } else { b[3] },
    ]
}

/// Return `true` iff every byte lane of `fbmsk` is either `0x00` (all write) or `0xFF` (all masked).
#[inline]
pub const fn is_byte_aligned_fbmsk(fbmsk: u32) -> bool {
    let b0 = fbmsk & 0xFF;
    let b1 = (fbmsk >> 8) & 0xFF;
    let b2 = (fbmsk >> 16) & 0xFF;
    let b3 = (fbmsk >> 24) & 0xFF;
    (b0 == 0 || b0 == 0xFF)
        && (b1 == 0 || b1 == 0xFF)
        && (b2 == 0 || b2 == 0xFF)
        && (b3 == 0 || b3 == 0xFF)
}

/// Encode pixel storage format width category (`0 = 32b`, `1 = 24b`, `2 = 16b`).
#[inline]
pub const fn frame_format_kind(fmt: PixelFormat) -> u8 {
    match fmt {
        PixelFormat::Psmct32 | PixelFormat::Psmz32 => 0,
        PixelFormat::Psmct24 | PixelFormat::Psmz24 => 1,
        PixelFormat::Psmct16
        | PixelFormat::Psmct16s
        | PixelFormat::Psmz16
        | PixelFormat::Psmz16s => 2,
        _ => 0,
    }
}

/// Result of classifying one GS alpha-blend equation (`(((A - B) * C) >> 7) + D`) across all 256
/// raw `(A, B, C, D)` register encodings (`H1` / Guardrail #2).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct BlendClassification {
    pub hw_blend: HwBlendMode,
    pub submode: DualSrcSubmode,
    pub needs_dst_feedback: bool,
    pub feedback_reason: FeedbackReason,
    /// True when `A == B` and `D == Cd` (RGB preserved untouched; mask off RGB write lanes).
    pub mask_rgb_writes: bool,
}

/// Exhaustively classify any PS2 `ALPHA_1/2` blend configuration into zero-barrier hardware
/// (shader-only / Vulkan 1.0 `ONE,ONE` / Dual-Source) vs exact Destination-Feedback (`H1`).
#[allow(clippy::too_many_arguments)]
pub const fn classify_alpha_blend(
    alpha: AlphaReg,
    colclamp: bool,
    pabe: bool,
    dthe_eff: bool,
    fb_kind: u8,
    max_src_alpha: u8,
    dual_src_blend_cap: bool,
    accuracy: BlendAccuracy,
) -> BlendClassification {
    // Normalize reserved selector `3 -> 2 (0)` for A, B, D (`G-026`).
    let a = if alpha.a() == 3 { 2 } else { alpha.a() };
    let b = if alpha.b() == 3 { 2 } else { alpha.b() };
    let d = if alpha.d() == 3 { 2 } else { alpha.d() };
    let c = alpha.c(); // 0=As, 1=Ad, 2=FIX, 3=0 (reserved)

    // `PABE=1` toggles blending per pixel on `(As & 0x80) != 0` (`H4`).
    if pabe {
        // Still fast-path zero-`Cd` equations (handled inside single-output shader with exact PABE!).
        if a != 1 && b != 1 && d != 1 && c != 1 {
            return BlendClassification {
                hw_blend: HwBlendMode::Disabled,
                submode: DualSrcSubmode::ShaderOnly,
                needs_dst_feedback: false,
                feedback_reason: FeedbackReason::None,
                mask_rgb_writes: false,
            };
        }
        return BlendClassification {
            hw_blend: HwBlendMode::Disabled,
            submode: DualSrcSubmode::None,
            needs_dst_feedback: true,
            feedback_reason: FeedbackReason::Pabe,
            mask_rgb_writes: false,
        };
    }

    // Degenerate `((A - B) * C) >> 7 == 0` -> result is strictly `D`!
    let zero_term = a == b || c == 3 || (c == 2 && alpha.fix() == 0);
    if zero_term {
        return match d {
            0 => BlendClassification {
                // Output = Cs
                hw_blend: HwBlendMode::Disabled,
                submode: DualSrcSubmode::None,
                needs_dst_feedback: false,
                feedback_reason: FeedbackReason::None,
                mask_rgb_writes: false,
            },
            2 => BlendClassification {
                // Output = 0
                hw_blend: HwBlendMode::Disabled,
                submode: DualSrcSubmode::ForceZeroRgb,
                needs_dst_feedback: false,
                feedback_reason: FeedbackReason::None,
                mask_rgb_writes: false,
            },
            _ => {
                // Output = Cd: preserve RGB cleanly via color write mask when no dither is applied.
                if dthe_eff {
                    BlendClassification {
                        hw_blend: HwBlendMode::Disabled,
                        submode: DualSrcSubmode::None,
                        needs_dst_feedback: true,
                        feedback_reason: FeedbackReason::DtheOr16Bit,
                        mask_rgb_writes: false,
                    }
                } else {
                    BlendClassification {
                        hw_blend: HwBlendMode::Disabled,
                        submode: DualSrcSubmode::None,
                        needs_dst_feedback: false,
                        feedback_reason: FeedbackReason::None,
                        mask_rgb_writes: true,
                    }
                }
            }
        };
    }

    // `C == Ad` reads destination alpha -> always requires Destination-Feedback.
    if c == 1 {
        return BlendClassification {
            hw_blend: HwBlendMode::Disabled,
            submode: DualSrcSubmode::None,
            needs_dst_feedback: true,
            feedback_reason: FeedbackReason::CIsAd,
            mask_rgb_writes: false,
        };
    }

    // Zero-`Cd` equations (`a, b, d ∈ {0=Cs, 2=0}`, `c ∈ {0=As, 2=FIX}`):
    // Evaluate in exact signed `i32` inside the single-output fragment shader (`0` barriers!).
    if a != 1 && b != 1 && d != 1 {
        return BlendClassification {
            hw_blend: HwBlendMode::Disabled,
            submode: DualSrcSubmode::ShaderOnly,
            needs_dst_feedback: false,
            feedback_reason: FeedbackReason::None,
            mask_rgb_writes: false,
        };
    }

    // Special case `(A=0, B=Cd, D=0)` -> `(-Cd * C) >> 7 <= 0`: clamps to `0` under `COLCLAMP=1`!
    if a == 2 && b == 1 && d == 2 && colclamp && !dthe_eff {
        return BlendClassification {
            hw_blend: HwBlendMode::Disabled,
            submode: DualSrcSubmode::ForceZeroRgb,
            needs_dst_feedback: false,
            feedback_reason: FeedbackReason::None,
            mask_rgb_writes: false,
        };
    }

    // Remaining equations read `Cd` with `c ∈ {0=As, 2=FIX}`.
    // Hardware fixed-function blending requires: `COLCLAMP=1`, `!dthe_eff`, non-16-bit target (`H5`),
    // and `BlendAccuracy::DualSrcFast`.
    if !colclamp {
        return BlendClassification {
            hw_blend: HwBlendMode::Disabled,
            submode: DualSrcSubmode::None,
            needs_dst_feedback: true,
            feedback_reason: FeedbackReason::ColclampZero,
            mask_rgb_writes: false,
        };
    }
    if dthe_eff || fb_kind == 2 {
        return BlendClassification {
            hw_blend: HwBlendMode::Disabled,
            submode: DualSrcSubmode::None,
            needs_dst_feedback: true,
            feedback_reason: FeedbackReason::DtheOr16Bit,
            mask_rgb_writes: false,
        };
    }
    if matches!(accuracy, BlendAccuracy::ExactFeedback) {
        return BlendClassification {
            hw_blend: HwBlendMode::Disabled,
            submode: DualSrcSubmode::None,
            needs_dst_feedback: true,
            feedback_reason: FeedbackReason::ForcedExact,
            mask_rgb_writes: false,
        };
    }

    // Exact integer-precomputed Vulkan 1.0 `ONE, ONE` blends (`0` LSB error, safe for ALL `C ∈ 0..=255`!).
    if a == 0 && b == 2 && d == 1 {
        // `(Cs * C >> 7) + Cd`
        return BlendClassification {
            hw_blend: HwBlendMode::AddOneOne,
            submode: DualSrcSubmode::CsIntScaled,
            needs_dst_feedback: false,
            feedback_reason: FeedbackReason::None,
            mask_rgb_writes: false,
        };
    }
    if a == 2 && b == 0 && d == 1 {
        // `Cd - (Cs * C >> 7)`
        return BlendClassification {
            hw_blend: HwBlendMode::RevSubOneOne,
            submode: DualSrcSubmode::CsIntScaled,
            needs_dst_feedback: false,
            feedback_reason: FeedbackReason::None,
            mask_rgb_writes: false,
        };
    }

    // `(1, 2, 1)` = `Cd*(1+w)`, `(0, 1, 0)` = `Cs*(1+w)-Cd*w`, `(1, 0, 1)` = `Cd*(1+w)-Cs*w`:
    // Coefficients can exceed 1.0 on UNORM -> always route to Accurate Feedback Path!
    if matches!((a, b, d), (1, 2, 1) | (0, 1, 0) | (1, 0, 1)) || !dual_src_blend_cap {
        return BlendClassification {
            hw_blend: HwBlendMode::Disabled,
            submode: DualSrcSubmode::None,
            needs_dst_feedback: true,
            feedback_reason: FeedbackReason::BlendEqOrNoCap,
            mask_rgb_writes: false,
        };
    }

    // Remaining 8 single-`Cd` equations require statically proven `C <= 0x80` (`H1`).
    let c_le_80 = if c == 2 {
        alpha.fix() <= 0x80
    } else {
        max_src_alpha <= 0x80
    };
    if !c_le_80 {
        return BlendClassification {
            hw_blend: HwBlendMode::Disabled,
            submode: DualSrcSubmode::None,
            needs_dst_feedback: true,
            feedback_reason: FeedbackReason::CGt80,
            mask_rgb_writes: false,
        };
    }

    match (a, b, d) {
        // `(Cs - Cd) * w + Cd = Cs*w + Cd*(1-w)` (SrcOver; `src0` multiplied ONCE by `w`!)
        (0, 1, 1) => BlendClassification {
            hw_blend: HwBlendMode::AddOneInvSrc1A,
            submode: DualSrcSubmode::CsFloatScaled,
            needs_dst_feedback: false,
            feedback_reason: FeedbackReason::None,
            mask_rgb_writes: false,
        },
        // `(Cd - Cs) * w + Cs = Cs*(1-w) + Cd*w`
        (1, 0, 0) => BlendClassification {
            hw_blend: HwBlendMode::AddOneSrc1A,
            submode: DualSrcSubmode::CsInvScaled,
            needs_dst_feedback: false,
            feedback_reason: FeedbackReason::None,
            mask_rgb_writes: false,
        },
        // `Cd * w + Cs`
        (1, 2, 0) => BlendClassification {
            hw_blend: HwBlendMode::AddOneSrc1A,
            submode: DualSrcSubmode::CsUnscaled,
            needs_dst_feedback: false,
            feedback_reason: FeedbackReason::None,
            mask_rgb_writes: false,
        },
        // `Cd * w`
        (1, 2, 2) => BlendClassification {
            hw_blend: HwBlendMode::AddOneSrc1A,
            submode: DualSrcSubmode::ZeroSrc,
            needs_dst_feedback: false,
            feedback_reason: FeedbackReason::None,
            mask_rgb_writes: false,
        },
        // `Cs - Cd * w`
        (2, 1, 0) => BlendClassification {
            hw_blend: HwBlendMode::SubOneSrc1A,
            submode: DualSrcSubmode::CsUnscaled,
            needs_dst_feedback: false,
            feedback_reason: FeedbackReason::None,
            mask_rgb_writes: false,
        },
        // `Cd * (1 - w)`
        (2, 1, 1) => BlendClassification {
            hw_blend: HwBlendMode::AddOneInvSrc1A,
            submode: DualSrcSubmode::ZeroSrc,
            needs_dst_feedback: false,
            feedback_reason: FeedbackReason::None,
            mask_rgb_writes: false,
        },
        // `(Cs - Cd) * w = Cs*w - Cd*w`
        (0, 1, 2) => BlendClassification {
            hw_blend: HwBlendMode::SubOneSrc1A,
            submode: DualSrcSubmode::CsFloatScaled,
            needs_dst_feedback: false,
            feedback_reason: FeedbackReason::None,
            mask_rgb_writes: false,
        },
        // `(Cd - Cs) * w = Cd*w - Cs*w`
        (1, 0, 2) => BlendClassification {
            hw_blend: HwBlendMode::RevSubOneSrc1A,
            submode: DualSrcSubmode::CsFloatScaled,
            needs_dst_feedback: false,
            feedback_reason: FeedbackReason::None,
            mask_rgb_writes: false,
        },
        _ => BlendClassification {
            hw_blend: HwBlendMode::Disabled,
            submode: DualSrcSubmode::None,
            needs_dst_feedback: true,
            feedback_reason: FeedbackReason::BlendEqOrNoCap,
            mask_rgb_writes: false,
        },
    }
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

    #[inline]
    pub const fn prim_type(&self) -> PrimitiveType {
        self.prim_type
    }

    /// Update active primitive topology on a `PRIM` (`0x00`) write and clear pending vertices.
    #[inline]
    pub fn on_prim_write(&mut self, prim: PrimReg) {
        self.prim_type = prim.prim_type();
        self.queue_len = 0;
    }

    /// Return `true` if the next vertex kick with `drawing_kick` will assemble and emit a primitive.
    #[inline]
    pub const fn will_emit_draw(&self, drawing_kick: bool) -> bool {
        if !drawing_kick {
            return false;
        }
        let required: u8 = match self.prim_type {
            PrimitiveType::Point => 1,
            PrimitiveType::Line | PrimitiveType::LineStrip | PrimitiveType::Sprite => 2,
            PrimitiveType::Triangle | PrimitiveType::TriangleStrip | PrimitiveType::TriangleFan => {
                3
            }
            PrimitiveType::Reserved => return false,
        };
        self.queue_len + 1 >= required
    }

    /// Preview the `1..=3` latched vertices that will form the next assembled primitive for
    /// `xyz_raw` without mutating the vertex queue (used for conservative Tex-in-RT bounds checks).
    #[inline]
    pub fn preview_primitive_vertices(
        &self,
        regs: &GsRegs,
        xyz_raw: u64,
        has_fog: bool,
    ) -> ([GsVertex; 3], usize) {
        let next_v = latch_vertex(regs, xyz_raw, has_fog);
        let mut out = [next_v; 3];
        let count = match self.prim_type {
            PrimitiveType::Point => 1,
            PrimitiveType::Line | PrimitiveType::LineStrip | PrimitiveType::Sprite => {
                if self.queue_len >= 1 {
                    out[0] = self.queue[0];
                    out[1] = next_v;
                    2
                } else {
                    0
                }
            }
            PrimitiveType::Triangle | PrimitiveType::TriangleStrip | PrimitiveType::TriangleFan => {
                if self.queue_len >= 2 {
                    out[0] = self.queue[0];
                    out[1] = self.queue[1];
                    out[2] = next_v;
                    3
                } else {
                    0
                }
            }
            PrimitiveType::Reserved => 0,
        };
        (out, count)
    }

    /// Process a vertex kick (`XYZ2`/`XYZF2` with `drawing_kick = true`, `XYZ3`/`XYZF3` with `false`).
    pub fn vertex_kick(
        &mut self,
        regs: &GsRegs,
        xyz_raw: u64,
        has_fog: bool,
        drawing_kick: bool,
    ) -> bool {
        self.vertex_kick_with_options(regs, xyz_raw, has_fog, drawing_kick, KickOptions::default())
    }

    /// Process a vertex kick attaching backend texture binding handle `tex_binding_id`.
    pub fn vertex_kick_with_tex(
        &mut self,
        regs: &GsRegs,
        xyz_raw: u64,
        has_fog: bool,
        drawing_kick: bool,
        tex_binding_id: u32,
    ) -> bool {
        self.vertex_kick_with_options(
            regs,
            xyz_raw,
            has_fog,
            drawing_kick,
            KickOptions {
                tex_binding_id,
                ..KickOptions::default()
            },
        )
    }

    /// Process a vertex kick with full Phase 4 Step 3 texture, blending, and shuffle options.
    ///
    /// Returns `true` when the queued vertex or draw buffer reached its explicit cap and should
    /// be flushed by the owning GPU backend.
    pub fn vertex_kick_with_options(
        &mut self,
        regs: &GsRegs,
        xyz_raw: u64,
        has_fog: bool,
        drawing_kick: bool,
        opts: KickOptions,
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
            self.emit_assembled(regs, eff_prim, opts);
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

        self.vertices.len() + 12 >= MAX_BATCH_VERTICES || self.draws.len() + 2 >= MAX_BATCH_DRAWS
    }

    fn emit_assembled(&mut self, regs: &GsRegs, eff_prim: PrimReg, opts: KickOptions) {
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
        let (depth_compare, base_depth_write) = resolve_depth_state(ctx, suppress_z_write);
        if matches!(depth_compare, DepthCompareOp::Never) {
            // `TEST.ZTE=1, ZTST=NEVER` suppresses both FB and ZB writes.
            return;
        }

        let fb_kind = frame_format_kind(fb_psm);
        let fbmsk = ctx.frame.fbmsk();
        let base_color_mask = resolve_color_write_mask(fb_psm, fbmsk);
        let gouraud = eff_prim.iip();
        let tme = eff_prim.tme();
        let fst = eff_prim.fst();
        let shuffle_state = if tme { opts.shuffle } else { None };

        let base_tex_state = |is_sprite_stq: bool, sprite_q_bits: u32| -> Option<TexDrawState> {
            if !tme {
                None
            } else {
                Some(TexDrawState {
                    tex0: ctx.tex0,
                    tex1: ctx.tex1,
                    clamp: ctx.clamp,
                    fst,
                    is_sprite_stq,
                    sprite_q_bits,
                    tex_binding_id: opts.tex_binding_id,
                    psmct24_texa_expand: opts.psmct24_texa_expand,
                })
            }
        };

        // Build geometry vertices + conservative `max_vert_alpha`.
        let mut verts_buf = [GsGpuVertex::default(); 6];
        let verts_len: usize;
        let topology: GeomTopology;
        let tex_state: Option<TexDrawState>;
        let max_vert_alpha: u8;

        match self.prim_type {
            PrimitiveType::Point => {
                let v = self.queue[0];
                let (x_fp, y_fp) = to_screen_fp(ctx, v);
                let px = snap_coord_to_pixel(x_fp, ACTIVE_COVERAGE);
                let py = snap_coord_to_pixel(y_fp, ACTIVE_COVERAGE);
                let z_ndc = z_to_ndc(v.z, z_psm);
                let rgba = [v.r, v.g, v.b, v.a];
                let stq = vertex_tex_stq(v, tme, fst);
                let quad = make_quad_vertices_tex(
                    px as f32,
                    py as f32,
                    (px + 1) as f32,
                    (py + 1) as f32,
                    z_ndc,
                    rgba,
                    [stq; 4],
                    f32::from(v.fog),
                );
                verts_buf = quad;
                verts_len = 6;
                topology = GeomTopology::TriangleList;
                tex_state = base_tex_state(false, 1.0f32.to_bits());
                max_vert_alpha = v.a;
            }
            PrimitiveType::Sprite => {
                let v0 = self.queue[0];
                let v1 = self.queue[1];
                let (x0_fp, y0_fp) = to_screen_fp(ctx, v0);
                let (x1_fp, y1_fp) = to_screen_fp(ctx, v1);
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
                if min_x_fp >= max_x_fp || min_y_fp >= max_y_fp {
                    return;
                }
                let x0 = (min_x_fp as f32) * (1.0 / 16.0);
                let y0 = (min_y_fp as f32) * (1.0 / 16.0);
                let x1 = (max_x_fp as f32) * (1.0 / 16.0);
                let y1 = (max_y_fp as f32) * (1.0 / 16.0);
                // Last-vertex rule: sprite takes color, Z, and fog from `v1` (`G-023`).
                let z_ndc = z_to_ndc(v1.z, z_psm);
                let rgba = [v1.r, v1.g, v1.b, v1.a];

                let (corner_stq, is_sprite_stq, sprite_q_bits) = if !tme {
                    ([[0.0, 0.0, 1.0]; 4], false, 1.0f32.to_bits())
                } else if fst {
                    let u_l = f32::from(left_v.u_raw);
                    let u_r = f32::from(right_v.u_raw);
                    let v_t = f32::from(top_v.v_raw);
                    let v_b = f32::from(bot_v.v_raw);
                    (
                        [
                            [u_l, v_t, 1.0],
                            [u_r, v_t, 1.0],
                            [u_r, v_b, 1.0],
                            [u_l, v_b, 1.0],
                        ],
                        false,
                        1.0f32.to_bits(),
                    )
                } else {
                    let u_l = (f64::from(f32::from_bits(left_v.s_bits))
                        / sanitize_q(f64::from(f32::from_bits(left_v.q_bits))))
                        as f32;
                    let u_r = (f64::from(f32::from_bits(right_v.s_bits))
                        / sanitize_q(f64::from(f32::from_bits(right_v.q_bits))))
                        as f32;
                    let v_t = (f64::from(f32::from_bits(top_v.t_bits))
                        / sanitize_q(f64::from(f32::from_bits(top_v.q_bits))))
                        as f32;
                    let v_b = (f64::from(f32::from_bits(bot_v.t_bits))
                        / sanitize_q(f64::from(f32::from_bits(bot_v.q_bits))))
                        as f32;
                    let q_sprite = sanitize_q(f64::from(f32::from_bits(v1.q_bits))) as f32;
                    (
                        [
                            [u_l, v_t, 1.0],
                            [u_r, v_t, 1.0],
                            [u_r, v_b, 1.0],
                            [u_l, v_b, 1.0],
                        ],
                        true,
                        q_sprite.to_bits(),
                    )
                };

                verts_buf = make_quad_vertices_tex(
                    x0,
                    y0,
                    x1,
                    y1,
                    z_ndc,
                    rgba,
                    corner_stq,
                    f32::from(v1.fog),
                );
                verts_len = 6;
                topology = GeomTopology::TriangleList;
                tex_state = base_tex_state(is_sprite_stq, sprite_q_bits);
                max_vert_alpha = v1.a;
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
                max_vert_alpha = if gouraud { v0.a.max(v1.a) } else { v1.a };
                let stq0 = vertex_tex_stq(v0, tme, fst);
                let stq1 = vertex_tex_stq(v1, tme, fst);
                let f0 = f32::from(v0.fog);
                let f1 = f32::from(v1.fog);
                tex_state = base_tex_state(false, 1.0f32.to_bits());

                if iy0 == iy1 {
                    let (qx0, qx1, lc, rc, lz, rz, lstq, rstq, lf, rf) = if ix0 < ix1 {
                        (
                            ix0 as f32,
                            ix1 as f32,
                            c0,
                            c1,
                            z_to_ndc(v0.z, z_psm),
                            z_to_ndc(v1.z, z_psm),
                            stq0,
                            stq1,
                            f0,
                            f1,
                        )
                    } else {
                        (
                            (ix1 + 1) as f32,
                            (ix0 + 1) as f32,
                            c1,
                            c0,
                            z_to_ndc(v1.z, z_psm),
                            z_to_ndc(v0.z, z_psm),
                            stq1,
                            stq0,
                            f1,
                            f0,
                        )
                    };
                    let y0 = iy0 as f32;
                    let y1 = (iy0 + 1) as f32;
                    let tl = GsGpuVertex {
                        pos_xy: [qx0, y0],
                        z_ndc: lz,
                        rgba: lc,
                        tex_stq: lstq,
                        fog: lf,
                    };
                    let tr = GsGpuVertex {
                        pos_xy: [qx1, y0],
                        z_ndc: rz,
                        rgba: rc,
                        tex_stq: rstq,
                        fog: rf,
                    };
                    let br = GsGpuVertex {
                        pos_xy: [qx1, y1],
                        z_ndc: rz,
                        rgba: rc,
                        tex_stq: rstq,
                        fog: rf,
                    };
                    let bl = GsGpuVertex {
                        pos_xy: [qx0, y1],
                        z_ndc: lz,
                        rgba: lc,
                        tex_stq: lstq,
                        fog: lf,
                    };
                    verts_buf = [tl, tr, br, tl, br, bl];
                    verts_len = 6;
                    topology = GeomTopology::TriangleList;
                } else if ix0 == ix1 {
                    let (qy0, qy1, tc, bc, tz, bz, tstq, bstq, tf, bf) = if iy0 < iy1 {
                        (
                            iy0 as f32,
                            iy1 as f32,
                            c0,
                            c1,
                            z_to_ndc(v0.z, z_psm),
                            z_to_ndc(v1.z, z_psm),
                            stq0,
                            stq1,
                            f0,
                            f1,
                        )
                    } else {
                        (
                            (iy1 + 1) as f32,
                            (iy0 + 1) as f32,
                            c1,
                            c0,
                            z_to_ndc(v1.z, z_psm),
                            z_to_ndc(v0.z, z_psm),
                            stq1,
                            stq0,
                            f1,
                            f0,
                        )
                    };
                    let x0 = ix0 as f32;
                    let x1 = (ix0 + 1) as f32;
                    let tl = GsGpuVertex {
                        pos_xy: [x0, qy0],
                        z_ndc: tz,
                        rgba: tc,
                        tex_stq: tstq,
                        fog: tf,
                    };
                    let tr = GsGpuVertex {
                        pos_xy: [x1, qy0],
                        z_ndc: tz,
                        rgba: tc,
                        tex_stq: tstq,
                        fog: tf,
                    };
                    let br = GsGpuVertex {
                        pos_xy: [x1, qy1],
                        z_ndc: bz,
                        rgba: bc,
                        tex_stq: bstq,
                        fog: bf,
                    };
                    let bl = GsGpuVertex {
                        pos_xy: [x0, qy1],
                        z_ndc: bz,
                        rgba: bc,
                        tex_stq: bstq,
                        fog: bf,
                    };
                    verts_buf = [tl, tr, br, tl, br, bl];
                    verts_len = 6;
                    topology = GeomTopology::TriangleList;
                } else {
                    verts_buf[0] = GsGpuVertex {
                        pos_xy: [ix0 as f32, iy0 as f32],
                        z_ndc: z_to_ndc(v0.z, z_psm),
                        rgba: c0,
                        tex_stq: stq0,
                        fog: f0,
                    };
                    verts_buf[1] = GsGpuVertex {
                        pos_xy: [ix1 as f32, iy1 as f32],
                        z_ndc: z_to_ndc(v1.z, z_psm),
                        rgba: c1,
                        tex_stq: stq1,
                        fog: f1,
                    };
                    verts_len = 2;
                    topology = GeomTopology::LineList;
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
                max_vert_alpha = if gouraud {
                    v0.a.max(v1.a).max(v2.a)
                } else {
                    v2.a
                };
                verts_buf[0] = GsGpuVertex {
                    pos_xy: [(x0_fp as f32) * (1.0 / 16.0), (y0_fp as f32) * (1.0 / 16.0)],
                    z_ndc: z_to_ndc(v0.z, z_psm),
                    rgba: c0,
                    tex_stq: vertex_tex_stq(v0, tme, fst),
                    fog: f32::from(v0.fog),
                };
                verts_buf[1] = GsGpuVertex {
                    pos_xy: [(x1_fp as f32) * (1.0 / 16.0), (y1_fp as f32) * (1.0 / 16.0)],
                    z_ndc: z_to_ndc(v1.z, z_psm),
                    rgba: c1,
                    tex_stq: vertex_tex_stq(v1, tme, fst),
                    fog: f32::from(v1.fog),
                };
                verts_buf[2] = GsGpuVertex {
                    pos_xy: [(x2_fp as f32) * (1.0 / 16.0), (y2_fp as f32) * (1.0 / 16.0)],
                    z_ndc: z_to_ndc(v2.z, z_psm),
                    rgba: c2,
                    tex_stq: vertex_tex_stq(v2, tme, fst),
                    fog: f32::from(v2.fog),
                };
                verts_len = 3;
                topology = GeomTopology::TriangleList;
                tex_state = base_tex_state(false, 1.0f32.to_bits());
            }
            PrimitiveType::Reserved => return,
        }

        let verts = &verts_buf[..verts_len];
        let Some(bbox) = compute_clipped_verts_bbox(verts, scissor) else {
            return;
        };

        // Conservative upper bound on post-TFX source alpha (`H1` `C <= 0x80` check).
        let max_src_alpha = if !tme || !ctx.tex0.tcc() {
            max_vert_alpha
        } else {
            match ctx.tex0.tfx() & 3 {
                0 => ((u16::from(max_vert_alpha) * u16::from(opts.max_tex_alpha)) >> 7).min(255)
                    as u8,
                1 | 3 => opts.max_tex_alpha,
                _ => opts.max_tex_alpha.saturating_add(max_vert_alpha),
            }
        };

        // Resolve `TEST.ATE` / `AFAIL` into 0, 1, or 2 concrete passes (`H2`).
        let ate = ctx.test.ate();
        let atst = ctx.test.atst();
        let raw_afail = ctx.test.afail();
        // `G-024`: on 16-bit targets (`PSMCT16`/`16S`), `AFAIL=RGB_ONLY` promotes to `FB_ONLY`.
        let eff_afail = if fb_kind == 2 && raw_afail == 3 {
            1
        } else {
            raw_afail
        };
        let write_fb_possible = fbmsk != 0xFFFF_FFFF;

        let mut passes: [Option<PassSpec>; 2] = [None, None];
        let prevent_coalesce: bool;

        if !ate || atst == 1 {
            // ATE disabled or ALWAYS: single normal pass.
            passes[0] = Some(PassSpec {
                pass_mode: FragPassMode::Normal,
                depth_write: base_depth_write,
                color_write_mask: base_color_mask,
                force_rgb_only: false,
                suppress_color: !write_fb_possible,
            });
            prevent_coalesce = false;
        } else if atst == 0 {
            // ATST == NEVER: every fragment takes `eff_afail` in 1 pass (0 passes for KEEP).
            prevent_coalesce = false;
            match eff_afail {
                0 => return, // KEEP: nothing written
                1 => {
                    // FB_ONLY
                    if !write_fb_possible {
                        return;
                    }
                    passes[0] = Some(PassSpec {
                        pass_mode: FragPassMode::AlwaysAteFail,
                        depth_write: false,
                        color_write_mask: base_color_mask,
                        force_rgb_only: false,
                        suppress_color: false,
                    });
                }
                2 => {
                    // ZB_ONLY
                    if !base_depth_write {
                        return;
                    }
                    passes[0] = Some(PassSpec {
                        pass_mode: FragPassMode::AlwaysAteFail,
                        depth_write: true,
                        color_write_mask: 0,
                        force_rgb_only: false,
                        suppress_color: true,
                    });
                }
                _ => {
                    // RGB_ONLY (32/24-bit only; 16-bit already promoted to FB_ONLY)
                    if !write_fb_possible {
                        return;
                    }
                    passes[0] = Some(PassSpec {
                        pass_mode: FragPassMode::AlwaysAteFail,
                        depth_write: false,
                        color_write_mask: base_color_mask & !0x8,
                        force_rgb_only: true,
                        suppress_color: false,
                    });
                }
            }
        } else {
            // Dynamic per-fragment `ATST ∈ 2..=7`.
            match eff_afail {
                0 => {
                    // KEEP: single pass with shader `discard` on fail.
                    passes[0] = Some(PassSpec {
                        pass_mode: FragPassMode::AteKeep,
                        depth_write: base_depth_write,
                        color_write_mask: base_color_mask,
                        force_rgb_only: false,
                        suppress_color: !write_fb_possible,
                    });
                    prevent_coalesce = false;
                }
                1 => {
                    // FB_ONLY: pass writes FB+ZB, fail writes FB only.
                    if !base_depth_write {
                        // Identical masks for pass & fail -> 1 normal pass!
                        passes[0] = Some(PassSpec {
                            pass_mode: FragPassMode::Normal,
                            depth_write: false,
                            color_write_mask: base_color_mask,
                            force_rgb_only: false,
                            suppress_color: !write_fb_possible,
                        });
                        prevent_coalesce = false;
                    } else {
                        passes[0] = Some(PassSpec {
                            pass_mode: FragPassMode::AtePassOnly,
                            depth_write: true,
                            color_write_mask: base_color_mask,
                            force_rgb_only: false,
                            suppress_color: !write_fb_possible,
                        });
                        if write_fb_possible {
                            passes[1] = Some(PassSpec {
                                pass_mode: FragPassMode::AteFailOnly,
                                depth_write: false,
                                color_write_mask: base_color_mask,
                                force_rgb_only: false,
                                suppress_color: false,
                            });
                        }
                        prevent_coalesce = passes[1].is_some();
                    }
                }
                2 => {
                    // ZB_ONLY: pass writes FB+ZB, fail writes ZB only.
                    if !write_fb_possible {
                        passes[0] = Some(PassSpec {
                            pass_mode: FragPassMode::Normal,
                            depth_write: base_depth_write,
                            color_write_mask: 0,
                            force_rgb_only: false,
                            suppress_color: true,
                        });
                        prevent_coalesce = false;
                    } else {
                        passes[0] = Some(PassSpec {
                            pass_mode: FragPassMode::AtePassOnly,
                            depth_write: base_depth_write,
                            color_write_mask: base_color_mask,
                            force_rgb_only: false,
                            suppress_color: false,
                        });
                        if base_depth_write {
                            passes[1] = Some(PassSpec {
                                pass_mode: FragPassMode::AteFailOnly,
                                depth_write: true,
                                color_write_mask: 0,
                                force_rgb_only: false,
                                suppress_color: true,
                            });
                        }
                        prevent_coalesce = passes[1].is_some();
                    }
                }
                _ => {
                    // RGB_ONLY (32/24-bit): pass writes RGBA+ZB, fail writes RGB only (no A, no ZB).
                    if fb_kind == 1 && !base_depth_write {
                        // 24-bit already masks alpha and depth_write is false -> 1 normal pass!
                        passes[0] = Some(PassSpec {
                            pass_mode: FragPassMode::Normal,
                            depth_write: false,
                            color_write_mask: base_color_mask,
                            force_rgb_only: false,
                            suppress_color: !write_fb_possible,
                        });
                        prevent_coalesce = false;
                    } else {
                        passes[0] = Some(PassSpec {
                            pass_mode: FragPassMode::AtePassOnly,
                            depth_write: base_depth_write,
                            color_write_mask: base_color_mask,
                            force_rgb_only: false,
                            suppress_color: !write_fb_possible,
                        });
                        if write_fb_possible {
                            passes[1] = Some(PassSpec {
                                pass_mode: FragPassMode::AteFailOnly,
                                depth_write: false,
                                color_write_mask: base_color_mask & !0x8,
                                force_rgb_only: true,
                                suppress_color: false,
                            });
                        }
                        prevent_coalesce = passes[1].is_some();
                    }
                }
            }
        }

        let scanmsk_active = matches!(regs.scanmsk.msk(), 2 | 3);
        let date_active = ctx.test.date();
        let dthe_eff = regs.dthe && fb_kind == 2;
        let non_byte_fbmsk = !is_byte_aligned_fbmsk(fbmsk);

        for spec in passes.into_iter().flatten() {
            let abe_active = eff_prim.abe() && !spec.suppress_color;
            let (hw_blend, dual_src_submode, needs_dst_feedback, feedback_reason, eff_color_mask) =
                if spec.suppress_color {
                    let reason = if date_active {
                        FeedbackReason::Date
                    } else {
                        FeedbackReason::None
                    };
                    (
                        HwBlendMode::Disabled,
                        DualSrcSubmode::None,
                        date_active,
                        reason,
                        0u8,
                    )
                } else {
                    let mut blend_cls = if abe_active {
                        classify_alpha_blend(
                            ctx.alpha,
                            regs.colclamp,
                            regs.pabe,
                            dthe_eff,
                            fb_kind,
                            max_src_alpha,
                            opts.dual_src_blend_cap,
                            opts.blend_accuracy,
                        )
                    } else {
                        BlendClassification {
                            hw_blend: HwBlendMode::Disabled,
                            submode: DualSrcSubmode::None,
                            needs_dst_feedback: false,
                            feedback_reason: FeedbackReason::None,
                            mask_rgb_writes: false,
                        }
                    };

                    // `DATE`, non-byte bitwise `FBMSK` (`09` FBP=2 `0x8000_00FF`), or 16-bit `ABE`
                    // force the exact Destination-Feedback shader (`H3`, `H5`).
                    let force_reason = if date_active {
                        Some(FeedbackReason::Date)
                    } else if non_byte_fbmsk {
                        Some(FeedbackReason::BitwiseFbmsk)
                    } else {
                        None
                    };
                    if let Some(reason) = force_reason {
                        blend_cls.needs_dst_feedback = true;
                        blend_cls.feedback_reason = reason;
                        blend_cls.hw_blend = HwBlendMode::Disabled;
                        blend_cls.submode = DualSrcSubmode::None;
                        blend_cls.mask_rgb_writes = false;
                    }

                    let mut mask = if blend_cls.needs_dst_feedback && non_byte_fbmsk {
                        // Feedback shader blends masked bitfields directly; write all active lanes
                        // (still masking alpha on `PSMCT24` and `AFAIL=RGB_ONLY`).
                        let mut m = if fb_kind == 1 { 0x7 } else { 0xF };
                        if spec.force_rgb_only {
                            m &= !0x8;
                        }
                        m
                    } else {
                        spec.color_write_mask
                    };
                    if blend_cls.mask_rgb_writes {
                        mask &= 0x8;
                    }
                    (
                        blend_cls.hw_blend,
                        blend_cls.submode,
                        blend_cls.needs_dst_feedback,
                        blend_cls.feedback_reason,
                        mask,
                    )
                };
            debug_assert_eq!(needs_dst_feedback, feedback_reason != FeedbackReason::None);

            let needs_discard = scanmsk_active
                || matches!(
                    spec.pass_mode,
                    FragPassMode::AteKeep | FragPassMode::AtePassOnly | FragPassMode::AteFailOnly
                );
            let shader_variant = select_shader_variant(
                tme,
                shuffle_state.is_some(),
                needs_dst_feedback,
                hw_blend.uses_dual_src(),
                needs_discard,
            );

            let pipeline = GeomPipelineKey {
                topology,
                depth_compare,
                depth_write: spec.depth_write,
                color_write_mask: eff_color_mask,
                shader_variant,
                hw_blend,
            };

            let frag_state = FragDrawState {
                scanmsk: regs.scanmsk,
                fogcol: regs.fogcol,
                alpha: ctx.alpha,
                test: ctx.test,
                dimx: regs.dimx,
                fbmsk,
                fge: eff_prim.fge(),
                abe: abe_active,
                pabe: regs.pabe,
                dthe: dthe_eff,
                colclamp: regs.colclamp,
                fba: ctx.fba,
                fb_kind,
                pass_mode: spec.pass_mode,
                dual_src_submode,
                needs_dst_feedback,
                feedback_reason,
                force_rgb_only: spec.force_rgb_only,
            };

            self.push_draw(
                target,
                pipeline,
                scissor,
                tex_state,
                shuffle_state,
                frag_state,
                min_fb_width,
                min_fb_height,
                bbox,
                prevent_coalesce,
                verts,
            );
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn push_draw(
        &mut self,
        target: RenderTargetDesc,
        pipeline: GeomPipelineKey,
        scissor: ScissorRect,
        tex_state: Option<TexDrawState>,
        shuffle_state: Option<ShuffleDrawState>,
        frag_state: FragDrawState,
        min_fb_width: u32,
        min_fb_height: u32,
        bbox: [u32; 4],
        prevent_coalesce: bool,
        verts: &[GsGpuVertex],
    ) {
        debug_assert!(!verts.is_empty());
        let first_vertex = self.vertices.len() as u32;
        let added = verts.len() as u32;
        self.vertices.extend_from_slice(verts);

        if !prevent_coalesce {
            if let Some(last) = self.draws.last_mut() {
                // Disjoint feedback primitives can share one draw & one snapshot copy; overlapping
                // feedback primitives MUST split so `flush()` refreshes `feedback_copy` between them.
                let overlap_blocks_coalesce =
                    frag_state.needs_dst_feedback && bboxes_overlap(last.bbox, bbox);
                let self_shuffle_overlap =
                    shuffle_state.is_some_and(|s| s.self_sample) && bboxes_overlap(last.bbox, bbox);
                if !last.prevent_coalesce
                    && !overlap_blocks_coalesce
                    && !self_shuffle_overlap
                    && last.target == target
                    && last.pipeline == pipeline
                    && last.scissor == scissor
                    && last.tex_state == tex_state
                    && last.shuffle_state == shuffle_state
                    && last.frag_state == frag_state
                    && last.first_vertex + last.vertex_count == first_vertex
                {
                    last.vertex_count += added;
                    last.min_fb_width = last.min_fb_width.max(min_fb_width);
                    last.min_fb_height = last.min_fb_height.max(min_fb_height);
                    last.bbox = bbox_union(last.bbox, bbox);
                    return;
                }
            }
        }

        self.draws.push(GsDrawCmd {
            target,
            pipeline,
            scissor,
            tex_state,
            shuffle_state,
            frag_state,
            first_vertex,
            vertex_count: added,
            min_fb_width,
            min_fb_height,
            bbox,
            prevent_coalesce,
        });
    }
}

#[derive(Copy, Clone)]
struct PassSpec {
    pass_mode: FragPassMode,
    depth_write: bool,
    color_write_mask: u8,
    force_rgb_only: bool,
    suppress_color: bool,
}

#[inline]
const fn select_shader_variant(
    tme: bool,
    is_shuffle: bool,
    needs_dst_feedback: bool,
    uses_dual_src: bool,
    needs_discard: bool,
) -> FragShaderVariant {
    if is_shuffle {
        if needs_dst_feedback {
            FragShaderVariant::ShuffleFeedback
        } else if uses_dual_src {
            if needs_discard {
                FragShaderVariant::ShuffleDualSrcDiscard
            } else {
                FragShaderVariant::ShuffleDualSrc
            }
        } else if needs_discard {
            FragShaderVariant::ShuffleDiscard
        } else {
            FragShaderVariant::ShuffleFast
        }
    } else if tme {
        if needs_dst_feedback {
            FragShaderVariant::TexFeedback
        } else if uses_dual_src {
            if needs_discard {
                FragShaderVariant::TexDualSrcDiscard
            } else {
                FragShaderVariant::TexDualSrc
            }
        } else if needs_discard {
            FragShaderVariant::TexDiscard
        } else {
            FragShaderVariant::TexFast
        }
    } else if needs_dst_feedback {
        FragShaderVariant::GeomFeedback
    } else if uses_dual_src {
        if needs_discard {
            FragShaderVariant::GeomDualSrcDiscard
        } else {
            FragShaderVariant::GeomDualSrc
        }
    } else if needs_discard {
        FragShaderVariant::GeomDiscard
    } else {
        FragShaderVariant::GeomFast
    }
}

/// Compute the inclusive scissor-clipped pixel bounding box `[x0, y0, x1, y1]` for `verts`.
#[inline]
fn compute_clipped_verts_bbox(verts: &[GsGpuVertex], scissor: ScissorRect) -> Option<[u32; 4]> {
    if scissor.width == 0 || scissor.height == 0 || verts.is_empty() {
        return None;
    }
    let mut min_x = f32::INFINITY;
    let mut min_y = f32::INFINITY;
    let mut max_x = f32::NEG_INFINITY;
    let mut max_y = f32::NEG_INFINITY;
    for v in verts {
        min_x = min_x.min(v.pos_xy[0]);
        min_y = min_y.min(v.pos_xy[1]);
        max_x = max_x.max(v.pos_xy[0]);
        max_y = max_y.max(v.pos_xy[1]);
    }
    if !min_x.is_finite() || !min_y.is_finite() || !max_x.is_finite() || !max_y.is_finite() {
        return None;
    }
    let sc_x0 = scissor.x.max(0);
    let sc_y0 = scissor.y.max(0);
    let sc_x1 = scissor.x + (scissor.width as i32) - 1;
    let sc_y1 = scissor.y + (scissor.height as i32) - 1;
    let vx0 = (min_x.floor() as i32).max(sc_x0);
    let vy0 = (min_y.floor() as i32).max(sc_y0);
    let vx1 = ((max_x.ceil() as i32) - 1)
        .max(min_x.floor() as i32)
        .min(sc_x1);
    let vy1 = ((max_y.ceil() as i32) - 1)
        .max(min_y.floor() as i32)
        .min(sc_y1);
    if vx0 > vx1 || vy0 > vy1 {
        return None;
    }
    Some([vx0 as u32, vy0 as u32, vx1 as u32, vy1 as u32])
}

#[inline]
fn vertex_tex_stq(v: GsVertex, tme: bool, fst: bool) -> [f32; 3] {
    if !tme {
        [0.0, 0.0, 1.0]
    } else if fst {
        [f32::from(v.u_raw), f32::from(v.v_raw), 1.0]
    } else {
        [
            f32::from_bits(v.s_bits),
            f32::from_bits(v.t_bits),
            f32::from_bits(v.q_bits),
        ]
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

#[allow(clippy::too_many_arguments)]
#[inline]
fn make_quad_vertices_tex(
    x0: f32,
    y0: f32,
    x1: f32,
    y1: f32,
    z_ndc: f32,
    rgba: [u8; 4],
    corner_stq: [[f32; 3]; 4],
    fog: f32,
) -> [GsGpuVertex; 6] {
    let tl = GsGpuVertex {
        pos_xy: [x0, y0],
        z_ndc,
        rgba,
        tex_stq: corner_stq[0],
        fog,
    };
    let tr = GsGpuVertex {
        pos_xy: [x1, y0],
        z_ndc,
        rgba,
        tex_stq: corner_stq[1],
        fog,
    };
    let br = GsGpuVertex {
        pos_xy: [x1, y1],
        z_ndc,
        rgba,
        tex_stq: corner_stq[2],
        fog,
    };
    let bl = GsGpuVertex {
        pos_xy: [x0, y1],
        z_ndc,
        rgba,
        tex_stq: corner_stq[3],
        fog,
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

    fn pack_xyzf(x_fp: i32, y_fp: i32, z: u32, fog: u8) -> u64 {
        u64::from(x_fp as u16)
            | (u64::from(y_fp as u16) << 16)
            | (u64::from(z & 0x00FF_FFFF) << 32)
            | (u64::from(fog) << 56)
    }

    fn pack_alpha(a: u8, b: u8, c: u8, d: u8, fix: u8) -> AlphaReg {
        AlphaReg(
            u64::from(a & 3)
                | (u64::from(b & 3) << 2)
                | (u64::from(c & 3) << 4)
                | (u64::from(d & 3) << 6)
                | (u64::from(fix) << 32),
        )
    }

    fn setup_regs() -> GsRegs {
        let mut regs = GsRegs::new();
        regs.write_internal(gs_reg::PRMODECONT, 1);
        regs.write_internal(gs_reg::FRAME_1, 0x0000_0000_0005_0000);
        regs.write_internal(gs_reg::ZBUF_1, 0x0000_0000_0000_0030);
        regs.write_internal(gs_reg::SCISSOR_1, 0x00EF_0000_013F_0000);
        regs.write_internal(gs_reg::TEST_1, 0x0005_0000); // ZTE=1, ZTST=GEQUAL
        regs.write_internal(gs_reg::COLCLAMP, 1);
        regs
    }

    #[test]
    fn vertex_layout_is_32_bytes_with_fog_at_offset_28() {
        assert_eq!(core::mem::size_of::<GsGpuVertex>(), 32);
        assert_eq!(core::mem::align_of::<GsGpuVertex>(), 4);
        assert_eq!(core::mem::offset_of!(GsGpuVertex, pos_xy), 0);
        assert_eq!(core::mem::offset_of!(GsGpuVertex, z_ndc), 8);
        assert_eq!(core::mem::offset_of!(GsGpuVertex, rgba), 12);
        assert_eq!(core::mem::offset_of!(GsGpuVertex, tex_stq), 16);
        assert_eq!(core::mem::offset_of!(GsGpuVertex, fog), 28);
    }

    #[test]
    fn sprite_uses_last_vertex_color_z_fog_and_coalesces_batches() {
        let mut regs = setup_regs();
        let mut asm = GsGeometryAssembler::new();
        regs.write_internal(gs_reg::PRIM, 6);
        asm.on_prim_write(regs.prim);

        regs.write_internal(gs_reg::RGBAQ, 0x3F80_0000_8000_00FF);
        asm.vertex_kick(&regs, pack_xyzf(20 * 16, 10 * 16, 10, 0x11), true, true);
        regs.write_internal(gs_reg::RGBAQ, 0x3F80_0000_8000_FF00);
        asm.vertex_kick(&regs, pack_xyzf(28 * 16, 18 * 16, 500, 0x99), true, true);

        asm.vertex_kick(&regs, pack_xyzf(80 * 16 + 8, 10 * 16, 0, 0x22), true, true);
        regs.write_internal(gs_reg::RGBAQ, 0x3F80_0000_80FF_0000);
        asm.vertex_kick(
            &regs,
            pack_xyzf(84 * 16 + 8, 12 * 16, 900, 0xAA),
            true,
            true,
        );

        assert_eq!(asm.draws().len(), 1);
        assert_eq!(asm.vertices().len(), 12);
        for v in &asm.vertices()[0..6] {
            assert_eq!(v.rgba, [0x00, 0xFF, 0x00, 0x80]);
            assert_eq!(v.z_ndc, z_to_ndc(500, PixelFormat::Psmz32));
            assert_eq!(v.fog, 153.0); // 0x99 from v1!
        }
        assert_eq!(asm.vertices()[6].fog, 170.0); // 0xAA from v1!
        assert_eq!(asm.vertices()[6].pos_xy, [80.5, 10.0]);
        assert_eq!(asm.vertices()[8].pos_xy, [84.5, 12.0]);
    }

    #[test]
    fn flat_triangle_interpolates_vertex_fog_regardless_of_iip() {
        let mut regs = setup_regs();
        let mut asm = GsGeometryAssembler::new();
        // Flat (IIP=0) fogged triangle (`PRIM = 3 | FGE(0x20) = 0x23`)
        regs.write_internal(gs_reg::PRIM, 0x23);
        asm.on_prim_write(regs.prim);
        regs.write_internal(gs_reg::RGBAQ, 0x3F80_0000_8011_2233);
        asm.vertex_kick(&regs, pack_xyzf(0, 0, 10, 0xFF), true, true);
        asm.vertex_kick(&regs, pack_xyzf(32 * 16, 0, 10, 0x00), true, true);
        regs.write_internal(gs_reg::RGBAQ, 0x3F80_0000_80AA_BBCC);
        asm.vertex_kick(&regs, pack_xyzf(0, 32 * 16, 10, 0x80), true, true);

        assert_eq!(asm.draws().len(), 1);
        assert_eq!(asm.vertices().len(), 3);
        // Provoking color replicated, but fog stays distinct per vertex (`G-023`)!
        assert_eq!(asm.vertices()[0].rgba, [0xCC, 0xBB, 0xAA, 0x80]);
        assert_eq!(asm.vertices()[0].fog, 255.0);
        assert_eq!(asm.vertices()[1].fog, 0.0);
        assert_eq!(asm.vertices()[2].fog, 128.0);
    }

    #[test]
    fn point_expands_to_snapped_1x1_quad_and_adc_skips_strip_triangle() {
        let mut regs = setup_regs();
        let mut asm = GsGeometryAssembler::new();

        regs.write_internal(gs_reg::PRIM, 0);
        asm.on_prim_write(regs.prim);
        regs.write_internal(gs_reg::RGBAQ, 0x3F80_0000_8012_3456);
        asm.vertex_kick(&regs, pack_xyz(0x00C2, 0x0044, 1), false, true);
        assert_eq!(asm.draws().len(), 1);
        assert_eq!(asm.vertices().len(), 6);
        assert_eq!(asm.vertices()[0].pos_xy, [12.0, 4.0]);
        assert_eq!(asm.vertices()[2].pos_xy, [13.0, 5.0]);

        regs.write_internal(gs_reg::PRIM, 4);
        asm.on_prim_write(regs.prim);
        asm.vertex_kick(&regs, pack_xyz(20 * 16, 4 * 16, 1), false, true);
        asm.vertex_kick(&regs, pack_xyz(28 * 16, 4 * 16, 1), false, true);
        regs.write_internal(gs_reg::RGBAQ, 0x3F80_0000_8000_FF00);
        asm.vertex_kick(&regs, pack_xyz(20 * 16, 12 * 16, 1), false, true);
        asm.vertex_kick(&regs, pack_xyz(28 * 16, 12 * 16, 1), false, false);
        regs.write_internal(gs_reg::RGBAQ, 0x3F80_0000_80FF_4020);
        asm.vertex_kick(&regs, pack_xyz(28 * 16, 20 * 16, 1), false, true);

        assert_eq!(asm.draws().len(), 1);
        assert_eq!(asm.vertices().len(), 12);
        assert_eq!(asm.vertices()[6].rgba, [0x00, 0xFF, 0x00, 0x80]);
        assert_eq!(asm.vertices()[9].rgba, [0x20, 0x40, 0xFF, 0x80]);
    }

    #[test]
    fn fbmsk_and_psmct24_map_to_expected_color_write_masks() {
        assert_eq!(resolve_color_write_mask(PixelFormat::Psmct32, 0), 0xF);
        assert_eq!(
            resolve_color_write_mask(PixelFormat::Psmct24, 0x0000_FF00),
            0x5
        );
        assert_eq!(
            resolve_color_write_mask(PixelFormat::Psmct32, 0xFFFF_FFFF),
            0x0
        );
        assert!(is_byte_aligned_fbmsk(0x00FF_00FF));
        assert!(!is_byte_aligned_fbmsk(0x8000_00FF));
    }

    #[test]
    fn sprite_uv_and_stq_handle_axis_flips_predivide_v1_q_and_batch_splits() {
        let mut regs = setup_regs();
        let mut asm = GsGeometryAssembler::new();

        regs.write_internal(gs_reg::PRIM, 0x0116);
        asm.on_prim_write(regs.prim);
        assert!(!asm.will_emit_draw(true));
        regs.write_internal(gs_reg::UV, 0x0020_0010);
        asm.vertex_kick_with_tex(&regs, pack_xyz(20 * 16, 4 * 16, 10), false, true, 7);
        assert!(asm.will_emit_draw(true));
        regs.write_internal(gs_reg::UV, 0x0080_0040);
        asm.vertex_kick_with_tex(&regs, pack_xyz(10 * 16, 12 * 16, 10), false, true, 7);

        assert_eq!(asm.draws().len(), 1);
        let d0 = asm.draws()[0];
        assert!(d0.pipeline.shader_variant.is_textured_or_shuffle());
        let ts0 = d0.tex_state.expect("textured draw");
        assert!(ts0.fst);
        assert!(!ts0.is_sprite_stq);
        assert_eq!(ts0.tex_binding_id, 7);
        assert_eq!(asm.vertices()[0].tex_stq, [64.0, 32.0, 1.0]);
        assert_eq!(asm.vertices()[2].tex_stq, [16.0, 128.0, 1.0]);

        regs.write_internal(gs_reg::PRIM, 0x0016);
        asm.on_prim_write(regs.prim);
        regs.write_internal(gs_reg::ST, 0x3F00_0000_0000_0000);
        regs.write_internal(gs_reg::RGBAQ, 0x4000_0000_8080_8080);
        asm.vertex_kick_with_tex(&regs, pack_xyz(0, 0, 10), false, true, 8);
        regs.write_internal(gs_reg::ST, 0x3F80_0000_4000_0000);
        regs.write_internal(gs_reg::RGBAQ, 0x4080_0000_8080_8080);
        asm.vertex_kick_with_tex(&regs, pack_xyz(16 * 16, 8 * 16, 10), false, true, 8);

        assert_eq!(asm.draws().len(), 2);
        let ts1 = asm.draws()[1].tex_state.expect("stq sprite");
        assert!(!ts1.fst);
        assert!(ts1.is_sprite_stq);
        assert_eq!(f32::from_bits(ts1.sprite_q_bits), 4.0);
        assert_eq!(asm.vertices()[6].tex_stq, [0.0, 0.25, 1.0]);
        assert_eq!(asm.vertices()[8].tex_stq, [0.5, 0.25, 1.0]);
    }

    #[test]
    fn blend_classifier_covers_all_256_abcd_combinations_and_c_gt_80_clamping_hazard() {
        // Exhaustively verify invariants across all 256 raw (A, B, C, D) encodings!
        for raw in 0u16..256 {
            let a = (raw & 3) as u8;
            let b = ((raw >> 2) & 3) as u8;
            let c = ((raw >> 4) & 3) as u8;
            let d = ((raw >> 6) & 3) as u8;
            let alpha_le = pack_alpha(a, b, c, d, 0x80);
            let cls_le = classify_alpha_blend(
                alpha_le,
                true,
                false,
                false,
                0,
                0x80,
                true,
                BlendAccuracy::DualSrcFast,
            );
            // Dual-source and feedback must never be set simultaneously.
            assert!(!(cls_le.hw_blend.uses_dual_src() && cls_le.needs_dst_feedback));
            // Reserved `3` must behave identically to `2 (0)` for A, B, D.
            let norm = pack_alpha(
                if a == 3 { 2 } else { a },
                if b == 3 { 2 } else { b },
                c,
                if d == 3 { 2 } else { d },
                0x80,
            );
            assert_eq!(
                cls_le,
                classify_alpha_blend(
                    norm,
                    true,
                    false,
                    false,
                    0,
                    0x80,
                    true,
                    BlendAccuracy::DualSrcFast
                )
            );
        }

        // SrcOver `(0, 1, 0, 1)` with As <= 0x80 uses Dual-Source `AddOneInvSrc1A` + `CsFloatScaled`.
        let src_over = pack_alpha(0, 1, 0, 1, 0);
        let fast = classify_alpha_blend(
            src_over,
            true,
            false,
            false,
            0,
            0x80,
            true,
            BlendAccuracy::DualSrcFast,
        );
        assert_eq!(fast.hw_blend, HwBlendMode::AddOneInvSrc1A);
        assert_eq!(fast.submode, DualSrcSubmode::CsFloatScaled);
        assert!(!fast.needs_dst_feedback);

        // `H1` Guardrail: SrcOver with `max_src_alpha = 0xFF` (`> 0x80`) MUST route to Feedback!
        let over_80 = classify_alpha_blend(
            src_over,
            true,
            false,
            false,
            0,
            0xFF,
            true,
            BlendAccuracy::DualSrcFast,
        );
        assert!(over_80.needs_dst_feedback);
        assert_eq!(over_80.hw_blend, HwBlendMode::Disabled);

        // Additive `(0, 2, 2, 1)` with `FIX = 0xFF` stays on exact Vulkan 1.0 `AddOneOne`!
        let add_255 = pack_alpha(0, 2, 2, 1, 0xFF);
        let add_cls = classify_alpha_blend(
            add_255,
            true,
            false,
            false,
            0,
            0xFF,
            false, // works even WITHOUT dualSrcBlend!
            BlendAccuracy::DualSrcFast,
        );
        assert_eq!(add_cls.hw_blend, HwBlendMode::AddOneOne);
        assert_eq!(add_cls.submode, DualSrcSubmode::CsIntScaled);
        assert!(!add_cls.needs_dst_feedback);

        // `COLCLAMP=0`, `PABE=1`, `C=Ad`, `PSMCT16`, and `ExactFeedback` route to Feedback!
        assert!(
            classify_alpha_blend(
                src_over,
                false,
                false,
                false,
                0,
                0x80,
                true,
                BlendAccuracy::DualSrcFast
            )
            .needs_dst_feedback
        );
        assert!(
            classify_alpha_blend(
                src_over,
                true,
                true,
                false,
                0,
                0x80,
                true,
                BlendAccuracy::DualSrcFast
            )
            .needs_dst_feedback
        );
        assert!(
            classify_alpha_blend(
                pack_alpha(0, 2, 1, 2, 0),
                true,
                false,
                false,
                0,
                0x80,
                true,
                BlendAccuracy::DualSrcFast
            )
            .needs_dst_feedback
        );
        assert!(
            classify_alpha_blend(
                src_over,
                true,
                false,
                false,
                2,
                0x80,
                true,
                BlendAccuracy::DualSrcFast
            )
            .needs_dst_feedback
        );
        assert!(
            classify_alpha_blend(
                src_over,
                true,
                false,
                false,
                0,
                0x80,
                true,
                BlendAccuracy::ExactFeedback
            )
            .needs_dst_feedback
        );
    }

    #[test]
    fn afail_two_pass_splits_prevent_overlap_coalescing_and_promote_psm16_rgb_only() {
        let mut regs = setup_regs();
        let mut asm = GsGeometryAssembler::new();
        regs.write_internal(gs_reg::PRIM, 6);
        asm.on_prim_write(regs.prim);
        // ATE=1, ATST=GREATER(6), AREF=0x80, AFAIL=RGB_ONLY(3), ZTE=1, ZTST=GEQUAL(2)
        regs.write_internal(gs_reg::TEST_1, 0x0005_380D);
        regs.write_internal(gs_reg::RGBAQ, 0x3F80_0000_40AA_BBCC);
        asm.vertex_kick(&regs, pack_xyz(0, 0, 100), false, true);
        asm.vertex_kick(&regs, pack_xyz(8 * 16, 8 * 16, 100), false, true);

        // Must emit 2 non-coalescing passes: Pass 1 (AtePassOnly, RGBA+Z), Pass 2 (AteFailOnly, RGB only, no Z).
        assert_eq!(asm.draws().len(), 2);
        assert_eq!(
            asm.draws()[0].frag_state.pass_mode,
            FragPassMode::AtePassOnly
        );
        assert!(asm.draws()[0].pipeline.depth_write);
        assert_eq!(asm.draws()[0].pipeline.color_write_mask, 0xF);
        assert!(asm.draws()[0].prevent_coalesce);
        assert_eq!(
            asm.draws()[1].frag_state.pass_mode,
            FragPassMode::AteFailOnly
        );
        assert!(!asm.draws()[1].pipeline.depth_write);
        assert_eq!(asm.draws()[1].pipeline.color_write_mask, 0x7);
        assert!(asm.draws()[1].frag_state.force_rgb_only);
        assert!(asm.draws()[1].prevent_coalesce);

        // On PSMCT16 (`G-024`), AFAIL=RGB_ONLY promotes to FB_ONLY (Pass 2 keeps alpha bit 3!).
        asm.clear_batch();
        regs.write_internal(gs_reg::FRAME_1, 0x0000_0000_0201_0002); // PSMCT16
        asm.vertex_kick(&regs, pack_xyz(0, 0, 100), false, true);
        asm.vertex_kick(&regs, pack_xyz(8 * 16, 8 * 16, 100), false, true);
        assert_eq!(asm.draws().len(), 2);
        assert_eq!(asm.draws()[1].pipeline.color_write_mask, 0xF);
        assert!(!asm.draws()[1].frag_state.force_rgb_only);
    }

    #[test]
    fn exhaustive_cpu_blend_model_sweep_all_safe_equations_and_full_range_one_one() {
        use crate::fragment::{apply_alpha_blend, apply_dither_and_colclamp};

        // Mirrors `gs_frag_common.wgsl` + `DUAL_SRC_FOOTER_TEMPLATE` + Vulkan `R8G8B8A8_UNORM` blend.
        #[inline]
        fn eval_hw_blend_model(
            cls: BlendClassification,
            alpha: AlphaReg,
            cs: u8,
            cd: u8,
            c_val: u8,
        ) -> u8 {
            if cls.mask_rgb_writes {
                return cd;
            }
            match cls.submode {
                DualSrcSubmode::None => cs,
                DualSrcSubmode::ForceZeroRgb => 0,
                DualSrcSubmode::ShaderOnly => {
                    let out = apply_alpha_blend(alpha, [cs, 0, 0], c_val, [0, 0, 0], 0);
                    out[0].clamp(0, 255) as u8
                }
                DualSrcSubmode::CsIntScaled => {
                    let a_sel = alpha.a();
                    let bias = if a_sel != 0 { 127u32 } else { 0u32 };
                    let scaled = ((u32::from(cs) * u32::from(c_val) + bias) >> 7).min(255) as i32;
                    match cls.hw_blend {
                        HwBlendMode::AddOneOne => (scaled + i32::from(cd)).clamp(0, 255) as u8,
                        HwBlendMode::RevSubOneOne => (i32::from(cd) - scaled).clamp(0, 255) as u8,
                        other => panic!("unexpected hw_blend {other:?} for CsIntScaled"),
                    }
                }
                DualSrcSubmode::CsFloatScaled
                | DualSrcSubmode::CsInvScaled
                | DualSrcSubmode::CsUnscaled
                | DualSrcSubmode::ZeroSrc => {
                    // Model real 8-bit UNORM ROP quantization of both `col0` and `src1.a`!
                    let w_q = ((f32::from(c_val) * (1.0 / 128.0)).clamp(0.0, 1.0) * 255.0).round()
                        * (1.0 / 255.0);
                    let col0_u32 = match cls.submode {
                        DualSrcSubmode::CsFloatScaled => {
                            let bias = if alpha.a() == 1 { 127u32 } else { 0u32 };
                            (u32::from(cs) * u32::from(c_val) + bias) >> 7
                        }
                        DualSrcSubmode::CsInvScaled => {
                            (u32::from(cs) * u32::from(128 - c_val)) >> 7
                        }
                        DualSrcSubmode::CsUnscaled => u32::from(cs),
                        DualSrcSubmode::ZeroSrc => 0,
                        _ => unreachable!(),
                    };
                    let col0 = (col0_u32 as f32) * (1.0 / 255.0);
                    let cd_f = f32::from(cd) * (1.0 / 255.0);
                    let res = match cls.hw_blend {
                        HwBlendMode::AddOneSrc1A => col0 + cd_f * w_q,
                        HwBlendMode::AddOneInvSrc1A => col0 + cd_f * (1.0 - w_q),
                        HwBlendMode::SubOneSrc1A => col0 - cd_f * w_q,
                        HwBlendMode::RevSubOneSrc1A => cd_f * w_q - col0,
                        other => panic!("unexpected hw_blend {other:?} for dual-src"),
                    };
                    (res.clamp(0.0, 1.0) * 255.0).round() as u8
                }
            }
        }

        let mut exact_equations_checked = 0usize;
        let mut dual_src_equations_checked = 0usize;

        // Sweep all canonical `(a, b, d) ∈ {0,1,2}^3` with `c_sel = 2 (FIX)`.
        for a in 0u8..3 {
            for b in 0u8..3 {
                for d in 0u8..3 {
                    let sample_alpha = pack_alpha(a, b, 2, d, 0x40);
                    let cls = classify_alpha_blend(
                        sample_alpha,
                        true,
                        false,
                        false,
                        0,
                        0x80,
                        true,
                        BlendAccuracy::DualSrcFast,
                    );
                    if cls.needs_dst_feedback {
                        continue;
                    }

                    if cls.hw_blend.uses_dual_src() {
                        dual_src_equations_checked += 1;
                        // Exhaustive sweep over ALL `129` weights `0..=0x80` x `256x256` `(Cs, Cd)`!
                        for c_val in 0u8..=0x80 {
                            let alpha = pack_alpha(a, b, 2, d, c_val);
                            let cls_c = classify_alpha_blend(
                                alpha,
                                true,
                                false,
                                false,
                                0,
                                0x80,
                                true,
                                BlendAccuracy::DualSrcFast,
                            );
                            assert!(!cls_c.needs_dst_feedback);
                            let max_allowed = if c_val == 0 || c_val == 0x80 {
                                0u8
                            } else {
                                1u8
                            };
                            for cs in 0u16..256 {
                                let cs_u8 = cs as u8;
                                for cd in 0u16..256 {
                                    let cd_u8 = cd as u8;
                                    let sw_i = apply_alpha_blend(
                                        alpha,
                                        [cs_u8, 0, 0],
                                        c_val,
                                        [cd_u8, 0, 0],
                                        0,
                                    );
                                    let sw = apply_dither_and_colclamp(
                                        sw_i,
                                        false,
                                        DimxReg(0),
                                        true,
                                        false,
                                        0,
                                        0,
                                    )[0];
                                    let hw = eval_hw_blend_model(cls_c, alpha, cs_u8, cd_u8, c_val);
                                    let diff = sw.abs_diff(hw);
                                    assert!(
                                        diff <= max_allowed,
                                        "DualSrc blend ({a},{b},FIX={c_val:#04X},{d}) Cs={cs_u8} Cd={cd_u8}: sw={sw} hw={hw} diff={diff} > {max_allowed}"
                                    );
                                }
                            }
                        }
                    } else {
                        exact_equations_checked += 1;
                        // Exact modes (`None`, `ForceZeroRgb`, `ShaderOnly`, `AddOneOne`, `RevSubOneOne`):
                        // sweep `0..=0x80` PLUS `C ∈ {0xC0, 0xFF}` on full `256x256` `(Cs, Cd)` with 0 LSB tolerance!
                        let mut c_values: Vec<u8> = (0u8..=0x80).collect();
                        c_values.push(0xC0);
                        c_values.push(0xFF);
                        for c_val in c_values {
                            let alpha = pack_alpha(a, b, 2, d, c_val);
                            let cls_c = classify_alpha_blend(
                                alpha,
                                true,
                                false,
                                false,
                                0,
                                0xFF,
                                true,
                                BlendAccuracy::DualSrcFast,
                            );
                            assert!(
                                !cls_c.needs_dst_feedback,
                                "exact mode ({a},{b},FIX={c_val:#04X},{d}) unexpectedly fell back"
                            );
                            for cs in 0u16..256 {
                                let cs_u8 = cs as u8;
                                for cd in 0u16..256 {
                                    let cd_u8 = cd as u8;
                                    let sw_i = apply_alpha_blend(
                                        alpha,
                                        [cs_u8, 0, 0],
                                        c_val,
                                        [cd_u8, 0, 0],
                                        0,
                                    );
                                    let sw = apply_dither_and_colclamp(
                                        sw_i,
                                        false,
                                        DimxReg(0),
                                        true,
                                        false,
                                        0,
                                        0,
                                    )[0];
                                    let hw = eval_hw_blend_model(cls_c, alpha, cs_u8, cd_u8, c_val);
                                    assert_eq!(
                                        sw, hw,
                                        "Exact blend ({a},{b},FIX={c_val:#04X},{d}) Cs={cs_u8} Cd={cd_u8}: sw={sw} hw={hw}"
                                    );
                                }
                            }
                        }
                    }
                }
            }
        }

        // 27 total canonical `(a,b,d)` triples: 3 require feedback (`(1,2,1)`, `(0,1,0)`, `(1,0,1)`),
        // 8 use Dual-Source Blending, and 16 are exact 0-LSB modes (9 `a==b`, 4 `ShaderOnly`, 1 `ForceZeroRgb`, 2 `OneOne`).
        assert_eq!(dual_src_equations_checked, 8);
        assert_eq!(exact_equations_checked, 16);
    }
}

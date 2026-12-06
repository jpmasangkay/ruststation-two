//! Texture sampling (nearest, bilinear, mipmapping, trilinear), CLUT cache (`CSM1`/`CSM2`),
//! coordinate clamping, `TEXA` expansion, and `TFX` color combination (`Phase 2b Step 3a + 3c`).
//!
//! Register semantics follow `local/ps2tek/index.html` (`#gstextures`, `FETCHED`),
//! `ps2sdk` (`AFL-2.0`, commit `b04e8973`, `FETCHED`), and `Play!` (`Source/gs/GSHandler.cpp`,
//! `GSH_OpenGL.cpp`, `GSH_OpenGL_Shader.cpp`, `GSH_Vulkan.cpp`, `GSH_VulkanDrawDesktop.cpp`,
//! BSD-2-Clause, commit `1f27232772e484bfb79364b751b84f41f4c87481`, `FETCHED`).
//! Unspecified hardware edge cases are catalogued under `G-017`..`G-021` and `G-030`..`G-033`
//! in `docs/GS_GUESSES.md`.

use crate::regs::{ContextRegs, Tex0Reg, Tex1Reg, TexAReg, TexClutReg};
use crate::vram::{GsVram, PixelFormat};

/// 1 KiB hardware GS Color Look-Up Table cache (`512` x 16-bit slots) and `CBP0`/`CBP1` tags.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ClutCache {
    clut: [u16; 512],
    cbp0: u32,
    cbp1: u32,
}

impl Default for ClutCache {
    fn default() -> Self {
        Self::new()
    }
}

impl ClutCache {
    pub const fn new() -> Self {
        Self {
            clut: [0; 512],
            cbp0: 0,
            cbp1: 0,
        }
    }

    pub fn reset(&mut self) {
        self.clut.fill(0);
        self.cbp0 = 0;
        self.cbp1 = 0;
    }

    /// Hydrate the 1 KiB CLUT cache directly from a restored [`GsRegs`] + [`GsVram`] snapshot.
    ///
    /// Mid-run `.gs` headers capture `[u64; 128]` internal registers and `4 MiB` eDRAM without a
    /// separate CLUT-cache blob; subsequent draws may sample indexed textures with `TEX0.CLD == 0`
    /// (reusing the previously loaded palette) or `CLD == 4/5` (comparing `CBP` against `CBP0`/`CBP1`).
    /// This reloads indexed `TEX0` contexts from `vram` (non-active context first so the active
    /// context's palette wins if both are indexed) and restores `CBP0`/`CBP1` tags accordingly.
    pub fn hydrate_from_regs(&mut self, regs: &crate::regs::GsRegs, vram: &GsVram) {
        self.reset();
        let active_ctx = regs.effective_prim().ctxt();
        let order = [1 - active_ctx, active_ctx];
        for ctxt in order {
            let tex0 = regs.ctx[ctxt].tex0;
            let orig_cld = tex0.cld();
            let forced_raw = (tex0.0 & !(0x7u64 << 61)) | (1u64 << 61);
            self.sync_clut(Tex0Reg(forced_raw), regs.texclut, vram);
            match orig_cld {
                2 | 4 => self.cbp0 = tex0.cbp(),
                3 | 5 => self.cbp1 = tex0.cbp(),
                _ => {}
            }
        }
    }

    /// Return `true` if writing `tex0` (`CLD 0..=5`) will read CLUT data from VRAM.
    #[inline]
    pub const fn will_reload(&self, tex0: Tex0Reg) -> bool {
        let Some(tex_fmt) = PixelFormat::from_raw(tex0.psm_raw()) else {
            return false;
        };
        if !matches!(
            tex_fmt,
            PixelFormat::Psmt4
                | PixelFormat::Psmt4hl
                | PixelFormat::Psmt4hh
                | PixelFormat::Psmt8
                | PixelFormat::Psmt8h
        ) {
            return false;
        }
        if decode_clut_psm(tex0.cpsm_raw()).is_none() {
            return false;
        }
        match tex0.cld() {
            1..=3 => true,
            4 => self.cbp0 != tex0.cbp(),
            5 => self.cbp1 != tex0.cbp(),
            _ => false,
        }
    }

    /// Synchronize the internal 1 KiB CLUT cache on a `TEX0` or `TEX2` write (`CLD 0..=5`, `G-021`).
    pub fn sync_clut(&mut self, tex0: Tex0Reg, texclut: TexClutReg, vram: &GsVram) {
        if !self.process_cld(tex0) {
            return;
        }
        let Some(tex_fmt) = PixelFormat::from_raw(tex0.psm_raw()) else {
            return;
        };
        let is_idtex4 = match tex_fmt {
            PixelFormat::Psmt4 | PixelFormat::Psmt4hl | PixelFormat::Psmt4hh => true,
            PixelFormat::Psmt8 | PixelFormat::Psmt8h => false,
            _ => return,
        };
        let Some(cpsm) = decode_clut_psm(tex0.cpsm_raw()) else {
            return;
        };
        let cbp = tex0.cbp();

        if tex0.csm2() {
            let fmt16 = match cpsm {
                PixelFormat::Psmct16s => PixelFormat::Psmct16s,
                _ => PixelFormat::Psmct16,
            };
            let cbw = texclut.cbw().max(1);
            let cou_px = texclut.cou_pixels();
            let cov = texclut.cov();
            let count = if is_idtex4 { 16u32 } else { 256u32 };
            for i in 0..count {
                let raw16 = vram.read_pixel_raw(fmt16, cbp, cbw, cou_px + i, cov) as u16;
                self.clut[i as usize] = raw16;
            }
            return;
        }

        // CSM1 layout in VRAM (`bw = 1`, `8x2` for IDTEX4 and `16x16` with `0x08 <-> 0x10` swap for IDTEX8).
        let is_32bit_clut = matches!(cpsm, PixelFormat::Psmct32 | PixelFormat::Psmct24);
        if is_idtex4 {
            let csa_offset = if is_32bit_clut {
                usize::from(tex0.csa() & 0x0F) * 16
            } else {
                usize::from(tex0.csa()) * 16
            };
            for j in 0..2u32 {
                for i in 0..8u32 {
                    let slot = csa_offset + (j * 8 + i) as usize;
                    if is_32bit_clut {
                        let word = vram.read_pixel_raw(PixelFormat::Psmct32, cbp, 1, i, j);
                        self.clut[slot] = word as u16;
                        self.clut[slot + 0x100] = (word >> 16) as u16;
                    } else {
                        let half = vram.read_pixel_raw(cpsm, cbp, 1, i, j) as u16;
                        self.clut[slot] = half;
                    }
                }
            }
        } else {
            for j in 0..16u32 {
                for i in 0..16u32 {
                    let raw_idx = (j * 16 + i) as usize;
                    // Hardware 8-bit CSM1 swizzle: swap bits 3 (0x08) and 4 (0x10).
                    let swizzled =
                        (raw_idx & !0x18) | ((raw_idx & 0x08) << 1) | ((raw_idx & 0x10) >> 1);
                    if is_32bit_clut {
                        let word = vram.read_pixel_raw(PixelFormat::Psmct32, cbp, 1, i, j);
                        self.clut[swizzled] = word as u16;
                        self.clut[swizzled + 0x100] = (word >> 16) as u16;
                    } else {
                        let half = vram.read_pixel_raw(cpsm, cbp, 1, i, j) as u16;
                        self.clut[swizzled] = half;
                    }
                }
            }
        }
    }

    fn process_cld(&mut self, tex0: Tex0Reg) -> bool {
        match tex0.cld() {
            0 => false,
            1 => true,
            2 => {
                self.cbp0 = tex0.cbp();
                true
            }
            3 => {
                self.cbp1 = tex0.cbp();
                true
            }
            4 => {
                if self.cbp0 == tex0.cbp() {
                    false
                } else {
                    self.cbp0 = tex0.cbp();
                    true
                }
            }
            5 => {
                if self.cbp1 == tex0.cbp() {
                    false
                } else {
                    self.cbp1 = tex0.cbp();
                    true
                }
            }
            _ => false,
        }
    }

    /// Resolve a palette index (`0..15` or `0..255`) from the cached 1 KiB CLUT (`RGBA`).
    pub fn lookup(&self, tex0: Tex0Reg, texa: TexAReg, is_idtex4: bool, index: u8) -> [u8; 4] {
        let Some(cpsm) = decode_clut_psm(tex0.cpsm_raw()) else {
            return [0, 0, 0, 0x80];
        };
        if !tex0.csm2() && matches!(cpsm, PixelFormat::Psmct32 | PixelFormat::Psmct24) {
            let slot = if is_idtex4 {
                usize::from(tex0.csa() & 0x0F) * 16 + usize::from(index & 0x0F)
            } else {
                (usize::from(tex0.csa() & 0x0F) * 16 + usize::from(index)) & 0xFF
            };
            let word = u32::from(self.clut[slot]) | (u32::from(self.clut[slot + 0x100]) << 16);
            if matches!(cpsm, PixelFormat::Psmct24) {
                expand_rgb24_with_texa(word, texa)
            } else {
                unpack_rgba32(word)
            }
        } else {
            let slot = if tex0.csm2() {
                if is_idtex4 {
                    usize::from(index & 0x0F)
                } else {
                    usize::from(index)
                }
            } else if is_idtex4 {
                (usize::from(tex0.csa()) * 16 + usize::from(index & 0x0F)) & 0x1FF
            } else {
                (usize::from(tex0.csa()) * 16 + usize::from(index)) & 0xFF
            };
            expand_rgb5551_with_texa(self.clut[slot], texa)
        }
    }
}

#[inline]
const fn decode_clut_psm(raw: u8) -> Option<PixelFormat> {
    match raw & 0xF {
        0x0 => Some(PixelFormat::Psmct32),
        0x1 => Some(PixelFormat::Psmct24),
        0x2 => Some(PixelFormat::Psmct16),
        0xA => Some(PixelFormat::Psmct16s),
        _ => None,
    }
}

#[inline]
const fn unpack_rgba32(word: u32) -> [u8; 4] {
    [
        word as u8,
        (word >> 8) as u8,
        (word >> 16) as u8,
        (word >> 24) as u8,
    ]
}

/// Expand 24-bit RGB texel with `TEXA.TA0` and `TEXA.AEM` black-transparency check.
#[inline]
pub const fn expand_rgb24_with_texa(word: u32, texa: TexAReg) -> [u8; 4] {
    let r = word as u8;
    let g = (word >> 8) as u8;
    let b = (word >> 16) as u8;
    let a = if texa.aem() && r == 0 && g == 0 && b == 0 {
        0
    } else {
        texa.ta0()
    };
    [r, g, b, a]
}

/// Expand 16-bit `RGB5551` texel into 8-bit channels with `TEXA.TA0`/`TA1` and `TEXA.AEM`.
#[inline]
pub const fn expand_rgb5551_with_texa(pix16: u16, texa: TexAReg) -> [u8; 4] {
    let r = ((pix16 & 0x1F) << 3) as u8;
    let g = (((pix16 >> 5) & 0x1F) << 3) as u8;
    let b = (((pix16 >> 10) & 0x1F) << 3) as u8;
    let a = if texa.aem() && r == 0 && g == 0 && b == 0 {
        0
    } else if (pix16 >> 15) != 0 {
        texa.ta1()
    } else {
        texa.ta0()
    };
    [r, g, b, a]
}

/// Replace non-finite or zero perspective `Q` with `1.0` (`G-018`).
#[inline]
pub fn sanitize_q(q: f64) -> f64 {
    if q == 0.0 || !q.is_finite() {
        1.0
    } else {
        q
    }
}

/// Apply `CLAMP.WMS`/`WMT` (`0=Repeat`, `1=Clamp`, `2=RegionClamp`, `3=RegionRepeat`, `G-021`).
#[inline]
pub const fn apply_clamp_coord(
    coord: i32,
    tex_size: u32,
    mode: u8,
    min_val: u16,
    max_val: u16,
) -> u32 {
    let mask = (tex_size as i32) - 1;
    let wrapped = match mode & 0x3 {
        0 => coord & mask,
        1 => {
            if coord < 0 {
                0
            } else if coord > mask {
                mask
            } else {
                coord
            }
        }
        2 => {
            let lo = min_val as i32;
            let hi = max_val as i32;
            let floor_lo = if coord > lo { coord } else { lo };
            let clamped = if hi < floor_lo { hi } else { floor_lo };
            clamped & mask
        }
        _ => ((coord & (min_val as i32)) | (max_val as i32)) & mask,
    };
    wrapped as u32
}

/// Per-fragment texture sampling coordinates (`PRIM.FST = 1` `UV` or `PRIM.FST = 0` `ST/Q`).
#[derive(Copy, Clone, Debug, PartialEq)]
pub enum TexSampleCoord {
    /// Non-perspective `12.4` fixed-point texel coordinates in level-0 units (`1/16` texel).
    Uv { u_fp: i32, v_fp: i32 },
    /// Perspective-divided normalized `(S/Q, T/Q)` and `Q` for `TEX1.LCM = 0` formula `LOD`.
    Stq { u_norm: f64, v_norm: f64, q: f64 },
}

impl TexSampleCoord {
    /// Return the `Q` value driving `TEX1.LCM == 0` formula `LOD` (`1.0` for `UV` per `G-031`).
    #[inline]
    pub const fn q_for_lod(self) -> f64 {
        match self {
            Self::Uv { .. } => 1.0,
            Self::Stq { q, .. } => q,
        }
    }
}

/// Resolved VRAM address, buffer width, and shifted dimensions for one mipmap level (`0..=6`).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct MipLevelInfo {
    pub level: u8,
    pub tbp: u32,
    pub tbw: u32,
    pub width: u32,
    pub height: u32,
}

/// Resolve `(tbp, tbw, width, height)` for mip level `0..=6` (`TEX0`, `MIPTBP1`, `MIPTBP2`).
#[inline]
pub const fn mip_level_info(ctx: &ContextRegs, level: u8) -> MipLevelInfo {
    let lvl = if level > 6 { 6 } else { level };
    let tex0 = ctx.tex0;
    let (tbp, tbw) = match lvl {
        0 => (tex0.tbp0(), tex0.tbw()),
        1 => (ctx.miptbp1.tbp(0), ctx.miptbp1.tbw(0)),
        2 => (ctx.miptbp1.tbp(1), ctx.miptbp1.tbw(1)),
        3 => (ctx.miptbp1.tbp(2), ctx.miptbp1.tbw(2)),
        4 => (ctx.miptbp2.tbp(0), ctx.miptbp2.tbw(0)),
        5 => (ctx.miptbp2.tbp(1), ctx.miptbp2.tbw(1)),
        _ => (ctx.miptbp2.tbp(2), ctx.miptbp2.tbw(2)),
    };
    let raw_w = tex0.width() >> lvl;
    let raw_h = tex0.height() >> lvl;
    let width = if raw_w == 0 { 1 } else { raw_w };
    let height = if raw_h == 0 { 1 } else { raw_h };
    MipLevelInfo {
        level: lvl,
        tbp,
        tbw,
        width,
        height,
    }
}

/// Evaluate GS texture Level-of-Detail (`TEX1.LCM`, `L`, `K`; `ps2tek` `#gstextures`, `FETCHED`).
///
/// - `LCM = 1`: `LOD = K` (signed `7.4` fixed-point `k_raw / 16.0`).
/// - `LCM = 0`: `LOD = (log2(1 / |Q|) * 2^L) + K` (`Q == 0` or non-finite sanitized to `1.0`).
#[inline]
pub fn compute_lod(tex1: Tex1Reg, q: f64) -> f64 {
    let k = f64::from(tex1.k_raw()) / 16.0;
    if tex1.lcm() != 0 {
        k
    } else {
        let q_abs = sanitize_q(q).abs();
        let inv_q = 1.0 / q_abs;
        let log_term = if inv_q.is_finite() {
            inv_q.log2()
        } else {
            -q_abs.log2()
        };
        let scale = f64::from(1u32 << tex1.l());
        log_term * scale + k
    }
}

/// Blend 4 bilinear RGBA taps with 4-bit sub-texel weights `uf, vf in 0..=15` (`>> 8` floor, `G-030`).
#[inline]
pub const fn bilinear_blend_4bit(
    c00: [u8; 4],
    c10: [u8; 4],
    c01: [u8; 4],
    c11: [u8; 4],
    uf: u32,
    vf: u32,
) -> [u8; 4] {
    let u1 = uf & 0xF;
    let u0 = 16 - u1;
    let v1 = vf & 0xF;
    let v0 = 16 - v1;
    let w00 = u0 * v0;
    let w10 = u1 * v0;
    let w01 = u0 * v1;
    let w11 = u1 * v1;
    let mut out = [0u8; 4];
    let mut ch = 0usize;
    while ch < 4 {
        let acc = w00 * (c00[ch] as u32)
            + w10 * (c10[ch] as u32)
            + w01 * (c01[ch] as u32)
            + w11 * (c11[ch] as u32);
        out[ch] = (acc >> 8) as u8;
        ch += 1;
    }
    out
}

/// Linearly blend two adjacent mipmap RGBA samples with 4-bit fractional `LOD` weight `lf in 0..=15` (`>> 4`, `G-032`).
#[inline]
pub const fn trilinear_blend_4bit(c0: [u8; 4], c1: [u8; 4], lf: u32) -> [u8; 4] {
    let w1 = lf & 0xF;
    let w0 = 16 - w1;
    let mut out = [0u8; 4];
    let mut ch = 0usize;
    while ch < 4 {
        out[ch] = ((w0 * (c0[ch] as u32) + w1 * (c1[ch] as u32)) >> 4) as u8;
        ch += 1;
    }
    out
}

#[inline]
fn to_fp4_clamped(tex_coord: f64) -> i32 {
    if !tex_coord.is_finite() {
        return 0;
    }
    // Keep a +/-16 margin inside `i32` so `-8` bilinear shift and `+1` tap cannot overflow.
    const MIN_FP: f64 = (i32::MIN + 16) as f64;
    const MAX_FP: f64 = (i32::MAX - 16) as f64;
    (tex_coord * 16.0).floor().clamp(MIN_FP, MAX_FP) as i32
}

fn fetch_clamped_level_texel(
    vram: &GsVram,
    clut: &ClutCache,
    ctx: &ContextRegs,
    texa: TexAReg,
    mip: MipLevelInfo,
    iu: i32,
    iv: i32,
) -> [u8; 4] {
    let tex0 = ctx.tex0;
    let clamp = ctx.clamp;
    let shift = u32::from(mip.level);
    let u = apply_clamp_coord(
        iu,
        mip.width,
        clamp.wms(),
        clamp.minu() >> shift,
        clamp.maxu() >> shift,
    );
    let v = apply_clamp_coord(
        iv,
        mip.height,
        clamp.wmt(),
        clamp.minv() >> shift,
        clamp.maxv() >> shift,
    );
    let Some(tex_fmt) = PixelFormat::from_raw(tex0.psm_raw()) else {
        return [0, 0, 0, 0x80];
    };
    let raw = vram.read_pixel_raw(tex_fmt, mip.tbp, mip.tbw, u, v);

    match tex_fmt {
        PixelFormat::Psmct32 | PixelFormat::Psmz32 => unpack_rgba32(raw),
        PixelFormat::Psmct24 | PixelFormat::Psmz24 => expand_rgb24_with_texa(raw, texa),
        PixelFormat::Psmct16
        | PixelFormat::Psmct16s
        | PixelFormat::Psmz16
        | PixelFormat::Psmz16s => expand_rgb5551_with_texa(raw as u16, texa),
        PixelFormat::Psmt8 | PixelFormat::Psmt8h => clut.lookup(tex0, texa, false, raw as u8),
        PixelFormat::Psmt4 | PixelFormat::Psmt4hl | PixelFormat::Psmt4hh => {
            clut.lookup(tex0, texa, true, raw as u8)
        }
    }
}

/// Sample one nearest texel `[r, g, b, a]` at level-0 integer texel `(iu, iv)` after `CLAMP`.
pub fn sample_nearest_texel(
    vram: &GsVram,
    clut: &ClutCache,
    ctx: &ContextRegs,
    texa: TexAReg,
    iu: i32,
    iv: i32,
) -> [u8; 4] {
    fetch_clamped_level_texel(vram, clut, ctx, texa, mip_level_info(ctx, 0), iu, iv)
}

/// Sample one mip level (`0..=6`) with nearest filtering.
pub fn sample_level_nearest(
    vram: &GsVram,
    clut: &ClutCache,
    ctx: &ContextRegs,
    texa: TexAReg,
    coord: TexSampleCoord,
    level: u8,
) -> [u8; 4] {
    let mip = mip_level_info(ctx, level);
    let (iu, iv) = match coord {
        TexSampleCoord::Uv { u_fp, v_fp } => {
            let u_shift = u32::from(mip.level).min(ctx.tex0.tw_log2());
            let v_shift = u32::from(mip.level).min(ctx.tex0.th_log2());
            (
                (u_fp >> u_shift).div_euclid(16),
                (v_fp >> v_shift).div_euclid(16),
            )
        }
        TexSampleCoord::Stq { u_norm, v_norm, .. } => (
            (u_norm * f64::from(mip.width)).floor() as i32,
            (v_norm * f64::from(mip.height)).floor() as i32,
        ),
    };
    fetch_clamped_level_texel(vram, clut, ctx, texa, mip, iu, iv)
}

/// Sample one mip level (`0..=6`) with GS `0.5`-shifted 4-tap bilinear filtering (`G-030`).
///
/// Applies `CLAMP_1/2` and resolves CLUT RGBA (`PSMT8`/`4`/`8H`/`4HL`/`4HH`) independently for
/// each of the 4 taps before blending RGBA (`Play! GSH_OpenGL_Shader.cpp` / `GSH_VulkanDrawDesktop.cpp`, `FETCHED`).
pub fn sample_level_bilinear(
    vram: &GsVram,
    clut: &ClutCache,
    ctx: &ContextRegs,
    texa: TexAReg,
    coord: TexSampleCoord,
    level: u8,
) -> [u8; 4] {
    let mip = mip_level_info(ctx, level);
    let (u_fp_l, v_fp_l) = match coord {
        TexSampleCoord::Uv { u_fp, v_fp } => {
            let u_shift = u32::from(mip.level).min(ctx.tex0.tw_log2());
            let v_shift = u32::from(mip.level).min(ctx.tex0.th_log2());
            (u_fp >> u_shift, v_fp >> v_shift)
        }
        TexSampleCoord::Stq { u_norm, v_norm, .. } => (
            to_fp4_clamped(u_norm * f64::from(mip.width)),
            to_fp4_clamped(v_norm * f64::from(mip.height)),
        ),
    };

    let u_sh = u_fp_l.saturating_sub(8);
    let v_sh = v_fp_l.saturating_sub(8);
    let u0 = u_sh.div_euclid(16);
    let v0 = v_sh.div_euclid(16);
    let u1 = u0.saturating_add(1);
    let v1 = v0.saturating_add(1);
    let uf = u_sh.rem_euclid(16) as u32;
    let vf = v_sh.rem_euclid(16) as u32;

    let c00 = fetch_clamped_level_texel(vram, clut, ctx, texa, mip, u0, v0);
    let c10 = fetch_clamped_level_texel(vram, clut, ctx, texa, mip, u1, v0);
    let c01 = fetch_clamped_level_texel(vram, clut, ctx, texa, mip, u0, v1);
    let c11 = fetch_clamped_level_texel(vram, clut, ctx, texa, mip, u1, v1);
    bilinear_blend_4bit(c00, c10, c01, c11, uf, vf)
}

/// Sample texture according to `TEX1_1/2` (`LCM`, `MXL`, `MMAG`, `MMIN`, `L`, `K`) and `MIPTBP1/2`.
///
/// Uses `MMAG` when `LOD <= 0.0` and `MMIN` when `LOD > 0.0` (Option B, adopted from Probe `24` vs
/// PCSX2 `v2.8.2` with `[✓] Mipmapping` enabled; hardware unconfirmed, `G-031`).
pub fn sample_texture(
    vram: &GsVram,
    clut: &ClutCache,
    ctx: &ContextRegs,
    texa: TexAReg,
    coord: TexSampleCoord,
) -> [u8; 4] {
    let tex1 = ctx.tex1;
    let mmag = tex1.mmag();
    let mmin = tex1.mmin();

    // Fast path: nearest-only (both MMAG and MMIN are NEAREST) skips `log2` and matches Step 3a bit-for-bit.
    if mmag == 0 && mmin == 0 {
        return sample_level_nearest(vram, clut, ctx, texa, coord, 0);
    }

    let lod = compute_lod(tex1, coord.q_for_lod());
    if lod <= 0.0 {
        return if mmag != 0 {
            sample_level_bilinear(vram, clut, ctx, texa, coord, 0)
        } else {
            sample_level_nearest(vram, clut, ctx, texa, coord, 0)
        };
    }

    let mxl = tex1.mxl().min(6);
    let lod_clamped = lod.clamp(0.0, f64::from(mxl));
    match mmin {
        0 => sample_level_nearest(vram, clut, ctx, texa, coord, 0),
        1 => sample_level_bilinear(vram, clut, ctx, texa, coord, 0),
        2 => {
            // NEAREST_MIPMAP_NEAREST (`floor(lod_clamped)` per `Play!`, `G-032`).
            let lvl = (lod_clamped.floor() as u8).min(mxl);
            sample_level_nearest(vram, clut, ctx, texa, coord, lvl)
        }
        3 => {
            // NEAREST_MIPMAP_LINEAR (4-bit fractional LOD blend, `G-032`).
            let lod_fp = (lod_clamped * 16.0).floor() as u32;
            let l0 = ((lod_fp >> 4) as u8).min(mxl);
            let l1 = l0.saturating_add(1).min(mxl);
            let lf = lod_fp & 0xF;
            let c0 = sample_level_nearest(vram, clut, ctx, texa, coord, l0);
            if l0 == l1 || lf == 0 {
                c0
            } else {
                let c1 = sample_level_nearest(vram, clut, ctx, texa, coord, l1);
                trilinear_blend_4bit(c0, c1, lf)
            }
        }
        4 => {
            // LINEAR_MIPMAP_NEAREST (`floor(lod_clamped)` per `Play!`, `G-032`).
            let lvl = (lod_clamped.floor() as u8).min(mxl);
            sample_level_bilinear(vram, clut, ctx, texa, coord, lvl)
        }
        5 => {
            // LINEAR_MIPMAP_LINEAR (trilinear, `G-032`).
            let lod_fp = (lod_clamped * 16.0).floor() as u32;
            let l0 = ((lod_fp >> 4) as u8).min(mxl);
            let l1 = l0.saturating_add(1).min(mxl);
            let lf = lod_fp & 0xF;
            let c0 = sample_level_bilinear(vram, clut, ctx, texa, coord, l0);
            if l0 == l1 || lf == 0 {
                c0
            } else {
                let c1 = sample_level_bilinear(vram, clut, ctx, texa, coord, l1);
                trilinear_blend_4bit(c0, c1, lf)
            }
        }
        _ => sample_level_nearest(vram, clut, ctx, texa, coord, 0),
    }
}

/// Combine vertex `[r, g, b, a]` and texel `[r, g, b, a]` via `TEX0.TFX` and `TEX0.TCC` (`ps2tek`, `G-020`).
#[inline]
pub const fn apply_tfx(tex0: Tex0Reg, vert: [u8; 4], texel: [u8; 4]) -> u32 {
    #[inline]
    const fn mod_ch(v: u8, t: u8) -> u16 {
        ((v as u16) * (t as u16)) >> 7
    }
    #[inline]
    const fn clamp_u8(val: u16) -> u8 {
        if val > 255 {
            255
        } else {
            val as u8
        }
    }

    let [vr, vg, vb, va] = vert;
    let [tr, tg, tb, ta] = texel;
    let tcc = tex0.tcc();

    let (r, g, b, a) = match tex0.tfx() & 0x3 {
        0 => {
            // Modulate
            let r = clamp_u8(mod_ch(vr, tr));
            let g = clamp_u8(mod_ch(vg, tg));
            let b = clamp_u8(mod_ch(vb, tb));
            let a = if tcc { clamp_u8(mod_ch(va, ta)) } else { va };
            (r, g, b, a)
        }
        1 => {
            // Decal
            let a = if tcc { ta } else { va };
            (tr, tg, tb, a)
        }
        2 => {
            // Highlight
            let r = clamp_u8(mod_ch(vr, tr) + (va as u16));
            let g = clamp_u8(mod_ch(vg, tg) + (va as u16));
            let b = clamp_u8(mod_ch(vb, tb) + (va as u16));
            let a = if tcc {
                clamp_u8((ta as u16) + (va as u16))
            } else {
                va
            };
            (r, g, b, a)
        }
        _ => {
            // Highlight2
            let r = clamp_u8(mod_ch(vr, tr) + (va as u16));
            let g = clamp_u8(mod_ch(vg, tg) + (va as u16));
            let b = clamp_u8(mod_ch(vb, tb) + (va as u16));
            let a = if tcc { ta } else { va };
            (r, g, b, a)
        }
    };

    (r as u32) | ((g as u32) << 8) | ((b as u32) << 16) | ((a as u32) << 24)
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Tex0Spec {
        tbp0: u64,
        tbw: u64,
        psm: u64,
        tw: u64,
        th: u64,
        tcc: bool,
        tfx: u64,
        cbp: u64,
        cpsm: u64,
        csm2: bool,
        csa: u64,
        cld: u64,
    }

    fn make_tex0(s: Tex0Spec) -> Tex0Reg {
        Tex0Reg(
            s.tbp0
                | (s.tbw << 14)
                | (s.psm << 20)
                | (s.tw << 26)
                | (s.th << 30)
                | (u64::from(s.tcc) << 34)
                | (s.tfx << 35)
                | (s.cbp << 37)
                | (s.cpsm << 51)
                | (u64::from(s.csm2) << 55)
                | (s.csa << 56)
                | (s.cld << 61),
        )
    }

    #[test]
    fn all_four_clamp_modes_map_coordinates_independently() {
        // REPEAT (0) on width 16
        assert_eq!(apply_clamp_coord(-1, 16, 0, 0, 0), 15);
        assert_eq!(apply_clamp_coord(18, 16, 0, 0, 0), 2);
        // CLAMP (1) on width 16
        assert_eq!(apply_clamp_coord(-5, 16, 1, 0, 0), 0);
        assert_eq!(apply_clamp_coord(25, 16, 1, 0, 0), 15);
        // REGION_CLAMP (2) [3..=9] on width 16
        assert_eq!(apply_clamp_coord(0, 16, 2, 3, 9), 3);
        assert_eq!(apply_clamp_coord(6, 16, 2, 3, 9), 6);
        assert_eq!(apply_clamp_coord(14, 16, 2, 3, 9), 9);
        // REGION_REPEAT (3): UMSK=0b0011 (3), UFIX=0b1100 (12) -> atlas range [12..=15] inside 16
        assert_eq!(apply_clamp_coord(0, 16, 3, 3, 12), 12);
        assert_eq!(apply_clamp_coord(5, 16, 3, 3, 12), 13);
        assert_eq!(apply_clamp_coord(7, 16, 3, 3, 12), 15);
    }

    #[test]
    fn texa_ta0_ta1_and_aem_expand_16_and_24bit_texels() {
        let texa = TexAReg(0x40 | (1 << 15) | (0xC0u64 << 32)); // TA0=0x40, AEM=1, TA1=0xC0
                                                                // PSMCT24: non-black gets TA0; exact RGB=(0,0,0) becomes alpha 0 due to AEM
        assert_eq!(
            expand_rgb24_with_texa(0xFF10_2030, texa),
            [0x30, 0x20, 0x10, 0x40]
        );
        assert_eq!(expand_rgb24_with_texa(0xFF00_0000, texa), [0, 0, 0, 0]);
        // PSMCT16: bit15=0 -> TA0, bit15=1 -> TA1, black -> 0 when AEM=1
        assert_eq!(expand_rgb5551_with_texa(0x001F, texa), [0xF8, 0, 0, 0x40]);
        assert_eq!(expand_rgb5551_with_texa(0x801F, texa), [0xF8, 0, 0, 0xC0]);
        assert_eq!(expand_rgb5551_with_texa(0x8000, texa), [0, 0, 0, 0]);
    }

    #[test]
    fn csm1_8bit_swaps_bits_0x08_and_0x10_and_cld_0_to_5_control_cache() {
        let mut vram = GsVram::new();
        let mut cache = ClutCache::new();
        // Store distinct palette colors in CBP=100 (PSMCT32) at (x,y) = (8,0) (raw 0x08 -> logical 0x10)
        // and (x,y) = (0,1) (raw 0x10 -> logical 0x08), plus entry (0,0).
        vram.write_pixel_raw(PixelFormat::Psmct32, 100, 1, 8, 0, 0x80AA_BBCC);
        vram.write_pixel_raw(PixelFormat::Psmct32, 100, 1, 0, 1, 0x8011_2233);

        let tex0_load_cbp0 = make_tex0(Tex0Spec {
            tbp0: 0,
            tbw: 1,
            psm: 0x13,
            tw: 4,
            th: 4,
            tcc: true,
            tfx: 0,
            cbp: 100,
            cpsm: 0,
            csm2: false,
            csa: 0,
            cld: 2,
        }); // CLD=2 -> reload & CBP0=100
        cache.sync_clut(tex0_load_cbp0, TexClutReg(0), &vram);
        assert_eq!(
            cache.lookup(tex0_load_cbp0, TexAReg(0), false, 0x10),
            [0xCC, 0xBB, 0xAA, 0x80]
        );
        assert_eq!(
            cache.lookup(tex0_load_cbp0, TexAReg(0), false, 0x08),
            [0x33, 0x22, 0x11, 0x80]
        );

        // Mutate VRAM at CBP=100, then verify CLD=0 and CLD=4 (CBP==CBP0) DO NOT reload stale VRAM!
        vram.write_pixel_raw(PixelFormat::Psmct32, 100, 1, 0, 1, 0x8099_8877);
        let tex0_cld0 = make_tex0(Tex0Spec {
            tbp0: 0,
            tbw: 1,
            psm: 0x13,
            tw: 4,
            th: 4,
            tcc: true,
            tfx: 0,
            cbp: 100,
            cpsm: 0,
            csm2: false,
            csa: 0,
            cld: 0,
        });
        cache.sync_clut(tex0_cld0, TexClutReg(0), &vram);
        assert_eq!(
            cache.lookup(tex0_cld0, TexAReg(0), false, 0x08),
            [0x33, 0x22, 0x11, 0x80]
        );
        let tex0_cld4_same = make_tex0(Tex0Spec {
            tbp0: 0,
            tbw: 1,
            psm: 0x13,
            tw: 4,
            th: 4,
            tcc: true,
            tfx: 0,
            cbp: 100,
            cpsm: 0,
            csm2: false,
            csa: 0,
            cld: 4,
        });
        cache.sync_clut(tex0_cld4_same, TexClutReg(0), &vram);
        assert_eq!(
            cache.lookup(tex0_cld4_same, TexAReg(0), false, 0x08),
            [0x33, 0x22, 0x11, 0x80]
        );

        // CLD=3 sets CBP1=108; CLD=5 skips reload on CBP1=108; CLD=5 on CBP=100 reloads!
        vram.write_pixel_raw(PixelFormat::Psmct32, 108, 1, 0, 1, 0x8044_5566);
        let tex0_cld3 = make_tex0(Tex0Spec {
            tbp0: 0,
            tbw: 1,
            psm: 0x13,
            tw: 4,
            th: 4,
            tcc: true,
            tfx: 0,
            cbp: 108,
            cpsm: 0,
            csm2: false,
            csa: 0,
            cld: 3,
        });
        cache.sync_clut(tex0_cld3, TexClutReg(0), &vram);
        assert_eq!(
            cache.lookup(tex0_cld3, TexAReg(0), false, 0x08),
            [0x66, 0x55, 0x44, 0x80]
        );

        vram.write_pixel_raw(PixelFormat::Psmct32, 108, 1, 0, 1, 0x8001_0203);
        let tex0_cld5_same = make_tex0(Tex0Spec {
            tbp0: 0,
            tbw: 1,
            psm: 0x13,
            tw: 4,
            th: 4,
            tcc: true,
            tfx: 0,
            cbp: 108,
            cpsm: 0,
            csm2: false,
            csa: 0,
            cld: 5,
        });
        cache.sync_clut(tex0_cld5_same, TexClutReg(0), &vram);
        assert_eq!(
            cache.lookup(tex0_cld5_same, TexAReg(0), false, 0x08),
            [0x66, 0x55, 0x44, 0x80]
        );

        let tex0_cld5_new = make_tex0(Tex0Spec {
            tbp0: 0,
            tbw: 1,
            psm: 0x13,
            tw: 4,
            th: 4,
            tcc: true,
            tfx: 0,
            cbp: 100,
            cpsm: 0,
            csm2: false,
            csa: 0,
            cld: 5,
        });
        cache.sync_clut(tex0_cld5_new, TexClutReg(0), &vram);
        assert_eq!(
            cache.lookup(tex0_cld5_new, TexAReg(0), false, 0x08),
            [0x77, 0x88, 0x99, 0x80]
        );
    }

    #[test]
    fn csm2_texclut_and_psmt4hl_hh_upper_nibble_lookup() {
        let mut vram = GsVram::new();
        let mut cache = ClutCache::new();
        // CSM2 linear CLUT in PSMCT16 at CBP=96, TEXCLUT CBW=1, COU=1 (16 px), COV=3.
        let texclut = TexClutReg(1 | (1 << 6) | (3 << 12));
        // Put green (R=0,G=31,B=0,A=0 -> 0x03E0) at offset +1 (`x=17, y=3`) and magenta at offset +2 (`x=18, y=3`).
        vram.write_pixel_raw(PixelFormat::Psmct16, 96, 1, 17, 3, 0x03E0);
        vram.write_pixel_raw(PixelFormat::Psmct16, 96, 1, 18, 3, 0x8000 | 31 | (31 << 10));
        // Store shared PSMCT32 texel word at TBP0=32: low24=0x112233, nibble4HL=1, nibble4HH=2.
        vram.write_pixel_raw(PixelFormat::Psmct32, 32, 1, 0, 0, 0x2111_2233);

        let tex4hl = make_tex0(Tex0Spec {
            tbp0: 32,
            tbw: 1,
            psm: 0x24,
            tw: 3,
            th: 3,
            tcc: true,
            tfx: 1,
            cbp: 96,
            cpsm: 0x02,
            csm2: true,
            csa: 0,
            cld: 1,
        });
        let tex4hh = make_tex0(Tex0Spec {
            tbp0: 32,
            tbw: 1,
            psm: 0x2C,
            tw: 3,
            th: 3,
            tcc: true,
            tfx: 1,
            cbp: 96,
            cpsm: 0x02,
            csm2: true,
            csa: 0,
            cld: 1,
        });
        cache.sync_clut(tex4hl, texclut, &vram);
        let texa = TexAReg(0x40 | (0xFFu64 << 32));
        let ctx_hl = ContextRegs {
            tex0: tex4hl,
            ..ContextRegs::default()
        };
        let ctx_hh = ContextRegs {
            tex0: tex4hh,
            ..ContextRegs::default()
        };
        assert_eq!(
            sample_nearest_texel(&vram, &cache, &ctx_hl, texa, 0, 0),
            [0x00, 0xF8, 0x00, 0x40]
        );
        assert_eq!(
            sample_nearest_texel(&vram, &cache, &ctx_hh, texa, 0, 0),
            [0xF8, 0x00, 0xF8, 0xFF]
        );
    }

    #[test]
    fn tfx_all_modes_with_tcc_0_and_1() {
        let v = [128, 64, 192, 96];
        let t = [100, 80, 40, 60];
        let t0 = |tcc, tfx| {
            make_tex0(Tex0Spec {
                tbp0: 0,
                tbw: 1,
                psm: 0,
                tw: 4,
                th: 4,
                tcc,
                tfx,
                cbp: 0,
                cpsm: 0,
                csm2: false,
                csa: 0,
                cld: 0,
            })
        };

        // Modulate (0): (128*100)>>7=100, (64*80)>>7=40, (192*40)>>7=60; A: 96 vs (96*60)>>7=45
        assert_eq!(apply_tfx(t0(false, 0), v, t), 0x603C_2864);
        assert_eq!(apply_tfx(t0(true, 0), v, t), 0x2D3C_2864);
        // Decal (1): RGB=texel, A: 96 vs 60
        assert_eq!(apply_tfx(t0(false, 1), v, t), 0x6028_5064);
        assert_eq!(apply_tfx(t0(true, 1), v, t), 0x3C28_5064);
        // Highlight (2): RGB=(100+96, 40+96, 60+96)=(196,136,156)=0xC4,0x88,0x9C; A: 96 vs 60+96=156
        assert_eq!(apply_tfx(t0(false, 2), v, t), 0x609C_88C4);
        assert_eq!(apply_tfx(t0(true, 2), v, t), 0x9C9C_88C4);
        // Highlight2 (3): same RGB as Highlight; A: 96 vs 60
        assert_eq!(apply_tfx(t0(false, 3), v, t), 0x609C_88C4);
        assert_eq!(apply_tfx(t0(true, 3), v, t), 0x3C9C_88C4);
    }

    fn make_tex1(
        lcm: u64,
        mxl: u64,
        mmag: u64,
        mmin: u64,
        mtba: bool,
        l: u64,
        k_raw: i16,
    ) -> Tex1Reg {
        let k12 = u64::from((k_raw as u16) & 0x0FFF);
        Tex1Reg(
            (lcm & 1)
                | ((mxl & 7) << 2)
                | ((mmag & 1) << 5)
                | ((mmin & 7) << 6)
                | (u64::from(mtba) << 9)
                | ((l & 3) << 19)
                | (k12 << 32),
        )
    }

    fn make_miptbp(
        tbp0: u64,
        tbw0: u64,
        tbp1: u64,
        tbw1: u64,
        tbp2: u64,
        tbw2: u64,
    ) -> crate::regs::MipTbpReg {
        let e0 = (tbp0 & 0x3FFF) | ((tbw0 & 0x3F) << 14);
        let e1 = (tbp1 & 0x3FFF) | ((tbw1 & 0x3F) << 14);
        let e2 = (tbp2 & 0x3FFF) | ((tbw2 & 0x3F) << 14);
        crate::regs::MipTbpReg(e0 | (e1 << 20) | (e2 << 40))
    }

    #[test]
    fn bilinear_4bit_weights_and_clamp_boundaries_repeat_clamp_region() {
        let mut vram = GsVram::new();
        let clut = ClutCache::new();
        // 4x4 PSMCT32 at TBP0=32, TBW=1.
        let row0 = [0x8000_0000u32, 0x8000_00F0, 0x8000_F000, 0x80F0_0000];
        let row1 = [0x0000_0000u32, 0xFF00_F0F0, 0x80F0_F000, 0x80F0_00F0];
        for x in 0..4u32 {
            vram.write_pixel_raw(PixelFormat::Psmct32, 32, 1, x, 0, row0[x as usize]);
            vram.write_pixel_raw(PixelFormat::Psmct32, 32, 1, x, 1, row1[x as usize]);
        }

        let tex0 = make_tex0(Tex0Spec {
            tbp0: 32,
            tbw: 1,
            psm: 0,
            tw: 2,
            th: 2,
            tcc: true,
            tfx: 1,
            cbp: 0,
            cpsm: 0,
            csm2: false,
            csa: 0,
            cld: 0,
        });
        let texa = TexAReg(0);

        // CLAMP (WMS=1, WMT=1)
        let ctx_clamp = ContextRegs {
            tex0,
            clamp: crate::regs::ClampReg(0x05),
            ..ContextRegs::default()
        };
        // Exact texel center u=0.5, v=0.5 (`u_fp=8, v_fp=8`) -> uf=0, vf=0 -> pure (0,0).
        assert_eq!(
            sample_level_bilinear(
                &vram,
                &clut,
                &ctx_clamp,
                texa,
                TexSampleCoord::Uv { u_fp: 8, v_fp: 8 },
                0
            ),
            [0, 0, 0, 0x80]
        );
        // Boundary midpoint u=1.0, v=0.5 (`u_fp=16, v_fp=8`) -> 50/50 of (0,0) and (1,0).
        assert_eq!(
            sample_level_bilinear(
                &vram,
                &clut,
                &ctx_clamp,
                texa,
                TexSampleCoord::Uv { u_fp: 16, v_fp: 8 },
                0
            ),
            [120, 0, 0, 0x80]
        );
        // ST/Q equivalent at u_norm=0.25 (u=1.0), v_norm=0.125 (v=0.5) matches UV bit-for-bit.
        assert_eq!(
            sample_level_bilinear(
                &vram,
                &clut,
                &ctx_clamp,
                texa,
                TexSampleCoord::Stq {
                    u_norm: 0.25,
                    v_norm: 0.125,
                    q: 1.0
                },
                0
            ),
            [120, 0, 0, 0x80]
        );
        // Asymmetric 2D 4-bit weights u=0.75 (uf=4), v=1.25 (vf=12): w00=48, w10=16, w01=144, w11=48.
        assert_eq!(
            sample_level_bilinear(
                &vram,
                &clut,
                &ctx_clamp,
                texa,
                TexSampleCoord::Uv { u_fp: 12, v_fp: 20 },
                0
            ),
            [60, 45, 0, 79]
        );
        // Edge u=0.0 (`u0=-1, u1=0, uf=8`): CLAMP clamps -1 -> 0 -> pure (0,0).
        assert_eq!(
            sample_level_bilinear(
                &vram,
                &clut,
                &ctx_clamp,
                texa,
                TexSampleCoord::Uv { u_fp: 0, v_fp: 8 },
                0
            ),
            [0, 0, 0, 0x80]
        );

        // REPEAT (WMS=0, WMT=0): edge u=0.0 wraps -1 -> 3 -> 50/50 of (3,0) B=240 and (0,0) B=0.
        let ctx_repeat = ContextRegs {
            tex0,
            clamp: crate::regs::ClampReg(0x00),
            ..ContextRegs::default()
        };
        assert_eq!(
            sample_level_bilinear(
                &vram,
                &clut,
                &ctx_repeat,
                texa,
                TexSampleCoord::Uv { u_fp: 0, v_fp: 8 },
                0
            ),
            [0, 0, 120, 0x80]
        );

        // REGION_CLAMP (WMS=2, MINU=1, MAXU=2, WMT=1): u=1.0 clamps u0=0->1 -> pure (1,0); u=3.0 clamps u1=3->2 -> pure (2,0).
        let ctx_reg_clamp = ContextRegs {
            tex0,
            clamp: crate::regs::ClampReg(2 | (1 << 2) | (1 << 4) | (2 << 14)),
            ..ContextRegs::default()
        };
        assert_eq!(
            sample_level_bilinear(
                &vram,
                &clut,
                &ctx_reg_clamp,
                texa,
                TexSampleCoord::Uv { u_fp: 16, v_fp: 8 },
                0
            ),
            [240, 0, 0, 0x80]
        );
        assert_eq!(
            sample_level_bilinear(
                &vram,
                &clut,
                &ctx_reg_clamp,
                texa,
                TexSampleCoord::Uv { u_fp: 48, v_fp: 8 },
                0
            ),
            [0, 240, 0, 0x80]
        );

        // REGION_REPEAT (WMS=3, UMSK=1, UFIX=2 -> cols 2..=3): u=2.0 has u0=1->3, u1=2->2, uf=8 -> 50/50 of (3,0) & (2,0).
        let ctx_reg_repeat = ContextRegs {
            tex0,
            clamp: crate::regs::ClampReg(3 | (1 << 2) | (1 << 4) | (2 << 14)),
            ..ContextRegs::default()
        };
        assert_eq!(
            sample_level_bilinear(
                &vram,
                &clut,
                &ctx_reg_repeat,
                texa,
                TexSampleCoord::Uv { u_fp: 32, v_fp: 8 },
                0
            ),
            [0, 120, 120, 0x80]
        );
    }

    #[test]
    fn bilinear_paletted_psmt8_and_psmt4_fetches_clut_rgba_before_blending() {
        let mut vram = GsVram::new();
        let mut clut = ClutCache::new();
        // CSM1 PSMCT32 palette at CBP=128: index 0=Red, 1=Green, 2=Blue, 3=White.
        vram.write_pixel_raw(PixelFormat::Psmct32, 128, 1, 0, 0, 0x8000_00F0);
        vram.write_pixel_raw(PixelFormat::Psmct32, 128, 1, 1, 0, 0x8000_F000);
        vram.write_pixel_raw(PixelFormat::Psmct32, 128, 1, 2, 0, 0x80F0_0000);
        vram.write_pixel_raw(PixelFormat::Psmct32, 128, 1, 3, 0, 0x80F0_F0F0);

        // PSMT8 4x4 at TBP0=32: (0,0)=idx 0 (Red), (1,0)=idx 2 (Blue), (3,0)=idx 3 (White).
        vram.write_pixel_raw(PixelFormat::Psmt8, 32, 1, 0, 0, 0);
        vram.write_pixel_raw(PixelFormat::Psmt8, 32, 1, 1, 0, 2);
        vram.write_pixel_raw(PixelFormat::Psmt8, 32, 1, 3, 0, 3);
        let tex0_t8 = make_tex0(Tex0Spec {
            tbp0: 32,
            tbw: 1,
            psm: 0x13,
            tw: 2,
            th: 2,
            tcc: true,
            tfx: 1,
            cbp: 128,
            cpsm: 0,
            csm2: false,
            csa: 0,
            cld: 1,
        });
        clut.sync_clut(tex0_t8, TexClutReg(0), &vram);
        let ctx_t8 = ContextRegs {
            tex0: tex0_t8,
            clamp: crate::regs::ClampReg(0x05), // CLAMP
            ..ContextRegs::default()
        };
        // Halfway between index 0 (Red) and index 2 (Blue) MUST produce Purple [120,0,120], NOT index 1 (Green)!
        assert_eq!(
            sample_level_bilinear(
                &vram,
                &clut,
                &ctx_t8,
                TexAReg(0),
                TexSampleCoord::Uv { u_fp: 16, v_fp: 8 },
                0
            ),
            [120, 0, 120, 0x80]
        );

        // PSMT4 4x4 at TBP0=64: (0,0)=idx 0 (Red), (1,0)=idx 2 (Blue), (3,0)=idx 3 (White).
        vram.write_pixel_raw(PixelFormat::Psmt4, 64, 1, 0, 0, 0);
        vram.write_pixel_raw(PixelFormat::Psmt4, 64, 1, 1, 0, 2);
        vram.write_pixel_raw(PixelFormat::Psmt4, 64, 1, 3, 0, 3);
        let tex0_t4 = make_tex0(Tex0Spec {
            tbp0: 64,
            tbw: 1,
            psm: 0x14,
            tw: 2,
            th: 2,
            tcc: true,
            tfx: 1,
            cbp: 128,
            cpsm: 0,
            csm2: false,
            csa: 0,
            cld: 1,
        });
        clut.sync_clut(tex0_t4, TexClutReg(0), &vram);
        let ctx_t4_repeat = ContextRegs {
            tex0: tex0_t4,
            clamp: crate::regs::ClampReg(0x00), // REPEAT
            ..ContextRegs::default()
        };
        assert_eq!(
            sample_level_bilinear(
                &vram,
                &clut,
                &ctx_t4_repeat,
                TexAReg(0),
                TexSampleCoord::Uv { u_fp: 16, v_fp: 8 },
                0
            ),
            [120, 0, 120, 0x80]
        );
        // REPEAT at u=0.0 blends (3,0) White [240,240,240] and (0,0) Red [240,0,0] -> [240,120,120].
        assert_eq!(
            sample_level_bilinear(
                &vram,
                &clut,
                &ctx_t4_repeat,
                TexAReg(0),
                TexSampleCoord::Uv { u_fp: 0, v_fp: 8 },
                0
            ),
            [240, 120, 120, 0x80]
        );
    }

    #[test]
    fn mip_lod_fixed_k_and_q_derived_l_k_select_levels_and_mxl_clamp() {
        // Fixed LOD (LCM=1): K=-1.0 (-16), K=+1.5 (+24) independent of Q.
        assert_eq!(
            compute_lod(make_tex1(1, 2, 1, 2, false, 3, -16), 0.125),
            -1.0
        );
        assert_eq!(compute_lod(make_tex1(1, 2, 1, 2, false, 3, 24), 4.0), 1.5);

        // Formula LOD (LCM=0): (log2(1/|Q|) * 2^L) + K.
        let t_l0 = make_tex1(0, 6, 0, 2, false, 0, 0);
        assert!((compute_lod(t_l0, 2.0) - (-1.0)).abs() < 1e-12);
        assert!((compute_lod(t_l0, 1.0) - 0.0).abs() < 1e-12);
        assert!((compute_lod(t_l0, 0.5) - 1.0).abs() < 1e-12);
        assert!((compute_lod(t_l0, 0.25) - 2.0).abs() < 1e-12);
        assert!((compute_lod(t_l0, -0.25) - 2.0).abs() < 1e-12);
        assert!((compute_lod(t_l0, 0.0) - 0.0).abs() < 1e-12);

        let t_l1_k = make_tex1(0, 6, 0, 2, false, 1, -8); // L=1 (*2), K=-0.5
        assert!((compute_lod(t_l1_k, 0.5) - 1.5).abs() < 1e-12);

        // MIPTBP1 + MIPTBP2 level info & shifted dimensions (max(1, dim >> level)).
        let ctx = ContextRegs {
            tex0: make_tex0(Tex0Spec {
                tbp0: 0x100,
                tbw: 2,
                psm: 0,
                tw: 4, // 16
                th: 3, // 8
                tcc: true,
                tfx: 1,
                cbp: 0,
                cpsm: 0,
                csm2: false,
                csa: 0,
                cld: 0,
            }),
            miptbp1: make_miptbp(0x200, 1, 0x220, 1, 0x230, 1),
            miptbp2: make_miptbp(0x240, 1, 0x250, 1, 0x260, 1),
            ..ContextRegs::default()
        };
        assert_eq!(
            mip_level_info(&ctx, 0),
            MipLevelInfo {
                level: 0,
                tbp: 0x100,
                tbw: 2,
                width: 16,
                height: 8
            }
        );
        assert_eq!(
            mip_level_info(&ctx, 3),
            MipLevelInfo {
                level: 3,
                tbp: 0x230,
                tbw: 1,
                width: 2,
                height: 1
            }
        );
        assert_eq!(
            mip_level_info(&ctx, 4),
            MipLevelInfo {
                level: 4,
                tbp: 0x240,
                tbw: 1,
                width: 1,
                height: 1
            }
        );
        assert_eq!(
            mip_level_info(&ctx, 6),
            MipLevelInfo {
                level: 6,
                tbp: 0x260,
                tbw: 1,
                width: 1,
                height: 1
            }
        );

        // MTBA = 1 on TEX0_1 write auto-populates MIPTBP1_1 (`G-033`).
        let mut regs = crate::regs::GsRegs::new();
        regs.write_internal(
            crate::regs::gs_reg::TEX1_1,
            make_tex1(0, 3, 0, 2, true, 0, 0).0,
        );
        // 64x64 PSMCT32 at TBP0=0x0640, TBW=1 -> L0=64 blocks, L1=16 blocks, L2=4 blocks.
        let tex0_64 = make_tex0(Tex0Spec {
            tbp0: 0x0640,
            tbw: 1,
            psm: 0,
            tw: 6,
            th: 6,
            tcc: true,
            tfx: 1,
            cbp: 0,
            cpsm: 0,
            csm2: false,
            csa: 0,
            cld: 0,
        });
        regs.write_internal(crate::regs::gs_reg::TEX0_1, tex0_64.0);
        assert_eq!(regs.ctx[0].miptbp1.tbp(0), 0x0680);
        assert_eq!(regs.ctx[0].miptbp1.tbw(0), 1);
        assert_eq!(regs.ctx[0].miptbp1.tbp(1), 0x0690);
        assert_eq!(regs.ctx[0].miptbp1.tbw(1), 1);
        assert_eq!(regs.ctx[0].miptbp1.tbp(2), 0x0694);
        assert_eq!(regs.ctx[0].miptbp1.tbw(2), 1);
    }

    #[test]
    fn trilinear_and_all_six_mmin_modes_blend_adjacent_mip_levels() {
        let mut vram = GsVram::new();
        let clut = ClutCache::new();
        // Level 0 (8x8 at TBP0=0x40): col 0 = Red [240,0,0,128], col 1 = Blue [0,0,240,128] (separates nearest vs linear!).
        for y in 0..8u32 {
            for x in 0..8u32 {
                let c = if (x & 1) == 0 {
                    0x8000_00F0
                } else {
                    0x80F0_0000
                };
                vram.write_pixel_raw(PixelFormat::Psmct32, 0x40, 1, x, y, c);
            }
        }
        // Level 1 (4x4 at TBP1=0x80): solid Green [0,240,0,128].
        for y in 0..4u32 {
            for x in 0..4u32 {
                vram.write_pixel_raw(PixelFormat::Psmct32, 0x80, 1, x, y, 0x8000_F000);
            }
        }
        // Level 2 (2x2 at TBP2=0xC0): solid White [240,240,240,128].
        for y in 0..2u32 {
            for x in 0..2u32 {
                vram.write_pixel_raw(PixelFormat::Psmct32, 0xC0, 1, x, y, 0x80F0_F0F0);
            }
        }

        let base_ctx = ContextRegs {
            tex0: make_tex0(Tex0Spec {
                tbp0: 0x40,
                tbw: 1,
                psm: 0,
                tw: 3, // 8
                th: 3, // 8
                tcc: true,
                tfx: 1,
                cbp: 0,
                cpsm: 0,
                csm2: false,
                csa: 0,
                cld: 0,
            }),
            miptbp1: make_miptbp(0x80, 1, 0xC0, 1, 0, 1),
            clamp: crate::regs::ClampReg(0x05),
            ..ContextRegs::default()
        };
        // Sample at u_tex = 1.0 (u_norm = 0.125), v_tex = 0.5 (v_norm = 0.0625):
        // Level 0 nearest = (1,0) Blue [0,0,240]; Level 0 bilinear = 50/50 Red+Blue = [120,0,120].
        let sample_at = |tex1: Tex1Reg, q: f64| {
            let ctx = ContextRegs { tex1, ..base_ctx };
            sample_texture(
                &vram,
                &clut,
                &ctx,
                TexAReg(0),
                TexSampleCoord::Stq {
                    u_norm: 0.125,
                    v_norm: 0.0625,
                    q,
                },
            )
        };

        // Option B (`G-031`, adopted from Probe 24 vs PCSX2 v2.8.2):
        // LOD <= 0.0 uses MMAG=1 (bilinear L0); LOD > 0.0 uses MMIN=0 (nearest L0).
        let mmag1_mmin0 = make_tex1(0, 2, 1, 0, false, 0, 0);
        assert_eq!(sample_at(mmag1_mmin0, 2.0), [120, 0, 120, 0x80]); // LOD = -1.0 -> MMAG=LINEAR
        assert_eq!(sample_at(mmag1_mmin0, 1.0), [120, 0, 120, 0x80]); // LOD =  0.0 -> MMAG=LINEAR
        assert_eq!(sample_at(mmag1_mmin0, 0.5), [0, 0, 240, 0x80]); // LOD = +1.0 -> MMIN=NEAREST

        // All 6 MMIN modes at fixed LOD = 0.5 (K = +8, MXL = 2):
        assert_eq!(
            sample_at(make_tex1(1, 2, 0, 0, false, 0, 8), 1.0),
            [0, 0, 240, 0x80]
        ); // NEAREST (L0)
        assert_eq!(
            sample_at(make_tex1(1, 2, 0, 1, false, 0, 8), 1.0),
            [120, 0, 120, 0x80]
        ); // LINEAR (L0)
        assert_eq!(
            sample_at(make_tex1(1, 2, 0, 2, false, 0, 8), 1.0),
            [0, 0, 240, 0x80]
        ); // NEAREST_MIPMAP_NEAREST (floor(0.5)=L0)
        assert_eq!(
            sample_at(make_tex1(1, 2, 0, 3, false, 0, 8), 1.0),
            [0, 120, 120, 0x80]
        ); // NEAREST_MIPMAP_LINEAR (50% L0 nearest Blue + 50% L1 Green)
        assert_eq!(
            sample_at(make_tex1(1, 2, 0, 4, false, 0, 8), 1.0),
            [120, 0, 120, 0x80]
        ); // LINEAR_MIPMAP_NEAREST (floor(0.5)=L0 bilinear)
        assert_eq!(
            sample_at(make_tex1(1, 2, 0, 5, false, 0, 8), 1.0),
            [60, 120, 60, 0x80]
        ); // LINEAR_MIPMAP_LINEAR (50% L0 Purple + 50% L1 Green)

        // Trilinear at LOD = 1.25 (K = +20 -> l0=1 Green, l1=2 White, lf=4 => 12/16 Green + 4/16 White = [60, 240, 60]).
        assert_eq!(
            sample_at(make_tex1(1, 2, 0, 5, false, 0, 20), 1.0),
            [60, 240, 60, 0x80]
        );

        // LOD = 5.0 clamped to MXL = 2 -> pure L2 White (does not touch uninitialized L3).
        assert_eq!(
            sample_at(make_tex1(1, 2, 0, 5, false, 0, 80), 1.0),
            [240, 240, 240, 0x80]
        );
    }
}

//! Programmable CRT Controller (`PCRTC`) display scanout and circuit-merge readout.
//!
//! Primary clean-room sources:
//! - `local/ps2tek/index.html` (`#iomaps`, `#gsregisterlist`, `FETCHED`): `PMODE`, `SMODE2`,
//!   `DISPFB1/2`, `DISPLAY1/2`, `BGCOLOR` addresses.
//! - `ps2sdk` (`common/include/gs_privileged.h` & `ee/libgs/include/libgs.h`, `AFL-2.0`, `FETCHED`):
//!   exact PCRTC bitfield layouts.
//! - `Play!` (`Source/gs/GSHandler.cpp:1341-1481` & `Source/gs/GSH_Vulkan/GSH_VulkanPresent.cpp:171-215`,
//!   `BSD-2-Clause`, `FETCHED`): `(DW+1)/(MAGH+1) x (DH+1)/(MAGV+1)` display rectangle derivation,
//!   `SMODE2` `INT && FFMD` half-height interlaced field mode, dual-circuit alignment, and `0x80 = 1.0`
//!   alpha saturation.
//! - Sony GS User's Manual / `paraLLEl-GS` technical write-up (`SEARCH-ONLY`): PCRTC merge formula
//!   `OUT = RC1 * alpha + Secondary * (1 - alpha)` (`SLBG`: `0 = RC2`, `1 = BGCOLOR`; `MMOD`:
//!   `0 = RC1.A`, `1 = PMODE.ALP`). Unconfirmed edge cases are tracked in `docs/GS_GUESSES.md` (`G-036`).

use crate::regs::{DispFbReg, DisplayReg, PrivilegedDisplayRegs, Smode2Reg};
use crate::vram::{GsVram, PixelFormat};

/// Explicit upper bound on resolved PCRTC output width (`2048` px) to prevent malformed
/// `DISPLAY1/2` registers from triggering unbounded allocations.
pub const MAX_PCRTC_WIDTH: u32 = 2048;

/// Explicit upper bound on resolved PCRTC output height (`2048` px).
pub const MAX_PCRTC_HEIGHT: u32 = 2048;

/// VSync display field parity (`0 = Even`, `1 = Odd`; `docs/PS2_BLUEPRINT.md` §7).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum VsyncField {
    Even = 0,
    Odd = 1,
}

impl VsyncField {
    /// Decode a raw field byte (`0 = Even`, non-zero = `Odd`).
    #[inline(always)]
    pub const fn from_raw(raw: u8) -> Self {
        if (raw & 1) == 0 {
            Self::Even
        } else {
            Self::Odd
        }
    }
}

/// Active screen-space rectangle derived from `DISPLAYn` and `SMODE2`.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct PcrtCircuitRect {
    pub x: u32,
    pub y: u32,
    pub width: u32,
    pub height: u32,
}

/// Resolved RGB888 PCRTC display frame extracted from 4 MB GS eDRAM.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PcrtFrame {
    pub width: u32,
    pub height: u32,
    /// Packed `R, G, B` bytes in row-major order (`rgb.len() == width * height * 3`).
    pub rgb: Vec<u8>,
}

/// FNV-1a 64-bit offset basis (`0xCBF2_9CE4_8422_2325`).
pub const FNV1A64_OFFSET_BASIS: u64 = 0xCBF2_9CE4_8422_2325;

/// FNV-1a 64-bit prime (`0x0000_0100_0000_01B3`).
pub const FNV1A64_PRIME: u64 = 0x0000_0100_0000_01B3;

/// Compute the deterministic 64-bit FNV-1a hash of packed RGB888 frame bytes.
///
/// Shared identically by `ps2-autotest --frame-hash-log` and `ps2-gs-runner --replay-gs` so live
/// capture logs and replayed `.gs`/`.gs.zst` frames compare frame-for-frame bit-identically.
#[inline]
pub fn fnv1a64_rgb_bytes(rgb: &[u8]) -> u64 {
    let mut h: u64 = FNV1A64_OFFSET_BASIS;
    for &b in rgb {
        h ^= u64::from(b);
        h = h.wrapping_mul(FNV1A64_PRIME);
    }
    h
}

impl PcrtFrame {
    /// Compute the shared 64-bit FNV-1a hash over this frame's packed RGB888 bytes (`self.rgb`).
    #[inline]
    pub fn fnv1a64_rgb_hash(&self) -> u64 {
        fnv1a64_rgb_bytes(&self.rgb)
    }
}

/// Compute the active display rectangle for a single PCRTC read circuit (`DISPLAY1` or `DISPLAY2`).
///
/// Follows `ps2sdk` (`GS_SET_SMODE2`, `FETCHED`) and `Play!` (`Source/gs/GSHandler.cpp:1341-1370`,
/// `FETCHED`): `width = (DW + 1) / (MAGH + 1)`, `height = (DH + 1) / (MAGV + 1)`, halving `y` and
/// `height` per CRT field when `SMODE2.INT == 1` (`FFMD = 0` Field mode reads every other VRAM line
/// `ly * 2 + field`; `FFMD = 1` Frame mode reads every VRAM line `ly` sequentially).
pub const fn circuit_rect(display: DisplayReg, smode2: Smode2Reg) -> Option<PcrtCircuitRect> {
    let magh = (display.magh() as u32) + 1;
    let magv = (display.magv() as u32) + 1;
    let x = (display.dx() as u32) / magh;
    let mut y = (display.dy() as u32) / magv;
    let width = ((display.dw() as u32) + 1) / magh;
    let mut height = ((display.dh() as u32) + 1) / magv;

    if smode2.interlaced() {
        y /= 2;
        height /= 2;
    }

    if width == 0 || height == 0 {
        return None;
    }

    let clamped_w = if width > MAX_PCRTC_WIDTH {
        MAX_PCRTC_WIDTH
    } else {
        width
    };
    let clamped_h = if height > MAX_PCRTC_HEIGHT {
        MAX_PCRTC_HEIGHT
    } else {
        height
    };

    Some(PcrtCircuitRect {
        x,
        y,
        width: clamped_w,
        height: clamped_h,
    })
}

/// Sample one `[R, G, B, A]` pixel from a PCRTC read circuit (`DISPFBn`) at circuit-local `(lx, ly)`.
#[inline]
fn sample_circuit_rgba(
    vram: &GsVram,
    dispfb: DispFbReg,
    lx: u32,
    ly: u32,
    interlaced_field: bool,
    field: VsyncField,
) -> [u8; 4] {
    let Some(psm) = PixelFormat::from_raw(dispfb.psm_raw()) else {
        return [0, 0, 0, 0];
    };
    let sx = u32::from(dispfb.dbx()).wrapping_add(lx);
    let row_off = if interlaced_field {
        ly.wrapping_mul(2).wrapping_add(field as u32)
    } else {
        ly
    };
    let sy = u32::from(dispfb.dby()).wrapping_add(row_off);
    let raw = vram.read_pixel_raw(psm, dispfb.fbp() * 32, dispfb.fbw(), sx, sy);

    match psm {
        PixelFormat::Psmct32 | PixelFormat::Psmz32 => [
            raw as u8,
            (raw >> 8) as u8,
            (raw >> 16) as u8,
            (raw >> 24) as u8,
        ],
        // `G-036`: 24-bit scanout carries unity alpha `0x80` (`1.0` in `>> 7` PCRTC merge).
        PixelFormat::Psmct24 | PixelFormat::Psmz24 => {
            [raw as u8, (raw >> 8) as u8, (raw >> 16) as u8, 0x80]
        }
        // `G-014` / `G-036`: 5-bit channels zero-fill `<< 3`; 1-bit alpha maps to `0x80` or `0x00`.
        PixelFormat::Psmct16
        | PixelFormat::Psmct16s
        | PixelFormat::Psmz16
        | PixelFormat::Psmz16s => {
            let r = ((raw & 0x1F) as u8) << 3;
            let g = (((raw >> 5) & 0x1F) as u8) << 3;
            let b = (((raw >> 10) & 0x1F) as u8) << 3;
            let a = if ((raw >> 15) & 1) != 0 { 0x80 } else { 0x00 };
            [r, g, b, a]
        }
        _ => [0, 0, 0, 0],
    }
}

#[inline(always)]
pub(crate) fn merge_rgb_with_alpha(rc1: [u8; 3], secondary: [u8; 3], alpha_raw: u8) -> [u8; 3] {
    // PS2 GS `0x80 = 1.0` saturation (`Play! GSH_VulkanPresent.cpp:175`, `FETCHED`; `G-016` / `G-036`).
    let w = u32::from(alpha_raw.min(0x80));
    let inv_w = 128 - w;
    [
        ((u32::from(rc1[0]) * w + u32::from(secondary[0]) * inv_w) >> 7) as u8,
        ((u32::from(rc1[1]) * w + u32::from(secondary[1]) * inv_w) >> 7) as u8,
        ((u32::from(rc1[2]) * w + u32::from(secondary[2]) * inv_w) >> 7) as u8,
    ]
}

/// Active PCRTC circuit geometry & composite output dimensions shared by SW & Vulkan scanout.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) struct PcrtDisplayLayout {
    pub rect1: Option<PcrtCircuitRect>,
    pub rect2: Option<PcrtCircuitRect>,
    pub base_x: u32,
    pub base_y: u32,
    pub width: u32,
    pub height: u32,
    pub interlaced_field: bool,
}

/// Derive active circuit rects and combined display bounds from `priv_display`.
pub(crate) const fn resolve_display_layout(
    priv_display: &PrivilegedDisplayRegs,
) -> Option<PcrtDisplayLayout> {
    let pmode = priv_display.pmode;
    let smode2 = priv_display.smode2;
    let interlaced_field = smode2.interlaced() && !smode2.ffmd();

    let rect1 = if pmode.en1() {
        circuit_rect(priv_display.display1, smode2)
    } else {
        None
    };
    let rect2 = if pmode.en2() {
        circuit_rect(priv_display.display2, smode2)
    } else {
        None
    };

    let (base_x, base_y, width, height) = match (rect1, rect2) {
        (None, None) => return None,
        (Some(r1), None) => (r1.x, r1.y, r1.width, r1.height),
        (None, Some(r2)) => (r2.x, r2.y, r2.width, r2.height),
        (Some(r1), Some(r2)) => {
            let bx = if r1.x < r2.x { r1.x } else { r2.x };
            let by = if r1.y < r2.y { r1.y } else { r2.y };
            let r1_max_x = r1.x.saturating_add(r1.width);
            let r2_max_x = r2.x.saturating_add(r2.width);
            let max_x = if r1_max_x > r2_max_x {
                r1_max_x
            } else {
                r2_max_x
            };
            let r1_max_y = r1.y.saturating_add(r1.height);
            let r2_max_y = r2.y.saturating_add(r2.height);
            let max_y = if r1_max_y > r2_max_y {
                r1_max_y
            } else {
                r2_max_y
            };
            let w_raw = max_x.saturating_sub(bx);
            let h_raw = max_y.saturating_sub(by);
            let w = if w_raw > MAX_PCRTC_WIDTH {
                MAX_PCRTC_WIDTH
            } else {
                w_raw
            };
            let h = if h_raw > MAX_PCRTC_HEIGHT {
                MAX_PCRTC_HEIGHT
            } else {
                h_raw
            };
            if w == 0 || h == 0 {
                return None;
            }
            (bx, by, w, h)
        }
    };

    Some(PcrtDisplayLayout {
        rect1,
        rect2,
        base_x,
        base_y,
        width,
        height,
        interlaced_field,
    })
}

/// Return `true` when at least one PCRTC read circuit (`EN1` or `EN2`) is enabled with non-zero
/// output dimensions (pure `&self`, zero heap allocation).
#[inline]
pub const fn is_active(priv_display: &PrivilegedDisplayRegs) -> bool {
    let pmode = priv_display.pmode;
    let smode2 = priv_display.smode2;
    let en1_ok = pmode.en1() && circuit_rect(priv_display.display1, smode2).is_some();
    let en2_ok = pmode.en2() && circuit_rect(priv_display.display2, smode2).is_some();
    en1_ok || en2_ok
}

/// Resolve the displayed RGB888 PCRTC frame from `priv_display` registers and 4 MB `vram`.
///
/// Returns `None` if neither `PMODE.EN1` nor `PMODE.EN2` is enabled or if all active display
/// circuits have zero output dimensions.
pub fn readout_frame(
    priv_display: &PrivilegedDisplayRegs,
    vram: &GsVram,
    field: VsyncField,
) -> Option<PcrtFrame> {
    let pmode = priv_display.pmode;
    let layout = resolve_display_layout(priv_display)?;
    let PcrtDisplayLayout {
        rect1,
        rect2,
        base_x,
        base_y,
        width,
        height,
        interlaced_field,
    } = layout;

    let total_bytes = (width as usize)
        .checked_mul(height as usize)?
        .checked_mul(3)?;
    let mut rgb = Vec::with_capacity(total_bytes);

    let bg = [
        priv_display.bgcolor.r(),
        priv_display.bgcolor.g(),
        priv_display.bgcolor.b(),
    ];
    let use_bg = pmode.slbg();
    let use_const_alp = pmode.mmod();
    let const_alp = pmode.alp();

    for oy in 0..height {
        let sy = base_y.saturating_add(oy);
        for ox in 0..width {
            let sx = base_x.saturating_add(ox);

            let c1 = rect1.and_then(|r1| {
                if sx >= r1.x
                    && sx < r1.x.saturating_add(r1.width)
                    && sy >= r1.y
                    && sy < r1.y.saturating_add(r1.height)
                {
                    Some(sample_circuit_rgba(
                        vram,
                        priv_display.dispfb1,
                        sx - r1.x,
                        sy - r1.y,
                        interlaced_field,
                        field,
                    ))
                } else {
                    None
                }
            });

            let c2 = rect2.and_then(|r2| {
                if sx >= r2.x
                    && sx < r2.x.saturating_add(r2.width)
                    && sy >= r2.y
                    && sy < r2.y.saturating_add(r2.height)
                {
                    Some(sample_circuit_rgba(
                        vram,
                        priv_display.dispfb2,
                        sx - r2.x,
                        sy - r2.y,
                        interlaced_field,
                        field,
                    ))
                } else {
                    None
                }
            });

            let out = match (c1, c2) {
                (Some(p1), opt_p2) => {
                    let secondary = if use_bg {
                        bg
                    } else {
                        opt_p2.map_or([0, 0, 0], |p2| [p2[0], p2[1], p2[2]])
                    };
                    let alpha = if use_const_alp { const_alp } else { p1[3] };
                    merge_rgb_with_alpha([p1[0], p1[1], p1[2]], secondary, alpha)
                }
                (None, Some(p2)) => [p2[0], p2[1], p2[2]],
                (None, None) => bg,
            };

            rgb.extend_from_slice(&out);
        }
    }

    debug_assert_eq!(rgb.len(), total_bytes);
    Some(PcrtFrame { width, height, rgb })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::regs::{BgColorReg, DispFbReg, DisplayReg, PmodeReg, Smode2Reg};
    use crate::GsState;

    const fn make_pmode(en1: bool, en2: bool, mmod: bool, slbg: bool, alp: u8) -> u64 {
        (en1 as u64)
            | ((en2 as u64) << 1)
            | (1u64 << 2)
            | ((mmod as u64) << 5)
            | ((slbg as u64) << 7)
            | ((alp as u64) << 8)
    }

    const fn make_dispfb(fbp: u32, fbw: u32, psm: PixelFormat, dbx: u16, dby: u16) -> u64 {
        (fbp as u64 & 0x1FF)
            | ((fbw as u64 & 0x3F) << 9)
            | (((psm as u64) & 0x1F) << 15)
            | ((dbx as u64 & 0x7FF) << 32)
            | ((dby as u64 & 0x7FF) << 43)
    }

    const fn make_display(dx: u16, dy: u16, magh: u8, magv: u8, dw: u16, dh: u16) -> u64 {
        (dx as u64 & 0xFFF)
            | ((dy as u64 & 0x7FF) << 12)
            | ((magh as u64 & 0xF) << 23)
            | ((magv as u64 & 0x3) << 27)
            | ((dw as u64 & 0xFFF) << 32)
            | ((dh as u64 & 0x7FF) << 44)
    }

    #[test]
    fn pcrtc_disabled_circuits_return_none_and_single_circuit_respects_dbx_dby() {
        let mut gs = GsState::new();
        assert_eq!(gs.readout_pcrtc_frame(VsyncField::Even), None);

        // Write a distinctive pixel at (10, 5) in PSMCT32 (FBP=0, FBW=5).
        gs.vram
            .write_pixel_raw(PixelFormat::Psmct32, 0, 5, 10, 5, 0x80CC_8844);

        // Configure 4x2 window starting at DBX=8, DBY=4 with MAGH=7 (8x VCK -> DW=31), MAGV=0 (DH=1).
        gs.write_privileged_display(0x0000, make_pmode(true, false, true, true, 0xFF));
        gs.write_privileged_display(0x0020, 0);
        gs.write_privileged_display(0x0070, make_dispfb(0, 5, PixelFormat::Psmct32, 8, 4));
        gs.write_privileged_display(0x0080, make_display(636, 25, 7, 0, 31, 1));
        gs.write_privileged_display(0x00E0, 0);

        let frame = gs
            .readout_pcrtc_frame(VsyncField::Even)
            .expect("active RC1 frame");
        assert_eq!(frame.width, 4);
        assert_eq!(frame.height, 2);
        // Pixel (2, 1) in window corresponds to VRAM (8+2, 4+1) = (10, 5) -> RGB (0x44, 0x88, 0xCC).
        let idx = (4 + 2) * 3;
        assert_eq!(&frame.rgb[idx..idx + 3], &[0x44, 0x88, 0xCC]);
    }

    #[test]
    fn pcrtc_merges_rc1_with_bgcolor_and_rc2_across_mmod_slbg_and_offsets() {
        let mut gs = GsState::new();

        // RC1 at page 0 (FBP=0, FBW=1): 2x2 solid red with alpha=0x40 (50% blend).
        for y in 0..2 {
            for x in 0..2 {
                gs.vram
                    .write_pixel_raw(PixelFormat::Psmct32, 0, 1, x, y, 0x4000_00C8);
            }
        }
        // RC2 at page 1 (FBP=1, FBW=1): 4x2 solid blue (0x00, 0x00, 0x80).
        for y in 0..2 {
            for x in 0..4 {
                gs.vram
                    .write_pixel_raw(PixelFormat::Psmct32, 32, 1, x, y, 0x8080_0000);
            }
        }

        // Case 1: EN1=1, EN2=0, MMOD=1, SLBG=1, ALP=0x40 (50%), BGCOLOR=(0x00, 0x64, 0x00).
        gs.regs.priv_display.pmode = PmodeReg(make_pmode(true, false, true, true, 0x40));
        gs.regs.priv_display.smode2 = Smode2Reg(0);
        gs.regs.priv_display.dispfb1 = DispFbReg(make_dispfb(0, 1, PixelFormat::Psmct32, 0, 0));
        gs.regs.priv_display.display1 = DisplayReg(make_display(0, 0, 0, 0, 1, 1));
        gs.regs.priv_display.bgcolor = BgColorReg(0x0000_6400);

        let f1 = gs.readout_pcrtc_frame(VsyncField::Even).expect("rc1+bg");
        assert_eq!((f1.width, f1.height), (2, 2));
        // (200 * 64 + 0 * 64) >> 7 = 100 (0x64); (0 * 64 + 100 * 64) >> 7 = 50 (0x32).
        assert_eq!(&f1.rgb[0..3], &[0x64, 0x32, 0x00]);

        // Case 2: EN1=1, EN2=1, MMOD=0 (per-pixel RC1.A=0x40), SLBG=0 (merge RC1 over RC2).
        // RC2 covers x=0..4, y=0..2; RC1 covers x=2..4, y=0..2 (offset +2 in X).
        gs.regs.priv_display.pmode = PmodeReg(make_pmode(true, true, false, false, 0x00));
        gs.regs.priv_display.dispfb2 = DispFbReg(make_dispfb(1, 1, PixelFormat::Psmct32, 0, 0));
        gs.regs.priv_display.display1 = DisplayReg(make_display(2, 0, 0, 0, 1, 1));
        gs.regs.priv_display.display2 = DisplayReg(make_display(0, 0, 0, 0, 3, 1));

        let f2 = gs.readout_pcrtc_frame(VsyncField::Even).expect("rc1+rc2");
        assert_eq!((f2.width, f2.height), (4, 2));
        // x=0..1: RC2 only -> pure blue (0x00, 0x00, 0x80).
        assert_eq!(&f2.rgb[0..3], &[0x00, 0x00, 0x80]);
        // x=2..3: 50% RC1 red (0xC8) + 50% RC2 blue (0x80) -> (0x64, 0x00, 0x40).
        assert_eq!(&f2.rgb[2 * 3..2 * 3 + 3], &[0x64, 0x00, 0x40]);
    }

    #[test]
    fn pcrtc_interlaced_field_and_frame_modes_select_correct_scanlines_and_handle_16_24bit() {
        let mut gs = GsState::new();
        // Write row 0 = red, row 1 = green, row 2 = blue in PSMCT16.
        gs.vram
            .write_pixel_raw(PixelFormat::Psmct16, 0, 1, 0, 0, 0x801F);
        gs.vram
            .write_pixel_raw(PixelFormat::Psmct16, 0, 1, 0, 1, 0x83E0);
        gs.vram
            .write_pixel_raw(PixelFormat::Psmct16, 0, 1, 0, 2, 0xFC00);

        // Case 1: INT=1, FFMD=0 (FIELD mode: read every other line `ly * 2 + field`).
        // DH=3 (4 CRT lines -> 2 lines per field): Even reads rows (0, 2), Odd reads rows (1, 3).
        gs.write_privileged_display(0x0000, make_pmode(true, false, true, true, 0xFF));
        gs.write_privileged_display(0x0020, 0x1); // INT=1, FFMD=0 (Field interlace)
        gs.write_privileged_display(0x0070, make_dispfb(0, 1, PixelFormat::Psmct16, 0, 0));
        gs.write_privileged_display(0x0080, make_display(0, 0, 0, 0, 0, 3)); // 1x4 -> 1x2 per field

        let even_field = gs
            .readout_pcrtc_frame(VsyncField::Even)
            .expect("even field");
        let odd_field = gs.readout_pcrtc_frame(VsyncField::Odd).expect("odd field");
        assert_eq!((even_field.width, even_field.height), (1, 2));
        assert_eq!((odd_field.width, odd_field.height), (1, 2));
        assert_eq!(&even_field.rgb[0..3], &[0xF8, 0x00, 0x00]); // row 0 = red
        assert_eq!(&even_field.rgb[3..6], &[0x00, 0x00, 0xF8]); // row 2 = blue
        assert_eq!(&odd_field.rgb[0..3], &[0x00, 0xF8, 0x00]); // row 1 = green

        // Case 2: INT=1, FFMD=1 (FRAME mode: read every line `ly` sequentially from half-height buffer).
        // Used by retail BIOS `OSDSYS` (`640x224` NTSC / `640x256` PAL double-buffered in VRAM).
        gs.write_privileged_display(0x0020, 0x3); // INT=1, FFMD=1 (Frame interlace)
        let even_frame = gs
            .readout_pcrtc_frame(VsyncField::Even)
            .expect("even frame");
        let odd_frame = gs.readout_pcrtc_frame(VsyncField::Odd).expect("odd frame");
        assert_eq!((even_frame.width, even_frame.height), (1, 2));
        assert_eq!((odd_frame.width, odd_frame.height), (1, 2));
        assert_eq!(&even_frame.rgb[0..3], &[0xF8, 0x00, 0x00]); // row 0 = red
        assert_eq!(&even_frame.rgb[3..6], &[0x00, 0xF8, 0x00]); // row 1 = green (NOT row 2!)
        assert_eq!(even_frame.rgb, odd_frame.rgb);

        // Verify PSMCT24 scanout with MMOD=0 uses unity alpha 0x80 (undimmed).
        gs.vram
            .write_pixel_raw(PixelFormat::Psmct24, 0, 1, 0, 0, 0x0033_6699);
        gs.write_privileged_display(0x0000, make_pmode(true, false, false, true, 0x00));
        gs.write_privileged_display(0x0020, 0);
        gs.write_privileged_display(0x0070, make_dispfb(0, 1, PixelFormat::Psmct24, 0, 0));
        gs.write_privileged_display(0x0080, make_display(0, 0, 0, 0, 0, 0)); // 1x1
        let f24 = gs.readout_pcrtc_frame(VsyncField::Even).expect("psmct24");
        assert_eq!(&f24.rgb[0..3], &[0x99, 0x66, 0x33]);

        // Verify `load_privileged_snapshot` and `vram.load_bytes` reject invalid lengths cleanly
        // without panicking or mutating existing state.
        let prev_pmode = gs.regs.priv_display.pmode;
        assert!(!gs.load_privileged_snapshot(&[0u8; 64]));
        assert!(!gs.load_privileged_snapshot(&[0u8; 8193]));
        assert_eq!(gs.regs.priv_display.pmode, prev_pmode);
        assert!(!gs.vram.load_bytes(&[0u8; 16]));
    }

    #[test]
    fn fnv1a64_rgb_hash_matches_reference_vectors_and_frame_method() {
        assert_eq!(fnv1a64_rgb_bytes(&[]), FNV1A64_OFFSET_BASIS);
        assert_eq!(fnv1a64_rgb_bytes(b"foobar"), 0x8594_4171_F739_67E8);
        let frame = PcrtFrame {
            width: 2,
            height: 1,
            rgb: vec![0x11, 0x22, 0x33, 0x44, 0x55, 0x66],
        };
        assert_eq!(frame.fnv1a64_rgb_hash(), fnv1a64_rgb_bytes(&frame.rgb));
        assert_ne!(
            frame.fnv1a64_rgb_hash(),
            fnv1a64_rgb_bytes(&[0x11, 0x22, 0x33, 0x44, 0x55, 0x67])
        );
    }
}

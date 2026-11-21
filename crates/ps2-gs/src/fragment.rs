//! GS per-fragment operations (`Phase 2b Step 3b`): scanline mask, fog, alpha test,
//! destination alpha test, alpha blending (`ALPHA` + `PABE`), dithering (`DTHE` + `DIMX`),
//! color clamping (`COLCLAMP`), and alpha correction (`FBA`).
//!
//! Pure, branch-minimal, allocation-free leaf functions grounded in clean-room primary sources:
//! `local/ps2tek/index.html` (`FETCHED`), `ps2sdk` (`AFL-2.0`, `FETCHED`), and `Play!` (`BSD-2`,
//! `Source/gs/GSH_Vulkan/GSH_VulkanDrawDesktop.cpp`, `GSH_VulkanDrawUtils.cpp`,
//! `GSH_VulkanMemoryUtils.cpp`, commit `1f27232772e484bfb79364b751b84f41f4c87481`, `FETCHED`).
//! Unconfirmed hardware edge cases are registered in `docs/GS_GUESSES.md` (`G-023`..`G-029`).

use crate::regs::{AlphaReg, DimxReg, FogColReg, ScanMskReg, TestReg};
use crate::vram::PixelFormat;

/// Per-component write permissions surviving `TEST.ATE`/`AFAIL`.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct FragmentWriteMask {
    pub rgb: bool,
    pub alpha: bool,
    pub depth: bool,
}

impl FragmentWriteMask {
    pub const ALL: Self = Self {
        rgb: true,
        alpha: true,
        depth: true,
    };

    pub const NONE: Self = Self {
        rgb: false,
        alpha: false,
        depth: false,
    };
}

/// Returns `true` if `SCANMSK` (`0x22`) permits drawing on scanline `py` (`G-029`).
///
/// `0` = normal, `1` = reserved (treated as normal), `2` = prohibit even `Y`, `3` = prohibit odd `Y`
/// (`FETCHED` `ps2sdk gs_gp.h`, `Play! GSH_VulkanDrawDesktop.cpp:701-722`).
#[inline]
pub const fn scanmsk_allows_y(scanmsk: ScanMskReg, py: u32) -> bool {
    match scanmsk.msk() {
        2 => (py & 1) != 0,
        3 => (py & 1) == 0,
        _ => true,
    }
}

/// Blend incoming RGB with `FOGCOL` using fixed-point `8.8` fog factor `fog_q8` (`0..=0xFF00`).
///
/// Adopted from Probe `22` vs PCSX2 `v2.8.2` (`G-023`, hardware unconfirmed): evaluates
/// `((fog_q8 * C + (0x1_0000 - fog_q8) * FOGCOL) >> 16)` (which simplifies to
/// `((F * C + (256 - F) * FOGCOL) >> 8)` for integer `F = fog_q8 >> 8`), preserving sub-integer
/// interpolated fog precision across lines and triangles without premature `u8` quantization.
/// Alpha is unaffected.
#[inline]
pub const fn apply_fog_q8(rgb: [u8; 3], fog_q8: u32, fogcol: FogColReg) -> [u8; 3] {
    #[inline]
    const fn fog_ch(c: u8, fc: u8, f_q8: u32, inv_f_q8: u32) -> u8 {
        ((f_q8 * (c as u32) + inv_f_q8 * (fc as u32)) >> 16) as u8
    }

    debug_assert!(fog_q8 <= 0xFF00);
    let f_q8 = if fog_q8 <= 0xFF00 { fog_q8 } else { 0xFF00 };
    let inv_f_q8 = 0x1_0000 - f_q8;
    [
        fog_ch(rgb[0], fogcol.fcr(), f_q8, inv_f_q8),
        fog_ch(rgb[1], fogcol.fcg(), f_q8, inv_f_q8),
        fog_ch(rgb[2], fogcol.fcb(), f_q8, inv_f_q8),
    ]
}

/// Blend incoming RGB with `FOGCOL` using integer vertex fog `F` (`0..=255`).
///
/// Equivalent to `((F * C + (256 - F) * FOGCOL) >> 8)` via [`apply_fog_q8`] (`G-023`).
#[inline]
pub const fn apply_fog(rgb: [u8; 3], fog_f: u8, fogcol: FogColReg) -> [u8; 3] {
    apply_fog_q8(rgb, (fog_f as u32) << 8, fogcol)
}

/// Evaluate `TEST.ATE`/`ATST`/`AREF`/`AFAIL` against post-`TFX` fragment alpha `src_a`.
///
/// Matches `local/ps2tek/index.html` (`#gstestsandpixelcontrol`, `FETCHED`) and `Play!`
/// (`GSH_VulkanDrawUtils.cpp:247-311`, `FETCHED`). On failure, `AFAIL` clears individual write
/// permissions (`KEEP`, `FB_ONLY`, `ZB_ONLY`, `RGB_ONLY`) while downstream `DATE` and `ZTE` still
/// gate any remaining writes (`G-024`).
#[inline]
pub const fn eval_alpha_test(test: TestReg, src_a: u8) -> FragmentWriteMask {
    if !test.ate() {
        return FragmentWriteMask::ALL;
    }
    let aref = test.aref();
    let passed = match test.atst() {
        0 => false,         // NEVER
        1 => true,          // ALWAYS
        2 => src_a < aref,  // LESS
        3 => src_a <= aref, // LEQUAL
        4 => src_a == aref, // EQUAL
        5 => src_a >= aref, // GEQUAL
        6 => src_a > aref,  // GREATER
        _ => src_a != aref, // NOTEQUAL
    };
    if passed {
        return FragmentWriteMask::ALL;
    }
    match test.afail() {
        0 => FragmentWriteMask::NONE, // KEEP
        1 => FragmentWriteMask {
            // FB_ONLY
            rgb: true,
            alpha: true,
            depth: false,
        },
        2 => FragmentWriteMask {
            // ZB_ONLY
            rgb: false,
            alpha: false,
            depth: true,
        },
        _ => FragmentWriteMask {
            // RGB_ONLY
            rgb: true,
            alpha: false,
            depth: false,
        },
    }
}

/// Evaluate `TEST.DATE`/`DATM` against the raw destination pixel currently in VRAM.
///
/// Tests bit 31 (`dst_raw & 0x8000_0000`) on 32-bit targets and on `PSMCT24`/`PSMZ24` (evaluating
/// bit 31 of the shared 32-bit eDRAM word; adopted from Probe `21` vs PCSX2 `v2.8.2`, `G-025`,
/// hardware unconfirmed), and bit 15 (`dst_raw & 0x8000`) on 16-bit targets.
#[inline]
pub const fn eval_dest_alpha_test(test: TestReg, fb_fmt: PixelFormat, dst_raw: u32) -> bool {
    if !test.date() {
        return true;
    }
    let bit_set = match fb_fmt {
        PixelFormat::Psmct32 | PixelFormat::Psmz32 | PixelFormat::Psmct24 | PixelFormat::Psmz24 => {
            (dst_raw & 0x8000_0000) != 0
        }
        PixelFormat::Psmct16
        | PixelFormat::Psmct16s
        | PixelFormat::Psmz16
        | PixelFormat::Psmz16s => (dst_raw & 0x8000) != 0,
        _ => return true,
    };
    if test.datm() == 0 {
        !bit_set
    } else {
        bit_set
    }
}

/// Returns `true` if alpha blending runs for this fragment (`PRIM.ABE` gated by `PABE`, `G-026`).
#[inline]
pub const fn should_alpha_blend(abe: bool, pabe: bool, src_a: u8) -> bool {
    abe && (!pabe || (src_a & 0x80) != 0)
}

/// Evaluate GS alpha blending `(((A - B) * C) >> 7) + D` on RGB channels in signed `i32` precision.
///
/// Uses signed arithmetic right shift (`>> 7`) per `Play! GSH_VulkanDrawDesktop.cpp:864-870`
/// (`FETCHED`) and `local/ps2tek/index.html` (`#gsalphablending`, `FETCHED`). Reserved selector
/// values (`3`) resolve to `0` (`G-026`). Output alpha is unaffected by blending.
#[inline]
pub const fn apply_alpha_blend(
    alpha: AlphaReg,
    src_rgb: [u8; 3],
    src_a: u8,
    dst_rgb: [u8; 3],
    dst_a: u8,
) -> [i32; 3] {
    #[inline]
    const fn select_abd(sel: u8, cs: u8, cd: u8) -> i32 {
        match sel {
            0 => cs as i32,
            1 => cd as i32,
            _ => 0,
        }
    }

    let c = match alpha.c() {
        0 => src_a as i32,
        1 => dst_a as i32,
        2 => alpha.fix() as i32,
        _ => 0,
    };
    let sel_a = alpha.a();
    let sel_b = alpha.b();
    let sel_d = alpha.d();

    [
        (((select_abd(sel_a, src_rgb[0], dst_rgb[0]) - select_abd(sel_b, src_rgb[0], dst_rgb[0]))
            * c)
            >> 7)
            + select_abd(sel_d, src_rgb[0], dst_rgb[0]),
        (((select_abd(sel_a, src_rgb[1], dst_rgb[1]) - select_abd(sel_b, src_rgb[1], dst_rgb[1]))
            * c)
            >> 7)
            + select_abd(sel_d, src_rgb[1], dst_rgb[1]),
        (((select_abd(sel_a, src_rgb[2], dst_rgb[2]) - select_abd(sel_b, src_rgb[2], dst_rgb[2]))
            * c)
            >> 7)
            + select_abd(sel_d, src_rgb[2], dst_rgb[2]),
    ]
}

/// Apply optional `DTHE`/`DIMX` dithering (16-bit targets only, `G-028`) and `COLCLAMP` (`0` =
/// `& 0xFF` wrap, `1` = `0..=255` clamp; `FETCHED` `ps2tek` & `Play!`, `G-027`).
#[inline]
pub const fn apply_dither_and_colclamp(
    rgb: [i32; 3],
    dthe: bool,
    dimx: DimxReg,
    colclamp: bool,
    is_16bit_fb: bool,
    px: u32,
    py: u32,
) -> [u8; 3] {
    #[inline]
    const fn finalize_ch(val: i32, colclamp: bool) -> u8 {
        if colclamp {
            if val < 0 {
                0
            } else if val > 255 {
                255
            } else {
                val as u8
            }
        } else {
            (val & 0xFF) as u8
        }
    }

    let dither = if dthe && is_16bit_fb {
        dimx.offset(px as usize, py as usize) as i32
    } else {
        0
    };
    [
        finalize_ch(rgb[0] + dither, colclamp),
        finalize_ch(rgb[1] + dither, colclamp),
        finalize_ch(rgb[2] + dither, colclamp),
    ]
}

/// Apply `FBA_1/2` alpha correction (`out_a |= 0x80`, setting bit 7 on 32-bit and bit 15 on 16-bit;
/// `FETCHED` `Play! GSH_VulkanDrawDesktop.cpp:885-888`, `ps2sdk gs_gp.h`).
#[inline]
pub const fn apply_fba(src_a: u8, fba: bool) -> u8 {
    if fba {
        src_a | 0x80
    } else {
        src_a
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pack_ate(ate: bool, atst: u8, aref: u8, afail: u8) -> TestReg {
        TestReg(
            u64::from(ate)
                | (u64::from(atst & 0x7) << 1)
                | (u64::from(aref) << 4)
                | (u64::from(afail & 0x3) << 12),
        )
    }

    fn pack_date(date: bool, datm: u8) -> TestReg {
        TestReg((u64::from(date) << 14) | (u64::from(datm & 0x1) << 15))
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

    fn pack_dimx(rows: [[i8; 4]; 4]) -> DimxReg {
        let mut raw = 0u64;
        for (y, row) in rows.iter().enumerate() {
            for (x, &v) in row.iter().enumerate() {
                let idx = y * 4 + x;
                raw |= u64::from((v as u8) & 0x7) << (idx * 4);
            }
        }
        DimxReg(raw)
    }

    #[test]
    fn scanmsk_filters_even_and_odd_scanlines() {
        assert!(scanmsk_allows_y(ScanMskReg(0), 0));
        assert!(scanmsk_allows_y(ScanMskReg(0), 1));
        assert!(scanmsk_allows_y(ScanMskReg(1), 0));
        assert!(scanmsk_allows_y(ScanMskReg(1), 1));
        // 2 = prohibit even Y
        assert!(!scanmsk_allows_y(ScanMskReg(2), 0));
        assert!(scanmsk_allows_y(ScanMskReg(2), 1));
        assert!(!scanmsk_allows_y(ScanMskReg(2), 42));
        assert!(scanmsk_allows_y(ScanMskReg(2), 43));
        // 3 = prohibit odd Y
        assert!(scanmsk_allows_y(ScanMskReg(3), 0));
        assert!(!scanmsk_allows_y(ScanMskReg(3), 1));
        assert!(scanmsk_allows_y(ScanMskReg(3), 42));
        assert!(!scanmsk_allows_y(ScanMskReg(3), 43));
    }

    #[test]
    fn fog_blends_rgb_using_combined_256_minus_f_and_q8_precision() {
        let fogcol = FogColReg(200 | (100 << 8) | (50 << 16));
        let src = [40, 220, 160];

        // F = 0: ((0*c + 256*fc) >> 8) == FOGCOL exact.
        assert_eq!(apply_fog(src, 0, fogcol), [200, 100, 50]);
        // F = 128: ((128*c + 128*fc) >> 8)
        assert_eq!(
            apply_fog(src, 128, fogcol),
            [
                ((128 * 40u32 + 128 * 200u32) >> 8) as u8,
                ((128 * 220u32 + 128 * 100u32) >> 8) as u8,
                ((128 * 160u32 + 128 * 50u32) >> 8) as u8,
            ]
        );
        // F = 255: ((255*c + 1*fc) >> 8)
        assert_eq!(
            apply_fog(src, 255, fogcol),
            [
                ((255 * 40u32 + 200u32) >> 8) as u8,
                ((255 * 220u32 + 100u32) >> 8) as u8,
                ((255 * 160u32 + 50u32) >> 8) as u8,
            ]
        );
        // Probe 22 sub-integer Q8 check: C=(255,203,41), FOGCOL=(201,103,241), F=227.75 (58304).
        let p22_fc = FogColReg(201 | (103 << 8) | (241 << 16));
        assert_eq!(apply_fog_q8([255, 203, 41], 58304, p22_fc), [249, 191, 63]);
    }

    #[test]
    fn alpha_test_covers_all_eight_atst_modes_and_four_afail_modes() {
        // ATE = 0 always passes all writes even with ATST = NEVER.
        assert_eq!(
            eval_alpha_test(pack_ate(false, 0, 0x80, 0), 0x00),
            FragmentWriteMask::ALL
        );

        let aref = 0x80;
        let expected_pass = [
            // (atst, pass_below, pass_equal, pass_above)
            (0u8, false, false, false), // NEVER
            (1, true, true, true),      // ALWAYS
            (2, true, false, false),    // LESS
            (3, true, true, false),     // LEQUAL
            (4, false, true, false),    // EQUAL
            (5, false, true, true),     // GEQUAL
            (6, false, false, true),    // GREATER
            (7, true, false, true),     // NOTEQUAL
        ];
        for (atst, below, eq, above) in expected_pass {
            let t = pack_ate(true, atst, aref, 0);
            assert_eq!(
                eval_alpha_test(t, aref - 1) == FragmentWriteMask::ALL,
                below,
                "atst={atst} below"
            );
            assert_eq!(
                eval_alpha_test(t, aref) == FragmentWriteMask::ALL,
                eq,
                "atst={atst} equal"
            );
            assert_eq!(
                eval_alpha_test(t, aref + 1) == FragmentWriteMask::ALL,
                above,
                "atst={atst} above"
            );
        }

        // Verify all 4 AFAIL actions on failing alpha test (ATST = NEVER):
        assert_eq!(
            eval_alpha_test(pack_ate(true, 0, 0, 0), 0x80),
            FragmentWriteMask::NONE
        );
        assert_eq!(
            eval_alpha_test(pack_ate(true, 0, 0, 1), 0x80),
            FragmentWriteMask {
                rgb: true,
                alpha: true,
                depth: false
            }
        );
        assert_eq!(
            eval_alpha_test(pack_ate(true, 0, 0, 2), 0x80),
            FragmentWriteMask {
                rgb: false,
                alpha: false,
                depth: true
            }
        );
        assert_eq!(
            eval_alpha_test(pack_ate(true, 0, 0, 3), 0x80),
            FragmentWriteMask {
                rgb: true,
                alpha: false,
                depth: false
            }
        );
    }

    #[test]
    fn dest_alpha_test_handles_32bit_16bit_and_24bit_targets() {
        let off = pack_date(false, 1);
        let datm0 = pack_date(true, 0);
        let datm1 = pack_date(true, 1);

        assert!(eval_dest_alpha_test(off, PixelFormat::Psmct32, 0));

        // PSMCT32: tests bit 31 (alpha bit 7).
        assert!(eval_dest_alpha_test(
            datm0,
            PixelFormat::Psmct32,
            0x7FFF_FFFF
        ));
        assert!(!eval_dest_alpha_test(
            datm0,
            PixelFormat::Psmct32,
            0x8000_0000
        ));
        assert!(!eval_dest_alpha_test(
            datm1,
            PixelFormat::Psmct32,
            0x7FFF_FFFF
        ));
        assert!(eval_dest_alpha_test(
            datm1,
            PixelFormat::Psmct32,
            0x8000_0000
        ));

        // PSMCT16 & PSMCT16S: tests bit 15.
        for fmt in [PixelFormat::Psmct16, PixelFormat::Psmct16s] {
            assert!(eval_dest_alpha_test(datm0, fmt, 0x7FFF));
            assert!(!eval_dest_alpha_test(datm0, fmt, 0x8000));
            assert!(!eval_dest_alpha_test(datm1, fmt, 0x7FFF));
            assert!(eval_dest_alpha_test(datm1, fmt, 0x8000));
        }

        // PSMCT24 / PSMZ24: tests bit 31 of the shared 32-bit eDRAM word (`G-025`).
        for fmt in [PixelFormat::Psmct24, PixelFormat::Psmz24] {
            assert!(eval_dest_alpha_test(datm0, fmt, 0x7FFF_FFFF));
            assert!(!eval_dest_alpha_test(datm0, fmt, 0x8000_0000));
            assert!(!eval_dest_alpha_test(datm1, fmt, 0x7FFF_FFFF));
            assert!(eval_dest_alpha_test(datm1, fmt, 0x8000_0000));
        }
    }

    #[test]
    fn alpha_blend_handles_abcd_overflow_underflow_pabe_and_colclamp() {
        let src = [200, 100, 50];
        let dst = [40, 180, 220];

        // Standard src-over: (Cs - Cd) * As >> 7 + Cd with As = 0x40 (0.5).
        let std_blend = pack_alpha(0, 1, 0, 1, 0);
        assert_eq!(
            apply_alpha_blend(std_blend, src, 0x40, dst, 0x80),
            [120, 140, 135]
        );

        // Additive overflow: (Cs - 0) * FIX(0x80) >> 7 + Cd = [240, 280, 270].
        let add_blend = pack_alpha(0, 2, 2, 1, 0x80);
        let over = apply_alpha_blend(add_blend, src, 0x80, dst, 0x80);
        assert_eq!(over, [240, 280, 270]);
        assert_eq!(
            apply_dither_and_colclamp(over, false, DimxReg(0), true, false, 0, 0),
            [240, 255, 255]
        );
        assert_eq!(
            apply_dither_and_colclamp(over, false, DimxReg(0), false, false, 0, 0),
            [240, 24, 14]
        );

        // Subtractive underflow: (Cd - Cs) * FIX(0x80) >> 7 + 0 = [-160, 80, 170].
        let sub_blend = pack_alpha(1, 0, 2, 2, 0x80);
        let under = apply_alpha_blend(sub_blend, src, 0x80, dst, 0x80);
        assert_eq!(under, [-160, 80, 170]);
        assert_eq!(
            apply_dither_and_colclamp(under, false, DimxReg(0), true, false, 0, 0),
            [0, 80, 170]
        );
        assert_eq!(
            apply_dither_and_colclamp(under, false, DimxReg(0), false, false, 0, 0),
            [96, 80, 170]
        );

        // Arithmetic right shift check on small negative dividend: (0 - 1) * 1 >> 7 = -1.
        let neg_shift = pack_alpha(2, 0, 2, 2, 1);
        assert_eq!(
            apply_alpha_blend(neg_shift, [1, 0, 0], 0, [0, 0, 0], 0),
            [-1, 0, 0]
        );

        // Destination alpha factor (C = Ad = 0x40): (Cs - 0) * Ad >> 7 + 0 = [100, 50, 25].
        let dst_alpha_blend = pack_alpha(0, 2, 1, 2, 0);
        assert_eq!(
            apply_alpha_blend(dst_alpha_blend, src, 0x10, dst, 0x40),
            [100, 50, 25]
        );

        // PABE gating on source alpha bit 7 (`>= 0x80`).
        assert!(!should_alpha_blend(false, false, 0xFF));
        assert!(!should_alpha_blend(false, true, 0xFF));
        assert!(should_alpha_blend(true, false, 0x00));
        assert!(!should_alpha_blend(true, true, 0x7F));
        assert!(should_alpha_blend(true, true, 0x80));
    }

    #[test]
    fn dither_dimx_applies_signed_4x4_offsets_on_16bit_targets_and_obeys_colclamp() {
        let matrix = [
            [-4, 2, -3, 3],
            [0, -2, 1, -1],
            [-3, 3, -4, 2],
            [1, -1, 0, -2],
        ];
        let dimx = pack_dimx(matrix);
        for (y, row) in matrix.iter().enumerate() {
            for (x, &expected_off) in row.iter().enumerate() {
                assert_eq!(dimx.offset(x, y), expected_off);
                let out = apply_dither_and_colclamp(
                    [100, 100, 100],
                    true,
                    dimx,
                    true,
                    true,
                    x as u32 + 8,
                    y as u32 + 12,
                );
                let exp = (100 + i32::from(expected_off)) as u8;
                assert_eq!(out, [exp, exp, exp]);
            }
        }

        // 32-bit target does not apply DIMX (`G-028`).
        assert_eq!(
            apply_dither_and_colclamp([100, 100, 100], true, dimx, true, false, 0, 0),
            [100, 100, 100]
        );

        // Underflow/overflow with DTHE + COLCLAMP=1 vs COLCLAMP=0 on 16-bit target.
        // At (0,0) offset is -4; at (3,0) offset is +3.
        assert_eq!(
            apply_dither_and_colclamp([0, 254, 10], true, dimx, true, true, 0, 0),
            [0, 250, 6]
        );
        assert_eq!(
            apply_dither_and_colclamp([0, 254, 10], true, dimx, false, true, 0, 0),
            [252, 250, 6]
        );
        assert_eq!(
            apply_dither_and_colclamp([254, 255, 10], true, dimx, true, true, 3, 0),
            [255, 255, 13]
        );
        assert_eq!(
            apply_dither_and_colclamp([254, 255, 10], true, dimx, false, true, 3, 0),
            [1, 2, 13]
        );
    }

    #[test]
    fn fba_forces_alpha_msb() {
        assert_eq!(apply_fba(0x00, false), 0x00);
        assert_eq!(apply_fba(0x25, false), 0x25);
        assert_eq!(apply_fba(0x00, true), 0x80);
        assert_eq!(apply_fba(0x25, true), 0xA5);
        assert_eq!(apply_fba(0x80, true), 0x80);
        assert_eq!(apply_fba(0xFF, true), 0xFF);
    }
}

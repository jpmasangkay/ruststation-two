//! PlayStation 2 `IPU` Color Space Conversion (`CSC`) and Pixel Packing (`PACK`).
//!
//! Primary clean-room sources:
//! - Studio-range Rec. 601 fixed-point YCbCr -> RGB matrix (`H-IPU-02`, `SEARCH-ONLY` / `GUESS`,
//!   approved Step 5b Decision #1): `Y' = 0x95*(Y - 16)`, `R = (Y' + 0xCC*(Cr - 128) + 64) >> 7`,
//!   `G = (Y' - 0x32*(Cb - 128) - 0x68*(Cr - 128) + 64) >> 7`, `B = (Y' + 0x102*(Cb - 128) + 64) >> 7`.
//! - `Play!` (`BSD-2-Clause`, `Source/ee/IPU.cpp` L1989–2024, `FETCHED`): `TH0`/`TH1` alpha
//!   thresholds compare all three RGB channels (`R < th && G < th && B < th` -> `0x00` / `0x40` / `0x80`),
//!   and `RGB16` bit 15 receives `(alpha >> 7) & 1`.
//! - `local/ps2tek/index.html` (`#ipucommands` L3030–3091, `FETCHED`): `IDEC.SGN`, `DTE`,
//!   `CSC` (`RGB32`/`RGB16`), `PACK` (`INDX4`/`RGB16`), and `SETTH` (`TH0`/`TH1`).

use super::tables::DITHER_MATRIX_4X4;

/// Convert one 8-bit YCbCr pixel to 8-bit RGB using the studio-range Rec. 601 fixed-point matrix
/// (`H-IPU-02`: black `Y=16 -> (0,0,0)`, white `Y=235 -> (255,255,255)`).
#[inline]
pub fn ycbcr_to_rgb_studio_601(y: u8, cb: u8, cr: u8) -> (u8, u8, u8) {
    let y_adj = 0x95 * (i32::from(y) - 16);
    let cb_adj = i32::from(cb) - 128;
    let cr_adj = i32::from(cr) - 128;

    let r = ((y_adj + 0xCC * cr_adj + 64) >> 7).clamp(0, 255) as u8;
    let g = ((y_adj - 0x32 * cb_adj - 0x68 * cr_adj + 64) >> 7).clamp(0, 255) as u8;
    let b = ((y_adj + 0x102 * cb_adj + 64) >> 7).clamp(0, 255) as u8;
    (r, g, b)
}

/// Compute PS2 `CSC`/`IDEC` 8-bit alpha (`0x00`, `0x40`, or `0x80`) by comparing all three RGB
/// channels against 9-bit `TH0`/`TH1` (`Play!` `IPU.cpp` L1989–2000, `FETCHED`).
#[inline]
pub fn compute_csc_alpha(r: u8, g: u8, b: u8, th0: u16, th1: u16) -> u8 {
    let (r16, g16, b16) = (u16::from(r), u16::from(g), u16::from(b));
    if r16 < th0 && g16 < th0 && b16 < th0 {
        0x00
    } else if r16 < th1 && g16 < th1 && b16 < th1 {
        0x40
    } else {
        0x80
    }
}

/// Apply optional 4×4 ordered Bayer dither (`DTE`) before 8-to-5-bit quantization (`H-IPU-03`).
#[inline]
fn apply_dither_rgb(r: u8, g: u8, b: u8, x: usize, y: usize, dte: bool) -> (u8, u8, u8) {
    if !dte {
        return (r, g, b);
    }
    let d = DITHER_MATRIX_4X4[y & 3][x & 3];
    let dr = (i16::from(r) + d).clamp(0, 255) as u8;
    let dg = (i16::from(g) + d).clamp(0, 255) as u8;
    let db = (i16::from(b) + d).clamp(0, 255) as u8;
    (dr, dg, db)
}

/// Pack 8-bit RGBA into GS `PSMCT16` (`RGB5551`) format (`A = (alpha >> 7) & 1`).
#[inline]
fn pack_rgb5551(r: u8, g: u8, b: u8, a: u8) -> u16 {
    let r5 = u16::from(r >> 3);
    let g5 = u16::from(g >> 3);
    let b5 = u16::from(b >> 3);
    let a1 = u16::from(a >> 7);
    r5 | (g5 << 5) | (b5 << 10) | (a1 << 15)
}

/// Convert one `4:2:0` YCbCr macroblock (`256` Y + `64` Cb + `64` Cr = `384` bytes) into
/// `RGB32` (`1024` bytes = `64` QWCs) or `RGB16` (`512` bytes = `32` QWCs).
///
/// Returns the number of output bytes written into `out` (`512` or `1024`).
pub fn csc_macroblock_420(
    mb_ycbcr: &[u8; 384],
    ofm_rgb16: bool,
    dte: bool,
    sgn: bool,
    th0: u16,
    th1: u16,
    out: &mut [u8; 1024],
) -> usize {
    let y_plane = &mb_ycbcr[0..256];
    let cb_plane = &mb_ycbcr[256..320];
    let cr_plane = &mb_ycbcr[320..384];

    if ofm_rgb16 {
        for py in 0..16 {
            let cy_row = (py >> 1) * 8;
            for px in 0..16 {
                let luma = y_plane[py * 16 + px];
                let c_idx = cy_row + (px >> 1);
                let (r0, g0, b0) = ycbcr_to_rgb_studio_601(luma, cb_plane[c_idx], cr_plane[c_idx]);
                let a = compute_csc_alpha(r0, g0, b0, th0, th1);
                let (r, g, b) = if sgn {
                    (
                        r0.wrapping_sub(128),
                        g0.wrapping_sub(128),
                        b0.wrapping_sub(128),
                    )
                } else {
                    (r0, g0, b0)
                };
                let (dr, dg, db) = apply_dither_rgb(r, g, b, px, py, dte);
                let pix16 = pack_rgb5551(dr, dg, db, a).to_le_bytes();
                let off = (py * 16 + px) * 2;
                out[off] = pix16[0];
                out[off + 1] = pix16[1];
            }
        }
        512
    } else {
        for py in 0..16 {
            let cy_row = (py >> 1) * 8;
            for px in 0..16 {
                let luma = y_plane[py * 16 + px];
                let c_idx = cy_row + (px >> 1);
                let (r0, g0, b0) = ycbcr_to_rgb_studio_601(luma, cb_plane[c_idx], cr_plane[c_idx]);
                let a = compute_csc_alpha(r0, g0, b0, th0, th1);
                let (r, g, b) = if sgn {
                    (
                        r0.wrapping_sub(128),
                        g0.wrapping_sub(128),
                        b0.wrapping_sub(128),
                    )
                } else {
                    (r0, g0, b0)
                };
                let off = (py * 16 + px) * 4;
                out[off] = r;
                out[off + 1] = g;
                out[off + 2] = b;
                out[off + 3] = a;
            }
        }
        1024
    }
}

/// Find the index (`0..16`) in `vq_clut` with the smallest squared Euclidean RGB555 distance
/// to `(r5, g5, b5)` (`H-IPU-04`, `GUESS`).
#[inline]
fn nearest_vq_index(r5: u8, g5: u8, b5: u8, vq_clut: &[u16; 16]) -> u8 {
    let mut best_idx = 0u8;
    let mut best_dist = u32::MAX;
    let (r, g, b) = (i32::from(r5), i32::from(g5), i32::from(b5));

    for (idx, &entry) in vq_clut.iter().enumerate() {
        let cr = i32::from(entry & 0x1F);
        let cg = i32::from((entry >> 5) & 0x1F);
        let cb = i32::from((entry >> 10) & 0x1F);
        let dr = r - cr;
        let dg = g - cg;
        let db = b - cb;
        let dist = (dr * dr + dg * dg + db * db) as u32;
        if dist < best_dist {
            best_dist = dist;
            best_idx = idx as u8;
            if dist == 0 {
                break;
            }
        }
    }
    best_idx
}

/// Convert one `16×16` `RGBA32` macroblock (`1024` bytes) into `RGB16` (`OFM == 1`, `512` bytes =
/// `32` QWCs) or 4-bit VQ-indexed `INDX4` (`OFM == 0`, `128` bytes = `8` QWCs, low nibble = even pixel).
///
/// Returns the number of output bytes written into `out` (`512` or `128`).
pub fn pack_macroblock(
    rgba32: &[u8; 1024],
    ofm_rgb16: bool,
    dte: bool,
    vq_clut: &[u16; 16],
    out: &mut [u8; 1024],
) -> usize {
    if ofm_rgb16 {
        for py in 0..16 {
            for px in 0..16 {
                let src = (py * 16 + px) * 4;
                let (dr, dg, db) =
                    apply_dither_rgb(rgba32[src], rgba32[src + 1], rgba32[src + 2], px, py, dte);
                let pix16 = pack_rgb5551(dr, dg, db, rgba32[src + 3]).to_le_bytes();
                let dst = (py * 16 + px) * 2;
                out[dst] = pix16[0];
                out[dst + 1] = pix16[1];
            }
        }
        512
    } else {
        for py in 0..16 {
            for pair in 0..8 {
                let px0 = pair * 2;
                let px1 = px0 + 1;
                let s0 = (py * 16 + px0) * 4;
                let s1 = (py * 16 + px1) * 4;
                let (r0, g0, b0) =
                    apply_dither_rgb(rgba32[s0], rgba32[s0 + 1], rgba32[s0 + 2], px0, py, dte);
                let (r1, g1, b1) =
                    apply_dither_rgb(rgba32[s1], rgba32[s1 + 1], rgba32[s1 + 2], px1, py, dte);
                let i0 = nearest_vq_index(r0 >> 3, g0 >> 3, b0 >> 3, vq_clut);
                let i1 = nearest_vq_index(r1 >> 3, g1 >> 3, b1 >> 3, vq_clut);
                out[py * 8 + pair] = (i0 & 0x0F) | ((i1 & 0x0F) << 4);
            }
        }
        128
    }
}

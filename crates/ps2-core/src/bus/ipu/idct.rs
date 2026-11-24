//! MPEG-1/MPEG-2 Inverse Scan, Dequantization, Mismatch Control, and IEEE-1180 8×8 IDCT.
//!
//! Primary clean-room sources (`FETCHED`):
//! - ISO/IEC 13818-2 §7.4.1 (inverse scan), §7.4.2 (inverse quantisation), §7.4.3 (saturation),
//!   §7.4.4 (mismatch control), §7.4.5 (IDCT output clamping `[-256, 255]`), and Annex A (IEEE-1180).
//! - `Play--Framework` (`BSD-2-Clause`, `src/idct/IEEE1180.cpp`): reference separable 8×8 double-precision
//!   cosine basis `C[freq][time] = scale * cos((PI / 8) * freq * (time + 0.5))`.

use super::tables::{
    INVERSE_SCAN_ALTERNATE, INVERSE_SCAN_ZIGZAG, QUANTISER_SCALE_LINEAR, QUANTISER_SCALE_NONLINEAR,
};

/// Precomputed IEEE-1180 8×8 IDCT cosine basis matrix `C[freq][time]` at full IEEE-754 `f64` precision:
/// `C[0][t] = sqrt(1/8)`, `C[k][t] = 0.5 * cos(pi * k * (2*t + 1) / 16)` for `k = 1..7`.
#[allow(clippy::excessive_precision)]
const IDCT_COS_BASIS: [[f64; 8]; 8] = [
    [
        0.35355339059327379,
        0.35355339059327379,
        0.35355339059327379,
        0.35355339059327379,
        0.35355339059327379,
        0.35355339059327379,
        0.35355339059327379,
        0.35355339059327379,
    ],
    [
        0.49039264020161522,
        0.41573480615127262,
        0.27778511650980114,
        0.09754516100806417,
        -0.09754516100806411,
        -0.27778511650980109,
        -0.41573480615127256,
        -0.49039264020161522,
    ],
    [
        0.46193976625564337,
        0.19134171618254492,
        -0.19134171618254486,
        -0.46193976625564337,
        -0.46193976625564342,
        -0.19134171618254517,
        0.19134171618254500,
        0.46193976625564326,
    ],
    [
        0.41573480615127262,
        -0.09754516100806411,
        -0.49039264020161522,
        -0.27778511650980120,
        0.27778511650980098,
        0.49039264020161522,
        0.09754516100806399,
        -0.41573480615127251,
    ],
    [
        0.35355339059327379,
        -0.35355339059327379,
        -0.35355339059327379,
        0.35355339059327373,
        0.35355339059327384,
        -0.35355339059327351,
        -0.35355339059327368,
        0.35355339059327334,
    ],
    [
        0.27778511650980114,
        -0.49039264020161522,
        0.09754516100806405,
        0.41573480615127278,
        -0.41573480615127256,
        -0.09754516100806466,
        0.49039264020161522,
        -0.27778511650980081,
    ],
    [
        0.19134171618254492,
        -0.46193976625564342,
        0.46193976625564326,
        -0.19134171618254528,
        -0.19134171618254478,
        0.46193976625564359,
        -0.46193976625564314,
        0.19134171618254558,
    ],
    [
        0.09754516100806417,
        -0.27778511650980120,
        0.41573480615127278,
        -0.49039264020161522,
        0.49039264020161516,
        -0.41573480615127245,
        0.27778511650980075,
        -0.09754516100806384,
    ],
];

/// Parameters controlling MPEG-1/MPEG-2 inverse scan and dequantization of an 8×8 DCT block.
#[derive(Copy, Clone, Debug)]
pub struct DequantParams<'a> {
    pub is_intra: bool,
    pub qsc: u8,
    pub linear_qst: bool,
    pub dc_precision: u8,
    pub alternate_scan: bool,
    pub is_mpeg1: bool,
    pub intra_iq_zigzag: &'a [u8; 64],
    pub non_intra_iq_zigzag: &'a [u8; 64],
}

/// Inverse-scan `scan_coeffs` into 2D raster order and dequantize per ISO/IEC 13818-2 §7.4.1..§7.4.4.
///
/// Quantization matrices loaded via `SETIQ` are stored in zigzag scan order (`ps2sdk`
/// `libmpeg_core.c` `s_QmIntra`); each 2D raster position `r` looks up weight
/// `iq_zigzag[INVERSE_SCAN_ZIGZAG[r]]` regardless of whether `AS` selects zigzag or alternate scan.
pub fn dequantize_and_inverse_scan(
    scan_coeffs: &[i16; 64],
    params: &DequantParams<'_>,
) -> [i16; 64] {
    let scan_table = if params.alternate_scan {
        &INVERSE_SCAN_ALTERNATE
    } else {
        &INVERSE_SCAN_ZIGZAG
    };
    let q_idx = usize::from(params.qsc & 0x1F);
    let quant_scale = i32::from(if params.linear_qst {
        QUANTISER_SCALE_LINEAR[q_idx]
    } else {
        QUANTISER_SCALE_NONLINEAR[q_idx]
    });
    let iq = if params.is_intra {
        params.intra_iq_zigzag
    } else {
        params.non_intra_iq_zigzag
    };

    let mut out = [0i16; 64];
    let mut sum = 0i32;

    for (r, dst) in out.iter_mut().enumerate() {
        let qf = i32::from(scan_coeffs[usize::from(scan_table[r])]);
        let mut val = if params.is_intra && r == 0 {
            let dc_mult = match params.dc_precision & 3 {
                0 => 8,
                1 => 4,
                2 => 2,
                _ => 1,
            };
            qf * dc_mult
        } else if qf == 0 {
            0
        } else {
            let w = i32::from(iq[usize::from(INVERSE_SCAN_ZIGZAG[r])]);
            let mut raw = if params.is_intra {
                (2 * qf * w * quant_scale) / 32
            } else {
                let sign = if qf > 0 { 1 } else { -1 };
                ((2 * qf + sign) * w * quant_scale) / 32
            };
            if params.is_mpeg1 && (raw & 1) == 0 {
                if raw > 0 {
                    raw -= 1;
                } else if raw < 0 {
                    raw += 1;
                }
            }
            raw
        };

        val = val.clamp(-2048, 2047);
        *dst = val as i16;
        sum += val;
    }

    // MPEG-2 mismatch control (ISO/IEC 13818-2 §7.4.4): force sum of 64 coefficients odd by
    // toggling LSB of F[7][7] (stays strictly within [-2048, 2047] for every signed value).
    if !params.is_mpeg1 && (sum & 1) == 0 {
        out[63] ^= 1;
    }

    out
}

/// Perform an IEEE-1180-compliant separable 2D 8×8 Inverse Discrete Cosine Transform,
/// rounding to nearest integer and saturating to `[-256, 255]` (ISO/IEC 13818-2 §7.4.5).
pub fn idct_8x8_ieee1180(freq_block: &[i16; 64]) -> [i16; 64] {
    let mut tmp = [0.0f64; 64];

    // Row pass: tmp[i][j] = sum_k C[k][j] * F[i][k]
    for i in 0..8 {
        let row = &freq_block[i * 8..i * 8 + 8];
        for j in 0..8 {
            let mut acc = 0.0f64;
            for k in 0..8 {
                acc += IDCT_COS_BASIS[k][j] * f64::from(row[k]);
            }
            tmp[i * 8 + j] = acc;
        }
    }

    // Column pass: spatial[i][j] = sum_k C[k][i] * tmp[k][j]
    let mut out = [0i16; 64];
    for j in 0..8 {
        for i in 0..8 {
            let mut acc = 0.0f64;
            for k in 0..8 {
                acc += IDCT_COS_BASIS[k][i] * tmp[k * 8 + j];
            }
            let rounded = (acc + 0.5).floor() as i32;
            out[i * 8 + j] = rounded.clamp(-256, 255) as i16;
        }
    }

    out
}

//! Static ISO/IEC 13818-2 (MPEG-2) and PlayStation 2 `IPU` lookup tables.
//!
//! Primary clean-room sources (`FETCHED`):
//! - ISO/IEC 13818-2 (MPEG-2 Video) Annex B VLC tables (B.1..B.4, B.9..B.15),
//!   Table 7-4 (default intra quantization matrix), Table 7-6 (quantiser scale),
//!   and Figures 7-2 / 7-3 (zigzag and alternate inverse scan orders).
//! - `ps2sdk` (`AFL-2.0`, `ee/mpeg/src/libmpeg_core.c`): default zigzag intra/non-intra
//!   quantization matrices (`s_QmIntra`, `s_QmNonIntra`) and `VDEC` value layouts.
//! - `Play!` (`BSD-2-Clause`, `Source/ee/IPU_*Table.cpp`) & `Play--Framework`
//!   (`BSD-2-Clause`, `src/mpeg2/*Table*.cpp`): exact `VDEC` `(bit_len << 16) | value`
//!   packing and prefix-free MPEG-2 VLC tables.

/// Sentinel run value indicating MPEG-1/2 DCT coefficient escape (`000001`).
pub const DCT_RUN_ESCAPE: u8 = 0xFF;

/// Maximum codeword length across all IPU/MPEG-2 VLC tables (`16` bits).
pub const MAX_VLC_CODE_BITS: u8 = 16;

/// Single entry in a prefix-free MPEG-2 / PS2 IPU VLC table.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct VlcEntry {
    pub code: u16,
    pub bits: u8,
    pub value: u32,
}

/// Outcome of streaming prefix-free VLC decoding.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum VlcStatus<T> {
    /// Decoded complete symbol consuming `bits` from the bitstream.
    Symbol { value: T, bits: u8 },
    /// Current buffered bits form a valid prefix of a longer symbol; refill input FIFO.
    NeedMoreBits,
    /// Bit pattern cannot match any valid codeword in the table (`ECD`).
    Invalid,
}

/// Outcome of streaming MPEG-1/2 DCT AC/DC coefficient VLC decoding.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum DctCoeffStatus {
    /// End-of-Block marker (`10` in Table 0, `0110` in Table 1).
    Eob { bits: u8 },
    /// Decoded `(run, level)` coefficient pair consuming `bits` total (including sign/escape).
    Coeff { run: u8, level: i16, bits: u8 },
    /// Incomplete codeword or escape payload; refill input FIFO without advancing cursor.
    NeedMoreBits,
    /// Invalid codeword (`ECD`).
    Invalid,
}

/// Default ISO/IEC 13818-2 Intra quantization matrix in **zigzag scan order**
/// (matching `SETIQ` stream order and `ps2sdk` `libmpeg_core.c` `s_QmIntra`, `FETCHED`).
#[rustfmt::skip]
pub const DEFAULT_INTRA_IQ_ZIGZAG: [u8; 64] = [
     8, 16, 16, 19, 16, 19, 22, 22,
    22, 22, 22, 22, 26, 24, 26, 27,
    27, 27, 26, 26, 26, 26, 27, 27,
    27, 29, 29, 29, 34, 34, 34, 29,
    29, 29, 27, 27, 29, 29, 32, 32,
    34, 34, 37, 38, 37, 35, 35, 34,
    35, 38, 38, 40, 40, 40, 48, 48,
    46, 46, 56, 56, 58, 69, 69, 83,
];

/// Default ISO/IEC 13818-2 Non-Intra quantization matrix (all `16`; `libmpeg_core.c` `s_QmNonIntra`).
pub const DEFAULT_NON_INTRA_IQ_ZIGZAG: [u8; 64] = [16; 64];

/// Linear quantiser scale table (`IPU_CTRL.QST == 0`, ISO/IEC 13818-2 Table 7-6).
#[rustfmt::skip]
pub const QUANTISER_SCALE_LINEAR: [u8; 32] = [
     0,  2,  4,  6,  8, 10, 12, 14,
    16, 18, 20, 22, 24, 26, 28, 30,
    32, 34, 36, 38, 40, 42, 44, 46,
    48, 50, 52, 54, 56, 58, 60, 62,
];

/// Non-linear quantiser scale table (`IPU_CTRL.QST == 1`, ISO/IEC 13818-2 Table 7-6).
#[rustfmt::skip]
pub const QUANTISER_SCALE_NONLINEAR: [u8; 32] = [
     0,  1,  2,  3,  4,  5,  6,  7,
     8, 10, 12, 14, 16, 18, 20, 22,
    24, 28, 32, 36, 40, 44, 48, 52,
    56, 64, 72, 80, 88, 96, 104, 112,
];

/// Zigzag inverse scan table (`IPU_CTRL.AS == 0`, ISO/IEC 13818-2 Figure 7-2).
///
/// Maps 2D raster index `r = row * 8 + col` (`0..64`) to its zigzag scan index `0..64`.
#[rustfmt::skip]
pub const INVERSE_SCAN_ZIGZAG: [u8; 64] = [
     0,  1,  5,  6, 14, 15, 27, 28,
     2,  4,  7, 13, 16, 26, 29, 42,
     3,  8, 12, 17, 25, 30, 41, 43,
     9, 11, 18, 24, 31, 40, 44, 53,
    10, 19, 23, 32, 39, 45, 52, 54,
    20, 22, 33, 38, 46, 51, 55, 60,
    21, 34, 37, 47, 50, 56, 59, 61,
    35, 36, 48, 49, 57, 58, 62, 63,
];

/// Alternate inverse scan table (`IPU_CTRL.AS == 1`, ISO/IEC 13818-2 Figure 7-3).
///
/// Maps 2D raster index `r = row * 8 + col` (`0..64`) to its alternate scan index `0..64`.
#[rustfmt::skip]
pub const INVERSE_SCAN_ALTERNATE: [u8; 64] = [
     0,  4,  6, 20, 22, 36, 38, 52,
     1,  5,  7, 21, 23, 37, 39, 53,
     2,  8, 19, 24, 34, 40, 50, 54,
     3,  9, 18, 25, 35, 41, 51, 55,
    10, 17, 26, 30, 42, 46, 56, 60,
    11, 16, 27, 31, 43, 47, 57, 61,
    12, 15, 28, 32, 44, 48, 58, 62,
    13, 14, 29, 33, 45, 49, 59, 63,
];

/// 4×4 ordered Bayer dither matrix (`-4..=+3`) applied when `DTE == 1` in `CSC`/`IDEC`/`PACK`
/// before 8-to-5-bit channel quantization (`H-IPU-03`, `GUESS`).
#[rustfmt::skip]
pub const DITHER_MATRIX_4X4: [[i16; 4]; 4] = [
    [-4,  0, -3,  1],
    [ 2, -2,  3, -1],
    [-3,  1, -4,  0],
    [ 3, -1,  2, -2],
];

/// `VDEC TBL=0`: Macroblock Address Increment (`MBAI`, ISO/IEC 13818-2 Table B.1).
///
/// Packed as `(bit_len << 16) | value`, where `1..=33` are increments, `0x22` is
/// macroblock stuffing (`0000 0001 111`), and `0x23` is macroblock escape (`+33`).
pub const MBAI_TABLE: &[VlcEntry] = &[
    VlcEntry {
        code: 0x0001,
        bits: 1,
        value: 0x0001_0001,
    },
    VlcEntry {
        code: 0x0003,
        bits: 3,
        value: 0x0003_0002,
    },
    VlcEntry {
        code: 0x0002,
        bits: 3,
        value: 0x0003_0003,
    },
    VlcEntry {
        code: 0x0003,
        bits: 4,
        value: 0x0004_0004,
    },
    VlcEntry {
        code: 0x0002,
        bits: 4,
        value: 0x0004_0005,
    },
    VlcEntry {
        code: 0x0003,
        bits: 5,
        value: 0x0005_0006,
    },
    VlcEntry {
        code: 0x0002,
        bits: 5,
        value: 0x0005_0007,
    },
    VlcEntry {
        code: 0x0007,
        bits: 7,
        value: 0x0007_0008,
    },
    VlcEntry {
        code: 0x0006,
        bits: 7,
        value: 0x0007_0009,
    },
    VlcEntry {
        code: 0x000B,
        bits: 8,
        value: 0x0008_000A,
    },
    VlcEntry {
        code: 0x000A,
        bits: 8,
        value: 0x0008_000B,
    },
    VlcEntry {
        code: 0x0009,
        bits: 8,
        value: 0x0008_000C,
    },
    VlcEntry {
        code: 0x0008,
        bits: 8,
        value: 0x0008_000D,
    },
    VlcEntry {
        code: 0x0007,
        bits: 8,
        value: 0x0008_000E,
    },
    VlcEntry {
        code: 0x0006,
        bits: 8,
        value: 0x0008_000F,
    },
    VlcEntry {
        code: 0x0017,
        bits: 10,
        value: 0x000A_0010,
    },
    VlcEntry {
        code: 0x0016,
        bits: 10,
        value: 0x000A_0011,
    },
    VlcEntry {
        code: 0x0015,
        bits: 10,
        value: 0x000A_0012,
    },
    VlcEntry {
        code: 0x0014,
        bits: 10,
        value: 0x000A_0013,
    },
    VlcEntry {
        code: 0x0013,
        bits: 10,
        value: 0x000A_0014,
    },
    VlcEntry {
        code: 0x0012,
        bits: 10,
        value: 0x000A_0015,
    },
    VlcEntry {
        code: 0x0023,
        bits: 11,
        value: 0x000B_0016,
    },
    VlcEntry {
        code: 0x0022,
        bits: 11,
        value: 0x000B_0017,
    },
    VlcEntry {
        code: 0x0021,
        bits: 11,
        value: 0x000B_0018,
    },
    VlcEntry {
        code: 0x0020,
        bits: 11,
        value: 0x000B_0019,
    },
    VlcEntry {
        code: 0x001F,
        bits: 11,
        value: 0x000B_001A,
    },
    VlcEntry {
        code: 0x001E,
        bits: 11,
        value: 0x000B_001B,
    },
    VlcEntry {
        code: 0x001D,
        bits: 11,
        value: 0x000B_001C,
    },
    VlcEntry {
        code: 0x001C,
        bits: 11,
        value: 0x000B_001D,
    },
    VlcEntry {
        code: 0x001B,
        bits: 11,
        value: 0x000B_001E,
    },
    VlcEntry {
        code: 0x001A,
        bits: 11,
        value: 0x000B_001F,
    },
    VlcEntry {
        code: 0x0019,
        bits: 11,
        value: 0x000B_0020,
    },
    VlcEntry {
        code: 0x0018,
        bits: 11,
        value: 0x000B_0021,
    },
    VlcEntry {
        code: 0x000F,
        bits: 11,
        value: 0x000B_0022,
    }, // Macroblock stuffing
    VlcEntry {
        code: 0x0008,
        bits: 11,
        value: 0x000B_0023,
    }, // Macroblock escape (+33)
];

/// `VDEC TBL=1, PCT=1`: Macroblock Type for I-pictures (ISO/IEC 13818-2 Table B.2).
pub const MBTYPE_I_TABLE: &[VlcEntry] = &[
    VlcEntry {
        code: 0x0001,
        bits: 1,
        value: 0x0001_0001,
    },
    VlcEntry {
        code: 0x0001,
        bits: 2,
        value: 0x0002_0011,
    },
];

/// `VDEC TBL=1, PCT=2`: Macroblock Type for P-pictures (ISO/IEC 13818-2 Table B.3).
pub const MBTYPE_P_TABLE: &[VlcEntry] = &[
    VlcEntry {
        code: 0x0001,
        bits: 1,
        value: 0x0001_000A,
    },
    VlcEntry {
        code: 0x0001,
        bits: 2,
        value: 0x0002_0002,
    },
    VlcEntry {
        code: 0x0001,
        bits: 3,
        value: 0x0003_0008,
    },
    VlcEntry {
        code: 0x0003,
        bits: 5,
        value: 0x0005_0001,
    },
    VlcEntry {
        code: 0x0002,
        bits: 5,
        value: 0x0005_001A,
    },
    VlcEntry {
        code: 0x0001,
        bits: 5,
        value: 0x0005_0012,
    },
    VlcEntry {
        code: 0x0001,
        bits: 6,
        value: 0x0006_0011,
    },
];

/// `VDEC TBL=1, PCT=3`: Macroblock Type for B-pictures (ISO/IEC 13818-2 Table B.4).
pub const MBTYPE_B_TABLE: &[VlcEntry] = &[
    VlcEntry {
        code: 0x0002,
        bits: 2,
        value: 0x0002_000C,
    },
    VlcEntry {
        code: 0x0003,
        bits: 2,
        value: 0x0002_000E,
    },
    VlcEntry {
        code: 0x0002,
        bits: 3,
        value: 0x0003_0004,
    },
    VlcEntry {
        code: 0x0003,
        bits: 3,
        value: 0x0003_0006,
    },
    VlcEntry {
        code: 0x0002,
        bits: 4,
        value: 0x0004_0008,
    },
    VlcEntry {
        code: 0x0003,
        bits: 4,
        value: 0x0004_000A,
    },
    VlcEntry {
        code: 0x0003,
        bits: 5,
        value: 0x0005_0001,
    },
    VlcEntry {
        code: 0x0002,
        bits: 5,
        value: 0x0005_001E,
    },
    VlcEntry {
        code: 0x0003,
        bits: 6,
        value: 0x0006_001A,
    },
    VlcEntry {
        code: 0x0002,
        bits: 6,
        value: 0x0006_0016,
    },
    VlcEntry {
        code: 0x0001,
        bits: 6,
        value: 0x0006_0011,
    },
];

/// `VDEC TBL=1, PCT=4`: Macroblock Type for MPEG-1 D-pictures (ISO/IEC 11172-2 Table B.2d).
pub const MBTYPE_D_TABLE: &[VlcEntry] = &[VlcEntry {
    code: 0x0001,
    bits: 1,
    value: 0x0001_0001,
}];

/// `VDEC TBL=2`: Motion Code (ISO/IEC 13818-2 Table B.10).
pub const MOTION_CODE_TABLE: &[VlcEntry] = &[
    VlcEntry {
        code: 0x0001,
        bits: 1,
        value: 0x0001_0000,
    },
    VlcEntry {
        code: 0x0002,
        bits: 3,
        value: 0x0003_0001,
    },
    VlcEntry {
        code: 0x0003,
        bits: 3,
        value: 0x0003_FFFF,
    },
    VlcEntry {
        code: 0x0002,
        bits: 4,
        value: 0x0004_0002,
    },
    VlcEntry {
        code: 0x0003,
        bits: 4,
        value: 0x0004_FFFE,
    },
    VlcEntry {
        code: 0x0002,
        bits: 5,
        value: 0x0005_0003,
    },
    VlcEntry {
        code: 0x0003,
        bits: 5,
        value: 0x0005_FFFD,
    },
    VlcEntry {
        code: 0x0006,
        bits: 7,
        value: 0x0007_0004,
    },
    VlcEntry {
        code: 0x0007,
        bits: 7,
        value: 0x0007_FFFC,
    },
    VlcEntry {
        code: 0x000A,
        bits: 8,
        value: 0x0008_0005,
    },
    VlcEntry {
        code: 0x000B,
        bits: 8,
        value: 0x0008_FFFB,
    },
    VlcEntry {
        code: 0x0008,
        bits: 8,
        value: 0x0008_0006,
    },
    VlcEntry {
        code: 0x0009,
        bits: 8,
        value: 0x0008_FFFA,
    },
    VlcEntry {
        code: 0x0006,
        bits: 8,
        value: 0x0008_0007,
    },
    VlcEntry {
        code: 0x0007,
        bits: 8,
        value: 0x0008_FFF9,
    },
    VlcEntry {
        code: 0x0016,
        bits: 10,
        value: 0x000A_0008,
    },
    VlcEntry {
        code: 0x0017,
        bits: 10,
        value: 0x000A_FFF8,
    },
    VlcEntry {
        code: 0x0014,
        bits: 10,
        value: 0x000A_0009,
    },
    VlcEntry {
        code: 0x0015,
        bits: 10,
        value: 0x000A_FFF7,
    },
    VlcEntry {
        code: 0x0012,
        bits: 10,
        value: 0x000A_000A,
    },
    VlcEntry {
        code: 0x0013,
        bits: 10,
        value: 0x000A_FFF6,
    },
    VlcEntry {
        code: 0x0022,
        bits: 11,
        value: 0x000B_000B,
    },
    VlcEntry {
        code: 0x0023,
        bits: 11,
        value: 0x000B_FFF5,
    },
    VlcEntry {
        code: 0x0020,
        bits: 11,
        value: 0x000B_000C,
    },
    VlcEntry {
        code: 0x0021,
        bits: 11,
        value: 0x000B_FFF4,
    },
    VlcEntry {
        code: 0x001E,
        bits: 11,
        value: 0x000B_000D,
    },
    VlcEntry {
        code: 0x001F,
        bits: 11,
        value: 0x000B_FFF3,
    },
    VlcEntry {
        code: 0x001C,
        bits: 11,
        value: 0x000B_000E,
    },
    VlcEntry {
        code: 0x001D,
        bits: 11,
        value: 0x000B_FFF2,
    },
    VlcEntry {
        code: 0x001A,
        bits: 11,
        value: 0x000B_000F,
    },
    VlcEntry {
        code: 0x001B,
        bits: 11,
        value: 0x000B_FFF1,
    },
    VlcEntry {
        code: 0x0018,
        bits: 11,
        value: 0x000B_0010,
    },
    VlcEntry {
        code: 0x0019,
        bits: 11,
        value: 0x000B_FFF0,
    },
];

/// `VDEC TBL=3`: Dual-Prime Motion Vector differential (`DMVector`, ISO/IEC 13818-2 Table B.11).
pub const DM_VECTOR_TABLE: &[VlcEntry] = &[
    VlcEntry {
        code: 0x0000,
        bits: 1,
        value: 0x0001_0000,
    },
    VlcEntry {
        code: 0x0002,
        bits: 2,
        value: 0x0002_0001,
    },
    VlcEntry {
        code: 0x0003,
        bits: 2,
        value: 0x0002_FFFF,
    },
];

/// Coded Block Pattern (`CBP`, ISO/IEC 13818-2 Table B.9, `64` entries).
pub const CBP_TABLE: &[VlcEntry] = &[
    VlcEntry {
        code: 0x0007,
        bits: 3,
        value: 60,
    },
    VlcEntry {
        code: 0x000D,
        bits: 4,
        value: 4,
    },
    VlcEntry {
        code: 0x000C,
        bits: 4,
        value: 8,
    },
    VlcEntry {
        code: 0x000B,
        bits: 4,
        value: 16,
    },
    VlcEntry {
        code: 0x000A,
        bits: 4,
        value: 32,
    },
    VlcEntry {
        code: 0x0013,
        bits: 5,
        value: 12,
    },
    VlcEntry {
        code: 0x0012,
        bits: 5,
        value: 48,
    },
    VlcEntry {
        code: 0x0011,
        bits: 5,
        value: 20,
    },
    VlcEntry {
        code: 0x0010,
        bits: 5,
        value: 40,
    },
    VlcEntry {
        code: 0x000F,
        bits: 5,
        value: 28,
    },
    VlcEntry {
        code: 0x000E,
        bits: 5,
        value: 44,
    },
    VlcEntry {
        code: 0x000D,
        bits: 5,
        value: 52,
    },
    VlcEntry {
        code: 0x000C,
        bits: 5,
        value: 56,
    },
    VlcEntry {
        code: 0x000B,
        bits: 5,
        value: 1,
    },
    VlcEntry {
        code: 0x000A,
        bits: 5,
        value: 61,
    },
    VlcEntry {
        code: 0x0009,
        bits: 5,
        value: 2,
    },
    VlcEntry {
        code: 0x0008,
        bits: 5,
        value: 62,
    },
    VlcEntry {
        code: 0x000F,
        bits: 6,
        value: 24,
    },
    VlcEntry {
        code: 0x000E,
        bits: 6,
        value: 36,
    },
    VlcEntry {
        code: 0x000D,
        bits: 6,
        value: 3,
    },
    VlcEntry {
        code: 0x000C,
        bits: 6,
        value: 63,
    },
    VlcEntry {
        code: 0x0017,
        bits: 7,
        value: 5,
    },
    VlcEntry {
        code: 0x0016,
        bits: 7,
        value: 9,
    },
    VlcEntry {
        code: 0x0015,
        bits: 7,
        value: 17,
    },
    VlcEntry {
        code: 0x0014,
        bits: 7,
        value: 33,
    },
    VlcEntry {
        code: 0x0013,
        bits: 7,
        value: 6,
    },
    VlcEntry {
        code: 0x0012,
        bits: 7,
        value: 10,
    },
    VlcEntry {
        code: 0x0011,
        bits: 7,
        value: 18,
    },
    VlcEntry {
        code: 0x0010,
        bits: 7,
        value: 34,
    },
    VlcEntry {
        code: 0x001F,
        bits: 8,
        value: 7,
    },
    VlcEntry {
        code: 0x001E,
        bits: 8,
        value: 11,
    },
    VlcEntry {
        code: 0x001D,
        bits: 8,
        value: 19,
    },
    VlcEntry {
        code: 0x001C,
        bits: 8,
        value: 35,
    },
    VlcEntry {
        code: 0x001B,
        bits: 8,
        value: 13,
    },
    VlcEntry {
        code: 0x001A,
        bits: 8,
        value: 49,
    },
    VlcEntry {
        code: 0x0019,
        bits: 8,
        value: 21,
    },
    VlcEntry {
        code: 0x0018,
        bits: 8,
        value: 41,
    },
    VlcEntry {
        code: 0x0017,
        bits: 8,
        value: 14,
    },
    VlcEntry {
        code: 0x0016,
        bits: 8,
        value: 50,
    },
    VlcEntry {
        code: 0x0015,
        bits: 8,
        value: 22,
    },
    VlcEntry {
        code: 0x0014,
        bits: 8,
        value: 42,
    },
    VlcEntry {
        code: 0x0013,
        bits: 8,
        value: 15,
    },
    VlcEntry {
        code: 0x0012,
        bits: 8,
        value: 51,
    },
    VlcEntry {
        code: 0x0011,
        bits: 8,
        value: 23,
    },
    VlcEntry {
        code: 0x0010,
        bits: 8,
        value: 43,
    },
    VlcEntry {
        code: 0x000F,
        bits: 8,
        value: 25,
    },
    VlcEntry {
        code: 0x000E,
        bits: 8,
        value: 37,
    },
    VlcEntry {
        code: 0x000D,
        bits: 8,
        value: 26,
    },
    VlcEntry {
        code: 0x000C,
        bits: 8,
        value: 38,
    },
    VlcEntry {
        code: 0x000B,
        bits: 8,
        value: 29,
    },
    VlcEntry {
        code: 0x000A,
        bits: 8,
        value: 45,
    },
    VlcEntry {
        code: 0x0009,
        bits: 8,
        value: 53,
    },
    VlcEntry {
        code: 0x0008,
        bits: 8,
        value: 57,
    },
    VlcEntry {
        code: 0x0007,
        bits: 8,
        value: 30,
    },
    VlcEntry {
        code: 0x0006,
        bits: 8,
        value: 46,
    },
    VlcEntry {
        code: 0x0005,
        bits: 8,
        value: 54,
    },
    VlcEntry {
        code: 0x0004,
        bits: 8,
        value: 58,
    },
    VlcEntry {
        code: 0x0007,
        bits: 9,
        value: 31,
    },
    VlcEntry {
        code: 0x0006,
        bits: 9,
        value: 47,
    },
    VlcEntry {
        code: 0x0005,
        bits: 9,
        value: 55,
    },
    VlcEntry {
        code: 0x0004,
        bits: 9,
        value: 59,
    },
    VlcEntry {
        code: 0x0003,
        bits: 9,
        value: 27,
    },
    VlcEntry {
        code: 0x0002,
        bits: 9,
        value: 39,
    },
    VlcEntry {
        code: 0x0001,
        bits: 9,
        value: 0,
    },
];

/// Intra DC differential size for Luminance (`Y`, ISO/IEC 13818-2 Table B.12).
pub const DC_SIZE_LUMA_TABLE: &[VlcEntry] = &[
    VlcEntry {
        code: 0x0000,
        bits: 2,
        value: 1,
    },
    VlcEntry {
        code: 0x0001,
        bits: 2,
        value: 2,
    },
    VlcEntry {
        code: 0x0004,
        bits: 3,
        value: 0,
    },
    VlcEntry {
        code: 0x0005,
        bits: 3,
        value: 3,
    },
    VlcEntry {
        code: 0x0006,
        bits: 3,
        value: 4,
    },
    VlcEntry {
        code: 0x000E,
        bits: 4,
        value: 5,
    },
    VlcEntry {
        code: 0x001E,
        bits: 5,
        value: 6,
    },
    VlcEntry {
        code: 0x003E,
        bits: 6,
        value: 7,
    },
    VlcEntry {
        code: 0x007E,
        bits: 7,
        value: 8,
    },
    VlcEntry {
        code: 0x00FE,
        bits: 8,
        value: 9,
    },
    VlcEntry {
        code: 0x01FE,
        bits: 9,
        value: 10,
    },
    VlcEntry {
        code: 0x01FF,
        bits: 9,
        value: 11,
    },
];

/// Intra DC differential size for Chrominance (`Cb`/`Cr`, ISO/IEC 13818-2 Table B.13).
pub const DC_SIZE_CHROMA_TABLE: &[VlcEntry] = &[
    VlcEntry {
        code: 0x0000,
        bits: 2,
        value: 0,
    },
    VlcEntry {
        code: 0x0001,
        bits: 2,
        value: 1,
    },
    VlcEntry {
        code: 0x0002,
        bits: 2,
        value: 2,
    },
    VlcEntry {
        code: 0x0006,
        bits: 3,
        value: 3,
    },
    VlcEntry {
        code: 0x000E,
        bits: 4,
        value: 4,
    },
    VlcEntry {
        code: 0x001E,
        bits: 5,
        value: 5,
    },
    VlcEntry {
        code: 0x003E,
        bits: 6,
        value: 6,
    },
    VlcEntry {
        code: 0x007E,
        bits: 7,
        value: 7,
    },
    VlcEntry {
        code: 0x00FE,
        bits: 8,
        value: 8,
    },
    VlcEntry {
        code: 0x01FE,
        bits: 9,
        value: 9,
    },
    VlcEntry {
        code: 0x03FE,
        bits: 10,
        value: 10,
    },
    VlcEntry {
        code: 0x03FF,
        bits: 10,
        value: 11,
    },
];

/// Shared `(run, level)` pairs indexed by `DCT_COEFF_TABLE0_VLC` and `DCT_COEFF_TABLE1_VLC`
/// (`112` entries, ISO/IEC 13818-2 Tables B.14 & B.15).
pub const DCT_RUN_LEVEL: &[(u8, i16); 112] = &[
    (0, 1),
    (1, 1),
    (0, 2),
    (2, 1),
    (0, 3),
    (3, 1),
    (4, 1),
    (1, 2),
    (5, 1),
    (6, 1),
    (7, 1),
    (0, 4),
    (2, 2),
    (8, 1),
    (9, 1),
    (DCT_RUN_ESCAPE, 0),
    (0, 5),
    (0, 6),
    (1, 3),
    (3, 2),
    (10, 1),
    (11, 1),
    (12, 1),
    (13, 1),
    (0, 7),
    (1, 4),
    (2, 3),
    (4, 2),
    (5, 2),
    (14, 1),
    (15, 1),
    (16, 1),
    (0, 8),
    (0, 9),
    (0, 10),
    (0, 11),
    (1, 5),
    (2, 4),
    (3, 3),
    (4, 3),
    (6, 2),
    (7, 2),
    (8, 2),
    (17, 1),
    (18, 1),
    (19, 1),
    (20, 1),
    (21, 1),
    (0, 12),
    (0, 13),
    (0, 14),
    (0, 15),
    (1, 6),
    (1, 7),
    (2, 5),
    (3, 4),
    (5, 3),
    (9, 2),
    (10, 2),
    (22, 1),
    (23, 1),
    (24, 1),
    (25, 1),
    (26, 1),
    (0, 16),
    (0, 17),
    (0, 18),
    (0, 19),
    (0, 20),
    (0, 21),
    (0, 22),
    (0, 23),
    (0, 24),
    (0, 25),
    (0, 26),
    (0, 27),
    (0, 28),
    (0, 29),
    (0, 30),
    (0, 31),
    (0, 32),
    (0, 33),
    (0, 34),
    (0, 35),
    (0, 36),
    (0, 37),
    (0, 38),
    (0, 39),
    (0, 40),
    (1, 8),
    (1, 9),
    (1, 10),
    (1, 11),
    (1, 12),
    (1, 13),
    (1, 14),
    (1, 15),
    (1, 16),
    (1, 17),
    (1, 18),
    (6, 3),
    (11, 2),
    (12, 2),
    (13, 2),
    (14, 2),
    (15, 2),
    (16, 2),
    (27, 1),
    (28, 1),
    (29, 1),
    (30, 1),
    (31, 1),
];

/// DCT Coefficient VLC Table 0 (ISO/IEC 13818-2 Table B.14; EOB=`10` handled separately).
pub const DCT_COEFF_TABLE0_VLC: &[VlcEntry] = &[
    VlcEntry {
        code: 0x0003,
        bits: 2,
        value: 0,
    },
    VlcEntry {
        code: 0x0003,
        bits: 3,
        value: 1,
    },
    VlcEntry {
        code: 0x0004,
        bits: 4,
        value: 2,
    },
    VlcEntry {
        code: 0x0005,
        bits: 4,
        value: 3,
    },
    VlcEntry {
        code: 0x0005,
        bits: 5,
        value: 4,
    },
    VlcEntry {
        code: 0x0007,
        bits: 5,
        value: 5,
    },
    VlcEntry {
        code: 0x0006,
        bits: 5,
        value: 6,
    },
    VlcEntry {
        code: 0x0006,
        bits: 6,
        value: 7,
    },
    VlcEntry {
        code: 0x0007,
        bits: 6,
        value: 8,
    },
    VlcEntry {
        code: 0x0005,
        bits: 6,
        value: 9,
    },
    VlcEntry {
        code: 0x0004,
        bits: 6,
        value: 10,
    },
    VlcEntry {
        code: 0x0001,
        bits: 6,
        value: 15,
    },
    VlcEntry {
        code: 0x0006,
        bits: 7,
        value: 11,
    },
    VlcEntry {
        code: 0x0004,
        bits: 7,
        value: 12,
    },
    VlcEntry {
        code: 0x0007,
        bits: 7,
        value: 13,
    },
    VlcEntry {
        code: 0x0005,
        bits: 7,
        value: 14,
    },
    VlcEntry {
        code: 0x0026,
        bits: 8,
        value: 16,
    },
    VlcEntry {
        code: 0x0021,
        bits: 8,
        value: 17,
    },
    VlcEntry {
        code: 0x0025,
        bits: 8,
        value: 18,
    },
    VlcEntry {
        code: 0x0024,
        bits: 8,
        value: 19,
    },
    VlcEntry {
        code: 0x0027,
        bits: 8,
        value: 20,
    },
    VlcEntry {
        code: 0x0023,
        bits: 8,
        value: 21,
    },
    VlcEntry {
        code: 0x0022,
        bits: 8,
        value: 22,
    },
    VlcEntry {
        code: 0x0020,
        bits: 8,
        value: 23,
    },
    VlcEntry {
        code: 0x000A,
        bits: 10,
        value: 24,
    },
    VlcEntry {
        code: 0x000C,
        bits: 10,
        value: 25,
    },
    VlcEntry {
        code: 0x000B,
        bits: 10,
        value: 26,
    },
    VlcEntry {
        code: 0x000F,
        bits: 10,
        value: 27,
    },
    VlcEntry {
        code: 0x0009,
        bits: 10,
        value: 28,
    },
    VlcEntry {
        code: 0x000E,
        bits: 10,
        value: 29,
    },
    VlcEntry {
        code: 0x000D,
        bits: 10,
        value: 30,
    },
    VlcEntry {
        code: 0x0008,
        bits: 10,
        value: 31,
    },
    VlcEntry {
        code: 0x001D,
        bits: 12,
        value: 32,
    },
    VlcEntry {
        code: 0x0018,
        bits: 12,
        value: 33,
    },
    VlcEntry {
        code: 0x0013,
        bits: 12,
        value: 34,
    },
    VlcEntry {
        code: 0x0010,
        bits: 12,
        value: 35,
    },
    VlcEntry {
        code: 0x001B,
        bits: 12,
        value: 36,
    },
    VlcEntry {
        code: 0x0014,
        bits: 12,
        value: 37,
    },
    VlcEntry {
        code: 0x001C,
        bits: 12,
        value: 38,
    },
    VlcEntry {
        code: 0x0012,
        bits: 12,
        value: 39,
    },
    VlcEntry {
        code: 0x001E,
        bits: 12,
        value: 40,
    },
    VlcEntry {
        code: 0x0015,
        bits: 12,
        value: 41,
    },
    VlcEntry {
        code: 0x0011,
        bits: 12,
        value: 42,
    },
    VlcEntry {
        code: 0x001F,
        bits: 12,
        value: 43,
    },
    VlcEntry {
        code: 0x001A,
        bits: 12,
        value: 44,
    },
    VlcEntry {
        code: 0x0019,
        bits: 12,
        value: 45,
    },
    VlcEntry {
        code: 0x0017,
        bits: 12,
        value: 46,
    },
    VlcEntry {
        code: 0x0016,
        bits: 12,
        value: 47,
    },
    VlcEntry {
        code: 0x001A,
        bits: 13,
        value: 48,
    },
    VlcEntry {
        code: 0x0019,
        bits: 13,
        value: 49,
    },
    VlcEntry {
        code: 0x0018,
        bits: 13,
        value: 50,
    },
    VlcEntry {
        code: 0x0017,
        bits: 13,
        value: 51,
    },
    VlcEntry {
        code: 0x0016,
        bits: 13,
        value: 52,
    },
    VlcEntry {
        code: 0x0015,
        bits: 13,
        value: 53,
    },
    VlcEntry {
        code: 0x0014,
        bits: 13,
        value: 54,
    },
    VlcEntry {
        code: 0x0013,
        bits: 13,
        value: 55,
    },
    VlcEntry {
        code: 0x0012,
        bits: 13,
        value: 56,
    },
    VlcEntry {
        code: 0x0011,
        bits: 13,
        value: 57,
    },
    VlcEntry {
        code: 0x0010,
        bits: 13,
        value: 58,
    },
    VlcEntry {
        code: 0x001F,
        bits: 13,
        value: 59,
    },
    VlcEntry {
        code: 0x001E,
        bits: 13,
        value: 60,
    },
    VlcEntry {
        code: 0x001D,
        bits: 13,
        value: 61,
    },
    VlcEntry {
        code: 0x001C,
        bits: 13,
        value: 62,
    },
    VlcEntry {
        code: 0x001B,
        bits: 13,
        value: 63,
    },
    VlcEntry {
        code: 0x001F,
        bits: 14,
        value: 64,
    },
    VlcEntry {
        code: 0x001E,
        bits: 14,
        value: 65,
    },
    VlcEntry {
        code: 0x001D,
        bits: 14,
        value: 66,
    },
    VlcEntry {
        code: 0x001C,
        bits: 14,
        value: 67,
    },
    VlcEntry {
        code: 0x001B,
        bits: 14,
        value: 68,
    },
    VlcEntry {
        code: 0x001A,
        bits: 14,
        value: 69,
    },
    VlcEntry {
        code: 0x0019,
        bits: 14,
        value: 70,
    },
    VlcEntry {
        code: 0x0018,
        bits: 14,
        value: 71,
    },
    VlcEntry {
        code: 0x0017,
        bits: 14,
        value: 72,
    },
    VlcEntry {
        code: 0x0016,
        bits: 14,
        value: 73,
    },
    VlcEntry {
        code: 0x0015,
        bits: 14,
        value: 74,
    },
    VlcEntry {
        code: 0x0014,
        bits: 14,
        value: 75,
    },
    VlcEntry {
        code: 0x0013,
        bits: 14,
        value: 76,
    },
    VlcEntry {
        code: 0x0012,
        bits: 14,
        value: 77,
    },
    VlcEntry {
        code: 0x0011,
        bits: 14,
        value: 78,
    },
    VlcEntry {
        code: 0x0010,
        bits: 14,
        value: 79,
    },
    VlcEntry {
        code: 0x0018,
        bits: 15,
        value: 80,
    },
    VlcEntry {
        code: 0x0017,
        bits: 15,
        value: 81,
    },
    VlcEntry {
        code: 0x0016,
        bits: 15,
        value: 82,
    },
    VlcEntry {
        code: 0x0015,
        bits: 15,
        value: 83,
    },
    VlcEntry {
        code: 0x0014,
        bits: 15,
        value: 84,
    },
    VlcEntry {
        code: 0x0013,
        bits: 15,
        value: 85,
    },
    VlcEntry {
        code: 0x0012,
        bits: 15,
        value: 86,
    },
    VlcEntry {
        code: 0x0011,
        bits: 15,
        value: 87,
    },
    VlcEntry {
        code: 0x0010,
        bits: 15,
        value: 88,
    },
    VlcEntry {
        code: 0x001F,
        bits: 15,
        value: 89,
    },
    VlcEntry {
        code: 0x001E,
        bits: 15,
        value: 90,
    },
    VlcEntry {
        code: 0x001D,
        bits: 15,
        value: 91,
    },
    VlcEntry {
        code: 0x001C,
        bits: 15,
        value: 92,
    },
    VlcEntry {
        code: 0x001B,
        bits: 15,
        value: 93,
    },
    VlcEntry {
        code: 0x001A,
        bits: 15,
        value: 94,
    },
    VlcEntry {
        code: 0x0019,
        bits: 15,
        value: 95,
    },
    VlcEntry {
        code: 0x0013,
        bits: 16,
        value: 96,
    },
    VlcEntry {
        code: 0x0012,
        bits: 16,
        value: 97,
    },
    VlcEntry {
        code: 0x0011,
        bits: 16,
        value: 98,
    },
    VlcEntry {
        code: 0x0010,
        bits: 16,
        value: 99,
    },
    VlcEntry {
        code: 0x0014,
        bits: 16,
        value: 100,
    },
    VlcEntry {
        code: 0x001A,
        bits: 16,
        value: 101,
    },
    VlcEntry {
        code: 0x0019,
        bits: 16,
        value: 102,
    },
    VlcEntry {
        code: 0x0018,
        bits: 16,
        value: 103,
    },
    VlcEntry {
        code: 0x0017,
        bits: 16,
        value: 104,
    },
    VlcEntry {
        code: 0x0016,
        bits: 16,
        value: 105,
    },
    VlcEntry {
        code: 0x0015,
        bits: 16,
        value: 106,
    },
    VlcEntry {
        code: 0x001F,
        bits: 16,
        value: 107,
    },
    VlcEntry {
        code: 0x001E,
        bits: 16,
        value: 108,
    },
    VlcEntry {
        code: 0x001D,
        bits: 16,
        value: 109,
    },
    VlcEntry {
        code: 0x001C,
        bits: 16,
        value: 110,
    },
    VlcEntry {
        code: 0x001B,
        bits: 16,
        value: 111,
    },
];

/// DCT Coefficient VLC Table 1 (ISO/IEC 13818-2 Table B.15; EOB=`0110` handled separately).
pub const DCT_COEFF_TABLE1_VLC: &[VlcEntry] = &[
    VlcEntry {
        code: 0x0002,
        bits: 2,
        value: 0,
    },
    VlcEntry {
        code: 0x0002,
        bits: 3,
        value: 1,
    },
    VlcEntry {
        code: 0x0006,
        bits: 3,
        value: 2,
    },
    VlcEntry {
        code: 0x0007,
        bits: 4,
        value: 4,
    },
    VlcEntry {
        code: 0x0005,
        bits: 5,
        value: 3,
    },
    VlcEntry {
        code: 0x0007,
        bits: 5,
        value: 5,
    },
    VlcEntry {
        code: 0x0006,
        bits: 5,
        value: 7,
    },
    VlcEntry {
        code: 0x001C,
        bits: 5,
        value: 11,
    },
    VlcEntry {
        code: 0x001D,
        bits: 5,
        value: 16,
    },
    VlcEntry {
        code: 0x0006,
        bits: 6,
        value: 6,
    },
    VlcEntry {
        code: 0x0007,
        bits: 6,
        value: 8,
    },
    VlcEntry {
        code: 0x0005,
        bits: 6,
        value: 17,
    },
    VlcEntry {
        code: 0x0004,
        bits: 6,
        value: 24,
    },
    VlcEntry {
        code: 0x0001,
        bits: 6,
        value: 15,
    },
    VlcEntry {
        code: 0x0079,
        bits: 7,
        value: 18,
    },
    VlcEntry {
        code: 0x007A,
        bits: 7,
        value: 20,
    },
    VlcEntry {
        code: 0x0007,
        bits: 7,
        value: 12,
    },
    VlcEntry {
        code: 0x0005,
        bits: 7,
        value: 13,
    },
    VlcEntry {
        code: 0x0078,
        bits: 7,
        value: 14,
    },
    VlcEntry {
        code: 0x0006,
        bits: 7,
        value: 9,
    },
    VlcEntry {
        code: 0x0004,
        bits: 7,
        value: 10,
    },
    VlcEntry {
        code: 0x007B,
        bits: 7,
        value: 32,
    },
    VlcEntry {
        code: 0x007C,
        bits: 7,
        value: 33,
    },
    VlcEntry {
        code: 0x0026,
        bits: 8,
        value: 19,
    },
    VlcEntry {
        code: 0x0021,
        bits: 8,
        value: 21,
    },
    VlcEntry {
        code: 0x0025,
        bits: 8,
        value: 22,
    },
    VlcEntry {
        code: 0x0024,
        bits: 8,
        value: 23,
    },
    VlcEntry {
        code: 0x0027,
        bits: 8,
        value: 25,
    },
    VlcEntry {
        code: 0x00FC,
        bits: 8,
        value: 26,
    },
    VlcEntry {
        code: 0x00FD,
        bits: 8,
        value: 27,
    },
    VlcEntry {
        code: 0x00FA,
        bits: 8,
        value: 48,
    },
    VlcEntry {
        code: 0x00FB,
        bits: 8,
        value: 49,
    },
    VlcEntry {
        code: 0x00FE,
        bits: 8,
        value: 50,
    },
    VlcEntry {
        code: 0x00FF,
        bits: 8,
        value: 51,
    },
    VlcEntry {
        code: 0x0023,
        bits: 8,
        value: 34,
    },
    VlcEntry {
        code: 0x0022,
        bits: 8,
        value: 35,
    },
    VlcEntry {
        code: 0x0020,
        bits: 8,
        value: 36,
    },
    VlcEntry {
        code: 0x0004,
        bits: 9,
        value: 28,
    },
    VlcEntry {
        code: 0x0005,
        bits: 9,
        value: 29,
    },
    VlcEntry {
        code: 0x0007,
        bits: 9,
        value: 30,
    },
    VlcEntry {
        code: 0x000D,
        bits: 10,
        value: 31,
    },
    VlcEntry {
        code: 0x000C,
        bits: 10,
        value: 37,
    },
    VlcEntry {
        code: 0x001C,
        bits: 12,
        value: 38,
    },
    VlcEntry {
        code: 0x0012,
        bits: 12,
        value: 39,
    },
    VlcEntry {
        code: 0x001E,
        bits: 12,
        value: 40,
    },
    VlcEntry {
        code: 0x0015,
        bits: 12,
        value: 41,
    },
    VlcEntry {
        code: 0x0011,
        bits: 12,
        value: 42,
    },
    VlcEntry {
        code: 0x001F,
        bits: 12,
        value: 43,
    },
    VlcEntry {
        code: 0x001A,
        bits: 12,
        value: 44,
    },
    VlcEntry {
        code: 0x0019,
        bits: 12,
        value: 45,
    },
    VlcEntry {
        code: 0x0017,
        bits: 12,
        value: 46,
    },
    VlcEntry {
        code: 0x0016,
        bits: 12,
        value: 47,
    },
    VlcEntry {
        code: 0x0016,
        bits: 13,
        value: 52,
    },
    VlcEntry {
        code: 0x0015,
        bits: 13,
        value: 53,
    },
    VlcEntry {
        code: 0x0014,
        bits: 13,
        value: 54,
    },
    VlcEntry {
        code: 0x0013,
        bits: 13,
        value: 55,
    },
    VlcEntry {
        code: 0x0012,
        bits: 13,
        value: 56,
    },
    VlcEntry {
        code: 0x0011,
        bits: 13,
        value: 57,
    },
    VlcEntry {
        code: 0x0010,
        bits: 13,
        value: 58,
    },
    VlcEntry {
        code: 0x001F,
        bits: 13,
        value: 59,
    },
    VlcEntry {
        code: 0x001E,
        bits: 13,
        value: 60,
    },
    VlcEntry {
        code: 0x001D,
        bits: 13,
        value: 61,
    },
    VlcEntry {
        code: 0x001C,
        bits: 13,
        value: 62,
    },
    VlcEntry {
        code: 0x001B,
        bits: 13,
        value: 63,
    },
    VlcEntry {
        code: 0x001F,
        bits: 14,
        value: 64,
    },
    VlcEntry {
        code: 0x001E,
        bits: 14,
        value: 65,
    },
    VlcEntry {
        code: 0x001D,
        bits: 14,
        value: 66,
    },
    VlcEntry {
        code: 0x001C,
        bits: 14,
        value: 67,
    },
    VlcEntry {
        code: 0x001B,
        bits: 14,
        value: 68,
    },
    VlcEntry {
        code: 0x001A,
        bits: 14,
        value: 69,
    },
    VlcEntry {
        code: 0x0019,
        bits: 14,
        value: 70,
    },
    VlcEntry {
        code: 0x0018,
        bits: 14,
        value: 71,
    },
    VlcEntry {
        code: 0x0017,
        bits: 14,
        value: 72,
    },
    VlcEntry {
        code: 0x0016,
        bits: 14,
        value: 73,
    },
    VlcEntry {
        code: 0x0015,
        bits: 14,
        value: 74,
    },
    VlcEntry {
        code: 0x0014,
        bits: 14,
        value: 75,
    },
    VlcEntry {
        code: 0x0013,
        bits: 14,
        value: 76,
    },
    VlcEntry {
        code: 0x0012,
        bits: 14,
        value: 77,
    },
    VlcEntry {
        code: 0x0011,
        bits: 14,
        value: 78,
    },
    VlcEntry {
        code: 0x0010,
        bits: 14,
        value: 79,
    },
    VlcEntry {
        code: 0x0018,
        bits: 15,
        value: 80,
    },
    VlcEntry {
        code: 0x0017,
        bits: 15,
        value: 81,
    },
    VlcEntry {
        code: 0x0016,
        bits: 15,
        value: 82,
    },
    VlcEntry {
        code: 0x0015,
        bits: 15,
        value: 83,
    },
    VlcEntry {
        code: 0x0014,
        bits: 15,
        value: 84,
    },
    VlcEntry {
        code: 0x0013,
        bits: 15,
        value: 85,
    },
    VlcEntry {
        code: 0x0012,
        bits: 15,
        value: 86,
    },
    VlcEntry {
        code: 0x0011,
        bits: 15,
        value: 87,
    },
    VlcEntry {
        code: 0x0010,
        bits: 15,
        value: 88,
    },
    VlcEntry {
        code: 0x001F,
        bits: 15,
        value: 89,
    },
    VlcEntry {
        code: 0x001E,
        bits: 15,
        value: 90,
    },
    VlcEntry {
        code: 0x001D,
        bits: 15,
        value: 91,
    },
    VlcEntry {
        code: 0x001C,
        bits: 15,
        value: 92,
    },
    VlcEntry {
        code: 0x001B,
        bits: 15,
        value: 93,
    },
    VlcEntry {
        code: 0x001A,
        bits: 15,
        value: 94,
    },
    VlcEntry {
        code: 0x0019,
        bits: 15,
        value: 95,
    },
    VlcEntry {
        code: 0x0013,
        bits: 16,
        value: 96,
    },
    VlcEntry {
        code: 0x0012,
        bits: 16,
        value: 97,
    },
    VlcEntry {
        code: 0x0011,
        bits: 16,
        value: 98,
    },
    VlcEntry {
        code: 0x0010,
        bits: 16,
        value: 99,
    },
    VlcEntry {
        code: 0x0014,
        bits: 16,
        value: 100,
    },
    VlcEntry {
        code: 0x001A,
        bits: 16,
        value: 101,
    },
    VlcEntry {
        code: 0x0019,
        bits: 16,
        value: 102,
    },
    VlcEntry {
        code: 0x0018,
        bits: 16,
        value: 103,
    },
    VlcEntry {
        code: 0x0017,
        bits: 16,
        value: 104,
    },
    VlcEntry {
        code: 0x0016,
        bits: 16,
        value: 105,
    },
    VlcEntry {
        code: 0x0015,
        bits: 16,
        value: 106,
    },
    VlcEntry {
        code: 0x001F,
        bits: 16,
        value: 107,
    },
    VlcEntry {
        code: 0x001E,
        bits: 16,
        value: 108,
    },
    VlcEntry {
        code: 0x001D,
        bits: 16,
        value: 109,
    },
    VlcEntry {
        code: 0x001C,
        bits: 16,
        value: 110,
    },
    VlcEntry {
        code: 0x001B,
        bits: 16,
        value: 111,
    },
];

/// Decode a single prefix-free codeword from `table` without consuming bits on `NeedMoreBits`/`Invalid`.
pub fn decode_vlc(
    table: &[VlcEntry],
    available_bits: u32,
    peek_msbf: impl Fn(u8) -> u32,
) -> VlcStatus<u32> {
    if available_bits == 0 {
        return VlcStatus::NeedMoreBits;
    }
    let avail = available_bits.min(u32::from(MAX_VLC_CODE_BITS)) as u8;
    let top_avail = peek_msbf(avail);
    let mut has_longer_prefix = false;

    for entry in table {
        debug_assert!(entry.bits >= 1 && entry.bits <= MAX_VLC_CODE_BITS);
        if entry.bits <= avail {
            let candidate = top_avail >> (avail - entry.bits);
            if candidate == u32::from(entry.code) {
                return VlcStatus::Symbol {
                    value: entry.value,
                    bits: entry.bits,
                };
            }
        } else {
            let prefix = u32::from(entry.code) >> (entry.bits - avail);
            if prefix == top_avail {
                has_longer_prefix = true;
            }
        }
    }

    if has_longer_prefix {
        VlcStatus::NeedMoreBits
    } else {
        VlcStatus::Invalid
    }
}

/// Atomically decode EOB or one `(run, level)` DCT coefficient from Table 0 or Table 1.
///
/// Guarantees no partial consumption: returns [`DctCoeffStatus::NeedMoreBits`] whenever
/// the full VLC + sign or escape payload (`run` + `level`) is not yet buffered.
pub fn decode_dct_coeff(
    use_table1: bool,
    is_first_non_intra: bool,
    is_mpeg1: bool,
    available_bits: u32,
    peek_msbf: impl Fn(u8) -> u32,
) -> DctCoeffStatus {
    if available_bits == 0 {
        return DctCoeffStatus::NeedMoreBits;
    }

    // Special case: first coefficient of a non-intra block (`block_index == 0`, Table 0 only).
    // ISO/IEC 13818-2 Table B.14: `1s` encodes `(run=0, level=±1)`.
    if is_first_non_intra && !use_table1 {
        if peek_msbf(1) == 1 {
            if available_bits < 2 {
                return DctCoeffStatus::NeedMoreBits;
            }
            let bits2 = peek_msbf(2);
            let level = if (bits2 & 1) != 0 { -1 } else { 1 };
            return DctCoeffStatus::Coeff {
                run: 0,
                level,
                bits: 2,
            };
        }
    } else if use_table1 {
        // Table 1 EOB is `0110` (4 bits).
        if available_bits < 4 {
            let a = available_bits as u8;
            let p = peek_msbf(a);
            if p == (0b0110u32 >> (4 - a)) {
                return DctCoeffStatus::NeedMoreBits;
            }
        } else if peek_msbf(4) == 0b0110 {
            return DctCoeffStatus::Eob { bits: 4 };
        }
    } else {
        // Table 0 EOB is `10` (2 bits).
        if available_bits < 2 {
            if peek_msbf(1) == 1 {
                return DctCoeffStatus::NeedMoreBits;
            }
        } else if peek_msbf(2) == 0b10 {
            return DctCoeffStatus::Eob { bits: 2 };
        }
    }

    let table = if use_table1 {
        DCT_COEFF_TABLE1_VLC
    } else {
        DCT_COEFF_TABLE0_VLC
    };
    let (idx, code_bits) = match decode_vlc(table, available_bits, &peek_msbf) {
        VlcStatus::Symbol { value, bits } => (value as usize, bits),
        VlcStatus::NeedMoreBits => return DctCoeffStatus::NeedMoreBits,
        VlcStatus::Invalid => return DctCoeffStatus::Invalid,
    };

    let (run, base_level) = DCT_RUN_LEVEL[idx];
    if run == DCT_RUN_ESCAPE {
        // Escape (`000001`, 6 bits) + 6-bit `run` + level (`12` bits MPEG-2 or `8`/`16` bits MPEG-1).
        if !is_mpeg1 {
            let total_bits = code_bits + 6 + 12;
            if available_bits < u32::from(total_bits) {
                return DctCoeffStatus::NeedMoreBits;
            }
            let raw = peek_msbf(total_bits);
            let esc_run = ((raw >> 12) & 0x3F) as u8;
            let raw_level = (raw & 0x0FFF) as u16;
            let signed_level = if (raw_level & 0x0800) != 0 {
                (raw_level | 0xF000) as i16
            } else {
                raw_level as i16
            };
            DctCoeffStatus::Coeff {
                run: esc_run,
                level: signed_level,
                bits: total_bits,
            }
        } else {
            let head_bits = code_bits + 6 + 8;
            if available_bits < u32::from(head_bits) {
                return DctCoeffStatus::NeedMoreBits;
            }
            let head = peek_msbf(head_bits);
            let esc_run = ((head >> 8) & 0x3F) as u8;
            let l0 = (head & 0xFF) as u8;
            if l0 == 0 || l0 == 0x80 {
                let total_bits = head_bits + 8;
                if available_bits < u32::from(total_bits) {
                    return DctCoeffStatus::NeedMoreBits;
                }
                let full = peek_msbf(total_bits);
                let l1 = (full & 0xFF) as i16;
                let signed_level = if l0 == 0 { l1 } else { l1 - 256 };
                DctCoeffStatus::Coeff {
                    run: esc_run,
                    level: signed_level,
                    bits: total_bits,
                }
            } else {
                let signed_level = i16::from(l0 as i8);
                DctCoeffStatus::Coeff {
                    run: esc_run,
                    level: signed_level,
                    bits: head_bits,
                }
            }
        }
    } else {
        let total_bits = code_bits + 1;
        if available_bits < u32::from(total_bits) {
            return DctCoeffStatus::NeedMoreBits;
        }
        let raw = peek_msbf(total_bits);
        let level = if (raw & 1) != 0 {
            -base_level
        } else {
            base_level
        };
        DctCoeffStatus::Coeff {
            run,
            level,
            bits: total_bits,
        }
    }
}

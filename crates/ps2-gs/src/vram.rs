//! 4 MB GS local memory (VRAM) and swizzled pixel addressing across all 13 PS2 formats.
//!
//! Swizzle block/column tables and page dimensions are derived from `Play!`
//! (`Source/gs/GsPixelFormats.h` and `Source/gs/GsPixelFormats.cpp`, BSD-2, FETCHED)
//! and cross-checked with `local/ps2tek/index.html` (`FETCHED`) and `ps2sdk`
//! (`common/include/gs_psm.h`, AFL-2.0, FETCHED) — see `THIRD_PARTY_NOTICES.md`
//! and `docs/HARDWARE_NOTES.md`.

/// Total size of GS local memory in bytes (`4 MiB`).
pub const VRAM_SIZE_BYTES: usize = 4 * 1024 * 1024;

/// Size of one GS eDRAM page in bytes (`8 KiB` = `2,048` 32-bit words = `32` blocks).
pub const PAGE_BYTES: usize = 8 * 1024;

/// Total number of `8 KiB` pages in 4 MiB GS local memory (`512`).
pub const VRAM_PAGES: usize = VRAM_SIZE_BYTES / PAGE_BYTES;

/// Number of `256`-byte blocks per `8 KiB` eDRAM page (`32`).
pub const BLOCKS_PER_PAGE: u32 = 32;

/// Total size of GS local memory in 32-bit words (`1,048,576` words).
pub const VRAM_WORDS: usize = VRAM_SIZE_BYTES / 4;

/// Bit mask wrapping a 32-bit word index into 4 MB VRAM (`0x000F_FFFF`).
pub const VRAM_WORD_MASK: u32 = (VRAM_WORDS as u32) - 1;

/// Compact 512-bit (`8 KiB` page-granular) bitset spanning all `512` pages of GS eDRAM.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct PageMask(pub [u64; 8]);

impl PageMask {
    pub const EMPTY: Self = Self([0; 8]);
    pub const ALL: Self = Self([u64::MAX; 8]);

    #[inline]
    pub const fn is_empty(self) -> bool {
        (self.0[0]
            | self.0[1]
            | self.0[2]
            | self.0[3]
            | self.0[4]
            | self.0[5]
            | self.0[6]
            | self.0[7])
            == 0
    }

    #[inline]
    pub fn set(&mut self, page: usize) {
        let p = page & (VRAM_PAGES - 1);
        self.0[p >> 6] |= 1u64 << (p & 63);
    }

    #[inline]
    pub fn clear(&mut self, page: usize) {
        let p = page & (VRAM_PAGES - 1);
        self.0[p >> 6] &= !(1u64 << (p & 63));
    }

    #[inline]
    pub const fn contains(self, page: usize) -> bool {
        let p = page & (VRAM_PAGES - 1);
        (self.0[p >> 6] & (1u64 << (p & 63))) != 0
    }

    #[inline]
    pub fn union_assign(&mut self, other: Self) {
        let mut i = 0usize;
        while i < 8 {
            self.0[i] |= other.0[i];
            i += 1;
        }
    }

    #[inline]
    pub const fn union(self, other: Self) -> Self {
        Self([
            self.0[0] | other.0[0],
            self.0[1] | other.0[1],
            self.0[2] | other.0[2],
            self.0[3] | other.0[3],
            self.0[4] | other.0[4],
            self.0[5] | other.0[5],
            self.0[6] | other.0[6],
            self.0[7] | other.0[7],
        ])
    }

    #[inline]
    pub const fn intersects(self, other: Self) -> bool {
        ((self.0[0] & other.0[0])
            | (self.0[1] & other.0[1])
            | (self.0[2] & other.0[2])
            | (self.0[3] & other.0[3])
            | (self.0[4] & other.0[4])
            | (self.0[5] & other.0[5])
            | (self.0[6] & other.0[6])
            | (self.0[7] & other.0[7]))
            != 0
    }

    #[inline]
    pub fn subtract_assign(&mut self, other: Self) {
        let mut i = 0usize;
        while i < 8 {
            self.0[i] &= !other.0[i];
            i += 1;
        }
    }

    #[inline]
    pub fn count_ones(self) -> u32 {
        self.0.iter().map(|w| w.count_ones()).sum()
    }

    /// Invoke `f(page_idx)` for every set bit in ascending page order (`0..512`).
    #[inline]
    pub fn for_each_page<F: FnMut(usize)>(self, mut f: F) {
        for (word_idx, &word) in self.0.iter().enumerate() {
            let mut bits = word;
            let base = word_idx * 64;
            while bits != 0 {
                let tz = bits.trailing_zeros() as usize;
                f(base + tz);
                bits &= bits - 1;
            }
        }
    }
}

/// Compute the conservative `8 KiB` page footprint touched by a `[x0..x0+width, y0..y0+height)`
/// pixel rectangle at `bp_blocks` (`256`-byte blocks) with stride `bw` (`64`-pixel units).
///
/// Handles all 13 GS [`PixelFormat`] page geometries, sub-page `bp_blocks` offsets
/// (`(bp_blocks & 31) != 0`), and `% 2048` coordinate wraparound matching [`GsVram::pixel_location`].
pub fn compute_page_mask(
    bp_blocks: u32,
    bw: u32,
    format: PixelFormat,
    x0: u32,
    y0: u32,
    width: u32,
    height: u32,
) -> PageMask {
    if width == 0 || height == 0 {
        return PageMask::EMPTY;
    }

    let (page_w, page_h) = format.page_size();
    let bw_pixels = bw.max(1) * 64;
    let pages_per_row = (bw_pixels / page_w).max(1);
    let bp_mod = bp_blocks & 0x3FFF;
    let sub_page_spill = (bp_mod & (BLOCKS_PER_PAGE - 1)) != 0;

    let x_start = x0 & 0x7FF;
    let y_start = y0 & 0x7FF;
    let w_eff = width.min(2048);
    let h_eff = height.min(2048);

    let x_ranges: [(u32, u32); 2] = if x_start + w_eff <= 2048 {
        [(x_start, x_start + w_eff - 1), (1, 0)]
    } else {
        [(x_start, 2047), (0, x_start + w_eff - 2049)]
    };
    let y_ranges: [(u32, u32); 2] = if y_start + h_eff <= 2048 {
        [(y_start, y_start + h_eff - 1), (1, 0)]
    } else {
        [(y_start, 2047), (0, y_start + h_eff - 2049)]
    };

    let mut mask = PageMask::EMPTY;
    for &(y_lo, y_hi) in &y_ranges {
        if y_lo > y_hi {
            continue;
        }
        let py_lo = y_lo / page_h;
        let py_hi = y_hi / page_h;
        for &(x_lo, x_hi) in &x_ranges {
            if x_lo > x_hi {
                continue;
            }
            let px_lo = x_lo / page_w;
            let px_hi = x_hi / page_w;
            for py in py_lo..=py_hi {
                let row_page = py * pages_per_row;
                for px in px_lo..=px_hi {
                    let page_num = px + row_page;
                    let start_block = bp_mod.wrapping_add(page_num.wrapping_mul(BLOCKS_PER_PAGE));
                    let page_a = ((start_block / BLOCKS_PER_PAGE) as usize) & (VRAM_PAGES - 1);
                    mask.set(page_a);
                    if sub_page_spill {
                        mask.set((page_a + 1) & (VRAM_PAGES - 1));
                    }
                }
            }
        }
    }

    mask
}

/// GS pixel storage format (`PSM` field in `FRAME`, `BITBLTBUF`, `TEX0`, `DISPFB`).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum PixelFormat {
    Psmct32 = 0x00,
    Psmct24 = 0x01,
    Psmct16 = 0x02,
    Psmct16s = 0x0A,
    Psmt8 = 0x13,
    Psmt4 = 0x14,
    Psmt8h = 0x1B,
    Psmt4hl = 0x24,
    Psmt4hh = 0x2C,
    Psmz32 = 0x30,
    Psmz24 = 0x31,
    Psmz16 = 0x32,
    Psmz16s = 0x3A,
}

impl PixelFormat {
    /// Decode a 6-bit GS `PSM` value into [`PixelFormat`].
    #[inline]
    pub const fn from_raw(raw: u8) -> Option<Self> {
        match raw & 0x3F {
            0x00 => Some(Self::Psmct32),
            0x01 => Some(Self::Psmct24),
            0x02 => Some(Self::Psmct16),
            0x0A => Some(Self::Psmct16s),
            0x13 => Some(Self::Psmt8),
            0x14 => Some(Self::Psmt4),
            0x1B => Some(Self::Psmt8h),
            0x24 => Some(Self::Psmt4hl),
            0x2C => Some(Self::Psmt4hh),
            0x30 => Some(Self::Psmz32),
            0x31 => Some(Self::Psmz24),
            0x32 => Some(Self::Psmz16),
            0x3A => Some(Self::Psmz16s),
            _ => None,
        }
    }

    /// Decode a 4-bit `ZBUF.PSM` value (`0=PSMZ32`, `1=PSMZ24`, `2=PSMZ16`, `0xA=PSMZ16S`).
    #[inline]
    pub const fn from_zbuf_raw(raw: u8) -> Option<Self> {
        Self::from_raw((raw & 0x0F) | 0x30)
    }

    /// Bits per pixel carried by transfers and rasterizer outputs for this format.
    #[inline]
    pub const fn bpp(self) -> u8 {
        match self {
            Self::Psmct32 | Self::Psmz32 => 32,
            Self::Psmct24 | Self::Psmz24 => 24,
            Self::Psmct16 | Self::Psmct16s | Self::Psmz16 | Self::Psmz16s => 16,
            Self::Psmt8 | Self::Psmt8h => 8,
            Self::Psmt4 | Self::Psmt4hl | Self::Psmt4hh => 4,
        }
    }

    /// Page dimensions `(width, height)` in pixels (`8192` bytes per page).
    #[inline]
    pub const fn page_size(self) -> (u32, u32) {
        match self {
            Self::Psmct32
            | Self::Psmct24
            | Self::Psmt8h
            | Self::Psmt4hl
            | Self::Psmt4hh
            | Self::Psmz32
            | Self::Psmz24 => (64, 32),
            Self::Psmct16 | Self::Psmct16s | Self::Psmz16 | Self::Psmz16s => (64, 64),
            Self::Psmt8 => (128, 64),
            Self::Psmt4 => (128, 128),
        }
    }

    /// Storage bits per pixel in 4 MB GS eDRAM (derived from 8192-byte page dimensions).
    ///
    /// Differs from [`Self::bpp`] for 24-bit and upper-byte shared formats (`PSMCT24`, `PSMZ24`,
    /// `PSMT8H`, `PSMT4HL`, `PSMT4HH`) that occupy 32-bit storage words inside `64x32` pages.
    #[inline]
    pub const fn storage_bpp(self) -> u32 {
        let (pw, ph) = self.page_size();
        (8192 * 8) / (pw * ph)
    }
}

/// Physical location of a single pixel inside [`GsVram::words`].
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct PixelLocation {
    pub word_index: usize,
    pub bit_shift: u8,
    pub mask: u32,
}

// Swizzle tables derived from `Play!` (`Source/gs/GsPixelFormats.h`, BSD-2, FETCHED).

#[rustfmt::skip]
const BLOCK_32: [[u16; 8]; 4] = [
    [ 0,  1,  4,  5, 16, 17, 20, 21],
    [ 2,  3,  6,  7, 18, 19, 22, 23],
    [ 8,  9, 12, 13, 24, 25, 28, 29],
    [10, 11, 14, 15, 26, 27, 30, 31],
];

#[rustfmt::skip]
const BLOCK_Z32: [[u16; 8]; 4] = [
    [24, 25, 28, 29,  8,  9, 12, 13],
    [26, 27, 30, 31, 10, 11, 14, 15],
    [16, 17, 20, 21,  0,  1,  4,  5],
    [18, 19, 22, 23,  2,  3,  6,  7],
];

#[rustfmt::skip]
const COL_32: [[u16; 8]; 2] = [
    [0, 1, 4, 5,  8,  9, 12, 13],
    [2, 3, 6, 7, 10, 11, 14, 15],
];

#[rustfmt::skip]
const BLOCK_16: [[u16; 4]; 8] = [
    [ 0,  2,  8, 10],
    [ 1,  3,  9, 11],
    [ 4,  6, 12, 14],
    [ 5,  7, 13, 15],
    [16, 18, 24, 26],
    [17, 19, 25, 27],
    [20, 22, 28, 30],
    [21, 23, 29, 31],
];

#[rustfmt::skip]
const BLOCK_16S: [[u16; 4]; 8] = [
    [ 0,  2, 16, 18],
    [ 1,  3, 17, 19],
    [ 8, 10, 24, 26],
    [ 9, 11, 25, 27],
    [ 4,  6, 20, 22],
    [ 5,  7, 21, 23],
    [12, 14, 28, 30],
    [13, 15, 29, 31],
];

#[rustfmt::skip]
const BLOCK_Z16: [[u16; 4]; 8] = [
    [24, 26, 16, 18],
    [25, 27, 17, 19],
    [28, 30, 20, 22],
    [29, 31, 21, 23],
    [ 8, 10,  0,  2],
    [ 9, 11,  1,  3],
    [12, 14,  4,  6],
    [13, 15,  5,  7],
];

#[rustfmt::skip]
const BLOCK_Z16S: [[u16; 4]; 8] = [
    [24, 26,  8, 10],
    [25, 27,  9, 11],
    [16, 18,  0,  2],
    [17, 19,  1,  3],
    [28, 30, 12, 14],
    [29, 31, 13, 15],
    [20, 22,  4,  6],
    [21, 23,  5,  7],
];

#[rustfmt::skip]
const COL_16: [[u16; 16]; 2] = [
    [0, 2, 8, 10, 16, 18, 24, 26, 1, 3,  9, 11, 17, 19, 25, 27],
    [4, 6, 12, 14, 20, 22, 28, 30, 5, 7, 13, 15, 21, 23, 29, 31],
];

#[rustfmt::skip]
const T8_WORD_TABLE: [[[u16; 8]; 2]; 2] = [
    [
        [0, 1, 4, 5,  8,  9, 12, 13],
        [2, 3, 6, 7, 10, 11, 14, 15],
    ],
    [
        [ 8,  9, 12, 13, 0, 1, 4, 5],
        [10, 11, 14, 15, 2, 3, 6, 7],
    ],
];

const fn build_lut_32(blocks: &[[u16; 8]; 4]) -> [u16; 2048] {
    let mut lut = [0u16; 2048];
    let mut y = 0usize;
    while y < 32 {
        let mut x = 0usize;
        while x < 64 {
            let block = blocks[y / 8][x / 8];
            let bx = x % 8;
            let by = y % 8;
            let col = (by / 2) as u16;
            let word = COL_32[by % 2][bx];
            lut[y * 64 + x] = block * 64 + col * 16 + word;
            x += 1;
        }
        y += 1;
    }
    lut
}

const fn build_lut_16(blocks: &[[u16; 4]; 8]) -> [u16; 4096] {
    let mut lut = [0u16; 4096];
    let mut y = 0usize;
    while y < 64 {
        let mut x = 0usize;
        while x < 64 {
            let block = blocks[y / 8][x / 16];
            let bx = x % 16;
            let by = y % 8;
            let col = (by / 2) as u16;
            let hw = COL_16[by % 2][bx];
            lut[y * 64 + x] = block * 128 + col * 32 + hw;
            x += 1;
        }
        y += 1;
    }
    lut
}

const fn build_lut_t8() -> [u16; 8192] {
    let mut lut = [0u16; 8192];
    let mut y = 0usize;
    while y < 64 {
        let mut x = 0usize;
        while x < 128 {
            let block = BLOCK_32[y / 16][x / 16];
            let bx = x % 16;
            let by = y % 16;
            let col = (by / 4) as u16;
            let cy = by % 4;
            let tbl = ((cy & 2) >> 1) ^ ((col as usize) & 1);
            let byte = (((bx & 8) >> 2) + ((cy & 2) >> 1)) as u16;
            let word = T8_WORD_TABLE[tbl][cy & 1][bx & 7];
            lut[y * 128 + x] = block * 256 + col * 64 + word * 4 + byte;
            x += 1;
        }
        y += 1;
    }
    lut
}

const fn build_lut_t4() -> [u16; 16384] {
    let mut lut = [0u16; 16384];
    let mut y = 0usize;
    while y < 128 {
        let mut x = 0usize;
        while x < 128 {
            let block = BLOCK_16[y / 16][x / 32];
            let bx = x % 32;
            let by = y % 16;
            let col = (by / 4) as u16;
            let cy = by % 4;
            let tbl = ((cy & 2) >> 1) ^ ((col as usize) & 1);
            let nibble = (((bx & 0x18) + ((cy & 2) << 1)) >> 2) as u16;
            let word = T8_WORD_TABLE[tbl][cy & 1][bx & 7];
            lut[y * 128 + x] = block * 512 + col * 128 + word * 8 + nibble;
            x += 1;
        }
        y += 1;
    }
    lut
}

static LUT_CT32: [u16; 2048] = build_lut_32(&BLOCK_32);
static LUT_Z32: [u16; 2048] = build_lut_32(&BLOCK_Z32);
static LUT_CT16: [u16; 4096] = build_lut_16(&BLOCK_16);
static LUT_CT16S: [u16; 4096] = build_lut_16(&BLOCK_16S);
static LUT_Z16: [u16; 4096] = build_lut_16(&BLOCK_Z16);
static LUT_Z16S: [u16; 4096] = build_lut_16(&BLOCK_Z16S);
static LUT_T8: [u16; 8192] = build_lut_t8();
static LUT_T4: [u16; 16384] = build_lut_t4();

/// 4 MB GS local memory backed by 32-bit little-endian words (`[u32; 1_048_576]`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GsVram {
    pub words: Box<[u32]>,
}

impl Default for GsVram {
    fn default() -> Self {
        Self::new()
    }
}

impl GsVram {
    /// Allocate zero-initialized 4 MB GS local memory once.
    pub fn new() -> Self {
        Self {
            words: vec![0u32; VRAM_WORDS].into_boxed_slice(),
        }
    }

    /// Zero all 4 MB of VRAM in place without reallocating.
    pub fn clear(&mut self) {
        self.words.fill(0);
    }

    /// Serialize the full 4 MB swizzled eDRAM into `dst` (little-endian).
    ///
    /// Returns `false` without mutating `dst` if `dst.len() != VRAM_SIZE_BYTES`.
    pub fn write_bytes_to(&self, dst: &mut [u8]) -> bool {
        if dst.len() != VRAM_SIZE_BYTES {
            return false;
        }
        for (&word, chunk) in self.words.iter().zip(dst.as_chunks_mut::<4>().0) {
            *chunk = word.to_le_bytes();
        }
        true
    }

    /// Load a full 4 MB swizzled eDRAM snapshot from `src` (little-endian).
    ///
    /// Returns `false` without mutating VRAM if `src.len() != VRAM_SIZE_BYTES`.
    pub fn load_bytes(&mut self, src: &[u8]) -> bool {
        if src.len() != VRAM_SIZE_BYTES {
            return false;
        }
        for (dst_word, chunk) in self.words.iter_mut().zip(src.as_chunks::<4>().0) {
            *dst_word = u32::from_le_bytes(*chunk);
        }
        true
    }

    /// Compute the word address, bit shift, and field mask for pixel `(x, y)` in a buffer at
    /// `bp_blocks` (`256`-byte / `64`-word blocks) with buffer width `bw` (`64`-pixel units).
    ///
    /// Coordinates wrap modulo `2048` on caller/transfer paths, and VRAM word indices wrap
    /// modulo `1,048,576` (`VRAM_WORD_MASK`).
    #[inline]
    pub fn pixel_location(
        format: PixelFormat,
        bp_blocks: u32,
        bw: u32,
        x: u32,
        y: u32,
    ) -> PixelLocation {
        let (page_w, page_h) = format.page_size();
        // `G-001` (`docs/GS_GUESSES.md`): clamp `bw` so `bw == 0` (and `bw == 1` under 128-px pages)
        // never collapses rows to `pages_per_row == 0`.
        let bw_pixels = bw.max(1) * 64;
        let pages_per_row = (bw_pixels / page_w).max(1);
        let page_num = (x / page_w) + (y / page_h) * pages_per_row;
        let page_base_word = bp_blocks
            .wrapping_mul(64)
            .wrapping_add(page_num.wrapping_mul(2048));
        let px = (x % page_w) as usize;
        let py = (y % page_h) as usize;

        match format {
            PixelFormat::Psmct32 | PixelFormat::Psmz32 => {
                let lut = if matches!(format, PixelFormat::Psmct32) {
                    &LUT_CT32
                } else {
                    &LUT_Z32
                };
                let word_off = u32::from(lut[py * 64 + px]);
                PixelLocation {
                    word_index: (page_base_word.wrapping_add(word_off) & VRAM_WORD_MASK) as usize,
                    bit_shift: 0,
                    mask: 0xFFFF_FFFF,
                }
            }
            PixelFormat::Psmct24 | PixelFormat::Psmz24 => {
                let lut = if matches!(format, PixelFormat::Psmct24) {
                    &LUT_CT32
                } else {
                    &LUT_Z32
                };
                let word_off = u32::from(lut[py * 64 + px]);
                PixelLocation {
                    word_index: (page_base_word.wrapping_add(word_off) & VRAM_WORD_MASK) as usize,
                    bit_shift: 0,
                    mask: 0x00FF_FFFF,
                }
            }
            PixelFormat::Psmt8h => {
                let word_off = u32::from(LUT_CT32[py * 64 + px]);
                PixelLocation {
                    word_index: (page_base_word.wrapping_add(word_off) & VRAM_WORD_MASK) as usize,
                    bit_shift: 24,
                    mask: 0xFF,
                }
            }
            PixelFormat::Psmt4hl => {
                let word_off = u32::from(LUT_CT32[py * 64 + px]);
                PixelLocation {
                    word_index: (page_base_word.wrapping_add(word_off) & VRAM_WORD_MASK) as usize,
                    bit_shift: 24,
                    mask: 0xF,
                }
            }
            PixelFormat::Psmt4hh => {
                let word_off = u32::from(LUT_CT32[py * 64 + px]);
                PixelLocation {
                    word_index: (page_base_word.wrapping_add(word_off) & VRAM_WORD_MASK) as usize,
                    bit_shift: 28,
                    mask: 0xF,
                }
            }
            PixelFormat::Psmct16
            | PixelFormat::Psmct16s
            | PixelFormat::Psmz16
            | PixelFormat::Psmz16s => {
                let lut = match format {
                    PixelFormat::Psmct16 => &LUT_CT16,
                    PixelFormat::Psmct16s => &LUT_CT16S,
                    PixelFormat::Psmz16 => &LUT_Z16,
                    _ => &LUT_Z16S,
                };
                let hw_off = u32::from(lut[py * 64 + px]);
                PixelLocation {
                    word_index: (page_base_word.wrapping_add(hw_off >> 1) & VRAM_WORD_MASK)
                        as usize,
                    bit_shift: ((hw_off & 1) * 16) as u8,
                    mask: 0xFFFF,
                }
            }
            PixelFormat::Psmt8 => {
                let byte_off = u32::from(LUT_T8[py * 128 + px]);
                PixelLocation {
                    word_index: (page_base_word.wrapping_add(byte_off >> 2) & VRAM_WORD_MASK)
                        as usize,
                    bit_shift: ((byte_off & 3) * 8) as u8,
                    mask: 0xFF,
                }
            }
            PixelFormat::Psmt4 => {
                let nibble_off = u32::from(LUT_T4[py * 128 + px]);
                PixelLocation {
                    word_index: (page_base_word.wrapping_add(nibble_off >> 3) & VRAM_WORD_MASK)
                        as usize,
                    bit_shift: ((nibble_off & 7) * 4) as u8,
                    mask: 0xF,
                }
            }
        }
    }

    /// Read a raw unexpanded pixel value (low bits aligned to bit 0) at `(x, y)`.
    #[inline]
    pub fn read_pixel_raw(
        &self,
        format: PixelFormat,
        bp_blocks: u32,
        bw: u32,
        x: u32,
        y: u32,
    ) -> u32 {
        let loc = Self::pixel_location(format, bp_blocks, bw, x, y);
        (self.words[loc.word_index] >> loc.bit_shift) & loc.mask
    }

    /// Write a raw pixel value (low bits aligned to bit 0) at `(x, y)`, preserving bits outside
    /// `format`'s bit range (e.g., bits `24..=31` during `PSMCT24` writes and neighboring nibbles/bytes).
    #[inline]
    pub fn write_pixel_raw(
        &mut self,
        format: PixelFormat,
        bp_blocks: u32,
        bw: u32,
        x: u32,
        y: u32,
        value: u32,
    ) {
        let loc = Self::pixel_location(format, bp_blocks, bw, x, y);
        let clear_mask = !(loc.mask << loc.bit_shift);
        let word = self.words[loc.word_index];
        self.words[loc.word_index] = (word & clear_mask) | ((value & loc.mask) << loc.bit_shift);
    }

    /// Convenience helper using `FRAME.FBP` / `DISPFB.FBP` (`2048`-word / `8192`-byte page index).
    #[inline]
    pub fn read_page_pixel_raw(
        &self,
        format: PixelFormat,
        fbp: u32,
        fbw: u32,
        x: u32,
        y: u32,
    ) -> u32 {
        self.read_pixel_raw(format, fbp * 32, fbw, x, y)
    }

    /// Convenience helper using `FRAME.FBP` (`2048`-word / `8192`-byte page index).
    #[inline]
    pub fn write_page_pixel_raw(
        &mut self,
        format: PixelFormat,
        fbp: u32,
        fbw: u32,
        x: u32,
        y: u32,
        value: u32,
    ) {
        self.write_pixel_raw(format, fbp * 32, fbw, x, y, value);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_page_bijective(format: PixelFormat) {
        let (pw, ph) = format.page_size();
        let total = (pw * ph) as usize;
        let mut seen = vec![false; total];

        for y in 0..ph {
            for x in 0..pw {
                let loc = GsVram::pixel_location(format, 0, 2, x, y);
                let unit = match format.bpp() {
                    32 | 24 => loc.word_index,
                    16 => (loc.word_index * 2) + usize::from(loc.bit_shift / 16),
                    8 => (loc.word_index * 4) + usize::from(loc.bit_shift / 8),
                    4 => (loc.word_index * 8) + usize::from(loc.bit_shift / 4),
                    _ => unreachable!(),
                };
                assert!(
                    unit < total,
                    "{format:?} unit {unit} >= {total} at ({x}, {y})"
                );
                assert!(
                    !seen[unit],
                    "{format:?} collision at unit {unit} ({x}, {y})"
                );
                seen[unit] = true;
            }
        }
        assert!(
            seen.into_iter().all(|v| v),
            "{format:?} missed slots in page"
        );
    }

    #[test]
    fn page_swizzle_is_100_percent_bijective_for_all_base_formats() {
        for fmt in [
            PixelFormat::Psmct32,
            PixelFormat::Psmz32,
            PixelFormat::Psmct16,
            PixelFormat::Psmct16s,
            PixelFormat::Psmz16,
            PixelFormat::Psmz16s,
            PixelFormat::Psmt8,
            PixelFormat::Psmt4,
        ] {
            assert_page_bijective(fmt);
        }
    }

    #[test]
    fn hand_computed_swizzle_addresses_match_block_and_column_tables() {
        // PSMCT32 at (x=9, y=3): block (bx_idx=1, by_idx=0) => BLOCK_32[0][1] = 1 -> word 64;
        // inside block: bx=1, by=3 => col=1 -> +16; COL_32[1][1] = 3 -> word 64+16+3 = 83.
        let loc32 = GsVram::pixel_location(PixelFormat::Psmct32, 0, 1, 9, 3);
        assert_eq!(loc32.word_index, 83);
        assert_eq!(loc32.bit_shift, 0);

        // PSMZ32 at (x=0, y=0): BLOCK_Z32[0][0] = 24 -> word 24*64 = 1536.
        let loc_z32 = GsVram::pixel_location(PixelFormat::Psmz32, 0, 1, 0, 0);
        assert_eq!(loc_z32.word_index, 24 * 64);

        // PSMCT16S at (x=32, y=8): block (bx_idx=2, by_idx=1) => BLOCK_16S[1][2] = 17 -> hw 17*128 = 2176 -> word 1088.
        let loc_16s = GsVram::pixel_location(PixelFormat::Psmct16s, 0, 1, 32, 8);
        assert_eq!(loc_16s.word_index, 17 * 64);
        assert_eq!(loc_16s.bit_shift, 0);

        // Second page on row 1 (bw=2 => 128 px wide, 2 pages/row for PSMCT32): (x=65, y=34) ->
        // page_num = 1 + 1*2 = 3 -> page_base_word = 3 * 2048 = 6144;
        // in page: (1, 2) -> block 0, col 1, COL_32[0][1] = 1 -> word = 6144 + 16 + 1 = 6161.
        let loc_p3 = GsVram::pixel_location(PixelFormat::Psmct32, 0, 2, 65, 34);
        assert_eq!(loc_p3.word_index, 6161);
    }

    #[test]
    fn psm24_and_high_upper_byte_formats_preserve_other_bitfields() {
        let mut vram = GsVram::new();
        // Write a full 32-bit word via PSMCT32 first.
        vram.write_pixel_raw(PixelFormat::Psmct32, 0, 1, 5, 7, 0xAB12_3456);
        assert_eq!(vram.read_pixel_raw(PixelFormat::Psmt8h, 0, 1, 5, 7), 0xAB);
        assert_eq!(vram.read_pixel_raw(PixelFormat::Psmt4hl, 0, 1, 5, 7), 0xB);
        assert_eq!(vram.read_pixel_raw(PixelFormat::Psmt4hh, 0, 1, 5, 7), 0xA);

        // Writing PSMCT24 must preserve bits 24..31 (0xAB).
        vram.write_pixel_raw(PixelFormat::Psmct24, 0, 1, 5, 7, 0xFF99_8877);
        assert_eq!(
            vram.read_pixel_raw(PixelFormat::Psmct32, 0, 1, 5, 7),
            0xAB99_8877
        );
        assert_eq!(
            vram.read_pixel_raw(PixelFormat::Psmct24, 0, 1, 5, 7),
            0x0099_8877
        );

        // Writing PSMT4HL updates bits 24..27 only; PSMT4HH updates bits 28..31 only.
        vram.write_pixel_raw(PixelFormat::Psmt4hl, 0, 1, 5, 7, 0x3);
        assert_eq!(
            vram.read_pixel_raw(PixelFormat::Psmct32, 0, 1, 5, 7),
            0xA399_8877
        );
        vram.write_pixel_raw(PixelFormat::Psmt4hh, 0, 1, 5, 7, 0x7);
        assert_eq!(
            vram.read_pixel_raw(PixelFormat::Psmct32, 0, 1, 5, 7),
            0x7399_8877
        );

        // Writing PSMT8H updates bits 24..31 while preserving low 24 RGB bits.
        vram.write_pixel_raw(PixelFormat::Psmt8h, 0, 1, 5, 7, 0xE1);
        assert_eq!(
            vram.read_pixel_raw(PixelFormat::Psmct32, 0, 1, 5, 7),
            0xE199_8877
        );
    }

    #[test]
    fn vram_wraps_at_4mb_boundary_and_sub_page_block_offsets() {
        let mut vram = GsVram::new();
        // Last block pointer inside 4 MB is 16383 (0x3FFF * 64 words = 0xFFFC0); adding page 1 (+2048) wraps!
        vram.write_pixel_raw(PixelFormat::Psmct32, 16384, 1, 0, 0, 0xDEAD_BEEF);
        assert_eq!(
            vram.read_pixel_raw(PixelFormat::Psmct32, 0, 1, 0, 0),
            0xDEAD_BEEF
        );

        // Block-aligned base pointer (bp = 1 => +64 words) isolates sub-page CLUTs cleanly.
        vram.write_pixel_raw(PixelFormat::Psmct32, 1, 1, 0, 0, 0x1122_3344);
        assert_eq!(vram.words[64], 0x1122_3344);
    }

    #[test]
    fn page_mask_covers_exact_pixel_locations_across_formats_subpage_and_wrap() {
        // 1. Page-aligned 320x240 PSMCT32 at FBP=0, FBW=5 (5 pages wide x 8 pages tall = 40 pages).
        let fb_mask = compute_page_mask(0, 5, PixelFormat::Psmct32, 0, 0, 320, 240);
        assert_eq!(fb_mask.count_ones(), 40);
        for p in 0..40 {
            assert!(fb_mask.contains(p), "missing page {p}");
        }
        assert!(!fb_mask.contains(40));

        // 2. Non-page-aligned bp_blocks = 31 (block 31 of page 0) must mark both page 0 and page 1,
        //    and wrap cleanly from page 511 -> page 0 when bp_blocks = 16383.
        let spill = compute_page_mask(31, 1, PixelFormat::Psmct32, 0, 0, 16, 16);
        assert!(spill.contains(0) && spill.contains(1));
        assert_eq!(spill.count_ones(), 2);

        let wrap_end = compute_page_mask(16_383, 1, PixelFormat::Psmct32, 0, 0, 8, 8);
        assert!(wrap_end.contains(511) && wrap_end.contains(0));
        assert_eq!(wrap_end.count_ones(), 2);

        // 3. Exhaustive check across all 13 formats with % 2048 coordinate wraparound (2046, 2047) 4x4:
        let all_formats = [
            PixelFormat::Psmct32,
            PixelFormat::Psmct24,
            PixelFormat::Psmct16,
            PixelFormat::Psmct16s,
            PixelFormat::Psmt8,
            PixelFormat::Psmt4,
            PixelFormat::Psmt8h,
            PixelFormat::Psmt4hl,
            PixelFormat::Psmt4hh,
            PixelFormat::Psmz32,
            PixelFormat::Psmz24,
            PixelFormat::Psmz16,
            PixelFormat::Psmz16s,
        ];
        for fmt in all_formats {
            let bp = 17u32; // unaligned block base
            let bw = 2u32;
            let mask = compute_page_mask(bp, bw, fmt, 2046, 2047, 4, 4);
            for dy in 0..4u32 {
                for dx in 0..4u32 {
                    let x = (2046 + dx) & 0x7FF;
                    let y = (2047 + dy) & 0x7FF;
                    let loc = GsVram::pixel_location(fmt, bp, bw, x, y);
                    let page = loc.word_index / 2048;
                    assert!(
                        mask.contains(page),
                        "{fmt:?} missed wrapped pixel ({x},{y}) -> page {page}"
                    );
                }
            }
        }
    }
}

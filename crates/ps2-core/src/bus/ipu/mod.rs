//! Emotion Engine Image Processing Unit (`IPU`) MPEG-1/MPEG-2 Hardware Decoder
//! (`0x1000_2000..=0x1000_203F`, `0x1000_7000`, `0x1000_7010`).
//!
//! Primary clean-room sources (`FETCHED`):
//! - `local/ps2tek/index.html` (`#iomaps` L136–137, `#ipu` L2935–3094): register layouts,
//!   `IPU_CMD` read quirk, `IPU_BP` (`BP`/`IFC`/`FP`), `IPU_TOP` busy bit 63, and `0x00..=0x09`
//!   command encodings (`BCLR`, `IDEC`, `BDEC`, `VDEC`, `FDEC`, `SETIQ`, `SETVQ`, `CSC`, `PACK`, `SETTH`).
//! - `ps2sdk` (`AFL-2.0`, `common/include/ee_regs.h`, `ee/mpeg/src/libmpeg_core.c`): writable
//!   `IPU_CTRL.PCT[26:24]`, `(ifc + fp) * 128 - bp` rollback invariant, zigzag `SETIQ` matrix order,
//!   `0x30`-QWC `BDEC` output, and `VDEC`/`FDEC` bit ordering.
//! - `Play!` (`BSD-2-Clause`, `Source/ee/IPU.{h,cpp}`, `IPU_*Table.cpp`) & `Play--Framework`
//!   (`BSD-2-Clause`, `src/mpeg2/*`, `src/idct/IEEE1180.cpp`): command state machines, `TH0`/`TH1`
//!   RGB alpha thresholding, and MPEG-2 VLC/IDCT tables.
//! - ISO/IEC 13818-2 (MPEG-2 Video): Annex B VLCs, §7.2.1 intra DC predictor reset on `MBAI > 1`,
//!   §7.4.1–§7.4.5 inverse scan, dequantization, MPEG-2 `block[63]` mismatch control, and IEEE-1180 IDCT.

pub mod csc;
pub mod idct;
pub mod tables;

use ps2_common::Reg128;

use self::csc::{csc_macroblock_420, pack_macroblock};
use self::idct::{dequantize_and_inverse_scan, idct_8x8_ieee1180, DequantParams};
use self::tables::{
    decode_dct_coeff, decode_vlc, DctCoeffStatus, VlcStatus, CBP_TABLE, DC_SIZE_CHROMA_TABLE,
    DC_SIZE_LUMA_TABLE, DEFAULT_INTRA_IQ_ZIGZAG, DEFAULT_NON_INTRA_IQ_ZIGZAG, DM_VECTOR_TABLE,
    MBAI_TABLE, MBTYPE_B_TABLE, MBTYPE_D_TABLE, MBTYPE_I_TABLE, MBTYPE_P_TABLE, MOTION_CODE_TABLE,
};

/// Capacity of `IPU_in_FIFO` (`0x1000_7010`) in bytes (`8` quadwords = `128` bytes; `ps2tek` L2968).
pub const IPU_IN_FIFO_BYTES: usize = 128;

/// Capacity of `IPU_out_FIFO` (`0x1000_7000`) in bytes (`8` quadwords = `128` bytes; `ps2tek` L2969).
pub const IPU_OUT_FIFO_BYTES: usize = 128;

/// Writable configuration bitmask in `IPU_CTRL` (`IDP[17:16]`, `AS[20]`, `IVF[21]`, `QST[22]`,
/// `MP1[23]`, and `PCT[26:24]`; verified against `ps2sdk` `libmpeg_core.c` L613 & `Play!` `IPU.cpp` L277).
const IPU_CTRL_WRITABLE_MASK: u32 = 0x07F3_0000;

/// Explicit upper bound on state-machine substeps per [`IpuUnit::step`] invocation.
const MAX_IPU_SUBSTEPS_PER_STEP: usize = 512;

/// Explicit upper bound on macroblocks decoded in a single `IDEC` slice command.
const MAX_IDEC_MACROBLOCKS_PER_SLICE: u16 = 4096;

/// Explicit upper bound on consecutive `MBAI` stuffing / escape symbols per macroblock.
const MAX_MBAI_ESCAPES_PER_MB: u16 = 256;

/// Explicit upper bound on consecutive `0x00` stuffing bytes before a `0x000001` start code.
const MAX_START_CODE_ZERO_BYTES: u16 = 1024;

/// Result of writing to `IPU_CMD` (`0x1000_2000`).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum IpuCmdOutcome {
    /// Command completed immediately (caller raises `IntcFlags::IPU`).
    Completed,
    /// Command is executing incrementally and waiting on `in_fifo` / `out_fifo` progress.
    Pending,
    /// Unknown/reserved opcode (`0x0A..=0x0F`); caller records fail-fast error.
    UnimplementedOpcode(u8),
}

/// Result of one [`IpuUnit::step`] call.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum IpuStepResult {
    /// No active command (`BUSY == 0`).
    Idle,
    /// Made progress or paused waiting for input/output FIFO service (`BUSY == 1`).
    InProgress { progressed: bool },
    /// Active command finished (either normally or with `ECD`/`SCD`); caller raises `IntcFlags::IPU`.
    Completed,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum BdecPhase {
    SkipFb,
    ReadCbp,
    BeginBlock { block_idx: u8 },
    ReadIntraDcSize { block_idx: u8 },
    ReadIntraDcDiff { block_idx: u8, size: u8 },
    ReadCoeffs { block_idx: u8, coeff_idx: u8 },
    FlushOut { qwc_idx: u8 },
    Done,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
struct BdecState {
    fb: u8,
    qsc: u8,
    dt: bool,
    dcr: bool,
    mbi: bool,
    standalone: bool,
    cbp: u8,
    phase: BdecPhase,
}

impl BdecState {
    const fn new(fb: u8, qsc: u8, dt: bool, dcr: bool, mbi: bool, standalone: bool) -> Self {
        Self {
            fb,
            qsc,
            dt,
            dcr,
            mbi,
            standalone,
            cbp: 0,
            phase: BdecPhase::SkipFb,
        }
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum IdecPhase {
    SkipFb,
    ReadMbType,
    ReadDctType,
    ReadQsc,
    DecodeMacroblock(BdecState),
    FlushCsc { byte_offset: u16, total_bytes: u16 },
    CheckEndOrNextMb,
    ValidateStartCode,
    ReadMbIncrement,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
struct IdecState {
    fb: u8,
    qsc: u8,
    dtd: bool,
    sgn: bool,
    dte: bool,
    ofm_rgb16: bool,
    dt: bool,
    mb_type: u8,
    mb_count: u16,
    reset_dc_next: bool,
    mbai_accum: u32,
    mbai_escape_steps: u16,
    zero_scan_steps: u16,
    phase: IdecPhase,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum MacroblockStreamPhase {
    ReadInput { bytes_read: u16 },
    FlushOutput { byte_offset: u16, total_bytes: u16 },
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
struct CscState {
    mb_remaining: u16,
    dte: bool,
    ofm_rgb16: bool,
    phase: MacroblockStreamPhase,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
struct PackState {
    mb_remaining: u16,
    dte: bool,
    ofm_rgb16: bool,
    phase: MacroblockStreamPhase,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum ActiveCommand {
    Idle,
    Vdec {
        fb: u8,
        table: u8,
        skipped_fb: bool,
    },
    Fdec {
        fb: u8,
        skipped_fb: bool,
    },
    SetIq {
        fb: u8,
        is_non_intra: bool,
        skipped_fb: bool,
        byte_idx: u8,
    },
    SetVq {
        entry_idx: u8,
    },
    Bdec(BdecState),
    Idec(IdecState),
    Csc(CscState),
    Pack(PackState),
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum SubstepOutcome {
    Continue,
    Stalled,
    Completed,
    Error,
}

/// Emotion Engine `IPU` state (`0x1000_2000..=0x1000_203F`, `0x1000_7000`, `0x1000_7010`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct IpuUnit {
    /// Writable config bits in `IPU_CTRL` (`IDP`, `AS`, `IVF`, `QST`, `MP1`, `PCT`).
    pub ctrl_config: u32,
    /// Input FIFO quadword count (`IFC`, `0..=8`).
    pub ifc: u8,
    /// Output FIFO quadword count (`OFC`, `0..=8`).
    pub ofc: u8,
    /// Coded Block Pattern (`CBP`, 6 bits).
    pub cbp: u8,
    /// Error Code Detected (`ECD`, bit 14 of `IPU_CTRL`).
    pub ecd: bool,
    /// Start Code Detected (`SCD`, bit 15 of `IPU_CTRL`).
    pub scd: bool,
    /// Bit pointer within the current 128-bit input quadword (`BP`, `0..=127`).
    pub bp: u8,
    /// Internal input FIFO buffer count (`FP`, `0..=2`).
    pub fp: u8,
    /// `SETTH` threshold 0 (`TH0`, 9 bits).
    pub th0: u16,
    /// `SETTH` threshold 1 (`TH1`, 9 bits).
    pub th1: u16,
    /// Last 32-bit `FDEC`/`VDEC` result returned by `IPU_CMD[31:0]`.
    pub cmd_result: u32,
    /// Whether `IPU_CMD[31:0]` returns `cmd_result` (`true` after `VDEC`/`FDEC`) or live `top_word`.
    last_cmd_writes_result: bool,
    /// `IPU` command busy flag (`IPU_CTRL.31` & `IPU_CMD.63`).
    pub busy: bool,
    /// Next 32 MSBF bits staged for `IPU_TOP` (`0x1000_2030`).
    pub top_word: u32,
    /// Number of valid bits currently buffered in the input FIFO (`< 32` => `IPU_TOP.63 = 1`).
    pub in_fifo_bits: u32,
    /// 8-QWC (`128`-byte) bounded ring buffer backing `0x1000_7010` (`IPU_in_FIFO`).
    in_fifo: [u8; IPU_IN_FIFO_BYTES],
    in_fifo_head: u8,
    in_fifo_len: u8,
    /// 8-QWC (`128`-byte) bounded ring buffer backing `0x1000_7000` (`IPU_out_FIFO`).
    out_fifo: [u8; IPU_OUT_FIFO_BYTES],
    out_fifo_head: u8,
    out_fifo_len: u8,
    /// Intra quantization matrix in zigzag scan order (`SETIQ` with `IQM == 0`, 64 bytes).
    pub intra_iq: [u8; 64],
    /// Non-intra quantization matrix in zigzag scan order (`SETIQ` with `IQM == 1`, 64 bytes).
    pub non_intra_iq: [u8; 64],
    /// Vector quantization 16-entry RGB5551 CLUT (`SETVQ`, 32 bytes).
    pub vq_clut: [u16; 16],
    /// Intra DC predictors for Y (`0`), Cb (`1`), and Cr (`2`).
    pub dc_pred: [i16; 3],
    /// Active incremental command state machine.
    active_cmd: ActiveCommand,
    /// Inline 6-block (`Y0..Y3`, `Cb`, `Cr`) 8×8 DCT / IDCT workspace (`BDEC` / `IDEC`).
    work_blocks: [[i16; 64]; 6],
    /// Inline input macroblock staging buffer (`384` B YCbCr for `CSC`/`IDEC`, `1024` B RGBA32 for `PACK`).
    work_in_mb: [u8; 1024],
    /// Inline output macroblock staging buffer (`1024` B `RGB32`, `512` B `RGB16`, or `128` B `INDX4`).
    work_out_mb: [u8; 1024],
}

impl Default for IpuUnit {
    fn default() -> Self {
        Self::new()
    }
}

impl IpuUnit {
    pub const fn new() -> Self {
        Self {
            ctrl_config: 0,
            ifc: 0,
            ofc: 0,
            cbp: 0,
            ecd: false,
            scd: false,
            bp: 0,
            fp: 0,
            th0: 0,
            th1: 0,
            cmd_result: 0,
            last_cmd_writes_result: false,
            busy: false,
            top_word: 0,
            in_fifo_bits: 0,
            in_fifo: [0; IPU_IN_FIFO_BYTES],
            in_fifo_head: 0,
            in_fifo_len: 0,
            out_fifo: [0; IPU_OUT_FIFO_BYTES],
            out_fifo_head: 0,
            out_fifo_len: 0,
            intra_iq: DEFAULT_INTRA_IQ_ZIGZAG,
            non_intra_iq: DEFAULT_NON_INTRA_IQ_ZIGZAG,
            vq_clut: [0; 16],
            dc_pred: [0; 3],
            active_cmd: ActiveCommand::Idle,
            work_blocks: [[0; 64]; 6],
            work_in_mb: [0; 1024],
            work_out_mb: [0; 1024],
        }
    }

    /// Current Picture Type (`IPU_CTRL.PCT[26:24]`: `1=I`, `2=P`, `3=B`, `4=D`).
    #[inline(always)]
    pub const fn pct(&self) -> u8 {
        ((self.ctrl_config >> 24) & 0x07) as u8
    }

    /// Current Intra DC Precision (`IPU_CTRL.IDP[17:16]`: `0=8-bit`, `1=9-bit`, `2=10-bit`).
    #[inline(always)]
    pub const fn dc_precision(&self) -> u8 {
        ((self.ctrl_config >> 16) & 0x03) as u8
    }

    /// Alternate scan enable (`IPU_CTRL.AS`, bit 20).
    #[inline(always)]
    pub const fn alternate_scan(&self) -> bool {
        (self.ctrl_config & (1 << 20)) != 0
    }

    /// Intra VLC format (`IPU_CTRL.IVF`, bit 21: `0=Table 0`, `1=Table 1`).
    #[inline(always)]
    pub const fn intra_vlc_format(&self) -> bool {
        (self.ctrl_config & (1 << 21)) != 0
    }

    /// Non-linear quantiser scale select (`IPU_CTRL.QST`, bit 22: `0=Linear`, `1=Non-linear`).
    #[inline(always)]
    pub const fn nonlinear_qst(&self) -> bool {
        (self.ctrl_config & (1 << 22)) != 0
    }

    /// MPEG-1 bitstream mode (`IPU_CTRL.MP1`, bit 23: `0=MPEG-2`, `1=MPEG-1`).
    #[inline(always)]
    pub const fn is_mpeg1(&self) -> bool {
        (self.ctrl_config & (1 << 23)) != 0
    }

    /// Number of free 128-bit quadword slots in `IPU_in_FIFO` (`0..=8`).
    #[inline(always)]
    pub const fn in_fifo_free_qwc(&self) -> u8 {
        ((IPU_IN_FIFO_BYTES - (self.in_fifo_len as usize)) / 16) as u8
    }

    /// Number of complete 128-bit quadwords buffered in `IPU_out_FIFO` (`0..=8`).
    #[inline(always)]
    pub const fn out_fifo_qwc(&self) -> u8 {
        self.out_fifo_len / 16
    }

    /// Number of free 128-bit quadword slots in `IPU_out_FIFO` (`0..=8`).
    #[inline(always)]
    pub const fn out_fifo_free_qwc(&self) -> u8 {
        ((IPU_OUT_FIFO_BYTES - (self.out_fifo_len as usize)) / 16) as u8
    }

    #[inline]
    fn clear_in_fifo(&mut self, new_bp: u8) {
        self.in_fifo_head = 0;
        self.in_fifo_len = 0;
        self.bp = new_bp & 0x7F;
        self.refresh_fifo_metrics();
    }

    #[inline]
    fn clear_out_fifo(&mut self) {
        self.out_fifo_head = 0;
        self.out_fifo_len = 0;
        self.ofc = 0;
    }

    #[inline]
    fn peek_bits_msbf(&self, count: u8) -> u32 {
        debug_assert!((1..=32).contains(&count));
        debug_assert!(u32::from(count) <= self.in_fifo_bits);
        let start_byte = usize::from(self.bp >> 3);
        let bit_in_byte = usize::from(self.bp & 7);
        let bytes_needed = (bit_in_byte + usize::from(count)).div_ceil(8);
        debug_assert!(bytes_needed <= 5);
        let mut acc = 0u64;
        for i in 0..bytes_needed {
            let idx = (usize::from(self.in_fifo_head) + start_byte + i) % IPU_IN_FIFO_BYTES;
            acc = (acc << 8) | u64::from(self.in_fifo[idx]);
        }
        let total_bits = bytes_needed * 8;
        let shift = total_bits - bit_in_byte - usize::from(count);
        let mask = if count == 32 {
            u32::MAX
        } else {
            (1u32 << count) - 1
        };
        ((acc >> shift) as u32) & mask
    }

    #[inline]
    fn consume_bits(&mut self, bits: u8) {
        if bits == 0 {
            return;
        }
        debug_assert!(u32::from(bits) <= self.in_fifo_bits);
        let mut new_bp = u16::from(self.bp) + u16::from(bits);
        while new_bp >= 128 && self.in_fifo_len >= 16 {
            self.in_fifo_head = ((usize::from(self.in_fifo_head) + 16) % IPU_IN_FIFO_BYTES) as u8;
            self.in_fifo_len -= 16;
            new_bp -= 128;
        }
        debug_assert!(new_bp < 128);
        self.bp = new_bp as u8;
        self.refresh_fifo_metrics();
    }

    #[inline]
    fn refresh_fifo_metrics(&mut self) {
        debug_assert!(usize::from(self.in_fifo_len) <= IPU_IN_FIFO_BYTES);
        debug_assert!(usize::from(self.out_fifo_len) <= IPU_OUT_FIFO_BYTES);
        let len = usize::from(self.in_fifo_len);
        let rem_qwc = len.div_ceil(16).min(8) as u8;
        if self.bp != 0 && rem_qwc > 0 {
            self.fp = 1;
            self.ifc = rem_qwc - 1;
        } else {
            self.fp = 0;
            self.ifc = rem_qwc;
        }
        self.ofc = (usize::from(self.out_fifo_len) / 16).min(8) as u8;
        self.in_fifo_bits = (len as u32)
            .saturating_mul(8)
            .saturating_sub(u32::from(self.bp));
        self.top_word = if self.in_fifo_bits == 0 {
            0
        } else {
            let n = self.in_fifo_bits.min(32) as u8;
            self.peek_bits_msbf(n) << (32 - n)
        };
    }

    /// Push raw bytes into the 8-QWC (`128`-byte) `IPU_in_FIFO` (`0x1000_7010`).
    #[inline]
    pub fn push_in_fifo_bytes(&mut self, bytes: &[u8]) {
        let free = IPU_IN_FIFO_BYTES.saturating_sub(usize::from(self.in_fifo_len));
        let count = bytes.len().min(free);
        let mut tail =
            (usize::from(self.in_fifo_head) + usize::from(self.in_fifo_len)) % IPU_IN_FIFO_BYTES;
        for &b in &bytes[..count] {
            self.in_fifo[tail] = b;
            tail = (tail + 1) % IPU_IN_FIFO_BYTES;
        }
        self.in_fifo_len += count as u8;
        self.refresh_fifo_metrics();
    }

    /// Push one 128-bit quadword written to `0x1000_7010` (`IPU_in_FIFO`) or via EE DMAC Ch 4.
    #[inline]
    pub fn push_in_fifo_qwc(&mut self, qwc: Reg128) {
        self.push_in_fifo_bytes(&qwc.as_u128().to_le_bytes());
    }

    /// Push a 64-bit doubleword written to `0x1000_7010` (`IPU_in_FIFO`).
    #[inline]
    pub fn push_in_fifo_u64(&mut self, val: u64) {
        self.push_in_fifo_bytes(&val.to_le_bytes());
    }

    /// Push a 32-bit word written to `0x1000_7010` (`IPU_in_FIFO`).
    #[inline]
    pub fn push_in_fifo_u32(&mut self, val: u32) {
        self.push_in_fifo_bytes(&val.to_le_bytes());
    }

    #[inline]
    fn push_out_fifo_qwc(&mut self, bytes: &[u8; 16]) -> bool {
        if usize::from(self.out_fifo_len) + 16 > IPU_OUT_FIFO_BYTES {
            return false;
        }
        let mut tail =
            (usize::from(self.out_fifo_head) + usize::from(self.out_fifo_len)) % IPU_OUT_FIFO_BYTES;
        for &b in bytes {
            self.out_fifo[tail] = b;
            tail = (tail + 1) % IPU_OUT_FIFO_BYTES;
        }
        self.out_fifo_len += 16;
        self.ofc = (usize::from(self.out_fifo_len) / 16).min(8) as u8;
        true
    }

    /// Pop one 128-bit quadword from `IPU_out_FIFO` (`0x1000_7000`, EE `LQ` or DMAC Ch 3 `fromIPU`).
    #[inline]
    pub fn pop_out_fifo_qwc(&mut self) -> Option<Reg128> {
        if self.out_fifo_len < 16 {
            return None;
        }
        let mut bytes = [0u8; 16];
        for slot in &mut bytes {
            *slot = self.out_fifo[usize::from(self.out_fifo_head)];
            self.out_fifo_head = ((usize::from(self.out_fifo_head) + 1) % IPU_OUT_FIFO_BYTES) as u8;
        }
        self.out_fifo_len -= 16;
        self.ofc = (usize::from(self.out_fifo_len) / 16).min(8) as u8;
        Some(Reg128::from_u128(u128::from_le_bytes(bytes)))
    }

    /// Pop a 64-bit doubleword from `IPU_out_FIFO` (`0x1000_7000`, EE `LD`).
    #[inline]
    pub fn pop_out_fifo_u64(&mut self) -> u64 {
        if self.out_fifo_len < 8 {
            return 0;
        }
        let mut bytes = [0u8; 8];
        for slot in &mut bytes {
            *slot = self.out_fifo[usize::from(self.out_fifo_head)];
            self.out_fifo_head = ((usize::from(self.out_fifo_head) + 1) % IPU_OUT_FIFO_BYTES) as u8;
        }
        self.out_fifo_len -= 8;
        self.ofc = (usize::from(self.out_fifo_len) / 16).min(8) as u8;
        u64::from_le_bytes(bytes)
    }

    /// Pop a 32-bit word from `IPU_out_FIFO` (`0x1000_7000`, EE `LW`).
    #[inline]
    pub fn pop_out_fifo_u32(&mut self) -> u32 {
        if self.out_fifo_len < 4 {
            return 0;
        }
        let mut bytes = [0u8; 4];
        for slot in &mut bytes {
            *slot = self.out_fifo[usize::from(self.out_fifo_head)];
            self.out_fifo_head = ((usize::from(self.out_fifo_head) + 1) % IPU_OUT_FIFO_BYTES) as u8;
        }
        self.out_fifo_len -= 4;
        self.ofc = (usize::from(self.out_fifo_len) / 16).min(8) as u8;
        u32::from_le_bytes(bytes)
    }

    /// Read 64-bit `IPU_CMD` (`0x1000_2000`). Strictly pure `&self`.
    ///
    /// Honors the PS2 hardware quirk (`ps2tek` L2963 & `Play!` `IPU.cpp` L153): when the last
    /// command was neither `FDEC` nor `VDEC`, `[31:0]` exposes the top 32 MSBF bits of `in_fifo`.
    #[inline(always)]
    pub const fn read_cmd64(&self) -> u64 {
        let lo = if self.last_cmd_writes_result {
            self.cmd_result
        } else {
            self.top_word
        };
        (lo as u64) | ((self.busy as u64) << 63)
    }

    /// Read 32-bit `IPU_CTRL` (`0x1000_2010`). Strictly pure `&self`.
    #[inline(always)]
    pub const fn read_ctrl(&self) -> u32 {
        (self.ifc as u32 & 0x0F)
            | (((self.ofc as u32) & 0x0F) << 4)
            | (((self.cbp as u32) & 0x3F) << 8)
            | ((self.ecd as u32) << 14)
            | ((self.scd as u32) << 15)
            | (self.ctrl_config & IPU_CTRL_WRITABLE_MASK)
            | ((self.busy as u32) << 31)
    }

    /// Read 32-bit `IPU_BP` (`0x1000_2020`). Strictly pure `&self`.
    #[inline(always)]
    pub const fn read_bp(&self) -> u32 {
        (self.bp as u32 & 0x7F)
            | (((self.ifc as u32) & 0x0F) << 8)
            | (((self.fp as u32) & 0x03) << 16)
    }

    /// Read 64-bit `IPU_TOP` (`0x1000_2030`). Strictly pure `&self`.
    #[inline(always)]
    pub const fn read_top64(&self) -> u64 {
        let top_busy = self.busy || self.in_fifo_bits < 32;
        let lo = if self.busy { 0 } else { self.top_word };
        (lo as u64) | ((top_busy as u64) << 63)
    }

    /// Read a 32-bit register within `0x1000_2000..=0x1000_203F`. Strictly pure `&self`.
    #[inline]
    pub const fn read32(&self, paddr: u32) -> u32 {
        match paddr & 0x3C {
            0x00 => self.read_cmd64() as u32,
            0x04 => (self.read_cmd64() >> 32) as u32,
            0x10 => self.read_ctrl(),
            0x20 => self.read_bp(),
            0x30 => self.read_top64() as u32,
            0x34 => (self.read_top64() >> 32) as u32,
            _ => 0,
        }
    }

    /// Read a 64-bit register within `0x1000_2000..=0x1000_203F`. Strictly pure `&self`.
    #[inline]
    pub const fn read64(&self, paddr: u32) -> u64 {
        match paddr & 0x38 {
            0x00 => self.read_cmd64(),
            0x10 => self.read_ctrl() as u64,
            0x20 => self.read_bp() as u64,
            0x30 => self.read_top64(),
            _ => 0,
        }
    }

    /// Write `IPU_CTRL` (`0x1000_2010`).
    ///
    /// Returns `true` if `RST` (bit 30) interrupted an executing command and should assert
    /// EE `IntcFlags::IPU` (`ps2tek` `#ipu` L2995, `FETCHED`).
    #[inline]
    pub fn write_ctrl(&mut self, val: u32) -> bool {
        self.ctrl_config = val & IPU_CTRL_WRITABLE_MASK;
        if (val & (1 << 30)) != 0 {
            let was_busy = self.busy;
            self.clear_in_fifo(0);
            self.clear_out_fifo();
            self.cbp = 0;
            self.ecd = false;
            self.scd = false;
            self.th0 = 0;
            self.th1 = 0;
            self.dc_pred = [0; 3];
            self.busy = false;
            self.last_cmd_writes_result = false;
            self.active_cmd = ActiveCommand::Idle;
            return was_busy;
        }
        false
    }

    /// Write `IPU_CMD` (`0x1000_2000`, lower 32 bits carry `[31:28]` opcode and `[27:0]` option).
    pub fn write_cmd(&mut self, val: u32) -> IpuCmdOutcome {
        let opcode = ((val >> 28) & 0x0F) as u8;
        let opt = val & 0x0FFF_FFFF;
        self.ecd = false;
        self.scd = false;

        match opcode {
            // `0x00` `BCLR`: Clear input FIFO and set bit pointer `BP = opt & 0x7F` (`ps2tek` L3020).
            0x00 => {
                self.clear_in_fifo((opt & 0x7F) as u8);
                self.last_cmd_writes_result = false;
                self.active_cmd = ActiveCommand::Idle;
                self.busy = false;
                IpuCmdOutcome::Completed
            }
            // `0x01` `IDEC`: Intra-only macroblock slice decoder (`ps2tek` L3025–3035).
            0x01 => {
                self.last_cmd_writes_result = false;
                self.active_cmd = ActiveCommand::Idec(IdecState {
                    fb: (opt & 0x3F) as u8,
                    qsc: ((opt >> 16) & 0x1F) as u8,
                    dtd: (opt & (1 << 24)) != 0,
                    sgn: (opt & (1 << 25)) != 0,
                    dte: (opt & (1 << 26)) != 0,
                    ofm_rgb16: (opt & (1 << 27)) != 0,
                    dt: false,
                    mb_type: 0,
                    mb_count: 0,
                    reset_dc_next: true,
                    mbai_accum: 0,
                    mbai_escape_steps: 0,
                    zero_scan_steps: 0,
                    phase: IdecPhase::SkipFb,
                });
                self.busy = true;
                self.initial_step_outcome()
            }
            // `0x02` `BDEC`: Macroblock decode (`ps2tek` L3036–3047).
            0x02 => {
                self.last_cmd_writes_result = false;
                self.active_cmd = ActiveCommand::Bdec(BdecState::new(
                    (opt & 0x3F) as u8,
                    ((opt >> 16) & 0x1F) as u8,
                    (opt & (1 << 25)) != 0,
                    (opt & (1 << 26)) != 0,
                    (opt & (1 << 27)) != 0,
                    true,
                ));
                self.busy = true;
                self.initial_step_outcome()
            }
            // `0x03` `VDEC`: Variable-length decode (`ps2tek` L3048–3056).
            0x03 => {
                self.last_cmd_writes_result = true;
                self.active_cmd = ActiveCommand::Vdec {
                    fb: (opt & 0x3F) as u8,
                    table: ((opt >> 26) & 0x03) as u8,
                    skipped_fb: false,
                };
                self.busy = true;
                self.initial_step_outcome()
            }
            // `0x04` `FDEC`: Fixed-length advance + 32-bit peek (`ps2tek` L3057–3060).
            0x04 => {
                self.last_cmd_writes_result = true;
                self.active_cmd = ActiveCommand::Fdec {
                    fb: (opt & 0x3F) as u8,
                    skipped_fb: false,
                };
                self.busy = true;
                self.initial_step_outcome()
            }
            // `0x05` `SETIQ`: Load 64-byte Intra (`IQM=0`) or Non-Intra (`IQM=1`) IQ matrix.
            0x05 => {
                self.last_cmd_writes_result = false;
                self.active_cmd = ActiveCommand::SetIq {
                    fb: (opt & 0x3F) as u8,
                    is_non_intra: (opt & (1 << 27)) != 0,
                    skipped_fb: false,
                    byte_idx: 0,
                };
                self.busy = true;
                self.initial_step_outcome()
            }
            // `0x06` `SETVQ`: Load 16-entry LE RGB5551 VQ CLUT (`32` bytes).
            0x06 => {
                self.last_cmd_writes_result = false;
                self.active_cmd = ActiveCommand::SetVq { entry_idx: 0 };
                self.busy = true;
                self.initial_step_outcome()
            }
            // `0x07` `CSC`: Color space conversion (`MBC` 4:2:0 YCbCr -> RGB32/RGB16).
            0x07 => {
                self.last_cmd_writes_result = false;
                let mb_count = (opt & 0x7FF) as u16;
                if mb_count == 0 {
                    self.active_cmd = ActiveCommand::Idle;
                    self.busy = false;
                    return IpuCmdOutcome::Completed;
                }
                self.active_cmd = ActiveCommand::Csc(CscState {
                    mb_remaining: mb_count,
                    dte: (opt & (1 << 26)) != 0,
                    ofm_rgb16: (opt & (1 << 27)) != 0,
                    phase: MacroblockStreamPhase::ReadInput { bytes_read: 0 },
                });
                self.busy = true;
                self.initial_step_outcome()
            }
            // `0x08` `PACK`: RGBA32 -> INDX4 (`OFM=0`) or RGB16 (`OFM=1`) conversion.
            0x08 => {
                self.last_cmd_writes_result = false;
                let mb_count = (opt & 0x7FF) as u16;
                if mb_count == 0 {
                    self.active_cmd = ActiveCommand::Idle;
                    self.busy = false;
                    return IpuCmdOutcome::Completed;
                }
                self.active_cmd = ActiveCommand::Pack(PackState {
                    mb_remaining: mb_count,
                    dte: (opt & (1 << 26)) != 0,
                    ofm_rgb16: (opt & (1 << 27)) != 0,
                    phase: MacroblockStreamPhase::ReadInput { bytes_read: 0 },
                });
                self.busy = true;
                self.initial_step_outcome()
            }
            // `0x09` `SETTH`: Set `TH0[8:0]` and `TH1[24:16]` alpha thresholds (`ps2tek` L3088).
            0x09 => {
                self.th0 = (opt & 0x1FF) as u16;
                self.th1 = ((opt >> 16) & 0x1FF) as u16;
                self.last_cmd_writes_result = false;
                self.active_cmd = ActiveCommand::Idle;
                self.busy = false;
                IpuCmdOutcome::Completed
            }
            other => IpuCmdOutcome::UnimplementedOpcode(other),
        }
    }

    #[inline]
    fn initial_step_outcome(&mut self) -> IpuCmdOutcome {
        match self.step() {
            IpuStepResult::Completed | IpuStepResult::Idle => IpuCmdOutcome::Completed,
            IpuStepResult::InProgress { .. } => IpuCmdOutcome::Pending,
        }
    }

    /// Return `true` if an active `IPU` command can currently advance without additional FIFO I/O.
    pub fn can_step(&self) -> bool {
        if !self.busy {
            return false;
        }
        match self.active_cmd {
            ActiveCommand::Idle => false,
            ActiveCommand::Vdec { fb, skipped_fb, .. } => {
                if !skipped_fb {
                    self.in_fifo_bits >= u32::from(fb)
                } else {
                    self.in_fifo_bits > 0
                }
            }
            ActiveCommand::Fdec { fb, skipped_fb } => {
                if !skipped_fb {
                    self.in_fifo_bits >= u32::from(fb)
                } else {
                    self.in_fifo_bits >= 32
                }
            }
            ActiveCommand::SetIq { fb, skipped_fb, .. } => {
                if !skipped_fb {
                    self.in_fifo_bits >= u32::from(fb)
                } else {
                    self.in_fifo_bits >= 8
                }
            }
            ActiveCommand::SetVq { .. } => self.in_fifo_bits >= 16,
            ActiveCommand::Bdec(ref b) => self.bdec_can_step(b),
            ActiveCommand::Idec(ref idec) => match idec.phase {
                IdecPhase::SkipFb => self.in_fifo_bits >= u32::from(idec.fb),
                IdecPhase::ReadMbType | IdecPhase::ReadMbIncrement => self.in_fifo_bits > 0,
                IdecPhase::ReadDctType => !idec.dtd || self.in_fifo_bits >= 1,
                IdecPhase::ReadQsc => (idec.mb_type & 0x10) == 0 || self.in_fifo_bits >= 5,
                IdecPhase::DecodeMacroblock(ref b) => self.bdec_can_step(b),
                IdecPhase::FlushCsc { .. } => self.out_fifo_free_qwc() > 0,
                IdecPhase::CheckEndOrNextMb => self.in_fifo_bits >= 8,
                IdecPhase::ValidateStartCode => self.in_fifo_bits >= 24,
            },
            ActiveCommand::Csc(ref s) => match s.phase {
                MacroblockStreamPhase::ReadInput { .. } => self.in_fifo_bits >= 8,
                MacroblockStreamPhase::FlushOutput { .. } => self.out_fifo_free_qwc() > 0,
            },
            ActiveCommand::Pack(ref s) => match s.phase {
                MacroblockStreamPhase::ReadInput { .. } => self.in_fifo_bits >= 8,
                MacroblockStreamPhase::FlushOutput { .. } => self.out_fifo_free_qwc() > 0,
            },
        }
    }

    #[inline]
    fn bdec_can_step(&self, b: &BdecState) -> bool {
        match b.phase {
            BdecPhase::SkipFb => self.in_fifo_bits >= u32::from(b.fb),
            BdecPhase::ReadCbp => b.mbi || self.in_fifo_bits > 0,
            BdecPhase::BeginBlock { .. } | BdecPhase::Done => true,
            BdecPhase::ReadIntraDcSize { .. } | BdecPhase::ReadCoeffs { .. } => {
                self.in_fifo_bits > 0
            }
            BdecPhase::ReadIntraDcDiff { size, .. } => self.in_fifo_bits >= u32::from(size),
            BdecPhase::FlushOut { .. } => self.out_fifo_free_qwc() > 0,
        }
    }

    /// Advance any active `IPU` command up to [`MAX_IPU_SUBSTEPS_PER_STEP`] bounded substeps.
    pub fn step(&mut self) -> IpuStepResult {
        if !self.busy {
            return IpuStepResult::Idle;
        }
        let mut progressed = false;
        for _ in 0..MAX_IPU_SUBSTEPS_PER_STEP {
            let outcome = self.step_once();
            match outcome {
                SubstepOutcome::Continue => {
                    progressed = true;
                }
                SubstepOutcome::Stalled => {
                    return IpuStepResult::InProgress { progressed };
                }
                SubstepOutcome::Completed => {
                    self.active_cmd = ActiveCommand::Idle;
                    self.busy = false;
                    return IpuStepResult::Completed;
                }
                SubstepOutcome::Error => {
                    self.ecd = true;
                    self.active_cmd = ActiveCommand::Idle;
                    self.busy = false;
                    return IpuStepResult::Completed;
                }
            }
        }
        IpuStepResult::InProgress { progressed }
    }

    fn step_once(&mut self) -> SubstepOutcome {
        let mut cmd = self.active_cmd;
        let outcome = match &mut cmd {
            ActiveCommand::Idle => SubstepOutcome::Completed,
            ActiveCommand::Vdec {
                fb,
                table,
                skipped_fb,
            } => {
                if !*skipped_fb {
                    if self.in_fifo_bits < u32::from(*fb) {
                        return SubstepOutcome::Stalled;
                    }
                    self.consume_bits(*fb);
                    *skipped_fb = true;
                    SubstepOutcome::Continue
                } else {
                    let vlc_table = match *table {
                        0 => Some(MBAI_TABLE),
                        1 => match self.pct() {
                            1 => Some(MBTYPE_I_TABLE),
                            2 => Some(MBTYPE_P_TABLE),
                            3 => Some(MBTYPE_B_TABLE),
                            4 => Some(MBTYPE_D_TABLE),
                            _ => None,
                        },
                        2 => Some(MOTION_CODE_TABLE),
                        3 => Some(DM_VECTOR_TABLE),
                        _ => None,
                    };
                    let Some(vlc_table) = vlc_table else {
                        self.cmd_result = 0;
                        return SubstepOutcome::Error;
                    };
                    let avail = self.in_fifo_bits;
                    match decode_vlc(vlc_table, avail, |n| self.peek_bits_msbf(n)) {
                        VlcStatus::Symbol { value, bits } => {
                            self.consume_bits(bits);
                            self.cmd_result = value;
                            SubstepOutcome::Completed
                        }
                        VlcStatus::NeedMoreBits => SubstepOutcome::Stalled,
                        VlcStatus::Invalid => {
                            self.cmd_result = 0;
                            SubstepOutcome::Error
                        }
                    }
                }
            }
            ActiveCommand::Fdec { fb, skipped_fb } => {
                if !*skipped_fb {
                    if self.in_fifo_bits < u32::from(*fb) {
                        return SubstepOutcome::Stalled;
                    }
                    self.consume_bits(*fb);
                    *skipped_fb = true;
                    SubstepOutcome::Continue
                } else if self.in_fifo_bits < 32 {
                    SubstepOutcome::Stalled
                } else {
                    self.cmd_result = self.peek_bits_msbf(32);
                    SubstepOutcome::Completed
                }
            }
            ActiveCommand::SetIq {
                fb,
                is_non_intra,
                skipped_fb,
                byte_idx,
            } => {
                if !*skipped_fb {
                    if self.in_fifo_bits < u32::from(*fb) {
                        return SubstepOutcome::Stalled;
                    }
                    self.consume_bits(*fb);
                    *skipped_fb = true;
                    SubstepOutcome::Continue
                } else {
                    let mut read_any = false;
                    while *byte_idx < 64 && self.in_fifo_bits >= 8 {
                        let b = self.peek_bits_msbf(8) as u8;
                        self.consume_bits(8);
                        if *is_non_intra {
                            self.non_intra_iq[usize::from(*byte_idx)] = b;
                        } else {
                            self.intra_iq[usize::from(*byte_idx)] = b;
                        }
                        *byte_idx += 1;
                        read_any = true;
                    }
                    if *byte_idx == 64 {
                        SubstepOutcome::Completed
                    } else if read_any {
                        SubstepOutcome::Continue
                    } else {
                        SubstepOutcome::Stalled
                    }
                }
            }
            ActiveCommand::SetVq { entry_idx } => {
                let mut read_any = false;
                while *entry_idx < 16 && self.in_fifo_bits >= 16 {
                    let lo = self.peek_bits_msbf(8) as u8;
                    self.consume_bits(8);
                    let hi = self.peek_bits_msbf(8) as u8;
                    self.consume_bits(8);
                    self.vq_clut[usize::from(*entry_idx)] = u16::from_le_bytes([lo, hi]);
                    *entry_idx += 1;
                    read_any = true;
                }
                if *entry_idx == 16 {
                    SubstepOutcome::Completed
                } else if read_any {
                    SubstepOutcome::Continue
                } else {
                    SubstepOutcome::Stalled
                }
            }
            ActiveCommand::Bdec(bdec) => self.step_bdec(bdec),
            ActiveCommand::Idec(idec) => self.step_idec(idec),
            ActiveCommand::Csc(csc_state) => self.step_csc(csc_state),
            ActiveCommand::Pack(pack_state) => self.step_pack(pack_state),
        };
        self.active_cmd = cmd;
        outcome
    }

    fn step_bdec(&mut self, bdec: &mut BdecState) -> SubstepOutcome {
        match bdec.phase {
            BdecPhase::SkipFb => {
                if self.in_fifo_bits < u32::from(bdec.fb) {
                    return SubstepOutcome::Stalled;
                }
                self.consume_bits(bdec.fb);
                bdec.phase = BdecPhase::ReadCbp;
                SubstepOutcome::Continue
            }
            BdecPhase::ReadCbp => {
                if bdec.mbi {
                    bdec.cbp = 0x3F;
                } else {
                    let avail = self.in_fifo_bits;
                    match decode_vlc(CBP_TABLE, avail, |n| self.peek_bits_msbf(n)) {
                        VlcStatus::Symbol { value, bits } => {
                            self.consume_bits(bits);
                            bdec.cbp = (value & 0x3F) as u8;
                        }
                        VlcStatus::NeedMoreBits => return SubstepOutcome::Stalled,
                        VlcStatus::Invalid => return SubstepOutcome::Error,
                    }
                }
                self.cbp = bdec.cbp;
                if bdec.dcr {
                    let reset_val = match self.dc_precision() {
                        0 => 128i16,
                        1 => 256i16,
                        2 => 512i16,
                        _ => 1024i16,
                    };
                    self.dc_pred = [reset_val; 3];
                }
                bdec.phase = BdecPhase::BeginBlock { block_idx: 0 };
                SubstepOutcome::Continue
            }
            BdecPhase::BeginBlock { block_idx } => {
                if block_idx >= 6 {
                    bdec.phase = if bdec.standalone {
                        BdecPhase::FlushOut { qwc_idx: 0 }
                    } else {
                        BdecPhase::Done
                    };
                    return SubstepOutcome::Continue;
                }
                self.work_blocks[usize::from(block_idx)] = [0i16; 64];
                let coded = (bdec.cbp & (1u8 << (5 - block_idx))) != 0;
                if !coded {
                    bdec.phase = BdecPhase::BeginBlock {
                        block_idx: block_idx + 1,
                    };
                } else if bdec.mbi {
                    bdec.phase = BdecPhase::ReadIntraDcSize { block_idx };
                } else {
                    bdec.phase = BdecPhase::ReadCoeffs {
                        block_idx,
                        coeff_idx: 0,
                    };
                }
                SubstepOutcome::Continue
            }
            BdecPhase::ReadIntraDcSize { block_idx } => {
                let table = if block_idx < 4 {
                    DC_SIZE_LUMA_TABLE
                } else {
                    DC_SIZE_CHROMA_TABLE
                };
                let avail = self.in_fifo_bits;
                match decode_vlc(table, avail, |n| self.peek_bits_msbf(n)) {
                    VlcStatus::Symbol { value, bits } => {
                        self.consume_bits(bits);
                        bdec.phase = BdecPhase::ReadIntraDcDiff {
                            block_idx,
                            size: value as u8,
                        };
                        SubstepOutcome::Continue
                    }
                    VlcStatus::NeedMoreBits => SubstepOutcome::Stalled,
                    VlcStatus::Invalid => SubstepOutcome::Error,
                }
            }
            BdecPhase::ReadIntraDcDiff { block_idx, size } => {
                let dc_diff = if size == 0 {
                    0i16
                } else {
                    if self.in_fifo_bits < u32::from(size) {
                        return SubstepOutcome::Stalled;
                    }
                    let raw = self.peek_bits_msbf(size) as i16;
                    self.consume_bits(size);
                    let half = 1i16 << (size - 1);
                    if raw < half {
                        raw + 1 - 2 * half
                    } else {
                        raw
                    }
                };
                let ch = if block_idx < 4 {
                    0
                } else {
                    usize::from(block_idx - 3)
                };
                let dc = self.dc_pred[ch].wrapping_add(dc_diff);
                self.dc_pred[ch] = dc;
                self.work_blocks[usize::from(block_idx)][0] = dc;
                bdec.phase = BdecPhase::ReadCoeffs {
                    block_idx,
                    coeff_idx: 1,
                };
                SubstepOutcome::Continue
            }
            BdecPhase::ReadCoeffs {
                block_idx,
                mut coeff_idx,
            } => {
                let use_table1 = bdec.mbi && self.intra_vlc_format();
                let is_mpeg1 = self.is_mpeg1();
                let is_first_non_intra = !bdec.mbi && coeff_idx == 0;
                let avail = self.in_fifo_bits;
                match decode_dct_coeff(use_table1, is_first_non_intra, is_mpeg1, avail, |n| {
                    self.peek_bits_msbf(n)
                }) {
                    DctCoeffStatus::Eob { bits } => {
                        self.consume_bits(bits);
                        let params = DequantParams {
                            is_intra: bdec.mbi,
                            qsc: bdec.qsc,
                            linear_qst: !self.nonlinear_qst(),
                            dc_precision: self.dc_precision(),
                            alternate_scan: self.alternate_scan(),
                            is_mpeg1,
                            intra_iq_zigzag: &self.intra_iq,
                            non_intra_iq_zigzag: &self.non_intra_iq,
                        };
                        let idx = usize::from(block_idx);
                        let dequant = dequantize_and_inverse_scan(&self.work_blocks[idx], &params);
                        self.work_blocks[idx] = idct_8x8_ieee1180(&dequant);
                        bdec.phase = BdecPhase::BeginBlock {
                            block_idx: block_idx + 1,
                        };
                        SubstepOutcome::Continue
                    }
                    DctCoeffStatus::Coeff { run, level, bits } => {
                        let target = usize::from(coeff_idx) + usize::from(run);
                        if target >= 64 {
                            return SubstepOutcome::Error;
                        }
                        self.consume_bits(bits);
                        self.work_blocks[usize::from(block_idx)][target] = level;
                        coeff_idx = (target + 1) as u8;
                        bdec.phase = BdecPhase::ReadCoeffs {
                            block_idx,
                            coeff_idx,
                        };
                        SubstepOutcome::Continue
                    }
                    DctCoeffStatus::NeedMoreBits => SubstepOutcome::Stalled,
                    DctCoeffStatus::Invalid => SubstepOutcome::Error,
                }
            }
            BdecPhase::FlushOut { mut qwc_idx } => {
                let mut pushed_any = false;
                while qwc_idx < 48 && self.out_fifo_free_qwc() > 0 {
                    let qwc_bytes = pack_bdec_output_qwc(&self.work_blocks, bdec.dt, qwc_idx);
                    let ok = self.push_out_fifo_qwc(&qwc_bytes);
                    debug_assert!(ok);
                    qwc_idx += 1;
                    pushed_any = true;
                }
                bdec.phase = if qwc_idx == 48 {
                    BdecPhase::Done
                } else {
                    BdecPhase::FlushOut { qwc_idx }
                };
                if qwc_idx == 48 {
                    if bdec.standalone && self.in_fifo_bits >= 8 && self.peek_bits_msbf(8) == 0 {
                        self.scd = true;
                    }
                    SubstepOutcome::Completed
                } else if pushed_any {
                    SubstepOutcome::Continue
                } else {
                    SubstepOutcome::Stalled
                }
            }
            BdecPhase::Done => SubstepOutcome::Completed,
        }
    }

    fn step_idec(&mut self, idec: &mut IdecState) -> SubstepOutcome {
        match &mut idec.phase {
            IdecPhase::SkipFb => {
                if self.in_fifo_bits < u32::from(idec.fb) {
                    return SubstepOutcome::Stalled;
                }
                self.consume_bits(idec.fb);
                idec.phase = IdecPhase::ReadMbType;
                SubstepOutcome::Continue
            }
            IdecPhase::ReadMbType => {
                let avail = self.in_fifo_bits;
                match decode_vlc(MBTYPE_I_TABLE, avail, |n| self.peek_bits_msbf(n)) {
                    VlcStatus::Symbol { value, bits } => {
                        self.consume_bits(bits);
                        idec.mb_type = (value & 0xFF) as u8;
                        idec.phase = IdecPhase::ReadDctType;
                        SubstepOutcome::Continue
                    }
                    VlcStatus::NeedMoreBits => SubstepOutcome::Stalled,
                    VlcStatus::Invalid => SubstepOutcome::Error,
                }
            }
            IdecPhase::ReadDctType => {
                if idec.dtd {
                    if self.in_fifo_bits < 1 {
                        return SubstepOutcome::Stalled;
                    }
                    idec.dt = self.peek_bits_msbf(1) != 0;
                    self.consume_bits(1);
                } else {
                    idec.dt = false;
                }
                idec.phase = IdecPhase::ReadQsc;
                SubstepOutcome::Continue
            }
            IdecPhase::ReadQsc => {
                if (idec.mb_type & 0x10) != 0 {
                    if self.in_fifo_bits < 5 {
                        return SubstepOutcome::Stalled;
                    }
                    idec.qsc = self.peek_bits_msbf(5) as u8;
                    self.consume_bits(5);
                }
                let dcr = idec.reset_dc_next;
                idec.reset_dc_next = false;
                idec.phase = IdecPhase::DecodeMacroblock(BdecState::new(
                    0, idec.qsc, idec.dt, dcr, true, false,
                ));
                SubstepOutcome::Continue
            }
            IdecPhase::DecodeMacroblock(bdec) => match self.step_bdec(bdec) {
                SubstepOutcome::Continue => SubstepOutcome::Continue,
                SubstepOutcome::Stalled => SubstepOutcome::Stalled,
                SubstepOutcome::Error => SubstepOutcome::Error,
                SubstepOutcome::Completed => {
                    // Pack 6 decoded i16 blocks into 384-byte 4:2:0 YCbCr clamped to [0, 255].
                    let mut mb_ycbcr = [0u8; 384];
                    pack_bdec_blocks_to_ycbcr8(&self.work_blocks, idec.dt, &mut mb_ycbcr);
                    let total_bytes = csc_macroblock_420(
                        &mb_ycbcr,
                        idec.ofm_rgb16,
                        idec.dte,
                        idec.sgn,
                        self.th0,
                        self.th1,
                        &mut self.work_out_mb,
                    ) as u16;
                    idec.mb_count = idec.mb_count.saturating_add(1);
                    idec.phase = IdecPhase::FlushCsc {
                        byte_offset: 0,
                        total_bytes,
                    };
                    SubstepOutcome::Continue
                }
            },
            IdecPhase::FlushCsc {
                byte_offset,
                total_bytes,
            } => {
                let mut pushed_any = false;
                while *byte_offset < *total_bytes && self.out_fifo_free_qwc() > 0 {
                    let off = usize::from(*byte_offset);
                    let mut qwc = [0u8; 16];
                    qwc.copy_from_slice(&self.work_out_mb[off..off + 16]);
                    let ok = self.push_out_fifo_qwc(&qwc);
                    debug_assert!(ok);
                    *byte_offset += 16;
                    pushed_any = true;
                }
                if *byte_offset == *total_bytes {
                    if idec.mb_count >= MAX_IDEC_MACROBLOCKS_PER_SLICE {
                        return SubstepOutcome::Error;
                    }
                    idec.phase = IdecPhase::CheckEndOrNextMb;
                    SubstepOutcome::Continue
                } else if pushed_any {
                    SubstepOutcome::Continue
                } else {
                    SubstepOutcome::Stalled
                }
            }
            IdecPhase::CheckEndOrNextMb => {
                if self.in_fifo_bits < 8 {
                    return SubstepOutcome::Stalled;
                }
                if self.peek_bits_msbf(8) == 0 {
                    // Byte-align bitstream before validating 24-bit `0x000001` start code prefix.
                    let align_skip = (8 - (self.bp & 7)) & 7;
                    if align_skip > 0 && self.in_fifo_bits >= u32::from(align_skip) {
                        self.consume_bits(align_skip);
                    }
                    idec.zero_scan_steps = 0;
                    idec.phase = IdecPhase::ValidateStartCode;
                } else {
                    idec.mbai_accum = 0;
                    idec.mbai_escape_steps = 0;
                    idec.phase = IdecPhase::ReadMbIncrement;
                }
                SubstepOutcome::Continue
            }
            IdecPhase::ValidateStartCode => {
                if self.in_fifo_bits < 24 {
                    return SubstepOutcome::Stalled;
                }
                let next24 = self.peek_bits_msbf(24);
                if next24 == 0x00_0001 {
                    // Leave `0x000001` start code intact at `IPU_TOP` and flag `SCD` (`H-IPU-05`).
                    self.scd = true;
                    SubstepOutcome::Completed
                } else if next24 == 0x00_0000 {
                    if idec.zero_scan_steps >= MAX_START_CODE_ZERO_BYTES {
                        return SubstepOutcome::Error;
                    }
                    self.consume_bits(8);
                    idec.zero_scan_steps += 1;
                    SubstepOutcome::Continue
                } else {
                    SubstepOutcome::Error
                }
            }
            IdecPhase::ReadMbIncrement => {
                let avail = self.in_fifo_bits;
                match decode_vlc(MBAI_TABLE, avail, |n| self.peek_bits_msbf(n)) {
                    VlcStatus::Symbol { value, bits } => {
                        self.consume_bits(bits);
                        let code_val = value & 0xFFFF;
                        if code_val == 0x22 {
                            // Macroblock stuffing (`0000 0001 111`): ignore and keep reading MBAI.
                            if idec.mbai_escape_steps >= MAX_MBAI_ESCAPES_PER_MB {
                                return SubstepOutcome::Error;
                            }
                            idec.mbai_escape_steps += 1;
                            SubstepOutcome::Continue
                        } else if code_val == 0x23 {
                            // Macroblock escape (`0000 0001 000`): add +33 and keep reading MBAI.
                            if idec.mbai_escape_steps >= MAX_MBAI_ESCAPES_PER_MB {
                                return SubstepOutcome::Error;
                            }
                            idec.mbai_accum = idec.mbai_accum.saturating_add(33);
                            idec.mbai_escape_steps += 1;
                            SubstepOutcome::Continue
                        } else {
                            let total_inc = idec.mbai_accum.saturating_add(code_val);
                            if total_inc > 1 {
                                // ISO/IEC 13818-2 §7.2.1: skipped macroblocks reset intra DC predictors.
                                idec.reset_dc_next = true;
                            }
                            idec.phase = IdecPhase::ReadMbType;
                            SubstepOutcome::Continue
                        }
                    }
                    VlcStatus::NeedMoreBits => SubstepOutcome::Stalled,
                    VlcStatus::Invalid => SubstepOutcome::Error,
                }
            }
        }
    }

    fn step_csc(&mut self, csc: &mut CscState) -> SubstepOutcome {
        match &mut csc.phase {
            MacroblockStreamPhase::ReadInput { bytes_read } => {
                let mut read_any = false;
                while *bytes_read < 384 && self.in_fifo_bits >= 8 {
                    let b = self.peek_bits_msbf(8) as u8;
                    self.consume_bits(8);
                    self.work_in_mb[usize::from(*bytes_read)] = b;
                    *bytes_read += 1;
                    read_any = true;
                }
                if *bytes_read == 384 {
                    let mut mb_ycbcr = [0u8; 384];
                    mb_ycbcr.copy_from_slice(&self.work_in_mb[..384]);
                    let total_bytes = csc_macroblock_420(
                        &mb_ycbcr,
                        csc.ofm_rgb16,
                        csc.dte,
                        false,
                        self.th0,
                        self.th1,
                        &mut self.work_out_mb,
                    ) as u16;
                    csc.phase = MacroblockStreamPhase::FlushOutput {
                        byte_offset: 0,
                        total_bytes,
                    };
                    SubstepOutcome::Continue
                } else if read_any {
                    SubstepOutcome::Continue
                } else {
                    SubstepOutcome::Stalled
                }
            }
            MacroblockStreamPhase::FlushOutput {
                byte_offset,
                total_bytes,
            } => {
                let mut pushed_any = false;
                while *byte_offset < *total_bytes && self.out_fifo_free_qwc() > 0 {
                    let off = usize::from(*byte_offset);
                    let mut qwc = [0u8; 16];
                    qwc.copy_from_slice(&self.work_out_mb[off..off + 16]);
                    let ok = self.push_out_fifo_qwc(&qwc);
                    debug_assert!(ok);
                    *byte_offset += 16;
                    pushed_any = true;
                }
                if *byte_offset == *total_bytes {
                    csc.mb_remaining = csc.mb_remaining.saturating_sub(1);
                    if csc.mb_remaining == 0 {
                        SubstepOutcome::Completed
                    } else {
                        csc.phase = MacroblockStreamPhase::ReadInput { bytes_read: 0 };
                        SubstepOutcome::Continue
                    }
                } else if pushed_any {
                    SubstepOutcome::Continue
                } else {
                    SubstepOutcome::Stalled
                }
            }
        }
    }

    fn step_pack(&mut self, pack: &mut PackState) -> SubstepOutcome {
        match &mut pack.phase {
            MacroblockStreamPhase::ReadInput { bytes_read } => {
                let mut read_any = false;
                while *bytes_read < 1024 && self.in_fifo_bits >= 8 {
                    let b = self.peek_bits_msbf(8) as u8;
                    self.consume_bits(8);
                    self.work_in_mb[usize::from(*bytes_read)] = b;
                    *bytes_read += 1;
                    read_any = true;
                }
                if *bytes_read == 1024 {
                    let total_bytes = pack_macroblock(
                        &self.work_in_mb,
                        pack.ofm_rgb16,
                        pack.dte,
                        &self.vq_clut,
                        &mut self.work_out_mb,
                    ) as u16;
                    pack.phase = MacroblockStreamPhase::FlushOutput {
                        byte_offset: 0,
                        total_bytes,
                    };
                    SubstepOutcome::Continue
                } else if read_any {
                    SubstepOutcome::Continue
                } else {
                    SubstepOutcome::Stalled
                }
            }
            MacroblockStreamPhase::FlushOutput {
                byte_offset,
                total_bytes,
            } => {
                let mut pushed_any = false;
                while *byte_offset < *total_bytes && self.out_fifo_free_qwc() > 0 {
                    let off = usize::from(*byte_offset);
                    let mut qwc = [0u8; 16];
                    qwc.copy_from_slice(&self.work_out_mb[off..off + 16]);
                    let ok = self.push_out_fifo_qwc(&qwc);
                    debug_assert!(ok);
                    *byte_offset += 16;
                    pushed_any = true;
                }
                if *byte_offset == *total_bytes {
                    pack.mb_remaining = pack.mb_remaining.saturating_sub(1);
                    if pack.mb_remaining == 0 {
                        SubstepOutcome::Completed
                    } else {
                        pack.phase = MacroblockStreamPhase::ReadInput { bytes_read: 0 };
                        SubstepOutcome::Continue
                    }
                } else if pushed_any {
                    SubstepOutcome::Continue
                } else {
                    SubstepOutcome::Stalled
                }
            }
        }
    }
}

/// Extract one 16-byte (`8 × i16`) output QWC (`qwc_idx in 0..48`) from 6 decoded 8×8 blocks
/// using `DT == 0` frame-interleaved or `DT == 1` field-interleaved luma row ordering
/// (`Play!` `IPU.cpp` L1432–1461 & `ps2sdk` `libmpeg_core.c` L619 `*R_EE_D3_QWC = 0x30`, `FETCHED`).
#[inline]
fn pack_bdec_output_qwc(blocks: &[[i16; 64]; 6], field_dct: bool, qwc_idx: u8) -> [u8; 16] {
    debug_assert!(qwc_idx < 48);
    let (block_id, row) = if qwc_idx < 32 {
        if field_dct {
            let pair_row = usize::from(qwc_idx >> 2);
            let lane = usize::from(qwc_idx & 3);
            (lane, pair_row)
        } else if qwc_idx < 16 {
            let row = usize::from(qwc_idx >> 1);
            let lane = usize::from(qwc_idx & 1);
            (lane, row)
        } else {
            let row = usize::from((qwc_idx - 16) >> 1);
            let lane = 2 + usize::from(qwc_idx & 1);
            (lane, row)
        }
    } else if qwc_idx < 40 {
        (4, usize::from(qwc_idx - 32))
    } else {
        (5, usize::from(qwc_idx - 40))
    };

    let src = &blocks[block_id][row * 8..row * 8 + 8];
    let mut out = [0u8; 16];
    for (i, &sample) in src.iter().enumerate() {
        let le = sample.to_le_bytes();
        out[i * 2] = le[0];
        out[i * 2 + 1] = le[1];
    }
    out
}

/// Pack 6 decoded `i16` blocks into a `384`-byte (`256` Y + `64` Cb + `64` Cr) `u8` 4:2:0
/// macroblock clamped to `[0, 255]` (`IDEC` internal `BDEC -> CSC` bridge).
fn pack_bdec_blocks_to_ycbcr8(blocks: &[[i16; 64]; 6], field_dct: bool, dst: &mut [u8; 384]) {
    let mut out_idx = 0usize;
    for qwc_idx in 0..48u8 {
        let (block_id, row) = if qwc_idx < 32 {
            if field_dct {
                (usize::from(qwc_idx & 3), usize::from(qwc_idx >> 2))
            } else if qwc_idx < 16 {
                (usize::from(qwc_idx & 1), usize::from(qwc_idx >> 1))
            } else {
                (
                    2 + usize::from(qwc_idx & 1),
                    usize::from((qwc_idx - 16) >> 1),
                )
            }
        } else if qwc_idx < 40 {
            (4, usize::from(qwc_idx - 32))
        } else {
            (5, usize::from(qwc_idx - 40))
        };
        let src = &blocks[block_id][row * 8..row * 8 + 8];
        for &sample in src {
            dst[out_idx] = sample.clamp(0, 255) as u8;
            out_idx += 1;
        }
    }
    debug_assert_eq!(out_idx, 384);
}

#[cfg(test)]
mod tests {
    use super::csc::{compute_csc_alpha, ycbcr_to_rgb_studio_601};
    use super::idct::{dequantize_and_inverse_scan, idct_8x8_ieee1180, DequantParams};
    use super::tables::{
        DC_SIZE_CHROMA_TABLE, DC_SIZE_LUMA_TABLE, DEFAULT_INTRA_IQ_ZIGZAG,
        DEFAULT_NON_INTRA_IQ_ZIGZAG,
    };
    use super::*;

    /// Simple MSB-first bitstream builder for clean-room synthetic MPEG-1/2 test streams.
    struct BitWriter {
        bytes: Vec<u8>,
        cur: u8,
        used: u8,
    }

    impl BitWriter {
        fn new() -> Self {
            Self {
                bytes: Vec::new(),
                cur: 0,
                used: 0,
            }
        }

        fn push(&mut self, value: u32, bits: u8) {
            for shift in (0..bits).rev() {
                let bit = ((value >> shift) & 1) as u8;
                self.cur = (self.cur << 1) | bit;
                self.used += 1;
                if self.used == 8 {
                    self.bytes.push(self.cur);
                    self.cur = 0;
                    self.used = 0;
                }
            }
        }

        fn align_byte(&mut self) {
            if self.used != 0 {
                let pad = 8 - self.used;
                self.push(0, pad);
            }
        }

        fn finish_qwc_padded(mut self) -> Vec<u8> {
            self.align_byte();
            while !self.bytes.len().is_multiple_of(16) {
                self.bytes.push(0);
            }
            self.bytes
        }

        fn push_intra_dc_diff(&mut self, is_luma: bool, diff: i16) {
            let size = if diff == 0 {
                0u8
            } else {
                (16 - diff.unsigned_abs().leading_zeros()) as u8
            };
            let table = if is_luma {
                DC_SIZE_LUMA_TABLE
            } else {
                DC_SIZE_CHROMA_TABLE
            };
            let entry = table
                .iter()
                .find(|e| e.value == u32::from(size))
                .expect("valid DC size");
            self.push(u32::from(entry.code), entry.bits);
            if size > 0 {
                let raw = if diff > 0 {
                    diff as u32
                } else {
                    (i32::from(diff) + (1 << size) - 1) as u32
                };
                self.push(raw, size);
            }
        }

        /// Emit 6 intra DC-only blocks (using Table 0 EOB=`10` or Table 1 EOB=`0110`).
        fn push_intra_dc_only_mb(
            &mut self,
            y_diffs: [i16; 4],
            cb_diff: i16,
            cr_diff: i16,
            use_table1: bool,
        ) {
            let (eob_code, eob_bits) = if use_table1 { (0b0110, 4) } else { (0b10, 2) };
            for d in y_diffs {
                self.push_intra_dc_diff(true, d);
                self.push(eob_code, eob_bits);
            }
            self.push_intra_dc_diff(false, cb_diff);
            self.push(eob_code, eob_bits);
            self.push_intra_dc_diff(false, cr_diff);
            self.push(eob_code, eob_bits);
        }
    }

    fn drain_out_fifo_bytes(ipu: &mut IpuUnit, dst: &mut Vec<u8>) {
        while let Some(qwc) = ipu.pop_out_fifo_qwc() {
            dst.extend_from_slice(&qwc.as_u128().to_le_bytes());
        }
    }

    fn feed_and_run_to_completion(ipu: &mut IpuUnit, stream: &[u8]) -> Vec<u8> {
        let mut cursor = 0usize;
        let mut out = Vec::new();
        for _ in 0..4096 {
            while ipu.in_fifo_free_qwc() > 0 && cursor + 16 <= stream.len() {
                let chunk: [u8; 16] = stream[cursor..cursor + 16].try_into().unwrap();
                ipu.push_in_fifo_qwc(Reg128::from_u128(u128::from_le_bytes(chunk)));
                cursor += 16;
            }
            let _ = ipu.step();
            drain_out_fifo_bytes(ipu, &mut out);
            if !ipu.busy {
                break;
            }
        }
        assert!(!ipu.busy, "IPU command did not complete within step cap");
        drain_out_fifo_bytes(ipu, &mut out);
        out
    }

    #[test]
    fn ipu_ctrl_reset_bclr_setth_and_top_busy_semantics() {
        let mut ipu = IpuUnit::new();

        // Empty input FIFO reports `IPU_TOP` busy bit 63 = 1.
        assert_ne!(ipu.read_top64() & (1u64 << 63), 0);
        assert_eq!(ipu.read_ctrl(), 0);
        assert_eq!(ipu.read_bp(), 0);

        // `BCLR` (`0x00`) sets BP = opt & 0x7F and clears ECD/SCD.
        ipu.ecd = true;
        ipu.scd = true;
        assert_eq!(ipu.write_cmd(0x0000_0025), IpuCmdOutcome::Completed);
        assert_eq!(ipu.read_bp(), 0x25);
        assert_eq!(ipu.read_ctrl() & ((1 << 14) | (1 << 15)), 0);

        // `SETTH` (`0x09`) sets TH0 and TH1.
        assert_eq!(ipu.write_cmd(0x9012_0034), IpuCmdOutcome::Completed);
        assert_eq!(ipu.th0, 0x034);
        assert_eq!(ipu.th1, 0x012);

        // `IPU_CTRL` writable mask includes `PCT[26:24]` (`0x07F3_0000`) + `RST` raises IRQ iff busy.
        ipu.busy = true;
        assert!(ipu.write_ctrl((1 << 30) | 0x03F3_0000));
        assert!(!ipu.busy);
        assert_eq!(ipu.read_bp(), 0);
        assert_eq!(ipu.th0, 0);
        assert_eq!(ipu.th1, 0);
        assert_eq!(ipu.read_ctrl(), 0x03F3_0000);
        assert_eq!(ipu.pct(), 3);
        assert!(!ipu.write_ctrl(1 << 30));

        // Reserved opcode `0x0A` reports explicit unimplemented opcode (fail-fast).
        assert_eq!(
            ipu.write_cmd(0xA000_0000),
            IpuCmdOutcome::UnimplementedOpcode(0x0A)
        );
    }

    #[test]
    fn ipu_in_fifo_setiq_and_setvq_match_ee_kernel_init_sequence() {
        let mut ipu = IpuUnit::new();

        // Push 8 QWCs (128 B): first 64 B = 1..=64 (intra), next 64 B = 101..=164 (non-intra).
        for q in 0..8u8 {
            let mut bytes = [0u8; 16];
            for (i, slot) in bytes.iter_mut().enumerate() {
                *slot = if q < 4 {
                    q * 16 + (i as u8) + 1
                } else {
                    100 + (q - 4) * 16 + (i as u8) + 1
                };
            }
            ipu.push_in_fifo_qwc(Reg128::from_u128(u128::from_le_bytes(bytes)));
        }
        assert_eq!(ipu.ifc, 8);
        assert_eq!(ipu.read_top64() & (1u64 << 63), 0);
        // MSBF big-endian bitstream order: bytes [1, 2, 3, 4] -> 0x0102_0304.
        assert_eq!(ipu.read_top64() as u32, 0x0102_0304);
        // `IPU_CMD` read quirk: before any FDEC/VDEC, returns live MSBF top 32 bits.
        assert_eq!(ipu.read_cmd64() as u32, 0x0102_0304);

        // SETIQ IQM=0 (0x5000_0000) consumes 4 QWCs (64 B), leaving IFC=4.
        assert_eq!(ipu.write_cmd(0x5000_0000), IpuCmdOutcome::Completed);
        assert_eq!(ipu.ifc, 4);
        assert_eq!(ipu.intra_iq[0], 1);
        assert_eq!(ipu.intra_iq[63], 64);

        // SETIQ IQM=1 (0x5800_0000) consumes the remaining 4 QWCs (64 B), leaving IFC=0.
        assert_eq!(ipu.write_cmd(0x5800_0000), IpuCmdOutcome::Completed);
        assert_eq!(ipu.ifc, 0);
        assert_eq!(ipu.non_intra_iq[0], 101);
        assert_eq!(ipu.non_intra_iq[63], 164);
        assert_ne!(ipu.read_top64() & (1u64 << 63), 0);

        // Incremental SETVQ pause/resume: issue SETVQ with only 1 QWC, then push second QWC.
        let mut clut_bytes = [0u8; 32];
        for idx in 0..16usize {
            let val = 0x8000u16 | (idx as u16 * 0x0101);
            let le = val.to_le_bytes();
            clut_bytes[idx * 2] = le[0];
            clut_bytes[idx * 2 + 1] = le[1];
        }
        ipu.push_in_fifo_qwc(Reg128::from_u128(u128::from_le_bytes(
            clut_bytes[0..16].try_into().unwrap(),
        )));
        assert_eq!(ipu.write_cmd(0x6000_0000), IpuCmdOutcome::Pending);
        assert!(ipu.busy);
        ipu.push_in_fifo_qwc(Reg128::from_u128(u128::from_le_bytes(
            clut_bytes[16..32].try_into().unwrap(),
        )));
        assert_eq!(ipu.step(), IpuStepResult::Completed);
        assert!(!ipu.busy);
        assert_eq!(ipu.ifc, 0);
        assert_eq!(ipu.vq_clut[0], 0x8000);
        assert_eq!(ipu.vq_clut[15], 0x8F0F);
    }

    #[test]
    fn ipu_bclr_rollback_invariant_across_nonzero_bp() {
        // Build 6 deterministic 128-bit quadwords (96 bytes) as our simulated DMA4 source buffer.
        let mut dma_buf = [0u8; 96];
        for (i, b) in dma_buf.iter_mut().enumerate() {
            *b = ((i as u8).wrapping_mul(0x3D)).wrapping_add(0x11);
        }

        for start_bp in [0u8, 7, 65, 127] {
            let mut ipu = IpuUnit::new();
            assert_eq!(ipu.write_cmd(u32::from(start_bp)), IpuCmdOutcome::Completed);
            assert_eq!(ipu.bp, start_bp);
            assert_eq!(ipu.ifc, 0);
            assert_eq!(ipu.fp, 0);

            // Feed 4 QWCs (64 bytes) and verify `(ifc + fp) * 128 - bp == in_fifo_bits`.
            for q in 0..4usize {
                let chunk: [u8; 16] = dma_buf[q * 16..q * 16 + 16].try_into().unwrap();
                ipu.push_in_fifo_qwc(Reg128::from_u128(u128::from_le_bytes(chunk)));
                let bp_reg = ipu.read_bp();
                let bp = bp_reg & 0x7F;
                let ifc = (bp_reg >> 8) & 0x0F;
                let fp = (bp_reg >> 16) & 0x03;
                let computed_bits = ((ifc + fp) << 7) - bp;
                assert_eq!(computed_bits, ipu.in_fifo_bits);
                assert_eq!(computed_bits, ((q as u32 + 1) * 128) - u32::from(start_bp));
            }

            // Advance by 37 bits via FDEC and capture reference next 32 bits.
            assert_eq!(ipu.write_cmd(0x4000_0025), IpuCmdOutcome::Completed);
            let expected_after_fdec = ipu.read_cmd64() as u32;

            // Simulate `ps2sdk` `libmpeg_core.c` `_ipu_suspend` / `_ipu_resume` rollback:
            // `d4_madr` has advanced 4 QWCs (`64` bytes), `qw_to_reinsert = fp + ifc`.
            let bp_reg = ipu.read_bp();
            let saved_bp = bp_reg & 0x7F;
            let qw_to_reinsert = (((bp_reg >> 16) & 3) + ((bp_reg >> 8) & 0xF)) as usize;
            let d4_madr_after = 4usize * 16;
            let resume_madr = d4_madr_after - qw_to_reinsert * 16;

            assert_eq!(ipu.write_cmd(saved_bp), IpuCmdOutcome::Completed);
            for q in 0..qw_to_reinsert {
                let off = resume_madr + q * 16;
                let chunk: [u8; 16] = dma_buf[off..off + 16].try_into().unwrap();
                ipu.push_in_fifo_qwc(Reg128::from_u128(u128::from_le_bytes(chunk)));
            }
            // Also push the remaining 2 QWCs of the 6-QWC DMA buffer.
            for q in 4..6usize {
                let chunk: [u8; 16] = dma_buf[q * 16..q * 16 + 16].try_into().unwrap();
                ipu.push_in_fifo_qwc(Reg128::from_u128(u128::from_le_bytes(chunk)));
            }

            // `FDEC(0)` after rollback must yield the exact same 32 MSBF bits!
            assert_eq!(ipu.write_cmd(0x4000_0000), IpuCmdOutcome::Completed);
            assert_eq!(ipu.read_cmd64() as u32, expected_after_fdec);
        }
    }

    #[test]
    fn ipu_fdec_and_vdec_all_tables_and_ecd() {
        let mut bw = BitWriter::new();
        // 1) MBAI = 1 (`1`), stuffing (`0000_0001_111`), escape (`0000_0001_000`)
        bw.push(0b1, 1);
        bw.push(0x000F, 11);
        bw.push(0x0008, 11);
        // 2) MBTYPE: I (`01` -> quant+intra 0x11), P (`00001` -> 0x12), B (`000010` -> 0x16), D (`1` -> 0x01)
        bw.push(0b01, 2);
        bw.push(0b00001, 5);
        bw.push(0b000010, 6);
        bw.push(0b1, 1);
        // 3) MotionCode: +1 (`010`), -2 (`0011`)
        bw.push(0b010, 3);
        bw.push(0b0011, 4);
        // 4) DMVector: 0 (`0`), +1 (`10`), -1 (`11`)
        bw.push(0b0, 1);
        bw.push(0b10, 2);
        bw.push(0b11, 2);
        // 5) Fixed 32-bit marker `0xDEAD_BEEF`
        bw.push(0xDEAD_BEEF, 32);
        // 6) Invalid 11 zero bits for MBAI ECD test
        bw.push(0, 16);
        let stream = bw.finish_qwc_padded();

        let mut ipu = IpuUnit::new();
        for &chunk in stream.as_chunks::<16>().0 {
            ipu.push_in_fifo_qwc(Reg128::from_u128(u128::from_le_bytes(chunk)));
        }

        // TBL=0 MBAI
        assert_eq!(ipu.write_cmd(0x3000_0000), IpuCmdOutcome::Completed);
        assert_eq!(ipu.read_cmd64() as u32, 0x0001_0001);
        assert_eq!(ipu.write_cmd(0x3000_0000), IpuCmdOutcome::Completed);
        assert_eq!(ipu.read_cmd64() as u32, 0x000B_0022); // stuffing
        assert_eq!(ipu.write_cmd(0x3000_0000), IpuCmdOutcome::Completed);
        assert_eq!(ipu.read_cmd64() as u32, 0x000B_0023); // escape

        // TBL=1 MBTYPE across PCT = 1, 2, 3, 4
        ipu.write_ctrl(1 << 24);
        assert_eq!(ipu.write_cmd(0x3400_0000), IpuCmdOutcome::Completed);
        assert_eq!(ipu.read_cmd64() as u32, 0x0002_0011);

        ipu.write_ctrl(2 << 24);
        assert_eq!(ipu.write_cmd(0x3400_0000), IpuCmdOutcome::Completed);
        assert_eq!(ipu.read_cmd64() as u32, 0x0005_0012);

        ipu.write_ctrl(3 << 24);
        assert_eq!(ipu.write_cmd(0x3400_0000), IpuCmdOutcome::Completed);
        assert_eq!(ipu.read_cmd64() as u32, 0x0006_0016);

        ipu.write_ctrl(4 << 24);
        assert_eq!(ipu.write_cmd(0x3400_0000), IpuCmdOutcome::Completed);
        assert_eq!(ipu.read_cmd64() as u32, 0x0001_0001);

        // TBL=2 MotionCode
        assert_eq!(ipu.write_cmd(0x3800_0000), IpuCmdOutcome::Completed);
        assert_eq!(ipu.read_cmd64() as u32, 0x0003_0001);
        assert_eq!(ipu.write_cmd(0x3800_0000), IpuCmdOutcome::Completed);
        assert_eq!(ipu.read_cmd64() as u32, 0x0004_FFFE);

        // TBL=3 DMVector
        assert_eq!(ipu.write_cmd(0x3C00_0000), IpuCmdOutcome::Completed);
        assert_eq!(ipu.read_cmd64() as u32, 0x0001_0000);
        assert_eq!(ipu.write_cmd(0x3C00_0000), IpuCmdOutcome::Completed);
        assert_eq!(ipu.read_cmd64() as u32, 0x0002_0001);
        assert_eq!(ipu.write_cmd(0x3C00_0000), IpuCmdOutcome::Completed);
        assert_eq!(ipu.read_cmd64() as u32, 0x0002_FFFF);

        // FDEC(0) -> peek 0xDEAD_BEEF, then FDEC(32) skips it
        assert_eq!(ipu.write_cmd(0x4000_0000), IpuCmdOutcome::Completed);
        assert_eq!(ipu.read_cmd64() as u32, 0xDEAD_BEEF);
        assert_eq!(ipu.write_cmd(0x4000_0020), IpuCmdOutcome::Completed);

        // VDEC MBAI on 16 zero bits -> ECD = true
        assert_eq!(ipu.write_cmd(0x3000_0000), IpuCmdOutcome::Completed);
        assert!(ipu.ecd);
    }

    #[test]
    fn ipu_idct_ieee1180_accuracy_and_dequant_modes() {
        // 1) Pure DC block (F[0] = 1024 -> all 64 spatial pixels = 128).
        let mut dc_block = [0i16; 64];
        dc_block[0] = 1024;
        let spatial_dc = idct_8x8_ieee1180(&dc_block);
        assert!(spatial_dc.iter().all(|&v| v == 128));

        // 2) Mixed high/low frequency block verified against direct double-precision DCT definition.
        let mut freq = [0i16; 64];
        freq[0] = 640;
        freq[1] = -240;
        freq[8] = 180;
        freq[9] = 95;
        freq[27] = -64;
        freq[63] = 33;
        let out = idct_8x8_ieee1180(&freq);

        let pi = std::f64::consts::PI;
        let mut max_err = 0i32;
        let mut sq_err = 0.0f64;
        for y in 0..8 {
            for x in 0..8 {
                let mut ref_val = 0.0f64;
                for v in 0..8 {
                    let cv = if v == 0 { (0.125f64).sqrt() } else { 0.5 };
                    for u in 0..8 {
                        let cu = if u == 0 { (0.125f64).sqrt() } else { 0.5 };
                        ref_val += cu
                            * cv
                            * f64::from(freq[v * 8 + u])
                            * ((pi / 8.0) * (u as f64) * (x as f64 + 0.5)).cos()
                            * ((pi / 8.0) * (v as f64) * (y as f64 + 0.5)).cos();
                    }
                }
                let expected = (ref_val + 0.5).floor().clamp(-256.0, 255.0) as i32;
                let err = (i32::from(out[y * 8 + x]) - expected).abs();
                max_err = max_err.max(err);
                sq_err += f64::from(err * err);
            }
        }
        assert!(max_err <= 1, "IEEE-1180 peak error exceeded: {max_err}");
        assert!(sq_err / 64.0 <= 0.06, "IEEE-1180 MSE exceeded");

        // 3) MPEG-2 mismatch control (`MP1=0`) toggles block[63] LSB when sum is even,
        //    whereas MPEG-1 (`MP1=1`) oddifies individual coefficients toward zero without toggling block[63].
        let mut scan = [0i16; 64];
        scan[0] = 100; // DC = 100 * 8 = 800 (even)
        scan[1] = 2; // weight 16, qsc 4 (linear scale 8): 2*2*16*8/32 = 16 (even)
        let mpeg2_dq = dequantize_and_inverse_scan(
            &scan,
            &DequantParams {
                is_intra: true,
                qsc: 4,
                linear_qst: true,
                dc_precision: 0,
                alternate_scan: false,
                is_mpeg1: false,
                intra_iq_zigzag: &DEFAULT_INTRA_IQ_ZIGZAG,
                non_intra_iq_zigzag: &DEFAULT_NON_INTRA_IQ_ZIGZAG,
            },
        );
        assert_eq!(mpeg2_dq[0], 800);
        assert_eq!(mpeg2_dq[1], 16);
        assert_eq!(mpeg2_dq[63], 1); // Mismatch control toggled 0 -> 1 so sum = 817 (odd).

        let mpeg1_dq = dequantize_and_inverse_scan(
            &scan,
            &DequantParams {
                is_intra: true,
                qsc: 4,
                linear_qst: true,
                dc_precision: 0,
                alternate_scan: false,
                is_mpeg1: true,
                intra_iq_zigzag: &DEFAULT_INTRA_IQ_ZIGZAG,
                non_intra_iq_zigzag: &DEFAULT_NON_INTRA_IQ_ZIGZAG,
            },
        );
        assert_eq!(mpeg1_dq[1], 15); // MPEG-1 oddified 16 -> 15 toward zero.
        assert_eq!(mpeg1_dq[63], 0); // No MPEG-2 block[63] toggle.

        // 4) Alternate scan (`AS=1`) places scan[1] at raster (1, 0) = index 8 instead of (0, 1) = index 1.
        let alt_dq = dequantize_and_inverse_scan(
            &scan,
            &DequantParams {
                is_intra: true,
                qsc: 4,
                linear_qst: false, // non-linear qsc=4 -> quant_scale=4
                dc_precision: 0,
                alternate_scan: true,
                is_mpeg1: false,
                intra_iq_zigzag: &DEFAULT_INTRA_IQ_ZIGZAG,
                non_intra_iq_zigzag: &DEFAULT_NON_INTRA_IQ_ZIGZAG,
            },
        );
        assert_eq!(alt_dq[1], 0);
        assert_eq!(alt_dq[8], 8); // 2 * 2 * 16 * 4 / 32 = 8
    }

    #[test]
    fn ipu_csc_studio_601_rgb_thresholds_dte_and_pack() {
        // Studio-range Rec. 601 exact black / white / primary checks (`H-IPU-02`).
        assert_eq!(ycbcr_to_rgb_studio_601(16, 128, 128), (0, 0, 0));
        assert_eq!(ycbcr_to_rgb_studio_601(235, 128, 128), (255, 255, 255));
        let (rr, rg, rb) = ycbcr_to_rgb_studio_601(81, 90, 240);
        assert!(rr >= 253 && rg <= 2 && rb <= 2, "red=({rr},{rg},{rb})");
        let (br, bg, bb) = ycbcr_to_rgb_studio_601(41, 240, 110);
        assert!(br <= 2 && bg <= 2 && bb >= 253, "blue=({br},{bg},{bb})");

        // RGB alpha thresholding (`Play!` `IPU.cpp` L1989): low-Y pure Blue `(0, 0, 255)` with
        // `TH0 = 64, TH1 = 128` must get `0x80` (opaque), NOT `0x00` (which Y-based checking would give!).
        assert_eq!(compute_csc_alpha(br, bg, bb, 64, 128), 0x80);
        assert_eq!(compute_csc_alpha(10, 20, 30, 64, 128), 0x00);
        assert_eq!(compute_csc_alpha(10, 80, 30, 64, 128), 0x40);
        assert_eq!(compute_csc_alpha(200, 10, 10, 64, 128), 0x80);

        // Run `CSC` (`MBC = 1`, `OFM = 0` RGB32) with `TH0 = 64, TH1 = 128` on a 384-byte 4:2:0 MB:
        // Top half Y=16 (black -> A=0x00), bottom half Y=41, Cb=240, Cr=110 (blue -> A=0x80).
        let mut ipu = IpuUnit::new();
        assert_eq!(ipu.write_cmd(0x9080_0040), IpuCmdOutcome::Completed); // TH0=0x40 (64), TH1=0x80 (128)
        let mut mb_in = [0u8; 384];
        mb_in[0..128].fill(16);
        mb_in[128..256].fill(41);
        mb_in[256..288].fill(128);
        mb_in[288..320].fill(240);
        mb_in[320..352].fill(128);
        mb_in[352..384].fill(110);

        assert_eq!(ipu.write_cmd(0x7000_0001), IpuCmdOutcome::Pending);
        let rgb32 = feed_and_run_to_completion(&mut ipu, &mb_in);
        assert_eq!(rgb32.len(), 1024);
        assert_eq!(&rgb32[0..4], &[0, 0, 0, 0x00]);
        let bot_pix = &rgb32[128 * 4..128 * 4 + 4];
        assert!(bot_pix[0] <= 2 && bot_pix[1] <= 2 && bot_pix[2] >= 253);
        assert_eq!(bot_pix[3], 0x80);

        // Run `CSC` (`MBC = 1`, `OFM = 1` RGB16, `DTE = 1`) and verify 512-byte output with dithering.
        let mut mid_gray = [0u8; 384];
        mid_gray[0..256].fill(128);
        mid_gray[256..384].fill(128);
        assert_eq!(ipu.write_cmd(0x7C00_0001), IpuCmdOutcome::Pending); // OFM=1, DTE=1, MBC=1
        let rgb16_dte = feed_and_run_to_completion(&mut ipu, &mid_gray);
        assert_eq!(rgb16_dte.len(), 512);
        // Dither shifts pixel (0,0) by -4 and pixel (1,0) by 0 across 8-to-5 boundary.
        let p00 = u16::from_le_bytes([rgb16_dte[0], rgb16_dte[1]]);
        let p10 = u16::from_le_bytes([rgb16_dte[2], rgb16_dte[3]]);
        assert_ne!(p00, p10);

        // Run `SETVQ` + `PACK` (`OFM = 0` INDX4 -> 128 B = 8 QWCs, low nibble = even pixel).
        let mut clut_bytes = [0u8; 32];
        let mut clut = [0u16; 16];
        clut[0] = 0x0000; // black
        clut[1] = 0x801F; // pure red
        clut[2] = 0x83E0; // pure green
        clut[3] = 0xFC00; // pure blue
        clut[15] = 0xFFFF; // white
        for (i, &c) in clut.iter().enumerate() {
            let le = c.to_le_bytes();
            clut_bytes[i * 2] = le[0];
            clut_bytes[i * 2 + 1] = le[1];
        }
        assert_eq!(ipu.write_cmd(0x6000_0000), IpuCmdOutcome::Pending);
        let _ = feed_and_run_to_completion(&mut ipu, &clut_bytes);

        let mut rgba_in = [0u8; 1024];
        for px in 0..256 {
            let color: [u8; 4] = match px & 3 {
                0 => [255, 0, 0, 0x80],     // -> idx 1
                1 => [0, 255, 0, 0x80],     // -> idx 2
                2 => [0, 0, 255, 0x80],     // -> idx 3
                _ => [255, 255, 255, 0x80], // -> idx 15
            };
            rgba_in[px * 4..px * 4 + 4].copy_from_slice(&color);
        }
        assert_eq!(ipu.write_cmd(0x8000_0001), IpuCmdOutcome::Pending); // PACK OFM=0 INDX4, MBC=1
        let indx4 = feed_and_run_to_completion(&mut ipu, &rgba_in);
        assert_eq!(indx4.len(), 128);
        assert_eq!(indx4[0], 0x21); // even px0 = 1 (low nibble), odd px1 = 2 (high nibble)
        assert_eq!(indx4[1], 0xF3); // even px2 = 3 (low nibble), odd px3 = 15 (high nibble)

        // Run `PACK` (`OFM = 1` RGB16 -> 512 B = 32 QWCs).
        assert_eq!(ipu.write_cmd(0x8800_0001), IpuCmdOutcome::Pending);
        let packed16 = feed_and_run_to_completion(&mut ipu, &rgba_in);
        assert_eq!(packed16.len(), 512);
        assert_eq!(u16::from_le_bytes([packed16[0], packed16[1]]), 0x801F); // red + A=1
        assert_eq!(u16::from_le_bytes([packed16[2], packed16[3]]), 0x83E0); // green + A=1
    }

    #[test]
    fn ipu_bdec_intra_and_non_intra_frame_and_field_dct() {
        // Build an intra macroblock where Y0=140, Y1=160, Y2=180, Y3=200, Cb=128, Cr=128 (IDP=0, Table 1 IVF=1).
        let mut bw = BitWriter::new();
        bw.push_intra_dc_only_mb([12, 20, 20, 20], 0, 0, true);
        // Append 8 zero bits so standalone `BDEC` sets `SCD = true`.
        bw.push(0x00, 8);
        let intra_stream = bw.finish_qwc_padded();

        // Frame DCT (`DT = 0`)
        let mut ipu = IpuUnit::new();
        ipu.write_ctrl(1 << 21); // IVF = 1 (Table 1)
                                 // BDEC: MBI=1 (bit 27), DCR=1 (bit 26), DT=0 (bit 25), QSC=4 (bits 20:16)
        assert_eq!(ipu.write_cmd(0x2C04_0000), IpuCmdOutcome::Pending);
        let frame_out = feed_and_run_to_completion(&mut ipu, &intra_stream);
        assert_eq!(frame_out.len(), 768);
        assert_eq!(ipu.cbp, 0x3F);
        assert!(ipu.scd);
        let sample_at = |buf: &[u8], idx: usize| -> i16 {
            i16::from_le_bytes([buf[idx * 2], buf[idx * 2 + 1]])
        };
        // Frame layout: rows 0..8 alternate Y0 (8px) then Y1 (8px); rows 8..16 alternate Y2 then Y3.
        assert_eq!(sample_at(&frame_out, 0), 140); // row 0 col 0 -> Y0
        assert_eq!(sample_at(&frame_out, 8), 160); // row 0 col 8 -> Y1
        assert_eq!(sample_at(&frame_out, 16), 140); // row 1 col 0 -> Y0
        assert_eq!(sample_at(&frame_out, 128), 180); // row 8 col 0 -> Y2
        assert_eq!(sample_at(&frame_out, 136), 200); // row 8 col 8 -> Y3
        assert_eq!(sample_at(&frame_out, 256), 128); // Cb
        assert_eq!(sample_at(&frame_out, 320), 128); // Cr

        // Field DCT (`DT = 1`)
        let mut ipu_f = IpuUnit::new();
        ipu_f.write_ctrl(1 << 21);
        // BDEC: MBI=1, DCR=1, DT=1 (bit 25), QSC=4
        assert_eq!(ipu_f.write_cmd(0x2E04_0000), IpuCmdOutcome::Pending);
        let field_out = feed_and_run_to_completion(&mut ipu_f, &intra_stream);
        assert_eq!(field_out.len(), 768);
        // Field layout: even rows come from (Y0, Y1) and odd rows come from (Y2, Y3).
        assert_eq!(sample_at(&field_out, 0), 140); // row 0 col 0 -> Y0
        assert_eq!(sample_at(&field_out, 8), 160); // row 0 col 8 -> Y1
        assert_eq!(sample_at(&field_out, 16), 180); // row 1 col 0 -> Y2
        assert_eq!(sample_at(&field_out, 24), 200); // row 1 col 8 -> Y3

        // Non-intra BDEC (`MBI = 0`): CBP = 32 (only Y0 coded: `1010`, 4 bits), first coeff `10` (+1), EOB `10`.
        let mut nbw = BitWriter::new();
        nbw.push(0x000A, 4); // CBP = 32 (bit 5 = Y0 only)
        nbw.push(0b10, 2); // first non-intra coeff: (run=0, level=+1)
        nbw.push(0b10, 2); // EOB (Table 0)
        nbw.push(0xFF, 8); // non-zero trailing bits -> SCD stays false
        let non_intra_stream = nbw.finish_qwc_padded();

        let mut ipu_ni = IpuUnit::new();
        // BDEC: MBI=0, DCR=0, DT=0, QSC=8 (linear scale 16) -> dequant DC = ((2*1+1)*16*16)/32 = 24 -> IDCT = 3
        assert_eq!(ipu_ni.write_cmd(0x2008_0000), IpuCmdOutcome::Pending);
        let ni_out = feed_and_run_to_completion(&mut ipu_ni, &non_intra_stream);
        assert_eq!(ni_out.len(), 768);
        assert_eq!(ipu_ni.cbp, 32);
        assert!(!ipu_ni.scd);
        assert_eq!(sample_at(&ni_out, 0), 3); // Y0 coded
        assert_eq!(sample_at(&ni_out, 8), 0); // Y1 uncoded -> 0
        assert_eq!(sample_at(&ni_out, 256), 0); // Cb uncoded -> 0
    }

    #[test]
    fn ipu_idec_macroblock_stuffing_mbai_gt1_dc_reset_sgn_and_start_code() {
        let mut bw = BitWriter::new();
        // MB 0: MBTYPE(I) = `1` (intra), shift Y DC predictor from 128 -> 188 (+60), Cb/Cr = 128.
        bw.push(0b1, 1);
        bw.push_intra_dc_only_mb([60, 0, 0, 0], 0, 0, false);

        // 2× macroblock stuffing (`0000 0001 111`) + MBAI = 1 (`1`): DC predictor MUST NOT reset (stays 188).
        bw.push(0x000F, 11);
        bw.push(0x000F, 11);
        bw.push(0b1, 1);
        bw.push(0b1, 1); // MBTYPE(I)
        bw.push_intra_dc_only_mb([0, 0, 0, 0], 0, 0, false);

        // Macroblock stuffing + MBAI = 2 (`011`, > 1): DC predictor MUST reset to 128 (ISO/IEC 13818-2 §7.2.1)!
        bw.push(0x000F, 11);
        bw.push(0b011, 3); // MBAI = 2
        bw.push(0b1, 1); // MBTYPE(I)
        bw.push_intra_dc_only_mb([0, 0, 0, 0], 0, 0, false);

        // Macroblock escape (`0000 0001 000`, +33) + MBAI = 1 (`1`, total 34 > 1) + QSC override:
        // First shift MB 2's dc_pred away? Actually verify MB 3 also resets cleanly after MB 2 + escape!
        // Let's test MB 3 with +40 (dc=168), then escape + MBAI=1 -> MB 4 with diff=0 resets back to 128!
        bw.push(0b1, 1); // MBAI = 1
        bw.push(0b01, 2); // MBTYPE(I) with quant override (`0x11`)
        bw.push(8, 5); // new QSC = 8
        bw.push_intra_dc_only_mb([40, 0, 0, 0], 0, 0, false); // Y = 168

        bw.push(0x0008, 11); // macroblock escape (+33)
        bw.push(0b1, 1); // MBAI = 1 -> total increment = 34 > 1 -> reset DC to 128!
        bw.push(0b1, 1); // MBTYPE(I)
        bw.push_intra_dc_only_mb([0, 0, 0, 0], 0, 0, false);

        // Byte-align and append next slice/sequence start code `0x0000_01B7`.
        bw.align_byte();
        bw.push(0x0000_01B7, 32);
        let stream = bw.finish_qwc_padded();

        let mut ipu = IpuUnit::new();
        // IDEC: OFM=0 (RGB32), DTE=0, SGN=0, DTD=0, QSC=4, FB=0
        assert_eq!(ipu.write_cmd(0x1004_0000), IpuCmdOutcome::Pending);
        let out = feed_and_run_to_completion(&mut ipu, &stream);
        assert_eq!(out.len(), 5 * 1024);
        assert!(!ipu.ecd);
        assert!(ipu.scd);
        // Start code `0x0000_01B7` must remain unconsumed at `IPU_TOP`!
        assert_eq!(ipu.read_top64() & (1u64 << 63), 0);
        assert_eq!(ipu.read_top64() as u32, 0x0000_01B7);

        let rgb_188 = ycbcr_to_rgb_studio_601(188, 128, 128);
        let rgb_168 = ycbcr_to_rgb_studio_601(168, 128, 128);
        let rgb_128 = ycbcr_to_rgb_studio_601(128, 128, 128);

        assert_eq!(&out[0..4], &[rgb_188.0, rgb_188.1, rgb_188.2, 0x80]); // MB 0: Y=188
        assert_eq!(&out[1024..1028], &[rgb_188.0, rgb_188.1, rgb_188.2, 0x80]); // MB 1 (stuffing + MBAI=1): inherited Y=188!
        assert_eq!(&out[2048..2052], &[rgb_128.0, rgb_128.1, rgb_128.2, 0x80]); // MB 2 (MBAI=2 > 1): reset Y=128!
        assert_eq!(&out[3072..3076], &[rgb_168.0, rgb_168.1, rgb_168.2, 0x80]); // MB 3: shifted Y=168
        assert_eq!(&out[4096..4100], &[rgb_128.0, rgb_128.1, rgb_128.2, 0x80]); // MB 4 (escape +33 + MBAI=1): reset Y=128!

        // Verify `IDEC.SGN = 1` (bit 25): output RGB channels subtract 128 with unsigned wrap.
        let mut ipu_sgn = IpuUnit::new();
        assert_eq!(ipu_sgn.write_cmd(0x1204_0000), IpuCmdOutcome::Pending); // SGN=1
        let out_sgn = feed_and_run_to_completion(&mut ipu_sgn, &stream);
        assert_eq!(out_sgn.len(), 5 * 1024);
        assert_eq!(
            &out_sgn[0..4],
            &[
                rgb_188.0.wrapping_sub(128),
                rgb_188.1.wrapping_sub(128),
                rgb_188.2.wrapping_sub(128),
                0x80,
            ]
        );
    }
}

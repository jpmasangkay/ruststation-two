//! Graphics Synthesizer Interface (`GIF`, `0x1000_3000..=0x1000_30A0` & `0x1000_6000..=0x1000_6FFF`).
//!
//! Primary source references (`local/ps2tek/index.html`):
//! - `#gif`, `#gifio`, `#giftags`, `#gifdataformats`, `#gifpath3masking`:
//!   * `PATH1` (`VU1 XGKICK`, live VU1 Data Memory streaming with modulo-1024 QWC wraparound) >
//!     `PATH2` (`VIF1 DIRECT` / `DIRECTHL`) > `PATH3` (`DMAC D2` / `0x1000_6000` 16-QWC FIFO).
//!   * `GIF_CTRL` (`0x1000_3000`, W): bit 0 `RST` (reset GIF), bit 3 `PSE` (pause).
//!   * `GIF_MODE` (`0x1000_3010`, W): bit 0 `M3R` (mask PATH3; deferred until ongoing DMA ends), bit 2 `IMT` (intermittent mode).
//!   * `GIF_STAT` (`0x1000_3020`, R): `0=M3R`, `1=M3P`, `2=IMT`, `3=PSE`, `5=IP3`, `6=P3Q`, `7=P2Q`,
//!     `8=P1Q`, `9=OPH`, `10..=11=APATH`, `12=DIR`, `24..=28=FQC` (`0..=16`).
//!   * `GIF_TAG0..3` (`0x1000_3040..=0x1000_3070`, R), `GIF_CNT` (`0x1000_3080`, R),
//!     `GIF_P3CNT` (`0x1000_3090`, R), `GIF_P3TAG` (`0x1000_30A0`, R): readable only when `GIF_CTRL.PSE == 1`.

use ps2_common::Reg128;

use crate::bus::gs_stub::{gs_reg, GsPrivilegedStub};
use crate::bus::intc::EeIntc;
pub use ps2_gs::{decode_packed_qwc, GifDataFormat, GifTag};

/// Capacity of the `PATH3` hardware GIF FIFO (`16` quadwords per `ps2tek` `#gifpath3masking`).
pub const PATH3_FIFO_CAPACITY: usize = 16;

/// Pre-allocated `PATH2` input/staging FIFO capacity (quadwords).
const PATH2_QUEUE_CAPACITY: usize = 4096;

/// Pre-allocated `PATH1` queue capacity (quadwords; matches `PATH2` capacity for async MTVU `XGKICK` bursts).
const PATH1_QUEUE_CAPACITY: usize = 4096;

/// Size in bytes of `VU1` Data Memory (`16 KB` = `1024` quadwords; `ps2tek` `#memorymap`, `FETCHED`).
pub const VU1_DATA_MEM_SIZE: usize = 0x4000;

/// 10-bit quadword address mask for `VU1` Data Memory (`0..=1023`, wrapping modulo `16 KB`).
pub const VU1_DATA_QWC_MASK: u16 = 0x03FF;

/// Explicit safety cap on quadwords consumed by a single `VU1 XGKICK` `PATH1` transfer
/// lacking `EOP == 1` (`G-035`).
pub const MAX_PATH1_QWC_PER_KICK: u32 = 65_536;

/// Fixed number of captured `PATH2` packet metadata records for Step 3 diagnostics.
const CAPTURE_META_SLOTS: usize = 256;

/// Result of stepping [`GifUnit`] by one BUSCLK beat (`1` GIFtag or payload QWC).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct GifStepOutcome {
    /// `true` when GIF consumed input or completed a state transition on this beat.
    pub progressed: bool,
    /// `true` when an active `PATH1 XGKICK` transfer finished and promoted a queued second `XGKICK`,
    /// releasing any `VU1` second-`XGKICK` stall (`ps2tek` `#vupipelining`, `FETCHED`).
    pub path1_stall_released: bool,
}

/// Active GIF arbitration path index (`GIF_STAT.APATH`).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum GifPath {
    Path1 = 1,
    Path2 = 2,
    Path3 = 3,
}

impl GifPath {
    #[inline(always)]
    const fn cursor_index(self) -> usize {
        (self as usize) - 1
    }
}

/// Metadata for a captured `VIF1 DIRECT`/`DIRECTHL` (`PATH2`) transfer (Step 3 diagnostics).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct GifPacketMeta {
    pub declared_qwc: u32,
    pub actual_qwc: u32,
    pub is_hl: bool,
    pub completed: bool,
    start_idx: usize,
}

#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
struct GifPathCursor {
    tag_loaded: bool,
    tag: GifTag,
    remaining_loops: u16,
    cur_reg_idx: u8,
    sub_qwc_half: u8,
}

impl GifPathCursor {
    fn reset(&mut self) {
        *self = Self::default();
    }
}

/// Pre-allocated fixed-capacity circular buffer of 128-bit quadwords (zero hot-path allocations).
#[derive(Clone, Debug, PartialEq, Eq)]
struct QwcFifo {
    buf: Box<[Reg128]>,
    head: usize,
    len: usize,
}

impl QwcFifo {
    fn with_capacity(capacity: usize) -> Self {
        Self {
            buf: vec![Reg128::ZERO; capacity].into_boxed_slice(),
            head: 0,
            len: 0,
        }
    }

    #[inline(always)]
    fn len(&self) -> usize {
        self.len
    }

    #[inline(always)]
    fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline(always)]
    fn is_full(&self) -> bool {
        self.len >= self.buf.len()
    }

    #[inline]
    fn clear(&mut self) {
        self.head = 0;
        self.len = 0;
    }

    #[inline]
    fn push(&mut self, val: Reg128) -> bool {
        if self.is_full() {
            return false;
        }
        let tail = (self.head + self.len) % self.buf.len();
        self.buf[tail] = val;
        self.len += 1;
        true
    }

    #[inline]
    fn peek(&self) -> Option<Reg128> {
        if self.len == 0 {
            None
        } else {
            Some(self.buf[self.head])
        }
    }

    #[inline]
    fn pop(&mut self) -> Option<Reg128> {
        if self.len == 0 {
            return None;
        }
        let val = self.buf[self.head];
        self.head = (self.head + 1) % self.buf.len();
        self.len -= 1;
        Some(val)
    }
}

/// Full Phase 2a Graphics Synthesizer Interface (`GIF`) unit.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GifUnit {
    /// `GIF_CTRL.PSE` (bit 3): pause GIF transfers.
    paused: bool,
    /// `GIF_MODE.M3R` (bit 0): active `PATH3` mask from `GIF_MODE`.
    m3r: bool,
    /// Pending `M3R = 1` written while `D2` DMA or `PATH3` packet was ongoing (`ps2tek` `#gifio`).
    // TODO(verify): `ps2tek` notes "When PATH3 is masked by this register and GIF DMA is ongoing,
    // the mask applies once GIF DMA ends its transfer"; verify exact boundary (`D2` end vs packet `EOP`).
    pending_m3r: bool,
    /// Tracks whether `DMAC D2` (`PATH3`) currently has an ongoing DMA transfer.
    path3_dma_ongoing: bool,
    /// `GIF_STAT.M3P` (bit 1): `PATH3` masked by `VIF1 MSKPATH3`.
    pub m3p_vif1: bool,
    /// `GIF_MODE.IMT` (bit 2): intermittent mode (`PATH3` yields to `PATH1`/`PATH2`).
    imt: bool,
    /// `GIF_STAT.IP3` (bit 5): `PATH3` was interrupted and awaits resumption.
    ip3: bool,
    /// Currently arbitrated active transfer path (`APATH`).
    active_path: Option<GifPath>,
    /// Per-path GIFtag & loop cursors (`[Path1, Path2, Path3]`).
    cursors: [GifPathCursor; 3],
    /// Most recently parsed GIFtag raw words (`GIF_TAG0..3`).
    last_tag_words: [u32; 4],
    /// Internal `Q` register initialized to `1.0f` (`0x3F80_0000`) on `NLOOP > 0` GIFtag (`#giftags`).
    internal_q: u32,
    /// Live `VU1 XGKICK` `PATH1` QWC read pointer (`0..=1023`, wraps modulo `16 KB`; `None` when idle).
    path1_active_addr: Option<u16>,
    /// 1-deep queued second `VU1 XGKICK` QWC starting address waiting behind `path1_active_addr`.
    path1_queued_addr: Option<u16>,
    /// Number of QWCs consumed by the current `XGKICK` stream (bounded by [`MAX_PATH1_QWC_PER_KICK`]).
    path1_qwc_count: u32,
    /// Pre-allocated input queues for `PATH1` (unit tests), `PATH2`, and `PATH3` (`16` QWCs for `PATH3`).
    path1_queue: QwcFifo,
    path2_queue: QwcFifo,
    path3_queue: QwcFifo,
    /// Total `PATH2` (`VIF1 DIRECT`/`DIRECTHL`) packets received (for Step 3 regression tests).
    pub total_packets: u64,
    /// Pre-allocated capture buffer for `PATH2` packet inspection (Step 3 diagnostics).
    capture_buf: Box<[Reg128]>,
    capture_write_pos: usize,
    capture_meta: [GifPacketMeta; CAPTURE_META_SLOTS],
    capture_count: usize,
    capture_active: bool,
}

impl Default for GifUnit {
    fn default() -> Self {
        Self::new()
    }
}

impl GifUnit {
    /// Create a newly reset [`GifUnit`] with pre-allocated fixed buffers.
    pub fn new() -> Self {
        Self {
            paused: false,
            m3r: false,
            pending_m3r: false,
            path3_dma_ongoing: false,
            m3p_vif1: false,
            imt: false,
            ip3: false,
            active_path: None,
            cursors: [GifPathCursor::default(); 3],
            last_tag_words: [0; 4],
            internal_q: 0x3F80_0000,
            path1_active_addr: None,
            path1_queued_addr: None,
            path1_qwc_count: 0,
            path1_queue: QwcFifo::with_capacity(PATH1_QUEUE_CAPACITY),
            path2_queue: QwcFifo::with_capacity(PATH2_QUEUE_CAPACITY),
            path3_queue: QwcFifo::with_capacity(PATH3_FIFO_CAPACITY),
            total_packets: 0,
            capture_buf: vec![Reg128::ZERO; PATH2_QUEUE_CAPACITY].into_boxed_slice(),
            capture_write_pos: 0,
            capture_meta: [GifPacketMeta::default(); CAPTURE_META_SLOTS],
            capture_count: 0,
            capture_active: false,
        }
    }

    /// Reset all GIF queues, cursors, mode/control bits, and active path state (`GIF_CTRL.RST`).
    // TODO(verify): verify on real hardware whether `GIF_CTRL.RST` clears `M3P` (`VIF1 MSKPATH3`).
    pub fn reset(&mut self) {
        self.paused = false;
        self.m3r = false;
        self.pending_m3r = false;
        self.path3_dma_ongoing = false;
        self.m3p_vif1 = false;
        self.imt = false;
        self.ip3 = false;
        self.active_path = None;
        for cursor in &mut self.cursors {
            cursor.reset();
        }
        self.last_tag_words = [0; 4];
        self.internal_q = 0x3F80_0000;
        self.path1_active_addr = None;
        self.path1_queued_addr = None;
        self.path1_qwc_count = 0;
        self.path1_queue.clear();
        self.path2_queue.clear();
        self.path3_queue.clear();
        self.capture_write_pos = 0;
        self.capture_count = 0;
        self.capture_active = false;
    }

    /// Return `true` when `GIF_CTRL.PSE` (pause) is set.
    #[inline(always)]
    pub const fn is_paused(&self) -> bool {
        self.paused
    }

    /// Return `true` when `GIF_MODE.IMT` (intermittent `PATH3` mode) is set.
    #[inline(always)]
    pub const fn is_imt(&self) -> bool {
        self.imt
    }

    /// Return `true` if `PATH3` is currently executing an `IMAGE` (`FLG=2|3`) primitive.
    #[inline]
    pub fn path3_image_active(&self) -> bool {
        self.active_path == Some(GifPath::Path3)
            && self.cursors[GifPath::Path3.cursor_index()].tag_loaded
            && self.cursors[GifPath::Path3.cursor_index()].tag.format == GifDataFormat::Image
    }

    /// Return `true` if `PATH1` currently has an active live `VU1 XGKICK` transfer.
    #[inline(always)]
    pub const fn path1_stream_active(&self) -> bool {
        self.path1_active_addr.is_some()
    }

    /// Initiate or queue a `VU1 XGKICK` `PATH1` transfer starting at `addr_qwc & 0x3FF`.
    ///
    /// Returns `false` if `PATH1` was idle and started immediately (VU1 continues concurrently), or
    /// `true` if an earlier `PATH1` transfer was already active and this kick was queued (the
    /// instruction after the second `XGKICK` must stall until the first finishes; `ps2tek`
    /// `#vupipelining`, `FETCHED`).
    pub fn kick_path1_xgkick(&mut self, addr_qwc: u16) -> bool {
        let addr = addr_qwc & VU1_DATA_QWC_MASK;
        let queue_busy = !self.path1_queue.is_empty() || self.active_path == Some(GifPath::Path1);
        if self.path1_active_addr.is_none() && !queue_busy {
            self.path1_active_addr = Some(addr);
            self.path1_qwc_count = 0;
            false
        } else {
            if let Some(prev_queued) = self.path1_queued_addr {
                tracing::warn!(
                    prev_queued,
                    new_addr = addr,
                    "GIF PATH1 second-XGKICK queue slot overwritten before prior handoff"
                );
            }
            self.path1_queued_addr = Some(addr);
            true
        }
    }

    /// Return `true` if `PATH1` has active or queued work.
    #[inline]
    pub fn is_path1_busy(&self) -> bool {
        self.path1_active_addr.is_some()
            || self.path1_queued_addr.is_some()
            || !self.path1_queue.is_empty()
            || self.active_path == Some(GifPath::Path1)
    }

    /// Return `true` if `PATH2` has active or queued work.
    #[inline]
    pub fn is_path2_busy(&self) -> bool {
        !self.path2_queue.is_empty() || self.active_path == Some(GifPath::Path2)
    }

    /// Return `true` if `PATH3` is currently mid-packet (`active_path == Some(GifPath::Path3)`).
    #[inline(always)]
    pub fn is_path3_active(&self) -> bool {
        self.active_path == Some(GifPath::Path3)
    }

    /// Return `true` if the `PATH3` 16-QWC FIFO currently holds queued quadwords.
    #[inline(always)]
    pub fn has_path3_queued(&self) -> bool {
        !self.path3_queue.is_empty()
    }

    /// Return `true` if a `PATH3` `IMAGE` packet was interrupted in `IMT` mode (`GIF_STAT.IP3 == 1`).
    #[inline(always)]
    pub const fn is_ip3(&self) -> bool {
        self.ip3
    }

    /// Return `true` if `PATH3` is currently masked by `GIF_MODE.M3R` or `VIF1 MSKPATH3`.
    #[inline(always)]
    pub fn is_path3_masked(&self) -> bool {
        self.path3_masked()
    }

    /// Return `true` if `PATH3` has active, interrupted, or queued work.
    #[inline]
    pub fn is_path3_busy(&self) -> bool {
        !self.path3_queue.is_empty()
            || self.active_path == Some(GifPath::Path3)
            || self.ip3
            || self.path3_dma_ongoing
    }

    /// Return `true` if `PATH1` or `PATH2` has active or queued work (`VIF1 FLUSH` / `MSCALF`).
    #[inline]
    pub fn is_path1_or_path2_busy(&self) -> bool {
        self.is_path1_busy() || self.is_path2_busy()
    }

    /// Return `true` if `PATH1` queue has space for another quadword (`MTVU` drain backpressure).
    #[inline(always)]
    pub fn can_accept_path1_qwc(&self) -> bool {
        !self.path1_queue.is_full()
    }

    /// Return `true` if `PATH2` queue has space for another quadword (`MTVU` drain backpressure).
    #[inline(always)]
    pub fn can_accept_path2_qwc(&self) -> bool {
        !self.path2_queue.is_full()
    }

    /// Return `true` when ALL three GIF paths (`PATH1`, `PATH2`, `PATH3`) are completely idle:
    /// no active arbitrated path, no queued or live-`VU1` quadwords, no interrupted `PATH3`
    /// (`IP3`), and no half-decoded GIFtag cursors on any path.
    ///
    /// Used by mid-run `.gs` snapshot deferral so a captured stream always begins on a clean
    /// GIFtag boundary with zero hidden per-path decoder state.
    #[inline]
    pub fn is_all_paths_idle(&self) -> bool {
        self.active_path.is_none()
            && self.path1_active_addr.is_none()
            && self.path1_queued_addr.is_none()
            && self.path1_queue.is_empty()
            && self.path2_queue.is_empty()
            && self.path3_queue.is_empty()
            && !self.ip3
            && !self.cursors[0].tag_loaded
            && !self.cursors[1].tag_loaded
            && !self.cursors[2].tag_loaded
    }

    /// Return `true` when all GIF path cursors are at clean packet boundaries (`active_path` is
    /// `None`, `!ip3`, no cursor has a loaded GIFtag) AND the very next beat selected by
    /// [`Self::step_with_vu1_mem`] is a non-empty `PACKED`/`REGLIST` GIFtag with `PRE == 1`
    /// (which immediately writes `PRIM`, resetting any leftover strip/fan tail vertices in the GS
    /// vertex queue before any subsequent vertex kick can observe them).
    pub fn next_step_resets_prim_from_idle(
        &self,
        gs: &GsPrivilegedStub,
        vu1_data: Option<&[u8]>,
    ) -> bool {
        if self.paused
            || gs.busdir_gs_to_ee()
            || self.active_path.is_some()
            || self.ip3
            || self.cursors[0].tag_loaded
            || self.cursors[1].tag_loaded
            || self.cursors[2].tag_loaded
        {
            return false;
        }
        let Some(path) = self.select_next_path(vu1_data.is_some()) else {
            return false;
        };
        let Some(qwc) = self.peek_path_qwc(path, vu1_data) else {
            return false;
        };
        let tag = GifTag::from_qwc(qwc);
        tag.pre
            && tag.nloop > 0
            && matches!(tag.format, GifDataFormat::Packed | GifDataFormat::Reglist)
    }

    /// Return `true` if any GIF path has active, interrupted, or unmasked queued work (`VIF1 FLUSHA`).
    ///
    /// Masked `PATH3` FIFO/interrupted work (`M3R` / `M3P`) cannot start until unmasked, so it must
    /// not block `VIF1 FLUSHA` (an already-started `active_path == Some(Path3)` still finishes to `EOP`).
    #[inline]
    pub fn is_any_path_busy(&self) -> bool {
        self.is_path1_or_path2_busy()
            || self.active_path.is_some()
            || (!self.path3_masked() && (!self.path3_queue.is_empty() || self.ip3))
    }

    /// Return the current number of quadwords buffered in the `PATH3` 16-QWC FIFO.
    #[inline(always)]
    pub fn path3_fifo_len(&self) -> usize {
        self.path3_queue.len()
    }

    /// Return `true` if the `PATH3` 16-QWC FIFO can accept another quadword (`DMAC D2` backpressure).
    #[inline(always)]
    pub fn can_accept_path3_qwc(&self) -> bool {
        !self.path3_queue.is_full()
    }

    /// Push one 128-bit quadword into the `PATH3` 16-QWC FIFO (`DMAC D2` or `0x1000_6000`).
    #[inline]
    pub fn push_path3_qwc(&mut self, qwc: Reg128) -> bool {
        self.path3_queue.push(qwc)
    }

    /// Push one 128-bit quadword into the `PATH1` queue (Phase 2a unit tests; `XGKICK` in Phase 2b / `MTVU`).
    #[inline]
    pub fn push_path1_qwc(&mut self, qwc: Reg128) -> bool {
        self.path1_queue.push(qwc)
    }

    /// Abort a truncated queued `PATH1` (`MTVU`) packet that reached `MAX_PATH1_QWC_PER_KICK`
    /// without `EOP == 1`, mirroring the live `PATH1` safety bound so `GifUnit` never wedges.
    pub fn abort_truncated_path1_queue(&mut self) {
        self.cursors[GifPath::Path1.cursor_index()].reset();
        if self.active_path == Some(GifPath::Path1) {
            let _ = self.finish_path_packet(GifPath::Path1);
        }
    }

    /// Called when `DMAC D2` starts so `GIF_MODE.M3R` defers until DMA end.
    #[inline]
    pub fn on_path3_dma_start(&mut self) {
        self.path3_dma_ongoing = true;
    }

    /// Called when `DMAC D2` completes so a deferred `GIF_MODE.M3R` mask takes effect.
    #[inline]
    pub fn on_path3_dma_end(&mut self) {
        self.path3_dma_ongoing = false;
        if self.pending_m3r && self.active_path != Some(GifPath::Path3) {
            self.m3r = true;
            self.pending_m3r = false;
        }
    }

    /// Return `true` when `VIF1 DIRECT` (`is_hl = false`) or `DIRECTHL` (`is_hl = true`) can push data.
    #[inline]
    pub fn can_accept_vif1_direct(&self, is_hl: bool) -> bool {
        if self.paused || self.path2_queue.is_full() || self.path3_image_active() {
            return false;
        }
        if !is_hl && self.active_path == Some(GifPath::Path3) && !self.imt {
            return false;
        }
        true
    }

    /// Begin capturing and queuing a `VIF1 DIRECT`/`DIRECTHL` (`PATH2`) transfer.
    pub fn begin_vif1_direct(&mut self, declared_qwc: u32, is_hl: bool) {
        if self.capture_active {
            self.finish_vif1_direct();
        }
        let slot = (self.total_packets as usize) % CAPTURE_META_SLOTS;
        self.capture_meta[slot] = GifPacketMeta {
            declared_qwc,
            actual_qwc: 0,
            is_hl,
            completed: false,
            start_idx: self.capture_write_pos,
        };
        self.total_packets += 1;
        if self.capture_count < CAPTURE_META_SLOTS {
            self.capture_count += 1;
        }
        self.capture_active = true;
    }

    /// Push one payload quadword of an active `VIF1 DIRECT`/`DIRECTHL` packet into `PATH2`.
    pub fn push_vif1_direct_qwc(&mut self, qwc: Reg128) {
        if !self.path2_queue.push(qwc) {
            tracing::warn!("GIF PATH2 queue full; dropping DIRECT quadword");
        }
        if self.capture_active {
            let cap = self.capture_buf.len();
            self.capture_buf[self.capture_write_pos % cap] = qwc;
            self.capture_write_pos = (self.capture_write_pos + 1) % cap;
            let slot = ((self.total_packets - 1) as usize) % CAPTURE_META_SLOTS;
            self.capture_meta[slot].actual_qwc =
                self.capture_meta[slot].actual_qwc.saturating_add(1);
        }
    }

    /// Mark the active `VIF1 DIRECT`/`DIRECTHL` transfer complete in diagnostic capture metadata.
    pub fn finish_vif1_direct(&mut self) {
        if self.capture_active && self.total_packets > 0 {
            let slot = ((self.total_packets - 1) as usize) % CAPTURE_META_SLOTS;
            self.capture_meta[slot].completed = true;
            self.capture_active = false;
        }
    }
}

impl crate::vif::VifGifSink for GifUnit {
    #[inline(always)]
    fn set_mskpath3(&mut self, masked: bool) {
        self.m3p_vif1 = masked;
    }

    #[inline(always)]
    fn is_path1_or_path2_busy(&self) -> bool {
        GifUnit::is_path1_or_path2_busy(self)
    }

    #[inline(always)]
    fn is_any_path_busy(&self) -> bool {
        GifUnit::is_any_path_busy(self)
    }

    #[inline(always)]
    fn is_paused(&self) -> bool {
        GifUnit::is_paused(self)
    }

    #[inline(always)]
    fn can_accept_vif1_direct(&self, is_hl: bool) -> bool {
        GifUnit::can_accept_vif1_direct(self, is_hl)
    }

    #[inline(always)]
    fn begin_vif1_direct(&mut self, declared_qwc: u32, is_hl: bool) {
        GifUnit::begin_vif1_direct(self, declared_qwc, is_hl);
    }

    #[inline(always)]
    fn push_vif1_direct_qwc(&mut self, qwc: Reg128) {
        GifUnit::push_vif1_direct_qwc(self, qwc);
    }

    #[inline(always)]
    fn finish_vif1_direct(&mut self) {
        GifUnit::finish_vif1_direct(self);
    }
}

impl GifUnit {
    /// Return the most recent `VIF1` `DIRECT`/`DIRECTHL` packet metadata (Step 3 diagnostics).
    pub fn last_packet(&self) -> Option<GifPacketMeta> {
        if self.capture_count == 0 {
            None
        } else {
            let slot = ((self.total_packets - 1) as usize) % CAPTURE_META_SLOTS;
            Some(self.capture_meta[slot])
        }
    }

    /// Read quadword `qwc_idx` from a captured `PATH2` packet (Step 3 diagnostics).
    pub fn read_packet_qwc(&self, meta: &GifPacketMeta, qwc_idx: usize) -> Option<Reg128> {
        if qwc_idx >= (meta.actual_qwc as usize) {
            return None;
        }
        let cap = self.capture_buf.len();
        Some(self.capture_buf[(meta.start_idx + qwc_idx) % cap])
    }

    #[inline(always)]
    fn path3_masked(&self) -> bool {
        self.m3r || self.m3p_vif1
    }

    #[inline]
    fn queue_for_path(&self, path: GifPath) -> &QwcFifo {
        match path {
            GifPath::Path1 => &self.path1_queue,
            GifPath::Path2 => &self.path2_queue,
            GifPath::Path3 => &self.path3_queue,
        }
    }

    #[inline]
    fn queue_for_path_mut(&mut self, path: GifPath) -> &mut QwcFifo {
        match path {
            GifPath::Path1 => &mut self.path1_queue,
            GifPath::Path2 => &mut self.path2_queue,
            GifPath::Path3 => &mut self.path3_queue,
        }
    }

    #[inline(always)]
    fn has_path1_data(&self, has_vu1_mem: bool) -> bool {
        (has_vu1_mem && self.path1_active_addr.is_some()) || !self.path1_queue.is_empty()
    }

    #[inline]
    fn peek_path_qwc(&self, path: GifPath, vu1_data: Option<&[u8]>) -> Option<Reg128> {
        if path == GifPath::Path1 {
            debug_assert!(self.path1_queue.is_empty() || self.path1_active_addr.is_none());
            if !self.path1_queue.is_empty() {
                return self.path1_queue.peek();
            }
            if let Some(addr) = self.path1_active_addr {
                let mem = vu1_data?;
                debug_assert!(mem.len() >= VU1_DATA_MEM_SIZE);
                if mem.len() < VU1_DATA_MEM_SIZE {
                    return None;
                }
                let off = usize::from(addr & VU1_DATA_QWC_MASK) * 16;
                let mut bytes = [0u8; 16];
                bytes.copy_from_slice(&mem[off..off + 16]);
                return Some(Reg128::from_u128(u128::from_le_bytes(bytes)));
            }
        }
        self.queue_for_path(path).peek()
    }

    #[inline]
    fn consume_path_qwc(&mut self, path: GifPath) {
        if path == GifPath::Path1 {
            debug_assert!(self.path1_queue.is_empty() || self.path1_active_addr.is_none());
            if !self.path1_queue.is_empty() {
                let _ = self.path1_queue.pop();
                return;
            }
            if let Some(addr) = self.path1_active_addr {
                self.path1_active_addr = Some(addr.wrapping_add(1) & VU1_DATA_QWC_MASK);
                self.path1_qwc_count = self.path1_qwc_count.saturating_add(1);
                return;
            }
        }
        let _ = self.queue_for_path_mut(path).pop();
    }

    /// Return `true` if `GIF` currently has unblocked work that [`Self::step`] can execute.
    pub fn can_step(&self, gs: &GsPrivilegedStub) -> bool {
        self.can_step_with_vu1_mem(gs, None)
    }

    /// Return `true` if `GIF` currently has unblocked work (including live `VU1 XGKICK` `PATH1`).
    pub fn can_step_with_vu1_mem(&self, gs: &GsPrivilegedStub, vu1_data: Option<&[u8]>) -> bool {
        if self.paused || gs.busdir_gs_to_ee() {
            return false;
        }
        let has_vu1 = vu1_data.is_some();
        let candidate = match self.active_path {
            Some(GifPath::Path3)
                if self.imt
                    && self.cursors[GifPath::Path3.cursor_index()].sub_qwc_half == 0
                    && (self.has_path1_data(has_vu1) || !self.path2_queue.is_empty()) =>
            {
                if self.has_path1_data(has_vu1) {
                    Some(GifPath::Path1)
                } else {
                    Some(GifPath::Path2)
                }
            }
            Some(p) => Some(p),
            None => self.select_next_path(has_vu1),
        };
        let Some(path) = candidate else {
            return false;
        };
        let Some(qwc) = self.peek_path_qwc(path, vu1_data) else {
            return false;
        };
        if !gs.signal_stalled() {
            return true;
        }
        !self.next_step_would_hit_signal(path, qwc)
    }

    /// Read a 32-bit GIF register (`0x1000_3000..=0x1000_30FF`). Reads never advance GIF state.
    pub fn read32(&self, paddr: u32, gs_busdir_gs_to_ee: bool) -> u32 {
        match paddr & 0xFF {
            0x20 => {
                let mut stat = 0u32;
                if self.m3r {
                    stat |= 1 << 0;
                }
                if self.m3p_vif1 {
                    stat |= 1 << 1;
                }
                if self.imt {
                    stat |= 1 << 2;
                }
                if self.paused {
                    stat |= 1 << 3;
                }
                if self.ip3 {
                    stat |= 1 << 5;
                }
                if !self.path3_queue.is_empty() || self.ip3 {
                    stat |= 1 << 6;
                }
                if !self.path2_queue.is_empty() || self.active_path == Some(GifPath::Path2) {
                    stat |= 1 << 7;
                }
                if self.path1_active_addr.is_some()
                    || self.path1_queued_addr.is_some()
                    || !self.path1_queue.is_empty()
                    || self.active_path == Some(GifPath::Path1)
                {
                    stat |= 1 << 8;
                }
                if self.active_path.is_some() {
                    stat |= 1 << 9;
                }
                if let Some(apath) = self.active_path {
                    stat |= (apath as u32) << 10;
                }
                if gs_busdir_gs_to_ee {
                    stat |= 1 << 12;
                }
                let fqc = (self.path3_queue.len().min(PATH3_FIFO_CAPACITY)) as u32;
                stat | ((fqc & 0x1F) << 24)
            }
            // `GIF_TAG0..3`, `GIF_CNT`, `GIF_P3CNT`, `GIF_P3TAG` are strictly `PSE`-gated (`#gifio`).
            0x40 => {
                if self.paused {
                    self.last_tag_words[0]
                } else {
                    0
                }
            }
            0x50 => {
                if self.paused {
                    self.last_tag_words[1]
                } else {
                    0
                }
            }
            0x60 => {
                if self.paused {
                    self.last_tag_words[2]
                } else {
                    0
                }
            }
            0x70 => {
                if self.paused {
                    self.last_tag_words[3]
                } else {
                    0
                }
            }
            0x80 => {
                if !self.paused {
                    return 0;
                }
                let Some(path) = self.active_path else {
                    return 0;
                };
                let cursor = &self.cursors[path.cursor_index()];
                let nloop = u32::from(cursor.remaining_loops) & 0x7FFF;
                let reg_desc = if cursor.tag_loaded
                    && cursor.remaining_loops > 0
                    && cursor.tag.format != GifDataFormat::Image
                {
                    u32::from((cursor.cur_reg_idx + 1) & 0xF)
                } else {
                    0
                };
                let vu_addr = if path == GifPath::Path1 {
                    self.path1_active_addr
                        .map_or(0, |addr| u32::from(addr & VU1_DATA_QWC_MASK))
                } else {
                    0
                };
                nloop | (reg_desc << 16) | (vu_addr << 20)
            }
            0x90 => {
                if self.paused && self.ip3 {
                    u32::from(self.cursors[GifPath::Path3.cursor_index()].remaining_loops) & 0x7FFF
                } else {
                    0
                }
            }
            0xA0 if self.paused && self.ip3 => {
                self.cursors[GifPath::Path3.cursor_index()].tag.raw_words[0]
            }
            _ => 0,
        }
    }

    /// Write a 32-bit GIF control/mode register (`GIF_CTRL` / `GIF_MODE`).
    ///
    /// Does not synchronously drain queued GIF transfers; execution stays bounded in [`Self::step`].
    pub fn write32(&mut self, paddr: u32, val: u32, path3_dma_ongoing: bool) {
        match paddr & 0xFF {
            0x00 => {
                if (val & 1) != 0 {
                    self.reset();
                    return;
                }
                self.paused = (val & (1 << 3)) != 0;
            }
            0x10 => {
                let want_m3r = (val & 1) != 0;
                self.imt = (val & (1 << 2)) != 0;
                self.path3_dma_ongoing = path3_dma_ongoing;
                if want_m3r {
                    if path3_dma_ongoing || self.active_path == Some(GifPath::Path3) {
                        self.pending_m3r = true;
                    } else {
                        self.m3r = true;
                        self.pending_m3r = false;
                    }
                } else {
                    self.m3r = false;
                    self.pending_m3r = false;
                }
            }
            _ => {}
        }
    }

    /// Execute at most one bounded BUSCLK beat (`1` GIFtag or payload QWC) to the GS.
    ///
    /// Returns `true` if GIF consumed input/completed a state transition; returns `false` when idle,
    /// paused (`PSE`), masked, missing input, or stalled on `GS_CSR.SIGNAL`.
    pub fn step(&mut self, gs: &mut GsPrivilegedStub, intc: &mut EeIntc) -> bool {
        self.step_with_vu1_mem(None, gs, intc).progressed
    }

    /// Execute at most one bounded BUSCLK beat (`1` GIFtag or payload QWC), reading `PATH1`
    /// `XGKICK` quadwords live from `vu1_data` (`16 KB` wrapping modulo `1024` QWCs).
    pub fn step_with_vu1_mem(
        &mut self,
        vu1_data: Option<&[u8]>,
        gs: &mut GsPrivilegedStub,
        intc: &mut EeIntc,
    ) -> GifStepOutcome {
        if self.paused || gs.busdir_gs_to_ee() {
            return GifStepOutcome::default();
        }
        let has_vu1 = vu1_data.is_some();

        // In intermittent mode (`IMT=1`), `PATH3` yields cleanly at QWC boundaries to `PATH1`/`PATH2`.
        if self.active_path == Some(GifPath::Path3)
            && self.imt
            && self.cursors[GifPath::Path3.cursor_index()].sub_qwc_half == 0
            && (self.has_path1_data(has_vu1) || !self.path2_queue.is_empty())
        {
            self.ip3 = true;
            self.active_path = None;
        }

        if self.active_path.is_none() {
            self.active_path = self.select_next_path(has_vu1);
            if self.active_path == Some(GifPath::Path3) {
                self.ip3 = false;
            }
        }

        let Some(path) = self.active_path else {
            return GifStepOutcome::default();
        };
        let Some(qwc) = self.peek_path_qwc(path, vu1_data) else {
            return GifStepOutcome::default();
        };

        let mut outcome = if !self.cursors[path.cursor_index()].tag_loaded {
            self.process_giftag(path, qwc, gs, intc)
        } else {
            match self.cursors[path.cursor_index()].tag.format {
                GifDataFormat::Packed => self.process_packed_qwc(path, qwc, gs, intc),
                GifDataFormat::Reglist => self.process_reglist_qwc(path, qwc, gs, intc),
                GifDataFormat::Image => self.process_image_qwc(path, qwc, gs, intc),
            }
        };

        // Explicit upper bound (`G-035`): abort a malformed `PATH1` transfer lacking `EOP == 1`.
        if path == GifPath::Path1
            && self.path1_active_addr.is_some()
            && self.path1_qwc_count >= MAX_PATH1_QWC_PER_KICK
        {
            tracing::warn!(
                max_qwc = MAX_PATH1_QWC_PER_KICK,
                vu_addr = self.path1_active_addr.unwrap_or(0),
                "GIF PATH1 XGKICK hit safety QWC limit without EOP; aborting transfer"
            );
            self.cursors[GifPath::Path1.cursor_index()].reset();
            outcome.path1_stall_released |= self.finish_path_packet(GifPath::Path1);
        }

        if outcome.progressed
            && self.pending_m3r
            && !self.path3_dma_ongoing
            && self.active_path != Some(GifPath::Path3)
        {
            self.m3r = true;
            self.pending_m3r = false;
        }

        outcome
    }

    fn select_next_path(&self, has_vu1_mem: bool) -> Option<GifPath> {
        if self.has_path1_data(has_vu1_mem) {
            Some(GifPath::Path1)
        } else if !self.path2_queue.is_empty() {
            Some(GifPath::Path2)
        } else if !self.path3_masked() && (!self.path3_queue.is_empty() || self.ip3) {
            Some(GifPath::Path3)
        } else {
            None
        }
    }

    fn next_step_would_hit_signal(&self, path: GifPath, qwc: Reg128) -> bool {
        let cursor = &self.cursors[path.cursor_index()];
        if !cursor.tag_loaded {
            return false;
        }
        match cursor.tag.format {
            GifDataFormat::Packed => {
                let reg_desc =
                    ((cursor.tag.regs >> (u32::from(cursor.cur_reg_idx) * 4)) & 0xF) as u8;
                reg_desc == 0xE && ((qwc.hi_u64() & 0xFF) as u8) == gs_reg::SIGNAL
            }
            GifDataFormat::Reglist | GifDataFormat::Image => false,
        }
    }

    fn process_giftag(
        &mut self,
        path: GifPath,
        qwc: Reg128,
        gs: &mut GsPrivilegedStub,
        intc: &mut EeIntc,
    ) -> GifStepOutcome {
        let tag = GifTag::from_qwc(qwc);
        self.consume_path_qwc(path);
        gs.record_gif_qwc(path.cursor_index() as u8, qwc);
        self.last_tag_words = tag.raw_words;

        let idx = path.cursor_index();
        if tag.nloop == 0 {
            self.cursors[idx].tag = tag;
            self.cursors[idx].remaining_loops = 0;
            self.cursors[idx].cur_reg_idx = 0;
            self.cursors[idx].sub_qwc_half = 0;
            self.cursors[idx].tag_loaded = false;
            let path1_stall_released = if tag.eop {
                self.finish_path_packet(path)
            } else {
                false
            };
            return GifStepOutcome {
                progressed: true,
                path1_stall_released,
            };
        }

        self.internal_q = 0x3F80_0000;
        self.cursors[idx] = GifPathCursor {
            tag_loaded: true,
            tag,
            remaining_loops: tag.nloop,
            cur_reg_idx: 0,
            sub_qwc_half: 0,
        };
        if tag.pre && matches!(tag.format, GifDataFormat::Packed | GifDataFormat::Reglist) {
            let _ = gs.write_internal_reg(gs_reg::PRIM, u64::from(tag.prim), intc);
        }
        GifStepOutcome {
            progressed: true,
            path1_stall_released: false,
        }
    }

    fn process_packed_qwc(
        &mut self,
        path: GifPath,
        qwc: Reg128,
        gs: &mut GsPrivilegedStub,
        intc: &mut EeIntc,
    ) -> GifStepOutcome {
        let idx = path.cursor_index();
        let reg_idx = self.cursors[idx].cur_reg_idx;
        let reg_desc = ((self.cursors[idx].tag.regs >> (u32::from(reg_idx) * 4)) & 0xF) as u8;

        let outcome = decode_packed_qwc(reg_desc, qwc, self.internal_q);
        if let Some((gs_reg_addr, gs_data)) = outcome.reg_write {
            if !gs.write_internal_reg(gs_reg_addr, gs_data, intc) {
                return GifStepOutcome::default();
            }
        }
        self.internal_q = outcome.next_internal_q;

        self.consume_path_qwc(path);
        gs.record_gif_qwc(path.cursor_index() as u8, qwc);
        let path1_stall_released = self.advance_reg_loop(path);
        GifStepOutcome {
            progressed: true,
            path1_stall_released,
        }
    }

    fn process_reglist_qwc(
        &mut self,
        path: GifPath,
        qwc: Reg128,
        gs: &mut GsPrivilegedStub,
        intc: &mut EeIntc,
    ) -> GifStepOutcome {
        let idx = path.cursor_index();
        let start_half = self.cursors[idx].sub_qwc_half;
        let words = [qwc.lo_u64(), qwc.hi_u64()];
        let mut packet_finished = false;

        for (half, &data) in words.iter().enumerate().skip(usize::from(start_half)) {
            if !self.cursors[idx].tag_loaded {
                // `NREGS * NLOOP` was odd; discard trailing high 64 bits (`ps2tek` `#gifdataformats`).
                break;
            }
            let reg_idx = self.cursors[idx].cur_reg_idx;
            let reg_desc = ((self.cursors[idx].tag.regs >> (u32::from(reg_idx) * 4)) & 0xF) as u8;
            if reg_desc != 0xF && !gs.write_internal_reg(reg_desc, data, intc) {
                self.cursors[idx].sub_qwc_half = half as u8;
                return GifStepOutcome::default();
            }
            if self.advance_reg_cursor_only(path) {
                packet_finished = true;
            }
        }

        // Consume this QWC before calling `finish_path_packet` so promoting a queued `PATH1`
        // `XGKICK` never increments the queued transfer's starting VU1 address by `+1`.
        self.cursors[idx].sub_qwc_half = 0;
        self.consume_path_qwc(path);
        gs.record_gif_qwc(path.cursor_index() as u8, qwc);
        let path1_stall_released = if packet_finished {
            self.finish_path_packet(path)
        } else {
            false
        };
        GifStepOutcome {
            progressed: true,
            path1_stall_released,
        }
    }

    fn process_image_qwc(
        &mut self,
        path: GifPath,
        qwc: Reg128,
        gs: &mut GsPrivilegedStub,
        intc: &mut EeIntc,
    ) -> GifStepOutcome {
        let idx = path.cursor_index();
        let _ = gs.write_internal_reg(gs_reg::HWREG, qwc.lo_u64(), intc);
        let _ = gs.write_internal_reg(gs_reg::HWREG, qwc.hi_u64(), intc);
        self.consume_path_qwc(path);
        gs.record_gif_qwc(path.cursor_index() as u8, qwc);

        let mut path1_stall_released = false;
        self.cursors[idx].remaining_loops -= 1;
        if self.cursors[idx].remaining_loops == 0 {
            self.cursors[idx].tag_loaded = false;
            if self.cursors[idx].tag.eop {
                path1_stall_released = self.finish_path_packet(path);
            }
        }
        GifStepOutcome {
            progressed: true,
            path1_stall_released,
        }
    }

    /// Advance `cur_reg_idx` / `remaining_loops`, returning `true` if `EOP == 1` packet finished.
    #[inline]
    fn advance_reg_cursor_only(&mut self, path: GifPath) -> bool {
        let idx = path.cursor_index();
        let cursor = &mut self.cursors[idx];
        cursor.cur_reg_idx += 1;
        if cursor.cur_reg_idx >= cursor.tag.nregs {
            cursor.cur_reg_idx = 0;
            cursor.remaining_loops -= 1;
            if cursor.remaining_loops == 0 {
                cursor.tag_loaded = false;
                return cursor.tag.eop;
            }
        }
        false
    }

    #[inline]
    fn advance_reg_loop(&mut self, path: GifPath) -> bool {
        if self.advance_reg_cursor_only(path) {
            self.finish_path_packet(path)
        } else {
            false
        }
    }

    #[inline]
    fn finish_path_packet(&mut self, path: GifPath) -> bool {
        self.active_path = None;
        match path {
            GifPath::Path1 => {
                self.path1_qwc_count = 0;
                if !self.path1_queue.is_empty() {
                    self.path1_active_addr = None;
                    return false;
                }
                if let Some(next_addr) = self.path1_queued_addr.take() {
                    self.path1_active_addr = Some(next_addr);
                    return true;
                }
                self.path1_active_addr = None;
                false
            }
            GifPath::Path2 => false,
            GifPath::Path3 => {
                self.ip3 = false;
                false
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_giftag(
        nloop: u16,
        eop: bool,
        pre: bool,
        prim: u16,
        flg: u8,
        nregs: u8,
        regs: u64,
    ) -> Reg128 {
        let mut lo = u64::from(nloop & 0x7FFF);
        if eop {
            lo |= 1 << 15;
        }
        if pre {
            lo |= 1 << 46;
        }
        lo |= u64::from(prim & 0x7FF) << 47;
        lo |= u64::from(flg & 0x3) << 58;
        lo |= u64::from(nregs & 0xF) << 60;
        Reg128::from_u64_pair(lo, regs)
    }

    fn drain_gif(
        gif: &mut GifUnit,
        gs: &mut GsPrivilegedStub,
        intc: &mut EeIntc,
        max_steps: usize,
    ) -> usize {
        let mut steps = 0;
        while steps < max_steps && gif.step(gs, intc) {
            steps += 1;
        }
        steps
    }

    #[test]
    fn gif_nloop_zero_ignores_pre_and_q_and_honors_eop() {
        let mut gif = GifUnit::new();
        let mut gs = GsPrivilegedStub::new();
        let mut intc = EeIntc::new();

        // NLOOP=0, EOP=1, PRE=1, PRIM=0x123 -> must NOT write PRIM or touch internal_q beyond NLOOP=0 skip.
        gif.internal_q = 0x1234_5678;
        let tag = make_giftag(0, true, true, 0x123, 0, 1, 0xE);
        assert!(gif.push_path3_qwc(tag));
        assert_eq!(drain_gif(&mut gif, &mut gs, &mut intc, 16), 1);
        assert_eq!(gs.internal_write_count, 0);
        assert_eq!(gs.internal_reg(gs_reg::PRIM), 0);
        assert_eq!(gif.internal_q, 0x1234_5678);
        assert_eq!(gif.read32(0x1000_3020, false) & (1 << 9), 0); // OPH=0
    }

    #[test]
    fn gif_pre_prim_and_packed_all_descriptors() {
        let mut gif = GifUnit::new();
        let mut gs = GsPrivilegedStub::new();
        let mut intc = EeIntc::new();

        // NLOOP=1, EOP=1, PRE=1, PRIM=0x2AB, FLG=PACKED(0), NREG=16 (0 in raw field!)
        // Descriptors 0..=15 in order 0xFEDC_BA98_7654_3210:
        // 0:PRIM, 1:RGBAQ (uses Q=1.0f initially), 2:ST (updates Q), 3:UV, 4:XYZF2,
        // 5:XYZ3 (ADC=1), 6:TEX0_1, 7:TEX0_2, 8:CLAMP_1, 9:CLAMP_2, A:FOG,
        // B:(reserved/ignored), C:XYZF3, D:XYZ3, E:A+D(LABEL), F:NOP
        let tag = make_giftag(1, true, true, 0x2AB, 0, 0, 0xFEDC_BA98_7654_3210);
        assert!(gif.push_path3_qwc(tag));
        // Step GIFtag: initializes internal Q = 1.0f and writes PRE PRIM = 0x2AB.
        assert!(gif.step(&mut gs, &mut intc));
        assert_eq!(gs.internal_reg(gs_reg::PRIM), 0x2AB);

        // Push 16 QWCs covering descriptors 0..=15.
        let q0_prim = Reg128::from_u64_pair(0x006, 0);
        let q1_rgbaq = Reg128::from_u32x4(0x11, 0x22, 0x33, 0x44); // should pair with Q=1.0f (0x3F800000)
        let q2_stq = Reg128::from_u32x4(0xAAAA_0001, 0xBBBB_0002, 0x4000_0000, 0); // sets Q = 2.0f
        let q3_uv = Reg128::from_u32x4(0x1234, 0x3567, 0, 0);
        let q4_xyzf2 = Reg128::from_u64_pair(
            0x0200_u64 << 32 | 0x0100,
            (0x05_u64 << 36) | (0x12_3456_u64 << 4),
        ); // ADC=0, Z=0x123456, F=0x05
        let q5_xyz2_adc1 =
            Reg128::from_u64_pair((0x0400_u64 << 32) | 0x0300, (1u64 << 47) | 0x89AB_CDEF); // ADC=1 -> XYZ3
        let q6_tex0_1 = Reg128::from_u64_pair(0x1111_2222_3333_4444, 0xDEAD);
        let q7_tex0_2 = Reg128::from_u64_pair(0x5555_6666_7777_8888, 0);
        let q8_clamp_1 = Reg128::from_u64_pair(0x9999_0000_1111_2222, 0);
        let q9_clamp_2 = Reg128::from_u64_pair(0x3333_4444_5555_6666, 0);
        let qa_fog = Reg128::from_u64_pair(0, 0xAB_u64 << 36);
        let qb_resv = Reg128::from_u64_pair(0xFFFF_FFFF_FFFF_FFFF, 0);
        let qc_xyzf3 = Reg128::from_u64_pair(0x0C0C_0C0C_0C0C_0C0C, 0);
        let qd_xyz3 = Reg128::from_u64_pair(0x0D0D_0D0D_0D0D_0D0D, 0);
        let qe_ad_label = Reg128::from_u64_pair((0x77 << 32) | 0x77, u64::from(gs_reg::LABEL));
        let qf_nop = Reg128::from_u64_pair(0x1234, u64::from(gs_reg::SIGNAL)); // must NOT trigger SIGNAL!

        let qwcs = [
            q0_prim,
            q1_rgbaq,
            q2_stq,
            q3_uv,
            q4_xyzf2,
            q5_xyz2_adc1,
            q6_tex0_1,
            q7_tex0_2,
            q8_clamp_1,
            q9_clamp_2,
            qa_fog,
            qb_resv,
            qc_xyzf3,
            qd_xyz3,
            qe_ad_label,
            qf_nop,
        ];

        for q in qwcs {
            assert!(gif.push_path3_qwc(q));
            assert!(gif.step(&mut gs, &mut intc));
        }

        assert_eq!(gs.internal_reg(gs_reg::PRIM), 0x006);
        assert_eq!(gs.internal_reg(gs_reg::RGBAQ), 0x3F80_0000_4433_2211);
        assert_eq!(gs.internal_reg(gs_reg::ST), 0xBBBB_0002_AAAA_0001);
        assert_eq!(gif.internal_q, 0x4000_0000);
        assert_eq!(gs.internal_reg(gs_reg::UV), 0x3567_1234 & 0x3FFF_3FFF);
        assert_eq!(gs.internal_reg(gs_reg::XYZF2), 0x0512_3456_0200_0100);
        // Note `qd_xyz3` overwrote XYZ3 (0x0D) after `q5_xyz2_adc1` wrote XYZ3 (0x0D)!
        assert_eq!(gs.internal_reg(gs_reg::XYZ2), 0);
        assert_eq!(gs.internal_reg(gs_reg::XYZ3), 0x0D0D_0D0D_0D0D_0D0D);
        assert_eq!(gs.internal_reg(gs_reg::TEX0_1), 0x1111_2222_3333_4444);
        assert_eq!(gs.internal_reg(gs_reg::TEX0_2), 0x5555_6666_7777_8888);
        assert_eq!(gs.internal_reg(gs_reg::CLAMP_1), 0x9999_0000_1111_2222);
        assert_eq!(gs.internal_reg(gs_reg::CLAMP_2), 0x3333_4444_5555_6666);
        assert_eq!(gs.internal_reg(gs_reg::FOG), 0xAB << 56);
        assert_eq!(gs.internal_reg(gs_reg::XYZF3), 0x0C0C_0C0C_0C0C_0C0C);
        assert_eq!(gs.siglblid, 0x0000_0077_0000_0000);
        assert_eq!(gs.csr & 1, 0);
    }

    #[test]
    fn gif_reglist_odd_count_discards_last_doubleword() {
        let mut gif = GifUnit::new();
        let mut gs = GsPrivilegedStub::new();
        let mut intc = EeIntc::new();

        // NLOOP=1, NREG=3 -> 3 doublewords total (odd): [PRIM, RGBAQ, ST], 4th dword discarded!
        let tag = make_giftag(1, true, false, 0, 1, 3, 0x0000_0000_0000_0210);
        assert!(gif.push_path3_qwc(tag));
        assert!(gif.push_path3_qwc(Reg128::from_u64_pair(0x0004, 0x1122_3344_5566_7788)));
        assert!(gif.push_path3_qwc(Reg128::from_u64_pair(
            0xAAAA_BBBB_CCCC_DDDD,
            0xDEAD_BEEF_CAFE_BABE
        )));

        assert_eq!(drain_gif(&mut gif, &mut gs, &mut intc, 8), 3);
        assert_eq!(gs.internal_reg(gs_reg::PRIM), 0x0004);
        assert_eq!(gs.internal_reg(gs_reg::RGBAQ), 0x1122_3344_5566_7788);
        assert_eq!(gs.internal_reg(gs_reg::ST), 0xAAAA_BBBB_CCCC_DDDD);
        // Only 3 GS writes happened (`0xDEAD_BEEF_CAFE_BABE` was discarded).
        assert_eq!(gs.internal_write_count, 3);
    }

    #[test]
    fn gif_image_mode_sends_two_hwregs_per_qwc() {
        let mut gif = GifUnit::new();
        let mut gs = GsPrivilegedStub::new();
        let mut intc = EeIntc::new();

        // NLOOP=2, EOP=1, FLG=2 (IMAGE)
        let tag = make_giftag(2, true, false, 0, 2, 1, 0);
        assert!(gif.push_path3_qwc(tag));
        assert!(gif.push_path3_qwc(Reg128::from_u64_pair(0x11, 0x22)));
        assert!(gif.push_path3_qwc(Reg128::from_u64_pair(0x33, 0x44)));

        // GIFtag makes `path3_image_active` true once loaded.
        assert!(gif.step(&mut gs, &mut intc));
        assert!(gif.path3_image_active());
        assert!(!gif.can_accept_vif1_direct(true));

        assert_eq!(drain_gif(&mut gif, &mut gs, &mut intc, 8), 2);
        assert!(!gif.path3_image_active());
        assert_eq!(gs.hwreg_write_count, 4);
        assert_eq!(gs.internal_reg(gs_reg::HWREG), 0x44);
    }

    #[test]
    fn gif_pse_gates_debug_registers_and_pauses_transfers() {
        let mut gif = GifUnit::new();
        let mut gs = GsPrivilegedStub::new();
        let mut intc = EeIntc::new();

        let tag = make_giftag(2, true, false, 0, 0, 2, 0x21);
        assert!(gif.push_path3_qwc(tag));
        assert!(gif.push_path3_qwc(Reg128::from_u64_pair(0x01, 0)));
        assert!(gif.push_path3_qwc(Reg128::from_u64_pair(0x02, 0)));

        // Step GIFtag + 1st data QWC (`RGBAQ`), leaving `remaining_loops = 2`, `cur_reg_idx = 1` (`ST` next -> desc pos 2).
        assert!(gif.step(&mut gs, &mut intc));
        assert!(gif.step(&mut gs, &mut intc));

        // With PSE=0, debug registers MUST return 0!
        assert_eq!(gif.read32(0x1000_3040, false), 0);
        assert_eq!(gif.read32(0x1000_3080, false), 0);

        // Set PSE=1 (`GIF_CTRL = 8`).
        gif.write32(0x1000_3000, 1 << 3, false);
        assert!(!gif.step(&mut gs, &mut intc));
        assert_eq!(gif.read32(0x1000_3040, false), tag.lo_u64() as u32);
        assert_eq!(gif.read32(0x1000_3050, false), (tag.lo_u64() >> 32) as u32);
        assert_eq!(gif.read32(0x1000_3060, false), tag.hi_u64() as u32);
        assert_eq!(gif.read32(0x1000_3070, false), (tag.hi_u64() >> 32) as u32);
        assert_eq!(gif.read32(0x1000_3080, false), 2 | (2 << 16));
    }

    #[test]
    fn gif_imt_interrupts_path3_saves_p3cnt_p3tag_and_resumes_after_higher_priority_paths() {
        let mut gif = GifUnit::new();
        let mut gs = GsPrivilegedStub::new();
        let mut intc = EeIntc::new();

        // Enable IMT=1 (`GIF_MODE = 4`).
        gif.write32(0x1000_3010, 1 << 2, false);

        // Queue a 3-QWC PATH3 PACKED primitive (`NLOOP=3`, EOP=1, A+D).
        let p3_tag = make_giftag(3, true, false, 0, 0, 1, 0xE);
        assert!(gif.push_path3_qwc(p3_tag));
        assert!(gif.push_path3_qwc(Reg128::from_u64_pair(1, u64::from(gs_reg::TEX0_1))));
        assert!(gif.push_path3_qwc(Reg128::from_u64_pair(2, u64::from(gs_reg::TEX0_1))));
        assert!(gif.push_path3_qwc(Reg128::from_u64_pair(3, u64::from(gs_reg::TEX0_1))));

        // Execute PATH3 GIFtag + 1 QWC (`TEX0_1 = 1`, `remaining_loops = 2`).
        assert!(gif.step(&mut gs, &mut intc));
        assert!(gif.step(&mut gs, &mut intc));
        assert_eq!(gs.internal_reg(gs_reg::TEX0_1), 1);

        // Now both PATH2 and PATH1 receive packets! Arbitration MUST pick PATH1 > PATH2 > PATH3.
        gif.begin_vif1_direct(2, false);
        gif.push_vif1_direct_qwc(make_giftag(1, true, false, 0, 0, 1, 0xE));
        gif.push_vif1_direct_qwc(Reg128::from_u64_pair(0x2222, u64::from(gs_reg::CLAMP_1)));
        gif.finish_vif1_direct();

        assert!(gif.push_path1_qwc(make_giftag(1, true, false, 0, 0, 1, 0xE)));
        assert!(gif.push_path1_qwc(Reg128::from_u64_pair(0x1111, u64::from(gs_reg::PRIM))));

        // Step once: PATH3 yields cleanly (`IP3=1`), PATH1 starts (`APATH=1`).
        assert!(gif.step(&mut gs, &mut intc));
        gif.write32(0x1000_3000, 1 << 3, false); // Pause to inspect PSE-gated P3CNT & P3TAG
        let stat = gif.read32(0x1000_3020, false);
        assert_ne!(stat & (1 << 5), 0); // IP3 = 1
        assert_eq!((stat >> 10) & 3, 1); // APATH = PATH1
        assert_eq!(gif.read32(0x1000_3090, false), 2); // GIF_P3CNT == remaining 2
        assert_eq!(gif.read32(0x1000_30A0, false), p3_tag.lo_u64() as u32);
        gif.write32(0x1000_3000, 0, false); // Unpause

        // Next step completes PATH1 PRIM=0x111 (masked 11-bit).
        assert!(gif.step(&mut gs, &mut intc));
        assert_eq!(gs.internal_reg(gs_reg::PRIM), 0x1111);

        // Next two steps run PATH2 (`CLAMP_1 = 0x2222`) while PATH3 remains interrupted.
        assert!(gif.step(&mut gs, &mut intc));
        assert_eq!((gif.read32(0x1000_3020, false) >> 10) & 3, 2); // APATH = PATH2
        assert!(gif.step(&mut gs, &mut intc));
        assert_eq!(gs.internal_reg(gs_reg::CLAMP_1), 0x2222);

        // Next steps resume PATH3 (`IP3` clears, `TEX0_1` finishes `2` and `3`).
        assert!(gif.step(&mut gs, &mut intc));
        assert_eq!(gs.internal_reg(gs_reg::TEX0_1), 2);
        assert_eq!((gif.read32(0x1000_3020, false) >> 10) & 3, 3); // APATH = PATH3
        assert!(gif.step(&mut gs, &mut intc));
        assert_eq!(gs.internal_reg(gs_reg::TEX0_1), 3);
        assert_eq!(gif.read32(0x1000_3020, false) & ((1 << 5) | (1 << 9)), 0); // IP3=0, OPH=0
    }

    #[test]
    fn gif_signal_stall_halts_progress_until_csr_cleared_and_reads_never_advance() {
        let mut gif = GifUnit::new();
        let mut gs = GsPrivilegedStub::new();
        let mut intc = EeIntc::new();

        let tag = make_giftag(2, true, false, 0, 0, 1, 0xE);
        assert!(gif.push_path3_qwc(tag));
        assert!(gif.push_path3_qwc(Reg128::from_u64_pair(
            (0xF0 << 32) | 0xF0,
            u64::from(gs_reg::SIGNAL)
        )));
        assert!(gif.push_path3_qwc(Reg128::from_u64_pair(
            (0xFF << 32) | 0x12,
            u64::from(gs_reg::SIGNAL)
        )));

        // First SIGNAL executes cleanly.
        assert_eq!(drain_gif(&mut gif, &mut gs, &mut intc, 2), 2);
        assert_eq!(gs.siglblid, 0xF0);
        assert_eq!(gs.csr & 1, 1);

        // Second SIGNAL stalls! Stepping or reading many times makes zero progress.
        for _ in 0..20 {
            assert!(!gif.step(&mut gs, &mut intc));
            let _ = gif.read32(0x1000_3020, false);
            let _ = gs.read64(0x1200_1000);
            let _ = gs.read64(0x1200_1080);
        }
        assert_eq!(gs.siglblid, 0xF0);
        assert_eq!(gif.path3_fifo_len(), 1);

        // Clear GS_CSR.SIGNAL -> unstalls and delivers second SIGNAL.
        gs.write64(0x1200_1000, 1);
        assert!(gif.step(&mut gs, &mut intc));
        assert_eq!(gs.siglblid, 0x12);
        assert_eq!(gs.csr & 1, 1);
        assert_eq!(gif.path3_fifo_len(), 0);
    }

    #[test]
    fn gif_mode_m3r_defers_until_dma_and_active_packet_end() {
        let mut gif = GifUnit::new();
        let mut gs = GsPrivilegedStub::new();
        let mut intc = EeIntc::new();

        gif.on_path3_dma_start();
        assert!(gif.push_path3_qwc(make_giftag(1, true, false, 0, 0, 1, 0xE)));
        assert!(gif.push_path3_qwc(Reg128::from_u64_pair(0x55, u64::from(gs_reg::CLAMP_1))));
        // Start PATH3 packet, then set M3R while DMA + PATH3 packet are ongoing.
        assert!(gif.step(&mut gs, &mut intc));
        gif.write32(0x1000_3010, 1, true);
        assert_eq!(gif.read32(0x1000_3020, false) & 1, 0); // Still unmasked until DMA & packet end

        // Remaining QWC of active packet still delivers cleanly before DMA ends.
        assert!(gif.step(&mut gs, &mut intc));
        assert_eq!(gs.internal_reg(gs_reg::CLAMP_1), 0x55);
        assert_eq!(gif.read32(0x1000_3020, false) & 1, 0); // DMA still marked ongoing

        // Once D2 DMA completes, deferred M3R takes effect immediately and holds new PATH3 data in FIFO.
        gif.on_path3_dma_end();
        assert_eq!(gif.read32(0x1000_3020, false) & 1, 1);
        assert!(gif.push_path3_qwc(make_giftag(1, true, false, 0, 0, 1, 0xE)));
        assert!(!gif.step(&mut gs, &mut intc));
        assert_eq!(gif.path3_fifo_len(), 1);
    }

    #[test]
    fn gif_stat_reflects_mskpath3_mode_and_direct_vs_directhl_rules() {
        let mut gif = GifUnit::new();
        let mut gs = GsPrivilegedStub::new();
        let mut intc = EeIntc::new();

        gif.m3p_vif1 = true;
        gif.write32(0x1000_3010, (1 << 2) | (1 << 0), false);
        gif.write32(0x1000_3000, 1 << 3, false); // PSE
        let stat = gif.read32(0x1000_3020, true);
        assert_eq!(stat & 0xF, 0xF); // M3R | M3P | IMT | PSE
        assert_ne!(stat & (1 << 12), 0); // DIR = 1 (GS->EE)

        // Reset via GIF_CTRL.RST clears PSE/IMT/M3R.
        gif.write32(0x1000_3000, 1, false);
        assert_eq!(gif.read32(0x1000_3020, false) & 0xF, 0);

        // Non-IMAGE active PATH3 blocks `DIRECT` (`is_hl=false`) when `IMT=0`, while `DIRECTHL` (`is_hl=true`) is allowed!
        let packed_tag = make_giftag(2, true, false, 0, 0, 1, 0xE);
        assert!(gif.push_path3_qwc(packed_tag));
        assert!(gif.step(&mut gs, &mut intc));
        assert!(!gif.path3_image_active());
        assert!(!gif.can_accept_vif1_direct(false));
        assert!(gif.can_accept_vif1_direct(true));

        // When IMT=1, even `DIRECT` (`is_hl=false`) can queue alongside active non-IMAGE PATH3.
        gif.write32(0x1000_3010, 1 << 2, false);
        assert!(gif.can_accept_vif1_direct(false));
    }

    #[test]
    fn gif_path3_packed_setup_and_image_writes_swizzled_vram() {
        let mut gif = GifUnit::new();
        let mut gs = GsPrivilegedStub::new();
        let mut intc = EeIntc::new();

        // Setup BITBLTBUF (dbp=0, dbw=1, PSMCT32), TRXPOS (2,1), TRXREG (2x2), TRXDIR=0 via PATH3 A+D.
        assert!(gif.push_path3_qwc(make_giftag(4, false, false, 0, 0, 1, 0xE)));
        assert!(gif.push_path3_qwc(Reg128::from_u64_pair(1 << 48, u64::from(gs_reg::BITBLTBUF))));
        assert!(gif.push_path3_qwc(Reg128::from_u64_pair(
            (1u64 << 48) | (2u64 << 32),
            u64::from(gs_reg::TRXPOS),
        )));
        assert!(gif.push_path3_qwc(Reg128::from_u64_pair(
            (2u64 << 32) | 2u64,
            u64::from(gs_reg::TRXREG),
        )));
        assert!(gif.push_path3_qwc(Reg128::from_u64_pair(0, u64::from(gs_reg::TRXDIR))));

        // Stream 1 QWC of IMAGE data (4 32-bit pixels = 2x2).
        assert!(gif.push_path3_qwc(make_giftag(1, true, false, 0, 2, 1, 0)));
        assert!(gif.push_path3_qwc(Reg128::from_u32x4(
            0xAABB_CC01,
            0xAABB_CC02,
            0xAABB_CC03,
            0xAABB_CC04,
        )));

        assert_eq!(drain_gif(&mut gif, &mut gs, &mut intc, 16), 7);
        assert_eq!(
            gs.core
                .vram
                .read_pixel_raw(ps2_gs::PixelFormat::Psmct32, 0, 1, 2, 1),
            0xAABB_CC01
        );
        assert_eq!(
            gs.core
                .vram
                .read_pixel_raw(ps2_gs::PixelFormat::Psmct32, 0, 1, 3, 1),
            0xAABB_CC02
        );
        assert_eq!(
            gs.core
                .vram
                .read_pixel_raw(ps2_gs::PixelFormat::Psmct32, 0, 1, 2, 2),
            0xAABB_CC03
        );
        assert_eq!(
            gs.core
                .vram
                .read_pixel_raw(ps2_gs::PixelFormat::Psmct32, 0, 1, 3, 2),
            0xAABB_CC04
        );
    }

    fn write_vu1_qwc(vu1_data: &mut [u8], qwc_addr: u16, qwc: Reg128) {
        let off = usize::from(qwc_addr & VU1_DATA_QWC_MASK) * 16;
        vu1_data[off..off + 16].copy_from_slice(&qwc.0.to_le_bytes());
    }

    #[test]
    fn gif_path1_xgkick_streams_vu1_mem_wraps_1024_and_updates_cnt_stat() {
        let mut gif = GifUnit::new();
        let mut gs = GsPrivilegedStub::new();
        let mut intc = EeIntc::new();
        let mut vu1_data = vec![0u8; VU1_DATA_MEM_SIZE];

        // Kick 1 starts at QWC 0x3FF (wraps to 0x000, 0x001):
        // REGLIST NLOOP=1, EOP=1, NREG=1, REG0=PRIM (odd count: 1x64-bit word -> finishes on QWC 0x000!).
        // Also place a 2-QWC PACKED packet at 0x010 for Kick 2 (queued behind Kick 1).
        write_vu1_qwc(
            &mut vu1_data,
            0x3FF,
            make_giftag(1, true, false, 0, 1, 1, 0x0),
        );
        write_vu1_qwc(
            &mut vu1_data,
            0x000,
            Reg128::from_u64_pair(0x0013, 0xDEAD_BEEF),
        );

        write_vu1_qwc(
            &mut vu1_data,
            0x010,
            make_giftag(1, true, false, 0, 0, 1, 0xE),
        );
        write_vu1_qwc(
            &mut vu1_data,
            0x011,
            Reg128::from_u64_pair(0x00AB_CDEF, u64::from(gs_reg::FOGCOL)),
        );

        // Pre-load PATH3 with IMT=1 and start it so PATH1 XGKICK preempts PATH3 cleanly.
        gif.write32(0x1000_3010, 1 << 2, false); // IMT = 1
        assert!(gif.push_path3_qwc(make_giftag(2, true, false, 0, 0, 1, 0xE)));
        assert!(gif.push_path3_qwc(Reg128::from_u64_pair(0x11, u64::from(gs_reg::CLAMP_1))));
        assert!(gif.push_path3_qwc(Reg128::from_u64_pair(0x22, u64::from(gs_reg::CLAMP_1))));
        // Step 1 beat of PATH3 (loads tag -> APATH=3).
        assert!(
            gif.step_with_vu1_mem(Some(&vu1_data), &mut gs, &mut intc)
                .progressed
        );
        assert_eq!((gif.read32(0x1000_3020, false) >> 10) & 3, 3);

        // Kick 1 starts immediately (`false` = no VU1 stall), Kick 2 queues (`true` = stall VU1).
        assert!(!gif.kick_path1_xgkick(0x3FF));
        assert!(gif.kick_path1_xgkick(0x010));
        assert!(gif.is_path1_or_path2_busy());

        // Beat 1: PATH1 preempts PATH3 (IP3=1) and consumes Kick 1's GIFtag at 0x3FF -> wraps VU addr to 0x000.
        let b1 = gif.step_with_vu1_mem(Some(&vu1_data), &mut gs, &mut intc);
        assert!(b1.progressed);
        assert!(!b1.path1_stall_released);

        // Pause GIF and inspect GIF_STAT & GIF_CNT[20..=29].
        gif.write32(0x1000_3000, 1 << 3, false); // PSE = 1
        let stat = gif.read32(0x1000_3020, false);
        assert_ne!(stat & (1 << 5), 0); // IP3 = 1
        assert_ne!(stat & (1 << 8), 0); // P1Q = 1
        assert_ne!(stat & (1 << 9), 0); // OPH = 1
        assert_eq!((stat >> 10) & 3, 1); // APATH = 1 (PATH1)
        let cnt = gif.read32(0x1000_3080, false);
        assert_eq!(cnt & 0x7FFF, 1); // NLOOP remaining = 1
        assert_eq!((cnt >> 16) & 0xF, 1); // REGCNT = 1
        assert_eq!((cnt >> 20) & 0x3FF, 0x000); // VU addr wrapped 0x3FF -> 0x000!
        gif.write32(0x1000_3000, 0, false); // PSE = 0

        // Beat 2: REGLIST odd-count payload at 0x000 finishes Kick 1 (EOP=1) and promotes Kick 2 at exact 0x010!
        let b2 = gif.step_with_vu1_mem(Some(&vu1_data), &mut gs, &mut intc);
        assert!(b2.progressed);
        assert!(b2.path1_stall_released);
        assert_eq!(gs.internal_reg(gs_reg::PRIM), 0x0013);

        // Beat 3: Kick 2 tag read from exact 0x010 -> VU addr advances to 0x011.
        let b3 = gif.step_with_vu1_mem(Some(&vu1_data), &mut gs, &mut intc);
        assert!(b3.progressed);
        assert!(!b3.path1_stall_released);
        gif.write32(0x1000_3000, 1 << 3, false);
        assert_eq!((gif.read32(0x1000_3080, false) >> 20) & 0x3FF, 0x011);
        gif.write32(0x1000_3000, 0, false);

        // Beat 4: Kick 2 payload writes FOGCOL and finishes PATH1 completely.
        let b4 = gif.step_with_vu1_mem(Some(&vu1_data), &mut gs, &mut intc);
        assert!(b4.progressed);
        assert!(!b4.path1_stall_released);
        assert_eq!(gs.internal_reg(gs_reg::FOGCOL), 0x00AB_CDEF);
        assert!(!gif.is_path1_or_path2_busy());

        // Beats 5 & 6: interrupted PATH3 resumes and finishes cleanly.
        assert!(
            gif.step_with_vu1_mem(Some(&vu1_data), &mut gs, &mut intc)
                .progressed
        );
        assert_eq!(gs.internal_reg(gs_reg::CLAMP_1), 0x11);
        assert!(
            gif.step_with_vu1_mem(Some(&vu1_data), &mut gs, &mut intc)
                .progressed
        );
        assert_eq!(gs.internal_reg(gs_reg::CLAMP_1), 0x22);
        assert!(!gif.is_any_path_busy());
    }

    #[test]
    fn gif_path1_missing_eop_aborts_at_safety_cap() {
        let mut gif = GifUnit::new();
        let mut gs = GsPrivilegedStub::new();
        let mut intc = EeIntc::new();
        // Zeroed VU1 Data Memory has NLOOP=0, EOP=0 at every QWC (infinite empty tags without EOP).
        let vu1_data = vec![0u8; VU1_DATA_MEM_SIZE];

        assert!(!gif.kick_path1_xgkick(0));
        let mut steps = 0u32;
        while gif.can_step_with_vu1_mem(&gs, Some(&vu1_data)) && steps <= MAX_PATH1_QWC_PER_KICK + 4
        {
            let out = gif.step_with_vu1_mem(Some(&vu1_data), &mut gs, &mut intc);
            assert!(out.progressed);
            steps += 1;
        }
        assert_eq!(steps, MAX_PATH1_QWC_PER_KICK);
        assert!(!gif.path1_stream_active());
        assert!(!gif.is_any_path_busy());
    }

    #[test]
    fn gif_path1_queue_drains_before_queued_xgkick_after_fence_handoff() {
        let mut gif = GifUnit::new();
        let mut gs = GsPrivilegedStub::new();
        gs.internal_write_log = Some(Vec::new());
        let mut intc = EeIntc::new();

        // Pre-fence MTVU pushed a 2-QWC A+D PATH1 packet (FOGCOL=0x111111) into `path1_queue`.
        assert!(gif.push_path1_qwc(make_giftag(1, true, false, 0, 0, 1, 0xE)));
        assert!(gif.push_path1_qwc(Reg128::from_u64_pair(
            0x0011_1111,
            u64::from(gs_reg::FOGCOL)
        )));

        // Prepare VU1 Data Memory at QWC 0 with a second 2-QWC A+D packet (FOGCOL=0x222222).
        let mut vu1_data = vec![0u8; VU1_DATA_MEM_SIZE];
        let tag2 = make_giftag(1, true, false, 0, 0, 1, 0xE);
        let data2 = Reg128::from_u64_pair(0x0022_2222, u64::from(gs_reg::FOGCOL));
        vu1_data[0..16].copy_from_slice(&tag2.0.to_le_bytes());
        vu1_data[16..32].copy_from_slice(&data2.0.to_le_bytes());

        // Thread-1 VU1 executes XGKICK(0) while `path1_queue` is still draining -> must stall & queue.
        assert!(gif.kick_path1_xgkick(0));
        assert!(gif.is_path1_busy());

        let mut stall_released_count = 0u32;
        for _ in 0..8 {
            if !gif.can_step_with_vu1_mem(&gs, Some(&vu1_data)) {
                break;
            }
            let out = gif.step_with_vu1_mem(Some(&vu1_data), &mut gs, &mut intc);
            assert!(out.progressed);
            if out.path1_stall_released {
                stall_released_count += 1;
            }
        }
        assert_eq!(stall_released_count, 1);
        assert!(!gif.is_path1_busy());
        assert_eq!(
            gs.internal_write_log.as_deref(),
            Some(&[(gs_reg::FOGCOL, 0x0011_1111), (gs_reg::FOGCOL, 0x0022_2222),][..])
        );
    }
}

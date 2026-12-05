//! Multi-Threaded Vector Unit 1 (`MTVU`, Thread 2) asynchronous worker and lock-free SPSC queues.
//!
//! Zero `unsafe`, zero mutexes inside the frame loop, and zero per-packet heap allocations:
//! - Thread 1 (`EE`, `DMAC`, `GIF`, `GS`, `IOP`, `Scheduler`) pushes `VIF1` DMA/FIFO/register
//!   writes, EE `0x1100_8000..=0x1100_FFFF` writes, and `CTC2 $31`/`$28` kicks into `MtvuCmdRing`.
//! - Thread 2 owns a private `VifUnit` (`VIF1`), `VuState` (`VU1`), `16 KiB` VU1 Micro Memory,
//!   `16 KiB` VU1 Data Memory, and a statically monomorphized [`VuMicroRunner`] (`VuJit` in JIT
//!   mode or `VuInterpreterRunner` in tests).
//! - Thread 2 emits causally ordered `PATH1` (snapshotted `XGKICK`), `PATH2` (`DIRECT`/`DIRECTHL`),
//!   and `MSKPATH3` events into `MtvuGifRing`. Thread 1 drains `MtvuGifRing` into `GifUnit` using a
//!   packet-boundary barrier so interleaved `PATH1`/`PATH2`/`MSKPATH3` bursts never reorder.
//! - Hard synchronization (`sync_mtvu`) moves a single pre-allocated recycled `Box<MtvuSnapshot>`
//!   across `MtvuCmdRing` -> `MtvuAckRing` (compile-time exclusive ownership, zero mutexes, zero
//!   allocations per sync) while continuously draining `MtvuGifRing` (breaking circular wait).
//!
//! ## Formal Bidirectional Dekker `SeqCst` Park/Unpark & Acyclic Wait-For Invariant
//!
//! Every park predicate across all three SPSC rings (`MtvuCmdRing`, `MtvuGifRing`, `MtvuAckRing`)
//! and `gif_thread1_flags` pairs `{state.store(Release); fence(SeqCst); parked.load(Relaxed)}`
//! against `{parked.store(true, Relaxed); fence(SeqCst); state.load(Acquire)}`:
//! - **`MtvuCmdRing` (`T1 -> T2`)**: every `cmd_tx.try_push` `Ok(_)` unconditionally calls
//!   `wake_worker.wake_if_parked()` (never gated on stale `cached_tail` `was_empty`).
//! - **`MtvuCmdRing` backpressure (`T2 -> T1`)**: `worker_loop` calls `wake_main.wake_if_parked()`
//!   immediately after EVERY `cmd_rx.try_pop()` — *before* executing `match cmd` — so a full-ring
//!   parked Thread 1 wakes on slot 1 even if `cmd` runs a long VU1 microprogram or fills `gif_tx`.
//! - **`MtvuGifRing` (`T2 -> T1`)**: `MtvuGifSink::push_event_blocking` calls
//!   `wake_main.wake_if_parked()` unconditionally after every `gif_tx.try_push` `Ok(_)`.
//! - **`MtvuGifRing` backpressure (`T1 -> T2`)**: `drain_gif_events_into` never parks mid-loop and
//!   calls `wake_worker.wake_if_parked()` whenever `popped_count > 0` before returning.
//! - **Downstream-stall & `Drop` deadlock freedom**: Thread 1 pumps `MtvuGifRing` -> `GIF` ->
//!   `MTGS` (where `MTGS` is a pure sink) inside both `push_cmd_with_drain` and `sync_and_apply`,
//!   while `MtvuHandle::drop` publishes `shutdown_requested = true` (`Release`) +
//!   `wake_worker.wake_unconditional()` so Thread 2 exits cleanly even if both rings are saturated.
//!
//! ## Formal Bidirectional Dekker Park/Unpark Invariant (Zero Lost Wakeups & Drop Freedom)
//!
//! All three SPSC rings (`MtvuCmdRing`, `MtvuGifRing`, `MtvuAckRing`), `gif_thread1_flags`, and
//! `shutdown_requested` obey C++20 `[atomics.fences]` p4 Dekker pairing via [`ThreadWakeSignal`]:
//! 1. **`MtvuCmdRing` (`Thread 1 -> Thread 2`)**:
//!    - Every successful `cmd_tx.try_push` (`head.store(Release)`) unconditionally calls
//!      `wake_worker.wake_if_parked()` (`fence(SeqCst); if parked { unpark() }`), never gating on
//!      the cached `was_empty` hint.
//!    - Every `cmd_rx.try_pop` (`tail.store(Release)`) immediately calls `wake_main.wake_if_parked()`
//!      **before** executing `match cmd`, so Thread 1 wakes on slot 1 even if `cmd` kicks a long VU1
//!      microprogram or encounters `MtvuGifRing` backpressure (no modulo pop-count lag).
//! 2. **`MtvuGifRing` (`Thread 2 -> Thread 1`)**:
//!    - Every successful `gif_tx.try_push` (`head.store(Release)`) unconditionally calls
//!      `wake_main.wake_if_parked()`.
//!    - `drain_gif_events_into` pops a bounded non-blocking batch (`tail.store(Release)`) without
//!      parking mid-loop and invokes `wake_worker.wake_if_parked()` whenever `popped_count > 0`.
//!    - Both `push_cmd_with_drain` and `sync_and_apply` continuously pump `MtvuGifRing` -> `GifUnit`
//!      -> `MTGS` (which is a pure sink), ensuring the 3-thread wait-for graph is strictly acyclic.
//! 3. **Abrupt `Drop` & Panic Freedom**:
//!    - `MtvuHandle::drop` stores `shutdown_requested = true` (`Release`) + drains `gif_rx` +
//!      `wake_worker.wake_unconditional()`, and every blocking loop/park predicate on Thread 2
//!      observes `shutdown_requested.load(Acquire)` so dropping while both rings are full never hangs.
//!    - `WorkerAliveGuard` stores `worker_alive = false` (`Release`) + `wake_main.wake_unconditional()`
//!      on any exit or panic.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicU8, Ordering};
use std::sync::Arc;
use std::thread::{self, JoinHandle};
use std::time::Instant;

use ps2_common::{
    spsc_channel_with_wakes, CachePadded, PushError, Reg128, SpscConsumer, SpscProducer,
    ThreadWakeSignal,
};
use ps2_gs::{GifDataFormat, GifTag};

use crate::bus::dmac::DmaFifoSink;
use crate::gif::{GifUnit, MAX_PATH1_QWC_PER_KICK, VU1_DATA_MEM_SIZE, VU1_DATA_QWC_MASK};
use crate::vif::{VifGifSink, VifUnit};
use crate::vu::{VuMicroIo, VuMicroRunner, VuRunnerTelemetry, VuState, VuUnit, VU1_TPC_MASK};

/// Power-of-two capacity of `Thread 1 -> Thread 2` command ring (`65,536` slots).
pub const MTVU_CMD_RING_CAP: usize = 65_536;
/// Power-of-two capacity of `Thread 2 -> Thread 1` GIF event ring (`65,536` slots).
pub const MTVU_GIF_RING_CAP: usize = 65_536;
/// Power-of-two capacity of `Thread 2 -> Thread 1` sync-ack ring (`4` slots).
const MTVU_ACK_RING_CAP: usize = 4;

/// Maximum words buffered in Thread 2's pre-allocated staging queue when `VIF1` is stalled in
/// `VIS`/`VSS`/`VFS`/`VGW` (prevents `MtvuCmdRing` deadlock on stalled >20-QWC `D1` transfers).
const MAX_STAGED_WORDS: usize = 131_072;
/// TigerStyle single-kick cycle cap on Thread 2 (prevents infinite VU1 microprogram hangs).
pub const MAX_MTVU_CYCLES_PER_KICK: u32 = 1_000_000;
/// Chunk size per `VuMicroRunner::run_vu_cycles` invocation on Thread 2.
const MTVU_VU1_CHUNK_CYCLES: u32 = 4096;
/// Number of spin iterations before Thread 2 parks via Dekker-safe [`ThreadWakeSignal`].
const WORKER_SPIN_ITERS: u32 = 256;
/// Bounded step iterations per command in Thread 2's `step_vif1_and_vu1`.
const MAX_VIF_VU_STEP_ITERS: usize = 4096;
/// No-progress round bound when Thread 2 is parked on a full `MtvuGifRing` and Thread 1's pump
/// cannot drain any event (e.g., `GIF` paused, `GS_CSR.SIGNAL` stall, or `MSKPATH3`/`D2` stall).
const MAX_BLOCKED_NO_PROGRESS_ROUNDS: u32 = 16;
/// Hard no-progress round bound when `MtvuGifRing` is non-empty and un-drainable even if Thread 2
/// has not yet parked on `MtvuGifRing`.
const MAX_UNBLOCKED_NO_PROGRESS_ROUNDS: u32 = 4_096;
/// Hard bound on consecutive full park cycles with zero forward progress on Thread 1.
const MAX_PARK_NO_PROGRESS_ROUNDS: u32 = 16_384;

/// Phase in which an `MTVU` wait or flush loop exhausted its no-progress budget.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum MtvuWaitPhase {
    PushCmd,
    SyncAck,
    SyncGifFlush,
    RestoreAck,
}

/// Diagnostic error returned when an `MTVU` push/sync/flush loop hits its bounded no-progress
/// ceiling instead of spinning indefinitely (e.g., under `GIF` pause, `GS_CSR.SIGNAL` stall,
/// `MSKPATH3` / `D2` stall, or disconnected worker).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct MtvuNoProgressError {
    pub phase: MtvuWaitPhase,
    pub no_progress_rounds: u32,
    pub gif_ring_non_empty: bool,
    pub cmd_ring_free: usize,
    pub gif_flags: u8,
    pub worker_alive: bool,
    pub worker_blocked_on_gif_ring: bool,
}

impl core::fmt::Display for MtvuNoProgressError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(
            f,
            "MTVU no-progress error in {:?} after {} rounds (gif_non_empty={}, cmd_free={}, gif_flags=0x{:02X}, worker_alive={}, worker_blocked_on_gif={})",
            self.phase,
            self.no_progress_rounds,
            self.gif_ring_non_empty,
            self.cmd_ring_free,
            self.gif_flags,
            self.worker_alive,
            self.worker_blocked_on_gif_ring,
        )
    }
}

impl std::error::Error for MtvuNoProgressError {}

/// Result of a single non-blocking `MtvuGifRing -> GifUnit` drain batch.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct GifDrainOutcome {
    pub popped_any: bool,
    pub pushed_to_gif: bool,
    pub blocked: bool,
}

/// Bit flags published by Thread 1 describing `GifUnit` state visible to Thread 2's `VifGifSink`.
pub(crate) const GIF_FLAG_PAUSED: u8 = 1 << 0;
pub(crate) const GIF_FLAG_PATH3_BUSY: u8 = 1 << 1;
pub(crate) const GIF_FLAG_PATH3_IMAGE: u8 = 1 << 2;
pub(crate) const GIF_FLAG_IMT: u8 = 1 << 3;
pub(crate) const GIF_FLAG_PATH3_ACTIVE: u8 = 1 << 4;

/// Reason why Thread 1 requested a hard [`MtvuHandle`] synchronization (`SyncStats` telemetry).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum MtvuSyncReason {
    Vu1MemRead,
    Vif1RegRead,
    Cfc2VpuStat,
    D1Readback,
    GifPath3OrReg,
    GsPrivileged,
    Vif1Control,
    VBlank,
    Explicit,
}

/// Cumulative runtime telemetry for `MTVU` execution and Thread 1 <-> Thread 2 sync stalls.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct MtvuStats {
    pub cmds_pushed: u64,
    pub xgkicks_sent: u64,
    pub path1_qwc_sent: u64,
    pub path2_packets_sent: u64,
    pub sync_total: u64,
    pub sync_vu1_mem_read: u64,
    pub sync_vif1_reg_read: u64,
    pub sync_cfc2_vpu_stat: u64,
    pub sync_d1_readback: u64,
    pub sync_gif_path3_or_reg: u64,
    pub sync_gs_privileged: u64,
    pub sync_vif1_ctrl: u64,
    pub sync_vblank: u64,
    pub sync_explicit: u64,
    pub syncs_skipped_idle: u64,
    pub sync_wait_ns: u64,
    pub vu1_cycles_run: u64,
    pub vu1_kick_cap_hits: u64,
    pub vu1_telemetry: VuRunnerTelemetry,
    pub d2_fence_entries: u64,
    pub d2_fence_exits: u64,
    pub d2_fenced_cycles: u64,
    pub total_ee_cycles: u64,
    pub d2_fence_enter_ns: u64,
    pub d2_fence_exit_ns: u64,
}

impl MtvuStats {
    /// Fraction of attached EE cycles spent inside the scheduler-paced `D2`/`PATH3` fence (`0.0..=1.0`).
    #[inline]
    pub fn d2_fenced_fraction(&self) -> f64 {
        if self.total_ee_cycles == 0 {
            0.0
        } else {
            (self.d2_fenced_cycles as f64) / (self.total_ee_cycles as f64)
        }
    }

    /// Average wall-clock nanoseconds per `D2`/`PATH3` fence entry transition.
    #[inline]
    pub fn d2_fence_avg_enter_ns(&self) -> f64 {
        if self.d2_fence_entries == 0 {
            0.0
        } else {
            (self.d2_fence_enter_ns as f64) / (self.d2_fence_entries as f64)
        }
    }

    /// Average wall-clock nanoseconds per `D2`/`PATH3` fence exit transition (`RestoreState` -> `RestoreStateAck`).
    #[inline]
    pub fn d2_fence_avg_exit_ns(&self) -> f64 {
        if self.d2_fence_exits == 0 {
            0.0
        } else {
            (self.d2_fence_exit_ns as f64) / (self.d2_fence_exits as f64)
        }
    }

    /// Accumulate counters from another [`MtvuStats`] snapshot (used across multi-suite `--bench` / `--diff-mtvu` runs).
    pub fn accumulate(&mut self, other: &Self) {
        self.cmds_pushed = self.cmds_pushed.saturating_add(other.cmds_pushed);
        self.xgkicks_sent = self.xgkicks_sent.saturating_add(other.xgkicks_sent);
        self.path1_qwc_sent = self.path1_qwc_sent.saturating_add(other.path1_qwc_sent);
        self.path2_packets_sent = self
            .path2_packets_sent
            .saturating_add(other.path2_packets_sent);
        self.sync_total = self.sync_total.saturating_add(other.sync_total);
        self.sync_vu1_mem_read = self
            .sync_vu1_mem_read
            .saturating_add(other.sync_vu1_mem_read);
        self.sync_vif1_reg_read = self
            .sync_vif1_reg_read
            .saturating_add(other.sync_vif1_reg_read);
        self.sync_cfc2_vpu_stat = self
            .sync_cfc2_vpu_stat
            .saturating_add(other.sync_cfc2_vpu_stat);
        self.sync_d1_readback = self.sync_d1_readback.saturating_add(other.sync_d1_readback);
        self.sync_gif_path3_or_reg = self
            .sync_gif_path3_or_reg
            .saturating_add(other.sync_gif_path3_or_reg);
        self.sync_gs_privileged = self
            .sync_gs_privileged
            .saturating_add(other.sync_gs_privileged);
        self.sync_vif1_ctrl = self.sync_vif1_ctrl.saturating_add(other.sync_vif1_ctrl);
        self.sync_vblank = self.sync_vblank.saturating_add(other.sync_vblank);
        self.sync_explicit = self.sync_explicit.saturating_add(other.sync_explicit);
        self.syncs_skipped_idle = self
            .syncs_skipped_idle
            .saturating_add(other.syncs_skipped_idle);
        self.sync_wait_ns = self.sync_wait_ns.saturating_add(other.sync_wait_ns);
        self.vu1_cycles_run = self.vu1_cycles_run.saturating_add(other.vu1_cycles_run);
        self.vu1_kick_cap_hits = self
            .vu1_kick_cap_hits
            .saturating_add(other.vu1_kick_cap_hits);
        self.vu1_telemetry.vu1_programs_compiled = self
            .vu1_telemetry
            .vu1_programs_compiled
            .saturating_add(other.vu1_telemetry.vu1_programs_compiled);
        self.vu1_telemetry.epoch_hash_hits = self
            .vu1_telemetry
            .epoch_hash_hits
            .saturating_add(other.vu1_telemetry.epoch_hash_hits);
        self.vu1_telemetry.epoch_recompiles = self
            .vu1_telemetry
            .epoch_recompiles
            .saturating_add(other.vu1_telemetry.epoch_recompiles);
        self.vu1_telemetry.vu1_jit_cycles = self
            .vu1_telemetry
            .vu1_jit_cycles
            .saturating_add(other.vu1_telemetry.vu1_jit_cycles);
        self.vu1_telemetry.vu1_interp_cycles = self
            .vu1_telemetry
            .vu1_interp_cycles
            .saturating_add(other.vu1_telemetry.vu1_interp_cycles);
        self.vu1_telemetry.vu1_flags_elided = self
            .vu1_telemetry
            .vu1_flags_elided
            .saturating_add(other.vu1_telemetry.vu1_flags_elided);
        self.vu1_telemetry.vu1_flags_kept = self
            .vu1_telemetry
            .vu1_flags_kept
            .saturating_add(other.vu1_telemetry.vu1_flags_kept);
        self.d2_fence_entries = self.d2_fence_entries.saturating_add(other.d2_fence_entries);
        self.d2_fence_exits = self.d2_fence_exits.saturating_add(other.d2_fence_exits);
        self.d2_fenced_cycles = self.d2_fenced_cycles.saturating_add(other.d2_fenced_cycles);
        self.total_ee_cycles = self.total_ee_cycles.saturating_add(other.total_ee_cycles);
        self.d2_fence_enter_ns = self
            .d2_fence_enter_ns
            .saturating_add(other.d2_fence_enter_ns);
        self.d2_fence_exit_ns = self.d2_fence_exit_ns.saturating_add(other.d2_fence_exit_ns);
    }
}

/// Initial state copied from Thread 1's `Bus` when spawning an [`MtvuHandle`].
#[derive(Clone, Debug)]
pub struct MtvuInitState {
    pub vif1: VifUnit,
    pub vu1: VuState,
    pub vu1_code_mem: Box<[u8; VU1_DATA_MEM_SIZE]>,
    pub vu1_data_mem: Box<[u8; VU1_DATA_MEM_SIZE]>,
    pub vu1_code_epoch: u64,
}

/// Full architectural snapshot returned from Thread 2 to Thread 1 on [`MtvuCmd::Sync`].
#[derive(Clone, Debug)]
pub struct MtvuSnapshot {
    pub vif1: VifUnit,
    pub vu1: VuState,
    pub vu1_code_mem: [u8; VU1_DATA_MEM_SIZE],
    pub vu1_data_mem: [u8; VU1_DATA_MEM_SIZE],
    pub vu1_code_epoch: u64,
    pub xgkicks_sent: u64,
    pub path1_qwc_sent: u64,
    pub path2_packets_sent: u64,
    pub vu1_cycles_run: u64,
    pub vu1_kick_cap_hits: u64,
    pub vu1_telemetry: VuRunnerTelemetry,
    pub staged_words: Vec<u32>,
    pub staged_words_empty: bool,
    pub path1_active: bool,
}

impl MtvuSnapshot {
    fn new_zeroed() -> Box<Self> {
        Box::new(Self {
            vif1: VifUnit::new(crate::vif::VifKind::Vif1),
            vu1: VuState::new(),
            vu1_code_mem: [0u8; VU1_DATA_MEM_SIZE],
            vu1_data_mem: [0u8; VU1_DATA_MEM_SIZE],
            vu1_code_epoch: 0,
            xgkicks_sent: 0,
            path1_qwc_sent: 0,
            path2_packets_sent: 0,
            vu1_cycles_run: 0,
            vu1_kick_cap_hits: 0,
            vu1_telemetry: VuRunnerTelemetry::default(),
            staged_words: Vec::new(),
            staged_words_empty: true,
            path1_active: false,
        })
    }
}

/// Commands pushed lock-free from Thread 1 (`EE`/`DMAC`) to Thread 2 (`MTVU`).
pub enum MtvuCmd {
    PushVif1Qwc {
        qwc: Reg128,
        work_seq: u64,
    },
    PushVif1Tte {
        lo: u32,
        hi: u32,
        work_seq: u64,
    },
    PushVif1Word {
        word: u32,
        work_seq: u64,
    },
    WriteVif1Reg {
        paddr: u32,
        val: u32,
        work_seq: u64,
    },
    /// Async EE write to `VU1` Micro (`offset < 0x4000`) or Data (`offset >= 0x4000`) memory.
    WriteVu1Mem {
        offset: u16,
        len: u8,
        data: Reg128,
        work_seq: u64,
    },
    StartVu1Cmsar1 {
        tpc: u16,
        work_seq: u64,
    },
    Vu1Fbrst {
        val: u16,
        work_seq: u64,
    },
    /// Hard sync barrier carrying the pre-allocated recycled snapshot buffer (zero allocations).
    Sync {
        seq: u64,
        buf: Box<MtvuSnapshot>,
    },
    /// Quiescent Thread-1 -> Thread-2 state handoff when exiting the scheduler-paced `D2`/`PATH3`
    /// fence, carrying the recycled snapshot buffer (zero allocations) and answered by
    /// [`MtvuAck::RestoreStateAck`].
    RestoreState {
        seq: u64,
        buf: Box<MtvuSnapshot>,
    },
    Shutdown,
}

/// Typed acknowledgment sent from Thread 2 (`MTVU`) to Thread 1 on `ack_rx`, disambiguating
/// [`MtvuCmd::Sync`] responses from [`MtvuCmd::RestoreState`] handoffs.
enum MtvuAck {
    SyncDone { seq: u64, snap: Box<MtvuSnapshot> },
    RestoreStateAck { seq: u64, buf: Box<MtvuSnapshot> },
}

/// Causally ordered GIF events emitted lock-free from Thread 2 (`MTVU`) to Thread 1 (`GifUnit`).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum MtvuGifEvent {
    Path1Start,
    Path1Qwc(Reg128),
    Path1End { aborted: bool },
    Path2Begin { declared_qwc: u32, is_hl: bool },
    Path2Qwc(Reg128),
    Path2End,
    SetMskPath3(bool),
}

struct MtvuShared {
    wake_worker: Arc<ThreadWakeSignal>,
    wake_main: Arc<ThreadWakeSignal>,
    completed_work_seq: CachePadded<AtomicU64>,
    vif1_irq_pending: CachePadded<AtomicBool>,
    gif_thread1_flags: CachePadded<AtomicU8>,
    worker_blocked_on_gif_ring: CachePadded<AtomicBool>,
    worker_alive: CachePadded<AtomicBool>,
    shutdown_requested: CachePadded<AtomicBool>,
}

/// Drop guard ensuring `worker_alive = false` and Thread 1 is unparked even if Thread 2 panics.
struct WorkerAliveGuard {
    shared: Arc<MtvuShared>,
}

impl Drop for WorkerAliveGuard {
    fn drop(&mut self) {
        self.shared.worker_alive.store(false, Ordering::Release);
        self.shared.wake_main.wake_unconditional();
    }
}

/// Thread-2 [`VifGifSink`] implementation emitting `DIRECT`/`DIRECTHL` (`PATH2`) and `MSKPATH3`
/// events into `MtvuGifRing` in exact causal order with `PATH1` (`XGKICK`).
struct MtvuGifSink<'a> {
    gif_tx: &'a mut SpscProducer<MtvuGifEvent>,
    shared: &'a MtvuShared,
    path2_packets_sent: &'a mut u64,
    worker_spin_iters: u32,
    disconnected: bool,
}

impl<'a> MtvuGifSink<'a> {
    #[inline]
    fn push_event_blocking(&mut self, ev: MtvuGifEvent) {
        if self.disconnected || self.shared.shutdown_requested.load(Ordering::Acquire) {
            self.disconnected = true;
            return;
        }
        let mut pending = ev;
        let mut spins = 0u32;
        loop {
            if self.shared.shutdown_requested.load(Ordering::Acquire) {
                self.disconnected = true;
                return;
            }
            match self.gif_tx.try_push(pending) {
                Ok(_was_empty_hint) => {
                    // Exact Dekker Producer -> Consumer wakeup on `MtvuGifRing` after
                    // `head.store(Release)`; never gate on stale `cached_tail` hint.
                    self.shared.wake_main.wake_if_parked();
                    return;
                }
                Err(PushError::Full(item)) => {
                    pending = item;
                    self.shared.wake_main.wake_if_parked();
                    if spins < self.worker_spin_iters {
                        spins += 1;
                        core::hint::spin_loop();
                    } else {
                        self.shared
                            .worker_blocked_on_gif_ring
                            .store(true, Ordering::Release);
                        self.shared.wake_main.wake_if_parked();
                        self.shared.wake_worker.park_if_still_idle(|| {
                            !self.shared.shutdown_requested.load(Ordering::Acquire)
                                && !self.gif_tx.is_disconnected()
                                && self.gif_tx.free_slots() == 0
                        });
                        self.shared
                            .worker_blocked_on_gif_ring
                            .store(false, Ordering::Release);
                        spins = 0;
                    }
                }
                Err(PushError::Disconnected(_)) => {
                    self.disconnected = true;
                    return;
                }
            }
        }
    }
}

impl VifGifSink for MtvuGifSink<'_> {
    #[inline]
    fn set_mskpath3(&mut self, masked: bool) {
        self.push_event_blocking(MtvuGifEvent::SetMskPath3(masked));
        self.shared.wake_main.wake_if_parked();
    }

    #[inline]
    fn is_path1_or_path2_busy(&self) -> bool {
        // Prior `PATH1` (`XGKICK`) and `PATH2` (`DIRECT`) are already serialized in `MtvuGifRing`
        // in strict causal order; Thread 1's packet-boundary barrier guarantees completion before
        // subsequent packets run.
        false
    }

    #[inline]
    fn is_any_path_busy(&self) -> bool {
        let flags = self.shared.gif_thread1_flags.load(Ordering::Acquire);
        (flags & (GIF_FLAG_PAUSED | GIF_FLAG_PATH3_BUSY)) != 0
    }

    #[inline]
    fn is_paused(&self) -> bool {
        (self.shared.gif_thread1_flags.load(Ordering::Acquire) & GIF_FLAG_PAUSED) != 0
    }

    #[inline]
    fn can_accept_vif1_direct(&self, is_hl: bool) -> bool {
        let flags = self.shared.gif_thread1_flags.load(Ordering::Acquire);
        if (flags & (GIF_FLAG_PAUSED | GIF_FLAG_PATH3_IMAGE)) != 0 {
            return false;
        }
        if !is_hl && (flags & GIF_FLAG_PATH3_ACTIVE) != 0 && (flags & GIF_FLAG_IMT) == 0 {
            return false;
        }
        true
    }

    #[inline]
    fn begin_vif1_direct(&mut self, declared_qwc: u32, is_hl: bool) {
        *self.path2_packets_sent = self.path2_packets_sent.saturating_add(1);
        self.push_event_blocking(MtvuGifEvent::Path2Begin {
            declared_qwc,
            is_hl,
        });
    }

    #[inline]
    fn push_vif1_direct_qwc(&mut self, qwc: Reg128) {
        self.push_event_blocking(MtvuGifEvent::Path2Qwc(qwc));
    }

    #[inline]
    fn finish_vif1_direct(&mut self) {
        self.push_event_blocking(MtvuGifEvent::Path2End);
        self.shared.wake_main.wake_if_parked();
    }
}

/// Incremental Thread-2 `PATH1` (`XGKICK`) reader matching PS2 hardware BUSCLK (`1` QWC / `2` VU1
/// cycles) concurrency so `VU1` microprograms that kick an `EOP == 0` setup GIFtag while writing
/// subsequent chained GIFtags/vertices (such as retail `OSDSYS`) see the exact hardware data.
#[derive(Copy, Clone, Debug, Default)]
struct MtvuPath1Reader {
    active_addr: Option<u16>,
    queued_addr: Option<u16>,
    tag_loaded: bool,
    tag_eop: bool,
    remaining_payload_qwc: u32,
    qwc_count: u32,
    cycle_accum: u32,
}

impl MtvuPath1Reader {
    #[inline(always)]
    const fn is_active(&self) -> bool {
        self.active_addr.is_some()
    }

    #[inline(always)]
    fn reset(&mut self) {
        *self = Self::default();
    }
}

/// Thread-2 private execution state owned exclusively by the `MTVU` worker thread.
struct MtvuWorkerState {
    vif1: VifUnit,
    vu1: VuState,
    vu1_code_mem: Box<[u8; VU1_DATA_MEM_SIZE]>,
    vu1_data_mem: Box<[u8; VU1_DATA_MEM_SIZE]>,
    vu1_code_epoch: u64,
    staged_words: VecDeque<u32>,
    path1: MtvuPath1Reader,
    processed_work_seq: u64,
    xgkicks_sent: u64,
    path1_qwc_sent: u64,
    path2_packets_sent: u64,
    vu1_cycles_run: u64,
    vu1_kick_cap_hits: u64,
    worker_spin_iters: u32,
    disconnected: bool,
}

impl MtvuWorkerState {
    fn from_init(init: MtvuInitState, worker_spin_iters: u32) -> Self {
        Self {
            vif1: init.vif1,
            vu1: init.vu1,
            vu1_code_mem: init.vu1_code_mem,
            vu1_data_mem: init.vu1_data_mem,
            vu1_code_epoch: init.vu1_code_epoch,
            staged_words: VecDeque::with_capacity(4096),
            path1: MtvuPath1Reader::default(),
            processed_work_seq: 0,
            xgkicks_sent: 0,
            path1_qwc_sent: 0,
            path2_packets_sent: 0,
            vu1_cycles_run: 0,
            vu1_kick_cap_hits: 0,
            worker_spin_iters,
            disconnected: false,
        }
    }

    #[inline]
    fn push_word_or_stage(&mut self, word: u32) {
        if self.staged_words.is_empty() && self.vif1.push_cpu_fifo_word(word) {
            return;
        }
        if self.staged_words.len() < MAX_STAGED_WORDS {
            self.staged_words.push_back(word);
        } else {
            tracing::warn!(
                max_words = MAX_STAGED_WORDS,
                "MTVU VIF1 staging overflow while stalled; dropping word"
            );
        }
    }

    #[inline]
    fn drain_staged_into_vif1(&mut self) -> bool {
        let mut moved = false;
        while let Some(&word) = self.staged_words.front() {
            if self.vif1.push_cpu_fifo_word(word) {
                let _ = self.staged_words.pop_front();
                moved = true;
            } else {
                break;
            }
        }
        moved
    }

    #[inline]
    fn read_vu1_data_qwc_raw(vu1_data_mem: &[u8; VU1_DATA_MEM_SIZE], qwc_addr: u16) -> Reg128 {
        let off = usize::from(qwc_addr & VU1_DATA_QWC_MASK) * 16;
        let d = &vu1_data_mem[off..off + 16];
        let lo = u64::from_le_bytes([d[0], d[1], d[2], d[3], d[4], d[5], d[6], d[7]]);
        let hi = u64::from_le_bytes([d[8], d[9], d[10], d[11], d[12], d[13], d[14], d[15]]);
        Reg128::from_u64_pair(lo, hi)
    }

    /// Initiate or queue a `VU1 XGKICK` `PATH1` transfer on Thread 2, matching hardware
    /// second-`XGKICK` stall semantics (`ps2tek` `#vupipelining`).
    fn kick_path1(
        &mut self,
        start_qwc: u16,
        gif_tx: &mut SpscProducer<MtvuGifEvent>,
        shared: &MtvuShared,
    ) {
        let addr = start_qwc & VU1_DATA_QWC_MASK;
        self.xgkicks_sent = self.xgkicks_sent.saturating_add(1);
        if self.path1.active_addr.is_none() {
            self.path1.active_addr = Some(addr);
            self.path1.tag_loaded = false;
            self.path1.tag_eop = false;
            self.path1.remaining_payload_qwc = 0;
            self.path1.qwc_count = 0;
            self.path1.cycle_accum = 0;
            let mut sink = MtvuGifSink {
                gif_tx,
                shared,
                path2_packets_sent: &mut self.path2_packets_sent,
                worker_spin_iters: self.worker_spin_iters,
                disconnected: self.disconnected,
            };
            sink.push_event_blocking(MtvuGifEvent::Path1Start);
            self.disconnected = sink.disconnected;
        } else {
            self.path1.queued_addr = Some(addr);
            if self.vu1.running {
                self.vu1.xgkick_stall = true;
            }
        }
    }

    /// Advance the active `PATH1` `XGKICK` reader by 1 QWC, pushing `MtvuGifEvent::Path1Qwc` (and
    /// `Path1End` on `EOP == 1` or `MAX_PATH1_QWC_PER_KICK` truncation) into `MtvuGifRing`.
    ///
    /// When `stop_on_zero_tag` is `true` and the reader is at a tag boundary whose QWC is all-zero
    /// (`NLOOP == 0, EOP == 0`), yields (`returns false`) so following `VIF1`/`VU1` writes can
    /// populate the continuation GIFtag before consuming it.
    fn step_path1_one_qwc(
        &mut self,
        stop_on_zero_tag: bool,
        gif_tx: &mut SpscProducer<MtvuGifEvent>,
        shared: &MtvuShared,
    ) -> bool {
        let Some(addr) = self.path1.active_addr else {
            return false;
        };
        if self.disconnected {
            return false;
        }
        let qwc = Self::read_vu1_data_qwc_raw(&self.vu1_data_mem, addr);
        if !self.path1.tag_loaded && stop_on_zero_tag && qwc == Reg128::ZERO {
            return false;
        }

        let next_addr = addr.wrapping_add(1) & VU1_DATA_QWC_MASK;
        self.path1.active_addr = Some(next_addr);
        self.path1.qwc_count = self.path1.qwc_count.saturating_add(1);
        self.path1_qwc_sent = self.path1_qwc_sent.saturating_add(1);

        let mut sink = MtvuGifSink {
            gif_tx,
            shared,
            path2_packets_sent: &mut self.path2_packets_sent,
            worker_spin_iters: self.worker_spin_iters,
            disconnected: self.disconnected,
        };
        sink.push_event_blocking(MtvuGifEvent::Path1Qwc(qwc));

        let mut packet_done = false;
        let mut aborted = false;
        if !self.path1.tag_loaded {
            let tag = GifTag::from_qwc(qwc);
            let nloop = u32::from(tag.nloop);
            if nloop == 0 {
                if tag.eop {
                    packet_done = true;
                }
            } else {
                let nreg = if tag.nregs == 0 {
                    16u32
                } else {
                    u32::from(tag.nregs)
                };
                let payload_qwc = match tag.format {
                    GifDataFormat::Packed => nloop.saturating_mul(nreg),
                    GifDataFormat::Reglist => nloop.saturating_mul(nreg).div_ceil(2),
                    GifDataFormat::Image => nloop,
                };
                if payload_qwc == 0 {
                    if tag.eop {
                        packet_done = true;
                    }
                } else {
                    self.path1.tag_loaded = true;
                    self.path1.tag_eop = tag.eop;
                    self.path1.remaining_payload_qwc = payload_qwc;
                }
            }
        } else {
            self.path1.remaining_payload_qwc = self.path1.remaining_payload_qwc.saturating_sub(1);
            if self.path1.remaining_payload_qwc == 0 {
                self.path1.tag_loaded = false;
                if self.path1.tag_eop {
                    packet_done = true;
                }
            }
        }

        if !packet_done && self.path1.qwc_count >= MAX_PATH1_QWC_PER_KICK {
            tracing::warn!(
                max_qwc = MAX_PATH1_QWC_PER_KICK,
                addr = next_addr,
                "MTVU XGKICK hit safety QWC limit without EOP; truncating PATH1 packet"
            );
            packet_done = true;
            aborted = true;
        }

        if packet_done {
            sink.push_event_blocking(MtvuGifEvent::Path1End { aborted });
            shared.wake_main.wake_if_parked();
            self.path1.tag_loaded = false;
            self.path1.tag_eop = false;
            self.path1.remaining_payload_qwc = 0;
            self.path1.qwc_count = 0;
            if let Some(queued) = self.path1.queued_addr.take() {
                self.path1.active_addr = Some(queued);
                self.vu1.xgkick_stall = false;
                sink.push_event_blocking(MtvuGifEvent::Path1Start);
            } else {
                self.path1.active_addr = None;
                self.vu1.xgkick_stall = false;
            }
        }

        self.disconnected = sink.disconnected;
        true
    }

    /// Drain ready `PATH1` QWCs into `MtvuGifRing`. When `force_close` is `false`, stops cleanly
    /// if an `EOP == 0` continuation arrives at an all-zero QWC awaiting later writes; when
    /// `force_close` is `true`, drains through `EOP == 1` or `MAX_PATH1_QWC_PER_KICK`.
    fn drain_path1(
        &mut self,
        force_close: bool,
        gif_tx: &mut SpscProducer<MtvuGifEvent>,
        shared: &MtvuShared,
    ) {
        let mut steps = 0u32;
        while self.path1.is_active() && !self.disconnected && steps <= MAX_PATH1_QWC_PER_KICK + 1 {
            if !self.step_path1_one_qwc(!force_close, gif_tx, shared) {
                break;
            }
            steps = steps.saturating_add(1);
        }
    }

    /// Run `VU1` microprogram until `E`-bit halt or `MAX_MTVU_CYCLES_PER_KICK` safety bound,
    /// pacing active `XGKICK` (`PATH1`) reads at exact hardware BUSCLK (`1` QWC / `2` VU1 cycles)
    /// while `VU1` runs concurrently.
    fn run_vu1_to_completion<R: VuMicroRunner>(
        &mut self,
        vu_runner: &mut R,
        gif_tx: &mut SpscProducer<MtvuGifEvent>,
        shared: &MtvuShared,
    ) {
        let mut kick_cycles = 0u32;
        while self.vu1.running
            && kick_cycles < MAX_MTVU_CYCLES_PER_KICK
            && !self.disconnected
            && !shared.shutdown_requested.load(Ordering::Acquire)
        {
            // If `VU1` is stalled on a second `XGKICK`, step the active first `XGKICK` until it
            // finishes (`EOP == 1` or cap), promoting the queued kick and releasing `xgkick_stall`.
            if self.vu1.xgkick_stall {
                if !self.path1.is_active() {
                    self.vu1.xgkick_stall = false;
                } else {
                    let mut guard = 0u32;
                    while self.vu1.xgkick_stall
                        && self.path1.is_active()
                        && !self.disconnected
                        && guard <= MAX_PATH1_QWC_PER_KICK
                    {
                        let _ = self.step_path1_one_qwc(false, gif_tx, shared);
                        guard = guard.saturating_add(1);
                    }
                    if self.vu1.xgkick_stall {
                        break;
                    }
                }
            }

            // Full-speed `4096`-cycle chunks when `PATH1` is idle; exact `2`-cycle BUSCLK beats
            // while an `XGKICK` streams concurrently with `VU1` writes to `vu1_data_mem`.
            let chunk_cap = if self.path1.is_active() {
                2
            } else {
                MTVU_VU1_CHUNK_CYCLES
            };
            let budget = chunk_cap.min(MAX_MTVU_CYCLES_PER_KICK - kick_cycles);
            let io = VuMicroIo {
                vif_top: self.vif1.top,
                vif_itop: self.vif1.itop,
                is_vu1: true,
            };
            let (ran, outcome) = vu_runner.run_vu_cycles(
                VuUnit::Vu1,
                &mut self.vu1,
                self.vu1_code_mem.as_slice(),
                self.vu1_data_mem.as_mut_slice(),
                self.vu1_code_epoch,
                io,
                budget,
            );
            kick_cycles = kick_cycles.saturating_add(ran);
            self.vu1_cycles_run = self.vu1_cycles_run.saturating_add(u64::from(ran));

            if self.path1.is_active() && ran > 0 {
                self.path1.cycle_accum = self.path1.cycle_accum.saturating_add(ran);
                while self.path1.cycle_accum >= 2 && self.path1.is_active() && !self.disconnected {
                    self.path1.cycle_accum -= 2;
                    if !self.step_path1_one_qwc(true, gif_tx, shared) {
                        break;
                    }
                }
            }

            if let Some(addr) = outcome.xgkick_addr {
                self.kick_path1(addr, gif_tx, shared);
            }
            if ran == 0 {
                break;
            }
        }
        if self.vu1.running && kick_cycles >= MAX_MTVU_CYCLES_PER_KICK {
            self.vu1_kick_cap_hits = self.vu1_kick_cap_hits.saturating_add(1);
            tracing::warn!(
                tpc = format_args!("0x{:03X}", self.vu1.tpc),
                cap = MAX_MTVU_CYCLES_PER_KICK,
                "MTVU VU1 kick exceeded cycle cap; yielding to command loop"
            );
        }
        if !self.vu1.running && self.path1.is_active() {
            // Drain all ready valid QWCs of the completed microprogram's `XGKICK` immediately,
            // while pausing cleanly if an `EOP == 0` continuation tag is still zeroed awaiting
            // following `VIF1`/`VU1` data.
            self.drain_path1(false, gif_tx, shared);
        }
    }

    /// Advance `VIF1` and `VU1` until quiescent (idle, needs more FIFO input, stalled on
    /// `VIS`/`VSS`/`VFS`/`ER0`/`ER1`, or waiting on Thread 1's `GIF` `VGW`).
    fn step_vif1_and_vu1<R: VuMicroRunner>(
        &mut self,
        vu_runner: &mut R,
        gif_tx: &mut SpscProducer<MtvuGifEvent>,
        shared: &MtvuShared,
    ) {
        for _ in 0..MAX_VIF_VU_STEP_ITERS {
            if self.disconnected || shared.shutdown_requested.load(Ordering::Acquire) {
                break;
            }
            let moved = self.drain_staged_into_vif1();

            let raised_irq = {
                let mut sink = MtvuGifSink {
                    gif_tx,
                    shared,
                    path2_packets_sent: &mut self.path2_packets_sent,
                    worker_spin_iters: self.worker_spin_iters,
                    disconnected: self.disconnected,
                };
                let irq = self.vif1.step_with_sink(
                    &mut self.vu1,
                    self.vu1_code_mem.as_mut_slice(),
                    self.vu1_data_mem.as_mut_slice(),
                    Some(&mut sink),
                );
                self.disconnected = sink.disconnected;
                irq
            };
            if raised_irq {
                shared.vif1_irq_pending.store(true, Ordering::Release);
            }
            if self.vif1.take_micro_mem_written() {
                self.vu1_code_epoch = self.vu1_code_epoch.wrapping_add(1);
            }
            if !self.vu1.running && self.path1.is_active() {
                self.drain_path1(false, gif_tx, shared);
            }

            if self.vu1.running {
                self.run_vu1_to_completion(vu_runner, gif_tx, shared);
                // If `vu1` hit the single-kick cap and is still running, yield back to cmd loop so
                // `FBRST` / `Shutdown` can be processed without spinning.
                if self.vu1.running {
                    break;
                }
                // `vu1` halted: loop once more so `VIF1` can resume any pending `MSCAL`/`FLUSH`/`MPG`.
                continue;
            }

            if self.vif1.is_stalled() || self.vif1.is_waiting_on_gif() {
                break;
            }
            if !moved && self.staged_words.is_empty() {
                break;
            }
        }
    }

    fn apply_vu1_mem_write(&mut self, offset: u16, len: u8, data: Reg128) {
        let off = usize::from(offset);
        let bytes = data.0.to_le_bytes();
        let (slice, is_micro) = if off < VU1_DATA_MEM_SIZE {
            (self.vu1_code_mem.as_mut_slice(), true)
        } else {
            (self.vu1_data_mem.as_mut_slice(), false)
        };
        let local = off & (VU1_DATA_MEM_SIZE - 1);
        let copy_len = usize::from(len).min(16).min(VU1_DATA_MEM_SIZE - local);
        slice[local..local + copy_len].copy_from_slice(&bytes[..copy_len]);
        if is_micro {
            self.vu1_code_epoch = self.vu1_code_epoch.wrapping_add(1);
        }
    }

    fn fill_snapshot<R: VuMicroRunner>(&self, vu_runner: &R, dst: &mut MtvuSnapshot) {
        dst.vif1 = self.vif1.clone();
        dst.vu1 = self.vu1.clone();
        dst.vu1_code_mem
            .copy_from_slice(self.vu1_code_mem.as_slice());
        dst.vu1_data_mem
            .copy_from_slice(self.vu1_data_mem.as_slice());
        dst.vu1_code_epoch = self.vu1_code_epoch;
        dst.xgkicks_sent = self.xgkicks_sent;
        dst.path1_qwc_sent = self.path1_qwc_sent;
        dst.path2_packets_sent = self.path2_packets_sent;
        dst.vu1_cycles_run = self.vu1_cycles_run;
        dst.vu1_kick_cap_hits = self.vu1_kick_cap_hits;
        dst.vu1_telemetry = vu_runner.vu1_telemetry();
        dst.staged_words.clear();
        if !self.staged_words.is_empty() {
            dst.staged_words.extend(self.staged_words.iter().copied());
        }
        dst.staged_words_empty = self.staged_words.is_empty();
        dst.path1_active = self.path1.is_active();
    }
}

#[cfg_attr(test, allow(clippy::too_many_arguments))]
fn worker_loop<R: VuMicroRunner>(
    init: MtvuInitState,
    mut cmd_rx: SpscConsumer<MtvuCmd>,
    mut gif_tx: SpscProducer<MtvuGifEvent>,
    mut ack_tx: SpscProducer<MtvuAck>,
    shared: Arc<MtvuShared>,
    mut vu_runner: R,
    worker_spin_iters: u32,
    #[cfg(test)] test_gate: Option<Arc<tests::WorkerGate>>,
) {
    let _alive_guard = WorkerAliveGuard {
        shared: Arc::clone(&shared),
    };
    shared.wake_worker.register_sleeper(thread::current());

    let mut state = MtvuWorkerState::from_init(init, worker_spin_iters);
    let mut spins = 0u32;
    let mut last_gif_flags = shared.gif_thread1_flags.load(Ordering::Acquire);

    loop {
        if shared.shutdown_requested.load(Ordering::Acquire) {
            break;
        }
        #[cfg(test)]
        if let Some(ref gate) = test_gate {
            gate.wait_for_pop_permit();
            if shared.shutdown_requested.load(Ordering::Acquire) {
                break;
            }
        }
        if let Some(cmd) = cmd_rx.try_pop() {
            spins = 0;
            // Exact Dekker Consumer -> Producer backpressure wakeup immediately after
            // `tail.store(Release)` and BEFORE executing `match cmd`: wakes a full-ring parked
            // Thread 1 on slot 1 even if `cmd` executes a long VU1 kick or hits `MtvuGifRing`.
            shared.wake_main.wake_if_parked();
            match cmd {
                MtvuCmd::PushVif1Qwc { qwc, work_seq } => {
                    for &w in qwc.u32_lanes() {
                        state.push_word_or_stage(w);
                    }
                    state.processed_work_seq = work_seq;
                    state.step_vif1_and_vu1(&mut vu_runner, &mut gif_tx, &shared);
                }
                MtvuCmd::PushVif1Tte { lo, hi, work_seq } => {
                    state.push_word_or_stage(lo);
                    state.push_word_or_stage(hi);
                    state.processed_work_seq = work_seq;
                    state.step_vif1_and_vu1(&mut vu_runner, &mut gif_tx, &shared);
                }
                MtvuCmd::PushVif1Word { word, work_seq } => {
                    state.push_word_or_stage(word);
                    state.processed_work_seq = work_seq;
                    state.step_vif1_and_vu1(&mut vu_runner, &mut gif_tx, &shared);
                }
                MtvuCmd::WriteVif1Reg {
                    paddr,
                    val,
                    work_seq,
                } => {
                    state.vif1.write32(paddr, val);
                    if (paddr & 0x03F0) == 0x010 && (val & 0x01) != 0 {
                        // `VIF1_FBRST.RST`: discard any overflow staged words as well.
                        state.staged_words.clear();
                    }
                    state.processed_work_seq = work_seq;
                    state.step_vif1_and_vu1(&mut vu_runner, &mut gif_tx, &shared);
                }
                MtvuCmd::WriteVu1Mem {
                    offset,
                    len,
                    data,
                    work_seq,
                } => {
                    state.apply_vu1_mem_write(offset, len, data);
                    state.processed_work_seq = work_seq;
                    if state.path1.is_active() && !state.vu1.running {
                        state.drain_path1(false, &mut gif_tx, &shared);
                    }
                }
                MtvuCmd::StartVu1Cmsar1 { tpc, work_seq } => {
                    state.vu1.cmsar1 = tpc;
                    if !state.vu1.running {
                        state.vu1.start_micro(tpc, VU1_TPC_MASK);
                    }
                    state.processed_work_seq = work_seq;
                    state.step_vif1_and_vu1(&mut vu_runner, &mut gif_tx, &shared);
                }
                MtvuCmd::Vu1Fbrst { val, work_seq } => {
                    if (val & 0x0100) != 0 {
                        state.vu1.running = false;
                    }
                    if (val & 0x0200) != 0 {
                        state.vu1.reset_unit();
                        if state.path1.is_active() {
                            let mut sink = MtvuGifSink {
                                gif_tx: &mut gif_tx,
                                shared: &shared,
                                path2_packets_sent: &mut state.path2_packets_sent,
                                worker_spin_iters: state.worker_spin_iters,
                                disconnected: state.disconnected,
                            };
                            sink.push_event_blocking(MtvuGifEvent::Path1End { aborted: true });
                            shared.wake_main.wake_if_parked();
                            state.disconnected = sink.disconnected;
                            state.path1.reset();
                        }
                    }
                    state.processed_work_seq = work_seq;
                    state.step_vif1_and_vu1(&mut vu_runner, &mut gif_tx, &shared);
                }
                MtvuCmd::Sync { seq, mut buf } => {
                    state.step_vif1_and_vu1(&mut vu_runner, &mut gif_tx, &shared);
                    state.fill_snapshot(&vu_runner, &mut buf);
                    shared
                        .completed_work_seq
                        .store(state.processed_work_seq, Ordering::Release);
                    let mut pending = MtvuAck::SyncDone { seq, snap: buf };
                    loop {
                        if shared.shutdown_requested.load(Ordering::Acquire) {
                            state.disconnected = true;
                            break;
                        }
                        match ack_tx.try_push(pending) {
                            Ok(_) => {
                                shared.wake_main.wake_if_parked();
                                break;
                            }
                            Err(PushError::Full(item)) => {
                                pending = item;
                                shared.wake_main.wake_if_parked();
                                core::hint::spin_loop();
                            }
                            Err(PushError::Disconnected(_)) => {
                                state.disconnected = true;
                                break;
                            }
                        }
                    }
                }
                MtvuCmd::RestoreState { seq, mut buf } => {
                    state.vif1 = buf.vif1.clone();
                    state.vu1 = buf.vu1.clone();
                    state.vu1_code_mem.copy_from_slice(&buf.vu1_code_mem);
                    state.vu1_data_mem.copy_from_slice(&buf.vu1_data_mem);
                    state.vu1_code_epoch = buf.vu1_code_epoch;
                    state.staged_words.clear();
                    state.path1.reset();
                    buf.staged_words.clear();
                    shared.vif1_irq_pending.store(false, Ordering::Release);
                    shared
                        .completed_work_seq
                        .store(state.processed_work_seq, Ordering::Release);
                    let mut pending = MtvuAck::RestoreStateAck { seq, buf };
                    loop {
                        if shared.shutdown_requested.load(Ordering::Acquire) {
                            state.disconnected = true;
                            break;
                        }
                        match ack_tx.try_push(pending) {
                            Ok(_) => {
                                shared.wake_main.wake_if_parked();
                                break;
                            }
                            Err(PushError::Full(item)) => {
                                pending = item;
                                shared.wake_main.wake_if_parked();
                                core::hint::spin_loop();
                            }
                            Err(PushError::Disconnected(_)) => {
                                state.disconnected = true;
                                break;
                            }
                        }
                    }
                }
                MtvuCmd::Shutdown => break,
            }

            if state.disconnected {
                break;
            }
            if cmd_rx.is_empty() && !state.vu1.running {
                shared
                    .completed_work_seq
                    .store(state.processed_work_seq, Ordering::Release);
            }
            continue;
        }

        // If `VIF1` was previously blocked on `VGW` and Thread 1 updated `GIF` pause/PATH3/IMT
        // status flags, re-step cleanly before parking.
        let cur_gif_flags = shared.gif_thread1_flags.load(Ordering::Acquire);
        if state.vif1.is_waiting_on_gif() && cur_gif_flags != last_gif_flags {
            last_gif_flags = cur_gif_flags;
            state.step_vif1_and_vu1(&mut vu_runner, &mut gif_tx, &shared);
            shared
                .completed_work_seq
                .store(state.processed_work_seq, Ordering::Release);
            continue;
        }

        if shared.shutdown_requested.load(Ordering::Acquire)
            || cmd_rx.is_disconnected()
            || gif_tx.is_disconnected()
            || ack_tx.is_disconnected()
        {
            break;
        }

        if spins < worker_spin_iters {
            spins += 1;
            core::hint::spin_loop();
        } else {
            shared
                .completed_work_seq
                .store(state.processed_work_seq, Ordering::Release);
            shared.wake_worker.park_if_still_idle(|| {
                let gif_changed = state.vif1.is_waiting_on_gif()
                    && shared.gif_thread1_flags.load(Ordering::Acquire) != last_gif_flags;
                !shared.shutdown_requested.load(Ordering::Acquire)
                    && !gif_changed
                    && cmd_rx.is_empty()
                    && !cmd_rx.is_disconnected()
                    && !gif_tx.is_disconnected()
            });
            spins = 0;
        }
    }
}

/// Thread-1 handle owning the `MTVU` worker thread and lock-free SPSC ring endpoints.
///
/// Concrete (non-generic, `0` `unsafe`, `0` `dyn Trait`) so [`crate::bus::Bus`] holds
/// `Option<MtvuHandle>` cleanly without creating a crate dependency on `ps2-jit`.
pub struct MtvuHandle {
    cmd_tx: SpscProducer<MtvuCmd>,
    gif_rx: SpscConsumer<MtvuGifEvent>,
    ack_rx: SpscConsumer<MtvuAck>,
    shared: Arc<MtvuShared>,
    join_handle: Option<JoinHandle<()>>,
    /// Single pre-allocated recycled snapshot buffer (zero allocations per `sync_mtvu`).
    recycle_snapshot: Option<Box<MtvuSnapshot>>,
    submitted_work_seq: u64,
    /// `submitted_work_seq` mirrored back to Thread 1 on the most recent `Sync` (or `spawn`).
    last_synced_work_seq: u64,
    /// `true` when Thread 2 was completely idle/halted (not running `VU1`, `VIF1` idle/unstalled/
    /// not waiting on `GIF`, no staged words, no active `PATH1` kick) at `last_synced_work_seq`.
    /// Cleared immediately on every non-`Sync`/`Shutdown` command push.
    idle_at_last_sync: bool,
    /// `true` if the most recent `Sync` snapshot observed an unclosed `EOP == 0` `PATH1` kick on Thread 2.
    last_sync_path1_active: bool,
    next_sync_seq: u64,
    /// `true` while draining an active `PATH1` (`XGKICK`) burst from `gif_rx`.
    in_path1_burst: bool,
    /// `true` while draining an active `PATH2` (`DIRECT`/`DIRECTHL`) burst from `gif_rx`.
    in_path2_burst: bool,
    producer_spin_iters: u32,
    pub last_error: Option<MtvuNoProgressError>,
    pub stats: MtvuStats,
}

/// Read-only [`DmaFifoSink`] view used by `Bus::can_any_fifo_dma_progress(&self)` to query
/// `DMAC D1` readiness without mutable access.
pub(crate) struct MtvuQuerySink<'a>(pub &'a MtvuHandle);

impl DmaFifoSink for MtvuQuerySink<'_> {
    #[inline(always)]
    fn supports_tte(&self) -> bool {
        true
    }

    #[inline(always)]
    fn can_accept_qwc(&self) -> bool {
        self.0.is_worker_alive() && self.0.cmd_tx.free_slots() >= 1
    }

    #[inline(always)]
    fn push_dma_qwc(&mut self, _qwc: Reg128) {}

    #[inline(always)]
    fn can_accept_tte(&self) -> bool {
        self.0.is_worker_alive() && self.0.cmd_tx.free_slots() >= 1
    }

    #[inline(always)]
    fn push_dma_tte(&mut self, _lo: u32, _hi: u32) {}
}

/// Static-dispatch [`DmaFifoSink`] adapter feeding `DMAC D1` (`VIF1` `DIR == 1`) directly into
/// [`MtvuHandle`]'s lock-free `MtvuCmdRing` on Thread 1.
pub(crate) struct MtvuDmaSink<'a> {
    pub handle: &'a mut MtvuHandle,
    pub pushed_any: bool,
}

impl DmaFifoSink for MtvuDmaSink<'_> {
    #[inline(always)]
    fn supports_tte(&self) -> bool {
        true
    }

    #[inline(always)]
    fn can_accept_qwc(&self) -> bool {
        self.handle.is_worker_alive() && self.handle.cmd_tx.free_slots() >= 1
    }

    #[inline]
    fn push_dma_qwc(&mut self, qwc: Reg128) {
        self.handle.push_vif1_qwc_nonblocking_hint(qwc);
        self.pushed_any = true;
    }

    #[inline(always)]
    fn can_accept_tte(&self) -> bool {
        self.handle.is_worker_alive() && self.handle.cmd_tx.free_slots() >= 1
    }

    #[inline]
    fn push_dma_tte(&mut self, lo: u32, hi: u32) {
        self.handle.push_vif1_tte_nonblocking_hint(lo, hi);
        self.pushed_any = true;
    }
}

impl MtvuHandle {
    /// Spawn Thread 2 (`ps2-mtvu`) executing `VIF1` + `VU1` with the statically monomorphized
    /// runner constructed by `make_runner` on Thread 2.
    pub fn spawn<R, F>(make_runner: F, init: MtvuInitState) -> std::io::Result<Self>
    where
        R: VuMicroRunner,
        F: FnOnce() -> R + Send + 'static,
    {
        Self::spawn_with_capacities(make_runner, init, MTVU_CMD_RING_CAP, MTVU_GIF_RING_CAP)
    }

    fn spawn_with_capacities<R, F>(
        make_runner: F,
        init: MtvuInitState,
        cmd_cap: usize,
        gif_cap: usize,
    ) -> std::io::Result<Self>
    where
        R: VuMicroRunner,
        F: FnOnce() -> R + Send + 'static,
    {
        Self::spawn_with_config(make_runner, init, cmd_cap, gif_cap, 64, WORKER_SPIN_ITERS)
    }

    fn spawn_with_config<R, F>(
        make_runner: F,
        init: MtvuInitState,
        cmd_cap: usize,
        gif_cap: usize,
        producer_spin_iters: u32,
        worker_spin_iters: u32,
    ) -> std::io::Result<Self>
    where
        R: VuMicroRunner,
        F: FnOnce() -> R + Send + 'static,
    {
        Self::spawn_with_config_inner(
            make_runner,
            init,
            cmd_cap,
            gif_cap,
            producer_spin_iters,
            worker_spin_iters,
            #[cfg(test)]
            None,
        )
    }

    #[cfg(test)]
    fn spawn_with_test_gate<R, F>(
        make_runner: F,
        init: MtvuInitState,
        cmd_cap: usize,
        gif_cap: usize,
        producer_spin_iters: u32,
        worker_spin_iters: u32,
        test_gate: Arc<tests::WorkerGate>,
    ) -> std::io::Result<Self>
    where
        R: VuMicroRunner,
        F: FnOnce() -> R + Send + 'static,
    {
        Self::spawn_with_config_inner(
            make_runner,
            init,
            cmd_cap,
            gif_cap,
            producer_spin_iters,
            worker_spin_iters,
            Some(test_gate),
        )
    }

    fn spawn_with_config_inner<R, F>(
        make_runner: F,
        init: MtvuInitState,
        cmd_cap: usize,
        gif_cap: usize,
        producer_spin_iters: u32,
        worker_spin_iters: u32,
        #[cfg(test)] test_gate: Option<Arc<tests::WorkerGate>>,
    ) -> std::io::Result<Self>
    where
        R: VuMicroRunner,
        F: FnOnce() -> R + Send + 'static,
    {
        let wake_worker = Arc::new(ThreadWakeSignal::new_unbound());
        let wake_main = Arc::new(ThreadWakeSignal::new(thread::current()));

        let (cmd_tx, cmd_rx) = spsc_channel_with_wakes::<MtvuCmd>(
            cmd_cap,
            Some(Arc::clone(&wake_worker)),
            Some(Arc::clone(&wake_main)),
        );
        let (gif_tx, gif_rx) = spsc_channel_with_wakes::<MtvuGifEvent>(
            gif_cap,
            Some(Arc::clone(&wake_main)),
            Some(Arc::clone(&wake_worker)),
        );
        let (ack_tx, ack_rx) = spsc_channel_with_wakes::<MtvuAck>(
            MTVU_ACK_RING_CAP,
            Some(Arc::clone(&wake_main)),
            Some(Arc::clone(&wake_worker)),
        );

        let shared = Arc::new(MtvuShared {
            wake_worker: Arc::clone(&wake_worker),
            wake_main: Arc::clone(&wake_main),
            completed_work_seq: CachePadded::new(AtomicU64::new(0)),
            vif1_irq_pending: CachePadded::new(AtomicBool::new(false)),
            gif_thread1_flags: CachePadded::new(AtomicU8::new(0)),
            worker_blocked_on_gif_ring: CachePadded::new(AtomicBool::new(false)),
            worker_alive: CachePadded::new(AtomicBool::new(true)),
            shutdown_requested: CachePadded::new(AtomicBool::new(false)),
        });

        let initial_idle =
            !init.vu1.running && init.vif1.is_idle() && !init.vif1.is_waiting_on_gif();
        let thread_shared = Arc::clone(&shared);
        let join_handle = thread::Builder::new()
            .name("ps2-mtvu".to_owned())
            .spawn(move || {
                let runner = make_runner();
                worker_loop(
                    init,
                    cmd_rx,
                    gif_tx,
                    ack_tx,
                    thread_shared,
                    runner,
                    worker_spin_iters,
                    #[cfg(test)]
                    test_gate,
                );
            })?;
        wake_worker.register_sleeper(join_handle.thread().clone());

        Ok(Self {
            cmd_tx,
            gif_rx,
            ack_rx,
            shared,
            join_handle: Some(join_handle),
            recycle_snapshot: Some(MtvuSnapshot::new_zeroed()),
            submitted_work_seq: 0,
            last_synced_work_seq: 0,
            idle_at_last_sync: initial_idle,
            last_sync_path1_active: false,
            next_sync_seq: 1,
            in_path1_burst: false,
            in_path2_burst: false,
            producer_spin_iters,
            last_error: None,
            stats: MtvuStats::default(),
        })
    }

    #[inline(always)]
    pub fn is_worker_alive(&self) -> bool {
        self.shared.worker_alive.load(Ordering::Acquire) && !self.cmd_tx.is_disconnected()
    }

    #[inline(always)]
    pub fn has_inflight_work(&mut self) -> bool {
        self.submitted_work_seq != self.shared.completed_work_seq.load(Ordering::Acquire)
            || !self.gif_rx.is_empty()
    }

    #[inline(always)]
    pub fn has_gif_events(&mut self) -> bool {
        !self.gif_rx.is_empty()
    }

    #[inline(always)]
    pub fn is_vif1_irq_pending(&self) -> bool {
        self.shared.vif1_irq_pending.load(Ordering::Acquire)
    }

    #[inline(always)]
    pub fn take_vif1_irq(&self) -> bool {
        if !self.shared.vif1_irq_pending.load(Ordering::Acquire) {
            return false;
        }
        self.shared.vif1_irq_pending.swap(false, Ordering::AcqRel)
    }

    /// Return `true` iff Thread 1's local `vif1`/`vu1` snapshot is provably up to date and
    /// Thread 2 is completely idle (zero commands submitted since `last_synced_work_seq`, worker
    /// halted/idle/unstalled with no `VGW` wait, staged words, or active `PATH1` kick, and
    /// `MtvuGifRing` empty). Increments `stats.syncs_skipped_idle` when returning `true`.
    #[inline]
    pub fn can_skip_idle_sync(&mut self) -> bool {
        let can_skip = self.idle_at_last_sync
            && self.submitted_work_seq == self.last_synced_work_seq
            && self.gif_rx.is_empty()
            && !self.in_path1_burst
            && !self.in_path2_burst;
        if can_skip {
            debug_assert_eq!(
                self.shared.completed_work_seq.load(Ordering::Acquire),
                self.last_synced_work_seq
            );
            self.stats.syncs_skipped_idle = self.stats.syncs_skipped_idle.saturating_add(1);
        }
        can_skip
    }

    /// Publish Thread 1's `GifUnit` pause / `PATH3` / `IMT` status bits to Thread 2's `MtvuGifSink`.
    #[inline(always)]
    pub fn publish_gif_flags(&self, flags: u8) {
        let prev = self.shared.gif_thread1_flags.swap(flags, Ordering::Release);
        if prev != flags {
            self.shared.wake_worker.wake_if_parked();
        }
    }

    /// Wake Thread 2 if it parked (called at burst boundaries such as DMA completion or sync).
    #[inline(always)]
    pub fn wake_worker_burst(&self) {
        self.shared.wake_worker.wake_if_parked();
    }

    #[inline]
    fn next_work_seq(&mut self) -> u64 {
        self.submitted_work_seq = self.submitted_work_seq.wrapping_add(1);
        self.idle_at_last_sync = false;
        self.stats.cmds_pushed = self.stats.cmds_pushed.saturating_add(1);
        self.submitted_work_seq
    }

    #[inline]
    fn push_vif1_qwc_nonblocking_hint(&mut self, qwc: Reg128) {
        let work_seq = self.next_work_seq();
        if self
            .cmd_tx
            .try_push(MtvuCmd::PushVif1Qwc { qwc, work_seq })
            .is_ok()
        {
            // Exact Dekker wakeup after `head.store(Release)`; prevents `D1` stall if
            // `MtvuCmdRing` fills while Thread 2 parked after stale `cached_tail`.
            self.shared.wake_worker.wake_if_parked();
        }
    }

    #[inline]
    fn push_vif1_tte_nonblocking_hint(&mut self, lo: u32, hi: u32) {
        let work_seq = self.next_work_seq();
        if self
            .cmd_tx
            .try_push(MtvuCmd::PushVif1Tte { lo, hi, work_seq })
            .is_ok()
        {
            self.shared.wake_worker.wake_if_parked();
        }
    }

    #[inline(always)]
    pub(crate) fn is_worker_blocked_on_gif_ring(&self) -> bool {
        self.shared
            .worker_blocked_on_gif_ring
            .load(Ordering::Acquire)
    }

    pub(crate) fn make_no_progress_error(
        &mut self,
        phase: MtvuWaitPhase,
        no_progress_rounds: u32,
    ) -> MtvuNoProgressError {
        MtvuNoProgressError {
            phase,
            no_progress_rounds,
            gif_ring_non_empty: !self.gif_rx.is_empty(),
            cmd_ring_free: self.cmd_tx.free_slots(),
            gif_flags: self.shared.gif_thread1_flags.load(Ordering::Acquire),
            worker_alive: self.is_worker_alive(),
            worker_blocked_on_gif_ring: self
                .shared
                .worker_blocked_on_gif_ring
                .load(Ordering::Acquire),
        }
    }

    /// Discard all currently queued `MtvuGifRing` events and wake Thread 2 if any were popped.
    /// Used strictly when `GIF_CTRL.RST = 1` resets a paused/stalled `GIF` so pre-reset packets
    /// drain cleanly without leaking to `GS`.
    pub(crate) fn discard_gif_events(&mut self) -> bool {
        let mut popped = 0u32;
        while self.gif_rx.try_pop().is_some() {
            popped += 1;
        }
        self.in_path1_burst = false;
        self.in_path2_burst = false;
        if popped > 0 {
            self.shared.wake_worker.wake_if_parked();
            true
        } else {
            false
        }
    }

    /// Push a command into `MtvuCmdRing`, pumping `drain_gif` on any backpressure so circular wait
    /// with `MtvuGifRing` is impossible, and returning a diagnostic [`MtvuNoProgressError`] if the
    /// pump/wait loop exhausts its no-progress budget instead of spinning indefinitely.
    pub(crate) fn push_cmd_with_drain(
        &mut self,
        cmd: MtvuCmd,
        _wake_burst: bool,
        mut pump_gif: impl FnMut(&mut Self) -> bool,
    ) -> Result<(), MtvuNoProgressError> {
        if !matches!(
            cmd,
            MtvuCmd::Sync { .. } | MtvuCmd::RestoreState { .. } | MtvuCmd::Shutdown
        ) {
            self.idle_at_last_sync = false;
        }
        let mut pending = cmd;
        let mut spins = 0u32;
        let mut no_progress_rounds = 0u32;
        loop {
            match self.cmd_tx.try_push(pending) {
                Ok(_was_empty_hint) => {
                    // Exact Dekker Producer -> Consumer wakeup after `head.store(Release)`.
                    self.shared.wake_worker.wake_if_parked();
                    return Ok(());
                }
                Err(PushError::Full(item)) => {
                    pending = item;
                    self.shared.wake_worker.wake_if_parked();
                    let pumped = pump_gif(self);
                    if !self.is_worker_alive() {
                        let err =
                            self.make_no_progress_error(MtvuWaitPhase::PushCmd, no_progress_rounds);
                        self.last_error = Some(err);
                        return Err(err);
                    }
                    if pumped {
                        spins = 0;
                        no_progress_rounds = 0;
                        continue;
                    }
                    if spins < self.producer_spin_iters {
                        spins += 1;
                        core::hint::spin_loop();
                    } else if !self.gif_rx.is_empty() {
                        no_progress_rounds = no_progress_rounds.saturating_add(1);
                        let worker_stalled = self.is_worker_blocked_on_gif_ring();
                        if !worker_stalled {
                            self.shared.wake_worker.wake_if_parked();
                        }
                        if (worker_stalled && no_progress_rounds >= MAX_BLOCKED_NO_PROGRESS_ROUNDS)
                            || no_progress_rounds >= MAX_UNBLOCKED_NO_PROGRESS_ROUNDS
                        {
                            let mut err = self
                                .make_no_progress_error(MtvuWaitPhase::PushCmd, no_progress_rounds);
                            err.worker_blocked_on_gif_ring |= worker_stalled;
                            self.last_error = Some(err);
                            tracing::error!(
                                %err,
                                "MTVU push_cmd_with_drain hit no-progress limit"
                            );
                            return Err(err);
                        }
                        thread::yield_now();
                        spins = 0;
                    } else {
                        let shared = Arc::clone(&self.shared);
                        let cmd_tx = &self.cmd_tx;
                        let gif_rx = &mut self.gif_rx;
                        shared.wake_main.park_if_still_idle(|| {
                            shared.worker_alive.load(Ordering::Acquire)
                                && !cmd_tx.is_disconnected()
                                && cmd_tx.free_slots() == 0
                                && gif_rx.is_empty()
                        });
                        no_progress_rounds = no_progress_rounds.saturating_add(1);
                        if no_progress_rounds >= MAX_PARK_NO_PROGRESS_ROUNDS {
                            let err = self
                                .make_no_progress_error(MtvuWaitPhase::PushCmd, no_progress_rounds);
                            self.last_error = Some(err);
                            tracing::error!(
                                %err,
                                "MTVU push_cmd_with_drain hit park no-progress limit"
                            );
                            return Err(err);
                        }
                        spins = 0;
                    }
                }
                Err(PushError::Disconnected(_)) => {
                    let err =
                        self.make_no_progress_error(MtvuWaitPhase::PushCmd, no_progress_rounds);
                    self.last_error = Some(err);
                    return Err(err);
                }
            }
        }
    }

    /// Enqueue a 128-bit `VIF1_FIFO` write asynchronously.
    pub(crate) fn push_vif1_qwc(
        &mut self,
        qwc: Reg128,
        pump_gif: impl FnMut(&mut Self) -> bool,
    ) -> Result<(), MtvuNoProgressError> {
        let work_seq = self.next_work_seq();
        self.push_cmd_with_drain(MtvuCmd::PushVif1Qwc { qwc, work_seq }, false, pump_gif)
    }

    /// Enqueue a 32-bit `VIF1_FIFO` write asynchronously.
    pub(crate) fn push_vif1_word(
        &mut self,
        word: u32,
        pump_gif: impl FnMut(&mut Self) -> bool,
    ) -> Result<(), MtvuNoProgressError> {
        let work_seq = self.next_work_seq();
        self.push_cmd_with_drain(MtvuCmd::PushVif1Word { word, work_seq }, false, pump_gif)
    }

    /// Enqueue a `VIF1` register write (`ERR`/`MARK`/`FBRST.STC`) asynchronously in stream order.
    pub(crate) fn push_vif1_reg(
        &mut self,
        paddr: u32,
        val: u32,
        wake_burst: bool,
        pump_gif: impl FnMut(&mut Self) -> bool,
    ) -> Result<(), MtvuNoProgressError> {
        let work_seq = self.next_work_seq();
        self.push_cmd_with_drain(
            MtvuCmd::WriteVif1Reg {
                paddr,
                val,
                work_seq,
            },
            wake_burst,
            pump_gif,
        )
    }

    /// Enqueue an EE direct write to `VU1` Micro/Data Memory (`offset` in `0..0x8000`) asynchronously.
    pub(crate) fn push_vu1_mem_write(
        &mut self,
        offset: u16,
        len: u8,
        data: Reg128,
        pump_gif: impl FnMut(&mut Self) -> bool,
    ) -> Result<(), MtvuNoProgressError> {
        let work_seq = self.next_work_seq();
        self.push_cmd_with_drain(
            MtvuCmd::WriteVu1Mem {
                offset,
                len,
                data,
                work_seq,
            },
            false,
            pump_gif,
        )
    }

    /// Enqueue `CTC2 $31` (`CMSAR1`) `VU1` start asynchronously and wake Thread 2 immediately.
    pub(crate) fn push_start_vu1_cmsar1(
        &mut self,
        tpc: u16,
        pump_gif: impl FnMut(&mut Self) -> bool,
    ) -> Result<(), MtvuNoProgressError> {
        let work_seq = self.next_work_seq();
        self.push_cmd_with_drain(MtvuCmd::StartVu1Cmsar1 { tpc, work_seq }, true, pump_gif)
    }

    /// Enqueue `CTC2 $28` (`VU1` force-break/reset) and wake Thread 2 immediately.
    pub(crate) fn push_vu1_fbrst(
        &mut self,
        val: u16,
        pump_gif: impl FnMut(&mut Self) -> bool,
    ) -> Result<(), MtvuNoProgressError> {
        let work_seq = self.next_work_seq();
        self.push_cmd_with_drain(MtvuCmd::Vu1Fbrst { val, work_seq }, true, pump_gif)
    }

    /// Drain ready events from `MtvuGifRing` into `gif` while enforcing the **Packet-Boundary
    /// Barrier** (`PATH1` <-> `PATH2` <-> `MSKPATH3` strict causal ordering).
    pub(crate) fn drain_gif_events_into(&mut self, gif: &mut GifUnit) -> GifDrainOutcome {
        let mut pushed_to_gif = false;
        let mut blocked = false;
        let mut popped_count = 0u32;

        while let Some(&ev) = self.gif_rx.peek() {
            match ev {
                MtvuGifEvent::Path1Start => {
                    if gif.is_path2_busy() || self.in_path2_burst {
                        blocked = true;
                        break;
                    }
                    let _ = self.gif_rx.try_pop();
                    self.in_path1_burst = true;
                    popped_count += 1;
                }
                MtvuGifEvent::Path1Qwc(qwc) => {
                    if !gif.can_accept_path1_qwc() {
                        blocked = true;
                        break;
                    }
                    let _ = self.gif_rx.try_pop();
                    let _ = gif.push_path1_qwc(qwc);
                    pushed_to_gif = true;
                    popped_count += 1;
                }
                MtvuGifEvent::Path1End { aborted } => {
                    let _ = self.gif_rx.try_pop();
                    if aborted {
                        gif.abort_truncated_path1_queue();
                    }
                    self.in_path1_burst = false;
                    popped_count += 1;
                }
                MtvuGifEvent::Path2Begin {
                    declared_qwc,
                    is_hl,
                } => {
                    if gif.is_path1_busy() || self.in_path1_burst {
                        blocked = true;
                        break;
                    }
                    let _ = self.gif_rx.try_pop();
                    gif.begin_vif1_direct(declared_qwc, is_hl);
                    self.in_path2_burst = true;
                    pushed_to_gif = true;
                    popped_count += 1;
                }
                MtvuGifEvent::Path2Qwc(qwc) => {
                    if !gif.can_accept_path2_qwc() {
                        blocked = true;
                        break;
                    }
                    let _ = self.gif_rx.try_pop();
                    gif.push_vif1_direct_qwc(qwc);
                    pushed_to_gif = true;
                    popped_count += 1;
                }
                MtvuGifEvent::Path2End => {
                    let _ = self.gif_rx.try_pop();
                    gif.finish_vif1_direct();
                    self.in_path2_burst = false;
                    popped_count += 1;
                }
                MtvuGifEvent::SetMskPath3(masked) => {
                    if gif.is_path1_or_path2_busy() || self.in_path1_burst || self.in_path2_burst {
                        blocked = true;
                        break;
                    }
                    let _ = self.gif_rx.try_pop();
                    gif.m3p_vif1 = masked;
                    pushed_to_gif = true;
                    popped_count += 1;
                }
            }
        }

        if popped_count > 0 {
            // Wake Thread 2 in case it was parked waiting on `MtvuGifRing` free slots.
            self.shared.wake_worker.wake_if_parked();
        }
        GifDrainOutcome {
            popped_any: popped_count > 0,
            pushed_to_gif,
            blocked,
        }
    }

    /// Execute a hard lock-free synchronization barrier with Thread 2, continuously pumping
    /// `MtvuGifRing` via `pump_gif` while waiting (breaking circular wait), and invoke `apply`
    /// with the returned [`MtvuSnapshot`] before recycling the buffer for future syncs.
    pub(crate) fn sync_and_apply(
        &mut self,
        reason: MtvuSyncReason,
        mut pump_gif: impl FnMut(&mut Self) -> bool,
        apply: impl FnOnce(&MtvuSnapshot),
    ) -> Result<(), MtvuNoProgressError> {
        if !self.is_worker_alive() {
            let _ = pump_gif(self);
            return Ok(());
        }

        let start = Instant::now();
        self.stats.sync_total = self.stats.sync_total.saturating_add(1);
        match reason {
            MtvuSyncReason::Vu1MemRead => {
                self.stats.sync_vu1_mem_read = self.stats.sync_vu1_mem_read.saturating_add(1);
            }
            MtvuSyncReason::Vif1RegRead => {
                self.stats.sync_vif1_reg_read = self.stats.sync_vif1_reg_read.saturating_add(1);
            }
            MtvuSyncReason::Cfc2VpuStat => {
                self.stats.sync_cfc2_vpu_stat = self.stats.sync_cfc2_vpu_stat.saturating_add(1);
            }
            MtvuSyncReason::D1Readback => {
                self.stats.sync_d1_readback = self.stats.sync_d1_readback.saturating_add(1);
            }
            MtvuSyncReason::GifPath3OrReg => {
                self.stats.sync_gif_path3_or_reg =
                    self.stats.sync_gif_path3_or_reg.saturating_add(1);
            }
            MtvuSyncReason::GsPrivileged => {
                self.stats.sync_gs_privileged = self.stats.sync_gs_privileged.saturating_add(1);
            }
            MtvuSyncReason::Vif1Control => {
                self.stats.sync_vif1_ctrl = self.stats.sync_vif1_ctrl.saturating_add(1);
            }
            MtvuSyncReason::VBlank => {
                self.stats.sync_vblank = self.stats.sync_vblank.saturating_add(1);
            }
            MtvuSyncReason::Explicit => {
                self.stats.sync_explicit = self.stats.sync_explicit.saturating_add(1);
            }
        }

        let seq = self.next_sync_seq;
        self.next_sync_seq = self.next_sync_seq.wrapping_add(1);
        let buf = self
            .recycle_snapshot
            .take()
            .unwrap_or_else(MtvuSnapshot::new_zeroed);

        if let Err(err) = self.push_cmd_with_drain(MtvuCmd::Sync { seq, buf }, true, &mut pump_gif)
        {
            let _ = pump_gif(self);
            return Err(err);
        }

        let mut spins = 0u32;
        let mut no_progress_rounds = 0u32;
        loop {
            let pumped = pump_gif(self);
            if let Some(ack) = self.ack_rx.try_pop() {
                match ack {
                    MtvuAck::SyncDone { seq: ack_seq, snap } => {
                        if ack_seq == seq {
                            self.stats.xgkicks_sent = snap.xgkicks_sent;
                            self.stats.path1_qwc_sent = snap.path1_qwc_sent;
                            self.stats.path2_packets_sent = snap.path2_packets_sent;
                            self.stats.vu1_cycles_run = snap.vu1_cycles_run;
                            self.stats.vu1_kick_cap_hits = snap.vu1_kick_cap_hits;
                            self.stats.vu1_telemetry = snap.vu1_telemetry;
                            let worker_idle = !snap.vu1.running
                                && snap.vif1.is_idle()
                                && !snap.vif1.is_waiting_on_gif()
                                && snap.staged_words_empty
                                && !snap.path1_active;
                            self.last_sync_path1_active = snap.path1_active;
                            apply(&snap);
                            self.last_synced_work_seq = self.submitted_work_seq;
                            self.idle_at_last_sync = worker_idle;
                            self.recycle_snapshot = Some(snap);
                            break;
                        }
                        self.recycle_snapshot = Some(snap);
                        spins = 0;
                        no_progress_rounds = 0;
                        continue;
                    }
                    MtvuAck::RestoreStateAck { seq: ack_seq, buf } => {
                        debug_assert!(
                            false,
                            "MTVU protocol mismatch: expected SyncDone({seq}), got RestoreStateAck({ack_seq})"
                        );
                        self.recycle_snapshot = Some(buf);
                        spins = 0;
                        no_progress_rounds = 0;
                        continue;
                    }
                }
            }

            if !self.is_worker_alive() && self.ack_rx.is_empty() {
                break;
            }

            if pumped {
                spins = 0;
                no_progress_rounds = 0;
                continue;
            }

            if spins < self.producer_spin_iters.saturating_mul(2) {
                spins += 1;
                core::hint::spin_loop();
            } else if !self.gif_rx.is_empty() {
                no_progress_rounds = no_progress_rounds.saturating_add(1);
                let worker_stalled = self.is_worker_blocked_on_gif_ring();
                if !worker_stalled {
                    self.shared.wake_worker.wake_if_parked();
                }
                if (worker_stalled && no_progress_rounds >= MAX_BLOCKED_NO_PROGRESS_ROUNDS)
                    || no_progress_rounds >= MAX_UNBLOCKED_NO_PROGRESS_ROUNDS
                {
                    let mut err =
                        self.make_no_progress_error(MtvuWaitPhase::SyncAck, no_progress_rounds);
                    err.worker_blocked_on_gif_ring |= worker_stalled;
                    self.last_error = Some(err);
                    tracing::error!(%err, "MTVU sync_and_apply hit no-progress limit");
                    return Err(err);
                }
                thread::yield_now();
                spins = 0;
            } else {
                self.shared.wake_worker.wake_if_parked();
                let shared = Arc::clone(&self.shared);
                let cmd_tx = &self.cmd_tx;
                let ack_rx = &mut self.ack_rx;
                let gif_rx = &mut self.gif_rx;
                shared.wake_main.park_if_still_idle(|| {
                    shared.worker_alive.load(Ordering::Acquire)
                        && !cmd_tx.is_disconnected()
                        && ack_rx.is_empty()
                        && gif_rx.is_empty()
                });
                no_progress_rounds = no_progress_rounds.saturating_add(1);
                if no_progress_rounds >= MAX_PARK_NO_PROGRESS_ROUNDS {
                    let err =
                        self.make_no_progress_error(MtvuWaitPhase::SyncAck, no_progress_rounds);
                    self.last_error = Some(err);
                    tracing::error!(%err, "MTVU sync_and_apply hit park no-progress limit");
                    return Err(err);
                }
                spins = 0;
            }
        }

        let _ = pump_gif(self);
        let elapsed_ns = start.elapsed().as_nanos().min(u128::from(u64::MAX)) as u64;
        self.stats.sync_wait_ns = self.stats.sync_wait_ns.saturating_add(elapsed_ns);
        Ok(())
    }

    /// Return `true` if the most recent `Sync` snapshot reported an unclosed `PATH1` kick on Thread 2.
    #[inline(always)]
    pub(crate) const fn last_sync_path1_active(&self) -> bool {
        self.last_sync_path1_active
    }

    /// Account for `ee_cycles` elapsed while `MTVU` is attached (and while inside the `D2` fence).
    #[inline(always)]
    pub(crate) fn record_ee_cycles(&mut self, ee_cycles: u64, fenced: bool) {
        self.stats.total_ee_cycles = self.stats.total_ee_cycles.saturating_add(ee_cycles);
        if fenced {
            self.stats.d2_fenced_cycles = self.stats.d2_fenced_cycles.saturating_add(ee_cycles);
        }
    }

    /// Hand quiescent Thread-1 `VIF1`/`VU1`/memory state back to Thread 2 when exiting the
    /// scheduler-paced `D2`/`PATH3` fence, waiting strictly for [`MtvuAck::RestoreStateAck`].
    pub(crate) fn restore_state_and_ack(
        &mut self,
        fill: impl FnOnce(&mut MtvuSnapshot),
    ) -> Result<(), MtvuNoProgressError> {
        if !self.is_worker_alive() {
            return Ok(());
        }

        let start = Instant::now();
        let seq = self.next_sync_seq;
        self.next_sync_seq = self.next_sync_seq.wrapping_add(1);
        let mut buf = self
            .recycle_snapshot
            .take()
            .unwrap_or_else(MtvuSnapshot::new_zeroed);
        fill(&mut buf);

        self.push_cmd_with_drain(MtvuCmd::RestoreState { seq, buf }, true, |_| false)?;

        let mut spins = 0u32;
        let mut no_progress_rounds = 0u32;
        loop {
            if let Some(ack) = self.ack_rx.try_pop() {
                match ack {
                    MtvuAck::RestoreStateAck { seq: ack_seq, buf } => {
                        self.recycle_snapshot = Some(buf);
                        if ack_seq == seq {
                            self.last_synced_work_seq = self.submitted_work_seq;
                            self.idle_at_last_sync = true;
                            self.last_sync_path1_active = false;
                            self.stats.d2_fence_exits = self.stats.d2_fence_exits.saturating_add(1);
                            break;
                        }
                        spins = 0;
                        no_progress_rounds = 0;
                        continue;
                    }
                    MtvuAck::SyncDone { seq: ack_seq, snap } => {
                        debug_assert!(
                            false,
                            "MTVU protocol mismatch: expected RestoreStateAck({seq}), got SyncDone({ack_seq})"
                        );
                        self.recycle_snapshot = Some(snap);
                        spins = 0;
                        no_progress_rounds = 0;
                        continue;
                    }
                }
            }

            if !self.is_worker_alive() && self.ack_rx.is_empty() {
                break;
            }

            if spins < self.producer_spin_iters.saturating_mul(2) {
                spins += 1;
                core::hint::spin_loop();
            } else {
                self.shared.wake_worker.wake_if_parked();
                let shared = Arc::clone(&self.shared);
                let cmd_tx = &self.cmd_tx;
                let ack_rx = &mut self.ack_rx;
                shared.wake_main.park_if_still_idle(|| {
                    shared.worker_alive.load(Ordering::Acquire)
                        && !cmd_tx.is_disconnected()
                        && ack_rx.is_empty()
                });
                no_progress_rounds = no_progress_rounds.saturating_add(1);
                if no_progress_rounds >= MAX_PARK_NO_PROGRESS_ROUNDS {
                    let err =
                        self.make_no_progress_error(MtvuWaitPhase::RestoreAck, no_progress_rounds);
                    self.last_error = Some(err);
                    tracing::error!(%err, "MTVU restore_state_and_ack hit park no-progress limit");
                    return Err(err);
                }
                spins = 0;
            }
        }

        let elapsed_ns = start.elapsed().as_nanos().min(u128::from(u64::MAX)) as u64;
        self.stats.sync_wait_ns = self.stats.sync_wait_ns.saturating_add(elapsed_ns);
        self.stats.d2_fence_exit_ns = self.stats.d2_fence_exit_ns.saturating_add(elapsed_ns);
        Ok(())
    }
}

impl Drop for MtvuHandle {
    fn drop(&mut self) {
        // Signal immediate shutdown with `Release` BEFORE waking Thread 2 so even an abrupt
        // `Drop` while BOTH `MtvuCmdRing` and `MtvuGifRing` are saturated can never deadlock
        // inside `join()` (clean `Bus::detach_mtvu` always runs `sync_mtvu_reason` before drop).
        self.shared
            .shutdown_requested
            .store(true, Ordering::Release);
        let _ = self.cmd_tx.try_push(MtvuCmd::Shutdown);
        while self.gif_rx.try_pop().is_some() {}
        self.shared.wake_worker.wake_unconditional();
        if let Some(handle) = self.join_handle.take() {
            let _ = handle.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bus::dmac::chcr_bits;
    use crate::bus::{Bus, IntcFlags};
    use crate::vu::{VuInterpreterRunner, VuMicroIo, VuMicroStepOutcome};
    use ps2_gs::{gs_reg, PixelFormat};

    const VU_UPPER_NOP: u32 = 0x0000_02FF;
    const VU_UPPER_NOP_E: u32 = 0x4000_02FF;
    const VU_LOWER_NOP: u32 = 0x8000_033C;

    fn vu_iaddiu(it: u32, is: u32, imm15: u16) -> u32 {
        (0x08 << 25)
            | ((u32::from(imm15 >> 11) & 0xF) << 21)
            | ((it & 0xF) << 16)
            | ((is & 0xF) << 11)
            | (u32::from(imm15) & 0x7FF)
    }

    fn vu_isubiu(it: u32, is: u32, imm15: u16) -> u32 {
        (0x09 << 25)
            | ((u32::from(imm15 >> 11) & 0xF) << 21)
            | ((it & 0xF) << 16)
            | ((is & 0xF) << 11)
            | (u32::from(imm15) & 0x7FF)
    }

    fn vu_ibne(it: u32, is: u32, rel_off: i16) -> u32 {
        (0x29 << 25) | ((it & 0xF) << 16) | ((is & 0xF) << 11) | ((rel_off as u32) & 0x7FF)
    }

    fn vu_xgkick(is: u32) -> u32 {
        0x8000_06FC | ((is & 0xF) << 11)
    }

    fn vu_lq(ft: u32, imm11: i16, is: u32) -> u32 {
        (0xF << 21) | ((ft & 0x1F) << 16) | ((is & 0xF) << 11) | ((imm11 as u32) & 0x7FF)
    }

    fn vu_sq(fs: u32, imm11: i16, it: u32) -> u32 {
        (0x01 << 25)
            | (0xF << 21)
            | ((it & 0xF) << 16)
            | ((fs & 0x1F) << 11)
            | ((imm11 as u32) & 0x7FF)
    }

    fn vu_add_xyzw(fd: u32, fs: u32, ft: u32) -> u32 {
        (0xF << 21) | ((ft & 0x1F) << 16) | ((fs & 0x1F) << 11) | ((fd & 0x1F) << 6) | 0x28
    }

    fn make_giftag_ad(nloop: u16, eop: bool) -> Reg128 {
        let lo = u64::from(nloop & 0x7FFF) | (u64::from(eop) << 15) | (1u64 << 60); // NREG=1, FLG=PACKED
        let hi = 0xEu64; // REG0 = A+D
        Reg128::from_u64_pair(lo, hi)
    }

    fn ad_reg(reg: u8, val: u64) -> Reg128 {
        Reg128::from_u64_pair(val, u64::from(reg))
    }

    fn write_ram_words(bus: &mut Bus, addr: u32, words: &[u32]) {
        for (i, &w) in words.iter().enumerate() {
            bus.write32(addr + (i as u32) * 4, w);
        }
    }

    fn push_qwc_words(out: &mut Vec<u32>, qwc: Reg128) {
        for &w in qwc.u32_lanes() {
            out.push(w);
        }
    }

    fn push_sprite_packet(
        out: &mut Vec<u32>,
        x0: u16,
        y0: u16,
        x1: u16,
        y1: u16,
        rgba: u32,
        include_setup: bool,
    ) {
        let nloop = if include_setup { 8u16 } else { 4u16 };
        push_qwc_words(out, make_giftag_ad(nloop, true));
        if include_setup {
            // FRAME_1: FBP=0, FBW=1 (64px), PSM=PSMCT32 (0)
            push_qwc_words(out, ad_reg(gs_reg::FRAME_1, 1u64 << 16));
            // SCISSOR_1: 0..63 x 0..63
            push_qwc_words(
                out,
                ad_reg(gs_reg::SCISSOR_1, (63u64 << 16) | (63u64 << 48)),
            );
            // XYOFFSET_1: (0, 0)
            push_qwc_words(out, ad_reg(gs_reg::XYOFFSET_1, 0));
            // TEST_1: disable depth/alpha test
            push_qwc_words(out, ad_reg(gs_reg::TEST_1, 0));
        }
        // PRIM = SPRITE (6)
        push_qwc_words(out, ad_reg(gs_reg::PRIM, 6));
        // RGBAQ
        let r = u64::from(rgba & 0xFF);
        let g = u64::from((rgba >> 8) & 0xFF);
        let b = u64::from((rgba >> 16) & 0xFF);
        let a = u64::from((rgba >> 24) & 0xFF);
        push_qwc_words(
            out,
            ad_reg(gs_reg::RGBAQ, r | (g << 8) | (b << 16) | (a << 24)),
        );
        // XYZ2 top-left (12.4 fixed point)
        let xyz0 = (u64::from(x0) << 4) | ((u64::from(y0) << 4) << 16);
        let xyz1 = (u64::from(x1) << 4) | ((u64::from(y1) << 4) << 16);
        push_qwc_words(out, ad_reg(gs_reg::XYZ2, xyz0));
        push_qwc_words(out, ad_reg(gs_reg::XYZ2, xyz1));
    }

    fn kick_d1_normal(bus: &mut Bus, addr: u32, qwc: u32) {
        bus.write32(0x1000_E000, 1); // D_CTRL.DMAE = 1
        bus.write32(0x1000_9010, addr); // D1_MADR
        bus.write32(0x1000_9020, qwc); // D1_QWC
        bus.write32(0x1000_9000, chcr_bits::DIR | chcr_bits::STR); // Normal EE -> VIF1
    }

    fn run_3d_pipeline_scenario(enable_mtvu: bool) -> (Vec<u32>, u64, Option<MtvuStats>) {
        let mut bus = Bus::new();
        if enable_mtvu {
            bus.attach_mtvu(|| VuInterpreterRunner)
                .expect("MTVU worker should spawn");
        }

        // Build a D1 VIF1 stream:
        // 1. MPG at addr 0 (3 LIW instructions):
        //    PC 0: IADDIU vi01, vi00, 0   | NOP
        //    PC 1: XGKICK vi01            | NOP (E-bit)
        //    PC 2: NOP                    | NOP (E-bit delay slot)
        // 2. UNPACK V4-32 at VU1 Data QWC 0 (9 QWCs = sprite GIFtag + 8 A+D setup/draw regs)
        // 3. MSCAL 0
        // 4. FLUSHA (pad to 16-byte QWC)
        let mut words = vec![
            (0x4A << 24) | (3 << 16), // MPG num=3, addr=0
            vu_iaddiu(1, 0, 0),
            VU_UPPER_NOP,
            vu_xgkick(1),
            VU_UPPER_NOP_E,
            VU_LOWER_NOP,
            VU_UPPER_NOP,
        ];

        let mut sprite_words = Vec::new();
        push_sprite_packet(&mut sprite_words, 2, 2, 10, 10, 0xFF33_66CC, true);
        let sprite_qwc = (sprite_words.len() / 4) as u32;
        assert_eq!(sprite_qwc, 9);
        // STCYCL CL=1, WL=1
        words.push((0x01 << 24) | 0x0101);
        // UNPACK V4-32 (0x6C), num=9, addr=0
        words.push((0x6C << 24) | (sprite_qwc << 16));
        words.extend_from_slice(&sprite_words);
        // MSCAL 0
        words.push(0x14 << 24);
        // Pad to QWC boundary
        while !words.len().is_multiple_of(4) {
            words.push(0);
        }

        let d1_addr = 0x0010_0000;
        write_ram_words(&mut bus, d1_addr, &words);
        kick_d1_normal(&mut bus, d1_addr, (words.len() / 4) as u32);

        for _ in 0..400 {
            bus.step_timers(16);
        }

        // Now perform a real hardware Local->Host VRAM readback (4x4 pixels at (2,2)) via
        // GS_BUSDIR = 1 + VIF1_STAT.FDR = 1 + D1 DIR = 0 into EE RAM at 0x0011_0000!
        // First issue BITBLTBUF + TRXPOS + TRXREG + TRXDIR=1 via VIF1 DIRECT!
        let mut readback_setup = Vec::new();
        let mut rb_gif = Vec::new();
        push_qwc_words(&mut rb_gif, make_giftag_ad(4, true));
        // BITBLTBUF: sbp=0, sbw=1, spsm=PSMCT32
        push_qwc_words(&mut rb_gif, ad_reg(gs_reg::BITBLTBUF, 1u64 << 16));
        // TRXPOS: ssax=2, ssay=2
        push_qwc_words(&mut rb_gif, ad_reg(gs_reg::TRXPOS, 2u64 | (2u64 << 16)));
        // TRXREG: rrw=4, rrh=4 (16 pixels = 4 QWCs)
        push_qwc_words(&mut rb_gif, ad_reg(gs_reg::TRXREG, 4u64 | (4u64 << 32)));
        // TRXDIR = 1 (Local -> Host)
        push_qwc_words(&mut rb_gif, ad_reg(gs_reg::TRXDIR, 1));
        readback_setup.push(0); // NOP
        readback_setup.push(0); // NOP
        readback_setup.push(0); // NOP
        readback_setup.push((0x50 << 24) | ((rb_gif.len() / 4) as u32)); // DIRECT
        readback_setup.extend_from_slice(&rb_gif);

        let rb_cmd_addr = 0x0010_4000;
        write_ram_words(&mut bus, rb_cmd_addr, &readback_setup);
        kick_d1_normal(&mut bus, rb_cmd_addr, (readback_setup.len() / 4) as u32);
        for _ in 0..200 {
            bus.step_timers(16);
        }

        // Switch GS_BUSDIR = 1, VIF1_STAT.FDR = 1, kick D1 DIR = 0 (4 QWCs -> 0x0011_0000).
        bus.write64(0x1200_1040, 1); // GS_BUSDIR = 1
        bus.write32(0x1000_3C00, 1 << 23); // VIF1_STAT.FDR = 1
        let rb_dst = 0x0011_0000;
        bus.write32(0x1000_9010, rb_dst);
        bus.write32(0x1000_9020, 4);
        bus.write32(0x1000_9000, chcr_bits::STR); // DIR = 0 (GS -> EE)
        for _ in 0..100 {
            bus.step_timers(16);
        }

        let stats = bus.detach_mtvu();
        let mut pixels = Vec::with_capacity(16);
        for i in 0..16u32 {
            pixels.push(bus.read32(rb_dst + i * 4));
        }
        (pixels, bus.gs.internal_write_count, stats)
    }

    #[test]
    fn mtvu_3d_pipeline_matches_synchronous_pixel_for_pixel() {
        let (sync_px, sync_writes, _) = run_3d_pipeline_scenario(false);
        let (mtvu_px, mtvu_writes, stats) = run_3d_pipeline_scenario(true);

        assert_eq!(sync_px.len(), 16);
        assert!(sync_px.iter().all(|&p| p == 0xFF33_66CC));
        assert_eq!(mtvu_px, sync_px);
        assert_eq!(mtvu_writes, sync_writes);
        let st = stats.expect("MTVU stats should be returned");
        assert_eq!(st.xgkicks_sent, 1);
        assert_eq!(st.path2_packets_sent, 1);
        assert!(st.sync_d1_readback >= 1);
    }

    fn run_path1_path2_interleave_scenario(enable_mtvu: bool) -> Vec<u32> {
        let mut bus = Bus::new();
        if enable_mtvu {
            bus.attach_mtvu(|| VuInterpreterRunner)
                .expect("MTVU worker should spawn");
        }

        // Upload two VU1 microprograms via MPG:
        // - PC 0..=2: XGKICK from QWC 0 (green 8x8 at 4..12)
        // - PC 4..=6: XGKICK from QWC 16 (white 2x2 at 7..9)
        let mut words = vec![
            (0x4A << 24) | (7 << 16), // MPG num=7, addr=0
            // PC 0
            vu_iaddiu(1, 0, 0),
            VU_UPPER_NOP,
            // PC 1
            vu_xgkick(1),
            VU_UPPER_NOP_E,
            // PC 2 (delay slot)
            VU_LOWER_NOP,
            VU_UPPER_NOP,
            // PC 3 (padding)
            VU_LOWER_NOP,
            VU_UPPER_NOP,
            // PC 4
            vu_iaddiu(1, 0, 16),
            VU_UPPER_NOP,
            // PC 5
            vu_xgkick(1),
            VU_UPPER_NOP_E,
            // PC 6 (delay slot)
            VU_LOWER_NOP,
            VU_UPPER_NOP,
        ];

        let mut green_vu = Vec::new();
        push_sprite_packet(&mut green_vu, 4, 4, 12, 12, 0xFF00_FF00, false);
        let mut white_vu = Vec::new();
        push_sprite_packet(&mut white_vu, 7, 7, 9, 9, 0xFFFF_FFFF, false);
        words.push((0x01 << 24) | 0x0101); // STCYCL 1,1
        words.push((0x6C << 24) | (((green_vu.len() / 4) as u32) << 16)); // UNPACK addr=0
        words.extend_from_slice(&green_vu);
        words.push((0x6C << 24) | (((white_vu.len() / 4) as u32) << 16) | 16); // UNPACK addr=16
        words.extend_from_slice(&white_vu);

        // Interleave in ONE single D1 stream:
        // 1. PATH2 DIRECT: setup + 16x16 RED (0..16)
        let mut red_direct = Vec::new();
        push_sprite_packet(&mut red_direct, 0, 0, 16, 16, 0xFF00_00FF, true);
        while words.len() % 4 != 3 {
            words.push(0);
        }
        words.push((0x50 << 24) | ((red_direct.len() / 4) as u32));
        words.extend_from_slice(&red_direct);

        // 2. PATH1 MSCAL 0 (green 4..12) + FLUSH (0x11)
        words.push(0x14 << 24);
        words.push(0x11 << 24);

        // 3. PATH2 DIRECT: 4x4 BLUE (6..10)
        let mut blue_direct = Vec::new();
        push_sprite_packet(&mut blue_direct, 6, 6, 10, 10, 0xFFFF_0000, false);
        while words.len() % 4 != 3 {
            words.push(0);
        }
        words.push((0x50 << 24) | ((blue_direct.len() / 4) as u32));
        words.extend_from_slice(&blue_direct);

        // 4. PATH1 MSCAL 4 (white 7..9)
        words.push((0x14 << 24) | 4);
        while !words.len().is_multiple_of(4) {
            words.push(0);
        }

        let addr = 0x0012_0000;
        write_ram_words(&mut bus, addr, &words);
        kick_d1_normal(&mut bus, addr, (words.len() / 4) as u32);
        for _ in 0..800 {
            bus.step_timers(16);
        }
        bus.sync_mtvu();
        let _ = bus.detach_mtvu();

        let mut img = Vec::with_capacity(16 * 16);
        for y in 0..16u32 {
            for x in 0..16u32 {
                img.push(
                    bus.gs
                        .core
                        .vram
                        .read_pixel_raw(PixelFormat::Psmct32, 0, 1, x, y),
                );
            }
        }
        img
    }

    #[test]
    fn mtvu_packet_boundary_barrier_preserves_path1_path2_causal_order() {
        let sync_img = run_path1_path2_interleave_scenario(false);
        let mtvu_img = run_path1_path2_interleave_scenario(true);
        assert_eq!(mtvu_img, sync_img);
        // Spot-check all 4 concentric layers: Red (0,0), Green (4,4), Blue (6,6), White (7,7).
        assert_eq!(mtvu_img[0], 0xFF00_00FF);
        assert_eq!(mtvu_img[4 * 16 + 4], 0xFF00_FF00);
        assert_eq!(mtvu_img[6 * 16 + 6], 0xFFFF_0000);
        assert_eq!(mtvu_img[7 * 16 + 7], 0xFFFF_FFFF);
    }

    #[test]
    fn mtvu_vif1_vis_stall_over_24_qwc_does_not_deadlock_and_resumes_on_stc() {
        let mut bus = Bus::new();
        bus.attach_mtvu(|| VuInterpreterRunner)
            .expect("MTVU worker should spawn");

        // Build a 32-QWC (>20 QWC) D1 transfer:
        // Word 0: STCYCL 1,1
        // Word 1: NOP with I-bit (0x8000_0000) -> triggers VIS stall + VIF1 IRQ!
        // Word 2: NOP
        // Word 3: UNPACK V4-32 num=31, addr=0
        // Words 4..128: 31 QWCs of distinct sentinel words!
        let mut words = Vec::with_capacity(32 * 4);
        words.push((0x01 << 24) | 0x0101);
        words.push(0x8000_0000);
        words.push(0);
        words.push((0x6C << 24) | (31 << 16));
        for i in 0..(31 * 4) {
            words.push(0xA500_0000 | (i as u32));
        }
        assert_eq!(words.len(), 32 * 4);

        let addr = 0x0013_0000;
        write_ram_words(&mut bus, addr, &words);
        kick_d1_normal(&mut bus, addr, 32);

        for _ in 0..300 {
            bus.step_timers(16);
        }

        // Reading VIF1_STAT triggers `sync_mtvu` while VIF1 is stalled in `VIS` with >20 QWCs
        // staged behind it — MUST NOT deadlock!
        let stat = bus.read32(0x1000_3C00);
        assert_ne!(
            stat & (1 << 11),
            0,
            "expected VIF1_STAT.VIS == 1, got 0x{stat:08X}"
        );
        assert_ne!(
            bus.read32(0x1000_F000) & IntcFlags::VIF1.bits(),
            0,
            "expected IntcFlags::VIF1 to be raised"
        );

        // Resume via VIF1_FBRST.STC (bit 3) and verify all 31 QWCs land cleanly in VU1 Data Mem.
        bus.write32(0x1000_3C10, 0x08);
        for _ in 0..200 {
            bus.step_timers(16);
        }
        for q in 0..31u32 {
            let got = bus.read128(0x1100_C000 + q * 16);
            let base = q * 4;
            let expected = Reg128::from_u32x4(
                0xA500_0000 | base,
                0xA500_0000 | (base + 1),
                0xA500_0000 | (base + 2),
                0xA500_0000 | (base + 3),
            );
            assert_eq!(got, expected, "mismatch at VU1 data QWC {q}");
        }
        let _ = bus.detach_mtvu();
    }

    #[test]
    fn mtvu_direct_vu1_mem_writes_and_cmsar1_kick_parity() {
        let run = |enable_mtvu: bool| -> (Reg128, Option<MtvuStats>) {
            let mut bus = Bus::new();
            if enable_mtvu {
                bus.attach_mtvu(|| VuInterpreterRunner)
                    .expect("MTVU worker should spawn");
            }
            // Write input vectors at VU1 Data QWC 0 and QWC 1 via EE `write128`:
            let v0 = Reg128::from_u32x4(
                1.5f32.to_bits(),
                2.25f32.to_bits(),
                3.0f32.to_bits(),
                4.5f32.to_bits(),
            );
            let v1 = Reg128::from_u32x4(
                10.0f32.to_bits(),
                20.0f32.to_bits(),
                30.0f32.to_bits(),
                40.0f32.to_bits(),
            );
            bus.write128(0x1100_C000, v0);
            bus.write128(0x1100_C010, v1);

            // Write 5-instruction VU1 microprogram via EE `write64` to 0x1100_8000:
            // PC 0: LQ vf01, 0(vi00) | NOP
            // PC 1: LQ vf02, 1(vi00) | NOP
            // PC 2: NOP              | ADD.xyzw vf03, vf01, vf02
            // PC 3: SQ vf03, 2(vi00) | NOP (E-bit)
            // PC 4: NOP              | NOP
            let prog: [(u32, u32); 5] = [
                (vu_lq(1, 0, 0), VU_UPPER_NOP),
                (vu_lq(2, 1, 0), VU_UPPER_NOP),
                (VU_LOWER_NOP, vu_add_xyzw(3, 1, 2)),
                (vu_sq(3, 2, 0), VU_UPPER_NOP_E),
                (VU_LOWER_NOP, VU_UPPER_NOP),
            ];
            for (i, &(lo, hi)) in prog.iter().enumerate() {
                bus.write64(
                    0x1100_8000 + (i as u32) * 8,
                    u64::from(lo) | (u64::from(hi) << 32),
                );
            }

            // Kick via CTC2 $31 (CMSAR1 = 0).
            bus.write_ctc2(31, 0);
            for _ in 0..64 {
                bus.step_timers(8);
            }
            // Poll CFC2 $29 (VPU-STAT) through the same hook COP2 uses.
            bus.sync_mtvu_for_cfc2(29);
            assert_eq!(bus.read_cfc2(29) & (1 << 8), 0);
            let out = bus.read128(0x1100_C020);
            let st = bus.detach_mtvu();
            (out, st)
        };

        let (sync_out, _) = run(false);
        let (mtvu_out, st) = run(true);
        assert_eq!(mtvu_out, sync_out);
        assert_eq!(
            mtvu_out,
            Reg128::from_u32x4(
                11.5f32.to_bits(),
                22.25f32.to_bits(),
                33.0f32.to_bits(),
                44.5f32.to_bits(),
            )
        );
        let stats = st.expect("stats");
        assert!(stats.sync_cfc2_vpu_stat >= 1);
        assert!(stats.sync_vu1_mem_read >= 1);
    }

    #[test]
    fn mtvu_xgkick_backpressure_and_sync_no_circular_wait() {
        let run = |enable_mtvu: bool| -> (u64, Option<MtvuStats>) {
            let mut bus = Bus::new();
            if enable_mtvu {
                bus.attach_mtvu(|| VuInterpreterRunner)
                    .expect("MTVU worker should spawn");
            }
            // Prepare a 10-QWC GIF packet at VU1 Data QWC 0 (GIFtag NLOOP=9, A+D FOGCOL writes).
            bus.write128(0x1100_C000, make_giftag_ad(9, true));
            for i in 0..9u32 {
                bus.write128(
                    0x1100_C000 + (i + 1) * 16,
                    ad_reg(gs_reg::FOGCOL, u64::from(0x0010_0000 + i)),
                );
            }
            // VU1 microprogram: loop 100 times calling XGKICK vi00 (QWC 0):
            // PC 0: IADDIU vi01, vi00, 100  | NOP
            // PC 1: XGKICK vi00             | NOP
            // PC 2: ISUBIU vi01, vi01, 1    | NOP
            // PC 3: IBNE vi01, vi00, -3     | NOP   (branch target = (3+1) - 3 = 1)
            // PC 4: NOP                     | NOP   (delay slot)
            // PC 5: NOP                     | NOP (E-bit)
            // PC 6: NOP                     | NOP
            let prog: [(u32, u32); 7] = [
                (vu_iaddiu(1, 0, 100), VU_UPPER_NOP),
                (vu_xgkick(0), VU_UPPER_NOP),
                (vu_isubiu(1, 1, 1), VU_UPPER_NOP),
                (vu_ibne(1, 0, -3), VU_UPPER_NOP),
                (VU_LOWER_NOP, VU_UPPER_NOP),
                (VU_LOWER_NOP, VU_UPPER_NOP_E),
                (VU_LOWER_NOP, VU_UPPER_NOP),
            ];
            for (i, &(lo, hi)) in prog.iter().enumerate() {
                bus.write64(
                    0x1100_8000 + (i as u32) * 8,
                    u64::from(lo) | (u64::from(hi) << 32),
                );
            }
            bus.write_ctc2(31, 0);
            if enable_mtvu {
                // Immediately sync while Thread 2 emits 1,000+ QWCs across MtvuGifRing.
                bus.sync_mtvu();
            } else {
                for _ in 0..3_000 {
                    bus.step_timers(16);
                }
            }
            let st = bus.detach_mtvu();
            (bus.gs.internal_write_count, st)
        };

        let (sync_writes, _) = run(false);
        let (mtvu_writes, st) = run(true);
        assert_eq!(sync_writes, 900);
        assert_eq!(mtvu_writes, 900);
        assert_eq!(st.expect("stats").xgkicks_sent, 100);
    }

    #[test]
    fn mtvu_worker_panic_disconnect_does_not_deadlock() {
        struct PanickingVuRunner;
        impl VuMicroRunner for PanickingVuRunner {
            fn run_vu_cycles(
                &mut self,
                _unit: VuUnit,
                _vu: &mut VuState,
                _code_mem: &[u8],
                _data_mem: &mut [u8],
                _code_epoch: u64,
                _io: VuMicroIo,
                _max_cycles: u32,
            ) -> (u32, VuMicroStepOutcome) {
                panic!("intentional MTVU worker panic for deadlock-freedom verification");
            }
        }

        let mut bus = Bus::new();
        bus.attach_mtvu(|| PanickingVuRunner)
            .expect("MTVU worker should spawn");
        // Kick VU1 so Thread 2 executes `PanickingVuRunner` and exits abnormally.
        bus.write_ctc2(31, 0);
        // None of these calls may hang when Thread 2 drops its ring endpoints on unwind!
        bus.sync_mtvu();
        let _ = bus.read32(0x1100_C000);
        let _ = bus.detach_mtvu();
        assert!(!bus.is_mtvu_active());
    }

    #[test]
    fn mtvu_chained_eop0_xgkick_written_concurrently_by_vu1_matches_sync() {
        // Regression test for retail `OSDSYS` (`scph10000.bin` `tpc=0x019 -> 0x05F`):
        // VU1 kicks an `EOP=0` setup GIFtag at QWC 0 (NLOOP=2 -> QWCs 0,1,2) while QWC 3 is still
        // zeroed, then writes the continuation `EOP=1` GIFtag + payload at QWC 3..4 in subsequent
        // VU1 cycles before halting (and issues a second XGKICK at QWC 3).
        let run = |enable_mtvu: bool| -> (u64, u64, Option<MtvuStats>) {
            let mut bus = Bus::new();
            if enable_mtvu {
                bus.attach_mtvu(|| VuInterpreterRunner)
                    .expect("MTVU worker should spawn");
            }
            // QWC 0..2: EOP=0 GIFtag (NLOOP=2, A+D FOGCOL=0x11, FOGCOL=0x22)
            bus.write128(0x1100_C000, make_giftag_ad(2, false));
            bus.write128(0x1100_C010, ad_reg(gs_reg::FOGCOL, 0x0011_2233));
            bus.write128(0x1100_C020, ad_reg(gs_reg::FOGCOL, 0x0044_5566));
            // QWC 3..4: ZEROED initially! Staging source sits at QWC 8..9:
            bus.write128(0x1100_C080, make_giftag_ad(1, true));
            bus.write128(0x1100_C090, ad_reg(gs_reg::FOGCOL, 0x0077_8899));

            // VU1 microprogram:
            // PC 0: LQ vf01, 8(vi00)  | NOP          (load EOP=1 GIFtag)
            // PC 1: LQ vf02, 9(vi00)  | NOP          (load A+D payload)
            // PC 2: XGKICK vi00       | NOP          (kick QWC 0 with EOP=0 while QWC 3 == 0!)
            // PC 3: SQ vf01, 3(vi00)  | NOP          (write continuation EOP=1 tag at QWC 3!)
            // PC 4: SQ vf02, 4(vi00)  | NOP          (write continuation payload at QWC 4!)
            // PC 5: IADDIU vi01, vi00, 3 | NOP
            // PC 6: XGKICK vi01       | NOP (E-bit)  (second XGKICK at QWC 3!)
            // PC 7: NOP               | NOP
            let prog: [(u32, u32); 8] = [
                (vu_lq(1, 8, 0), VU_UPPER_NOP),
                (vu_lq(2, 9, 0), VU_UPPER_NOP),
                (vu_xgkick(0), VU_UPPER_NOP),
                (vu_sq(1, 3, 0), VU_UPPER_NOP),
                (vu_sq(2, 4, 0), VU_UPPER_NOP),
                (vu_iaddiu(1, 0, 3), VU_UPPER_NOP),
                (vu_xgkick(1), VU_UPPER_NOP_E),
                (VU_LOWER_NOP, VU_UPPER_NOP),
            ];
            for (i, &(lo, hi)) in prog.iter().enumerate() {
                bus.write64(
                    0x1100_8000 + (i as u32) * 8,
                    u64::from(lo) | (u64::from(hi) << 32),
                );
            }
            bus.write_ctc2(31, 0);
            for _ in 0..128 {
                bus.step_timers(8);
            }
            let st = bus.detach_mtvu();
            (
                bus.gs.internal_write_count,
                bus.gs.internal_reg(gs_reg::FOGCOL),
                st,
            )
        };

        let (sync_writes, sync_fog, _) = run(false);
        let (mtvu_writes, mtvu_fog, st) = run(true);
        assert_eq!(sync_writes, 4); // 2 from QWC 0..2 + 1 from QWC 3..4 continuation + 1 from second XGKICK
        assert_eq!(mtvu_writes, sync_writes);
        assert_eq!(mtvu_fog, sync_fog);
        assert_eq!(mtvu_fog, 0x0077_8899);
        let stats = st.expect("MTVU stats");
        assert_eq!(stats.xgkicks_sent, 2);
        assert_eq!(stats.path1_qwc_sent, 7); // 5 QWCs for kick #1 (0..=4) + 2 QWCs for kick #2 (3..=4)
    }

    #[test]
    fn mtvu_1000x_bidirectional_full_ring_dekker_stress() {
        // Automated 1,000x full-ring bidirectional Dekker stress test on tight 16-slot rings
        // (`MtvuCmdRing` cap=16 AND `MtvuGifRing` cap=16) exercising BOTH producer->consumer and
        // consumer->producer park/unpark races across >16,000 commands and >32,000 GIF events.
        const SMALL_CAP: usize = 16;
        const ROUNDS: u64 = 1_000;

        let init = MtvuInitState {
            vif1: VifUnit::new(crate::vif::VifKind::Vif1),
            vu1: VuState::new(),
            vu1_code_mem: Box::new([0u8; VU1_DATA_MEM_SIZE]),
            vu1_data_mem: Box::new([0u8; VU1_DATA_MEM_SIZE]),
            vu1_code_epoch: 0,
        };
        let mut handle =
            MtvuHandle::spawn_with_capacities(|| VuInterpreterRunner, init, SMALL_CAP, SMALL_CAP)
                .expect("spawn tight-ring mtvu");
        let mut gif = GifUnit::new();
        let mut gs = crate::bus::gs_stub::GsPrivilegedStub::new();
        let mut intc = crate::bus::EeIntc::new();

        let mut pump = |m: &mut MtvuHandle| -> bool {
            let mut any_prog = false;
            for _ in 0..256 {
                let drain = m.drain_gif_events_into(&mut gif);
                let out = gif.step_with_vu1_mem(None, &mut gs, &mut intc);
                any_prog |= drain.popped_any || out.progressed;
                if !drain.blocked && !out.progressed {
                    break;
                }
            }
            any_prog
        };

        // Upload a tiny 3-LIW VU1 microprogram that XGKICKs QWC 0 (GIFtag NLOOP=2, A+D FOGCOL).
        let prog: [(u32, u32); 3] = [
            (vu_iaddiu(1, 0, 0), VU_UPPER_NOP),
            (vu_xgkick(1), VU_UPPER_NOP_E),
            (VU_LOWER_NOP, VU_UPPER_NOP),
        ];
        for (i, &(lo, hi)) in prog.iter().enumerate() {
            handle
                .push_vu1_mem_write(
                    (i as u16) * 8,
                    8,
                    Reg128::from_u64_pair(u64::from(lo) | (u64::from(hi) << 32), 0),
                    &mut pump,
                )
                .expect("push vu1 code");
        }
        handle
            .push_vu1_mem_write(0x4000, 16, make_giftag_ad(2, true), &mut pump)
            .expect("push giftag");
        handle
            .push_vu1_mem_write(0x4010, 16, ad_reg(gs_reg::FOGCOL, 0x00AA_BBCC), &mut pump)
            .expect("push fogcol");

        let mut expected_kicks = 0u64;
        for round in 0..ROUNDS {
            // Burst >1x SMALL_CAP commands (alternating VU1 mem writes, VIF NOPs, and CMSAR1 kicks)
            // so `MtvuCmdRing` and `MtvuGifRing` both repeatedly hit full-ring backpressure AND empty.
            for slot in 0..(SMALL_CAP as u64) {
                if slot % 8 == 7 {
                    handle
                        .push_vu1_mem_write(
                            0x4020,
                            16,
                            ad_reg(gs_reg::FOGCOL, (round << 8) | slot),
                            &mut pump,
                        )
                        .expect("push fogcol update");
                    handle
                        .push_start_vu1_cmsar1(0, &mut pump)
                        .expect("push cmsar1");
                    expected_kicks += 1;
                } else {
                    handle.push_vif1_word(0, &mut pump).expect("push vif nop");
                }
            }
            if round % 64 == 0 {
                handle
                    .sync_and_apply(MtvuSyncReason::Explicit, &mut pump, |_| {})
                    .expect("periodic sync");
            } else if round % 19 == 0 {
                // Yield so Thread 2 drains `cmd_rx` and parks on `wake_worker`.
                thread::yield_now();
            }
        }

        let mut final_kicks = 0u64;
        handle
            .sync_and_apply(MtvuSyncReason::Explicit, &mut pump, |snap| {
                final_kicks = snap.xgkicks_sent;
            })
            .expect("final sync");
        while gif.step_with_vu1_mem(None, &mut gs, &mut intc).progressed {}
        assert_eq!(final_kicks, expected_kicks);
        assert_eq!(gs.internal_write_count, expected_kicks * 2);
        drop(handle);
    }

    #[test]
    fn mtvu_abrupt_drop_while_both_rings_saturated_never_deadlocks() {
        // Verify that dropping `MtvuHandle` abruptly (without `sync_and_apply`) while both
        // `MtvuCmdRing` and `MtvuGifRing` are saturated terminates Thread 2 cleanly.
        const SMALL_CAP: usize = 8;
        let mut init = MtvuInitState {
            vif1: VifUnit::new(crate::vif::VifKind::Vif1),
            vu1: VuState::new(),
            vu1_code_mem: Box::new([0u8; VU1_DATA_MEM_SIZE]),
            vu1_data_mem: Box::new([0u8; VU1_DATA_MEM_SIZE]),
            vu1_code_epoch: 0,
        };
        // Pre-load a VU1 microprogram that loops 200 times emitting XGKICKs to saturate `gif_tx`.
        let prog: [(u32, u32); 7] = [
            (vu_iaddiu(1, 0, 200), VU_UPPER_NOP),
            (vu_xgkick(0), VU_UPPER_NOP),
            (vu_isubiu(1, 1, 1), VU_UPPER_NOP),
            (vu_ibne(1, 0, -3), VU_UPPER_NOP),
            (VU_LOWER_NOP, VU_UPPER_NOP),
            (VU_LOWER_NOP, VU_UPPER_NOP_E),
            (VU_LOWER_NOP, VU_UPPER_NOP),
        ];
        for (i, &(lo, hi)) in prog.iter().enumerate() {
            init.vu1_code_mem[i * 8..i * 8 + 4].copy_from_slice(&lo.to_le_bytes());
            init.vu1_code_mem[i * 8 + 4..i * 8 + 8].copy_from_slice(&hi.to_le_bytes());
        }
        let tag = make_giftag_ad(8, true).0.to_le_bytes();
        init.vu1_data_mem[0..16].copy_from_slice(&tag);
        for q in 1..=8usize {
            let ad = ad_reg(gs_reg::FOGCOL, q as u64).0.to_le_bytes();
            init.vu1_data_mem[q * 16..(q + 1) * 16].copy_from_slice(&ad);
        }

        let mut handle =
            MtvuHandle::spawn_with_capacities(|| VuInterpreterRunner, init, SMALL_CAP, SMALL_CAP)
                .expect("spawn tight-ring mtvu");
        // Kick VU1 and immediately saturate `cmd_tx` without ever draining `gif_rx`.
        let _ = handle.cmd_tx.try_push(MtvuCmd::StartVu1Cmsar1 {
            tpc: 0,
            work_seq: 1,
        });
        handle.shared.wake_worker.wake_if_parked();
        for seq in 2..=(SMALL_CAP as u64 + 4) {
            let _ = handle.cmd_tx.try_push(MtvuCmd::PushVif1Word {
                word: 0,
                work_seq: seq,
            });
        }
        // Let Thread 2 fill `gif_tx` (cap 8) and park on `wake_worker` inside `push_event_blocking`.
        thread::sleep(std::time::Duration::from_millis(5));
        // Abrupt drop MUST wake and exit Thread 2 immediately without hanging!
        drop(handle);
    }

    #[test]
    fn mtvu_can_skip_idle_sync_skips_idle_polls_and_resyncs_immediately_on_new_work() {
        let mut bus = Bus::new();
        bus.attach_mtvu(|| VuInterpreterRunner)
            .expect("attach mtvu");

        // Initially idle: repeated `VIF1_STAT` and `CFC2 $29` polls must skip hard SPSC syncs.
        for _ in 0..10 {
            let stat = bus.read32(0x1000_3C00);
            assert_eq!(stat & 0x3, 0);
            bus.sync_mtvu_for_cfc2(29);
        }
        let st0 = bus.mtvu_stats().expect("mtvu stats");
        assert_eq!(st0.sync_total, 0);
        assert_eq!(st0.syncs_skipped_idle, 20);

        // Push new `VIF1` work (`MARK = 0x1234` via FIFO `0x1000_5000`: 1-word VIFcode `0x0700_1234`).
        bus.write32(0x1000_5000, 0x0700_1234);
        // Next `VIF1_MARK` read MUST perform a real sync and observe `0x1234`.
        let mark = bus.read32(0x1000_3C30);
        assert_eq!(mark, 0x0000_1234);
        let st1 = bus.mtvu_stats().expect("mtvu stats");
        assert_eq!(st1.sync_total, 1);
        assert_eq!(st1.sync_vif1_reg_read, 1);

        // Subsequent idle polls immediately resume skipping syncs.
        for _ in 0..5 {
            assert_eq!(bus.read32(0x1000_3C30), 0x0000_1234);
            bus.sync_mtvu_for_cfc2(29);
        }
        let st2 = bus.mtvu_stats().expect("mtvu stats");
        assert_eq!(st2.sync_total, 1);
        assert_eq!(st2.syncs_skipped_idle, 30);

        // Verify `take_vif1_irq()` remains active even when `can_skip_idle_sync()` takes the fast path.
        bus.mtvu_ref()
            .expect("mtvu")
            .shared
            .vif1_irq_pending
            .store(true, Ordering::Release);
        let _ = bus.read32(0x1000_3C00);
        assert_ne!(
            bus.intc.read_stat() & IntcFlags::VIF1.bits(),
            0,
            "take_vif1_irq() must fire on idle fast path"
        );
        bus.intc.write_stat(IntcFlags::VIF1.bits());
        assert_eq!(bus.mtvu_stats().expect("mtvu").sync_total, 1);
        assert_eq!(bus.mtvu_stats().expect("mtvu").syncs_skipped_idle, 31);

        // Push a VIF1 `NOP` with `IRQ` bit 31 set (`0x8000_0000`) followed by a second `NOP`
        // (`0x0000_0000`) -> raises `INT` (bit 11) + `VIS` stall (bit 10) + `IntcFlags::VIF1`.
        bus.write32(0x1000_5000, 0x8000_0000);
        bus.write32(0x1000_5000, 0x0000_0000);
        let stat_irq = bus.read32(0x1000_3C00);
        assert_ne!(stat_irq & (1 << 10), 0, "VIS stall bit must be visible");
        assert_ne!(stat_irq & (1 << 11), 0, "INT flag bit must be visible");
        assert_ne!(
            bus.intc.read_stat() & IntcFlags::VIF1.bits(),
            0,
            "VIF1 IRQ must be forwarded to INTC"
        );
        // Because `VIF1` is stalled (`VIS == 1`), `idle_at_last_sync` is `false`: reading `VIF1_STAT`
        // again must NOT skip sync!
        let _ = bus.read32(0x1000_3C00);
        let st3 = bus.mtvu_stats().expect("mtvu stats");
        assert_eq!(st3.sync_total, 3);
        assert_eq!(st3.syncs_skipped_idle, 31);

        // Clear `VIS` stall (`FBRST.STC = 1 << 3` at `0x1000_3C10`), sync once, then confirm idle
        // polls skip again.
        bus.write32(0x1000_3C10, 1 << 3);
        let stat_clear = bus.read32(0x1000_3C00);
        assert_eq!(stat_clear & (1 << 10), 0);
        let _ = bus.read32(0x1000_3C00);
        let st4 = bus.mtvu_stats().expect("mtvu stats");
        assert_eq!(st4.syncs_skipped_idle, 32);

        let _ = bus.detach_mtvu();
    }

    /// Test-only deterministic pause/step gate allowing `mtvu::worker_loop` to hold before
    /// `cmd_rx.try_pop()` so full-ring producer backpressure OS parks are 100% deterministic.
    pub(super) struct WorkerGate {
        state: std::sync::Mutex<WorkerGateState>,
        cv: std::sync::Condvar,
    }

    struct WorkerGateState {
        open: bool,
        permits: usize,
        held: bool,
    }

    impl WorkerGate {
        fn new_open() -> Arc<Self> {
            Arc::new(Self {
                state: std::sync::Mutex::new(WorkerGateState {
                    open: true,
                    permits: 0,
                    held: false,
                }),
                cv: std::sync::Condvar::new(),
            })
        }

        pub(super) fn wait_for_pop_permit(&self) {
            let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            while !st.open && st.permits == 0 {
                st.held = true;
                self.cv.notify_all();
                st = self.cv.wait(st).unwrap_or_else(|e| e.into_inner());
            }
            st.held = false;
            if !st.open {
                st.permits -= 1;
            }
        }

        fn arm_paused(&self) {
            let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            st.open = false;
            st.permits = 0;
            self.cv.notify_all();
        }

        fn allow_one_pop(&self) {
            let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            st.permits += 1;
            self.cv.notify_all();
        }

        fn wait_until_held(&self, timeout: std::time::Duration) {
            let deadline = std::time::Instant::now() + timeout;
            let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            while !st.held {
                let Some(rem) = deadline.checked_duration_since(std::time::Instant::now()) else {
                    panic!("timed out waiting for MTVU worker to pause at test gate");
                };
                let (guard, _) = self
                    .cv
                    .wait_timeout(st, rem)
                    .unwrap_or_else(|e| e.into_inner());
                st = guard;
            }
        }

        fn open_forever(&self) {
            let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            st.open = true;
            st.held = false;
            self.cv.notify_all();
        }
    }

    struct GateOpenGuard(Arc<WorkerGate>);

    impl Drop for GateOpenGuard {
        fn drop(&mut self) {
            self.0.open_forever();
        }
    }

    fn wait_until_bounded(
        label: &str,
        timeout: std::time::Duration,
        mut pred: impl FnMut() -> bool,
    ) {
        let deadline = std::time::Instant::now() + timeout;
        while !pred() {
            assert!(
                std::time::Instant::now() < deadline,
                "timed out after {timeout:?} waiting for {label}"
            );
            thread::yield_now();
        }
    }

    #[test]
    fn mtvu_zero_spin_tight_ring_forces_bidirectional_os_parks() {
        // Real-thread `spin_iters = 0` deterministic handshake test on tight 2-slot & 4-slot rings
        // exercising genuine OS `std::thread::park()` + Dekker `wake_if_parked()` in BOTH
        // directions (`wake_worker`: Thread 2 idle on empty `cmd_rx` and `MtvuGifRing` full
        // backpressure; `wake_main`: Thread 1 full-ring `MtvuCmdRing` backpressure), asserting
        // `park_count > 100` in both directions and exact GIF write parity.
        const ROUNDS_PER_DIR: u64 = 128;
        const TIMEOUT: std::time::Duration = std::time::Duration::from_secs(5);

        enum ProdReq {
            PushFullRingOne,
            Finish,
        }

        for cap in [2usize, 4usize] {
            let gate = WorkerGate::new_open();
            let _gate_guard = GateOpenGuard(Arc::clone(&gate));

            let (init_tx, init_rx) = std::sync::mpsc::channel();
            let (req_tx, req_rx) = std::sync::mpsc::channel::<ProdReq>();
            let (ack_tx, ack_rx) = std::sync::mpsc::channel::<()>();

            let prod_gate = Arc::clone(&gate);
            let producer = thread::spawn(move || {
                // Spawn `MtvuHandle` on the producer thread so `wake_main` is bound to this thread.
                let init = MtvuInitState {
                    vif1: VifUnit::new(crate::vif::VifKind::Vif1),
                    vu1: VuState::new(),
                    vu1_code_mem: Box::new([0u8; VU1_DATA_MEM_SIZE]),
                    vu1_data_mem: Box::new([0u8; VU1_DATA_MEM_SIZE]),
                    vu1_code_epoch: 0,
                };
                let mut handle = MtvuHandle::spawn_with_test_gate(
                    || VuInterpreterRunner,
                    init,
                    cap,
                    cap,
                    0,
                    0,
                    Arc::clone(&prod_gate),
                )
                .expect("spawn zero-spin tight-ring mtvu");
                let wake_worker = Arc::clone(&handle.shared.wake_worker);
                let wake_main = Arc::clone(&handle.shared.wake_main);
                let mut gif = GifUnit::new();
                let mut gs = crate::bus::gs_stub::GsPrivilegedStub::new();
                let mut intc = crate::bus::EeIntc::new();

                fn pump_once(
                    m: &mut MtvuHandle,
                    gif: &mut GifUnit,
                    gs: &mut crate::bus::gs_stub::GsPrivilegedStub,
                    intc: &mut crate::bus::EeIntc,
                ) -> bool {
                    let mut any_prog = false;
                    for _ in 0..256 {
                        let drain = m.drain_gif_events_into(gif);
                        let out = gif.step_with_vu1_mem(None, gs, intc);
                        any_prog |= drain.popped_any || out.progressed;
                        if !drain.blocked && !out.progressed {
                            break;
                        }
                    }
                    any_prog
                }

                // Upload a VU1 `XGKICK vi00` microprogram emitting 5 `MtvuGifEvent`s (exceeding
                // both `cap = 2` and `cap = 4` `MtvuGifRing` capacities) with 2 A+D writes.
                let prog: [(u32, u32); 3] = [
                    (vu_xgkick(0), VU_UPPER_NOP_E),
                    (VU_LOWER_NOP, VU_UPPER_NOP),
                    (VU_LOWER_NOP, VU_UPPER_NOP),
                ];
                for (i, &(lo, hi)) in prog.iter().enumerate() {
                    handle
                        .push_vu1_mem_write(
                            (i as u16) * 8,
                            8,
                            Reg128::from_u64_pair(u64::from(lo) | (u64::from(hi) << 32), 0),
                            |m| pump_once(m, &mut gif, &mut gs, &mut intc),
                        )
                        .expect("push code");
                }
                handle
                    .push_vu1_mem_write(0x4000, 16, make_giftag_ad(2, true), |m| {
                        pump_once(m, &mut gif, &mut gs, &mut intc)
                    })
                    .expect("push giftag");
                handle
                    .push_vu1_mem_write(0x4010, 16, ad_reg(gs_reg::FOGCOL, 0x0011_2233), |m| {
                        pump_once(m, &mut gif, &mut gs, &mut intc)
                    })
                    .expect("push fogcol");

                let before_sync_parks = wake_worker.park_count();
                handle
                    .sync_and_apply(
                        MtvuSyncReason::Explicit,
                        |m| pump_once(m, &mut gif, &mut gs, &mut intc),
                        |_| {},
                    )
                    .expect("setup sync");
                let mut target_worker_parks = before_sync_parks + 1;

                // Direction 1 (Producer -> Consumer): 128 pairs of single-command handshakes
                // (`WriteVu1Mem` + `StartVu1Cmsar1` `XGKICK`). Each step waits until the worker is
                // observably parked on `wake_worker`, pushes 1 item (Dekker wakeup), and waits for
                // retirement + GIF drain ack.
                let mut expected_kicks = 0u64;
                for round in 0..ROUNDS_PER_DIR {
                    wait_until_bounded("MTVU worker OS park (mem write)", TIMEOUT, || {
                        wake_worker.park_count() >= target_worker_parks && wake_worker.is_parked()
                    });
                    target_worker_parks = wake_worker.park_count() + 1;
                    handle
                        .push_vu1_mem_write(
                            0x4020,
                            16,
                            ad_reg(gs_reg::FOGCOL, 0x0020_0000 | round),
                            |m| pump_once(m, &mut gif, &mut gs, &mut intc),
                        )
                        .expect("push fogcol round");
                    let target_seq = handle.submitted_work_seq;
                    wait_until_bounded("MTVU worker mem-write ack", TIMEOUT, || {
                        handle.shared.completed_work_seq.load(Ordering::Acquire) >= target_seq
                    });

                    wait_until_bounded("MTVU worker OS park (xgkick)", TIMEOUT, || {
                        wake_worker.park_count() >= target_worker_parks && wake_worker.is_parked()
                    });
                    target_worker_parks = wake_worker.park_count() + 1;
                    handle
                        .push_start_vu1_cmsar1(0, |m| pump_once(m, &mut gif, &mut gs, &mut intc))
                        .expect("push cmsar1");
                    expected_kicks += 1;
                    let target_seq = handle.submitted_work_seq;
                    let target_writes = expected_kicks * 2;
                    wait_until_bounded("MTVU worker xgkick + GIF drain ack", TIMEOUT, || {
                        pump_once(&mut handle, &mut gif, &mut gs, &mut intc);
                        handle.shared.completed_work_seq.load(Ordering::Acquire) >= target_seq
                            && gs.internal_write_count >= target_writes
                    });
                }

                // Drain completely so `gif_rx` and `cmd_rx` are empty, wait for the worker to park
                // idle, then hold the worker at the test gate and fill `cmd_tx` to `cap` items
                // (`free_slots() == 0` with `gif_rx.is_empty()`).
                let before_phase2_sync = wake_worker.park_count();
                handle
                    .sync_and_apply(
                        MtvuSyncReason::Explicit,
                        |m| pump_once(m, &mut gif, &mut gs, &mut intc),
                        |_| {},
                    )
                    .expect("phase 1 sync");
                wait_until_bounded("MTVU worker idle before phase 2", TIMEOUT, || {
                    wake_worker.park_count() > before_phase2_sync && wake_worker.is_parked()
                });
                prod_gate.arm_paused();
                handle
                    .push_vif1_word(0, |m| pump_once(m, &mut gif, &mut gs, &mut intc))
                    .expect("push priming vif nop");
                prod_gate.wait_until_held(TIMEOUT);
                for _ in 1..cap {
                    handle
                        .push_vif1_word(0, |m| pump_once(m, &mut gif, &mut gs, &mut intc))
                        .expect("fill cmd_tx to capacity");
                }

                init_tx
                    .send((Arc::clone(&wake_worker), Arc::clone(&wake_main)))
                    .expect("send wake signals to controller");

                // Direction 2 (Consumer -> Producer): controller triggers 1 full-ring push per
                // round, waits until this thread is observably parked on `wake_main`, allows the
                // worker to pop 1 command (waking this thread via Dekker `wake_main`), and waits
                // for our completion ack.
                while let Ok(req) = req_rx.recv_timeout(TIMEOUT) {
                    match req {
                        ProdReq::PushFullRingOne => {
                            handle
                                .push_vif1_word(0, |m| pump_once(m, &mut gif, &mut gs, &mut intc))
                                .expect("push full-ring vif nop");
                            if ack_tx.send(()).is_err() {
                                break;
                            }
                        }
                        ProdReq::Finish => break,
                    }
                }

                prod_gate.open_forever();
                let mut final_kicks = 0u64;
                handle
                    .sync_and_apply(
                        MtvuSyncReason::Explicit,
                        |m| pump_once(m, &mut gif, &mut gs, &mut intc),
                        |snap| {
                            final_kicks = snap.xgkicks_sent;
                        },
                    )
                    .expect("final sync");
                while gif.step_with_vu1_mem(None, &mut gs, &mut intc).progressed {}
                drop(handle);
                (final_kicks, expected_kicks, gs.internal_write_count)
            });

            let (wake_worker, wake_main) = init_rx
                .recv_timeout(TIMEOUT)
                .expect("receive wake signals from MTVU producer");

            for _ in 0..ROUNDS_PER_DIR {
                let target_main_parks = wake_main.park_count() + 1;
                req_tx
                    .send(ProdReq::PushFullRingOne)
                    .expect("request full-ring push");
                wait_until_bounded("MTVU full-ring main/producer OS park", TIMEOUT, || {
                    wake_main.park_count() >= target_main_parks && wake_main.is_parked()
                });
                gate.allow_one_pop();
                ack_rx
                    .recv_timeout(TIMEOUT)
                    .expect("receive producer wakeup ack");
                gate.wait_until_held(TIMEOUT);
            }
            gate.open_forever();
            req_tx.send(ProdReq::Finish).expect("finish MTVU producer");

            let (final_kicks, expected_kicks, gs_writes) =
                producer.join().expect("MTVU producer thread should join");
            assert_eq!(final_kicks, expected_kicks);
            assert_eq!(gs_writes, expected_kicks * 2);

            let worker_parks = wake_worker.park_count();
            let worker_unparks = wake_worker.unpark_count();
            let main_parks = wake_main.park_count();
            let main_unparks = wake_main.unpark_count();
            eprintln!(
                "[MTVU spin=0 cap={cap}] worker(wake_worker): parks={worker_parks} unparks={worker_unparks} | main(wake_main): parks={main_parks} unparks={main_unparks}"
            );
            assert!(
                worker_parks > 100,
                "MTVU cap={cap} must exercise >100 real worker OS parks (got {worker_parks})"
            );
            assert!(
                main_parks > 100,
                "MTVU cap={cap} must exercise >100 real main/producer backpressure OS parks (got {main_parks})"
            );
        }
    }

    /// Regression for retail `PS2LOGO` deadlock: `VIF1 MSKPATH3(1)` + active `DMAC D2` (>16-QWC
    /// `PATH3` transfer filling the FIFO while masked) + `VIF1 FLUSHA` + `VIF1 DIRECT` +
    /// `MSKPATH3(0)` must complete without deadlocking in both synchronous and `MTVU` modes.
    #[test]
    fn mtvu_mskpath3_with_active_d2_and_vif1_flusha_direct_does_not_deadlock() {
        let run_case = |use_mtvu: bool| -> (u64, u64) {
            let mut bus = Bus::new();
            bus.write32(0xB000_E000, 1); // D_CTRL.DMAE = 1
            if use_mtvu {
                bus.attach_mtvu(VuInterpreterRunner::default)
                    .expect("attach MTVU");
            }

            // Build a 20-QWC (>16-QWC PATH3 FIFO) D2 transfer writing CLAMP_1 = 0x55 at the end.
            let mut d2_words: Vec<u32> = Vec::new();
            push_qwc_words(&mut d2_words, make_giftag_ad(19, true));
            for i in 0..18u64 {
                push_qwc_words(&mut d2_words, ad_reg(gs_reg::CLAMP_1, i));
            }
            push_qwc_words(&mut d2_words, ad_reg(gs_reg::CLAMP_1, 0x55));
            write_ram_words(&mut bus, 0x8002_0000, &d2_words);

            // Step 1: VIF1 issues MSKPATH3(1) (opcode 0x06, bit 15 = 1).
            bus.write32(0xB000_5000, 0x0600_8000);
            if use_mtvu {
                bus.sync_mtvu();
            } else {
                bus.step_timers(16);
            }
            assert!(bus.gif.m3p_vif1, "MSKPATH3(1) must mask PATH3");

            // Step 2: Arm 20-QWC DMAC D2 (GIF PATH3). D2 fills 16 QWC into PATH3 FIFO and stays
            // active (`CHCR.STR == 1`) with 4 QWC remaining while PATH3 is masked.
            bus.write32(0xB000_A010, 0x0002_0000); // D2_MADR
            bus.write32(0xB000_A020, 20); // D2_QWC = 20
            bus.write32(0xB000_A000, chcr_bits::DIR | chcr_bits::STR); // Normal, to-GIF, start
            bus.step_timers(64);
            assert_ne!(
                bus.read32(0xB000_A000) & chcr_bits::STR,
                0,
                "D2 must remain active while PATH3 is masked"
            );

            // Step 3: While D2 is active and masked, send VIF1 FLUSHA + DIRECT (2 QWC writing
            // FOGCOL = 0x00AA_BBCC) + MSKPATH3(0) via D1 Normal DMA.
            let mut d1_words: Vec<u32> = vec![
                0x1300_0000, // FLUSHA
                0x0000_0000, // NOP
                0x0000_0000, // NOP
                0x5000_0002, // DIRECT (2 QWC)
            ];
            push_qwc_words(&mut d1_words, make_giftag_ad(1, true));
            push_qwc_words(&mut d1_words, ad_reg(gs_reg::FOGCOL, 0x00AA_BBCC));
            d1_words.extend_from_slice(&[
                0x0600_0000, // MSKPATH3(0) -> unmasks PATH3 so D2 finishes!
                0x0000_0000,
                0x0000_0000,
                0x0000_0000,
            ]);
            assert_eq!(d1_words.len() % 4, 0);
            let d1_qwc = (d1_words.len() / 4) as u32;
            write_ram_words(&mut bus, 0x8003_0000, &d1_words);
            bus.write32(0xB000_9010, 0x0003_0000); // D1_MADR
            bus.write32(0xB000_9020, d1_qwc); // D1_QWC
            bus.write32(0xB000_9000, chcr_bits::DIR | chcr_bits::STR);

            // Bounded pump: both D1 and D2 must drain cleanly without hanging on VGW/VIF1_STAT.
            let mut completed = false;
            for _ in 0..2000 {
                bus.step_timers(16);
                let d1_busy = (bus.read32(0xB000_9000) & chcr_bits::STR) != 0;
                let d2_busy = (bus.read32(0xB000_A000) & chcr_bits::STR) != 0;
                let vif1_busy = (bus.read32(0xB000_3C00) & 0x1F00_0003) != 0;
                if !d1_busy && !d2_busy && !vif1_busy && !bus.gif.is_any_path_busy() {
                    completed = true;
                    break;
                }
            }
            if use_mtvu {
                let _ = bus.detach_mtvu();
            }
            assert!(
                completed,
                "MSKPATH3(1)+D2+FLUSHA+DIRECT+MSKPATH3(0) deadlocked (use_mtvu={use_mtvu})"
            );
            (
                bus.gs.internal_reg(gs_reg::FOGCOL),
                bus.gs.internal_reg(gs_reg::CLAMP_1),
            )
        };

        let sync_res = run_case(false);
        let mtvu_res = run_case(true);
        assert_eq!(sync_res, (0x00AA_BBCC, 0x55));
        assert_eq!(mtvu_res, sync_res);
    }

    fn run_with_hard_timeout<T: Send + 'static>(
        timeout: std::time::Duration,
        name: &'static str,
        f: impl FnOnce() -> T + Send + 'static,
    ) -> T {
        let (tx, rx) = std::sync::mpsc::channel();
        let handle = thread::Builder::new()
            .name(format!("timeout-{name}"))
            .spawn(move || {
                let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(f));
                let _ = tx.send(res);
            })
            .expect("spawn timeout guard thread");
        match rx.recv_timeout(timeout) {
            Ok(Ok(val)) => {
                let _ = handle.join();
                val
            }
            Ok(Err(payload)) => {
                let _ = handle.join();
                std::panic::resume_unwind(payload);
            }
            Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {
                panic!("{name} exceeded hard timeout ({timeout:?}) — likely MTVU deadlock");
            }
            Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => {
                panic!("{name} worker thread exited unexpectedly");
            }
        }
    }

    /// Upload a valid synthetic `VU1` microprogram that loops `kicks` times issuing `XGKICK` of a
    /// valid `512`-QWC `A+D` `EOP = 1` packet (`kicks = 150` emits `77,100` `MtvuGifEvent`s,
    /// deterministically saturating `PATH1_QUEUE_CAPACITY (4,096) + MTVU_GIF_RING_CAP (65,536)`
    /// without any malformed packets or JIT garbage).
    fn load_synthetic_large_path1_vu1_program(
        bus: &mut Bus,
        kicks: u16,
        first_ad: Reg128,
        rest_ad: Reg128,
    ) {
        let prog: [(u32, u32); 7] = [
            (vu_iaddiu(1, 0, kicks), VU_UPPER_NOP),
            (vu_xgkick(0), VU_UPPER_NOP),
            (vu_isubiu(1, 1, 1), VU_UPPER_NOP),
            (vu_ibne(1, 0, -3), VU_UPPER_NOP),
            (VU_LOWER_NOP, VU_UPPER_NOP),
            (VU_LOWER_NOP, VU_UPPER_NOP_E),
            (VU_LOWER_NOP, VU_UPPER_NOP),
        ];
        for (i, &(lo, hi)) in prog.iter().enumerate() {
            bus.write64(
                0xB100_8000 + (i as u32) * 8,
                u64::from(lo) | (u64::from(hi) << 32),
            );
        }
        bus.write128(0xB100_C000, make_giftag_ad(511, true));
        bus.write128(0xB100_C010, first_ad);
        for q in 2..512u32 {
            bus.write128(0xB100_C000 + q * 16, rest_ad);
        }
    }

    fn wait_until_mtvu_blocked_on_gif_ring(bus: &Bus, timeout: std::time::Duration) {
        let deadline = Instant::now() + timeout;
        while Instant::now() < deadline {
            if bus
                .mtvu_ref()
                .is_some_and(MtvuHandle::is_worker_blocked_on_gif_ring)
            {
                return;
            }
            thread::sleep(std::time::Duration::from_millis(1));
        }
        panic!("MTVU worker did not saturate MtvuGifRing within {timeout:?}");
    }

    fn step_bus_to_next_vblank(bus: &mut Bus) {
        bus.intc.write_stat(IntcFlags::VBLANK_START.bits());
        let mut guard = 0u32;
        while (bus.intc.read_stat() & IntcFlags::VBLANK_START.bits()) == 0 {
            bus.step_timers(256);
            guard += 1;
            assert!(
                guard < 100_000,
                "failed to reach VBlank within bounded steps"
            );
        }
    }

    /// Blocker #3B regression (a): `D2` (`PATH3`, non-`IMT`) mid-packet + overflowing synthetic
    /// valid `PATH1` burst + `sync_mtvu` must pump `D2` strictly to Packet 1's `EOP` (leaving
    /// Packet 2 for normal `DmacTick` pacing), never deadlock, and match synchronous state at the
    /// VBlank boundary (`ee_cycle`, `iop_cycle`, `D2 CHCR/QWC/MADR/D_STAT`, `GS` regs/writes).
    #[test]
    fn mtvu_path3_d2_mid_packet_with_overflowing_path1_burst_completes_with_parity() {
        run_with_hard_timeout(
            std::time::Duration::from_secs(15),
            "mtvu_path3_d2_mid_packet_overflow",
            || {
                #[derive(Debug, PartialEq, Eq)]
                struct VBlankSnapshot {
                    ee_cycle: u64,
                    iop_cycle: u64,
                    d2_chcr: u32,
                    d2_qwc: u32,
                    d2_madr: u32,
                    d_stat: u32,
                    tex0_1: u64,
                    fogcol: u64,
                    clamp_1: u64,
                    gs_writes: u64,
                }

                let run_case = |use_mtvu: bool| -> VBlankSnapshot {
                    let mut bus = Bus::new();
                    bus.write32(0xB000_E000, 1); // D_CTRL.DMAE = 1
                    load_synthetic_large_path1_vu1_program(
                        &mut bus,
                        150,
                        ad_reg(gs_reg::FOGCOL, 0x0012_3456),
                        ad_reg(gs_reg::FOGCOL, 0x0012_3456),
                    );
                    if use_mtvu {
                        bus.attach_mtvu(VuInterpreterRunner::default)
                            .expect("attach MTVU");
                    }

                    // Build a 40-QWC 2-packet `D2` (`PATH3`, non-`IMT`) Normal transfer:
                    // - Packet 1: 24 QWC (> 16-QWC PATH3 FIFO), EOP=1, ends with TEX0_1 = 0x1111_2222
                    // - Packet 2: 16 QWC, EOP=1, ends with CLAMP_1 = 0x55
                    let mut d2_words: Vec<u32> = Vec::with_capacity(40 * 4);
                    push_qwc_words(&mut d2_words, make_giftag_ad(23, true));
                    for i in 0..22u64 {
                        push_qwc_words(&mut d2_words, ad_reg(gs_reg::TEX0_1, i));
                    }
                    push_qwc_words(&mut d2_words, ad_reg(gs_reg::TEX0_1, 0x1111_2222));
                    push_qwc_words(&mut d2_words, make_giftag_ad(15, true));
                    for i in 0..14u64 {
                        push_qwc_words(&mut d2_words, ad_reg(gs_reg::CLAMP_1, i));
                    }
                    push_qwc_words(&mut d2_words, ad_reg(gs_reg::CLAMP_1, 0x55));
                    write_ram_words(&mut bus, 0x8004_0000, &d2_words);

                    // Arm `D2` and step enough cycles for `GIF` to enter `active_path = Path3`
                    // mid-Packet-1 while `D2` still holds remaining QWCs in RDRAM.
                    bus.write32(0xB000_A010, 0x0004_0000); // D2_MADR
                    bus.write32(0xB000_A020, 40); // D2_QWC = 40
                    bus.write32(0xB000_A000, chcr_bits::DIR | chcr_bits::STR);
                    bus.step_timers(40);
                    assert!(
                        bus.gif.is_path3_active(),
                        "GIF must be mid-Packet-1 on PATH3 before VU1 kick (use_mtvu={use_mtvu})"
                    );
                    assert_ne!(
                        bus.read32(0xB000_A000) & chcr_bits::STR,
                        0,
                        "D2 must still be active mid-Packet-1"
                    );

                    // Kick synthetic `150 x 512`-QWC `PATH1` burst on `VU1`.
                    // With the `D2`-aware fence active (`bus.is_mtvu_d2_fenced()`), `VU1` executes
                    // scheduler-paced on Thread 1 alongside `D2` (`PATH3`), never saturating
                    // `MtvuGifRing` and matching synchronous Packet 1 -> PATH1 -> Packet 2 order.
                    if use_mtvu {
                        assert!(
                            bus.is_mtvu_d2_fenced(),
                            "active D2/PATH3 must hold MTVU in scheduler-paced fence"
                        );
                    }
                    bus.write_ctc2(31, 0);
                    if use_mtvu {
                        bus.try_sync_mtvu()
                            .expect("try_sync_mtvu while D2-fenced must succeed without deadlock");
                    }

                    // Advance to VBlank boundary so Packet 1, the overflowing `PATH1` burst, and
                    // Packet 2 finish through normal scheduler/DMAC pacing, then compare full
                    // state parity at VBlank and verify clean quiescent fence exit.
                    step_bus_to_next_vblank(&mut bus);
                    if use_mtvu {
                        assert_eq!(bus.pending_mtvu_error, None);
                        assert!(
                            !bus.is_mtvu_d2_fenced(),
                            "D2 fence must exit cleanly once D2/PATH1/VU1 reach quiescence"
                        );
                        let st = bus.detach_mtvu().expect("MTVU stats");
                        assert_eq!(st.d2_fence_entries, 1);
                        assert_eq!(st.d2_fence_exits, 1);
                    }

                    VBlankSnapshot {
                        ee_cycle: bus.scheduler.current_ee_cycle,
                        iop_cycle: bus.scheduler.current_ee_cycle / 8,
                        d2_chcr: bus.read32(0xB000_A000),
                        d2_qwc: bus.read32(0xB000_A020),
                        d2_madr: bus.read32(0xB000_A010),
                        d_stat: bus.read32(0xB000_E010),
                        tex0_1: bus.gs.internal_reg(gs_reg::TEX0_1),
                        fogcol: bus.gs.internal_reg(gs_reg::FOGCOL),
                        clamp_1: bus.gs.internal_reg(gs_reg::CLAMP_1),
                        gs_writes: bus.gs.internal_write_count,
                    }
                };

                let sync_snap = run_case(false);
                let mtvu_snap = run_case(true);
                assert_eq!(mtvu_snap, sync_snap);
                assert_eq!(mtvu_snap.d2_chcr & chcr_bits::STR, 0);
                assert_eq!(mtvu_snap.d2_qwc, 0);
                assert_ne!(mtvu_snap.d_stat & (1 << crate::bus::dmac::dmac_ch::GIF), 0);
                assert_eq!(mtvu_snap.tex0_1, 0x1111_2222);
                assert_eq!(mtvu_snap.fogcol, 0x0012_3456);
                assert_eq!(mtvu_snap.clamp_1, 0x55);
                assert_eq!(mtvu_snap.gs_writes, 23 + 15 + 150 * 511);
            },
        );
    }

    /// Blocker #3B regression (b): `GIF_CTRL` unpause (`PSE = 0`) and reset (`RST = 1`) while
    /// `MtvuGifRing` is saturated under `GIF_CTRL.PSE = 1` must never deadlock and must match
    /// synchronous GS/VBlank state bit-for-bit.
    #[test]
    fn mtvu_gif_ctrl_unpause_and_reset_under_saturated_ring_never_deadlocks() {
        run_with_hard_timeout(
            std::time::Duration::from_secs(15),
            "mtvu_gif_ctrl_unpause_and_reset",
            || {
                let run_unpause = |use_mtvu: bool| -> (u64, u64, u32, u32, u32, u64, u64) {
                    let mut bus = Bus::new();
                    load_synthetic_large_path1_vu1_program(
                        &mut bus,
                        150,
                        ad_reg(gs_reg::FOGCOL, 0x00AB_CDEF),
                        ad_reg(gs_reg::FOGCOL, 0x00AB_CDEF),
                    );
                    if use_mtvu {
                        bus.attach_mtvu(VuInterpreterRunner::default)
                            .expect("attach MTVU");
                    }

                    // Pause GIF (`GIF_CTRL.PSE = 1`), kick overflowing synthetic PATH1 burst.
                    bus.write32(0xB000_3000, 1 << 3);
                    assert!(bus.gif.is_paused());
                    bus.write_ctc2(31, 0);
                    if use_mtvu {
                        wait_until_mtvu_blocked_on_gif_ring(
                            &bus,
                            std::time::Duration::from_secs(5),
                        );
                    }
                    bus.step_timers(64);
                    assert_eq!(bus.gs.internal_write_count, 0);

                    // Unpause GIF (`GIF_CTRL.PSE = 0`) — must unpause BEFORE syncing MTVU.
                    bus.write32(0xB000_3000, 0);
                    assert!(!bus.gif.is_paused());
                    step_bus_to_next_vblank(&mut bus);
                    if use_mtvu {
                        assert_eq!(bus.pending_mtvu_error, None);
                        let _ = bus.detach_mtvu();
                    }

                    (
                        bus.scheduler.current_ee_cycle,
                        bus.scheduler.current_ee_cycle / 8,
                        bus.read32(0xB000_A000),
                        bus.read32(0xB000_A020),
                        bus.read32(0xB000_E010),
                        bus.gs.internal_reg(gs_reg::FOGCOL),
                        bus.gs.internal_write_count,
                    )
                };

                let sync_unpause = run_unpause(false);
                let mtvu_unpause = run_unpause(true);
                assert_eq!(mtvu_unpause, sync_unpause);
                assert_eq!(mtvu_unpause.5, 0x00AB_CDEF);
                assert_eq!(mtvu_unpause.6, 150 * 511);

                // Also verify `GIF_CTRL.RST = 1` under the same paused + saturated ring discards
                // pre-reset packets cleanly without deadlocking or leaking writes to GS.
                let run_reset = |use_mtvu: bool| -> (u64, u64) {
                    let mut bus = Bus::new();
                    load_synthetic_large_path1_vu1_program(
                        &mut bus,
                        150,
                        ad_reg(gs_reg::FOGCOL, 0x00DE_AD01),
                        ad_reg(gs_reg::FOGCOL, 0x00DE_AD01),
                    );
                    if use_mtvu {
                        bus.attach_mtvu(VuInterpreterRunner::default)
                            .expect("attach MTVU");
                    }
                    bus.write32(0xB000_3000, 1 << 3); // PSE = 1
                    bus.write_ctc2(31, 0);
                    if use_mtvu {
                        wait_until_mtvu_blocked_on_gif_ring(
                            &bus,
                            std::time::Duration::from_secs(5),
                        );
                    } else {
                        bus.step_timers(64);
                    }
                    bus.write32(0xB000_3000, 1); // RST = 1
                    assert!(!bus.gif.is_paused());
                    assert_eq!(bus.gs.internal_write_count, 0);
                    // Stop VU1 cleanly before stepping timers so synchronous mode doesn't keep
                    // issuing post-reset iterations of the 150-kick loop after RST=1.
                    bus.write_ctc2(28, 0x0100);
                    bus.step_timers(1024);
                    if use_mtvu {
                        assert_eq!(bus.pending_mtvu_error, None);
                        let _ = bus.detach_mtvu();
                    }
                    (
                        bus.gs.internal_reg(gs_reg::FOGCOL),
                        bus.gs.internal_write_count,
                    )
                };
                assert_eq!(run_reset(true), run_reset(false));
                assert_eq!(run_reset(true), (0, 0));
            },
        );
    }

    /// Blocker #3B no-progress guard test: when `GIF` cannot drain `MtvuGifRing` (due to
    /// `GS_CSR.SIGNAL` stall or `GIF` pause + `MSKPATH3`), `try_sync_mtvu` must return a
    /// diagnostic [`MtvuNoProgressError`] instead of spinning indefinitely, and teardown must join
    /// Thread 2 cleanly.
    #[test]
    fn mtvu_no_progress_guard_returns_diagnostic_error_under_signal_stall_and_mskpath3() {
        run_with_hard_timeout(
            std::time::Duration::from_secs(15),
            "mtvu_no_progress_signal_and_mskpath3",
            || {
                // Case 1: `GS_CSR.SIGNAL` already set -> second `SIGNAL` at QWC 1 of PATH1 stalls
                // `GifUnit` while `MtvuGifRing` saturates.
                {
                    let mut bus = Bus::new();
                    assert!(bus.gs.write_internal_reg(
                        gs_reg::SIGNAL,
                        (0xFFu64 << 32) | 0x5A,
                        &mut bus.intc
                    ));
                    assert!(bus.gs.signal_stalled());
                    load_synthetic_large_path1_vu1_program(
                        &mut bus,
                        150,
                        ad_reg(gs_reg::SIGNAL, (0xFFu64 << 32) | 0xA5),
                        ad_reg(gs_reg::FOGCOL, 0x0011_2233),
                    );
                    bus.attach_mtvu(VuInterpreterRunner::default)
                        .expect("attach MTVU");
                    bus.write_ctc2(31, 0);
                    wait_until_mtvu_blocked_on_gif_ring(&bus, std::time::Duration::from_secs(5));
                    let err = bus.try_sync_mtvu().expect_err(
                        "SIGNAL stall + saturated MtvuGifRing must return diagnostic error",
                    );
                    assert_eq!(err.phase, MtvuWaitPhase::SyncAck);
                    assert!(err.gif_ring_non_empty);
                    assert!(err.no_progress_rounds > 0);
                    assert!(
                        err.worker_blocked_on_gif_ring
                            || err.no_progress_rounds >= MAX_UNBLOCKED_NO_PROGRESS_ROUNDS
                    );
                    assert_eq!(bus.take_mtvu_error(), Some(err));
                    drop(bus);
                }

                // Case 2: `GIF_CTRL.PSE = 1` + `MSKPATH3(1)` + saturated `MtvuGifRing`.
                {
                    let mut bus = Bus::new();
                    load_synthetic_large_path1_vu1_program(
                        &mut bus,
                        150,
                        ad_reg(gs_reg::FOGCOL, 0x0044_5566),
                        ad_reg(gs_reg::FOGCOL, 0x0044_5566),
                    );
                    bus.attach_mtvu(VuInterpreterRunner::default)
                        .expect("attach MTVU");
                    bus.write32(0xB000_5000, 0x0600_8000); // VIF1 MSKPATH3(1)
                    bus.try_sync_mtvu().expect("initial MSKPATH3 sync");
                    assert!(bus.gif.m3p_vif1);
                    bus.write32(0xB000_3000, 1 << 3); // GIF_CTRL.PSE = 1
                    bus.write_ctc2(31, 0);
                    wait_until_mtvu_blocked_on_gif_ring(&bus, std::time::Duration::from_secs(5));
                    let err = bus.try_sync_mtvu().expect_err(
                        "paused GIF + MSKPATH3 + saturated ring must return diagnostic error",
                    );
                    assert_eq!(err.phase, MtvuWaitPhase::SyncAck);
                    assert!(err.gif_ring_non_empty);
                    assert_ne!(err.gif_flags & GIF_FLAG_PAUSED, 0);
                    assert_eq!(bus.take_mtvu_error(), Some(err));
                    drop(bus);
                }
            },
        );
    }

    #[test]
    fn mtvu_d2_imt_mskpath3_flusha_tex0_mscalf_tbp0_0x20_red_to_green_parity() {
        run_with_hard_timeout(
            std::time::Duration::from_secs(10),
            "mtvu_d2_imt_mskpath3_flusha_tex0_mscalf_tbp0_0x20_red_to_green_parity",
            || {
                let run_case = |use_mtvu: bool| -> Vec<u32> {
                    let mut bus = Bus::new();
                    bus.write32(0xB000_E000, 1); // D_CTRL.DMAE = 1

                    // 1. Setup GS render target `FBP=0, FBW=1, PSMCT32` and pre-fill texture
                    //    `TBP0=0x20` (`16x16` PSMCT32 = 64 QWC) with RED (`0x8000_00FF`).
                    let red_px: u32 = 0x8000_00FF;
                    let green_px: u32 = 0x8000_FF00;
                    let write_qwc = |bus: &mut Bus, addr: u32, q: Reg128| {
                        let off = addr as usize;
                        bus.ram[off..off + 16].copy_from_slice(&q.0.to_le_bytes());
                    };
                    let setup_addr = 0x0001_0000u32;
                    let setup_qwcs = [
                        make_giftag_ad(10, false),
                        ad_reg(gs_reg::FRAME_1, 1u64 << 16), // FBP=0, FBW=1, PSMCT32
                        ad_reg(gs_reg::SCISSOR_1, (15u64 << 16) | (15u64 << 48)),
                        ad_reg(gs_reg::XYOFFSET_1, 0),
                        ad_reg(gs_reg::PRMODECONT, 1),
                        ad_reg(gs_reg::TEST_1, 0),
                        ad_reg(gs_reg::CLAMP_1, 0),
                        ad_reg(gs_reg::BITBLTBUF, (0x20u64 << 32) | (1u64 << 48)), // DBP=0x20, DBW=1, PSMCT32
                        ad_reg(gs_reg::TRXPOS, 0),
                        ad_reg(gs_reg::TRXREG, 16u64 | (16u64 << 32)),
                        ad_reg(gs_reg::TRXDIR, 0), // Host -> Local
                        // IMAGE GIFtag: NLOOP=64, EOP=1, FLG=2 (IMAGE)
                        Reg128::from_u64_pair(64u64 | (1u64 << 15) | (2u64 << 58), 0),
                    ];
                    for (i, q) in setup_qwcs.iter().enumerate() {
                        write_qwc(&mut bus, setup_addr + (i as u32) * 16, *q);
                    }
                    let red_qwc = Reg128::from_u32x4(red_px, red_px, red_px, red_px);
                    for i in 0..64u32 {
                        write_qwc(
                            &mut bus,
                            setup_addr + ((setup_qwcs.len() as u32) + i) * 16,
                            red_qwc,
                        );
                    }
                    bus.write32(0xB000_A010, setup_addr);
                    bus.write32(0xB000_A020, (setup_qwcs.len() as u32) + 64);
                    bus.write32(0xB000_A000, chcr_bits::DIR | chcr_bits::STR);
                    for _ in 0..600 {
                        bus.step_timers(4);
                        if !bus.dmac.is_channel_active(crate::bus::dmac::dmac_ch::GIF)
                            && !bus.gif.is_any_path_busy()
                        {
                            break;
                        }
                    }

                    // 2. Load two VU1 microprograms:
                    //    - TPC=0: XGKICK VU1 Data[0] drawing a textured 16x16 SPRITE (`TME=1, FST=1`).
                    //    - TPC=4: XGKICK VU1 Data[16] sending a 41-QWC A+D NOP burst on PATH1.
                    let vu_prog: [(u32, u32); 8] = [
                        (vu_xgkick(0), VU_UPPER_NOP),
                        (VU_LOWER_NOP, VU_UPPER_NOP),
                        (VU_LOWER_NOP, VU_UPPER_NOP_E),
                        (VU_LOWER_NOP, VU_UPPER_NOP),
                        (vu_iaddiu(1, 0, 16), VU_UPPER_NOP),
                        (vu_xgkick(1), VU_UPPER_NOP),
                        (VU_LOWER_NOP, VU_UPPER_NOP_E),
                        (VU_LOWER_NOP, VU_UPPER_NOP),
                    ];
                    for (i, &(lo, hi)) in vu_prog.iter().enumerate() {
                        bus.write64(
                            0xB100_8000 + (i as u32) * 8,
                            u64::from(lo) | (u64::from(hi) << 32),
                        );
                    }
                    let sprite_qwcs = [
                        make_giftag_ad(5, true),
                        // PRIM: SPRITE (6) | TME (1<<4) | FST (1<<8)
                        ad_reg(gs_reg::PRIM, 6u64 | (1u64 << 4) | (1u64 << 8)),
                        ad_reg(gs_reg::UV, 0),
                        ad_reg(gs_reg::XYZ2, 0),
                        ad_reg(
                            gs_reg::UV,
                            ((16u64 << 4) & 0x3FFF) | (((16u64 << 4) & 0x3FFF) << 16),
                        ),
                        ad_reg(
                            gs_reg::XYZ2,
                            ((16u64 << 4) & 0xFFFF) | (((16u64 << 4) & 0xFFFF) << 16),
                        ),
                    ];
                    for (i, q) in sprite_qwcs.iter().enumerate() {
                        bus.write128(0xB100_C000 + (i as u32) * 16, *q);
                    }
                    bus.write128(0xB100_C100, make_giftag_ad(40, true));
                    for i in 1..=40u32 {
                        bus.write128(0xB100_C100 + i * 16, ad_reg(gs_reg::NOP, 0));
                    }

                    if use_mtvu {
                        bus.attach_mtvu(VuInterpreterRunner::default)
                            .expect("attach MTVU");
                    }

                    // 3. Enable `GIF_MODE.IMT = 1` (`0x04`) and mask PATH3 via `VIF1 MSKPATH3(1)`.
                    bus.write32(0xB000_3010, 0x04);
                    bus.write32(0xB000_5000, 0x0600_8000); // MSKPATH3(1)
                    if use_mtvu {
                        bus.sync_mtvu();
                    } else {
                        for _ in 0..16 {
                            bus.step_timers(2);
                        }
                    }
                    assert!(bus.gif.m3p_vif1);

                    // 4. Stage `D2` (`PATH3`) uploading GREEN (`0x8000_FF00`) into `TBP0=0x20`.
                    let green_addr = 0x0002_0000u32;
                    let green_hdr = [
                        make_giftag_ad(4, true), // Packet 1 (EOP=1): BITBLTBUF..TRXDIR
                        ad_reg(gs_reg::BITBLTBUF, (0x20u64 << 32) | (1u64 << 48)),
                        ad_reg(gs_reg::TRXPOS, 0),
                        ad_reg(gs_reg::TRXREG, 16u64 | (16u64 << 32)),
                        ad_reg(gs_reg::TRXDIR, 0),
                        // Packet 2 (EOP=1): IMAGE 16x16 (64 QWC)
                        Reg128::from_u64_pair(64u64 | (1u64 << 15) | (2u64 << 58), 0),
                    ];
                    for (i, q) in green_hdr.iter().enumerate() {
                        write_qwc(&mut bus, green_addr + (i as u32) * 16, *q);
                    }
                    let green_qwc = Reg128::from_u32x4(green_px, green_px, green_px, green_px);
                    for i in 0..64u32 {
                        write_qwc(
                            &mut bus,
                            green_addr + ((green_hdr.len() as u32) + i) * 16,
                            green_qwc,
                        );
                    }

                    // 5. Build `D1` (`VIF1`) packet matching the retail sequence:
                    //    `MSCALF(4)` (41-QWC `PATH1` burst) -> `FLUSH` -> `MSKPATH3(0)` ->
                    //    `96x NOP` -> `MSKPATH3(1)` -> `FLUSHA` -> `DIRECT(3)` [`TEXFLUSH`, `TEX0_1`] ->
                    //    `MSCALF(0)`.
                    //    In sync mode, `FLUSH` waits for the 41-QWC `PATH1` burst to finish before
                    //    `MSKPATH3(0)` unmasks `D2` (`PATH3`), so `D2` uploads GREEN during `96x NOP`
                    //    + `FLUSHA` and `MSCALF(0)` renders GREEN (`0x8000_FF00`).
                    //    Without the `D2` fence, Thread 2's `FLUSH` sees `is_path1_or_path2_busy()==false`,
                    //    pushes `SetMskPath3(false)` + `SetMskPath3(true)` + `Path2(TEX0_1)` +
                    //    `Path1(XGKICK)` behind the draining 41-QWC `PATH1` burst, and `SetMskPath3`
                    //    cancels in zero cycles on Thread 1 so `MSCALF(0)` renders stale RED (`0x8000_00FF`).
                    let mut d1_words: Vec<u32> = vec![
                        0x1500_0004, // MSCALF(4): 41-QWC PATH1 burst
                        0x1100_0000, // FLUSH (waits for PATH1/PATH2 in sync mode)
                        0x0000_0000,
                        0x0000_0000,
                        0x0600_0000, // MSKPATH3(0)
                    ];
                    d1_words.extend(std::iter::repeat_n(0x0000_0000u32, 128)); // 128x NOP delay (32 QWC)
                    d1_words.push(0x0600_8000); // MSKPATH3(1)
                    d1_words.push(0x1300_0000); // FLUSHA
                    d1_words.push(0x5000_0003); // DIRECT(3 QWC)
                                                // Align DIRECT payload to QWC boundary: 1 + 96 + 1 + 1 + 1 = 100 words (25 QWC exact!)
                    assert_eq!(d1_words.len() % 4, 0);
                    // TEX0_1: TBP0=0x20, TBW=1, PSM=0 (PSMCT32), TW=4 (16), TH=4 (16), TCC=1, TFX=1 (DECAL)
                    let tex0_val = 0x20u64
                        | (1u64 << 14)
                        | (4u64 << 26)
                        | (4u64 << 30)
                        | (1u64 << 34)
                        | (1u64 << 35);
                    let direct_qwcs = [
                        make_giftag_ad(2, true),
                        ad_reg(gs_reg::TEXFLUSH, 0),
                        ad_reg(gs_reg::TEX0_1, tex0_val),
                    ];
                    for q in direct_qwcs {
                        d1_words.extend_from_slice(q.u32_lanes());
                    }
                    d1_words.push(0x1500_0000); // MSCALF(0)
                    d1_words.push(0x0000_0000);
                    d1_words.push(0x0000_0000);
                    d1_words.push(0x0000_0000);

                    let d1_addr = 0x0003_0000u32;
                    for (i, &w) in d1_words.iter().enumerate() {
                        let off = d1_addr as usize + i * 4;
                        bus.ram[off..off + 4].copy_from_slice(&w.to_le_bytes());
                    }

                    // Kick `D2` (`PATH3`) first (masked, fills `path3_queue`), then immediately kick `D1`.
                    bus.write32(0xB000_A010, green_addr);
                    bus.write32(0xB000_A020, (green_hdr.len() as u32) + 64);
                    bus.write32(0xB000_A000, chcr_bits::DIR | chcr_bits::STR);
                    bus.step_timers(40); // Let D2 fill PATH3 FIFO while masked

                    bus.write32(0xB000_9010, d1_addr);
                    bus.write32(0xB000_9020, (d1_words.len() / 4) as u32);
                    bus.write32(0xB000_9000, chcr_bits::DIR | chcr_bits::STR);

                    // Step in realistic 64-cycle EE batches (matching EeJit block batching).
                    for _ in 0..400 {
                        bus.step_timers(64);
                        if !bus.dmac.is_channel_active(crate::bus::dmac::dmac_ch::GIF)
                            && !bus.dmac.is_channel_active(crate::bus::dmac::dmac_ch::VIF1)
                            && !bus.gif.is_any_path_busy()
                            && (!use_mtvu || bus.is_mtvu_idle())
                            && !bus.vu1.running
                        {
                            break;
                        }
                    }
                    if use_mtvu {
                        bus.sync_mtvu();
                        let _ = bus.detach_mtvu();
                    }
                    // Read back rendered 16x16 pixels at FBP=0, FBW=1, PSMCT32.
                    let mut pixels = Vec::with_capacity(256);
                    for y in 0..16u32 {
                        for x in 0..16u32 {
                            pixels.push(bus.gs.core.vram.read_pixel_raw(
                                PixelFormat::Psmct32,
                                0,
                                1,
                                x,
                                y,
                            ));
                        }
                    }
                    pixels
                };

                let sync_px = run_case(false);
                let mtvu_px = run_case(true);
                assert!(
                    sync_px.iter().all(|&p| p == 0x8000_FF00),
                    "sync oracle must render GREEN (0x8000_FF00), got first=0x{:08X}",
                    sync_px[0]
                );
                assert_eq!(
                    mtvu_px, sync_px,
                    "MTVU must match sync oracle (GREEN=0x8000_FF00), got mtvu[0]=0x{:08X}",
                    mtvu_px[0]
                );
            },
        );
    }

    #[derive(Debug)]
    struct D2FenceFuzzReport {
        overlap_rounds: u32,
        async_rounds: u32,
        handoff_rounds: u32,
        d2_seeds_entered_fence: u32,
        min_entries_per_d2_seed: u64,
        min_gs_writes_per_seed: usize,
        total_gs_writes_compared: u64,
        failed_seeds: u32,
        gs_log_mismatch_seeds: u32,
        vram_mismatch_seeds: u32,
        mtvu_error_seeds: u32,
        first_failure_detail: Option<String>,
        stats: MtvuStats,
    }

    fn run_mtvu_d2_fence_fuzz_suite(disable_d2_fence: bool) -> D2FenceFuzzReport {
        struct Rng64(u64);
        impl Rng64 {
            fn next(&mut self) -> u64 {
                let mut x = self.0;
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                self.0 = x;
                x
            }
            fn range(&mut self, upper: u32) -> u32 {
                (self.next() % u64::from(upper)) as u32
            }
            fn coin(&mut self) -> bool {
                (self.next() & 1) != 0
            }
        }

        let init_bus = |use_mtvu: bool| -> Bus {
            let mut bus = Bus::new();
            bus.mtvu_disable_d2_fence_for_test = disable_d2_fence;
            bus.write32(0xB000_E000, 1); // D_CTRL.DMAE = 1
            bus.gs.internal_write_log = Some(Vec::new());

            // Setup FBP=0, FBW=1, PSMCT32 and pre-fill TBP0=0x20 (RED) and TBP0=0x30 (BLUE).
            let write_qwc = |b: &mut Bus, addr: u32, q: Reg128| {
                let off = addr as usize;
                b.ram[off..off + 16].copy_from_slice(&q.0.to_le_bytes());
            };
            let setup_addr = 0x0001_0000u32;
            let mut qwcs: Vec<Reg128> = vec![
                make_giftag_ad(10, false),
                ad_reg(gs_reg::FRAME_1, 1u64 << 16),
                ad_reg(gs_reg::SCISSOR_1, (15u64 << 16) | (15u64 << 48)),
                ad_reg(gs_reg::XYOFFSET_1, 0),
                ad_reg(gs_reg::PRMODECONT, 1),
                ad_reg(gs_reg::TEST_1, 0),
                ad_reg(gs_reg::CLAMP_1, 0),
                ad_reg(gs_reg::BITBLTBUF, (0x20u64 << 32) | (1u64 << 48)),
                ad_reg(gs_reg::TRXPOS, 0),
                ad_reg(gs_reg::TRXREG, 16u64 | (16u64 << 32)),
                ad_reg(gs_reg::TRXDIR, 0),
                Reg128::from_u64_pair(64u64 | (2u64 << 58), 0), // EOP=0 IMAGE 16x16
            ];
            let red = Reg128::from_u32x4(0x8000_00FF, 0x8000_00FF, 0x8000_00FF, 0x8000_00FF);
            qwcs.extend(std::iter::repeat_n(red, 64));
            qwcs.extend_from_slice(&[
                make_giftag_ad(4, false),
                ad_reg(gs_reg::BITBLTBUF, (0x30u64 << 32) | (1u64 << 48)),
                ad_reg(gs_reg::TRXPOS, 0),
                ad_reg(gs_reg::TRXREG, 16u64 | (16u64 << 32)),
                ad_reg(gs_reg::TRXDIR, 0),
                Reg128::from_u64_pair(64u64 | (1u64 << 15) | (2u64 << 58), 0), // EOP=1 IMAGE 16x16
            ]);
            let blue = Reg128::from_u32x4(0x80FF_0000, 0x80FF_0000, 0x80FF_0000, 0x80FF_0000);
            qwcs.extend(std::iter::repeat_n(blue, 64));
            for (i, q) in qwcs.iter().enumerate() {
                write_qwc(&mut bus, setup_addr + (i as u32) * 16, *q);
            }
            bus.write32(0xB000_A010, setup_addr);
            bus.write32(0xB000_A020, qwcs.len() as u32);
            bus.write32(0xB000_A000, chcr_bits::DIR | chcr_bits::STR);
            for _ in 0..800 {
                bus.step_timers(4);
                if !bus.dmac.is_channel_active(crate::bus::dmac::dmac_ch::GIF)
                    && !bus.gif.is_any_path_busy()
                {
                    break;
                }
            }

            // VU1 microprograms:
            // - TPC=0: XGKICK Data[0] (textured 16x16 sprite draw)
            // - TPC=4: XGKICK Data[16] (variable-length A+D burst written per round)
            let vu_prog: [(u32, u32); 8] = [
                (vu_xgkick(0), VU_UPPER_NOP),
                (VU_LOWER_NOP, VU_UPPER_NOP),
                (VU_LOWER_NOP, VU_UPPER_NOP_E),
                (VU_LOWER_NOP, VU_UPPER_NOP),
                (vu_iaddiu(1, 0, 16), VU_UPPER_NOP),
                (vu_xgkick(1), VU_UPPER_NOP),
                (VU_LOWER_NOP, VU_UPPER_NOP_E),
                (VU_LOWER_NOP, VU_UPPER_NOP),
            ];
            for (i, &(lo, hi)) in vu_prog.iter().enumerate() {
                bus.write64(
                    0xB100_8000 + (i as u32) * 8,
                    u64::from(lo) | (u64::from(hi) << 32),
                );
            }
            let sprite_qwcs = [
                make_giftag_ad(5, true),
                ad_reg(gs_reg::PRIM, 6u64 | (1u64 << 4) | (1u64 << 8)),
                ad_reg(gs_reg::UV, 0),
                ad_reg(gs_reg::XYZ2, 0),
                ad_reg(
                    gs_reg::UV,
                    ((16u64 << 4) & 0x3FFF) | (((16u64 << 4) & 0x3FFF) << 16),
                ),
                ad_reg(
                    gs_reg::XYZ2,
                    ((16u64 << 4) & 0xFFFF) | (((16u64 << 4) & 0xFFFF) << 16),
                ),
            ];
            for (i, q) in sprite_qwcs.iter().enumerate() {
                bus.write128(0xB100_C000 + (i as u32) * 16, *q);
            }

            if use_mtvu {
                bus.attach_mtvu(VuInterpreterRunner::default)
                    .expect("attach MTVU");
            }
            bus
        };

        let drain_to_idle = |bus: &mut Bus, use_mtvu: bool, batch_cyc: u32| {
            for _ in 0..1200 {
                bus.step_timers(batch_cyc);
                if !bus.dmac.is_channel_active(crate::bus::dmac::dmac_ch::GIF)
                    && !bus.dmac.is_channel_active(crate::bus::dmac::dmac_ch::VIF1)
                    && !bus.gif.is_any_path_busy()
                    && !bus.vu1.running
                    && bus.vif1.is_idle()
                    && !bus.vif1.is_waiting_on_gif()
                    && (!use_mtvu || (bus.is_mtvu_idle() && !bus.is_mtvu_d2_fenced()))
                {
                    break;
                }
            }
            if use_mtvu {
                bus.sync_mtvu();
            }
        };

        let read_surface_16x16 = |bus: &Bus, bp: u32| -> Vec<u32> {
            let mut out = Vec::with_capacity(256);
            for y in 0..16u32 {
                for x in 0..16u32 {
                    out.push(
                        bus.gs
                            .core
                            .vram
                            .read_pixel_raw(PixelFormat::Psmct32, bp, 1, x, y),
                    );
                }
            }
            out
        };

        let mut sync_bus = init_bus(false);
        let mut mtvu_bus = init_bus(true);
        let mut rng = Rng64(0x5A17_D2F3_C0DE_0001);

        let mut overlap_rounds = 0u32;
        let mut async_rounds = 0u32;
        let mut handoff_rounds = 0u32;
        let mut d2_seeds_entered_fence = 0u32;
        let mut min_entries_per_d2_seed = u64::MAX;
        let mut min_gs_writes_per_seed = usize::MAX;
        let mut total_gs_writes_compared = 0u64;
        let mut failed_seeds = 0u32;
        let mut gs_log_mismatch_seeds = 0u32;
        let mut vram_mismatch_seeds = 0u32;
        let mut mtvu_error_seeds = 0u32;
        let mut first_failure_detail: Option<String> = None;

        for round in 0..64u32 {
            if let Some(ref mut log) = sync_bus.gs.internal_write_log {
                log.clear();
            }
            if let Some(ref mut log) = mtvu_bus.gs.internal_write_log {
                log.clear();
            }
            let entries_before = mtvu_bus.mtvu_stats().map_or(0, |s| s.d2_fence_entries);

            let pattern = round % 4; // 0,1 = overlap D2+D1; 2 = pure async D1; 3 = pre-fence PATH1 handoff + D2
            let burst_len = 1 + rng.range(10); // 1..=10 A+D regs in VU1 Data[16]
            let burst_fog = 0x0010_0000u64 | u64::from(round << 8) | (rng.next() & 0xFF);
            let batch_cyc = [4u32, 16, 32, 64][rng.range(4) as usize];

            // Program VU1 Data[16] identically on both buses (while idle/async).
            let burst_tag = make_giftag_ad(burst_len as u16, true);
            sync_bus.write128(0xB100_C100, burst_tag);
            mtvu_bus.write128(0xB100_C100, burst_tag);
            for i in 1..=burst_len {
                let q = ad_reg(gs_reg::FOGCOL, burst_fog.wrapping_add(u64::from(i)));
                sync_bus.write128(0xB100_C100 + i * 16, q);
                mtvu_bus.write128(0xB100_C100 + i * 16, q);
            }

            if pattern == 2 {
                // Pattern B: Pure async `D1` while `D2` is completely idle (verifies clean fence exit!).
                async_rounds += 1;
                assert!(
                    !mtvu_bus.is_mtvu_d2_fenced(),
                    "round {round}: fence must have exited cleanly before pure-async D1 round"
                );
                let tbp = if rng.coin() { 0x20u64 } else { 0x30u64 };
                let tex0 =
                    tbp | (1u64 << 14) | (4u64 << 26) | (4u64 << 30) | (1u64 << 34) | (1u64 << 35);
                let use_directhl = rng.coin();
                let use_mscalf = rng.coin();
                let use_flusha = rng.coin();
                let fog_p2 = 0x0020_0000u64 | u64::from(round);

                let mut d1_words: Vec<u32> = Vec::new();
                d1_words.push(if use_mscalf { 0x1500_0004 } else { 0x1400_0004 });
                d1_words.push(if use_flusha { 0x1300_0000 } else { 0x1100_0000 });
                if rng.coin() {
                    d1_words.push(0x0600_8000); // MSKPATH3(1)
                    d1_words.push(0x0600_0000); // MSKPATH3(0)
                }
                while ((d1_words.len() + 1) & 3) != 0 {
                    d1_words.push(0);
                }
                d1_words.push(if use_directhl {
                    0x5100_0004
                } else {
                    0x5000_0004
                });
                for q in [
                    make_giftag_ad(3, true),
                    ad_reg(gs_reg::TEXFLUSH, 0),
                    ad_reg(gs_reg::TEX0_1, tex0),
                    ad_reg(gs_reg::FOGCOL, fog_p2),
                ] {
                    d1_words.extend_from_slice(q.u32_lanes());
                }
                // Separate PATH2 `DIRECT`/`DIRECTHL` from the following VU1 `XGKICK` via
                // either `MSCALF(0)` or `FLUSH` + `MSCAL(0)` so `PATH2 -> PATH1` ordering
                // is deterministic on hardware (and exercises both `MSCAL` and `MSCALF`).
                if rng.coin() {
                    d1_words.push(0x1500_0000); // MSCALF(0)
                } else {
                    d1_words.push(0x1100_0000); // FLUSH
                    d1_words.push(0x1400_0000); // MSCAL(0)
                }
                while (d1_words.len() & 3) != 0 {
                    d1_words.push(0);
                }

                let d1_addr = 0x0003_0000u32;
                for (i, &w) in d1_words.iter().enumerate() {
                    let off = d1_addr as usize + i * 4;
                    let bytes = w.to_le_bytes();
                    sync_bus.ram[off..off + 4].copy_from_slice(&bytes);
                    mtvu_bus.ram[off..off + 4].copy_from_slice(&bytes);
                }
                for bus in [&mut sync_bus, &mut mtvu_bus] {
                    bus.write32(0xB000_9010, d1_addr);
                    bus.write32(0xB000_9020, (d1_words.len() / 4) as u32);
                    bus.write32(0xB000_9000, chcr_bits::DIR | chcr_bits::STR);
                }
                drain_to_idle(&mut sync_bus, false, batch_cyc);
                drain_to_idle(&mut mtvu_bus, true, batch_cyc);
            } else if pattern == 3 {
                // Pattern C: Pre-fence `D1` `XGKICK` active in `path1_queue` when masked `D2`
                // starts (exercises `enter_mtvu_d2_fence` + `GifUnit` `path1_queue` ->
                // `path1_queued_addr` promotion while fenced!).
                handoff_rounds += 1;
                let target_tbp = if rng.coin() { 0x20u64 } else { 0x30u64 };
                let px_color = 0x8000_0000u32
                    | ((round.wrapping_mul(37) & 0xFF) << 16)
                    | ((round.wrapping_mul(73) & 0xFF) << 8)
                    | ((round.wrapping_mul(19) + 1) & 0xFF);
                let px_qwc = Reg128::from_u32x4(px_color, px_color, px_color, px_color);
                let imt_bit = if rng.coin() { 0x04u32 } else { 0x00u32 };

                // Mask PATH3 and set GIF_MODE identically before starting pre-fence PATH1.
                for bus in [&mut sync_bus, &mut mtvu_bus] {
                    bus.write32(0xB000_3010, imt_bit);
                    bus.write32(0xB000_5000, 0x0600_8000); // MSKPATH3(1)
                }
                mtvu_bus.sync_mtvu();
                for _ in 0..8 {
                    sync_bus.step_timers(2);
                }

                // Build D2 payload uploading `px_color` to `target_tbp`.
                let d2_addr = 0x0002_0000u32;
                let mut d2_qwcs = vec![
                    make_giftag_ad(4, true),
                    ad_reg(gs_reg::BITBLTBUF, (target_tbp << 32) | (1u64 << 48)),
                    ad_reg(gs_reg::TRXPOS, 0),
                    ad_reg(gs_reg::TRXREG, 16u64 | (16u64 << 32)),
                    ad_reg(gs_reg::TRXDIR, 0),
                    Reg128::from_u64_pair(64u64 | (1u64 << 15) | (2u64 << 58), 0),
                ];
                d2_qwcs.extend(std::iter::repeat_n(px_qwc, 64));
                for (i, q) in d2_qwcs.iter().enumerate() {
                    let off = d2_addr as usize + i * 16;
                    let bytes = q.0.to_le_bytes();
                    sync_bus.ram[off..off + 16].copy_from_slice(&bytes);
                    mtvu_bus.ram[off..off + 16].copy_from_slice(&bytes);
                }

                // Trigger pre-fence `VU1` `XGKICK` (TPC=4, <= 11 QWCs -> fits inside `path1_queue`)
                // then immediately arm `D2` (`enter_mtvu_d2_fence` while `path1_queue` is busy!),
                // then immediately send `D1` with `FLUSH -> MSKPATH3(0) -> FLUSHA -> DIRECT -> MSCALF(0)`.
                let tex0 = target_tbp
                    | (1u64 << 14)
                    | (4u64 << 26)
                    | (4u64 << 30)
                    | (1u64 << 34)
                    | (1u64 << 35);
                let mut d1_words: Vec<u32> = vec![
                    0x1100_0000, // FLUSH
                    0x0600_0000, // MSKPATH3(0)
                    0x1300_0000, // FLUSHA
                    0x5000_0003, // DIRECT(3)
                ];
                for q in [
                    make_giftag_ad(2, true),
                    ad_reg(gs_reg::TEXFLUSH, 0),
                    ad_reg(gs_reg::TEX0_1, tex0),
                ] {
                    d1_words.extend_from_slice(q.u32_lanes());
                }
                d1_words.extend_from_slice(&[0x1500_0000, 0, 0, 0]); // MSCALF(0)
                let d1_addr = 0x0003_0000u32;
                for (i, &w) in d1_words.iter().enumerate() {
                    let off = d1_addr as usize + i * 4;
                    let bytes = w.to_le_bytes();
                    sync_bus.ram[off..off + 4].copy_from_slice(&bytes);
                    mtvu_bus.ram[off..off + 4].copy_from_slice(&bytes);
                }

                for bus in [&mut sync_bus, &mut mtvu_bus] {
                    bus.write_ctc2(31, 4); // Start pre-fence PATH1 burst
                    bus.step_timers(4);
                    bus.write32(0xB000_A010, d2_addr);
                    bus.write32(0xB000_A020, d2_qwcs.len() as u32);
                    bus.write32(0xB000_A000, chcr_bits::DIR | chcr_bits::STR);
                    bus.write32(0xB000_9010, d1_addr);
                    bus.write32(0xB000_9020, (d1_words.len() / 4) as u32);
                    bus.write32(0xB000_9000, chcr_bits::DIR | chcr_bits::STR);
                }
                drain_to_idle(&mut sync_bus, false, batch_cyc);
                drain_to_idle(&mut mtvu_bus, true, batch_cyc);
            } else {
                // Pattern A: Randomized overlapping `D2` (`PATH3`) + `D1` (`VIF1`/`VU1`)
                // across random `IMT`, `M3R`, `PSE`, `MSKPATH3`, `FLUSH`/`FLUSHA`,
                // `DIRECT`/`DIRECTHL`, `MSCAL`/`MSCALF`, and `NOP` delays.
                overlap_rounds += 1;
                let imt = rng.coin();
                let start_m3r = rng.coin();
                let start_m3p = rng.coin();
                let do_pse = rng.range(4) == 0;
                let target_tbp = if rng.coin() { 0x20u64 } else { 0x30u64 };
                let split_eop = rng.coin();
                let px_color = 0x8000_0000u32 | ((rng.next() as u32) & 0x00FF_FFFF);
                let px_qwc = Reg128::from_u32x4(px_color, px_color, px_color, px_color);
                let d2_fog = 0x0030_0000u64 | u64::from(round);

                let gif_mode_init =
                    (if imt { 0x04u32 } else { 0 }) | (if start_m3r { 0x01 } else { 0 });
                for bus in [&mut sync_bus, &mut mtvu_bus] {
                    bus.write32(0xB000_3010, gif_mode_init);
                    bus.write32(
                        0xB000_5000,
                        if start_m3p { 0x0600_8000 } else { 0x0600_0000 },
                    );
                }
                mtvu_bus.sync_mtvu();
                for _ in 0..8 {
                    sync_bus.step_timers(2);
                }

                // Build D2 payload (5-reg A+D setup + 16x16 IMAGE).
                let d2_addr = 0x0002_0000u32;
                let mut d2_qwcs = vec![
                    make_giftag_ad(5, split_eop),
                    ad_reg(gs_reg::FOGCOL, d2_fog),
                    ad_reg(gs_reg::BITBLTBUF, (target_tbp << 32) | (1u64 << 48)),
                    ad_reg(gs_reg::TRXPOS, 0),
                    ad_reg(gs_reg::TRXREG, 16u64 | (16u64 << 32)),
                    ad_reg(gs_reg::TRXDIR, 0),
                    Reg128::from_u64_pair(64u64 | (1u64 << 15) | (2u64 << 58), 0),
                ];
                d2_qwcs.extend(std::iter::repeat_n(px_qwc, 64));
                for (i, q) in d2_qwcs.iter().enumerate() {
                    let off = d2_addr as usize + i * 16;
                    let bytes = q.0.to_le_bytes();
                    sync_bus.ram[off..off + 16].copy_from_slice(&bytes);
                    mtvu_bus.ram[off..off + 16].copy_from_slice(&bytes);
                }

                // Build randomized D1 chain.
                let mut d1_words: Vec<u32> = Vec::new();
                if rng.coin() {
                    d1_words.push(if rng.coin() { 0x1500_0004 } else { 0x1400_0004 });
                    d1_words.push(if rng.coin() { 0x1100_0000 } else { 0x1300_0000 });
                }
                let toggles = 1 + rng.range(3);
                for _ in 0..toggles {
                    let mask = rng.coin();
                    d1_words.push(if mask { 0x0600_8000 } else { 0x0600_0000 });
                    let nops = rng.range(24) as usize;
                    d1_words.extend(std::iter::repeat_n(0u32, nops));
                    if rng.coin() {
                        d1_words.push(if rng.coin() { 0x1300_0000 } else { 0x1100_0000 });
                    }
                }
                // Unmask PATH3 via VIF1 + optional delay + FLUSHA so D2 finishes cleanly
                // before final DIRECT(TEX0_1) + MSCALF(0) sprite draw.
                d1_words.push(0x0600_0000); // MSKPATH3(0)
                let tail_nops = rng.range(32) as usize;
                d1_words.extend(std::iter::repeat_n(0u32, tail_nops));
                if rng.coin() {
                    d1_words.push(0x0600_8000); // Re-mask briefly to test FLUSHA with masked D2
                    d1_words.push(0x1300_0000); // FLUSHA
                    d1_words.push(0x0600_0000); // Unmask again
                }
                d1_words.push(0x1300_0000); // FLUSHA
                while ((d1_words.len() + 1) & 3) != 0 {
                    d1_words.push(0);
                }
                let direct_cmd = if rng.coin() { 0x5100_0003 } else { 0x5000_0003 };
                d1_words.push(direct_cmd);
                let tex0 = target_tbp
                    | (1u64 << 14)
                    | (4u64 << 26)
                    | (4u64 << 30)
                    | (1u64 << 34)
                    | (1u64 << 35);
                for q in [
                    make_giftag_ad(2, true),
                    ad_reg(gs_reg::TEXFLUSH, 0),
                    ad_reg(gs_reg::TEX0_1, tex0),
                ] {
                    d1_words.extend_from_slice(q.u32_lanes());
                }
                // Separate PATH2 `DIRECT`/`DIRECTHL` from the following VU1 `XGKICK` via
                // either `MSCALF(0)` or `FLUSH` + `MSCAL(0)` so `PATH2 -> PATH1` ordering
                // is deterministic on hardware (and exercises both `MSCAL` and `MSCALF`).
                if rng.coin() {
                    d1_words.push(0x1500_0000); // MSCALF(0)
                } else {
                    d1_words.push(0x1100_0000); // FLUSH
                    d1_words.push(0x1400_0000); // MSCAL(0)
                }
                while (d1_words.len() & 3) != 0 {
                    d1_words.push(0);
                }

                let d1_addr = 0x0003_0000u32;
                for (i, &w) in d1_words.iter().enumerate() {
                    let off = d1_addr as usize + i * 4;
                    let bytes = w.to_le_bytes();
                    sync_bus.ram[off..off + 4].copy_from_slice(&bytes);
                    mtvu_bus.ram[off..off + 4].copy_from_slice(&bytes);
                }

                let head_start = rng.range(48);
                let pause_len = 4 + rng.range(24);
                for bus in [&mut sync_bus, &mut mtvu_bus] {
                    bus.write32(0xB000_A010, d2_addr);
                    bus.write32(0xB000_A020, d2_qwcs.len() as u32);
                    bus.write32(0xB000_A000, chcr_bits::DIR | chcr_bits::STR);
                    if head_start > 0 {
                        bus.step_timers(head_start);
                    }
                    bus.write32(0xB000_9010, d1_addr);
                    bus.write32(0xB000_9020, (d1_words.len() / 4) as u32);
                    bus.write32(0xB000_9000, chcr_bits::DIR | chcr_bits::STR);
                    if do_pse {
                        bus.step_timers(12);
                        bus.write32(0xB000_3000, 1 << 3); // GIF_CTRL.PSE = 1
                        bus.step_timers(pause_len);
                        bus.write32(0xB000_3000, 0); // GIF_CTRL.PSE = 0
                    }
                    if start_m3r {
                        bus.step_timers(24);
                        // Clear M3R while keeping IMT setting so D2 completes.
                        bus.write32(0xB000_3010, if imt { 0x04 } else { 0 });
                    }
                }
                drain_to_idle(&mut sync_bus, false, batch_cyc);
                drain_to_idle(&mut mtvu_bus, true, batch_cyc);
            }

            let entries_after = mtvu_bus.mtvu_stats().map_or(0, |s| s.d2_fence_entries);
            if pattern != 2 {
                let delta = entries_after.saturating_sub(entries_before);
                min_entries_per_d2_seed = min_entries_per_d2_seed.min(delta);
                if delta >= 1 {
                    d2_seeds_entered_fence += 1;
                }
            }

            let sync_writes = sync_bus.gs.internal_write_log.as_ref().map_or(0, Vec::len);
            min_gs_writes_per_seed = min_gs_writes_per_seed.min(sync_writes);
            total_gs_writes_compared = total_gs_writes_compared.saturating_add(sync_writes as u64);

            let mut seed_failed = false;
            if let Some(err) = mtvu_bus.take_mtvu_error() {
                seed_failed = true;
                mtvu_error_seeds += 1;
                if first_failure_detail.is_none() {
                    first_failure_detail = Some(format!(
                        "round {round} (pattern={pattern}): MTVU error {err}"
                    ));
                }
            }
            if mtvu_bus.gs.internal_write_log != sync_bus.gs.internal_write_log {
                seed_failed = true;
                gs_log_mismatch_seeds += 1;
                if first_failure_detail.is_none() {
                    first_failure_detail = Some(format!(
                        "round {round} (pattern={pattern}): GS internal register write sequence diverged (sync={} vs mtvu={})",
                        sync_writes,
                        mtvu_bus
                            .gs
                            .internal_write_log
                            .as_ref()
                            .map_or(0, Vec::len)
                    ));
                }
            }
            let mut any_vram_mismatch = false;
            for (label, bp) in [("FBP=0", 0u32), ("TBP0=0x20", 0x20), ("TBP0=0x30", 0x30)] {
                if read_surface_16x16(&mtvu_bus, bp) != read_surface_16x16(&sync_bus, bp) {
                    any_vram_mismatch = true;
                    if first_failure_detail.is_none() {
                        first_failure_detail = Some(format!(
                            "round {round} (pattern={pattern}): VRAM surface {label} diverged"
                        ));
                    }
                }
            }
            if any_vram_mismatch {
                seed_failed = true;
                vram_mismatch_seeds += 1;
            }
            if seed_failed {
                failed_seeds += 1;
            }
        }

        let stats = mtvu_bus.detach_mtvu().expect("MTVU stats");
        D2FenceFuzzReport {
            overlap_rounds,
            async_rounds,
            handoff_rounds,
            d2_seeds_entered_fence,
            min_entries_per_d2_seed: if min_entries_per_d2_seed == u64::MAX {
                0
            } else {
                min_entries_per_d2_seed
            },
            min_gs_writes_per_seed: if min_gs_writes_per_seed == usize::MAX {
                0
            } else {
                min_gs_writes_per_seed
            },
            total_gs_writes_compared,
            failed_seeds,
            gs_log_mismatch_seeds,
            vram_mismatch_seeds,
            mtvu_error_seeds,
            first_failure_detail,
            stats,
        }
    }

    /// Deterministic seeded differential fuzz test (Sync vs `MTVU`) exercising 64 randomized rounds
    /// across `D1` chains (`DIRECT`/`DIRECTHL`, `MSKPATH3` toggles, `FLUSH`/`FLUSHA`,
    /// `MSCAL`/`MSCALF`, `NOP` delays) × `D2` uploads (`A+D` + `IMAGE` to `TBP0=0x20`/`0x30`) ×
    /// `GIF_MODE` (`IMT`/`M3R`) and `GIF_CTRL.PSE` pauses, plus pure-async `D1` rounds after
    /// quiescent fence exit and pre-fence `path1_queue` handoff rounds.
    ///
    /// Enforces non-vacuity (`>= 1` fence entry on every `D2` seed, minimum GS register writes
    /// compared per seed and in total) and asserts exact parity of BOTH final VRAM (`FBP=0`,
    /// `TBP0=0x20`, `TBP0=0x30`) AND the full ordered GS internal register write sequence.
    #[test]
    fn mtvu_d2_fence_seeded_differential_fuzz_matches_sync_vram_and_gs_writes() {
        run_with_hard_timeout(
            std::time::Duration::from_secs(15),
            "mtvu_d2_fence_seeded_differential_fuzz",
            || {
                let report = run_mtvu_d2_fence_fuzz_suite(false);
                assert_eq!(
                    report.failed_seeds, 0,
                    "D2-fenced MTVU fuzz failed on {}/64 seeds (first: {:?})",
                    report.failed_seeds, report.first_failure_detail
                );
                assert_eq!(report.overlap_rounds, 32);
                assert_eq!(report.async_rounds, 16);
                assert_eq!(report.handoff_rounds, 16);
                assert_eq!(
                    report.d2_seeds_entered_fence, 48,
                    "every one of the 48 D2 seeds must enter the D2 fence"
                );
                assert!(
                    report.min_entries_per_d2_seed >= 1,
                    "non-vacuity: expected >= 1 fence entry per D2 seed, got {}",
                    report.min_entries_per_d2_seed
                );
                assert!(
                    report.min_gs_writes_per_seed >= 9,
                    "non-vacuity: expected >= 9 GS register writes compared per seed, got {}",
                    report.min_gs_writes_per_seed
                );
                assert!(
                    report.total_gs_writes_compared >= 5_000,
                    "non-vacuity: expected >= 5,000 total GS register writes compared, got {}",
                    report.total_gs_writes_compared
                );
                assert!(report.stats.d2_fence_entries >= 48);
                assert_eq!(report.stats.d2_fence_exits, report.stats.d2_fence_entries);
                assert!(report.stats.d2_fenced_cycles > 0);
                assert!(
                    report.stats.cmds_pushed > 0,
                    "pure-async rounds must have routed D1 commands to Thread 2"
                );
            },
        );
    }

    /// Deterministic mutation check proving the 64-seed differential fuzz suite is non-vacuous:
    /// disabling the `D2` fence on the test path (`mtvu_disable_d2_fence_for_test = true`) must
    /// cause the fuzz suite to detect ordering/VRAM mismatches on `N > 0` seeds.
    #[test]
    fn mtvu_d2_fence_fuzz_mutation_check_detects_disabled_fence() {
        run_with_hard_timeout(
            std::time::Duration::from_secs(15),
            "mtvu_d2_fence_fuzz_mutation_check",
            || {
                let report = run_mtvu_d2_fence_fuzz_suite(true);
                assert_eq!(
                    report.stats.d2_fence_entries, 0,
                    "mutation check must execute with D2 fence disabled"
                );
                assert!(
                    report.total_gs_writes_compared >= 5_000,
                    "mutation check must compare >= 5,000 GS register writes, got {}",
                    report.total_gs_writes_compared
                );
                assert!(
                    report.failed_seeds > 0,
                    "mutation check failed: fuzz suite must detect N > 0 failing seeds when D2 fence is disabled (gs_log={}, vram={}, err={})",
                    report.gs_log_mismatch_seeds,
                    report.vram_mismatch_seeds,
                    report.mtvu_error_seeds
                );
                // Keep exact breakdown inspected cleanly via debug assertions on non-zero failure cause.
                assert!(
                    report.gs_log_mismatch_seeds > 0
                        || report.vram_mismatch_seeds > 0
                        || report.mtvu_error_seeds > 0
                );
            },
        );
    }

    /// Rapid fence enter/exit stress test: exercises `2,000` `D2` fence enter -> quiescent exit
    /// (`RestoreState` -> `RestoreStateAck`) cycles interleaved with `500` async `MSCAL` + `Sync`
    /// (`SyncDone`) round-trips, PLUS abrupt `Drop` and `detach_mtvu()` while fenced.
    #[test]
    fn mtvu_d2_fence_rapid_toggle_restore_sync_and_drop_stress() {
        run_with_hard_timeout(
            std::time::Duration::from_secs(15),
            "mtvu_d2_fence_rapid_toggle_restore_sync_and_drop_stress",
            || {
                let mut bus = Bus::new();
                bus.write32(0xB000_E000, 1); // D_CTRL.DMAE = 1

                // Minimal VU1 program at TPC=0: XGKICK Data[0] (2-QWC A+D FOGCOL packet), halt.
                let vu_prog: [(u32, u32); 4] = [
                    (vu_xgkick(0), VU_UPPER_NOP),
                    (VU_LOWER_NOP, VU_UPPER_NOP),
                    (VU_LOWER_NOP, VU_UPPER_NOP_E),
                    (VU_LOWER_NOP, VU_UPPER_NOP),
                ];
                for (i, &(lo, hi)) in vu_prog.iter().enumerate() {
                    bus.write64(
                        0xB100_8000 + (i as u32) * 8,
                        u64::from(lo) | (u64::from(hi) << 32),
                    );
                }
                bus.write128(0xB100_C000, make_giftag_ad(1, true));
                bus.write128(0xB100_C010, ad_reg(gs_reg::FOGCOL, 0x00AA_BBCC));

                bus.attach_mtvu(VuInterpreterRunner::default)
                    .expect("attach MTVU");

                let d2_addr = 0x0002_0000u32;
                let tag = make_giftag_ad(1, true);
                bus.ram[d2_addr as usize..d2_addr as usize + 16]
                    .copy_from_slice(&tag.0.to_le_bytes());

                const TOGGLES: u64 = 2_000;
                for iter in 0..TOGGLES {
                    let fog_val = (iter & 0x00FF_FFFF) | 0x0001_0000;
                    let q = ad_reg(gs_reg::FOGCOL, fog_val);
                    bus.ram[d2_addr as usize + 16..d2_addr as usize + 32]
                        .copy_from_slice(&q.0.to_le_bytes());

                    // 1. Kick 2-QWC D2 transfer -> enters D2 fence immediately.
                    bus.write32(0xB000_A010, d2_addr);
                    bus.write32(0xB000_A020, 2);
                    bus.write32(0xB000_A000, chcr_bits::DIR | chcr_bits::STR);
                    assert!(
                        bus.is_mtvu_d2_fenced(),
                        "iter {iter}: D2 start must enter D2 fence"
                    );

                    // 2. Step until quiescent -> exits D2 fence via RestoreState -> RestoreStateAck.
                    for _ in 0..32 {
                        bus.step_timers(4);
                        if !bus.is_mtvu_d2_fenced() {
                            break;
                        }
                    }
                    assert!(
                        !bus.is_mtvu_d2_fenced(),
                        "iter {iter}: fence must exit cleanly on quiescence"
                    );
                    assert_eq!(bus.gs.internal_reg(gs_reg::FOGCOL), fog_val);

                    // 3. Every 4th toggle, run async D1 MSCAL on Thread 2 + Sync (SyncDone)
                    //    so SyncDone and RestoreStateAck interleave continuously on `ack_rx`.
                    if (iter & 3) == 0 {
                        let async_fog = 0x0080_0000 | (iter & 0xFFFF);
                        bus.write128(0xB100_C010, ad_reg(gs_reg::FOGCOL, async_fog));
                        bus.write32(0xB000_5000, 0x1400_0000); // VIF1 MSCAL(0)
                        bus.sync_mtvu();
                        assert_eq!(bus.gs.internal_reg(gs_reg::FOGCOL), async_fog);
                    }
                    assert_eq!(bus.pending_mtvu_error, None);
                }

                let stats = bus.detach_mtvu().expect("stress stats");
                assert_eq!(stats.d2_fence_entries, TOGGLES);
                assert_eq!(stats.d2_fence_exits, TOGGLES);
                assert!(stats.sync_total >= TOGGLES / 4);
                assert!(stats.d2_fenced_cycles > 0);
                assert!(stats.d2_fence_enter_ns > 0);
                assert!(stats.d2_fence_exit_ns > 0);
                assert!(stats.d2_fence_exit_ns < stats.sync_wait_ns);
                assert!(stats.d2_fence_avg_enter_ns() > 0.0);
                assert!(stats.d2_fence_avg_exit_ns() > 0.0);

                // Sub-test 2: Abrupt `Drop` while actively inside the D2 fence (zero deadlock).
                {
                    let mut drop_bus = Bus::new();
                    drop_bus.write32(0xB000_E000, 1);
                    drop_bus
                        .attach_mtvu(VuInterpreterRunner::default)
                        .expect("attach MTVU");
                    drop_bus.ram[d2_addr as usize..d2_addr as usize + 16]
                        .copy_from_slice(&make_giftag_ad(64, true).0.to_le_bytes());
                    drop_bus.write32(0xB000_A010, d2_addr);
                    drop_bus.write32(0xB000_A020, 65);
                    drop_bus.write32(0xB000_A000, chcr_bits::DIR | chcr_bits::STR);
                    drop_bus.step_timers(8);
                    assert!(drop_bus.is_mtvu_d2_fenced());
                    drop(drop_bus);
                }

                // Sub-test 3: Explicit `detach_mtvu()` while actively inside the D2 fence.
                {
                    let mut detach_bus = Bus::new();
                    detach_bus.write32(0xB000_E000, 1);
                    detach_bus
                        .attach_mtvu(VuInterpreterRunner::default)
                        .expect("attach MTVU");
                    detach_bus.ram[d2_addr as usize..d2_addr as usize + 16]
                        .copy_from_slice(&make_giftag_ad(64, true).0.to_le_bytes());
                    detach_bus.write32(0xB000_A010, d2_addr);
                    detach_bus.write32(0xB000_A020, 65);
                    detach_bus.write32(0xB000_A000, chcr_bits::DIR | chcr_bits::STR);
                    detach_bus.step_timers(8);
                    assert!(detach_bus.is_mtvu_d2_fenced());
                    let st = detach_bus.detach_mtvu().expect("detach while fenced");
                    assert_eq!(st.d2_fence_entries, 1);
                    assert_eq!(st.d2_fence_exits, 0);
                    assert!(!detach_bus.is_mtvu_d2_fenced());
                    assert!(!detach_bus.is_mtvu_active());
                }
            },
        );
    }
}

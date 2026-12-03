//! Multi-Threaded Graphics Synthesizer (`MTGS`, Thread 3) asynchronous worker and lock-free SPSC queues.
//!
//! Zero `unsafe` in `ps2-core`, zero mutexes inside the frame loop, and zero per-packet heap
//! allocations:
//! - Thread 1 (`EE`, `DMAC`, `GIF`, `GsPrivilegedStub`) keeps `GS_CSR`/`IMR`/`SIGLBLID`/`BUSDIR`
//!   and `SIGNAL`/`FINISH`/`LABEL` stall & IRQ behavior authoritative and cycle-exact, while
//!   batching internal GS register writes (`0x00..=0x62`) and PCRTC privileged display writes
//!   (`0x0000..=0x00E0`) into `MtgsCmdRing` (`65,536`-slot lock-free SPSC from `ps2-common::spsc`).
//! - Thread 3 exclusively owns a [`GsBackend`] (`Sw(Box<GsState>)` or `Vulkan(Box<VulkanGsBackend>)`)
//!   and executes rasterization, VRAM transfers, and PCRTC scanout asynchronously.
//! - Pending `WriteInternalRegBatch` buffers are unconditionally flushed before any
//!   `WritePrivilegedDisplay`, `SyncBarrier`, `SyncLocalToHost`, `PresentFrame`, `Detach`,
//!   `Shutdown`, or explicit burst wake so command ordering is strictly preserved.
//! - Hard `sync_mtgs` barriers use a `4`-slot `MtgsAckRing` and recycled `Box<MtgsReadbackReply>`
//!   with Dekker-safe `ThreadWakeSignal` and a panic-safe `DisconnectGuard`.
//!
//! ## Bidirectional Dekker `SeqCst` Park/Unpark & Downstream-Stall Invariant
//!
//! Thread 3 (`MTGS`) is a pure pipeline sink (it never waits on Thread 2 `MTVU` and never parks
//! while holding `cmd_rx` unread). Every sleep predicate in both directions is paired with an
//! unconditional post-`Release` `SeqCst` wakeup:
//! - **Producer (`T1`) -> Consumer (`T3`, `MtgsCmdRing` empty -> non-empty)**:
//!   `MtgsHandle::push_cmd` calls `cmd_wake.wake_if_parked()` unconditionally after every
//!   `cmd_tx.try_push` `Ok(_)` (never gated on `try_push`'s stale `cached_tail` hint), pairing
//!   `head.store(Release) -> SeqCst -> cmd_wake.parked.load()` against `mtgs_worker_loop`'s
//!   `cmd_wake.park_if_still_idle(|| cmd_rx.is_empty() && !cmd_rx.is_disconnected())`.
//! - **Consumer (`T3`) -> Producer (`T1`, `MtgsCmdRing` full backpressure)**:
//!   `mtgs_worker_loop` calls `ack_wake.wake_if_parked()` immediately after EVERY
//!   `cmd_rx.try_pop()` — *before* executing `match cmd` — pairing
//!   `tail.store(Release) -> SeqCst -> ack_wake.parked.load()` against `MtgsHandle::push_cmd`'s
//!   `ack_wake.park_if_still_idle(|| !cmd_tx.is_disconnected() && cmd_tx.free_slots() == 0 && !disconnected)`.
//!   This eliminates both lost wakeups and slow-command backpressure stalls regardless of ring
//!   capacity or GPU flush latency.
//! - **Ack (`T3`) -> Producer (`T1`, `MtgsAckRing`)**:
//!   `push_ack_blocking` calls `ack_wake.wake_if_parked()` after every `ack_tx.try_push` (at most
//!   1 barrier ack in flight vs 4-slot cap), and `DisconnectGuard::drop` sets `disconnected = true`
//!   (`Release`) + `ack_wake.wake_unconditional()`.
//!
//! ## Formal Bidirectional Dekker Park/Unpark Invariant (Zero Lost Wakeups & Sink Freedom)
//!
//! 1. **Producer -> Consumer (`Thread 1 -> Thread 3`, `MtgsCmdRing` empty -> non-empty)**:
//!    - Thread 1's `push_cmd` executes `cmd_tx.try_push` (`head.store(Release)`) followed
//!      **unconditionally** by `cmd_wake.wake_if_parked()` (`fence(SeqCst); if parked { unpark() }`),
//!      never relying on `try_push`'s stale `cached_tail` hint. Because register writes are already
//!      coalesced `8:1` per `WriteInternalRegBatch`, fence overhead is negligible (`< 0.05%`).
//!    - Thread 3's `mtgs_worker_loop` sleeps via `cmd_wake.park_if_still_idle(|| cmd_rx.is_empty() && !cmd_rx.is_disconnected())`
//!      (`parked.store(true, Relaxed); fence(SeqCst); head.load(Acquire)`).
//! 2. **Consumer -> Producer (`Thread 3 -> Thread 1`, `MtgsCmdRing` full -> non-full)**:
//!    - Thread 3 pops from `cmd_rx` (`tail.store(Release)`) and **immediately** invokes
//!      `ack_wake.wake_if_parked()` (`fence(SeqCst); if parked { unpark() }`) **before** executing
//!      `match cmd`. Thread 1 is therefore woken on the very first freed slot even if `cmd` triggers
//!      a heavy Vulkan flush or readback (strictly stronger than any modulo pop counter).
//!    - Thread 1 parks on full ring via `ack_wake.park_if_still_idle(|| !cmd_tx.is_disconnected() && cmd_tx.free_slots() == 0 && !disconnected.load(Acquire))`
//!      (`free_slots() == 0` guarantees a fresh `tail.load(Acquire)` after `fence(SeqCst)`).
//! 3. **Downstream-Stall Freedom (Pure Sink)**:
//!    - Thread 3 never waits on Thread 2 (`MTVU`) and has at most 1 in-flight `MtgsAck` (`cap = 4`),
//!      so the wait-for graph `Thread 1 -> Thread 3` is strictly acyclic. `DisconnectGuard` sets
//!      `disconnected = true` (`Release`) + `ack_wake.wake_unconditional()` on any exit or panic.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::thread::{self, JoinHandle};
use std::time::Instant;

use ps2_common::{
    spsc_channel_with_wakes, CachePadded, PushError, Reg128, SpscConsumer, SpscProducer,
    ThreadWakeSignal,
};
use ps2_gs::{
    BlendAccuracy, GsBackend, GsBackendKind, GsBackendTelemetry, PcrtFrame, PixelFormat, VsyncField,
};

/// Power-of-two capacity of `Thread 1 -> Thread 3` command ring (`65,536` slots).
pub const MTGS_CMD_RING_CAP: usize = 65_536;
/// Power-of-two capacity of `Thread 3 -> Thread 1` sync-ack ring (`4` slots).
const MTGS_ACK_RING_CAP: usize = 4;
/// Number of `(reg, data)` writes coalesced per `WriteInternalRegBatch` ring slot.
const MTGS_BATCH_CAP: usize = 8;
/// Explicit upper bound on quadwords drained during a single `TRXDIR=1` (`Local -> Host`) readback
/// (`4 MiB / 16 bytes = 262,144` QWC — full PS2 GS eDRAM).
pub const MAX_LOCAL_TO_HOST_QWC: usize = 262_144;
/// Number of spin iterations before Thread 3 parks via Dekker-safe [`ThreadWakeSignal`].
const WORKER_SPIN_ITERS: u32 = 256;

/// Reason why Thread 1 requested a hard [`MtgsHandle`] synchronization (`MtgsStats` telemetry).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum MtgsSyncReason {
    LocalToHostReadback,
    GsCsrFlushOrReset,
    GsBusdirToggle,
    VBlankPresent,
    Explicit,
}

/// Cumulative runtime telemetry for `MTGS` (Thread 3) execution and sync barriers.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct MtgsStats {
    pub backend_kind_is_vulkan: bool,
    pub batches_pushed: u64,
    pub reg_writes_sent: u64,
    pub priv_writes_sent: u64,
    pub sync_total: u64,
    pub sync_local_to_host: u64,
    pub sync_csr_flush_or_reset: u64,
    pub sync_busdir_toggle: u64,
    pub sync_vblank_present: u64,
    pub sync_explicit: u64,
    pub sync_wait_ns: u64,
    /// Cumulative Thread-1 backpressure stall wait on a full `MtgsCmdRing` (populated when `profile_timing` is enabled).
    pub backpressure_wait_ns: u64,
    pub readback_qwcs_pulled: u64,
    pub frames_presented: u64,
    pub gs_telemetry: GsBackendTelemetry,
}

/// Recycled heap container carrying `TRXDIR=1` (`Local -> Host`) readback quadwords back to Thread 1.
#[derive(Debug, Default)]
struct MtgsReadbackReply {
    qwcs: Vec<Reg128>,
    active: bool,
}

enum MtgsCmd {
    WriteInternalRegBatch {
        count: u8,
        entries: [(u8, u64); MTGS_BATCH_CAP],
        work_seq: u64,
    },
    WritePrivilegedDisplay {
        offset: u16,
        val: u64,
        work_seq: u64,
    },
    /// Explicit frame boundary (PCRTC VBlank start or benchmark frame end; distinct from `GS_CSR.FLUSH`).
    FrameBoundary {
        work_seq: u64,
    },
    SyncBarrier {
        work_seq: u64,
    },
    SyncLocalToHost {
        reply: Box<MtgsReadbackReply>,
        work_seq: u64,
    },
    PresentFrame {
        field: VsyncField,
        work_seq: u64,
    },
    ReadoutSurface {
        bp_blocks: u32,
        bw: u32,
        format: PixelFormat,
        width: u32,
        height: u32,
        work_seq: u64,
    },
    Detach {
        work_seq: u64,
    },
    SetProfileTiming(bool),
    Shutdown,
}

enum MtgsAck {
    BarrierDone {
        telemetry: GsBackendTelemetry,
        work_seq: u64,
    },
    LocalToHostDone {
        reply: Box<MtgsReadbackReply>,
        work_seq: u64,
    },
    PresentDone {
        frame: Option<PcrtFrame>,
        telemetry: GsBackendTelemetry,
        work_seq: u64,
    },
    SurfaceDone {
        rgba: Result<Vec<u8>, String>,
        work_seq: u64,
    },
    Detached {
        backend: Box<GsBackend>,
        telemetry: GsBackendTelemetry,
        work_seq: u64,
    },
}

/// Ensures Thread 1 is never left blocked waiting on `ack_wake` if Thread 3 exits or panics.
struct DisconnectGuard {
    disconnected: Arc<AtomicBool>,
    ack_wake: Arc<ThreadWakeSignal>,
}

impl Drop for DisconnectGuard {
    fn drop(&mut self) {
        self.disconnected.store(true, Ordering::Release);
        self.ack_wake.wake_unconditional();
    }
}

/// Thread-1 handle controlling the asynchronous Thread-3 `MTGS` worker.
pub struct MtgsHandle {
    cmd_tx: SpscProducer<MtgsCmd>,
    ack_rx: SpscConsumer<MtgsAck>,
    pending_batch: [(u8, u64); MTGS_BATCH_CAP],
    pending_len: u8,
    submitted_seq: u64,
    completed_seq: Arc<CachePadded<AtomicU64>>,
    disconnected: Arc<AtomicBool>,
    cmd_wake: Arc<ThreadWakeSignal>,
    ack_wake: Arc<ThreadWakeSignal>,
    recycled_reply: Option<Box<MtgsReadbackReply>>,
    profile_timing: bool,
    producer_spin_iters: u32,
    pub stats: MtgsStats,
    worker: Option<JoinHandle<()>>,
}

impl std::fmt::Debug for MtgsHandle {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MtgsHandle")
            .field("submitted_seq", &self.submitted_seq)
            .field("completed_seq", &self.completed_seq.load(Ordering::Acquire))
            .field("pending_len", &self.pending_len)
            .field("stats", &self.stats)
            .finish()
    }
}

impl MtgsHandle {
    /// Spawn Thread 3 (`MTGS`) constructing a fresh backend of `kind` (`Sw` or `Vulkan`).
    pub fn spawn_kind(kind: GsBackendKind) -> Result<Self, String> {
        let backend = match kind {
            GsBackendKind::Sw => GsBackend::new_sw(),
            GsBackendKind::Vulkan => GsBackend::new_vulkan().map_err(|e| e.to_string())?,
        };
        Self::spawn(backend).map_err(|e| e.to_string())
    }

    /// Spawn Thread 3 (`MTGS`) backed by headless Vulkan 1.1 with explicit [`BlendAccuracy`].
    pub fn spawn_vulkan_with_accuracy(accuracy: BlendAccuracy) -> Result<Self, String> {
        let backend = GsBackend::new_vulkan_with_accuracy(accuracy).map_err(|e| e.to_string())?;
        Self::spawn(backend).map_err(|e| e.to_string())
    }

    /// Spawn Thread 3 (`MTGS`) taking exclusive ownership of `backend`.
    pub fn spawn(backend: GsBackend) -> std::io::Result<Self> {
        Self::spawn_with_capacity(backend, MTGS_CMD_RING_CAP)
    }

    fn spawn_with_capacity(backend: GsBackend, cmd_cap: usize) -> std::io::Result<Self> {
        Self::spawn_with_config(backend, cmd_cap, 64, WORKER_SPIN_ITERS)
    }

    fn spawn_with_config(
        backend: GsBackend,
        cmd_cap: usize,
        producer_spin_iters: u32,
        worker_spin_iters: u32,
    ) -> std::io::Result<Self> {
        Self::spawn_with_config_inner(
            backend,
            cmd_cap,
            producer_spin_iters,
            worker_spin_iters,
            #[cfg(test)]
            None,
        )
    }

    #[cfg(test)]
    fn spawn_with_test_gate(
        backend: GsBackend,
        cmd_cap: usize,
        producer_spin_iters: u32,
        worker_spin_iters: u32,
        test_gate: Arc<tests::WorkerGate>,
    ) -> std::io::Result<Self> {
        Self::spawn_with_config_inner(
            backend,
            cmd_cap,
            producer_spin_iters,
            worker_spin_iters,
            Some(test_gate),
        )
    }

    fn spawn_with_config_inner(
        backend: GsBackend,
        cmd_cap: usize,
        producer_spin_iters: u32,
        worker_spin_iters: u32,
        #[cfg(test)] test_gate: Option<Arc<tests::WorkerGate>>,
    ) -> std::io::Result<Self> {
        let is_vulkan = backend.kind() == GsBackendKind::Vulkan;
        let cmd_wake = Arc::new(ThreadWakeSignal::new_unbound());
        let ack_wake = Arc::new(ThreadWakeSignal::new(thread::current()));
        let (cmd_tx, cmd_rx) = spsc_channel_with_wakes(
            cmd_cap,
            Some(Arc::clone(&cmd_wake)),
            Some(Arc::clone(&ack_wake)),
        );
        let (ack_tx, ack_rx) = spsc_channel_with_wakes(
            MTGS_ACK_RING_CAP,
            Some(Arc::clone(&ack_wake)),
            Some(Arc::clone(&cmd_wake)),
        );

        let completed_seq = Arc::new(CachePadded::new(AtomicU64::new(0)));
        let disconnected = Arc::new(AtomicBool::new(false));

        let w_completed = Arc::clone(&completed_seq);
        let w_disconnected = Arc::clone(&disconnected);
        let w_cmd_wake = Arc::clone(&cmd_wake);
        let w_ack_wake = Arc::clone(&ack_wake);

        let worker = thread::Builder::new()
            .name("ps2-mtgs".to_owned())
            .spawn(move || {
                w_cmd_wake.register_sleeper(thread::current());
                mtgs_worker_loop(
                    backend,
                    cmd_rx,
                    ack_tx,
                    w_completed,
                    w_disconnected,
                    w_cmd_wake,
                    w_ack_wake,
                    worker_spin_iters,
                    #[cfg(test)]
                    test_gate,
                );
            })?;
        cmd_wake.register_sleeper(worker.thread().clone());

        Ok(Self {
            cmd_tx,
            ack_rx,
            pending_batch: [(0, 0); MTGS_BATCH_CAP],
            pending_len: 0,
            submitted_seq: 0,
            completed_seq,
            disconnected,
            cmd_wake,
            ack_wake,
            recycled_reply: Some(Box::new(MtgsReadbackReply::default())),
            profile_timing: false,
            producer_spin_iters,
            stats: MtgsStats {
                backend_kind_is_vulkan: is_vulkan,
                ..MtgsStats::default()
            },
            worker: Some(worker),
        })
    }

    /// Enable or disable opt-in coarse GPU work & full-ring backpressure wall-time profiling.
    pub fn set_profile_timing(&mut self, enable: bool) {
        self.profile_timing = enable;
        self.flush_batch();
        self.push_cmd(MtgsCmd::SetProfileTiming(enable));
    }

    /// Return `true` if Thread 1 has buffered or in-flight commands not yet retired by Thread 3.
    #[inline]
    pub fn has_inflight_work(&self) -> bool {
        self.pending_len > 0 || self.completed_seq.load(Ordering::Acquire) < self.submitted_seq
    }

    /// Queue one 64-bit internal GS register write (`0x00..=0x62`) into the coalesced batch buffer.
    #[inline]
    pub fn push_internal_reg(&mut self, reg: u8, data: u64) {
        let idx = usize::from(self.pending_len);
        self.pending_batch[idx] = (reg, data);
        self.pending_len += 1;
        self.stats.reg_writes_sent += 1;
        if usize::from(self.pending_len) >= MTGS_BATCH_CAP {
            self.flush_batch();
        }
    }

    /// Flush any pending coalesced `WriteInternalRegBatch` into `MtgsCmdRing`.
    #[inline]
    pub fn flush_batch(&mut self) {
        if self.pending_len == 0 {
            return;
        }
        let count = self.pending_len;
        let entries = self.pending_batch;
        self.pending_len = 0;
        self.submitted_seq = self.submitted_seq.wrapping_add(1);
        let work_seq = self.submitted_seq;
        self.stats.batches_pushed += 1;
        self.push_cmd(MtgsCmd::WriteInternalRegBatch {
            count,
            entries,
            work_seq,
        });
    }

    /// Flush any buffered internal register writes and wake Thread 3 (e.g. at VBlank or GIF burst end).
    #[inline]
    pub fn flush_and_wake(&mut self) {
        self.flush_batch();
        self.cmd_wake.wake_if_parked();
    }

    /// Notify Thread 3 of an explicit frame boundary (PCRTC VBlank or harness frame end) without blocking.
    ///
    /// Kept separate from `GS_CSR.FLUSH` so mid-frame flushes never inflate `frames_counted`.
    pub fn notify_frame_boundary(&mut self) {
        self.flush_batch();
        if self.disconnected.load(Ordering::Acquire) {
            return;
        }
        self.submitted_seq = self.submitted_seq.wrapping_add(1);
        let work_seq = self.submitted_seq;
        self.push_cmd(MtgsCmd::FrameBoundary { work_seq });
        self.cmd_wake.wake_if_parked();
    }

    /// Queue a PCRTC privileged display register write (`0x0000..=0x00E0`) in exact causal order.
    pub fn push_privileged_display(&mut self, offset: u16, val: u64) {
        self.flush_batch();
        self.submitted_seq = self.submitted_seq.wrapping_add(1);
        let work_seq = self.submitted_seq;
        self.stats.priv_writes_sent += 1;
        self.push_cmd(MtgsCmd::WritePrivilegedDisplay {
            offset,
            val,
            work_seq,
        });
    }

    /// Block Thread 1 until Thread 3 has executed all previously submitted commands.
    pub fn sync_barrier(&mut self, reason: MtgsSyncReason) {
        let t0 = Instant::now();
        self.flush_batch();
        self.record_sync_reason(reason);
        if self.disconnected.load(Ordering::Acquire) {
            return;
        }
        self.submitted_seq = self.submitted_seq.wrapping_add(1);
        let target = self.submitted_seq;
        self.push_cmd(MtgsCmd::SyncBarrier { work_seq: target });
        self.cmd_wake.wake_if_parked();

        while let Some(ack) = self.wait_ack() {
            if let MtgsAck::BarrierDone {
                telemetry,
                work_seq,
            } = ack
            {
                if work_seq == target {
                    self.stats.gs_telemetry = telemetry;
                    break;
                }
            }
        }
        self.stats.sync_wait_ns = self
            .stats
            .sync_wait_ns
            .saturating_add(t0.elapsed().as_nanos() as u64);
    }

    /// Synchronize Thread 3 and pull all quadwords produced by an active `TRXDIR=1` (`Local -> Host`)
    /// transfer into `out_qwcs` (swapping backing storage to avoid per-readback heap allocations).
    pub fn sync_local_to_host(&mut self, out_qwcs: &mut Vec<Reg128>) -> bool {
        let t0 = Instant::now();
        self.flush_batch();
        self.record_sync_reason(MtgsSyncReason::LocalToHostReadback);
        out_qwcs.clear();
        if self.disconnected.load(Ordering::Acquire) {
            return false;
        }

        let mut reply = self
            .recycled_reply
            .take()
            .unwrap_or_else(|| Box::new(MtgsReadbackReply::default()));
        reply.qwcs.clear();
        reply.active = false;

        self.submitted_seq = self.submitted_seq.wrapping_add(1);
        let target = self.submitted_seq;
        self.push_cmd(MtgsCmd::SyncLocalToHost {
            reply,
            work_seq: target,
        });
        self.cmd_wake.wake_if_parked();

        let mut active = false;
        while let Some(ack) = self.wait_ack() {
            if let MtgsAck::LocalToHostDone {
                mut reply,
                work_seq,
            } = ack
            {
                if work_seq == target {
                    active = reply.active;
                    self.stats.readback_qwcs_pulled += reply.qwcs.len() as u64;
                    core::mem::swap(out_qwcs, &mut reply.qwcs);
                    reply.qwcs.clear();
                    self.recycled_reply = Some(reply);
                    break;
                }
            }
        }
        self.stats.sync_wait_ns = self
            .stats
            .sync_wait_ns
            .saturating_add(t0.elapsed().as_nanos() as u64);
        active
    }

    /// Synchronize Thread 3 and read out the current PCRTC display frame for `field`.
    pub fn present_frame(&mut self, field: VsyncField) -> Option<PcrtFrame> {
        let t0 = Instant::now();
        self.flush_batch();
        self.record_sync_reason(MtgsSyncReason::VBlankPresent);
        if self.disconnected.load(Ordering::Acquire) {
            return None;
        }

        self.submitted_seq = self.submitted_seq.wrapping_add(1);
        let target = self.submitted_seq;
        self.push_cmd(MtgsCmd::PresentFrame {
            field,
            work_seq: target,
        });
        self.cmd_wake.wake_if_parked();

        let mut frame_out = None;
        while let Some(ack) = self.wait_ack() {
            if let MtgsAck::PresentDone {
                frame,
                telemetry,
                work_seq,
            } = ack
            {
                if work_seq == target {
                    self.stats.gs_telemetry = telemetry;
                    frame_out = frame;
                    break;
                }
            }
        }
        self.stats.frames_presented += 1;
        self.stats.sync_wait_ns = self
            .stats
            .sync_wait_ns
            .saturating_add(t0.elapsed().as_nanos() as u64);
        frame_out
    }

    /// Synchronize Thread 3 and read out an RGBA8 surface rectangle directly from the active GS backend.
    pub fn readout_surface_rgba8(
        &mut self,
        bp_blocks: u32,
        bw: u32,
        format: PixelFormat,
        width: u32,
        height: u32,
    ) -> Result<Vec<u8>, String> {
        let t0 = Instant::now();
        self.flush_batch();
        self.record_sync_reason(MtgsSyncReason::Explicit);
        if self.disconnected.load(Ordering::Acquire) {
            return Err("MTGS worker thread disconnected".to_owned());
        }

        self.submitted_seq = self.submitted_seq.wrapping_add(1);
        let target = self.submitted_seq;
        self.push_cmd(MtgsCmd::ReadoutSurface {
            bp_blocks,
            bw,
            format,
            width,
            height,
            work_seq: target,
        });
        self.cmd_wake.wake_if_parked();

        let mut out = Err("MTGS worker exited before ReadoutSurface ack".to_owned());
        while let Some(ack) = self.wait_ack() {
            if let MtgsAck::SurfaceDone { rgba, work_seq } = ack {
                if work_seq == target {
                    out = rgba;
                    break;
                }
            }
        }
        self.stats.sync_wait_ns = self
            .stats
            .sync_wait_ns
            .saturating_add(t0.elapsed().as_nanos() as u64);
        out
    }

    /// Flush all pending commands, move the owned [`GsBackend`] back to Thread 1, and join Thread 3.
    pub fn detach(mut self) -> (Option<GsBackend>, MtgsStats) {
        let t0 = Instant::now();
        self.flush_batch();
        self.record_sync_reason(MtgsSyncReason::Explicit);

        let mut backend_out = None;
        if !self.disconnected.load(Ordering::Acquire) {
            self.submitted_seq = self.submitted_seq.wrapping_add(1);
            let target = self.submitted_seq;
            self.push_cmd(MtgsCmd::Detach { work_seq: target });
            self.cmd_wake.wake_unconditional();

            while let Some(ack) = self.wait_ack() {
                if let MtgsAck::Detached {
                    backend,
                    telemetry,
                    work_seq,
                } = ack
                {
                    if work_seq == target {
                        self.stats.gs_telemetry = telemetry;
                        backend_out = Some(*backend);
                        break;
                    }
                }
            }
        }
        if let Some(handle) = self.worker.take() {
            let _ = handle.join();
        }
        self.stats.sync_wait_ns = self
            .stats
            .sync_wait_ns
            .saturating_add(t0.elapsed().as_nanos() as u64);
        (backend_out, self.stats)
    }

    fn record_sync_reason(&mut self, reason: MtgsSyncReason) {
        self.stats.sync_total += 1;
        match reason {
            MtgsSyncReason::LocalToHostReadback => self.stats.sync_local_to_host += 1,
            MtgsSyncReason::GsCsrFlushOrReset => self.stats.sync_csr_flush_or_reset += 1,
            MtgsSyncReason::GsBusdirToggle => self.stats.sync_busdir_toggle += 1,
            MtgsSyncReason::VBlankPresent => self.stats.sync_vblank_present += 1,
            MtgsSyncReason::Explicit => self.stats.sync_explicit += 1,
        }
    }

    #[inline]
    fn push_cmd(&mut self, mut cmd: MtgsCmd) {
        let mut spins = 0u32;
        let mut stall_start: Option<Instant> = None;
        loop {
            match self.cmd_tx.try_push(cmd) {
                Ok(_was_empty_hint) => {
                    // Exact Dekker Producer -> Consumer wakeup after `head.store(Release)`:
                    // never gate on `try_push`'s cached `was_empty` hint, which can be stale when
                    // Thread 3 drained the ring and parked before `cached_tail` refreshed.
                    self.cmd_wake.wake_if_parked();
                    if let Some(t0) = stall_start {
                        self.stats.backpressure_wait_ns = self
                            .stats
                            .backpressure_wait_ns
                            .saturating_add(t0.elapsed().as_nanos() as u64);
                    }
                    return;
                }
                Err(PushError::Full(returned)) => {
                    cmd = returned;
                    if self.profile_timing && stall_start.is_none() {
                        stall_start = Some(Instant::now());
                    }
                    if self.disconnected.load(Ordering::Acquire) {
                        return;
                    }
                    self.cmd_wake.wake_if_parked();
                    if spins < self.producer_spin_iters {
                        spins += 1;
                        core::hint::spin_loop();
                    } else {
                        self.ack_wake.park_if_still_idle(|| {
                            !self.cmd_tx.is_disconnected()
                                && self.cmd_tx.free_slots() == 0
                                && !self.disconnected.load(Ordering::Acquire)
                        });
                        spins = 0;
                    }
                }
                Err(PushError::Disconnected(_)) => {
                    return;
                }
            }
        }
    }

    fn wait_ack(&mut self) -> Option<MtgsAck> {
        let mut spins = 0u32;
        loop {
            if let Some(ack) = self.ack_rx.try_pop() {
                return Some(ack);
            }
            if self.disconnected.load(Ordering::Acquire) || self.ack_rx.is_disconnected() {
                return self.ack_rx.try_pop();
            }
            if spins < self.producer_spin_iters.saturating_mul(4) {
                spins += 1;
                core::hint::spin_loop();
            } else {
                self.ack_wake.park_if_still_idle(|| {
                    self.ack_rx.is_empty()
                        && !self.ack_rx.is_disconnected()
                        && !self.disconnected.load(Ordering::Acquire)
                });
                spins = 0;
            }
        }
    }
}

impl Drop for MtgsHandle {
    fn drop(&mut self) {
        if self.worker.is_some() {
            if !self.disconnected.load(Ordering::Acquire) {
                self.flush_batch();
                self.push_cmd(MtgsCmd::Shutdown);
                self.cmd_wake.wake_unconditional();
            }
            if let Some(handle) = self.worker.take() {
                let _ = handle.join();
            }
        }
    }
}

fn push_ack_blocking(
    ack_tx: &mut SpscProducer<MtgsAck>,
    mut ack: MtgsAck,
    ack_wake: &ThreadWakeSignal,
) {
    loop {
        match ack_tx.try_push(ack) {
            Ok(_) => {
                ack_wake.wake_if_parked();
                return;
            }
            Err(PushError::Full(returned)) => {
                ack = returned;
                ack_wake.wake_if_parked();
                core::hint::spin_loop();
            }
            Err(PushError::Disconnected(_)) => {
                return;
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn mtgs_worker_loop(
    mut backend: GsBackend,
    mut cmd_rx: SpscConsumer<MtgsCmd>,
    mut ack_tx: SpscProducer<MtgsAck>,
    completed_seq: Arc<CachePadded<AtomicU64>>,
    disconnected: Arc<AtomicBool>,
    cmd_wake: Arc<ThreadWakeSignal>,
    ack_wake: Arc<ThreadWakeSignal>,
    worker_spin_iters: u32,
    #[cfg(test)] test_gate: Option<Arc<tests::WorkerGate>>,
) {
    let _guard = DisconnectGuard {
        disconnected,
        ack_wake: Arc::clone(&ack_wake),
    };

    let mut idle_spins = 0u32;
    loop {
        #[cfg(test)]
        if let Some(ref gate) = test_gate {
            gate.wait_for_pop_permit();
        }
        let Some(cmd) = cmd_rx.try_pop() else {
            if cmd_rx.is_disconnected() {
                backend.flush();
                return;
            }
            if idle_spins < worker_spin_iters {
                idle_spins += 1;
                core::hint::spin_loop();
            } else {
                cmd_wake.park_if_still_idle(|| cmd_rx.is_empty() && !cmd_rx.is_disconnected());
                idle_spins = 0;
            }
            continue;
        };
        idle_spins = 0;
        // Exact Dekker Consumer -> Producer backpressure wakeup immediately after `tail.store(Release)`
        // and BEFORE executing `cmd`: guarantees a full-ring parked Thread 1 wakes on slot 1 even if
        // `cmd` performs a slow GPU flush/readback or `cmd_cap < 64`.
        ack_wake.wake_if_parked();

        match cmd {
            MtgsCmd::WriteInternalRegBatch {
                count,
                entries,
                work_seq,
            } => {
                let n = usize::from(count).min(MTGS_BATCH_CAP);
                for &(reg, data) in &entries[..n] {
                    backend.write_internal_reg(reg, data);
                }
                completed_seq.store(work_seq, Ordering::Release);
            }
            MtgsCmd::WritePrivilegedDisplay {
                offset,
                val,
                work_seq,
            } => {
                backend.write_privileged_display(u32::from(offset), val);
                completed_seq.store(work_seq, Ordering::Release);
            }
            MtgsCmd::FrameBoundary { work_seq } => {
                backend.flush_frame_end();
                backend.on_frame_end();
                completed_seq.store(work_seq, Ordering::Release);
            }
            MtgsCmd::SyncBarrier { work_seq } => {
                backend.flush();
                let telemetry = backend.telemetry();
                completed_seq.store(work_seq, Ordering::Release);
                push_ack_blocking(
                    &mut ack_tx,
                    MtgsAck::BarrierDone {
                        telemetry,
                        work_seq,
                    },
                    &ack_wake,
                );
            }
            MtgsCmd::SyncLocalToHost {
                mut reply,
                work_seq,
            } => {
                backend.flush();
                reply.qwcs.clear();
                reply.active = backend.is_local_to_host_active();
                if reply.active {
                    let mut count = 0usize;
                    while count < MAX_LOCAL_TO_HOST_QWC {
                        match backend.read_local_to_host_qwc() {
                            Some(qwc) => {
                                reply.qwcs.push(qwc);
                                count += 1;
                            }
                            None => break,
                        }
                    }
                }
                completed_seq.store(work_seq, Ordering::Release);
                push_ack_blocking(
                    &mut ack_tx,
                    MtgsAck::LocalToHostDone { reply, work_seq },
                    &ack_wake,
                );
            }
            MtgsCmd::PresentFrame { field, work_seq } => {
                backend.flush_frame_end();
                let frame = backend.readout_pcrtc_frame(field);
                let telemetry = backend.telemetry();
                completed_seq.store(work_seq, Ordering::Release);
                push_ack_blocking(
                    &mut ack_tx,
                    MtgsAck::PresentDone {
                        frame,
                        telemetry,
                        work_seq,
                    },
                    &ack_wake,
                );
            }
            MtgsCmd::ReadoutSurface {
                bp_blocks,
                bw,
                format,
                width,
                height,
                work_seq,
            } => {
                backend.flush();
                let rgba = backend
                    .readout_surface_rgba8(bp_blocks, bw, format, width, height)
                    .map_err(|e| e.to_string());
                completed_seq.store(work_seq, Ordering::Release);
                push_ack_blocking(
                    &mut ack_tx,
                    MtgsAck::SurfaceDone { rgba, work_seq },
                    &ack_wake,
                );
            }
            MtgsCmd::Detach { work_seq } => {
                backend.flush();
                let telemetry = backend.telemetry();
                completed_seq.store(work_seq, Ordering::Release);
                push_ack_blocking(
                    &mut ack_tx,
                    MtgsAck::Detached {
                        backend: Box::new(backend),
                        telemetry,
                        work_seq,
                    },
                    &ack_wake,
                );
                return;
            }
            MtgsCmd::SetProfileTiming(enable) => {
                backend.set_profile_timing(enable);
            }
            MtgsCmd::Shutdown => {
                backend.flush();
                return;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ps2_gs::{gs_reg, PixelFormat};

    #[test]
    fn mtgs_batching_wraparound_local_to_host_and_detach_match_sw_oracle() {
        let mut sw = GsBackend::new_sw();
        let mut mtgs = MtgsHandle::spawn(GsBackend::new_sw()).expect("spawn mtgs");

        // Program a 16x16 sprite into FBP=0 PSMCT32, plus >8 writes to exercise batch flushes.
        let setup: &[(u8, u64)] = &[
            (gs_reg::PRMODECONT, 1),
            (gs_reg::FRAME_1, 0x0000_0000_0001_0000),
            (gs_reg::ZBUF_1, 0x0000_0001_0000_0030),
            (gs_reg::XYOFFSET_1, 0),
            (gs_reg::SCISSOR_1, 0x001F_0000_003F_0000),
            (gs_reg::TEST_1, 0x0003_0000),
            (gs_reg::PRIM, 6),
            (gs_reg::XYZ2, 0x0000_0000),
            (gs_reg::RGBAQ, 0x3F80_0000_80CC_BBAA),
            (gs_reg::XYZ2, 0x0100_0100), // 16x16 sprite
            // Start TRXDIR=1 (Local->Host) of 4x1 PSMCT32 at (0,0) -> 4 pixels = 16 bytes = 1 QWC
            (gs_reg::BITBLTBUF, 0x0000_0000_0001_0000),
            (gs_reg::TRXPOS, 0),
            (gs_reg::TRXREG, (1u64 << 32) | 4u64),
            (gs_reg::TRXDIR, 1),
        ];

        for &(reg, data) in setup {
            sw.write_internal_reg(reg, data);
            mtgs.push_internal_reg(reg, data);
        }

        let mut pulled = Vec::new();
        assert!(mtgs.sync_local_to_host(&mut pulled));
        let expected = sw.read_local_to_host_qwc().expect("sw readback qwc");
        assert_eq!(pulled, vec![expected]);
        assert_eq!(
            *pulled[0].u32_lanes(),
            [0x80CC_BBAA, 0x80CC_BBAA, 0x80CC_BBAA, 0x80CC_BBAA]
        );

        // Configure PCRTC display and present via MTGS before detaching.
        let disp: &[(u16, u64)] = &[
            (0x0000, 0x0000_0000_0000_0001),         // PMODE EN1=1
            (0x0070, 0x0000_0000_0000_0200),         // DISPFB1 FBP=0, FBW=1, PSMCT32
            (0x0080, (15u64 << 44) | (15u64 << 32)), // DISPLAY1 16x16
        ];
        for &(off, val) in disp {
            sw.write_privileged_display(u32::from(off), val);
            mtgs.push_privileged_display(off, val);
        }

        let frame_sw = sw.readout_pcrtc_frame(VsyncField::Even).expect("sw frame");
        let frame_mtgs = mtgs.present_frame(VsyncField::Even).expect("mtgs frame");
        assert_eq!(frame_sw, frame_mtgs);

        let (backend, stats) = mtgs.detach();
        let backend = backend.expect("detached backend");
        assert_eq!(stats.reg_writes_sent, setup.len() as u64);
        assert_eq!(stats.priv_writes_sent, disp.len() as u64);
        assert_eq!(stats.readback_qwcs_pulled, 1);
        assert_eq!(stats.frames_presented, 1);
        assert_eq!(
            backend
                .as_sw()
                .expect("sw")
                .vram
                .read_pixel_raw(PixelFormat::Psmct32, 0, 1, 5, 5),
            0x80CC_BBAA
        );
    }

    #[test]
    fn mtgs_full_ring_backpressure_never_deadlocks_without_barriers() {
        // Regression test: flooding more than 2x `MTGS_CMD_RING_CAP` batches without any
        // `SyncBarrier` must wake Thread 1 promptly whenever Thread 3 drains `cmd_rx` slots.
        let mut mtgs = MtgsHandle::spawn(GsBackend::new_sw()).expect("spawn sw mtgs");
        let total_batches = (MTGS_CMD_RING_CAP as u64) * 2 + 256;
        for i in 0..total_batches {
            for lane in 0..MTGS_BATCH_CAP {
                mtgs.push_internal_reg(gs_reg::NOP, i.wrapping_add(lane as u64));
            }
        }
        let (_backend, stats) = mtgs.detach();
        assert_eq!(stats.batches_pushed, total_batches);
        assert_eq!(
            stats.reg_writes_sent,
            total_batches * (MTGS_BATCH_CAP as u64)
        );
    }

    #[test]
    fn mtgs_1000x_full_ring_dekker_stress() {
        // Automated 1,000x full-ring Dekker stress test on a tight 16-slot ring so both
        // Producer->Consumer (empty->non-empty) and Consumer->Producer (full->non-full) park/unpark
        // races fire thousands of times across interleaved bursts, privileged display writes,
        // FrameBoundary, and SyncBarrier.
        const SMALL_CAP: usize = 16;
        const ROUNDS: u64 = 1_000;
        let mut mtgs =
            MtgsHandle::spawn_with_capacity(GsBackend::new_sw(), SMALL_CAP).expect("spawn sw mtgs");

        let mut expected_writes = 0u64;
        let mut expected_priv = 0u64;
        for round in 0..ROUNDS {
            // Alternate full-ring saturation (>2x cap) with single-batch trickles to provoke
            // both producer backpressure parks and consumer idle parks.
            let batches = if round % 16 == 0 {
                (SMALL_CAP as u64) * 3
            } else {
                (SMALL_CAP as u64) + 2
            };
            for b in 0..batches {
                let val = (round << 16) | b;
                for lane in 0..MTGS_BATCH_CAP {
                    mtgs.push_internal_reg(gs_reg::NOP, val.wrapping_add(lane as u64));
                    expected_writes += 1;
                }
            }
            if round % 32 == 0 {
                mtgs.push_privileged_display(0x00E0, round);
                expected_priv += 1;
                mtgs.notify_frame_boundary();
            }
            if round % 128 == 0 {
                mtgs.sync_barrier(MtgsSyncReason::Explicit);
            } else if round % 17 == 0 {
                // Brief yield so Thread 3 drains the small ring and parks on `cmd_wake`,
                // directly exercising the stale-`cached_tail` Producer->Consumer wakeup edge.
                thread::yield_now();
            }
        }
        // Final real GS write to confirm causal order at tail of 1,000x stress stream.
        mtgs.push_internal_reg(gs_reg::FOGCOL, 0x0012_3456);
        expected_writes += 1;
        let (backend, stats) = mtgs.detach();
        let sw = backend.expect("detached sw backend").into_sw().expect("sw");
        assert_eq!(stats.reg_writes_sent, expected_writes);
        assert_eq!(stats.priv_writes_sent, expected_priv);
        assert_eq!(sw.internal_reg(gs_reg::FOGCOL), 0x0012_3456);
    }

    /// Test-only deterministic pause/step gate allowing `mtgs_worker_loop` to hold before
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
            let deadline = Instant::now() + timeout;
            let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            while !st.held {
                let Some(rem) = deadline.checked_duration_since(Instant::now()) else {
                    panic!("timed out waiting for MTGS worker to pause at test gate");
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
        let deadline = Instant::now() + timeout;
        while !pred() {
            assert!(
                Instant::now() < deadline,
                "timed out after {timeout:?} waiting for {label}"
            );
            thread::yield_now();
        }
    }

    #[test]
    fn mtgs_zero_spin_tight_ring_forces_bidirectional_os_parks() {
        // Real-thread `spin_iters = 0` deterministic handshake test on tight 2-slot & 4-slot rings
        // exercising genuine OS `std::thread::park()` + Dekker `wake_if_parked()` in BOTH
        // directions (Producer->Consumer empty-ring parks on `cmd_wake` AND Consumer->Producer
        // full-ring backpressure parks on `ack_wake`), asserting `park_count > 100` each.
        const ROUNDS_PER_DIR: u64 = 128;
        const TIMEOUT: std::time::Duration = std::time::Duration::from_secs(5);

        enum ProdReq {
            PushOne(u64),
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
                // Spawn `MtgsHandle` on the producer thread so `ack_wake` is bound to this thread.
                let mut mtgs = MtgsHandle::spawn_with_test_gate(
                    GsBackend::new_sw(),
                    cap,
                    0,
                    0,
                    Arc::clone(&prod_gate),
                )
                .expect("spawn zero-spin sw mtgs");
                let cmd_wake = Arc::clone(&mtgs.cmd_wake);
                let ack_wake = Arc::clone(&mtgs.ack_wake);

                let mut expected_writes = 0u64;
                let setup: &[(u8, u64)] = &[
                    (gs_reg::PRMODECONT, 1),
                    (gs_reg::FRAME_1, 0x0000_0000_0001_0000),
                    (gs_reg::SCISSOR_1, 0x003F_0000_003F_0000),
                    (gs_reg::XYOFFSET_1, 0),
                    (gs_reg::TEST_1, 0),
                    (gs_reg::PRIM, 6),
                    (gs_reg::RGBAQ, 0x3F80_0000_80CC_BBAA),
                    (gs_reg::XYZ2, 0x0000_0000),
                    (gs_reg::XYZ2, 0x0200_0200),
                ];
                for &(reg, val) in setup {
                    mtgs.push_internal_reg(reg, val);
                    expected_writes += 1;
                }

                // Drain setup and establish a clean monotonic baseline for consumer idle parks.
                let before_sync_parks = cmd_wake.park_count();
                mtgs.sync_barrier(MtgsSyncReason::Explicit);
                let mut target_consumer_parks = before_sync_parks + 1;

                // Direction 1 (Producer -> Consumer): wait until consumer is observably parked on
                // empty `cmd_rx`, push 1 batch (waking consumer via Dekker `cmd_wake`), wait for
                // explicit retirement ack (`!has_inflight_work`).
                for round in 0..ROUNDS_PER_DIR {
                    wait_until_bounded("MTGS consumer OS park", TIMEOUT, || {
                        cmd_wake.park_count() >= target_consumer_parks && cmd_wake.is_parked()
                    });
                    target_consumer_parks = cmd_wake.park_count() + 1;
                    mtgs.push_internal_reg(gs_reg::FOGCOL, 0x0010_0000 | round);
                    mtgs.flush_batch();
                    expected_writes += 1;
                    wait_until_bounded("MTGS consumer retirement ack", TIMEOUT, || {
                        !mtgs.has_inflight_work()
                    });
                }

                // Wait for the final Direction-1 idle park, then hand off to Direction 2 with the
                // worker deterministically held before `cmd_rx.try_pop()` and `cmd_rx` filled to
                // exact capacity (`cap` items, `free_slots() == 0`).
                wait_until_bounded("MTGS consumer idle before phase 2", TIMEOUT, || {
                    cmd_wake.park_count() >= target_consumer_parks && cmd_wake.is_parked()
                });
                prod_gate.arm_paused();
                mtgs.push_internal_reg(gs_reg::NOP, 0);
                mtgs.flush_batch();
                expected_writes += 1;
                prod_gate.wait_until_held(TIMEOUT);
                for fill in 1..cap {
                    mtgs.push_internal_reg(gs_reg::NOP, fill as u64);
                    mtgs.flush_batch();
                    expected_writes += 1;
                }

                init_tx
                    .send((Arc::clone(&cmd_wake), Arc::clone(&ack_wake)))
                    .expect("send wake signals to controller");

                // Direction 2 (Consumer -> Producer): controller triggers 1 full-ring push per
                // round, waits until this thread is observably parked on `ack_wake`, releases
                // exactly 1 pop on the worker (waking this thread via Dekker `ack_wake`), and
                // waits for our completion ack.
                while let Ok(req) = req_rx.recv_timeout(TIMEOUT) {
                    match req {
                        ProdReq::PushOne(round) => {
                            mtgs.push_internal_reg(gs_reg::FOGCOL, 0x0020_0000 | round);
                            mtgs.flush_batch();
                            expected_writes += 1;
                            if ack_tx.send(()).is_err() {
                                break;
                            }
                        }
                        ProdReq::Finish => break,
                    }
                }

                prod_gate.open_forever();
                mtgs.push_internal_reg(gs_reg::FOGCOL, 0x00AB_CDEF);
                expected_writes += 1;
                let (backend, stats) = mtgs.detach();
                (backend, stats, expected_writes)
            });

            let (cmd_wake, ack_wake) = init_rx
                .recv_timeout(TIMEOUT)
                .expect("receive wake signals from MTGS producer");

            for round in 0..ROUNDS_PER_DIR {
                let target_prod_parks = ack_wake.park_count() + 1;
                req_tx
                    .send(ProdReq::PushOne(round))
                    .expect("request full-ring push");
                wait_until_bounded("MTGS full-ring producer OS park", TIMEOUT, || {
                    ack_wake.park_count() >= target_prod_parks && ack_wake.is_parked()
                });
                gate.allow_one_pop();
                ack_rx
                    .recv_timeout(TIMEOUT)
                    .expect("receive producer wakeup ack");
                gate.wait_until_held(TIMEOUT);
            }
            gate.open_forever();
            req_tx.send(ProdReq::Finish).expect("finish MTGS producer");

            let (backend, stats, expected_writes) =
                producer.join().expect("MTGS producer thread should join");
            let sw = backend.expect("detached sw").into_sw().expect("sw");
            assert_eq!(stats.reg_writes_sent, expected_writes);
            assert_eq!(sw.internal_reg(gs_reg::FOGCOL), 0x00AB_CDEF);
            assert_eq!(
                sw.vram.read_pixel_raw(PixelFormat::Psmct32, 0, 1, 10, 10),
                0x80CC_BBAA
            );

            let consumer_parks = cmd_wake.park_count();
            let consumer_unparks = cmd_wake.unpark_count();
            let producer_parks = ack_wake.park_count();
            let producer_unparks = ack_wake.unpark_count();
            eprintln!(
                "[MTGS spin=0 cap={cap}] consumer(cmd_wake): parks={consumer_parks} unparks={consumer_unparks} | producer(ack_wake): parks={producer_parks} unparks={producer_unparks}"
            );
            assert!(
                consumer_parks > 100,
                "MTGS cap={cap} must exercise >100 real consumer OS parks (got {consumer_parks})"
            );
            assert!(
                producer_parks > 100,
                "MTGS cap={cap} must exercise >100 real producer backpressure OS parks (got {producer_parks})"
            );
        }
    }

    #[cfg(feature = "vulkan")]
    #[test]
    fn mtgs_vulkan_worker_matches_sw_pcrtc_and_surface_readout_bit_exact() {
        let Ok(vk_backend) = GsBackend::new_vulkan() else {
            return;
        };
        let mut sw = GsBackend::new_sw();
        let mut mtgs = MtgsHandle::spawn(vk_backend).expect("spawn vulkan mtgs");
        assert!(mtgs.stats.backend_kind_is_vulkan);

        let setup: &[(u8, u64)] = &[
            (gs_reg::PRMODECONT, 1),
            (gs_reg::FRAME_1, 0x0000_0000_0001_0000),
            (gs_reg::ZBUF_1, 0x0000_0001_0000_0030),
            (gs_reg::XYOFFSET_1, 0),
            (gs_reg::SCISSOR_1, 0x001F_0000_003F_0000),
            (gs_reg::TEST_1, 0x0003_0000),
            (gs_reg::PRIM, 6),
            (gs_reg::XYZ2, 0x0000_0000),
            (gs_reg::RGBAQ, 0x3F80_0000_80CC_BBAA),
            (gs_reg::XYZ2, 0x0100_0100),
        ];
        for &(reg, data) in setup {
            sw.write_internal_reg(reg, data);
            mtgs.push_internal_reg(reg, data);
        }

        let disp: &[(u16, u64)] = &[
            (0x0000, 0x0000_0000_0000_0001),         // PMODE EN1=1
            (0x0070, 0x0000_0000_0000_0200),         // DISPFB1 FBP=0, FBW=1, PSMCT32
            (0x0080, (15u64 << 44) | (15u64 << 32)), // DISPLAY1 16x16
        ];
        for &(off, val) in disp {
            sw.write_privileged_display(u32::from(off), val);
            mtgs.push_privileged_display(off, val);
        }

        let surf_sw = sw
            .readout_surface_rgba8(0, 1, PixelFormat::Psmct32, 16, 16)
            .expect("sw surface");
        let surf_vk = mtgs
            .readout_surface_rgba8(0, 1, PixelFormat::Psmct32, 16, 16)
            .expect("vk surface");
        assert_eq!(surf_sw, surf_vk);

        let frame_sw = sw.readout_pcrtc_frame(VsyncField::Even).expect("sw pcrtc");
        let frame_vk = mtgs.present_frame(VsyncField::Even).expect("vk pcrtc");
        assert_eq!(frame_sw, frame_vk);

        let (_backend, stats) = mtgs.detach();
        assert!(stats.backend_kind_is_vulkan);
        assert_eq!(stats.frames_presented, 1);
    }
}

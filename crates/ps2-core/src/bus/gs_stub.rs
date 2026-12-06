//! Graphics Synthesizer (GS) Privileged Registers Stub (`0x1200_0000..=0x1200_1FFF`).
//!
//! Primary source references:
//! - `ps2tek` (`https://psi-rockin.github.io/ps2tek/#iomaps` & `https://psi-rockin.github.io/ps2tek/#gs`):
//!   * Mapped into the EE physical address space at `0x1200_0000` in 64-bit register slots:
//!     `0x1200_0000` `PMODE`, `0x1200_0010` `SMODE1`, `0x1200_0020` `SMODE2`, `0x1200_0030` `SRFSH`,
//!     `0x1200_0040` `SYNCH1`, `0x1200_0050` `SYNCH2`, `0x1200_0060` `SYNCV`, `0x1200_0070` `DISPFB1`,
//!     `0x1200_0080` `DISPLAY1`, `0x1200_0090` `DISPFB2`, `0x1200_00A0` `DISPLAY2`, `0x1200_00B0` `EXTBUF`,
//!     `0x1200_00C0` `EXTDATA`, `0x1200_00D0` `EXTWRITE`, `0x1200_00E0` `BGCOLOR`, `0x1200_1000` `GS_CSR`,
//!     `0x1200_1010` `GS_IMR`, `0x1200_1040` `BUSDIR`, `0x1200_1080` `SIGLBLID`.
//! - `ps2autotests` (`tests/gs/gsregs.h` & `tests/gs/signal.cpp`, `FETCHED`):
//!   * `GS_CSR` (`0x1200_1000`) bit 0 is `SIGNAL` (acknowledged/cleared by writing `1` to bit 0).
//!   * Single `SIGNAL` rule: writing `1` to bit 0 of `GS_CSR` (`0x1200_1000`) clears `GS_CSR.SIGNAL`
//!     (`0`), while writing `0` leaves it unchanged; writing to internal GS register `SIGNAL` (`0x60`)
//!     with `(ID = data[31:0], IDMSK = data[63:32])` updates
//!     `SIGLBLID[31:0] = (SIGLBLID[31:0] & !IDMSK) | (ID & IDMSK)` and sets `GS_CSR.SIGNAL = 1`.
//! - `ps2sdk` (`ee/libgs/include/libgs.h` lines 504–565, `struct GS_CSR` and `struct GS_IMR`, `FETCHED`):
//!   * `GS_CSR` (`0x1200_1000`) bit layout (`SEARCH-ONLY` beyond `SIGNAL`/`FINISH`):
//!     - bit 0: `signal_evnt` (`SIGNAL`)
//!     - bit 1: `finish_evnt` (`FINISH`)
//!     - bit 2: `hsint_intrupt` (`HSINT`)
//!     - bit 3: `vsint_intrupt` (`VSINT`)
//!     - bit 4: `write_terminate` (`EDWINT`)
//!     - bit 5..6: `exhsint`, `exvsint`
//!     - bit 8: `flush`, bit 9: `reset`, bit 10: `exverr`, bit 11: `exfield`, bit 12: `nfield`
//!     - bit 13: `current_field` (`FIELD`)
//!     - bits 14..15: `fifo_status` (`FIFO`, `0b01` = empty)
//!     - bits 16..23: `gs_rev_number` (`REV`, `0x1B`, `SEARCH-ONLY`/`GUESS`)
//!     - bits 24..31: `gs_id` (`ID`, `0x55`, `SEARCH-ONLY`/`GUESS`)

use crate::bus::intc::{EeIntc, IntcFlags};
use crate::gs_dump::{GsDumpRecordStats, GsDumpRecorder};
use crate::mtgs::{MtgsHandle, MtgsStats, MtgsSyncReason};
use ps2_common::Reg128;
pub use ps2_gs::gs_reg;
use ps2_gs::{
    readout_sw_surface_rgba8, BlendAccuracy, GsBackend, PcrtFrame, PixelFormat, VsyncField,
};

/// Default read-only `REV` (`0x1B`) and `ID` (`0x55`) plus `FIFO = Empty` (`1 << 14`) in `GS_CSR`
/// (`ps2sdk` `ee/libgs/include/libgs.h`, `SEARCH-ONLY`/`GUESS`).
const GS_CSR_FIXED_BITS: u64 = (0x55u64 << 24) | (0x1Bu64 << 16) | (1u64 << 14);

/// GS Privileged Registers (`0x1200_0000..=0x1200_1FFF`) + forwarding into [`ps2_gs::GsState`]
/// (or asynchronously into Thread 3 [`MtgsHandle`] when `MTGS` is attached).
///
/// `SIGNAL`/`FINISH`/`LABEL`/`CSR`/`IMR`/`SIGLBLID` interrupt & stall behavior stay authoritative
/// on Thread 1 so EE timing and Phase 2a hardware gates remain cycle-exact (`gs/label`, `gs/signal`),
/// while internal GS registers (`0x00..=0x62`) and PCRTC display writes forward to `core` or `mtgs`.
#[derive(Debug)]
pub struct GsPrivilegedStub {
    pub pmode: u64,
    pub smode1: u64,
    pub smode2: u64,
    pub srfsh: u64,
    pub synch1: u64,
    pub synch2: u64,
    pub syncv: u64,
    pub dispfb1: u64,
    pub display1: u64,
    pub dispfb2: u64,
    pub display2: u64,
    pub extbuf: u64,
    pub extdata: u64,
    pub extwrite: u64,
    pub bgcolor: u64,
    pub csr: u64,
    pub imr: u64,
    pub busdir: u64,
    pub siglblid: u64,
    /// Shared GS core state (decoded internal/display registers + VRAM + transfers).
    /// When `MTGS` is attached, ownership of the active `GsState` moves into Thread 3 and returns
    /// cleanly on [`Self::detach_mtgs`], while `core.regs.priv_display` stays mirrored for O(1)
    /// `is_pcrtc_active()` checks.
    pub core: ps2_gs::GsState,
    /// Optional asynchronous Thread-3 `MTGS` worker (`None` = synchronous single-threaded GS).
    mtgs: Option<MtgsHandle>,
    /// Optional streaming `.gs` dump recorder (`None` = zero recording overhead).
    recorder: Option<Box<GsDumpRecorder>>,
    /// Shadow of internal GS register writes (`0x00..=0x7F`) kept on Thread 1 for O(1) inspection.
    shadow_raw: [u64; 128],
    /// Buffered `TRXDIR=1` (`Local -> Host`) quadwords pulled synchronously from Thread 3 so
    /// `DMAC D1 DIR == 0` stays bit-exact and coherent across partial reads or aborts.
    mtgs_readback_qwcs: Vec<Reg128>,
    mtgs_readback_cursor: usize,
    /// Total internal GS register writes accepted from GIF paths.
    pub internal_write_count: u64,
    /// Total `HWREG` (`0x54`) writes accepted (`IMAGE` mode).
    pub hwreg_write_count: u64,
    /// Monotonic count of `VBlankStart` boundaries observed by the GS (`on_vblank_start`).
    pub vblank_count: u64,
    /// Opt-in bounded test-only capture of every accepted `(reg, data)` internal GS register write
    /// (including `HWREG` `0x54` writes) for exact differential sequence parity tests.
    #[cfg(test)]
    pub(crate) internal_write_log: Option<Vec<(u8, u64)>>,
}

impl Default for GsPrivilegedStub {
    fn default() -> Self {
        Self::new()
    }
}

impl GsPrivilegedStub {
    pub fn new() -> Self {
        Self {
            pmode: 0,
            smode1: 0,
            smode2: 0,
            srfsh: 0,
            synch1: 0,
            synch2: 0,
            syncv: 0,
            dispfb1: 0,
            display1: 0,
            dispfb2: 0,
            display2: 0,
            extbuf: 0,
            extdata: 0,
            extwrite: 0,
            bgcolor: 0,
            csr: GS_CSR_FIXED_BITS,
            imr: 0x7F00,
            busdir: 0,
            siglblid: 0,
            core: ps2_gs::GsState::new(),
            mtgs: None,
            recorder: None,
            shadow_raw: [0; 128],
            mtgs_readback_qwcs: Vec::new(),
            mtgs_readback_cursor: 0,
            internal_write_count: 0,
            hwreg_write_count: 0,
            vblank_count: 0,
            #[cfg(test)]
            internal_write_log: None,
        }
    }

    /// Spawn and attach Thread 3 (`MTGS`) moving the existing [`ps2_gs::GsState`] into the worker
    /// (zero 4 MiB VRAM copy).
    pub fn attach_mtgs(&mut self) -> std::io::Result<()> {
        if self.mtgs.is_some() {
            let _ = self.detach_mtgs();
        }
        let mut state = core::mem::replace(&mut self.core, ps2_gs::GsState::new());
        self.core.regs.priv_display = state.regs.priv_display;
        self.shadow_raw = state.regs.raw;
        let had_l2h = state.is_local_to_host_active();
        if had_l2h {
            self.mtgs_readback_qwcs.clear();
            self.mtgs_readback_cursor = 0;
            while let Some(qwc) = state.read_local_to_host_qwc() {
                self.mtgs_readback_qwcs.push(qwc);
            }
        }
        let handle = MtgsHandle::spawn(GsBackend::from_sw(Box::new(state)))?;
        self.mtgs = Some(handle);
        Ok(())
    }

    /// Spawn and attach Thread 3 (`MTGS`) owning a caller-provided [`GsBackend`] (e.g. Vulkan).
    pub fn attach_mtgs_with_backend(&mut self, mut backend: GsBackend) -> std::io::Result<()> {
        if self.mtgs.is_some() {
            let _ = self.detach_mtgs();
        }
        for off in (0x0000u32..=0x00E0).step_by(0x10) {
            backend.write_privileged_display(off, self.read64(0x1200_0000 + off));
        }
        self.mtgs_readback_qwcs.clear();
        self.mtgs_readback_cursor = 0;
        let handle = MtgsHandle::spawn(backend)?;
        self.mtgs = Some(handle);
        Ok(())
    }

    /// Spawn and attach Thread 3 (`MTGS`) backed by headless Vulkan 1.1 with explicit [`BlendAccuracy`].
    pub fn attach_mtgs_vulkan(&mut self, accuracy: BlendAccuracy) -> Result<(), String> {
        let backend = GsBackend::new_vulkan_with_accuracy(accuracy).map_err(|e| e.to_string())?;
        self.attach_mtgs_with_backend(backend)
            .map_err(|e| e.to_string())
    }

    /// Return `true` when Thread 3 (`MTGS`) is currently attached.
    #[inline(always)]
    pub const fn is_mtgs_active(&self) -> bool {
        self.mtgs.is_some()
    }

    /// Enable or disable opt-in coarse GPU work & backpressure wall-time profiling on `MTGS`.
    pub fn set_profile_timing(&mut self, enable: bool) {
        if let Some(ref mut mtgs) = self.mtgs {
            mtgs.set_profile_timing(enable);
        }
    }

    /// Return cumulative `MTGS` telemetry if Thread 3 is attached.
    #[inline]
    pub fn mtgs_stats(&self) -> Option<MtgsStats> {
        self.mtgs.as_ref().map(|m| m.stats)
    }

    /// Flush buffered `MTGS` internal register writes without blocking Thread 1.
    #[inline]
    pub fn flush_mtgs_batch(&mut self) {
        if let Some(ref mut mtgs) = self.mtgs {
            mtgs.flush_and_wake();
        }
    }

    /// Notify the active GS backend of an explicit frame boundary (separate from `GS_CSR.FLUSH`).
    #[inline]
    pub fn notify_frame_boundary(&mut self) {
        if let Some(ref mut mtgs) = self.mtgs {
            mtgs.notify_frame_boundary();
        }
    }

    /// Attach a streaming Blueprint §7 `.gs` recorder writing to `writer` from boot state.
    pub fn attach_gs_recorder(
        &mut self,
        writer: Box<dyn std::io::Write + Send>,
        crc: u32,
    ) -> std::io::Result<()> {
        self.attach_gs_recorder_with_limit(writer, crc, None)
    }

    /// Attach a streaming Blueprint §7 `.gs` recorder with an optional `max_frames` VSync cap.
    pub fn attach_gs_recorder_with_limit(
        &mut self,
        writer: Box<dyn std::io::Write + Send>,
        crc: u32,
        max_frames: Option<u32>,
    ) -> std::io::Result<()> {
        let initial_raw = if self.mtgs.is_some() {
            &self.shadow_raw
        } else {
            &self.core.regs.raw
        };
        let rec = GsDumpRecorder::new_with_limit(
            writer,
            crc,
            initial_raw,
            &self.core.vram,
            &self.core.regs,
            max_frames,
        )?;
        self.recorder = Some(Box::new(rec));
        Ok(())
    }

    /// Attach a streaming Blueprint §7 `.gs` recorder hydrated from a live synchronous SW
    /// [`ps2_gs::GsStateSnapshot`] (used for bounded mid-run captures).
    ///
    /// Fails fast with [`std::io::ErrorKind::Unsupported`] if asynchronous `MTGS` (SW or Vulkan)
    /// is attached, because mid-run snapshots read authoritative `self.core` SW GS VRAM directly.
    pub fn attach_gs_recorder_from_sw_snapshot(
        &mut self,
        writer: Box<dyn std::io::Write + Send>,
        crc: u32,
        requested_start_vblank: u64,
        actual_start_vblank: u64,
        max_frames: Option<u32>,
    ) -> std::io::Result<()> {
        if self.mtgs.is_some() {
            return Err(std::io::Error::new(
                std::io::ErrorKind::Unsupported,
                "mid-run .gs capture requires synchronous SW GS (MTGS/Vulkan snapshot is deferred)",
            ));
        }
        let snapshot = self.core.snapshot_state();
        let rec = GsDumpRecorder::new_from_snapshot(
            writer,
            crc,
            &snapshot,
            requested_start_vblank,
            actual_start_vblank,
            max_frames,
        )?;
        self.recorder = Some(Box::new(rec));
        Ok(())
    }

    /// Return `true` when a `.gs` dump recorder is currently attached.
    #[inline(always)]
    pub const fn is_gs_recorder_attached(&self) -> bool {
        self.recorder.is_some()
    }

    /// Return `true` when an attached `.gs` recorder has emitted its configured `max_frames` VSync cap.
    #[inline(always)]
    pub fn is_gs_record_complete(&self) -> bool {
        self.recorder
            .as_ref()
            .is_some_and(|r| r.stats().completed_frame_limit)
    }

    /// Inspect live statistics of the currently attached `.gs` recorder (if any).
    #[inline]
    pub fn gs_record_stats(&self) -> Option<GsDumpRecordStats> {
        self.recorder.as_ref().map(|r| r.stats())
    }

    /// Return `true` when a synchronous SW GS `Host -> Local` (`TRXDIR == 0`) upload is active.
    #[inline(always)]
    pub const fn is_host_to_local_active(&self) -> bool {
        self.core.is_host_to_local_active()
    }

    /// Return `true` when the synchronous SW GS vertex assembly queue is empty (`queue_len == 0`).
    #[inline(always)]
    pub const fn is_vertex_queue_empty(&self) -> bool {
        self.core.is_vertex_queue_empty()
    }

    /// Flush and detach the active `.gs` recorder, returning cumulative record stats if attached.
    pub fn finish_gs_recorder(&mut self) -> Option<std::io::Result<GsDumpRecordStats>> {
        let rec = self.recorder.take()?;
        Some(rec.finish(&self.core.regs))
    }

    /// Record one committed 128-bit GIF quadword on `path` (`0=PATH1`, `1=PATH2`, `2=PATH3`).
    #[inline(always)]
    pub fn record_gif_qwc(&mut self, path: u8, qwc: Reg128) {
        if let Some(ref mut rec) = self.recorder {
            rec.record_gif_qwc(path, qwc, &self.core.regs);
        }
    }

    /// Unconditionally wait for Thread 3 (`MTGS`) to retire all previously submitted commands.
    pub fn sync_mtgs(&mut self, reason: MtgsSyncReason) {
        if let Some(ref mut mtgs) = self.mtgs {
            mtgs.sync_barrier(reason);
        }
    }

    /// Synchronize Thread 3 (`MTGS`) only if buffered or unretired commands exist.
    pub fn sync_mtgs_if_inflight(&mut self, reason: MtgsSyncReason) {
        if let Some(ref mut mtgs) = self.mtgs {
            if mtgs.has_inflight_work() {
                mtgs.sync_barrier(reason);
            }
        }
    }

    /// Drain all queued commands, move the owned [`ps2_gs::GsState`] (if SW) back to Thread 1,
    /// join Thread 3, and return cumulative [`MtgsStats`].
    pub fn detach_mtgs(&mut self) -> Option<MtgsStats> {
        let handle = self.mtgs.take()?;
        let (backend_opt, stats) = handle.detach();
        if let Some(backend) = backend_opt {
            if let Some(sw) = backend.into_sw() {
                self.core = *sw;
            }
        }
        Some(stats)
    }

    /// Return `true` if PCRTC display scanout (`EN1` or `EN2`) is active with non-zero dimensions
    /// (O(1) on Thread 1 even while `MTGS` is attached).
    #[inline]
    pub const fn is_pcrtc_active(&self) -> bool {
        self.core.is_pcrtc_active()
    }

    /// Resolve the displayed RGB888 PCRTC frame (synchronously via `MTGS` if attached).
    pub fn readout_pcrtc_frame(&mut self, field: VsyncField) -> Option<PcrtFrame> {
        if let Some(ref mut mtgs) = self.mtgs {
            mtgs.present_frame(field)
        } else {
            self.core.readout_pcrtc_frame(field)
        }
    }

    /// Read an RGBA8 surface rectangle from the active GS backend (via `MTGS` if attached).
    pub fn readout_surface_rgba8(
        &mut self,
        bp_blocks: u32,
        bw: u32,
        format: PixelFormat,
        width: u32,
        height: u32,
    ) -> Result<Vec<u8>, String> {
        if let Some(ref mut mtgs) = self.mtgs {
            mtgs.readout_surface_rgba8(bp_blocks, bw, format, width, height)
        } else {
            readout_sw_surface_rgba8(&self.core, bp_blocks, bw, format, width, height)
                .map_err(|e| e.to_string())
        }
    }

    /// Return `true` when `GS_BUSDIR` bit 0 selects `Local->Host` (`GS->EE`, `SEARCH-ONLY`).
    #[inline(always)]
    pub const fn busdir_gs_to_ee(&self) -> bool {
        (self.busdir & 1) != 0
    }

    /// Return `true` when `TRXDIR == 1` (`Local -> Host`) has unread VRAM data ready.
    #[inline(always)]
    pub fn is_local_to_host_active(&self) -> bool {
        if self.mtgs_readback_cursor < self.mtgs_readback_qwcs.len() {
            return true;
        }
        if self.mtgs.is_some() {
            return false;
        }
        self.core.is_local_to_host_active()
    }

    /// Read one 128-bit quadword from an active `Local -> Host` (`TRXDIR == 1`) VRAM transfer.
    #[inline]
    pub fn read_local_to_host_qwc(&mut self) -> Option<Reg128> {
        let out = if self.mtgs_readback_cursor < self.mtgs_readback_qwcs.len() {
            let qwc = self.mtgs_readback_qwcs[self.mtgs_readback_cursor];
            self.mtgs_readback_cursor += 1;
            if self.mtgs_readback_cursor >= self.mtgs_readback_qwcs.len() {
                self.mtgs_readback_qwcs.clear();
                self.mtgs_readback_cursor = 0;
            }
            Some(qwc)
        } else if self.mtgs.is_some() {
            None
        } else {
            self.core.read_local_to_host_qwc()
        };
        if out.is_some() {
            if let Some(ref mut rec) = self.recorder {
                rec.record_readfifo2_qwc(&self.core.regs);
            }
        }
        out
    }

    /// Return `true` when `GS_CSR.SIGNAL` (bit 0) is set (`SIGNAL` stall active until cleared).
    #[inline(always)]
    pub const fn signal_stalled(&self) -> bool {
        (self.csr & 1) != 0
    }

    /// Return `true` if internal GS register `reg` can currently be written without stalling.
    ///
    /// A second `SIGNAL` (`0x60`) stalls GS/GIF while `GS_CSR.SIGNAL == 1` (`SEARCH-ONLY`).
    #[inline(always)]
    pub const fn can_accept_internal_reg(&self, reg: u8) -> bool {
        reg != gs_reg::SIGNAL || (self.csr & 1) == 0
    }

    /// Read the most recent 64-bit value written to internal GS register `reg` (`0x00..=0x7F`).
    #[inline(always)]
    pub fn internal_reg(&self, reg: u8) -> u64 {
        if self.mtgs.is_some() {
            self.shadow_raw[usize::from(reg & 0x7F)]
        } else {
            self.core.internal_reg(reg)
        }
    }

    /// Write a 64-bit internal GS register (`0x00..=0x7F`) delivered via GIF.
    ///
    /// Returns `false` if `reg == 0x60` (`SIGNAL`) while `GS_CSR.SIGNAL` (bit 0) is already `1`
    /// (**stall**: `SIGLBLID` and counters are left untouched until EE clears `GS_CSR.SIGNAL`,
    /// `SEARCH-ONLY`). Otherwise applies GS side effects (`SIGNAL`, `FINISH`, `LABEL`, `HWREG`)
    /// and raises `IntcFlags::GS` if unmasked by `GS_IMR`.
    pub fn write_internal_reg(&mut self, reg: u8, data: u64, intc: &mut EeIntc) -> bool {
        if reg == gs_reg::SIGNAL && (self.csr & 1) != 0 {
            return false;
        }
        self.internal_write_count += 1;
        #[cfg(test)]
        if let Some(ref mut log) = self.internal_write_log {
            const MAX_TEST_GS_WRITE_LOG: usize = 262_144;
            if log.len() < MAX_TEST_GS_WRITE_LOG {
                log.push((reg, data));
            }
        }
        self.shadow_raw[usize::from(reg & 0x7F)] = data;
        if let Some(ref mut mtgs) = self.mtgs {
            mtgs.push_internal_reg(reg, data);
            if reg == gs_reg::TRXDIR {
                self.mtgs_readback_qwcs.clear();
                self.mtgs_readback_cursor = 0;
                if (data & 0x3) == 1 {
                    let _ = mtgs.sync_local_to_host(&mut self.mtgs_readback_qwcs);
                } else {
                    mtgs.flush_batch();
                }
            }
        } else {
            if reg == gs_reg::TRXDIR {
                self.mtgs_readback_qwcs.clear();
                self.mtgs_readback_cursor = 0;
            }
            self.core.write_internal_reg(reg, data);
        }
        match reg {
            gs_reg::HWREG => {
                self.hwreg_write_count += 1;
            }
            gs_reg::SIGNAL => {
                let id = data & 0xFFFF_FFFF;
                let idmsk = data >> 32;
                let old_sig = self.siglblid & 0xFFFF_FFFF;
                let new_sig = (old_sig & !idmsk) | (id & idmsk);
                self.siglblid = (self.siglblid & 0xFFFF_FFFF_0000_0000) | new_sig;
                self.csr |= 1;
                if (self.imr & (1 << 8)) == 0 {
                    intc.raise_irq(IntcFlags::GS);
                }
            }
            gs_reg::FINISH => {
                // `SEARCH-ONLY`: setting GS_CSR.FINISH (bit 1) + GS IRQ gated by GS_IMR[9].
                self.csr |= 1 << 1;
                if (self.imr & (1 << 9)) == 0 {
                    intc.raise_irq(IntcFlags::GS);
                }
            }
            gs_reg::LABEL => {
                let id = data & 0xFFFF_FFFF;
                let idmsk = data >> 32;
                let old_lbl = self.siglblid >> 32;
                let new_lbl = (old_lbl & !idmsk) | (id & idmsk);
                self.siglblid = (self.siglblid & 0xFFFF_FFFF) | (new_lbl << 32);
            }
            _ => {}
        }
        true
    }

    /// Toggle `GS_CSR.FIELD` (bit 13) and set `GS_CSR.VSINT` (bit 3) on VBlank start
    /// (`ps2sdk` `ee/libgs/include/libgs.h`, `FETCHED`).
    #[inline(always)]
    pub fn on_vblank_start(&mut self) {
        self.csr ^= 1 << 13;
        self.csr |= 1 << 3;
        self.vblank_count = self.vblank_count.wrapping_add(1);
        if let Some(ref mut rec) = self.recorder {
            let field = if (self.csr & (1 << 13)) != 0 {
                VsyncField::Odd
            } else {
                VsyncField::Even
            };
            rec.record_vsync(field, &self.core.regs);
        }
        if let Some(ref mut mtgs) = self.mtgs {
            mtgs.notify_frame_boundary();
        }
    }

    /// Set `GS_CSR.HSINT` (bit 2) on HBlank (`ps2sdk` `ee/libgs/include/libgs.h`, `FETCHED`).
    #[inline(always)]
    pub fn on_hblank(&mut self) {
        self.csr |= 1 << 2;
    }

    /// Read a 64-bit GS privileged register at `paddr` (`0x1200_0000..=0x1200_1FFF`).
    pub const fn read64(&self, paddr: u32) -> u64 {
        match paddr & 0x1FFF {
            0x0000 => self.pmode,
            0x0010 => self.smode1,
            0x0020 => self.smode2,
            0x0030 => self.srfsh,
            0x0040 => self.synch1,
            0x0050 => self.synch2,
            0x0060 => self.syncv,
            0x0070 => self.dispfb1,
            0x0080 => self.display1,
            0x0090 => self.dispfb2,
            0x00A0 => self.display2,
            0x00B0 => self.extbuf,
            0x00C0 => self.extdata,
            0x00D0 => self.extwrite,
            0x00E0 => self.bgcolor,
            0x1000 => self.csr | GS_CSR_FIXED_BITS,
            0x1010 => self.imr,
            0x1040 => self.busdir,
            0x1080 => self.siglblid,
            _ => 0,
        }
    }

    /// Write a 64-bit GS privileged register at `paddr` (`0x1200_0000..=0x1200_1FFF`).
    pub fn write64(&mut self, paddr: u32, val: u64) {
        let off = paddr & 0x1FFF;
        let old_busdir = self.busdir;
        match off {
            0x0000 => self.pmode = val,
            0x0010 => self.smode1 = val,
            0x0020 => self.smode2 = val,
            0x0030 => self.srfsh = val,
            0x0040 => self.synch1 = val,
            0x0050 => self.synch2 = val,
            0x0060 => self.syncv = val,
            0x0070 => self.dispfb1 = val,
            0x0080 => self.display1 = val,
            0x0090 => self.dispfb2 = val,
            0x00A0 => self.display2 = val,
            0x00B0 => self.extbuf = val,
            0x00C0 => self.extdata = val,
            0x00D0 => self.extwrite = val,
            0x00E0 => self.bgcolor = val,
            0x1000 => {
                // Bits 0..=4 (SIGNAL, FINISH, HSINT, VSINT, EDWINT) write-1-to-clear
                // (`ps2autotests` `tests/gs/signal.cpp` & `ps2sdk` `ee/libgs/include/libgs.h`, `FETCHED`).
                let clear_mask = val & 0x1F;
                self.csr = (self.csr & !clear_mask) | GS_CSR_FIXED_BITS;
                // Bits 8 (FLUSH) or 9 (RESET) act as a hard MTGS synchronization barrier.
                if (val & ((1 << 8) | (1 << 9))) != 0 {
                    if let Some(ref mut mtgs) = self.mtgs {
                        mtgs.sync_barrier(MtgsSyncReason::GsCsrFlushOrReset);
                    }
                }
            }
            0x1010 => self.imr = val,
            0x1040 => {
                self.busdir = val;
                if (old_busdir & 1) == 0 && (val & 1) != 0 {
                    if let Some(ref mut mtgs) = self.mtgs {
                        mtgs.sync_barrier(MtgsSyncReason::GsBusdirToggle);
                    }
                }
            }
            0x1080 => self.siglblid = val,
            _ => {}
        }
        if off <= 0x00E0 {
            self.core.write_privileged_display(off, val);
            if let Some(ref mut rec) = self.recorder {
                rec.mark_priv_dirty();
            }
            if let Some(ref mut mtgs) = self.mtgs {
                mtgs.push_privileged_display(off as u16, val);
            }
        }
    }

    /// Read a 32-bit half of a 64-bit GS privileged register.
    #[inline]
    pub const fn read32(&self, paddr: u32) -> u32 {
        let val64 = self.read64(paddr & !0x7);
        if (paddr & 0x4) != 0 {
            (val64 >> 32) as u32
        } else {
            val64 as u32
        }
    }

    /// Write a 32-bit half of a 64-bit GS privileged register.
    #[inline]
    pub fn write32(&mut self, paddr: u32, val: u32) {
        let aligned = paddr & !0x7;
        let current = self.read64(aligned);
        let updated = if (paddr & 0x4) != 0 {
            if (aligned & 0x1FFF) == 0x1000 {
                // Upper 32-bit write to CSR does not clear low 5 interrupt bits.
                return;
            }
            (current & 0x0000_0000_FFFF_FFFF) | (u64::from(val) << 32)
        } else if (aligned & 0x1FFF) == 0x1000 {
            u64::from(val)
        } else {
            (current & 0xFFFF_FFFF_0000_0000) | u64::from(val)
        };
        self.write64(aligned, updated);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gs_signal_updates_sigid_sets_csr_and_stalls_second_signal_until_cleared() {
        let mut gs = GsPrivilegedStub::new();
        let mut intc = EeIntc::new();

        // Unmask SIGNAL IRQ (clear bit 8 of IMR) and write initial SIGLBLID.
        gs.write64(0x1200_1010, gs.imr & !(1 << 8));
        gs.write64(0x1200_1080, 0x7654_3210_0000_0000);

        // First SIGNAL succeeds.
        assert!(gs.write_internal_reg(gs_reg::SIGNAL, (0xF0 << 32) | 0xF0, &mut intc));
        assert_eq!(gs.csr & 1, 1);
        assert_eq!(gs.siglblid, 0x7654_3210_0000_00F0);
        assert_ne!(intc.stat & IntcFlags::GS.bits(), 0);

        // Second SIGNAL stalls while GS_CSR.SIGNAL == 1; SIGLBLID must not change.
        assert!(!gs.write_internal_reg(
            gs_reg::SIGNAL,
            (0xFFFF_FFFF << 32) | 0xDEAD_BEEF,
            &mut intc
        ));
        assert_eq!(gs.siglblid, 0x7654_3210_0000_00F0);

        // Clearing GS_CSR.SIGNAL (W1C bit 0) allows retry to succeed.
        gs.write64(0x1200_1000, 1);
        assert_eq!(gs.csr & 1, 0);
        gs.write64(0x1200_1080, 0x3333_3333_3333_3333);
        assert!(gs.write_internal_reg(gs_reg::SIGNAL, 0xF0 << 32, &mut intc));
        assert_eq!(gs.csr & 1, 1);
        assert_eq!(gs.siglblid, 0x3333_3333_3333_3303);
    }

    #[test]
    fn gs_label_and_finish_respect_masks_and_imr() {
        let mut gs = GsPrivilegedStub::new();
        let mut intc = EeIntc::new();

        gs.write64(0x1200_1080, 0x0000_0000_7654_3210);
        assert!(gs.write_internal_reg(gs_reg::LABEL, (0xF0 << 32) | 0xF0, &mut intc));
        assert_eq!(gs.siglblid, 0x0000_00F0_7654_3210);
        assert_eq!(gs.csr & 1, 0);

        gs.write64(0x1200_1080, 0x3333_3333_3333_3333);
        assert!(gs.write_internal_reg(gs_reg::LABEL, 0xF0 << 32, &mut intc));
        assert_eq!(gs.siglblid, 0x3333_3303_3333_3333);

        // FINISH with IMR[9] == 1 sets CSR[1] without raising GS IRQ.
        assert!(gs.write_internal_reg(gs_reg::FINISH, 0, &mut intc));
        assert_eq!(gs.csr & (1 << 1), 1 << 1);
        assert_eq!(intc.stat & IntcFlags::GS.bits(), 0);

        // Clear FINISH and unmask IMR[9] -> FINISH raises GS IRQ.
        gs.write64(0x1200_1000, 1 << 1);
        gs.write64(0x1200_1010, gs.imr & !(1 << 9));
        assert!(gs.write_internal_reg(gs_reg::FINISH, 0, &mut intc));
        assert_eq!(gs.csr & (1 << 1), 1 << 1);
        assert_ne!(intc.stat & IntcFlags::GS.bits(), 0);
    }

    #[test]
    fn mtgs_preserves_signal_stall_local_to_host_coherence_and_detach_vram() {
        let mut gs = GsPrivilegedStub::new();
        let mut intc = EeIntc::new();
        gs.attach_mtgs().expect("attach mtgs");
        assert!(gs.is_mtgs_active());

        // 1. SIGNAL stall stays cycle-exact on Thread 1 while MTGS is attached.
        gs.write64(0x1200_1080, 0x1122_3344_0000_0000);
        assert!(gs.write_internal_reg(gs_reg::SIGNAL, (0xFF << 32) | 0x5A, &mut intc));
        assert!(gs.signal_stalled());
        assert_eq!(gs.siglblid, 0x1122_3344_0000_005A);
        assert!(!gs.write_internal_reg(gs_reg::SIGNAL, (0xFF << 32) | 0xA5, &mut intc));
        assert_eq!(gs.siglblid, 0x1122_3344_0000_005A);
        gs.write64(0x1200_1000, 1); // clear SIGNAL
        assert!(!gs.signal_stalled());

        // 2. Render an 8x8 sprite asynchronously, then read back via TRXDIR=1 + BUSDIR=1.
        let writes: &[(u8, u64)] = &[
            (gs_reg::PRMODECONT, 1),
            (gs_reg::FRAME_1, 0x0000_0000_0001_0000),
            (gs_reg::ZBUF_1, 0x0000_0001_0000_0030),
            (gs_reg::XYOFFSET_1, 0),
            (gs_reg::SCISSOR_1, 0x001F_0000_003F_0000),
            (gs_reg::TEST_1, 0x0003_0000),
            (gs_reg::PRIM, 6),
            (gs_reg::XYZ2, 0x0000_0000),
            (gs_reg::RGBAQ, 0x3F80_0000_80DE_ADBE),
            (gs_reg::XYZ2, 0x0080_0080),
            (gs_reg::BITBLTBUF, 0x0000_0000_0001_0000),
            (gs_reg::TRXPOS, 0),
            (gs_reg::TRXREG, (2u64 << 32) | 4u64), // 4x2 PSMCT32 = 2 QWCs
            (gs_reg::TRXDIR, 1),
        ];
        for &(reg, data) in writes {
            assert!(gs.write_internal_reg(reg, data, &mut intc));
        }

        gs.write64(0x1200_1040, 1); // GS_BUSDIR 0 -> 1 sync barrier
        assert!(gs.is_local_to_host_active());
        let q0 = gs.read_local_to_host_qwc().expect("first qwc");
        assert_eq!(
            *q0.u32_lanes(),
            [0x80DE_ADBE, 0x80DE_ADBE, 0x80DE_ADBE, 0x80DE_ADBE]
        );
        // Abort remaining readback mid-transfer with TRXDIR=3 and verify coherence.
        assert!(gs.write_internal_reg(gs_reg::TRXDIR, 3, &mut intc));
        assert!(!gs.is_local_to_host_active());
        assert_eq!(gs.read_local_to_host_qwc(), None);

        // GS_CSR.FLUSH barrier + detach moves VRAM back to Thread 1.
        gs.write64(0x1200_1000, 1 << 8);
        let stats = gs.detach_mtgs().expect("mtgs stats");
        assert!(!gs.is_mtgs_active());
        assert!(stats.sync_local_to_host >= 1);
        assert!(stats.sync_busdir_toggle >= 1);
        assert!(stats.sync_csr_flush_or_reset >= 1);
        assert_eq!(
            gs.core
                .vram
                .read_pixel_raw(ps2_gs::PixelFormat::Psmct32, 0, 1, 3, 3),
            0x80DE_ADBE
        );
    }
}

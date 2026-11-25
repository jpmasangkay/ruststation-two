//! Clean-room Blueprint §7 binary `.gs` stream recorder (`BLUEPRINT_GS_STATE_VERSION_V1 = 1`).
//!
//! Zero `unsafe`, zero `zstd` dependency in `ps2-core` (callers may wrap any `Write + Send`,
//! such as a Zstd stream writer in `ps2-gs-runner` / `ps2-autotest`), and zero overhead when
//! recording is disabled (`Option<Box<GsDumpRecorder>>` is `None`).

#![forbid(unsafe_code)]

use std::io::{self, Write};

use ps2_common::Reg128;
use ps2_gs::vram::VRAM_SIZE_BYTES;
use ps2_gs::{GsRegs, GsVram, VsyncField, PRIVILEGED_REGS_SNAPSHOT_BYTES};

/// Clean-room Blueprint §7 binary state schema version (`1`).
pub const BLUEPRINT_GS_STATE_VERSION_V1: u32 = 1;

/// Byte length of the serialized 128-entry raw internal GS register array (`128 * 8 = 1024`).
pub const GS_INTERNAL_REGS_BYTES: usize = 128 * 8;

/// Exact `state_size` for [`BLUEPRINT_GS_STATE_VERSION_V1`]:
/// `u32 state_version` (`4`) + `[u64; 128]` internal regs (`1024`) + `4 MiB` eDRAM (`4_194_304`).
pub const BLUEPRINT_STATE_SIZE_V1: u32 =
    4 + (GS_INTERNAL_REGS_BYTES as u32) + (VRAM_SIZE_BYTES as u32);

/// Explicit upper bound on uncompressed bytes written to a recorded `.gs` stream (`256 MiB`).
pub const MAX_RECORD_BYTES: u64 = 256 * 1024 * 1024;

/// Explicit upper bound on opcode records emitted in a single recorded `.gs` stream.
pub const MAX_RECORD_OPCODES: usize = 10_000_000;

/// Coalescing chunk cap per `0x00` Transfer opcode (`4,096` QWCs = `64 KiB`).
pub const MAX_RECORD_TRANSFER_QWC: usize = 4_096;

/// Explicit upper bound on a single coalesced `0x02` ReadFIFO2 opcode (`1,048,576` QWCs).
pub const MAX_RECORD_READFIFO2_QWC: u32 = 1_048_576;

mod gs_opcode {
    pub const TRANSFER: u8 = 0x00;
    pub const VSYNC: u8 = 0x01;
    pub const READ_FIFO2: u8 = 0x02;
    pub const REGISTERS: u8 = 0x03;
}

/// Summary statistics returned by [`GsDumpRecorder::finish`].
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct GsDumpRecordStats {
    pub bytes_written: u64,
    pub transfer_opcodes: usize,
    pub qwcs_recorded: u64,
    pub vsync_opcodes: usize,
    pub read_fifo2_opcodes: usize,
    pub read_fifo2_qwcs: u64,
    pub registers_opcodes: usize,
    pub truncated_by_limit: bool,
}

/// Streaming clean-room `.gs` recorder attached to [`crate::bus::GsPrivilegedStub`].
pub struct GsDumpRecorder {
    writer: Box<dyn Write + Send>,
    pending_path: Option<u8>,
    pending_qwcs: Vec<Reg128>,
    pending_readfifo2_qwcs: u32,
    priv_dirty: bool,
    priv_buf: Box<[u8]>,
    opcodes_emitted: usize,
    stats: GsDumpRecordStats,
    io_error: Option<io::Error>,
}

impl std::fmt::Debug for GsDumpRecorder {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GsDumpRecorder")
            .field("pending_path", &self.pending_path)
            .field("pending_qwcs_len", &self.pending_qwcs.len())
            .field("pending_readfifo2_qwcs", &self.pending_readfifo2_qwcs)
            .field("priv_dirty", &self.priv_dirty)
            .field("stats", &self.stats)
            .field("has_io_error", &self.io_error.is_some())
            .finish()
    }
}

impl GsDumpRecorder {
    /// Create a new recorder and immediately emit the Blueprint §7 header (`crc`, `state_size`,
    /// `state_version = 1`, `[u64; 128]` internal regs, `4 MiB` eDRAM, and `8 KiB` privileged regs).
    pub fn new(
        mut writer: Box<dyn Write + Send>,
        crc: u32,
        initial_raw_regs: &[u64; 128],
        initial_vram: &GsVram,
        initial_regs: &GsRegs,
    ) -> io::Result<Self> {
        writer.write_all(&crc.to_le_bytes())?;
        writer.write_all(&BLUEPRINT_STATE_SIZE_V1.to_le_bytes())?;
        writer.write_all(&BLUEPRINT_GS_STATE_VERSION_V1.to_le_bytes())?;
        for &reg in initial_raw_regs {
            writer.write_all(&reg.to_le_bytes())?;
        }

        let mut vram_bytes = vec![0u8; VRAM_SIZE_BYTES];
        let _ = initial_vram.write_bytes_to(&mut vram_bytes);
        writer.write_all(&vram_bytes)?;

        let mut priv_buf = vec![0u8; PRIVILEGED_REGS_SNAPSHOT_BYTES].into_boxed_slice();
        let _ = initial_regs.write_privileged_snapshot_to(&mut priv_buf);
        writer.write_all(&priv_buf)?;

        let header_bytes = 12u64
            + (GS_INTERNAL_REGS_BYTES as u64)
            + (VRAM_SIZE_BYTES as u64)
            + (PRIVILEGED_REGS_SNAPSHOT_BYTES as u64);

        Ok(Self {
            writer,
            pending_path: None,
            pending_qwcs: Vec::with_capacity(MAX_RECORD_TRANSFER_QWC),
            pending_readfifo2_qwcs: 0,
            priv_dirty: false,
            priv_buf,
            opcodes_emitted: 0,
            stats: GsDumpRecordStats {
                bytes_written: header_bytes,
                ..GsDumpRecordStats::default()
            },
            io_error: None,
        })
    }

    /// Return current cumulative recording statistics.
    #[inline]
    pub const fn stats(&self) -> GsDumpRecordStats {
        self.stats
    }

    /// Mark privileged PCRTC display registers (`0x0000..=0x00E0`) dirty so one `0x03 Registers`
    /// snapshot is lazily emitted before the next Transfer, ReadFIFO2, VSync, or finish boundary.
    pub fn mark_priv_dirty(&mut self) {
        if self.io_error.is_some() || self.stats.truncated_by_limit {
            return;
        }
        // Flush any earlier GIF QWCs or ReadFIFO2 drains first so they execute under prior display regs.
        self.flush_pending_transfer();
        self.flush_pending_readfifo2();
        self.priv_dirty = true;
    }

    /// Record one committed 128-bit GIF quadword on `path` (`0=PATH1`, `1=PATH2`, `2=PATH3`).
    pub fn record_gif_qwc(&mut self, path: u8, qwc: Reg128, current_regs: &GsRegs) {
        debug_assert!(path <= 2);
        if path > 2 || self.io_error.is_some() || self.stats.truncated_by_limit {
            return;
        }
        self.flush_pending_readfifo2();
        if self.priv_dirty {
            self.flush_pending_transfer();
            self.emit_registers_snapshot(current_regs);
            if self.io_error.is_some() || self.stats.truncated_by_limit {
                return;
            }
        }
        if self.pending_path != Some(path) || self.pending_qwcs.len() >= MAX_RECORD_TRANSFER_QWC {
            self.flush_pending_transfer();
            self.pending_path = Some(path);
        }
        self.pending_qwcs.push(qwc);
    }

    /// Record one drained `LOCAL -> HOST` (`TRXDIR=1`) quadword (`0x02 ReadFIFO2`).
    pub fn record_readfifo2_qwc(&mut self, current_regs: &GsRegs) {
        if self.io_error.is_some() || self.stats.truncated_by_limit {
            return;
        }
        self.flush_pending_transfer();
        if self.priv_dirty {
            self.emit_registers_snapshot(current_regs);
            if self.io_error.is_some() || self.stats.truncated_by_limit {
                return;
            }
        }
        self.pending_readfifo2_qwcs = self.pending_readfifo2_qwcs.saturating_add(1);
        if self.pending_readfifo2_qwcs >= MAX_RECORD_READFIFO2_QWC {
            self.flush_pending_readfifo2();
        }
    }

    /// Record one VSync field boundary (`0x01 VSync`), flushing any prior transfers and dirty regs.
    pub fn record_vsync(&mut self, field: VsyncField, current_regs: &GsRegs) {
        if self.io_error.is_some() || self.stats.truncated_by_limit {
            return;
        }
        self.flush_pending_transfer();
        self.flush_pending_readfifo2();
        if self.priv_dirty {
            self.emit_registers_snapshot(current_regs);
        }
        if !self.reserve_opcode(2) {
            return;
        }
        if let Err(err) = self.writer.write_all(&[gs_opcode::VSYNC, field as u8]) {
            self.io_error = Some(err);
            return;
        }
        self.stats.vsync_opcodes += 1;
    }

    /// Flush all buffered records, finalize the underlying writer, and return summary statistics.
    pub fn finish(mut self, current_regs: &GsRegs) -> io::Result<GsDumpRecordStats> {
        if self.io_error.is_none() && !self.stats.truncated_by_limit {
            self.flush_pending_transfer();
            self.flush_pending_readfifo2();
            if self.priv_dirty {
                self.emit_registers_snapshot(current_regs);
            }
        }
        if let Some(err) = self.io_error.take() {
            return Err(err);
        }
        self.writer.flush()?;
        Ok(self.stats)
    }

    fn reserve_opcode(&mut self, payload_bytes: u64) -> bool {
        if self.io_error.is_some() || self.stats.truncated_by_limit {
            return false;
        }
        let next_bytes = self.stats.bytes_written.saturating_add(payload_bytes);
        if self.opcodes_emitted >= MAX_RECORD_OPCODES || next_bytes > MAX_RECORD_BYTES {
            self.stats.truncated_by_limit = true;
            return false;
        }
        self.opcodes_emitted += 1;
        self.stats.bytes_written = next_bytes;
        true
    }

    fn flush_pending_transfer(&mut self) {
        if self.pending_qwcs.is_empty() {
            return;
        }
        let Some(path) = self.pending_path.take() else {
            self.pending_qwcs.clear();
            return;
        };
        let qwc_len = self.pending_qwcs.len();
        let size_bytes = (qwc_len * 16) as u32;
        if !self.reserve_opcode(6u64 + u64::from(size_bytes)) {
            self.pending_qwcs.clear();
            return;
        }
        let mut header = [0u8; 6];
        header[0] = gs_opcode::TRANSFER;
        header[1] = path;
        header[2..6].copy_from_slice(&size_bytes.to_le_bytes());
        if let Err(err) = self.writer.write_all(&header) {
            self.io_error = Some(err);
            self.pending_qwcs.clear();
            return;
        }
        for qwc in &self.pending_qwcs {
            let mut raw = [0u8; 16];
            raw[0..8].copy_from_slice(&qwc.lo_u64().to_le_bytes());
            raw[8..16].copy_from_slice(&qwc.hi_u64().to_le_bytes());
            if let Err(err) = self.writer.write_all(&raw) {
                self.io_error = Some(err);
                self.pending_qwcs.clear();
                return;
            }
        }
        self.pending_qwcs.clear();
        self.stats.transfer_opcodes += 1;
        self.stats.qwcs_recorded = self.stats.qwcs_recorded.saturating_add(qwc_len as u64);
    }

    fn flush_pending_readfifo2(&mut self) {
        if self.pending_readfifo2_qwcs == 0 {
            return;
        }
        let count = self.pending_readfifo2_qwcs;
        self.pending_readfifo2_qwcs = 0;
        if !self.reserve_opcode(5) {
            return;
        }
        let mut buf = [0u8; 5];
        buf[0] = gs_opcode::READ_FIFO2;
        buf[1..5].copy_from_slice(&count.to_le_bytes());
        if let Err(err) = self.writer.write_all(&buf) {
            self.io_error = Some(err);
            return;
        }
        self.stats.read_fifo2_opcodes += 1;
        self.stats.read_fifo2_qwcs = self.stats.read_fifo2_qwcs.saturating_add(u64::from(count));
    }

    fn emit_registers_snapshot(&mut self, current_regs: &GsRegs) {
        self.priv_dirty = false;
        let record_len = 1u64 + (PRIVILEGED_REGS_SNAPSHOT_BYTES as u64);
        if !self.reserve_opcode(record_len) {
            return;
        }
        let _ = current_regs.write_privileged_snapshot_to(&mut self.priv_buf);
        if let Err(err) = self.writer.write_all(&[gs_opcode::REGISTERS]) {
            self.io_error = Some(err);
            return;
        }
        if let Err(err) = self.writer.write_all(&self.priv_buf) {
            self.io_error = Some(err);
            return;
        }
        self.stats.registers_opcodes += 1;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{Arc, Mutex};

    #[derive(Clone, Default)]
    struct SharedBuf(Arc<Mutex<Vec<u8>>>);

    impl Write for SharedBuf {
        fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
            let mut guard = self.0.lock().expect("lock");
            guard.extend_from_slice(buf);
            Ok(buf.len())
        }
        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }

    #[test]
    fn gs_dump_recorder_emits_valid_v1_header_coalesced_paths_regs_readfifo2_and_vsync() {
        let sink = SharedBuf::default();
        let regs = GsRegs::new();
        let vram = GsVram::new();
        let mut rec =
            GsDumpRecorder::new(Box::new(sink.clone()), 0xABCD_1234, &regs.raw, &vram, &regs)
                .expect("new recorder");

        // Interleave PATH3, PATH1, dirty priv regs, ReadFIFO2, and VSync.
        rec.record_gif_qwc(2, Reg128::from_u64_pair(1, 2), &regs);
        rec.record_gif_qwc(2, Reg128::from_u64_pair(3, 4), &regs);
        rec.record_gif_qwc(0, Reg128::from_u64_pair(5, 6), &regs);

        let mut updated_regs = GsRegs::new();
        updated_regs.write_privileged_display(0x0000, 0x0002); // PMODE EN2=1
        updated_regs.write_privileged_display(0x00E0, 0x0011_2233); // BGCOLOR
        rec.mark_priv_dirty();
        rec.mark_priv_dirty(); // coalesces into one 0x03 snapshot!

        rec.record_readfifo2_qwc(&updated_regs);
        rec.record_readfifo2_qwc(&updated_regs);
        rec.record_vsync(VsyncField::Odd, &updated_regs);

        let stats = rec.finish(&updated_regs).expect("finish");
        assert!(!stats.truncated_by_limit);
        assert_eq!(stats.transfer_opcodes, 2); // 1 coalesced PATH3 (2 QWC) + 1 PATH1 (1 QWC)
        assert_eq!(stats.qwcs_recorded, 3);
        assert_eq!(stats.registers_opcodes, 1);
        assert_eq!(stats.read_fifo2_opcodes, 1);
        assert_eq!(stats.read_fifo2_qwcs, 2);
        assert_eq!(stats.vsync_opcodes, 1);

        let bytes = sink.0.lock().expect("lock").clone();
        assert_eq!(bytes.len() as u64, stats.bytes_written);
        assert_eq!(
            u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]),
            0xABCD_1234
        );
        assert_eq!(
            u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]),
            BLUEPRINT_STATE_SIZE_V1
        );
        assert_eq!(
            u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]),
            BLUEPRINT_GS_STATE_VERSION_V1
        );

        let mut pos =
            12 + GS_INTERNAL_REGS_BYTES + VRAM_SIZE_BYTES + PRIVILEGED_REGS_SNAPSHOT_BYTES;
        // Opcode 1: Transfer PATH3 (2 QWCs = 32 bytes)
        assert_eq!(bytes[pos], gs_opcode::TRANSFER);
        assert_eq!(bytes[pos + 1], 2);
        assert_eq!(
            u32::from_le_bytes([
                bytes[pos + 2],
                bytes[pos + 3],
                bytes[pos + 4],
                bytes[pos + 5]
            ]),
            32
        );
        pos += 6 + 32;
        // Opcode 2: Transfer PATH1 (1 QWC = 16 bytes)
        assert_eq!(bytes[pos], gs_opcode::TRANSFER);
        assert_eq!(bytes[pos + 1], 0);
        assert_eq!(
            u32::from_le_bytes([
                bytes[pos + 2],
                bytes[pos + 3],
                bytes[pos + 4],
                bytes[pos + 5]
            ]),
            16
        );
        pos += 6 + 16;
        // Opcode 3: Registers (8192 bytes)
        assert_eq!(bytes[pos], gs_opcode::REGISTERS);
        pos += 1;
        assert_eq!(
            u64::from_le_bytes(bytes[pos..pos + 8].try_into().expect("pmode")),
            0x0002
        );
        pos += PRIVILEGED_REGS_SNAPSHOT_BYTES;
        // Opcode 4: ReadFIFO2 (2 QWCs)
        assert_eq!(bytes[pos], gs_opcode::READ_FIFO2);
        assert_eq!(
            u32::from_le_bytes([
                bytes[pos + 1],
                bytes[pos + 2],
                bytes[pos + 3],
                bytes[pos + 4]
            ]),
            2
        );
        pos += 5;
        // Opcode 5: VSync Odd
        assert_eq!(bytes[pos], gs_opcode::VSYNC);
        assert_eq!(bytes[pos + 1], VsyncField::Odd as u8);
        pos += 2;
        assert_eq!(pos, bytes.len());
    }
}

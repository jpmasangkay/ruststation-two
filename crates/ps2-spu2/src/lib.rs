//! PlayStation 2 Sound Processing Unit 2 (`SPU2`, `0x1F90_0000..=0x1F90_07FF`).
//!
//! Platform-independent, `#![forbid(unsafe_code)]`, allocation-free hot audio synthesis path.
//!
//! Primary clean-room sources (`FETCHED`):
//! - `ps2sdk` (`AFL-2.0`): `common/include/spu2_mmio_hwport.h`, `common/include/libsd-common.h`,
//!   `iop/sound/libsd/include/spu2regs.h`, `iop/sound/libsd/src/{freesd,block,voice}.c`.
//! - `Play!` (`BSD-2-Clause`): `Source/iop/Iop_Spu2.{h,cpp}`, `Iop_Spu2_Core.{h,cpp}`,
//!   `Iop_SpuBase.{h,cpp}`.
//! - `local/ps2tek/index.html`: `#iomaps` (L288–310), `#spu2autodma` (L3445–3471).
//! - `nocash psx-spx` (`https://problemkaputt.de/psx-spx.htm`): 512-entry 4-tap Gaussian
//!   interpolation table & ADPCM filter specification.

#![forbid(unsafe_code)]

pub mod adpcm;
pub mod adsr;
pub mod core;
pub mod regs;
pub mod reverb;

use crate::core::{Spu2Core, ADMA_BLOCK_HALFWORDS};

/// SPU2 native output sample rate (`48,000 Hz`, `768` IOP cycles = `6,144` EE cycles per sample).
pub const SPU2_SAMPLE_RATE_HZ: u32 = 48_000;

/// SPU2 shared Work RAM size in bytes (`2 MiB`, `ps2tek` `#memorymap`, `FETCHED`).
pub const SPU2_RAM_BYTES: usize = 2 * 1024 * 1024;

/// SPU2 shared Work RAM size in 16-bit halfwords (`1,048,576` halfwords).
pub const SPU2_RAM_HALFWORDS: usize = SPU2_RAM_BYTES / 2;

/// Explicit upper bound on stereo PCM frames retained in [`StereoPcmRing`].
pub const MAX_PCM_RING_FRAMES: usize = 4096;

/// Explicit upper bound on samples stepped in a single [`Spu2::step_samples`] call.
pub const MAX_STEP_SAMPLES: u32 = 4096;

/// Fixed-capacity, allocation-free stereo `i16` PCM output ring buffer (`48 kHz`).
#[derive(Clone, Debug)]
pub struct StereoPcmRing {
    frames: Box<[[i16; 2]]>,
    head: usize,
    tail: usize,
    len: usize,
}

impl Default for StereoPcmRing {
    fn default() -> Self {
        Self::new()
    }
}

impl StereoPcmRing {
    pub fn new() -> Self {
        Self {
            frames: vec![[0i16; 2]; MAX_PCM_RING_FRAMES].into_boxed_slice(),
            head: 0,
            tail: 0,
            len: 0,
        }
    }

    #[inline(always)]
    pub const fn len(&self) -> usize {
        self.len
    }

    #[inline(always)]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Push one stereo frame `(left, right)`, overwriting the oldest frame if full.
    #[inline]
    pub fn push(&mut self, frame: [i16; 2]) {
        self.frames[self.tail] = frame;
        self.tail = (self.tail + 1) % MAX_PCM_RING_FRAMES;
        if self.len == MAX_PCM_RING_FRAMES {
            self.head = (self.head + 1) % MAX_PCM_RING_FRAMES;
        } else {
            self.len += 1;
        }
    }

    /// Pop the oldest stereo frame `(left, right)`, or `None` if empty.
    #[inline]
    pub fn pop(&mut self) -> Option<[i16; 2]> {
        if self.len == 0 {
            return None;
        }
        let frame = self.frames[self.head];
        self.head = (self.head + 1) % MAX_PCM_RING_FRAMES;
        self.len -= 1;
        Some(frame)
    }

    /// Drain up to `dst.len()` stereo frames into `dst` and return the count drained.
    pub fn drain_into(&mut self, dst: &mut [[i16; 2]]) -> usize {
        let count = dst.len().min(self.len);
        for slot in dst.iter_mut().take(count) {
            *slot = self.frames[self.head];
            self.head = (self.head + 1) % MAX_PCM_RING_FRAMES;
        }
        self.len -= count;
        count
    }

    pub fn clear(&mut self) {
        self.head = 0;
        self.tail = 0;
        self.len = 0;
    }
}

/// Dual-core PlayStation 2 SPU2 sound processor (`Core 0` + `Core 1`, `48` voices, `2 MiB` RAM).
#[derive(Clone, Debug)]
pub struct Spu2 {
    /// Shared 2 MiB SPU2 Work RAM (`1,048,576` 16-bit halfwords).
    pub ram: Box<[u16]>,
    /// Core 0 (`0x1F90_0000..=0x1F90_03FF`) and Core 1 (`0x1F90_0400..=0x1F90_075F`).
    pub cores: [Spu2Core; 2],
    /// `0x1F90_07C0` (`SPDIF_OUT`).
    pub spdif_out: u16,
    /// `0x1F90_07C2` (`SPDIF_IRQINFO`; bits `2` and `3` mirror Core 0 / Core 1 `irq_pending`).
    pub spdif_irqinfo: u16,
    /// `0x1F90_07C4` (reserved/latch).
    pub spdif_unk7c4: u16,
    /// `0x1F90_07C6` (`SPDIF_MODE`).
    pub spdif_mode: u16,
    /// `0x1F90_07C8` (`SPDIF_MEDIA`).
    pub spdif_media: u16,
    /// `0x1F90_07CA` (reserved/latch).
    pub spdif_unk7ca: u16,
    /// `0x1F90_07CC` (`SPDIF_COPY`).
    pub spdif_copy: u16,
    /// 48 kHz stereo PCM output ring buffer.
    pub pcm_out: StereoPcmRing,
    /// Total 48 kHz samples synthesized since reset.
    pub samples_generated: u64,
}

impl Default for Spu2 {
    fn default() -> Self {
        Self::new()
    }
}

impl Spu2 {
    /// Create a reset-initialized [`Spu2`] with 2 MiB zeroed Work RAM.
    pub fn new() -> Self {
        Self {
            ram: vec![0u16; SPU2_RAM_HALFWORDS].into_boxed_slice(),
            cores: [Spu2Core::new(0), Spu2Core::new(1)],
            spdif_out: 0,
            spdif_irqinfo: 0,
            spdif_unk7c4: 0,
            spdif_mode: 0,
            spdif_media: 0,
            spdif_unk7ca: 0,
            spdif_copy: 0,
            pcm_out: StereoPcmRing::new(),
            samples_generated: 0,
        }
    }

    /// Return `true` if either core currently has a latched `IRQA` interrupt pending.
    #[inline(always)]
    pub const fn any_irq_pending(&self) -> bool {
        self.cores[0].irq_pending || self.cores[1].irq_pending
    }

    /// Return `true` if `core_idx` (`0` or `1`) has ADMA write enabled and a free 1024-byte `MEMIN` buffer.
    #[inline(always)]
    pub const fn adma_needs_block(&self, core_idx: usize) -> bool {
        if core_idx >= 2 {
            return false;
        }
        self.cores[core_idx].is_adma_write_active() && self.cores[core_idx].adma.needs_refill()
    }

    /// Push one `1024`-byte (`512`-halfword) stereo `ADMA` block into `core_idx`'s `MEMIN` buffer.
    /// Returns `true` if an `IRQA` interrupt edge was raised.
    #[inline]
    pub fn adma_push_block(
        &mut self,
        core_idx: usize,
        block: &[u16; ADMA_BLOCK_HALFWORDS],
    ) -> bool {
        if core_idx >= 2 {
            return false;
        }
        self.cores[core_idx].adma_push_block(&mut self.ram, block)
    }

    /// Write one 16-bit halfword via IOP Voice DMA (`Ch 4` / `Ch 7`, `IOP -> SPU2`).
    /// Returns `true` if an `IRQA` interrupt edge was raised.
    #[inline]
    pub fn dma_write_halfword(&mut self, core_idx: usize, val: u16) -> bool {
        if core_idx >= 2 {
            return false;
        }
        self.cores[core_idx].dma_write_halfword(&mut self.ram, val)
    }

    /// Read one 16-bit halfword via IOP Voice DMA (`Ch 4` / `Ch 7`, `SPU2 -> IOP`).
    /// Returns `(halfword, irq_edge)`.
    #[inline]
    pub fn dma_read_halfword(&mut self, core_idx: usize) -> (u16, bool) {
        if core_idx >= 2 {
            return (0, false);
        }
        self.cores[core_idx].dma_read_halfword(&self.ram)
    }

    /// Mark a Voice DMA transfer complete on `core_idx` (sets `STATX` bit 7).
    #[inline]
    pub fn mark_voice_dma_complete(&mut self, core_idx: usize) {
        if core_idx < 2 {
            self.cores[core_idx].mark_voice_dma_complete();
        }
    }

    /// Synthesize `count` stereo 48 kHz samples (clamped to [`MAX_STEP_SAMPLES`]), routing
    /// Core 0 output into Core 1 external input (`AVOLL`/`AVOLR`) and appending final stereo
    /// frames into [`Self::pcm_out`].
    ///
    /// Returns `true` if any core raised a rising `IRQA` interrupt edge (`IopIrqFlags::SPU2`).
    pub fn step_samples(&mut self, count: u32) -> bool {
        let n = count.min(MAX_STEP_SAMPLES);
        let mut irq_edge = false;
        for _ in 0..n {
            let (c0_out, e0) = self.cores[0].step_sample(&mut self.ram, [0, 0]);
            let (c1_out, e1) = self.cores[1].step_sample(&mut self.ram, c0_out);
            irq_edge |= e0 || e1;

            // On PS2 hardware, Core 0 outputs exclusively into Core 1's external input
            // (`AVOLL`/`AVOLR`, gated by Core 1 `CORE_ATTR.EX_INPUT_ENABLE` and `MMIX[11:8]`),
            // and Core 1 drives the final stereo DAC output.
            self.pcm_out.push(c1_out);
            self.samples_generated = self.samples_generated.wrapping_add(1);
        }
        irq_edge
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::adpcm::{decode_adpcm_block, gaussian_interpolate, GAUSS_TABLE};
    use crate::adsr::AdsrPhase;
    use crate::core::{core_attr, statx_bits};

    #[test]
    fn gaussian_table_sums_match_hardware_bounds_for_all_256_indices() {
        // `nocash psx-spx` (`FETCHED`): for every fractional index `i in 0..=255`,
        // the 4 taps sum to `0x7F7F..=0x7F81` (preventing signed 16-bit overflow).
        for i in 0..=255usize {
            let sum = i32::from(GAUSS_TABLE[0x0FF - i])
                + i32::from(GAUSS_TABLE[0x1FF - i])
                + i32::from(GAUSS_TABLE[0x100 + i])
                + i32::from(GAUSS_TABLE[i]);
            assert!(
                (0x7F7F..=0x7F81).contains(&sum),
                "Gaussian tap sum out of hardware bounds at i={i:#04X}: got {sum:#06X}"
            );
            // Constant DC signal must interpolate within ~1% of unity without clipping.
            let dc = gaussian_interpolate(16_384, 16_384, 16_384, 16_384, i as u8);
            assert!(
                (16_250..=16_384).contains(&dc),
                "DC Gaussian output out of range at i={i:#04X}: {dc}"
            );
        }
    }

    #[test]
    fn register_map_matches_ps2sdk_and_play_kon_koff_statx_and_irqinfo() {
        let mut spu = Spu2::new();

        // Verify `0x190 = VMIXR`, `0x194 = VMIXER`, `0x1A0 = KON`, `0x1A4 = KOFF` (not ps2tek typo).
        spu.write16(0x0190, 0xAAAA);
        spu.write16(0x0192, 0x0055);
        spu.write16(0x0194, 0x1234);
        spu.write16(0x0196, 0x0078);
        assert_eq!(spu.read16(0x0190), 0xAAAA);
        assert_eq!(spu.read16(0x0192), 0x0055);
        assert_eq!(spu.read16(0x0194), 0x1234);
        assert_eq!(spu.read16(0x0196), 0x0078);
        assert_eq!(spu.cores[0].vmixr, 0x0055_AAAA);
        assert_eq!(spu.cores[0].vmixer, 0x0078_1234);
        assert_eq!(spu.cores[0].voices[0].adsr.phase, AdsrPhase::Stopped);

        // `KON_HI` (`0x1A0`) starts voice 0 (`Attack`); `KOFF_HI` (`0x1A4`) transitions to `Release`.
        spu.write16(0x01A0, 0x0001);
        assert_eq!(spu.cores[0].voices[0].adsr.phase, AdsrPhase::Attack);
        spu.write16(0x01A4, 0x0001);
        assert_eq!(spu.cores[0].voices[0].adsr.phase, AdsrPhase::Release);

        // Core 1 offsets live at `+0x400` and `0x788..=0x7AF`.
        spu.write16(0x05A0, 0x0002);
        assert_eq!(spu.cores[1].voices[1].adsr.phase, AdsrPhase::Attack);
        spu.write16(0x0760, 0x3FFF); // Core 0 MVOLL
        spu.write16(0x0788, 0x2AAA); // Core 1 MVOLL
        assert_eq!(spu.read16(0x0760), 0x3FFF);
        assert_eq!(spu.read16(0x0788), 0x2AAA);

        // `STATX` (`0x344` / `0x744`) is 0 on reset, sets bit 7 on DMA completion, clears on `CORE_DMA = 0`.
        assert_eq!(spu.read16(0x0344) & 0x7FF, 0);
        spu.mark_voice_dma_complete(0);
        assert_ne!(spu.read16(0x0344) & statx_bits::DMA_READY, 0);
        spu.write16(0x019A, core_attr::CORE_ENABLE | core_attr::UNMUTE);
        assert_eq!(spu.read16(0x0344) & 0x7FF, 0);

        // Second 2 KB SSBUS SPU2 window (`0x0800..=0x0FFF`, e.g. `scph10000` `LIBSD` `0x0B60`/`0x0B62`)
        // ignores writes and reads `0` without aliasing Core 0 registers (`0x0360` / `0x0760`).
        spu.write16(0x0B60, 0x1234);
        spu.write16(0x0B62, 0x5678);
        assert_eq!(spu.read16(0x0B60), 0);
        assert_eq!(spu.read16(0x0760), 0x3FFF);
    }

    #[test]
    fn adpcm_decode_filters_and_loop_flags_work() {
        // Filter 1 (f0=60, f1=0), shift 0, flags=0x05 (loop_start | loop_end), nibbles = +1,+1,...
        let mut block = [0u16; 8];
        block[0] = (0x05u16 << 8) | 0x10; // filter=1, shift=0, flags=0x05
        block[1] = 0x1111; // 4 nibbles of +1
        let mut s1 = 0;
        let mut s2 = 0;
        let mut out = [0i16; 28];
        let flags = decode_adpcm_block(&block, &mut s1, &mut s2, &mut out);
        assert!(flags.loop_start);
        assert!(flags.loop_end);
        assert!(!flags.loop_repeat);
        // Sample 0: raw = 1 << 12 = 4096, predicted = 4096.
        // Sample 1: raw = 4096 + (4096 * 60 + 32) >> 6 = 4096 + 3840 = 7936.
        assert_eq!(out[0], 4096);
        assert_eq!(out[1], 7936);
        assert!(out[2] > out[1]);
    }

    #[test]
    fn voice_synthesis_adsr_endx_and_irqa_trigger_work() {
        let mut spu = Spu2::new();
        // Write a looping ADPCM block at halfword addr `0x2800` via manual `STD` IO mode (`freesd` flow).
        spu.write16(0x01A8, 0x0000);
        spu.write16(0x01AA, 0x2800);
        // Header: filter=0, shift=0, flags=0x01 (loop_end, no repeat -> sets ENDX and stops).
        spu.write16(0x01AC, 0x0100);
        for _ in 1..8 {
            spu.write16(0x01AC, 0x2222); // constant positive nibbles
        }
        // Trigger manual IO transfer (`SD_DMA_IO`) with IRQA armed at `0x2804`.
        spu.write16(0x019C, 0x0000);
        spu.write16(0x019E, 0x2804);
        let io_irq = spu.write16(
            0x019A,
            core_attr::CORE_ENABLE | core_attr::UNMUTE | core_attr::IRQ_ENABLE | core_attr::DMA_IO,
        );
        assert!(io_irq, "IO write crossing IRQA=0x2804 must raise IRQ edge");
        assert_ne!(
            spu.read16(0x07C2) & 0x0004,
            0,
            "IRQINFO bit 2 must reflect Core 0 IRQ"
        );
        assert_eq!(spu.ram[0x2800], 0x0100);

        // Clear IRQ by disabling IRQ bit in CORE_ATTR, then re-enable without IRQ for synthesis test.
        spu.write16(0x019A, core_attr::CORE_ENABLE | core_attr::UNMUTE);
        assert_eq!(spu.read16(0x07C2) & 0x0004, 0);

        // Route Core 0 through Core 1 external input (matching hardware `libsd` `InitSpu2`).
        spu.write16(
            0x059A,
            core_attr::CORE_ENABLE | core_attr::UNMUTE | core_attr::EX_INPUT_ENABLE,
        );
        spu.write16(0x0598, 0x0C00); // Core 1 MMIX: external input dry L+R
        spu.write16(0x0788, 0x3FFF); // Core 1 MVOLL
        spu.write16(0x078A, 0x3FFF); // Core 1 MVOLR
        spu.write16(0x0790, 0x7FFF); // Core 1 AVOLL
        spu.write16(0x0792, 0x7FFF); // Core 1 AVOLR

        // Configure Voice 0 on Core 0: fast attack, full volume, pitch=0x1000 (1:1 48 kHz), SSA=0x2800.
        spu.write16(0x0000, 0x3FFF); // VOLL
        spu.write16(0x0002, 0x3FFF); // VOLR
        spu.write16(0x0004, 0x1000); // PITCH
        spu.write16(0x0006, 0x000F); // ADSR1: attack_rate=0 (fastest), decay=0, sustain_level=15
        spu.write16(0x0008, 0x0000); // ADSR2: release_rate=0
        spu.write16(0x01C0, 0x0000); // SSA_HI
        spu.write16(0x01C2, 0x2800); // SSA_LO
        spu.write16(0x0188, 0x0001); // VMIXL voice 0
        spu.write16(0x0190, 0x0001); // VMIXR voice 0
        spu.write16(0x0760, 0x3FFF); // MVOLL
        spu.write16(0x0762, 0x3FFF); // MVOLR
        spu.write16(0x01A0, 0x0001); // KON voice 0

        spu.step_samples(40);
        assert_eq!(spu.pcm_out.len(), 40);
        let mut peak = 0i16;
        while let Some([l, r]) = spu.pcm_out.pop() {
            peak = peak.max(l.saturating_abs()).max(r.saturating_abs());
        }
        assert!(
            peak > 1000,
            "expected audible ADPCM output, got peak={peak}"
        );
        assert_ne!(
            spu.read16(0x0340) & 1,
            0,
            "ENDX bit 0 must latch after loop_end block"
        );
        assert_eq!(spu.cores[0].voices[0].adsr.phase, AdsrPhase::Stopped);
    }

    #[test]
    fn adma_double_buffer_and_reverb_dsp_produce_output() {
        let mut spu = Spu2::new();
        // Route Core 0 through Core 1 external input (matching hardware `libsd` `InitSpu2`).
        spu.write16(
            0x059A,
            core_attr::CORE_ENABLE | core_attr::UNMUTE | core_attr::EX_INPUT_ENABLE,
        );
        spu.write16(0x0598, 0x0C00); // Core 1 MMIX: external input dry L+R
        spu.write16(0x0788, 0x3FFF); // Core 1 MVOLL
        spu.write16(0x078A, 0x3FFF); // Core 1 MVOLR
        spu.write16(0x0790, 0x7FFF); // Core 1 AVOLL
        spu.write16(0x0792, 0x7FFF); // Core 1 AVOLR

        // Enable Core 0 + unmute + reverb, route ADMA dry & wet (`MMIX = 0x00F3`).
        spu.write16(
            0x019A,
            core_attr::CORE_ENABLE | core_attr::UNMUTE | core_attr::EFFECT_ENABLE,
        );
        spu.write16(0x0198, 0x00F3); // ADMA dry+wet + effect dry
        spu.write16(0x0760, 0x3FFF); // MVOLL
        spu.write16(0x0762, 0x3FFF); // MVOLR
        spu.write16(0x0764, 0x3FFF); // EVOLL
        spu.write16(0x0766, 0x3FFF); // EVOLR
        spu.write16(0x076C, 0x3FFF); // BVOLL
        spu.write16(0x076E, 0x3FFF); // BVOLR

        // Configure simple reverb work area `[0x10000..=0x1FFFF]` and unity input/comb coefficients.
        spu.write16(0x02E0, 0x0001); // ESA_HI -> 0x10000
        spu.write16(0x02E2, 0x0000);
        spu.write16(0x033C, 0x0001); // EEA_HI -> 0x1FFFF
        spu.write16(0x0774, 0x7FFF); // IIR_ALPHA = ~1.0
        spu.write16(0x0776, 0x7FFF); // ACC_COEF_A
        spu.write16(0x0784, 0x7FFF); // IN_COEF_L
        spu.write16(0x0786, 0x7FFF); // IN_COEF_R
        spu.write16(0x02EC, 0x0000); // IIR_DEST_A0 = 0
        spu.write16(0x02EE, 0x0004);
        spu.write16(0x02F4, 0x0000); // ACC_SRC_A0 = 5 (matches IIR_DEST_A0 + 1)
        spu.write16(0x02F6, 0x0005);

        // Start Core 0 ADMA write (`ADMAS = 1`) and push 1 block of +8000 L / -8000 R.
        spu.write16(0x01B0, 0x0001);
        assert!(spu.adma_needs_block(0));
        let mut block = [0u16; ADMA_BLOCK_HALFWORDS];
        for i in 0..256 {
            block[i] = 8_000i16 as u16;
            block[256 + i] = (-8_000i16) as u16;
        }
        spu.adma_push_block(0, &block);
        assert!(
            spu.adma_needs_block(0),
            "second double buffer should still accept refill"
        );
        spu.adma_push_block(0, &block);
        assert!(!spu.adma_needs_block(0), "both double buffers now full");

        // Stepping 256 samples consumes buffer 0 and frees it for refill.
        spu.step_samples(256);
        assert!(
            spu.adma_needs_block(0),
            "buffer 0 must free after 256 stereo samples"
        );
        let first = spu.pcm_out.pop().expect("PCM frame emitted");
        assert!(
            first[0] > 1000 && first[1] < -1000,
            "unexpected ADMA stereo frame: {first:?}"
        );
        assert_ne!(
            spu.cores[0].reverb.curr_addr, spu.cores[0].reverb.esa,
            "reverb cursor must advance"
        );
    }

    #[test]
    fn core0_does_not_bypass_core1_when_ex_input_enable_is_clear() {
        let mut spu = Spu2::new();
        // Enable Core 0 with loud ADMA stereo stream.
        spu.write16(0x019A, core_attr::CORE_ENABLE | core_attr::UNMUTE);
        spu.write16(0x0198, 0x00C0); // ADMA dry L+R
        spu.write16(0x0760, 0x3FFF);
        spu.write16(0x0762, 0x3FFF);
        spu.write16(0x076C, 0x7FFF);
        spu.write16(0x076E, 0x7FFF);
        spu.write16(0x01B0, 0x0001);
        let block = [12_000i16 as u16; ADMA_BLOCK_HALFWORDS];
        spu.adma_push_block(0, &block);

        // Core 1 enabled & unmuted, with MMIX/AVOL/MVOL set, but `EX_INPUT_ENABLE == 0` -> output MUST be silent!
        spu.write16(0x059A, core_attr::CORE_ENABLE | core_attr::UNMUTE);
        spu.write16(0x0598, 0x0C00);
        spu.write16(0x0788, 0x3FFF);
        spu.write16(0x078A, 0x3FFF);
        spu.write16(0x0790, 0x7FFF);
        spu.write16(0x0792, 0x7FFF);
        spu.step_samples(4);
        while let Some(frame) = spu.pcm_out.pop() {
            assert_eq!(
                frame,
                [0, 0],
                "Core 0 must stay silent when EX_INPUT_ENABLE=0"
            );
        }

        // Now enable `EX_INPUT_ENABLE` on Core 1 -> Core 0 audio becomes audible.
        spu.write16(
            0x059A,
            core_attr::CORE_ENABLE | core_attr::UNMUTE | core_attr::EX_INPUT_ENABLE,
        );
        spu.step_samples(4);
        let frame = spu.pcm_out.pop().expect("PCM frame");
        assert!(frame[0] > 1000 && frame[1] > 1000, "got {frame:?}");
    }

    #[test]
    fn reverb_apf2_passes_signal_when_fb_alpha_is_zero_and_allows_esa_zero() {
        use crate::reverb::{rev_addr, rev_coef, ReverbState};

        let mut ram = vec![0u16; SPU2_RAM_HALFWORDS];
        let mut rev = ReverbState::new(0);
        // Configure ESA = 0 (`0x0000..=0xFFFF` valid work area), FB_ALPHA = 0, FB_X = 0,
        // non-zero APF1 delay (`FB_SRC_A = 2`) and APF2 delay (`FB_SRC_B = 2`).
        rev.set_esa_hi(0);
        rev.set_esa_lo(0);
        rev.set_eea_hi(0); // EEA = 0xFFFF
        rev.coefs[rev_coef::IIR_ALPHA] = 0x7FFF;
        rev.coefs[rev_coef::ACC_COEF_A] = 0x7FFF;
        rev.coefs[rev_coef::IN_COEF_L] = 0x7FFF;
        rev.coefs[rev_coef::IN_COEF_R] = 0x7FFF;
        rev.coefs[rev_coef::FB_ALPHA] = 0; // FB_ALPHA == 0!
        rev.coefs[rev_coef::FB_X] = 0;
        rev.addrs[rev_addr::IIR_DEST_A0] = 0x10;
        rev.addrs[rev_addr::ACC_SRC_A0] = 0x11; // IIR_DEST_A0 + 1
        rev.addrs[rev_addr::FB_SRC_A] = 2;
        rev.addrs[rev_addr::FB_SRC_B] = 2;
        rev.addrs[rev_addr::MIX_DEST_A0] = 0x20;
        rev.addrs[rev_addr::MIX_DEST_B0] = 0x30;

        // Feed impulse over several 24 kHz reverb steps so it traverses APF1 (delay 2) -> APF2 (delay 2).
        let mut peak_l = 0i16;
        for _ in 0..20 {
            let [l, _] = rev.step(16_000, 0, true, &mut ram, |_| {});
            peak_l = peak_l.max(l.saturating_abs());
        }
        assert!(
            peak_l > 1000,
            "APF2 must pass delayed APF1 signal when FB_ALPHA == 0 and ESA == 0, got peak={peak_l}"
        );
        assert_ne!(rev.curr_addr, 0, "ESA == 0 reverb cursor must advance");

        // Disabling `effect_enable` suppresses RAM writes while continuing to step read-only so
        // `wet_out` does not freeze forever on a non-zero sample once the buffer drains into zeros.
        ram.fill(0);
        let [after_disable_l, _] = rev.step(16_000, 0, false, &mut ram, |_| {});
        let [after_disable_l2, _] = rev.step(16_000, 0, false, &mut ram, |_| {});
        assert_eq!(after_disable_l.min(after_disable_l2), 0);
        assert!(
            ram.iter().all(|&w| w == 0),
            "effect_enable=false must not write RAM"
        );
    }

    #[test]
    fn volume_sweep_exponential_decrease_direction_and_proportional_decay() {
        use crate::adsr::{step_volume, MAX_ADSR_VOLUME};

        // Sweep mode: bit 15 = 1, bit 14 = exp (1), bit 13 = dec (1) => 0xE000 | rate.
        let fastest = step_volume(0xE000, MAX_ADSR_VOLUME);
        let medium = step_volume(0xE000 | 0x20, MAX_ADSR_VOLUME);
        let slowest = step_volume(0xE000 | 0x7F, MAX_ADSR_VOLUME);

        assert_eq!(
            slowest, MAX_ADSR_VOLUME,
            "rate=0x7F must hold steady (zero decay), not mute in 1 sample"
        );
        assert!(
            fastest < medium && medium < slowest,
            "rate=0 must decay faster than rate=0x20 < rate=0x7F (got {fastest}, {medium}, {slowest})"
        );

        // Exponential curve: step at half volume must be smaller than step at full volume.
        let full_step = MAX_ADSR_VOLUME - step_volume(0xE000 | 0x10, MAX_ADSR_VOLUME);
        let half_vol = MAX_ADSR_VOLUME / 2;
        let half_step = half_vol - step_volume(0xE000 | 0x10, half_vol);
        assert!(
            half_step > 0 && half_step < full_step,
            "exponential decay step must shrink with amplitude (full_step={full_step}, half_step={half_step})"
        );
    }
}

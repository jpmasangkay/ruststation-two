//! Single SPU2 core (Core 0 or Core 1): 24 ADPCM voices, noise, pitch modulation,
//! manual/DMA/ADMA transfer state, `IRQA` watch, mixer, and reverb integration.
//!
//! Primary clean-room sources (`FETCHED`):
//! - `ps2sdk` (`AFL-2.0`): `common/include/spu2_mmio_hwport.h`, `common/include/libsd-common.h`,
//!   `iop/sound/libsd/include/spu2regs.h`, `iop/sound/libsd/src/{freesd,block,voice}.c`.
//! - `Play!` (`BSD-2-Clause`): `Source/iop/Iop_Spu2_Core.{h,cpp}`, `Iop_SpuBase.{h,cpp}`.
//! - `local/ps2tek/index.html`: `#spu2autodma` (L3445–3471).

use crate::adpcm::{decode_adpcm_block, gaussian_interpolate, ADPCM_BLOCK_SAMPLES};
use crate::adsr::{direct_volume_abs, step_volume, AdsrPhase, AdsrState};
use crate::reverb::ReverbState;
use crate::SPU2_RAM_HALFWORDS;

/// Voices per SPU2 core (`24` voices × `2` cores = `48` total voices).
pub const VOICES_PER_CORE: usize = 24;

/// Maximum halfwords buffered in the manual `STD` (`0x1AC`) IO FIFO.
pub const MAX_IO_FIFO_HALFWORDS: usize = 64;

/// Halfwords per single-channel ADMA buffer (`256` samples = `512` bytes; `1024` bytes stereo per block).
pub const ADMA_CHANNEL_HALFWORDS: usize = 256;

/// Halfwords per stereo ADMA block (`256` L + `256` R = `512` halfwords = `1024` bytes).
pub const ADMA_BLOCK_HALFWORDS: usize = ADMA_CHANNEL_HALFWORDS * 2;

/// `CORE_ATTR` (`0x19A`) bit masks (`ps2sdk` `common/include/libsd-common.h`, `FETCHED`).
pub mod core_attr {
    pub const EX_INPUT_ENABLE: u16 = 1 << 0;
    pub const DMA_MODE_MASK: u16 = 3 << 4;
    pub const DMA_STOP: u16 = 0 << 4;
    pub const DMA_IO: u16 = 1 << 4;
    pub const DMA_WRITE: u16 = 2 << 4;
    pub const DMA_READ: u16 = 3 << 4;
    pub const IRQ_ENABLE: u16 = 1 << 6;
    pub const EFFECT_ENABLE: u16 = 1 << 7;
    pub const NOISE_CLK_SHIFT: u16 = 8;
    pub const NOISE_CLK_MASK: u16 = 0x3F << 8;
    /// Note: in `libsd`, bit 14 (`SD_MUTE`) = `1` means **unmuted** (sound enabled), `0` = muted.
    pub const UNMUTE: u16 = 1 << 14;
    pub const CORE_ENABLE: u16 = 1 << 15;
}

/// `STATX` (`0x344`) status bits (`ps2sdk` `freesd.c` L156/275, `voice.c` L99, `FETCHED`).
pub mod statx_bits {
    /// Bit 7 (`0x0080`): DMA request / voice DMA completion handshake polled by `freesd` `TransInterrupt`.
    pub const DMA_READY: u16 = 1 << 7;
    /// Bit 10 (`0x0400`): Manual IO transfer busy (`SD_IO_IN_PROCESS`).
    pub const IO_BUSY: u16 = 1 << 10;
}

const RAM_HW_MASK: u32 = (SPU2_RAM_HALFWORDS as u32) - 1;

/// `MEMIN` halfword base addresses (`ps2tek` `#spu2autodma` L3459–3467, `FETCHED`):
/// - Core 0: `0x2000..=0x20FF` L0, `0x2100..=0x21FF` L1, `0x2200..=0x22FF` R0, `0x2300..=0x23FF` R1.
/// - Core 1: `0x2400..=0x24FF` L0, `0x2500..=0x25FF` L1, `0x2600..=0x26FF` R0, `0x2700..=0x27FF` R1.
#[inline(always)]
const fn memin_left_base(core_id: u8, buf_idx: u8) -> u32 {
    let core_base = if core_id == 0 { 0x2000 } else { 0x2400 };
    core_base + if (buf_idx & 1) == 0 { 0x000 } else { 0x100 }
}

#[inline(always)]
const fn memin_right_base(core_id: u8, buf_idx: u8) -> u32 {
    let core_base = if core_id == 0 { 0x2200 } else { 0x2600 };
    core_base + if (buf_idx & 1) == 0 { 0x000 } else { 0x100 }
}

/// Architectural and runtime synthesis state for one of a core's 24 ADPCM voices.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct Spu2Voice {
    pub vol_l: u16,
    pub vol_r: u16,
    pub vol_l_abs: i32,
    pub vol_r_abs: i32,
    pub pitch: u16,
    pub adsr: AdsrState,
    /// Start address (`VA_SSA`, 20-bit halfword address in 2 MiB SPU2 RAM).
    pub ssa: u32,
    /// Loop start address (`VA_LSAX`, 20-bit halfword address).
    pub lsax: u32,
    /// Next/current ADPCM block address (`VA_NAX`, 20-bit halfword address).
    pub nax: u32,
    /// Set if guest software explicitly wrote `VA_LSAX` after `KON` (prevents header `0x04` overwrite).
    pub lsax_set_externally: bool,
    /// Decoded 28-sample ADPCM block cache.
    pub decoded_block: [i16; ADPCM_BLOCK_SAMPLES],
    /// Four most recent decoded samples `[oldest, older, old, new]` for 4-tap Gaussian filter.
    pub history: [i16; 4],
    /// Current sample index within `decoded_block` (`0..=27`).
    pub sample_idx: u8,
    /// 12-bit fractional pitch phase (`0..0x1000`; bits `4..=11` = Gaussian index).
    pub pitch_frac: u16,
    /// ADPCM IIR predictor state `s[n-1]` and `s[n-2]`.
    pub s1: i32,
    pub s2: i32,
    /// True once the first ADPCM block after `KON` has been decoded.
    pub block_loaded: bool,
    /// Loop flags captured from the currently playing block.
    pub current_loop_end: bool,
    pub current_loop_repeat: bool,
    /// Most recent post-ADSR output sample (for next voice's `PMON` pitch modulation).
    pub last_out: i16,
}

impl Default for Spu2Voice {
    fn default() -> Self {
        Self::new()
    }
}

impl Spu2Voice {
    pub const fn new() -> Self {
        Self {
            vol_l: 0,
            vol_r: 0,
            vol_l_abs: 0,
            vol_r_abs: 0,
            pitch: 0,
            adsr: AdsrState {
                adsr1: 0,
                adsr2: 0,
                phase: AdsrPhase::Stopped,
                level: 0,
            },
            ssa: 0,
            lsax: 0,
            nax: 0,
            lsax_set_externally: false,
            decoded_block: [0; ADPCM_BLOCK_SAMPLES],
            history: [0; 4],
            sample_idx: 0,
            pitch_frac: 0,
            s1: 0,
            s2: 0,
            block_loaded: false,
            current_loop_end: false,
            current_loop_repeat: false,
            last_out: 0,
        }
    }

    #[inline(always)]
    pub const fn volxl(&self) -> u16 {
        ((self.vol_l_abs >> 16) & 0xFFFF) as u16
    }

    #[inline(always)]
    pub const fn volxr(&self) -> u16 {
        ((self.vol_r_abs >> 16) & 0xFFFF) as u16
    }

    /// Trigger hardware `KON` on this voice.
    pub fn key_on(&mut self) {
        self.adsr.key_on();
        self.nax = self.ssa & !7 & RAM_HW_MASK;
        self.lsax_set_externally = false;
        self.decoded_block = [0; ADPCM_BLOCK_SAMPLES];
        self.history = [0; 4];
        self.sample_idx = 0;
        self.pitch_frac = 0;
        self.s1 = 0;
        self.s2 = 0;
        self.block_loaded = false;
        self.current_loop_end = false;
        self.current_loop_repeat = false;
        self.last_out = 0;
    }

    /// Decode the 8-halfword (`16`-byte) ADPCM block at `self.nax`.
    fn load_block(&mut self, ram: &[u16], irqa_check: &mut impl FnMut(u32)) {
        let base = self.nax & !7 & RAM_HW_MASK;
        let mut block = [0u16; 8];
        for (i, slot) in block.iter_mut().enumerate() {
            let addr = (base + i as u32) & RAM_HW_MASK;
            irqa_check(addr);
            *slot = ram[addr as usize];
        }
        let flags = decode_adpcm_block(&block, &mut self.s1, &mut self.s2, &mut self.decoded_block);
        if flags.loop_start && !self.lsax_set_externally {
            self.lsax = base;
        }
        self.current_loop_end = flags.loop_end;
        self.current_loop_repeat = flags.loop_repeat;
        self.sample_idx = 0;
        self.block_loaded = true;
    }

    /// Advance one 48 kHz sample tick for this voice and return `(post_adsr_sample, hit_endx)`.
    #[inline]
    pub fn step(
        &mut self,
        ram: &[u16],
        use_noise: bool,
        noise_sample: i16,
        pmon_mod: Option<i16>,
        irqa_check: &mut impl FnMut(u32),
    ) -> (i16, bool) {
        let mut hit_endx = false;

        if self.adsr.phase == AdsrPhase::Stopped {
            self.last_out = 0;
            return (0, false);
        }

        if !self.block_loaded {
            self.load_block(ram, irqa_check);
            // Seed history with first sample of the newly keyed-on block.
            self.push_history(self.decoded_block[0]);
            self.sample_idx = 1;
        }

        let raw_sample = if use_noise {
            noise_sample
        } else {
            let frac_idx = ((self.pitch_frac >> 4) & 0xFF) as u8;
            gaussian_interpolate(
                self.history[0],
                self.history[1],
                self.history[2],
                self.history[3],
                frac_idx,
            )
        };

        // Effective pitch step (`0x1000 = 48 kHz`; clamped to `0x3FFF` per PSX/PS2 hardware).
        let mut step = i32::from(self.pitch);
        if let Some(prev_out) = pmon_mod {
            let factor = i32::from(prev_out) + 0x8000;
            step = (step * factor) >> 15;
        }
        let pitch_step = step.clamp(0, 0x3FFF) as u32;

        let new_phase = u32::from(self.pitch_frac) + pitch_step;
        let advance_samples = (new_phase >> 12) as usize;
        self.pitch_frac = (new_phase & 0x0FFF) as u16;

        // Explicit upper bound: `pitch_step <= 0x3FFF` -> `advance_samples <= 4`.
        for _ in 0..advance_samples.min(4) {
            if usize::from(self.sample_idx) >= ADPCM_BLOCK_SAMPLES {
                if self.current_loop_end {
                    hit_endx = true;
                    if self.current_loop_repeat {
                        self.nax = self.lsax & !7 & RAM_HW_MASK;
                    } else {
                        self.nax = self.lsax & !7 & RAM_HW_MASK;
                        self.adsr.stop();
                        break;
                    }
                } else {
                    self.nax = self.nax.wrapping_add(8) & RAM_HW_MASK;
                }
                self.load_block(ram, irqa_check);
            }
            let s = self.decoded_block[usize::from(self.sample_idx)];
            self.push_history(s);
            self.sample_idx += 1;
        }

        self.adsr.step();
        self.vol_l_abs = step_volume(self.vol_l, self.vol_l_abs);
        self.vol_r_abs = step_volume(self.vol_r, self.vol_r_abs);

        let env = i32::from(self.adsr.envx());
        let post_adsr = ((i32::from(raw_sample) * env) >> 15)
            .clamp(i32::from(i16::MIN), i32::from(i16::MAX)) as i16;
        self.last_out = post_adsr;
        (post_adsr, hit_endx)
    }

    #[inline(always)]
    fn push_history(&mut self, sample: i16) {
        self.history[0] = self.history[1];
        self.history[1] = self.history[2];
        self.history[2] = self.history[3];
        self.history[3] = sample;
    }
}

/// Double-buffered `ADMA` (`MEMIN`) stereo PCM playback state for one SPU2 core.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct AdmaState {
    /// Active playback buffer (`0` or `1`).
    pub play_buf: u8,
    /// Next buffer to fill from IOP DMA (`0` or `1`).
    pub fill_buf: u8,
    /// Sample cursor within `play_buf` (`0..=255`).
    pub sample_cursor: u16,
    /// Tracks whether each half of the double buffer holds unconsumed PCM samples.
    pub buf_ready: [bool; 2],
}

impl AdmaState {
    pub fn reset(&mut self) {
        self.play_buf = 0;
        self.fill_buf = 0;
        self.sample_cursor = 0;
        self.buf_ready = [false, false];
    }

    #[inline(always)]
    pub const fn needs_refill(&self) -> bool {
        !self.buf_ready[self.fill_buf as usize]
    }
}

/// Complete architectural state for one SPU2 Core (`Core 0` or `Core 1`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Spu2Core {
    pub core_id: u8,
    pub voices: [Spu2Voice; VOICES_PER_CORE],
    pub pmon: u32,
    pub non: u32,
    pub vmixl: u32,
    pub vmixel: u32,
    pub vmixr: u32,
    pub vmixer: u32,
    pub mmix: u16,
    pub attr: u16,
    pub irqa: u32,
    pub kon: u32,
    pub koff: u32,
    pub tsa: u32,
    pub endx: u32,
    pub statx: u16,
    pub unk1ae: u16,
    pub admas: u16,
    /// Manual `STD` (`0x1AC`) IO FIFO staging buffer.
    pub io_fifo: [u16; MAX_IO_FIFO_HALFWORDS],
    pub io_fifo_len: usize,
    /// Master, effect, external-input, and ADMA-input volume registers (`0x760..=0x773` / `0x788..=0x79B`).
    pub mvoll: u16,
    pub mvolr: u16,
    pub mvoll_abs: i32,
    pub mvolr_abs: i32,
    pub evoll: u16,
    pub evolr: u16,
    pub avoll: u16,
    pub avolr: u16,
    pub bvoll: u16,
    pub bvolr: u16,
    /// Digital reverb processor (`0x2E0..=0x33E`, `0x774..=0x787`).
    pub reverb: ReverbState,
    /// AutoDMA double-buffer playback cursor.
    pub adma: AdmaState,
    /// 16-bit LFSR hardware noise generator state.
    pub noise_lfsr: u16,
    pub noise_timer: i32,
    /// Output write cursor into Core 0 output area (`0x0400`/`0x0600`, 0..256 halfwords).
    pub core0_out_offset: u32,
    /// Latched `IRQA` interrupt pending bit (reflected in `SPDIF_IRQINFO` bit `2` / `3`).
    pub irq_pending: bool,
}

impl Spu2Core {
    pub fn new(core_id: u8) -> Self {
        Self {
            core_id,
            voices: [Spu2Voice::new(); VOICES_PER_CORE],
            pmon: 0,
            non: 0,
            vmixl: 0,
            vmixel: 0,
            vmixr: 0,
            vmixer: 0,
            mmix: 0,
            attr: 0,
            irqa: 0,
            kon: 0,
            koff: 0,
            tsa: 0,
            endx: 0,
            statx: 0,
            unk1ae: 0,
            admas: 0,
            io_fifo: [0; MAX_IO_FIFO_HALFWORDS],
            io_fifo_len: 0,
            mvoll: 0,
            mvolr: 0,
            mvoll_abs: 0,
            mvolr_abs: 0,
            evoll: 0,
            evolr: 0,
            avoll: 0,
            avolr: 0,
            bvoll: 0,
            bvolr: 0,
            reverb: ReverbState::new(core_id),
            adma: AdmaState::default(),
            noise_lfsr: 0x0001,
            noise_timer: 0,
            core0_out_offset: 0,
            irq_pending: false,
        }
    }

    #[inline(always)]
    pub const fn mvolxl(&self) -> u16 {
        ((self.mvoll_abs >> 16) & 0xFFFF) as u16
    }

    #[inline(always)]
    pub const fn mvolxr(&self) -> u16 {
        ((self.mvolr_abs >> 16) & 0xFFFF) as u16
    }

    #[inline(always)]
    pub const fn is_adma_write_active(&self) -> bool {
        (self.admas & (1u16 << self.core_id)) != 0
    }

    #[inline(always)]
    pub const fn is_adma_read_active(&self) -> bool {
        (self.admas & 0x0004) != 0
    }

    #[inline(always)]
    pub const fn irq_enabled(&self) -> bool {
        (self.attr & core_attr::IRQ_ENABLE) != 0
    }

    /// Check whether a 20-bit halfword RAM access hits `self.irqa`; returns `true` on rising edge.
    #[inline(always)]
    pub fn check_irqa(&mut self, hw_addr: u32) -> bool {
        if self.irq_enabled() && (hw_addr & RAM_HW_MASK) == (self.irqa & RAM_HW_MASK) {
            let was = self.irq_pending;
            self.irq_pending = true;
            return !was;
        }
        false
    }

    /// Write `CORE_ATTR` (`0x19A`). Handles `IRQ` acknowledge (`bit 6 -> 0`), `STATX` DMA flag
    /// clear when `CORE_DMA == 0`, and immediate drain of queued `STD` IO FIFO on `SD_DMA_IO`.
    pub fn write_attr(&mut self, val: u16, ram: &mut [u16]) -> bool {
        self.attr = val;
        if (val & core_attr::IRQ_ENABLE) == 0 {
            self.irq_pending = false;
        }
        let dma_mode = val & core_attr::DMA_MODE_MASK;
        if dma_mode == core_attr::DMA_STOP {
            self.statx &= !(statx_bits::DMA_READY | statx_bits::IO_BUSY);
        }
        let mut irq_edge = false;
        if dma_mode == core_attr::DMA_IO && self.io_fifo_len > 0 {
            let count = self.io_fifo_len.min(MAX_IO_FIFO_HALFWORDS);
            for i in 0..count {
                let addr = self.tsa & RAM_HW_MASK;
                ram[addr as usize] = self.io_fifo[i];
                irq_edge |= self.check_irqa(addr);
                self.tsa = self.tsa.wrapping_add(1) & RAM_HW_MASK;
            }
            self.io_fifo_len = 0;
            // Manual IO transfer completes synchronously; clear `SD_IO_IN_PROCESS` so `voice.c` proceeds.
            self.statx &= !statx_bits::IO_BUSY;
        }
        irq_edge
    }

    /// Push one halfword into the manual `STD` (`0x1AC`) IO FIFO.
    pub fn push_io_fifo(&mut self, val: u16, ram: &mut [u16]) -> bool {
        if (self.attr & core_attr::DMA_MODE_MASK) == core_attr::DMA_IO {
            let addr = self.tsa & RAM_HW_MASK;
            ram[addr as usize] = val;
            let edge = self.check_irqa(addr);
            self.tsa = self.tsa.wrapping_add(1) & RAM_HW_MASK;
            return edge;
        }
        if self.io_fifo_len < MAX_IO_FIFO_HALFWORDS {
            self.io_fifo[self.io_fifo_len] = val;
            self.io_fifo_len += 1;
        }
        false
    }

    /// Apply `KON` bits (`mask` covers voices `0..24`), clearing matching `ENDX` bits.
    pub fn apply_kon(&mut self, mask: u32) {
        let valid = mask & 0x00FF_FFFF;
        self.kon = valid;
        self.endx &= !valid;
        for (v, voice) in self.voices.iter_mut().enumerate() {
            if (valid & (1u32 << v)) != 0 {
                voice.key_on();
            }
        }
    }

    /// Apply `KOFF` bits (`mask` covers voices `0..24`).
    pub fn apply_koff(&mut self, mask: u32) {
        let valid = mask & 0x00FF_FFFF;
        self.koff = valid;
        for (v, voice) in self.voices.iter_mut().enumerate() {
            if (valid & (1u32 << v)) != 0 {
                voice.adsr.key_off();
            }
        }
    }

    /// Write `ADMAS` (`0x1B0` / `0x5B0`).
    pub fn write_admas(&mut self, val: u16) {
        let was_active = self.is_adma_write_active();
        self.admas = val;
        if !self.is_adma_write_active() || !was_active {
            self.adma.reset();
        }
    }

    /// Write a single halfword from IOP Voice DMA (`CHCR.DIR = 1`) into `ram[tsa]` and advance `tsa`.
    #[inline]
    pub fn dma_write_halfword(&mut self, ram: &mut [u16], val: u16) -> bool {
        let addr = self.tsa & RAM_HW_MASK;
        ram[addr as usize] = val;
        let edge = self.check_irqa(addr);
        self.tsa = self.tsa.wrapping_add(1) & RAM_HW_MASK;
        edge
    }

    /// Read a single halfword for IOP Voice DMA (`CHCR.DIR = 0`) from `ram[tsa]` and advance `tsa`.
    #[inline]
    pub fn dma_read_halfword(&mut self, ram: &[u16]) -> (u16, bool) {
        let addr = self.tsa & RAM_HW_MASK;
        let val = ram[addr as usize];
        let edge = self.check_irqa(addr);
        self.tsa = self.tsa.wrapping_add(1) & RAM_HW_MASK;
        (val, edge)
    }

    /// Mark a Voice DMA transfer complete (`STATX` bit 7 = `1`, polled by `freesd` `TransInterrupt`).
    #[inline(always)]
    pub fn mark_voice_dma_complete(&mut self) {
        self.statx |= statx_bits::DMA_READY;
    }

    /// Fill the next free `1024`-byte (`512`-halfword) `MEMIN` ADMA buffer (`256` L + `256` R)
    /// in SPU2 RAM and mark it ready for 48 kHz playback.
    pub fn adma_push_block(
        &mut self,
        ram: &mut [u16],
        block: &[u16; ADMA_BLOCK_HALFWORDS],
    ) -> bool {
        let buf = self.adma.fill_buf;
        let left_base = memin_left_base(self.core_id, buf);
        let right_base = memin_right_base(self.core_id, buf);
        let mut irq_edge = false;
        for i in 0..ADMA_CHANNEL_HALFWORDS {
            let l_addr = (left_base + i as u32) & RAM_HW_MASK;
            let r_addr = (right_base + i as u32) & RAM_HW_MASK;
            ram[l_addr as usize] = block[i];
            ram[r_addr as usize] = block[ADMA_CHANNEL_HALFWORDS + i];
            irq_edge |= self.check_irqa(l_addr);
            irq_edge |= self.check_irqa(r_addr);
        }
        self.adma.buf_ready[buf as usize] = true;
        self.adma.fill_buf ^= 1;
        irq_edge
    }

    /// Step the 16-bit LFSR noise generator (`psx-spx` / `Play!`, `FETCHED`).
    #[inline]
    fn step_noise(&mut self) -> i16 {
        let noise_clk =
            i32::from((self.attr & core_attr::NOISE_CLK_MASK) >> core_attr::NOISE_CLK_SHIFT);
        let shift = (noise_clk >> 2).min(15);
        let step = 4 + (noise_clk & 3);
        self.noise_timer -= step;
        if self.noise_timer <= 0 {
            self.noise_timer += 1 << shift;
            let bit = ((self.noise_lfsr >> 15)
                ^ (self.noise_lfsr >> 12)
                ^ (self.noise_lfsr >> 11)
                ^ (self.noise_lfsr >> 10)
                ^ 1)
                & 1;
            self.noise_lfsr = (self.noise_lfsr << 1) | bit;
        }
        self.noise_lfsr as i16
    }

    /// Advance this core by one 48 kHz sample tick.
    ///
    /// Returns `(stereo_out: [i16; 2], irq_edge: bool)`.
    pub fn step_sample(&mut self, ram: &mut [u16], ext_in: [i16; 2]) -> ([i16; 2], bool) {
        let mut irq_edge = false;
        let irqa_addr = self.irqa & RAM_HW_MASK;
        let irq_en = self.irq_enabled();
        let mut hit_irqa = false;

        let noise_sample = self.step_noise();

        if (self.attr & core_attr::CORE_ENABLE) == 0 {
            return ([0, 0], false);
        }

        let mut dry_l: i32 = 0;
        let mut dry_r: i32 = 0;
        let mut wet_in_l: i32 = 0;
        let mut wet_in_r: i32 = 0;

        let mut prev_voice_out: i16 = 0;
        for v in 0..VOICES_PER_CORE {
            let bit = 1u32 << v;
            let use_noise = (self.non & bit) != 0;
            let pmon_mod = if v > 0 && (self.pmon & bit) != 0 {
                Some(prev_voice_out)
            } else {
                None
            };
            let (sample, hit_endx) =
                self.voices[v].step(ram, use_noise, noise_sample, pmon_mod, &mut |addr| {
                    if irq_en && addr == irqa_addr {
                        hit_irqa = true;
                    }
                });
            prev_voice_out = sample;
            if hit_endx {
                self.endx |= bit;
            }
            if sample == 0 {
                continue;
            }
            let vl = i32::from(self.voices[v].volxl() as i16);
            let vr = i32::from(self.voices[v].volxr() as i16);
            let sl = (i32::from(sample) * vl) >> 15;
            let sr = (i32::from(sample) * vr) >> 15;

            if (self.vmixl & bit) != 0 {
                dry_l += sl;
            }
            if (self.vmixr & bit) != 0 {
                dry_r += sr;
            }
            if (self.vmixel & bit) != 0 {
                wet_in_l += sl;
            }
            if (self.vmixer & bit) != 0 {
                wet_in_r += sr;
            }
        }

        // Mix ADMA (`MEMIN`) double-buffered 16-bit PCM input (`BVOLL`/`BVOLR`, `MMIX` bits 6/7 dry, 4/5 wet).
        if self.is_adma_write_active() {
            let pb = self.adma.play_buf as usize;
            if self.adma.buf_ready[pb] {
                let idx = u32::from(self.adma.sample_cursor);
                let l_addr =
                    (memin_left_base(self.core_id, self.adma.play_buf) + idx) & RAM_HW_MASK;
                let r_addr =
                    (memin_right_base(self.core_id, self.adma.play_buf) + idx) & RAM_HW_MASK;
                if irq_en && (l_addr == irqa_addr || r_addr == irqa_addr) {
                    hit_irqa = true;
                }
                let s_l = i32::from(ram[l_addr as usize] as i16);
                let s_r = i32::from(ram[r_addr as usize] as i16);
                let bvl = i32::from(self.bvoll as i16);
                let bvr = i32::from(self.bvolr as i16);
                let adma_l = (s_l * bvl) >> 15;
                let adma_r = (s_r * bvr) >> 15;
                if (self.mmix & (1 << 7)) != 0 {
                    dry_l += adma_l;
                }
                if (self.mmix & (1 << 6)) != 0 {
                    dry_r += adma_r;
                }
                if (self.mmix & (1 << 5)) != 0 {
                    wet_in_l += adma_l;
                }
                if (self.mmix & (1 << 4)) != 0 {
                    wet_in_r += adma_r;
                }

                self.adma.sample_cursor += 1;
                if usize::from(self.adma.sample_cursor) >= ADMA_CHANNEL_HALFWORDS {
                    self.adma.sample_cursor = 0;
                    self.adma.buf_ready[pb] = false;
                    self.adma.play_buf ^= 1;
                }
            }
        }

        // External audio input (`Core 0 -> Core 1` via `AVOLL`/`AVOLR`, `MMIX` bits 11/10 dry, 9/8 wet).
        if (self.attr & core_attr::EX_INPUT_ENABLE) != 0 {
            let ext_l = (i32::from(ext_in[0]) * i32::from(self.avoll as i16)) >> 15;
            let ext_r = (i32::from(ext_in[1]) * i32::from(self.avolr as i16)) >> 15;
            if (self.mmix & (1 << 11)) != 0 {
                dry_l += ext_l;
            }
            if (self.mmix & (1 << 10)) != 0 {
                dry_r += ext_r;
            }
            if (self.mmix & (1 << 9)) != 0 {
                wet_in_l += ext_l;
            }
            if (self.mmix & (1 << 8)) != 0 {
                wet_in_r += ext_r;
            }
        }

        // Digital Reverb (24 kHz IIR + Comb + All-Pass in `[ESA..=EEA]`, `Option A`).
        let effect_en = (self.attr & core_attr::EFFECT_ENABLE) != 0;
        let wet_in_l_clamped = wet_in_l.clamp(i32::from(i16::MIN), i32::from(i16::MAX)) as i16;
        let wet_in_r_clamped = wet_in_r.clamp(i32::from(i16::MIN), i32::from(i16::MAX)) as i16;
        let wet_raw =
            self.reverb
                .step(wet_in_l_clamped, wet_in_r_clamped, effect_en, ram, |addr| {
                    if irq_en && addr == irqa_addr {
                        hit_irqa = true;
                    }
                });
        let wet_l = if (self.mmix & (1 << 1)) != 0 {
            (i32::from(wet_raw[0]) * i32::from(self.evoll as i16)) >> 15
        } else {
            0
        };
        let wet_r = if (self.mmix & (1 << 0)) != 0 {
            (i32::from(wet_raw[1]) * i32::from(self.evolr as i16)) >> 15
        } else {
            0
        };

        let mut mix_l = dry_l + wet_l;
        let mut mix_r = dry_r + wet_r;

        // Master volume (`MVOLL`/`MVOLR`) and global mute gate (`CORE_ATTR` bit 14 = unmute).
        self.mvoll_abs = step_volume(self.mvoll, self.mvoll_abs);
        self.mvolr_abs = step_volume(self.mvolr, self.mvolr_abs);
        if (self.attr & core_attr::UNMUTE) != 0 {
            let ml = i32::from(self.mvolxl() as i16);
            let mr = i32::from(self.mvolxr() as i16);
            mix_l = (mix_l * ml) >> 15;
            mix_r = (mix_r * mr) >> 15;
        } else {
            mix_l = 0;
            mix_r = 0;
        }

        let out_l = mix_l.clamp(i32::from(i16::MIN), i32::from(i16::MAX)) as i16;
        let out_r = mix_r.clamp(i32::from(i16::MIN), i32::from(i16::MAX)) as i16;

        // Core 0 writes its stereo output into SPU2 RAM (`0x0400..0x04FF` L, `0x0600..0x06FF` R)
        // and checks `IRQA` (`Play!` `Iop_SpuBase.cpp`, `FETCHED`).
        if self.core_id == 0 {
            let out_l_addr = (0x0400 + self.core0_out_offset) & RAM_HW_MASK;
            let out_r_addr = (0x0600 + self.core0_out_offset) & RAM_HW_MASK;
            ram[out_l_addr as usize] = out_l as u16;
            ram[out_r_addr as usize] = out_r as u16;
            if irq_en && (out_l_addr == irqa_addr || out_r_addr == irqa_addr) {
                hit_irqa = true;
            }
            self.core0_out_offset = (self.core0_out_offset + 1) & 0xFF;
        }

        if hit_irqa {
            let was = self.irq_pending;
            self.irq_pending = true;
            irq_edge = !was;
        }

        ([out_l, out_r], irq_edge)
    }

    #[inline]
    pub fn write_mvoll(&mut self, val: u16) {
        self.mvoll = val;
        if (val & 0x8000) == 0 {
            self.mvoll_abs = direct_volume_abs(val);
        }
    }

    #[inline]
    pub fn write_mvolr(&mut self, val: u16) {
        self.mvolr = val;
        if (val & 0x8000) == 0 {
            self.mvolr_abs = direct_volume_abs(val);
        }
    }
}

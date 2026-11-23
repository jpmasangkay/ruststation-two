//! R3000A IOP Hardware Timers (`T0..T5`, `0x1F80_1100..=0x1F80_112F`, `0x1F80_1480..=0x1F80_14C3`).
//!
//! Primary clean-room sources (`FETCHED`):
//! - `ps2tek` (`local/ps2tek/index.html` L4121–4179, `#ioptimers`):
//!   * `T0..T2` (`0x1F80_1100 + n*0x10`): 16-bit counters (`COUNT`, `MODE`, `TARGET`) -> IOP IRQ `4..=6`.
//!   * `T3..T5` (`0x1F80_1480 + (n-3)*0x10`): 32-bit counters (`COUNT`, `MODE`, `TARGET`) -> IOP IRQ `14..=16`.
//!   * Mode bits: `3` zero-return, `4` compare IRQ enable, `5` overflow IRQ enable, `6` repeat IRQ,
//!     `7` LEVL toggle, `8` external clock (`T0` pixel clock `13.5 MHz`, `T1`/`T3` HBlank),
//!     `9` `T2` `/8` prescaler, `10` IRQ enabled (set on mode write & target write if `LEVL == 0`),
//!     `11` compare IRQ flag (read-to-clear), `12` overflow IRQ flag (read-to-clear),
//!     `13..=14` `T4`/`T5` prescaler (`/1`, `/8`, `/16`, `/256`).
//! - `ps2sdk` (`AFL-2.0`, `iop/system/timrman/src/timrman.c`): confirms prescaler bit encodings
//!   (`T2` `0x200` for `/8`; `T4`/`T5` `0x2000`/`0x4000`/`0x6000` for `/8`/`/16`/`/256`), IRQ lines
//!   (`4, 5, 6, 14, 15, 16`), and `TMR_HOLD_REG` (`0x1F80_14B0..=0x1F80_14BF`) / `TMR_HOLD_MODE` (`0x1F80_14C0`).
//! - `Play!` (`BSD-2-Clause`, `Source/iop/Iop_RootCounters.cpp`): confirms `T2` gate stop behavior
//!   and 16-bit vs 32-bit widths.

use crate::bus::intc::{IopIntc, IopIrqFlags};
use crate::scheduler::{HardwareEventKind, Scheduler};

/// Number of IOP hardware timers (`T0..T5`).
pub const IOP_TIMER_COUNT: usize = 6;

/// EE cycles per IOP sysclock tick (`294.912 MHz / 36.864 MHz = 8`).
pub const EE_CYCLES_PER_IOP_TICK: u32 = 8;

/// Approximate EE cycles per `13.5 MHz` pixel-clock tick for Timer 0 (`294.912 / 13.5 ~= 21.85`,
/// registered as `H-IOP-TMR-01` `GUESS` in `docs/HARDWARE_NOTES.md`).
pub const EE_CYCLES_PER_PIXEL_CLOCK_TICK: u32 = 22;

/// Maximum EE-cycle horizon scheduled at once for a single 32-bit timer (`~10 seconds` of EE time).
const MAX_TIMER_EVENT_HORIZON_EE_CYCLES: u64 = 1u64 << 32;

/// IOP Timer `MODE` (`+0x04`) bit masks (`ps2tek` `#ioptimers` L4138–4156, `FETCHED`).
pub mod iop_timer_mode {
    /// Bit 0: Gate enable.
    pub const GATE_EN: u32 = 1 << 0;
    /// Bits `1..=2`: Gate mode (`0..=3`).
    pub const GATE_MODE_MASK: u32 = 0b11 << 1;
    /// Bit 3: Zero-return (reset counter to `0` on compare match).
    pub const ZERO_RETURN: u32 = 1 << 3;
    /// Bit 4: Compare interrupt enable.
    pub const CMP_IRQ_EN: u32 = 1 << 4;
    /// Bit 5: Overflow interrupt enable.
    pub const OVF_IRQ_EN: u32 = 1 << 5;
    /// Bit 6: Repeat interrupt (`0` = one-shot clears bit 10 after IRQ).
    pub const REPEAT_IRQ: u32 = 1 << 6;
    /// Bit 7: `LEVL` (toggle bit 10 on IRQ when bit 6 is set).
    pub const LEVL: u32 = 1 << 7;
    /// Bit 8: Use external clock source (`T0`: pixel clock; `T1`/`T3`: HBlank).
    pub const EXT_SIGNAL: u32 = 1 << 8;
    /// Bit 9: Timer 2 `/8` prescaler (`ps2sdk` `timrman.c` L551).
    pub const T2_PRESCALE_8: u32 = 1 << 9;
    /// Bit 10: Interrupts enabled / ready (`R`; set to `1` on `MODE` write).
    pub const IRQ_ENABLED: u32 = 1 << 10;
    /// Bit 11: Compare interrupt raised (`R`; cleared on `MODE` read).
    pub const CMP_IRQ_FLAG: u32 = 1 << 11;
    /// Bit 12: Overflow interrupt raised (`R`; cleared on `MODE` read).
    pub const OVF_IRQ_FLAG: u32 = 1 << 12;
    /// Bits `13..=14`: Timer 4/5 prescaler (`0`=/1, `1`=/8, `2`=/16, `3`=/256).
    pub const T45_PRESCALE_MASK: u32 = 0b11 << 13;
    /// Writable configuration bit mask (all bits except `10`, `11`, `12` and upper `15..=31`).
    pub const WRITABLE_MASK: u32 = 0x63FF;
}

/// State of a single IOP hardware timer channel (`T0..T2`: 16-bit, `T3..T5`: 32-bit).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct IopTimerChannel {
    /// Committed counter value as of `last_sync_ee_cycle`.
    pub count: u32,
    /// Absolute EE cycle timestamp when `count` and `ee_remainder` were last synchronized.
    pub last_sync_ee_cycle: u64,
    /// Sub-tick EE cycle remainder (`< divider`).
    pub ee_remainder: u32,
    /// `MODE` (`+0x04`) configuration and status flags (`bits 0..=14`).
    pub mode: u32,
    /// `TARGET` (`+0x08`) compare register.
    pub target: u32,
}

impl IopTimerChannel {
    pub const fn new() -> Self {
        Self {
            count: 0,
            last_sync_ee_cycle: 0,
            ee_remainder: 0,
            mode: iop_timer_mode::IRQ_ENABLED,
            target: 0,
        }
    }

    /// Returns `true` if timer `idx` is currently stopped by gate configuration (`T2` gate modes 0/3).
    #[inline]
    pub const fn is_stopped(&self, idx: usize) -> bool {
        if idx == 2 && (self.mode & iop_timer_mode::GATE_EN) != 0 {
            let gmode = (self.mode & iop_timer_mode::GATE_MODE_MASK) >> 1;
            return gmode == 0 || gmode == 3;
        }
        false
    }

    /// Return EE cycles per timer tick for sysclock / prescaled / pixel-clock modes, or `None`
    /// when clocked externally by `HBlank` (`T1`/`T3` with `mode.8 == 1`) or stopped.
    #[inline]
    pub const fn ee_cycles_per_tick(&self, idx: usize) -> Option<u32> {
        if self.is_stopped(idx) {
            return None;
        }
        match idx {
            0 => {
                if (self.mode & iop_timer_mode::EXT_SIGNAL) != 0 {
                    Some(EE_CYCLES_PER_PIXEL_CLOCK_TICK)
                } else {
                    Some(EE_CYCLES_PER_IOP_TICK)
                }
            }
            1 | 3 => {
                if (self.mode & iop_timer_mode::EXT_SIGNAL) != 0 {
                    None // Clocked by HBlank events
                } else {
                    Some(EE_CYCLES_PER_IOP_TICK)
                }
            }
            2 => {
                if (self.mode & iop_timer_mode::T2_PRESCALE_8) != 0 {
                    Some(EE_CYCLES_PER_IOP_TICK * 8)
                } else {
                    Some(EE_CYCLES_PER_IOP_TICK)
                }
            }
            4 | 5 => {
                let shift = (self.mode & iop_timer_mode::T45_PRESCALE_MASK) >> 13;
                let prescale = match shift {
                    0 => 1,
                    1 => 8,
                    2 => 16,
                    _ => 256,
                };
                Some(EE_CYCLES_PER_IOP_TICK * prescale)
            }
            _ => Some(EE_CYCLES_PER_IOP_TICK),
        }
    }

    /// Returns `true` if timer `idx` is clocked by `HBlank` (`T1`/`T3` with `EXT_SIGNAL == 1`).
    #[inline]
    pub const fn is_hblank_clocked(&self, idx: usize) -> bool {
        (idx == 1 || idx == 3)
            && (self.mode & iop_timer_mode::EXT_SIGNAL) != 0
            && !self.is_stopped(idx)
    }

    #[inline]
    const fn bit_mask(idx: usize) -> u32 {
        if idx < 3 {
            0x0000_FFFF
        } else {
            0xFFFF_FFFF
        }
    }

    #[inline]
    const fn modulus(idx: usize) -> u64 {
        if idx < 3 {
            0x1_0000
        } else {
            0x1_0000_0000
        }
    }

    /// Compute the live `COUNT` register purely (`&self`) at `current_ee_cycle` without mutating
    /// timer state or advancing scheduler time.
    pub fn compute_live_count(&self, idx: usize, current_ee_cycle: u64) -> u32 {
        let mask = Self::bit_mask(idx);
        let Some(divider) = self.ee_cycles_per_tick(idx) else {
            return self.count & mask;
        };
        let elapsed = current_ee_cycle.saturating_sub(self.last_sync_ee_cycle);
        let total_ee = u64::from(self.ee_remainder).saturating_add(elapsed);
        let ticks = total_ee / u64::from(divider);
        if ticks == 0 {
            return self.count & mask;
        }

        let modulus = Self::modulus(idx);
        let cur = u64::from(self.count & mask);
        let target = u64::from(self.target & mask);
        let zret = (self.mode & iop_timer_mode::ZERO_RETURN) != 0;

        if zret {
            if target == 0 {
                // Zero-return with target == 0 wraps immediately to 0 after hitting 0.
                let to_zero = modulus - cur;
                if ticks < to_zero {
                    ((cur + ticks) as u32) & mask
                } else {
                    0
                }
            } else {
                let to_target = if cur < target {
                    target - cur
                } else {
                    modulus - cur + target
                };
                if ticks < to_target {
                    ((cur + ticks) % modulus) as u32 & mask
                } else {
                    let after_first = ticks - to_target;
                    ((after_first % target) as u32) & mask
                }
            }
        } else {
            ((cur.wrapping_add(ticks) % modulus) as u32) & mask
        }
    }

    /// Advance this timer by `ticks` increments, raising `irq_flag` on `iop_intc` for compare
    /// and overflow events according to `ps2tek` `#ioptimers` L4141–4178.
    pub fn advance_ticks(
        &mut self,
        idx: usize,
        mut ticks: u64,
        irq_flag: IopIrqFlags,
        intc: &mut IopIntc,
    ) {
        let mask = Self::bit_mask(idx);
        let modulus = Self::modulus(idx);
        let target = u64::from(self.target & mask);
        let zret = (self.mode & iop_timer_mode::ZERO_RETURN) != 0;

        // Guard loop iterations explicitly (TigerStyle upper bound).
        let mut iter_guard = 0u32;
        while ticks > 0 && iter_guard < 16 {
            iter_guard += 1;
            let cur = u64::from(self.count & mask);
            let ticks_to_cmp = if cur < target {
                target - cur
            } else {
                modulus - cur + target
            };
            let ticks_to_ovf = modulus - cur;
            let next_step = ticks_to_cmp.min(ticks_to_ovf);

            if ticks < next_step {
                self.count = ((cur + ticks) % modulus) as u32 & mask;
                break;
            }

            // Fast-forward multiple identical full periods when no new IRQ state transitions can occur.
            let next_val = (cur + next_step) % modulus;
            ticks -= next_step;
            self.count = (next_val as u32) & mask;

            let hit_ovf = next_step == ticks_to_ovf;
            let hit_cmp = next_val == target;

            if hit_ovf {
                self.mode |= iop_timer_mode::OVF_IRQ_FLAG;
                if (self.mode & iop_timer_mode::OVF_IRQ_EN) != 0 {
                    self.trigger_irq(irq_flag, intc);
                }
            }

            if hit_cmp {
                self.mode |= iop_timer_mode::CMP_IRQ_FLAG;
                if (self.mode & iop_timer_mode::CMP_IRQ_EN) != 0 {
                    self.trigger_irq(irq_flag, intc);
                }
                if zret {
                    self.count = 0;
                }
            }

            // If many ticks remain after the first event (e.g., tiny target == 1 over a long batch),
            // collapse full periods cleanly in O(1) while preserving final phase.
            if ticks > 0 && iter_guard >= 4 {
                let period = if zret && target > 0 { target } else { modulus };
                ticks %= period;
            }
        }
    }

    #[inline]
    fn trigger_irq(&mut self, irq_flag: IopIrqFlags, intc: &mut IopIntc) {
        let repeat = (self.mode & iop_timer_mode::REPEAT_IRQ) != 0;
        let levl = (self.mode & iop_timer_mode::LEVL) != 0;

        if (self.mode & iop_timer_mode::IRQ_ENABLED) != 0 {
            intc.raise_irq(irq_flag);
        }

        if !repeat {
            // One-shot: clear IRQ_ENABLED (bit 10) after firing.
            self.mode &= !iop_timer_mode::IRQ_ENABLED;
        } else if levl {
            // Repeat + LEVL: toggle bit 10 on each trigger.
            self.mode ^= iop_timer_mode::IRQ_ENABLED;
        }
    }

    /// Compute EE cycles until the next compare or overflow IRQ event (if an IRQ is enabled).
    pub fn ee_cycles_to_next_irq(&self, idx: usize) -> Option<u64> {
        let irq_wanted =
            (self.mode & (iop_timer_mode::CMP_IRQ_EN | iop_timer_mode::OVF_IRQ_EN)) != 0;
        if !irq_wanted {
            return None;
        }
        let divider = u64::from(self.ee_cycles_per_tick(idx)?);
        let mask = Self::bit_mask(idx);
        let modulus = Self::modulus(idx);
        let cur = u64::from(self.count & mask);
        let target = u64::from(self.target & mask);

        let mut min_ticks = u64::MAX;
        if (self.mode & iop_timer_mode::CMP_IRQ_EN) != 0 {
            let to_cmp = if cur < target {
                target - cur
            } else {
                modulus - cur + target
            };
            min_ticks = min_ticks.min(to_cmp);
        }
        if (self.mode & iop_timer_mode::OVF_IRQ_EN) != 0 {
            let to_ovf = modulus - cur;
            min_ticks = min_ticks.min(to_ovf);
        }
        if min_ticks == u64::MAX {
            return None;
        }

        let total_ee = min_ticks
            .saturating_mul(divider)
            .saturating_sub(u64::from(self.ee_remainder));
        Some(total_ee.clamp(1, MAX_TIMER_EVENT_HORIZON_EE_CYCLES))
    }
}

/// Bank of 6 R3000A IOP hardware timers (`T0..T2` 16-bit, `T3..T5` 32-bit) plus hold registers.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct IopTimers {
    pub channels: [IopTimerChannel; IOP_TIMER_COUNT],
    /// `0x1F80_14B0..=0x1F80_14BF`: `TMR_HOLD_REG[0..4]` (`ps2sdk` `timrman.c` L33).
    pub hold_regs: [u32; 4],
    /// `0x1F80_14C0`: `TMR_HOLD_MODE` (`ps2sdk` `timrman.c` L34).
    pub hold_mode: u32,
}

impl Default for IopTimers {
    fn default() -> Self {
        Self::new()
    }
}

impl IopTimers {
    pub const fn new() -> Self {
        Self {
            channels: [IopTimerChannel::new(); IOP_TIMER_COUNT],
            hold_regs: [0; 4],
            hold_mode: 0,
        }
    }

    /// Map IOP timer index `0..=5` to its [`IopIrqFlags`] interrupt line (`ps2sdk` `timrman.c`).
    #[inline(always)]
    pub const fn irq_flag(idx: usize) -> IopIrqFlags {
        match idx {
            0 => IopIrqFlags::TMR0,
            1 => IopIrqFlags::TMR1,
            2 => IopIrqFlags::TMR2,
            3 => IopIrqFlags::TMR3,
            4 => IopIrqFlags::TMR4,
            _ => IopIrqFlags::TMR5,
        }
    }

    /// Decode an IOP physical timer register address (`0x1F80_1100..=0x1F80_112F` or
    /// `0x1F80_1480..=0x1F80_14AF`) into `(timer_idx, reg_offset_in_block)`.
    #[inline]
    pub const fn decode_addr(paddr: u32) -> Option<(usize, u32)> {
        if paddr >= 0x1F80_1100 && paddr <= 0x1F80_112F {
            let idx = ((paddr - 0x1F80_1100) >> 4) as usize;
            Some((idx, paddr & 0xF))
        } else if paddr >= 0x1F80_1480 && paddr <= 0x1F80_14AF {
            let idx = 3 + (((paddr - 0x1F80_1480) >> 4) as usize);
            Some((idx, paddr & 0xF))
        } else {
            None
        }
    }

    /// Pure (`&self`) counter readout at `current_ee_cycle` (never mutates time or fires IRQs).
    #[inline]
    pub fn read_count(&self, idx: usize, current_ee_cycle: u64) -> u32 {
        self.channels[idx].compute_live_count(idx, current_ee_cycle)
    }

    /// Pure (`&self`) target register readout.
    #[inline]
    pub const fn read_target(&self, idx: usize) -> u32 {
        self.channels[idx].target & IopTimerChannel::bit_mask(idx)
    }

    /// Pure (`&self`) non-destructive `MODE` inspection (does not clear bits `11..=12`).
    #[inline]
    pub const fn peek_mode(&self, idx: usize) -> u32 {
        self.channels[idx].mode & 0x7FFF
    }

    /// Read `MODE` (`+0x04`), clearing raised compare/overflow flags (`bits 11..=12`) per
    /// `ps2tek` `#ioptimers` L4159 (`FETCHED`).
    pub fn read_mode(&mut self, idx: usize, current_ee_cycle: u64, intc: &mut IopIntc) -> u32 {
        self.sync_channel(idx, current_ee_cycle, intc);
        let val = self.channels[idx].mode & 0x7FFF;
        self.channels[idx].mode &= !(iop_timer_mode::CMP_IRQ_FLAG | iop_timer_mode::OVF_IRQ_FLAG);
        val
    }

    /// Write `COUNT` (`+0x00`), synchronizing elapsed time and rescheduling any enabled IRQ event.
    pub fn write_count(
        &mut self,
        idx: usize,
        val: u32,
        current_ee_cycle: u64,
        intc: &mut IopIntc,
        scheduler: &mut Scheduler,
    ) {
        self.sync_channel(idx, current_ee_cycle, intc);
        let mask = IopTimerChannel::bit_mask(idx);
        let ch = &mut self.channels[idx];
        ch.count = val & mask;
        ch.last_sync_ee_cycle = current_ee_cycle;
        ch.ee_remainder = 0;
        self.reschedule_channel(idx, scheduler);
    }

    /// Write `MODE` (`+0x04`): resets `COUNT = 0`, sets bit 10 (`IRQ_ENABLED`), clears flags
    /// `11..=12`, and reschedules `HardwareEventKind::IopTimer(idx)`.
    pub fn write_mode(
        &mut self,
        idx: usize,
        val: u32,
        current_ee_cycle: u64,
        intc: &mut IopIntc,
        scheduler: &mut Scheduler,
    ) {
        self.sync_channel(idx, current_ee_cycle, intc);
        let ch = &mut self.channels[idx];
        ch.count = 0;
        ch.last_sync_ee_cycle = current_ee_cycle;
        ch.ee_remainder = 0;
        ch.mode = (val & iop_timer_mode::WRITABLE_MASK) | iop_timer_mode::IRQ_ENABLED;
        self.reschedule_channel(idx, scheduler);
    }

    /// Write `TARGET` (`+0x08`): sets bit 10 (`IRQ_ENABLED`) when `LEVL == 0` (`ps2tek` L4178)
    /// and reschedules `HardwareEventKind::IopTimer(idx)`.
    pub fn write_target(
        &mut self,
        idx: usize,
        val: u32,
        current_ee_cycle: u64,
        intc: &mut IopIntc,
        scheduler: &mut Scheduler,
    ) {
        self.sync_channel(idx, current_ee_cycle, intc);
        let mask = IopTimerChannel::bit_mask(idx);
        let ch = &mut self.channels[idx];
        ch.target = val & mask;
        if (ch.mode & iop_timer_mode::LEVL) == 0 {
            ch.mode |= iop_timer_mode::IRQ_ENABLED;
        }
        self.reschedule_channel(idx, scheduler);
    }

    /// Handle a scheduled `HardwareEventKind::IopTimer(idx)` wakeup at `trigger_cycle`.
    pub fn on_timer_event(
        &mut self,
        idx: usize,
        trigger_cycle: u64,
        intc: &mut IopIntc,
        scheduler: &mut Scheduler,
    ) {
        if idx >= IOP_TIMER_COUNT {
            return;
        }
        self.sync_channel(idx, trigger_cycle, intc);
        self.reschedule_channel(idx, scheduler);
    }

    /// Advance `HBlank`-clocked IOP timers (`T1` and `T3` with `EXT_SIGNAL == 1`) by 1 tick.
    pub fn on_hblank(&mut self, trigger_cycle: u64, intc: &mut IopIntc) {
        for idx in [1usize, 3usize] {
            if self.channels[idx].is_hblank_clocked(idx) {
                self.channels[idx].last_sync_ee_cycle = trigger_cycle;
                self.channels[idx].advance_ticks(idx, 1, Self::irq_flag(idx), intc);
            }
        }
    }

    /// Synchronize channel `idx` up to `current_ee_cycle`.
    fn sync_channel(&mut self, idx: usize, current_ee_cycle: u64, intc: &mut IopIntc) {
        let ch = &mut self.channels[idx];
        let Some(divider) = ch.ee_cycles_per_tick(idx) else {
            ch.last_sync_ee_cycle = current_ee_cycle;
            return;
        };
        let elapsed = current_ee_cycle.saturating_sub(ch.last_sync_ee_cycle);
        let total_ee = u64::from(ch.ee_remainder).saturating_add(elapsed);
        let ticks = total_ee / u64::from(divider);
        ch.ee_remainder = (total_ee % u64::from(divider)) as u32;
        ch.last_sync_ee_cycle = current_ee_cycle;
        if ticks > 0 {
            ch.advance_ticks(idx, ticks, Self::irq_flag(idx), intc);
        }
    }

    fn reschedule_channel(&self, idx: usize, scheduler: &mut Scheduler) {
        let kind = HardwareEventKind::IopTimer(idx as u8);
        scheduler.cancel_by_kind(kind);
        if let Some(delta) = self.channels[idx].ee_cycles_to_next_irq(idx) {
            scheduler.schedule(delta, kind);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn iop_timer_t5_32bit_prescaler_pure_count_and_mode_read_clear() {
        let mut timers = IopTimers::new();
        let mut intc = IopIntc::new();
        let mut sched = Scheduler::new();

        // Timer 5 (idx=5, 32-bit, IRQ 16): prescale /256 (bits 13..=14 = 3 => 2048 EE cycles/tick),
        // target = 5, zero-return + compare IRQ + repeat.
        let mode = iop_timer_mode::ZERO_RETURN
            | iop_timer_mode::CMP_IRQ_EN
            | iop_timer_mode::REPEAT_IRQ
            | (3 << 13);
        timers.write_target(5, 5, sched.current_ee_cycle, &mut intc, &mut sched);
        timers.write_mode(5, mode, sched.current_ee_cycle, &mut intc, &mut sched);

        // Pure &self read after 3 ticks (6144 EE cycles) returns 3 without mutating state.
        assert_eq!(timers.read_count(5, 3 * 2048), 3);
        assert_eq!(timers.channels[5].count, 0);
        assert_eq!(intc.read_stat() & IopIrqFlags::TMR5.bits(), 0);

        // Advance scheduler to 5 ticks (10240 EE cycles) -> compare match, ZRET -> 0, TMR5 IRQ raised.
        sched.advance(5 * 2048);
        while let Some(ev) = sched.pop_due_event() {
            if let HardwareEventKind::IopTimer(idx) = ev.kind {
                timers.on_timer_event(usize::from(idx), ev.trigger_cycle, &mut intc, &mut sched);
            }
        }
        assert_eq!(timers.read_count(5, sched.current_ee_cycle), 0);
        assert_ne!(intc.read_stat() & IopIrqFlags::TMR5.bits(), 0);
        assert_ne!(timers.peek_mode(5) & iop_timer_mode::CMP_IRQ_FLAG, 0);

        // Reading MODE returns CMP_IRQ_FLAG set and clears ONLY bits 11..=12.
        let m1 = timers.read_mode(5, sched.current_ee_cycle, &mut intc);
        assert_ne!(m1 & iop_timer_mode::CMP_IRQ_FLAG, 0);
        assert_ne!(m1 & iop_timer_mode::IRQ_ENABLED, 0);
        let m2 = timers.read_mode(5, sched.current_ee_cycle, &mut intc);
        assert_eq!(m2 & iop_timer_mode::CMP_IRQ_FLAG, 0);
        assert_ne!(m2 & iop_timer_mode::IRQ_ENABLED, 0);
    }

    #[test]
    fn iop_timer_t1_hblank_and_t2_oneshot_prescale8() {
        let mut timers = IopTimers::new();
        let mut intc = IopIntc::new();
        let mut sched = Scheduler::new();

        // T1 (16-bit, HBlank clocked, target = 2, compare IRQ enabled).
        timers.write_target(1, 2, 0, &mut intc, &mut sched);
        timers.write_mode(
            1,
            iop_timer_mode::EXT_SIGNAL | iop_timer_mode::CMP_IRQ_EN | iop_timer_mode::ZERO_RETURN,
            0,
            &mut intc,
            &mut sched,
        );
        timers.on_hblank(18_740, &mut intc);
        assert_eq!(timers.read_count(1, 18_740), 1);
        assert_eq!(intc.read_stat() & IopIrqFlags::TMR1.bits(), 0);
        timers.on_hblank(37_480, &mut intc);
        assert_eq!(timers.read_count(1, 37_480), 0);
        assert_ne!(intc.read_stat() & IopIrqFlags::TMR1.bits(), 0);

        // T2 (16-bit, /8 prescaler = 64 EE/tick, one-shot compare IRQ at target = 4).
        timers.write_target(2, 4, 0, &mut intc, &mut sched);
        timers.write_mode(
            2,
            iop_timer_mode::T2_PRESCALE_8
                | iop_timer_mode::CMP_IRQ_EN
                | iop_timer_mode::ZERO_RETURN,
            0,
            &mut intc,
            &mut sched,
        );
        sched.advance(4 * 64);
        while let Some(ev) = sched.pop_due_event() {
            if let HardwareEventKind::IopTimer(idx) = ev.kind {
                timers.on_timer_event(usize::from(idx), ev.trigger_cycle, &mut intc, &mut sched);
            }
        }
        assert_ne!(intc.read_stat() & IopIrqFlags::TMR2.bits(), 0);
        // One-shot clears IRQ_ENABLED (bit 10) after firing.
        assert_eq!(timers.peek_mode(2) & iop_timer_mode::IRQ_ENABLED, 0);
    }
}

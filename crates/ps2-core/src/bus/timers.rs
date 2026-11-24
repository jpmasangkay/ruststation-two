//! Emotion Engine 16-bit Hardware Timers (`TIM0..TIM3`, `0x1000_0000..=0x1000_1FFF`).
//!
//! Primary clean-room source references:
//! - `ps2tek` (`local/ps2tek/index.html` `#eetimers` L1181–1244 & `#iomaps`, `FETCHED`):
//!   * Four 16-bit timers clocked from `BUSCLK` (`~147.456 MHz`, i.e., `1` BUSCLK = `2` EE cycles):
//!     - Timer 0: `0x1000_0000..=0x1000_0030` (`INTC` bit 9 = `TIM0`)
//!     - Timer 1: `0x1000_0800..=0x1000_0830` (`INTC` bit 10 = `TIM1`)
//!     - Timer 2: `0x1000_1000..=0x1000_1020` (`INTC` bit 11 = `TIM2`, no `HOLD` register)
//!     - Timer 3: `0x1000_1800..=0x1000_1820` (`INTC` bit 12 = `TIM3`, no `HOLD` register)
//!   * Register offsets within each `0x800` timer block:
//!     - `+0x00`: `TN_COUNT` (16-bit counter)
//!     - `+0x10`: `TN_MODE` (bits `0..=9` control, bits `10..=11` `EQUF`/`OVFF` write-1-to-clear)
//!     - `+0x20`: `TN_COMP` (16-bit compare target)
//!     - `+0x30`: `TN_HOLD` (16-bit hold register latched on SBUS IRQ, `TIM0` and `TIM1` only)
//!   * Gate function (`GATE` bit 2, `GATS` bit 3 [`0 = HBlank`, `1 = VBlank`], `GATM` bits `4..=5`):
//!     - `0`: Count while gate is not active
//!     - `1`: Reset counter on low -> high gate transition (`VBlankStart` / `HBlank`)
//!     - `2`: Reset counter on high -> low gate transition (`VBlankEnd` / `HBlank`)
//!     - `3`: Reset counter on both high <-> low gate transitions
//!   * Edge-triggered interrupt behavior (`ps2tek` L1218–1220):
//!     - Only raises `INTC` `TIMn` when `EQUF` (bit 10) or `OVFF` (bit 11) transitions `0 -> 1`.
//! - `Play!` (`BSD-2-Clause`, `Source/ee/Timer.cpp`, `FETCHED`): confirms `VBlankStart`/`VBlankEnd`
//!   gate-edge counter resets and `TN_HOLD` read/write semantics.

use crate::scheduler::{HardwareEventKind, Scheduler};

use super::intc::{EeIntc, IntcFlags};

/// Number of hardware timers on the Emotion Engine (`ps2tek` `#eetimers`).
pub const EE_TIMER_COUNT: usize = 4;

/// `TN_MODE` bit masks (`ps2tek` `#eetimers`).
pub mod mode_bits {
    /// Bits `0..=1`: Clock selection (`0` = BUSCLK, `1` = BUSCLK/16, `2` = BUSCLK/256, `3` = HBLANK).
    pub const CLKS_MASK: u32 = 0b11;
    /// Bit `2`: Gate function enable.
    pub const GATE: u32 = 1 << 2;
    /// Bit `3`: Gate input (`0` = HBLANK, `1` = VBLANK).
    pub const GATS: u32 = 1 << 3;
    /// Bits `4..=5`: Gate mode (`0..=3`).
    pub const GATM_MASK: u32 = 0b11 << 4;
    /// Bit `6`: Zero-return when `COUNT == COMP`.
    pub const ZRET: u32 = 1 << 6;
    /// Bit `7`: Count enable (`1` = running).
    pub const CUE: u32 = 1 << 7;
    /// Bit `8`: Compare interrupt enable.
    pub const CMPE: u32 = 1 << 8;
    /// Bit `9`: Overflow interrupt enable.
    pub const OVFE: u32 = 1 << 9;
    /// Bit `10`: Equal flag (`COUNT == COMP` reached; write `1` to clear).
    pub const EQUF: u32 = 1 << 10;
    /// Bit `11`: Overflow flag (`0xFFFF -> 0x0000` wrapped; write `1` to clear).
    pub const OVFF: u32 = 1 << 11;
}

/// Pure O(1) projection of a channel after advancing `ticks` increments.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
struct ProjectedAdvance {
    new_count: u16,
    hit_ovf: bool,
    hit_comp: bool,
}

/// State of a single 16-bit EE hardware timer (`ps2tek` `#eetimers`).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct EeTimerChannel {
    /// `TN_COUNT` (`+0x00`): 16-bit counter committed at `last_sync_ee_cycle` (`0x0000..=0xFFFF`).
    pub count: u16,
    /// Absolute EE cycle timestamp when `count` and `ee_cycle_remainder` were last synchronized.
    pub last_sync_ee_cycle: u64,
    /// `TN_MODE` (`+0x10`): 12-bit mode and status register.
    pub mode: u32,
    /// `TN_COMP` (`+0x20`): 16-bit compare value (`0x0000..=0xFFFF`).
    pub comp: u16,
    /// `TN_HOLD` (`+0x30`): 16-bit hold value latched on `SBUS` IRQ (`TIM0` and `TIM1` only).
    pub hold: u16,
    /// Sub-tick EE cycle remainder for prescaled BUSCLK modes (`< divider`: `2`, `32`, or `512`).
    pub ee_cycle_remainder: u32,
}

impl EeTimerChannel {
    pub const fn new() -> Self {
        Self {
            count: 0,
            last_sync_ee_cycle: 0,
            mode: 0,
            comp: 0,
            hold: 0,
            ee_cycle_remainder: 0,
        }
    }

    /// Returns `true` if `CUE` (bit 7 of `TN_MODE`) is set (`ps2tek` `#eetimers`).
    #[inline(always)]
    pub const fn is_enabled(&self) -> bool {
        (self.mode & mode_bits::CUE) != 0
    }

    /// Returns `true` if `GATE` (bit 2 of `TN_MODE`) is set.
    #[inline(always)]
    pub const fn gate_enabled(&self) -> bool {
        (self.mode & mode_bits::GATE) != 0
    }

    /// Returns `true` if `GATS` (bit 3) selects `VBLANK` (`false` = `HBLANK`).
    #[inline(always)]
    pub const fn gate_is_vblank(&self) -> bool {
        (self.mode & mode_bits::GATS) != 0
    }

    /// Returns gate mode `GATM` (`bits 4..=5`, `0..=3`).
    #[inline(always)]
    pub const fn gate_mode(&self) -> u32 {
        (self.mode & mode_bits::GATM_MASK) >> 4
    }

    /// Returns `true` if `GATM == 0` ("count while gate not active") is currently pausing this timer.
    #[inline(always)]
    pub const fn is_gate_paused(&self, in_vblank: bool) -> bool {
        self.gate_enabled() && self.gate_is_vblank() && self.gate_mode() == 0 && in_vblank
    }

    /// Return the clock divider in EE cycles per timer increment for `CLKS` modes `0..=2`,
    /// or `None` when `CLKS == 3` (`HBLANK` clock source).
    #[inline(always)]
    pub const fn ee_cycles_per_tick(&self) -> Option<u32> {
        match self.mode & mode_bits::CLKS_MASK {
            0 => Some(2),
            1 => Some(32),
            2 => Some(512),
            _ => None,
        }
    }

    /// Returns `Some(divider)` when this channel is actively counting BUSCLK ticks.
    #[inline(always)]
    pub const fn active_busclk_divider(&self, in_vblank: bool) -> Option<u32> {
        if !self.is_enabled() || self.is_gate_paused(in_vblank) {
            return None;
        }
        self.ee_cycles_per_tick()
    }

    /// Write `TN_MODE` (`+0x10`): bits `0..=9` replace the mode configuration; bits `10..=11`
    /// (`EQUF` and `OVFF`) are write-1-to-clear (`ps2tek` `#eetimers`).
    #[inline]
    pub fn write_mode(&mut self, val: u32) {
        let preserved_flags = self.mode & (mode_bits::EQUF | mode_bits::OVFF);
        let cleared_flags = preserved_flags & !(val & (mode_bits::EQUF | mode_bits::OVFF));
        self.mode = (val & 0x03FF) | cleared_flags;
    }

    /// Distance in timer ticks (`1..=0x1_0000`) to next compare match and next overflow.
    #[inline(always)]
    const fn ticks_to_comp_and_ovf(&self) -> (u64, u64) {
        let cur = self.count as u64;
        let comp = self.comp as u64;
        let ticks_to_comp = if cur < comp {
            comp - cur
        } else {
            0x1_0000 - cur + comp
        };
        let ticks_to_ovf = 0x1_0000 - cur;
        (ticks_to_comp, ticks_to_ovf)
    }

    /// Project the exact counter value and compare/overflow crossings after `ticks` increments in O(1).
    #[inline]
    const fn project_ticks(&self, ticks: u64) -> ProjectedAdvance {
        if ticks == 0 {
            return ProjectedAdvance {
                new_count: self.count,
                hit_ovf: false,
                hit_comp: false,
            };
        }

        let cur = self.count as u64;
        let comp = self.comp as u64;
        let zret = (self.mode & mode_bits::ZRET) != 0;
        let (ticks_to_comp, ticks_to_ovf) = self.ticks_to_comp_and_ovf();

        if !zret || comp == 0 {
            let hit_ovf = ticks >= ticks_to_ovf;
            let hit_comp = ticks >= ticks_to_comp;
            let new_count = (cur.wrapping_add(ticks) & 0xFFFF) as u16;
            ProjectedAdvance {
                new_count,
                hit_ovf,
                hit_comp,
            }
        } else if ticks < ticks_to_comp {
            let hit_ovf = ticks >= ticks_to_ovf;
            let new_count = (cur.wrapping_add(ticks) & 0xFFFF) as u16;
            ProjectedAdvance {
                new_count,
                hit_ovf,
                hit_comp: false,
            }
        } else {
            let hit_ovf = cur >= comp;
            let after_first = ticks - ticks_to_comp;
            let new_count = (after_first % comp) as u16;
            ProjectedAdvance {
                new_count,
                hit_ovf,
                hit_comp: true,
            }
        }
    }

    /// Pure (`&self`) computation of live `(TN_COUNT, TN_MODE)` at `current_ee_cycle` without mutating state.
    #[inline]
    pub const fn compute_live_state(&self, current_ee_cycle: u64, in_vblank: bool) -> (u16, u32) {
        let base_mode = self.mode & 0x0FFF;
        let Some(divider) = self.active_busclk_divider(in_vblank) else {
            return (self.count, base_mode);
        };
        let elapsed = current_ee_cycle.saturating_sub(self.last_sync_ee_cycle);
        let total_ee = (self.ee_cycle_remainder as u64).saturating_add(elapsed);
        let ticks = total_ee / (divider as u64);
        if ticks == 0 {
            return (self.count, base_mode);
        }
        let proj = self.project_ticks(ticks);
        let mut live_mode = base_mode;
        if proj.hit_ovf && (live_mode & mode_bits::OVFE) != 0 {
            live_mode |= mode_bits::OVFF;
        }
        if proj.hit_comp && (live_mode & mode_bits::CMPE) != 0 {
            live_mode |= mode_bits::EQUF;
        }
        (proj.new_count, live_mode)
    }

    /// Apply a projected advance to `self`, firing `irq_flag` on `0 -> 1` flag transitions.
    #[inline]
    fn commit_projected(&mut self, proj: ProjectedAdvance, irq_flag: IntcFlags, intc: &mut EeIntc) {
        self.count = proj.new_count;
        if proj.hit_ovf && (self.mode & mode_bits::OVFE) != 0 && (self.mode & mode_bits::OVFF) == 0
        {
            self.mode |= mode_bits::OVFF;
            intc.raise_irq(irq_flag);
        }
        if proj.hit_comp && (self.mode & mode_bits::CMPE) != 0 && (self.mode & mode_bits::EQUF) == 0
        {
            self.mode |= mode_bits::EQUF;
            intc.raise_irq(irq_flag);
        }
    }

    /// Synchronize this channel up to `current_ee_cycle` in O(1), raising edge-triggered IRQs.
    #[inline]
    pub fn sync_to(
        &mut self,
        current_ee_cycle: u64,
        in_vblank: bool,
        irq_flag: IntcFlags,
        intc: &mut EeIntc,
    ) {
        let Some(divider) = self.active_busclk_divider(in_vblank) else {
            self.last_sync_ee_cycle = current_ee_cycle;
            return;
        };
        let elapsed = current_ee_cycle.saturating_sub(self.last_sync_ee_cycle);
        let total_ee = u64::from(self.ee_cycle_remainder).saturating_add(elapsed);
        let div = u64::from(divider);
        let ticks = total_ee / div;
        self.ee_cycle_remainder = (total_ee % div) as u32;
        self.last_sync_ee_cycle = current_ee_cycle;
        if ticks > 0 {
            let proj = self.project_ticks(ticks);
            self.commit_projected(proj, irq_flag, intc);
        }
    }

    /// Advance this timer by `ticks` explicit increments (used for `HBLANK`-clocked timers & tests).
    pub fn advance_ticks(&mut self, ticks: u32, irq_flag: IntcFlags, intc: &mut EeIntc) {
        if ticks > 0 {
            let proj = self.project_ticks(u64::from(ticks));
            self.commit_projected(proj, irq_flag, intc);
        }
    }

    /// Compute the absolute EE cycle of the next `0 -> 1` interrupt event for this channel, if any.
    #[inline]
    pub const fn next_irq_ee_cycle(&self, in_vblank: bool) -> Option<u64> {
        let Some(divider) = self.active_busclk_divider(in_vblank) else {
            return None;
        };
        let need_comp = (self.mode & mode_bits::CMPE) != 0 && (self.mode & mode_bits::EQUF) == 0;
        let zret = (self.mode & mode_bits::ZRET) != 0;
        let can_ovf = !zret || self.comp == 0 || self.count >= self.comp;
        let need_ovf =
            can_ovf && (self.mode & mode_bits::OVFE) != 0 && (self.mode & mode_bits::OVFF) == 0;

        if !need_comp && !need_ovf {
            return None;
        }

        let (ticks_to_comp, ticks_to_ovf) = self.ticks_to_comp_and_ovf();
        let mut ticks = u64::MAX;
        if need_comp && ticks_to_comp < ticks {
            ticks = ticks_to_comp;
        }
        if need_ovf && ticks_to_ovf < ticks {
            ticks = ticks_to_ovf;
        }
        if ticks == u64::MAX {
            return None;
        }

        let ee_delta = ticks
            .saturating_mul(divider as u64)
            .saturating_sub(self.ee_cycle_remainder as u64);
        let ee_delta_clamped = if ee_delta == 0 { 1 } else { ee_delta };
        Some(self.last_sync_ee_cycle.saturating_add(ee_delta_clamped))
    }
}

/// Bank of 4 Emotion Engine 16-bit hardware timers (`TIM0..TIM3`).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct EeTimers {
    pub channels: [EeTimerChannel; EE_TIMER_COUNT],
    /// Live vertical blanking gate signal (`true` between `VBlankStart` and `VBlankEnd`).
    pub in_vblank: bool,
}

impl EeTimers {
    pub const fn new() -> Self {
        Self {
            channels: [EeTimerChannel::new(); EE_TIMER_COUNT],
            in_vblank: false,
        }
    }

    /// Map timer index `0..=3` to its `INTC` interrupt bit (`TIM0..TIM3`, bits `9..=12`, `ps2tek` `#eeintc`).
    #[inline(always)]
    pub const fn timer_irq_flag(index: usize) -> IntcFlags {
        match index {
            0 => IntcFlags::TIM0,
            1 => IntcFlags::TIM1,
            2 => IntcFlags::TIM2,
            _ => IntcFlags::TIM3,
        }
    }

    /// Re-arm or cancel `HardwareEventKind::EeTimer(idx)` on `scheduler` for channel `idx`.
    #[inline]
    pub fn reschedule_channel(&self, idx: usize, scheduler: &mut Scheduler) {
        let kind = HardwareEventKind::EeTimer(idx as u8);
        scheduler.cancel_by_kind(kind);
        if let Some(trigger_cycle) = self.channels[idx].next_irq_ee_cycle(self.in_vblank) {
            scheduler.schedule_at(trigger_cycle, kind);
        }
    }

    /// Handle a scheduled `HardwareEventKind::EeTimer(idx)` firing at `trigger_cycle`.
    #[inline]
    pub fn on_timer_event(
        &mut self,
        idx: usize,
        trigger_cycle: u64,
        intc: &mut EeIntc,
        scheduler: &mut Scheduler,
    ) {
        if idx >= EE_TIMER_COUNT {
            return;
        }
        self.channels[idx].sync_to(
            trigger_cycle,
            self.in_vblank,
            Self::timer_irq_flag(idx),
            intc,
        );
        self.reschedule_channel(idx, scheduler);
    }

    /// Synchronize all 4 channels up to `current_ee_cycle` and advance `HBLANK`-clocked/gated
    /// timers on an `HBlank` boundary (`ps2tek` `#eetimers` L1199–1208, `H-TMR-GATE-01`).
    pub fn on_hblank(
        &mut self,
        current_ee_cycle: u64,
        intc: &mut EeIntc,
        scheduler: &mut Scheduler,
    ) {
        for idx in 0..EE_TIMER_COUNT {
            if !self.channels[idx].is_enabled() {
                continue;
            }
            if self.channels[idx].gate_enabled() && !self.channels[idx].gate_is_vblank() {
                self.channels[idx].sync_to(
                    current_ee_cycle,
                    self.in_vblank,
                    Self::timer_irq_flag(idx),
                    intc,
                );
                if self.channels[idx].gate_mode() != 0 {
                    self.channels[idx].count = 0;
                    self.channels[idx].ee_cycle_remainder = 0;
                    self.reschedule_channel(idx, scheduler);
                }
            }
            if self.channels[idx].ee_cycles_per_tick().is_none()
                && !self.channels[idx].is_gate_paused(self.in_vblank)
            {
                self.channels[idx].advance_ticks(1, Self::timer_irq_flag(idx), intc);
            }
        }
    }

    /// Process `VBlankStart` (low -> high VBlank gate edge) at `current_ee_cycle`
    /// (`ps2tek` `#eetimers` L1200–1208 & `Play!` `Source/ee/Timer.cpp` L276–303, `FETCHED`).
    pub fn on_vblank_start(
        &mut self,
        current_ee_cycle: u64,
        intc: &mut EeIntc,
        scheduler: &mut Scheduler,
    ) {
        let was_vblank = self.in_vblank;
        for (idx, ch) in self.channels.iter_mut().enumerate() {
            if ch.gate_enabled() && ch.gate_is_vblank() {
                ch.sync_to(
                    current_ee_cycle,
                    was_vblank,
                    Self::timer_irq_flag(idx),
                    intc,
                );
            }
        }
        self.in_vblank = true;
        for idx in 0..EE_TIMER_COUNT {
            let ch = &mut self.channels[idx];
            if ch.is_enabled() && ch.gate_enabled() && ch.gate_is_vblank() {
                let gmode = ch.gate_mode();
                if gmode == 1 || gmode == 3 {
                    ch.count = 0;
                    ch.ee_cycle_remainder = 0;
                }
                self.reschedule_channel(idx, scheduler);
            }
        }
    }

    /// Process `VBlankEnd` (high -> low VBlank gate edge) at `current_ee_cycle`
    /// (`ps2tek` `#eetimers` L1200–1208 & `Play!` `Source/ee/Timer.cpp` L281–303, `FETCHED`).
    pub fn on_vblank_end(
        &mut self,
        current_ee_cycle: u64,
        intc: &mut EeIntc,
        scheduler: &mut Scheduler,
    ) {
        let was_vblank = self.in_vblank;
        for (idx, ch) in self.channels.iter_mut().enumerate() {
            if ch.gate_enabled() && ch.gate_is_vblank() {
                ch.sync_to(
                    current_ee_cycle,
                    was_vblank,
                    Self::timer_irq_flag(idx),
                    intc,
                );
            }
        }
        self.in_vblank = false;
        for idx in 0..EE_TIMER_COUNT {
            let ch = &mut self.channels[idx];
            if ch.is_enabled() && ch.gate_enabled() && ch.gate_is_vblank() {
                let gmode = ch.gate_mode();
                if gmode == 2 || gmode == 3 {
                    ch.count = 0;
                    ch.ee_cycle_remainder = 0;
                }
                self.reschedule_channel(idx, scheduler);
            }
        }
    }

    /// Latch live `T0_COUNT` and `T1_COUNT` into `T0_HOLD` (`0x1000_0030`) and `T1_HOLD`
    /// (`0x1000_0830`) when an `SBUS` interrupt occurs (`ps2tek` `#eetimers` L1226–1230, `FETCHED`).
    #[inline]
    pub fn on_sbus_irq(&mut self, current_ee_cycle: u64) {
        for idx in 0..2 {
            let (live_count, _) =
                self.channels[idx].compute_live_state(current_ee_cycle, self.in_vblank);
            self.channels[idx].hold = live_count;
        }
    }

    /// Pure (`&self`) read of a 32-bit timer register at `paddr` (`0x1000_0000..=0x1000_1FFF`)
    /// evaluated lazily at `current_ee_cycle` without mutating timer state.
    #[inline]
    pub const fn read32_at(&self, paddr: u32, current_ee_cycle: u64) -> u32 {
        let timer_idx = ((paddr >> 11) & 0x3) as usize;
        let reg_offset = paddr & 0x7FF;
        let ch = &self.channels[timer_idx];
        match reg_offset {
            0x000 => ch.compute_live_state(current_ee_cycle, self.in_vblank).0 as u32,
            0x010 => ch.compute_live_state(current_ee_cycle, self.in_vblank).1,
            0x020 => ch.comp as u32,
            0x030 if timer_idx < 2 => ch.hold as u32,
            _ => 0,
        }
    }

    /// Write a 32-bit timer register at `paddr` (`0x1000_0000..=0x1000_1FFF`) at `current_ee_cycle`,
    /// syncing channel state up to `current_ee_cycle` first and rescheduling `EeTimer(idx)`.
    pub fn write32_at(
        &mut self,
        paddr: u32,
        val: u32,
        current_ee_cycle: u64,
        intc: &mut EeIntc,
        scheduler: &mut Scheduler,
    ) {
        let timer_idx = ((paddr >> 11) & 0x3) as usize;
        let reg_offset = paddr & 0x7FF;
        self.channels[timer_idx].sync_to(
            current_ee_cycle,
            self.in_vblank,
            Self::timer_irq_flag(timer_idx),
            intc,
        );
        let ch = &mut self.channels[timer_idx];
        match reg_offset {
            0x000 => {
                ch.count = (val & 0xFFFF) as u16;
                ch.ee_cycle_remainder = 0;
            }
            0x010 => {
                let old_clks = ch.mode & mode_bits::CLKS_MASK;
                ch.write_mode(val);
                if (ch.mode & mode_bits::CLKS_MASK) != old_clks {
                    ch.ee_cycle_remainder = 0;
                }
            }
            0x020 => ch.comp = (val & 0xFFFF) as u16,
            0x030 if timer_idx < 2 => ch.hold = (val & 0xFFFF) as u16,
            _ => {}
        }
        self.reschedule_channel(timer_idx, scheduler);
    }

    /// Legacy relative-cycle step helper preserved for direct unit tests; prefers scheduler-driven
    /// [`Self::on_timer_event`] in live emulation.
    pub fn step_ee_cycles(&mut self, ee_cycles: u32, intc: &mut EeIntc) {
        for idx in 0..EE_TIMER_COUNT {
            let next_cycle = self.channels[idx]
                .last_sync_ee_cycle
                .saturating_add(u64::from(ee_cycles));
            self.channels[idx].sync_to(next_cycle, self.in_vblank, Self::timer_irq_flag(idx), intc);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ee_timer_compare_zret_and_edge_triggered_interrupt_via_scheduler() {
        let mut timers = EeTimers::new();
        let mut intc = EeIntc::new();
        let mut sched = Scheduler::new();

        // Configure Timer 0: COMP = 10, CLKS = 0 (BUSCLK = 2 EE cycles/tick), ZRET = 1, CUE = 1, CMPE = 1.
        timers.write32_at(0x1000_0020, 10, 0, &mut intc, &mut sched);
        timers.write32_at(
            0x1000_0010,
            mode_bits::ZRET | mode_bits::CUE | mode_bits::CMPE,
            0,
            &mut intc,
            &mut sched,
        );

        // Pure `&self` read at cycle 18 -> COUNT = 9, no interrupt yet.
        assert_eq!(timers.read32_at(0x1000_0000, 18), 9);
        assert_eq!(intc.read_stat() & IntcFlags::TIM0.bits(), 0);

        // Scheduler fires `EeTimer(0)` at exact cycle 20 -> COUNT resets to 0, EQUF=1, TIM0 IRQ raised.
        sched.advance(20);
        let ev = sched.pop_due_event().expect("EeTimer(0) due at cycle 20");
        assert_eq!(ev.trigger_cycle, 20);
        assert_eq!(ev.kind, HardwareEventKind::EeTimer(0));
        timers.on_timer_event(0, ev.trigger_cycle, &mut intc, &mut sched);
        assert_eq!(timers.read32_at(0x1000_0000, 20), 0);
        assert_ne!(timers.read32_at(0x1000_0010, 20) & mode_bits::EQUF, 0);
        assert_ne!(intc.read_stat() & IntcFlags::TIM0.bits(), 0);

        // Acknowledge INTC TIM0 bit, leaving EQUF=1: next compare match at cycle 40 must NOT re-trigger TIM0 IRQ.
        intc.write_stat(IntcFlags::TIM0.bits());
        sched.advance(20);
        assert!(sched.pop_due_event().is_none()); // Zero wasted scheduler events while EQUF=1!
        assert_eq!(timers.read32_at(0x1000_0000, 40), 0);
        assert_eq!(intc.read_stat() & IntcFlags::TIM0.bits(), 0);

        // Clear EQUF at cycle 40; next compare match at cycle 60 schedules & fires TIM0 IRQ again.
        timers.write32_at(
            0x1000_0010,
            mode_bits::ZRET | mode_bits::CUE | mode_bits::CMPE | mode_bits::EQUF,
            40,
            &mut intc,
            &mut sched,
        );
        assert_eq!(timers.read32_at(0x1000_0010, 40) & mode_bits::EQUF, 0);
        sched.advance(20);
        let ev2 = sched.pop_due_event().expect("EeTimer(0) due at cycle 60");
        assert_eq!(ev2.trigger_cycle, 60);
        timers.on_timer_event(0, ev2.trigger_cycle, &mut intc, &mut sched);
        assert_ne!(intc.read_stat() & IntcFlags::TIM0.bits(), 0);
    }

    #[test]
    fn ee_timer_overflow_interrupt_and_prescaler_256() {
        let mut timers = EeTimers::new();
        let mut intc = EeIntc::new();
        let mut sched = Scheduler::new();

        // Configure Timer 2 (0x1000_1000): COUNT = 0xFFFE, CLKS = 2 (BUSCLK/256 = 512 EE cycles/tick), CUE = 1, OVFE = 1.
        timers.write32_at(0x1000_1000, 0xFFFE, 0, &mut intc, &mut sched);
        timers.write32_at(
            0x1000_1010,
            2 | mode_bits::CUE | mode_bits::OVFE,
            0,
            &mut intc,
            &mut sched,
        );

        assert_eq!(timers.read32_at(0x1000_1000, 512), 0xFFFF);
        assert_eq!(intc.read_stat() & IntcFlags::TIM2.bits(), 0);

        // Advance to exact overflow cycle 1024.
        sched.advance(1024);
        while let Some(ev) = sched.pop_due_event() {
            if let HardwareEventKind::EeTimer(idx) = ev.kind {
                timers.on_timer_event(usize::from(idx), ev.trigger_cycle, &mut intc, &mut sched);
            }
        }
        assert_eq!(timers.read32_at(0x1000_1000, 1024), 0x0000);
        assert_ne!(timers.read32_at(0x1000_1010, 1024) & mode_bits::OVFF, 0);
        assert_ne!(intc.read_stat() & IntcFlags::TIM2.bits(), 0);
    }

    #[test]
    fn ee_timer_vblank_gate_modes_and_sbus_hold_latch() {
        let mut timers = EeTimers::new();
        let mut intc = EeIntc::new();
        let mut sched = Scheduler::new();

        // T0: BUSCLK, CUE=1, GATE=1, GATS=1 (VBlank), GATM=0 (count while NOT in VBlank).
        timers.write32_at(
            0x1000_0010,
            mode_bits::CUE | mode_bits::GATE | mode_bits::GATS,
            0,
            &mut intc,
            &mut sched,
        );
        // T1: BUSCLK, CUE=1, GATE=1, GATS=1 (VBlank), GATM=1 (reset on VBlankStart).
        timers.write32_at(
            0x1000_0810,
            mode_bits::CUE | mode_bits::GATE | mode_bits::GATS | (1 << 4),
            0,
            &mut intc,
            &mut sched,
        );
        // T2: BUSCLK, CUE=1, GATE=1, GATS=1 (VBlank), GATM=2 (reset on VBlankEnd), no HOLD reg.
        timers.write32_at(
            0x1000_1010,
            mode_bits::CUE | mode_bits::GATE | mode_bits::GATS | (2 << 4),
            0,
            &mut intc,
            &mut sched,
        );

        // At cycle 100 (active display): T0=50, T1=50, T2=50. SBUS IRQ latches T0_HOLD & T1_HOLD only!
        timers.on_sbus_irq(100);
        assert_eq!(timers.read32_at(0x1000_0030, 100), 50);
        assert_eq!(timers.read32_at(0x1000_0830, 100), 50);
        assert_eq!(timers.read32_at(0x1000_1030, 100), 0); // T2 has no HOLD register!

        // VBlankStart at cycle 100: T0 pauses at 50; T1 resets to 0; T2 keeps counting from 50.
        timers.on_vblank_start(100, &mut intc, &mut sched);
        assert_eq!(timers.read32_at(0x1000_0000, 140), 50); // Paused during VBlank!
        assert_eq!(timers.read32_at(0x1000_0800, 140), 20); // Counted 20 ticks after reset at 100!
        assert_eq!(timers.read32_at(0x1000_1000, 140), 70); // Continued counting!

        // VBlankEnd at cycle 140: T0 resumes from 50; T2 resets to 0!
        timers.on_vblank_end(140, &mut intc, &mut sched);
        assert_eq!(timers.read32_at(0x1000_0000, 160), 60); // 50 + 10
        assert_eq!(timers.read32_at(0x1000_0800, 160), 30); // 20 + 10
        assert_eq!(timers.read32_at(0x1000_1000, 160), 10); // 0 + 10 after VBlankEnd reset!
    }
}

//! Emotion Engine (MIPS R5900) Base ISA & COP0 Single-Step Interpreter.
//!
//! Primary source references:
//! - `ps2tek` (`https://psi-rockin.github.io/ps2tek/#eeinstructions` & `https://psi-rockin.github.io/ps2tek/#eecop0instructions`):
//!   * Opcode encoding tables (`Opcode`, `SPECIAL`, `REGIMM`, `COP0`, `BC0`, `TLB/Exception`).
//!   * 3-operand `MULT rd, rs, rt` and `MULTU rd, rs, rt` write the 32-bit sign-extended low product
//!     to `GPR[rd]` (if `rd != 0`) in addition to updating `LO0` and `HI0`.
//!   * `LQ` and `SQ` mask the lowest 4 bits of the effective virtual address (`addr & !0xF`).
//! - `ps2autotests` (`tests/cpu/ee/{alu,branch,branchdelay,lsu,muldiv}.cpp` & `.expected`):
//!   * Scalar ALU/shift/load/store operations write to the lower 64 bits (`bits 0..=63`) of `GPR[rd]`,
//!     preserving the upper 64 bits (`bits 64..=127`).
//!   * 32-bit ALU and shift instructions (`ADD`, `ADDU`, `SUB`, `SUBU`, `ADDI`, `ADDIU`, `LUI`,
//!     `SLL`, `SRL`, `SRA`, `SLLV`, `SRLV`, `SRAV`) sign-extend bit 31 of their result into bits `32..=63`.
//!   * `DIV` by zero sets `HI0 = sext32(rs)` and `LO0 = 1` (if `rs as i32 < 0`) or `-1` (if `rs as i32 >= 0`),
//!     and `DIV i32::MIN, -1` sets `HI0 = 0`, `LO0 = sext32(i32::MIN)` without trapping (`muldiv.expected`).
//!   * `DIVU` by zero sets `HI0 = sext32(rs)` and `LO0 = -1` (`0xFFFF_FFFF_FFFF_FFFF`, `muldiv.expected`).
//!   * `LWR` sign-extends bit 31 into bits `32..=63` only when `(addr & 3) == 0`; for `(addr & 3) != 0`
//!     it replaces only the low `(4 - (addr & 3))` bytes, preserving bits `24..=63` (`lsu.expected`).

use crate::bus::{Bus, UnimplementedDmaTransfer};
use crate::vu::{VuInterpreterRunner, VuMicroRunner};

use super::cop0::{cause_bits, cop0_reg, status_bits, Level1ExceptionCode};
use super::state::EeCpuState;
use super::syscall::{EeHleState, SyscallError, EE_HLE_IRQ_RETURN_RA, EE_HLE_THREAD_EXIT_RA};

/// Writable bit mask for `COP0.Perf.PCCR` (`0x800F_FBFE`: bits `0`, `10`, and `20..=30` are hardwired `0`).
///
/// Reference: `ps2autotests` (`local/ps2autotests/tests/cpu/ee_cop0/performance.cpp` & `performance.expected`).
pub const COP0_PCCR_WRITABLE_MASK: u32 = 0x800F_FBFE;

/// Result of executing a single instruction in HLE test-runner mode (`EeCpuState::step_hle`).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum HleStepResult {
    /// Instruction or HLE syscall completed normally; execution continues.
    Continue,
    /// Program exited cleanly via HLE `Exit` (`0x04`), `ExitThread` (`0x23`), or `ExitDeleteThread` (`0x24`).
    Exited(i32),
    /// Program executed an unimplemented syscall (`$v1` syscall number).
    UnimplementedSyscall {
        /// Faulting `SYSCALL` instruction address.
        pc: u32,
        /// Signed syscall number from `$v1`.
        syscall: i16,
    },
    /// Program fetched an instruction from an unimplemented ISA extension (`MMI`, `COP1`, or `COP2`).
    UnimplementedInstruction {
        /// Address of the unimplemented instruction.
        pc: u32,
        /// Raw 32-bit instruction word.
        instr: u32,
        /// Subsystem category (`"MMI (Task 4)"`, `"COP1 / FPU (Task 4)"`, or `"COP2 / VU0 Macro (Task 4)"`).
        category: &'static str,
    },
    /// Program started a DMA transfer on an unimplemented peripheral channel (`0..=7`).
    UnimplementedDmaTransfer(UnimplementedDmaTransfer),
}

/// Control-flow outcome of a single R5900 instruction execution.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(super) enum StepOutcome {
    /// Normal sequential instruction (`PC = NPC`, `NPC = NPC + 4`, `in_delay_slot = false`).
    Normal,
    /// Unconditional jump or taken conditional branch (`PC = NPC`, `NPC = target`, `in_delay_slot = true`).
    BranchTaken(u32),
    /// Taken non-likely COP1 branch (`BC1F` / `BC1T`): chains through delay-slot branches
    /// (`PC = instr_pc + 4`, `NPC = target`, `in_delay_slot = true`).
    ///
    /// Reference: `ps2autotests` (`local/ps2autotests/tests/cpu/ee_fpu/branchdelay.cpp` & `branchdelay.expected` line 2).
    /// TODO(verify): Confirm whether real hardware reaches `target4` due to non-likely `BC1F`/`BC1T`
    /// delay-slot chaining or a 2-instruction `C.<cond>.S -> BC1` condition-bit pipeline hazard.
    Cop1BranchTaken(u32),
    /// Non-taken normal conditional branch (`PC = NPC`, `NPC = NPC + 4`, `in_delay_slot = true`).
    BranchNotTaken,
    /// Non-taken Branch Likely (`PC = NPC + 4`, `NPC = NPC + 8`, `in_delay_slot = false`, nullifying the delay slot).
    BranchLikelyNullified,
    /// Exception raised or `ERET` executed (`PC`, `NPC`, and `in_delay_slot` already updated).
    ExceptionOrEret,
}

impl EeCpuState {
    /// Commit the control-flow transition produced by `execute_instruction`.
    #[inline(always)]
    fn commit_outcome(
        &mut self,
        outcome: StepOutcome,
        instr_pc: u32,
        default_after: u32,
        was_in_delay_slot: bool,
    ) {
        match outcome {
            StepOutcome::Normal => {
                self.pc = default_after;
                self.next_pc = default_after.wrapping_add(4);
                self.in_delay_slot = false;
            }
            StepOutcome::BranchTaken(target) => {
                if was_in_delay_slot {
                    // Branch inside a branch delay slot (`ps2autotests` `tests/cpu/ee/branchdelay.cpp` `test_beq`
                    // and `tests/cpu/ee_fpu/branchdelay.cpp` `test_bc1tl`):
                    // overwrites the pending branch target and jumps to `target` immediately after this delay slot.
                    self.pc = target;
                    self.next_pc = target.wrapping_add(4);
                    self.in_delay_slot = false;
                } else {
                    self.pc = default_after;
                    self.next_pc = target;
                    self.in_delay_slot = true;
                }
            }
            StepOutcome::Cop1BranchTaken(target) => {
                self.pc = instr_pc.wrapping_add(4);
                self.next_pc = target;
                self.in_delay_slot = true;
            }
            StepOutcome::BranchNotTaken => {
                self.pc = default_after;
                self.next_pc = default_after.wrapping_add(4);
                self.in_delay_slot = true;
            }
            StepOutcome::BranchLikelyNullified => {
                // Skip the delay-slot instruction at `default_after` (`ps2autotests` `tests/cpu/ee/branch.expected`).
                let skipped = default_after.wrapping_add(4);
                self.pc = skipped;
                self.next_pc = skipped.wrapping_add(4);
                self.in_delay_slot = false;
            }
            StepOutcome::ExceptionOrEret => {
                // `self.pc`, `self.next_pc`, and `self.in_delay_slot` were set by `raise_level1_exception` or `execute_eret`.
            }
        }
    }

    /// Convert a nominal `294.912 MHz` guest cycle budget into the exact EE instruction budget
    /// needed to reach (without prematurely stopping short of) `nom_budget` under `(b2)` fractional
    /// carry-remainder scaling (`100%` is an exact identity).
    ///
    /// Always returns `>= 1` when `nom_budget >= 1`, guaranteeing zero-hang forward progress at
    /// `50%` underclock (`1` instruction = `2` nominal cycles) and `300%` overclock (`3` insns =
    /// `1` nominal cycle).
    #[inline(always)]
    pub const fn nominal_to_insn_budget(&self, nom_budget: u32) -> u32 {
        if nom_budget == 0 {
            return 0;
        }
        let rate = self.ee_cycle_rate_pct;
        if rate == 100 {
            return nom_budget;
        }
        let target = (nom_budget as u64) * (rate as u64);
        let rem = self.ee_cycle_rem as u64;
        if target <= rem {
            1
        } else {
            let insns = (target - rem).div_ceil(100);
            if insns == 0 {
                1
            } else if insns > i32::MAX as u64 {
                i32::MAX as u32
            } else {
                insns as u32
            }
        }
    }

    /// Largest number of EE instructions `I` whose carry-remainder nominal cost is strictly
    /// `<= max_nom` (used by idle-poll fast-forward to guarantee zero scheduled events fire
    /// during the skip).
    #[inline(always)]
    pub const fn max_insns_within_nominal(&self, max_nom: u32) -> u32 {
        if max_nom == 0 {
            return 0;
        }
        let rate = self.ee_cycle_rate_pct;
        if rate == 100 {
            return max_nom;
        }
        let rate_u64 = rate as u64;
        let rem = self.ee_cycle_rem as u64;
        // Solve `(100 * I + rem) / rate <= max_nom` <=> `100 * I <= max_nom * rate + (rate - 1) - rem`.
        let numer = (max_nom as u64) * rate_u64 + (rate_u64 - 1) - rem;
        let insns = numer / 100;
        if insns > u32::MAX as u64 {
            u32::MAX
        } else {
            insns as u32
        }
    }

    /// Account `insns` executed EE instructions into `instructions_executed` and convert them via
    /// the exact `(b2)` fractional carry-remainder accumulator into nominal `294.912 MHz` guest
    /// cycles (`100%` is an exact identity with zero division).
    #[inline(always)]
    pub fn consume_ee_instructions(&mut self, insns: u32) -> u32 {
        self.instructions_executed = self.instructions_executed.saturating_add(u64::from(insns));
        let rate = self.ee_cycle_rate_pct;
        if rate == 100 {
            return insns;
        }
        let rate_u64 = u64::from(rate);
        let num = u64::from(insns) * 100 + u64::from(self.ee_cycle_rem);
        let nom = (num / rate_u64) as u32;
        self.ee_cycle_rem = (num % rate_u64) as u32;
        debug_assert!(self.ee_cycle_rem < u32::from(rate));
        nom
    }

    /// Flush any accumulated cycles in the active [`Self::run_batch`] / [`Self::run_batch_hle`]
    /// into `COP0.Count` and [`Bus::step_timers`] and request a batch break after this instruction.
    #[inline(always)]
    pub fn flush_batch_before_io(&mut self, bus: &mut Bus) {
        let mut interp = VuInterpreterRunner;
        self.flush_batch_before_io_with_vu(bus, &mut interp);
    }

    /// Monomorphized variant of [`Self::flush_batch_before_io`] forwarding VU execution to `vu_runner`.
    #[inline(always)]
    pub fn flush_batch_before_io_with_vu<R: VuMicroRunner>(
        &mut self,
        bus: &mut Bus,
        vu_runner: &mut R,
    ) {
        if self.batch_start_countdown > 0 {
            let elapsed_insns = (self.batch_start_countdown - self.cycle_countdown).max(0) as u32;
            if elapsed_insns > 0 {
                let nom = self.consume_ee_instructions(elapsed_insns);
                self.batch_insns_executed = self.batch_insns_executed.saturating_add(elapsed_insns);
                if nom > 0 {
                    self.advance_cop0_count(nom);
                    bus.step_timers_with_vu(nom, vu_runner);
                    self.batch_nominal_cycles = self.batch_nominal_cycles.saturating_add(nom);
                }
                self.batch_start_countdown = self.cycle_countdown;
            }
            self.batch_break = true;
        }
    }

    /// Fast-path flush helper for EE loads and stores: skips flush on ordinary RAM/Scratchpad
    /// addresses and flushes before any MMIO, VU memory, IOP RAM, or unmapped access.
    #[inline(always)]
    pub fn flush_batch_if_io(&mut self, vaddr: u32, bus: &mut Bus) {
        let mut interp = VuInterpreterRunner;
        self.flush_batch_if_io_with_vu(vaddr, bus, &mut interp);
    }

    /// Monomorphized variant of [`Self::flush_batch_if_io`] forwarding VU execution to `vu_runner`.
    #[inline(always)]
    pub fn flush_batch_if_io_with_vu<R: VuMicroRunner>(
        &mut self,
        vaddr: u32,
        bus: &mut Bus,
        vu_runner: &mut R,
    ) {
        if self.batch_start_countdown > 0 && bus.is_ee_io_vaddr(vaddr) {
            self.flush_batch_before_io_with_vu(bus, vu_runner);
        }
    }

    /// Compute the maximum cycle budget for a single event-driven EE downcounting batch.
    ///
    /// Note: Does NOT clamp to `1` solely because `bus.vu1.running` is set (EE already flushes
    /// before any `COP2`, `0x1100_xxxx` VU memory, or `VIF`/`GIF`/`DMAC` MMIO access, allowing
    /// both `EE` and `VU1` JITs to execute full batches concurrently with `Scheduler` events).
    #[inline]
    pub fn compute_batch_budget(&self, bus: &Bus, max_cycles: u32) -> u32 {
        if max_cycles <= 1 || bus.vu0.running {
            return max_cycles.min(1);
        }
        let sched_delta = bus
            .scheduler
            .next_event_cycle
            .saturating_sub(bus.scheduler.current_ee_cycle);
        let mut budget = if sched_delta == 0 {
            1
        } else {
            sched_delta.min(u64::from(max_cycles)) as u32
        };

        // Clamp to `COP0.Compare - COP0.Count` when `INT5` is deliverable so timer interrupts
        // fire on the exact EE cycle (`ps2tek` `#eecop0`).
        let status = self.cop0_regs[cop0_reg::STATUS];
        let timer_deliverable = (status
            & (status_bits::IE | status_bits::EIE | status_bits::IM_TIMER))
            == (status_bits::IE | status_bits::EIE | status_bits::IM_TIMER)
            && (status & (status_bits::EXL | status_bits::ERL)) == 0;
        if timer_deliverable {
            let diff =
                self.cop0_regs[cop0_reg::COMPARE].wrapping_sub(self.cop0_regs[cop0_reg::COUNT]);
            if diff > 0 && diff < budget {
                budget = diff;
            }
        }
        budget.max(1)
    }

    /// Initialize batch countdown and flush tracking before entering a JIT or interpreter sub-batch.
    ///
    /// `insn_budget` is expressed in EE instructions (`nominal_to_insn_budget(nom_budget)`).
    #[inline(always)]
    pub fn begin_batch_window(&mut self, insn_budget: u32) {
        self.cycle_countdown = insn_budget as i32;
        self.batch_start_countdown = self.cycle_countdown;
        self.batch_nominal_cycles = 0;
        self.batch_insns_executed = 0;
        self.batch_extra_cycles = 0;
        self.batch_break = false;
    }

    /// Flush remaining elapsed EE instructions at the end of a sub-batch and return total nominal
    /// `294.912 MHz` EE cycles advanced (including any mid-batch proportional VU0 interlock stalls).
    #[inline(always)]
    pub fn finish_batch_window(&mut self, bus: &mut Bus) -> u32 {
        let mut interp = VuInterpreterRunner;
        self.finish_batch_window_with_vu(bus, &mut interp)
    }

    /// Monomorphized variant of [`Self::finish_batch_window`] forwarding VU execution to `vu_runner`.
    #[inline(always)]
    pub fn finish_batch_window_with_vu<R: VuMicroRunner>(
        &mut self,
        bus: &mut Bus,
        vu_runner: &mut R,
    ) -> u32 {
        let rem_insns = (self.batch_start_countdown - self.cycle_countdown).max(0) as u32;
        self.batch_start_countdown = 0;
        if rem_insns > 0 {
            let nom = self.consume_ee_instructions(rem_insns);
            self.batch_insns_executed = self.batch_insns_executed.saturating_add(rem_insns);
            if nom > 0 {
                self.advance_cop0_count(nom);
                bus.step_timers_with_vu(nom, vu_runner);
                self.batch_nominal_cycles = self.batch_nominal_cycles.saturating_add(nom);
            }
        }
        let total = self
            .batch_nominal_cycles
            .saturating_add(self.batch_extra_cycles);
        self.batch_nominal_cycles = 0;
        self.batch_extra_cycles = 0;
        total
    }

    /// Signal that the active batch loop must break and re-check interrupts/scheduler boundaries.
    #[inline(always)]
    pub fn request_batch_break(&mut self) {
        self.batch_break = true;
    }

    /// Return `true` if a batch break was requested during the current sub-batch.
    #[inline(always)]
    pub const fn batch_break_requested(&self) -> bool {
        self.batch_break
    }

    /// Execute a single decoded instruction on behalf of `ps2-jit` using the reference VU interpreter.
    #[inline]
    pub fn execute_instruction_for_jit(
        &mut self,
        instr: u32,
        instr_pc: u32,
        default_after: u32,
        was_in_delay_slot: bool,
        bus: &mut Bus,
    ) -> bool {
        let mut interp = VuInterpreterRunner;
        self.execute_instruction_for_jit_with_vu(
            instr,
            instr_pc,
            default_after,
            was_in_delay_slot,
            bus,
            &mut interp,
        )
    }

    /// Execute a single decoded instruction on behalf of `ps2-jit` (used by fallback stubs for
    /// `MMI`, `COP0`, `COP1`, `COP2`, `CACHE`, unaligned LSU, traps, and exceptions), forwarding
    /// any mid-instruction VU flushes or `VU0` interlocks to `vu_runner`.
    #[inline]
    pub fn execute_instruction_for_jit_with_vu<R: VuMicroRunner>(
        &mut self,
        instr: u32,
        instr_pc: u32,
        default_after: u32,
        was_in_delay_slot: bool,
        bus: &mut Bus,
        vu_runner: &mut R,
    ) -> bool {
        self.pc = instr_pc;
        self.next_pc = default_after;
        self.in_delay_slot = was_in_delay_slot;
        let outcome =
            self.execute_instruction_with_vu(instr, instr_pc, was_in_delay_slot, bus, vu_runner);
        if bus.pending_ee_mmio_error.is_some()
            || bus.dmac.unimplemented_transfer.is_some()
            || bus.pending_fast_boot_error.is_some()
        {
            self.last_error_pc = instr_pc;
            self.batch_break = true;
        }
        if matches!(outcome, StepOutcome::ExceptionOrEret) {
            self.batch_break = true;
        }
        self.commit_outcome(outcome, instr_pc, default_after, was_in_delay_slot);
        self.batch_break || !matches!(outcome, StepOutcome::Normal)
    }

    /// Execute a single R5900 instruction at `self.pc`, advancing `COP0.Count` and EE hardware
    /// timers by 1 EE cycle.
    pub fn step(&mut self, bus: &mut Bus) {
        // 1. Check for pending, deliverable hardware interrupts (`INT0`, `INT1`, `INT5`).
        if self.check_and_service_interrupts(bus) {
            self.advance_cop0_count(1);
            bus.step_timers(1);
            self.cycle_countdown -= 1;
            return;
        }

        // 2. Instruction fetch alignment check (`PC` must be 4-byte aligned, `ps2tek` `#eecop0`).
        let instr_pc = self.pc;
        if (instr_pc & 3) != 0 {
            self.raise_address_error(instr_pc, false);
            self.advance_cop0_count(1);
            bus.step_timers(1);
            self.cycle_countdown -= 1;
            return;
        }

        let default_after = self.next_pc;
        let was_in_delay_slot = self.in_delay_slot;
        let instr = bus.read32(instr_pc);

        // 3. Decode and execute instruction while `self.pc == instr_pc` and `self.in_delay_slot == was_in_delay_slot`
        //    so any synchronous exception records the exact faulting `EPC` and `Cause.BD`.
        let outcome = self.execute_instruction(instr, instr_pc, was_in_delay_slot, bus);

        // 4. Commit control-flow state transition.
        self.commit_outcome(outcome, instr_pc, default_after, was_in_delay_slot);

        // 5. Advance COP0 `Count` and EE hardware timers by scaled nominal cycles (`1` at 100%).
        let nom = self.consume_ee_instructions(1);
        if nom > 0 {
            self.advance_cop0_count(nom);
            bus.step_timers(nom);
        }
        self.cycle_countdown -= 1;
    }

    /// Execute up to `max_cycles` EE cycles using event-driven `cycle_countdown` batching,
    /// flushing into `COP0.Count` and [`Bus::step_timers`] at scheduler boundaries and on any
    /// MMIO, COP0, COP2, or exception event, and immediately re-checking pending interrupts.
    ///
    /// Stops early on coupled-BIOS boundary signals (`iop_timeslice_due`, `sif_wakeup_iop`,
    /// `vblank_count` change, or bus diagnostic errors). Returns the exact number of EE cycles
    /// advanced.
    pub fn run_batch(&mut self, bus: &mut Bus, max_cycles: u32) -> u32 {
        if max_cycles == 0 {
            return 0;
        }
        let start_vblank_count = bus.gs.vblank_count;
        let mut total_ran = 0u32;

        while total_ran < max_cycles {
            // Re-check pending interrupts immediately on entry and after every batch flush.
            if self.check_and_service_interrupts(bus) {
                self.advance_cop0_count(1);
                bus.step_timers(1);
                self.cycle_countdown = self.cycle_countdown.saturating_sub(1);
                total_ran = total_ran.saturating_add(1);
                if bus.iop_timeslice_due
                    || bus.sif_wakeup_iop
                    || bus.pending_ee_mmio_error.is_some()
                    || bus.dmac.unimplemented_transfer.is_some()
                    || bus.pending_fast_boot_error.is_some()
                    || bus.gs.vblank_count != start_vblank_count
                {
                    break;
                }
                continue;
            }

            let remaining = max_cycles - total_ran;
            let nom_budget = self.compute_batch_budget(bus, remaining);
            let insn_budget = self.nominal_to_insn_budget(nom_budget);
            self.begin_batch_window(insn_budget);

            while self.cycle_countdown > 0 && !self.batch_break {
                let instr_pc = self.pc;
                if (instr_pc & 3) != 0 {
                    self.flush_batch_before_io(bus);
                    self.raise_address_error(instr_pc, false);
                    self.cycle_countdown -= 1;
                    break;
                }

                let default_after = self.next_pc;
                let was_in_delay_slot = self.in_delay_slot;
                let instr = bus.read32(instr_pc);
                let outcome = self.execute_instruction(instr, instr_pc, was_in_delay_slot, bus);
                if bus.pending_ee_mmio_error.is_some()
                    || bus.dmac.unimplemented_transfer.is_some()
                    || bus.pending_fast_boot_error.is_some()
                {
                    self.last_error_pc = instr_pc;
                    self.batch_break = true;
                }
                if matches!(outcome, StepOutcome::ExceptionOrEret) {
                    self.batch_break = true;
                }
                self.commit_outcome(outcome, instr_pc, default_after, was_in_delay_slot);
                self.cycle_countdown -= 1;
            }

            let sub_ran = self.finish_batch_window(bus);
            total_ran = total_ran.saturating_add(sub_ran);

            if bus.iop_timeslice_due
                || bus.sif_wakeup_iop
                || bus.pending_ee_mmio_error.is_some()
                || bus.dmac.unimplemented_transfer.is_some()
                || bus.pending_fast_boot_error.is_some()
                || bus.gs.vblank_count != start_vblank_count
            {
                break;
            }
        }

        total_ran
    }

    /// Execute up to `max_cycles` EE cycles in HLE kernel mode using event-driven `cycle_countdown`
    /// batching, preserving exact sentinel return, HLE INTC/DMAC IRQ dispatch, `SYSCALL`
    /// interception, and idle-thread fast-forward semantics.
    pub fn run_batch_hle(
        &mut self,
        bus: &mut Bus,
        hle: &mut EeHleState,
        max_cycles: u32,
    ) -> (u32, HleStepResult) {
        let mut total_ran = 0u32;

        while total_ran < max_cycles {
            if hle.exited {
                return (total_ran, HleStepResult::Exited(hle.exit_code));
            }

            if hle.check_sentinel_return(self) {
                total_ran = total_ran.saturating_add(1);
                if hle.exited {
                    return (total_ran, HleStepResult::Exited(hle.exit_code));
                }
                continue;
            }

            if hle.try_dispatch_hle_irq(self, bus) {
                total_ran = total_ran.saturating_add(1);
                continue;
            }

            if hle.is_idle() {
                let delta = bus
                    .scheduler
                    .next_event_cycle
                    .saturating_sub(bus.scheduler.current_ee_cycle)
                    .clamp(1, 10_000_000);
                self.advance_cop0_count(delta as u32);
                bus.step_timers(delta as u32);
                let _ = hle.try_dispatch_hle_irq(self, bus);
                total_ran = total_ran.saturating_add(1);
                continue;
            }

            if self.check_and_service_interrupts(bus) {
                self.advance_cop0_count(1);
                bus.step_timers(1);
                self.cycle_countdown = self.cycle_countdown.saturating_sub(1);
                total_ran = total_ran.saturating_add(1);
                continue;
            }

            let first_pc = self.pc;
            if (first_pc & 3) != 0 {
                self.raise_address_error(first_pc, false);
                self.advance_cop0_count(1);
                bus.step_timers(1);
                self.cycle_countdown = self.cycle_countdown.saturating_sub(1);
                total_ran = total_ran.saturating_add(1);
                continue;
            }

            let first_instr = bus.read32(first_pc);
            if (first_instr >> 26) == 0 && (first_instr & 0x3F) == 0x0C {
                let default_after = self.next_pc;
                match hle.handle_syscall(self, bus, default_after) {
                    Ok(Some(redirect_pc)) => {
                        self.pc = redirect_pc;
                        self.next_pc = redirect_pc.wrapping_add(4);
                        self.in_delay_slot = false;
                    }
                    Ok(None) => {
                        self.pc = default_after;
                        self.next_pc = default_after.wrapping_add(4);
                        self.in_delay_slot = false;
                    }
                    Err(SyscallError::Unimplemented(syscall)) => {
                        return (
                            total_ran.saturating_add(1),
                            HleStepResult::UnimplementedSyscall {
                                pc: first_pc,
                                syscall,
                            },
                        );
                    }
                }
                self.advance_cop0_count(1);
                bus.step_timers(1);
                self.cycle_countdown = self.cycle_countdown.saturating_sub(1);
                total_ran = total_ran.saturating_add(1);
                if hle.exited {
                    return (total_ran, HleStepResult::Exited(hle.exit_code));
                }
                continue;
            }

            let remaining = max_cycles - total_ran;
            let insn_budget = if self.in_delay_slot {
                // Clamp to 1 EE instruction when entering inside a delay slot so any pending HLE
                // IRQ is checked immediately after the delay-slot instruction completes.
                1
            } else {
                let nom_budget = self.compute_batch_budget(bus, remaining);
                self.nominal_to_insn_budget(nom_budget)
            };
            self.begin_batch_window(insn_budget);

            while self.cycle_countdown > 0 && !self.batch_break {
                let instr_pc = self.pc;
                if instr_pc == EE_HLE_THREAD_EXIT_RA
                    || (instr_pc == EE_HLE_IRQ_RETURN_RA && hle.in_irq())
                {
                    break;
                }
                if (instr_pc & 3) != 0 {
                    self.flush_batch_before_io(bus);
                    self.raise_address_error(instr_pc, false);
                    self.cycle_countdown -= 1;
                    break;
                }

                let instr = bus.read32(instr_pc);
                if (instr >> 26) == 0 && (instr & 0x3F) == 0x0C {
                    // Break before `SYSCALL` so prior cycles flush and IRQs are checked first.
                    break;
                }

                let default_after = self.next_pc;
                let was_in_delay_slot = self.in_delay_slot;
                let outcome = self.execute_instruction(instr, instr_pc, was_in_delay_slot, bus);
                if bus.dmac.unimplemented_transfer.is_some()
                    || matches!(outcome, StepOutcome::ExceptionOrEret)
                {
                    self.batch_break = true;
                }
                self.commit_outcome(outcome, instr_pc, default_after, was_in_delay_slot);
                self.cycle_countdown -= 1;
            }

            let sub_ran = self.finish_batch_window(bus);
            total_ran = total_ran.saturating_add(sub_ran);

            if let Some(info) = bus.dmac.unimplemented_transfer.take() {
                return (total_ran, HleStepResult::UnimplementedDmaTransfer(info));
            }
        }

        (total_ran, HleStepResult::Continue)
    }

    /// Execute a single R5900 instruction at `self.pc` with HLE kernel syscall interception,
    /// HLE INTC/DMAC handler dispatch, and idle-thread scheduler fast-forward for `ps2-autotest`.
    pub fn step_hle(&mut self, bus: &mut Bus, hle: &mut EeHleState) -> HleStepResult {
        if hle.exited {
            return HleStepResult::Exited(hle.exit_code);
        }

        // Complete returning HLE interrupt handlers or thread exit trampolines before fetching.
        if hle.check_sentinel_return(self) {
            if hle.exited {
                return HleStepResult::Exited(hle.exit_code);
            }
            return HleStepResult::Continue;
        }

        // Dispatch pending hardware DMAC/INTC interrupts registered via HLE syscalls (`0x10`/`0x12`).
        if hle.try_dispatch_hle_irq(self, bus) {
            return HleStepResult::Continue;
        }

        // When all EE user threads are waiting (`WaitSema`/`SleepThread`), fast-forward the
        // hardware scheduler directly to the next scheduled event (e.g., `VBlankStart` or `DmacTick`).
        if hle.is_idle() {
            let delta = bus
                .scheduler
                .next_event_cycle
                .saturating_sub(bus.scheduler.current_ee_cycle)
                .clamp(1, 10_000_000);
            self.advance_cop0_count(delta as u32);
            bus.step_timers(delta as u32);
            let _ = hle.try_dispatch_hle_irq(self, bus);
            return HleStepResult::Continue;
        }

        if self.check_and_service_interrupts(bus) {
            self.advance_cop0_count(1);
            bus.step_timers(1);
            self.cycle_countdown -= 1;
            return HleStepResult::Continue;
        }

        let instr_pc = self.pc;
        if (instr_pc & 3) != 0 {
            self.raise_address_error(instr_pc, false);
            self.advance_cop0_count(1);
            bus.step_timers(1);
            self.cycle_countdown -= 1;
            return HleStepResult::Continue;
        }

        let default_after = self.next_pc;
        let instr = bus.read32(instr_pc);
        let opcode = instr >> 26;
        let funct = instr & 0x3F;

        // Intercept `SYSCALL` (`opcode == 0x00, funct == 0x0C`) in HLE runner mode.
        if opcode == 0x00 && funct == 0x0C {
            match hle.handle_syscall(self, bus, default_after) {
                Ok(Some(redirect_pc)) => {
                    self.pc = redirect_pc;
                    self.next_pc = redirect_pc.wrapping_add(4);
                    self.in_delay_slot = false;
                }
                Ok(None) => {
                    self.pc = default_after;
                    self.next_pc = default_after.wrapping_add(4);
                    self.in_delay_slot = false;
                }
                Err(SyscallError::Unimplemented(syscall)) => {
                    return HleStepResult::UnimplementedSyscall {
                        pc: instr_pc,
                        syscall,
                    };
                }
            }
            self.advance_cop0_count(1);
            bus.step_timers(1);
            self.cycle_countdown -= 1;
            if hle.exited {
                return HleStepResult::Exited(hle.exit_code);
            }
            return HleStepResult::Continue;
        }

        self.step(bus);
        if let Some(info) = bus.dmac.unimplemented_transfer.take() {
            return HleStepResult::UnimplementedDmaTransfer(info);
        }
        HleStepResult::Continue
    }

    /// Decode and execute `instr` fetched from `instr_pc` using the reference VU interpreter.
    #[inline]
    fn execute_instruction(
        &mut self,
        instr: u32,
        instr_pc: u32,
        was_in_delay_slot: bool,
        bus: &mut Bus,
    ) -> StepOutcome {
        let mut interp = VuInterpreterRunner;
        self.execute_instruction_with_vu(instr, instr_pc, was_in_delay_slot, bus, &mut interp)
    }

    /// Decode and execute `instr` fetched from `instr_pc` using a monomorphized [`VuMicroRunner`].
    fn execute_instruction_with_vu<R: VuMicroRunner>(
        &mut self,
        instr: u32,
        instr_pc: u32,
        was_in_delay_slot: bool,
        bus: &mut Bus,
        vu_runner: &mut R,
    ) -> StepOutcome {
        if bus.armed_guest_entry_pc() == Some(instr_pc) {
            bus.note_ee_exec_pc(instr_pc);
        }
        let opcode = instr >> 26;
        let rs = ((instr >> 21) & 0x1F) as usize;
        let rt = ((instr >> 16) & 0x1F) as usize;
        let rd = ((instr >> 11) & 0x1F) as usize;
        let shamt = (instr >> 6) & 0x1F;
        let funct = instr & 0x3F;
        let imm16 = (instr & 0xFFFF) as u16;
        let simm16 = (imm16 as i16) as i32;
        let simm64 = i64::from(simm16);

        match opcode {
            // SPECIAL (0x00)
            0x00 => self.execute_special(instr, instr_pc, rs, rt, rd, shamt, funct, bus),

            // REGIMM (0x01)
            0x01 => self.execute_regimm(instr_pc, rs, rt, simm16),

            // J (0x02)
            0x02 => {
                let target =
                    (instr_pc.wrapping_add(4) & 0xF000_0000) | ((instr & 0x03FF_FFFF) << 2);
                StepOutcome::BranchTaken(target)
            }

            // JAL (0x03)
            0x03 => {
                let target =
                    (instr_pc.wrapping_add(4) & 0xF000_0000) | ((instr & 0x03FF_FFFF) << 2);
                let link = instr_pc.wrapping_add(8) as i32;
                self.set_gpr_sext32(31, link);
                StepOutcome::BranchTaken(target)
            }

            // BEQ (0x04)
            0x04 => {
                if self.gpr_u64(rs) == self.gpr_u64(rt) {
                    StepOutcome::BranchTaken(branch_target(instr_pc, simm16))
                } else {
                    StepOutcome::BranchNotTaken
                }
            }

            // BNE (0x05)
            0x05 => {
                if self.gpr_u64(rs) != self.gpr_u64(rt) {
                    StepOutcome::BranchTaken(branch_target(instr_pc, simm16))
                } else {
                    StepOutcome::BranchNotTaken
                }
            }

            // BLEZ (0x06)
            0x06 => {
                if self.gpr_i64(rs) <= 0 {
                    StepOutcome::BranchTaken(branch_target(instr_pc, simm16))
                } else {
                    StepOutcome::BranchNotTaken
                }
            }

            // BGTZ (0x07)
            0x07 => {
                if self.gpr_i64(rs) > 0 {
                    StepOutcome::BranchTaken(branch_target(instr_pc, simm16))
                } else {
                    StepOutcome::BranchNotTaken
                }
            }

            // ADDI (0x08)
            0x08 => match self.gpr_i32(rs).checked_add(simm16) {
                Some(res) => {
                    self.set_gpr_sext32(rt, res);
                    StepOutcome::Normal
                }
                None => {
                    self.raise_level1_exception(Level1ExceptionCode::Overflow, false);
                    StepOutcome::ExceptionOrEret
                }
            },

            // ADDIU (0x09)
            0x09 => {
                let res = self.gpr_i32(rs).wrapping_add(simm16);
                self.set_gpr_sext32(rt, res);
                StepOutcome::Normal
            }

            // SLTI (0x0A)
            0x0A => {
                let cond = u64::from(self.gpr_i64(rs) < simm64);
                self.set_gpr_u64(rt, cond);
                StepOutcome::Normal
            }

            // SLTIU (0x0B)
            0x0B => {
                let cond = u64::from(self.gpr_u64(rs) < (simm64 as u64));
                self.set_gpr_u64(rt, cond);
                StepOutcome::Normal
            }

            // ANDI (0x0C)
            0x0C => {
                let res = self.gpr_u64(rs) & u64::from(imm16);
                self.set_gpr_u64(rt, res);
                StepOutcome::Normal
            }

            // ORI (0x0D)
            0x0D => {
                let res = self.gpr_u64(rs) | u64::from(imm16);
                self.set_gpr_u64(rt, res);
                StepOutcome::Normal
            }

            // XORI (0x0E)
            0x0E => {
                let res = self.gpr_u64(rs) ^ u64::from(imm16);
                self.set_gpr_u64(rt, res);
                StepOutcome::Normal
            }

            // LUI (0x0F)
            0x0F => {
                let res = (u32::from(imm16) << 16) as i32;
                self.set_gpr_sext32(rt, res);
                StepOutcome::Normal
            }

            // COP0 (0x10)
            0x10 => self
                .execute_cop0_with_vu(instr, instr_pc, rs, rt, rd, funct, simm16, bus, vu_runner),

            // COP1 (0x11)
            0x11 => self.execute_cop1(instr, instr_pc, simm16),

            // COP2 (0x12)
            0x12 => self.execute_cop2_with_vu(instr, instr_pc, simm16, bus, vu_runner),

            // BEQL (0x14)
            0x14 => {
                if self.gpr_u64(rs) == self.gpr_u64(rt) {
                    StepOutcome::BranchTaken(branch_target(instr_pc, simm16))
                } else {
                    StepOutcome::BranchLikelyNullified
                }
            }

            // BNEL (0x15)
            0x15 => {
                if self.gpr_u64(rs) != self.gpr_u64(rt) {
                    StepOutcome::BranchTaken(branch_target(instr_pc, simm16))
                } else {
                    StepOutcome::BranchLikelyNullified
                }
            }

            // BLEZL (0x16)
            0x16 => {
                if self.gpr_i64(rs) <= 0 {
                    StepOutcome::BranchTaken(branch_target(instr_pc, simm16))
                } else {
                    StepOutcome::BranchLikelyNullified
                }
            }

            // BGTZL (0x17)
            0x17 => {
                if self.gpr_i64(rs) > 0 {
                    StepOutcome::BranchTaken(branch_target(instr_pc, simm16))
                } else {
                    StepOutcome::BranchLikelyNullified
                }
            }

            // DADDI (0x18)
            0x18 => match self.gpr_i64(rs).checked_add(simm64) {
                Some(res) => {
                    self.set_gpr_u64(rt, res as u64);
                    StepOutcome::Normal
                }
                None => {
                    self.raise_level1_exception(Level1ExceptionCode::Overflow, false);
                    StepOutcome::ExceptionOrEret
                }
            },

            // DADDIU (0x19)
            0x19 => {
                let res = self.gpr_u64(rs).wrapping_add(simm64 as u64);
                self.set_gpr_u64(rt, res);
                StepOutcome::Normal
            }

            // LDL (0x1A)
            0x1A => {
                // Reference: `ps2autotests` (`tests/cpu/ee/lsu.expected` lines 29..42).
                let vaddr = self.gpr_u32(rs).wrapping_add(simm16 as u32);
                let aligned = vaddr & !7;
                self.flush_batch_if_io_with_vu(aligned, bus, vu_runner);
                let mem_d = bus.read64(aligned);
                let shift = (7 - (vaddr & 7)) * 8;
                let mask = if shift == 0 { 0 } else { (1u64 << shift) - 1 };
                let merged = (self.gpr_u64(rt) & mask) | (mem_d << shift);
                self.set_gpr_u64(rt, merged);
                StepOutcome::Normal
            }

            // LDR (0x1B)
            0x1B => {
                // Reference: `ps2autotests` (`tests/cpu/ee/lsu.expected` lines 29..42).
                let vaddr = self.gpr_u32(rs).wrapping_add(simm16 as u32);
                let aligned = vaddr & !7;
                self.flush_batch_if_io_with_vu(aligned, bus, vu_runner);
                let mem_d = bus.read64(aligned);
                let shift = (vaddr & 7) * 8;
                let mask = if shift == 0 {
                    0
                } else {
                    !((1u64 << (64 - shift)) - 1)
                };
                let merged = (self.gpr_u64(rt) & mask) | (mem_d >> shift);
                self.set_gpr_u64(rt, merged);
                StepOutcome::Normal
            }

            // MMI (0x1C)
            0x1C => self.execute_mmi(instr, instr_pc, rs, rt, rd, shamt, funct),

            // LQ (0x1E)
            0x1E => {
                // Reference: `ps2tek` (`https://psi-rockin.github.io/ps2tek/#eeinstructions`)
                // & `ps2autotests` (`tests/cpu/ee/lsu.expected` lines 93..102):
                // `LQ` masks the lowest 4 bits of the effective address (`vaddr & !0xF`).
                let vaddr = self.gpr_u32(rs).wrapping_add(simm16 as u32);
                self.flush_batch_if_io_with_vu(vaddr, bus, vu_runner);
                let qword = bus.read128(vaddr);
                self.set_gpr_128(rt, qword);
                StepOutcome::Normal
            }

            // SQ (0x1F)
            0x1F => {
                // Reference: `ps2tek` (`https://psi-rockin.github.io/ps2tek/#eeinstructions`)
                // & `ps2autotests` (`tests/cpu/ee/lsu.expected` lines 160..169):
                // `SQ` masks the lowest 4 bits of the effective address (`vaddr & !0xF`).
                let vaddr = self.gpr_u32(rs).wrapping_add(simm16 as u32);
                self.flush_batch_if_io_with_vu(vaddr, bus, vu_runner);
                let qword = self.gpr_128(rt);
                bus.write128(vaddr, qword);
                StepOutcome::Normal
            }

            // LB (0x20)
            0x20 => {
                let vaddr = self.gpr_u32(rs).wrapping_add(simm16 as u32);
                self.flush_batch_if_io_with_vu(vaddr, bus, vu_runner);
                let val = (bus.read8(vaddr) as i8) as i32;
                self.set_gpr_sext32(rt, val);
                StepOutcome::Normal
            }

            // LH (0x21)
            0x21 => {
                let vaddr = self.gpr_u32(rs).wrapping_add(simm16 as u32);
                if (vaddr & 1) != 0 {
                    self.raise_address_error(vaddr, false);
                    return StepOutcome::ExceptionOrEret;
                }
                self.flush_batch_if_io_with_vu(vaddr, bus, vu_runner);
                let val = (bus.read16(vaddr) as i16) as i32;
                self.set_gpr_sext32(rt, val);
                StepOutcome::Normal
            }

            // LWL (0x22)
            0x22 => {
                // Reference: `ps2autotests` (`tests/cpu/ee/lsu.expected` lines 70..82):
                // `LWL` merges into the upper bytes of the low 32-bit word and always sign-extends
                // bit 31 into bits 32..=63.
                let vaddr = self.gpr_u32(rs).wrapping_add(simm16 as u32);
                self.flush_batch_if_io_with_vu(vaddr & !3, bus, vu_runner);
                let mem_w = bus.read32(vaddr & !3);
                let shift = (3 - (vaddr & 3)) * 8;
                let mask = if shift == 0 { 0 } else { (1u32 << shift) - 1 };
                let merged32 = (self.gpr_u32(rt) & mask) | (mem_w << shift);
                self.set_gpr_sext32(rt, merged32 as i32);
                StepOutcome::Normal
            }

            // LW (0x23)
            0x23 => {
                let vaddr = self.gpr_u32(rs).wrapping_add(simm16 as u32);
                if (vaddr & 3) != 0 {
                    self.raise_address_error(vaddr, false);
                    return StepOutcome::ExceptionOrEret;
                }
                self.flush_batch_if_io_with_vu(vaddr, bus, vu_runner);
                let val = bus.read32(vaddr) as i32;
                self.set_gpr_sext32(rt, val);
                StepOutcome::Normal
            }

            // LBU (0x24)
            0x24 => {
                let vaddr = self.gpr_u32(rs).wrapping_add(simm16 as u32);
                self.flush_batch_if_io_with_vu(vaddr, bus, vu_runner);
                let val = u64::from(bus.read8(vaddr));
                self.set_gpr_u64(rt, val);
                StepOutcome::Normal
            }

            // LHU (0x25)
            0x25 => {
                let vaddr = self.gpr_u32(rs).wrapping_add(simm16 as u32);
                if (vaddr & 1) != 0 {
                    self.raise_address_error(vaddr, false);
                    return StepOutcome::ExceptionOrEret;
                }
                self.flush_batch_if_io_with_vu(vaddr, bus, vu_runner);
                let val = u64::from(bus.read16(vaddr));
                self.set_gpr_u64(rt, val);
                StepOutcome::Normal
            }

            // LWR (0x26)
            0x26 => {
                // Reference: `ps2autotests` (`tests/cpu/ee/lsu.expected` lines 70..82):
                // When `(vaddr & 3) == 0`, `LWR` loads a full 32-bit word and sign-extends bit 31
                // into bits 32..=63. When `(vaddr & 3) != 0`, `LWR` only modifies the low
                // `(4 - (vaddr & 3))` bytes, preserving bits 24..=63 of `GPR[rt]`.
                let vaddr = self.gpr_u32(rs).wrapping_add(simm16 as u32);
                let byte_off = vaddr & 3;
                self.flush_batch_if_io_with_vu(vaddr & !3, bus, vu_runner);
                let mem_w = bus.read32(vaddr & !3);
                if byte_off == 0 {
                    self.set_gpr_sext32(rt, mem_w as i32);
                } else {
                    let shift = byte_off * 8;
                    let keep_mask = !((1u64 << (32 - shift)) - 1);
                    let loaded = u64::from(mem_w >> shift);
                    let merged = (self.gpr_u64(rt) & keep_mask) | loaded;
                    self.set_gpr_u64(rt, merged);
                }
                StepOutcome::Normal
            }

            // LWU (0x27)
            0x27 => {
                let vaddr = self.gpr_u32(rs).wrapping_add(simm16 as u32);
                if (vaddr & 3) != 0 {
                    self.raise_address_error(vaddr, false);
                    return StepOutcome::ExceptionOrEret;
                }
                self.flush_batch_if_io_with_vu(vaddr, bus, vu_runner);
                let val = u64::from(bus.read32(vaddr));
                self.set_gpr_u64(rt, val);
                StepOutcome::Normal
            }

            // SB (0x28)
            0x28 => {
                let vaddr = self.gpr_u32(rs).wrapping_add(simm16 as u32);
                self.flush_batch_if_io_with_vu(vaddr, bus, vu_runner);
                bus.write8(vaddr, (self.gpr_u32(rt) & 0xFF) as u8);
                StepOutcome::Normal
            }

            // SH (0x29)
            0x29 => {
                let vaddr = self.gpr_u32(rs).wrapping_add(simm16 as u32);
                if (vaddr & 1) != 0 {
                    self.raise_address_error(vaddr, true);
                    return StepOutcome::ExceptionOrEret;
                }
                self.flush_batch_if_io_with_vu(vaddr, bus, vu_runner);
                bus.write16(vaddr, (self.gpr_u32(rt) & 0xFFFF) as u16);
                StepOutcome::Normal
            }

            // SWL (0x2A)
            0x2A => {
                // Reference: `ps2autotests` (`tests/cpu/ee/lsu.expected` lines 148..159).
                let vaddr = self.gpr_u32(rs).wrapping_add(simm16 as u32);
                let aligned = vaddr & !3;
                self.flush_batch_if_io_with_vu(aligned, bus, vu_runner);
                let old_mem = bus.read32(aligned);
                let shift = (3 - (vaddr & 3)) * 8;
                let mask = if shift == 0 {
                    0
                } else {
                    !((1u32 << (32 - shift)) - 1)
                };
                let new_mem = (old_mem & mask) | (self.gpr_u32(rt) >> shift);
                bus.write32(aligned, new_mem);
                StepOutcome::Normal
            }

            // SW (0x2B)
            0x2B => {
                let vaddr = self.gpr_u32(rs).wrapping_add(simm16 as u32);
                if (vaddr & 3) != 0 {
                    self.raise_address_error(vaddr, true);
                    return StepOutcome::ExceptionOrEret;
                }
                self.flush_batch_if_io_with_vu(vaddr, bus, vu_runner);
                bus.write32(vaddr, self.gpr_u32(rt));
                StepOutcome::Normal
            }

            // SDL (0x2C)
            0x2C => {
                // Reference: `ps2autotests` (`tests/cpu/ee/lsu.expected` lines 120..131).
                let vaddr = self.gpr_u32(rs).wrapping_add(simm16 as u32);
                let aligned = vaddr & !7;
                self.flush_batch_if_io_with_vu(aligned, bus, vu_runner);
                let old_mem = bus.read64(aligned);
                let shift = (7 - (vaddr & 7)) * 8;
                let mask = if shift == 0 {
                    0
                } else {
                    !((1u64 << (64 - shift)) - 1)
                };
                let new_mem = (old_mem & mask) | (self.gpr_u64(rt) >> shift);
                bus.write64(aligned, new_mem);
                StepOutcome::Normal
            }

            // SDR (0x2D)
            0x2D => {
                // Reference: `ps2autotests` (`tests/cpu/ee/lsu.expected` lines 120..131).
                let vaddr = self.gpr_u32(rs).wrapping_add(simm16 as u32);
                let aligned = vaddr & !7;
                self.flush_batch_if_io_with_vu(aligned, bus, vu_runner);
                let old_mem = bus.read64(aligned);
                let shift = (vaddr & 7) * 8;
                let mask = if shift == 0 { 0 } else { (1u64 << shift) - 1 };
                let new_mem = (old_mem & mask) | (self.gpr_u64(rt) << shift);
                bus.write64(aligned, new_mem);
                StepOutcome::Normal
            }

            // SWR (0x2E)
            0x2E => {
                // Reference: `ps2autotests` (`tests/cpu/ee/lsu.expected` lines 148..159).
                let vaddr = self.gpr_u32(rs).wrapping_add(simm16 as u32);
                let aligned = vaddr & !3;
                self.flush_batch_if_io_with_vu(aligned, bus, vu_runner);
                let old_mem = bus.read32(aligned);
                let shift = (vaddr & 3) * 8;
                let mask = if shift == 0 { 0 } else { (1u32 << shift) - 1 };
                let new_mem = (old_mem & mask) | (self.gpr_u32(rt) << shift);
                bus.write32(aligned, new_mem);
                StepOutcome::Normal
            }

            // CACHE (0x2F): notify bus/JIT I-cache invalidation hook (`IXIN`/`IHIN`/`BFH`).
            0x2F => {
                let vaddr = self.gpr_u32(rs).wrapping_add(simm16 as u32);
                bus.notify_ee_icache_invalidate(vaddr, rt as u8);
                StepOutcome::Normal
            }

            // PREF (0x33)
            0x33 => StepOutcome::Normal,

            // LWC1 (0x31)
            0x31 => self.execute_lwc1_with_vu(rs, rt, simm16, bus, vu_runner),

            // LQC2 (0x36)
            0x36 => self.execute_lqc2_with_vu(rs, rt, simm16, bus, vu_runner),

            // LD (0x37)
            0x37 => {
                let vaddr = self.gpr_u32(rs).wrapping_add(simm16 as u32);
                if (vaddr & 7) != 0 {
                    self.raise_address_error(vaddr, false);
                    return StepOutcome::ExceptionOrEret;
                }
                self.flush_batch_if_io_with_vu(vaddr, bus, vu_runner);
                let val = bus.read64(vaddr);
                self.set_gpr_u64(rt, val);
                StepOutcome::Normal
            }

            // SWC1 (0x39)
            0x39 => self.execute_swc1_with_vu(rs, rt, simm16, bus, vu_runner),

            // SQC2 (0x3E)
            0x3E => self.execute_sqc2_with_vu(rs, rt, simm16, bus, vu_runner),

            // SD (0x3F)
            0x3F => {
                let vaddr = self.gpr_u32(rs).wrapping_add(simm16 as u32);
                if (vaddr & 7) != 0 {
                    self.raise_address_error(vaddr, true);
                    return StepOutcome::ExceptionOrEret;
                }
                self.flush_batch_if_io_with_vu(vaddr, bus, vu_runner);
                bus.write64(vaddr, self.gpr_u64(rt));
                StepOutcome::Normal
            }

            _ => {
                tracing::debug!(
                    pc = format_args!("0x{instr_pc:08X}"),
                    instr = format_args!("0x{instr:08X}"),
                    opcode,
                    was_in_delay_slot,
                    "Reserved/unimplemented primary opcode in Task 3a"
                );
                self.raise_level1_exception(Level1ExceptionCode::ReservedInstruction, false);
                StepOutcome::ExceptionOrEret
            }
        }
    }

    /// Apply opt-in `--fast-boot` (`EELOAD` cold-boot `rom0:OSDSYS` -> `BOOT2` substitution)
    /// strictly on the exact `SYSCALL 0x3D` (`SetupHeap`) instruction at `0x0008_2080`.
    ///
    /// Uses `instr_pc` (verified equal to `self.pc` across both interpreter and `EeJit` fallback),
    /// validates the exact retail `EELOAD` CRT0 opcode signature, keeps `argc < 2` intact so
    /// `EELOAD` executes its genuine retail cold-boot `WaitIopBootEnd` + `SifInitRpc(0)` +
    /// `FlushCache(0)` sequence, writes the NUL-terminated `BOOT2` path into the unused `_args`
    /// payload (`_args + 0x44`), and repoints the single verified `$s4[0..=1]` `"rom0:OSDSYS"`
    /// pointer slot to it. Any unrecognized layout latches `bus.pending_fast_boot_error` (no
    /// silent fallback).
    #[cold]
    fn try_apply_eeload_fast_boot(&mut self, instr_pc: u32, bus: &mut Bus) {
        use crate::bus::{
            decode_eeload_s4_table_addr, validate_eeload_crt0_words, EELOAD_ARGS_PAYLOAD_OFFSET,
            EELOAD_BASE_VADDR, EELOAD_SETUP_HEAP_SYSCALL_PC,
        };

        debug_assert_eq!(self.pc, instr_pc);
        if instr_pc != EELOAD_SETUP_HEAP_SYSCALL_PC || self.gpr_u32(3) != 0x3D {
            return;
        }
        let Some(ref fb) = bus.fast_boot else {
            return;
        };
        if fb.triggered {
            return;
        }
        let expected_args_addr = fb.expected_args_addr;
        let expected_main_pc = fb.expected_main_pc;
        let expected_osdsys_slot_addr = fb.expected_osdsys_slot_addr;
        let bios_romver = fb.bios_romver.clone();
        let target_path = fb.target_path.clone();

        let setup_a3 = (bus.read32(0x0008_2040), bus.read32(0x0008_2054));
        let mut crt0 = [0u32; 10];
        for (i, slot) in crt0.iter_mut().enumerate() {
            *slot = bus.read32(0x0008_207C + (i as u32) * 4);
        }
        let (args_base, main_pc) = match validate_eeload_crt0_words(setup_a3, &crt0) {
            Ok(pair) => pair,
            Err(err) => {
                if let Some(ref mut fb_mut) = bus.fast_boot {
                    fb_mut.triggered = true;
                }
                bus.pending_fast_boot_error = Some(format!(
                    "--fast-boot runtime check failed (ROMVER={bios_romver}): {err}"
                ));
                self.batch_break = true;
                return;
            }
        };

        // Decode `EELOAD` `main`'s `$s4` cold-boot pointer table and find the `"rom0:OSDSYS\0"` slot.
        let mut main_prologue = [0u32; 16];
        for (i, slot) in main_prologue.iter_mut().enumerate() {
            *slot = bus.read32(main_pc.wrapping_add((i as u32) * 4));
        }
        let s4_table_addr = match decode_eeload_s4_table_addr(&main_prologue) {
            Ok(addr) => addr,
            Err(err) => {
                if let Some(ref mut fb_mut) = bus.fast_boot {
                    fb_mut.triggered = true;
                }
                bus.pending_fast_boot_error = Some(format!(
                    "--fast-boot runtime check failed (ROMVER={bios_romver}): {err}"
                ));
                self.batch_break = true;
                return;
            }
        };
        let mut osdsys_slot_addr: Option<u32> = None;
        for idx in 0..2u32 {
            let slot_addr = s4_table_addr.wrapping_add(idx * 4);
            let ptr = bus.read32(slot_addr);
            if (EELOAD_BASE_VADDR..0x01FF_FFE0).contains(&ptr) {
                let mut raw = [0u8; 12];
                for (b_idx, slot) in raw.iter_mut().enumerate() {
                    *slot = bus.read8(ptr.wrapping_add(b_idx as u32));
                }
                if &raw == b"rom0:OSDSYS\0" {
                    osdsys_slot_addr = Some(slot_addr);
                    break;
                }
            }
        }
        let Some(osdsys_slot_addr) = osdsys_slot_addr else {
            if let Some(ref mut fb_mut) = bus.fast_boot {
                fb_mut.triggered = true;
            }
            bus.pending_fast_boot_error = Some(format!(
                "--fast-boot runtime check failed (ROMVER={bios_romver}): no \"rom0:OSDSYS\" pointer in EELOAD $s4 table @ 0x{s4_table_addr:08X}"
            ));
            self.batch_break = true;
            return;
        };

        if (expected_args_addr != 0 && args_base != expected_args_addr)
            || (expected_main_pc != 0 && main_pc != expected_main_pc)
            || (expected_osdsys_slot_addr != 0 && osdsys_slot_addr != expected_osdsys_slot_addr)
        {
            if let Some(ref mut fb_mut) = bus.fast_boot {
                fb_mut.triggered = true;
            }
            bus.pending_fast_boot_error = Some(format!(
                "--fast-boot runtime EELOAD mismatch (ROMVER={bios_romver}): decoded (_args=0x{args_base:08X}, main=0x{main_pc:08X}, slot=0x{osdsys_slot_addr:08X}) != validated ROM (_args=0x{expected_args_addr:08X}, main=0x{expected_main_pc:08X}, slot=0x{expected_osdsys_slot_addr:08X})"
            ));
            self.batch_break = true;
            return;
        }

        // Only patch cold-boot invocations (`argc < 2`): `EELOAD` will then run its retail
        // `WaitIopBootEnd` -> `SifInitRpc(0)` -> `FlushCache(0)` -> `LoadElf(*osdsys_slot_addr)`
        // -> `ExecPS2(entry, gp, 1, osdsys_slot_addr)` sequence natively.
        if bus.read32(args_base) >= 2 {
            return;
        }

        let str_addr = args_base.wrapping_add(EELOAD_ARGS_PAYLOAD_OFFSET);
        for (i, &b) in target_path.as_bytes().iter().enumerate() {
            bus.write8(str_addr.wrapping_add(i as u32), b);
        }
        bus.write8(str_addr.wrapping_add(target_path.len() as u32), 0);
        bus.write32(osdsys_slot_addr, str_addr);

        if let Some(ref mut fb_mut) = bus.fast_boot {
            fb_mut.triggered = true;
            fb_mut.patched_args_addr = Some(args_base);
            fb_mut.patched_main_pc = Some(main_pc);
            fb_mut.patched_slot_addr = Some(osdsys_slot_addr);
        }
    }

    /// Execute a `SPECIAL` (`opcode == 0x00`) instruction decoded by `funct` (`ps2tek` `#eeinstructions`).
    #[allow(clippy::too_many_arguments)]
    fn execute_special(
        &mut self,
        instr: u32,
        instr_pc: u32,
        rs: usize,
        rt: usize,
        rd: usize,
        shamt: u32,
        funct: u32,
        bus: &mut Bus,
    ) -> StepOutcome {
        match funct {
            // SLL (0x00)
            0x00 => {
                let res = (self.gpr_u32(rt) << shamt) as i32;
                self.set_gpr_sext32(rd, res);
                StepOutcome::Normal
            }

            // SRL (0x02)
            0x02 => {
                let res = (self.gpr_u32(rt) >> shamt) as i32;
                self.set_gpr_sext32(rd, res);
                StepOutcome::Normal
            }

            // SRA (0x03)
            0x03 => {
                let res = self.gpr_i32(rt) >> shamt;
                self.set_gpr_sext32(rd, res);
                StepOutcome::Normal
            }

            // SLLV (0x04)
            0x04 => {
                let s = self.gpr_u32(rs) & 0x1F;
                let res = (self.gpr_u32(rt) << s) as i32;
                self.set_gpr_sext32(rd, res);
                StepOutcome::Normal
            }

            // SRLV (0x06)
            0x06 => {
                let s = self.gpr_u32(rs) & 0x1F;
                let res = (self.gpr_u32(rt) >> s) as i32;
                self.set_gpr_sext32(rd, res);
                StepOutcome::Normal
            }

            // SRAV (0x07)
            0x07 => {
                let s = self.gpr_u32(rs) & 0x1F;
                let res = self.gpr_i32(rt) >> s;
                self.set_gpr_sext32(rd, res);
                StepOutcome::Normal
            }

            // JR (0x08)
            0x08 => {
                let target = self.gpr_u32(rs);
                StepOutcome::BranchTaken(target)
            }

            // JALR (0x09)
            0x09 => {
                // Read `rs` BEFORE writing link address to `rd` (`ps2autotests` `branchdelay.cpp` `jalr: rs/rd match`).
                let target = self.gpr_u32(rs);
                let link = instr_pc.wrapping_add(8) as i32;
                self.set_gpr_sext32(rd, link);
                StepOutcome::BranchTaken(target)
            }

            // MOVZ (0x0A)
            0x0A => {
                if self.gpr_u64(rt) == 0 {
                    let val = self.gpr_u64(rs);
                    self.set_gpr_u64(rd, val);
                }
                StepOutcome::Normal
            }

            // MOVN (0x0B)
            0x0B => {
                if self.gpr_u64(rt) != 0 {
                    let val = self.gpr_u64(rs);
                    self.set_gpr_u64(rd, val);
                }
                StepOutcome::Normal
            }

            // SYSCALL (0x0C)
            0x0C => {
                if bus.fast_boot.is_some() {
                    self.try_apply_eeload_fast_boot(instr_pc, bus);
                }
                self.raise_level1_exception(Level1ExceptionCode::Syscall, false);
                StepOutcome::ExceptionOrEret
            }

            // BREAK (0x0D)
            0x0D => {
                self.raise_level1_exception(Level1ExceptionCode::Breakpoint, false);
                StepOutcome::ExceptionOrEret
            }

            // SYNC (0x0F)
            0x0F => StepOutcome::Normal,

            // MFHI (0x10)
            0x10 => {
                let val = self.hi.lo_u64();
                self.set_gpr_u64(rd, val);
                StepOutcome::Normal
            }

            // MTHI (0x11)
            0x11 => {
                let val = self.gpr_u64(rs);
                self.hi.set_lo_u64(val);
                StepOutcome::Normal
            }

            // MFLO (0x12)
            0x12 => {
                let val = self.lo.lo_u64();
                self.set_gpr_u64(rd, val);
                StepOutcome::Normal
            }

            // MTLO (0x13)
            0x13 => {
                let val = self.gpr_u64(rs);
                self.lo.set_lo_u64(val);
                StepOutcome::Normal
            }

            // DSLLV (0x14)
            0x14 => {
                let s = self.gpr_u32(rs) & 0x3F;
                let res = self.gpr_u64(rt) << s;
                self.set_gpr_u64(rd, res);
                StepOutcome::Normal
            }

            // DSRLV (0x16)
            0x16 => {
                let s = self.gpr_u32(rs) & 0x3F;
                let res = self.gpr_u64(rt) >> s;
                self.set_gpr_u64(rd, res);
                StepOutcome::Normal
            }

            // DSRAV (0x17)
            0x17 => {
                let s = self.gpr_u32(rs) & 0x3F;
                let res = (self.gpr_i64(rt) >> s) as u64;
                self.set_gpr_u64(rd, res);
                StepOutcome::Normal
            }

            // MULT (0x18): 3-operand R5900 signed multiply (`MULT rd, rs, rt`).
            // Reference: `ps2tek` (`https://psi-rockin.github.io/ps2tek/#eeinstructions`)
            // & `ps2autotests` (`tests/cpu/ee/muldiv.expected` lines 57..114).
            0x18 => {
                let prod = i64::from(self.gpr_i32(rs)) * i64::from(self.gpr_i32(rt));
                let lo32 = prod as i32;
                let hi32 = (prod >> 32) as i32;
                self.lo.set_sext32(lo32);
                self.hi.set_sext32(hi32);
                self.set_gpr_sext32(rd, lo32);
                StepOutcome::Normal
            }

            // MULTU (0x19): 3-operand R5900 unsigned multiply (`MULTU rd, rs, rt`).
            // Reference: `ps2autotests` (`tests/cpu/ee/muldiv.expected` lines 115..172).
            0x19 => {
                let prod = u64::from(self.gpr_u32(rs)) * u64::from(self.gpr_u32(rt));
                let lo32 = prod as i32;
                let hi32 = (prod >> 32) as i32;
                self.lo.set_sext32(lo32);
                self.hi.set_sext32(hi32);
                self.set_gpr_sext32(rd, lo32);
                StepOutcome::Normal
            }

            // DIV (0x1A): R5900 signed 32-bit divide (`LO0 = quotient`, `HI0 = remainder`).
            // Reference: `ps2autotests` (`tests/cpu/ee/muldiv.expected` lines 1..28):
            // - Divide by zero: `HI0 = sext32(rs)`, `LO0 = 1` if `rs < 0` else `-1`.
            // - `i32::MIN / -1`: `HI0 = 0`, `LO0 = sext32(i32::MIN)` (`0xFFFF_FFFF_8000_0000`).
            0x1A => {
                let n = self.gpr_i32(rs);
                let d = self.gpr_i32(rt);
                if d == 0 {
                    self.hi.set_sext32(n);
                    self.lo.set_sext32(if n < 0 { 1 } else { -1 });
                } else if n == i32::MIN && d == -1 {
                    self.hi.set_sext32(0);
                    self.lo.set_sext32(i32::MIN);
                } else {
                    self.lo.set_sext32(n / d);
                    self.hi.set_sext32(n % d);
                }
                StepOutcome::Normal
            }

            // DIVU (0x1B): R5900 unsigned 32-bit divide (`LO0 = quotient`, `HI0 = remainder`).
            // Reference: `ps2autotests` (`tests/cpu/ee/muldiv.expected` lines 29..56):
            // - Divide by zero: `HI0 = sext32(rs)`, `LO0 = -1` (`0xFFFF_FFFF_FFFF_FFFF`).
            0x1B => {
                let n = self.gpr_u32(rs);
                let d = self.gpr_u32(rt);
                if let Some(q) = n.checked_div(d) {
                    self.lo.set_sext32(q as i32);
                    self.hi.set_sext32((n % d) as i32);
                } else {
                    self.hi.set_sext32(n as i32);
                    self.lo.set_sext32(-1);
                }
                StepOutcome::Normal
            }

            // ADD (0x20)
            0x20 => match self.gpr_i32(rs).checked_add(self.gpr_i32(rt)) {
                Some(res) => {
                    self.set_gpr_sext32(rd, res);
                    StepOutcome::Normal
                }
                None => {
                    self.raise_level1_exception(Level1ExceptionCode::Overflow, false);
                    StepOutcome::ExceptionOrEret
                }
            },

            // ADDU (0x21)
            0x21 => {
                let res = self.gpr_i32(rs).wrapping_add(self.gpr_i32(rt));
                self.set_gpr_sext32(rd, res);
                StepOutcome::Normal
            }

            // SUB (0x22)
            0x22 => match self.gpr_i32(rs).checked_sub(self.gpr_i32(rt)) {
                Some(res) => {
                    self.set_gpr_sext32(rd, res);
                    StepOutcome::Normal
                }
                None => {
                    self.raise_level1_exception(Level1ExceptionCode::Overflow, false);
                    StepOutcome::ExceptionOrEret
                }
            },

            // SUBU (0x23)
            0x23 => {
                let res = self.gpr_i32(rs).wrapping_sub(self.gpr_i32(rt));
                self.set_gpr_sext32(rd, res);
                StepOutcome::Normal
            }

            // AND (0x24)
            0x24 => {
                let res = self.gpr_u64(rs) & self.gpr_u64(rt);
                self.set_gpr_u64(rd, res);
                StepOutcome::Normal
            }

            // OR (0x25)
            0x25 => {
                let res = self.gpr_u64(rs) | self.gpr_u64(rt);
                self.set_gpr_u64(rd, res);
                StepOutcome::Normal
            }

            // XOR (0x26)
            0x26 => {
                let res = self.gpr_u64(rs) ^ self.gpr_u64(rt);
                self.set_gpr_u64(rd, res);
                StepOutcome::Normal
            }

            // NOR (0x27)
            0x27 => {
                let res = !(self.gpr_u64(rs) | self.gpr_u64(rt));
                self.set_gpr_u64(rd, res);
                StepOutcome::Normal
            }

            // MFSA (0x28)
            // Reference: `ps2autotests` (`local/ps2autotests/tests/cpu/ee_simd/funnel.expected` lines 16..23):
            // `MFSA` and `MTSA` expose `SA` as a 4-bit byte shift count (`0..=15`).
            0x28 => {
                self.set_gpr_u64(rd, u64::from(self.sa & 0xF));
                StepOutcome::Normal
            }

            // MTSA (0x29)
            0x29 => {
                self.sa = self.gpr_u32(rs) & 0xF;
                StepOutcome::Normal
            }

            // SLT (0x2A)
            0x2A => {
                let cond = u64::from(self.gpr_i64(rs) < self.gpr_i64(rt));
                self.set_gpr_u64(rd, cond);
                StepOutcome::Normal
            }

            // SLTU (0x2B)
            0x2B => {
                let cond = u64::from(self.gpr_u64(rs) < self.gpr_u64(rt));
                self.set_gpr_u64(rd, cond);
                StepOutcome::Normal
            }

            // DADD (0x2C)
            0x2C => match self.gpr_i64(rs).checked_add(self.gpr_i64(rt)) {
                Some(res) => {
                    self.set_gpr_u64(rd, res as u64);
                    StepOutcome::Normal
                }
                None => {
                    self.raise_level1_exception(Level1ExceptionCode::Overflow, false);
                    StepOutcome::ExceptionOrEret
                }
            },

            // DADDU (0x2D)
            0x2D => {
                let res = self.gpr_u64(rs).wrapping_add(self.gpr_u64(rt));
                self.set_gpr_u64(rd, res);
                StepOutcome::Normal
            }

            // DSUB (0x2E)
            0x2E => match self.gpr_i64(rs).checked_sub(self.gpr_i64(rt)) {
                Some(res) => {
                    self.set_gpr_u64(rd, res as u64);
                    StepOutcome::Normal
                }
                None => {
                    self.raise_level1_exception(Level1ExceptionCode::Overflow, false);
                    StepOutcome::ExceptionOrEret
                }
            },

            // DSUBU (0x2F)
            0x2F => {
                let res = self.gpr_u64(rs).wrapping_sub(self.gpr_u64(rt));
                self.set_gpr_u64(rd, res);
                StepOutcome::Normal
            }

            // TGE (0x30)
            0x30 => {
                if self.gpr_i64(rs) >= self.gpr_i64(rt) {
                    self.raise_level1_exception(Level1ExceptionCode::Trap, false);
                    StepOutcome::ExceptionOrEret
                } else {
                    StepOutcome::Normal
                }
            }

            // TGEU (0x31)
            0x31 => {
                if self.gpr_u64(rs) >= self.gpr_u64(rt) {
                    self.raise_level1_exception(Level1ExceptionCode::Trap, false);
                    StepOutcome::ExceptionOrEret
                } else {
                    StepOutcome::Normal
                }
            }

            // TLT (0x32)
            0x32 => {
                if self.gpr_i64(rs) < self.gpr_i64(rt) {
                    self.raise_level1_exception(Level1ExceptionCode::Trap, false);
                    StepOutcome::ExceptionOrEret
                } else {
                    StepOutcome::Normal
                }
            }

            // TLTU (0x33)
            0x33 => {
                if self.gpr_u64(rs) < self.gpr_u64(rt) {
                    self.raise_level1_exception(Level1ExceptionCode::Trap, false);
                    StepOutcome::ExceptionOrEret
                } else {
                    StepOutcome::Normal
                }
            }

            // TEQ (0x34)
            0x34 => {
                if self.gpr_u64(rs) == self.gpr_u64(rt) {
                    self.raise_level1_exception(Level1ExceptionCode::Trap, false);
                    StepOutcome::ExceptionOrEret
                } else {
                    StepOutcome::Normal
                }
            }

            // TNE (0x36)
            0x36 => {
                if self.gpr_u64(rs) != self.gpr_u64(rt) {
                    self.raise_level1_exception(Level1ExceptionCode::Trap, false);
                    StepOutcome::ExceptionOrEret
                } else {
                    StepOutcome::Normal
                }
            }

            // DSLL (0x38)
            0x38 => {
                let res = self.gpr_u64(rt) << shamt;
                self.set_gpr_u64(rd, res);
                StepOutcome::Normal
            }

            // DSRL (0x3A)
            0x3A => {
                let res = self.gpr_u64(rt) >> shamt;
                self.set_gpr_u64(rd, res);
                StepOutcome::Normal
            }

            // DSRA (0x3B)
            0x3B => {
                let res = (self.gpr_i64(rt) >> shamt) as u64;
                self.set_gpr_u64(rd, res);
                StepOutcome::Normal
            }

            // DSLL32 (0x3C)
            0x3C => {
                let res = self.gpr_u64(rt) << (shamt + 32);
                self.set_gpr_u64(rd, res);
                StepOutcome::Normal
            }

            // DSRL32 (0x3E)
            0x3E => {
                let res = self.gpr_u64(rt) >> (shamt + 32);
                self.set_gpr_u64(rd, res);
                StepOutcome::Normal
            }

            // DSRA32 (0x3F)
            0x3F => {
                let res = (self.gpr_i64(rt) >> (shamt + 32)) as u64;
                self.set_gpr_u64(rd, res);
                StepOutcome::Normal
            }

            _ => {
                tracing::debug!(
                    pc = format_args!("0x{instr_pc:08X}"),
                    instr = format_args!("0x{instr:08X}"),
                    funct,
                    "Reserved SPECIAL funct"
                );
                self.raise_level1_exception(Level1ExceptionCode::ReservedInstruction, false);
                StepOutcome::ExceptionOrEret
            }
        }
    }

    /// Execute a `REGIMM` (`opcode == 0x01`) instruction decoded by `rt` (`bits 20..=16`, `ps2tek` `#eeinstructions`).
    fn execute_regimm(&mut self, instr_pc: u32, rs: usize, rt: usize, simm16: i32) -> StepOutcome {
        let simm64 = i64::from(simm16);
        match rt {
            // BLTZ (0x00)
            0x00 => {
                if self.gpr_i64(rs) < 0 {
                    StepOutcome::BranchTaken(branch_target(instr_pc, simm16))
                } else {
                    StepOutcome::BranchNotTaken
                }
            }

            // BGEZ (0x01)
            0x01 => {
                if self.gpr_i64(rs) >= 0 {
                    StepOutcome::BranchTaken(branch_target(instr_pc, simm16))
                } else {
                    StepOutcome::BranchNotTaken
                }
            }

            // BLTZL (0x02)
            0x02 => {
                if self.gpr_i64(rs) < 0 {
                    StepOutcome::BranchTaken(branch_target(instr_pc, simm16))
                } else {
                    StepOutcome::BranchLikelyNullified
                }
            }

            // BGEZL (0x03)
            0x03 => {
                if self.gpr_i64(rs) >= 0 {
                    StepOutcome::BranchTaken(branch_target(instr_pc, simm16))
                } else {
                    StepOutcome::BranchLikelyNullified
                }
            }

            // TGEI (0x08)
            0x08 => {
                if self.gpr_i64(rs) >= simm64 {
                    self.raise_level1_exception(Level1ExceptionCode::Trap, false);
                    StepOutcome::ExceptionOrEret
                } else {
                    StepOutcome::Normal
                }
            }

            // TGEIU (0x09)
            0x09 => {
                if self.gpr_u64(rs) >= (simm64 as u64) {
                    self.raise_level1_exception(Level1ExceptionCode::Trap, false);
                    StepOutcome::ExceptionOrEret
                } else {
                    StepOutcome::Normal
                }
            }

            // TLTI (0x0A)
            0x0A => {
                if self.gpr_i64(rs) < simm64 {
                    self.raise_level1_exception(Level1ExceptionCode::Trap, false);
                    StepOutcome::ExceptionOrEret
                } else {
                    StepOutcome::Normal
                }
            }

            // TLTIU (0x0B)
            0x0B => {
                if self.gpr_u64(rs) < (simm64 as u64) {
                    self.raise_level1_exception(Level1ExceptionCode::Trap, false);
                    StepOutcome::ExceptionOrEret
                } else {
                    StepOutcome::Normal
                }
            }

            // TEQI (0x0C)
            0x0C => {
                if self.gpr_i64(rs) == simm64 {
                    self.raise_level1_exception(Level1ExceptionCode::Trap, false);
                    StepOutcome::ExceptionOrEret
                } else {
                    StepOutcome::Normal
                }
            }

            // TNEI (0x0E)
            0x0E => {
                if self.gpr_i64(rs) != simm64 {
                    self.raise_level1_exception(Level1ExceptionCode::Trap, false);
                    StepOutcome::ExceptionOrEret
                } else {
                    StepOutcome::Normal
                }
            }

            // BLTZAL (0x10)
            0x10 => {
                let cond = self.gpr_i64(rs) < 0;
                let link = instr_pc.wrapping_add(8) as i32;
                self.set_gpr_sext32(31, link);
                if cond {
                    StepOutcome::BranchTaken(branch_target(instr_pc, simm16))
                } else {
                    StepOutcome::BranchNotTaken
                }
            }

            // BGEZAL (0x11)
            0x11 => {
                let cond = self.gpr_i64(rs) >= 0;
                let link = instr_pc.wrapping_add(8) as i32;
                self.set_gpr_sext32(31, link);
                if cond {
                    StepOutcome::BranchTaken(branch_target(instr_pc, simm16))
                } else {
                    StepOutcome::BranchNotTaken
                }
            }

            // BLTZALL (0x12)
            0x12 => {
                let cond = self.gpr_i64(rs) < 0;
                let link = instr_pc.wrapping_add(8) as i32;
                self.set_gpr_sext32(31, link);
                if cond {
                    StepOutcome::BranchTaken(branch_target(instr_pc, simm16))
                } else {
                    StepOutcome::BranchLikelyNullified
                }
            }

            // BGEZALL (0x13)
            0x13 => {
                let cond = self.gpr_i64(rs) >= 0;
                let link = instr_pc.wrapping_add(8) as i32;
                self.set_gpr_sext32(31, link);
                if cond {
                    StepOutcome::BranchTaken(branch_target(instr_pc, simm16))
                } else {
                    StepOutcome::BranchLikelyNullified
                }
            }

            // MTSAB (0x18)
            // Reference: `ps2autotests` (`local/ps2autotests/tests/cpu/ee_simd/funnel.expected` lines 2..14):
            // `MTSAB` sets `SA = (rs ^ imm) & 0xF` (bytes), `MTSAH` sets `SA = ((rs ^ imm) & 0x7) << 1` (bytes).
            0x18 => {
                self.sa = (self.gpr_u32(rs) ^ (simm16 as u32)) & 0xF;
                StepOutcome::Normal
            }

            // MTSAH (0x19)
            0x19 => {
                self.sa = ((self.gpr_u32(rs) ^ (simm16 as u32)) & 0x7) << 1;
                StepOutcome::Normal
            }

            _ => {
                self.raise_level1_exception(Level1ExceptionCode::ReservedInstruction, false);
                StepOutcome::ExceptionOrEret
            }
        }
    }

    /// Execute a `COP0` (`opcode == 0x10`) instruction (`ps2tek` `#eecop0instructions`).
    #[allow(clippy::too_many_arguments)]
    fn execute_cop0_with_vu<R: VuMicroRunner>(
        &mut self,
        instr: u32,
        instr_pc: u32,
        rs: usize,
        rt: usize,
        rd: usize,
        funct: u32,
        simm16: i32,
        bus: &mut Bus,
        vu_runner: &mut R,
    ) -> StepOutcome {
        self.flush_batch_before_io_with_vu(bus, vu_runner);
        // Check COP0 usability (`Status.CU0` bit 28 or Kernel Mode, `ps2tek` `#eecop0`).
        let status = self.cop0_regs[cop0_reg::STATUS];
        if !self.in_kernel_mode() && (status & super::cop0::status_bits::CU0) == 0 {
            self.cop0_regs[cop0_reg::CAUSE] &= !cause_bits::CE_MASK;
            self.raise_level1_exception(Level1ExceptionCode::CoprocessorUnusable, false);
            return StepOutcome::ExceptionOrEret;
        }

        match rs {
            // MFC0 / MFPS / MFPC (rs == 0x00)
            // Reference: `ps2autotests` (`local/ps2autotests/tests/cpu/ee_cop0/performance.cpp`,
            // `performance.expected`, and `performance.elf` disassembly):
            // - When `rd == 25` (`COP0.Perf`):
            //   * `(instr & 1) == 0` is `MFPS rt, reg` (`reg = (instr >> 1) & 0x1F`): reads `PCCR`
            //     for any specifier `reg` (`0..=31`).
            //   * `(instr & 1) == 1` is `MFPC rt, reg` (`reg = (instr >> 1) & 0x1F`): even `reg`
            //     reads `PCR0`, odd `reg` reads `PCR1`.
            0x00 => {
                if rd == cop0_reg::PERF {
                    let is_pcr = (instr & 1) != 0;
                    let reg_spec = ((instr >> 1) & 0x1F) as usize;
                    let val = if is_pcr {
                        self.cop0_pcr[reg_spec & 1] as i32
                    } else {
                        self.cop0_pccr as i32
                    };
                    self.set_gpr_sext32(rt, val);
                } else {
                    let val = self.read_cop0(rd, bus) as i32;
                    self.set_gpr_sext32(rt, val);
                }
                StepOutcome::Normal
            }

            // MTC0 / MTPS / MTPC (rs == 0x04)
            // Reference: `ps2autotests` (`local/ps2autotests/tests/cpu/ee_cop0/performance.cpp`,
            // `performance.expected`, and `performance.elf` disassembly):
            // - When `rd == 25` (`COP0.Perf`):
            //   * `(instr & 1) == 0` is `MTPS rt, reg` (`reg = (instr >> 1) & 0x1F`): writes
            //     `PCCR = val & 0x800F_FBFE` only when `reg == 0`; any `reg != 0` is a no-op.
            //   * `(instr & 1) == 1` is `MTPC rt, reg` (`reg = (instr >> 1) & 0x1F`): even `reg`
            //     writes `PCR0`, odd `reg` writes `PCR1`.
            0x04 => {
                let val = self.gpr_u32(rt);
                if rd == cop0_reg::PERF {
                    let is_pcr = (instr & 1) != 0;
                    let reg_spec = ((instr >> 1) & 0x1F) as usize;
                    if is_pcr {
                        self.cop0_pcr[reg_spec & 1] = val;
                    } else if reg_spec == 0 {
                        self.cop0_pccr = val & COP0_PCCR_WRITABLE_MASK;
                    }
                } else {
                    self.write_cop0(rd, val);
                }
                StepOutcome::Normal
            }

            // BC0 (rs == 0x08): BC0F (0), BC0T (1), BC0FL (2), BC0TL (3) (`ps2tek` `#eeinstructions`)
            0x08 => {
                let cond = self.cpcond0 && bus.dmac.cpcond0();
                match rt {
                    // BC0F
                    0x00 => {
                        if !cond {
                            StepOutcome::BranchTaken(branch_target(instr_pc, simm16))
                        } else {
                            StepOutcome::BranchNotTaken
                        }
                    }
                    // BC0T
                    0x01 => {
                        if cond {
                            StepOutcome::BranchTaken(branch_target(instr_pc, simm16))
                        } else {
                            StepOutcome::BranchNotTaken
                        }
                    }
                    // BC0FL
                    0x02 => {
                        if !cond {
                            StepOutcome::BranchTaken(branch_target(instr_pc, simm16))
                        } else {
                            StepOutcome::BranchLikelyNullified
                        }
                    }
                    // BC0TL
                    0x03 => {
                        if cond {
                            StepOutcome::BranchTaken(branch_target(instr_pc, simm16))
                        } else {
                            StepOutcome::BranchLikelyNullified
                        }
                    }
                    _ => {
                        self.raise_level1_exception(
                            Level1ExceptionCode::ReservedInstruction,
                            false,
                        );
                        StepOutcome::ExceptionOrEret
                    }
                }
            }

            // CO / TLB / Exception (rs == 0x10)
            0x10 => match funct {
                // TLBR (0x01)
                0x01 => {
                    self.execute_tlbr(bus);
                    StepOutcome::Normal
                }
                // TLBWI (0x02)
                0x02 => {
                    self.execute_tlbwi(bus);
                    StepOutcome::Normal
                }
                // TLBWR (0x06)
                0x06 => {
                    self.execute_tlbwr(bus);
                    StepOutcome::Normal
                }
                // TLBP (0x08)
                0x08 => {
                    self.execute_tlbp(bus);
                    StepOutcome::Normal
                }
                // ERET (0x18)
                0x18 => {
                    self.execute_eret();
                    StepOutcome::ExceptionOrEret
                }
                // EI (0x38)
                0x38 => {
                    self.execute_ei();
                    StepOutcome::Normal
                }
                // DI (0x39)
                0x39 => {
                    self.execute_di();
                    StepOutcome::Normal
                }
                _ => {
                    self.raise_level1_exception(Level1ExceptionCode::ReservedInstruction, false);
                    StepOutcome::ExceptionOrEret
                }
            },

            _ => {
                self.raise_level1_exception(Level1ExceptionCode::ReservedInstruction, false);
                StepOutcome::ExceptionOrEret
            }
        }
    }
}

#[inline(always)]
pub(super) const fn branch_target(instr_pc: u32, simm16: i32) -> u32 {
    instr_pc
        .wrapping_add(4)
        .wrapping_add((simm16 as u32).wrapping_shl(2))
}

#[cfg(test)]
mod tests {
    use ps2_common::Reg128;

    use super::*;
    use crate::bus::timers::mode_bits;
    use crate::bus::IntcFlags;
    use crate::ee::cop0::status_bits;

    /// Helper to assemble R-type instructions (`opcode = 0`).
    const fn asm_special(rs: u32, rt: u32, rd: u32, shamt: u32, funct: u32) -> u32 {
        (rs << 21) | (rt << 16) | (rd << 11) | (shamt << 6) | funct
    }

    /// Helper to assemble I-type instructions.
    const fn asm_itype(opcode: u32, rs: u32, rt: u32, imm16: u16) -> u32 {
        (opcode << 26) | (rs << 21) | (rt << 16) | (imm16 as u32)
    }

    /// Write a sequence of 32-bit instructions into `bus` starting at `base_vaddr` and set `cpu.pc`.
    fn load_program(cpu: &mut EeCpuState, bus: &mut Bus, base_vaddr: u32, code: &[u32]) {
        for (i, &word) in code.iter().enumerate() {
            bus.write32(base_vaddr.wrapping_add((i as u32) * 4), word);
        }
        cpu.pc = base_vaddr;
        cpu.next_pc = base_vaddr.wrapping_add(4);
        cpu.in_delay_slot = false;
    }

    #[test]
    fn ee_scalar_alu_32bit_sign_extension_and_upper_64bit_preservation() {
        let mut cpu = EeCpuState::new();
        let mut bus = Bus::new();

        // Preload upper 64 bits of $t0 (reg 8) with sentinel 0x0000133A_00001339 (`ps2autotests` `alu.expected`).
        let upper_sentinel = 0x0000_133A_0000_1339u64;
        cpu.set_gpr_128(8, Reg128::from_u64_pair(0xDEAD_BEEF, upper_sentinel));

        load_program(
            &mut cpu,
            &mut bus,
            0x0010_0000,
            &[
                // lui $t0, 0x8000 -> $t0[0..63] = 0xFFFFFFFF_80000000, $t0[64..127] preserved
                asm_itype(0x0F, 0, 8, 0x8000),
                // addiu $t1, $zero, -1 -> $t1[0..63] = 0xFFFFFFFF_FFFFFFFF
                asm_itype(0x09, 0, 9, 0xFFFF),
                // addu $t0, $t1, $t1 -> -1 + -1 = -2 (0xFFFFFFFF_FFFFFFFE), upper 64 bits of $t0 preserved
                asm_special(9, 9, 8, 0, 0x21),
                // ori $zero, $t1, 0x1234 -> writes to $zero must be ignored
                asm_itype(0x0D, 9, 0, 0x1234),
            ],
        );

        cpu.step(&mut bus);
        assert_eq!(
            cpu.gpr_128(8),
            Reg128::from_u64_pair(0xFFFF_FFFF_8000_0000, upper_sentinel)
        );

        cpu.step(&mut bus);
        assert_eq!(cpu.gpr_u64(9), 0xFFFF_FFFF_FFFF_FFFF);

        cpu.step(&mut bus);
        assert_eq!(
            cpu.gpr_128(8),
            Reg128::from_u64_pair(0xFFFF_FFFF_FFFF_FFFE, upper_sentinel)
        );

        cpu.step(&mut bus);
        assert_eq!(cpu.gpr_128(0), Reg128::ZERO);
    }

    #[test]
    fn ee_scalar_alu_64bit_and_overflow_exceptions() {
        let mut cpu = EeCpuState::new();
        let mut bus = Bus::new();

        // Clear Status.EXL and Status.BEV so exceptions vector to 0x8000_0180.
        cpu.cop0_regs[cop0_reg::STATUS] = status_bits::CU0;
        cpu.set_gpr_u64(1, 0x0000_0000_7FFF_FFFF); // i32::MAX
        cpu.set_gpr_u64(2, 1);

        load_program(
            &mut cpu,
            &mut bus,
            0x0010_0000,
            &[
                // daddu $t0, $at, $v0 -> 64-bit add does NOT sign-extend bit 31 (`0x00000000_80000000`)
                asm_special(1, 2, 8, 0, 0x2D),
                // add $t1, $at, $v0 -> 32-bit signed overflow (0x7FFF_FFFF + 1) triggers Level 1 Ov (ExcCode = 12)
                asm_special(1, 2, 9, 0, 0x20),
            ],
        );

        cpu.step(&mut bus);
        assert_eq!(cpu.gpr_u64(8), 0x0000_0000_8000_0000);

        cpu.step(&mut bus);
        assert_eq!(cpu.pc, 0x8000_0180);
        assert_eq!(cpu.cop0_regs[cop0_reg::EPC], 0x0010_0004);
        assert_eq!(
            (cpu.cop0_regs[cop0_reg::CAUSE] & cause_bits::EXCCODE_MASK) >> 2,
            Level1ExceptionCode::Overflow as u32
        );
    }

    #[test]
    fn ee_shifts_32bit_and_64bit_edge_cases() {
        let mut cpu = EeCpuState::new();
        let mut bus = Bus::new();

        // Set $t0 (reg 8) = 0x00000000_FFFF8000 (`C_S16_MIN` in `ps2autotests` `alu.expected`).
        cpu.set_gpr_u64(8, 0xFFFF_FFFF_FFFF_8000);
        cpu.set_gpr_u64(9, 0xFFFF_8000); // shamt & 0x1F == 0

        load_program(
            &mut cpu,
            &mut bus,
            0x0010_0000,
            &[
                // srlv $t2, $t0, $t1 -> shamt = 0, bit 31 of 0xFFFF8000 is 1, so sign-extends to 0xFFFFFFFF_FFFF8000 (`alu.expected` line 713)
                asm_special(9, 8, 10, 0, 0x06),
                // dsll32 $t3, $t0, 3 -> (0xFFFFFFFF_FFFF8000 << 35) = 0xFFFC0000_00000000 (`alu.expected` line 174)
                asm_special(0, 8, 11, 3, 0x3C),
                // dsra32 $t4, $t0, 3 -> (-32768 >> 35) = -1 (`0xFFFFFFFF_FFFFFFFF`, `alu.expected` line 244)
                asm_special(0, 8, 12, 3, 0x3F),
            ],
        );

        cpu.step(&mut bus);
        assert_eq!(cpu.gpr_u64(10), 0xFFFF_FFFF_FFFF_8000);

        cpu.step(&mut bus);
        assert_eq!(cpu.gpr_u64(11), 0xFFFC_0000_0000_0000);

        cpu.step(&mut bus);
        assert_eq!(cpu.gpr_u64(12), 0xFFFF_FFFF_FFFF_FFFF);
    }

    #[test]
    fn ee_muldiv_three_operand_and_div_edge_cases() {
        let mut cpu = EeCpuState::new();
        let mut bus = Bus::new();

        // Seed HI1 and LO1 (upper 64 bits of HI/LO) to verify `MULT`/`DIV` preserve them (`muldiv.expected`).
        let hi1_sentinel = 0x2345_6789_ABCD_EF01u64;
        let lo1_sentinel = 0x4567_89AB_CDEF_0123u64;
        cpu.hi = Reg128::from_u64_pair(0, hi1_sentinel);
        cpu.lo = Reg128::from_u64_pair(0, lo1_sentinel);

        cpu.set_gpr_sext32(1, 100_000);
        cpu.set_gpr_sext32(2, -300_000);
        cpu.set_gpr_sext32(3, i32::MIN);
        cpu.set_gpr_sext32(4, -1);

        load_program(
            &mut cpu,
            &mut bus,
            0x0010_0000,
            &[
                // mult $t0, $1, $2 -> 3-operand MULT writes low 32-bit sign-extended product to $t0 as well as LO0/HI0
                asm_special(1, 2, 8, 0, 0x18),
                // div $zero, $1, $zero -> positive / 0: HI0 = 100_000, LO0 = -1 (`muldiv.expected` line 6)
                asm_special(1, 0, 0, 0, 0x1A),
                // div $zero, $2, $zero -> negative / 0: HI0 = -300_000, LO0 = +1 (`muldiv.expected` line 18)
                asm_special(2, 0, 0, 0, 0x1A),
                // div $zero, $3, $4 -> i32::MIN / -1: HI0 = 0, LO0 = sext32(i32::MIN) (`muldiv.expected` line 16)
                asm_special(3, 4, 0, 0, 0x1A),
                // divu $zero, $2, $zero -> unsigned / 0: HI0 = sext32($2), LO0 = -1 (`muldiv.expected` line 46)
                asm_special(2, 0, 0, 0, 0x1B),
            ],
        );

        let expected_prod = 100_000i64 * -300_000i64;
        cpu.step(&mut bus);
        assert_eq!(cpu.gpr_i64(8), i64::from(expected_prod as i32));
        assert_eq!(cpu.lo.lo_i64(), i64::from(expected_prod as i32));
        assert_eq!(cpu.hi.lo_i64(), i64::from((expected_prod >> 32) as i32));
        assert_eq!(cpu.hi.hi_u64(), hi1_sentinel);
        assert_eq!(cpu.lo.hi_u64(), lo1_sentinel);

        cpu.step(&mut bus);
        assert_eq!(cpu.hi.lo_i64(), 100_000);
        assert_eq!(cpu.lo.lo_i64(), -1);

        cpu.step(&mut bus);
        assert_eq!(cpu.hi.lo_i64(), -300_000);
        assert_eq!(cpu.lo.lo_i64(), 1);

        cpu.step(&mut bus);
        assert_eq!(cpu.hi.lo_i64(), 0);
        assert_eq!(cpu.lo.lo_u64(), 0xFFFF_FFFF_8000_0000);

        cpu.step(&mut bus);
        assert_eq!(cpu.hi.lo_i64(), -300_000);
        assert_eq!(cpu.lo.lo_u64(), 0xFFFF_FFFF_FFFF_FFFF);
        assert_eq!(cpu.hi.hi_u64(), hi1_sentinel);
        assert_eq!(cpu.lo.hi_u64(), lo1_sentinel);
    }

    #[test]
    fn ee_branches_jumps_jalr_clobber_and_branch_likely_nullification() {
        let mut cpu = EeCpuState::new();
        let mut bus = Bus::new();

        // Set $t0 (reg 8) = 0x0010_0010 (target of jalr $t0, $t0).
        cpu.set_gpr_sext32(8, 0x0010_0010);

        load_program(
            &mut cpu,
            &mut bus,
            0x0010_0000,
            &[
                // 0x0010_0000: jalr $t0, $t0 -> jumps to old $t0 (0x0010_0010) and sets $t0 = 0x0010_0008 (`branchdelay.cpp`)
                asm_special(8, 0, 8, 0, 0x09),
                // 0x0010_0004: ori $t1, $zero, 0xAA (delay slot executes!)
                asm_itype(0x0D, 0, 9, 0x00AA),
                // 0x0010_0008: ori $t1, $zero, 0xBB (skipped)
                asm_itype(0x0D, 0, 9, 0x00BB),
                // 0x0010_000C: nop
                0,
                // 0x0010_0010: beql $t1, $zero, +4 (not taken -> nullifies delay slot at 0x0010_0014!)
                asm_itype(0x14, 9, 0, 4),
                // 0x0010_0014: ori $t2, $zero, 0xFF (nullified!)
                asm_itype(0x0D, 0, 10, 0x00FF),
                // 0x0010_0018: ori $t2, $zero, 0x42 (executed!)
                asm_itype(0x0D, 0, 10, 0x0042),
            ],
        );

        // Execute jalr $t0, $t0
        cpu.step(&mut bus);
        assert_eq!(cpu.gpr_u64(8), 0x0010_0008);
        assert_eq!(cpu.pc, 0x0010_0004);
        assert!(cpu.in_delay_slot);

        // Execute delay slot (ori $t1, $zero, 0xAA) -> jumps to 0x0010_0010
        cpu.step(&mut bus);
        assert_eq!(cpu.gpr_u64(9), 0xAA);
        assert_eq!(cpu.pc, 0x0010_0010);
        assert!(!cpu.in_delay_slot);

        // Execute beql (not taken) -> nullifies 0x0010_0014 and lands on 0x0010_0018
        cpu.step(&mut bus);
        assert_eq!(cpu.pc, 0x0010_0018);
        assert!(!cpu.in_delay_slot);

        // Execute 0x0010_0018
        cpu.step(&mut bus);
        assert_eq!(cpu.gpr_u64(10), 0x42);
    }

    #[test]
    fn ee_loads_stores_lq_sq_and_unaligned_lwl_lwr_ldl_ldr_swl_swr_sdl_sdr() {
        let mut cpu = EeCpuState::new();
        let mut bus = Bus::new();

        // Store C_PATTERN[1] from `ps2autotests/tests/cpu/ee/lsu.cpp` at 0x0010_1000:
        // {0x23456789, 0xABCDEF01, 0xBEEFDEAD, 0xC0DEC0DE}
        let pattern = Reg128::from_u32x4(0x2345_6789, 0xABCD_EF01, 0xBEEF_DEAD, 0xC0DE_C0DE);
        bus.write128(0x0010_1000, pattern);

        // Base address in $s0 (reg 16) = 0x0010_1000.
        cpu.set_gpr_sext32(16, 0x0010_1000);
        // Seed $t0 (reg 8) with C_GARBAGE1 = {0x1337, 0x1338, 0x1339, 0x133A}.
        let garbage = Reg128::from_u32x4(0x0000_1337, 0x0000_1338, 0x0000_1339, 0x0000_133A);
        cpu.set_gpr_128(8, garbage);
        cpu.set_gpr_128(9, garbage);

        load_program(
            &mut cpu,
            &mut bus,
            0x0010_0000,
            &[
                // lwr $t0, 1($s0) -> `lsu.expected` line 79: 0000133a 00001339 00001338 00234567
                asm_itype(0x26, 16, 8, 1),
                // lwl $t1, 0($s0) -> `lsu.expected` line 76: 0000133a 00001339 ffffffff 89001337
                asm_itype(0x22, 16, 9, 0),
                // lwr $t1, 3($s0) -> `lsu.expected` line 80: 0000133a 00001339 ffffffff 89001323
                asm_itype(0x26, 16, 9, 3),
                // lq $t2, 11($s0) -> `lsu.expected` line 97: masks low 4 bits, loads full 128-bit pattern
                asm_itype(0x1E, 16, 10, 11),
                // sq $t2, 0x107($s0) -> masks low 4 bits, stores full 128-bit pattern at 0x0010_1100
                asm_itype(0x1F, 16, 10, 0x0107),
            ],
        );

        cpu.step(&mut bus);
        assert_eq!(
            cpu.gpr_128(8),
            Reg128::from_u32x4(0x0023_4567, 0x0000_1338, 0x0000_1339, 0x0000_133A)
        );

        cpu.step(&mut bus);
        assert_eq!(
            cpu.gpr_128(9),
            Reg128::from_u32x4(0x8900_1337, 0xFFFF_FFFF, 0x0000_1339, 0x0000_133A)
        );

        cpu.step(&mut bus);
        assert_eq!(
            cpu.gpr_128(9),
            Reg128::from_u32x4(0x8900_1323, 0xFFFF_FFFF, 0x0000_1339, 0x0000_133A)
        );

        cpu.step(&mut bus);
        assert_eq!(cpu.gpr_128(10), pattern);

        cpu.step(&mut bus);
        assert_eq!(bus.read128(0x0010_1100), pattern);
    }

    #[test]
    fn ee_cop0_delay_slot_exception_eret_and_timer_interrupt() {
        let mut cpu = EeCpuState::new();
        let mut bus = Bus::new();

        // Clear BEV and EXL so Level 1 exceptions jump to 0x8000_0180 (common) and 0x8000_0200 (interrupt).
        cpu.cop0_regs[cop0_reg::STATUS] = status_bits::CU0 | status_bits::IE | status_bits::IM_INT0;

        load_program(
            &mut cpu,
            &mut bus,
            0x0010_0000,
            &[
                // 0x0010_0000: beq $zero, $zero, +4 (branch to 0x0010_0014)
                asm_itype(0x04, 0, 0, 4),
                // 0x0010_0004: syscall (in branch delay slot -> EPC must be 0x0010_0000 and Cause.BD = 1!)
                asm_special(0, 0, 0, 0, 0x0C),
            ],
        );

        // Place exception handler at 0x8000_0180: advance EPC by 8 (skipping branch + syscall) and ERET.
        let handler = [
            // mfc0 $k0 (26), EPC (14)
            asm_itype(0x10, 0x00, 26, (14 << 11) as u16),
            // addiu $k0, $k0, 8
            asm_itype(0x09, 26, 26, 8),
            // mtc0 $k0 (26), EPC (14)
            asm_itype(0x10, 0x04, 26, (14 << 11) as u16),
            // ei
            0x4200_0038,
            // eret
            0x4200_0018,
        ];
        for (i, &w) in handler.iter().enumerate() {
            bus.write32(0x8000_0180 + (i as u32) * 4, w);
        }

        // Step 1: beq
        cpu.step(&mut bus);
        assert_eq!(cpu.pc, 0x0010_0004);
        assert!(cpu.in_delay_slot);

        // Step 2: syscall in delay slot -> vectors to 0x8000_0180 with EPC = 0x0010_0000 and BD = 1
        cpu.step(&mut bus);
        assert_eq!(cpu.pc, 0x8000_0180);
        assert_eq!(cpu.cop0_regs[cop0_reg::EPC], 0x0010_0000);
        assert_ne!(cpu.cop0_regs[cop0_reg::CAUSE] & cause_bits::BD, 0);
        assert_ne!(cpu.cop0_regs[cop0_reg::STATUS] & status_bits::EXL, 0);

        // Step 3..7: run exception handler through ERET -> returns to 0x0010_0008 with EXL = 0 and EIE = 1
        for _ in 0..5 {
            cpu.step(&mut bus);
        }
        assert_eq!(cpu.pc, 0x0010_0008);
        assert_eq!(cpu.cop0_regs[cop0_reg::STATUS] & status_bits::EXL, 0);
        assert_ne!(cpu.cop0_regs[cop0_reg::STATUS] & status_bits::EIE, 0);

        // Now configure EE Timer 0 (COMP = 1, BUSCLK = 2 EE cycles, CUE = 1, CMPE = 1) and unmask TIM0 in INTC_MASK.
        bus.write32(0x1000_F010, IntcFlags::TIM0.bits());
        bus.write32(0x1000_0020, 1);
        bus.write32(0x1000_0010, mode_bits::CUE | mode_bits::CMPE);

        // Place nops at 0x0010_0008..0x0010_0014. After 2 steps (2 EE cycles = 1 BUSCLK), Timer 0 reaches COMP=1,
        // raising INTC.TIM0, and on the next step CPU vectors to 0x8000_0200 (Level 1 Interrupt vector).
        cpu.step(&mut bus);
        cpu.step(&mut bus);
        assert!(bus.intc.int0_pending());

        cpu.step(&mut bus);
        assert_eq!(cpu.pc, 0x8000_0200);
        assert_eq!(
            (cpu.cop0_regs[cop0_reg::CAUSE] & cause_bits::EXCCODE_MASK) >> 2,
            Level1ExceptionCode::Interrupt as u32
        );
    }

    #[test]
    fn ee_cop0_performance_counter_pccr_pcr0_pcr1_specifiers_and_counting() {
        let mut cpu = EeCpuState::new();
        let mut bus = Bus::new();

        // Values matching `local/ps2autotests/tests/cpu/ee_cop0/performance.cpp` & `performance.expected`:
        cpu.set_gpr_sext32(4, 0x7FFF_FFFFu32 as i32); // $a0 = 0x7FFF_FFFF
        cpu.set_gpr_sext32(5, 4); // $a1 = 4
        cpu.set_gpr_sext32(6, 5); // $a2 = 5
                                  // PCCR_CTE (1 << 31) | PCCR_EXL0..U0 (0x1E) | PCCR_EVENT0_PROCESSOR_CYCLE (1 << 5) = 0x8000_003E
        cpu.set_gpr_sext32(7, 0x8000_003Eu32 as i32);

        load_program(
            &mut cpu,
            &mut bus,
            0x0010_0000,
            &[
                // mtps $a0, 0 (0x4084_C800) -> PCCR = 0x7FFF_FFFF & 0x800F_FBFE = 0x000F_FBFE (`performance.expected` line 4)
                0x4084_C800,
                // mfps $v0, 31 (0x4002_C83E) -> reads PCCR for any specifier (`performance.expected` line 7)
                0x4002_C83E,
                // mtps $zero, 15 (0x4080_C81E) -> non-zero specifier is a no-op (`performance.expected` line 8)
                0x4080_C81E,
                // mtpc $a1, 30 (0x4085_C83D) -> even specifier writes PCR0 = 4 (`performance.expected` line 6)
                0x4085_C83D,
                // mtpc $a2, 31 (0x4086_C83F) -> odd specifier writes PCR1 = 5 (`performance.expected` line 6)
                0x4086_C83F,
                // mfpc $v1, 2 (0x4003_C805) -> even specifier reads PCR0 = 4
                0x4003_C805,
                // mfpc $t0, 3 (0x4008_C807) -> odd specifier reads PCR1 = 5
                0x4008_C807,
                // mtps $a3, 0 (0x4087_C800) -> enable CTE + PCR0 processor cycles (`performance.expected` line 9)
                0x4087_C800,
                // nop (advances PCR0 by 1 while PCR1 stays unchanged)
                0x0000_0000,
            ],
        );

        // Step 1: mtps $a0, 0
        cpu.step(&mut bus);
        assert_eq!(cpu.cop0_pccr, 0x000F_FBFE);

        // Step 2: mfps $v0, 31
        cpu.step(&mut bus);
        assert_eq!(cpu.gpr_u32(2), 0x000F_FBFE);

        // Step 3: mtps $zero, 15 (no-op)
        cpu.step(&mut bus);
        assert_eq!(cpu.cop0_pccr, 0x000F_FBFE);

        // Step 4..7: mtpc / mfpc even/odd specifiers
        for _ in 0..4 {
            cpu.step(&mut bus);
        }
        assert_eq!(cpu.gpr_u32(3), 4);
        assert_eq!(cpu.gpr_u32(8), 5);

        // Step 8: mtps $a3, 0 (enables PCR0 cycle counting; this step itself increments PCR0 from 4 -> 5)
        cpu.step(&mut bus);
        assert_eq!(cpu.cop0_pcr[0], 5);
        assert_eq!(cpu.cop0_pcr[1], 5);

        // Step 9: nop (increments PCR0 from 5 -> 6, PCR1 unchanged at 5)
        cpu.step(&mut bus);
        assert_eq!(cpu.cop0_pcr[0], 6);
        assert_eq!(cpu.cop0_pcr[1], 5);
    }

    #[test]
    fn ee_cache_op_tracks_icache_invalidation_only() {
        let mut cpu = EeCpuState::new();
        let mut bus = Bus::new();
        cpu.set_gpr_sext32(4, 0x0010_0000);

        load_program(
            &mut cpu,
            &mut bus,
            0x0010_0000,
            &[
                // cache 0x14 (DXWBIN), 0($a0) -> D-cache only, must NOT bump I-cache epoch
                asm_itype(0x2F, 4, 0x14, 0),
                // cache 0x18 (DHWBIN), 0x40($a0) -> D-cache only
                asm_itype(0x2F, 4, 0x18, 0x40),
                // cache 0x07 (IXIN), 0x80($a0) -> I-cache index invalidate
                asm_itype(0x2F, 4, 0x07, 0x80),
                // cache 0x0B (IHIN), 0xC0($a0) -> I-cache hit invalidate
                asm_itype(0x2F, 4, 0x0B, 0xC0),
                // cache 0x0C (BFH), 0($a0) -> BTAC flush
                asm_itype(0x2F, 4, 0x0C, 0),
            ],
        );

        cpu.step(&mut bus);
        cpu.step(&mut bus);
        assert_eq!(bus.icache_invalidate_epoch, 0);

        cpu.step(&mut bus);
        assert_eq!(bus.icache_invalidate_epoch, 1);
        assert_eq!(bus.last_icache_invalidate, (0x0010_0080, 0x07));

        cpu.step(&mut bus);
        assert_eq!(bus.icache_invalidate_epoch, 2);
        assert_eq!(bus.last_icache_invalidate, (0x0010_00C0, 0x0B));

        cpu.step(&mut bus);
        assert_eq!(bus.icache_invalidate_epoch, 3);
        assert_eq!(bus.last_icache_invalidate, (0x0010_0000, 0x0C));
    }

    #[test]
    fn ee_run_batch_delivers_timer_and_ei_interrupts_on_exact_cycle() {
        let mut cpu = EeCpuState::new();
        let mut bus = Bus::new();

        // Enable IE + EIE + IM_INT0 (BEV=0, EXL=0, ERL=0) so IRQ vectors to 0x8000_0200.
        cpu.cop0_regs[cop0_reg::STATUS] =
            status_bits::CU0 | status_bits::IE | status_bits::EIE | status_bits::IM_INT0;

        // Place 20 NOPs at 0x0010_0000 and an ERET at 0x8000_0200.
        let nops = [0u32; 20];
        load_program(&mut cpu, &mut bus, 0x0010_0000, &nops);
        bus.write32(0x8000_0200, 0x0000_0000);

        // Configure Timer 0 for COMP=5 (10 EE cycles on BUSCLK) + INTC_MASK.TIM0.
        bus.write32(0x1000_F010, IntcFlags::TIM0.bits());
        bus.write32(0x1000_0020, 5);
        bus.write32(0x1000_0010, mode_bits::CUE | mode_bits::CMPE);

        // A single `run_batch(..., 11)` must run 10 NOPs (reaching cycle 10 where Timer 0 fires)
        // and immediately service the interrupt on cycle 11 -> PC = 0x8000_0200, EPC = 0x0010_0028!
        let ran = cpu.run_batch(&mut bus, 11);
        assert_eq!(ran, 11);
        assert_eq!(bus.scheduler.current_ee_cycle, 11);
        assert_eq!(cpu.pc, 0x8000_0200);
        assert_eq!(cpu.cop0_regs[cop0_reg::EPC], 0x0010_0028);

        // Also test immediate IRQ re-check right after `EI` inside a single `run_batch` call:
        cpu.cop0_regs[cop0_reg::STATUS] = status_bits::CU0 | status_bits::IE | status_bits::IM_INT0;
        // TIM0 is still pending in INTC_STAT; place `EI; NOP; NOP` at 0x0010_0100.
        load_program(
            &mut cpu,
            &mut bus,
            0x0010_0100,
            &[0x4200_0038, 0x0000_0000, 0x0000_0000],
        );
        let ran2 = cpu.run_batch(&mut bus, 2);
        assert_eq!(ran2, 2);
        assert_eq!(cpu.pc, 0x8000_0200);
        assert_eq!(cpu.cop0_regs[cop0_reg::EPC], 0x0010_0104);
    }

    #[test]
    fn eeload_fast_boot_patches_argv_table_once_and_rejects_bad_crt0() {
        let install_eeload_crt0 =
            |bus: &mut Bus, args_lo: u16, main_pc: u32, s4_lo: u16, slot_idx: u32| {
                // SetupThread $a3 pair (0x0008_2040 / 0x0008_2054).
                bus.write32(0x0008_2040, 0x3C07_0009);
                bus.write32(0x0008_2054, 0x24E7_0000 | u32::from(args_lo));
                let crt0 = [
                    0x2403_003D,                                  // 0x7C: addiu $v1, $zero, 0x3D
                    0x0000_000C,                                  // 0x80: syscall (SetupHeap)
                    0x0C02_0E28,                                  // 0x84: jal FlushCache
                    0x0000_202D,                                  // 0x88: daddu $a0, $zero, $zero
                    0x4200_0038,                                  // 0x8C: ei
                    0x3C02_0009,                                  // 0x90: lui $v0, 0x0009
                    0x2442_0000 | u32::from(args_lo),             // 0x94: addiu $v0, $v0, args_lo
                    0x8C44_0000,                                  // 0x98: lw $a0, 0($v0)
                    0x0C00_0000 | ((main_pc >> 2) & 0x03FF_FFFF), // 0x9C: jal main
                    0x2445_0004,                                  // 0xA0: addiu $a1, $v0, 4
                ];
                for (i, &w) in crt0.iter().enumerate() {
                    bus.write32(0x0008_207C + (i as u32) * 4, w);
                }
                bus.write32(main_pc, 0x3C14_0009);
                bus.write32(main_pc + 4, 0x2694_0000 | u32::from(s4_lo));
                let s4_addr = 0x0009_0000u32.wrapping_add(((s4_lo as i16) as i32) as u32);
                let osdsys_str = s4_addr + 0x80;
                for (i, &b) in b"rom0:OSDSYS\0".iter().enumerate() {
                    bus.write8(osdsys_str + i as u32, b);
                }
                bus.write32(s4_addr + slot_idx * 4, osdsys_str);
                s4_addr + slot_idx * 4
            };

        let read_cstr = |b: &mut Bus, addr: u32| -> String {
            let mut out = Vec::new();
            for off in 0..64u32 {
                let c = b.read8(addr + off);
                if c == 0 {
                    break;
                }
                out.push(c);
            }
            String::from_utf8(out).expect("ascii")
        };

        // 1. Valid CRT0 with negative signed addiu offsets (`scph10000`: _args=0x0008_BE00, s4[0]=0x0008_9500).
        let mut cpu = EeCpuState::new();
        let mut bus = Bus::new();
        let slot_addr = install_eeload_crt0(&mut bus, 0xBE00, 0x0008_2220, 0x9500, 0);
        bus.write32(0x0008_BE00, 0); // cold-boot argc = 0 (kept unchanged!)
        bus.enable_fast_boot(
            "cdrom0:\\TEST.ELF;1",
            "",
            0x0008_BE00,
            0x0008_2220,
            slot_addr,
        )
        .expect("enable fast_boot");
        cpu.pc = 0x0008_207C;
        cpu.next_pc = 0x0008_2080;
        cpu.run_batch(&mut bus, 2);
        assert!(bus.pending_fast_boot_error.is_none());
        let fb = bus.fast_boot.as_ref().expect("fast_boot state");
        assert!(fb.triggered);
        assert_eq!(fb.patched_args_addr, Some(0x0008_BE00));
        assert_eq!(fb.patched_main_pc, Some(0x0008_2220));
        assert_eq!(fb.patched_slot_addr, Some(slot_addr));
        assert_eq!(
            bus.read32(0x0008_BE00),
            0,
            "argc stays 0 for retail cold boot"
        );
        let patched_ptr = bus.read32(slot_addr);
        assert_eq!(patched_ptr, 0x0008_BE44);
        assert_eq!(read_cstr(&mut bus, patched_ptr), "cdrom0:\\TEST.ELF;1");

        // 2. Warm `LoadExecPS2` invocation (`argc >= 2`) leaves `$s4` untouched.
        let mut cpu2 = EeCpuState::new();
        let mut bus2 = Bus::new();
        let slot2 = install_eeload_crt0(&mut bus2, 0x3280, 0x0008_2388, 0xFF88, 1);
        let orig_ptr = bus2.read32(slot2);
        bus2.write32(0x0009_3280, 2);
        bus2.enable_fast_boot("cdrom0:\\TEST.ELF;1", "", 0x0009_3280, 0x0008_2388, slot2)
            .expect("enable fast_boot");
        cpu2.pc = 0x0008_207C;
        cpu2.next_pc = 0x0008_2080;
        cpu2.run_batch(&mut bus2, 2);
        assert!(bus2.pending_fast_boot_error.is_none());
        assert!(!bus2.fast_boot.as_ref().unwrap().triggered);
        assert_eq!(bus2.read32(slot2), orig_ptr);

        // 3. Corrupted CRT0 opcode triggers explicit pending_fast_boot_error (no silent fallback).
        let mut cpu3 = EeCpuState::new();
        let mut bus3 = Bus::new();
        let _ = install_eeload_crt0(&mut bus3, 0x3280, 0x0008_2388, 0xFF88, 1);
        bus3.write32(0x0008_2098, 0x0000_0000); // break `lw $a0, 0($v0)`
        bus3.enable_fast_boot("cdrom0:\\TEST.ELF;1", "", 0, 0, 0)
            .expect("enable fast_boot");
        cpu3.pc = 0x0008_207C;
        cpu3.next_pc = 0x0008_2080;
        cpu3.run_batch(&mut bus3, 2);
        assert!(
            bus3.pending_fast_boot_error
                .as_deref()
                .is_some_and(|e| e.contains("0x00082098")),
            "expected explicit CRT0 mismatch error, got {:?}",
            bus3.pending_fast_boot_error
        );
    }
}

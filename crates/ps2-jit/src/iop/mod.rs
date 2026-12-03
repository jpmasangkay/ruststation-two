//! R3000A I/O Processor (`IOP`) x86-64 Basic-Block Dynamic Recompiler (`IopJit`).
//!
//! Features:
//! - Strictly W^X `DualMappedSlab` code cache (`8 MiB` cap) + 4,096-entry L1 direct-mapped LUT
//!   + lazy-on-2nd-visit direct block linking + inline `JR`/`JALR` L1 dispatch.
//! - Static + boundary R3000A 1-instruction load delay slot handling (`LB`/`LBU`/`LH`/`LHU`/`LW`/
//!   `LWL`/`LWR`/`MFC0`, overwrite cancellation, back-to-back `LWL`/`LWR` merge, branch-delay load).
//! - Zero-overhead `COP0.SR.IsC` (bit 16) gating and branch-in-delay-slot single-step fallback.
//! - Direct 2 MiB IOP RAM + 4 MiB BIOS ROM fast paths + 256-byte IOP RAM SMC coherence (both
//!   inline IOP stores and external EE/IOP-DMA `Bus::iop_smc_dirty_bitmap` writes).
//! - Clean `.irx` HLE import stub interception (`IopJit::run_batch_hle`) and coupled BIOS execution
//!   (`IopJit::run_batch_coupled`).

#[cfg(target_arch = "x86_64")]
pub mod cache;
#[cfg(target_arch = "x86_64")]
pub mod decoder;
#[cfg(target_arch = "x86_64")]
pub mod helpers;
#[cfg(target_arch = "x86_64")]
pub mod x64;

use ps2_core::bus::Bus;
use ps2_core::iop::hle::IopHleState;
#[cfg(target_arch = "x86_64")]
use ps2_core::iop::IOP_HLE_EXIT_RA;
use ps2_core::iop::{IopCpuState, IopStepResult};

use crate::JitError;
#[cfg(target_arch = "x86_64")]
pub use cache::{CompiledIopBlock, IopCodeCache};

/// Runtime telemetry counters for `IopJit`.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct IopJitStats {
    pub blocks_compiled: u64,
    pub blocks_executed: u64,
    pub smc_invalidations: u64,
    pub cache_resets: u64,
    pub bytes_emitted: u64,
    pub links_patched: u64,
    pub links_unlinked: u64,
    /// Cumulative host wall time spent in `IopJit::compile_block` (populated only when enabled).
    pub compile_ns: u64,
}

/// R3000A IOP x86-64 Basic-Block Dynamic Recompiler runtime.
#[cfg(target_arch = "x86_64")]
pub struct IopJit {
    cache: IopCodeCache,
    trampoline: Option<x64::IopTrampoline>,
    last_hle_mode: bool,
    profile_compile_time: bool,
}

#[cfg(target_arch = "x86_64")]
impl IopJit {
    /// Initialize a new [`IopJit`] instance on `x86_64`.
    pub fn new() -> Result<Self, JitError> {
        let trampoline = match x64::IopTrampoline::try_new() {
            Ok(t) => Some(t),
            Err(err) => {
                tracing::warn!(%err, "IopJit trampoline allocation failed; falling back to interpreter");
                None
            }
        };
        Ok(Self {
            cache: IopCodeCache::new(),
            trampoline,
            last_hle_mode: false,
            profile_compile_time: false,
        })
    }

    /// Enable or disable opt-in wall-time profiling around cold `compile_block` invocations.
    #[inline]
    pub fn set_profile_compile_time(&mut self, enable: bool) {
        self.profile_compile_time = enable;
    }

    #[inline]
    pub const fn stats(&self) -> IopJitStats {
        self.cache.stats
    }

    #[inline]
    pub fn is_native_active(&self) -> bool {
        self.trampoline.is_some()
    }

    pub fn invalidate_all(&mut self) {
        self.cache.invalidate_all();
    }

    #[inline]
    fn sync_coherence(&mut self, bus: &mut Bus, hle_mode: bool) {
        if self.last_hle_mode != hle_mode {
            self.cache.invalidate_all();
            self.last_hle_mode = hle_mode;
        }
        if bus.has_iop_smc_dirty_granules() {
            bus.drain_iop_smc_dirty_granules(|granule_idx| {
                self.cache.invalidate_iop_granule(granule_idx);
            });
        }
    }

    fn compile_block(&mut self, bus: &Bus, pc: u32, hle_mode: bool) -> Option<CompiledIopBlock> {
        let t0 = self.profile_compile_time.then(std::time::Instant::now);
        let res = self.compile_block_inner(bus, pc, hle_mode);
        if let Some(start) = t0 {
            self.cache.stats.compile_ns = self
                .cache
                .stats
                .compile_ns
                .saturating_add(start.elapsed().as_nanos() as u64);
        }
        res
    }

    fn compile_block_inner(
        &mut self,
        bus: &Bus,
        pc: u32,
        hle_mode: bool,
    ) -> Option<CompiledIopBlock> {
        let decoded = decoder::decode_iop_block(bus, pc, hle_mode)?;
        let emitted = match x64::emit::emit_iop_block(&decoded, hle_mode) {
            Ok(e) => e,
            Err(err) => {
                tracing::warn!(pc = format_args!("0x{pc:08X}"), %err, "IopJit emit failed");
                return None;
            }
        };
        match self.cache.insert_block(
            decoded.entry_pc,
            decoded.ram_phys_addr,
            decoded.guest_byte_len,
            decoded.max_insns,
            &emitted.code,
            &emitted.link_sites,
        ) {
            Ok(block) => Some(block),
            Err(err) => {
                tracing::warn!(pc = format_args!("0x{pc:08X}"), %err, "IopJit cache insert failed");
                None
            }
        }
    }

    /// Run a native x86-64 IOP sub-batch for up to `budget` IOP cycles (coupled LLE or HLE mode).
    /// Returns the exact number of IOP cycles executed natively (may be `0` if the current PC must
    /// run via single-step interpreter).
    fn run_native_window(
        &mut self,
        iop: &mut IopCpuState,
        bus: &mut Bus,
        budget: u32,
        hle_mode: bool,
    ) -> u32 {
        if budget == 0 {
            return 0;
        }
        self.sync_coherence(bus, hle_mode);

        // Gate native execution cleanly on standard entry invariants.
        if iop.in_delay_slot
            || iop.pending_load_reg != 0
            || (iop.cop0.status & (1 << 16)) != 0
            || (iop.pc & 3) != 0
        {
            return 0;
        }

        iop.cycle_countdown = budget as i32;
        iop.batch_break = false;

        while iop.cycle_countdown > 0 && !iop.batch_break {
            if bus.has_iop_smc_dirty_granules() {
                self.sync_coherence(bus, hle_mode);
            }
            if iop.in_delay_slot
                || iop.pending_load_reg != 0
                || (iop.cop0.status & (1 << 16)) != 0
                || (iop.pc & 3) != 0
            {
                break;
            }

            let cur_pc = iop.pc;
            let entry_block = if let Some(b) = self.cache.lookup_and_fill_l1(cur_pc) {
                b
            } else if iop.cycle_countdown < 8 {
                // Avoid compiling orphan mid-block tail entries on the last few cycles of a
                // 32-cycle `IopTimeslice`; let the exact interpreter finish the short tail.
                break;
            } else if let Some(b) = self.compile_block(bus, cur_pc, hle_mode) {
                b
            } else {
                break;
            };

            if iop.cycle_countdown < i32::from(entry_block.max_insns) {
                break;
            }

            self.cache.flush_dirty_icache();

            let Some(ref trampoline) = self.trampoline else {
                break;
            };
            let args = x64::IopDispatchArgs {
                iop_ram_ptr: bus.iop_ram_mut_ptr(),
                bios_rom_ptr: bus.bios_ptr(),
                smc_bitmap_ptr: self.cache.code_granule_bitmap_ptr(),
                l1_table_ptr: self.cache.l1_table_ptr(),
            };

            // SAFETY: Every L1 entry and patched direct link points into a live W^X slab owned by
            // `self.cache`; `iop` and `bus` are exclusively borrowed; `args` buffers stay valid
            // across the call.
            let dispatch_ret = unsafe { trampoline.run_l1_loop(iop, bus, &args) };
            let executed_here = dispatch_ret & 0x3FFF_FFFF;
            self.cache.stats.blocks_executed += executed_here;

            if (dispatch_ret & 0x8000_0000) != 0 {
                let src_pc = (dispatch_ret >> 32) as u32;
                let _ = self.cache.try_link_existing(src_pc, iop.pc);
            } else if (dispatch_ret & 0x4000_0000) != 0 {
                let granule_idx = (dispatch_ret >> 32) as u32;
                let _ = self.cache.invalidate_iop_granule(granule_idx);
            }
        }

        (budget as i32 - iop.cycle_countdown).max(0) as u32
    }

    /// Execute up to `iop_cycles` R3000A instructions in coupled `(EE + IOP)` LLE mode with exact
    /// cycle, register, and interrupt parity against [`IopCpuState::run_batch_coupled`].
    pub fn run_batch_coupled(
        &mut self,
        iop: &mut IopCpuState,
        bus: &mut Bus,
        iop_cycles: u32,
    ) -> (u32, u32, IopStepResult) {
        if self.trampoline.is_none() || iop_cycles == 0 {
            return iop.run_batch_coupled(bus, iop_cycles);
        }

        let mut total_ran = 0u32;
        while total_ran < iop_cycles {
            iop.sync_intc_cause(bus);
            if iop.cop0.is_interrupt_pending() {
                let pc_before = iop.pc;
                let res = iop.step_coupled(bus);
                total_ran += 1;
                if res != IopStepResult::Continue {
                    return (total_ran, pc_before, res);
                }
                continue;
            }

            let remaining = iop_cycles - total_ran;
            let ran_native = self.run_native_window(iop, bus, remaining, false);
            total_ran += ran_native;

            if let Some(reg_err) = bus.pending_iop_mmio_error.take() {
                return (
                    total_ran,
                    iop.last_error_pc,
                    IopStepResult::UnimplementedRegister(reg_err),
                );
            }

            if ran_native == 0 && total_ran < iop_cycles {
                let pc_before = iop.pc;
                let res = iop.step_coupled(bus);
                total_ran += 1;
                if res != IopStepResult::Continue {
                    return (total_ran, pc_before, res);
                }
            }
        }

        (total_ran, iop.pc, IopStepResult::Continue)
    }

    /// Execute up to `max_iop_cycles` in standalone `.irx` HLE mode (`ps2-autotest`) with exact
    /// cycle, register, `scheduler.current_ee_cycle`, and `stdout` parity against
    /// [`IopCpuState::step_hle`].
    ///
    /// Note: returns `(loop_steps_or_iop_cycles, result)` matching `run_irx_bytes` accounting
    /// (where each `step_hle` call counts as 1 loop iteration and advances `bus.step_timers(8)`
    /// on non-idle instruction execution).
    pub fn run_batch_hle(
        &mut self,
        iop: &mut IopCpuState,
        bus: &mut Bus,
        hle: &mut IopHleState,
        max_steps: u32,
    ) -> (u32, IopStepResult) {
        if self.trampoline.is_none() || max_steps == 0 {
            let mut ran = 0u32;
            while ran < max_steps {
                let res = iop.step_hle(bus, hle);
                if matches!(res, IopStepResult::Exited(_)) {
                    return (ran, res);
                }
                ran += 1;
                if res != IopStepResult::Continue {
                    return (ran, res);
                }
            }
            return (ran, IopStepResult::Continue);
        }

        let mut total_steps = 0u32;
        while total_steps < max_steps {
            if hle.exited {
                return (total_steps, IopStepResult::Exited(hle.exit_code));
            }
            if hle.check_sentinel_return(iop) {
                if hle.exited {
                    return (total_steps, IopStepResult::Exited(hle.exit_code));
                }
                total_steps += 1;
                continue;
            }

            hle.wake_expired_delays(iop, bus.scheduler.current_ee_cycle);
            if hle.try_dispatch_hle_irq(iop, bus) {
                total_steps += 1;
                continue;
            }

            if hle.is_idle() || iop.pc == IOP_HLE_EXIT_RA {
                let res = iop.step_hle(bus, hle);
                if matches!(res, IopStepResult::Exited(_)) {
                    return (total_steps, res);
                }
                total_steps += 1;
                if res != IopStepResult::Continue {
                    return (total_steps, res);
                }
                continue;
            }

            // Compute safe IOP cycle budget before the earliest central Scheduler event or
            // HLE delayed-thread deadline (`1` IOP cycle = `8` EE cycles).
            let now = bus.scheduler.current_ee_cycle;
            let next_hw = bus.scheduler.next_event_cycle;
            let next_target = match hle.next_delay_ee_cycle() {
                Some(d) => d.min(next_hw),
                None => next_hw,
            };
            let ee_delta = next_target.saturating_sub(now);
            let remaining = max_steps - total_steps;
            let safe_iop_budget = (ee_delta / 8).min(u64::from(remaining)) as u32;

            if safe_iop_budget > 0 {
                let ran_native = self.run_native_window(iop, bus, safe_iop_budget, true);
                if ran_native > 0 {
                    bus.step_timers(ran_native.saturating_mul(8));
                    iop.sync_intc_cause(bus);
                    total_steps += ran_native;
                    if let Some(reg_err) = bus.pending_iop_mmio_error.take() {
                        return (total_steps, IopStepResult::UnimplementedRegister(reg_err));
                    }
                    continue;
                }
            }

            // Fallback: single exact `step_hle` cycle (import stub, MMIO, branch-in-delay-slot,
            // pending load at entry, `IsC == 1`, or `< 1` block before next event).
            let res = iop.step_hle(bus, hle);
            if matches!(res, IopStepResult::Exited(_)) {
                return (total_steps, res);
            }
            total_steps += 1;
            if res != IopStepResult::Continue {
                return (total_steps, res);
            }
        }

        (total_steps, IopStepResult::Continue)
    }
}

/// R3000A IOP dynamic recompiler runtime (unavailable on non-`x86_64` hosts).
#[cfg(not(target_arch = "x86_64"))]
pub struct IopJit {
    _uninhabited: std::convert::Infallible,
}

#[cfg(not(target_arch = "x86_64"))]
impl IopJit {
    /// Returns [`JitError::UnsupportedArchitecture`] on non-`x86_64` hosts (no panic and no
    /// silent interpreter fallback).
    pub fn new() -> Result<Self, JitError> {
        Err(JitError::UnsupportedArchitecture)
    }

    #[inline]
    pub fn set_profile_compile_time(&mut self, _enable: bool) {
        match self._uninhabited {}
    }

    #[inline]
    pub const fn stats(&self) -> IopJitStats {
        match self._uninhabited {}
    }

    #[inline]
    pub fn is_native_active(&self) -> bool {
        match self._uninhabited {}
    }

    pub fn invalidate_all(&mut self) {
        match self._uninhabited {}
    }

    pub fn run_batch_coupled(
        &mut self,
        _iop: &mut IopCpuState,
        _bus: &mut Bus,
        _iop_cycles: u32,
    ) -> (u32, u32, IopStepResult) {
        match self._uninhabited {}
    }

    pub fn run_batch_hle(
        &mut self,
        _iop: &mut IopCpuState,
        _bus: &mut Bus,
        _hle: &mut IopHleState,
        _max_steps: u32,
    ) -> (u32, IopStepResult) {
        match self._uninhabited {}
    }
}

#[cfg(all(test, target_arch = "x86_64"))]
mod tests {
    use super::*;

    const IOP_BASE: u32 = 0x8001_0000;

    fn write_iop_program(bus: &mut Bus, base: u32, words: &[u32]) {
        for (i, &w) in words.iter().enumerate() {
            bus.iop_write32(base.wrapping_add((i as u32) * 4), w);
        }
    }

    fn r_type(rs: u32, rt: u32, rd: u32, sa: u32, funct: u32) -> u32 {
        (rs << 21) | (rt << 16) | (rd << 11) | (sa << 6) | funct
    }

    fn i_type(op: u32, rs: u32, rt: u32, imm: u16) -> u32 {
        (op << 26) | (rs << 21) | (rt << 16) | u32::from(imm)
    }

    fn j_type(op: u32, target_pc: u32) -> u32 {
        (op << 26) | ((target_pc >> 2) & 0x03FF_FFFF)
    }

    fn assert_iop_parity(a: &IopCpuState, b: &IopCpuState, label: &str) {
        assert_eq!(a.gpr, b.gpr, "{label}: gpr mismatch");
        assert_eq!(a.hi, b.hi, "{label}: hi mismatch");
        assert_eq!(a.lo, b.lo, "{label}: lo mismatch");
        assert_eq!(a.pc, b.pc, "{label}: pc mismatch");
        assert_eq!(a.next_pc, b.next_pc, "{label}: next_pc mismatch");
        assert_eq!(
            a.in_delay_slot, b.in_delay_slot,
            "{label}: in_delay_slot mismatch"
        );
        assert_eq!(
            a.pending_load(),
            b.pending_load(),
            "{label}: pending_load mismatch"
        );
        assert_eq!(a.cop0, b.cop0, "{label}: cop0 mismatch");
        assert_eq!(
            a.cycle_count, b.cycle_count,
            "{label}: cycle_count mismatch"
        );
    }

    fn run_coupled_diff(
        program: &[u32],
        init_bus: impl Fn(&mut Bus),
        init_cpu: impl Fn(&mut IopCpuState),
        cycles: u32,
        label: &str,
    ) -> (IopCpuState, Bus, IopJit) {
        let mut bus_i = Bus::new();
        let mut bus_j = Bus::new();
        init_bus(&mut bus_i);
        init_bus(&mut bus_j);
        write_iop_program(&mut bus_i, IOP_BASE, program);
        write_iop_program(&mut bus_j, IOP_BASE, program);

        let mut cpu_i = IopCpuState::new();
        let mut cpu_j = IopCpuState::new();
        cpu_i.set_pc(IOP_BASE);
        cpu_j.set_pc(IOP_BASE);
        init_cpu(&mut cpu_i);
        init_cpu(&mut cpu_j);

        let (ran_i, _, res_i) = cpu_i.run_batch_coupled(&mut bus_i, cycles);
        let mut jit = IopJit::new().expect("x86_64 IopJit init");
        let (ran_j, _, res_j) = jit.run_batch_coupled(&mut cpu_j, &mut bus_j, cycles);
        assert_eq!(ran_i, ran_j, "{label}: ran cycles mismatch");
        assert_eq!(res_i, res_j, "{label}: step result mismatch");
        assert_iop_parity(&cpu_i, &cpu_j, label);
        (cpu_j, bus_j, jit)
    }

    #[test]
    fn iop_jit_load_delay_visibility_and_overwrite_cancellation() {
        // Test:
        // 1) lw $2, 0($4); or $3, $2, $0 -> $3 sees OLD $2 (0xAAAA_0001), next sees NEW $2 (0x1234_5678)
        // 2) lw $5, 0($4); ori $5, $0, 0x7777; addu $6, $5, $0 -> delay overwrite cancels load ($6 == 0x7777)
        // 3) lw $31, 0($4); jal +3; nop -> JAL overwrites $ra and cancels pending load!
        // 4) lw $31, 0($4); bgezal $0, +2; nop -> BGEZAL overwrites $ra and cancels pending load!
        let target_jal = IOP_BASE + 10 * 4;
        let program = [
            i_type(0x23, 4, 2, 0),              // 0: lw $2, 0($4)
            r_type(2, 0, 3, 0, 0x25),           // 1: or $3, $2, $0  (must read OLD $2!)
            r_type(2, 0, 7, 0, 0x21),           // 2: addu $7, $2, $0 (must read NEW $2!)
            i_type(0x23, 4, 5, 0),              // 3: lw $5, 0($4)
            i_type(0x0D, 0, 5, 0x7777),         // 4: ori $5, $0, 0x7777 (cancels load!)
            r_type(5, 0, 6, 0, 0x21),           // 5: addu $6, $5, $0
            i_type(0x23, 4, 31, 0),             // 6: lw $ra, 0($4)
            j_type(0x03, target_jal),           // 7: jal target_jal (cancels load to $ra!)
            0,                                  // 8: nop
            0,                                  // 9: nop (skipped)
            r_type(31, 0, 8, 0, 0x21),          // 10: addu $8, $ra, $0 (must be IOP_BASE + 9*4!)
            i_type(0x23, 4, 31, 0),             // 11: lw $ra, 0($4)
            i_type(0x01, 0, 0x11, 2),           // 12: bgezal $0, +2 (target = 15, cancels load!)
            0,                                  // 13: nop
            0,                                  // 14: nop (skipped)
            r_type(31, 0, 9, 0, 0x21),          // 15: addu $9, $ra, $0 (must be IOP_BASE + 14*4!)
            i_type(0x04, 0, 0, (-1i16) as u16), // 16: beq $0, $0, -1 (spin)
            0,                                  // 17: nop
        ];
        let (cpu, _, jit) = run_coupled_diff(
            &program,
            |bus| bus.iop_write32(0x8002_0000, 0x1234_5678),
            |cpu| {
                cpu.gpr[4] = 0x8002_0000;
                cpu.gpr[2] = 0xAAAA_0001;
            },
            32,
            "load_delay_cancel",
        );
        assert_eq!(cpu.gpr[3], 0xAAAA_0001);
        assert_eq!(cpu.gpr[7], 0x1234_5678);
        assert_eq!(cpu.gpr[6], 0x0000_7777);
        assert_eq!(cpu.gpr[8], IOP_BASE + 9 * 4);
        assert_eq!(cpu.gpr[9], IOP_BASE + 14 * 4);
        if jit.is_native_active() {
            assert!(jit.stats().blocks_compiled > 0);
        }
    }

    #[test]
    fn iop_jit_lwl_lwr_pending_load_merge_and_swl_swr() {
        // Test unaligned LWL+LWR back-to-back merging into PendingLoad + LW->LWL merge + SWL/SWR.
        let program = [
            // Back-to-back LWL then LWR on $2 (offset +3 / +0 -> 0xDDCC_BBAA from 0x1122_3344..0xAABB_CCDD)
            i_type(0x22, 4, 2, 3),    // lwl $2, 3($4)
            i_type(0x26, 4, 2, 0),    // lwr $2, 0($4)
            r_type(2, 0, 3, 0, 0x21), // addu $3, $2, $0 (reads $2 AFTER LWL, BEFORE LWR commits!)
            r_type(2, 0, 5, 0, 0x21), // addu $5, $2, $0 (reads $2 AFTER LWR commits!)
            // LW -> LWL back-to-back on same register $6
            i_type(0x23, 4, 6, 4), // lw $6, 4($4) (pending = 0xAABB_CCDD)
            i_type(0x22, 4, 6, 1), // lwl $6, 1($4) (merges into pending 0xAABB_CCDD!)
            0,                     // nop
            // SWL + SWR unaligned store to 0x8002_0021
            i_type(0x2A, 4, 5, 0x24), // swl $5, 0x24($4)
            i_type(0x2E, 4, 5, 0x21), // swr $5, 0x21($4)
            i_type(0x22, 4, 7, 0x24), // lwl $7, 0x24($4)
            i_type(0x26, 4, 7, 0x21), // lwr $7, 0x21($4)
            0,                        // nop
            i_type(0x04, 0, 0, (-1i16) as u16),
            0,
        ];
        let (cpu, _, _) = run_coupled_diff(
            &program,
            |bus| {
                bus.iop_write32(0x8002_0000, 0x1122_3344);
                bus.iop_write32(0x8002_0004, 0xAABB_CCDD);
            },
            |cpu| {
                cpu.gpr[4] = 0x8002_0000;
                cpu.gpr[2] = 0xCAFE_BABE;
            },
            24,
            "lwl_lwr_swl_swr",
        );
        assert_eq!(cpu.gpr[5], 0x1122_3344);
        assert_eq!(cpu.gpr[7], 0x1122_3344);
    }

    #[test]
    fn iop_jit_mfc0_load_delay_and_isc_isolated_stores() {
        // Test MFC0 1-instruction load delay + COP0.SR.IsC (bit 16) store isolation.
        let program = [
            // mfc0 $2, $12 (COP0.Status)
            (0x10 << 26) | (2 << 16) | (12 << 11),
            r_type(2, 0, 3, 0, 0x21), // addu $3, $2, $0 (OLD $2 = 0x5555_AAAA!)
            r_type(2, 0, 5, 0, 0x21), // addu $5, $2, $0 (NEW $2 = COP0.Status!)
            // Set IsC = 1 (bit 16) via mtc0 $6, $12
            (0x10 << 26) | (0x04 << 21) | (6 << 16) | (12 << 11),
            i_type(0x2B, 4, 7, 0), // sw $7, 0($4) -- MUST BE ISOLATED (ignored!)
            // Clear IsC = 0 via mtc0 $0, $12
            (0x10 << 26) | (0x04 << 21) | (12 << 11),
            i_type(0x23, 4, 8, 0), // lw $8, 0($4) -- must still read 0xDEAD_BEEF!
            0,
            i_type(0x2B, 4, 7, 0), // sw $7, 0($4) -- now writes 0x1111_2222!
            i_type(0x23, 4, 9, 0), // lw $9, 0($4)
            0,
            i_type(0x04, 0, 0, (-1i16) as u16),
            0,
        ];
        let (cpu, mut bus, _) = run_coupled_diff(
            &program,
            |bus| bus.iop_write32(0x8002_0000, 0xDEAD_BEEF),
            |cpu| {
                cpu.gpr[2] = 0x5555_AAAA;
                cpu.gpr[4] = 0x8002_0000;
                cpu.gpr[6] = 1 << 16; // IsC = 1
                cpu.gpr[7] = 0x1111_2222;
            },
            24,
            "mfc0_and_isc",
        );
        assert_eq!(cpu.gpr[3], 0x5555_AAAA);
        assert_eq!(cpu.gpr[5], 0x0040_0000);
        assert_eq!(cpu.gpr[8], 0xDEAD_BEEF);
        assert_eq!(cpu.gpr[9], 0x1111_2222);
        assert_eq!(bus.iop_read32(0x8002_0000), 0x1111_2222);
    }

    #[test]
    fn iop_jit_branch_delay_slot_load_boundary_and_branch_in_delay_slot() {
        // 1) Branch with `lw $2, 0($4)` in delay slot: target's 1st insn sees OLD $2, 2nd sees NEW $2!
        // 2) Branch-in-delay-slot (`beq -> bne -> addiu`) falls back cleanly to exact interpreter!
        let program = [
            i_type(0x04, 0, 0, 2),    // 0: beq $0, $0, +2 -> target = 3
            i_type(0x23, 4, 2, 0),    // 1: delay slot: lw $2, 0($4)
            0,                        // 2: skipped
            r_type(2, 0, 3, 0, 0x21), // 3: addu $3, $2, $0 (must see OLD $2!)
            r_type(2, 0, 5, 0, 0x21), // 4: addu $5, $2, $0 (must see NEW $2!)
            // Branch-in-delay-slot sequence:
            i_type(0x04, 0, 0, 3),      // 5: beq $0, $0, +3 -> target = 9
            i_type(0x05, 0, 4, 4), // 6: delay slot is ANOTHER branch! (bne $0, $4, +4 -> target = 11)
            i_type(0x09, 0, 6, 0x1111), // 7: skipped
            i_type(0x09, 0, 6, 0x2222), // 8: skipped
            i_type(0x09, 0, 7, 0x3333), // 9: executed in 2nd branch's delay slot!
            i_type(0x09, 0, 8, 0x4444), // 10: skipped by 2nd branch!
            i_type(0x09, 0, 9, 0x5555), // 11: final target!
            i_type(0x04, 0, 0, (-1i16) as u16),
            0,
        ];
        let (cpu, _, _) = run_coupled_diff(
            &program,
            |bus| bus.iop_write32(0x8002_0000, 0x9988_7766),
            |cpu| {
                cpu.gpr[4] = 0x8002_0000;
                cpu.gpr[2] = 0x1020_3040;
            },
            24,
            "branch_delay_load_and_nested_branch",
        );
        assert_eq!(cpu.gpr[3], 0x1020_3040);
        assert_eq!(cpu.gpr[5], 0x9988_7766);
        assert_eq!(cpu.gpr[7], 0x3333);
        assert_eq!(cpu.gpr[8], 0);
        assert_eq!(cpu.gpr[9], 0x5555);
    }

    #[test]
    fn iop_jit_smc_inline_and_external_dma_invalidation() {
        // Phase A: inline IOP store overwrites `ori $2, $0, 0x1111` at IOP_BASE+0x100 with `0x2222`.
        let sub_pc = IOP_BASE + 0x100;
        let main_prog = [
            j_type(0x03, sub_pc),     // 0: jal sub (returns $2 = 0x1111)
            0,                        // 1: nop
            r_type(2, 0, 3, 0, 0x21), // 2: addu $3, $2, $0
            i_type(0x2B, 4, 5, 0),    // 3: sw $5, 0($4) -> SMC overwrite of sub_pc!
            j_type(0x03, sub_pc),     // 4: jal sub (must recompile and return $2 = 0x2222!)
            0,                        // 5: nop
            r_type(2, 0, 6, 0, 0x21), // 6: addu $6, $2, $0
            i_type(0x04, 0, 0, (-1i16) as u16),
            0,
        ];
        let sub_prog = [
            i_type(0x0D, 0, 2, 0x1111), // ori $2, $0, 0x1111
            r_type(31, 0, 0, 0, 0x08),  // jr $ra
            0,                          // nop
        ];
        let patched_word = i_type(0x0D, 0, 2, 0x2222);

        let (mut cpu, mut bus, mut jit) = run_coupled_diff(
            &main_prog,
            |bus| write_iop_program(bus, sub_pc, &sub_prog),
            |cpu| {
                cpu.gpr[4] = sub_pc;
                cpu.gpr[5] = patched_word;
            },
            32,
            "iop_inline_smc",
        );
        assert_eq!(cpu.gpr[3], 0x1111);
        assert_eq!(cpu.gpr[6], 0x2222);
        if jit.is_native_active() {
            assert!(jit.stats().smc_invalidations >= 1);
        }

        // Phase B: external Bus write (`VtlbTarget::IopRam` / DMA path) mutates `sub_pc` -> `0x3333`.
        let patched_word_dma = i_type(0x0D, 0, 2, 0x3333);
        bus.write32(0x1C00_0000 + (sub_pc & 0x001F_FFFF), patched_word_dma);
        assert!(bus.has_iop_smc_dirty_granules());
        cpu.set_pc(sub_pc);
        cpu.gpr[31] = IOP_BASE + 7 * 4;
        let _ = jit.run_batch_coupled(&mut cpu, &mut bus, 8);
        assert_eq!(cpu.gpr[2], 0x3333);
    }

    #[test]
    fn iop_jit_div_divu_edge_cases_and_overflow_in_load_delay_slot() {
        // Test DIV/DIVU edge cases (div by 0 positive/negative/zero, i32::MIN / -1)
        // AND signed ADD overflow inside a load delay slot (pending load MUST commit before trap!).
        let handler_pc = 0x8000_0080;
        let program = [
            // DIV +5 / 0 -> LO = -1, HI = +5
            r_type(4, 0, 0, 0, 0x1A),  // div $4, $0
            r_type(0, 0, 10, 0, 0x12), // mflo $10
            r_type(0, 0, 11, 0, 0x10), // mfhi $11
            // DIV -5 / 0 -> LO = +1, HI = -5
            r_type(5, 0, 0, 0, 0x1A),  // div $5, $0
            r_type(0, 0, 12, 0, 0x12), // mflo $12
            r_type(0, 0, 13, 0, 0x10), // mfhi $13
            // DIV i32::MIN / -1 -> LO = i32::MIN, HI = 0
            r_type(6, 7, 0, 0, 0x1A),  // div $6, $7
            r_type(0, 0, 14, 0, 0x12), // mflo $14
            r_type(0, 0, 15, 0, 0x10), // mfhi $15
            // DIVU 9 / 0 -> LO = 0xFFFF_FFFF, HI = 9
            r_type(8, 0, 0, 0, 0x1B),  // divu $8, $0
            r_type(0, 0, 16, 0, 0x12), // mflo $16
            r_type(0, 0, 17, 0, 0x10), // mfhi $17
            // Load delay slot followed by signed ADD overflow trap:
            i_type(0x23, 9, 18, 0), // lw $18, 0($9) (pending = 0xBEEF_CAFE)
            r_type(19, 19, 20, 0, 0x20), // add $20, $19, $19 (0x7FFF_FFFF + 0x7FFF_FFFF -> Ov!)
            i_type(0x04, 0, 0, (-1i16) as u16),
            0,
        ];
        let handler = [
            r_type(18, 0, 21, 0, 0x21), // addu $21, $18, $0 (must see committed 0xBEEF_CAFE!)
            i_type(0x04, 0, 0, (-1i16) as u16),
            0,
        ];
        let (cpu, _, _) = run_coupled_diff(
            &program,
            |bus| {
                bus.iop_write32(0x8002_0000, 0xBEEF_CAFE);
                write_iop_program(bus, handler_pc, &handler);
            },
            |cpu| {
                cpu.cop0.status = 0; // BEV = 0 so general exception vector is 0x8000_0080
                cpu.gpr[4] = 5;
                cpu.gpr[5] = (-5i32) as u32;
                cpu.gpr[6] = i32::MIN as u32;
                cpu.gpr[7] = (-1i32) as u32;
                cpu.gpr[8] = 9;
                cpu.gpr[9] = 0x8002_0000;
                cpu.gpr[19] = 0x7FFF_FFFF;
                cpu.gpr[20] = 0x1234_5678;
            },
            24,
            "div_and_overflow_in_load_delay",
        );
        assert_eq!(cpu.gpr[10], u32::MAX);
        assert_eq!(cpu.gpr[11], 5);
        assert_eq!(cpu.gpr[12], 1);
        assert_eq!(cpu.gpr[13], (-5i32) as u32);
        assert_eq!(cpu.gpr[14], i32::MIN as u32);
        assert_eq!(cpu.gpr[15], 0);
        assert_eq!(cpu.gpr[16], u32::MAX);
        assert_eq!(cpu.gpr[17], 9);
        assert_eq!(cpu.gpr[20], 0x1234_5678); // overflow must NOT clobber rd
        assert_eq!(cpu.gpr[21], 0xBEEF_CAFE); // pending load committed before trap!
        assert_eq!((cpu.cop0.cause >> 2) & 0x1F, 12); // ExcCode = Ov (12)
    }

    #[test]
    fn iop_jit_hle_import_stub_direct_link_and_jr_l1() {
        // Test HLE mode: loop with direct links + JR/JALR L1 dispatch + `.irx` import stub boundary
        // (`jr $ra; addiu $zero, $zero, idx`) stopping cleanly at `jr $ra` without running natively.
        let helper_pc = IOP_BASE + 0x80;
        let stub_pc = IOP_BASE + 0x100;
        let main_prog = [
            i_type(0x09, 0, 4, 8),              // 0: addiu $a0, $0, 8 (loop count)
            i_type(0x09, 0, 2, 0),              // 1: addiu $v0, $0, 0 (accumulator)
            j_type(0x03, helper_pc),            // 2: loop: jal helper_pc
            0,                                  // 3: nop
            i_type(0x09, 4, 4, (-1i16) as u16), // 4: addiu $a0, $a0, -1
            i_type(0x05, 4, 0, (-4i16) as u16), // 5: bne $a0, $0, loop
            0,                                  // 6: nop
            j_type(0x03, stub_pc),              // 7: jal import_stub (must exit HLE cleanly!)
            0,                                  // 8: nop
            r_type(31, 0, 0, 0, 0x08),          // 9: jr $ra
            0,                                  // 10: nop
        ];
        let helper_prog = [
            i_type(0x09, 2, 2, 3),     // addiu $v0, $v0, 3
            r_type(31, 0, 0, 0, 0x08), // jr $ra
            0,                         // nop
        ];
        let import_header = [
            0x41E0_0000u32, // IOP_IMPORT_MAGIC
            0,              // next
            0x0101,         // version
            u32::from_le_bytes(*b"fake"),
            u32::from_le_bytes(*b"imp\0"),
        ];
        let import_stub = [
            r_type(31, 0, 0, 0, 0x08), // jr $ra
            0x2400_0004,               // addiu $zero, $zero, 4 (import index 4)
        ];

        let mut bus_i = Bus::new();
        let mut bus_j = Bus::new();
        for bus in [&mut bus_i, &mut bus_j] {
            write_iop_program(bus, IOP_BASE, &main_prog);
            write_iop_program(bus, helper_pc, &helper_prog);
            write_iop_program(bus, stub_pc - 20, &import_header);
            write_iop_program(bus, stub_pc, &import_stub);
        }

        let mut cpu_i = IopCpuState::new();
        let mut cpu_j = IopCpuState::new();
        cpu_i.set_pc(IOP_BASE);
        cpu_j.set_pc(IOP_BASE);
        cpu_i.gpr[31] = IOP_HLE_EXIT_RA;
        cpu_j.gpr[31] = IOP_HLE_EXIT_RA;

        let mut hle_i = IopHleState::new();
        let mut hle_j = IopHleState::new();
        let mut jit = IopJit::new().expect("x86_64 IopJit init");

        let mut steps_i = 0u32;
        let mut res_i = IopStepResult::Continue;
        while steps_i < 200 {
            let r = cpu_i.step_hle(&mut bus_i, &mut hle_i);
            if matches!(r, IopStepResult::Exited(_)) {
                res_i = r;
                break;
            }
            steps_i += 1;
            if r != IopStepResult::Continue {
                res_i = r;
                break;
            }
        }
        let (steps_j, res_j) = jit.run_batch_hle(&mut cpu_j, &mut bus_j, &mut hle_j, 200);

        assert_eq!(steps_i, steps_j);
        assert_eq!(res_i, res_j);
        assert!(matches!(res_j, IopStepResult::UnimplementedImport { .. }));
        assert_iop_parity(&cpu_i, &cpu_j, "iop_hle_import_stub");
        assert_eq!(cpu_j.gpr[2], 24);
        if jit.is_native_active() {
            assert!(jit.stats().links_patched > 0);
        }
    }
}

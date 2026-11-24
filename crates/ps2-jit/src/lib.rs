//! Emotion Engine (MIPS R5900) Basic-Block Dynamic Recompiler (`ps2-jit`).
//!
//! Phase 3b Step 1 architecture (`docs/PS2_BLUEPRINT.md` §3 & §6):
//! - Clean-room x86-64 basic-block recompiler via `dynasmrt`/`dynasm` (`MPL-2.0`) targeting
//!   strictly W^X executable slabs (`PAGE_EXECUTE_READ` / `PROT_READ | PROT_EXEC`).
//! - 4 GiB OS virtual-memory fastmem (`ps2_common::FastmemArena`) with VEH/`sigaction` cold-stub
//!   redirection on MMIO/BIOS-ROM/unmapped traps and inline 4 KB `code_page_bitmap` SMC checking.
//! - Automatic dynamic TLB fastmem-equivalence gating (`Bus::fastmem_base_ptr` returns null
//!   whenever any `KUSEG` fastmem-window page diverges from the fixed arena layout).
//! - Exact cycle parity with `EeCpuState::run_batch` / `run_batch_hle` (never overruns scheduled
//!   hardware events, `COP0.Compare`, or `IopTimeslice` boundaries).

pub mod cache;
pub mod cpu_features;
pub mod decoder;
pub mod helpers;
#[cfg(target_arch = "x86_64")]
pub mod x64;

use ps2_core::bus::Bus;
use ps2_core::ee::{
    EeCpuState, EeHleState, HleStepResult, SyscallError, EE_HLE_IRQ_RETURN_RA,
    EE_HLE_THREAD_EXIT_RA,
};
#[cfg(target_arch = "x86_64")]
use rustc_hash::{FxHashMap, FxHashSet};

pub use cache::{CodeCache, CompiledBlock, JitStats};
pub use cpu_features::HostCpuFeatures;

/// Hard upper bound on guest instruction PCs promoted to direct slow-path helpers after repeated
/// OS VEH fastmem traps (strict W^X alternative to in-place RWX backpatching).
#[cfg(target_arch = "x86_64")]
const MAX_KNOWN_SLOW_PCS: usize = 8192;
/// Hard upper bound on tracked per-PC VEH fault hit counters.
#[cfg(target_arch = "x86_64")]
const MAX_VEH_TRACKED_PCS: usize = 16384;
/// Promote a guest load/store PC off the VEH trap path after this many OS faults (keeps one-shot
/// MMIO init writes and single-shot VEH unit tests on fastmem without unnecessary recompilation).
#[cfg(target_arch = "x86_64")]
const VEH_PROMOTE_THRESHOLD: u8 = 2;

/// Configuration flags for [`EeJit`].
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct JitConfig {
    /// Whether to use the 4 GiB fastmem arena when present on [`Bus`]. Set to `false` (`--no-fastmem`)
    /// to force all JIT memory ops through the software `vtlb` slow path.
    pub enable_fastmem: bool,
}

impl Default for JitConfig {
    fn default() -> Self {
        Self {
            enable_fastmem: true,
        }
    }
}

/// Emotion Engine x86-64 Basic-Block Dynamic Recompiler runtime.
pub struct EeJit {
    config: JitConfig,
    features: HostCpuFeatures,
    cache: CodeCache,
    #[cfg(target_arch = "x86_64")]
    trampoline: Option<x64::JitTrampoline>,
    #[cfg(target_arch = "x86_64")]
    fault_slot: ps2_common::FastmemFaultSlot,
    #[cfg(target_arch = "x86_64")]
    veh_fault_hits: FxHashMap<u32, u8>,
    #[cfg(target_arch = "x86_64")]
    known_slow_pcs: FxHashSet<u32>,
    last_icache_epoch: u64,
    last_tlb_epoch: u64,
    last_hle_mode: bool,
}

impl Default for EeJit {
    fn default() -> Self {
        Self::new(JitConfig::default())
    }
}

impl EeJit {
    /// Initialize a new [`EeJit`] instance, probing host SIMD features and building the shared
    /// x86-64 dispatcher trampoline (falling back cleanly to the interpreter on non-x86-64 hosts
    /// or if W^X executable mapping is disallowed by the OS).
    #[must_use]
    pub fn new(config: JitConfig) -> Self {
        let features = HostCpuFeatures::detect();
        #[cfg(target_arch = "x86_64")]
        let trampoline = match x64::JitTrampoline::try_new() {
            Ok(t) => Some(t),
            Err(err) => {
                tracing::warn!(%err, "ps2-jit trampoline allocation failed; falling back to interpreter");
                None
            }
        };
        tracing::debug!(
            simd_tier = features.tier_label(),
            fastmem = config.enable_fastmem,
            "Initialized ps2-jit"
        );
        Self {
            config,
            features,
            cache: CodeCache::new(),
            #[cfg(target_arch = "x86_64")]
            trampoline,
            #[cfg(target_arch = "x86_64")]
            fault_slot: ps2_common::FastmemFaultSlot::new(),
            #[cfg(target_arch = "x86_64")]
            veh_fault_hits: FxHashMap::default(),
            #[cfg(target_arch = "x86_64")]
            known_slow_pcs: FxHashSet::default(),
            last_icache_epoch: 0,
            last_tlb_epoch: 0,
            last_hle_mode: false,
        }
    }

    /// Return the runtime-detected host CPU SIMD feature set.
    #[inline]
    pub const fn host_features(&self) -> HostCpuFeatures {
        self.features
    }

    /// Return current JIT compilation/execution/invalidation statistics.
    #[inline]
    pub const fn stats(&self) -> JitStats {
        self.cache.stats
    }

    /// Return `true` if native x86-64 code execution is active on this host.
    #[inline]
    pub fn is_native_active(&self) -> bool {
        #[cfg(target_arch = "x86_64")]
        {
            self.trampoline.is_some()
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            false
        }
    }

    /// Flush all compiled blocks and reset tracked coherence epochs.
    pub fn invalidate_all(&mut self) {
        self.cache.invalidate_all();
        #[cfg(target_arch = "x86_64")]
        {
            self.veh_fault_hits.clear();
            self.known_slow_pcs.clear();
        }
    }

    /// Fast inline check whether any coherence epoch or SMC dirty bitmap requires draining before
    /// executing the next compiled block.
    #[inline(always)]
    fn needs_coherence_sync(&self, bus: &Bus, hle_mode: bool) -> bool {
        self.last_hle_mode != hle_mode
            || bus.icache_invalidate_epoch != self.last_icache_epoch
            || bus.vtlb.tlb_epoch() != self.last_tlb_epoch
            || bus.has_smc_dirty_pages()
    }

    /// Synchronize code-cache coherence against `CACHE` I-cache invalidations, dynamic `vtlb`
    /// remappings, HLE/LLE mode switches, and Bus/DMAC RDRAM SMC dirty pages.
    #[inline]
    fn sync_coherence(&mut self, bus: &mut Bus, hle_mode: bool) {
        if self.last_hle_mode != hle_mode {
            self.invalidate_all();
            self.last_hle_mode = hle_mode;
        }
        if bus.icache_invalidate_epoch != self.last_icache_epoch {
            self.invalidate_all();
            self.cache.stats.icache_invalidations += 1;
            self.last_icache_epoch = bus.icache_invalidate_epoch;
        }
        let tlb_epoch = bus.vtlb.tlb_epoch();
        if tlb_epoch != self.last_tlb_epoch {
            self.invalidate_all();
            self.cache.stats.tlb_invalidations += 1;
            self.last_tlb_epoch = tlb_epoch;
        }
        if bus.has_smc_dirty_pages() {
            bus.drain_smc_dirty_pages(|page_idx| {
                self.cache.invalidate_ram_page(page_idx);
                #[cfg(target_arch = "x86_64")]
                {
                    if !self.known_slow_pcs.is_empty() {
                        self.known_slow_pcs
                            .retain(|&pc| ((pc & 0x01FF_FFFF) >> 12) != page_idx);
                    }
                    if !self.veh_fault_hits.is_empty() {
                        self.veh_fault_hits
                            .retain(|&pc, _| ((pc & 0x01FF_FFFF) >> 12) != page_idx);
                    }
                }
            });
        }
    }

    /// Compile and insert a native x86-64 block at `pc`. Returns `None` if `pc` cannot be
    /// compiled (unaligned, non-executable region, HLE sentinel/SYSCALL, or slab I/O error).
    #[cfg(target_arch = "x86_64")]
    fn compile_block(&mut self, bus: &Bus, pc: u32, hle_mode: bool) -> Option<CompiledBlock> {
        let decoded = decoder::decode_block(bus, pc, hle_mode)?;
        let emitted = match x64::emit::emit_block(&decoded, &self.known_slow_pcs) {
            Ok(e) => e,
            Err(err) => {
                tracing::warn!(pc = format_args!("0x{pc:08X}"), %err, "ps2-jit emit failed");
                return None;
            }
        };
        match self.cache.insert_block(
            decoded.entry_pc,
            decoded.virt_page,
            decoded.ram_phys_page,
            decoded.max_insns,
            &emitted.code,
            &emitted.fault_sites,
        ) {
            Ok(block) => Some(block),
            Err(err) => {
                tracing::warn!(pc = format_args!("0x{pc:08X}"), %err, "ps2-jit cache insert failed");
                None
            }
        }
    }

    /// Execute one single-instruction interpreter step inside an active batch window (used for
    /// branch-in-delay-slot edge cases, final `< block.max_insns` cycles before a scheduler event,
    /// or non-compilable code locations).
    #[inline]
    fn step_one_in_batch(cpu: &mut EeCpuState, bus: &mut Bus) {
        let instr_pc = cpu.pc;
        if (instr_pc & 3) != 0 {
            cpu.flush_batch_before_io(bus);
            cpu.raise_address_error(instr_pc, false);
            cpu.cycle_countdown -= 1;
            cpu.request_batch_break();
            return;
        }
        let default_after = cpu.next_pc;
        let was_in_delay_slot = cpu.in_delay_slot;
        let instr = bus.read32(instr_pc);
        let _ =
            cpu.execute_instruction_for_jit(instr, instr_pc, default_after, was_in_delay_slot, bus);
        cpu.cycle_countdown -= 1;
    }

    /// Run compiled blocks in a zero-allocation, single-VEH-guard inner loop until either the
    /// sub-batch finishes, a cache miss needs compilation, or a coherence epoch/SMC bitmap changes.
    #[cfg(target_arch = "x86_64")]
    fn run_armed_sub_batch(
        &mut self,
        cpu: &mut EeCpuState,
        bus: &mut Bus,
        hle_in_irq: Option<bool>,
    ) {
        let hle_mode = hle_in_irq.is_some();

        while cpu.cycle_countdown > 0 && !cpu.batch_break_requested() {
            if self.needs_coherence_sync(bus, hle_mode) {
                self.sync_coherence(bus, hle_mode);
            }

            let cur_pc = cpu.pc;
            if let Some(in_irq) = hle_in_irq {
                if cur_pc == EE_HLE_THREAD_EXIT_RA || (cur_pc == EE_HLE_IRQ_RETURN_RA && in_irq) {
                    break;
                }
            }
            if (cur_pc & 3) != 0 {
                Self::step_one_in_batch(cpu, bus);
                break;
            }
            if cpu.in_delay_slot {
                if hle_mode && decoder::is_syscall(bus.read32(cur_pc)) {
                    break;
                }
                Self::step_one_in_batch(cpu, bus);
                continue;
            }

            // Ensure entry block exists and is populated in the direct-mapped L1 table before
            // entering the zero-allocation in-trampoline hot dispatch loop.
            let entry_block = if let Some(block) = self.cache.lookup_and_fill_l1(cur_pc) {
                block
            } else if let Some(block) = self.compile_block(bus, cur_pc, hle_mode) {
                block
            } else {
                if hle_mode && decoder::is_syscall(bus.read32(cur_pc)) {
                    break;
                }
                Self::step_one_in_batch(cpu, bus);
                continue;
            };

            // If fewer cycles remain than this entry block's worst-case length, finish via exact
            // single-step so scheduled hardware events fire on the exact same EE cycle.
            if cpu.cycle_countdown < i32::from(entry_block.max_insns) {
                if hle_mode && decoder::is_syscall(bus.read32(cur_pc)) {
                    break;
                }
                Self::step_one_in_batch(cpu, bus);
                continue;
            }

            let Some(ref trampoline) = self.trampoline else {
                break;
            };
            let fastmem_base = if self.config.enable_fastmem {
                bus.fastmem_base_ptr()
            } else {
                std::ptr::null_mut()
            };
            let bitmap_ptr = self.cache.code_page_bitmap_ptr();
            let l1_ptr = self.cache.l1_table_ptr();
            let executed_here = {
                let _guard = if !fastmem_base.is_null() {
                    Some(
                        self.fault_slot
                            .arm(fastmem_base as usize, self.cache.fault_sites()),
                    )
                } else {
                    None
                };

                // SAFETY: Every non-empty `L1BlockEntry` points into a live W^X slab owned by
                // `self.cache`; `cpu` and `bus` are exclusively borrowed; `_guard` keeps the
                // sorted fault table registered for the entire hot dispatch loop.
                unsafe { trampoline.run_l1_loop(cpu, bus, fastmem_base, bitmap_ptr, l1_ptr) }
            };

            self.cache.stats.blocks_executed += executed_here;

            let fault_rip = self.fault_slot.take_last_fault_rip();
            if fault_rip != 0 {
                if let Some((block_entry_pc, instr_pc)) = self.cache.fault_site_origin(fault_rip) {
                    if self.veh_fault_hits.len() < MAX_VEH_TRACKED_PCS
                        || self.veh_fault_hits.contains_key(&instr_pc)
                    {
                        let hits = self.veh_fault_hits.entry(instr_pc).or_insert(0);
                        *hits = hits.saturating_add(1);
                        if *hits >= VEH_PROMOTE_THRESHOLD
                            && self.known_slow_pcs.len() < MAX_KNOWN_SLOW_PCS
                            && self.known_slow_pcs.insert(instr_pc)
                        {
                            self.cache.invalidate_block(block_entry_pc);
                        }
                    }
                }
            }
        }
    }

    /// Execute up to `max_cycles` EE cycles in LLE mode (BIOS / coupled EE+IOP) with exact cycle
    /// and register parity against [`EeCpuState::run_batch`].
    pub fn run_batch(&mut self, cpu: &mut EeCpuState, bus: &mut Bus, max_cycles: u32) -> u32 {
        #[cfg(not(target_arch = "x86_64"))]
        {
            cpu.run_batch(bus, max_cycles)
        }
        #[cfg(target_arch = "x86_64")]
        {
            if self.trampoline.is_none() || max_cycles == 0 {
                return cpu.run_batch(bus, max_cycles);
            }

            let start_vblank_count = bus.gs.vblank_count;
            let mut total_ran = 0u32;

            while total_ran < max_cycles {
                if cpu.check_and_service_interrupts(bus) {
                    cpu.advance_cop0_count(1);
                    bus.step_timers(1);
                    cpu.cycle_countdown = cpu.cycle_countdown.saturating_sub(1);
                    total_ran = total_ran.saturating_add(1);
                    if bus.iop_timeslice_due
                        || bus.sif_wakeup_iop
                        || bus.pending_ee_mmio_error.is_some()
                        || bus.dmac.unimplemented_transfer.is_some()
                        || bus.gs.vblank_count != start_vblank_count
                    {
                        break;
                    }
                    continue;
                }

                let remaining = max_cycles - total_ran;
                let budget = cpu.compute_batch_budget(bus, remaining);
                cpu.begin_batch_window(budget);

                self.run_armed_sub_batch(cpu, bus, None);

                let sub_ran = cpu.finish_batch_window(bus, budget);
                total_ran = total_ran.saturating_add(sub_ran);

                if bus.iop_timeslice_due
                    || bus.sif_wakeup_iop
                    || bus.pending_ee_mmio_error.is_some()
                    || bus.dmac.unimplemented_transfer.is_some()
                    || bus.gs.vblank_count != start_vblank_count
                {
                    break;
                }
            }

            total_ran
        }
    }

    /// Execute up to `max_cycles` EE cycles in HLE kernel mode (`ps2-autotest`) with exact cycle,
    /// register, and stdout parity against [`EeCpuState::run_batch_hle`].
    pub fn run_batch_hle(
        &mut self,
        cpu: &mut EeCpuState,
        bus: &mut Bus,
        hle: &mut EeHleState,
        max_cycles: u32,
    ) -> (u32, HleStepResult) {
        #[cfg(not(target_arch = "x86_64"))]
        {
            cpu.run_batch_hle(bus, hle, max_cycles)
        }
        #[cfg(target_arch = "x86_64")]
        {
            if self.trampoline.is_none() || max_cycles == 0 {
                return cpu.run_batch_hle(bus, hle, max_cycles);
            }

            let mut total_ran = 0u32;

            while total_ran < max_cycles {
                if hle.exited {
                    return (total_ran, HleStepResult::Exited(hle.exit_code));
                }

                if hle.check_sentinel_return(cpu) {
                    total_ran = total_ran.saturating_add(1);
                    if hle.exited {
                        return (total_ran, HleStepResult::Exited(hle.exit_code));
                    }
                    continue;
                }

                if hle.try_dispatch_hle_irq(cpu, bus) {
                    total_ran = total_ran.saturating_add(1);
                    continue;
                }

                if hle.is_idle() {
                    let delta = bus
                        .scheduler
                        .next_event_cycle
                        .saturating_sub(bus.scheduler.current_ee_cycle)
                        .clamp(1, 10_000_000);
                    cpu.advance_cop0_count(delta as u32);
                    bus.step_timers(delta as u32);
                    let _ = hle.try_dispatch_hle_irq(cpu, bus);
                    total_ran = total_ran.saturating_add(1);
                    continue;
                }

                if cpu.check_and_service_interrupts(bus) {
                    cpu.advance_cop0_count(1);
                    bus.step_timers(1);
                    cpu.cycle_countdown = cpu.cycle_countdown.saturating_sub(1);
                    total_ran = total_ran.saturating_add(1);
                    continue;
                }

                let first_pc = cpu.pc;
                if (first_pc & 3) != 0 {
                    cpu.raise_address_error(first_pc, false);
                    cpu.advance_cop0_count(1);
                    bus.step_timers(1);
                    cpu.cycle_countdown = cpu.cycle_countdown.saturating_sub(1);
                    total_ran = total_ran.saturating_add(1);
                    continue;
                }

                let first_instr = bus.read32(first_pc);
                if decoder::is_syscall(first_instr) {
                    let default_after = cpu.next_pc;
                    match hle.handle_syscall(cpu, bus, default_after) {
                        Ok(Some(redirect_pc)) => {
                            cpu.pc = redirect_pc;
                            cpu.next_pc = redirect_pc.wrapping_add(4);
                            cpu.in_delay_slot = false;
                        }
                        Ok(None) => {
                            cpu.pc = default_after;
                            cpu.next_pc = default_after.wrapping_add(4);
                            cpu.in_delay_slot = false;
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
                    cpu.advance_cop0_count(1);
                    bus.step_timers(1);
                    cpu.cycle_countdown = cpu.cycle_countdown.saturating_sub(1);
                    total_ran = total_ran.saturating_add(1);
                    if hle.exited {
                        return (total_ran, HleStepResult::Exited(hle.exit_code));
                    }
                    continue;
                }

                let remaining = max_cycles - total_ran;
                let budget = if cpu.in_delay_slot {
                    1
                } else {
                    cpu.compute_batch_budget(bus, remaining)
                };
                cpu.begin_batch_window(budget);

                self.run_armed_sub_batch(cpu, bus, Some(hle.in_irq()));

                let sub_ran = cpu.finish_batch_window(bus, budget);
                total_ran = total_ran.saturating_add(sub_ran);

                if let Some(info) = bus.dmac.unimplemented_transfer.take() {
                    return (total_ran, HleStepResult::UnimplementedDmaTransfer(info));
                }
            }

            (total_ran, HleStepResult::Continue)
        }
    }
}

#[cfg(test)]
mod tests {
    use ps2_common::{Reg128, VmemConfig};
    use ps2_core::bus::timers::mode_bits;
    use ps2_core::ee::{cause_bits, cop0_reg, status_bits, Level1ExceptionCode};
    use ps2_core::mmu::TlbEntry;

    use super::*;

    const fn asm_special(rs: u32, rt: u32, rd: u32, shamt: u32, funct: u32) -> u32 {
        (rs << 21) | (rt << 16) | (rd << 11) | (shamt << 6) | funct
    }

    const fn asm_itype(opcode: u32, rs: u32, rt: u32, imm16: u16) -> u32 {
        (opcode << 26) | (rs << 21) | (rt << 16) | (imm16 as u32)
    }

    fn load_program(cpu: &mut EeCpuState, bus: &mut Bus, base_vaddr: u32, code: &[u32]) {
        for (i, &word) in code.iter().enumerate() {
            bus.write32(base_vaddr.wrapping_add((i as u32) * 4), word);
        }
        cpu.pc = base_vaddr;
        cpu.next_pc = base_vaddr.wrapping_add(4);
        cpu.in_delay_slot = false;
    }

    fn assert_cpu_parity(interp: &EeCpuState, jit: &EeCpuState) {
        assert_eq!(jit.pc, interp.pc, "PC mismatch");
        assert_eq!(jit.next_pc, interp.next_pc, "next_pc mismatch");
        assert_eq!(
            jit.in_delay_slot, interp.in_delay_slot,
            "in_delay_slot mismatch"
        );
        assert_eq!(jit.sa, interp.sa, "SA mismatch");
        assert_eq!(jit.hi, interp.hi, "HI mismatch");
        assert_eq!(jit.lo, interp.lo, "LO mismatch");
        assert_eq!(jit.gpr, interp.gpr, "GPR mismatch");
        assert_eq!(jit.fpr, interp.fpr, "FPR mismatch");
        assert_eq!(jit.fcr31, interp.fcr31, "FCR31 mismatch");
        assert_eq!(jit.facc, interp.facc, "FACC mismatch");
        assert_eq!(jit.cop0_regs, interp.cop0_regs, "COP0 regs mismatch");
        assert_eq!(jit.cop0_pccr, interp.cop0_pccr, "COP0 PCCR mismatch");
        assert_eq!(jit.cop0_pcr, interp.cop0_pcr, "COP0 PCR mismatch");
    }

    #[test]
    fn host_cpu_features_detect_succeeds() {
        let f = HostCpuFeatures::detect();
        #[cfg(target_arch = "x86_64")]
        assert!(f.sse2, "x86-64 hosts always support SSE2");
        assert!(!f.tier_label().is_empty());
    }

    #[test]
    fn jit_scalar_alu_shifts_muldiv_and_upper_64bit_preservation() {
        let upper_sentinel = 0x1122_3344_5566_7788u64;
        let code = [
            asm_itype(0x0F, 0, 8, 0x8000),   // lui $t0, 0x8000
            asm_itype(0x09, 0, 9, 0xFFFF),   // addiu $t1, $zero, -1
            asm_special(9, 9, 8, 0, 0x21),   // addu $t0, $t1, $t1
            asm_special(8, 9, 10, 0, 0x2D),  // daddu $t2, $t0, $t1
            asm_special(0, 8, 11, 3, 0x3C),  // dsll32 $t3, $t0, 3
            asm_special(0, 11, 12, 3, 0x3F), // dsra32 $t4, $t3, 3
            asm_special(8, 9, 13, 0, 0x18),  // mult $t5, $t0, $t1
            asm_special(8, 9, 14, 0, 0x19),  // multu $t6, $t0, $t1
            asm_special(8, 0, 0, 0, 0x1A),   // div $t0, $zero (div-by-zero edge case)
            asm_special(9, 0, 0, 0, 0x1B),   // divu $t1, $zero
            asm_special(10, 8, 15, 0, 0x2A), // slt $t7, $t2, $t0
            asm_special(10, 8, 16, 0, 0x2B), // sltu $s0, $t2, $t0
            asm_itype(0x0D, 9, 0, 0x1234),   // ori $zero, $t1, 0x1234 (ignored)
            0,                               // nop
        ];

        let mut cpu_i = EeCpuState::new();
        let mut bus_i = Bus::new();
        cpu_i.set_gpr_128(8, Reg128::from_u64_pair(0xDEAD_BEEF, upper_sentinel));
        cpu_i.hi = Reg128::from_u64_pair(0, 0xABCD_EF01_2345_6789);
        cpu_i.lo = Reg128::from_u64_pair(0, 0x9876_5432_10FE_DCBA);
        load_program(&mut cpu_i, &mut bus_i, 0x0010_0000, &code);

        let mut cpu_j = cpu_i.clone();
        let mut bus_j = Bus::new_with_vmem(VmemConfig {
            enable_os_fastmem: true,
        });
        load_program(&mut cpu_j, &mut bus_j, 0x0010_0000, &code);
        let mut jit = EeJit::new(JitConfig::default());

        let ran_i = cpu_i.run_batch(&mut bus_i, code.len() as u32);
        let ran_j = jit.run_batch(&mut cpu_j, &mut bus_j, code.len() as u32);
        assert_eq!(ran_j, ran_i);
        assert_cpu_parity(&cpu_i, &cpu_j);
        assert_eq!(cpu_j.gpr_128(8).hi_u64(), upper_sentinel);
        assert!(jit.stats().blocks_compiled >= 1);
    }

    #[test]
    fn jit_branches_jalr_clobber_and_branch_likely_nullification() {
        let code = [
            // 0x0010_0000: jalr $t0, $t0 (jump to 0x0010_0010, link $t0 = 0x0010_0008)
            asm_special(8, 0, 8, 0, 0x09),
            // 0x0010_0004: ori $t1, $zero, 0xAA (delay slot)
            asm_itype(0x0D, 0, 9, 0x00AA),
            // 0x0010_0008: ori $t1, $zero, 0xBB (skipped)
            asm_itype(0x0D, 0, 9, 0x00BB),
            // 0x0010_000C: nop
            0,
            // 0x0010_0010: beql $t1, $zero, +4 (not taken -> nullifies 0x0010_0014 in 1 cycle!)
            asm_itype(0x14, 9, 0, 4),
            // 0x0010_0014: ori $t2, $zero, 0xFF (nullified!)
            asm_itype(0x0D, 0, 10, 0x00FF),
            // 0x0010_0018: ori $t2, $zero, 0x42
            asm_itype(0x0D, 0, 10, 0x0042),
        ];

        let mut cpu_i = EeCpuState::new();
        let mut bus_i = Bus::new();
        cpu_i.set_gpr_sext32(8, 0x0010_0010);
        load_program(&mut cpu_i, &mut bus_i, 0x0010_0000, &code);

        let mut cpu_j = cpu_i.clone();
        let mut bus_j = Bus::new_with_vmem(VmemConfig {
            enable_os_fastmem: true,
        });
        load_program(&mut cpu_j, &mut bus_j, 0x0010_0000, &code);
        let mut jit = EeJit::new(JitConfig::default());

        // Exact 4 EE cycles: jalr(1) + delay(1) + beql-nullified(1) + ori(1) = 4 cycles!
        let ran_i = cpu_i.run_batch(&mut bus_i, 4);
        let ran_j = jit.run_batch(&mut cpu_j, &mut bus_j, 4);
        assert_eq!(ran_j, 4);
        assert_eq!(ran_j, ran_i);
        assert_cpu_parity(&cpu_i, &cpu_j);
        assert_eq!(cpu_j.gpr_u64(8), 0x0010_0008);
        assert_eq!(cpu_j.gpr_u64(9), 0xAA);
        assert_eq!(cpu_j.gpr_u64(10), 0x42);
    }

    #[test]
    fn jit_overflow_and_alignment_exceptions_in_delay_slot() {
        let code = [
            // 0x0010_0000: beq $zero, $zero, +4
            asm_itype(0x04, 0, 0, 4),
            // 0x0010_0004: add $t0, $at, $v0 (overflows in delay slot -> EPC=0x0010_0000, Cause.BD=1)
            asm_special(1, 2, 8, 0, 0x20),
        ];

        let mut cpu_i = EeCpuState::new();
        let mut bus_i = Bus::new();
        cpu_i.cop0_regs[cop0_reg::STATUS] = status_bits::CU0;
        cpu_i.set_gpr_u64(1, 0x7FFF_FFFF);
        cpu_i.set_gpr_u64(2, 1);
        load_program(&mut cpu_i, &mut bus_i, 0x0010_0000, &code);

        let mut cpu_j = cpu_i.clone();
        let mut bus_j = Bus::new_with_vmem(VmemConfig {
            enable_os_fastmem: true,
        });
        load_program(&mut cpu_j, &mut bus_j, 0x0010_0000, &code);
        let mut jit = EeJit::new(JitConfig::default());

        let ran_i = cpu_i.run_batch(&mut bus_i, 2);
        let ran_j = jit.run_batch(&mut cpu_j, &mut bus_j, 2);
        assert_eq!(ran_j, ran_i);
        assert_cpu_parity(&cpu_i, &cpu_j);
        assert_eq!(cpu_j.pc, 0x8000_0180);
        assert_eq!(cpu_j.cop0_regs[cop0_reg::EPC], 0x0010_0000);
        assert_ne!(cpu_j.cop0_regs[cop0_reg::CAUSE] & cause_bits::BD, 0);
        assert_eq!(
            (cpu_j.cop0_regs[cop0_reg::CAUSE] & cause_bits::EXCCODE_MASK) >> 2,
            Level1ExceptionCode::Overflow as u32
        );
    }

    #[test]
    fn jit_fastmem_veh_mmio_recovery_and_exact_pre_mmio_cycle_flush() {
        // 4 scalar instructions followed by LW from EE Timer 0 COUNT (0x1000_0000) via fastmem VEH trap,
        // verifying that exactly 4 EE cycles (= 2 BUSCLK ticks) are flushed BEFORE reading T0_COUNT!
        let code = [
            asm_itype(0x0F, 0, 8, 0x1000),  // 0: lui $t0, 0x1000
            asm_itype(0x09, 0, 9, 1),       // 1: addiu $t1, $zero, 1
            asm_itype(0x09, 9, 9, 1),       // 2: addiu $t1, $t1, 1
            asm_itype(0x09, 9, 9, 1),       // 3: addiu $t1, $t1, 1
            asm_itype(0x23, 8, 10, 0x0000), // 4: lw $t2, 0($t0) -> MMIO T0_COUNT!
            asm_itype(0x09, 9, 9, 1),       // 5: addiu $t1, $t1, 1
        ];

        let mut cpu_i = EeCpuState::new();
        let mut bus_i = Bus::new();
        bus_i.write32(0x1000_0010, mode_bits::CUE); // Enable Timer 0 at BUSCLK (EE / 2)
        load_program(&mut cpu_i, &mut bus_i, 0x0010_0000, &code);

        let mut cpu_j = cpu_i.clone();
        let mut bus_j = Bus::new_with_vmem(VmemConfig {
            enable_os_fastmem: true,
        });
        assert!(
            !bus_j.fastmem_base_ptr().is_null(),
            "expected OS fastmem arena on 64-bit host"
        );
        bus_j.write32(0x1000_0010, mode_bits::CUE);
        load_program(&mut cpu_j, &mut bus_j, 0x0010_0000, &code);
        let mut jit = EeJit::new(JitConfig::default());

        let ran_i = cpu_i.run_batch(&mut bus_i, 6);
        let ran_j = jit.run_batch(&mut cpu_j, &mut bus_j, 6);
        assert_eq!(ran_j, ran_i);
        assert_cpu_parity(&cpu_i, &cpu_j);
        // 4 cycles before LW = 2 BUSCLK ticks -> T0_COUNT must equal 2 on BOTH interpreter and JIT!
        assert_eq!(cpu_j.gpr_u32(10), 2);
        assert_eq!(cpu_j.gpr_u32(9), 4);
    }

    #[test]
    fn jit_fastmem_scratchpad_guard_and_bios_rom_write_trap() {
        let code = [
            // Write 0xCAFE_BABE to Scratchpad 0x7000_3FFC (valid last word of 16 KB SPR)
            asm_itype(0x0F, 0, 8, 0x7000),  // lui $t0, 0x7000
            asm_itype(0x0F, 0, 9, 0xCAFE),  // lui $t1, 0xCAFE
            asm_itype(0x0D, 9, 9, 0xBABE),  // ori $t1, $t1, 0xBABE
            asm_itype(0x2B, 8, 9, 0x3FFC),  // sw $t1, 0x3FFC($t0) -> native fastmem write
            asm_itype(0x23, 8, 10, 0x3FFC), // lw $t2, 0x3FFC($t0) -> native fastmem read
            // Attempt write to BIOS ROM at 0xBFC0_0000 -> must trap via VEH and NOT modify BIOS!
            asm_itype(0x0F, 0, 11, 0xBFC0),  // lui $t3, 0xBFC0
            asm_itype(0x2B, 11, 9, 0x0000),  // sw $t1, 0($t3) -> RO trap!
            asm_itype(0x23, 11, 12, 0x0000), // lw $t4, 0($t3) -> reads original BIOS sentinel
            // Read past 16 KB Scratchpad at 0x7000_4000 -> must trap via VEH to unmapped error!
            asm_itype(0x23, 8, 13, 0x4000), // lw $t5, 0x4000($t0) -> PAGE_NOACCESS guard!
        ];

        let mut bus = Bus::new_with_vmem(VmemConfig {
            enable_os_fastmem: true,
        });
        assert!(!bus.fastmem_base_ptr().is_null());
        bus.bios[0..4].copy_from_slice(&0x1234_5678u32.to_le_bytes());

        let mut cpu = EeCpuState::new();
        load_program(&mut cpu, &mut bus, 0x0010_0000, &code);
        let mut jit = EeJit::new(JitConfig::default());

        let ran = jit.run_batch(&mut cpu, &mut bus, 20);
        assert_eq!(ran, 9);
        assert_eq!(cpu.gpr_u32(10), 0xCAFE_BABE);
        assert_eq!(cpu.gpr_u32(12), 0x1234_5678);
        assert_eq!(&bus.bios[0..4], &0x1234_5678u32.to_le_bytes());
        assert_eq!(
            bus.pending_ee_mmio_error.map(|e| (e.paddr, e.is_write)),
            Some((0x7000_4000, false))
        );
    }

    #[test]
    fn jit_smc_inline_bitmap_and_cache_op_invalidation() {
        // Self-modifying code: instruction #2 overwrites instruction #3 in the SAME block via
        // uncached alias 0x2010_000C (changing `addiu $v0, $zero, 1` to `addiu $v0, $zero, 99`)!
        let patched_insn = asm_itype(0x09, 0, 2, 99);
        let code = [
            asm_itype(0x0F, 0, 8, 0x2010), // 0x00: lui $t0, 0x2010
            asm_itype(0x0F, 0, 9, (patched_insn >> 16) as u16), // 0x04: lui $t1, hi(patched)
            asm_itype(0x0D, 9, 9, (patched_insn & 0xFFFF) as u16), // 0x08: ori $t1, $t1, lo(patched)
            asm_itype(0x2B, 8, 9, 0x0010), // 0x0C: sw $t1, 0x10($t0) -> patches 0x0010_0010!
            asm_itype(0x09, 0, 2, 1),      // 0x10: addiu $v0, $zero, 1 (overwritten!)
            asm_itype(0x2F, 8, 0x07, 0x0000), // 0x14: cache IXIN (0x07), 0($t0)
            asm_itype(0x09, 2, 2, 1),      // 0x18: addiu $v0, $v0, 1 -> 100
        ];

        let mut cpu_i = EeCpuState::new();
        let mut bus_i = Bus::new();
        load_program(&mut cpu_i, &mut bus_i, 0x0010_0000, &code);

        let mut cpu_j = EeCpuState::new();
        let mut bus_j = Bus::new_with_vmem(VmemConfig {
            enable_os_fastmem: true,
        });
        load_program(&mut cpu_j, &mut bus_j, 0x0010_0000, &code);
        let mut jit = EeJit::new(JitConfig::default());

        let ran_i = cpu_i.run_batch(&mut bus_i, code.len() as u32);
        let ran_j = jit.run_batch(&mut cpu_j, &mut bus_j, code.len() as u32);
        assert_eq!(ran_j, ran_i);
        assert_cpu_parity(&cpu_i, &cpu_j);
        assert_eq!(cpu_j.gpr_u32(2), 100);
        assert!(jit.stats().smc_invalidations >= 1);
        assert!(jit.stats().icache_invalidations >= 1);
    }

    #[test]
    fn jit_dynamic_tlb_divergence_falls_back_cleanly_to_vtlb() {
        let mut bus = Bus::new_with_vmem(VmemConfig {
            enable_os_fastmem: true,
        });
        assert!(!bus.fastmem_base_ptr().is_null());

        // Write distinct markers at physical 0x0010_4000 and 0x0020_4000.
        bus.write32(0x0010_4000, 0xAAAA_AAAA);
        bus.write32(0x0020_4000, 0x5555_5555);

        let code = [
            asm_itype(0x0F, 0, 8, 0x0010), // lui $t0, 0x0010
            asm_itype(0x23, 8, 9, 0x4000), // lw $t1, 0x4000($t0)
        ];
        let mut cpu = EeCpuState::new();
        load_program(&mut cpu, &mut bus, 0x0010_0000, &code);
        let mut jit = EeJit::new(JitConfig::default());

        // First run with identity mapping -> fastmem reads 0xAAAA_AAAA.
        jit.run_batch(&mut cpu, &mut bus, 2);
        assert_eq!(cpu.gpr_u32(9), 0xAAAA_AAAA);

        // Remap virtual 0x0010_4000 -> physical 0x0020_4000 via TLB.
        let remap = TlbEntry {
            page_mask: 0,
            entry_hi: 0x0010_4000,
            entry_lo0: (0x00204 << 6) | 0b0111,
            entry_lo1: (0x00205 << 6) | 0b0111,
        };
        bus.set_tlb_entry(0, remap);
        assert!(bus.fastmem_base_ptr().is_null());

        cpu.pc = 0x0010_0000;
        cpu.next_pc = 0x0010_0004;
        jit.run_batch(&mut cpu, &mut bus, 2);
        assert_eq!(cpu.gpr_u32(9), 0x5555_5555);

        // Restore identity mapping -> fastmem re-engages!
        let restore = TlbEntry {
            page_mask: 0,
            entry_hi: 0x0010_4000,
            entry_lo0: (0x00104 << 6) | 0b0111,
            entry_lo1: (0x00105 << 6) | 0b0111,
        };
        bus.set_tlb_entry(0, restore);
        assert!(!bus.fastmem_base_ptr().is_null());

        cpu.pc = 0x0010_0000;
        cpu.next_pc = 0x0010_0004;
        jit.run_batch(&mut cpu, &mut bus, 2);
        assert_eq!(cpu.gpr_u32(9), 0xAAAA_AAAA);
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn jit_hot_mmio_loop_promotes_off_veh_without_rwx() {
        // Tight loop reading Timer 0 COUNT (`0x1000_0000`) 8 times.
        let code = [
            asm_itype(0x0F, 0, 8, 0x1000), // 0x00: lui $t0, 0x1000
            asm_itype(0x09, 0, 9, 8),      // 0x04: addiu $t1, $zero, 8
            // loop @ 0x0010_0008:
            asm_itype(0x23, 8, 10, 0x0000), // 0x08: lw $t2, 0($t0) -> MMIO T0_COUNT
            asm_itype(0x09, 9, 9, -1i16 as u16), // 0x0C: addiu $t1, $t1, -1
            asm_itype(0x05, 9, 0, -3i16 as u16), // 0x10: bne $t1, $zero, loop (0x08)
            0x0000_0000,                    // 0x14: nop (delay slot)
        ];

        let mut cpu_i = EeCpuState::new();
        let mut bus_i = Bus::new();
        bus_i.write32(0x1000_0010, 0x0080); // Start Timer 0 (BUSCLK)
        load_program(&mut cpu_i, &mut bus_i, 0x0010_0000, &code);

        let mut cpu_j = EeCpuState::new();
        let mut bus_j = Bus::new_with_vmem(VmemConfig {
            enable_os_fastmem: true,
        });
        bus_j.write32(0x1000_0010, 0x0080);
        load_program(&mut cpu_j, &mut bus_j, 0x0010_0000, &code);
        let mut jit = EeJit::new(JitConfig::default());

        let total_cycles = 2 + 8 * 4;
        let ran_i = cpu_i.run_batch(&mut bus_i, total_cycles);
        let ran_j = jit.run_batch(&mut cpu_j, &mut bus_j, total_cycles);
        assert_eq!(ran_j, ran_i);
        assert_cpu_parity(&cpu_i, &cpu_j);
        assert!(
            jit.known_slow_pcs.contains(&0x0010_0008),
            "repeated MMIO load PC 0x0010_0008 must be promoted off the VEH path"
        );
        assert_eq!(
            jit.veh_fault_hits.get(&0x0010_0008).copied(),
            Some(VEH_PROMOTE_THRESHOLD),
            "promoted MMIO PC must stop incurring VEH faults after threshold"
        );
    }
}

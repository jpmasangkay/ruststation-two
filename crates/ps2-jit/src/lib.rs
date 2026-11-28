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
pub mod iop;
pub mod vu;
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
pub use iop::{IopJit, IopJitStats};
pub use vu::{VuJit, VuJitConfig, VuJitStats};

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

/// Compile-time COP1 floating-point lowering specialization mode (zero hot-loop runtime branches).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub enum JitFpuMode {
    /// Bit-exact `ps2float` compliance (default for `--gate`, `--diff-jit`, and `--boot-bios`).
    #[default]
    Exact,
    /// Opt-in host SSE2 scalar float lowering under `MXCSR = 0xFFC0` (`RTZ | FTZ | DAZ`) with
    /// branchless `±0x7F7F_FFFF` clamping (`--jit-fast-fpu`).
    FastHostClamp,
}

/// Configuration flags for [`EeJit`].
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct JitConfig {
    /// Whether to use the 4 GiB fastmem arena when present on [`Bus`]. Set to `false` (`--no-fastmem`)
    /// to force all JIT memory ops through the software `vtlb` slow path.
    pub enable_fastmem: bool,
    /// Compile-time COP1 lowering mode (`Exact` by default).
    pub fpu_mode: JitFpuMode,
    /// Optional host SIMD feature clamp (used by tests to verify `SSE2` vs `SSE4.1` vs `AVX2`
    /// parity safely on the same machine; `None` uses runtime-detected CPU features).
    pub feature_clamp: Option<HostCpuFeatures>,
}

impl Default for JitConfig {
    fn default() -> Self {
        Self {
            enable_fastmem: true,
            fpu_mode: JitFpuMode::Exact,
            feature_clamp: None,
        }
    }
}

/// Emotion Engine x86-64 Basic-Block Dynamic Recompiler runtime (owning the coupled `VU0`/`VU1`
/// micro-JIT so EE batches, MMIO flushes, and `COP2` interlocks dispatch VU microprograms natively).
pub struct EeJit {
    config: JitConfig,
    features: HostCpuFeatures,
    cache: CodeCache,
    vu_jit: VuJit,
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
    profile_compile_time: bool,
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
        let detected = HostCpuFeatures::detect();
        let features = match config.feature_clamp {
            Some(cap) => detected.clamp_to(cap),
            None => detected,
        };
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
            fpu_mode = ?config.fpu_mode,
            "Initialized ps2-jit"
        );
        let vu_jit = VuJit::new(VuJitConfig {
            fpu_mode: config.fpu_mode,
            feature_clamp: config.feature_clamp,
            exact_vu1_exit_flags: false,
        });
        Self {
            config,
            features,
            cache: CodeCache::new(),
            vu_jit,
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
            profile_compile_time: false,
        }
    }

    /// Enable or disable opt-in wall-time profiling around cold `compile_block` invocations
    /// (`false` by default so hot paths incur zero `Instant::now()` overhead).
    #[inline]
    pub fn set_profile_compile_time(&mut self, enable: bool) {
        self.profile_compile_time = enable;
    }

    /// Return the runtime-detected host CPU SIMD feature set.
    #[inline]
    pub const fn host_features(&self) -> HostCpuFeatures {
        self.features
    }

    /// Return current EE JIT compilation/execution/invalidation statistics.
    #[inline]
    pub const fn stats(&self) -> JitStats {
        self.cache.stats
    }

    /// Reset the diagnostic 4 KB guest-page invalidation histogram (e.g. at a steady-state boundary).
    #[inline]
    pub fn reset_invalidation_histogram(&mut self) {
        self.cache.reset_invalidation_histogram();
    }

    /// Return the top-8 most frequently invalidated 4 KB guest address ranges `(page_base, count)`.
    #[inline]
    #[must_use]
    pub fn top_invalidation_ranges(&self) -> [(u32, u64); 8] {
        self.cache.top_invalidation_ranges()
    }

    /// Return current `VU0`/`VU1` Micro-JIT execution, compilation, and flag-elision statistics.
    #[inline]
    pub const fn vu_stats(&self) -> VuJitStats {
        self.vu_jit.stats()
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

    /// Flush compiled EE blocks and VEH fault trackers without touching `VuJit` (used on EE
    /// `CACHE` I-cache invalidations and EE TLB remappings, which never alter VU micro memory).
    fn invalidate_ee_only(&mut self) {
        self.cache.invalidate_all();
        #[cfg(target_arch = "x86_64")]
        {
            self.veh_fault_hits.clear();
            self.known_slow_pcs.clear();
        }
    }

    /// Flush all compiled EE and VU blocks and reset tracked coherence epochs.
    pub fn invalidate_all(&mut self) {
        self.invalidate_ee_only();
        self.vu_jit.invalidate_all();
    }

    /// Fast inline check whether any coherence epoch or SMC dirty bitmap requires draining before
    /// executing the next compiled block.
    #[inline(always)]
    fn needs_coherence_sync(&self, bus: &Bus, hle_mode: bool) -> bool {
        self.last_hle_mode != hle_mode
            || bus.icache_invalidate_epoch != self.last_icache_epoch
            || bus.vtlb.tlb_epoch() != self.last_tlb_epoch
            || bus.has_smc_dirty_granules()
    }

    /// Synchronize code-cache coherence against `CACHE` I-cache invalidations, dynamic `vtlb`
    /// remappings, HLE/LLE mode switches, and Bus/DMAC 256-byte RDRAM SMC dirty granules.
    #[inline]
    fn sync_coherence(&mut self, bus: &mut Bus, hle_mode: bool) {
        if self.last_hle_mode != hle_mode {
            self.invalidate_all();
            self.last_hle_mode = hle_mode;
        }
        if bus.icache_invalidate_epoch != self.last_icache_epoch {
            self.invalidate_ee_only();
            self.cache.stats.icache_invalidations += 1;
            self.last_icache_epoch = bus.icache_invalidate_epoch;
        }
        let tlb_epoch = bus.vtlb.tlb_epoch();
        if tlb_epoch != self.last_tlb_epoch {
            self.invalidate_ee_only();
            self.cache.stats.tlb_invalidations += 1;
            self.last_tlb_epoch = tlb_epoch;
        }
        if bus.has_smc_dirty_granules() {
            bus.drain_smc_dirty_granules(|granule_idx| {
                if self.cache.invalidate_ram_granule_from_bus(granule_idx) {
                    #[cfg(target_arch = "x86_64")]
                    {
                        if !self.known_slow_pcs.is_empty() {
                            self.known_slow_pcs.retain(|&pc| {
                                ((pc & 0x01FF_FFFF) >> ps2_common::SMC_GRANULE_SHIFT) != granule_idx
                            });
                        }
                        if !self.veh_fault_hits.is_empty() {
                            self.veh_fault_hits.retain(|&pc, _| {
                                ((pc & 0x01FF_FFFF) >> ps2_common::SMC_GRANULE_SHIFT) != granule_idx
                            });
                        }
                    }
                }
            });
        }
    }

    /// Compile and insert a native x86-64 block at `pc`. Returns `None` if `pc` cannot be
    /// compiled (unaligned, non-executable region, HLE sentinel/SYSCALL, or slab I/O error).
    #[cfg(target_arch = "x86_64")]
    fn compile_block(&mut self, bus: &Bus, pc: u32, hle_mode: bool) -> Option<CompiledBlock> {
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

    #[cfg(target_arch = "x86_64")]
    fn compile_block_inner(&mut self, bus: &Bus, pc: u32, hle_mode: bool) -> Option<CompiledBlock> {
        let decoded = decoder::decode_block(bus, pc, hle_mode)?;
        let emitted = match x64::emit::emit_block(
            &decoded,
            &self.known_slow_pcs,
            self.features,
            self.config.fpu_mode,
        ) {
            Ok(e) => e,
            Err(err) => {
                tracing::warn!(pc = format_args!("0x{pc:08X}"), %err, "ps2-jit emit failed");
                return None;
            }
        };
        match self.cache.insert_block(
            decoded.entry_pc,
            decoded.virt_page,
            decoded.ram_phys_addr,
            decoded.max_insns,
            &emitted.code,
            &emitted.fault_sites,
            &emitted.link_sites,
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
    /// or non-compilable code locations), forwarding VU flushes/interlocks to `vu_jit`.
    #[inline]
    fn step_one_in_batch(cpu: &mut EeCpuState, bus: &mut Bus, vu_jit: &mut VuJit) {
        let instr_pc = cpu.pc;
        if (instr_pc & 3) != 0 {
            cpu.flush_batch_before_io_with_vu(bus, vu_jit);
            cpu.raise_address_error(instr_pc, false);
            cpu.cycle_countdown -= 1;
            cpu.request_batch_break();
            return;
        }
        let default_after = cpu.next_pc;
        let was_in_delay_slot = cpu.in_delay_slot;
        let instr = bus.read32(instr_pc);
        let _ = cpu.execute_instruction_for_jit_with_vu(
            instr,
            instr_pc,
            default_after,
            was_in_delay_slot,
            bus,
            vu_jit,
        );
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
                Self::step_one_in_batch(cpu, bus, &mut self.vu_jit);
                break;
            }
            if cpu.in_delay_slot {
                if hle_mode && decoder::is_syscall(bus.read32(cur_pc)) {
                    break;
                }
                Self::step_one_in_batch(cpu, bus, &mut self.vu_jit);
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
                Self::step_one_in_batch(cpu, bus, &mut self.vu_jit);
                continue;
            };

            // If fewer cycles remain than this entry block's worst-case length, finish via exact
            // single-step so scheduled hardware events fire on the exact same EE cycle.
            if cpu.cycle_countdown < i32::from(entry_block.max_insns) {
                if hle_mode && decoder::is_syscall(bus.read32(cur_pc)) {
                    break;
                }
                Self::step_one_in_batch(cpu, bus, &mut self.vu_jit);
                continue;
            }

            // Flush any deferred Windows I-cache patches once before entering native JIT execution.
            self.cache.flush_dirty_icache();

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
            let fpu_mode = self.config.fpu_mode;
            let dispatch_ret = {
                let _guard = if !fastmem_base.is_null() {
                    Some(
                        self.fault_slot
                            .arm(fastmem_base as usize, self.cache.fault_sites()),
                    )
                } else {
                    None
                };
                // SAFETY: `self.vu_jit` is exclusively owned here and is NOT accessed through any
                // `&self` or `&mut self` reference anywhere inside this block while `_vu_guard`
                // is live; `VuJit` never calls back into `EeJit` (strictly non-reentrant).
                let _vu_guard = unsafe { helpers::ActiveVuJitGuard::arm(&mut self.vu_jit) };

                // SAFETY: Every non-empty `L1BlockEntry` and patched direct link points into a
                // live W^X slab owned by `self.cache`; `cpu` and `bus` are exclusively borrowed;
                // `_guard` keeps the sorted fault table registered for the entire hot dispatch loop.
                unsafe {
                    trampoline.run_l1_loop(cpu, bus, fastmem_base, bitmap_ptr, l1_ptr, fpu_mode)
                }
            };

            let executed_here = dispatch_ret & 0x3FFF_FFFF;
            self.cache.stats.blocks_executed += executed_here;
            if (dispatch_ret & 0x8000_0000) != 0 {
                let src_pc = (dispatch_ret >> 32) as u32;
                let _ = self.cache.try_link_existing(src_pc, cpu.pc);
            } else if (dispatch_ret & 0x4000_0000) != 0 {
                let granule_idx = (dispatch_ret >> 32) as u32;
                let _ = self.cache.invalidate_ram_granule(granule_idx);
            }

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
                    bus.step_timers_with_vu(1, &mut self.vu_jit);
                    cpu.cycle_countdown = cpu.cycle_countdown.saturating_sub(1);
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
                let budget = cpu.compute_batch_budget(bus, remaining);
                cpu.begin_batch_window(budget);

                self.run_armed_sub_batch(cpu, bus, None);

                let sub_ran = cpu.finish_batch_window_with_vu(bus, budget, &mut self.vu_jit);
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
                    bus.step_timers_with_vu(delta as u32, &mut self.vu_jit);
                    let _ = hle.try_dispatch_hle_irq(cpu, bus);
                    total_ran = total_ran.saturating_add(1);
                    continue;
                }

                if cpu.check_and_service_interrupts(bus) {
                    cpu.advance_cop0_count(1);
                    bus.step_timers_with_vu(1, &mut self.vu_jit);
                    cpu.cycle_countdown = cpu.cycle_countdown.saturating_sub(1);
                    total_ran = total_ran.saturating_add(1);
                    continue;
                }

                let first_pc = cpu.pc;
                if (first_pc & 3) != 0 {
                    cpu.raise_address_error(first_pc, false);
                    cpu.advance_cop0_count(1);
                    bus.step_timers_with_vu(1, &mut self.vu_jit);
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
                    bus.step_timers_with_vu(1, &mut self.vu_jit);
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

                let sub_ran = cpu.finish_batch_window_with_vu(bus, budget, &mut self.vu_jit);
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

    const fn asm_rtype(rs: u32, rt: u32, rd: u32, shamt: u32, funct: u32) -> u32 {
        asm_special(rs, rt, rd, shamt, funct)
    }

    const fn asm_itype(opcode: u32, rs: u32, rt: u32, imm16: u16) -> u32 {
        (opcode << 26) | (rs << 21) | (rt << 16) | (imm16 as u32)
    }

    const fn asm_jtype(opcode: u32, target_pc: u32) -> u32 {
        (opcode << 26) | ((target_pc >> 2) & 0x03FF_FFFF)
    }

    #[cfg(target_arch = "x86_64")]
    fn read_host_mxcsr() -> u32 {
        let mut mxcsr: u32 = 0;
        // SAFETY: `stmxcsr` stores the current thread's 32-bit SSE control/status register into
        // our aligned local `u32` stack variable without modifying flags or other memory.
        unsafe {
            std::arch::asm!(
                "stmxcsr [{}]",
                in(reg) &mut mxcsr,
                options(nostack, preserves_flags),
            );
        }
        mxcsr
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

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn jit_direct_link_and_smc_unlink_safety() {
        // Page A (0x0010_0000): calls Page B (0x0010_1000) in a loop, then patches Page B via SMC
        // and calls Page B again. Must unlink A->B cleanly on SMC so the patched instruction runs.
        let page_a = [
            asm_itype(0x09, 0, 8, 2), // 0x00: addiu $t0, $zero, 2
            // loop @ 0x0010_0004:
            asm_jtype(0x03, 0x0010_1000), // 0x04: jal 0x0010_1000 (direct link A -> B)
            0x0000_0000,                  // 0x08: nop
            asm_itype(0x09, 8, 8, -1i16 as u16), // 0x0C: addiu $t0, $t0, -1
            asm_itype(0x05, 8, 0, -4i16 as u16), // 0x10: bne $t0, $zero, 0x04 (self-link loop!)
            0x0000_0000,                  // 0x14: nop
            // Overwrite 0x0010_1000 (`addiu $v0, $v0, 1` -> `addiu $v0, $v0, 10`)
            asm_itype(0x0F, 0, 9, 0x0010),  // 0x18: lui $t1, 0x0010
            asm_itype(0x0F, 0, 10, 0x2442), // 0x1C: lui $t2, 0x2442
            asm_itype(0x0D, 10, 10, 10),    // 0x20: ori $t2, $t2, 10 (`addiu $v0, $v0, 10`)
            asm_itype(0x2B, 9, 10, 0x1000), // 0x24: sw $t2, 0x1000($t1) -> SMC on Page B!
            asm_jtype(0x03, 0x0010_1000),   // 0x28: jal 0x0010_1000 (must execute patched B!)
            0x0000_0000,                    // 0x2C: nop
            0x0000_0000,                    // 0x30: nop
        ];
        let page_b = [
            asm_itype(0x09, 2, 2, 1),     // 0x00: addiu $v0, $v0, 1
            asm_rtype(31, 0, 0, 0, 0x08), // 0x04: jr $ra
            0x0000_0000,                  // 0x08: nop
        ];

        let mut cpu_i = EeCpuState::new();
        let mut bus_i = Bus::new();
        load_program(&mut cpu_i, &mut bus_i, 0x0010_0000, &page_a);
        for (i, &w) in page_b.iter().enumerate() {
            bus_i.write32(0x0010_1000 + (i as u32) * 4, w);
        }

        let mut cpu_j = EeCpuState::new();
        let mut bus_j = Bus::new_with_vmem(VmemConfig {
            enable_os_fastmem: true,
        });
        load_program(&mut cpu_j, &mut bus_j, 0x0010_0000, &page_a);
        for (i, &w) in page_b.iter().enumerate() {
            bus_j.write32(0x0010_1000 + (i as u32) * 4, w);
        }
        let mut jit = EeJit::new(JitConfig::default());

        // Total cycles: 1 + 2*(2 + 3 + 3) + 6 + 3 + 1 = 27 -> run exact 32 cycles
        let cycles = 32;
        let ran_i = cpu_i.run_batch(&mut bus_i, cycles);
        let ran_j = jit.run_batch(&mut cpu_j, &mut bus_j, cycles);
        assert_eq!(ran_j, ran_i);
        assert_cpu_parity(&cpu_i, &cpu_j);
        assert_eq!(cpu_j.gpr_u32(2), 12);
        assert!(jit.stats().links_patched >= 2);
        assert!(jit.stats().links_unlinked >= 1);
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn jit_jr_jalr_inline_l1_dispatch_and_miss() {
        // Exercises repeated `JAL` + `JR $ra` inline L1 hits plus unaligned `JR 0xFFFF_FFFF` (`AdEL`)
        // to verify Guardrail #2 (full 32-bit alignment + tag check prevents matching EMPTY slot).
        let code = [
            asm_itype(0x09, 0, 8, 5),            // 0x00: addiu $t0, $zero, 5
            asm_jtype(0x03, 0x0010_0040),        // 0x04: jal func
            0x0000_0000,                         // 0x08: nop
            asm_itype(0x09, 8, 8, -1i16 as u16), // 0x0C: addiu $t0, $t0, -1
            asm_itype(0x05, 8, 0, -4i16 as u16), // 0x10: bne $t0, $zero, 0x04
            0x0000_0000,                         // 0x14: nop
            // Now test `jr $t1` with `$t1 = 0xFFFF_FFFF` (must miss L1 and raise AdEL on next fetch!)
            asm_itype(0x09, 0, 9, -1i16 as u16), // 0x18: addiu $t1, $zero, -1 (`0xFFFF_FFFF`)
            asm_rtype(9, 0, 0, 0, 0x08),         // 0x1C: jr $t1
            0x0000_0000,                         // 0x20: nop
        ];
        let func = [
            asm_itype(0x09, 2, 2, 7),     // 0x40: addiu $v0, $v0, 7
            asm_rtype(31, 0, 0, 0, 0x08), // 0x44: jr $ra
            0x0000_0000,                  // 0x48: nop
        ];

        let mut cpu_i = EeCpuState::new();
        let mut bus_i = Bus::new();
        load_program(&mut cpu_i, &mut bus_i, 0x0010_0000, &code);
        for (i, &w) in func.iter().enumerate() {
            bus_i.write32(0x0010_0040 + (i as u32) * 4, w);
        }

        let mut cpu_j = EeCpuState::new();
        let mut bus_j = Bus::new_with_vmem(VmemConfig {
            enable_os_fastmem: true,
        });
        load_program(&mut cpu_j, &mut bus_j, 0x0010_0000, &code);
        for (i, &w) in func.iter().enumerate() {
            bus_j.write32(0x0010_0040 + (i as u32) * 4, w);
        }
        let mut jit = EeJit::new(JitConfig::default());

        let cycles = 1 + 5 * 8 + 4;
        let ran_i = cpu_i.run_batch(&mut bus_i, cycles);
        let ran_j = jit.run_batch(&mut cpu_j, &mut bus_j, cycles);
        assert_eq!(ran_j, ran_i);
        assert_cpu_parity(&cpu_i, &cpu_j);
        assert_eq!(cpu_j.gpr_u32(2), 35);
        assert_eq!(
            cpu_j.cop0_regs[ps2_core::ee::cop0_reg::BAD_VADDR],
            0xFFFF_FFFF
        );
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn jit_gpr_regalloc_mixed_scalar_lq_sq_and_veh_cold_flush() {
        // Exercises:
        // 1. Hot scalar regalloc ($t0, $t1, $t2) preserving upper 64 bits `GPR[64..127]`.
        // 2. Mixed scalar + `SQ` (must flush dirty low64 before 128-bit store) + `LQ` (must invalidate scalar reg).
        // 3. Non-exiting `--no-fastmem` slow load targeting an allocated GPR `rt` (Guardrail #1),
        //    plus first-use `SW` of an allocated GPR `$s0` (`$16`) followed by scalar read of `$s0`.
        // 4. Live VEH MMIO trap flushing prior dirty allocated scalar GPRs before early exit!
        let code = [
            asm_itype(0x0F, 0, 8, 0x0010), // lui $t0, 0x0010 (RAM scratch @ 0x0010_4000)
            asm_itype(0x0D, 8, 8, 0x4000), // ori $t0, $t0, 0x4000
            asm_itype(0x2B, 8, 16, 0x0030), // sw $s0, 0x30($t0) (FIRST use of allocated $s0!)
            asm_itype(0x09, 16, 16, 7),    // addiu $s0, $s0, 7 (must see real $s0 after SlowWrite!)
            asm_itype(0x09, 16, 16, 2), // addiu $s0, $s0, 2 (ensures $s0 has >= 3 uses -> allocated)
            asm_itype(0x09, 9, 9, 10),  // addiu $t1, $t1, 10 (dirty scalar write; keeps upper 64!)
            asm_itype(0x09, 9, 9, 5),   // addiu $t1, $t1, 5
            asm_itype(0x1F, 8, 9, 0x0000), // sq $t1, 0($t0) (must include dirty $t1 low64 + original hi64!)
            asm_itype(0x2B, 8, 9, 0x0020), // sw $t1, 0x20($t0)
            asm_itype(0x23, 8, 9, 0x0020), // lw $t1, 0x20($t0) (targets allocated $t1!)
            asm_itype(0x09, 9, 9, 3),      // addiu $t1, $t1, 3 (must use newly loaded value!)
            asm_itype(0x1E, 8, 10, 0x0000), // lq $t2, 0($t0)
            asm_itype(0x09, 10, 10, 1), // addiu $t2, $t2, 1 (reads low64 after LQ, preserves hi64!)
            // Now dirty $t1 again right before a live VEH MMIO read of T0_COUNT!
            asm_itype(0x09, 9, 9, 100),      // addiu $t1, $t1, 100
            asm_itype(0x0F, 0, 11, 0x1000),  // lui $t3, 0x1000
            asm_itype(0x23, 11, 12, 0x0000), // lw $t4, 0($t3) -> MMIO T0_COUNT trap!
        ];

        for enable_fastmem in [true, false] {
            let mut cpu_i = EeCpuState::new();
            let mut bus_i = Bus::new();
            bus_i.write32(0x1000_0010, 0x0080);
            cpu_i.set_gpr_128(
                9,
                ps2_common::Reg128::from_u64_pair(2, 0xCAFE_BABE_DEAD_BEEF),
            );
            cpu_i.set_gpr_u64(16, 0x0012_3400);
            load_program(&mut cpu_i, &mut bus_i, 0x0010_0000, &code);

            let mut cpu_j = EeCpuState::new();
            let mut bus_j = Bus::new_with_vmem(VmemConfig {
                enable_os_fastmem: enable_fastmem,
            });
            bus_j.write32(0x1000_0010, 0x0080);
            cpu_j.set_gpr_128(
                9,
                ps2_common::Reg128::from_u64_pair(2, 0xCAFE_BABE_DEAD_BEEF),
            );
            cpu_j.set_gpr_u64(16, 0x0012_3400);
            load_program(&mut cpu_j, &mut bus_j, 0x0010_0000, &code);
            let mut jit = EeJit::new(JitConfig {
                enable_fastmem,
                ..JitConfig::default()
            });

            let ran_i = cpu_i.run_batch(&mut bus_i, code.len() as u32);
            let ran_j = jit.run_batch(&mut cpu_j, &mut bus_j, code.len() as u32);
            assert_eq!(ran_j, ran_i);
            assert_cpu_parity(&cpu_i, &cpu_j);
            assert_eq!(cpu_j.gpr_128(9).hi_u64(), 0xCAFE_BABE_DEAD_BEEF);
            assert_eq!(cpu_j.gpr_128(10).hi_u64(), 0xCAFE_BABE_DEAD_BEEF);
            assert_eq!(cpu_j.gpr_u32(9), 120);
            assert_eq!(cpu_j.gpr_u32(10), 18);
            assert_eq!(cpu_j.gpr_u32(16), 0x0012_3409);
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn jit_mmi_parity_across_sse2_sse41_avx2_tiers() {
        const fn mmi(rs: u32, rt: u32, rd: u32, shamt: u32, funct: u32) -> u32 {
            (0x1C << 26) | (rs << 21) | (rt << 16) | (rd << 11) | (shamt << 6) | funct
        }
        let code = [
            // Saturating arithmetic, MIN/MAX, PABSW/PABSH (`MIN` saturation), PPAC*, PEXT5/PPAC5
            mmi(1, 2, 3, 0x10, 0x08),   // PADDSW $3, $1, $2
            mmi(1, 2, 4, 0x11, 0x08),   // PSUBSW $4, $1, $2
            mmi(1, 2, 5, 0x03, 0x08),   // PMAXW  $5, $1, $2
            mmi(1, 2, 6, 0x03, 0x28),   // PMINW  $6, $1, $2
            mmi(0, 1, 7, 0x01, 0x28),   // PABSW  $7, $1 (includes i32::MIN!)
            mmi(0, 1, 8, 0x05, 0x28),   // PABSH  $8, $1 (includes i16::MIN!)
            mmi(1, 2, 9, 0x10, 0x28),   // PADDUW $9, $1, $2
            mmi(1, 2, 10, 0x11, 0x28),  // PSUBUW $10, $1, $2
            mmi(1, 2, 11, 0x17, 0x08),  // PPACH  $11, $1, $2
            mmi(1, 2, 12, 0x1B, 0x08),  // PPACB  $12, $1, $2
            mmi(0, 1, 13, 0x1E, 0x08),  // PEXT5  $13, $1
            mmi(0, 13, 14, 0x1F, 0x08), // PPAC5 $14, $13
            // Variable word shifts (Guardrail #3: 2-lane 32->64 sign extension!)
            mmi(2, 1, 15, 0x02, 0x09), // PSLLVW $15, $1, $2
            mmi(2, 1, 16, 0x03, 0x09), // PSRLVW $16, $1, $2
            mmi(2, 1, 17, 0x03, 0x29), // PSRAVW $17, $1, $2
            // Funnel shift QFSRV with non-zero SA
            (0x01 << 26) | (0x18 << 16) | 7, // MTSAB $zero, 7
            mmi(1, 2, 18, 0x1B, 0x28),       // QFSRV $18, $1, $2
            // Parallel halfword multiply/add/sub + PMFHL
            mmi(1, 2, 19, 0x1C, 0x09), // PMULTH $19, $1, $2
            mmi(1, 2, 20, 0x10, 0x09), // PMADDH $20, $1, $2
            mmi(1, 2, 21, 0x15, 0x09), // PHMSBH $21, $1, $2
            mmi(0, 0, 22, 0x01, 0x30), // PMFHL.UW $22
            mmi(0, 0, 23, 0x02, 0x30), // PMFHL.SLW $23
            mmi(0, 0, 24, 0x04, 0x30), // PMFHL.SH $24
            // PLZCW edge cases: 0, -1, i32::MAX (0x7FFF_FFFF -> 0), i32::MIN (0x8000_0000 -> 0)
            mmi(0, 0, 25, 0x00, 0x04), // PLZCW $25, $0 (both words 0 -> 0x1F_0000_001F)
            mmi(1, 0, 26, 0x00, 0x04), // PLZCW $26, $1
            mmi(28, 0, 27, 0x00, 0x04), // PLZCW $27, $28 (0x8000_0000 | 0x7FFF_FFFF -> 0 | 0)
        ];

        let tiers = [
            Some(HostCpuFeatures::SSE2_ONLY),
            Some(HostCpuFeatures::SSE41_ONLY),
            None, // Native host (AVX2+FMA on modern x86-64)
        ];

        for tier in tiers {
            let mut cpu_i = EeCpuState::new();
            let mut bus_i = Bus::new();
            cpu_i.set_gpr_128(
                1,
                ps2_common::Reg128::from_u32x4(0x8000_0000, 0x7FFF_8000, 0xFFFF_FFF0, 0x1234_5678),
            );
            cpu_i.set_gpr_128(
                2,
                ps2_common::Reg128::from_u32x4(0x0000_0001, 0x7FFF_FFFF, 0x0000_0003, 0x8000_0001),
            );
            cpu_i.set_gpr_u64(28, 0x8000_0000_7FFF_FFFF);
            load_program(&mut cpu_i, &mut bus_i, 0x0010_0000, &code);

            let mut cpu_j = cpu_i.clone();
            let mut bus_j = Bus::new_with_vmem(VmemConfig {
                enable_os_fastmem: true,
            });
            load_program(&mut cpu_j, &mut bus_j, 0x0010_0000, &code);
            let mut jit = EeJit::new(JitConfig {
                enable_fastmem: true,
                fpu_mode: JitFpuMode::Exact,
                feature_clamp: tier,
            });

            let ran_i = cpu_i.run_batch(&mut bus_i, code.len() as u32);
            let ran_j = jit.run_batch(&mut cpu_j, &mut bus_j, code.len() as u32);
            assert_eq!(ran_j, ran_i);
            assert_cpu_parity(&cpu_i, &cpu_j);
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn jit_cop1_exact_and_fast_host_clamp_mxcsr_restore() {
        const fn cop1_s(ft: u32, fs: u32, fd: u32, funct: u32) -> u32 {
            (0x11 << 26) | (0x10 << 21) | (ft << 16) | (fs << 11) | (fd << 6) | funct
        }
        let code = [
            // LWC1 / SWC1 fastmem + MAX.S/MIN.S (+0.0 vs -0.0, exp 0xFF) + CVT.W.S (+0xFF, -2^31)
            // + CVT.S.W + C.LT.S + BC1T fused branch + ADD.S/MUL.S/MADD.S
            asm_itype(0x0F, 0, 8, 0x0010), // lui $t0, 0x0010
            asm_itype(0x31, 8, 1, 0x4000), // lwc1 $f1, 0x4000($t0) (+0.0)
            asm_itype(0x31, 8, 2, 0x4004), // lwc1 $f2, 0x4004($t0) (-0.0)
            asm_itype(0x31, 8, 3, 0x4008), // lwc1 $f3, 0x4008($t0) (+exp 0xFF = 0x7F80_0000)
            asm_itype(0x31, 8, 4, 0x400C), // lwc1 $f4, 0x400C($t0) (-2^31 = 0xCF00_0000)
            cop1_s(2, 1, 5, 0x28),         // max.s $f5, $f1, $f2 (+0.0 > -0.0 => +0.0)
            cop1_s(2, 1, 6, 0x29),         // min.s $f6, $f1, $f2 (-0.0)
            cop1_s(0, 3, 7, 0x24),         // cvt.w.s $f7, $f3 (+exp 0xFF -> i32::MAX 0x7FFF_FFFF!)
            cop1_s(0, 4, 8, 0x24),         // cvt.w.s $f8, $f4 (-2^31 -> i32::MIN 0x8000_0000!)
            (0x11 << 26) | (0x14 << 21) | (7 << 11) | (9 << 6) | 0x20, // cvt.s.w $f9, $f7
            cop1_s(3, 4, 0, 0x34),         // c.lt.s $f4, $f3 (-2^31 < +exp 0xFF => C=1)
            (0x11 << 26) | (0x08 << 21) | (0x01 << 16) | 2, // bc1t +2 (skip next after delay)
            asm_itype(0x09, 0, 10, 42),    // delay slot: addiu $t2, $zero, 42
            asm_itype(0x09, 0, 11, 99),    // skipped
            // Target: ADD.S, MULA.S, MADD.S, SWC1
            cop1_s(9, 4, 10, 0x00),         // add.s $f10, $f4, $f9
            cop1_s(9, 10, 0, 0x1A),         // mula.s $f10, $f9
            cop1_s(9, 10, 11, 0x1C),        // madd.s $f11, $f10, $f9
            asm_itype(0x39, 8, 11, 0x4010), // swc1 $f11, 0x4010($t0)
        ];

        // 1. Exact mode: 100% bit-exact parity vs interpreter (incl. FCR31 flags & exp 0xFF)
        let mut cpu_i = EeCpuState::new();
        let mut bus_i = Bus::new();
        bus_i.write32(0x0010_4000, 0x0000_0000);
        bus_i.write32(0x0010_4004, 0x8000_0000);
        bus_i.write32(0x0010_4008, 0x7F80_0000);
        bus_i.write32(0x0010_400C, 0xCF00_0000);
        load_program(&mut cpu_i, &mut bus_i, 0x0010_0000, &code);

        let mut cpu_j = EeCpuState::new();
        let mut bus_j = Bus::new_with_vmem(VmemConfig {
            enable_os_fastmem: true,
        });
        bus_j.write32(0x0010_4000, 0x0000_0000);
        bus_j.write32(0x0010_4004, 0x8000_0000);
        bus_j.write32(0x0010_4008, 0x7F80_0000);
        bus_j.write32(0x0010_400C, 0xCF00_0000);
        load_program(&mut cpu_j, &mut bus_j, 0x0010_0000, &code);
        let mut jit_exact = EeJit::new(JitConfig::default());

        let ran_i = cpu_i.run_batch(&mut bus_i, 17);
        let ran_j = jit_exact.run_batch(&mut cpu_j, &mut bus_j, 17);
        assert_eq!(ran_j, ran_i);
        assert_cpu_parity(&cpu_i, &cpu_j);
        assert_eq!(cpu_j.fpr[5], 0x0000_0000);
        assert_eq!(cpu_j.fpr[6], 0x8000_0000);
        assert_eq!(cpu_j.fpr[7], 0x7FFF_FFFF);
        assert_eq!(cpu_j.fpr[8], 0x8000_0000);
        assert_eq!(cpu_j.gpr_u32(10), 42);
        assert_eq!(cpu_j.gpr_u32(11), 0);

        // 2. FastHostClamp mode: must clamp `NaN`/`Inf` inputs & restore host MXCSR bit-identically!
        let mxcsr_before = read_host_mxcsr();
        let mut cpu_fast = EeCpuState::new();
        let mut bus_fast = Bus::new_with_vmem(VmemConfig {
            enable_os_fastmem: true,
        });
        bus_fast.write32(0x0010_4000, 0x0000_0000);
        bus_fast.write32(0x0010_4004, 0x8000_0000);
        bus_fast.write32(0x0010_4008, 0x7F80_0000);
        bus_fast.write32(0x0010_400C, 0xCF00_0000);
        load_program(&mut cpu_fast, &mut bus_fast, 0x0010_0000, &code);
        let mut jit_fast = EeJit::new(JitConfig {
            enable_fastmem: true,
            fpu_mode: JitFpuMode::FastHostClamp,
            feature_clamp: None,
        });
        let ran_fast = jit_fast.run_batch(&mut cpu_fast, &mut bus_fast, 17);
        let mxcsr_after = read_host_mxcsr();
        assert_eq!(ran_fast, ran_i);
        assert_eq!(
            mxcsr_after, mxcsr_before,
            "FastHostClamp must restore host MXCSR bit-identically on trampoline exit"
        );
        assert_eq!(cpu_fast.fpr[7], 0x7FFF_FFFF);
        assert_eq!(cpu_fast.fpr[8], 0x8000_0000);
        // Verify FastHostClamp actually clamps `exp=0xFF` (`0x7FFF_FFFF` / `0xFFFF_FFFF`) to `±0x7F7F_FFFF`:
        let clamp_code = [
            cop1_s(2, 1, 3, 0x00), // ADD.S $f3, $f1(+NaN), $f2(+0.0) -> +0x7F7F_FFFF
            cop1_s(2, 4, 5, 0x00), // ADD.S $f5, $f4(-NaN), $f2(+0.0) -> -0xFF7F_FFFF
        ];
        cpu_fast.fpr[1] = 0x7FFF_FFFF;
        cpu_fast.fpr[2] = 0x0000_0000;
        cpu_fast.fpr[4] = 0xFFFF_FFFF;
        load_program(&mut cpu_fast, &mut bus_fast, 0x0010_2000, &clamp_code);
        jit_fast.run_batch(&mut cpu_fast, &mut bus_fast, 64);
        assert_eq!(cpu_fast.fpr[3], 0x7F7F_FFFF);
        assert_eq!(cpu_fast.fpr[5], 0xFF7F_FFFF);

        // 3. CU1 == 0 usability trap check (`CoprocessorUnusable`, Cause.CE = 1)
        let mut cpu_cu_i = EeCpuState::new();
        cpu_cu_i.cop0_regs[ps2_core::ee::cop0_reg::STATUS] &= !(1 << 29);
        let mut bus_cu_i = Bus::new();
        load_program(
            &mut cpu_cu_i,
            &mut bus_cu_i,
            0x0010_0000,
            &[cop1_s(0, 1, 2, 0x06)],
        );

        let mut cpu_cu_j = cpu_cu_i.clone();
        let mut bus_cu_j = Bus::new_with_vmem(VmemConfig {
            enable_os_fastmem: true,
        });
        load_program(
            &mut cpu_cu_j,
            &mut bus_cu_j,
            0x0010_0000,
            &[cop1_s(0, 1, 2, 0x06)],
        );
        let mut jit_cu = EeJit::new(JitConfig::default());
        cpu_cu_i.run_batch(&mut bus_cu_i, 1);
        jit_cu.run_batch(&mut cpu_cu_j, &mut bus_cu_j, 1);
        assert_cpu_parity(&cpu_cu_i, &cpu_cu_j);
    }

    #[test]
    fn jit_eeload_fast_boot_matches_interpreter_instr_pc_and_sif0_exec_at_0x00100000() {
        // Part A: Verify `--fast-boot` `EELOAD` `SYSCALL 0x3D` hook fires identically on
        // `instr_pc == 0x0008_2080` under both interpreter and `EeJit` (`fastmem=true`),
        // including when `0x0008_2080` is reached mid-block after `0x0008_207C`!
        let setup_eeload = |cpu: &mut EeCpuState, bus: &mut Bus| {
            bus.write32(0x0008_2040, 0x3C07_0009);
            bus.write32(0x0008_2054, 0x24E7_3280);
            let crt0 = [
                0x2403_003D, // 0x0008_207C: addiu $v1, $zero, 0x3D
                0x0000_000C, // 0x0008_2080: syscall (SetupHeap)
                0x0C02_0E28, // 0x0008_2084: jal FlushCache
                0x0000_202D, // 0x0008_2088: daddu $a0, $zero, $zero
                0x4200_0038, // 0x0008_208C: ei
                0x3C02_0009, // 0x0008_2090: lui $v0, 0x0009
                0x2442_3280, // 0x0008_2094: addiu $v0, $v0, 0x3280
                0x8C44_0000, // 0x0008_2098: lw $a0, 0($v0)
                0x0C02_08E2, // 0x0008_209C: jal 0x0008_2388
                0x2445_0004, // 0x0008_20A0: addiu $a1, $v0, 4
            ];
            load_program(cpu, bus, 0x0008_207C, &crt0);
            bus.write32(0x0008_2388, 0x3C14_0009); // lui $s4, 0x0009
            bus.write32(0x0008_238C, 0x2694_FF88); // addiu $s4, $s4, -120 (0x0008_FF88)
            for (i, &b) in b"rom0:OSDSYS\0".iter().enumerate() {
                bus.write8(0x0009_0780 + i as u32, b);
            }
            bus.write32(0x0008_FF8C, 0x0009_0780); // s4[1] -> "rom0:OSDSYS"
            bus.write32(0x0009_3280, 0);
            bus.enable_fast_boot(
                "cdrom0:\\TEST.ELF;1",
                "",
                0x0009_3280,
                0x0008_2388,
                0x0008_FF8C,
            )
            .expect("enable fast_boot");
        };

        let mut cpu_i = EeCpuState::new();
        let mut bus_i = Bus::new();
        setup_eeload(&mut cpu_i, &mut bus_i);

        let mut cpu_j = EeCpuState::new();
        let mut bus_j = Bus::new_with_vmem(VmemConfig {
            enable_os_fastmem: true,
        });
        setup_eeload(&mut cpu_j, &mut bus_j);
        let mut jit = EeJit::new(JitConfig::default());

        let ran_i = cpu_i.run_batch(&mut bus_i, 2);
        let ran_j = jit.run_batch(&mut cpu_j, &mut bus_j, 2);
        assert_eq!(ran_i, ran_j);
        assert_cpu_parity(&cpu_i, &cpu_j);
        assert_eq!(bus_i.fast_boot, bus_j.fast_boot);
        assert!(bus_j.fast_boot.as_ref().unwrap().triggered);
        assert_eq!(bus_j.read32(0x0009_3280), 0);
        assert_eq!(bus_j.read32(0x0008_FF8C), 0x0009_32C4);
        for off in 0..32u32 {
            assert_eq!(
                bus_i.read8(0x0009_32C4 + off),
                bus_j.read8(0x0009_32C4 + off),
                "EELOAD fast-boot target mismatch at +0x{off:X}"
            );
        }

        // Part B: Verify `EeJit` executes freshly `SIF0` DMA-loaded guest code at `0x0010_0000`
        // cleanly (both via `EeDmac` RDRAM dirty bitmap AND after `CACHE 0x07` `FlushCache`).
        let old_code = [
            asm_itype(0x09, 0, 8, 0x0011), // addiu $t0, $zero, 0x11
            asm_itype(0x09, 0, 9, 0x0022), // addiu $t1, $zero, 0x22
            0x0000_0000,                   // nop
            0x0000_0000,                   // nop
        ];
        load_program(&mut cpu_j, &mut bus_j, 0x0010_0000, &old_code);
        jit.run_batch(&mut cpu_j, &mut bus_j, 2);
        assert_eq!(cpu_j.gpr_u32(8), 0x11);
        assert_eq!(cpu_j.gpr_u32(9), 0x22);

        // Overwrite `0x0010_0000` with 1 QWC (4 new instructions) via real EE DMAC Ch 5 (`SIF0`).
        let new_code = [
            asm_itype(0x09, 0, 8, 0x00AA), // addiu $t0, $zero, 0xAA
            asm_itype(0x09, 0, 9, 0x00BB), // addiu $t1, $zero, 0xBB
            0x0000_0000,                   // nop
            0x0000_0000,                   // nop
        ];
        for &w in &new_code {
            assert!(bus_j.sif.sif0_push_word(w));
        }
        // Enable DMAC (`D_CTRL = 1`), configure `D5_MADR = 0x0010_0000`, `D5_QWC = 1`, `D5_CHCR = 0x100` (Normal, STR=1).
        bus_j.write32(0x1000_E000, 1);
        bus_j.write32(0x1000_C010, 0x0010_0000);
        bus_j.write32(0x1000_C020, 1);
        bus_j.write32(0x1000_C000, 0x0000_0100);
        // Step scheduler enough cycles for BUSCLK `DmacTick` to transfer the QWC from `sif0_fifo` to RDRAM.
        bus_j.step_timers(16);
        assert!(
            bus_j.has_smc_dirty_granules(),
            "SIF0 DMA write to 0x0010_0000 must mark DMAC SMC dirty bitmap"
        );
        assert_eq!(bus_j.read32(0x0010_0000), new_code[0]);

        // Jump straight back to `0x0010_0000` (even BEFORE explicit FlushCache, DMAC SMC must invalidate!).
        cpu_j.pc = 0x0010_0000;
        cpu_j.next_pc = 0x0010_0004;
        cpu_j.in_delay_slot = false;
        jit.run_batch(&mut cpu_j, &mut bus_j, 2);
        assert_eq!(
            cpu_j.gpr_u32(8),
            0xAA,
            "EeJit must execute freshly SIF0-loaded code at 0x0010_0000"
        );
        assert_eq!(cpu_j.gpr_u32(9), 0xBB);
    }

    #[test]
    fn jit_granule_smc_isolates_same_4k_page_siblings_and_invalidates_unaligned_dma_range() {
        // Place four 2-instruction blocks inside ONE 4 KB page (`0x0010_0000..0x0010_0FFF`) on
        // four distinct 256-byte (`1 << SMC_GRANULE_SHIFT`) granules:
        // - Granule `0x1000` (`0x0010_0000`): untouched neighbor before
        // - Granule `0x1001` (`0x0010_0180`): mid-granule start target
        // - Granule `0x1002` (`0x0010_0220`): mid-granule end target
        // - Granule `0x1003` (`0x0010_0300`): untouched neighbor after
        let mut cpu = EeCpuState::new();
        let mut bus = Bus::new_with_vmem(VmemConfig {
            enable_os_fastmem: true,
        });
        let mut jit = EeJit::new(JitConfig::default());

        let write_block = |bus: &mut Bus, addr: u32, imm: u16| {
            bus.write32(addr, asm_itype(0x09, 0, 8, imm)); // addiu $t0, $zero, imm
            bus.write32(addr + 4, 0x03E0_0008); // jr $ra (terminates block cleanly at 3 insns = 12 B)
            bus.write32(addr + 8, 0); // nop (delay slot)
        };
        write_block(&mut bus, 0x0010_0000, 0x11);
        write_block(&mut bus, 0x0010_0180, 0x22);
        write_block(&mut bus, 0x0010_0220, 0x33);
        write_block(&mut bus, 0x0010_0300, 0x44);

        // Compile and run all 4 blocks once (`max_insns = 3`, strictly contained within 1 granule each).
        for &(pc, expected) in &[
            (0x0010_0000u32, 0x11u32),
            (0x0010_0180, 0x22),
            (0x0010_0220, 0x33),
            (0x0010_0300, 0x44),
        ] {
            cpu.pc = pc;
            cpu.next_pc = pc + 4;
            cpu.in_delay_slot = false;
            cpu.gpr[31] = ps2_common::Reg128::from_u64_pair(u64::from(pc + 12), 0);
            jit.run_batch(&mut cpu, &mut bus, 3);
            assert_eq!(cpu.gpr_u32(8), expected);
        }
        let compiled_before = jit.stats().blocks_compiled;
        assert_eq!(compiled_before, 4);
        let inv_before = jit.stats().smc_bus_dmac_inv;

        // Patch raw RAM directly at `0x0010_0180` and `0x0010_0220` and notify `EeDmac` with an
        // unaligned range `[0x0010_0173, 0x0010_022B)` starting mid-granule `0x1001` and ending
        // mid-granule `0x1002` (must NOT touch sibling granules `0x1000` or `0x1003`!).
        let patch_raw = |bus: &mut Bus, addr: u32, imm: u16| {
            let insn = asm_itype(0x09, 0, 8, imm).to_le_bytes();
            let off = addr as usize;
            bus.ram[off..off + 4].copy_from_slice(&insn);
        };
        patch_raw(&mut bus, 0x0010_0180, 0x2A);
        patch_raw(&mut bus, 0x0010_0220, 0x3B);
        bus.dmac.mark_ram_dirty_range(0x0010_0173, 0x00B8);
        assert!(bus.has_smc_dirty_granules());

        // Re-run untouched neighbors (`0x0010_0000` and `0x0010_0300`): must stay cached (0 new compiles!).
        for &(pc, expected) in &[(0x0010_0000u32, 0x11u32), (0x0010_0300, 0x44)] {
            cpu.pc = pc;
            cpu.next_pc = pc + 4;
            cpu.in_delay_slot = false;
            cpu.gpr[31] = ps2_common::Reg128::from_u64_pair(u64::from(pc + 12), 0);
            jit.run_batch(&mut cpu, &mut bus, 3);
            assert_eq!(cpu.gpr_u32(8), expected);
        }
        assert_eq!(
            jit.stats().blocks_compiled,
            compiled_before,
            "sibling granules 0x1000 and 0x1003 in the same 4 KB page must not be invalidated"
        );
        assert_eq!(
            jit.stats().smc_bus_dmac_inv,
            inv_before + 2,
            "only the 2 mid-granule DMA target granules (0x1001, 0x1002) must invalidate"
        );

        // Re-run both invalidated target blocks: must recompile and execute the updated code!
        for &(pc, expected) in &[(0x0010_0180u32, 0x2Au32), (0x0010_0220, 0x3B)] {
            cpu.pc = pc;
            cpu.next_pc = pc + 4;
            cpu.in_delay_slot = false;
            cpu.gpr[31] = ps2_common::Reg128::from_u64_pair(u64::from(pc + 12), 0);
            jit.run_batch(&mut cpu, &mut bus, 3);
            assert_eq!(cpu.gpr_u32(8), expected);
        }
        assert_eq!(jit.stats().blocks_compiled, compiled_before + 2);
    }
}

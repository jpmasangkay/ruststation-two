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

#[cfg(target_arch = "x86_64")]
pub mod cache;
pub mod cpu_features;
#[cfg(target_arch = "x86_64")]
pub mod decoder;
#[cfg(target_arch = "x86_64")]
pub mod helpers;
pub mod iop;
pub mod vu;
#[cfg(target_arch = "x86_64")]
pub mod x64;

use ps2_core::bus::Bus;
use ps2_core::ee::{EeCpuState, EeHleState, HleStepResult};
#[cfg(target_arch = "x86_64")]
use ps2_core::ee::{SyscallError, EE_HLE_IRQ_RETURN_RA, EE_HLE_THREAD_EXIT_RA};
#[cfg(target_arch = "x86_64")]
use rustc_hash::{FxHashMap, FxHashSet};

#[cfg(target_arch = "x86_64")]
pub use cache::{CodeCache, CompiledBlock};
pub use cpu_features::HostCpuFeatures;
pub use iop::{IopJit, IopJitStats};
pub use vu::{VuJit, VuJitConfig, VuJitStats};

/// Errors returned when initializing a native JIT recompiler runtime.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum JitError {
    /// Host CPU architecture does not have a native JIT backend implemented.
    UnsupportedArchitecture,
}

impl std::fmt::Display for JitError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::UnsupportedArchitecture => f.write_str("JIT unavailable on this architecture"),
        }
    }
}

impl std::error::Error for JitError {}

/// Runtime telemetry counters for `EeJit`.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct JitStats {
    pub blocks_compiled: u64,
    pub blocks_executed: u64,
    pub smc_invalidations: u64,
    /// Fastmem inline 256-byte SMC store hits that overlapped and invalidated >= 1 compiled block.
    pub smc_fastmem_inv: u64,
    /// Fastmem inline 256-byte SMC store hits whose exact byte range missed all compiled blocks
    /// in the granule (e.g., IRQ stack writes sharing `0x0008_1F00` with the kernel trampoline).
    pub smc_fastmem_false_hits: u64,
    /// Bus/DMAC 256-byte dirty-granule drains that invalidated >= 1 compiled block.
    pub smc_bus_dmac_inv: u64,
    pub icache_invalidations: u64,
    pub tlb_invalidations: u64,
    /// Hot-MMIO VEH slow-path promotions (`VEH_PROMOTE_THRESHOLD`) that invalidated 1 block.
    pub veh_promote_inv: u64,
    pub cache_resets: u64,
    pub bytes_emitted: u64,
    pub links_patched: u64,
    pub links_unlinked: u64,
    /// EE cycles fast-forwarded across statically verified pure event-driven MMIO poll loops.
    pub idle_skip_cycles: u64,
    /// Cumulative host wall time spent in `compile_block` (populated only when `profile_compile_time` is enabled).
    pub compile_ns: u64,
}

/// Hard upper bound on guest instruction PCs promoted to direct slow-path helpers after repeated
/// OS VEH fastmem traps (strict W^X alternative to in-place RWX backpatching).
#[cfg(target_arch = "x86_64")]
const MAX_KNOWN_SLOW_PCS: usize = 8192;
/// Hard upper bound on tracked per-PC VEH fault hit counters.
#[cfg(target_arch = "x86_64")]
const MAX_VEH_TRACKED_PCS: usize = 16384;
/// Hard upper bound on cached static idle-poll loop analyses `(load_pc, post_pc)`.
#[cfg(target_arch = "x86_64")]
const MAX_IDLE_POLL_CACHE_ENTRIES: usize = 4096;
/// Promote a guest load/store PC off the VEH trap path after this many OS faults (keeps one-shot
/// MMIO init writes and single-shot VEH unit tests on fastmem without unnecessary recompilation).
#[cfg(target_arch = "x86_64")]
const VEH_PROMOTE_THRESHOLD: u8 = 2;

/// Active observation of a whitelisted event-driven MMIO poll loop across consecutive sub-batches.
#[cfg(target_arch = "x86_64")]
#[derive(Copy, Clone, Debug)]
struct ActiveIdlePoll {
    ev: helpers::MmioPollLoadEvent,
    info: decoder::IdlePollLoopInfo,
    cycles_since_load: u32,
}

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
    /// Enable cycle-exact idle-poll fast-forward on strictly whitelisted event-driven MMIO
    /// registers (`INTC_STAT`, `DMAC CHCR`, `GS_CSR`). Set to `false` via `--no-idle-skip`.
    pub enable_idle_skip: bool,
}

impl Default for JitConfig {
    fn default() -> Self {
        Self {
            enable_fastmem: true,
            fpu_mode: JitFpuMode::Exact,
            feature_clamp: None,
            enable_idle_skip: true,
        }
    }
}

/// Emotion Engine x86-64 Basic-Block Dynamic Recompiler runtime (owning the coupled `VU0`/`VU1`
/// micro-JIT so EE batches, MMIO flushes, and `COP2` interlocks dispatch VU microprograms natively).
#[cfg(target_arch = "x86_64")]
pub struct EeJit {
    config: JitConfig,
    features: HostCpuFeatures,
    cache: CodeCache,
    vu_jit: VuJit,
    trampoline: Option<x64::JitTrampoline>,
    fault_slot: ps2_common::FastmemFaultSlot,
    veh_fault_hits: FxHashMap<u32, u8>,
    known_slow_pcs: FxHashSet<u32>,
    idle_poll_cache: FxHashMap<(u32, u32), Option<decoder::IdlePollLoopInfo>>,
    active_idle_poll: Option<ActiveIdlePoll>,
    last_icache_epoch: u64,
    last_tlb_epoch: u64,
    last_hle_mode: bool,
    profile_compile_time: bool,
}

#[cfg(target_arch = "x86_64")]
impl EeJit {
    /// Initialize a new [`EeJit`] instance on `x86_64`, probing host SIMD features and building
    /// the shared x86-64 dispatcher trampoline.
    pub fn new(config: JitConfig) -> Result<Self, JitError> {
        let detected = HostCpuFeatures::detect();
        let features = match config.feature_clamp {
            Some(cap) => detected.clamp_to(cap),
            None => detected,
        };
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
        })?;
        Ok(Self {
            config,
            features,
            cache: CodeCache::new(),
            vu_jit,
            trampoline,
            fault_slot: ps2_common::FastmemFaultSlot::new(),
            veh_fault_hits: FxHashMap::default(),
            known_slow_pcs: FxHashSet::default(),
            idle_poll_cache: FxHashMap::default(),
            active_idle_poll: None,
            last_icache_epoch: 0,
            last_tlb_epoch: 0,
            last_hle_mode: false,
            profile_compile_time: false,
        })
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
        self.trampoline.is_some()
    }

    /// Flush compiled EE blocks and VEH fault trackers without touching `VuJit` (used on EE
    /// `CACHE` I-cache invalidations and EE TLB remappings, which never alter VU micro memory).
    fn invalidate_ee_only(&mut self) {
        self.cache.invalidate_all();
        self.veh_fault_hits.clear();
        self.known_slow_pcs.clear();
        self.idle_poll_cache.clear();
        self.active_idle_poll = None;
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
                    self.idle_poll_cache.clear();
                    self.active_idle_poll = None;
                }
            });
        }
    }

    /// Compile and insert a native x86-64 block at `pc`. Returns `None` if `pc` cannot be
    /// compiled (unaligned, non-executable region, HLE sentinel/SYSCALL, or slab I/O error).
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
                let packed = (dispatch_ret >> 32) as u32;
                let phys_addr = packed & 0x01FF_FFFF;
                let width_code = (packed >> 25) & 7;
                let write_width = 1u32 << width_code.min(4);
                if self.cache.invalidate_ram_range(phys_addr, write_width) {
                    self.idle_poll_cache.clear();
                    self.active_idle_poll = None;
                }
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
        if self.trampoline.is_none() || max_cycles == 0 {
            return cpu.run_batch(bus, max_cycles);
        }

        let start_vblank_count = bus.gs.vblank_count;
        let mut total_ran = 0u32;

        while total_ran < max_cycles {
            if cpu.check_and_service_interrupts(bus) {
                self.active_idle_poll = None;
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
            let nom_budget = cpu.compute_batch_budget(bus, remaining);
            let insn_budget = cpu.nominal_to_insn_budget(nom_budget);
            cpu.begin_batch_window(insn_budget);
            helpers::reset_mmio_poll_outcome();

            self.run_armed_sub_batch(cpu, bus, None);

            let sub_ran = cpu.finish_batch_window_with_vu(bus, &mut self.vu_jit);
            let sub_insns = cpu.last_batch_insns();
            total_ran = total_ran.saturating_add(sub_ran);

            if bus.iop_timeslice_due
                || bus.sif_wakeup_iop
                || bus.pending_ee_mmio_error.is_some()
                || bus.dmac.unimplemented_transfer.is_some()
                || bus.pending_fast_boot_error.is_some()
                || bus.gs.vblank_count != start_vblank_count
            {
                let _ = self.try_idle_poll_fast_forward(cpu, bus, sub_insns, 0, false);
                break;
            }

            let rem_after = max_cycles.saturating_sub(total_ran);
            let skipped = self.try_idle_poll_fast_forward(cpu, bus, sub_insns, rem_after, false);
            if skipped > 0 {
                total_ran = total_ran.saturating_add(skipped);
                debug_assert_eq!(bus.gs.vblank_count, start_vblank_count);
                debug_assert!(!bus.iop_timeslice_due);
            }
        }

        total_ran
    }

    /// Look up or statically analyze whether `(load_pc, post_pc)` anchors a pure, side-effect-free,
    /// iteration-idempotent MMIO poll loop, caching the result up to `MAX_IDLE_POLL_CACHE_ENTRIES`.
    fn lookup_idle_poll_loop(
        &mut self,
        bus: &Bus,
        load_pc: u32,
        post_pc: u32,
    ) -> Option<decoder::IdlePollLoopInfo> {
        let key = (load_pc, post_pc);
        if let Some(&cached) = self.idle_poll_cache.get(&key) {
            return cached;
        }
        let info = decoder::analyze_idle_poll_loop(bus, load_pc, post_pc);
        if self.idle_poll_cache.len() >= MAX_IDLE_POLL_CACHE_ENTRIES {
            self.idle_poll_cache.clear();
        }
        self.idle_poll_cache.insert(key, info);
        info
    }

    /// Cycle-exact idle-poll fast-forward invoked immediately after `finish_batch_window_with_vu`.
    ///
    /// Returns the exact number of skipped nominal EE cycles (`skip_nom < avail`), strictly leaving
    /// at least `1` nominal remainder cycle before the next scheduled `HardwareEvent` /
    /// `COP0.Compare` / `remaining_after_sub` while advancing `cpu.instructions_executed` and
    /// `cpu.ee_cycle_rem` identically to executing `k` full loop iterations without skipping.
    fn try_idle_poll_fast_forward(
        &mut self,
        cpu: &mut EeCpuState,
        bus: &mut Bus,
        sub_insns: u32,
        remaining_after_sub: u32,
        hle_mode: bool,
    ) -> u32 {
        let (poll_ev, disrupted) = helpers::take_mmio_poll_outcome();
        if !self.config.enable_idle_skip {
            self.active_idle_poll = None;
            return 0;
        }
        if disrupted || cpu.in_delay_slot || sub_insns == 0 {
            self.active_idle_poll = None;
            return 0;
        }

        let Some(ev) = poll_ev else {
            // No whitelisted MMIO load finished in this sub-batch (e.g., `IopTimeslice` split the
            // poll loop mid-iteration). Retain partial instruction progress only while `pc` stays
            // inside the verified loop body and strictly below `loop_cycles`.
            if let Some(ref mut active) = self.active_idle_poll {
                let next_insns = active.cycles_since_load.saturating_add(sub_insns);
                if cpu.pc >= active.info.min_pc
                    && cpu.pc <= active.info.max_pc
                    && next_insns < u32::from(active.info.loop_cycles)
                {
                    active.cycles_since_load = next_insns;
                } else {
                    self.active_idle_poll = None;
                }
            }
            return 0;
        };

        let Some(info) = self.lookup_idle_poll_loop(bus, ev.instr_pc, ev.post_pc) else {
            self.active_idle_poll = None;
            return 0;
        };

        let matched_full_iter = match self.active_idle_poll {
            Some(prev) => {
                prev.ev == ev
                    && cpu.pc == ev.post_pc
                    && prev.cycles_since_load.saturating_add(sub_insns)
                        == u32::from(info.loop_cycles)
            }
            None => false,
        };
        self.active_idle_poll = Some(ActiveIdlePoll {
            ev,
            info,
            cycles_since_load: 0,
        });

        if !matched_full_iter || remaining_after_sub <= 1 {
            return 0;
        }

        // Guardrail #3: disable fast-forward whenever `COP0.PCCR.CTE` (bit 31) is set, keeping
        // performance counter semantics (`cpu/ee_cop0/performance.elf`) 100% exact.
        if (cpu.cop0_pccr & (1 << 31)) != 0 {
            return 0;
        }
        // Never fast-forward while synchronous VU0/VU1 microprograms are running, while async
        // MTVU has in-flight work/IRQs/GIF bursts, while a deliverable interrupt is pending, or
        // while any coherence sync is due.
        if bus.vu0.running
            || (!bus.is_mtvu_active() && bus.vu1.running)
            || !bus.is_mtvu_idle()
            || cpu.has_pending_deliverable_interrupt(bus)
            || self.needs_coherence_sync(bus, hle_mode)
        {
            return 0;
        }

        let mut avail = cpu.compute_batch_budget(bus, remaining_after_sub);
        // Unconditionally clamp to `COP0.Compare - COP0.Count` so `Cause.IP7` latches on the exact
        // EE cycle even when `IM_TIMER` is currently masked.
        let diff_to_compare = cpu.cop0_regs[ps2_core::ee::cop0_reg::COMPARE]
            .wrapping_sub(cpu.cop0_regs[ps2_core::ee::cop0_reg::COUNT]);
        if diff_to_compare > 0 && diff_to_compare < avail {
            avail = diff_to_compare;
        }

        // Leave at least 1 nominal cycle (`safe_avail = avail - 1`) before the next event/`Compare`
        // so zero events fire during the skip and the final partial iteration executes normally.
        let safe_avail = avail.saturating_sub(1);
        if safe_avail == 0 {
            return 0;
        }
        let avail_insns = cpu.max_insns_within_nominal(safe_avail);
        let loop_insns = u32::from(info.loop_cycles);
        let k = avail_insns / loop_insns;
        if k == 0 {
            return 0;
        }
        let skip_insns = k.saturating_mul(loop_insns);
        // Require at least 1 nominal cycle of forward progress before committing a fast-forward.
        if u64::from(skip_insns) * 100 + u64::from(cpu.ee_cycle_rem())
            < u64::from(cpu.ee_cycle_rate_pct())
        {
            return 0;
        }
        let skip_nom = cpu.consume_ee_instructions(skip_insns);
        debug_assert!(skip_nom > 0 && skip_nom < avail);

        cpu.advance_cop0_count(skip_nom);
        bus.step_timers_with_vu(skip_nom, &mut self.vu_jit);
        self.cache.stats.idle_skip_cycles = self
            .cache
            .stats
            .idle_skip_cycles
            .saturating_add(u64::from(skip_nom));
        skip_nom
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
        if self.trampoline.is_none() || max_cycles == 0 {
            return cpu.run_batch_hle(bus, hle, max_cycles);
        }

        let mut total_ran = 0u32;

        while total_ran < max_cycles {
            if hle.exited {
                return (total_ran, HleStepResult::Exited(hle.exit_code));
            }

            if hle.check_sentinel_return(cpu) {
                self.active_idle_poll = None;
                total_ran = total_ran.saturating_add(1);
                if hle.exited {
                    return (total_ran, HleStepResult::Exited(hle.exit_code));
                }
                continue;
            }

            if hle.try_dispatch_hle_irq(cpu, bus) {
                self.active_idle_poll = None;
                total_ran = total_ran.saturating_add(1);
                continue;
            }

            if hle.is_idle() {
                self.active_idle_poll = None;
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
                self.active_idle_poll = None;
                cpu.advance_cop0_count(1);
                bus.step_timers_with_vu(1, &mut self.vu_jit);
                cpu.cycle_countdown = cpu.cycle_countdown.saturating_sub(1);
                total_ran = total_ran.saturating_add(1);
                continue;
            }

            let first_pc = cpu.pc;
            if (first_pc & 3) != 0 {
                self.active_idle_poll = None;
                cpu.raise_address_error(first_pc, false);
                cpu.advance_cop0_count(1);
                bus.step_timers_with_vu(1, &mut self.vu_jit);
                cpu.cycle_countdown = cpu.cycle_countdown.saturating_sub(1);
                total_ran = total_ran.saturating_add(1);
                continue;
            }

            let first_instr = bus.read32(first_pc);
            if decoder::is_syscall(first_instr) {
                self.active_idle_poll = None;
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
            let insn_budget = if cpu.in_delay_slot {
                1
            } else {
                let nom_budget = cpu.compute_batch_budget(bus, remaining);
                cpu.nominal_to_insn_budget(nom_budget)
            };
            cpu.begin_batch_window(insn_budget);
            helpers::reset_mmio_poll_outcome();

            self.run_armed_sub_batch(cpu, bus, Some(hle.in_irq()));

            let sub_ran = cpu.finish_batch_window_with_vu(bus, &mut self.vu_jit);
            let sub_insns = cpu.last_batch_insns();
            total_ran = total_ran.saturating_add(sub_ran);

            if let Some(info) = bus.dmac.unimplemented_transfer.take() {
                self.active_idle_poll = None;
                return (total_ran, HleStepResult::UnimplementedDmaTransfer(info));
            }

            let rem_after = max_cycles.saturating_sub(total_ran);
            let skipped = self.try_idle_poll_fast_forward(cpu, bus, sub_insns, rem_after, true);
            if skipped > 0 {
                total_ran = total_ran.saturating_add(skipped);
            }
        }

        (total_ran, HleStepResult::Continue)
    }
}

/// Emotion Engine dynamic recompiler runtime (unavailable on non-`x86_64` hosts).
#[cfg(not(target_arch = "x86_64"))]
pub struct EeJit {
    _uninhabited: std::convert::Infallible,
}

#[cfg(not(target_arch = "x86_64"))]
impl EeJit {
    /// Returns [`JitError::UnsupportedArchitecture`] on non-`x86_64` hosts (no panic and no
    /// silent interpreter fallback).
    pub fn new(_config: JitConfig) -> Result<Self, JitError> {
        Err(JitError::UnsupportedArchitecture)
    }

    #[inline]
    pub fn set_profile_compile_time(&mut self, _enable: bool) {
        match self._uninhabited {}
    }

    #[inline]
    pub const fn host_features(&self) -> HostCpuFeatures {
        match self._uninhabited {}
    }

    #[inline]
    pub const fn stats(&self) -> JitStats {
        match self._uninhabited {}
    }

    #[inline]
    pub fn reset_invalidation_histogram(&mut self) {
        match self._uninhabited {}
    }

    #[inline]
    #[must_use]
    pub fn top_invalidation_ranges(&self) -> [(u32, u64); 8] {
        match self._uninhabited {}
    }

    #[inline]
    pub const fn vu_stats(&self) -> VuJitStats {
        match self._uninhabited {}
    }

    #[inline]
    pub fn is_native_active(&self) -> bool {
        match self._uninhabited {}
    }

    pub fn invalidate_all(&mut self) {
        match self._uninhabited {}
    }

    pub fn run_batch(&mut self, _cpu: &mut EeCpuState, _bus: &mut Bus, _max_cycles: u32) -> u32 {
        match self._uninhabited {}
    }

    pub fn run_batch_hle(
        &mut self,
        _cpu: &mut EeCpuState,
        _bus: &mut Bus,
        _hle: &mut EeHleState,
        _max_cycles: u32,
    ) -> (u32, HleStepResult) {
        match self._uninhabited {}
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn host_cpu_features_detect_succeeds() {
        let f = HostCpuFeatures::detect();
        #[cfg(target_arch = "x86_64")]
        assert!(f.sse2, "x86-64 hosts always support SSE2");
        assert!(!f.tier_label().is_empty());
    }

    #[test]
    fn jit_error_display_message_is_explicit() {
        assert_eq!(
            JitError::UnsupportedArchitecture.to_string(),
            "JIT unavailable on this architecture"
        );
    }

    #[cfg(not(target_arch = "x86_64"))]
    #[test]
    fn jit_constructors_return_unsupported_architecture_error() {
        assert_eq!(
            EeJit::new(JitConfig::default()).err(),
            Some(JitError::UnsupportedArchitecture)
        );
        assert_eq!(IopJit::new().err(), Some(JitError::UnsupportedArchitecture));
        assert_eq!(
            VuJit::new(VuJitConfig::default()).err(),
            Some(JitError::UnsupportedArchitecture)
        );
    }
}

#[cfg(all(test, target_arch = "x86_64"))]
mod x64_tests {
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
        let mut jit = EeJit::new(JitConfig::default()).expect("x86_64 EeJit init");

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
        let mut jit = EeJit::new(JitConfig::default()).expect("x86_64 EeJit init");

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
        let mut jit = EeJit::new(JitConfig::default()).expect("x86_64 EeJit init");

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
        let mut jit = EeJit::new(JitConfig::default()).expect("x86_64 EeJit init");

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
        let mut jit = EeJit::new(JitConfig::default()).expect("x86_64 EeJit init");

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
        let mut jit = EeJit::new(JitConfig::default()).expect("x86_64 EeJit init");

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
        let mut jit = EeJit::new(JitConfig::default()).expect("x86_64 EeJit init");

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
        let mut jit = EeJit::new(JitConfig::default()).expect("x86_64 EeJit init");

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
        let mut jit = EeJit::new(JitConfig::default()).expect("x86_64 EeJit init");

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
        let mut jit = EeJit::new(JitConfig::default()).expect("x86_64 EeJit init");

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
            })
            .expect("x86_64 EeJit init");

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
                enable_idle_skip: true,
            })
            .expect("x86_64 EeJit init");

            let ran_i = cpu_i.run_batch(&mut bus_i, code.len() as u32);
            let ran_j = jit.run_batch(&mut cpu_j, &mut bus_j, code.len() as u32);
            assert_eq!(ran_j, ran_i);
            assert_cpu_parity(&cpu_i, &cpu_j);
        }
    }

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
        let mut jit_exact = EeJit::new(JitConfig::default()).expect("x86_64 EeJit init");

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
            enable_idle_skip: true,
        })
        .expect("x86_64 EeJit init");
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
        let mut jit_cu = EeJit::new(JitConfig::default()).expect("x86_64 EeJit init");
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
        let mut jit = EeJit::new(JitConfig::default()).expect("x86_64 EeJit init");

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
    fn jit_guest_entry_watch_ignores_ps2logo_and_catches_mid_batch_entry_jump() {
        // Program at `0x0010_0000`:
        //   0x0010_0000: addiu $t0, $zero, 1
        //   0x0010_0004: addiu $t1, $zero, 2
        //   0x0010_0008: j 0x0010_1000         <-- exact watched `e_entry` (`0x0010_0008`)
        //   0x0010_000C: addiu $t2, $zero, 3   (delay slot)
        // Target at `0x0010_1000`:
        //   0x0010_1000: addiu $t3, $t3, 1
        //   0x0010_1004: beq $zero, $zero, -2  (loops at 0x0010_1000..0x0010_1008, far past +0x400)
        //   0x0010_1008: nop
        let setup_prog = |cpu: &mut EeCpuState, bus: &mut Bus| {
            let entry_code = [
                asm_itype(0x09, 0, 8, 1), // 0x0010_0000: addiu $t0, $zero, 1
                asm_itype(0x09, 0, 9, 2), // 0x0010_0004: addiu $t1, $zero, 2
                0x0800_0000 | ((0x0010_1000 >> 2) & 0x03FF_FFFF), // 0x0010_0008: j 0x0010_1000
                asm_itype(0x09, 0, 10, 3), // 0x0010_000C: addiu $t2, $zero, 3
            ];
            load_program(cpu, bus, 0x0010_0000, &entry_code);
            let spin_code = [
                asm_itype(0x09, 11, 11, 1), // 0x0010_1000: addiu $t3, $t3, 1
                0x1000_FFFE,                // 0x0010_1004: beq $zero, $zero, 0x0010_1000
                0x0000_0000,                // 0x0010_1008: nop
            ];
            for (i, &w) in spin_code.iter().enumerate() {
                bus.write32(0x0010_1000 + (i as u32) * 4, w);
            }
        };

        // Case 1 (`PS2LOGO` stage): `require_watched_lsn = true` with `watched_lsn_hit() == false`.
        // Executing `0x0010_0008` MUST NOT latch `guest_entry_triggered()` on either interpreter or JIT.
        let mut cpu_i = EeCpuState::new();
        let mut bus_i = Bus::new();
        setup_prog(&mut cpu_i, &mut bus_i);
        bus_i.cdvd.watch_lsn_range(260, 1);
        bus_i.watch_guest_entry_pc(0x0010_0008, true);

        let mut cpu_j = EeCpuState::new();
        let mut bus_j = Bus::new_with_vmem(VmemConfig {
            enable_os_fastmem: true,
        });
        setup_prog(&mut cpu_j, &mut bus_j);
        bus_j.cdvd.watch_lsn_range(260, 1);
        bus_j.watch_guest_entry_pc(0x0010_0008, true);
        let mut jit = EeJit::new(JitConfig::default()).expect("x86_64 EeJit init");

        let ran_i = cpu_i.run_batch(&mut bus_i, 64);
        let ran_j = jit.run_batch(&mut cpu_j, &mut bus_j, 64);
        assert_eq!(ran_i, ran_j);
        assert_cpu_parity(&cpu_i, &cpu_j);
        assert!(!bus_i.guest_entry_triggered());
        assert!(
            !bus_j.guest_entry_triggered(),
            "PS2LOGO execution at 0x0010_0008 while watched_lsn_hit == false must not trigger"
        );
        assert_eq!(bus_j.armed_guest_entry_pc(), Some(0x0010_0008));

        // Case 2 (`BOOT2` stage): once sector requirement is satisfied, jumping through `0x0010_0008`
        // mid-batch into `0x0010_1000` (far past `entry_pc + 0x400`) MUST latch on both interpreter
        // and `EeJit` and disarm `armed_guest_entry_pc()`.
        cpu_i.pc = 0x0010_0000;
        cpu_i.next_pc = 0x0010_0004;
        cpu_i.in_delay_slot = false;
        bus_i.watch_guest_entry_pc(0x0010_0008, false);

        cpu_j.pc = 0x0010_0000;
        cpu_j.next_pc = 0x0010_0004;
        cpu_j.in_delay_slot = false;
        bus_j.watch_guest_entry_pc(0x0010_0008, false);

        let ran_i2 = cpu_i.run_batch(&mut bus_i, 64);
        let ran_j2 = jit.run_batch(&mut cpu_j, &mut bus_j, 64);
        assert_eq!(ran_i2, ran_j2);
        assert_cpu_parity(&cpu_i, &cpu_j);
        assert!(cpu_j.pc >= 0x0010_1000, "batch must end past 0x0010_1000");
        assert!(bus_i.guest_entry_triggered());
        assert!(
            bus_j.guest_entry_triggered(),
            "EeJit must latch exact guest entry mid-batch at 0x0010_0008"
        );
        assert_eq!(bus_j.armed_guest_entry_pc(), None);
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
        let mut jit = EeJit::new(JitConfig::default()).expect("x86_64 EeJit init");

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

    #[test]
    fn jit_idle_poll_fast_forward_bit_exact_across_whitelisted_regs_and_events() {
        use ps2_core::bus::dmac::{chcr_bits, dmac_ch};
        use ps2_core::scheduler::HardwareEventKind;

        // 1. Single-block `INTC_STAT` (`0x1000_F000`) poll loop with `SYNC` + `COP0.Compare` IRQ + `VBlankStart`.
        //    0x0010_0000: lui  $t0, 0x1000
        //    0x0010_0004: ori  $t0, $t0, 0xF000
        //    0x0010_0008: sync.l                <- loop_head (6 cycles/iter)
        //    0x0010_000C: lw   $v0, 0($t0)      <- load_pc (INTC_STAT)
        //    0x0010_0010: andi $v0, $v0, 0x0004 <- VBlankStart bit (bit 2)
        //    0x0010_0014: beq  $v0, $zero, -4   -> 0x0010_0008
        //    0x0010_0018: nop
        //    0x0010_001C: addiu $s0, $s0, 1     <- exit marker
        //    0x0010_0020: beq  $zero, $zero, -1 -> halt loop
        //    0x0010_0024: nop
        let intc_code = [
            asm_itype(0x0F, 0, 8, 0x1000),
            asm_itype(0x0D, 8, 8, 0xF000),
            asm_special(0, 0, 0, 0, 0x0F), // sync
            asm_itype(0x23, 8, 2, 0x0000), // lw $v0, 0($t0)
            asm_itype(0x0C, 2, 2, 0x0004), // andi $v0, $v0, 4
            asm_itype(0x04, 2, 0, (-4i16) as u16),
            0,
            asm_itype(0x09, 16, 16, 1),
            asm_itype(0x04, 0, 0, (-1i16) as u16),
            0,
        ];
        // Level 1 interrupt handler at 0x8000_0200: increment $s1, advance Compare by +2000, ERET.
        let irq_handler = [
            asm_itype(0x09, 17, 17, 1),                           // addiu $s1, $s1, 1
            (0x10 << 26) | (9 << 16) | (11 << 11),                // mfc0 $t1, Compare
            asm_itype(0x09, 9, 9, 2000),                          // addiu $t1, $t1, 2000
            (0x10 << 26) | (0x04 << 21) | (9 << 16) | (11 << 11), // mtc0 $t1, Compare
            (0x10 << 26) | (0x10 << 21) | 0x18,                   // eret
        ];

        let setup_intc = |fastmem: bool| {
            let mut cpu = EeCpuState::new();
            let mut bus = if fastmem {
                Bus::new_with_vmem(VmemConfig {
                    enable_os_fastmem: true,
                })
            } else {
                Bus::new()
            };
            load_program(&mut cpu, &mut bus, 0x0010_0000, &intc_code);
            for (i, &w) in irq_handler.iter().enumerate() {
                bus.write32(0x8000_0200 + (i as u32) * 4, w);
            }
            // Enable INT5 (COP0.Compare) with BEV=0 (RAM vector 0x8000_0200).
            cpu.cop0_regs[cop0_reg::STATUS] =
                status_bits::IE | status_bits::EIE | status_bits::IM_TIMER;
            cpu.cop0_regs[cop0_reg::COMPARE] = 1_500;
            // Schedule VBlankStart at cycle 5_003 (intentionally non-multiple of 5/6).
            bus.scheduler.cancel_by_kind(HardwareEventKind::VBlankStart);
            bus.scheduler
                .schedule_at(5_003, HardwareEventKind::VBlankStart);
            (cpu, bus)
        };

        let (mut cpu_i, mut bus_i) = setup_intc(false);
        let (mut cpu_skip, mut bus_skip) = setup_intc(true);
        let (mut cpu_noskip, mut bus_noskip) = setup_intc(true);
        let mut jit_skip = EeJit::new(JitConfig {
            enable_idle_skip: true,
            ..JitConfig::default()
        })
        .expect("x86_64 EeJit init");
        let mut jit_noskip = EeJit::new(JitConfig {
            enable_idle_skip: false,
            ..JitConfig::default()
        })
        .expect("x86_64 EeJit init");

        // Step across multiple chunks hitting HBlank, COP0.Compare IRQs (at 1500, 3500), and VBlankStart (5003).
        for &chunk in &[700u32, 1000, 1200, 1500, 1000, 200] {
            let ri = cpu_i.run_batch(&mut bus_i, chunk);
            let rs = jit_skip.run_batch(&mut cpu_skip, &mut bus_skip, chunk);
            let rn = jit_noskip.run_batch(&mut cpu_noskip, &mut bus_noskip, chunk);
            assert_eq!(rs, ri, "ran mismatch with idle skip on chunk {chunk}");
            assert_eq!(rn, ri, "ran mismatch without idle skip on chunk {chunk}");
            assert_cpu_parity(&cpu_i, &cpu_skip);
            assert_cpu_parity(&cpu_i, &cpu_noskip);
            assert_eq!(
                bus_skip.scheduler.current_ee_cycle,
                bus_i.scheduler.current_ee_cycle
            );
        }
        assert_eq!(
            cpu_skip.gpr_u32(16),
            1,
            "INTC_STAT loop must exit on VBlankStart"
        );
        assert_eq!(
            cpu_skip.gpr_u32(17),
            2,
            "both COP0.Compare IRQs must fire on exact cycles"
        );
        assert!(
            jit_skip.stats().idle_skip_cycles > 3_000,
            "expected substantial INTC_STAT idle_skip_cycles, got {}",
            jit_skip.stats().idle_skip_cycles
        );
        assert_eq!(jit_noskip.stats().idle_skip_cycles, 0);

        // 2. Two-block `DMAC D2_CHCR` (`0x1000_A000`) poll loop (`bne` exit + `j` back-edge)
        //    followed by 64-bit `LD` `GS_CSR` (`0x1200_1000`) delay-slot-load loop!
        //    0x0010_0100: lui  $t0, 0x1000
        //    0x0010_0104: ori  $t0, $t0, 0xA000
        //    0x0010_0108: lw   $v0, 0($t0)       <- loop 1 load_pc (7 cycles/iter)
        //    0x0010_010C: andi $v0, $v0, 0x0100  <- CHCR.STR
        //    0x0010_0110: beq  $v0, $zero, +3    -> 0x0010_0120 (exit when STR==0)
        //    0x0010_0114: nop
        //    0x0010_0118: j    0x0010_0108
        //    0x0010_011C: nop
        //    0x0010_0120: lui  $t1, 0x1200       <- GS_CSR = 0x1200_1000
        //    0x0010_0124: ori  $t1, $t1, 0x1000
        //    0x0010_0128: ld   $v1, 0($t1)       <- prime $v1
        //    0x0010_012C: andi $t2, $v1, 0x0008  <- loop 2 head (3 cycles/iter, load in delay slot!)
        //    0x0010_0130: beq  $t2, $zero, -2    -> 0x0010_012C
        //    0x0010_0134: ld   $v1, 0($t1)       <- delay-slot GS_CSR 64-bit LD
        //    0x0010_0138: addiu $s2, $zero, 0x77
        let dmac_gs_code = [
            asm_itype(0x0F, 0, 8, 0x1000),
            asm_itype(0x0D, 8, 8, 0xA000),
            asm_itype(0x23, 8, 2, 0x0000),
            asm_itype(0x0C, 2, 2, 0x0100),
            asm_itype(0x04, 2, 0, 3),
            0,
            asm_jtype(0x02, 0x0010_0108),
            0,
            asm_itype(0x0F, 0, 9, 0x1200),
            asm_itype(0x0D, 9, 9, 0x1000),
            asm_itype(0x37, 9, 3, 0x0000), // ld $v1, 0($t1)
            asm_itype(0x0C, 3, 10, 0x0008),
            asm_itype(0x04, 10, 0, (-2i16) as u16),
            asm_itype(0x37, 9, 3, 0x0000), // delay slot: ld $v1, 0($t1)
            asm_itype(0x09, 0, 18, 0x77),
        ];
        let setup_dmac_gs = |fastmem: bool| {
            let mut cpu = EeCpuState::new();
            let mut bus = if fastmem {
                Bus::new_with_vmem(VmemConfig {
                    enable_os_fastmem: true,
                })
            } else {
                Bus::new()
            };
            load_program(&mut cpu, &mut bus, 0x0010_0100, &dmac_gs_code);
            // Arm D2_CHCR.STR = 1 and schedule completion at cycle 1_237; VBlankStart at 2_901.
            bus.dmac.channels[dmac_ch::GIF].chcr = chcr_bits::STR;
            bus.scheduler.schedule_at(
                1_237,
                HardwareEventKind::DmacChannelComplete(dmac_ch::GIF as u8),
            );
            bus.scheduler.cancel_by_kind(HardwareEventKind::VBlankStart);
            bus.scheduler
                .schedule_at(2_901, HardwareEventKind::VBlankStart);
            (cpu, bus)
        };
        let (mut cpu_i2, mut bus_i2) = setup_dmac_gs(false);
        let (mut cpu_s2, mut bus_s2) = setup_dmac_gs(true);
        let mut jit_s2 = EeJit::new(JitConfig::default()).expect("x86_64 EeJit init");
        for _ in 0..10 {
            let ri = cpu_i2.run_batch(&mut bus_i2, 400);
            let rs = jit_s2.run_batch(&mut cpu_s2, &mut bus_s2, 400);
            assert_eq!(rs, ri);
            assert_cpu_parity(&cpu_i2, &cpu_s2);
            assert_eq!(
                bus_s2.scheduler.current_ee_cycle,
                bus_i2.scheduler.current_ee_cycle
            );
            if cpu_i2.gpr_u32(18) == 0x77 {
                break;
            }
        }
        assert_eq!(cpu_s2.gpr_u32(18), 0x77);
        assert!(
            jit_s2.stats().idle_skip_cycles > 2_000,
            "expected DMAC CHCR + GS_CSR delay-slot idle skip, got {}",
            jit_s2.stats().idle_skip_cycles
        );
    }

    #[test]
    fn jit_idle_poll_rejects_excluded_regs_counters_pointer_chasing_and_pccr_cte() {
        // Negative cases that MUST NEVER fast-forward (`idle_skip_cycles == 0`) while staying
        // bit-exact with the reference interpreter:
        // (a) EeTimers T0_COUNT (`0x1000_0000`), (b) VIF1_STAT (`0x1000_3C00`),
        // (c) SIF_MSCOM (`0x1000_F200`), (d) timeout counter on whitelisted INTC_STAT,
        // (e) pointer chasing `lw $v0, 0($v0)`, (f) whitelisted INTC_STAT with COP0.PCCR.CTE=1.
        let run_case = |code: &[u32], pccr: u32, max_c: u32| -> u64 {
            let mut cpu_i = EeCpuState::new();
            let mut bus_i = Bus::new();
            cpu_i.cop0_pccr = pccr;
            load_program(&mut cpu_i, &mut bus_i, 0x0010_0000, code);

            let mut cpu_j = cpu_i.clone();
            let mut bus_j = Bus::new_with_vmem(VmemConfig {
                enable_os_fastmem: true,
            });
            load_program(&mut cpu_j, &mut bus_j, 0x0010_0000, code);
            let mut jit = EeJit::new(JitConfig::default()).expect("x86_64 EeJit init");

            let ri = cpu_i.run_batch(&mut bus_i, max_c);
            let rj = jit.run_batch(&mut cpu_j, &mut bus_j, max_c);
            assert_eq!(rj, ri);
            assert_cpu_parity(&cpu_i, &cpu_j);
            jit.stats().idle_skip_cycles
        };

        // (a) EeTimers T0_COUNT (`0x1000_0000`)
        let timer_poll = [
            asm_itype(0x0F, 0, 8, 0x1000),
            asm_itype(0x23, 8, 2, 0x0000),
            asm_itype(0x0C, 2, 2, 0x0001),
            asm_itype(0x04, 2, 0, (-3i16) as u16),
            0,
        ];
        assert_eq!(run_case(&timer_poll, 0, 200), 0, "EeTimers must never skip");

        // (b) VIF1_STAT (`0x1000_3C00`)
        let vif1_poll = [
            asm_itype(0x0F, 0, 8, 0x1000),
            asm_itype(0x0D, 8, 8, 0x3C00),
            asm_itype(0x23, 8, 2, 0x0000),
            asm_itype(0x0C, 2, 2, 0x0003),
            asm_itype(0x04, 2, 0, (-3i16) as u16),
            0,
        ];
        assert_eq!(run_case(&vif1_poll, 0, 200), 0, "VIF1_STAT must never skip");

        // (c) SIF_MSCOM (`0x1000_F200`)
        let sif_poll = [
            asm_itype(0x0F, 0, 8, 0x1000),
            asm_itype(0x0D, 8, 8, 0xF200),
            asm_itype(0x23, 8, 2, 0x0000),
            asm_itype(0x04, 2, 0, (-2i16) as u16),
            0,
        ];
        assert_eq!(run_case(&sif_poll, 0, 200), 0, "SIF must never skip");

        // (d) Timeout-counter loop on whitelisted INTC_STAT (`addiu $t1, $t1, -1`)
        let counter_poll = [
            asm_itype(0x0F, 0, 8, 0x1000),
            asm_itype(0x0D, 8, 8, 0xF000),
            asm_itype(0x09, 0, 9, 40),
            asm_itype(0x23, 8, 2, 0x0000),
            asm_itype(0x09, 9, 9, (-1i16) as u16),
            asm_itype(0x05, 9, 0, (-3i16) as u16),
            0,
        ];
        assert_eq!(
            run_case(&counter_poll, 0, 200),
            0,
            "timeout counter loop must never skip"
        );

        // (e) Pure whitelisted INTC_STAT loop with COP0.PCCR.CTE = 1 (Guardrail #3)
        let pure_intc = [
            asm_itype(0x0F, 0, 8, 0x1000),
            asm_itype(0x0D, 8, 8, 0xF000),
            asm_itype(0x23, 8, 2, 0x0000),
            asm_itype(0x0C, 2, 2, 0x0004),
            asm_itype(0x04, 2, 0, (-3i16) as u16),
            0,
        ];
        let pccr_cte = (1u32 << 31) | (1u32 << 5) | 0x1E;
        assert_eq!(
            run_case(&pure_intc, pccr_cte, 200),
            0,
            "COP0.PCCR.CTE=1 must disable idle-poll fast-forward"
        );
        // Sanity check: the exact same loop with PCCR.CTE = 0 DOES skip!
        assert!(
            run_case(&pure_intc, 0, 200) > 100,
            "same pure INTC_STAT loop with PCCR.CTE=0 must skip"
        );
    }

    #[test]
    fn jit_exact_range_smc_keeps_sibling_trampoline_intact_and_invalidates_delay_slot_and_wide_stores(
    ) {
        // 1. Reproduce the exact `0x0008_1F00` granule sharing pattern (IRQ stack pushes at
        //    `0x0008_1F70..=0x0008_1FB4` vs kernel trampoline at `0x0008_1FE0..=0x0008_1FF8`)
        //    under BOTH fastmem=true AND fastmem=false (`SlowWrite -> smc_check_label`).
        for enable_fastmem in [true, false] {
            let mut cpu = EeCpuState::new();
            let mut bus = if enable_fastmem {
                Bus::new_with_vmem(VmemConfig {
                    enable_os_fastmem: true,
                })
            } else {
                Bus::new()
            };

            // Trampoline at `0x0008_1FE0..=0x0008_1FF4` (4 instructions + fused branch+delay = 6 insns,
            // physical range `[0x0008_1FE0, 0x0008_1FF8)`):
            //   0x0008_1FE0: nop
            //   0x0008_1FE4: nop
            //   0x0008_1FE8: nop
            //   0x0008_1FEC: nop
            //   0x0008_1FF0: jr   $ra
            //   0x0008_1FF4: addiu $v0, $zero, 0x11   <- fused branch delay slot!
            let tramp = [
                0u32,
                0,
                0,
                0,
                asm_special(31, 0, 0, 0, 0x08), // jr $ra
                asm_itype(0x09, 0, 2, 0x0011),  // delay slot: addiu $v0, $zero, 0x11
            ];
            for (i, &w) in tramp.iter().enumerate() {
                bus.write32(0x0008_1FE0 + (i as u32) * 4, w);
            }

            // Caller at `0x0010_0000` calls `0x0008_1FE0` via `jal`, then performs `SW`, `SD`, `SQ`
            // stack pushes into `0x0008_1F70..=0x0008_1FB0` (same 256-byte granule `0x081F`, NO
            // overlap with `[0x0008_1FE0, 0x0008_1FF8)`), then calls `0x0008_1FE0` again!
            let caller = [
                asm_jtype(0x03, 0x0008_1FE0),  // 0x0010_0000: jal 0x0008_1FE0
                0,                             // 0x0010_0004: nop
                asm_itype(0x0F, 0, 8, 0x0008), // 0x0010_0008: lui $t0, 0x0008
                asm_itype(0x0D, 8, 8, 0x1F70), // 0x0010_000C: ori $t0, $t0, 0x1F70
                asm_itype(0x2B, 8, 2, 0x0000), // 0x0010_0010: sw  $v0, 0x00($t0) -> 0x0008_1F70
                asm_itype(0x3F, 8, 2, 0x0010), // 0x0010_0014: sd  $v0, 0x10($t0) -> 0x0008_1F80
                asm_itype(0x1F, 8, 2, 0x0033), // 0x0010_0018: sq  $v0, 0x33($t0) -> masks to 0x0008_1FA0..0x1FB0!
                asm_jtype(0x03, 0x0008_1FE0),  // 0x0010_001C: jal 0x0008_1FE0
                0,                             // 0x0010_0020: nop
                asm_itype(0x09, 0, 9, 0x0022), // 0x0010_0024: addiu $t1, $zero, 0x22 (patch value)
            ];
            load_program(&mut cpu, &mut bus, 0x0010_0000, &caller);

            let mut jit = EeJit::new(JitConfig {
                enable_fastmem,
                ..JitConfig::default()
            })
            .expect("x86_64 EeJit init");
            // Run through first call + 3 stack stores + second call + addiu: 2 + 6 + 7 + 6 + 1 = 22 cycles.
            let ran = jit.run_batch(&mut cpu, &mut bus, 22);
            assert_eq!(ran, 22);
            assert_eq!(cpu.gpr_u32(2), 0x11);
            assert_eq!(cpu.gpr_u32(9), 0x22);
            assert_eq!(
                jit.stats().smc_fastmem_inv,
                0,
                "non-overlapping stores at 0x0008_1F70..1FB0 must NOT invalidate 0x0008_1FE0 (fastmem={enable_fastmem})"
            );
            assert!(
                jit.stats().smc_fastmem_false_hits >= 3,
                "expected >= 3 exact-range false hits on granule 0x081F (fastmem={enable_fastmem}), got {}",
                jit.stats().smc_fastmem_false_hits
            );
            assert_eq!(
                jit.stats().links_unlinked,
                0,
                "direct links into surviving trampoline 0x0008_1FE0 must remain intact"
            );
            let compiled_before_patch = jit.stats().blocks_compiled;

            // 2. Now overwrite the fused branch delay slot at `0x0008_1FF4` (`addiu $v0, $zero, 0x77`)
            //    from JIT code and call `0x0008_1FE0` again: MUST invalidate, unlink, and execute 0x77!
            let patch_insn = asm_itype(0x09, 0, 2, 0x0077);
            let patch_prog = [
                asm_itype(0x0F, 0, 10, (patch_insn >> 16) as u16),
                asm_itype(0x0D, 10, 10, (patch_insn & 0xFFFF) as u16),
                asm_itype(0x2B, 8, 10, 0x0084), // sw $t2, 0x84($t0) -> 0x0008_1F70 + 0x84 = 0x0008_1FF4!
                asm_jtype(0x03, 0x0008_1FE0),   // jal 0x0008_1FE0
                0,
            ];
            load_program(&mut cpu, &mut bus, 0x0010_0200, &patch_prog);
            let ran2 = jit.run_batch(&mut cpu, &mut bus, 11);
            assert_eq!(ran2, 11);
            assert_eq!(
                cpu.gpr_u32(2),
                0x77,
                "delay-slot store at 0x0008_1FF4 must invalidate 0x0008_1FE0 (fastmem={enable_fastmem})"
            );
            assert_eq!(jit.stats().smc_fastmem_inv, 1);
            assert!(jit.stats().blocks_compiled > compiled_before_patch);
        }

        // 3. Direct unit check of MIPS alignment masks (`SH/SW/SD/SQ`), wide `SQ` tail-word overlap,
        //    and multi-granule block bitmap-bit preservation for surviving sibling blocks.
        let mut cpu = EeCpuState::new();
        let mut bus = Bus::new_with_vmem(VmemConfig {
            enable_os_fastmem: true,
        });
        // Block A spans across a 256 B granule boundary: `0x0010_00FC..=0x0010_0104` (granules `0x1000` and `0x1001`).
        // Block B lives strictly in granule `0x1001`: `0x0010_0140..=0x0010_0148`.
        let blk_a = [
            asm_itype(0x09, 0, 2, 0xAA),
            asm_special(31, 0, 0, 0, 0x08), // jr $ra
            0u32,
        ];
        for (i, &w) in blk_a.iter().enumerate() {
            bus.write32(0x0010_00FC + (i as u32) * 4, w);
        }
        let blk_b = [
            asm_itype(0x09, 0, 2, 0xBB),
            asm_special(31, 0, 0, 0, 0x08),
            0u32,
        ];
        for (i, &w) in blk_b.iter().enumerate() {
            bus.write32(0x0010_0140 + (i as u32) * 4, w);
        }
        let mut jit = EeJit::new(JitConfig::default()).expect("x86_64 EeJit init");
        for &(pc, exp) in &[(0x0010_00FCu32, 0xAAu32), (0x0010_0140, 0xBB)] {
            cpu.pc = pc;
            cpu.next_pc = pc + 4;
            cpu.in_delay_slot = false;
            cpu.gpr[31] = Reg128::from_u64_pair(u64::from(pc + 12), 0);
            jit.run_batch(&mut cpu, &mut bus, 3);
            assert_eq!(cpu.gpr_u32(2), exp);
        }
        // Unaligned `SQ` at `0x0010_010F` masks to `[0x0010_0100, 0x0010_0110)` -> overlaps Block A's
        // tail `[0x0010_00FC, 0x0010_0108)`, MUST invalidate Block A, and MUST keep granule `0x1001`'s
        // bitmap bit SET because Block B (`0x0010_0140`) is still alive there!
        assert!(jit.cache.invalidate_ram_range(0x0010_010F, 16));
        let compiled_after_a = jit.stats().blocks_compiled;
        // Block B must still be cached (0 new compiles), and patching Block B at `0x0010_0140`
        // must STILL trigger SMC invalidation (proving granule `0x1001`'s bitmap bit stayed `1`)!
        cpu.pc = 0x0010_0140;
        cpu.next_pc = 0x0010_0144;
        cpu.gpr[31] = Reg128::from_u64_pair(0x0010_014C, 0);
        jit.run_batch(&mut cpu, &mut bus, 3);
        assert_eq!(cpu.gpr_u32(2), 0xBB);
        assert_eq!(jit.stats().blocks_compiled, compiled_after_a);
        assert!(
            jit.cache.invalidate_ram_range(0x0010_0143, 4),
            "SW alignment mask (`0x143 & !3 == 0x140`) must hit surviving Block B on granule 0x1001"
        );
    }

    #[test]
    fn jit_ee_cycle_rate_scaler_invariants_across_50_75_100_150_300() {
        use ps2_core::ee::EeCycleRate;
        use ps2_core::scheduler::{
            NTSC_ACTIVE_FRAME_EE_CYCLES, NTSC_VBLANK_EE_CYCLES, SPU2_BATCH_EE_CYCLES,
            SPU2_BATCH_SAMPLES,
        };

        const NTSC_FRAME_NOMINAL_CYCLES: u64 = NTSC_ACTIVE_FRAME_EE_CYCLES + NTSC_VBLANK_EE_CYCLES; // 4,919,250
        const COMPARE_STEP: u32 = 250_000;
        const PROG_BASE: u32 = 0x0010_0000;
        const HANDLER_BASE: u32 = 0x8000_0200; // Interrupt vector (BEV=0, EXL=0 -> 0x8000_0200)
        const IRQ_CNT_ADDR: u32 = 0x0010_1000;

        // Helper to assemble `mfc0 rt, rd` / `mtc0 rt, rd` / `eret` / `j target`.
        let asm_mfc0 = |rt: u32, rd: u32| -> u32 { (0x10 << 26) | (rt << 16) | (rd << 11) };
        let asm_mtc0 =
            |rt: u32, rd: u32| -> u32 { (0x10 << 26) | (0x04 << 21) | (rt << 16) | (rd << 11) };
        let asm_eret = 0x4200_0018u32;
        let asm_j = |target: u32| -> u32 { (0x02 << 26) | ((target >> 2) & 0x03FF_FFFF) };

        // Busy-loop program with COP0.Compare (`INT5`) IRQ handler + EE Timer 0 (BUSCLK, CUE=1) +
        // coupled `IopTimeslice` + `Spu2Batch`:
        //   0x0010_0000: addiu $s0, $s0, 1
        //   0x0010_0004: beq   $zero, $zero, 0x0010_0000  (offset -2 -> 0xFFFE)
        //   0x0010_0008: addiu $s1, $s1, 1                (delay slot)
        // INT5 handler at `0x8000_0200` (phys `0x0000_0200`):
        //   mfc0  $k0, Compare ($11)
        //   lui   $k1, (COMPARE_STEP >> 16)
        //   ori   $k1, $k1, (COMPARE_STEP & 0xFFFF)
        //   addu  $k0, $k0, $k1
        //   mtc0  $k0, Compare ($11)        # clears Cause.IP7 and arms next Compare
        //   lui   $k1, 0x0010
        //   lw    $k0, 0x1000($k1)
        //   addiu $k0, $k0, 1
        //   sw    $k0, 0x1000($k1)
        //   eret
        let load_program = |bus: &mut Bus, cpu: &mut EeCpuState, rate_pct: u16| {
            let main_prog = [
                asm_itype(0x09, 16, 16, 1),    // addiu $s0, $s0, 1
                asm_itype(0x04, 0, 0, 0xFFFE), // beq $zero, $zero, 0x0010_0000
                asm_itype(0x09, 17, 17, 1),    // addiu $s1, $s1, 1 (delay slot)
            ];
            for (i, &w) in main_prog.iter().enumerate() {
                bus.write32(PROG_BASE + (i as u32) * 4, w);
            }
            let handler = [
                asm_mfc0(26, 11),
                asm_itype(0x0F, 0, 27, (COMPARE_STEP >> 16) as u16),
                asm_itype(0x0D, 27, 27, (COMPARE_STEP & 0xFFFF) as u16),
                asm_special(26, 27, 26, 0, 0x21), // addu $k0, $k0, $k1
                asm_mtc0(26, 11),
                asm_itype(0x0F, 0, 27, 0x0010),
                asm_itype(0x23, 27, 26, 0x1000), // lw $k0, 0x1000($k1)
                asm_itype(0x09, 26, 26, 1),
                asm_itype(0x2B, 27, 26, 0x1000), // sw $k0, 0x1000($k1)
                asm_eret,
            ];
            for (i, &w) in handler.iter().enumerate() {
                bus.write32((HANDLER_BASE & 0x1FFF_FFFF) + (i as u32) * 4, w);
            }
            bus.write32(IRQ_CNT_ADDR, 0);

            // Enable EE Timer 0 counting BUSCLK (CLKS=0, CUE=1, ZRET=0, OVFE=0).
            bus.write32(0x1000_0000, 0);
            bus.write32(0x1000_0010, mode_bits::CUE);
            bus.enable_iop_timeslice();

            cpu.pc = PROG_BASE;
            cpu.next_pc = PROG_BASE + 4;
            cpu.in_delay_slot = false;
            cpu.cop0_regs[cop0_reg::COUNT] = 0;
            cpu.cop0_regs[cop0_reg::COMPARE] = COMPARE_STEP;
            cpu.cop0_regs[cop0_reg::STATUS] =
                status_bits::IE | status_bits::EIE | status_bits::IM_TIMER; // BEV=0, EXL=0, ERL=0
            cpu.set_ee_cycle_rate(EeCycleRate::new(rate_pct).unwrap());
        };

        // 1. Verify all 5 rates (`50%`, `75%`, `100%`, `150%`, `300%`) across 3 full NTSC VBlanks
        //    under `--no-idle-skip` using `EeJit`.
        let target_vblanks = 3u64;
        let mut baseline_insns_per_vb = 0.0f64;
        let mut baseline_cop0_delta = 0u64;
        let mut baseline_compare_irqs = 0u32;
        let mut baseline_iop_per_vb = 0u64;
        let mut baseline_t0_count = 0u32;
        let mut baseline_spu2_samples = 0u64;

        for &rate_pct in &[100u16, 50, 75, 150, 300] {
            let mut bus = Bus::new_with_vmem(VmemConfig {
                enable_os_fastmem: true,
            });
            let mut cpu = EeCpuState::new();
            load_program(&mut bus, &mut cpu, rate_pct);

            let mut jit = EeJit::new(JitConfig {
                enable_fastmem: true,
                enable_idle_skip: false,
                ..JitConfig::default()
            })
            .expect("x86_64 EeJit init");

            let mut last_vb = bus.gs.vblank_count;
            let mut last_iop_sync = bus.scheduler.current_ee_cycle;
            let mut iop_cycles = 0u64;
            let mut vb1_cop0 = 0u32;
            let mut vb1_sched = 0u64;
            let mut vb1_insns = 0u64;
            let mut vb1_iop = 0u64;
            let mut vb1_t0 = 0u32;

            while bus.gs.vblank_count < target_vblanks {
                let _ = jit.run_batch(&mut cpu, &mut bus, 65_536);
                if bus.iop_timeslice_due || bus.sif_wakeup_iop {
                    bus.iop_timeslice_due = false;
                    bus.sif_wakeup_iop = false;
                    let elapsed = bus.scheduler.current_ee_cycle - last_iop_sync;
                    let due_iop = elapsed / 8;
                    iop_cycles += due_iop;
                    last_iop_sync += due_iop * 8;
                }
                if bus.gs.vblank_count != last_vb {
                    last_vb = bus.gs.vblank_count;
                    if last_vb == 1 {
                        vb1_cop0 = cpu.cop0_regs[cop0_reg::COUNT];
                        vb1_sched = bus.scheduler.current_ee_cycle;
                        vb1_insns = cpu.instructions_executed();
                        vb1_iop = iop_cycles;
                        vb1_t0 = bus.read32(0x1000_0000);
                    }
                }
            }

            let measured_vbs = target_vblanks - 1;
            let sched_delta = bus.scheduler.current_ee_cycle - vb1_sched;
            let cop0_delta = u64::from(cpu.cop0_regs[cop0_reg::COUNT].wrapping_sub(vb1_cop0));
            let insns_per_vb =
                (cpu.instructions_executed() - vb1_insns) as f64 / (measured_vbs as f64);
            let iop_per_vb = (iop_cycles - vb1_iop) / measured_vbs;
            let compare_irqs = bus.read32(IRQ_CNT_ADDR);
            let t0_delta = bus.read32(0x1000_0000).wrapping_sub(vb1_t0) & 0xFFFF;
            let spu2_batches = bus.scheduler.current_ee_cycle / SPU2_BATCH_EE_CYCLES;
            let spu2_samples = spu2_batches * SPU2_BATCH_SAMPLES;

            // Nominal frame duration is exact `NTSC_FRAME_NOMINAL_CYCLES` (`4,919,250`) per VBlank
            // (within <= 1 instruction's nominal cost at 50% = 2 cycles).
            let expected_sched = NTSC_FRAME_NOMINAL_CYCLES * measured_vbs;
            assert!(
                sched_delta.abs_diff(expected_sched) <= 2,
                "rate {rate_pct}%: VBlank nominal duration drifted: {sched_delta} vs {expected_sched}"
            );
            assert!(
                cop0_delta.abs_diff(expected_sched) <= 2,
                "rate {rate_pct}%: COP0.Count delta per VBlank drifted: {cop0_delta} vs {expected_sched}"
            );

            if rate_pct == 100 {
                baseline_insns_per_vb = insns_per_vb;
                baseline_cop0_delta = cop0_delta;
                baseline_compare_irqs = compare_irqs;
                baseline_iop_per_vb = iop_per_vb;
                baseline_t0_count = t0_delta;
                baseline_spu2_samples = spu2_samples;
            } else {
                assert!(
                    cop0_delta.abs_diff(baseline_cop0_delta) <= 2,
                    "rate {rate_pct}%: COP0.Count delta mismatch {cop0_delta} vs {baseline_cop0_delta}"
                );
                assert_eq!(
                    compare_irqs, baseline_compare_irqs,
                    "rate {rate_pct}%: COP0.Compare IRQ count mismatch"
                );
                assert!(
                    iop_per_vb.abs_diff(baseline_iop_per_vb) <= 1,
                    "rate {rate_pct}%: IOP cycles/VBlank mismatch {iop_per_vb} vs {baseline_iop_per_vb}"
                );
                assert!(
                    t0_delta.abs_diff(baseline_t0_count) <= 1,
                    "rate {rate_pct}%: EE Timer 0 count/VBlank mismatch {t0_delta} vs {baseline_t0_count}"
                );
                assert_eq!(
                    spu2_samples, baseline_spu2_samples,
                    "rate {rate_pct}%: SPU2 samples/sec mismatch"
                );
                let expected_insns = baseline_insns_per_vb * (f64::from(rate_pct) / 100.0);
                let rel_err = (insns_per_vb - expected_insns).abs() / expected_insns;
                assert!(
                    rel_err <= 0.01,
                    "rate {rate_pct}%: instructions/VBlank={insns_per_vb:.1} expected={expected_insns:.1} (err={:.4}% > 1%)",
                    rel_err * 100.0
                );
            }
        }

        // 2. 1-instruction `j self` tight loop at `300%` MUST never hang and scales 3.00x.
        {
            let mut bus = Bus::new_with_vmem(VmemConfig {
                enable_os_fastmem: true,
            });
            let mut cpu = EeCpuState::new();
            bus.write32(PROG_BASE, asm_j(PROG_BASE));
            bus.write32(PROG_BASE + 4, 0); // nop delay slot
            cpu.pc = PROG_BASE;
            cpu.next_pc = PROG_BASE + 4;
            cpu.in_delay_slot = false;
            cpu.set_ee_cycle_rate(EeCycleRate::new(300).unwrap());
            let mut jit = EeJit::new(JitConfig::default()).expect("x86_64 EeJit init");
            let ran = jit.run_batch(&mut cpu, &mut bus, 30_000);
            assert_eq!(ran, 30_000);
            assert_eq!(cpu.instructions_executed(), 90_000);
        }

        // 3. Tight MMIO poll loop where every sub-batch executes 1–2 insns (yielding `nom == 0` on
        //    individual flushes at `300%`) MUST make strict forward progress AND match between
        //    idle-skip ON and `--no-idle-skip` (and interpreter vs JIT at `75%`, `100%`, `150%`).
        for &rate_pct in &[75u16, 100, 150, 300] {
            let setup_mmio_poll = |bus: &mut Bus, cpu: &mut EeCpuState| {
                // Poll `INTC_STAT` (`0x1000_F000`) waiting for VBlankStart (bit 2 = `0x04`):
                //   0x0010_0000: lw   $v0, 0($s0)
                //   0x0010_0004: andi $v0, $v0, 0x0004
                //   0x0010_0008: beq  $v0, $zero, 0x0010_0000  (offset -3)
                //   0x0010_000C: nop
                //   0x0010_0010: addiu $s2, $s2, 0x55
                //   0x0010_0014: beq  $zero, $zero, 0x0010_0014
                //   0x0010_0018: nop
                let prog = [
                    asm_itype(0x23, 16, 2, 0),
                    asm_itype(0x0C, 2, 2, 0x0004),
                    asm_itype(0x04, 2, 0, 0xFFFD),
                    0u32,
                    asm_itype(0x09, 18, 18, 0x55),
                    asm_itype(0x04, 0, 0, 0xFFFF),
                    0u32,
                ];
                for (i, &w) in prog.iter().enumerate() {
                    bus.write32(PROG_BASE + (i as u32) * 4, w);
                }
                bus.scheduler
                    .cancel_by_kind(ps2_core::scheduler::HardwareEventKind::VBlankStart);
                bus.scheduler
                    .schedule_at(5_000, ps2_core::scheduler::HardwareEventKind::VBlankStart);
                cpu.pc = PROG_BASE;
                cpu.next_pc = PROG_BASE + 4;
                cpu.in_delay_slot = false;
                cpu.gpr[16] = Reg128::from_u64_pair(0x1000_F000, 0);
                cpu.cop0_regs[cop0_reg::COUNT] = 0;
                cpu.cop0_regs[cop0_reg::COMPARE] = 0xFFFF_FFFF;
                cpu.cop0_regs[cop0_reg::STATUS] = 0;
                cpu.set_ee_cycle_rate(EeCycleRate::new(rate_pct).unwrap());
            };

            let mut bus_skip = Bus::new_with_vmem(VmemConfig {
                enable_os_fastmem: true,
            });
            let mut cpu_skip = EeCpuState::new();
            setup_mmio_poll(&mut bus_skip, &mut cpu_skip);
            let mut jit_skip = EeJit::new(JitConfig {
                enable_fastmem: true,
                enable_idle_skip: true,
                ..JitConfig::default()
            })
            .expect("x86_64 EeJit init");

            let mut bus_noskip = Bus::new_with_vmem(VmemConfig {
                enable_os_fastmem: true,
            });
            let mut cpu_noskip = EeCpuState::new();
            setup_mmio_poll(&mut bus_noskip, &mut cpu_noskip);
            let mut jit_noskip = EeJit::new(JitConfig {
                enable_fastmem: true,
                enable_idle_skip: false,
                ..JitConfig::default()
            })
            .expect("x86_64 EeJit init");

            let mut bus_interp = Bus::new();
            let mut cpu_interp = EeCpuState::new();
            setup_mmio_poll(&mut bus_interp, &mut cpu_interp);

            for _ in 0..16 {
                let r1 = jit_skip.run_batch(&mut cpu_skip, &mut bus_skip, 400);
                let r2 = jit_noskip.run_batch(&mut cpu_noskip, &mut bus_noskip, 400);
                let r3 = cpu_interp.run_batch(&mut bus_interp, 400);
                assert_eq!(r1, r2, "rate {rate_pct}%: skip vs noskip ran mismatch");
                assert_eq!(r2, r3, "rate {rate_pct}%: jit vs interp ran mismatch");
                assert_eq!(cpu_skip.pc, cpu_noskip.pc);
                assert_eq!(cpu_noskip.pc, cpu_interp.pc);
                assert_eq!(
                    cpu_skip.cop0_regs[cop0_reg::COUNT],
                    cpu_noskip.cop0_regs[cop0_reg::COUNT]
                );
                assert_eq!(
                    cpu_noskip.cop0_regs[cop0_reg::COUNT],
                    cpu_interp.cop0_regs[cop0_reg::COUNT]
                );
                assert_eq!(cpu_skip.ee_cycle_rem(), cpu_noskip.ee_cycle_rem());
                assert_eq!(cpu_noskip.ee_cycle_rem(), cpu_interp.ee_cycle_rem());
                assert_eq!(
                    cpu_skip.instructions_executed(),
                    cpu_noskip.instructions_executed(),
                    "rate {rate_pct}%: skipped iterations must be counted identically in instructions_executed"
                );
                assert_eq!(
                    cpu_noskip.instructions_executed(),
                    cpu_interp.instructions_executed()
                );
            }
            assert!(
                jit_skip.stats().idle_skip_cycles > 0,
                "rate {rate_pct}%: idle-skip must engage on whitelisted INTC_STAT poll"
            );
            assert_eq!(cpu_skip.gpr_u32(18), 0x55);
            assert_eq!(cpu_noskip.gpr_u32(18), 0x55);
            assert_eq!(cpu_interp.gpr_u32(18), 0x55);
        }
    }
}

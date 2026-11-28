//! `extern "C"` runtime helper functions invoked from compiled x86-64 JIT basic blocks.
//!
//! Every helper takes at most 4 scalar/pointer arguments so both Windows x64 (`rcx, rdx, r8, r9`)
//! and System V AMD64 (`rdi, rsi, rdx, rcx`) pass all arguments strictly in registers without
//! stack spills.

use std::cell::Cell;

use ps2_common::ps2float;
use ps2_core::bus::Bus;
use ps2_core::ee::{EeCpuState, Level1ExceptionCode};
use ps2_core::mmu::{TranslatedAddr, VtlbTarget};
use ps2_core::vu::VuInterpreterRunner;

use crate::vu::VuJit;

/// Pure whitelisted MMIO load observed by [`jit_slow_read`] during the active JIT sub-batch.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct MmioPollLoadEvent {
    pub instr_pc: u32,
    pub post_pc: u32,
    pub paddr: u32,
    pub val: u64,
    pub kind: u8,
}

thread_local! {
    /// Non-reentrant thread-local pointer to the active [`VuJit`] while native EE blocks execute.
    static ACTIVE_VU_JIT: Cell<*mut VuJit> = const { Cell::new(std::ptr::null_mut()) };
    /// Last whitelisted event-driven MMIO load executed via [`jit_slow_read`] in the current sub-batch.
    static LAST_MMIO_POLL_LOAD: Cell<Option<MmioPollLoadEvent>> = const { Cell::new(None) };
    /// Set if any side-effecting helper (`jit_exec_fallback`, `jit_slow_write`, `jit_smc_hit`,
    /// `jit_raise_overflow`, or non-whitelisted `jit_slow_read`) ran in the current sub-batch.
    static POLL_SUB_BATCH_DISRUPTED: Cell<bool> = const { Cell::new(false) };
}

/// Strict physical-address whitelist for cycle-exact idle-poll fast-forward.
///
/// Whitelists ONLY event-driven MMIO status registers whose values can change solely on scheduled
/// `HardwareEvent`s (`VBlank`, `HBlank`, `DmacChannelComplete`, `DmacTick`, `GifTick`,
/// `IopTimeslice`, `EeTimer`, etc.):
/// - `INTC_STAT` (`0x1000_F000`, 8/16/32-bit loads)
/// - `DMAC CHCR` (`0x1000_8000..=0x1000_D400` channel control regs, 8/16/32-bit loads)
/// - `GS_CSR` (`0x1200_1000..=0x1200_1007`, 8/16/32/64-bit loads)
///
/// Explicitly excludes time-derived registers (`EeTimers`, `COP0.Count`), async `VIF1_STAT` /
/// `SIF` / `MTVU` (`VPU_STAT`), `GIF_STAT`, `IPU` FIFOs, `CDVD`, and all other MMIO/RAM.
#[inline]
pub const fn is_whitelisted_idle_poll_paddr(paddr: u32, kind: u8) -> bool {
    if kind > 6 {
        return false;
    }
    if kind == 6 {
        return paddr == 0x1200_1000;
    }
    let aligned32 = paddr & !3;
    matches!(
        aligned32,
        0x1000_F000
            | 0x1000_8000
            | 0x1000_9000
            | 0x1000_A000
            | 0x1000_B000
            | 0x1000_B400
            | 0x1000_C000
            | 0x1000_C400
            | 0x1000_C800
            | 0x1000_D000
            | 0x1000_D400
            | 0x1200_1000
            | 0x1200_1004
    )
}

#[inline(always)]
pub(crate) fn reset_mmio_poll_outcome() {
    LAST_MMIO_POLL_LOAD.with(|c| c.set(None));
    POLL_SUB_BATCH_DISRUPTED.with(|c| c.set(false));
}

#[inline(always)]
pub(crate) fn mark_mmio_poll_disrupted() {
    LAST_MMIO_POLL_LOAD.with(|c| c.set(None));
    POLL_SUB_BATCH_DISRUPTED.with(|c| c.set(true));
}

#[inline(always)]
pub(crate) fn take_mmio_poll_outcome() -> (Option<MmioPollLoadEvent>, bool) {
    let ev = LAST_MMIO_POLL_LOAD.with(|c| c.replace(None));
    let disrupted = POLL_SUB_BATCH_DISRUPTED.with(|c| c.replace(false));
    (ev, disrupted)
}

/// Scoped non-reentrant RAII guard arming a raw `*mut VuJit` for cold-path EE JIT helpers
/// (`jit_exec_fallback`, `jit_slow_read`, `jit_slow_write`), cleared unconditionally on `Drop`.
pub(crate) struct ActiveVuJitGuard {
    prev: *mut VuJit,
}

impl ActiveVuJitGuard {
    /// Arm `vu_jit` for the duration of a single native EE trampoline call.
    ///
    /// # Safety
    /// - Caller must hold exclusive `&mut VuJit` for the entire lifetime of the returned guard
    ///   and MUST NOT access that `VuJit` through any Rust reference (`&self` or `&mut self`)
    ///   while this guard is alive.
    /// - Non-reentrant: `VuJit` never calls back into `EeJit` helpers.
    #[inline]
    pub(crate) unsafe fn arm(vu_jit: &mut VuJit) -> Self {
        let ptr = vu_jit as *mut VuJit;
        let prev = ACTIVE_VU_JIT.with(|c| {
            debug_assert!(c.get().is_null(), "ActiveVuJitGuard is non-reentrant");
            c.replace(ptr)
        });
        Self { prev }
    }
}

impl Drop for ActiveVuJitGuard {
    #[inline]
    fn drop(&mut self) {
        ACTIVE_VU_JIT.with(|c| c.set(self.prev));
    }
}

/// Dispatch a closure with the armed `&mut VuJit` if active, or `&mut VuInterpreterRunner` otherwise.
///
/// # Safety
/// Must only be called synchronously from EE JIT `extern "C"` helpers while `ActiveVuJitGuard`
/// holds exclusive ownership of the armed `VuJit` (non-reentrant, no live Rust alias exists).
#[inline(always)]
unsafe fn with_active_vu_runner<A, T>(
    arg: A,
    f_jit: impl FnOnce(A, &mut VuJit) -> T,
    f_interp: impl FnOnce(A, &mut VuInterpreterRunner) -> T,
) -> T {
    let ptr = ACTIVE_VU_JIT.with(Cell::get);
    if !ptr.is_null() {
        // SAFETY: `ActiveVuJitGuard::arm` guarantees unique ownership of `*ptr`, `EeJit` never
        // touches `self.vu_jit` while armed, and `VuJit` never re-enters EE JIT helpers.
        let vu_jit = unsafe { &mut *ptr };
        f_jit(arg, vu_jit)
    } else {
        let mut interp = VuInterpreterRunner;
        f_interp(arg, &mut interp)
    }
}

/// Encoded load kind passed in `vaddr_and_meta` bits `40..44` to [`jit_slow_read`].
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum SlowReadKind {
    Lb = 0,
    Lbu = 1,
    Lh = 2,
    Lhu = 3,
    Lw = 4,
    Lwu = 5,
    Ld = 6,
    Lq = 7,
    /// COP1 `LWC1` aligned 32-bit load into `cpu.fpr[ft]`.
    Fpr = 8,
}

/// Encoded store kind passed in `vaddr_and_meta` bits `40..44` to [`jit_slow_write`].
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum SlowWriteKind {
    Sb = 0,
    Sh = 1,
    Sw = 2,
    Sd = 3,
    Sq = 4,
    /// COP1 `SWC1` aligned 32-bit store from `cpu.fpr[ft]`.
    Fpr = 5,
}

/// Return code from [`jit_slow_write`] to the calling cold stub.
pub const SLOW_WRITE_CONTINUE_NO_SMC: u64 = 0;
pub const SLOW_WRITE_EXIT_BLOCK: u64 = 1;
pub const SLOW_WRITE_CONTINUE_CHECK_SMC: u64 = 2;

/// Execute a fallback R5900 instruction (`MMI`, `COP0`, `COP1`, `COP2`, `CACHE`, unaligned LSU,
/// traps, or non-fused branch) via [`EeCpuState::execute_instruction_for_jit`].
///
/// Argument packing:
/// - `pc_and_after`: `(instr_pc as u64) | ((default_after as u64) << 32)`
/// - `instr_and_meta`: `(instr as u64) | ((insns_before as u64) << 32) | ((was_in_delay_slot as u64) << 48)`
///
/// Always deducts `insns_before + 1` from `cpu.cycle_countdown` (deducting `insns_before` BEFORE
/// executing the instruction so any `flush_batch_before_io` flushes the exact elapsed cycles).
///
/// Returns `1` if the calling JIT block must exit immediately (control-flow change, exception,
/// batch break, or RDRAM SMC dirtying), or `0` to continue to the next instruction in the block.
///
/// # Safety
/// `cpu` and `bus` must be valid, uniquely borrowed pointers for the duration of the call.
pub unsafe extern "C" fn jit_exec_fallback(
    cpu: *mut EeCpuState,
    bus: *mut Bus,
    pc_and_after: u64,
    instr_and_meta: u64,
) -> u64 {
    // SAFETY: Caller (`EeJit` dispatch) holds exclusive `&mut EeCpuState` and `&mut Bus` for the
    // lifetime of the compiled block invocation; no Rust references exist across JIT execution.
    let cpu = unsafe { &mut *cpu };
    // SAFETY: Same exclusive ownership guarantee for `Bus`.
    let bus = unsafe { &mut *bus };

    let instr_pc = pc_and_after as u32;
    let default_after = (pc_and_after >> 32) as u32;
    let instr = instr_and_meta as u32;
    let insns_before = ((instr_and_meta >> 32) & 0xFFFF) as u16;
    let was_in_delay_slot = ((instr_and_meta >> 48) & 1) != 0;

    cpu.cycle_countdown -= i32::from(insns_before);
    mark_mmio_poll_disrupted();
    // SAFETY: Called synchronously inside `trampoline.run_l1_loop` while `ActiveVuJitGuard` holds
    // exclusive non-reentrant ownership of the armed `VuJit` (if any).
    let broke = unsafe {
        with_active_vu_runner(
            (&mut *cpu, &mut *bus),
            |(cpu, bus), vu_jit| {
                cpu.execute_instruction_for_jit_with_vu(
                    instr,
                    instr_pc,
                    default_after,
                    was_in_delay_slot,
                    bus,
                    vu_jit,
                )
            },
            |(cpu, bus), interp| {
                cpu.execute_instruction_for_jit_with_vu(
                    instr,
                    instr_pc,
                    default_after,
                    was_in_delay_slot,
                    bus,
                    interp,
                )
            },
        )
    };
    cpu.cycle_countdown -= 1;

    // If a fallback store (e.g. SWL/SWR/SDL/SDR/SWC1/SQC2) or DMAC kick dirtied RDRAM, exit the
    // block cleanly (pc/next_pc/in_delay_slot are already committed) so the outer loop drains SMC
    // dirty pages before executing the next instruction.
    u64::from(broke || bus.has_smc_dirty_granules())
}

/// Slow-path EE load helper invoked on fastmem VEH faults (MMIO, VU Mem, IOP RAM, unmapped, custom
/// TLB), `--no-fastmem`, dynamic TLB divergence, or misaligned `LH`/`LHU`/`LW`/`LWU`/`LD` (`AdEL`).
///
/// Argument packing:
/// - `vaddr_and_meta`: `(vaddr as u64) | ((rt as u64) << 32) | ((kind as u64) << 40) | ((was_in_delay_slot as u64) << 47) | ((insns_before as u64) << 48)`
/// - `pc_and_after`: `(instr_pc as u64) | ((default_after as u64) << 32)`
///
/// Returns `1` if the calling JIT block must exit immediately (`pc`, `next_pc`, `in_delay_slot`,
/// and `cycle_countdown` are already updated), or `0` to continue in-block (`cycle_countdown`
/// untouched).
///
/// # Safety
/// `cpu` and `bus` must be valid, uniquely borrowed pointers for the duration of the call.
pub unsafe extern "C" fn jit_slow_read(
    cpu: *mut EeCpuState,
    bus: *mut Bus,
    vaddr_and_meta: u64,
    pc_and_after: u64,
) -> u64 {
    // SAFETY: Caller holds exclusive `&mut EeCpuState` and `&mut Bus` across block execution.
    let cpu = unsafe { &mut *cpu };
    // SAFETY: Same exclusive ownership guarantee for `Bus`.
    let bus = unsafe { &mut *bus };

    let vaddr = vaddr_and_meta as u32;
    let rt = ((vaddr_and_meta >> 32) & 0x1F) as usize;
    let kind = ((vaddr_and_meta >> 40) & 0xF) as u8;
    let was_in_delay_slot = ((vaddr_and_meta >> 47) & 1) != 0;
    let insns_before = ((vaddr_and_meta >> 48) & 0xFFFF) as u16;
    let instr_pc = pc_and_after as u32;
    let default_after = (pc_and_after >> 32) as u32;

    // Alignment check matching `EeCpuState::execute_instruction` (`AdEL` on misaligned LH/LHU/LW/LWU/LD/LWC1).
    let align_mask: u32 = match kind {
        2 | 3 => 1,     // LH, LHU
        4 | 5 | 8 => 3, // LW, LWU, LWC1
        6 => 7,         // LD
        _ => 0,         // LB, LBU, LQ (LQ masks low 4 bits)
    };
    if (vaddr & align_mask) != 0 {
        mark_mmio_poll_disrupted();
        cpu.cycle_countdown -= i32::from(insns_before);
        cpu.pc = instr_pc;
        cpu.next_pc = default_after;
        cpu.in_delay_slot = was_in_delay_slot;
        cpu.raise_address_error(vaddr, false);
        cpu.cycle_countdown -= 1;
        cpu.request_batch_break();
        return 1;
    }

    let is_io = bus.is_ee_io_vaddr(vaddr);
    if is_io {
        cpu.cycle_countdown -= i32::from(insns_before);
        // SAFETY: Called synchronously inside `trampoline.run_l1_loop` while `ActiveVuJitGuard`
        // holds exclusive non-reentrant ownership of the armed `VuJit`.
        unsafe {
            with_active_vu_runner(
                (&mut *cpu, &mut *bus),
                |(cpu, bus), vu_jit| cpu.flush_batch_before_io_with_vu(bus, vu_jit),
                |(cpu, bus), interp| cpu.flush_batch_before_io_with_vu(bus, interp),
            );
        }
    }

    match kind {
        0 => {
            let val = (bus.read8(vaddr) as i8) as i32;
            cpu.set_gpr_sext32(rt, val);
        }
        1 => {
            let val = u64::from(bus.read8(vaddr));
            cpu.set_gpr_u64(rt, val);
        }
        2 => {
            let val = (bus.read16(vaddr) as i16) as i32;
            cpu.set_gpr_sext32(rt, val);
        }
        3 => {
            let val = u64::from(bus.read16(vaddr));
            cpu.set_gpr_u64(rt, val);
        }
        4 => {
            let val = bus.read32(vaddr) as i32;
            cpu.set_gpr_sext32(rt, val);
        }
        5 => {
            let val = u64::from(bus.read32(vaddr));
            cpu.set_gpr_u64(rt, val);
        }
        6 => {
            let val = bus.read64(vaddr);
            cpu.set_gpr_u64(rt, val);
        }
        7 => {
            let qword = bus.read128(vaddr);
            cpu.set_gpr_128(rt, qword);
        }
        8 => {
            cpu.fpr[rt & 31] = bus.read32(vaddr);
        }
        _ => {}
    }

    if bus.pending_ee_mmio_error.is_some() || bus.dmac.unimplemented_transfer.is_some() {
        cpu.last_error_pc = instr_pc;
        cpu.request_batch_break();
        mark_mmio_poll_disrupted();
    } else if is_io {
        let TranslatedAddr { target, offset } = bus.vtlb.translate(vaddr);
        if target == VtlbTarget::Mmio && is_whitelisted_idle_poll_paddr(offset, kind) {
            LAST_MMIO_POLL_LOAD.with(|c| {
                c.set(Some(MmioPollLoadEvent {
                    instr_pc,
                    post_pc: default_after,
                    paddr: offset,
                    val: cpu.gpr_u64(rt),
                    kind,
                }));
            });
        } else {
            mark_mmio_poll_disrupted();
        }
    }

    if is_io || cpu.batch_break_requested() {
        if !is_io {
            cpu.cycle_countdown -= i32::from(insns_before);
        }
        cpu.pc = default_after;
        cpu.next_pc = default_after.wrapping_add(4);
        cpu.in_delay_slot = false;
        cpu.cycle_countdown -= 1;
        1
    } else {
        0
    }
}

/// Slow-path EE store helper invoked on fastmem VEH faults (MMIO, BIOS RO, VU Mem, IOP RAM,
/// unmapped, custom TLB), `--no-fastmem`, dynamic TLB divergence, or misaligned `SH`/`SW`/`SD` (`AdES`).
///
/// Argument packing matches [`jit_slow_read`] (`kind`: `0=SB, 1=SH, 2=SW, 3=SD, 4=SQ`).
///
/// Returns:
/// - [`SLOW_WRITE_CONTINUE_NO_SMC`] (`0`): continue in-block, no RDRAM SMC check needed.
/// - [`SLOW_WRITE_EXIT_BLOCK`] (`1`): exit block immediately (`pc` and `cycle_countdown` committed).
/// - [`SLOW_WRITE_CONTINUE_CHECK_SMC`] (`2`): continue in-block after running inline 4 KB bitmap check.
///
/// # Safety
/// `cpu` and `bus` must be valid, uniquely borrowed pointers for the duration of the call.
pub unsafe extern "C" fn jit_slow_write(
    cpu: *mut EeCpuState,
    bus: *mut Bus,
    vaddr_and_meta: u64,
    pc_and_after: u64,
) -> u64 {
    // SAFETY: Caller holds exclusive `&mut EeCpuState` and `&mut Bus` across block execution.
    let cpu = unsafe { &mut *cpu };
    // SAFETY: Same exclusive ownership guarantee for `Bus`.
    let bus = unsafe { &mut *bus };
    mark_mmio_poll_disrupted();

    let vaddr = vaddr_and_meta as u32;
    let rt = ((vaddr_and_meta >> 32) & 0x1F) as usize;
    let kind = ((vaddr_and_meta >> 40) & 0xF) as u8;
    let was_in_delay_slot = ((vaddr_and_meta >> 47) & 1) != 0;
    let insns_before = ((vaddr_and_meta >> 48) & 0xFFFF) as u16;
    let instr_pc = pc_and_after as u32;
    let default_after = (pc_and_after >> 32) as u32;

    let align_mask: u32 = match kind {
        1 => 1,     // SH
        2 | 5 => 3, // SW, SWC1
        3 => 7,     // SD
        _ => 0,     // SB, SQ (SQ masks low 4 bits)
    };
    if (vaddr & align_mask) != 0 {
        cpu.cycle_countdown -= i32::from(insns_before);
        cpu.pc = instr_pc;
        cpu.next_pc = default_after;
        cpu.in_delay_slot = was_in_delay_slot;
        cpu.raise_address_error(vaddr, true);
        cpu.cycle_countdown -= 1;
        cpu.request_batch_break();
        return SLOW_WRITE_EXIT_BLOCK;
    }

    let is_io = bus.is_ee_io_vaddr(vaddr);
    if is_io {
        cpu.cycle_countdown -= i32::from(insns_before);
        // SAFETY: Called synchronously inside `trampoline.run_l1_loop` while `ActiveVuJitGuard`
        // holds exclusive non-reentrant ownership of the armed `VuJit`.
        unsafe {
            with_active_vu_runner(
                (&mut *cpu, &mut *bus),
                |(cpu, bus), vu_jit| cpu.flush_batch_before_io_with_vu(bus, vu_jit),
                |(cpu, bus), interp| cpu.flush_batch_before_io_with_vu(bus, interp),
            );
        }
    }

    let translate_addr = if kind == 4 { vaddr & !0xF } else { vaddr };
    let TranslatedAddr { target, offset } = bus.vtlb.translate(translate_addr);
    let jit_handles_smc = target == VtlbTarget::Ram
        && !is_io
        && !cpu.batch_break_requested()
        && bus.vtlb.fastmem_divergent_pages() == 0;

    if jit_handles_smc {
        debug_assert_eq!(offset, translate_addr & 0x01FF_FFFF);
        let off = offset as usize;
        match kind {
            0 => bus.ram[off & (ps2_core::bus::EE_RAM_SIZE - 1)] = (cpu.gpr_u32(rt) & 0xFF) as u8,
            1 => {
                let idx = off & (ps2_core::bus::EE_RAM_SIZE - 2);
                bus.ram[idx..idx + 2]
                    .copy_from_slice(&((cpu.gpr_u32(rt) & 0xFFFF) as u16).to_le_bytes());
            }
            2 => {
                let idx = off & (ps2_core::bus::EE_RAM_SIZE - 4);
                bus.ram[idx..idx + 4].copy_from_slice(&cpu.gpr_u32(rt).to_le_bytes());
            }
            3 => {
                let idx = off & (ps2_core::bus::EE_RAM_SIZE - 8);
                bus.ram[idx..idx + 8].copy_from_slice(&cpu.gpr_u64(rt).to_le_bytes());
            }
            4 => {
                let idx = off & (ps2_core::bus::EE_RAM_SIZE - 16);
                let q = cpu.gpr_128(rt);
                bus.ram[idx..idx + 8].copy_from_slice(&q.lo_u64().to_le_bytes());
                bus.ram[idx + 8..idx + 16].copy_from_slice(&q.hi_u64().to_le_bytes());
            }
            5 => {
                let idx = off & (ps2_core::bus::EE_RAM_SIZE - 4);
                bus.ram[idx..idx + 4].copy_from_slice(&cpu.fpr[rt & 31].to_le_bytes());
            }
            _ => {}
        }
        return SLOW_WRITE_CONTINUE_CHECK_SMC;
    }

    match kind {
        0 => bus.write8(vaddr, (cpu.gpr_u32(rt) & 0xFF) as u8),
        1 => bus.write16(vaddr, (cpu.gpr_u32(rt) & 0xFFFF) as u16),
        2 => bus.write32(vaddr, cpu.gpr_u32(rt)),
        3 => bus.write64(vaddr, cpu.gpr_u64(rt)),
        4 => bus.write128(vaddr, cpu.gpr_128(rt)),
        5 => bus.write32(vaddr, cpu.fpr[rt & 31]),
        _ => {}
    }

    if bus.pending_ee_mmio_error.is_some() || bus.dmac.unimplemented_transfer.is_some() {
        cpu.last_error_pc = instr_pc;
        cpu.request_batch_break();
    }

    let need_divergent_ram_exit =
        target == VtlbTarget::Ram && bus.vtlb.fastmem_divergent_pages() > 0;
    if is_io || cpu.batch_break_requested() || need_divergent_ram_exit {
        if !is_io {
            cpu.cycle_countdown -= i32::from(insns_before);
        }
        cpu.pc = default_after;
        cpu.next_pc = default_after.wrapping_add(4);
        cpu.in_delay_slot = false;
        cpu.cycle_countdown -= 1;
        SLOW_WRITE_EXIT_BLOCK
    } else if target == VtlbTarget::Ram {
        SLOW_WRITE_CONTINUE_CHECK_SMC
    } else {
        SLOW_WRITE_CONTINUE_NO_SMC
    }
}

/// Cold handler invoked when an inline JIT store hits a set bit in the 256-byte `code_page_bitmap`.
///
/// Commits `cpu.pc` / `cpu.next_pc` and `cycle_countdown` so the block exits immediately with the
/// packed `(phys_addr, width_code)` payload (`eax = 3`) and the outer loop performs exact-range
/// sub-granule SMC filtering against compiled block byte ranges `[ram_phys_start, ram_phys_end)`.
///
/// Argument packing:
/// - `granule_and_insns`: `(granule_idx as u64) | ((insns_completed as u64) << 32)`
/// - `default_after`: post-store guest PC (`instr_pc + 4` or branch target in delay slot)
///
/// # Safety
/// `cpu` and `bus` must be valid, uniquely borrowed pointers for the duration of the call.
pub unsafe extern "C" fn jit_smc_hit(
    cpu: *mut EeCpuState,
    _bus: *mut Bus,
    granule_and_insns: u64,
    default_after: u64,
) {
    // SAFETY: Caller holds exclusive `&mut EeCpuState`.
    let cpu = unsafe { &mut *cpu };
    mark_mmio_poll_disrupted();

    let insns_completed = (granule_and_insns >> 32) as u16;
    let next_pc = default_after as u32;

    cpu.cycle_countdown -= i32::from(insns_completed);
    cpu.pc = next_pc;
    cpu.next_pc = next_pc.wrapping_add(4);
    cpu.in_delay_slot = false;
}

/// Cold handler invoked when a native signed arithmetic op (`ADD`/`ADDI`/`SUB`/`DADD`/`DADDI`/`DSUB`)
/// overflows (`OF == 1`), raising a Level 1 `Overflow` exception with exact `EPC` and `Cause.BD`.
///
/// Argument packing:
/// - `pc_and_meta`: `(instr_pc as u64) | ((insns_before as u64) << 32) | ((was_in_delay_slot as u64) << 48)`
/// - `default_after`: post-instruction guest PC
///
/// # Safety
/// `cpu` must be a valid, uniquely borrowed pointer for the duration of the call.
pub unsafe extern "C" fn jit_raise_overflow(
    cpu: *mut EeCpuState,
    _bus: *mut Bus,
    pc_and_meta: u64,
    default_after: u64,
) {
    // SAFETY: Caller holds exclusive `&mut EeCpuState`.
    let cpu = unsafe { &mut *cpu };
    mark_mmio_poll_disrupted();
    let instr_pc = pc_and_meta as u32;
    let insns_before = ((pc_and_meta >> 32) & 0xFFFF) as u16;
    let was_in_delay_slot = ((pc_and_meta >> 48) & 1) != 0;

    cpu.cycle_countdown -= i32::from(insns_before);
    cpu.pc = instr_pc;
    cpu.next_pc = default_after as u32;
    cpu.in_delay_slot = was_in_delay_slot;
    cpu.raise_level1_exception(Level1ExceptionCode::Overflow, false);
    cpu.cycle_countdown -= 1;
    cpu.request_batch_break();
}

/// R5900 signed 32-bit `DIV` helper matching `ps2autotests` `muldiv.expected` edge cases
/// (divide-by-zero and `i32::MIN / -1` without trapping host `#DE`).
///
/// # Safety
/// `cpu` must be a valid, uniquely borrowed pointer for the duration of the call.
pub unsafe extern "C" fn jit_div_signed(cpu: *mut EeCpuState, n: i32, d: i32) {
    // SAFETY: Caller holds exclusive `&mut EeCpuState`.
    let cpu = unsafe { &mut *cpu };
    if d == 0 {
        cpu.hi.set_sext32(n);
        cpu.lo.set_sext32(if n < 0 { 1 } else { -1 });
    } else if n == i32::MIN && d == -1 {
        cpu.hi.set_sext32(0);
        cpu.lo.set_sext32(i32::MIN);
    } else {
        cpu.lo.set_sext32(n / d);
        cpu.hi.set_sext32(n % d);
    }
}

/// R5900 unsigned 32-bit `DIVU` helper matching `ps2autotests` `muldiv.expected` edge cases.
///
/// # Safety
/// `cpu` must be a valid, uniquely borrowed pointer for the duration of the call.
pub unsafe extern "C" fn jit_div_unsigned(cpu: *mut EeCpuState, n: u32, d: u32) {
    // SAFETY: Caller holds exclusive `&mut EeCpuState`.
    let cpu = unsafe { &mut *cpu };
    if let Some(q) = n.checked_div(d) {
        cpu.lo.set_sext32(q as i32);
        cpu.hi.set_sext32((n % d) as i32);
    } else {
        cpu.hi.set_sext32(n as i32);
        cpu.lo.set_sext32(-1);
    }
}

/// R5900 MMI pipeline-1 signed 32-bit `DIV1` helper (writes `HI1`/`LO1` upper 64-bit halves).
///
/// # Safety
/// `cpu` must be a valid, uniquely borrowed pointer for the duration of the call.
pub unsafe extern "C" fn jit_div1_signed(cpu: *mut EeCpuState, n: i32, d: i32) {
    // SAFETY: Caller holds exclusive `&mut EeCpuState`.
    let cpu = unsafe { &mut *cpu };
    let (q, r) = if d == 0 {
        (if n < 0 { 1 } else { -1 }, n)
    } else if n == i32::MIN && d == -1 {
        (i32::MIN, 0)
    } else {
        (n / d, n % d)
    };
    cpu.lo.set_hi_u64(i64::from(q) as u64);
    cpu.hi.set_hi_u64(i64::from(r) as u64);
}

/// R5900 MMI pipeline-1 unsigned 32-bit `DIVU1` helper (writes `HI1`/`LO1` upper 64-bit halves).
///
/// # Safety
/// `cpu` must be a valid, uniquely borrowed pointer for the duration of the call.
pub unsafe extern "C" fn jit_div1_unsigned(cpu: *mut EeCpuState, n: u32, d: u32) {
    // SAFETY: Caller holds exclusive `&mut EeCpuState`.
    let cpu = unsafe { &mut *cpu };
    let (q, r) = if let Some(q) = n.checked_div(d) {
        (q as i32, (n % d) as i32)
    } else {
        (-1, n as i32)
    };
    cpu.lo.set_hi_u64(i64::from(q) as u64);
    cpu.hi.set_hi_u64(i64::from(r) as u64);
}

#[inline(always)]
const fn pack_fpu_result(res: ps2float::Ps2FloatResult) -> u64 {
    (res.bits as u64) | ((res.flags.bits() as u64) << 32)
}

/// Pure leaf exact `ps2float::add` helper returning `(bits as u64) | ((flags as u64) << 32)`.
pub extern "C" fn jit_fpu_add(a: u32, b: u32) -> u64 {
    pack_fpu_result(ps2float::add(a, b))
}

/// Pure leaf exact `ps2float::sub` helper returning `(bits as u64) | ((flags as u64) << 32)`.
pub extern "C" fn jit_fpu_sub(a: u32, b: u32) -> u64 {
    pack_fpu_result(ps2float::sub(a, b))
}

/// Pure leaf exact `ps2float::mul` helper returning `(bits as u64) | ((flags as u64) << 32)`.
pub extern "C" fn jit_fpu_mul(a: u32, b: u32) -> u64 {
    pack_fpu_result(ps2float::mul(a, b))
}

/// Pure leaf exact `ps2float::div` helper returning `(bits as u64) | ((flags as u64) << 32)`.
pub extern "C" fn jit_fpu_div(a: u32, b: u32) -> u64 {
    pack_fpu_result(ps2float::div(a, b))
}

/// Pure leaf exact `ps2float::sqrt` helper returning `(bits as u64) | ((flags as u64) << 32)`.
pub extern "C" fn jit_fpu_sqrt(t: u32) -> u64 {
    pack_fpu_result(ps2float::sqrt(t))
}

/// Pure leaf exact `ps2float::rsqrt` helper returning `(bits as u64) | ((flags as u64) << 32)`.
pub extern "C" fn jit_fpu_rsqrt(s: u32, t: u32) -> u64 {
    pack_fpu_result(ps2float::rsqrt(s, t))
}

/// Pure leaf exact `ps2float::madd` helper returning `(bits as u64) | ((flags as u64) << 32)`.
pub extern "C" fn jit_fpu_madd(acc: u32, s: u32, t: u32) -> u64 {
    pack_fpu_result(ps2float::madd(acc, s, t))
}

/// Pure leaf exact `ps2float::msub` helper returning `(bits as u64) | ((flags as u64) << 32)`.
pub extern "C" fn jit_fpu_msub(acc: u32, s: u32, t: u32) -> u64 {
    pack_fpu_result(ps2float::msub(acc, s, t))
}

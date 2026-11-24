//! `extern "C"` runtime helper functions invoked from compiled x86-64 JIT basic blocks.
//!
//! Every helper takes at most 4 scalar/pointer arguments so both Windows x64 (`rcx, rdx, r8, r9`)
//! and System V AMD64 (`rdi, rsi, rdx, rcx`) pass all arguments strictly in registers without
//! stack spills.

use ps2_core::bus::Bus;
use ps2_core::ee::{EeCpuState, Level1ExceptionCode};
use ps2_core::mmu::VtlbTarget;

/// Encoded load kind passed in `vaddr_and_meta` bits `40..43` to [`jit_slow_read`].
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
}

/// Encoded store kind passed in `vaddr_and_meta` bits `40..43` to [`jit_slow_write`].
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum SlowWriteKind {
    Sb = 0,
    Sh = 1,
    Sw = 2,
    Sd = 3,
    Sq = 4,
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
    let broke =
        cpu.execute_instruction_for_jit(instr, instr_pc, default_after, was_in_delay_slot, bus);
    cpu.cycle_countdown -= 1;

    // If a fallback store (e.g. SWL/SWR/SDL/SDR/SWC1/SQC2) or DMAC kick dirtied RDRAM, exit the
    // block cleanly (pc/next_pc/in_delay_slot are already committed) so the outer loop drains SMC
    // dirty pages before executing the next instruction.
    u64::from(broke || bus.has_smc_dirty_pages())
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
    let kind = ((vaddr_and_meta >> 40) & 0x7) as u8;
    let was_in_delay_slot = ((vaddr_and_meta >> 47) & 1) != 0;
    let insns_before = ((vaddr_and_meta >> 48) & 0xFFFF) as u16;
    let instr_pc = pc_and_after as u32;
    let default_after = (pc_and_after >> 32) as u32;

    // Alignment check matching `EeCpuState::execute_instruction` (`AdEL` on misaligned LH/LHU/LW/LWU/LD).
    let align_mask: u32 = match kind {
        2 | 3 => 1, // LH, LHU
        4 | 5 => 3, // LW, LWU
        6 => 7,     // LD
        _ => 0,     // LB, LBU, LQ (LQ masks low 4 bits)
    };
    if (vaddr & align_mask) != 0 {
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
        cpu.flush_batch_before_io(bus);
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
        _ => {}
    }

    if bus.pending_ee_mmio_error.is_some() || bus.dmac.unimplemented_transfer.is_some() {
        cpu.last_error_pc = instr_pc;
        cpu.request_batch_break();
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

    let vaddr = vaddr_and_meta as u32;
    let rt = ((vaddr_and_meta >> 32) & 0x1F) as usize;
    let kind = ((vaddr_and_meta >> 40) & 0x7) as u8;
    let was_in_delay_slot = ((vaddr_and_meta >> 47) & 1) != 0;
    let insns_before = ((vaddr_and_meta >> 48) & 0xFFFF) as u16;
    let instr_pc = pc_and_after as u32;
    let default_after = (pc_and_after >> 32) as u32;

    let align_mask: u32 = match kind {
        1 => 1, // SH
        2 => 3, // SW
        3 => 7, // SD
        _ => 0, // SB, SQ (SQ masks low 4 bits)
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
        cpu.flush_batch_before_io(bus);
    }

    let translate_addr = if kind == 4 { vaddr & !0xF } else { vaddr };
    let target = bus.vtlb.translate(translate_addr).target;

    match kind {
        0 => bus.write8(vaddr, (cpu.gpr_u32(rt) & 0xFF) as u8),
        1 => bus.write16(vaddr, (cpu.gpr_u32(rt) & 0xFFFF) as u16),
        2 => bus.write32(vaddr, cpu.gpr_u32(rt)),
        3 => bus.write64(vaddr, cpu.gpr_u64(rt)),
        4 => bus.write128(vaddr, cpu.gpr_128(rt)),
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

/// Cold handler invoked when an inline JIT store hits a set bit in the 4 KB `code_page_bitmap`.
///
/// Marks the modified physical 4 KB RDRAM page dirty on `bus`, commits `cpu.pc` / `cpu.next_pc`
/// and `cycle_countdown`, and returns so the block exits immediately and the outer loop
/// invalidates the stale page before executing the next instruction.
///
/// Argument packing:
/// - `page_and_insns`: `(ram_page_idx as u64) | ((insns_completed as u64) << 32)`
/// - `default_after`: post-store guest PC (`instr_pc + 4` or branch target in delay slot)
///
/// # Safety
/// `cpu` and `bus` must be valid, uniquely borrowed pointers for the duration of the call.
pub unsafe extern "C" fn jit_smc_hit(
    cpu: *mut EeCpuState,
    bus: *mut Bus,
    page_and_insns: u64,
    default_after: u64,
) {
    // SAFETY: Caller holds exclusive `&mut EeCpuState` and `&mut Bus`.
    let cpu = unsafe { &mut *cpu };
    // SAFETY: Same exclusive ownership guarantee for `Bus`.
    let bus = unsafe { &mut *bus };

    let page_idx = page_and_insns as u32;
    let insns_completed = (page_and_insns >> 32) as u16;
    let next_pc = default_after as u32;

    bus.mark_ram_smc_dirty(page_idx << 12);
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

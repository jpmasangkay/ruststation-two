//! `extern "C"` Runtime Helper Functions Invoked from Compiled x86-64 IOP Basic Blocks.
//!
//! Every helper takes at most 4 scalar/pointer arguments so both Windows x64 (`rcx, rdx, r8, r9`)
//! and System V AMD64 (`rdi, rsi, rdx, rcx`) pass all arguments strictly in registers.

use ps2_core::bus::Bus;
use ps2_core::iop::{IopCpuState, IopExceptionCode, PendingLoad};

/// Encoded IOP slow-load kind (`bits 40..44` of `vaddr_and_meta`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum IopSlowReadKind {
    Lb = 0,
    Lbu = 1,
    Lh = 2,
    Lhu = 3,
    Lw = 4,
    Lwl = 5,
    Lwr = 6,
}

/// Encoded IOP slow-store kind (`bits 40..44` of `vaddr_and_meta`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum IopSlowWriteKind {
    Sb = 0,
    Sh = 1,
    Sw = 2,
    Swl = 3,
    Swr = 4,
}

/// Slow-path IOP load helper (`LB`/`LBU`/`LH`/`LHU`/`LW`/`LWL`/`LWR`) invoked on non-RAM/non-BIOS
/// addresses (Scratchpad, IOP MMIO), misaligned `LH`/`LHU`/`LW` (`AdEL`), or unaligned `LWL`/`LWR`.
///
/// Argument packing:
/// - `vaddr_and_meta`:
///   - `0..32`: `vaddr: u32`
///   - `32..37`: `rt: u8`
///   - `37..42`: `prev_reg: u8` (`0` = none)
///   - `42..46`: `kind: IopSlowReadKind`
///   - `46`: `was_in_delay_slot: bool`
///   - `47`: `hle_mode: bool`
///   - `48..64`: `insns_before: u16`
/// - `pc_and_prev_val`:
///   - `0..32`: `instr_pc: u32`
///   - `32..64`: `prev_val: u32` (in-flight `PendingLoad.value` when `prev_reg != 0`)
///
/// Return value:
/// - High 32 bits: loaded 32-bit value (when bit 0 == `0` or `2`).
/// - Low 32 bits:
///   - `0`: continue in-block normally (value in high 32 bits).
///   - `1`: exit block immediately (`pc`/`next_pc`/`in_delay_slot`/`cycle_countdown`/`pending_load`
///     already committed — used on `AdEL` exception, HLE MMIO pre-flush bailout, or MMIO error).
///
/// Note: when `was_in_delay_slot == true` and exiting early on HLE MMIO bailout, caller must
/// have already written the branch target into `cpu.next_pc` before calling this helper!
///
/// # Safety
/// `cpu` and `bus` must be valid, uniquely borrowed pointers for the duration of the call.
pub unsafe extern "C" fn iop_slow_read(
    cpu: *mut IopCpuState,
    bus: *mut Bus,
    vaddr_and_meta: u64,
    pc_and_prev_val: u64,
) -> u64 {
    // SAFETY: `IopJit` holds exclusive `&mut IopCpuState` and `&mut Bus` across block execution.
    let cpu = unsafe { &mut *cpu };
    // SAFETY: Same exclusive ownership guarantee for `Bus`.
    let bus = unsafe { &mut *bus };

    let vaddr = vaddr_and_meta as u32;
    let rt = ((vaddr_and_meta >> 32) & 0x1F) as u8;
    let prev_reg = ((vaddr_and_meta >> 37) & 0x1F) as u8;
    let kind = ((vaddr_and_meta >> 42) & 0xF) as u8;
    let was_in_delay_slot = ((vaddr_and_meta >> 46) & 1) != 0;
    let hle_mode = ((vaddr_and_meta >> 47) & 1) != 0;
    let insns_before = ((vaddr_and_meta >> 48) & 0xFFFF) as u16;
    let instr_pc = pc_and_prev_val as u32;
    let prev_val = (pc_and_prev_val >> 32) as u32;

    // Alignment check (`AdEL` on misaligned LH/LHU/LW).
    let align_mask: u32 = match kind {
        2 | 3 => 1, // LH, LHU
        4 => 3,     // LW
        _ => 0,
    };
    if (vaddr & align_mask) != 0 {
        if prev_reg != 0 {
            cpu.write_gpr(prev_reg, prev_val);
        }
        cpu.set_pending_load(None);
        let (vec_pc, vec_next) = cpu.cop0.raise_exception(
            IopExceptionCode::AddressErrorLoad,
            instr_pc,
            was_in_delay_slot,
            Some(vaddr),
        );
        cpu.pc = vec_pc;
        cpu.next_pc = vec_next;
        cpu.in_delay_slot = false;
        cpu.cycle_countdown -= i32::from(insns_before) + 1;
        cpu.cycle_count = cpu.cycle_count.wrapping_add(u64::from(insns_before) + 1);
        cpu.batch_break = true;
        return 1;
    }

    // In standalone HLE `.irx` mode, bail BEFORE executing an IOP MMIO read so the outer loop
    // advances `Bus::step_timers(elapsed * 8)` to the exact IOP cycle before reading timers/INTC.
    let eff_addr = if matches!(kind, 5 | 6) {
        vaddr & !3
    } else {
        vaddr
    };
    if hle_mode && Bus::is_iop_mmio_vaddr(eff_addr) {
        cpu.pc = instr_pc;
        if !was_in_delay_slot {
            cpu.next_pc = instr_pc.wrapping_add(4);
        }
        cpu.in_delay_slot = was_in_delay_slot;
        cpu.set_pending_load(if prev_reg != 0 {
            Some(PendingLoad {
                reg: prev_reg,
                value: prev_val,
            })
        } else {
            None
        });
        cpu.cycle_countdown -= i32::from(insns_before);
        cpu.cycle_count = cpu.cycle_count.wrapping_add(u64::from(insns_before));
        cpu.batch_break = true;
        return 1;
    }

    let val: u32 = match kind {
        0 => (bus.iop_read8(vaddr) as i8) as i32 as u32,
        1 => u32::from(bus.iop_read8(vaddr)),
        2 => (bus.iop_read16(vaddr) as i16) as i32 as u32,
        3 => u32::from(bus.iop_read16(vaddr)),
        4 => bus.iop_read32(vaddr),
        5 => {
            // LWL: merge against in-flight delayed load if `prev_reg == rt`.
            let mem = bus.iop_read32(vaddr & !3);
            let cur_rt = if prev_reg != 0 && prev_reg == rt {
                prev_val
            } else {
                cpu.read_gpr(rt)
            };
            match vaddr & 3 {
                0 => (cur_rt & 0x00FF_FFFF) | (mem << 24),
                1 => (cur_rt & 0x0000_FFFF) | (mem << 16),
                2 => (cur_rt & 0x0000_00FF) | (mem << 8),
                _ => mem,
            }
        }
        _ => {
            // LWR: merge against in-flight delayed load if `prev_reg == rt`.
            let mem = bus.iop_read32(vaddr & !3);
            let cur_rt = if prev_reg != 0 && prev_reg == rt {
                prev_val
            } else {
                cpu.read_gpr(rt)
            };
            match vaddr & 3 {
                0 => mem,
                1 => (cur_rt & 0xFF00_0000) | (mem >> 8),
                2 => (cur_rt & 0xFFFF_0000) | (mem >> 16),
                _ => (cur_rt & 0xFFFF_FF00) | (mem >> 24),
            }
        }
    };

    // Reading `I_CTRL` (`0x1F80_1078`) disables IOP INTC interrupts (`I_CTRL` read-clears);
    // any unimplemented MMIO register sets `pending_iop_mmio_error`. Exit cleanly after committing
    // this instruction if a diagnostic error occurred or INTC state changed.
    if bus.pending_iop_mmio_error.is_some() || (vaddr & 0x1FFF_FFFF) == 0x1F80_1078 {
        if prev_reg != 0 && prev_reg != rt {
            cpu.write_gpr(prev_reg, prev_val);
        }
        cpu.set_pending_load(if rt != 0 {
            Some(PendingLoad {
                reg: rt,
                value: val,
            })
        } else {
            None
        });
        if was_in_delay_slot {
            cpu.pc = cpu.next_pc;
            cpu.next_pc = cpu.pc.wrapping_add(4);
        } else {
            cpu.pc = instr_pc.wrapping_add(4);
            cpu.next_pc = instr_pc.wrapping_add(8);
        }
        cpu.in_delay_slot = false;
        cpu.last_error_pc = instr_pc;
        cpu.cycle_countdown -= i32::from(insns_before) + 1;
        cpu.cycle_count = cpu.cycle_count.wrapping_add(u64::from(insns_before) + 1);
        cpu.sync_intc_cause(bus);
        cpu.batch_break = true;
        return 1;
    }

    u64::from(val) << 32
}

/// Slow-path IOP store helper (`SB`/`SH`/`SW`/`SWL`/`SWR`) invoked on non-RAM addresses (Scratchpad,
/// IOP MMIO, BIOS ROM), misaligned `SH`/`SW` (`AdES`), or unaligned `SWL`/`SWR`.
///
/// Guardrail #3: Sets `cpu.batch_break = true` and returns `1` on ANY IOP MMIO write (so `IopIntc`
/// / timer / DMAC / SIF / CDVD / SIO2 / SPU2 interrupts service on the exact next IOP cycle).
///
/// Argument packing:
/// - `vaddr_and_meta`:
///   - `0..32`: `vaddr: u32`
///   - `32..37`: `rt: u8`
///   - `37..42`: `prev_reg: u8`
///   - `42..46`: `kind: IopSlowWriteKind`
///   - `46`: `was_in_delay_slot: bool`
///   - `47`: `hle_mode: bool`
///   - `48..64`: `insns_before: u16`
/// - `pc_and_prev_val`: `(instr_pc as u64) | ((prev_val as u64) << 32)`
///
/// Returns `1` if the block must exit immediately, `0` to continue in-block.
///
/// # Safety
/// `cpu` and `bus` must be valid, uniquely borrowed pointers for the duration of the call.
pub unsafe extern "C" fn iop_slow_write(
    cpu: *mut IopCpuState,
    bus: *mut Bus,
    vaddr_and_meta: u64,
    pc_and_prev_val: u64,
) -> u64 {
    // SAFETY: Exclusive borrow held by `IopJit` across native execution.
    let cpu = unsafe { &mut *cpu };
    // SAFETY: Exclusive borrow held by `IopJit` across native execution.
    let bus = unsafe { &mut *bus };

    let vaddr = vaddr_and_meta as u32;
    let rt = ((vaddr_and_meta >> 32) & 0x1F) as u8;
    let prev_reg = ((vaddr_and_meta >> 37) & 0x1F) as u8;
    let kind = ((vaddr_and_meta >> 42) & 0xF) as u8;
    let was_in_delay_slot = ((vaddr_and_meta >> 46) & 1) != 0;
    let hle_mode = ((vaddr_and_meta >> 47) & 1) != 0;
    let insns_before = ((vaddr_and_meta >> 48) & 0xFFFF) as u16;
    let instr_pc = pc_and_prev_val as u32;
    let prev_val = (pc_and_prev_val >> 32) as u32;

    let align_mask: u32 = match kind {
        1 => 1, // SH
        2 => 3, // SW
        _ => 0,
    };
    if (vaddr & align_mask) != 0 {
        if prev_reg != 0 {
            cpu.write_gpr(prev_reg, prev_val);
        }
        cpu.set_pending_load(None);
        let (vec_pc, vec_next) = cpu.cop0.raise_exception(
            IopExceptionCode::AddressErrorStore,
            instr_pc,
            was_in_delay_slot,
            Some(vaddr),
        );
        cpu.pc = vec_pc;
        cpu.next_pc = vec_next;
        cpu.in_delay_slot = false;
        cpu.cycle_countdown -= i32::from(insns_before) + 1;
        cpu.cycle_count = cpu.cycle_count.wrapping_add(u64::from(insns_before) + 1);
        cpu.batch_break = true;
        return 1;
    }

    let eff_addr = if matches!(kind, 3 | 4) {
        vaddr & !3
    } else {
        vaddr
    };
    let is_mmio = Bus::is_iop_mmio_vaddr(eff_addr);
    if hle_mode && is_mmio {
        cpu.pc = instr_pc;
        if !was_in_delay_slot {
            cpu.next_pc = instr_pc.wrapping_add(4);
        }
        cpu.in_delay_slot = was_in_delay_slot;
        cpu.set_pending_load(if prev_reg != 0 {
            Some(PendingLoad {
                reg: prev_reg,
                value: prev_val,
            })
        } else {
            None
        });
        cpu.cycle_countdown -= i32::from(insns_before);
        cpu.cycle_count = cpu.cycle_count.wrapping_add(u64::from(insns_before));
        cpu.batch_break = true;
        return 1;
    }

    let rt_val = cpu.read_gpr(rt);
    match kind {
        0 => bus.iop_write8(vaddr, (rt_val & 0xFF) as u8),
        1 => bus.iop_write16(vaddr, (rt_val & 0xFFFF) as u16),
        2 => bus.iop_write32(vaddr, rt_val),
        3 => {
            // SWL
            let aligned = vaddr & !3;
            let mem = bus.iop_read32(aligned);
            let merged = match vaddr & 3 {
                0 => (mem & 0xFFFF_FF00) | (rt_val >> 24),
                1 => (mem & 0xFFFF_0000) | (rt_val >> 16),
                2 => (mem & 0xFF00_0000) | (rt_val >> 8),
                _ => rt_val,
            };
            bus.iop_write32(aligned, merged);
        }
        _ => {
            // SWR
            let aligned = vaddr & !3;
            let mem = bus.iop_read32(aligned);
            let merged = match vaddr & 3 {
                0 => rt_val,
                1 => (mem & 0x0000_00FF) | (rt_val << 8),
                2 => (mem & 0x0000_FFFF) | (rt_val << 16),
                _ => (mem & 0x00FF_FFFF) | (rt_val << 24),
            };
            bus.iop_write32(aligned, merged);
        }
    }

    // Break immediately on ANY IOP MMIO write (Guardrail #3: immediate `IopIntc` IRQ service),
    // diagnostic error, or IOP RAM SMC dirtying (from `SWL`/`SWR` or IOP DMA triggered by MMIO).
    if is_mmio || bus.pending_iop_mmio_error.is_some() || bus.has_iop_smc_dirty_granules() {
        if prev_reg != 0 {
            cpu.write_gpr(prev_reg, prev_val);
        }
        cpu.set_pending_load(None);
        if was_in_delay_slot {
            cpu.pc = cpu.next_pc;
            cpu.next_pc = cpu.pc.wrapping_add(4);
        } else {
            cpu.pc = instr_pc.wrapping_add(4);
            cpu.next_pc = instr_pc.wrapping_add(8);
        }
        cpu.in_delay_slot = false;
        cpu.last_error_pc = instr_pc;
        cpu.cycle_countdown -= i32::from(insns_before) + 1;
        cpu.cycle_count = cpu.cycle_count.wrapping_add(u64::from(insns_before) + 1);
        cpu.sync_intc_cause(bus);
        cpu.batch_break = true;
        return 1;
    }

    0
}

/// Raise an R3000A arithmetic `Overflow` exception (`ADD`/`ADDI`/`SUB`), committing any in-flight
/// `PendingLoad` first (matching `IopCpuState::execute_cycle`).
///
/// # Safety
/// `cpu` must be a valid, uniquely borrowed pointer.
pub unsafe extern "C" fn iop_raise_overflow(
    cpu: *mut IopCpuState,
    instr_pc: u32,
    meta: u64,
    prev_val: u32,
) {
    // SAFETY: Exclusive borrow held by `IopJit`.
    let cpu = unsafe { &mut *cpu };
    let prev_reg = (meta & 0x1F) as u8;
    let was_in_delay_slot = ((meta >> 8) & 1) != 0;
    let insns_before = ((meta >> 16) & 0xFFFF) as u16;
    if prev_reg != 0 {
        cpu.write_gpr(prev_reg, prev_val);
    }
    cpu.set_pending_load(None);
    let (vec_pc, vec_next) = cpu.cop0.raise_exception(
        IopExceptionCode::Overflow,
        instr_pc,
        was_in_delay_slot,
        None,
    );
    cpu.pc = vec_pc;
    cpu.next_pc = vec_next;
    cpu.in_delay_slot = false;
    cpu.cycle_countdown -= i32::from(insns_before) + 1;
    cpu.cycle_count = cpu.cycle_count.wrapping_add(u64::from(insns_before) + 1);
    cpu.batch_break = true;
}

/// Exact R3000A signed 32-bit `DIV` (`muldiv.expected` lines 2-29).
///
/// # Safety
/// `cpu` must be a valid, uniquely borrowed pointer.
pub unsafe extern "C" fn iop_div_signed(cpu: *mut IopCpuState, num: u32, den: u32) {
    // SAFETY: Exclusive borrow held by `IopJit`.
    let cpu = unsafe { &mut *cpu };
    let num_i = num as i32;
    let den_i = den as i32;
    if den_i == 0 {
        cpu.hi = num;
        cpu.lo = if num_i >= 0 { 0xFFFF_FFFF } else { 0x0000_0001 };
    } else if num_i == i32::MIN && den_i == -1 {
        cpu.hi = 0;
        cpu.lo = 0x8000_0000;
    } else {
        cpu.lo = (num_i / den_i) as u32;
        cpu.hi = (num_i % den_i) as u32;
    }
}

/// Exact R3000A unsigned 32-bit `DIVU` (`muldiv.expected` lines 31-58).
///
/// # Safety
/// `cpu` must be a valid, uniquely borrowed pointer.
pub unsafe extern "C" fn iop_div_unsigned(cpu: *mut IopCpuState, num: u32, den: u32) {
    // SAFETY: Exclusive borrow held by `IopJit`.
    let cpu = unsafe { &mut *cpu };
    if let Some(q) = num.checked_div(den) {
        cpu.lo = q;
        cpu.hi = num % den;
    } else {
        cpu.hi = num;
        cpu.lo = 0xFFFF_FFFF;
    }
}

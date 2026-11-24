//! Clean-room EE Kernel HLE Syscall Handler (`crt0`, `fioWrite` stdout, multi-thread priority
//! scheduler, semaphores, and ordered INTC/DMAC interrupt handler chains).
//!
//! Primary clean-room sources (`FETCHED`):
//! - `ps2tek` (`local/ps2tek/index.html` `#bios`): standard EE kernel syscall numbers in `$v1`
//!   (negative numbers denote `i*` interrupt-context variants).
//! - `ps2sdk` (`AFL-2.0`, `ee/kernel/include/kernel.h`): `ee_thread_t`, `ee_thread_status_t`,
//!   `ee_sema_t`, thread status bitmasks (`THS_RUN=0x01`, `THS_READY=0x02`, `THS_WAIT=0x04`,
//!   `THS_SUSPEND=0x08`, `THS_WAITSUSPEND=0x0C`, `THS_DORMANT=0x10`), and wait types
//!   (`TSW_NONE=0`, `TSW_SLEEP=1`, `TSW_SEMA=2`).
//! - `Play!` (`BSD-2-Clause`, `Source/ee/PS2OS.cpp`): `AddIntcHandler`/`AddDmacHandler` ordering
//!   (`next == 0` front, `next == -1` back, `next > 0` insert before `next`), handler cancel on
//!   negative return value, and thread/semaphore state transitions.
//! - `ps2autotests` (`ISC`, `tests/kernel/ee/*` & `common/common-ee.cpp`): hardware-verified
//!   EE kernel thread lifecycle and `SuspendThread(self)` behavior.

use std::collections::VecDeque;
use std::fmt;

use ps2_common::Reg128;

use crate::bus::{Bus, EE_RAM_SIZE};
use crate::ee::state::EeCpuState;

/// SIF command ID for `SifBindRpc` (`local/ps2autotests/tests/cpu/ee/alu.elf` at `0x0011_3B04`).
const SIF_CMD_RPC_BIND: u32 = 0x8000_0009;
/// SIF command ID for `SifCallRpc` (`local/ps2autotests/tests/cpu/ee/alu.elf` at `0x0011_2E48`).
const SIF_CMD_RPC_CALL: u32 = 0x8000_000A;
/// SIF RPC server ID for `FILEIO` (`local/ps2autotests/tests/cpu/ee/alu.elf` at `0x0011_349C`).
const SIF_RPC_SERVER_FILEIO: u32 = 0x8000_0001;
/// `FILEIO` RPC function number `3` (`FIO_F_WRITE`, `alu.elf` at `0x0011_2648`).
const FIO_RPC_WRITE: u32 = 3;

/// Maximum EE threads supported by the HLE kernel (`ps2sdk` `kernel.h` `MAX_THREADS = 256`).
const MAX_EE_THREADS: usize = 256;
/// Maximum EE semaphores supported by the HLE kernel (`ps2sdk` `kernel.h` `MAX_SEMAPHORES = 256`).
const MAX_EE_SEMAS: usize = 256;
/// Maximum EE INTC causes (`0..15`).
const NUM_EE_INTC_CAUSES: usize = 16;
/// Maximum EE DMAC channels (`0..10`).
const NUM_EE_DMAC_CHANNELS: usize = 10;
/// Maximum handlers registered per cause/channel.
const MAX_HANDLERS_PER_LINE: usize = 128;

/// EE Thread status codes (`ps2sdk` `ee/kernel/include/kernel.h`, `FETCHED`).
const THS_RUN: u32 = 0x01;
const THS_READY: u32 = 0x02;
const THS_WAIT: u32 = 0x04;
const THS_SUSPEND: u32 = 0x08;
const THS_WAITSUSPEND: u32 = 0x0C;
const THS_DORMANT: u32 = 0x10;

/// EE Thread wait types (`ps2sdk` `ee/kernel/include/kernel.h`, `FETCHED`).
const TSW_NONE: u32 = 0;
const TSW_SLEEP: u32 = 1;
const TSW_SEMA: u32 = 2;

/// Sentinel `$ra` address pushed when dispatching an EE HLE INTC/DMAC handler.
pub const EE_HLE_IRQ_RETURN_RA: u32 = 0xFFFF_FFF4;
/// Sentinel `$ra` address used if a thread is started before `SetupThread` provides `_root`.
pub const EE_HLE_THREAD_EXIT_RA: u32 = 0xFFFF_FFF8;
/// Top of dedicated HLE kernel interrupt stack in low unused EE kernel RDRAM (`< 0x0008_0000`).
const EE_HLE_IRQ_STACK_TOP: u32 = 0x0007_F000;

/// Full EE CPU register context saved across thread switches and HLE interrupt dispatch.
#[derive(Clone, Debug)]
struct EeThreadContext {
    gpr: [Reg128; 32],
    pc: u32,
    hi: Reg128,
    lo: Reg128,
    sa: u32,
    fpr: [u32; 32],
    fcr31: u32,
    fpu_acc: u32,
}

#[inline]
const fn reg128_sext32(val: i32) -> Reg128 {
    Reg128::from_u64_pair((val as i64) as u64, 0)
}

impl EeThreadContext {
    fn capture(cpu: &EeCpuState, pc: u32) -> Self {
        Self {
            gpr: cpu.gpr,
            pc,
            hi: cpu.hi,
            lo: cpu.lo,
            sa: cpu.sa,
            fpr: cpu.fpr,
            fcr31: cpu.fcr31,
            fpu_acc: cpu.facc,
        }
    }

    fn restore(&self, cpu: &mut EeCpuState) {
        cpu.gpr = self.gpr;
        cpu.hi = self.hi;
        cpu.lo = self.lo;
        cpu.sa = self.sa;
        cpu.fpr = self.fpr;
        cpu.fcr31 = self.fcr31;
        cpu.facc = self.fpu_acc;
        cpu.pc = self.pc;
        cpu.next_pc = self.pc.wrapping_add(4);
        cpu.in_delay_slot = false;
    }

    fn fresh_for_thread(func: u32, stack_top: u32, gp: u32, arg: u32, ra: u32, fcr31: u32) -> Self {
        let mut gpr = [Reg128::ZERO; 32];
        gpr[4] = reg128_sext32(arg as i32); // $a0
        gpr[28] = reg128_sext32(gp as i32); // $gp
        gpr[29] = reg128_sext32(stack_top as i32); // $sp
        gpr[31] = reg128_sext32(ra as i32); // $ra
        Self {
            gpr,
            pc: func,
            hi: Reg128::ZERO,
            lo: Reg128::ZERO,
            sa: 0,
            fpr: [0; 32],
            fcr31,
            fpu_acc: 0,
        }
    }
}

/// One EE kernel thread control block (`ee_thread_t` / `ee_thread_status_t`).
#[derive(Clone, Debug)]
struct EeThread {
    status: u32,
    func: u32,
    stack: u32,
    stack_size: u32,
    gp_reg: u32,
    initial_priority: i32,
    current_priority: i32,
    attr: u32,
    option: u32,
    wait_type: u32,
    wait_id: u32,
    wakeup_count: u32,
    ready_seq: u64,
    ctx: EeThreadContext,
}

/// One EE kernel semaphore (`ee_sema_t`).
#[derive(Clone, Debug)]
struct EeSema {
    count: i32,
    max_count: i32,
    init_count: i32,
    attr: u32,
    option: u32,
    wait_queue: VecDeque<usize>,
}

/// One registered EE INTC or DMAC interrupt handler callback.
#[derive(Copy, Clone, Debug)]
struct EeIrqHandler {
    id: i32,
    func: u32,
    arg: u32,
    gp: u32,
}

/// Active HLE interrupt handler chain execution state.
#[derive(Clone, Debug)]
struct ActiveEeIrq {
    cause_or_ch: u32,
    handlers: Vec<EeIrqHandler>,
    next_index: usize,
    saved_ctx: EeThreadContext,
    interrupted_tid: usize,
    pending_reschedule: bool,
}

/// Error returned when an ELF invokes an unimplemented EE HLE syscall.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum SyscallError {
    /// Syscall number is not implemented in EE HLE.
    Unimplemented(i16),
}

impl fmt::Display for SyscallError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Unimplemented(num) => {
                write!(
                    f,
                    "unimplemented syscall {num} (0x{:02X})",
                    num.unsigned_abs()
                )
            }
        }
    }
}

impl std::error::Error for SyscallError {}

/// Clean-room EE HLE kernel state for running `ps2autotests` `.elf` binaries without a BIOS dump.
pub struct EeHleState {
    /// Bottom of the main thread stack set by `SetupThread` (`0x3C`).
    pub stack_bottom: u32,
    /// End of the heap set by `SetupHeap` (`0x3D`) and queried by `EndOfHeap` (`0x3E`).
    pub heap_end: u32,
    /// `_root` thread exit trampoline address passed to `SetupThread` (`$t0`).
    pub root_return_addr: u32,
    /// Thread table (index `0` unused / `TH_SELF`; `1..MAX_EE_THREADS`).
    threads: Vec<Option<EeThread>>,
    /// Currently running thread ID (`0` when idle thread is active).
    current_tid: usize,
    /// Monotonic sequence number for FIFO tie-breaking among equal-priority ready threads.
    ready_seq_counter: u64,
    /// Semaphore table (`1..MAX_EE_SEMAS`).
    semas: Vec<Option<EeSema>>,
    /// Ordered INTC handler chains per cause (`0..16`).
    intc_handlers: [Vec<EeIrqHandler>; NUM_EE_INTC_CAUSES],
    /// Ordered DMAC handler chains per channel (`0..10`).
    dmac_handlers: [Vec<EeIrqHandler>; NUM_EE_DMAC_CHANNELS],
    /// Next unique handler ID for INTC / DMAC registration.
    next_handler_id: i32,
    /// Active HLE interrupt handler chain currently running on the EE CPU.
    active_irq: Option<ActiveEeIrq>,
    /// Queued `SifRpcEndFunc_t` completion callbacks `(func_addr, end_param)` invoked in IRQ context.
    pending_rpc_callbacks: VecDeque<(u32, u32)>,
    /// OSD configuration word (`GetOsdConfigParam` `0x4B` / `SetOsdConfigParam` `0x4A`).
    /// Initialized with `version = 1` (`1 << 13`) so `InitKernel` detects a patched kernel.
    osd_config: u32,
    /// Custom syscall table entries installed via `SetSyscall` (`0x74`).
    custom_syscalls: [(u16, u32); 16],
    custom_syscall_count: usize,
    /// Whether the guest program has terminated via `Exit` (`0x04`) or main thread exit.
    pub exited: bool,
    /// Exit status code passed to `Exit($a0)`.
    pub exit_code: i32,
}

impl Default for EeHleState {
    fn default() -> Self {
        Self::new()
    }
}

impl EeHleState {
    /// Create a fresh HLE kernel state with boot thread `1` active (`THS_RUN`).
    pub fn new() -> Self {
        let mut threads: Vec<Option<EeThread>> = vec![None; MAX_EE_THREADS];
        let default_sp = (EE_RAM_SIZE as u32) - 0x0002_0000;
        threads[1] = Some(EeThread {
            status: THS_RUN,
            func: 0,
            stack: default_sp,
            stack_size: 0x0002_0000,
            gp_reg: 0,
            initial_priority: 0,
            current_priority: 0,
            attr: 0,
            option: 0,
            wait_type: TSW_NONE,
            wait_id: 0,
            wakeup_count: 0,
            ready_seq: 0,
            ctx: EeThreadContext::fresh_for_thread(0, EE_RAM_SIZE as u32, 0, 0, 0, 0),
        });
        Self {
            stack_bottom: default_sp,
            heap_end: default_sp,
            root_return_addr: 0,
            threads,
            current_tid: 1,
            ready_seq_counter: 1,
            semas: vec![None; MAX_EE_SEMAS],
            intc_handlers: std::array::from_fn(|_| Vec::new()),
            dmac_handlers: std::array::from_fn(|_| Vec::new()),
            next_handler_id: 1,
            active_irq: None,
            pending_rpc_callbacks: VecDeque::new(),
            osd_config: 1 << 13,
            custom_syscalls: [(0, 0); 16],
            custom_syscall_count: 0,
            exited: false,
            exit_code: 0,
        }
    }

    /// Return `true` when the EE HLE kernel is idling (all user threads blocked, no active IRQ).
    #[inline]
    pub fn is_idle(&self) -> bool {
        self.current_tid == 0 && self.active_irq.is_none() && !self.exited
    }

    /// Return `true` while executing an HLE INTC/DMAC handler chain.
    #[inline]
    pub fn in_irq(&self) -> bool {
        self.active_irq.is_some()
    }

    #[inline]
    fn next_ready_seq(&mut self) -> u64 {
        let s = self.ready_seq_counter;
        self.ready_seq_counter = self.ready_seq_counter.wrapping_add(1);
        s
    }

    /// Select the highest-priority runnable thread (`THS_READY` or runnable `current_tid`) and
    /// context-switch `cpu` if needed. Returns `Some(new_pc)` whenever a switch occurred.
    fn reschedule(&mut self, cpu: &mut EeCpuState, caller_resume_pc: u32) -> Option<u32> {
        let prev_tid = self.current_tid;
        if prev_tid != 0 {
            if let Some(prev) = self.threads.get_mut(prev_tid).and_then(Option::as_mut) {
                prev.ctx = EeThreadContext::capture(cpu, caller_resume_pc);
                // Sony EE kernel `SuspendThread(self)` leaves `status == THS_SUSPEND` while still
                // runnable; on reschedule, demote `THS_RUN` or self-suspended current thread back to
                // `THS_READY` so the dispatcher can re-select it with `status = THS_RUN` (`suspend.expected`).
                if prev.status == THS_RUN || prev.status == THS_SUSPEND {
                    prev.status = THS_READY;
                }
            }
        }

        // Pick thread with minimum `current_priority`, breaking ties by earliest `ready_seq`.
        let mut best: Option<(usize, i32, u64)> = None;
        for (tid, slot) in self.threads.iter().enumerate().skip(1) {
            let Some(t) = slot.as_ref() else {
                continue;
            };
            if t.status != THS_READY {
                continue;
            }
            let replace = match best {
                None => true,
                Some((_, best_prio, best_seq)) => {
                    t.current_priority < best_prio
                        || (t.current_priority == best_prio && t.ready_seq < best_seq)
                }
            };
            if replace {
                best = Some((tid, t.current_priority, t.ready_seq));
            }
        }

        let Some((next_tid, _, _)) = best else {
            self.current_tid = 0;
            return None;
        };

        self.current_tid = next_tid;
        if let Some(next) = self.threads[next_tid].as_mut() {
            next.status = THS_RUN;
            if next_tid == prev_tid {
                // Staying on same thread (also restores `THS_SUSPEND -> THS_RUN` after self-suspend).
                return None;
            }
            let next_pc = next.ctx.pc;
            next.ctx.restore(cpu);
            return Some(next_pc);
        }
        None
    }

    /// Remove `tid` from whichever semaphore wait queue it might be sitting in.
    fn detach_from_wait_queue(&mut self, tid: usize) {
        let Some(t) = self.threads.get(tid).and_then(Option::as_ref) else {
            return;
        };
        if t.wait_type == TSW_SEMA {
            let sem_id = t.wait_id as usize;
            if let Some(Some(sema)) = self.semas.get_mut(sem_id) {
                sema.wait_queue.retain(|&w| w != tid);
            }
        }
    }

    /// Check if `cpu.pc` reached an HLE sentinel (`EE_HLE_IRQ_RETURN_RA` or `EE_HLE_THREAD_EXIT_RA`).
    /// Returns `true` if handled (CPU PC updated; caller should not fetch an instruction at sentinel).
    pub fn check_sentinel_return(&mut self, cpu: &mut EeCpuState) -> bool {
        if cpu.pc == EE_HLE_THREAD_EXIT_RA {
            let tid = self.current_tid;
            if tid != 0 {
                self.detach_from_wait_queue(tid);
                if let Some(Some(t)) = self.threads.get_mut(tid) {
                    t.status = THS_DORMANT;
                    t.current_priority = t.initial_priority;
                    t.wait_type = TSW_NONE;
                    t.wait_id = 0;
                    t.wakeup_count = 0;
                }
            }
            if self.reschedule(cpu, 0).is_none() && self.current_tid == 0 {
                self.exited = true;
            }
            return true;
        }

        if cpu.pc != EE_HLE_IRQ_RETURN_RA {
            return false;
        }

        let Some(mut irq) = self.active_irq.take() else {
            return false;
        };

        let ret = cpu.gpr_u32(2) as i32;
        // Sony EE kernel (`dmac_order.expected` & `intc_order.expected`):
        // Returning a negative signed 32-bit integer cancels subsequent handlers in the chain.
        if ret >= 0 && irq.next_index < irq.handlers.len() {
            let h = irq.handlers[irq.next_index];
            irq.next_index += 1;
            let saved_pc = irq.saved_ctx.pc;
            let cause = irq.cause_or_ch;
            self.active_irq = Some(irq);
            Self::enter_irq_handler(cpu, cause, h, saved_pc);
            return true;
        }

        // Handler chain completed: restore interrupted context and reschedule if an `i*` syscall woke a thread.
        let need_resched = irq.pending_reschedule || irq.interrupted_tid == 0;
        let saved_pc = irq.saved_ctx.pc;
        irq.saved_ctx.restore(cpu);
        self.current_tid = irq.interrupted_tid;
        if need_resched {
            let _ = self.reschedule(cpu, saved_pc);
        }
        true
    }

    fn enter_irq_handler(cpu: &mut EeCpuState, cause_or_ch: u32, h: EeIrqHandler, saved_pc: u32) {
        cpu.set_gpr_sext32(4, cause_or_ch as i32); // $a0 = cause / channel
        cpu.set_gpr_sext32(5, h.arg as i32); // $a1 = arg
        cpu.set_gpr_sext32(6, saved_pc as i32); // $a2 = interrupted PC
        if h.gp != 0 {
            cpu.set_gpr_sext32(28, h.gp as i32); // $gp
        }
        cpu.set_gpr_sext32(29, EE_HLE_IRQ_STACK_TOP as i32); // $sp
        cpu.set_gpr_sext32(31, EE_HLE_IRQ_RETURN_RA as i32); // $ra
        cpu.pc = h.func;
        cpu.next_pc = h.func.wrapping_add(4);
        cpu.in_delay_slot = false;
    }

    /// Check pending masked EE DMAC/INTC interrupts that have registered HLE handlers and begin
    /// executing the handler chain if none is currently active.
    pub fn try_dispatch_hle_irq(&mut self, cpu: &mut EeCpuState, bus: &mut Bus) -> bool {
        if self.active_irq.is_some() || self.exited || cpu.in_delay_slot {
            return false;
        }

        // 0. Run any queued SIF RPC completion callback (`cd->end_function(cd->end_param)`,
        // e.g., `ps2sdk` `fileio.c` `_fio_intr` calling `iSignalSema(_fio_completion_sema)`).
        if let Some((end_func, end_param)) = self.pending_rpc_callbacks.pop_front() {
            let saved_ctx = EeThreadContext::capture(cpu, cpu.pc);
            let gp = cpu.gpr_u32(28);
            self.active_irq = Some(ActiveEeIrq {
                cause_or_ch: 0,
                handlers: Vec::new(),
                next_index: 0,
                saved_ctx,
                interrupted_tid: self.current_tid,
                pending_reschedule: false,
            });
            cpu.set_gpr_sext32(4, end_param as i32); // $a0 = end_param
            if gp != 0 {
                cpu.set_gpr_sext32(28, gp as i32);
            }
            cpu.set_gpr_sext32(29, EE_HLE_IRQ_STACK_TOP as i32);
            cpu.set_gpr_sext32(31, EE_HLE_IRQ_RETURN_RA as i32);
            cpu.pc = end_func;
            cpu.next_pc = end_func.wrapping_add(4);
            cpu.in_delay_slot = false;
            return true;
        }

        // 1. Check EE DMAC channel interrupts (`CIS[0..10] & CIM[0..10]`).
        let dmac_pending = bus.dmac.d_stat & (bus.dmac.d_stat >> 16) & 0x03FF;
        if dmac_pending != 0 {
            for ch in 0..NUM_EE_DMAC_CHANNELS {
                if (dmac_pending & (1u32 << ch)) != 0 && !self.dmac_handlers[ch].is_empty() {
                    // Acknowledge channel CIS bit (W1C behavior of `D_STAT`).
                    bus.dmac.d_stat &= !(1u32 << ch);
                    let handlers = self.dmac_handlers[ch].clone();
                    let saved_ctx = EeThreadContext::capture(cpu, cpu.pc);
                    let first = handlers[0];
                    self.active_irq = Some(ActiveEeIrq {
                        cause_or_ch: ch as u32,
                        handlers,
                        next_index: 1,
                        saved_ctx: saved_ctx.clone(),
                        interrupted_tid: self.current_tid,
                        pending_reschedule: false,
                    });
                    Self::enter_irq_handler(cpu, ch as u32, first, saved_ctx.pc);
                    return true;
                }
            }
        }

        // 2. Check EE INTC interrupts (`I_STAT & I_MASK`).
        let intc_pending = bus.intc.read_stat() & bus.intc.read_mask();
        if intc_pending != 0 {
            for cause in 0..NUM_EE_INTC_CAUSES {
                if (intc_pending & (1u32 << cause)) != 0 && !self.intc_handlers[cause].is_empty() {
                    bus.intc.write_stat(1u32 << cause);
                    let handlers = self.intc_handlers[cause].clone();
                    let saved_ctx = EeThreadContext::capture(cpu, cpu.pc);
                    let first = handlers[0];
                    self.active_irq = Some(ActiveEeIrq {
                        cause_or_ch: cause as u32,
                        handlers,
                        next_index: 1,
                        saved_ctx: saved_ctx.clone(),
                        interrupted_tid: self.current_tid,
                        pending_reschedule: false,
                    });
                    Self::enter_irq_handler(cpu, cause as u32, first, saved_ctx.pc);
                    return true;
                }
            }
        }

        false
    }

    fn insert_handler(
        list: &mut Vec<EeIrqHandler>,
        id: i32,
        func: u32,
        next: i32,
        arg: u32,
        gp: u32,
    ) -> i32 {
        if list.len() >= MAX_HANDLERS_PER_LINE {
            return -1;
        }
        let entry = EeIrqHandler { id, func, arg, gp };
        if next == 0 {
            list.insert(0, entry);
        } else if next == -1 {
            list.push(entry);
        } else if let Some(pos) = list.iter().position(|h| h.id == next) {
            list.insert(pos, entry);
        } else {
            list.push(entry);
        }
        id
    }

    fn remove_handler(list: &mut Vec<EeIrqHandler>, handler_id: i32) -> i32 {
        if let Some(pos) = list.iter().position(|h| h.id == handler_id) {
            list.remove(pos);
            list.len() as i32
        } else {
            -1
        }
    }

    /// Handle an EE `SYSCALL` instruction using the syscall number in `$v1` (`gpr[3]`).
    ///
    /// Returns `Ok(Some(next_pc))` if the syscall switched threads/PC, `Ok(None)` if execution
    /// should advance to `resume_pc`, or `Err(SyscallError::Unimplemented(num))` for unknown syscalls.
    pub fn handle_syscall(
        &mut self,
        cpu: &mut EeCpuState,
        bus: &mut Bus,
        resume_pc: u32,
    ) -> Result<Option<u32>, SyscallError> {
        let num = cpu.gpr_u32(3) as i16;
        let a0 = cpu.gpr_u32(4);
        let a1 = cpu.gpr_u32(5);
        let a2 = cpu.gpr_u32(6);
        let a3 = cpu.gpr_u32(7);
        let t0 = cpu.gpr_u32(8);

        match num {
            // 0x04: Exit(int status)
            0x04 => {
                self.exit_code = a0 as i32;
                self.exited = true;
                Ok(None)
            }

            // 0x10: AddIntcHandler / AddIntcHandler2(cause, handler, next, arg)
            0x10 => {
                let cause = a0 as usize;
                let res = if cause < NUM_EE_INTC_CAUSES {
                    let id = self.next_handler_id;
                    self.next_handler_id = self.next_handler_id.wrapping_add(1).max(1);
                    let gp = cpu.gpr_u32(28);
                    Self::insert_handler(&mut self.intc_handlers[cause], id, a1, a2 as i32, a3, gp)
                } else {
                    -1
                };
                cpu.set_gpr_sext32(2, res);
                Ok(None)
            }

            // 0x11: RemoveIntcHandler(cause, handler_id)
            0x11 => {
                let cause = a0 as usize;
                let res = if cause < NUM_EE_INTC_CAUSES {
                    Self::remove_handler(&mut self.intc_handlers[cause], a1 as i32)
                } else {
                    -1
                };
                cpu.set_gpr_sext32(2, res);
                Ok(None)
            }

            // 0x12: AddDmacHandler / AddDmacHandler2(channel, handler, next, arg)
            0x12 => {
                let ch = a0 as usize;
                let res = if ch < NUM_EE_DMAC_CHANNELS {
                    let id = self.next_handler_id;
                    self.next_handler_id = self.next_handler_id.wrapping_add(1).max(1);
                    let gp = cpu.gpr_u32(28);
                    Self::insert_handler(&mut self.dmac_handlers[ch], id, a1, a2 as i32, a3, gp)
                } else {
                    -1
                };
                cpu.set_gpr_sext32(2, res);
                Ok(None)
            }

            // 0x13: RemoveDmacHandler(channel, handler_id)
            0x13 => {
                let ch = a0 as usize;
                let res = if ch < NUM_EE_DMAC_CHANNELS {
                    Self::remove_handler(&mut self.dmac_handlers[ch], a1 as i32)
                } else {
                    -1
                };
                cpu.set_gpr_sext32(2, res);
                Ok(None)
            }

            // 0x14: _EnableIntc(cause), -0x1A: _iEnableIntc(cause)
            0x14 | -0x1A => {
                let cause = a0 as usize;
                let changed = if cause < NUM_EE_INTC_CAUSES {
                    let bit = 1u32 << cause;
                    if (bus.intc.read_mask() & bit) == 0 {
                        bus.intc.write_mask(bit);
                        1
                    } else {
                        0
                    }
                } else {
                    0
                };
                cpu.set_gpr_sext32(2, changed);
                Ok(None)
            }

            // 0x15: _DisableIntc(cause), -0x15 / -0x1B: _iDisableIntc(cause)
            0x15 | -0x15 | -0x1B => {
                let cause = a0 as usize;
                let changed = if cause < NUM_EE_INTC_CAUSES {
                    let bit = 1u32 << cause;
                    if (bus.intc.read_mask() & bit) != 0 {
                        bus.intc.write_mask(bit);
                        1
                    } else {
                        0
                    }
                } else {
                    0
                };
                cpu.set_gpr_sext32(2, changed);
                Ok(None)
            }

            // 0x16: _EnableDmac(channel), -0x1C: _iEnableDmac(channel)
            0x16 | -0x1C => {
                let ch = a0 as usize;
                let changed = if ch < NUM_EE_DMAC_CHANNELS {
                    let mask_bit = 1u32 << (16 + ch);
                    if (bus.dmac.d_stat & mask_bit) == 0 {
                        bus.dmac.d_stat ^= mask_bit;
                        1
                    } else {
                        0
                    }
                } else {
                    0
                };
                cpu.set_gpr_sext32(2, changed);
                Ok(None)
            }

            // 0x17: _DisableDmac(channel), -0x17 / -0x1D: _iDisableDmac(channel)
            0x17 | -0x17 | -0x1D => {
                let ch = a0 as usize;
                let changed = if ch < NUM_EE_DMAC_CHANNELS {
                    let mask_bit = 1u32 << (16 + ch);
                    if (bus.dmac.d_stat & mask_bit) != 0 {
                        bus.dmac.d_stat ^= mask_bit;
                        1
                    } else {
                        0
                    }
                } else {
                    0
                };
                cpu.set_gpr_sext32(2, changed);
                Ok(None)
            }

            // 0x20: CreateThread(ee_thread_t *param)
            0x20 => {
                let func = bus.read32(a0.wrapping_add(4));
                let stack = bus.read32(a0.wrapping_add(8));
                let stack_size = bus.read32(a0.wrapping_add(12));
                let gp_reg = bus.read32(a0.wrapping_add(16));
                let initial_priority = bus.read32(a0.wrapping_add(20)) as i32;
                let attr = bus.read32(a0.wrapping_add(28));
                let option = bus.read32(a0.wrapping_add(32));

                if !(0..128).contains(&initial_priority) {
                    cpu.set_gpr_sext32(2, -1);
                    return Ok(None);
                }

                let free_tid = (1..MAX_EE_THREADS).find(|&i| self.threads[i].is_none());
                let Some(tid) = free_tid else {
                    cpu.set_gpr_sext32(2, -1);
                    return Ok(None);
                };

                let sp = stack.wrapping_add(stack_size) & !0xF;
                self.threads[tid] = Some(EeThread {
                    status: THS_DORMANT,
                    func,
                    stack,
                    stack_size,
                    gp_reg,
                    initial_priority,
                    current_priority: initial_priority,
                    attr,
                    option,
                    wait_type: TSW_NONE,
                    wait_id: 0,
                    wakeup_count: 0,
                    ready_seq: 0,
                    ctx: EeThreadContext::fresh_for_thread(
                        func,
                        sp,
                        gp_reg,
                        0,
                        self.root_return_addr,
                        cpu.fcr31,
                    ),
                });
                cpu.set_gpr_sext32(2, tid as i32);
                Ok(None)
            }

            // 0x21: DeleteThread(int tid)
            0x21 => {
                let tid = a0 as usize;
                let ok = tid > 0
                    && tid < MAX_EE_THREADS
                    && tid != self.current_tid
                    && self.threads[tid]
                        .as_ref()
                        .is_some_and(|t| t.status == THS_DORMANT);
                if ok {
                    self.threads[tid] = None;
                    cpu.set_gpr_sext32(2, tid as i32);
                } else {
                    cpu.set_gpr_sext32(2, -1);
                }
                Ok(None)
            }

            // 0x22: StartThread(int tid, void *arg)
            0x22 => {
                let tid = a0 as usize;
                let can_start = tid > 0
                    && tid < MAX_EE_THREADS
                    && tid != self.current_tid
                    && self.threads[tid]
                        .as_ref()
                        .is_some_and(|t| t.status == THS_DORMANT);
                if !can_start {
                    cpu.set_gpr_sext32(2, -1);
                    return Ok(None);
                }

                let seq = self.next_ready_seq();
                let caller_gp = cpu.gpr_u32(28);
                let fcr31 = cpu.fcr31;
                let ra = if self.root_return_addr != 0 {
                    self.root_return_addr
                } else {
                    EE_HLE_THREAD_EXIT_RA
                };
                if let Some(t) = self.threads[tid].as_mut() {
                    let sp = t.stack.wrapping_add(t.stack_size) & !0xF;
                    let gp = if t.gp_reg != 0 { t.gp_reg } else { caller_gp };
                    t.status = THS_READY;
                    t.current_priority = t.initial_priority;
                    t.wait_type = TSW_NONE;
                    t.wait_id = 0;
                    t.wakeup_count = 0;
                    t.ready_seq = seq;
                    t.ctx = EeThreadContext::fresh_for_thread(t.func, sp, gp, a1, ra, fcr31);
                }
                cpu.set_gpr_sext32(2, tid as i32);
                Ok(self.reschedule(cpu, resume_pc))
            }

            // 0x23: ExitThread(), 0x24: ExitDeleteThread()
            0x23 | 0x24 => {
                let tid = self.current_tid;
                if tid != 0 {
                    self.detach_from_wait_queue(tid);
                    if num == 0x24 {
                        self.threads[tid] = None;
                    } else if let Some(t) = self.threads[tid].as_mut() {
                        t.status = THS_DORMANT;
                        t.current_priority = t.initial_priority;
                        t.wait_type = TSW_NONE;
                        t.wait_id = 0;
                        t.wakeup_count = 0;
                    }
                }
                let next_pc = self.reschedule(cpu, resume_pc);
                if next_pc.is_none() && self.current_tid == 0 {
                    self.exited = true;
                }
                Ok(next_pc)
            }

            // 0x25: TerminateThread(int tid), -0x26: iTerminateThread(int tid)
            0x25 | -0x26 => {
                let tid = a0 as usize;
                let ok = tid > 0
                    && tid < MAX_EE_THREADS
                    && tid != self.current_tid
                    && self.threads[tid]
                        .as_ref()
                        .is_some_and(|t| t.status != THS_DORMANT);
                if !ok {
                    cpu.set_gpr_sext32(2, -1);
                    return Ok(None);
                }
                self.detach_from_wait_queue(tid);
                if let Some(t) = self.threads[tid].as_mut() {
                    t.status = THS_DORMANT;
                    t.current_priority = t.initial_priority;
                    t.wait_type = TSW_NONE;
                    t.wait_id = 0;
                    t.wakeup_count = 0;
                }
                cpu.set_gpr_sext32(2, tid as i32);
                Ok(None)
            }

            // 0x29: ChangeThreadPriority(int tid, int prio), -0x2A: iChangeThreadPriority
            0x29 | -0x2A => {
                let tid = if a0 == 0 {
                    self.current_tid
                } else {
                    a0 as usize
                };
                let new_prio = a1 as i32;
                if tid == 0 || tid >= MAX_EE_THREADS || !(0..128).contains(&new_prio) {
                    cpu.set_gpr_sext32(2, -1);
                    return Ok(None);
                }
                let old_prio = match self.threads[tid].as_mut() {
                    Some(t) if t.status != THS_DORMANT => {
                        let old = t.current_priority;
                        t.current_priority = new_prio;
                        old
                    }
                    _ => {
                        cpu.set_gpr_sext32(2, -1);
                        return Ok(None);
                    }
                };
                cpu.set_gpr_sext32(2, old_prio);
                if num > 0 && self.active_irq.is_none() {
                    Ok(self.reschedule(cpu, resume_pc))
                } else {
                    if let Some(irq) = self.active_irq.as_mut() {
                        irq.pending_reschedule = true;
                    }
                    Ok(None)
                }
            }

            // 0x2F: GetThreadId()
            0x2F => {
                cpu.set_gpr_sext32(2, self.current_tid as i32);
                Ok(None)
            }

            // 0x30: ReferThreadStatus(int tid, ee_thread_status_t *info), -0x31: iReferThreadStatus
            0x30 | -0x31 => {
                let tid = if a0 == 0 {
                    self.current_tid
                } else {
                    a0 as usize
                };
                if tid == 0 || tid >= MAX_EE_THREADS {
                    cpu.set_gpr_sext32(2, -1);
                    return Ok(None);
                }
                let Some(t) = self.threads[tid].as_ref() else {
                    cpu.set_gpr_sext32(2, -1);
                    return Ok(None);
                };
                if a1 != 0 {
                    bus.write32(a1, t.status);
                    bus.write32(a1.wrapping_add(0x04), t.func);
                    bus.write32(a1.wrapping_add(0x08), t.stack);
                    bus.write32(a1.wrapping_add(0x0C), t.stack_size);
                    bus.write32(a1.wrapping_add(0x10), t.gp_reg);
                    bus.write32(a1.wrapping_add(0x14), t.initial_priority as u32);
                    bus.write32(a1.wrapping_add(0x18), t.current_priority as u32);
                    bus.write32(a1.wrapping_add(0x1C), t.attr);
                    bus.write32(a1.wrapping_add(0x20), t.option);
                    bus.write32(a1.wrapping_add(0x24), t.wait_type);
                    bus.write32(a1.wrapping_add(0x28), t.wait_id);
                    bus.write32(a1.wrapping_add(0x2C), t.wakeup_count);
                }
                cpu.set_gpr_sext32(2, t.status as i32);
                Ok(None)
            }

            // 0x32: SleepThread()
            0x32 => {
                let tid = self.current_tid;
                cpu.set_gpr_sext32(2, tid as i32);
                let should_sleep = if let Some(Some(t)) = self.threads.get_mut(tid) {
                    if t.wakeup_count > 0 {
                        t.wakeup_count -= 1;
                        false
                    } else {
                        t.status = THS_WAIT;
                        t.wait_type = TSW_SLEEP;
                        t.wait_id = 0;
                        true
                    }
                } else {
                    false
                };
                if should_sleep {
                    Ok(self.reschedule(cpu, resume_pc))
                } else {
                    Ok(None)
                }
            }

            // 0x33: WakeupThread(int tid), -0x34: iWakeupThread(int tid)
            0x33 | -0x34 => {
                let tid = a0 as usize;
                if tid == 0 || tid >= MAX_EE_THREADS || tid == self.current_tid {
                    cpu.set_gpr_sext32(2, -1);
                    return Ok(None);
                }
                let seq = self.next_ready_seq();
                let mut woke_ready = false;
                match self.threads[tid].as_mut() {
                    Some(t) if t.status != THS_DORMANT => {
                        if t.wait_type == TSW_SLEEP
                            && (t.status == THS_WAIT || t.status == THS_WAITSUSPEND)
                        {
                            t.wait_type = TSW_NONE;
                            t.wait_id = 0;
                            if t.status == THS_WAIT {
                                t.status = THS_READY;
                                t.ready_seq = seq;
                                woke_ready = true;
                            } else {
                                t.status = THS_SUSPEND;
                            }
                        } else {
                            t.wakeup_count = t.wakeup_count.wrapping_add(1);
                        }
                    }
                    _ => {
                        cpu.set_gpr_sext32(2, -1);
                        return Ok(None);
                    }
                }
                cpu.set_gpr_sext32(2, tid as i32);
                if woke_ready {
                    if num > 0 && self.active_irq.is_none() {
                        Ok(self.reschedule(cpu, resume_pc))
                    } else {
                        if let Some(irq) = self.active_irq.as_mut() {
                            irq.pending_reschedule = true;
                        }
                        Ok(None)
                    }
                } else {
                    Ok(None)
                }
            }

            // 0x37: SuspendThread(int tid), -0x38: iSuspendThread(int tid)
            0x37 | -0x38 => {
                let tid = a0 as usize;
                if tid == 0 || tid >= MAX_EE_THREADS {
                    cpu.set_gpr_sext32(2, -1);
                    return Ok(None);
                }
                let Some(t) = self.threads[tid].as_mut() else {
                    cpu.set_gpr_sext32(2, -1);
                    return Ok(None);
                };
                if t.status == THS_DORMANT || (t.status & THS_SUSPEND) != 0 {
                    cpu.set_gpr_sext32(2, -1);
                    return Ok(None);
                }
                if tid == self.current_tid {
                    // Hardware-verified EE kernel behavior (`ee/thread/suspend.expected`):
                    // Suspending `self` sets `status = THS_SUSPEND (0x08)` without descheduling;
                    // the next kernel reschedule returns it to `THS_RUN (0x01)`.
                    t.status = THS_SUSPEND;
                } else if t.status == THS_WAIT {
                    t.status = THS_WAITSUSPEND;
                } else {
                    t.status = THS_SUSPEND;
                }
                cpu.set_gpr_sext32(2, tid as i32);
                Ok(None)
            }

            // 0x39: ResumeThread(int tid), -0x3A: iResumeThread(int tid)
            0x39 | -0x3A => {
                let tid = a0 as usize;
                if tid == 0 || tid >= MAX_EE_THREADS || tid == self.current_tid {
                    cpu.set_gpr_sext32(2, -1);
                    return Ok(None);
                }
                let seq = self.next_ready_seq();
                let mut became_ready = false;
                match self.threads[tid].as_mut() {
                    Some(t) if (t.status & THS_SUSPEND) != 0 => {
                        if t.status == THS_WAITSUSPEND {
                            t.status = THS_WAIT;
                        } else {
                            t.status = THS_READY;
                            t.ready_seq = seq;
                            became_ready = true;
                        }
                    }
                    _ => {
                        cpu.set_gpr_sext32(2, -1);
                        return Ok(None);
                    }
                }
                cpu.set_gpr_sext32(2, tid as i32);
                if became_ready {
                    if num > 0 && self.active_irq.is_none() {
                        Ok(self.reschedule(cpu, resume_pc))
                    } else {
                        if let Some(irq) = self.active_irq.as_mut() {
                            irq.pending_reschedule = true;
                        }
                        Ok(None)
                    }
                } else {
                    Ok(None)
                }
            }

            // 0x3C: RFU060 / SetupThread(void *gp, void *stack, int stack_size, char *args, void *root)
            0x3C => {
                let stack_top = if a1 == 0xFFFF_FFFF {
                    EE_RAM_SIZE as u32
                } else {
                    a1.wrapping_add(a2)
                };
                self.stack_bottom = stack_top.wrapping_sub(a2);
                self.root_return_addr = t0;
                if let Some(Some(main_t)) = self.threads.get_mut(self.current_tid) {
                    main_t.stack = self.stack_bottom;
                    main_t.stack_size = a2;
                    main_t.gp_reg = a0;
                }
                if a0 != 0 {
                    cpu.set_gpr_sext32(28, a0 as i32);
                }
                if a3 != 0 {
                    bus.write32(a3, 0); // argc = 0
                }
                cpu.set_gpr_sext32(2, stack_top as i32);
                Ok(None)
            }

            // 0x3D: RFU061 / SetupHeap(void *heap_start, int heap_size)
            0x3D => {
                self.heap_end = if a1 == 0xFFFF_FFFF {
                    self.stack_bottom
                } else {
                    a0.wrapping_add(a1)
                };
                cpu.set_gpr_sext32(2, a0 as i32);
                Ok(None)
            }

            // 0x3E: EndOfHeap()
            0x3E => {
                cpu.set_gpr_sext32(2, self.heap_end as i32);
                Ok(None)
            }

            // 0x40: CreateSema(ee_sema_t *param)
            0x40 => {
                let max_count = bus.read32(a0.wrapping_add(4)) as i32;
                let init_count = bus.read32(a0.wrapping_add(8)) as i32;
                let attr = bus.read32(a0.wrapping_add(16));
                let option = bus.read32(a0.wrapping_add(20));

                let free_id = (1..MAX_EE_SEMAS).find(|&i| self.semas[i].is_none());
                let Some(id) = free_id else {
                    cpu.set_gpr_sext32(2, -1);
                    return Ok(None);
                };
                self.semas[id] = Some(EeSema {
                    count: init_count,
                    max_count: max_count.max(init_count),
                    init_count,
                    attr,
                    option,
                    wait_queue: VecDeque::new(),
                });
                cpu.set_gpr_sext32(2, id as i32);
                Ok(None)
            }

            // 0x41: DeleteSema(int sema_id)
            0x41 => {
                let id = a0 as usize;
                let Some(sema) = self.semas.get_mut(id).and_then(Option::take) else {
                    cpu.set_gpr_sext32(2, -1);
                    return Ok(None);
                };
                let mut woke_any = false;
                for w_tid in sema.wait_queue {
                    let seq = self.next_ready_seq();
                    if let Some(Some(t)) = self.threads.get_mut(w_tid) {
                        t.wait_type = TSW_NONE;
                        t.wait_id = 0;
                        t.ctx.gpr[2] = reg128_sext32(-1);
                        if t.status == THS_WAITSUSPEND {
                            t.status = THS_SUSPEND;
                        } else if t.status == THS_WAIT {
                            t.status = THS_READY;
                            t.ready_seq = seq;
                            woke_any = true;
                        }
                    }
                }
                cpu.set_gpr_sext32(2, id as i32);
                if woke_any {
                    Ok(self.reschedule(cpu, resume_pc))
                } else {
                    Ok(None)
                }
            }

            // 0x42: SignalSema(int sema_id), -0x43: iSignalSema(int sema_id)
            0x42 | -0x43 => {
                let id = a0 as usize;
                let Some(sema) = self.semas.get_mut(id).and_then(Option::as_mut) else {
                    cpu.set_gpr_sext32(2, -1);
                    return Ok(None);
                };
                let popped = sema.wait_queue.pop_front();
                if let Some(w_tid) = popped {
                    let seq = self.next_ready_seq();
                    let mut became_ready = false;
                    if let Some(Some(t)) = self.threads.get_mut(w_tid) {
                        t.wait_type = TSW_NONE;
                        t.wait_id = 0;
                        if t.status == THS_WAITSUSPEND {
                            t.status = THS_SUSPEND;
                        } else if t.status == THS_WAIT {
                            t.status = THS_READY;
                            t.ready_seq = seq;
                            became_ready = true;
                        }
                    }
                    cpu.set_gpr_sext32(2, id as i32);
                    if became_ready {
                        if num > 0 && self.active_irq.is_none() {
                            return Ok(self.reschedule(cpu, resume_pc));
                        } else if let Some(irq) = self.active_irq.as_mut() {
                            irq.pending_reschedule = true;
                        }
                    }
                    Ok(None)
                } else {
                    if sema.count < sema.max_count {
                        sema.count += 1;
                    }
                    cpu.set_gpr_sext32(2, id as i32);
                    if num > 0 && self.active_irq.is_none() {
                        Ok(self.reschedule(cpu, resume_pc))
                    } else {
                        Ok(None)
                    }
                }
            }

            // 0x44: WaitSema(int sema_id)
            0x44 => {
                let id = a0 as usize;
                let tid = self.current_tid;
                let Some(sema) = self.semas.get_mut(id).and_then(Option::as_mut) else {
                    cpu.set_gpr_sext32(2, -1);
                    return Ok(None);
                };
                if sema.count > 0 {
                    sema.count -= 1;
                    cpu.set_gpr_sext32(2, id as i32);
                    // Rescheduling here mirrors real EE kernel behavior (also resolves `SuspendThread(self)`
                    // when `flushschedf()` -> `fioWrite` acquires its semaphore).
                    Ok(self.reschedule(cpu, resume_pc))
                } else {
                    sema.wait_queue.push_back(tid);
                    if let Some(Some(t)) = self.threads.get_mut(tid) {
                        t.status = THS_WAIT;
                        t.wait_type = TSW_SEMA;
                        t.wait_id = id as u32;
                    }
                    cpu.set_gpr_sext32(2, id as i32);
                    Ok(self.reschedule(cpu, resume_pc))
                }
            }

            // 0x45: PollSema(int sema_id), -0x46: iPollSema
            0x45 | -0x46 => {
                let id = a0 as usize;
                let res = match self.semas.get_mut(id).and_then(Option::as_mut) {
                    Some(sema) if sema.count > 0 => {
                        sema.count -= 1;
                        id as i32
                    }
                    _ => -1,
                };
                cpu.set_gpr_sext32(2, res);
                Ok(None)
            }

            // 0x47: ReferSemaStatus(int sema_id, ee_sema_t *info)
            0x47 | -0x48 => {
                let id = a0 as usize;
                let Some(sema) = self.semas.get(id).and_then(Option::as_ref) else {
                    cpu.set_gpr_sext32(2, -1);
                    return Ok(None);
                };
                if a1 != 0 {
                    bus.write32(a1, sema.count as u32);
                    bus.write32(a1.wrapping_add(4), sema.max_count as u32);
                    bus.write32(a1.wrapping_add(8), sema.init_count as u32);
                    bus.write32(a1.wrapping_add(12), sema.wait_queue.len() as u32);
                    bus.write32(a1.wrapping_add(16), sema.attr);
                    bus.write32(a1.wrapping_add(20), sema.option);
                }
                cpu.set_gpr_sext32(2, id as i32);
                Ok(None)
            }

            // 0x4A: SetOsdConfigParam(void *addr), 0x4B: GetOsdConfigParam(void *addr)
            0x4A => {
                self.osd_config = bus.read32(a0);
                cpu.set_gpr_sext32(2, 0);
                Ok(None)
            }
            0x4B => {
                bus.write32(a0, self.osd_config);
                cpu.set_gpr_sext32(2, 0);
                Ok(None)
            }

            // 0x55: PutTLBEntry, 0x56: SetTLBEntry, 0x5A: Copy, 0x5B: Setup, 0x74: SetSyscall
            0x74 => {
                if self.custom_syscall_count < self.custom_syscalls.len() {
                    self.custom_syscalls[self.custom_syscall_count] = (a0 as u16, a1);
                    self.custom_syscall_count += 1;
                }
                cpu.set_gpr_sext32(2, 0);
                Ok(None)
            }
            0x5A => {
                let word_count = a2 >> 2;
                for i in 0..word_count {
                    let off = i.wrapping_mul(4);
                    let w = bus.read32(a1.wrapping_add(off));
                    bus.write32(a0.wrapping_add(off), w);
                }
                cpu.set_gpr_sext32(2, 0);
                Ok(None)
            }
            0x55 | 0x56 | 0x5B => {
                cpu.set_gpr_sext32(2, 0);
                Ok(None)
            }

            // 0x64: FlushCache(int mode)
            0x64 => {
                cpu.set_gpr_sext32(2, 0);
                Ok(None)
            }

            // 0x77: SifSetDma(SifDmaTransfer_t *dmat, int count), -0x77: iSifSetDma
            0x77 | -0x77 => {
                self.handle_sif_set_dma(bus, a0, a1);
                cpu.set_gpr_sext32(2, 1);
                Ok(None)
            }

            // 0x78: SifSetDChain(), -0x78: iSifSetDChain()
            0x78 | -0x78 => {
                cpu.set_gpr_sext32(2, 0);
                Ok(None)
            }

            // 0x79: SifSetReg(u32 reg, u32 val), 0x7A: SifGetReg(u32 reg)
            0x79 => {
                cpu.set_gpr_sext32(2, 0);
                Ok(None)
            }
            0x7A => {
                let val = match a0 {
                    // SIF_REG_SMFLAG (4): SIF_STAT_SIFINIT | SIF_STAT_CMDINIT | SIF_STAT_BOOTEND
                    4 => 0x0007_0000u32,
                    // 0x8000_0000 (SIF cmd init) and 0x8000_0002 (SIF RPC init)
                    0x8000_0000 | 0x8000_0002 => 1,
                    _ => 0,
                };
                cpu.set_gpr_sext32(2, val as i32);
                Ok(None)
            }

            // 0x7F: GetMemorySize()
            0x7F => {
                cpu.set_gpr_sext32(2, EE_RAM_SIZE as i32);
                Ok(None)
            }

            _ => Err(SyscallError::Unimplemented(num)),
        }
    }

    /// Inspect a `SifSetDma` transfer list and service `SifBindRpc` (`0x8000_0009`) and
    /// `SifCallRpc` (`0x8000_000A`) for `FILEIO` `FIO_F_WRITE` (`fd = 1` / `2` -> EE stdout).
    fn handle_sif_set_dma(&mut self, bus: &mut Bus, dmat_ptr: u32, count: u32) {
        if count == 0 || count > 16 {
            return;
        }

        let cmd_entry_addr = dmat_ptr.wrapping_add((count - 1) * 16);
        let packet_addr = bus.read32(cmd_entry_addr);
        if packet_addr == 0 {
            return;
        }

        let cid = bus.read32(packet_addr.wrapping_add(8));
        // Free the RPC packet slot (`_sif_get_fpacket` checks bit 0 of `packet + 16`).
        bus.write32(packet_addr.wrapping_add(16), 0);

        match cid {
            SIF_CMD_RPC_BIND => {
                let client = bus.read32(packet_addr.wrapping_add(28));
                let sid = bus.read32(packet_addr.wrapping_add(32));
                if client != 0 {
                    bus.write32(client.wrapping_add(20), 1); // client->buff = non-zero
                    bus.write32(client.wrapping_add(36), sid); // client->server = sid
                    self.signal_sif_rpc_client_sema(bus, client);
                }
            }
            SIF_CMD_RPC_CALL => {
                let client = bus.read32(packet_addr.wrapping_add(28));
                let rpc_number = bus.read32(packet_addr.wrapping_add(32));
                let receive = bus.read32(packet_addr.wrapping_add(40));
                let server = bus.read32(packet_addr.wrapping_add(52));

                if server == SIF_RPC_SERVER_FILEIO && rpc_number == FIO_RPC_WRITE && count >= 2 {
                    let sendbuf = bus.read32(dmat_ptr);
                    let fd = bus.read32(sendbuf);
                    let ptr = bus.read32(sendbuf.wrapping_add(4));
                    let size = bus.read32(sendbuf.wrapping_add(8));

                    if (fd == 1 || fd == 2) && size <= (EE_RAM_SIZE as u32) {
                        for i in 0..size {
                            let b = bus.read8(ptr.wrapping_add(i));
                            bus.stdout_buffer.push(b);
                        }
                    }
                    if receive != 0 {
                        bus.write32(receive, size);
                    }
                }
                if client != 0 {
                    // Invoke `cd->end_function(cd->end_param)` (`SifRpcClientData_t` offsets +28/+32)
                    // in IRQ context on the next step (e.g., `fileio.c` `_fio_intr`).
                    let end_func = bus.read32(client.wrapping_add(28));
                    let end_param = bus.read32(client.wrapping_add(32));
                    if end_func != 0 && self.pending_rpc_callbacks.len() < 16 {
                        self.pending_rpc_callbacks.push_back((end_func, end_param));
                    }
                    self.signal_sif_rpc_client_sema(bus, client);
                }
            }
            _ => {}
        }
    }

    /// Signal `client->hdr.sema_id` (`+0x08` in `SifRpcClientData_t`, `ps2sdk` `sifrpc-common.h`)
    /// so synchronous `sceSifBindRpc`/`sceSifCallRpc` calls do not deadlock on `WaitSema`.
    fn signal_sif_rpc_client_sema(&mut self, bus: &mut Bus, client: u32) {
        let sema_id = bus.read32(client.wrapping_add(8)) as i32;
        if sema_id <= 0 {
            return;
        }
        let id = sema_id as usize;
        if let Some(Some(sema)) = self.semas.get_mut(id) {
            if let Some(w_tid) = sema.wait_queue.pop_front() {
                let seq = self.next_ready_seq();
                if let Some(Some(t)) = self.threads.get_mut(w_tid) {
                    t.wait_type = TSW_NONE;
                    t.wait_id = 0;
                    if t.status == THS_WAITSUSPEND {
                        t.status = THS_SUSPEND;
                    } else if t.status == THS_WAIT {
                        t.status = THS_READY;
                        t.ready_seq = seq;
                    }
                }
            } else if sema.count < sema.max_count {
                sema.count += 1;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hle_sif_rpc_fio_write_captures_stdout_and_rejects_unimplemented_syscalls() {
        let mut cpu = EeCpuState::new();
        let mut bus = Bus::new();
        let mut hle = EeHleState::new();

        // Write "Hi\n" at 0x0010_2000
        bus.write8(0x0010_2000, b'H');
        bus.write8(0x0010_2001, b'i');
        bus.write8(0x0010_2002, b'\n');

        // Build `fio_write_arg` at 0x0010_2100: { fd = 1, ptr = 0x0010_2000, size = 3, mis = 0 }
        bus.write32(0x0010_2100, 1);
        bus.write32(0x0010_2104, 0x0010_2000);
        bus.write32(0x0010_2108, 3);
        bus.write32(0x0010_210C, 0);

        // Build `SifCmdRpcCall` packet at 0x0010_2200
        bus.write32(0x0010_2208, SIF_CMD_RPC_CALL);
        bus.write32(0x0010_2210, 1);
        bus.write32(0x0010_2220, FIO_RPC_WRITE);
        bus.write32(0x0010_2228, 0x0010_2300);
        bus.write32(0x0010_2234, SIF_RPC_SERVER_FILEIO);

        // Build 2-entry SifDmaTransfer table at 0x0010_2400
        bus.write32(0x0010_2400, 0x0010_2100);
        bus.write32(0x0010_2410, 0x0010_2200);

        cpu.set_gpr_sext32(3, 0x77);
        cpu.set_gpr_sext32(4, 0x0010_2400);
        cpu.set_gpr_sext32(5, 2);
        assert_eq!(
            hle.handle_syscall(&mut cpu, &mut bus, 0x0010_0008),
            Ok(None)
        );
        assert_eq!(&bus.stdout_buffer, b"Hi\n");
        assert_eq!(bus.read32(0x0010_2300), 3);
        assert_eq!(bus.read32(0x0010_2210), 0);

        cpu.set_gpr_sext32(3, 0x7E);
        assert_eq!(
            hle.handle_syscall(&mut cpu, &mut bus, 0x0010_0008),
            Err(SyscallError::Unimplemented(0x7E))
        );
    }

    #[test]
    fn hle_ee_thread_priority_suspend_self_and_irq_handler_ordering() {
        let mut cpu = EeCpuState::new();
        let mut bus = Bus::new();
        let mut hle = EeHleState::new();

        // Verify SuspendThread(self) sets status 0x08 without descheduling, then WaitSema restores 0x01.
        cpu.set_gpr_sext32(3, 0x37); // SuspendThread(1)
        cpu.set_gpr_sext32(4, 1);
        assert_eq!(
            hle.handle_syscall(&mut cpu, &mut bus, 0x0010_0010),
            Ok(None)
        );
        assert_eq!(cpu.gpr_u32(2), 1);

        cpu.set_gpr_sext32(3, 0x30); // ReferThreadStatus(0, NULL)
        cpu.set_gpr_sext32(4, 0);
        cpu.set_gpr_sext32(5, 0);
        assert_eq!(
            hle.handle_syscall(&mut cpu, &mut bus, 0x0010_0014),
            Ok(None)
        );
        assert_eq!(cpu.gpr_u32(2), THS_SUSPEND);

        // Create sema with init_count = 1 and call WaitSema -> reschedules self back to THS_RUN (0x01).
        bus.write32(0x0010_3004, 1); // max_count
        bus.write32(0x0010_3008, 1); // init_count
        cpu.set_gpr_sext32(3, 0x40);
        cpu.set_gpr_sext32(4, 0x0010_3000);
        assert_eq!(
            hle.handle_syscall(&mut cpu, &mut bus, 0x0010_0018),
            Ok(None)
        );
        let sema_id = cpu.gpr_u32(2);
        cpu.set_gpr_sext32(3, 0x44);
        cpu.set_gpr_sext32(4, sema_id as i32);
        assert_eq!(
            hle.handle_syscall(&mut cpu, &mut bus, 0x0010_001C),
            Ok(None)
        );
        cpu.set_gpr_sext32(3, 0x30);
        cpu.set_gpr_sext32(4, 0);
        cpu.set_gpr_sext32(5, 0);
        assert_eq!(
            hle.handle_syscall(&mut cpu, &mut bus, 0x0010_0020),
            Ok(None)
        );
        assert_eq!(cpu.gpr_u32(2), THS_RUN);

        // Verify AddIntcHandler ordering: push back 1, push front 2, push back 3, insert 4 before 1 -> [2, 4, 1, 3].
        let add =
            |hle: &mut EeHleState, cpu: &mut EeCpuState, bus: &mut Bus, func: u32, next: i32| {
                cpu.set_gpr_sext32(3, 0x10);
                cpu.set_gpr_sext32(4, 2); // INTC_VBLANK_S
                cpu.set_gpr_sext32(5, func as i32);
                cpu.set_gpr_sext32(6, next);
                cpu.set_gpr_sext32(7, 0);
                hle.handle_syscall(cpu, bus, 0x0010_0024).expect("add intc");
                cpu.gpr_u32(2) as i32
            };
        let id1 = add(&mut hle, &mut cpu, &mut bus, 0x1000, -1);
        let _id2 = add(&mut hle, &mut cpu, &mut bus, 0x2000, 0);
        let _id3 = add(&mut hle, &mut cpu, &mut bus, 0x3000, -1);
        let _id4 = add(&mut hle, &mut cpu, &mut bus, 0x4000, id1);
        let funcs: Vec<u32> = hle.intc_handlers[2].iter().map(|h| h.func).collect();
        assert_eq!(funcs, vec![0x2000, 0x4000, 0x1000, 0x3000]);
    }
}

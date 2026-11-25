//! High-Level Emulation (HLE) of IOP IRX kernel & library module imports (`Task 6a` & Phase 3a Step 5a).
//!
//! Primary source references (`FETCHED`, clean-room):
//! - `ps2sdk` (`AFL-2.0`):
//!   * `iop/kernel/include/kerr.h` (`KE_OK`, `KE_ILLEGAL_INTRCODE`, `KE_FOUND_HANDLER`, `KE_NO_MEMORY`, ...)
//!   * `iop/system/threadman/include/{thbase,thsemap,thevent,thmsgbx,thvpool}.h`
//!   * `iop/system/intrman/include/intrman.h`
//!   * `iop/system/sysclib/include/sysclib.h`
//! - `ps2autotests` (`ISC`): `tests/cpu/iop/*.irx` and `tests/kernel/iop/*/*.{c,expected,irx}`.

use std::collections::VecDeque;

use crate::bus::Bus;
use crate::iop::state::{IopCpuState, PendingLoad, IOP_HLE_EXIT_RA};

/// Magic first word of an IOP `.iop.import` stub table (`0x41E0_0000`, `ps2autotests` `cpu/iop/*.irx`).
pub const IOP_IMPORT_MAGIC: u32 = 0x41E0_0000;

/// Instruction encoding of `jr $ra` (`0x03E0_0008`), first word of every IOP import stub.
pub const MIPS_JR_RA: u32 = 0x03E0_0008;

/// Sentinel `$ra` for spawned IOP HLE threads (triggers implicit `ExitThread` on return).
pub const IOP_HLE_THREAD_EXIT_RA: u32 = 0x0000_0088;

/// Sentinel `$ra` for IOP HLE `intrman` interrupt handlers.
pub const IOP_HLE_IRQ_RETURN_RA: u32 = 0x0000_008C;

/// IOP HLE heap region (`0x0008_0000..0x001E_0000`, `1,441,792` bytes) for thread stacks & VPLs.
const IOP_HLE_HEAP_BASE: u32 = 0x0008_0000;
const IOP_HLE_HEAP_SIZE: u32 = 0x0016_0000;

/// Dedicated IOP HLE interrupt stack top (`32 KiB` below main thread stack `0x001E_8000..0x001F_FFF0`).
const IOP_HLE_IRQ_STACK_TOP: u32 = 0x001E_7FF0;

/// Main IRX thread initial priority (`ps2autotests` `kernel/iop/thread/stat.expected`).
const IOP_MAIN_THREAD_PRIO: i32 = 8;

/// Explicit upper bounds on live HLE kernel objects (TigerStyle bounded tables).
const MAX_IOP_LIVE_OBJECTS: usize = 256;
const MAX_IOP_IRQS: usize = 64;
const MAX_IOP_STR_LEN: usize = 65_536;

/// EE cycles per microsecond (`294.912 MHz` -> `295` EE cycles/us, rounded up).
const EE_CYCLES_PER_USEC: u64 = 295;

// IOP kernel error codes (`ps2sdk` `iop/kernel/include/kerr.h`, `FETCHED`).
const KE_OK: i32 = 0;
const KE_ILLEGAL_INTRCODE: i32 = -101;
const KE_CPUDI: i32 = -102;
const KE_INTRDISABLE: i32 = -103;
const KE_FOUND_HANDLER: i32 = -104;
const KE_NOTFOUND_HANDLER: i32 = -105;
const KE_NO_MEMORY: i32 = -400;
const KE_ILLEGAL_ATTR: i32 = -401;
const KE_ILLEGAL_ENTRY: i32 = -402;
const KE_ILLEGAL_PRIORITY: i32 = -403;
const KE_ILLEGAL_STACK_SIZE: i32 = -404;
const KE_ILLEGAL_THID: i32 = -406;
const KE_UNKNOWN_THID: i32 = -407;
const KE_UNKNOWN_SEMID: i32 = -408;
const KE_UNKNOWN_EVFID: i32 = -409;
const KE_UNKNOWN_MBXID: i32 = -410;
const KE_UNKNOWN_VPLID: i32 = -411;
const KE_DORMANT: i32 = -413;
const KE_NOT_DORMANT: i32 = -414;
const KE_NOT_WAIT: i32 = -416;
const KE_RELEASE_WAIT: i32 = -418;
const KE_SEMA_ZERO: i32 = -419;
const KE_SEMA_OVF: i32 = -420;
const KE_EVF_COND: i32 = -421;
const KE_EVF_MULTI: i32 = -422;
const KE_EVF_ILPAT: i32 = -423;
const KE_MBOX_NOMSG: i32 = -424;
const KE_WAIT_DELETE: i32 = -425;
const KE_ILLEGAL_MEMBLOCK: i32 = -426;
const KE_ILLEGAL_MEMSIZE: i32 = -427;

// `thbase.h` thread status & wait-type constants (`FETCHED`).
const TH_UMODE: u32 = 0x0000_0008;
const TH_ASM: u32 = 0x0100_0000;
const TH_C: u32 = 0x0200_0000;
const TH_VALID_ATTR_MASK: u32 = TH_UMODE | TH_ASM | TH_C;
const TH_MIN_STACK_SIZE: u32 = 0x130;

const THS_RUN: u32 = 0x01;
const THS_READY: u32 = 0x02;
const THS_WAIT: u32 = 0x04;
const THS_SUSPEND: u32 = 0x08;
const THS_WAITSUSPEND: u32 = 0x0C;
const THS_DORMANT: u32 = 0x10;

const TSW_NONE: u32 = 0;
const TSW_SLEEP: u32 = 1;
const TSW_DELAY: u32 = 2;
const TSW_SEMA: u32 = 3;
const TSW_EVENTFLAG: u32 = 4;
const TSW_MBX: u32 = 5;
const TSW_VPL: u32 = 6;

// `thsemap.h`, `thevent.h`, `thmsgbx.h`, `thvpool.h` attributes & modes (`FETCHED`).
const SA_THPRI: u32 = 0x001;
const WEF_OR: u32 = 0x01;
const WEF_CLEAR: u32 = 0x10;
const EA_MULTI: u32 = 0x02;
const MBA_THPRI: u32 = 0x001;
const MBA_MSPRI: u32 = 0x004;
const VA_THPRI: u32 = 0x001;
const VA_MEMBTM: u32 = 0x200;
const VA_VALID_ATTR_MASK: u32 = VA_THPRI | VA_MEMBTM;

/// Error returned when an `.irx` binary invokes an unimplemented IOP module import stub.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct UnimplementedIopImport {
    /// Guest IOP PC of the stub entry (`jr $ra`).
    pub pc: u32,
    /// 8-byte ASCII module name from the enclosing `.iop.import` header.
    pub module: String,
    /// Import function index from the delay-slot `addiu $zero, $zero, index` instruction.
    pub index: u16,
}

impl std::fmt::Display for UnimplementedIopImport {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "UnimplementedIopImport(pc=0x{:08X}, module={:?}, index={})",
            self.pc, self.module, self.index
        )
    }
}

/// Outcome of attempting to handle an IOP `.iop.import` stub in [`IopCpuState::step_hle`].
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum IopImportOutcome {
    /// `pc` is not an IOP `.iop.import` stub; execute `jr $ra` normally.
    NotAStub,
    /// Stub executed without switching threads; execute `jr $ra` + delay slot normally to return.
    Handled,
    /// Stub switched threads or entered idle/exit state; `iop` registers/PC are already updated.
    Switched,
}

/// Saved R3000A CPU context for an IOP HLE thread or interrupted execution frame.
#[derive(Clone, Debug)]
struct IopThreadContext {
    gpr: [u32; 32],
    hi: u32,
    lo: u32,
    pc: u32,
    next_pc: u32,
    in_delay_slot: bool,
    pending_load: Option<PendingLoad>,
}

impl IopThreadContext {
    fn capture_at(iop: &IopCpuState, resume_pc: u32) -> Self {
        Self {
            gpr: iop.gpr,
            hi: iop.hi,
            lo: iop.lo,
            pc: resume_pc,
            next_pc: resume_pc.wrapping_add(4),
            in_delay_slot: false,
            pending_load: None,
        }
    }

    fn capture_exact(iop: &IopCpuState) -> Self {
        Self {
            gpr: iop.gpr,
            hi: iop.hi,
            lo: iop.lo,
            pc: iop.pc,
            next_pc: iop.next_pc,
            in_delay_slot: iop.in_delay_slot,
            pending_load: iop.pending_load(),
        }
    }

    fn restore(&self, iop: &mut IopCpuState) {
        iop.gpr = self.gpr;
        iop.gpr[0] = 0;
        iop.hi = self.hi;
        iop.lo = self.lo;
        iop.pc = self.pc;
        iop.next_pc = self.next_pc;
        iop.in_delay_slot = self.in_delay_slot;
        iop.set_pending_load(self.pending_load);
    }

    fn fresh_for_thread(entry: u32, stack_top: u32, gp: u32, arg: u32, ra: u32) -> Self {
        let mut gpr = [0u32; 32];
        gpr[4] = arg; // $a0
        gpr[28] = gp; // $gp
        gpr[29] = stack_top; // $sp
        gpr[31] = ra; // $ra
        Self {
            gpr,
            hi: 0,
            lo: 0,
            pc: entry,
            next_pc: entry.wrapping_add(4),
            in_delay_slot: false,
            pending_load: None,
        }
    }
}

/// Simple coalescing free-list allocator backing the IOP HLE heap (`0x0008_0000..0x001E_0000`).
#[derive(Clone, Debug)]
struct IopHeapAllocator {
    free_segments: Vec<(u32, u32)>,
}

impl IopHeapAllocator {
    fn new(base: u32, size: u32) -> Self {
        Self {
            free_segments: vec![(base, size)],
        }
    }

    fn alloc(&mut self, size: u32) -> Option<u32> {
        if size == 0 || size > IOP_HLE_HEAP_SIZE {
            return None;
        }
        let aligned = size.checked_add(15)? & !15;
        if aligned == 0 || aligned > IOP_HLE_HEAP_SIZE {
            return None;
        }
        for i in 0..self.free_segments.len() {
            let (addr, len) = self.free_segments[i];
            if len >= aligned {
                if len == aligned {
                    self.free_segments.remove(i);
                } else {
                    self.free_segments[i] = (addr + aligned, len - aligned);
                }
                return Some(addr);
            }
        }
        None
    }

    fn free(&mut self, addr: u32, size: u32) {
        let Some(aligned) = size.checked_add(15).map(|v| v & !15) else {
            return;
        };
        if aligned == 0 {
            return;
        }
        self.free_segments.push((addr, aligned));
        self.free_segments.sort_by_key(|&(a, _)| a);
        let mut merged: Vec<(u32, u32)> = Vec::with_capacity(self.free_segments.len());
        for (a, l) in self.free_segments.drain(..) {
            if let Some(last) = merged.last_mut() {
                if last.0 + last.1 == a {
                    last.1 += l;
                    continue;
                }
            }
            merged.push((a, l));
        }
        self.free_segments = merged;
    }
}

#[derive(Clone, Debug)]
struct IopThread {
    id: i32,
    attr: u32,
    option: u32,
    status: u32,
    entry: u32,
    stack: u32,
    stack_size: u32,
    stack_heap_backed: bool,
    gp_reg: u32,
    init_priority: i32,
    current_priority: i32,
    wait_type: u32,
    wait_id: i32,
    wakeup_count: u32,
    delay_until_ee_cycle: Option<u64>,
    ready_seq: u64,
    ctx: IopThreadContext,
}

#[derive(Clone, Debug)]
struct IopSema {
    id: i32,
    attr: u32,
    option: u32,
    initial: i32,
    max: i32,
    current: i32,
    waiters: VecDeque<i32>,
}

#[derive(Clone, Debug)]
struct EventFlagWaiter {
    tid: i32,
    pattern: u32,
    mode: u32,
    resbits_ptr: u32,
}

#[derive(Clone, Debug)]
struct IopEventFlag {
    id: i32,
    attr: u32,
    option: u32,
    init_bits: u32,
    curr_bits: u32,
    waiters: Vec<EventFlagWaiter>,
}

#[derive(Clone, Debug)]
struct MbxWaiter {
    tid: i32,
    msgvar_ptr: u32,
}

#[derive(Clone, Debug)]
struct IopMbx {
    id: i32,
    attr: u32,
    option: u32,
    messages: Vec<u32>,
    waiters: Vec<MbxWaiter>,
}

#[derive(Clone, Debug)]
struct VplWaiter {
    tid: i32,
    size: i32,
}

#[derive(Clone, Debug)]
struct IopVpl {
    id: i32,
    attr: u32,
    option: u32,
    /// Usable pool size reported by `ReferVplStatus` (`size - 40`, or `-4` when backing alloc failed).
    usable_size: i32,
    /// Backing heap allocation `(base, raw_size)` to return on `DeleteVpl`.
    backing: Option<(u32, u32)>,
    /// Free segments inside the VPL (`(addr, len)`), sorted by address.
    free_segments: Vec<(u32, u32)>,
    /// Allocated blocks `(user_ptr, total_size_including_8b_header)`.
    allocations: Vec<(u32, u32)>,
    waiters: Vec<VplWaiter>,
}

impl IopVpl {
    fn free_size(&self) -> i32 {
        if self.usable_size < 0 {
            return -4;
        }
        self.free_segments.iter().map(|&(_, len)| len as i32).sum()
    }

    fn try_alloc(&mut self, size: i32) -> Result<u32, i32> {
        let aligned = size.wrapping_add(7) & !7;
        if aligned < 0 || self.usable_size < 0 {
            return Err(KE_NO_MEMORY);
        }
        if aligned > self.usable_size {
            return Err(KE_ILLEGAL_MEMSIZE);
        }
        let needed = (aligned as u32) + 8;
        for i in 0..self.free_segments.len() {
            let (addr, len) = self.free_segments[i];
            if len >= needed {
                if len == needed {
                    self.free_segments.remove(i);
                } else {
                    self.free_segments[i] = (addr + needed, len - needed);
                }
                let user_ptr = addr + 8;
                self.allocations.push((user_ptr, needed));
                return Ok(user_ptr);
            }
        }
        Err(KE_NO_MEMORY)
    }

    fn free_block(&mut self, ptr: u32) -> Result<(), i32> {
        let Some(pos) = self.allocations.iter().position(|&(p, _)| p == ptr) else {
            return Err(KE_ILLEGAL_MEMBLOCK);
        };
        let (user_ptr, total_len) = self.allocations.remove(pos);
        let block_start = user_ptr.wrapping_sub(8);
        self.free_segments.push((block_start, total_len));
        self.free_segments.sort_by_key(|&(a, _)| a);
        let mut merged: Vec<(u32, u32)> = Vec::with_capacity(self.free_segments.len());
        for (a, l) in self.free_segments.drain(..) {
            if let Some(last) = merged.last_mut() {
                if last.0 + last.1 == a {
                    last.1 += l;
                    continue;
                }
            }
            merged.push((a, l));
        }
        self.free_segments = merged;
        Ok(())
    }
}

#[derive(Clone, Debug)]
struct ActiveIopIrq {
    saved_ctx: IopThreadContext,
    interrupted_tid: i32,
    pending_reschedule: bool,
}

/// Complete clean-room IOP HLE kernel state (`thbase`, `thsemap`, `thevent`, `thmsgbx`, `thvpool`,
/// `intrman`, `sysclib`, and `stdio`) used by `IopCpuState::step_hle`.
#[derive(Clone, Debug)]
pub struct IopHleState {
    heap: IopHeapAllocator,
    threads: Vec<IopThread>,
    semas: Vec<IopSema>,
    event_flags: Vec<IopEventFlag>,
    mbxs: Vec<IopMbx>,
    vpls: Vec<IopVpl>,
    next_id: i32,
    current_tid: i32,
    ready_seq_counter: u64,
    intr_handlers: [Option<(u32, u32)>; MAX_IOP_IRQS],
    intr_enabled_mask: u64,
    cpu_intr_disabled: bool,
    active_irq: Option<ActiveIopIrq>,
    strtok_ptr: u32,
    pub exited: bool,
    pub exit_code: i32,
}

impl Default for IopHleState {
    fn default() -> Self {
        Self::new()
    }
}

impl IopHleState {
    /// Create a fresh IOP HLE kernel state with main IRX thread `1` active at priority `8`.
    pub fn new() -> Self {
        let main_thread = IopThread {
            id: 1,
            attr: TH_C,
            option: 0,
            status: THS_RUN,
            entry: 0,
            stack: 0x001E_8000,
            stack_size: 0x0001_8000,
            stack_heap_backed: false,
            gp_reg: 0,
            init_priority: IOP_MAIN_THREAD_PRIO,
            current_priority: IOP_MAIN_THREAD_PRIO,
            wait_type: TSW_NONE,
            wait_id: 0,
            wakeup_count: 0,
            delay_until_ee_cycle: None,
            ready_seq: 0,
            ctx: IopThreadContext::fresh_for_thread(0, 0x001F_FFF0, 0, 0, IOP_HLE_EXIT_RA),
        };
        Self {
            heap: IopHeapAllocator::new(IOP_HLE_HEAP_BASE, IOP_HLE_HEAP_SIZE),
            threads: vec![main_thread],
            semas: Vec::new(),
            event_flags: Vec::new(),
            mbxs: Vec::new(),
            vpls: Vec::new(),
            next_id: 2,
            current_tid: 1,
            ready_seq_counter: 1,
            intr_handlers: [None; MAX_IOP_IRQS],
            intr_enabled_mask: 0,
            cpu_intr_disabled: false,
            active_irq: None,
            strtok_ptr: 0,
            exited: false,
            exit_code: 0,
        }
    }

    #[inline]
    fn alloc_id(&mut self) -> i32 {
        let id = self.next_id;
        self.next_id = self.next_id.wrapping_add(1).max(2);
        id
    }

    #[inline]
    fn next_ready_seq(&mut self) -> u64 {
        let s = self.ready_seq_counter;
        self.ready_seq_counter = self.ready_seq_counter.wrapping_add(1);
        s
    }

    /// Return `true` when no IOP HLE thread is runnable and no IRQ handler is active.
    #[inline]
    pub fn is_idle(&self) -> bool {
        self.current_tid == 0 && self.active_irq.is_none() && !self.exited
    }

    /// Return the earliest pending `DelayThread` wakeup cycle in EE cycles, if any.
    pub fn next_delay_ee_cycle(&self) -> Option<u64> {
        self.threads
            .iter()
            .filter_map(|t| t.delay_until_ee_cycle)
            .min()
    }

    fn find_thread(&self, tid: i32) -> Option<&IopThread> {
        self.threads.iter().find(|t| t.id == tid)
    }

    fn find_thread_mut(&mut self, tid: i32) -> Option<&mut IopThread> {
        self.threads.iter_mut().find(|t| t.id == tid)
    }

    fn thread_prio(&self, tid: i32) -> i32 {
        self.find_thread(tid)
            .map(|t| t.current_priority)
            .unwrap_or(i32::MAX)
    }

    fn detach_from_wait_queues(&mut self, tid: i32) {
        for s in &mut self.semas {
            s.waiters.retain(|&w| w != tid);
        }
        for ef in &mut self.event_flags {
            ef.waiters.retain(|w| w.tid != tid);
        }
        for mbx in &mut self.mbxs {
            mbx.waiters.retain(|w| w.tid != tid);
        }
        for vpl in &mut self.vpls {
            vpl.waiters.retain(|w| w.tid != tid);
        }
    }

    /// Wake any delayed threads whose `delay_until_ee_cycle <= now_ee_cycle`, rescheduling if needed.
    pub fn wake_expired_delays(&mut self, iop: &mut IopCpuState, now_ee_cycle: u64) {
        if self.active_irq.is_some() || self.exited {
            return;
        }
        let mut woke_any = false;
        let mut seq = self.ready_seq_counter;
        for t in &mut self.threads {
            if let Some(deadline) = t.delay_until_ee_cycle {
                if now_ee_cycle >= deadline {
                    t.delay_until_ee_cycle = None;
                    t.wait_type = TSW_NONE;
                    t.wait_id = 0;
                    if t.status == THS_WAIT {
                        t.status = THS_READY;
                        t.ready_seq = seq;
                        seq = seq.wrapping_add(1);
                        woke_any = true;
                    } else if t.status == THS_WAITSUSPEND {
                        t.status = THS_SUSPEND;
                    }
                }
            }
        }
        self.ready_seq_counter = seq;
        if woke_any {
            let _ = self.reschedule_exact(iop);
        }
    }

    /// Handle return sentinels (`IOP_HLE_THREAD_EXIT_RA`, `IOP_HLE_IRQ_RETURN_RA`).
    pub fn check_sentinel_return(&mut self, iop: &mut IopCpuState) -> bool {
        if self.current_tid != 0 && iop.pc == IOP_HLE_THREAD_EXIT_RA {
            let tid = self.current_tid;
            self.detach_from_wait_queues(tid);
            if let Some(t) = self.find_thread_mut(tid) {
                t.status = THS_DORMANT;
                t.wait_type = TSW_NONE;
                t.wait_id = 0;
                t.wakeup_count = 0;
                t.delay_until_ee_cycle = None;
            }
            self.reschedule_after_exit(iop);
            return true;
        }

        if self.active_irq.is_some() && iop.pc == IOP_HLE_IRQ_RETURN_RA {
            if let Some(irq) = self.active_irq.take() {
                irq.saved_ctx.restore(iop);
                self.current_tid = irq.interrupted_tid;
                if irq.pending_reschedule || irq.interrupted_tid == 0 {
                    let _ = self.reschedule_exact(iop);
                }
                return true;
            }
        }
        false
    }

    /// Dispatch a pending hardware IOP INTC interrupt registered via `intrman::RegisterIntrHandler`.
    pub fn try_dispatch_hle_irq(&mut self, iop: &mut IopCpuState, bus: &mut Bus) -> bool {
        if self.cpu_intr_disabled || self.active_irq.is_some() || self.exited || iop.in_delay_slot {
            return false;
        }
        let pending = bus.iop_intc.stat & (self.intr_enabled_mask as u32);
        if pending == 0 {
            return false;
        }
        for irq in 0..32usize {
            let bit = 1u32 << irq;
            if (pending & bit) != 0 {
                if let Some((handler_pc, arg)) = self.intr_handlers[irq] {
                    bus.iop_intc.stat &= !bit;
                    let saved_ctx = IopThreadContext::capture_exact(iop);
                    let gp = iop.read_gpr(28);
                    self.active_irq = Some(ActiveIopIrq {
                        saved_ctx,
                        interrupted_tid: self.current_tid,
                        pending_reschedule: false,
                    });
                    iop.write_gpr(4, arg); // $a0 = arg
                    iop.write_gpr(28, gp);
                    iop.write_gpr(29, IOP_HLE_IRQ_STACK_TOP);
                    iop.write_gpr(31, IOP_HLE_IRQ_RETURN_RA);
                    iop.pc = handler_pc;
                    iop.next_pc = handler_pc.wrapping_add(4);
                    iop.in_delay_slot = false;
                    iop.set_pending_load(None);
                    return true;
                }
            }
        }
        false
    }

    fn pick_best_ready_tid(&self) -> Option<i32> {
        let mut best: Option<(i32, i32, u64)> = None;
        for t in &self.threads {
            if t.status != THS_READY {
                continue;
            }
            let replace = match best {
                None => true,
                Some((_, bp, bseq)) => {
                    t.current_priority < bp || (t.current_priority == bp && t.ready_seq < bseq)
                }
            };
            if replace {
                best = Some((t.id, t.current_priority, t.ready_seq));
            }
        }
        best.map(|(id, _, _)| id)
    }

    /// Reschedule from an import stub call site whose return address is `caller_ra`.
    /// Returns `true` if a context switch or idle transition occurred.
    fn reschedule_from_stub(&mut self, iop: &mut IopCpuState, caller_ra: u32) -> bool {
        let prev_tid = self.current_tid;
        if prev_tid != 0 {
            if let Some(prev) = self.find_thread_mut(prev_tid) {
                prev.ctx = IopThreadContext::capture_at(iop, caller_ra);
                if prev.status == THS_RUN {
                    prev.status = THS_READY;
                }
            }
        }
        self.switch_to_best_ready(iop, prev_tid)
    }

    /// Reschedule from an exact CPU state (IRQ return or timer wakeup).
    fn reschedule_exact(&mut self, iop: &mut IopCpuState) -> bool {
        let prev_tid = self.current_tid;
        if prev_tid != 0 {
            if let Some(prev) = self.find_thread_mut(prev_tid) {
                prev.ctx = IopThreadContext::capture_exact(iop);
                if prev.status == THS_RUN {
                    prev.status = THS_READY;
                }
            }
        }
        self.switch_to_best_ready(iop, prev_tid)
    }

    fn reschedule_after_exit(&mut self, iop: &mut IopCpuState) {
        let prev_tid = self.current_tid;
        self.current_tid = 0;
        let _ = self.switch_to_best_ready(iop, prev_tid);
        if self.current_tid == 0
            && self.next_delay_ee_cycle().is_none()
            && self.intr_enabled_mask == 0
        {
            self.exited = true;
        }
    }

    fn switch_to_best_ready(&mut self, iop: &mut IopCpuState, prev_tid: i32) -> bool {
        let Some(next_tid) = self.pick_best_ready_tid() else {
            self.current_tid = 0;
            return true;
        };
        self.current_tid = next_tid;
        if let Some(next) = self.find_thread_mut(next_tid) {
            next.status = THS_RUN;
            if next_tid == prev_tid {
                return false;
            }
            let ctx = next.ctx.clone();
            ctx.restore(iop);
            return true;
        }
        false
    }

    /// Inspect whether `pc` (`instr == 0x03E0_0008`, `jr $ra`) is an IOP `.iop.import` stub entry.
    pub fn try_handle_import_stub(
        &mut self,
        iop: &mut IopCpuState,
        bus: &mut Bus,
        pc: u32,
    ) -> Result<IopImportOutcome, UnimplementedIopImport> {
        let delay_instr = bus.iop_read32(pc.wrapping_add(4));
        if (delay_instr & 0xFFFF_0000) != 0x2400_0000 {
            return Ok(IopImportOutcome::NotAStub);
        }
        let import_index = (delay_instr & 0xFFFF) as u16;
        let Some(module_name) = find_enclosing_import_module(bus, pc) else {
            return Ok(IopImportOutcome::NotAStub);
        };

        let caller_ra = iop.read_gpr(31);
        let a0 = iop.read_gpr(4);
        let a1 = iop.read_gpr(5);
        let a2 = iop.read_gpr(6);
        let a3 = iop.read_gpr(7);

        match (module_name.as_str(), import_index) {
            // --- stdio ---
            ("stdio", 4) => {
                let written = hle_iop_printf(iop, bus);
                iop.write_gpr(2, written as u32);
                Ok(IopImportOutcome::Handled)
            }

            // --- sysclib ---
            ("sysclib", 6) => {
                let c = (a0 & 0xFF) as u8;
                iop.write_gpr(2, c.to_ascii_uppercase() as u32);
                Ok(IopImportOutcome::Handled)
            }
            ("sysclib", 7) => {
                let c = (a0 & 0xFF) as u8;
                iop.write_gpr(2, c.to_ascii_lowercase() as u32);
                Ok(IopImportOutcome::Handled)
            }
            ("sysclib", 10) => {
                // memchr(s, c, n)
                let needle = (a1 & 0xFF) as u8;
                let mut found = 0u32;
                for i in 0..a2.min(MAX_IOP_STR_LEN as u32) {
                    if bus.iop_read8(a0.wrapping_add(i)) == needle {
                        found = a0.wrapping_add(i);
                        break;
                    }
                }
                iop.write_gpr(2, found);
                Ok(IopImportOutcome::Handled)
            }
            ("sysclib", 11 | 15) => {
                // memcmp / bcmp(p, q, n)
                let mut cmp = 0i32;
                for i in 0..a2.min(MAX_IOP_STR_LEN as u32) {
                    let bp = bus.iop_read8(a0.wrapping_add(i)) as i32;
                    let bq = bus.iop_read8(a1.wrapping_add(i)) as i32;
                    if bp != bq {
                        cmp = bp - bq;
                        break;
                    }
                }
                iop.write_gpr(2, cmp as u32);
                Ok(IopImportOutcome::Handled)
            }
            ("sysclib", 12) => {
                // memcpy(dst, src, len)
                for i in 0..a2 {
                    let b = bus.iop_read8(a1.wrapping_add(i));
                    bus.iop_write8(a0.wrapping_add(i), b);
                }
                iop.write_gpr(2, a0);
                Ok(IopImportOutcome::Handled)
            }
            ("sysclib", 13) => {
                // memmove(dst, src, len)
                let len = a2.min(MAX_IOP_STR_LEN as u32) as usize;
                let mut tmp = vec![0u8; len];
                for (i, slot) in tmp.iter_mut().enumerate() {
                    *slot = bus.iop_read8(a1.wrapping_add(i as u32));
                }
                for (i, &b) in tmp.iter().enumerate() {
                    bus.iop_write8(a0.wrapping_add(i as u32), b);
                }
                iop.write_gpr(2, a0);
                Ok(IopImportOutcome::Handled)
            }
            ("sysclib", 14) => {
                // memset(ptr, c, len)
                let byte = (a1 & 0xFF) as u8;
                for i in 0..a2 {
                    bus.iop_write8(a0.wrapping_add(i), byte);
                }
                iop.write_gpr(2, a0);
                Ok(IopImportOutcome::Handled)
            }
            ("sysclib", 16) => {
                // bcopy(src, dst, len)
                let len = a2.min(MAX_IOP_STR_LEN as u32) as usize;
                let mut tmp = vec![0u8; len];
                for (i, slot) in tmp.iter_mut().enumerate() {
                    *slot = bus.iop_read8(a0.wrapping_add(i as u32));
                }
                for (i, &b) in tmp.iter().enumerate() {
                    bus.iop_write8(a1.wrapping_add(i as u32), b);
                }
                Ok(IopImportOutcome::Handled)
            }
            ("sysclib", 17) => {
                // bzero(ptr, len)
                for i in 0..a1 {
                    bus.iop_write8(a0.wrapping_add(i), 0);
                }
                Ok(IopImportOutcome::Handled)
            }
            ("sysclib", 19) => {
                // sprintf(dst, fmt, ...)
                let out = format_iop_printf(iop, bus, a1, 2, None);
                for (i, &b) in out.iter().enumerate() {
                    bus.iop_write8(a0.wrapping_add(i as u32), b);
                }
                bus.iop_write8(a0.wrapping_add(out.len() as u32), 0);
                iop.write_gpr(2, out.len() as u32);
                Ok(IopImportOutcome::Handled)
            }
            ("sysclib", 20) => {
                // strcat(dst, src)
                let dst_len = read_iop_c_string(bus, a0, MAX_IOP_STR_LEN).len() as u32;
                let src = read_iop_c_string(bus, a1, MAX_IOP_STR_LEN);
                for (i, &b) in src.iter().enumerate() {
                    bus.iop_write8(a0.wrapping_add(dst_len + i as u32), b);
                }
                bus.iop_write8(a0.wrapping_add(dst_len + src.len() as u32), 0);
                iop.write_gpr(2, a0);
                Ok(IopImportOutcome::Handled)
            }
            ("sysclib", 21 | 25) => {
                // strchr / index(s, c)
                let needle = (a1 & 0xFF) as u8;
                let mut found = 0u32;
                for i in 0..MAX_IOP_STR_LEN as u32 {
                    let b = bus.iop_read8(a0.wrapping_add(i));
                    if b == needle {
                        found = a0.wrapping_add(i);
                        break;
                    }
                    if b == 0 {
                        break;
                    }
                }
                iop.write_gpr(2, found);
                Ok(IopImportOutcome::Handled)
            }
            ("sysclib", 22) => {
                // strcmp(p, q)
                let mut cmp = 0i32;
                for i in 0..MAX_IOP_STR_LEN as u32 {
                    let bp = bus.iop_read8(a0.wrapping_add(i));
                    let bq = bus.iop_read8(a1.wrapping_add(i));
                    if bp != bq || bp == 0 {
                        cmp = (bp as i32) - (bq as i32);
                        break;
                    }
                }
                iop.write_gpr(2, cmp as u32);
                Ok(IopImportOutcome::Handled)
            }
            ("sysclib", 23) => {
                // strcpy(dst, src)
                let src = read_iop_c_string(bus, a1, MAX_IOP_STR_LEN);
                for (i, &b) in src.iter().enumerate() {
                    bus.iop_write8(a0.wrapping_add(i as u32), b);
                }
                bus.iop_write8(a0.wrapping_add(src.len() as u32), 0);
                iop.write_gpr(2, a0);
                Ok(IopImportOutcome::Handled)
            }
            ("sysclib", 26 | 32) => {
                // rindex / strrchr(s, c)
                let needle = (a1 & 0xFF) as u8;
                let mut found = 0u32;
                for i in 0..MAX_IOP_STR_LEN as u32 {
                    let b = bus.iop_read8(a0.wrapping_add(i));
                    if b == needle {
                        found = a0.wrapping_add(i);
                    }
                    if b == 0 {
                        break;
                    }
                }
                iop.write_gpr(2, found);
                Ok(IopImportOutcome::Handled)
            }
            ("sysclib", 27) => {
                // strlen(s)
                let len = read_iop_c_string(bus, a0, MAX_IOP_STR_LEN).len();
                iop.write_gpr(2, len as u32);
                Ok(IopImportOutcome::Handled)
            }
            ("sysclib", 29) => {
                // strncmp(p, q, n)
                let mut cmp = 0i32;
                for i in 0..a2.min(MAX_IOP_STR_LEN as u32) {
                    let bp = bus.iop_read8(a0.wrapping_add(i));
                    let bq = bus.iop_read8(a1.wrapping_add(i));
                    if bp != bq || bp == 0 {
                        cmp = (bp as i32) - (bq as i32);
                        break;
                    }
                }
                iop.write_gpr(2, cmp as u32);
                Ok(IopImportOutcome::Handled)
            }
            ("sysclib", 30) => {
                // strncpy(dst, src, n)
                let n = a2.min(MAX_IOP_STR_LEN as u32);
                let mut ended = false;
                for i in 0..n {
                    let b = if ended {
                        0
                    } else {
                        let v = bus.iop_read8(a1.wrapping_add(i));
                        if v == 0 {
                            ended = true;
                        }
                        v
                    };
                    bus.iop_write8(a0.wrapping_add(i), b);
                }
                iop.write_gpr(2, a0);
                Ok(IopImportOutcome::Handled)
            }
            ("sysclib", 35) => {
                // strtok(char *s, const char *delim) (`kernel/iop/libc/strtok.expected`)
                let res = self.hle_strtok(bus, a0, a1);
                iop.write_gpr(2, res);
                Ok(IopImportOutcome::Handled)
            }
            ("sysclib", 40) => {
                // wmemcopy(dst, src, bytes)
                let words = a2 / 4;
                for i in 0..words {
                    let off = i.wrapping_mul(4);
                    let w = bus.iop_read32(a1.wrapping_add(off));
                    bus.iop_write32(a0.wrapping_add(off), w);
                }
                iop.write_gpr(2, a0);
                Ok(IopImportOutcome::Handled)
            }
            ("sysclib", 41) => {
                // wmemset(dst, val, bytes)
                let words = a2 / 4;
                for i in 0..words {
                    bus.iop_write32(a0.wrapping_add(i.wrapping_mul(4)), a1);
                }
                iop.write_gpr(2, a0);
                Ok(IopImportOutcome::Handled)
            }
            ("sysclib", 42) => {
                // vsprintf(dst, fmt, va_list)
                let out = format_iop_printf(iop, bus, a1, 0, Some(a2));
                for (i, &b) in out.iter().enumerate() {
                    bus.iop_write8(a0.wrapping_add(i as u32), b);
                }
                bus.iop_write8(a0.wrapping_add(out.len() as u32), 0);
                iop.write_gpr(2, out.len() as u32);
                Ok(IopImportOutcome::Handled)
            }

            // --- intrman ---
            ("intrman", 4) => {
                // RegisterIntrHandler(irq, mode, handler, arg)
                let res = self.intrman_register(a0 as i32, a2, a3);
                iop.write_gpr(2, res as u32);
                Ok(IopImportOutcome::Handled)
            }
            ("intrman", 5) => {
                // ReleaseIntrHandler(irq)
                let res = self.intrman_release(a0 as i32);
                iop.write_gpr(2, res as u32);
                Ok(IopImportOutcome::Handled)
            }
            ("intrman", 6) => {
                // EnableIntr(irq)
                let res = self.intrman_enable(bus, a0 as i32);
                iop.write_gpr(2, res as u32);
                Ok(IopImportOutcome::Handled)
            }
            ("intrman", 7) => {
                // DisableIntr(irq, int *res)
                let res = self.intrman_disable(bus, a0 as i32, a1);
                iop.write_gpr(2, res as u32);
                Ok(IopImportOutcome::Handled)
            }
            ("intrman", 8) => {
                // CpuDisableIntr()
                let res = if self.cpu_intr_disabled {
                    KE_CPUDI
                } else {
                    self.cpu_intr_disabled = true;
                    KE_OK
                };
                iop.write_gpr(2, res as u32);
                Ok(IopImportOutcome::Handled)
            }
            ("intrman", 9) => {
                // CpuEnableIntr()
                self.cpu_intr_disabled = false;
                iop.write_gpr(2, KE_OK as u32);
                Ok(IopImportOutcome::Handled)
            }
            ("intrman", 17) => {
                // CpuSuspendIntr(int *state)
                let was_enabled = !self.cpu_intr_disabled;
                if a0 != 0 {
                    bus.iop_write32(a0, u32::from(was_enabled));
                }
                self.cpu_intr_disabled = true;
                iop.write_gpr(2, if was_enabled { KE_OK } else { KE_CPUDI } as u32);
                Ok(IopImportOutcome::Handled)
            }
            ("intrman", 18) => {
                // CpuResumeIntr(int state)
                self.cpu_intr_disabled = a0 == 0;
                iop.write_gpr(2, KE_OK as u32);
                Ok(IopImportOutcome::Handled)
            }
            ("intrman", 23) => {
                // QueryIntrContext()
                iop.write_gpr(2, u32::from(self.active_irq.is_some()));
                Ok(IopImportOutcome::Handled)
            }

            // --- thbase ---
            ("thbase", 4) => {
                // CreateThread(iop_thread_t *param)
                let res = self.thbase_create_thread(bus, a0);
                iop.write_gpr(2, res as u32);
                Ok(IopImportOutcome::Handled)
            }
            ("thbase", 5) => {
                // DeleteThread(int tid)
                let res = self.thbase_delete_thread(a0 as i32);
                iop.write_gpr(2, res as u32);
                Ok(IopImportOutcome::Handled)
            }
            ("thbase", 6) => {
                // StartThread(int tid, void *arg)
                let (res, need_resched) = self.thbase_start_thread(iop, a0 as i32, a1);
                iop.write_gpr(2, res as u32);
                if need_resched && self.reschedule_from_stub(iop, caller_ra) {
                    Ok(IopImportOutcome::Switched)
                } else {
                    Ok(IopImportOutcome::Handled)
                }
            }
            ("thbase", 8 | 9) => {
                // ExitThread() / ExitDeleteThread()
                let tid = self.current_tid;
                self.detach_from_wait_queues(tid);
                if import_index == 9 {
                    if let Some(pos) = self.threads.iter().position(|t| t.id == tid) {
                        let removed = self.threads.remove(pos);
                        if removed.stack_heap_backed {
                            self.heap.free(removed.stack, removed.stack_size);
                        }
                    }
                } else if let Some(t) = self.find_thread_mut(tid) {
                    t.status = THS_DORMANT;
                    t.wait_type = TSW_NONE;
                    t.wait_id = 0;
                    t.wakeup_count = 0;
                    t.delay_until_ee_cycle = None;
                }
                self.reschedule_after_exit(iop);
                Ok(IopImportOutcome::Switched)
            }
            ("thbase", 10 | 11) => {
                // TerminateThread / iTerminateThread(int tid)
                let res = self.thbase_terminate_thread(a0 as i32);
                iop.write_gpr(2, res as u32);
                Ok(IopImportOutcome::Handled)
            }
            ("thbase", 14 | 15) => {
                // ChangeThreadPriority / iChangeThreadPriority(int tid, int prio)
                let is_intr = import_index == 15;
                let (res, need_resched) =
                    self.thbase_change_priority(a0 as i32, a1 as i32, is_intr);
                iop.write_gpr(2, res as u32);
                if need_resched && self.reschedule_from_stub(iop, caller_ra) {
                    Ok(IopImportOutcome::Switched)
                } else {
                    Ok(IopImportOutcome::Handled)
                }
            }
            ("thbase", 18 | 19) => {
                // ReleaseWaitThread / iReleaseWaitThread(int tid)
                let is_intr = import_index == 19;
                let (res, need_resched) = self.thbase_release_wait(a0 as i32, is_intr);
                iop.write_gpr(2, res as u32);
                if need_resched && self.reschedule_from_stub(iop, caller_ra) {
                    Ok(IopImportOutcome::Switched)
                } else {
                    Ok(IopImportOutcome::Handled)
                }
            }
            ("thbase", 20) => {
                // GetThreadId()
                iop.write_gpr(2, self.current_tid as u32);
                Ok(IopImportOutcome::Handled)
            }
            ("thbase", 22 | 23) => {
                // ReferThreadStatus / iReferThreadStatus(int tid, iop_thread_info_t *info)
                let res = self.thbase_refer_status(bus, a0 as i32, a1);
                iop.write_gpr(2, res as u32);
                Ok(IopImportOutcome::Handled)
            }
            ("thbase", 24) => {
                // SleepThread()
                let tid = self.current_tid;
                iop.write_gpr(2, KE_OK as u32);
                let should_sleep = if let Some(t) = self.find_thread_mut(tid) {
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
                if should_sleep && self.reschedule_from_stub(iop, caller_ra) {
                    Ok(IopImportOutcome::Switched)
                } else {
                    Ok(IopImportOutcome::Handled)
                }
            }
            ("thbase", 25 | 26) => {
                // WakeupThread / iWakeupThread(int tid)
                let is_intr = import_index == 26;
                let (res, need_resched) = self.thbase_wakeup_thread(a0 as i32, is_intr);
                iop.write_gpr(2, res as u32);
                if need_resched && self.reschedule_from_stub(iop, caller_ra) {
                    Ok(IopImportOutcome::Switched)
                } else {
                    Ok(IopImportOutcome::Handled)
                }
            }
            ("thbase", 27 | 28) => {
                // CancelWakeupThread / iCancelWakeupThread(int tid)
                let res = self.thbase_cancel_wakeup(a0 as i32);
                iop.write_gpr(2, res as u32);
                Ok(IopImportOutcome::Handled)
            }
            ("thbase", 33) => {
                // DelayThread(int usec)
                let tid = self.current_tid;
                let delay_ee = u64::from(a0).saturating_mul(EE_CYCLES_PER_USEC).max(1);
                let deadline = bus.scheduler.current_ee_cycle.saturating_add(delay_ee);
                iop.write_gpr(2, KE_OK as u32);
                if let Some(t) = self.find_thread_mut(tid) {
                    t.status = THS_WAIT;
                    t.wait_type = TSW_DELAY;
                    t.wait_id = 0;
                    t.delay_until_ee_cycle = Some(deadline);
                }
                if self.reschedule_from_stub(iop, caller_ra) {
                    Ok(IopImportOutcome::Switched)
                } else {
                    Ok(IopImportOutcome::Handled)
                }
            }

            // --- thsemap ---
            ("thsemap", 4) => {
                let res = self.thsemap_create(bus, a0);
                iop.write_gpr(2, res as u32);
                Ok(IopImportOutcome::Handled)
            }
            ("thsemap", 5) => {
                let (res, need_resched) = self.thsemap_delete(a0 as i32);
                iop.write_gpr(2, res as u32);
                if need_resched && self.reschedule_from_stub(iop, caller_ra) {
                    Ok(IopImportOutcome::Switched)
                } else {
                    Ok(IopImportOutcome::Handled)
                }
            }
            ("thsemap", 6 | 7) => {
                let is_intr = import_index == 7;
                let (res, need_resched) = self.thsemap_signal(a0 as i32, is_intr);
                iop.write_gpr(2, res as u32);
                if need_resched && self.reschedule_from_stub(iop, caller_ra) {
                    Ok(IopImportOutcome::Switched)
                } else {
                    Ok(IopImportOutcome::Handled)
                }
            }
            ("thsemap", 8) => {
                let (res, blocked) = self.thsemap_wait(a0 as i32);
                iop.write_gpr(2, res as u32);
                if blocked && self.reschedule_from_stub(iop, caller_ra) {
                    Ok(IopImportOutcome::Switched)
                } else {
                    Ok(IopImportOutcome::Handled)
                }
            }
            ("thsemap", 9) => {
                let res = self.thsemap_poll(a0 as i32);
                iop.write_gpr(2, res as u32);
                Ok(IopImportOutcome::Handled)
            }
            ("thsemap", 11 | 12) => {
                let res = self.thsemap_refer(bus, a0 as i32, a1);
                iop.write_gpr(2, res as u32);
                Ok(IopImportOutcome::Handled)
            }

            // --- thevent ---
            ("thevent", 4) => {
                let res = self.thevent_create(bus, a0);
                iop.write_gpr(2, res as u32);
                Ok(IopImportOutcome::Handled)
            }
            ("thevent", 5) => {
                let (res, need_resched) = self.thevent_delete(a0 as i32);
                iop.write_gpr(2, res as u32);
                if need_resched && self.reschedule_from_stub(iop, caller_ra) {
                    Ok(IopImportOutcome::Switched)
                } else {
                    Ok(IopImportOutcome::Handled)
                }
            }
            ("thevent", 6 | 7) => {
                let is_intr = import_index == 7;
                let (res, need_resched) = self.thevent_set(bus, a0 as i32, a1, is_intr);
                iop.write_gpr(2, res as u32);
                if need_resched && self.reschedule_from_stub(iop, caller_ra) {
                    Ok(IopImportOutcome::Switched)
                } else {
                    Ok(IopImportOutcome::Handled)
                }
            }
            ("thevent", 8 | 9) => {
                let res = self.thevent_clear(a0 as i32, a1);
                iop.write_gpr(2, res as u32);
                Ok(IopImportOutcome::Handled)
            }
            ("thevent", 10) => {
                // WaitEventFlag(ef, bits, mode, resbits)
                let (res, blocked) = self.thevent_wait_or_poll(bus, a0 as i32, a1, a2, a3, true);
                iop.write_gpr(2, res as u32);
                if blocked && self.reschedule_from_stub(iop, caller_ra) {
                    Ok(IopImportOutcome::Switched)
                } else {
                    Ok(IopImportOutcome::Handled)
                }
            }
            ("thevent", 11) => {
                // PollEventFlag(ef, bits, mode, resbits)
                let (res, _) = self.thevent_wait_or_poll(bus, a0 as i32, a1, a2, a3, false);
                iop.write_gpr(2, res as u32);
                Ok(IopImportOutcome::Handled)
            }
            ("thevent", 13 | 14) => {
                let res = self.thevent_refer(bus, a0 as i32, a1);
                iop.write_gpr(2, res as u32);
                Ok(IopImportOutcome::Handled)
            }

            // --- thmsgbx ---
            ("thmsgbx", 4) => {
                let res = self.thmsgbx_create(bus, a0);
                iop.write_gpr(2, res as u32);
                Ok(IopImportOutcome::Handled)
            }
            ("thmsgbx", 5) => {
                let (res, need_resched) = self.thmsgbx_delete(a0 as i32);
                iop.write_gpr(2, res as u32);
                if need_resched && self.reschedule_from_stub(iop, caller_ra) {
                    Ok(IopImportOutcome::Switched)
                } else {
                    Ok(IopImportOutcome::Handled)
                }
            }
            ("thmsgbx", 6 | 7) => {
                let is_intr = import_index == 7;
                let (res, need_resched) = self.thmsgbx_send(bus, a0 as i32, a1, is_intr);
                iop.write_gpr(2, res as u32);
                if need_resched && self.reschedule_from_stub(iop, caller_ra) {
                    Ok(IopImportOutcome::Switched)
                } else {
                    Ok(IopImportOutcome::Handled)
                }
            }
            ("thmsgbx", 8) => {
                // ReceiveMbx(void **msgvar, int mbxid)
                let (res, blocked) = self.thmsgbx_recv_or_poll(bus, a0, a1 as i32, true);
                iop.write_gpr(2, res as u32);
                if blocked && self.reschedule_from_stub(iop, caller_ra) {
                    Ok(IopImportOutcome::Switched)
                } else {
                    Ok(IopImportOutcome::Handled)
                }
            }
            ("thmsgbx", 9) => {
                // PollMbx(void **msgvar, int mbxid)
                let (res, _) = self.thmsgbx_recv_or_poll(bus, a0, a1 as i32, false);
                iop.write_gpr(2, res as u32);
                Ok(IopImportOutcome::Handled)
            }
            ("thmsgbx", 11 | 12) => {
                let res = self.thmsgbx_refer(bus, a0 as i32, a1);
                iop.write_gpr(2, res as u32);
                Ok(IopImportOutcome::Handled)
            }

            // --- thvpool ---
            ("thvpool", 4) => {
                let res = self.thvpool_create(bus, a0);
                iop.write_gpr(2, res as u32);
                Ok(IopImportOutcome::Handled)
            }
            ("thvpool", 5) => {
                let (res, need_resched) = self.thvpool_delete(a0 as i32);
                iop.write_gpr(2, res as u32);
                if need_resched && self.reschedule_from_stub(iop, caller_ra) {
                    Ok(IopImportOutcome::Switched)
                } else {
                    Ok(IopImportOutcome::Handled)
                }
            }
            ("thvpool", 6) => {
                // AllocateVpl(int vplId, int size)
                let (res, blocked) = self.thvpool_alloc(a0 as i32, a1 as i32, true);
                iop.write_gpr(2, res as u32);
                if blocked && self.reschedule_from_stub(iop, caller_ra) {
                    Ok(IopImportOutcome::Switched)
                } else {
                    Ok(IopImportOutcome::Handled)
                }
            }
            ("thvpool", 7 | 8) => {
                // pAllocateVpl / ipAllocateVpl(int vplId, int size)
                let (res, _) = self.thvpool_alloc(a0 as i32, a1 as i32, false);
                iop.write_gpr(2, res as u32);
                Ok(IopImportOutcome::Handled)
            }
            ("thvpool", 9) => {
                let (res, need_resched) = self.thvpool_free(a0 as i32, a1);
                iop.write_gpr(2, res as u32);
                if need_resched && self.reschedule_from_stub(iop, caller_ra) {
                    Ok(IopImportOutcome::Switched)
                } else {
                    Ok(IopImportOutcome::Handled)
                }
            }
            ("thvpool", 11 | 12) => {
                let res = self.thvpool_refer(bus, a0 as i32, a1);
                iop.write_gpr(2, res as u32);
                Ok(IopImportOutcome::Handled)
            }

            _ => Err(UnimplementedIopImport {
                pc,
                module: module_name,
                index: import_index,
            }),
        }
    }

    // --- sysclib::strtok ---

    fn hle_strtok(&mut self, bus: &mut Bus, s: u32, delim: u32) -> u32 {
        let mut p = if s != 0 { s } else { self.strtok_ptr };
        if p == 0 {
            return 0;
        }
        if delim == 0 {
            self.strtok_ptr = 0;
            return p;
        }
        let delim_bytes = read_iop_c_string(bus, delim, 1024);
        // Skip leading delimiters.
        for _ in 0..MAX_IOP_STR_LEN {
            let b = bus.iop_read8(p);
            if b == 0 {
                self.strtok_ptr = 0;
                return 0;
            }
            if !delim_bytes.contains(&b) {
                break;
            }
            p = p.wrapping_add(1);
        }
        let token_start = p;
        // Scan until next delimiter or NUL terminator.
        for _ in 0..MAX_IOP_STR_LEN {
            let b = bus.iop_read8(p);
            if b == 0 {
                self.strtok_ptr = 0;
                return token_start;
            }
            if delim_bytes.contains(&b) {
                bus.iop_write8(p, 0);
                self.strtok_ptr = p.wrapping_add(1);
                return token_start;
            }
            p = p.wrapping_add(1);
        }
        self.strtok_ptr = 0;
        token_start
    }

    // --- intrman ---

    fn intrman_register(&mut self, irq: i32, handler: u32, arg: u32) -> i32 {
        if irq < 0 || (irq as usize) >= MAX_IOP_IRQS {
            return KE_ILLEGAL_INTRCODE;
        }
        let idx = irq as usize;
        if self.intr_handlers[idx].is_some() {
            return KE_FOUND_HANDLER;
        }
        // Hardware-verified (`kernel/iop/interrupt/{register,release}.expected`):
        // Registering a NULL handler succeeds (`0`) without occupying the slot.
        if handler != 0 {
            self.intr_handlers[idx] = Some((handler, arg));
        }
        KE_OK
    }

    fn intrman_release(&mut self, irq: i32) -> i32 {
        if irq < 0 || (irq as usize) >= MAX_IOP_IRQS {
            return KE_ILLEGAL_INTRCODE;
        }
        if self.intr_handlers[irq as usize].take().is_some() {
            KE_OK
        } else {
            KE_NOTFOUND_HANDLER
        }
    }

    fn intrman_enable(&mut self, bus: &mut Bus, irq: i32) -> i32 {
        if irq < 0 || (irq as usize) >= MAX_IOP_IRQS {
            return KE_ILLEGAL_INTRCODE;
        }
        self.intr_enabled_mask |= 1u64 << (irq as u32);
        if irq < 32 {
            bus.iop_intc.mask |= 1u32 << (irq as u32);
            bus.iop_intc.ctrl = 1;
        }
        KE_OK
    }

    fn intrman_disable(&mut self, bus: &mut Bus, irq: i32, res_ptr: u32) -> i32 {
        if irq < 0 || (irq as usize) >= MAX_IOP_IRQS {
            return KE_ILLEGAL_INTRCODE;
        }
        let mask_bit = 1u64 << (irq as u32);
        let was_enabled = (self.intr_enabled_mask & mask_bit) != 0;
        self.intr_enabled_mask &= !mask_bit;
        if irq < 32 {
            bus.iop_intc.mask &= !(1u32 << (irq as u32));
        }
        if res_ptr != 0 {
            bus.iop_write32(res_ptr, irq as u32);
        }
        if was_enabled {
            KE_OK
        } else {
            KE_INTRDISABLE
        }
    }

    // --- thbase ---

    fn thbase_create_thread(&mut self, bus: &mut Bus, param_ptr: u32) -> i32 {
        let attr = bus.iop_read32(param_ptr);
        let option = bus.iop_read32(param_ptr.wrapping_add(4));
        let entry = bus.iop_read32(param_ptr.wrapping_add(8));
        let stack_size = bus.iop_read32(param_ptr.wrapping_add(12));
        let priority = bus.iop_read32(param_ptr.wrapping_add(16)) as i32;

        if (attr & !TH_VALID_ATTR_MASK) != 0 {
            return KE_ILLEGAL_ATTR;
        }
        if (entry & 3) != 0 {
            return KE_ILLEGAL_ENTRY;
        }
        if !(1..=126).contains(&priority) {
            return KE_ILLEGAL_PRIORITY;
        }
        if stack_size < TH_MIN_STACK_SIZE {
            return KE_ILLEGAL_STACK_SIZE;
        }
        if self.threads.len() >= MAX_IOP_LIVE_OBJECTS {
            return KE_NO_MEMORY;
        }
        let Some(stack_base) = self.heap.alloc(stack_size) else {
            return KE_NO_MEMORY;
        };

        let tid = self.alloc_id();
        self.threads.push(IopThread {
            id: tid,
            attr,
            option,
            status: THS_DORMANT,
            entry,
            stack: stack_base,
            stack_size,
            stack_heap_backed: true,
            gp_reg: 0,
            init_priority: priority,
            // Hardware-verified (`create.expected` & `stat.expected`): dormant unstarted threads report `currentPriority = 0`.
            current_priority: 0,
            wait_type: TSW_NONE,
            wait_id: 0,
            wakeup_count: 0,
            delay_until_ee_cycle: None,
            ready_seq: 0,
            ctx: IopThreadContext::fresh_for_thread(
                entry,
                stack_base.wrapping_add(stack_size) & !0xF,
                0,
                0,
                IOP_HLE_THREAD_EXIT_RA,
            ),
        });
        tid
    }

    fn thbase_delete_thread(&mut self, tid: i32) -> i32 {
        if tid == 0 {
            return KE_ILLEGAL_THID;
        }
        let Some(pos) = self.threads.iter().position(|t| t.id == tid) else {
            return KE_UNKNOWN_THID;
        };
        if tid == self.current_tid || self.threads[pos].status != THS_DORMANT {
            return KE_NOT_DORMANT;
        }
        let removed = self.threads.remove(pos);
        if removed.stack_heap_backed {
            self.heap.free(removed.stack, removed.stack_size);
        }
        KE_OK
    }

    fn thbase_start_thread(&mut self, iop: &IopCpuState, tid: i32, arg: u32) -> (i32, bool) {
        if tid == 0 {
            return (KE_ILLEGAL_THID, false);
        }
        let caller_gp = iop.read_gpr(28);
        let seq = self.next_ready_seq();
        let Some(t) = self.find_thread_mut(tid) else {
            return (KE_UNKNOWN_THID, false);
        };
        if t.status != THS_DORMANT {
            return (KE_NOT_DORMANT, false);
        }
        t.status = THS_READY;
        t.current_priority = t.init_priority;
        t.gp_reg = caller_gp;
        t.wait_type = TSW_NONE;
        t.wait_id = 0;
        t.wakeup_count = 0;
        t.delay_until_ee_cycle = None;
        t.ready_seq = seq;
        let sp = t.stack.wrapping_add(t.stack_size) & !0xF;
        t.ctx =
            IopThreadContext::fresh_for_thread(t.entry, sp, caller_gp, arg, IOP_HLE_THREAD_EXIT_RA);
        (KE_OK, self.active_irq.is_none())
    }

    fn thbase_terminate_thread(&mut self, tid: i32) -> i32 {
        if tid == 0 || tid == self.current_tid {
            return KE_ILLEGAL_THID;
        }
        let Some(status) = self.find_thread(tid).map(|t| t.status) else {
            return KE_UNKNOWN_THID;
        };
        if status == THS_DORMANT {
            return KE_DORMANT;
        }
        self.detach_from_wait_queues(tid);
        if let Some(t) = self.find_thread_mut(tid) {
            t.status = THS_DORMANT;
            t.wait_type = TSW_NONE;
            t.wait_id = 0;
            t.wakeup_count = 0;
            t.delay_until_ee_cycle = None;
        }
        KE_OK
    }

    fn thbase_change_priority(&mut self, tid: i32, prio: i32, is_intr: bool) -> (i32, bool) {
        let resolved = if tid == 0 { self.current_tid } else { tid };
        let Some(t) = self.find_thread_mut(resolved) else {
            return (KE_UNKNOWN_THID, false);
        };
        if t.status == THS_DORMANT {
            return (KE_DORMANT, false);
        }
        let new_prio = if prio == 0 { t.init_priority } else { prio };
        if !(1..=126).contains(&new_prio) {
            return (KE_ILLEGAL_PRIORITY, false);
        }
        t.current_priority = new_prio;
        if is_intr || self.active_irq.is_some() {
            if let Some(irq) = self.active_irq.as_mut() {
                irq.pending_reschedule = true;
            }
            (KE_OK, false)
        } else {
            (KE_OK, true)
        }
    }

    fn thbase_release_wait(&mut self, tid: i32, is_intr: bool) -> (i32, bool) {
        if tid == 0 || tid == self.current_tid {
            return (KE_ILLEGAL_THID, false);
        }
        let Some(status) = self.find_thread(tid).map(|t| t.status) else {
            return (KE_UNKNOWN_THID, false);
        };
        if status != THS_WAIT && status != THS_WAITSUSPEND {
            return (KE_NOT_WAIT, false);
        }
        self.detach_from_wait_queues(tid);
        let seq = self.next_ready_seq();
        let mut became_ready = false;
        if let Some(t) = self.find_thread_mut(tid) {
            t.wait_type = TSW_NONE;
            t.wait_id = 0;
            t.delay_until_ee_cycle = None;
            t.ctx.gpr[2] = KE_RELEASE_WAIT as u32;
            if t.status == THS_WAIT {
                t.status = THS_READY;
                t.ready_seq = seq;
                became_ready = true;
            } else {
                t.status = THS_SUSPEND;
            }
        }
        if became_ready {
            if is_intr || self.active_irq.is_some() {
                if let Some(irq) = self.active_irq.as_mut() {
                    irq.pending_reschedule = true;
                }
                (KE_OK, false)
            } else {
                (KE_OK, true)
            }
        } else {
            (KE_OK, false)
        }
    }

    fn thbase_refer_status(&self, bus: &mut Bus, tid: i32, info_ptr: u32) -> i32 {
        let resolved = if tid == 0 { self.current_tid } else { tid };
        let Some(t) = self.find_thread(resolved) else {
            return KE_UNKNOWN_THID;
        };
        if info_ptr != 0 {
            bus.iop_write32(info_ptr, t.attr);
            bus.iop_write32(info_ptr.wrapping_add(0x04), t.option);
            bus.iop_write32(info_ptr.wrapping_add(0x08), t.status);
            bus.iop_write32(info_ptr.wrapping_add(0x0C), t.entry);
            bus.iop_write32(info_ptr.wrapping_add(0x10), t.stack);
            bus.iop_write32(info_ptr.wrapping_add(0x14), t.stack_size);
            bus.iop_write32(info_ptr.wrapping_add(0x18), t.gp_reg);
            bus.iop_write32(info_ptr.wrapping_add(0x1C), t.init_priority as u32);
            bus.iop_write32(info_ptr.wrapping_add(0x20), t.current_priority as u32);
            bus.iop_write32(info_ptr.wrapping_add(0x24), t.wait_type);
            bus.iop_write32(info_ptr.wrapping_add(0x28), t.wait_id as u32);
            bus.iop_write32(info_ptr.wrapping_add(0x2C), t.wakeup_count);
            bus.iop_write32(info_ptr.wrapping_add(0x30), 0);
        }
        KE_OK
    }

    fn thbase_wakeup_thread(&mut self, tid: i32, is_intr: bool) -> (i32, bool) {
        if tid == 0 || tid == self.current_tid {
            return (KE_ILLEGAL_THID, false);
        }
        let seq = self.next_ready_seq();
        let mut became_ready = false;
        let Some(t) = self.find_thread_mut(tid) else {
            return (KE_UNKNOWN_THID, false);
        };
        if t.status == THS_DORMANT {
            return (KE_DORMANT, false);
        }
        if t.wait_type == TSW_SLEEP && (t.status == THS_WAIT || t.status == THS_WAITSUSPEND) {
            t.wait_type = TSW_NONE;
            t.wait_id = 0;
            t.ctx.gpr[2] = KE_OK as u32;
            if t.status == THS_WAIT {
                t.status = THS_READY;
                t.ready_seq = seq;
                became_ready = true;
            } else {
                t.status = THS_SUSPEND;
            }
        } else {
            t.wakeup_count = t.wakeup_count.wrapping_add(1);
        }
        if became_ready {
            if is_intr || self.active_irq.is_some() {
                if let Some(irq) = self.active_irq.as_mut() {
                    irq.pending_reschedule = true;
                }
                (KE_OK, false)
            } else {
                (KE_OK, true)
            }
        } else {
            (KE_OK, false)
        }
    }

    fn thbase_cancel_wakeup(&mut self, tid: i32) -> i32 {
        let resolved = if tid == 0 { self.current_tid } else { tid };
        let Some(t) = self.find_thread_mut(resolved) else {
            return KE_UNKNOWN_THID;
        };
        let old = t.wakeup_count;
        t.wakeup_count = 0;
        old as i32
    }

    // --- thsemap ---

    fn thsemap_create(&mut self, bus: &mut Bus, param_ptr: u32) -> i32 {
        if self.semas.len() >= MAX_IOP_LIVE_OBJECTS {
            return KE_NO_MEMORY;
        }
        let attr = bus.iop_read32(param_ptr);
        let option = bus.iop_read32(param_ptr.wrapping_add(4));
        let initial = bus.iop_read32(param_ptr.wrapping_add(8)) as i32;
        let max = bus.iop_read32(param_ptr.wrapping_add(12)) as i32;
        let id = self.alloc_id();
        self.semas.push(IopSema {
            id,
            attr,
            option,
            initial,
            max: max.max(initial),
            current: initial,
            waiters: VecDeque::new(),
        });
        id
    }

    fn thsemap_delete(&mut self, semid: i32) -> (i32, bool) {
        let Some(pos) = self.semas.iter().position(|s| s.id == semid) else {
            return (KE_UNKNOWN_SEMID, false);
        };
        let sema = self.semas.remove(pos);
        let mut woke = false;
        for w_tid in sema.waiters {
            let seq = self.next_ready_seq();
            if let Some(t) = self.find_thread_mut(w_tid) {
                t.wait_type = TSW_NONE;
                t.wait_id = 0;
                t.ctx.gpr[2] = KE_WAIT_DELETE as u32;
                if t.status == THS_WAIT {
                    t.status = THS_READY;
                    t.ready_seq = seq;
                    woke = true;
                } else if t.status == THS_WAITSUSPEND {
                    t.status = THS_SUSPEND;
                }
            }
        }
        (KE_OK, woke && self.active_irq.is_none())
    }

    fn thsemap_signal(&mut self, semid: i32, is_intr: bool) -> (i32, bool) {
        let Some(pos) = self.semas.iter().position(|s| s.id == semid) else {
            return (KE_UNKNOWN_SEMID, false);
        };
        let by_prio = (self.semas[pos].attr & SA_THPRI) != 0;
        let popped = if self.semas[pos].waiters.is_empty() {
            None
        } else if by_prio {
            let mut best_idx = 0usize;
            let mut best_prio = i32::MAX;
            for (idx, &wtid) in self.semas[pos].waiters.iter().enumerate() {
                let p = self.thread_prio(wtid);
                if p < best_prio {
                    best_prio = p;
                    best_idx = idx;
                }
            }
            self.semas[pos].waiters.remove(best_idx)
        } else {
            self.semas[pos].waiters.pop_front()
        };

        if let Some(w_tid) = popped {
            let seq = self.next_ready_seq();
            let mut became_ready = false;
            if let Some(t) = self.find_thread_mut(w_tid) {
                t.wait_type = TSW_NONE;
                t.wait_id = 0;
                t.ctx.gpr[2] = KE_OK as u32;
                if t.status == THS_WAIT {
                    t.status = THS_READY;
                    t.ready_seq = seq;
                    became_ready = true;
                } else if t.status == THS_WAITSUSPEND {
                    t.status = THS_SUSPEND;
                }
            }
            if became_ready {
                if is_intr || self.active_irq.is_some() {
                    if let Some(irq) = self.active_irq.as_mut() {
                        irq.pending_reschedule = true;
                    }
                    return (KE_OK, false);
                }
                return (KE_OK, true);
            }
            return (KE_OK, false);
        }

        let sema = &mut self.semas[pos];
        if sema.current >= sema.max {
            return (KE_SEMA_OVF, false);
        }
        sema.current += 1;
        (KE_OK, false)
    }

    fn thsemap_wait(&mut self, semid: i32) -> (i32, bool) {
        let Some(pos) = self.semas.iter().position(|s| s.id == semid) else {
            return (KE_UNKNOWN_SEMID, false);
        };
        if self.semas[pos].current > 0 {
            self.semas[pos].current -= 1;
            return (KE_OK, false);
        }
        let tid = self.current_tid;
        self.semas[pos].waiters.push_back(tid);
        if let Some(t) = self.find_thread_mut(tid) {
            t.status = THS_WAIT;
            t.wait_type = TSW_SEMA;
            t.wait_id = semid;
        }
        (KE_OK, true)
    }

    fn thsemap_poll(&mut self, semid: i32) -> i32 {
        let Some(sema) = self.semas.iter_mut().find(|s| s.id == semid) else {
            return KE_UNKNOWN_SEMID;
        };
        if sema.current > 0 {
            sema.current -= 1;
            KE_OK
        } else {
            KE_SEMA_ZERO
        }
    }

    fn thsemap_refer(&self, bus: &mut Bus, semid: i32, info_ptr: u32) -> i32 {
        let Some(sema) = self.semas.iter().find(|s| s.id == semid) else {
            return KE_UNKNOWN_SEMID;
        };
        if info_ptr != 0 {
            bus.iop_write32(info_ptr, sema.attr);
            bus.iop_write32(info_ptr.wrapping_add(4), sema.option);
            bus.iop_write32(info_ptr.wrapping_add(8), sema.initial as u32);
            bus.iop_write32(info_ptr.wrapping_add(12), sema.max as u32);
            bus.iop_write32(info_ptr.wrapping_add(16), sema.current as u32);
            bus.iop_write32(info_ptr.wrapping_add(20), sema.waiters.len() as u32);
        }
        KE_OK
    }

    // --- thevent ---

    fn match_event_bits(curr: u32, pat: u32, mode: u32) -> bool {
        if (mode & WEF_OR) != 0 {
            (curr & pat) != 0
        } else {
            (curr & pat) == pat
        }
    }

    fn thevent_create(&mut self, bus: &mut Bus, param_ptr: u32) -> i32 {
        if self.event_flags.len() >= MAX_IOP_LIVE_OBJECTS {
            return KE_NO_MEMORY;
        }
        let attr = bus.iop_read32(param_ptr);
        let option = bus.iop_read32(param_ptr.wrapping_add(4));
        let bits = bus.iop_read32(param_ptr.wrapping_add(8));
        let id = self.alloc_id();
        self.event_flags.push(IopEventFlag {
            id,
            attr,
            option,
            init_bits: bits,
            curr_bits: bits,
            waiters: Vec::new(),
        });
        id
    }

    fn thevent_delete(&mut self, efid: i32) -> (i32, bool) {
        let Some(pos) = self.event_flags.iter().position(|e| e.id == efid) else {
            return (KE_UNKNOWN_EVFID, false);
        };
        let ef = self.event_flags.remove(pos);
        let mut woke = false;
        for w in ef.waiters {
            let seq = self.next_ready_seq();
            if let Some(t) = self.find_thread_mut(w.tid) {
                t.wait_type = TSW_NONE;
                t.wait_id = 0;
                t.ctx.gpr[2] = KE_WAIT_DELETE as u32;
                if t.status == THS_WAIT {
                    t.status = THS_READY;
                    t.ready_seq = seq;
                    woke = true;
                } else if t.status == THS_WAITSUSPEND {
                    t.status = THS_SUSPEND;
                }
            }
        }
        (KE_OK, woke && self.active_irq.is_none())
    }

    fn thevent_set(&mut self, bus: &mut Bus, efid: i32, bits: u32, is_intr: bool) -> (i32, bool) {
        let Some(pos) = self.event_flags.iter().position(|e| e.id == efid) else {
            return (KE_UNKNOWN_EVFID, false);
        };
        self.event_flags[pos].curr_bits |= bits;

        let mut woken_tids = Vec::new();
        let mut i = 0usize;
        while i < self.event_flags[pos].waiters.len() {
            let curr = self.event_flags[pos].curr_bits;
            let w = self.event_flags[pos].waiters[i].clone();
            if Self::match_event_bits(curr, w.pattern, w.mode) {
                if w.resbits_ptr != 0 {
                    bus.iop_write32(w.resbits_ptr, curr);
                }
                if (w.mode & WEF_CLEAR) != 0 {
                    self.event_flags[pos].curr_bits = 0;
                }
                self.event_flags[pos].waiters.remove(i);
                woken_tids.push(w.tid);
            } else {
                i += 1;
            }
        }

        let mut became_ready = false;
        for w_tid in woken_tids {
            let seq = self.next_ready_seq();
            if let Some(t) = self.find_thread_mut(w_tid) {
                t.wait_type = TSW_NONE;
                t.wait_id = 0;
                t.ctx.gpr[2] = KE_OK as u32;
                if t.status == THS_WAIT {
                    t.status = THS_READY;
                    t.ready_seq = seq;
                    became_ready = true;
                } else if t.status == THS_WAITSUSPEND {
                    t.status = THS_SUSPEND;
                }
            }
        }
        if became_ready {
            if is_intr || self.active_irq.is_some() {
                if let Some(irq) = self.active_irq.as_mut() {
                    irq.pending_reschedule = true;
                }
                return (KE_OK, false);
            }
            return (KE_OK, true);
        }
        (KE_OK, false)
    }

    fn thevent_clear(&mut self, efid: i32, bits: u32) -> i32 {
        let Some(ef) = self.event_flags.iter_mut().find(|e| e.id == efid) else {
            return KE_UNKNOWN_EVFID;
        };
        ef.curr_bits &= bits;
        KE_OK
    }

    fn thevent_wait_or_poll(
        &mut self,
        bus: &mut Bus,
        efid: i32,
        pattern: u32,
        mode: u32,
        resbits_ptr: u32,
        blocking: bool,
    ) -> (i32, bool) {
        let Some(pos) = self.event_flags.iter().position(|e| e.id == efid) else {
            return (KE_UNKNOWN_EVFID, false);
        };
        if pattern == 0 {
            return (KE_EVF_ILPAT, false);
        }
        if (self.event_flags[pos].attr & EA_MULTI) == 0 && !self.event_flags[pos].waiters.is_empty()
        {
            return (KE_EVF_MULTI, false);
        }
        let curr = self.event_flags[pos].curr_bits;
        if Self::match_event_bits(curr, pattern, mode) {
            if resbits_ptr != 0 {
                bus.iop_write32(resbits_ptr, curr);
            }
            if (mode & WEF_CLEAR) != 0 {
                self.event_flags[pos].curr_bits = 0;
            }
            return (KE_OK, false);
        }
        if !blocking {
            return (KE_EVF_COND, false);
        }
        let tid = self.current_tid;
        self.event_flags[pos].waiters.push(EventFlagWaiter {
            tid,
            pattern,
            mode,
            resbits_ptr,
        });
        if let Some(t) = self.find_thread_mut(tid) {
            t.status = THS_WAIT;
            t.wait_type = TSW_EVENTFLAG;
            t.wait_id = efid;
        }
        (KE_OK, true)
    }

    fn thevent_refer(&self, bus: &mut Bus, efid: i32, info_ptr: u32) -> i32 {
        let Some(ef) = self.event_flags.iter().find(|e| e.id == efid) else {
            return KE_UNKNOWN_EVFID;
        };
        if info_ptr != 0 {
            bus.iop_write32(info_ptr, ef.attr);
            bus.iop_write32(info_ptr.wrapping_add(4), ef.option);
            bus.iop_write32(info_ptr.wrapping_add(8), ef.init_bits);
            bus.iop_write32(info_ptr.wrapping_add(12), ef.curr_bits);
            bus.iop_write32(info_ptr.wrapping_add(16), ef.waiters.len() as u32);
        }
        KE_OK
    }

    // --- thmsgbx ---

    fn sync_mbx_circular_links(bus: &mut Bus, messages: &[u32]) {
        let len = messages.len();
        for (i, &msg_ptr) in messages.iter().enumerate() {
            let next_ptr = messages[(i + 1) % len];
            bus.iop_write32(msg_ptr, next_ptr);
        }
    }

    fn thmsgbx_create(&mut self, bus: &mut Bus, param_ptr: u32) -> i32 {
        if self.mbxs.len() >= MAX_IOP_LIVE_OBJECTS {
            return KE_NO_MEMORY;
        }
        let attr = bus.iop_read32(param_ptr);
        let option = bus.iop_read32(param_ptr.wrapping_add(4));
        let id = self.alloc_id();
        self.mbxs.push(IopMbx {
            id,
            attr,
            option,
            messages: Vec::new(),
            waiters: Vec::new(),
        });
        id
    }

    fn thmsgbx_delete(&mut self, mbxid: i32) -> (i32, bool) {
        let Some(pos) = self.mbxs.iter().position(|m| m.id == mbxid) else {
            return (KE_UNKNOWN_MBXID, false);
        };
        let mbx = self.mbxs.remove(pos);
        let mut woke = false;
        for w in mbx.waiters {
            let seq = self.next_ready_seq();
            if let Some(t) = self.find_thread_mut(w.tid) {
                t.wait_type = TSW_NONE;
                t.wait_id = 0;
                t.ctx.gpr[2] = KE_WAIT_DELETE as u32;
                if t.status == THS_WAIT {
                    t.status = THS_READY;
                    t.ready_seq = seq;
                    woke = true;
                } else if t.status == THS_WAITSUSPEND {
                    t.status = THS_SUSPEND;
                }
            }
        }
        (KE_OK, woke && self.active_irq.is_none())
    }

    fn thmsgbx_send(
        &mut self,
        bus: &mut Bus,
        mbxid: i32,
        msg_ptr: u32,
        is_intr: bool,
    ) -> (i32, bool) {
        let Some(pos) = self.mbxs.iter().position(|m| m.id == mbxid) else {
            return (KE_UNKNOWN_MBXID, false);
        };

        if !self.mbxs[pos].waiters.is_empty() {
            let by_prio = (self.mbxs[pos].attr & MBA_THPRI) != 0;
            let pick_idx = if by_prio {
                let mut best_idx = 0usize;
                let mut best_prio = i32::MAX;
                for (idx, w) in self.mbxs[pos].waiters.iter().enumerate() {
                    let p = self.thread_prio(w.tid);
                    if p < best_prio {
                        best_prio = p;
                        best_idx = idx;
                    }
                }
                best_idx
            } else {
                0
            };
            let waiter = self.mbxs[pos].waiters.remove(pick_idx);
            if waiter.msgvar_ptr != 0 {
                bus.iop_write32(waiter.msgvar_ptr, msg_ptr);
            }
            let seq = self.next_ready_seq();
            let mut became_ready = false;
            if let Some(t) = self.find_thread_mut(waiter.tid) {
                t.wait_type = TSW_NONE;
                t.wait_id = 0;
                t.ctx.gpr[2] = KE_OK as u32;
                if t.status == THS_WAIT {
                    t.status = THS_READY;
                    t.ready_seq = seq;
                    became_ready = true;
                } else if t.status == THS_WAITSUSPEND {
                    t.status = THS_SUSPEND;
                }
            }
            if became_ready {
                if is_intr || self.active_irq.is_some() {
                    if let Some(irq) = self.active_irq.as_mut() {
                        irq.pending_reschedule = true;
                    }
                    return (KE_OK, false);
                }
                return (KE_OK, true);
            }
            return (KE_OK, false);
        }

        let by_msg_prio = (self.mbxs[pos].attr & MBA_MSPRI) != 0;
        if by_msg_prio {
            let new_prio = bus.iop_read8(msg_ptr.wrapping_add(4));
            let insert_idx = self.mbxs[pos]
                .messages
                .iter()
                .position(|&existing| bus.iop_read8(existing.wrapping_add(4)) > new_prio)
                .unwrap_or(self.mbxs[pos].messages.len());
            self.mbxs[pos].messages.insert(insert_idx, msg_ptr);
        } else {
            self.mbxs[pos].messages.push(msg_ptr);
        }
        Self::sync_mbx_circular_links(bus, &self.mbxs[pos].messages);
        (KE_OK, false)
    }

    fn thmsgbx_recv_or_poll(
        &mut self,
        bus: &mut Bus,
        msgvar_ptr: u32,
        mbxid: i32,
        blocking: bool,
    ) -> (i32, bool) {
        let Some(pos) = self.mbxs.iter().position(|m| m.id == mbxid) else {
            return (KE_UNKNOWN_MBXID, false);
        };
        if !self.mbxs[pos].messages.is_empty() {
            let msg_ptr = self.mbxs[pos].messages.remove(0);
            Self::sync_mbx_circular_links(bus, &self.mbxs[pos].messages);
            if msgvar_ptr != 0 {
                bus.iop_write32(msgvar_ptr, msg_ptr);
            }
            return (KE_OK, false);
        }
        if !blocking {
            return (KE_MBOX_NOMSG, false);
        }
        let tid = self.current_tid;
        self.mbxs[pos].waiters.push(MbxWaiter { tid, msgvar_ptr });
        if let Some(t) = self.find_thread_mut(tid) {
            t.status = THS_WAIT;
            t.wait_type = TSW_MBX;
            t.wait_id = mbxid;
        }
        (KE_OK, true)
    }

    fn thmsgbx_refer(&self, bus: &mut Bus, mbxid: i32, info_ptr: u32) -> i32 {
        let Some(mbx) = self.mbxs.iter().find(|m| m.id == mbxid) else {
            return KE_UNKNOWN_MBXID;
        };
        if info_ptr != 0 {
            bus.iop_write32(info_ptr, mbx.attr);
            bus.iop_write32(info_ptr.wrapping_add(4), mbx.option);
            bus.iop_write32(info_ptr.wrapping_add(8), mbx.waiters.len() as u32);
            bus.iop_write32(info_ptr.wrapping_add(12), mbx.messages.len() as u32);
            bus.iop_write32(
                info_ptr.wrapping_add(16),
                mbx.messages.first().copied().unwrap_or(0),
            );
        }
        KE_OK
    }

    // --- thvpool ---

    fn thvpool_create(&mut self, bus: &mut Bus, param_ptr: u32) -> i32 {
        let attr = bus.iop_read32(param_ptr);
        let option = bus.iop_read32(param_ptr.wrapping_add(4));
        let size = bus.iop_read32(param_ptr.wrapping_add(8)) as i32;

        if (attr & !VA_VALID_ATTR_MASK) != 0 {
            return KE_ILLEGAL_ATTR;
        }
        if self.vpls.len() >= MAX_IOP_LIVE_OBJECTS {
            return KE_NO_MEMORY;
        }

        // Hardware-verified (`kernel/iop/vpool/create.expected`):
        // Valid pools deduct a 40-byte header (`0x2000 -> 8152`, `0x1000 -> 4056`); failed/negative
        // backing allocations still create a VPL object with `size = -4, freeSize = -4`.
        let (usable_size, backing, free_segments) = if size >= 48 {
            if let Some(base) = self.heap.alloc(size as u32) {
                let usable = size - 40;
                (
                    usable,
                    Some((base, size as u32)),
                    vec![(base + 40, usable as u32)],
                )
            } else {
                (-4, None, Vec::new())
            }
        } else {
            (-4, None, Vec::new())
        };

        let id = self.alloc_id();
        self.vpls.push(IopVpl {
            id,
            attr,
            option,
            usable_size,
            backing,
            free_segments,
            allocations: Vec::new(),
            waiters: Vec::new(),
        });
        id
    }

    fn thvpool_delete(&mut self, vpl_id: i32) -> (i32, bool) {
        let Some(pos) = self.vpls.iter().position(|v| v.id == vpl_id) else {
            return (KE_UNKNOWN_VPLID, false);
        };
        let vpl = self.vpls.remove(pos);
        if let Some((base, raw_size)) = vpl.backing {
            self.heap.free(base, raw_size);
        }
        let mut woke = false;
        for w in vpl.waiters {
            let seq = self.next_ready_seq();
            if let Some(t) = self.find_thread_mut(w.tid) {
                t.wait_type = TSW_NONE;
                t.wait_id = 0;
                t.ctx.gpr[2] = KE_WAIT_DELETE as u32;
                if t.status == THS_WAIT {
                    t.status = THS_READY;
                    t.ready_seq = seq;
                    woke = true;
                } else if t.status == THS_WAITSUSPEND {
                    t.status = THS_SUSPEND;
                }
            }
        }
        (KE_OK, woke && self.active_irq.is_none())
    }

    fn thvpool_alloc(&mut self, vpl_id: i32, size: i32, blocking: bool) -> (i32, bool) {
        let Some(pos) = self.vpls.iter().position(|v| v.id == vpl_id) else {
            return (KE_UNKNOWN_VPLID, false);
        };
        match self.vpls[pos].try_alloc(size) {
            Ok(ptr) => (ptr as i32, false),
            Err(KE_NO_MEMORY) if blocking => {
                let tid = self.current_tid;
                self.vpls[pos].waiters.push(VplWaiter { tid, size });
                if let Some(t) = self.find_thread_mut(tid) {
                    t.status = THS_WAIT;
                    t.wait_type = TSW_VPL;
                    t.wait_id = vpl_id;
                }
                (KE_OK, true)
            }
            Err(err) => (err, false),
        }
    }

    fn thvpool_free(&mut self, vpl_id: i32, ptr: u32) -> (i32, bool) {
        let Some(pos) = self.vpls.iter().position(|v| v.id == vpl_id) else {
            return (KE_UNKNOWN_VPLID, false);
        };
        if let Err(err) = self.vpls[pos].free_block(ptr) {
            return (err, false);
        }

        let mut woken = Vec::new();
        let mut i = 0usize;
        while i < self.vpls[pos].waiters.len() {
            let req = self.vpls[pos].waiters[i].clone();
            if let Ok(new_ptr) = self.vpls[pos].try_alloc(req.size) {
                self.vpls[pos].waiters.remove(i);
                woken.push((req.tid, new_ptr));
            } else {
                i += 1;
            }
        }

        let mut became_ready = false;
        for (w_tid, new_ptr) in woken {
            let seq = self.next_ready_seq();
            if let Some(t) = self.find_thread_mut(w_tid) {
                t.wait_type = TSW_NONE;
                t.wait_id = 0;
                t.ctx.gpr[2] = new_ptr;
                if t.status == THS_WAIT {
                    t.status = THS_READY;
                    t.ready_seq = seq;
                    became_ready = true;
                } else if t.status == THS_WAITSUSPEND {
                    t.status = THS_SUSPEND;
                }
            }
        }
        (KE_OK, became_ready && self.active_irq.is_none())
    }

    fn thvpool_refer(&self, bus: &mut Bus, vpl_id: i32, info_ptr: u32) -> i32 {
        let Some(vpl) = self.vpls.iter().find(|v| v.id == vpl_id) else {
            return KE_UNKNOWN_VPLID;
        };
        if info_ptr != 0 {
            bus.iop_write32(info_ptr, vpl.attr);
            bus.iop_write32(info_ptr.wrapping_add(4), vpl.option);
            bus.iop_write32(info_ptr.wrapping_add(8), vpl.usable_size as u32);
            bus.iop_write32(info_ptr.wrapping_add(12), vpl.free_size() as u32);
            bus.iop_write32(info_ptr.wrapping_add(16), vpl.waiters.len() as u32);
        }
        KE_OK
    }
}

/// Walk backwards from `stub_pc` in 8-byte steps (`MAX_STUBS = 128`) looking for the 20-byte
/// `IOP_IMPORT_MAGIC` (`0x41E0_0000`) header.
fn find_enclosing_import_module(bus: &mut Bus, stub_pc: u32) -> Option<String> {
    let mut cursor = stub_pc;
    for _ in 0..128 {
        if cursor < 0x14 {
            return None;
        }
        let header_candidate = cursor - 0x14;
        if bus.iop_read32(header_candidate) == IOP_IMPORT_MAGIC
            && bus.iop_read32(header_candidate + 4) == 0
        {
            let mut name_bytes = [0u8; 8];
            for (i, slot) in name_bytes.iter_mut().enumerate() {
                *slot = bus.iop_read8(header_candidate + 12 + (i as u32));
            }
            let end = name_bytes
                .iter()
                .position(|&b| b == 0)
                .unwrap_or(name_bytes.len());
            if let Ok(s) = std::str::from_utf8(&name_bytes[..end]) {
                if !s.is_empty() && s.bytes().all(|b| b.is_ascii_graphic()) {
                    return Some(s.to_owned());
                }
            }
        }
        if cursor < 8 || bus.iop_read32(cursor - 8) != MIPS_JR_RA {
            return None;
        }
        cursor -= 8;
    }
    None
}

/// Read the `arg_index`-th 32-bit argument according to the MIPS O32 calling convention.
#[inline]
fn read_o32_arg(iop: &IopCpuState, bus: &mut Bus, arg_index: usize) -> u32 {
    if arg_index < 4 {
        iop.read_gpr((4 + arg_index) as u8)
    } else {
        let sp = iop.read_gpr(29);
        bus.iop_read32(sp.wrapping_add((arg_index as u32) * 4))
    }
}

/// Read a null-terminated byte string from IOP memory starting at `vaddr`.
fn read_iop_c_string(bus: &mut Bus, vaddr: u32, max_len: usize) -> Vec<u8> {
    let mut out = Vec::new();
    for i in 0..max_len {
        let b = bus.iop_read8(vaddr.wrapping_add(i as u32));
        if b == 0 {
            break;
        }
        out.push(b);
    }
    out
}

/// HLE implementation of IOP `stdio` export #4 (`printf`).
fn hle_iop_printf(iop: &IopCpuState, bus: &mut Bus) -> usize {
    let fmt_ptr = read_o32_arg(iop, bus, 0);
    let out = format_iop_printf(iop, bus, fmt_ptr, 1, None);
    let written = out.len();
    bus.stdout_buffer.extend_from_slice(&out);
    written
}

/// Shared C `printf`/`sprintf`/`vsprintf` formatter supporting flags, width, and `.precision`
/// (`ps2autotests` `kernel/iop/libc/sprintf.expected`).
fn format_iop_printf(
    iop: &IopCpuState,
    bus: &mut Bus,
    fmt_ptr: u32,
    first_o32_arg: usize,
    va_list_ptr: Option<u32>,
) -> Vec<u8> {
    let fmt_bytes = read_iop_c_string(bus, fmt_ptr, MAX_IOP_STR_LEN);
    let mut arg_idx = first_o32_arg;
    let mut va_cursor = va_list_ptr.unwrap_or(0);
    let mut next_arg = |bus: &mut Bus| -> u32 {
        if va_list_ptr.is_some() {
            let v = bus.iop_read32(va_cursor);
            va_cursor = va_cursor.wrapping_add(4);
            v
        } else {
            let v = read_o32_arg(iop, bus, arg_idx);
            arg_idx += 1;
            v
        }
    };

    let mut out = Vec::with_capacity(fmt_bytes.len() + 32);
    let mut i = 0usize;

    while i < fmt_bytes.len() {
        if fmt_bytes[i] != b'%' {
            out.push(fmt_bytes[i]);
            i += 1;
            continue;
        }
        i += 1;
        if i >= fmt_bytes.len() {
            break;
        }
        if fmt_bytes[i] == b'%' {
            out.push(b'%');
            i += 1;
            continue;
        }

        // Parse flags: '-', '+', ' ', '0', '#'
        let mut left_align = false;
        let mut plus_sign = false;
        let mut space_sign = false;
        let mut zero_pad = false;
        while i < fmt_bytes.len() {
            match fmt_bytes[i] {
                b'-' => left_align = true,
                b'+' => plus_sign = true,
                b' ' => space_sign = true,
                b'0' => zero_pad = true,
                b'#' => {}
                _ => break,
            }
            i += 1;
        }

        // Parse field width
        let mut width = 0usize;
        if i < fmt_bytes.len() && fmt_bytes[i] == b'*' {
            let w = next_arg(bus) as i32;
            if w < 0 {
                left_align = true;
                width = w.unsigned_abs() as usize;
            } else {
                width = w as usize;
            }
            i += 1;
        } else {
            while i < fmt_bytes.len() && fmt_bytes[i].is_ascii_digit() {
                width = width
                    .saturating_mul(10)
                    .saturating_add((fmt_bytes[i] - b'0') as usize);
                i += 1;
            }
        }

        // Parse optional precision (`.number` or `.*`)
        let mut precision: Option<usize> = None;
        if i < fmt_bytes.len() && fmt_bytes[i] == b'.' {
            i += 1;
            if i < fmt_bytes.len() && fmt_bytes[i] == b'*' {
                let p = next_arg(bus) as i32;
                if p >= 0 {
                    precision = Some(p as usize);
                }
                i += 1;
            } else {
                let mut p = 0usize;
                while i < fmt_bytes.len() && fmt_bytes[i].is_ascii_digit() {
                    p = p
                        .saturating_mul(10)
                        .saturating_add((fmt_bytes[i] - b'0') as usize);
                    i += 1;
                }
                precision = Some(p);
            }
        }

        // Skip optional length modifiers ('h', 'l')
        while i < fmt_bytes.len() && matches!(fmt_bytes[i], b'h' | b'l') {
            i += 1;
        }

        if i >= fmt_bytes.len() {
            break;
        }
        let spec = fmt_bytes[i];
        i += 1;

        match spec {
            b's' => {
                let s_ptr = next_arg(bus);
                let mut s_bytes = if s_ptr == 0 {
                    b"(null)".to_vec()
                } else {
                    read_iop_c_string(bus, s_ptr, MAX_IOP_STR_LEN)
                };
                if let Some(prec) = precision {
                    if s_bytes.len() > prec {
                        s_bytes.truncate(prec);
                    }
                }
                append_padded(&mut out, &s_bytes, width, left_align, b' ');
            }
            b'd' | b'i' => {
                let val = next_arg(bus) as i32;
                let sign_prefix: &[u8] = if val < 0 {
                    b"-"
                } else if plus_sign {
                    b"+"
                } else if space_sign {
                    b" "
                } else {
                    b""
                };
                let digits = val.unsigned_abs().to_string();
                format_number_with_sign(
                    &mut out,
                    sign_prefix,
                    digits.as_bytes(),
                    width,
                    precision,
                    left_align,
                    zero_pad && precision.is_none(),
                );
            }
            b'u' => {
                let val = next_arg(bus);
                let digits = val.to_string();
                format_number_with_sign(
                    &mut out,
                    b"",
                    digits.as_bytes(),
                    width,
                    precision,
                    left_align,
                    zero_pad && precision.is_none(),
                );
            }
            b'x' | b'p' => {
                let val = next_arg(bus);
                let digits = format!("{val:x}");
                format_number_with_sign(
                    &mut out,
                    b"",
                    digits.as_bytes(),
                    width,
                    precision,
                    left_align,
                    zero_pad && precision.is_none(),
                );
            }
            b'X' => {
                let val = next_arg(bus);
                let digits = format!("{val:X}");
                format_number_with_sign(
                    &mut out,
                    b"",
                    digits.as_bytes(),
                    width,
                    precision,
                    left_align,
                    zero_pad && precision.is_none(),
                );
            }
            b'c' => {
                let val = (next_arg(bus) & 0xFF) as u8;
                append_padded(&mut out, &[val], width, left_align, b' ');
            }
            other => {
                out.push(b'%');
                out.push(other);
            }
        }
    }

    out
}

fn append_padded(out: &mut Vec<u8>, content: &[u8], width: usize, left_align: bool, pad: u8) {
    let pad_len = width.saturating_sub(content.len());
    if !left_align {
        for _ in 0..pad_len {
            out.push(pad);
        }
    }
    out.extend_from_slice(content);
    if left_align {
        for _ in 0..pad_len {
            out.push(b' ');
        }
    }
}

fn format_number_with_sign(
    out: &mut Vec<u8>,
    sign: &[u8],
    digits: &[u8],
    width: usize,
    precision: Option<usize>,
    left_align: bool,
    zero_pad: bool,
) {
    let eff_digits = if precision == Some(0) && digits == b"0" {
        &[][..]
    } else {
        digits
    };
    let prec_zeros = precision.map_or(0, |p| p.saturating_sub(eff_digits.len()));
    let total_len = sign.len() + prec_zeros + eff_digits.len();
    let pad_len = width.saturating_sub(total_len);
    if !left_align && !zero_pad {
        for _ in 0..pad_len {
            out.push(b' ');
        }
    }
    out.extend_from_slice(sign);
    if !left_align && zero_pad {
        for _ in 0..pad_len {
            out.push(b'0');
        }
    }
    for _ in 0..prec_zeros {
        out.push(b'0');
    }
    out.extend_from_slice(eff_digits);
    if left_align {
        for _ in 0..pad_len {
            out.push(b' ');
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn iop_hle_vpl_and_strtok_and_intrman_invariants() {
        let mut bus = Bus::new();
        let mut hle = IopHleState::new();

        // VPL: valid 0x1000 pool reports usable = 4056; alloc(128) -> 3920; alloc(-1) -> 4048 after free.
        bus.iop_write32(0x2000, 0); // VA_THFIFO
        bus.iop_write32(0x2004, 0x1234);
        bus.iop_write32(0x2008, 0x1000);
        let vpl_id = hle.thvpool_create(&mut bus, 0x2000);
        assert!(vpl_id > 0);
        assert_eq!(hle.thvpool_refer(&mut bus, vpl_id, 0x2100), KE_OK);
        assert_eq!(bus.iop_read32(0x2108) as i32, 4056);
        assert_eq!(bus.iop_read32(0x210C) as i32, 4056);

        let (ptr1, _) = hle.thvpool_alloc(vpl_id, 128, false);
        assert!(ptr1 > 0);
        assert_eq!(hle.thvpool_refer(&mut bus, vpl_id, 0x2100), KE_OK);
        assert_eq!(bus.iop_read32(0x210C) as i32, 3920);
        assert_eq!(hle.thvpool_free(vpl_id, ptr1 as u32), (KE_OK, false));
        assert_eq!(hle.thvpool_alloc(vpl_id, 4096, false).0, KE_ILLEGAL_MEMSIZE);
        assert_eq!(hle.thvpool_alloc(vpl_id, -8, false).0, KE_NO_MEMORY);
        let (ptr2, _) = hle.thvpool_alloc(vpl_id, -1, false);
        assert!(ptr2 > 0);
        assert_eq!(hle.thvpool_refer(&mut bus, vpl_id, 0x2100), KE_OK);
        assert_eq!(bus.iop_read32(0x210C) as i32, 4048);

        // intrman: NULL handler leaves slot unoccupied; duplicate non-NULL returns KE_FOUND_HANDLER (-104).
        assert_eq!(hle.intrman_register(0, 0, 0), KE_OK);
        assert_eq!(hle.intrman_release(0), KE_NOTFOUND_HANDLER);
        assert_eq!(hle.intrman_register(0, 0x1000, 0xAAAA), KE_OK);
        assert_eq!(hle.intrman_register(0, 0x2000, 0xBBBB), KE_FOUND_HANDLER);
        assert_eq!(hle.intrman_release(0), KE_OK);
        assert_eq!(hle.intrman_register(-1, 0x1000, 0), KE_ILLEGAL_INTRCODE);

        // strtok(s, NULL) returns full string and clears saved pointer.
        for (i, &b) in b"a,b\0".iter().enumerate() {
            bus.iop_write8(0x3000 + i as u32, b);
        }
        assert_eq!(hle.hle_strtok(&mut bus, 0x3000, 0), 0x3000);
        assert_eq!(hle.hle_strtok(&mut bus, 0, 0), 0);
    }
}

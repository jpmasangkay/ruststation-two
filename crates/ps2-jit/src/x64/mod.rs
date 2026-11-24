//! x86-64 JIT In-Trampoline Hot Block Dispatcher and Code Generation Entrypoint.

pub mod cop1;
pub mod emit;
pub mod mmi;
pub mod regalloc;

use std::io;
use std::mem::offset_of;

use dynasmrt::cache_control::prepare_for_execution;
use dynasmrt::mmap::{ExecutableBuffer, MutableBuffer};
use dynasmrt::x64::X64Relocation;
use dynasmrt::{dynasm, DynasmApi, DynasmLabelApi, VecAssembler};
use ps2_core::bus::Bus;
use ps2_core::ee::EeCpuState;

use crate::cache::{L1BlockEntry, L1_CACHE_MASK};
use crate::JitFpuMode;

const OFF_PC: i32 = offset_of!(EeCpuState, pc) as i32;
const OFF_CYCLE_COUNTDOWN: i32 = offset_of!(EeCpuState, cycle_countdown) as i32;
const OFF_IN_DELAY_SLOT: i32 = offset_of!(EeCpuState, in_delay_slot) as i32;

/// PS2 guest `MXCSR` for [`JitFpuMode::FastHostClamp`]:
/// `FTZ (bit 15)` | `RC = RTZ (bits 14:13)` | `all 6 SIMD exceptions masked (bits 12:7)` | `DAZ (bit 6)`.
pub const GUEST_MXCSR_FAST_FPU: u32 = 0xFFC0;

/// ABI signature of the shared [`JitTrampoline`] hot L1 dispatch loop.
///
/// Executes consecutive L1-cached (and directly linked / inline-`JR`-dispatched) basic blocks
/// without leaving native assembly or saving/restoring callee-saved registers between blocks.
///
/// Stack frame layout inside every called/tail-jumped compiled block (`rsp % 16 == 8`):
/// - `[rsp + 0]`  = return address into [`JitTrampoline`]
/// - `[rsp + 8]`  = `l1_table: *const L1BlockEntry` (read by inline `JR`/`JALR` L1 lookup)
/// - `[rsp + 16]` = `executed_blocks: u64`
/// - `[rsp + 24]` = `saved_host_mxcsr: u32` (used by `FastHostClamp` helper calls & exit restore)
/// - `[rsp + 28]` = `guest_mxcsr: u32` (`0xFFC0`, reloaded after helper calls in `FastHostClamp`)
pub type JitDispatchFn = unsafe extern "C" fn(
    cpu: *mut EeCpuState,
    bus: *mut Bus,
    fastmem_base: *mut u8,
    code_page_bitmap: *const u64,
    l1_table: *const L1BlockEntry,
) -> u64;

/// Owns the tiny W^X executable buffer holding both `Exact` and `FastHostClamp` trampoline entries.
///
/// Kept separate from [`crate::cache::CodeCache`] slabs so cache resets never destroy the trampoline.
pub struct JitTrampoline {
    buf: ExecutableBuffer,
    fast_fpu_offset: usize,
}

impl JitTrampoline {
    fn emit_variant(ops: &mut VecAssembler<X64Relocation>, manage_mxcsr: bool) {
        let l1_mask = L1_CACHE_MASK as i32;
        let guest_mxcsr = GUEST_MXCSR_FAST_FPU as i32;
        let loop_head = ops.new_dynamic_label();
        let done = ops.new_dynamic_label();

        // Windows x64 ABI:
        //   arg0 = rcx (cpu), arg1 = rdx (bus), arg2 = r8 (fastmem_base),
        //   arg3 = r9 (code_page_bitmap), arg4 = [rsp + 40] (l1_table)
        //   8 pushes (64 B) -> rsp % 16 == 8; `sub rsp, 40` -> rsp % 16 == 0.
        #[cfg(windows)]
        {
            dynasm!(ops
                ; .arch x64
                ; mov r10, QWORD [rsp + 40]
                ; push rbp
                ; push rbx
                ; push rdi
                ; push rsi
                ; push r12
                ; push r13
                ; push r14
                ; push r15
                ; sub rsp, 40
                ; mov QWORD [rsp + 0], r10
                ; mov QWORD [rsp + 8], 0
                ; mov QWORD [rsp + 24], 0
                ; mov rbp, rcx
                ; mov r12, rdx
                ; mov r13, r8
                ; mov r14, r9
            );
        }

        // System V AMD64 ABI (Linux / macOS x64):
        //   arg0 = rdi (cpu), arg1 = rsi (bus), arg2 = rdx (fastmem_base),
        //   arg3 = rcx (code_page_bitmap), arg4 = r8 (l1_table)
        //   6 pushes (48 B) -> rsp % 16 == 8; `sub rsp, 40` -> rsp % 16 == 0.
        #[cfg(not(windows))]
        {
            dynasm!(ops
                ; .arch x64
                ; push rbp
                ; push rbx
                ; push r12
                ; push r13
                ; push r14
                ; push r15
                ; sub rsp, 40
                ; mov QWORD [rsp + 0], r8
                ; mov QWORD [rsp + 8], 0
                ; mov QWORD [rsp + 24], 0
                ; mov rbp, rdi
                ; mov r12, rsi
                ; mov r13, rdx
                ; mov r14, rcx
            );
        }

        if manage_mxcsr {
            dynasm!(ops
                ; .arch x64
                ; stmxcsr DWORD [rsp + 16]
                ; mov DWORD [rsp + 20], guest_mxcsr
                ; ldmxcsr DWORD [rsp + 20]
            );
        }

        dynasm!(ops
            ; .arch x64
            ; =>loop_head
            ; mov eax, DWORD [rbp + OFF_CYCLE_COUNTDOWN]
            ; test eax, eax
            ; jle =>done
            ; cmp BYTE [rbp + OFF_IN_DELAY_SLOT], 0
            ; jne =>done
            ; mov edx, DWORD [rbp + OFF_PC]
            ; test dl, 3
            ; jnz =>done
            ; mov ecx, edx
            ; shr ecx, 2
            ; and ecx, l1_mask
            ; shl ecx, 4
            ; mov r8, QWORD [rsp + 0]
            ; cmp DWORD [r8 + rcx], edx
            ; jne =>done
            ; mov rax, QWORD [r8 + rcx + 8]
            ; inc QWORD [rsp + 8]
            ; call rax
            ; test eax, eax
            ; jz =>loop_head
            ; cmp eax, 2
            ; jb =>done
            ; mov ecx, 0x8000_0000u32 as i32
            ; mov edx, 0x4000_0000
            ; cmp eax, 3
            ; cmove ecx, edx
            ; mov eax, r15d
            ; shl rax, 32
            ; or rax, rcx
            ; mov QWORD [rsp + 24], rax
            ; =>done
        );

        if manage_mxcsr {
            dynasm!(ops
                ; .arch x64
                ; ldmxcsr DWORD [rsp + 16]
            );
        }

        #[cfg(windows)]
        dynasm!(ops
            ; .arch x64
            ; mov rax, QWORD [rsp + 8]
            ; and eax, 0x3FFF_FFFF
            ; or rax, QWORD [rsp + 24]
            ; add rsp, 40
            ; pop r15
            ; pop r14
            ; pop r13
            ; pop r12
            ; pop rsi
            ; pop rdi
            ; pop rbx
            ; pop rbp
            ; ret
        );

        #[cfg(not(windows))]
        dynasm!(ops
            ; .arch x64
            ; mov rax, QWORD [rsp + 8]
            ; and eax, 0x3FFF_FFFF
            ; or rax, QWORD [rsp + 24]
            ; add rsp, 40
            ; pop r15
            ; pop r14
            ; pop r13
            ; pop r12
            ; pop rbx
            ; pop rbp
            ; ret
        );
    }

    /// Emit and lock both cross-platform Win64 / SysV AMD64 trampoline variants (`Exact` and
    /// `FastHostClamp` with `MXCSR` save/restore).
    pub fn try_new() -> io::Result<Self> {
        let mut ops = VecAssembler::<X64Relocation>::new(0);
        Self::emit_variant(&mut ops, false);
        while (ops.offset().0 & 15) != 0 {
            dynasm!(ops ; .arch x64 ; nop);
        }
        let fast_fpu_offset = ops.offset().0;
        Self::emit_variant(&mut ops, true);

        ops.commit()
            .map_err(|err| io::Error::other(format!("trampoline commit failed: {err}")))?;
        let code = ops
            .finalize()
            .map_err(|err| io::Error::other(format!("trampoline assemble failed: {err}")))?;
        let mut writable = MutableBuffer::new(4096)?;
        writable.set_len(code.len());
        writable.copy_from_slice(&code);
        let buf = writable.make_exec()?;
        prepare_for_execution(&buf);
        Ok(Self {
            buf,
            fast_fpu_offset,
        })
    }

    /// Execute consecutive L1-cached (and directly linked) x86-64 basic blocks until an exit
    /// condition or L1 miss occurs. Returns the number of trampoline dispatches executed.
    ///
    /// # Safety
    /// - All non-empty entries in `l1_table` and all patched direct links must point to live
    ///   compiled blocks owned by the active [`crate::cache::CodeCache`].
    /// - `cpu` and `bus` must be uniquely borrowed for the duration of the call.
    /// - If `fastmem_base` is non-null, a [`ps2_common::FastmemSlotGuard`] covering the active
    ///   code cache's sorted fault table must be live on the current thread.
    #[inline(always)]
    pub unsafe fn run_l1_loop(
        &self,
        cpu: &mut EeCpuState,
        bus: &mut Bus,
        fastmem_base: *mut u8,
        code_page_bitmap: *const u64,
        l1_table: *const L1BlockEntry,
        fpu_mode: JitFpuMode,
    ) -> u64 {
        let entry = match fpu_mode {
            JitFpuMode::Exact => self.buf.as_ptr(),
            JitFpuMode::FastHostClamp => self.buf.as_ptr().wrapping_add(self.fast_fpu_offset),
        };
        // SAFETY: `entry` points to the chosen trampoline variant inside `self.buf`, matching
        // `JitDispatchFn` and remaining immutable and executable for `&self`.
        let func: JitDispatchFn = unsafe { std::mem::transmute(entry) };
        // SAFETY: Preconditions documented on `run_l1_loop`.
        unsafe {
            func(
                cpu as *mut EeCpuState,
                bus as *mut Bus,
                fastmem_base,
                code_page_bitmap,
                l1_table,
            )
        }
    }
}

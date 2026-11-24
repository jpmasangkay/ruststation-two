//! x86-64 JIT In-Trampoline Hot Block Dispatcher and Code Generation Entrypoint.

pub mod emit;

use std::io;
use std::mem::offset_of;

use dynasmrt::cache_control::prepare_for_execution;
use dynasmrt::mmap::{ExecutableBuffer, MutableBuffer};
use dynasmrt::x64::X64Relocation;
use dynasmrt::{dynasm, DynasmApi, DynasmLabelApi, VecAssembler};
use ps2_core::bus::Bus;
use ps2_core::ee::EeCpuState;

use crate::cache::{L1BlockEntry, L1_CACHE_MASK};

const OFF_PC: i32 = offset_of!(EeCpuState, pc) as i32;
const OFF_CYCLE_COUNTDOWN: i32 = offset_of!(EeCpuState, cycle_countdown) as i32;
const OFF_IN_DELAY_SLOT: i32 = offset_of!(EeCpuState, in_delay_slot) as i32;

/// ABI signature of the shared [`JitTrampoline`] hot L1 dispatch loop.
///
/// Executes consecutive L1-cached basic blocks without leaving native assembly or saving/restoring
/// callee-saved registers between blocks, returning the number of compiled blocks executed whenever
/// `cycle_countdown <= 0`, `in_delay_slot != 0`, an L1 miss/budget boundary occurs, or a block
/// returns `eax != 0` (MMIO, SMC hit, fallback break, `COP0`/`COP2`/`CACHE`, or exception).
pub type JitDispatchFn = unsafe extern "C" fn(
    cpu: *mut EeCpuState,
    bus: *mut Bus,
    fastmem_base: *mut u8,
    code_page_bitmap: *const u64,
    l1_table: *const L1BlockEntry,
) -> u64;

/// Owns the tiny W^X executable buffer holding the single shared `run_l1_loop` trampoline.
///
/// Kept separate from [`crate::cache::CodeCache`] slabs so cache resets never destroy the trampoline.
pub struct JitTrampoline {
    buf: ExecutableBuffer,
}

impl JitTrampoline {
    /// Emit and lock the cross-platform Win64 / SysV AMD64 hot L1 block dispatcher trampoline.
    pub fn try_new() -> io::Result<Self> {
        let mut ops = VecAssembler::<X64Relocation>::new(0);
        let l1_mask = L1_CACHE_MASK as i32;

        // Windows x64 ABI:
        //   arg0 = rcx (cpu), arg1 = rdx (bus), arg2 = r8 (fastmem_base),
        //   arg3 = r9 (code_page_bitmap), arg4 = [rsp + 40] (l1_table)
        //   Callee-saved GPRs: rbp, rbx, rdi, rsi, r12..r15 (8 pushes -> rsp % 16 == 8)
        //   `sub rsp, 24` -> rsp % 16 == 0:
        //     [rsp + 0] = l1_table pointer
        //     [rsp + 8] = executed block count
        #[cfg(windows)]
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
            ; sub rsp, 24
            ; mov QWORD [rsp + 0], r10
            ; mov QWORD [rsp + 8], 0
            ; mov rbp, rcx
            ; mov r12, rdx
            ; mov r13, r8
            ; mov r14, r9
            ; loop_head:
            ; mov eax, DWORD [rbp + OFF_CYCLE_COUNTDOWN]
            ; test eax, eax
            ; jle >done
            ; cmp BYTE [rbp + OFF_IN_DELAY_SLOT], 0
            ; jne >done
            ; mov edx, DWORD [rbp + OFF_PC]
            ; mov ecx, edx
            ; shr ecx, 2
            ; and ecx, l1_mask
            ; shl ecx, 4
            ; mov r8, QWORD [rsp + 0]
            ; cmp DWORD [r8 + rcx], edx
            ; jne >done
            ; movzx r9d, WORD [r8 + rcx + 4]
            ; cmp eax, r9d
            ; jl >done
            ; mov rax, QWORD [r8 + rcx + 8]
            ; inc QWORD [rsp + 8]
            ; call rax
            ; test eax, eax
            ; jz <loop_head
            ; done:
            ; mov rax, QWORD [rsp + 8]
            ; add rsp, 24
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

        // System V AMD64 ABI (Linux / macOS x64):
        //   arg0 = rdi (cpu), arg1 = rsi (bus), arg2 = rdx (fastmem_base),
        //   arg3 = rcx (code_page_bitmap), arg4 = r8 (l1_table)
        //   Callee-saved GPRs: rbp, rbx, r12..r15 (6 pushes -> rsp % 16 == 8)
        //   `sub rsp, 24` -> rsp % 16 == 0:
        //     [rsp + 0] = l1_table pointer
        //     [rsp + 8] = executed block count
        #[cfg(not(windows))]
        dynasm!(ops
            ; .arch x64
            ; push rbp
            ; push rbx
            ; push r12
            ; push r13
            ; push r14
            ; push r15
            ; sub rsp, 24
            ; mov QWORD [rsp + 0], r8
            ; mov QWORD [rsp + 8], 0
            ; mov rbp, rdi
            ; mov r12, rsi
            ; mov r13, rdx
            ; mov r14, rcx
            ; loop_head:
            ; mov eax, DWORD [rbp + OFF_CYCLE_COUNTDOWN]
            ; test eax, eax
            ; jle >done
            ; cmp BYTE [rbp + OFF_IN_DELAY_SLOT], 0
            ; jne >done
            ; mov edx, DWORD [rbp + OFF_PC]
            ; mov ecx, edx
            ; shr ecx, 2
            ; and ecx, l1_mask
            ; shl ecx, 4
            ; mov r8, QWORD [rsp + 0]
            ; cmp DWORD [r8 + rcx], edx
            ; jne >done
            ; movzx r9d, WORD [r8 + rcx + 4]
            ; cmp eax, r9d
            ; jl >done
            ; mov rax, QWORD [r8 + rcx + 8]
            ; inc QWORD [rsp + 8]
            ; call rax
            ; test eax, eax
            ; jz <loop_head
            ; done:
            ; mov rax, QWORD [rsp + 8]
            ; add rsp, 24
            ; pop r15
            ; pop r14
            ; pop r13
            ; pop r12
            ; pop rbx
            ; pop rbp
            ; ret
        );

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
        Ok(Self { buf })
    }

    /// Execute consecutive L1-cached x86-64 basic blocks until an exit condition or L1 miss occurs.
    /// Returns the number of compiled blocks executed.
    ///
    /// # Safety
    /// - All non-empty entries in `l1_table` must point to live compiled blocks owned by the
    ///   active [`crate::cache::CodeCache`].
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
    ) -> u64 {
        // SAFETY: `self.buf` contains executable code matching `JitDispatchFn` and stays alive
        // for `&self`.
        let func: JitDispatchFn = unsafe { std::mem::transmute(self.buf.as_ptr()) };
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

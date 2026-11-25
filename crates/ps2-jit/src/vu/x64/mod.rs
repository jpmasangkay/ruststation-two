//! x86-64 `VU0`/`VU1` Micro-JIT Trampoline (`Win64` & `SysV AMD64` ABI).

pub mod emit;

use std::io;
use std::mem::offset_of;

use dynasmrt::cache_control::prepare_for_execution;
use dynasmrt::mmap::{ExecutableBuffer, MutableBuffer};
use dynasmrt::x64::X64Relocation;
use dynasmrt::{dynasm, DynasmApi, VecAssembler};
use ps2_core::vu::VuState;

use crate::x64::GUEST_MXCSR_FAST_FPU;
use crate::JitFpuMode;

/// Input/output context passed between [`VuTrampoline::run`] and compiled VU microprograms.
#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct VuRunCtx {
    pub data_mem_ptr: *mut u8,
    pub data_qwc_mask: u32,
    pub initial_cycles: u32,
    pub vif_top: u16,
    pub vif_itop: u16,
    pub is_vu1: u8,
    pub m_bit_hit: u8,
    pub has_xgkick: u8,
    pub _pad: u8,
    pub xgkick_addr: u16,
    pub _pad2: u16,
    /// Remaining cycles returned from compiled VU code (`cycles_consumed = initial - remaining`).
    pub remaining_cycles: i32,
}

const OFF_CTX_DATA_PTR: i32 = offset_of!(VuRunCtx, data_mem_ptr) as i32;
const OFF_CTX_DATA_MASK: i32 = offset_of!(VuRunCtx, data_qwc_mask) as i32;
const OFF_CTX_INIT_CYCLES: i32 = offset_of!(VuRunCtx, initial_cycles) as i32;
const OFF_CTX_REM_CYCLES: i32 = offset_of!(VuRunCtx, remaining_cycles) as i32;

/// Signature of the shared VU trampoline (`Win64` & `SysV AMD64`).
///
/// Register contract inside compiled VU microprograms:
/// - `rbp`: `*mut VuState` (`#[repr(C, align(64))]`, `vf[0..32]` at `0x000..0x200`)
/// - `r12`: `data_mem_ptr: *mut u8` (`4 KiB` VU0 / `16 KiB` VU1 data memory)
/// - `r13d`: `data_qwc_mask: u32` (`0x0FF0` for `VU0`, `0x3FF0` for `VU1` byte mask)
/// - `r14d`: `cycles_remaining: i32`
/// - `r15`: `*mut VuRunCtx`
/// - `rbx`: callee-saved scratch (e.g., saved `I` or `MAC` result across calls)
/// - `xmm0..xmm5`: volatile 128-bit SIMD scratch (never touches Win64 callee-saved `xmm6..xmm15`)
/// - Stack frame inside compiled VU code (`rsp % 16 == 8` after `call entry_ptr`):
///   - `[rsp + 8..40]`: 32-byte aligned pre-LIW `[vs, vt]` scratch buffer (`16`-byte aligned!)
///   - `[rsp + 40]`: `saved_host_mxcsr: u32` (`FastHostClamp` only)
///   - `[rsp + 44]`: `guest_mxcsr: u32` (`0xFFC0`, `FastHostClamp` only)
pub type VuTrampolineFn =
    unsafe extern "C" fn(vu: *mut VuState, ctx: *mut VuRunCtx, entry_ptr: *const u8);

/// Owns the tiny W^X executable buffer holding both `Exact` and `FastHostClamp` VU trampolines.
pub struct VuTrampoline {
    buf: ExecutableBuffer,
    fast_fpu_offset: usize,
}

impl VuTrampoline {
    fn emit_variant(ops: &mut VecAssembler<X64Relocation>, manage_mxcsr: bool) {
        let guest_mxcsr = GUEST_MXCSR_FAST_FPU as i32;

        // Windows x64: rcx = vu, rdx = ctx, r8 = entry_ptr.
        // 8 pushes (64 B) -> rsp % 16 == 8; `sub rsp, 56` -> rsp % 16 == 0.
        // Stack slots in trampoline frame (`rsp % 16 == 0`):
        //   [rsp + 0..32]  = 32-byte pre-LIW [vs, vt] save area (16-byte aligned!)
        //   [rsp + 32]     = saved_host_mxcsr
        //   [rsp + 36]     = guest_mxcsr
        //   (inside `call r8`, offsets shift by +8!)
        #[cfg(windows)]
        dynasm!(ops
            ; .arch x64
            ; push rbp
            ; push rbx
            ; push rdi
            ; push rsi
            ; push r12
            ; push r13
            ; push r14
            ; push r15
            ; sub rsp, 56
            ; mov rbp, rcx
            ; mov r15, rdx
            ; mov rax, r8
            ; mov r12, QWORD [r15 + OFF_CTX_DATA_PTR]
            ; mov r13d, DWORD [r15 + OFF_CTX_DATA_MASK]
            ; mov r14d, DWORD [r15 + OFF_CTX_INIT_CYCLES]
        );

        // System V AMD64: rdi = vu, rsi = ctx, rdx = entry_ptr.
        // 6 pushes (48 B) -> rsp % 16 == 8; `sub rsp, 56` -> rsp % 16 == 0.
        #[cfg(not(windows))]
        dynasm!(ops
            ; .arch x64
            ; push rbp
            ; push rbx
            ; push r12
            ; push r13
            ; push r14
            ; push r15
            ; sub rsp, 56
            ; mov rbp, rdi
            ; mov r15, rsi
            ; mov rax, rdx
            ; mov r12, QWORD [r15 + OFF_CTX_DATA_PTR]
            ; mov r13d, DWORD [r15 + OFF_CTX_DATA_MASK]
            ; mov r14d, DWORD [r15 + OFF_CTX_INIT_CYCLES]
        );

        if manage_mxcsr {
            dynasm!(ops
                ; .arch x64
                ; stmxcsr DWORD [rsp + 32]
                ; mov DWORD [rsp + 36], guest_mxcsr
                ; ldmxcsr DWORD [rsp + 36]
            );
        }

        dynasm!(ops
            ; .arch x64
            ; call rax
            ; mov DWORD [r15 + OFF_CTX_REM_CYCLES], r14d
        );

        if manage_mxcsr {
            dynasm!(ops
                ; .arch x64
                ; ldmxcsr DWORD [rsp + 32]
            );
        }

        #[cfg(windows)]
        dynasm!(ops
            ; .arch x64
            ; add rsp, 56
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
            ; add rsp, 56
            ; pop r15
            ; pop r14
            ; pop r13
            ; pop r12
            ; pop rbx
            ; pop rbp
            ; ret
        );
    }

    pub fn try_new() -> io::Result<Self> {
        let mut ops = VecAssembler::<X64Relocation>::new(0);
        Self::emit_variant(&mut ops, false);
        while (ops.offset().0 & 15) != 0 {
            dynasm!(ops ; .arch x64 ; nop);
        }
        let fast_fpu_offset = ops.offset().0;
        Self::emit_variant(&mut ops, true);

        ops.commit()
            .map_err(|err| io::Error::other(format!("VU trampoline commit failed: {err}")))?;
        let code = ops
            .finalize()
            .map_err(|err| io::Error::other(format!("VU trampoline assemble failed: {err}")))?;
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

    /// Invoke compiled VU microprogram code starting at `entry_ptr`.
    ///
    /// # Safety
    /// - `entry_ptr` must point to a live compiled PC entry inside a W^X slab owned by `VuCodeCache`.
    /// - `vu` and `ctx.data_mem_ptr` must be uniquely borrowed for the duration of the call.
    #[inline(always)]
    pub unsafe fn run(
        &self,
        vu: &mut VuState,
        ctx: &mut VuRunCtx,
        entry_ptr: *const u8,
        fpu_mode: JitFpuMode,
    ) {
        let entry = match fpu_mode {
            JitFpuMode::Exact => self.buf.as_ptr(),
            JitFpuMode::FastHostClamp => self.buf.as_ptr().wrapping_add(self.fast_fpu_offset),
        };
        // SAFETY: `entry` points to immutable executable trampoline code matching `VuTrampolineFn`.
        let func: VuTrampolineFn = unsafe { std::mem::transmute(entry) };
        // SAFETY: Preconditions documented on `run`.
        unsafe { func(vu as *mut VuState, ctx as *mut VuRunCtx, entry_ptr) }
    }
}

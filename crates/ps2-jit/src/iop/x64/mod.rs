//! x86-64 IOP Hot Block Dispatcher Trampoline (`Win64` & `SysV AMD64` ABI).

pub mod emit;

use std::io;
use std::mem::offset_of;

use dynasmrt::cache_control::prepare_for_execution;
use dynasmrt::mmap::{ExecutableBuffer, MutableBuffer};
use dynasmrt::x64::X64Relocation;
use dynasmrt::{dynasm, DynasmApi, DynasmLabelApi, VecAssembler};
use ps2_core::bus::Bus;
use ps2_core::iop::{IopCop0, IopCpuState};

use crate::cache::L1BlockEntry;
use crate::iop::cache::IOP_L1_MASK;

const OFF_PC: i32 = offset_of!(IopCpuState, pc) as i32;
const OFF_CYCLE_COUNTDOWN: i32 = offset_of!(IopCpuState, cycle_countdown) as i32;
const OFF_PENDING_LOAD_REG: i32 = offset_of!(IopCpuState, pending_load_reg) as i32;
const OFF_IN_DELAY_SLOT: i32 = offset_of!(IopCpuState, in_delay_slot) as i32;
const OFF_BATCH_BREAK: i32 = offset_of!(IopCpuState, batch_break) as i32;
const OFF_COP0_STATUS: i32 =
    offset_of!(IopCpuState, cop0) as i32 + offset_of!(IopCop0, status) as i32;

const _: () = {
    assert!(OFF_PC < 128);
    assert!(OFF_CYCLE_COUNTDOWN < 128);
    assert!(OFF_PENDING_LOAD_REG < 128);
    assert!(OFF_IN_DELAY_SLOT < 128);
    assert!(OFF_BATCH_BREAK < 128);
    assert!(OFF_COP0_STATUS < 128);
};

/// Stack-passed dispatch context for [`IopTrampoline::run_l1_loop`].
#[repr(C)]
pub struct IopDispatchArgs {
    pub iop_ram_ptr: *mut u8,
    pub bios_rom_ptr: *const u8,
    pub smc_bitmap_ptr: *const u64,
    pub l1_table_ptr: *const L1BlockEntry,
}

const OFF_ARG_IOP_RAM: i32 = offset_of!(IopDispatchArgs, iop_ram_ptr) as i32;
const OFF_ARG_BIOS_ROM: i32 = offset_of!(IopDispatchArgs, bios_rom_ptr) as i32;
const OFF_ARG_SMC_BITMAP: i32 = offset_of!(IopDispatchArgs, smc_bitmap_ptr) as i32;
const OFF_ARG_L1_TABLE: i32 = offset_of!(IopDispatchArgs, l1_table_ptr) as i32;

/// ABI signature of the shared [`IopTrampoline`] hot L1 dispatch loop.
///
/// Stack frame layout inside every called/tail-jumped compiled IOP block (`rsp % 16 == 8`):
/// - `[rsp + 0]`  = return address into [`IopTrampoline`]
/// - `[rsp + 8]`  = `l1_table: *const L1BlockEntry` (read by inline `JR`/`JALR` L1 lookup)
/// - `[rsp + 16]` = `executed_blocks: u64`
/// - `[rsp + 24]` = `bios_rom_ptr: *const u8` (4 MiB BIOS ROM read fast path)
/// - `[rsp + 32]` = `exit_payload: u64` (link/SMC metadata)
pub type IopDispatchFn =
    unsafe extern "C" fn(cpu: *mut IopCpuState, bus: *mut Bus, args: *const IopDispatchArgs) -> u64;

/// Owns the tiny W^X executable buffer holding the IOP hot L1 dispatcher trampoline.
pub struct IopTrampoline {
    buf: ExecutableBuffer,
}

impl IopTrampoline {
    /// Emit and lock the cross-platform Win64 / SysV AMD64 IOP dispatcher trampoline.
    pub fn try_new() -> io::Result<Self> {
        let mut ops = VecAssembler::<X64Relocation>::new(0);
        let l1_mask = IOP_L1_MASK as i32;
        let loop_head = ops.new_dynamic_label();
        let done = ops.new_dynamic_label();

        // Windows x64 ABI: rcx = cpu, rdx = bus, r8 = args
        // 8 pushes (64 B) -> rsp % 16 == 8; `sub rsp, 40` -> rsp % 16 == 0.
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
            ; sub rsp, 40
            ; mov rbp, rcx
            ; mov r12, rdx
            ; mov r13, QWORD [r8 + OFF_ARG_IOP_RAM]
            ; mov r14, QWORD [r8 + OFF_ARG_SMC_BITMAP]
            ; mov rax, QWORD [r8 + OFF_ARG_L1_TABLE]
            ; mov QWORD [rsp + 0], rax
            ; mov QWORD [rsp + 8], 0
            ; mov rax, QWORD [r8 + OFF_ARG_BIOS_ROM]
            ; mov QWORD [rsp + 16], rax
            ; mov QWORD [rsp + 24], 0
        );

        // System V AMD64 ABI: rdi = cpu, rsi = bus, rdx = args
        // 6 pushes (48 B) -> rsp % 16 == 8; `sub rsp, 40` -> rsp % 16 == 0.
        #[cfg(not(windows))]
        dynasm!(ops
            ; .arch x64
            ; push rbp
            ; push rbx
            ; push r12
            ; push r13
            ; push r14
            ; push r15
            ; sub rsp, 40
            ; mov rbp, rdi
            ; mov r12, rsi
            ; mov r13, QWORD [rdx + OFF_ARG_IOP_RAM]
            ; mov r14, QWORD [rdx + OFF_ARG_SMC_BITMAP]
            ; mov rax, QWORD [rdx + OFF_ARG_L1_TABLE]
            ; mov QWORD [rsp + 0], rax
            ; mov QWORD [rsp + 8], 0
            ; mov rax, QWORD [rdx + OFF_ARG_BIOS_ROM]
            ; mov QWORD [rsp + 16], rax
            ; mov QWORD [rsp + 24], 0
        );

        dynasm!(ops
            ; .arch x64
            ; =>loop_head
            ; mov eax, DWORD [rbp + OFF_CYCLE_COUNTDOWN]
            ; test eax, eax
            ; jle =>done
            ; cmp BYTE [rbp + OFF_BATCH_BREAK], 0
            ; jne =>done
            ; cmp BYTE [rbp + OFF_IN_DELAY_SLOT], 0
            ; jne =>done
            ; cmp BYTE [rbp + OFF_PENDING_LOAD_REG], 0
            ; jne =>done
            ; test DWORD [rbp + OFF_COP0_STATUS], 0x0001_0000
            ; jnz =>done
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
            ; movzx eax, WORD [r8 + rcx + 4]
            ; cmp DWORD [rbp + OFF_CYCLE_COUNTDOWN], eax
            ; jl =>done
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

        ops.commit()
            .map_err(|err| io::Error::other(format!("IOP trampoline commit failed: {err}")))?;
        let code = ops
            .finalize()
            .map_err(|err| io::Error::other(format!("IOP trampoline assemble failed: {err}")))?;
        let mut writable = MutableBuffer::new(4096)?;
        writable.set_len(code.len());
        writable.copy_from_slice(&code);
        let buf = writable.make_exec()?;
        prepare_for_execution(&buf);
        Ok(Self { buf })
    }

    /// Execute consecutive L1-cached (and directly linked) x86-64 IOP basic blocks until an exit
    /// condition or L1 miss occurs.
    ///
    /// # Safety
    /// - Every non-empty entry in `args.l1_table_ptr` and every patched direct link must point into
    ///   a live W^X slab owned by the active [`crate::iop::cache::IopCodeCache`].
    /// - `cpu` and `bus` must be uniquely borrowed for the duration of the call.
    /// - `args.iop_ram_ptr` (`2 MiB`), `args.bios_rom_ptr` (`4 MiB`), and `args.smc_bitmap_ptr`
    ///   (`1 KiB`) must point to valid live buffers for the duration of the call.
    #[inline(always)]
    pub unsafe fn run_l1_loop(
        &self,
        cpu: &mut IopCpuState,
        bus: &mut Bus,
        args: &IopDispatchArgs,
    ) -> u64 {
        // SAFETY: `self.buf` contains immutable executable machine code matching `IopDispatchFn`.
        let func: IopDispatchFn = unsafe { std::mem::transmute(self.buf.as_ptr()) };
        // SAFETY: Preconditions documented on `run_l1_loop`.
        unsafe {
            func(
                cpu as *mut IopCpuState,
                bus as *mut Bus,
                args as *const IopDispatchArgs,
            )
        }
    }
}

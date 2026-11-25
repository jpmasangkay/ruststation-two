//! R3000A I/O Processor (`IOP`) architectural state and COP0 system control coprocessor.
//!
//! Primary source references:
//! - `ps2tek` (`https://psi-rockin.github.io/ps2tek/#iop` & `#overview`):
//!   * 32-bit MIPS I (`R3000A`) CPU clocked at `36.864 MHz` in PS2 mode (`1/8` of the `294.912 MHz` EE clock).
//!   * `COP0.PRId` (`$15`) is `0x0000_001F` in PS2 mode.
//! - `ps2autotests` (`tests/cpu/iop/lsudelay.c`, `branchdelay.c`, `hilodelay.c`, `muldiv.c`):
//!   * Architectural 1-instruction load delay slot (`pending_load`).
//!   * Architectural 1-instruction branch delay slot (`pc`, `next_pc`, `in_delay_slot`).

/// Number of Emotion Engine (`294.912 MHz`) cycles per single R3000A IOP (`36.864 MHz`) cycle (`ps2tek` `#overview`).
pub const EE_CYCLES_PER_IOP_CYCLE: u64 = 8;

/// Reset vector (`0xBFC0_0000` in uncached `KSEG1`, `ps2tek` `#memorymap`).
pub const IOP_RESET_PC: u32 = 0xBFC0_0000;

/// Sentinel return address placed in `$ra` when invoking an `.irx` module's `_start` entry point.
pub const IOP_HLE_EXIT_RA: u32 = 0x0000_0000;

/// In-flight 1-instruction delayed load write (`ps2autotests` `tests/cpu/iop/lsudelay.c`).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct PendingLoad {
    /// Target GPR index (`1..=31`).
    pub reg: u8,
    /// 32-bit value to commit after the load delay slot instruction finishes.
    pub value: u32,
}

/// MIPS I (`R3000A`) exception codes (`Cause.ExcCode`, bits `6:2`).
#[repr(u32)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum IopExceptionCode {
    /// Hardware interrupt (`Int = 0`).
    Interrupt = 0,
    /// Address error on load or instruction fetch (`AdEL = 4`).
    AddressErrorLoad = 4,
    /// Address error on store (`AdES = 5`).
    AddressErrorStore = 5,
    /// System call (`Syscall = 8`).
    Syscall = 8,
    /// Breakpoint (`Bp = 9`).
    Breakpoint = 9,
    /// Reserved instruction (`RI = 10`).
    ReservedInstruction = 10,
    /// Coprocessor unusable (`CpU = 11`).
    CoprocessorUnusable = 11,
    /// Arithmetic overflow (`Ov = 12`).
    Overflow = 12,
}

/// R3000A System Control Coprocessor (`COP0`) register file.
#[repr(C)]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct IopCop0 {
    /// `$3` `BPC`: Breakpoint on execute address.
    pub bpc: u32,
    /// `$5` `BDA`: Breakpoint on data access address.
    pub bda: u32,
    /// `$6` `JUMPDEST`: Memorized jump target address.
    pub jumpdest: u32,
    /// `$7` `DCIC`: Breakpoint control and status.
    pub dcic: u32,
    /// `$8` `BadVAddr`: Failing virtual address on `AdEL` / `AdES`.
    pub bad_vaddr: u32,
    /// `$9` `BDAM`: Data address breakpoint mask.
    pub bdam: u32,
    /// `$11` `BPCM`: Execute address breakpoint mask.
    pub bpcm: u32,
    /// `$12` `SR` (`Status`): Interrupt mask, `BEV` (`bit 22`), `IsC` (`bit 16`), and 3-level `KU`/`IE` stack (`bits 5:0`).
    pub status: u32,
    /// `$13` `Cause`: `BD` (`bit 31`), `CE` (`bits 29:28`), `IP` (`bits 15:8`), `ExcCode` (`bits 6:2`).
    pub cause: u32,
    /// `$14` `EPC`: Exception Program Counter.
    pub epc: u32,
    /// `$15` `PRId`: Processor Revision Identifier (`0x0000_001F` on PS2 IOP, `ps2tek` `#iop`).
    pub prid: u32,
}

impl Default for IopCop0 {
    fn default() -> Self {
        Self::new()
    }
}

impl IopCop0 {
    /// Initial `COP0.SR` value on reset (`BEV = 1` at bit 22).
    pub const RESET_STATUS: u32 = 1 << 22;
    /// PS2 IOP `COP0.PRId` value (`ps2tek` `#iop`).
    pub const PS2_IOP_PRID: u32 = 0x0000_001F;

    /// Create a reset-initialized [`IopCop0`].
    pub const fn new() -> Self {
        Self {
            bpc: 0,
            bda: 0,
            jumpdest: 0,
            dcic: 0,
            bad_vaddr: 0,
            bdam: 0,
            bpcm: 0,
            status: Self::RESET_STATUS,
            cause: 0,
            epc: 0,
            prid: Self::PS2_IOP_PRID,
        }
    }

    /// Read a 32-bit `COP0` register (`MFC0`).
    #[inline]
    pub const fn read_reg(&self, reg: u8) -> u32 {
        match reg {
            3 => self.bpc,
            5 => self.bda,
            6 => self.jumpdest,
            7 => self.dcic,
            8 => self.bad_vaddr,
            9 => self.bdam,
            11 => self.bpcm,
            12 => self.status,
            13 => self.cause,
            14 => self.epc,
            15 => self.prid,
            _ => 0,
        }
    }

    /// Write a 32-bit `COP0` register (`MTC0`).
    #[inline]
    pub fn write_reg(&mut self, reg: u8, val: u32) {
        match reg {
            3 => self.bpc = val,
            5 => self.bda = val,
            6 => {} // JUMPDEST is read-only
            7 => self.dcic = val,
            8 => {} // BadVAddr is read-only
            9 => self.bdam = val,
            11 => self.bpcm = val,
            12 => self.status = val,
            // Only software interrupt bits IP0..IP1 (bits 9:8) are writable in Cause.
            13 => self.cause = (self.cause & !0x0300) | (val & 0x0300),
            14 => self.epc = val,
            15 => {} // PRId is read-only
            _ => {}
        }
    }

    /// Enter an R3000A exception and return `(new_pc, new_next_pc)`.
    ///
    /// Pushes the 3-level `(KUo, IEo, KUp, IEp, KUc, IEc)` stack in `SR[5:0]` left by 2 bits
    /// (`KUc = 0` kernel mode, `IEc = 0` interrupts disabled).
    pub fn raise_exception(
        &mut self,
        code: IopExceptionCode,
        inst_pc: u32,
        in_delay_slot: bool,
        bad_vaddr: Option<u32>,
    ) -> (u32, u32) {
        if let Some(vaddr) = bad_vaddr {
            self.bad_vaddr = vaddr;
        }

        // Push 3-level KU/IE stack in SR[5:0]: [KUo, IEo, KUp, IEp, KUc, IEc] <= [KUp, IEp, KUc, IEc, 0, 0].
        let stack = (self.status & 0x0F) << 2;
        self.status = (self.status & !0x3F) | stack;

        // Set Cause.ExcCode (bits 6:2) and Cause.BD (bit 31).
        let bd_bit = if in_delay_slot { 1u32 << 31 } else { 0 };
        self.cause = (self.cause & !0x8000_007C) | bd_bit | ((code as u32) << 2);

        self.epc = if in_delay_slot {
            inst_pc.wrapping_sub(4)
        } else {
            inst_pc
        };

        let vector = if (self.status & (1 << 22)) != 0 {
            0xBFC0_0180
        } else {
            0x8000_0080
        };
        (vector, vector.wrapping_add(4))
    }

    /// Execute `RFE` (Return From Exception, `COP0` funct `0x10`).
    ///
    /// Pops the 3-level `(KU, IE)` stack in `SR[5:0]` right by 2 bits (`SR[3:0] = SR[5:2]`),
    /// leaving `SR[5:4]` (`KUo`, `IEo`) unchanged per MIPS I architecture.
    #[inline]
    pub fn rfe(&mut self) {
        let popped = (self.status >> 2) & 0x0F;
        self.status = (self.status & !0x0F) | popped;
    }

    /// Returns `true` if a hardware or software interrupt is currently enabled and pending.
    #[inline(always)]
    pub const fn is_interrupt_pending(&self) -> bool {
        let iec = (self.status & 1) != 0;
        let pending = (self.status & self.cause) & 0xFF00;
        iec && pending != 0
    }
}

/// R3000A I/O Processor (`IOP`) architectural state.
///
/// Cache-line aligned (`#[repr(C, align(64))]`) per `AGENTS.md`:
/// - Cache Line 0 (`0x00..0x28`): hot JIT scalars (`pc`, `next_pc`, `cycle_countdown`, `hi`, `lo`,
///   `pending_load_val`, `pending_load_reg`, `in_delay_slot`, `batch_break`, `last_error_pc`,
///   `cycle_count`) — all within compact x86-64 `disp8` (`[rbp + 0..127]`).
/// - `cop0` (`0x28..0x54`): `COP0` registers (`cop0.status` at `+0x44`, within `disp8`).
/// - `gpr` (`0x54..0xD4`): thirty-two 32-bit GPRs (`gpr[0]` hardwired `0`).
#[repr(C, align(64))]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct IopCpuState {
    /// Current 32-bit Program Counter.
    pub pc: u32,
    /// Next 32-bit Program Counter (supports architectural 1-instruction branch delay slot).
    pub next_pc: u32,
    /// Event-driven downcounting cycle budget for `ps2-jit` IOP basic-block batching.
    pub cycle_countdown: i32,
    /// Multiply/Divide `HI` register (remainder for `DIV`/`DIVU`, high 32 bits for `MULT`/`MULTU`).
    pub hi: u32,
    /// Multiply/Divide `LO` register (quotient for `DIV`/`DIVU`, low 32 bits for `MULT`/`MULTU`).
    pub lo: u32,
    /// Value of the pending 1-instruction load delay write when [`Self::pending_load_reg`] != 0.
    pub pending_load_val: u32,
    /// Target GPR index (`1..=31`) of an in-flight delayed load, or `0` when no load is pending.
    pub pending_load_reg: u8,
    /// `true` if the instruction at `pc` is executing inside a branch delay slot.
    pub in_delay_slot: bool,
    /// Set by MMIO / COP0 / exception / HLE boundaries to break an active IOP JIT batch early.
    pub batch_break: bool,
    /// Explicit padding to align `last_error_pc` on a 4-byte boundary.
    pub _pad0: u8,
    /// Faulting PC recorded when an IOP MMIO diagnostic or illegal opcode aborts a batch.
    pub last_error_pc: u32,
    /// Total R3000A IOP instruction cycles executed (`1` IOP cycle = `8` EE cycles).
    pub cycle_count: u64,
    /// System Control Coprocessor (`COP0`).
    pub cop0: IopCop0,
    /// Thirty-two 32-bit General Purpose Registers (`gpr[0]` is hardwired to `0`).
    pub gpr: [u32; 32],
}

impl Default for IopCpuState {
    fn default() -> Self {
        Self::new()
    }
}

impl IopCpuState {
    /// Create a reset-initialized [`IopCpuState`] at `pc = 0xBFC0_0000`.
    pub const fn new() -> Self {
        Self {
            pc: IOP_RESET_PC,
            next_pc: IOP_RESET_PC.wrapping_add(4),
            cycle_countdown: 0,
            hi: 0,
            lo: 0,
            pending_load_val: 0,
            pending_load_reg: 0,
            in_delay_slot: false,
            batch_break: false,
            _pad0: 0,
            last_error_pc: 0,
            cycle_count: 0,
            cop0: IopCop0::new(),
            gpr: [0; 32],
        }
    }

    /// Reset the IOP CPU to power-on state (`pc = 0xBFC0_0000`).
    pub fn reset(&mut self) {
        *self = Self::new();
    }

    /// Return the currently pending 1-instruction delayed load, if any (`pending_load_reg != 0`).
    #[inline(always)]
    pub const fn pending_load(&self) -> Option<PendingLoad> {
        if self.pending_load_reg == 0 {
            None
        } else {
            Some(PendingLoad {
                reg: self.pending_load_reg,
                value: self.pending_load_val,
            })
        }
    }

    /// Set or clear the pending 1-instruction delayed load (`$zero` loads are ignored).
    #[inline(always)]
    pub fn set_pending_load(&mut self, pl: Option<PendingLoad>) {
        match pl {
            Some(p) if (p.reg & 0x1F) != 0 => {
                self.pending_load_reg = p.reg & 0x1F;
                self.pending_load_val = p.value;
            }
            _ => {
                self.pending_load_reg = 0;
                self.pending_load_val = 0;
            }
        }
    }

    /// Take and clear the pending 1-instruction delayed load, returning `None` if idle.
    #[inline(always)]
    pub fn take_pending_load(&mut self) -> Option<PendingLoad> {
        let out = self.pending_load();
        self.pending_load_reg = 0;
        self.pending_load_val = 0;
        out
    }

    /// Set the IOP Program Counter (`pc`) and `next_pc = pc + 4`, clearing delay slot state.
    #[inline]
    pub fn set_pc(&mut self, entry_pc: u32) {
        self.pc = entry_pc;
        self.next_pc = entry_pc.wrapping_add(4);
        self.in_delay_slot = false;
        self.set_pending_load(None);
    }

    /// Read a 32-bit GPR (`0..32`). `gpr[0]` always returns `0`.
    #[inline(always)]
    pub const fn read_gpr(&self, reg: u8) -> u32 {
        if (reg & 0x1F) == 0 {
            0
        } else {
            self.gpr[(reg & 0x1F) as usize]
        }
    }

    /// Write a 32-bit GPR (`0..32`). Writes to `gpr[0]` are ignored.
    #[inline(always)]
    pub fn write_gpr(&mut self, reg: u8, val: u32) {
        let idx = (reg & 0x1F) as usize;
        if idx != 0 {
            self.gpr[idx] = val;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn iop_cpu_state_is_64_byte_aligned_and_r0_is_hardwired_zero() {
        assert_eq!(std::mem::align_of::<IopCpuState>(), 64);
        assert!(std::mem::offset_of!(IopCpuState, pc) < 128);
        assert!(std::mem::offset_of!(IopCpuState, next_pc) < 128);
        assert!(std::mem::offset_of!(IopCpuState, cycle_countdown) < 128);
        assert!(std::mem::offset_of!(IopCpuState, hi) < 128);
        assert!(std::mem::offset_of!(IopCpuState, lo) < 128);
        assert!(std::mem::offset_of!(IopCpuState, pending_load_val) < 128);
        assert!(std::mem::offset_of!(IopCpuState, pending_load_reg) < 128);
        assert!(std::mem::offset_of!(IopCpuState, in_delay_slot) < 128);
        assert!(std::mem::offset_of!(IopCpuState, batch_break) < 128);
        assert!(
            std::mem::offset_of!(IopCpuState, cop0) + std::mem::offset_of!(IopCop0, status) < 128
        );
        assert!(
            std::mem::offset_of!(IopCpuState, gpr) + 32 * 4 <= std::mem::size_of::<IopCpuState>()
        );
        let mut iop = IopCpuState::new();
        assert_eq!(iop.pc, IOP_RESET_PC);
        assert_eq!(iop.cop0.read_reg(15), IopCop0::PS2_IOP_PRID);
        assert_eq!(iop.pending_load(), None);
        iop.set_pending_load(Some(PendingLoad {
            reg: 0,
            value: 0x1234,
        }));
        assert_eq!(iop.pending_load(), None);
        iop.set_pending_load(Some(PendingLoad {
            reg: 5,
            value: 0xABCD,
        }));
        assert_eq!(
            iop.take_pending_load(),
            Some(PendingLoad {
                reg: 5,
                value: 0xABCD
            })
        );
        assert_eq!(iop.pending_load(), None);

        iop.write_gpr(0, 0xDEAD_BEEF);
        assert_eq!(iop.read_gpr(0), 0);
        iop.write_gpr(4, 0x1234_5678);
        assert_eq!(iop.read_gpr(4), 0x1234_5678);
    }

    #[test]
    fn iop_cop0_exception_and_rfe_push_pop_3_level_status_stack() {
        let mut cop0 = IopCop0::new();
        // Set KUc=1, IEc=1 (bits 1:0 = 0b11), BEV=0.
        cop0.write_reg(12, 0x0000_0003);
        let (vec_pc, vec_next) =
            cop0.raise_exception(IopExceptionCode::Syscall, 0x0001_0020, true, None);
        assert_eq!(vec_pc, 0x8000_0080);
        assert_eq!(vec_next, 0x8000_0084);
        assert_eq!(cop0.epc, 0x0001_001C);
        assert_ne!(cop0.cause & (1 << 31), 0);
        assert_eq!((cop0.cause >> 2) & 0x1F, IopExceptionCode::Syscall as u32);
        // KUp=1, IEp=1, KUc=0, IEc=0 => bits 5:0 = 0b001100 = 0x0C.
        assert_eq!(cop0.status & 0x3F, 0x0C);

        cop0.rfe();
        // Restored KUc=1, IEc=1 => bits 3:0 = 0b0011.
        assert_eq!(cop0.status & 0x0F, 0x03);
    }
}

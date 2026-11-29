//! Emotion Engine (MIPS R5900) Architectural State (`#[repr(C, align(64))]`).
//!
//! Primary source references:
//! - `ps2tek` (`https://psi-rockin.github.io/ps2tek/#ee` & `https://psi-rockin.github.io/ps2tek/#eecop0`):
//!   * 32 x 128-bit General Purpose Registers (`GPR[0..32]`), with `GPR[0]` (`$zero`) hardwired to `0`.
//!   * Scalar ALU, branch, shift, load/store (`< 128`-bit), and COP0 instructions operate on the
//!     lower 64 bits (`bits 0..=63`) while preserving the upper 64 bits (`bits 64..=127`).
//!   * 128-bit `HI` and `LO` registers: `HI0`/`LO0` (`bits 0..=63`) hold the primary multiply/divide
//!     results; `HI1`/`LO1` (`bits 64..=127`) hold the MMI pipeline 1 multiply/divide results.
//!   * `SA` (Shift Amount) register for quadword funnel shifts (`QFSRV`).
//!   * Reset vector: `0xBFC0_0000` (`KSEG1` uncached BIOS ROM base).

use ps2_common::Reg128;

use super::cop0::{cop0_reg, status_bits};

/// Reset vector address on the Emotion Engine (`ps2tek` `#memorymap`).
pub const EE_RESET_PC: u32 = 0xBFC0_0000;

/// R5900 `COP0.PRId` (`$15`) processor revision identifier (`0x0000_2E20`, `ps2tek` `#eecop0`).
pub const EE_COP0_PRID_DEFAULT: u32 = 0x0000_2E20;

/// R5900 `COP1.FCR0` implementation and revision register (`0x0000_2E30`).
///
/// Reference: `ps2autotests` (`local/ps2autotests/tests/cpu/ee_fpu/fcr.expected` line 3).
pub const EE_COP1_FCR0_DEFAULT: u32 = 0x0000_2E30;

/// R5900 `COP1.FCR31` initial control/status register (`0x0100_0001`: bit 24 `FS` and bit 0 `RM` hardwired to `1`).
///
/// Reference: `ps2autotests` (`local/ps2autotests/tests/cpu/ee_fpu/fcr.expected` line 3
/// & `local/ps2autotests/tests/cpu/ee_fpu/transfer.expected` line 18).
pub const EE_COP1_FCR31_DEFAULT: u32 = 0x0100_0001;

/// Minimum supported Emotion Engine cycle-rate percentage (`50%`).
pub const MIN_EE_CYCLE_RATE_PCT: u16 = 50;
/// Default nominal Emotion Engine cycle-rate percentage (`100%`, bit-exact `1:1` timing).
pub const DEFAULT_EE_CYCLE_RATE_PCT: u16 = 100;
/// Maximum supported Emotion Engine cycle-rate percentage (`300%`).
pub const MAX_EE_CYCLE_RATE_PCT: u16 = 300;

/// Validated Emotion Engine cycle-rate percentage (`50..=300`, default `100`).
///
/// Scales EE instruction execution throughput relative to the nominal `294.912 MHz` guest
/// bus/scheduler clock using an exact fractional carry-remainder accumulator while keeping
/// `VBlank`, `HBlank`, `IOP`, `SPU2`, `DMAC`, `EeTimers`, `CDVD`, and `COP0.Count` in nominal
/// guest time.
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct EeCycleRate(u16);

impl Default for EeCycleRate {
    #[inline]
    fn default() -> Self {
        Self(DEFAULT_EE_CYCLE_RATE_PCT)
    }
}

impl EeCycleRate {
    /// Parse a cycle-rate percentage strictly within `50..=300`.
    #[inline]
    pub const fn new(pct: u16) -> Option<Self> {
        if pct >= MIN_EE_CYCLE_RATE_PCT && pct <= MAX_EE_CYCLE_RATE_PCT {
            Some(Self(pct))
        } else {
            None
        }
    }

    /// Return the raw percentage value (`50..=300`).
    #[inline]
    pub const fn pct(self) -> u16 {
        self.0
    }
}

/// Cache-line-aligned (`64`-byte) Emotion Engine CPU state (`docs/PS2_BLUEPRINT.md` §3 & §12).
///
/// Kept `#[repr(C, align(64))]` with Cache Line 0 (`0x00..0x40`) holding the hottest scalar JIT
/// fields (`pc`, `next_pc`, `cycle_countdown`, `sa`, flags, `fcr31`, `facc`, `fcr0`, `hi`, `lo`)
/// within compact x86-64 `disp8` (`< 128`) displacements, followed by 64-byte-aligned `gpr`
/// (`0x40`), `fpr` (`0x240`), and `cop0_regs` (`0x2C0`) — all within ARM64 `imm12` (`< 4096`).
#[repr(C, align(64))]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EeCpuState {
    // --- Cache Line 0 (`0x00..0x40`, all offsets `< 128` bytes) ---
    /// Current instruction virtual address (`PC`, offset `0x00`).
    pub pc: u32,
    /// Next instruction virtual address (`NPC`, defaults to `pc + 4` unless a branch/jump is pending, offset `0x04`).
    pub next_pc: u32,
    /// Downcounting EE cycle budget for the current timeslice (`docs/PS2_BLUEPRINT.md` §3, offset `0x08`).
    pub cycle_countdown: i32,
    /// Shift Amount (`SA`) register: stores byte shift count (`0..=15`, `MTSAB`/`MTSAH`/`MTSA`, offset `0x0C`).
    pub sa: u32,
    /// `true` when the instruction at `self.pc` is executing in a branch/jump delay slot (`Cause.BD`, offset `0x10`).
    pub in_delay_slot: bool,
    /// External `INT1` (DMAC) interrupt line state (`Cause` bit 11, offset `0x11`).
    pub int1_line: bool,
    /// External CPCOND0 condition line connected to `BC0F`/`BC0T` (`true` = DMAC stall/condition met, offset `0x12`).
    pub cpcond0: bool,
    /// Explicit alignment pad byte before 4-byte `fcr31` (offset `0x13`).
    _pad0: u8,
    /// COP1 Control/Status Register (`FCR31`, offset `0x14`).
    pub fcr31: u32,
    /// COP1 Floating-Point Accumulator (`ACC`, offset `0x18`).
    pub facc: u32,
    /// COP1 Implementation and Revision Register (`FCR0`, offset `0x1C`).
    pub fcr0: u32,
    /// 128-bit `HI` register (`bits 0..63` = `HI0`, `bits 64..127` = `HI1`, offset `0x20`).
    pub hi: Reg128,
    /// 128-bit `LO` register (`bits 0..63` = `LO0`, `bits 64..127` = `LO1`, offset `0x30`).
    pub lo: Reg128,

    // --- Cache Lines 1..8 (`0x40..0x240`, 64-byte aligned) ---
    /// 32 x 128-bit General Purpose Registers (`$zero` at index 0 is hardwired to `0`, offset `0x40`).
    pub gpr: [Reg128; 32],

    // --- COP1 & COP0 register banks (`< 4096` bytes for ARM64 `imm12`) ---
    /// 32 x 32-bit COP1 Floating-Point Registers (`FPR[0..32]`, offset `0x240`).
    pub fpr: [u32; 32],
    /// 32 x 32-bit COP0 system control registers (`Index`, `Status`, `Cause`, `EPC`, `ErrorEPC`, etc., offset `0x2C0`).
    pub cop0_regs: [u32; 32],
    /// COP0 Performance Counter Control Register (`PCCR`, `MFPS`/`MTPS`, offset `0x340`).
    pub cop0_pccr: u32,
    /// COP0 Performance Counter Registers 0 and 1 (`PCR0`/`PCR1`, `MFPC`/`MTPC`, offset `0x344`).
    pub cop0_pcr: [u32; 2],

    // --- Cold interpreter batch-accounting bookkeeping (outside JIT hot region) ---
    /// Initial `cycle_countdown` snapshot at start of (or last flush within) an active `run_batch`.
    pub(super) batch_start_countdown: i32,
    /// Extra EE cycles consumed mid-batch by proportional interlocks (`wait_vu0_interlock`).
    pub(super) batch_extra_cycles: u32,
    /// Last executed instruction PC recorded when a batch exits on a bus diagnostic error.
    pub last_error_pc: u32,
    /// Set during an active batch whenever an I/O, COP0, COP2, or exception requires an immediate flush/re-check.
    pub(super) batch_break: bool,
    /// Nominal `294.912 MHz` EE cycles flushed so far within the active sub-batch.
    pub(super) batch_nominal_cycles: u32,
    /// EE instructions accounted so far within the active sub-batch (used by idle-poll tracking).
    pub(super) batch_insns_executed: u32,
    /// Session-init EE cycle-rate specialization constant (`50..=300`, default `100`).
    pub(super) ee_cycle_rate_pct: u16,
    /// Exact fractional carry remainder in `0..ee_cycle_rate_pct` for `(b2)` cycle-rate scaling.
    pub(super) ee_cycle_rem: u32,
    /// Total EE instructions executed (updated strictly per-batch / per-flush; zero per-block JIT overhead).
    pub(super) instructions_executed: u64,
}

impl Default for EeCpuState {
    fn default() -> Self {
        Self::new()
    }
}

impl EeCpuState {
    /// Create a newly reset Emotion Engine CPU state at `PC = 0xBFC0_0000`.
    ///
    /// Reference: `ps2tek` (`https://psi-rockin.github.io/ps2tek/#eecop0`):
    /// - `COP0.Status` starts with `BEV = 1` (bit 22) and `ERL = 1` (bit 2) on hardware reset.
    /// - `COP0.PRId` (`$15`) is initialized to `0x0000_2E20`.
    pub const fn new() -> Self {
        let mut cop0_regs = [0u32; 32];
        cop0_regs[cop0_reg::STATUS] = status_bits::BEV
            | status_bits::ERL
            | status_bits::CU0
            | status_bits::CU1
            | status_bits::CU2;
        cop0_regs[cop0_reg::PRID] = EE_COP0_PRID_DEFAULT;

        Self {
            pc: EE_RESET_PC,
            next_pc: EE_RESET_PC.wrapping_add(4),
            cycle_countdown: 0,
            sa: 0,
            in_delay_slot: false,
            int1_line: false,
            cpcond0: true,
            _pad0: 0,
            fcr31: EE_COP1_FCR31_DEFAULT,
            facc: 0,
            fcr0: EE_COP1_FCR0_DEFAULT,
            hi: Reg128::ZERO,
            lo: Reg128::ZERO,
            gpr: [Reg128::ZERO; 32],
            fpr: [0; 32],
            cop0_regs,
            cop0_pccr: 0,
            cop0_pcr: [0; 2],
            batch_start_countdown: 0,
            batch_extra_cycles: 0,
            last_error_pc: EE_RESET_PC,
            batch_break: false,
            batch_nominal_cycles: 0,
            batch_insns_executed: 0,
            ee_cycle_rate_pct: DEFAULT_EE_CYCLE_RATE_PCT,
            ee_cycle_rem: 0,
            instructions_executed: 0,
        }
    }

    /// Configure the Emotion Engine cycle-rate percentage (`50..=300`, default `100`).
    ///
    /// Preserves the fractional accumulator invariant `0 <= ee_cycle_rem < ee_cycle_rate_pct`
    /// without requiring any JIT `CodeCache` flush.
    #[inline]
    pub fn set_ee_cycle_rate(&mut self, rate: EeCycleRate) {
        self.ee_cycle_rate_pct = rate.pct();
        self.ee_cycle_rem %= u32::from(self.ee_cycle_rate_pct);
    }

    /// Active Emotion Engine cycle-rate percentage (`50..=300`).
    #[inline(always)]
    pub const fn ee_cycle_rate(&self) -> EeCycleRate {
        EeCycleRate(self.ee_cycle_rate_pct)
    }

    /// Raw active Emotion Engine cycle-rate percentage (`50..=300`).
    #[inline(always)]
    pub const fn ee_cycle_rate_pct(&self) -> u16 {
        self.ee_cycle_rate_pct
    }

    /// Current exact fractional cycle-rate remainder (`0..ee_cycle_rate_pct`).
    #[inline(always)]
    pub const fn ee_cycle_rem(&self) -> u32 {
        self.ee_cycle_rem
    }

    /// Cumulative EE instructions executed (including fast-forwarded idle-poll iterations).
    #[inline(always)]
    pub const fn instructions_executed(&self) -> u64 {
        self.instructions_executed
    }

    /// EE instructions executed during the most recently completed sub-batch window.
    #[inline(always)]
    pub const fn last_batch_insns(&self) -> u32 {
        self.batch_insns_executed
    }

    /// Read the low 32-bit unsigned word of `GPR[reg]`.
    #[inline(always)]
    pub const fn gpr_u32(&self, reg: usize) -> u32 {
        if reg == 0 {
            0
        } else {
            self.gpr[reg & 31].lo_u32()
        }
    }

    /// Read the low 32-bit signed word of `GPR[reg]`.
    #[inline(always)]
    pub const fn gpr_i32(&self, reg: usize) -> i32 {
        self.gpr_u32(reg) as i32
    }

    /// Read the low 64-bit unsigned doubleword of `GPR[reg]`.
    #[inline(always)]
    pub const fn gpr_u64(&self, reg: usize) -> u64 {
        if reg == 0 {
            0
        } else {
            self.gpr[reg & 31].lo_u64()
        }
    }

    /// Read the low 64-bit signed doubleword of `GPR[reg]`.
    #[inline(always)]
    pub const fn gpr_i64(&self, reg: usize) -> i64 {
        self.gpr_u64(reg) as i64
    }

    /// Read the full 128-bit value of `GPR[reg]`.
    #[inline(always)]
    pub const fn gpr_128(&self, reg: usize) -> Reg128 {
        if reg == 0 {
            Reg128::ZERO
        } else {
            self.gpr[reg & 31]
        }
    }

    /// Sign-extend a 32-bit value to 64 bits and write it to the lower 64 bits of `GPR[reg]`,
    /// preserving bits `64..=127` (ignored if `reg == 0`, `ps2tek` `#ee`).
    #[inline(always)]
    pub fn set_gpr_sext32(&mut self, reg: usize, val: i32) {
        let idx = reg & 31;
        if idx != 0 {
            self.gpr[idx].set_sext32(val);
        }
    }

    /// Write a 64-bit value to the lower 64 bits of `GPR[reg]`, preserving bits `64..=127`
    /// (ignored if `reg == 0`, `ps2tek` `#ee`).
    #[inline(always)]
    pub fn set_gpr_u64(&mut self, reg: usize, val: u64) {
        let idx = reg & 31;
        if idx != 0 {
            self.gpr[idx].set_lo_u64(val);
        }
    }

    /// Write a full 128-bit quadword to `GPR[reg]` (ignored if `reg == 0`).
    #[inline(always)]
    pub fn set_gpr_128(&mut self, reg: usize, val: Reg128) {
        let idx = reg & 31;
        if idx != 0 {
            self.gpr[idx] = val;
        }
    }
}

#[cfg(test)]
mod tests {
    use std::mem::{align_of, offset_of, size_of};

    use super::*;

    #[test]
    fn ee_cpu_state_hot_jit_layout_and_alignment() {
        assert_eq!(align_of::<EeCpuState>(), 64);
        assert_eq!(offset_of!(EeCpuState, pc), 0x00);
        assert_eq!(offset_of!(EeCpuState, next_pc), 0x04);
        assert_eq!(offset_of!(EeCpuState, cycle_countdown), 0x08);
        assert_eq!(offset_of!(EeCpuState, sa), 0x0C);
        assert_eq!(offset_of!(EeCpuState, in_delay_slot), 0x10);
        assert_eq!(offset_of!(EeCpuState, int1_line), 0x11);
        assert_eq!(offset_of!(EeCpuState, cpcond0), 0x12);
        assert_eq!(offset_of!(EeCpuState, fcr31), 0x14);
        assert_eq!(offset_of!(EeCpuState, facc), 0x18);
        assert_eq!(offset_of!(EeCpuState, fcr0), 0x1C);
        assert_eq!(offset_of!(EeCpuState, hi), 0x20);
        assert_eq!(offset_of!(EeCpuState, lo), 0x30);
        assert_eq!(offset_of!(EeCpuState, gpr), 0x40);
        assert_eq!(offset_of!(EeCpuState, fpr), 0x240);
        assert_eq!(offset_of!(EeCpuState, cop0_regs), 0x2C0);

        // Hot scalar fields fit inside Cache Line 0 (`< 64`) and x86-64 `disp8` (`< 128`).
        assert!(offset_of!(EeCpuState, lo) + size_of::<Reg128>() <= 64);
        assert!(offset_of!(EeCpuState, gpr) < 128);
        // All architectural register banks fit well inside ARM64 `imm12` (`< 4096`).
        assert!(offset_of!(EeCpuState, cop0_pcr) + size_of::<[u32; 2]>() < 4096);
    }

    #[test]
    fn ee_cycle_rate_domain_bounds_and_exact_dda_conservation() {
        assert!(EeCycleRate::new(0).is_none());
        assert!(EeCycleRate::new(49).is_none());
        assert_eq!(EeCycleRate::new(50).map(EeCycleRate::pct), Some(50));
        assert_eq!(EeCycleRate::new(100).map(EeCycleRate::pct), Some(100));
        assert_eq!(EeCycleRate::new(300).map(EeCycleRate::pct), Some(300));
        assert!(EeCycleRate::new(301).is_none());
        assert_eq!(EeCycleRate::default().pct(), 100);

        for rate_pct in [50u16, 75, 100, 150, 225, 300] {
            let rate = EeCycleRate::new(rate_pct).unwrap();
            let mut cpu = EeCpuState::new();
            cpu.set_ee_cycle_rate(rate);

            // Conservation law: sum(nom_j) == floor(100 * sum(insns_j) / rate) across mixed chunks.
            let chunks = [1u32, 1, 1, 2, 3, 7, 13, 64, 255, 1000, 1, 5, 19, 311];
            let mut total_insns = 0u64;
            let mut total_nom = 0u64;
            for &c in &chunks {
                let nom = cpu.consume_ee_instructions(c);
                total_insns += u64::from(c);
                total_nom += u64::from(nom);
                assert!(cpu.ee_cycle_rem() < u32::from(rate_pct));
            }
            assert_eq!(cpu.instructions_executed(), total_insns);
            assert_eq!(total_nom, (total_insns * 100) / u64::from(rate_pct));
            assert_eq!(
                u64::from(cpu.ee_cycle_rem()),
                (total_insns * 100) % u64::from(rate_pct)
            );

            // Verify `max_insns_within_nominal(safe)` never exceeds `safe` nominal cycles,
            // and `nominal_to_insn_budget(1)` always returns >= 1 (zero-hang guarantee).
            for safe_nom in [1u32, 2, 7, 255, 4_919_249] {
                let max_i = cpu.max_insns_within_nominal(safe_nom);
                let check_nom =
                    (u64::from(max_i) * 100 + u64::from(cpu.ee_cycle_rem())) / u64::from(rate_pct);
                assert!(check_nom <= u64::from(safe_nom));
                let next_nom = (u64::from(max_i + 1) * 100 + u64::from(cpu.ee_cycle_rem()))
                    / u64::from(rate_pct);
                assert!(next_nom > u64::from(safe_nom));
            }
            assert!(cpu.nominal_to_insn_budget(1) >= 1);
        }

        // At 300%, single-instruction flushes make forward progress within <= 3 instructions.
        let mut cpu300 = EeCpuState::new();
        cpu300.set_ee_cycle_rate(EeCycleRate::new(300).unwrap());
        assert_eq!(cpu300.consume_ee_instructions(1), 0);
        assert_eq!(cpu300.consume_ee_instructions(1), 0);
        assert_eq!(cpu300.consume_ee_instructions(1), 1);
        assert_eq!(cpu300.ee_cycle_rem(), 0);
    }
}

//! BIOS-free sustained EE kernel benchmark (`--bench-ee-kernels`).
//!
//! Five self-contained synthetic MIPS R5900 ELF32 kernels measuring steady-state JIT throughput
//! without cold-ELF compilation noise or idle-poll fast-forward (`enable_idle_skip = false`):
//! 1. `scalar_alu_branch` — integer ALU, 64-bit ops, `MULT`, conditional branches, `JAL`/`JR $ra`.
//! 2. `mmi_simd_128` — 128-bit EE `MMI` vector pipeline (`LQ`/`PADDW`/`PSUBH`/`PMAXW`/`PMINW`/`PAND`/`PXOR`/`PEXCW`/`PSLLW`/`PSRLW`/`SQ`).
//! 3. `cop1_fpu` — COP1 single-precision FPU pipeline (`LWC1`/`ADD.S`/`SUB.S`/`MUL.S`/`ADDA.S`/`MADD.S`/`MAX.S`/`MIN.S`/`CVT.W.S`/`C.LT.S`/`BC1T`/`SWC1`), measured in both `Exact` and `FastHostClamp`.
//! 4. `cop2_vu0_vu1_micro` — EE `COP2` VU0 macro (`LQC2`/`VADD`/`VMUL`/`VSUB`/`SQC2`) paired with sustained `VU1` microprogram execution (`VuJit` via `DMAC D1 -> VIF1 MSCAL 0 -> VU1` + `CFC2 $29` sync).
//! 5. `mmio_poll_rdram_stream` — 16 KiB Fastmem RDRAM streaming (`LD`/`SD`/`LQ`/`SQ`) interleaved with non-idle EE MMIO status reads (`INTC_STAT`, `INTC_MASK`, `D1_CHCR`, `T0_MODE`).
//!
//! Every timed run executes after an excluded warmup phase, verifies a non-elidable deterministic
//! 64-bit checksum, and asserts `blocks_compiled_delta == 0` (plus `vu1_progs_compiled_delta == 0`).

#![forbid(unsafe_code)]

use std::time::Instant;

use ps2_common::VmemConfig;
use ps2_core::bus::Bus;
use ps2_core::ee::{EeCpuState, EeHleState, HleStepResult};
use ps2_core::load_elf32;
use ps2_jit::{EeJit, HostCpuFeatures, JitConfig, JitFpuMode};

/// EE nominal clock frequency in MHz (`294.912 MHz`).
pub const EE_CLOCK_MHZ: f64 = 294.912;

/// Entry virtual address for every synthetic kernel ELF32.
const ENTRY_VADDR: u32 = 0x0010_0000;
/// Output 64-bit checksum slot in RDRAM.
const CHECKSUM_ADDR: u32 = 0x0018_0000;
/// Outer loop iteration count slot in RDRAM (`u32`).
const ITERS_ADDR: u32 = 0x0018_0010;
/// One-time initialization guard flag in RDRAM (`0` = upload VU1 init packet, `1` = skip).
const INIT_DONE_ADDR: u32 = 0x0018_0018;
/// Primary working RDRAM buffer base (16 KiB aligned, well away from ELF code at `0x0010_0000`).
const BUF_A_ADDR: u32 = 0x0020_0000;
/// Secondary RDRAM stream destination buffer (`BUF_A + 16 KiB`).
const BUF_B_ADDR: u32 = 0x0020_4000;
/// VU1 one-time `MPG` + `UNPACK` init DMA packet address (`cop2_vu0_vu1_micro`).
const VU1_INIT_PKT_ADDR: u32 = 0x0012_0000;
/// VU1 per-kick `FLUSH` + `MSCAL 0` 1-QWC DMA packet address (`cop2_vu0_vu1_micro`).
const VU1_KICK_PKT_ADDR: u32 = 0x0013_0000;

/// Safety cycle cap per single kernel run so a broken loop never hangs indefinitely.
const MAX_KERNEL_CYCLES: u64 = 2_000_000_000;
/// Maximum allowed timed runs per benchmark invocation (bounded).
pub const MAX_BENCH_RUNS: usize = 32;

/// Identifiers for the 5 sustained EE benchmark kernels.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum EeKernelId {
    ScalarAluBranch,
    MmiSimd128,
    Cop1Fpu,
    Cop2Vu0Vu1Micro,
    MmioPollRdramStream,
}

impl EeKernelId {
    pub const ALL: [Self; 5] = [
        Self::ScalarAluBranch,
        Self::MmiSimd128,
        Self::Cop1Fpu,
        Self::Cop2Vu0Vu1Micro,
        Self::MmioPollRdramStream,
    ];

    pub const fn name(self) -> &'static str {
        match self {
            Self::ScalarAluBranch => "scalar_alu_branch",
            Self::MmiSimd128 => "mmi_simd_128",
            Self::Cop1Fpu => "cop1_fpu",
            Self::Cop2Vu0Vu1Micro => "cop2_vu0_vu1_micro",
            Self::MmioPollRdramStream => "mmio_poll_rdram_stream",
        }
    }

    /// Default timed outer iterations sized for `~100–250 ms` per run in release mode.
    pub const fn default_timed_iters(self) -> u32 {
        match self {
            Self::ScalarAluBranch => 20_000_000,
            Self::MmiSimd128 => 250_000,
            Self::Cop1Fpu => 160_000,
            Self::Cop2Vu0Vu1Micro => 56_000,
            Self::MmioPollRdramStream => 1_000,
        }
    }

    /// Warmup outer iterations for JIT runs (scaled down for tiny debug unit tests) so every
    /// branch arm, hot-MMIO promotion, VU1 program, and HBlank/VBlank mid-block phase alignment
    /// compiles strictly during warmup (`blocks_compiled_delta == 0` on every timed run).
    pub const fn jit_warmup_iters(self, timed_iters: u32) -> u32 {
        let base = match self {
            Self::ScalarAluBranch => 120_000,
            Self::MmiSimd128 => 4_000,
            Self::Cop1Fpu => 4_000,
            Self::Cop2Vu0Vu1Micro => 8_000,
            Self::MmioPollRdramStream => 400,
        };
        if timed_iters <= 32 {
            match self {
                Self::Cop2Vu0Vu1Micro => 128,
                Self::MmioPollRdramStream => 150,
                _ => base,
            }
        } else {
            base
        }
    }

    /// Tiny iteration count for fast `< 2 s` debug unit-test differential checks.
    #[cfg(test)]
    pub const fn unit_test_iters(self) -> u32 {
        match self {
            Self::ScalarAluBranch => 16,
            Self::MmiSimd128 => 8,
            Self::Cop1Fpu => 8,
            Self::Cop2Vu0Vu1Micro => 8,
            Self::MmioPollRdramStream => 4,
        }
    }
}

/// Execution mode for a single sustained kernel row.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum KernelExecMode {
    Interpreter,
    Jit { fastmem: bool, fpu_mode: JitFpuMode },
}

impl KernelExecMode {
    pub const fn label(self) -> &'static str {
        match self {
            Self::Interpreter => "interp",
            Self::Jit {
                fastmem: true,
                fpu_mode: JitFpuMode::Exact,
            } => "jit(fastmem,exact)",
            Self::Jit {
                fastmem: false,
                fpu_mode: JitFpuMode::Exact,
            } => "jit(nofastmem,exact)",
            Self::Jit {
                fastmem: true,
                fpu_mode: JitFpuMode::FastHostClamp,
            } => "jit(fastmem,fast_fpu)",
            Self::Jit {
                fastmem: false,
                fpu_mode: JitFpuMode::FastHostClamp,
            } => "jit(nofastmem,fast_fpu)",
        }
    }
}

/// Measured summary for one `(kernel, mode)` row after warmup exclusion.
#[derive(Clone, Debug)]
pub struct EeKernelBenchResult {
    pub kernel: EeKernelId,
    pub mode: KernelExecMode,
    pub ee_cycles_per_run: u64,
    pub checksum: u64,
    pub warmup_blocks_compiled: u64,
    pub max_timed_blocks_compiled_delta: u64,
    pub max_timed_vu1_compiled_delta: u64,
    pub first_run_secs: f64,
    pub last_run_secs: f64,
    pub median_secs: f64,
    pub median_mcps: f64,
    pub best_mcps: f64,
    pub worst_mcps: f64,
    pub rt_ratio: f64,
}

/// Built synthetic ELF32 plus deterministic initial RDRAM word blobs.
struct BuiltKernel {
    elf: Vec<u8>,
    ram_blobs: Vec<(u32, Vec<u32>)>,
}

// -----------------------------------------------------------------------------
// Minimal MIPS R5900 + VU1 instruction encoders (zero external crates)
// -----------------------------------------------------------------------------

#[inline]
const fn lui(rt: u32, imm: u16) -> u32 {
    (0x0F << 26) | ((rt & 31) << 16) | (imm as u32)
}
#[inline]
const fn ori(rt: u32, rs: u32, imm: u16) -> u32 {
    (0x0D << 26) | ((rs & 31) << 21) | ((rt & 31) << 16) | (imm as u32)
}
#[inline]
const fn andi(rt: u32, rs: u32, imm: u16) -> u32 {
    (0x0C << 26) | ((rs & 31) << 21) | ((rt & 31) << 16) | (imm as u32)
}
#[inline]
const fn addiu(rt: u32, rs: u32, imm: i16) -> u32 {
    (0x09 << 26) | ((rs & 31) << 21) | ((rt & 31) << 16) | ((imm as u16) as u32)
}
#[inline]
const fn addu(rd: u32, rs: u32, rt: u32) -> u32 {
    ((rs & 31) << 21) | ((rt & 31) << 16) | ((rd & 31) << 11) | 0x21
}
#[inline]
const fn subu(rd: u32, rs: u32, rt: u32) -> u32 {
    ((rs & 31) << 21) | ((rt & 31) << 16) | ((rd & 31) << 11) | 0x23
}
#[inline]
const fn daddu(rd: u32, rs: u32, rt: u32) -> u32 {
    ((rs & 31) << 21) | ((rt & 31) << 16) | ((rd & 31) << 11) | 0x2D
}
#[inline]
const fn xor(rd: u32, rs: u32, rt: u32) -> u32 {
    ((rs & 31) << 21) | ((rt & 31) << 16) | ((rd & 31) << 11) | 0x26
}
#[inline]
const fn slt(rd: u32, rs: u32, rt: u32) -> u32 {
    ((rs & 31) << 21) | ((rt & 31) << 16) | ((rd & 31) << 11) | 0x2A
}
#[inline]
const fn sll(rd: u32, rt: u32, sa: u32) -> u32 {
    ((rt & 31) << 16) | ((rd & 31) << 11) | ((sa & 31) << 6)
}
#[inline]
const fn srl(rd: u32, rt: u32, sa: u32) -> u32 {
    ((rt & 31) << 16) | ((rd & 31) << 11) | ((sa & 31) << 6) | 0x02
}
#[inline]
const fn dsll(rd: u32, rt: u32, sa: u32) -> u32 {
    ((rt & 31) << 16) | ((rd & 31) << 11) | ((sa & 31) << 6) | 0x38
}
#[inline]
const fn dsrl(rd: u32, rt: u32, sa: u32) -> u32 {
    ((rt & 31) << 16) | ((rd & 31) << 11) | ((sa & 31) << 6) | 0x3A
}
#[inline]
const fn mult(rd: u32, rs: u32, rt: u32) -> u32 {
    ((rs & 31) << 21) | ((rt & 31) << 16) | ((rd & 31) << 11) | 0x18
}
#[inline]
const fn mflo(rd: u32) -> u32 {
    ((rd & 31) << 11) | 0x12
}
#[inline]
const fn beq(rs: u32, rt: u32, off: i16) -> u32 {
    (0x04 << 26) | ((rs & 31) << 21) | ((rt & 31) << 16) | ((off as u16) as u32)
}
#[inline]
const fn bne(rs: u32, rt: u32, off: i16) -> u32 {
    (0x05 << 26) | ((rs & 31) << 21) | ((rt & 31) << 16) | ((off as u16) as u32)
}
#[inline]
const fn jal(target_vaddr: u32) -> u32 {
    (0x03 << 26) | ((target_vaddr >> 2) & 0x03FF_FFFF)
}
#[inline]
const fn jr(rs: u32) -> u32 {
    ((rs & 31) << 21) | 0x08
}
#[inline]
const fn lw(rt: u32, off: i16, rs: u32) -> u32 {
    (0x23 << 26) | ((rs & 31) << 21) | ((rt & 31) << 16) | ((off as u16) as u32)
}
#[inline]
const fn sw(rt: u32, off: i16, rs: u32) -> u32 {
    (0x2B << 26) | ((rs & 31) << 21) | ((rt & 31) << 16) | ((off as u16) as u32)
}
#[inline]
const fn ld(rt: u32, off: i16, rs: u32) -> u32 {
    (0x37 << 26) | ((rs & 31) << 21) | ((rt & 31) << 16) | ((off as u16) as u32)
}
#[inline]
const fn sd(rt: u32, off: i16, rs: u32) -> u32 {
    (0x3F << 26) | ((rs & 31) << 21) | ((rt & 31) << 16) | ((off as u16) as u32)
}
#[inline]
const fn lq(rt: u32, off: i16, rs: u32) -> u32 {
    (0x1E << 26) | ((rs & 31) << 21) | ((rt & 31) << 16) | ((off as u16) as u32)
}
#[inline]
const fn sq(rt: u32, off: i16, rs: u32) -> u32 {
    (0x1F << 26) | ((rs & 31) << 21) | ((rt & 31) << 16) | ((off as u16) as u32)
}

// MMI (`opcode = 0x1C`)
#[inline]
const fn mmi_op(rs: u32, rt: u32, rd: u32, shamt: u32, funct: u32) -> u32 {
    (0x1C << 26)
        | ((rs & 31) << 21)
        | ((rt & 31) << 16)
        | ((rd & 31) << 11)
        | ((shamt & 31) << 6)
        | (funct & 63)
}
#[inline]
const fn paddw(rd: u32, rs: u32, rt: u32) -> u32 {
    mmi_op(rs, rt, rd, 0x00, 0x08) // MMI0 0x00
}
#[inline]
const fn pmaxw(rd: u32, rs: u32, rt: u32) -> u32 {
    mmi_op(rs, rt, rd, 0x03, 0x08) // MMI0 0x03
}
#[inline]
const fn psubh(rd: u32, rs: u32, rt: u32) -> u32 {
    mmi_op(rs, rt, rd, 0x05, 0x08) // MMI0 0x05
}
#[inline]
const fn pminw(rd: u32, rs: u32, rt: u32) -> u32 {
    mmi_op(rs, rt, rd, 0x03, 0x28) // MMI1 0x03
}
#[inline]
const fn pand(rd: u32, rs: u32, rt: u32) -> u32 {
    mmi_op(rs, rt, rd, 0x12, 0x09) // MMI2 0x12
}
#[inline]
const fn pxor(rd: u32, rs: u32, rt: u32) -> u32 {
    mmi_op(rs, rt, rd, 0x13, 0x09) // MMI2 0x13
}
#[inline]
const fn pexcw(rd: u32, rt: u32) -> u32 {
    mmi_op(0, rt, rd, 0x1E, 0x29) // MMI3 0x1E
}
#[inline]
const fn psllw(rd: u32, rt: u32, sa: u32) -> u32 {
    mmi_op(0, rt, rd, sa, 0x3C)
}
#[inline]
const fn psrlw(rd: u32, rt: u32, sa: u32) -> u32 {
    mmi_op(0, rt, rd, sa, 0x3E)
}

// COP1 (`opcode = 0x11`, `LWC1 = 0x31`, `SWC1 = 0x39`)
#[inline]
const fn lwc1(ft: u32, off: i16, rs: u32) -> u32 {
    (0x31 << 26) | ((rs & 31) << 21) | ((ft & 31) << 16) | ((off as u16) as u32)
}
#[inline]
const fn swc1(ft: u32, off: i16, rs: u32) -> u32 {
    (0x39 << 26) | ((rs & 31) << 21) | ((ft & 31) << 16) | ((off as u16) as u32)
}
#[inline]
const fn mfc1(rt: u32, fs: u32) -> u32 {
    (0x11 << 26) | ((rt & 31) << 16) | ((fs & 31) << 11)
}
#[inline]
const fn cop1_s(ft: u32, fs: u32, fd: u32, funct: u32) -> u32 {
    (0x11 << 26)
        | (0x10 << 21)
        | ((ft & 31) << 16)
        | ((fs & 31) << 11)
        | ((fd & 31) << 6)
        | (funct & 63)
}
#[inline]
const fn add_s(fd: u32, fs: u32, ft: u32) -> u32 {
    cop1_s(ft, fs, fd, 0x00)
}
#[inline]
const fn sub_s(fd: u32, fs: u32, ft: u32) -> u32 {
    cop1_s(ft, fs, fd, 0x01)
}
#[inline]
const fn mul_s(fd: u32, fs: u32, ft: u32) -> u32 {
    cop1_s(ft, fs, fd, 0x02)
}
#[inline]
const fn adda_s(fs: u32, ft: u32) -> u32 {
    cop1_s(ft, fs, 0, 0x18)
}
#[inline]
const fn madd_s(fd: u32, fs: u32, ft: u32) -> u32 {
    cop1_s(ft, fs, fd, 0x1C)
}
#[inline]
const fn cvt_w_s(fd: u32, fs: u32) -> u32 {
    cop1_s(0, fs, fd, 0x24)
}
#[inline]
const fn max_s(fd: u32, fs: u32, ft: u32) -> u32 {
    cop1_s(ft, fs, fd, 0x28)
}
#[inline]
const fn min_s(fd: u32, fs: u32, ft: u32) -> u32 {
    cop1_s(ft, fs, fd, 0x29)
}
#[inline]
const fn c_lt_s(fs: u32, ft: u32) -> u32 {
    cop1_s(ft, fs, 0, 0x34)
}
#[inline]
const fn bc1t(off: i16) -> u32 {
    (0x11 << 26) | (0x08 << 21) | (0x01 << 16) | ((off as u16) as u32)
}

// COP2 (`VU0` macro + `CFC2`)
#[inline]
const fn lqc2(vt: u32, off: i16, rs: u32) -> u32 {
    (0x36 << 26) | ((rs & 31) << 21) | ((vt & 31) << 16) | ((off as u16) as u32)
}
#[inline]
const fn sqc2(vt: u32, off: i16, rs: u32) -> u32 {
    (0x3E << 26) | ((rs & 31) << 21) | ((vt & 31) << 16) | ((off as u16) as u32)
}
#[inline]
const fn cfc2(rt: u32, rd: u32) -> u32 {
    (0x12 << 26) | (0x02 << 21) | ((rt & 31) << 16) | ((rd & 31) << 11)
}
#[inline]
const fn cop2_macro(dest: u32, ft: u32, fs: u32, fd: u32, funct: u32) -> u32 {
    (0x12 << 26)
        | (1 << 25)
        | ((dest & 0xF) << 21)
        | ((ft & 31) << 16)
        | ((fs & 31) << 11)
        | ((fd & 31) << 6)
        | (funct & 63)
}

// VU1 micro-instruction encoders
const VU_UPPER_NOP: u32 = 0x0000_02FF;
const VU_UPPER_NOP_E: u32 = 0x4000_02FF;
const VU_LOWER_NOP: u32 = 0x8000_033C;
#[inline]
const fn vu_lq(ft: u32, imm11: i16, is: u32) -> u32 {
    (0xF << 21) | ((ft & 31) << 16) | ((is & 31) << 11) | ((imm11 as u16 as u32) & 0x7FF)
}
#[inline]
const fn vu_sq(fs: u32, imm11: i16, it: u32) -> u32 {
    (1 << 25)
        | (0xF << 21)
        | ((it & 31) << 16)
        | ((fs & 31) << 11)
        | ((imm11 as u16 as u32) & 0x7FF)
}
#[inline]
const fn vu_iaddiu(it: u32, is: u32, imm15: u32) -> u32 {
    // VU Lower Type 7/8/9 op7 = 0x08 (`IADDIU it, is, imm15`).
    (0x08 << 25)
        | (((imm15 >> 11) & 0xF) << 21)
        | ((it & 31) << 16)
        | ((is & 31) << 11)
        | (imm15 & 0x7FF)
}
#[inline]
const fn vu_isubiu(it: u32, is: u32, imm15: u32) -> u32 {
    // VU Lower Type 7/8/9 op7 = 0x09 (`ISUBIU it, is, imm15`).
    (0x09 << 25)
        | (((imm15 >> 11) & 0xF) << 21)
        | ((it & 31) << 16)
        | ((is & 31) << 11)
        | (imm15 & 0x7FF)
}
#[inline]
const fn vu_ibne(it: u32, is: u32, imm11: i16) -> u32 {
    (0x29 << 25) | ((it & 31) << 16) | ((is & 31) << 11) | ((imm11 as u16 as u32) & 0x7FF)
}
#[inline]
const fn vu_add(fd: u32, fs: u32, ft: u32) -> u32 {
    (0xF << 21) | ((ft & 31) << 16) | ((fs & 31) << 11) | ((fd & 31) << 6) | 0x28
}
#[inline]
const fn vu_mul(fd: u32, fs: u32, ft: u32) -> u32 {
    (0xF << 21) | ((ft & 31) << 16) | ((fs & 31) << 11) | ((fd & 31) << 6) | 0x2A
}

/// Emit `SD $s0, 0($s7)` and HLE `Exit(0)` (`$a0 = 0`, `$v1 = 4`, `syscall`).
fn emit_store_checksum_and_exit(code: &mut Vec<u32>, checksum_reg: u32) {
    code.push(lui(23, (CHECKSUM_ADDR >> 16) as u16)); // $s7 = 0x0018_0000
    code.push(sd(checksum_reg, 0, 23));
    code.push(addiu(4, 0, 0)); // $a0 = 0
    code.push(addiu(3, 0, 0x04)); // $v1 = Exit
    code.push(0x0000_000C); // syscall
}

/// Wrap `code` into a minimal valid MIPS ELF32 loaded at [`ENTRY_VADDR`].
fn wrap_mips_elf32(code: &[u32]) -> Vec<u8> {
    let mut payload = Vec::with_capacity(code.len() * 4);
    for &w in code {
        payload.extend_from_slice(&w.to_le_bytes());
    }
    let filesz = payload.len() as u32;
    let memsz = filesz + 64;
    let phoff = 52u32;
    let data_off = 128u32;
    let mut elf = vec![0u8; (data_off + filesz) as usize];
    elf[0..4].copy_from_slice(&[0x7F, b'E', b'L', b'F']);
    elf[4] = 1; // ELFCLASS32
    elf[5] = 1; // ELFDATA2LSB
    elf[6] = 1; // EV_CURRENT
    elf[16..18].copy_from_slice(&2u16.to_le_bytes()); // ET_EXEC
    elf[18..20].copy_from_slice(&8u16.to_le_bytes()); // EM_MIPS
    elf[20..24].copy_from_slice(&1u32.to_le_bytes());
    elf[24..28].copy_from_slice(&ENTRY_VADDR.to_le_bytes());
    elf[28..32].copy_from_slice(&phoff.to_le_bytes());
    elf[40..42].copy_from_slice(&52u16.to_le_bytes());
    elf[42..44].copy_from_slice(&32u16.to_le_bytes());
    elf[44..46].copy_from_slice(&1u16.to_le_bytes());
    let ph = &mut elf[52..84];
    ph[0..4].copy_from_slice(&1u32.to_le_bytes()); // PT_LOAD
    ph[4..8].copy_from_slice(&data_off.to_le_bytes());
    ph[8..12].copy_from_slice(&ENTRY_VADDR.to_le_bytes());
    ph[12..16].copy_from_slice(&ENTRY_VADDR.to_le_bytes());
    ph[16..20].copy_from_slice(&filesz.to_le_bytes());
    ph[20..24].copy_from_slice(&memsz.to_le_bytes());
    ph[24..28].copy_from_slice(&7u32.to_le_bytes()); // PF_R|PF_W|PF_X
    ph[28..32].copy_from_slice(&16u32.to_le_bytes());
    elf[data_off as usize..].copy_from_slice(&payload);
    elf
}

/// Kernel 1: `scalar_alu_branch` — ALU, shifts, `MULT`/`MFLO`, 64-bit `DADDU`/`DSLL`,
/// data-dependent conditional branches, and `JAL` / `JR $ra` subroutine calls.
fn build_scalar_alu_branch_kernel() -> BuiltKernel {
    // Registers:
    // $s0 (16) = 64-bit checksum accumulator
    // $s1 (17) = outer loop counter (loaded from ITERS_ADDR)
    // $s2 (18) = state A
    // $s3 (19) = state B
    // $s4 (20) = constant multiplier 0x9E37
    // $t0..$t4 (8..12) = temporaries
    let mut code = Vec::with_capacity(96);
    code.push(lui(8, (ITERS_ADDR >> 16) as u16));
    code.push(lw(17, (ITERS_ADDR & 0xFFFF) as i16, 8)); // $s1 = iters
    code.push(lui(16, 0x1357));
    code.push(ori(16, 16, 0x9BDF)); // $s0 = seed
    code.push(lui(18, 0x2468));
    code.push(ori(18, 18, 0xACE1)); // $s2 = state A
    code.push(lui(19, 0x0F1E));
    code.push(ori(19, 19, 0x2D3C)); // $s3 = state B
    code.push(ori(20, 0, 0x9E37)); // $s4 = mult const

    // Reserve placeholder for JAL target patch
    let main_loop = code.len();
    code.push(addu(8, 18, 19)); // $t0 = A + B
    code.push(sll(9, 18, 5));
    code.push(srl(10, 19, 3));
    code.push(xor(8, 8, 9));
    code.push(xor(8, 8, 10));
    code.push(mult(11, 8, 20)); // $t3 = lo($t0 * 0x9E37)
    code.push(mflo(11));
    code.push(andi(12, 11, 1)); // data-dependent branch parity bit
    let branch_idx = code.len();
    code.push(0); // placeholder: beq $t4, $zero, else_branch
    code.push(addu(18, 18, 11)); // delay slot: A += prod
                                 // then-path:
    code.push(subu(19, 19, 8));
    code.push(xor(19, 19, 11));
    let skip_else_idx = code.len();
    code.push(0); // placeholder: beq $zero, $zero, after_branch
    code.push(0); // nop
                  // else-path:
    let else_lbl = code.len();
    code.push(slt(12, 18, 19));
    code.push(addu(19, 19, 8));
    code.push(ori(19, 19, 1));
    code.push(xor(19, 19, 12));
    let after_branch = code.len();
    // Call leaf mixer subroutine (exercises direct block linking + inline JR $ra L1 LUT):
    let jal_idx = code.len();
    code.push(0); // placeholder: jal mix_fn
    code.push(addu(4, 18, 19)); // delay slot: $a0 = A + B
                                // Fold 64-bit result into $s0:
    code.push(dsll(9, 2, 13)); // $t1 = ($v0 << 13)
    code.push(dsrl(10, 16, 7)); // $t2 = ($s0 >> 7)
    code.push(daddu(16, 16, 9));
    code.push(xor(16, 16, 10));
    code.push(addiu(17, 17, -1));
    code.push(bne(
        17,
        0,
        (main_loop as i32 - code.len() as i32 - 1) as i16,
    ));
    code.push(0); // delay slot

    emit_store_checksum_and_exit(&mut code, 16);

    // Leaf subroutine `mix_fn`: $v0 = ($a0 ^ ($a0 >> 11)) + ($a0 << 3)
    let mix_fn = code.len();
    code.push(srl(8, 4, 11));
    code.push(xor(2, 4, 8));
    code.push(sll(9, 2, 3));
    code.push(jr(31)); // jr $ra
    code.push(addu(2, 2, 9)); // delay slot

    code[branch_idx] = beq(12, 0, (else_lbl as i32 - branch_idx as i32 - 1) as i16);
    code[skip_else_idx] = beq(
        0,
        0,
        (after_branch as i32 - skip_else_idx as i32 - 1) as i16,
    );
    code[jal_idx] = jal(ENTRY_VADDR + (mix_fn as u32) * 4);

    BuiltKernel {
        elf: wrap_mips_elf32(&code),
        ram_blobs: Vec::new(),
    }
}

/// Kernel 2: `mmi_simd_128` — 128-bit EE `MMI` vector loop (`SSE2`/`SSE4.1`/`AVX2` dispatched)
/// over 64 quadwords (`1 KiB` L1-resident) with final 64-bit reduction.
fn build_mmi_simd_128_kernel() -> BuiltKernel {
    const QWC_COUNT: u32 = 64;
    let mut seed_words = Vec::with_capacity((QWC_COUNT as usize) * 4);
    let mut x = 0x1234_5678u32;
    for _ in 0..(QWC_COUNT * 4) {
        x = x.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        seed_words.push(x);
    }

    // Registers:
    // $s0 (16) = outer loop counter
    // $s1 (17) = buffer base (BUF_A_ADDR)
    // $s2 (18) = end pointer (BUF_A_ADDR + 64*16)
    // $t0 (8)  = current pointer
    // $t1..$t5 (9..13) = 128-bit vector accumulators/operands
    let mut code = Vec::with_capacity(96);
    code.push(lui(8, (ITERS_ADDR >> 16) as u16));
    code.push(lw(16, (ITERS_ADDR & 0xFFFF) as i16, 8)); // $s0 = iters
    code.push(lui(17, (BUF_A_ADDR >> 16) as u16));
    code.push(addiu(18, 17, (QWC_COUNT * 16) as i16));
    code.push(lq(9, 0, 17)); // $t1 = initial acc
    code.push(lq(10, 16, 17)); // $t2 = initial mask/bias

    let outer = code.len();
    code.push(addu(8, 17, 0)); // $t0 = ptr = base
    let inner = code.len();
    code.push(lq(11, 0, 8)); // $t3 = mem[ptr]
    code.push(lq(12, 16, 8)); // $t4 = mem[ptr+16]
    code.push(paddw(13, 11, 12)); // $t5 = paddw($t3, $t4)
    code.push(psubh(13, 13, 10)); // $t5 = psubh($t5, $t2)
    code.push(pmaxw(11, 13, 11)); // $t3 = pmaxw($t5, $t3)
    code.push(pminw(12, 13, 12)); // $t4 = pminw($t5, $t4)
    code.push(pexcw(13, 11)); // $t5 = pexcw($t3)
    code.push(psllw(11, 12, 3)); // $t3 = psllw($t4, 3)
    code.push(psrlw(12, 13, 5)); // $t4 = psrlw($t5, 5)
    code.push(pxor(9, 9, 11)); // $t1 ^= $t3
    code.push(paddw(9, 9, 12)); // $t1 += $t4
    code.push(pand(13, 9, 10)); // $t5 = $t1 & $t2
    code.push(pxor(13, 13, 12)); // $t5 ^= $t4
    code.push(sq(13, 0, 8)); // mem[ptr] = $t5
    code.push(addiu(8, 8, 32)); // ptr += 32 (2 QWCs per step)
    code.push(bne(8, 18, (inner as i32 - code.len() as i32 - 1) as i16));
    code.push(0);

    code.push(addiu(16, 16, -1));
    code.push(bne(16, 0, (outer as i32 - code.len() as i32 - 1) as i16));
    code.push(0);

    // Reduce all 64 QWCs (128 u64s) + $t1 into 64-bit checksum in $s3 (19):
    code.push(sq(9, 0, 17)); // include final $t1
    code.push(addu(19, 0, 0));
    code.push(addu(8, 17, 0));
    let reduce = code.len();
    code.push(ld(11, 0, 8));
    code.push(ld(12, 8, 8));
    code.push(daddu(19, 19, 11));
    code.push(dsll(13, 12, 7));
    code.push(xor(19, 19, 13));
    code.push(addiu(8, 8, 16));
    code.push(bne(8, 18, (reduce as i32 - code.len() as i32 - 1) as i16));
    code.push(0);

    emit_store_checksum_and_exit(&mut code, 19);

    BuiltKernel {
        elf: wrap_mips_elf32(&code),
        ram_blobs: vec![(BUF_A_ADDR, seed_words)],
    }
}

/// Kernel 3: `cop1_fpu` — sustained COP1 single-precision FPU pipeline (`LWC1`/`ADD.S`/`SUB.S`/
/// `MUL.S`/`ADDA.S`/`MADD.S`/`MAX.S`/`MIN.S`/`CVT.W.S`/`C.LT.S`/`BC1T`/`SWC1`) over 64 bounded
/// finite floats so both `Exact` and `FastHostClamp` stay strictly in finite normal range.
fn build_cop1_fpu_kernel() -> BuiltKernel {
    const FLOAT_COUNT: u32 = 64;
    let mut seed_words = Vec::with_capacity((FLOAT_COUNT as usize) + 8);
    // 64 bounded dyadic floats in [0.25, 1.75] (exact IEEE & PS2 f32 representations):
    for i in 0..FLOAT_COUNT {
        let v = 0.25f32 + ((i & 15) as f32) * 0.09375f32;
        seed_words.push(v.to_bits());
    }
    // Constants placed at BUF_A_ADDR + 256..272:
    let consts_addr_off: i16 = (FLOAT_COUNT * 4) as i16;
    seed_words.push(0.5f32.to_bits()); // +0:  c_half  = 0.5
    seed_words.push(0.25f32.to_bits()); // +4:  c_qtr   = 0.25
    seed_words.push(2.0f32.to_bits()); // +8:  c_two   = 2.0
    seed_words.push(0.125f32.to_bits()); // +12: c_min   = 0.125
    seed_words.push(1.5f32.to_bits()); // +16: c_thresh = 1.5

    // Registers:
    // $s0 (16) = outer loop counter
    // $s1 (17) = buffer base (BUF_A_ADDR)
    // $s2 (18) = end pointer (BUF_A_ADDR + 64*4)
    // $s3 (19) = 64-bit integer checksum accumulator
    // $f20..$f24 = constants
    let mut code = Vec::with_capacity(96);
    code.push(lui(8, (ITERS_ADDR >> 16) as u16));
    code.push(lw(16, (ITERS_ADDR & 0xFFFF) as i16, 8));
    code.push(lui(17, (BUF_A_ADDR >> 16) as u16));
    code.push(addiu(18, 17, (FLOAT_COUNT * 4) as i16));
    code.push(addu(19, 0, 0));
    code.push(lwc1(20, consts_addr_off, 17)); // $f20 = 0.5
    code.push(lwc1(21, consts_addr_off + 4, 17)); // $f21 = 0.25
    code.push(lwc1(22, consts_addr_off + 8, 17)); // $f22 = 2.0
    code.push(lwc1(23, consts_addr_off + 12, 17)); // $f23 = 0.125
    code.push(lwc1(24, consts_addr_off + 16, 17)); // $f24 = 1.5

    let outer = code.len();
    code.push(addu(8, 17, 0)); // $t0 = ptr
    let inner = code.len();
    code.push(lwc1(0, 0, 8)); // $f0 = a
    code.push(lwc1(1, 4, 8)); // $f1 = b
    code.push(mul_s(2, 0, 20)); // $f2 = a * 0.5
    code.push(add_s(3, 2, 21)); // $f3 = a * 0.5 + 0.25
    code.push(adda_s(1, 21)); // FACC = b + 0.25
    code.push(madd_s(4, 3, 20)); // $f4 = (b + 0.25) + $f3 * 0.5
    code.push(sub_s(5, 4, 23)); // $f5 = $f4 - 0.125
    code.push(min_s(5, 5, 22)); // $f5 = min($f5, 2.0)
    code.push(max_s(5, 5, 23)); // $f5 = max($f5, 0.125)
    code.push(c_lt_s(5, 24)); // cond = ($f5 < 1.5)
    let bc1t_idx = code.len();
    code.push(0); // placeholder: bc1t skip_scale
    code.push(0); // nop
    code.push(mul_s(5, 5, 20)); // if >= 1.5: $f5 *= 0.5
    let skip_scale = code.len();
    code.push(swc1(5, 0, 8)); // store updated float
    code.push(cvt_w_s(6, 5)); // $f6 = int($f5)
    code.push(mfc1(9, 6)); // $t1 = int bits
    code.push(mfc1(10, 5)); // $t2 = raw f32 bits
    code.push(daddu(19, 19, 10));
    code.push(xor(19, 19, 9));
    code.push(addiu(8, 8, 8)); // advance 2 floats
    code.push(bne(8, 18, (inner as i32 - code.len() as i32 - 1) as i16));
    code.push(0);

    code.push(addiu(16, 16, -1));
    code.push(bne(16, 0, (outer as i32 - code.len() as i32 - 1) as i16));
    code.push(0);

    code[bc1t_idx] = bc1t((skip_scale as i32 - bc1t_idx as i32 - 1) as i16);
    emit_store_checksum_and_exit(&mut code, 19);

    BuiltKernel {
        elf: wrap_mips_elf32(&code),
        ram_blobs: vec![(BUF_A_ADDR, seed_words)],
    }
}

/// Kernel 4: `cop2_vu0_vu1_micro` — exercises EE `COP2` VU0 macro (`LQC2`/`VADD`/`VMUL`/`VSUB`/`SQC2`)
/// alongside sustained `VU1` microprogram execution (`DMAC D1 -> VIF1 MSCAL 0 -> VU1` + `CFC2 $29` sync).
fn build_cop2_vu0_vu1_micro_kernel() -> BuiltKernel {
    const VU1_LOOP_ITERS: u32 = 32;
    const COP2_INNER_ITERS: u16 = 24;

    // 1. One-time INIT DMA packet at VU1_INIT_PKT_ADDR:
    //    MPG (12 LIWs at VU1 Micro PC 0) + UNPACK 5 vectors at VU1 Data QWC 0..5.
    //    Microprogram transforms vf05 over VU1_LOOP_ITERS FMAC steps and stores result to QWC 5
    //    (at 0x1100_C050 in EE VU1 Data Mem), ending cleanly with E-bit (no GS XGKICK needed).
    let mut init_words: Vec<u32> = Vec::new();
    init_words.push((0x4A << 24) | (12 << 16)); // MPG num=12, addr=0
    let vu_prog: [(u32, u32); 12] = [
        (vu_lq(1, 0, 0), VU_UPPER_NOP),
        (vu_lq(2, 1, 0), VU_UPPER_NOP),
        (vu_lq(3, 2, 0), VU_UPPER_NOP),
        (vu_lq(4, 3, 0), VU_UPPER_NOP),
        (vu_lq(5, 4, 0), VU_UPPER_NOP),
        (vu_iaddiu(1, 0, VU1_LOOP_ITERS), VU_UPPER_NOP),
        (vu_isubiu(1, 1, 1), vu_mul(6, 1, 5)),
        (VU_LOWER_NOP, vu_add(6, 6, 2)),
        (vu_ibne(1, 0, -3), vu_mul(7, 3, 6)),
        (VU_LOWER_NOP, vu_add(5, 7, 4)),
        (vu_sq(5, 5, 0), VU_UPPER_NOP_E),
        (VU_LOWER_NOP, VU_UPPER_NOP),
    ];
    for &(lo, hi) in &vu_prog {
        init_words.push(lo);
        init_words.push(hi);
    }
    init_words.push((0x01 << 24) | 0x0101); // STCYCL 1,1
    init_words.push((0x6C << 24) | (5 << 16)); // UNPACK V4-32 num=5, addr=0
    for &v in &[
        [0.5f32, 0.5, 0.5, 0.5],
        [0.25f32, 0.5, 0.75, 1.0],
        [0.75f32, 0.75, 0.75, 0.75],
        [0.125f32, 0.25, 0.375, 0.5],
        [1.0f32, 1.25, 1.5, 1.75],
    ] {
        for lane in v {
            init_words.push(lane.to_bits());
        }
    }
    while !init_words.len().is_multiple_of(4) {
        init_words.push(0);
    }
    let init_qwc = (init_words.len() / 4) as u16;

    // 2. Per-iteration 1-QWC kick packet at VU1_KICK_PKT_ADDR: [FLUSH, NOP, NOP, MSCAL 0]
    let kick_words: Vec<u32> = vec![0x11 << 24, 0, 0, 0x14 << 24];

    // 3. Initial VU0 macro vectors at BUF_A_ADDR (4 QWCs):
    let mut vu0_vecs: Vec<u32> = Vec::with_capacity(16);
    for &v in &[
        [0.5f32, 0.5, 0.5, 0.5],
        [0.25f32, 0.375, 0.5, 0.625],
        [1.0f32, 1.125, 1.25, 1.375],
        [0.125f32, 0.125, 0.125, 0.125],
    ] {
        for lane in v {
            vu0_vecs.push(lane.to_bits());
        }
    }

    // Registers:
    // $s0 (16) = outer loop counter
    // $s1 (17) = 0x1000_9000 (D1 base)
    // $s2 (18) = BUF_A_ADDR (VU0 macro vectors)
    // $s3 (19) = 0x1100_C050 (VU1 data output QWC 5)
    // $s4 (20) = 64-bit checksum
    let mut code = Vec::with_capacity(112);
    code.push(lui(8, (ITERS_ADDR >> 16) as u16));
    code.push(lw(16, (ITERS_ADDR & 0xFFFF) as i16, 8)); // $s0 = iters
    code.push(lui(17, 0x1000));
    code.push(ori(17, 17, 0x9000)); // $s1 = D1 base
    code.push(lui(18, (BUF_A_ADDR >> 16) as u16)); // $s2 = BUF_A_ADDR
    code.push(lui(19, 0x1100));
    code.push(ori(19, 19, 0xC050)); // $s3 = VU1 Data QWC 5
    code.push(ori(20, 0, 0x2468)); // $s4 = checksum seed

    // Skip one-time MPG upload when INIT_DONE_ADDR != 0 (avoids bumping vu1_code_epoch in timed runs):
    code.push(lui(8, (INIT_DONE_ADDR >> 16) as u16));
    code.push(lw(9, (INIT_DONE_ADDR & 0xFFFF) as i16, 8));
    let skip_init_idx = code.len();
    code.push(0); // placeholder: bne $t1, $zero, after_init
    code.push(0);

    // Enable DMAC (D_CTRL.DMAE = 1) and run INIT D1 packet:
    code.push(ori(9, 0, 1));
    code.push(lui(10, 0x1000));
    code.push(ori(10, 10, 0xE000));
    code.push(sw(9, 0, 10)); // D_CTRL = 1
    code.push(lui(9, (VU1_INIT_PKT_ADDR >> 16) as u16));
    code.push(sw(9, 0x10, 17)); // D1_MADR
    code.push(ori(9, 0, init_qwc));
    code.push(sw(9, 0x20, 17)); // D1_QWC
    code.push(ori(9, 0, 0x0101)); // DIR=1 | STR=1
    code.push(sw(9, 0x00, 17)); // D1_CHCR
    let wait_init = code.len();
    code.push(lw(9, 0x00, 17));
    code.push(andi(9, 9, 0x0100));
    code.push(bne(9, 0, (wait_init as i32 - code.len() as i32 - 1) as i16));
    code.push(0);
    code.push(ori(9, 0, 1));
    code.push(sw(9, (INIT_DONE_ADDR & 0xFFFF) as i16, 8)); // mark INIT_DONE = 1

    let after_init = code.len();
    // Preload VU0 macro constants vf01..vf04:
    code.push(lqc2(1, 0, 18)); // vf01 = [0.5..]
    code.push(lqc2(2, 16, 18)); // vf02 = [0.25..]
    code.push(lqc2(3, 32, 18)); // vf03 = [1.0..]
    code.push(lqc2(4, 48, 18)); // vf04 = [0.125..]

    // Main loop: kick VU1 MSCAL 0, run COP2 VU0 macro math, wait VU1 VPU-STAT, fold outputs
    let main_loop = code.len();
    code.push(lui(9, (VU1_KICK_PKT_ADDR >> 16) as u16));
    code.push(sw(9, 0x10, 17)); // D1_MADR = kick packet
    code.push(ori(9, 0, 1));
    code.push(sw(9, 0x20, 17)); // D1_QWC = 1
    code.push(ori(9, 0, 0x0101));
    code.push(sw(9, 0x00, 17)); // D1_CHCR = DIR|STR

    // EE COP2 VU0 Macro inner loop (`COP2_INNER_ITERS` x 6 vector ops, overlapping VU1 execution
    // so launch overhead is amortized and both VU0 macro and VU1 micro sustain ~30M cycles):
    code.push(ori(12, 0, COP2_INNER_ITERS));
    let cop2_loop = code.len();
    code.push(cop2_macro(0xF, 3, 1, 5, 0x2A)); // VMUL.xyzw vf05, vf01, vf03
    code.push(cop2_macro(0xF, 2, 5, 5, 0x28)); // VADD.xyzw vf05, vf05, vf02
    code.push(cop2_macro(0xF, 4, 5, 6, 0x2C)); // VSUB.xyzw vf06, vf05, vf04
    code.push(cop2_macro(0xF, 1, 6, 6, 0x2A)); // VMUL.xyzw vf06, vf06, vf01
    code.push(cop2_macro(0xF, 2, 6, 3, 0x28)); // VADD.xyzw vf03, vf06, vf02
    code.push(sqc2(3, 32, 18)); // store updated vf03 to BUF_A + 32
    code.push(addiu(12, 12, -1));
    code.push(bne(
        12,
        0,
        (cop2_loop as i32 - code.len() as i32 - 1) as i16,
    ));
    code.push(0);

    // Wait for D1 + VU1 completion (`CFC2 $t1, $29` VPU-STAT bit 8):
    let wait_d1 = code.len();
    code.push(lw(9, 0x00, 17));
    code.push(andi(9, 9, 0x0100));
    code.push(bne(9, 0, (wait_d1 as i32 - code.len() as i32 - 1) as i16));
    code.push(0);
    let wait_vu1 = code.len();
    code.push(cfc2(9, 29));
    code.push(andi(9, 9, 0x0100));
    code.push(bne(9, 0, (wait_vu1 as i32 - code.len() as i32 - 1) as i16));
    code.push(0);

    // Fold VU0 output (BUF_A + 32) and VU1 output (0x1100_C050) into 64-bit checksum:
    code.push(ld(10, 32, 18));
    code.push(lw(11, 0, 19));
    code.push(daddu(20, 20, 10));
    code.push(xor(20, 20, 11));

    code.push(addiu(16, 16, -1));
    code.push(bne(
        16,
        0,
        (main_loop as i32 - code.len() as i32 - 1) as i16,
    ));
    code.push(0);

    code[skip_init_idx] = bne(9, 0, (after_init as i32 - skip_init_idx as i32 - 1) as i16);
    emit_store_checksum_and_exit(&mut code, 20);

    BuiltKernel {
        elf: wrap_mips_elf32(&code),
        ram_blobs: vec![
            (VU1_INIT_PKT_ADDR, init_words),
            (VU1_KICK_PKT_ADDR, kick_words),
            (BUF_A_ADDR, vu0_vecs),
        ],
    }
}

/// Kernel 5: `mmio_poll_rdram_stream` — 16 KiB Fastmem RDRAM copy/accumulate (`LD`/`SD`/`LQ`/`SQ`)
/// interleaved with periodic non-idle EE MMIO status reads (`INTC_STAT`, `INTC_MASK`, `D1_CHCR`,
/// `T0_MODE`) with `enable_idle_skip = false`.
fn build_mmio_poll_rdram_stream_kernel() -> BuiltKernel {
    const STREAM_BYTES: u32 = 16 * 1024;
    let mut seed_words = Vec::with_capacity((STREAM_BYTES / 4) as usize);
    let mut x = 0xCAFE_BABEu32;
    for _ in 0..(STREAM_BYTES / 4) {
        x = x.wrapping_mul(2_147_483_629).wrapping_add(214_748_358);
        seed_words.push(x);
    }

    // Registers:
    // $s0 (16) = outer loop counter
    // $s1 (17) = BUF_A_ADDR (src 16 KiB)
    // $s2 (18) = BUF_B_ADDR (dst 16 KiB)
    // $s3 (19) = BUF_A_ADDR + 16 KiB (end)
    // $s4 (20) = 0x1000_0000 (MMIO base)
    // $s5 (21) = 64-bit checksum accumulator
    let mut code = Vec::with_capacity(96);
    code.push(lui(8, (ITERS_ADDR >> 16) as u16));
    code.push(lw(16, (ITERS_ADDR & 0xFFFF) as i16, 8));
    code.push(lui(17, (BUF_A_ADDR >> 16) as u16));
    code.push(lui(18, (BUF_B_ADDR >> 16) as u16));
    code.push(ori(18, 18, (BUF_B_ADDR & 0xFFFF) as u16));
    code.push(addu(19, 18, 0)); // BUF_A + 0x4000 == BUF_B
    code.push(lui(20, 0x1000)); // $s4 = 0x1000_0000
    code.push(ori(21, 0, 0x5A5A)); // $s5 = checksum seed

    // Pre-build MMIO addresses in $s6 (22) = 0x1000_F000 (INTC), $t7 (15) = 0x1000_9000 (D1):
    code.push(lui(22, 0x1000));
    code.push(ori(22, 22, 0xF000));
    code.push(lui(15, 0x1000));
    code.push(ori(15, 15, 0x9000));

    let outer = code.len();
    code.push(addu(8, 17, 0)); // $t0 = src
    code.push(addu(9, 18, 0)); // $t1 = dst
    let inner = code.len();
    // 64 bytes streamed per inner step (4 x 16 B via LQ/SQ + LD/SD mix) + 4 non-idle MMIO reads:
    code.push(lq(10, 0, 8));
    code.push(sq(10, 0, 9));
    code.push(lq(11, 16, 8));
    code.push(sq(11, 16, 9));
    code.push(ld(12, 32, 8));
    code.push(ld(13, 40, 8));
    code.push(sd(12, 32, 9));
    code.push(sd(13, 40, 9));
    code.push(ld(14, 48, 8));
    code.push(sd(14, 48, 9));
    code.push(daddu(21, 21, 12));
    code.push(xor(21, 21, 13));
    code.push(daddu(21, 21, 14));
    // Non-idle deterministic MMIO reads (traps fastmem & exercises hot-MMIO slow-read path):
    code.push(lw(10, 0x00, 22)); // INTC_STAT (0x1000_F000)
    code.push(lw(11, 0x10, 22)); // INTC_MASK (0x1000_F010)
    code.push(lw(12, 0x00, 15)); // D1_CHCR   (0x1000_9000)
    code.push(lw(13, 0x10, 20)); // T0_MODE   (0x1000_0010)
    code.push(xor(10, 10, 11));
    code.push(xor(12, 12, 13));
    code.push(xor(10, 10, 12));
    code.push(daddu(21, 21, 10));
    code.push(addiu(8, 8, 64));
    code.push(addiu(9, 9, 64));
    code.push(bne(8, 19, (inner as i32 - code.len() as i32 - 1) as i16));
    code.push(0);

    code.push(addiu(16, 16, -1));
    code.push(bne(16, 0, (outer as i32 - code.len() as i32 - 1) as i16));
    code.push(0);

    emit_store_checksum_and_exit(&mut code, 21);

    BuiltKernel {
        elf: wrap_mips_elf32(&code),
        ram_blobs: vec![(BUF_A_ADDR, seed_words)],
    }
}

fn build_kernel(id: EeKernelId) -> BuiltKernel {
    match id {
        EeKernelId::ScalarAluBranch => build_scalar_alu_branch_kernel(),
        EeKernelId::MmiSimd128 => build_mmi_simd_128_kernel(),
        EeKernelId::Cop1Fpu => build_cop1_fpu_kernel(),
        EeKernelId::Cop2Vu0Vu1Micro => build_cop2_vu0_vu1_micro_kernel(),
        EeKernelId::MmioPollRdramStream => build_mmio_poll_rdram_stream_kernel(),
    }
}

fn seed_kernel_data(bus: &mut Bus, ram_blobs: &[(u32, Vec<u32>)], iters: u32, init_done: u32) {
    for (base, words) in ram_blobs {
        for (i, &w) in words.iter().enumerate() {
            bus.write32(*base + (i as u32) * 4, w);
        }
    }
    bus.write32(ITERS_ADDR, iters);
    bus.write32(INIT_DONE_ADDR, init_done);
    bus.write64(CHECKSUM_ADDR, 0);
}

fn run_single_invocation_interp(
    entry_pc: u32,
    bus: &mut Bus,
    ram_blobs: &[(u32, Vec<u32>)],
    iters: u32,
    init_done: u32,
) -> Result<(u64, u64, f64), String> {
    let mut cpu = EeCpuState::new();
    cpu.pc = entry_pc;
    cpu.next_pc = entry_pc.wrapping_add(4);
    cpu.in_delay_slot = false;
    cpu.gpr[29] = ps2_common::Reg128::from_u64_pair(0x01FF_FFE0, 0);
    let mut hle = EeHleState::new();
    seed_kernel_data(bus, ram_blobs, iters, init_done);

    let t0 = Instant::now();
    let mut ee_cycles = 0u64;
    loop {
        if ee_cycles >= MAX_KERNEL_CYCLES {
            return Err("interpreter kernel hit MAX_KERNEL_CYCLES".to_owned());
        }
        let (ran, res) = cpu.run_batch_hle(bus, &mut hle, 65_536);
        ee_cycles = ee_cycles.saturating_add(u64::from(ran));
        match res {
            HleStepResult::Continue => {}
            HleStepResult::Exited(0) => break,
            other => return Err(format!("unexpected interpreter kernel stop: {other:?}")),
        }
    }
    let secs = t0.elapsed().as_secs_f64();
    let checksum = bus.read64(CHECKSUM_ADDR);
    Ok((ee_cycles, checksum, secs))
}

fn run_single_invocation_jit(
    entry_pc: u32,
    bus: &mut Bus,
    jit: &mut EeJit,
    ram_blobs: &[(u32, Vec<u32>)],
    iters: u32,
    init_done: u32,
) -> Result<(u64, u64, f64), String> {
    let mut cpu = EeCpuState::new();
    cpu.pc = entry_pc;
    cpu.next_pc = entry_pc.wrapping_add(4);
    cpu.in_delay_slot = false;
    cpu.gpr[29] = ps2_common::Reg128::from_u64_pair(0x01FF_FFE0, 0);
    let mut hle = EeHleState::new();
    seed_kernel_data(bus, ram_blobs, iters, init_done);

    let t0 = Instant::now();
    let mut ee_cycles = 0u64;
    loop {
        if ee_cycles >= MAX_KERNEL_CYCLES {
            return Err("JIT kernel hit MAX_KERNEL_CYCLES".to_owned());
        }
        let (ran, res) = jit.run_batch_hle(&mut cpu, bus, &mut hle, 65_536);
        ee_cycles = ee_cycles.saturating_add(u64::from(ran));
        match res {
            HleStepResult::Continue => {}
            HleStepResult::Exited(0) => break,
            other => return Err(format!("unexpected JIT kernel stop: {other:?}")),
        }
    }
    let secs = t0.elapsed().as_secs_f64();
    let checksum = bus.read64(CHECKSUM_ADDR);
    Ok((ee_cycles, checksum, secs))
}

/// Execute warmup + `runs` timed steady-state passes of a single kernel under `mode`.
///
/// Enforces:
/// - `enable_idle_skip = false` on all JIT runs.
/// - Warmup phase excluded from timing (executes both `init_done=0` and `init_done=1` paths plus
///   enough iterations to trigger hot-MMIO promotion and compile every block + VU1 program).
/// - `blocks_compiled_delta == 0` AND `vu1_programs_compiled_delta == 0` on EVERY timed run.
/// - Non-zero deterministic 64-bit checksum identical across every timed run.
pub fn run_ee_kernel_bench(
    kernel: EeKernelId,
    mode: KernelExecMode,
    timed_iters: u32,
    runs: usize,
) -> Result<EeKernelBenchResult, String> {
    let runs = runs.clamp(1, MAX_BENCH_RUNS);
    let built = build_kernel(kernel);
    let use_fastmem = matches!(mode, KernelExecMode::Jit { fastmem: true, .. });

    let mut bus = if use_fastmem {
        Bus::new_with_vmem(VmemConfig {
            enable_os_fastmem: true,
        })
    } else {
        Bus::new()
    };
    let mut init_cpu = EeCpuState::new();
    let loaded = load_elf32(&built.elf, &mut init_cpu, &mut bus)
        .map_err(|e| format!("kernel '{}' ELF load failed: {e}", kernel.name()))?;
    let entry_pc = loaded.entry_pc;

    let mut jit = match mode {
        KernelExecMode::Interpreter => None,
        KernelExecMode::Jit { fastmem, fpu_mode } => Some(
            EeJit::new(JitConfig {
                enable_fastmem: fastmem,
                fpu_mode,
                feature_clamp: None,
                enable_idle_skip: false,
            })
            .map_err(|e| format!("kernel '{}' JIT init failed: {e}", kernel.name()))?,
        ),
    };

    // Warmup phase (strictly excluded from timed runs):
    // Pass A (`init_done=0`) runs one-time VU1 MPG upload, hits BOTH arms of every data-dependent
    // branch, triggers hot-MMIO promotion, and spans >= 200 HBlanks. Pass B (`init_done=1`) then
    // runs up to `MAX_WARMUP_CONVERGENCE_PASSES` bounded rounds until 2 consecutive passes compile
    // zero new EE/VU1 blocks, guaranteeing every HBlank/VBlank phase alignment is warmed before
    // timed measurement starts.
    if let Some(ref mut j) = jit {
        const MAX_WARMUP_CONVERGENCE_PASSES: usize = 8;
        let warmup_a = kernel.jit_warmup_iters(timed_iters);
        let warmup_b = (warmup_a / 2).max(16);
        let _ = run_single_invocation_jit(entry_pc, &mut bus, j, &built.ram_blobs, warmup_a, 0)?;
        let mut clean_streak = 0usize;
        for _ in 0..MAX_WARMUP_CONVERGENCE_PASSES {
            let b0 = j.stats().blocks_compiled;
            let v0 = j.vu_stats().vu1_programs_compiled;
            let _ =
                run_single_invocation_jit(entry_pc, &mut bus, j, &built.ram_blobs, warmup_b, 1)?;
            if j.stats().blocks_compiled == b0 && j.vu_stats().vu1_programs_compiled == v0 {
                clean_streak += 1;
                if clean_streak >= 2 {
                    break;
                }
            } else {
                clean_streak = 0;
            }
        }
    } else {
        let _ = run_single_invocation_interp(entry_pc, &mut bus, &built.ram_blobs, 4, 0)?;
    }
    let warmup_blocks_compiled = jit.as_ref().map_or(0, |j| j.stats().blocks_compiled);

    let mut run_secs = Vec::with_capacity(runs);
    let mut ee_cycles_per_run = 0u64;
    let mut expected_checksum = 0u64;
    let mut max_timed_blocks_compiled_delta = 0u64;
    let mut max_timed_vu1_compiled_delta = 0u64;

    for run_idx in 0..runs {
        let blocks_before = jit.as_ref().map_or(0, |j| j.stats().blocks_compiled);
        let vu1_before = jit
            .as_ref()
            .map_or(0, |j| j.vu_stats().vu1_programs_compiled);

        let (cycles, checksum, secs) = if let Some(ref mut j) = jit {
            run_single_invocation_jit(entry_pc, &mut bus, j, &built.ram_blobs, timed_iters, 1)?
        } else {
            run_single_invocation_interp(entry_pc, &mut bus, &built.ram_blobs, timed_iters, 1)?
        };

        let blocks_delta = jit
            .as_ref()
            .map_or(0, |j| j.stats().blocks_compiled)
            .saturating_sub(blocks_before);
        let vu1_delta = jit
            .as_ref()
            .map_or(0, |j| j.vu_stats().vu1_programs_compiled)
            .saturating_sub(vu1_before);
        max_timed_blocks_compiled_delta = max_timed_blocks_compiled_delta.max(blocks_delta);
        max_timed_vu1_compiled_delta = max_timed_vu1_compiled_delta.max(vu1_delta);

        if blocks_delta != 0 {
            return Err(format!(
                "kernel '{}' ({}) compiled {blocks_delta} new EE blocks during timed run {} (expected 0; stats={:?})",
                kernel.name(),
                mode.label(),
                run_idx + 1,
                jit.as_ref().map(EeJit::stats)
            ));
        }
        if vu1_delta != 0 {
            return Err(format!(
                "kernel '{}' ({}) compiled {vu1_delta} new VU1 programs during timed run {} (expected 0)",
                kernel.name(),
                mode.label(),
                run_idx + 1
            ));
        }
        if checksum == 0 {
            return Err(format!(
                "kernel '{}' ({}) produced zero checksum (non-elidable invariant violated)",
                kernel.name(),
                mode.label()
            ));
        }
        if run_idx == 0 {
            ee_cycles_per_run = cycles;
            expected_checksum = checksum;
        } else {
            if checksum != expected_checksum {
                return Err(format!(
                    "kernel '{}' ({}) checksum drift on run {}: got 0x{checksum:016X}, expected 0x{expected_checksum:016X}",
                    kernel.name(),
                    mode.label(),
                    run_idx + 1
                ));
            }
            if cycles != ee_cycles_per_run {
                return Err(format!(
                    "kernel '{}' ({}) cycle drift on run {}: got {cycles}, expected {ee_cycles_per_run}",
                    kernel.name(),
                    mode.label(),
                    run_idx + 1
                ));
            }
        }
        run_secs.push(secs);
    }

    let mut sorted = run_secs.clone();
    sorted.sort_by(|a, b| a.total_cmp(b));
    let best_secs = sorted[0];
    let worst_secs = sorted[sorted.len() - 1];
    let median_secs = if sorted.len().is_multiple_of(2) {
        0.5 * (sorted[sorted.len() / 2 - 1] + sorted[sorted.len() / 2])
    } else {
        sorted[sorted.len() / 2]
    };
    let median_mcps = if median_secs > 0.0 {
        (ee_cycles_per_run as f64) / (median_secs * 1_000_000.0)
    } else {
        0.0
    };
    let best_mcps = if best_secs > 0.0 {
        (ee_cycles_per_run as f64) / (best_secs * 1_000_000.0)
    } else {
        0.0
    };
    let worst_mcps = if worst_secs > 0.0 {
        (ee_cycles_per_run as f64) / (worst_secs * 1_000_000.0)
    } else {
        0.0
    };
    let rt_ratio = median_mcps / EE_CLOCK_MHZ;
    let first_run_secs = run_secs[0];
    let last_run_secs = run_secs[run_secs.len() - 1];

    Ok(EeKernelBenchResult {
        kernel,
        mode,
        ee_cycles_per_run,
        checksum: expected_checksum,
        warmup_blocks_compiled,
        max_timed_blocks_compiled_delta,
        max_timed_vu1_compiled_delta,
        first_run_secs,
        last_run_secs,
        median_secs,
        median_mcps,
        best_mcps,
        worst_mcps,
        rt_ratio,
    })
}

/// CLI entrypoint for `ps2-autotest --bench-ee-kernels`.
pub fn run_bench_ee_kernels_cli(
    use_jit: bool,
    fastmem: bool,
    runs: usize,
) -> std::process::ExitCode {
    let runs = runs.clamp(1, MAX_BENCH_RUNS);
    let host_env = ps2_common::host_env::detect_host_env();
    let simd_label = HostCpuFeatures::detect().tier_label();
    let mode_desc = if use_jit {
        format!(
            "JIT (fastmem={}, idle_skip=off, SIMD={simd_label})",
            if fastmem { "on" } else { "off" }
        )
    } else {
        "Interpreter (idle_skip=off)".to_owned()
    };

    println!("=== PS2-AUTOTEST SUSTAINED EE KERNEL BENCHMARK ({mode_desc}) ===");
    println!("Host        : {}", host_env.format_compact_line());
    println!("Measured    : {runs} run(s) per kernel (warmup excluded, blocks_compiled_delta == 0 asserted)");
    println!(
        "| {:<22} | {:<21} | {:>13} | {:>9} | {:>12} | {:>7} | {:>10} | {:>10} | {:>7} | {:>18} |",
        "Kernel",
        "Mode",
        "EE Cycles",
        "Med Wall",
        "Med Mcyc/s",
        "x RT",
        "Best Mcyc",
        "Worst Mcyc",
        "Drift",
        "Checksum"
    );
    println!(
        "|{:-<24}|{:-<23}|{:-<15}|{:-<11}|{:-<14}|{:-<9}|{:-<12}|{:-<12}|{:-<9}|{:-<20}|",
        "", "", "", "", "", "", "", "", "", ""
    );

    let mut schedule: Vec<(EeKernelId, KernelExecMode)> = Vec::with_capacity(6);
    for &k in &EeKernelId::ALL {
        if use_jit {
            schedule.push((
                k,
                KernelExecMode::Jit {
                    fastmem,
                    fpu_mode: JitFpuMode::Exact,
                },
            ));
            if k == EeKernelId::Cop1Fpu {
                schedule.push((
                    k,
                    KernelExecMode::Jit {
                        fastmem,
                        fpu_mode: JitFpuMode::FastHostClamp,
                    },
                ));
            }
        } else {
            schedule.push((k, KernelExecMode::Interpreter));
        }
    }

    let mut exact_mcps_list: Vec<f64> = Vec::with_capacity(5);
    let mut total_warmup_blocks = 0u64;
    let mut max_timed_blocks = 0u64;
    let mut max_timed_vu1 = 0u64;
    for (kernel, mode) in schedule {
        let iters = if use_jit {
            kernel.default_timed_iters()
        } else {
            (kernel.default_timed_iters() / 8).max(1)
        };
        let res = match run_ee_kernel_bench(kernel, mode, iters, runs) {
            Ok(r) => r,
            Err(err) => {
                eprintln!("ERROR: {err}");
                return std::process::ExitCode::FAILURE;
            }
        };
        total_warmup_blocks = total_warmup_blocks.saturating_add(res.warmup_blocks_compiled);
        max_timed_blocks = max_timed_blocks.max(res.max_timed_blocks_compiled_delta);
        max_timed_vu1 = max_timed_vu1.max(res.max_timed_vu1_compiled_delta);
        if !matches!(
            mode,
            KernelExecMode::Jit {
                fpu_mode: JitFpuMode::FastHostClamp,
                ..
            }
        ) {
            exact_mcps_list.push(res.median_mcps);
        }
        let drift_pct = if res.first_run_secs > 0.0 {
            ((res.last_run_secs - res.first_run_secs) / res.first_run_secs) * 100.0
        } else {
            0.0
        };
        println!(
            "| {:<22} | {:<21} | {:>13} | {:>7.3} s | {:>12.2} | {:>6.2}x | {:>10.2} | {:>10.2} | {:>+6.1}% | 0x{:016X} |",
            res.kernel.name(),
            res.mode.label(),
            res.ee_cycles_per_run,
            res.median_secs,
            res.median_mcps,
            res.rt_ratio,
            res.best_mcps,
            res.worst_mcps,
            drift_pct,
            res.checksum,
        );
    }

    if !exact_mcps_list.is_empty() {
        let geo = (exact_mcps_list
            .iter()
            .map(|v| v.max(1e-9).ln())
            .sum::<f64>()
            / (exact_mcps_list.len() as f64))
            .exp();
        println!(
            "GeoMean (5 kernels, default FPU): {:.2} EE Mcycles/s ({:.2}x of {EE_CLOCK_MHZ:.3} MHz)",
            geo,
            geo / EE_CLOCK_MHZ
        );
    }
    println!(
        "Invariant   : warmup_blocks={total_warmup_blocks}, max_timed_blocks_delta={max_timed_blocks}, max_timed_vu1_delta={max_timed_vu1}, idle_skip=off, status=PASS"
    );
    std::process::ExitCode::SUCCESS
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_five_ee_kernels_match_interpreter_and_compile_zero_blocks_on_timed_runs() {
        for &kernel in &EeKernelId::ALL {
            let iters = kernel.unit_test_iters();
            let interp = run_ee_kernel_bench(kernel, KernelExecMode::Interpreter, iters, 1)
                .expect("interpreter kernel");
            assert_ne!(
                interp.checksum,
                0,
                "kernel '{}' interpreter checksum must be non-zero",
                kernel.name()
            );
            assert!(
                interp.ee_cycles_per_run > 0,
                "kernel '{}' must execute > 0 cycles",
                kernel.name()
            );

            #[cfg(target_arch = "x86_64")]
            {
                let jit_exact = run_ee_kernel_bench(
                    kernel,
                    KernelExecMode::Jit {
                        fastmem: true,
                        fpu_mode: JitFpuMode::Exact,
                    },
                    iters,
                    2,
                )
                .expect("jit exact kernel");

                assert_eq!(
                    jit_exact.checksum,
                    interp.checksum,
                    "kernel '{}' JIT Exact checksum mismatch vs interpreter",
                    kernel.name()
                );
                assert_eq!(
                    jit_exact.ee_cycles_per_run,
                    interp.ee_cycles_per_run,
                    "kernel '{}' JIT Exact cycle count mismatch vs interpreter",
                    kernel.name()
                );
                assert_eq!(
                    jit_exact.max_timed_blocks_compiled_delta,
                    0,
                    "kernel '{}' compiled blocks during timed run",
                    kernel.name()
                );
                assert_eq!(
                    jit_exact.max_timed_vu1_compiled_delta,
                    0,
                    "kernel '{}' compiled VU1 programs during timed run",
                    kernel.name()
                );
                assert!(
                    jit_exact.warmup_blocks_compiled > 0,
                    "kernel '{}' warmup should compile at least one block",
                    kernel.name()
                );

                if kernel == EeKernelId::Cop2Vu0Vu1Micro {
                    // Non-vacuity guard: confirms VU1 `IADDIU`/`ISUBIU`/`IBNE` inner loop (`32`
                    // iterations = `520` VU1 cycles) and `COP2` VU0 macro inner loop actually execute.
                    assert!(
                        interp.ee_cycles_per_run >= u64::from(iters) * 500,
                        "cop2_vu0_vu1_micro executed too few cycles ({}) for {iters} outer iters",
                        interp.ee_cycles_per_run
                    );
                }

                if kernel == EeKernelId::Cop1Fpu {
                    let jit_fast = run_ee_kernel_bench(
                        kernel,
                        KernelExecMode::Jit {
                            fastmem: true,
                            fpu_mode: JitFpuMode::FastHostClamp,
                        },
                        iters,
                        2,
                    )
                    .expect("jit fast_fpu cop1 kernel");
                    assert_eq!(
                        jit_fast.checksum, interp.checksum,
                        "cop1_fpu FastHostClamp checksum must match bounded finite reference"
                    );
                    assert_eq!(jit_fast.max_timed_blocks_compiled_delta, 0);
                }
            }
        }
    }
}

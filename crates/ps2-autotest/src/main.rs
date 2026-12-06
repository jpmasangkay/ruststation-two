//! Headless CLI runner for `ps2autotests` `.elf` test suites.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::Instant;

use clap::parser::ValueSource;
use clap::{CommandFactory, FromArgMatches, Parser};
use ps2_cdvd::{
    inspect_disc_boot_metadata, load_bios_companions, open_disc_image, BiosCompanions,
    DiscBootMetadata,
};
use ps2_common::VmemConfig;
use ps2_core::bus::{
    Bus, InvalidIopSif1TagError, UnimplementedDmaTransfer, UnimplementedEeRegister,
    UnimplementedIopRegister,
};

mod disc_synth;
mod ee_kernels;
mod gs_elf_gate;
mod gs_gate;
mod pad_script;
use ps2_core::ee::{EeCpuState, EeHleState, HleStepResult};
use ps2_core::gamedb::{
    load_per_game_override_for_serial, GameDb, GameFpuMode, GameOverrides, GameSerial,
    ResolvedGameConfig,
};
use ps2_core::iop::{
    is_irx_binary, load_irx, IopCpuState, IopHleState, IopStepResult, IrxError, LoadedIrx,
    UnimplementedIopImport,
};
use ps2_core::mtgs::MtgsStats;
use ps2_core::mtvu::MtvuStats;
use ps2_core::vu::{VuInterpreterRunner, VuState};
use ps2_core::{load_elf32, ElfError, LoadedElf};
use ps2_jit::{
    EeJit, HostCpuFeatures, IopJit, IopJitStats, JitConfig, JitError, JitFpuMode, JitStats, VuJit,
    VuJitConfig, VuJitStats,
};
use similar::TextDiff;

/// Emotion Engine execution backend selected via `--jit`, `--diff-jit`, `--mtvu`, `--diff-mtvu`,
/// `--mtgs`, `--diff-mtgs`, `--vulkan`, `--no-fastmem`, `--no-idle-skip`, and `--jit-fast-fpu`.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum EeExecMode {
    /// Reference Step 5c EE interpreter (optional `--mtvu` and/or `--mtgs` worker threads).
    Interpreter {
        mtvu: bool,
        mtgs: bool,
        vulkan: bool,
        vulkan_exact_blend: bool,
    },
    /// `ps2-jit` x86-64 dynamic recompiler (optional `--mtvu` Thread-2 and `--mtgs` Thread-3).
    Jit {
        fastmem: bool,
        idle_skip: bool,
        fpu_mode: JitFpuMode,
        mtvu: bool,
        mtgs: bool,
        vulkan: bool,
        vulkan_exact_blend: bool,
    },
    /// Differential oracle: run both Step 5c interpreter and synchronous `ps2-jit` (`Exact` FPU) and verify exact parity.
    DiffJit { fastmem: bool, idle_skip: bool },
    /// Differential MTVU oracle: run synchronous `ps2-jit` vs async `ps2-jit --mtvu` and verify
    /// observable output parity (byte-exact stdout, GS register writes, and PCRTC display pixels).
    DiffMtvu {
        fastmem: bool,
        idle_skip: bool,
        fpu_mode: JitFpuMode,
    },
    /// Differential MTGS oracle: run synchronous GS vs async Thread-3 `--mtgs` (SW or `--vulkan`)
    /// and verify stdout, `gs_writes`, `SIGLBLID`, and VRAM / PCRTC parity.
    DiffMtgs {
        fastmem: bool,
        idle_skip: bool,
        fpu_mode: JitFpuMode,
        mtvu: bool,
        vulkan: bool,
        vulkan_exact_blend: bool,
    },
}

impl EeExecMode {
    #[allow(clippy::too_many_arguments)]
    fn from_flags(
        jit: bool,
        diff_jit: bool,
        diff_mtvu: bool,
        diff_mtgs: bool,
        mtvu: bool,
        mtgs: bool,
        no_fastmem: bool,
        no_idle_skip: bool,
        jit_fast_fpu: bool,
        vulkan: bool,
        vulkan_exact_blend: bool,
    ) -> Result<Self, &'static str> {
        if vulkan_exact_blend && !vulkan {
            return Err("--vulkan-exact-blend requires --vulkan");
        }
        if diff_jit && jit_fast_fpu {
            return Err(
                "--jit-fast-fpu cannot be combined with --diff-jit (--diff-jit requires exact ps2float parity)",
            );
        }
        if diff_jit && (mtvu || diff_mtvu || mtgs || diff_mtgs || vulkan) {
            return Err(
                "--mtvu/--diff-mtvu/--mtgs/--diff-mtgs/--vulkan cannot be combined with --diff-jit (--diff-jit requires cycle-exact synchronous VU1/GS)",
            );
        }
        if diff_mtvu && (diff_mtgs || vulkan) {
            return Err("--diff-mtvu cannot be combined with --diff-mtgs or --vulkan");
        }
        let fastmem = !no_fastmem;
        let idle_skip = !no_idle_skip;
        let fpu_mode = if jit_fast_fpu {
            JitFpuMode::FastHostClamp
        } else {
            JitFpuMode::Exact
        };
        let eff_mtgs = mtgs || vulkan;
        if diff_mtgs {
            Ok(Self::DiffMtgs {
                fastmem,
                idle_skip,
                fpu_mode,
                mtvu,
                vulkan,
                vulkan_exact_blend,
            })
        } else if diff_mtvu {
            Ok(Self::DiffMtvu {
                fastmem,
                idle_skip,
                fpu_mode,
            })
        } else if diff_jit {
            Ok(Self::DiffJit { fastmem, idle_skip })
        } else if jit {
            Ok(Self::Jit {
                fastmem,
                idle_skip,
                fpu_mode,
                mtvu,
                mtgs: eff_mtgs,
                vulkan,
                vulkan_exact_blend,
            })
        } else {
            Ok(Self::Interpreter {
                mtvu,
                mtgs: eff_mtgs,
                vulkan,
                vulkan_exact_blend,
            })
        }
    }

    const fn label(self) -> &'static str {
        match self {
            Self::Interpreter {
                mtvu: false,
                mtgs: false,
                ..
            } => "interpreter",
            Self::Interpreter {
                mtvu: true,
                mtgs: false,
                ..
            } => "interpreter (MTVU=on)",
            Self::Interpreter {
                mtvu: false,
                mtgs: true,
                vulkan: false,
                ..
            } => "interpreter (MTGS=on)",
            Self::Interpreter {
                mtvu: false,
                mtgs: true,
                vulkan: true,
                ..
            } => "interpreter (MTGS=Vulkan)",
            Self::Interpreter {
                mtvu: true,
                mtgs: true,
                vulkan: false,
                ..
            } => "interpreter (MTVU+MTGS=on)",
            Self::Interpreter {
                mtvu: true,
                mtgs: true,
                vulkan: true,
                ..
            } => "interpreter (MTVU+MTGS=Vulkan)",
            Self::Jit {
                fastmem: true,
                fpu_mode: JitFpuMode::Exact,
                mtvu: false,
                mtgs: false,
                ..
            } => "JIT (fastmem=on, fpu=exact)",
            Self::Jit {
                fastmem: false,
                fpu_mode: JitFpuMode::Exact,
                mtvu: false,
                mtgs: false,
                ..
            } => "JIT (fastmem=off, fpu=exact)",
            Self::Jit {
                fastmem: true,
                fpu_mode: JitFpuMode::FastHostClamp,
                mtvu: false,
                mtgs: false,
                ..
            } => "JIT (fastmem=on, fpu=fast-clamp)",
            Self::Jit {
                fastmem: false,
                fpu_mode: JitFpuMode::FastHostClamp,
                mtvu: false,
                mtgs: false,
                ..
            } => "JIT (fastmem=off, fpu=fast-clamp)",
            Self::Jit {
                fastmem: true,
                fpu_mode: JitFpuMode::Exact,
                mtvu: true,
                mtgs: false,
                ..
            } => "JIT+MTVU (fastmem=on, fpu=exact)",
            Self::Jit {
                fastmem: false,
                fpu_mode: JitFpuMode::Exact,
                mtvu: true,
                mtgs: false,
                ..
            } => "JIT+MTVU (fastmem=off, fpu=exact)",
            Self::Jit {
                fastmem: true,
                fpu_mode: JitFpuMode::FastHostClamp,
                mtvu: true,
                mtgs: false,
                ..
            } => "JIT+MTVU (fastmem=on, fpu=fast-clamp)",
            Self::Jit {
                fastmem: false,
                fpu_mode: JitFpuMode::FastHostClamp,
                mtvu: true,
                mtgs: false,
                ..
            } => "JIT+MTVU (fastmem=off, fpu=fast-clamp)",
            Self::Jit {
                fastmem: true,
                fpu_mode: JitFpuMode::Exact,
                mtvu: false,
                mtgs: true,
                vulkan: false,
                ..
            } => "JIT+MTGS (fastmem=on, fpu=exact)",
            Self::Jit {
                fastmem: false,
                fpu_mode: JitFpuMode::Exact,
                mtvu: false,
                mtgs: true,
                vulkan: false,
                ..
            } => "JIT+MTGS (fastmem=off, fpu=exact)",
            Self::Jit {
                fastmem: true,
                fpu_mode: JitFpuMode::FastHostClamp,
                mtvu: false,
                mtgs: true,
                vulkan: false,
                ..
            } => "JIT+MTGS (fastmem=on, fpu=fast-clamp)",
            Self::Jit {
                fastmem: false,
                fpu_mode: JitFpuMode::FastHostClamp,
                mtvu: false,
                mtgs: true,
                vulkan: false,
                ..
            } => "JIT+MTGS (fastmem=off, fpu=fast-clamp)",
            Self::Jit {
                mtvu: false,
                mtgs: true,
                vulkan: true,
                ..
            } => "JIT+MTGS-Vulkan",
            Self::Jit {
                fastmem: true,
                fpu_mode: JitFpuMode::Exact,
                mtvu: true,
                mtgs: true,
                vulkan: false,
                ..
            } => "JIT+MTVU+MTGS (fastmem=on, fpu=exact)",
            Self::Jit {
                fastmem: false,
                fpu_mode: JitFpuMode::Exact,
                mtvu: true,
                mtgs: true,
                vulkan: false,
                ..
            } => "JIT+MTVU+MTGS (fastmem=off, fpu=exact)",
            Self::Jit {
                fastmem: true,
                fpu_mode: JitFpuMode::FastHostClamp,
                mtvu: true,
                mtgs: true,
                vulkan: false,
                ..
            } => "JIT+MTVU+MTGS (fastmem=on, fpu=fast-clamp)",
            Self::Jit {
                fastmem: false,
                fpu_mode: JitFpuMode::FastHostClamp,
                mtvu: true,
                mtgs: true,
                vulkan: false,
                ..
            } => "JIT+MTVU+MTGS (fastmem=off, fpu=fast-clamp)",
            Self::Jit {
                mtvu: true,
                mtgs: true,
                vulkan: true,
                vulkan_exact_blend: false,
                ..
            } => "JIT+MTVU+MTGS-Vulkan (DualSrcFast)",
            Self::Jit {
                mtvu: true,
                mtgs: true,
                vulkan: true,
                vulkan_exact_blend: true,
                ..
            } => "JIT+MTVU+MTGS-Vulkan (ExactFeedback)",
            Self::DiffJit { fastmem: true, .. } => "DIFF-JIT (fastmem=on)",
            Self::DiffJit { fastmem: false, .. } => "DIFF-JIT (fastmem=off)",
            Self::DiffMtvu {
                fastmem: true,
                fpu_mode: JitFpuMode::Exact,
                ..
            } => "DIFF-MTVU (fastmem=on, fpu=exact)",
            Self::DiffMtvu {
                fastmem: false,
                fpu_mode: JitFpuMode::Exact,
                ..
            } => "DIFF-MTVU (fastmem=off, fpu=exact)",
            Self::DiffMtvu {
                fastmem: true,
                fpu_mode: JitFpuMode::FastHostClamp,
                ..
            } => "DIFF-MTVU (fastmem=on, fpu=fast-clamp)",
            Self::DiffMtvu {
                fastmem: false,
                fpu_mode: JitFpuMode::FastHostClamp,
                ..
            } => "DIFF-MTVU (fastmem=off, fpu=fast-clamp)",
            Self::DiffMtgs {
                fastmem: true,
                mtvu: false,
                vulkan: false,
                ..
            } => "DIFF-MTGS (fastmem=on)",
            Self::DiffMtgs {
                fastmem: false,
                mtvu: false,
                vulkan: false,
                ..
            } => "DIFF-MTGS (fastmem=off)",
            Self::DiffMtgs {
                fastmem: true,
                mtvu: true,
                vulkan: false,
                ..
            } => "DIFF-MTGS+MTVU (fastmem=on)",
            Self::DiffMtgs {
                fastmem: false,
                mtvu: true,
                vulkan: false,
                ..
            } => "DIFF-MTGS+MTVU (fastmem=off)",
            Self::DiffMtgs {
                mtvu: false,
                vulkan: true,
                vulkan_exact_blend: false,
                ..
            } => "DIFF-MTGS-Vulkan (DualSrcFast)",
            Self::DiffMtgs {
                mtvu: false,
                vulkan: true,
                vulkan_exact_blend: true,
                ..
            } => "DIFF-MTGS-Vulkan (ExactFeedback)",
            Self::DiffMtgs {
                mtvu: true,
                vulkan: true,
                vulkan_exact_blend: false,
                ..
            } => "DIFF-MTGS+MTVU-Vulkan (DualSrcFast)",
            Self::DiffMtgs {
                mtvu: true,
                vulkan: true,
                vulkan_exact_blend: true,
                ..
            } => "DIFF-MTGS+MTVU-Vulkan (ExactFeedback)",
        }
    }
}

#[derive(Debug, Parser)]
#[command(name = "ps2-autotest", about = "Headless PS2 autotest runner")]
struct Args {
    /// Positional path to a `.elf` test binary.
    #[arg(value_name = "ELF")]
    elf: Option<PathBuf>,

    /// Path to a single `.elf` or `.irx` test binary (alias for positional `ELF`).
    #[arg(long)]
    test: Option<PathBuf>,

    /// Run all 78 hardware gate suites (35 Phase 1 + 17 Phase 2a + 26 Phase 3a kernel), print the summary table, and exit nonzero on any non-deferred failure.
    #[arg(long)]
    gate: bool,

    /// Run the 52 Phase 1 + Phase 2a hardware autotest suites in headless benchmark mode (no GS repo fixtures required) and print throughput summary.
    #[arg(long)]
    bench: bool,

    /// Execute Emotion Engine code using the `ps2-jit` x86-64 dynamic recompiler instead of the reference interpreter.
    #[arg(long)]
    jit: bool,

    /// Differential oracle mode: run both reference interpreter and `ps2-jit`, asserting exact stdout, cycle, and CPU register parity.
    #[arg(long)]
    diff_jit: bool,

    /// Opt-in Multi-Threaded Vector Unit 1 (`MTVU`, Thread 2) worker executing `VIF1` + `VU1` asynchronously over lock-free SPSC rings.
    #[arg(long)]
    mtvu: bool,

    /// Differential MTVU oracle mode: run synchronous `--jit` vs async `--jit --mtvu`, asserting exact observable stdout/GS/pixel parity.
    #[arg(long)]
    diff_mtvu: bool,

    /// Run a self-contained synthetic heavy EE+VU1 concurrency benchmark comparing synchronous `--jit` vs `--jit --mtvu` wall time and bit-exact VRAM parity.
    #[arg(long)]
    bench_mtvu: bool,

    /// Opt-in Multi-Threaded Graphics Synthesizer (`MTGS`, Thread 3) worker executing `ps2-gs` asynchronously over lock-free SPSC rings.
    #[arg(long)]
    mtgs: bool,

    /// Differential MTGS oracle mode: run synchronous GS vs async Thread-3 `--mtgs`, asserting exact stdout, `gs_writes`, `SIGLBLID`, and 4 MiB VRAM / PCRTC parity.
    #[arg(long)]
    diff_mtgs: bool,

    /// Run a self-contained synthetic heavy EE+GS fill-rate concurrency benchmark comparing synchronous `--jit` vs `--jit --mtgs` wall time and bit-exact VRAM parity.
    #[arg(long)]
    bench_mtgs: bool,

    /// Run a settled idle PS2 Browser benchmark (`VBlank 400 -> 640`, 240 frames, tracing off) with coarse wall-time attribution and `P50`/`P99`/`P99.9` frame-time percentiles.
    #[arg(long)]
    bench_browser: bool,

    /// Run 5 BIOS-free synthetic sustained EE kernel benchmarks (`scalar_alu_branch`, `mmi_simd_128`, `cop1_fpu` [`Exact` & `FastHostClamp`], `cop2_vu0_vu1_micro`, `mmio_poll_rdram_stream`) with `idle_skip=off`, warmup excluded, and `blocks_compiled_delta == 0` asserted.
    #[arg(long)]
    bench_ee_kernels: bool,

    /// Use the headless Vulkan 1.1 hardware GS backend on Thread 3 (`MTGS`); auto-enables `--mtgs`.
    #[cfg(feature = "vulkan")]
    #[arg(long)]
    vulkan: bool,

    /// Force exact integer destination-feedback blending on Vulkan (`BlendAccuracy::ExactFeedback`, requires `--vulkan`).
    #[cfg(feature = "vulkan")]
    #[arg(long)]
    vulkan_exact_blend: bool,

    /// Disable the 4 GiB OS virtual-memory fastmem arena (forces `ps2-jit` through software `vtlb` slow paths).
    #[arg(long)]
    no_fastmem: bool,

    /// Disable cycle-exact idle-poll fast-forward on whitelisted event-driven MMIO poll loops (`INTC_STAT`, `DMAC CHCR`, `GS_CSR`).
    #[arg(long)]
    no_idle_skip: bool,

    /// Opt-in compile-time COP1 fast host SSE clamping mode (`JitFpuMode::FastHostClamp`; cannot be combined with `--diff-jit`).
    #[arg(long)]
    jit_fast_fpu: bool,

    /// Emotion Engine cycle-rate percentage (`50..=300`, default `100`) using fractional carry-remainder scaling.
    #[arg(long, default_value_t = 100, value_parser = parse_ee_cycle_rate, value_name = "PCT")]
    ee_cycle_rate: u16,

    /// Optional clean-room external runtime `GameDb` TOML file (serial + `BOOT2` ELF CRC-32 overrides).
    #[arg(long, value_name = "TOML_PATH")]
    gamedb: Option<PathBuf>,

    /// Optional directory for auto-discovered per-game `<SERIAL>.toml` overrides (strict `^[A-Z]{4}-[0-9]{5}$`).
    #[arg(long, value_name = "DIR")]
    config_dir: Option<PathBuf>,

    /// Optional explicit per-game TOML override file (takes precedence over `--config-dir` auto-lookup).
    #[arg(long, value_name = "TOML_PATH")]
    game_config: Option<PathBuf>,

    /// Number of timed iterations for `--bench` (minimum 1).
    #[arg(long, default_value_t = 3)]
    bench_runs: usize,

    /// Boot a PS2 BIOS image from reset (`0xBFC0_0000`) in coupled `(EE + IOP)` LLE mode until the first blocker.
    /// Optionally pass a BIOS file/directory path directly (`--boot-bios <BIOS_PATH>`); otherwise falls back to `--bios`.
    #[arg(long, num_args = 0..=1, value_name = "BIOS_PATH")]
    boot_bios: Option<Option<PathBuf>>,

    /// Optional `.iso` / `.cue` / `.bin` / `.cso` / `.zso` / `.chd` disc image to boot via LLE `--boot-bios`.
    #[arg(long = "boot-disc", visible_alias = "disc", value_name = "DISC_PATH")]
    boot_disc: Option<PathBuf>,

    /// Emit a clean-room synthetic ISO/IEC 9660 Level 1 homebrew `.iso` (`SYSTEM.CNF` + boot ELF from `04_sprite_flat.gsp`) and exit (keep under gitignored `local/`).
    #[arg(long, value_name = "ISO_PATH")]
    emit_synthetic_iso: Option<PathBuf>,

    /// Override the ISO9660 Level 1 boot ELF filename used by `--emit-synthetic-iso` (default: `TEST.ELF`; e.g., `SLUS_000.01` or `SLPS_000.01`).
    #[arg(long, value_name = "NAME", default_value = "TEST.ELF")]
    synthetic_boot_name: String,

    /// Enable opt-in `--fast-boot` (`EELOAD` `rom0:OSDSYS` -> `SYSTEM.CNF` `BOOT2` argument
    /// substitution; default OFF so `--boot-disc` runs unmodified LLE `OSDSYS`).
    #[arg(long)]
    fast_boot: bool,

    /// Enable the opt-in bounded CDVD + IOP DMA Ch 3 chronological trace log during `--boot-bios` / `--boot-disc`.
    #[arg(long)]
    trace_cdvd: bool,

    /// Optional local output path for the opt-in bounded `SIF` / `EE D6` / `IOP Ch 10` ring-tail trace log (`4,096` entries + first anomalous `ReadTag` latch; keep under gitignored `local/`).
    #[arg(long, value_name = "LOG_PATH")]
    trace_sif: Option<PathBuf>,

    /// Dump post-mortem EE/IOP INTC, EE/IOP DMAC, CDVD, SIO2, SPU2, and IPU hardware register state at `--boot-bios` stop.
    #[arg(long)]
    dump_hw_state: bool,

    /// Stop `--boot-bios --boot-disc` deterministically once the guest `BOOT2` ELF launches and completes its first VBlank.
    #[arg(long)]
    stop_on_guest_boot: bool,

    /// Stop `--boot-bios --boot-disc` deterministically once `N` VBlanks have elapsed after guest `BOOT2` ELF launch.
    #[arg(long, value_name = "N")]
    stop_after_guest_vblanks: Option<u64>,

    /// Ignore adjacent companion files (`.mec`, `.nvm`, `.rom1`, `.rom2`, `.erom`) during `--boot-bios` to test clean-room synthesis.
    #[arg(long)]
    no_companions: bool,

    /// Optional PNG output path to dump the final PCRTC display frame at the end of `--boot-bios` (keep under gitignored `local/`).
    #[arg(long, value_name = "PNG_PATH")]
    dump_frame: Option<PathBuf>,

    /// Optional local output path to log per-VBlank PCRTC RGB frame FNV-1a64 hashes during `--boot-bios` (keep under gitignored `local/`).
    #[arg(long, value_name = "LOG_PATH")]
    frame_hash_log: Option<PathBuf>,

    /// Optional local-only VBlank-scheduled DualShock 2 input script for `--boot-bios` (bounded `256 KiB` / `4,096` events; keep under gitignored `local/`).
    #[arg(long, value_name = "FILE")]
    pad_script: Option<PathBuf>,

    /// Record a clean-room Blueprint §7 binary `.gs` or Zstd-compressed `.gs.zst` GS stream during `--boot-bios` or single-ELF execution (keep under gitignored `local/`).
    #[arg(long, value_name = "GS_PATH")]
    record_gs: Option<PathBuf>,

    /// GS VBlank index (`bus.gs.vblank_count`) at which mid-run SW GS `.gs` capture attaches (`0` = boot-start; `> 0` requires `--boot-bios`, `--record-gs`, and synchronous SW GS without `--mtgs`/`--vulkan`).
    #[arg(long, default_value_t = 0, value_name = "N")]
    record_gs_start_vblank: u64,

    /// Optional bounded VSync frame count (`1..=10000`) to record via `--record-gs` before finalizing and stopping `--boot-bios` cleanly.
    #[arg(long, value_parser = parse_record_gs_frames, value_name = "N")]
    record_gs_frames: Option<u32>,

    /// Stop `--boot-bios` deterministically once PCRTC display scanout (`EN1`/`EN2`) has been active for `N` VBlanks.
    #[arg(long, value_name = "N")]
    stop_after_pcrtc_vblanks: Option<u64>,

    /// Capture a steady-state baseline snapshot at active PCRTC VBlank `N` (after cold boot settles) and report steady-state deltas through run completion.
    #[arg(long, value_name = "N")]
    steady_start_vblank: Option<u64>,

    /// Path to the `ps2autotests` repository root or its `tests/` directory.
    #[arg(
        long = "tests-dir",
        visible_alias = "suite-dir",
        default_value = "local/ps2autotests/tests"
    )]
    tests_dir: PathBuf,

    /// Optional path to a 4 MB PS2 BIOS dump directory or file.
    #[arg(long, default_value = "local/bios/scph10000.bin")]
    bios: PathBuf,

    /// Maximum EE cycles to execute per test before timing out.
    #[arg(long, default_value_t = 50_000_000)]
    max_cycles: u64,
}

fn parse_record_gs_frames(token: &str) -> Result<u32, String> {
    let val = token
        .trim()
        .parse::<u32>()
        .map_err(|e| format!("invalid --record-gs-frames '{token}': {e}"))?;
    if val == 0 || val > ps2_core::gs_dump::MAX_RECORD_GS_FRAMES {
        return Err(format!(
            "--record-gs-frames {val} out of range (1..={})",
            ps2_core::gs_dump::MAX_RECORD_GS_FRAMES
        ));
    }
    Ok(val)
}

fn parse_ee_cycle_rate(token: &str) -> Result<u16, String> {
    let val = token
        .trim()
        .parse::<u16>()
        .map_err(|e| format!("invalid EE cycle rate '{token}': {e}"))?;
    if ps2_core::ee::EeCycleRate::new(val).is_none() {
        return Err(format!(
            "EE cycle rate {val} out of range ({}..={})",
            ps2_core::ee::MIN_EE_CYCLE_RATE_PCT,
            ps2_core::ee::MAX_EE_CYCLE_RATE_PCT
        ));
    }
    Ok(val)
}

/// Optional runtime `GameDb` / per-game TOML sources and explicitly passed CLI overrides.
#[derive(Clone, Debug, Default)]
struct GameConfigSources<'a> {
    gamedb: Option<&'a Path>,
    config_dir: Option<&'a Path>,
    game_config: Option<&'a Path>,
    explicit_cli: GameOverrides,
}

impl GameConfigSources<'_> {
    fn has_file_sources(&self) -> bool {
        self.gamedb.is_some() || self.config_dir.is_some() || self.game_config.is_some()
    }
}

fn extract_explicit_cli_overrides(args: &Args, matches: &clap::ArgMatches) -> GameOverrides {
    let is_cli = |id: &str| matches.value_source(id) == Some(ValueSource::CommandLine);
    let mut ov = GameOverrides::default();
    if is_cli("ee_cycle_rate") {
        ov.ee_cycle_rate_pct = Some(args.ee_cycle_rate);
    }
    #[cfg(feature = "vulkan")]
    if is_cli("vulkan_exact_blend") && args.vulkan_exact_blend {
        ov.blend_accuracy = Some(ps2_core::gamedb::GameBlendAccuracy::ExactFeedback);
    }
    if is_cli("mtvu") && args.mtvu {
        ov.mtvu = Some(true);
    }
    if is_cli("mtgs") && args.mtgs {
        ov.mtgs = Some(true);
    }
    if is_cli("no_idle_skip") && args.no_idle_skip {
        ov.idle_skip = Some(false);
    }
    if is_cli("jit_fast_fpu") && args.jit_fast_fpu {
        ov.jit_fpu_mode = Some(GameFpuMode::FastHostClamp);
    }
    ov
}

fn resolve_session_game_config(
    sources: &GameConfigSources<'_>,
    disc_meta: Option<&DiscBootMetadata>,
) -> Result<(ResolvedGameConfig, Option<PathBuf>), String> {
    let db = match sources.gamedb {
        Some(path) => GameDb::from_toml_file(path).map_err(|e| e.to_string())?,
        None => GameDb::empty(),
    };
    let raw_serial = disc_meta
        .and_then(|m| m.system_cnf.as_ref())
        .and_then(|c| c.serial.as_deref());
    let parsed_serial = raw_serial.and_then(|s| GameSerial::parse(s).ok());
    let boot_crc = disc_meta.and_then(|m| m.boot_elf_crc32);

    let (per_game_path, per_game_ov) = if let Some(explicit_path) = sources.game_config {
        let ov = GameOverrides::from_toml_file(explicit_path).map_err(|e| e.to_string())?;
        (Some(explicit_path.to_path_buf()), Some(ov))
    } else if let (Some(dir), Some(serial_str)) = (sources.config_dir, raw_serial) {
        match load_per_game_override_for_serial(dir, serial_str).map_err(|e| e.to_string())? {
            Some((p, ov)) => (Some(p), Some(ov)),
            None => (None, None),
        }
    } else {
        (None, None)
    };

    let resolved = db
        .resolve(
            parsed_serial.as_ref(),
            boot_crc,
            per_game_ov.as_ref(),
            &sources.explicit_cli,
        )
        .map_err(|e| e.to_string())?;
    Ok((resolved, per_game_path))
}

fn apply_resolved_game_config_to_mode(
    mode: EeExecMode,
    resolved: &ResolvedGameConfig,
) -> Result<EeExecMode, &'static str> {
    let fpu_mode = match resolved.jit_fpu_mode {
        GameFpuMode::Exact => JitFpuMode::Exact,
        GameFpuMode::FastHostClamp => JitFpuMode::FastHostClamp,
    };
    let exact_blend = matches!(
        resolved.blend_accuracy,
        ps2_gs::BlendAccuracy::ExactFeedback
    );
    match mode {
        EeExecMode::Interpreter {
            mtvu: _,
            mtgs: _,
            vulkan,
            vulkan_exact_blend: _,
        } => Ok(EeExecMode::Interpreter {
            mtvu: resolved.mtvu,
            mtgs: resolved.mtgs || vulkan,
            vulkan,
            vulkan_exact_blend: vulkan && exact_blend,
        }),
        EeExecMode::Jit {
            fastmem,
            idle_skip: _,
            fpu_mode: _,
            mtvu: _,
            mtgs: _,
            vulkan,
            vulkan_exact_blend: _,
        } => Ok(EeExecMode::Jit {
            fastmem,
            idle_skip: resolved.idle_skip,
            fpu_mode,
            mtvu: resolved.mtvu,
            mtgs: resolved.mtgs || vulkan,
            vulkan,
            vulkan_exact_blend: vulkan && exact_blend,
        }),
        EeExecMode::DiffJit { fastmem, .. } => {
            if fpu_mode == JitFpuMode::FastHostClamp {
                return Err(
                    "jit_fpu_mode = \"fast_host_clamp\" cannot be combined with --diff-jit",
                );
            }
            Ok(EeExecMode::DiffJit {
                fastmem,
                idle_skip: resolved.idle_skip,
            })
        }
        EeExecMode::DiffMtvu { fastmem, .. } => Ok(EeExecMode::DiffMtvu {
            fastmem,
            idle_skip: resolved.idle_skip,
            fpu_mode,
        }),
        EeExecMode::DiffMtgs {
            fastmem, vulkan, ..
        } => Ok(EeExecMode::DiffMtgs {
            fastmem,
            idle_skip: resolved.idle_skip,
            fpu_mode,
            mtvu: resolved.mtvu,
            vulkan,
            vulkan_exact_blend: vulkan && exact_blend,
        }),
    }
}

/// Termination reason for an ELF test run.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum RunStopReason {
    /// Program exited cleanly via HLE syscall `Exit` / `ExitThread` / `ExitDeleteThread`.
    Exited(i32),
    /// Hit `--max-cycles` limit before exiting.
    MaxCyclesReached(u64),
    /// Reached `--stop-after-pcrtc-vblanks <N>` active PCRTC VBlanks during `--boot-bios`.
    PcrtVblanksReached { vblanks: u64, ee_cycles: u64 },
    /// Guest `BOOT2` ELF launched via LLE disc boot and reached the requested guest VBlank target.
    GuestBootReached {
        entry_pc: u32,
        guest_vblanks: u64,
        ee_cycles: u64,
    },
    /// Bounded `--record-gs-frames` capture window completed cleanly and detached the `.gs` writer.
    RecordGsFramesReached {
        requested_start_vblank: u64,
        actual_start_vblank: u64,
        frames: u32,
        ee_cycles: u64,
    },
    /// Hit an unimplemented EE kernel syscall (`$v1`).
    UnimplementedSyscall { pc: u32, syscall: i16 },
    /// Hit an instruction from a deferred ISA extension (`MMI`, `COP1`, `COP2`).
    UnimplementedInstruction {
        pc: u32,
        instr: u32,
        category: &'static str,
    },
    /// Attempted a DMA transfer on an unimplemented peripheral channel (`0..=7`).
    UnimplementedDmaTransfer(UnimplementedDmaTransfer),
    /// Hit an unimplemented IOP `.irx` module import stub.
    UnimplementedIopImport(UnimplementedIopImport),
    /// Accessed an unimplemented EE hardware register.
    UnimplementedEeRegister(UnimplementedEeRegister),
    /// Accessed an unimplemented IOP hardware register.
    UnimplementedIopRegister(UnimplementedIopRegister),
    /// Opt-in `--fast-boot` failed strict `EELOAD` CRT0 verification at runtime (no silent fallback).
    FastBootError(String),
    /// Fail-fast IOP `DMA Ch 10` (`SIF1`) `ReadTag` guard tripped (`words > 524,288` / 2 MiB IOP RAM).
    InvalidIopSif1Tag(InvalidIopSif1TagError),
}

impl std::fmt::Display for RunStopReason {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Exited(code) => write!(f, "Exited({code})"),
            Self::MaxCyclesReached(max) => write!(f, "MaxCyclesReached({max})"),
            Self::PcrtVblanksReached { vblanks, ee_cycles } => write!(
                f,
                "PcrtVblanksReached(vblanks={vblanks}, ee_cycles={ee_cycles})"
            ),
            Self::GuestBootReached {
                entry_pc,
                guest_vblanks,
                ee_cycles,
            } => write!(
                f,
                "GuestBootReached(entry=0x{entry_pc:08X}, guest_vblanks={guest_vblanks}, ee_cycles={ee_cycles})"
            ),
            Self::RecordGsFramesReached {
                requested_start_vblank,
                actual_start_vblank,
                frames,
                ee_cycles,
            } => write!(
                f,
                "RecordGsFramesReached(start_vb={actual_start_vblank} [req={requested_start_vblank}], frames={frames}, ee_cycles={ee_cycles})"
            ),
            Self::UnimplementedSyscall { pc, syscall } => write!(
                f,
                "UnimplementedSyscall(pc=0x{pc:08X}, syscall={syscall} / 0x{:02X})",
                syscall.unsigned_abs()
            ),
            Self::UnimplementedInstruction {
                pc,
                instr,
                category,
            } => write!(
                f,
                "UnimplementedInstruction(pc=0x{pc:08X}, instr=0x{instr:08X}, category={category})"
            ),
            Self::UnimplementedDmaTransfer(info) => write!(
                f,
                "UnimplementedDmaTransfer(ch={} [{}], chcr=0x{:08X}, madr=0x{:08X}, qwc=0x{:04X}, tadr=0x{:08X})",
                info.channel, info.channel_name, info.chcr, info.madr, info.qwc, info.tadr
            ),
            Self::UnimplementedIopImport(imp) => write!(f, "{imp}"),
            Self::UnimplementedEeRegister(reg) => write!(
                f,
                "UnimplementedEeRegister(paddr=0x{:08X}, width={}, is_write={}, value=0x{:08X})",
                reg.paddr, reg.width, reg.is_write, reg.value
            ),
            Self::UnimplementedIopRegister(reg) => write!(
                f,
                "UnimplementedIopRegister(paddr=0x{:08X}, width={}, is_write={}, value=0x{:08X})",
                reg.paddr, reg.width, reg.is_write, reg.value
            ),
            Self::FastBootError(msg) => write!(f, "FastBootError({msg})"),
            Self::InvalidIopSif1Tag(err) => write!(
                f,
                "InvalidIopSif1Tag(cycle={}, raw_madr=0x{:08X}, words={}, w=[0x{:08X},0x{:08X},0x{:08X},0x{:08X}])",
                err.ee_cycle, err.raw_madr, err.words, err.w0, err.w1, err.w2, err.w3
            ),
        }
    }
}

/// Complete result of executing an ELF32 test binary in `ps2-autotest`.
#[derive(Clone, Debug)]
pub struct ElfRunReport {
    /// Loaded ELF metadata (`entry_pc`, segment count, total bytes).
    pub loaded: LoadedElf,
    /// Total EE cycles (instructions) executed.
    pub cycles: u64,
    /// Why execution stopped.
    pub stop_reason: RunStopReason,
    /// Captured EE stdout (normalized to `\n` line endings).
    pub stdout: String,
}

/// Complete result of executing an IOP `.irx` test binary in `ps2-autotest`.
#[derive(Clone, Debug)]
pub struct IrxRunReport {
    /// Loaded IRX metadata (`base_addr`, `entry_pc`, `gp`, `relocations_applied`).
    pub loaded: LoadedIrx,
    /// Total IOP cycles executed (`1` IOP cycle = `8` EE cycles).
    pub iop_cycles: u64,
    /// Total EE cycles elapsed on the central `Scheduler` (`iop_cycles * 8`).
    pub ee_cycles: u64,
    /// Why execution stopped.
    pub stop_reason: RunStopReason,
    /// Captured IOP stdout (normalized to `\n` line endings).
    pub stdout: String,
}

/// Full execution snapshot returned by [`run_irx_bytes_detailed`] for differential IOP JIT verification.
struct DetailedIrxRun {
    report: IrxRunReport,
    iop: IopCpuState,
    iop_jit_stats: Option<IopJitStats>,
}

/// Load and execute an IOP `.irx` binary image headlessly for up to `max_ee_cycles` EE cycles
/// (`1` IOP cycle = `8` EE cycles on the central `Scheduler`) using the reference interpreter.
pub fn run_irx_bytes(irx_bytes: &[u8], max_ee_cycles: u64) -> Result<IrxRunReport, IrxError> {
    run_irx_bytes_detailed(irx_bytes, max_ee_cycles, false)
        .map(|d| d.report)
        .map_err(|err| match err {
            IrxRunError::Irx(e) => e,
            IrxRunError::Jit(_) => unreachable!("use_jit was false"),
        })
}

#[derive(Debug)]
enum IrxRunError {
    Irx(IrxError),
    Jit(JitError),
}

impl std::fmt::Display for IrxRunError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Irx(err) => err.fmt(f),
            Self::Jit(err) => err.fmt(f),
        }
    }
}

fn run_irx_bytes_detailed(
    irx_bytes: &[u8],
    max_ee_cycles: u64,
    use_jit: bool,
) -> Result<DetailedIrxRun, IrxRunError> {
    let mut iop = IopCpuState::new();
    let mut bus = Bus::new();
    let mut hle = IopHleState::new();
    let mut iop_jit = if use_jit {
        Some(IopJit::new().map_err(IrxRunError::Jit)?)
    } else {
        None
    };

    let loaded = load_irx(irx_bytes, &mut iop, &mut bus).map_err(IrxRunError::Irx)?;
    let max_iop_cycles = (max_ee_cycles / 8).max(1);
    let mut iop_cycles = 0u64;
    let stop_reason = loop {
        if iop_cycles >= max_iop_cycles {
            break RunStopReason::MaxCyclesReached(bus.scheduler.current_ee_cycle);
        }
        let step_res = if let Some(ref mut jit) = iop_jit {
            let chunk = (max_iop_cycles - iop_cycles).min(65_536) as u32;
            let (ran, res) = jit.run_batch_hle(&mut iop, &mut bus, &mut hle, chunk);
            iop_cycles += u64::from(ran);
            res
        } else {
            let res = iop.step_hle(&mut bus, &mut hle);
            if !matches!(res, IopStepResult::Exited(_)) {
                iop_cycles += 1;
            }
            res
        };
        match step_res {
            IopStepResult::Continue => {}
            IopStepResult::Exited(code) => break RunStopReason::Exited(code),
            IopStepResult::UnimplementedImport(imp) => {
                break RunStopReason::UnimplementedIopImport(imp);
            }
            IopStepResult::UnimplementedRegister(reg) => {
                break RunStopReason::UnimplementedIopRegister(reg);
            }
            IopStepResult::UnimplementedInstruction { pc, instr } => {
                break RunStopReason::UnimplementedInstruction {
                    pc,
                    instr,
                    category: "IOP_R3000A",
                };
            }
        }
    };

    let raw_stdout = String::from_utf8_lossy(&bus.stdout_buffer);
    let stdout = normalize_newlines(&raw_stdout);
    let iop_jit_stats = iop_jit.as_ref().map(IopJit::stats);

    Ok(DetailedIrxRun {
        report: IrxRunReport {
            loaded,
            iop_cycles,
            ee_cycles: bus.scheduler.current_ee_cycle,
            stop_reason,
            stdout,
        },
        iop,
        iop_jit_stats,
    })
}

/// Compare reference IOP interpreter and `IopJit` final architectural state and scheduler cycles.
fn compare_iop_run_parity(interp: &DetailedIrxRun, jit: &DetailedIrxRun) -> Option<String> {
    let mut diffs = Vec::new();
    if interp.report.stop_reason != jit.report.stop_reason {
        diffs.push(format!(
            "stop_reason: interp={} vs jit={}",
            interp.report.stop_reason, jit.report.stop_reason
        ));
    }
    if interp.report.iop_cycles != jit.report.iop_cycles {
        diffs.push(format!(
            "iop_cycles: interp={} vs jit={}",
            interp.report.iop_cycles, jit.report.iop_cycles
        ));
    }
    if interp.report.ee_cycles != jit.report.ee_cycles {
        diffs.push(format!(
            "ee_cycles: interp={} vs jit={}",
            interp.report.ee_cycles, jit.report.ee_cycles
        ));
    }
    if interp.iop.pc != jit.iop.pc {
        diffs.push(format!(
            "pc: interp=0x{:08X} vs jit=0x{:08X}",
            interp.iop.pc, jit.iop.pc
        ));
    }
    if interp.iop.next_pc != jit.iop.next_pc {
        diffs.push(format!(
            "next_pc: interp=0x{:08X} vs jit=0x{:08X}",
            interp.iop.next_pc, jit.iop.next_pc
        ));
    }
    if interp.iop.in_delay_slot != jit.iop.in_delay_slot {
        diffs.push(format!(
            "in_delay_slot: interp={} vs jit={}",
            interp.iop.in_delay_slot, jit.iop.in_delay_slot
        ));
    }
    if interp.iop.pending_load() != jit.iop.pending_load() {
        diffs.push(format!(
            "pending_load: interp={:?} vs jit={:?}",
            interp.iop.pending_load(),
            jit.iop.pending_load()
        ));
    }
    if interp.iop.hi != jit.iop.hi || interp.iop.lo != jit.iop.lo {
        diffs.push(format!(
            "hi/lo: interp=(0x{:08X},0x{:08X}) vs jit=(0x{:08X},0x{:08X})",
            interp.iop.hi, interp.iop.lo, jit.iop.hi, jit.iop.lo
        ));
    }
    for i in 0..32usize {
        if interp.iop.gpr[i] != jit.iop.gpr[i] {
            diffs.push(format!(
                "iop.gpr[{i}] ({}): interp=0x{:08X} vs jit=0x{:08X}",
                MIPS_GPR_NAMES[i], interp.iop.gpr[i], jit.iop.gpr[i]
            ));
        }
    }
    if interp.iop.cop0 != jit.iop.cop0 {
        diffs.push(format!(
            "iop.cop0: interp={:?} vs jit={:?}",
            interp.iop.cop0, jit.iop.cop0
        ));
    }
    if interp.iop.cycle_count != jit.iop.cycle_count {
        diffs.push(format!(
            "iop.cycle_count: interp={} vs jit={}",
            interp.iop.cycle_count, jit.iop.cycle_count
        ));
    }
    if interp.report.stdout != jit.report.stdout {
        diffs.push(format!(
            "stdout mismatch:\n{}",
            format_expected_diff(&interp.report.stdout, &jit.report.stdout)
        ));
    }
    if diffs.is_empty() {
        None
    } else {
        Some(format!(
            "DIFF-JIT IOP MISMATCH ({} difference(s)):\n  {}\n",
            diffs.len(),
            diffs.join("\n  ")
        ))
    }
}

/// Full execution snapshot returned by [`run_elf_bytes_detailed`] for differential JIT/MTVU verification.
struct DetailedElfRun {
    report: ElfRunReport,
    cpu: EeCpuState,
    vu0: VuState,
    vu1: VuState,
    vu1_data: Vec<u8>,
    gs_writes: u64,
    gs_siglblid: u64,
    gs_vram_hash: u64,
    scheduler_ee_cycle: u64,
    jit_stats: Option<JitStats>,
    vu_jit_stats: Option<VuJitStats>,
    mtvu_stats: Option<MtvuStats>,
    mtgs_stats: Option<MtgsStats>,
    gs_record_stats: Option<ps2_core::gs_dump::GsDumpRecordStats>,
}

fn fnv1a_u32_slice(words: &[u32]) -> u64 {
    let mut h = 0xCBF2_9CE4_8422_2325u64;
    for &w in words {
        h ^= u64::from(w);
        h = h.wrapping_mul(0x0000_0100_0000_01B3);
    }
    h
}

fn fnv1a_bytes_u32(bytes: &[u8]) -> u32 {
    let mut h = 0x811C_9DC5u32;
    for &b in bytes {
        h ^= u32::from(b);
        h = h.wrapping_mul(0x0100_0193);
    }
    h
}

fn attach_mtvu_worker(bus: &mut Bus, use_jit: bool, fpu_mode: JitFpuMode) -> Result<(), JitError> {
    let res = if use_jit {
        let vu_cfg = VuJitConfig {
            fpu_mode,
            feature_clamp: None,
            exact_vu1_exit_flags: false,
        };
        // Validate architecture availability synchronously so non-x86_64 hosts return a typed
        // `JitError::UnsupportedArchitecture` without spawning a worker thread or panicking.
        let _probe = VuJit::new(vu_cfg)?;
        bus.attach_mtvu(move || {
            VuJit::new(vu_cfg).unwrap_or_else(|e| {
                unreachable!("VuJit::new succeeded during pre-spawn probe: {e}")
            })
        })
    } else {
        bus.attach_mtvu(|| VuInterpreterRunner)
    };
    if let Err(err) = res {
        tracing::error!(error = %err, "Failed to spawn MTVU worker thread; continuing synchronously");
    }
    Ok(())
}

fn attach_mtgs_worker(
    bus: &mut Bus,
    use_vulkan: bool,
    vulkan_exact_blend: bool,
) -> Result<(), String> {
    if use_vulkan {
        let accuracy = if vulkan_exact_blend {
            ps2_gs::BlendAccuracy::ExactFeedback
        } else {
            ps2_gs::BlendAccuracy::DualSrcFast
        };
        bus.attach_mtgs_vulkan(accuracy)
    } else {
        bus.attach_mtgs().map_err(|e| e.to_string())
    }
}

#[allow(clippy::too_many_arguments)]
fn run_elf_bytes_detailed(
    elf_bytes: &[u8],
    max_cycles: u64,
    use_jit: bool,
    fastmem: bool,
    idle_skip: bool,
    fpu_mode: JitFpuMode,
    use_mtvu: bool,
    use_mtgs: bool,
    use_vulkan: bool,
    vulkan_exact_blend: bool,
) -> Result<DetailedElfRun, ElfRunError> {
    run_elf_bytes_detailed_with_record(
        elf_bytes,
        max_cycles,
        use_jit,
        fastmem,
        idle_skip,
        fpu_mode,
        use_mtvu,
        use_mtgs,
        use_vulkan,
        vulkan_exact_blend,
        None,
    )
}

#[derive(Debug)]
enum ElfRunError {
    Elf(ElfError),
    Jit(JitError),
    Record(String),
}

impl std::fmt::Display for ElfRunError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Elf(err) => err.fmt(f),
            Self::Jit(err) => err.fmt(f),
            Self::Record(msg) => f.write_str(msg),
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn run_elf_bytes_detailed_with_record(
    elf_bytes: &[u8],
    max_cycles: u64,
    use_jit: bool,
    fastmem: bool,
    idle_skip: bool,
    fpu_mode: JitFpuMode,
    use_mtvu: bool,
    use_mtgs: bool,
    use_vulkan: bool,
    vulkan_exact_blend: bool,
    record_gs: Option<&Path>,
) -> Result<DetailedElfRun, ElfRunError> {
    let mut cpu = EeCpuState::new();
    let mut bus = if use_jit && fastmem {
        Bus::new_with_vmem(VmemConfig {
            enable_os_fastmem: true,
        })
    } else {
        Bus::new()
    };
    let mut hle = EeHleState::new();
    let mut jit = if use_jit {
        Some(
            EeJit::new(JitConfig {
                enable_fastmem: fastmem,
                fpu_mode,
                feature_clamp: None,
                enable_idle_skip: idle_skip,
            })
            .map_err(ElfRunError::Jit)?,
        )
    } else {
        None
    };

    let loaded = load_elf32(elf_bytes, &mut cpu, &mut bus).map_err(ElfRunError::Elf)?;
    if use_mtvu {
        attach_mtvu_worker(&mut bus, use_jit, fpu_mode).map_err(ElfRunError::Jit)?;
    }
    if use_mtgs {
        if let Err(err) = attach_mtgs_worker(&mut bus, use_vulkan, vulkan_exact_blend) {
            tracing::error!(error = %err, "Failed to spawn MTGS worker thread; continuing synchronously");
        }
    }
    if let Some(rec_path) = record_gs {
        let writer = ps2_gs_runner::gs_dump::create_gs_dump_file_writer(rec_path).map_err(|e| {
            ElfRunError::Record(format!(
                "failed to create GS dump {}: {e}",
                rec_path.display()
            ))
        })?;
        let crc = fnv1a_bytes_u32(elf_bytes);
        bus.attach_gs_recorder(writer, crc).map_err(|e| {
            ElfRunError::Record(format!(
                "failed to write GS dump header {}: {e}",
                rec_path.display()
            ))
        })?;
    }
    let mut cycles = 0u64;
    let stop_reason = loop {
        if cycles >= max_cycles {
            break RunStopReason::MaxCyclesReached(cycles);
        }
        let chunk = (max_cycles - cycles).min(65_536) as u32;
        let (ran, step_res) = if let Some(ref mut recompiler) = jit {
            recompiler.run_batch_hle(&mut cpu, &mut bus, &mut hle, chunk)
        } else {
            cpu.run_batch_hle(&mut bus, &mut hle, chunk)
        };
        cycles += u64::from(ran);
        match step_res {
            HleStepResult::Continue => {}
            HleStepResult::Exited(code) => break RunStopReason::Exited(code),
            HleStepResult::UnimplementedSyscall { pc, syscall } => {
                break RunStopReason::UnimplementedSyscall { pc, syscall };
            }
            HleStepResult::UnimplementedInstruction {
                pc,
                instr,
                category,
            } => {
                break RunStopReason::UnimplementedInstruction {
                    pc,
                    instr,
                    category,
                };
            }
            HleStepResult::UnimplementedDmaTransfer(info) => {
                break RunStopReason::UnimplementedDmaTransfer(info);
            }
        }
    };

    let mtvu_stats = bus.detach_mtvu();
    let gs_record_stats = match bus.finish_gs_recorder() {
        Some(Ok(st)) => Some(st),
        Some(Err(err)) => {
            return Err(ElfRunError::Record(format!(
                "failed to finalize GS dump: {err}"
            )));
        }
        None => None,
    };
    let mtgs_stats = bus.detach_mtgs();
    let raw_stdout = String::from_utf8_lossy(&bus.stdout_buffer);
    let stdout = normalize_newlines(&raw_stdout);
    let scheduler_ee_cycle = bus.scheduler.current_ee_cycle;
    let jit_stats = jit.as_ref().map(EeJit::stats);
    let vu_jit_stats = jit.as_ref().map(EeJit::vu_stats);
    let gs_vram_hash = fnv1a_u32_slice(&bus.gs.core.vram.words);

    Ok(DetailedElfRun {
        report: ElfRunReport {
            loaded,
            cycles,
            stop_reason,
            stdout,
        },
        cpu,
        vu0: bus.vu0.clone(),
        vu1: bus.vu1.clone(),
        vu1_data: bus.vu_mem[0xC000..0x10000].to_vec(),
        gs_writes: bus.gs.internal_write_count,
        gs_siglblid: bus.gs.siglblid,
        gs_vram_hash,
        scheduler_ee_cycle,
        jit_stats,
        vu_jit_stats,
        mtvu_stats,
        mtgs_stats,
        gs_record_stats,
    })
}

/// Compare synchronous GS and asynchronous Thread-3 `--mtgs` observable outputs (`stop_reason`,
/// byte-exact `stdout`, `GS` internal write count, `SIGLBLID`, and 4 MiB VRAM hash).
fn compare_mtgs_elf_parity(sync_run: &DetailedElfRun, mtgs_run: &DetailedElfRun) -> Option<String> {
    let mut diffs = Vec::new();
    if sync_run.report.stop_reason != mtgs_run.report.stop_reason {
        diffs.push(format!(
            "stop_reason: sync={} vs mtgs={}",
            sync_run.report.stop_reason, mtgs_run.report.stop_reason
        ));
    }
    if sync_run.report.stdout != mtgs_run.report.stdout {
        diffs.push(format!(
            "stdout mismatch:\n{}",
            format_expected_diff(&sync_run.report.stdout, &mtgs_run.report.stdout)
        ));
    }
    if sync_run.gs_writes != mtgs_run.gs_writes {
        diffs.push(format!(
            "gs_writes: sync={} vs mtgs={}",
            sync_run.gs_writes, mtgs_run.gs_writes
        ));
    }
    if sync_run.gs_siglblid != mtgs_run.gs_siglblid {
        diffs.push(format!(
            "gs_siglblid: sync=0x{:016X} vs mtgs=0x{:016X}",
            sync_run.gs_siglblid, mtgs_run.gs_siglblid
        ));
    }
    let is_vulkan = mtgs_run
        .mtgs_stats
        .is_some_and(|s| s.backend_kind_is_vulkan);
    if !is_vulkan && sync_run.gs_vram_hash != mtgs_run.gs_vram_hash {
        diffs.push(format!(
            "gs_vram_hash: sync=0x{:016X} vs mtgs=0x{:016X}",
            sync_run.gs_vram_hash, mtgs_run.gs_vram_hash
        ));
    }
    if diffs.is_empty() {
        None
    } else {
        Some(format!(
            "DIFF-MTGS PARITY FAILURE:\n  {}\n",
            diffs.join("\n  ")
        ))
    }
}

fn format_mtgs_stats_line(st: &MtgsStats) -> String {
    let wait_ms = (st.sync_wait_ns as f64) / 1_000_000.0;
    let backend = if st.backend_kind_is_vulkan {
        "Vulkan"
    } else {
        "SW"
    };
    let base = format!(
        "MTGS ({backend}): batches={} | reg_writes={} | priv_writes={} | syncs={} (wait={wait_ms:.3} ms) [l2h={}, csr={}, busdir={}, vblank={}, explicit={}] | l2h_qwc={} | presents={}",
        st.batches_pushed,
        st.reg_writes_sent,
        st.priv_writes_sent,
        st.sync_total,
        st.sync_local_to_host,
        st.sync_csr_flush_or_reset,
        st.sync_busdir_toggle,
        st.sync_vblank_present,
        st.sync_explicit,
        st.readback_qwcs_pulled,
        st.frames_presented
    );
    if !st.backend_kind_is_vulkan {
        return base;
    }
    let t = st.gs_telemetry;
    let avg_fb = if t.frames_counted > 0 {
        (t.exact_feedback_draws_total as f64) / (t.frames_counted as f64)
    } else {
        0.0
    };
    let avg_submits = if t.frames_counted > 0 {
        (t.vk_submits_total as f64) / (t.frames_counted as f64)
    } else {
        0.0
    };
    let fb = t.exact_feedback_reasons;
    let rb = t.cpu_rb_reasons;
    let tr = t.tex_in_rt_reasons;
    format!(
        "{base}\nVK-GS: dual_src={} | one_one={} | exact_feedback={} (avg={avg_fb:.2}/frame, max={}/frame, last={}, frames={}) [blend_eq={}, c_gt80={}, c_ad={}, pabe={}, date={}, colclamp0={}, dthe16={}, fbmsk={}, afail_rgb={}, forced={}] | rt_copy={} | depth_clear={} | z32_lossy={} | shuffles={} | cpu_rb={} [tex_rt={}, depth_tex={}, clut={}, trx0={}, trx12={}, fmt_sw={}, pcrtc={}, surf={}] | tex_rt_reasons=[fmt={}, subpage={}, diff_fbp={}, bw={}, dim={}, partial={}] | vk_submits={} ({avg_submits:.2}/f) | pipelines={} | disk_cache_hit={} (loaded={}B)",
        t.dual_src_draws_total,
        t.one_one_blend_draws_total,
        t.exact_feedback_draws_total,
        t.exact_feedback_draws_max_frame,
        t.exact_feedback_draws_last_frame,
        t.frames_counted,
        fb.blend_eq,
        fb.c_gt_80,
        fb.c_ad,
        fb.pabe,
        fb.date,
        fb.colclamp0,
        fb.dthe_16bit,
        fb.bitwise_fbmsk,
        fb.afail_rgb_only,
        fb.forced_exact,
        t.rt_fast_copies,
        t.depth_clear_fast_paths,
        t.psmz32_lossy_readbacks,
        t.channel_shuffles_folded,
        t.cpu_rt_readbacks,
        rb.tex_in_rt,
        rb.depth_as_tex,
        rb.clut_from_rt,
        rb.trxdir_0,
        rb.trxdir_1_2,
        rb.format_switch,
        rb.pcrtc_fallback,
        rb.surface_readout,
        tr.fmt_mismatch,
        tr.subpage_tbp,
        tr.different_fbp,
        tr.bw_mismatch,
        tr.dim_exceeds_rt,
        tr.partial_owner,
        t.vk_submits_total,
        t.pipelines_compiled,
        t.pipeline_cache_loaded_from_disk,
        t.pipeline_cache_loaded_bytes,
    )
}

/// Compare synchronous `--jit` and asynchronous `--jit --mtvu` observable outputs (`stop_reason`,
/// byte-exact `stdout`, `GS` internal write count, and `SIGLBLID`).
fn compare_mtvu_elf_parity(sync_run: &DetailedElfRun, mtvu_run: &DetailedElfRun) -> Option<String> {
    let mut diffs = Vec::new();
    if sync_run.report.stop_reason != mtvu_run.report.stop_reason {
        diffs.push(format!(
            "stop_reason: sync={} vs mtvu={}",
            sync_run.report.stop_reason, mtvu_run.report.stop_reason
        ));
    }
    if sync_run.report.stdout != mtvu_run.report.stdout {
        diffs.push(format!(
            "stdout mismatch:\n{}",
            format_expected_diff(&sync_run.report.stdout, &mtvu_run.report.stdout)
        ));
    }
    if sync_run.gs_writes != mtvu_run.gs_writes {
        diffs.push(format!(
            "gs_writes: sync={} vs mtvu={}",
            sync_run.gs_writes, mtvu_run.gs_writes
        ));
    }
    if sync_run.gs_siglblid != mtvu_run.gs_siglblid {
        diffs.push(format!(
            "gs_siglblid: sync=0x{:016X} vs mtvu=0x{:016X}",
            sync_run.gs_siglblid, mtvu_run.gs_siglblid
        ));
    }
    if diffs.is_empty() {
        None
    } else {
        Some(format!(
            "DIFF-MTVU PARITY FAILURE:\n  {}\n",
            diffs.join("\n  ")
        ))
    }
}

fn format_mtvu_stats_lines(st: &MtvuStats) -> String {
    let wait_ms = (st.sync_wait_ns as f64) / 1_000_000.0;
    let d2_fence_pct = st.d2_fenced_fraction() * 100.0;
    let enter_ms = (st.d2_fence_enter_ns as f64) / 1_000_000.0;
    let exit_ms = (st.d2_fence_exit_ns as f64) / 1_000_000.0;
    let avg_enter_ns = st.d2_fence_avg_enter_ns();
    let avg_exit_ns = st.d2_fence_avg_exit_ns();
    let vt = st.vu1_telemetry;
    format!(
        "MTVU: cmds={} | xgkicks={} (path1_qwc={}) | path2={} | syncs={} (skipped_idle={}, wait={wait_ms:.3} ms) [vu1_mem={}, vif1_reg={}, cfc2={}, d1_rb={}, gif={}, gs={}, vif1_ctrl={}, vblank={}, explicit={}] | d2_fence=(entries={}, exits={}, cyc={}, frac={d2_fence_pct:.3}%, enter={enter_ms:.3} ms [{avg_enter_ns:.0} ns/tr], exit={exit_ms:.3} ms [{avg_exit_ns:.0} ns/tr]) | vu1_cyc={} (cap_hits={})\nMTVU-VU1-JIT: vu1_progs={} | hash_hits={} recompiles={} | vu1_jit_cyc={} vu1_interp_cyc={} | vu1_flags={}/{}",
        st.cmds_pushed,
        st.xgkicks_sent,
        st.path1_qwc_sent,
        st.path2_packets_sent,
        st.sync_total,
        st.syncs_skipped_idle,
        st.sync_vu1_mem_read,
        st.sync_vif1_reg_read,
        st.sync_cfc2_vpu_stat,
        st.sync_d1_readback,
        st.sync_gif_path3_or_reg,
        st.sync_gs_privileged,
        st.sync_vif1_ctrl,
        st.sync_vblank,
        st.sync_explicit,
        st.d2_fence_entries,
        st.d2_fence_exits,
        st.d2_fenced_cycles,
        st.vu1_cycles_run,
        st.vu1_kick_cap_hits,
        vt.vu1_programs_compiled,
        vt.epoch_hash_hits,
        vt.epoch_recompiles,
        vt.vu1_jit_cycles,
        vt.vu1_interp_cycles,
        vt.vu1_flags_elided,
        vt.vu1_flags_kept
    )
}

/// Compare reference interpreter and `ps2-jit` final architectural state and scheduler cycles.
/// Returns `None` on exact bit-for-bit parity, or `Some(report)` describing every divergence.
fn compare_ee_run_parity(interp: &DetailedElfRun, jit: &DetailedElfRun) -> Option<String> {
    let mut diffs = Vec::new();
    if interp.report.stop_reason != jit.report.stop_reason {
        diffs.push(format!(
            "stop_reason: interp={} vs jit={}",
            interp.report.stop_reason, jit.report.stop_reason
        ));
    }
    if interp.report.cycles != jit.report.cycles {
        diffs.push(format!(
            "cycles: interp={} vs jit={}",
            interp.report.cycles, jit.report.cycles
        ));
    }
    if interp.scheduler_ee_cycle != jit.scheduler_ee_cycle {
        diffs.push(format!(
            "scheduler_ee_cycle: interp={} vs jit={}",
            interp.scheduler_ee_cycle, jit.scheduler_ee_cycle
        ));
    }
    if interp.cpu.pc != jit.cpu.pc {
        diffs.push(format!(
            "pc: interp=0x{:08X} vs jit=0x{:08X}",
            interp.cpu.pc, jit.cpu.pc
        ));
    }
    if interp.cpu.next_pc != jit.cpu.next_pc {
        diffs.push(format!(
            "next_pc: interp=0x{:08X} vs jit=0x{:08X}",
            interp.cpu.next_pc, jit.cpu.next_pc
        ));
    }
    if interp.cpu.in_delay_slot != jit.cpu.in_delay_slot {
        diffs.push(format!(
            "in_delay_slot: interp={} vs jit={}",
            interp.cpu.in_delay_slot, jit.cpu.in_delay_slot
        ));
    }
    if interp.cpu.sa != jit.cpu.sa {
        diffs.push(format!(
            "sa: interp=0x{:X} vs jit=0x{:X}",
            interp.cpu.sa, jit.cpu.sa
        ));
    }
    if interp.cpu.hi != jit.cpu.hi {
        diffs.push(format!(
            "hi: interp=0x{:032X} vs jit=0x{:032X}",
            interp.cpu.hi.0, jit.cpu.hi.0
        ));
    }
    if interp.cpu.lo != jit.cpu.lo {
        diffs.push(format!(
            "lo: interp=0x{:032X} vs jit=0x{:032X}",
            interp.cpu.lo.0, jit.cpu.lo.0
        ));
    }
    for i in 0..32usize {
        if interp.cpu.gpr[i] != jit.cpu.gpr[i] {
            diffs.push(format!(
                "gpr[{i}] ({}): interp=0x{:032X} vs jit=0x{:032X}",
                MIPS_GPR_NAMES[i], interp.cpu.gpr[i].0, jit.cpu.gpr[i].0
            ));
        }
    }
    for i in 0..32usize {
        if interp.cpu.fpr[i] != jit.cpu.fpr[i] {
            diffs.push(format!(
                "fpr[{i}]: interp=0x{:08X} vs jit=0x{:08X}",
                interp.cpu.fpr[i], jit.cpu.fpr[i]
            ));
        }
    }
    if interp.cpu.fcr31 != jit.cpu.fcr31 {
        diffs.push(format!(
            "fcr31: interp=0x{:08X} vs jit=0x{:08X}",
            interp.cpu.fcr31, jit.cpu.fcr31
        ));
    }
    if interp.cpu.facc != jit.cpu.facc {
        diffs.push(format!(
            "facc: interp=0x{:08X} vs jit=0x{:08X}",
            interp.cpu.facc, jit.cpu.facc
        ));
    }
    for i in 0..32usize {
        if interp.cpu.cop0_regs[i] != jit.cpu.cop0_regs[i] {
            diffs.push(format!(
                "cop0[{i}]: interp=0x{:08X} vs jit=0x{:08X}",
                interp.cpu.cop0_regs[i], jit.cpu.cop0_regs[i]
            ));
        }
    }
    if interp.cpu.cop0_pccr != jit.cpu.cop0_pccr {
        diffs.push(format!(
            "cop0_pccr: interp=0x{:08X} vs jit=0x{:08X}",
            interp.cpu.cop0_pccr, jit.cpu.cop0_pccr
        ));
    }
    if interp.cpu.cop0_pcr != jit.cpu.cop0_pcr {
        diffs.push(format!(
            "cop0_pcr: interp={:?} vs jit={:?}",
            interp.cpu.cop0_pcr, jit.cpu.cop0_pcr
        ));
    }
    if interp.vu0.vf != jit.vu0.vf
        || interp.vu0.acc != jit.vu0.acc
        || interp.vu0.vi != jit.vu0.vi
        || interp.vu0.status_flag != jit.vu0.status_flag
        || interp.vu0.mac_flag != jit.vu0.mac_flag
        || interp.vu0.clip_flag != jit.vu0.clip_flag
        || interp.vu0.q != jit.vu0.q
        || interp.vu0.r != jit.vu0.r
        || interp.vu0.i != jit.vu0.i
        || interp.vu0.tpc != jit.vu0.tpc
        || interp.vu0.running != jit.vu0.running
    {
        diffs.push(format!(
            "vu0 architectural mismatch: interp=(tpc=0x{:03X}, run={}, mac=0x{:04X}, stat=0x{:03X}, clip=0x{:06X}) vs jit=(tpc=0x{:03X}, run={}, mac=0x{:04X}, stat=0x{:03X}, clip=0x{:06X})",
            interp.vu0.tpc,
            interp.vu0.running,
            interp.vu0.mac_flag,
            interp.vu0.status_flag,
            interp.vu0.clip_flag,
            jit.vu0.tpc,
            jit.vu0.running,
            jit.vu0.mac_flag,
            jit.vu0.status_flag,
            jit.vu0.clip_flag
        ));
    }
    if interp.vu1.vf != jit.vu1.vf
        || interp.vu1.acc != jit.vu1.acc
        || interp.vu1.vi != jit.vu1.vi
        || interp.vu1.q != jit.vu1.q
        || interp.vu1.p != jit.vu1.p
        || interp.vu1.r != jit.vu1.r
        || interp.vu1.i != jit.vu1.i
        || interp.vu1.tpc != jit.vu1.tpc
        || interp.vu1.running != jit.vu1.running
        || interp.vu1_data != jit.vu1_data
    {
        diffs.push(format!(
            "vu1 observable mismatch: interp=(tpc=0x{:03X}, run={}, data_eq={}) vs jit=(tpc=0x{:03X}, run={})",
            interp.vu1.tpc,
            interp.vu1.running,
            interp.vu1_data == jit.vu1_data,
            jit.vu1.tpc,
            jit.vu1.running
        ));
    }
    if interp.report.stdout != jit.report.stdout {
        diffs.push(format!(
            "stdout mismatch:\n{}",
            format_expected_diff(&interp.report.stdout, &jit.report.stdout)
        ));
    }

    if diffs.is_empty() {
        None
    } else {
        Some(format!(
            "DIFF-JIT PARITY FAILURE:\n  {}\n",
            diffs.join("\n  ")
        ))
    }
}

/// Pinpoint the earliest cycle window where `ps2-jit` diverges from the reference interpreter on
/// a single ELF binary (invoked only when `--diff-jit <elf>` reports a mismatch).
fn diagnose_first_jit_divergence(elf_bytes: &[u8], max_cycles: u64, fastmem: bool) -> String {
    let mut cpu_i = EeCpuState::new();
    let mut bus_i = Bus::new();
    let mut hle_i = EeHleState::new();
    let mut cpu_j = EeCpuState::new();
    let mut bus_j = if fastmem {
        Bus::new_with_vmem(VmemConfig {
            enable_os_fastmem: true,
        })
    } else {
        Bus::new()
    };
    let mut hle_j = EeHleState::new();
    let mut jit = match EeJit::new(JitConfig {
        enable_fastmem: fastmem,
        fpu_mode: JitFpuMode::Exact,
        feature_clamp: None,
        enable_idle_skip: false,
    }) {
        Ok(jit) => jit,
        Err(err) => return format!("lockstep diagnosis unavailable ({err})"),
    };

    if load_elf32(elf_bytes, &mut cpu_i, &mut bus_i).is_err()
        || load_elf32(elf_bytes, &mut cpu_j, &mut bus_j).is_err()
    {
        return "lockstep diagnosis unavailable (ELF load failed)".to_owned();
    }

    let limit = max_cycles.min(2_000_000);
    let mut cycles = 0u64;
    while cycles < limit {
        let pre_pc = cpu_i.pc;
        let step_budget = (limit - cycles).min(256) as u32;
        let (ri, si) = cpu_i.run_batch_hle(&mut bus_i, &mut hle_i, step_budget);
        let (rj, sj) = jit.run_batch_hle(&mut cpu_j, &mut bus_j, &mut hle_j, step_budget);
        cycles += u64::from(ri);
        if ri != rj
            || si != sj
            || cpu_i.pc != cpu_j.pc
            || cpu_i.gpr != cpu_j.gpr
            || cpu_i.hi != cpu_j.hi
            || cpu_i.lo != cpu_j.lo
            || cpu_i.cop0_regs != cpu_j.cop0_regs
            || bus_i.scheduler.current_ee_cycle != bus_j.scheduler.current_ee_cycle
            || bus_i.stdout_buffer != bus_j.stdout_buffer
        {
            return format!(
                "First divergence in [{}, {}] (window start PC=0x{pre_pc:08X}): interp_pc=0x{:08X} (ran={ri}, sched={}) vs jit_pc=0x{:08X} (ran={rj}, sched={})",
                cycles.saturating_sub(u64::from(ri)),
                cycles,
                cpu_i.pc,
                bus_i.scheduler.current_ee_cycle,
                cpu_j.pc,
                bus_j.scheduler.current_ee_cycle
            );
        }
        if !matches!(si, HleStepResult::Continue) {
            break;
        }
    }
    format!("No divergence detected within first {limit} cycles")
}

/// Load and execute an ELF32 binary image headlessly for up to `max_cycles` EE cycles using the
/// reference Step 5c interpreter.
pub fn run_elf_bytes(elf_bytes: &[u8], max_cycles: u64) -> Result<ElfRunReport, ElfError> {
    run_elf_bytes_detailed(
        elf_bytes,
        max_cycles,
        false,
        false,
        false,
        JitFpuMode::Exact,
        false,
        false,
        false,
        false,
    )
    .map(|d| d.report)
    .map_err(|err| match err {
        ElfRunError::Elf(e) => e,
        ElfRunError::Jit(_) | ElfRunError::Record(_) => {
            unreachable!("use_jit and record_gs were disabled")
        }
    })
}

/// Normalize CRLF (`\r\n`) to LF (`\n`) for cross-platform `.expected` comparison.
pub fn normalize_newlines(input: &str) -> String {
    input.replace("\r\n", "\n")
}

/// Format a unified diff between `expected` and `actual`.
pub fn format_expected_diff(expected: &str, actual: &str) -> String {
    let diff = TextDiff::from_lines(expected, actual);
    diff.unified_diff()
        .context_radius(3)
        .header("expected (.expected)", "actual (EE stdout)")
        .to_string()
}

fn run_single_elf_file(
    elf_path: &Path,
    max_cycles: u64,
    mode: EeExecMode,
    record_gs: Option<&Path>,
) -> ExitCode {
    let elf_bytes = match fs::read(elf_path) {
        Ok(bytes) => bytes,
        Err(err) => {
            eprintln!("ERROR: failed to read ELF {}: {err}", elf_path.display());
            return ExitCode::FAILURE;
        }
    };

    let mut diff_failure: Option<String> = None;
    let mut jit_stats_line: Option<String> = None;
    let (stdout, stop_reason, cycles, entry_pc, label) = if is_irx_binary(&elf_bytes) {
        match mode {
            EeExecMode::Interpreter { .. } => {
                let detailed = match run_irx_bytes_detailed(&elf_bytes, max_cycles, false) {
                    Ok(rep) => rep,
                    Err(err) => {
                        eprintln!("ERROR: failed to load IRX {}: {err}", elf_path.display());
                        return ExitCode::FAILURE;
                    }
                };
                (
                    detailed.report.stdout,
                    detailed.report.stop_reason,
                    detailed.report.iop_cycles,
                    detailed.report.loaded.entry_pc,
                    "IOP",
                )
            }
            EeExecMode::Jit { .. } | EeExecMode::DiffMtvu { .. } | EeExecMode::DiffMtgs { .. } => {
                let detailed = match run_irx_bytes_detailed(&elf_bytes, max_cycles, true) {
                    Ok(rep) => rep,
                    Err(err) => {
                        eprintln!("ERROR: failed to load IRX {}: {err}", elf_path.display());
                        return ExitCode::FAILURE;
                    }
                };
                if let Some(st) = detailed.iop_jit_stats {
                    jit_stats_line = Some(format!(
                        "=== IOP-JIT: compiled={}, executed={}, links={}/{}, smc_inv={}, bytes={} ===",
                        st.blocks_compiled,
                        st.blocks_executed,
                        st.links_patched,
                        st.links_unlinked,
                        st.smc_invalidations,
                        st.bytes_emitted
                    ));
                }
                (
                    detailed.report.stdout,
                    detailed.report.stop_reason,
                    detailed.report.iop_cycles,
                    detailed.report.loaded.entry_pc,
                    "IOP-JIT",
                )
            }
            EeExecMode::DiffJit { .. } => {
                let interp = match run_irx_bytes_detailed(&elf_bytes, max_cycles, false) {
                    Ok(rep) => rep,
                    Err(err) => {
                        eprintln!("ERROR: failed to load IRX {}: {err}", elf_path.display());
                        return ExitCode::FAILURE;
                    }
                };
                let jit = match run_irx_bytes_detailed(&elf_bytes, max_cycles, true) {
                    Ok(rep) => rep,
                    Err(err) => {
                        eprintln!("ERROR: failed to load IRX {}: {err}", elf_path.display());
                        return ExitCode::FAILURE;
                    }
                };
                if let Some(st) = jit.iop_jit_stats {
                    jit_stats_line = Some(format!(
                        "=== IOP-JIT: compiled={}, executed={}, links={}/{}, smc_inv={}, bytes={} ===",
                        st.blocks_compiled,
                        st.blocks_executed,
                        st.links_patched,
                        st.links_unlinked,
                        st.smc_invalidations,
                        st.bytes_emitted
                    ));
                }
                diff_failure = compare_iop_run_parity(&interp, &jit);
                (
                    jit.report.stdout,
                    jit.report.stop_reason,
                    jit.report.iop_cycles,
                    jit.report.loaded.entry_pc,
                    "IOP-DIF",
                )
            }
        }
    } else {
        match mode {
            EeExecMode::Interpreter {
                mtvu,
                mtgs,
                vulkan,
                vulkan_exact_blend,
            } => {
                let detailed = match run_elf_bytes_detailed_with_record(
                    &elf_bytes,
                    max_cycles,
                    false,
                    false,
                    false,
                    JitFpuMode::Exact,
                    mtvu,
                    mtgs,
                    vulkan,
                    vulkan_exact_blend,
                    record_gs,
                ) {
                    Ok(rep) => rep,
                    Err(ElfRunError::Elf(err)) => {
                        eprintln!("ERROR: failed to load ELF {}: {err}", elf_path.display());
                        return ExitCode::FAILURE;
                    }
                    Err(ElfRunError::Jit(err)) => {
                        eprintln!("ERROR: {err}");
                        return ExitCode::FAILURE;
                    }
                    Err(ElfRunError::Record(err)) => {
                        eprintln!("ERROR: {err}");
                        return ExitCode::FAILURE;
                    }
                };
                let mut lines = Vec::new();
                if let Some(ref mst) = detailed.mtvu_stats {
                    lines.push(format_mtvu_stats_lines(mst));
                }
                if let Some(ref gst) = detailed.mtgs_stats {
                    lines.push(format_mtgs_stats_line(gst));
                }
                if let (Some(rec_path), Some(rst)) = (record_gs, detailed.gs_record_stats) {
                    lines.push(format!(
                        "Recorded GS dump {}: raw_bytes={}, transfers={} ({} QWC), vsyncs={}, readfifo2={} ({} QWC), regs={}, truncated={}",
                        rec_path.display(),
                        rst.bytes_written,
                        rst.transfer_opcodes,
                        rst.qwcs_recorded,
                        rst.vsync_opcodes,
                        rst.read_fifo2_opcodes,
                        rst.read_fifo2_qwcs,
                        rst.registers_opcodes,
                        rst.truncated_by_limit
                    ));
                }
                if !lines.is_empty() {
                    jit_stats_line = Some(lines.join("\n"));
                }
                (
                    detailed.report.stdout,
                    detailed.report.stop_reason,
                    detailed.report.cycles,
                    detailed.report.loaded.entry_pc,
                    match (mtvu, mtgs) {
                        (true, true) => "EE-MTVU+MTGS",
                        (true, false) => "EE-MTVU",
                        (false, true) => "EE-MTGS",
                        (false, false) => "EE",
                    },
                )
            }
            EeExecMode::Jit {
                fastmem,
                idle_skip,
                fpu_mode,
                mtvu,
                mtgs,
                vulkan,
                vulkan_exact_blend,
            } => {
                let detailed = match run_elf_bytes_detailed_with_record(
                    &elf_bytes,
                    max_cycles,
                    true,
                    fastmem,
                    idle_skip,
                    fpu_mode,
                    mtvu,
                    mtgs,
                    vulkan,
                    vulkan_exact_blend,
                    record_gs,
                ) {
                    Ok(rep) => rep,
                    Err(ElfRunError::Elf(err)) => {
                        eprintln!("ERROR: failed to load ELF {}: {err}", elf_path.display());
                        return ExitCode::FAILURE;
                    }
                    Err(ElfRunError::Jit(err)) => {
                        eprintln!("ERROR: {err}");
                        return ExitCode::FAILURE;
                    }
                    Err(ElfRunError::Record(err)) => {
                        eprintln!("ERROR: {err}");
                        return ExitCode::FAILURE;
                    }
                };
                if let Some(st) = detailed.jit_stats {
                    let mut line = format!(
                        "=== JIT ({}): compiled={}, executed={}, links={}/{}, smc_inv={}, icache_inv={}, tlb_inv={}, bytes={} ===",
                        mode.label(),
                        st.blocks_compiled,
                        st.blocks_executed,
                        st.links_patched,
                        st.links_unlinked,
                        st.smc_invalidations,
                        st.icache_invalidations,
                        st.tlb_invalidations,
                        st.bytes_emitted
                    );
                    if let Some(vst) = detailed.vu_jit_stats {
                        if vst.vu0_jit_cycles
                            + vst.vu0_interp_cycles
                            + vst.vu1_jit_cycles
                            + vst.vu1_interp_cycles
                            > 0
                        {
                            line.push_str(&format!(
                                "\n=== VU-JIT: vu0_progs={} vu1_progs={} | vu0={}/{} vu1={}/{} | flags_elided={}/{} ===",
                                vst.vu0_programs_compiled,
                                vst.vu1_programs_compiled,
                                vst.vu0_jit_cycles,
                                vst.vu0_interp_cycles,
                                vst.vu1_jit_cycles,
                                vst.vu1_interp_cycles,
                                vst.vu0_flags_elided + vst.vu1_flags_elided,
                                vst.vu0_flags_kept + vst.vu1_flags_kept
                            ));
                        }
                    }
                    if let Some(ref mst) = detailed.mtvu_stats {
                        line.push('\n');
                        line.push_str(&format_mtvu_stats_lines(mst));
                    }
                    if let Some(ref gst) = detailed.mtgs_stats {
                        line.push('\n');
                        line.push_str(&format_mtgs_stats_line(gst));
                    }
                    if let (Some(rec_path), Some(rst)) = (record_gs, detailed.gs_record_stats) {
                        line.push_str(&format!(
                            "\nRecorded GS dump {}: raw_bytes={}, transfers={} ({} QWC), vsyncs={}, readfifo2={} ({} QWC), regs={}, truncated={}",
                            rec_path.display(),
                            rst.bytes_written,
                            rst.transfer_opcodes,
                            rst.qwcs_recorded,
                            rst.vsync_opcodes,
                            rst.read_fifo2_opcodes,
                            rst.read_fifo2_qwcs,
                            rst.registers_opcodes,
                            rst.truncated_by_limit
                        ));
                    }
                    jit_stats_line = Some(line);
                }
                (
                    detailed.report.stdout,
                    detailed.report.stop_reason,
                    detailed.report.cycles,
                    detailed.report.loaded.entry_pc,
                    match (mtvu, mtgs, vulkan) {
                        (true, true, true) => "EE-3VK",
                        (true, true, false) => "EE-3THR",
                        (true, false, _) => "EE-MTVU",
                        (false, true, true) => "EE-VKGS",
                        (false, true, false) => "EE-MTGS",
                        (false, false, _) => "EE-JIT",
                    },
                )
            }
            EeExecMode::DiffJit { fastmem, idle_skip } => {
                let interp = match run_elf_bytes_detailed(
                    &elf_bytes,
                    max_cycles,
                    false,
                    false,
                    false,
                    JitFpuMode::Exact,
                    false,
                    false,
                    false,
                    false,
                ) {
                    Ok(rep) => rep,
                    Err(err) => {
                        eprintln!("ERROR: failed to load ELF {}: {err}", elf_path.display());
                        return ExitCode::FAILURE;
                    }
                };
                let jit = match run_elf_bytes_detailed(
                    &elf_bytes,
                    max_cycles,
                    true,
                    fastmem,
                    idle_skip,
                    JitFpuMode::Exact,
                    false,
                    false,
                    false,
                    false,
                ) {
                    Ok(rep) => rep,
                    Err(err) => {
                        eprintln!("ERROR: failed to load ELF {}: {err}", elf_path.display());
                        return ExitCode::FAILURE;
                    }
                };
                if let Some(st) = jit.jit_stats {
                    jit_stats_line = Some(format!(
                        "=== JIT ({}): compiled={}, executed={}, links={}/{}, smc_inv={}, icache_inv={}, tlb_inv={}, idle_skip={}, bytes={} ===",
                        mode.label(),
                        st.blocks_compiled,
                        st.blocks_executed,
                        st.links_patched,
                        st.links_unlinked,
                        st.smc_invalidations,
                        st.icache_invalidations,
                        st.tlb_invalidations,
                        st.idle_skip_cycles,
                        st.bytes_emitted
                    ));
                }
                if let Some(mut mismatch) = compare_ee_run_parity(&interp, &jit) {
                    mismatch.push_str(&format!(
                        "  {}\n",
                        diagnose_first_jit_divergence(&elf_bytes, max_cycles, fastmem)
                    ));
                    diff_failure = Some(mismatch);
                }
                (
                    jit.report.stdout,
                    jit.report.stop_reason,
                    jit.report.cycles,
                    jit.report.loaded.entry_pc,
                    "EE-DIFF-JIT",
                )
            }
            EeExecMode::DiffMtvu {
                fastmem,
                idle_skip,
                fpu_mode,
            } => {
                let sync_run = match run_elf_bytes_detailed(
                    &elf_bytes, max_cycles, true, fastmem, idle_skip, fpu_mode, false, false,
                    false, false,
                ) {
                    Ok(rep) => rep,
                    Err(err) => {
                        eprintln!("ERROR: failed to load ELF {}: {err}", elf_path.display());
                        return ExitCode::FAILURE;
                    }
                };
                let mtvu_run = match run_elf_bytes_detailed(
                    &elf_bytes, max_cycles, true, fastmem, idle_skip, fpu_mode, true, false, false,
                    false,
                ) {
                    Ok(rep) => rep,
                    Err(err) => {
                        eprintln!("ERROR: failed to load ELF {}: {err}", elf_path.display());
                        return ExitCode::FAILURE;
                    }
                };
                if let Some(ref mst) = mtvu_run.mtvu_stats {
                    jit_stats_line = Some(format_mtvu_stats_lines(mst));
                }
                diff_failure = compare_mtvu_elf_parity(&sync_run, &mtvu_run);
                (
                    mtvu_run.report.stdout,
                    mtvu_run.report.stop_reason,
                    mtvu_run.report.cycles,
                    mtvu_run.report.loaded.entry_pc,
                    "EE-DMTVU",
                )
            }
            EeExecMode::DiffMtgs {
                fastmem,
                idle_skip,
                fpu_mode,
                mtvu,
                vulkan,
                vulkan_exact_blend,
            } => {
                let sync_run = match run_elf_bytes_detailed(
                    &elf_bytes, max_cycles, true, fastmem, idle_skip, fpu_mode, mtvu, false, false,
                    false,
                ) {
                    Ok(rep) => rep,
                    Err(err) => {
                        eprintln!("ERROR: failed to load ELF {}: {err}", elf_path.display());
                        return ExitCode::FAILURE;
                    }
                };
                let mtgs_run = match run_elf_bytes_detailed(
                    &elf_bytes,
                    max_cycles,
                    true,
                    fastmem,
                    idle_skip,
                    fpu_mode,
                    mtvu,
                    true,
                    vulkan,
                    vulkan_exact_blend,
                ) {
                    Ok(rep) => rep,
                    Err(err) => {
                        eprintln!("ERROR: failed to load ELF {}: {err}", elf_path.display());
                        return ExitCode::FAILURE;
                    }
                };
                if let Some(ref gst) = mtgs_run.mtgs_stats {
                    jit_stats_line = Some(format_mtgs_stats_line(gst));
                }
                diff_failure = compare_mtgs_elf_parity(&sync_run, &mtgs_run);
                (
                    mtgs_run.report.stdout,
                    mtgs_run.report.stop_reason,
                    mtgs_run.report.cycles,
                    mtgs_run.report.loaded.entry_pc,
                    if vulkan { "EE-DVK" } else { "EE-DMTGS" },
                )
            }
        }
    };

    println!("=== {label} STDOUT ({}) ===", elf_path.display());
    print!("{stdout}");
    if !stdout.ends_with('\n') && !stdout.is_empty() {
        println!();
    }
    println!(
        "=== STOP: {} after {} cycles (entry=0x{:08X}) ===",
        stop_reason, cycles, entry_pc
    );
    if let Some(ref line) = jit_stats_line {
        println!("{line}");
    }
    if let Some(ref mismatch) = diff_failure {
        eprint!("{mismatch}");
        println!("RESULT: FAIL-DIFF-JIT ({})", elf_path.display());
        return ExitCode::FAILURE;
    }

    let expected_path = elf_path.with_extension("expected");
    if expected_path.exists() {
        match fs::read_to_string(&expected_path) {
            Ok(raw_expected) => {
                let expected = normalize_newlines(&raw_expected);
                if stdout == expected {
                    println!("RESULT: PASS ({})", elf_path.display());
                    ExitCode::SUCCESS
                } else {
                    println!("RESULT: FAIL ({})", elf_path.display());
                    print!("{}", format_expected_diff(&expected, &stdout));
                    ExitCode::FAILURE
                }
            }
            Err(err) => {
                eprintln!(
                    "ERROR: failed to read expected file {}: {err}",
                    expected_path.display()
                );
                ExitCode::FAILURE
            }
        }
    } else {
        ExitCode::SUCCESS
    }
}

/// Canonical list of all 35 suites in the Phase 1 Hardware Gate (`23` EE + `5` DMAC/SPR + `7` `cpu/iop`).
pub const PHASE1_HW_GATE_SUITES: [&str; 35] = [
    // 23 EE CPU, COP0, COP1 FPU, MMI SIMD, and Memory suites
    "cpu/ee/alu.elf",
    "cpu/ee/branch.elf",
    "cpu/ee/branchdelay.elf",
    "cpu/ee/lsu.elf",
    "cpu/ee/lsudelay.elf",
    "cpu/ee/muldiv.elf",
    "cpu/ee_cop0/performance.elf",
    "cpu/ee_fpu/arithmetic.elf",
    "cpu/ee_fpu/branch.elf",
    "cpu/ee_fpu/branchdelay.elf",
    "cpu/ee_fpu/compare.elf",
    "cpu/ee_fpu/convert.elf",
    "cpu/ee_fpu/fcr.elf",
    "cpu/ee_fpu/muldiv.elf",
    "cpu/ee_fpu/sqrt.elf",
    "cpu/ee_fpu/transfer.elf",
    "cpu/ee_simd/arithmetic.elf",
    "cpu/ee_simd/compare.elf",
    "cpu/ee_simd/funnel.elf",
    "cpu/ee_simd/logic.elf",
    "cpu/ee_simd/muldiv.elf",
    "cpu/ee_simd/shuffle.elf",
    "memory/ee/default.elf",
    // 5 EE DMAC & Scratchpad DMA suites
    "dma/dmac/cpcond.elf",
    "dma/dmac/tagintr.elf",
    "dma/spr/chain.elf",
    "dma/spr/interleave.elf",
    "dma/spr/normal.elf",
    // 7 R3000A IOP CPU suites
    "cpu/iop/alu.irx",
    "cpu/iop/branch.irx",
    "cpu/iop/branchdelay.irx",
    "cpu/iop/hilodelay.irx",
    "cpu/iop/lsu.irx",
    "cpu/iop/lsudelay.irx",
    "cpu/iop/muldiv.irx",
];

/// Canonical list of all 17 suites in the Phase 2a Hardware Gate (`2` `cpu/vu0_macro` + `7` `vu/` + `6` `dma/vif` + `2` `gs/`).
pub const PHASE2A_HW_GATE_SUITES: [&str; 17] = [
    "cpu/vu0_macro/integer.elf",
    "cpu/vu0_macro/transfer.elf",
    "vu/games/triace.elf",
    "vu/lower/branch.elf",
    "vu/lower/efu.elf",
    "vu/lower/fdivdelay.elf",
    "vu/lower/integer.elf",
    "vu/lower/random.elf",
    "vu/upper/clip.elf",
    "dma/vif/basic.elf",
    "dma/vif/intstall.elf",
    "dma/vif/mskpath3.elf",
    "dma/vif/stcycl.elf",
    "dma/vif/stmod.elf",
    "dma/vif/unpack.elf",
    "gs/label.elf",
    "gs/signal.elf",
];

/// Canonical list of all 26 Phase 3a Step 5a Kernel HLE Gate suites (`10` `kernel/ee/*` + `16` `kernel/iop/*`).
pub const PHASE3A_KERNEL_GATE_SUITES: [&str; 26] = [
    // 10 EE kernel interrupt & thread suites
    "kernel/ee/interrupt/dmac_order.elf",
    "kernel/ee/interrupt/intc_order.elf",
    "kernel/ee/thread/delete.elf",
    "kernel/ee/thread/exit.elf",
    "kernel/ee/thread/resume.elf",
    "kernel/ee/thread/sleep.elf",
    "kernel/ee/thread/stat.elf",
    "kernel/ee/thread/suspend.elf",
    "kernel/ee/thread/terminate.elf",
    "kernel/ee/thread/wakeup.elf",
    // 16 IOP kernel eventflag, interrupt, libc, messagebox, thread, and vpool suites
    "kernel/iop/eventflag/delete.irx",
    "kernel/iop/eventflag/poll.irx",
    "kernel/iop/interrupt/register.irx",
    "kernel/iop/interrupt/release.irx",
    "kernel/iop/libc/sprintf.irx",
    "kernel/iop/libc/strtok.irx",
    "kernel/iop/messagebox/poll.irx",
    "kernel/iop/messagebox/receive.irx",
    "kernel/iop/messagebox/send.irx",
    "kernel/iop/thread/cancelwakeup.irx",
    "kernel/iop/thread/create.irx",
    "kernel/iop/thread/delete.irx",
    "kernel/iop/thread/releasewait.irx",
    "kernel/iop/thread/stat.irx",
    "kernel/iop/vpool/create.irx",
    "kernel/iop/vpool/pallocate.irx",
];

/// Checked-in list of gate suites explicitly deferred from blocking CI / gate exit code.
pub const DEFERRED_GATE_SUITES: [(&str, &str); 1] = [(
    "vu/lower/efu.elf",
    "partial: 184/208 vectors; see HARDWARE_NOTES.md EFU section",
)];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum GateOutcome {
    Pass,
    Deferred(&'static str),
    Fail,
}

fn deferred_gate_reason(rel_path: &str) -> Option<&'static str> {
    DEFERRED_GATE_SUITES
        .iter()
        .find(|&&(suite, _)| suite == rel_path)
        .map(|&(_, reason)| reason)
}

fn evaluate_gate_outcome(rel_path: &str, is_pass: bool) -> GateOutcome {
    if is_pass {
        GateOutcome::Pass
    } else if let Some(reason) = deferred_gate_reason(rel_path) {
        GateOutcome::Deferred(reason)
    } else {
        GateOutcome::Fail
    }
}

/// Accept either `<repo>/tests` directly or a cloned `ps2autotests` repository root containing `tests/cpu`.
fn resolve_tests_dir(path: &Path) -> PathBuf {
    let nested = path.join("tests");
    if !path.join("cpu").exists() && nested.join("cpu").is_dir() {
        nested
    } else {
        path.to_path_buf()
    }
}

struct SuiteExecSummary {
    target_label: &'static str,
    cycles: u64,
    ee_cycles: u64,
    iop_cycles: u64,
    outcome: GateOutcome,
    stop_display: String,
    failure_diff: Option<String>,
    mtvu_stats: Option<MtvuStats>,
}

fn execute_suite_bytes(
    rel_path: &str,
    bin_bytes: &[u8],
    expected: &str,
    max_cycles: u64,
    mode: EeExecMode,
) -> SuiteExecSummary {
    let mut diff_mismatch: Option<String> = None;
    let mut suite_mtvu_stats: Option<MtvuStats> = None;
    let (stdout, stop_reason, cycles, ee_cycles, iop_cycles, target_label) =
        if is_irx_binary(bin_bytes) {
            match mode {
                EeExecMode::Interpreter { .. } => {
                    match run_irx_bytes_detailed(bin_bytes, max_cycles, false) {
                        Ok(d) => (
                            d.report.stdout,
                            d.report.stop_reason,
                            d.report.iop_cycles,
                            0,
                            d.report.iop_cycles,
                            "IOP",
                        ),
                        Err(err) => {
                            return SuiteExecSummary {
                                target_label: "IOP",
                                cycles: 0,
                                ee_cycles: 0,
                                iop_cycles: 0,
                                outcome: GateOutcome::Fail,
                                stop_display: format!("LoadError({err})"),
                                failure_diff: Some(format!("IRX load error: {err}\n")),
                                mtvu_stats: None,
                            };
                        }
                    }
                }
                EeExecMode::Jit { .. }
                | EeExecMode::DiffMtvu { .. }
                | EeExecMode::DiffMtgs { .. } => {
                    match run_irx_bytes_detailed(bin_bytes, max_cycles, true) {
                        Ok(d) => (
                            d.report.stdout,
                            d.report.stop_reason,
                            d.report.iop_cycles,
                            0,
                            d.report.iop_cycles,
                            "IOP-JIT",
                        ),
                        Err(err) => {
                            return SuiteExecSummary {
                                target_label: "IOP-JIT",
                                cycles: 0,
                                ee_cycles: 0,
                                iop_cycles: 0,
                                outcome: GateOutcome::Fail,
                                stop_display: format!("LoadError({err})"),
                                failure_diff: Some(format!("IRX load error: {err}\n")),
                                mtvu_stats: None,
                            };
                        }
                    }
                }
                EeExecMode::DiffJit { .. } => {
                    let interp = match run_irx_bytes_detailed(bin_bytes, max_cycles, false) {
                        Ok(d) => d,
                        Err(err) => {
                            return SuiteExecSummary {
                                target_label: "IOP-DIF",
                                cycles: 0,
                                ee_cycles: 0,
                                iop_cycles: 0,
                                outcome: GateOutcome::Fail,
                                stop_display: format!("LoadError({err})"),
                                failure_diff: Some(format!("IRX load error: {err}\n")),
                                mtvu_stats: None,
                            };
                        }
                    };
                    let jit = match run_irx_bytes_detailed(bin_bytes, max_cycles, true) {
                        Ok(d) => d,
                        Err(err) => {
                            return SuiteExecSummary {
                                target_label: "IOP-DIF",
                                cycles: 0,
                                ee_cycles: 0,
                                iop_cycles: 0,
                                outcome: GateOutcome::Fail,
                                stop_display: format!("LoadError({err})"),
                                failure_diff: Some(format!("IRX load error: {err}\n")),
                                mtvu_stats: None,
                            };
                        }
                    };
                    diff_mismatch = compare_iop_run_parity(&interp, &jit);
                    (
                        jit.report.stdout,
                        jit.report.stop_reason,
                        jit.report.iop_cycles,
                        0,
                        jit.report.iop_cycles,
                        "IOP-DIF",
                    )
                }
            }
        } else {
            match mode {
                EeExecMode::Interpreter {
                    mtvu,
                    mtgs,
                    vulkan,
                    vulkan_exact_blend,
                } => {
                    match run_elf_bytes_detailed(
                        bin_bytes,
                        max_cycles,
                        false,
                        false,
                        false,
                        JitFpuMode::Exact,
                        mtvu,
                        mtgs,
                        vulkan,
                        vulkan_exact_blend,
                    ) {
                        Ok(d) => {
                            suite_mtvu_stats = d.mtvu_stats;
                            (
                                d.report.stdout,
                                d.report.stop_reason,
                                d.report.cycles,
                                d.report.cycles,
                                0,
                                match (mtvu, mtgs, vulkan) {
                                    (true, true, true) => "EE-3VK",
                                    (true, true, false) => "EE-3TH",
                                    (true, false, _) => "EE-MTV",
                                    (false, true, true) => "EE-VKG",
                                    (false, true, false) => "EE-MTG",
                                    (false, false, _) => "EE",
                                },
                            )
                        }
                        Err(err) => {
                            return SuiteExecSummary {
                                target_label: "EE",
                                cycles: 0,
                                ee_cycles: 0,
                                iop_cycles: 0,
                                outcome: GateOutcome::Fail,
                                stop_display: format!("LoadError({err})"),
                                failure_diff: Some(format!("ELF load error: {err}\n")),
                                mtvu_stats: None,
                            };
                        }
                    }
                }
                EeExecMode::Jit {
                    fastmem,
                    idle_skip,
                    fpu_mode,
                    mtvu,
                    mtgs,
                    vulkan,
                    vulkan_exact_blend,
                } => {
                    let lbl = match (mtvu, mtgs, vulkan) {
                        (true, true, true) => "EE-3VK",
                        (true, true, false) => "EE-3TH",
                        (true, false, _) => "EE-MTV",
                        (false, true, true) => "EE-VKG",
                        (false, true, false) => "EE-MTG",
                        (false, false, _) => "EE-JIT",
                    };
                    match run_elf_bytes_detailed(
                        bin_bytes,
                        max_cycles,
                        true,
                        fastmem,
                        idle_skip,
                        fpu_mode,
                        mtvu,
                        mtgs,
                        vulkan,
                        vulkan_exact_blend,
                    ) {
                        Ok(d) => {
                            suite_mtvu_stats = d.mtvu_stats;
                            (
                                d.report.stdout,
                                d.report.stop_reason,
                                d.report.cycles,
                                d.report.cycles,
                                0,
                                lbl,
                            )
                        }
                        Err(err) => {
                            return SuiteExecSummary {
                                target_label: lbl,
                                cycles: 0,
                                ee_cycles: 0,
                                iop_cycles: 0,
                                outcome: GateOutcome::Fail,
                                stop_display: format!("LoadError({err})"),
                                failure_diff: Some(format!("ELF load error: {err}\n")),
                                mtvu_stats: None,
                            };
                        }
                    }
                }
                EeExecMode::DiffJit { fastmem, idle_skip } => {
                    let interp = match run_elf_bytes_detailed(
                        bin_bytes,
                        max_cycles,
                        false,
                        false,
                        false,
                        JitFpuMode::Exact,
                        false,
                        false,
                        false,
                        false,
                    ) {
                        Ok(d) => d,
                        Err(err) => {
                            return SuiteExecSummary {
                                target_label: "EE-DIF",
                                cycles: 0,
                                ee_cycles: 0,
                                iop_cycles: 0,
                                outcome: GateOutcome::Fail,
                                stop_display: format!("LoadError({err})"),
                                failure_diff: Some(format!("ELF load error: {err}\n")),
                                mtvu_stats: None,
                            };
                        }
                    };
                    let jit = match run_elf_bytes_detailed(
                        bin_bytes,
                        max_cycles,
                        true,
                        fastmem,
                        idle_skip,
                        JitFpuMode::Exact,
                        false,
                        false,
                        false,
                        false,
                    ) {
                        Ok(d) => d,
                        Err(err) => {
                            return SuiteExecSummary {
                                target_label: "EE-DIF",
                                cycles: 0,
                                ee_cycles: 0,
                                iop_cycles: 0,
                                outcome: GateOutcome::Fail,
                                stop_display: format!("LoadError({err})"),
                                failure_diff: Some(format!("ELF load error: {err}\n")),
                                mtvu_stats: None,
                            };
                        }
                    };
                    diff_mismatch = compare_ee_run_parity(&interp, &jit);
                    (
                        jit.report.stdout,
                        jit.report.stop_reason,
                        jit.report.cycles,
                        jit.report.cycles,
                        0,
                        "EE-DIF",
                    )
                }
                EeExecMode::DiffMtvu {
                    fastmem,
                    idle_skip,
                    fpu_mode,
                } => {
                    let sync_run = match run_elf_bytes_detailed(
                        bin_bytes, max_cycles, true, fastmem, idle_skip, fpu_mode, false, false,
                        false, false,
                    ) {
                        Ok(d) => d,
                        Err(err) => {
                            return SuiteExecSummary {
                                target_label: "EE-DMV",
                                cycles: 0,
                                ee_cycles: 0,
                                iop_cycles: 0,
                                outcome: GateOutcome::Fail,
                                stop_display: format!("LoadError({err})"),
                                failure_diff: Some(format!("ELF load error: {err}\n")),
                                mtvu_stats: None,
                            };
                        }
                    };
                    let mtvu_run = match run_elf_bytes_detailed(
                        bin_bytes, max_cycles, true, fastmem, idle_skip, fpu_mode, true, false,
                        false, false,
                    ) {
                        Ok(d) => d,
                        Err(err) => {
                            return SuiteExecSummary {
                                target_label: "EE-DMV",
                                cycles: 0,
                                ee_cycles: 0,
                                iop_cycles: 0,
                                outcome: GateOutcome::Fail,
                                stop_display: format!("LoadError({err})"),
                                failure_diff: Some(format!("ELF load error: {err}\n")),
                                mtvu_stats: None,
                            };
                        }
                    };
                    diff_mismatch = compare_mtvu_elf_parity(&sync_run, &mtvu_run);
                    suite_mtvu_stats = mtvu_run.mtvu_stats;
                    (
                        mtvu_run.report.stdout,
                        mtvu_run.report.stop_reason,
                        mtvu_run.report.cycles,
                        mtvu_run.report.cycles,
                        0,
                        "EE-DMV",
                    )
                }
                EeExecMode::DiffMtgs {
                    fastmem,
                    idle_skip,
                    fpu_mode,
                    mtvu,
                    vulkan,
                    vulkan_exact_blend,
                } => {
                    let sync_run = match run_elf_bytes_detailed(
                        bin_bytes, max_cycles, true, fastmem, idle_skip, fpu_mode, mtvu, false,
                        false, false,
                    ) {
                        Ok(d) => d,
                        Err(err) => {
                            return SuiteExecSummary {
                                target_label: "EE-DMG",
                                cycles: 0,
                                ee_cycles: 0,
                                iop_cycles: 0,
                                outcome: GateOutcome::Fail,
                                stop_display: format!("LoadError({err})"),
                                failure_diff: Some(format!("ELF load error: {err}\n")),
                                mtvu_stats: None,
                            };
                        }
                    };
                    let mtgs_run = match run_elf_bytes_detailed(
                        bin_bytes,
                        max_cycles,
                        true,
                        fastmem,
                        idle_skip,
                        fpu_mode,
                        mtvu,
                        true,
                        vulkan,
                        vulkan_exact_blend,
                    ) {
                        Ok(d) => d,
                        Err(err) => {
                            return SuiteExecSummary {
                                target_label: "EE-DMG",
                                cycles: 0,
                                ee_cycles: 0,
                                iop_cycles: 0,
                                outcome: GateOutcome::Fail,
                                stop_display: format!("LoadError({err})"),
                                failure_diff: Some(format!("ELF load error: {err}\n")),
                                mtvu_stats: None,
                            };
                        }
                    };
                    diff_mismatch = compare_mtgs_elf_parity(&sync_run, &mtgs_run);
                    suite_mtvu_stats = mtgs_run.mtvu_stats;
                    (
                        mtgs_run.report.stdout,
                        mtgs_run.report.stop_reason,
                        mtgs_run.report.cycles,
                        mtgs_run.report.cycles,
                        0,
                        if vulkan { "EE-DVK" } else { "EE-DMG" },
                    )
                }
            }
        };

    // Any differential parity mismatch between interpreter and JIT is ALWAYS a hard gate failure
    // (even on a deferred suite such as `vu/lower/efu.elf`).
    if let Some(mismatch) = diff_mismatch {
        return SuiteExecSummary {
            target_label,
            cycles,
            ee_cycles,
            iop_cycles,
            outcome: GateOutcome::Fail,
            stop_display: format!("{stop_reason} (DIFF-JIT MISMATCH)"),
            failure_diff: Some(mismatch),
            mtvu_stats: suite_mtvu_stats,
        };
    }

    match evaluate_gate_outcome(rel_path, stdout == expected) {
        GateOutcome::Pass => SuiteExecSummary {
            target_label,
            cycles,
            ee_cycles,
            iop_cycles,
            outcome: GateOutcome::Pass,
            stop_display: stop_reason.to_string(),
            failure_diff: None,
            mtvu_stats: suite_mtvu_stats,
        },
        GateOutcome::Deferred(reason) => SuiteExecSummary {
            target_label,
            cycles,
            ee_cycles,
            iop_cycles,
            outcome: GateOutcome::Deferred(reason),
            stop_display: format!("{stop_reason} ({reason})"),
            failure_diff: None,
            mtvu_stats: suite_mtvu_stats,
        },
        GateOutcome::Fail => SuiteExecSummary {
            target_label,
            cycles,
            ee_cycles,
            iop_cycles,
            outcome: GateOutcome::Fail,
            stop_display: stop_reason.to_string(),
            failure_diff: Some(format_expected_diff(expected, &stdout)),
            mtvu_stats: suite_mtvu_stats,
        },
    }
}

fn run_hardware_gate(suite_dir: &Path, max_cycles: u64, mode: EeExecMode) -> ExitCode {
    let start_time = Instant::now();
    let mut passed_count = 0usize;
    let mut deferred_count = 0usize;
    let total_count = PHASE1_HW_GATE_SUITES.len()
        + PHASE2A_HW_GATE_SUITES.len()
        + PHASE3A_KERNEL_GATE_SUITES.len();
    let mut failure_diffs: Vec<(String, String)> = Vec::new();
    let mut agg_mtvu_stats: Option<MtvuStats> = None;

    if !matches!(
        mode,
        EeExecMode::Interpreter {
            mtvu: false,
            mtgs: false,
            ..
        }
    ) {
        let features = HostCpuFeatures::detect();
        println!(
            "=== EE EXEC MODE: {} | Host SIMD: {} ===",
            mode.label(),
            features.tier_label()
        );
    }

    println!(
        "| {:>2} | {:<36} | {:<6} | {:<8} | {:>12} | {:<18} |",
        "#", "Suite", "Target", "Status", "Cycles", "Stop Reason"
    );
    println!(
        "|---:|:-------------------------------------|:-------|:---------|-------------:|:-------------------|"
    );

    let all_suites = PHASE1_HW_GATE_SUITES
        .iter()
        .chain(PHASE2A_HW_GATE_SUITES.iter())
        .chain(PHASE3A_KERNEL_GATE_SUITES.iter());

    for (idx, rel_path) in all_suites.enumerate() {
        let full_path = suite_dir.join(rel_path);
        let expected_path = full_path.with_extension("expected");

        let bin_bytes = match fs::read(&full_path) {
            Ok(b) => b,
            Err(err) => {
                println!(
                    "| {:>2} | {:<36} | {:<6} | {:<8} | {:>12} | {:<18} |",
                    idx + 1,
                    rel_path,
                    "N/A",
                    "FAIL",
                    0,
                    format!("ReadError({err})")
                );
                failure_diffs.push((
                    (*rel_path).to_owned(),
                    format!("Failed to read {}: {err}\n", full_path.display()),
                ));
                continue;
            }
        };

        let expected_raw = match fs::read_to_string(&expected_path) {
            Ok(s) => s,
            Err(err) => {
                println!(
                    "| {:>2} | {:<36} | {:<6} | {:<8} | {:>12} | {:<18} |",
                    idx + 1,
                    rel_path,
                    "N/A",
                    "FAIL",
                    0,
                    format!("ExpectedError({err})")
                );
                failure_diffs.push((
                    (*rel_path).to_owned(),
                    format!("Failed to read {}: {err}\n", expected_path.display()),
                ));
                continue;
            }
        };
        let expected = normalize_newlines(&expected_raw);

        let summary = execute_suite_bytes(rel_path, &bin_bytes, &expected, max_cycles, mode);
        if let Some(st) = summary.mtvu_stats {
            agg_mtvu_stats
                .get_or_insert_with(MtvuStats::default)
                .accumulate(&st);
        }
        let status_str = match summary.outcome {
            GateOutcome::Pass => {
                passed_count += 1;
                "PASS"
            }
            GateOutcome::Deferred(_) => {
                deferred_count += 1;
                "DEFERRED"
            }
            GateOutcome::Fail => {
                if let Some(diff) = summary.failure_diff {
                    failure_diffs.push(((*rel_path).to_owned(), diff));
                }
                "FAIL"
            }
        };

        println!(
            "| {:>2} | {:<36} | {:<6} | {:<8} | {:>12} | {:<18} |",
            idx + 1,
            rel_path,
            summary.target_label,
            status_str,
            summary.cycles,
            summary.stop_display
        );
    }

    let elapsed = start_time.elapsed().as_secs_f64();
    let failed_count = failure_diffs.len();
    println!(
        "\n=== HARDWARE GATE: {passed_count}/{total_count} PASSED, {deferred_count} DEFERRED, {failed_count} FAILED in {elapsed:.3} s ==="
    );
    if let Some(ref st) = agg_mtvu_stats {
        println!("{}", format_mtvu_stats_lines(st));
    }

    let (gs_passed, gs_failures) = gs_gate::run_gs_render_gate();
    let _ = gs_passed;
    let (_pcsx2_passed, pcsx2_failures) = gs_gate::run_pcsx2_observed_gate();
    let (_elf_passed, elf_failures) = gs_elf_gate::run_gs_elf_gate();

    if !failure_diffs.is_empty()
        || !gs_failures.is_empty()
        || !pcsx2_failures.is_empty()
        || !elf_failures.is_empty()
    {
        for (suite, diff) in &failure_diffs {
            eprintln!("\n--- FAILURE DIFF: {suite} ---\n{diff}");
        }
        for (suite, reason) in &gs_failures {
            eprintln!("\n--- GS RENDER GATE FAILURE: {suite} ---\n{reason}");
        }
        for (suite, reason) in &pcsx2_failures {
            eprintln!("\n--- PCSX2-OBSERVED GATE FAILURE: {suite} ---\n{reason}");
        }
        for (suite, reason) in &elf_failures {
            eprintln!("\n--- GS ELF GATE FAILURE: {suite} ---\n{reason}");
        }
        return ExitCode::FAILURE;
    }

    ExitCode::SUCCESS
}

struct LoadedGateSuite {
    rel_path: &'static str,
    bin_bytes: Vec<u8>,
    expected: String,
}

fn load_gate_suite_bucket(
    tests_dir: &Path,
    suites: &[&'static str],
) -> Result<Vec<LoadedGateSuite>, String> {
    let mut loaded = Vec::with_capacity(suites.len());
    for &rel_path in suites {
        let full_path = tests_dir.join(rel_path);
        let expected_path = full_path.with_extension("expected");
        let bin_bytes = fs::read(&full_path)
            .map_err(|err| format!("failed to read {}: {err}", full_path.display()))?;
        let expected_raw = fs::read_to_string(&expected_path)
            .map_err(|err| format!("failed to read {}: {err}", expected_path.display()))?;
        loaded.push(LoadedGateSuite {
            rel_path,
            bin_bytes,
            expected: normalize_newlines(&expected_raw),
        });
    }
    Ok(loaded)
}

const EE_CLOCK_MHZ: f64 = 294.912;
const IOP_CLOCK_MHZ: f64 = 36.864;

#[derive(Default)]
struct BucketRunTotals {
    ee_cycles: u64,
    iop_cycles: u64,
    ee_secs: f64,
    iop_secs: f64,
    ee_suites: usize,
    iop_suites: usize,
    passed: usize,
    deferred: usize,
    failures: Vec<(String, String)>,
    mtvu_stats: Option<MtvuStats>,
}

fn run_loaded_bucket(
    suites: &[LoadedGateSuite],
    max_cycles: u64,
    mode: EeExecMode,
) -> BucketRunTotals {
    let mut totals = BucketRunTotals::default();
    for suite in suites {
        let suite_start = Instant::now();
        let summary = execute_suite_bytes(
            suite.rel_path,
            &suite.bin_bytes,
            &suite.expected,
            max_cycles,
            mode,
        );
        let suite_secs = suite_start.elapsed().as_secs_f64();
        if let Some(st) = summary.mtvu_stats {
            totals
                .mtvu_stats
                .get_or_insert_with(MtvuStats::default)
                .accumulate(&st);
        }
        if summary.target_label.starts_with("IOP") {
            totals.iop_cycles += summary.iop_cycles;
            totals.iop_secs += suite_secs;
            totals.iop_suites += 1;
        } else {
            totals.ee_cycles += summary.ee_cycles;
            totals.ee_secs += suite_secs;
            totals.ee_suites += 1;
        }
        match summary.outcome {
            GateOutcome::Pass => totals.passed += 1,
            GateOutcome::Deferred(_) => totals.deferred += 1,
            GateOutcome::Fail => {
                let detail = summary
                    .failure_diff
                    .unwrap_or_else(|| summary.stop_display.clone());
                totals.failures.push((suite.rel_path.to_owned(), detail));
            }
        }
    }
    totals
}

/// Return `(best_min, median, worst_max)` elapsed seconds over non-empty positive duration samples.
fn summarize_secs(samples: &[f64]) -> (f64, f64, f64) {
    if samples.is_empty() {
        return (0.0, 0.0, 0.0);
    }
    let mut sorted = samples.to_vec();
    sorted.sort_by(f64::total_cmp);
    let n = sorted.len();
    let median = if n % 2 == 1 {
        sorted[n / 2]
    } else {
        0.5 * (sorted[n / 2 - 1] + sorted[n / 2])
    };
    (sorted[0], median, sorted[n - 1])
}

fn mcycles_per_sec(cycles: u64, secs: f64) -> f64 {
    if secs > 0.0 {
        (cycles as f64) / 1_000_000.0 / secs
    } else {
        0.0
    }
}

fn format_commas(n: u64) -> String {
    let digits = n.to_string();
    let mut out = String::with_capacity(digits.len() + digits.len() / 3);
    for (idx, ch) in digits.chars().rev().enumerate() {
        if idx > 0 && idx % 3 == 0 {
            out.push(',');
        }
        out.push(ch);
    }
    out.chars().rev().collect()
}

fn run_bench(tests_dir: &Path, max_cycles: u64, bench_runs: usize, mode: EeExecMode) -> ExitCode {
    if !tests_dir.is_dir() {
        eprintln!(
            "ERROR: tests directory {} does not exist; pass --tests-dir <path> (ps2autotests repo root or its tests/ subdirectory)",
            tests_dir.display()
        );
        return ExitCode::FAILURE;
    }

    let phase1 = match load_gate_suite_bucket(tests_dir, &PHASE1_HW_GATE_SUITES) {
        Ok(suites) => suites,
        Err(err) => {
            eprintln!("ERROR: {err}");
            return ExitCode::FAILURE;
        }
    };
    let phase2a = match load_gate_suite_bucket(tests_dir, &PHASE2A_HW_GATE_SUITES) {
        Ok(suites) => suites,
        Err(err) => {
            eprintln!("ERROR: {err}");
            return ExitCode::FAILURE;
        }
    };

    let runs = bench_runs.max(1);
    let total_suites = phase1.len() + phase2a.len();
    let mut ee_times = Vec::with_capacity(runs);
    let mut iop_times = Vec::with_capacity(runs);
    let mut p1_ee_times = Vec::with_capacity(runs);
    let mut p1_iop_times = Vec::with_capacity(runs);
    let mut p2_ee_times = Vec::with_capacity(runs);
    let mut wall_times = Vec::with_capacity(runs);
    let mut run_records = Vec::with_capacity(runs);

    let mut total_ee_cycles = 0u64;
    let mut total_iop_cycles = 0u64;
    let mut total_ee_suites = 0usize;
    let mut total_iop_suites = 0usize;
    let mut p1_ee_cycles = 0u64;
    let mut p1_iop_cycles = 0u64;
    let mut p1_ee_suites = 0usize;
    let mut p1_iop_suites = 0usize;
    let mut p2_ee_cycles = 0u64;
    let mut p2_ee_suites = 0usize;
    let mut passed_count = 0usize;
    let mut deferred_count = 0usize;
    let mut failed_count = 0usize;
    let mut run0_mtvu_stats: Option<MtvuStats> = None;

    for run_idx in 0..runs {
        let p1_start = Instant::now();
        let p1_tot = run_loaded_bucket(&phase1, max_cycles, mode);
        let p1_secs = p1_start.elapsed().as_secs_f64();

        let p2_start = Instant::now();
        let p2_tot = run_loaded_bucket(&phase2a, max_cycles, mode);
        let p2_secs = p2_start.elapsed().as_secs_f64();

        let run_wall_secs = p1_secs + p2_secs;
        let run_ee_secs = p1_tot.ee_secs + p2_tot.ee_secs;
        let run_iop_secs = p1_tot.iop_secs + p2_tot.iop_secs;

        if run_idx == 0 {
            total_ee_cycles = p1_tot.ee_cycles + p2_tot.ee_cycles;
            total_iop_cycles = p1_tot.iop_cycles + p2_tot.iop_cycles;
            total_ee_suites = p1_tot.ee_suites + p2_tot.ee_suites;
            total_iop_suites = p1_tot.iop_suites + p2_tot.iop_suites;
            p1_ee_cycles = p1_tot.ee_cycles;
            p1_iop_cycles = p1_tot.iop_cycles;
            p1_ee_suites = p1_tot.ee_suites;
            p1_iop_suites = p1_tot.iop_suites;
            p2_ee_cycles = p2_tot.ee_cycles;
            p2_ee_suites = p2_tot.ee_suites;
            passed_count = p1_tot.passed + p2_tot.passed;
            deferred_count = p1_tot.deferred + p2_tot.deferred;
            failed_count = p1_tot.failures.len() + p2_tot.failures.len();
            for st in [p1_tot.mtvu_stats, p2_tot.mtvu_stats].into_iter().flatten() {
                run0_mtvu_stats
                    .get_or_insert_with(MtvuStats::default)
                    .accumulate(&st);
            }
        }

        let is_fast_fpu = matches!(
            mode,
            EeExecMode::Jit {
                fpu_mode: JitFpuMode::FastHostClamp,
                ..
            }
        );
        let mut hard_failures: Vec<(&str, &str)> = Vec::new();
        let mut fast_fpu_approx_diffs: Vec<&str> = Vec::new();
        for (suite, diff) in p1_tot.failures.iter().chain(p2_tot.failures.iter()) {
            if is_fast_fpu && suite.starts_with("cpu/ee_fpu/") {
                fast_fpu_approx_diffs.push(suite.as_str());
            } else {
                hard_failures.push((suite.as_str(), diff.as_str()));
            }
        }
        if !hard_failures.is_empty() {
            for (suite, diff) in hard_failures {
                eprintln!(
                    "\n--- BENCH FAILURE ({suite}, run {}) ---\n{diff}",
                    run_idx + 1
                );
            }
            return ExitCode::FAILURE;
        }
        if run_idx == 0 && !fast_fpu_approx_diffs.is_empty() {
            println!(
                "Fast-FPU    : {} FPU quirk suite(s) differ under opt-in FastHostClamp (expected; use Exact for bit-exact ps2float): {}",
                fast_fpu_approx_diffs.len(),
                fast_fpu_approx_diffs.join(", ")
            );
        }

        ee_times.push(run_ee_secs);
        iop_times.push(run_iop_secs);
        p1_ee_times.push(p1_tot.ee_secs);
        p1_iop_times.push(p1_tot.iop_secs);
        p2_ee_times.push(p2_tot.ee_secs);
        wall_times.push(run_wall_secs);
        run_records.push((
            run_idx + 1,
            run_wall_secs,
            run_ee_secs,
            run_iop_secs,
            p1_secs,
            p2_secs,
        ));
    }

    let (ee_best_s, ee_med_s, ee_worst_s) = summarize_secs(&ee_times);
    let (iop_best_s, iop_med_s, iop_worst_s) = summarize_secs(&iop_times);
    let (wall_best_s, wall_med_s, wall_worst_s) = summarize_secs(&wall_times);
    let (p1_ee_best_s, p1_ee_med_s, _) = summarize_secs(&p1_ee_times);
    let (p1_iop_best_s, p1_iop_med_s, _) = summarize_secs(&p1_iop_times);
    let (p2_ee_best_s, p2_ee_med_s, _) = summarize_secs(&p2_ee_times);

    let ee_med_mcps = mcycles_per_sec(total_ee_cycles, ee_med_s);
    let ee_best_mcps = mcycles_per_sec(total_ee_cycles, ee_best_s);
    let ee_worst_mcps = mcycles_per_sec(total_ee_cycles, ee_worst_s);
    let iop_med_mcps = mcycles_per_sec(total_iop_cycles, iop_med_s);
    let iop_best_mcps = mcycles_per_sec(total_iop_cycles, iop_best_s);
    let iop_worst_mcps = mcycles_per_sec(total_iop_cycles, iop_worst_s);

    let bench_header = match mode {
        EeExecMode::Interpreter {
            mtvu: false,
            mtgs: false,
            ..
        } => "headless interpreter".to_owned(),
        _ => format!(
            "headless {}, SIMD={}",
            mode.label(),
            HostCpuFeatures::detect().tier_label()
        ),
    };
    let host_env = ps2_common::host_env::detect_host_env();
    println!("=== PS2-AUTOTEST BENCHMARK (Phase 1 + Phase 2a, {bench_header}) ===");
    println!("Host        : {}", host_env.format_compact_line());
    println!("Tests dir   : {}", tests_dir.display());
    println!(
        "Suites      : {} ({} EE + {} IOP; {} Phase 1 + {} Phase 2a) | Measured runs: {}",
        total_suites,
        total_ee_suites,
        total_iop_suites,
        phase1.len(),
        phase2a.len(),
        runs
    );
    println!(
        "Cycles/run  : {} EE ({} suites) | {} IOP ({} suites)",
        format_commas(total_ee_cycles),
        total_ee_suites,
        format_commas(total_iop_cycles),
        total_iop_suites
    );
    println!(
        "  Phase 1   : {} EE ({} suites) | {} IOP ({} suites)",
        format_commas(p1_ee_cycles),
        p1_ee_suites,
        format_commas(p1_iop_cycles),
        p1_iop_suites
    );
    println!(
        "  Phase 2a  : {} EE ({} suites)",
        format_commas(p2_ee_cycles),
        p2_ee_suites
    );
    for (num, wall_s, ee_s, iop_s, p1_s, p2_s) in run_records {
        println!(
            "  Run {:>2}    : Wall {:.3} s | EE {:.3} s ({:.2} EE Mcycles/s) | IOP {:.3} ms ({:.2} IOP Mcycles/s) [Phase 1: {:.3} s, Phase 2a: {:.3} s]",
            num,
            wall_s,
            ee_s,
            mcycles_per_sec(total_ee_cycles, ee_s),
            iop_s * 1_000.0,
            mcycles_per_sec(total_iop_cycles, iop_s),
            p1_s,
            p2_s
        );
    }
    println!(
        "EE Summary  : Median {:.3} s ({:.2} EE Mcycles/s, {:.2}x of {EE_CLOCK_MHZ:.3} MHz) | Best {:.3} s ({:.2} EE Mcycles/s) | Worst {:.3} s ({:.2} EE Mcycles/s)",
        ee_med_s,
        ee_med_mcps,
        ee_med_mcps / EE_CLOCK_MHZ,
        ee_best_s,
        ee_best_mcps,
        ee_worst_s,
        ee_worst_mcps
    );
    println!(
        "IOP Summary : Median {:.3} ms ({:.2} IOP Mcycles/s, {:.2}x of {IOP_CLOCK_MHZ:.3} MHz) | Best {:.3} ms ({:.2} IOP Mcycles/s) | Worst {:.3} ms ({:.2} IOP Mcycles/s)",
        iop_med_s * 1_000.0,
        iop_med_mcps,
        iop_med_mcps / IOP_CLOCK_MHZ,
        iop_best_s * 1_000.0,
        iop_best_mcps,
        iop_worst_s * 1_000.0,
        iop_worst_mcps
    );
    println!(
        "Wall Total  : Median {:.3} s | Best {:.3} s | Worst {:.3} s",
        wall_med_s, wall_best_s, wall_worst_s
    );
    println!(
        "Breakdown   : Phase 1 EE median {:.3} s ({:.2} EE Mcycles/s, best {:.2}) | Phase 1 IOP median {:.3} ms ({:.2} IOP Mcycles/s, best {:.2}) | Phase 2a EE median {:.3} s ({:.2} EE Mcycles/s, best {:.2})",
        p1_ee_med_s,
        mcycles_per_sec(p1_ee_cycles, p1_ee_med_s),
        mcycles_per_sec(p1_ee_cycles, p1_ee_best_s),
        p1_iop_med_s * 1_000.0,
        mcycles_per_sec(p1_iop_cycles, p1_iop_med_s),
        mcycles_per_sec(p1_iop_cycles, p1_iop_best_s),
        p2_ee_med_s,
        mcycles_per_sec(p2_ee_cycles, p2_ee_med_s),
        mcycles_per_sec(p2_ee_cycles, p2_ee_best_s)
    );
    println!(
        "Correctness : {passed_count}/{total_suites} PASSED, {deferred_count} DEFERRED, {failed_count} FAILED"
    );
    if let Some(ref st) = run0_mtvu_stats {
        println!("{}", format_mtvu_stats_lines(st));
    }

    ExitCode::SUCCESS
}

const MIPS_GPR_NAMES: [&str; 32] = [
    "$zero", "$at", "$v0", "$v1", "$a0", "$a1", "$a2", "$a3", "$t0", "$t1", "$t2", "$t3", "$t4",
    "$t5", "$t6", "$t7", "$s0", "$s1", "$s2", "$s3", "$s4", "$s5", "$s6", "$s7", "$t8", "$t9",
    "$k0", "$k1", "$gp", "$sp", "$fp", "$ra",
];

fn peek_ee_word(bus: &Bus, vaddr: u32) -> u32 {
    let paddr = vaddr & 0x1FFF_FFFF;
    match paddr {
        0x0000_0000..=0x01FF_FFFF => {
            let off = (paddr as usize) & (bus.ram.len() - 4);
            u32::from_le_bytes([
                bus.ram[off],
                bus.ram[off + 1],
                bus.ram[off + 2],
                bus.ram[off + 3],
            ])
        }
        0x1FC0_0000..=0x1FFF_FFFF => {
            let off = (paddr as usize) & (bus.bios.len() - 4);
            u32::from_le_bytes([
                bus.bios[off],
                bus.bios[off + 1],
                bus.bios[off + 2],
                bus.bios[off + 3],
            ])
        }
        _ => 0,
    }
}

fn peek_iop_word(bus: &Bus, vaddr: u32) -> u32 {
    let paddr = vaddr & 0x1FFF_FFFF;
    match paddr {
        0x0000_0000..=0x007F_FFFF => {
            let off = (paddr as usize) & (bus.iop_ram.len() - 4);
            u32::from_le_bytes([
                bus.iop_ram[off],
                bus.iop_ram[off + 1],
                bus.iop_ram[off + 2],
                bus.iop_ram[off + 3],
            ])
        }
        0x1FC0_0000..=0x1FFF_FFFF => {
            let off = (paddr as usize) & (bus.bios.len() - 4);
            u32::from_le_bytes([
                bus.bios[off],
                bus.bios[off + 1],
                bus.bios[off + 2],
                bus.bios[off + 3],
            ])
        }
        _ => 0,
    }
}

fn disasm_mips_instr(pc: u32, instr: u32) -> String {
    if instr == 0 {
        return "nop".to_owned();
    }
    let op = instr >> 26;
    let rs = ((instr >> 21) & 0x1F) as usize;
    let rt = ((instr >> 16) & 0x1F) as usize;
    let rd = ((instr >> 11) & 0x1F) as usize;
    let sa = (instr >> 6) & 0x1F;
    let funct = instr & 0x3F;
    let imm = (instr & 0xFFFF) as u16;
    let simm = imm as i16;
    let btarget = pc
        .wrapping_add(4)
        .wrapping_add(((simm as i32) as u32).wrapping_shl(2));
    let jtarget = (pc.wrapping_add(4) & 0xF000_0000) | ((instr & 0x03FF_FFFF) << 2);

    match op {
        0x00 => match funct {
            0x00 => format!("sll {}, {}, {sa}", MIPS_GPR_NAMES[rd], MIPS_GPR_NAMES[rt]),
            0x02 => format!("srl {}, {}, {sa}", MIPS_GPR_NAMES[rd], MIPS_GPR_NAMES[rt]),
            0x03 => format!("sra {}, {}, {sa}", MIPS_GPR_NAMES[rd], MIPS_GPR_NAMES[rt]),
            0x08 => format!("jr {}", MIPS_GPR_NAMES[rs]),
            0x09 => format!("jalr {}, {}", MIPS_GPR_NAMES[rd], MIPS_GPR_NAMES[rs]),
            0x0C => "syscall".to_owned(),
            0x0F => "sync".to_owned(),
            0x10 => format!("mfhi {}", MIPS_GPR_NAMES[rd]),
            0x12 => format!("mflo {}", MIPS_GPR_NAMES[rd]),
            0x18 => format!(
                "mult {}, {}, {}",
                MIPS_GPR_NAMES[rd], MIPS_GPR_NAMES[rs], MIPS_GPR_NAMES[rt]
            ),
            0x19 => format!(
                "multu {}, {}, {}",
                MIPS_GPR_NAMES[rd], MIPS_GPR_NAMES[rs], MIPS_GPR_NAMES[rt]
            ),
            0x1A => format!("div {}, {}", MIPS_GPR_NAMES[rs], MIPS_GPR_NAMES[rt]),
            0x1B => format!("divu {}, {}", MIPS_GPR_NAMES[rs], MIPS_GPR_NAMES[rt]),
            0x21 => format!(
                "addu {}, {}, {}",
                MIPS_GPR_NAMES[rd], MIPS_GPR_NAMES[rs], MIPS_GPR_NAMES[rt]
            ),
            0x23 => format!(
                "subu {}, {}, {}",
                MIPS_GPR_NAMES[rd], MIPS_GPR_NAMES[rs], MIPS_GPR_NAMES[rt]
            ),
            0x24 => format!(
                "and {}, {}, {}",
                MIPS_GPR_NAMES[rd], MIPS_GPR_NAMES[rs], MIPS_GPR_NAMES[rt]
            ),
            0x25 => format!(
                "or {}, {}, {}",
                MIPS_GPR_NAMES[rd], MIPS_GPR_NAMES[rs], MIPS_GPR_NAMES[rt]
            ),
            0x26 => format!(
                "xor {}, {}, {}",
                MIPS_GPR_NAMES[rd], MIPS_GPR_NAMES[rs], MIPS_GPR_NAMES[rt]
            ),
            0x27 => format!(
                "nor {}, {}, {}",
                MIPS_GPR_NAMES[rd], MIPS_GPR_NAMES[rs], MIPS_GPR_NAMES[rt]
            ),
            0x2A => format!(
                "slt {}, {}, {}",
                MIPS_GPR_NAMES[rd], MIPS_GPR_NAMES[rs], MIPS_GPR_NAMES[rt]
            ),
            0x2B => format!(
                "sltu {}, {}, {}",
                MIPS_GPR_NAMES[rd], MIPS_GPR_NAMES[rs], MIPS_GPR_NAMES[rt]
            ),
            0x2D => format!(
                "daddu {}, {}, {}",
                MIPS_GPR_NAMES[rd], MIPS_GPR_NAMES[rs], MIPS_GPR_NAMES[rt]
            ),
            _ => format!("special(funct=0x{funct:02X})"),
        },
        0x01 => match rt {
            0x00 => format!("bltz {}, 0x{btarget:08X}", MIPS_GPR_NAMES[rs]),
            0x01 => format!("bgez {}, 0x{btarget:08X}", MIPS_GPR_NAMES[rs]),
            0x10 => format!("bltzal {}, 0x{btarget:08X}", MIPS_GPR_NAMES[rs]),
            0x11 => format!("bgezal {}, 0x{btarget:08X}", MIPS_GPR_NAMES[rs]),
            _ => format!("regimm(rt=0x{rt:02X})"),
        },
        0x02 => format!("j 0x{jtarget:08X}"),
        0x03 => format!("jal 0x{jtarget:08X}"),
        0x04 => format!(
            "beq {}, {}, 0x{btarget:08X}",
            MIPS_GPR_NAMES[rs], MIPS_GPR_NAMES[rt]
        ),
        0x05 => format!(
            "bne {}, {}, 0x{btarget:08X}",
            MIPS_GPR_NAMES[rs], MIPS_GPR_NAMES[rt]
        ),
        0x06 => format!("blez {}, 0x{btarget:08X}", MIPS_GPR_NAMES[rs]),
        0x07 => format!("bgtz {}, 0x{btarget:08X}", MIPS_GPR_NAMES[rs]),
        0x08 => format!(
            "addi {}, {}, {simm}",
            MIPS_GPR_NAMES[rt], MIPS_GPR_NAMES[rs]
        ),
        0x09 => format!(
            "addiu {}, {}, 0x{imm:04X} ({simm})",
            MIPS_GPR_NAMES[rt], MIPS_GPR_NAMES[rs]
        ),
        0x0A => format!(
            "slti {}, {}, {simm}",
            MIPS_GPR_NAMES[rt], MIPS_GPR_NAMES[rs]
        ),
        0x0B => format!(
            "sltiu {}, {}, {simm}",
            MIPS_GPR_NAMES[rt], MIPS_GPR_NAMES[rs]
        ),
        0x0C => format!(
            "andi {}, {}, 0x{imm:04X}",
            MIPS_GPR_NAMES[rt], MIPS_GPR_NAMES[rs]
        ),
        0x0D => format!(
            "ori {}, {}, 0x{imm:04X}",
            MIPS_GPR_NAMES[rt], MIPS_GPR_NAMES[rs]
        ),
        0x0E => format!(
            "xori {}, {}, 0x{imm:04X}",
            MIPS_GPR_NAMES[rt], MIPS_GPR_NAMES[rs]
        ),
        0x0F => format!("lui {}, 0x{imm:04X}", MIPS_GPR_NAMES[rt]),
        0x10 => match rs {
            0x00 => format!("mfc0 {}, ${rd}", MIPS_GPR_NAMES[rt]),
            0x04 => format!("mtc0 {}, ${rd}", MIPS_GPR_NAMES[rt]),
            0x10 => format!("cop0_co(funct=0x{funct:02X})"),
            _ => format!("cop0(rs=0x{rs:02X})"),
        },
        0x14 => format!(
            "beql {}, {}, 0x{btarget:08X}",
            MIPS_GPR_NAMES[rs], MIPS_GPR_NAMES[rt]
        ),
        0x15 => format!(
            "bnel {}, {}, 0x{btarget:08X}",
            MIPS_GPR_NAMES[rs], MIPS_GPR_NAMES[rt]
        ),
        0x19 => format!(
            "daddiu {}, {}, {simm}",
            MIPS_GPR_NAMES[rt], MIPS_GPR_NAMES[rs]
        ),
        0x1E => format!("lq {}, {simm}({})", MIPS_GPR_NAMES[rt], MIPS_GPR_NAMES[rs]),
        0x1F => format!("sq {}, {simm}({})", MIPS_GPR_NAMES[rt], MIPS_GPR_NAMES[rs]),
        0x20 => format!("lb {}, {simm}({})", MIPS_GPR_NAMES[rt], MIPS_GPR_NAMES[rs]),
        0x21 => format!("lh {}, {simm}({})", MIPS_GPR_NAMES[rt], MIPS_GPR_NAMES[rs]),
        0x23 => format!("lw {}, {simm}({})", MIPS_GPR_NAMES[rt], MIPS_GPR_NAMES[rs]),
        0x24 => format!("lbu {}, {simm}({})", MIPS_GPR_NAMES[rt], MIPS_GPR_NAMES[rs]),
        0x25 => format!("lhu {}, {simm}({})", MIPS_GPR_NAMES[rt], MIPS_GPR_NAMES[rs]),
        0x27 => format!("lwu {}, {simm}({})", MIPS_GPR_NAMES[rt], MIPS_GPR_NAMES[rs]),
        0x28 => format!("sb {}, {simm}({})", MIPS_GPR_NAMES[rt], MIPS_GPR_NAMES[rs]),
        0x29 => format!("sh {}, {simm}({})", MIPS_GPR_NAMES[rt], MIPS_GPR_NAMES[rs]),
        0x2B => format!("sw {}, {simm}({})", MIPS_GPR_NAMES[rt], MIPS_GPR_NAMES[rs]),
        0x2F => format!("cache 0x{rt:02X}, {simm}({})", MIPS_GPR_NAMES[rs]),
        0x37 => format!("ld {}, {simm}({})", MIPS_GPR_NAMES[rt], MIPS_GPR_NAMES[rs]),
        0x3F => format!("sd {}, {simm}({})", MIPS_GPR_NAMES[rt], MIPS_GPR_NAMES[rs]),
        _ => format!("op=0x{op:02X} (0x{instr:08X})"),
    }
}

fn print_disasm_window(bus: &Bus, is_iop: bool, center_pc: u32) {
    for delta in -2i32..=2i32 {
        let addr = center_pc.wrapping_add((delta * 4) as u32);
        let word = if is_iop {
            peek_iop_word(bus, addr)
        } else {
            peek_ee_word(bus, addr)
        };
        let marker = if delta == 0 { "=>" } else { "  " };
        println!(
            "  {marker} 0x{addr:08X}: 0x{word:08X}  {}",
            disasm_mips_instr(addr, word)
        );
    }
}

#[derive(Clone, Debug)]
struct SteadyStateSnapshot {
    start_vblank: u64,
    start_time: Instant,
    ee_cycles: u64,
    iop_cycles: u64,
    gs_writes: u64,
    ee_blocks_compiled: u64,
    iop_blocks_compiled: u64,
    ee_compile_ns: u64,
    iop_compile_ns: u64,
    ee_jit_stats: Option<JitStats>,
    mtvu_stats: Option<MtvuStats>,
    mtgs_stats: Option<MtgsStats>,
}

#[derive(Clone, Debug)]
struct SteadyStateDelta {
    start_vblank: u64,
    end_vblank: u64,
    wall_secs: f64,
    ee_cycles: u64,
    iop_cycles: u64,
    gs_writes: u64,
    ee_blocks_compiled: u64,
    iop_blocks_compiled: u64,
    ee_smc_fastmem_inv: u64,
    ee_smc_fastmem_false: u64,
    ee_smc_bus_dmac_inv: u64,
    ee_icache_inv: u64,
    ee_tlb_inv: u64,
    ee_veh_promote_inv: u64,
    ee_cache_full_inv: u64,
    ee_idle_skip_cycles: u64,
    ee_top_inv_pages: [(u32, u64); 8],
    ee_exec_ns: u64,
    iop_exec_ns: u64,
    jit_compile_ns: u64,
    vk_gpu_ns: u64,
    mtvu_syncs: u64,
    mtvu_syncs_skipped: u64,
    mtvu_wait_ns: u64,
    mtvu_d2_fence_entries: u64,
    mtvu_d2_fence_exits: u64,
    mtvu_d2_fenced_cycles: u64,
    mtvu_total_ee_cycles: u64,
    mtvu_d2_fence_enter_ns: u64,
    mtvu_d2_fence_exit_ns: u64,
    mtgs_syncs: u64,
    mtgs_wait_ns: u64,
    dual_src_draws: u64,
    one_one_draws: u64,
    exact_feedback_draws: u64,
    exact_feedback_reasons: ps2_gs::ExactFeedbackBreakdown,
    shuffles: u64,
    rt_fast_copies: u64,
    render_passes: u64,
    cpu_rb: u64,
    cpu_rb_reasons: ps2_gs::CpuReadbackBreakdown,
    tex_in_rt_reasons: ps2_gs::TexInRtBreakdown,
    vk_submits: u64,
    vk_submit_reasons: ps2_gs::VkSubmitBreakdown,
    vk_queue_submit_ns: u64,
    vk_fence_wait_ns: u64,
    vk_submit_hist: ps2_gs::VkSubmitHistogram,
    vk_gpu_ts_supported: bool,
    vk_gpu_ts_ns: u64,
    pipelines_compiled: u64,
    frame_percentiles: Option<FramePercentiles>,
}

struct BiosBootReport {
    stop_cpu: &'static str,
    stop_pc: u32,
    stop_reason: RunStopReason,
    ee_cycles: u64,
    iop_cycles: u64,
    ee_pc: u32,
    ee_cop0_count: u32,
    iop_pc: u32,
    pcrtc_active_vblanks: u64,
    guest_boot_detected: bool,
    guest_vblanks: u64,
    final_pcrtc_frame: Option<ps2_gs::PcrtFrame>,
    jit_stats: Option<JitStats>,
    iop_jit_stats: Option<IopJitStats>,
    vu_jit_stats: Option<VuJitStats>,
    mtvu_stats: Option<MtvuStats>,
    mtgs_stats: Option<MtgsStats>,
    steady_state: Option<SteadyStateDelta>,
    gs_record_stats: Option<ps2_core::gs_dump::GsDumpRecordStats>,
    frame_hash_summary: Option<FrameHashLogSummary>,
    fastmem_active: bool,
    bus: Bus,
}

/// Summary statistics emitted by [`FrameHashLogger`] at the end of a `--frame-hash-log` run.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
struct FrameHashLogSummary {
    total_vblanks: u64,
    active_vblanks: u64,
    unique_hashes: usize,
    hash_transitions: u64,
    first_active_vblank: Option<u64>,
    last_active_hash: Option<u64>,
}

/// Streaming per-VBlank PCRTC RGB FNV-1a64 hash logger (`--frame-hash-log`).
struct FrameHashLogger<W: std::io::Write> {
    writer: W,
    seen_hashes: std::collections::HashSet<u64>,
    summary: FrameHashLogSummary,
}

impl<W: std::io::Write> FrameHashLogger<W> {
    fn new(mut writer: W) -> std::io::Result<Self> {
        writeln!(
            writer,
            "# vblank\tpcrtc_vblank\tguest_vblank\tee_cycles\tfield\tdims\tnon_black_px\tfnv1a64_rgb"
        )?;
        Ok(Self {
            writer,
            seen_hashes: std::collections::HashSet::new(),
            summary: FrameHashLogSummary::default(),
        })
    }

    fn log_vblank(
        &mut self,
        vblank: u64,
        pcrtc_vblank: u64,
        guest_vblank: u64,
        ee_cycles: u64,
        field: ps2_gs::VsyncField,
        frame: Option<&ps2_gs::PcrtFrame>,
    ) -> std::io::Result<()> {
        self.summary.total_vblanks = self.summary.total_vblanks.saturating_add(1);
        if let Some(f) = frame {
            let non_black = f
                .rgb
                .as_chunks::<3>()
                .0
                .iter()
                .filter(|px| px[0] != 0 || px[1] != 0 || px[2] != 0)
                .count();
            let hash = f.fnv1a64_rgb_hash();
            self.summary.active_vblanks = self.summary.active_vblanks.saturating_add(1);
            if self.summary.first_active_vblank.is_none() {
                self.summary.first_active_vblank = Some(vblank);
            }
            if let Some(prev) = self.summary.last_active_hash {
                if prev != hash {
                    self.summary.hash_transitions = self.summary.hash_transitions.saturating_add(1);
                }
            }
            self.summary.last_active_hash = Some(hash);
            self.seen_hashes.insert(hash);
            self.summary.unique_hashes = self.seen_hashes.len();
            writeln!(
                self.writer,
                "{vblank}\t{pcrtc_vblank}\t{guest_vblank}\t{ee_cycles}\t{field:?}\t{}x{}\t{non_black}\t0x{hash:016X}",
                f.width, f.height
            )
        } else {
            writeln!(
                self.writer,
                "{vblank}\t{pcrtc_vblank}\t{guest_vblank}\t{ee_cycles}\t{field:?}\t0x0\t0\tinactive"
            )
        }
    }

    fn finish(mut self) -> std::io::Result<FrameHashLogSummary> {
        writeln!(
            self.writer,
            "# summary: total_vblanks={} active_vblanks={} unique_hashes={} hash_transitions={}",
            self.summary.total_vblanks,
            self.summary.active_vblanks,
            self.summary.unique_hashes,
            self.summary.hash_transitions,
        )?;
        self.writer.flush()?;
        Ok(self.summary)
    }
}

#[derive(Copy, Clone, Debug, Default)]
struct BiosBootExtra<'a> {
    trace_cdvd: bool,
    trace_sif: bool,
    profile_wall: bool,
    expected_guest_entry_pc: Option<u32>,
    expected_guest_elf_lba_range: Option<(u32, u32)>,
    stop_after_guest_vblanks: Option<u64>,
    steady_start_vblank: Option<u64>,
    gs_dump_crc_override: Option<u32>,
    record_gs: Option<&'a Path>,
    record_gs_start_vblank: u64,
    record_gs_frames: Option<u32>,
    frame_hash_log: Option<&'a Path>,
    pad_script: Option<&'a pad_script::PadScript>,
    fast_boot_target: Option<(&'a str, &'a str, u32, u32, u32)>,
    ee_cycle_rate: ps2_core::ee::EeCycleRate,
}

fn format_disc_metadata_line(meta: &DiscBootMetadata) -> String {
    let vol = meta
        .volume
        .as_ref()
        .map_or("<no-pvd>", |v| v.volume_id.as_str());
    let l1 = meta
        .layer1_start_lsn
        .map_or_else(String::new, |lsn| format!(", layer1_lsn={lsn}"));
    let boot2 = meta
        .system_cnf
        .as_ref()
        .and_then(|c| c.boot2.as_deref().or(c.boot.as_deref()))
        .unwrap_or("<none>");
    let serial = meta
        .system_cnf
        .as_ref()
        .and_then(|c| c.serial.as_deref())
        .unwrap_or("<none>");
    let ver = meta
        .system_cnf
        .as_ref()
        .and_then(|c| c.ver.as_deref())
        .unwrap_or("<none>");
    let vmode = meta
        .system_cnf
        .as_ref()
        .and_then(|c| c.vmode.as_deref())
        .unwrap_or("<none>");
    let elf_desc = match (
        meta.boot_elf_entry.as_ref(),
        meta.boot_elf_entry_pc,
        meta.boot_elf_crc32,
    ) {
        (Some(entry), Some(epc), Some(crc)) => format!(
            "{} B (lba={}, e_entry=0x{epc:08X}, CRC32=0x{crc:08X})",
            entry.size, entry.lba
        ),
        (Some(entry), None, Some(crc)) => {
            format!("{} B (lba={}, CRC32=0x{crc:08X})", entry.size, entry.lba)
        }
        (Some(entry), _, None) => format!("{} B (lba={}, CRC32=<err>)", entry.size, entry.lba),
        (None, _, _) => "<not-found>".to_owned(),
    };
    format!(
        "{:?} ({} sectors{l1}, vol=\"{vol}\") | BOOT2={boot2} | serial={serial} | VER={ver} | VMODE={vmode} | ELF={elf_desc}",
        meta.disc_type, meta.sector_count
    )
}

#[allow(clippy::too_many_arguments)]
fn run_bios_boot_with_options(
    bios_bytes: &[u8],
    companions: Option<&BiosCompanions>,
    disc: Option<Box<dyn ps2_cdvd::DiscImage>>,
    stop_after_pcrtc_vblanks: Option<u64>,
    max_ee_cycles: u64,
    mode: EeExecMode,
    extra: BiosBootExtra<'_>,
) -> Result<BiosBootReport, String> {
    let mut ee = EeCpuState::new();
    ee.set_ee_cycle_rate(extra.ee_cycle_rate);
    let mut iop = IopCpuState::new();
    let (use_jit, fastmem, idle_skip, fpu_mode, use_mtvu, use_mtgs, use_vulkan, vulkan_exact_blend) =
        match mode {
            EeExecMode::Interpreter {
                mtvu,
                mtgs,
                vulkan,
                vulkan_exact_blend,
            } => (
                false,
                false,
                false,
                JitFpuMode::Exact,
                mtvu,
                mtgs,
                vulkan,
                vulkan_exact_blend,
            ),
            EeExecMode::Jit {
                fastmem,
                idle_skip,
                fpu_mode,
                mtvu,
                mtgs,
                vulkan,
                vulkan_exact_blend,
            } => (
                true,
                fastmem,
                idle_skip,
                fpu_mode,
                mtvu,
                mtgs,
                vulkan,
                vulkan_exact_blend,
            ),
            EeExecMode::DiffJit { fastmem, idle_skip } => (
                true,
                fastmem,
                idle_skip,
                JitFpuMode::Exact,
                false,
                false,
                false,
                false,
            ),
            EeExecMode::DiffMtvu {
                fastmem,
                idle_skip,
                fpu_mode,
            } => (
                true, fastmem, idle_skip, fpu_mode, true, false, false, false,
            ),
            EeExecMode::DiffMtgs {
                fastmem,
                idle_skip,
                fpu_mode,
                mtvu,
                vulkan,
                vulkan_exact_blend,
            } => (
                true,
                fastmem,
                idle_skip,
                fpu_mode,
                mtvu,
                true,
                vulkan,
                vulkan_exact_blend,
            ),
        };
    let mut bus = if use_jit && fastmem {
        Bus::new_with_vmem(VmemConfig {
            enable_os_fastmem: true,
        })
    } else {
        Bus::new()
    };
    let mut jit = if use_jit {
        Some(
            EeJit::new(JitConfig {
                enable_fastmem: fastmem,
                fpu_mode,
                feature_clamp: None,
                enable_idle_skip: idle_skip,
            })
            .map_err(|e| e.to_string())?,
        )
    } else {
        None
    };
    let mut iop_jit = if use_jit {
        Some(IopJit::new().map_err(|e| e.to_string())?)
    } else {
        None
    };
    bus.load_bios(bios_bytes).map_err(str::to_owned)?;
    if let Some(comp) = companions {
        bus.load_bios_companions(comp);
    }
    if let Some(img) = disc {
        bus.cdvd.attach_disc(img);
    }
    if let Some((lba, sectors)) = extra.expected_guest_elf_lba_range {
        bus.cdvd.watch_lsn_range(lba, sectors);
    }
    if let Some(entry_pc) = extra.expected_guest_entry_pc {
        bus.watch_guest_entry_pc(entry_pc, extra.expected_guest_elf_lba_range.is_some());
    }
    if let Some((target, romver, args_addr, main_pc, slot_addr)) = extra.fast_boot_target {
        bus.enable_fast_boot(target, romver, args_addr, main_pc, slot_addr)?;
    }
    if extra.trace_cdvd {
        bus.cdvd.enable_trace();
    }
    if extra.trace_sif {
        bus.enable_sif_trace();
    }

    bus.enable_iop_timeslice();
    if use_mtvu {
        attach_mtvu_worker(&mut bus, use_jit, fpu_mode).map_err(|e| e.to_string())?;
    }
    if use_mtgs {
        attach_mtgs_worker(&mut bus, use_vulkan, vulkan_exact_blend)?;
    }
    if let Some(rec_path) = extra.record_gs {
        let writer = ps2_gs_runner::gs_dump::create_gs_dump_file_writer(rec_path)
            .map_err(|e| format!("failed to create GS dump {}: {e}", rec_path.display()))?;
        let crc = extra
            .gs_dump_crc_override
            .unwrap_or_else(|| fnv1a_bytes_u32(bios_bytes));
        bus.schedule_gs_recorder(
            writer,
            crc,
            extra.record_gs_start_vblank,
            extra.record_gs_frames,
        )
        .map_err(|e| format!("failed to schedule GS dump {}: {e}", rec_path.display()))?;
    }

    let mut frame_hash_logger = if let Some(log_path) = extra.frame_hash_log {
        if let Some(parent) = log_path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)
                    .map_err(|e| format!("failed to create directory {}: {e}", parent.display()))?;
            }
        }
        let file = fs::File::create(log_path).map_err(|e| {
            format!(
                "failed to create frame hash log {}: {e}",
                log_path.display()
            )
        })?;
        Some(
            FrameHashLogger::new(std::io::BufWriter::new(file)).map_err(|e| {
                format!(
                    "failed to write frame hash log header {}: {e}",
                    log_path.display()
                )
            })?,
        )
    } else {
        None
    };

    let mut ee_cycles = 0u64;
    let mut iop_cycles = 0u64;
    let mut last_iop_sync_ee_cycle = bus.scheduler.current_ee_cycle;
    let mut last_vblank_count = bus.gs.vblank_count;
    if let Some(script) = extra.pad_script {
        for port in 0..pad_script::MAX_PAD_PORTS {
            bus.set_pad_input(port, script.snapshot_for_vblank(port, last_vblank_count));
        }
    }
    let mut pcrtc_active_vblanks = 0u64;
    let mut guest_vblanks = 0u64;
    let mut steady_snap: Option<SteadyStateSnapshot> = None;
    let mut steady_ee_batch_ns = 0u64;
    let mut steady_iop_batch_ns = 0u64;
    let mut steady_frame_times_ms: Vec<f64> = Vec::new();
    let mut last_steady_frame_t: Option<Instant> = None;
    const MAX_STEADY_FRAME_SAMPLES: usize = 4096;

    let (stop_cpu, stop_pc, stop_reason) = 'outer: loop {
        if ee_cycles >= max_ee_cycles {
            break ("EE/IOP", ee.pc, RunStopReason::MaxCyclesReached(ee_cycles));
        }

        let remaining_ee = (max_ee_cycles - ee_cycles).min(65_536) as u32;
        let ee_t0 = (extra.profile_wall && steady_snap.is_some()).then(Instant::now);
        let ran_ee = if let Some(ref mut recompiler) = jit {
            recompiler.run_batch(&mut ee, &mut bus, remaining_ee)
        } else {
            ee.run_batch(&mut bus, remaining_ee)
        };
        if let Some(t0) = ee_t0 {
            steady_ee_batch_ns = steady_ee_batch_ns.saturating_add(t0.elapsed().as_nanos() as u64);
        }
        ee_cycles += u64::from(ran_ee);

        if let Some(reg_err) = bus.pending_ee_mmio_error.take() {
            break 'outer (
                "EE",
                ee.last_error_pc,
                RunStopReason::UnimplementedEeRegister(reg_err),
            );
        }
        if let Some(dma_err) = bus.dmac.unimplemented_transfer.take() {
            break 'outer (
                "EE",
                ee.last_error_pc,
                RunStopReason::UnimplementedDmaTransfer(dma_err),
            );
        }
        if let Some(fb_err) = bus.pending_fast_boot_error.take() {
            break 'outer ("EE", ee.last_error_pc, RunStopReason::FastBootError(fb_err));
        }
        if let Some(tag_err) = bus.pending_sif1_tag_error {
            break 'outer (
                "IOP_SIF1",
                iop.pc,
                RunStopReason::InvalidIopSif1Tag(tag_err),
            );
        }
        if let Some(rec_err) = bus.take_pending_gs_recorder_error() {
            return Err(format!(
                "failed to write deferred mid-run GS dump header: {rec_err}"
            ));
        }

        if bus.gs.vblank_count != last_vblank_count {
            last_vblank_count = bus.gs.vblank_count;
            if let Some(script) = extra.pad_script {
                for port in 0..pad_script::MAX_PAD_PORTS {
                    bus.set_pad_input(port, script.snapshot_for_vblank(port, last_vblank_count));
                }
            }
            let guest_boot_detected = bus.guest_entry_triggered();
            if guest_boot_detected {
                guest_vblanks += 1;
            }
            let pcrtc_active = bus.gs.is_pcrtc_active();
            if pcrtc_active {
                pcrtc_active_vblanks += 1;
            }
            if let Some(ref mut logger) = frame_hash_logger {
                let field = ps2_gs::VsyncField::from_raw(((bus.gs.csr >> 13) & 1) as u8);
                let frame = if pcrtc_active {
                    bus.sync_mtvu();
                    bus.gs.readout_pcrtc_frame(field)
                } else {
                    None
                };
                logger
                    .log_vblank(
                        last_vblank_count,
                        pcrtc_active_vblanks,
                        guest_vblanks,
                        ee_cycles,
                        field,
                        frame.as_ref(),
                    )
                    .map_err(|e| format!("failed to write frame hash log entry: {e}"))?;
            }
            if bus.is_gs_record_complete() {
                let st = bus.gs_record_stats().unwrap_or_default();
                break 'outer (
                    "EE/IOP",
                    ee.pc,
                    RunStopReason::RecordGsFramesReached {
                        requested_start_vblank: st.requested_start_vblank,
                        actual_start_vblank: st.actual_start_vblank,
                        frames: st.vsync_opcodes as u32,
                        ee_cycles,
                    },
                );
            }
            if guest_boot_detected {
                if let Some(target_guest) = extra.stop_after_guest_vblanks {
                    if guest_vblanks >= target_guest.max(1) {
                        break 'outer (
                            "EE/IOP",
                            ee.pc,
                            RunStopReason::GuestBootReached {
                                entry_pc: extra.expected_guest_entry_pc.unwrap_or(ee.pc),
                                guest_vblanks,
                                ee_cycles,
                            },
                        );
                    }
                }
            }
            if pcrtc_active {
                if steady_snap.is_some() {
                    if let Some(prev_t) = last_steady_frame_t {
                        if steady_frame_times_ms.len() < MAX_STEADY_FRAME_SAMPLES {
                            steady_frame_times_ms.push(prev_t.elapsed().as_secs_f64() * 1000.0);
                        }
                        last_steady_frame_t = Some(Instant::now());
                    }
                } else if let Some(steady_start) = extra.steady_start_vblank {
                    if pcrtc_active_vblanks >= steady_start.max(1) {
                        if extra.profile_wall {
                            if let Some(ref mut j) = jit {
                                j.set_profile_compile_time(true);
                            }
                            if let Some(ref mut ij) = iop_jit {
                                ij.set_profile_compile_time(true);
                            }
                            bus.set_gs_profile_timing(true);
                        }
                        if let Some(ref mut j) = jit {
                            j.reset_invalidation_histogram();
                        }
                        bus.sync_mtgs();
                        let now = Instant::now();
                        last_steady_frame_t = Some(now);
                        steady_snap = Some(SteadyStateSnapshot {
                            start_vblank: pcrtc_active_vblanks,
                            start_time: now,
                            ee_cycles,
                            iop_cycles,
                            gs_writes: bus.gs.internal_write_count,
                            ee_blocks_compiled: jit
                                .as_ref()
                                .map_or(0, |j| j.stats().blocks_compiled),
                            iop_blocks_compiled: iop_jit
                                .as_ref()
                                .map_or(0, |j| j.stats().blocks_compiled),
                            ee_compile_ns: jit.as_ref().map_or(0, |j| j.stats().compile_ns),
                            iop_compile_ns: iop_jit.as_ref().map_or(0, |j| j.stats().compile_ns),
                            ee_jit_stats: jit.as_ref().map(EeJit::stats),
                            mtvu_stats: bus.mtvu_stats(),
                            mtgs_stats: bus.mtgs_stats(),
                        });
                    }
                }
                if let Some(target_vblanks) = stop_after_pcrtc_vblanks {
                    if pcrtc_active_vblanks >= target_vblanks.max(1) {
                        break 'outer (
                            "EE/IOP",
                            ee.pc,
                            RunStopReason::PcrtVblanksReached {
                                vblanks: pcrtc_active_vblanks,
                                ee_cycles,
                            },
                        );
                    }
                }
            }
        }

        if bus.iop_timeslice_due || bus.sif_wakeup_iop {
            bus.iop_timeslice_due = false;
            bus.sif_wakeup_iop = false;
            let elapsed_ee = bus
                .scheduler
                .current_ee_cycle
                .saturating_sub(last_iop_sync_ee_cycle);
            let due_iop = (elapsed_ee / 8) as u32;
            if due_iop > 0 {
                let iop_t0 = (extra.profile_wall && steady_snap.is_some()).then(Instant::now);
                let (ran_iop, err_pc, iop_res) = if let Some(ref mut ijit) = iop_jit {
                    ijit.run_batch_coupled(&mut iop, &mut bus, due_iop)
                } else {
                    iop.run_batch_coupled(&mut bus, due_iop)
                };
                if let Some(t0) = iop_t0 {
                    steady_iop_batch_ns =
                        steady_iop_batch_ns.saturating_add(t0.elapsed().as_nanos() as u64);
                }
                iop_cycles += u64::from(ran_iop);
                last_iop_sync_ee_cycle =
                    last_iop_sync_ee_cycle.saturating_add(u64::from(ran_iop) * 8);
                match iop_res {
                    IopStepResult::Continue | IopStepResult::Exited(_) => {}
                    IopStepResult::UnimplementedImport(imp) => {
                        break 'outer ("IOP", err_pc, RunStopReason::UnimplementedIopImport(imp));
                    }
                    IopStepResult::UnimplementedRegister(reg_err) => {
                        break 'outer (
                            "IOP",
                            err_pc,
                            RunStopReason::UnimplementedIopRegister(reg_err),
                        );
                    }
                    IopStepResult::UnimplementedInstruction { pc, instr } => {
                        break 'outer (
                            "IOP",
                            pc,
                            RunStopReason::UnimplementedInstruction {
                                pc,
                                instr,
                                category: "IOP_R3000A",
                            },
                        );
                    }
                }
                if let Some(tag_err) = bus.pending_sif1_tag_error {
                    break 'outer (
                        "IOP_SIF1",
                        iop.pc,
                        RunStopReason::InvalidIopSif1Tag(tag_err),
                    );
                }
            }
        }
    };

    let mtgs_pre_final_sync_ns = bus
        .mtgs_stats()
        .map_or(0, |g| g.sync_wait_ns.saturating_add(g.backpressure_wait_ns));
    let mtvu_pre_final_sync_ns = bus.mtvu_stats().map_or(0, |m| m.sync_wait_ns);
    if steady_snap.is_some() {
        // Drain pending MTVU + MTGS work for the final settled frame before stopping the clock,
        // excluding final PCRTC readout and worker thread join from the steady-state window.
        bus.sync_mtgs();
    }
    let steady_end_time = Instant::now();
    let steady_end_mtvu = bus.mtvu_stats();
    let steady_end_mtgs = bus.mtgs_stats();
    let steady_top_inv_pages = jit
        .as_ref()
        .map_or([(0u32, 0u64); 8], EeJit::top_invalidation_ranges);

    let mtvu_stats = bus.detach_mtvu();
    // H6: Capture the final PCRTC frame BEFORE `bus.detach_mtgs()` drops a Vulkan backend!
    let final_field = ps2_gs::VsyncField::from_raw(((bus.gs.csr >> 13) & 1) as u8);
    let final_pcrtc_frame = bus.gs.readout_pcrtc_frame(final_field);
    let gs_record_stats = match bus.finish_gs_recorder() {
        Some(Ok(st)) => Some(st),
        Some(Err(err)) => return Err(format!("failed to finalize GS dump: {err}")),
        None => None,
    };
    let frame_hash_summary = match frame_hash_logger {
        Some(logger) => Some(
            logger
                .finish()
                .map_err(|e| format!("failed to finalize frame hash log: {e}"))?,
        ),
        None => None,
    };
    let mtgs_stats = bus.detach_mtgs();
    let jit_stats = jit.as_ref().map(EeJit::stats);
    let iop_jit_stats = iop_jit.as_ref().map(IopJit::stats);
    let vu_jit_stats = jit.as_ref().map(EeJit::vu_stats);
    let fastmem_active = use_jit && fastmem && !bus.fastmem_base_ptr().is_null();

    let steady_state = steady_snap.map(|snap| {
        let wall_secs = steady_end_time
            .saturating_duration_since(snap.start_time)
            .as_secs_f64();
        let (
            mtvu_syncs,
            mtvu_syncs_skipped,
            mtvu_wait_ns,
            mtvu_wait_in_ee_ns,
            mtvu_d2_fence_entries,
            mtvu_d2_fence_exits,
            mtvu_d2_fenced_cycles,
            mtvu_total_ee_cycles,
            mtvu_d2_fence_enter_ns,
            mtvu_d2_fence_exit_ns,
        ) = match (snap.mtvu_stats, steady_end_mtvu.or(mtvu_stats)) {
            (Some(s0), Some(s1)) => (
                s1.sync_total.saturating_sub(s0.sync_total),
                s1.syncs_skipped_idle.saturating_sub(s0.syncs_skipped_idle),
                s1.sync_wait_ns.saturating_sub(s0.sync_wait_ns),
                mtvu_pre_final_sync_ns.saturating_sub(s0.sync_wait_ns),
                s1.d2_fence_entries.saturating_sub(s0.d2_fence_entries),
                s1.d2_fence_exits.saturating_sub(s0.d2_fence_exits),
                s1.d2_fenced_cycles.saturating_sub(s0.d2_fenced_cycles),
                s1.total_ee_cycles.saturating_sub(s0.total_ee_cycles),
                s1.d2_fence_enter_ns.saturating_sub(s0.d2_fence_enter_ns),
                s1.d2_fence_exit_ns.saturating_sub(s0.d2_fence_exit_ns),
            ),
            _ => (0, 0, 0, 0, 0, 0, 0, 0, 0, 0),
        };
        let (
            mtgs_syncs,
            mtgs_wait_ns,
            mtgs_wait_in_ee_ns,
            vk_gpu_ns,
            dual_src_draws,
            one_one_draws,
            exact_feedback_draws,
            exact_feedback_reasons,
            shuffles,
            rt_fast_copies,
            render_passes,
            cpu_rb,
            cpu_rb_reasons,
            tex_in_rt_reasons,
            vk_submits,
            vk_submit_reasons,
            vk_queue_submit_ns,
            vk_fence_wait_ns,
            vk_submit_hist,
            vk_gpu_ts_supported,
            vk_gpu_ts_ns,
            pipelines_compiled,
        ) = match (snap.mtgs_stats, steady_end_mtgs.or(mtgs_stats)) {
            (Some(g0), Some(g1)) => {
                let t0 = g0.gs_telemetry;
                let t1 = g1.gs_telemetry;
                let f0 = t0.exact_feedback_reasons;
                let f1 = t1.exact_feedback_reasons;
                let r0 = t0.cpu_rb_reasons;
                let r1 = t1.cpu_rb_reasons;
                let tr0 = t0.tex_in_rt_reasons;
                let tr1 = t1.tex_in_rt_reasons;
                let g0_wait = g0.sync_wait_ns.saturating_add(g0.backpressure_wait_ns);
                let g1_wait = g1.sync_wait_ns.saturating_add(g1.backpressure_wait_ns);
                (
                    g1.sync_total.saturating_sub(g0.sync_total),
                    g1_wait.saturating_sub(g0_wait),
                    mtgs_pre_final_sync_ns.saturating_sub(g0_wait),
                    t1.gpu_work_ns.saturating_sub(t0.gpu_work_ns),
                    t1.dual_src_draws_total
                        .saturating_sub(t0.dual_src_draws_total),
                    t1.one_one_blend_draws_total
                        .saturating_sub(t0.one_one_blend_draws_total),
                    t1.exact_feedback_draws_total
                        .saturating_sub(t0.exact_feedback_draws_total),
                    ps2_gs::ExactFeedbackBreakdown {
                        blend_eq: f1.blend_eq.saturating_sub(f0.blend_eq),
                        c_gt_80: f1.c_gt_80.saturating_sub(f0.c_gt_80),
                        c_ad: f1.c_ad.saturating_sub(f0.c_ad),
                        pabe: f1.pabe.saturating_sub(f0.pabe),
                        date: f1.date.saturating_sub(f0.date),
                        colclamp0: f1.colclamp0.saturating_sub(f0.colclamp0),
                        dthe_16bit: f1.dthe_16bit.saturating_sub(f0.dthe_16bit),
                        bitwise_fbmsk: f1.bitwise_fbmsk.saturating_sub(f0.bitwise_fbmsk),
                        afail_rgb_only: f1.afail_rgb_only.saturating_sub(f0.afail_rgb_only),
                        forced_exact: f1.forced_exact.saturating_sub(f0.forced_exact),
                    },
                    t1.channel_shuffles_folded
                        .saturating_sub(t0.channel_shuffles_folded),
                    t1.rt_fast_copies.saturating_sub(t0.rt_fast_copies),
                    t1.render_passes_total
                        .saturating_sub(t0.render_passes_total),
                    t1.cpu_rt_readbacks.saturating_sub(t0.cpu_rt_readbacks),
                    ps2_gs::CpuReadbackBreakdown {
                        tex_in_rt: r1.tex_in_rt.saturating_sub(r0.tex_in_rt),
                        clut_from_rt: r1.clut_from_rt.saturating_sub(r0.clut_from_rt),
                        trxdir_0: r1.trxdir_0.saturating_sub(r0.trxdir_0),
                        trxdir_1_2: r1.trxdir_1_2.saturating_sub(r0.trxdir_1_2),
                        format_switch: r1.format_switch.saturating_sub(r0.format_switch),
                        pcrtc_fallback: r1.pcrtc_fallback.saturating_sub(r0.pcrtc_fallback),
                        surface_readout: r1.surface_readout.saturating_sub(r0.surface_readout),
                        depth_as_tex: r1.depth_as_tex.saturating_sub(r0.depth_as_tex),
                    },
                    ps2_gs::TexInRtBreakdown {
                        fmt_mismatch: tr1.fmt_mismatch.saturating_sub(tr0.fmt_mismatch),
                        subpage_tbp: tr1.subpage_tbp.saturating_sub(tr0.subpage_tbp),
                        different_fbp: tr1.different_fbp.saturating_sub(tr0.different_fbp),
                        bw_mismatch: tr1.bw_mismatch.saturating_sub(tr0.bw_mismatch),
                        dim_exceeds_rt: tr1.dim_exceeds_rt.saturating_sub(tr0.dim_exceeds_rt),
                        partial_owner: tr1.partial_owner.saturating_sub(tr0.partial_owner),
                    },
                    t1.vk_submits_total.saturating_sub(t0.vk_submits_total),
                    t1.vk_submit_reasons.saturating_sub(t0.vk_submit_reasons),
                    t1.vk_queue_submit_ns.saturating_sub(t0.vk_queue_submit_ns),
                    t1.vk_fence_wait_ns.saturating_sub(t0.vk_fence_wait_ns),
                    t1.vk_submit_hist.saturating_sub(t0.vk_submit_hist),
                    t1.gpu_timestamps_supported,
                    t1.gpu_timestamp_ns.saturating_sub(t0.gpu_timestamp_ns),
                    t1.pipelines_compiled.saturating_sub(t0.pipelines_compiled),
                )
            }
            _ => (
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                ps2_gs::ExactFeedbackBreakdown::default(),
                0,
                0,
                0,
                0,
                ps2_gs::CpuReadbackBreakdown::default(),
                ps2_gs::TexInRtBreakdown::default(),
                0,
                ps2_gs::VkSubmitBreakdown::default(),
                0,
                0,
                ps2_gs::VkSubmitHistogram::default(),
                false,
                0,
                0,
            ),
        };
        let (
            ee_smc_fastmem_inv,
            ee_smc_fastmem_false,
            ee_smc_bus_dmac_inv,
            ee_icache_inv,
            ee_tlb_inv,
            ee_veh_promote_inv,
            ee_cache_full_inv,
            ee_idle_skip_cycles,
        ) = match (snap.ee_jit_stats, jit_stats) {
            (Some(j0), Some(j1)) => (
                j1.smc_fastmem_inv.saturating_sub(j0.smc_fastmem_inv),
                j1.smc_fastmem_false_hits
                    .saturating_sub(j0.smc_fastmem_false_hits),
                j1.smc_bus_dmac_inv.saturating_sub(j0.smc_bus_dmac_inv),
                j1.icache_invalidations
                    .saturating_sub(j0.icache_invalidations),
                j1.tlb_invalidations.saturating_sub(j0.tlb_invalidations),
                j1.veh_promote_inv.saturating_sub(j0.veh_promote_inv),
                j1.cache_resets.saturating_sub(j0.cache_resets),
                j1.idle_skip_cycles.saturating_sub(j0.idle_skip_cycles),
            ),
            _ => (0, 0, 0, 0, 0, 0, 0, 0),
        };
        let ee_compile_ns = jit_stats
            .map_or(0, |s| s.compile_ns)
            .saturating_sub(snap.ee_compile_ns);
        let iop_compile_ns = iop_jit_stats
            .map_or(0, |s| s.compile_ns)
            .saturating_sub(snap.iop_compile_ns);
        let ee_exec_ns = steady_ee_batch_ns
            .saturating_sub(ee_compile_ns)
            .saturating_sub(mtvu_wait_in_ee_ns)
            .saturating_sub(mtgs_wait_in_ee_ns);
        let iop_exec_ns = steady_iop_batch_ns.saturating_sub(iop_compile_ns);
        SteadyStateDelta {
            start_vblank: snap.start_vblank,
            end_vblank: pcrtc_active_vblanks,
            wall_secs,
            ee_cycles: ee_cycles.saturating_sub(snap.ee_cycles),
            iop_cycles: iop_cycles.saturating_sub(snap.iop_cycles),
            gs_writes: bus.gs.internal_write_count.saturating_sub(snap.gs_writes),
            ee_blocks_compiled: jit_stats
                .map_or(0, |s| s.blocks_compiled)
                .saturating_sub(snap.ee_blocks_compiled),
            iop_blocks_compiled: iop_jit_stats
                .map_or(0, |s| s.blocks_compiled)
                .saturating_sub(snap.iop_blocks_compiled),
            ee_smc_fastmem_inv,
            ee_smc_fastmem_false,
            ee_smc_bus_dmac_inv,
            ee_icache_inv,
            ee_tlb_inv,
            ee_veh_promote_inv,
            ee_cache_full_inv,
            ee_idle_skip_cycles,
            ee_top_inv_pages: steady_top_inv_pages,
            ee_exec_ns,
            iop_exec_ns,
            jit_compile_ns: ee_compile_ns.saturating_add(iop_compile_ns),
            vk_gpu_ns,
            mtvu_syncs,
            mtvu_syncs_skipped,
            mtvu_wait_ns,
            mtvu_d2_fence_entries,
            mtvu_d2_fence_exits,
            mtvu_d2_fenced_cycles,
            mtvu_total_ee_cycles,
            mtvu_d2_fence_enter_ns,
            mtvu_d2_fence_exit_ns,
            mtgs_syncs,
            mtgs_wait_ns,
            dual_src_draws,
            one_one_draws,
            exact_feedback_draws,
            exact_feedback_reasons,
            shuffles,
            rt_fast_copies,
            render_passes,
            cpu_rb,
            cpu_rb_reasons,
            tex_in_rt_reasons,
            vk_submits,
            vk_submit_reasons,
            vk_queue_submit_ns,
            vk_fence_wait_ns,
            vk_submit_hist,
            vk_gpu_ts_supported,
            vk_gpu_ts_ns,
            pipelines_compiled,
            frame_percentiles: compute_frame_percentiles_ms(&steady_frame_times_ms),
        }
    });

    Ok(BiosBootReport {
        stop_cpu,
        stop_pc,
        stop_reason,
        ee_cycles,
        iop_cycles,
        ee_pc: ee.pc,
        ee_cop0_count: ee.cop0_regs[ps2_core::ee::cop0_reg::COUNT],
        iop_pc: iop.pc,
        pcrtc_active_vblanks,
        guest_boot_detected: bus.guest_entry_triggered(),
        guest_vblanks,
        final_pcrtc_frame,
        jit_stats,
        iop_jit_stats,
        vu_jit_stats,
        mtvu_stats,
        mtgs_stats,
        steady_state,
        gs_record_stats,
        frame_hash_summary,
        fastmem_active,
        bus,
    })
}

fn write_rgb_png(path: &Path, width: u32, height: u32, rgb: &[u8]) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)
                .map_err(|e| format!("failed to create directory {}: {e}", parent.display()))?;
        }
    }
    let file = fs::File::create(path)
        .map_err(|e| format!("failed to create PNG {}: {e}", path.display()))?;
    let mut encoder = png::Encoder::new(std::io::BufWriter::new(file), width, height);
    encoder.set_color(png::ColorType::Rgb);
    encoder.set_depth(png::BitDepth::Eight);
    let mut writer = encoder
        .write_header()
        .map_err(|e| format!("failed to write PNG header {}: {e}", path.display()))?;
    writer
        .write_image_data(rgb)
        .map_err(|e| format!("failed to write PNG pixels {}: {e}", path.display()))?;
    Ok(())
}

fn run_bench_browser(
    bios_path: &Path,
    no_companions: bool,
    steady_start_vblank: u64,
    stop_after_pcrtc_vblanks: u64,
    max_ee_cycles: u64,
    ee_cycle_rate: ps2_core::ee::EeCycleRate,
    mode: EeExecMode,
) -> ExitCode {
    let resolved_path = if bios_path.is_dir() {
        bios_path.join("scph10000.bin")
    } else {
        bios_path.to_path_buf()
    };
    let bios_bytes = match fs::read(&resolved_path) {
        Ok(b) => b,
        Err(err) => {
            eprintln!(
                "ERROR: failed to read BIOS image at {}: {err}",
                resolved_path.display()
            );
            return ExitCode::FAILURE;
        }
    };
    let companions = if no_companions {
        None
    } else {
        match load_bios_companions(&resolved_path) {
            Ok(c) => Some(c),
            Err(err) => {
                eprintln!(
                    "ERROR: failed to load BIOS companion files next to {}: {err}",
                    resolved_path.display()
                );
                return ExitCode::FAILURE;
            }
        }
    };

    let report = match run_bios_boot_with_options(
        &bios_bytes,
        companions.as_ref(),
        None,
        Some(stop_after_pcrtc_vblanks),
        max_ee_cycles,
        mode,
        BiosBootExtra {
            trace_cdvd: false,
            profile_wall: true,
            steady_start_vblank: Some(steady_start_vblank),
            ee_cycle_rate,
            ..BiosBootExtra::default()
        },
    ) {
        Ok(r) => r,
        Err(err) => {
            eprintln!("ERROR: {err}");
            return ExitCode::FAILURE;
        }
    };

    let Some(ref ss) = report.steady_state else {
        eprintln!(
            "ERROR: --bench-browser stopped before steady-state window VBlank {steady_start_vblank} -> {stop_after_pcrtc_vblanks} (stop={:?}, pcrtc_vblanks={})",
            report.stop_reason, report.pcrtc_active_vblanks
        );
        return ExitCode::FAILURE;
    };

    let romver = report
        .bus
        .bios_info
        .as_ref()
        .map_or_else(|| "<unknown>".to_owned(), |i| i.romver_str());
    let vmode = report
        .bus
        .bios_info
        .as_ref()
        .map_or("?", |i| i.video_mode.as_str());
    let frames = ss.end_vblank.saturating_sub(ss.start_vblank).max(1);
    let mcps = mcycles_per_sec(ss.ee_cycles, ss.wall_secs);
    let rt = mcps / EE_CLOCK_MHZ;
    let (p50_str, p99_str, p99_9_str) = match ss.frame_percentiles {
        Some(fp) => (
            format!("{:.3}ms", fp.p50_ms),
            fp.p99_ms
                .map_or_else(|| "n/a".to_owned(), |v| format!("{v:.3}ms")),
            fp.p99_9_ms
                .map_or_else(|| "n/a".to_owned(), |v| format!("{v:.3}ms")),
        ),
        None => ("n/a".to_owned(), "n/a".to_owned(), "n/a".to_owned()),
    };

    let wall_ms = ss.wall_secs * 1000.0;
    let ns_to_ms = |ns: u64| (ns as f64) / 1_000_000.0;
    let pct = |ns: u64| {
        if wall_ms > 0.0 {
            (ns_to_ms(ns) / wall_ms) * 100.0
        } else {
            0.0
        }
    };
    let wall_ns = (ss.wall_secs * 1_000_000_000.0) as u64;
    let t1_sum_ns = ss
        .ee_exec_ns
        .saturating_add(ss.iop_exec_ns)
        .saturating_add(ss.jit_compile_ns)
        .saturating_add(ss.mtvu_wait_ns)
        .saturating_add(ss.mtgs_wait_ns);
    let other_ns = wall_ns.saturating_sub(t1_sum_ns);

    println!(
        "BENCH-BROWSER | bios={romver} | mode={vmode} | vb={}..{} ({frames}f) | wall={:.3}s | ee_mhz={mcps:.2} | rt={rt:.2}x | P50={p50_str} P99={p99_str} P99.9={p99_9_str} | mtvu={:.2}ms(sync={},skip={}) | mtgs={:.2}ms(sync={}) | vk_fb={} | cpu_rb={}(tex_rt={}) | jit_new=(ee={},iop={})",
        ss.start_vblank,
        ss.end_vblank,
        ss.wall_secs,
        ns_to_ms(ss.mtvu_wait_ns),
        ss.mtvu_syncs,
        ss.mtvu_syncs_skipped,
        ns_to_ms(ss.mtgs_wait_ns),
        ss.mtgs_syncs,
        ss.exact_feedback_draws,
        ss.cpu_rb,
        ss.cpu_rb_reasons.tex_in_rt,
        ss.ee_blocks_compiled,
        ss.iop_blocks_compiled
    );
    println!(
        "BENCH-BROWSER-WALL | T1(wall={wall_ms:.1}ms): ee_exec={:.1}ms({:.1}%) iop={:.1}ms({:.1}%) jit_compile={:.1}ms({:.1}%) mtvu_wait={:.1}ms({:.1}%) mtgs_wait={:.1}ms({:.1}%) other={:.1}ms({:.1}%) | T3_vulkan={:.1}ms",
        ns_to_ms(ss.ee_exec_ns),
        pct(ss.ee_exec_ns),
        ns_to_ms(ss.iop_exec_ns),
        pct(ss.iop_exec_ns),
        ns_to_ms(ss.jit_compile_ns),
        pct(ss.jit_compile_ns),
        ns_to_ms(ss.mtvu_wait_ns),
        pct(ss.mtvu_wait_ns),
        ns_to_ms(ss.mtgs_wait_ns),
        pct(ss.mtgs_wait_ns),
        ns_to_ms(other_ns),
        pct(other_ns),
        ns_to_ms(ss.vk_gpu_ns)
    );
    let tr = ss.tex_in_rt_reasons;
    let mut top8_str = String::new();
    for (idx, &(page_base, cnt)) in ss.ee_top_inv_pages.iter().enumerate() {
        if cnt == 0 {
            break;
        }
        if idx > 0 {
            top8_str.push_str(", ");
        }
        let end = page_base.saturating_add(0x0FFF);
        top8_str.push_str(&format!("0x{page_base:08X}..0x{end:08X}:{cnt}"));
    }
    if top8_str.is_empty() {
        top8_str.push_str("none");
    }
    println!(
        "BENCH-BROWSER-DIAG | rp={} rt_copy={} | tex_rt[{}]=[fmt={}, subpage={}, diff_fbp={}, bw={}, dim={}, partial={}] | ee_inv=[smc_fm={}(false={}), smc_bus={}, icache={}, tlb={}, veh={}, full={}] | idle_skip={} | top8_4k=[{top8_str}]",
        ss.render_passes,
        ss.rt_fast_copies,
        tr.total(),
        tr.fmt_mismatch,
        tr.subpage_tbp,
        tr.different_fbp,
        tr.bw_mismatch,
        tr.dim_exceeds_rt,
        tr.partial_owner,
        ss.ee_smc_fastmem_inv,
        ss.ee_smc_fastmem_false,
        ss.ee_smc_bus_dmac_inv,
        ss.ee_icache_inv,
        ss.ee_tlb_inv,
        ss.ee_veh_promote_inv,
        ss.ee_cache_full_inv,
        ss.ee_idle_skip_cycles
    );
    if ss.vk_submits > 0 {
        let submits_per_f = if frames > 0 {
            (ss.vk_submits as f64) / (frames as f64)
        } else {
            0.0
        };
        let sub_ms_per_f = if frames > 0 {
            ns_to_ms(ss.vk_queue_submit_ns) / (frames as f64)
        } else {
            0.0
        };
        let wait_ms_per_f = if frames > 0 {
            ns_to_ms(ss.vk_fence_wait_ns) / (frames as f64)
        } else {
            0.0
        };
        let avg_sub_us = (ss.vk_queue_submit_ns as f64) / ((ss.vk_submits as f64) * 1000.0);
        let avg_wait_us = (ss.vk_fence_wait_ns as f64) / ((ss.vk_submits as f64) * 1000.0);
        let gpu_ts_str = if ss.vk_gpu_ts_supported {
            format!(
                "{:.2}ms ({:.3}ms/f)",
                ns_to_ms(ss.vk_gpu_ts_ns),
                if frames > 0 {
                    ns_to_ms(ss.vk_gpu_ts_ns) / (frames as f64)
                } else {
                    0.0
                }
            )
        } else {
            "n/a".to_string()
        };
        let sr = ss.vk_submit_reasons;
        println!(
            "BENCH-BROWSER-SUBMIT | vk_submits={} ({submits_per_f:.2}/f) | vkQueueSubmit={:.2}ms ({sub_ms_per_f:.3}ms/f, {avg_sub_us:.1}us/sub) | vkWaitForFences={:.2}ms ({wait_ms_per_f:.3}ms/f, {avg_wait_us:.1}us/sub) | gpu_ts={gpu_ts_str} | reasons=[readback={}, feedback_copy={}, upload={}, frame_end={}, flush={}] | hist=[{}]",
            ss.vk_submits,
            ns_to_ms(ss.vk_queue_submit_ns),
            ns_to_ms(ss.vk_fence_wait_ns),
            sr.readback,
            sr.feedback_copy,
            sr.upload,
            sr.frame_end,
            sr.flush,
            ss.vk_submit_hist.format_compact(),
        );
    }
    ExitCode::SUCCESS
}

fn print_hw_state_dump(bus: &Bus) {
    println!("--- HW State Dump (--dump-hw-state) ---");
    println!(
        "  EE INTC:  stat=0x{:04X} mask=0x{:04X} int0_pending={}",
        bus.intc.read_stat(),
        bus.intc.read_mask(),
        bus.intc.int0_pending()
    );
    println!(
        "  EE DMAC:  ctrl=0x{:08X} stat=0x{:08X} pcr=0x{:08X} sqwc=0x{:08X} enable=0x{:08X}",
        bus.dmac.d_ctrl, bus.dmac.d_stat, bus.dmac.d_pcr, bus.dmac.d_sqwc, bus.dmac.d_enable
    );
    const EE_CH_NAMES: [&str; 10] = [
        "VIF0", "VIF1", "GIF", "fromIPU", "toIPU", "SIF0", "SIF1", "SIF2", "fromSPR", "toSPR",
    ];
    for (idx, ch) in bus.dmac.channels.iter().enumerate() {
        if (ch.chcr & (1 << 8)) != 0 || ch.qwc != 0 {
            println!(
                "    EE_DMA[{idx}:{}]: chcr=0x{:08X} madr=0x{:08X} qwc=0x{:04X} tadr=0x{:08X}",
                EE_CH_NAMES[idx], ch.chcr, ch.madr, ch.qwc, ch.tadr
            );
        }
    }
    println!(
        "  IOP INTC: stat=0x{:08X} mask=0x{:08X} ctrl=0x{:X} irq_pending={}",
        bus.iop_intc.read_stat(),
        bus.iop_intc.read_mask(),
        bus.iop_intc.peek_ctrl(),
        bus.iop_intc.irq_pending()
    );
    println!(
        "  IOP DMAC: dpcr=0x{:08X} dpcr2=0x{:08X} dicr=0x{:08X} dicr2=0x{:08X} dmacen=0x{:X} dmacinten=0x{:X} spu2_words_left={:?}",
        bus.iop_dmac.dpcr,
        bus.iop_dmac.dpcr2,
        bus.iop_dmac.dicr,
        bus.iop_dmac.dicr2,
        bus.iop_dmac.dmacen,
        bus.iop_dmac.dmacinten,
        bus.iop_dmac.spu2_words_left
    );
    println!(
        "    IOP_SIF: sif0={:?} sif1={:?}",
        bus.iop_dmac.sif0_state, bus.iop_dmac.sif1_state
    );
    match bus.pending_sif1_tag_error {
        Some(err) => println!(
            "    IOP_SIF1_TAG_ERROR: cycle={} raw_madr=0x{:08X} words={} w=[0x{:08X},0x{:08X},0x{:08X},0x{:08X}]",
            err.ee_cycle, err.raw_madr, err.words, err.w0, err.w1, err.w2, err.w3
        ),
        None => println!("    IOP_SIF1_TAG_ERROR: None"),
    }
    match bus.iop_sif1_addr_diag {
        Some(diag) => println!(
            "    IOP_SIF1_ADDR_DIAG: count={} first_cycle={} raw_madr=0x{:08X} masked_madr=0x{:08X} words={} w=[0x{:08X},0x{:08X},0x{:08X},0x{:08X}]",
            diag.count,
            diag.first_ee_cycle,
            diag.first_raw_madr,
            diag.first_masked_madr,
            diag.first_words,
            diag.first_w0,
            diag.first_w1,
            diag.first_w2,
            diag.first_w3
        ),
        None => println!("    IOP_SIF1_ADDR_DIAG: None"),
    }
    const IOP_CH_NAMES: [&str; 13] = [
        "MDECin", "MDECout", "SIF2", "CDVD", "SPU0", "PIO", "OTC", "SPU1", "DEV9", "SIF0", "SIF1",
        "SIO2in", "SIO2out",
    ];
    for (idx, ch) in bus.iop_dmac.channels.iter().enumerate() {
        if (ch.chcr & (1 << 24)) != 0 || matches!(idx, 3 | 4 | 7 | 9 | 10 | 11 | 12) {
            println!(
                "    IOP_DMA[{idx:>2}:{}]: chcr=0x{:08X} madr=0x{:08X} bcr=0x{:08X} tadr=0x{:08X}",
                IOP_CH_NAMES[idx], ch.chcr, ch.madr, ch.bcr, ch.tadr
            );
        }
    }
    println!(
        "  CDVD:     ncmd=0x{:02X} nstat=0x{:02X} err=0x{:02X} istat=0x{:02X} stat=0x{:02X} type=0x{:02X} lsn={} staged={}B awaiting_dma={} dec=0x{:02X}",
        bus.cdvd.n_cmd(),
        bus.cdvd.n_status(),
        bus.cdvd.last_error(),
        bus.cdvd.i_stat(),
        bus.cdvd.drive_status(),
        bus.cdvd.disc_type().as_u8(),
        bus.cdvd.current_lsn(),
        bus.cdvd.staged_remaining(),
        bus.cdvd.is_awaiting_dma_completion(),
        bus.cdvd.dec_ctrl()
    );
    println!(
        "  SIO2:     ctrl=0x{:08X} recv1=0x{:08X} recv2=0x{:08X} recv3=0x{:08X} istat=0x{:08X} rx_avail={}",
        bus.sio2.ctrl,
        bus.sio2.recv1,
        bus.sio2.recv2,
        bus.sio2.recv3,
        bus.sio2.istat,
        bus.sio2.rx_available()
    );
    println!(
        "  SPU2:     samples={} spdif_irqinfo=0x{:04X} pcm_ring_len={}",
        bus.spu2.samples_generated,
        bus.spu2.spdif_irqinfo,
        bus.spu2.pcm_out.len()
    );
    for (ci, core) in bus.spu2.cores.iter().enumerate() {
        let active_voices = core.voices.iter().filter(|v| v.adsr.level > 0).count();
        println!(
            "    SPU2_C{ci}: attr=0x{:04X} admas=0x{:04X} statx=0x{:04X} tsa=0x{:05X} irqa=0x{:05X} irq={} io_fifo={} active_voices={} adma(play={},fill={},cur={},rdy={:?})",
            core.attr,
            core.admas,
            core.statx,
            core.tsa,
            core.irqa,
            core.irq_pending,
            core.io_fifo_len,
            active_voices,
            core.adma.play_buf,
            core.adma.fill_buf,
            core.adma.sample_cursor,
            core.adma.buf_ready
        );
    }
    println!(
        "  IPU:      ctrl_cfg=0x{:08X} busy={} ifc={} ofc={} bp={} fp={} ecd={} scd={}",
        bus.ipu.ctrl_config,
        bus.ipu.busy,
        bus.ipu.ifc,
        bus.ipu.ofc,
        bus.ipu.bp,
        bus.ipu.fp,
        bus.ipu.ecd,
        bus.ipu.scd
    );
}

#[allow(clippy::too_many_arguments)]
fn run_bios_boot(
    bios_path: &Path,
    disc_path: Option<&Path>,
    fast_boot: bool,
    no_companions: bool,
    trace_cdvd: bool,
    trace_sif: Option<&Path>,
    dump_hw_state: bool,
    stop_on_guest_boot: bool,
    stop_after_guest_vblanks: Option<u64>,
    dump_frame: Option<&Path>,
    frame_hash_log: Option<&Path>,
    pad_script_path: Option<&Path>,
    record_gs: Option<&Path>,
    record_gs_start_vblank: u64,
    record_gs_frames: Option<u32>,
    stop_after_pcrtc_vblanks: Option<u64>,
    steady_start_vblank: Option<u64>,
    max_ee_cycles: u64,
    ee_cycle_rate: ps2_core::ee::EeCycleRate,
    game_cfg: GameConfigSources<'_>,
    mode: EeExecMode,
) -> ExitCode {
    let resolved_path = if bios_path.is_dir() {
        bios_path.join("scph10000.bin")
    } else {
        bios_path.to_path_buf()
    };

    let bios_bytes = match fs::read(&resolved_path) {
        Ok(b) => b,
        Err(err) => {
            eprintln!(
                "ERROR: failed to read BIOS image at {}: {err}",
                resolved_path.display()
            );
            return ExitCode::FAILURE;
        }
    };

    let companions = if no_companions {
        None
    } else {
        match load_bios_companions(&resolved_path) {
            Ok(c) => Some(c),
            Err(err) => {
                eprintln!(
                    "ERROR: failed to load BIOS companion files next to {}: {err}",
                    resolved_path.display()
                );
                return ExitCode::FAILURE;
            }
        }
    };

    let mut disc_meta: Option<DiscBootMetadata> = None;
    let disc = if let Some(dp) = disc_path {
        match open_disc_image(dp) {
            Ok(mut img) => {
                disc_meta = Some(inspect_disc_boot_metadata(img.as_mut()));
                Some(img)
            }
            Err(err) => {
                eprintln!("ERROR: failed to open disc image {}: {err}", dp.display());
                return ExitCode::FAILURE;
            }
        }
    } else {
        None
    };

    let (mode, ee_cycle_rate, resolved_game_cfg_line) = if game_cfg.has_file_sources() {
        let (resolved, per_game_path) =
            match resolve_session_game_config(&game_cfg, disc_meta.as_ref()) {
                Ok(v) => v,
                Err(err) => {
                    eprintln!("ERROR: GameDb/config resolution failed: {err}");
                    return ExitCode::FAILURE;
                }
            };
        let eff_mode = match apply_resolved_game_config_to_mode(mode, &resolved) {
            Ok(m) => m,
            Err(err) => {
                eprintln!("ERROR: {err}");
                return ExitCode::FAILURE;
            }
        };
        let pg_desc = per_game_path
            .as_ref()
            .map_or_else(|| "none".to_owned(), |p| p.display().to_string());
        let line = format!(
            "GameConfig: ee_rate={}% | blend={:?} | mtvu={} | mtgs={} | idle_skip={} | fpu={:?} | matched=[serial={}, crc32={}, per_game={}]",
            resolved.ee_cycle_rate.pct(),
            resolved.blend_accuracy,
            resolved.mtvu,
            resolved.mtgs,
            resolved.idle_skip,
            resolved.jit_fpu_mode,
            resolved.matched_gamedb_serial,
            resolved.matched_gamedb_crc32,
            pg_desc,
        );
        (eff_mode, resolved.ee_cycle_rate, Some(line))
    } else if ee_cycle_rate.pct() != ps2_core::ee::DEFAULT_EE_CYCLE_RATE_PCT {
        (
            mode,
            ee_cycle_rate,
            Some(format!("GameConfig: ee_rate={}%", ee_cycle_rate.pct())),
        )
    } else {
        (mode, ee_cycle_rate, None)
    };

    let eff_guest_vblanks =
        stop_after_guest_vblanks.or(if stop_on_guest_boot { Some(1) } else { None });
    let expected_guest_entry_pc = disc_meta.as_ref().and_then(|m| m.boot_elf_entry_pc);
    let expected_guest_elf_lba_range = disc_meta.as_ref().and_then(|m| {
        m.boot_elf_entry
            .as_ref()
            .map(|e| (e.lba, e.size.div_ceil(2048).max(1)))
    });
    let gs_dump_crc_override = disc_meta.as_ref().and_then(|m| m.boot_elf_crc32);

    let fast_boot_validated: Option<(String, String, u32, u32, u32)> = if fast_boot {
        if disc_path.is_none() {
            eprintln!("ERROR: --fast-boot requires --boot-disc <DISC_PATH>");
            return ExitCode::FAILURE;
        }
        let Some(boot2_path) = disc_meta
            .as_ref()
            .and_then(|m| m.system_cnf.as_ref())
            .and_then(|c| c.boot2.as_deref())
            .map(str::trim)
            .filter(|s| !s.is_empty())
        else {
            eprintln!(
                "ERROR: --fast-boot requires a disc with a valid SYSTEM.CNF BOOT2 entry (none found)"
            );
            return ExitCode::FAILURE;
        };
        let validated = match ps2_core::bus::validate_bios_for_fast_boot(&bios_bytes) {
            Ok(v) => v,
            Err(err) => {
                eprintln!("ERROR: {err}");
                return ExitCode::FAILURE;
            }
        };
        Some((
            boot2_path.to_owned(),
            validated.bios_info.romver_str(),
            validated.args_base,
            validated.main_pc,
            validated.osdsys_slot_addr,
        ))
    } else {
        None
    };
    let fast_boot_target =
        fast_boot_validated
            .as_ref()
            .map(|(boot2, romver, args_addr, main_pc, slot_addr)| {
                (
                    boot2.as_str(),
                    romver.as_str(),
                    *args_addr,
                    *main_pc,
                    *slot_addr,
                )
            });

    let loaded_pad_script = if let Some(script_path) = pad_script_path {
        match pad_script::PadScript::load_file(script_path) {
            Ok(s) => Some(s),
            Err(err) => {
                eprintln!("ERROR: {err}");
                return ExitCode::FAILURE;
            }
        }
    } else {
        None
    };

    let mut diff_sync_report: Option<(&'static str, BiosBootReport, f64)> = None;
    let diff_sync_mode = match mode {
        EeExecMode::DiffMtvu {
            fastmem,
            idle_skip,
            fpu_mode,
        } => Some((
            "DIFF-MTVU",
            EeExecMode::Jit {
                fastmem,
                idle_skip,
                fpu_mode,
                mtvu: false,
                mtgs: false,
                vulkan: false,
                vulkan_exact_blend: false,
            },
        )),
        EeExecMode::DiffMtgs {
            fastmem,
            idle_skip,
            fpu_mode,
            mtvu,
            vulkan,
            ..
        } => Some((
            match (mtvu, vulkan) {
                (true, true) => "DIFF-MTGS+MTVU (Vulkan)",
                (false, true) => "DIFF-MTGS (Vulkan)",
                (true, false) => "DIFF-MTGS+MTVU",
                (false, false) => "DIFF-MTGS",
            },
            EeExecMode::Jit {
                fastmem,
                idle_skip,
                fpu_mode,
                mtvu: false,
                mtgs: false,
                vulkan: false,
                vulkan_exact_blend: false,
            },
        )),
        _ => None,
    };
    if let Some((diff_tag, sync_mode)) = diff_sync_mode {
        let sync_disc = match disc_path {
            Some(dp) => match open_disc_image(dp) {
                Ok(img) => Some(img),
                Err(err) => {
                    eprintln!("ERROR: failed to reopen disc image {}: {err}", dp.display());
                    return ExitCode::FAILURE;
                }
            },
            None => None,
        };
        let t0 = Instant::now();
        let sync_rep = match run_bios_boot_with_options(
            &bios_bytes,
            companions.as_ref(),
            sync_disc,
            stop_after_pcrtc_vblanks,
            max_ee_cycles,
            sync_mode,
            BiosBootExtra {
                trace_cdvd: false,
                trace_sif: false,
                profile_wall: false,
                expected_guest_entry_pc,
                expected_guest_elf_lba_range,
                stop_after_guest_vblanks: eff_guest_vblanks,
                steady_start_vblank: None,
                gs_dump_crc_override,
                record_gs: None,
                record_gs_start_vblank: 0,
                record_gs_frames: None,
                frame_hash_log: None,
                pad_script: loaded_pad_script.as_ref(),
                fast_boot_target,
                ee_cycle_rate,
            },
        ) {
            Ok(r) => r,
            Err(err) => {
                eprintln!("ERROR: {err}");
                return ExitCode::FAILURE;
            }
        };
        diff_sync_report = Some((diff_tag, sync_rep, t0.elapsed().as_secs_f64()));
    }

    let mtvu_t0 = Instant::now();
    let report = match run_bios_boot_with_options(
        &bios_bytes,
        companions.as_ref(),
        disc,
        stop_after_pcrtc_vblanks,
        max_ee_cycles,
        mode,
        BiosBootExtra {
            trace_cdvd,
            trace_sif: trace_sif.is_some(),
            profile_wall: false,
            expected_guest_entry_pc,
            expected_guest_elf_lba_range,
            stop_after_guest_vblanks: eff_guest_vblanks,
            steady_start_vblank,
            gs_dump_crc_override,
            record_gs,
            record_gs_start_vblank,
            record_gs_frames,
            frame_hash_log,
            pad_script: loaded_pad_script.as_ref(),
            fast_boot_target,
            ee_cycle_rate,
        },
    ) {
        Ok(r) => r,
        Err(err) => {
            eprintln!("ERROR: {err}");
            return ExitCode::FAILURE;
        }
    };
    let main_elapsed_s = mtvu_t0.elapsed().as_secs_f64();
    let disc_summary = disc_meta.as_ref().map(format_disc_metadata_line);

    let bios_label = resolved_path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("<bios>");

    println!("=== LLE BIOS BOOT REPORT ({bios_label}) ===");
    if let Some(ref info) = report.bus.bios_info {
        println!(
            "ROMVER: {} | Generation: {} | Region: {} | Video: {} | Date: {}",
            info.romver_str(),
            info.generation.as_str(),
            info.region.as_str(),
            info.video_mode.as_str(),
            info.build_date_str()
        );
    } else {
        println!("ROMVER: <not found>");
    }
    let mv = report.bus.cdvd.nvm.mechacon_version;
    let mec_src = if report.bus.cdvd.nvm.loaded_from_mec_file {
        "file"
    } else {
        "synthesized"
    };
    let nvm_src = if report.bus.cdvd.nvm.loaded_from_nvm_file {
        "file"
    } else {
        "synthesized"
    };
    let rom1_desc = report
        .bus
        .rom1
        .as_ref()
        .map_or_else(|| "absent (0xFF)".to_owned(), |b| format!("{} B", b.len()));
    let rom2_desc = report
        .bus
        .rom2
        .as_ref()
        .map_or_else(|| "absent (0xFF)".to_owned(), |b| format!("{} B", b.len()));
    let erom_desc = report
        .bus
        .erom
        .as_ref()
        .map_or_else(|| "absent (0xFF)".to_owned(), |b| format!("{} B", b.len()));
    println!(
        "Companions: MEC=[{:02X},{:02X},{:02X},{:02X}] ({mec_src}) | NVM=({nvm_src}) | ROM1={rom1_desc} | ROM2={rom2_desc} | EROM={erom_desc}",
        mv[0], mv[1], mv[2], mv[3]
    );
    if let Some(ref ds) = disc_summary {
        println!("Disc: {ds}");
    }
    if let Some(ref cfg_line) = resolved_game_cfg_line {
        println!("{cfg_line}");
    }
    if let Some(ref fb) = report.bus.fast_boot {
        println!(
            "Fast-Boot: ENABLED (target={}, romver={}, triggered={}, _args={}, slot={}, main={})",
            fb.target_path,
            fb.bios_romver,
            fb.triggered,
            fb.patched_args_addr
                .map_or_else(|| "<unpatched>".to_owned(), |a| format!("0x{a:08X}")),
            fb.patched_slot_addr
                .map_or_else(|| "<unpatched>".to_owned(), |a| format!("0x{a:08X}")),
            fb.patched_main_pc
                .map_or_else(|| "<unpatched>".to_owned(), |a| format!("0x{a:08X}")),
        );
    }
    println!(
        "Stopped on: {} at PC = 0x{:08X}",
        report.stop_cpu, report.stop_pc
    );
    println!("Stop reason: {}", report.stop_reason);
    println!(
        "Progress: ee_cycles = {}, iop_cycles = {} (current EE PC = 0x{:08X}, COP0.Count = {}, IOP PC = 0x{:08X})",
        report.ee_cycles, report.iop_cycles, report.ee_pc, report.ee_cop0_count, report.iop_pc
    );
    if let Some(st) = report.jit_stats {
        println!(
            "JIT: mode={} | compiled={} | dispatches={} | links={}/{} | smc_inv={} | icache_inv={} | tlb_inv={} | idle_skip={} | fastmem_active={} | divergent_tlb_pages={}",
            mode.label(),
            st.blocks_compiled,
            st.blocks_executed,
            st.links_patched,
            st.links_unlinked,
            st.smc_invalidations,
            st.icache_invalidations,
            st.tlb_invalidations,
            st.idle_skip_cycles,
            report.fastmem_active,
            report.bus.vtlb.fastmem_divergent_pages()
        );
        if report.bus.vtlb.fastmem_divergent_pages() > 0 {
            let ranges = report.bus.vtlb.divergent_fastmem_ranges(8);
            print!("JIT divergent TLB ranges:");
            for (s, e) in ranges {
                print!(" [0x{s:08X}..0x{e:08X})");
            }
            println!();
        }
    }
    if let Some(ist) = report.iop_jit_stats {
        println!(
            "IOP-JIT: compiled={} | dispatches={} | links={}/{} | smc_inv={} | resets={}",
            ist.blocks_compiled,
            ist.blocks_executed,
            ist.links_patched,
            ist.links_unlinked,
            ist.smc_invalidations,
            ist.cache_resets
        );
    }
    if let Some(vst) = report.vu_jit_stats {
        println!(
            "VU-JIT: vu0_progs={} vu1_progs={} | hash_hits={} recompiles={} | vu0_jit_cyc={} vu0_interp_cyc={} | vu1_jit_cyc={} vu1_interp_cyc={} | vu0_flags={}/{} vu1_flags={}/{}",
            vst.vu0_programs_compiled,
            vst.vu1_programs_compiled,
            vst.epoch_hash_hits,
            vst.epoch_recompiles,
            vst.vu0_jit_cycles,
            vst.vu0_interp_cycles,
            vst.vu1_jit_cycles,
            vst.vu1_interp_cycles,
            vst.vu0_flags_elided,
            vst.vu0_flags_kept,
            vst.vu1_flags_elided,
            vst.vu1_flags_kept
        );
    }
    if let Some(ref mst) = report.mtvu_stats {
        println!("{}", format_mtvu_stats_lines(mst));
    }
    if let Some(ref gst) = report.mtgs_stats {
        println!("{}", format_mtgs_stats_line(gst));
    }
    if let Some(ref ss) = report.steady_state {
        let mcps = mcycles_per_sec(ss.ee_cycles, ss.wall_secs);
        let rt_ratio = mcps / EE_CLOCK_MHZ;
        let mtvu_wait_ms = (ss.mtvu_wait_ns as f64) / 1_000_000.0;
        let mtgs_wait_ms = (ss.mtgs_wait_ns as f64) / 1_000_000.0;
        let frames = ss.end_vblank.saturating_sub(ss.start_vblank).max(1);
        let fb = ss.exact_feedback_reasons;
        let rb = ss.cpu_rb_reasons;
        println!(
            "Steady-State (pcrtc_vblank {} -> {}, {} frames): delta_ee={} | delta_iop={} | wall={:.3} s | speed={:.2} EE Mcycles/s ({:.2}x RT) | gs_writes={} | jit_new=(ee={}, iop={})",
            ss.start_vblank,
            ss.end_vblank,
            frames,
            ss.ee_cycles,
            ss.iop_cycles,
            ss.wall_secs,
            mcps,
            rt_ratio,
            ss.gs_writes,
            ss.ee_blocks_compiled,
            ss.iop_blocks_compiled
        );
        println!(
            "Steady-State Sync/GPU: mtvu_wait={mtvu_wait_ms:.3} ms ({} syncs) | mtgs_wait={mtgs_wait_ms:.3} ms ({} syncs) | dual_src={} one_one={} | exact_feedback={} ({:.2}/frame) [blend_eq={}, c_gt80={}, c_ad={}, pabe={}, date={}, colclamp0={}, dthe16={}, fbmsk={}, afail_rgb={}] | shuffles={} | cpu_rb={} [tex_rt={}, clut={}, trx0={}, trx12={}, fmt_sw={}, pcrtc={}, surf={}] | new_pipelines={}",
            ss.mtvu_syncs,
            ss.mtgs_syncs,
            ss.dual_src_draws,
            ss.one_one_draws,
            ss.exact_feedback_draws,
            (ss.exact_feedback_draws as f64) / (frames as f64),
            fb.blend_eq,
            fb.c_gt_80,
            fb.c_ad,
            fb.pabe,
            fb.date,
            fb.colclamp0,
            fb.dthe_16bit,
            fb.bitwise_fbmsk,
            fb.afail_rgb_only,
            ss.shuffles,
            ss.cpu_rb,
            rb.tex_in_rt,
            rb.clut_from_rt,
            rb.trxdir_0,
            rb.trxdir_1_2,
            rb.format_switch,
            rb.pcrtc_fallback,
            rb.surface_readout,
            ss.pipelines_compiled
        );
        if ss.mtvu_total_ee_cycles > 0 || ss.mtvu_d2_fence_entries > 0 {
            let frac_pct = if ss.mtvu_total_ee_cycles > 0 {
                (ss.mtvu_d2_fenced_cycles as f64) * 100.0 / (ss.mtvu_total_ee_cycles as f64)
            } else {
                0.0
            };
            let enter_ms = (ss.mtvu_d2_fence_enter_ns as f64) / 1_000_000.0;
            let exit_ms = (ss.mtvu_d2_fence_exit_ns as f64) / 1_000_000.0;
            println!(
                "Steady-State MTVU-Fence: entries={} exits={} fenced_cyc={} / {} ({frac_pct:.3}%) | enter={enter_ms:.3} ms | exit={exit_ms:.3} ms | syncs={} (skipped_idle={})",
                ss.mtvu_d2_fence_entries,
                ss.mtvu_d2_fence_exits,
                ss.mtvu_d2_fenced_cycles,
                ss.mtvu_total_ee_cycles,
                ss.mtvu_syncs,
                ss.mtvu_syncs_skipped,
            );
        }
    }
    if let Some(rec_path) = record_gs {
        if let Some(rst) = report.gs_record_stats {
            println!(
                "Recorded GS dump {}: start_vb={} (req={}), frames_done={}, raw_bytes={}, transfers={} ({} QWC), vsyncs={}, readfifo2={} ({} QWC), regs={}, truncated={}",
                rec_path.display(),
                rst.actual_start_vblank,
                rst.requested_start_vblank,
                rst.completed_frame_limit,
                rst.bytes_written,
                rst.transfer_opcodes,
                rst.qwcs_recorded,
                rst.vsync_opcodes,
                rst.read_fifo2_opcodes,
                rst.read_fifo2_qwcs,
                rst.registers_opcodes,
                rst.truncated_by_limit
            );
        } else {
            println!(
                "Recorded GS dump {}: NOT ATTACHED (reached vblank={}, requested start_vb={})",
                rec_path.display(),
                report.bus.gs.vblank_count,
                record_gs_start_vblank,
            );
        }
    }
    if let (Some(script_path), Some(script)) = (pad_script_path, loaded_pad_script.as_ref()) {
        let script_name = script_path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("<pad-script>");
        println!("Pad-Script {script_name}: events={}", script.len());
    }
    if let (Some(log_path), Some(fhs)) = (frame_hash_log, report.frame_hash_summary) {
        println!(
            "Frame-Hash-Log {}: total_vblanks={}, active_vblanks={}, unique_hashes={}, hash_transitions={}, first_active_vblank={:?}",
            log_path.display(),
            fhs.total_vblanks,
            fhs.active_vblanks,
            fhs.unique_hashes,
            fhs.hash_transitions,
            fhs.first_active_vblank,
        );
    }
    println!(
        "SIF: mscom=0x{:08X} smcom=0x{:08X} msflg=0x{:08X} smflg=0x{:08X} ctrl=0x{:08X} sif0={}w sif1={}w",
        report.bus.sif.mscom,
        report.bus.sif.smcom,
        report.bus.sif.msflg,
        report.bus.sif.smflg,
        report.bus.sif.ctrl,
        report.bus.sif.sif0_len(),
        report.bus.sif.sif1_len()
    );
    if dump_hw_state {
        print_hw_state_dump(&report.bus);
    }
    if let (Some(sif_log_path), Some(sif_trace)) = (trace_sif, report.bus.sif_trace.as_deref()) {
        if let Some(parent) = sif_log_path.parent() {
            if !parent.as_os_str().is_empty() {
                if let Err(err) = fs::create_dir_all(parent) {
                    eprintln!(
                        "ERROR: failed to create directory {}: {err}",
                        parent.display()
                    );
                    return ExitCode::FAILURE;
                }
            }
        }
        let sif_file = match fs::File::create(sif_log_path) {
            Ok(f) => f,
            Err(err) => {
                eprintln!(
                    "ERROR: failed to create SIF trace log {}: {err}",
                    sif_log_path.display()
                );
                return ExitCode::FAILURE;
            }
        };
        let mut writer = std::io::BufWriter::new(sif_file);
        match sif_trace.write_report(
            &mut writer,
            report.bus.sif.sif1_len(),
            report.bus.iop_sif1_addr_diag.as_ref(),
            report.bus.pending_sif1_tag_error.as_ref(),
        ) {
            Ok(sum) => {
                let log_name = sif_log_path
                    .file_name()
                    .and_then(|n| n.to_str())
                    .unwrap_or("<sif-trace>");
                let c = sum.conservation;
                let addr_diag_cnt = report.bus.iop_sif1_addr_diag.map_or(0, |d| d.count);
                println!(
                    "SIF-Trace {log_name}: total_events={}, tail_retained={}, tail_dropped={}, first_anomaly_seq={:?}, first_anomaly_cycle={:?}, violations={}, addr_diag_count={} (ee_qwc={}*4={}, iop_tag={}, iop_data={}, iop_pad={}, fifo={}, dropped_qwc={})",
                    sum.total_events,
                    sum.tail_retained,
                    sum.tail_dropped,
                    sum.first_anomaly_seq,
                    sum.first_anomaly_cycle,
                    sum.violations,
                    addr_diag_cnt,
                    c.ee_d6_qwc_sent + c.ee_d6_tte_qwc_sent,
                    c.ee_words_sent(),
                    c.iop_tag_words_popped,
                    c.iop_data_words_consumed,
                    c.iop_pad_words_consumed,
                    c.sif1_fifo_in_flight,
                    c.ee_d6_dropped_qwc,
                );
            }
            Err(err) => {
                eprintln!(
                    "ERROR: failed to write SIF trace log {}: {err}",
                    sif_log_path.display()
                );
                return ExitCode::FAILURE;
            }
        }
    }
    let gif_tte_total = report.bus.dmac.gif_tte_tags_total();
    if gif_tte_total > 0 {
        let recorded = report.bus.dmac.gif_tte_tags();
        println!(
            "DMAC D2 (GIF) TTE=1 tags observed: total={} (showing {}, H-DMAC-GIF-TTE-01 ignored upper64):",
            gif_tte_total,
            recorded.len()
        );
        for (idx, tag) in recorded.iter().enumerate() {
            println!(
                "  [D2_TTE #{idx}] tadr=0x{:08X} id={} qwc={} upper64=0x{:016X}",
                tag.tadr, tag.tag_id, tag.qwc, tag.upper64
            );
        }
    }
    if report.stop_cpu == "EE" || report.stop_cpu == "EE/IOP" {
        println!("EE Disassembly around 0x{:08X}:", report.stop_pc);
        print_disasm_window(&report.bus, false, report.stop_pc);
    }
    if report.stop_cpu == "IOP" || report.stop_cpu == "EE/IOP" {
        let pc_to_show = if report.stop_cpu == "IOP" {
            report.stop_pc
        } else {
            report.iop_pc
        };
        println!("IOP Disassembly around 0x{:08X}:", pc_to_show);
        print_disasm_window(&report.bus, true, pc_to_show);
    }
    let pmode = report.bus.gs.pmode;
    let en1 = (pmode & 1) != 0;
    let en2 = (pmode & 2) != 0;
    if let Some(ref frame) = report.final_pcrtc_frame {
        let non_black = frame
            .rgb
            .as_chunks::<3>()
            .0
            .iter()
            .filter(|px| px[0] != 0 || px[1] != 0 || px[2] != 0)
            .count();
        println!(
            "PCRTC: ACTIVE (EN1={}, EN2={}, {}x{}, non_black_px={}, pcrtc_vblanks={}, gs_writes={}, wall={:.3} s)",
            en1,
            en2,
            frame.width,
            frame.height,
            non_black,
            report.pcrtc_active_vblanks,
            report.bus.gs.internal_write_count,
            main_elapsed_s
        );
        if let Some(out_path) = dump_frame {
            match write_rgb_png(out_path, frame.width, frame.height, &frame.rgb) {
                Ok(()) => println!("Dumped PCRTC frame to {}", out_path.display()),
                Err(err) => {
                    eprintln!("ERROR: {err}");
                    return ExitCode::FAILURE;
                }
            }
        }
        if report.guest_boot_detected {
            if let Ok((exp_w, exp_h, exp_rgb)) = disc_synth::expected_synthetic_test_elf_rgb() {
                let is_synth = disc_meta
                    .as_ref()
                    .and_then(|m| m.volume.as_ref())
                    .is_some_and(|v| v.volume_id == disc_synth::SYNTHETIC_VOLUME_ID);
                if is_synth {
                    if frame.width == exp_w && frame.height == exp_h {
                        let diff_px = frame
                            .rgb
                            .as_chunks::<3>()
                            .0
                            .iter()
                            .zip(exp_rgb.as_chunks::<3>().0.iter())
                            .filter(|(a, b)| a != b)
                            .count();
                        println!(
                            "Guest PCRTC vs 04_sprite_flat.gsp: {} ({}x{}, diff_px={diff_px}, guest_vblanks={})",
                            if diff_px == 0 { "BIT-EXACT" } else { "MISMATCH" },
                            frame.width,
                            frame.height,
                            report.guest_vblanks
                        );
                    } else {
                        println!(
                            "Guest PCRTC vs 04_sprite_flat.gsp: DIMENSION MISMATCH ({}x{} vs {}x{})",
                            frame.width, frame.height, exp_w, exp_h
                        );
                    }
                }
            }
        }
    } else {
        println!(
            "PCRTC: inactive (EN1={}, EN2={}, pcrtc_vblanks={}, gs_writes={}, wall={:.3} s)",
            en1,
            en2,
            report.pcrtc_active_vblanks,
            report.bus.gs.internal_write_count,
            main_elapsed_s
        );
        if let Some(out_path) = dump_frame {
            println!(
                "Skipped --dump-frame {}: PCRTC display circuits not enabled yet",
                out_path.display()
            );
        }
    }

    if let Some(trace) = report.bus.cdvd.trace_log() {
        println!(
            "CDVD + IOP DMA Ch 3 Trace ({} tail events, dropped={}):",
            trace.events().len(),
            trace.dropped()
        );
        for ev in trace.events() {
            println!("  {ev}");
        }
    }

    if !report.bus.stdout_buffer.is_empty() {
        let out = String::from_utf8_lossy(&report.bus.stdout_buffer);
        println!(
            "Console output ({} bytes):\n{}",
            report.bus.stdout_buffer.len(),
            out
        );
    }

    if let Some((diff_tag, sync_rep, sync_s)) = diff_sync_report {
        let is_vulkan_diff = report.mtgs_stats.is_some_and(|s| s.backend_kind_is_vulkan);
        let exact_blend = matches!(
            mode,
            EeExecMode::DiffMtgs {
                vulkan_exact_blend: true,
                ..
            }
        );
        let mut diffs = Vec::new();
        if sync_rep.pcrtc_active_vblanks != report.pcrtc_active_vblanks {
            diffs.push(format!(
                "pcrtc_vblanks: sync={} vs async={}",
                sync_rep.pcrtc_active_vblanks, report.pcrtc_active_vblanks
            ));
        }
        if sync_rep.bus.gs.internal_write_count != report.bus.gs.internal_write_count {
            diffs.push(format!(
                "gs_writes: sync={} vs async={}",
                sync_rep.bus.gs.internal_write_count, report.bus.gs.internal_write_count
            ));
        }
        let mut vk_metric_line: Option<String> = None;
        let mut vk_parity_label: Option<&'static str> = None;
        match (&sync_rep.final_pcrtc_frame, &report.final_pcrtc_frame) {
            (Some(sf), Some(mf)) => {
                if sf.width != mf.width || sf.height != mf.height {
                    diffs.push(format!(
                        "frame_dims: sync={}x{} vs async={}x{}",
                        sf.width, sf.height, mf.width, mf.height
                    ));
                } else {
                    let s_px = sf.rgb.as_chunks::<3>().0;
                    let m_px = mf.rgb.as_chunks::<3>().0;
                    let total_px = s_px.len();
                    let mut exact_px = 0usize;
                    let mut pm1_px = 0usize;
                    let mut gt1_px = 0usize;
                    let mut max_ch_delta = 0u32;
                    let mut sum_abs = 0u64;
                    let mut sum_sq = 0u64;
                    for (a, b) in s_px.iter().zip(m_px.iter()) {
                        let dr = a[0].abs_diff(b[0]) as u32;
                        let dg = a[1].abs_diff(b[1]) as u32;
                        let db = a[2].abs_diff(b[2]) as u32;
                        let dmax = dr.max(dg).max(db);
                        if dmax == 0 {
                            exact_px += 1;
                        } else if dmax == 1 {
                            pm1_px += 1;
                        } else {
                            gt1_px += 1;
                        }
                        max_ch_delta = max_ch_delta.max(dmax);
                        sum_abs += u64::from(dr + dg + db);
                        sum_sq += u64::from(dr * dr + dg * dg + db * db);
                    }
                    let total_ch = (total_px as f64 * 3.0).max(1.0);
                    let exact_pct = if total_px > 0 {
                        (exact_px as f64) * 100.0 / (total_px as f64)
                    } else {
                        100.0
                    };
                    let mae = (sum_abs as f64) / total_ch;
                    let rmse = ((sum_sq as f64) / total_ch).sqrt();
                    if is_vulkan_diff {
                        vk_metric_line = Some(format!(
                            "PCRTC metrics ({}): exact={}/{} ({:.2}%) | pm1={} | gt1={} | max_channel_delta={} | MAE={:.6} | RMSE={:.6}",
                            if exact_blend { "ExactFeedback" } else { "DualSrcFast" },
                            exact_px,
                            total_px,
                            exact_pct,
                            pm1_px,
                            gt1_px,
                            max_ch_delta,
                            mae,
                            rmse
                        ));
                        // Hardware GPU rasterization on 3D scenes has documented sub-0.05% tie
                        // differences (`LINE_LIST` diamond-exit ties, `f32` Gouraud/depth ties,
                        // `G-038`/`G-040`). Fail if exact parity drops below 99.90% or MAE > 0.05.
                        if exact_pct < 99.90 || mae > 0.05 {
                            diffs.push(format!(
                                "frame_rgb: exact={exact_pct:.2}%, pm1={pm1_px}, gt1={gt1_px}, max_channel_delta={max_ch_delta}, MAE={mae:.6}, RMSE={rmse:.6}"
                            ));
                        } else if pm1_px == 0 && gt1_px == 0 {
                            vk_parity_label = Some("EXACT");
                        } else if gt1_px == 0 {
                            vk_parity_label = Some("PASS (±1 LSB)");
                        } else {
                            vk_parity_label = Some("PASS (HW-GS >=99.9% exact)");
                        }
                    } else if pm1_px > 0 || gt1_px > 0 {
                        diffs.push(format!("frame_rgb: {} differing pixels", pm1_px + gt1_px));
                    }
                }
            }
            (None, None) => {}
            (s, m) => diffs.push(format!(
                "pcrtc_active: sync={} vs async={}",
                s.is_some(),
                m.is_some()
            )),
        }
        let speedup = if main_elapsed_s > 0.0 {
            sync_s / main_elapsed_s
        } else {
            0.0
        };
        let parity_lbl = if !diffs.is_empty() {
            "MISMATCH"
        } else {
            vk_parity_label.unwrap_or("EXACT")
        };
        println!(
            "{diff_tag} BIOS: sync={sync_s:.3} s vs async={main_elapsed_s:.3} s (speedup={speedup:.2}x) | parity={parity_lbl}"
        );
        if let Some(ref line) = vk_metric_line {
            println!("  {line}");
        }
        if !diffs.is_empty() {
            eprintln!("{diff_tag} BIOS MISMATCH:\n  {}", diffs.join("\n  "));
            return ExitCode::FAILURE;
        }
    }

    if matches!(
        report.stop_reason,
        RunStopReason::FastBootError(_) | RunStopReason::InvalidIopSif1Tag(_)
    ) {
        return ExitCode::FAILURE;
    }

    ExitCode::SUCCESS
}

/// Self-contained synthetic heavy EE + VU1 concurrency benchmark (`--bench-mtvu`) measuring true
/// Thread-1 (`EeJit`) / Thread-2 (`MTVU` `VuJit`) overlap speedup and verifying 100% bit-exact GS
/// VRAM + EE RAM + VU1 output parity.
struct MtvuBenchRunResult {
    wall_secs: f64,
    ee_cycles: u64,
    ee_checksum: u32,
    gs_writes: u64,
    vram_pixels: Vec<u32>,
    vu1_out_qwc: [u32; 4],
    mtvu_stats: Option<MtvuStats>,
}

fn build_synthetic_mtvu_bench_elf(
    frames: u32,
    draws_per_frame: u32,
    ee_iters_per_draw: u32,
    vu1_iters_per_draw: u16,
) -> (Vec<u8>, Vec<(u32, Vec<u32>)>) {
    const VU_UPPER_NOP: u32 = 0x0000_02FF;
    const VU_UPPER_NOP_E: u32 = 0x4000_02FF;
    const VU_LOWER_NOP: u32 = 0x8000_033C;

    let vu_iaddiu = |it: u32, is: u32, imm15: u16| -> u32 {
        (0x08 << 25)
            | ((u32::from(imm15 >> 11) & 0xF) << 21)
            | ((it & 0xF) << 16)
            | ((is & 0xF) << 11)
            | (u32::from(imm15) & 0x7FF)
    };
    let vu_isubiu = |it: u32, is: u32, imm15: u16| -> u32 {
        (0x09 << 25)
            | ((u32::from(imm15 >> 11) & 0xF) << 21)
            | ((it & 0xF) << 16)
            | ((is & 0xF) << 11)
            | (u32::from(imm15) & 0x7FF)
    };
    let vu_ibne = |it: u32, is: u32, rel_off: i16| -> u32 {
        (0x29 << 25) | ((it & 0xF) << 16) | ((is & 0xF) << 11) | ((rel_off as u32) & 0x7FF)
    };
    let vu_xgkick = |is: u32| -> u32 { 0x8000_06FC | ((is & 0xF) << 11) };
    let vu_lq = |ft: u32, imm11: i16, is: u32| -> u32 {
        (0xF << 21) | ((ft & 0x1F) << 16) | ((is & 0xF) << 11) | ((imm11 as u32) & 0x7FF)
    };
    let vu_sq = |fs: u32, imm11: i16, it: u32| -> u32 {
        (0x01 << 25)
            | (0xF << 21)
            | ((it & 0xF) << 16)
            | ((fs & 0x1F) << 11)
            | ((imm11 as u32) & 0x7FF)
    };
    let vu_add = |fd: u32, fs: u32, ft: u32| -> u32 {
        (0xF << 21) | ((ft & 0x1F) << 16) | ((fs & 0x1F) << 11) | ((fd & 0x1F) << 6) | 0x28
    };
    let vu_mul = |fd: u32, fs: u32, ft: u32| -> u32 {
        (0xF << 21) | ((ft & 0x1F) << 16) | ((fs & 0x1F) << 11) | ((fd & 0x1F) << 6) | 0x2A
    };

    let push_qwc = |dst: &mut Vec<u32>, lo: u64, hi: u64| {
        dst.push(lo as u32);
        dst.push((lo >> 32) as u32);
        dst.push(hi as u32);
        dst.push((hi >> 32) as u32);
    };
    let make_ad_tag = |nloop: u16| -> (u64, u64) {
        (
            u64::from(nloop & 0x7FFF) | (1u64 << 15) | (1u64 << 60),
            0xEu64,
        )
    };

    // 1. Build INIT D1 packet at 0x0012_0000:
    //    - MPG uploading a 13-LIW VU1 microprogram at Micro PC 0:
    //      PC 0..4: load vf01..vf05 from VU1 Data QWC 0..4
    //      PC 5:    IADDIU vi01, vi00, vu1_iters_per_draw
    //      PC 6:    IADDIU vi02, vi00, 8 (XGKICK packet base)
    //      PC 7:    MUL vf06, vf01, vf05 | ISUBIU vi01, vi01, 1
    //      PC 8:    ADD vf06, vf06, vf02 | NOP
    //      PC 9:    MUL vf07, vf03, vf06 | IBNE vi01, vi00, -3   (target = (9+1)-3 = 7)
    //      PC 10:   ADD vf05, vf07, vf04 | NOP (branch delay slot)
    //      PC 11:   NOP (E-bit)          | SQ vf05, 5(vi00)
    //      PC 12:   NOP                  | XGKICK vi02 (E-bit delay slot)
    let mut init_words = Vec::new();
    init_words.push((0x4A << 24) | (13 << 16)); // MPG num=13, addr=0
    let vu_prog: [(u32, u32); 13] = [
        (vu_lq(1, 0, 0), VU_UPPER_NOP),
        (vu_lq(2, 1, 0), VU_UPPER_NOP),
        (vu_lq(3, 2, 0), VU_UPPER_NOP),
        (vu_lq(4, 3, 0), VU_UPPER_NOP),
        (vu_lq(5, 4, 0), VU_UPPER_NOP),
        (vu_iaddiu(1, 0, vu1_iters_per_draw), VU_UPPER_NOP),
        (vu_iaddiu(2, 0, 8), VU_UPPER_NOP),
        (vu_isubiu(1, 1, 1), vu_mul(6, 1, 5)),
        (VU_LOWER_NOP, vu_add(6, 6, 2)),
        (vu_ibne(1, 0, -3), vu_mul(7, 3, 6)),
        (VU_LOWER_NOP, vu_add(5, 7, 4)),
        (vu_sq(5, 5, 0), VU_UPPER_NOP_E),
        (vu_xgkick(2), VU_UPPER_NOP),
    ];
    for &(lo, hi) in &vu_prog {
        init_words.push(lo);
        init_words.push(hi);
    }
    // UNPACK 4 constant transform vectors into VU1 Data QWC 0..4:
    init_words.push((0x01 << 24) | 0x0101); // STCYCL 1,1
    init_words.push((0x6C << 24) | (4 << 16)); // UNPACK V4-32 num=4, addr=0
    for &v in &[
        [0.5f32, 0.5, 0.5, 0.5],
        [1.0f32, 2.0, 3.0, 4.0],
        [0.75f32, 0.75, 0.75, 0.75],
        [0.25f32, 0.5, 0.75, 1.0],
    ] {
        for lane in v {
            init_words.push(lane.to_bits());
        }
    }
    // DIRECT GS setup (FRAME_1 64x64 PSMCT32, SCISSOR_1 0..63, XYOFFSET_1 0, TEST_1 0):
    while init_words.len() % 4 != 3 {
        init_words.push(0);
    }
    init_words.push((0x50 << 24) | 5); // DIRECT 5 QWCs
    let (tlo, thi) = make_ad_tag(4);
    push_qwc(&mut init_words, tlo, thi);
    push_qwc(
        &mut init_words,
        1u64 << 16,
        u64::from(ps2_gs::gs_reg::FRAME_1),
    );
    push_qwc(
        &mut init_words,
        (63u64 << 16) | (63u64 << 48),
        u64::from(ps2_gs::gs_reg::SCISSOR_1),
    );
    push_qwc(&mut init_words, 0, u64::from(ps2_gs::gs_reg::XYOFFSET_1));
    push_qwc(&mut init_words, 0, u64::from(ps2_gs::gs_reg::TEST_1));
    assert!(init_words.len().is_multiple_of(4));
    let init_qwc = (init_words.len() / 4) as u32;

    // 2. Build `draws_per_frame` per-draw D1 packets at 0x0013_0000 (stride 128 bytes = 8 QWCs each):
    const INIT_PKT_ADDR: u32 = 0x0012_0000;
    const DRAW_PKT_BASE: u32 = 0x0013_0000;
    const DRAW_PKT_QWC: u32 = 8;
    let mut draw_words = Vec::with_capacity((draws_per_frame as usize) * 32);
    for d in 0..draws_per_frame {
        let start_len = draw_words.len();
        draw_words.push(0x11 << 24); // FLUSH (authentic PS2 sync before overwriting VU1 data)
        draw_words.push((0x01 << 24) | 0x0101); // STCYCL 1,1
        draw_words.push((0x6C << 24) | (1 << 16) | 4); // UNPACK V4-32 num=1, addr=4
        let seed = (d + 1) as f32;
        draw_words.push((seed * 0.125).to_bits());
        draw_words.push((seed * 0.25).to_bits());
        draw_words.push((seed * 0.5).to_bits());
        draw_words.push(1.0f32.to_bits());
        draw_words.push((0x6C << 24) | (5 << 16) | 8); // UNPACK V4-32 num=5, addr=8
        let (glo, ghi) = make_ad_tag(4);
        push_qwc(&mut draw_words, glo, ghi);
        push_qwc(&mut draw_words, 6, u64::from(ps2_gs::gs_reg::PRIM)); // SPRITE
        let r = u64::from((d * 17 + 31) & 0xFF);
        let g = u64::from((d * 37 + 71) & 0xFF);
        let b = u64::from((d * 53 + 113) & 0xFF);
        push_qwc(
            &mut draw_words,
            r | (g << 8) | (b << 16) | (0xFFu64 << 24),
            u64::from(ps2_gs::gs_reg::RGBAQ),
        );
        let gx = (d % 8) * 8;
        let gy = ((d / 8) % 8) * 8;
        let xyz0 = (u64::from(gx) << 4) | ((u64::from(gy) << 4) << 16);
        let xyz1 = (u64::from(gx + 8) << 4) | ((u64::from(gy + 8) << 4) << 16);
        push_qwc(&mut draw_words, xyz0, u64::from(ps2_gs::gs_reg::XYZ2));
        push_qwc(&mut draw_words, xyz1, u64::from(ps2_gs::gs_reg::XYZ2));
        draw_words.push(0x14 << 24); // MSCAL 0
        while draw_words.len() - start_len < (DRAW_PKT_QWC as usize) * 4 {
            draw_words.push(0); // NOP pad to exact 8 QWCs
        }
        assert_eq!(draw_words.len() - start_len, (DRAW_PKT_QWC as usize) * 4);
    }

    // 3. Build EE MIPS R5900 ELF at 0x0010_0000:
    //    $s0 (16) = 0x1000_0000 (DMAC/IO base)
    //    $s1 (17) = frame counter (`frames` down to 0)
    //    $s2 (18) = draw counter (`draws_per_frame` down to 0)
    //    $s3 (19) = current draw packet pointer
    //    $s4 (20) = EE physics checksum accumulator
    //    $s5 (21) = 0x0018_0000 (EE scratch output RAM address)
    //    $t0 (8)..$t4 (12) = temporaries
    let lui = |rt: u32, imm: u16| (0x0F << 26) | (rt << 16) | u32::from(imm);
    let ori = |rt: u32, rs: u32, imm: u16| (0x0D << 26) | (rs << 21) | (rt << 16) | u32::from(imm);
    let addiu = |rt: u32, rs: u32, imm: i16| {
        (0x09 << 26) | (rs << 21) | (rt << 16) | (u32::from(imm as u16))
    };
    let lw = |rt: u32, off: i16, rs: u32| {
        (0x23 << 26) | (rs << 21) | (rt << 16) | (u32::from(off as u16))
    };
    let sw = |rt: u32, off: i16, rs: u32| {
        (0x2B << 26) | (rs << 21) | (rt << 16) | (u32::from(off as u16))
    };
    let andi = |rt: u32, rs: u32, imm: u16| (0x0C << 26) | (rs << 21) | (rt << 16) | u32::from(imm);
    let bne = |rs: u32, rt: u32, off: i16| {
        (0x05 << 26) | (rs << 21) | (rt << 16) | (u32::from(off as u16))
    };
    let addu = |rd: u32, rs: u32, rt: u32| (rs << 21) | (rt << 16) | (rd << 11) | 0x21;
    let xor = |rd: u32, rs: u32, rt: u32| (rs << 21) | (rt << 16) | (rd << 11) | 0x26;
    let sll = |rd: u32, rt: u32, sa: u32| (rt << 16) | (rd << 11) | ((sa & 0x1F) << 6);
    let srl = |rd: u32, rt: u32, sa: u32| (rt << 16) | (rd << 11) | ((sa & 0x1F) << 6) | 0x02;
    let cfc2 = |rt: u32, rd: u32| (0x12 << 26) | (0x02 << 21) | (rt << 16) | (rd << 11);

    // Base registers + enable DMAC + kick INIT D1 packet:
    let mut code: Vec<u32> = vec![
        lui(16, 0x1000),     // $s0 = 0x1000_0000
        lui(21, 0x0018),     // $s5 = 0x0018_0000
        ori(20, 0, 0x1357),  // $s4 = initial checksum seed
        ori(8, 0, 1),        // $t0 = 1
        lui(9, 0x1000),      // $t1 = 0x1000_E000 (D_CTRL)
        ori(9, 9, 0xE000),   //
        sw(8, 0, 9),         // D_CTRL.DMAE = 1
        ori(16, 16, 0x9000), // $s0 = 0x1000_9000 (D1 base)
        lui(8, (INIT_PKT_ADDR >> 16) as u16),
        sw(8, 0x10, 16), // D1_MADR
        ori(8, 0, init_qwc as u16),
        sw(8, 0x20, 16),   // D1_QWC
        ori(8, 0, 0x0101), // DIR=1 | STR=1
        sw(8, 0x00, 16),   // D1_CHCR
    ];
    // Wait for INIT D1 completion
    let wait_init = code.len();
    code.push(lw(8, 0x00, 16));
    code.push(andi(8, 8, 0x0100));
    code.push(bne(8, 0, (wait_init as i32 - code.len() as i32 - 1) as i16));
    code.push(0); // delay slot nop

    // Outer frame loop: $s1 = frames
    code.push(ori(17, 0, frames as u16));
    let frame_loop = code.len();
    code.push(ori(18, 0, draws_per_frame as u16)); // $s2 = draws_per_frame
    code.push(lui(19, (DRAW_PKT_BASE >> 16) as u16)); // $s3 = DRAW_PKT_BASE

    let draw_loop = code.len();
    // Wait until previous D1 finished streaming to VIF1/MtvuCmdRing
    let wait_d1 = code.len();
    code.push(lw(8, 0x00, 16));
    code.push(andi(8, 8, 0x0100));
    code.push(bne(8, 0, (wait_d1 as i32 - code.len() as i32 - 1) as i16));
    code.push(0);
    // Kick draw packet: D1_MADR = $s3, D1_QWC = 8, D1_CHCR = 0x0101
    code.push(sw(19, 0x10, 16));
    code.push(ori(8, 0, DRAW_PKT_QWC as u16));
    code.push(sw(8, 0x20, 16));
    code.push(ori(8, 0, 0x0101));
    code.push(sw(8, 0x00, 16));

    // EE Thread-1 gameplay/physics loop (`ee_iters_per_draw` iterations * 6 cycles/iter):
    code.push(ori(10, 0, ee_iters_per_draw as u16)); // $t2 = ee_iters_per_draw
    let ee_work_loop = code.len();
    code.push(sll(11, 20, 3)); // $t3 = $s4 << 3
    code.push(srl(12, 20, 5)); // $t4 = $s4 >> 5
    code.push(xor(20, 20, 11)); // $s4 ^= $t3
    code.push(addu(20, 20, 12)); // $s4 += $t4
    code.push(addiu(10, 10, -1)); // $t2 -= 1
    code.push(bne(
        10,
        0,
        (ee_work_loop as i32 - code.len() as i32 - 1) as i16,
    ));
    code.push(addu(20, 20, 18)); // delay slot: mix draw idx into checksum

    // Advance draw pointer & loop
    code.push(addiu(19, 19, (DRAW_PKT_QWC * 16) as i16));
    code.push(addiu(18, 18, -1));
    code.push(bne(
        18,
        0,
        (draw_loop as i32 - code.len() as i32 - 1) as i16,
    ));
    code.push(0);

    // End-of-frame sync (ONE `CFC2 $t0, $29` VPU-STAT poll per frame, matching real PS2 games)
    let wait_vu1 = code.len();
    code.push(cfc2(8, 29));
    code.push(andi(8, 8, 0x0100));
    code.push(bne(8, 0, (wait_vu1 as i32 - code.len() as i32 - 1) as i16));
    code.push(0);

    // Advance frame loop
    code.push(addiu(17, 17, -1));
    code.push(bne(
        17,
        0,
        (frame_loop as i32 - code.len() as i32 - 1) as i16,
    ));
    code.push(0);

    // Store final EE checksum at 0x0018_0000 and Exit(0)
    code.push(sw(20, 0, 21));
    code.push(addiu(4, 0, 0)); // $a0 = 0
    code.push(addiu(3, 0, 0x04)); // $v1 = Exit
    code.push(0x0000_000C); // syscall

    // Wrap into minimal ELF32 at 0x0010_0000
    let entry_vaddr = 0x0010_0000u32;
    let mut payload = Vec::with_capacity(code.len() * 4);
    for &w in &code {
        payload.extend_from_slice(&w.to_le_bytes());
    }
    let filesz = payload.len() as u32;
    let memsz = filesz + 64;
    let phoff = 52u32;
    let data_off = 128u32;
    let mut elf = vec![0u8; (data_off + filesz) as usize];
    elf[0..4].copy_from_slice(&[0x7F, b'E', b'L', b'F']);
    elf[4] = 1;
    elf[5] = 1;
    elf[6] = 1;
    elf[16..18].copy_from_slice(&2u16.to_le_bytes());
    elf[18..20].copy_from_slice(&8u16.to_le_bytes());
    elf[20..24].copy_from_slice(&1u32.to_le_bytes());
    elf[24..28].copy_from_slice(&entry_vaddr.to_le_bytes());
    elf[28..32].copy_from_slice(&phoff.to_le_bytes());
    elf[40..42].copy_from_slice(&52u16.to_le_bytes());
    elf[42..44].copy_from_slice(&32u16.to_le_bytes());
    elf[44..46].copy_from_slice(&1u16.to_le_bytes());
    let ph = &mut elf[52..84];
    ph[0..4].copy_from_slice(&1u32.to_le_bytes());
    ph[4..8].copy_from_slice(&data_off.to_le_bytes());
    ph[8..12].copy_from_slice(&entry_vaddr.to_le_bytes());
    ph[12..16].copy_from_slice(&entry_vaddr.to_le_bytes());
    ph[16..20].copy_from_slice(&filesz.to_le_bytes());
    ph[20..24].copy_from_slice(&memsz.to_le_bytes());
    ph[24..28].copy_from_slice(&7u32.to_le_bytes());
    ph[28..32].copy_from_slice(&16u32.to_le_bytes());
    elf[data_off as usize..].copy_from_slice(&payload);

    (
        elf,
        vec![(INIT_PKT_ADDR, init_words), (DRAW_PKT_BASE, draw_words)],
    )
}

fn execute_mtvu_bench_once(
    elf: &[u8],
    ram_blobs: &[(u32, Vec<u32>)],
    fastmem: bool,
    fpu_mode: JitFpuMode,
    use_mtvu: bool,
) -> Result<MtvuBenchRunResult, String> {
    let mut cpu = EeCpuState::new();
    let mut bus = if fastmem {
        Bus::new_with_vmem(VmemConfig {
            enable_os_fastmem: true,
        })
    } else {
        Bus::new()
    };
    let mut hle = EeHleState::new();
    let mut jit = EeJit::new(JitConfig {
        enable_fastmem: fastmem,
        fpu_mode,
        feature_clamp: None,
        enable_idle_skip: true,
    })
    .map_err(|e| e.to_string())?;

    load_elf32(elf, &mut cpu, &mut bus).map_err(|e| format!("ELF load error: {e}"))?;
    for (base, words) in ram_blobs {
        for (i, &w) in words.iter().enumerate() {
            bus.write32(*base + (i as u32) * 4, w);
        }
    }
    if use_mtvu {
        attach_mtvu_worker(&mut bus, true, fpu_mode).map_err(|e| e.to_string())?;
    }

    let t0 = Instant::now();
    let mut ee_cycles = 0u64;
    let max_cycles = 500_000_000u64;
    loop {
        if ee_cycles >= max_cycles {
            return Err("synthetic MTVU benchmark hit max cycle cap".to_owned());
        }
        let (ran, res) = jit.run_batch_hle(&mut cpu, &mut bus, &mut hle, 65_536);
        ee_cycles += u64::from(ran);
        match res {
            HleStepResult::Continue => {}
            HleStepResult::Exited(0) => break,
            other => return Err(format!("unexpected stop in MTVU bench: {other:?}")),
        }
    }
    let mtvu_stats = bus.detach_mtvu();
    let wall_secs = t0.elapsed().as_secs_f64();

    let ee_checksum = bus.read32(0x0018_0000);
    let mut vram_pixels = Vec::with_capacity(64 * 64);
    for y in 0..64u32 {
        for x in 0..64u32 {
            vram_pixels.push(bus.gs.core.vram.read_pixel_raw(
                ps2_gs::PixelFormat::Psmct32,
                0,
                1,
                x,
                y,
            ));
        }
    }
    let vu1_out = bus.read128(0x1100_C050);
    let vu1_out_qwc = *vu1_out.u32_lanes();

    Ok(MtvuBenchRunResult {
        wall_secs,
        ee_cycles,
        ee_checksum,
        gs_writes: bus.gs.internal_write_count,
        vram_pixels,
        vu1_out_qwc,
        mtvu_stats,
    })
}

fn run_mtvu_bench(bench_runs: usize, fastmem: bool, fpu_mode: JitFpuMode) -> ExitCode {
    const FRAMES: u32 = 8;
    const DRAWS_PER_FRAME: u32 = 64;
    const EE_ITERS_PER_DRAW: u32 = 60_000;
    const VU1_ITERS_PER_DRAW: u16 = 1_200;

    let runs = bench_runs.max(1);
    let (elf, blobs) = build_synthetic_mtvu_bench_elf(
        FRAMES,
        DRAWS_PER_FRAME,
        EE_ITERS_PER_DRAW,
        VU1_ITERS_PER_DRAW,
    );

    let mut sync_times = Vec::with_capacity(runs);
    let mut mtvu_times = Vec::with_capacity(runs);
    let mut last_sync: Option<MtvuBenchRunResult> = None;
    let mut last_mtvu: Option<MtvuBenchRunResult> = None;

    for run_idx in 0..runs {
        let sync_res = match execute_mtvu_bench_once(&elf, &blobs, fastmem, fpu_mode, false) {
            Ok(r) => r,
            Err(err) => {
                eprintln!("ERROR (sync run {}): {err}", run_idx + 1);
                return ExitCode::FAILURE;
            }
        };
        let mtvu_res = match execute_mtvu_bench_once(&elf, &blobs, fastmem, fpu_mode, true) {
            Ok(r) => r,
            Err(err) => {
                eprintln!("ERROR (mtvu run {}): {err}", run_idx + 1);
                return ExitCode::FAILURE;
            }
        };
        if sync_res.ee_checksum != mtvu_res.ee_checksum
            || sync_res.gs_writes != mtvu_res.gs_writes
            || sync_res.vram_pixels != mtvu_res.vram_pixels
            || sync_res.vu1_out_qwc != mtvu_res.vu1_out_qwc
        {
            eprintln!(
                "ERROR: MTVU BENCH PARITY MISMATCH on run {}: ee_chk=0x{:08X}/0x{:08X}, gs_writes={}/{}, vram_eq={}, vu1_out={:08X?}/{:08X?}",
                run_idx + 1,
                sync_res.ee_checksum,
                mtvu_res.ee_checksum,
                sync_res.gs_writes,
                mtvu_res.gs_writes,
                sync_res.vram_pixels == mtvu_res.vram_pixels,
                sync_res.vu1_out_qwc,
                mtvu_res.vu1_out_qwc
            );
            return ExitCode::FAILURE;
        }
        sync_times.push(sync_res.wall_secs);
        mtvu_times.push(mtvu_res.wall_secs);
        last_sync = Some(sync_res);
        last_mtvu = Some(mtvu_res);
    }

    let (sync_best, sync_med, sync_worst) = summarize_secs(&sync_times);
    let (mtvu_best, mtvu_med, mtvu_worst) = summarize_secs(&mtvu_times);
    let speedup_med = if mtvu_med > 0.0 {
        sync_med / mtvu_med
    } else {
        0.0
    };
    let speedup_best = if mtvu_best > 0.0 {
        sync_best / mtvu_best
    } else {
        0.0
    };

    println!(
        "=== MTVU CONCURRENCY BENCHMARK (EE+D1+VIF1+VU1-JIT+XGKICK+GS, SIMD={}) ===",
        HostCpuFeatures::detect().tier_label()
    );
    println!(
        "Workload    : {} frames x {} draws ({} total draws) | {} EE iters/draw + {} VU1 matrix iters/draw | fastmem={} fpu={:?} | runs={}",
        FRAMES,
        DRAWS_PER_FRAME,
        FRAMES * DRAWS_PER_FRAME,
        EE_ITERS_PER_DRAW,
        VU1_ITERS_PER_DRAW,
        fastmem,
        fpu_mode,
        runs
    );
    for i in 0..runs {
        println!(
            "  Run {:>2}    : Sync {:>7.2} ms | MTVU {:>7.2} ms | Speedup {:.2}x",
            i + 1,
            sync_times[i] * 1_000.0,
            mtvu_times[i] * 1_000.0,
            sync_times[i] / mtvu_times[i]
        );
    }
    println!(
        "Summary     : Sync median {:.2} ms (best {:.2} ms, worst {:.2} ms) | MTVU median {:.2} ms (best {:.2} ms, worst {:.2} ms)",
        sync_med * 1_000.0,
        sync_best * 1_000.0,
        sync_worst * 1_000.0,
        mtvu_med * 1_000.0,
        mtvu_best * 1_000.0,
        mtvu_worst * 1_000.0
    );
    println!("Speedup     : {speedup_med:.2}x median ({speedup_best:.2}x best)");
    if let (Some(sr), Some(mr)) = (last_sync, last_mtvu) {
        let non_black = mr.vram_pixels.iter().filter(|&&p| p != 0).count();
        println!(
            "Parity      : BIT-EXACT (ee_cycles={}/{}, ee_chk=0x{:08X}, gs_writes={}, vram_64x64_non_black={}/4096, vu1_out={:08X?})",
            sr.ee_cycles,
            mr.ee_cycles,
            mr.ee_checksum,
            mr.gs_writes,
            non_black,
            mr.vu1_out_qwc
        );
        if let Some(ref mst) = mr.mtvu_stats {
            println!("{}", format_mtvu_stats_lines(mst));
        }
    }
    ExitCode::SUCCESS
}

/// Nearest-rank per-frame latency percentiles (ms) matching `docs/PERFORMANCE_TARGETS.md`.
///
/// `p99_ms` is `None` (`n/a`) when `count < 100`, and `p99_9_ms` is `None` (`n/a`) when `count < 1000`.
#[derive(Copy, Clone, Debug, PartialEq)]
struct FramePercentiles {
    count: usize,
    min_ms: f64,
    p50_ms: f64,
    p99_ms: Option<f64>,
    p99_9_ms: Option<f64>,
    max_ms: f64,
}

impl FramePercentiles {
    fn format_line(&self, label: &str) -> String {
        let p99 = match self.p99_ms {
            Some(v) => format!("{v:.3} ms"),
            None => "n/a".to_owned(),
        };
        let p99_9 = match self.p99_9_ms {
            Some(v) => format!("{v:.3} ms"),
            None => "n/a".to_owned(),
        };
        format!(
            "{label}: N={} | P50={:.3} ms | P99={p99} | P99.9={p99_9} (min={:.3}, max={:.3} ms)",
            self.count, self.p50_ms, self.min_ms, self.max_ms
        )
    }
}

fn compute_frame_percentiles_ms(samples_ms: &[f64]) -> Option<FramePercentiles> {
    if samples_ms.is_empty() {
        return None;
    }
    let mut sorted = samples_ms.to_vec();
    sorted.sort_by(|a, b| a.total_cmp(b));
    let n = sorted.len();
    let pick = |p: f64| -> f64 {
        let rank = ((p * (n as f64)).ceil() as usize)
            .saturating_sub(1)
            .min(n - 1);
        sorted[rank]
    };
    Some(FramePercentiles {
        count: n,
        min_ms: sorted[0],
        p50_ms: pick(0.50),
        p99_ms: (n >= 100).then(|| pick(0.99)),
        p99_9_ms: (n >= 1000).then(|| pick(0.999)),
        max_ms: sorted[n - 1],
    })
}

/// Synthetic heavy EE+GS (`DMAC D2` GIF `PATH3`) concurrency benchmark result (`--bench-mtgs`).
struct MtgsBenchRunResult {
    wall_secs: f64,
    frame_times_ms: Vec<f64>,
    ee_cycles: u64,
    ee_checksum: u32,
    gs_writes: u64,
    vram_hash: u64,
    surface_hash: u64,
    non_black_pixels: usize,
    mtgs_stats: Option<MtgsStats>,
}

/// Build a self-contained MIPS R5900 ELF + GIF `PATH3` (`D2`) packet blobs exercising parallel
/// Thread-1 EE scalar work alongside heavy Thread-3 GS fill-rate (`320x240` sprites/triangles).
fn build_synthetic_mtgs_bench_elf(
    frames: u32,
    draws_per_frame: u32,
    ee_iters_per_draw: u32,
) -> (Vec<u8>, Vec<(u32, Vec<u32>)>) {
    let push_qwc = |dst: &mut Vec<u32>, lo: u64, hi: u64| {
        dst.push(lo as u32);
        dst.push((lo >> 32) as u32);
        dst.push(hi as u32);
        dst.push((hi >> 32) as u32);
    };
    let make_ad_tag = |nloop: u16| -> (u64, u64) {
        (
            u64::from(nloop & 0x7FFF) | (1u64 << 15) | (1u64 << 60),
            0xEu64,
        )
    };

    const INIT_PKT_ADDR: u32 = 0x0012_0000;
    const DRAW_PKT_BASE: u32 = 0x0013_0000;
    const DRAW_PKT_QWC: u32 = 6;

    // 1. Setup packet: 320x240 PSMCT32 framebuffer at FBP=0, FBW=5, ZMSK=1, TEST=ALWAYS.
    let mut init_words = Vec::new();
    let (tlo, thi) = make_ad_tag(6);
    push_qwc(&mut init_words, tlo, thi);
    push_qwc(&mut init_words, 1, u64::from(ps2_gs::gs_reg::PRMODECONT));
    push_qwc(
        &mut init_words,
        5u64 << 16,
        u64::from(ps2_gs::gs_reg::FRAME_1),
    );
    push_qwc(
        &mut init_words,
        (1u64 << 32) | 0x30,
        u64::from(ps2_gs::gs_reg::ZBUF_1),
    );
    push_qwc(&mut init_words, 0, u64::from(ps2_gs::gs_reg::XYOFFSET_1));
    push_qwc(
        &mut init_words,
        (239u64 << 48) | (319u64 << 16),
        u64::from(ps2_gs::gs_reg::SCISSOR_1),
    );
    push_qwc(
        &mut init_words,
        0x0003_0000,
        u64::from(ps2_gs::gs_reg::TEST_1),
    );
    let init_qwc = (init_words.len() / 4) as u32;

    // 2. Per-draw GIF PATH3 packets (6 QWCs each): full-band Gouraud triangles covering ~38,400 px each.
    let mut draw_words =
        Vec::with_capacity((draws_per_frame as usize) * (DRAW_PKT_QWC as usize) * 4);
    for d in 0..draws_per_frame {
        let (glo, ghi) = make_ad_tag(5);
        push_qwc(&mut draw_words, glo, ghi);
        push_qwc(&mut draw_words, 0x0B, u64::from(ps2_gs::gs_reg::PRIM)); // Gouraud Triangle
        let r0 = u64::from((d * 19 + 40) & 0xFF);
        let g0 = u64::from((d * 37 + 80) & 0xFF);
        let b0 = u64::from((d * 53 + 120) & 0xFF);
        push_qwc(
            &mut draw_words,
            r0 | (g0 << 8) | (b0 << 16) | (0x80u64 << 24) | (0x3F80_0000u64 << 32),
            u64::from(ps2_gs::gs_reg::RGBAQ),
        );
        let x_off = (d % 8) * 4;
        let y_off = ((d / 8) % 4) * 4;
        let xyz0 = (u64::from(x_off) << 4) | ((u64::from(y_off) << 4) << 16);
        let xyz1 = (u64::from(319 - x_off) << 4) | ((u64::from(y_off) << 4) << 16);
        let xyz2 = (160u64 << 4) | ((u64::from(239 - y_off) << 4) << 16);
        push_qwc(&mut draw_words, xyz0, u64::from(ps2_gs::gs_reg::XYZ2));
        push_qwc(&mut draw_words, xyz1, u64::from(ps2_gs::gs_reg::XYZ2));
        push_qwc(&mut draw_words, xyz2, u64::from(ps2_gs::gs_reg::XYZ2));
    }

    // 3. Build EE MIPS R5900 ELF at 0x0010_0000 driving DMAC D2 (0x1000_A000) + EE compute loop.
    let lui = |rt: u32, imm: u16| (0x0F << 26) | (rt << 16) | u32::from(imm);
    let ori = |rt: u32, rs: u32, imm: u16| (0x0D << 26) | (rs << 21) | (rt << 16) | u32::from(imm);
    let addiu = |rt: u32, rs: u32, imm: i16| {
        (0x09 << 26) | (rs << 21) | (rt << 16) | (u32::from(imm as u16))
    };
    let lw = |rt: u32, off: i16, rs: u32| {
        (0x23 << 26) | (rs << 21) | (rt << 16) | (u32::from(off as u16))
    };
    let sw = |rt: u32, off: i16, rs: u32| {
        (0x2B << 26) | (rs << 21) | (rt << 16) | (u32::from(off as u16))
    };
    let andi = |rt: u32, rs: u32, imm: u16| (0x0C << 26) | (rs << 21) | (rt << 16) | u32::from(imm);
    let bne = |rs: u32, rt: u32, off: i16| {
        (0x05 << 26) | (rs << 21) | (rt << 16) | (u32::from(off as u16))
    };
    let addu = |rd: u32, rs: u32, rt: u32| (rs << 21) | (rt << 16) | (rd << 11) | 0x21;
    let xor = |rd: u32, rs: u32, rt: u32| (rs << 21) | (rt << 16) | (rd << 11) | 0x26;
    let sll = |rd: u32, rt: u32, sa: u32| (rt << 16) | (rd << 11) | ((sa & 0x1F) << 6);
    let srl = |rd: u32, rt: u32, sa: u32| (rt << 16) | (rd << 11) | ((sa & 0x1F) << 6) | 0x02;

    let mut code: Vec<u32> = vec![
        lui(16, 0x1000),     // $s0 = 0x1000_0000
        lui(21, 0x0018),     // $s5 = 0x0018_0000
        ori(20, 0, 0x2468),  // $s4 = checksum seed
        ori(8, 0, 1),        // $t0 = 1
        lui(9, 0x1000),      // $t1 = 0x1000_E000 (D_CTRL)
        ori(9, 9, 0xE000),   //
        sw(8, 0, 9),         // D_CTRL.DMAE = 1
        ori(16, 16, 0xA000), // $s0 = 0x1000_A000 (D2 GIF base)
        lui(8, (INIT_PKT_ADDR >> 16) as u16),
        sw(8, 0x10, 16), // D2_MADR
        ori(8, 0, init_qwc as u16),
        sw(8, 0x20, 16), // D2_QWC
        ori(8, 0, 0x0101),
        sw(8, 0x00, 16), // D2_CHCR = Normal, DIR=1, STR=1
    ];

    let wait_init_pc = code.len();
    code.push(lw(8, 0x00, 16));
    code.push(andi(8, 8, 0x0100));
    code.push(bne(8, 0, (wait_init_pc as i16) - (code.len() as i16) - 1));
    code.push(0);

    code.push(ori(17, 0, frames as u16)); // $s1 = frames
    let frame_loop_pc = code.len();
    code.push(ori(18, 0, draws_per_frame as u16)); // $s2 = draws
    code.push(lui(19, (DRAW_PKT_BASE >> 16) as u16)); // $s3 = draw packet ptr

    let draw_loop_pc = code.len();
    // Wait for prior D2 transfer before kicking next 6-QWC GIF packet:
    let wait_d2_pc = code.len();
    code.push(lw(8, 0x00, 16));
    code.push(andi(8, 8, 0x0100));
    code.push(bne(8, 0, (wait_d2_pc as i16) - (code.len() as i16) - 1));
    code.push(0);

    // Kick D2 GIF PATH3 draw packet:
    code.push(sw(19, 0x10, 16)); // D2_MADR = $s3
    code.push(ori(8, 0, DRAW_PKT_QWC as u16));
    code.push(sw(8, 0x20, 16)); // D2_QWC
    code.push(ori(8, 0, 0x0101));
    code.push(sw(8, 0x00, 16)); // D2_CHCR = STR | DIR

    // Heavy EE scalar compute running on Thread 1 while Thread 3 rasterizes the triangle:
    code.push(lui(10, (ee_iters_per_draw >> 16) as u16));
    code.push(ori(10, 10, (ee_iters_per_draw & 0xFFFF) as u16));
    let ee_work_pc = code.len();
    code.push(sll(11, 20, 3));
    code.push(srl(12, 20, 5));
    code.push(xor(20, 20, 11));
    code.push(addu(20, 20, 12));
    code.push(addiu(20, 20, 17));
    code.push(addiu(10, 10, -1));
    code.push(bne(10, 0, (ee_work_pc as i16) - (code.len() as i16) - 1));
    code.push(0);

    // Next draw:
    code.push(addiu(19, 19, (DRAW_PKT_QWC * 16) as i16));
    code.push(addiu(18, 18, -1));
    code.push(bne(18, 0, (draw_loop_pc as i16) - (code.len() as i16) - 1));
    code.push(0);

    // End-of-frame fence: wait for D2 completion, flush GS (`GS_CSR.FLUSH` bit 8) so Thread 3
    // finishes this frame's GPU work, then increment EE RAM frame counter at `0x0018_0004`.
    let wait_d2_frame_pc = code.len();
    code.push(lw(8, 0x00, 16));
    code.push(andi(8, 8, 0x0100));
    code.push(bne(
        8,
        0,
        (wait_d2_frame_pc as i16) - (code.len() as i16) - 1,
    ));
    code.push(0);
    code.push(lui(8, 0x1200));
    code.push(ori(9, 0, 0x0100)); // GS_CSR.FLUSH (bit 8)
    code.push(sw(9, 0x1000, 8)); // 0x1200_1000 = GS_CSR
    code.push(lw(8, 4, 21)); // 0x0018_0004 = completed frame count
    code.push(addiu(8, 8, 1));
    code.push(sw(8, 4, 21));

    // Next frame:
    code.push(addiu(17, 17, -1));
    code.push(bne(17, 0, (frame_loop_pc as i16) - (code.len() as i16) - 1));
    code.push(0);

    // Final wait for D2 completion before Exit(0):
    let wait_end_pc = code.len();
    code.push(lw(8, 0x00, 16));
    code.push(andi(8, 8, 0x0100));
    code.push(bne(8, 0, (wait_end_pc as i16) - (code.len() as i16) - 1));
    code.push(0);

    // Store EE checksum and Exit(0):
    code.push(sw(20, 0, 21));
    code.push(addiu(4, 0, 0));
    code.push(addiu(3, 0, 0x04));
    code.push(0x0000_000C);

    let entry_vaddr = 0x0010_0000u32;
    let mut payload = Vec::with_capacity(code.len() * 4);
    for &w in &code {
        payload.extend_from_slice(&w.to_le_bytes());
    }
    let filesz = payload.len() as u32;
    let memsz = filesz + 64;
    let phoff = 52u32;
    let data_off = 128u32;
    let mut elf = vec![0u8; (data_off + filesz) as usize];
    elf[0..4].copy_from_slice(&[0x7F, b'E', b'L', b'F']);
    elf[4] = 1;
    elf[5] = 1;
    elf[6] = 1;
    elf[16..18].copy_from_slice(&2u16.to_le_bytes());
    elf[18..20].copy_from_slice(&8u16.to_le_bytes());
    elf[20..24].copy_from_slice(&1u32.to_le_bytes());
    elf[24..28].copy_from_slice(&entry_vaddr.to_le_bytes());
    elf[28..32].copy_from_slice(&phoff.to_le_bytes());
    elf[40..42].copy_from_slice(&52u16.to_le_bytes());
    elf[42..44].copy_from_slice(&32u16.to_le_bytes());
    elf[44..46].copy_from_slice(&1u16.to_le_bytes());
    let ph = &mut elf[52..84];
    ph[0..4].copy_from_slice(&1u32.to_le_bytes());
    ph[4..8].copy_from_slice(&data_off.to_le_bytes());
    ph[8..12].copy_from_slice(&entry_vaddr.to_le_bytes());
    ph[12..16].copy_from_slice(&entry_vaddr.to_le_bytes());
    ph[16..20].copy_from_slice(&filesz.to_le_bytes());
    ph[20..24].copy_from_slice(&memsz.to_le_bytes());
    ph[24..28].copy_from_slice(&7u32.to_le_bytes());
    ph[28..32].copy_from_slice(&16u32.to_le_bytes());
    elf[data_off as usize..].copy_from_slice(&payload);

    (
        elf,
        vec![(INIT_PKT_ADDR, init_words), (DRAW_PKT_BASE, draw_words)],
    )
}

fn execute_mtgs_bench_once(
    elf: &[u8],
    ram_blobs: &[(u32, Vec<u32>)],
    fastmem: bool,
    fpu_mode: JitFpuMode,
    use_mtgs: bool,
    use_vulkan: bool,
    vulkan_exact_blend: bool,
) -> Result<MtgsBenchRunResult, String> {
    let mut cpu = EeCpuState::new();
    let mut bus = if fastmem {
        Bus::new_with_vmem(VmemConfig {
            enable_os_fastmem: true,
        })
    } else {
        Bus::new()
    };
    let mut hle = EeHleState::new();
    let mut jit = EeJit::new(JitConfig {
        enable_fastmem: fastmem,
        fpu_mode,
        feature_clamp: None,
        enable_idle_skip: true,
    })
    .map_err(|e| e.to_string())?;

    load_elf32(elf, &mut cpu, &mut bus).map_err(|e| format!("ELF load error: {e}"))?;
    for (base, words) in ram_blobs {
        for (i, &w) in words.iter().enumerate() {
            bus.write32(*base + (i as u32) * 4, w);
        }
    }
    if use_mtgs {
        attach_mtgs_worker(&mut bus, use_vulkan, vulkan_exact_blend)?;
    }

    let t0 = Instant::now();
    let mut frame_t0 = t0;
    let mut observed_frames = 0u32;
    let mut frame_times_ms = Vec::with_capacity(32);
    let mut ee_cycles = 0u64;
    let max_cycles = 500_000_000u64;
    loop {
        if ee_cycles >= max_cycles {
            return Err("synthetic MTGS benchmark hit max cycle cap".to_owned());
        }
        let (ran, res) = jit.run_batch_hle(&mut cpu, &mut bus, &mut hle, 16_384);
        ee_cycles += u64::from(ran);
        let cur_frames = bus.read32(0x0018_0004);
        if cur_frames > observed_frames {
            let now = Instant::now();
            let delta = cur_frames - observed_frames;
            let per_frame_ms =
                (now.duration_since(frame_t0).as_secs_f64() * 1_000.0) / f64::from(delta);
            for _ in 0..delta {
                frame_times_ms.push(per_frame_ms);
                // Explicit frame boundary kept separate from `GS_CSR.FLUSH` (Adjustment #3).
                bus.gs.notify_frame_boundary();
            }
            observed_frames = cur_frames;
            frame_t0 = now;
        }
        match res {
            HleStepResult::Continue => {}
            HleStepResult::Exited(0) => break,
            other => return Err(format!("unexpected stop in MTGS bench: {other:?}")),
        }
    }
    bus.sync_mtgs();
    let wall_secs = t0.elapsed().as_secs_f64();

    // Capture the 320x240 PSMCT32 surface BEFORE `bus.detach_mtgs()` drops a Vulkan backend!
    let surface_rgba = bus.readout_surface_rgba8(0, 5, ps2_gs::PixelFormat::Psmct32, 320, 240)?;
    let mtgs_stats = bus.detach_mtgs();

    let ee_checksum = bus.read32(0x0018_0000);
    let vram_hash = fnv1a_u32_slice(&bus.gs.core.vram.words);
    let surface_words: Vec<u32> = surface_rgba
        .as_chunks::<4>()
        .0
        .iter()
        .map(|px| u32::from_le_bytes(*px))
        .collect();
    let surface_hash = fnv1a_u32_slice(&surface_words);
    let non_black_pixels = surface_words.iter().filter(|&&w| w != 0).count();

    Ok(MtgsBenchRunResult {
        wall_secs,
        frame_times_ms,
        ee_cycles,
        ee_checksum,
        gs_writes: bus.gs.internal_write_count,
        vram_hash,
        surface_hash,
        non_black_pixels,
        mtgs_stats,
    })
}

fn run_mtgs_bench(
    bench_runs: usize,
    fastmem: bool,
    fpu_mode: JitFpuMode,
    use_vulkan: bool,
    vulkan_exact_blend: bool,
) -> ExitCode {
    const FRAMES: u32 = 16;
    const DRAWS_PER_FRAME: u32 = 16;
    const EE_ITERS_PER_DRAW: u32 = 80_000;

    let runs = bench_runs.max(1);
    let (elf, blobs) = build_synthetic_mtgs_bench_elf(FRAMES, DRAWS_PER_FRAME, EE_ITERS_PER_DRAW);

    let mut sync_times = Vec::with_capacity(runs);
    let mut mtgs_times = Vec::with_capacity(runs);
    let mut sync_frame_times_ms = Vec::with_capacity(runs * (FRAMES as usize));
    let mut mtgs_frame_times_ms = Vec::with_capacity(runs * (FRAMES as usize));
    let mut last_sync: Option<MtgsBenchRunResult> = None;
    let mut last_mtgs: Option<MtgsBenchRunResult> = None;

    for run_idx in 0..runs {
        let sync_res =
            match execute_mtgs_bench_once(&elf, &blobs, fastmem, fpu_mode, false, false, false) {
                Ok(r) => r,
                Err(err) => {
                    eprintln!("ERROR (sync run {}): {err}", run_idx + 1);
                    return ExitCode::FAILURE;
                }
            };
        let mtgs_res = match execute_mtgs_bench_once(
            &elf,
            &blobs,
            fastmem,
            fpu_mode,
            true,
            use_vulkan,
            vulkan_exact_blend,
        ) {
            Ok(r) => r,
            Err(err) => {
                eprintln!("ERROR (mtgs run {}): {err}", run_idx + 1);
                return ExitCode::FAILURE;
            }
        };
        let vram_mismatch = !use_vulkan && sync_res.vram_hash != mtgs_res.vram_hash;
        if sync_res.ee_checksum != mtgs_res.ee_checksum
            || sync_res.gs_writes != mtgs_res.gs_writes
            || sync_res.surface_hash != mtgs_res.surface_hash
            || vram_mismatch
        {
            eprintln!(
                "ERROR: MTGS BENCH PARITY MISMATCH on run {}: ee_chk=0x{:08X}/0x{:08X}, gs_writes={}/{}, surface_hash=0x{:016X}/0x{:016X}, vram_hash=0x{:016X}/0x{:016X}",
                run_idx + 1,
                sync_res.ee_checksum,
                mtgs_res.ee_checksum,
                sync_res.gs_writes,
                mtgs_res.gs_writes,
                sync_res.surface_hash,
                mtgs_res.surface_hash,
                sync_res.vram_hash,
                mtgs_res.vram_hash
            );
            return ExitCode::FAILURE;
        }
        sync_times.push(sync_res.wall_secs);
        mtgs_times.push(mtgs_res.wall_secs);
        sync_frame_times_ms.extend_from_slice(&sync_res.frame_times_ms);
        mtgs_frame_times_ms.extend_from_slice(&mtgs_res.frame_times_ms);
        last_sync = Some(sync_res);
        last_mtgs = Some(mtgs_res);
    }

    let (sync_best, sync_med, sync_worst) = summarize_secs(&sync_times);
    let (mtgs_best, mtgs_med, mtgs_worst) = summarize_secs(&mtgs_times);
    let speedup_med = if mtgs_med > 0.0 {
        sync_med / mtgs_med
    } else {
        0.0
    };
    let speedup_best = if mtgs_best > 0.0 {
        sync_best / mtgs_best
    } else {
        0.0
    };

    let gs_label = if use_vulkan {
        "Thread-3 Vulkan 1.1 GS"
    } else {
        "Thread-3 SW GS"
    };
    println!(
        "=== MTGS CONCURRENCY BENCHMARK (EE-JIT + D2 PATH3 + {gs_label}, SIMD={}) ===",
        HostCpuFeatures::detect().tier_label()
    );
    println!(
        "Workload    : {} frames x {} Gouraud triangles (320x240, {} total draws) | {} EE iters/draw | fastmem={} fpu={:?} | runs={}",
        FRAMES,
        DRAWS_PER_FRAME,
        FRAMES * DRAWS_PER_FRAME,
        EE_ITERS_PER_DRAW,
        fastmem,
        fpu_mode,
        runs
    );
    for i in 0..runs {
        println!(
            "  Run {:>2}    : Sync {:>7.2} ms | MTGS {:>7.2} ms | Speedup {:.2}x",
            i + 1,
            sync_times[i] * 1_000.0,
            mtgs_times[i] * 1_000.0,
            sync_times[i] / mtgs_times[i]
        );
    }
    println!(
        "Summary     : Sync median {:.2} ms (best {:.2} ms, worst {:.2} ms) | MTGS median {:.2} ms (best {:.2} ms, worst {:.2} ms)",
        sync_med * 1_000.0,
        sync_best * 1_000.0,
        sync_worst * 1_000.0,
        mtgs_med * 1_000.0,
        mtgs_best * 1_000.0,
        mtgs_worst * 1_000.0
    );
    if let (Some(sp), Some(mp)) = (
        compute_frame_percentiles_ms(&sync_frame_times_ms),
        compute_frame_percentiles_ms(&mtgs_frame_times_ms),
    ) {
        println!("{}", sp.format_line("Frame Sync  "));
        println!("{}", mp.format_line("Frame MTGS  "));
    }
    println!("Speedup     : {speedup_med:.2}x median ({speedup_best:.2}x best)");
    if let (Some(sr), Some(mr)) = (last_sync, last_mtgs) {
        println!(
            "Parity      : BIT-EXACT (ee_cycles={}/{}, ee_chk=0x{:08X}, gs_writes={}, surface_hash=0x{:016X}, non_black_px={}/76800)",
            sr.ee_cycles,
            mr.ee_cycles,
            mr.ee_checksum,
            mr.gs_writes,
            mr.surface_hash,
            mr.non_black_pixels
        );
        if let Some(ref gst) = mr.mtgs_stats {
            println!("{}", format_mtgs_stats_line(gst));
        }
    }
    ExitCode::SUCCESS
}

fn main() -> ExitCode {
    tracing_subscriber::fmt()
        .with_env_filter(tracing_subscriber::EnvFilter::from_default_env())
        .init();

    let matches = Args::command().get_matches();
    let args = match Args::from_arg_matches(&matches) {
        Ok(a) => a,
        Err(err) => {
            let _ = err.print();
            return ExitCode::FAILURE;
        }
    };
    let explicit_cli_overrides = extract_explicit_cli_overrides(&args, &matches);
    #[cfg(feature = "vulkan")]
    let (use_vulkan, vulkan_exact_blend) = (args.vulkan, args.vulkan_exact_blend);
    #[cfg(not(feature = "vulkan"))]
    let (use_vulkan, vulkan_exact_blend) = (false, false);

    let mode = match EeExecMode::from_flags(
        args.jit,
        args.diff_jit,
        args.diff_mtvu,
        args.diff_mtgs,
        args.mtvu,
        args.mtgs,
        args.no_fastmem,
        args.no_idle_skip,
        args.jit_fast_fpu,
        use_vulkan,
        vulkan_exact_blend,
    ) {
        Ok(m) => m,
        Err(msg) => {
            eprintln!("ERROR: {msg}");
            return ExitCode::FAILURE;
        }
    };
    if args.record_gs.is_some()
        && (args.gate
            || args.bench
            || args.bench_mtvu
            || args.bench_mtgs
            || args.diff_jit
            || args.diff_mtvu
            || args.diff_mtgs)
    {
        eprintln!(
            "ERROR: --record-gs is only supported with --boot-bios or single-ELF execution (not --gate/--bench/--diff-*)"
        );
        return ExitCode::FAILURE;
    }
    if (args.record_gs_start_vblank > 0 || args.record_gs_frames.is_some())
        && (args.record_gs.is_none() || args.boot_bios.is_none())
    {
        eprintln!(
            "ERROR: --record-gs-start-vblank and --record-gs-frames require both --boot-bios and --record-gs <GS_PATH>"
        );
        return ExitCode::FAILURE;
    }
    if args.record_gs_start_vblank > 0 && (args.mtgs || use_vulkan) {
        eprintln!(
            "ERROR: --record-gs-start-vblank > 0 requires synchronous SW GS (omit --mtgs and --vulkan; Vulkan GPU-dirty mid-run snapshot is deferred)"
        );
        return ExitCode::FAILURE;
    }
    if args.frame_hash_log.is_some()
        && (args.boot_bios.is_none()
            || args.gate
            || args.bench
            || args.bench_mtvu
            || args.bench_mtgs
            || args.bench_browser
            || args.diff_jit
            || args.diff_mtvu
            || args.diff_mtgs)
    {
        eprintln!(
            "ERROR: --frame-hash-log is only supported with --boot-bios (not --gate/--bench*/--diff-*)"
        );
        return ExitCode::FAILURE;
    }
    if args.trace_sif.is_some()
        && (args.boot_bios.is_none()
            || args.gate
            || args.bench
            || args.bench_mtvu
            || args.bench_mtgs
            || args.bench_browser
            || args.diff_jit
            || args.diff_mtvu
            || args.diff_mtgs)
    {
        eprintln!(
            "ERROR: --trace-sif is only supported with --boot-bios (not --gate/--bench*/--diff-*)"
        );
        return ExitCode::FAILURE;
    }
    if args.pad_script.is_some()
        && (args.boot_bios.is_none()
            || args.gate
            || args.bench
            || args.bench_mtvu
            || args.bench_mtgs
            || args.bench_browser)
    {
        eprintln!("ERROR: --pad-script is only supported with --boot-bios");
        return ExitCode::FAILURE;
    }
    if args.bench_ee_kernels {
        return ee_kernels::run_bench_ee_kernels_cli(args.jit, !args.no_fastmem, args.bench_runs);
    }
    if args.bench_mtvu {
        let fpu_mode = if args.jit_fast_fpu {
            JitFpuMode::FastHostClamp
        } else {
            JitFpuMode::Exact
        };
        return run_mtvu_bench(args.bench_runs, !args.no_fastmem, fpu_mode);
    }
    if args.bench_mtgs {
        let fpu_mode = if args.jit_fast_fpu {
            JitFpuMode::FastHostClamp
        } else {
            JitFpuMode::Exact
        };
        return run_mtgs_bench(
            args.bench_runs,
            !args.no_fastmem,
            fpu_mode,
            use_vulkan,
            vulkan_exact_blend,
        );
    }
    if let Some(ref iso_out) = args.emit_synthetic_iso {
        let (iso_bytes, _elf) = match disc_synth::build_synthetic_homebrew_iso_with_boot(
            &args.synthetic_boot_name,
            "NTSC",
        ) {
            Ok(v) => v,
            Err(err) => {
                eprintln!("ERROR: {err}");
                return ExitCode::FAILURE;
            }
        };
        if let Some(parent) = iso_out.parent() {
            if !parent.as_os_str().is_empty() {
                if let Err(err) = fs::create_dir_all(parent) {
                    eprintln!("ERROR: failed to create {}: {err}", parent.display());
                    return ExitCode::FAILURE;
                }
            }
        }
        if let Err(err) = fs::write(iso_out, &iso_bytes) {
            eprintln!("ERROR: failed to write {}: {err}", iso_out.display());
            return ExitCode::FAILURE;
        }
        match open_disc_image(iso_out) {
            Ok(mut img) => {
                let meta = inspect_disc_boot_metadata(img.as_mut());
                println!("Emitted clean-room synthetic ISO: {}", iso_out.display());
                println!("Disc: {}", format_disc_metadata_line(&meta));
                return ExitCode::SUCCESS;
            }
            Err(err) => {
                eprintln!(
                    "ERROR: emitted ISO failed reopen check {}: {err}",
                    iso_out.display()
                );
                return ExitCode::FAILURE;
            }
        }
    }

    if args.boot_disc.is_some() && args.boot_bios.is_none() {
        eprintln!("ERROR: --boot-disc requires --boot-bios <BIOS_PATH>");
        return ExitCode::FAILURE;
    }
    if args.fast_boot && args.boot_disc.is_none() {
        eprintln!("ERROR: --fast-boot requires --boot-disc <DISC_PATH>");
        return ExitCode::FAILURE;
    }
    if (args.gamedb.is_some() || args.config_dir.is_some() || args.game_config.is_some())
        && (args.boot_bios.is_none() || args.bench_browser)
    {
        eprintln!(
            "ERROR: --gamedb, --config-dir, and --game-config are only supported with --boot-bios (not --bench-browser/--gate/--elf)"
        );
        return ExitCode::FAILURE;
    }

    if args.bench_browser {
        let target_bios = args
            .boot_bios
            .as_ref()
            .and_then(|opt| opt.as_deref())
            .unwrap_or(args.bios.as_path());
        let start_vb = args.steady_start_vblank.unwrap_or(400);
        let end_vb = args
            .stop_after_pcrtc_vblanks
            .unwrap_or_else(|| start_vb.saturating_add(240));
        if end_vb <= start_vb {
            eprintln!(
                "ERROR: --bench-browser requires end VBlank ({end_vb}) > start VBlank ({start_vb})"
            );
            return ExitCode::FAILURE;
        }
        let bench_max_cycles = args.max_cycles.max(6_000_000_000);
        let ee_rate = ps2_core::ee::EeCycleRate::new(args.ee_cycle_rate).unwrap_or_default();
        return run_bench_browser(
            target_bios,
            args.no_companions,
            start_vb,
            end_vb,
            bench_max_cycles,
            ee_rate,
            mode,
        );
    }

    if let Some(ref boot_arg) = args.boot_bios {
        let target_bios = boot_arg.as_deref().unwrap_or(args.bios.as_path());
        let ee_rate = ps2_core::ee::EeCycleRate::new(args.ee_cycle_rate).unwrap_or_default();
        let game_cfg = GameConfigSources {
            gamedb: args.gamedb.as_deref(),
            config_dir: args.config_dir.as_deref(),
            game_config: args.game_config.as_deref(),
            explicit_cli: explicit_cli_overrides,
        };
        return run_bios_boot(
            target_bios,
            args.boot_disc.as_deref(),
            args.fast_boot,
            args.no_companions,
            args.trace_cdvd,
            args.trace_sif.as_deref(),
            args.dump_hw_state,
            args.stop_on_guest_boot,
            args.stop_after_guest_vblanks,
            args.dump_frame.as_deref(),
            args.frame_hash_log.as_deref(),
            args.pad_script.as_deref(),
            args.record_gs.as_deref(),
            args.record_gs_start_vblank,
            args.record_gs_frames,
            args.stop_after_pcrtc_vblanks,
            args.steady_start_vblank,
            args.max_cycles,
            ee_rate,
            game_cfg,
            mode,
        );
    }

    if let Some(elf_path) = args.elf.as_ref().or(args.test.as_ref()) {
        return run_single_elf_file(elf_path, args.max_cycles, mode, args.record_gs.as_deref());
    }

    let resolved_tests_dir = resolve_tests_dir(&args.tests_dir);

    if args.bench {
        return run_bench(&resolved_tests_dir, args.max_cycles, args.bench_runs, mode);
    }

    if args.gate || resolved_tests_dir.exists() {
        return run_hardware_gate(&resolved_tests_dir, args.max_cycles, mode);
    }

    eprintln!(
        "ERROR: tests directory {} does not exist; pass --tests-dir <path> (or --suite-dir <path>) or a single test binary",
        args.tests_dir.display()
    );
    ExitCode::FAILURE
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Build a minimal valid 32-bit little-endian MIPS ELF (`e_entry = 0x0010_0000`) with a single
    /// `PT_LOAD` segment containing `instructions` followed by `rodata`.
    fn build_synthetic_mips_elf(entry_vaddr: u32, instructions: &[u32], rodata: &[u8]) -> Vec<u8> {
        let mut payload = Vec::with_capacity(instructions.len() * 4 + rodata.len());
        for &word in instructions {
            payload.extend_from_slice(&word.to_le_bytes());
        }
        payload.extend_from_slice(rodata);

        let filesz = payload.len() as u32;
        let memsz = filesz + 64;
        let phoff = 52u32;
        let data_off = 128u32;
        let mut elf = vec![0u8; (data_off + filesz) as usize];

        // ELF header
        elf[0..4].copy_from_slice(&[0x7F, b'E', b'L', b'F']);
        elf[4] = 1; // ELFCLASS32
        elf[5] = 1; // ELFDATA2LSB
        elf[6] = 1; // EV_CURRENT
        elf[16..18].copy_from_slice(&2u16.to_le_bytes()); // ET_EXEC
        elf[18..20].copy_from_slice(&8u16.to_le_bytes()); // EM_MIPS
        elf[20..24].copy_from_slice(&1u32.to_le_bytes());
        elf[24..28].copy_from_slice(&entry_vaddr.to_le_bytes());
        elf[28..32].copy_from_slice(&phoff.to_le_bytes());
        elf[40..42].copy_from_slice(&52u16.to_le_bytes());
        elf[42..44].copy_from_slice(&32u16.to_le_bytes());
        elf[44..46].copy_from_slice(&1u16.to_le_bytes());

        // Single PT_LOAD program header
        let ph = &mut elf[52..84];
        ph[0..4].copy_from_slice(&1u32.to_le_bytes()); // PT_LOAD
        ph[4..8].copy_from_slice(&data_off.to_le_bytes());
        ph[8..12].copy_from_slice(&entry_vaddr.to_le_bytes());
        ph[12..16].copy_from_slice(&entry_vaddr.to_le_bytes());
        ph[16..20].copy_from_slice(&filesz.to_le_bytes());
        ph[20..24].copy_from_slice(&memsz.to_le_bytes());
        ph[24..28].copy_from_slice(&7u32.to_le_bytes());
        ph[28..32].copy_from_slice(&16u32.to_le_bytes());

        elf[data_off as usize..].copy_from_slice(&payload);
        elf
    }

    #[test]
    fn runner_executes_elf_captures_stdout_and_exits_cleanly() {
        // Program at 0x0010_0000:
        // 1. Calls SetupThread (0x3C) with $a1 = 0xFFFF_FFFF -> sets $sp ($29) = 0x0200_0000
        // 2. Writes "OK\n" to 0x1000_F180 (EE_SIO / KPUTCHAR)
        // 3. Calls Exit(0) (0x04)
        let code = [
            // ori $a1 ($5), $zero, 0xFFFF
            0x3405_FFFF,
            // sll $a1 ($5), $a1, 16
            0x0005_2C00,
            // ori $a1 ($5), $a1, 0xFFFF
            0x34A5_FFFF,
            // addiu $v1 ($3), $zero, 0x3C (SetupThread)
            0x2403_003C,
            // syscall
            0x0000_000C,
            // daddu $sp ($29), $v0 ($2), $zero
            0x0040_E82D,
            // lui $t0 ($8), 0x1000
            0x3C08_1000,
            // ori $t0 ($8), $t0, 0xF180
            0x3508_F180,
            // ori $t1 ($9), $zero, 'O' (0x4F)
            0x3409_004F,
            // sb $t1, 0($t0)
            0xA109_0000,
            // ori $t1 ($9), $zero, 'K' (0x4B)
            0x3409_004B,
            // sb $t1, 0($t0)
            0xA109_0000,
            // ori $t1 ($9), $zero, '\n' (0x0A)
            0x3409_000A,
            // sb $t1, 0($t0)
            0xA109_0000,
            // addiu $a0 ($4), $zero, 0
            0x2404_0000,
            // addiu $v1 ($3), $zero, 0x04 (Exit)
            0x2403_0004,
            // syscall
            0x0000_000C,
        ];

        let elf = build_synthetic_mips_elf(0x0010_0000, &code, &[]);
        let report = run_elf_bytes(&elf, 1_000).expect("synthetic ELF should load and run");
        assert_eq!(report.stop_reason, RunStopReason::Exited(0));
        assert_eq!(report.stdout, "OK\n");
    }

    #[test]
    fn runner_executes_mmi_cop1_and_cop2() {
        // MMI POR (`0x7010_94A9`), COP1 MTC1 (`0x4480_0000`), COP2 VNOP (`0x4A00_02FF`), followed by Exit(0)
        let code = [
            0x7010_94A9, // por $s2, $zero, $s0
            0x4480_0000, // mtc1 $zero, $f0
            0x4A00_02FF, // vnop
            0x2404_0000, // addiu $a0, $zero, 0
            0x2403_0004, // addiu $v1, $zero, 0x04 (Exit)
            0x0000_000C, // syscall
        ];
        let elf_ok = build_synthetic_mips_elf(0x0010_0000, &code, &[]);
        let rep_ok = run_elf_bytes(&elf_ok, 100).expect("ELF should load");
        assert_eq!(rep_ok.stop_reason, RunStopReason::Exited(0));
    }

    #[test]
    fn runner_executes_irx_and_reports_unimplemented_iop_import() {
        // Build a synthetic ET_SCE_IOPRELEXEC (0xFF80) IRX image:
        // Offset 0x00..0x14: .iop.import header for "stdio\0\0\0"
        // Offset 0x14..0x1C: jr $ra; addiu $zero, $zero, 4 (printf)
        // Offset 0x1C..0x24: 0, 0 terminator
        // Offset 0x24..0x38: _start:
        //   0x24: lui   $a0, 0x0001       (0x3C04_0001)
        //   0x28: ori   $a0, $a0, 0x0038  (0x3484_0038) -> "HI\n\0" at base + 0x38
        //   0x2C: jal   0x0001_0014       (0x0C00_4005) -> call printf stub at 0x0001_0014
        //   0x30: nop                     (0x0000_0000)
        //   0x34: jr    $ra               (0x03E0_0008) -> wait: _start saves $ra or jumps after
        // Better: since _start here is leaf-calling printf, save $ra in $s0 ($16):
        let words = [
            0x41E0_0000, // 0x00: import magic
            0x0000_0000, // 0x04: next
            0x0000_0102, // 0x08: version
            u32::from_le_bytes(*b"stdi"),
            u32::from_le_bytes(*b"o\0\0\0"),
            0x03E0_0008, // 0x14: jr $ra
            0x2400_0004, // 0x18: addiu $zero, $zero, 4 (printf)
            0x0000_0000, // 0x1C: terminator
            0x0000_0000, // 0x20: terminator
            // _start at 0x24:
            0x001F_8025, // 0x24: or $s0, $zero, $ra
            0x3C04_0001, // 0x28: lui $a0, 0x0001
            0x3484_0040, // 0x2C: ori $a0, $a0, 0x0040 ("HI\n\0")
            0x0C00_4005, // 0x30: jal 0x0001_0014
            0x0000_0000, // 0x34: nop
            0x0200_0008, // 0x38: jr $s0
            0x2402_0000, // 0x3C: addiu $v0, $zero, 0
            u32::from_le_bytes(*b"HI\n\0"),
        ];
        let mut irx = build_synthetic_mips_elf(0x0000_0024, &words, &[]);
        irx[16..18].copy_from_slice(&0xFF80u16.to_le_bytes()); // ET_SCE_IOPRELEXEC
        irx[52 + 8..52 + 12].copy_from_slice(&0u32.to_le_bytes()); // p_vaddr = 0
        irx[52 + 12..52 + 16].copy_from_slice(&0u32.to_le_bytes()); // p_paddr = 0

        let rep = run_irx_bytes(&irx, 1_000).expect("synthetic IRX should load");
        assert_eq!(rep.stop_reason, RunStopReason::Exited(0));
        assert_eq!(rep.stdout, "HI\n");
        assert_eq!(rep.ee_cycles, rep.iop_cycles * 8);

        // Change import index from 4 (printf) to 99 (unimplemented) and verify explicit error:
        let mut words_unimp = words;
        words_unimp[6] = 0x2400_0063; // index 99
        let mut irx_unimp = build_synthetic_mips_elf(0x0000_0024, &words_unimp, &[]);
        irx_unimp[16..18].copy_from_slice(&0xFF80u16.to_le_bytes());
        irx_unimp[52 + 8..52 + 12].copy_from_slice(&0u32.to_le_bytes());
        irx_unimp[52 + 12..52 + 16].copy_from_slice(&0u32.to_le_bytes());

        let rep_unimp = run_irx_bytes(&irx_unimp, 1_000).expect("synthetic IRX should load");
        assert_eq!(
            rep_unimp.stop_reason,
            RunStopReason::UnimplementedIopImport(UnimplementedIopImport {
                pc: 0x0001_0014,
                module: "stdio".to_owned(),
                index: 99,
            })
        );
    }

    #[test]
    fn bios_boot_regression_guard_passes_eeconf_cdvd_if_local_bios_present() {
        let bios_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../local/bios");
        let preferred = bios_dir.join("scph10000.bin");
        let mut bios_path: Option<PathBuf> = None;
        if preferred.is_file() {
            bios_path = Some(preferred);
        } else if let Ok(entries) = fs::read_dir(&bios_dir) {
            for entry in entries.flatten() {
                let path = entry.path();
                if path.is_file() {
                    if let Ok(meta) = path.metadata() {
                        if meta.len() == 4 * 1024 * 1024 {
                            bios_path = Some(path);
                            break;
                        }
                    }
                }
            }
        }

        let Some(path) = bios_path else {
            println!("skipped");
            return;
        };
        let Ok(bytes) = fs::read(&path) else {
            println!("skipped");
            return;
        };

        let report = run_bios_boot_with_options(
            &bytes,
            None,
            None,
            None,
            20_000_000,
            EeExecMode::Interpreter {
                mtvu: false,
                mtgs: false,
                vulkan: false,
                vulkan_exact_blend: false,
            },
            BiosBootExtra::default(),
        )
        .expect("4 MB BIOS image should load cleanly");
        assert!(
            report.ee_cycles > 15_444_030,
            "expected BIOS boot to advance past old 0x1000_F510 blocker (15,444,030 EE cycles), got {}",
            report.ee_cycles
        );
        assert!(
            report.iop_cycles > 1_930_503,
            "expected BIOS boot to advance past old 0x1000_F510 blocker (1,930,503 IOP cycles), got {}",
            report.iop_cycles
        );
        assert_ne!(
            report.stop_reason,
            RunStopReason::UnimplementedEeRegister(UnimplementedEeRegister {
                paddr: 0x1000_F510,
                width: 4,
                is_write: true,
                value: 0,
            })
        );
        assert_ne!(
            report.stop_reason,
            RunStopReason::UnimplementedIopRegister(UnimplementedIopRegister {
                paddr: 0x1F40_2005,
                width: 1,
                is_write: false,
                value: 0,
            })
        );
        assert_ne!(
            report.stop_reason,
            RunStopReason::UnimplementedIopRegister(UnimplementedIopRegister {
                paddr: 0x1F80_14A4,
                width: 2,
                is_write: true,
                value: 0,
            })
        );
        assert_ne!(
            report.stop_reason,
            RunStopReason::UnimplementedEeRegister(UnimplementedEeRegister {
                paddr: 0x1F80_3204,
                width: 1,
                is_write: false,
                value: 0,
            })
        );
    }

    #[test]
    fn hardware_gate_lists_78_suites_and_ignores_only_deferred_efu_failure() {
        assert_eq!(
            PHASE1_HW_GATE_SUITES.len()
                + PHASE2A_HW_GATE_SUITES.len()
                + PHASE3A_KERNEL_GATE_SUITES.len(),
            78
        );
        assert_eq!(
            DEFERRED_GATE_SUITES,
            [(
                "vu/lower/efu.elf",
                "partial: 184/208 vectors; see HARDWARE_NOTES.md EFU section"
            )]
        );
        assert_eq!(
            evaluate_gate_outcome("vu/lower/efu.elf", false),
            GateOutcome::Deferred("partial: 184/208 vectors; see HARDWARE_NOTES.md EFU section")
        );
        assert_eq!(
            evaluate_gate_outcome("vu/lower/efu.elf", true),
            GateOutcome::Pass
        );
        assert_eq!(
            evaluate_gate_outcome("gs/label.elf", false),
            GateOutcome::Fail
        );
        assert_eq!(
            evaluate_gate_outcome("cpu/ee/alu.elf", false),
            GateOutcome::Fail
        );
    }

    #[test]
    fn cli_accepts_bench_and_tests_dir_aliases() {
        let parsed = Args::try_parse_from([
            "ps2-autotest",
            "--bench",
            "--tests-dir",
            "custom/ps2autotests",
        ])
        .expect("--bench and --tests-dir should parse");
        assert!(parsed.bench);
        assert!(!parsed.gate);
        assert_eq!(parsed.bench_runs, 3);
        assert_eq!(parsed.tests_dir, PathBuf::from("custom/ps2autotests"));

        let bench_browser = Args::try_parse_from([
            "ps2-autotest",
            "--bench-browser",
            "--boot-bios",
            "local/bios/SCPH-39001.BIN",
            "--jit",
            "--mtvu",
            "--mtgs",
        ])
        .expect("--bench-browser should parse");
        assert!(bench_browser.bench_browser);
        assert_eq!(
            bench_browser.boot_bios,
            Some(Some(PathBuf::from("local/bios/SCPH-39001.BIN")))
        );

        let alias_parsed =
            Args::try_parse_from(["ps2-autotest", "--gate", "--suite-dir", "legacy/tests"])
                .expect("--suite-dir alias should continue to parse");
        assert!(alias_parsed.gate);
        assert_eq!(alias_parsed.tests_dir, PathBuf::from("legacy/tests"));

        let direct_bios = Args::try_parse_from([
            "ps2-autotest",
            "--boot-bios",
            "local/bios/SCPH-70012.BIN",
            "--no-companions",
            "--stop-after-pcrtc-vblanks",
            "12",
            "--dump-frame",
            "local/frame.png",
        ])
        .expect("--boot-bios <PATH> should parse");
        assert_eq!(
            direct_bios.boot_bios,
            Some(Some(PathBuf::from("local/bios/SCPH-70012.BIN")))
        );
        assert!(direct_bios.no_companions);
        assert_eq!(direct_bios.stop_after_pcrtc_vblanks, Some(12));
        assert_eq!(
            direct_bios.dump_frame,
            Some(PathBuf::from("local/frame.png"))
        );

        let flag_bios = Args::try_parse_from([
            "ps2-autotest",
            "--boot-bios",
            "--bios",
            "local/bios/scph10000.bin",
            "--jit",
            "--no-fastmem",
        ])
        .expect("bare --boot-bios with --bios and --jit/--no-fastmem should parse");
        assert_eq!(flag_bios.boot_bios, Some(None));
        assert_eq!(flag_bios.bios, PathBuf::from("local/bios/scph10000.bin"));
        assert!(flag_bios.jit);
        assert!(flag_bios.no_fastmem);
        assert_eq!(
            EeExecMode::from_flags(
                flag_bios.jit,
                flag_bios.diff_jit,
                flag_bios.diff_mtvu,
                flag_bios.diff_mtgs,
                flag_bios.mtvu,
                flag_bios.mtgs,
                flag_bios.no_fastmem,
                flag_bios.no_idle_skip,
                flag_bios.jit_fast_fpu,
                false,
                false,
            ),
            Ok(EeExecMode::Jit {
                fastmem: false,
                idle_skip: true,
                fpu_mode: JitFpuMode::Exact,
                mtvu: false,
                mtgs: false,
                vulkan: false,
                vulkan_exact_blend: false,
            })
        );

        let diff_parsed =
            Args::try_parse_from(["ps2-autotest", "--gate", "--diff-jit", "--no-idle-skip"])
                .expect("--gate --diff-jit --no-idle-skip should parse");
        assert!(diff_parsed.diff_jit);
        assert!(diff_parsed.no_idle_skip);
        assert_eq!(
            EeExecMode::from_flags(
                diff_parsed.jit,
                diff_parsed.diff_jit,
                diff_parsed.diff_mtvu,
                diff_parsed.diff_mtgs,
                diff_parsed.mtvu,
                diff_parsed.mtgs,
                diff_parsed.no_fastmem,
                diff_parsed.no_idle_skip,
                diff_parsed.jit_fast_fpu,
                false,
                false,
            ),
            Ok(EeExecMode::DiffJit {
                fastmem: true,
                idle_skip: false,
            })
        );

        // Decision #2: --jit-fast-fpu is opt-in for --jit and rejected when paired with --diff-jit.
        let fast_fpu = Args::try_parse_from(["ps2-autotest", "--bench", "--jit", "--jit-fast-fpu"])
            .expect("--bench --jit --jit-fast-fpu should parse");
        assert_eq!(
            EeExecMode::from_flags(
                fast_fpu.jit,
                fast_fpu.diff_jit,
                fast_fpu.diff_mtvu,
                fast_fpu.diff_mtgs,
                fast_fpu.mtvu,
                fast_fpu.mtgs,
                fast_fpu.no_fastmem,
                fast_fpu.no_idle_skip,
                fast_fpu.jit_fast_fpu,
                false,
                false,
            ),
            Ok(EeExecMode::Jit {
                fastmem: true,
                idle_skip: true,
                fpu_mode: JitFpuMode::FastHostClamp,
                mtvu: false,
                mtgs: false,
                vulkan: false,
                vulkan_exact_blend: false,
            })
        );
        assert!(EeExecMode::from_flags(
            false, true, false, false, false, false, false, false, true, false, false
        )
        .is_err());

        // Phase 3b Step 3b & Phase 4 Step 1: --mtvu, --diff-mtvu, --mtgs, --diff-mtgs, --bench-mtvu, --bench-mtgs.
        let mtvu_parsed =
            Args::try_parse_from(["ps2-autotest", "--gate", "--jit", "--mtvu", "--mtgs"])
                .expect("--gate --jit --mtvu --mtgs should parse");
        assert!(mtvu_parsed.mtvu);
        assert!(mtvu_parsed.mtgs);
        assert_eq!(
            EeExecMode::from_flags(
                mtvu_parsed.jit,
                mtvu_parsed.diff_jit,
                mtvu_parsed.diff_mtvu,
                mtvu_parsed.diff_mtgs,
                mtvu_parsed.mtvu,
                mtvu_parsed.mtgs,
                mtvu_parsed.no_fastmem,
                mtvu_parsed.no_idle_skip,
                mtvu_parsed.jit_fast_fpu,
                false,
                false,
            ),
            Ok(EeExecMode::Jit {
                fastmem: true,
                idle_skip: true,
                fpu_mode: JitFpuMode::Exact,
                mtvu: true,
                mtgs: true,
                vulkan: false,
                vulkan_exact_blend: false,
            })
        );
        let diff_mtvu_parsed = Args::try_parse_from(["ps2-autotest", "--gate", "--diff-mtvu"])
            .expect("--gate --diff-mtvu should parse");
        assert!(diff_mtvu_parsed.diff_mtvu);
        assert_eq!(
            EeExecMode::from_flags(
                diff_mtvu_parsed.jit,
                diff_mtvu_parsed.diff_jit,
                diff_mtvu_parsed.diff_mtvu,
                diff_mtvu_parsed.diff_mtgs,
                diff_mtvu_parsed.mtvu,
                diff_mtvu_parsed.mtgs,
                diff_mtvu_parsed.no_fastmem,
                diff_mtvu_parsed.no_idle_skip,
                diff_mtvu_parsed.jit_fast_fpu,
                false,
                false,
            ),
            Ok(EeExecMode::DiffMtvu {
                fastmem: true,
                idle_skip: true,
                fpu_mode: JitFpuMode::Exact,
            })
        );
        let diff_mtgs_parsed = Args::try_parse_from(["ps2-autotest", "--gate", "--diff-mtgs"])
            .expect("--gate --diff-mtgs should parse");
        assert!(diff_mtgs_parsed.diff_mtgs);
        assert_eq!(
            EeExecMode::from_flags(
                diff_mtgs_parsed.jit,
                diff_mtgs_parsed.diff_jit,
                diff_mtgs_parsed.diff_mtvu,
                diff_mtgs_parsed.diff_mtgs,
                diff_mtgs_parsed.mtvu,
                diff_mtgs_parsed.mtgs,
                diff_mtgs_parsed.no_fastmem,
                diff_mtgs_parsed.no_idle_skip,
                diff_mtgs_parsed.jit_fast_fpu,
                false,
                false,
            ),
            Ok(EeExecMode::DiffMtgs {
                fastmem: true,
                idle_skip: true,
                fpu_mode: JitFpuMode::Exact,
                mtvu: false,
                vulkan: false,
                vulkan_exact_blend: false,
            })
        );
        assert!(EeExecMode::from_flags(
            false, true, false, false, true, false, false, false, false, false, false
        )
        .is_err());
        assert!(EeExecMode::from_flags(
            false, true, false, false, false, true, false, false, false, false, false
        )
        .is_err());
        assert!(EeExecMode::from_flags(
            false, false, true, true, false, false, false, false, false, false, false
        )
        .is_err());
        assert!(EeExecMode::from_flags(
            true, false, false, false, false, true, false, false, false, false, true
        )
        .is_err());
        assert_eq!(
            EeExecMode::from_flags(
                true, false, false, false, true, false, false, false, false, true, false
            ),
            Ok(EeExecMode::Jit {
                fastmem: true,
                idle_skip: true,
                fpu_mode: JitFpuMode::Exact,
                mtvu: true,
                mtgs: true,
                vulkan: true,
                vulkan_exact_blend: false,
            })
        );
        #[cfg(feature = "vulkan")]
        {
            let vk_parsed = Args::try_parse_from([
                "ps2-autotest",
                "--diff-mtgs",
                "--mtvu",
                "--vulkan",
                "--vulkan-exact-blend",
            ])
            .expect("--diff-mtgs --mtvu --vulkan --vulkan-exact-blend should parse");
            assert!(vk_parsed.vulkan);
            assert!(vk_parsed.vulkan_exact_blend);
        }
        let bench_mtvu_parsed =
            Args::try_parse_from(["ps2-autotest", "--bench-mtvu", "--bench-runs", "1"])
                .expect("--bench-mtvu should parse");
        assert!(bench_mtvu_parsed.bench_mtvu);
        assert_eq!(bench_mtvu_parsed.bench_runs, 1);
        let bench_mtgs_parsed =
            Args::try_parse_from(["ps2-autotest", "--bench-mtgs", "--bench-runs", "2"])
                .expect("--bench-mtgs should parse");
        assert!(bench_mtgs_parsed.bench_mtgs);
        assert_eq!(bench_mtgs_parsed.bench_runs, 2);
        let rec_parsed = Args::try_parse_from([
            "ps2-autotest",
            "--boot-bios",
            "local/bios/SCPH-39001.BIN",
            "--record-gs",
            "local/osdsys.gs.zst",
        ])
        .expect("--record-gs should parse");
        assert_eq!(
            rec_parsed.record_gs,
            Some(PathBuf::from("local/osdsys.gs.zst"))
        );
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn runner_diff_jit_matches_interpreter_on_synthetic_elf() {
        let code = [
            0x3C08_1000, // lui $t0, 0x1000
            0x3508_F180, // ori $t0, $t0, 0xF180 (KPUTCHAR MMIO -> VEH trap under fastmem!)
            0x3409_004A, // ori $t1, $zero, 'J'
            0xA109_0000, // sb $t1, 0($t0)
            0x3409_0049, // ori $t1, $zero, 'I'
            0xA109_0000, // sb $t1, 0($t0)
            0x3409_0054, // ori $t1, $zero, 'T'
            0xA109_0000, // sb $t1, 0($t0)
            0x3409_000A, // ori $t1, $zero, '\n'
            0xA109_0000, // sb $t1, 0($t0)
            0x2404_0000, // addiu $a0, $zero, 0
            0x2403_0004, // addiu $v1, $zero, 0x04 (Exit)
            0x0000_000C, // syscall
        ];
        let elf = build_synthetic_mips_elf(0x0010_0000, &code, &[]);
        let interp = run_elf_bytes_detailed(
            &elf,
            1_000,
            false,
            false,
            false,
            JitFpuMode::Exact,
            false,
            false,
            false,
            false,
        )
        .expect("interp run");
        let jit_fast = run_elf_bytes_detailed(
            &elf,
            1_000,
            true,
            true,
            true,
            JitFpuMode::Exact,
            false,
            false,
            false,
            false,
        )
        .expect("jit fastmem run");
        let jit_nofast = run_elf_bytes_detailed(
            &elf,
            1_000,
            true,
            false,
            true,
            JitFpuMode::Exact,
            false,
            false,
            false,
            false,
        )
        .expect("jit no-fastmem run");
        let jit_mtvu = run_elf_bytes_detailed(
            &elf,
            1_000,
            true,
            true,
            true,
            JitFpuMode::Exact,
            true,
            false,
            false,
            false,
        )
        .expect("jit mtvu run");
        let jit_3thr = run_elf_bytes_detailed(
            &elf,
            1_000,
            true,
            true,
            true,
            JitFpuMode::Exact,
            true,
            true,
            false,
            false,
        )
        .expect("jit mtvu+mtgs run");

        assert_eq!(jit_fast.report.stdout, "JIT\n");
        assert_eq!(compare_ee_run_parity(&interp, &jit_fast), None);
        assert_eq!(compare_ee_run_parity(&interp, &jit_nofast), None);
        assert_eq!(compare_mtvu_elf_parity(&jit_fast, &jit_mtvu), None);
        assert_eq!(compare_mtgs_elf_parity(&jit_fast, &jit_3thr), None);
    }

    #[cfg(not(target_arch = "x86_64"))]
    #[test]
    fn runner_returns_typed_jit_unavailable_error_on_non_x86_64() {
        let code = [
            0x2404_0000, // addiu $a0, $zero, 0
            0x2403_0004, // addiu $v1, $zero, 0x04 (Exit)
            0x0000_000C, // syscall
        ];
        let elf = build_synthetic_mips_elf(0x0010_0000, &code, &[]);
        let err = run_elf_bytes_detailed(
            &elf,
            1_000,
            true,
            false,
            false,
            JitFpuMode::Exact,
            false,
            false,
            false,
            false,
        )
        .err()
        .expect("JIT run must fail cleanly on non-x86_64");
        assert!(matches!(
            err,
            ElfRunError::Jit(JitError::UnsupportedArchitecture)
        ));
        assert_eq!(err.to_string(), "JIT unavailable on this architecture");
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn synthetic_mtgs_bench_has_bit_exact_vram_parity() {
        let (elf, blobs) = build_synthetic_mtgs_bench_elf(2, 4, 256);
        let sync_res =
            execute_mtgs_bench_once(&elf, &blobs, true, JitFpuMode::Exact, false, false, false)
                .expect("sync mtgs bench run");
        let mtgs_res =
            execute_mtgs_bench_once(&elf, &blobs, true, JitFpuMode::Exact, true, false, false)
                .expect("async mtgs bench run");

        assert_eq!(sync_res.ee_checksum, mtgs_res.ee_checksum);
        assert_eq!(sync_res.gs_writes, mtgs_res.gs_writes);
        assert_eq!(sync_res.vram_hash, mtgs_res.vram_hash);
        assert_eq!(sync_res.surface_hash, mtgs_res.surface_hash);
        assert_eq!(sync_res.non_black_pixels, mtgs_res.non_black_pixels);
        assert!(mtgs_res.non_black_pixels > 10_000);
        assert_eq!(sync_res.frame_times_ms.len(), 2);
        assert_eq!(mtgs_res.frame_times_ms.len(), 2);
    }

    #[test]
    fn frame_percentiles_computes_exact_nearest_rank_p50_p99_p99_9() {
        assert_eq!(compute_frame_percentiles_ms(&[]), None);

        let single = compute_frame_percentiles_ms(&[12.5]).expect("single");
        assert_eq!(single.count, 1);
        assert_eq!(single.p50_ms, 12.5);
        assert_eq!(single.p99_ms, None);
        assert_eq!(single.p99_9_ms, None);
        let s_line = single.format_line("Frame MTGS  ");
        assert!(s_line.contains("P99=n/a"), "got {s_line}");
        assert!(s_line.contains("P99.9=n/a"), "got {s_line}");

        let n99: Vec<f64> = (1..=99).map(f64::from).collect();
        let p99 = compute_frame_percentiles_ms(&n99).expect("99");
        assert_eq!(p99.p99_ms, None);
        assert_eq!(p99.p99_9_ms, None);

        let mut hundred: Vec<f64> = (1..=100).map(f64::from).collect();
        hundred.reverse();
        let p100 = compute_frame_percentiles_ms(&hundred).expect("100");
        assert_eq!(p100.count, 100);
        assert_eq!(p100.min_ms, 1.0);
        assert_eq!(p100.p50_ms, 50.0);
        assert_eq!(p100.p99_ms, Some(99.0));
        assert_eq!(p100.p99_9_ms, None);
        assert_eq!(p100.max_ms, 100.0);
        let h_line = p100.format_line("Frame MTGS  ");
        assert!(h_line.contains("P99=99.000 ms"), "got {h_line}");
        assert!(h_line.contains("P99.9=n/a"), "got {h_line}");

        let thousand: Vec<f64> = (1..=1000).map(f64::from).collect();
        let p1000 = compute_frame_percentiles_ms(&thousand).expect("1000");
        assert_eq!(p1000.p50_ms, 500.0);
        assert_eq!(p1000.p99_ms, Some(990.0));
        assert_eq!(p1000.p99_9_ms, Some(999.0));
        let t_line = p1000.format_line("Frame MTGS  ");
        assert!(t_line.contains("P99=990.000 ms"), "got {t_line}");
        assert!(t_line.contains("P99.9=999.000 ms"), "got {t_line}");
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn synthetic_mtvu_bench_has_bit_exact_vram_and_vu1_parity() {
        let (elf, blobs) = build_synthetic_mtvu_bench_elf(1, 8, 256, 64);
        let sync_res = execute_mtvu_bench_once(&elf, &blobs, true, JitFpuMode::Exact, false)
            .expect("sync bench run");
        let mtvu_res = execute_mtvu_bench_once(&elf, &blobs, true, JitFpuMode::Exact, true)
            .expect("mtvu bench run");

        assert_eq!(sync_res.ee_checksum, mtvu_res.ee_checksum);
        assert_eq!(sync_res.gs_writes, mtvu_res.gs_writes);
        assert_eq!(sync_res.vram_pixels, mtvu_res.vram_pixels);
        assert_eq!(sync_res.vu1_out_qwc, mtvu_res.vu1_out_qwc);
        assert!(mtvu_res.vram_pixels.iter().any(|&px| px != 0));
        let st = mtvu_res.mtvu_stats.expect("MTVU stats");
        assert_eq!(st.xgkicks_sent, 8);
        assert!(st.vu1_telemetry.vu1_jit_cycles > 0);
    }

    #[test]
    fn resolve_tests_dir_handles_repo_root_and_direct_tests_dir() {
        let base = std::env::temp_dir().join(format!(
            "ps2_autotest_tests_dir_check_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&base);

        let repo_root = base.join("cloned_repo");
        let nested_tests = repo_root.join("tests");
        fs::create_dir_all(nested_tests.join("cpu")).expect("create nested tests/cpu dir");
        assert_eq!(resolve_tests_dir(&repo_root), nested_tests);
        assert_eq!(resolve_tests_dir(&nested_tests), nested_tests);

        let missing = base.join("missing");
        assert_eq!(resolve_tests_dir(&missing), missing);

        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn summarize_secs_and_formatting_work_for_odd_and_even_samples() {
        assert_eq!(summarize_secs(&[2.5, 1.5, 2.0]), (1.5, 2.0, 2.5));
        assert_eq!(summarize_secs(&[4.0, 1.0, 3.0, 2.0]), (1.0, 2.5, 4.0));
        assert_eq!(summarize_secs(&[]), (0.0, 0.0, 0.0));
        assert_eq!(format_commas(0), "0");
        assert_eq!(format_commas(114_447_792), "114,447,792");
    }

    #[test]
    fn write_rgb_png_encodes_synthetic_pcrtc_frame() {
        let mut gs = ps2_gs::GsState::new();
        // Configure minimal 4x2 PSMCT32 PCRTC circuit 1 with red pixel at (0,0).
        gs.vram
            .write_pixel_raw(ps2_gs::PixelFormat::Psmct32, 0, 1, 0, 0, 0x8000_00FF);
        gs.write_privileged_display(0x0000, 0x0000_00FF_0000_00A1); // PMODE: EN1=1, MMOD=1, SLBG=1, ALP=0xFF
        gs.write_privileged_display(0x0070, 0x0000_0000_0000_0200); // DISPFB1: FBP=0, FBW=1, PSM=0
        gs.write_privileged_display(0x0080, (1u64 << 44) | (3u64 << 32)); // DISPLAY1: DW=3 (4px), DH=1 (2px)
        let frame = gs
            .readout_pcrtc_frame(ps2_gs::VsyncField::Even)
            .expect("synthetic PCRTC frame should resolve");
        assert_eq!((frame.width, frame.height), (4, 2));

        let out_path = std::env::temp_dir().join(format!(
            "ps2_autotest_pcrtc_dump_{}.png",
            std::process::id()
        ));
        write_rgb_png(&out_path, frame.width, frame.height, &frame.rgb)
            .expect("PNG encode should succeed");
        let bytes = fs::read(&out_path).expect("PNG file should exist");
        assert_eq!(&bytes[0..8], &[137, b'P', b'N', b'G', 13, 10, 26, 10]);
        assert!(gs.is_pcrtc_active());
        gs.write_privileged_display(0x0000, 0); // PMODE = 0 (EN1=0, EN2=0)
        assert!(!gs.is_pcrtc_active());
        let _ = fs::remove_file(&out_path);
    }

    #[test]
    fn cli_accepts_boot_disc_trace_cdvd_guest_stop_and_emit_synthetic_iso() {
        let parsed = Args::try_parse_from([
            "ps2-autotest",
            "--boot-bios",
            "local/bios/SCPH-39001.BIN",
            "--boot-disc",
            "local/test_homebrew.iso",
            "--trace-cdvd",
            "--dump-hw-state",
            "--stop-on-guest-boot",
            "--stop-after-guest-vblanks",
            "3",
            "--steady-start-vblank",
            "60",
        ])
        .expect("parse --boot-disc flags");
        assert!(parsed.boot_bios.is_some());
        assert_eq!(
            parsed.boot_disc.as_deref(),
            Some(Path::new("local/test_homebrew.iso"))
        );
        assert!(parsed.trace_cdvd);
        assert!(parsed.dump_hw_state);
        assert!(parsed.stop_on_guest_boot);
        assert_eq!(parsed.stop_after_guest_vblanks, Some(3));
        assert_eq!(parsed.steady_start_vblank, Some(60));
        assert!(!parsed.fast_boot, "--fast-boot must default OFF");

        let fb_parsed = Args::try_parse_from([
            "ps2-autotest",
            "--boot-bios",
            "local/bios/SCPH-39001.BIN",
            "--boot-disc",
            "local/test_homebrew.iso",
            "--fast-boot",
        ])
        .expect("parse --fast-boot");
        assert!(!fb_parsed.dump_hw_state, "--dump-hw-state must default OFF");
        assert!(fb_parsed.fast_boot);

        // `validate_bios_for_fast_boot` must fail fast on non-PS2/truncated ROM images.
        assert!(ps2_core::bus::validate_bios_for_fast_boot(&[0u8; 64]).is_err());

        // Legacy `--disc` alias remains accepted.
        let alias = Args::try_parse_from([
            "ps2-autotest",
            "--boot-bios",
            "local/bios/scph10000.bin",
            "--disc",
            "local/game.chd",
        ])
        .expect("parse --disc alias");
        assert_eq!(
            alias.boot_disc.as_deref(),
            Some(Path::new("local/game.chd"))
        );

        let emit = Args::try_parse_from([
            "ps2-autotest",
            "--emit-synthetic-iso",
            "local/test_homebrew.iso",
            "--synthetic-boot-name",
            "SLUS_000.01",
        ])
        .expect("parse --emit-synthetic-iso");
        assert_eq!(
            emit.emit_synthetic_iso.as_deref(),
            Some(Path::new("local/test_homebrew.iso"))
        );
        assert_eq!(emit.synthetic_boot_name, "SLUS_000.01");

        let hash_log = Args::try_parse_from([
            "ps2-autotest",
            "--boot-bios",
            "local/bios/SCPH-39001.BIN",
            "--frame-hash-log",
            "local/test_hashes.tsv",
            "--pad-script",
            "local/test_pad.pad",
            "--trace-sif",
            "local/test_sif.log",
        ])
        .expect("parse --frame-hash-log, --pad-script, and --trace-sif");
        assert_eq!(
            hash_log.frame_hash_log.as_deref(),
            Some(Path::new("local/test_hashes.tsv"))
        );
        assert_eq!(
            hash_log.pad_script.as_deref(),
            Some(Path::new("local/test_pad.pad"))
        );
        assert_eq!(
            hash_log.trace_sif.as_deref(),
            Some(Path::new("local/test_sif.log"))
        );
        assert!(
            fb_parsed.trace_sif.is_none(),
            "--trace-sif must default OFF"
        );
    }

    #[test]
    fn frame_hash_logger_tracks_unique_hashes_transitions_and_inactive_rows() {
        let mut buf = Vec::new();
        let mut logger = FrameHashLogger::new(&mut buf).expect("create logger");

        logger
            .log_vblank(1, 0, 0, 1000, ps2_gs::VsyncField::Odd, None)
            .expect("log inactive");

        let frame_a = ps2_gs::PcrtFrame {
            width: 2,
            height: 1,
            rgb: vec![0, 0, 0, 10, 20, 30],
        };
        let frame_b = ps2_gs::PcrtFrame {
            width: 2,
            height: 1,
            rgb: vec![40, 50, 60, 10, 20, 30],
        };
        logger
            .log_vblank(2, 1, 1, 2000, ps2_gs::VsyncField::Even, Some(&frame_a))
            .expect("log a1");
        logger
            .log_vblank(3, 2, 2, 3000, ps2_gs::VsyncField::Odd, Some(&frame_a))
            .expect("log a2");
        logger
            .log_vblank(4, 3, 3, 4000, ps2_gs::VsyncField::Even, Some(&frame_b))
            .expect("log b1");
        logger
            .log_vblank(5, 4, 4, 5000, ps2_gs::VsyncField::Odd, Some(&frame_a))
            .expect("log a3");

        let summary = logger.finish().expect("finish logger");
        assert_eq!(summary.total_vblanks, 5);
        assert_eq!(summary.active_vblanks, 4);
        assert_eq!(summary.unique_hashes, 2);
        assert_eq!(summary.hash_transitions, 2);
        assert_eq!(summary.first_active_vblank, Some(2));
        assert_eq!(summary.last_active_hash, Some(frame_a.fnv1a64_rgb_hash()));

        let text = String::from_utf8(buf).expect("utf8");
        assert!(text.contains("1\t0\t0\t1000\tOdd\t0x0\t0\tinactive"));
        assert!(text.contains(&format!(
            "2\t1\t1\t2000\tEven\t2x1\t1\t0x{:016X}",
            frame_a.fnv1a64_rgb_hash()
        )));
        assert!(text.contains(
            "# summary: total_vblanks=5 active_vblanks=4 unique_hashes=2 hash_transitions=2"
        ));
    }

    #[test]
    fn guest_entry_watch_ignores_ps2logo_before_sector_read_and_latches_after_cdvd_read() {
        use std::io::Cursor;

        // Build a minimal ISO where BOOT2 ELF lives at LSN 260 and PS2LOGO shares 0x0010_0008.
        let mut raw = vec![0u8; 272 * 2048];
        raw[260 * 2048] = 0x7F;
        let setup_bus = |use_fastmem: bool| -> (EeCpuState, Bus) {
            let mut cpu = EeCpuState::new();
            let mut bus = if use_fastmem {
                Bus::new_with_vmem(VmemConfig {
                    enable_os_fastmem: true,
                })
            } else {
                Bus::new()
            };
            let img = ps2_cdvd::IsoImage::from_reader(Cursor::new(raw.clone())).expect("iso");
            bus.cdvd.attach_disc(Box::new(img));
            bus.cdvd.watch_lsn_range(260, 1);
            bus.watch_guest_entry_pc(0x0010_0008, true);

            // Code at 0x0010_0000 -> 0x0010_0008 (j 0x0010_1000) -> 0x0010_1000 (spin loop).
            bus.write32(0x0010_0000, 0x0000_0000);
            bus.write32(0x0010_0004, 0x0000_0000);
            bus.write32(
                0x0010_0008,
                0x0800_0000 | ((0x0010_1000 >> 2) & 0x03FF_FFFF),
            );
            bus.write32(0x0010_000C, 0x0000_0000);
            bus.write32(0x0010_1000, 0x1000_FFFF); // beq $zero, $zero, -1
            bus.write32(0x0010_1004, 0x0000_0000);
            cpu.pc = 0x0010_0000;
            cpu.next_pc = 0x0010_0004;
            (cpu, bus)
        };

        let trigger_cdvd_read = |bus: &mut Bus, lsn: u32| {
            for &b in &lsn.to_le_bytes() {
                bus.cdvd.write_reg(0x05, b).expect("lsn param");
            }
            for &b in &1u32.to_le_bytes() {
                bus.cdvd.write_reg(0x05, b).expect("cnt param");
            }
            bus.cdvd.write_reg(0x05, 0).expect("spindle");
            bus.cdvd.write_reg(0x05, 0).expect("mode");
            bus.cdvd.write_reg(0x05, 0).expect("pad");
            bus.cdvd.write_reg(0x04, 0x08).expect("ReadDvd");
            let _ = bus.cdvd.complete_pending_ncmd();
        };

        // Test both interpreter and (on x86_64) EeJit.
        let (mut cpu_i, mut bus_i) = setup_bus(false);
        // Stage 1: PS2LOGO executes at 0x0010_0008 while LSN 260 has NOT been read (only LSN 0..11 read).
        trigger_cdvd_read(&mut bus_i, 0);
        assert!(!bus_i.cdvd.watched_lsn_hit());
        cpu_i.run_batch(&mut bus_i, 64);
        assert!(
            !bus_i.guest_entry_triggered(),
            "PS2LOGO at 0x0010_0008 must not trigger guest_boot_detected before BOOT2 sector read"
        );
        // Stage 2: EELOAD reads BOOT2 at LSN 260 and jumps to 0x0010_0008, immediately branching to 0x0010_1000.
        trigger_cdvd_read(&mut bus_i, 260);
        assert!(bus_i.cdvd.watched_lsn_hit());
        cpu_i.pc = 0x0010_0000;
        cpu_i.next_pc = 0x0010_0004;
        cpu_i.in_delay_slot = false;
        cpu_i.run_batch(&mut bus_i, 64);
        assert!(bus_i.guest_entry_triggered());
        assert_eq!(bus_i.armed_guest_entry_pc(), None);

        #[cfg(target_arch = "x86_64")]
        {
            let (mut cpu_j, mut bus_j) = setup_bus(true);
            let mut jit = EeJit::new(JitConfig::default()).expect("EeJit");
            trigger_cdvd_read(&mut bus_j, 0);
            assert!(!bus_j.cdvd.watched_lsn_hit());
            jit.run_batch(&mut cpu_j, &mut bus_j, 64);
            assert!(
                !bus_j.guest_entry_triggered(),
                "EeJit PS2LOGO at 0x0010_0008 must not trigger guest_boot_detected before BOOT2 sector read"
            );
            trigger_cdvd_read(&mut bus_j, 260);
            assert!(bus_j.cdvd.watched_lsn_hit());
            cpu_j.pc = 0x0010_0000;
            cpu_j.next_pc = 0x0010_0004;
            cpu_j.in_delay_slot = false;
            jit.run_batch(&mut cpu_j, &mut bus_j, 64);
            assert!(
                bus_j.guest_entry_triggered(),
                "EeJit must latch exact guest entry at 0x0010_0008 even when batch finishes at 0x0010_1000"
            );
            assert_eq!(bus_j.armed_guest_entry_pc(), None);
        }
    }

    #[test]
    fn cli_gamedb_and_cycle_rate_precedence_and_mode_mapping() {
        use std::time::{SystemTime, UNIX_EPOCH};

        // Out-of-range --ee-cycle-rate is rejected by CLI parser.
        assert!(Args::try_parse_from(["ps2-autotest", "--ee-cycle-rate", "49"]).is_err());
        assert!(Args::try_parse_from(["ps2-autotest", "--ee-cycle-rate", "301"]).is_err());

        // Distinguish default ee_cycle_rate (None) from explicit --ee-cycle-rate 100 (Some(100)).
        let m_def = Args::command()
            .try_get_matches_from(["ps2-autotest", "--boot-bios", "local/bios/scph10000.bin"])
            .expect("parse default");
        let a_def = Args::from_arg_matches(&m_def).expect("args default");
        assert_eq!(
            extract_explicit_cli_overrides(&a_def, &m_def).ee_cycle_rate_pct,
            None
        );

        let m_exp = Args::command()
            .try_get_matches_from([
                "ps2-autotest",
                "--boot-bios",
                "local/bios/scph10000.bin",
                "--ee-cycle-rate",
                "100",
                "--no-idle-skip",
                "--jit-fast-fpu",
            ])
            .expect("parse explicit");
        let a_exp = Args::from_arg_matches(&m_exp).expect("args explicit");
        let exp_ov = extract_explicit_cli_overrides(&a_exp, &m_exp);
        assert_eq!(exp_ov.ee_cycle_rate_pct, Some(100));
        assert_eq!(exp_ov.idle_skip, Some(false));
        assert_eq!(exp_ov.jit_fpu_mode, Some(GameFpuMode::FastHostClamp));

        // End-to-end temp files: gamedb (serial + crc32) < config_dir/<SERIAL>.toml < CLI.
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos());
        let dir = std::env::temp_dir().join(format!(
            "ps2_autotest_gamedb_{}_{}",
            std::process::id(),
            nanos
        ));
        fs::create_dir_all(&dir).expect("create temp dir");
        let gamedb_path = dir.join("gamedb.toml");
        fs::write(
            &gamedb_path,
            r#"
[games."SLUS-21782"]
ee_cycle_rate_pct = 75
mtvu = true
mtgs = true
blend_accuracy = "exact_feedback"

[games."SLUS-21782".crc32."B2E0C1F3"]
ee_cycle_rate_pct = 125
"#,
        )
        .expect("write gamedb");
        let per_game_path = dir.join("SLUS-21782.toml");
        fs::write(&per_game_path, "ee_cycle_rate_pct = 150\nmtvu = false\n")
            .expect("write per-game file");

        let disc_meta = DiscBootMetadata {
            disc_type: ps2_cdvd::DiscType::Ps2Dvd,
            sector_count: 272,
            layer1_start_lsn: None,
            volume: None,
            system_cnf: Some(ps2_cdvd::SystemCnf {
                boot2: Some("cdrom0:\\SLUS_217.82;1".to_owned()),
                boot: None,
                ver: None,
                vmode: Some("NTSC".to_owned()),
                serial: Some("SLUS-21782".to_owned()),
            }),
            boot_elf_entry: None,
            boot_elf_crc32: Some(0xB2E0_C1F3),
            boot_elf_entry_pc: Some(0x0010_0008),
        };

        // Explicit CLI --ee-cycle-rate 100 overrides per-game 150 and gamedb 125/75.
        let sources = GameConfigSources {
            gamedb: Some(&gamedb_path),
            config_dir: Some(&dir),
            game_config: None,
            explicit_cli: GameOverrides {
                ee_cycle_rate_pct: Some(100),
                ..GameOverrides::default()
            },
        };
        let (resolved, found_pg) =
            resolve_session_game_config(&sources, Some(&disc_meta)).expect("resolve config");
        assert_eq!(found_pg.as_deref(), Some(per_game_path.as_path()));
        assert_eq!(resolved.ee_cycle_rate.pct(), 100);
        assert!(!resolved.mtvu);
        assert!(resolved.mtgs);
        assert_eq!(
            resolved.blend_accuracy,
            ps2_gs::BlendAccuracy::ExactFeedback
        );
        assert!(resolved.matched_gamedb_serial);
        assert!(resolved.matched_gamedb_crc32);
        assert!(resolved.applied_per_game_file);

        let mapped = apply_resolved_game_config_to_mode(
            EeExecMode::Jit {
                fastmem: true,
                idle_skip: true,
                fpu_mode: JitFpuMode::Exact,
                mtvu: false,
                mtgs: false,
                vulkan: true,
                vulkan_exact_blend: false,
            },
            &resolved,
        )
        .expect("map Jit mode");
        assert_eq!(
            mapped,
            EeExecMode::Jit {
                fastmem: true,
                idle_skip: true,
                fpu_mode: JitFpuMode::Exact,
                mtvu: false,
                mtgs: true,
                vulkan: true,
                vulkan_exact_blend: true,
            }
        );

        // Explicit --game-config takes precedence over --config-dir auto-lookup.
        let explicit_pg_path = dir.join("custom_override.toml");
        fs::write(
            &explicit_pg_path,
            "ee_cycle_rate_pct = 250\nidle_skip = false\n",
        )
        .expect("write explicit game-config");
        let explicit_sources = GameConfigSources {
            gamedb: Some(&gamedb_path),
            config_dir: Some(&dir),
            game_config: Some(&explicit_pg_path),
            explicit_cli: GameOverrides::default(),
        };
        let (exp_resolved, exp_pg) =
            resolve_session_game_config(&explicit_sources, Some(&disc_meta))
                .expect("resolve explicit game-config");
        assert_eq!(exp_pg.as_deref(), Some(explicit_pg_path.as_path()));
        assert_eq!(exp_resolved.ee_cycle_rate.pct(), 250);
        assert!(!exp_resolved.idle_skip);
        assert!(exp_resolved.mtvu);

        // --diff-jit must reject fast_host_clamp from GameDb/per-game config.
        let mut fast_resolved = resolved;
        fast_resolved.jit_fpu_mode = GameFpuMode::FastHostClamp;
        assert!(apply_resolved_game_config_to_mode(
            EeExecMode::DiffJit {
                fastmem: true,
                idle_skip: true,
            },
            &fast_resolved,
        )
        .is_err());

        let _ = fs::remove_dir_all(&dir);
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    #[ignore = "30-VBlank retail scph10000 BIOS parity (run with --release -- --ignored)"]
    fn scph10000_idle_poll_skip_matches_no_idle_skip_if_local_bios_present() {
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../local/bios/scph10000.bin");
        let Ok(bios_bytes) = fs::read(&path) else {
            return;
        };
        let companions = load_bios_companions(&path).ok();
        let run_one = |idle_skip: bool| {
            run_bios_boot_with_options(
                &bios_bytes,
                companions.as_ref(),
                None,
                Some(30),
                600_000_000,
                EeExecMode::Jit {
                    fastmem: true,
                    idle_skip,
                    fpu_mode: JitFpuMode::Exact,
                    mtvu: false,
                    mtgs: false,
                    vulkan: false,
                    vulkan_exact_blend: false,
                },
                BiosBootExtra::default(),
            )
            .expect("scph10000 30-VBlank boot should succeed")
        };

        let with_skip = run_one(true);
        let without_skip = run_one(false);

        assert_eq!(with_skip.stop_reason, without_skip.stop_reason);
        assert_eq!(with_skip.ee_cycles, without_skip.ee_cycles);
        assert_eq!(with_skip.iop_cycles, without_skip.iop_cycles);
        assert_eq!(with_skip.ee_pc, without_skip.ee_pc);
        assert_eq!(with_skip.ee_cop0_count, without_skip.ee_cop0_count);
        assert_eq!(with_skip.iop_pc, without_skip.iop_pc);
        assert_eq!(
            with_skip.bus.gs.internal_write_count,
            without_skip.bus.gs.internal_write_count
        );
        let skip_frame = with_skip.final_pcrtc_frame.as_ref().expect("skip frame");
        let noskip_frame = without_skip
            .final_pcrtc_frame
            .as_ref()
            .expect("no-skip frame");
        assert_eq!(
            (skip_frame.width, skip_frame.height),
            (noskip_frame.width, noskip_frame.height)
        );
        assert_eq!(
            fnv1a_bytes_u32(&skip_frame.rgb),
            fnv1a_bytes_u32(&noskip_frame.rgb),
            "scph10000 PCRTC framebuffer hash must be bit-identical with vs without idle skip"
        );
        let skip_cycles = with_skip.jit_stats.map_or(0, |s| s.idle_skip_cycles);
        let noskip_cycles = without_skip.jit_stats.map_or(0, |s| s.idle_skip_cycles);
        assert_eq!(noskip_cycles, 0);
        assert!(
            skip_cycles > 0,
            "expected scph10000 idle-poll fast-forward to trigger (got idle_skip_cycles=0)"
        );
    }

    #[test]
    fn format_mtgs_stats_line_surfaces_tex_rt_reasons_breakdown() {
        let st = MtgsStats {
            backend_kind_is_vulkan: true,
            gs_telemetry: ps2_gs::GsBackendTelemetry {
                cpu_rt_readbacks: 21,
                cpu_rb_reasons: ps2_gs::CpuReadbackBreakdown {
                    tex_in_rt: 21,
                    ..Default::default()
                },
                tex_in_rt_reasons: ps2_gs::TexInRtBreakdown {
                    fmt_mismatch: 1,
                    subpage_tbp: 2,
                    different_fbp: 3,
                    bw_mismatch: 4,
                    dim_exceeds_rt: 5,
                    partial_owner: 6,
                },
                ..Default::default()
            },
            ..Default::default()
        };
        let line = format_mtgs_stats_line(&st);
        assert!(
            line.contains("tex_rt_reasons=[fmt=1, subpage=2, diff_fbp=3, bw=4, dim=5, partial=6]"),
            "missing tex_rt_reasons breakdown in VK-GS line: {line}"
        );
    }

    #[test]
    fn cli_accepts_and_bounds_record_gs_window_flags() {
        let parsed = Args::try_parse_from([
            "ps2-autotest",
            "--boot-bios",
            "local/bios/SCPH-39001_BIOS_V7_USA_160.BIN",
            "--record-gs",
            "local/win.gs.zst",
            "--record-gs-start-vblank",
            "195",
            "--record-gs-frames",
            "60",
        ])
        .expect("mid-run record-gs CLI flags parse");
        assert_eq!(parsed.record_gs_start_vblank, 195);
        assert_eq!(parsed.record_gs_frames, Some(60));

        // Exact bounds 1 and 10,000 accepted; 0 and 10,001 rejected.
        assert!(Args::try_parse_from([
            "ps2-autotest",
            "--record-gs",
            "local/a.gs",
            "--record-gs-frames",
            "1"
        ])
        .is_ok());
        assert!(Args::try_parse_from([
            "ps2-autotest",
            "--record-gs",
            "local/a.gs",
            "--record-gs-frames",
            "10000"
        ])
        .is_ok());
        assert!(Args::try_parse_from([
            "ps2-autotest",
            "--record-gs",
            "local/a.gs",
            "--record-gs-frames",
            "0"
        ])
        .is_err());
        assert!(Args::try_parse_from([
            "ps2-autotest",
            "--record-gs",
            "local/a.gs",
            "--record-gs-frames",
            "10001"
        ])
        .is_err());
    }

    #[test]
    fn synthetic_multi_frame_mid_run_gs_capture_matches_full_capture_bit_identically() {
        use std::io::Cursor;
        use std::sync::{Arc, Mutex};

        #[derive(Clone, Default)]
        struct SharedBuf(Arc<Mutex<Vec<u8>>>);
        impl std::io::Write for SharedBuf {
            fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
                self.0.lock().expect("lock").extend_from_slice(buf);
                Ok(buf.len())
            }
            fn flush(&mut self) -> std::io::Result<()> {
                Ok(())
            }
        }

        // Helper: build PACKED A+D GIFtag (`NLOOP = n, EOP = 1, PRE = pre, PRIM = prim, REGS = 0xE`).
        let ad_tag = |nloop: u16, pre: bool, prim: u16| -> ps2_common::Reg128 {
            let lo = u64::from(nloop & 0x7FFF)
                | (1u64 << 15)
                | (u64::from(pre) << 46)
                | (u64::from(prim & 0x7FF) << 47)
                | (1u64 << 60);
            ps2_common::Reg128::from_u64_pair(lo, 0xE)
        };
        let ad_qwc = |reg: u8, data: u64| -> ps2_common::Reg128 {
            ps2_common::Reg128::from_u64_pair(data, u64::from(reg))
        };

        let run_synthetic_frames = |schedule: Option<(u64, Option<u32>)>| -> (
            Bus,
            Option<Vec<u8>>,
            Option<ps2_core::gs_dump::GsDumpRecordStats>,
        ) {
            let mut bus = Bus::new();
            let sink = schedule.map(|_| SharedBuf::default());
            if let (Some((start_vb, max_frames)), Some(ref s)) = (schedule, &sink) {
                bus.schedule_gs_recorder(Box::new(s.clone()), 0xCAFE_BABE, start_vb, max_frames)
                    .expect("schedule recorder");
            }

            // Configure PCRTC 64x64 PSMCT32 scanout at FBP=0, FBW=1 (`DISPFB2`/`DISPLAY2`, `PMODE EN2=1`).
            bus.gs.write64(0x1200_0000, 0x0000_0000_0000_0002); // PMODE EN2=1
            bus.gs.write64(0x1200_0090, 1u64 << 9); // DISPFB2 FBP=0, FBW=1, PSMCT32
            let display2 = (63u64 << 32) | (63u64 << 44); // DW=63 (64px), DH=63 (64px)
            bus.gs.write64(0x1200_00A0, display2);

            // Frame 0 setup: upload a 4x4 PSMT8 texture at block 256 and a PSMCT32 CSM1 CLUT at block 320.
            let tbp0_blocks = 256u32;
            let cbp_blocks = 320u32;
            let push_and_drain = |bus: &mut Bus, qwcs: &[ps2_common::Reg128]| {
                for &q in qwcs {
                    bus.write128(0x1000_6000, q);
                }
                let mut guard = 0usize;
                while !bus.gif.is_all_paths_idle() && guard < 4096 {
                    bus.step_timers(4);
                    guard += 1;
                }
                assert!(bus.gif.is_all_paths_idle());
            };

            // Upload 4x4 PSMT8 texels (16 bytes = 1 QWC IMAGE) via TRXDIR=0.
            push_and_drain(
                &mut bus,
                &[
                    ad_tag(4, false, 0),
                    ad_qwc(
                        ps2_gs::gs_reg::BITBLTBUF,
                        (u64::from(tbp0_blocks) << 32)
                            | (1u64 << 48)
                            | ((ps2_gs::PixelFormat::Psmt8 as u64) << 56),
                    ),
                    ad_qwc(ps2_gs::gs_reg::TRXPOS, 0),
                    ad_qwc(ps2_gs::gs_reg::TRXREG, 4 | (4u64 << 32)),
                    ad_qwc(ps2_gs::gs_reg::TRXDIR, 0),
                ],
            );
            let img_tag_1qwc =
                ps2_common::Reg128::from_u64_pair(1 | (1u64 << 15) | (2u64 << 58), 0);
            push_and_drain(
                &mut bus,
                &[
                    img_tag_1qwc,
                    ps2_common::Reg128::from_u64_pair(0x0706_0504_0302_0100, 0x0F0E_0D0C_0B0A_0908),
                ],
            );

            // Upload 16x1 PSMCT32 CLUT entries (64 bytes = 4 QWCs IMAGE) at cbp_blocks via TRXDIR=0.
            push_and_drain(
                &mut bus,
                &[
                    ad_tag(4, false, 0),
                    ad_qwc(
                        ps2_gs::gs_reg::BITBLTBUF,
                        (u64::from(cbp_blocks) << 32) | (1u64 << 48),
                    ),
                    ad_qwc(ps2_gs::gs_reg::TRXPOS, 0),
                    ad_qwc(ps2_gs::gs_reg::TRXREG, 16 | (1u64 << 32)),
                    ad_qwc(ps2_gs::gs_reg::TRXDIR, 0),
                ],
            );
            let img_tag_4qwc =
                ps2_common::Reg128::from_u64_pair(4 | (1u64 << 15) | (2u64 << 58), 0);
            push_and_drain(
                &mut bus,
                &[
                    img_tag_4qwc,
                    ps2_common::Reg128::from_u64_pair(0x8020_40FF_8010_FF20, 0x80FF_3010_8040_80C0),
                    ps2_common::Reg128::from_u64_pair(0x80F0_8010_8010_F080, 0x8080_10F0_80E0_E020),
                    ps2_common::Reg128::from_u64_pair(0x8020_E0E0_80E0_20E0, 0x8060_A0E0_80A0_60E0),
                    ps2_common::Reg128::from_u64_pair(0x80C0_C0C0_8030_90F0, 0x80F0_9030_8050_D070),
                ],
            );

            // Configure FRAME_1, SCISSOR_1, TEST_1, load CLUT (CLD=2), then switch TEX0_1 to CLD=0
            // so frames 1..5 rely on CLUT cache hydration across the mid-run boundary!
            let base_tex0 = u64::from(tbp0_blocks)
                    | (1u64 << 14)
                    | ((ps2_gs::PixelFormat::Psmt8 as u64) << 20)
                    | (2u64 << 26) // TW = 4
                    | (2u64 << 30) // TH = 4
                    | (1u64 << 34) // TCC = RGBA
                    | (1u64 << 35) // TFX = DECAL
                    | (u64::from(cbp_blocks) << 37);
            push_and_drain(
                &mut bus,
                &[
                    ad_tag(6, false, 0),
                    ad_qwc(ps2_gs::gs_reg::PRMODECONT, 1),
                    ad_qwc(ps2_gs::gs_reg::FRAME_1, 1u64 << 16),
                    ad_qwc(ps2_gs::gs_reg::SCISSOR_1, (63u64 << 16) | (63u64 << 48)),
                    ad_qwc(ps2_gs::gs_reg::TEST_1, 0x0003_0000),
                    ad_qwc(ps2_gs::gs_reg::TEX0_1, base_tex0 | (2u64 << 61)),
                    ad_qwc(ps2_gs::gs_reg::TEX0_1, base_tex0), // CLD = 0
                ],
            );

            // Drive 6 VBlanks: each frame clears with a varying color, draws an animated CLD=0
            // textured Sprite, updates BGCOLOR, and ends with a TriangleStrip (queue_len==2!).
            for frame_idx in 0u64..6 {
                let bg_r = (frame_idx * 37) & 0xFF;
                let bg_g = (frame_idx * 53 + 20) & 0xFF;
                let bg_b = (frame_idx * 71 + 40) & 0xFF;
                bus.gs
                    .write64(0x1200_00E0, bg_r | (bg_g << 8) | (bg_b << 16));

                // Clear 64x64 framebuffer with flat Sprite (PRE=1, PRIM=6).
                let clear_col = 0x8000_0000 | (bg_b << 16) | (bg_g << 8) | bg_r;
                push_and_drain(
                    &mut bus,
                    &[
                        ad_tag(3, true, 6),
                        ad_qwc(ps2_gs::gs_reg::RGBAQ, 0x3F80_0000_0000_0000 | clear_col),
                        ad_qwc(ps2_gs::gs_reg::XYZ2, 0),
                        ad_qwc(ps2_gs::gs_reg::XYZ2, (64u64 << 4) | ((64u64 << 4) << 16)),
                    ],
                );

                // Draw animated CLUT-textured Sprite WITHOUT rewriting TEX0_1 (relies on CLUT hydration!).
                let sx = (4 + frame_idx * 6) << 4;
                let sy = (6 + frame_idx * 4) << 4;
                let ex = sx + (16 << 4);
                let ey = sy + (16 << 4);
                push_and_drain(
                    &mut bus,
                    &[
                        ad_tag(4, true, 6 | (1 << 4) | (1 << 8)), // Sprite + TME + FST
                        ad_qwc(ps2_gs::gs_reg::UV, 0),
                        ad_qwc(ps2_gs::gs_reg::XYZ2, sx | (sy << 16)),
                        ad_qwc(ps2_gs::gs_reg::UV, (4u64 << 4) | ((4u64 << 4) << 16)),
                        ad_qwc(ps2_gs::gs_reg::XYZ2, ex | (ey << 16)),
                    ],
                );

                // End frame with a TriangleStrip (`PRE=1, PRIM=4`) so `queue_len == 2` across VBlank!
                let tx = (28 + frame_idx * 3) << 4;
                let ty = (24 + frame_idx * 2) << 4;
                let tri_col = 0x8000_0000 | (((200 - frame_idx * 20) & 0xFF) << 16) | 0x0000_40E0;
                push_and_drain(
                    &mut bus,
                    &[
                        ad_tag(5, true, 4), // TriangleStrip
                        ad_qwc(ps2_gs::gs_reg::RGBAQ, 0x3F80_0000_0000_0000 | tri_col),
                        ad_qwc(ps2_gs::gs_reg::XYZ2, tx | (ty << 16)),
                        ad_qwc(ps2_gs::gs_reg::XYZ2, (tx + (16 << 4)) | (ty << 16)),
                        ad_qwc(ps2_gs::gs_reg::XYZ2, tx | ((ty + (16 << 4)) << 16)),
                        ad_qwc(
                            ps2_gs::gs_reg::XYZ2,
                            (tx + (16 << 4)) | ((ty + (16 << 4)) << 16),
                        ),
                    ],
                );

                // Advance to next VBlank.
                let target_vb = bus.gs.vblank_count + 1;
                let mut steps = 0usize;
                while bus.gs.vblank_count < target_vb && steps < 2_000_000 {
                    bus.step_timers(4096);
                    steps += 1;
                }
                assert_eq!(bus.gs.vblank_count, target_vb);
            }

            let stats = bus
                .finish_gs_recorder()
                .map(|r| r.expect("finish gs recorder"));
            let bytes = sink.map(|s| s.0.lock().expect("lock").clone());
            (bus, bytes, stats)
        };

        let (base_bus, _, _) = run_synthetic_frames(None);
        let (full_bus, full_bytes, full_stats) = run_synthetic_frames(Some((0, None)));
        let (win_bus, win_bytes, win_stats) = run_synthetic_frames(Some((2, Some(3))));

        // Zero guest-cycle / GS-state perturbation invariant across all 3 runs!
        assert_eq!(
            full_bus.scheduler.current_ee_cycle,
            base_bus.scheduler.current_ee_cycle
        );
        assert_eq!(
            win_bus.scheduler.current_ee_cycle,
            base_bus.scheduler.current_ee_cycle
        );
        assert_eq!(
            full_bus.gs.internal_write_count,
            base_bus.gs.internal_write_count
        );
        assert_eq!(
            win_bus.gs.internal_write_count,
            base_bus.gs.internal_write_count
        );
        assert_eq!(full_bus.gs.core.vram, base_bus.gs.core.vram);
        assert_eq!(win_bus.gs.core.vram, base_bus.gs.core.vram);

        let f_st = full_stats.expect("full stats");
        let w_st = win_stats.expect("win stats");
        assert_eq!(f_st.vsync_opcodes, 6);
        assert_eq!(w_st.requested_start_vblank, 2);
        assert_eq!(w_st.actual_start_vblank, 2);
        assert_eq!(w_st.vsync_opcodes, 3);
        assert!(w_st.completed_frame_limit);

        let full_replay = ps2_gs_runner::gs_dump::replay_gs_reader(
            Cursor::new(full_bytes.expect("full bytes")),
            None,
        )
        .expect("replay full");
        let win_replay = ps2_gs_runner::gs_dump::replay_gs_reader(
            Cursor::new(win_bytes.expect("win bytes")),
            None,
        )
        .expect("replay win");

        assert_eq!(full_replay.frames.len(), 6);
        assert_eq!(win_replay.frames.len(), 3);
        // Ensure frames are non-trivial and change across the captured window.
        assert_ne!(
            win_replay.frames[0].frame.rgb,
            win_replay.frames[1].frame.rgb
        );
        assert_ne!(
            win_replay.frames[1].frame.rgb,
            win_replay.frames[2].frame.rgb
        );

        for i in 0..3 {
            let expected = &full_replay.frames[2 + i];
            let actual = &win_replay.frames[i];
            assert_eq!(
                actual.field, expected.field,
                "field mismatch at win frame {i}"
            );
            assert_eq!(
                (actual.frame.width, actual.frame.height),
                (expected.frame.width, expected.frame.height),
                "dimension mismatch at win frame {i}"
            );
            let diff_px = actual
                .frame
                .rgb
                .as_chunks::<3>()
                .0
                .iter()
                .zip(expected.frame.rgb.as_chunks::<3>().0.iter())
                .filter(|(a, b)| a != b)
                .count();
            assert_eq!(
                diff_px,
                0,
                "windowed frame {i} must match full frame {} bit-identically (0 diff pixels)",
                2 + i
            );
        }
    }
}

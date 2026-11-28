//! EE -> GIF -> GS ELF round-trip verification for GS Render Gate fixtures (`Phase 2b Step 2.5`).
//!
//! Emits a standalone R5900 ELF32 via `ps2_gs_runner::elf_emit` for each `.gsp` script, executes
//! it through `EeCpuState` + `Bus` + `GifUnit` (`PATH3 GIF_FIFO`) + `GsState` without syscalls,
//! and asserts 100% bit-for-bit agreement with direct `ps2_gs::execute_gsp_script` replay.

use std::fs;
use std::path::{Path, PathBuf};

use ps2_core::bus::Bus;
use ps2_core::ee::{EeCpuState, EeHleState, HleStepResult};
use ps2_core::load_elf32;
use ps2_gs::{execute_gsp_script, parse_gsp_script, GsState, GspCommand};
use ps2_gs_runner::elf_emit::{
    build_elf_from_gsp, DisplaySetupRegs, ELF_ENTRY_VADDR, R5900_SPIN_BEQ,
};
use ps2_gs_runner::{encode_framebuffer_png, infer_rect_from_state, DumpRect};

/// Frozen 9 Step-2 GS Render Gate fixture list (probe scripts stay outside until Step 4).
pub const FROZEN_GS_ELF_SUITES: [(&str, &str); 9] = [
    (
        "gs_render/01_host_to_local_psmct32",
        "01_host_to_local_psmct32.gsp",
    ),
    ("gs_render/02_swizzle_t8_t4_24", "02_swizzle_t8_t4_24.gsp"),
    (
        "gs_render/03_local_to_local_dir",
        "03_local_to_local_dir.gsp",
    ),
    ("gs_render/04_sprite_flat", "04_sprite_flat.gsp"),
    ("gs_render/05_triangle_flat", "05_triangle_flat.gsp"),
    ("gs_render/06_triangle_gouraud", "06_triangle_gouraud.gsp"),
    ("gs_render/07_ztest_overlap", "07_ztest_overlap.gsp"),
    ("gs_render/08_scissor_clip", "08_scissor_clip.gsp"),
    (
        "gs_render/09_fbmsk_psm16_24_adc",
        "09_fbmsk_psm16_24_adc.gsp",
    ),
];

/// Step 3a nearest-texturing GS Render Gate fixtures (`10..=16`).
pub const STEP3A_GS_ELF_SUITES: [(&str, &str); 7] = [
    (
        "gs_render/10_tex_psmct32_uv_modulate",
        "10_tex_psmct32_uv_modulate.gsp",
    ),
    (
        "gs_render/11_tex_psmt8_csm1_swizzle",
        "11_tex_psmt8_csm1_swizzle.gsp",
    ),
    ("gs_render/12_tex_psmt4hl_hh", "12_tex_psmt4hl_hh.gsp"),
    ("gs_render/13_tex_clamp_modes", "13_tex_clamp_modes.gsp"),
    (
        "gs_render/14_tex_texa_aem_csm2_cld",
        "14_tex_texa_aem_csm2_cld.gsp",
    ),
    (
        "gs_render/15_tex_stq_perspective",
        "15_tex_stq_perspective.gsp",
    ),
    ("gs_render/16_tex_tfx_tcc", "16_tex_tfx_tcc.gsp"),
];

/// Step 3b per-fragment pipeline GS Render Gate fixtures (`17..=20`).
pub const STEP3B_GS_ELF_SUITES: [(&str, &str); 4] = [
    (
        "gs_render/17_alpha_blend_colclamp",
        "17_alpha_blend_colclamp.gsp",
    ),
    (
        "gs_render/18_alpha_test_date_fba",
        "18_alpha_test_date_fba.gsp",
    ),
    (
        "gs_render/19_fog_dither_scanmsk",
        "19_fog_dither_scanmsk.gsp",
    ),
    (
        "gs_render/20_tex_blend_fog_combo",
        "20_tex_blend_fog_combo.gsp",
    ),
];

/// Step 3c bilinear, mipmapping, and `AA1` GS Render Gate fixtures (`21..=22`).
pub const STEP3C_GS_ELF_SUITES: [(&str, &str); 2] = [
    (
        "gs_render/21_tex_bilinear_clamp",
        "21_tex_bilinear_clamp.gsp",
    ),
    ("gs_render/22_tex_mipmap_lod", "22_tex_mipmap_lod.gsp"),
];

const MAX_ELF_IDLE_CYCLES: u64 = 5_000_000;

fn gs_render_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/gs_render")
}

/// Boot `elf_bytes` on a fresh EE + Bus + GIF + GS machine until it reaches the stub spin loop
/// and the GIF `PATH3` FIFO & all active GS paths are completely drained.
pub fn run_gsp_elf_until_idle(elf_bytes: &[u8], max_cycles: u64) -> Result<(GsState, u64), String> {
    let mut cpu = EeCpuState::new();
    let mut bus = Bus::new();
    let mut hle = EeHleState::new();

    load_elf32(elf_bytes, &mut cpu, &mut bus).map_err(|e| format!("ELF load failed: {e}"))?;

    for cycles in 1..=max_cycles {
        match cpu.step_hle(&mut bus, &mut hle) {
            HleStepResult::Continue => {}
            HleStepResult::Exited(code) => {
                return Err(format!("unexpected syscall exit({code}) at cycle {cycles}"));
            }
            HleStepResult::UnimplementedSyscall { pc, syscall } => {
                return Err(format!(
                    "unexpected syscall {syscall} at pc={pc:#010X}, cycle={cycles}"
                ));
            }
            HleStepResult::UnimplementedInstruction {
                pc,
                instr,
                category,
            } => {
                return Err(format!(
                    "unimplemented {category:?} instr {instr:#010X} at pc={pc:#010X}, cycle={cycles}"
                ));
            }
            HleStepResult::UnimplementedDmaTransfer(info) => {
                return Err(format!(
                    "unexpected DMAC transfer {info:?} at cycle {cycles}"
                ));
            }
        }

        if let Some(mmio_err) = bus.pending_ee_mmio_error.take() {
            return Err(format!("EE MMIO error at cycle {cycles}: {mmio_err:?}"));
        }

        let at_spin = cpu.pc >= ELF_ENTRY_VADDR && bus.read32(cpu.pc) == R5900_SPIN_BEQ;
        let gif_drained = bus.gif.path3_fifo_len() == 0
            && !bus.gif.can_step(&bus.gs)
            && !bus.gif.is_any_path_busy();
        if at_spin && gif_drained {
            return Ok((bus.gs.core.clone(), cycles));
        }
    }

    Err(format!(
        "timed out after {max_cycles} EE cycles waiting for ELF spin + GIF drain (pc={:#010X}, fqc={}, active={})",
        cpu.pc,
        bus.gif.path3_fifo_len(),
        bus.gif.is_any_path_busy()
    ))
}

fn priv_displays_equal(lhs: &GsState, rhs: &GsState) -> Result<(), String> {
    let a = &lhs.regs.priv_display;
    let b = &rhs.regs.priv_display;
    if a.pmode != b.pmode {
        return Err(format!(
            "PMODE mismatch: direct={:#018X} elf={:#018X}",
            a.pmode.0, b.pmode.0
        ));
    }
    if a.smode1 != b.smode1 {
        return Err(format!(
            "SMODE1 mismatch: direct={:#018X} elf={:#018X}",
            a.smode1, b.smode1
        ));
    }
    if a.smode2 != b.smode2 {
        return Err(format!(
            "SMODE2 mismatch: direct={:#018X} elf={:#018X}",
            a.smode2.0, b.smode2.0
        ));
    }
    if a.dispfb1 != b.dispfb1 {
        return Err(format!(
            "DISPFB1 mismatch: direct={:#018X} elf={:#018X}",
            a.dispfb1.0, b.dispfb1.0
        ));
    }
    if a.display1 != b.display1 {
        return Err(format!(
            "DISPLAY1 mismatch: direct={:#018X} elf={:#018X}",
            a.display1.0, b.display1.0
        ));
    }
    if a.dispfb2 != b.dispfb2 {
        return Err(format!(
            "DISPFB2 mismatch: direct={:#018X} elf={:#018X}",
            a.dispfb2.0, b.dispfb2.0
        ));
    }
    if a.display2 != b.display2 {
        return Err(format!(
            "DISPLAY2 mismatch: direct={:#018X} elf={:#018X}",
            a.display2.0, b.display2.0
        ));
    }
    if a.bgcolor != b.bgcolor {
        return Err(format!(
            "BGCOLOR mismatch: direct={:#018X} elf={:#018X}",
            a.bgcolor.0, b.bgcolor.0
        ));
    }
    Ok(())
}

/// Emit an ELF for `gsp_path`, run it on `EE -> GIF -> GS`, and verify exact parity with direct `.gsp` replay.
pub fn verify_gsp_elf_roundtrip(name: &str, gsp_path: &Path) -> Result<u64, String> {
    let src = fs::read_to_string(gsp_path)
        .map_err(|e| format!("failed to read {}: {e}", gsp_path.display()))?;
    let cmds = parse_gsp_script(&src)
        .map_err(|e| format!("failed to parse {}: {e}", gsp_path.display()))?;

    let mut direct_gs = GsState::new();
    let hint = execute_gsp_script(&mut direct_gs, &src)
        .map_err(|e| format!("direct replay error in {name}: {e}"))?;
    let rect: DumpRect = hint
        .map(Into::into)
        .or_else(|| infer_rect_from_state(&direct_gs))
        .ok_or_else(|| format!("missing surface hint or FRAME_1/SCISSOR_1 in {name}"))?;

    // Compute exact expected privileged display registers: CRT setup defaults + any script `priv` overrides.
    let mut expected_display_gs = GsState::new();
    let surface_hint = rect.into();
    DisplaySetupRegs::from_surface(&surface_hint).apply_to_gs(&mut expected_display_gs);
    for &cmd in &cmds {
        if let GspCommand::PrivilegedReg { offset, data } = cmd {
            expected_display_gs.write_privileged_display(offset, data);
        }
    }

    let elf = build_elf_from_gsp(&cmds, &surface_hint)
        .map_err(|e| format!("ELF build failed for {name}: {e}"))?;
    let (elf_gs, cycles) = run_gsp_elf_until_idle(&elf.bytes, MAX_ELF_IDLE_CYCLES)?;

    priv_displays_equal(&expected_display_gs, &elf_gs)?;

    if direct_gs.vram != elf_gs.vram {
        for y in 0..rect.height {
            for x in 0..rect.width {
                let d = direct_gs
                    .vram
                    .read_pixel_raw(rect.format, rect.bp_blocks, rect.bw, x, y);
                let e = elf_gs
                    .vram
                    .read_pixel_raw(rect.format, rect.bp_blocks, rect.bw, x, y);
                if d != e {
                    return Err(format!(
                        "{name}: first VRAM diff at ({x},{y}): direct={d:#010X} elf={e:#010X}"
                    ));
                }
            }
        }
        return Err(format!(
            "{name}: 4 MB VRAM differs outside primary surface rectangle"
        ));
    }

    let mut direct_png = Vec::new();
    encode_framebuffer_png(&direct_gs, rect, true, 1, &mut direct_png, "direct")
        .map_err(|e| format!("PNG encode direct {name}: {e}"))?;
    let mut elf_png = Vec::new();
    encode_framebuffer_png(&elf_gs, rect, true, 1, &mut elf_png, "elf")
        .map_err(|e| format!("PNG encode elf {name}: {e}"))?;
    if direct_png != elf_png {
        return Err(format!(
            "{name}: encoded RGBA PNG bytes differ between direct and ELF replay"
        ));
    }

    Ok(cycles)
}

/// Run EE -> GIF -> GS ELF self-check across Step 2 (`01..=09`), Step 3a (`10..=16`), Step 3b (`17..=20`), and Step 3c (`21..=22`) GS gate suites.
pub fn run_gs_elf_gate() -> (usize, Vec<(&'static str, String)>) {
    let base_dir = gs_render_dir();
    let total = FROZEN_GS_ELF_SUITES.len()
        + STEP3A_GS_ELF_SUITES.len()
        + STEP3B_GS_ELF_SUITES.len()
        + STEP3C_GS_ELF_SUITES.len();
    let mut passed = 0usize;
    let mut failures = Vec::new();

    println!("\n|  # | GS ELF Self-Check (EE->GIF->GS)    | Status   |    Cycles |");
    println!("|---:|:-----------------------------------|:---------|----------:|");
    for (idx, &(name, rel_path)) in FROZEN_GS_ELF_SUITES
        .iter()
        .chain(STEP3A_GS_ELF_SUITES.iter())
        .chain(STEP3B_GS_ELF_SUITES.iter())
        .chain(STEP3C_GS_ELF_SUITES.iter())
        .enumerate()
    {
        let path = base_dir.join(rel_path);
        match verify_gsp_elf_roundtrip(name, &path) {
            Ok(cycles) => {
                passed += 1;
                println!("| {:>2} | {name:<34} | PASS     | {:>9} |", idx + 1, cycles);
            }
            Err(reason) => {
                println!("| {:>2} | {name:<34} | FAIL     |         - |", idx + 1);
                failures.push((name, reason));
            }
        }
    }
    println!(
        "\n=== GS ELF SELF-CHECK GATE: {passed}/{total} PASSED, {} FAILED ===",
        failures.len()
    );
    (passed, failures)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gs_render_elf_roundtrip_matches_direct_replay() {
        let base_dir = gs_render_dir();
        for &(name, rel_path) in &FROZEN_GS_ELF_SUITES {
            let path = base_dir.join(rel_path);
            let cycles = verify_gsp_elf_roundtrip(name, &path)
                .unwrap_or_else(|e| panic!("ELF self-check failed for {name}: {e}"));
            assert!(cycles > 0, "{name} executed zero cycles");
        }
    }

    #[test]
    fn subpixel_probe_elf_roundtrip_matches_direct_replay() {
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/gs_probes/10_subpixel_probe.gsp");
        let cycles = verify_gsp_elf_roundtrip("gs_probes/10_subpixel_probe", &path)
            .expect("10_subpixel_probe ELF round-trip");
        assert!(cycles > 0);

        let src = fs::read_to_string(&path).expect("read probe");
        let mut gs = GsState::new();
        execute_gsp_script(&mut gs, &src).expect("execute probe");
        let px = |x, y| {
            gs.vram
                .read_pixel_raw(ps2_gs::PixelFormat::Psmct32, 0, 5, x, y)
        };
        // Point snaps (P0..P6) under IntegerCenter half-up:
        assert_eq!(px(20, 20), 0x8040_40FF, "P0 (20.0, 20.0)");
        assert_eq!(px(36, 20), 0x8040_FF40, "P1 (36.4375, 20.0)");
        assert_eq!(px(53, 20), 0x80FF_8040, "P2 (52.5, 20.0)");
        assert_eq!(px(69, 20), 0x8040_FFFF, "P3 (68.5625, 20.0)");
        assert_eq!(px(36, 40), 0x80FF_FF40, "P4 (36.0, 40.4375)");
        assert_eq!(px(52, 41), 0x80FF_40FF, "P5 (52.0, 40.5)");
        assert_eq!(px(68, 41), 0x8040_A0FF, "P6 (68.0, 40.5625)");
        // Half-open line endpoints omitted (matches PCSX2 v2.8.2 Software), half-step diagonal (L3), zero-length (L5):
        assert_eq!(px(27, 80), 0x80FF_FFFF, "L0 penultimate pixel (27, 80)");
        assert_eq!(
            px(28, 80),
            0x8000_0000,
            "L0 omitted final endpoint (28, 80)"
        );
        assert_eq!(
            px(51, 80),
            0x80FF_FF80,
            "L1 reversed penultimate pixel (51, 80)"
        );
        assert_eq!(
            px(50, 80),
            0x8000_0000,
            "L1 reversed omitted final endpoint (50, 80)"
        );
        assert_eq!(
            px(90, 83),
            0x8080_FFFF,
            "L2 vertical penultimate pixel (90, 83)"
        );
        assert_eq!(
            px(90, 84),
            0x8000_0000,
            "L2 vertical omitted final endpoint (90, 84)"
        );
        assert_eq!(px(21, 111), 0x8080_FF80, "L3 slope-0.5 tie-break (21, 111)");
        assert_eq!(px(27, 114), 0x8080_FF80, "L3 penultimate pixel (27, 114)");
        assert_eq!(
            px(28, 114),
            0x8000_0000,
            "L3 omitted final endpoint (28, 114)"
        );
        assert_eq!(px(54, 111), 0x80C0_80FF, "L4 penultimate pixel (54, 111)");
        assert_eq!(
            px(54, 110),
            0x8000_0000,
            "L4 omitted final endpoint (54, 110)"
        );
        assert_eq!(px(80, 110), 0x8000_0000, "L5 zero-length omitted (80, 110)");
        // Sprites: normal (S0), reversed corners (S1), subpixel [80.5, 84.5) (S2):
        assert_eq!(px(20, 150), 0x80D0_E040, "S0 normal top-left");
        assert_eq!(px(50, 150), 0x8050_70FF, "S1 reversed-corner top-left");
        assert_eq!(px(80, 150), 0x8000_0000, "S2 subpixel excluded x=80");
        assert_eq!(px(81, 150), 0x80FF_A0C0, "S2 subpixel included x=81");
        assert_eq!(px(84, 153), 0x80FF_A0C0, "S2 subpixel included x=84");
    }

    #[test]
    fn gouraud_and_z_probes_elf_roundtrip_matches_direct_replay() {
        for (name, rel) in [
            (
                "gs_probes/11_gouraud_wide_irrational",
                "../../tests/gs_probes/11_gouraud_wide_irrational.gsp",
            ),
            (
                "gs_probes/12_gouraud_slanted_all_channels",
                "../../tests/gs_probes/12_gouraud_slanted_all_channels.gsp",
            ),
            (
                "gs_probes/13_gouraud_z_probe",
                "../../tests/gs_probes/13_gouraud_z_probe.gsp",
            ),
        ] {
            let path = Path::new(env!("CARGO_MANIFEST_DIR")).join(rel);
            let cycles = verify_gsp_elf_roundtrip(name, &path)
                .unwrap_or_else(|e| panic!("ELF self-check failed for {name}: {e}"));
            assert!(cycles > 0, "{name} executed zero cycles");
        }
    }

    #[test]
    fn step3a_tex_elf_roundtrip_matches_direct_replay() {
        let base_dir = gs_render_dir();
        for &(name, rel_path) in &STEP3A_GS_ELF_SUITES {
            let path = base_dir.join(rel_path);
            let cycles = verify_gsp_elf_roundtrip(name, &path)
                .unwrap_or_else(|e| panic!("ELF self-check failed for {name}: {e}"));
            assert!(cycles > 0, "{name} executed zero cycles");
        }
    }

    #[test]
    fn textured_triangle_probes_elf_roundtrip_and_predictions_match() {
        let check_probe = |name: &str, rel: &str, expected: &[((u32, u32), u32, &str)]| {
            let path = Path::new(env!("CARGO_MANIFEST_DIR")).join(rel);
            let cycles = verify_gsp_elf_roundtrip(name, &path)
                .unwrap_or_else(|e| panic!("ELF self-check failed for {name}: {e}"));
            assert!(cycles > 0, "{name} executed zero cycles");

            let src = fs::read_to_string(&path).expect("read probe");
            let mut gs = GsState::new();
            execute_gsp_script(&mut gs, &src).expect("execute probe");
            for &((x, y), color, label) in expected {
                let got = gs
                    .vram
                    .read_pixel_raw(ps2_gs::PixelFormat::Psmct32, 0, 5, x, y);
                assert_eq!(
                    got, color,
                    "{name} {label} at ({x},{y}) expected {color:#010X}, got {got:#010X}"
                );
            }
        };

        // Frozen predictions from docs/GS_GUESSES.md (commit 98ea99d):
        check_probe(
            "gs_probes/14_tex_tri_wide_uv",
            "../../tests/gs_probes/14_tex_tri_wide_uv.gsp",
            &[
                ((20, 30), 0x8020_20E0, "dx=0 u=0.0 -> texel 0"),
                ((84, 40), 0x8010_70F0, "dx=64 u=832/281 -> texel 2"),
                ((85, 40), 0x80E0_1030, "dx=65 u=845/281 (+2/281) -> texel 3"),
                (
                    (128, 40),
                    0x8030_F0D0,
                    "dx=108 u=1404/281 (-1/281) -> texel 4",
                ),
                (
                    (193, 40),
                    0x8020_B040,
                    "dx=173 u=2249/281 (+1/281) -> texel 8",
                ),
                (
                    (236, 40),
                    0x8090_20C0,
                    "dx=216 u=2808/281 (-2/281) -> texel 9",
                ),
            ],
        );

        check_probe(
            "gs_probes/15_tex_tri_stq_perspective",
            "../../tests/gs_probes/15_tex_tri_stq_perspective.gsp",
            &[
                ((36, 40), 0x80F0_D020, "dx=16 u=624/313 (-2/313) -> texel 1"),
                (
                    (68, 40),
                    0x8030_F0D0,
                    "dx=48 u=1872/377 (-13/377) -> texel 4",
                ),
                (
                    (83, 40),
                    0x8050_E010,
                    "dx=63 u=2457/407 (+15/407) -> texel 6",
                ),
                (
                    (160, 40),
                    0x8090_20C0,
                    "dx=140 midpoint u=5460/561 -> texel 9",
                ),
                (
                    (168, 40),
                    0x80F0_9020,
                    "dx=148 u=5772/577 (+2/577) -> texel 10",
                ),
                (
                    (245, 40),
                    0x80C0_3050,
                    "dx=225 u=8775/731 (+3/731) -> texel 12",
                ),
            ],
        );

        check_probe(
            "gs_probes/16_tex_tri_narrow",
            "../../tests/gs_probes/16_tex_tri_narrow.gsp",
            &[
                ((40, 20), 0x8020_20E0, "dx=0,dy=0 N=0 -> texel 0"),
                (
                    (41, 33),
                    0x8020_20E0,
                    "dx=1,dy=13 N=189 (-1/190) -> texel 0",
                ),
                (
                    (41, 34),
                    0x80F0_D020,
                    "dx=1,dy=14 N=192 (+2/190) -> texel 1",
                ),
                ((45, 23), 0x80E0_1030, "dx=5,dy=3 N=759 (-1/190) -> texel 3"),
                ((45, 24), 0x8030_F0D0, "dx=5,dy=4 N=762 (+2/190) -> texel 4"),
                (
                    (53, 67),
                    0x8040_E0F0,
                    "dx=13,dy=47 N=2091 (+1/190) -> texel 11",
                ),
            ],
        );

        // Frozen exact-floor predictions from docs/GS_GUESSES.md (commit 77306c3):
        check_probe(
            "gs_probes/17_tex_tri_neg_dudx",
            "../../tests/gs_probes/17_tex_tri_neg_dudx.gsp",
            &[
                ((42, 40), 0x8040_E0F0, "dx=22 u=11+1/67 -> texel 11"),
                ((65, 40), 0x8090_20C0, "dx=45 u=10-1/67 -> texel 9"),
                ((87, 40), 0x8090_20C0, "dx=67 u=9.0 exact -> texel 9"),
                ((154, 40), 0x8050_E010, "dx=134 u=6.0 exact -> texel 6"),
                ((199, 40), 0x80E0_1030, "dx=179 u=4-1/67 -> texel 3"),
                ((221, 40), 0x80E0_1030, "dx=201 u=3.0 exact -> texel 3"),
            ],
        );

        check_probe(
            "gs_probes/18_tex_tri_non_dyadic_uv",
            "../../tests/gs_probes/18_tex_tri_non_dyadic_uv.gsp",
            &[
                ((40, 80), 0x80C6_1ED8, "dx=0,dy=50 (1,2) U tie via dU/dy"),
                ((116, 40), 0x8044_CEE2, "dx=76,dy=10 (3,1) U tie"),
                ((154, 45), 0x8058_3C28, "dx=114,dy=15 (4,2) V tie"),
                ((78, 60), 0x8044_2828, "dx=38,dy=30 (2,2) U&V tie"),
                ((116, 90), 0x801C_3C3C, "dx=76,dy=60 (4,4) U&V tie"),
                ((62, 40), 0x80DA_1EEC, "dx=22,dy=10 (1,0) +2/190 near-int"),
            ],
        );

        check_probe(
            "gs_probes/19_tex_tri_dyadic",
            "../../tests/gs_probes/19_tex_tri_dyadic.gsp",
            &[
                ((40, 30), 0x8018_1414, "dx=0,dy=0 (0,0)"),
                ((41, 30), 0x80E3_19EC, "dx=1,dy=0 (1,0)"),
                ((40, 31), 0x80E3_EC19, "dx=0,dy=1 (0,1)"),
                ((45, 34), 0x80BB_2DD8, "dx=5,dy=4 (5,4)"),
                ((47, 37), 0x805E_C9C9, "dx=7,dy=7 (7,7)"),
            ],
        );
    }

    #[test]
    fn step3b_fragment_elf_roundtrip_matches_direct_replay() {
        let base_dir = gs_render_dir();
        for &(name, rel_path) in &STEP3B_GS_ELF_SUITES {
            let path = base_dir.join(rel_path);
            let cycles = verify_gsp_elf_roundtrip(name, &path)
                .unwrap_or_else(|e| panic!("ELF self-check failed for {name}: {e}"));
            assert!(cycles > 0, "{name} executed zero cycles");
        }
    }

    #[test]
    fn step3c_bilinear_mipmap_elf_roundtrip_matches_direct_replay() {
        let base_dir = gs_render_dir();
        for &(name, rel_path) in &STEP3C_GS_ELF_SUITES {
            let path = base_dir.join(rel_path);
            let cycles = verify_gsp_elf_roundtrip(name, &path)
                .unwrap_or_else(|e| panic!("ELF self-check failed for {name}: {e}"));
            assert!(cycles > 0, "{name} executed zero cycles");
        }
    }

    #[test]
    fn step3bc_probes_20_to_24_elf_roundtrip_matches_direct_replay() {
        for (name, rel) in [
            (
                "gs_probes/20_probe_abe_colclamp",
                "../../tests/gs_probes/20_probe_abe_colclamp.gsp",
            ),
            (
                "gs_probes/21_probe_ate_date_fba",
                "../../tests/gs_probes/21_probe_ate_date_fba.gsp",
            ),
            (
                "gs_probes/22_probe_fog_dither",
                "../../tests/gs_probes/22_probe_fog_dither.gsp",
            ),
            (
                "gs_probes/23_probe_bilinear_uv",
                "../../tests/gs_probes/23_probe_bilinear_uv.gsp",
            ),
            (
                "gs_probes/24_probe_mipmap_lod",
                "../../tests/gs_probes/24_probe_mipmap_lod.gsp",
            ),
        ] {
            let path = Path::new(env!("CARGO_MANIFEST_DIR")).join(rel);
            let cycles = verify_gsp_elf_roundtrip(name, &path)
                .unwrap_or_else(|e| panic!("ELF self-check failed for {name}: {e}"));
            assert!(cycles > 0, "{name} executed zero cycles");
        }
    }

    #[test]
    fn dmac_d2_gif_chain_tte1_elf_regression_matches_prediction() {
        // Standalone no-syscall R5900 program exercising the pre-registered `H-DMAC-GIF-TTE-01`
        // `D2_CHCR = 0x0000_0145` (`DIR=1, MOD=1 [Chain], TTE=1, STR=1`) 2-tag source chain with
        // non-zero upper-64-bit sentinels (`0xDEAD_BEEF_CAFE_BABE`, `0x1122_3344_5566_7788`).
        let mut cpu = EeCpuState::new();
        let mut bus = Bus::new();
        let mut hle = EeHleState::new();

        let code_base = 0x0010_0000u32;
        let chain_base = 0x0010_1000u32;

        // Helper to write a 128-bit QWC `(lo, hi)` into RDRAM at `addr`.
        let write_qwc = |bus: &mut Bus, addr: u32, lo: u64, hi: u64| {
            bus.write64(addr, lo);
            bus.write64(addr + 8, hi);
        };

        // Tag 0 (`CNT`, id=1, qwc=4) with non-zero upper 64 bits `0xDEAD_BEEF_CAFE_BABE`.
        write_qwc(
            &mut bus,
            chain_base,
            0x0000_0000_1000_0004,
            0xDEAD_BEEF_CAFE_BABE,
        );
        // 4 QWCs: GIFtag(NLOOP=3, EOP=0, FLG=PACKED, NREG=1, REGS=A+D) + FRAME_1, XYOFFSET_1, SCISSOR_1.
        write_qwc(&mut bus, chain_base + 0x10, 3u64 | (1u64 << 60), 0xEu64);
        write_qwc(&mut bus, chain_base + 0x20, 0x0000_0000_0005_0000, 0x4C); // FRAME_1 FBP=0, FBW=5, PSMCT32
        write_qwc(&mut bus, chain_base + 0x30, 0x8000_0000_8000, 0x18); // XYOFFSET_1 (2048.0, 2048.0)
        write_qwc(&mut bus, chain_base + 0x40, 0x00EF_0000_013F_0000, 0x40); // SCISSOR_1 [0..319, 0..239]

        // Tag 1 (`END`, id=7, qwc=9) with non-zero upper 64 bits `0x1122_3344_5566_7788`.
        let tag1 = chain_base + 0x50;
        write_qwc(&mut bus, tag1, 0x0000_0000_7000_0009, 0x1122_3344_5566_7788);
        // 9 QWCs: GIFtag(NLOOP=8, EOP=1, FLG=PACKED, NREG=1, REGS=A+D) + clear + green sprite [100..220, 80..160).
        write_qwc(
            &mut bus,
            tag1 + 0x10,
            8u64 | (1u64 << 15) | (1u64 << 60),
            0xEu64,
        );
        write_qwc(&mut bus, tag1 + 0x20, 1, 0x1A); // PRMODECONT = 1
        write_qwc(&mut bus, tag1 + 0x30, 0x0003_0000, 0x47); // TEST_1 ZTE=1, ZTST=ALWAYS
        write_qwc(&mut bus, tag1 + 0x40, 0x0000_0001_0000_0096, 0x4E); // ZBUF_1 ZMSK=1
        write_qwc(&mut bus, tag1 + 0x50, 6, 0x00); // PRIM = Sprite
                                                   // Background sprite [0..320, 0..240), RGBA = #102030, A = 0x80 -> 0x8030_2010
        write_qwc(&mut bus, tag1 + 0x60, 0x3F80_0000_8030_2010, 0x01); // RGBAQ
        write_qwc(&mut bus, tag1 + 0x70, (0x8000u64) | (0x8000u64 << 16), 0x05); // XYZ2 (0,0)
        write_qwc(
            &mut bus,
            tag1 + 0x80,
            (0x8000u64 + (320u64 << 4)) | ((0x8000u64 + (240u64 << 4)) << 16),
            0x05,
        ); // XYZ2 (320,240)
           // Wait: draw second sprite in a 2nd GIFtag? Actually pack into 1 more tag (Tag 1 = CNT qwc=9, Tag 2 = END qwc=4)!
           // Update Tag 1 to CNT (id=1, qwc=9, EOP=0) and place Tag 2 (END, id=7, qwc=4) with the sprite.
        write_qwc(&mut bus, tag1, 0x0000_0000_1000_0009, 0x1122_3344_5566_7788);
        write_qwc(&mut bus, tag1 + 0x10, 8u64 | (1u64 << 60), 0xEu64);
        write_qwc(&mut bus, tag1 + 0x90, 0, 0x0F); // NOP (8th A+D write)

        let tag2 = tag1 + 0xA0;
        write_qwc(&mut bus, tag2, 0x0000_0000_7000_0004, 0xAAAA_5555_0123_4567);
        write_qwc(
            &mut bus,
            tag2 + 0x10,
            3u64 | (1u64 << 15) | (1u64 << 60),
            0xEu64,
        );
        write_qwc(&mut bus, tag2 + 0x20, 0x3F80_0000_8040_E020, 0x01); // RGBAQ #20E040, A=0x80
        write_qwc(
            &mut bus,
            tag2 + 0x30,
            (0x8000u64 + (100u64 << 4)) | ((0x8000u64 + (80u64 << 4)) << 16),
            0x05,
        ); // XYZ2 (100,80)
        write_qwc(
            &mut bus,
            tag2 + 0x40,
            (0x8000u64 + (220u64 << 4)) | ((0x8000u64 + (160u64 << 4)) << 16),
            0x05,
        ); // XYZ2 (220,160)

        // R5900 code at 0x0010_0000:
        //   lui $t0, 0x1000
        //   ori $t4, $t0, 0xE000   # D_CTRL addr
        //   ori $t1, $zero, 1      # DMAE
        //   sw  $t1, 0($t4)
        //   ori $t5, $t0, 0xA000   # D2 base
        //   sw  $zero, 0x20($t5)   # D2_QWC = 0
        //   lui $t2, 0x0010
        //   ori $t2, $t2, 0x1000   # chain_base = 0x0010_1000
        //   sw  $t2, 0x30($t5)     # D2_TADR
        //   ori $t3, $zero, 0x0145 # DIR=1, MOD=1 (Chain), TTE=1, STR=1
        //   sw  $t3, 0x00($t5)     # D2_CHCR = 0x0000_0145
        //   beq $zero, $zero, .    # R5900_SPIN_BEQ
        //   nop
        let program: [u32; 13] = [
            0x3C08_1000,
            0x350C_E000,
            0x3409_0001,
            0xAD89_0000,
            0x350D_A000,
            0xADA0_0020,
            0x3C0A_0010,
            0x354A_1000,
            0xADAA_0030,
            0x340B_0145,
            0xADAB_0000,
            R5900_SPIN_BEQ,
            0x0000_0000,
        ];
        for (idx, &word) in program.iter().enumerate() {
            bus.write32(code_base + (idx as u32) * 4, word);
        }
        cpu.pc = code_base;
        cpu.next_pc = code_base + 4;

        let mut drained = false;
        for _ in 0..50_000 {
            let res = cpu.step_hle(&mut bus, &mut hle);
            assert!(
                matches!(res, HleStepResult::Continue),
                "D2 TTE=1 ELF regression failed: {res:?}"
            );
            assert!(bus.pending_ee_mmio_error.is_none());
            assert!(bus.dmac.unimplemented_transfer.is_none());
            let at_spin = cpu.pc >= code_base && bus.read32(cpu.pc) == R5900_SPIN_BEQ;
            let gif_drained = !bus
                .dmac
                .is_channel_active(ps2_core::bus::dmac::dmac_ch::GIF)
                && bus.gif.path3_fifo_len() == 0
                && !bus.gif.can_step(&bus.gs)
                && !bus.gif.is_any_path_busy();
            if at_spin && gif_drained {
                drained = true;
                break;
            }
        }
        assert!(drained, "D2 TTE=1 regression ELF did not drain cleanly");

        // Verify all 4 frozen pixel predictions from docs/GS_GUESSES.md (`H-DMAC-GIF-TTE-01`).
        let px = |x: u32, y: u32| {
            bus.gs
                .core
                .vram
                .read_pixel_raw(ps2_gs::PixelFormat::Psmct32, 0, 5, x, y)
        };
        assert_eq!(px(10, 10), 0x8030_2010, "background (10,10)");
        assert_eq!(px(160, 120), 0x8040_E020, "sprite interior (160,120)");
        assert_eq!(px(99, 120), 0x8030_2010, "1 px left of sprite (99,120)");
        assert_eq!(px(220, 120), 0x8030_2010, "1 px right of sprite (220,120)");

        // Verify all 3 non-zero upper-64-bit tag sentinels were logged and ignored.
        assert_eq!(bus.dmac.gif_tte_tags_total(), 3);
        let tags = bus.dmac.gif_tte_tags();
        assert_eq!(tags[0].upper64, 0xDEAD_BEEF_CAFE_BABE);
        assert_eq!(tags[1].upper64, 0x1122_3344_5566_7788);
        assert_eq!(tags[2].upper64, 0xAAAA_5555_0123_4567);
    }
}

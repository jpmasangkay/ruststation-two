//! Clean-room synthetic PS2 homebrew disc generator (`ISO` DVD & Mode 2 `BIN+CUE` CD).
//!
//! Reuses `tests/gs_render/04_sprite_flat.gsp` and `ps2_gs_runner::elf_emit::build_elf_from_gsp`
//! to synthesize a standalone R5900 `TEST.ELF` (zero copyrighted assets) packed into a strictly
//! conforming ECMA-119 / ISO 9660 Level 1 volume with `SYSTEM.CNF` (`BOOT2 = cdrom0:\TEST.ELF;1`).

use ps2_cdvd::{build_iso9660_level1_image, CdvdError, MIN_SYNTHETIC_ISO_SECTORS};
use ps2_gs::{execute_gsp_script, parse_gsp_script, GsState, GspSurfaceHint, VsyncField};
use ps2_gs_runner::elf_emit::{build_elf_from_gsp, DisplaySetupRegs, EmittedElf};

/// Clean-room GS Render Gate #4 fixture (`320x240` `PSMCT32` axis-aligned flat sprites).
pub const SYNTHETIC_BOOT_GSP: &str = include_str!("../../../tests/gs_render/04_sprite_flat.gsp");

/// Volume identifier stamped into the clean-room synthetic ISO9660 PVD.
pub const SYNTHETIC_VOLUME_ID: &str = "PS2_HOMEBREW";

/// Build the clean-room standalone R5900 `TEST.ELF` from `tests/gs_render/04_sprite_flat.gsp`,
/// returning both the emitted ELF and its surface hint (`320x240` `PSMCT32`).
pub fn build_synthetic_test_elf() -> Result<(EmittedElf, GspSurfaceHint), String> {
    let cmds = parse_gsp_script(SYNTHETIC_BOOT_GSP)
        .map_err(|e| format!("failed to parse embedded 04_sprite_flat.gsp: {e}"))?;
    let mut probe_gs = GsState::new();
    let surface = execute_gsp_script(&mut probe_gs, SYNTHETIC_BOOT_GSP)
        .map_err(|e| format!("failed to execute embedded 04_sprite_flat.gsp: {e}"))?
        .ok_or_else(|| "embedded 04_sprite_flat.gsp missing surface directive".to_owned())?;
    let elf = build_elf_from_gsp(&cmds, &surface)
        .map_err(|e| format!("failed to emit synthetic TEST.ELF: {e}"))?;
    Ok((elf, surface))
}

/// Render the exact expected reference RGB pixels for `tests/gs_render/04_sprite_flat.gsp` via SW GS.
pub fn expected_synthetic_test_elf_rgb() -> Result<(u32, u32, Vec<u8>), String> {
    let mut sw = GsState::new();
    let surface = execute_gsp_script(&mut sw, SYNTHETIC_BOOT_GSP)
        .map_err(|e| format!("failed to replay embedded 04_sprite_flat.gsp: {e}"))?
        .ok_or_else(|| "embedded 04_sprite_flat.gsp missing surface directive".to_owned())?;
    DisplaySetupRegs::from_surface(&surface).apply_to_gs(&mut sw);
    let frame = sw
        .readout_pcrtc_frame(VsyncField::Even)
        .ok_or_else(|| "SW GS PCRTC readout returned None for 04_sprite_flat.gsp".to_owned())?;
    Ok((frame.width, frame.height, frame.rgb))
}

/// Format a standard PlayStation 2 `SYSTEM.CNF` launching `cdrom0:\<boot_name>;1`.
pub fn format_synthetic_system_cnf_with_boot(boot_name: &str, vmode: &str) -> Vec<u8> {
    let trimmed = boot_name.trim().trim_end_matches(";1").to_ascii_uppercase();
    format!("BOOT2 = cdrom0:\\{trimmed};1\r\nVER = 1.00\r\nVMODE = {vmode}\r\n").into_bytes()
}

/// Format a standard PlayStation 2 `SYSTEM.CNF` launching `cdrom0:\TEST.ELF;1`.
#[allow(dead_code)]
pub fn format_synthetic_system_cnf(vmode: &str) -> Vec<u8> {
    format_synthetic_system_cnf_with_boot("TEST.ELF", vmode)
}

/// Synthesize a clean-room ISO/IEC 9660 Level 1 `.iso` (`Ps2Dvd`, 2048 B/sector) containing
/// `SYSTEM.CNF;1` and `<boot_name>;1` (default `TEST.ELF;1`) with zeroed `LSN 0..=15`.
pub fn build_synthetic_homebrew_iso_with_boot(
    boot_name: &str,
    vmode: &str,
) -> Result<(Vec<u8>, EmittedElf), String> {
    let trimmed = boot_name.trim().trim_end_matches(";1").to_ascii_uppercase();
    if trimmed.is_empty()
        || trimmed.len() > 12
        || trimmed.contains('\\')
        || trimmed.contains('/')
        || trimmed.contains(';')
    {
        return Err(format!(
            "invalid ISO9660 Level 1 boot filename {boot_name:?} (expected 8.3 uppercase name like TEST.ELF or SLUS_000.01)"
        ));
    }
    let iso_entry_name = format!("{trimmed};1");
    let (elf, _) = build_synthetic_test_elf()?;
    let cnf = format_synthetic_system_cnf_with_boot(&trimmed, vmode);
    let iso = build_iso9660_level1_image(
        SYNTHETIC_VOLUME_ID,
        &[
            ("SYSTEM.CNF;1", &cnf),
            (iso_entry_name.as_str(), &elf.bytes),
        ],
        MIN_SYNTHETIC_ISO_SECTORS,
    )
    .map_err(|e: CdvdError| format!("failed to build synthetic ISO9660 image: {e}"))?;
    Ok((iso, elf))
}

/// Synthesize a clean-room ISO/IEC 9660 Level 1 `.iso` (`Ps2Dvd`, 2048 B/sector) containing
/// `SYSTEM.CNF;1` and `TEST.ELF;1` with zeroed `LSN 0..=15` (zero copyrighted assets).
#[allow(dead_code)]
pub fn build_synthetic_homebrew_iso(vmode: &str) -> Result<(Vec<u8>, EmittedElf), String> {
    build_synthetic_homebrew_iso_with_boot("TEST.ELF", vmode)
}

#[cfg(test)]
mod tests {
    use std::fs;
    use std::io::Cursor;

    use ps2_cdvd::{
        crc32_ieee, inspect_disc_boot_metadata, open_disc_image, CdvdController, DiscType, IsoImage,
    };

    use super::*;
    use crate::gs_elf_gate::run_gsp_elf_until_idle;

    const fn to_bcd(val: u32) -> u8 {
        let c = if val > 99 { 99 } else { val };
        (((c / 10) << 4) | (c % 10)) as u8
    }

    /// Wrap a cooked 2048 B/sector ISO9660 image into raw Mode 2 / 2352 B CD-ROM sectors with
    /// valid sync pattern (`00 FF*10 00`), BCD MSF header (`lsn + 150`), Mode `2`, and XA subheader.
    fn wrap_iso_as_mode2_2352_bin(iso_2048: &[u8]) -> Vec<u8> {
        const RAW_SECTOR: usize = 2352;
        const USER_SECTOR: usize = 2048;
        assert_eq!(iso_2048.len() % USER_SECTOR, 0);
        let sectors = iso_2048.len() / USER_SECTOR;
        let mut bin = vec![0u8; sectors * RAW_SECTOR];
        for lsn in 0..sectors {
            let dst = &mut bin[lsn * RAW_SECTOR..(lsn + 1) * RAW_SECTOR];
            // 12-byte CD-ROM sync pattern.
            dst[0] = 0x00;
            dst[1..11].fill(0xFF);
            dst[11] = 0x00;
            // 4-byte CD header: BCD (min, sec, frame) + Mode 2.
            let total = (lsn as u32) + 150;
            dst[12] = to_bcd(total / 4500);
            dst[13] = to_bcd((total / 75) % 60);
            dst[14] = to_bcd(total % 75);
            dst[15] = 0x02;
            // 8-byte XA subheader (Form 1: submode = 0x08 data).
            dst[18] = 0x08;
            dst[22] = 0x08;
            // 2048-byte Mode 2 Form 1 user payload at offset +24.
            dst[24..24 + USER_SECTOR]
                .copy_from_slice(&iso_2048[lsn * USER_SECTOR..(lsn + 1) * USER_SECTOR]);
        }
        bin
    }

    #[test]
    fn synthetic_test_elf_renders_bit_exact_against_04_sprite_flat_gsp() {
        let (expected_w, expected_h, expected_rgb) =
            expected_synthetic_test_elf_rgb().expect("expected SW RGB");
        let (elf, _) = build_synthetic_test_elf().expect("build TEST.ELF");
        let (elf_gs, _cycles) = run_gsp_elf_until_idle(&elf.bytes, 200_000).expect("run TEST.ELF");
        let actual_frame = elf_gs
            .readout_pcrtc_frame(VsyncField::Even)
            .expect("TEST.ELF should enable PCRTC EN1");
        assert_eq!(actual_frame.width, expected_w);
        assert_eq!(actual_frame.height, expected_h);
        assert_eq!(
            actual_frame.rgb, expected_rgb,
            "TEST.ELF PCRTC readout must match direct SW GS render bit-for-bit"
        );
    }

    #[test]
    fn synthetic_dvd_iso_and_mode2_bin_cue_cd_roundtrip_metadata_toc_and_reads() {
        let (iso_bytes, elf) = build_synthetic_homebrew_iso("NTSC").expect("build ISO");
        let expected_crc = crc32_ieee(&elf.bytes);

        // 1. Cooked .iso (Ps2Dvd): metadata + DVD GetToc (2064 B) + N-cmd 0x08 ReadDvd.
        let mut iso_img = IsoImage::from_reader(Cursor::new(iso_bytes.clone())).expect("open ISO");
        let dvd_meta = inspect_disc_boot_metadata(&mut iso_img);
        assert_eq!(dvd_meta.disc_type, DiscType::Ps2Dvd);
        assert_eq!(
            dvd_meta.volume.as_ref().map(|v| v.volume_id.as_str()),
            Some(SYNTHETIC_VOLUME_ID)
        );
        assert_eq!(
            dvd_meta
                .system_cnf
                .as_ref()
                .and_then(|c| c.boot2.as_deref()),
            Some("cdrom0:\\TEST.ELF;1")
        );
        assert_eq!(dvd_meta.boot_elf_crc32, Some(expected_crc));
        assert_eq!(dvd_meta.boot_elf_entry_pc, Some(0x0010_0000));
        let elf_entry = dvd_meta.boot_elf_entry.expect("TEST.ELF entry");

        let mut dvd_ctrl = CdvdController::new();
        dvd_ctrl.attach_disc(Box::new(iso_img));
        let _ = dvd_ctrl.write_reg(0x04, 0x09).expect("DVD GetToc");
        assert_eq!(
            dvd_ctrl.complete_pending_ncmd(),
            ps2_cdvd::NcmdStepOutcome::DataStaged
        );
        assert_eq!(dvd_ctrl.last_error(), 0);
        assert_eq!(dvd_ctrl.staged_remaining(), 2064);
        assert_eq!(dvd_ctrl.staged_sector_bytes()[12], 0x01); // DVD-ROM v1
        assert_eq!(dvd_ctrl.staged_sector_bytes()[14], 0x01); // Single-layer PTP

        // Read TEST.ELF via N-cmd 0x08 ReadDvd and verify framed user bytes match TEST.ELF.
        let sectors = elf_entry.size.div_ceil(2048);
        for &b in &elf_entry.lba.to_le_bytes() {
            dvd_ctrl.write_reg(0x05, b).unwrap();
        }
        for &b in &sectors.to_le_bytes() {
            dvd_ctrl.write_reg(0x05, b).unwrap();
        }
        let _ = dvd_ctrl.write_reg(0x04, 0x08).expect("ReadDvd");
        assert_eq!(
            dvd_ctrl.complete_pending_ncmd(),
            ps2_cdvd::NcmdStepOutcome::DataStaged
        );
        assert_eq!(dvd_ctrl.last_error(), 0);
        assert_eq!(dvd_ctrl.staged_remaining(), (sectors as usize) * 2064);
        let mut dvd_elf_out = Vec::with_capacity((sectors as usize) * 2048);
        for _ in 0..sectors {
            let mut framed = Vec::with_capacity(2064);
            for _ in 0..(2064 / 4) {
                framed
                    .extend_from_slice(&dvd_ctrl.read_dma_word().expect("dvd word").to_le_bytes());
            }
            dvd_elf_out.extend_from_slice(&framed[12..12 + 2048]);
        }
        assert_eq!(&dvd_elf_out[..elf.bytes.len()], &elf.bytes[..]);

        // 2. Mode 2 / 2352 B BIN+CUE (Ps2Cd): metadata + CD GetToc (1024 B) + N-cmd 0x06 ReadCd (2340 B).
        let dir = std::env::temp_dir().join(format!(
            "ps2_autotest_synth_cd_{}_{}",
            std::process::id(),
            expected_crc
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("mkdir");
        let bin_path = dir.join("test_cd.bin");
        let cue_path = dir.join("test_cd.cue");
        fs::write(&bin_path, wrap_iso_as_mode2_2352_bin(&iso_bytes)).expect("write bin");
        fs::write(
            &cue_path,
            "FILE \"test_cd.bin\" BINARY\n  TRACK 01 MODE2/2352\n    INDEX 01 00:00:00\n",
        )
        .expect("write cue");

        let mut cd_img = open_disc_image(&cue_path).expect("open BIN+CUE");
        let cd_meta = inspect_disc_boot_metadata(cd_img.as_mut());
        assert_eq!(cd_meta.disc_type, DiscType::Ps2Cd);
        assert_eq!(cd_meta.boot_elf_crc32, Some(expected_crc));
        assert_eq!(cd_meta.boot_elf_entry_pc, Some(0x0010_0000));

        let mut cd_ctrl = CdvdController::new();
        cd_ctrl.attach_disc(cd_img);
        let _ = cd_ctrl.write_reg(0x04, 0x09).expect("CD GetToc");
        assert_eq!(
            cd_ctrl.complete_pending_ncmd(),
            ps2_cdvd::NcmdStepOutcome::DataStaged
        );
        assert_eq!(cd_ctrl.last_error(), 0);
        assert_eq!(cd_ctrl.staged_remaining(), 1024);
        let toc = cd_ctrl.staged_sector_bytes();
        assert_eq!(toc[2], 0xA0); // First track
        assert_eq!(toc[7], 0x01);
        assert_eq!(toc[8], 0x20); // Mode 2 XA
        assert_eq!(toc[12], 0xA1); // Last track
        assert_eq!(toc[22], 0xA2); // Lead-out
        assert_eq!(toc[32], 0x01); // Track 1
        assert_eq!((toc[37], toc[38], toc[39]), (0x00, 0x02, 0x00));

        // Read TEST.ELF via N-cmd 0x06 ReadCd (block_mode = 2 -> 2340 B starting at BCD MSF header).
        let mut params = [0u8; 11];
        params[0..4].copy_from_slice(&elf_entry.lba.to_le_bytes());
        params[4..8].copy_from_slice(&sectors.to_le_bytes());
        params[10] = 2; // 2340-byte Mode 2 sector (cdvdman read_cdvd_cb path)
        for &b in &params {
            cd_ctrl.write_reg(0x05, b).unwrap();
        }
        let _ = cd_ctrl.write_reg(0x04, 0x06).expect("ReadCd 2340");
        assert_eq!(
            cd_ctrl.complete_pending_ncmd(),
            ps2_cdvd::NcmdStepOutcome::DataStaged
        );
        assert_eq!(cd_ctrl.last_error(), 0);
        assert_eq!(cd_ctrl.staged_remaining(), (sectors as usize) * 2340);
        let mut cd_elf_out = Vec::with_capacity((sectors as usize) * 2048);
        for s_idx in 0..sectors {
            let mut sec = Vec::with_capacity(2340);
            for _ in 0..(2340 / 4) {
                sec.extend_from_slice(&cd_ctrl.read_dma_word().expect("cd word").to_le_bytes());
            }
            // Verify BCD MSF header matches `elf_entry.lba + s_idx + 150` (checked by cdvdman_syncdec).
            let expected_total = elf_entry.lba + s_idx + 150;
            assert_eq!(sec[0], to_bcd(expected_total / 4500));
            assert_eq!(sec[1], to_bcd((expected_total / 75) % 60));
            assert_eq!(sec[2], to_bcd(expected_total % 75));
            assert_eq!(sec[3], 0x02);
            // User payload sits at offset 12 (24 - 12 sync bytes) within the 2340-byte sector.
            cd_elf_out.extend_from_slice(&sec[12..12 + 2048]);
        }
        assert_eq!(&cd_elf_out[..elf.bytes.len()], &elf.bytes[..]);

        let _ = fs::remove_dir_all(&dir);
    }
}

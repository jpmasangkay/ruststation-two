//! PlayStation 2 1024-byte Mechacon NVM EEPROM and OSD configuration block manager.
//!
//! Primary clean-room sources:
//! - `ps2sdk` (`AFL-2.0`, `FETCHED`):
//!   * `iop/cdvd/cdvdman/src/cdvdman.c` L7268–7405, L7974–8001, L8484–8605:
//!     - `0x40 OpenConfig(mode, block_id, num_blocks)` (`num_blocks <= 0x44`), returns 1 status byte.
//!     - `0x41 ReadConfig` returns 16 bytes: 15 payload bytes + 1 byte 8-bit sum checksum
//!       (`(u8)sum(rdata[0..15]) == rdata[15]`).
//!     - `0x42 WriteConfig` receives 16 bytes (15 payload bytes + 8-bit sum checksum), returns 1
//!       status byte.
//!     - `0x43 CloseConfig` closes the config stream, returns 1 status byte.
//!     - `0x0A ReadNVM(addr_be16)` returns `[status, hi, lo]`; `0x0B WriteNVM(addr_be16, data_be16)`
//!       returns `[status]`.
//!   * `iop/system/eeconf/src/eeconf.c` L923–1075: `OpenConfig(0, 0, 4)` (`4` blocks) +
//!     `OpenConfig(1, 0, 2)` (`2` blocks: block 0 = `15`-byte `ps1drv` flags cleared on boot,
//!     block 1 = `15`-byte PS2 OSD block where byte 0 bit 3 mirrors `videoOutput`).
//!   * `ee/kernel/include/osd_config.h` & `ee/kernel/src/osd_config.c`: `ConfigParam` and
//!     `Config2Param` field values (`spdifMode`, `screenType`, `videoOutput`, `japLanguage`,
//!     `version`, `language`, `timezoneOffset`, `dateFormat`, `timeFormat`, `daylightSaving`).
//! - Internal 1024-byte EEPROM byte offsets and serialized PS2 block bit positions across DSP vs
//!   Dragon Mechacon generations are registered as `H-CDVD-01` / `H-CDVD-02` (`GUESS`) in
//!   `docs/HARDWARE_NOTES.md`.

use crate::bios::{BiosCompanions, BiosGeneration, BiosInfo, BiosRegion};

/// Total size of the Mechacon EEPROM NVM image (`1024` bytes = `512` 16-bit big-endian words).
pub const NVM_SIZE: usize = 1024;

/// Payload size per `ReadConfig` (`0x41`) / `WriteConfig` (`0x42`) block (`15` data bytes + `1`
/// 8-bit sum checksum byte = `16` wire bytes; `ps2sdk` `cdvdman.c` L8535, `FETCHED`).
pub const CONFIG_BLOCK_SIZE: usize = 15;

/// EEPROM slot stride per `OpenConfig`/`ReadConfig`/`WriteConfig` block (`15` payload bytes +
/// `1` checksum byte = `16` bytes per slot in the 1024-byte NVM EEPROM; `H-CDVD-02` `GUESS`).
pub const CONFIG_SLOT_STRIDE: usize = 16;

/// Maximum block count accepted by `sceCdOpenConfig` (`ps2sdk` `scmd.c` L650: `NumBlocks < 0x45`).
pub const MAX_CONFIG_BLOCKS: u8 = 0x44;

/// Internal byte-offset map within the 1024-byte NVM EEPROM (`H-CDVD-02`, `GUESS`).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct NvmLayout {
    /// Offset of `OpenConfig` block ID `0` (`4` slots read by `eeconf.c` L986).
    pub config0: usize,
    /// Offset of `OpenConfig` block ID `1` (`2` slots read by `eeconf.c` L1001: `ps1drv` + PS2 OSD).
    pub config1: usize,
    /// Offset of `OpenConfig` block ID `2` (extended config partition).
    pub config2: usize,
    /// Offset of the 8-byte Console ID (`0x03:0x45` / `0x03:0x44`).
    pub console_id: usize,
    /// Offset of the 8-byte iLink ID (`0x12` / `0x13`).
    pub ilink_id: usize,
    /// Offset of the 16-byte ASCII Model Name (`0x17` / `0x18`).
    pub model_name: usize,
    /// Offset of the 12-byte Region Parameters block (`0x36` on Slim/Dragon).
    pub region_params: usize,
}

impl NvmLayout {
    /// Select the clean-room NVM offset layout for `generation` (`H-CDVD-02`, `GUESS`).
    ///
    /// Partition slot counts follow `ps2sdk` (`AFL-2.0`, `FETCHED`) `iop/system/eeconf/src/eeconf.c`
    /// (`OpenConfig(0, 0, 4)` and `OpenConfig(1, 0, 2)` where slot 0 is `ps1drv` and slot 1 is PS2
    /// OSD config); exact EEPROM byte bases across DSP vs Dragon Mechacon revisions are empirical
    /// `H-CDVD-02` `GUESS` offsets cross-checked against local hardware `.nvm` checksum slots:
    /// - `ProtoKernel` / `FatDsp`: `config0 = 0x2C0` (4 slots), `config1 = 0x300` (`0x300` = `ps1drv`,
    ///   `0x310` = PS2 OSD).
    /// - `SlimDragon`: `region_params = 0x180`, `model_name = 0x1B0`, `config0 = 0x270` (4 slots),
    ///   `config1 = 0x2B0` (`0x2B0` = `ps1drv`, `0x2C0` = PS2 OSD).
    pub const fn for_generation(generation: BiosGeneration) -> Self {
        match generation {
            BiosGeneration::ProtoKernel => Self {
                config0: 0x2C0,
                config1: 0x300,
                config2: 0x200,
                console_id: 0x1C8,
                ilink_id: 0x1C0,
                model_name: 0x220,
                region_params: 0x260,
            },
            BiosGeneration::FatDsp => Self {
                config0: 0x2C0,
                config1: 0x300,
                config2: 0x200,
                console_id: 0x1D0,
                ilink_id: 0x1C0,
                model_name: 0x220,
                region_params: 0x260,
            },
            BiosGeneration::SlimDragon => Self {
                config0: 0x270,
                config1: 0x2B0,
                config2: 0x200,
                console_id: 0x1D0,
                ilink_id: 0x1C0,
                model_name: 0x1B0,
                region_params: 0x180,
            },
        }
    }

    /// Resolve an `OpenConfig` `block_id` (`0`, `1`, or `2`) to its base byte offset in NVM.
    #[inline]
    pub const fn config_base(self, block_id: u8) -> Option<usize> {
        match block_id {
            0 => Some(self.config0),
            1 => Some(self.config1),
            2 => Some(self.config2),
            _ => None,
        }
    }
}

/// Active `OpenConfig` (`0x40`) streaming session state.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
struct ConfigSession {
    open: bool,
    write_mode: bool,
    block_id: u8,
    num_blocks: u8,
    cur_block: u8,
}

/// PlayStation 2 Mechacon NVM EEPROM + Mechacon version state.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NvmState {
    /// 1024-byte EEPROM buffer.
    pub data: [u8; NVM_SIZE],
    /// 4-byte Mechacon version returned by S-cmd `0x03:0x00` (`[region_status, maj, min, rev]`).
    pub mechacon_version: [u8; 4],
    /// Active generation byte-offset layout.
    pub layout: NvmLayout,
    /// `true` if `data` was loaded from a user companion `.nvm` file.
    pub loaded_from_nvm_file: bool,
    /// `true` if `mechacon_version` was loaded from a user companion `.mec` file.
    pub loaded_from_mec_file: bool,
    /// Console region from the loaded BIOS `ROMVER` (used to ensure S-cmd `0x36` matches BIOS region).
    pub bios_region: BiosRegion,
    /// Active `OpenConfig`/`ReadConfig`/`WriteConfig`/`CloseConfig` session.
    session: ConfigSession,
}

impl Default for NvmState {
    fn default() -> Self {
        Self::new_default()
    }
}

impl NvmState {
    /// Create a clean-room default NVM state (ProtoKernel NTSC-J defaults).
    pub fn new_default() -> Self {
        let layout = NvmLayout::for_generation(BiosGeneration::ProtoKernel);
        let mut state = Self {
            data: [0u8; NVM_SIZE],
            mechacon_version: [0x00, 0x01, 0x01, 0x00],
            layout,
            loaded_from_nvm_file: false,
            loaded_from_mec_file: false,
            bios_region: BiosRegion::Japan,
            session: ConfigSession::default(),
        };
        state.populate_clean_room_defaults(
            BiosGeneration::ProtoKernel,
            BiosRegion::Japan,
            "SCPH-10000",
        );
        state
    }

    /// Build an `NvmState` matched to `bios_info` and optional loaded companion `.nvm`/`.mec` files.
    pub fn for_bios(bios_info: &BiosInfo, companions: Option<&BiosCompanions>) -> Self {
        let layout = NvmLayout::for_generation(bios_info.generation);
        let mut state = Self {
            data: [0u8; NVM_SIZE],
            mechacon_version: synthesize_mechacon_version(bios_info),
            layout,
            loaded_from_nvm_file: false,
            loaded_from_mec_file: false,
            bios_region: bios_info.region,
            session: ConfigSession::default(),
        };

        if let Some(comp) = companions {
            if let Some(mec) = comp.mec {
                state.mechacon_version = mec;
                state.loaded_from_mec_file = true;
            }
            if let Some(nvm) = comp.nvm {
                state.data = nvm;
                state.loaded_from_nvm_file = true;
                return state;
            }
        }

        state.populate_clean_room_defaults(
            bios_info.generation,
            bios_info.region,
            bios_info.default_model_name(),
        );
        state
    }

    /// Populate clean-room default ConsoleID, iLinkID, ModelName, RegionParams, and OSD config
    /// blocks when no companion `.nvm` file is supplied.
    fn populate_clean_room_defaults(
        &mut self,
        generation: BiosGeneration,
        region: BiosRegion,
        model_name: &str,
    ) {
        self.data.fill(0);

        // Deterministic clean-room iLinkID & ConsoleID (non-zero, unique placeholder bytes).
        let ilink: [u8; 8] = [0x00, 0xAC, 0x00, 0x00, 0x01, 0x23, 0x45, 0x67];
        let console: [u8; 8] = [
            region.mechacon_region_byte(),
            0x00,
            0x02,
            0x00,
            0x10,
            0x20,
            0x30,
            0x40,
        ];
        self.write_slice_clamped(self.layout.ilink_id, &ilink);
        self.write_slice_clamped(self.layout.console_id, &console);

        // 16-byte NUL-padded ASCII model name for sceCdRM (S-cmd 0x17).
        let mut model_buf = [0u8; 16];
        let src = model_name.as_bytes();
        let copy_len = src.len().min(15);
        model_buf[..copy_len].copy_from_slice(&src[..copy_len]);
        self.write_slice_clamped(self.layout.model_name, &model_buf);

        // Region params (Slim/Dragon S-cmd 0x36, H-CDVD-03 GUESS).
        let region_bytes = clean_room_region_params(region);
        self.write_slice_clamped(self.layout.region_params, &region_bytes);

        // Clean-room `block_id = 1` two-slot OSD partition derived strictly from `ps2sdk`
        // (`AFL-2.0`, `FETCHED`):
        // - `iop/system/eeconf/src/eeconf.c` L1001–1073: `OpenConfig(1, 0, 2)` reads 2 blocks
        //   (slot 0 = 15-byte `ps1drv` flags; slot 1 = 15-byte PS2 OSD block where byte 0 bit 3
        //   is `videoOutput`).
        // - `ee/kernel/include/osd_config.h` & `ee/kernel/src/osd_config.c`: field value encodings
        //   (`version` 0 = ProtoKernel / 1 = OSD2, `OSD_LANGUAGES`, `japLanguage`, 11-bit signed
        //   `timezoneOffset` in minutes from GMT, `DATE_FORMAT_TYPES`).
        // - Serialized EEPROM byte positions within slot 1 (including bit 5 on OSD2 in `blk[0]`
        //   and bit 7 = `0x80` setup-complete marker in `blk[2]`) are `H-CDVD-02` (`GUESS`)
        //   cross-checked by black-box inspection of local hardware `.nvm` dumps.
        let osd_version: u8 = match generation {
            BiosGeneration::ProtoKernel => 0,
            BiosGeneration::FatDsp | BiosGeneration::SlimDragon => 1,
        };
        let lang = region.default_osd_language() & 0x1F;
        let jap_lang = u8::from(lang != 0);
        let tz_11bit = (i32::from(region.default_timezone_minutes()) as u32) & 0x7FF;
        let date_format: u8 = match region {
            BiosRegion::Japan => 0,   // DATE_YYYYMMDD
            BiosRegion::America => 1, // DATE_MMDDYYYY
            BiosRegion::Europe => 2,  // DATE_DDMMYYYY
            _ => 0,
        };
        let ps2_slot = self.layout.config1 + CONFIG_SLOT_STRIDE;
        if ps2_slot + CONFIG_SLOT_STRIDE <= NVM_SIZE {
            let mut blk = [0u8; CONFIG_BLOCK_SIZE];
            let osd2_flag = u8::from(generation != BiosGeneration::ProtoKernel) << 5;
            blk[0] = (jap_lang << 4) | osd2_flag;
            blk[1] = lang | ((osd_version & 7) << 5);
            blk[2] = (((tz_11bit >> 8) as u8) & 0x07) | ((date_format & 0x03) << 5) | 0x80;
            blk[3] = (tz_11bit & 0xFF) as u8;
            self.data[ps2_slot..ps2_slot + CONFIG_BLOCK_SIZE].copy_from_slice(&blk);
            self.data[ps2_slot + 15] = config_block_checksum(&blk);
        }
    }

    #[inline]
    fn write_slice_clamped(&mut self, offset: usize, src: &[u8]) {
        if offset + src.len() <= NVM_SIZE {
            self.data[offset..offset + src.len()].copy_from_slice(src);
        }
    }

    /// Read a 16-bit big-endian word at 16-bit word index `word_addr` (`0..512`, S-cmd `0x0A`).
    pub fn read_word_be(&self, word_addr: u16) -> Option<u16> {
        let byte_off = usize::from(word_addr).checked_mul(2)?;
        if byte_off + 2 > NVM_SIZE {
            return None;
        }
        Some(u16::from_be_bytes([
            self.data[byte_off],
            self.data[byte_off + 1],
        ]))
    }

    /// Write a 16-bit big-endian word at 16-bit word index `word_addr` (`0..512`, S-cmd `0x0B`).
    pub fn write_word_be(&mut self, word_addr: u16, value: u16) -> bool {
        let Some(byte_off) = usize::from(word_addr).checked_mul(2) else {
            return false;
        };
        if byte_off + 2 > NVM_SIZE {
            return false;
        }
        let bytes = value.to_be_bytes();
        self.data[byte_off] = bytes[0];
        self.data[byte_off + 1] = bytes[1];
        true
    }

    /// Read the 8-byte Console ID (`0x03:0x45`).
    pub fn read_console_id(&self) -> [u8; 8] {
        let mut out = [0u8; 8];
        let off = self.layout.console_id;
        if off + 8 <= NVM_SIZE {
            out.copy_from_slice(&self.data[off..off + 8]);
        }
        out
    }

    /// Write the 8-byte Console ID (`0x03:0x44`).
    pub fn write_console_id(&mut self, id: &[u8; 8]) {
        self.write_slice_clamped(self.layout.console_id, id);
    }

    /// Read the 8-byte iLink ID (`0x12`).
    pub fn read_ilink_id(&self) -> [u8; 8] {
        let mut out = [0u8; 8];
        let off = self.layout.ilink_id;
        if off + 8 <= NVM_SIZE {
            out.copy_from_slice(&self.data[off..off + 8]);
        }
        out
    }

    /// Write the 8-byte iLink ID (`0x13`).
    pub fn write_ilink_id(&mut self, id: &[u8; 8]) {
        self.write_slice_clamped(self.layout.ilink_id, id);
    }

    /// Read an 8-byte half of the 16-byte ASCII Model Name (`0x17`, `offset` = `0` or `8`).
    pub fn read_model_name_half(&self, offset: u8) -> [u8; 8] {
        let mut out = [0u8; 8];
        let off = self.layout.model_name + usize::from(offset & 8);
        if off + 8 <= NVM_SIZE {
            out.copy_from_slice(&self.data[off..off + 8]);
        }
        out
    }

    /// Write an 8-byte half of the 16-byte ASCII Model Name (`0x18`, `offset` = `0` or `8`).
    pub fn write_model_name_half(&mut self, offset: u8, bytes: &[u8; 8]) {
        let off = self.layout.model_name + usize::from(offset & 8);
        self.write_slice_clamped(off, bytes);
    }

    /// Read the 12-byte Region Parameters payload (`0x36`, `ps2sdk` `cdvdman.c` L7878–7894 &
    /// `eeconf.c` L923–941, `FETCHED`).
    ///
    /// When a companion `.nvm` file has zeroed/non-ASCII bytes at the unconfirmed `H-CDVD-02`
    /// offset, falls back to the BIOS-region-matched clean-room parameters so a companion layout
    /// mismatch never triggers a false disc region error.
    pub fn read_region_params(&self) -> [u8; 12] {
        let mut out = [0u8; 12];
        let off = self.layout.region_params;
        if off + 12 <= NVM_SIZE {
            out.copy_from_slice(&self.data[off..off + 12]);
        }
        let has_valid_ascii_region = out[0].is_ascii_uppercase()
            && out[1].is_ascii_uppercase()
            && out[2].is_ascii_lowercase();
        if !has_valid_ascii_region {
            return clean_room_region_params(self.bios_region);
        }
        out
    }

    /// Handle S-cmd `0x40 OpenConfig(mode, block_id, num_blocks)` (`ps2sdk` `cdvdman.c` L8484–8509).
    ///
    /// Returns `0x00` on success or `0x80` on invalid parameters.
    pub fn open_config(&mut self, mode: u8, block_id: u8, num_blocks: u8) -> u8 {
        if num_blocks == 0 || num_blocks > MAX_CONFIG_BLOCKS {
            tracing::warn!(
                mode,
                block_id,
                num_blocks,
                "CDVD OpenConfig rejected block count"
            );
            return 0x80;
        }
        let Some(base) = self.layout.config_base(block_id) else {
            tracing::warn!(
                mode,
                block_id,
                num_blocks,
                "CDVD OpenConfig unknown block_id"
            );
            return 0x80;
        };
        let span = usize::from(num_blocks) * CONFIG_SLOT_STRIDE;
        if base + span > NVM_SIZE {
            tracing::warn!(
                mode,
                block_id,
                num_blocks,
                base,
                span,
                "CDVD OpenConfig out of NVM bounds"
            );
            return 0x80;
        }
        self.session = ConfigSession {
            open: true,
            write_mode: mode != 0,
            block_id,
            num_blocks,
            cur_block: 0,
        };
        tracing::debug!(
            mode,
            block_id,
            num_blocks,
            base = format_args!("0x{base:03X}"),
            "CDVD OpenConfig"
        );
        0x00
    }

    /// Handle S-cmd `0x41 ReadConfig` (`ps2sdk` `cdvdman.c` L8529–8540, `FETCHED`).
    ///
    /// Returns 16 bytes: `15` config data bytes + `1` byte 8-bit wrapping sum checksum
    /// (`out[15] = sum(out[0..15]) & 0xFF`).
    pub fn read_config_block(&mut self) -> [u8; 16] {
        let mut out = [0u8; 16];
        if !self.session.open || self.session.cur_block >= self.session.num_blocks {
            // Return checksum-valid zero block if read past end, logging a warning.
            tracing::warn!(?self.session, "CDVD ReadConfig called without active readable block");
            return out;
        }
        if let Some(base) = self.layout.config_base(self.session.block_id) {
            let off = base + usize::from(self.session.cur_block) * CONFIG_SLOT_STRIDE;
            if off + CONFIG_BLOCK_SIZE <= NVM_SIZE {
                out[..CONFIG_BLOCK_SIZE].copy_from_slice(&self.data[off..off + CONFIG_BLOCK_SIZE]);
            }
        }
        out[15] = config_block_checksum(&out[..CONFIG_BLOCK_SIZE]);
        self.session.cur_block = self.session.cur_block.saturating_add(1);
        out
    }

    /// Handle S-cmd `0x42 WriteConfig` (`ps2sdk` `cdvdman.c` L8569–8580, `FETCHED`).
    ///
    /// Verifies `block[15] == wrapping_sum(&block[0..15])`, writes 15 payload bytes + checksum into
    /// NVM, and returns `0x00` on success or `0x80` on error/checksum mismatch.
    pub fn write_config_block(&mut self, block: &[u8; 16]) -> u8 {
        if !self.session.open
            || !self.session.write_mode
            || self.session.cur_block >= self.session.num_blocks
        {
            tracing::warn!(?self.session, "CDVD WriteConfig called without active writable block");
            return 0x80;
        }
        let expected_sum = config_block_checksum(&block[..CONFIG_BLOCK_SIZE]);
        if block[15] != expected_sum {
            tracing::warn!(
                expected = expected_sum,
                actual = block[15],
                "CDVD WriteConfig checksum mismatch"
            );
            return 0x80;
        }
        if let Some(base) = self.layout.config_base(self.session.block_id) {
            let off = base + usize::from(self.session.cur_block) * CONFIG_SLOT_STRIDE;
            if off + CONFIG_SLOT_STRIDE <= NVM_SIZE {
                self.data[off..off + CONFIG_SLOT_STRIDE].copy_from_slice(block);
                self.session.cur_block = self.session.cur_block.saturating_add(1);
                return 0x00;
            }
        }
        0x80
    }

    /// Handle S-cmd `0x43 CloseConfig` (`ps2sdk` `cdvdman.c` L8517–8526).
    pub fn close_config(&mut self) -> u8 {
        self.session = ConfigSession::default();
        0x00
    }
}

/// 8-bit wrapping sum checksum verified by `CDVDMAN` (`ps2sdk` `cdvdman.c` L8535–8537, `FETCHED`).
#[inline]
pub fn config_block_checksum(payload: &[u8]) -> u8 {
    let mut sum = 0u8;
    for &b in payload {
        sum = sum.wrapping_add(b);
    }
    sum
}

/// Clean-room 12-byte region parameters matching `region` for S-cmd `0x36` (`H-CDVD-03`).
pub const fn clean_room_region_params(region: BiosRegion) -> [u8; 12] {
    match region {
        BiosRegion::Japan => *b"JJjpnJJ\0\0\0\0\0",
        BiosRegion::America => *b"AAengAA\0\0\0\0\0",
        BiosRegion::Europe => *b"EEengEE\0\0\0\0\0",
        BiosRegion::China => *b"CCchiCC\0\0\0\0\0",
        BiosRegion::Asia => *b"HHengHH\0\0\0\0\0",
        BiosRegion::Tool | BiosRegion::Unknown(_) => *b"JJjpnJJ\0\0\0\0\0",
    }
}

/// Synthesize a clean-room 4-byte Mechacon version (`0x03:0x00`) when `.mec` is absent
/// (`H-CDVD-01`, `GUESS`).
const fn synthesize_mechacon_version(info: &BiosInfo) -> [u8; 4] {
    let region_byte = info.region.mechacon_region_byte();
    match info.generation {
        // Early DSP Mechacon (< 0x01_05_00 so sceCdRM cleanly skips S-cmd 0x17 per cdvdman.c L7288).
        BiosGeneration::ProtoKernel => [region_byte, 0x01, 0x01, 0x00],
        // Fat DSP Mechacon (v3.06).
        BiosGeneration::FatDsp => [region_byte, 0x03, 0x06, 0x00],
        // Slim/Late Dragon Mechacon (v6.00).
        BiosGeneration::SlimDragon => [region_byte, 0x06, 0x00, 0x00],
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bios::{parse_bios_info_from_slice, tests::build_synthetic_rom};

    #[test]
    fn open_read_write_close_config_verifies_15_byte_checksum() {
        let rom = build_synthetic_rom(b"0160AC20020426\n\0");
        let info = parse_bios_info_from_slice(&rom).expect("parse romver");
        let mut nvm = NvmState::for_bios(&info, None);

        // Open block 1 (`eeconf.c`: slot 0 = `ps1drv`, slot 1 = PS2 OSD) for reading 2 blocks.
        assert_eq!(nvm.open_config(0, 1, 2), 0x00);
        let blk0 = nvm.read_config_block();
        assert_eq!(blk0[15], config_block_checksum(&blk0[..15]));
        let blk1 = nvm.read_config_block();
        assert_eq!(blk1[15], config_block_checksum(&blk1[..15]));
        // Verify OSD2 PS2 block: japLanguage=1 + OSD2 bit 5, language=1 (EN), version=1, setup-complete bit 7.
        assert_eq!(blk1[0] & 0x30, 0x30);
        assert_eq!(blk1[1] & 0x1F, 1);
        assert_eq!((blk1[1] >> 5) & 0x07, 1);
        assert_ne!(blk1[2] & 0x80, 0, "setup-complete bit 7 must be set");
        assert_eq!(nvm.close_config(), 0x00);

        // Write block 0 with valid checksum, then reject bad checksum.
        assert_eq!(nvm.open_config(1, 0, 1), 0x00);
        let mut bad = [0x11u8; 16];
        bad[15] = config_block_checksum(&bad[..15]).wrapping_add(1);
        assert_eq!(nvm.write_config_block(&bad), 0x80);

        let mut good = [0u8; 16];
        for (i, slot) in good[..15].iter_mut().enumerate() {
            *slot = (i as u8) + 1;
        }
        good[15] = config_block_checksum(&good[..15]);
        assert_eq!(nvm.write_config_block(&good), 0x00);
        assert_eq!(nvm.close_config(), 0x00);

        // Read back block 0 and verify exact round-trip.
        assert_eq!(nvm.open_config(0, 0, 1), 0x00);
        assert_eq!(nvm.read_config_block(), good);
        assert_eq!(nvm.close_config(), 0x00);
    }

    #[test]
    fn raw_nvm_word_and_id_accessors_roundtrip() {
        let mut nvm = NvmState::new_default();
        assert!(nvm.write_word_be(0x10, 0xCAFE));
        assert_eq!(nvm.read_word_be(0x10), Some(0xCAFE));
        assert_eq!(nvm.data[0x20], 0xCA);
        assert_eq!(nvm.data[0x21], 0xFE);
        assert_eq!(nvm.read_word_be(512), None);

        let cid = [1, 2, 3, 4, 5, 6, 7, 8];
        nvm.write_console_id(&cid);
        assert_eq!(nvm.read_console_id(), cid);

        let iid = [8, 7, 6, 5, 4, 3, 2, 1];
        nvm.write_ilink_id(&iid);
        assert_eq!(nvm.read_ilink_id(), iid);
    }
}

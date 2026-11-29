//! Clean-room three-tier runtime `GameDb` and per-game TOML configuration loader.
//!
//! Architectural & legal invariants (`AGENTS.md`, `docs/PS2_BLUEPRINT.md` §3):
//! - Strictly clean-room schema loaded optionally from user-supplied runtime paths; NEVER bundles
//!   or parses GPL-licensed compatibility databases such as `GameIndex.yaml`.
//! - Every override field maps strictly to an already-implemented emulator capability and is
//!   resolved **once** at immutable session initialization (zero runtime branches in hot JIT/GS
//!   loops).
//! - Unknown keys, duplicate TOML keys, out-of-range values, malformed serials/CRC-32s, and files
//!   exceeding [`MAX_CONFIG_FILE_BYTES`] (`4 MiB`, enforced via `File::take` with zero silent
//!   truncation) are all hard errors.
//! - Auto-discovered per-game paths `<config_dir>/<SERIAL>.toml` can ONLY be constructed from a
//!   strictly parsed [`GameSerial`] (`^[A-Z]{4}-[0-9]{5}$`), preventing path traversal by
//!   construction.

#![forbid(unsafe_code)]

use std::collections::BTreeMap;
use std::fmt;
use std::fs::File;
use std::io::Read;
use std::path::{Path, PathBuf};

use ps2_gs::BlendAccuracy;
use serde::Deserialize;
use thiserror::Error;

use crate::ee::{EeCycleRate, MAX_EE_CYCLE_RATE_PCT, MIN_EE_CYCLE_RATE_PCT};

/// Explicit file-size cap (`4 MiB`) enforced on every runtime `GameDb` and per-game TOML file.
pub const MAX_CONFIG_FILE_BYTES: u64 = 4 * 1024 * 1024;
/// Explicit upper bound on total entries stored inside a single [`GameDb`] file.
pub const MAX_GAMEDB_ENTRIES: usize = 16_384;
/// Explicit upper bound on optional human-readable `note` metadata length in bytes.
pub const MAX_NOTE_BYTES: usize = 1_024;

/// Strictly validated PlayStation 2 disc serial matching `^[A-Z]{4}-[0-9]{5}$` (e.g. `SLUS-21782`).
#[derive(Copy, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct GameSerial([u8; 10]);

impl GameSerial {
    /// Parse a normalized serial string strictly matching `^[A-Z]{4}-[0-9]{5}$`.
    pub fn parse(raw: &str) -> Result<Self, GameDbError> {
        let bytes = raw.as_bytes();
        if bytes.len() != 10
            || !bytes[0..4].iter().all(u8::is_ascii_uppercase)
            || bytes[4] != b'-'
            || !bytes[5..10].iter().all(u8::is_ascii_digit)
        {
            return Err(GameDbError::InvalidSerial(raw.to_owned()));
        }
        let mut out = [0u8; 10];
        out.copy_from_slice(bytes);
        Ok(Self(out))
    }

    /// View this validated serial as an ASCII `&str`.
    #[inline]
    pub fn as_str(&self) -> &str {
        // Every byte was validated ASCII (`A..=Z`, `'-'`, `0..=9`) in `Self::parse`.
        std::str::from_utf8(&self.0).unwrap_or("")
    }

    /// Construct the safe auto-lookup per-game path `<config_dir>/<SERIAL>.toml`.
    ///
    /// Path traversal is impossible because `self.as_str()` is guaranteed to match
    /// `^[A-Z]{4}-[0-9]{5}$` (no `/`, `\`, `..`, `:`, or NUL bytes).
    pub fn config_path_in(&self, config_dir: &Path) -> PathBuf {
        config_dir.join(format!("{}.toml", self.as_str()))
    }
}

impl fmt::Debug for GameSerial {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "GameSerial({:?})", self.as_str())
    }
}

impl fmt::Display for GameSerial {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Strictly validated 8-hex-digit `BOOT2` ELF IEEE CRC-32 identifier (e.g. `"B2E0C1F3"` or `"0xB2E0C1F3"`).
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct BootElfCrc32(pub u32);

impl BootElfCrc32 {
    /// Parse an 8-hex-digit CRC-32 token (with optional `0x`/`0X` prefix).
    pub fn parse(raw: &str) -> Result<Self, GameDbError> {
        let hex = raw
            .strip_prefix("0x")
            .or_else(|| raw.strip_prefix("0X"))
            .unwrap_or(raw);
        if hex.len() != 8 || !hex.bytes().all(|b| b.is_ascii_hexdigit()) {
            return Err(GameDbError::InvalidCrc32(raw.to_owned()));
        }
        let val =
            u32::from_str_radix(hex, 16).map_err(|_| GameDbError::InvalidCrc32(raw.to_owned()))?;
        Ok(Self(val))
    }
}

impl fmt::Display for BootElfCrc32 {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{:08X}", self.0)
    }
}

/// Vulkan alpha-blending accuracy specialization mapped 1:1 to [`ps2_gs::BlendAccuracy`].
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GameBlendAccuracy {
    #[default]
    DualSrcFast,
    ExactFeedback,
}

impl From<GameBlendAccuracy> for BlendAccuracy {
    #[inline]
    fn from(val: GameBlendAccuracy) -> Self {
        match val {
            GameBlendAccuracy::DualSrcFast => BlendAccuracy::DualSrcFast,
            GameBlendAccuracy::ExactFeedback => BlendAccuracy::ExactFeedback,
        }
    }
}

impl From<BlendAccuracy> for GameBlendAccuracy {
    #[inline]
    fn from(val: BlendAccuracy) -> Self {
        match val {
            BlendAccuracy::DualSrcFast => GameBlendAccuracy::DualSrcFast,
            BlendAccuracy::ExactFeedback => GameBlendAccuracy::ExactFeedback,
        }
    }
}

/// Compile-time EE COP1 floating-point lowering specialization (acyclic mirror of `ps2_jit::JitFpuMode`).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GameFpuMode {
    #[default]
    Exact,
    FastHostClamp,
}

/// Partial per-game override set. Every field maps strictly to an implemented subsystem setting.
#[derive(Clone, Debug, Default, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GameOverrides {
    /// Emotion Engine cycle-rate percentage (`50..=300`; default `100`).
    pub ee_cycle_rate_pct: Option<u16>,
    /// Vulkan alpha-blending specialization (`dual_src_fast` | `exact_feedback`).
    pub blend_accuracy: Option<GameBlendAccuracy>,
    /// Enable Thread-2 lock-free `MTVU` (`VIF1`/`VU1`) worker.
    pub mtvu: Option<bool>,
    /// Enable Thread-3 lock-free `MTGS` worker.
    pub mtgs: Option<bool>,
    /// Enable cycle-exact idle-poll fast-forward on whitelisted event-driven MMIO poll loops.
    pub idle_skip: Option<bool>,
    /// Compile-time COP1 lowering mode (`exact` | `fast_host_clamp`).
    pub jit_fpu_mode: Option<GameFpuMode>,
    /// Optional human-readable local measurement note for traceability (max `1,024` bytes).
    pub note: Option<String>,
}

impl GameOverrides {
    /// Validate all present override values against their strict domain bounds.
    pub fn validate(&self) -> Result<(), GameDbError> {
        if let Some(pct) = self.ee_cycle_rate_pct {
            if EeCycleRate::new(pct).is_none() {
                return Err(GameDbError::InvalidCycleRate {
                    value: pct,
                    min: MIN_EE_CYCLE_RATE_PCT,
                    max: MAX_EE_CYCLE_RATE_PCT,
                });
            }
        }
        if let Some(ref note) = self.note {
            if note.len() > MAX_NOTE_BYTES {
                return Err(GameDbError::NoteTooLong {
                    len: note.len(),
                    max: MAX_NOTE_BYTES,
                });
            }
        }
        Ok(())
    }

    /// Overlay every `Some(..)` field from `higher` onto `self`, preserving lower-tier fields where
    /// `higher` is `None`.
    pub fn merge_from(&mut self, higher: &Self) {
        if higher.ee_cycle_rate_pct.is_some() {
            self.ee_cycle_rate_pct = higher.ee_cycle_rate_pct;
        }
        if higher.blend_accuracy.is_some() {
            self.blend_accuracy = higher.blend_accuracy;
        }
        if higher.mtvu.is_some() {
            self.mtvu = higher.mtvu;
        }
        if higher.mtgs.is_some() {
            self.mtgs = higher.mtgs;
        }
        if higher.idle_skip.is_some() {
            self.idle_skip = higher.idle_skip;
        }
        if higher.jit_fpu_mode.is_some() {
            self.jit_fpu_mode = higher.jit_fpu_mode;
        }
        if higher.note.is_some() {
            self.note = higher.note.clone();
        }
    }

    /// Parse and validate a standalone per-game TOML override string.
    pub fn from_toml_str(src: &str) -> Result<Self, GameDbError> {
        let parsed: Self = toml::from_str(src).map_err(|err| GameDbError::TomlParse {
            source_label: "<memory>".to_owned(),
            message: err.to_string(),
        })?;
        parsed.validate()?;
        Ok(parsed)
    }

    /// Load and validate a standalone per-game TOML override file, enforcing
    /// [`MAX_CONFIG_FILE_BYTES`] via `File::take` (zero silent truncation).
    pub fn from_toml_file(path: &Path) -> Result<Self, GameDbError> {
        let text = read_bounded_utf8_file(path)?;
        let parsed: Self = toml::from_str(&text).map_err(|err| GameDbError::TomlParse {
            source_label: path.display().to_string(),
            message: err.to_string(),
        })?;
        parsed.validate()?;
        Ok(parsed)
    }
}

/// Immutable session-init specialization constants resolved once before emulation starts.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ResolvedGameConfig {
    pub ee_cycle_rate: EeCycleRate,
    pub blend_accuracy: BlendAccuracy,
    pub mtvu: bool,
    pub mtgs: bool,
    pub idle_skip: bool,
    pub jit_fpu_mode: GameFpuMode,
    pub note: Option<String>,
    pub matched_gamedb_serial: bool,
    pub matched_gamedb_crc32: bool,
    pub applied_per_game_file: bool,
}

impl Default for ResolvedGameConfig {
    fn default() -> Self {
        Self {
            ee_cycle_rate: EeCycleRate::default(),
            blend_accuracy: BlendAccuracy::DualSrcFast,
            mtvu: false,
            mtgs: false,
            idle_skip: true,
            jit_fpu_mode: GameFpuMode::Exact,
            note: None,
            matched_gamedb_serial: false,
            matched_gamedb_crc32: false,
            applied_per_game_file: false,
        }
    }
}

impl ResolvedGameConfig {
    fn apply_overrides(&mut self, ov: &GameOverrides) {
        if let Some(pct) = ov.ee_cycle_rate_pct {
            if let Some(rate) = EeCycleRate::new(pct) {
                self.ee_cycle_rate = rate;
            }
        }
        if let Some(acc) = ov.blend_accuracy {
            self.blend_accuracy = acc.into();
        }
        if let Some(mtvu) = ov.mtvu {
            self.mtvu = mtvu;
        }
        if let Some(mtgs) = ov.mtgs {
            self.mtgs = mtgs;
        }
        if let Some(idle_skip) = ov.idle_skip {
            self.idle_skip = idle_skip;
        }
        if let Some(fpu) = ov.jit_fpu_mode {
            self.jit_fpu_mode = fpu;
        }
        if let Some(ref note) = ov.note {
            self.note = Some(note.clone());
        }
    }
}

#[derive(Debug, Default, Deserialize)]
#[serde(deny_unknown_fields)]
struct RawGameDb {
    #[serde(default)]
    games: BTreeMap<String, RawGameDbEntry>,
    #[serde(default)]
    crc32: BTreeMap<String, GameOverrides>,
}

#[derive(Debug, Default, Deserialize)]
#[serde(deny_unknown_fields)]
struct RawGameDbEntry {
    ee_cycle_rate_pct: Option<u16>,
    blend_accuracy: Option<GameBlendAccuracy>,
    mtvu: Option<bool>,
    mtgs: Option<bool>,
    idle_skip: Option<bool>,
    jit_fpu_mode: Option<GameFpuMode>,
    note: Option<String>,
    #[serde(default)]
    crc32: BTreeMap<String, GameOverrides>,
}

/// Validated serial entry stored inside a [`GameDb`], with optional per-`BOOT2`-ELF CRC-32 overrides.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct GameDbEntry {
    pub overrides: GameOverrides,
    pub crc32_overrides: BTreeMap<BootElfCrc32, GameOverrides>,
}

/// Optional, user-supplied clean-room runtime compatibility database loaded from TOML.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct GameDb {
    games: BTreeMap<GameSerial, GameDbEntry>,
    crc32: BTreeMap<BootElfCrc32, GameOverrides>,
}

impl GameDb {
    /// Construct an empty in-memory [`GameDb`] (zero built-in entries).
    pub fn empty() -> Self {
        Self::default()
    }

    /// Number of serial-keyed `[games."..."]` entries.
    #[inline]
    pub fn serial_entry_count(&self) -> usize {
        self.games.len()
    }

    /// Number of top-level `[crc32."..."]` entries.
    #[inline]
    pub fn crc32_entry_count(&self) -> usize {
        self.crc32.len()
    }

    /// Parse and validate a clean-room `GameDb` TOML document from an in-memory string.
    pub fn from_toml_str(src: &str) -> Result<Self, GameDbError> {
        Self::parse_toml_inner(src, "<memory>")
    }

    /// Load and validate a clean-room `GameDb` TOML file from disk, strictly enforcing
    /// [`MAX_CONFIG_FILE_BYTES`] via `File::take` (zero silent truncation).
    pub fn from_toml_file(path: &Path) -> Result<Self, GameDbError> {
        let text = read_bounded_utf8_file(path)?;
        Self::parse_toml_inner(&text, &path.display().to_string())
    }

    fn parse_toml_inner(src: &str, label: &str) -> Result<Self, GameDbError> {
        let raw: RawGameDb = toml::from_str(src).map_err(|err| GameDbError::TomlParse {
            source_label: label.to_owned(),
            message: err.to_string(),
        })?;

        let mut total_entries = raw.crc32.len();
        let mut games = BTreeMap::new();
        for (serial_str, raw_entry) in raw.games {
            total_entries = total_entries
                .saturating_add(1)
                .saturating_add(raw_entry.crc32.len());
            if total_entries > MAX_GAMEDB_ENTRIES {
                return Err(GameDbError::TooManyEntries {
                    count: total_entries,
                    max: MAX_GAMEDB_ENTRIES,
                });
            }
            let serial = GameSerial::parse(&serial_str)?;
            let overrides = GameOverrides {
                ee_cycle_rate_pct: raw_entry.ee_cycle_rate_pct,
                blend_accuracy: raw_entry.blend_accuracy,
                mtvu: raw_entry.mtvu,
                mtgs: raw_entry.mtgs,
                idle_skip: raw_entry.idle_skip,
                jit_fpu_mode: raw_entry.jit_fpu_mode,
                note: raw_entry.note,
            };
            overrides.validate()?;

            let mut crc32_overrides = BTreeMap::new();
            for (crc_str, crc_ov) in raw_entry.crc32 {
                let crc = BootElfCrc32::parse(&crc_str)?;
                crc_ov.validate()?;
                if crc32_overrides.insert(crc, crc_ov).is_some() {
                    return Err(GameDbError::DuplicateKey(format!(
                        "games.{serial}.crc32.{crc}"
                    )));
                }
            }
            if games
                .insert(
                    serial,
                    GameDbEntry {
                        overrides,
                        crc32_overrides,
                    },
                )
                .is_some()
            {
                return Err(GameDbError::DuplicateKey(format!("games.{serial}")));
            }
        }

        if total_entries > MAX_GAMEDB_ENTRIES {
            return Err(GameDbError::TooManyEntries {
                count: total_entries,
                max: MAX_GAMEDB_ENTRIES,
            });
        }

        let mut crc32 = BTreeMap::new();
        for (crc_str, crc_ov) in raw.crc32 {
            let crc = BootElfCrc32::parse(&crc_str)?;
            crc_ov.validate()?;
            if crc32.insert(crc, crc_ov).is_some() {
                return Err(GameDbError::DuplicateKey(format!("crc32.{crc}")));
            }
        }

        Ok(Self { games, crc32 })
    }

    /// Resolve immutable session configuration according to strict precedence:
    /// `defaults < gamedb serial < gamedb crc32 (top-level < serial-scoped) < per-game file < explicit CLI`.
    pub fn resolve(
        &self,
        serial: Option<&GameSerial>,
        boot_elf_crc32: Option<u32>,
        per_game: Option<&GameOverrides>,
        explicit_cli: &GameOverrides,
    ) -> Result<ResolvedGameConfig, GameDbError> {
        explicit_cli.validate()?;
        if let Some(pg) = per_game {
            pg.validate()?;
        }

        let mut resolved = ResolvedGameConfig::default();

        // Tier 2a: GameDb serial match.
        let serial_entry = serial.and_then(|s| self.games.get(s));
        if let Some(entry) = serial_entry {
            resolved.apply_overrides(&entry.overrides);
            resolved.matched_gamedb_serial = true;
        }

        // Tier 2b: GameDb BOOT2 ELF CRC-32 match (top-level, then serial-scoped).
        if let Some(crc_val) = boot_elf_crc32 {
            let crc_key = BootElfCrc32(crc_val);
            if let Some(global_crc) = self.crc32.get(&crc_key) {
                resolved.apply_overrides(global_crc);
                resolved.matched_gamedb_crc32 = true;
            }
            if let Some(entry) = serial_entry {
                if let Some(scoped_crc) = entry.crc32_overrides.get(&crc_key) {
                    resolved.apply_overrides(scoped_crc);
                    resolved.matched_gamedb_crc32 = true;
                }
            }
        }

        // Tier 3: Per-game TOML override file.
        if let Some(pg) = per_game {
            resolved.apply_overrides(pg);
            resolved.applied_per_game_file = true;
        }

        // Tier 4: Explicit CLI flags.
        resolved.apply_overrides(explicit_cli);

        Ok(resolved)
    }
}

/// Auto-discover and load `<config_dir>/<SERIAL>.toml` after strictly validating `raw_serial`
/// against `^[A-Z]{4}-[0-9]{5}$` (preventing path traversal before touching the filesystem).
///
/// Returns `Ok(None)` if the target file does not exist; returns `Err` on invalid serial, I/O
/// failure, oversized file (`> 4 MiB`), or invalid/unknown TOML fields.
pub fn load_per_game_override_for_serial(
    config_dir: &Path,
    raw_serial: &str,
) -> Result<Option<(PathBuf, GameOverrides)>, GameDbError> {
    let serial = GameSerial::parse(raw_serial)?;
    let path = serial.config_path_in(config_dir);
    match File::open(&path) {
        Ok(file) => {
            let text = read_bounded_utf8_from_file(file, &path)?;
            let parsed: GameOverrides =
                toml::from_str(&text).map_err(|err| GameDbError::TomlParse {
                    source_label: path.display().to_string(),
                    message: err.to_string(),
                })?;
            parsed.validate()?;
            Ok(Some((path, parsed)))
        }
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(source) => Err(GameDbError::Io { path, source }),
    }
}

fn read_bounded_utf8_file(path: &Path) -> Result<String, GameDbError> {
    let file = File::open(path).map_err(|source| GameDbError::Io {
        path: path.to_path_buf(),
        source,
    })?;
    read_bounded_utf8_from_file(file, path)
}

fn read_bounded_utf8_from_file(file: File, path: &Path) -> Result<String, GameDbError> {
    let mut buf = Vec::new();
    let mut limited = file.take(MAX_CONFIG_FILE_BYTES.saturating_add(1));
    limited
        .read_to_end(&mut buf)
        .map_err(|source| GameDbError::Io {
            path: path.to_path_buf(),
            source,
        })?;
    if (buf.len() as u64) > MAX_CONFIG_FILE_BYTES {
        return Err(GameDbError::FileTooLarge {
            path: path.to_path_buf(),
            max_bytes: MAX_CONFIG_FILE_BYTES,
        });
    }
    String::from_utf8(buf).map_err(|_| GameDbError::InvalidUtf8 {
        path: path.to_path_buf(),
    })
}

/// Hard errors produced while loading or validating `GameDb` and per-game TOML files.
#[derive(Debug, Error)]
pub enum GameDbError {
    #[error("I/O error reading config '{path}': {source}")]
    Io {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },
    #[error("config file '{path}' exceeds maximum allowed size of {max_bytes} bytes")]
    FileTooLarge { path: PathBuf, max_bytes: u64 },
    #[error("config file '{path}' is not valid UTF-8")]
    InvalidUtf8 { path: PathBuf },
    #[error("TOML parse error in '{source_label}': {message}")]
    TomlParse {
        source_label: String,
        message: String,
    },
    #[error("invalid PS2 serial '{0}' (expected strict ^[A-Z]{{4}}-[0-9]{{5}}$ format)")]
    InvalidSerial(String),
    #[error("invalid BOOT2 ELF CRC-32 '{0}' (expected 8 hex digits with optional 0x prefix)")]
    InvalidCrc32(String),
    #[error("duplicate normalized config key '{0}'")]
    DuplicateKey(String),
    #[error("ee_cycle_rate_pct {value} out of range ({min}..={max})")]
    InvalidCycleRate { value: u16, min: u16, max: u16 },
    #[error("note length {len} bytes exceeds maximum {max} bytes")]
    NoteTooLong { len: usize, max: usize },
    #[error("GameDb entry count {count} exceeds maximum {max}")]
    TooManyEntries { count: usize, max: usize },
}

#[cfg(test)]
mod tests {
    use std::fs;
    use std::time::{SystemTime, UNIX_EPOCH};

    use super::*;

    fn unique_temp_dir(tag: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos());
        let dir =
            std::env::temp_dir().join(format!("ps2_gamedb_{tag}_{}_{}", std::process::id(), nanos));
        fs::create_dir_all(&dir).expect("create temp dir");
        dir
    }

    #[test]
    fn serial_and_crc32_strict_validation_prevents_path_traversal() {
        let ok = GameSerial::parse("SLUS-21782").expect("valid serial");
        assert_eq!(ok.as_str(), "SLUS-21782");
        let p = ok.config_path_in(Path::new("cfg"));
        assert_eq!(p, Path::new("cfg").join("SLUS-21782.toml"));

        for bad in [
            "",
            "../SLUS-21782",
            "SLUS/21782",
            "SLUS\\21782",
            "slus-21782",
            "SLUS_21782",
            "SLUS-2178",
            "SLUS-217820",
            "SLUS-2178A",
            "1LUS-21782",
            "SLUS-21782\0",
            "..",
        ] {
            assert!(
                matches!(GameSerial::parse(bad), Err(GameDbError::InvalidSerial(_))),
                "serial '{bad}' must be rejected"
            );
        }

        assert_eq!(BootElfCrc32::parse("B2E0C1F3").unwrap().0, 0xB2E0_C1F3);
        assert_eq!(BootElfCrc32::parse("0xb2e0c1f3").unwrap().0, 0xB2E0_C1F3);
        assert_eq!(BootElfCrc32::parse("0X00000001").unwrap().0, 0x0000_0001);
        for bad_crc in ["", "B2E0C1F", "B2E0C1F30", "ZZZZZZZZ", "0x1234"] {
            assert!(
                matches!(
                    BootElfCrc32::parse(bad_crc),
                    Err(GameDbError::InvalidCrc32(_))
                ),
                "crc '{bad_crc}' must be rejected"
            );
        }
    }

    #[test]
    fn five_tier_precedence_and_all_six_fields_resolve_accurately() {
        let db_toml = r#"
[games."SLUS-21782"]
ee_cycle_rate_pct = 125
blend_accuracy = "exact_feedback"
mtvu = true
mtgs = true
idle_skip = false
jit_fpu_mode = "fast_host_clamp"
note = "Serial tier measurement"

[games."SLUS-21782".crc32."B2E0C1F3"]
ee_cycle_rate_pct = 150
idle_skip = true
note = "Serial+CRC32 tier measurement"

[crc32."B2E0C1F3"]
ee_cycle_rate_pct = 135
jit_fpu_mode = "exact"
note = "Global CRC32 tier"
"#;
        let db = GameDb::from_toml_str(db_toml).expect("valid GameDb TOML");
        assert_eq!(db.serial_entry_count(), 1);
        assert_eq!(db.crc32_entry_count(), 1);

        let serial = GameSerial::parse("SLUS-21782").unwrap();

        // 1. Defaults only (no match).
        let def = db
            .resolve(None, None, None, &GameOverrides::default())
            .unwrap();
        assert_eq!(def, ResolvedGameConfig::default());

        // 2. Serial match only (no CRC-32).
        let by_serial = db
            .resolve(Some(&serial), None, None, &GameOverrides::default())
            .unwrap();
        assert_eq!(by_serial.ee_cycle_rate.pct(), 125);
        assert_eq!(by_serial.blend_accuracy, BlendAccuracy::ExactFeedback);
        assert!(by_serial.mtvu);
        assert!(by_serial.mtgs);
        assert!(!by_serial.idle_skip);
        assert_eq!(by_serial.jit_fpu_mode, GameFpuMode::FastHostClamp);
        assert_eq!(by_serial.note.as_deref(), Some("Serial tier measurement"));
        assert!(by_serial.matched_gamedb_serial);
        assert!(!by_serial.matched_gamedb_crc32);

        // 3. Serial + CRC-32: global CRC-32 overrides jit_fpu_mode -> Exact, then serial-scoped
        //    CRC-32 overrides ee_cycle_rate_pct -> 150 and idle_skip -> true.
        let by_crc = db
            .resolve(
                Some(&serial),
                Some(0xB2E0_C1F3),
                None,
                &GameOverrides::default(),
            )
            .unwrap();
        assert_eq!(by_crc.ee_cycle_rate.pct(), 150);
        assert_eq!(by_crc.blend_accuracy, BlendAccuracy::ExactFeedback);
        assert!(by_crc.mtvu);
        assert!(by_crc.mtgs);
        assert!(by_crc.idle_skip);
        assert_eq!(by_crc.jit_fpu_mode, GameFpuMode::Exact);
        assert_eq!(
            by_crc.note.as_deref(),
            Some("Serial+CRC32 tier measurement")
        );
        assert!(by_crc.matched_gamedb_serial);
        assert!(by_crc.matched_gamedb_crc32);

        // 4. Per-game TOML file beats GameDb tiers on specified fields, preserving unspecified ones.
        let per_game = GameOverrides::from_toml_str(
            r#"
ee_cycle_rate_pct = 75
mtvu = false
note = "Per-game local override"
"#,
        )
        .unwrap();
        let with_pg = db
            .resolve(
                Some(&serial),
                Some(0xB2E0_C1F3),
                Some(&per_game),
                &GameOverrides::default(),
            )
            .unwrap();
        assert_eq!(with_pg.ee_cycle_rate.pct(), 75);
        assert!(!with_pg.mtvu);
        assert!(with_pg.mtgs);
        assert_eq!(with_pg.blend_accuracy, BlendAccuracy::ExactFeedback);
        assert!(with_pg.applied_per_game_file);

        // 5. Explicit CLI overrides beat everything.
        let cli = GameOverrides {
            ee_cycle_rate_pct: Some(200),
            blend_accuracy: Some(GameBlendAccuracy::DualSrcFast),
            ..GameOverrides::default()
        };
        let final_cfg = db
            .resolve(Some(&serial), Some(0xB2E0_C1F3), Some(&per_game), &cli)
            .unwrap();
        assert_eq!(final_cfg.ee_cycle_rate.pct(), 200);
        assert_eq!(final_cfg.blend_accuracy, BlendAccuracy::DualSrcFast);
        assert!(!final_cfg.mtvu);
        assert!(final_cfg.mtgs);
    }

    #[test]
    fn rejects_unknown_keys_out_of_range_rates_and_duplicate_normalized_crcs() {
        // Unknown key in per-game config -> hard error.
        assert!(matches!(
            GameOverrides::from_toml_str("ee_cycle_rate_pct = 100\nunknown_flag = true\n"),
            Err(GameDbError::TomlParse { .. })
        ));
        // Unknown top-level section in GameDb -> hard error.
        assert!(matches!(
            GameDb::from_toml_str("[mystery]\nfoo = 1\n"),
            Err(GameDbError::TomlParse { .. })
        ));
        // Unknown key inside a GameDb game entry -> hard error.
        assert!(matches!(
            GameDb::from_toml_str("[games.\"SLUS-21782\"]\nspeedhack = true\n"),
            Err(GameDbError::TomlParse { .. })
        ));
        // Out-of-range ee_cycle_rate_pct -> hard error.
        assert!(matches!(
            GameOverrides::from_toml_str("ee_cycle_rate_pct = 49\n"),
            Err(GameDbError::InvalidCycleRate { value: 49, .. })
        ));
        assert!(matches!(
            GameOverrides::from_toml_str("ee_cycle_rate_pct = 301\n"),
            Err(GameDbError::InvalidCycleRate { value: 301, .. })
        ));
        // Invalid enum value -> hard error.
        assert!(matches!(
            GameOverrides::from_toml_str("blend_accuracy = \"ultra\"\n"),
            Err(GameDbError::TomlParse { .. })
        ));
        // Duplicate raw TOML key -> hard error.
        assert!(matches!(
            GameOverrides::from_toml_str("mtvu = true\nmtvu = false\n"),
            Err(GameDbError::TomlParse { .. })
        ));
        // Duplicate normalized CRC-32 (0x prefix vs bare uppercase) -> hard error.
        assert!(matches!(
            GameDb::from_toml_str(
                "[crc32.\"B2E0C1F3\"]\nmtvu = true\n[crc32.\"0xb2e0c1f3\"]\nmtgs = true\n"
            ),
            Err(GameDbError::DuplicateKey(_))
        ));
        // Oversized note -> hard error.
        let huge_note = format!("note = \"{}\"\n", "a".repeat(MAX_NOTE_BYTES + 1));
        assert!(matches!(
            GameOverrides::from_toml_str(&huge_note),
            Err(GameDbError::NoteTooLong { .. })
        ));
    }

    #[test]
    fn oversized_files_above_4mib_fail_hard_without_truncation_and_auto_lookup_works() {
        let dir = unique_temp_dir("limits_and_lookup");

        // 1. Exact 4 MiB boundary passes; 4 MiB + 1 byte must return `FileTooLarge` (never truncate).
        let exact_path = dir.join("exact_4mib.toml");
        let exact = vec![b'#'; MAX_CONFIG_FILE_BYTES as usize];
        fs::write(&exact_path, &exact).expect("write exact 4 MiB file");
        assert_eq!(
            GameDb::from_toml_file(&exact_path)
                .expect("exact 4 MiB file must succeed")
                .serial_entry_count(),
            0
        );
        assert_eq!(
            GameOverrides::from_toml_file(&exact_path).expect("exact 4 MiB override must succeed"),
            GameOverrides::default()
        );

        let big_path = dir.join("oversized.toml");
        let big = vec![b'#'; (MAX_CONFIG_FILE_BYTES as usize) + 1];
        fs::write(&big_path, &big).expect("write oversized file");

        assert!(matches!(
            GameDb::from_toml_file(&big_path),
            Err(GameDbError::FileTooLarge { max_bytes, .. }) if max_bytes == MAX_CONFIG_FILE_BYTES
        ));
        assert!(matches!(
            GameOverrides::from_toml_file(&big_path),
            Err(GameDbError::FileTooLarge { max_bytes, .. }) if max_bytes == MAX_CONFIG_FILE_BYTES
        ));

        // 2. Auto-lookup returns `Ok(None)` when file does not exist, rejects invalid serial
        //    without touching the filesystem, and loads `<dir>/SLUS-21782.toml` when present.
        assert!(load_per_game_override_for_serial(&dir, "SLUS-21782")
            .unwrap()
            .is_none());
        assert!(matches!(
            load_per_game_override_for_serial(&dir, "../oversized"),
            Err(GameDbError::InvalidSerial(_))
        ));

        let pg_path = dir.join("SLUS-21782.toml");
        fs::write(
            &pg_path,
            "ee_cycle_rate_pct = 150\nblend_accuracy = \"exact_feedback\"\n",
        )
        .expect("write per-game file");
        let (loaded_path, loaded_ov) = load_per_game_override_for_serial(&dir, "SLUS-21782")
            .unwrap()
            .expect("present per-game file");
        assert_eq!(loaded_path, pg_path);
        assert_eq!(loaded_ov.ee_cycle_rate_pct, Some(150));
        assert_eq!(
            loaded_ov.blend_accuracy,
            Some(GameBlendAccuracy::ExactFeedback)
        );

        let _ = fs::remove_dir_all(&dir);
    }
}

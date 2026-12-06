//! Opt-in read-only host environment metadata detection (`feature = "host-env"`).
//!
//! Strictly `#![forbid(unsafe_code)]`, zero external crate dependencies, and zero PII
//! (never reads or emits usernames, hostnames, IP addresses, or filesystem paths).
//! Intended strictly for benchmark/runner binaries (`ps2-autotest`, `ps2-gs-runner`) —
//! never called in emulation hot paths or core libraries.

#![forbid(unsafe_code)]

use std::fmt::Write as _;
#[cfg(target_os = "linux")]
use std::fs::File;
#[cfg(target_os = "linux")]
use std::io::Read as _;
#[cfg(any(target_os = "windows", target_os = "macos"))]
use std::process::Command;

/// Upper bound on bytes read from any OS file or subprocess stdout probe.
const MAX_PROBE_BYTES: usize = 64 * 1024;

/// Upper bound on `/sys/class/power_supply` directory entries scanned on Linux.
#[cfg(target_os = "linux")]
const MAX_POWER_SUPPLY_ENTRIES: usize = 16;

/// Fallback string used whenever a host environment property cannot be queried cleanly.
pub const UNAVAILABLE: &str = "unavailable";

/// Non-PII host hardware and power-mode metadata for benchmark reproducibility.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HostEnvInfo {
    /// Operating system identifier (`std::env::consts::OS`, e.g., `"windows"`, `"linux"`, `"macos"`).
    pub os: &'static str,
    /// CPU architecture identifier (`std::env::consts::ARCH`, e.g., `"x86_64"`, `"aarch64"`).
    pub arch: &'static str,
    /// Human-readable CPU model string (or `"unavailable"`).
    pub cpu_model: String,
    /// Logical hardware threads reported by `std::thread::available_parallelism`.
    pub logical_cores: Option<usize>,
    /// Power source classification (`"ac"`, `"battery"`, `"desktop_or_no_battery"`, or `"unavailable"`).
    pub power_source: String,
    /// Active OS power plan or CPU frequency governor (or `"unavailable"`).
    pub power_plan: String,
}

impl HostEnvInfo {
    /// Return a deterministic fallback instance with all probed fields set to `"unavailable"`.
    pub fn unavailable() -> Self {
        Self {
            os: std::env::consts::OS,
            arch: std::env::consts::ARCH,
            cpu_model: UNAVAILABLE.to_owned(),
            logical_cores: None,
            power_source: UNAVAILABLE.to_owned(),
            power_plan: UNAVAILABLE.to_owned(),
        }
    }

    /// Format a single compact, sanitized key-value line suitable for benchmark headers.
    ///
    /// Escapes quotes/control characters and never includes usernames, hostnames, or host paths.
    pub fn format_compact_line(&self) -> String {
        let mut out = String::with_capacity(128);
        let cpu = sanitize_quoted_field(&self.cpu_model);
        let power = sanitize_token_field(&self.power_source);
        let plan = sanitize_quoted_field(&self.power_plan);
        let _ = write!(
            out,
            "os={} arch={} cpu=\"{cpu}\" cores=",
            self.os, self.arch
        );
        match self.logical_cores {
            Some(c) => {
                let _ = write!(out, "{c}");
            }
            None => {
                out.push_str(UNAVAILABLE);
            }
        }
        let _ = write!(out, " power={power} plan=\"{plan}\"");
        out
    }
}

/// Probe non-PII host environment metadata using read-only OS interfaces.
///
/// Never panics or returns an error; any inaccessible field falls back to `"unavailable"`.
pub fn detect_host_env() -> HostEnvInfo {
    let logical_cores = std::thread::available_parallelism().ok().map(|n| n.get());
    let (cpu_model, power_source, power_plan) = detect_platform_fields();
    HostEnvInfo {
        os: std::env::consts::OS,
        arch: std::env::consts::ARCH,
        cpu_model: non_empty_or_unavailable(cpu_model),
        logical_cores,
        power_source: non_empty_or_unavailable(power_source),
        power_plan: non_empty_or_unavailable(power_plan),
    }
}

fn non_empty_or_unavailable(val: Option<String>) -> String {
    match val {
        Some(s) => {
            let trimmed = collapse_ascii_whitespace(&s);
            if trimmed.is_empty() {
                UNAVAILABLE.to_owned()
            } else {
                trimmed
            }
        }
        None => UNAVAILABLE.to_owned(),
    }
}

fn collapse_ascii_whitespace(input: &str) -> String {
    let mut out = String::with_capacity(input.len().min(128));
    let mut prev_ws = false;
    for ch in input.trim().chars() {
        if ch.is_ascii_control() {
            continue;
        }
        if ch.is_ascii_whitespace() {
            if !prev_ws {
                out.push(' ');
                prev_ws = true;
            }
        } else {
            out.push(ch);
            prev_ws = false;
        }
    }
    out
}

fn sanitize_quoted_field(input: &str) -> String {
    let clean = collapse_ascii_whitespace(input);
    if clean.is_empty() {
        return UNAVAILABLE.to_owned();
    }
    clean.replace('"', "'")
}

fn sanitize_token_field(input: &str) -> String {
    let clean = collapse_ascii_whitespace(input);
    if clean.is_empty() {
        return UNAVAILABLE.to_owned();
    }
    clean
        .chars()
        .map(|c| if c.is_ascii_whitespace() { '_' } else { c })
        .collect()
}

#[cfg(any(target_os = "windows", target_os = "macos"))]
fn run_readonly_command(program: &str, args: &[&str]) -> Option<String> {
    let output = Command::new(program).args(args).output().ok()?;
    if !output.status.success() {
        return None;
    }
    let slice = &output.stdout[..output.stdout.len().min(MAX_PROBE_BYTES)];
    Some(String::from_utf8_lossy(slice).into_owned())
}

#[cfg(target_os = "linux")]
fn read_bounded_file(path: &std::path::Path) -> Option<String> {
    let file = File::open(path).ok()?;
    let mut buf = Vec::new();
    let mut limited = file.take(MAX_PROBE_BYTES as u64);
    limited.read_to_end(&mut buf).ok()?;
    Some(String::from_utf8_lossy(&buf).into_owned())
}

#[cfg(target_os = "windows")]
fn detect_platform_fields() -> (Option<String>, Option<String>, Option<String>) {
    let cpu = run_readonly_command(
        "reg.exe",
        &[
            "query",
            r"HKLM\HARDWARE\DESCRIPTION\System\CentralProcessor\0",
            "/v",
            "ProcessorNameString",
        ],
    )
    .and_then(|out| parse_windows_reg_processor_name(&out));

    let plan = run_readonly_command("powercfg.exe", &["/getactivescheme"])
        .and_then(|out| parse_windows_powercfg_scheme(&out));

    let power = run_readonly_command(
        "powershell.exe",
        &[
            "-NoProfile",
            "-NonInteractive",
            "-Command",
            "Get-CimInstance -ClassName Win32_Battery -ErrorAction SilentlyContinue | ForEach-Object { $_.BatteryStatus }",
        ],
    )
    .and_then(|out| parse_windows_battery_statuses(&out));

    (cpu, power, plan)
}

#[cfg(target_os = "linux")]
fn detect_platform_fields() -> (Option<String>, Option<String>, Option<String>) {
    let cpu = read_bounded_file(std::path::Path::new("/proc/cpuinfo"))
        .and_then(|text| parse_linux_cpuinfo(&text));

    let plan = read_bounded_file(std::path::Path::new(
        "/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor",
    ))
    .map(|s| collapse_ascii_whitespace(&s))
    .filter(|s| !s.is_empty());

    let power = detect_linux_power_source();
    (cpu, power, plan)
}

#[cfg(target_os = "linux")]
fn detect_linux_power_source() -> Option<String> {
    let entries = std::fs::read_dir("/sys/class/power_supply").ok()?;
    let mut saw_any_battery = false;
    let mut saw_mains_online = false;
    let mut saw_mains_offline = false;
    for entry in entries.take(MAX_POWER_SUPPLY_ENTRIES).flatten() {
        let dir = entry.path();
        let kind = read_bounded_file(&dir.join("type"))
            .map(|s| s.trim().to_ascii_lowercase())
            .unwrap_or_default();
        if kind == "mains" || kind == "ac" {
            if let Some(online) = read_bounded_file(&dir.join("online")) {
                match online.trim() {
                    "1" => saw_mains_online = true,
                    "0" => saw_mains_offline = true,
                    _ => {}
                }
            }
        } else if kind == "battery" {
            saw_any_battery = true;
        }
    }
    if saw_mains_online {
        Some("ac".to_owned())
    } else if saw_mains_offline || saw_any_battery {
        Some("battery".to_owned())
    } else {
        Some("desktop_or_no_battery".to_owned())
    }
}

#[cfg(target_os = "macos")]
fn detect_platform_fields() -> (Option<String>, Option<String>, Option<String>) {
    let cpu = run_readonly_command("sysctl", &["-n", "machdep.cpu.brand_string"])
        .map(|s| collapse_ascii_whitespace(&s))
        .filter(|s| !s.is_empty());
    let power =
        run_readonly_command("pmset", &["-g", "batt"]).and_then(|s| parse_macos_pmset_batt(&s));
    (cpu, power, None)
}

#[cfg(not(any(target_os = "windows", target_os = "linux", target_os = "macos")))]
fn detect_platform_fields() -> (Option<String>, Option<String>, Option<String>) {
    (None, None, None)
}

/// Parse `ProcessorNameString` from `reg.exe query` output.
#[cfg_attr(not(target_os = "windows"), allow(dead_code))]
fn parse_windows_reg_processor_name(output: &str) -> Option<String> {
    for line in output.lines() {
        if let Some(idx) = line.find("REG_SZ") {
            let value = collapse_ascii_whitespace(&line[idx + "REG_SZ".len()..]);
            if !value.is_empty() {
                return Some(value);
            }
        }
    }
    None
}

/// Parse active Windows power plan display name from `powercfg.exe /getactivescheme`.
#[cfg_attr(not(target_os = "windows"), allow(dead_code))]
fn parse_windows_powercfg_scheme(output: &str) -> Option<String> {
    for line in output.lines() {
        if let (Some(open), Some(close)) = (line.rfind('('), line.rfind(')')) {
            if close > open + 1 {
                let name = collapse_ascii_whitespace(&line[open + 1..close]);
                if !name.is_empty() {
                    return Some(name);
                }
            }
        }
    }
    None
}

/// Parse `Win32_Battery.BatteryStatus` codes (one integer per line; empty means no battery).
///
/// CIM codes: `1/4/5` discharging on battery; `2/3/6/7/8/9` AC / charging / fully charged.
#[cfg_attr(not(target_os = "windows"), allow(dead_code))]
fn parse_windows_battery_statuses(output: &str) -> Option<String> {
    let trimmed = output.trim();
    if trimmed.is_empty() {
        return Some("desktop_or_no_battery".to_owned());
    }
    let mut saw_ac = false;
    let mut saw_battery = false;
    let mut saw_valid_code = false;
    for token in trimmed.split(|c: char| c.is_ascii_whitespace() || c == ',') {
        if token.is_empty() {
            continue;
        }
        let Ok(code) = token.parse::<u16>() else {
            return None;
        };
        saw_valid_code = true;
        match code {
            2 | 3 | 6..=9 => saw_ac = true,
            1 | 4 | 5 | 11 => saw_battery = true,
            _ => {}
        }
    }
    if !saw_valid_code {
        None
    } else if saw_ac {
        Some("ac".to_owned())
    } else if saw_battery {
        Some("battery".to_owned())
    } else {
        None
    }
}

/// Parse CPU model name from Linux `/proc/cpuinfo` (`model name`, `Model`, or `Hardware`).
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
fn parse_linux_cpuinfo(text: &str) -> Option<String> {
    for key in ["model name", "Model", "Hardware"] {
        for line in text.lines() {
            if let Some((lhs, rhs)) = line.split_once(':') {
                if lhs.trim() == key {
                    let val = collapse_ascii_whitespace(rhs);
                    if !val.is_empty() {
                        return Some(val);
                    }
                }
            }
        }
    }
    None
}

/// Parse power source from macOS `pmset -g batt`.
#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
fn parse_macos_pmset_batt(text: &str) -> Option<String> {
    if text.contains("AC Power") {
        Some("ac".to_owned())
    } else if text.contains("Battery Power") {
        Some("battery".to_owned())
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn host_env_unavailable_and_formatting_fallbacks_are_sanitized() {
        let fallback = HostEnvInfo::unavailable();
        assert_eq!(fallback.cpu_model, UNAVAILABLE);
        assert_eq!(fallback.power_source, UNAVAILABLE);
        assert_eq!(fallback.power_plan, UNAVAILABLE);
        assert_eq!(fallback.logical_cores, None);
        let line = fallback.format_compact_line();
        assert!(line.contains("cpu=\"unavailable\""), "line={line}");
        assert!(line.contains("cores=unavailable"), "line={line}");
        assert!(line.contains("power=unavailable"), "line={line}");
        assert!(line.contains("plan=\"unavailable\""), "line={line}");

        let dirty = HostEnvInfo {
            os: "windows",
            arch: "x86_64",
            cpu_model: "  Intel \"Core\"\t i7-8750H \r\n ".to_owned(),
            logical_cores: Some(12),
            power_source: "  ac power ".to_owned(),
            power_plan: "   ".to_owned(),
        };
        let clean_line = dirty.format_compact_line();
        assert_eq!(
            clean_line,
            "os=windows arch=x86_64 cpu=\"Intel 'Core' i7-8750H\" cores=12 power=ac_power plan=\"unavailable\""
        );
    }

    #[test]
    fn windows_parsers_handle_valid_and_malformed_outputs() {
        let reg_out = "\r\nHKEY_LOCAL_MACHINE\\HARDWARE\\DESCRIPTION\\System\\CentralProcessor\\0\r\n    ProcessorNameString    REG_SZ    AMD Ryzen 9 8945HX with Radeon Graphics        \r\n";
        assert_eq!(
            parse_windows_reg_processor_name(reg_out).as_deref(),
            Some("AMD Ryzen 9 8945HX with Radeon Graphics")
        );
        assert_eq!(
            parse_windows_reg_processor_name("ERROR: Access denied"),
            None
        );
        assert_eq!(
            parse_windows_reg_processor_name("ProcessorNameString REG_SZ   "),
            None
        );

        let scheme_out = "Power Scheme GUID: 381b4222-f694-41f0-9685-ff5bb260df2e  (Balanced)\r\n";
        assert_eq!(
            parse_windows_powercfg_scheme(scheme_out).as_deref(),
            Some("Balanced")
        );
        assert_eq!(parse_windows_powercfg_scheme("no parens here"), None);
        assert_eq!(parse_windows_powercfg_scheme("GUID ()"), None);

        assert_eq!(
            parse_windows_battery_statuses("2\r\n").as_deref(),
            Some("ac")
        );
        assert_eq!(
            parse_windows_battery_statuses("1\r\n").as_deref(),
            Some("battery")
        );
        assert_eq!(parse_windows_battery_statuses("6\n").as_deref(), Some("ac"));
        assert_eq!(
            parse_windows_battery_statuses("   \r\n").as_deref(),
            Some("desktop_or_no_battery")
        );
        assert_eq!(parse_windows_battery_statuses("not-a-number"), None);
        assert_eq!(parse_windows_battery_statuses("10"), None);
    }

    #[test]
    fn linux_and_macos_parsers_handle_valid_and_missing_outputs() {
        let cpuinfo = "processor\t: 0\nvendor_id\t: GenuineIntel\nmodel name\t: Intel(R) Core(TM) i7-8750H CPU @ 2.20GHz\n";
        assert_eq!(
            parse_linux_cpuinfo(cpuinfo).as_deref(),
            Some("Intel(R) Core(TM) i7-8750H CPU @ 2.20GHz")
        );
        let arm_cpuinfo = "Hardware\t: BCM2712\nModel\t\t: Raspberry Pi 5 Model B Rev 1.0\n";
        assert_eq!(
            parse_linux_cpuinfo(arm_cpuinfo).as_deref(),
            Some("Raspberry Pi 5 Model B Rev 1.0")
        );
        assert_eq!(parse_linux_cpuinfo(""), None);

        assert_eq!(
            parse_macos_pmset_batt(
                "Now drawing from 'AC Power'\n -InternalBattery-0\t100%; charged"
            ),
            Some("ac".to_owned())
        );
        assert_eq!(
            parse_macos_pmset_batt("Now drawing from 'Battery Power'\n -InternalBattery-0\t80%"),
            Some("battery".to_owned())
        );
        assert_eq!(parse_macos_pmset_batt("unexpected output"), None);
    }

    #[test]
    fn detect_host_env_succeeds_without_panicking() {
        let info = detect_host_env();
        assert_eq!(info.os, std::env::consts::OS);
        assert_eq!(info.arch, std::env::consts::ARCH);
        assert!(!info.cpu_model.is_empty());
        assert!(!info.power_source.is_empty());
        assert!(!info.power_plan.is_empty());
        let line = info.format_compact_line();
        assert!(line.starts_with("os="));
        assert!(line.contains("power="));
        assert!(line.contains("plan=\""));
    }
}

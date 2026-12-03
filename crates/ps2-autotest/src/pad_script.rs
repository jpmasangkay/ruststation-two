#![forbid(unsafe_code)]
//! Deterministic VBlank-scheduled DualShock 2 input script parser & evaluator for headless
//! `ps2-autotest --boot-bios --pad-script <FILE>` runs.
//!
//! Scripts are strictly local-only (kept under gitignored `local/`, never committed) and bounded
//! to [`MAX_PAD_SCRIPT_BYTES`] (`256 KiB`) and [`MAX_PAD_SCRIPT_EVENTS`] (`4,096` events).
//!
//! Line grammar (blank lines and `#` comments ignored; VBlank index matches `bus.gs.vblank_count`
//! / column 1 of `--frame-hash-log`):
//! - `[port0|port1] <start>..<end> <btn[,btn,...]>` — hold buttons on half-open `[start, end)`
//! - `[port0|port1] <start>+<len>  <btn[,btn,...]>` — hold buttons for `<len>` VBlanks (`>= 1`)
//! - `[port0|port1] <start>..<end> stick <rx> <ry> <lx> <ly>`
//! - `[port0|port1] <start>+<len>  stick <rx> <ry> <lx> <ly>`

use std::fs::File;
use std::io::Read;
use std::path::Path;

use ps2_core::bus::{Ds2Button, DualShock2InputSnapshot};

/// Maximum accepted byte length for a `--pad-script` file (`256 KiB`).
pub const MAX_PAD_SCRIPT_BYTES: usize = 256 * 1024;

/// Maximum accepted event count in a single `--pad-script` (`4,096` events).
pub const MAX_PAD_SCRIPT_EVENTS: usize = 4_096;

/// Supported DualShock 2 port count (`port0` and `port1`).
pub const MAX_PAD_PORTS: usize = 2;

/// Scheduled controller action active over a half-open `[start_vblank, end_vblank)` interval.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum PadAction {
    /// Active-high (`1 = pressed`) 16-bit button bitmask (`Ds2Button::bit`).
    Buttons(u16),
    /// Analog stick override `[RX, RY, LX, LY]` (`0x00..=0xFF`, `0x7F` center).
    Sticks([u8; 4]),
}

/// Single validated VBlank-scheduled DualShock 2 input interval.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct PadEvent {
    /// Controller port (`0` or `1`).
    pub port: u8,
    /// Inclusive starting GS VBlank index.
    pub start_vblank: u64,
    /// Exclusive ending GS VBlank index (`end_vblank > start_vblank`).
    pub end_vblank: u64,
    /// Active-high button mask or stick override applied while `start_vblank <= vb < end_vblank`.
    pub action: PadAction,
}

/// Bounded deterministic DualShock 2 input schedule.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PadScript {
    events: Vec<PadEvent>,
}

impl PadScript {
    /// Load and validate a `--pad-script` file without buffering more than
    /// `MAX_PAD_SCRIPT_BYTES + 1` bytes in RAM.
    pub fn load_file(path: &Path) -> Result<Self, String> {
        let file = File::open(path)
            .map_err(|e| format!("failed to open pad script {}: {e}", path.display()))?;
        let mut bytes = Vec::new();
        let limit = (MAX_PAD_SCRIPT_BYTES as u64) + 1;
        file.take(limit)
            .read_to_end(&mut bytes)
            .map_err(|e| format!("failed to read pad script {}: {e}", path.display()))?;
        if bytes.len() > MAX_PAD_SCRIPT_BYTES {
            return Err(format!(
                "pad script {} exceeds maximum size of {MAX_PAD_SCRIPT_BYTES} bytes",
                path.display()
            ));
        }
        let text = String::from_utf8(bytes)
            .map_err(|e| format!("pad script {} is not valid UTF-8: {e}", path.display()))?;
        Self::parse(&text)
    }

    /// Parse a `--pad-script` text buffer enforcing size and event-count bounds.
    pub fn parse(src: &str) -> Result<Self, String> {
        if src.len() > MAX_PAD_SCRIPT_BYTES {
            return Err(format!(
                "pad script exceeds maximum size of {MAX_PAD_SCRIPT_BYTES} bytes (got {} bytes)",
                src.len()
            ));
        }
        let mut events = Vec::new();
        for (idx, raw_line) in src.lines().enumerate() {
            let line_no = idx + 1;
            let stripped = raw_line.split('#').next().unwrap_or("").trim();
            if stripped.is_empty() {
                continue;
            }
            if events.len() >= MAX_PAD_SCRIPT_EVENTS {
                return Err(format!(
                    "pad script line {line_no}: exceeds maximum of {MAX_PAD_SCRIPT_EVENTS} events"
                ));
            }
            let event = parse_line(stripped, line_no)?;
            debug_assert!(usize::from(event.port) < MAX_PAD_PORTS);
            debug_assert!(event.start_vblank < event.end_vblank);
            events.push(event);
        }
        Ok(Self { events })
    }

    /// Return the parsed event slice (test inspection).
    #[cfg(test)]
    #[inline]
    pub fn events(&self) -> &[PadEvent] {
        &self.events
    }

    /// Number of scheduled events.
    #[inline]
    pub fn len(&self) -> usize {
        self.events.len()
    }

    /// Evaluate the active-high [`DualShock2InputSnapshot`] for `port` (`0` or `1`) at GS VBlank
    /// `vblank`. Overlapping button events OR together; overlapping stick events take the latest
    /// active entry.
    pub fn snapshot_for_vblank(&self, port: usize, vblank: u64) -> DualShock2InputSnapshot {
        let mut snap = DualShock2InputSnapshot::neutral();
        if port >= MAX_PAD_PORTS {
            return snap;
        }
        for ev in &self.events {
            if usize::from(ev.port) != port {
                continue;
            }
            if vblank < ev.start_vblank || vblank >= ev.end_vblank {
                continue;
            }
            match ev.action {
                PadAction::Buttons(mask) => {
                    for button in Ds2Button::ALL {
                        if (mask & button.bit()) != 0 {
                            snap.set_button(button, true);
                        }
                    }
                }
                PadAction::Sticks(sticks) => {
                    snap.sticks = sticks;
                }
            }
        }
        snap
    }
}

fn split_first_token(s: &str) -> Option<(&str, &str)> {
    let trimmed = s.trim_start();
    if trimmed.is_empty() {
        return None;
    }
    match trimmed.find(char::is_whitespace) {
        Some(idx) => Some((&trimmed[..idx], trimmed[idx..].trim_start())),
        None => Some((trimmed, "")),
    }
}

fn parse_line(line: &str, line_no: usize) -> Result<PadEvent, String> {
    let Some((first, after_first)) = split_first_token(line) else {
        return Err(format!(
            "pad script line {line_no}: expected '[port0|port1] <start>..<end> <action>'"
        ));
    };

    let (port, interval_tok, action_str) = if let Some(p) = parse_port_prefix(first) {
        let Some((iv, act)) = split_first_token(after_first) else {
            return Err(format!(
                "pad script line {line_no}: missing VBlank interval or action"
            ));
        };
        (p, iv, act)
    } else if first.to_ascii_lowercase().starts_with("port") {
        return Err(format!(
            "pad script line {line_no}: unsupported controller port '{first}' (expected port0 or port1)"
        ));
    } else {
        (0u8, first, after_first)
    };

    if action_str.is_empty() {
        return Err(format!(
            "pad script line {line_no}: missing action after VBlank interval '{interval_tok}'"
        ));
    }

    let (start_vblank, end_vblank) = parse_vblank_interval(interval_tok, line_no)?;
    let action = parse_action(action_str, line_no)?;

    Ok(PadEvent {
        port,
        start_vblank,
        end_vblank,
        action,
    })
}

fn parse_port_prefix(token: &str) -> Option<u8> {
    match token.to_ascii_lowercase().as_str() {
        "port0" => Some(0),
        "port1" => Some(1),
        _ => None,
    }
}

fn parse_vblank_interval(token: &str, line_no: usize) -> Result<(u64, u64), String> {
    if let Some((start_s, end_s)) = token.split_once("..") {
        let start = start_s.parse::<u64>().map_err(|e| {
            format!("pad script line {line_no}: invalid start VBlank '{start_s}': {e}")
        })?;
        let end = end_s
            .parse::<u64>()
            .map_err(|e| format!("pad script line {line_no}: invalid end VBlank '{end_s}': {e}"))?;
        if start >= end {
            return Err(format!(
                "pad script line {line_no}: VBlank range {start}..{end} must satisfy start < end"
            ));
        }
        Ok((start, end))
    } else if let Some((start_s, dur_s)) = token.split_once('+') {
        let start = start_s.parse::<u64>().map_err(|e| {
            format!("pad script line {line_no}: invalid start VBlank '{start_s}': {e}")
        })?;
        let dur = dur_s.parse::<u64>().map_err(|e| {
            format!("pad script line {line_no}: invalid VBlank duration '{dur_s}': {e}")
        })?;
        if dur == 0 {
            return Err(format!(
                "pad script line {line_no}: VBlank duration must be >= 1"
            ));
        }
        let end = start.checked_add(dur).ok_or_else(|| {
            format!("pad script line {line_no}: VBlank interval {start}+{dur} overflows u64")
        })?;
        Ok((start, end))
    } else {
        Err(format!(
            "pad script line {line_no}: invalid VBlank interval '{token}' (expected '<start>..<end>' or '<start>+<len>')"
        ))
    }
}

fn parse_action(action_str: &str, line_no: usize) -> Result<PadAction, String> {
    let ws_tokens: Vec<&str> = action_str.split_whitespace().collect();
    if ws_tokens.is_empty() {
        return Err(format!("pad script line {line_no}: missing action"));
    }
    if ws_tokens[0].eq_ignore_ascii_case("stick") {
        if ws_tokens.len() != 5 {
            return Err(format!(
                "pad script line {line_no}: 'stick' requires exactly 4 axis values <rx> <ry> <lx> <ly>"
            ));
        }
        let mut sticks = [0u8; 4];
        for (i, &tok) in ws_tokens[1..5].iter().enumerate() {
            sticks[i] = parse_u8_value(tok).map_err(|e| {
                format!("pad script line {line_no}: invalid stick byte '{tok}': {e}")
            })?;
        }
        return Ok(PadAction::Sticks(sticks));
    }

    let mut mask = 0u16;
    if action_str.contains(',') {
        for part in action_str.split(',') {
            let trimmed = part.trim();
            if trimmed.is_empty() {
                return Err(format!(
                    "pad script line {line_no}: empty button name in '{action_str}'"
                ));
            }
            for tok in trimmed.split_whitespace() {
                let btn = parse_button(tok).ok_or_else(|| {
                    format!("pad script line {line_no}: unknown DualShock 2 button '{tok}'")
                })?;
                mask |= btn.bit();
            }
        }
    } else {
        for &tok in &ws_tokens {
            let btn = parse_button(tok).ok_or_else(|| {
                format!("pad script line {line_no}: unknown DualShock 2 button '{tok}'")
            })?;
            mask |= btn.bit();
        }
    }
    if mask == 0 {
        return Err(format!(
            "pad script line {line_no}: at least one button must be specified"
        ));
    }
    Ok(PadAction::Buttons(mask))
}

fn parse_u8_value(token: &str) -> Result<u8, String> {
    if let Some(hex) = token
        .strip_prefix("0x")
        .or_else(|| token.strip_prefix("0X"))
    {
        u8::from_str_radix(hex, 16).map_err(|e| e.to_string())
    } else {
        token.parse::<u8>().map_err(|e| e.to_string())
    }
}

fn parse_button(name: &str) -> Option<Ds2Button> {
    match name.to_ascii_lowercase().as_str() {
        "select" => Some(Ds2Button::Select),
        "l3" => Some(Ds2Button::L3),
        "r3" => Some(Ds2Button::R3),
        "start" => Some(Ds2Button::Start),
        "up" => Some(Ds2Button::Up),
        "right" => Some(Ds2Button::Right),
        "down" => Some(Ds2Button::Down),
        "left" => Some(Ds2Button::Left),
        "l2" => Some(Ds2Button::L2),
        "r2" => Some(Ds2Button::R2),
        "l1" => Some(Ds2Button::L1),
        "r1" => Some(Ds2Button::R1),
        "triangle" | "tri" => Some(Ds2Button::Triangle),
        "circle" | "o" => Some(Ds2Button::Circle),
        "cross" | "x" => Some(Ds2Button::Cross),
        "square" | "sq" => Some(Ds2Button::Square),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ps2_core::bus::{Sio2Controller, DS2_STICK_CENTER};

    #[test]
    fn parses_ranges_durations_comments_ports_and_sticks() {
        let src = r#"
            # Leading comment and blank lines

            340..348 left # inline comment
            360+8 Cross, L1
            port1 400..410 start
            port0 420+12 stick 0x80 0x7F 0 255
        "#;
        let script = PadScript::parse(src).expect("valid pad script");
        assert_eq!(script.len(), 4);
        assert_eq!(
            script.events()[0],
            PadEvent {
                port: 0,
                start_vblank: 340,
                end_vblank: 348,
                action: PadAction::Buttons(Ds2Button::Left.bit()),
            }
        );
        assert_eq!(
            script.events()[1],
            PadEvent {
                port: 0,
                start_vblank: 360,
                end_vblank: 368,
                action: PadAction::Buttons(Ds2Button::Cross.bit() | Ds2Button::L1.bit()),
            }
        );
        assert_eq!(
            script.events()[2],
            PadEvent {
                port: 1,
                start_vblank: 400,
                end_vblank: 410,
                action: PadAction::Buttons(Ds2Button::Start.bit()),
            }
        );
        assert_eq!(
            script.events()[3],
            PadEvent {
                port: 0,
                start_vblank: 420,
                end_vblank: 432,
                action: PadAction::Sticks([0x80, 0x7F, 0, 255]),
            }
        );
    }

    #[test]
    fn rejects_oversized_bytes_and_excess_events() {
        // Oversized byte input (> 256 KiB).
        let huge = "#".repeat(MAX_PAD_SCRIPT_BYTES + 1);
        let err = PadScript::parse(&huge).expect_err("must reject > 256 KiB");
        assert!(err.contains("262144"), "unexpected error: {err}");

        // Exact event cap succeeds (4,096 events).
        let exact_lines = "1+1 cross\n".repeat(MAX_PAD_SCRIPT_EVENTS);
        let ok = PadScript::parse(&exact_lines).expect("4096 events allowed");
        assert_eq!(ok.len(), MAX_PAD_SCRIPT_EVENTS);

        // One over the event cap fails fast (4,097 events).
        let too_many = "1+1 cross\n".repeat(MAX_PAD_SCRIPT_EVENTS + 1);
        let err = PadScript::parse(&too_many).expect_err("must reject > 4096 events");
        assert!(err.contains("4096"), "unexpected error: {err}");
    }

    #[test]
    fn rejects_malformed_ranges_ports_buttons_and_stick_values() {
        assert!(PadScript::parse("10..10 cross").is_err());
        assert!(PadScript::parse("12..10 cross").is_err());
        assert!(PadScript::parse("10+0 cross").is_err());
        assert!(PadScript::parse("18446744073709551615+1 cross").is_err());
        assert!(PadScript::parse("port2 10..20 cross").is_err());
        assert!(PadScript::parse("10..20 bogus_btn").is_err());
        assert!(PadScript::parse("10..20 left,").is_err());
        assert!(PadScript::parse("10..20 stick 128 128 128").is_err());
        assert!(PadScript::parse("10..20 stick 128 128 128 256").is_err());
    }

    #[test]
    fn evaluates_vblank_schedule_boundaries_overlaps_and_sio2_inversion() {
        let script = PadScript::parse(
            "
            10..16 left
            14..20 cross
            14..18 stick 0x10 0x20 0x30 0x40
            port1 10..20 start
            ",
        )
        .expect("parse schedule");

        // Before start -> neutral.
        assert_eq!(
            script.snapshot_for_vblank(0, 9),
            DualShock2InputSnapshot::neutral()
        );

        // vb=10..13: only Left active on port 0; Start active on port 1.
        let s10 = script.snapshot_for_vblank(0, 10);
        assert_eq!(s10.buttons, Ds2Button::Left.bit());
        assert_eq!(s10.sticks, [DS2_STICK_CENTER; 4]);
        assert_eq!(s10.pressures[1], 0xFF);
        assert_eq!(
            script.snapshot_for_vblank(1, 10).buttons,
            Ds2Button::Start.bit()
        );

        // vb=14..15: Left + Cross overlap + stick override.
        let s14 = script.snapshot_for_vblank(0, 14);
        assert_eq!(s14.buttons, Ds2Button::Left.bit() | Ds2Button::Cross.bit());
        assert_eq!(s14.sticks, [0x10, 0x20, 0x30, 0x40]);
        assert_eq!(s14.pressures[1], 0xFF);
        assert_eq!(s14.pressures[6], 0xFF);

        // Confirm active-high snapshot inverts to active-low on SIO2 controller port 0.
        let mut sio2 = Sio2Controller::new();
        sio2.set_pad_input(0, s14);
        assert_eq!(
            sio2.pads[0].buttons,
            !(Ds2Button::Left.bit() | Ds2Button::Cross.bit())
        );

        // vb=16: Left released at exclusive end, Cross and stick still held.
        let s16 = script.snapshot_for_vblank(0, 16);
        assert_eq!(s16.buttons, Ds2Button::Cross.bit());
        assert_eq!(s16.sticks, [0x10, 0x20, 0x30, 0x40]);

        // vb=18: stick returns to center, Cross still held.
        let s18 = script.snapshot_for_vblank(0, 18);
        assert_eq!(s18.buttons, Ds2Button::Cross.bit());
        assert_eq!(s18.sticks, [DS2_STICK_CENTER; 4]);

        // vb=20: all released -> neutral.
        assert_eq!(
            script.snapshot_for_vblank(0, 20),
            DualShock2InputSnapshot::neutral()
        );
        assert_eq!(
            script.snapshot_for_vblank(1, 20),
            DualShock2InputSnapshot::neutral()
        );
    }
}

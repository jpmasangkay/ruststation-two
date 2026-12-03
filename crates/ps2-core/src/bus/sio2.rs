//! PlayStation 2 Serial I/O 2 (`SIO2`, `0x1F80_8200..=0x1F80_8283`) Controller, DualShock 2,
//! and Memory Card Interface.
//!
//! Primary clean-room sources (`FETCHED`):
//! - `ps2tek` (`local/ps2tek/index.html` L3475–3906, `#sio2`, `#sio2registers`,
//!   `#sio2ps2memcards`, `#sio2controllercommands`, `#sio2standardcontrollers`):
//!   * `0x1F80_8200..=0x1F80_823F`: `SEND3[0..16]` command descriptors (`port = bits 0..=1`,
//!     `src_len = bits 8..=16`, `dst_len = bits 18..=26`).
//!   * `0x1F80_8240..=0x1F80_825F`: `SEND1[0..4]` / `SEND2[0..4]` port control words.
//!   * `0x1F80_8260`: `FIFO_IN` (W, TX byte; `out_fifo` in `ps2sdk`).
//!   * `0x1F80_8264`: `FIFO_OUT` (R, RX byte; `in_fifo` in `ps2sdk`).
//!   * `0x1F80_8268`: `CTRL` (`0x0C` resets FIFOs/descriptors; bit 0 starts batch & raises IOP IRQ 17).
//!   * `0x1F80_826C`: `RECV1` (`0x1100` connected, `0x1D100` disconnected).
//!   * `0x1F80_8270`: `RECV2` (`0x0F`).
//!   * `0x1F80_8274`: `RECV3` (`0x00`).
//!   * `0x1F80_8280`: `STAT` / `ISTAT` (W1C interrupt acknowledge, `ps2sdk` `sio2man.c` L296).
//! - `ps2sdk` (`AFL-2.0`, `iop/sio/sio2man/src/sio2man.c`): confirms `unk_78`/`unk_7c`,
//!   `CTRL = 0x3BC` reset, `0x0C`/`0x01` transfer sequence, and IOP DMA Ch 11 (`SIO2in`) /
//!   Ch 12 (`SIO2out`) slice transfers.
//! - `Play!` (`BSD-2-Clause`, `Source/iop/Iop_Sio2.cpp`): confirms 9-bit `src_size`/`dst_size`
//!   descriptor masks (`0x1FF`), DualShock 2 command bytes (`0x40..=0x4F`), and stick order.

use std::fmt;
use std::fs;
use std::path::Path;

/// Maximum byte capacity of the SIO2 TX (`FIFO_IN`) and RX (`FIFO_OUT`) inline queues.
pub const SIO2_FIFO_CAPACITY: usize = 2048;

/// Standard PS2 Memory Card user data size per page (`512` bytes, `ps2tek` L3608 & `ps2sdk` `mcsio2.c`).
pub const MC_PAGE_DATA_SIZE: usize = 512;
/// Standard PS2 Memory Card ECC / spare area per page (`16` bytes: 4 × 3-byte Hamming ECC + 4 spare).
pub const MC_PAGE_ECC_SIZE: usize = 16;
/// Raw page stride in a standard `.ps2` memory card image (`512 + 16 = 528` bytes).
pub const MC_PAGE_RAW_SIZE: usize = MC_PAGE_DATA_SIZE + MC_PAGE_ECC_SIZE;
/// Pages per erase block (`16` pages = `8,448` raw bytes).
pub const MC_PAGES_PER_BLOCK: usize = 16;
/// Total pages on a standard 8 MiB PS2 Memory Card (`16,384` pages = `1,024` erase blocks).
pub const MC_TOTAL_PAGES: usize = 16_384;
/// Exact byte size of a standard 8 MiB `.ps2` Memory Card image (`16,384 * 528 = 8,650,752` bytes).
pub const MC_IMAGE_SIZE: usize = MC_TOTAL_PAGES * MC_PAGE_RAW_SIZE;
/// Default PS2 Memory Card capability flags byte returned by `0x26` (`CF_USE_ECC | 0x02 | CF_BAD_BLOCK | 0x20`).
pub const MC_CARD_FLAGS: u8 = 0x2B;
/// Error terminator byte returned by a PS2 Memory Card on checksum/range/mode failure (`mcsio2.c`).
pub const MC_ERROR_TERMINATOR: u8 = 0x66;

/// `RECV1` (`0x1F80_826C`) value when the addressed peripheral responded (`ps2tek` L3536).
pub const SIO2_RECV1_CONNECTED: u32 = 0x0000_1100;

/// `RECV1` (`0x1F80_826C`) value when no peripheral responded (`ps2tek` L3536).
pub const SIO2_RECV1_DISCONNECTED: u32 = 0x0001_D100;

const DS2_ID_DIGITAL: u8 = 0x41;
const DS2_ID_ANALOG: u8 = 0x73;
const DS2_ID_ANALOG_PRESSURE: u8 = 0x79;
const DS2_ID_CONFIG: u8 = 0xF3;

const DS2_ACTUATOR_0: [u8; 5] = [0x00, 0x01, 0x02, 0x00, 0x0A];
const DS2_ACTUATOR_1: [u8; 5] = [0x00, 0x01, 0x01, 0x01, 0x14];
const DS2_ACTUATOR_COMB: [u8; 5] = [0x00, 0x02, 0x00, 0x01, 0x00];
const DS2_MODE_0: [u8; 5] = [0x00, 0x00, 0x04, 0x00, 0x00];
const DS2_MODE_1: [u8; 5] = [0x00, 0x00, 0x07, 0x00, 0x00];

/// Neutral center value for DualShock 2 analog stick axes (`0x7F`/`0x80` = center).
pub const DS2_STICK_CENTER: u8 = 0x7F;

/// DualShock 2 digital button indices matching the 16-bit `SIO2` button bitfield
/// (`local/ps2tek/index.html` `#sio2standardcontrollers` L3888–3904, `FETCHED`).
///
/// Bit numbering matches the `SIO2` wire layout (`0..=7` in `Buttons_lo`, `8..=15` in
/// `Buttons_hi`). In [`DualShock2InputSnapshot`], bits are **active-high (`1 = pressed`)**
/// and are inverted to **active-low (`0 = pressed`)** at the `SIO2` wire boundary inside
/// [`DualShock2State::apply_input_snapshot`].
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum Ds2Button {
    Select = 0,
    L3 = 1,
    R3 = 2,
    Start = 3,
    Up = 4,
    Right = 5,
    Down = 6,
    Left = 7,
    L2 = 8,
    R2 = 9,
    L1 = 10,
    R1 = 11,
    Triangle = 12,
    Circle = 13,
    Cross = 14,
    Square = 15,
}

impl Ds2Button {
    /// All 16 DualShock 2 buttons in ascending bit order (`0..=15`).
    pub const ALL: [Self; 16] = [
        Self::Select,
        Self::L3,
        Self::R3,
        Self::Start,
        Self::Up,
        Self::Right,
        Self::Down,
        Self::Left,
        Self::L2,
        Self::R2,
        Self::L1,
        Self::R1,
        Self::Triangle,
        Self::Circle,
        Self::Cross,
        Self::Square,
    ];

    /// 12 pressure-sensitive DualShock 2 buttons paired with their byte index in `pressures[0..12]`
    /// (`local/ps2tek/index.html` `#sio2standardcontrollers` L3875–3886, `FETCHED`).
    pub const PRESSURE_BUTTONS: [(Self, usize); 12] = [
        (Self::Right, 0),
        (Self::Left, 1),
        (Self::Up, 2),
        (Self::Down, 3),
        (Self::Triangle, 4),
        (Self::Circle, 5),
        (Self::Cross, 6),
        (Self::Square, 7),
        (Self::L1, 8),
        (Self::R1, 9),
        (Self::L2, 10),
        (Self::R2, 11),
    ];

    /// Active-high bit mask (`1 << bit_index`) for this button in [`DualShock2InputSnapshot::buttons`].
    #[inline]
    pub const fn bit(self) -> u16 {
        1u16 << (self as u8)
    }

    /// Byte index (`0..12`) in DualShock 2 `0x79` pressure replies, or `None` for digital-only
    /// buttons (`Select`, `L3`, `R3`, `Start`) (`local/ps2tek/index.html` L3875–3886, `FETCHED`).
    #[inline]
    pub const fn pressure_index(self) -> Option<usize> {
        match self {
            Self::Right => Some(0),
            Self::Left => Some(1),
            Self::Up => Some(2),
            Self::Down => Some(3),
            Self::Triangle => Some(4),
            Self::Circle => Some(5),
            Self::Cross => Some(6),
            Self::Square => Some(7),
            Self::L1 => Some(8),
            Self::R1 => Some(9),
            Self::L2 => Some(10),
            Self::R2 => Some(11),
            Self::Select | Self::L3 | Self::R3 | Self::Start => None,
        }
    }
}

/// Frontend-facing DualShock 2 controller input snapshot (shared across headless scripts and
/// Step 5c live desktop input).
///
/// **API Polarity Invariant:**
/// - [`Self::buttons`] is strictly **active-high (`pressed = 1`, `released = 0`)**; `0x0000`
///   means all buttons released.
/// - At the `SIO2` wire boundary ([`DualShock2State::apply_input_snapshot`]), `buttons` is
///   inverted (`!snapshot.buttons`) to the PS2 hardware **active-low (`0 = pressed`,
///   `1 = released`)** encoding documented in `ps2tek` (`local/ps2tek/index.html`
///   `#sio2standardcontrollers` L3888–3904, `FETCHED`).
/// - [`Self::sticks`] stores `[RX, RY, LX, LY]` (`0x00` = leftmost/upmost,
///   [`DS2_STICK_CENTER`] = neutral center, `0xFF` = rightmost/downmost; order per `ps2sdk`
///   `libpad.h` & `Play!` `Source/iop/Iop_Sio2.cpp`, `FETCHED`).
/// - [`Self::pressures`] stores the 12 analog button pressures (`0x00` = released, `0xFF` = full
///   pressure) in `ps2tek` L3875–3886 order (`Right, Left, Up, Down, Triangle, Circle, Cross,
///   Square, L1, R1, L2, R2`).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct DualShock2InputSnapshot {
    /// Active-high (`1 = pressed`, `0 = released`) 16-bit button bitmask (`Ds2Button::bit`).
    pub buttons: u16,
    /// Analog stick axes `[RX, RY, LX, LY]` (`0x7F` = neutral center).
    pub sticks: [u8; 4],
    /// 12 analog button pressure bytes (`0x00` = released, `0xFF` = full pressure).
    pub pressures: [u8; 12],
}

impl Default for DualShock2InputSnapshot {
    fn default() -> Self {
        Self::neutral()
    }
}

impl DualShock2InputSnapshot {
    /// Neutral idle snapshot: all buttons released (`buttons = 0x0000`, active-high), sticks
    /// centered (`[0x7F; 4]`), and all button pressures `0x00`.
    #[inline]
    pub const fn neutral() -> Self {
        Self {
            buttons: 0x0000,
            sticks: [DS2_STICK_CENTER; 4],
            pressures: [0; 12],
        }
    }

    /// Set or clear a button in active-high polarity, updating its corresponding DS2 pressure
    /// byte (`0xFF` when pressed, `0x00` when released) if the button is pressure-sensitive.
    #[inline]
    pub fn set_button(&mut self, button: Ds2Button, pressed: bool) {
        if pressed {
            self.buttons |= button.bit();
            if let Some(idx) = button.pressure_index() {
                self.pressures[idx] = 0xFF;
            }
        } else {
            self.buttons &= !button.bit();
            if let Some(idx) = button.pressure_index() {
                self.pressures[idx] = 0x00;
            }
        }
    }

    /// Set a pressure-sensitive button's analog pressure (`0x00` = released, `1..=0xFF` = pressed),
    /// synchronizing the corresponding active-high bit in [`Self::buttons`]. For digital-only
    /// buttons (`Select`, `L3`, `R3`, `Start`), sets/clears the digital bit via `pressure > 0`.
    #[inline]
    pub fn set_button_pressure(&mut self, button: Ds2Button, pressure: u8) {
        if pressure > 0 {
            self.buttons |= button.bit();
        } else {
            self.buttons &= !button.bit();
        }
        if let Some(idx) = button.pressure_index() {
            self.pressures[idx] = pressure;
        }
    }

    /// Return `true` when `button` is pressed (`1`) in this active-high snapshot.
    #[inline]
    pub const fn is_pressed(&self, button: Ds2Button) -> bool {
        (self.buttons & button.bit()) != 0
    }
}

/// Clean-room DualShock 2 controller state for a single SIO2 port.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct DualShock2State {
    /// Whether a controller is plugged into this port (`true` for Port 0 by default).
    pub connected: bool,
    /// `true` while inside `0x43` config/escape mode.
    pub config_mode: bool,
    /// Current polling mode byte (`0x41` digital, `0x73` analog, `0x79` DS2 pressure).
    pub mode: u8,
    /// Mode-lock flag set by `0x44`.
    pub mode_locked: bool,
    /// Active-low 16-bit button bitmask (`0xFFFF` = all buttons released).
    pub buttons: u16,
    /// Analog stick axes `[RX, RY, LX, LY]` (`0x7F`/`0x80` = neutral center).
    pub sticks: [u8; 4],
    /// 12 analog button pressure bytes (`0x00` = released, `0xFF` = full pressure).
    pub pressures: [u8; 12],
    /// 3-byte poll mask configured by `0x4F` / queried by `0x41`.
    pub poll_mask: [u8; 3],
    /// 6-byte rumble motor mapping configured by `0x4D` (reset to `0xFF`).
    pub vibration_map: [u8; 6],
    /// Latest small/large rumble motor outputs.
    pub small_motor: u8,
    pub large_motor: u8,
}

impl DualShock2State {
    /// Create a connected DualShock 2 in neutral idle state.
    pub const fn new_connected() -> Self {
        Self {
            connected: true,
            config_mode: false,
            mode: DS2_ID_DIGITAL,
            mode_locked: false,
            buttons: 0xFFFF,
            sticks: [0x7F, 0x7F, 0x7F, 0x7F],
            pressures: [0; 12],
            poll_mask: [0xFF, 0xFF, 0x03],
            vibration_map: [0xFF; 6],
            small_motor: 0,
            large_motor: 0,
        }
    }

    /// Create an empty/disconnected controller port.
    pub const fn new_disconnected() -> Self {
        let mut s = Self::new_connected();
        s.connected = false;
        s
    }

    /// Apply an active-high (`1 = pressed`) [`DualShock2InputSnapshot`] to this controller,
    /// inverting `buttons` to the PS2 `SIO2` wire active-low (`0 = pressed`) representation
    /// (`local/ps2tek/index.html` `#sio2standardcontrollers` L3888–3904, `FETCHED`).
    ///
    /// For any pressure-sensitive button whose active-high bit is set while `snapshot.pressures[i]`
    /// is left at `0`, the wire pressure byte defaults to `0xFF` so digital-only callers work in
    /// DS2 `0x79` pressure mode without requiring manual pressure array construction.
    #[inline]
    pub fn apply_input_snapshot(&mut self, snapshot: DualShock2InputSnapshot) {
        self.buttons = !snapshot.buttons;
        self.sticks = snapshot.sticks;
        let mut wire_pressures = [0u8; 12];
        for (button, idx) in Ds2Button::PRESSURE_BUTTONS {
            let explicit = snapshot.pressures[idx];
            wire_pressures[idx] = if explicit != 0 {
                explicit
            } else if snapshot.is_pressed(button) {
                0xFF
            } else {
                0x00
            };
        }
        self.pressures = wire_pressures;
    }

    /// Read the current controller inputs back as an active-high (`1 = pressed`)
    /// [`DualShock2InputSnapshot`] (inverting the internal active-low wire mask).
    #[inline]
    pub const fn input_snapshot(&self) -> DualShock2InputSnapshot {
        DualShock2InputSnapshot {
            buttons: !self.buttons,
            sticks: self.sticks,
            pressures: self.pressures,
        }
    }

    /// Process a single SIO2 controller packet (`0x01`, `cmd`, ...), writing `out.len()` reply bytes.
    /// Returns `true` if connected (response valid).
    pub fn handle_packet(&mut self, tx: &[u8], out: &mut [u8]) -> bool {
        out.fill(0xFF);
        if !self.connected || tx.len() < 2 || out.len() < 3 {
            return false;
        }

        let cmd = tx[1];
        let header_mode = if self.config_mode && cmd != 0x42 {
            DS2_ID_CONFIG
        } else {
            self.mode
        };

        // Outside config mode, only 0x42 (ReadData) and 0x43 (EnterConfig) are active (`ps2tek` L3799).
        if !self.config_mode && cmd != 0x42 && cmd != 0x43 {
            out[0] = 0xFF;
            out[1] = header_mode;
            out[2] = 0x5A;
            return true;
        }

        out[0] = 0xFF;
        out[1] = if cmd == 0x42 || cmd == 0x43 {
            if self.config_mode {
                DS2_ID_CONFIG
            } else {
                self.mode
            }
        } else {
            DS2_ID_CONFIG
        };
        out[2] = 0x5A;

        match cmd {
            // 0x40: SetVrefParam
            0x40 => {
                if out.len() >= 9 {
                    out[3..9].copy_from_slice(&[0x00, 0x00, 0x02, 0x00, 0x00, 0x5A]);
                }
            }
            // 0x41: QueryButtonMask
            0x41 => {
                if out.len() >= 9 {
                    if self.mode == DS2_ID_DIGITAL {
                        out[3..9].fill(0x00);
                    } else {
                        out[3] = self.poll_mask[0];
                        out[4] = self.poll_mask[1];
                        out[5] = self.poll_mask[2];
                        out[6] = 0x00;
                        out[7] = 0x00;
                        out[8] = 0x5A;
                    }
                }
            }
            // 0x42: ReadData
            0x42 => {
                if tx.len() >= 5 {
                    self.small_motor = tx[3] & 1;
                    self.large_motor = tx[4];
                }
                self.write_poll_data(out, true);
            }
            // 0x43: Enter/Exit Config Mode
            0x43 => {
                let was_config = self.config_mode;
                if tx.len() >= 4 {
                    self.config_mode = tx[3] == 0x01;
                }
                if was_config {
                    if out.len() >= 9 {
                        out[3..9].fill(0x00);
                    }
                } else {
                    self.write_poll_data(out, false);
                }
            }
            // 0x44: SetModeAndLock
            0x44 => {
                if tx.len() >= 5 {
                    self.mode = if tx[3] == 0x01 {
                        DS2_ID_ANALOG
                    } else {
                        DS2_ID_DIGITAL
                    };
                    self.mode_locked = tx[4] == 0x03;
                }
                for b in out.iter_mut().skip(3) {
                    *b = 0x00;
                }
            }
            // 0x45: QueryModelAndMode
            0x45 => {
                if out.len() >= 9 {
                    let analog_led = u8::from(self.mode != DS2_ID_DIGITAL);
                    out[3..9].copy_from_slice(&[0x03, 0x02, analog_led, 0x02, 0x01, 0x00]);
                }
            }
            // 0x46: QueryAct
            0x46 => {
                if out.len() >= 9 {
                    let idx = tx.get(3).copied().unwrap_or(0);
                    out[3] = 0x00;
                    if idx == 0 {
                        out[4..9].copy_from_slice(&DS2_ACTUATOR_0);
                    } else {
                        out[4..9].copy_from_slice(&DS2_ACTUATOR_1);
                    }
                }
            }
            // 0x47: QueryComb
            0x47 => {
                if out.len() >= 9 {
                    out[3] = 0x00;
                    out[4..9].copy_from_slice(&DS2_ACTUATOR_COMB);
                }
            }
            // 0x4C: QueryMode
            0x4C => {
                if out.len() >= 9 {
                    let idx = tx.get(3).copied().unwrap_or(0);
                    out[3] = 0x00;
                    if idx == 0 {
                        out[4..9].copy_from_slice(&DS2_MODE_0);
                    } else {
                        out[4..9].copy_from_slice(&DS2_MODE_1);
                    }
                }
            }
            // 0x4D: VibrationToggle (returns previous 6 mapping bytes)
            0x4D => {
                if out.len() >= 9 {
                    out[3..9].copy_from_slice(&self.vibration_map);
                }
                if tx.len() >= 9 {
                    self.vibration_map.copy_from_slice(&tx[3..9]);
                }
            }
            // 0x4F: SetPollMask (enables DS2 pressure response 0x79)
            0x4F => {
                if tx.len() >= 6 {
                    self.poll_mask.copy_from_slice(&tx[3..6]);
                }
                self.mode = DS2_ID_ANALOG_PRESSURE;
                if out.len() >= 9 {
                    out[3..9].copy_from_slice(&[0x00, 0x00, 0x00, 0x00, 0x00, 0x5A]);
                }
            }
            _ => {
                for b in out.iter_mut().skip(3) {
                    *b = 0x00;
                }
            }
        }
        true
    }

    fn write_poll_data(&self, out: &mut [u8], include_pressures: bool) {
        if out.len() >= 5 {
            out[3] = (self.buttons & 0xFF) as u8;
            out[4] = (self.buttons >> 8) as u8;
        }
        if self.mode != DS2_ID_DIGITAL && out.len() >= 9 {
            out[5..9].copy_from_slice(&self.sticks);
        }
        if include_pressures && self.mode == DS2_ID_ANALOG_PRESSURE && out.len() >= 21 {
            out[9..21].copy_from_slice(&self.pressures);
        }
    }
}

/// Error returned when loading, validating, or saving an 8 MiB `.ps2` Memory Card image.
#[derive(Debug)]
pub enum MemCardError {
    /// Image file size did not match the standard 8 MiB raw `.ps2` card size (`8,650,752` bytes).
    InvalidImageSize { actual: usize, expected: usize },
    /// Attempted to save an empty memory card slot.
    EmptySlot,
    /// Underlying filesystem I/O error.
    Io(std::io::Error),
}

impl fmt::Display for MemCardError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidImageSize { actual, expected } => write!(
                f,
                "invalid PS2 memory card image size: expected {expected} bytes, got {actual} bytes"
            ),
            Self::EmptySlot => write!(f, "cannot save an empty memory card slot"),
            Self::Io(err) => write!(f, "memory card I/O error: {err}"),
        }
    }
}

impl std::error::Error for MemCardError {}

impl From<std::io::Error> for MemCardError {
    fn from(err: std::io::Error) -> Self {
        Self::Io(err)
    }
}

/// Active SIO2 flash operation prepared by `0x21` (Erase), `0x22` (Write), or `0x23` (Read).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
enum McOpMode {
    #[default]
    Idle,
    Erase,
    Write,
    Read,
}

/// Compute XOR checksum (EDC) over a slice (`ps2sdk` `mcman_calcEDC`, `FETCHED`).
#[inline]
pub fn compute_mc_xor(bytes: &[u8]) -> u8 {
    let mut acc = 0u8;
    for &b in bytes {
        acc ^= b;
    }
    acc
}

/// Compute the 3-byte PS2 Memory Card Hamming ECC triple for a 128-byte data slice
/// (`ps2sdk` `iop/memorycard/mcman/src/main.c` `McDataChecksum`, `FETCHED`).
pub fn compute_mc_ecc_128(chunk: &[u8; 128]) -> [u8; 3] {
    let mut cp = 0u8;
    let mut rp0 = 0u8;
    let mut rp1 = 0u8;
    for (i, &byte) in chunk.iter().enumerate() {
        let parity_byte = byte.count_ones() as u8;
        let cp_bits = (if (byte & 0x55).count_ones() & 1 != 0 {
            0x01
        } else {
            0
        }) | (if (byte & 0x33).count_ones() & 1 != 0 {
            0x02
        } else {
            0
        }) | (if (byte & 0x0F).count_ones() & 1 != 0 {
            0x04
        } else {
            0
        }) | (if (byte & 0xAA).count_ones() & 1 != 0 {
            0x10
        } else {
            0
        }) | (if (byte & 0xCC).count_ones() & 1 != 0 {
            0x20
        } else {
            0
        }) | (if (byte & 0xF0).count_ones() & 1 != 0 {
            0x40
        } else {
            0
        });
        cp ^= cp_bits;
        if (parity_byte & 1) != 0 {
            rp0 ^= !(i as u8);
            rp1 ^= i as u8;
        }
    }
    [!cp & 0x77, !rp0 & 0x7F, !rp1 & 0x7F]
}

/// Clean-room 8 MiB PS2 Memory Card slot (`512` B data + `16` B ECC spare per page, `16` pages
/// per erase block, `16,384` pages = `8,650,752` bytes).
///
/// Empty by default (zero heap allocation until a card is explicitly attached via
/// [`Self::new_blank_8mb`], [`Self::from_raw_image`], or [`Self::load_from_file`]).
///
/// Primary clean-room sources (`FETCHED`):
/// - `local/ps2tek/index.html` (`#sio2ps2memcards` L3557–3690)
/// - `ps2sdk` (`AFL-2.0`, `iop/memorycard/mcman/src/mcsio2.c` & `main.c`)
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Sio2MemCardSlot {
    /// Raw 8 MiB flash image (`None` when slot is empty).
    data: Option<Box<[u8]>>,
    /// Protocol terminator byte (`0x55` on reset, updated by command `0x27`).
    pub terminator: u8,
    /// Latched 32-bit page address from `0x21`/`0x22`/`0x23`.
    sector: u32,
    /// Running byte offset within the active `528`-byte page during `0x42`/`0x43` chunks.
    byte_offset: usize,
    /// Active flash command phase (`Idle`, `Erase`, `Write`, `Read`).
    op_mode: McOpMode,
    /// `true` if any erase or write modified the backing flash image since attach/save.
    dirty: bool,
}

impl Default for Sio2MemCardSlot {
    fn default() -> Self {
        Self::new_empty()
    }
}

impl Sio2MemCardSlot {
    /// Create an empty memory card slot (`RECV1 = 0x1D100`, replies `0xFF`, zero allocation).
    pub const fn new_empty() -> Self {
        Self {
            data: None,
            terminator: 0x55,
            sector: 0,
            byte_offset: 0,
            op_mode: McOpMode::Idle,
            dirty: false,
        }
    }

    /// Create a freshly erased (`0xFF`-filled) 8 MiB PS2 Memory Card (`8,650,752` bytes).
    pub fn new_blank_8mb() -> Self {
        Self {
            data: Some(vec![0xFFu8; MC_IMAGE_SIZE].into_boxed_slice()),
            terminator: 0x55,
            sector: 0,
            byte_offset: 0,
            op_mode: McOpMode::Idle,
            dirty: false,
        }
    }

    /// Attach a raw 8 MiB `.ps2` memory card image after verifying its exact `8,650,752`-byte size.
    pub fn from_raw_image(bytes: Vec<u8>) -> Result<Self, MemCardError> {
        if bytes.len() != MC_IMAGE_SIZE {
            return Err(MemCardError::InvalidImageSize {
                actual: bytes.len(),
                expected: MC_IMAGE_SIZE,
            });
        }
        Ok(Self {
            data: Some(bytes.into_boxed_slice()),
            terminator: 0x55,
            sector: 0,
            byte_offset: 0,
            op_mode: McOpMode::Idle,
            dirty: false,
        })
    }

    /// Load an 8 MiB `.ps2` memory card image from disk.
    pub fn load_from_file(path: &Path) -> Result<Self, MemCardError> {
        let bytes = fs::read(path)?;
        Self::from_raw_image(bytes)
    }

    /// Persist the current 8 MiB `.ps2` memory card image to disk and clear the dirty flag.
    pub fn save_to_file(&mut self, path: &Path) -> Result<(), MemCardError> {
        let Some(ref data) = self.data else {
            return Err(MemCardError::EmptySlot);
        };
        fs::write(path, data.as_ref())?;
        self.dirty = false;
        Ok(())
    }

    /// Remove any inserted memory card and reset transient state.
    pub fn eject(&mut self) {
        self.data = None;
        self.terminator = 0x55;
        self.sector = 0;
        self.byte_offset = 0;
        self.op_mode = McOpMode::Idle;
        self.dirty = false;
    }

    /// Return `true` when an 8 MiB memory card is currently inserted.
    #[inline]
    pub const fn is_inserted(&self) -> bool {
        self.data.is_some()
    }

    /// Return `true` if flash contents have been modified since load/create/save.
    #[inline]
    pub const fn is_dirty(&self) -> bool {
        self.dirty
    }

    /// Borrow the raw `8,650,752`-byte backing flash image if a card is inserted.
    #[inline]
    pub fn as_bytes(&self) -> Option<&[u8]> {
        self.data.as_deref()
    }

    /// Process a single SIO2 memory card command (`0x81`, `cmd`, ...).
    /// Returns `true` if a card is inserted and responded.
    pub fn handle_packet(&mut self, tx: &[u8], out: &mut [u8]) -> bool {
        out.fill(0xFF);
        if self.data.is_none() || tx.len() < 2 || out.len() < 4 {
            return false;
        }
        let cmd = tx[1];
        match cmd {
            // 0x11 Probe / 0x12 Flush (`ps2tek` L3568–3583, `mcsio2.c` `mcman_cmdtable[0..=1]`)
            0x11 | 0x12 => {
                out[2] = MC_CARD_FLAGS;
                out[3] = self.terminator;
            }
            // 0x21 Start Erase / 0x22 Start Write / 0x23 Start Read (`mcsio2.c` `sio2packet_add_wdma_u32`):
            // 9-byte frame: TX [0x81, cmd, sector_le[4], xor(sector_le), 0x00, 0x00]
            //               RX [0xFF; 7, 0x2B, terminator] (or 0x66 on checksum/range error)
            0x21..=0x23 => {
                if tx.len() >= 9 && out.len() >= 9 {
                    let sector = u32::from_le_bytes([tx[2], tx[3], tx[4], tx[5]]);
                    let expected_edc = compute_mc_xor(&tx[2..6]);
                    out[7] = MC_CARD_FLAGS;
                    if tx[6] == expected_edc && (sector as usize) < MC_TOTAL_PAGES {
                        self.sector = sector;
                        self.byte_offset = 0;
                        self.op_mode = match cmd {
                            0x21 => McOpMode::Erase,
                            0x22 => McOpMode::Write,
                            _ => McOpMode::Read,
                        };
                        out[8] = self.terminator;
                    } else {
                        self.op_mode = McOpMode::Idle;
                        out[8] = MC_ERROR_TERMINATOR;
                    }
                } else {
                    let last = out.len() - 1;
                    out[last - 1] = MC_CARD_FLAGS;
                    out[last] = MC_ERROR_TERMINATOR;
                }
            }
            // 0x26 GetSpecs: 512 B/page, 16 pages/erase block, 16384 pages (8 MiB), XOR=0x52 (`mcsio2.c` L910)
            0x26 => {
                if out.len() >= 13 {
                    let specs: [u8; 10] = [
                        MC_CARD_FLAGS,
                        0x00,
                        0x02,
                        0x10,
                        0x00,
                        0x00,
                        0x40,
                        0x00,
                        0x00,
                        0x52,
                    ];
                    out[2..12].copy_from_slice(&specs);
                    out[12] = self.terminator;
                }
            }
            // 0x27 SetTerminator (`mcsio2.c` L993: `mcman_probePS2Card` sends `0x5A` and checks `p[4] == 0x5A`)
            0x27 => {
                if out.len() >= 5 {
                    if let Some(&new_term) = tx.get(2) {
                        self.terminator = new_term;
                    }
                    out[3] = MC_CARD_FLAGS;
                    out[4] = self.terminator;
                }
            }
            // 0x28 GetTerminator (`ps2tek` L3617, `mcsio2.c` L957)
            0x28 => {
                if out.len() >= 5 {
                    out[2] = MC_CARD_FLAGS;
                    out[3] = self.terminator;
                    out[4] = 0x55;
                }
            }
            // 0x42 WriteData (`mcsio2.c` `sio2packet_add_pagedata_in` / `sio2packet_add_ecc_in`):
            // TX: [0x81, 0x42, N (1..=128), data[0..N], xor(data), 0x00, 0x00] (len = N + 6)
            // RX: [0xFF, 0xFF, 0x2B, term, 0xFF; N+1, term] (`out[N + 5] = term` or `0x66`)
            0x42 => {
                let n = tx.get(2).copied().unwrap_or(0) as usize;
                let frame_len = n + 6;
                if (1..=128).contains(&n) && tx.len() >= frame_len && out.len() >= frame_len {
                    let payload = &tx[3..3 + n];
                    let expected_edc = compute_mc_xor(payload);
                    let base = (self.sector as usize)
                        .saturating_mul(MC_PAGE_RAW_SIZE)
                        .saturating_add(self.byte_offset);
                    let end = base.saturating_add(n);
                    out[2] = MC_CARD_FLAGS;
                    out[3] = self.terminator;
                    if self.op_mode == McOpMode::Write
                        && tx[3 + n] == expected_edc
                        && end <= MC_IMAGE_SIZE
                    {
                        if let Some(ref mut data) = self.data {
                            data[base..end].copy_from_slice(payload);
                        }
                        self.byte_offset = self.byte_offset.saturating_add(n);
                        self.dirty = true;
                        out[n + 5] = self.terminator;
                    } else {
                        out[n + 5] = MC_ERROR_TERMINATOR;
                    }
                } else {
                    let last = out.len() - 1;
                    out[last - 1] = MC_CARD_FLAGS;
                    out[last] = MC_ERROR_TERMINATOR;
                }
            }
            // 0x43 ReadData (`mcsio2.c` `mcman_readpage`):
            // TX: [0x81, 0x43, N (1..=128), 0x00; N + 3] (len = N + 6)
            // RX: [0xFF, 0xFF, 0x2B, term, data[0..N], xor(data), term]
            0x43 => {
                let n = tx.get(2).copied().unwrap_or(0) as usize;
                let frame_len = n + 6;
                if (1..=128).contains(&n) && out.len() >= frame_len {
                    let base = (self.sector as usize)
                        .saturating_mul(MC_PAGE_RAW_SIZE)
                        .saturating_add(self.byte_offset);
                    let end = base.saturating_add(n);
                    out[2] = MC_CARD_FLAGS;
                    out[3] = self.terminator;
                    if self.op_mode == McOpMode::Read && end <= MC_IMAGE_SIZE {
                        if let Some(ref data) = self.data {
                            let slice = &data[base..end];
                            out[4..4 + n].copy_from_slice(slice);
                            out[4 + n] = compute_mc_xor(slice);
                        }
                        self.byte_offset = self.byte_offset.saturating_add(n);
                        out[5 + n] = self.terminator;
                    } else {
                        out[5 + n] = MC_ERROR_TERMINATOR;
                    }
                } else {
                    let last = out.len() - 1;
                    out[last - 1] = MC_CARD_FLAGS;
                    out[last] = MC_ERROR_TERMINATOR;
                }
            }
            // 0x81 Read/Write End (`ps2tek` L3641, `mcsio2.c` cmd `0x0C`)
            0x81 => {
                self.op_mode = McOpMode::Idle;
                self.byte_offset = 0;
                out[2] = MC_CARD_FLAGS;
                out[3] = self.terminator;
            }
            // 0x82 Erase Block (`ps2tek` L3649, `mcsio2.c` cmd `0x0D`): erases 16-page block (`8,448` B) to `0xFF`.
            0x82 => {
                out[2] = MC_CARD_FLAGS;
                if self.op_mode == McOpMode::Erase && (self.sector as usize) < MC_TOTAL_PAGES {
                    let block_start_page = (self.sector as usize) & !(MC_PAGES_PER_BLOCK - 1);
                    let start = block_start_page * MC_PAGE_RAW_SIZE;
                    let end = start + MC_PAGES_PER_BLOCK * MC_PAGE_RAW_SIZE;
                    if let Some(ref mut data) = self.data {
                        data[start..end].fill(0xFF);
                    }
                    self.dirty = true;
                    self.op_mode = McOpMode::Idle;
                    self.byte_offset = 0;
                    out[3] = self.terminator;
                } else {
                    out[3] = MC_ERROR_TERMINATOR;
                }
            }
            // 0xBF UnkBF / 0xF3 AuthReset / 0xF7 AuthF7 (`ps2tek` L3658–3689, `H-MC-01` MagicGate boundary)
            0xBF | 0xF3 | 0xF7 => {
                if out.len() >= 5 {
                    out[3] = MC_CARD_FLAGS;
                    out[4] = self.terminator;
                }
            }
            // 0xF0 MagicGate AuthXorF0 (`H-MC-01`: clean-room boundary; proprietary DES keys unimplemented)
            _ => {
                let last = out.len() - 1;
                out[last - 1] = MC_CARD_FLAGS;
                out[last] = self.terminator;
            }
        }
        true
    }
}

/// PlayStation 2 `SIO2` hardware controller (`0x1F80_8200..=0x1F80_8283`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Sio2Controller {
    /// `0x1F80_8200..=0x1F80_823F`: 16 command descriptors (`SEND3`).
    pub send3: [u32; 16],
    /// `0x1F80_8240..=0x1F80_825F`: interleaved `SEND1[0..4]` (even) & `SEND2[0..4]` (odd).
    pub send1_2: [u32; 8],
    /// `0x1F80_8268`: `SIO2_CTRL`.
    pub ctrl: u32,
    /// `0x1F80_826C`: `SIO2_RECV1` (`STAT6C`).
    pub recv1: u32,
    /// `0x1F80_8270`: `SIO2_RECV2` (`STAT70`).
    pub recv2: u32,
    /// `0x1F80_8274`: `SIO2_RECV3` (`STAT74`).
    pub recv3: u32,
    /// `0x1F80_8278`: `unk_78` (`ps2sdk` `sio2man.c` L156).
    pub unk_78: u32,
    /// `0x1F80_827C`: `unk_7c` (`ps2sdk` `sio2man.c` L172).
    pub unk_7c: u32,
    /// `0x1F80_8280`: `SIO2_STAT` / `ISTAT` (W1C).
    pub istat: u32,
    /// Inline bounded TX buffer (`FIFO_IN`).
    tx_buf: [u8; SIO2_FIFO_CAPACITY],
    tx_len: usize,
    /// Inline bounded RX buffer (`FIFO_OUT`).
    rx_buf: [u8; SIO2_FIFO_CAPACITY],
    rx_head: usize,
    rx_len: usize,
    /// Controller ports 0 (connected DS2) and 1 (disconnected).
    pub pads: [DualShock2State; 2],
    /// Memory card slots 0 and 1 (empty by default in Step 2).
    pub memcards: [Sio2MemCardSlot; 2],
}

impl Default for Sio2Controller {
    fn default() -> Self {
        Self::new()
    }
}

impl Sio2Controller {
    /// Construct a reset-initialized [`Sio2Controller`] (Port 0 DS2 connected, MemCard slots empty).
    pub fn new() -> Self {
        Self {
            send3: [0; 16],
            send1_2: [0; 8],
            ctrl: 0,
            recv1: SIO2_RECV1_DISCONNECTED,
            recv2: 0x0000_000F,
            recv3: 0,
            unk_78: 0,
            unk_7c: 0,
            istat: 0,
            tx_buf: [0; SIO2_FIFO_CAPACITY],
            tx_len: 0,
            rx_buf: [0; SIO2_FIFO_CAPACITY],
            rx_head: 0,
            rx_len: 0,
            pads: [
                DualShock2State::new_connected(),
                DualShock2State::new_disconnected(),
            ],
            memcards: [Sio2MemCardSlot::new_empty(), Sio2MemCardSlot::new_empty()],
        }
    }

    /// Push a single byte into the SIO2 TX FIFO (`0x1F80_8260` or IOP DMA Ch 11 `SIO2in`).
    #[inline]
    pub fn push_tx_byte(&mut self, byte: u8) {
        if self.tx_len < SIO2_FIFO_CAPACITY {
            self.tx_buf[self.tx_len] = byte;
            self.tx_len += 1;
        }
    }

    /// Pop a single byte from the SIO2 RX FIFO (`0x1F80_8264` or IOP DMA Ch 12 `SIO2out`).
    #[inline]
    pub fn pop_rx_byte(&mut self) -> u8 {
        if self.rx_head < self.rx_len {
            let b = self.rx_buf[self.rx_head];
            self.rx_head += 1;
            b
        } else {
            0xFF
        }
    }

    /// Apply an active-high [`DualShock2InputSnapshot`] to controller `port` (`0` or `1`).
    /// Ports `>= 2` are ignored cleanly.
    #[inline]
    pub fn set_pad_input(&mut self, port: usize, snapshot: DualShock2InputSnapshot) {
        if let Some(pad) = self.pads.get_mut(port) {
            pad.apply_input_snapshot(snapshot);
        }
    }

    /// Number of unread bytes currently waiting in the RX FIFO.
    #[inline]
    pub const fn rx_available(&self) -> usize {
        self.rx_len.saturating_sub(self.rx_head)
    }

    /// Read a 32-bit word from `0x1F80_8200..=0x1F80_8283`.
    pub fn read32(&mut self, paddr: u32) -> u32 {
        match paddr {
            0x1F80_8200..=0x1F80_823C => self.send3[((paddr - 0x1F80_8200) >> 2) as usize],
            0x1F80_8240..=0x1F80_825C => self.send1_2[((paddr - 0x1F80_8240) >> 2) as usize],
            0x1F80_8260 => 0,
            0x1F80_8264 => u32::from(self.pop_rx_byte()),
            0x1F80_8268 => self.ctrl,
            0x1F80_826C => self.recv1,
            0x1F80_8270 => self.recv2,
            0x1F80_8274 => self.recv3,
            0x1F80_8278 => self.unk_78,
            0x1F80_827C => self.unk_7c,
            0x1F80_8280 => self.istat,
            _ => 0,
        }
    }

    /// Write a 32-bit word to `0x1F80_8200..=0x1F80_8283`.
    /// Returns `true` if a transfer completed and IOP `IRQ 17` (`IopIrqFlags::SIO2`) should be raised.
    pub fn write32(&mut self, paddr: u32, val: u32) -> bool {
        match paddr {
            0x1F80_8200..=0x1F80_823C => {
                self.send3[((paddr - 0x1F80_8200) >> 2) as usize] = val;
                false
            }
            0x1F80_8240..=0x1F80_825C => {
                self.send1_2[((paddr - 0x1F80_8240) >> 2) as usize] = val;
                false
            }
            0x1F80_8260 => {
                self.push_tx_byte((val & 0xFF) as u8);
                false
            }
            0x1F80_8268 => {
                self.ctrl = val & !0x0D; // bits 0, 2, 3 are self-clearing action strobes
                if (val & 0x0C) != 0 {
                    // Reset FIFOs for a fresh transfer batch (`ps2tek` L3526 & `sio2man.c` L393).
                    self.tx_len = 0;
                    self.rx_head = 0;
                    self.rx_len = 0;
                }
                if (val & 0x01) != 0 {
                    self.execute_batch();
                    self.istat |= 1;
                    return true;
                }
                false
            }
            0x1F80_8278 => {
                self.unk_78 = val;
                false
            }
            0x1F80_827C => {
                self.unk_7c = val;
                false
            }
            0x1F80_8280 => {
                // W1C acknowledge (`sio2man.c` L296: `sio2_stat_set(sio2_stat_get())`).
                self.istat &= !val;
                false
            }
            _ => false,
        }
    }

    /// Execute all non-zero `SEND3` descriptors against the queued TX bytes and populate RX FIFO.
    fn execute_batch(&mut self) {
        self.rx_head = 0;
        self.rx_len = 0;
        let mut tx_cursor = 0usize;
        let mut any_connected = false;
        let mut ran_any = false;

        for desc in self.send3 {
            if desc == 0 {
                break;
            }
            ran_any = true;
            let port = (desc & 0x03) as usize;
            let raw_src_len = ((desc >> 8) & 0x1FF) as usize;
            let raw_dst_len = ((desc >> 18) & 0x1FF) as usize;
            let tx_len = if raw_src_len > 0 {
                raw_src_len
            } else {
                raw_dst_len
            };
            let rx_len = if raw_dst_len > 0 {
                raw_dst_len
            } else {
                raw_src_len
            };

            let tx_end = tx_cursor.saturating_add(tx_len).min(self.tx_len);
            let tx_slice = if tx_cursor < tx_end {
                &self.tx_buf[tx_cursor..tx_end]
            } else {
                &[]
            };
            tx_cursor = tx_cursor.saturating_add(tx_len).min(self.tx_len);

            let write_len = rx_len.min(SIO2_FIFO_CAPACITY.saturating_sub(self.rx_len));
            let rx_start = self.rx_len;
            let rx_slice = &mut self.rx_buf[rx_start..rx_start + write_len];
            rx_slice.fill(0xFF);

            let peripheral = tx_slice.first().copied().unwrap_or(0xFF);
            let connected = match peripheral {
                0x01 => {
                    if port < 2 {
                        self.pads[port].handle_packet(tx_slice, rx_slice)
                    } else {
                        false
                    }
                }
                0x81 => {
                    let slot = port & 1;
                    self.memcards[slot].handle_packet(tx_slice, rx_slice)
                }
                // 0x21 Multitap, 0x61 Infrared, or unknown -> disconnected
                _ => false,
            };
            any_connected |= connected;
            self.rx_len += write_len;
        }

        self.tx_len = 0;
        self.recv1 = if ran_any && any_connected {
            SIO2_RECV1_CONNECTED
        } else {
            SIO2_RECV1_DISCONNECTED
        };
        self.recv2 = 0x0000_000F;
        self.recv3 = 0;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn send_single_packet(sio2: &mut Sio2Controller, port: u32, tx: &[u8]) -> (u32, Vec<u8>) {
        let len = tx.len() as u32;
        assert!(!sio2.write32(0x1F80_8268, 0x0C));
        sio2.write32(0x1F80_8200, (port & 3) | (len << 8) | (len << 18));
        sio2.write32(0x1F80_8204, 0);
        for &b in tx {
            sio2.push_tx_byte(b);
        }
        assert!(sio2.write32(0x1F80_8268, 0x01));
        let recv1 = sio2.read32(0x1F80_826C);
        let mut out = Vec::with_capacity(tx.len());
        for _ in 0..tx.len() {
            out.push(sio2.pop_rx_byte());
        }
        (recv1, out)
    }

    #[test]
    fn dualshock2_config_query_and_pressure_poll_on_port0() {
        let mut sio2 = Sio2Controller::new();

        // Enter config mode (0x43, 0x01)
        let (r1, rep) = send_single_packet(&mut sio2, 0, &[0x01, 0x43, 0x00, 0x01, 0x00]);
        assert_eq!(r1, SIO2_RECV1_CONNECTED);
        assert_eq!(&rep[0..3], &[0xFF, DS2_ID_DIGITAL, 0x5A]);

        // Query model (0x45) -> DualShock 2 (model = 0x03)
        let (r1, rep) = send_single_packet(
            &mut sio2,
            0,
            &[0x01, 0x45, 0x00, 0x5A, 0x5A, 0x5A, 0x5A, 0x5A, 0x5A],
        );
        assert_eq!(r1, SIO2_RECV1_CONNECTED);
        assert_eq!(
            rep,
            vec![0xFF, 0xF3, 0x5A, 0x03, 0x02, 0x00, 0x02, 0x01, 0x00]
        );

        // SetPollMask (0x4F) -> switches to 0x79 (analog + 12 pressure bytes)
        let (_, rep) = send_single_packet(
            &mut sio2,
            0,
            &[0x01, 0x4F, 0x00, 0xFF, 0xFF, 0x03, 0x00, 0x00, 0x00],
        );
        assert_eq!(rep[8], 0x5A);

        // Exit config mode (0x43, 0x00)
        let _ = send_single_packet(&mut sio2, 0, &[0x01, 0x43, 0x00, 0x00, 0x00, 0, 0, 0, 0]);

        // Poll 21 bytes (0x42) -> neutral buttons (0xFF, 0xFF), sticks (0x7F*4), zero pressures
        let mut poll = [0u8; 21];
        poll[0] = 0x01;
        poll[1] = 0x42;
        let (r1, rep) = send_single_packet(&mut sio2, 0, &poll);
        assert_eq!(r1, SIO2_RECV1_CONNECTED);
        assert_eq!(
            &rep[0..9],
            &[0xFF, 0x79, 0x5A, 0xFF, 0xFF, 0x7F, 0x7F, 0x7F, 0x7F]
        );
        assert_eq!(&rep[9..21], &[0u8; 12]);

        // Port 1 is disconnected -> RECV1 = 0x1D100 and 0xFF bytes.
        let (r1, rep) = send_single_packet(&mut sio2, 1, &[0x01, 0x42, 0x00, 0x00, 0x00]);
        assert_eq!(r1, SIO2_RECV1_DISCONNECTED);
        assert_eq!(rep, vec![0xFF; 5]);
    }

    #[test]
    fn dualshock2_input_snapshot_polarity_wire_replies_and_neutral_roundtrip() {
        let mut sio2 = Sio2Controller::new();

        // 1. Neutral snapshot: active-high 0x0000 -> active-low wire 0xFFFF in digital (0x41) mode.
        let neutral = DualShock2InputSnapshot::neutral();
        assert_eq!(neutral.buttons, 0x0000);
        assert_eq!(neutral.sticks, [DS2_STICK_CENTER; 4]);
        assert_eq!(neutral.pressures, [0u8; 12]);
        sio2.set_pad_input(0, neutral);
        assert_eq!(sio2.pads[0].buttons, 0xFFFF);
        assert_eq!(sio2.pads[0].input_snapshot(), neutral);

        let (r1, rep) = send_single_packet(&mut sio2, 0, &[0x01, 0x42, 0x00, 0x00, 0x00]);
        assert_eq!(r1, SIO2_RECV1_CONNECTED);
        assert_eq!(rep, vec![0xFF, DS2_ID_DIGITAL, 0x5A, 0xFF, 0xFF]);

        // 2. Digital mode (0x41): active-high bits (Select bit 0, Left bit 7, L2 bit 8, Cross bit 14)
        // invert to active-low 0 bits on wire (`Buttons_lo = !(0x01 | 0x80) = 0x7E`,
        // `Buttons_hi = !(0x01 | 0x40) = 0xBE`).
        let mut digital_snap = DualShock2InputSnapshot::neutral();
        digital_snap.set_button(Ds2Button::Select, true);
        digital_snap.set_button(Ds2Button::Left, true);
        digital_snap.set_button(Ds2Button::L2, true);
        digital_snap.set_button(Ds2Button::Cross, true);
        assert_eq!(digital_snap.buttons, 0x4181);
        assert!(digital_snap.is_pressed(Ds2Button::Cross));
        assert!(!digital_snap.is_pressed(Ds2Button::Circle));

        sio2.set_pad_input(0, digital_snap);
        assert_eq!(sio2.pads[0].buttons, !0x4181u16);
        assert_eq!(sio2.pads[0].input_snapshot(), digital_snap);

        let (r1, rep) = send_single_packet(&mut sio2, 0, &[0x01, 0x42, 0x00, 0x00, 0x00]);
        assert_eq!(r1, SIO2_RECV1_CONNECTED);
        assert_eq!(rep, vec![0xFF, DS2_ID_DIGITAL, 0x5A, 0x7E, 0xBE]);

        // Verify every single one of the 16 Ds2Button variants inverts its exact wire bit.
        for button in Ds2Button::ALL {
            let mut one = DualShock2InputSnapshot::neutral();
            one.set_button(button, true);
            assert_eq!(one.buttons, 1u16 << (button as u8));
            sio2.set_pad_input(0, one);
            let (_, rep) = send_single_packet(&mut sio2, 0, &[0x01, 0x42, 0x00, 0x00, 0x00]);
            let wire_u16 = u16::from_le_bytes([rep[3], rep[4]]);
            assert_eq!(
                wire_u16,
                !(1u16 << (button as u8)),
                "wire bit for {button:?}"
            );
            assert_eq!(sio2.pads[0].input_snapshot().buttons, one.buttons);
        }

        // 3. Analog mode (0x73): switch via 0x43 enter -> 0x44 analog -> 0x43 exit.
        let _ = send_single_packet(&mut sio2, 0, &[0x01, 0x43, 0x00, 0x01, 0x00]);
        let _ = send_single_packet(
            &mut sio2,
            0,
            &[0x01, 0x44, 0x00, 0x01, 0x03, 0x00, 0x00, 0x00, 0x00],
        );
        let _ = send_single_packet(
            &mut sio2,
            0,
            &[0x01, 0x43, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00],
        );

        let mut analog_snap = DualShock2InputSnapshot {
            buttons: Ds2Button::Start.bit() | Ds2Button::Triangle.bit(),
            sticks: [0x10, 0x20, 0xE0, 0xF0],
            pressures: [0; 12],
        };
        sio2.set_pad_input(0, analog_snap);
        let (r1, rep) = send_single_packet(
            &mut sio2,
            0,
            &[0x01, 0x42, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00],
        );
        assert_eq!(r1, SIO2_RECV1_CONNECTED);
        assert_eq!(
            rep,
            vec![
                0xFF,
                DS2_ID_ANALOG,
                0x5A,
                !0x08u8, // Start (bit 3) active-low
                !0x10u8, // Triangle (bit 12 -> hi bit 4) active-low
                0x10,
                0x20,
                0xE0,
                0xF0,
            ]
        );
        // Active-high readback preserves sticks and button bits; digital-only struct init drives
        // 0xFF pressure for Triangle (`pressures[4]`).
        let mut expected_analog_readback = analog_snap;
        expected_analog_readback.pressures[4] = 0xFF;
        assert_eq!(sio2.pads[0].input_snapshot(), expected_analog_readback);

        // 4. DualShock 2 pressure mode (0x79): switch via 0x43 enter -> 0x4F -> 0x43 exit.
        let _ = send_single_packet(&mut sio2, 0, &[0x01, 0x43, 0x00, 0x01, 0x00, 0, 0, 0, 0]);
        let _ = send_single_packet(
            &mut sio2,
            0,
            &[0x01, 0x4F, 0x00, 0xFF, 0xFF, 0x03, 0x00, 0x00, 0x00],
        );
        let _ = send_single_packet(&mut sio2, 0, &[0x01, 0x43, 0x00, 0x00, 0x00, 0, 0, 0, 0]);

        analog_snap = DualShock2InputSnapshot::neutral();
        analog_snap.set_button(Ds2Button::Left, true); // pressure[1] = 0xFF, lo bit 7 = 0
        analog_snap.set_button_pressure(Ds2Button::Cross, 0x9A); // pressure[6] = 0x9A, hi bit 6 = 0
        analog_snap.set_button(Ds2Button::R1, true); // pressure[9] = 0xFF, hi bit 3 = 0
        analog_snap.sticks = [0x80, 0x7F, 0x00, 0xFF];
        sio2.set_pad_input(0, analog_snap);

        let mut poll21 = [0u8; 21];
        poll21[0] = 0x01;
        poll21[1] = 0x42;
        let (r1, rep) = send_single_packet(&mut sio2, 0, &poll21);
        assert_eq!(r1, SIO2_RECV1_CONNECTED);
        assert_eq!(
            &rep[0..9],
            &[
                0xFF,
                DS2_ID_ANALOG_PRESSURE,
                0x5A,
                !0x80u8,          // Left (bit 7)
                !(0x40u8 | 0x08), // Cross (bit 14) + R1 (bit 11)
                0x80,
                0x7F,
                0x00,
                0xFF,
            ]
        );
        let mut expected_pressures = [0u8; 12];
        expected_pressures[1] = 0xFF; // Left
        expected_pressures[6] = 0x9A; // Cross (custom analog pressure preserved)
        expected_pressures[9] = 0xFF; // R1
        assert_eq!(&rep[9..21], &expected_pressures);
        assert_eq!(sio2.pads[0].input_snapshot(), analog_snap);

        // 5. Releasing back to neutral clears all wire bits to 0xFFFF, centers sticks, and zeroes pressures.
        sio2.set_pad_input(0, DualShock2InputSnapshot::neutral());
        let (r1, rep) = send_single_packet(&mut sio2, 0, &poll21);
        assert_eq!(r1, SIO2_RECV1_CONNECTED);
        assert_eq!(
            &rep[0..9],
            &[
                0xFF,
                DS2_ID_ANALOG_PRESSURE,
                0x5A,
                0xFF,
                0xFF,
                DS2_STICK_CENTER,
                DS2_STICK_CENTER,
                DS2_STICK_CENTER,
                DS2_STICK_CENTER,
            ]
        );
        assert_eq!(&rep[9..21], &[0u8; 12]);
        assert_eq!(
            sio2.pads[0].input_snapshot(),
            DualShock2InputSnapshot::neutral()
        );
    }

    #[test]
    fn memcard_defaults_empty_and_optional_blank_8mb_probe_works() {
        let mut sio2 = Sio2Controller::new();

        // Default Step 2 state: empty slot -> disconnected.
        let (r1, rep) = send_single_packet(&mut sio2, 0, &[0x81, 0x11, 0x00, 0x00]);
        assert_eq!(r1, SIO2_RECV1_DISCONNECTED);
        assert_eq!(rep, vec![0xFF; 4]);

        // Attach blank 8 MiB card and verify 0x11 / 0x26 / 0x28 / 0x27.
        sio2.memcards[0] = Sio2MemCardSlot::new_blank_8mb();
        assert!(sio2.memcards[0].is_inserted());
        assert_eq!(
            sio2.memcards[0].as_bytes().map(<[u8]>::len),
            Some(MC_IMAGE_SIZE)
        );
        let (r1, rep) = send_single_packet(&mut sio2, 0, &[0x81, 0x11, 0x00, 0x00]);
        assert_eq!(r1, SIO2_RECV1_CONNECTED);
        assert_eq!(&rep[2..4], &[0x2B, 0x55]);

        let mut specs_tx = [0u8; 13];
        specs_tx[0] = 0x81;
        specs_tx[1] = 0x26;
        let (r1, rep) = send_single_packet(&mut sio2, 0, &specs_tx);
        assert_eq!(r1, SIO2_RECV1_CONNECTED);
        assert_eq!(
            &rep[2..13],
            &[0x2B, 0x00, 0x02, 0x10, 0x00, 0x00, 0x40, 0x00, 0x00, 0x52, 0x55]
        );

        // STAT80 W1C acknowledge.
        let stat = sio2.read32(0x1F80_8280);
        assert_ne!(stat, 0);
        sio2.write32(0x1F80_8280, stat);
        assert_eq!(sio2.read32(0x1F80_8280), 0);
    }

    #[test]
    fn memcard_8mb_page_write_read_ecc_erase_error_and_file_persistence() {
        // Invalid raw image size is rejected fail-fast.
        assert!(matches!(
            Sio2MemCardSlot::from_raw_image(vec![0u8; 1024]),
            Err(MemCardError::InvalidImageSize {
                actual: 1024,
                expected: MC_IMAGE_SIZE
            })
        ));

        let mut sio2 = Sio2Controller::new();
        sio2.memcards[0] = Sio2MemCardSlot::new_blank_8mb();
        assert!(!sio2.memcards[0].is_dirty());

        // 0x28 GetTerminator returns 0x55 before 0x27, then 0x27 SetTerminator(0x5A) matches `mcman_probePS2Card`.
        let (_, rep) = send_single_packet(&mut sio2, 0, &[0x81, 0x28, 0x00, 0x00, 0x00]);
        assert_eq!(&rep[2..5], &[0x2B, 0x55, 0x55]);
        let (_, rep) = send_single_packet(&mut sio2, 0, &[0x81, 0x27, 0x5A, 0x00, 0x00]);
        assert_eq!(&rep[3..5], &[0x2B, 0x5A]);

        // Prepare a 512-byte page + 16-byte Hamming ECC spare for page 17 (block 1, page 1)
        // and also write page 32 (block 2, page 0) to prove block 1 erase does not clobber block 2.
        let mut page_data = [0u8; MC_PAGE_DATA_SIZE];
        for (i, b) in page_data.iter_mut().enumerate() {
            *b = ((i.wrapping_mul(29) ^ 0xA5) & 0xFF) as u8;
        }
        let mut page_ecc = [0xFFu8; MC_PAGE_ECC_SIZE];
        for c in 0..4 {
            let chunk: &[u8; 128] = page_data[c * 128..(c + 1) * 128]
                .try_into()
                .expect("128-byte chunk");
            let ecc = compute_mc_ecc_128(chunk);
            page_ecc[c * 3..c * 3 + 3].copy_from_slice(&ecc);
        }

        let write_page =
            |sio2: &mut Sio2Controller, page: u32, data: &[u8; 512], ecc: &[u8; 16]| {
                let le = page.to_le_bytes();
                let edc = compute_mc_xor(&le);
                let (_, rep) = send_single_packet(
                    sio2,
                    0,
                    &[0x81, 0x22, le[0], le[1], le[2], le[3], edc, 0x00, 0x00],
                );
                assert_eq!(&rep[7..9], &[0x2B, 0x5A]);

                for c in 0..4 {
                    let mut tx = vec![0u8; 134];
                    tx[0] = 0x81;
                    tx[1] = 0x42;
                    tx[2] = 128;
                    tx[3..131].copy_from_slice(&data[c * 128..(c + 1) * 128]);
                    tx[131] = compute_mc_xor(&tx[3..131]);
                    let (_, rep) = send_single_packet(sio2, 0, &tx);
                    assert_eq!(rep[2], 0x2B);
                    assert_eq!(rep[3], 0x5A);
                    assert_eq!(rep[133], 0x5A);
                }
                let mut ecc_tx = vec![0u8; 22];
                ecc_tx[0] = 0x81;
                ecc_tx[1] = 0x42;
                ecc_tx[2] = 16;
                ecc_tx[3..19].copy_from_slice(ecc);
                ecc_tx[19] = compute_mc_xor(ecc);
                let (_, rep) = send_single_packet(sio2, 0, &ecc_tx);
                assert_eq!(rep[21], 0x5A);

                let (_, rep) = send_single_packet(sio2, 0, &[0x81, 0x81, 0x00, 0x00]);
                assert_eq!(&rep[2..4], &[0x2B, 0x5A]);
            };

        let read_page = |sio2: &mut Sio2Controller, page: u32| -> ([u8; 512], [u8; 16]) {
            let le = page.to_le_bytes();
            let edc = compute_mc_xor(&le);
            let (_, rep) = send_single_packet(
                sio2,
                0,
                &[0x81, 0x23, le[0], le[1], le[2], le[3], edc, 0x00, 0x00],
            );
            assert_eq!(&rep[7..9], &[0x2B, 0x5A]);

            let mut out_data = [0u8; 512];
            for c in 0..4 {
                let mut tx = vec![0u8; 134];
                tx[0] = 0x81;
                tx[1] = 0x43;
                tx[2] = 128;
                let (_, rep) = send_single_packet(sio2, 0, &tx);
                assert_eq!(rep[2], 0x2B);
                assert_eq!(rep[3], 0x5A);
                assert_eq!(rep[132], compute_mc_xor(&rep[4..132]));
                assert_eq!(rep[133], 0x5A);
                out_data[c * 128..(c + 1) * 128].copy_from_slice(&rep[4..132]);
            }
            let mut ecc_tx = vec![0u8; 22];
            ecc_tx[0] = 0x81;
            ecc_tx[1] = 0x43;
            ecc_tx[2] = 16;
            let (_, rep) = send_single_packet(sio2, 0, &ecc_tx);
            assert_eq!(rep[20], compute_mc_xor(&rep[4..20]));
            assert_eq!(rep[21], 0x5A);
            let mut out_ecc = [0u8; 16];
            out_ecc.copy_from_slice(&rep[4..20]);

            let (_, rep) = send_single_packet(sio2, 0, &[0x81, 0x81, 0x00, 0x00]);
            assert_eq!(&rep[2..4], &[0x2B, 0x5A]);
            (out_data, out_ecc)
        };

        write_page(&mut sio2, 17, &page_data, &page_ecc);
        write_page(&mut sio2, 32, &page_data, &page_ecc);
        assert!(sio2.memcards[0].is_dirty());

        let (got_data, got_ecc) = read_page(&mut sio2, 17);
        assert_eq!(got_data, page_data);
        assert_eq!(got_ecc, page_ecc);

        // Save to temp file, reload into a fresh slot, and verify persistence & dirty clear.
        let tmp_path = std::env::temp_dir().join("ps2_emu_test_memcard_8mb.ps2");
        sio2.memcards[0]
            .save_to_file(&tmp_path)
            .expect("save 8MB memcard");
        assert!(!sio2.memcards[0].is_dirty());

        let mut sio2_reloaded = Sio2Controller::new();
        sio2_reloaded.memcards[0] =
            Sio2MemCardSlot::load_from_file(&tmp_path).expect("reload 8MB memcard");
        let _ = std::fs::remove_file(&tmp_path);
        let (_, _) = send_single_packet(&mut sio2_reloaded, 0, &[0x81, 0x27, 0x5A, 0x00, 0x00]);
        let (reloaded_data, reloaded_ecc) = read_page(&mut sio2_reloaded, 17);
        assert_eq!(reloaded_data, page_data);
        assert_eq!(reloaded_ecc, page_ecc);

        // Erase block 1 (`0x21` page 17 -> `0x82`): erases pages 16..32 to 0xFF, keeps page 32 intact!
        let le17 = 17u32.to_le_bytes();
        let (_, rep) = send_single_packet(
            &mut sio2_reloaded,
            0,
            &[
                0x81,
                0x21,
                le17[0],
                le17[1],
                le17[2],
                le17[3],
                compute_mc_xor(&le17),
                0x00,
                0x00,
            ],
        );
        assert_eq!(&rep[7..9], &[0x2B, 0x5A]);
        let (_, rep) = send_single_packet(&mut sio2_reloaded, 0, &[0x81, 0x82, 0x00, 0x00]);
        assert_eq!(&rep[2..4], &[0x2B, 0x5A]);

        let (erased_data, erased_ecc) = read_page(&mut sio2_reloaded, 17);
        assert_eq!(erased_data, [0xFFu8; 512]);
        assert_eq!(erased_ecc, [0xFFu8; 16]);
        let (kept_data, kept_ecc) = read_page(&mut sio2_reloaded, 32);
        assert_eq!(kept_data, page_data);
        assert_eq!(kept_ecc, page_ecc);

        // Bad XOR EDC and out-of-range page return error terminator 0x66 cleanly.
        let (_, bad_edc) = send_single_packet(
            &mut sio2_reloaded,
            0,
            &[0x81, 0x23, 0x01, 0x00, 0x00, 0x00, 0xFF, 0x00, 0x00],
        );
        assert_eq!(bad_edc[8], MC_ERROR_TERMINATOR);
        let oob = (MC_TOTAL_PAGES as u32).to_le_bytes();
        let (_, bad_oob) = send_single_packet(
            &mut sio2_reloaded,
            0,
            &[
                0x81,
                0x23,
                oob[0],
                oob[1],
                oob[2],
                oob[3],
                compute_mc_xor(&oob),
                0x00,
                0x00,
            ],
        );
        assert_eq!(bad_oob[8], MC_ERROR_TERMINATOR);

        // Ejecting returns slot to empty disconnected state.
        sio2_reloaded.memcards[0].eject();
        assert!(!sio2_reloaded.memcards[0].is_inserted());
        let (r1, _) = send_single_packet(&mut sio2_reloaded, 0, &[0x81, 0x11, 0x00, 0x00]);
        assert_eq!(r1, SIO2_RECV1_DISCONNECTED);
    }
}

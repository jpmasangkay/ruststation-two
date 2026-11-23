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

/// Maximum byte capacity of the SIO2 TX (`FIFO_IN`) and RX (`FIFO_OUT`) inline queues.
pub const SIO2_FIFO_CAPACITY: usize = 2048;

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

/// Clean-room 8 MiB PS2 Memory Card slot probe responder (empty by default in Step 2 per
/// Decision #2 Option A; ready for Step 3 backing storage & MagicGate).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct Sio2MemCardSlot {
    /// Whether an 8 MiB PS2 memory card is inserted (`false` by default in Step 2).
    pub inserted: bool,
    /// Protocol terminator byte (`0x55` on reset, updated by command `0x27`, `ps2tek` L3575).
    pub terminator: u8,
}

impl Default for Sio2MemCardSlot {
    fn default() -> Self {
        Self::new_empty()
    }
}

impl Sio2MemCardSlot {
    /// Create an empty memory card slot (`RECV1 = 0x1D100`, replies `0xFF`).
    pub const fn new_empty() -> Self {
        Self {
            inserted: false,
            terminator: 0x55,
        }
    }

    /// Create a connected 8 MiB PS2 memory card slot probe responder.
    pub const fn new_blank_8mb() -> Self {
        Self {
            inserted: true,
            terminator: 0x55,
        }
    }

    /// Process a single SIO2 memory card command (`0x81`, `cmd`, ...).
    /// Returns `true` if a card is inserted and responded.
    pub fn handle_packet(&mut self, tx: &[u8], out: &mut [u8]) -> bool {
        out.fill(0xFF);
        if !self.inserted || tx.len() < 2 || out.len() < 4 {
            return false;
        }
        let cmd = tx[1];
        match cmd {
            // 0x11 Probe / 0x12 Unk12 / 0x81 ReadWriteEnd / 0x82 EraseBlock (`ps2tek` L3568–3655)
            0x11 | 0x12 | 0x81 | 0x82 => {
                out[2] = 0x2B;
                out[3] = self.terminator;
            }
            // 0x26 GetSpecs: 512 B/page, 16 pages/erase block, 16384 pages (8 MiB), XOR=0x52 (`ps2tek` L3606)
            0x26 => {
                if out.len() >= 13 {
                    let specs: [u8; 10] =
                        [0x2B, 0x00, 0x02, 0x10, 0x00, 0x00, 0x40, 0x00, 0x00, 0x52];
                    out[2..12].copy_from_slice(&specs);
                    out[12] = self.terminator;
                }
            }
            // 0x27 SetTerminator (`ps2tek` L3610)
            0x27 => {
                if out.len() >= 5 {
                    let old = self.terminator;
                    if let Some(&new_term) = tx.get(2) {
                        self.terminator = new_term;
                    }
                    out[3] = 0x2B;
                    out[4] = old;
                }
            }
            // 0x28 GetTerminator (`ps2tek` L3617)
            0x28 => {
                if out.len() >= 5 {
                    out[2] = 0x2B;
                    out[3] = self.terminator;
                    out[4] = 0x55;
                }
            }
            // 0xBF UnkBF (`ps2tek` L3658)
            0xBF => {
                if out.len() >= 5 {
                    out[3] = 0x2B;
                    out[4] = self.terminator;
                }
            }
            _ => {
                let last = out.len() - 1;
                out[last - 1] = 0x2B;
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
    fn memcard_defaults_empty_and_optional_blank_8mb_probe_works() {
        let mut sio2 = Sio2Controller::new();

        // Default Step 2 state: empty slot -> disconnected.
        let (r1, rep) = send_single_packet(&mut sio2, 0, &[0x81, 0x11, 0x00, 0x00]);
        assert_eq!(r1, SIO2_RECV1_DISCONNECTED);
        assert_eq!(rep, vec![0xFF; 4]);

        // Attach blank 8 MiB card probe responder and verify 0x11 / 0x26 / 0x27.
        sio2.memcards[0] = Sio2MemCardSlot::new_blank_8mb();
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
}

//! Deterministic PlayStation 2 CDVD Real-Time Clock (RTC) interface and BCD codecs.
//!
//! Primary clean-room sources (`FETCHED`):
//! - `ps2tek` (`local/ps2tek/index.html` L3374–3403): `0x08 ReadRTC` returns 8 bytes
//!   `[0, second, minute, hour, 0, day, month, year]` in BCD.
//! - `ps2sdk` (`AFL-2.0`, `iop/cdvd/cdvdman/src/cdvdman.c` L7934–7972): `sceCdReadClock` reads
//!   8 bytes via S-cmd `0x08`, and `sceCdWriteClock` sends 7 bytes (`&clock->second`,
//!   `sizeof(clock) - 1`) via S-cmd `0x09` and reads 1 status byte.
//! - `Play!` (`BSD-2-Clause`, `Source/iop/Iop_Cdvdman.cpp` L88–102): confirms BCD byte order
//!   and `year % 100` (`2000..=2099`).

use crate::CdvdError;

/// Calendar timestamp stored in the PlayStation 2 Mechacon RTC (decimal fields).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct RtcTime {
    /// `0..=59`
    pub second: u8,
    /// `0..=59`
    pub minute: u8,
    /// `0..=23`
    pub hour: u8,
    /// `1..=31`
    pub day: u8,
    /// `1..=12`
    pub month: u8,
    /// `0..=99` (years since 2000)
    pub year: u8,
}

impl Default for RtcTime {
    /// Deterministic PlayStation 2 Japanese launch date (`2000-03-04 00:00:00` JST).
    fn default() -> Self {
        Self {
            second: 0,
            minute: 0,
            hour: 0,
            day: 4,
            month: 3,
            year: 0,
        }
    }
}

impl RtcTime {
    /// Encode a decimal value `0..=99` into packed BCD.
    #[inline]
    pub const fn to_bcd(val: u8) -> u8 {
        let clamped = if val > 99 { 99 } else { val };
        ((clamped / 10) << 4) | (clamped % 10)
    }

    /// Decode a packed BCD byte into decimal `0..=99`, returning `None` for invalid nibbles.
    #[inline]
    pub const fn from_bcd(bcd: u8) -> Option<u8> {
        let hi = bcd >> 4;
        let lo = bcd & 0x0F;
        if hi <= 9 && lo <= 9 {
            Some(hi * 10 + lo)
        } else {
            None
        }
    }

    /// Encode this timestamp as the 8-byte `0x08 ReadRTC` response payload (`stat = 0`).
    #[inline]
    pub const fn to_cdvd_bytes(self) -> [u8; 8] {
        [
            0x00,
            Self::to_bcd(self.second),
            Self::to_bcd(self.minute),
            Self::to_bcd(self.hour),
            0x00,
            Self::to_bcd(self.day),
            Self::to_bcd(self.month),
            Self::to_bcd(self.year),
        ]
    }

    /// Parse a `0x09 WriteRTC` parameter payload.
    ///
    /// Accepts both the 7-byte payload sent by `ps2sdk` `cdvdman.c` L7971 (`[sec, min, hr, pad,
    /// day, month, year]`) and the 8-byte payload documented in `ps2tek` L3394 (`[ignored, sec,
    /// min, hr, pad, day, month, year]`).
    pub fn from_cdvd_write_params(params: &[u8]) -> Result<Self, CdvdError> {
        let fields = match params.len() {
            7 => params,
            8 => &params[1..8],
            _ => return Err(CdvdError::InvalidRtcTime),
        };
        let second = Self::from_bcd(fields[0]).ok_or(CdvdError::InvalidRtcTime)?;
        let minute = Self::from_bcd(fields[1]).ok_or(CdvdError::InvalidRtcTime)?;
        let hour = Self::from_bcd(fields[2]).ok_or(CdvdError::InvalidRtcTime)?;
        // fields[3] is padding / unused
        let day = Self::from_bcd(fields[4]).ok_or(CdvdError::InvalidRtcTime)?;
        let month = Self::from_bcd(fields[5] & 0x7F).ok_or(CdvdError::InvalidRtcTime)?;
        let year = Self::from_bcd(fields[6]).ok_or(CdvdError::InvalidRtcTime)?;

        if second >= 60 || minute >= 60 || hour >= 24 || !(1..=12).contains(&month) {
            return Err(CdvdError::InvalidRtcTime);
        }
        let max_day = days_in_month(year, month);
        if day < 1 || day > max_day {
            return Err(CdvdError::InvalidRtcTime);
        }

        Ok(Self {
            second,
            minute,
            hour,
            day,
            month,
            year,
        })
    }

    /// Advance this timestamp by `seconds` (capped to avoid unbounded loops).
    pub fn advance_seconds(&mut self, seconds: u32) {
        let mut rem = seconds;
        while rem > 0 {
            let to_min = 60 - u32::from(self.second);
            if rem < to_min {
                self.second += rem as u8;
                return;
            }
            rem -= to_min;
            self.second = 0;
            self.minute += 1;
            if self.minute >= 60 {
                self.minute = 0;
                self.hour += 1;
                if self.hour >= 24 {
                    self.hour = 0;
                    self.day += 1;
                    if self.day > days_in_month(self.year, self.month) {
                        self.day = 1;
                        self.month += 1;
                        if self.month > 12 {
                            self.month = 1;
                            self.year = (self.year + 1) % 100;
                        }
                    }
                }
            }
        }
    }
}

#[inline]
const fn days_in_month(year: u8, month: u8) -> u8 {
    match month {
        1 | 3 | 5 | 7 | 8 | 10 | 12 => 31,
        4 | 6 | 9 | 11 => 30,
        2 => {
            if (year & 3) == 0 {
                29
            } else {
                28
            }
        }
        _ => 31,
    }
}

/// Injectable RTC clock abstraction so emulation stays 100% deterministic and replayable.
pub trait RtcClock: Send {
    /// Read the current RTC timestamp.
    fn now(&self) -> RtcTime;
    /// Overwrite the RTC timestamp (`0x09 WriteRTC`).
    fn set(&mut self, time: RtcTime);
}

/// Deterministic in-memory RTC clock that never queries host wall-clock time.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct FixedRtcClock {
    time: RtcTime,
}

impl FixedRtcClock {
    /// Create a fixed clock initialized to `time`.
    pub const fn new(time: RtcTime) -> Self {
        Self { time }
    }
}

impl RtcClock for FixedRtcClock {
    #[inline]
    fn now(&self) -> RtcTime {
        self.time
    }

    #[inline]
    fn set(&mut self, time: RtcTime) {
        self.time = time;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bcd_roundtrip_and_7_vs_8_byte_write_rtc() {
        let t = RtcTime {
            second: 45,
            minute: 32,
            hour: 19,
            day: 29,
            month: 2,
            year: 24,
        };
        let encoded = t.to_cdvd_bytes();
        assert_eq!(encoded, [0x00, 0x45, 0x32, 0x19, 0x00, 0x29, 0x02, 0x24]);

        // 7-byte ps2sdk payload (&clock->second)
        assert_eq!(
            RtcTime::from_cdvd_write_params(&encoded[1..8]).expect("7-byte write RTC"),
            t
        );
        // 8-byte ps2tek payload
        assert_eq!(
            RtcTime::from_cdvd_write_params(&encoded).expect("8-byte write RTC"),
            t
        );

        // Reject invalid BCD nibble and invalid Feb 29 on non-leap year.
        assert!(RtcTime::from_cdvd_write_params(&[0x5A, 0, 0, 0, 1, 1, 0]).is_err());
        assert!(RtcTime::from_cdvd_write_params(&[0, 0, 0, 0, 0x29, 0x02, 0x23]).is_err());
    }

    #[test]
    fn advance_seconds_rolls_over_leap_day_and_year() {
        let mut t = RtcTime {
            second: 59,
            minute: 59,
            hour: 23,
            day: 31,
            month: 12,
            year: 99,
        };
        t.advance_seconds(1);
        assert_eq!(
            t,
            RtcTime {
                second: 0,
                minute: 0,
                hour: 0,
                day: 1,
                month: 1,
                year: 0,
            }
        );
    }
}

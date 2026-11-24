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

    /// Advance this timestamp by `seconds` in `O(1)` time (bounded to `<= 12` month steps,
    /// wrapping cleanly across the 100-year `2000..=2099` Mechacon RTC epoch).
    pub fn advance_seconds(&mut self, seconds: u32) {
        // Normalize any out-of-range fields before modular arithmetic.
        self.second %= 60;
        self.minute %= 60;
        self.hour %= 24;
        self.year %= 100;
        if !(1..=12).contains(&self.month) {
            self.month = 1;
        }
        let max_day = days_in_month(self.year, self.month);
        if self.day < 1 || self.day > max_day {
            self.day = 1;
        }

        if seconds == 0 {
            return;
        }

        let rem_secs = u64::from(seconds) % SECONDS_PER_100_YEARS;
        let total_secs = u64::from(self.second) + rem_secs;
        self.second = (total_secs % 60) as u8;
        let total_mins = u64::from(self.minute) + (total_secs / 60);
        self.minute = (total_mins % 60) as u8;
        let total_hours = u64::from(self.hour) + (total_mins / 60);
        self.hour = (total_hours % 24) as u8;
        let rem_days = (total_hours / 24) as u32;

        if rem_days == 0 {
            return;
        }

        let cur_day_of_century = date_to_day_of_century(self.year, self.month, self.day);
        let next_day_of_century = (cur_day_of_century + rem_days) % DAYS_PER_100_YEARS;
        let (year, month, day) = day_of_century_to_date(next_day_of_century);
        self.year = year;
        self.month = month;
        self.day = day;

        debug_assert!(self.year < 100);
        debug_assert!((1..=12).contains(&self.month));
        debug_assert!((1..=days_in_month(self.year, self.month)).contains(&self.day));
    }
}

/// Exact number of days in the 100-year `2000..=2099` Mechacon RTC epoch (`25` leap + `75` normal).
const DAYS_PER_100_YEARS: u32 = 25 * 366 + 75 * 365;

/// Exact number of seconds in the 100-year Mechacon RTC epoch (`3_155_760_000` s).
const SECONDS_PER_100_YEARS: u64 = (DAYS_PER_100_YEARS as u64) * 86_400;

/// Cumulative days before month `1..=12` in a non-leap year.
const DAYS_BEFORE_MONTH: [u32; 12] = [0, 31, 59, 90, 120, 151, 181, 212, 243, 273, 304, 334];

/// Days in one 4-year Mechacon cycle starting at a leap year (`366 + 365 * 3`).
const DAYS_PER_4_YEARS: u32 = 1_461;

#[inline]
const fn date_to_day_of_century(year: u8, month: u8, day: u8) -> u32 {
    let y = year as u32;
    let leap_years_before = if y == 0 { 0 } else { (y - 1) / 4 + 1 };
    let days_before_year = y * 365 + leap_years_before;
    let m_idx = (month - 1) as usize;
    let leap_day = if (year & 3) == 0 && month > 2 { 1 } else { 0 };
    days_before_year + DAYS_BEFORE_MONTH[m_idx] + leap_day + (day as u32 - 1)
}

#[inline]
const fn day_of_century_to_date(day_of_century: u32) -> (u8, u8, u8) {
    let quad = day_of_century / DAYS_PER_4_YEARS;
    let rem_in_quad = day_of_century % DAYS_PER_4_YEARS;
    let (y_in_quad, mut doy) = if rem_in_quad < 366 {
        (0, rem_in_quad)
    } else {
        let r = rem_in_quad - 366;
        (1 + r / 365, r % 365)
    };
    let year = (quad * 4 + y_in_quad) as u8;
    let mut month = 1u8;
    while month <= 12 {
        let dim = days_in_month(year, month) as u32;
        if doy < dim {
            return (year, month, (doy + 1) as u8);
        }
        doy -= dim;
        month += 1;
    }
    (year, 12, 31)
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

    #[test]
    fn advance_seconds_handles_u32_max_leap_day_and_full_century_wrap_in_o1() {
        // Exact 100-year wrap returns to the identical timestamp.
        let leap = RtcTime {
            second: 56,
            minute: 34,
            hour: 12,
            day: 29,
            month: 2,
            year: 4,
        };
        let mut wrapped = leap;
        wrapped.advance_seconds(SECONDS_PER_100_YEARS as u32);
        assert_eq!(wrapped, leap);

        // Leap day rollover on Feb 28 2000 -> Feb 29 2000 -> Mar 1 2000.
        let mut t = RtcTime {
            second: 0,
            minute: 0,
            hour: 0,
            day: 28,
            month: 2,
            year: 0,
        };
        t.advance_seconds(86_400);
        assert_eq!((t.year, t.month, t.day), (0, 2, 29));
        t.advance_seconds(86_400);
        assert_eq!((t.year, t.month, t.day), (0, 3, 1));

        // u32::MAX (4,294,967,295 s = 100 years + 13,185 days + 6h 28m 15s) completes instantly.
        // 13,185 days from 2000-01-01 = 9 * 1461 (36 years -> 2036-01-01, leap year) + 36 days = 2036-02-06.
        let mut epoch = RtcTime {
            second: 0,
            minute: 0,
            hour: 0,
            day: 1,
            month: 1,
            year: 0,
        };
        epoch.advance_seconds(u32::MAX);
        assert_eq!(
            epoch,
            RtcTime {
                second: 15,
                minute: 28,
                hour: 6,
                day: 6,
                month: 2,
                year: 36,
            }
        );
    }
}

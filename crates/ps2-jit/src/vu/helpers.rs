//! `extern "C"` Runtime Helpers Invoked from Compiled x86-64 `VU0`/`VU1` Microprograms.
//!
//! Every helper takes at most 4 register arguments (`Win64` & `SysV AMD64` clean).

use ps2_common::ps2float::{self, Fcr31Flags};
use ps2_core::vu::efu::exec_efu_op;
use ps2_core::vu::micro::{
    compute_clip_bits, exec_upper_op_with_sources, lane_enabled, vu_ftoi, vu_itof,
};
use ps2_core::vu::pipeline::{
    advance_cycle_with_fmac, compute_stall_cycles, efu_latency, merge_fdiv_into_status,
    merge_mac_into_status, FDIV_LATENCY_DIV_SQRT, FDIV_LATENCY_RSQRT,
};
use ps2_core::vu::VuState;

/// Pre-LIW stall check and exact stall-cycle consumption helper.
///
/// Argument packing:
/// - `upper_and_lower`: `(lower as u64) | ((upper as u64) << 32)`
/// - `budget_and_flags`: `(remaining_cycles as u64) | ((has_i_bit as u64) << 32)`
///
/// Returns:
/// - `stall_consumed` (`0..remaining_cycles`) when the LIW is now ready to issue (`bit 31 == 0`).
/// - `remaining_cycles | 0x8000_0000` when the cycle budget was exhausted mid-stall (caller must
///   yield at current `pc`; `vu.pipeline.stall_cycles_remaining` is updated bit-identically to
///   `try_advance_stall_cycle`).
///
/// # Safety
/// `vu` must be a valid, uniquely borrowed pointer for the duration of the call.
pub unsafe extern "C" fn vu_consume_stalls(
    vu: *mut VuState,
    upper_and_lower: u64,
    budget_and_flags: u64,
) -> u64 {
    // SAFETY: `VuJit` holds exclusive `&mut VuState` across native execution.
    let vu = unsafe { &mut *vu };
    let lower = upper_and_lower as u32;
    let upper = (upper_and_lower >> 32) as u32;
    let remaining = budget_and_flags as u32;
    let has_i_bit = ((budget_and_flags >> 32) & 1) != 0;

    let stall = if vu.pipeline.stall_cycles_remaining > 0 {
        u32::from(vu.pipeline.stall_cycles_remaining)
    } else {
        u32::from(compute_stall_cycles(&vu.pipeline, upper, lower, has_i_bit))
    };

    if stall == 0 {
        return 0;
    }

    let consume = stall.min(remaining);
    for _ in 0..consume {
        advance_cycle_with_fmac(vu, (0, 0), None);
    }

    if stall >= remaining {
        vu.pipeline.stall_cycles_remaining = (stall - remaining) as u8;
        u64::from(remaining) | 0x8000_0000
    } else {
        vu.pipeline.stall_cycles_remaining = 0;
        u64::from(stall)
    }
}

/// Advance `vu.pipeline.fdiv_cycles` and `vu.pipeline.efu_cycles` by 1 cycle when either is active,
/// committing pending `Q`/`I`/`D` or `P` upon reaching `0`.
///
/// # Safety
/// `vu` must be a valid, uniquely borrowed pointer.
pub unsafe extern "C" fn vu_tick_fdiv_efu(vu: *mut VuState) {
    // SAFETY: Exclusive borrow held by `VuJit`.
    let vu = unsafe { &mut *vu };
    if vu.pipeline.fdiv_cycles > 0 {
        vu.pipeline.fdiv_cycles -= 1;
        if vu.pipeline.fdiv_cycles == 0 {
            vu.q = vu.pipeline.fdiv_pending_q;
            vu.status_flag = merge_fdiv_into_status(
                vu.status_flag,
                vu.pipeline.fdiv_pending_i,
                vu.pipeline.fdiv_pending_d,
            );
            vu.pipeline.fdiv_pending_i = false;
            vu.pipeline.fdiv_pending_d = false;
        }
    }
    if vu.pipeline.efu_cycles > 0 {
        vu.pipeline.efu_cycles -= 1;
        if vu.pipeline.efu_cycles == 0 {
            vu.p = vu.pipeline.efu_pending_p;
        }
    }
}

/// Shift the 3-stage `mac_queue` / `mac_valid` pipeline by 1 cycle and retire `mac_queue[2]` into
/// `vu.mac_flag` and `vu.status_flag` (`merge_mac_into_status`), pushing `(has_mac, new_mac)` into
/// stage 0.
///
/// `packed_mac`: `bit 16` = `has_mac`, `bits 0..16` = `mac_val`.
///
/// # Safety
/// `vu` must be a valid, uniquely borrowed pointer.
pub unsafe extern "C" fn vu_shift_mac_queue(vu: *mut VuState, packed_mac: u32) {
    // SAFETY: Exclusive borrow held by `VuJit`.
    let vu = unsafe { &mut *vu };
    if vu.pipeline.mac_valid[2] {
        let retired = vu.pipeline.mac_queue[2];
        vu.mac_flag = retired;
        vu.status_flag = merge_mac_into_status(vu.status_flag, retired);
    }
    vu.pipeline.mac_queue[2] = vu.pipeline.mac_queue[1];
    vu.pipeline.mac_valid[2] = vu.pipeline.mac_valid[1];
    vu.pipeline.mac_queue[1] = vu.pipeline.mac_queue[0];
    vu.pipeline.mac_valid[1] = vu.pipeline.mac_valid[0];
    if (packed_mac & 0x0001_0000) != 0 {
        vu.pipeline.mac_queue[0] = (packed_mac & 0xFFFF) as u16;
        vu.pipeline.mac_valid[0] = true;
    } else {
        vu.pipeline.mac_queue[0] = 0;
        vu.pipeline.mac_valid[0] = false;
    }
}

/// Bit-exact `ps2float` Upper FMAC helper when `vs`/`vt` are read directly from `vu.vf` (no Lower
/// same-cycle `VF` conflict on `fs`/`ft`), returning `(has_mac << 16) | mac` if `compute_mac != 0`.
///
/// # Safety
/// `vu` must be a valid, uniquely borrowed pointer.
pub unsafe extern "C" fn vu_upper_exact_direct(
    vu: *mut VuState,
    upper: u32,
    compute_mac: u32,
) -> u32 {
    // SAFETY: Exclusive borrow held by `VuJit`.
    let vu = unsafe { &mut *vu };
    let fs = ((upper >> 11) & 0x1F) as usize;
    let ft = ((upper >> 16) & 0x1F) as usize;
    let vs = *vu.read_vf(fs).u32_lanes();
    let vt = *vu.read_vf(ft).u32_lanes();
    let q_val = vu.q;
    let i_val = vu.i;
    match exec_upper_op_with_sources(vu, upper, vs, vt, q_val, i_val) {
        Some(mac) if compute_mac != 0 => 0x0001_0000 | u32::from(mac),
        _ => 0,
    }
}

/// Bit-exact `ps2float` Upper FMAC helper using pre-LIW snapshotted `[vs, vt]` (32 bytes on caller
/// stack) when Lower overwrote `fs` or `ft` in the same LIW.
///
/// # Safety
/// `vu` must be valid & uniquely borrowed; `saved_vs_vt` must point to 8 contiguous `u32` words
/// (`[vs.x..vs.w, vt.x..vt.w]`).
pub unsafe extern "C" fn vu_upper_exact_saved(
    vu: *mut VuState,
    upper: u32,
    saved_vs_vt: *const u32,
    compute_mac: u32,
) -> u32 {
    // SAFETY: Exclusive borrow held by `VuJit`.
    let vu = unsafe { &mut *vu };
    // SAFETY: Caller allocates 32-byte aligned buffer `[u32; 8]` on the stack.
    let buf = unsafe { std::slice::from_raw_parts(saved_vs_vt, 8) };
    let vs = [buf[0], buf[1], buf[2], buf[3]];
    let vt = [buf[4], buf[5], buf[6], buf[7]];
    let q_val = vu.q;
    let i_val = vu.i;
    match exec_upper_op_with_sources(vu, upper, vs, vt, q_val, i_val) {
        Some(mac) if compute_mac != 0 => 0x0001_0000 | u32::from(mac),
        _ => 0,
    }
}

/// Bit-exact `CLIPw.xyz fs, ft` helper updating `vu.pipeline.clip_latest`.
///
/// `saved_vs_vt` is null when reading directly from `vu.vf`, or points to pre-LIW `[vs, vt]`.
///
/// # Safety
/// `vu` must be valid & uniquely borrowed; if non-null, `saved_vs_vt` points to `[u32; 8]`.
pub unsafe extern "C" fn vu_upper_clip(vu: *mut VuState, upper: u32, saved_vs_vt: *const u32) {
    // SAFETY: Exclusive borrow held by `VuJit`.
    let vu = unsafe { &mut *vu };
    let (fs_reg, ft_w) = if saved_vs_vt.is_null() {
        let fs = ((upper >> 11) & 0x1F) as usize;
        let ft = ((upper >> 16) & 0x1F) as usize;
        (vu.read_vf(fs), vu.read_vf_lane(ft, 3))
    } else {
        // SAFETY: Non-null caller stack buffer holds 8 `u32` words `[vs, vt]`.
        let buf = unsafe { std::slice::from_raw_parts(saved_vs_vt, 8) };
        (
            ps2_common::Reg128::from_u32x4(buf[0], buf[1], buf[2], buf[3]),
            buf[7],
        )
    };
    let bits = compute_clip_bits(fs_reg, ft_w);
    vu.pipeline.clip_latest = ((vu.pipeline.clip_latest << 6) | bits) & 0x00FF_FFFF;
}

/// Bit-exact `ITOF0/4/12/15` / `FTOI0/4/12/15` helper (`saved_vs_vt` null if no Lower conflict).
///
/// # Safety
/// `vu` must be valid & uniquely borrowed; if non-null, `saved_vs_vt` points to `[u32; 8]`.
pub unsafe extern "C" fn vu_upper_cvt(vu: *mut VuState, upper: u32, saved_vs_vt: *const u32) {
    // SAFETY: Exclusive borrow held by `VuJit`.
    let vu = unsafe { &mut *vu };
    let dest = ((upper >> 21) & 0xF) as u8;
    let ft = ((upper >> 16) & 0x1F) as usize;
    let fs = ((upper >> 11) & 0x1F) as usize;
    let vs = if saved_vs_vt.is_null() {
        *vu.read_vf(fs).u32_lanes()
    } else {
        // SAFETY: Non-null caller stack buffer holds `[vs, vt]`.
        let buf = unsafe { std::slice::from_raw_parts(saved_vs_vt, 8) };
        [buf[0], buf[1], buf[2], buf[3]]
    };
    let op11 = upper & 0x7FF;
    match op11 {
        0x13C..=0x13F => {
            let shift = match op11 {
                0x13C => 0,
                0x13D => 4,
                0x13E => 12,
                _ => 15,
            };
            for (lane, &bits) in vs.iter().enumerate() {
                if lane_enabled(dest, lane) {
                    vu.write_vf_lane(ft, lane, vu_itof(bits, shift));
                }
            }
        }
        0x17C..=0x17F => {
            let shift = match op11 {
                0x17C => 0,
                0x17D => 4,
                0x17E => 12,
                _ => 15,
            };
            for (lane, &bits) in vs.iter().enumerate() {
                if lane_enabled(dest, lane) {
                    vu.write_vf_lane(ft, lane, vu_ftoi(bits, shift));
                }
            }
        }
        _ => {}
    }
}

/// Start an `FDIV` (`DIV`/`SQRT`/`RSQRT`) operation in the Lower pipeline, arming `fdiv_pending_*`
/// and `fdiv_cycles` (`7` or `13`) while keeping architectural `vu.q` unchanged until completion.
///
/// # Safety
/// `vu` must be valid & uniquely borrowed.
pub unsafe extern "C" fn vu_lower_fdiv(vu: *mut VuState, lower: u32) {
    // SAFETY: Exclusive borrow held by `VuJit`.
    let vu = unsafe { &mut *vu };
    let fsf = ((lower >> 21) & 0x3) as usize;
    let ftf = ((lower >> 23) & 0x3) as usize;
    let ft = ((lower >> 16) & 0x1F) as usize;
    let fs = ((lower >> 11) & 0x1F) as usize;
    let op11 = lower & 0x7FF;

    match op11 {
        0x3BC => {
            let a = vu.read_vf_lane(fs, fsf);
            let b = vu.read_vf_lane(ft, ftf);
            let res = ps2float::div(a, b);
            vu.pipeline.fdiv_pending_q = res.bits;
            vu.pipeline.fdiv_pending_i = res.flags.contains(Fcr31Flags::I);
            vu.pipeline.fdiv_pending_d = res.flags.contains(Fcr31Flags::D);
            vu.pipeline.fdiv_cycles = FDIV_LATENCY_DIV_SQRT;
        }
        0x3BD => {
            let b = vu.read_vf_lane(ft, ftf);
            let res = ps2float::sqrt(b);
            vu.pipeline.fdiv_pending_q = res.bits;
            vu.pipeline.fdiv_pending_i = res.flags.contains(Fcr31Flags::I);
            vu.pipeline.fdiv_pending_d = false;
            vu.pipeline.fdiv_cycles = FDIV_LATENCY_DIV_SQRT;
        }
        0x3BE => {
            let a = vu.read_vf_lane(fs, fsf);
            let b = vu.read_vf_lane(ft, ftf);
            let res = ps2float::rsqrt(a, b);
            let exp_s = (a >> 23) & 0xFF;
            let exp_t = (b >> 23) & 0xFF;
            let (i_flag, d_flag) = if exp_t == 0 && exp_s == 0 {
                (true, false)
            } else {
                (
                    res.flags.contains(Fcr31Flags::I),
                    res.flags.contains(Fcr31Flags::D),
                )
            };
            vu.pipeline.fdiv_pending_q = res.bits;
            vu.pipeline.fdiv_pending_i = i_flag;
            vu.pipeline.fdiv_pending_d = d_flag;
            vu.pipeline.fdiv_cycles = FDIV_LATENCY_RSQRT;
        }
        _ => {}
    }
}

/// Start a `VU1` `EFU` operation in the Lower pipeline, arming `efu_pending_p` and `efu_cycles`
/// while preserving architectural `vu.p` until completion.
///
/// # Safety
/// `vu` must be valid & uniquely borrowed.
pub unsafe extern "C" fn vu_lower_efu(vu: *mut VuState, lower: u32) {
    // SAFETY: Exclusive borrow held by `VuJit`.
    let vu = unsafe { &mut *vu };
    let pre_p = vu.p;
    if exec_efu_op(vu, lower) {
        let op11 = lower & 0x7FF;
        if let Some(lat) = efu_latency(op11) {
            vu.pipeline.efu_pending_p = vu.p;
            vu.pipeline.efu_cycles = lat;
            vu.p = pre_p;
        }
    }
}

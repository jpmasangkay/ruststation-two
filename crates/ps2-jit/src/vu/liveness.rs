//! Whole-CFG 2-Pass Backward Bitvector Flag Liveness Analysis (`MAC`, `Status`, `CLIP`) for
//! `VU0` and `VU1` Microprograms (`<= 2,048` LIWs).
//!
//! Soundness invariants (Guardrail #2 & Decision #2):
//! 1. **4-cycle pipeline kill safety**: Pass 1 computes `min_dist_fm[pc]` and `min_dist_fs_ns[pc]`
//!    (`0..=4 | INF`), the minimum LIW cycle distance along *any* CFG path to an `FM*` or non-sticky
//!    `FS*` consumer. An Upper FMAC at `pc` kills `LIVE_MAC` / `LIVE_STAT_NS` for its predecessors
//!    *only* when `min_succ_dist >= 3`, proving `pc`'s FMAC retires at `t + 4 <= t(reader)` even
//!    under arbitrary FMAC/FDIV/EFU stalls.
//! 2. **Sticky `Status[9:6]` monotonicity**: `LIVE_STAT_STICKY` is never killed by FMAC overwrites
//!    (every retiring FMAC ORs into sticky bits).
//! 3. **Separate `compute` vs `shift` plan (Guardrail #2)**: Intermediate LIWs (e.g., `OSDSYS`
//!    `VU1[0x045..0x047]` between `0x044 SUB` and `0x048 FMAND`) set `compute_mac = false` while
//!    keeping `shift_mac_queue = true` so in-flight `mac_queue` / `clip_queue` entries advance and
//!    retire on the exact hardware cycle!
//! 4. **Exit liveness (Decision #2)**: On `VU0` (or when `exact_vu1_exit_flags == true`), all 4
//!    bits are live-out at `E`-bit so EE `CFC2 $16/$17/$18` reads match bit-for-bit. On `VU1`
//!    (default), `E`-bit exit liveness is `0` when no `FS*`/`FM*`/`FC*` readers exist because EE
//!    cannot observe `VU1` flag registers directly, unlocking full dead-flag elision on `OSDSYS`
//!    and 3D vertex shaders.

use ps2_core::vu::VuUnit;

use crate::vu::cfg::VuCfg;

/// Hard upper bound on fixed-point dataflow iterations (TigerStyle).
const MAX_LIVENESS_ITERS: usize = 64;

/// Sentinel distance indicating no consumer is reachable.
const DIST_INF: u8 = 255;

/// Liveness bitmask flags.
pub const LIVE_MAC: u8 = 1 << 0;
pub const LIVE_STAT_NS: u8 = 1 << 1;
pub const LIVE_STAT_STICKY: u8 = 1 << 2;
pub const LIVE_CLIP: u8 = 1 << 3;
pub const LIVE_ALL: u8 = LIVE_MAC | LIVE_STAT_NS | LIVE_STAT_STICKY | LIVE_CLIP;

/// Per-LIW code-generation plan produced by [`analyze_vu_liveness`].
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct LiwFlagPlan {
    /// `true` if this LIW's Upper FMAC must compute its 16-bit `MAC` flag and push `Some(mac)`.
    pub compute_mac: bool,
    /// `true` if `mac_queue[0..3]` must advance & retire on this LIW (even when `!compute_mac`!).
    pub shift_mac_queue: bool,
    /// `true` if this LIW's Upper `CLIP` must compute 6 clip bits and shift `clip_latest`.
    pub compute_clip: bool,
    /// `true` if `clip_queue[0..3]` must advance & retire into `vu.clip_flag` on this LIW.
    pub shift_clip_queue: bool,
}

/// Complete liveness result for a compiled [`VuCfg`].
#[derive(Clone, Debug)]
pub struct VuLiveness {
    /// Per-PC action plan indexed by `pc` (`len == cfg.unit.max_liws()`).
    pub plans: Vec<LiwFlagPlan>,
    /// Number of reachable Upper FMAC ops whose `MAC`/`Status` flag computation was elided.
    pub fmac_flags_elided: u32,
    /// Number of reachable Upper FMAC ops whose `MAC`/`Status` flag computation was kept live.
    pub fmac_flags_kept: u32,
}

/// Classify which flag bits a Lower instruction reads (`GEN` mask).
#[inline(always)]
pub const fn lower_flag_reads(lower: u32, has_i_bit: bool) -> u8 {
    if has_i_bit || (lower & 0x8000_0000) != 0 {
        return 0;
    }
    let op7 = (lower >> 25) & 0x7F;
    let imm12 = ((lower & 0x7FF) | (((lower >> 21) & 0x1) << 11)) as u16;
    match op7 {
        // FCEQ / FCAND / FCOR / FCGET
        0x10 | 0x12 | 0x13 | 0x1C => LIVE_CLIP,
        // FSEQ (reads all 12 bits of Status)
        0x14 => LIVE_STAT_NS | LIVE_STAT_STICKY,
        // FSAND it, imm12
        0x16 => {
            let mut m = 0u8;
            if (imm12 & 0x000F) != 0 {
                m |= LIVE_STAT_NS;
            }
            if (imm12 & 0x03C0) != 0 {
                m |= LIVE_STAT_STICKY;
            }
            m
        }
        // FSOR it, imm12
        0x17 => {
            let mut m = 0u8;
            if (!imm12 & 0x000F) != 0 {
                m |= LIVE_STAT_NS;
            }
            if (!imm12 & 0x03C0) != 0 {
                m |= LIVE_STAT_STICKY;
            }
            m
        }
        // FMEQ / FMAND / FMOR
        0x18 | 0x1A | 0x1B => LIVE_MAC,
        _ => 0,
    }
}

/// Run the sound 2-pass backward whole-CFG flag liveness analysis on `cfg`.
pub fn analyze_vu_liveness(cfg: &VuCfg, exact_vu1_exit_flags: bool) -> VuLiveness {
    let n = cfg.unit.max_liws();
    let exit_live: u8 = match cfg.unit {
        VuUnit::Vu0 => LIVE_ALL,
        VuUnit::Vu1 if exact_vu1_exit_flags => LIVE_ALL,
        VuUnit::Vu1 => 0,
    };

    // Precompute per-PC GEN masks and union of all flag readers across the reachable CFG
    // (used conservatively at `JR`/`JALR` indirect jump delay slots).
    let mut gen = vec![0u8; n];
    let mut program_read_mask = 0u8;
    for &pc in &cfg.reachable_pcs {
        let idx = usize::from(pc);
        let liw = &cfg.liws[idx];
        let g = lower_flag_reads(liw.lower, liw.has_i_bit);
        gen[idx] = g;
        program_read_mask |= g;
    }

    // Pass 1: Minimum cycle distance (`0..=4 | DIST_INF`) to nearest `FM*` and non-sticky `FS*` reader.
    let mut min_dist_fm = vec![DIST_INF; n];
    let mut min_dist_fs_ns = vec![DIST_INF; n];

    for _ in 0..MAX_LIVENESS_ITERS {
        let mut changed = false;
        for &pc in cfg.reachable_pcs.iter().rev() {
            let idx = usize::from(pc);
            let liw = &cfg.liws[idx];

            let mut succ_fm = DIST_INF;
            let mut succ_fs = DIST_INF;
            for &succ_pc in &liw.succs[..usize::from(liw.succ_count)] {
                let s_idx = usize::from(succ_pc);
                succ_fm = succ_fm.min(min_dist_fm[s_idx]);
                succ_fs = succ_fs.min(min_dist_fs_ns[s_idx]);
            }
            if liw.is_e_delay_slot {
                if (exit_live & LIVE_MAC) != 0 {
                    succ_fm = 0;
                }
                if (exit_live & LIVE_STAT_NS) != 0 {
                    succ_fs = 0;
                }
            }
            if liw.is_indirect_delay_slot {
                if ((program_read_mask | exit_live) & LIVE_MAC) != 0 {
                    succ_fm = 0;
                }
                if ((program_read_mask | exit_live) & LIVE_STAT_NS) != 0 {
                    succ_fs = 0;
                }
            }

            let new_fm = if (gen[idx] & LIVE_MAC) != 0 {
                0
            } else if succ_fm == DIST_INF {
                DIST_INF
            } else {
                succ_fm.saturating_add(1).min(4)
            };
            let new_fs = if (gen[idx] & LIVE_STAT_NS) != 0 {
                0
            } else if succ_fs == DIST_INF {
                DIST_INF
            } else {
                succ_fs.saturating_add(1).min(4)
            };

            if new_fm != min_dist_fm[idx] {
                min_dist_fm[idx] = new_fm;
                changed = true;
            }
            if new_fs != min_dist_fs_ns[idx] {
                min_dist_fs_ns[idx] = new_fs;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }

    // Pass 2: 4-bit backward liveness (`live_in`, `live_out`) with sound 4-cycle pipeline kills.
    let mut live_in = vec![0u8; n];
    let mut live_out = vec![0u8; n];

    for _ in 0..MAX_LIVENESS_ITERS {
        let mut changed = false;
        for &pc in cfg.reachable_pcs.iter().rev() {
            let idx = usize::from(pc);
            let liw = &cfg.liws[idx];

            let mut out_mask = 0u8;
            let mut succ_min_fm = DIST_INF;
            let mut succ_min_fs = DIST_INF;
            for &succ_pc in &liw.succs[..usize::from(liw.succ_count)] {
                let s_idx = usize::from(succ_pc);
                out_mask |= live_in[s_idx];
                succ_min_fm = succ_min_fm.min(min_dist_fm[s_idx]);
                succ_min_fs = succ_min_fs.min(min_dist_fs_ns[s_idx]);
            }
            if liw.is_e_delay_slot {
                out_mask |= exit_live;
                if (exit_live & LIVE_MAC) != 0 {
                    succ_min_fm = 0;
                }
                if (exit_live & LIVE_STAT_NS) != 0 {
                    succ_min_fs = 0;
                }
            }
            if liw.is_indirect_delay_slot {
                out_mask |= program_read_mask | exit_live;
                if ((program_read_mask | exit_live) & LIVE_MAC) != 0 {
                    succ_min_fm = 0;
                }
                if ((program_read_mask | exit_live) & LIVE_STAT_NS) != 0 {
                    succ_min_fs = 0;
                }
            }

            let mut kill = 0u8;
            if liw.upper_writes_mac {
                // Sound 4-cycle kill theorem: if every reachable `FM*` after `pc` is at least 3
                // cycles away from `succ(pc)` (`>= 4` cycles after `pc`), `pc`'s FMAC retires at or
                // before the reader on every path, overwriting any earlier FMAC's `MAC`/`Status[3:0]`.
                if succ_min_fm >= 3 && succ_min_fm != DIST_INF {
                    kill |= LIVE_MAC;
                }
                if succ_min_fs >= 3 && succ_min_fs != DIST_INF {
                    kill |= LIVE_STAT_NS;
                }
                // `LIVE_STAT_STICKY` is NEVER killed by FMAC overwrites.
            }
            if liw.lower_is_fcset && !liw.upper_is_clip {
                kill |= LIVE_CLIP;
            }

            let new_in = gen[idx] | (out_mask & !kill);
            if out_mask != live_out[idx] || new_in != live_in[idx] {
                live_out[idx] = out_mask;
                live_in[idx] = new_in;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }

    // Build per-LIW compute vs shift plan (Guardrail #2).
    let mut plans = vec![LiwFlagPlan::default(); n];
    let mut fmac_flags_elided = 0u32;
    let mut fmac_flags_kept = 0u32;

    for &pc in &cfg.reachable_pcs {
        let idx = usize::from(pc);
        let liw = &cfg.liws[idx];
        let out = live_out[idx];

        let mac_stat_live_after = (out & (LIVE_MAC | LIVE_STAT_NS | LIVE_STAT_STICKY)) != 0;
        let clip_live_after = (out & LIVE_CLIP) != 0;

        let compute_mac = liw.upper_writes_mac && mac_stat_live_after;
        let compute_clip = liw.upper_is_clip && clip_live_after;

        if liw.upper_writes_mac {
            if compute_mac {
                fmac_flags_kept += 1;
            } else {
                fmac_flags_elided += 1;
            }
        }

        plans[idx] = LiwFlagPlan {
            compute_mac,
            shift_mac_queue: mac_stat_live_after,
            compute_clip,
            shift_clip_queue: clip_live_after,
        };
    }

    VuLiveness {
        plans,
        fmac_flags_elided,
        fmac_flags_kept,
    }
}

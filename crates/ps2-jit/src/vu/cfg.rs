//! Bounded Whole-Microprogram Control-Flow Graph (CFG) Discovery for `VU0` (`<= 512` LIWs) and
//! `VU1` (`<= 2,048` LIWs).
//!
//! Primary source references (`FETCHED`, clean-room):
//! - `ps2tek` (`local/ps2tek/index.html` `#vuinstructionformat` L2819–2843, `#vupipelining` L2847–2930).
//! - `ps2autotests` (`tests/vu/lower/branch.cpp`, `tests/vu/upper/clip.cpp`, `tests/vu/games/triace.cpp`).

use ps2_core::vu::micro::{UPPER_BIT_E, UPPER_BIT_I, UPPER_BIT_M};
use ps2_core::vu::pipeline::{
    efu_latency, lower_vf_reads, upper_fmac_vf_write, upper_vf_reads, FDIV_LATENCY_DIV_SQRT,
    FDIV_LATENCY_RSQRT,
};
use ps2_core::vu::VuUnit;

/// Maximum LIW slots across `VU0` (`512`) and `VU1` (`2,048`) (TigerStyle static upper bound).
pub const MAX_VU_LIWS: usize = 2048;

/// Decoded 64-bit VU LIW bundle and static classification metadata.
#[derive(Copy, Clone, Debug, Default)]
pub struct VuLiwInfo {
    pub pc: u16,
    pub lower: u32,
    pub upper: u32,
    pub has_i_bit: bool,
    pub has_e_bit: bool,
    pub has_m_bit: bool,
    pub upper_writes_mac: bool,
    pub upper_is_clip: bool,
    pub upper_fmac_write: (u8, u8),
    pub lower_vf_write: Option<u8>,
    pub lower_is_branch: bool,
    pub lower_is_indirect_jump: bool,
    pub lower_is_xgkick: bool,
    pub lower_is_fcset: bool,
    pub lower_is_fsset: bool,
    pub fdiv_latency: u8,
    pub efu_latency: u8,
    pub is_waitq: bool,
    pub is_waitp: bool,
    pub reads_any_vf: bool,
    /// `true` if this LIW is a branch/E-bit inside another branch/E-bit delay slot (rare exotic case).
    pub is_exotic: bool,
    /// `true` if this LIW executes as the delay slot of an `E`-bit LIW (program halts after it).
    pub is_e_delay_slot: bool,
    /// `true` if this LIW executes as the delay slot of a `JR`/`JALR` indirect jump.
    pub is_indirect_delay_slot: bool,
    /// `true` if this PC is reached as a standalone normal PC (gets its own native entry point).
    pub is_normal_entry: bool,
    /// Static successor PCs for CFG traversal and backward liveness (0..=3 entries).
    pub succs: [u16; 3],
    pub succ_count: u8,
}

/// Discovered whole-microprogram CFG rooted at `start_tpc`.
#[derive(Clone, Debug)]
pub struct VuCfg {
    pub unit: VuUnit,
    pub start_tpc: u16,
    pub tpc_mask: u16,
    /// Sorted list of all reachable LIW PCs (`<= 512` on `VU0`, `<= 2,048` on `VU1`).
    pub reachable_pcs: Vec<u16>,
    /// Reachability bitmap indexed by `pc` (`len == unit.max_liws()`).
    pub reachable: Vec<bool>,
    /// Per-PC decoded metadata indexed by `pc` (`len == unit.max_liws()`).
    pub liws: Vec<VuLiwInfo>,
    /// `true` if any reachable LIW executes `JR` or `JALR`.
    pub has_indirect_jump: bool,
    /// `true` if any reachable LIW starts an `FDIV` (`DIV`/`SQRT`/`RSQRT`) or executes `WAITQ`.
    pub has_fdiv: bool,
    /// `true` if any reachable LIW starts a `VU1` `EFU` op or executes `WAITP`.
    pub has_efu: bool,
    /// `true` if any reachable Upper FMAC writes a non-zero `VF` register.
    pub has_any_fmac_vf_write: bool,
    /// 64-bit FNV-1a content hash over all reachable `(pc, lower, upper)` tuples.
    pub content_hash: u64,
}

/// Return `true` if `upper` is an FMAC arithmetic instruction that updates `MAC`/`Status` flags
/// (verified 1:1 against `ps2_core::vu::micro::exec_upper_op_with_sources`).
#[inline(always)]
pub const fn upper_writes_mac(upper: u32) -> bool {
    let funct6 = upper & 0x3F;
    match funct6 {
        0x00..=0x0F => true,  // ADDbc, SUBbc, MADDbc, MSUBbc
        0x10..=0x17 => false, // MAXbc, MINIbc
        0x18..=0x1C => true,  // MULbc, MULq
        0x1D => false,        // MAXi
        0x1E => true,         // MULi
        0x1F => false,        // MINIi
        0x20..=0x2A => true,  // ADDq..MUL
        0x2B => false,        // MAX
        0x2C..=0x2E => true,  // SUB, MSUB, OPMSUB
        0x2F => false,        // MINI
        0x3C..=0x3F => {
            let op11 = upper & 0x7FF;
            matches!(
                op11,
                0x03C..=0x03F // ADDAbc
                    | 0x07C..=0x07F // SUBAbc
                    | 0x0BC..=0x0BF // MADDAbc
                    | 0x0FC..=0x0FF // MSUBAbc
                    | 0x1BC..=0x1BF // MULAbc
                    | 0x1FC // MULAq
                    | 0x1FE // MULAi
                    | 0x23C..=0x23F // ADDAq/MADDAq/ADDAi/MADDAi
                    | 0x27C..=0x27F // SUBAq/MSUBAq/SUBAi/MSUBAi
                    | 0x2BC..=0x2BE // ADDA/MADDA/MULA
                    | 0x2FC..=0x2FE // SUBA/MSUBA/OPMULA
            )
        }
        _ => false,
    }
}

/// Return `true` if `upper` is `CLIP` (`0x1FF`).
#[inline(always)]
pub const fn upper_is_clip(upper: u32) -> bool {
    let funct6 = upper & 0x3F;
    funct6 >= 0x3C && (upper & 0x7FF) == 0x1FF
}

/// Return `Some(ft)` if a Lower instruction (with `!has_i_bit`) writes a non-zero `VF` register
/// (`LQ`/`LQI`/`LQD`/`MOVE`/`MR32`/`MFIR`/`RNEXT`/`RGET`/`MFP`).
#[inline(always)]
pub const fn lower_vf_write_reg(lower: u32, has_i_bit: bool) -> Option<u8> {
    if has_i_bit {
        return None;
    }
    let ft = ((lower >> 16) & 0x1F) as u8;
    if ft == 0 {
        return None;
    }
    if (lower & 0x8000_0000) == 0 {
        let op7 = (lower >> 25) & 0x7F;
        if op7 == 0x00 {
            return Some(ft);
        }
        return None;
    }
    let funct = lower & 0x3F;
    if funct >= 0x3C {
        let op11 = lower & 0x7FF;
        if matches!(
            op11,
            0x33C | 0x33D | 0x37C | 0x37E | 0x3FD | 0x43C | 0x43D | 0x67C
        ) {
            return Some(ft);
        }
    }
    None
}

/// Sign-extend 11-bit branch immediate to `i16` as `u16`.
#[inline(always)]
pub const fn simm11_u16(lower: u32) -> u16 {
    let raw = (lower & 0x7FF) as i16;
    ((raw << 5) >> 5) as u16
}

/// Classify a Lower instruction's control-flow behavior when `!has_i_bit`.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum VuBranchTarget {
    None,
    Unconditional(u16),
    Conditional(u16),
    Indirect,
}

#[inline(always)]
pub const fn classify_lower_branch(
    lower: u32,
    has_i_bit: bool,
    delay_slot_tpc: u16,
    tpc_mask: u16,
) -> VuBranchTarget {
    if has_i_bit || (lower & 0x8000_0000) != 0 {
        return VuBranchTarget::None;
    }
    let op7 = (lower >> 25) & 0x7F;
    match op7 {
        0x20 | 0x21 => {
            VuBranchTarget::Unconditional(delay_slot_tpc.wrapping_add(simm11_u16(lower)) & tpc_mask)
        }
        0x24 | 0x25 => VuBranchTarget::Indirect,
        0x28 | 0x29 | 0x2C..=0x2F => {
            VuBranchTarget::Conditional(delay_slot_tpc.wrapping_add(simm11_u16(lower)) & tpc_mask)
        }
        _ => VuBranchTarget::None,
    }
}

#[inline(always)]
fn fetch_liw(code_mem: &[u8], pc: u16, tpc_mask: u16) -> (u32, u32) {
    let pc_idx = usize::from(pc & tpc_mask);
    let byte_off = (pc_idx * 8) & code_mem.len().saturating_sub(8);
    let lower = u32::from_le_bytes([
        code_mem[byte_off],
        code_mem[byte_off + 1],
        code_mem[byte_off + 2],
        code_mem[byte_off + 3],
    ]);
    let upper = u32::from_le_bytes([
        code_mem[byte_off + 4],
        code_mem[byte_off + 5],
        code_mem[byte_off + 6],
        code_mem[byte_off + 7],
    ]);
    (lower, upper)
}

/// Compute a 64-bit FNV-1a content hash over the exact reachable LIW PCs in `code_mem`.
#[inline]
pub fn hash_vu_reachable_pcs(code_mem: &[u8], tpc_mask: u16, reachable_pcs: &[u16]) -> u64 {
    let mut h: u64 = 0xCBF2_9CE4_8422_2325;
    for &pc in reachable_pcs {
        let (lower, upper) = fetch_liw(code_mem, pc, tpc_mask);
        let word = u64::from(lower) | (u64::from(upper) << 32);
        h ^= u64::from(pc);
        h = h.wrapping_mul(0x0000_0100_0000_01B3);
        h ^= word;
        h = h.wrapping_mul(0x0000_0100_0000_01B3);
    }
    h
}

fn push_succ(info: &mut VuLiwInfo, target: u16) {
    let cnt = usize::from(info.succ_count);
    if info.succs[..cnt].contains(&target) {
        return;
    }
    if cnt < 3 {
        info.succs[cnt] = target;
        info.succ_count = (cnt + 1) as u8;
    }
}

fn decode_liw_metadata(
    code_mem: &[u8],
    pc: u16,
    tpc_mask: u16,
    is_vu1: bool,
    existing: &VuLiwInfo,
) -> (VuLiwInfo, VuBranchTarget) {
    let (lower, upper) = fetch_liw(code_mem, pc, tpc_mask);
    let has_i_bit = (upper & UPPER_BIT_I) != 0;
    let has_e_bit = (upper & UPPER_BIT_E) != 0;
    let has_m_bit = !is_vu1 && (upper & UPPER_BIT_M) != 0;
    let delay_pc = pc.wrapping_add(1) & tpc_mask;
    let branch = classify_lower_branch(lower, has_i_bit, delay_pc, tpc_mask);

    let u_mac = upper_writes_mac(upper);
    let u_clip = upper_is_clip(upper);
    let u_fmac_wr = upper_fmac_vf_write(upper);
    let l_vf_wr = lower_vf_write_reg(lower, has_i_bit);
    let u_r = upper_vf_reads(upper);
    let l_r = lower_vf_reads(lower, has_i_bit);
    let reads_any_vf = u_r.iter().chain(l_r.iter()).any(|&(r, m)| r != 0 && m != 0);

    let lower_is_type1 = !has_i_bit && (lower & 0x8000_0000) != 0;
    let op11 = lower & 0x7FF;
    let lower_op7 = (lower >> 25) & 0x7F;
    let lower_is_fcset = !has_i_bit && !lower_is_type1 && lower_op7 == 0x11;
    let lower_is_fsset = !has_i_bit && !lower_is_type1 && lower_op7 == 0x15;
    let lower_is_xgkick = is_vu1 && lower_is_type1 && (lower & 0x3F) >= 0x3C && op11 == 0x6FC;
    let is_waitq = lower_is_type1 && (lower & 0x3F) >= 0x3C && op11 == 0x3BF;
    let is_waitp = is_vu1 && lower_is_type1 && (lower & 0x3F) >= 0x3C && op11 == 0x7BF;
    let fdiv_lat = if lower_is_type1 && (lower & 0x3F) >= 0x3C {
        match op11 {
            0x3BC | 0x3BD => FDIV_LATENCY_DIV_SQRT,
            0x3BE => FDIV_LATENCY_RSQRT,
            _ => 0,
        }
    } else {
        0
    };
    let efu_lat = if is_vu1 && lower_is_type1 && (lower & 0x3F) >= 0x3C {
        efu_latency(op11).unwrap_or(0)
    } else {
        0
    };

    let lower_is_branch = branch != VuBranchTarget::None;
    let lower_is_indirect_jump = branch == VuBranchTarget::Indirect;

    let info = VuLiwInfo {
        pc,
        lower,
        upper,
        has_i_bit,
        has_e_bit,
        has_m_bit,
        upper_writes_mac: u_mac,
        upper_is_clip: u_clip,
        upper_fmac_write: u_fmac_wr,
        lower_vf_write: l_vf_wr,
        lower_is_branch,
        lower_is_indirect_jump,
        lower_is_xgkick,
        lower_is_fcset,
        lower_is_fsset,
        fdiv_latency: fdiv_lat,
        efu_latency: efu_lat,
        is_waitq,
        is_waitp,
        reads_any_vf,
        is_exotic: existing.is_exotic || (has_e_bit && lower_is_branch),
        is_e_delay_slot: existing.is_e_delay_slot,
        is_indirect_delay_slot: existing.is_indirect_delay_slot,
        is_normal_entry: existing.is_normal_entry,
        succs: existing.succs,
        succ_count: existing.succ_count,
    };
    (info, branch)
}

/// Discover the complete statically reachable CFG of a `VU0`/`VU1` microprogram starting at `start_tpc`.
///
/// Strictly separates normal-entry reachability from terminator delay slots so `E`-bit and
/// unconditional `B`/`BAL`/`JR`/`JALR` delay slots never bleed into unreachable micro memory.
pub fn build_vu_cfg(unit: VuUnit, code_mem: &[u8], start_tpc: u16) -> VuCfg {
    let max_liws = unit.max_liws();
    let tpc_mask = unit.tpc_mask();
    let is_vu1 = matches!(unit, VuUnit::Vu1);
    let start = start_tpc & tpc_mask;

    let mut reachable = vec![false; max_liws];
    let mut normal_visited = vec![false; max_liws];
    let mut decoded = vec![false; max_liws];
    let mut liws = vec![VuLiwInfo::default(); max_liws];
    let mut worklist = Vec::with_capacity(64);

    let mut has_indirect_jump = false;
    let mut has_fdiv = false;
    let mut has_efu = false;
    let mut has_any_fmac_vf_write = false;

    let mut record_meta = |info: &VuLiwInfo| {
        if info.upper_fmac_write.0 != 0 && info.upper_fmac_write.1 != 0 {
            has_any_fmac_vf_write = true;
        }
        if info.fdiv_latency > 0 || info.is_waitq {
            has_fdiv = true;
        }
        if info.efu_latency > 0 || info.is_waitp {
            has_efu = true;
        }
        if info.lower_is_indirect_jump {
            has_indirect_jump = true;
        }
    };

    let enqueue_normal =
        |pc: u16, reachable: &mut [bool], normal_visited: &mut [bool], worklist: &mut Vec<u16>| {
            let idx = usize::from(pc & tpc_mask);
            reachable[idx] = true;
            if !normal_visited[idx] {
                normal_visited[idx] = true;
                worklist.push(pc & tpc_mask);
            }
        };

    enqueue_normal(start, &mut reachable, &mut normal_visited, &mut worklist);

    let mut cursor = 0usize;
    while cursor < worklist.len() {
        let pc = worklist[cursor];
        cursor += 1;
        let idx = usize::from(pc);
        let (mut info, branch) = decode_liw_metadata(code_mem, pc, tpc_mask, is_vu1, &liws[idx]);
        info.is_normal_entry = true;
        decoded[idx] = true;
        record_meta(&info);

        let delay_pc = pc.wrapping_add(1) & tpc_mask;
        let d_idx = usize::from(delay_pc);

        if info.has_e_bit || branch != VuBranchTarget::None {
            // Decode delay slot metadata without automatically giving it a sequential fallthrough!
            reachable[d_idx] = true;
            push_succ(&mut info, delay_pc);
            let (mut d_info, d_branch) =
                decode_liw_metadata(code_mem, delay_pc, tpc_mask, is_vu1, &liws[d_idx]);
            decoded[d_idx] = true;
            record_meta(&d_info);

            if d_info.has_e_bit || d_branch != VuBranchTarget::None {
                info.is_exotic = true;
                d_info.is_exotic = true;
            }
            if info.has_e_bit {
                d_info.is_e_delay_slot = true;
            }

            match branch {
                VuBranchTarget::None => {
                    // Pure `E`-bit: halts after `delay_pc` (no successor past `delay_pc`).
                }
                VuBranchTarget::Unconditional(target) => {
                    push_succ(&mut d_info, target);
                    enqueue_normal(target, &mut reachable, &mut normal_visited, &mut worklist);
                }
                VuBranchTarget::Conditional(target) => {
                    let fallthrough = pc.wrapping_add(2) & tpc_mask;
                    push_succ(&mut d_info, target);
                    push_succ(&mut d_info, fallthrough);
                    enqueue_normal(target, &mut reachable, &mut normal_visited, &mut worklist);
                    enqueue_normal(
                        fallthrough,
                        &mut reachable,
                        &mut normal_visited,
                        &mut worklist,
                    );
                }
                VuBranchTarget::Indirect => {
                    d_info.is_indirect_delay_slot = true;
                }
            }

            liws[d_idx] = d_info;
        } else {
            // Normal sequential LIW: falls through to `pc + 1`.
            push_succ(&mut info, delay_pc);
            enqueue_normal(delay_pc, &mut reachable, &mut normal_visited, &mut worklist);
        }

        liws[idx] = info;
    }

    let mut reachable_pcs = Vec::with_capacity(worklist.len() + 8);
    for (idx, &is_reach) in reachable.iter().enumerate() {
        if is_reach {
            debug_assert!(decoded[idx]);
            reachable_pcs.push(idx as u16);
        }
    }
    let content_hash = hash_vu_reachable_pcs(code_mem, tpc_mask, &reachable_pcs);

    VuCfg {
        unit,
        start_tpc: start,
        tpc_mask,
        reachable_pcs,
        reachable,
        liws,
        has_indirect_jump,
        has_fdiv,
        has_efu,
        has_any_fmac_vf_write,
        content_hash,
    }
}

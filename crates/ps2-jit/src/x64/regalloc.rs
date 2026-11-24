//! Single-Pass Basic-Block 64-Bit GPR Register Allocator for x86-64 (`ps2-jit`).
//!
//! Allocates up to 6 hot non-`$zero` EE GPRs into the uniform host register pool
//! `[rsi, rdi, r8, r9, r10, r11]` (available on both Windows x64 and System V AMD64 because
//! `JitTrampoline` preserves `rsi`/`rdi` on Windows).
//!
//! Invariants:
//! - Allocated host registers cache **only bits `0..=63`** (`GPR[g].lo_u64`). Dirty flushes emit
//!   `mov QWORD [rbp + gpr_off(g)], Rq(h)`, strictly preserving `GPR[g][64..127]`.
//! - Before any 128-bit read (`SQ`, 128-bit MMI source), [`GprRegAlloc::flush_gpr`] writes back
//!   dirty lower 64 bits so memory holds the full coherent 128-bit register.
//! - After any 128-bit write (`LQ`, 128-bit MMI destination), [`GprRegAlloc::invalidate_gpr`]
//!   drops any cached scalar copy so subsequent scalar reads observe the new lower 64 bits.
//! - Every [`ColdStub`] snapshots dirty/live slots so the fast path emits zero flushes, while the
//!   cold stub flushes dirty slots before calling helpers and reloads live slots before resuming.

use dynasmrt::x64::X64Relocation;
use dynasmrt::{dynasm, DynasmApi, VecAssembler};

use crate::decoder::BlockAnalysis;

use super::emit::gpr_off;

/// Strongly-typed x86-64 GPR register encoding (`0..=15`) for `dynasm!` `Rq(...)`/`Rd(...)`.
#[repr(transparent)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct HostGpr(pub u8);

impl From<HostGpr> for u8 {
    #[inline(always)]
    fn from(reg: HostGpr) -> u8 {
        reg.0
    }
}

/// Strongly-typed x86-64 XMM register encoding (`0..=5` volatile pool) for `dynasm!` `Rx(...)`.
#[repr(transparent)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct HostXmm(pub u8);

impl From<HostXmm> for u8 {
    #[inline(always)]
    fn from(reg: HostXmm) -> u8 {
        reg.0
    }
}

/// Fixed 6-register host GPR allocation pool: `rsi(6), rdi(7), r8(8), r9(9), r10(10), r11(11)`.
pub const ALLOC_HOST_GPRS: [HostGpr; 6] = [
    HostGpr(6),
    HostGpr(7),
    HostGpr(8),
    HostGpr(9),
    HostGpr(10),
    HostGpr(11),
];

/// Capacity of [`ALLOC_HOST_GPRS`].
pub const ALLOC_POOL_LEN: usize = ALLOC_HOST_GPRS.len();

/// One allocated basic-block slot mapping a guest EE GPR (`1..=31`) to a fixed host GPR.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
struct AllocSlot {
    /// Guest GPR index (`0` = unused slot).
    guest: u8,
    /// Host x86-64 register encoding from [`ALLOC_HOST_GPRS`].
    host: HostGpr,
    /// `true` once the host register holds a valid copy of `GPR[guest].lo_u64`.
    loaded: bool,
    /// `true` when the host register is ahead of `[rbp + gpr_off(guest)]`.
    dirty: bool,
}

impl AllocSlot {
    const EMPTY: Self = Self {
        guest: 0,
        host: HostGpr(0),
        loaded: false,
        dirty: false,
    };
}

/// Compact snapshot of active `(guest_gpr, host_reg)` pairs captured for a cold stub.
#[derive(Copy, Clone, Debug, Default)]
pub struct RegAllocSnapshot {
    entries: [(u8, HostGpr); ALLOC_POOL_LEN],
    len: u8,
}

impl RegAllocSnapshot {
    /// Emit `mov QWORD [rbp + gpr_off(guest)], Rq(host)` for every entry in this snapshot.
    pub fn emit_flush(&self, ops: &mut VecAssembler<X64Relocation>) {
        for &(guest, host) in &self.entries[..usize::from(self.len)] {
            let off = gpr_off(usize::from(guest));
            dynasm!(ops ; .arch x64 ; mov QWORD [rbp + off], Rq(host));
        }
    }

    /// Emit `mov Rq(host), QWORD [rbp + gpr_off(guest)]` for every entry in this snapshot.
    pub fn emit_reload(&self, ops: &mut VecAssembler<X64Relocation>) {
        for &(guest, host) in &self.entries[..usize::from(self.len)] {
            let off = gpr_off(usize::from(guest));
            dynasm!(ops ; .arch x64 ; mov Rq(host), QWORD [rbp + off]);
        }
    }
}

/// Basic-block GPR allocator state tracked during x86-64 block emission.
pub struct GprRegAlloc {
    slots: [AllocSlot; ALLOC_POOL_LEN],
    /// Maps guest GPR (`0..32`) -> slot index (`0..ALLOC_POOL_LEN`), or `u8::MAX` if unallocated.
    guest_to_slot: [u8; 32],
}

impl GprRegAlloc {
    /// Select up to 6 hottest non-`$zero` scalar EE GPRs from a single-pass [`BlockAnalysis`].
    ///
    /// Only registers referenced at least twice in scalar ops are assigned (single-use registers
    /// avoid an extra register-move / spill pair). Registers heavily touched as 128-bit vectors
    /// receive a small penalty so pure scalar loop counters/pointers take priority.
    #[must_use]
    pub fn from_analysis(analysis: &BlockAnalysis) -> Self {
        let mut candidates: [(u16, u8); 31] = [(0, 0); 31];
        let mut count = 0usize;
        // Only allocate genuinely hot registers (>= 3 scalar uses; >= 4 if also used as 128-bit).
        // A 2-use register still requires 1 memory load + 1 memory flush at block exit while adding
        // cold-stub snapshot bloat, so skipping 2-use GPRs cuts emitted code size and improves speed.
        for g in 1..32usize {
            let raw_uses = analysis.scalar_uses[g];
            if raw_uses < 3 {
                continue;
            }
            let is_vec128 = (analysis.vec128_mask & (1u32 << g)) != 0;
            if is_vec128 && raw_uses < 4 {
                continue;
            }
            let score = if is_vec128 { raw_uses - 1 } else { raw_uses };
            candidates[count] = (score, g as u8);
            count += 1;
        }

        // Deterministic selection sort (at most 31 entries, highest score first, lower GPR tie-break).
        for i in 0..count {
            let mut best = i;
            for j in (i + 1)..count {
                let (s_j, g_j) = candidates[j];
                let (s_b, g_b) = candidates[best];
                if s_j > s_b || (s_j == s_b && g_j < g_b) {
                    best = j;
                }
            }
            candidates.swap(i, best);
        }

        let mut slots = [AllocSlot::EMPTY; ALLOC_POOL_LEN];
        let mut guest_to_slot = [u8::MAX; 32];
        let take = count.min(ALLOC_POOL_LEN);
        for i in 0..take {
            let guest = candidates[i].1;
            slots[i] = AllocSlot {
                guest,
                host: ALLOC_HOST_GPRS[i],
                loaded: false,
                dirty: false,
            };
            guest_to_slot[usize::from(guest)] = i as u8;
        }

        Self {
            slots,
            guest_to_slot,
        }
    }

    /// Return the allocated host x86-64 register encoding for `guest` if assigned.
    #[inline(always)]
    pub fn assigned_host(&self, guest: usize) -> Option<HostGpr> {
        let idx = *self.guest_to_slot.get(guest)?;
        if idx == u8::MAX {
            None
        } else {
            Some(self.slots[usize::from(idx)].host)
        }
    }

    /// Ensure `guest`'s allocated host register is loaded from `[rbp + gpr_off(guest)]` and return
    /// its host encoding. Returns `None` if `guest` is `$zero` or not allocated.
    #[inline]
    pub fn ensure_read(
        &mut self,
        ops: &mut VecAssembler<X64Relocation>,
        guest: usize,
    ) -> Option<HostGpr> {
        if guest == 0 || guest >= 32 {
            return None;
        }
        let idx = self.guest_to_slot[guest];
        if idx == u8::MAX {
            return None;
        }
        let slot = &mut self.slots[usize::from(idx)];
        if !slot.loaded {
            let off = gpr_off(guest);
            let h = slot.host;
            dynasm!(ops ; .arch x64 ; mov Rq(h), QWORD [rbp + off]);
            slot.loaded = true;
            slot.dirty = false;
        }
        Some(slot.host)
    }

    /// Prepare `guest`'s allocated host register for a full 64-bit overwrite (marking it `loaded`
    /// and `dirty` without loading the old value from memory). Returns `None` if unallocated.
    #[inline]
    pub fn prepare_write(&mut self, guest: usize) -> Option<HostGpr> {
        if guest == 0 || guest >= 32 {
            return None;
        }
        let idx = self.guest_to_slot[guest];
        if idx == u8::MAX {
            return None;
        }
        let slot = &mut self.slots[usize::from(idx)];
        slot.loaded = true;
        slot.dirty = true;
        Some(slot.host)
    }

    /// Flush `guest` to `[rbp + gpr_off(guest)]` if currently `dirty` (keeping it `loaded` and
    /// `clean`). Used before 128-bit reads (`SQ`, MMI sources) so memory holds all 128 bits.
    #[inline]
    pub fn flush_gpr(&mut self, ops: &mut VecAssembler<X64Relocation>, guest: usize) {
        if guest == 0 || guest >= 32 {
            return;
        }
        let idx = self.guest_to_slot[guest];
        if idx == u8::MAX {
            return;
        }
        let slot = &mut self.slots[usize::from(idx)];
        if slot.loaded && slot.dirty {
            let off = gpr_off(guest);
            let h = slot.host;
            dynasm!(ops ; .arch x64 ; mov QWORD [rbp + off], Rq(h));
            slot.dirty = false;
        }
    }

    /// Drop any cached scalar host register for `guest` after a 128-bit memory write (`LQ`, MMI
    /// destination) overwrote `[rbp + gpr_off(guest)]` directly.
    #[inline]
    pub fn invalidate_gpr(&mut self, guest: usize) {
        if guest == 0 || guest >= 32 {
            return;
        }
        let idx = self.guest_to_slot[guest];
        if idx == u8::MAX {
            return;
        }
        let slot = &mut self.slots[usize::from(idx)];
        slot.loaded = false;
        slot.dirty = false;
    }

    /// Flush all currently `dirty` allocated GPRs to `[rbp + gpr_off(g)]` (marking them `clean`,
    /// keeping them `loaded`). Used before `BranchLikely` conditional nullification jumps and
    /// normal block exits.
    pub fn flush_all_dirty(&mut self, ops: &mut VecAssembler<X64Relocation>) {
        for slot in &mut self.slots {
            if slot.guest != 0 && slot.loaded && slot.dirty {
                let off = gpr_off(usize::from(slot.guest));
                let h = slot.host;
                dynasm!(ops ; .arch x64 ; mov QWORD [rbp + off], Rq(h));
                slot.dirty = false;
            }
        }
    }

    /// Flush all dirty allocated GPRs AND invalidate all loaded host slots before an inline
    /// `extern "C"` call that clobbers volatile registers (`r8..r11`, plus `rsi`/`rdi` on SysV)
    /// or mutates `EeCpuState::gpr` in memory.
    pub fn flush_and_invalidate_all(&mut self, ops: &mut VecAssembler<X64Relocation>) {
        for slot in &mut self.slots {
            if slot.guest != 0 && slot.loaded {
                if slot.dirty {
                    let off = gpr_off(usize::from(slot.guest));
                    let h = slot.host;
                    dynasm!(ops ; .arch x64 ; mov QWORD [rbp + off], Rq(h));
                }
                slot.loaded = false;
                slot.dirty = false;
            }
        }
    }

    /// Snapshot all currently `dirty` `(guest, host)` slots for a cold stub pre-call flush.
    #[must_use]
    pub fn snapshot_dirty(&self) -> RegAllocSnapshot {
        let mut snap = RegAllocSnapshot::default();
        for slot in &self.slots {
            if slot.guest != 0 && slot.loaded && slot.dirty {
                snap.entries[usize::from(snap.len)] = (slot.guest, slot.host);
                snap.len += 1;
            }
        }
        snap
    }

    /// Snapshot all currently `loaded` `(guest, host)` slots for a cold stub post-call reload.
    #[must_use]
    pub fn snapshot_live(&self) -> RegAllocSnapshot {
        let mut snap = RegAllocSnapshot::default();
        for slot in &self.slots {
            if slot.guest != 0 && slot.loaded {
                snap.entries[usize::from(snap.len)] = (slot.guest, slot.host);
                snap.len += 1;
            }
        }
        snap
    }
}

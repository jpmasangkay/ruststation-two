//! Bounded W^X Executable Code Cache for `VU0` and `VU1` Microprograms (`VuJit`).
//!
//! Uses 2-level coherence keying:
//! - Fast path: O(1) lookup by `(unit, pc)` when `cached.code_epoch == bus_code_epoch` (zero hashing).
//! - Epoch-changed path (after `MPG` partial upload or EE `0x1100_0000`/`0x1100_8000` write):
//!   re-hashes only the program's reachable PCs; if unchanged, updates `code_epoch` in place with
//!   zero recompilation; if modified, recompiles cleanly.

use std::io;

use dynasmrt::cache_control::prepare_for_execution;
use dynasmrt::mmap::ExecutableBuffer;
use ps2_common::DualMappedSlab;
use ps2_core::vu::VuUnit;
use rustc_hash::FxHashMap;

use crate::vu::cfg::hash_vu_reachable_pcs;

/// Size of each VU W^X executable code slab (`2 MiB`).
pub const VU_SLAB_SIZE_BYTES: usize = 2 * 1024 * 1024;
/// Maximum number of concurrent VU code slabs (`4 x 2 MiB = 8 MiB` cap).
pub const MAX_VU_SLABS: usize = 4;
/// Maximum cached microprograms per unit (`VU0` / `VU1`) before evicting/resetting (TigerStyle cap).
pub const MAX_CACHED_VU_PROGRAMS: usize = 256;

/// Runtime telemetry counters for [`VuCodeCache`] and `VuJit` (Guardrail #1 visibility).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct VuJitStats {
    pub vu0_programs_compiled: u64,
    pub vu1_programs_compiled: u64,
    pub vu0_jit_cycles: u64,
    pub vu0_interp_cycles: u64,
    pub vu1_jit_cycles: u64,
    pub vu1_interp_cycles: u64,
    pub vu0_flags_elided: u64,
    pub vu0_flags_kept: u64,
    pub vu1_flags_elided: u64,
    pub vu1_flags_kept: u64,
    pub epoch_hash_hits: u64,
    pub epoch_recompiles: u64,
    pub cache_resets: u64,
    pub bytes_emitted: u64,
}

/// Compiled native x86-64 whole-microprogram entry stored inside [`VuCodeCache`].
#[derive(Clone, Debug)]
pub struct CompiledVuProgram {
    pub unit: VuUnit,
    pub start_tpc: u16,
    pub code_epoch: u64,
    pub content_hash: u64,
    pub base_ptr: *const u8,
    /// Reachable PC list for O(reachable) content-hash validation on `code_epoch` bumps.
    pub reachable_pcs: Vec<u16>,
    /// Per-PC byte offset from `base_ptr` (`u32::MAX` if PC is not natively compiled in this unit).
    pub entry_offsets: Box<[u32]>,
}

impl CompiledVuProgram {
    /// Return the native entry pointer for `pc` if compiled inside this microprogram.
    #[inline(always)]
    pub fn entry_ptr_for(&self, pc: u16) -> Option<*const u8> {
        let idx = usize::from(pc & self.unit.tpc_mask());
        let off = *self.entry_offsets.get(idx)?;
        if off == u32::MAX {
            None
        } else {
            Some(self.base_ptr.wrapping_add(off as usize))
        }
    }
}

enum VuSlabBacking {
    DualMapped(DualMappedSlab),
    FlipWx(Option<ExecutableBuffer>),
}

struct VuCodeSlab {
    backing: VuSlabBacking,
    cursor: usize,
}

impl VuCodeSlab {
    fn try_new() -> io::Result<Self> {
        if let Ok(dual) = DualMappedSlab::try_new(VU_SLAB_SIZE_BYTES) {
            return Ok(Self {
                backing: VuSlabBacking::DualMapped(dual),
                cursor: 0,
            });
        }
        let buf = ExecutableBuffer::new(VU_SLAB_SIZE_BYTES)?;
        Ok(Self {
            backing: VuSlabBacking::FlipWx(Some(buf)),
            cursor: 0,
        })
    }

    #[inline]
    const fn aligned_cursor(&self) -> usize {
        (self.cursor + 15) & !15
    }

    #[inline]
    const fn has_room(&self, len: usize) -> bool {
        self.aligned_cursor().saturating_add(len) <= VU_SLAB_SIZE_BYTES
    }

    fn append(&mut self, code: &[u8]) -> io::Result<*const u8> {
        let start = self.aligned_cursor();
        let end = start + code.len();
        debug_assert!(end <= VU_SLAB_SIZE_BYTES);
        match &mut self.backing {
            VuSlabBacking::DualMapped(dual) => {
                dual.write_at(start, code);
                let ptr = dual.rx_base().wrapping_add(start);
                self.cursor = end;
                Ok(ptr)
            }
            VuSlabBacking::FlipWx(slot) => {
                let exec = slot
                    .take()
                    .ok_or_else(|| io::Error::other("VuCodeSlab buffer missing"))?;
                let mut writable = exec.make_mut()?;
                writable.set_len(end);
                writable[start..end].copy_from_slice(code);
                let exec = writable.make_exec()?;
                prepare_for_execution(&exec);
                let ptr = exec.as_ptr().wrapping_add(start);
                *slot = Some(exec);
                self.cursor = end;
                Ok(ptr)
            }
        }
    }
}

/// Manages W^X native code slabs and per-unit `(start_tpc -> CompiledVuProgram)` + active-resume
/// lookups for `VU0` and `VU1`.
pub struct VuCodeCache {
    slabs: Vec<VuCodeSlab>,
    /// Keyed by `start_tpc` for each unit (`0` = `VU0`, `1` = `VU1`).
    programs: [FxHashMap<u16, CompiledVuProgram>; 2],
    /// Index of the most recently executed `start_tpc` per unit (for O(1) mid-program resume at
    /// arbitrary `vu.tpc` after cycle-budget yields or `XGKICK` stalls!).
    last_active_start: [Option<u16>; 2],
    pub stats: VuJitStats,
}

impl Default for VuCodeCache {
    fn default() -> Self {
        Self::new()
    }
}

impl VuCodeCache {
    #[must_use]
    pub fn new() -> Self {
        Self {
            slabs: Vec::with_capacity(MAX_VU_SLABS),
            programs: [FxHashMap::default(), FxHashMap::default()],
            last_active_start: [None, None],
            stats: VuJitStats::default(),
        }
    }

    /// Look up a valid native entry pointer for `(unit, pc)` — first checking the last active
    /// compiled microprogram (for O(1) mid-program resumption), then direct `programs[unit][pc]`.
    pub fn lookup_entry_ptr(
        &mut self,
        unit: VuUnit,
        pc: u16,
        code_mem: &[u8],
        code_epoch: u64,
    ) -> Option<*const u8> {
        let u = unit as usize;
        let tpc = pc & unit.tpc_mask();

        // 1. Check last active microprogram first (handles mid-program resume at any reachable `tpc`!).
        if let Some(active_start) = self.last_active_start[u] {
            if let Some(prog) = self.programs[u].get_mut(&active_start) {
                if let Some(ptr) = prog.entry_ptr_for(tpc) {
                    if prog.code_epoch == code_epoch {
                        return Some(ptr);
                    }
                    let h = hash_vu_reachable_pcs(code_mem, unit.tpc_mask(), &prog.reachable_pcs);
                    if h == prog.content_hash {
                        prog.code_epoch = code_epoch;
                        self.stats.epoch_hash_hits += 1;
                        return Some(ptr);
                    }
                    // Stale: evict so caller recompiles cleanly.
                    self.programs[u].remove(&active_start);
                    self.last_active_start[u] = None;
                    self.stats.epoch_recompiles += 1;
                }
            }
        }

        // 2. Direct lookup by `start_tpc == tpc`.
        if let Some(prog) = self.programs[u].get_mut(&tpc) {
            if let Some(ptr) = prog.entry_ptr_for(tpc) {
                if prog.code_epoch == code_epoch {
                    self.last_active_start[u] = Some(tpc);
                    return Some(ptr);
                }
                let h = hash_vu_reachable_pcs(code_mem, unit.tpc_mask(), &prog.reachable_pcs);
                if h == prog.content_hash {
                    prog.code_epoch = code_epoch;
                    self.last_active_start[u] = Some(tpc);
                    self.stats.epoch_hash_hits += 1;
                    return Some(ptr);
                }
                self.programs[u].remove(&tpc);
                self.stats.epoch_recompiles += 1;
            }
        }

        None
    }

    /// Insert a newly compiled VU microprogram into the W^X slab and return the entry pointer for `start_tpc`.
    #[allow(clippy::too_many_arguments)]
    pub fn insert_program(
        &mut self,
        unit: VuUnit,
        start_tpc: u16,
        code_epoch: u64,
        content_hash: u64,
        reachable_pcs: Vec<u16>,
        entry_offsets: Box<[u32]>,
        code: &[u8],
        flags_elided: u32,
        flags_kept: u32,
    ) -> io::Result<Option<*const u8>> {
        debug_assert!(code.len() <= VU_SLAB_SIZE_BYTES);
        let u = unit as usize;

        if self.programs[u].len() >= MAX_CACHED_VU_PROGRAMS {
            self.invalidate_all();
            self.stats.cache_resets += 1;
        }

        let need_new_slab = self.slabs.last().is_none_or(|s| !s.has_room(code.len()));
        if need_new_slab {
            if self.slabs.len() >= MAX_VU_SLABS {
                self.invalidate_all();
                self.stats.cache_resets += 1;
            }
            self.slabs.push(VuCodeSlab::try_new()?);
        }

        let slab = self
            .slabs
            .last_mut()
            .ok_or_else(|| io::Error::other("VuCodeCache slab missing"))?;
        let base_ptr = slab.append(code)?;

        let prog = CompiledVuProgram {
            unit,
            start_tpc,
            code_epoch,
            content_hash,
            base_ptr,
            reachable_pcs,
            entry_offsets,
        };
        let entry_ptr = prog.entry_ptr_for(start_tpc);
        self.programs[u].insert(start_tpc, prog);
        self.last_active_start[u] = Some(start_tpc);

        match unit {
            VuUnit::Vu0 => {
                self.stats.vu0_programs_compiled += 1;
                self.stats.vu0_flags_elided += u64::from(flags_elided);
                self.stats.vu0_flags_kept += u64::from(flags_kept);
            }
            VuUnit::Vu1 => {
                self.stats.vu1_programs_compiled += 1;
                self.stats.vu1_flags_elided += u64::from(flags_elided);
                self.stats.vu1_flags_kept += u64::from(flags_kept);
            }
        }
        self.stats.bytes_emitted += code.len() as u64;
        Ok(entry_ptr)
    }

    pub fn invalidate_all(&mut self) {
        self.slabs.clear();
        self.programs[0].clear();
        self.programs[1].clear();
        self.last_active_start = [None, None];
    }
}

//! Bounded W^X Executable Code Cache, 4 KB SMC Bitmap, L1 Direct-Mapped Block Table, and Sorted
//! Fastmem Fault Registry.
//!
//! Design invariants (TigerStyle + `AGENTS.md` + `docs/PS2_BLUEPRINT.md` §3):
//! - Strictly W^X: prefers [`ps2_common::DualMappedSlab`] (separate permanent `R-X` and `RW-`
//!   views over the same anonymous OS section — zero `VirtualProtect`/`mprotect` TLB shootdowns
//!   per compiled block and zero `RWX` pages ever), falling back cleanly to `dynasmrt`
//!   `ExecutableBuffer` `make_mut`/`make_exec` if dual-mapping is unavailable.
//! - Hard upper bound: at most [`MAX_SLABS`] slabs of [`SLAB_SIZE_BYTES`] (`32 MiB` total).
//!   Overflow triggers a clean full cache reset rather than unbounded memory growth.
//! - Fixed heap-allocated `code_page_bitmap: Box<[u64; 128]>` (`1 KiB` = `8,192` bits covering
//!   32 MiB RDRAM in 4 KB pages) so the host `r14` pointer never moves across compilations.
//! - Fixed 4,096-entry direct-mapped L1 block lookup table (`64 KiB`, `#[repr(C)]`) read directly
//!   by the in-trampoline x86-64 hot dispatch loop without returning to Rust between consecutive
//!   compiled blocks.
//! - `fault_sites: Vec<FastmemFaultSite>` is maintained strictly sorted ascending by `fault_rip`
//!   so VEH/`sigaction` performs $O(\log N)$ lock-free binary search without heap allocation.

use std::io;
use std::mem::{offset_of, size_of};

use dynasmrt::cache_control::prepare_for_execution;
use dynasmrt::mmap::ExecutableBuffer;
use ps2_common::{DualMappedSlab, FastmemFaultSite};
use rustc_hash::FxHashMap;
use smallvec::SmallVec;

/// Size of each W^X executable code slab (`2 MiB`).
pub const SLAB_SIZE_BYTES: usize = 2 * 1024 * 1024;
/// Maximum number of concurrent code slabs (`16 x 2 MiB = 32 MiB` cap).
pub const MAX_SLABS: usize = 16;
/// Number of 64-bit words in the 4 KB RDRAM code-page bitmap (`128 * 64 = 8,192` pages = 32 MiB).
pub const CODE_PAGE_BITMAP_WORDS: usize = 128;
/// Direct-mapped L1 hot block cache entry count (must be a power of 2; `4096 * 16 = 64 KiB`).
pub const L1_CACHE_ENTRIES: usize = 4096;
/// Index mask for `(entry_pc >> 2) & L1_CACHE_MASK`.
pub const L1_CACHE_MASK: usize = L1_CACHE_ENTRIES - 1;

/// Direct-mapped L1 block table entry read directly by the x86-64 in-trampoline dispatcher.
#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct L1BlockEntry {
    /// Guest virtual entry PC (`0xFFFF_FFFF` sentinel when empty; never matches a 4-byte-aligned PC).
    pub entry_pc: u32,
    /// Worst-case EE instruction count for this block (prevents `cycle_countdown` overshoot).
    pub max_insns: u16,
    /// Explicit padding to align `entry_ptr` at offset `8`.
    pub _pad: u16,
    /// Stable host pointer inside a W^X code slab.
    pub entry_ptr: *const u8,
}

impl L1BlockEntry {
    pub const EMPTY: Self = Self {
        entry_pc: u32::MAX,
        max_insns: 0,
        _pad: 0,
        entry_ptr: std::ptr::null(),
    };
}

const _: () = {
    assert!(size_of::<L1BlockEntry>() == 16);
    assert!(offset_of!(L1BlockEntry, entry_pc) == 0);
    assert!(offset_of!(L1BlockEntry, max_insns) == 4);
    assert!(offset_of!(L1BlockEntry, entry_ptr) == 8);
};

/// Relative `(fault_offset, resume_offset, instr_pc)` tuple recorded during block assembly before
/// slab copy.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct RelativeFaultSite {
    /// Byte offset of the single fastmem load/store instruction from block start.
    pub fault_offset: usize,
    /// Byte offset of the corresponding cold slow-path stub from block start.
    pub resume_offset: usize,
    /// Guest virtual PC of the faulting R5900 load/store instruction.
    pub instr_pc: u32,
}

/// Runtime telemetry counters for [`CodeCache`] and `EeJit`.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct JitStats {
    pub blocks_compiled: u64,
    pub blocks_executed: u64,
    pub smc_invalidations: u64,
    pub icache_invalidations: u64,
    pub tlb_invalidations: u64,
    pub cache_resets: u64,
    pub bytes_emitted: u64,
}

/// Metadata for a single compiled EE basic block stored inside [`CodeCache`].
#[derive(Copy, Clone, Debug)]
pub struct CompiledBlock {
    /// Guest virtual address of the first instruction in this block.
    pub entry_pc: u32,
    /// Stable host pointer to the compiled native code inside a [`CodeSlab`].
    pub entry_ptr: *const u8,
    /// Maximum EE instructions executed by this block (used to prevent `cycle_countdown` overrun).
    pub max_insns: u16,
    /// Physical 4 KB RDRAM page index (`0..8192`) if this block was compiled from RDRAM.
    pub ram_phys_page: Option<u32>,
    /// Guest 4 KB virtual page (`entry_pc >> 12`).
    pub virt_page: u32,
}

enum SlabBacking {
    /// Preferred strict W^X dual-mapped slab (zero per-block `VirtualProtect`/`mprotect` syscalls).
    DualMapped(DualMappedSlab),
    /// Portable fallback W^X slab using `make_mut`/`make_exec`.
    FlipWx(Option<ExecutableBuffer>),
}

struct CodeSlab {
    backing: SlabBacking,
    cursor: usize,
    base_addr: usize,
}

impl CodeSlab {
    fn try_new() -> io::Result<Self> {
        if let Ok(dual) = DualMappedSlab::try_new(SLAB_SIZE_BYTES) {
            let base_addr = dual.rx_base() as usize;
            return Ok(Self {
                backing: SlabBacking::DualMapped(dual),
                cursor: 0,
                base_addr,
            });
        }
        let buf = ExecutableBuffer::new(SLAB_SIZE_BYTES)?;
        Ok(Self {
            backing: SlabBacking::FlipWx(Some(buf)),
            cursor: 0,
            base_addr: 0,
        })
    }

    #[inline]
    const fn aligned_cursor(&self) -> usize {
        (self.cursor + 15) & !15
    }

    #[inline]
    const fn has_room(&self, len: usize) -> bool {
        self.aligned_cursor().saturating_add(len) <= SLAB_SIZE_BYTES
    }

    /// Copy `code` into this slab at the next 16-byte boundary and return the stable host `R-X`
    /// entry pointer.
    fn append(&mut self, code: &[u8]) -> io::Result<*const u8> {
        let start = self.aligned_cursor();
        let end = start + code.len();
        debug_assert!(end <= SLAB_SIZE_BYTES);

        match &mut self.backing {
            SlabBacking::DualMapped(dual) => {
                dual.write_at(start, code);
                let entry_ptr = dual.rx_base().wrapping_add(start);
                self.cursor = end;
                Ok(entry_ptr)
            }
            SlabBacking::FlipWx(slot) => {
                let exec = slot
                    .take()
                    .ok_or_else(|| io::Error::other("CodeSlab buffer missing"))?;
                let mut writable = exec.make_mut()?;
                writable.set_len(end);
                let new_base = writable.as_ptr() as usize;
                if self.base_addr == 0 {
                    self.base_addr = new_base;
                } else {
                    debug_assert_eq!(
                        self.base_addr, new_base,
                        "ExecutableBuffer moved base address across make_mut"
                    );
                }
                writable[start..end].copy_from_slice(code);
                let exec = writable.make_exec()?;
                debug_assert_eq!(
                    exec.as_ptr() as usize,
                    self.base_addr,
                    "ExecutableBuffer moved base address across make_exec"
                );
                prepare_for_execution(&exec);
                let entry_ptr = exec.as_ptr().wrapping_add(start);
                *slot = Some(exec);
                self.cursor = end;
                Ok(entry_ptr)
            }
        }
    }
}

/// W^X executable code cache managing compiled EE basic blocks, L1 fast dispatch table, 4 KB SMC
/// page tracking, and sorted fastmem VEH/`sigaction` fault-site tables.
pub struct CodeCache {
    slabs: Vec<CodeSlab>,
    blocks: FxHashMap<u32, CompiledBlock>,
    /// Direct-mapped 4,096-entry L1 table indexed by `(entry_pc >> 2) & 0xFFF`.
    l1_table: Box<[L1BlockEntry; L1_CACHE_ENTRIES]>,
    /// Physical 4 KB RDRAM page (`0..8192`) -> all active compiled block `entry_pc`s on that page.
    ram_page_blocks: FxHashMap<u32, SmallVec<[u32; 8]>>,
    /// Fixed-address 1 KiB bitmap of physical 4 KB RDRAM pages that currently hold compiled code.
    code_page_bitmap: Box<[u64; CODE_PAGE_BITMAP_WORDS]>,
    /// Strictly ascending `FastmemFaultSite` table across all live slabs.
    fault_sites: Vec<FastmemFaultSite>,
    /// Cold lookup mapping `fault_rip -> (block_entry_pc, instr_pc)` for W^X hot-MMIO promotion.
    fault_site_origins: FxHashMap<usize, (u32, u32)>,
    /// Compilation and invalidation telemetry.
    pub stats: JitStats,
}

impl Default for CodeCache {
    fn default() -> Self {
        Self::new()
    }
}

impl CodeCache {
    /// Create an empty [`CodeCache`] (slabs are allocated lazily on the first compiled block).
    #[must_use]
    pub fn new() -> Self {
        Self {
            slabs: Vec::with_capacity(MAX_SLABS),
            blocks: FxHashMap::default(),
            l1_table: Box::new([L1BlockEntry::EMPTY; L1_CACHE_ENTRIES]),
            ram_page_blocks: FxHashMap::default(),
            code_page_bitmap: Box::new([0u64; CODE_PAGE_BITMAP_WORDS]),
            fault_sites: Vec::new(),
            fault_site_origins: FxHashMap::default(),
            stats: JitStats::default(),
        }
    }

    #[inline(always)]
    const fn l1_index(pc: u32) -> usize {
        ((pc >> 2) as usize) & L1_CACHE_MASK
    }

    /// Stable raw pointer to the 1 KiB (`[u64; 128]`) RDRAM code-page bitmap (`r14`).
    #[inline(always)]
    pub fn code_page_bitmap_ptr(&self) -> *const u64 {
        self.code_page_bitmap.as_ptr()
    }

    /// Stable raw pointer to the 4,096-entry direct-mapped L1 hot dispatch table.
    #[inline(always)]
    pub fn l1_table_ptr(&self) -> *const L1BlockEntry {
        self.l1_table.as_ptr()
    }

    /// Strictly sorted slice of all registered fastmem VEH/`sigaction` fault sites across active slabs.
    #[inline(always)]
    pub fn fault_sites(&self) -> &[FastmemFaultSite] {
        &self.fault_sites
    }

    /// Look up an already compiled block by guest virtual `entry_pc` and populate its L1 slot.
    #[inline]
    pub fn lookup_and_fill_l1(&mut self, entry_pc: u32) -> Option<CompiledBlock> {
        let block = *self.blocks.get(&entry_pc)?;
        self.l1_table[Self::l1_index(entry_pc)] = L1BlockEntry {
            entry_pc: block.entry_pc,
            max_insns: block.max_insns,
            _pad: 0,
            entry_ptr: block.entry_ptr,
        };
        Some(block)
    }

    /// Commit newly assembled position-independent machine code into the W^X slab pool, register
    /// its fastmem fault sites, and index it in `blocks`, `l1_table`, and `code_page_bitmap`.
    pub fn insert_block(
        &mut self,
        entry_pc: u32,
        virt_page: u32,
        ram_phys_page: Option<u32>,
        max_insns: u16,
        code: &[u8],
        rel_faults: &[RelativeFaultSite],
    ) -> io::Result<CompiledBlock> {
        debug_assert!(!code.is_empty());
        debug_assert!(code.len() <= SLAB_SIZE_BYTES);

        let need_new_slab = self
            .slabs
            .last()
            .is_none_or(|slab| !slab.has_room(code.len()));
        if need_new_slab {
            if self.slabs.len() >= MAX_SLABS {
                tracing::info!(
                    blocks = self.blocks.len(),
                    bytes = self.stats.bytes_emitted,
                    "ps2-jit 32 MiB code cache full; resetting cache"
                );
                self.invalidate_all();
                self.stats.cache_resets += 1;
            }
            self.slabs.push(CodeSlab::try_new()?);
        }

        let slab = self
            .slabs
            .last_mut()
            .ok_or_else(|| io::Error::other("missing active CodeSlab"))?;
        let entry_ptr = slab.append(code)?;
        let entry_addr = entry_ptr as usize;

        if !rel_faults.is_empty() {
            let mut need_sort = false;
            for site in rel_faults {
                let fault_rip = entry_addr.wrapping_add(site.fault_offset);
                let resume_rip = entry_addr.wrapping_add(site.resume_offset);
                if let Some(last) = self.fault_sites.last() {
                    if fault_rip <= last.fault_rip {
                        need_sort = true;
                    }
                }
                self.fault_sites.push(FastmemFaultSite {
                    fault_rip,
                    resume_rip,
                });
                self.fault_site_origins
                    .insert(fault_rip, (entry_pc, site.instr_pc));
            }
            if need_sort {
                self.fault_sites.sort_unstable_by_key(|s| s.fault_rip);
            }
            debug_assert!(
                self.fault_sites
                    .windows(2)
                    .all(|w| w[0].fault_rip < w[1].fault_rip),
                "fault_sites must remain strictly ascending by fault_rip"
            );
        }

        let block = CompiledBlock {
            entry_pc,
            entry_ptr,
            max_insns,
            ram_phys_page,
            virt_page,
        };
        self.blocks.insert(entry_pc, block);
        self.l1_table[Self::l1_index(entry_pc)] = L1BlockEntry {
            entry_pc,
            max_insns,
            _pad: 0,
            entry_ptr,
        };

        if let Some(page) = ram_phys_page {
            debug_assert!((page as usize) < CODE_PAGE_BITMAP_WORDS * 64);
            let entry = self.ram_page_blocks.entry(page).or_default();
            if !entry.contains(&entry_pc) {
                entry.push(entry_pc);
            }
            let p = page as usize;
            self.code_page_bitmap[p >> 6] |= 1u64 << (p & 63);
        }

        self.stats.blocks_compiled += 1;
        self.stats.bytes_emitted += code.len() as u64;
        Ok(block)
    }

    /// Invalidate all compiled blocks residing on physical 4 KB RDRAM page `page_idx` (`0..8192`).
    pub fn invalidate_ram_page(&mut self, page_idx: u32) {
        let p = page_idx as usize;
        if p >= CODE_PAGE_BITMAP_WORDS * 64 {
            return;
        }
        let mask = 1u64 << (p & 63);
        if (self.code_page_bitmap[p >> 6] & mask) == 0 {
            return;
        }
        self.code_page_bitmap[p >> 6] &= !mask;
        if let Some(pcs) = self.ram_page_blocks.remove(&page_idx) {
            for pc in pcs {
                self.blocks.remove(&pc);
                let slot = &mut self.l1_table[Self::l1_index(pc)];
                if slot.entry_pc == pc {
                    *slot = L1BlockEntry::EMPTY;
                }
            }
            self.stats.smc_invalidations += 1;
        }
    }

    /// Look up the `(block_entry_pc, instr_pc)` that generated a registered fastmem `fault_rip`.
    #[inline]
    pub fn fault_site_origin(&self, fault_rip: usize) -> Option<(u32, u32)> {
        self.fault_site_origins.get(&fault_rip).copied()
    }

    /// Invalidate a single compiled block so it will be recompiled on next entry (strictly W^X
    /// promotion of hot MMIO/VU-memory instructions off the OS VEH trap path without RWX patching).
    pub fn invalidate_block(&mut self, entry_pc: u32) {
        self.blocks.remove(&entry_pc);
        let slot = &mut self.l1_table[Self::l1_index(entry_pc)];
        if slot.entry_pc == entry_pc {
            *slot = L1BlockEntry::EMPTY;
        }
    }

    /// Drop every compiled block, clear L1 table, SMC bitmap, and fault table, and release slabs.
    pub fn invalidate_all(&mut self) {
        self.blocks.clear();
        self.l1_table.fill(L1BlockEntry::EMPTY);
        self.ram_page_blocks.clear();
        self.code_page_bitmap.fill(0);
        self.fault_sites.clear();
        self.fault_site_origins.clear();
        self.slabs.clear();
    }
}

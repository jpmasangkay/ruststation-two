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

/// Size of each W^X executable code slab (`4 MiB`).
pub const SLAB_SIZE_BYTES: usize = 4 * 1024 * 1024;
/// Maximum number of concurrent code slabs (`8 x 4 MiB = 32 MiB` cap).
pub const MAX_SLABS: usize = 8;
/// Log2 byte size of each RDRAM SMC tracking granule (shared with `Bus`/`EeDmac`: `2^8 = 256` B).
pub const CODE_GRANULE_SHIFT: u32 = ps2_common::SMC_GRANULE_SHIFT;
/// Number of 64-bit words in the 256-byte RDRAM code-granule bitmap
/// (`2,048 * 64 = 131,072` granules = 32 MiB RDRAM; `16 KiB` fits in L1d).
pub const CODE_PAGE_BITMAP_WORDS: usize = ps2_common::EE_SMC_BITMAP_WORDS;
/// Direct-mapped L1 hot block cache entry count (must be a power of 2; `8192 * 16 = 128 KiB`).
pub const L1_CACHE_ENTRIES: usize = 8192;
/// Index mask for `(entry_pc >> 2) & L1_CACHE_MASK`.
pub const L1_CACHE_MASK: usize = L1_CACHE_ENTRIES - 1;
/// Canonical 5-byte x86-64 NOP used for unlinked direct-link exit slots.
pub const NOP5: [u8; 5] = [0x0F, 0x1F, 0x44, 0x00, 0x00];
/// x86-64 `jmp rel32` opcode byte used when patching direct-link exit slots.
const JMP_REL32_OPCODE: u8 = 0xE9;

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

/// Relative `(patch_offset, target_pc)` entry for a 5-byte direct-link exit slot inside a block.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct RelativeLinkSite {
    /// Byte offset of the 5-byte `NOP5` / `jmp rel32` slot from block start.
    pub patch_offset: usize,
    /// Guest virtual PC of the static target block.
    pub target_pc: u32,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
struct LinkSite {
    slab_idx: u8,
    patch_offset: u32,
    patch_rx: usize,
    target_pc: u32,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
struct IncomingLink {
    source_pc: u32,
    slab_idx: u8,
    patch_offset: u32,
    patch_rx: usize,
}

/// Hard cap on distinct 4 KB guest pages tracked in `CodeCache`'s diagnostic invalidation histogram.
const MAX_INV_HIST_PAGES: usize = 4096;

/// Runtime telemetry counters for [`CodeCache`] and `EeJit`.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct JitStats {
    pub blocks_compiled: u64,
    pub blocks_executed: u64,
    pub smc_invalidations: u64,
    /// Fastmem inline 256-byte SMC store hits that overlapped and invalidated >= 1 compiled block.
    pub smc_fastmem_inv: u64,
    /// Fastmem inline 256-byte SMC store hits whose exact byte range missed all compiled blocks
    /// in the granule (e.g., IRQ stack writes sharing `0x0008_1F00` with the kernel trampoline).
    pub smc_fastmem_false_hits: u64,
    /// Bus/DMAC 256-byte dirty-granule drains that invalidated >= 1 compiled block.
    pub smc_bus_dmac_inv: u64,
    pub icache_invalidations: u64,
    pub tlb_invalidations: u64,
    /// Hot-MMIO VEH slow-path promotions (`VEH_PROMOTE_THRESHOLD`) that invalidated 1 block.
    pub veh_promote_inv: u64,
    pub cache_resets: u64,
    pub bytes_emitted: u64,
    pub links_patched: u64,
    pub links_unlinked: u64,
    /// EE cycles fast-forwarded across statically verified pure event-driven MMIO poll loops.
    pub idle_skip_cycles: u64,
    /// Cumulative host wall time spent in `compile_block` (populated only when `profile_compile_time` is enabled).
    pub compile_ns: u64,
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
    /// Physical start byte address in Main RDRAM (`0..32 MiB`) if this block was compiled from RDRAM.
    pub ram_phys_addr: Option<u32>,
    /// Exclusive physical end byte address in Main RDRAM covering every instruction byte read at
    /// translation time (including fused branch delay slots); `0` when `ram_phys_addr` is `None`.
    pub ram_phys_end: u32,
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

    /// Copy `code` into this slab at the next 16-byte boundary and return `(start_offset, rx_ptr)`.
    fn append(&mut self, code: &[u8]) -> io::Result<(usize, *const u8)> {
        let start = self.aligned_cursor();
        let end = start + code.len();
        debug_assert!(end <= SLAB_SIZE_BYTES);

        match &mut self.backing {
            SlabBacking::DualMapped(dual) => {
                dual.write_at(start, code);
                let entry_ptr = dual.rx_base().wrapping_add(start);
                self.cursor = end;
                Ok((start, entry_ptr))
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
                Ok((start, entry_ptr))
            }
        }
    }

    #[inline]
    const fn is_dual_mapped(&self) -> bool {
        matches!(self.backing, SlabBacking::DualMapped(_))
    }

    /// Write a 5-byte direct link into a freshly appended block BEFORE it has ever been executed
    /// (zero `FlushInstructionCache` syscall required for newly written slab bytes).
    #[inline]
    fn write_link_fresh(&mut self, offset: usize, bytes: &[u8]) -> bool {
        match &mut self.backing {
            SlabBacking::DualMapped(dual) => {
                dual.write_at(offset, bytes);
                true
            }
            SlabBacking::FlipWx(_) => false,
        }
    }

    /// Patch 5-byte direct-link bytes in an already-executable block through the permanent `RW-`
    /// alias (`DualMapped` only), deferring `FlushInstructionCache` until
    /// [`CodeCache::flush_dirty_icache`] runs before native JIT re-entry.
    #[inline]
    fn patch_at(&mut self, offset: usize, bytes: &[u8]) -> bool {
        match &mut self.backing {
            SlabBacking::DualMapped(dual) => {
                dual.patch_at_deferred(offset, bytes);
                true
            }
            SlabBacking::FlipWx(_) => false,
        }
    }

    #[inline]
    fn flush_icache_if_dirty(&mut self) {
        if let SlabBacking::DualMapped(dual) = &mut self.backing {
            dual.flush_icache_if_dirty();
        }
    }
}

/// W^X executable code cache managing compiled EE basic blocks, L1 fast dispatch table, 4 KB SMC
/// page tracking, bidirectional direct-link patching/unlinking, and sorted fastmem fault tables.
pub struct CodeCache {
    slabs: Vec<CodeSlab>,
    blocks: FxHashMap<u32, CompiledBlock>,
    /// Direct-mapped 8,192-entry L1 table indexed by `(entry_pc >> 2) & 0x1FFF`.
    l1_table: Box<[L1BlockEntry; L1_CACHE_ENTRIES]>,
    /// Physical 256-byte RDRAM granule (`0..131_072`) -> active compiled block `entry_pc`s.
    ram_granule_blocks: FxHashMap<u32, SmallVec<[u32; 8]>>,
    /// Fixed-address 16 KiB bitmap of physical 256-byte RDRAM granules holding compiled code.
    code_page_bitmap: Box<[u64; CODE_PAGE_BITMAP_WORDS]>,
    /// Strictly ascending `FastmemFaultSite` table across all live slabs.
    fault_sites: Vec<FastmemFaultSite>,
    /// Cold lookup mapping `fault_rip -> (block_entry_pc, instr_pc)` for W^X hot-MMIO promotion.
    fault_site_origins: FxHashMap<usize, (u32, u32)>,
    /// Live outgoing static direct-link exit sites keyed by `source_entry_pc`.
    outgoing_links: FxHashMap<u32, SmallVec<[LinkSite; 2]>>,
    /// Currently patched incoming links keyed by `target_pc` (for O(deg) unlinking on SMC/invalidation).
    incoming_links: FxHashMap<u32, SmallVec<[IncomingLink; 4]>>,
    /// Bounded diagnostic histogram mapping guest 4 KB page base (`addr & !0xFFF`) -> invalidation
    /// count across `smc_fastmem`, `smc_bus_dmac`, and `veh_promote` events.
    inv_page_counts: FxHashMap<u32, u64>,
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
            ram_granule_blocks: FxHashMap::default(),
            code_page_bitmap: Box::new([0u64; CODE_PAGE_BITMAP_WORDS]),
            fault_sites: Vec::new(),
            fault_site_origins: FxHashMap::default(),
            outgoing_links: FxHashMap::default(),
            incoming_links: FxHashMap::default(),
            inv_page_counts: FxHashMap::default(),
            stats: JitStats::default(),
        }
    }

    #[inline]
    fn record_inv_page(&mut self, addr: u32) {
        let page_base = addr & !0xFFF;
        if let Some(cnt) = self.inv_page_counts.get_mut(&page_base) {
            *cnt = cnt.saturating_add(1);
        } else if self.inv_page_counts.len() < MAX_INV_HIST_PAGES {
            self.inv_page_counts.insert(page_base, 1);
        }
    }

    /// Clear the diagnostic 4 KB guest-page invalidation histogram (e.g. at a steady-state window
    /// boundary; does not affect JIT execution or compiled blocks).
    pub fn reset_invalidation_histogram(&mut self) {
        self.inv_page_counts.clear();
    }

    /// Return the top-8 most frequently invalidated 4 KB guest address ranges `(page_base, count)`,
    /// sorted descending by count (ascending by `page_base` on ties), zero-padded when fewer than 8.
    #[must_use]
    pub fn top_invalidation_ranges(&self) -> [(u32, u64); 8] {
        let mut top = [(0u32, 0u64); 8];
        for (&page_base, &count) in &self.inv_page_counts {
            if count == 0 {
                continue;
            }
            for i in 0..8 {
                let (cur_addr, cur_cnt) = top[i];
                if count > cur_cnt || (count == cur_cnt && (cur_cnt == 0 || page_base < cur_addr)) {
                    for j in (i + 1..8).rev() {
                        top[j] = top[j - 1];
                    }
                    top[i] = (page_base, count);
                    break;
                }
            }
        }
        top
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

    /// Patch a 5-byte `jmp rel32` from `link` to `target_rx` if both are within signed 32-bit
    /// relative range and backed by a `DualMappedSlab`. Must be called only outside JIT execution.
    fn try_patch_link(
        slabs: &mut [CodeSlab],
        link: IncomingLink,
        target_rx: usize,
        fresh_unexecuted: bool,
    ) -> bool {
        let Some(slab) = slabs.get_mut(link.slab_idx as usize) else {
            return false;
        };
        let delta = (target_rx as isize).wrapping_sub((link.patch_rx + 5) as isize);
        let Ok(rel32) = i32::try_from(delta) else {
            return false;
        };
        let disp = rel32.to_le_bytes();
        let bytes = [JMP_REL32_OPCODE, disp[0], disp[1], disp[2], disp[3]];
        if fresh_unexecuted {
            slab.write_link_fresh(link.patch_offset as usize, &bytes)
        } else {
            slab.patch_at(link.patch_offset as usize, &bytes)
        }
    }

    #[inline]
    fn is_live_link_site(&self, link: IncomingLink) -> bool {
        self.outgoing_links
            .get(&link.source_pc)
            .is_some_and(|sites| sites.iter().any(|s| s.patch_rx == link.patch_rx))
    }

    /// Flush instruction caches for any slab patched since the last native JIT entry.
    #[inline]
    pub fn flush_dirty_icache(&mut self) {
        for slab in &mut self.slabs {
            slab.flush_icache_if_dirty();
        }
    }

    /// Lazily patch any live unlinked exit in `source_pc` targeting an already-compiled `target_pc`.
    ///
    /// Called only when `source_pc` executes an unlinked `NOP5` exit a second time (after `target_pc`
    /// is already compiled), keeping execute-once cold blocks at zero patch / I-cache flush cost.
    pub fn try_link_existing(&mut self, source_pc: u32, target_pc: u32) -> bool {
        let Some(&target_block) = self.blocks.get(&target_pc) else {
            return false;
        };
        let target_rx = target_block.entry_ptr as usize;
        let Some(sites) = self.outgoing_links.get(&source_pc) else {
            return false;
        };
        let mut to_patch = SmallVec::<[IncomingLink; 2]>::new();
        for site in sites {
            if site.target_pc == target_pc {
                to_patch.push(IncomingLink {
                    source_pc,
                    slab_idx: site.slab_idx,
                    patch_offset: site.patch_offset,
                    patch_rx: site.patch_rx,
                });
            }
        }
        let mut linked = false;
        for inc in to_patch {
            let entry = self.incoming_links.entry(target_pc).or_default();
            if entry
                .iter()
                .any(|existing| existing.patch_rx == inc.patch_rx)
            {
                continue;
            }
            if Self::try_patch_link(&mut self.slabs, inc, target_rx, false) {
                entry.push(inc);
                self.stats.links_patched += 1;
                linked = true;
            }
        }
        linked
    }

    /// Unlink all currently patched callers jumping into `target_pc` back to `NOP5` (they will
    /// automatically re-link lazily on their next hot visit to the recompiled target).
    fn unlink_incoming_to(&mut self, target_pc: u32) {
        if let Some(callers) = self.incoming_links.remove(&target_pc) {
            for inc in callers {
                if self.is_live_link_site(inc) {
                    if let Some(slab) = self.slabs.get_mut(inc.slab_idx as usize) {
                        if slab.patch_at(inc.patch_offset as usize, &NOP5) {
                            self.stats.links_unlinked += 1;
                        }
                    }
                }
            }
        }
    }

    /// Commit newly assembled position-independent machine code into the W^X slab pool, register
    /// its fastmem fault sites and direct-link slots, and patch ready bidirectional direct links.
    #[allow(clippy::too_many_arguments)]
    pub fn insert_block(
        &mut self,
        entry_pc: u32,
        virt_page: u32,
        ram_phys_addr: Option<u32>,
        max_insns: u16,
        code: &[u8],
        rel_faults: &[RelativeFaultSite],
        rel_links: &[RelativeLinkSite],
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

        let slab_idx = self.slabs.len() - 1;
        let slab = self
            .slabs
            .last_mut()
            .ok_or_else(|| io::Error::other("missing active CodeSlab"))?;
        let is_dual = slab.is_dual_mapped();
        let (block_start_offset, entry_ptr) = slab.append(code)?;
        let entry_addr = entry_ptr as usize;

        if !rel_faults.is_empty() {
            let old_len = self.fault_sites.len();
            let first_rip = entry_addr.wrapping_add(rel_faults[0].fault_offset);
            let append_in_order = self
                .fault_sites
                .last()
                .is_none_or(|last| first_rip > last.fault_rip);
            self.fault_sites.reserve(rel_faults.len());
            for site in rel_faults {
                let fault_rip = entry_addr.wrapping_add(site.fault_offset);
                let resume_rip = entry_addr.wrapping_add(site.resume_offset);
                self.fault_sites.push(FastmemFaultSite {
                    fault_rip,
                    resume_rip,
                });
                self.fault_site_origins
                    .insert(fault_rip, (entry_pc, site.instr_pc));
            }
            if !append_in_order {
                // New slab mapped below an earlier slab: sites within this block are already
                // strictly ascending and disjoint from prior slabs, so one `partition_point` +
                // `rotate_right` restores sorted order in O(N) memcpy instead of O(N log N) sort.
                let pos = self.fault_sites[..old_len].partition_point(|s| s.fault_rip < first_rip);
                self.fault_sites[pos..].rotate_right(rel_faults.len());
            }
            debug_assert!(
                self.fault_sites
                    .windows(2)
                    .all(|w| w[0].fault_rip < w[1].fault_rip),
                "fault_sites must remain strictly ascending by fault_rip"
            );
        }

        // If replacing an existing block at `entry_pc`, clean up its old granule registrations and
        // unlink callers pointing to the old address.
        if let Some(old_block) = self.blocks.remove(&entry_pc) {
            self.remove_block_from_granules(old_block);
            self.outgoing_links.remove(&entry_pc);
            self.unlink_incoming_to(entry_pc);
        }

        let ram_phys_end = match ram_phys_addr {
            Some(paddr) => {
                let byte_len = u32::from(max_insns.max(1)).saturating_mul(4);
                let end = paddr.saturating_add(byte_len);
                debug_assert_eq!(end - paddr, byte_len);
                end
            }
            None => 0,
        };

        let block = CompiledBlock {
            entry_pc,
            entry_ptr,
            max_insns,
            ram_phys_addr,
            ram_phys_end,
            virt_page,
        };
        self.blocks.insert(entry_pc, block);
        self.l1_table[Self::l1_index(entry_pc)] = L1BlockEntry {
            entry_pc,
            max_insns,
            _pad: 0,
            entry_ptr,
        };

        if let Some(paddr) = ram_phys_addr {
            debug_assert!(ram_phys_end > paddr);
            let g_start = paddr >> CODE_GRANULE_SHIFT;
            let g_end = (ram_phys_end - 1) >> CODE_GRANULE_SHIFT;
            for granule in g_start..=g_end {
                let g = granule as usize;
                debug_assert!(g < CODE_PAGE_BITMAP_WORDS * 64);
                let entry = self.ram_granule_blocks.entry(granule).or_default();
                if !entry.contains(&entry_pc) {
                    entry.push(entry_pc);
                }
                self.code_page_bitmap[g >> 6] |= 1u64 << (g & 63);
            }
        }

        // Register outgoing static direct-link sites and immediately link any ALREADY-COMPILED
        // targets (self-loops, loop back-edges, shared helpers) directly into this brand-new
        // unexecuted block (zero `FlushInstructionCache` syscall!). Uncompiled forward edges stay
        // `NOP5` until lazily patched on their 2nd visit via `try_link_existing`.
        if is_dual && !rel_links.is_empty() {
            let mut outgoing = SmallVec::<[LinkSite; 2]>::with_capacity(rel_links.len());
            for rel in rel_links {
                let patch_offset = block_start_offset + rel.patch_offset;
                let patch_rx = entry_addr.wrapping_add(rel.patch_offset);
                let site = LinkSite {
                    slab_idx: slab_idx as u8,
                    patch_offset: patch_offset as u32,
                    patch_rx,
                    target_pc: rel.target_pc,
                };
                if let Some(&target_block) = self.blocks.get(&site.target_pc) {
                    let inc = IncomingLink {
                        source_pc: entry_pc,
                        slab_idx: site.slab_idx,
                        patch_offset: site.patch_offset,
                        patch_rx: site.patch_rx,
                    };
                    if Self::try_patch_link(
                        &mut self.slabs,
                        inc,
                        target_block.entry_ptr as usize,
                        true,
                    ) {
                        self.incoming_links
                            .entry(site.target_pc)
                            .or_default()
                            .push(inc);
                        self.stats.links_patched += 1;
                    }
                }
                outgoing.push(site);
            }
            self.outgoing_links.insert(entry_pc, outgoing);
        }

        self.stats.blocks_compiled += 1;
        self.stats.bytes_emitted += code.len() as u64;
        Ok(block)
    }

    /// Remove `block.entry_pc` from every 256-byte RDRAM granule spanned by
    /// `[block.ram_phys_addr, block.ram_phys_end)`, clearing a granule's `code_page_bitmap` bit
    /// ONLY when no compiled blocks remain in that granule.
    fn remove_block_from_granules(&mut self, block: CompiledBlock) {
        let Some(start) = block.ram_phys_addr else {
            return;
        };
        debug_assert!(block.ram_phys_end > start);
        let g_start = start >> CODE_GRANULE_SHIFT;
        let g_end = (block.ram_phys_end - 1) >> CODE_GRANULE_SHIFT;
        for granule in g_start..=g_end {
            let became_empty = if let Some(pcs) = self.ram_granule_blocks.get_mut(&granule) {
                pcs.retain(|pc| *pc != block.entry_pc);
                pcs.is_empty()
            } else {
                false
            };
            if became_empty {
                self.ram_granule_blocks.remove(&granule);
                let g = granule as usize;
                if g < CODE_PAGE_BITMAP_WORDS * 64 {
                    self.code_page_bitmap[g >> 6] &= !(1u64 << (g & 63));
                }
            }
        }
    }

    /// Remove a set of compiled blocks from `blocks`, `outgoing_links`, `l1_table`, and all
    /// spanned granules, then unlink every surviving direct caller jumping into them.
    fn remove_blocks_exact(&mut self, pcs: &[u32]) {
        // Phase 1: detach all dead blocks first so cross-block links inside `pcs` are ignored.
        for &pc in pcs {
            if let Some(blk) = self.blocks.remove(&pc) {
                self.remove_block_from_granules(blk);
            }
            self.outgoing_links.remove(&pc);
            let slot = &mut self.l1_table[Self::l1_index(pc)];
            if slot.entry_pc == pc {
                *slot = L1BlockEntry::EMPTY;
            }
        }
        // Phase 2: unlink every surviving caller elsewhere that jumped into `pcs`.
        for &pc in pcs {
            self.unlink_incoming_to(pc);
        }
    }

    /// Sub-granule exact-range SMC invalidation for an inline fastmem store at `phys_addr` of
    /// `write_width` bytes (`1`, `2`, `4`, `8`, or `16`).
    ///
    /// Applies MIPS alignment masks (`SH & !1`, `SW & !3`, `SD & !7`, `SQ & !15`) to compute the
    /// exact written byte interval `[write_start, write_end)`, checks exact overlap against every
    /// compiled block `[ram_phys_start, ram_phys_end)` in the touched 256-byte granule(s), and
    /// leaves non-overlapping sibling blocks (and their `code_page_bitmap` bit & direct links)
    /// completely intact.
    pub fn invalidate_ram_range(&mut self, phys_addr: u32, write_width: u32) -> bool {
        let clamped_width = write_width.clamp(1, 16);
        let align_mask = match clamped_width {
            2 => !1u32,
            4 => !3u32,
            8 => !7u32,
            16 => !15u32,
            _ => !0u32,
        };
        let write_start = (phys_addr & 0x01FF_FFFF) & align_mask;
        let write_end = write_start.saturating_add(clamped_width);
        let g_start = write_start >> CODE_GRANULE_SHIFT;
        let g_end = write_end.saturating_sub(1) >> CODE_GRANULE_SHIFT;

        let mut overlapping = SmallVec::<[u32; 16]>::new();
        for granule in g_start..=g_end {
            let g = granule as usize;
            if g >= CODE_PAGE_BITMAP_WORDS * 64 {
                continue;
            }
            if (self.code_page_bitmap[g >> 6] & (1u64 << (g & 63))) == 0 {
                continue;
            }
            if let Some(pcs) = self.ram_granule_blocks.get(&granule) {
                for &pc in pcs {
                    if let Some(blk) = self.blocks.get(&pc) {
                        if let Some(b_start) = blk.ram_phys_addr {
                            if b_start < write_end
                                && write_start < blk.ram_phys_end
                                && !overlapping.contains(&pc)
                            {
                                overlapping.push(pc);
                            }
                        }
                    }
                }
            }
        }

        if overlapping.is_empty() {
            self.stats.smc_fastmem_false_hits = self.stats.smc_fastmem_false_hits.saturating_add(1);
            return false;
        }

        self.remove_blocks_exact(&overlapping);
        self.stats.smc_invalidations = self.stats.smc_invalidations.saturating_add(1);
        self.stats.smc_fastmem_inv = self.stats.smc_fastmem_inv.saturating_add(1);
        self.record_inv_page(write_start);
        true
    }

    /// Invalidate all compiled blocks overlapping physical 256-byte RDRAM granule `granule_idx`
    /// (`0..131_072`) from an inline fastmem SMC store hit, unlinking every live direct link.
    pub fn invalidate_ram_granule(&mut self, granule_idx: u32) -> bool {
        if self.invalidate_ram_granule_inner(granule_idx) {
            self.stats.smc_fastmem_inv = self.stats.smc_fastmem_inv.saturating_add(1);
            self.record_inv_page(granule_idx << CODE_GRANULE_SHIFT);
            true
        } else {
            false
        }
    }

    fn invalidate_ram_granule_inner(&mut self, granule_idx: u32) -> bool {
        let g = granule_idx as usize;
        if g >= CODE_PAGE_BITMAP_WORDS * 64 {
            return false;
        }
        let mask = 1u64 << (g & 63);
        if (self.code_page_bitmap[g >> 6] & mask) == 0 {
            return false;
        }
        if let Some(pcs) = self.ram_granule_blocks.get(&granule_idx).cloned() {
            self.remove_blocks_exact(&pcs);
            debug_assert!(
                !self.ram_granule_blocks.contains_key(&granule_idx)
                    && (self.code_page_bitmap[g >> 6] & mask) == 0,
                "full-granule invalidation must empty the granule and clear its bitmap bit"
            );
            self.stats.smc_invalidations = self.stats.smc_invalidations.saturating_add(1);
            return true;
        }
        self.code_page_bitmap[g >> 6] &= !mask;
        false
    }

    /// Invalidate all compiled blocks overlapping physical 256-byte RDRAM granule `granule_idx`
    /// (`0..131_072`) from a `Bus` or `DMAC` dirty-granule drain, unlinking every live direct link.
    pub fn invalidate_ram_granule_from_bus(&mut self, granule_idx: u32) -> bool {
        if self.invalidate_ram_granule_inner(granule_idx) {
            self.stats.smc_bus_dmac_inv = self.stats.smc_bus_dmac_inv.saturating_add(1);
            self.record_inv_page(granule_idx << CODE_GRANULE_SHIFT);
            true
        } else {
            false
        }
    }

    /// Look up the `(block_entry_pc, instr_pc)` that generated a registered fastmem `fault_rip`.
    #[inline]
    pub fn fault_site_origin(&self, fault_rip: usize) -> Option<(u32, u32)> {
        self.fault_site_origins.get(&fault_rip).copied()
    }

    /// Invalidate a single compiled block so it will be recompiled on next entry (strictly W^X
    /// promotion of hot MMIO/VU-memory instructions off the OS VEH trap path without RWX patching),
    /// unlinking any live direct callers pointing into it.
    pub fn invalidate_block(&mut self, entry_pc: u32) {
        self.remove_blocks_exact(&[entry_pc]);
        self.stats.veh_promote_inv = self.stats.veh_promote_inv.saturating_add(1);
        self.record_inv_page(entry_pc);
    }

    /// Drop every compiled block, clear L1 table, SMC bitmap, link tables, and fault table, and release slabs.
    pub fn invalidate_all(&mut self) {
        self.blocks.clear();
        self.l1_table.fill(L1BlockEntry::EMPTY);
        self.ram_granule_blocks.clear();
        self.code_page_bitmap.fill(0);
        self.fault_sites.clear();
        self.fault_site_origins.clear();
        self.outgoing_links.clear();
        self.incoming_links.clear();
        self.slabs.clear();
    }
}

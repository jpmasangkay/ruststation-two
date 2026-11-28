//! Bounded W^X Executable Code Cache, 256-Byte IOP RAM SMC Bitmap, L1 Direct-Mapped Block Table,
//! and Lazy Direct-Block Linking for the R3000A IOP Dynamic Recompiler (`IopJit`).
//!
//! Design invariants (strictly W^X, zero `RWX` pages ever):
//! - Uses [`ps2_common::DualMappedSlab`] (`2 MiB` slabs, capped at [`MAX_IOP_SLABS`] = `8 MiB`),
//!   falling back cleanly to `dynasmrt` `ExecutableBuffer` if dual-mapping is unavailable.
//! - Fixed heap-allocated `code_granule_bitmap: Box<[u64; 128]>` (`1 KiB` = `8,192` bits covering
//!   2 MiB IOP RAM in 256-byte granules) so `r14` stays stable across compilations.
//! - Fixed 4,096-entry direct-mapped L1 block lookup table (`64 KiB`, `#[repr(C)]`) reusing
//!   [`crate::cache::L1BlockEntry`].

use std::io;

use dynasmrt::cache_control::prepare_for_execution;
use dynasmrt::mmap::ExecutableBuffer;
use ps2_common::DualMappedSlab;
use ps2_core::bus::IOP_RAM_SIZE;
use rustc_hash::FxHashMap;
use smallvec::SmallVec;

use crate::cache::{L1BlockEntry, RelativeLinkSite, NOP5};

/// Size of each IOP W^X executable code slab (`2 MiB`).
pub const IOP_SLAB_SIZE_BYTES: usize = 2 * 1024 * 1024;
/// Maximum number of concurrent IOP code slabs (`8 x 2 MiB = 16 MiB` cap; fits full retail BIOS +
/// multiple IOP module reloads without cache resets).
pub const MAX_IOP_SLABS: usize = 8;
/// Log2 byte size of each IOP RAM SMC tracking granule (shared `ps2_common::SMC_GRANULE_SHIFT = 8`).
pub const IOP_CODE_GRANULE_SHIFT: u32 = ps2_common::SMC_GRANULE_SHIFT;
/// Number of 64-bit words in the 256-byte IOP RAM code-granule bitmap
/// (`128 * 64 = 8,192` granules = `2 MiB` IOP RAM; `1 KiB` fits in 16 L1d cache lines).
pub const IOP_CODE_BITMAP_WORDS: usize = 128;
/// Total 256-byte granules in 2 MiB IOP RAM.
const IOP_TOTAL_GRANULES: usize = IOP_CODE_BITMAP_WORDS * 64;
/// Direct-mapped L1 hot block cache entry count (must be a power of 2; `4096 * 16 = 64 KiB`).
pub const IOP_L1_ENTRIES: usize = 4096;
/// Index mask for `(entry_pc >> 2) & IOP_L1_MASK`.
pub const IOP_L1_MASK: usize = IOP_L1_ENTRIES - 1;
/// x86-64 `jmp rel32` opcode byte.
const JMP_REL32_OPCODE: u8 = 0xE9;

/// Runtime telemetry counters for [`IopCodeCache`] and `IopJit`.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct IopJitStats {
    pub blocks_compiled: u64,
    pub blocks_executed: u64,
    pub smc_invalidations: u64,
    pub cache_resets: u64,
    pub bytes_emitted: u64,
    pub links_patched: u64,
    pub links_unlinked: u64,
    /// Cumulative host wall time spent in `IopJit::compile_block` (populated only when enabled).
    pub compile_ns: u64,
}

/// Metadata for a single compiled R3000A basic block stored inside [`IopCodeCache`].
#[derive(Copy, Clone, Debug)]
pub struct CompiledIopBlock {
    /// Guest virtual address of the first instruction in this block.
    pub entry_pc: u32,
    /// Stable host pointer inside a W^X code slab.
    pub entry_ptr: *const u8,
    /// Worst-case IOP instruction count executed by this block.
    pub max_insns: u16,
    /// Starting physical byte offset in 2 MiB IOP RAM if compiled from IOP RAM (`None` for BIOS ROM).
    pub ram_phys_addr: Option<u32>,
    /// Byte length of guest code covered by this block (`insns * 4`).
    pub guest_byte_len: u16,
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

enum IopSlabBacking {
    DualMapped(DualMappedSlab),
    FlipWx(Option<ExecutableBuffer>),
}

struct IopCodeSlab {
    backing: IopSlabBacking,
    cursor: usize,
    base_addr: usize,
}

impl IopCodeSlab {
    fn try_new() -> io::Result<Self> {
        if let Ok(dual) = DualMappedSlab::try_new(IOP_SLAB_SIZE_BYTES) {
            let base_addr = dual.rx_base() as usize;
            return Ok(Self {
                backing: IopSlabBacking::DualMapped(dual),
                cursor: 0,
                base_addr,
            });
        }
        let buf = ExecutableBuffer::new(IOP_SLAB_SIZE_BYTES)?;
        Ok(Self {
            backing: IopSlabBacking::FlipWx(Some(buf)),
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
        self.aligned_cursor().saturating_add(len) <= IOP_SLAB_SIZE_BYTES
    }

    fn append(&mut self, code: &[u8]) -> io::Result<(usize, *const u8)> {
        let start = self.aligned_cursor();
        let end = start + code.len();
        debug_assert!(end <= IOP_SLAB_SIZE_BYTES);

        match &mut self.backing {
            IopSlabBacking::DualMapped(dual) => {
                dual.write_at(start, code);
                let entry_ptr = dual.rx_base().wrapping_add(start);
                self.cursor = end;
                Ok((start, entry_ptr))
            }
            IopSlabBacking::FlipWx(slot) => {
                let exec = slot
                    .take()
                    .ok_or_else(|| io::Error::other("IopCodeSlab buffer missing"))?;
                let mut writable = exec.make_mut()?;
                writable.set_len(end);
                let new_base = writable.as_ptr() as usize;
                if self.base_addr == 0 {
                    self.base_addr = new_base;
                }
                writable[start..end].copy_from_slice(code);
                let exec = writable.make_exec()?;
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
        matches!(self.backing, IopSlabBacking::DualMapped(_))
    }

    #[inline]
    fn write_link_fresh(&mut self, offset: usize, bytes: &[u8]) -> bool {
        match &mut self.backing {
            IopSlabBacking::DualMapped(dual) => {
                dual.write_at(offset, bytes);
                true
            }
            IopSlabBacking::FlipWx(_) => false,
        }
    }

    #[inline]
    fn patch_at(&mut self, offset: usize, bytes: &[u8]) -> bool {
        match &mut self.backing {
            IopSlabBacking::DualMapped(dual) => {
                dual.patch_at_deferred(offset, bytes);
                true
            }
            IopSlabBacking::FlipWx(_) => false,
        }
    }

    #[inline]
    fn flush_icache_if_dirty(&mut self) {
        if let IopSlabBacking::DualMapped(dual) = &mut self.backing {
            dual.flush_icache_if_dirty();
        }
    }
}

/// Manages W^X native code slabs, 256-byte IOP RAM SMC tracking, L1 lookup table, and direct links.
pub struct IopCodeCache {
    slabs: Vec<IopCodeSlab>,
    blocks: FxHashMap<u32, CompiledIopBlock>,
    l1_table: Box<[L1BlockEntry; IOP_L1_ENTRIES]>,
    granule_blocks: Vec<SmallVec<[u32; 4]>>,
    code_granule_bitmap: Box<[u64; IOP_CODE_BITMAP_WORDS]>,
    outgoing_links: FxHashMap<u32, SmallVec<[LinkSite; 2]>>,
    incoming_links: FxHashMap<u32, SmallVec<[IncomingLink; 4]>>,
    icache_dirty_mask: u32,
    pub stats: IopJitStats,
}

impl Default for IopCodeCache {
    fn default() -> Self {
        Self::new()
    }
}

impl IopCodeCache {
    #[must_use]
    pub fn new() -> Self {
        Self {
            slabs: Vec::with_capacity(MAX_IOP_SLABS),
            blocks: FxHashMap::default(),
            l1_table: Box::new([L1BlockEntry::EMPTY; IOP_L1_ENTRIES]),
            granule_blocks: vec![SmallVec::new(); IOP_TOTAL_GRANULES],
            code_granule_bitmap: Box::new([0u64; IOP_CODE_BITMAP_WORDS]),
            outgoing_links: FxHashMap::default(),
            incoming_links: FxHashMap::default(),
            icache_dirty_mask: 0,
            stats: IopJitStats::default(),
        }
    }

    #[inline(always)]
    pub fn code_granule_bitmap_ptr(&self) -> *const u64 {
        self.code_granule_bitmap.as_ptr()
    }

    #[inline(always)]
    pub fn l1_table_ptr(&self) -> *const L1BlockEntry {
        self.l1_table.as_ptr()
    }

    #[inline(always)]
    const fn l1_slot(pc: u32) -> usize {
        ((pc >> 2) as usize) & IOP_L1_MASK
    }

    #[inline(always)]
    fn install_l1(&mut self, block: CompiledIopBlock) {
        let slot = Self::l1_slot(block.entry_pc);
        self.l1_table[slot] = L1BlockEntry {
            entry_pc: block.entry_pc,
            max_insns: block.max_insns,
            _pad: 0,
            entry_ptr: block.entry_ptr,
        };
    }

    #[inline(always)]
    fn evict_l1(&mut self, entry_pc: u32) {
        let slot = Self::l1_slot(entry_pc);
        if self.l1_table[slot].entry_pc == entry_pc {
            self.l1_table[slot] = L1BlockEntry::EMPTY;
        }
    }

    #[inline]
    pub fn lookup_and_fill_l1(&mut self, pc: u32) -> Option<CompiledIopBlock> {
        let block = *self.blocks.get(&pc)?;
        self.install_l1(block);
        Some(block)
    }

    /// Flush any deferred Windows I-cache patches once before entering native IOP JIT execution.
    #[inline]
    pub fn flush_dirty_icache(&mut self) {
        let mut mask = self.icache_dirty_mask;
        if mask == 0 {
            return;
        }
        self.icache_dirty_mask = 0;
        while mask != 0 {
            let idx = mask.trailing_zeros() as usize;
            if let Some(slab) = self.slabs.get_mut(idx) {
                slab.flush_icache_if_dirty();
            }
            mask &= mask - 1;
        }
    }

    #[inline]
    fn encode_jmp_rel32(patch_rx: usize, target_rx: usize) -> Option<[u8; 5]> {
        let next_rip = patch_rx.checked_add(5)?;
        let delta = (target_rx as isize).checked_sub(next_rip as isize)?;
        let rel32 = i32::try_from(delta).ok()?;
        let le = rel32.to_le_bytes();
        Some([JMP_REL32_OPCODE, le[0], le[1], le[2], le[3]])
    }

    fn patch_link_site(&mut self, source_pc: u32, site: LinkSite, target_rx: usize, fresh: bool) {
        let Some(bytes) = Self::encode_jmp_rel32(site.patch_rx, target_rx) else {
            return;
        };
        let slab_idx = usize::from(site.slab_idx);
        let Some(slab) = self.slabs.get_mut(slab_idx) else {
            return;
        };
        let patched = if fresh {
            slab.write_link_fresh(site.patch_offset as usize, &bytes)
        } else {
            slab.patch_at(site.patch_offset as usize, &bytes)
        };
        if patched {
            if !fresh {
                self.icache_dirty_mask |= 1u32 << slab_idx;
            }
            self.incoming_links
                .entry(site.target_pc)
                .or_default()
                .push(IncomingLink {
                    source_pc,
                    slab_idx: site.slab_idx,
                    patch_offset: site.patch_offset,
                    patch_rx: site.patch_rx,
                });
            self.stats.links_patched += 1;
        }
    }

    /// Lazily patch an existing outgoing direct-link slot from `source_pc` to `target_pc` once
    /// the edge executes for a second time.
    pub fn try_link_existing(&mut self, source_pc: u32, target_pc: u32) -> bool {
        let Some(&target_block) = self.blocks.get(&target_pc) else {
            return false;
        };
        let target_rx = target_block.entry_ptr as usize;
        let site = self
            .outgoing_links
            .get(&source_pc)
            .and_then(|sites| sites.iter().find(|s| s.target_pc == target_pc).copied());
        let Some(site) = site else {
            return false;
        };
        let already_linked = self.incoming_links.get(&target_pc).is_some_and(|inc| {
            inc.iter()
                .any(|l| l.source_pc == source_pc && l.patch_rx == site.patch_rx)
        });
        if already_linked {
            return false;
        }
        self.patch_link_site(source_pc, site, target_rx, false);
        true
    }

    fn unlink_incoming(&mut self, target_pc: u32) {
        let Some(incoming) = self.incoming_links.remove(&target_pc) else {
            return;
        };
        for link in incoming {
            let slab_idx = usize::from(link.slab_idx);
            if let Some(slab) = self.slabs.get_mut(slab_idx) {
                if slab.patch_at(link.patch_offset as usize, &NOP5) {
                    self.icache_dirty_mask |= 1u32 << slab_idx;
                    self.stats.links_unlinked += 1;
                }
            }
        }
    }

    /// Insert a newly assembled IOP block into the active W^X slab.
    pub fn insert_block(
        &mut self,
        entry_pc: u32,
        ram_phys_addr: Option<u32>,
        guest_byte_len: u16,
        max_insns: u16,
        code: &[u8],
        link_sites: &[RelativeLinkSite],
    ) -> io::Result<CompiledIopBlock> {
        debug_assert!(code.len() <= IOP_SLAB_SIZE_BYTES);

        if self.blocks.contains_key(&entry_pc) {
            self.unlink_incoming(entry_pc);
            self.outgoing_links.remove(&entry_pc);
            self.evict_l1(entry_pc);
        }

        let need_new_slab = self.slabs.last().is_none_or(|s| !s.has_room(code.len()));
        if need_new_slab {
            if self.slabs.len() >= MAX_IOP_SLABS {
                self.invalidate_all();
                self.stats.cache_resets += 1;
            }
            self.slabs.push(IopCodeSlab::try_new()?);
        }

        let slab_idx = self.slabs.len() - 1;
        let slab = &mut self.slabs[slab_idx];
        let is_dual = slab.is_dual_mapped();
        let (block_offset, entry_ptr) = slab.append(code)?;
        let entry_rx = entry_ptr as usize;

        let block = CompiledIopBlock {
            entry_pc,
            entry_ptr,
            max_insns,
            ram_phys_addr,
            guest_byte_len,
        };
        self.blocks.insert(entry_pc, block);
        self.install_l1(block);

        if let Some(phys) = ram_phys_addr {
            let len = usize::from(guest_byte_len).max(4);
            let mut off = 0usize;
            while off < len {
                let g = (((phys as usize).wrapping_add(off)) & (IOP_RAM_SIZE - 1))
                    >> IOP_CODE_GRANULE_SHIFT;
                let list = &mut self.granule_blocks[g];
                if !list.contains(&entry_pc) {
                    list.push(entry_pc);
                }
                self.code_granule_bitmap[g >> 6] |= 1u64 << (g & 63);
                off += 1 << IOP_CODE_GRANULE_SHIFT;
            }
            let last_g = (((phys as usize).wrapping_add(len - 1)) & (IOP_RAM_SIZE - 1))
                >> IOP_CODE_GRANULE_SHIFT;
            let list = &mut self.granule_blocks[last_g];
            if !list.contains(&entry_pc) {
                list.push(entry_pc);
            }
            self.code_granule_bitmap[last_g >> 6] |= 1u64 << (last_g & 63);
        }

        if is_dual && !link_sites.is_empty() {
            let mut recorded: SmallVec<[LinkSite; 2]> = SmallVec::with_capacity(link_sites.len());
            for rel in link_sites {
                let site = LinkSite {
                    slab_idx: slab_idx as u8,
                    patch_offset: (block_offset + rel.patch_offset) as u32,
                    patch_rx: entry_rx + rel.patch_offset,
                    target_pc: rel.target_pc,
                };
                recorded.push(site);
            }
            for &site in &recorded {
                if let Some(&target_block) = self.blocks.get(&site.target_pc) {
                    self.patch_link_site(entry_pc, site, target_block.entry_ptr as usize, true);
                }
            }
            self.outgoing_links.insert(entry_pc, recorded);
        }

        self.stats.blocks_compiled += 1;
        self.stats.bytes_emitted += code.len() as u64;
        Ok(block)
    }

    /// Invalidate every compiled block covering the 256-byte IOP RAM granule `granule_idx` (`0..8192`).
    pub fn invalidate_iop_granule(&mut self, granule_idx: u32) -> usize {
        let g = (granule_idx as usize) & (IOP_TOTAL_GRANULES - 1);
        if self.granule_blocks[g].is_empty() {
            self.code_granule_bitmap[g >> 6] &= !(1u64 << (g & 63));
            return 0;
        }

        let pcs = std::mem::take(&mut self.granule_blocks[g]);
        self.code_granule_bitmap[g >> 6] &= !(1u64 << (g & 63));
        let count = pcs.len();
        for pc in pcs {
            self.unlink_incoming(pc);
            self.outgoing_links.remove(&pc);
            self.evict_l1(pc);
            self.blocks.remove(&pc);
        }
        self.stats.smc_invalidations += 1;
        count
    }

    /// Flush all compiled blocks, slabs, L1 entries, direct links, and SMC bitmap bits.
    pub fn invalidate_all(&mut self) {
        self.slabs.clear();
        self.blocks.clear();
        self.l1_table.fill(L1BlockEntry::EMPTY);
        self.outgoing_links.clear();
        self.incoming_links.clear();
        self.icache_dirty_mask = 0;
        for list in &mut self.granule_blocks {
            list.clear();
        }
        self.code_granule_bitmap.fill(0);
    }
}

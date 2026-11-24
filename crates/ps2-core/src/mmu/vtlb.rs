//! Software 4 KB Virtual-to-Physical Page Table (`vtlb`).
//!
//! Primary source references:
//! - `ps2tek` (`https://psi-rockin.github.io/ps2tek/#memorymap` & `https://psi-rockin.github.io/ps2tek/#eecop0memorymanagement`):
//!   * `KSEG0` (`0x8000_0000..=0x9FFF_FFFF`) and `KSEG1` (`0xA000_0000..=0xBFFF_FFFF`) are
//!     architecturally unmapped segments where `paddr = vaddr & 0x1FFF_FFFF`.
//!   * `KUSEG` (`0x0000_0000..=0x7FFF_FFFF`) is TLB-mapped.
//! - `ps2autotests` (`tests/memory/ee/default.cpp`):
//!   * Verifies that the default PS2 kernel TLB layout mirrors 32 MB Main RDRAM at
//!     `0x0000_0000..=0x01FF_FFFF` (Cached), `0x2000_0000..=0x21FF_FFFF` (Uncached),
//!     and `0x3010_0000..=0x31FF_FFFF` (Uncached Accelerated / UCAB), and maps the 16 KB
//!     Scratchpad SRAM at `0x7000_0000..=0x7000_3FFF` via `EntryLo0.S = 1`.

use ps2_common::vmem::{GUEST_PAGE_MASK, GUEST_PAGE_SHIFT, GUEST_PAGE_SIZE, VTLB_PAGE_COUNT};

use super::tlb::TlbEntry;

/// Backing target region for a 4 KB virtual page in [`Vtlb`].
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum VtlbTarget {
    /// Unmapped virtual page (access triggers TLB Invalid / Refill or returns 0 on open bus).
    Unmapped = 0,
    /// 32 MB Main RDRAM (`0x0000_0000..=0x01FF_FFFF`).
    Ram = 1,
    /// 16 KB Scratchpad SRAM (`0x7000_0000..=0x7000_3FFF`).
    Scratchpad = 2,
    /// 4 MB System BIOS ROM (`0x1FC0_0000..=0x1FFF_FFFF`).
    Bios = 3,
    /// 2 MB IOP Main RAM mirror (`0x1C00_0000..=0x1C1F_FFFF`).
    IopRam = 4,
    /// 64 KB VU0/VU1 Micro and Data memory window (`0x1100_0000..=0x1100_FFFF`).
    VuMem = 5,
    /// Memory-Mapped I/O registers (`0x1000_0000..=0x1000_FFFF`, `0x1200_0000..=0x1200_1FFF`, etc.).
    Mmio = 6,
}

/// Compact 32-bit `vtlb` page descriptor.
///
/// Layout:
/// - Bits `31..28`: [`VtlbTarget`] discriminant (`0..=6`).
/// - Bits `27..0`: Page-aligned physical or backing buffer offset (`offset & 0x0FFF_F000`, or full
///   29-bit physical page base for `Mmio` since EE physical addresses fit in 29 bits: `0x0000_0000..=0x1FFF_FFFF`
///   where `bits 11..0` are zero, so we store `paddr >> 4` in `bits 27..0`!).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct VtlbEntry(u32);

impl VtlbEntry {
    pub const UNMAPPED: Self = Self(0);

    /// Construct a `VtlbEntry` from a [`VtlbTarget`] and a 4 KB-aligned offset (`bits 11..0` must be 0).
    #[inline(always)]
    pub const fn new(target: VtlbTarget, page_aligned_offset: u32) -> Self {
        let tag = (target as u32) << 28;
        let encoded_page = (page_aligned_offset >> 4) & 0x0FFF_FFFF;
        Self(tag | encoded_page)
    }

    /// Classify a 29-bit physical address (`0x0000_0000..=0x1FFF_FFFF`) into its [`VtlbEntry`].
    ///
    /// Reference: `ps2tek` ("EE Memory Map").
    #[inline]
    pub const fn from_physical_page(paddr: u32) -> Self {
        let ppage = paddr & 0x1FFF_F000;
        match ppage {
            0x0000_0000..=0x01FF_F000 => Self::new(VtlbTarget::Ram, ppage & 0x01FF_F000),
            0x1000_0000..=0x1000_F000 => Self::new(VtlbTarget::Mmio, ppage),
            0x1100_0000..=0x1100_F000 => Self::new(VtlbTarget::VuMem, ppage & 0x0000_F000),
            0x1200_0000..=0x1200_1000 => Self::new(VtlbTarget::Mmio, ppage),
            0x1C00_0000..=0x1C1F_F000 => Self::new(VtlbTarget::IopRam, ppage & 0x001F_F000),
            0x1FC0_0000..=0x1FFF_F000 => Self::new(VtlbTarget::Bios, ppage & 0x003F_F000),
            // Other physical I/O pages (e.g. CDVD/DEV9/BIOS ROM1/ROM2 probes at 0x1E00_0000+)
            // route to the MMIO dispatcher so open-bus / stub reads are logged cleanly.
            _ => Self::new(VtlbTarget::Mmio, ppage),
        }
    }

    /// Extract the [`VtlbTarget`] of this page.
    #[inline(always)]
    pub const fn target(self) -> VtlbTarget {
        match self.0 >> 28 {
            1 => VtlbTarget::Ram,
            2 => VtlbTarget::Scratchpad,
            3 => VtlbTarget::Bios,
            4 => VtlbTarget::IopRam,
            5 => VtlbTarget::VuMem,
            6 => VtlbTarget::Mmio,
            _ => VtlbTarget::Unmapped,
        }
    }

    /// Extract the 4 KB-aligned base offset (`0x0000_0000..=0xFFFF_F000`).
    #[inline(always)]
    pub const fn page_base_offset(self) -> u32 {
        (self.0 & 0x0FFF_FFFF) << 4
    }
}

/// Result of translating a 32-bit guest virtual address through [`Vtlb`].
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct TranslatedAddr {
    pub target: VtlbTarget,
    pub offset: u32,
}

/// 1,048,576-entry software page table covering the 4 GB EE virtual address space in 4 KB pages.
pub struct Vtlb {
    entries: Box<[VtlbEntry]>,
    /// Set if any dynamic TLB write (`map_tlb_entry` / `unmap_tlb_entry`) remaps or unmaps a page
    /// in the default-RAM fast-path segments (`(vaddr & 0x5E00_0000) == 0`, i.e., `0x0000_0000`,
    /// `0x2000_0000`, `0x8000_0000`, `0xA000_0000`) to a non-[`VtlbTarget::Ram`] target.
    has_low_non_ram_mapping: bool,
    /// Number of 4 KB pages inside the fixed `KUSEG` fastmem windows (`0x0000_0000..0x0200_0000`,
    /// `0x1FC0_0000..0x2000_0000`, `0x2000_0000..0x2200_0000`, `0x3000_0000..0x3200_0000`,
    /// `0x7000_0000..0x7000_4000`) whose active `vtlb` entry currently diverges from the fixed
    /// [`ps2_common::FastmemArena`] host mapping.
    ///
    /// Retail PS2 BIOSes install standard identity `TLBWI` entries that keep this counter at `0`,
    /// allowing JIT fastmem to stay active during `OSDSYS` and retail games while automatically
    /// routing custom remappings/unmappings through software `vtlb`.
    fastmem_divergent_pages: u32,
    /// Monotonic counter incremented whenever any `vtlb` page slot changes value.
    tlb_epoch: u64,
}

impl Default for Vtlb {
    fn default() -> Self {
        Self::new()
    }
}

impl Vtlb {
    /// Allocate and initialize the 4 GB software `vtlb` with the default PS2 segment mappings.
    pub fn new() -> Self {
        let mut vtlb = Self {
            entries: vec![VtlbEntry::UNMAPPED; VTLB_PAGE_COUNT].into_boxed_slice(),
            has_low_non_ram_mapping: false,
            fastmem_divergent_pages: 0,
            tlb_epoch: 0,
        };
        vtlb.reset_default_mappings();
        vtlb
    }

    /// Returns `true` if any page matching `(vaddr & 0x5E00_0000) == 0` has been remapped away
    /// from [`VtlbTarget::Ram`] via a dynamic TLB update.
    #[inline(always)]
    pub const fn has_low_non_ram_mapping(&self) -> bool {
        self.has_low_non_ram_mapping
    }

    /// Number of 4 KB `KUSEG` fastmem-window pages whose active `vtlb` entry diverges from the
    /// fixed [`ps2_common::FastmemArena`] mapping (`0` means fastmem is 100% coherent with `vtlb`).
    #[inline(always)]
    pub const fn fastmem_divergent_pages(&self) -> u32 {
        self.fastmem_divergent_pages
    }

    /// Monotonic generation counter incremented whenever a dynamic TLB write mutates any `vtlb` slot.
    #[inline(always)]
    pub const fn tlb_epoch(&self) -> u64 {
        self.tlb_epoch
    }

    /// Collect up to `max_ranges` contiguous `[start_vaddr, end_vaddr_exclusive)` ranges inside the
    /// `KUSEG` fastmem windows that currently diverge from [`Self::expected_fastmem_entry`].
    pub fn divergent_fastmem_ranges(&self, max_ranges: usize) -> Vec<(u32, u32)> {
        if self.fastmem_divergent_pages == 0 || max_ranges == 0 {
            return Vec::new();
        }
        const WINDOWS: [(usize, usize); 5] = [
            (0x00080, 0x02000),
            (0x1FC00, 0x20000),
            (0x20080, 0x22000),
            (0x30100, 0x32000),
            (0x70000, 0x70004),
        ];
        let mut out = Vec::new();
        for &(start, end) in &WINDOWS {
            let mut run_start: Option<usize> = None;
            for page in start..end {
                let div =
                    Self::expected_fastmem_entry(page).is_some_and(|exp| self.entries[page] != exp);
                match (run_start, div) {
                    (None, true) => run_start = Some(page),
                    (Some(s), false) => {
                        out.push((
                            (s << GUEST_PAGE_SHIFT) as u32,
                            (page << GUEST_PAGE_SHIFT) as u32,
                        ));
                        run_start = None;
                        if out.len() >= max_ranges {
                            return out;
                        }
                    }
                    _ => {}
                }
            }
            if let Some(s) = run_start {
                out.push((
                    (s << GUEST_PAGE_SHIFT) as u32,
                    (end << GUEST_PAGE_SHIFT) as u32,
                ));
                if out.len() >= max_ranges {
                    return out;
                }
            }
        }
        out
    }

    /// Expected [`VtlbEntry`] for 4 KB `KUSEG` pages mapped inside [`ps2_common::FastmemArena`].
    ///
    /// Matches the real PS2 EE kernel `InitTLB` `KUSEG` layout (`[0x0008_0000..0x0200_0000)`,
    /// `[0x1FC0_0000..0x2000_0000)`, `[0x2008_0000..0x2200_0000)`, `[0x3010_0000..0x3200_0000)`,
    /// `[0x7000_0000..0x7000_4000)`). Kernel-reserved low `KUSEG` windows (`0x0000_0000..0x0008_0000`,
    /// `0x2000_0000..0x2008_0000`, `0x3000_0000..0x3010_0000`) and all other virtual pages stay
    /// `PAGE_NOACCESS` / `PROT_NONE` in `FastmemArena` so accesses trap cleanly to `vtlb` without
    /// disabling fastmem across retail BIOSes.
    #[inline(always)]
    const fn expected_fastmem_entry(page_idx: usize) -> Option<VtlbEntry> {
        match page_idx {
            0x00080..=0x01FFF => Some(VtlbEntry::new(
                VtlbTarget::Ram,
                (page_idx << GUEST_PAGE_SHIFT) as u32,
            )),
            0x1FC00..=0x1FFFF => Some(VtlbEntry::new(
                VtlbTarget::Bios,
                ((page_idx - 0x1FC00) << GUEST_PAGE_SHIFT) as u32,
            )),
            0x20080..=0x21FFF => Some(VtlbEntry::new(
                VtlbTarget::Ram,
                ((page_idx - 0x20000) << GUEST_PAGE_SHIFT) as u32,
            )),
            0x30100..=0x31FFF => Some(VtlbEntry::new(
                VtlbTarget::Ram,
                ((page_idx - 0x30000) << GUEST_PAGE_SHIFT) as u32,
            )),
            0x70000..=0x70003 => Some(VtlbEntry::new(
                VtlbTarget::Scratchpad,
                ((page_idx - 0x70000) << GUEST_PAGE_SHIFT) as u32,
            )),
            _ => None,
        }
    }

    /// Update a single `KUSEG` `vtlb` page slot, maintaining `fastmem_divergent_pages`,
    /// `has_low_non_ram_mapping`, and `tlb_epoch`.
    #[inline]
    fn write_slot(&mut self, page_idx: usize, new_entry: VtlbEntry) {
        let Some(slot) = self.entries.get_mut(page_idx) else {
            return;
        };
        let old_entry = *slot;
        if old_entry == new_entry {
            return;
        }
        *slot = new_entry;
        self.tlb_epoch = self.tlb_epoch.wrapping_add(1);
        if let Some(expected) = Self::expected_fastmem_entry(page_idx) {
            let was_divergent = old_entry != expected;
            let is_divergent = new_entry != expected;
            if !was_divergent && is_divergent {
                self.fastmem_divergent_pages = self.fastmem_divergent_pages.saturating_add(1);
            } else if was_divergent && !is_divergent {
                self.fastmem_divergent_pages = self.fastmem_divergent_pages.saturating_sub(1);
            }
        }
        if new_entry.target() != VtlbTarget::Ram
            && (((page_idx as u32) << GUEST_PAGE_SHIFT) & 0x5E00_0000) == 0
        {
            self.has_low_non_ram_mapping = true;
        }
    }

    /// Populate hardware `KSEG0`/`KSEG1` mappings and default `KUSEG` mirrors (`ps2tek`).
    pub fn reset_default_mappings(&mut self) {
        self.entries.fill(VtlbEntry::UNMAPPED);
        self.has_low_non_ram_mapping = false;
        self.fastmem_divergent_pages = 0;

        // 1. Architecturally unmapped KSEG0 (0x8000_0000..=0x9FFF_FFFF) and KSEG1 (0xA000_0000..=0xBFFF_FFFF).
        let kseg_pages = 0x2000_0000usize >> GUEST_PAGE_SHIFT; // 131,072 pages per 512 MB segment
        for page_idx in 0..kseg_pages {
            let paddr = (page_idx << GUEST_PAGE_SHIFT) as u32;
            let entry = VtlbEntry::from_physical_page(paddr);
            self.entries[(0x8000_0000usize >> GUEST_PAGE_SHIFT) + page_idx] = entry;
            self.entries[(0xA000_0000usize >> GUEST_PAGE_SHIFT) + page_idx] = entry;
        }

        // 2. Default KUSEG mappings (ps2tek "EE Memory Map"):
        // - 0x0000_0000..=0x01FF_FFFF: 32 MB Main RDRAM (Cached)
        // - 0x2000_0000..=0x21FF_FFFF: 32 MB Main RDRAM (Uncached)
        // - 0x3000_0000..=0x31FF_FFFF: 32 MB Main RDRAM (Uncached Accelerated / UCAB, e.g. 0x3010_0000+)
        let ram_pages = (32 * 1024 * 1024) >> GUEST_PAGE_SHIFT; // 8,192 pages
        for page_idx in 0..ram_pages {
            let offset = (page_idx << GUEST_PAGE_SHIFT) as u32;
            let entry = VtlbEntry::new(VtlbTarget::Ram, offset);
            self.entries[page_idx] = entry;
            self.entries[(0x2000_0000usize >> GUEST_PAGE_SHIFT) + page_idx] = entry;
            self.entries[(0x3000_0000usize >> GUEST_PAGE_SHIFT) + page_idx] = entry;
        }

        // - 0x1000_0000..=0x1FFF_FFFF: Default kernel identity mapping of physical I/O, VU Mem, GS, IOP RAM, BIOS.
        let io_pages = 0x1000_0000usize >> GUEST_PAGE_SHIFT;
        for page_idx in 0..io_pages {
            let paddr = 0x1000_0000u32 + ((page_idx << GUEST_PAGE_SHIFT) as u32);
            self.entries[(0x1000_0000usize >> GUEST_PAGE_SHIFT) + page_idx] =
                VtlbEntry::from_physical_page(paddr);
        }

        // - 0x7000_0000..=0x7000_3FFF: 16 KB Scratchpad SRAM (4 x 4 KB pages).
        for page_idx in 0..4usize {
            let offset = (page_idx << GUEST_PAGE_SHIFT) as u32;
            self.entries[(0x7000_0000usize >> GUEST_PAGE_SHIFT) + page_idx] =
                VtlbEntry::new(VtlbTarget::Scratchpad, offset);
        }
    }

    /// Translate a 32-bit guest virtual address in $O(1)$ via a single table lookup.
    #[inline(always)]
    pub fn translate(&self, vaddr: u32) -> TranslatedAddr {
        let entry = self.entries[(vaddr >> GUEST_PAGE_SHIFT) as usize];
        TranslatedAddr {
            target: entry.target(),
            offset: entry.page_base_offset() | (vaddr & GUEST_PAGE_MASK),
        }
    }

    /// Apply a COP0 [`TlbEntry`] (on `TLBWI` or `TLBWR`) to the software `vtlb` page table.
    ///
    /// Reference: `ps2tek` ("EE COP0 -> TLB"):
    /// - If `EntryLo0` bit 31 (`S` Scratchpad bit) is set, maps 16 KB (4 pages) at `even_vbase`
    ///   to [`VtlbTarget::Scratchpad`].
    /// - Otherwise maps `page_size_bytes()` for the Even page (`EntryLo0`) and Odd page (`EntryLo1`).
    pub fn map_tlb_entry(&mut self, entry: &TlbEntry) {
        let even_vbase = entry.even_vbase();
        if entry.is_scratchpad() {
            let start_page = (even_vbase >> GUEST_PAGE_SHIFT) as usize;
            for i in 0..4usize {
                let page_idx = start_page.wrapping_add(i);
                if (0x80000..0xC0000).contains(&page_idx) {
                    continue;
                }
                self.write_slot(
                    page_idx,
                    VtlbEntry::new(VtlbTarget::Scratchpad, (i << GUEST_PAGE_SHIFT) as u32),
                );
            }
            return;
        }

        let page_size = entry.page_size_bytes();
        let subpages = (page_size as usize) / GUEST_PAGE_SIZE;

        // Even page range
        let even_start_page = (even_vbase >> GUEST_PAGE_SHIFT) as usize;
        let even_pbase = entry.even_paddr();
        for i in 0..subpages {
            let page_idx = even_start_page.wrapping_add(i);
            // Do not overwrite hardware-unmapped KSEG0/KSEG1 (0x8000_0000..=0xBFFF_FFFF).
            if (0x80000..0xC0000).contains(&page_idx) {
                continue;
            }
            let mapped = if entry.even_valid() {
                let paddr = even_pbase.wrapping_add((i << GUEST_PAGE_SHIFT) as u32);
                VtlbEntry::from_physical_page(paddr)
            } else {
                VtlbEntry::UNMAPPED
            };
            self.write_slot(page_idx, mapped);
        }

        // Odd page range
        let odd_vbase = entry.odd_vbase();
        let odd_start_page = (odd_vbase >> GUEST_PAGE_SHIFT) as usize;
        let odd_pbase = entry.odd_paddr();
        for i in 0..subpages {
            let page_idx = odd_start_page.wrapping_add(i);
            if (0x80000..0xC0000).contains(&page_idx) {
                continue;
            }
            let mapped = if entry.odd_valid() {
                let paddr = odd_pbase.wrapping_add((i << GUEST_PAGE_SHIFT) as u32);
                VtlbEntry::from_physical_page(paddr)
            } else {
                VtlbEntry::UNMAPPED
            };
            self.write_slot(page_idx, mapped);
        }
    }

    /// Clear all virtual pages mapped by a displaced COP0 [`TlbEntry`] (called before overwriting
    /// a TLB slot on `TLBWI`/`TLBWR` so stale pages never remain accessible in `vtlb`).
    ///
    /// Only clears pages that were actually valid (or scratchpad) on `entry`, preserving
    /// hardware-unmapped `KSEG0`/`KSEG1` (`0x8000_0000..=0xBFFF_FFFF`) and leaving default
    /// bootstrap mappings intact when overwriting an uninitialized all-zero TLB slot.
    pub fn unmap_tlb_entry(&mut self, entry: &TlbEntry) {
        let even_vbase = entry.even_vbase();
        if entry.is_scratchpad() {
            let start_page = (even_vbase >> GUEST_PAGE_SHIFT) as usize;
            for i in 0..4usize {
                let page_idx = start_page.wrapping_add(i);
                if (0x80000..0xC0000).contains(&page_idx) {
                    continue;
                }
                self.write_slot(page_idx, VtlbEntry::UNMAPPED);
            }
            return;
        }

        let subpages = (entry.page_size_bytes() as usize) / GUEST_PAGE_SIZE;
        if entry.even_valid() {
            let even_start_page = (even_vbase >> GUEST_PAGE_SHIFT) as usize;
            for i in 0..subpages {
                let page_idx = even_start_page.wrapping_add(i);
                if (0x80000..0xC0000).contains(&page_idx) {
                    continue;
                }
                self.write_slot(page_idx, VtlbEntry::UNMAPPED);
            }
        }
        if entry.odd_valid() {
            let odd_start_page = (entry.odd_vbase() >> GUEST_PAGE_SHIFT) as usize;
            for i in 0..subpages {
                let page_idx = odd_start_page.wrapping_add(i);
                if (0x80000..0xC0000).contains(&page_idx) {
                    continue;
                }
                self.write_slot(page_idx, VtlbEntry::UNMAPPED);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vtlb_default_mappings_cover_kuseg_ucab_kseg_and_scratchpad() {
        let vtlb = Vtlb::new();

        // KUSEG cached, KUSEG uncached (0x2000_0000), KUSEG UCAB (0x3010_0000), KSEG0, KSEG1 -> RAM
        assert_eq!(
            vtlb.translate(0x0010_1234),
            TranslatedAddr {
                target: VtlbTarget::Ram,
                offset: 0x0010_1234
            }
        );
        assert_eq!(
            vtlb.translate(0x2010_1234),
            TranslatedAddr {
                target: VtlbTarget::Ram,
                offset: 0x0010_1234
            }
        );
        assert_eq!(
            vtlb.translate(0x3010_1234),
            TranslatedAddr {
                target: VtlbTarget::Ram,
                offset: 0x0010_1234
            }
        );
        assert_eq!(
            vtlb.translate(0x8010_1234),
            TranslatedAddr {
                target: VtlbTarget::Ram,
                offset: 0x0010_1234
            }
        );
        assert_eq!(
            vtlb.translate(0xA010_1234),
            TranslatedAddr {
                target: VtlbTarget::Ram,
                offset: 0x0010_1234
            }
        );

        // Scratchpad (0x7000_0000..=0x7000_3FFF)
        assert_eq!(
            vtlb.translate(0x7000_2ABC),
            TranslatedAddr {
                target: VtlbTarget::Scratchpad,
                offset: 0x2ABC
            }
        );

        // Reset Vector in KSEG1 (0xBFC0_0000 -> BIOS offset 0)
        assert_eq!(
            vtlb.translate(0xBFC0_0000),
            TranslatedAddr {
                target: VtlbTarget::Bios,
                offset: 0
            }
        );

        // GS Privileged CSR register (0x1200_1000)
        assert_eq!(
            vtlb.translate(0x1200_1000),
            TranslatedAddr {
                target: VtlbTarget::Mmio,
                offset: 0x1200_1000
            }
        );
    }

    #[test]
    fn vtlb_dynamic_tlb_entry_remapping() {
        let mut vtlb = Vtlb::new();

        // Map virtual 0x4000_0000 (even 4 KB page) to physical RAM 0x0050_0000,
        // and virtual 0x4000_1000 (odd 4 KB page) to physical RAM 0x0060_0000.
        let entry = TlbEntry {
            page_mask: 0x0000_0000,             // 4 KB pages
            entry_hi: 0x4000_0000,              // VPN2 = 0x4000_0000 >> 13
            entry_lo0: (0x00500 << 6) | 0b0111, // PFN0 = 0x500, D=1, V=1, G=1
            entry_lo1: (0x00600 << 6) | 0b0111, // PFN1 = 0x600, D=1, V=1, G=1
        };
        vtlb.map_tlb_entry(&entry);

        assert_eq!(
            vtlb.translate(0x4000_0120),
            TranslatedAddr {
                target: VtlbTarget::Ram,
                offset: 0x0050_0120
            }
        );
        assert_eq!(
            vtlb.translate(0x4000_1340),
            TranslatedAddr {
                target: VtlbTarget::Ram,
                offset: 0x0060_0340
            }
        );

        // Test Scratchpad remapping via EntryLo0 bit 31 (`S` bit) to 0x7800_0000.
        let spr_entry = TlbEntry {
            page_mask: 0x0000_0000,
            entry_hi: 0x7800_0000,
            entry_lo0: 0x8000_0000 | 0b0111,
            entry_lo1: 0,
        };
        vtlb.map_tlb_entry(&spr_entry);
        assert_eq!(
            vtlb.translate(0x7800_3456),
            TranslatedAddr {
                target: VtlbTarget::Scratchpad,
                offset: 0x3456
            }
        );
    }

    #[test]
    fn vtlb_fastmem_divergence_tracks_identity_vs_custom_remappings() {
        let mut vtlb = Vtlb::new();
        assert_eq!(vtlb.fastmem_divergent_pages(), 0);

        // Retail BIOS-style identity entries (`0x0010_0000`, `0x2010_0000`, `0x3010_0000`, `0x7000_0000`)
        // must keep `fastmem_divergent_pages == 0`.
        let identity_ram = TlbEntry {
            page_mask: 0x0000_0000, // 4 KB pages
            entry_hi: 0x0010_0000,
            entry_lo0: (0x00100 << 6) | 0b0111,
            entry_lo1: (0x00101 << 6) | 0b0111,
        };
        vtlb.map_tlb_entry(&identity_ram);
        assert_eq!(vtlb.fastmem_divergent_pages(), 0);

        let identity_ucab = TlbEntry {
            page_mask: 0x0000_0000,
            entry_hi: 0x3010_0000,
            entry_lo0: (0x00100 << 6) | 0b0111,
            entry_lo1: (0x00101 << 6) | 0b0111,
        };
        vtlb.map_tlb_entry(&identity_ucab);
        assert_eq!(vtlb.fastmem_divergent_pages(), 0);

        let identity_spr = TlbEntry {
            page_mask: 0x0000_0000,
            entry_hi: 0x7000_0000,
            entry_lo0: 0x8000_0000 | 0b0111,
            entry_lo1: 0,
        };
        vtlb.map_tlb_entry(&identity_spr);
        assert_eq!(vtlb.fastmem_divergent_pages(), 0);

        // Mapping outside the fastmem windows (`0x4000_0000`) traps to VEH -> vtlb, so divergence stays 0.
        let external_map = TlbEntry {
            page_mask: 0x0000_0000,
            entry_hi: 0x4000_0000,
            entry_lo0: (0x00500 << 6) | 0b0111,
            entry_lo1: (0x00600 << 6) | 0b0111,
        };
        vtlb.map_tlb_entry(&external_map);
        assert_eq!(vtlb.fastmem_divergent_pages(), 0);

        // Remapping inside a fastmem window (`0x0010_0000` -> physical `0x0050_0000`) diverges by 2 pages.
        let divergent_map = TlbEntry {
            page_mask: 0x0000_0000,
            entry_hi: 0x0010_0000,
            entry_lo0: (0x00500 << 6) | 0b0111,
            entry_lo1: (0x00501 << 6) | 0b0111,
        };
        vtlb.map_tlb_entry(&divergent_map);
        assert_eq!(vtlb.fastmem_divergent_pages(), 2);

        // Unmapping leaves them divergent; restoring identity brings divergence back to 0.
        vtlb.unmap_tlb_entry(&divergent_map);
        assert_eq!(vtlb.fastmem_divergent_pages(), 2);
        vtlb.map_tlb_entry(&identity_ram);
        assert_eq!(vtlb.fastmem_divergent_pages(), 0);
    }
}

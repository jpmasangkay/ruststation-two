//! Epoch-tagged `8 KiB` (`512`-page) VRAM coherence tracker and bounded LRU Vulkan 1.1
//! [`GsTextureCache`] Source Pool (Decision #1 Option A: CPU-side unswizzle + CLUT/`TEXA`
//! decode to `VK_FORMAT_R8G8B8A8_UNORM`, Decision #2: 7 static `SAMPLED_IMAGE` bindings via
//! `textureLoad` and per-flush deduplicated `VkDescriptorPool`).

use ash::vk;
use gpu_allocator::vulkan::{Allocation, AllocationCreateDesc, AllocationScheme};
use gpu_allocator::MemoryLocation;
use rustc_hash::FxHashMap;

use crate::backend::{
    CpuReadbackBreakdown, ExactFeedbackBreakdown, TexInRtBreakdown, VkSubmitReason,
};
use crate::regs::{Tex0Reg, TexAReg, TexClutReg};
use crate::texture::{expand_rgb24_with_texa, expand_rgb5551_with_texa, ClutCache};
use crate::vram::{compute_page_mask, GsVram, PageMask, PixelFormat, VRAM_PAGES};

use super::context::VulkanContext;
use super::pipeline::TOTAL_DESCRIPTOR_BINDINGS;
use super::target::{
    cmd_image_barrier, color_subresource_layers, color_subresource_range, GpuBuffer,
};
use super::VulkanGsError;

/// Maximum GS mipmap levels (`0..=6`).
pub const MAX_MIP_LEVELS: usize = 7;
/// Total static image-view slots per descriptor set (`0..=6` mip/src/clut + `7` `dst_snap`).
pub const DESC_VIEW_SLOTS: usize = TOTAL_DESCRIPTOR_BINDINGS as usize;
/// Default hard cap on cached GPU textures in the Source Pool.
pub const MAX_CACHED_TEXTURES: usize = 512;
/// Default hard cap on Source Pool GPU VRAM bytes (`128 MiB`, well below Tier A 4 GB VRAM).
pub const MAX_TEX_CACHE_BYTES: u64 = 128 * 1024 * 1024;
/// Hard cap on staging upload bytes batched into one command buffer (`16 MiB`).
pub const MAX_STAGING_UPLOAD_BYTES: usize = 16 * 1024 * 1024;
/// Explicit cap on deduplicated descriptor sets allocated per flush (`== MAX_BATCH_DRAWS`).
pub const MAX_BATCH_DESCRIPTOR_SETS: u32 = 4_096;

/// Sentinel value indicating no GPU target owns a page.
pub const NO_OWNER: u16 = u16::MAX;

/// Per-`8 KiB`-page coherence metadata in the 4 MiB eDRAM mirror.
#[derive(Copy, Clone, Debug)]
pub struct PageState {
    /// Monotonic counter incremented whenever this page's contents change (CPU transfer or GPU draw).
    pub write_epoch: u64,
    /// True when host `edram` has newer color bytes than GPU `ColorTarget`s covering this page.
    pub cpu_dirty: bool,
    /// True when a GPU `ColorTarget` has newer pixels than `edram`.
    pub gpu_dirty: bool,
    /// Pixel format most recently written into this page by color/transfer paths.
    pub active_psm: Option<PixelFormat>,
    /// Base `FBP` owning GPU-dirty color pixels (`NO_OWNER` when none).
    pub owner_fbp: u16,
    /// Base `FBP` whose `ColorTarget` currently holds bit-coherent pixels for this page (preserved
    /// across `resolve_color_target_to_edram`, cleared on CPU writes or writes by another target).
    pub coherent_fbp: u16,
    /// True when host `edram` has newer depth bytes than GPU `DepthTarget`s covering this page.
    pub depth_cpu_dirty: bool,
    /// True when a GPU `DepthTarget` has newer depth values than `edram`.
    pub depth_gpu_dirty: bool,
    /// Base `ZBP` owning GPU-dirty depth values (`NO_OWNER` when none).
    pub owner_zbp: u16,
    /// Base `ZBP` whose `DepthTarget` currently holds bit-coherent depth values for this page
    /// (preserved across `resolve_depth_target_to_edram`, cleared on conflicting CPU/color writes).
    pub coherent_zbp: u16,
    /// Depth pixel format (`PSMZ32`/`PSMZ24`/`PSMZ16`/`PSMZ16S`) most recently active on this page.
    pub active_z_psm: Option<PixelFormat>,
}

impl Default for PageState {
    fn default() -> Self {
        Self {
            write_epoch: 0,
            cpu_dirty: false,
            gpu_dirty: false,
            active_psm: None,
            owner_fbp: NO_OWNER,
            coherent_fbp: NO_OWNER,
            depth_cpu_dirty: false,
            depth_gpu_dirty: false,
            owner_zbp: NO_OWNER,
            coherent_zbp: NO_OWNER,
            active_z_psm: None,
        }
    }
}

/// Returns `true` for formats that exclusively read/write the upper 8 bits (`[31:24]`) of 32-bit
/// eDRAM words and therefore never overlap the `[23:0]` depth plane of `PSMZ24`.
#[inline]
pub const fn is_upper8_only_format(psm: PixelFormat) -> bool {
    matches!(
        psm,
        PixelFormat::Psmt8h | PixelFormat::Psmt4hl | PixelFormat::Psmt4hh
    )
}

/// Returns `true` for GS Z-buffer formats (`PSMZ32`, `PSMZ24`, `PSMZ16`, `PSMZ16S`).
#[inline]
pub const fn is_depth_format(psm: PixelFormat) -> bool {
    matches!(
        psm,
        PixelFormat::Psmz32 | PixelFormat::Psmz24 | PixelFormat::Psmz16 | PixelFormat::Psmz16s
    )
}

/// Flat contiguous 512-entry `8 KiB` page dependency table tracking CPU vs GPU ownership across
/// both color (`ColorTarget`) and depth (`DepthTarget`) planes.
#[derive(Clone, Debug)]
pub struct VramPageTable {
    pages: [PageState; VRAM_PAGES],
    cpu_dirty_mask: PageMask,
    gpu_dirty_mask: PageMask,
    depth_cpu_dirty_mask: PageMask,
    depth_gpu_dirty_mask: PageMask,
    /// Pages that have been written by any non-depth path (`TRXDIR=0`/`2` or `ColorTarget`),
    /// cleared only by a full-word depth clear (`PSMCT32` `FBMSK=0` or `PSMCT16`/`16S`).
    non_depth_written_mask: PageMask,
    epoch_counter: u64,
}

impl Default for VramPageTable {
    fn default() -> Self {
        Self::new()
    }
}

impl VramPageTable {
    pub fn new() -> Self {
        Self {
            pages: [PageState::default(); VRAM_PAGES],
            cpu_dirty_mask: PageMask::EMPTY,
            gpu_dirty_mask: PageMask::EMPTY,
            depth_cpu_dirty_mask: PageMask::EMPTY,
            depth_gpu_dirty_mask: PageMask::EMPTY,
            non_depth_written_mask: PageMask::EMPTY,
            epoch_counter: 1,
        }
    }

    pub fn reset(&mut self) {
        self.pages.fill(PageState::default());
        self.cpu_dirty_mask = PageMask::EMPTY;
        self.gpu_dirty_mask = PageMask::EMPTY;
        self.depth_cpu_dirty_mask = PageMask::EMPTY;
        self.depth_gpu_dirty_mask = PageMask::EMPTY;
        self.non_depth_written_mask = PageMask::EMPTY;
        self.epoch_counter = 1;
    }

    #[inline]
    pub const fn non_depth_written_mask(&self) -> PageMask {
        self.non_depth_written_mask
    }

    #[inline]
    pub const fn cpu_dirty_mask(&self) -> PageMask {
        self.cpu_dirty_mask
    }

    #[inline]
    pub const fn gpu_dirty_mask(&self) -> PageMask {
        self.gpu_dirty_mask
    }

    #[inline]
    pub const fn depth_cpu_dirty_mask(&self) -> PageMask {
        self.depth_cpu_dirty_mask
    }

    #[inline]
    pub const fn depth_gpu_dirty_mask(&self) -> PageMask {
        self.depth_gpu_dirty_mask
    }

    #[inline]
    pub fn page(&self, idx: usize) -> &PageState {
        &self.pages[idx & (VRAM_PAGES - 1)]
    }

    #[inline]
    fn next_epoch(&mut self) -> u64 {
        let e = self.epoch_counter;
        self.epoch_counter = self.epoch_counter.wrapping_add(1).max(1);
        e
    }

    /// Record a CPU write (`TRXDIR=0` or `TRXDIR=2`) across `mask`, advancing `write_epoch`.
    ///
    /// Upper-8-only writes (`PSMT8H`, `PSMT4HL`, `PSMT4HH`) touch only bits `[31:24]` and
    /// therefore do not dirty `PSMZ24` depth pages (Guardrail #2).
    pub fn mark_cpu_written(&mut self, mask: PageMask, psm: PixelFormat) {
        if mask.is_empty() {
            return;
        }
        let epoch = self.next_epoch();
        let upper8_only = is_upper8_only_format(psm);
        let depth_fmt = is_depth_format(psm);
        mask.for_each_page(|p| {
            let st = &mut self.pages[p];
            st.write_epoch = epoch;
            st.cpu_dirty = true;
            st.gpu_dirty = false;
            st.owner_fbp = NO_OWNER;
            st.coherent_fbp = NO_OWNER;
            st.active_psm = Some(psm);

            let preserves_psmz24 = upper8_only && st.active_z_psm == Some(PixelFormat::Psmz24);
            if !preserves_psmz24 {
                st.depth_cpu_dirty = true;
                st.depth_gpu_dirty = false;
                st.owner_zbp = NO_OWNER;
                st.coherent_zbp = NO_OWNER;
                if depth_fmt {
                    st.active_z_psm = Some(psm);
                }
                self.depth_cpu_dirty_mask.set(p);
                self.depth_gpu_dirty_mask.clear(p);
            }
        });
        self.cpu_dirty_mask.union_assign(mask);
        self.gpu_dirty_mask.subtract_assign(mask);
        self.non_depth_written_mask.union_assign(mask);
    }

    /// Record a GPU color render-target write across `mask`, advancing `write_epoch`.
    pub fn mark_gpu_color_written(&mut self, mask: PageMask, fbp: u32, psm: PixelFormat) {
        if mask.is_empty() {
            return;
        }
        let epoch = self.next_epoch();
        let owner = fbp as u16;
        mask.for_each_page(|p| {
            let st = &mut self.pages[p];
            st.write_epoch = epoch;
            st.gpu_dirty = true;
            st.cpu_dirty = false;
            st.owner_fbp = owner;
            st.coherent_fbp = owner;
            st.active_psm = Some(psm);
        });
        self.gpu_dirty_mask.union_assign(mask);
        self.cpu_dirty_mask.subtract_assign(mask);
        self.non_depth_written_mask.union_assign(mask);
    }

    /// Record a GPU depth-target write (draw with `depth_write` or Z-clear fast path) across `mask`.
    pub fn mark_gpu_depth_written(&mut self, mask: PageMask, zbp: u32, z_psm: PixelFormat) {
        if mask.is_empty() {
            return;
        }
        let epoch = self.next_epoch();
        let owner = zbp as u16;
        mask.for_each_page(|p| {
            let st = &mut self.pages[p];
            st.write_epoch = epoch;
            st.depth_gpu_dirty = true;
            st.depth_cpu_dirty = false;
            st.owner_zbp = owner;
            st.coherent_zbp = owner;
            st.active_z_psm = Some(z_psm);
        });
        self.depth_gpu_dirty_mask.union_assign(mask);
        self.depth_cpu_dirty_mask.subtract_assign(mask);
    }

    /// Clear stale `ColorTarget` GPU ownership (`gpu_dirty`, `owner_fbp`, `coherent_fbp`) on pages
    /// overwritten by a Z-clear-via-color-alias fast path (`FRAME.FBP == ZBP`).
    ///
    /// When `full_word_overwrite` is `true` (`PSMCT32` `FBMSK=0` or `PSMCT16`/`16S`), `cpu_dirty`
    /// is also cleared because every bit of the page is replaced by the clear value. When `false`
    /// (`PSMCT32` `FBMSK=0xFF00_0000` or `PSMCT24` clearing `PSMZ24`), `edram`'s `[31:24]` plane
    /// remains authoritative so `cpu_dirty` is preserved.
    pub fn clear_color_ownership_on_depth_clear(
        &mut self,
        mask: PageMask,
        full_word_overwrite: bool,
    ) {
        if mask.is_empty() {
            return;
        }
        mask.for_each_page(|p| {
            let st = &mut self.pages[p];
            st.gpu_dirty = false;
            st.owner_fbp = NO_OWNER;
            st.coherent_fbp = NO_OWNER;
            if full_word_overwrite {
                st.cpu_dirty = false;
                self.cpu_dirty_mask.clear(p);
            }
        });
        self.gpu_dirty_mask.subtract_assign(mask);
        if full_word_overwrite {
            self.non_depth_written_mask.subtract_assign(mask);
        }
    }

    /// Retag `active_z_psm` on pages currently owned by or coherent with `zbp` during a lossless
    /// in-place `PSMZ32 <-> PSMZ24` format transition without bumping `write_epoch`.
    pub fn retag_depth_format(&mut self, mask: PageMask, zbp: u32, new_z_psm: PixelFormat) {
        if mask.is_empty() {
            return;
        }
        let owner = zbp as u16;
        mask.for_each_page(|p| {
            let st = &mut self.pages[p];
            if st.owner_zbp == owner || st.coherent_zbp == owner {
                st.active_z_psm = Some(new_z_psm);
            }
        });
    }

    /// Mark pages as `depth_cpu_dirty` after a non-fast-path color write resolved to `edram`
    /// modifies bytes overlapping a depth target, invalidating GPU depth ownership.
    pub fn mark_depth_cpu_dirty(&mut self, mask: PageMask) {
        if mask.is_empty() {
            return;
        }
        let epoch = self.next_epoch();
        mask.for_each_page(|p| {
            let st = &mut self.pages[p];
            st.write_epoch = epoch;
            st.depth_cpu_dirty = true;
            st.depth_gpu_dirty = false;
            st.owner_zbp = NO_OWNER;
            st.coherent_zbp = NO_OWNER;
        });
        self.depth_cpu_dirty_mask.union_assign(mask);
        self.depth_gpu_dirty_mask.subtract_assign(mask);
    }

    /// Mark pages as `depth_cpu_dirty` WITHOUT bumping `write_epoch` (used immediately after a
    /// `ColorTarget -> edram` resolve updates `edram` bytes so any subsequent depth read/write on
    /// those pages re-uploads from `edram`, without invalidating texture-cache epoch digests).
    pub fn mark_depth_cpu_dirty_preserving_epoch(&mut self, mask: PageMask) {
        if mask.is_empty() {
            return;
        }
        mask.for_each_page(|p| {
            let st = &mut self.pages[p];
            if !st.depth_gpu_dirty {
                st.depth_cpu_dirty = true;
                st.coherent_zbp = NO_OWNER;
                self.depth_cpu_dirty_mask.set(p);
            }
        });
    }

    /// Mark pages as `cpu_dirty` WITHOUT bumping `write_epoch` (used immediately after a
    /// `DepthTarget -> edram` resolve updates `edram` bytes so any subsequent color draw aliasing
    /// those pages re-uploads from `edram`, without invalidating texture-cache epoch digests).
    pub fn mark_color_cpu_dirty_preserving_epoch(&mut self, mask: PageMask) {
        if mask.is_empty() {
            return;
        }
        mask.for_each_page(|p| {
            let st = &mut self.pages[p];
            if !st.gpu_dirty {
                st.cpu_dirty = true;
                st.coherent_fbp = NO_OWNER;
                self.cpu_dirty_mask.set(p);
            }
        });
    }

    /// Clear `depth_gpu_dirty` on pages owned by `zbp` after resolving `DepthTarget(zbp)` into `edram`.
    ///
    /// Does not bump `write_epoch` and preserves `coherent_zbp`.
    pub fn mark_gpu_depth_resolved_to_cpu(&mut self, mask: PageMask, zbp: u32) {
        if mask.is_empty() {
            return;
        }
        let owner = zbp as u16;
        mask.for_each_page(|p| {
            let st = &mut self.pages[p];
            if st.depth_gpu_dirty && st.owner_zbp == owner {
                st.depth_gpu_dirty = false;
                st.owner_zbp = NO_OWNER;
                self.depth_gpu_dirty_mask.clear(p);
            }
        });
    }

    /// Clear `depth_cpu_dirty` on pages in `mask` after uploading `edram` tiles into `DepthTarget(zbp)`.
    pub fn mark_cpu_synced_to_depth(&mut self, mask: PageMask, zbp: u32, z_psm: PixelFormat) {
        if mask.is_empty() {
            return;
        }
        let owner = zbp as u16;
        mask.for_each_page(|p| {
            let st = &mut self.pages[p];
            st.depth_cpu_dirty = false;
            st.coherent_zbp = owner;
            st.active_z_psm = Some(z_psm);
        });
        self.depth_cpu_dirty_mask.subtract_assign(mask);
    }

    /// Collect all distinct `owner_zbp` targets holding GPU-dirty depth pages inside `mask`.
    pub fn depth_gpu_dirty_owners(&self, mask: PageMask) -> ([u16; 64], usize) {
        let mut out = [NO_OWNER; 64];
        let mut len = 0usize;
        if !mask.intersects(self.depth_gpu_dirty_mask) {
            return (out, 0);
        }
        mask.for_each_page(|p| {
            let st = self.pages[p];
            if st.depth_gpu_dirty && st.owner_zbp != NO_OWNER {
                let owner = st.owner_zbp;
                let mut seen = false;
                for &existing in &out[..len] {
                    if existing == owner {
                        seen = true;
                        break;
                    }
                }
                if !seen && len < out.len() {
                    out[len] = owner;
                    len += 1;
                }
            }
        });
        (out, len)
    }

    /// Return `true` iff `mask` contains any `depth_gpu_dirty` page that is NOT solely `PSMZ24`
    /// when queried by an upper-8-only (`PSMT8H`/`PSMT4HL`/`PSMT4HH`) reader/writer.
    pub fn intersects_conflicting_depth_gpu_dirty(&self, mask: PageMask, fmt: PixelFormat) -> bool {
        if !mask.intersects(self.depth_gpu_dirty_mask) {
            return false;
        }
        if !is_upper8_only_format(fmt) {
            return true;
        }
        let mut conflicts = false;
        mask.for_each_page(|p| {
            let st = self.pages[p];
            if st.depth_gpu_dirty && st.active_z_psm != Some(PixelFormat::Psmz24) {
                conflicts = true;
            }
        });
        conflicts
    }

    /// Clear `gpu_dirty` on pages owned by `fbp` after resolving `ColorTarget(fbp)` back into `edram`.
    ///
    /// Does not bump `write_epoch`: logical pixel contents did not change, only their coherence copy.
    pub fn mark_gpu_color_resolved_to_cpu(&mut self, mask: PageMask, fbp: u32) {
        if mask.is_empty() {
            return;
        }
        let owner = fbp as u16;
        mask.for_each_page(|p| {
            let st = &mut self.pages[p];
            if st.gpu_dirty && st.owner_fbp == owner {
                st.gpu_dirty = false;
                st.owner_fbp = NO_OWNER;
                self.gpu_dirty_mask.clear(p);
            }
        });
    }

    /// Clear `cpu_dirty` on pages in `mask` after uploading `edram` tiles into `ColorTarget(fbp)`.
    pub fn mark_cpu_synced_to_rt(&mut self, mask: PageMask, fbp: u32) {
        if mask.is_empty() {
            return;
        }
        let owner = fbp as u16;
        mask.for_each_page(|p| {
            let st = &mut self.pages[p];
            st.cpu_dirty = false;
            st.coherent_fbp = owner;
        });
        self.cpu_dirty_mask.subtract_assign(mask);
    }

    /// Compute a fast FNV-1a-64 digest over `(page_idx, write_epoch)` for every page set in `mask`.
    pub fn epoch_digest(&self, mask: PageMask) -> u64 {
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        mask.for_each_page(|p| {
            h ^= p as u64;
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
            h ^= self.pages[p].write_epoch;
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        });
        h
    }

    /// Collect all distinct `owner_fbp` targets holding GPU-dirty pages inside `mask` (zero heap alloc).
    pub fn gpu_dirty_owners(&self, mask: PageMask) -> ([u16; 64], usize) {
        let mut out = [NO_OWNER; 64];
        let mut len = 0usize;
        if !mask.intersects(self.gpu_dirty_mask) {
            return (out, 0);
        }
        mask.for_each_page(|p| {
            let st = self.pages[p];
            if st.gpu_dirty && st.owner_fbp != NO_OWNER {
                let owner = st.owner_fbp;
                let mut seen = false;
                for &existing in &out[..len] {
                    if existing == owner {
                        seen = true;
                        break;
                    }
                }
                if !seen && len < out.len() {
                    out[len] = owner;
                    len += 1;
                }
            }
        });
        (out, len)
    }

    /// Return `true` iff every page in `mask` is GPU-dirty and exclusively owned by `fbp`
    /// with no CPU-dirty pages.
    pub fn all_pages_gpu_owned_by(&self, mask: PageMask, fbp: u32) -> bool {
        if mask.is_empty() || mask.intersects(self.cpu_dirty_mask) {
            return false;
        }
        let owner = fbp as u16;
        let mut ok = true;
        mask.for_each_page(|p| {
            let st = self.pages[p];
            if !st.gpu_dirty || st.owner_fbp != owner {
                ok = false;
            }
        });
        ok
    }

    /// Return `true` iff every page in `mask` is virgin zero-initialized VRAM
    /// (`!cpu_dirty && !gpu_dirty && !depth_cpu_dirty && !depth_gpu_dirty && write_epoch == 0`).
    pub fn all_pages_virgin(&self, mask: PageMask) -> bool {
        if mask.is_empty() {
            return true;
        }
        if mask.intersects(self.cpu_dirty_mask)
            || mask.intersects(self.gpu_dirty_mask)
            || mask.intersects(self.depth_cpu_dirty_mask)
            || mask.intersects(self.depth_gpu_dirty_mask)
        {
            return false;
        }
        let mut ok = true;
        mask.for_each_page(|p| {
            if self.pages[p].write_epoch != 0 {
                ok = false;
            }
        });
        ok
    }

    /// Return `true` iff `ColorTarget(fbp)` holds authoritative pixels compatible with `tex_fmt`
    /// (`Psmct32` requires `active_psm == Psmct32`; `Psmct24` accepts `Psmct32 | Psmct24`) for
    /// every page in `mask`: zero `cpu_dirty` pages, zero conflicting `depth_gpu_dirty` pages, and
    /// every page is either coherent with `fbp` (with compatible `active_psm`) or virgin
    /// zero-initialized VRAM (`!gpu_dirty && write_epoch == 0`).
    pub fn pages_coherent_or_virgin_for_rt(
        &self,
        mask: PageMask,
        fbp: u32,
        tex_fmt: PixelFormat,
    ) -> bool {
        if mask.is_empty()
            || mask.intersects(self.cpu_dirty_mask)
            || self.intersects_conflicting_depth_gpu_dirty(mask, tex_fmt)
        {
            return false;
        }
        let owner = fbp as u16;
        let psm_ok = |active: Option<PixelFormat>| -> bool {
            match tex_fmt {
                PixelFormat::Psmct32 => active == Some(PixelFormat::Psmct32),
                PixelFormat::Psmct24 => {
                    matches!(active, Some(PixelFormat::Psmct32 | PixelFormat::Psmct24))
                }
                _ => false,
            }
        };
        let mut ok = true;
        mask.for_each_page(|p| {
            let st = self.pages[p];
            if st.gpu_dirty {
                if st.owner_fbp != owner || !psm_ok(st.active_psm) {
                    ok = false;
                }
            } else if st.write_epoch != 0 && (st.coherent_fbp != owner || !psm_ok(st.active_psm)) {
                ok = false;
            }
        });
        ok
    }
}

/// Compute the conservative `8 KiB` page footprint read when `ClutCache::sync_clut` loads CLUT.
pub fn compute_clut_page_mask(tex0: Tex0Reg, texclut: TexClutReg) -> PageMask {
    let Some(tex_fmt) = PixelFormat::from_raw(tex0.psm_raw()) else {
        return PageMask::EMPTY;
    };
    let is_idtex4 = match tex_fmt {
        PixelFormat::Psmt4 | PixelFormat::Psmt4hl | PixelFormat::Psmt4hh => true,
        PixelFormat::Psmt8 | PixelFormat::Psmt8h => false,
        _ => return PageMask::EMPTY,
    };
    let cpsm = match tex0.cpsm_raw() & 0xF {
        0x0 => PixelFormat::Psmct32,
        0x1 => PixelFormat::Psmct24,
        0x2 => PixelFormat::Psmct16,
        0xA => PixelFormat::Psmct16s,
        _ => return PageMask::EMPTY,
    };
    if tex0.csm2() {
        let fmt16 = match cpsm {
            PixelFormat::Psmct16s => PixelFormat::Psmct16s,
            _ => PixelFormat::Psmct16,
        };
        let count = if is_idtex4 { 16 } else { 256 };
        compute_page_mask(
            tex0.cbp(),
            texclut.cbw().max(1),
            fmt16,
            texclut.cou_pixels(),
            texclut.cov(),
            count,
            1,
        )
    } else {
        let fmt = if matches!(cpsm, PixelFormat::Psmct32 | PixelFormat::Psmct24) {
            PixelFormat::Psmct32
        } else {
            cpsm
        };
        let (w, h) = if is_idtex4 { (8, 2) } else { (16, 16) };
        compute_page_mask(tex0.cbp(), 1, fmt, 0, 0, w, h)
    }
}

/// Resolved palette snapshot for a paletted texture draw (`16` entries for 4-bit, `256` for 8-bit).
#[derive(Clone)]
pub struct ResolvedPalette {
    pub entries: [[u8; 4]; 256],
    pub count: usize,
    pub hash: u64,
    pub max_alpha: u8,
}

impl ResolvedPalette {
    /// Snapshot the active CLUT RGBA entries from `clut` and compute a 64-bit FNV-1a content hash.
    pub fn from_clut(tex0: Tex0Reg, texa: TexAReg, clut: &ClutCache, is_idtex4: bool) -> Self {
        let count = if is_idtex4 { 16usize } else { 256usize };
        let mut entries = [[0u8; 4]; 256];
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        let mut max_alpha = 0u8;
        h ^= u64::from(is_idtex4);
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
        for (i, slot) in entries.iter_mut().take(count).enumerate() {
            let px = clut.lookup(tex0, texa, is_idtex4, i as u8);
            *slot = px;
            max_alpha = max_alpha.max(px[3]);
            h ^= u64::from(u32::from_le_bytes(px));
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
        Self {
            entries,
            count,
            hash: h,
            max_alpha,
        }
    }
}

/// Encode format-relevant `TEXA` bits into a compact key field (`0` when unused).
#[inline]
pub const fn encode_texa_key(psm: PixelFormat, texa: TexAReg) -> u32 {
    match psm {
        PixelFormat::Psmct24 | PixelFormat::Psmz24 => {
            (texa.ta0() as u32) | ((texa.aem() as u32) << 8)
        }
        PixelFormat::Psmct16
        | PixelFormat::Psmct16s
        | PixelFormat::Psmz16
        | PixelFormat::Psmz16s => {
            (texa.ta0() as u32) | ((texa.ta1() as u32) << 8) | ((texa.aem() as u32) << 16)
        }
        _ => 0,
    }
}

/// Unique Source Pool key identifying one decoded RGBA8 mip-level texture.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct TexCacheKey {
    pub tbp: u32,
    pub tbw: u32,
    pub psm: PixelFormat,
    pub width: u32,
    pub height: u32,
    pub clut_hash: u64,
    pub texa_key: u32,
}

/// GPU-resident `VK_FORMAT_R8G8B8A8_UNORM` sampled texture in the Source Pool.
pub struct CachedTexture {
    pub key: TexCacheKey,
    pub image: vk::Image,
    pub view: vk::ImageView,
    pub allocation: Option<Allocation>,
    pub width: u32,
    pub height: u32,
    pub byte_size: u64,
    pub page_mask: PageMask,
    pub epoch_digest: u64,
    /// `0` for CPU eDRAM-decoded textures; primary `ColorTarget::write_gen` (`>= 1`) for GPU RT fast copies.
    pub rt_write_gen: u64,
    /// `0` when no sibling RT contributed to this GPU RT copy; otherwise sibling `ColorTarget::write_gen`.
    pub sibling_write_gen: u64,
    pub max_alpha: u8,
    pub lru_tick: u64,
    /// True once at least one transfer transitioned `image` into `SHADER_READ_ONLY_OPTIMAL`.
    pub initialized: bool,
    /// Phase ID currently referencing this texture (prevents intra-phase in-place overwrite).
    pub pinned_phase: u64,
    /// Submit epoch currently referencing this texture (prevents eviction/destroy while in open cmdbuf).
    pub pinned_submit: u64,
}

impl CachedTexture {
    #[allow(clippy::too_many_arguments)]
    fn new(
        ctx: &mut VulkanContext,
        key: TexCacheKey,
        page_mask: PageMask,
        epoch_digest: u64,
        lru_tick: u64,
        pinned_phase: u64,
        pinned_submit: u64,
    ) -> Result<Self, VulkanGsError> {
        let width = key.width.max(1);
        let height = key.height.max(1);
        let image_info = vk::ImageCreateInfo::default()
            .image_type(vk::ImageType::TYPE_2D)
            .format(vk::Format::R8G8B8A8_UNORM)
            .extent(vk::Extent3D {
                width,
                height,
                depth: 1,
            })
            .mip_levels(1)
            .array_layers(1)
            .samples(vk::SampleCountFlags::TYPE_1)
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST)
            .sharing_mode(vk::SharingMode::EXCLUSIVE)
            .initial_layout(vk::ImageLayout::UNDEFINED);

        // SAFETY: `ctx.device` is valid and `width/height >= 1`.
        let image = unsafe { ctx.device.create_image(&image_info, None) }
            .map_err(|err| VulkanGsError::VkCall("vkCreateImage(tex)", err))?;

        // SAFETY: `image` belongs to `ctx.device`.
        let reqs = unsafe { ctx.device.get_image_memory_requirements(image) };
        let alloc = ctx
            .allocator_mut()?
            .allocate(&AllocationCreateDesc {
                name: "ps2_gs_cached_tex",
                requirements: reqs,
                location: MemoryLocation::GpuOnly,
                linear: false,
                allocation_scheme: AllocationScheme::GpuAllocatorManaged,
            })
            .map_err(|err| {
                // SAFETY: Clean up `image` on allocation failure.
                unsafe { ctx.device.destroy_image(image, None) };
                VulkanGsError::Allocation(err.to_string())
            })?;

        // SAFETY: `alloc` satisfies `reqs` and remains owned by `CachedTexture` until `destroy`.
        if let Err(err) = unsafe {
            ctx.device
                .bind_image_memory(image, alloc.memory(), alloc.offset())
        } {
            let _ = ctx.allocator_mut().and_then(|a| {
                a.free(alloc)
                    .map_err(|e| VulkanGsError::Allocation(e.to_string()))
            });
            // SAFETY: Clean up `image` after bind failure.
            unsafe { ctx.device.destroy_image(image, None) };
            return Err(VulkanGsError::VkCall("vkBindImageMemory(tex)", err));
        }

        let view_info = vk::ImageViewCreateInfo::default()
            .image(image)
            .view_type(vk::ImageViewType::TYPE_2D)
            .format(vk::Format::R8G8B8A8_UNORM)
            .subresource_range(color_subresource_range());
        // SAFETY: `image` is bound to valid device memory.
        let view = match unsafe { ctx.device.create_image_view(&view_info, None) } {
            Ok(v) => v,
            Err(err) => {
                let _ = ctx.allocator_mut().and_then(|a| {
                    a.free(alloc)
                        .map_err(|e| VulkanGsError::Allocation(e.to_string()))
                });
                // SAFETY: Clean up `image` on view creation failure.
                unsafe { ctx.device.destroy_image(image, None) };
                return Err(VulkanGsError::VkCall("vkCreateImageView(tex)", err));
            }
        };

        Ok(Self {
            key,
            image,
            view,
            allocation: Some(alloc),
            width,
            height,
            byte_size: u64::from(width) * u64::from(height) * 4,
            page_mask,
            epoch_digest,
            rt_write_gen: 0,
            sibling_write_gen: 0,
            max_alpha: 0xFF,
            lru_tick,
            initialized: false,
            pinned_phase,
            pinned_submit,
        })
    }

    fn destroy(&mut self, ctx: &mut VulkanContext) {
        // SAFETY: Caller guarantees GPU is idle before destroying `view`, `image`, and memory.
        unsafe {
            ctx.device.destroy_image_view(self.view, None);
            ctx.device.destroy_image(self.image, None);
        }
        if let Some(alloc) = self.allocation.take() {
            if let Ok(allocator) = ctx.allocator_mut() {
                let _ = allocator.free(alloc);
            }
        }
    }
}

/// Queued CPU->GPU staging upload to execute before render passes in `record_pending_batch()`.
#[derive(Copy, Clone, Debug)]
struct PendingTexUpload {
    dst_image: vk::Image,
    width: u32,
    height: u32,
    staging_offset: u64,
    was_initialized: bool,
}

/// One rectangular GPU image-to-image copy sub-region inside a [`PendingRtCopy`].
#[derive(Copy, Clone, Debug, Default)]
pub struct RtCopyRect {
    pub src_x: u32,
    pub src_y: u32,
    pub dst_x: u32,
    pub dst_y: u32,
    pub width: u32,
    pub height: u32,
}

/// Complete fixed-size (zero-allocation) GPU RT fast-copy specification covering a primary RT
/// (up to 2 regions: main body + right-upper page wrap) and an optional adjacent sibling RT
/// (up to 3 regions: right-lower, bottom strip, and bottom-right corner at `(0, 32)`).
#[derive(Copy, Clone, Debug)]
pub struct RtCopySpec {
    pub primary_image: vk::Image,
    pub primary_write_gen: u64,
    pub primary_rects: [RtCopyRect; 2],
    pub primary_count: u8,
    pub sibling_image: Option<vk::Image>,
    pub sibling_write_gen: u64,
    pub sibling_rects: [RtCopyRect; 3],
    pub sibling_count: u8,
    /// True when overflow strips target virgin zero-initialized pages so `dst_image` must be
    /// zero-cleared before copying primary regions.
    pub clear_zero_first: bool,
}

/// Queued zero-readback `PSMCT32`/`PSMCT24` Tex-in-RT GPU image copy to execute before render passes.
#[derive(Copy, Clone, Debug)]
struct PendingRtCopy {
    spec: RtCopySpec,
    dst_image: vk::Image,
    was_initialized: bool,
}

/// Diagnostic counters for tests and performance telemetry.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct TexCacheStats {
    pub entries: usize,
    pub bytes_used: u64,
    pub hits: u64,
    pub misses: u64,
    pub evictions: u64,
    pub rt_fast_copies: u64,
    pub render_passes_total: u64,
    pub channel_shuffles_folded: u64,
    pub channel_shuffle_strips: u64,
    pub cpu_rt_readbacks: u64,
    pub dual_src_draws: u64,
    pub feedback_draws: u64,
}

/// Bounded LRU Source Pool, reusable staging uploader, `1×1` dummy view, and per-flush
/// deduplicated `VkDescriptorPool` for 8-binding (`0..=6` mip/src/clut + `7` `dst_snap`) draws.
pub struct GsTextureCache {
    entries: FxHashMap<TexCacheKey, CachedTexture>,
    total_bytes: u64,
    max_entries: usize,
    max_bytes: u64,
    lru_clock: u64,
    hits: u64,
    misses: u64,
    evictions: u64,
    pub rt_fast_copies: u64,
    pub render_passes_total: u64,
    pub channel_shuffles_folded: u64,
    pub channel_shuffle_strips: u64,
    pub cpu_rt_readbacks: u64,
    pub cpu_rb_reasons: CpuReadbackBreakdown,
    pub tex_in_rt_reasons: TexInRtBreakdown,
    pub dual_src_draws: u64,
    pub one_one_blend_draws: u64,
    pub feedback_draws: u64,
    pub feedback_reasons: ExactFeedbackBreakdown,
    dummy_tex: CachedTexture,
    descriptor_pool: vk::DescriptorPool,
    desc_sets_allocated: u32,
    upload_staging_buf: Option<GpuBuffer>,
    staging_gpu_cursor: u64,
    pending_upload_bytes: Vec<u8>,
    pending_tex_uploads: Vec<PendingTexUpload>,
    pending_rt_copies: Vec<PendingRtCopy>,
    batch_bindings: Vec<[vk::ImageView; MAX_MIP_LEVELS]>,
    batch_desc_dedup: FxHashMap<[u64; DESC_VIEW_SLOTS], vk::DescriptorSet>,
    phase_pinned_keys: Vec<TexCacheKey>,
    deferred_destroys: Vec<CachedTexture>,
}

impl GsTextureCache {
    pub fn new(ctx: &mut VulkanContext) -> Result<Self, VulkanGsError> {
        let dummy_key = TexCacheKey {
            tbp: u32::MAX,
            tbw: 0,
            psm: PixelFormat::Psmct32,
            width: 1,
            height: 1,
            clut_hash: 0,
            texa_key: 0,
        };
        let mut dummy_tex = CachedTexture::new(ctx, dummy_key, PageMask::EMPTY, 0, 0, 0, 0)?;

        // Clear `dummy_tex` to (0,0,0,0) and leave it permanently in `SHADER_READ_ONLY_OPTIMAL`.
        let range = color_subresource_range();
        let clear = vk::ClearColorValue {
            float32: [0.0, 0.0, 0.0, 0.0],
        };
        ctx.submit_and_wait_with_reason(VkSubmitReason::Upload, |device, cmd| {
            cmd_image_barrier(
                device,
                cmd,
                dummy_tex.image,
                vk::ImageAspectFlags::COLOR,
                vk::ImageLayout::UNDEFINED,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                vk::AccessFlags::empty(),
                vk::AccessFlags::TRANSFER_WRITE,
                vk::PipelineStageFlags::TOP_OF_PIPE,
                vk::PipelineStageFlags::TRANSFER,
            );
            // SAFETY: `dummy_tex.image` is in `TRANSFER_DST_OPTIMAL` with `TRANSFER_DST` usage.
            unsafe {
                device.cmd_clear_color_image(
                    cmd,
                    dummy_tex.image,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    &clear,
                    &[range],
                );
            }
            cmd_image_barrier(
                device,
                cmd,
                dummy_tex.image,
                vk::ImageAspectFlags::COLOR,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                vk::AccessFlags::TRANSFER_WRITE,
                vk::AccessFlags::SHADER_READ,
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::FRAGMENT_SHADER,
            );
            Ok(())
        })?;
        dummy_tex.initialized = true;

        let pool_sizes = [vk::DescriptorPoolSize::default()
            .ty(vk::DescriptorType::SAMPLED_IMAGE)
            .descriptor_count(MAX_BATCH_DESCRIPTOR_SETS * TOTAL_DESCRIPTOR_BINDINGS)];
        let pool_info = vk::DescriptorPoolCreateInfo::default()
            .max_sets(MAX_BATCH_DESCRIPTOR_SETS)
            .pool_sizes(&pool_sizes);
        // SAFETY: `ctx.device` is valid and pool limits are positive and bounded.
        let descriptor_pool = match unsafe { ctx.device.create_descriptor_pool(&pool_info, None) } {
            Ok(p) => p,
            Err(err) => {
                let mut d = dummy_tex;
                d.destroy(ctx);
                return Err(VulkanGsError::VkCall("vkCreateDescriptorPool", err));
            }
        };

        Ok(Self {
            entries: FxHashMap::default(),
            total_bytes: 0,
            max_entries: MAX_CACHED_TEXTURES,
            max_bytes: MAX_TEX_CACHE_BYTES,
            lru_clock: 1,
            hits: 0,
            misses: 0,
            evictions: 0,
            rt_fast_copies: 0,
            render_passes_total: 0,
            channel_shuffles_folded: 0,
            channel_shuffle_strips: 0,
            cpu_rt_readbacks: 0,
            cpu_rb_reasons: CpuReadbackBreakdown::default(),
            tex_in_rt_reasons: TexInRtBreakdown::default(),
            dual_src_draws: 0,
            one_one_blend_draws: 0,
            feedback_draws: 0,
            feedback_reasons: ExactFeedbackBreakdown::default(),
            dummy_tex,
            descriptor_pool,
            desc_sets_allocated: 0,
            upload_staging_buf: None,
            staging_gpu_cursor: 0,
            pending_upload_bytes: Vec::with_capacity(256 * 1024),
            pending_tex_uploads: Vec::with_capacity(64),
            pending_rt_copies: Vec::with_capacity(16),
            batch_bindings: Vec::with_capacity(64),
            batch_desc_dedup: FxHashMap::default(),
            phase_pinned_keys: Vec::with_capacity(32),
            deferred_destroys: Vec::new(),
        })
    }

    #[inline]
    pub fn dummy_view(&self) -> vk::ImageView {
        self.dummy_tex.view
    }

    #[inline]
    pub fn stats(&self) -> TexCacheStats {
        TexCacheStats {
            entries: self.entries.len(),
            bytes_used: self.total_bytes,
            hits: self.hits,
            misses: self.misses,
            evictions: self.evictions,
            rt_fast_copies: self.rt_fast_copies,
            render_passes_total: self.render_passes_total,
            channel_shuffles_folded: self.channel_shuffles_folded,
            channel_shuffle_strips: self.channel_shuffle_strips,
            cpu_rt_readbacks: self.cpu_rt_readbacks,
            dual_src_draws: self.dual_src_draws,
            feedback_draws: self.feedback_draws,
        }
    }

    /// Override LRU limits (used by deterministic eviction unit tests).
    #[cfg(test)]
    pub fn set_limits_for_test(&mut self, max_entries: usize, max_bytes: u64) {
        self.max_entries = max_entries.max(1);
        self.max_bytes = max_bytes.max(64);
    }

    #[inline]
    pub fn pending_upload_bytes_len(&self) -> usize {
        self.pending_upload_bytes.len()
    }

    #[inline]
    pub fn can_fit_staging(&self, bytes: u64) -> bool {
        self.upload_staging_buf
            .as_ref()
            .is_none_or(|b| self.staging_gpu_cursor.saturating_add(bytes) <= b.size_bytes)
    }

    #[inline]
    pub fn desc_sets_remaining(&self) -> u32 {
        MAX_BATCH_DESCRIPTOR_SETS.saturating_sub(self.desc_sets_allocated)
    }

    #[inline]
    pub fn deferred_destroy_count(&self) -> usize {
        self.deferred_destroys.len()
    }

    #[inline]
    fn record_phase_pin(&mut self, key: TexCacheKey) {
        if self.phase_pinned_keys.last().copied() != Some(key) {
            self.phase_pinned_keys.push(key);
        }
    }

    /// Pin every texture referenced by the current phase to `submit_epoch` right before recording
    /// into that submit's open command buffer (protects entries even if a cap-flush advanced
    /// `submit_epoch` after `prepare_*` ran).
    pub fn commit_phase_pins(&mut self, submit_epoch: u64) {
        for &key in &self.phase_pinned_keys {
            if let Some(entry) = self.entries.get_mut(&key) {
                entry.pinned_submit = submit_epoch;
            }
        }
    }

    #[inline]
    pub fn has_pending_transfers(&self) -> bool {
        !self.pending_tex_uploads.is_empty() || !self.pending_rt_copies.is_empty()
    }

    #[inline]
    pub fn batch_binding_views(&self, binding_id: u32) -> Option<[vk::ImageView; MAX_MIP_LEVELS]> {
        self.batch_bindings.get(binding_id as usize).copied()
    }

    /// Register a 7-mip `[vk::ImageView; 7]` binding chain for the current batch and return its ID.
    pub fn register_batch_binding(&mut self, views: [vk::ImageView; MAX_MIP_LEVELS]) -> u32 {
        // Deduplicate against the immediately previous binding to encourage draw coalescing.
        if let Some(last) = self.batch_bindings.last() {
            if *last == views {
                return (self.batch_bindings.len() - 1) as u32;
            }
        }
        let id = self.batch_bindings.len() as u32;
        self.batch_bindings.push(views);
        id
    }

    /// Fetch or decode-and-stage one mip level from `edram` into the Source Pool.
    /// Returns `(image_view, max_alpha)` for static `H1` `C <= 0x80` checking.
    #[allow(clippy::too_many_arguments)]
    pub fn prepare_from_edram(
        &mut self,
        ctx: &mut VulkanContext,
        edram: &GsVram,
        key: TexCacheKey,
        level_mask: PageMask,
        epoch_digest: u64,
        texa: TexAReg,
        palette: Option<&ResolvedPalette>,
        phase_id: u64,
        submit_epoch: u64,
    ) -> Result<(vk::ImageView, u8), VulkanGsError> {
        self.lru_clock = self.lru_clock.wrapping_add(1).max(1);
        let tick = self.lru_clock;

        if let Some(entry) = self.entries.get_mut(&key) {
            if entry.rt_write_gen == 0
                && entry.page_mask == level_mask
                && entry.epoch_digest == epoch_digest
            {
                entry.lru_tick = tick;
                entry.pinned_phase = phase_id;
                entry.pinned_submit = submit_epoch;
                let res = (entry.view, entry.max_alpha);
                self.hits += 1;
                self.record_phase_pin(key);
                return Ok(res);
            }
        }

        self.misses += 1;
        let (dst_image, view, was_initialized) = self.acquire_or_reuse_slot(
            ctx,
            key,
            level_mask,
            epoch_digest,
            0,
            0,
            tick,
            phase_id,
            submit_epoch,
        )?;
        self.record_phase_pin(key);

        // Align staging offset to 4 bytes and decode swizzled eDRAM pixels directly into staging.
        let staging_offset = self.pending_upload_bytes.len();
        let pixel_bytes = (key.width as usize) * (key.height as usize) * 4;
        self.pending_upload_bytes
            .resize(staging_offset + pixel_bytes, 0);
        let dst_slice =
            &mut self.pending_upload_bytes[staging_offset..staging_offset + pixel_bytes];
        let max_alpha = decode_level_to_rgba8(
            edram, key.psm, key.tbp, key.tbw, key.width, key.height, texa, palette, dst_slice,
        );
        if let Some(entry) = self.entries.get_mut(&key) {
            entry.max_alpha = max_alpha;
        }

        self.pending_tex_uploads.push(PendingTexUpload {
            dst_image,
            width: key.width,
            height: key.height,
            staging_offset: staging_offset as u64,
            was_initialized,
        });
        Ok((view, max_alpha))
    }

    /// Fetch or schedule a zero-readback `vkCmdCopyImage` Tex-in-RT copy (`PSMCT32` raw storage,
    /// shared by both `PSMCT32` and shader-expanded `PSMCT24`), keyed by `primary_write_gen`,
    /// `sibling_write_gen`, and `epoch_digest` so any subsequent write to either RT forces a
    /// fresh GPU copy.
    #[allow(clippy::too_many_arguments)]
    pub fn prepare_from_rt_copy(
        &mut self,
        ctx: &mut VulkanContext,
        spec: RtCopySpec,
        key: TexCacheKey,
        level_mask: PageMask,
        epoch_digest: u64,
        phase_id: u64,
        submit_epoch: u64,
    ) -> Result<(vk::ImageView, u8), VulkanGsError> {
        debug_assert_eq!(key.psm, PixelFormat::Psmct32);
        debug_assert!(spec.primary_write_gen >= 1);
        debug_assert!(spec.primary_count >= 1 && usize::from(spec.primary_count) <= 2);
        debug_assert!(usize::from(spec.sibling_count) <= 3);
        self.lru_clock = self.lru_clock.wrapping_add(1).max(1);
        let tick = self.lru_clock;

        if let Some(entry) = self.entries.get_mut(&key) {
            if entry.rt_write_gen == spec.primary_write_gen
                && entry.sibling_write_gen == spec.sibling_write_gen
                && entry.page_mask == level_mask
                && entry.epoch_digest == epoch_digest
            {
                entry.lru_tick = tick;
                entry.pinned_phase = phase_id;
                entry.pinned_submit = submit_epoch;
                let res = (entry.view, entry.max_alpha);
                self.hits += 1;
                self.record_phase_pin(key);
                return Ok(res);
            }
        }

        self.misses += 1;
        self.rt_fast_copies += 1;
        let (dst_image, view, was_initialized) = self.acquire_or_reuse_slot(
            ctx,
            key,
            level_mask,
            epoch_digest,
            spec.primary_write_gen,
            spec.sibling_write_gen,
            tick,
            phase_id,
            submit_epoch,
        )?;
        self.record_phase_pin(key);
        if let Some(entry) = self.entries.get_mut(&key) {
            entry.max_alpha = 0xFF;
        }

        self.pending_rt_copies.push(PendingRtCopy {
            spec,
            dst_image,
            was_initialized,
        });
        Ok((view, 0xFF))
    }

    #[allow(clippy::too_many_arguments)]
    fn acquire_or_reuse_slot(
        &mut self,
        ctx: &mut VulkanContext,
        key: TexCacheKey,
        level_mask: PageMask,
        epoch_digest: u64,
        rt_write_gen: u64,
        sibling_write_gen: u64,
        tick: u64,
        phase_id: u64,
        submit_epoch: u64,
    ) -> Result<(vk::Image, vk::ImageView, bool), VulkanGsError> {
        // Reuse existing stale image in place when not pinned by the active unrecorded phase.
        // Cross-phase in-place reuse inside the same open command buffer is synchronized by a
        // `SHADER_READ_ONLY_OPTIMAL [FRAGMENT_SHADER] -> TRANSFER_DST_OPTIMAL [TRANSFER]` barrier.
        if let Some(existing) = self.entries.get_mut(&key) {
            if existing.pinned_phase != phase_id {
                let was_initialized = existing.initialized;
                existing.page_mask = level_mask;
                existing.epoch_digest = epoch_digest;
                existing.rt_write_gen = rt_write_gen;
                existing.sibling_write_gen = sibling_write_gen;
                existing.lru_tick = tick;
                existing.initialized = true;
                existing.pinned_phase = phase_id;
                existing.pinned_submit = submit_epoch;
                return Ok((existing.image, existing.view, was_initialized));
            }
        }
        // If replacing a same-key entry pinned in the current phase, retire the old entry safely
        // until `on_submit_completed` (after `vkWaitForFences`).
        if let Some(old) = self.entries.remove(&key) {
            self.total_bytes = self.total_bytes.saturating_sub(old.byte_size);
            self.deferred_destroys.push(old);
        }

        let new_bytes = u64::from(key.width.max(1)) * u64::from(key.height.max(1)) * 4;
        self.evict_lru_if_needed(new_bytes, phase_id, submit_epoch);

        let mut tex = CachedTexture::new(
            ctx,
            key,
            level_mask,
            epoch_digest,
            tick,
            phase_id,
            submit_epoch,
        )?;
        tex.rt_write_gen = rt_write_gen;
        tex.sibling_write_gen = sibling_write_gen;
        tex.initialized = true;
        let image = tex.image;
        let view = tex.view;
        self.total_bytes = self.total_bytes.saturating_add(tex.byte_size);
        self.entries.insert(key, tex);
        Ok((image, view, false))
    }

    fn evict_lru_if_needed(&mut self, incoming_bytes: u64, phase_id: u64, submit_epoch: u64) {
        while self.entries.len() >= self.max_entries
            || (self.total_bytes.saturating_add(incoming_bytes) > self.max_bytes
                && !self.entries.is_empty())
        {
            let victim = self
                .entries
                .iter()
                .filter(|(_, e)| e.pinned_phase != phase_id && e.pinned_submit != submit_epoch)
                .min_by_key(|(_, e)| e.lru_tick)
                .map(|(&k, _)| k);
            let Some(victim_key) = victim else {
                break;
            };
            if let Some(old) = self.entries.remove(&victim_key) {
                self.total_bytes = self.total_bytes.saturating_sub(old.byte_size);
                self.evictions += 1;
                self.deferred_destroys.push(old);
            }
        }
    }

    /// Upload all pending CPU staging bytes into the next disjoint region of the reusable
    /// `CpuToGpu` staging buffer (advancing `staging_gpu_cursor` so earlier phases in the same
    /// open command buffer are never overwritten).
    pub fn upload_staging_buffer(&mut self, ctx: &mut VulkanContext) -> Result<(), VulkanGsError> {
        if self.pending_upload_bytes.is_empty() {
            return Ok(());
        }
        let required = self.pending_upload_bytes.len() as u64;
        let base_offset = self.staging_gpu_cursor;
        let end_offset = base_offset.saturating_add(required);
        let needs_alloc = match &self.upload_staging_buf {
            Some(buf) => buf.size_bytes < end_offset,
            None => true,
        };
        if needs_alloc {
            debug_assert!(
                self.upload_staging_buf.is_none() || !ctx.is_cmd_open(),
                "cannot reallocate active texture staging buffer while command buffer is open"
            );
            if let Some(mut old) = self.upload_staging_buf.take() {
                old.destroy(ctx);
            }
            let alloc_size = end_offset.max(4 * 1024 * 1024).next_power_of_two();
            self.upload_staging_buf = Some(GpuBuffer::new(
                ctx,
                "ps2_gs_tex_staging_buf",
                alloc_size,
                vk::BufferUsageFlags::TRANSFER_SRC,
                MemoryLocation::CpuToGpu,
            )?);
        }
        if let Some(ref mut buf) = self.upload_staging_buf {
            buf.write_bytes_at(base_offset, &self.pending_upload_bytes)?;
        }
        if base_offset > 0 {
            for up in &mut self.pending_tex_uploads {
                up.staging_offset = up.staging_offset.saturating_add(base_offset);
            }
        }
        self.staging_gpu_cursor = (end_offset + 15) & !15;
        Ok(())
    }

    /// Retrieve or allocate a deduplicated 8-binding `VkDescriptorSet` (`0..=6` mip/src/clut + `7` `dst_snap`).
    pub fn get_or_alloc_descriptor_set(
        &mut self,
        device: &ash::Device,
        desc_set_layout: vk::DescriptorSetLayout,
        views: [vk::ImageView; DESC_VIEW_SLOTS],
    ) -> Result<vk::DescriptorSet, VulkanGsError> {
        let raw_key: [u64; DESC_VIEW_SLOTS] =
            core::array::from_fn(|i| vk::Handle::as_raw(views[i]));
        if let Some(&existing) = self.batch_desc_dedup.get(&raw_key) {
            return Ok(existing);
        }

        let layouts = [desc_set_layout];
        let alloc_info = vk::DescriptorSetAllocateInfo::default()
            .descriptor_pool(self.descriptor_pool)
            .set_layouts(&layouts);
        // SAFETY: Caller verified `desc_sets_remaining() >= phase_draws` before recording phase.
        let sets = unsafe { device.allocate_descriptor_sets(&alloc_info) }
            .map_err(|err| VulkanGsError::VkCall("vkAllocateDescriptorSets", err))?;
        let set = sets[0];
        self.desc_sets_allocated = self.desc_sets_allocated.saturating_add(1);

        let image_infos: [vk::DescriptorImageInfo; DESC_VIEW_SLOTS] = core::array::from_fn(|i| {
            vk::DescriptorImageInfo::default()
                .sampler(vk::Sampler::null())
                .image_view(views[i])
                .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
        });
        let writes: [vk::WriteDescriptorSet<'_>; DESC_VIEW_SLOTS] = core::array::from_fn(|i| {
            vk::WriteDescriptorSet::default()
                .dst_set(set)
                .dst_binding(i as u32)
                .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
                .image_info(core::slice::from_ref(&image_infos[i]))
        });
        // SAFETY: Every `views[i]` is a live `R8G8B8A8_UNORM` sampled image view (cached/target/feedback/dummy).
        unsafe {
            device.update_descriptor_sets(&writes, &[]);
        }
        self.batch_desc_dedup.insert(raw_key, set);
        Ok(set)
    }

    /// Record all queued CPU->GPU staging texture uploads and `PSMCT32` Tex-in-RT GPU copies
    /// prior to beginning render passes in the active command buffer.
    pub fn record_pending_transfers(&self, device: &ash::Device, cmd: vk::CommandBuffer) {
        if let Some(ref staging) = self.upload_staging_buf {
            for up in &self.pending_tex_uploads {
                let (old_layout, src_access, src_stage) = if up.was_initialized {
                    (
                        vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                        vk::AccessFlags::SHADER_READ,
                        vk::PipelineStageFlags::FRAGMENT_SHADER,
                    )
                } else {
                    (
                        vk::ImageLayout::UNDEFINED,
                        vk::AccessFlags::empty(),
                        vk::PipelineStageFlags::TOP_OF_PIPE,
                    )
                };
                cmd_image_barrier(
                    device,
                    cmd,
                    up.dst_image,
                    vk::ImageAspectFlags::COLOR,
                    old_layout,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    src_access,
                    vk::AccessFlags::TRANSFER_WRITE,
                    src_stage,
                    vk::PipelineStageFlags::TRANSFER,
                );
                let region = vk::BufferImageCopy::default()
                    .buffer_offset(up.staging_offset)
                    .buffer_row_length(up.width)
                    .buffer_image_height(up.height)
                    .image_subresource(color_subresource_layers())
                    .image_offset(vk::Offset3D { x: 0, y: 0, z: 0 })
                    .image_extent(vk::Extent3D {
                        width: up.width,
                        height: up.height,
                        depth: 1,
                    });
                // SAFETY: `up.dst_image` is in `TRANSFER_DST_OPTIMAL` and `staging.buffer` holds
                // `width * height * 4` RGBA8 bytes at `up.staging_offset`.
                unsafe {
                    device.cmd_copy_buffer_to_image(
                        cmd,
                        staging.buffer,
                        up.dst_image,
                        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                        &[region],
                    );
                }
                cmd_image_barrier(
                    device,
                    cmd,
                    up.dst_image,
                    vk::ImageAspectFlags::COLOR,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                    vk::AccessFlags::TRANSFER_WRITE,
                    vk::AccessFlags::SHADER_READ,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::PipelineStageFlags::FRAGMENT_SHADER,
                );
            }
        }

        for copy in &self.pending_rt_copies {
            let (old_layout, src_access, src_stage) = if copy.was_initialized {
                (
                    vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                    vk::AccessFlags::SHADER_READ,
                    vk::PipelineStageFlags::FRAGMENT_SHADER,
                )
            } else {
                (
                    vk::ImageLayout::UNDEFINED,
                    vk::AccessFlags::empty(),
                    vk::PipelineStageFlags::TOP_OF_PIPE,
                )
            };
            let spec = copy.spec;
            let distinct_sibling = spec.sibling_image.filter(|&sib| sib != spec.primary_image);

            cmd_image_barrier(
                device,
                cmd,
                spec.primary_image,
                vk::ImageAspectFlags::COLOR,
                vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                vk::AccessFlags::COLOR_ATTACHMENT_WRITE,
                vk::AccessFlags::TRANSFER_READ,
                vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
                vk::PipelineStageFlags::TRANSFER,
            );
            if let Some(sib_img) = distinct_sibling {
                cmd_image_barrier(
                    device,
                    cmd,
                    sib_img,
                    vk::ImageAspectFlags::COLOR,
                    vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    vk::AccessFlags::COLOR_ATTACHMENT_WRITE,
                    vk::AccessFlags::TRANSFER_READ,
                    vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
                    vk::PipelineStageFlags::TRANSFER,
                );
            }
            cmd_image_barrier(
                device,
                cmd,
                copy.dst_image,
                vk::ImageAspectFlags::COLOR,
                old_layout,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                src_access,
                vk::AccessFlags::TRANSFER_WRITE,
                src_stage,
                vk::PipelineStageFlags::TRANSFER,
            );

            if spec.clear_zero_first {
                let clear = vk::ClearColorValue {
                    float32: [0.0, 0.0, 0.0, 0.0],
                };
                let range = color_subresource_range();
                // SAFETY: `copy.dst_image` is in `TRANSFER_DST_OPTIMAL` with `TRANSFER_DST` usage.
                unsafe {
                    device.cmd_clear_color_image(
                        cmd,
                        copy.dst_image,
                        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                        &clear,
                        &[range],
                    );
                }
                // Order the clear strictly before subsequent `cmd_copy_image` writes (no WAW hazard).
                cmd_image_barrier(
                    device,
                    cmd,
                    copy.dst_image,
                    vk::ImageAspectFlags::COLOR,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    vk::AccessFlags::TRANSFER_WRITE,
                    vk::AccessFlags::TRANSFER_WRITE,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::PipelineStageFlags::TRANSFER,
                );
            }

            let to_vk_copy = |r: RtCopyRect| -> vk::ImageCopy {
                vk::ImageCopy::default()
                    .src_subresource(color_subresource_layers())
                    .src_offset(vk::Offset3D {
                        x: r.src_x as i32,
                        y: r.src_y as i32,
                        z: 0,
                    })
                    .dst_subresource(color_subresource_layers())
                    .dst_offset(vk::Offset3D {
                        x: r.dst_x as i32,
                        y: r.dst_y as i32,
                        z: 0,
                    })
                    .extent(vk::Extent3D {
                        width: r.width,
                        height: r.height,
                        depth: 1,
                    })
            };

            let p_count = usize::from(spec.primary_count).min(spec.primary_rects.len());
            if p_count > 0 {
                let mut vk_regions = [vk::ImageCopy::default(); 2];
                for i in 0..p_count {
                    vk_regions[i] = to_vk_copy(spec.primary_rects[i]);
                }
                // SAFETY: `primary_image` is in `TRANSFER_SRC_OPTIMAL`, `dst_image` is a distinct
                // Source Pool image in `TRANSFER_DST_OPTIMAL`, and every region was bounds-checked.
                unsafe {
                    device.cmd_copy_image(
                        cmd,
                        spec.primary_image,
                        vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                        copy.dst_image,
                        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                        &vk_regions[..p_count],
                    );
                }
            }

            let s_count = usize::from(spec.sibling_count).min(spec.sibling_rects.len());
            if let (Some(sib_img), true) = (spec.sibling_image, s_count > 0) {
                let mut vk_regions = [vk::ImageCopy::default(); 3];
                for i in 0..s_count {
                    vk_regions[i] = to_vk_copy(spec.sibling_rects[i]);
                }
                // SAFETY: `sib_img` is in `TRANSFER_SRC_OPTIMAL`, `dst_image` is distinct in
                // `TRANSFER_DST_OPTIMAL`, and all sibling regions (including bottom-right `(0, 32)`)
                // were bounds-checked against `sibling.width x sibling.height`.
                unsafe {
                    device.cmd_copy_image(
                        cmd,
                        sib_img,
                        vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                        copy.dst_image,
                        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                        &vk_regions[..s_count],
                    );
                }
            }

            cmd_image_barrier(
                device,
                cmd,
                spec.primary_image,
                vk::ImageAspectFlags::COLOR,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                vk::AccessFlags::TRANSFER_READ,
                vk::AccessFlags::COLOR_ATTACHMENT_READ | vk::AccessFlags::COLOR_ATTACHMENT_WRITE,
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
            );
            if let Some(sib_img) = distinct_sibling {
                cmd_image_barrier(
                    device,
                    cmd,
                    sib_img,
                    vk::ImageAspectFlags::COLOR,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                    vk::AccessFlags::TRANSFER_READ,
                    vk::AccessFlags::COLOR_ATTACHMENT_READ
                        | vk::AccessFlags::COLOR_ATTACHMENT_WRITE,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
                );
            }
            cmd_image_barrier(
                device,
                cmd,
                copy.dst_image,
                vk::ImageAspectFlags::COLOR,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                vk::AccessFlags::TRANSFER_WRITE,
                vk::AccessFlags::SHADER_READ,
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::FRAGMENT_SHADER,
            );
        }
    }

    /// Clear per-phase transfer and binding queues after recording a phase into the open command
    /// buffer (keeps descriptor sets, staging cursor, and deferred destroys alive until submit).
    pub fn finish_phase(&mut self) {
        self.pending_upload_bytes.clear();
        self.pending_tex_uploads.clear();
        self.pending_rt_copies.clear();
        self.batch_bindings.clear();
        self.phase_pinned_keys.clear();
    }

    /// Reset per-submit descriptor pool, staging ring cursor, and destroy evicted textures once
    /// `vkWaitForFences` (or `device_wait_idle`) has guaranteed the GPU is idle.
    pub fn on_submit_completed(&mut self, ctx: &mut VulkanContext) -> Result<(), VulkanGsError> {
        if self.desc_sets_allocated > 0 || !self.batch_desc_dedup.is_empty() {
            // SAFETY: Caller verified GPU is idle before resetting `descriptor_pool`.
            unsafe {
                ctx.device
                    .reset_descriptor_pool(
                        self.descriptor_pool,
                        vk::DescriptorPoolResetFlags::empty(),
                    )
                    .map_err(|err| VulkanGsError::VkCall("vkResetDescriptorPool", err))?;
            }
            self.batch_desc_dedup.clear();
            self.desc_sets_allocated = 0;
        }
        self.staging_gpu_cursor = 0;
        for mut old in self.deferred_destroys.drain(..) {
            old.destroy(ctx);
        }
        Ok(())
    }

    /// Clear all cached textures (on `GsBackend::reset`), preserving `dummy_tex` and descriptor pool.
    pub fn reset(&mut self, ctx: &mut VulkanContext) {
        // SAFETY: Ensure GPU is idle before destroying cached textures.
        unsafe {
            let _ = ctx.device.device_wait_idle();
        }
        self.finish_phase();
        let _ = self.on_submit_completed(ctx);
        let keys: Vec<TexCacheKey> = self.entries.keys().copied().collect();
        for k in keys {
            if let Some(mut tex) = self.entries.remove(&k) {
                tex.destroy(ctx);
            }
        }
        self.total_bytes = 0;
        self.lru_clock = 1;
        self.hits = 0;
        self.misses = 0;
        self.evictions = 0;
        self.rt_fast_copies = 0;
        self.render_passes_total = 0;
        self.channel_shuffles_folded = 0;
        self.channel_shuffle_strips = 0;
        self.cpu_rt_readbacks = 0;
        self.cpu_rb_reasons = CpuReadbackBreakdown::default();
        self.tex_in_rt_reasons = TexInRtBreakdown::default();
        self.dual_src_draws = 0;
        self.one_one_blend_draws = 0;
        self.feedback_draws = 0;
        self.feedback_reasons = ExactFeedbackBreakdown::default();
    }

    /// Destroy all Vulkan resources owned by `GsTextureCache` before `VulkanContext::drop`.
    pub fn destroy(&mut self, ctx: &mut VulkanContext) {
        self.reset(ctx);
        if let Some(mut sb) = self.upload_staging_buf.take() {
            sb.destroy(ctx);
        }
        self.dummy_tex.destroy(ctx);
        // SAFETY: GPU is idle and no descriptor sets outlive the pool.
        unsafe {
            ctx.device
                .destroy_descriptor_pool(self.descriptor_pool, None);
        }
    }
}

/// Decode one swizzled GS eDRAM mip level into linear `R8G8B8A8_UNORM` bytes matching `texture.rs`.
/// Returns the maximum alpha channel value across all decoded texels (`0..=255`).
#[allow(clippy::too_many_arguments)]
pub fn decode_level_to_rgba8(
    edram: &GsVram,
    psm: PixelFormat,
    tbp: u32,
    tbw: u32,
    width: u32,
    height: u32,
    texa: TexAReg,
    palette: Option<&ResolvedPalette>,
    dst_rgba: &mut [u8],
) -> u8 {
    debug_assert_eq!(dst_rgba.len(), (width as usize) * (height as usize) * 4);
    let mut out_idx = 0usize;
    let mut max_a = 0u8;
    match psm {
        PixelFormat::Psmct32 | PixelFormat::Psmz32 => {
            for y in 0..height {
                for x in 0..width {
                    let word = edram.read_pixel_raw(psm, tbp, tbw, x, y);
                    let bytes = word.to_le_bytes();
                    max_a = max_a.max(bytes[3]);
                    dst_rgba[out_idx..out_idx + 4].copy_from_slice(&bytes);
                    out_idx += 4;
                }
            }
        }
        PixelFormat::Psmct24 | PixelFormat::Psmz24 => {
            for y in 0..height {
                for x in 0..width {
                    let word = edram.read_pixel_raw(psm, tbp, tbw, x, y);
                    let px = expand_rgb24_with_texa(word, texa);
                    max_a = max_a.max(px[3]);
                    dst_rgba[out_idx..out_idx + 4].copy_from_slice(&px);
                    out_idx += 4;
                }
            }
        }
        PixelFormat::Psmct16
        | PixelFormat::Psmct16s
        | PixelFormat::Psmz16
        | PixelFormat::Psmz16s => {
            for y in 0..height {
                for x in 0..width {
                    let raw = edram.read_pixel_raw(psm, tbp, tbw, x, y) as u16;
                    let px = expand_rgb5551_with_texa(raw, texa);
                    max_a = max_a.max(px[3]);
                    dst_rgba[out_idx..out_idx + 4].copy_from_slice(&px);
                    out_idx += 4;
                }
            }
        }
        PixelFormat::Psmt8 | PixelFormat::Psmt8h => {
            let entries = palette.map(|p| &p.entries);
            for y in 0..height {
                for x in 0..width {
                    let idx = (edram.read_pixel_raw(psm, tbp, tbw, x, y) as usize) & 0xFF;
                    let px = entries.map_or([0, 0, 0, 0x80], |tbl| tbl[idx]);
                    max_a = max_a.max(px[3]);
                    dst_rgba[out_idx..out_idx + 4].copy_from_slice(&px);
                    out_idx += 4;
                }
            }
        }
        PixelFormat::Psmt4 | PixelFormat::Psmt4hl | PixelFormat::Psmt4hh => {
            let entries = palette.map(|p| &p.entries);
            for y in 0..height {
                for x in 0..width {
                    let idx = (edram.read_pixel_raw(psm, tbp, tbw, x, y) as usize) & 0x0F;
                    let px = entries.map_or([0, 0, 0, 0x80], |tbl| tbl[idx]);
                    max_a = max_a.max(px[3]);
                    dst_rgba[out_idx..out_idx + 4].copy_from_slice(&px);
                    out_idx += 4;
                }
            }
        }
    }
    max_a
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vram_page_table_tracks_epochs_cpu_gpu_dirty_and_owners() {
        let mut tbl = VramPageTable::new();
        let m0 = compute_page_mask(0, 1, PixelFormat::Psmct32, 0, 0, 64, 32); // page 0
        let m1 = compute_page_mask(32, 1, PixelFormat::Psmct32, 0, 0, 64, 32); // page 1

        let d_init = tbl.epoch_digest(m0);
        tbl.mark_cpu_written(m0, PixelFormat::Psmct32);
        assert!(tbl.cpu_dirty_mask().contains(0));
        assert!(!tbl.gpu_dirty_mask().contains(0));
        let d_cpu = tbl.epoch_digest(m0);
        assert_ne!(d_init, d_cpu);

        tbl.mark_gpu_color_written(m0.union(m1), 0, PixelFormat::Psmct32);
        assert!(!tbl.cpu_dirty_mask().contains(0));
        assert!(tbl.gpu_dirty_mask().contains(0) && tbl.gpu_dirty_mask().contains(1));
        assert!(tbl.all_pages_gpu_owned_by(m0.union(m1), 0));
        let (owners, len) = tbl.gpu_dirty_owners(m0.union(m1));
        assert_eq!(len, 1);
        assert_eq!(owners[0], 0);
        let d_gpu = tbl.epoch_digest(m0);
        assert_ne!(d_cpu, d_gpu);

        // Resolving page 1 to CPU clears gpu_dirty without bumping write_epoch.
        tbl.mark_gpu_color_resolved_to_cpu(m1, 0);
        assert!(tbl.gpu_dirty_mask().contains(0));
        assert!(!tbl.gpu_dirty_mask().contains(1));
        assert_eq!(tbl.epoch_digest(m0), d_gpu);
    }

    #[test]
    fn vram_page_table_isolates_psmz24_depth_from_psmt8h_upper8_writes() {
        let mut tbl = VramPageTable::new();
        let z_mask = compute_page_mask(140 * 32, 2, PixelFormat::Psmz24, 0, 0, 128, 64);

        // GPU depth writes to PSMZ24 at ZBP=140.
        tbl.mark_gpu_depth_written(z_mask, 140, PixelFormat::Psmz24);
        assert!(tbl.depth_gpu_dirty_mask().contains(140));
        assert!(!tbl.depth_cpu_dirty_mask().contains(140));
        assert_eq!(tbl.page(140).owner_zbp, 140);
        assert_eq!(tbl.page(140).coherent_zbp, 140);
        assert_eq!(tbl.page(140).active_z_psm, Some(PixelFormat::Psmz24));

        // Guardrail #2: TRXDIR=0 in PSMT8H touches only bits [31:24] and MUST NOT dirty PSMZ24!
        assert!(!tbl.intersects_conflicting_depth_gpu_dirty(z_mask, PixelFormat::Psmt8h));
        tbl.mark_cpu_written(z_mask, PixelFormat::Psmt8h);
        assert!(tbl.cpu_dirty_mask().contains(140));
        assert!(tbl.depth_gpu_dirty_mask().contains(140));
        assert!(!tbl.depth_cpu_dirty_mask().contains(140));
        assert_eq!(tbl.page(140).owner_zbp, 140);

        // Conversely, PSMZ32 occupies bits [31:0], so PSMT8H DOES conflict and marks depth_cpu_dirty.
        tbl.mark_gpu_depth_written(z_mask, 140, PixelFormat::Psmz32);
        assert!(tbl.intersects_conflicting_depth_gpu_dirty(z_mask, PixelFormat::Psmt8h));
        tbl.mark_cpu_written(z_mask, PixelFormat::Psmt8h);
        assert!(tbl.depth_cpu_dirty_mask().contains(140));
        assert!(!tbl.depth_gpu_dirty_mask().contains(140));

        // Guardrail #1: clearing color ownership on Z-clear clears gpu_dirty/coherent_fbp while
        // preserving cpu_dirty when partial-word (PSMZ24) vs clearing it when full-word (PSMZ32).
        tbl.mark_gpu_color_written(z_mask, 140, PixelFormat::Psmct32);
        tbl.clear_color_ownership_on_depth_clear(z_mask, true);
        assert!(!tbl.gpu_dirty_mask().contains(140));
        assert!(!tbl.cpu_dirty_mask().contains(140));
        assert_eq!(tbl.page(140).coherent_fbp, NO_OWNER);

        tbl.mark_cpu_written(z_mask, PixelFormat::Psmt8h);
        tbl.clear_color_ownership_on_depth_clear(z_mask, false);
        assert!(!tbl.gpu_dirty_mask().contains(140));
        assert!(tbl.cpu_dirty_mask().contains(140));
    }
}

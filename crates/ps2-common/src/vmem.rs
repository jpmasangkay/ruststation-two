//! Virtual memory constants, 4 GiB OS Fastmem Arena, and VEH/`sigaction` fault registry.
//!
//! Architecture (`docs/PS2_BLUEPRINT.md` §3 & §6):
//! - Reserves a contiguous 4 GiB (`0x1_0000_0000`-byte) `NOACCESS`/`PROT_NONE` virtual region
//!   (`fastmem_base`) backed by shared OS memory views for:
//!   * 32 MiB Main RDRAM aliased at `0x0000_0000` (KUSEG cached), `0x2000_0000` (KUSEG uncached),
//!     `0x3000_0000` (KUSEG UCAB), `0x8000_0000` (KSEG0), and `0xA000_0000` (KSEG1).
//!   * 16 KiB Scratchpad SRAM mapped RW at `0x7000_0000..=0x7000_3FFF` (with `0x7000_4000+` kept
//!     `NOACCESS` even under Windows 64 KiB allocation granularity and 16 KiB host pages).
//!   * 4 MiB System BIOS ROM mapped read-only at `0x1FC0_0000`, `0x9FC0_0000`, and `0xBFC0_0000`.
//! - All MMIO (`0x1000_0000+`, `0x1200_0000+`), VU memory (`0x1100_0000+`), IOP RAM (`0x1C00_0000+`),
//!   and unmapped regions stay `NOACCESS`/`PROT_NONE`, trapping JIT memory accesses to a lock-free
//!   VEH (`Windows`) / `sigaction` (`Unix`) handler that redirects `RIP` to a registered cold stub.
//! - [`ArenaView`] stores raw `(NonNull<u8>, len)` pointers (never a long-lived `&'static mut [u8]`)
//!   and mints short-lived `&[u8]`/`&mut [u8]` slices only when Rust code owns the arena (while
//!   JIT execution is suspended).
//! - Falls back cleanly to portable heap-backed [`GuestMemory::Owned`] when OS fastmem is disabled
//!   or unavailable.

use std::ops::{Deref, DerefMut};
use std::ptr::{null_mut, NonNull};
use std::sync::atomic::{AtomicPtr, AtomicUsize, Ordering};
use std::sync::{Arc, OnceLock};

use thiserror::Error;

#[cfg(unix)]
mod unix;
#[cfg(windows)]
mod windows;

/// Guest page size used by the Emotion Engine COP0 TLB and software `vtlb` (4 KB).
///
/// Reference: `ps2tek` ("EE COP0 -> TLB"): smallest page mask `0x000` maps 4 KB even/odd pages.
pub const GUEST_PAGE_SHIFT: usize = 12;
pub const GUEST_PAGE_SIZE: usize = 1 << GUEST_PAGE_SHIFT; // 4096 bytes
pub const GUEST_PAGE_MASK: u32 = (GUEST_PAGE_SIZE as u32) - 1;
pub const VTLB_PAGE_COUNT: usize = 1 << (32 - GUEST_PAGE_SHIFT); // 1,048,576 pages (4 GB)

/// Total 4 GiB virtual address span reserved by [`FastmemArena`].
pub const FASTMEM_ARENA_SIZE: usize = 1usize << 32;
/// 32 MiB EE Main RDRAM backing size (`ps2tek` `#memorymap`).
pub const FASTMEM_RAM_SIZE: usize = 32 * 1024 * 1024;
/// 16 KiB EE Scratchpad SRAM backing size (`ps2tek` `#memorymap`).
pub const FASTMEM_SCRATCHPAD_SIZE: usize = 16 * 1024;
/// 4 MiB System BIOS ROM backing size (`ps2tek` `#memorymap`).
pub const FASTMEM_BIOS_SIZE: usize = 4 * 1024 * 1024;

/// Maximum concurrent JIT execution threads registered in the lock-free fault table.
const MAX_ACTIVE_FASTMEM_SLOTS: usize = 64;

/// Virtual memory configuration for the emulation core.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct VmemConfig {
    /// Whether the OS-backed 4 GiB fastmem arena should be used when supported.
    pub enable_os_fastmem: bool,
}

/// Errors that can occur when initializing or managing the OS 4 GiB [`FastmemArena`].
#[derive(Debug, Error)]
pub enum FastmemError {
    /// Host platform does not support 4 GiB OS virtual-memory fastmem (e.g. 32-bit or non-Windows/Unix).
    #[error("OS fastmem is unsupported on this host platform")]
    UnsupportedPlatform,
    /// Host OS lacks required placeholder/aliasing APIs (e.g. Windows pre-1803 without `VirtualAlloc2`).
    #[error("required OS fastmem API `{0}` is unavailable")]
    MissingOsApi(&'static str),
    /// Host OS virtual-memory or shared-mapping call failed with an OS error code.
    #[error("OS fastmem call `{op}` failed (os error {code})")]
    OsCallFailed { op: &'static str, code: i32 },
    /// Host page size exceeds the 16 KiB maximum supported for Scratchpad isolation.
    #[error("unsupported host page size {0} bytes (maximum supported is 16384)")]
    UnsupportedHostPageSize(usize),
}

/// One registered JIT fastmem memory-access site inside the executable code cache.
///
/// The table passed to [`FastmemFaultGuard::enter`] MUST be sorted strictly ascending by
/// `fault_rip` so the signal/VEH handler can locate entries in $O(\log N)$ without allocations.
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct FastmemFaultSite {
    /// Exact host instruction pointer (`RIP`) of the potentially faulting fastmem load/store.
    pub fault_rip: usize,
    /// Cold slow-path stub address (`RIP`) to redirect execution to on a fastmem access violation.
    pub resume_rip: usize,
}

/// Thread-local active fastmem context published into [`ACTIVE_FASTMEM_SLOTS`] while JIT code
/// is executing. Uses atomics so a pre-allocated [`FastmemFaultSlot`] can re-arm across batches
/// with zero heap allocations.
#[repr(C)]
struct ActiveFastmemContext {
    arena_base: AtomicUsize,
    arena_len: usize,
    sites_ptr: AtomicUsize,
    sites_len: AtomicUsize,
    last_fault_rip: AtomicUsize,
}

static FAULT_HANDLER_INSTALLED: OnceLock<bool> = OnceLock::new();
static ACTIVE_FASTMEM_SLOTS: [AtomicPtr<ActiveFastmemContext>; MAX_ACTIVE_FASTMEM_SLOTS] =
    [const { AtomicPtr::new(null_mut()) }; MAX_ACTIVE_FASTMEM_SLOTS];

/// Install the process-global VEH (`Windows`) or `SIGSEGV`/`SIGBUS` (`Unix`) fastmem handler once.
pub fn ensure_fault_handler_installed() -> bool {
    *FAULT_HANDLER_INSTALLED.get_or_init(|| {
        #[cfg(all(windows, target_arch = "x86_64"))]
        {
            windows::install_veh_handler()
        }
        #[cfg(all(unix, target_arch = "x86_64"))]
        {
            unix::install_signal_handler()
        }
        #[cfg(not(any(
            all(windows, target_arch = "x86_64"),
            all(unix, target_arch = "x86_64")
        )))]
        {
            false
        }
    })
}

/// Async-signal-safe / VEH-safe lookup invoked by the OS fault handler when a memory access faults
/// at `(fault_rip, fault_addr)`. Returns `Some(resume_rip)` if the fault belongs to an active JIT
/// fastmem site inside a registered 4 GiB arena.
///
/// # Safety
/// Must only be called from the OS fault handler while the faulting thread's [`FastmemFaultGuard`]
/// or [`FastmemSlotGuard`] is live on the stack (guaranteeing `ActiveFastmemContext` and its
/// `sites` slice remain valid).
#[cfg(any(
    all(windows, target_arch = "x86_64"),
    all(unix, target_arch = "x86_64")
))]
pub(crate) unsafe fn lookup_fastmem_redirect(fault_rip: usize, fault_addr: usize) -> Option<usize> {
    for slot in &ACTIVE_FASTMEM_SLOTS {
        let ptr = slot.load(Ordering::Acquire);
        if ptr.is_null() {
            continue;
        }
        // SAFETY: Any non-null pointer stored in `ACTIVE_FASTMEM_SLOTS` points to a heap-pinned
        // `ActiveFastmemContext` owned by an active `FastmemFaultGuard` or `FastmemFaultSlot`
        // whose guard `Drop` clears the slot before the context or `sites` buffer is modified.
        let ctx = unsafe { &*ptr };
        let arena_base = ctx.arena_base.load(Ordering::Acquire);
        let offset = fault_addr.wrapping_sub(arena_base);
        let sites_ptr = ctx.sites_ptr.load(Ordering::Acquire) as *const FastmemFaultSite;
        let sites_len = ctx.sites_len.load(Ordering::Acquire);
        if arena_base == 0 || offset >= ctx.arena_len || sites_ptr.is_null() || sites_len == 0 {
            continue;
        }
        // SAFETY: `sites_ptr` and `sites_len` were constructed from a valid sorted slice of
        // `FastmemFaultSite` kept immutable for the entire lifetime of the active guard.
        let sites = unsafe { std::slice::from_raw_parts(sites_ptr, sites_len) };
        if let Ok(idx) = sites.binary_search_by_key(&fault_rip, |s| s.fault_rip) {
            ctx.last_fault_rip.store(fault_rip, Ordering::Relaxed);
            return Some(sites[idx].resume_rip);
        }
    }
    None
}

/// Pre-allocated, zero-hot-path-allocation slot for registering a thread's active fastmem arena
/// and sorted [`FastmemFaultSite`] slice across JIT batches.
pub struct FastmemFaultSlot {
    ctx: Box<ActiveFastmemContext>,
}

impl Default for FastmemFaultSlot {
    fn default() -> Self {
        Self::new()
    }
}

impl FastmemFaultSlot {
    /// Allocate a reusable fastmem fault context once at JIT initialization.
    #[must_use]
    pub fn new() -> Self {
        let _ = ensure_fault_handler_installed();
        Self {
            ctx: Box::new(ActiveFastmemContext {
                arena_base: AtomicUsize::new(0),
                arena_len: FASTMEM_ARENA_SIZE,
                sites_ptr: AtomicUsize::new(0),
                sites_len: AtomicUsize::new(0),
                last_fault_rip: AtomicUsize::new(0),
            }),
        }
    }

    /// Take and clear the most recent fastmem `fault_rip` redirected by the OS fault handler
    /// (`0` if no fault occurred since the last check).
    #[inline(always)]
    pub fn take_last_fault_rip(&self) -> usize {
        self.ctx.last_fault_rip.swap(0, Ordering::Relaxed)
    }

    /// Arm this slot with `(arena_base, sites)` for the duration of the returned [`FastmemSlotGuard`].
    /// Performs zero heap allocations.
    #[inline]
    pub fn arm<'a>(
        &'a self,
        arena_base: usize,
        sites: &'a [FastmemFaultSite],
    ) -> FastmemSlotGuard<'a> {
        debug_assert!(
            sites.windows(2).all(|w| w[0].fault_rip < w[1].fault_rip),
            "FastmemFaultSite table must be strictly sorted by fault_rip"
        );
        self.ctx.arena_base.store(arena_base, Ordering::Release);
        self.ctx
            .sites_ptr
            .store(sites.as_ptr() as usize, Ordering::Release);
        self.ctx.sites_len.store(sites.len(), Ordering::Release);

        let mut claimed = None;
        if arena_base != 0 && !sites.is_empty() {
            let raw_ptr: *mut ActiveFastmemContext =
                &*self.ctx as *const ActiveFastmemContext as *mut _;
            for (idx, slot) in ACTIVE_FASTMEM_SLOTS.iter().enumerate() {
                if slot
                    .compare_exchange(null_mut(), raw_ptr, Ordering::AcqRel, Ordering::Relaxed)
                    .is_ok()
                {
                    claimed = Some(idx);
                    break;
                }
            }
            debug_assert!(
                claimed.is_some(),
                "ACTIVE_FASTMEM_SLOTS capacity ({MAX_ACTIVE_FASTMEM_SLOTS}) exhausted"
            );
        }
        FastmemSlotGuard {
            slot_idx: claimed,
            _marker: std::marker::PhantomData,
        }
    }
}

/// Active borrow guard for a [`FastmemFaultSlot`]; unregisters the slot on drop before `sites`
/// can be mutated or reallocated.
pub struct FastmemSlotGuard<'a> {
    slot_idx: Option<usize>,
    _marker: std::marker::PhantomData<&'a [FastmemFaultSite]>,
}

impl Drop for FastmemSlotGuard<'_> {
    #[inline]
    fn drop(&mut self) {
        if let Some(idx) = self.slot_idx {
            ACTIVE_FASTMEM_SLOTS[idx].store(null_mut(), Ordering::Release);
        }
    }
}

/// RAII guard registering a thread's active fastmem arena and sorted [`FastmemFaultSite`] table
/// in the lock-free global fault registry for the duration of a single JIT dispatch call.
pub struct FastmemFaultGuard<'a> {
    slot_idx: Option<usize>,
    _ctx: Box<ActiveFastmemContext>,
    _marker: std::marker::PhantomData<&'a [FastmemFaultSite]>,
}

impl<'a> FastmemFaultGuard<'a> {
    /// Register `(arena_base, sites)` for fault redirection on the current thread.
    ///
    /// `sites` MUST be sorted in ascending order of `fault_rip`.
    pub fn enter(arena_base: usize, sites: &'a [FastmemFaultSite]) -> Self {
        debug_assert!(
            sites.windows(2).all(|w| w[0].fault_rip < w[1].fault_rip),
            "FastmemFaultSite table must be strictly sorted by fault_rip"
        );
        let _ = ensure_fault_handler_installed();
        let ctx = Box::new(ActiveFastmemContext {
            arena_base: AtomicUsize::new(arena_base),
            arena_len: FASTMEM_ARENA_SIZE,
            sites_ptr: AtomicUsize::new(sites.as_ptr() as usize),
            sites_len: AtomicUsize::new(sites.len()),
            last_fault_rip: AtomicUsize::new(0),
        });
        let raw_ptr: *mut ActiveFastmemContext = &*ctx as *const ActiveFastmemContext as *mut _;
        let mut claimed = None;
        if arena_base != 0 {
            for (idx, slot) in ACTIVE_FASTMEM_SLOTS.iter().enumerate() {
                if slot
                    .compare_exchange(null_mut(), raw_ptr, Ordering::AcqRel, Ordering::Relaxed)
                    .is_ok()
                {
                    claimed = Some(idx);
                    break;
                }
            }
            debug_assert!(
                claimed.is_some(),
                "ACTIVE_FASTMEM_SLOTS capacity ({MAX_ACTIVE_FASTMEM_SLOTS}) exhausted"
            );
        }
        Self {
            slot_idx: claimed,
            _ctx: ctx,
            _marker: std::marker::PhantomData,
        }
    }
}

impl Drop for FastmemFaultGuard<'_> {
    fn drop(&mut self) {
        if let Some(idx) = self.slot_idx {
            ACTIVE_FASTMEM_SLOTS[idx].store(null_mut(), Ordering::Release);
        }
    }
}

/// Platform-specific owning inner arena holding the 4 GiB reservation and shared backing handles.
pub(crate) struct FastmemArenaInner {
    #[cfg(windows)]
    platform: windows::WindowsFastmemArena,
    #[cfg(unix)]
    platform: unix::UnixFastmemArena,
    #[cfg(not(any(windows, unix)))]
    _unsupported: (),
}

// SAFETY: `FastmemArenaInner` owns OS memory mappings and handles whose raw pointers are only
// accessed while exclusively borrowed by the owning `Bus` (never concurrently aliased across threads
// without external synchronization).
unsafe impl Send for FastmemArenaInner {}
// SAFETY: Shared references to `FastmemArenaInner` only read immutable base addresses/sizes.
unsafe impl Sync for FastmemArenaInner {}

/// Owning handle to an OS-backed 4 GiB Fastmem Virtual Memory Arena.
#[derive(Clone)]
pub struct FastmemArena {
    inner: Arc<FastmemArenaInner>,
}

impl FastmemArena {
    /// Attempt to reserve a 4 GiB virtual address space and map shared RDRAM, Scratchpad, and BIOS
    /// aliases into it. Returns `Err(FastmemError)` if the host OS/architecture cannot back fastmem
    /// (callers should fall back cleanly to software `vtlb`).
    pub fn try_new() -> Result<Self, FastmemError> {
        #[cfg(not(target_pointer_width = "64"))]
        {
            return Err(FastmemError::UnsupportedPlatform);
        }
        #[cfg(all(windows, target_pointer_width = "64"))]
        {
            let platform = windows::WindowsFastmemArena::try_new()?;
            let _ = ensure_fault_handler_installed();
            tracing::debug!(
                fastmem_base = format_args!("0x{:016X}", platform.arena_base() as usize),
                host_page_size = platform.host_page_size(),
                "Initialized Windows 4 GiB fastmem arena"
            );
            Ok(Self {
                inner: Arc::new(FastmemArenaInner { platform }),
            })
        }
        #[cfg(all(unix, target_pointer_width = "64"))]
        {
            let platform = unix::UnixFastmemArena::try_new()?;
            let _ = ensure_fault_handler_installed();
            tracing::debug!(
                fastmem_base = format_args!("0x{:016X}", platform.arena_base() as usize),
                host_page_size = platform.host_page_size(),
                "Initialized Unix 4 GiB fastmem arena"
            );
            Ok(Self {
                inner: Arc::new(FastmemArenaInner { platform }),
            })
        }
        #[cfg(not(any(windows, unix)))]
        {
            Err(FastmemError::UnsupportedPlatform)
        }
    }

    /// Base host pointer of the 4 GiB fastmem window (`fastmem_base + guest_vaddr`).
    #[inline(always)]
    pub fn base_ptr(&self) -> *mut u8 {
        #[cfg(any(windows, unix))]
        {
            self.inner.platform.arena_base()
        }
        #[cfg(not(any(windows, unix)))]
        {
            null_mut()
        }
    }

    /// Host OS virtual page size detected at arena creation (`4096` on x86-64, `16384` on Apple Silicon).
    #[inline(always)]
    pub fn host_page_size(&self) -> usize {
        #[cfg(any(windows, unix))]
        {
            self.inner.platform.host_page_size()
        }
        #[cfg(not(any(windows, unix)))]
        {
            GUEST_PAGE_SIZE
        }
    }

    /// Create a zero-copy [`GuestMemory`] view backed by the arena's canonical 32 MiB RDRAM mapping.
    pub fn ram_memory(&self) -> GuestMemory {
        #[cfg(any(windows, unix))]
        {
            GuestMemory::Arena(ArenaView {
                ptr: self.inner.platform.ram_canonical_ptr(),
                len: FASTMEM_RAM_SIZE,
                _owner: Arc::clone(&self.inner),
            })
        }
        #[cfg(not(any(windows, unix)))]
        {
            GuestMemory::new_zeroed(FASTMEM_RAM_SIZE)
        }
    }

    /// Create a zero-copy [`GuestMemory`] view backed by the arena's canonical 16 KiB Scratchpad mapping.
    pub fn scratchpad_memory(&self) -> GuestMemory {
        #[cfg(any(windows, unix))]
        {
            GuestMemory::Arena(ArenaView {
                ptr: self.inner.platform.scratchpad_canonical_ptr(),
                len: FASTMEM_SCRATCHPAD_SIZE,
                _owner: Arc::clone(&self.inner),
            })
        }
        #[cfg(not(any(windows, unix)))]
        {
            GuestMemory::new_zeroed(FASTMEM_SCRATCHPAD_SIZE)
        }
    }

    /// Create a zero-copy [`GuestMemory`] view backed by the arena's canonical 4 MiB BIOS mapping.
    pub fn bios_memory(&self) -> GuestMemory {
        #[cfg(any(windows, unix))]
        {
            GuestMemory::Arena(ArenaView {
                ptr: self.inner.platform.bios_canonical_ptr(),
                len: FASTMEM_BIOS_SIZE,
                _owner: Arc::clone(&self.inner),
            })
        }
        #[cfg(not(any(windows, unix)))]
        {
            GuestMemory::new_zeroed(FASTMEM_BIOS_SIZE)
        }
    }
}

/// Raw-pointer view into a canonical shared backing region owned by [`FastmemArena`].
///
/// Never holds a long-lived `&'static mut [u8]`; short-lived slices are created on demand via
/// [`Deref`]/[`DerefMut`] on [`GuestMemory`] only when JIT execution is not running.
pub struct ArenaView {
    ptr: NonNull<u8>,
    len: usize,
    _owner: Arc<FastmemArenaInner>,
}

// SAFETY: `ArenaView` owns exclusive Rust access to its canonical backing region within its parent
// `Bus` and keeps `_owner` alive for its entire lifetime.
unsafe impl Send for ArenaView {}
// SAFETY: Shared references only allow read-only `&[u8]` borrows while no mutable borrow exists.
unsafe impl Sync for ArenaView {}

impl ArenaView {
    /// Borrow the backing bytes as a short-lived immutable slice.
    #[inline(always)]
    pub fn as_slice(&self) -> &[u8] {
        // SAFETY: `self.ptr` is non-null, page-aligned, valid for reads across `self.len` bytes,
        // kept mapped by `self._owner`, and JIT execution is suspended while Rust holds `&self`.
        unsafe { std::slice::from_raw_parts(self.ptr.as_ptr(), self.len) }
    }

    /// Borrow the backing bytes as a short-lived mutable slice.
    #[inline(always)]
    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        // SAFETY: `self.ptr` is non-null, page-aligned, valid for reads/writes across `self.len`
        // bytes, kept mapped by `self._owner`, and `&mut self` guarantees exclusive Rust access
        // while JIT execution is suspended.
        unsafe { std::slice::from_raw_parts_mut(self.ptr.as_ptr(), self.len) }
    }
}

/// Guest memory buffer backing EE RDRAM, Scratchpad, or BIOS ROM.
///
/// Transparently abstracts portable heap slices (`Owned`) and zero-copy shared OS fastmem arena
/// views (`Arena`) while keeping all `unsafe` slice construction strictly inside `ps2-common::vmem`.
pub enum GuestMemory {
    /// Portable heap-allocated zeroed buffer (used when OS fastmem is disabled or unavailable).
    Owned(Box<[u8]>),
    /// Zero-copy shared backing view inside an OS 4 GiB [`FastmemArena`].
    Arena(ArenaView),
}

impl GuestMemory {
    /// Allocate a portable zero-initialized heap buffer of `len` bytes.
    pub fn new_zeroed(len: usize) -> Self {
        Self::Owned(vec![0u8; len].into_boxed_slice())
    }

    /// Returns `true` if this buffer is backed by an OS [`FastmemArena`].
    #[inline(always)]
    pub const fn is_arena_backed(&self) -> bool {
        matches!(self, Self::Arena(_))
    }
}

impl Deref for GuestMemory {
    type Target = [u8];

    #[inline(always)]
    fn deref(&self) -> &[u8] {
        match self {
            Self::Owned(b) => b,
            Self::Arena(v) => v.as_slice(),
        }
    }
}

impl DerefMut for GuestMemory {
    #[inline(always)]
    fn deref_mut(&mut self) -> &mut [u8] {
        match self {
            Self::Owned(b) => b,
            Self::Arena(v) => v.as_mut_slice(),
        }
    }
}

/// Strict W^X dual-mapped JIT code slab (`rx_base` is permanently `R-X` non-writable; writes go
/// through a separate permanently `RW-` alias of the same physical backing, avoiding per-block
/// `VirtualProtect`/`mprotect` TLB shootdowns without ever mapping `RWX` pages).
pub struct DualMappedSlab {
    #[cfg(windows)]
    inner: windows::WindowsDualMappedSlab,
    #[cfg(unix)]
    inner: unix::UnixDualMappedSlab,
    #[cfg(not(any(windows, unix)))]
    _unsupported: (),
}

// SAFETY: `DualMappedSlab` uniquely owns its OS section/views and never shares mutable access across threads.
unsafe impl Send for DualMappedSlab {}

impl DualMappedSlab {
    /// Allocate a dual-mapped W^X code slab of `size` bytes (must be a multiple of host page size).
    pub fn try_new(size: usize) -> Result<Self, FastmemError> {
        #[cfg(windows)]
        {
            Ok(Self {
                inner: windows::WindowsDualMappedSlab::try_new(size)?,
            })
        }
        #[cfg(unix)]
        {
            Ok(Self {
                inner: unix::UnixDualMappedSlab::try_new(size)?,
            })
        }
        #[cfg(not(any(windows, unix)))]
        {
            let _ = size;
            Err(FastmemError::UnsupportedPlatform)
        }
    }

    /// Fixed read-execute base address of this slab (`PAGE_EXECUTE_READ` / `PROT_READ | PROT_EXEC`).
    #[inline(always)]
    pub fn rx_base(&self) -> *const u8 {
        #[cfg(any(windows, unix))]
        {
            self.inner.rx_base()
        }
        #[cfg(not(any(windows, unix)))]
        {
            std::ptr::null()
        }
    }

    /// Copy assembled machine code into the separate writable alias at `offset` (zero syscalls).
    #[inline(always)]
    pub fn write_at(&mut self, offset: usize, bytes: &[u8]) {
        #[cfg(any(windows, unix))]
        {
            self.inner.write_at(offset, bytes);
        }
        #[cfg(not(any(windows, unix)))]
        {
            let _ = (offset, bytes);
        }
    }

    /// Patch existing machine code in-place through the permanent `RW-` alias and ensure
    /// instruction-cache coherence on the `R-X` view (`FlushInstructionCache` on Windows).
    ///
    /// Callers must invoke this strictly outside native JIT execution (single-threaded EE loop).
    #[inline(always)]
    pub fn patch_at(&mut self, offset: usize, bytes: &[u8]) {
        #[cfg(any(windows, unix))]
        {
            self.inner.patch_at(offset, bytes);
        }
        #[cfg(not(any(windows, unix)))]
        {
            let _ = (offset, bytes);
        }
    }

    /// Patch existing machine code through the permanent `RW-` alias and record its dirty span for
    /// a coalesced [`Self::flush_icache_if_dirty`] call prior to entering native JIT execution.
    #[inline(always)]
    pub fn patch_at_deferred(&mut self, offset: usize, bytes: &[u8]) {
        #[cfg(any(windows, unix))]
        {
            self.inner.patch_at_deferred(offset, bytes);
        }
        #[cfg(not(any(windows, unix)))]
        {
            let _ = (offset, bytes);
        }
    }

    /// Flush the instruction cache once across any range dirtied by [`Self::patch_at_deferred`].
    #[inline(always)]
    pub fn flush_icache_if_dirty(&mut self) {
        #[cfg(any(windows, unix))]
        {
            self.inner.flush_icache_if_dirty();
        }
    }

    /// Total capacity in bytes of this dual-mapped slab.
    #[inline(always)]
    pub const fn len(&self) -> usize {
        #[cfg(any(windows, unix))]
        {
            self.inner.len()
        }
        #[cfg(not(any(windows, unix)))]
        {
            0
        }
    }

    /// Return `true` if the slab has zero byte capacity.
    #[inline(always)]
    pub const fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fastmem_arena_aliases_rdram_scratchpad_and_bios_coherently() {
        let Ok(arena) = FastmemArena::try_new() else {
            // Host environment (e.g. restricted container / pre-Win10-1803) gracefully falls back.
            return;
        };
        let base = arena.base_ptr();
        assert!(!base.is_null());
        assert!(arena.host_page_size() <= 16 * 1024);

        let mut ram = arena.ram_memory();
        let mut spr = arena.scratchpad_memory();
        let mut bios = arena.bios_memory();
        assert!(ram.is_arena_backed());
        assert!(spr.is_arena_backed());
        assert!(bios.is_arena_backed());

        // Write via canonical `Bus::ram` view and verify instant visibility across all 5 RDRAM aliases.
        ram[0x0010_0040..0x0010_0044].copy_from_slice(&0xDEAD_BEEFu32.to_le_bytes());
        for alias_base in [
            0x0000_0000usize,
            0x2000_0000,
            0x3000_0000,
            0x8000_0000,
            0xA000_0000,
        ] {
            // SAFETY: Each alias maps the shared 32 MiB RDRAM backing inside `arena`.
            let val = unsafe {
                std::ptr::read_unaligned(base.add(alias_base + 0x0010_0040) as *const u32)
            };
            assert_eq!(
                val, 0xDEAD_BEEF,
                "RDRAM alias 0x{alias_base:08X} out of sync"
            );
        }

        // Write via KSEG1 alias and read back through canonical `ram` slice.
        // SAFETY: `0xA000_0000 + 0x0010_0044` is within the 32 MiB KSEG1 RDRAM mapping.
        unsafe {
            std::ptr::write_unaligned(
                base.add(0xA000_0000 + 0x0010_0044) as *mut u32,
                0xCAFE_BABEu32,
            );
        }
        assert_eq!(
            u32::from_le_bytes(ram[0x0010_0044..0x0010_0048].try_into().unwrap()),
            0xCAFE_BABE
        );

        // Verify Scratchpad 16 KiB alias coherence at `0x7000_0000..=0x7000_3FFF`.
        spr[0x3FFC..0x4000].copy_from_slice(&0x1234_5678u32.to_le_bytes());
        // SAFETY: `0x7000_3FFC` is the last 4 bytes of the 16 KiB Scratchpad mapping.
        let spr_val = unsafe { std::ptr::read_unaligned(base.add(0x7000_3FFC) as *const u32) };
        assert_eq!(spr_val, 0x1234_5678);

        // Verify BIOS ROM read-only alias coherence at `0x1FC0_0000`, `0x9FC0_0000`, `0xBFC0_0000`.
        bios[0..4].copy_from_slice(&0x3C08_BFC0u32.to_le_bytes());
        for bios_alias in [0x1FC0_0000usize, 0x9FC0_0000, 0xBFC0_0000] {
            // SAFETY: Each BIOS alias maps the 4 MiB shared BIOS backing read-only.
            let word = unsafe { std::ptr::read_unaligned(base.add(bios_alias) as *const u32) };
            assert_eq!(word, 0x3C08_BFC0);
        }
    }
}

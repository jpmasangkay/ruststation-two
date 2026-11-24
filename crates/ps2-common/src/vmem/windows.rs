//! Windows 4 GiB Fastmem Virtual Memory Arena (`VirtualAlloc2` / `MapViewOfFile3`) and
//! Vectored Exception Handler (`AddVectoredExceptionHandler`) implementation.
//!
//! Resolves `VirtualAlloc2` and `MapViewOfFile3` dynamically from `kernelbase.dll` so the build
//! requires zero non-standard linker workarounds (`mincore.lib`/`onecore.lib`) and gracefully
//! degrades to software `vtlb` on pre-Windows-10-1803 or restricted environments.

use std::ffi::c_void;
use std::ptr::{null, null_mut, NonNull};

use windows_sys::Win32::Foundation::{CloseHandle, GetLastError, HANDLE, INVALID_HANDLE_VALUE};
use windows_sys::Win32::System::Diagnostics::Debug::{
    AddVectoredExceptionHandler, FlushInstructionCache, EXCEPTION_CONTINUE_EXECUTION,
    EXCEPTION_CONTINUE_SEARCH, EXCEPTION_POINTERS,
};
use windows_sys::Win32::System::LibraryLoader::{GetModuleHandleA, GetProcAddress};
use windows_sys::Win32::System::Memory::{
    CreateFileMappingW, MapViewOfFile, UnmapViewOfFile, VirtualFree, VirtualProtect,
    FILE_MAP_ALL_ACCESS, FILE_MAP_EXECUTE, FILE_MAP_READ, FILE_MAP_WRITE,
    MEMORY_MAPPED_VIEW_ADDRESS, MEM_PRESERVE_PLACEHOLDER, MEM_RELEASE, MEM_REPLACE_PLACEHOLDER,
    MEM_RESERVE, MEM_RESERVE_PLACEHOLDER, PAGE_EXECUTE_READWRITE, PAGE_NOACCESS, PAGE_READONLY,
    PAGE_READWRITE,
};
use windows_sys::Win32::System::SystemInformation::{GetSystemInfo, SYSTEM_INFO};

use super::{
    FastmemError, FASTMEM_ARENA_SIZE, FASTMEM_BIOS_SIZE, FASTMEM_RAM_SIZE, FASTMEM_SCRATCHPAD_SIZE,
};

/// Windows NTSTATUS `STATUS_ACCESS_VIOLATION` (`0xC000_0005`).
const EXCEPTION_ACCESS_VIOLATION: i32 = 0xC000_0005u32 as i32;

/// Minimum placeholder size on Windows (`dwAllocationGranularity = 64 KiB`).
const WIN_PLACEHOLDER_GRANULARITY: usize = 64 * 1024;

type VirtualAlloc2Fn = unsafe extern "system" fn(
    process: HANDLE,
    base_address: *const c_void,
    size: usize,
    allocation_type: u32,
    page_protection: u32,
    extended_parameters: *mut c_void,
    parameter_count: u32,
) -> *mut c_void;

type MapViewOfFile3Fn = unsafe extern "system" fn(
    file_mapping: HANDLE,
    process: HANDLE,
    base_address: *const c_void,
    offset: u64,
    view_size: usize,
    allocation_type: u32,
    page_protection: u32,
    extended_parameters: *mut c_void,
    parameter_count: u32,
) -> *mut c_void;

fn resolve_kernelbase_apis() -> Result<(VirtualAlloc2Fn, MapViewOfFile3Fn), FastmemError> {
    // SAFETY: `kernelbase.dll` is always loaded in every Win32 process; `GetModuleHandleA`
    // takes a valid NUL-terminated ASCII string and returns a module handle without ref-counting.
    let module = unsafe { GetModuleHandleA(c"kernelbase.dll".as_ptr().cast()) };
    if module.is_null() {
        return Err(FastmemError::MissingOsApi("kernelbase.dll"));
    }
    // SAFETY: `module` is valid and symbol names are NUL-terminated ASCII.
    let va2_raw = unsafe { GetProcAddress(module, c"VirtualAlloc2".as_ptr().cast()) }
        .ok_or(FastmemError::MissingOsApi("VirtualAlloc2"))?;
    // SAFETY: `module` is valid and symbol names are NUL-terminated ASCII.
    let mvof3_raw = unsafe { GetProcAddress(module, c"MapViewOfFile3".as_ptr().cast()) }
        .ok_or(FastmemError::MissingOsApi("MapViewOfFile3"))?;

    // SAFETY: `VirtualAlloc2` and `MapViewOfFile3` match the documented Win32 `system` ABI
    // signatures from `memoryapi.h` (`Windows 10 1803+`).
    let va2: VirtualAlloc2Fn = unsafe { std::mem::transmute(va2_raw) };
    // SAFETY: Same documented `memoryapi.h` signature for `MapViewOfFile3`.
    let mvof3: MapViewOfFile3Fn = unsafe { std::mem::transmute(mvof3_raw) };
    Ok((va2, mvof3))
}

fn create_anonymous_section(size: usize) -> Result<HANDLE, FastmemError> {
    let hi = ((size as u64) >> 32) as u32;
    let lo = (size as u64) as u32;
    // SAFETY: Creating an anonymous pagefile-backed section (`INVALID_HANDLE_VALUE`, null
    // security attributes, null name) of `size` bytes is memory-safe and checked for null.
    let handle =
        unsafe { CreateFileMappingW(INVALID_HANDLE_VALUE, null(), PAGE_READWRITE, hi, lo, null()) };
    if handle.is_null() {
        // SAFETY: `GetLastError` reads the calling thread's last Win32 error code.
        let code = unsafe { GetLastError() as i32 };
        return Err(FastmemError::OsCallFailed {
            op: "CreateFileMappingW",
            code,
        });
    }
    Ok(handle)
}

fn map_canonical_view(handle: HANDLE, size: usize) -> Result<NonNull<u8>, FastmemError> {
    // SAFETY: `handle` is a valid `CreateFileMappingW` section of at least `size` bytes.
    let view = unsafe { MapViewOfFile(handle, FILE_MAP_ALL_ACCESS, 0, 0, size) };
    NonNull::new(view.Value as *mut u8).ok_or_else(|| {
        // SAFETY: `GetLastError` reads the calling thread's last Win32 error code.
        let code = unsafe { GetLastError() as i32 };
        FastmemError::OsCallFailed {
            op: "MapViewOfFile",
            code,
        }
    })
}

#[derive(Copy, Clone)]
enum BackingKind {
    Ram,
    Scratchpad,
    Bios,
}

struct ArenaRegionSpec {
    offset: usize,
    section_offset: u64,
    size: usize,
    kind: BackingKind,
    prot: u32,
}

/// Sorted, strictly non-overlapping 64 KiB-aligned regions inside the 4 GiB fastmem window.
///
/// Matches the real PS2 EE kernel `InitTLB` `KUSEG` layout (`ps2tek` `#memorymap`, `ps2sdk`):
/// - `[0x0000_0000..0x0008_0000)`, `[0x2000_0000..0x2008_0000)`, and `[0x3000_0000..0x3010_0000)`
///   remain `PAGE_NOACCESS` (kernel-protected `KUSEG` regions routed via VEH -> `vtlb`), while
///   `KSEG0` (`0x8000_0000`) and `KSEG1` (`0xA000_0000`) map the full 32 MiB RDRAM.
const ARENA_REGIONS: [ArenaRegionSpec; 9] = [
    ArenaRegionSpec {
        offset: 0x0008_0000,
        section_offset: 0x0008_0000,
        size: FASTMEM_RAM_SIZE - 0x0008_0000,
        kind: BackingKind::Ram,
        prot: PAGE_READWRITE,
    },
    ArenaRegionSpec {
        offset: 0x1FC0_0000,
        section_offset: 0,
        size: FASTMEM_BIOS_SIZE,
        kind: BackingKind::Bios,
        prot: PAGE_READONLY,
    },
    ArenaRegionSpec {
        offset: 0x2008_0000,
        section_offset: 0x0008_0000,
        size: FASTMEM_RAM_SIZE - 0x0008_0000,
        kind: BackingKind::Ram,
        prot: PAGE_READWRITE,
    },
    ArenaRegionSpec {
        offset: 0x3010_0000,
        section_offset: 0x0010_0000,
        size: FASTMEM_RAM_SIZE - 0x0010_0000,
        kind: BackingKind::Ram,
        prot: PAGE_READWRITE,
    },
    // Windows placeholder granularity is 64 KiB; map 64 KiB section and protect the upper 48 KiB
    // (`0x7000_4000..=0x7000_FFFF`) as `PAGE_NOACCESS` so only `0x7000_0000..=0x7000_3FFF` is live.
    ArenaRegionSpec {
        offset: 0x7000_0000,
        section_offset: 0,
        size: WIN_PLACEHOLDER_GRANULARITY,
        kind: BackingKind::Scratchpad,
        prot: PAGE_READWRITE,
    },
    ArenaRegionSpec {
        offset: 0x8000_0000,
        section_offset: 0,
        size: FASTMEM_RAM_SIZE,
        kind: BackingKind::Ram,
        prot: PAGE_READWRITE,
    },
    ArenaRegionSpec {
        offset: 0x9FC0_0000,
        section_offset: 0,
        size: FASTMEM_BIOS_SIZE,
        kind: BackingKind::Bios,
        prot: PAGE_READONLY,
    },
    ArenaRegionSpec {
        offset: 0xA000_0000,
        section_offset: 0,
        size: FASTMEM_RAM_SIZE,
        kind: BackingKind::Ram,
        prot: PAGE_READWRITE,
    },
    ArenaRegionSpec {
        offset: 0xBFC0_0000,
        section_offset: 0,
        size: FASTMEM_BIOS_SIZE,
        kind: BackingKind::Bios,
        prot: PAGE_READONLY,
    },
];

pub(crate) struct WindowsFastmemArena {
    arena_base: *mut u8,
    host_page_size: usize,
    ram_handle: HANDLE,
    spr_handle: HANDLE,
    bios_handle: HANDLE,
    ram_canonical: NonNull<u8>,
    spr_canonical: NonNull<u8>,
    bios_canonical: NonNull<u8>,
    /// Views mapped inside `[arena_base, arena_base + 4 GiB)` via `MapViewOfFile3`.
    arena_views: Vec<*mut c_void>,
    /// Remaining unmapped placeholder sub-ranges inside `[arena_base, arena_base + 4 GiB)`.
    placeholder_gaps: Vec<*mut c_void>,
}

impl WindowsFastmemArena {
    pub(crate) fn try_new() -> Result<Self, FastmemError> {
        // SAFETY: `SYSTEM_INFO` is a plain C POD struct where all-zero bits are valid prior to `GetSystemInfo`.
        let mut sys_info: SYSTEM_INFO = unsafe { std::mem::zeroed() };
        // SAFETY: `sys_info` is a valid writable `SYSTEM_INFO` struct.
        unsafe { GetSystemInfo(&mut sys_info) };
        let host_page_size = sys_info.dwPageSize as usize;
        if host_page_size == 0 || host_page_size > FASTMEM_SCRATCHPAD_SIZE {
            return Err(FastmemError::UnsupportedHostPageSize(host_page_size));
        }
        let granularity = sys_info.dwAllocationGranularity as usize;
        if granularity != WIN_PLACEHOLDER_GRANULARITY {
            return Err(FastmemError::OsCallFailed {
                op: "dwAllocationGranularity!=64KiB",
                code: granularity as i32,
            });
        }

        let (virtual_alloc2, map_view_of_file3) = resolve_kernelbase_apis()?;

        // 1. Allocate backing pagefile sections (Scratchpad padded to 64 KiB for MapViewOfFile3).
        let ram_handle = create_anonymous_section(FASTMEM_RAM_SIZE)?;
        let spr_handle = match create_anonymous_section(WIN_PLACEHOLDER_GRANULARITY) {
            Ok(h) => h,
            Err(e) => {
                // SAFETY: `ram_handle` was returned by `CreateFileMappingW`.
                unsafe { CloseHandle(ram_handle) };
                return Err(e);
            }
        };
        let bios_handle = match create_anonymous_section(FASTMEM_BIOS_SIZE) {
            Ok(h) => h,
            Err(e) => {
                // SAFETY: Both handles were returned by `CreateFileMappingW`.
                unsafe {
                    CloseHandle(spr_handle);
                    CloseHandle(ram_handle);
                }
                return Err(e);
            }
        };

        // 2. Map canonical host views used by `Bus::{ram, scratchpad, bios}`.
        let ram_canonical = match map_canonical_view(ram_handle, FASTMEM_RAM_SIZE) {
            Ok(p) => p,
            Err(e) => {
                // SAFETY: All 3 handles are valid and have no remaining mapped views.
                unsafe {
                    CloseHandle(bios_handle);
                    CloseHandle(spr_handle);
                    CloseHandle(ram_handle);
                }
                return Err(e);
            }
        };
        let spr_canonical = match map_canonical_view(spr_handle, FASTMEM_SCRATCHPAD_SIZE) {
            Ok(p) => p,
            Err(e) => {
                // SAFETY: `ram_canonical` and handles are valid.
                unsafe {
                    UnmapViewOfFile(MEMORY_MAPPED_VIEW_ADDRESS {
                        Value: ram_canonical.as_ptr() as *mut c_void,
                    });
                    CloseHandle(bios_handle);
                    CloseHandle(spr_handle);
                    CloseHandle(ram_handle);
                }
                return Err(e);
            }
        };
        let bios_canonical = match map_canonical_view(bios_handle, FASTMEM_BIOS_SIZE) {
            Ok(p) => p,
            Err(e) => {
                // SAFETY: Previously mapped views and handles are valid.
                unsafe {
                    UnmapViewOfFile(MEMORY_MAPPED_VIEW_ADDRESS {
                        Value: spr_canonical.as_ptr() as *mut c_void,
                    });
                    UnmapViewOfFile(MEMORY_MAPPED_VIEW_ADDRESS {
                        Value: ram_canonical.as_ptr() as *mut c_void,
                    });
                    CloseHandle(bios_handle);
                    CloseHandle(spr_handle);
                    CloseHandle(ram_handle);
                }
                return Err(e);
            }
        };

        // 3. Reserve the contiguous 4 GiB placeholder region.
        // SAFETY: Reserving an uncommitted 4 GiB placeholder (`PAGE_NOACCESS`) cannot alias any
        // existing Rust allocation.
        let arena_raw = unsafe {
            virtual_alloc2(
                null_mut(),
                null(),
                FASTMEM_ARENA_SIZE,
                MEM_RESERVE | MEM_RESERVE_PLACEHOLDER,
                PAGE_NOACCESS,
                null_mut(),
                0,
            )
        };
        if arena_raw.is_null() {
            // SAFETY: `GetLastError` reads the calling thread's error code; cleanup releases handles.
            let code = unsafe { GetLastError() as i32 };
            unsafe {
                UnmapViewOfFile(MEMORY_MAPPED_VIEW_ADDRESS {
                    Value: bios_canonical.as_ptr() as *mut c_void,
                });
                UnmapViewOfFile(MEMORY_MAPPED_VIEW_ADDRESS {
                    Value: spr_canonical.as_ptr() as *mut c_void,
                });
                UnmapViewOfFile(MEMORY_MAPPED_VIEW_ADDRESS {
                    Value: ram_canonical.as_ptr() as *mut c_void,
                });
                CloseHandle(bios_handle);
                CloseHandle(spr_handle);
                CloseHandle(ram_handle);
            }
            return Err(FastmemError::OsCallFailed {
                op: "VirtualAlloc2(4GiB)",
                code,
            });
        }

        // Construct `Self` immediately so RAII `Drop` cleans up cleanly on any partial split failure.
        let mut arena = Self {
            arena_base: arena_raw as *mut u8,
            host_page_size,
            ram_handle,
            spr_handle,
            bios_handle,
            ram_canonical,
            spr_canonical,
            bios_canonical,
            arena_views: Vec::with_capacity(ARENA_REGIONS.len()),
            placeholder_gaps: Vec::with_capacity(ARENA_REGIONS.len() + 2),
        };

        // Track the live tail placeholder so `Drop` releases it if a split fails mid-loop.
        let mut cursor = 0usize;
        for region in &ARENA_REGIONS {
            if region.offset > cursor {
                let gap_addr = arena.arena_base.wrapping_add(cursor) as *mut c_void;
                let gap_len = region.offset - cursor;
                // SAFETY: `[cursor, FASTMEM_ARENA_SIZE)` is an active placeholder; splitting the
                // prefix `[cursor, region.offset)` leaves `[region.offset, FASTMEM_ARENA_SIZE)`.
                let ok = unsafe {
                    VirtualFree(gap_addr, gap_len, MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER)
                };
                if ok == 0 {
                    arena.placeholder_gaps.push(gap_addr);
                    // SAFETY: Read calling thread error code.
                    let code = unsafe { GetLastError() as i32 };
                    return Err(FastmemError::OsCallFailed {
                        op: "VirtualFree(split_gap)",
                        code,
                    });
                }
                arena.placeholder_gaps.push(gap_addr);
            }

            let target_addr = arena.arena_base.wrapping_add(region.offset) as *mut c_void;
            if region.offset + region.size < FASTMEM_ARENA_SIZE {
                // SAFETY: `[region.offset, FASTMEM_ARENA_SIZE)` is an active placeholder; splitting
                // off `region.size` isolates `[region.offset, region.offset + region.size)`.
                let ok = unsafe {
                    VirtualFree(
                        target_addr,
                        region.size,
                        MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER,
                    )
                };
                if ok == 0 {
                    arena.placeholder_gaps.push(target_addr);
                    // SAFETY: Read calling thread error code.
                    let code = unsafe { GetLastError() as i32 };
                    return Err(FastmemError::OsCallFailed {
                        op: "VirtualFree(split_region)",
                        code,
                    });
                }
            }

            let section = match region.kind {
                BackingKind::Ram => arena.ram_handle,
                BackingKind::Scratchpad => arena.spr_handle,
                BackingKind::Bios => arena.bios_handle,
            };
            // SAFETY: `target_addr` is an exact standalone placeholder of `region.size` bytes and
            // `section` is a valid pagefile-backed section covering `section_offset + region.size`.
            let mapped = unsafe {
                map_view_of_file3(
                    section,
                    null_mut(),
                    target_addr,
                    region.section_offset,
                    region.size,
                    MEM_REPLACE_PLACEHOLDER,
                    region.prot,
                    null_mut(),
                    0,
                )
            };
            if mapped.is_null() {
                arena.placeholder_gaps.push(target_addr);
                if region.offset + region.size < FASTMEM_ARENA_SIZE {
                    arena
                        .placeholder_gaps
                        .push(arena.arena_base.wrapping_add(region.offset + region.size)
                            as *mut c_void);
                }
                // SAFETY: Read calling thread error code.
                let code = unsafe { GetLastError() as i32 };
                return Err(FastmemError::OsCallFailed {
                    op: "MapViewOfFile3",
                    code,
                });
            }
            arena.arena_views.push(mapped);

            // Protect the trailing 48 KiB of the 64 KiB Scratchpad placeholder (`0x7000_4000..0x7001_0000`)
            // as `PAGE_NOACCESS` so any access past the 16 KiB Scratchpad traps cleanly to VEH.
            if matches!(region.kind, BackingKind::Scratchpad) {
                let mut old_prot: u32 = 0;
                let guard_ptr = arena
                    .arena_base
                    .wrapping_add(region.offset + FASTMEM_SCRATCHPAD_SIZE)
                    as *mut c_void;
                let guard_len = WIN_PLACEHOLDER_GRANULARITY - FASTMEM_SCRATCHPAD_SIZE;
                // SAFETY: `[guard_ptr, guard_ptr + guard_len)` lies strictly inside the 64 KiB
                // Scratchpad mapping we just created and is page-aligned (`16 KiB` offset, `48 KiB` len).
                let ok =
                    unsafe { VirtualProtect(guard_ptr, guard_len, PAGE_NOACCESS, &mut old_prot) };
                if ok == 0 {
                    if region.offset + region.size < FASTMEM_ARENA_SIZE {
                        arena
                            .placeholder_gaps
                            .push(arena.arena_base.wrapping_add(region.offset + region.size)
                                as *mut c_void);
                    }
                    // SAFETY: Read calling thread error code.
                    let code = unsafe { GetLastError() as i32 };
                    return Err(FastmemError::OsCallFailed {
                        op: "VirtualProtect(spr_guard)",
                        code,
                    });
                }
            }

            cursor = region.offset + region.size;
        }

        // Record the final unmapped tail placeholder `[0xC000_0000, 0x1_0000_0000)` for `Drop`.
        if cursor < FASTMEM_ARENA_SIZE {
            arena
                .placeholder_gaps
                .push(arena.arena_base.wrapping_add(cursor) as *mut c_void);
        }

        Ok(arena)
    }

    #[inline(always)]
    pub(crate) fn arena_base(&self) -> *mut u8 {
        self.arena_base
    }

    #[inline(always)]
    pub(crate) fn host_page_size(&self) -> usize {
        self.host_page_size
    }

    #[inline(always)]
    pub(crate) fn ram_canonical_ptr(&self) -> NonNull<u8> {
        self.ram_canonical
    }

    #[inline(always)]
    pub(crate) fn scratchpad_canonical_ptr(&self) -> NonNull<u8> {
        self.spr_canonical
    }

    #[inline(always)]
    pub(crate) fn bios_canonical_ptr(&self) -> NonNull<u8> {
        self.bios_canonical
    }
}

impl Drop for WindowsFastmemArena {
    fn drop(&mut self) {
        // SAFETY: Every pointer in `arena_views` was returned by `MapViewOfFile3` and has not been
        // unmapped yet; every pointer in `placeholder_gaps` is an unreplaced placeholder allocation.
        unsafe {
            for &view in &self.arena_views {
                UnmapViewOfFile(MEMORY_MAPPED_VIEW_ADDRESS { Value: view });
            }
            for &gap in &self.placeholder_gaps {
                VirtualFree(gap, 0, MEM_RELEASE);
            }
            UnmapViewOfFile(MEMORY_MAPPED_VIEW_ADDRESS {
                Value: self.bios_canonical.as_ptr() as *mut c_void,
            });
            UnmapViewOfFile(MEMORY_MAPPED_VIEW_ADDRESS {
                Value: self.spr_canonical.as_ptr() as *mut c_void,
            });
            UnmapViewOfFile(MEMORY_MAPPED_VIEW_ADDRESS {
                Value: self.ram_canonical.as_ptr() as *mut c_void,
            });
            CloseHandle(self.bios_handle);
            CloseHandle(self.spr_handle);
            CloseHandle(self.ram_handle);
        }
    }
}

#[cfg(target_arch = "x86_64")]
unsafe extern "system" fn fastmem_veh_handler(exception_info: *mut EXCEPTION_POINTERS) -> i32 {
    if exception_info.is_null() {
        return EXCEPTION_CONTINUE_SEARCH;
    }
    // SAFETY: Windows passes a valid non-null `EXCEPTION_POINTERS` to a Vectored Exception Handler.
    let ep = unsafe { &*exception_info };
    if ep.ExceptionRecord.is_null() || ep.ContextRecord.is_null() {
        return EXCEPTION_CONTINUE_SEARCH;
    }
    // SAFETY: Non-null `ExceptionRecord` and `ContextRecord` are provided by the OS dispatcher.
    let record = unsafe { &*ep.ExceptionRecord };
    if record.ExceptionCode != EXCEPTION_ACCESS_VIOLATION || record.NumberParameters < 2 {
        return EXCEPTION_CONTINUE_SEARCH;
    }
    let fault_addr = record.ExceptionInformation[1];
    // SAFETY: `ContextRecord` is valid and mutable for redirecting `Rip` on `EXCEPTION_CONTINUE_EXECUTION`.
    let context = unsafe { &mut *ep.ContextRecord };
    let fault_rip = context.Rip as usize;

    // SAFETY: `lookup_fastmem_redirect` performs a lock-free binary search over registered active
    // JIT fastmem sites without allocating.
    if let Some(resume_rip) = unsafe { super::lookup_fastmem_redirect(fault_rip, fault_addr) } {
        context.Rip = resume_rip as u64;
        return EXCEPTION_CONTINUE_EXECUTION;
    }
    EXCEPTION_CONTINUE_SEARCH
}

#[cfg(target_arch = "x86_64")]
pub(crate) fn install_veh_handler() -> bool {
    // SAFETY: Registers `fastmem_veh_handler` as a first-chance Vectored Exception Handler.
    let handle = unsafe { AddVectoredExceptionHandler(1, Some(fastmem_veh_handler)) };
    !handle.is_null()
}

/// Strict W^X dual-mapped JIT code slab on Windows (`CreateFileMappingW` + separate `RX` and `RW`
/// `MapViewOfFile` views): eliminates per-block `VirtualProtect` TLB shootdowns without ever
/// mapping a single `RWX` page.
pub(crate) struct WindowsDualMappedSlab {
    handle: HANDLE,
    rx_ptr: NonNull<u8>,
    rw_ptr: NonNull<u8>,
    len: usize,
    dirty_icache_min: usize,
    dirty_icache_max: usize,
}

impl WindowsDualMappedSlab {
    pub(crate) fn try_new(size: usize) -> Result<Self, FastmemError> {
        let hi = ((size as u64) >> 32) as u32;
        let lo = size as u32;
        // SAFETY: Creates an anonymous pagefile-backed section permitting distinct `RX` and `RW` views.
        let handle = unsafe {
            CreateFileMappingW(
                INVALID_HANDLE_VALUE,
                null(),
                PAGE_EXECUTE_READWRITE,
                hi,
                lo,
                null(),
            )
        };
        if handle.is_null() {
            // SAFETY: Read calling thread error code.
            let code = unsafe { GetLastError() as i32 };
            return Err(FastmemError::OsCallFailed {
                op: "CreateFileMappingW(dual_slab)",
                code,
            });
        }
        // SAFETY: Maps a strictly `PAGE_EXECUTE_READ` (non-writable) view of `handle`.
        let rx_view =
            unsafe { MapViewOfFile(handle, FILE_MAP_READ | FILE_MAP_EXECUTE, 0, 0, size) };
        let Some(rx_ptr) = NonNull::new(rx_view.Value as *mut u8) else {
            // SAFETY: Read error code and release section handle.
            let code = unsafe { GetLastError() as i32 };
            unsafe { CloseHandle(handle) };
            return Err(FastmemError::OsCallFailed {
                op: "MapViewOfFile(rx)",
                code,
            });
        };
        // SAFETY: Maps a separate strictly `PAGE_READWRITE` (non-executable) view of `handle`.
        let rw_view = unsafe { MapViewOfFile(handle, FILE_MAP_WRITE, 0, 0, size) };
        let Some(rw_ptr) = NonNull::new(rw_view.Value as *mut u8) else {
            // SAFETY: Read error code and clean up RX view and section handle.
            let code = unsafe { GetLastError() as i32 };
            unsafe {
                UnmapViewOfFile(MEMORY_MAPPED_VIEW_ADDRESS {
                    Value: rx_ptr.as_ptr() as *mut c_void,
                });
                CloseHandle(handle);
            }
            return Err(FastmemError::OsCallFailed {
                op: "MapViewOfFile(rw)",
                code,
            });
        };
        Ok(Self {
            handle,
            rx_ptr,
            rw_ptr,
            len: size,
            dirty_icache_min: usize::MAX,
            dirty_icache_max: 0,
        })
    }

    #[inline(always)]
    pub(crate) fn rx_base(&self) -> *const u8 {
        self.rx_ptr.as_ptr() as *const u8
    }

    #[inline(always)]
    pub(crate) fn write_at(&mut self, offset: usize, bytes: &[u8]) {
        assert!(offset.saturating_add(bytes.len()) <= self.len);
        // SAFETY: `self.rw_ptr` is exclusively owned, writable across `self.len` bytes, and
        // `offset + bytes.len() <= self.len` was checked above.
        unsafe {
            std::ptr::copy_nonoverlapping(
                bytes.as_ptr(),
                self.rw_ptr.as_ptr().add(offset),
                bytes.len(),
            );
        }
    }

    #[inline(always)]
    pub(crate) fn patch_at(&mut self, offset: usize, bytes: &[u8]) {
        self.write_at(offset, bytes);
        // SAFETY: `self.rx_ptr.add(offset)` covers `bytes.len()` valid executable bytes inside
        // the current process (`(-1isize) as HANDLE` is the Win32 `GetCurrentProcess()` pseudo-handle).
        unsafe {
            let _ = FlushInstructionCache(
                (-1isize) as HANDLE,
                self.rx_ptr.as_ptr().add(offset) as *const c_void,
                bytes.len(),
            );
        }
    }

    #[inline(always)]
    pub(crate) fn patch_at_deferred(&mut self, offset: usize, bytes: &[u8]) {
        self.write_at(offset, bytes);
        if !bytes.is_empty() {
            let end = offset.saturating_add(bytes.len());
            if offset < self.dirty_icache_min {
                self.dirty_icache_min = offset;
            }
            if end > self.dirty_icache_max {
                self.dirty_icache_max = end;
            }
        }
    }

    #[inline(always)]
    pub(crate) fn flush_icache_if_dirty(&mut self) {
        if self.dirty_icache_min < self.dirty_icache_max {
            let start = self.dirty_icache_min;
            let len = self.dirty_icache_max - start;
            self.dirty_icache_min = usize::MAX;
            self.dirty_icache_max = 0;
            // SAFETY: `[start, start + len)` is strictly within `self.len` of `self.rx_ptr`.
            unsafe {
                let _ = FlushInstructionCache(
                    (-1isize) as HANDLE,
                    self.rx_ptr.as_ptr().add(start) as *const c_void,
                    len,
                );
            }
        }
    }

    #[inline(always)]
    pub(crate) const fn len(&self) -> usize {
        self.len
    }
}

impl Drop for WindowsDualMappedSlab {
    fn drop(&mut self) {
        // SAFETY: Both views and `handle` were created by `try_new` and owned exclusively by `self`.
        unsafe {
            UnmapViewOfFile(MEMORY_MAPPED_VIEW_ADDRESS {
                Value: self.rw_ptr.as_ptr() as *mut c_void,
            });
            UnmapViewOfFile(MEMORY_MAPPED_VIEW_ADDRESS {
                Value: self.rx_ptr.as_ptr() as *mut c_void,
            });
            CloseHandle(self.handle);
        }
    }
}

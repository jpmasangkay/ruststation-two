//! Unix (`Linux` & `macOS`) 4 GiB Fastmem Virtual Memory Arena (`mmap` + `shm_open`/`memfd_create`)
//! and `SIGSEGV`/`SIGBUS` `sigaction` fault redirection.

use std::ffi::c_void;
use std::ptr::{null_mut, NonNull};
#[cfg(not(target_os = "linux"))]
use std::sync::atomic::{AtomicU64, Ordering};

use super::{
    FastmemError, FASTMEM_ARENA_SIZE, FASTMEM_BIOS_SIZE, FASTMEM_RAM_SIZE, FASTMEM_SCRATCHPAD_SIZE,
};

#[cfg(not(target_os = "linux"))]
static SHM_COUNTER: AtomicU64 = AtomicU64::new(1);

fn create_anonymous_shm_fd(size: usize) -> Result<libc::c_int, FastmemError> {
    #[cfg(target_os = "linux")]
    let fd = {
        // SAFETY: `memfd_create` takes a valid NUL-terminated name and `MFD_CLOEXEC`.
        let name = c"ps2_fastmem".as_ptr();
        unsafe { libc::syscall(libc::SYS_memfd_create, name, libc::MFD_CLOEXEC) as libc::c_int }
    };
    #[cfg(not(target_os = "linux"))]
    let fd = {
        let id = SHM_COUNTER.fetch_add(1, Ordering::Relaxed);
        // SAFETY: `getpid` is always safe.
        let pid = unsafe { libc::getpid() };
        let name = format!("/ps2_fm_{pid}_{id}\0");
        // SAFETY: `shm_open` + immediate `shm_unlink` creates an anonymous unlinked shared fd.
        let fd = unsafe {
            libc::shm_open(
                name.as_ptr() as *const libc::c_char,
                libc::O_RDWR | libc::O_CREAT | libc::O_EXCL,
                0o600,
            )
        };
        if fd >= 0 {
            // SAFETY: Unlinking removes the name while keeping the open file descriptor alive.
            unsafe {
                libc::shm_unlink(name.as_ptr() as *const libc::c_char);
            }
        }
        fd
    };
    if fd < 0 {
        return Err(FastmemError::OsCallFailed {
            op: "create_shm_fd",
            code: std::io::Error::last_os_error().raw_os_error().unwrap_or(-1),
        });
    }
    // SAFETY: `fd` is a valid freshly created shared-memory descriptor.
    if unsafe { libc::ftruncate(fd, size as libc::off_t) } != 0 {
        let code = std::io::Error::last_os_error().raw_os_error().unwrap_or(-1);
        // SAFETY: Closing `fd` on error prevents descriptor leaks.
        unsafe {
            libc::close(fd);
        }
        return Err(FastmemError::OsCallFailed {
            op: "ftruncate",
            code,
        });
    }
    Ok(fd)
}

fn map_shared_fd(
    addr: *mut c_void,
    size: usize,
    prot: libc::c_int,
    flags: libc::c_int,
    fd: libc::c_int,
    file_offset: libc::off_t,
) -> Result<NonNull<u8>, FastmemError> {
    // SAFETY: `fd` is a valid shared memory descriptor covering `file_offset + size` bytes.
    let ptr = unsafe { libc::mmap(addr, size, prot, flags, fd, file_offset) };
    if ptr == libc::MAP_FAILED || ptr.is_null() {
        return Err(FastmemError::OsCallFailed {
            op: "mmap",
            code: std::io::Error::last_os_error().raw_os_error().unwrap_or(-1),
        });
    }
    NonNull::new(ptr as *mut u8).ok_or(FastmemError::OsCallFailed {
        op: "mmap_null",
        code: -1,
    })
}

pub(crate) struct UnixFastmemArena {
    arena_base: *mut u8,
    host_page_size: usize,
    ram_canonical: NonNull<u8>,
    spr_canonical: NonNull<u8>,
    bios_canonical: NonNull<u8>,
}

impl UnixFastmemArena {
    pub(crate) fn try_new() -> Result<Self, FastmemError> {
        // SAFETY: `sysconf(_SC_PAGESIZE)` returns the host virtual page size.
        let page_raw = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
        let host_page_size = if page_raw > 0 { page_raw as usize } else { 0 };
        if host_page_size == 0 || host_page_size > FASTMEM_SCRATCHPAD_SIZE {
            return Err(FastmemError::UnsupportedHostPageSize(host_page_size));
        }

        let ram_fd = create_anonymous_shm_fd(FASTMEM_RAM_SIZE)?;
        let spr_fd = match create_anonymous_shm_fd(FASTMEM_SCRATCHPAD_SIZE) {
            Ok(fd) => fd,
            Err(e) => {
                // SAFETY: Closing valid `ram_fd` on error.
                unsafe { libc::close(ram_fd) };
                return Err(e);
            }
        };
        let bios_fd = match create_anonymous_shm_fd(FASTMEM_BIOS_SIZE) {
            Ok(fd) => fd,
            Err(e) => {
                // SAFETY: Closing valid descriptors on error.
                unsafe {
                    libc::close(spr_fd);
                    libc::close(ram_fd);
                }
                return Err(e);
            }
        };

        let rw = libc::PROT_READ | libc::PROT_WRITE;
        let ro = libc::PROT_READ;

        let map_result = (|| -> Result<Self, FastmemError> {
            let ram_canonical = map_shared_fd(
                null_mut(),
                FASTMEM_RAM_SIZE,
                rw,
                libc::MAP_SHARED,
                ram_fd,
                0,
            )?;
            let spr_canonical = match map_shared_fd(
                null_mut(),
                FASTMEM_SCRATCHPAD_SIZE,
                rw,
                libc::MAP_SHARED,
                spr_fd,
                0,
            ) {
                Ok(p) => p,
                Err(e) => {
                    // SAFETY: Unmap `ram_canonical` on error.
                    unsafe {
                        libc::munmap(ram_canonical.as_ptr() as *mut c_void, FASTMEM_RAM_SIZE)
                    };
                    return Err(e);
                }
            };
            let bios_canonical = match map_shared_fd(
                null_mut(),
                FASTMEM_BIOS_SIZE,
                rw,
                libc::MAP_SHARED,
                bios_fd,
                0,
            ) {
                Ok(p) => p,
                Err(e) => {
                    // SAFETY: Unmap prior canonical views on error.
                    unsafe {
                        libc::munmap(
                            spr_canonical.as_ptr() as *mut c_void,
                            FASTMEM_SCRATCHPAD_SIZE,
                        );
                        libc::munmap(ram_canonical.as_ptr() as *mut c_void, FASTMEM_RAM_SIZE);
                    }
                    return Err(e);
                }
            };

            #[cfg(target_os = "linux")]
            let reserve_flags = libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_NORESERVE;
            #[cfg(not(target_os = "linux"))]
            let reserve_flags = libc::MAP_PRIVATE | libc::MAP_ANONYMOUS;

            // SAFETY: Reserves a fresh 4 GiB `PROT_NONE` virtual address space.
            let arena_raw = unsafe {
                libc::mmap(
                    null_mut(),
                    FASTMEM_ARENA_SIZE,
                    libc::PROT_NONE,
                    reserve_flags,
                    -1,
                    0,
                )
            };
            if arena_raw == libc::MAP_FAILED || arena_raw.is_null() {
                let code = std::io::Error::last_os_error().raw_os_error().unwrap_or(-1);
                // SAFETY: Unmap canonical views on error.
                unsafe {
                    libc::munmap(bios_canonical.as_ptr() as *mut c_void, FASTMEM_BIOS_SIZE);
                    libc::munmap(
                        spr_canonical.as_ptr() as *mut c_void,
                        FASTMEM_SCRATCHPAD_SIZE,
                    );
                    libc::munmap(ram_canonical.as_ptr() as *mut c_void, FASTMEM_RAM_SIZE);
                }
                return Err(FastmemError::OsCallFailed {
                    op: "mmap(4GiB)",
                    code,
                });
            }

            let arena = Self {
                arena_base: arena_raw as *mut u8,
                host_page_size,
                ram_canonical,
                spr_canonical,
                bios_canonical,
            };

            let fixed = libc::MAP_SHARED | libc::MAP_FIXED;
            for (vaddr_off, file_off, len) in [
                (
                    0x0008_0000usize,
                    0x0008_0000usize,
                    FASTMEM_RAM_SIZE - 0x0008_0000,
                ),
                (0x2008_0000, 0x0008_0000, FASTMEM_RAM_SIZE - 0x0008_0000),
                (0x3010_0000, 0x0010_0000, FASTMEM_RAM_SIZE - 0x0010_0000),
                (0x8000_0000, 0, FASTMEM_RAM_SIZE),
                (0xA000_0000, 0, FASTMEM_RAM_SIZE),
            ] {
                map_shared_fd(
                    arena.arena_base.wrapping_add(vaddr_off) as *mut c_void,
                    len,
                    rw,
                    fixed,
                    ram_fd,
                    file_off as libc::off_t,
                )?;
            }
            map_shared_fd(
                arena.arena_base.wrapping_add(0x7000_0000) as *mut c_void,
                FASTMEM_SCRATCHPAD_SIZE,
                rw,
                fixed,
                spr_fd,
                0,
            )?;
            for offset in [0x1FC0_0000usize, 0x9FC0_0000, 0xBFC0_0000] {
                map_shared_fd(
                    arena.arena_base.wrapping_add(offset) as *mut c_void,
                    FASTMEM_BIOS_SIZE,
                    ro,
                    fixed,
                    bios_fd,
                    0,
                )?;
            }

            Ok(arena)
        })();

        // Shared mappings retain kernel references even after closing the fds.
        // SAFETY: All 3 descriptors are valid and no longer needed after `mmap`.
        unsafe {
            libc::close(bios_fd);
            libc::close(spr_fd);
            libc::close(ram_fd);
        }
        map_result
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

impl Drop for UnixFastmemArena {
    fn drop(&mut self) {
        // SAFETY: All 4 mappings were created by `mmap` with these exact lengths and are owned by `self`.
        unsafe {
            libc::munmap(self.arena_base as *mut c_void, FASTMEM_ARENA_SIZE);
            libc::munmap(
                self.bios_canonical.as_ptr() as *mut c_void,
                FASTMEM_BIOS_SIZE,
            );
            libc::munmap(
                self.spr_canonical.as_ptr() as *mut c_void,
                FASTMEM_SCRATCHPAD_SIZE,
            );
            libc::munmap(self.ram_canonical.as_ptr() as *mut c_void, FASTMEM_RAM_SIZE);
        }
    }
}

#[cfg(target_arch = "x86_64")]
extern "C" fn fastmem_signal_handler(
    sig: libc::c_int,
    info: *mut libc::siginfo_t,
    ucontext: *mut c_void,
) {
    if !info.is_null() && !ucontext.is_null() {
        // SAFETY: Kernel delivers a valid `siginfo_t` and `ucontext_t` to `SA_SIGINFO` handlers.
        let fault_addr = unsafe { (*info).si_addr() as usize };
        #[cfg(target_os = "linux")]
        // SAFETY: Kernel delivers a valid `ucontext_t` whose `REG_RIP` slot holds the faulting IP.
        let rip_slot: &mut libc::greg_t = unsafe {
            let uc = &mut *(ucontext as *mut libc::ucontext_t);
            &mut uc.uc_mcontext.gregs[libc::REG_RIP as usize]
        };
        #[cfg(target_os = "macos")]
        // SAFETY: Kernel delivers a valid `ucontext_t` whose `__ss.__rip` slot holds the faulting IP.
        let rip_slot: &mut u64 = unsafe {
            let uc = &mut *(ucontext as *mut libc::ucontext_t);
            &mut (*uc.uc_mcontext).__ss.__rip
        };

        #[cfg(any(target_os = "linux", target_os = "macos"))]
        {
            let fault_rip = *rip_slot as usize;
            // SAFETY: `lookup_fastmem_redirect` is lock-free and allocation-free.
            if let Some(resume_rip) =
                unsafe { super::lookup_fastmem_redirect(fault_rip, fault_addr) }
            {
                #[cfg(target_os = "linux")]
                {
                    *rip_slot = resume_rip as libc::greg_t;
                }
                #[cfg(target_os = "macos")]
                {
                    *rip_slot = resume_rip as u64;
                }
                return;
            }
        }
    }
    // Non-JIT fault: restore default handler and re-raise so the OS reports the real crash.
    // SAFETY: `signal(sig, SIG_DFL)` and `raise(sig)` are async-signal-safe POSIX functions.
    unsafe {
        libc::signal(sig, libc::SIG_DFL);
        libc::raise(sig);
    }
}

#[cfg(target_arch = "x86_64")]
pub(crate) fn install_signal_handler() -> bool {
    // SAFETY: Installs `fastmem_signal_handler` with `SA_SIGINFO` for `SIGSEGV` and `SIGBUS`.
    unsafe {
        let mut sa: libc::sigaction = std::mem::zeroed();
        sa.sa_sigaction = fastmem_signal_handler as *const () as usize;
        sa.sa_flags = libc::SA_SIGINFO;
        libc::sigemptyset(&mut sa.sa_mask);
        let ok_segv = libc::sigaction(libc::SIGSEGV, &sa, null_mut()) == 0;
        let ok_bus = libc::sigaction(libc::SIGBUS, &sa, null_mut()) == 0;
        ok_segv && ok_bus
    }
}

/// Strict W^X dual-mapped JIT code slab on Unix (`memfd_create`/`shm_open` + separate `R-X` and
/// `RW-` `MAP_SHARED` views).
pub(crate) struct UnixDualMappedSlab {
    rx_ptr: NonNull<u8>,
    rw_ptr: NonNull<u8>,
    len: usize,
}

impl UnixDualMappedSlab {
    pub(crate) fn try_new(size: usize) -> Result<Self, FastmemError> {
        let fd = create_anonymous_shm_fd(size)?;
        let res = (|| -> Result<Self, FastmemError> {
            let rx_ptr = map_shared_fd(
                null_mut(),
                size,
                libc::PROT_READ | libc::PROT_EXEC,
                libc::MAP_SHARED,
                fd,
                0,
            )?;
            let rw_ptr = match map_shared_fd(
                null_mut(),
                size,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_SHARED,
                fd,
                0,
            ) {
                Ok(p) => p,
                Err(e) => {
                    // SAFETY: Unmap `rx_ptr` on error.
                    unsafe { libc::munmap(rx_ptr.as_ptr() as *mut c_void, size) };
                    return Err(e);
                }
            };
            Ok(Self {
                rx_ptr,
                rw_ptr,
                len: size,
            })
        })();
        // SAFETY: Both `MAP_SHARED` views retain kernel references after closing `fd`.
        unsafe { libc::close(fd) };
        res
    }

    #[inline(always)]
    pub(crate) fn rx_base(&self) -> *const u8 {
        self.rx_ptr.as_ptr() as *const u8
    }

    #[inline(always)]
    pub(crate) fn write_at(&mut self, offset: usize, bytes: &[u8]) {
        assert!(offset.saturating_add(bytes.len()) <= self.len);
        // SAFETY: `self.rw_ptr` is exclusively owned, writable across `self.len` bytes, and
        // bounds-checked above.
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
        std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
    }

    #[inline(always)]
    pub(crate) fn patch_at_deferred(&mut self, offset: usize, bytes: &[u8]) {
        self.write_at(offset, bytes);
    }

    #[inline(always)]
    pub(crate) fn flush_icache_if_dirty(&mut self) {
        std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
    }

    #[inline(always)]
    pub(crate) const fn len(&self) -> usize {
        self.len
    }
}

impl Drop for UnixDualMappedSlab {
    fn drop(&mut self) {
        // SAFETY: Both mappings were created by `mmap` with `self.len` and owned exclusively by `self`.
        unsafe {
            libc::munmap(self.rw_ptr.as_ptr() as *mut c_void, self.len);
            libc::munmap(self.rx_ptr.as_ptr() as *mut c_void, self.len);
        }
    }
}

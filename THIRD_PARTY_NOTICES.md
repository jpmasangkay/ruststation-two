# Third-Party Notices

This project includes reference constants and algorithmic attribution derived from open-source third-party software under permissive licenses as listed below.

---

## Play! (`jpd002/Play-`)

- **License**: BSD 2-Clause License
- **Repository**: <https://github.com/jpd002/Play->
- **Source files referenced**:
  - `Source/ee/MA_VU_Lower.cpp`, `Source/ee/Vpu.cpp`, `Source/ee/Vif1.cpp`, `Source/ee/GIF.cpp`, `Source/ee/Dmac_Channel.cpp`, `Source/ee/DMAC.cpp` (commit `af025c07c86323fa2edaa3cba5b8a63b9a025563`, `2026-03-11`; `master` HEAD `1f27232772e484bfb79364b751b84f41f4c87481`, dates read `2026-11-15` & `2026-11-22`) -> `crates/ps2-core/src/vu/efu.rs` (`ESIN`, `EEXP`, and `EATAN*` polynomial approximation constants and evaluation formulas/sequences), `crates/ps2-core/src/vu/micro.rs` (`XTOP`/`XITOP`/`XGKICK` encodings), `crates/ps2-core/src/gif/mod.rs` (`PATH1` VU1 memory wraparound), and `crates/ps2-core/src/bus/dmac.rs` (`DMAC D1` `VIF1` `DIR == 0` hardware `GS -> EE` VRAM readback direction)
  - `Source/gs/GSHandler.h`, `Source/gs/GSHandler.cpp`, `Source/gs/GsPixelFormats.h`, `Source/gs/GsPixelFormats.cpp`, `Source/gs/GSH_OpenGL/GSH_OpenGL.cpp`, `Source/gs/GSH_OpenGL/GSH_OpenGL_Shader.cpp`, `Source/gs/GSH_OpenGL/GSH_OpenGL_Texture.cpp`, `Source/gs/GSH_Vulkan/GSH_Vulkan.cpp`, `Source/gs/GSH_Vulkan/GSH_VulkanDrawDesktop.cpp`, `Source/gs/GSH_Vulkan/GSH_VulkanDrawUtils.cpp`, `Source/gs/GSH_Vulkan/GSH_VulkanMemoryUtils.cpp`, `Source/gs/GSH_Vulkan/GSH_VulkanPresent.cpp` (`master` commit `1f27232772e484bfb79364b751b84f41f4c87481`, dates read `2026-11-15`, `2026-11-20`, & `2026-11-22`) -> `crates/ps2-gs/src/vram.rs` (GS VRAM page/block/column swizzle tables and dimensions), `crates/ps2-gs/src/regs.rs` (GS internal and privileged display register bit-field layouts), `crates/ps2-gs/src/texture.rs`, `crates/ps2-gs/src/fragment.rs`, `crates/ps2-gs/src/raster.rs` (nearest/bilinear/mipmapped texturing, CLUT swizzle, Step 3b per-fragment pipeline stage order, and 16-bit alpha/pixel conversions), and `crates/ps2-gs/src/pcrtc.rs` (PCRTC display rectangle derivation, interlaced frame-mode half-height, and `0x80 = 1.0` layer merge alpha saturation)
  - `Source/OpticalMedia.cpp`, `Source/DiskUtils.cpp`, `Source/ISO9660/ISO9660.cpp`, `Source/iop/Iop_Cdvdman.cpp` (`master` commit `1f27232772e484bfb79364b751b84f41f4c87481`, date read `2026-11-22`) -> `crates/ps2-cdvd/src/disc.rs`, `cue.rs`, `iso9660.rs`, `rtc.rs` (single-layer DVD sector ceiling, dual-layer secondary PVD scan heuristic, 2352-byte CD Mode 2 XA vs Mode 1 offsets, `SYSTEM.CNF` serial parsing, and RTC BCD byte layout)
  - `Source/iop/Iop_RootCounters.cpp`, `Source/iop/Iop_Sio2.cpp`, `Source/ee/SIF.cpp` (`master` commit `1f27232772e484bfb79364b751b84f41f4c87481`, date read `2026-11-23`) -> `crates/ps2-core/src/bus/iop_timers.rs`, `sio2.rs`, `sif.rs` (IOP root counter T2 gate stop & 16/32-bit counter widths, SIO2 9-bit `SEND3` length masks & DualShock 2 command protocol, and SIF FIFO transfer direction semantics)
  - `Source/ee/IPU.h`, `Source/ee/IPU.cpp`, `Source/ee/IPU_{MacroblockAddressIncrement,MacroblockTypeI,MacroblockTypeP,MacroblockTypeB,MotionCode,DmVector}Table.cpp`, `Source/iop/Iop_Spu2.h`, `Source/iop/Iop_Spu2.cpp`, `Source/iop/Iop_Spu2_Core.h`, `Source/iop/Iop_Spu2_Core.cpp`, `Source/iop/Iop_SpuBase.h`, `Source/iop/Iop_SpuBase.cpp` (`master` commit `1f27232772e484bfb79364b751b84f41f4c87481`, dates read `2026-11-23` & `2026-11-24`) -> `crates/ps2-core/src/bus/ipu/{mod,tables,csc}.rs` (IPU register layouts, `VDEC` `(bit_len << 16) | value` encodings, `TH0`/`TH1` RGB alpha thresholding, `BDEC`/`IDEC`/`CSC` command semantics) and `crates/ps2-spu2/src/{adsr,core,regs,reverb}.rs` (SPU2 core register offsets, 160-entry ADSR log delta & volume sweep tables, `IRQA` watch, and 24 kHz IIR+Comb+AllPass reverb equations)

## Play--Framework (`jpd002/Play--Framework`)

- **License**: BSD 2-Clause License (same author & BSD 2-Clause license text as `Play!` above, verified in repository `License.txt` on `2026-11-24`).
- **Repository**: <https://github.com/jpd002/Play--Framework>
- **Source files referenced**:
  - `src/mpeg2/{CodedBlockPatternTable,DcSizeLuminanceTable,DcSizeChrominanceTable,DctCoefficientTable,DctCoefficientTable0,DctCoefficientTable1,QuantiserScaleTable,InverseScanTable}.cpp` and `src/idct/IEEE1180.cpp` (date read `2026-11-24`) -> `crates/ps2-core/src/bus/ipu/{tables,idct}.rs` (standard ISO/IEC 13818-2 MPEG-2 VLC tables, quantiser scale & inverse scan tables, and IEEE-1180 separable 8×8 cosine IDCT basis).

### Exact License Text (`License.txt`)

```text
Copyright (c) 2006-2026, Jean-Philip Desjardins
All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

 * Redistributions of source code must retain the above copyright notice,
   this list of conditions and the following disclaimer.
 * Redistributions in binary form must reproduce the above copyright
   notice, this list of conditions and the following disclaimer in the
   documentation and/or other materials provided with the distribution.

THIS SOFTWARE IS PROVIDED BY THE AUTHOR AND CONTRIBUTORS ``AS IS'' AND ANY
EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED
WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE AUTHOR OR CONTRIBUTORS BE LIABLE FOR ANY
DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES
(INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT
LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY
OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH
DAMAGE.
```

---

## ps2dev/ps2sdk (`ps2dev/ps2sdk`)

- **License**: The Academic Free License v. 2.0 (`AFL-2.0`, per opened root `LICENSE`; permissive OSI-approved academic license, non-GPL/non-AGPL).
- **Repository**: <https://github.com/ps2dev/ps2sdk>
- **Commit / Date read**: `b04e8973c8a9839d0653d87a8d30cc67fd3c3f05`, dates read `2026-11-15` & `2026-11-22`.
- **Files opened (`FETCHED`)**:
  - `LICENSE`
  - `common/include/gs_gp.h`
  - `common/include/gs_privileged.h`
  - `common/include/gs_psm.h`
  - `ee/libgs/include/libgs.h`
  - `ee/libgs/src/dma.c`, `ee/dma/src/dma.c`, `ee/dma/include/dma.h`
  - `common/include/dev5_mmio_hwport.h`, `common/include/iop_regs.h`, `common/include/libcdvd-common.h`
  - `iop/cdvd/cdvdman/src/cdvdman.c`, `ee/rpc/cdvd/src/scmd.c`
  - `ee/kernel/include/osd_config.h`, `ee/kernel/src/osd_config.c`, `ee/kernel/include/rom0_info.h`, `ee/kernel/src/rom0_info.c`
  - `iop/fs/romdrv/include/romdrv.h`, `iop/fs/romdrv/src/romdrv.c`, `iop/fs/adddrv/src/adddrv.c`, `iop/fs/addrom2/src/addrom2.c`, `iop/fs/eromdrv/src/eromdrv.c`
  - `common/include/sif_mmio_hwport.h`, `common/include/iop_mmio_hwport.h`, `common/include/dev9regs.h`, `iop/system/boardinf/src/boardinf.c`, `iop/system/eeconf/src/eeconf.c`, `iop/system/timrman/src/timrman.c`, `iop/system/sifman/src/sifman.c`, `iop/sio/sio2man/src/sio2man.c` (date read `2026-11-23`)
  - `iop/dev9/dev9/src/ps2dev9.c`, `iop/system/ssbusc/include/ssbusc.h`, `iop/system/ssbusc/src/ssbusc.c`, `common/include/ee_regs.h`, `common/include/spu2_mmio_hwport.h`, `common/include/libsd-common.h`, `iop/sound/libsd/include/spu2regs.h`, `iop/sound/libsd/src/{freesd,block,voice}.c` (date read `2026-11-23`; SPU2 MMIO map, `STATX`/`CORE_ATTR` handshake bits, IOP DMA Ch 4/7 block/voice modes, `DEV9` probe flags, and `SSBUSC_DEV_DEV9M` mapping)
  - `common/include/sifrpc-common.h`, `ee/kernel/include/kernel.h`, `ee/kernel/src/{sifrpc,fileio}.c`, `iop/kernel/include/kerr.h`, `iop/system/threadman/include/{thbase,thsemap,thevent,thmsgbx,thvpool}.h`, `iop/system/intrman/include/intrman.h`, `iop/system/sysclib/include/sysclib.h`, `iop/memorycard/mcman/src/mcsio2.c`, `ee/mpeg/src/{libmpeg,libmpeg_core}.c` (date read `2026-11-24`; EE/IOP HLE kernel syscall/IRX ABI layouts, `SifRpcClientData_t` completion semaphore & `end_function` offsets, IOP `kerr.h` error codes, 8 MiB Memory Card `0x81` SIO2 command framing, and EE `IPU` `PCT[26:24]`/`IPU_BP` rollback/zigzag `SETIQ`/D3 Scratchpad/D4 DMA protocols)
- **Permissive-license & non-code hardware-fact usage rationale**:
  - `ps2sdk`'s root `LICENSE` is `AFL-2.0` (a permissive, OSI-approved academic license compatible with this workspace's permissive-only rule).
  - Moreover, no C source code or macro text from `ps2sdk` was copied into the repository. Only factual hardware register bit offsets, masks, and `PSM` numeric opcodes were consulted (and cross-checked with `local/ps2tek/index.html` and BSD-2 `Play!`), re-expressed in independent Rust structs in `crates/ps2-gs/src/regs.rs` and `crates/ps2-gs/src/vram.rs`.

### Source Attribution & Copyright Notice (`ps2dev/ps2sdk` / `ee/libgs/include/libgs.h`)

Per Section 6 (_Attribution Rights_) of `AFL-2.0`, this repository retains the copyright and licensing notices from the consulted `ps2sdk` headers (`common/include/gs_gp.h`, `common/include/gs_privileged.h`, `common/include/gs_psm.h`, `ee/libgs/include/libgs.h`) and notes that hardware register bit layouts and constants were re-expressed in independent Rust definitions rather than distributing modified copies of `ps2sdk` C headers:

```text
/*
# _____     ___ ____     ___ ____
#  ____|   |    ____|   |        | |____|
# |     ___|   |____ ___|    ____| |    \    PS2DEV Open Source Project.
#-----------------------------------------------------------------------
# (c) 2009 Lion
# Licenced under Academic Free License version 2.0
# Review ps2sdk README & LICENSE files for further details.
*/
```

### Exact License Text (`LICENSE` in `ps2dev/ps2sdk`)

```text
  The Academic Free License
  v. 2.0

This Academic Free License (the "License") applies to any original work
of authorship (the "Original Work") whose owner (the "Licensor") has
placed the following notice immediately following the copyright notice
for the Original Work:

    *Licensed under the Academic Free License version 2.0*

1) *Grant of Copyright License.* Licensor hereby grants You a
world-wide, royalty-free, non-exclusive, perpetual, sublicenseable
license to do the following:

    a) to reproduce the Original Work in copies;

    b) to prepare derivative works ("Derivative Works") based upon the
    Original Work;

    c) to distribute copies of the Original Work and Derivative Works to
    the public;

    d) to perform the Original Work publicly; and

    e) to display the Original Work publicly.

2) *Grant of Patent License.* Licensor hereby grants You a world-wide,
royalty-free, non-exclusive, perpetual, sublicenseable license, under
patent claims owned or controlled by the Licensor that are embodied in
the Original Work as furnished by the Licensor, to make, use, sell and
offer for sale the Original Work and Derivative Works.

3) *Grant of Source Code License.* The term "Source Code" means the
preferred form of the Original Work for making modifications to it and
all available documentation describing how to modify the Original Work.
Licensor hereby agrees to provide a machine-readable copy of the Source
Code of the Original Work along with each copy of the Original Work that
Licensor distributes. Licensor reserves the right to satisfy this
obligation by placing a machine-readable copy of the Source Code in an
information repository reasonably calculated to permit inexpensive and
convenient access by You for as long as Licensor continues to distribute
the Original Work, and by publishing the address of that information
repository in a notice immediately following the copyright notice that
applies to the Original Work.

4) *Exclusions From License Grant. *Neither the names of Licensor, nor
the names of any contributors to the Original Work, nor any of their
trademarks or service marks, may be used to endorse or promote products
derived from this Original Work without express prior written permission
of the Licensor. Nothing in this License shall be deemed to grant any
rights to trademarks, copyrights, patents, trade secrets or any other
intellectual property of Licensor except as expressly stated herein. No
patent license is granted to make, use, sell or offer to sell
embodiments of any patent claims other than the licensed claims defined
in Section 2. No right is granted to the trademarks of Licensor even if
such marks are included in the Original Work. Nothing in this License
shall be interpreted to prohibit Licensor from licensing under different
terms from this License any Original Work that Licensor otherwise would
have a right to license.

5) This section intentionally omitted.

6) *Attribution Rights.* You must retain, in the Source Code of any
Derivative Works that You create, all copyright, patent or trademark
notices from the Source Code of the Original Work, as well as any
notices of licensing and any descriptive text identified therein as an
"Attribution Notice." You must cause the Source Code for any Derivative
Works that You create to carry a prominent Attribution Notice reasonably
calculated to inform recipients that You have modified the Original Work.

7) *Warranty of Provenance and Disclaimer of Warranty.* Licensor
warrants that the copyright in and to the Original Work and the patent
rights granted herein by Licensor are owned by the Licensor or are
sublicensed to You under the terms of this License with the permission
of the contributor(s) of those copyrights and patent rights. Except as
expressly stated in the immediately proceeding sentence, the Original
Work is provided under this License on an "AS IS" BASIS and WITHOUT
WARRANTY, either express or implied, including, without limitation, the
warranties of NON-INFRINGEMENT, MERCHANTABILITY or FITNESS FOR A
PARTICULAR PURPOSE. THE ENTIRE RISK AS TO THE QUALITY OF THE ORIGINAL
WORK IS WITH YOU. This DISCLAIMER OF WARRANTY constitutes an essential
part of this License. No license to Original Work is granted hereunder
except under this disclaimer.

8) *Limitation of Liability.* Under no circumstances and under no legal
theory, whether in tort (including negligence), contract, or otherwise,
shall the Licensor be liable to any person for any direct, indirect,
special, incidental, or consequential damages of any character arising
as a result of this License or the use of the Original Work including,
without limitation, damages for loss of goodwill, work stoppage,
computer failure or malfunction, or any and all other commercial damages
or losses. This limitation of liability shall not apply to liability for
death or personal injury resulting from Licensor's negligence to the
extent applicable law prohibits such limitation. Some jurisdictions do
not allow the exclusion or limitation of incidental or consequential
damages, so this exclusion and limitation may not apply to You.

9) *Acceptance and Termination.* If You distribute copies of the
Original Work or a Derivative Work, You must make a reasonable effort
under the circumstances to obtain the express assent of recipients to
the terms of this License. Nothing else but this License (or another
written agreement between Licensor and You) grants You permission to
create Derivative Works based upon the Original Work or to exercise any
of the rights granted in Section 1 herein, and any attempt to do so
except under the terms of this License (or another written agreement
between Licensor and You) is expressly prohibited by U.S. copyright law,
the equivalent laws of other countries, and by international treaty.
Therefore, by exercising any of the rights granted to You in Section 1
herein, You indicate Your acceptance of this License and all of its
terms and conditions.

10) *Termination for Patent Action.* This License shall terminate
automatically and You may no longer exercise any of the rights granted
to You by this License as of the date You commence an action, including
a cross-claim or counterclaim, for patent infringement (i) against
Licensor with respect to a patent applicable to software or (ii) against
any entity with respect to a patent applicable to the Original Work (but
excluding combinations of the Original Work with other software or
hardware).

11) *Jurisdiction, Venue and Governing Law.* Any action or suit relating
to this License may be brought only in the courts of a jurisdiction
wherein the Licensor resides or in which Licensor conducts its primary
business, and under the laws of that jurisdiction excluding its
conflict-of-law provisions. The application of the United Nations
Convention on Contracts for the International Sale of Goods is expressly
excluded. Any use of the Original Work outside the scope of this License
or after its termination shall be subject to the requirements and
penalties of the U.S. Copyright Act, 17 U.S.C. § 101 et seq., the
equivalent laws of other countries, and international treaty. This
section shall survive the termination of this License.

12) *Attorneys Fees.* In any action to enforce the terms of this License
or seeking damages relating thereto, the prevailing party shall be
entitled to recover its costs and expenses, including, without
limitation, reasonable attorneys' fees and costs incurred in connection
with such action, including any appeal of such action. This section
shall survive the termination of this License.

13) *Miscellaneous.* This License represents the complete agreement
concerning the subject matter hereof. If any provision of this License
is held to be unenforceable, such provision shall be reformed only to
the extent necessary to make it enforceable.

14) *Definition of "You" in This License.* "You" throughout this
License, whether in upper or lower case, means an individual or a legal
entity exercising rights under, and complying with all of the terms of,
this License. For legal entities, "You" includes any entity that
controls, is controlled by, or is under common control with you. For
purposes of this definition, "control" means (i) the power, direct or
indirect, to cause the direction or management of such entity, whether
by contract or otherwise, or (ii) ownership of fifty percent (50%) or
more of the outstanding shares, or (iii) beneficial ownership of such
entity.

15) *Right to Use.* You may use the Original Work in all ways not
otherwise restricted or conditioned by this License or by law, and
Licensor promises not to interfere with or be responsible for such uses
by You.

This license is Copyright (C) 2003 Lawrence E. Rosen. All rights
reserved. Permission is hereby granted to copy and distribute this
license without modification. This license may not be modified without
the express written permission of its copyright owner.
```

---

## `zstd` Rust Crate (`gyscos/zstd-rs` & `facebook/zstd`)

- **Usage**: Scoped strictly to `crates/ps2-gs-runner` (`Cargo.toml` dependency `zstd = "0.13"`, resolved `0.13.5` wrapping `zstd-sys` + `zstd 1.5.7`) for streaming RFC 8878 `.gs.zst` dump decompression and test compression (`ps2-gs` and `ps2-core` have zero compression dependencies).
- **Licenses**: `zstd` (`BSD-3-Clause`; `0.13.3` `MIT`), `zstd-safe` / `zstd-sys` (`MIT OR Apache-2.0`), upstream `facebook/zstd` (`BSD-3-Clause` dual-licensed `BSD-3-Clause OR GPL-2.0` — used under the permissive `BSD-3-Clause` option).

---

## Open-PS2-Loader (`ps2homebrew/Open-PS2-Loader`)

- **License**: Academic Free License v. 3.0 (`AFL-3.0`, permissive OSI-approved academic license, non-GPL/non-AGPL).
- **Repository**: <https://github.com/ps2homebrew/Open-PS2-Loader>
- **Usage**: Clean-room reference for the `.zso` (`ZISO`) LZ4 compressed ISO container format (`24`-byte `CISO`/`ZISO` header, `u32` block-offset index table bit-31 raw/compressed polarity, and `align`-padded LZ4 block decoding semantics) re-expressed independently in `crates/ps2-cdvd/src/cso.rs`. No C/Python source code from Open-PS2-Loader was copied into this repository.

---

## Compressed Disc Image Crates in `crates/ps2-cdvd` (`chd`, `flate2`, `lz4_flex`)

- **Usage**: Scoped strictly to `crates/ps2-cdvd` behind default-enabled optional Cargo features `cso` (`flate2`, `lz4_flex`) and `chd` (`chd` with `std`, `cd_full`, `fast_lzma`; `encode` enabled in `[dev-dependencies]` only for synthetic unit tests). `ps2-core`, `ps2-gs`, and `ps2-spu2` carry zero compression crate dependencies.
- **Licenses**:
  - `chd` (`SnowflakePowered/chd-rs`, `0.4.0`): `BSD-3-Clause` (with pure-Rust permissive transitive codecs `lzma-rust2` `Apache-2.0`, `zrip*` `MIT`, `claxon` `Apache-2.0`, `zlib-rs` `Zlib`).
  - `flate2` (`1.1.11`, pure-Rust `rust_backend` via `miniz_oxide`): `MIT OR Apache-2.0`.
  - `lz4_flex` (`0.11.7`): `MIT`.

---

## Dynamic Recompiler & OS Virtual Memory Crates (`crates/ps2-jit`, `crates/ps2-common`)

- **Usage**:
  - `dynasm` / `dynasmrt` (`5.1.0`, `CensoredUsername/dynasm-rs`): Scoped strictly to `crates/ps2-jit` for compile-time-validated x86-64 machine-code assembly and executable buffer management (used unmodified from crates.io; `ps2-core`, `ps2-gs`, `ps2-cdvd`, and `ps2-spu2` carry zero JIT/assembler dependencies).
  - `rustc-hash` (`2.1.3`) and `smallvec` (`1.16.5`): Scoped to `crates/ps2-jit` for low-overhead code-cache indexing and per-page SMC block lists.
  - `windows-sys` (`0.61.2`) and `libc` (`0.2.191`): Scoped to `crates/ps2-common::vmem` for OS 4 GiB virtual-memory fastmem arenas (`VirtualAlloc2`/`MapViewOfFile3` on Windows; `memfd_create`/`shm_open` + `mmap` on Unix), strict W^X dual-mapped code slabs, and VEH/`sigaction` fastmem fault redirection.
- **Licenses**:
  - `dynasm` / `dynasmrt` (`5.1.0`): **Mozilla Public License 2.0 (`MPL-2.0`)** — weak file-level copyleft, non-GPL/non-AGPL; upstream source repository at <https://github.com/CensoredUsername/dynasm-rs>.
  - `rustc-hash` (`2.1.3`), `smallvec` (`1.16.5`), `memmap2` (`0.9.12`), `fnv` (`1.0.7`), `libc` (`0.2.191`), `windows-sys` (`0.61.2`): `MIT OR Apache-2.0` (`Apache-2.0 / MIT`).
  - `byteorder` (`1.5.0`): `Unlicense OR MIT`.

---

## Vulkan 1.1 Hardware GS Crates (`crates/ps2-gs`, opt-in `vulkan` feature)

- **Usage**: Scoped strictly behind the opt-in `vulkan` Cargo feature in `crates/ps2-gs` (default GPU-less builds carry zero Vulkan dependencies and zero `unsafe` in `ps2-gs`):
  - `ash` (`0.38`, `ash-rs/ash`): Raw Vulkan 1.1 FFI bindings with dynamic runtime loader (`libloading`), allowing graceful fallback to the reference SW GS when no Vulkan 1.1 ICD is installed.
  - `gpu-allocator` (`0.28`, `Traverse-Research/gpu-allocator`, `default-features = false`, `features = ["std", "vulkan"]`): Pure-Rust TLSF GPU memory sub-allocator for Vulkan device/host buffers and offscreen render targets.
  - `naga` (`30.0`, `gfx-rs/wgpu`, `default-features = false`, `features = ["wgsl-in", "spv-out"]`): Pure-Rust WGSL -> SPIR-V shader compiler (zero C++/CMake/`shaderc` toolchain dependencies).
- **Licenses**:
  - `ash` (`0.38`): `MIT OR Apache-2.0`.
  - `gpu-allocator` (`0.28`): `MIT OR Apache-2.0`.
  - `naga` (`30.0`): `MIT OR Apache-2.0`.

---

## Concurrency Model-Checking Dev-Dependency (`crates/ps2-common`, `[dev-dependencies]` only)

- **Usage**: `loom` (`0.7.3`, `tokio-rs/loom`) is scoped strictly to `crates/ps2-common`'s `[dev-dependencies]` for exhaustive Dekker `fence(Ordering::SeqCst)` and lock-free SPSC ring model checking (`RUSTFLAGS="--cfg loom" cargo test -p ps2-common --lib` and fence-omission mutation testing). Zero `loom` code is compiled into library or release binaries.
- **Licenses**:
  - `loom` (`0.7.3`): `MIT`.
  - `generator` (`0.8.12`), `scoped-tls` (`1.0.1`), `cfg-if` (`1.0.5`), and `windows-*` helper crates: `MIT OR Apache-2.0`.

---

## Runtime `GameDb` / Per-Game TOML Configuration Crates (`crates/ps2-core`)

- **Usage**: Clean-room runtime configuration parsing in `crates/ps2-core/src/gamedb.rs` (`serde = "1.0"` with `derive`, `toml = "0.9"` with `default-features = false, features = ["parse", "serde"]`) for optional user-supplied `GameDb` TOML files and per-game `<SERIAL>.toml` overrides. Zero GPL/AGPL compatibility databases (such as `GameIndex.yaml`) are bundled or parsed.
- **Net-new crates added to `Cargo.lock` (`9` crates, all permissive, MSRV `<= 1.85`, `0` GPL/AGPL)**:
  - `serde` (`1.0.229`), `serde_core` (`1.0.229`), `serde_derive` (`1.0.229`), `serde_spanned` (`1.1.3`): `MIT OR Apache-2.0`.
  - `toml` (`0.9.12+spec-1.1.0`), `toml_datetime` (`0.7.5+spec-1.1.0`), `toml_parser` (`1.1.7+spec-1.1.0`): `MIT OR Apache-2.0`.
  - `winnow` (`0.7.15`, `1.0.5`): `MIT`.

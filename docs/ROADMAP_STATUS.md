# PS2 Emulator Roadmap Status (`docs/ROADMAP_STATUS.md`)

## Phase 1 Status: COMPLETE (`tag: phase1-done`)
- **Hardware Gate**: `35 / 35 PASS` (`23` EE CPU/COP0/COP1/MMI/MMU + `5` EE DMAC/SPR + `7` IOP R3000A).
- **LLE BIOS Boot (`Task 6b`)**: `PARTIAL` — reaches `EECONF` (`2,180,464` EE, `272,558` IOP cycles); stops at `IOP PC = 0x0000_AFA0` on CDVD `0x1F40_2005` (deferred to Phase 3 `ps2-cdvd`).

## Phase 2a Status: COMPLETE (`tags: phase2a-core`, `phase2a-done`, `51 / 52`, EFU partial)
- **Hardware Gate**: `51 / 52 PASSED`, `1 DEFERRED`, `0 FAILED` (`cpu/vu0_macro` 2, `vu/` 6/7 pass, `dma/vif` 6, `gs/` 2).
- **Deferred Suite (`vu/lower/efu.elf`)**: reason `"partial: 184/208 vectors; see HARDWARE_NOTES.md EFU section"` (`5` ops `16/16`, `8` ops `PARTIAL`, `0` fail).

## Speed Baseline (Release: `lto = "fat"`, `codegen-units = 1`, `panic = "abort"`)
- **Phase 1 Gate (`35` suites)**: `81,148,523` cycles (Phase 2b closure median `1.753 s` = `46.28 Mcycles/s`; cool-machine baseline `1.526 s` = `53.17 Mcycles/s`).
- **Phase 1+2a Bench (`52` suites)**: `114,417,068` EE + `30,724` IOP = `114,447,792` cycles — Phase 2b closure median `2.528 s` (`45.26 Mcycles/s`, best `2.382 s` / `48.04 Mcycles/s`); cool-machine baseline `2.148 s` (`53.28 Mcycles/s`); Tier A laptop `4.106 s` (`27.87 Mcycles/s`). See `docs/PERFORMANCE_TARGETS.md`.

## `GUESS` / `SEARCH-ONLY` / Untested-by-Hardware Areas (`docs/HARDWARE_NOTES.md`, `docs/GS_GUESSES.md`)
- **EE/MCH Stubs (`GUESS`)**: `0x1000_F500` (`EeDmac::d_f500`) and non-`F430`/`F440` `RdramMch` slots (`TODO(verify)`).
- **GS Privileged (`SEARCH-ONLY` / `GUESS`)**: `GS_CSR` bits beyond `SIGNAL`/`FINISH` (`HSINT`, `VSINT`, `EDWINT`, `FLUSH`/`RESET`, `NFIELD`/`FIELD`, `FIFO`, `REV`/`ID = 0x551B`), second-`SIGNAL` stall, `GS_IMR`, PCRTC partial-alpha/16-bit/interlace edge cases (`G-036`), and clean-room `.gs` schema boundary (`G-037`).
- **GIF / VU1 (`untested by hardware suites`)**: `IMT` intermittent preemption & `PATH3` save/restore (`GIF_P3CNT`/`GIF_P3TAG`), `M3R` boundary, `PSE`-gated debug reads, `REGLIST` odd-count discard, `XGKICK` FMAC startup latency & `P1Q`/`GIF_CNT[20..=29]` timing (`G-035`), `PACKED` edge descriptors.
- **VIF (`untested` / `inferred`)**: `STAT.FQC` 4-QWC pre-decode staging buffer inference, `MPG` (`0x4A`, unit-tested + 3D pipeline tested; `0x46` unresolved), `VIF1_NUM` 9-bit / `CLIP`+`FCSET` rules.
- **CPU/FPU/VU (`inferred` / Deferred)**: `BC1F`/`BC1T` chained delay slots; `ps2float` Booth-1 / `MADD` overflow / `(q25+1)>>1` rounding; `MAC`/`Status` flag pipelines deferred; `EFU` `vu_mul_rtz`, `x^2` stepping, RTZ `pi/4` (`0x3F49_0FDA`), and un-fitted `1..5` ULP / `2^-31` gaps.

## Known Timing Debt (Phase 4)
- Synchronous `finish_vu0_micro` on `MSCAL`/EE `COP2` stalls instead of cycle-interleaved EE/VU execution.
- Instantaneous stall-cycle drain inside `step_micro_liw` without proportional EE clock advance/stall.
- `VU1` cycle-accurate parallel timing and cycle-accurate stall backpressure deferred to Phase 4.

## Phase 2b Status: COMPLETE (`tag: phase2b-done`)
- **Safety & Lint Audit**: `0` `unsafe` blocks workspace-wide (`#![forbid(unsafe_code)]` in `ps2-gs` and `ps2-gs-runner`), `0` clippy warnings (`-D warnings`), `186 / 186` unit & integration tests passing (`18` `ps2-autotest`, `11` `ps2-common`, `99` `ps2-core`, `45` `ps2-gs`, `13` `ps2-gs-runner`).
- **Gates (`cargo run --release -p ps2-autotest -- --gate`)**:
  - **Hardware Gate**: `51 / 52 PASSED`, `1 DEFERRED` (`vu/lower/efu.elf`), `0 FAILED`.
  - **GS Render Gate**: `22 / 22 PASSED`, `0 FAILED`.
  - **PCSX2-Observed Gate (`v2.8.2` Software, not hardware)**: `10 / 15 PASSED`, `5 KNOWN-DIFF` (`G-022`, `G-028`, `G-030`, `G-032`), `0 FAILED`.
  - **GS ELF Self-Check Gate (`EE -> GIF -> GS`)**: `22 / 22 PASSED`, `0 FAILED`.
- **Completed Subsystems**:
  - **`ps2-gs` Reference Software GS**: 4 MB swizzled eDRAM across all 13 pixel formats, `Host<->Local`/`Local->Local` transfers, all 7 primitive types, nearest/bilinear/mipmapped/trilinear texturing & `CSM1`/`CSM2` CLUTs, full Step 3b per-fragment pipeline (`SCANMSK`, `FGE`, `ATE`/`AFAIL`, `DATE`, `ZTE`, `ABE`/`PABE`, `DTHE`/`DIMX`, `COLCLAMP`, `FBA`, `FBMSK`), `AA1` line Z-suppress (`G-034`), and clean-room PCRTC scanout readout (`PMODE`/`SMODE2`/`DISPFB`/`DISPLAY`/`BGCOLOR`, `G-036`).
  - **End-to-End 3D Pipeline (`ps2-core`)**: `EE -> DMAC D1 -> VIF1 (MPG + BASE/OFST + STCYCL + UNPACK + MSCAL + FLUSH) -> VU1 (XTOP/XITOP/XGKICK + second-kick stall) -> GIF PATH1 -> ps2-gs -> DMAC D1 (VIF1 DIR=0, FDR=1, GS_BUSDIR=1) -> EE RDRAM`.
  - **`ps2-gs-runner`**: `.gsp` PNG dumper, standalone R5900 ELF32 emitter (`--emit-elf`), PCSX2 PNG diff tool (`--compare-png`), and clean-room Blueprint §7 binary `.gs` / `.gs.zst` replay (`--replay-gs`, `--frame-range`, `zstd` scoped strictly to `ps2-gs-runner`, `G-037`).

## Phase 3a Status: IN PROGRESS (`Step 1 COMPLETE — ps2-cdvd & Multi-BIOS ROMVER/NVM`)
- **Safety & Tests**: `0` `unsafe` blocks workspace-wide (`#![forbid(unsafe_code)]` in `ps2-cdvd`, `ps2-gs`, `ps2-gs-runner`), `0` new external crates, `0` clippy warnings (`-D warnings`), `200 / 200` unit & integration tests passing (`18` `ps2-autotest`, `13` `ps2-cdvd`, `11` `ps2-common`, `100` `ps2-core`, `45` `ps2-gs`, `13` `ps2-gs-runner`).
- **Completed (`Step 1`)**:
  - **`crates/ps2-cdvd`**: `ROMDIR`/`ROMVER` parser, case-insensitive companion file loader (`.mec`/`.nvm`/`.rom1`/`.rom2`/`.erom`), clean-room 1024-byte NVM & Mechacon synthesizer, injectable deterministic RTC (`RtcClock`), CDVD controller (`0x1F40_2004..=0x1F40_203A`) N-command/S-command state machines (`0x40..=0x43` 15-byte + 8-bit sum checksum config blocks), `DiscImage` trait, `IsoImage` (2048 B + DVD-9 dual-layer detection), `BinCueImage` (2352 B Mode 2 XA / Mode 1 + `.cue` parser), bounded 64-sector cache, and ISO9660 + `SYSTEM.CNF` / serial (`SLUS-xxxxx`) / IEEE CRC32 parser.
  - **`crates/ps2-core`**: Wired `CdvdController` into IOP MMIO (`0x1F40_2000..=0x1F40_203F`), `HardwareEventKind::CdvdNcmdComplete` -> `IopIrqFlags::CDVD` (`IRQ2`), and read-only `0x1E00_0000..=0x1E7F_FFFF` (`rom1:`/`erom:`/`rom2:`, returning `0xFF` open-bus when companions are absent).
  - **Multi-BIOS LLE Boot Milestones (`--boot-bios`, both with companions and `--no-companions` synthesis)**:
    - `ProtoKernel` (`0100JC20000117`, NTSC-J): unblocked `EECONF` (`0x1F40_2005`, old `2,180,464` EE cycles) and advanced **6.5x** to `14,286,824` EE / `1,785,853` IOP cycles; next blocker `IOP PC = 0x0000_819C` writing `0x1F80_14A4` (IOP Timer 5 Mode).
    - `FatDsp` (`0160AC20020207`, NTSC-U) & `SlimDragon` (`0200EC20040614` PAL / `0200AC20040614` NTSC-U): parsed `ROMVER`/companions cleanly; next blocker `EE PC = 0x9FC4_2B2C` reading `0x1F80_3204` (`70,064`–`70,068` EE cycles).
- **Deferred to Subsequent Phase 3a Steps**:
  - IOP Hardware Timers `0..5` (`0x1F80_1100..=0x1F80_112C`, `0x1F80_1480..=0x1F80_14AC`), EE/IOP `0x1F80_3204` probe, IOP DMA Ch3 (`CDVD`) / SIF0-1 LLE DMA, SIO2 (`PADMAN`/`MCMAN`), `ps2-spu2`, and `.cso`/`.chd` compressed `DiscImage` codecs (`flate2`, `lz4_flex`, `chd`).

# GS Guesses & Search-Only Behaviors (`docs/GS_GUESSES.md`)

Every GS behavior that is `GUESS`, `SEARCH-ONLY`, or only partially specified in primary sources is registered below with an ID, current implementation, dependent tests, and how it will be confirmed (e.g., Step 4 PCSX2 screenshot comparison or hardware tests). Updated in each Phase 2b step.

| ID | Status | Step | Area / Register | What the code currently does | Dependent tests | How to confirm |
|---|---|---|---|---|---|---|
| `G-001` | `GUESS` | Step 1 | `GsVram::pixel_location` zero / sub-page buffer width (`BW=0`, or `BW=1` for `PSMT8`/`PSMT4` with 128-px pages) | Clamps `bw_pixels = bw.max(1) * 64` and `pages_per_row = (bw_pixels / page_w).max(1)` in `crates/ps2-gs/src/vram.rs` so multi-page `Y` coordinates never collapse onto page row `0`. | `ps2_gs::vram::tests::vram_wraps_at_4mb_boundary_and_sub_page_block_offsets` | Step 4 PCSX2 screenshot / homebrew test uploading textures with `DBW=0` or `PSMT8` `DBW=1`. |
| `G-002` | `RESOLVED (Option A)` / `FETCHED` | Step 1 -> Step 4 | `GS -> EE` Local-to-Host VRAM DMA readback (`DMAC D1` `VIF1` `DIR == 0`, not `DMAC D2` `GIF`) | Primary sources (`local/ps2tek/index.html` `#dmacio:1555`, `Play! Source/ee/Vif1.cpp:70-96` & `GIF.cpp:471`, `ps2sdk ee/libgs/src/dma.c`, all `FETCHED`) confirm `DMAC D2` (`GIF`) is unidirectional (`EE -> GS` only; `CHCR.DIR` is only effective for `VIF1` and `SIF2`). Real hardware `GS -> EE` VRAM readback travels `GS -> GIF (GS_BUSDIR=1) -> VIF1 (VIF1_STAT.FDR=1) -> DMAC D1 (D1_CHCR.DIR=0, MOD=0) -> EE RDRAM/SPR` at `1 QWC / BUSCLK` (`2` EE cycles), raising `D_STAT.CIS1`. Wired in `crates/ps2-core/src/bus/{dmac.rs,mod.rs}`; `D2 DIR == 0` stays explicitly rejected via `unimplemented_transfer`. | `bus::dmac::tests::dmac_vif1_d1_dir0_gs_local_to_host_readback_rdram_and_scratchpad`, `bus::dmac::tests::dmac_gif_d2_backpressure_source_chain_and_unimplemented_dir0`, `bus::tests::bus_d1_vif1_vram_readback_wakes_on_fdr_and_busdir_toggle`, `bus::tests::bus_end_to_end_3d_pipeline_d1_vif1_vu1_xgkick_gs_raster_d1_readback` | Cross-check `D1` `FDR=1` + `GS_BUSDIR=1` readback timing and `VIF1_FIFO` `LQ` readback against PS2 homebrew / real hardware. |
| `G-003` | `GUESS` | Step 1 | `Local -> Host` (`TRXDIR=1`) final partial word / `PSMCT24` tail padding | Pads trailing unused bits/bytes in the final `u64` / `Reg128` of `read_local_to_host_u64` / `read_local_to_host_qwc` with zeros when total pixel bits are not a multiple of 64/128. | `ps2_gs::transfer::tests::host_local_host_roundtrip_across_all_13_pixel_formats`, `ps2_gs::transfer::tests::read_local_to_host_qwc_handles_unaligned_24bpp_transfer` | Hardware / PCSX2 VRAM readback of odd `3x1` `PSMCT24` and `5x3` `PSMT4` regions. |
| `G-004` | `GUESS` | Step 1 | `TransferState` register latching at `TRXDIR` & `TRXDIR=3` reset | Writing `TRXDIR` (`0..=2`) snapshots `(BITBLTBUF, TRXPOS, TRXREG)` into `TransferState`; writing `TRXDIR=3` returns `TransferMode` to `Idle`; `TRXDIR=2` with unequal `spsm.bpp() != dpsm.bpp()` logs `tracing::warn!` and is a no-op. | `ps2_gs::transfer::tests::local_to_local_bpp_mismatch_is_ignored_without_corrupting_vram` | Homebrew GS transfer stress test modifying `BITBLTBUF` or `TRXDIR=3` mid-`HWREG` burst. |
| `G-005` | `GUESS` | Step 1 | Raw register inspection side effects (`FOG` vs `XYZF2`, `TEX2` -> `TEX0`) | Writing `XYZF2`/`XYZF3` updates active `GsRegs.fog` for rendering (`ps2tek`) without overwriting `GsRegs.raw[FOG]` so debug/packet tests reading `internal_reg(FOG)` observe explicit `FOG` writes. Writing `TEX2_1/2` updates masked `TEX2_TO_TEX0_MASK` bits in `ctx.tex0` and `raw[TEX0_1/2]`. | `ps2_core::gif::tests::gif_pre_prim_and_packed_all_descriptors` | Step 2/3 rendering tests checking textured sprites after `TEX2` writes and fogged primitives after `XYZF2`. |
| `G-006` | `SEARCH-ONLY` | Phase 2a / Step 1 | `GS_CSR` bits beyond `SIGNAL`/`FINISH`, `GS_IMR` reset, `GS_BUSDIR`, PCRTC timing latches | `GS_CSR` hardcodes `REV=0x1B`, `ID=0x55`, `FIFO=Empty (1<<14)`; `GS_IMR` resets `0x7F00`; write-only PCRTC timing/ext registers (`SMODE1`, `SRFSH`, `SYNCH1/2`, `SYNCV`, `EXT*`) latch `u64` values in `regs.priv_display` without driving CRT scanout timing yet. | `gs/signal.elf`, `gs/label.elf`, `gs_render/03_local_to_local_dir` | Step 4 display/CRTC output tests & `ps2autotests`/PCSX2 comparison. |
| `G-007` | `GUESS` | Step 1 | VRAM page/block/column swizzle LUTs (`LUT_CT32`, `LUT_Z32`, `LUT_CT16`, `LUT_CT16S`, `LUT_Z16`, `LUT_Z16S`, `LUT_T8`, `LUT_T4`) | Swizzle LUTs transcribed from Play!; consistent with PCSX2 `v2.8.2` for `PSMCT32`, `PSMCT16` (self-consistent FB+TEX in Probes `21`/`22`), `PSMT8`, and `PSMT4HL`/`HH`; `PSMCT16S`, `PSMZ*` (except `PSMZ32`), and `PSMT4` untested (verified locally by round-trip only; PCSX2 is not hardware). | `ps2_gs::vram::tests::page_swizzle_is_100_percent_bijective_for_all_base_formats`, `ps2_gs::transfer::tests::host_local_host_roundtrip_across_all_13_pixel_formats`, `gs_render/02_swizzle_t8_t4_24`, `gs_render/10..12`, `gs_probes/21..22` | Confirm `PSMCT16S`, `PSMZ24`/`16`/`16S`, `PSMT4`, and cross-format `PSMCT16` swizzle against PCSX2 and real PS2 hardware in Step 4. |
| `G-008` | `GUESS` | Step 1 | `PSMT4HL` (`0x24`) vs `PSMT4HH` (`0x2C`) bit placement | PSMT4HL/PSMT4HH bit placement (`PSMT4HL = bits 24..=27`, `PSMT4HH = bits 28..=31`): consistent with PCSX2 v2.8.2 on scene 3a_psmt4hl_hh; differs from the ps2sdk gs_psm.h comment (remains `GUESS` until confirmed on real PS2 hardware). | `ps2_gs::vram::tests::psm24_and_high_upper_byte_formats_preserve_other_bitfields`, `ps2_gs::transfer::tests::host_local_host_roundtrip_across_all_13_pixel_formats`, `gs_render/12_tex_psmt4hl_hh` | Confirm on real PS2 hardware in Step 4. |
| `G-009` | `GUESS` | Step 2 | Point sub-pixel snapping & tie-breaking (`Point`) | `coverage::snap_coord_to_pixel` snaps to nearest integer pixel `(coord_fp - center_off + 8).div_euclid(16)` (half-way `+0.5` rounds up; Themaister notes *"Unsure which rounding is used though"*). **adopted: matches PCSX2 v2.8.2 on scene 10; hardware unconfirmed** (`IntegerCenterHalfOpenLine` active in `ACTIVE_COVERAGE`: `7/7` points incl. `.5` half-up `P2, P5`; `HalfPixelCenterHalfOpenLine` fails `4` points). | `ps2_gs::coverage::tests::switching_convention_changes_line_end_and_subpixel_center_rules`, `gs_render/09_fbmsk_psm16_24_adc`, `gs_probes/10_subpixel_probe` | Confirm against real PS2 hardware in Step 4; keep `ACTIVE_COVERAGE` switchable. |
| `G-010` | `GUESS` | Step 2 | `Sprite` rectangle normalization & edge rule | Normalizes unordered corner pairs `(min_x..max_x, min_y..max_y)` and fills half-open `[min_x, max_x) x [min_y, max_y)` at `pixel_sample_fp` (`cx >= min_x_fp && cx < max_x_fp`). Observed matching PCSX2 `v2.8.2` Software `3/3` sprites (`S0`, reversed-corner `S1`, subpixel `S2`) on `10_subpixel_probe`; remains `GUESS` until hardware verification. | `ps2_gs::raster::tests::sprite_covers_half_open_rect_and_uses_last_vertex`, `gs_render/04_sprite_flat` | Confirm reversed-corner `Sprite` (`S1`) and subpixel bounds (`S2`) against real PS2 hardware in Step 4. |
| `G-011` | `GUESS` | Step 2 | Bresenham line endpoint inclusion & tie-break direction | **adopted: matches PCSX2 v2.8.2 on scene 10; hardware unconfirmed** — `ACTIVE_COVERAGE` is now `CoverageConvention::IntegerCenterHalfOpenLine` (omits the final endpoint `(ix1, iy1)` of each drawn `Line`/`LineStrip` segment while matching `L3` half-step tie-breaks; matches `6/6` lines on `10_subpixel_probe`, whereas `08`'s closed-loop `LineStrip` guide border is unchanged). | `ps2_gs::coverage::tests::switching_convention_changes_line_end_and_subpixel_center_rules`, `ps2_gs::raster::tests::strip_fan_line_point_and_adc_xyz3_rules`, `gs_render/08_scissor_clip`, `gs_probes/10_subpixel_probe` | Confirm half-open line endpoints and open `LineStrip` joints on real PS2 hardware in Step 4. |
| `G-012` | `GUESS` | Step 2 | Triangle/line color & Z fixed-point barycentric rounding | Keeps exact integer rational floor (`(w0*a0 + w1*a1 + w2*a2) / area2`); `Z` always interpolates linearly even when `PRIM.IIP == 0` (`13_gouraud_z_probe` matches PCSX2 `v2.8.2` `76800/76800`). Documented `+-1` LSB Gouraud RGB difference vs PCSX2 `v2.8.2` (`06`: `0`, `08`: `3049`, `11`: `2453`, `12`: `4518`) obeying the directional lag sign rule (`dC/dx < 0 => +1`, `dC/dx > 0 => -1`); closed after 1 analysis round (no tested model yielded `0` across all 4 scenes). | `ps2_gs::raster::tests::gouraud_triangle_and_line_interpolate_rgb_and_z`, `gs_render/06_triangle_gouraud`, `gs_render/07_ztest_overlap` | Verify Gouraud RGB rounding/stepping precision on real PS2 hardware in Step 4 (`±1` LSB accepted vs PCSX2); test Step 3 `UV`/`STQ` interpolation on wide textured triangles. |
| `G-013` | `GUESS` | Step 2 | `TEST.ZTE == 0` behavior (`ps2tek`: *"0 is prohibited?"*) | When `TEST.ZTE == 0`, skips both depth comparison (all covered pixels pass) and Z-buffer writes even if `ZBUF.ZMSK == 0`, matching `Play!` `glDisable(GL_DEPTH_TEST)`. | `ps2_gs::raster::tests::ztest_all_four_modes_and_zmsk` | Step 4 PS2 hardware/PCSX2 test drawing with `TEST.ZTE = 0`. |
| `G-014` | `GUESS` | Step 2 | `ZBUF` bit-width truncation & 16-bit 5-to-8 conversion *(Step 3a/3b/3c deferred list closed)* | Masks both interpolated test `Z` and stored buffer `Z` by `z_format_mask` (`0xFFFF_FFFF` `PSMZ32`, `0x00FF_FFFF` `PSMZ24`, `0xFFFF` `PSMZ16/16S`); 16-bit framebuffers/texels convert 5-bit channels via `<< 3` / `>> 3` (confirmed consistent with PCSX2 `v2.8.2` Software on `PSMCT16` in Probes `21`/`22`, zero-fill `<< 3`, not top-bit replication). All Step 3 stages are wired (remaining `AA1`/`FIX` gaps in `G-034`). Tested in PCSX2 `v2.8.2`: `PSMZ32` (`07`/`08`/`13`/`21`/`22`), `TME` (`10..12`, `14..19`, `23`/`24`), `PSMCT16` 5-to-8 (`21`/`22`), Step 3b (`20..22`), and Step 3c bilinear (`23`) + mipmapping `[✓]` (`24`). Untested in PCSX2: `PSMZ24`/`PSMZ16`/`PSMZ16S` truncation, `MTBA`, `AA1`, and real PS2 hardware. | `ps2_gs::raster::tests::scissor_xyoffset_fbmsk_and_psm_16_24`, `ps2_gs::raster::tests::prmode_context2_gouraud_line_and_psmz16_truncation`, `gs_render/09_fbmsk_psm16_24_adc`, `gs_render/17..22`, `gs_probes/20..24` | Step 4 PCSX2/hardware checks on `PSMZ24`/`PSMZ16`, `MTBA` (`G-033`), and `AA1` (`G-034`). |
| `G-015` | `GUESS` | Step 2 | Initial `RasterizerState.prim_type` at GS reset | Initializes `prim_type = PrimitiveType::Point` (`queue_len = 0`) at GS reset rather than discarding vertex kicks issued before the first `PRIM` write. | `crates/ps2-gs/src/raster.rs` (`RasterizerState::new`) | Confirm whether real GS defaults `PRIM` to `0` (`Point`) or ignores kicks until `PRIM` is written. |
| `G-016` | `GUESS` / `SEARCH-ONLY` | Step 2.5 | PCRTC `320x240` non-interlaced display registers (`PMODE`, `SMODE1`, `SMODE2`, `DISPFB1`, `DISPLAY1`, `BGCOLOR`) & alpha independence | See detailed field-by-field breakdown and alpha merge analysis below (`PMODE = 0x0000_0000_0000_FFA5`, `SMODE1 = 0x0000_0007_4080_4504`, `SMODE2 = 0`, `DISPFB1 = 0x0000_0000_0000_0A00` for `FBP=0, FBW=5`, `DISPLAY1 = 0x000E_F9FF_0381_927C` for `320x240`, `BGCOLOR = 0`). Observed matching PCSX2 `v2.8.2` Software `100.00%` unscaled `320x240` undimmed on `04`, `05`, `06`; `PMODE.ALP=0xFF` (`255/256` vs `255/255`) and hardware CRT sync timing remain `GUESS`. | `crates/ps2-gs-runner/src/elf_emit.rs` (`default_display_regs`, tests), `docs/PCSX2_COMPARE.md` | Model Step 4 CRTC display readout and test exact `ALP=0xFF` behavior and `SMODE1`/`DISPLAY1` timings on real PS2 hardware. |
| `G-017` | `GUESS` | Step 3a | Textured `Point` (`PRIM=0, TME=1`) coordinate source | `ps2tek` does not specify textured `Point`; `Play!` (`GSH_OpenGL.cpp`, `FETCHED`) forces `(s,t,q)=(0,0,1)` on `Point` even when `UV`/`ST` are written. Chose to sample vertex `v0`'s latched `UV` (`FST=1`) or `ST/Q` (`FST=0`) so explicit `UV`/`ST` on `Point` is respected. Tested in PCSX2: none (`3a_*` scenes use `Sprite` `PRIM=0x0116` only). Untested in PCSX2: textured `Point` with `UV != 0` and `ST/Q != 0`. | `crates/ps2-gs/src/texture.rs` / `crates/ps2-gs/src/raster.rs` (Step 3a point tests) | Compare textured `Point` (`UV != 0`) against PCSX2 `v2.8.2` / real PS2 hardware in Step 4. |
| `G-018` | `GUESS` | Step 3a | `ST/Q` on `Line`/`Sprite` and `Q == 0` handling | `ps2tek` defines `U=(S/Q)*TW`, `V=(T/Q)*TH` for `Triangle`; does not specify `Q == 0` or `Sprite`/`Line` `Q` interpolation. Following `Play!` (`FETCHED`), `Q == 0` (or non-finite) falls back to `Q = 1.0`. On `Sprite`, each corner normalizes `u = (S/Q)*TW`, `v = (T/Q)*TH` with its own `Q` (avoiding `Play!`'s swapped `q1/q2`) and interpolates linearly in screen space (preserved under reversed corners); on `Line`, interpolates `S, T, Q` linearly along major axis and divides per pixel (`S/Q`, equivalent to per-vertex when `Q0 == Q1`). Tested in PCSX2: wide perspective `ST/Q` `Triangle` (`Q = 1.0..3.0`, `W = 281`) in blind pre-registered probe `15_tex_tri_stq_perspective` (`76800/76800` exact, `6/6` frozen predictions matched). Untested in PCSX2: `Q == 0` fallback, `ST/Q` exact-integer ties, non-constant `T`/`V` `ST/Q` gradients, textured `Line`/`Point`, `Sprite` with differing corner `Q` or reversed corners, and real PS2 hardware. | `ps2_gs::raster::tests` (`ST/Q` sprite/line/triangle tests), `gs_render/15_tex_stq_perspective`, `gs_probes/15_tex_tri_stq_perspective` | Test `Q == 0`, differing `Sprite` corner `Q`, textured `Line`/`Point`, and 2D `ST/Q` against PCSX2 / PS2 hardware in Step 4. |
| `G-019` | `GUESS` | Step 3a | Sub-texel nearest-sampling snap & truncation precision | Nearest texel index evaluates `floor(u)` (`u_fp.div_euclid(16)` for linear `UV`, `(u_tex).floor() as i32` for `ST/Q`) directly from exact screen-space barycentric (`Triangle`) / linear (`Sprite`/`Line`) coordinates, rather than fixed-point incremental stepping or `+0.5` center rounding. Tested in PCSX2: `3a_*` sprites (`76800/76800`, predictions not frozen in a standalone commit); blind pre-registered triangles `14` (`76800/76800`, `dU/dx=13/281`), `15` (`76800/76800`, `ST/Q`), `17` (`76800/76800`, negative `dU/dx=-3/67`), `19` (`76800/76800`, dyadic `1` texel/px), `16` (`76791/76800`, `9` `dx>0` integer ties — see `G-022`), and `18` (`76782/76800`, `18` `dx>0` integer ties while `4/4` `dx=0` row starts and `(130,31)` `v=1+1/1425` matched, tightening `A2` UV precision bound to `n >= 18` bits/texel). Untested in PCSX2: `V` gradients beyond Probe `18` (negative `dV/dx`, negative `dU/dy`/`dV/dy`), slanted left-edge triangles (`min_x` varying per row), textured `Line`/`Point`, non-dyadic `Sprite` ratios, `Q == 0`, and real PS2 hardware. | `ps2_gs::texture` nearest coordinate tests, `gs_render/10..12`, `gs_probes/14..19` | Decide on `A2_row_floor_trunc_Qn` adoption vs exact floor; test slanted left edges, textured `Line`/`Point`, `Q == 0`, and real PS2 hardware in Step 4. |
| `G-020` | `GUESS` | Step 3a | `TEX0.TFX` `Highlight`/`Highlight2` intermediate clamp & `COLCLAMP` order | Follows `ps2tek` (`#gstextures`, `FETCHED`): `Modulate` = `((Cv*Ct)>>7).min(255)`, `Decal` = `Ct`, `Highlight` / `Highlight2` = `((Cv*Ct)>>7 + Av).min(255)` for RGB (`TCC=1` alpha = `(At+Av).min(255)` for `Highlight`, `At` for `Highlight2`; `TCC=0` alpha = `Av`). Tested in PCSX2: `TFX=0` (`Modulate`, `TCC=1`) with unity `(0x80,0x80,0x80,0x80)` and `(0x40,0xFF,0x80,0x80)` saturating `G` to `255` in `3a_psmct32_modulate` (`76800/76800`, predictions not frozen in a standalone commit), and `TFX=1` (`Decal`, `TCC=1`) in `3a_psmt8_csm1`, `3a_psmt4hl_hh`, and probes `14..16`. Untested in PCSX2: `TFX=2` (`Highlight`), `TFX=3` (`Highlight2`), `TCC=0`, and interaction with `COLCLAMP=0/1`, `FGE`, and `ABE`. | `ps2_gs::texture::tests::tfx_all_modes_with_tcc_0_and_1`, `gs_render/10_tex_psmct32_uv_modulate`, `gs_render/16_tex_tfx_tcc` | Cross-check `Highlight`/`Highlight2`, `TCC=0`, and overflow with `COLCLAMP=0/1` and `FGE`/`ABE` in Step 3b/3c and Step 4. |
| `G-021` | `GUESS` | Step 3a | `CLUT` & `CLAMP` edge cases (`CLD`, `CSA`, `CSM2`, `REGION_CLAMP`/`REGION_REPEAT`) | `CLD` `0..=5` executes on `TEX0_1/2`/`TEX2_1/2` writes (`6..=7` no-op); `TEXFLUSH` acts as no-op because texels read live VRAM (`CLUT` cache persists on `CLD=0` or `CLD=4/5` match). `CSA` masks `& 0xF` on 32/24-bit `CPSM` and uses `0..=31` on 16-bit `CPSM`; `CSM2` uses `PSMCT16` via `TEXCLUT`; `REGION_CLAMP` clamps `minu > maxu` via `maxu.min(u.max(minu))` (`Play!`) and masks `& (size - 1)`; `REGION_REPEAT` evaluates `((u & minu) | maxu) & (size - 1)`. Tested in PCSX2: `CSM1` `PSMT8` `0x08 <-> 0x10` entry swizzle (`entries 0..=31`) with `CPSM=PSMCT32, CSA=0, CLD=1` in `3a_psmt8_csm1` (`76800/76800`); `CSM1` 4-bit lookup (`PSMT4HL`/`PSMT4HH`) and `TEX2_1` `CLD=0` cache retention in `3a_psmt4hl_hh` (`76800/76800`); `CLAMP` mode `1` (`CLAMP`) in `3a_*` and `14..16` (`UV` within `[0, size]`). Untested in PCSX2: `CSM2`/`TEXCLUT`, `CLD=2..=7`, `CSA != 0`, `CPSM=PSMCT16/16S`, `TEXA`/`AEM`, and `CLAMP` modes `0` (`REPEAT`), `2` (`REGION_CLAMP`), `3` (`REGION_REPEAT`) including negative/overflow `ST`/`UV`. | `ps2_gs::texture::tests`, `gs_render/11..14` | Test `CSM2`/`TEXCLUT`, `CLD=2..=7`, `CSA != 0`, `CPSM=16`, and `CLAMP` modes `0, 2, 3` against PCSX2 / PS2 hardware in Step 4. |
| `G-022` | `GUESS` | Step 3a | UV exact-integer ties on non-dyadic triangles | UV exact-integer ties on non-dyadic triangles: PCSX2 v2.8.2 Software picks `k - 1` independently for `U` and `V` iff the horizontal increment contributes (`px > min_x`) and the horizontal gradient is strictly positive and non-dyadic (`9/9` in Probe `16`, `18/18` `dx > 0` ties in Probe `18`: `9` `U`-only, `5` `V`-only, `4` both); never flips on row starts (`0/4` `dx=0` ties in Probe `18` incl. `(40,80)`), negative `dU/dx` (`0` flips in Probe `17`, `76800/76800`), dyadic `1` texel/px triangles (`0` flips in Probe `19`, `76800/76800`), or `3a` axis-aligned sprites (`10..12`). Reproducing all `9` scenes (`fits 9 scenes; may not generalize`): `A2_row_floor_trunc_Qn` (`n >= 18`) and `A2c_f32_row_trunc_Qn` (`18 <= n <= 24`). `ps2-gs` retains exact rational floor (`KNOWN-DIFF` in `--gate` for `16` and `18`) pending adoption decision and real hardware confirmation. Untested: slanted left edges (`min_x` varying per row), negative `dV/dx`, `ST/Q` exact ties, textured `Line`/`Point`, `Q == 0`, hardware. | `gs_probes/16_tex_tri_narrow`, `gs_probes/17_tex_tri_neg_dudx`, `gs_probes/18_tex_tri_non_dyadic_uv`, `gs_probes/19_tex_tri_dyadic` | Confirm on slanted left edges & real PS2 hardware in Step 4; evaluate adoption of switchable `A2_row_floor_trunc_Qn`. |
| `G-023` | `GUESS` | Step 3b | Fog (`PRIM.FGE`) flat (`IIP == 0`) interpolation & `>> 8` integer rounding | **Adopted: matches PCSX2 `v2.8.2` on Probe `22` (`8,256/8,256` fog px exact; hardware unconfirmed).** Always linearly interpolates vertex fog `F` across `Line`/`Triangle` in `Q8` (`8.8`) fixed-point regardless of `PRIM.IIP` (`Sprite` uses `v1.fog`, `Point` uses `v0.fog`), and blends RGB via `((fog_q8 * C + (0x1_0000 - fog_q8) * FOGCOL) >> 16)` (reducing to `((F * C + (256 - F) * FOGCOL) >> 8)` for integer `F`, superseding `ps2tek`'s two-shift `(255 - F)` formula). Matches `4/4` Probe `22` sprites (`F=0x00/0x40/0x80/0xFF`) and `4,160/4,160` flat `IIP=0` triangle pixels (`dx=7, F=227.75 -> #F9BF3F`). | `ps2_gs::fragment::tests::fog_blends_rgb_using_combined_256_minus_f_and_q8_precision`, `ps2_gs::raster::tests::fog_interpolates_on_triangles_and_lines_regardless_of_iip_and_uses_v1_on_sprite`, `gs_render/19_fog_dither_scanmsk`, `gs_render/20_tex_blend_fog_combo`, `gs_probes/22_probe_fog_dither` | Confirm `(256 - F) >> 8` and sub-integer `F` interpolation precision on real PS2 hardware in Step 4. |
| `G-024` | `GUESS` | Step 3b | `TEST.AFAIL = RGB_ONLY` on `PSMCT16`/`16S` & `FBA` interaction | **Adopted: matches Sony GS User's Manual §3.7.3 (`SEARCH-ONLY`) + PCSX2 `v2.8.2` on Probe `21` (`76800/76800` exact; hardware unconfirmed).** On `ATE` failure with `AFAIL=RGB_ONLY`, `PSMCT32` preserves destination alpha even when `FBA=1`, while 16-bit targets (`PSMCT16`/`PSMCT16S`) behave as `FB_ONLY` (writing alpha bit 15 from `apply_fba(src_a, fba)` while leaving Z untouched; differs from `Play!`). `ATE`/`DATE`/`ZTE` monotonic composition on `PSMCT32` matched PCSX2 `100%`. | `ps2_gs::fragment::tests::alpha_test_covers_all_eight_atst_modes_and_four_afail_modes`, `ps2_gs::raster::tests::alpha_test_afail_modes_interact_with_ztest_date_and_fba`, `gs_render/18_alpha_test_date_fba`, `gs_probes/21_probe_ate_date_fba` | Confirm `PSMCT16`/`16S` `AFAIL=RGB_ONLY -> FB_ONLY` on real PS2 hardware in Step 4. |
| `G-025` | `GUESS` | Step 3b | `TEST.DATE` and `ALPHA` `C = Ad` on `PSMCT24`/`PSMZ24` | **Adopted: matches PCSX2 `v2.8.2` on Probe `21` (`76800/76800` exact; hardware unconfirmed).** On `PSMCT24`/`PSMZ24`, `DATE` reads bit 31 of the shared 32-bit eDRAM word (`PSMCT32`/`PSMZ32` layout, contradicting `ps2tek`'s unconditional pass), and `ALPHA C=Ad` resolves to constant `0x80` (unity in `>> 7`, differing from `Play!`'s `0` and from the shared upper byte `0xC0`), while writes preserve eDRAM bits `24..=31`. | `ps2_gs::fragment::tests::dest_alpha_test_handles_32bit_16bit_and_24bit_targets`, `ps2_gs::raster::tests::alpha_test_afail_modes_interact_with_ztest_date_and_fba`, `gs_probes/21_probe_ate_date_fba` | Confirm shared-bit-31 `DATE` and `Ad=0x80` on `PSMCT24` on real PS2 hardware in Step 4. |
| `G-026` | `GUESS` | Step 3b | `ALPHA` `PSMCT16` `Ad` unpacking (`0x80` vs `0xFF`), `PABE` + `ABE=0`, reserved `3`, negative `>> 7` rounding | **Consistent with PCSX2 `v2.8.2` Software across ALL 4 sub-behaviors** (Probes `20` `76800/76800` exact & `21` Section 3 BR): `PSMCT16` bit 15 unpacks to `0x80` (`a1 << 7`, `#604020`, not `0xFF`), `PABE=1` gates blending on `(As & 0x80) != 0` only when `PRIM.ABE=1` (`ABE=0` stays unblended `#2878C8`), reserved selector `3` resolves to `0` (`#000000`), and `((A - B) * C) >> 7` uses signed arithmetic right shift (floor toward `-∞`, `#C7633A` & `#FFFFFE`). Remains `GUESS` until confirmed on real PS2 hardware. | `ps2_gs::fragment::tests::alpha_blend_handles_abcd_overflow_underflow_pabe_and_colclamp`, `ps2_gs::raster::tests::alpha_blending_colclamp_pabe_and_16bit_dst_alpha_ad`, `gs_render/17_alpha_blend_colclamp`, `gs_probes/20_probe_abe_colclamp`, `gs_probes/21_probe_ate_date_fba` | Confirm on real PS2 hardware in Step 4. |
| `G-027` | `GUESS` | Step 3b | `COLCLAMP=1` extreme `>511`/`<-256` 9-bit overflow & `FBA` on 16-bit | **Consistent with PCSX2 `v2.8.2` Software** on Probe `20` (`76800/76800` exact: `R=610 > 511` clamps cleanly to `255` `#FFFFEB` under `COLCLAMP=1` without prior 9/10-bit wrap, wraps to `98` `#62D6EB` under `COLCLAMP=0`) and Probe `21` (`FBA=1` sets bit 7 on `PSMCT32` and bit 15 on `PSMCT16` `#F8E000`, and does not override `PSMCT32` `AFAIL=RGB_ONLY`). Extreme underflow `<-256` with `COLCLAMP=1` and real PS2 hardware remain untested. | `ps2_gs::fragment::tests::alpha_blend_handles_abcd_overflow_underflow_pabe_and_colclamp`, `ps2_gs::fragment::tests::fba_forces_alpha_msb`, `gs_render/17..18`, `gs_probes/20..21` | Test extreme underflow `<-256` and confirm on real PS2 hardware in Step 4. |
| `G-028` | `GUESS` | Step 3b | `DTHE`/`DIMX` 16-bit gating & `DTHE` vs `COLCLAMP` stage order | Applies signed 3-bit `DIMX[y&3][x&3]` (`-4..=+3`) only to 16-bit frame formats before `COLCLAMP`. **On Probe `22` vs PCSX2 `v2.8.2` Software**: `PSMCT32` ignoring `DTHE=1` **matched `100%`** (`#656565`), **but on `PSMCT16` flat untextured `PRIM=6` sprites (`640` px `KNOWN-DIFF`) PCSX2 produced zero dithering** (`Sub-box A` uniform `#606060`, `Sub-box C` `COLCLAMP=0` uniform `#000000`). Cause (`DTHE` gated on shaded/Gouraud `IIP=1`/blended primitives vs unimplemented/disabled on flat `Sprite` in PCSX2 SW) is untested until a Gouraud `PSMCT16` dither probe is captured. | `ps2_gs::fragment::tests::dither_dimx_applies_signed_4x4_offsets_on_16bit_targets_and_obeys_colclamp`, `ps2_gs::raster::tests::dither_dimx_on_psmct16_vs_psmct32_and_scanmsk_skips_fb_and_zb`, `gs_render/19_fog_dither_scanmsk`, `gs_probes/22_probe_fog_dither` | Test `DTHE=1` on `PSMCT16` with Gouraud (`IIP=1`), `TME=1`, and `ABE=1` primitives vs PCSX2 / real PS2 hardware in Step 4. |
| `G-029` | `GUESS` | Step 3b | `SCANMSK = 1` reserved encoding | **Consistent with PCSX2 `v2.8.2` Software on Probe `22` Section 4 (`100%` exact)**: `SCANMSK=1` draws both even and odd `Y` (`#DCB428`), `2` skips even `Y` and inhibits Z-buffer writes (`(280,72) #3C8CF0`), and `3` skips odd `Y`. Remains `GUESS` until confirmed on real PS2 hardware. | `ps2_gs::fragment::tests::scanmsk_filters_even_and_odd_scanlines`, `ps2_gs::raster::tests::dither_dimx_on_psmct16_vs_psmct32_and_scanmsk_skips_fb_and_zb`, `gs_render/19_fog_dither_scanmsk`, `gs_probes/22_probe_fog_dither` | Confirm on real PS2 hardware in Step 4. |
| `G-030` | `GUESS` | Step 3c | Bilinear 4-bit weight rounding (`>> 8` floor) & `ST/Q` `12.4` quantization | Shifts level-space `.4` coordinates by `-8` (`-0.5` texel; `ST/Q` quantized via `floor(u_tex * 16.0)`), clamps taps independently, resolves CLUT RGBA per tap first, and blends via combined `>> 8` floor. **On Probe `23` vs PCSX2 `v2.8.2` Software (`Bilinear (PS2)`)**: `-0.5` center shift, `CLAMP`/`REPEAT`, post-CLUT `PSMT8` blending, and `ST/Q` `12.4` floor quantization (`P5` `dx=1` `#FF0BF7`) all **matched `100%`** (`gt1=0, max_delta=(1,1,1)`), while **`9,639` `±1` LSB pixels (`KNOWN-DIFF`) match horizontal-first separable 4-bit `>> 4` floor (`h0=(u0*c00+u1*c10)>>4, h1=(u0*c01+u1*c11)>>4, out=(v0*h0+v1*h1)>>4`) to `0 / 76,800` diffs across all 5 panels** (vertical-first gives `7,932` diffs; combined `>> 8` gives `9,639`). | `ps2_gs::texture::tests::bilinear_4bit_weights_and_clamp_boundaries_repeat_clamp_region`, `ps2_gs::texture::tests::bilinear_paletted_psmt8_and_psmt4_fetches_clut_rgba_before_blending`, `gs_render/21_tex_bilinear_clamp`, `gs_probes/23_probe_bilinear_uv` | Evaluate adopting horizontal-first separable `>> 4` floor (`Sep_HV_floor`) and confirm on real PS2 hardware in Step 4. |
| `G-031` | `GUESS` | Step 3c | `TEX1` `MMAG` vs `MMIN` boundary at exact `LOD == 0.0`, `UV` (`FST=1`) `LCM=0`, and `Sprite` `LCM=0` `Q` | **Adopted Option B: matches PCSX2 `v2.8.2` on Probe `24` with `[✓] Mipmapping` enabled (Row 1 `1A`/`1B`/`1C`/`1D` and `4E` all `100%` exact; hardware unconfirmed).** Selects `MMAG` when `LOD <= 0.0` and `MMIN` when `LOD > 0.0` (superseding `ps2tek`'s `LOD < 0.0`); `FST=1` (`UV`) forces `Q = 1.0` ignoring `RGBAQ.Q` (`1D` `#F31311` matched); `Sprite` `FST=0` (`ST/Q`) uses provoking vertex `v1.q` uniformly (`4E` `1024/1024` L1 `#12F412` matched). | `ps2_gs::texture::tests::trilinear_and_all_six_mmin_modes_blend_adjacent_mip_levels`, `gs_render/21_tex_bilinear_clamp`, `gs_render/22_tex_mipmap_lod`, `gs_probes/24_probe_mipmap_lod` | Confirm `LOD <= 0.0 -> MMAG`, `FST=1` `Q=1.0`, and `Sprite` `v1.q` on real PS2 hardware in Step 4. |
| `G-032` | `GUESS` | Step 3c | `*_MIPMAP_NEAREST` level truncation, `*_MIPMAP_LINEAR` 4-bit `lf`, `MXL=7`, and `CLAMP` region on `level > 0` | Retains `floor(lod_clamped)` (`FETCHED` `Play!`) for `*_MIPMAP_NEAREST` (`2`/`4`) and 4-bit `lf = floor(lod_clamped * 16.0) & 0xF` (`>> 4` floor) for `*_MIPMAP_LINEAR` (`3`/`5`); caps `MXL` at `6`, treats reserved `MMIN` `6..=7` as `NEAREST` level `0`, and shifts `CLAMP` region bounds `>> level`. **On recaptured Probe `24` vs PCSX2 `v2.8.2` Software (`[✓] Mipmapping`, `3,616` px `KNOWN-DIFF`)**: `2B`/`2D`/`3A` (`>> 4` floor `#828311`, not `+8>>4`)/`3B`/`3D`/`4A`/`4C` matched `100%`, while PCSX2 differed on `2A`/`2C` (`2048` px: half-up `round` L1/L2 at `K=0.5/1.5`), `3C` (`512` px: `x % 4 in {2, 3}` kept `B = B_L1` `#118312` while `R/G` blended, PCSX2 SW 4-wide SIMD quirk), `4B` (`528` px: `#957011`, 8-bit `lf=106/256` vs 4-bit `lf=6/16` `#9E6711`), and `4D` (`528` px: `#1113F2` `-1` LSB B). Kept as `KNOWN-DIFF` pending real PS2 hardware confirmation (no clean-room primary source corroborates `round` or 8-bit `lf`). | `ps2_gs::texture::tests::mip_lod_fixed_k_and_q_derived_l_k_select_levels_and_mxl_clamp`, `ps2_gs::texture::tests::trilinear_and_all_six_mmin_modes_blend_adjacent_mip_levels`, `gs_render/22_tex_mipmap_lod`, `gs_probes/24_probe_mipmap_lod` | Confirm `floor` vs `round`, `lf` fractional width (`4`-bit vs `8`-bit), and `REGION_CLAMP` on mip `level > 0` on real PS2 hardware in Step 4. |
| `G-033` | `GUESS` | Step 3c | `TEX1.MTBA == 1` auto `MIPTBP1` calculation on `TEX0_1/2` writes | On `TEX0_1/2` write when `TEX1.MTBA == 1`, auto-populates `MIPTBP1` levels 1–3 sequentially after `TBP0` using `PixelFormat::storage_bpp()` and halving `width = max(w>>1, 1)`, `height = max(h>>1, 1)`, `tbw = max(tbw>>1, 1)` (`FETCHED` `Play! GSHandler.cpp:766-787`, except `Play!` line 781 halves `width` for `height` matching the GS manual's `SEARCH-ONLY` square-texture quirk). Does not recompute if `TEX1` is written after `TEX0`. Untested in PCSX2/hardware. | `ps2_gs::texture::tests::mip_lod_fixed_k_and_q_derived_l_k_select_levels_and_mxl_clamp` | Test `MTBA=1` with square & non-square textures, `PSMCT24`/`PSMT8`/`PSMT4`, and `TEX1`-after-`TEX0` order vs PCSX2 / real PS2 hardware in Step 4. |
| `G-034` | `GUESS` | Step 3c | `PRIM.AA1` edge antialiasing & `PRIM.FIX` bit 10 | Implements the documented `SEARCH-ONLY` GS manual invariant that `PRIM.AA1 = 1` on `Line`/`LineStrip` suppresses Z-buffer writes (`Cov < 0x80`) while keeping Z-test active; keeps rasterized pixel footprints and colors unchanged. Neither `ps2tek` nor `Play!` (`FETCHED`) specifies `AA1` edge geometry, `Cov` (`0..=0x80`) computation, coverage-to-alpha blending (`ABE = 0` vs `ABE = 1`), triangle boundary Z-write suppression, or `PRIM.FIX` bit 10 — all deferred pending hardware/PCSX2 probes. | `ps2_gs::raster::tests::bilinear_mipmap_and_aa1_line_z_suppress` | Capture PCSX2 / real PS2 hardware probes for `AA1=1` `Line` and `Triangle` (with `ABE=0/1`, `FIX=0/1`, and Z-buffer readback) in Step 4. |
| `G-035` | `GUESS` | Step 4 | `VU1 XGKICK -> GIF PATH1` launch delay, `GIF_STAT.P1Q`, `GIF_CNT[20..=29]`, & missing-`EOP` cap | Starts live VU1 Data Memory streaming on the next `GifTick` (`2` EE cycles) without modeling the ~2–3 cycle FMAC `XGKICK` startup delay (consistent with Phase 2 VU1 timing debt); sets `GIF_STAT.P1Q` whenever `PATH1` has active or queued `XGKICK` work; reports the current 10-bit `path1_active_addr` (`& 0x3FF`) in `GIF_CNT[20..=29]` when `PSE == 1 && APATH == 1`; aborts malformed kicks lacking `EOP == 1` after `MAX_PATH1_QWC_PER_KICK = 65_536` QWCs (`tracing::warn!`). | `vu::tests::vu1_xtop_xitop_xgkick_and_stall_pause_resume`, `gif::tests::gif_path1_xgkick_streams_vu1_mem_wraps_1024_and_updates_cnt_stat`, `gif::tests::gif_path1_missing_eop_aborts_at_safety_cap`, `bus::tests::bus_vu1_xgkick_e_bit_drain_and_second_kick_stall`, `bus::tests::bus_end_to_end_3d_pipeline_d1_vif1_vu1_xgkick_gs_raster_d1_readback` | Verify exact `XGKICK` delay-slot visibility (`SQ` immediately after `XGKICK`), `GIF_STAT.P1Q` bit timing, and `GIF_CNT[20..=29]` pre/post-fetch address on real PS2 hardware. |
| `G-036` | `GUESS` | Step 5 -> Phase 3a Step 4 | PCRTC circuit merge normalization (`0x80 = 1.0`), single-circuit `SLBG=0`, `PSMCT16`/`24` scanout, & `SMODE2` interlace field/frame stride | `crates/ps2-gs/src/pcrtc.rs` derives `(DW+1)/(MAGH+1) x (DH+1)/(MAGV+1)` (`Play! GSHandler.cpp:1341-1481`, `FETCHED`), merges `RC1` over `BGCOLOR` (`SLBG=1`) or `RC2` (`SLBG=0`, black when `EN2=0`) using `w = min(alpha, 0x80)` (`(RC1*w + Sec*(128-w)) >> 7`, matching `Play! GSH_VulkanPresent.cpp:175` and `G-016` `04..06` exact `0`-delta parity at `ALP=0xFF`), treats `PSMCT24` alpha as `0x80` and `PSMCT16` channels as `<< 3` zero-fill (`G-014`), and halves `y`/`height` per CRT field when `SMODE2.INT == 1` while stepping `ly*2 + field` in `FIELD` mode (`FFMD == 0`, read every other line) and `ly` in `FRAME` mode (`FFMD == 1`, read every line sequentially; verified on retail BIOS `OSDSYS` across all 4 BIOS families). | `ps2_gs::pcrtc::tests::*`, `ps2_gs_runner::gs_dump::tests::pcrtc_readout_matches_direct_extract_rgb_for_render_fixtures_04_to_06` | Verify partial `ALP` (`0x01..=0x7F`), `MMOD=0` with `A=0x80` vs `0xFF`, `PSMCT16` PCRTC DAC expansion (`<< 3` vs bit-replication), and interlaced weave/field offsets on real PS2 hardware. |
| `G-037` | `GUESS` / `CLEAN-ROOM BOUNDARY` | Step 5 | Binary `.gs` / `.gs.zst` header `state_version` / `FreezeData` layout vs external PCSX2 dumps | `crates/ps2-gs-runner/src/gs_dump.rs` implements the clean-room Blueprint §7 binary schema (`BLUEPRINT_GS_STATE_VERSION_V1 = 1`: `u32 crc`, `u32 state_size = 4_195_332`, `u32 state_version`, `[u64; 128]` raw internal regs, `4 MiB` swizzled eDRAM, `8 KB` privileged regs, and opcodes `0x00` Transfer / `0x01` VSync / `0x02` ReadFIFO2 / `0x03` Registers, bounded by `MAX_GS_DUMP_BYTES = 256 MiB`). Because PCSX2 is `GPL-3` (black-box only), external PCSX2 `0xFFFF_FFFF` extended headers and PCSX2 internal `FreezeData` struct layouts across `state_version` revisions cannot be confirmed and are rejected fail-fast (`UnsupportedExtendedHeader` / `UnsupportedStateSchema`). | `ps2_gs_runner::gs_dump::tests::synthetic_gs_and_gs_zst_roundtrip_match_direct_gsp_pngs_bit_exact`, `ps2_gs_runner::gs_dump::tests::gs_dump_handles_multi_frame_range_readfifo2_and_midstream_registers_flip`, `ps2_gs_runner::gs_dump::tests::gs_dump_rejects_extended_magic_bad_version_truncated_and_unknown_opcode` | Extend only if a permissive / public clean-room specification of external `.gs` `FreezeData` revisions is published; never inspect PCSX2 GPL-3 source. |

## `G-016` Field-by-Field Register Breakdown & Alpha Analysis (`320x240` `FBP=0, FBW=5, PSMCT32`)

Every bit offset below was verified from `FETCHED` sources (`ps2sdk` `common/include/gs_privileged.h`, `ee/libgs/include/libgs.h`, `ee/graph/src/graph_mode.c`, `Play! GSHandler.h` / `GSHandler.cpp`, and `paraLLEl-GS` technical write-up); chosen mode constants for skipping BIOS `SetGsCrt` (`SMODE1` PLL/NTSC, `DX/DY`, `PMODE.ALP/SLBG`) are labeled `GUESS` / `SEARCH-ONLY`:

- **`PMODE` (`0x1200_0000`) = `0x0000_0000_0000_FFA5`** (`FETCHED` layout; `ALP=0xFF`, `SLBG=1`, `MMOD=1` chosen to avoid `A=0x80` dimming):
  - `EN1` (bit `0`) = `1` (enable Read Circuit 1)
  - `EN2` (bit `1`) = `0` (disable Read Circuit 2)
  - `CRTMD` (`bits 2..=4`) = `1` (`0b001`, standard CRT output; required non-zero on real GS)
  - `MMOD` (bit `5`) = `1` (use `PMODE.ALP` constant alpha for PCRTC merge instead of `RC1` framebuffer alpha)
  - `AMOD` (bit `6`) = `0` (`OUT1` alpha selector; unused by PCRTC color output)
  - `SLBG` (bit `7`) = `1` (blend `RC1` against `BGCOLOR`, not `RC2`)
  - `ALP` (`bits 8..=15`) = `0xFF` (fixed blend factor `0xFF`)
  - Note: earlier draft `0x0000_0000_0000_FF85` omitted bit `5` (`0x20`), leaving `MMOD = 0`.
- **Alpha independence (`A = 0x80` in fixtures `04`–`10`)**:
  - Per `FETCHED` `paraLLEl-GS` / `ps2sdk` PCRTC merge circuit docs, the display output blends `OUT = alpha * RC1 + (1 - alpha) * BG_or_RC2`.
  - When `MMOD = 0`, `alpha` comes from `RC1.A` (each pixel's alpha byte in `PSMCT32` VRAM). Because fixtures `04`–`10` follow standard GS convention (`A = 0x80`), **`MMOD = 0` or `ALP = 0x80` with `BGCOLOR = 0` dims every pixel to ~50% brightness** (`128/255` or `128/128` depending on hardware/emulator scaling) and turns `A = 0x00` pixels completely black.
  - Setting **`MMOD = 1`, `SLBG = 1`, `ALP = 0xFF`, `BGCOLOR = 0`** forces `alpha` to fixed `0xFF` (`BG` weight `0`), making displayed RGB independent of framebuffer `A`.
  - Diagnostic signatures if an implementation's `ALP` normalization differs from exact `1.0`: `(C * 0xFF) / 256` causes a systematic **`-1` LSB** across all channels (uniform yellow diff even on flat `04_sprite_flat`); `(C * 0xFF) >> 7` without `1.0` saturation causes ~`2x` over-brightening; `(C * ALP) / 255` yields `0` delta.
- **`SMODE1` (`0x1200_0010`) = `0x0000_0007_4080_4504`** (`FETCHED` layout in `libgs.h`; NTSC PLL values `FETCHED` in `ps2sdk/graph_mode.c`; effectiveness without `SetGsCrt` is `GUESS`):
  - `RC=4` (`0..=2`), `LC=32` (`3..=9`), `T1248=1` (`10..=11`), `SLCK=0` (`12`), `CMOD=2` [NTSC] (`13..=14`), `EX=0` (`15`), `PRST=0` (`16`), `SINT=0` (`17`), `XPCK=0` (`18`), `PCK2=0` (`19..=20`), `SPML=4` (`21..=24`), `GCONT=0` (`25`), `PHS=0` (`26`), `PVS=0` (`27`), `PEHS=0` (`28`), `PEVS=0` (`29`), `CLKSEL=1` (`30..=31`), `NVCK=1` (`32`), `SLCK2=1` (`33`), `VCKSEL=1` (`34..=35`), `VHP=0` (`36..=37`).
- **`SMODE2` (`0x1200_0020`) = `0x0000_0000_0000_0000`** (`FETCHED` layout; progressive choice `SEARCH-ONLY`/`GUESS`):
  - `INT=0` (bit `0`, non-interlaced), `FFMD=0` (bit `1`), `DPMS=0` (`bits 2..=3`, on).
- **`DISPFB1` (`0x1200_0070`) = `0x0000_0000_0000_0A00`** for `FBP=0, FBW=5, PSMCT32` (`FETCHED`):
  - `FBP` (`bits 0..=8`) = `bp_blocks / 32` (`0`), `FBW` (`bits 9..=14`) = `bw` (`5`, i.e. `320 px`), `PSM` (`bits 15..=19`) = `0` (`PSMCT32`), `DBX` (`bits 32..=42`) = `0`, `DBY` (`bits 43..=53`) = `0`.
- **`DISPLAY1` (`0x1200_0080`) = `0x000E_F9FF_0381_927C`** for `320x240` (`FETCHED` layout & `(DW+1)/(MAGH+1) x (DH+1)/(MAGV+1)` formula; `DX/DY` framing `GUESS`):
  - `DX` (`bits 0..=11`) = `636` (`0x27C`), `DY` (`bits 12..=22`) = `25` (`0x19`), `MAGH` (`bits 23..=26`) = `7` (`8` VCK/pixel so `320 * 8 = 2560` NTSC VCK active width), `MAGV` (`bits 27..=28`) = `0`, `DW` (`bits 32..=43`) = `2559` (`0x9FF`), `DH` (`bits 44..=54`) = `239` (`0xEF`).
- **`BGCOLOR` (`0x1200_00E0`) = `0x0000_0000_0000_0000`** (`FETCHED`): `R=0` (`0..=7`), `G=0` (`8..=15`), `B=0` (`16..=23`).

## Probe Predictions (`tests/gs_probes/10_subpixel_probe.gsp`, frozen pre-measurement)

Written **before** emitting any PCSX2 ELF or capturing any PCSX2 screenshot, so observations in Step 4 cannot retroactively adjust expectations (`320x240` `PSMCT32`, `XYOFFSET_1 = (2048.0, 2048.0)`):

1. **Subpixel `Point` (`PRIM = 0`, `G-009`)**:
   - `P0 (20.0, 20.0)`: both `IntegerCenter` and `HalfPixelCenter` predict **`(20, 20)`**.
   - `P1 (36.4375, 20.0)`: both `IntegerCenter` and `HalfPixelCenter` predict **`(36, 20)`**.
   - `P2 (52.5, 20.0)`: `ps2-gs` (`IntegerCenter` half-up `(coord_fp + 8) >> 4`) predicts **`(53, 20)`**; `IntegerCenter` half-down or `HalfPixelCenter` (`floor`) predicts **`(52, 20)`**.
   - `P3 (68.5625, 20.0)`: `ps2-gs` (`IntegerCenter`) predicts **`(69, 20)`**; `HalfPixelCenter` (`floor`) predicts **`(68, 20)`** (decisive `.5`-free separator).
   - `P4 (36.0, 40.4375)`: both predict **`(36, 40)`**.
   - `P5 (52.0, 40.5)`: `ps2-gs` predicts **`(52, 41)`**; half-down / `HalfPixelCenter` predicts **`(52, 40)`**.
   - `P6 (68.0, 40.5625)`: `ps2-gs` predicts **`(68, 41)`**; `HalfPixelCenter` predicts **`(68, 40)`**.

2. **`Line` Endpoints, Direction, Diagonal Ties, Zero-Length (`PRIM = 1`, `G-011`)**:
   - `L0 (20,80) -> (28,80)`: `ps2-gs` (`IntegerCenter` inclusive end) draws **`x in 20..=28, y = 80`** (`9` px, including **`(28, 80)`**); half-open convention drops `(28, 80)` (`x in 20..=27`, `8` px).
   - `L1 (58,80) -> (50,80)` (reversed): `ps2-gs` draws **`x in 50..=58, y = 80`** (`9` px, both endpoints drawn); un-sorted half-open drops `(50, 80)` (`x in 51..=58`, `8` px).
   - `L2 (90,76) -> (90,84)` (vertical): `ps2-gs` draws **`x = 90, y in 76..=84`** (`9` px, including **`(90, 84)`**); half-open drops `(90, 84)`.
   - `L3 (20,110) -> (28,114)` (slope `0.5` Bresenham tie-break): `ps2-gs` draws `9` pixels `(20,110), (21,111), (22,111), (23,112), (24,112), (25,113), (26,113), (27,114), (28,114)` (half-up on exact `.5` minor steps + inclusive end `(28,114)`). Half-down tie-breaks would yield `(21,110)` instead of `(21,111)` (similarly at `x=23,25,27`).
   - `L4 (50,118) -> (54,110)` (steep negative `dY`): `ps2-gs` draws `9` pixels `(50,118), (51,117), (51,116), (52,115), (52,114), (53,113), (53,112), (54,111), (54,110)`.
   - `L5 (80,110) -> (80,110)` (zero-length): `ps2-gs` draws **`(80, 110)`** (`1` px); half-open line (`line_includes_end = false`) draws **`0` pixels**.

3. **`Sprite` Corner Order & Subpixel Bounds (`PRIM = 6`, `G-010`)**:
   - `S0 (20,150) -> (28,158)`: `ps2-gs` draws `8x8` square **`x in 20..=27, y in 150..=157`**.
   - `S1 (58,158) -> (50,150)` (reversed corners `x1 < x0, y1 < y0`): `ps2-gs` normalizes `min/max` and draws `8x8` square **`x in 50..=57, y in 150..=157`**; if real GS does not swap reversed corners and requires `v0 < v1`, `S1` produces **`0` pixels**.
   - `S2 (80.5,150.0) -> (84.5,154.0)` (subpixel `[min, max)` bounds): `ps2-gs` (`IntegerCenter` sample at `(px, py)`) draws **`x in 81..=84, y in 150..=153`** (`4x4`); `HalfPixelCenter` (`sample at (px+0.5, py+0.5)`) shifts 1 px left to **`x in 80..=83, y in 150..=153`** (`4x4`).

> Note: Step 3 will add textures (`TEX0`/`TEX1`/`CLAMP`/`MIPTBP`), CLUTs (`TEXCLUT`/`TRXDIR`), fog (`FGE`/`FOGCOL`), alpha blending (`ABE`/`ALPHA`), alpha/dest tests (`ATE`/`DATE`), dithering (`DTHE`/`DIMX`), and `COLCLAMP`/`FBA`.

## `G-012` Findings & Resolution (1-Round PCSX2 Analysis Complete; Exact Floor Retained)

- **Exact rational floor (`ps2-gs` unchanged)**: reproduces Scene `06` (`76800/76800`, integer `dC/dx`) and Scene `13` Z-probe (`76800/76800`), while differing from PCSX2 `v2.8.2` Software by at most `±1` LSB (`gt1=0`) on fractional-slope Gouraud triangles: `08` (`3049` px), `11` (`2453` px = `2439` wide + `14` narrow), and `12` (`4518` px).
- **Verified sign rule (`pcsx2 - ours` across all pixels)**: where `dC/dx < 0`, PCSX2 lags higher (`+1`, `0` violations on `08`, `11_narrow`, `12`; `2` violations on `11_wide` R); where `dC/dx > 0`, PCSX2 lags lower (`-1`, `0` violations on `11`, `12`; `1` violation on `08` G at `(68,150)` exact `G=126.997553`); where `dC/dx == 0` (`B` in `08` and `11_wide`), `0` differences (`0` violations).
- **Row distance & `Q7` model fit**: mismatch rates grow monotonically with `(px - min_x)` (`1.91%->26.17%` on `08`, `2.43%->39.02%` on `11_wide`, `4.88%->52.74%` on `12`; narrow `W<=19` `11_narrow` is `1.48%`). Testing models parameterized on `08` ONLY (`Q8`/`Q9`/`Q10` exact/edge start, `4`-px `Q7` SIMD `min_x`/`align4`, `f32` iter/plane) yielded **zero models with `0` diffs across `{06, 08, 11, 12}`** (`M3a_simd4_Q7_min_x`: `0/124/62/125`; `M1_exact_start_trunc_Q9`: `0/191/76/157`; `M3b_simd4_Q7_align4`: `0/192/117/239`; `M3a`/`M3b` **fit aligned rows on `08`, may not generalize**). Per the 1-round time box, exact rational floor is kept with this documented `±1` LSB difference (details & tables in `docs/HARDWARE_NOTES.md` §15).
- **Step 3 note (`UV` vs `ST/Q`)**: Linear `UV` (`FST=1`) uses planar screen stepping analogous to `RGBA`, so truncated fixed-point `dU/dx`/`dV/dx` increments would plausibly exhibit the same directional lag near integer texel boundaries on wide prime-slope triangles; perspective `ST/Q` (`FST=0`) divides `S/Q` and `T/Q` in `f32` per pixel (just as `13_gouraud_z_probe` showed exact `32`-bit `Z` fidelity at `0x0100_0000`), while axis-aligned unit/dyadic sprites avoid irrational-step drift. Test with wide prime-width (`W=281`) contrasting-texel triangles: one `UV` (`dU/dx = 13/281`) and one `ST/Q` (`Q = 1.0..3.0`).

## Textured-Triangle Probe Predictions (`tests/gs_probes/14..16_*.gsp`, frozen pre-measurement)

Written and committed **alone** before emitting the probe `.gsp` / `.elf` / `*_ours.png` files or capturing any PCSX2 screenshots (`320x240` `PSMCT32`, `FBP=0, FBW=5`, background `0x8000_0000` `#000000`, `XYOFFSET_1 = (2048.0, 2048.0)`, `TEX0_1` `16x4` `PSMCT32` at `TBP0=0x0640, TBW=1, TW=4, TH=2, TCC=1, TFX=1` Decal, `CLAMP_1 = 0x0005`).

### Shared 16-Column High-Contrast Stripe Texture `C[0..15]` (`|ΔR| >= 80, |ΔG| >= 80, |ΔB| >= 80` between adjacent columns)
All 4 texel rows `v in 0..=3` contain the identical 16-column sequence (`0x80BB_GGRR` / `#RRGGBB`):
- `C[0]  = 0x8020_20E0` (`#E02020`) | `C[1]  = 0x80F0_D020` (`#20D0F0`) | `C[2]  = 0x8010_70F0` (`#F07010`) | `C[3]  = 0x80E0_1030` (`#3010E0`)
- `C[4]  = 0x8030_F0D0` (`#D0F030`) | `C[5]  = 0x80B0_3070` (`#7030B0`) | `C[6]  = 0x8050_E010` (`#10E050`) | `C[7]  = 0x80D0_40E0` (`#E040D0`)
- `C[8]  = 0x8020_B040` (`#40B020`) | `C[9]  = 0x8090_20C0` (`#C02090`) | `C[10] = 0x80F0_9020` (`#2090F0`) | `C[11] = 0x8040_E0F0` (`#F0E040`)
- `C[12] = 0x80C0_3050` (`#5030C0`) | `C[13] = 0x8060_D0B0` (`#B0D060`) | `C[14] = 0x80E0_6030` (`#3060E0`) | `C[15] = 0x8080_C0F0` (`#F0C080`)

### 1. Probe (a) `tests/gs_probes/14_tex_tri_wide_uv.gsp` — Wide Linear-`UV` Triangle (`W = 281`, `H = 140`, `PRIM = 0x0113`)
- **Vertices**: `v0 = (20, 30), UV = (0.0, 1.0)` (`u_raw = 0, v_raw = 16`); `v1 = (301, 30), UV = (13.0, 1.0)` (`u_raw = 208, v_raw = 16`); `v2 = (20, 170), UV = (0.0, 1.0)` (`u_raw = 0, v_raw = 16`).
- **Hand derivation**: At any covered `(px, py)` with `dx = px - 20` (`0 <= dx < 281`), `w1 / area2 = dx / 281`, `u_exact(dx) = (13 * dx) / 281`, `u_fp(dx) = floor((208 * dx) / 281)`, and `texel_u = floor(u_fp / 16) = floor((13 * dx) / 281)`. All 12 integer texel boundaries `k = 1..=12` have adjacent pixels on both sides within `<= 13/281 = 0.04626 < 1/16` texel of `k`.
- **Frozen hand-derived pixel predictions (`6` pixels)**:
  1. **`(20, 30)`** (`dx = 0`): `u_exact = 0 / 281 = 0.000000`, `u_fp = 0` -> **texel `0`**: **`0x8020_20E0` (`#E02020`)**.
  2. **`(84, 40)`** (`dx = 64`): `13*64 = 832 = 3*281 - 11`, `u_exact = 2.960854` (`-11/281 = -0.03915 < 1/16` texel below `3.0`), `u_fp = floor(13312/281) = 47` -> **texel `2`**: **`0x8010_70F0` (`#F07010`)** *(nearest-rounding would cross early to texel `3` `#3010E0`)*.
  3. **`(85, 40)`** (`dx = 65`): `13*65 = 845 = 3*281 + 2`, `u_exact = 3.007117` (`+2/281 = +0.00712 < 1/16` texel above `3.0`), `u_fp = floor(13520/281) = 48` -> **texel `3`**: **`0x80E0_1030` (`#3010E0`)** *(truncated `dU/dx > 0` lag would stay at texel `2` `#F07010`)*.
  4. **`(128, 40)`** (`dx = 108`): `13*108 = 1404 = 5*281 - 1`, `u_exact = 4.996441` (`-1/281 = -0.00356 < 1/16` texel below `5.0`), `u_fp = floor(22464/281) = 79` -> **texel `4`**: **`0x8030_F0D0` (`#D0F030`)** *(+1/281 upward drift would cross to texel `5` `#7030B0`)*.
  5. **`(193, 40)`** (`dx = 173`): `13*173 = 2249 = 8*281 + 1`, `u_exact = 8.003559` (`+1/281 = +0.00356 < 1/16` texel above `8.0`), `u_fp = floor(35984/281) = 128` -> **texel `8`**: **`0x8020_B040` (`#40B020`)** *(truncated `dU/dx > 0` lag of even `1/281` texel stays at texel `7` `#E040D0`)*.
  6. **`(236, 40)`** (`dx = 216`): `13*216 = 2808 = 10*281 - 2`, `u_exact = 9.992883` (`-2/281 = -0.00712 < 1/16` texel below `10.0`), `u_fp = floor(44928/281) = 159` -> **texel `9`**: **`0x8090_20C0` (`#C02090`)**.

### 2. Probe (b) `tests/gs_probes/15_tex_tri_stq_perspective.gsp` — Wide Perspective `ST/Q` Triangle (`Q = 1.0..3.0`, `W = 281`, `H = 140`, `PRIM = 0x0013`)
- **Vertices**: `v0 = (20, 30), S = 0.0 (0x0000_0000), T = 0.25 (0x3E80_0000), Q = 1.0 (0x3F80_0000)`; `v1 = (301, 30), S = 2.4375 = 39/16 (0x401C_0000), T = 0.25 (0x3E80_0000), Q = 3.0 (0x4040_0000)` (`U1 = (S1/Q1)*16 = 13.0`); `v2 = (20, 170), S = 0.0, T = 0.25, Q = 1.0`.
- **Hand derivation**: At `dx = px - 20` (`0 <= dx < 281`), `S(dx) = (39 * dx) / (16 * 281)` and `Q(dx) = (281 + 2 * dx) / 281`, so `u_persp(dx) = (S(dx) / Q(dx)) * 16 = (39 * dx) / (281 + 2 * dx)` and `texel_u = floor((39 * dx) / (281 + 2 * dx))`.
- **Frozen hand-derived pixel predictions (`6` pixels)**:
  1. **`(36, 40)`** (`dx = 16`): `u_persp = 624 / 313 = 2 - 2/313 = 1.993610` (`-0.00639 < 1/16` texel below `2.0`) -> **texel `1`**: **`0x80F0_D020` (`#20D0F0`)**.
  2. **`(68, 40)`** (`dx = 48`): `u_persp = 1872 / 377 = 5 - 13/377 = 4.965517` (`-0.03448 < 1/16` texel below `5.0`) -> **texel `4`**: **`0x8030_F0D0` (`#D0F030`)**.
  3. **`(83, 40)`** (`dx = 63`): `u_persp = 2457 / 407 = 6 + 15/407 = 6.036855` (`+0.03686 < 1/16` texel above `6.0`) -> **texel `6`**: **`0x8050_E010` (`#10E050`)**.
  4. **`(160, 40)`** (`dx = 140`, span midpoint): `u_persp = 5460 / 561 = 9.732620` -> **texel `9`**: **`0x8090_20C0` (`#C02090`)** *(non-perspective linear interpolation at midpoint would sample texel `6` `#10E050`)*.
  5. **`(168, 40)`** (`dx = 148`): `u_persp = 5772 / 577 = 10 + 2/577 = 10.003466` (`+0.00347 < 1/16` texel above `10.0`) -> **texel `10`**: **`0x80F0_9020` (`#2090F0`)** *(a `-0.035%` reciprocal `1/Q` underestimate drops to texel `9` `#C02090`)*.
  6. **`(245, 40)`** (`dx = 225`): `u_persp = 8775 / 731 = 12 + 3/731 = 12.004104` (`+0.00410 < 1/16` texel above `12.0`) -> **texel `12`**: **`0x80C0_3050` (`#5030C0`)** *(underestimate drops to texel `11` `#F0E040`)*.

### 3. Probe (c) `tests/gs_probes/16_tex_tri_narrow.gsp` — Narrow Linear-`UV` Triangle (`W = 19`, `H = 190`, `PRIM = 0x0113`)
- **Vertices**: `v0 = (40, 20), UV = (0.0, 1.0)` (`u_raw = 0, v_raw = 16`); `v1 = (59, 20), UV = (15.0, 1.0)` (`u_raw = 240, v_raw = 16`); `v2 = (40, 210), UV = (3.0, 1.0)` (`u_raw = 48, v_raw = 16`).
- **Hand derivation**: At `(px, py) = (40 + dx, 20 + dy)` (`dx >= 0, dy >= 0, 10*dx + dy < 190`), `w1 / area2 = dx / 19 = (10*dx) / 190` and `w2 / area2 = dy / 190`. Thus `u_exact(dx, dy) = (150 * dx + 3 * dy) / 190`, `u_fp(dx, dy) = floor((16 * (150 * dx + 3 * dy)) / 190)`, and `texel_u = floor((150 * dx + 3 * dy) / 190)`.
- **Frozen hand-derived pixel predictions (`6` pixels)**:
  1. **`(40, 20)`** (`dx = 0, dy = 0`): `N = 0`, `u_exact = 0.000000`, `u_fp = 0` -> **texel `0`**: **`0x8020_20E0` (`#E02020`)**.
  2. **`(41, 33)`** (`dx = 1, dy = 13`): `N = 150 + 39 = 189 = 1*190 - 1`, `u_exact = 0.994737` (`-1/190 = -0.00526 < 1/16` texel below `1.0`), `u_fp = 15` -> **texel `0`**: **`0x8020_20E0` (`#E02020`)**.
  3. **`(41, 34)`** (`dx = 1, dy = 14`): `N = 150 + 42 = 192 = 1*190 + 2`, `u_exact = 1.010526` (`+2/190 = +0.01053 < 1/16` texel above `1.0`), `u_fp = 16` -> **texel `1`**: **`0x80F0_D020` (`#20D0F0`)**.
  4. **`(45, 23)`** (`dx = 5, dy = 3`): `N = 750 + 9 = 759 = 4*190 - 1`, `u_exact = 3.994737` (`-1/190 = -0.00526 < 1/16` texel below `4.0`), `u_fp = 63` -> **texel `3`**: **`0x80E0_1030` (`#3010E0`)**.
  5. **`(45, 24)`** (`dx = 5, dy = 4`): `N = 750 + 12 = 762 = 4*190 + 2`, `u_exact = 4.010526` (`+2/190 = +0.01053 < 1/16` texel above `4.0`), `u_fp = 64` -> **texel `4`**: **`0x8030_F0D0` (`#D0F030`)**.
  6. **`(53, 67)`** (`dx = 13, dy = 47`): `N = 1950 + 141 = 2091 = 11*190 + 1`, `u_exact = 11.005263` (`+1/190 = +0.00526 < 1/16` texel above `11.0`), `u_fp = 176` -> **texel `11`**: **`0x8040_E0F0` (`#F0E040`)** *(lag of `1/190` texel drops to texel `10` `#2090F0`)*.

## Pre-Registered UV Tie-Break Probe Predictions (`tests/gs_probes/17..19_*.gsp`, frozen pre-measurement)

Written and committed **alone** before creating `tests/gs_probes/17..19_*.gsp`, emitting `*.elf` / `*_ours.png`, or capturing any PCSX2 screenshots (`320x240` `PSMCT32`, `FBP=0, FBW=5`, background `0x8000_0000` `#000000`, `XYOFFSET_1 = (2048.0, 2048.0)`, `CLAMP_1 = 0x0005`, `TFX = 1` Decal, `TCC = 1`, `PRIM = 0x0113`).

Surviving candidate models from `{14, 15, 16, 10, 11, 12}` (each fit labeled *"fits 6 scenes; may not generalize"*):
- **`ExactFloor`** (current `ps2-gs`): exact rational floor `u_fp.div_euclid(16)`.
- **`A1_trunc_Qn`** (`n >= 16` for `UV`, `n >= 18` if quantized `ST/Q`): exact `v0` start, `dU/dx`, `dU/dy`, `dV/dx`, `dV/dy` **truncated toward zero** at `Qn` fractional bits per texel.
- **`A2_row_trunc_Qn`** (`n >= 16` for `UV`): exact row start `floor(u_exact(min_x, y) * 2^n)`, horizontal step `dU/dx` **truncated toward zero** at `Qn`.
- **`A1_floor_Qn`** (`n >= 16` for `UV`): exact `v0` start, gradients **floored toward `-∞`** at `Qn` fractional bits per texel (identical to `A1_trunc_Qn` when gradients `>= 0`, diverges on negative gradients in Probe `17`).
- **`C2_tri_eps`** (`0 < eps < 2/577 ≈ 0.003466`): `floor(u_exact - eps)` on triangles only.
*(Ruled out prior to this probe batch: Family `(B)` `f32` plane evaluation failed Probe `16` on `7..9` pixels; `C1` `floor(u - eps)` on all primitives failed `3a` sprites `10..12`.)*

### 1. Probe `17` (`tests/gs_probes/17_tex_tri_neg_dudx.gsp`) — Negative `dU/dx` (`dU/dx = -3/67 < 0`, `dU/dy = 0`)
- **Texture**: Shared `16x4` high-contrast stripe texture `C[0..15]` (`TBP0=0x0640, TBW=1, TW=4, TH=2`, `TEX0_1=0x0000_000C_9000_4640`).
- **Vertices**: `v0 = (20, 30), UV = (12.0, 1.0)` (`u_raw = 192`); `v1 = (288, 30), UV = (0.0, 1.0)` (`W = 268`); `v2 = (20, 170), UV = (12.0, 1.0)` (`H = 140`).
- **Hand derivation**: At `(20 + dx, 30 + dy)` (`dx >= 0, dy >= 0, 140*dx + 268*dy < 37520`), `u_exact(dx) = 12 - (3 * dx) / 67`. Exact interior integer `u` columns occur at `dx = 67 (u=9)`, `134 (u=6)`, `201 (u=3)`. Because `dU/dx = -3/67 < 0`, truncating toward zero (`A1_trunc_Qn`, `A2_row_trunc_Qn`) makes `step_x` less negative (larger than exact), keeping `u_q > k * 2^n` (no flip!), whereas flooring toward `-∞` (`A1_floor_Qn`) and `C2_tri_eps` drop `u` below `k` (flip to `k - 1`!).
- **Frozen hand-derived pixel predictions (`6` pixels, all on row `y = 40` where covered `dx <= 248`)**:
  | Pixel `(x, y)` | `dx` | Exact `u` | `ExactFloor` / `A1_trunc` / `A2_row_trunc` | `A1_floor` / `C2_tri_eps` |
  |---|---:|---|---|---|
  | `(42, 40)` | `22` | `11 + 1/67 = 11.014925` (`+1/67` near-int) | texel `11`: `0x8040_E0F0` (`#F0E040`) | texel `11`: `0x8040_E0F0` (`#F0E040`) |
  | `(65, 40)` | `45` | `10 - 1/67 = 9.985075` (`-1/67` near-int) | texel `9`: `0x8090_20C0` (`#C02090`) | texel `9`: `0x8090_20C0` (`#C02090`) |
  | `(87, 40)` | `67` | `9.000000` (exact integer `9`) | texel `9`: `0x8090_20C0` (`#C02090`) | texel `8`: `0x8020_B040` (`#40B020`) |
  | `(154, 40)` | `134` | `6.000000` (exact integer `6`) | texel `6`: `0x8050_E010` (`#10E050`) | texel `5`: `0x80B0_3070` (`#7030B0`) |
  | `(199, 40)` | `179` | `4 - 1/67 = 3.985075` (`-1/67` near-int) | texel `3`: `0x80E0_1030` (`#3010E0`) | texel `3`: `0x80E0_1030` (`#3010E0`) |
  | `(221, 40)` | `201` | `3.000000` (exact integer `3`) | texel `3`: `0x80E0_1030` (`#3010E0`) | texel `2`: `0x8010_70F0` (`#F07010`) |

### 2. Probe `18` (`tests/gs_probes/18_tex_tri_non_dyadic_uv.gsp`) — Non-Dyadic `U` AND `V` Gradients (2D Plaid)
- **Texture (`8x8` `PSMCT32` at `TBP0=0x0640, TBW=1, TW=3, TH=3`, `TEX0_1=0x0000_000C_CC00_4640`)**:
  Unique 2D plaid color for every `(u, v) in 0..8 x 0..8` (`A = 0x80`; any 1-texel error in `U`, `V`, or both jumps `>= 60` in at least two channels):
  `R = even(u) ? 20+10*v : 236-10*v`, `G = even(v) ? 20+10*u : 236-10*u`, `B = even(u^v) ? 28+10*((u+v)&7) : 228-10*((u+v)&7)`.
- **Vertices**: `v0 = (40, 30), UV = (0.0, 0.0)`; `v1 = (230, 30), UV = (7.0, 2.0)` (`W = 190`); `v2 = (40, 180), UV = (3.0, 8.0)` (`H = 150`).
- **Hand derivation**: At `(40 + dx, 30 + dy)` (`dx >= 0, dy >= 0, 15*dx + 19*dy < 2850`), `u_exact = 7*dx/190 + dy/50` and `v_exact = dx/95 + 4*dy/75`. Note `(40, 80)` (`dx = 0, dy = 50`) reaches exact `u = 1.0` purely along `y` (`min_x = 40`), separating 2D-stepping `A1_trunc`/`A1_floor` (`(0, 2)`) from exact-row-start `A2_row_trunc` (`(1, 2)`).
- **Frozen hand-derived pixel predictions (`6` pixels)**:
  | Pixel `(x, y)` | `(dx, dy)` | Exact `(u, v)` | `ExactFloor` | `A2_row_trunc` | `A1_trunc` / `A1_floor` / `C2_tri_eps` |
  |---|---|---|---|---|---|
  | `(40, 80)` | `(0, 50)` | `(1.000000, 2.666667)` (`U` tie via `dU/dy`) | `(1,2)` `0x80C6_1ED8` (`#D81EC6`) | `(1,2)` `0x80C6_1ED8` (`#D81EC6`) | `(0,2)` `0x8030_1428` (`#281430`) |
  | `(116, 40)` | `(76, 10)` | `(3.000000, 1.333333)` (`U` tie only) | `(3,1)` `0x8044_CEE2` (`#E2CE44`) | `(2,1)` `0x80C6_D81E` (`#1ED8C6`) | `(2,1)` `0x80C6_D81E` (`#1ED8C6`) |
  | `(154, 45)` | `(114, 15)` | `(4.500000, 2.000000)` (`V` tie only) | `(4,2)` `0x8058_3C28` (`#283C58`) | `(4,1)` `0x80B2_C41E` (`#1EC4B2`) | `(4,1)` `0x80B2_C41E` (`#1EC4B2`) |
  | `(78, 60)` | `(38, 30)` | `(2.000000, 2.000000)` (`U` & `V` tie) | `(2,2)` `0x8044_2828` (`#282844`) | `(1,1)` `0x8030_E2E2` (`#E2E230`) | `(1,1)` `0x8030_E2E2` (`#E2E230`) |
  | `(116, 90)` | `(76, 60)` | `(4.000000, 4.000000)` (`U` & `V` tie) | `(4,4)` `0x801C_3C3C` (`#3C3C1C`) | `(3,3)` `0x8058_CECE` (`#CECE58`) | `(3,3)` `0x8058_CECE` (`#CECE58`) |
  | `(62, 40)` | `(22, 10)` | `(1.010526, 0.764912)` (`+2/190` near-int `U`) | `(1,0)` `0x80DA_1EEC` (`#EC1EDA`) | `(1,0)` `0x80DA_1EEC` (`#EC1EDA`) | `(1,0)` `0x80DA_1EEC` (`#EC1EDA`) |

### 3. Probe `19` (`tests/gs_probes/19_tex_tri_dyadic.gsp`) — Dyadic `1` Texel/Pixel Triangle (`dU/dx = 1, dV/dy = 1`)
- **Texture (`16x16` `PSMCT32` at `TBP0=0x0640, TBW=1, TW=4, TH=4`, `TEX0_1=0x0000_000D_1000_4640`)**:
  Unique 2D plaid for every `(u, v) in 0..16 x 0..16` (`A = 0x80`):
  `R = even(u) ? 20+5*v : 236-5*v`, `G = even(v) ? 20+5*u : 236-5*u`, `B = even(u^v) ? 24+5*((u+v)&15) : 232-5*((u+v)&15)`.
- **Vertices**: `v0 = (40, 30), UV = (0.0, 0.0)`; `v1 = (56, 30), UV = (16.0, 0.0)` (`W = 16`); `v2 = (40, 46), UV = (0.0, 16.0)` (`H = 16`).
- **Hand derivation**: At `(40 + dx, 30 + dy)` (`dx >= 0, dy >= 0, dx + dy < 16`), `u_exact = dx`, `v_exact = dy` (`dU/dx = 1`, `dU/dy = 0`, `dV/dx = 0`, `dV/dy = 1` — all exact integers in any `Qn`). All fixed-point models (`A1_trunc`, `A2_row_trunc`, `A1_floor`) have zero quantization error and match `ExactFloor` (no ties flip!), whereas `C2_tri_eps` flips every interior pixel to `(max(0, dx - 1), max(0, dy - 1))`.
- **Frozen hand-derived pixel predictions (`5` pixels)**:
  | Pixel `(x, y)` | `(dx, dy)` | Exact `(u, v)` | `ExactFloor` / `A1_trunc` / `A2_row_trunc` / `A1_floor` | `C2_tri_eps` |
  |---|---|---|---|---|
  | `(40, 30)` | `(0, 0)` | `(0, 0)` (`v0` / clamped) | `(0,0)` `0x8018_1414` (`#141418`) | `(0,0)` `0x8018_1414` (`#141418`) |
  | `(41, 30)` | `(1, 0)` | `(1, 0)` | `(1,0)` `0x80E3_19EC` (`#EC19E3`) | `(0,0)` `0x8018_1414` (`#141418`) |
  | `(40, 31)` | `(0, 1)` | `(0, 1)` | `(0,1)` `0x80E3_EC19` (`#19ECE3`) | `(0,0)` `0x8018_1414` (`#141418`) |
  | `(45, 34)` | `(5, 4)` | `(5, 4)` | `(5,4)` `0x80BB_2DD8` (`#D82DBB`) | `(4,3)` `0x80C5_D823` (`#23D8C5`) |
  | `(47, 37)` | `(7, 7)` | `(7, 7)` | `(7,7)` `0x805E_C9C9` (`#C9C95E`) | `(6,6)` `0x8054_3232` (`#323254`) |

## Pre-Registered Step 3b/3c Diagnostic Probe Predictions (`tests/gs_probes/20..24_*.gsp`, frozen pre-measurement)

Written and committed **alone** before creating `tests/gs_probes/20..24_*.gsp`, emitting `*.elf` / `*_ours.png`, or capturing any PCSX2 screenshots (`320x240` `PSMCT32`, `FBP=0, FBW=5`, `PRMODECONT = 1`, `FRAME_1 = 0x0000_0000_0005_0000`, `XYOFFSET_1 = 0x0000_8000_0000_8000` `(2048.0, 2048.0)`, `SCISSOR_1 = 0x00EF_0000_013F_0000`). All `ZBUF_1` targets sit at page `ZBP = 0x96` (`150`, `PSMZ32`, `ZMSK = 1` on Probes `20`/`23`/`24`, `ZMSK = 0` on Probes `21`/`22`); all offscreen `PSMCT16` sub-targets and textures sit at pages `>= 50` (`TBP >= 0x0640`), disjoint from both `FRAME_1` (pages `0..39`) and `ZBUF_1` (pages `150..189`).

*(Note on `PSMCT16` 5-to-8 expansion in Probes `21` and `22`: `ps2-gs` unpacks 5-bit `RGB5551` channels via `c5 << 3` zero-fill per `G-014`; if an alternative renderer uses top-bit replication `(c5 << 3) | (c5 >> 2)`, every `PSMCT16`-sourced RGB byte shifts by `+(c5 >> 2)` (`<= +7` LSB), which never overlaps the `>= 24`–`248` LSB separations designed below.)*

### 1. Probe `20` (`tests/gs_probes/20_probe_abe_colclamp.gsp`) — Alpha Blending, `COLCLAMP`, Negative `>> 7`, `PABE`, Reserved `ALPHA=3` (`G-026`, `G-027`)
- **Setup**:
  - Primary backdrop `[0..320, 0..240)`: `Cd = (200, 100, 60), Ad = 0x40` (`RGBAQ = 0x3F800000_403C64C8`, `#C8643C`).
  - Bright sub-backdrop `[96..196, 16..72)` (under Patches `B` & `C`): `Cd2 = (250, 200, 100), Ad = 0x80` (`RGBAQ = 0x3F800000_8064C8FA`, `#FAC864`).
  - Baseline: `TEST_1 = 0x0003_0000`, `ZBUF_1 = 0x0000_0001_0000_0096`, `DTHE = 0`, `FBA_1 = 0`, `SCANMSK = 0`.
- **Patches (`40x40` `Sprite`s)**:
  - **Patch A `[24..64, 24..64)`**: `PRIM = 0x46` (`ABE=1`), `PABE = 0`, `COLCLAMP = 1`, `ALPHA_1 = 0x0000_0000_0000_0044` (`A=0(Cs), B=1(Cd), C=0(As), D=1(Cd)`), `RGBAQ = 0x3F800000_40B4DC28` (`Cs=(40,220,180), As=0x40`).
  - **Patch B `[104..144, 24..64)`** (on `Cd2`): `PRIM = 0x46`, `PABE = 0`, `COLCLAMP = 1`, `ALPHA_1 = 0x0000_00C0_0000_0068` (`A=0(Cs), B=2(0), C=2(FIX=0xC0), D=1(Cd)`), `RGBAQ = 0x3F800000_805AB4F0` (`Cs=(240,180,90), As=0x80`). Unclamped `i32` sum = `(610, 470, 235)` (`R > 511`, `256 <= G <= 511`, `B <= 255`).
  - **Patch C `[152..192, 24..64)`** (on `Cd2`): identical to Patch `B` with `COLCLAMP = 0`.
  - **Patch D1 `[216..256, 24..64)`** (on `Cd`): `PRIM = 0x46`, `PABE = 0`, `COLCLAMP = 1`, `ALPHA_1 = 0x0000_0003_0000_0064` (`A=0(Cs), B=1(Cd), C=2(FIX=3), D=1(Cd)`), `RGBAQ = 0x3F800000_80114BC7` (`Cs=(199,75,17), As=0x80`). Exact odd negative numerators `(Cs - Cd) * 3 = (-3, -75, -129)`.
  - **Patch D2 `[264..304, 24..64)`** (on `Cd`): identical to `D1` except `D = 2(0)` (`ALPHA_1 = 0x0000_0003_0000_00A4`) and `COLCLAMP = 0` (amplifies `-1` vs `0` to `0xFF` vs `0x00`).
  - **Patch E `[24..64, 104..144)`** (on `Cd`): `PRIM = 0x46` (`ABE=1`), `PABE = 1`, `COLCLAMP = 1`, `ALPHA_1 = 0x0000_0080_0000_0068` (`Cs + Cd`), `RGBAQ = 0x3F800000_7FC87828` (`Cs=(40,120,200), As=0x7F`).
  - **Patch F `[88..128, 104..144)`** (on `Cd`): identical to `E` except `As = 0x80` (`RGBAQ = 0x3F800000_80C87828`).
  - **Patch G `[152..192, 104..144)`** (on `Cd`): identical to `F` (`PABE = 1, As = 0x80`) except `PRIM = 0x06` (`ABE = 0`).
  - **Patch H `[216..256, 104..144)`** (on `Cd`): `PRIM = 0x46`, `PABE = 0`, `COLCLAMP = 1`, `ALPHA_1 = 0x0000_0080_0000_00AB` (`A=3(reserved), B=2(0), C=2(FIX=0x80), D=2(0)`), `RGBAQ = 0x3F800000_802850A0` (`Cs=(160,80,40), As=0x80`).
- **Frozen hand-derived pixel predictions (`9` pixels)**:
  | Pixel `(x, y)` | Patch / Case | `ps2-gs` Expected (`0xAABBGGRR` / `#RRGGBB`) | Alternative Models |
  |---|---|---|---|
  | `(40, 40)` | A: Std `(Cs-Cd)*As>>7+Cd` | `0x4078_A078` (`#78A078`) | Unblended `Cs`: `#28DCB4` |
  | `(120, 40)` | B: Overbright `FIX=0xC0`, `COLCLAMP=1` (`R=610>511`) | `0x80EB_FFFF` (`#FFFFEB`) | 10-bit signed wrap (`[-512,511]`) before clamp: `#00FFEB`; 9-bit unsigned wrap (`&0x1FF`): `#62FFEB` |
  | `(170, 40)` | C: Overbright `FIX=0xC0`, `COLCLAMP=0` | `0x80EB_D662` (`#62D6EB`) | If `COLCLAMP=0` ignored (clamped): `#FFFFEB` |
  | `(230, 40)` | D1: Odd neg `(-3,-75,-129) >> 7 + Cd` (`COLCLAMP=1`) | `0x803A_63C7` (`#C7633A`) | Trunc-toward-zero (`/128`): `#C8643B`; Round-nearest: `#C8633B` |
  | `(280, 40)` | D2: Odd neg `(-3,-75,-129) >> 7 + 0` (`COLCLAMP=0`) | `0x80FE_FFFF` (`#FFFFFE`) | Trunc-toward-zero (`/128 & 0xFF`): `#0000FF`; Round-nearest: `#00FFFF` |
  | `(40, 120)` | E: `PABE=1, ABE=1, As=0x7F` | `0x7FC8_7828` (`#2878C8`) | If `PABE` ignored: `#F0DCFF` |
  | `(104, 120)` | F: `PABE=1, ABE=1, As=0x80` | `0x80FF_DCF0` (`#F0DCFF`) | If `PABE` required `As > 0x80`: `#2878C8` |
  | `(170, 120)` | G: `PABE=1, ABE=0, As=0x80` (`G-026`) | `0x80C8_7828` (`#2878C8`) | If `PABE=1` forces blend with `PRIM.ABE=0`: `#F0DCFF` |
  | `(230, 120)` | H: Reserved `ALPHA.A=3` (`G-026`) | `0x8000_0000` (`#000000`) | If `3 -> Cd`: `#C8643C`; if `3 -> Cs`: `#A05028` |

### 2. Probe `21` (`tests/gs_probes/21_probe_ate_date_fba.gsp`) — `ATE`/`AFAIL`, `DATE`, `FBA`, `PSMCT16` & `PSMCT24` (`G-024`, `G-025`, `G-026`, `G-027`)
- **Setup**:
  - Clear `[0..320, 0..240)` with `ZBUF_1 = 0x0000_0000_0000_0096` (`ZMSK=0`), `TEST_1 = 0x0003_0000`, `RGBAQ = 0x3F800000_20504030` (`#304050`, `Ad = 0x20` bit 7 = `0`), `Z = 100` (`0x64`).
- **Sections**:
  1. **Section 1a (`AFAIL` 4 columns `[16..48)`, `[56..88)`, `[96..128)`, `[136..168)` x `y=[16..76)`)**:
     - Draw failing alpha test (`ATST=GREATER(6), AREF=0x80, ZTE=1, ZTST=GEQUAL(2)`) with `Cs=(220,60,40), As=0x80` (`#DC3C28`), `Z=200` (`0xC8`):
       - Col 0 `KEEP`: `TEST_1 = 0x0005_080D`, `FBA_1=0`.
       - Col 1 `FB_ONLY`: `TEST_1 = 0x0005_180D`, `FBA_1=0`.
       - Col 2 `ZB_ONLY`: `TEST_1 = 0x0005_280D`, `FBA_1=0`.
       - Col 3 `RGB_ONLY` + `FBA_1=1`: `TEST_1 = 0x0005_380D`, `FBA_1=1` (then reset `FBA_1=0`).
     - Middle band `[16..168, 36..56)`: Z-probe `TEST_1 = 0x0005_0000` (`ZTST=GEQUAL`), `Z=150` (`0x96`), `#20E040` (passes iff `Z <= 150`).
     - Bottom band `[16..168, 56..76)`: Alpha bit-7 probe `TEST_1 = 0x0003_C000` (`DATE=1, DATM=1`), `Z=100`, `#20C8F0` (passes iff dst bit 7 == `1`).
  2. **Section 1b (`ATE` `LESS`/`EQUAL`/`GREATER`, `AREF=0x80`, `AFAIL=KEEP`, `x=[184..300), y=[16..72)`)**:
     - Row `y=[16..32)` (`LESS`, `TEST_1 = 0x0003_0805`), Row `y=[36..52)` (`EQUAL`, `TEST_1 = 0x0003_0809`), Row `y=[56..72)` (`GREATER`, `TEST_1 = 0x0003_080D`); 3 boxes per row (`x=[184..220)` `As=0x7F`, `[224..260)` `As=0x80`, `[264..300)` `As=0x81`), pass color `#F0C020`.
  3. **Section 2 (`FBA=1` & `DATE` on `PSMCT32`, `[16..168, 96..136)`)**:
     - Left `[16..92, 96..136)`: `FBA_1=1`, `RGBA=(80,80,180,0x30)` (`#5050B4`, stored `Ad=0xB0`); reset `FBA_1=0`.
     - Right `[92..168, 96..136)`: `FBA_1=0`, `RGBA=(80,80,180,0x30)` (`#5050B4`, stored `Ad=0x30`).
     - Upper `[16..168, 96..116)`: `DATE=1, DATM=1` (`TEST_1 = 0x0003_C000`), `#F050C8`.
     - Lower `[16..168, 116..136)`: `DATE=1, DATM=0` (`TEST_1 = 0x0003_4000`), `#50DCA0`.
  4. **Section 3 (`PSMCT16` sub-pass at `FBP=50 (0x32), FBW=1`, `FRAME_1 = 0x0000_0000_0201_0032`, `SCISSOR_1 = 0x003F_0000_003F_0000`)**:
     - Clear `[0..64, 0..64)` to `RGBA=(0x20,0x30,0x40,0x00)` (`a1=0`), `Z=100`.
     - **TL `[0..32, 0..32)`** (`AFAIL=RGB_ONLY`, `FBA=0`): draw `TEST_1 = 0x0005_380D`, `Cs=(0xE0,0x40,0x20), As=0x80, Z=200`; then `DATE=1, DATM=1` (`TEST_1 = 0x0003_C000`) Cyan `(0x00,0xF8,0xF8)` on lower half `[0..32, 16..32)`.
     - **TR `[32..64, 0..32)`** (`AFAIL=RGB_ONLY` + `FBA=1`): draw `TEST_1 = 0x0005_380D`, `FBA_1=1`, `Cs=(0xE0,0x40,0x20), As=0x40, Z=200`, reset `FBA_1=0`; then `DATE=1, DATM=1` Cyan `(0x00,0xF8,0xF8)` on lower half `[32..64, 16..32)`.
     - **BL `[0..32, 32..64)`** (`FBA=1` on `PSMCT16`): draw `TEST_1 = 0x0003_0000`, `FBA_1=1`, `Cs=(0x40,0x40,0xC0), As=0x00`, reset `FBA_1=0`; then `DATE=1, DATM=1` Yellow `(0xF8,0xE0,0x00)` on lower half `[0..32, 48..64)`.
     - **BR `[32..64, 32..64)`** (`ALPHA` `C=Ad` on `PSMCT16`): upper `[32..64, 32..48)` seeded `a1=1` (`0x8040_3020`), lower `[32..64, 48..64)` seeded `a1=0` (`0x0040_3020`); then draw `PRIM=0x46`, `ALPHA_1 = 0x0000_0000_0000_0098` (`Cs * Ad >> 7`), `Cs=(0x60,0x40,0x20), As=0x00`.
     - Restore `PSMCT32` `FRAME_1`/`SCISSOR_1`, issue `TEXFLUSH 0`, `TEX1_1 = 0`, `CLAMP_1 = 0x0005`, `TEXA = 0x0000_0080_0000_0000`, `TEX0_1 = 0x0000_000D_9820_4640` (`TBP0=0x0640, TBW=1, PSMCT16, 64x64, TCC=1, TFX=1` Decal), and blit `1:1` via `PRIM=0x0116` `Sprite` to screen `[16..80, 152..216)`.
  5. **Section 4 (`PSMCT24` sub-pass on main FB `FRAME_1 = 0x0000_0000_0105_0000` at `[216..296, 152..192)`, `G-025`)**:
     - Pre-seeded in `PSMCT32` with `0xC078_5028` (`#285078`, shared eDRAM upper byte `0xC0`, bit 31 = `1`).
     - Left `[216..256, 152..192)`: `DATE=1, DATM=0` (`TEST_1 = 0x0003_4000`), `Cs=(220,60,40)` (`#DC3C28`).
     - Right `[256..296, 152..192)`: `DATE=0`, `PRIM=0x46`, `ALPHA_1 = 0x0000_0000_0000_0098` (`Cs * Ad >> 7`), `Cs=(200,160,80)`.
     - Restore `FRAME_1 = 0x0000_0000_0005_0000`.
- **Frozen hand-derived pixel predictions (`11` pixels)**:
  | Pixel `(x, y)` | Section / Case | `ps2-gs` Expected (`#RRGGBB`) | Alternative Models |
  |---|---|---|---|
  | `(112, 44)` | 1a Col 2 `ZB_ONLY` + Z-probe `Z=150` | `#304050` (`Z=200` rejected probe) | If `ZB_ONLY` failed to write `Z`: `#20E040` |
  | `(72, 64)` | 1a Col 1 `FB_ONLY` + `DATE DATM=1` | `#20C8F0` (`Ad` became `0x80`) | If `FB_ONLY` preserved `Ad`: `#DC3C28` |
  | `(152, 64)` | 1a Col 3 `RGB_ONLY` + `FBA=1` + `DATE DATM=1` (`G-024`) | `#DC3C28` (`Ad` stayed `0x20`) | If `FBA=1` overrides `RGB_ONLY` (sets bit 7): `#20C8F0` |
  | `(200, 24)` / `(240, 44)` / `(280, 64)` | 1b `ATE` `LESS(0x7F)` / `EQUAL(0x80)` / `GREATER(0x81)` | `#F0C020` (all 3 pass; off-diag boxes `#304050`) | Off-by-one `ATST` swaps pass/fail boxes (`#304050` vs `#F0C020`) |
  | `(50, 104)` | 2 `PSMCT32` `FBA=1` + `DATE DATM=1` | `#F050C8` (bit 7 forced to `1`) | If `FBA=1` inactive: `#5050B4` |
  | `(130, 124)` | 2 `PSMCT32` `FBA=0` + `DATE DATM=0` | `#50DCA0` (bit 7 stayed `0`) | If `DATM=0` inverted: `#5050B4` |
  | `(32, 176)` | 3 TL `PSMCT16` `AFAIL=RGB_ONLY` (`FBA=0`) + `DATE DATM=1` (`G-024`) | `#E04020` (bit 15 preserved `0`) | GS manual §3.7.3 (`RGB_ONLY == FB_ONLY` on 16-bit, bit 15=`1`): `#00F8F8` |
  | `(64, 176)` | 3 TR `PSMCT16` `AFAIL=RGB_ONLY` (`FBA=1`) + `DATE DATM=1` (`G-024`, `G-027`) | `#E04020` (bit 15 preserved `0`) | If `RGB_ONLY == FB_ONLY` or `FBA=1` overrides: `#00F8F8` |
  | `(32, 208)` | 3 BL `PSMCT16` `FBA=1` + `DATE DATM=1` (`G-027`) | `#F8E000` (bit 15 set to `1`) | If `FBA=1` ignored on 16-bit: `#4040C0` |
  | `(64, 192)` | 3 BR `PSMCT16` `C=Ad` with `a1=1` (`G-026`) | `#604020` (`Ad = 0x80`) | If `a1=1` unpacks to `0xFF`: `#B87838`; if `Ad=0`: `#000000` |
  | `(236, 172)` / `(276, 172)` | 4 `PSMCT24` `DATE DATM=0` / `C=Ad` (`G-025`) | `#DC3C28` / `#000000` (`DATE` always passes, `Ad=0`) | If shared upper byte `0xC0` read: `#285078` / `#FFF078`; if `Ad=0x80`: `#C8A050` |

### 3. Probe `22` (`tests/gs_probes/22_probe_fog_dither.gsp`) — Fog Rounding & Flat `F`, `DTHE`/`DIMX` (`32`-bit vs `16`-bit & `COLCLAMP`), `SCANMSK` (`G-023`, `G-028`, `G-029`)
- **Setup**:
  - Clear `[0..320, 0..240)` to `0x801C_1410` (`#10141C`), `Z = 100` (`0x64`), `ZBUF_1 = 0x0000_0000_0000_0096` (`ZMSK = 0`), `TEST_1 = 0x0003_0000`.
  - `FOGCOL = 0x0000_0000_00F1_67C9` (`R=201, G=103, B=241`).
  - `DIMX = 0x6071_2435_7160_3524` (`y&3=0: [-4,+2,-3,+3]`, `y&3=1: [0,-2,+1,-1]`, `y&3=2: [-3,+3,-4,+2]`, `y&3=3: [+1,-1,0,-2]`).
- **Sections**:
  1. **Section 1 (Fog Sprites `y=[16..48)`, `PRIM = 0x26 = Sprite | FGE`, `Cs = (255, 203, 41), As = 0x80` = `0x3F800000_8029CBFF`)**:
     - `F0 [16..48, 16..48)` (`XYZF2` `F=0x00`), `F1 [56..88, 16..48)` (`F=0x40`), `F2 [96..128, 16..48)` (`F=0x80`), `F3 [136..168, 16..48)` (`F=0xFF`).
  2. **Section 2 (Flat `IIP=0` Fogged Triangle, `PRIM = 0x23 = Triangle | FGE`, constant `RGBA = 0x3F800000_8029CBFF`)**:
     - `v0 = (16, 72), F = 0xF0 (240)`; `v1 = (144, 72), F = 0x10 (16)` (`W = 128`); `v2 = (16, 136), F = 0xF0 (240, provoking)` (`H = 64`).
     - At `(80, 88)` (`dx=64, dy=16`): exact barycentric `F = 128 (0x80)`. At `(112, 76)` (`dx=96, dy=4`): exact `F = 72 (0x48)`.
  3. **Section 3a (`DTHE=1` on `PSMCT32`, `[16..80, 152..216)`, `G-028`)**:
     - `DTHE = 1, COLCLAMP = 1, PRIM = 0x06`, `RGBA = (101, 101, 101, 0x80)` (`#656565`).
  4. **Section 3b (`DTHE=1` on `PSMCT16` at `FBP=50, FBW=1`, blitted `1:1` to screen `[160..224, 152..216)` where `160%4 == 0, 152%4 == 0`, `G-028`)**:
     - Sub-box A `[0..32, 0..32)` (`screen [160..192, 152..184)`): `DTHE=1, COLCLAMP=1`, `RGBA=(101,101,101,0x80)`.
     - Sub-box B `[32..64, 0..32)` (`screen [192..224, 152..184)`): `DTHE=1, COLCLAMP=1`, `RGBA=(0,0,0,0x80)` (black `0 + (-4)` with clamp).
     - Sub-box C `[0..32, 32..64)` (`screen [160..192, 184..216)`): `DTHE=1, COLCLAMP=0`, `RGBA=(0,0,0,0x80)` (black `0 + (-4)` with wrap).
     - Sub-box D `[32..64, 32..64)` (`screen [192..224, 184..216)`): `DTHE=0, COLCLAMP=1`, `RGBA=(101,101,101,0x80)` (control).
     - Restore `PSMCT32` (`DTHE=0, COLCLAMP=1`), `TEXFLUSH 0`, `TEX1_1=0`, `CLAMP_1=0x0005`, `TEX0_1 = 0x0000_000D_9820_4640`, blit `1:1` to `[160..224, 152..216)`.
  5. **Section 4 (`SCANMSK = 2, 3, 1` & ZB inhibit, `x=[240..304)`, `G-029`)**:
     - `[240..304, 72..136)`: `SCANMSK=2` (prohibit even `Y`), `#E63232`, `Z=200`.
     - `[240..272, 72..136)`: `SCANMSK=3` (prohibit odd `Y`), `#32DC46`, `Z=200`.
     - `[272..304, 72..136)`: `SCANMSK=0`, Z-probe `TEST_1 = 0x0005_0000` (`ZTST=GEQUAL`), `Z=150`, `#3C8CF0`.
     - `[240..304, 152..184)`: `SCANMSK=1` (reserved), `TEST_1 = 0x0003_0000`, `#DCB428`. Reset `SCANMSK=0`.
- **Frozen hand-derived pixel predictions (`11` pixels)**:
  | Pixel `(x, y)` | Section / Case | `ps2-gs` Expected (`#RRGGBB`) | Alternative Models |
  |---|---|---|---|
  | `(32, 32)` | 1 Fog `F=0x00` | `#C866F0` | `((F*C + (256-F)*FC)>>8)` or exact `mix /255`: `#C967F1` |
  | `(72, 32)` | 1 Fog `F=0x40` | `#D47EBD` | Single-shift `(F*C+(255-F)*FC)>>8`: `#D57FBE`; `(256-F)>>8`: `#D680BF`; `mix /255`: `#D780BF` |
  | `(112, 32)` | 1 Fog `F=0x80` | `#E2988B` | Single-shift `255-F`: `#E3988C`; `(256-F)>>8` or `mix /255`: `#E4998D` |
  | `(152, 32)` | 1 Fog `F=0xFF` (`G-023` `254` vs `255`) | `#FECA28` (`R=254`) | `(256-F)>>8` (`((F*(C-FC))>>8)+FC`): `#FECA29`; exact `mix /255`: `#FFCB29` (`R=255`) |
  | `(80, 88)` | 2 Flat `IIP=0` tri (`F=0x80` interp vs `v2.F=0xF0`) | `#E2988B` | Provoking vertex `v2.F=0xF0` (no `IIP=0` interp): `#FAC434` |
  | `(16, 152)` / `(19, 152)` | 3a `DTHE=1` on `PSMCT32` (`off=-4` / `+3`, `G-028`) | `#656565` / `#656565` | If `DTHE=1` applied to 32-bit FB: `#616161` / `#686868` |
  | `(160, 152)` / `(163, 152)` | 3b-A `PSMCT16` `DTHE=1, COLCLAMP=1`, `C=101` (`-4`/`+3`) | `#606060` / `#686868` | If `DTHE` ignored on 16-bit: `#606060` / `#606060` |
  | `(192, 152)` | 3b-B `PSMCT16` `DTHE=1, COLCLAMP=1`, `0 + (-4)` (`G-028`) | `#000000` | If `DTHE` applied after `COLCLAMP` (wraps to `252`): `#F8F8F8` |
  | `(160, 184)` / `(161, 184)` | 3b-C `PSMCT16` `DTHE=1, COLCLAMP=0`, `0 + (-4)` / `0 + (+2)` | `#F8F8F8` / `#000000` | If `DTHE` always saturates ignoring `COLCLAMP=0`: `#000000` / `#000000` |
  | `(256, 72)` / `(256, 73)` | 4 `SCANMSK=2` (odd) + `SCANMSK=3` (even) | `#32DC46` / `#E63232` | Swapped even/odd polarity: `#E63232` / `#32DC46` |
  | `(280, 72)` / `(250, 152)` | 4 `SCANMSK=2` ZB inhibit (`Z=150`) / `SCANMSK=1` (`G-029`) | `#3C8CF0` / `#DCB428` | If `SCANMSK=2` leaked `Z=200`: `#10141C`; if `SCANMSK=1` masks lines: `#10141C` |

### 4. Probe `23` (`tests/gs_probes/23_probe_bilinear_uv.gsp`) — Bilinear Filtering, 4-Bit Rounding, `PSMT8` CLUT, `CLAMP`/`REPEAT`, `ST/Q` Quantization (`G-030`)
- **Textures**:
  - **`4x4` `PSMCT32` (`TBP0=0x0640, TBW=1`, `TEX0_1 = 0x0000_000C_8800_4640`, `TFX=1` Decal, `TCC=1`, `A=0x80`)**:
    - `v=0`: `(255,11,247) #FF0BF7`, `(14,251,15) #0EFB0F`, `(23,239,235) #17EFEB`, `(241,29,19) #F11D13`
    - `v=1`: `(14,255,15) #0EFF0F`, `(251,14,247) #FB0EF7`, `(247,19,29) #F7131D`, `(19,241,235) #13F1EB`
    - `v=2`: `(235,23,241) #EB17F1`, `(19,247,29) #13F71D`, `(251,15,14) #FB0F0E`, `(14,251,247) #0EFBF7`
    - `v=3`: `(29,241,19) #1DF113`, `(247,19,235) #F713EB`, `(15,247,251) #0FF7FB`, `(247,23,14) #F7170E`
  - **`4x4` `PSMT8` (`TBP0=0x0680, TBW=1`, `CBP=0x06C0` `CSM1` `PSMCT32` `CLD=1`, `TEX0_1 = 0x2000_D80C_8930_4680`)**:
    - CLUT entries: `0 = (253,15,31) #FD0F1F`, `1 = (0,255,0) #00FF00` *(index-interpolation trap!)*, `2 = (13,21,247) #0D15F7`, `3 = (243,245,19) #F3F513`.
    - Index rows: `v=0: [0,2,0,3]`, `v=1: [2,0,3,0]`, `v=2: [0,3,2,0]`, `v=3: [3,2,0,2]`.
- **Setup & Panels**:
  - Clear `[0..320, 0..240)` to `#10141C`. `TEXFLUSH 0`, `TEX1_1 = 0x0000_0FF0_0000_0021` (`LCM=1, MXL=0, MMAG=1(LINEAR), MMIN=0(NEAREST), K=-1.0`).
  - **Panel 1 `[16..80, 16..80)`**: `PSMCT32` + `CLAMP_1 = 0x0005` (`CLAMP`), `PRIM=0x0116`, `UV (0.0,0.0)->(4.0,4.0)` (`16 px/texel`, `u_fp = dx, v_fp = dy`).
  - **Panel 2 `[104..168, 16..80)`**: `PSMCT32` + `CLAMP_1 = 0x0000` (`REPEAT`), `PRIM=0x0116`, `UV (0.0,0.0)->(4.0,4.0)`.
  - **Panel 3 `[16..80, 104..168)`**: `PSMT8` CLUT + `CLAMP_1 = 0x0005` (`CLAMP`), `PRIM=0x0116`, `UV (0.0,0.0)->(4.0,4.0)`.
  - **Panel 4 `[104..168, 104..168)`**: `PSMT8` CLUT + `CLAMP_1 = 0x0000` (`REPEAT`), `PRIM=0x0116`, `UV (0.0,0.0)->(4.0,4.0)`.
  - **Panel 5 `[200..264, 16..80)`**: `PSMCT32` + `CLAMP_1 = 0x0005`, `PRIM=0x0016` (`ST/Q` `FST=0`), `S: 0.125 (0x3E000000) -> 0.625 (0x3F200000)`, `T: 0.125 -> 0.625`, `Q = 1.0` (`u_tex: 0.5 -> 2.5` over `64` px = `32 px/texel`, advancing `1/32` texel/px).
- **Frozen hand-derived pixel predictions (`9` pixels)**:
  | Pixel `(x, y)` | Panel / `(u, v)` / `(uf, vf)` | `ps2-gs` Combined `>> 8` Floor (`#RRGGBB`) | Combined `+128 >> 8` Round | Separable `>> 4` Floor | Separable `+8 >> 4` Round / Other Alt |
  |---|---|---|---|---|---|
  | `(24, 24)` | P1 `PSMCT32` center `(0.5, 0.5)` `(0,0)` | `#FF0BF7` | `#FF0BF7` | `#FF0BF7` | No `-0.5` texel shift: `#858483` (4-tap `50/50`) |
  | `(26, 24)` | P1 `(0.625, 0.5)` `(2, 0)` | `#E029DA` | `#E129DA` | `#E029DA` | `#E129DA` |
  | `(28, 24)` | P1 `(0.75, 0.5)` `(4, 0)` | `#C247BD` | `#C347BD` | `#C247BD` | `#C347BD` |
  | `(28, 28)` | P1 `(0.75, 0.75)` `(4, 4)` | `#A465A0` | `#A466A0` | `#A365A0` | `#A566A0` *(all 4 models distinct!)* |
  | `(26, 28)` | P1 `(0.625, 0.75)` `(2, 4)` | `#B356AE` | `#B457AF` | `#B256AE` | `#B457AF` |
  | `(16, 24)` / `(104, 24)` | P1 `CLAMP` vs P2 `REPEAT` edge `(0.0, 0.5)` (`u0=-1,u1=0,uf=8`) | `#FF0BF7` / `#F81485` | `#FF0BF7` / `#F81485` | `#FF0BF7` / `#F81485` | `CLAMP`/`REPEAT` swapped or unshifted |
  | `(32, 112)` | P3 `PSMT8` `(1.0, 0.5)` `(8,0)` idx `0`+`2` | `#85128B` | `#85128B` | `#85128B` | Index-interp trap (idx `1`): `#00FF00`! |
  | `(26, 116)` / `(104, 112)` | P3 `PSMT8` `(0.625,0.75)` / P4 `REPEAT` `(0.0,0.5)` | `#B21062` / `#F88219` | `#B21163` / `#F88219` | `#B21062` / `#F88219` | Sep `+8>>4`: `#B21163`; P4 `CLAMP`: `#FD0F1F` |
  | `(201, 16)` | P5 `ST/Q` `dx=1` `(0.53125, 0.5)` (`G-030` `12.4` quant) | `#FF0BF7` (`floor(u*16) -> uf=0`) | `#FF0BF7` | `#FF0BF7` | Float/8-bit `ST/Q` (`alpha=1/32`): `#F712EF` / `#F712F0` |

### 5. Probe `24` (`tests/gs_probes/24_probe_mipmap_lod.gsp`) — `LOD == 0.0` Boundary, `LCM=1` `K` Selection/Blending, `LCM=0` `ST/Q` (`G-031`, `G-032`)
- **Textures**:
  - **Texture A (Mip Chain, `PSMCT32`, `TBW=1`, `TEX0_1 = 0x0000_000C_CC00_4640`, `MIPTBP1_1 = 0x0000_0004_6C00_4680`, `CLAMP_1 = 0x0005`)**:
    - Level `0` (`8x8`, `TBP0=0x0640`): solid Red `(243, 19, 17, 0x80)` = `0x8011_13F3` (`#F31311`).
    - Level `1` (`4x4`, `TBP1=0x0680`): solid Green `(18, 244, 18, 0x80)` = `0x8012_F412` (`#12F412`).
    - Level `2` (`2x2`, `TBP2=0x06C0`): solid Blue `(17, 19, 243, 0x80)` = `0x80F3_1311` (`#1113F3`).
  - **Texture B (`4x4` Checkerboard, `PSMCT32`, `TBP0=0x0700, TBW=1`, `TEX0_1 = 0x0000_000C_8800_4700`, `CLAMP_1 = 0x0005`)**:
    - `(u+v)` even = Red `0x8020_20F0` (`#F02020`), `(u+v)` odd = Cyan `0x80F0_F020` (`#20F0F0`).
- **Setup & Rows** (background `#10141C`, `TEXFLUSH 0`):
  - **Row 1 (`y=[16..64)`, `LOD == 0.0` & `FST=1` `LCM=0` tests, `G-031`)**:
    - **Box 1A `[16..64, 16..64)`** (Tex B, `PRIM=0x0116`, `UV (0,0)->(3.0,3.0)` `16 px/texel`): `TEX1_1 = 0x0000_0000_0000_0021` (`LCM=1, MXL=0, MMAG=LINEAR(1), MMIN=NEAREST(0), K=0.0`).
    - **Box 1B `[72..120, 16..64)`** (Tex B, same `UV`): `TEX1_1 = 0x0000_0000_0000_00A9` (`LCM=1, MXL=2, MMAG=LINEAR(1), MMIN=NEAREST_MIPMAP_NEAREST(2), K=0.0`).
    - **Box 1C `[128..176, 16..64)`** *(Control proving `Bilinear (PS2)` is active!)* (Tex B, same `UV`): `TEX1_1 = 0x0000_0FFF_0000_0021` (`LCM=1, MXL=0, MMAG=LINEAR(1), MMIN=NEAREST(0), K=-0.0625`).
    - **Box 1D `[184..232, 16..64)`** (Tex A, `PRIM=0x0116`, `UV (0,0)->(8,8)`, `RGBAQ = 0x3F000000_80808080` `Q=0.5`): `TEX1_1 = 0x0000_0000_0000_0088` (`LCM=0, MXL=2, MMAG=0, MMIN=2, L=0, K=0.0`).
  - **Row 2 (`y=[80..112)`, Tex A, `LCM=1`, `MMIN=2 NEAREST_MIPMAP_NEAREST`, `MXL=2`, `PRIM=0x0116`, `UV (0,0)->(8,8)`)**:
    - **2A `[16..48)`** `K=0.5` (`TEX1_1 = 0x0000_0008_0000_0089`), **2B `[56..88)`** `K=1.0` (`0x0000_0010_0000_0089`), **2C `[96..128)`** `K=1.5` (`0x0000_0018_0000_0089`), **2D `[136..168)`** `K=2.0` (`0x0000_0020_0000_0089`).
  - **Row 3 (`y=[128..160)`, Tex A, `LCM=1`, `MMIN=3 NEAREST_MIPMAP_LINEAR`, `MXL=2`, `PRIM=0x0116`, `UV (0,0)->(8,8)`)**:
    - **3A `[16..48)`** `K=0.5` (`TEX1_1 = 0x0000_0008_0000_00C9`), **3B `[56..88)`** `K=1.0` (`0x0000_0010_0000_00C9`), **3C `[96..128)`** `K=1.5` (`0x0000_0018_0000_00C9`), **3D `[136..168)`** `K=2.0` (`0x0000_0020_0000_00C9`).
  - **Row 4 (`y=[176..208)`, Tex A, `LCM=0`, `MMIN=3 NEAREST_MIPMAP_LINEAR`, `MXL=2, L=0, K=0.0`, `TEX1_1 = 0x0000_0000_0000_00C8`)**:
    - Four `32x32` right triangles (`PRIM=0x0013`, `v0=(x,176), v1=(x+32,176), v2=(x,208)`, constant `Q`, `S=T=0.5*Q`): **4A `[16..48)`** `Q=1.0` (`0x3F800000`), **4B `[56..88)`** `Q=0.75` (`0x3F400000`, `LOD=log2(4/3)=0.415037`), **4C `[96..128)`** `Q=0.5` (`0x3F000000`), **4D `[136..168)`** `Q=0.25` (`0x3E800000`).
    - **4E `[176..208, 176..208)`** (`Sprite` `PRIM=0x0016`, `v0=(176,176)` `ST=(0,0) Q=1.0`, `v1=(208,208)` `ST=(0.5,0.5) Q=0.5`).
- **Frozen hand-derived pixel predictions (`11` pixels)**:
  | Pixel `(x, y)` | Box / Mode / `LOD` | `ps2-gs` Expected (`#RRGGBB`) | Alternative Models |
  |---|---|---|---|
  | `(30, 24)` | 1A `LOD == 0.0`, `MMAG=1, MMIN=0`, `(u=0.875, v=0.5)` (`G-031`) | `#F02020` (Option A: `LOD < 0 -> MMAG`, uses `MMIN=NEAREST`) | Option B (`LOD <= 0 -> MMAG`, uses `LINEAR` `uf=6`): `#A26E6E` |
  | `(86, 24)` | 1B `LOD == 0.0`, `MMAG=1, MMIN=2, MXL=2`, `(u=0.875, v=0.5)` | `#F02020` (Option A: `MMIN`) | Option B (`MMAG=LINEAR`): `#A26E6E` |
  | `(142, 24)` | 1C Control `K=-0.0625` (`LOD=-1/16 < 0`), `(u=0.875, v=0.5)` | `#A26E6E` (`MMAG=LINEAR`) | If PCSX2 `Texture Filtering` left on `Nearest`: `#F02020`! |
  | `(200, 32)` | 1D `FST=1 (UV)` + `LCM=0` with `RGBAQ.Q=0.5` (`G-031`) | `#F31311` (L0; `UV` uses `Q=1.0`) | If `UV` reads stale `RGBAQ.Q=0.5` (`LOD=1.0`): `#12F412` (L1) |
  | `(32, 96)` | 2A `LCM=1, K=0.5`, `MMIN=2` (`G-032` `floor` vs `round`) | `#F31311` (L0 `floor(0.5)=0`) | `round(0.5)=1`: `#12F412` (L1) |
  | `(112, 96)` | 2C `LCM=1, K=1.5`, `MMIN=2` (`G-032`) | `#12F412` (L1 `floor(1.5)=1`) | `round(1.5)=2`: `#1113F3` (L2) |
  | `(32, 144)` / `(112, 144)` | 3A `K=0.5` / 3C `K=1.5`, `MMIN=3` (`lf=8/16`, `>>4` floor) | `#828311` / `#118382` | `+8 >> 4` half-up round: `#838412` / `#128483` |
  | `(24, 184)` / `(104, 184)` / `(144, 184)` | 4A `Q=1.0` / 4C `Q=0.5` / 4D `Q=0.25` (`LCM=0`) | `#F31311` / `#12F412` / `#1113F3` | If mipmapping `off` in PCSX2: all `#F31311`! |
  | `(64, 184)` | 4B `LCM=0, Q=0.75` (`LOD=0.415037`), `MMIN=3` (`G-032` 4-bit `lf`) | `#9E6711` (4-bit floor `lf=6/16`) | 4-bit round `lf=7/16`: `#907511`; 8-bit `106/256` or float floor: `#957011`; float round: `#967011` |
  | `(192, 192)` | 4E `Sprite` `ST/Q` `LCM=0` (`Q0=1.0, Q1=0.5`, `G-031`) | `#12F412` (L1 from `v1.q=0.5`) | `v0.q=1.0` or fixed `Q=1.0`: `#F31311`; interpolated `Q=0.75`: `#9E6711`/`#957011` |
  | `(72, 96)` / `(152, 96)` | 2B `K=1.0` / 2D `K=2.0`, `MMIN=2` (exact integer anchors) | `#12F412` / `#1113F3` | If mipmapping disabled or `MIPTBP1` misread: `#F31311` |

---

## Phase 4 Vulkan 1.1 Hardware GS Notes (`G-038`, `G-039`, `G-040`)

- **`G-038` (`D32_SFLOAT` vs 32-Bit Integer `PSMZ32` Precision & Exact-Tie Seams — Known Vulkan 1.1 Limitation)**:
  - Vulkan 1.1 mandates `VK_FORMAT_D32_SFLOAT` (24-bit mantissa) rather than 32-bit unsigned integer depth (`PSMZ32`). Dividing masked GS integer Z by `2^32` shifts the IEEE-754 exponent cleanly with zero rounding error across all 24-bit Z values (`0..=16_777_215`) and strict monotonicity across `u32`, preserving hardware early-Z culling.
  - Known edge effects vs SW GS integer Z: (1) `PSMZ32` values `> 2^24` share adjacent 24-bit mantissa buckets, and (2) exact mathematical non-integer crossing ties between sloping triangles (such as `x = 160` in `tests/gs_render/07_ztest_overlap.gsp`, where `Z_A = Z_B = 517 + 6/7`) can break opposite ways by 1 ULP under hardware float barycentric interpolation vs SW integer truncation (`517 >= 517`).
- **`G-039` (RETIRED in Phase 4 Step 3 — Sub-Byte `FBMSK`, `PSMCT16` Target Blending, & Full PS2 Fragment Pipeline)**:
  - Phase 4 Step 3 retired the Steps 1–2 scope boundary: arbitrary bitwise `FRAME.FBMSK` (including `0x8000_00FF` on `09_fbmsk_psm16_24_adc.gsp` `FBP=2`), `PSMCT16` 5551 quantization + `DTHE`/`DIMX` + `FBA` + `DATE`, `ATE`/`AFAIL` 0/1/2-pass splitting, `FOG`/`FGE`/`FOGCOL`, `SCANMSK`, and full `ABE`/`PABE`/`ALPHA_1/2`/`COLCLAMP` are now implemented on Vulkan 1.1 with literal **`0` diff pixels** on `17`–`20` and all 3 secondary `PSMCT16` surfaces (`09` `FBP=2`, `18` `FBP=16`, `19` `FBP=16`).
- **`G-040` (Vulkan 1.1 Hardware `LINE_LIST` Diamond-Exit Ties & `DualSrcFast` UNORM Rounding)**:
  - **Diagonal `LINE_LIST` diamond-exit ties:** Axis-aligned `Line`/`LineStrip` primitives (`ix0 == ix1` or `iy0 == iy1`) expand into exact 1-pixel quads, while diagonal lines submit as `VK_PRIMITIVE_TOPOLOGY_LINE_LIST` through pixel centers (`+0.5`). On exact half-pixel tie steps (`2 * t * dy == dx`), GPU diamond-exit tie-breaking can shift 1 pixel relative to SW `coverage.rs` `(2 * t * dy + dx) / (2 * dx)`. On retail `SCPH-39001` `OSDSYS` (`143,360` px), this accounts for all `7` pixels with delta `> 2` (on the 4 glowing orb trails), while `99.98%` (`143,329/143,360`, `MAE = 0.001195`) match SW bit-exact.
  - **`DualSrcFast` vs `ExactFeedback` (27 canonical `(A, B, D) ∈ {Cs(0), Cd(1), 0(2)}^3` equations with `C ∈ {As(0), FIX(2)}`, `COLCLAMP = 1`, `PABE = 0`, `DTHE = 0`, 32/24-bit target):**
    Verified against the SW GS integer `>> 7` oracle (`fragment::apply_alpha_blend` + `apply_dither_and_colclamp`) by both the 67.6M-case CPU 8-bit UNORM ROP sweep (`geometry.rs`) and the real-GPU 256×256 RTX 5070 Vulkan sweep (`vulkan/mod.rs`), with integer-quantized `col0` in `DUAL_SRC_FOOTER_TEMPLATE` eliminating 8-bit UNORM ROP double-rounding `2`-LSB drift:
    - **8 `DualSrcFast` equations (`<= 1 LSB` for `0 < C < 0x80`, `0 LSB` for `C ∈ {0x00, 0x80}`; requires `C <= 0x80`):**
      - `(0, 1, 1)` `((Cs - Cd) * C >> 7) + Cd` (`AddOneInvSrc1A`, `CsFloatScaled` — standard `SrcOver`)
      - `(1, 0, 0)` `((Cd - Cs) * C >> 7) + Cs` (`AddOneSrc1A`, `CsInvScaled`)
      - `(1, 2, 0)` `(Cd * C >> 7) + Cs` (`AddOneSrc1A`, `CsUnscaled`)
      - `(1, 2, 2)` `Cd * C >> 7` (`AddOneSrc1A`, `ZeroSrc`)
      - `(2, 1, 0)` `Cs - (Cd * C >> 7)` (`SubOneSrc1A`, `CsUnscaled`)
      - `(2, 1, 1)` `Cd - (Cd * C >> 7)` (`AddOneInvSrc1A`, `ZeroSrc`)
      - `(0, 1, 2)` `(Cs - Cd) * C >> 7` (`SubOneSrc1A`, `CsFloatScaled`)
      - `(1, 0, 2)` `(Cd - Cs) * C >> 7` (`RevSubOneSrc1A`, `CsFloatScaled`)
    - **16 exact `0 LSB` hardware-path equations (exact for ALL `C ∈ 0x00..=0xFF`, including `C ∈ {0xC0, 0xFF}`):**
      - 9 degenerate `A == B` (`result = D`): `(0,0,0)`, `(0,0,1)`, `(0,0,2)`, `(1,1,0)`, `(1,1,1)`, `(1,1,2)`, `(2,2,0)`, `(2,2,1)`, `(2,2,2)` (`None` / `ForceZeroRgb` / `mask_rgb_writes`)
      - 4 zero-`Cd` `ShaderOnly` (exact signed `i32` in shader): `(0,2,0)`, `(0,2,2)`, `(2,0,0)`, `(2,0,2)`
      - 1 clamped-to-zero `ForceZeroRgb`: `(2,1,2)` (`(-Cd * C >> 7) -> 0` under `COLCLAMP = 1`)
      - 2 integer-precomputed Vulkan 1.0 `ONE, ONE` (`CsIntScaled`): `(0,2,1)` `(Cs * C >> 7) + Cd` (`AddOneOne`) and `(2,0,1)` `Cd - ((Cs * C + 127) >> 7)` (`RevSubOneOne`)
    - **3 always-`ExactFeedback` equations (`> 1.0` UNORM coefficients even when `C <= 0x80`):** `(1, 2, 1)`, `(0, 1, 0)`, `(1, 0, 1)`.
    - On all 22 `tests/gs_render/*.gsp` fixtures and on retail `SCPH-39001` `OSDSYS`, `DualSrcFast` produces **0** extra pixel differences vs `ExactFeedback`.

---

## Pre-Registered DMAC `D2` (`GIF`) Source-Chain `TTE = 1` Probe Prediction (`H-DMAC-GIF-TTE-01`, frozen pre-measurement)

Written and committed **alone** before modifying `crates/ps2-core/src/bus/dmac.rs` or emitting/running any black-box probe ELF (`320x240` `PSMCT32`, `FBP=0, FBW=5`, `PRMODECONT = 1`, `XYOFFSET_1 = (2048.0, 2048.0)`, `SCISSOR_1 = [0..319, 0..239]`, `ZMSK = 1`, `TEST_1 = 0x0003_0000`).

- **Hypothesis `H-DMAC-GIF-TTE-01` (`GUESS` — hardware unconfirmed; matches `Play!` BSD-2 `Source/ee/GIF.cpp` L494–498 only)**:
  - **Primary-source conflict (`FETCHED`)**:
    - `local/ps2tek/index.html` (`#dmacio` L1559, `#dmacchainmode` L1706–1709): states generically that when `Dn_CHCR.TTE == 1` in source-chain mode, DMAtag bits `64..127` are transferred before `QWC`, without stating a `D2`-specific exception.
    - `Play!` (`BSD-2-Clause`, commit `1f272327`, `Source/ee/Dmac_Channel.cpp` L360–366 & `Source/ee/GIF.cpp` L494–498): `CGIF::ReceiveDMA` skips the entire 16-byte DMAtag (`if (tagIncluded) { address += 0x10; size -= 1; }`), transferring **0 bytes** of the DMAtag to `GIF` `PATH3` (which consumes strictly 128-bit QWCs, unlike 32-bit `VIF0`/`VIF1` streams).
    - Retail `scph10000.bin` `rom0:PS2LOGO` (`EE PC = 0x0020_7230`) kicks `D2_CHCR = 0x0000_0145` (`DIR=1, MOD=1 [Chain], TTE=1, STR=1`).
- **Probe Design (to be emitted as a standalone no-syscall R5900 ELF)**:
  - Submit a 2-tag `D2` Source Chain (`D2_CHCR = 0x0000_0145`, `DIR=1, MOD=1, TTE=1, STR=1`, `D2_QWC = 0`):
    1. **Tag 0 (`CNT`, `ID=1`, `QWC=4`)**:
       - Bits `0..63`: `0x0000_0000_1000_0004` (`ID=CNT`, `QWC=4`).
       - **Bits `64..127` (non-zero sentinel)**: `0xDEAD_BEEF_CAFE_BABE` (if transferred as a 64-bit half-QWC or zero-extended 128-bit QWC before `QWC`, it shifts/corrupts `GIFtag` framing and either drops the clear/sprite or draws with garbage `NLOOP`/`FLG`/`REGS`!).
       - Followed by 4 QWCs (`GIFtag(NLOOP=3, EOP=0, FLG=PACKED, NREG=1, REGS=A+D)` + `FRAME_1`, `XYOFFSET_1`, `SCISSOR_1`).
    2. **Tag 1 (`END`, `ID=7`, `QWC=9`)**:
       - Bits `0..63`: `0x0000_0000_7000_0009` (`ID=END`, `QWC=9`).
       - **Bits `64..127` (non-zero sentinel)**: `0x1122_3344_5566_7788`.
       - Followed by 9 QWCs drawing a solid dark-blue background `[0..320, 0..240)` (`#102030`, `A=0x80`) and a centered `120x80` bright-green sprite `[100..220, 80..160)` (`#20E040`, `A=0x80`) with `EOP=1`.
- **Frozen Hand-Derived Pixel Predictions (`4` pixels)**:
  | Pixel `(x, y)` | Region | Model A (`H-DMAC-GIF-TTE-01`: `D2` ignores `TTE=1` bits `64..127`, matches `Play!`) | Model B (`D2` transfers bits `64..127` before `QWC`, shifting/corrupting GIFtag) |
  |---|---|---|---|
  | `(10, 10)` | Background | `0x8030_2010` (`#102030`) | `#000000` (uninitialized) or corrupted `GIFtag` / hang |
  | `(160, 120)` | Sprite interior | `0x8040_E020` (`#20E040`) | `#000000` or wrong color / missing sprite |
  | `(99, 120)` | 1 px left of sprite | `0x8030_2010` (`#102030`) | `#000000` or shifted geometry |
  | `(220, 120)` | 1 px right of sprite (half-open) | `0x8030_2010` (`#102030`) | `#000000` or shifted geometry |

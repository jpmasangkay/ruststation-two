# Performance Targets & Reference Devices (`docs/PERFORMANCE_TARGETS.md`)

> **Current Phase Scope (Phase 4 COMPLETE WITH KNOWN GATE DEVIATIONS — `tag: phase4-done`):** All of Phase 3a/3b (`EE`/`IOP`/`VU0`/`VU1` x86-64 JITs + 4 GiB OS Fastmem + Thread-2 `MTVU`) and **Phase 4 Steps 1–4d (Thread-3 `MTGS` over `#[repr(align(64))]` SPSC rings with `loom 0.7` Dekker model checks, full Vulkan 1.1 `ash` HW GS with `8 KiB` epoch-tagged `GsTextureCache` + GPU `PSMCT24` `TEXA` & page-wrapped `rt_copy` + single-command-buffer frame batching + Step 4d bidirectional `edram <-> DepthTarget` sync / Z-clear-via-color-alias / Depth-as-Texture Stage 1 / `G-038` telemetry, verified Dual-Source Blending + bbox-tracked destination feedback, zero-readback GPU Channel Shuffles, Vulkan PCRTC scanout, LunarG Vulkan SDK `1.4.363.0` sync-validation `0` errors/warnings, `.gs[.zst]` dump recording & `--bench-replay` / `--blend-sweep` / `--list-gpus` / `--gpu-index` with hardware GPU timestamps + separate `vkQueueSubmit`/`vkWaitForFences` telemetry, opt-in `--fast-boot`, cycle-exact idle-poll fast-forward, sub-granule exact-range SMC filtering, header-validated atomic `VkPipelineCache` disk persistence, `(b2)` fractional carry-remainder EE cycle-rate scaler `50%–300%`, clean-room three-tier runtime `GameDb` TOML loader, and BIOS-free Tier A dual-GPU Vulkan + CPU JIT baseline)** are complete. Explicit Blueprint §10 gate deviations (`10` heaviest games at `3x` 60 FPS, `1x–4x` upscaling, *Persona 4* gameplay past `0x0046_8D38`, **unverified Tier A real-time EE throughput** [`154.91 EE Mcycles/s` = `0.53x` of `294.912 MHz`], **unverified Tier A steady-state GPU headroom** pending end-to-end `frame_total` P50/P99 excluding warmup/setup & cold pipeline compile, and untested AMD GPUs) are tracked in `docs/ROADMAP_STATUS.md` for Phase 5. Measurements below cover **headless `ps2-autotest --bench`, `--bench-mtvu`, `--bench-mtgs`, `--bench-browser`, `ps2-gs-runner --bench-replay`, `--blend-sweep`, and 4-BIOS Vulkan `OSDSYS`**.

---

## Target Cadence & Measurement Rules ([PS2_BLUEPRINT.md](PS2_BLUEPRINT.md) §10–11)

- **Full-speed wall-clock targets:**
  - **NTSC:** `59.94 Hz` (`<= 16.68 ms` frame budget; blueprint targets `P99 < 16.67 ms` for Phase 4 full-speed desktop hardware rendering).
  - **PAL:** `50.00 Hz` (`<= 20.00 ms` frame budget).
- **Percentile discipline:** Always report frame-time percentiles (**`P50` median**, **`P99`**, and **`P99.9` worst-spike**) alongside wall-clock speed %, rather than average FPS alone.
- **Deterministic inputs:** Measure interpreter throughput on reproducible `ps2autotests` suites today, and measure future GS/full-game benchmarks on fixed `.gs` dumps or deterministic in-game save states + recorded input traces (never cold disc boots).

---

## Reference devices

| Tier / Role           | Device & OS                                                                                                                                                                                                                                                 | Performance Goal                                                                                                                         | Status / Label                                                                                                                                                                |
| :-------------------- | :---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | :--------------------------------------------------------------------------------------------------------------------------------------- | :---------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Developer machine** | AMD Ryzen 9 8945HX with Radeon Graphics (`16C / 32T`, OS-reported `MaxClockSpeed: 2501 MHz`), `31.8 GiB` RAM (`34,142,187,520` bytes), NVIDIA GeForce RTX 5070 Laptop GPU (`8151 MiB`, driver `616.92`), Microsoft Windows 11 Home (`10.0.26300`, `64-bit`) | **Measured baseline only** (development & regression reference; **not** a minimum spec target)                                           | **Measured** (Phase 1–4 interpreter, EE/IOP/VU JIT, MTVU, MTGS Vulkan, & 4-BIOS `OSDSYS` baselines below; heavy commercial-game `3x` gate not yet measured)                  |
| **Tier A**            | Asus laptop: Intel Core i7-8750H (`6C / 12T`), NVIDIA GTX 1050 Ti `4 GB` + Intel UHD Graphics 630, `8 GB` DDR4, Windows                                                                                                                                     | **Heavy games at native resolution (`1x`) at full speed** (`59.94 Hz` NTSC / `50.00 Hz` PAL)                                             | **BIOS-free Phase 4 baseline measured (M10)** (CPU JIT `154.91 EE Mcycles/s` [`0.53x` — **NOT verified for real-time EE**]; GTX 1050 Ti & UHD 630 cold `bench_synth` + `--blend-sweep` PASS, steady-state GPU headroom & heavy `1x` games remain **unverified**) |
| **Tier B**            | Raspberry Pi 5 (`ARM64` Linux SBC; Blueprint §6 notes BCM2712 `4x Cortex-A76 @ 2.4 GHz`)                                                                                                                                                                    | **Light/medium games; heavy best-effort** (e.g., native `1x`, with `75%` EE cycle rate / minimal blending fallback if needed in Phase 6) | **Unverified target** (Phase 6 `ARM64` JIT)                                                                                                                                   |
| **Tier C**            | Raspberry Pi 4 (`ARM64` Linux SBC)                                                                                                                                                                                                                          | **Stretch** (exploratory / lightweight homebrew only; full-speed commercial games not guaranteed)                                        | **Unverified stretch goal**                                                                                                                                                   |

### Tier A Notes (Asus laptop: i7-8750H / GTX 1050 Ti 4 GB / 8 GB DDR4 / Windows)

- **Label:** Treat heavy games at `1x` native resolution at full speed on Tier A as an **unverified aspiration until measured** with actual interpreter, JIT, and GPU benchmarks on that hardware.
- **Laptop thermals:**
  - Always **benchmark plugged in** to AC power and record the active Windows power mode/plan (plus any OEM fan/performance mode).
  - Run multi-iteration passes (`ps2-autotest --bench` runs `3` passes by default) and **record whether the laptop thermally throttles** (e.g., noticeable slowdown from `Run 1` to `Run 3` or sustained CPU clock drop under load).
- **GPU API support to verify (do not assume):**
  - When Phase 4 (**Vulkan 1.1 (`ash`) primary HW GS + SW GS fallback** behind a static backend enum; raw Metal / D3D11.1 / D3D12 left as optional future phases) is built, **verify actual Vulkan 1.1 device/driver feature support** on the target Windows GTX 1050 Ti driver (`4 GB` VRAM) rather than assuming feature availability — specifically `dualSrcBlend`, runtime-probed interlock/barrier extensions (`VK_EXT_fragment_shader_interlock`, never assuming ROV/interlock speed on Pascal/Tier A) for recursive blending/`DATE`/`FBMASK`/`COLCLIP`, and VRAM footprint inside `4 GB`.
- **Memory headroom (`8 GB` DDR4):** Track host memory consumption across fastmem backing, texture cache staging, shader pipelines, and Windows OS overhead.

---

## Measured Milestone M10 — Tier A Laptop BIOS-Free Multi-Vendor GPU & CPU JIT Verification (Phase 4 Closeout, `phase4-done`)

Captured on the Tier A Windows laptop using strictly BIOS-free artifacts (`bench_synth.gs.zst`, `ps2-gs-runner --blend-sweep`, and `ps2-autotest --bench --jit` over `ps2autotests`; no BIOS or retail disc files copied to Tier A).

- **Environment & metadata caveats:**
  - The capture output did **not** record the exact CPU model string, AC power state, Windows power mode/plan, or thermal/clock telemetry; across the `3` CPU JIT runs, EE throughput remained stable at `154.41–155.93 EE Mcycles/s` (`< 1%` spread, no visible throttling).
  - Both Tier A GPU `bench_synth.gs.zst` runs executed with a **cold pipeline cache** (`disk_cache_hit=false (0B)` across `7` pipelines) and `wall` includes all `16` warmup frames, setup, and cold shader compilation.
  - AMD GPUs remain untested; Optimus dGPU-to-iGPU present latency is not yet measured (headless replay; live Vulkan swapchain lands in Phase 5).

### M10.1 — Multi-Vendor Vulkan GPU Verification (`bench_synth.gs.zst` & `--blend-sweep --backend vulkan`)

| GPU (Index / Vendor / Driver) | Capabilities | `bench_synth` `wall` (`wall / 120`) | `cpu_submit` `P50` / `P99` (`104` meas f) | `gpu_ts` `P50` / `P99` (`104` meas f) | `vk_submits` (`/f`) | `vkQueueSubmit` / `vkWaitForFences` (`/sub`) | `cpu_rb` / `z32_lossy` / Cache | `--blend-sweep` (`24` eq / `264` cases, `11` weights) |
|:---|:---|---:|---:|---:|---:|---:|:---|:---|
| **GPU 0 (Tier A): NVIDIA GeForce GTX 1050 Ti** (`0x10DE:0x1C8C`, Discrete, Vulkan `1.4.312`, `4218 MiB`) | `dual_src=true`, `indep_blend=true`, `pixel_interlock=true`, `gpu_ts=true` | `931.2 ms` (**`7.76 ms/f`** incl. warmup/setup/cold compile) | `3.511` / `3.764 ms` | `2.067` / `2.163 ms` | `104` (`1.00/f`) | `65.4 us` / `2321.1 us` | `cpu_rb=0` (`tex_rt=0 depth_tex=0`), `z32_lossy=0`, `pipelines=7`, **`disk_cache_hit=false (0B)`** | `overall_max |hw - sw| = 1`, `total_gt1 = 0`, **`PASS`** |
| **GPU 1 (Tier A): Intel(R) UHD Graphics 630** (`0x8086:0x3E9B`, Integrated, Vulkan `1.2.205`, `6069 MiB`) | `dual_src=true`, `indep_blend=true`, `pixel_interlock=true`, `gpu_ts=true` | `2174.2 ms` (**`18.12 ms/f`** incl. warmup/setup/cold compile) | `10.091` / `11.889 ms` | `8.659` / `10.137 ms` | `104` (`1.00/f`) | `25.7 us` / `9171.4 us` | `cpu_rb=0` (`tex_rt=0 depth_tex=0`), `z32_lossy=0`, `pipelines=7`, **`disk_cache_hit=false (0B)`** | `overall_max |hw - sw| = 1`, `total_gt1 = 0`, **`PASS`** |
| *Dev Ref (Step 4d `754ec97`): NVIDIA GeForce RTX 5070 Laptop GPU* (`0x10DE:0x2D58`, Discrete, Vulkan `1.4.357`, `7891 MiB`) | `dual_src=true`, `indep_blend=true`, `pixel_interlock=true`, `gpu_ts=true` | `169.6 ms` (`1.41 ms/f`, warm cache) | `1.273` / `1.798 ms` | `0.562` / `0.590 ms` | `104` (`1.00/f`) | `24.7 us` / `632.2 us` | `cpu_rb=0` (`tex_rt=0 depth_tex=0`), `z32_lossy=0`, `pipelines=7`, `disk_cache_hit=true (1064357B)` | `overall_max |hw - sw| = 1`, `total_gt1 = 0`, **`PASS`** |

- **Telemetry parity on Tier A GTX 1050 Ti (`bench_synth.gs.zst`):** `rp = 8529`, `rt_copy = 5304`, `shuffles = 706`, `exact_feedback = 2450`, `cpu_rb = 0 [tex_rt=0 depth_tex=0]`, `z32_lossy = 0` — identical to the developer machine.
- **Unverified steady-state GPU headroom caveat:** `cpu_submit` measures only the Vulkan submit/wait window (not full frame decode/replay time), while `wall / 120` (`7.76 ms/f` on GTX 1050 Ti; `18.12 ms/f` on Intel UHD 630) conflates steady-state frames with `16` warmup frames, setup, and cold compilation of `7` pipelines (`disk_cache_hit=false (0B)`). Consequently, **neither steady-state headroom on the GTX 1050 Ti nor whether the Intel UHD 630 clears `16.67 ms` is proven yet**; both require adding end-to-end `frame_total` `P50`/`P99` (excluding warmup/setup) and rerunning with a warm pipeline cache (`disk_cache_hit=true`) in early Phase 5.

### M10.2 — Tier A CPU JIT Baseline (`ps2autotests`, `52` Suites, `AVX2+FMA`, `fastmem=on, fpu=exact`, `3` Runs)

- **Correctness:** `51/52 PASSED`, `1 DEFERRED` (`vu/lower/efu.elf`), `0 FAILED`.
- **Throughput (`3` runs; CPU model / AC / power mode / thermals not recorded):**
  - **EE Median:** **`0.741 s` (`154.91 EE Mcycles/s`, `0.53x` of `294.912 MHz`)** — range `154.41–155.93 EE Mcycles/s` (no visible throttling); Phase 1: `171.41 EE Mcycles/s`, Phase 2a: `125.39 EE Mcycles/s`.
  - **IOP Median:** `22.768 ms` (`1.35 IOP Mcycles/s`, dominated by 7× per-suite slab setup over `30,724` IOP cycles).
  - **Wall Median:** `0.763 s`.
- **Tier A Real-Time EE Risk Assessment (**NOT verified for real-time EE**):**
  - Compared against the developer machine's Ryzen 9 8945HX (`292.29 EE Mcycles/s` post-4c.1 M9.3), Tier A is **`~1.88x` slower** on `ps2autotests` (`154.91` vs `292.29 EE Mcycles/s`, a `5.56x` speedup over Tier A's `27.87 Mcycles/s` interpreter baseline).
  - Applying a rough proportional scaling from the developer machine's `1.35x–1.73x` idle BIOS Browser puts Tier A at **`~0.7–0.9x` — strictly an unverified estimate** (and `ps2autotests` runs `fpu=exact` across `45` short ELFs that amplify cold-JIT compilation overhead, so sustained commercial-game loops may run either faster or slower).
  - **Tier A EE throughput is flagged as the #1 Phase 5 performance risk**; early Phase 5 adds a BIOS-free sustained EE kernel benchmark (ALU, MMI/SIMD, COP1, VU1 microprogram, MMIO polling, memory streaming) via synthetic ELFs to measure steady-state Tier A EE throughput directly.

---

## Measured Milestone M9 — Developer Machine (Phase 4 Step 4b.5 `7de1937..893e190`: Submit Batching, `tex_rt` `F1`/`F2`/`D1`, Idle-Poll Fast-Forward, & Exact-Range SMC)

Measured after **Phase 4 Step 4b.5** (`7de1937` Vulkan single-command-buffer per-frame submit batching, `d3118fb` GPU fast-copy `PSMCT24` `TEXA` expansion + bounded `64×32` page-wrapped `Tex-in-RT` copies, `24b6804` cycle-exact idle-poll fast-forward on whitelisted event-driven MMIO registers + `--no-idle-skip`, `893e190` sub-granule exact-range SMC filtering) on the developer machine (`Ryzen 9 8945HX`, `NVIDIA GeForce RTX 5070 Laptop GPU`, Vulkan `1.4.357`, warm `VkPipelineCache` `1,041,904 B`, tracing OFF; `VK_LAYER_KHRONOS_validation` not installed on dev machine):

### M9.1 — 4-BIOS `--bench-browser` Before (4b.4 M8 `b121107`) vs After (4b.5 `893e190`) (`VBlank 400 -> 640`, `240` frames, `--jit --mtvu --mtgs --vulkan`)

- **Command:** `.\target\release\ps2-autotest.exe --bench-browser --boot-bios <BIOS> --jit --mtvu --mtgs --vulkan`
- **Percentile rule:** `N = 240` frames (`>= 100` -> `P50` & `P99` reported; `< 1000` -> `P99.9 = n/a`).

| BIOS (`ROMVER`, Mode) | Before Wall / RT (4b.4) | After Wall / RT (4b.5) | Speedup | `P50` / `P99` (After) | `T1` `ee_exec` | `T1` `mtgs_wait` | `T3` `vulkan` | `cpu_rb` (`fmt`/`dim`) | `rt_copy` / `rp` | `vk_submits` (`/f`) | `vkQueueSubmit` / `vkWaitForFences` | `gpu_ts` (`/f`) | `ee_inv` (`smc_fm` [`false`]/`bus`) | `idle_skip` cyc |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `scph10000` (`0100JC20000117`, NTSC) | `12.501 s` (`0.32x`) | **`2.970 s`** (**`1.35x`**) | **`4.21x`** | **`12.347`** / **`14.218 ms`** | `2,192.5 ms` (`73.8%`) | **`0.4 ms`** (`0.0%`) | `791.8 ms` | `480` (`0`/`480`) | `2,880` / `8,152` | **`720`** (`3.00/f`) | `21.07` / `179.72 ms` | `104.69 ms` (`0.436 ms/f`) | **`0`** [`5,719`] / `9` | **`948,239,313`** |
| `SCPH-39001` (`0160AC20020207`, NTSC) | `6.521 s` (`0.61x`) | **`2.394 s`** (**`1.67x`**) | **`2.72x`** | **`9.903`** / **`12.364 ms`** | `1,673.7 ms` (`69.9%`) | **`0.8 ms`** (`0.0%`) | `783.4 ms` | `480` (`0`/`480`) | `2,880` / `7,440` | **`720`** (`3.00/f`) | `18.29` / `176.65 ms` | `102.59 ms` (`0.427 ms/f`) | **`0`** [`11,005`] / `74` | `0` |
| `SCPH-70004` (`0200EC20040614`, PAL) | `6.871 s` (`0.70x`) | **`2.775 s`** (**`1.73x`**) | **`2.48x`** | **`11.517`** / **`14.047 ms`** | `1,922.0 ms` (`69.3%`) | **`0.3 ms`** (`0.0%`) | `869.6 ms` | `480` (`0`/`480`) | `2,880` / `7,440` | **`720`** (`3.00/f`) | `19.49` / `198.42 ms` | `102.17 ms` (`0.426 ms/f`) | **`0`** [`12,286`] / `90` | `0` |
| `SCPH-70012` (`0200AC20040614`, NTSC) | `6.539 s` (`0.61x`) | **`2.492 s`** (**`1.61x`**) | **`2.62x`** | **`10.334`** / **`12.407 ms`** | `1,758.1 ms` (`70.5%`) | **`0.9 ms`** (`0.0%`) | `894.4 ms` | `480` (`0`/`480`) | `2,880` / `7,440` | **`720`** (`3.00/f`) | `18.17` / `274.12 ms` | `93.13 ms` (`0.388 ms/f`) | **`0`** [`12,381`] / `89` | `0` |

- **Post-Commit-2 (`d3118fb`) checkpoint on `SCPH-39001` (prior to Commits 3–4):** `wall=2.451 s` (`ee_mhz=481.65`, **`rt=1.63x`**), `P50=10.088 ms / P99=12.314 ms`, `mtgs_wait=0.32 ms (0.0%)`, `cpu_rb=480 (fmt=0, dim=480)`, `rt_copy=2,880`, `vk_submits=720 (3.00/f)`, `smc_fm=953`.
- **Net Step 4b.5 Gains (vs M8):**
  - **All 4 BIOSes now exceed `1.0x` real-time (`1.35x–1.73x` RT)** with `P99` `12.36–14.22 ms` (`< 16.67 ms` NTSC / `20.00 ms` PAL budget) and **`mtgs_wait = 0.0%` (`0.3–0.9 ms`)** across all 4 families!
  - **`tex_rt` readbacks dropped `-81.0%` (`2,520 -> 480`, `fmt = 1,560 -> 0`, `dim = 960 -> 480`)**, `rt_copy` rose `1,200 -> 2,880`, `vk_submits` dropped **`-88.2%` to `-89.5%`** (`25.50–28.47/f -> 3.00/f`: `480` `readback` + `240` `frame_end`, `0` `flush`), and `T3_vulkan` dropped **`-75.3%` to `-78.5%`** (`3.62–3.94 s -> 0.78–0.89 s`).
  - **`scph10000` `ee_exec` dropped `-81.2%` (`11.64 s -> 2.19 s`, `0.32x -> 1.35x` RT)** by fast-forwarding `948,239,313` idle-poll cycles (`80.3%` of `1,180.6M` EE cycles) with **100% bit-exact 30-VBlank parity** against `--no-idle-skip` (`ee_cycles=309,491,100`, `iop_cycles=38,686,368`, `EE PC=0x005189AC`, `COP0.Count=309,491,084`, `IOP PC=0x0000AE94`, `non_black_px=55,199`, `gs_writes=368,698`; `idle_skip=69,279,385` vs `0`).
  - **Sub-granule exact-range SMC eliminated `100%` of false `0x0008_1F00` kernel-trampoline invalidations (`smc_fm: 947–958 -> 0` on 4/4 BIOSes**, absorbing `5,719–12,381` non-overlapping same-granule hits) and cut settled `jit_new` EE compilations by a further `-35%` to `-76%` (`2,659–4,629 -> 1,125–2,719`).

### M9.2 — Offline Vulkan Replay Before (4b.4 M8) vs After (4b.5) (`ps2-gs-runner --bench-replay --backend vulkan --warmup-frames 16`)

| Dump (Origin) | Stage | `cpu_submit` `P50` / `P99` | `gpu_ts` `P50` / `P99` | `vk_submits` (`/f`) | `vkQueueSubmit` (`/f`, `/sub`) | `vkWaitForFences` (`/f`, `/sub`) | Submit Reasons (`rb`/`fb`/`up`/`fe`/`fl`) | `cpu_rb` / `rt_copy` |
|:---|:---|---:|---:|---:|---:|---:|---:|---:|
| `local/bench_synth.gs.zst` (**BIOS-free**, `104` meas f) | Before (4b.4) | `4.211` / `6.141 ms` | `0.656` / `0.689 ms` | `6,053` (`58.20/f`) | `74.05 ms` (`0.712 ms/f`, `12.2 us`) | `288.27 ms` (`2.772 ms/f`, `47.6 us`) | `0`/`579`/`0`/`104`/`5,370` | `0` / `5,304` |
| `local/bench_synth.gs.zst` (**BIOS-free**, `104` meas f) | **After (4b.5)** | **`1.122`** / **`1.661 ms`** | **`0.582`** / **`0.611 ms`** | **`104` (`1.00/f`)** | **`2.72 ms`** (`0.026 ms/f`, `26.1 us`) | **`67.97 ms`** (`0.654 ms/f`, `653.6 us`) | **`0`/`0`/`0`/`104`/`0`** | **`0`** / `5,304` |
| `local/osdsys_39001.gs.zst` (**dev-only**, `57` meas f) | Before (4b.4) | `15.494 ms` / `n/a` | `0.139 ms` / `n/a` | `572` (`10.04/f`) | `12.77 ms` (`0.224 ms/f`, `22.3 us`) | `88.63 ms` (`1.555 ms/f`, `154.9 us`) | `227`/`252`/`5`/`30`/`58` | `227` / `140` |
| `local/osdsys_39001.gs.zst` (**dev-only**, `57` meas f) | **After (4b.5)** | **`1.750 ms`** / `n/a` | **`0.060 ms`** / `n/a` | **`31` (`0.54/f`)** | **`1.01 ms`** (`0.018 ms/f`, `32.5 us`) | **`33.51 ms`** (`0.588 ms/f`, `1081.0 us`) | **`1`/`0`/`0`/`30`/`0`** | **`1`** / `479` |

- **Measured Root-Cause Split & Pending Tier A Verification:**
  - Pre-4b.5 OSD2 `T3_vulkan` time was **`~78%` `tex_rt` CPU swizzle/decode** (`2,520` readbacks) and **`21.6%` submit+wait** (`782 ms`), whereas **submit overhead dominated zero-readback `bench_synth.gs.zst`** (`3.484 ms/f` submit+wait = `82.7%` of `4.211 ms` `P50` across `58.20` submits/f). Step 4b.5 collapsed `bench_synth` to **`1.00` submit/f** (`cpu_rb = 0`, `cpu_submit P50 = 1.122 ms` / `P99 = 1.661 ms` — `3.75x` faster `P50`, `3.70x` faster `P99`) and cut `osdsys_39001.gs.zst` readbacks **`227 -> 1`** (`-99.6%`) with **zero visual regression** on frame 72 (`143,329/143,360` [`99.9784%`], `pm1=21`, `gt1=10`, `max_channel_delta=84`, `MAE=0.0012`, `RMSE=0.2182`, bit-identical to Step 4a/4b.4).
  - **Tier A follow-up (see M10 above):** The initial strictly BIOS-free Tier A dual-GPU (`GTX 1050 Ti` + `Intel UHD 630`) `bench_synth.gs.zst` + `--blend-sweep` + CPU JIT capture is now recorded in **M10** (BIOS-derived `osdsys_39001.gs.zst` remains strictly on the dev machine); steady-state end-to-end `frame_total` `P50`/`P99`, warm pipeline-cache reruns, and sustained EE kernel benchmarks are tracked for early Phase 5.

### M9.3 — Step 4c.1 `(b2)` EE Cycle-Rate Scaler `100%` Overhead Check (`ps2-autotest --bench --jit`, `52` Suites, `3` Runs)

Measured on the developer machine (`Ryzen 9 8945HX`, `lto = "fat"`, `codegen-units = 1`) before (`f49e332`) vs after (`e55bd8a`) adding the Design `(b2)` fractional carry-remainder EE cycle-rate scaler (`50%–300%`, default `100%`):

- **Pre-Commit-2 (`f49e332`):** EE Median `0.393 s` (`291.81 EE Mcycles/s`), Best `0.390 s` (`294.08 EE Mcycles/s`), Wall Median `0.406 s`.
- **Post-Commit-2 (`e55bd8a`, `--ee-cycle-rate 100` default):** EE Median **`0.393 s` (`292.29 EE Mcycles/s`, `+0.16%`, `0.000 s` delta)**, Best `0.391 s` (`293.77 EE Mcycles/s`), Wall Median `0.406 s`. Zero measurable hot-loop overhead at `100%` (all scaler state sits outside `EeCpuState` Cache Line 0 and `rate == 100` fast-paths bypass integer division).

---

## Measured Milestone M8 — Developer Machine (Phase 4 Step 4b.4 `ae52f9a..486f815` + Submit/GPU-Timestamp Telemetry)

Measured after **Phase 4 Step 4b.4** (`ae52f9a` unified 256 B SMC across `Bus`/`DMAC`/`EeJit`, `a592e05` bounds-proven `tex_rt` `rt_copy` keyed by `write_gen` + `rp` counter, `7c26008` `loom 0.7` Dekker checks, `486f815` Vulkan GPU timestamp queries + `--emit-bench-gs` + `--bench-replay`, plus Step 4b.4 closure separate `vkQueueSubmit`/`vkWaitForFences`/per-reason/histogram telemetry) on the developer machine (`Ryzen 9 8945HX`, `NVIDIA GeForce RTX 5070 Laptop GPU`, Vulkan `1.4.357`, warm `VkPipelineCache` `1,182,330 B`, tracing OFF):

### M8.1 — 4-BIOS `--bench-browser` Before (4b.3 M7) vs After (4b.4) (`VBlank 400 -> 640`, `240` frames, `--jit --mtvu --mtgs --vulkan`)

- **Command:** `.\target\release\ps2-autotest.exe --bench-browser --boot-bios <BIOS> --jit --mtvu --mtgs --vulkan`
- **Percentile rule:** `N = 240` frames (`>= 100` -> `P50` & `P99` reported; `< 1000` -> `P99.9 = n/a`).

| BIOS (`ROMVER`, Mode) | Before Wall / RT (4b.3) | After Wall / RT (4b.4) | `P50` / `P99` (After) | `T1` `ee_exec` | `T1` `mtgs_wait` | `T3` `vulkan` | `cpu_rb` (`fmt`/`dim`) | `rt_copy` / `rp` | `vk_submits` (`/f`) | `vkQueueSubmit` / `vkWaitForFences` | `gpu_ts` (`/f`) | `ee_inv` (`smc_fm`/`bus`) | `jit_new` (`EE`/`IOP`) |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `scph10000` (`0100JC20000117`, NTSC) | `12.858 s` (`0.31x`) | `12.501 s` (**`0.32x`**) | `52.280` / `55.297 ms` | `11,640.4 ms` (`93.1%`) | `0.2 ms` (`0.0%`) | `3,687.7 ms` | `2,520` (`1,560`/`960`) | `1,200` / `8,152` | `6,832` (`28.47/f`) | `138.21` / `698.83 ms` | `187.88 ms` (`0.783 ms/f`) | `958` / `2` | `2,659` / `88` |
| `SCPH-39001` (`0160AC20020207`, NTSC) | `8.596 s` (`0.47x`) | `6.521 s` (**`0.61x`**) | `24.136` / `39.889 ms` | `1,854.3 ms` (`28.4%`) | `3,861.3 ms` (`59.2%`) | `3,623.5 ms` | `2,520` (`1,560`/`960`) | `1,200` / `7,440` | `6,120` (`25.50/f`) | `124.77` / `657.21 ms` | `182.85 ms` (`0.762 ms/f`) | `952` / `16` | `4,395` / `98` |
| `SCPH-70004` (`0200EC20040614`, PAL) | `8.896 s` (`0.54x`) | `6.871 s` (**`0.70x`**) | `25.329` / `36.565 ms` | `2,076.7 ms` (`30.2%`) | `3,851.5 ms` (`56.1%`) | `3,939.7 ms` | `2,520` (`1,560`/`960`) | `1,200` / `7,440` | `6,120` (`25.50/f`) | `122.83` / `673.67 ms` | `201.40 ms` (`0.839 ms/f`) | `947` / `21` | `4,629` / `102` |
| `SCPH-70012` (`0200AC20040614`, NTSC) | `8.605 s` (`0.47x`) | `6.539 s` (**`0.61x`**) | `24.721` / `36.801 ms` | `1,940.4 ms` (`29.7%`) | `3,757.5 ms` (`57.5%`) | `3,620.6 ms` | `2,520` (`1,560`/`960`) | `1,200` / `7,440` | `6,120` (`25.50/f`) | `129.61` / `659.83 ms` | `183.70 ms` (`0.765 ms/f`) | `948` / `20` | `4,495` / `89` |

- **Per-reason submit breakdown (`SCPH-39001` / `70004` / `70012`):** `reasons=[readback=2520, feedback_copy=0, upload=0, frame_end=240, flush=3360]` (`25.50` submits/f; `SCPH-39001` `hist=[<25us=0, 25-100us=2376, 100-250us=3612, 250-500us=121, 0.5-1ms=5, 1-2ms=5, 2-5ms=1, >=5ms=0]`); `scph10000`: `reasons=[readback=2520, feedback_copy=0, upload=0, frame_end=240, flush=4072]` (`28.47` submits/f).
- **Net Step 4b.4 Gains (vs M7):**
  - OSD2 wall time dropped **`-22.8%` to `-24.1%`** (`0.47x–0.54x -> 0.61x–0.70x` RT; `~0.63x` avg across OSD2), `cpu_rb` dropped **`-32.3%`** (`3,720 -> 2,520` via `1,200` bounds-proven GPU `rt_copy` promotions), and `jit_new` EE compilations dropped **`-51.4%` to `-78.2%`** (`9,042–21,197 -> 4,395–4,629`) thanks to unified 256-byte Bus/DMAC SMC granules.

### M8.2 — Offline Vulkan Replay GPU Timestamp & Submit Baselines (`ps2-gs-runner --bench-replay --backend vulkan`)

| Dump (Origin) | Frames (`warmup/meas`) | `cpu_submit` `P50` / `P99` | `gpu_ts` `P50` / `P99` | `vk_submits` (`/f`) | `vkQueueSubmit` (`/f`, `/sub`) | `vkWaitForFences` (`/f`, `/sub`) | Submit Reasons (`rb`/`fb`/`up`/`fe`/`fl`) | Key Telemetry Deltas |
|:---|---:|---:|---:|---:|---:|---:|---:|:---|
| `local/bench_synth.gs.zst` (**BIOS-free synthetic**, `crc=0xB3C4002B`, `300` draws/f) | `120` (`16` / `104`) | **`4.211`** / **`6.141 ms`** | **`0.656`** / **`0.689 ms`** | **`6,053`** (`58.20/f`) | `74.05 ms` (`0.712 ms/f`, `12.2 us`) | `288.27 ms` (`2.772 ms/f`, `47.6 us`) | `0` / `579` / `0` / `104` / `5,370` | `cpu_rb=0`, `rt_copy=5,304`, `shuffles=706`, `exact_fb=2,450`, `rp=8,529` |
| `local/osdsys_39001.gs.zst` (**dev-machine-only BIOS-derived**, `crc=0x0730527F`) | `73` (`16` / `57`) | **`15.494 ms`** / `n/a` | **`0.139 ms`** / `n/a` | **`572`** (`10.04/f`) | `12.77 ms` (`0.224 ms/f`, `22.3 us`) | `88.63 ms` (`1.555 ms/f`, `154.9 us`) | `227` / `252` / `5` / `30` / `58` | `cpu_rb=227` (`tex_rt=227`), `exact_fb=3,262`, `rt_copy=140`, `rp=3,632` |

- **Per-submit duration histograms (`vkQueueSubmit + vkWaitForFences`):**
  - `bench_synth.gs.zst`: `[<25us=0, 25-100us=5631, 100-250us=395, 250-500us=21, 0.5-1ms=0, 1-2ms=6, 2-5ms=0, >=5ms=0]`
  - `osdsys_39001.gs.zst`: `[<25us=0, 25-100us=127, 100-250us=369, 250-500us=73, 0.5-1ms=2, 1-2ms=0, 2-5ms=0, >=5ms=1]`
- **Measured Cost Split (Pre-4b.5) & Pending Tier A Verification:**
  - **Measured dev-machine split (not "OSD2 is WDDM-bound"):**
    1. On **zero-readback `bench_synth.gs.zst`** (`58.20` submits/f), **submit overhead dominated**: `vkQueueSubmit` (`0.712 ms/f`) + `vkWaitForFences` (`2.772 ms/f`) = **`3.484 ms/f`** (`82.7%` of `4.211 ms` `P50`) vs `gpu_ts = 0.656 ms/f`, driven by `5,370` mid-frame `flush` submits from `rt_copy`/`shuffle` self-sampling (resolved in M9 to `1.00` submit/f).
    2. On **Browser (`SCPH-39001`, `25.50` submits/f)** and **`osdsys_39001.gs.zst` (`10.04` submits/f)**, `vkQueueSubmit + vkWaitForFences` was **`782.0 ms` (`21.6%` of `3,623.5 ms` `T3_vulkan`)** and **`101.4 ms` (`13.1%` of `771.4 ms` wall)** respectively — the remaining **`~78%` (`78%–87%`) was `tex_rt` CPU eDRAM swizzle writeback + `1024×256` CPU texture decode** triggered by the `10.5/frame` remaining `tex_rt` readbacks (`1,560` `Psmct32 -> Psmct24` + `960` `DimExceedsRt` exact-edge `640×224` bilinear sprites; see `docs/HARDWARE_NOTES.md` §34).
    3. On **`scph10000` (`0.32x` RT)**, `T1` `ee_exec = 11.64 s` (`93.1%`) was dominated by `OSDSYS`'s tight event-driven MMIO poll loop at `0x0061_BBDC..=0x0061_BBE4`, while `0x0008_1F70..=0x0008_1FB4` IRQ stack pushes caused `947–958` (`99%+`) of remaining `smc_fm` invalidations on all 4 BIOSes by sharing a 256 B granule with the kernel trampoline at `0x0008_1FE0..=0x0008_1FF8`.
  - **Tier A check:** Historical M8 checkpoint — superseded by M9 (dev machine) and **M10** (Tier A BIOS-free dual-GPU + CPU JIT capture; BIOS-derived `osdsys_39001.gs.zst` stays strictly on the developer machine).

---

## Measured Milestone M7 — Developer Machine (Phase 4 Step 4b.3 `--bench-browser` Idle Browser Baseline & Wall-Time Attribution)

Measured after **Phase 4 Step 4b.3 Commit C** (`--bench-browser` settled 240-frame window `VBlank 400 -> 640`, tracing off, `--jit --mtvu --mtgs --vulkan`, warm `VkPipelineCache`, with Commit B's idle `MTVU` sync skip active) on the developer machine (`Ryzen 9 8945HX`, `NVIDIA GeForce RTX 5070 Laptop GPU`, Vulkan `1.4.357`):

- **Command:** `.\target\release\ps2-autotest.exe --bench-browser --boot-bios <BIOS> --jit --mtvu --mtgs --vulkan`
- **Percentile rule:** `N = 240` frames (`>= 100` -> `P50` & `P99` reported; `< 1000` -> `P99.9 = n/a`).

| BIOS (`ROMVER`, Mode) | Wall (`240f`) | `EE MHz` (`RT`) | `P50` / `P99` / `P99.9` | `T1` `ee_exec` | `T1` `iop` | `T1` `jit_compile` | `T1` `mtvu_wait` (`sync`/`skip`) | `T1` `mtgs_wait` | `T3` `vulkan` | `cpu_rb` (`tex_rt`) | `jit_new` (`EE`/`IOP`) |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `scph10000` (`0100JC20000117`, NTSC) | `12.858 s` | `91.82` (**`0.31x`**) | `52.986` / `57.201 ms` / `n/a` | `11,974.1 ms` (`93.1%`) | `393.3 ms` (`3.1%`) | `25.9 ms` (`0.2%`) | `195.4 ms` (`1.5%`, `43,171`/`100,397`) | `0.3 ms` (`0.0%`) | `4,397.6 ms` | `3,720` (`3,720`) | `6,406 / 88` |
| `SCPH-39001` (`0160AC20020207`, NTSC) | `8.596 s` | `137.34` (**`0.47x`**) | `33.051` / `48.931 ms` / `n/a` | `2,476.6 ms` (`28.8%`) | `321.8 ms` (`3.7%`) | `37.1 ms` (`0.4%`) | `195.5 ms` (`2.3%`, `43,334`/`96,591`) | `5,303.3 ms` (`61.7%`) | `4,261.5 ms` | `3,720` (`3,720`) | `9,042 / 98` |
| `SCPH-70004` (`0200EC20040614`, PAL) | `8.896 s` | `159.13` (**`0.54x`**) | `34.315` / `43.455 ms` / `n/a` | `2,695.5 ms` (`30.3%`) | `367.6 ms` (`4.1%`) | `69.6 ms` (`0.8%`) | `206.6 ms` (`2.3%`, `43,440`/`96,723`) | `5,242.5 ms` (`58.9%`) | `4,562.7 ms` | `3,720` (`3,720`) | `21,197 / 102` |
| `SCPH-70012` (`0200AC20040614`, NTSC) | `8.605 s` | `137.20` (**`0.47x`**) | `32.979` / `45.414 ms` / `n/a` | `2,508.5 ms` (`29.2%`) | `325.3 ms` (`3.8%`) | `69.9 ms` (`0.8%`) | `196.8 ms` (`2.3%`, `43,334`/`96,594`) | `5,243.7 ms` (`60.9%`) | `4,249.8 ms` | `3,720` (`3,720`) | `19,937 / 89` |

- **Key Attribution Takeaways (Pre-`tex_rt`/`EeJit` Optimization)**:
  - Commit B's idle `MTVU` sync skip eliminated **`96,591–100,397`** (`~69%`) of idle Browser `MTVU` syncs, cutting `mtvu_wait` from `469–530 ms` down to **`195–207 ms` (`1.5%–2.3%`)** and lifting RT ratios (`0.28x -> 0.31x` on `scph10000`, `0.44x–0.51x -> 0.47x–0.54x` on OSD2).
  - On all three OSD2 BIOSes (`39001`/`70004`/`70012`), **`mtgs_wait` accounts for `58.9%–61.7%` (`5.24–5.30 s`)** of total wall time (driven by `3,720` `tex_rt` readbacks = `15.5/frame` saturating `MTGS`), while `T1` `ee_exec` (`2.48–2.70 s`) already runs `> 1.5x` real-time and `jit_compile` is only `0.4%–0.8%` (`37–70 ms`).
  - On `scph10000`, `T1` `ee_exec` (`11.97 s`, `93.1%`) is `4.8x` slower than OSD2 due to `OSDSYS`'s tight active wait loop (`378M+` JIT dispatches), leaving `mtgs_wait = 0.3 ms`.

---

## Measured Milestone M6 — Developer Machine (Phase 4 Steps 3–4a Lock-Free `MTGS`, Full Vulkan 1.1 HW GS, `P50`/`P99`/`P99.9`, & Warm `VkPipelineCache`)

Measured at **Phase 4 Step 4a (Steps 1–4a complete; Steps 4b–4c remaining)** on the developer machine (`Ryzen 9 8945HX`, `NVIDIA GeForce RTX 5070 Laptop GPU`, Vulkan `1.4.357`, `dualSrcBlend=true`, `independentBlend=true`, `subPixelPrecisionBits=8`) with the release profile (`opt-level = 3`, `lto = "fat"`, `codegen-units = 1`, `panic = "abort"`):

- **Synthetic Heavy EE + GS Fill-Rate Benchmark with Per-Frame Percentiles (`--bench-mtgs` SW & `--vulkan`):**
  - **Workload (Step 4a):** `16 frames × 16 Gouraud triangles = 256 draws` (`320×240` `PSMCT32`, `163,844,234` EE cycles, `1,286` GS register writes, `39,204/76,800` non-black pixels, `3` passes -> `N = 48` per-frame samples; explicit end-of-frame `GS_CSR.FLUSH` + `MtgsCmd::FrameBoundary`).
  - **SW `MTGS` (`cargo run --release -p ps2-autotest -- --bench-mtgs`):**
    - Wall: Sync SW median `361.90 ms` (`361.84–368.88 ms`) vs MTGS SW median `333.81 ms` (`331.35–337.72 ms`) -> **`1.08x` median (`1.09x` best)**, BIT-EXACT `surface_hash=0x31ADA1509A2BBCD8`.
    - Frame times (`N = 48`): Sync SW **`P50=22.648 ms | P99=25.114 ms | P99.9=25.114 ms`** | MTGS SW **`P50=20.765 ms | P99=21.826 ms | P99.9=21.826 ms`**.
  - **Vulkan 1.1 `MTGS` with Warm `VkPipelineCache` (`cargo run --release --features vulkan -p ps2-autotest -- --bench-mtgs --vulkan`):**
    - Wall: Sync SW median `362.30 ms` (`356.17–364.71 ms`) vs MTGS Vulkan median **`39.23 ms`** (`39.07–39.31 ms`; warm `VkPipelineCache` eliminated Step 3's cold Run-1 `74.30 ms` spike!) -> **`9.23x` median (`9.30x` Run-1 warm)**, BIT-EXACT `surface_hash=0x31ADA1509A2BBCD8`.
    - Frame times (`N = 48`): Sync SW **`P50=22.588 ms | P99=24.577 ms | P99.9=24.577 ms`** | MTGS Vulkan **`P50=2.100 ms | P99=6.891 ms | P99.9=6.891 ms`** (`min=1.986 ms, max=6.891 ms` — well inside the `16.67 ms` NTSC budget!).
    - Telemetry: `VK-GS: dual_src=0 | exact_feedback=0 (avg=0.00/frame, max=0/frame, last=0, frames=49) | shuffles=0 | cpu_rb=0 | pipelines=1 | disk_cache_hit=true (loaded=692906B)`.
- **Retail 4-BIOS `OSDSYS` Full 3-Thread Vulkan (`--jit --mtvu --mtgs --vulkan` & `--diff-mtgs --mtvu --vulkan`, `30` PCRTC VBlanks, `--max-cycles 2000000000`):**

| BIOS Model | Res | Standalone Vulkan Boot | `--diff-mtgs` SW Sync vs Vulkan (Speedup) | Exact Pixels | `pm1` | `gt1` | Max Ch Delta | `MAE` | `RMSE` |
|:---|:---|---:|---:|---:|---:|---:|---:|---:|---:|
| `scph10000.bin` (NTSC-J) | `640×224` | **`2.736 s`** | `7.142 s` vs `2.774 s` (**`2.57x`**) | `143,307 / 143,360` (**`99.96%`**) | `44` | `9` | `75` | `0.001344` | `0.225295` |
| `SCPH-39001` (NTSC-U, `DualSrcFast`, warm cache) | `640×224` | **`2.740 s`** | `7.324 s` vs `2.785 s` (**`2.63x`**) | `143,329 / 143,360` (**`99.98%`**) | `21` | `10` | `84` | `0.001195` | `0.218229` |
| `SCPH-39001` (`ExactFeedback` check) | `640×224` | — | `7.724 s` vs `3.703 s` (**`2.09x`**) | `143,329 / 143,360` (**`99.98%`**) | `21` | `10` | `84` | `0.001195` | `0.218229` |
| `SCPH-70004` (PAL) | `640×256` | **`2.755 s`** | `7.961 s` vs `2.755 s` (**`2.89x`**) | `163,801 / 163,840` (**`99.98%`**) | `18` | `21` | `88` | `0.001227` | `0.217383` |
| `SCPH-70012` (NTSC-U) | `640×224` | **`2.288 s`** | `7.295 s` vs `2.874 s` (**`2.54x`**) | `143,312 / 143,360` (**`99.97%`**) | `25` | `23` | `39` | `0.000758` | `0.111824` |

  - **vs Phase 4 Step 1 SW `MTGS` baseline (`6.3–7.5 s`):** Full 3-thread Vulkan cuts 30-VBlank `OSDSYS` boot time to **`2.29–2.76 s` (`2.3x–3.0x` faster than SW `MTGS`, `2.54x–3.19x` faster than SW sync)**, eliminating SW rasterization as the bottleneck (remaining wall time is dominated by cold EE+IOP JIT compilation of ~`28,000–40,000` blocks during BIOS boot).
  - **Step 4a `SCPH-39001` Telemetry & Offline `.gs.zst` Replay Parity:** `VK-GS: dual_src=30 | exact_feedback=3262 (avg=44.68/frame, max=118/frame, last=118, frames=73) | shuffles=0 | cpu_rb=355 | pipelines=11 | disk_cache_hit=true (loaded=692906B)`. Replaying `local/osdsys_39001.gs.zst` (`627,010` B) frame 72 via `ps2-gs-runner --replay-gs --backend vulkan --diff-sw` matches live 3-thread BIOS boot 100% identically (`143,329/143,360 [99.9784%]`, `pm1=21`, `gt1=10`, `MAE=0.0012`, `RMSE=0.2182`).
  - **Zero Dual-Source Blending regression:** `SCPH-39001` under `DualSrcFast` and `ExactFeedback` produced bit-identical PCRTC outputs, and exhaustive CPU (`67.6M` 8-bit ROP model) + real-GPU RTX 5070 sweeps verified `|hw - sw| <= 1` (`0` `gt1`) across all 24 safe equations (including full-range `C ∈ {0xC0, 0xFF}` on `AddOneOne`/`RevSubOneOne`).

---

## Measured Milestone M5 — Developer Machine (Phase 3b Step 3b Lock-Free SPSC `MTVU` Thread)

Measured at **Phase 3b Step 3b** (`ps2-common::spsc` cache-line-aligned lock-free SPSC rings + `ps2-core::mtvu` Thread-2 `VIF1`/`VU1` worker executing `VuJit` concurrently with Thread-1 `EeJit`) with the release profile (`opt-level = 3`, `lto = "fat"`, `codegen-units = 1`, `panic = "abort"`):

- **Synthetic Heavy EE + VU1 Concurrency Benchmark (`--bench-mtvu`):** `cargo run --release -p ps2-autotest -- --bench-mtvu`
  - **Host SIMD detected:** `AVX2+FMA`
  - **Workload:** Self-contained MIPS R5900 ELF submitting `8 frames × 64 draws = 512 draws` over `DMAC D1 -> VIF1 (FLUSH + UNPACK + MSCAL) -> VU1 (VuJit 4-lane FMAC transform + XGKICK) -> GIF PATH1 -> ps2-gs`, overlapping `60,000` EE physics iterations/draw (`215,047,299` total EE cycles) on Thread 1 with `1,200` VU1 matrix iterations/draw (`9,835,008` total VU1 cycles, `512` `XGKICK`s, `100%` FMAC flag elision `4/0`) on Thread 2, syncing via `CFC2 $29` once per frame (`8` frame syncs + `43` VBlank syncs + `1` explicit detach = `52` total syncs, `20.659 ms` sync wait).
  - **Measured runs (3 passes):**
    - `Run 1`: Sync `110.95 ms` | MTVU `75.42 ms` | Speedup **`1.47x`**
    - `Run 2`: Sync `110.78 ms` | MTVU `76.73 ms` | Speedup **`1.44x`**
    - `Run 3`: Sync `110.45 ms` | MTVU `70.68 ms` | Speedup **`1.56x`**
  - **Summary:** Sync median **`110.78 ms`** (best `110.45 ms`) vs MTVU median **`75.42 ms`** (best `70.68 ms`) -> **`1.47x` median (`1.56x` best) true dual-core speedup** with **100% BIT-EXACT parity** across `ee_cycles` (`215,047,299`), EE RAM checksum (`0x2C457005`), `gs_writes` (`2,052`), all `4,096/4,096` `64×64` GS VRAM pixels, and final `VU1` output QWC.
- **Retail 4-BIOS `OSDSYS` `--diff-mtvu` Verification (`30` PCRTC VBlanks; note `OSDSYS` is light on `VU1` at `1,163` cycles total and heavy on `PATH2` `DIRECT` + SW GS rasterization, so `MTVU` sync wait is only `1.435–2.118 ms` total while proving 100% pixel-exact retail compatibility):**
  - `scph10000.bin`: `parity=EXACT` (`55,199` px, `368,698` writes, `cmds=399,286`, `xgkicks=7 / path1_qwc=94`, `path2=14,507`, `syncs=116 / wait=1.671 ms`, `vu1_jit_cyc=1,158 / interp=5`, `vu1_flags=63/8`)
  - `SCPH-39001`: `parity=EXACT` (`54,993` px, `381,612` writes, `cmds=420,478`, `xgkicks=7 / path1_qwc=94`, `path2=15,041`, `syncs=113 / wait=1.560 ms`, `vu1_jit_cyc=1,158 / interp=5`, `vu1_flags=63/8`)
  - `SCPH-70004` PAL: `parity=EXACT` (`63,402` px, `351,634` writes, `cmds=390,466`, `xgkicks=7 / path1_qwc=94`, `path2=15,041`, `syncs=114 / wait=1.435 ms`, `vu1_jit_cyc=1,158 / interp=5`, `vu1_flags=63/8`)
  - `SCPH-70012`: `parity=EXACT` (`54,918` px, `381,612` writes, `cmds=420,478`, `xgkicks=7 / path1_qwc=94`, `path2=15,041`, `syncs=113 / wait=2.118 ms`, `vu1_jit_cyc=1,158 / interp=5`, `vu1_flags=63/8`)

---

## Measured Milestone M4 — Developer Machine (Phase 3b Step 3a Full x86-64 EE + IOP + VU0/VU1 JITs)

Measured at **Phase 3b Step 3a** (`ps2-jit` running EE JIT + IOP R3000A JIT + VU0/VU1 Micro-JIT with whole-CFG 4-cycle flag liveness) with the release profile (`opt-level = 3`, `lto = "fat"`, `codegen-units = 1`, `panic = "abort"`):

- **Command (`Exact` default, Fastmem ON):** `cargo run --release -p ps2-autotest -- --bench --jit --tests-dir local/ps2autotests`
  - **Host SIMD detected:** `AVX2+FMA`
  - **Measured runs (3 passes):**
    - `Run 1`: Wall `0.349 s` | EE `0.335 s` (`342.55 EE Mcycles/s`) | IOP `13.788 ms` (`2.23 IOP Mcycles/s`) [Phase 1: `0.231 s`, Phase 2a: `0.118 s`]
    - `Run 2`: Wall `0.350 s` | EE `0.337 s` (`340.58 EE Mcycles/s`) | IOP `13.313 ms` (`2.31 IOP Mcycles/s`) [Phase 1: `0.231 s`, Phase 2a: `0.119 s`]
    - `Run 3`: Wall `0.346 s` | EE `0.333 s` (`344.51 EE Mcycles/s`) | IOP `13.157 ms` (`2.34 IOP Mcycles/s`) [Phase 1: `0.229 s`, Phase 2a: `0.117 s`]
  - **EE Summary (`Exact`, `fastmem=on`):** **Median `0.335 s` (`342.55 EE Mcycles/s`, `1.16x` of `294.912 MHz`)** | Best `0.333 s` (`344.51 EE Mcycles/s`) | Worst `0.337 s` (`340.58 EE Mcycles/s`) — Phase 1 EE median **`374.77 EE Mcycles/s`** (best `377.42`); Phase 2a EE median **`283.08 EE Mcycles/s`** (includes native `VuJit` compilation of hundreds of one-shot `vu/*` autotest microprograms so every `vu/*` vector runs natively under `--diff-jit`).
  - **IOP Summary (`7` tiny `.irx` suites, `30,724` cycles total):** Median `13.313 ms` (`2.31 IOP Mcycles/s`) — _note: each of the 7 short `.irx` suites (down to `112` cycles for `hilodelay.irx`) constructs a fresh `IopJit` OS dual-mapped slab + trampoline inside the timed window (~`1.8 ms`/suite), whereas sustained execution across `38.7M–48.5M` IOP cycles on retail BIOS runs with `0` cache resets and `25.8` IOP cycles/dispatch inside `32`-cycle timeslices._
  - **Correctness:** `51/52 PASSED`, `1 DEFERRED` (`vu/lower/efu.elf`), `0 FAILED`; `77/78` exact lockstep parity across all `55` EE/VU `.elf` and `23` IOP `.irx` suites (`--gate --jit` `0.437 s`, `--gate --diff-jit` `1.658 s`, `--gate --jit --no-fastmem` `0.671 s`).
- **Retail 4-BIOS `OSDSYS` Parity & Telemetry (`30` PCRTC VBlanks, EE + IOP + VU0/VU1 JITs, SW GS still interpreted):**
  - `scph10000.bin`: `7.066 s`, `309,491,100` EE / `38,686,368` IOP cyc, `55,199` px, `368,698` writes, `IOP-JIT compiled=9,406 resets=0`, `VU1 jit=1,030 / interp=133 (88.6% native), flags=63/8`
  - `SCPH-39001`: `7.326–7.860 s`, `358,683,600` EE / `44,835,424` IOP cyc, `54,993` px, `381,612` writes, `IOP-JIT compiled=16,209 resets=0`, `VU1 jit=1,031 / interp=132 (88.7% native), flags=63/8`
  - `SCPH-70004` PAL: `7.609 s`, `388,209,869` EE / `48,526,208` IOP cyc, `63,402` px, `351,634` writes, `IOP-JIT compiled=16,537 resets=0`, `VU1 jit=1,031 / interp=132 (88.7% native), flags=63/8`
  - `SCPH-70012`: `7.058 s`, `363,602,850` EE / `45,450,336` IOP cyc, `54,918` px, `381,612` writes, `IOP-JIT compiled=16,707 resets=0`, `VU1 jit=1,031 / interp=132 (88.7% native), flags=63/8`

---

## Measured Milestone M3 — Developer Machine (Phase 3b Step 2 Optimized x86-64 EE JIT)

Measured at **Phase 3b Step 2** (`ps2-jit` x86-64 EE JIT with direct block linking + reverse-edge unlinking, inline `JR`/`JALR` 8,192-entry L1 tail-jump dispatch, 256-byte SMC bitmap, 6-slot basic-block GPR regalloc, runtime `SSE2`/`SSE4.1`/`AVX2` MMI SIMD lowering, and native COP1 `Exact` / opt-in `FastHostClamp`) with the release profile (`opt-level = 3`, `lto = "fat"`, `codegen-units = 1`, `panic = "abort"`):

- **Command (`Exact` default, Fastmem ON):** `cargo run --release -p ps2-autotest -- --bench --jit --tests-dir local/ps2autotests`
  - **Host SIMD detected:** `AVX2+FMA`
  - **Measured runs (3 passes):**
    - `Run 1`: Wall `0.340 s` | EE `0.332 s` (`345.33 EE Mcycles/s`) | IOP `7.169 ms` (`4.29 IOP Mcycles/s`) [Phase 1: `0.232 s`, Phase 2a: `0.108 s`]
    - `Run 2`: Wall `0.324 s` | EE `0.317 s` (`362.06 EE Mcycles/s`) | IOP `7.116 ms` (`4.32 IOP Mcycles/s`) [Phase 1: `0.215 s`, Phase 2a: `0.109 s`]
    - `Run 3`: Wall `0.330 s` | EE `0.322 s` (`356.17 EE Mcycles/s`) | IOP `7.283 ms` (`4.22 IOP Mcycles/s`) [Phase 1: `0.217 s`, Phase 2a: `0.113 s`]
  - **EE Summary (`Exact`, `fastmem=on`):** **Median `0.322 s` (`356.17 EE Mcycles/s`, `1.21x` of `294.912 MHz`)** | Best `0.317 s` (`362.06 EE Mcycles/s`) | Worst `0.332 s` (`345.33 EE Mcycles/s`) — **`3.50x` speedup over Step 5c interpreter (`101.74 EE Mcycles/s`)**, **`7.01x` over Step 4 (`50.79 EE Mcycles/s`)**, and **`+6.9%` overall / `+8.3%` Phase 1 / `+8.6%` Phase 2a** over Step 1 (`333.30 EE Mcycles/s`) even with 45× cold `Bus::new_with_vmem` + cold block compilation inside the timed window.
  - **Breakdown (`Exact`, `fastmem=on`):** Phase 1 EE median **`0.209 s` (`388.94 EE Mcycles/s`, `1.32x` real-time, best `391.71`)** | Phase 2a EE median **`0.109 s` (`305.55 EE Mcycles/s`, `1.04x` real-time, best `308.81`)** | Phase 1 IOP median `7.169 ms` (`4.29 IOP Mcycles/s`).
  - **Correctness:** `51/52 PASSED`, `1 DEFERRED` (`vu/lower/efu.elf`), `0 FAILED` (`77/78` exact lockstep parity under `--gate --diff-jit` in `1.489 s`; `--gate --jit` in `0.388 s`).
- **Command (`FastHostClamp` opt-in, Fastmem ON):** `cargo run --release -p ps2-autotest -- --bench --jit --jit-fast-fpu --tests-dir local/ps2autotests`
  - **EE Summary (`FastHostClamp`, `fastmem=on`):** **Median `0.338 s` (`342.20 EE Mcycles/s`, `1.16x` of `294.912 MHz`)** | Best `0.332 s` (`348.08 EE Mcycles/s`) | Worst `0.338 s` (`342.00 EE Mcycles/s`) across `115,685,869` EE cycles (`+900,957` extra cycles in `printf("%f")` formatting 42-char clamped floats instead of `+NaN` on the 4 strict `ps2float` FPU quirk suites `cpu/ee_fpu/{arithmetic,fcr,muldiv,sqrt}.elf`; `0` failures on all 48 other suites).
- **Command (`Exact`, Fastmem OFF — software `vtlb` slow-path comparison):** `cargo run --release -p ps2-autotest -- --bench --jit --no-fastmem --tests-dir local/ps2autotests`
  - **EE Summary (`fastmem=off`):** **Median `0.551 s` (`208.49 EE Mcycles/s`, `0.71x` of `294.912 MHz`)** | Best `0.542 s` (`211.83 EE Mcycles/s`) | Worst `0.552 s` (`207.97 EE Mcycles/s`)
  - **Breakdown (`fastmem=off`):** Phase 1 EE median `0.378 s` (`215.34 EE Mcycles/s`) | Phase 2a EE median `0.172 s` (`193.45 EE Mcycles/s`)
  - **Measured 4 GiB Fastmem Gain:** **`+70.8%` overall** (`356.17` vs `208.49 EE Mcycles/s`), **`+80.6%`** on Phase 1 EE, and **`+57.9%`** on Phase 2a EE.
- **Retail 4-BIOS `OSDSYS` Wall-Time Improvement (`30` PCRTC VBlanks, EE JIT + IOP/VU1/GS still interpreted):** `scph10000.bin` `7.012 -> 6.647 s` (`-5.2%`), `SCPH-39001` `8.422 -> 7.556 s` (`-10.3%`), `SCPH-70004` PAL `8.546 -> 7.724 s` (`-9.6%`), `SCPH-70012` `7.443 -> 6.987 s` (`-6.1%`), with `8x–9x` fewer SMC invalidations (`~7,500–8,000 -> ~800–930`) and 100% identical cycle/pixel/GS-write parity.

---

## Measured Milestone M2 — Developer Machine (Phase 3b Step 1 x86-64 EE Basic-Block JIT + 4 GiB Fastmem)

Measured at **Phase 3b Step 1** (`ps2-jit` x86-64 EE scalar/branch/fastmem basic-block recompiler, strict W^X `DualMappedSlab`, 4,096-entry L1 in-trampoline dispatch, strict W^X hot-MMIO VEH slow-path promotion; COP1/FPU & MMI SIMD still on interpreter fallback until Step 2) with the release profile (`opt-level = 3`, `lto = "fat"`, `codegen-units = 1`, `panic = "abort"`):

- **Command (Fastmem ON):** `cargo run --release -p ps2-autotest -- --bench --jit --tests-dir local/ps2autotests`
  - **Host SIMD detected:** `AVX2+FMA`
  - **Measured runs (3 passes):**
    - `Run 1`: Wall `0.352 s` | EE `0.344 s` (`333.67 EE Mcycles/s`) | IOP `7.501 ms` (`4.10 IOP Mcycles/s`) [Phase 1: `0.234 s`, Phase 2a: `0.117 s`]
    - `Run 2`: Wall `0.352 s` | EE `0.344 s` (`333.30 EE Mcycles/s`) | IOP `7.384 ms` (`4.16 IOP Mcycles/s`) [Phase 1: `0.233 s`, Phase 2a: `0.118 s`]
    - `Run 3`: Wall `0.354 s` | EE `0.346 s` (`331.56 EE Mcycles/s`) | IOP `7.828 ms` (`3.93 IOP Mcycles/s`) [Phase 1: `0.235 s`, Phase 2a: `0.119 s`]
  - **EE Summary (`fastmem=on`):** **Median `0.344 s` (`333.30 EE Mcycles/s`, `1.13x` of `294.912 MHz`)** | Best `0.344 s` (`333.67 EE Mcycles/s`) | Worst `0.346 s` (`331.56 EE Mcycles/s`) — **`3.28x` speedup over Step 5c interpreter (`101.74 EE Mcycles/s`)** and **`6.56x` over Step 4 (`50.79 EE Mcycles/s`)**!
  - **Breakdown (`fastmem=on`):** Phase 1 EE median **`0.227 s` (`358.97 EE Mcycles/s`, `1.22x` real-time, best `360.47`)** | Phase 2a EE median **`0.118 s` (`281.44 EE Mcycles/s`, best `284.64`)** | Phase 1 IOP median `7.501 ms` (`4.10 IOP Mcycles/s`).
  - **Correctness:** `51/52 PASSED`, `1 DEFERRED` (`vu/lower/efu.elf`), `0 FAILED` (`77/78` exact parity under `--gate --diff-jit`).
- **Command (Fastmem OFF — software `vtlb` slow-path comparison):** `cargo run --release -p ps2-autotest -- --bench --jit --no-fastmem --tests-dir local/ps2autotests`
  - **EE Summary (`fastmem=off`):** **Median `0.526 s` (`218.37 EE Mcycles/s`, `0.74x` of `294.912 MHz`)** | Best `0.524 s` (`218.89 EE Mcycles/s`) | Worst `0.530 s` (`216.68 EE Mcycles/s`)
  - **Breakdown (`fastmem=off`):** Phase 1 EE median `0.357 s` (`228.41 EE Mcycles/s`) | Phase 2a EE median `0.170 s` (`196.31 EE Mcycles/s`)
  - **Measured 4 GiB Fastmem Gain:** **`+52.6%` overall** (`333.30` vs `218.37 EE Mcycles/s`), **`+57.2%`** on Phase 1 EE, and **`+43.4%`** on Phase 2a EE.

---

## Measured Baseline — Developer Machine (Headless Interpreter Oracle)

Measured at **Phase 3a Step 5c (event-driven `cycle_countdown` batching + lazy `EeTimers` + `EeCpuState` Cache Line 0 layout)** using the release profile (`opt-level = 3`, `lto = "fat"`, `codegen-units = 1`, `panic = "abort"`) with separated `EE` vs `IOP` throughput reporting:

- **Command:** `cargo run --release -p ps2-autotest -- --bench --tests-dir local/ps2autotests`
- **Suites executed:** `52` (`45` EE + `7` IOP; `35` Phase 1 + `17` Phase 2a; `51/52 PASSED`, `1 DEFERRED` [`vu/lower/efu.elf`], `0 FAILED`)
- **Cycles per run:** `114,784,912` EE (`45` suites) | `30,724` IOP (`7` suites)
  - Phase 1: `81,455,052` EE (`28` suites) | `30,724` IOP (`7` suites)
  - Phase 2a: `33,329,860` EE (`17` suites)
- **Measured runs (3 passes):**
  - `Run 1`: Wall `1.159 s` | EE `1.151 s` (`99.69 EE Mcycles/s`) | IOP `7.776 ms` (`3.95 IOP Mcycles/s`) — Phase 1: `0.789 s`, Phase 2a: `0.370 s`
  - `Run 2`: Wall `1.136 s` | EE `1.128 s` (`101.74 EE Mcycles/s`) | IOP `7.573 ms` (`4.06 IOP Mcycles/s`) — Phase 1: `0.800 s`, Phase 2a: `0.336 s`
  - `Run 3`: Wall `1.124 s` | EE `1.116 s` (`102.84 EE Mcycles/s`) | IOP `7.499 ms` (`4.10 IOP Mcycles/s`) — Phase 1: `0.782 s`, Phase 2a: `0.341 s`
- **Separated Summary:**
  - **EE Summary:** **Median `1.128 s` (`101.74 EE Mcycles/s`, `0.34x` of `294.912 MHz`)** | Best `1.116 s` (`102.84 EE Mcycles/s`) | Worst `1.151 s` (`99.69 EE Mcycles/s`) — **`2.00x` speedup over pre-batching `50.79 EE Mcycles/s`!**
  - **IOP Summary:** **Median `7.573 ms` (`4.06 IOP Mcycles/s`, `0.11x` of `36.864 MHz`)** | Best `7.499 ms` (`4.10 IOP Mcycles/s`) | Worst `7.776 ms` (`3.95 IOP Mcycles/s`) — _note: the `7` tiny `.irx` suites total only `30,724` IOP cycles, so per-suite `Bus::new()` setup dominates the `~7.6 ms` wall time rather than steady-state R3000A execution._
  - **Wall Total:** Median `1.136 s` | Best `1.124 s` | Worst `1.159 s`
  - **Breakdown:** Phase 1 EE median `0.781 s` (`104.31 EE Mcycles/s`, best `105.14`) | Phase 1 IOP median `7.573 ms` (`4.06 IOP Mcycles/s`, best `4.10`) | Phase 2a EE median `0.341 s` (`97.61 EE Mcycles/s`, best `99.24`)
- **Historical baselines:**
  - Phase 3a Step 4 (pre-batching separated `--bench`): Median Wall `2.260 s` | EE `2.253 s` (`50.79 EE Mcycles/s`, best `51.46`) | IOP `7.638 ms` (`4.02 IOP Mcycles/s`).
  - Phase 2b closure (blended-cycle format): Median `2.528 s` (`45.26 Mcycles/s`), Best `2.382 s` (`48.04 Mcycles/s`), Worst `2.574 s` (`44.46 Mcycles/s`).
  - Phase 2a cool-machine baseline (Plugged in AC, Windows `Balanced`, blended-cycle format): Median `2.148 s` (`53.28 Mcycles/s`), Best `2.097 s` (`54.59 Mcycles/s`), Worst `2.181 s` (`52.48 Mcycles/s`).

---

## Measured Baseline — Tier A Laptop (Current Headless Interpreter)

Measured on the Tier A Windows laptop (**reported by the owner as `i7-8750H`, `GTX 1050 Ti`, `8 GB`; power state and power mode not reported**):

- **Command:** `ps2-autotest --bench --bench-runs 10`
- **Correctness:** `51/52 PASSED`, `1 DEFERRED` (`vu/lower/efu.elf`), `0 FAILED` — identical to the developer machine.
- **Timing summary (`10` runs):**
  - **Median:** `4.106 s` (`27.87 Mcycles/s`)
  - **Best:** `4.074 s` (`28.09 Mcycles/s`)
  - **Worst:** `4.199 s` (`27.26 Mcycles/s`)
  - **Spread:** about `3%`
- **Cross-machine comparison & EE-only real-time arithmetic:**
  - **Throughput ratio vs developer machine:** **`0.52`** (`27.87 / 53.28`)
  - **EE-only real-time ratio (interpreter):** **`0.094`** on Tier A, **`0.18`** on the developer machine (EE clock `294.912 MHz`)
  - **Speedup needed for `1.0x` EE-only on Tier A:** **about `10.6x`** (arithmetic only; excludes VU, GS, and audio; makes no claim about what a JIT would achieve).
- **Notes:**
  - An earlier `3`-run measurement had one outlier at `5.355 s` (`21.37 Mcycles/s`) that did not recur; cause unknown.
  - Headless interpreter test (`ps2autotests`), **not** a game benchmark.

To collect matching measurements on another Windows machine without installing Rust, follow [BENCH_ON_ANOTHER_MACHINE.md](BENCH_ON_ANOTHER_MACHINE.md).

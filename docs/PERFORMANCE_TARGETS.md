# Performance Targets & Reference Devices (`docs/PERFORMANCE_TARGETS.md`)

> **Current Phase Scope (Phase 3a Step 4):** The headless interpreters (`EE`, `IOP`, `VU0`, `VU1`), `DMAC`/`VIF`/`GIF`, `ps2-cdvd`, `ps2-spu2`, `SIO2` (`PAD`/`MemCard`), and the reference single-threaded CPU software GS (`ps2-gs`) are implemented and boot all 4 BIOS families to `OSDSYS`. Dynamic recompilers (`ps2-jit`, Phase 3b with runtime `SSE4.1 -> AVX2+FMA / NEON` SIMD dispatch and no `AVX-512` requirement), multi-threaded `MTVU`/`MTGS` + **Vulkan 1.1 (`ash`) primary HW GS + SW GS fallback** behind a static backend enum (Phase 4; raw Metal / D3D11.1 / D3D12 left as optional future phases), and `ARM64` JITs (Phase 6) are not yet built. Cross-machine measurements today cover **headless interpreter throughput (`ps2-autotest --bench`) only**.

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
| **Developer machine** | AMD Ryzen 9 8945HX with Radeon Graphics (`16C / 32T`, OS-reported `MaxClockSpeed: 2501 MHz`), `31.8 GiB` RAM (`34,142,187,520` bytes), NVIDIA GeForce RTX 5070 Laptop GPU (`8151 MiB`, driver `616.92`), Microsoft Windows 11 Home (`10.0.26300`, `64-bit`) | **Measured baseline only** (development & regression reference; **not** a minimum spec target)                                           | **Measured** (headless Phase 1+2a interpreter baseline below; JIT/GPU unbuilt)                                                                                                |
| **Tier A**            | Asus laptop: Intel Core i7-8750H (`6C / 12T`), NVIDIA GTX 1050 Ti `4 GB`, `8 GB` DDR4, Windows                                                                                                                                                              | **Heavy games at native resolution (`1x`) at full speed** (`59.94 Hz` NTSC / `50.00 Hz` PAL)                                             | **Interpreter baseline measured** (`27.87 Mcycles/s`, 10 runs; power state/mode not reported; heavy `1x` game target remains **unverified aspiration** until JIT + GPU exist) |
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

## Measured Baseline — Developer Machine (Current Headless Interpreter)

Measured at **Phase 3a Step 4 (post-audit cleanup)** using the release profile (`opt-level = 3`, `lto = "fat"`, `codegen-units = 1`, `panic = "abort"`) with separated `EE` vs `IOP` throughput reporting:

- **Command:** `cargo run --release -p ps2-autotest -- --bench --tests-dir local/ps2autotests`
- **Suites executed:** `52` (`45` EE + `7` IOP; `35` Phase 1 + `17` Phase 2a; `51/52 PASSED`, `1 DEFERRED` [`vu/lower/efu.elf`], `0 FAILED`)
- **Cycles per run:** `114,417,068` EE (`45` suites) | `30,724` IOP (`7` suites)
  - Phase 1: `81,117,799` EE (`28` suites) | `30,724` IOP (`7` suites)
  - Phase 2a: `33,299,269` EE (`17` suites)
- **Measured runs (3 passes):**
  - `Run 1`: Wall `2.427 s` | EE `2.419 s` (`47.29 EE Mcycles/s`) | IOP `7.538 ms` (`4.08 IOP Mcycles/s`) — Phase 1: `1.729 s`, Phase 2a: `0.698 s`
  - `Run 2`: Wall `2.260 s` | EE `2.253 s` (`50.79 EE Mcycles/s`) | IOP `7.638 ms` (`4.02 IOP Mcycles/s`) — Phase 1: `1.596 s`, Phase 2a: `0.664 s`
  - `Run 3`: Wall `2.231 s` | EE `2.223 s` (`51.46 EE Mcycles/s`) | IOP `7.831 ms` (`3.92 IOP Mcycles/s`) — Phase 1: `1.563 s`, Phase 2a: `0.668 s`
- **Separated Summary:**
  - **EE Summary:** **Median `2.253 s` (`50.79 EE Mcycles/s`, `0.17x` of `294.912 MHz`)** | Best `2.223 s` (`51.46 EE Mcycles/s`) | Worst `2.419 s` (`47.29 EE Mcycles/s`)
  - **IOP Summary:** **Median `7.638 ms` (`4.02 IOP Mcycles/s`, `0.11x` of `36.864 MHz`)** | Best `7.538 ms` (`4.08 IOP Mcycles/s`) | Worst `7.831 ms` (`3.92 IOP Mcycles/s`) — _note: the `7` tiny `.irx` suites total only `30,724` IOP cycles, so per-suite `Bus::new()` setup dominates the `~7.6 ms` wall time rather than steady-state R3000A execution._
  - **Wall Total:** Median `2.260 s` | Best `2.231 s` | Worst `2.427 s`
  - **Breakdown:** Phase 1 EE median `1.589 s` (`51.06 EE Mcycles/s`, best `52.15`) | Phase 1 IOP median `7.638 ms` (`4.02 IOP Mcycles/s`, best `4.08`) | Phase 2a EE median `0.668 s` (`49.87 EE Mcycles/s`, best `50.14`)
- **Historical baselines (prior blended-cycle `--bench` format):**
  - Phase 2b closure (immediately after release build): Median `2.528 s` (`45.26 Mcycles/s`), Best `2.382 s` (`48.04 Mcycles/s`), Worst `2.574 s` (`44.46 Mcycles/s`).
  - Phase 2a cool-machine baseline (Plugged in AC, Windows `Balanced`): Median `2.148 s` (`53.28 Mcycles/s`), Best `2.097 s` (`54.59 Mcycles/s`), Worst `2.181 s` (`52.48 Mcycles/s`).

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

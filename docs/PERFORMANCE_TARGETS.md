# Performance Targets & Reference Devices (`docs/PERFORMANCE_TARGETS.md`)

> **Current Phase Scope (Phase 2b):** Only the headless interpreters (`EE`, `IOP`, `VU0`, `VU1`), `DMAC`/`VIF`/`GIF`, and the reference single-threaded CPU software GS (`ps2-gs`) exist today. Dynamic recompilers (`ps2-jit`, Phase 3), multi-threaded `MTVU`/`MTGS` + `wgpu` GPU hardware rendering (Phase 4), and `ARM64` JITs (Phase 6) are not yet built. Cross-machine measurements today cover **headless interpreter throughput (`ps2-autotest --bench`) only**.

---

## Target Cadence & Measurement Rules ([PS2_BLUEPRINT.md](PS2_BLUEPRINT.md) §10–11)

- **Full-speed wall-clock targets:**
  - **NTSC:** `59.94 Hz` (`<= 16.68 ms` frame budget; blueprint targets `P99 < 16.67 ms` for Phase 4 full-speed desktop hardware rendering).
  - **PAL:** `50.00 Hz` (`<= 20.00 ms` frame budget).
- **Percentile discipline:** Always report frame-time percentiles (**`P50` median**, **`P99`**, and **`P99.9` worst-spike**) alongside wall-clock speed %, rather than average FPS alone.
- **Deterministic inputs:** Measure interpreter throughput on reproducible `ps2autotests` suites today, and measure future GS/full-game benchmarks on fixed `.gs` dumps or deterministic in-game save states + recorded input traces (never cold disc boots).

---

## Reference devices

| Tier / Role | Device & OS | Performance Goal | Status / Label |
| :--- | :--- | :--- | :--- |
| **Developer machine** | AMD Ryzen 9 8945HX with Radeon Graphics (`16C / 32T`, OS-reported `MaxClockSpeed: 2501 MHz`), `31.8 GiB` RAM (`34,142,187,520` bytes), NVIDIA GeForce RTX 5070 Laptop GPU (`8151 MiB`, driver `616.92`), Microsoft Windows 11 Home (`10.0.26300`, `64-bit`) | **Measured baseline only** (development & regression reference; **not** a minimum spec target) | **Measured** (headless Phase 1+2a interpreter baseline below; JIT/GPU unbuilt) |
| **Tier A** | Asus laptop: Intel Core i7-8750H (`6C / 12T`), NVIDIA GTX 1050 Ti `4 GB`, `8 GB` DDR4, Windows | **Heavy games at native resolution (`1x`) at full speed** (`59.94 Hz` NTSC / `50.00 Hz` PAL) | **Interpreter baseline measured** (`27.87 Mcycles/s`, 10 runs; power state/mode not reported; heavy `1x` game target remains **unverified aspiration** until JIT + GPU exist) |
| **Tier B** | Raspberry Pi 5 (`ARM64` Linux SBC; Blueprint §6 notes BCM2712 `4x Cortex-A76 @ 2.4 GHz`) | **Light/medium games; heavy best-effort** (e.g., native `1x`, with `75%` EE cycle rate / minimal blending fallback if needed in Phase 6) | **Unverified target** (Phase 6 `ARM64` JIT) |
| **Tier C** | Raspberry Pi 4 (`ARM64` Linux SBC) | **Stretch** (exploratory / lightweight homebrew only; full-speed commercial games not guaranteed) | **Unverified stretch goal** |

### Tier A Notes (Asus laptop: i7-8750H / GTX 1050 Ti 4 GB / 8 GB DDR4 / Windows)

- **Label:** Treat heavy games at `1x` native resolution at full speed on Tier A as an **unverified aspiration until measured** with actual interpreter, JIT, and GPU benchmarks on that hardware.
- **Laptop thermals:**
  - Always **benchmark plugged in** to AC power and record the active Windows power mode/plan (plus any OEM fan/performance mode).
  - Run multi-iteration passes (`ps2-autotest --bench` runs `3` passes by default) and **record whether the laptop thermally throttles** (e.g., noticeable slowdown from `Run 1` to `Run 3` or sustained CPU clock drop under load).
- **GPU API support to verify (do not assume):**
  - When Phase 4 (`wgpu` / Vulkan / Direct3D 12 GS hardware renderer) is built, **verify actual Vulkan and D3D12 device/driver feature support** on the target Windows GTX 1050 Ti driver (`4 GB` VRAM) rather than assuming feature availability — specifically `DUAL_SOURCE_BLENDING` (`dualSrcBlend`), fallback ordered/interlock features (Vulkan `VK_EXT_fragment_shader_interlock` / D3D12 ROV) for recursive blending/`DATE`/`FBMASK`/`COLCLIP`, and VRAM footprint inside `4 GB`.
- **Memory headroom (`8 GB` DDR4):** Track host memory consumption across fastmem backing, texture cache staging, shader pipelines, and Windows OS overhead.

---

## Measured Baseline — Developer Machine (Current Headless Interpreter)

Measured at **Phase 2b closure** using the release profile (`opt-level = 3`, `lto = "fat"`, `codegen-units = 1`, `panic = "abort"`):

- **Command:** `cargo run --release -p ps2-autotest -- --bench --tests-dir local/ps2autotests`
- **Suites executed:** `52` (`35` Phase 1 + `17` Phase 2a; `51/52 PASSED`, `1 DEFERRED` [`vu/lower/efu.elf`], `0 FAILED`)
- **Cycles per run:** `114,417,068` EE + `30,724` IOP = `114,447,792` total (`Phase 1`: `81,148,523` cycles; `Phase 2a`: `33,299,269` cycles)
- **Measured runs (3 passes, post-Phase-2b closure, immediately after release build):**
  - `Run 1`: `2.382 s` (`48.04 Mcycles/s`) — Phase 1: `1.684 s`, Phase 2a: `0.698 s`
  - `Run 2`: `2.528 s` (`45.26 Mcycles/s`) — Phase 1: `1.753 s`, Phase 2a: `0.775 s`
  - `Run 3`: `2.574 s` (`44.46 Mcycles/s`) — Phase 1: `1.793 s`, Phase 2a: `0.781 s`
- **Summary:** **Median `2.528 s` (`45.26 Mcycles/s`)**, Best `2.382 s` (`48.04 Mcycles/s`), Worst `2.574 s` (`44.46 Mcycles/s`)
  - Phase 1 breakdown: median `1.753 s` (`46.28 Mcycles/s`), best `1.684 s` (`48.19 Mcycles/s`)
  - Phase 2a breakdown: median `0.775 s` (`42.96 Mcycles/s`), best `0.698 s` (`47.70 Mcycles/s`)
  - **EE-only real-time ratio (interpreter):** `0.15` (headless interpreter vs `294.912 MHz` EE clock; excludes VU, GS, audio).
- **Prior cool-machine baseline (Phase 2a / pre-Step-5, Plugged in AC, Windows `Balanced`):** Median `2.148 s` (`53.28 Mcycles/s`), Best `2.097 s` (`54.59 Mcycles/s`), Worst `2.181 s` (`52.48 Mcycles/s`); EE-only ratio `0.18`. (Hot-path interpreter code did not regress in Step 5; post-compile thermal/background variance accounts for the `48.04 -> 44.46 Mcycles/s` drift across Runs 1–3.)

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

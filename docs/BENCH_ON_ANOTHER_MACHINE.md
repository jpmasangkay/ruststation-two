# Benchmarking on Another Windows Machine (Tier A Runbook)

This guide covers running the **BIOS-free** CPU JIT and Vulkan GPU benchmarks (`ps2-autotest` and `ps2-gs-runner`) on another Windows PC (such as the Tier A `i7-8750H` / `GTX 1050 Ti` + `UHD 630` laptop).

> **Important (Legal, Privacy & CI Artifact Disclosure):**
> - **No PS2 BIOS dump (`scph*.bin`) and no retail game discs/ISOs are needed.** Do **not** copy any BIOS, game files, or BIOS-derived `.gs` dumps (`osdsys_*.gs.zst`, `p4_*.gs.zst`) to the test machine or include them in reports.
> - **No third-party test binaries are bundled in our CI artifact.** Only `ps2-autotest --bench` needs a local clone of [`unknownbrackets/ps2autotests`](https://github.com/unknownbrackets/ps2autotests.git); `--bench-ee-kernels`, `--emit-bench-gs`, `--bench-replay`, and `--blend-sweep` require **zero** external repos.
> - **CI Artifact Scope (Important):** GitHub Actions CI uploads **ONLY `ps2-autotest-windows-x86_64` (built with default SW-only features — NO `--features vulkan` and NO `ps2-gs-runner.exe`)**.
>   - Use the CI artifact directly for **CPU JIT benchmarks** (`--bench-ee-kernels --jit` and `--bench --jit --tests-dir ...`).
>   - For **Vulkan GPU benchmarks** (`ps2-gs-runner --list-gpus`, `--blend-sweep --backend vulkan`, `--emit-bench-gs`, `--bench-replay --backend vulkan`), build `ps2-gs-runner.exe` with `--features vulkan` on a dev machine (or locally if Rust is installed):
>     ```powershell
>     cargo build --release --features vulkan -p ps2-gs-runner
>     ```
>     and copy `target\release\ps2-gs-runner.exe` alongside `ps2-autotest.exe` into `C:\ps2bench\`.
> - **Privacy:** All benchmark outputs print non-PII `Host` / `BENCH-REPLAY-HOST` / `BLEND-SWEEP-HOST` lines (OS, arch, CPU model, logical cores, AC/battery status, Windows power plan) and dump **filenames only** (never host paths, usernames, or hostnames).

---

## Prerequisites

- Windows 10 or Windows 11 (`64-bit x86-64`).
- Updated Vulkan GPU driver(s) for GPU benchmarks (`ps2-gs-runner --list-gpus`).
- **Git** only if running `ps2-autotest --bench` against `ps2autotests` (`--bench-ee-kernels` and `ps2-gs-runner` do not require Git).
- *(Troubleshooting: if Windows reports `VCRUNTIME140.dll` missing, install Microsoft's official Visual C++ Redistributable x64.)*

---

## Step 1 — Prepare Power & Thermal Conditions (Laptops)

1. Plug the laptop into **AC wall power** (`power=ac` in the `Host` header line).
2. Close heavy background programs (browsers, games, updaters).
3. Set and note your Windows power plan / power mode (e.g., *Balanced* or *High performance* / *Best performance*, plus any OEM fan profile).
4. Watch the `Drift` column (`Run 1 -> Run N`) in `--bench-ee-kernels` and `Run 1 -> Run 3` in `--bench`: noticeable slowdown across consecutive passes indicates thermal throttling.

---

## Step 2 — CPU JIT Benchmarks (`ps2-autotest.exe`, Zero BIOS)

### 2A. Sustained BIOS-Free EE Kernel Benchmark (No `ps2autotests` Clone Needed)

Measures 5 warm-JIT synthetic MIPS R5900 kernels (`scalar_alu_branch`, `mmi_simd_128`, `cop1_fpu` in both `Exact` and `FastHostClamp`, `cop2_vu0_vu1_micro`, `mmio_poll_rdram_stream`) with `idle_skip=off`, warmup excluded, and `blocks_compiled_delta == 0` asserted on every timed run:

```powershell
cd C:\ps2bench
.\ps2-autotest.exe --bench-ee-kernels --jit
```

> **SIMD Tier Note:** The header prints `SIMD=AVX2+FMA` (Intel Haswell/Coffee Lake `i7-8750H`, AMD Zen 2+) or `SIMD=SSE4.1` / `SIMD=SSE2` on older CPUs. Always include the full `=== PS2-AUTOTEST SUSTAINED EE KERNEL BENCHMARK ... ===` header and `Host` line so SIMD tier and power state are recorded.

### 2B. `ps2autotests` 52-Suite JIT Baseline (Optional, Requires Git Clone)

```powershell
cd C:\ps2bench
git clone --depth 1 https://github.com/unknownbrackets/ps2autotests.git ps2autotests
.\ps2-autotest.exe --bench --jit --tests-dir .\ps2autotests
```

Expected correctness line: `Correctness : 51/52 PASSED, 1 DEFERRED, 0 FAILED`.

---

## Step 3 — Vulkan GPU Benchmarks (`ps2-gs-runner.exe`, `--features vulkan`, Zero BIOS)

### 3A. Enumerate GPUs & Run Expanded `352`-Case Blend Sweep

```powershell
cd C:\ps2bench
.\ps2-gs-runner.exe --list-gpus
.\ps2-gs-runner.exe --blend-sweep --backend vulkan --gpu-index 0
# Repeat for secondary GPU (e.g., Intel UHD 630 on Optimus laptops):
.\ps2-gs-runner.exe --blend-sweep --backend vulkan --gpu-index 1
```

Expected summary: `equations=24 | cases=352 | overall_max |hw - sw| = 1 | total_gt1=0 | ... | status=PASS`.

### 3B. Generate Deterministic BIOS-Free `bench_synth.gs.zst` & Run Warm-Cache `--bench-replay`

Generate the deterministic synthetic dump once (no BIOS or game data):

```powershell
.\ps2-gs-runner.exe --emit-bench-gs .\bench_synth.gs.zst
```

Run **twice** per GPU under `DualSrcFast` so Run 2 verifies warm `VkPipelineCache` persistence (`disk_cache_hit=true`), then run `ExactFeedback` (capped at `10` measured frames on Tier A via `--bench-frames 10` to keep runtime brisk and thermals steady):

```powershell
# GPU 0 (e.g., GTX 1050 Ti) — Run 1 (warms disk cache) + Run 2 (warm cache):
.\ps2-gs-runner.exe --bench-replay .\bench_synth.gs.zst --backend vulkan --gpu-index 0 --warmup-frames 16
.\ps2-gs-runner.exe --bench-replay .\bench_synth.gs.zst --backend vulkan --gpu-index 0 --warmup-frames 16

# GPU 0 — ExactFeedback (Tier A 10-frame cap):
.\ps2-gs-runner.exe --bench-replay .\bench_synth.gs.zst --backend vulkan --gpu-index 0 --vulkan-exact-blend --warmup-frames 16 --bench-frames 10

# Repeat for GPU 1 (e.g., Intel UHD Graphics 630):
.\ps2-gs-runner.exe --bench-replay .\bench_synth.gs.zst --backend vulkan --gpu-index 1 --warmup-frames 16
.\ps2-gs-runner.exe --bench-replay .\bench_synth.gs.zst --backend vulkan --gpu-index 1 --warmup-frames 16
.\ps2-gs-runner.exe --bench-replay .\bench_synth.gs.zst --backend vulkan --gpu-index 1 --vulkan-exact-blend --warmup-frames 16 --bench-frames 10
```

> **Timing Note:** `--bench-replay` pre-decompresses and hydrates the `.gs.zst` header before timing (`setup=...ms`, excluded) and excludes `--warmup-frames` (`warmup_wall=...ms`, excluded) from `measured_wall` and per-frame `frame_total` / `cpu_submit` / `gpu_ts` percentiles. On Tier A GPUs, always cap `ExactFeedback` runs on heavy dumps with `--bench-frames 10`.

---

## Step 4 — What to Report Back

Paste the printed blocks verbatim (zero personal identifiers are emitted by the tools):
1. `ps2-autotest --bench-ee-kernels --jit` (full table + `Host` + `GeoMean` + `Invariant` lines).
2. `ps2-autotest --bench --jit --tests-dir .\ps2autotests` (if run).
3. `ps2-gs-runner --list-gpus` and `--blend-sweep` summaries per GPU.
4. `ps2-gs-runner --bench-replay` Run 1 (cold/warm), Run 2 (confirming `disk_cache_hit=true`), and `ExactFeedback` (`--bench-frames 10`) blocks per GPU.
5. Note RAM total (e.g., `8 GB DDR4`), OEM fan/performance mode (if set), and whether fans ramped or thermal throttling occurred.

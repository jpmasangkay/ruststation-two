# Benchmarking on Another Windows Machine (Tier A Runbook)

This guide covers running the **BIOS-free** CPU JIT and Vulkan GPU benchmarks (`ps2-autotest` and `ps2-gs-runner`) on another Windows PC (such as the Tier A `i7-8750H` / **NVIDIA GeForce GTX 1050 Ti** + Intel UHD Graphics 630 laptop).

> **Important (Legal, Privacy & CI Artifact Disclosure):**
> - **No PS2 BIOS dump (`scph*.bin`) and no retail game discs/ISOs are needed.** Tier A runs use **synthetic dumps only** (`bench_synth.gs.zst`, `bench_w3_synth.gs.zst`, `bench_w4_synth.gs.zst`). **Game-derived captures (W1–W4: `p4_win_*.gs.zst`, `p4_usa_intro.gs.zst`, and BIOS-derived `osdsys_*.gs.zst`) stay strictly on the developer machine** and must **never** be copied to the Tier A machine, committed, or included in reports.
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
>
> **Dev Reference Baseline (AMD Ryzen 9 8945HX, `AVX2+FMA`, AC / Balanced, 5 runs):** `scalar_alu_branch` `4,559.69 Mcyc/s (15.46x)`, `mmi_simd_128` `1,241.59 (4.21x)`, `cop1_fpu` `880.18 Exact (2.98x)` / `1,271.11 FastHostClamp (4.31x)`, `cop2_vu0_vu1_micro` (`30.13M` EE / `29.12M` VU1 cyc) `24.02 (0.08x)`, `mmio_poll_rdram_stream` `154.30 (0.52x)` (`GeoMean 450.09 EE Mcycles/s = 1.53x`, `blocks_compiled_delta = 0`, `vu1_progs_compiled_delta = 0`).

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

### 3B. Generate Deterministic BIOS-Free Synthetic Dumps (`default`, `w3-approx`, `w4-approx`) & Run Warm-Cache `--bench-replay`

Generate all three deterministic synthetic dumps once (**zero BIOS and zero game data** — game-derived W1–W4 captures stay strictly on the developer machine):

```powershell
# 1. Default synthetic baseline (120f, 512 draws/f, rt_copy + shuffles + exact_feedback):
.\ps2-gs-runner.exe --emit-bench-gs .\bench_synth.gs.zst

# 2. Synthetic W3-class load (36f, 12,000 draws/f, 75% textured, 0 c_gt80 feedback draws):
.\ps2-gs-runner.exe --emit-bench-gs .\bench_w3_synth.gs.zst --bench-profile w3-approx

# 3. Synthetic W4-class load (36f, 8,000 draws/f = 3,000 c_gt80 feedback + 5,000 std, 60% textured):
.\ps2-gs-runner.exe --emit-bench-gs .\bench_w4_synth.gs.zst --bench-profile w4-approx
```

Run **twice** per GPU under `DualSrcFast` on `bench_synth.gs.zst` so Run 2 verifies warm `VkPipelineCache` persistence (`disk_cache_hit=true`), then run `bench_w3_synth.gs.zst` and `bench_w4_synth.gs.zst` under both `DualSrcFast` and `ExactFeedback` (always capping `ExactFeedback` at `10` measured frames on Tier A via `--bench-frames 10` to keep runtime brisk and thermals steady):

```powershell
# GPU 0 (NVIDIA GeForce GTX 1050 Ti) — bench_synth Run 1 (warms disk cache) + Run 2 (warm cache):
.\ps2-gs-runner.exe --bench-replay .\bench_synth.gs.zst --backend vulkan --gpu-index 0 --warmup-frames 16
.\ps2-gs-runner.exe --bench-replay .\bench_synth.gs.zst --backend vulkan --gpu-index 0 --warmup-frames 16
.\ps2-gs-runner.exe --bench-replay .\bench_synth.gs.zst --backend vulkan --gpu-index 0 --vulkan-exact-blend --warmup-frames 16 --bench-frames 10

# GPU 0 (NVIDIA GeForce GTX 1050 Ti) — synthetic W3 & W4 profiles:
.\ps2-gs-runner.exe --bench-replay .\bench_w3_synth.gs.zst --backend vulkan --gpu-index 0 --warmup-frames 16
.\ps2-gs-runner.exe --bench-replay .\bench_w3_synth.gs.zst --backend vulkan --gpu-index 0 --vulkan-exact-blend --warmup-frames 16 --bench-frames 10
.\ps2-gs-runner.exe --bench-replay .\bench_w4_synth.gs.zst --backend vulkan --gpu-index 0 --warmup-frames 16
.\ps2-gs-runner.exe --bench-replay .\bench_w4_synth.gs.zst --backend vulkan --gpu-index 0 --vulkan-exact-blend --warmup-frames 16 --bench-frames 10

# Repeat for GPU 1 (Intel UHD Graphics 630):
.\ps2-gs-runner.exe --bench-replay .\bench_synth.gs.zst --backend vulkan --gpu-index 1 --warmup-frames 16
.\ps2-gs-runner.exe --bench-replay .\bench_synth.gs.zst --backend vulkan --gpu-index 1 --warmup-frames 16
.\ps2-gs-runner.exe --bench-replay .\bench_synth.gs.zst --backend vulkan --gpu-index 1 --vulkan-exact-blend --warmup-frames 16 --bench-frames 10
.\ps2-gs-runner.exe --bench-replay .\bench_w3_synth.gs.zst --backend vulkan --gpu-index 1 --warmup-frames 16
.\ps2-gs-runner.exe --bench-replay .\bench_w3_synth.gs.zst --backend vulkan --gpu-index 1 --vulkan-exact-blend --warmup-frames 16 --bench-frames 10
.\ps2-gs-runner.exe --bench-replay .\bench_w4_synth.gs.zst --backend vulkan --gpu-index 1 --warmup-frames 16
.\ps2-gs-runner.exe --bench-replay .\bench_w4_synth.gs.zst --backend vulkan --gpu-index 1 --vulkan-exact-blend --warmup-frames 16 --bench-frames 10
```

> **Timing Note:** `--bench-replay` pre-decompresses and hydrates the `.gs.zst` header before timing (`setup=...ms`, excluded) and excludes `--warmup-frames` (`warmup_wall=...ms`, excluded) from `measured_wall` and per-frame `frame_total` / `cpu_submit` / `gpu_ts` percentiles. On Tier A GPUs, always cap `ExactFeedback` runs on heavy dumps with `--bench-frames 10`.
>
> **Dev Reference Baselines (RTX 5070 Laptop GPU, warm `disk_cache_hit=true`, `warmup=16`):**
> - `bench_w3_synth.gs.zst`: `DualSrcFast` (`20f`) `frame_total P50=43.622 ms`, `cpu_submit P50=4.588 ms`, `gpu_ts P50=0.562 ms`, `rp=60`; `ExactFeedback` (`10f`) `frame_total P50=73.905 ms`, `cpu_submit P50=34.890 ms`, `gpu_ts P50=23.060 ms`, `rp=33,608`.
> - `bench_w4_synth.gs.zst`: `DualSrcFast` (`20f`) `frame_total P50=56.735 ms`, `cpu_submit P50=30.842 ms`, `gpu_ts P50=20.929 ms`, `exact_feedback=60,000 [c_gt80=60,000]`, `rp=60,040`; `ExactFeedback` (`10f`) `frame_total P50=72.557 ms`, `cpu_submit P50=46.148 ms`, `gpu_ts P50=32.346 ms`, `rp=44,007`.

---

## Step 4 — LunarG Vulkan SyncVal Checklist (Developer Machine Only, Requires Vulkan SDK)

Whenever Vulkan barriers, targets, or render-pass scheduling change, verify **both** the positive control (proving the validation layer actively reports sync hazards) and the negative control (`0` bytes across all active `ps2-gs` Vulkan tests and synthetic dumps). Always pass an **absolute path** for `VK_KHRONOS_VALIDATION_LOG_FILENAME` because `cargo test` sets CWD to `crates\ps2-gs`:

```powershell
$env:VK_INSTANCE_LAYERS = "VK_LAYER_KHRONOS_validation"
$env:VK_KHRONOS_VALIDATION_VALIDATE_SYNC = "true"
$env:VK_KHRONOS_VALIDATION_SYNCVAL_SHADER_ACCESSES_HEURISTIC = "true"
$env:VK_KHRONOS_VALIDATION_REPORT_FLAGS = "error,warn"
$env:VK_KHRONOS_VALIDATION_DEBUG_ACTION = "VK_DBG_LAYER_ACTION_LOG_MSG"

# 1. Positive control (MUST emit SYNC-HAZARD-READ-AFTER-WRITE in local\syncval_pos.log):
$env:VK_KHRONOS_VALIDATION_LOG_FILENAME = "$PWD\local\syncval_pos.log"
Remove-Item -Force -ErrorAction SilentlyContinue $env:VK_KHRONOS_VALIDATION_LOG_FILENAME
cargo test -p ps2-gs --features vulkan --lib vulkan_syncval_positive_control_missing_barrier_triggers_hazard -- --ignored
Select-String -Path $env:VK_KHRONOS_VALIDATION_LOG_FILENAME -Pattern "SYNC-HAZARD-"

# 2. Negative control (MUST leave local\syncval_neg.log at 0 bytes):
$env:VK_KHRONOS_VALIDATION_LOG_FILENAME = "$PWD\local\syncval_neg.log"
Remove-Item -Force -ErrorAction SilentlyContinue $env:VK_KHRONOS_VALIDATION_LOG_FILENAME
cargo test -p ps2-gs --features vulkan --lib
(Get-Item $env:VK_KHRONOS_VALIDATION_LOG_FILENAME).Length
```

---

## Step 5 — What to Report Back

Paste the printed blocks verbatim (zero personal identifiers are emitted by the tools; synthetic dumps only — never include game-derived dumps):
1. `ps2-autotest --bench-ee-kernels --jit` (full table + `Host` + `GeoMean` + `Invariant` lines).
2. `ps2-autotest --bench --jit --tests-dir .\ps2autotests` (if run).
3. `ps2-gs-runner --list-gpus` and `--blend-sweep` summaries per GPU.
4. `ps2-gs-runner --bench-replay` Run 1 (cold/warm), Run 2 (`disk_cache_hit=true`), and `ExactFeedback` (`--bench-frames 10`) blocks per GPU across `bench_synth.gs.zst`, `bench_w3_synth.gs.zst`, and `bench_w4_synth.gs.zst`.
5. Note RAM total (e.g., `8 GB DDR4`), OEM fan/performance mode (if set), and whether fans ramped or thermal throttling occurred.

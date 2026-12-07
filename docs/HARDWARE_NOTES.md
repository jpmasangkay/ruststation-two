# PS2 Hardware Quirks & Verification Notes (`docs/HARDWARE_NOTES.md`)

This document records non-obvious PlayStation 2 hardware behaviors encountered during Phase 1 implementation, the exact `ps2autotests` suite and line numbers that verify each behavior, and whether the implementation is derived from a primary source (`ps2tek`, `ps2sdk`, `Play!`, or `ps2autotests` test code) or inferred from test vectors only (`"fits test vectors; may not generalize"`).

Every citation is labeled with its verification status from this session:

- **`FETCHED`**: The exact document page or source file was opened and read directly during this session.
- **`SEARCH-ONLY`**: Seen only in search results or from memory without opening the primary document in full.

---

## 1. R5900 Base Scalar ISA & Load/Store (`ee/interpreter.rs`)

### 1.1 32-Bit Scalar Shifts Sign-Extend Bit 31 Even When `shamt == 0`

- **Behavior**: All 32-bit scalar ALU and shift instructions (`ADD`, `ADDU`, `SUB`, `SUBU`, `ADDI`, `ADDIU`, `LUI`, `SLL`, `SRL`, `SRA`, `SLLV`, `SRLV`, `SRAV`) sign-extend bit 31 of the 32-bit result into bits `32..=63` of `GPR[rd]` while preserving bits `64..=127`. For variable shifts (`SRLV`, `SLLV`, `SRAV`) with `(GPR[rs] & 0x1F) == 0`, bit 31 of `GPR[rt]` is still sign-extended into bits `32..=63` (e.g., `SRLV` of `0x0000_0000_FFFF_8000` by `0` produces `0xFFFF_FFFF_FFFF_8000`).
- **Evidence**: `local/ps2autotests/tests/cpu/ee/alu.expected` line 713 (`srlv C_S16_MIN, C_S16_MIN: 0000133a 00001339 ffffffff ffff8000`, `FETCHED`) and lines 8–20 (`FETCHED`).
- **Source Classification**: **Primary source** (`ps2tek` `#eeinstructions` [`local/ps2tek/index.html`, `FETCHED`] & `ps2autotests` `cpu/ee/alu.cpp` [`FETCHED`]).

### 1.2 Integer Division by Zero and `i32::MIN / -1` (`DIV`, `DIVU`, `DIV1`, `DIVU1`, `PDIVW`, `PDIVUW`, `PDIVBW`)

- **Behavior**:
  - Signed 32-bit division by `0` sets `HI = sext32(dividend)` and `LO = 1` (if `dividend < 0`) or `-1` (if `dividend >= 0`).
  - Signed `i32::MIN / -1` (`0x8000_0000 / -1`) sets `HI = 0` and `LO = sext32(i32::MIN)` (`0xFFFF_FFFF_8000_0000`) without trapping.
  - Unsigned 32-bit division by `0` sets `HI = sext32(dividend)` and `LO = -1` (`0xFFFF_FFFF_FFFF_FFFF`).
  - Scalar `MULT`/`MULTU`/`DIV`/`DIVU` modify only `LO0`/`HI0` (`bits 0..=63`) and preserve `LO1`/`HI1` (`bits 64..=127`).
- **Evidence**: `local/ps2autotests/tests/cpu/ee/muldiv.expected` lines 6, 16, 18, 46 (`FETCHED`), and `local/ps2autotests/tests/cpu/ee_simd/muldiv.expected` lines 2–107 (`FETCHED`).
- **Source Classification**: **Primary source** (`ps2tek` `#eeinstructions` [`local/ps2tek/index.html`, `FETCHED`] & `ps2autotests` `cpu/ee/muldiv.cpp` [`FETCHED`]).

### 1.3 Unaligned Load Word Right (`LWR`) Conditional Sign-Extension

- **Behavior**: `LWR rt, offset(base)` sign-extends bit 31 into bits `32..=63` of `GPR[rt]` **only** when `(vaddr & 3) == 0` (when all 4 bytes of the 32-bit word are loaded). When `(vaddr & 3) != 0` (`1`, `2`, or `3`), `LWR` replaces only the lowest `4 - (vaddr & 3)` bytes of `GPR[rt]` and leaves bits `24..=63` unmodified.
- **Evidence**: `local/ps2autotests/tests/cpu/ee/lsu.expected` lines 76–80 (`FETCHED`).
- **Source Classification**: **Primary source** (`ps2tek` `#eeinstructions` [`local/ps2tek/index.html`, `FETCHED`] & `ps2autotests` `cpu/ee/lsu.cpp` [`FETCHED`]).

### 1.4 Branch Instructions Inside a Branch Delay Slot (`BEQ`/Scalar vs `BC1F`/`BC1T`/`BC1FL`/`BC1TL`)

- **Behavior**:
  - When a taken scalar branch/jump (`BEQ`, `J`, `JALR`, etc.) or a taken `COP1` Branch Likely (`BC1FL`, `BC1TL`) executes inside the delay slot of an already-taken branch, it overrides the pending branch target (`next_pc`), jumping to the inner branch's target immediately after the delay slot instruction (`Branch To Second Target - Work Inside Delay Slot`).
  - In `cpu/ee_fpu/branchdelay.elf` (`test_bc1t`), two back-to-back non-likely `BC1T` instructions following `C.EQ.S` execute the first branch's target instruction (`target1`, which sets `$t0 = 1`) as the delay slot of the second `BC1T` before jumping to the second `BC1T`'s target (`target4`, printing `bc1t -> bc1t: Branch To Second Target - Work Inside Delay Slot`).
- **Evidence**: `local/ps2autotests/tests/cpu/ee/branchdelay.expected` lines 1–20 (`FETCHED`) and `local/ps2autotests/tests/cpu/ee_fpu/branchdelay.expected` lines 1–5 (`FETCHED`).
- **Source Classification**:
  - Scalar and `BC1FL`/`BC1TL` delay-slot target override: **Primary source** (`ps2autotests` `cpu/ee/branchdelay.cpp` & `cpu/ee_fpu/branchdelay.cpp`, `FETCHED`).
  - Non-likely `BC1F`/`BC1T` delay-slot chaining (`StepOutcome::Cop1BranchTaken`): **Inferred from test vectors (`fits test vectors; may not generalize`)** — on real R5900 silicon this may alternatively be caused by a 2-instruction `C.<cond>.S -> BC1` pipeline hazard on `FCR31.C`.

---

## 2. R5900 `COP0` System Control & Performance Counters (`ee/cop0.rs`, `ee/interpreter.rs`)

### 2.1 `COP0.Perf` (`Reg 25`) Specifier Decoding (`MFPS`, `MTPS`, `MFPC`, `MTPC`) and `PCCR` Mask

- **Behavior**:
  - `MTPS rt, reg` (`opcode=0x10, rs=0x04, rd=25, bit 0=0, reg=(instr >> 1) & 0x1F`) writes `PCCR = GPR[rt] & 0x800F_FBFE` **only when `reg == 0`**; any non-zero `reg` (`1..=31`) is ignored.
  - `MFPS rt, reg` (`opcode=0x10, rs=0x00, rd=25, bit 0=0`) returns `sext32(PCCR)` for **all** `reg` values (`0..=31`).
  - `MTPC` / `MFPC` (`bit 0=1`) select `PCR0` for **even** `reg` (`(reg & 1) == 0`) and `PCR1` for **odd** `reg` (`(reg & 1) == 1`).
- **Evidence**: `local/ps2autotests/tests/cpu/ee_cop0/performance.cpp` & `performance.expected` lines 1–24 (`FETCHED`).
- **Source Classification**: **Primary source** (`ps2autotests` `cpu/ee_cop0/performance.cpp`, `FETCHED`).

---

## 3. R5900 `COP1` FPU & `ps2float` (`ps2-common/src/ps2float.rs`, `ee/cop1.rs`)

### 3.1 `ADD.S` / `SUB.S` Single Guard Bit and Absence of Sticky Bit

- **Behavior**: R5900 `ADD.S` and `SUB.S` align mantissas using a single guard bit (`25`-bit intermediate significand) with no round or sticky bit, and round toward zero after normalization. When `exp_diff >= 25`, the smaller operand shifts completely out to zero (e.g., `1.0 - 2^-26 = 1.0` `0x3F80_0000` instead of IEEE-754 `0x3F7F_FFFF`).
- **Evidence**: `local/ps2autotests/tests/cpu/ee_fpu/arithmetic.expected` lines 1–160 (`FETCHED`).
- **Source Classification**: **Primary source** (`Play!` BSD-2 `Source/ee/FpAddTruncate.cpp` [`FETCHED`] & `ps2autotests` `cpu/ee_fpu/arithmetic.cpp` [`FETCHED`]).

### 3.2 `MUL.S` / `MULA.S` Radix-4 Booth Multiplier Low-Group Truncation

- **Behavior**: When the second multiplier operand `ft` (`t`) has significand bits `sig2[1:0] >= 2` (which encodes a negative Radix-4 Booth digit `-2` or `-1` in the lowest 2-bit Booth group), the R5900 multiplier omits the `+1` two's-complement hot-one of that lowest partial product (`prod = sig1 * sig2 - 1` before shifting right by `23 + carry`, as implemented in `crates/ps2-common/src/ps2float.rs`). Consequently, multiplication is not commutative in the lowest bit for operands with `sig[1:0] >= 2`: `MUL.S(1.0, 0x3FFF_FFFF) = 0x3FFF_FFFE`, whereas `MUL.S(0x3FFF_FFFF, 1.0) = 0x3FFF_FFFF`.
- **Evidence**: `local/ps2autotests/tests/cpu/ee_fpu/muldiv.expected` lines 308, 311, 314–317 (`FETCHED`).
- **Source Classification**: **Inferred from test vectors (`fits test vectors; may not generalize`)**.

### 3.3 `MADD.S` / `MADDA.S` / `MSUB.S` / `MSUBA.S` Product-Overflow Immediate Saturation

- **Behavior**: When the intermediate product `fs * ft` in a multiply-accumulate instruction overflows biased exponent `255` (`0xFF`), the hardware MAC unit immediately saturates the entire operation result to `±0x7FFF_FFFF` (with the sign of `±(fs * ft)`) and sets `FCR31.O | FCR31.SO`, without adding or subtracting `ACC` (e.g., `MADD.S(acc = -MAX, fs = +MAX, ft = +MAX) = +MAX = 0x7FFF_FFFF`).
- **Evidence**: `local/ps2autotests/tests/cpu/ee_fpu/muldiv.expected` lines 57, 60, 63, 118, 121, 124, 178, 181, 191, 193, 204 (`FETCHED`).
- **Source Classification**: **Inferred from test vectors (`fits test vectors; may not generalize`)**.

### 3.4 `DIV.S`, `SQRT.S`, and `RSQRT.S` Rounding and Exception Flags

- **Behavior**:
  - `DIV.S` and `SQRT.S` only update `I` (Invalid) and `D` (Divide-by-zero) cause/sticky flags in `FCR31`; they never set `O` (Overflow) or `U` (Underflow) even when the quotient saturates to `±0x7FFF_FFFF` or flushes to `±0.0`.
  - `SQRT.S(-0.0)` and `SQRT.S(-denormal)` return `+0.0` (`0x0000_0000`, clearing bit 31) while setting `FCR31.I | FCR31.SI`.
  - `DIV.S` and `SQRT.S` compute a 25-bit significand (`1` guard bit) and round via `(q25 + 1) >> 1`.
  - `RSQRT.S(fs, ft)` computes a 24-bit rounded reciprocal significand `1 / sqrt(ft)` and multiplies `fs` by that 24-bit reciprocal before truncating to 24 bits.
- **Evidence**: `local/ps2autotests/tests/cpu/ee_fpu/fcr.expected` line 48 (`FETCHED`), `muldiv.expected` line 29 (`FETCHED`), and `sqrt.expected` lines 10–65 (`FETCHED`).
- **Source Classification**:
  - `DIV.S`/`SQRT.S` flag behavior and `SQRT.S(-0.0) -> +0.0`: **Primary source** (`ps2tek` `#eefpu` [`local/ps2tek/index.html`, `FETCHED`] & `ps2autotests` `fcr.cpp` / `sqrt.cpp` [`FETCHED`]).
  - Exact 25-bit guard-bit rounding formula `(x25 + 1) >> 1` for `DIV.S`/`SQRT.S`/`RSQRT.S`: **Inferred from test vectors (`fits test vectors; may not generalize`)**.

### 3.5 `FCR0` / `FCR31` Control Register Mirroring, Masking, and Cause Flag Clearing

- **Behavior**:
  - `CFC1 rt, fs` reads `FCR0` (`0x0000_2E30`) for `fs = 0..=15` and `FCR31` for `fs = 16..=31`.
  - `CTC1 rt, fs` modifies `FCR31` only when `fs == 31`, applying writable mask `0x0083_C078` and hardwired bits `0x0100_0001`; writes with `fs != 31` are ignored.
  - `ABS.S`, `NEG.S`, `MAX.S`, and `MIN.S` clear the `I, D, O, U` cause bits in `FCR31` without flushing denormal operands; `MOV.S`, `CVT.W.S`, `CVT.S.W`, and `C.<cond>.S` leave `I, D, O, U` unchanged.
- **Evidence**: `local/ps2autotests/tests/cpu/ee_fpu/fcr.expected` lines 3–29 (`FETCHED`), `transfer.expected` line 20 (`FETCHED`), and `arithmetic.expected` (`FETCHED`).
- **Source Classification**: **Primary source** (`ps2tek` `#eefpu` [`local/ps2tek/index.html`, `FETCHED`] & `ps2autotests` `cpu/ee_fpu/{fcr,transfer,arithmetic}.cpp` [`FETCHED`]).

---

## 4. R5900 Multimedia Instructions (`ee/mmi.rs`)

### 4.1 `PHMSBH` Upper-Word Bitwise Inversion in `LO` / `HI`

- **Behavior**: `PHMSBH rd, rs, rt` (`MMI2` `shamt = 0x15`) computes `r[i] = p[2*i + 1] - p[2*i]` for each pair of 16-bit signed products (`i = 0..3`). In `LO` and `HI`, the lower 32-bit word of each 64-bit half receives `r[i]`, while the upper 32-bit word receives the bitwise NOT `!(p[2*i + 1] as u32)` (whereas `PHMADH` stores `p[2*i + 1] as u32` uninverted).
- **Evidence**: `local/ps2autotests/tests/cpu/ee_simd/muldiv.expected` lines 145–171 (`phmsbh` followed by `pmfhl.uw`, `FETCHED`).
- **Source Classification**: **Primary source** (`ps2autotests` `cpu/ee_simd/muldiv.cpp` & `muldiv.expected`, `FETCHED`).

---

## 5. EE 10-Channel DMAC & Scratchpad DMA (`bus/dmac.rs`)

### 5.1 `D8_SADR` / `D9_SADR` Masking (`0x3FF0`) and `D8_MADR` / `D9_MADR` Bit-31 Masking

- **Behavior**:
  - `SADR` on `fromSPR` (`D8`) and `toSPR` (`D9`) is masked with `0x3FF0` on register writes and wraps modulo `0x4000` (`(sadr + 16) & 0x3FF0`) during transfers.
  - `MADR` on `fromSPR` (`D8`) and `toSPR` (`D9`) clears bit 31 (`0x8000_0000`, the Scratchpad selection bit valid on other channels) as well as bits `0..=3` (`val & 0x7FFF_FFF0`).
- **Evidence**: `local/ps2autotests/tests/dma/spr/normal.expected` lines 2–36 (`FETCHED`) and `local/ps2autotests/tests/dma/spr/chain.expected` lines 2–25 (`FETCHED`).
- **Source Classification**: **Primary source** (`ps2tek` `#dmacchannels` [`local/ps2tek/index.html`, `FETCHED`] & `ps2autotests` `dma/spr/{normal,chain}.cpp` [`FETCHED`]).

### 5.2 `D_SQWC` 8-Bit Field Widths (`SQWC` / `TQWC`) and Interleave `MADR` Advancement

- **Behavior**:
  - In `D_SQWC` (`0x1000_E030`), `SQWC` (`bits 0..=7`) and `TQWC` (`bits 16..=23`) are 8-bit fields (`& 0xFF`).
  - In Interleave Mode (`CHCR.MOD == 2`), each slice transfers `TQWC` quadwords (advancing both `MADR` and `SADR` by `TQWC * 16` and decrementing `QWC` by `TQWC`) and then skips `SQWC` quadwords on `MADR` (`MADR += SQWC * 16`), including after the final slice when `QWC` reaches `0`.
- **Evidence**: `local/ps2autotests/tests/dma/spr/interleave.expected` lines 40–628 (`skip = 256` -> `0`, `skip = 257` -> `1`, `transfer = 257` -> `1`, and `MADR` delta warnings, `FETCHED`).
- **Source Classification**: **Primary source** (`ps2tek` `#dmacio` [`local/ps2tek/index.html`, `FETCHED`] & `ps2autotests` `dma/spr/interleave.cpp` [`FETCHED`]).

### 5.3 Source Chain `TADR` Update on `END` / `RET` vs `REFE` / `REF` and `CHCR.TIE` Tag Interrupts

- **Behavior**:
  - In Source Chain Mode (`CHCR.MOD == 1`), `REFE` (`ID = 0`) and `REF` (`ID = 3`) set `MADR = tag.ADDR` and advance `TADR += 16`, whereas `END` (`ID = 7`) and `RET` (`ID = 6` when `CHCR.ASP == 0`) set `MADR = TADR + 16` and leave `TADR` pointing at the `END`/`RET` tag.
  - When `CHCR.TIE == 1` (bit 7) and the active DMATag has `IRQ == 1` (bit 31 of low word), the channel terminates (`CHCR.STR = 0`, `D_STAT.CISn = 1`) immediately after transferring the tag's `QWC` payload.
- **Evidence**: `local/ps2autotests/tests/dma/dmac/tagintr.expected` lines 2–9 (`FETCHED`) and `local/ps2autotests/tests/dma/spr/chain.expected` lines 4, 9, 15 (`FETCHED`).
- **Source Classification**: **Primary source** (`ps2tek` `#dmactags` [`local/ps2tek/index.html`, `FETCHED`] & `ps2autotests` `dma/dmac/tagintr.cpp` [`FETCHED`]).

### 5.4 DMA Transfer Data Movement at Start with Cycle-Driven Deferred Completion

- **Behavior**:
  - When a channel transfer is triggered (`CHCR.STR = 1` in `EeDmac::start_channel_transfer`), the payload data copy (`RDRAM <-> Scratchpad`) and channel pointer/counter updates (`MADR`, `SADR`, `TADR`, `QWC`, `CHCR.TAG`, `CHCR.ASP`) occur immediately at transfer start, while `CHCR.STR` stays `1` and `D_STAT.CIS[ch]` stays `0`.
  - A `HardwareEventKind::DmacChannelComplete(ch)` event is scheduled on `bus.scheduler` for `((qwc_transferred + tags_read).max(1) * 2)` EE cycles in the future (`1 BUSCLK = 2 EE cycles` per QWC/tag, `ps2tek` `#dmac`, `FETCHED`).
  - `bus.scheduler` is advanced strictly by executed EE CPU cycles (`EeCpuState::step` and `step_hle` call `bus.step_timers(1)` after every executed EE instruction, which calls `self.scheduler.advance(1)` and pops due events). Polling `CHCR` (`EeDmac::read32(&self, paddr)`) is a pure read and never skips time forward.
  - When `DmacChannelComplete(ch)` becomes due and is popped in `bus.step_timers`, `EeDmac::complete_channel(ch)` clears `CHCR.STR` to `0` and sets `D_STAT.CIS[ch]` to `1`.
- **Evidence**: `ps2tek` (`https://psi-rockin.github.io/ps2tek/#dmac`, `local/ps2tek/index.html`, `FETCHED`), `local/ps2autotests/tests/dma/dmasend.cpp` lines 31–34 & 60–63 (`while (--i > 0 && chan->chcr.Ongoing())`, `FETCHED`), and `dma/dmac/cpcond.expected` / `tagintr.expected` (`FETCHED`).
- **Source Classification**: **Primary source** for `1 QWC / BUSCLK` (`2 EE cycles / QWC`) rate (`ps2tek` `#dmac`, `FETCHED`); **Phase 1 architectural simplification** for moving the payload bytes upfront at transfer start while deferring `CHCR.STR = 0` and `D_STAT.CIS[ch] = 1` to the cycle-accurate completion event.

---

## 6. R3000A IOP CPU, Load Delay Slot, and `.irx` Relocations (`crates/ps2-core/src/iop/`)

### 6.1 R3000A 1-Instruction Load Delay Slot & Delay-Slot Overwrite Cancellation

- **Behavior**:
  - Unlike the R5900 EE (which has hardware interlocks on loads), the R3000A IOP (`MIPS I`) has a 1-instruction architectural load delay slot for `LB`, `LBU`, `LH`, `LHU`, `LW`, `LWL`, `LWR`, and `MFC0`.
  - The instruction immediately following a load (`N + 1`, the load delay slot) reads the **old** value of the target register `rt`.
  - If the load delay slot instruction `N + 1` itself writes to `rt` (either via an ALU/link write such as `ori $t0, $0, 0` or by queuing a new load targeting `rt`), the pending load from instruction `N` is **cancelled** so that `N + 1`'s write wins.
  - When `LWL` and `LWR` are executed back-to-back targeting the same register `rt`, the second instruction merges against the in-flight `PendingLoad` value from the first instruction rather than the stale architectural register value.
- **Evidence**: `local/ps2autotests/tests/cpu/iop/lsudelay.c` and `lsudelay.expected` lines 2–10 (`lb 0: 00000000`, `lw 0: 00000000`, `lb 1: 11223344`, `lw 1: 11223344`, `ld 1: 13371337 00000000`, `lw then branch: 2`, `FETCHED`), and `local/ps2autotests/tests/cpu/iop/lsu.expected` lines 56–68 (`FETCHED`).
- **Source Classification**: **Primary source** (`ps2autotests` `cpu/iop/lsudelay.c` & `cpu/iop/lsu.c`, `FETCHED`).

### 6.2 R3000A Branch-and-Link Register Write Order vs. Branch Delay Slot

- **Behavior**:
  - `JAL`, `JALR`, `BLTZAL`, and `BGEZAL` write the link register (`$ra` or `rd`) during the branch instruction **before** the branch delay slot instruction executes, so if the delay slot modifies the link register (`li $ra, 2`), the delay slot's write overwrites the return address.
  - For `JALR rd, rs` where `rd == rs`, `rs` is read as the branch target before `rd` is overwritten with `inst_pc + 8`.
  - `BLTZAL` (`REGIMM` `rt = 0x10`) and `BGEZAL` (`REGIMM` `rt = 0x11`) write `$ra = inst_pc + 8` unconditionally, even when the branch condition is false.
- **Evidence**: `local/ps2autotests/tests/cpu/iop/branchdelay.expected` lines 2–10 (`FETCHED`) and `local/ps2autotests/tests/cpu/iop/branch.expected` lines 57–83 & 144–170 (`FETCHED`).
- **Source Classification**: **Primary source** (`ps2autotests` `cpu/iop/{branch,branchdelay}.c`, `FETCHED`).

### 6.3 R3000A `DIV` / `DIVU` Corner Cases and Non-Stalling `MFHI` / `MFLO`

- **Behavior**:
  - Signed `DIV` by zero (`rt == 0`): `HI = rs`; `LO = 0xFFFF_FFFF` (`-1`) if `(rs as i32) >= 0`, else `0x0000_0001` (`+1`).
  - Signed `DIV` overflow (`0x8000_0000 / -1`): `HI = 0x0000_0000`, `LO = 0x8000_0000`.
  - Unsigned `DIVU` by zero (`rt == 0`): `HI = rs`, `LO = 0xFFFF_FFFF`.
  - `MFHI` and `MFLO` have no architectural delay slot (`hilodelay.expected` lines 2–5, `FETCHED`).
- **Evidence**: `local/ps2autotests/tests/cpu/iop/muldiv.expected` lines 2–58 (`FETCHED`) and `local/ps2autotests/tests/cpu/iop/hilodelay.expected` lines 2–5 (`FETCHED`).
- **Source Classification**: **Primary source** (`ps2autotests` `cpu/iop/{muldiv,hilodelay}.c`, `FETCHED`).

### 6.4 IOP `.irx` (`ET_SCE_IOPRELEXEC = 0xFF80`) Pre-Linked Addends and `.iop.import` Stubs

- **Behavior**:
  - In IOP `.irx` binaries (`e_type = 0xFF80`), the `PT_LOAD` segment is linked at virtual address `0x0000_0000` with internal symbol values already encoded into the instruction/data words at `r_offset`; relocating the module to `base_addr` (`0x0001_0000`) adds `base_addr` to each `SHT_REL` target (`R_MIPS_32`, `R_MIPS_26`, and paired `R_MIPS_HI16` / `R_MIPS_LO16`).
  - Import stub tables in `.text` start with a 20-byte header (`0x41E0_0000`, `0`, `version`, 8-byte module name) followed by 8-byte function stubs (`0x03E0_0008` `jr $ra`; `0x2400_xxxx` `addiu $zero, $zero, import_index`).
- **Evidence**: `local/ps2autotests/tests/cpu/iop/*.irx` ELF headers, `SHT_REL` sections, and `.iop.import` tables (`FETCHED`).
- **Source Classification**: **Primary source** (`ps2autotests` `cpu/iop/*.irx` binaries, `FETCHED`).

---

## 7. LLE BIOS Boot Register Stubs & IOP Subsystems (`Task 6b` Rounds 1 & 2)

### 7.1 EE DMAC `0x1000_F500` Undocumented Control Latch (`EeDmac::d_f500`)

- **Behavior**:
  - Backed by a 32-bit R/W latch (`EeDmac::d_f500`, reset `0`) at physical address `0x1000_F500` in the `0x1000_F5xx` DMAC disable/enable register block (`D_ENABLER` `0x1000_F520`, `D_ENABLEW` `0x1000_F590`).
- **Evidence**: Hit on Round 1 Iteration 1 of coupled LLE BIOS boot (`EE PC = 0xBFC0_0838`, `sw $v0, 0($v1)` with `$v1 = 0xB000_F500`, `val = 0x0000_0001`). The BIOS only writes to `0x1000_F500` here and does not branch on reading it.
- **Source Classification**: `TODO(verify)` / `GUESS` for readback behavior (`ps2tek` `#dmacio` [`local/ps2tek/index.html`, `FETCHED`] documents `0x1000_F520` and `0x1000_F590` in the `0x1000_F5xx` block, but omits `0x1000_F500`).

### 7.2 EE Serial I/O (`EeSio`, `0x1000_F100..=0x1000_F1C0`)

- **Behavior**:
  - Implements the Emotion Engine UART control/status registers (`0x1000_F100` `SIO_LCR`, `0x1000_F110` `SIO_LSR`, `0x1000_F120` `SIO_IER`, `0x1000_F130` `SIO_ISR` with write-1-to-clear on bits `0..=2`, `0x1000_F140` `SIO_FCR`, `0x1000_F150` `SIO_BGR`, `0x1000_F180` `SIO_TXFIFO` / `KPUTCHAR` stdout capture, and `0x1000_F1C0` `SIO_RXFIFO`).
- **Evidence**: Hit on Round 1 Iteration 2 of LLE BIOS boot (`EE PC = 0x9FC4_2F9C`, `paddr = 0x1000_F100`, `val = 0x0000_0020`), immediately preceding EE serial console output.
- **Source Classification**: **Primary source** (`ps2tek` `#iomaps` [`local/ps2tek/index.html` line 212, `FETCHED`] for `0x1000_F180` `KPUTCHAR`; `ps2sdk` `ee/kernel/include/sio.h` & `ee/kernel/src/sio.c` [`FETCHED`]).

### 7.3 IOP Mode & Bootstrap Register (`0x1F80_1450`, `GM_IF`)

- **Behavior**:
  - Backed by `Bus::iop_gm_if: u32` (initialized to `0` on reset = PS2 R3000A mode). Early IOP BIOS reset code (`IOP PC = 0xBFC0_2040`) and the `intrman` module read `0xBF80_1450` and test bit 3 (`0x0008`) to branch between native PS2 IOP initialization (`bit 3 == 0`) and PS1 backwards-compatibility mode (`bit 3 == 1`).
- **Evidence**: Hit on Round 1 Iteration 3 of LLE BIOS boot (`IOP PC = 0xBFC0_2040`, `lw $t0, 5200($t0)` at `paddr = 0x1F80_1450`).
- **Source Classification**: **Primary source** (`ps2sdk` `common/include/iop_regs.h` line 55 [`FETCHED`], `common/include/iop_mmio_hwport.h` line 213 [`FETCHED`], `iop/system/intrman/src/intrman.c` lines 51–65 [`FETCHED`], and `ps2tek` `#ps1drv` / `#iop` [`local/ps2tek/index.html` lines 5095, 5297, `FETCHED`], noting `1F801570.3` on line 5095 of `ps2tek` is a digit-transposition typo for `1F801450.3`).

### 7.4 IOP Sub-System Bus Controller (`IopSsbusc`, `0x1F80_1000..=0x1F80_1023`, `0x1F80_1060`, `0x1F80_1400..=0x1F80_1423`)

- **Behavior**:
  - Backed by `IopSsbusc` (`memctrl1: [u32; 9]` at `0x1F80_1000..=0x1F80_1023`, `ram_size: u32` at `0x1F80_1060`, and `ssbus_ext: [u32; 9]` at `0x1F80_1400..=0x1F80_1423`).
  - At `IOP PC = 0xBFC0_20C4`, the BIOS performs a read-modify-write on `0x1F80_1010` (`lw $t3, 0($t1); andi $t3, $t3, 0x1000; or $t2, $t2, $t3; sw $t2, 0($t1)`) to preserve bit 12 (`ATYP`: `0 = 8-bit`, `1 = 16-bit`) while updating the BIOS ROM delay/size fields. It does not branch on the value read from `0x1F80_1010`.
- **Evidence**: Hit on Round 1 Iteration 4 of LLE BIOS boot (`IOP PC = 0xBFC0_20C4`, `paddr = 0x1F80_1010`).
- **Source Classification**: **Primary source** (`ps2sdk` `iop/system/ssbusc/include/ssbusc.h` lines 35–42 [`FETCHED`], `iop/system/ssbusc/src/ssbusc.c` [`FETCHED`], and `common/include/iop_mmio_hwport.h` [`FETCHED`]; `psx-spx` Memory Control 1/2 [`SEARCH-ONLY`]).

### 7.5 IOP Expansion Region 2 `POST2` Diagnostic Latch (`0x1F80_2070`)

- **Behavior**:
  - Backed by `Bus::iop_post2: u32` at `0x1F80_2070` (`A_IOP_UNK_2070` / `HW_POST2` power-on self-test diagnostic status latch).
- **Evidence**: Hit on Round 1 Iteration 5 of LLE BIOS boot (`IOP PC = 0xBFC0_20E8`, `paddr = 0x1F80_2070`, `val = 0x0000_00FC`). Write-only during boot; the BIOS does not branch on reading it.
- **Source Classification**: **Primary source** for register address (`ps2sdk` `common/include/iop_mmio_hwport.h` line 231, `FETCHED`); `TODO(verify)` for hardware LED/POST decoding.

### 7.6 IOP DMA Priority, Interrupt Control & Channel Registers (`IopDmacControl`, `0x1F80_1080..=0x1F80_10F4`, `0x1F80_1500..=0x1F80_157C`, `0x1F80_15F0`)

- **Behavior**:
  - Implements per-channel `Dn_MADR`, `Dn_BCR`, `Dn_CHCR`, `Dn_TADR` for channels `0..6` (`0x1F80_1080..=0x1F80_10EC`) and channels `7..12` (`0x1F80_1500..=0x1F80_155C`), auxiliary registers `0x1F80_1560..=0x1F80_1568` (`ch_aux_4_9_a` for `SIF0`, `SIF1`, `SPU`), `DPCR` (`0x1F80_10F0`, reset `0x0777_7777`), `DICR` (`0x1F80_10F4`, bits `24..=30` write-1-to-clear, bit `31` computed as `DICR.15 | (DMACINTEN.0 && DICR.23 && (DICR.24..30 != 0 || DICR2.24..29 != 0))`), `DPCR2` (`0x1F80_1570`), `DICR2` (`0x1F80_1574`, bits `24..=29` write-1-to-clear), `DMACEN` (`0x1F80_1578`, bit `0`), `DMACINTEN` (`0x1F80_157C`, bits `0..=1`), and `DPCR3` (`0x1F80_15F0`).
  - Any write to `Dn_CHCR` with bit 24 (`Start/Busy = 0x0100_0000`) set records an `UnimplementedIopRegister` error until the corresponding peripheral DMA transfer is implemented.
- **Evidence**: Hit on Round 1 Iteration 6 (`IOP PC = 0xBFC0_20E8`, `paddr = 0x1F80_10F0`, `val = 0x0777_7777`) and Round 2 Iteration 2 (`IOP PC = 0x0000_6A84` inside `dmacman._start`, `paddr = 0x1F80_15F0`, `val = 0x0000_0777`).
- **Source Classification**: **Primary source** (`ps2tek` `#iopdma` [`local/ps2tek/index.html` lines 3965–4118, `FETCHED`] and `ps2sdk` `iop/system/dmacman/src/dmacman.c` lines 20–73, 108–739 [`FETCHED`]).

### 7.7 EE RDRAM Memory Controller Hub (`RdramMch`, `0x1000_F400..=0x1000_F4F0`)

- **Behavior**:
  - Extends `RdramMch` beyond `0x1000_F430` (`MCH_RICM`) and `0x1000_F440` (`MCH_DRD`) with a 16-word `regs: [u32; 16]` array covering the remaining 16-byte-aligned MCH control/timing slots in `0x1000_F400..=0x1000_F4F0` (such as `0x1000_F410`).
- **Evidence**: Hit on Round 1 Iteration 7 of LLE BIOS boot (`EE PC = 0x9FC4_11B4` inside `# Initialize memory`, `sw $zero, 0($v1)` at `paddr = 0x1000_F410`).
- **Source Classification**: **Primary source** for `0x1000_F430` and `0x1000_F440` (`ps2tek` `#eerdram` [`local/ps2tek/index.html` lines 700–754, `FETCHED`]); `TODO(verify)` / `GUESS` for the remaining 16-byte-aligned slots in `0x1000_F400..=0x1000_F4F0`.

### 7.8 IOP `COP0.SR.IsC` Cache Isolation & `KSEG2` Cache Control (`0xFFFE_0130..=0xFFFE_014F`)

- **Behavior**:
  - When `COP0.SR` bit 16 (`IsC = 0x0001_0000`, Isolate Cache) is set on the R3000A IOP, data loads and stores (`LB`, `LBU`, `LH`, `LHU`, `LW`, `LWL`, `LWR`, `SB`, `SH`, `SW`, `SWL`, `SWR`) target the isolated cache lines/tags and do not read or overwrite `Bus::iop_ram`. Without `IsC` isolation, the IOP BIOS `FlushIcache()` / `FlushDcache()` routines overwrite the first 4 KB of IOP RAM (`0x0000_0000..=0x0000_0FFF`) with zeros during boot.
  - `Bus::iop_translate_addr` preserves `KSEG2` addresses (`vaddr >= 0xC000_0000`) instead of masking with `0x1FFF_FFFF` (which would otherwise alias `0xFFFE_0130` into BIOS ROM at `0x1FFE_0130`), and maps `0xFFFE_0130..=0xFFFE_014F` to `Bus::iop_cache_ctrl: [u32; 8]`.
- **Evidence**: Hit on Round 1 Iteration 8 of LLE BIOS boot (`IOP PC = 0x0000_0078` prior to `IsC` isolation, and `IOP PC = 0xBFC0_20E8` writing `0xFFFE_0130` / `0xFFFE_0140` / `0xFFFE_0144`).
- **Source Classification**: **Primary source** for R3000A `COP0.SR.IsC` cache isolation and `FFFE0000h (KSEG2) Cache control` (`ps2tek` `#memorymap` line 106 & `#iop` line 5326 [`local/ps2tek/index.html`, `FETCHED`]); `TODO(verify)` for individual bitfields of `0xFFFE_0130..=0xFFFE_014F`.

### 7.9 IOP Interrupt Controller (`IopIntc`, `0x1F80_1070..=0x1F80_1078`) & `COP0.Cause.IP2`

- **Behavior**:
  - `0x1F80_1070` (`I_STAT`): 32-bit interrupt status register with **write-0-to-clear** semantics (`self.stat &= val & 0x03FF_FFFF`).
  - `0x1F80_1074` (`I_MASK`): 32-bit interrupt mask register (`0` = disabled, `1` = enabled).
  - `0x1F80_1078` (`I_CTRL`): global interrupt enable (bit 0). **Reading `I_CTRL` returns bit 0 and clears bit 0 to `0`**, atomically disabling IOP interrupts (`CpuSuspendIntr` / `CpuDisableIntr`).
  - When `I_CTRL.0 != 0 && (I_STAT & I_MASK) != 0`, `IopIntc` asserts **`COP0.Cause.IP2` (bit 10, `0x0400`)**, which triggers an IOP `Int` (`Excode = 0x00`) exception when `COP0.Status.IEc == 1` (bit 0) and `COP0.Status.IM2 == 1` (bit 10).
  - **Primary-source conflict resolved**: `ps2tek` `#iopint` (`local/ps2tek/index.html` line 3960, `FETCHED`) writes `COP0.Cause:8` and `COP0.Status:8`, whereas MIPS I R3000A architecture and `ps2sdk` `iop/system/intrman/src/intrman.c` lines 838–843 & 1216–1220 (`FETCHED`) prove that bits `9:8` (`0x0300`) are software interrupt bits (`IP0`/`IP1`) and `IopIntc` asserts bit `10` (`IP2 = 0x0400`, enabled by `ori $t0, $t0, 0x404` in `syscall_handler_08_CpuEnableIntr`).
- **Evidence**: Hit on Round 2 Iteration 1 of LLE BIOS boot (`IOP PC = 0x0000_3D88` inside `intrman._start`, `paddr = 0x1F80_1074`, `val = 0x0000_0000`).
- **Source Classification**: **Primary source** (`ps2tek` `#iopint` [`local/ps2tek/index.html` lines 3916–3961, `FETCHED`] and `ps2sdk` `iop/system/intrman/src/intrman.c` lines 201–258, 816–875, 1216–1220 [`FETCHED`]).

---

## 8. Task 6b Complete Stub Audit Table (Rounds 1 & 2)

| Iteration | Physical Address Range                                                        | Subsystem / Struct                                                         | Behavior & Reset Value                                                                                                                                                   | Value Returned on Reads                                                                                                       | BIOS Branches on Read Value?                                                                                                                                        | Classification & Primary Source Evidence (`FETCHED` / `SEARCH-ONLY` / `GUESS`)                                                                                                                                                                                                                          |
| :-------- | :---------------------------------------------------------------------------- | :------------------------------------------------------------------------- | :----------------------------------------------------------------------------------------------------------------------------------------------------------------------- | :---------------------------------------------------------------------------------------------------------------------------- | :------------------------------------------------------------------------------------------------------------------------------------------------------------------ | :------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| **R1.1**  | `0x1000_F500` (EE)                                                            | `EeDmac::d_f500`                                                           | 32-bit R/W latch; reset `0x0000_0000`. Written with `1` at `EE PC = 0xBFC0_0838`.                                                                                        | Last 32-bit value written (`0` at reset).                                                                                     | **No** (write-only during boot).                                                                                                                                    | **`GUESS` / `TODO(verify)`**: `ps2tek` `#dmacio` (`local/ps2tek/index.html` lines 1675–1681, `FETCHED`) documents `0x1000_F520` (`D_ENABLER`) and `0x1000_F590` (`D_ENABLEW`), but omits `0x1000_F500`.                                                                                                 |
| **R1.2**  | `0x1000_F100..=0x1000_F1C0` (EE)                                              | `EeSio` (`LCR`, `LSR`, `IER`, `ISR`, `FCR`, `BGR`, `TXFIFO`, `RXFIFO`)     | `LCR`/`LSR`/`IER`/`FCR`/`BGR`/`RXFIFO` 32-bit R/W (reset `0`); `SIO_ISR` (`0x1000_F130`) bits `0..=2` W1C; `SIO_TXFIFO` (`0x1000_F180`) appends byte to `stdout_buffer`. | `0x1000_F130` (`SIO_ISR`) returns `0` (`TX FIFO` empty / ready); `0x1000_F180` returns `0`; others return last written value. | **Yes (Steering on `0x1000_F130` `SIO_ISR`)**: EE BIOS `sio_putc` polls `(_lw(SIO_ISR) & 0xF000) == 0x8000` (TX FIFO full) before each byte write to `0x1000_F180`. | **Primary source (`FETCHED`)**: `ps2sdk` `ee/kernel/include/sio.h` & `ee/kernel/src/sio.c` lines 123–133 (`FETCHED`) and `ps2tek` `#iomaps` (`local/ps2tek/index.html` line 212, `FETCHED`).                                                                                                            |
| **R1.3**  | `0x1F80_1450` (IOP)                                                           | `Bus::iop_gm_if` (`GM_IF`)                                                 | 32-bit R/W latch; reset `0x0000_0000`.                                                                                                                                   | `0x0000_0000` on reset (bit 3 = `0` -> PS2 mode; bit 31 = `0` -> MIPS R3000A); last written value after writes.               | **Yes (Steering)**: `IOP PC = 0xBFC0_2040` and `intrman._start` branch on bit 3 (`0` = PS2 IOP bootstrap, `1` = PS1 mode); `eeconf` checks bit 31.                  | **Primary source (`FETCHED`)**: `ps2sdk` `iop/system/intrman/src/intrman.c` lines 51–65 (`FETCHED`), `common/include/iop_mmio_hwport.h` line 213 (`FETCHED`), `common/include/iop_regs.h` line 55 (`FETCHED`), and `ps2tek` `#ps1drv` / `#iop` (`local/ps2tek/index.html` lines 5095, 5297, `FETCHED`). |
| **R1.4**  | `0x1F80_1000..=0x1F80_1023`, `0x1F80_1060`, `0x1F80_1400..=0x1F80_1423` (IOP) | `IopSsbusc` (`memctrl1`, `ram_size`, `ssbus_ext`)                          | 32-bit R/W arrays; reset `0x0000_0000`.                                                                                                                                  | Last 32-bit value written (`0` at reset). At `IOP PC = 0xBFC0_20C4`, RMW on `0x1F80_1010` preserves bit 12 (`ATYP`).          | **No**: The loop at `0xBFC0_20AC..0xBFC0_20D8` branches on the ROM init table opcodes at `0xBFC1_4200`, never on the value read from `0x1F80_1010`.                 | **Primary source (`FETCHED`)**: `ps2sdk` `iop/system/ssbusc/include/ssbusc.h` lines 35–42 (`FETCHED`), `iop/system/ssbusc/src/ssbusc.c` (`FETCHED`), and `common/include/iop_mmio_hwport.h` (`FETCHED`).                                                                                                |
| **R1.5**  | `0x1F80_2070` (IOP)                                                           | `Bus::iop_post2` (`POST2`)                                                 | 8/16/32-bit R/W latch; reset `0x0000_0000`. Written with `0xFC` at `IOP PC = 0xBFC0_20E8`.                                                                               | Last written value (`0` at reset).                                                                                            | **No** (write-only diagnostic POST code during boot).                                                                                                               | **Primary source (`FETCHED`)** for address (`ps2sdk` `common/include/iop_mmio_hwport.h` line 231, `FETCHED`); `TODO(verify)` for external POST display decoding.                                                                                                                                        |
| **R1.6**  | `0x1F80_10F0..=0x1F80_10F4`, `0x1F80_1570..=0x1F80_157C` (IOP)                | `IopDmacControl` (`DPCR`, `DICR`, `DPCR2`, `DICR2`, `DMACEN`, `DMACINTEN`) | `DPCR` reset `0x0777_7777`; others reset `0`. `DICR` bits `24..=30` & `DICR2` bits `24..=29` W1C; `DICR.31` master flag computed from `DICR`/`DICR2`/`DMACINTEN`.        | Architectural register state (`DPCR = 0x0777_7777` at reset).                                                                 | **No** during boot init (written by ROM init table and `dmacman._start`; read-modify-written by `sceEnableDMAChannel`).                                             | **Primary source (`FETCHED`)**: `ps2tek` `#iopdma` (`local/ps2tek/index.html` lines 4051–4118, `FETCHED`) and `ps2sdk` `iop/system/dmacman/src/dmacman.c` (`FETCHED`).                                                                                                                                  |
| **R1.7**  | `0x1000_F400..=0x1000_F4F0` (EE, 16B-aligned slots except `F430`/`F440`)      | `RdramMch::regs`                                                           | 32-bit R/W slots; reset `0x0000_0000`. `0x1000_F430` (`MCH_RICM`) & `0x1000_F440` (`MCH_DRD`) use full RDRAM init state machine from Task 2.                             | Last written 32-bit value (`0` at reset) for non-`F430`/`F440` slots.                                                         | **Yes (Steering on `F430`/`F440` only, verified in Task 2)**; **No** on `0x1000_F410` (written with `0` at `EE PC = 0x9FC4_11B4`).                                  | **Primary source (`FETCHED`)** for `0x1000_F430`/`0x1000_F440` (`ps2tek` `#eerdram` lines 700–754, `FETCHED`); **`GUESS` / `TODO(verify)`** for remaining `0x1000_F4xx` slots.                                                                                                                          |
| **R1.8**  | `0xFFFE_0130..=0xFFFE_014F` (IOP `KSEG2`) & `COP0.SR.IsC`                     | `Bus::iop_cache_ctrl` & `IopCpuState`                                      | `0xFFFE_0130..=0xFFFE_014F` 32-bit R/W array (reset `0`); `COP0.SR.IsC` (bit 16) isolates cache loads/stores from `iop_ram`.                                             | `0` when reading isolated I/D-cache tags/lines with `SR.IsC == 1`; last written value for `0xFFFE_0130..=0xFFFE_014F`.        | **No** (used by `FlushIcache` / `FlushDcache` to clear cache tags without zeroing `iop_ram`).                                                                       | **Primary source (`FETCHED`)**: `ps2tek` `#memorymap` line 106 & `#iop` line 5326 (`local/ps2tek/index.html`, `FETCHED`).                                                                                                                                                                               |
| **R2.1**  | `0x1F80_1070..=0x1F80_1078` (IOP)                                             | `IopIntc` (`I_STAT`, `I_MASK`, `I_CTRL`)                                   | Reset `0`; `I_STAT` write-0-to-clear; `I_MASK` R/W; `I_CTRL` bit 0 R/W where **read clears bit 0**. Asserts `COP0.Cause.IP2` (bit 10).                                   | `I_STAT`, `I_MASK`, and old `I_CTRL.0` (before clearing `I_CTRL.0` to `0`).                                                   | **Yes (Steering)**: `intrman` `CpuSuspendIntr` branches on old `I_CTRL.0`, and IRQ dispatcher branches on `I_STAT & I_MASK`.                                        | **Primary source (`FETCHED`)**: `ps2tek` `#iopint` (`local/ps2tek/index.html` lines 3916–3961, `FETCHED`) and `ps2sdk` `iop/system/intrman/src/intrman.c` lines 201–258, 816–875 (`FETCHED`).                                                                                                           |
| **R2.2**  | `0x1F80_1080..=0x1F80_10EC`, `0x1F80_1500..=0x1F80_1568`, `0x1F80_15F0` (IOP) | `IopDmacControl` (`channels[0..12]`, `ch_aux_4_9_a`, `dpcr3`)              | Reset `0`; `MADR`/`TADR` masked to 24 bits (`0x00FF_FFFF`); `BCR`/`CHCR`/`ch_aux_4_9_a`/`dpcr3` 32-bit R/W. Writing `CHCR.24 = 1` raises `UnimplementedIopRegister`.     | Last written architectural value (`CHCR.24 == 0` when stopped).                                                               | **Yes**: `dmacman_deinit` checks `(chcr & 0x0100_0000) != 0`; `sceEnableDMAChannel` RMWs `dpcr3`.                                                                   | **Primary source (`FETCHED`)**: `ps2tek` `#iopdma` (`local/ps2tek/index.html` lines 3965–4050, `FETCHED`) and `ps2sdk` `iop/system/dmacman/src/dmacman.c` lines 20–73, 108–739 (`FETCHED`).                                                                                                             |

---

## 9. VU Micro Pipeline Timing Model (Step 2b, commit `adf109c`)

Implemented in `crates/ps2-core/src/vu/pipeline.rs` (`VuPipeline`) and integrated into LIW execution in `crates/ps2-core/src/vu/micro.rs` (`step_micro_liw`). Below is the exact classification of every Step 2b rule into **Sourced (`FETCHED`)**, **`inferred; fits test vectors, may not generalize`**, or **Deferred**.

### 9.1 FMAC Writeback & Per-Lane `VF` RAW Hazard Stalls

- **Implemented behavior**:
  - `VuPipeline::fmac_pipe` tracks a 3-cycle sliding window (`[(u8, u8); 3]` storing `(vf_reg, lane_mask)`) of Upper FMAC `VF` destinations from `upper_fmac_vf_write`:
    - 6-bit `funct6` `0x00..=0x2D` and `0x2F`, plus `OPMSUB` (`0x2E`, effective mask `dest & 0b1110`), plus Upper `Type2`/`Type3` ops writing `ft` (`ITOF*` `0x13C..=0x13F`, `FTOI*` `0x17C..=0x17F`, `ABS` `0x1FD`); excludes `VF00` and `dest == 0`.
    - Slot `[0]` (1 cycle ago) incurs a `3`-cycle stall; slot `[1]` (2 cycles ago) incurs `2` cycles; slot `[2]` (3 cycles ago) incurs `1` cycle.
  - `compute_stall_cycles` gathers all `(reg, lane_mask)` reads from `upper_vf_reads` and (when `!has_i_bit`) `lower_vf_reads` (`MOVE`, `MR32`, `LQI`, `SQI`, `LQD`, `SQD`, `DIV`, `SQRT`, `RSQRT`, `MTIR`, `RINIT`, `RXOR`, `EFU`, and `SQ`), taking the maximum stall where `r_reg == w_reg && (r_mask & w_mask) != 0`.
  - `ACC`, `VF00`, `I`, `Q`, `P`, and `R` do not cause FMAC RAW stalls.
  - `VF` results are committed to `vu.vf` at LIW completion rather than delayed in a 4-stage writeback queue.
- **Classification**:
  - **Sourced (`FETCHED`)**: 4-cycle FMAC latency (`1..=3` stall cycles on dependent `VF` field reads) and exemption of `ACC`, `VF00`, `I`, `Q`, `P`, and `R` — `ps2tek` `#vupipelining` (`local/ps2tek/index.html` lines 2852–2874, `FETCHED`) and verified against `local/ps2autotests/tests/vu/lower/fdivdelay.cpp` (`PerformStalled` / `PerformStalledBranch`, `FETCHED`).
  - **`inferred; fits test vectors, may not generalize`**:
    1. Eager `VF` writeback at LIW issue instead of holding pending `VF` writes in a 4-cycle writeback buffer (matches after-stall RAW reads, but omits WAW-without-RAW ordering and mid-pipeline external `QMFC2` timing).
    2. Tracking only Upper FMAC `VF` writes in `fmac_pipe` (Lower `MOVE`/`MR32`/`LQ`/`LQI`/`LQD` writes are not pushed into an integer/load delay hazard window).

### 9.2 Flag Pipelines (`CLIP`, `MAC`, `Status`)

- **Implemented behavior**:
  - **`CLIP` 4-cycle pipeline**: `clip_latest` holds the most recently computed 24-bit `CLIP` shift register; `prepare_upper_clip` loads `clip_latest` into `vu.clip_flag` immediately before Upper `CLIP` computes `((val << 6) | bits) & 0x00FF_FFFF`, and `after_liw` restores `pre.pre_clip` to `vu.clip_flag` while saving the new shifted value into `clip_latest`.
  - Each VU cycle (`advance_cycle_with_fmac`, including stall cycles) shifts `clip_latest -> clip_queue[0] -> clip_queue[1] -> clip_queue[2] -> vu.clip_flag`, giving a 4-cycle delay before `FCGET`/`FCEQ`/`FCAND`/`FCOR` observe the new `CLIP` bits.
  - `FCSET` (`set_clip_flag`) writes `clip_latest`, all `3` entries of `clip_queue`, and `vu.clip_flag` immediately (if Upper `CLIP` and Lower `FCSET` execute in the same LIW, `clip_latest` keeps `CLIP`'s shifted result while `clip_queue` and `vu.clip_flag` receive the `FCSET` value).
  - **`MAC` & `Status` flag pipelines**: Step 2b does not yet compute or delay-pipeline Upper FMAC `MAC`/`Status` flag updates; only `CTC2` and `FS*`/`FM*` instructions access them directly.
- **Classification**:
  - **Sourced (`FETCHED`)**: `CLIP` 24-bit `(val << 6) | bits` shift layout and 4-cycle visibility delay — `ps2tek` `#vuregisters` (`local/ps2tek/index.html` lines 2792–2802, `FETCHED`) and `local/ps2autotests/tests/vu/upper/clip.cpp` + `clip.expected` (lines 16–31, `FETCHED`).
  - **`inferred; fits test vectors, may not generalize`**: `FCSET` flushing all `3` `clip_queue` slots and the same-cycle `CLIP` + `FCSET` resolution rule (neither case is directly exercised by `clip.cpp`).
  - **Deferred**: `MAC` and `Status` 4-cycle flag pipelines (not required by current passing Phase 2a suites).

### 9.3 `Q` (`FDIV`) and `P` (`EFU`) Latency

- **Implemented behavior**:
  - **`FDIV` (`Q`)**: `DIV` (`0x3BC`) and `SQRT` (`0x3BD`) take `7` VU cycles (`FDIV_LATENCY_DIV_SQRT = 7`); `RSQRT` (`0x3BE`) takes `13` VU cycles (`FDIV_LATENCY_RSQRT = 13`).
  - Upon issue, the computed result is staged into `fdiv_pending_q` and `vu.q` is restored to `pre.pre_q`. Subsequent Upper/Lower reads of `Q` during an active `FDIV` do **not** stall and read the previous `vu.q` value. Each VU cycle decrements `fdiv_cycles` and commits `fdiv_pending_q -> vu.q` on `0`.
  - Issuing `DIV`/`SQRT`/`RSQRT` (`0x3BC..=0x3BE`) or `WAITQ` (`0x3BF`) while `fdiv_cycles > 0` stalls `fdiv_cycles` cycles in `before_liw` before issuing. `CTC2 $22` (`vi22` / `Q`) clears `fdiv_cycles = 0`.
  - **`EFU` (`P`)**: `efu_pending_p` / `efu_cycles` model the EFU busy timer using `efu_latency` (`ESADD=11`, `ERSADD=18`, `ELENG=18`, `ERLENG=24`, `EATANxy/EATANxz=54`, `ESUM=12`, `ESQRT=12`, `ERSQRT=18`, `ERCPR=12`, `ESIN=29`, `EATAN=54`, `EEXP=44`), stalling on `WAITP` (`0x7BF`) or another EFU op.
- **Classification**:
  - **Sourced (`FETCHED`)**: `Q` latencies (`7` for `DIV`/`SQRT`, `13` for `RSQRT`), non-stalling reads returning old `Q`, and `FDIV`/`WAITQ` busy stalls — `ps2tek` `#vupipelining` (`local/ps2tek/index.html` lines 2887–2904, `FETCHED`) and `local/ps2autotests/tests/vu/lower/fdivdelay.cpp` + `fdivdelay.expected` (`FETCHED`). `EFU` latency numbers (`11..54`) — `ps2tek` `#vupipelining` (`local/ps2tek/index.html` lines 2915–2927, `FETCHED`).
  - **`inferred; fits test vectors, may not generalize`**: Exact `CTC2 $22` cancellation behavior and exact `efu_cycles` vs `efu_cycles - 1` stall boundary (noting `ps2tek` line 2912 states EFU lacks the writeback hazard stage); EFU numeric evaluation is implemented in `crates/ps2-core/src/vu/efu.rs` (`184/208`, see §12).

### 9.4 Stall / Branch Interaction

- **Implemented behavior**:
  - In `step_micro_liw`, any pending `branch_delay_active` target is latched into `vu.tpc` at the start of the delay-slot LIW's successor; before executing `(upper, lower)`, `before_liw(vu, upper, lower, has_i_bit)` computes `stall = compute_stall_cycles(...)` and runs `advance_cycle_with_fmac` / `advance_stall_cycle` for all `stall` cycles, draining `fmac_pipe`, `clip_queue`, `fdiv_cycles`, and `efu_cycles` in order.
  - Consequently, a branch delay-slot LIW that triggers an FMAC RAW stall (for example `IBLTZ` + `MADD` followed by delay slot `CLIP` in `fdivdelay.cpp` `PerformStalledBranch`) drains those `3` stall cycles out of `fdiv_cycles` and `clip_queue` while executing the delay slot and still branching cleanly to `branch_delay_target`.
  - Externally, `Bus::step_timers(ee_cycles)` calls VU micro stepping `ee_cycles` times (`1:1` with the `294.912 MHz` EE clock, `0` steps when `ee_cycles == 0`; any internal VU stall cycles drain inside `step_micro_liw`), unless EE executes `CFC2.I`/`CTC2.I`/`QMFC2.I`/`QMTC2.I`, which drains VU0 via `finish_vu0_micro`.
- **Classification**:
  - **Sourced (`FETCHED`)**: Delay-slot FMAC RAW stalls draining in-flight `FDIV`/`CLIP` pipelines cleanly across taken branches — `local/ps2autotests/tests/vu/lower/fdivdelay.cpp` (`PerformStalledBranch`) + `fdivdelay.expected` (`FETCHED`).
  - **`inferred; fits test vectors, may not generalize`**: Draining all VU stall cycles instantaneously inside one `step_micro_liw` invocation rather than co-scheduling EE vs stalled VU cycle-by-cycle in `Bus::step_timers` (alongside synchronous `finish_vu0_micro`, unverified against cycle-exact EE/VU race tests).

### 9.5 Step 2b Rule Summary Table

| Rule Area                                                                   | Implemented Mechanism                                                                                            | Classification                                                   | Evidence                                                    |
| :-------------------------------------------------------------------------- | :--------------------------------------------------------------------------------------------------------------- | :--------------------------------------------------------------- | :---------------------------------------------------------- |
| FMAC latency (`4` cycles) & lane-masked RAW stalls (`1..3` cycles)          | `fmac_pipe` 3-slot window checked against `upper_vf_reads`/`lower_vf_reads`; `ACC`/`VF00`/`I`/`Q`/`P`/`R` exempt | **Sourced (`FETCHED`)**                                          | `ps2tek` `#vupipelining`; `fdivdelay.cpp`                   |
| Eager `VF` writeback & Upper-only `fmac_pipe` tracking                      | `VF` written at LIW issue; Lower `MOVE`/`MR32`/`LQ*` not tracked in `fmac_pipe`                                  | **`inferred; fits test vectors, may not generalize`**            | Matches RAW stall tests; untested on WAW / external `QMFC2` |
| `CLIP` 4-cycle delay & 6-bit shift register                                 | `clip_latest -> clip_queue[0..2] -> vu.clip_flag`                                                                | **Sourced (`FETCHED`)**                                          | `ps2tek` `#vuregisters`; `clip.cpp` & `.expected`           |
| `FCSET` queue flush & `CLIP`+`FCSET` same-cycle rule                        | `FCSET` overwrites `clip_queue[0..2]` & `vu.clip_flag`                                                           | **`inferred; fits test vectors, may not generalize`**            | Not directly tested in `clip.cpp`                           |
| `MAC` & `Status` 4-cycle flag pipelines                                     | Direct access via `CTC2`/`FS*`/`FM*`; FMAC flag updates omitted                                                  | **Deferred**                                                     | Not exercised by current passing Phase 2a suites            |
| `Q` (`DIV`/`SQRT`=`7`, `RSQRT`=`13`), stale-`Q` reads, `WAITQ`/FDIV stalls  | `fdiv_pending_q` committed on `fdiv_cycles == 0`                                                                 | **Sourced (`FETCHED`)**                                          | `ps2tek` `#vupipelining`; `fdivdelay.cpp`                   |
| `EFU` `P` latency table (`11..54` cycles)                                   | `efu_latency` table in `vu/pipeline.rs`                                                                          | **Sourced (`FETCHED`)** (ops in `vu/efu.rs`, `184/208`; see §12) | `ps2tek` `#vupipelining`                                    |
| `EFU` stall boundary (`efu_cycles` vs `efu_cycles - 1`) & `CTC2 $22` cancel | Stalls full `efu_cycles`; `CTC2 $22` zeroes `fdiv_cycles`                                                        | **`inferred; fits test vectors, may not generalize`**            | Unverified pending Step 2c EFU resume                       |
| Delay-slot RAW stalls draining `FDIV`/`CLIP` across branches                | `before_liw` drains stall cycles cleanly with `branch_delay_active`                                              | **Sourced (`FETCHED`)**                                          | `fdivdelay.cpp` (`PerformStalledBranch`)                    |
| Instantaneous stall drain per `step_micro_liw` in `Bus::step_timers`        | `ee_cycles` (`1:1` @ `294.912 MHz`) LIW steps without slowing EE clock                                           | **`inferred; fits test vectors, may not generalize`**            | Untested against cycle-accurate EE/VU race tests            |

---

## 10. `VIF0`/`VIF1` Registers & Known Resolutions (Step 3)

### 10.1 Verified Register Map (`FETCHED`)

Primary sources verified directly (`FETCHED`):

- `local/ps2tek/index.html` `#vifioregisters` (`lines 2395..=2501`), `#vifcommands` (`lines 2505..=2590`), `#gifio` (`lines 1265..=1355`)
- `local/ps2autotests/tests/dma/vif/vifregs.h` (`lines 1..=125`)

| `VIF0` Addr          | `VIF1` Addr          | Name          | Access               | Verified Bit Layout (`FETCHED`)                                                                                                                                                                                                                                                                                         |
| :------------------- | :------------------- | :------------ | :------------------- | :---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `0x1000_3800`        | `0x1000_3C00`        | `VIFn_STAT`   | `R`                  | `0..=1`: `VPS` (`0=Idle`, `1=DataWait`, `2=Decoding`, `3=Transferring`); `2`: `VEW`; `3`: `VGW` (`VIF1`); `6`: `MRK`; `7`: `DBF` (`VIF1`); `8`: `VSS`; `9`: `VFS`; `10`: `VIS`; `11`: `INT`; `12`: `ER0`; `13`: `ER1`; `23`: `FDR` (`VIF1`, `0=Mem->VIF`, `1=VIF->Mem`); `24..=28`: `FQC` (max `8` `VIF0`, `16` `VIF1`) |
| `0x1000_3810`        | `0x1000_3C10`        | `VIFn_FBRST`  | `W`                  | `0`: `RST`; `1`: `FBK`; `2`: `STP`; `3`: `STC` (clears `VSS`, `VFS`, `VIS`, `INT`, `ER0`, `ER1`)                                                                                                                                                                                                                        |
| `0x1000_3820`        | `0x1000_3C20`        | `VIFn_ERR`    | `R/W`                | `0`: `MII`; `1`: `ME0`; `2`: `ME1`                                                                                                                                                                                                                                                                                      |
| `0x1000_3830`        | `0x1000_3C30`        | `VIFn_MARK`   | `R/W`                | `0..=15`: `MARK` (writes clear `STAT.MRK`)                                                                                                                                                                                                                                                                              |
| `0x1000_3840`        | `0x1000_3C40`        | `VIFn_CYCLE`  | `R`                  | `0..=7`: `CL`; `8..=15`: `WL`                                                                                                                                                                                                                                                                                           |
| `0x1000_3850`        | `0x1000_3C50`        | `VIFn_MODE`   | `R`                  | `0..=1`: `MODE` (`0=Normal`, `1=Offset`, `2=Difference`, `3=Write-through to ROW (writes both VU data memory and ROW on 00 Data lanes per stmod.expected)`)                                                                                                                                                             |
| `0x1000_3860`        | `0x1000_3C60`        | `VIFn_NUM`    | `R`                  | `0..=7` (`VIF0`) / `0..=8` (`VIF1`, up to `256` per `unpack.expected` line 54 vs `ps2tek` `0..=7`): untransferred `MPG`/`UNPACK` unit count                                                                                                                                                                             |
| `0x1000_3870`        | `0x1000_3C70`        | `VIFn_MASK`   | `R`                  | `0..=31`: 16 x 2-bit lane write mask fields (`0=Data`, `1=ROW`, `2=COL`, `3=WriteProtect`)                                                                                                                                                                                                                              |
| `0x1000_3880`        | `0x1000_3C80`        | `VIFn_CODE`   | `R`                  | `0..=15`: `IMMEDIATE`; `16..=23`: `NUM`; `24..=31`: `CMD`                                                                                                                                                                                                                                                               |
| `0x1000_3890`        | `0x1000_3C90`        | `VIFn_ITOPS`  | `R`                  | `0..=9`: `ITOPS`                                                                                                                                                                                                                                                                                                        |
| —                    | `0x1000_3CA0`        | `VIF1_BASE`   | `R`                  | `0..=9`: `BASE` (`VIF1` only)                                                                                                                                                                                                                                                                                           |
| —                    | `0x1000_3CB0`        | `VIF1_OFST`   | `R`                  | `0..=9`: `OFST` (`VIF1` only)                                                                                                                                                                                                                                                                                           |
| —                    | `0x1000_3CC0`        | `VIF1_TOPS`   | `R`                  | `0..=9`: `TOPS` (`VIF1` only: `BASE` when `DBF=0`, `BASE + OFST` when `DBF=1`)                                                                                                                                                                                                                                          |
| `0x1000_38D0`        | `0x1000_3CD0`        | `VIFn_ITOP`   | `R`                  | `0..=9`: `ITOP` (latched on `MSCAL`/`MSCALF`/`MSCNT`)                                                                                                                                                                                                                                                                   |
| —                    | `0x1000_3CE0`        | `VIF1_TOP`    | `R`                  | `0..=9`: `TOP` (`VIF1` only, latched & `DBF` toggled on `MSCAL`/`MSCALF`/`MSCNT`)                                                                                                                                                                                                                                       |
| `0x1000_3900..=3930` | `0x1000_3D00..=3D30` | `VIFn_R0..R3` | `R`                  | `16`-byte stride; 4 x 32-bit row fill values                                                                                                                                                                                                                                                                            |
| `0x1000_3940..=3970` | `0x1000_3D40..=3D70` | `VIFn_C0..C3` | `R`                  | `16`-byte stride; 4 x 32-bit column fill values                                                                                                                                                                                                                                                                         |
| `0x1000_4000..=4FFF` | `0x1000_5000..=5FFF` | `VIFn_FIFO`   | `W` (`R` if `FDR=1`) | Direct FIFO aperture (`8` QWC max for `VIF0`, `16` QWC max for `VIF1`)                                                                                                                                                                                                                                                  |

### 10.2 `MPG` (`0x4A`) vs Unresolved `0x46` (`emit_vifcode.cpp`)

- **`MPG` (`0x4A`, `ps2tek` `#vifcommands`, `FETCHED`)**: Uploads `NUM * 8` bytes (`2048` bytes if `NUM == 0`, i.e., `NUM * 2` 32-bit words) starting at byte address `(IMMEDIATE * 8)` in VU micro memory (`4 KB` for `VU0`, `16 KB` for `VU1`), wrapping cleanly at VU micro memory size. Wait-for-VU (`VEW`) stalls before starting if VU is executing.
- **No `ps2autotests` hardware suite exercises `MPG`**: Neither `basic.cpp`, `intstall.cpp`, `mskpath3.cpp`, `stcycl.cpp`, `stmod.cpp`, nor `unpack.cpp` tests `MPG`. Behavior beyond `ps2tek` (`0x4A`) is verified only by our own unit tests (including micro memory address wrapping and odd-length uploads).
- **`0x46` in `local/ps2autotests/tests/dma/vif/emit_vifcode.cpp` (`line 26`, `CMD_MPG = 0x46 << 24`)**: **`UNRESOLVED` — not guessed or aliased to `0x4A`**. `emit_vifcode.cpp` defines `CMD_MPG = 0x46 << 24` whereas `ps2tek` documents `4Ah MPG`. No test in `local/ps2autotests` executes `Packet::MPG`, and no real-hardware capture in the repo clarifies `0x46` (no behavior guessed).

### 10.3 `ps2autotests` Hardware Nuances (`FETCHED` vs Inferred)

- **`VIF1_NUM` 9-bit `256` vs `VIF0_NUM` 8-bit `0` (`FETCHED`, `unpack.expected` lines 27, 54)**: On `No data UNPACK(NUM: 256)`, `VIF0` reports `NUM = 0` (`8`-bit counter) while `VIF1` reports `NUM = 256` (`9`-bit counter).
- **`MARK (I)` & `VIS` Interrupt Stall (`FETCHED`, `intstall.expected` lines 4, 6, 8)**: Non-`MARK` commands with bit 31 (`I`) set (`ERR.MII == 0`) set `STAT.INT` and arm `VIS` so the next decoded non-`MARK` command sets `STAT.VIS` (`STAT = 0x0000_0c02`, `VPS = 2`) before executing its payload. `MARK (I)` sets `STAT.MRK` and `STAT.INT` (`STAT = 0x0000_0840`) **without** arming `VIS` on subsequent commands.
- **`STAT.FQC == 0` after 3-QWC `intstall` DMA (`inferred; fits test vectors, may not generalize`)**: On real PS2 silicon (`intstall.expected`), a 3-QWC DMA transfer containing `NOP(I)` -> `STMASK` finishes DMA (`STR = 0`), stops decoding before QWC 1..2, yet reads `STAT.FQC == 0`. Modeled with an internal 4-QWC (`16`-word) pre-decode staging buffer fed by the DMAC-facing `8`/`16`-QWC FIFO (`FQC` counts QWC still held in that DMAC-facing FIFO).
- **`STCYCL` VU Data Memory Wrap (`FETCHED`, `stcycl.expected` lines 106, 114..126, 369)**: `UNPACK` destination quadword address wraps modulo `256` QWC (`4 KB`, `& 0xFF`) on `VIF0` and modulo `1024` QWC (`16 KB`, `& 0x3FF`) on `VIF1`.
- **`GIF` Path-2 Stub (`0x1000_3000..=0x1000_30A0`, `FETCHED` `#gifio`)**: Step 3 adds a minimal `GIF` stub storing received `VIF1 DIRECT`/`DIRECTHL` (`0x50`/`0x51`) packets and tracking `GIF_STAT.M3P` (bit 1, controlled by `VIF1 MSKPATH3`). Replaced by full `GifUnit` in Step 4 (§11).

## 11. Phase 2a Step 4: GIF, DMAC D2 (`PATH3`), and GS Privileged / `SIGNAL` / `LABEL`

### 11.1 `SIGNAL` (`0x60`) & `LABEL` (`0x62`) Rule and Step-by-Step Trace

- **Rule (`FETCHED` `ps2tek` `#gsregisterlist` + `ps2autotests` `tests/gs/{signal,label}.cpp` + `SEARCH-ONLY`)**:
  - Internal GS register `0x60` (`SIGNAL`) and `0x62` (`LABEL`) carry `ID` in bits `0..=31` and `IDMSK` in bits `32..=63` (`GS::SIGNAL(id, idmsk)` / `GS::LABEL(id, idmsk)`).
  - **`SIGNAL` (`0x60`) stall rule [`SEARCH-ONLY` — Sony GS manual via search snippets; supported by `local/ps2autotests/tests/gs/signal.cpp` lines 8 and 28 comment `"//Signal must be cleared to unstall GIF"`]**:
    - If `GS_CSR.SIGNAL` (bit 0) is currently `1`, GS/GIF **stalls** before executing the incoming `SIGNAL` write until the EE clears `GS_CSR.SIGNAL` by writing `1` to `GS_CSR[0]` (`0x1200_1000`, W1C). No registers update while stalled.
    - When `GS_CSR.SIGNAL == 0`:
      - `SIGLBLID[31:0]` (`SIGID`) `= (SIGLBLID[31:0] & !IDMSK) | (ID & IDMSK)`
      - `SIGLBLID[63:32]` (`LBLID`) is preserved unchanged.
      - `GS_CSR.SIGNAL` (bit 0) becomes `1` (raising `IntcFlags::GS` if `GS_IMR[8]` is `0`).
  - **`LABEL` (`0x62`) rule (`FETCHED` `ps2autotests` `tests/gs/label.cpp`)**:
    - Does not inspect or set `GS_CSR.SIGNAL`.
    - `SIGLBLID[63:32]` (`LBLID`) `= (SIGLBLID[63:32] & !IDMSK) | (ID & IDMSK)`
    - `SIGLBLID[31:0]` (`SIGID`) is preserved unchanged.

- **Trace of `local/ps2autotests/tests/gs/signal.cpp` against `signal.expected`**:
  1. `signal.expected` line 1 (`signal.cpp:48`): `-- TEST BEGIN`
     - Predicted state before tests: initial boot `CSR[SIGNAL] = 0`, `SIGLBLID = 0`.
  2. `testSetBits()` (`signal.cpp:7-25`):
     - Line 9 writes `*GS::CSR = 1` -> `CSR.SIGNAL = 0` (unstalled).
     - Line 10 writes `*GS::SIGLBLID = 0x76543210_00000000` -> `LBLID = 0x76543210`, `SIGID = 0x00000000`.
     - Lines 12-21 `DMA::SendSimple(DMA::D2, ...)` sends `GIFtag(NLOOP=1, EOP=1, FLG=0 [PACKED], NREG=1, REGS=0xE [A+D])` + `A+D(reg=0x60 [SIGNAL], data=0x000000F0_000000F0)` (`ID=0x000000F0`, `IDMSK=0x000000F0`).
     - Since `CSR.SIGNAL == 0`, rule yields `SIGID = (0x00000000 & !0xF0) | (0xF0 & 0xF0) = 0x000000F0`, `LBLID = 0x76543210`, `CSR.SIGNAL = 1`.
     - Predicted print (`signal.cpp:23-24`): `CSR & CSR_SIGNAL = 0000000000000001`, `SIGLBLID = 76543210000000f0`.
     - Matches `signal.expected` line 2 verbatim: `Set signal bits -> CSR[SIGNAL] = 0000000000000001, SIGLBLID: 76543210000000f0`.
  3. `testClearBits()` (`signal.cpp:27-45`):
     - Line 29 writes `*GS::CSR = 1` -> clears `CSR.SIGNAL` (`1 -> 0`) so GIF does not stall on this second `SIGNAL`.
     - Line 30 writes `*GS::SIGLBLID = 0x33333333_33333333` -> `LBLID = 0x33333333`, `SIGID = 0x33333333`.
     - Lines 32-41 `DMA::SendSimple(DMA::D2, ...)` sends `A+D(reg=0x60 [SIGNAL], data=0x000000F0_00000000)` (`ID=0x00000000`, `IDMSK=0x000000F0`).
     - Since `CSR.SIGNAL == 0`, rule yields `SIGID = (0x33333333 & !0xF0) | (0x00 & 0xF0) = 0x33333303`, `LBLID = 0x33333333`, `CSR.SIGNAL = 1`.
     - Predicted print (`signal.cpp:43-44`): `CSR & CSR_SIGNAL = 0000000000000001`, `SIGLBLID = 3333333333333303`.
     - Matches `signal.expected` line 3 verbatim: `Clear signal bits -> CSR[SIGNAL] = 0000000000000001, SIGLBLID: 3333333333333303`.
  4. `signal.expected` line 4 (`signal.cpp:53`): `-- TEST END`
     - Final state: `CSR[SIGNAL] = 1`, `SIGLBLID = 0x3333333333333303`. Every line follows cleanly from the rule.

- **Trace of `local/ps2autotests/tests/gs/label.cpp` against `label.expected`**:
  1. `label.expected` line 1 (`label.cpp:42`): `-- TEST BEGIN`
  2. `testSetBits()` (`label.cpp:7-22`): writes `SIGLBLID = 0x00000000_76543210`, DMA `D2` sends `A+D(reg=0x62 [LABEL], data=0x000000F0_000000F0)`. Rule yields `LBLID = (0 & !0xF0) | 0xF0 = 0x000000F0`, `SIGID = 0x76543210`. Matches `label.expected` line 2: `Set label bits -> SIGLBLID: 000000f076543210`.
  3. `testClearBits()` (`label.cpp:24-39`): writes `SIGLBLID = 0x33333333_33333333`, DMA `D2` sends `A+D(reg=0x62 [LABEL], data=0x000000F0_00000000)`. Rule yields `LBLID = (0x33333333 & !0xF0) | 0 = 0x33333303`, `SIGID = 0x33333333`. Matches `label.expected` line 3: `Clear label bits -> SIGLBLID: 3333330333333333`.
  4. `label.expected` line 4 (`label.cpp:47`): `-- TEST END`.

### 11.2 GS Privileged Registers (`0x1200_0000..=0x1200_1FFF`) — `SEARCH-ONLY` / `GUESS` Inventory

- **`GS_CSR` (`0x1200_1000`) beyond `SIGNAL`/`FINISH`**:
  - `SIGNAL` (bit 0, W1C) & `SIGLBLID` (`0x1200_1080`): covered above (`FETCHED` `ps2autotests` + `SEARCH-ONLY` stall).
  - `FINISH` (`0x61` internal reg -> `GS_CSR[1]`, W1C): register address `0x61` is `FETCHED` (`ps2tek` `#gsregisterlist`); setting `GS_CSR.FINISH` (bit 1) + IRQ raising is **`SEARCH-ONLY`**.
  - `HSINT` (bit 2, W1C), `VSINT` (bit 3, W1C), `EDWINT` (bit 4, W1C): **`SEARCH-ONLY`** (`ps2sdk` `libgs.h` / Sony GS docs).
  - `FLUSH` (bit 8) & `RESET` (bit 9): **`SEARCH-ONLY` / `GUESS`** (`TODO(verify)` exact effect of `GS_CSR.FLUSH` vs `RESET` on internal GS/GIF state beyond resetting GS privileged interrupts).
  - `NFIELD` (bit 12), `FIELD` (bit 13, toggled on VBlank), `FIFO` status bits `14..=15` (`01` = empty): **`SEARCH-ONLY`** (`ps2sdk` `libgs.h`).
  - `REV` (`bits 16..=23 = 0x1B`) and `ID` (`bits 24..=31 = 0x55`): **`SEARCH-ONLY` / `GUESS`** (console revision dependent; hardcoded `0x551B << 16`).
- **`GS_IMR` (`0x1200_1010`)**: **`SEARCH-ONLY`** — bits `8..=12` (`SIGMSK`, `FINISHMSK`, `HSMSK`, `VSMSK`, `EDWMSK`), active-high (`1` = masked, `0` = enabled) gating `IntcFlags::GS` (`INTC` bit 0). Resets to `0x7F00` (`bits 8..=14` masked); `TODO(verify)` reset bits `13..=14` vs `ps2sdk`/hardware.
- **`GS_BUSDIR` (`0x1200_1040`)**: **`SEARCH-ONLY`** — bit 0 selects direction (`0 = Host->Local` / `EE->GS`, `1 = Local->Host` / `GS->EE`), reflected into `GIF_STAT.DIR` (bit 12). When `GS_BUSDIR == 1`, `ps2tek` is silent on VRAM readback FIFO contents and DMA handshake -> explicit unimplemented error (`TODO(verify)`).
- **Other GS privileged display registers (`PMODE`, `SMODE1`, `SMODE2`, `SRFSH`, `SYNCH1`, `SYNCH2`, `SYNCV`, `DISPFB1`, `DISPLAY1`, `DISPFB2`, `DISPLAY2`, `EXTBUF`, `EXTDATA`, `EXTWRITE`, `BGCOLOR`)**: latch-only storage in `GsPrivilegedStub` (**`GUESS`** / minimal latches for BIOS/SDK writes).

### 11.3 GIF & DMAC `D2` (`PATH3`) Behaviors Beyond `gs/label` & `gs/signal` (`untested by hardware suites`)

All behaviors below are implemented strictly from `local/ps2tek/index.html` (`#gif`, `#gifio`, `#giftags`, `#gifdataformats`, `#gifpath3masking`, `#dmac`, `#dmacio`) and marked **`untested by hardware suites`**:

- **`GIF_CTRL` (`0x1000_3000`, W-only)**: bit 0 `RST` resets GIF paths, queues, tags, and internal state (clears `PSE` and `IP3` as well — `TODO(verify)` whether `RST` clears `M3P` or leaves `VIF1 MSKPATH3` bit untouched; left `M3P` preserved across `GIF_CTRL.RST` unless `VIF1` writes `MSKPATH3` or resets). Bit 3 `PSE` pauses GIF transfers when `1` (`GIF_STAT.PSE`).
- **`GIF_MODE` (`0x1000_3010`, W-only)**:
  - Bit 0 `M3R`: masks `PATH3` when `1`. Per `ps2tek` `#gifpath3masking`, when `PATH3` DMA/transfer is already active, masking takes effect after the ongoing `PATH3` transfer ends (`pending_m3r` latched until `PATH3` packet/DMA finishes — `TODO(verify)` exact boundary between packet `EOP` vs `D2` DMA completion).
  - Bit 2 `IMT`: intermittent mode (`PATH3` may yield to `PATH1`/`PATH2`). Note `ps2tek` itself writes `"(by intermittent mode?)"`; **`TODO(verify)`** exact preemption point (preempted at QWC boundaries between `PATH3` GIFtag `NLOOP` steps, saving `GIF_P3CNT` & `GIF_P3TAG` and setting `GIF_STAT.IP3 = 1`).
- **`GIF_STAT` (`0x1000_3020`, R-only)**: `0=M3R`, `1=M3P`, `2=IMT`, `3=PSE`, `5=IP3`, `6=P3Q`, `7=P2Q`, `8=P1Q`, `9=OPH`, `10..=11=APATH` (`0=Idle,1=PATH1,2=PATH2,3=PATH3`), `12=DIR` (`GS_BUSDIR & 1`), `24..=28=FQC` (`0..=16` QWCs in PATH3 16-QWC FIFO).
- **`PSE`-gated debug registers (`0x1000_3040..=0x1000_30A0`, R-only)**: `GIF_TAG0..3`, `GIF_CNT`, `GIF_P3CNT`, `GIF_P3TAG`. Per `ps2tek` `#gifio`, readable **only while `GIF_CTRL.PSE == 1`**, returning `0` otherwise. **`TODO(verify)`**: `GIF_CNT[20..=29]` (`VU` address for `PATH1` `XGKICK`) stays `0` until Phase 2b `XGKICK`.
- **Priority & Arbitration (`PATH1 > PATH2 > PATH3`)**: `PATH1` (`P1Q` / priority queue slot; `XGKICK` feeder deferred to Phase 2b), `PATH2` (`VIF1 DIRECT`/`DIRECTHL`), `PATH3` (`DMAC D2` / `0x1000_6000`). **`TODO(verify)`**: whether `PATH1` has any mask bit outside `PSE` (`ps2tek` `#gifio` lists none).
- **GIFtag parsing & formats**:
  - `NLOOP` (`bits 0..=14`), `EOP` (`bit 15`), `PRE` (`bit 46`), `PRIM` (`bits 47..=57`), `FLG` (`bits 58..=59`: `0=PACKED, 1=REGLIST, 2|3=IMAGE`), `NREG` (`bits 60..=63`, `0 => 16`), `REGS` (`bits 64..=127`, 4 bits per reg).
  - `NLOOP == 0`: ignores all fields other than `EOP` (does not initialize GS `Q = 1.0f` or send `PRE`/`PRIM`).
  - `NLOOP > 0`: initializes GS internal `Q = 1.0f` (`0x3F80_0000`) and, if `PRE == 1`, sends `PRIM` to internal GS `0x00` before payload (`FLG != IMAGE` or all non-`NLOOP==0` tags per `ps2tek` `#giftags`).
  - `PACKED` (`FLG=0`): implements all 16 register descriptors (`0x0=PRIM`, `0x1=RGBAQ`, `0x2=ST`, `0x3=UV`, `0x4=XYZF2`, `0x5=XYZ2`, `0x6=TEX0_1`, `0x7=TEX0_2`, `0x8=CLAMP_1`, `0x9=CLAMP_2`, `0xA=FOG`, `0xC=XYZF3`, `0xD=XYZ3`, `0xE=A+D`, `0xF=NOP`) per `ps2tek` `#gifdataformats` (including `0x2 ST` storing float `Q` from bits `64..95` into internal `Q`, `0x1 RGBAQ` injecting internal `Q` into `RGBAQ[32..63]`, `0x4`/`0x5` ADC from bit 111 / bit 15 of word 3).
  - `REGLIST` (`FLG=1`): 2 x 64-bit writes per QWC; when total writes `NREG * NLOOP` is odd, the upper 64 bits of the last QWC are discarded (`ps2tek` `#gifdataformats`).
  - `IMAGE` (`FLG=2|3`): 2 x 64-bit `HWREG` (`0x54`) writes per QWC.
- **`DMAC D2` (`GIF`, `0x1000_A000..=0x1000_A030`) & `GIF_FIFO` (`0x1000_6000..=0x1000_6FFF`)**:
  - `D2` transfers 1 QWC per `BUSCLK` (`2` EE cycles) on scheduler ticks (`DmacTick`) in `Normal` and `Chain` (`DIR=1`, EE->GIF) modes, pausing automatically when the 16-QWC PATH3 FIFO is full (preserving backpressure even when PATH3 is masked via `M3R`/`M3P`).
  - `DMAC D2` with `CHCR.DIR == 0` (to memory) or `CHCR.MOD == 2` (`Interleave`), or writes/reads to `GIF_FIFO` while `GS_BUSDIR == 1`, return an explicit unimplemented error (`TODO(verify)`).
- **Scheduler-driven bounded GIF execution**: `step_gif` advances at most 1 QWC / unit per `GifTick` (`2` EE cycles per BUSCLK beat); register writes never synchronously drain a multi-QWC packet or DMA, and register reads never mutate or advance GIF state.

---

## 12. VU1 Elementary Function Unit (`EFU`, `crates/ps2-core/src/vu/efu.rs`)

Implemented for `VU1` (`efu.elf`: **`184 / 208`** vectors matching across all 13 instructions; `vu/lower/efu.elf` remains `DEFERRED` in `DEFERRED_GATE_SUITES` with reason `"partial: 184/208 vectors; see HARDWARE_NOTES.md EFU section"` until `208/208` match). Pipeline latencies (`11..=54` cycles) and `P` destination behavior come from `local/ps2tek/index.html` (`#vu`, `#vupipelining`, `FETCHED`). Polynomial formulas, evaluation orders, and numeric constants originate from `Play!` (BSD-2-Clause, see `THIRD_PARTY_NOTICES.md`, `Source/ee/MA_VU_Lower.cpp`, `FETCHED`).

Non-sourced deviations discovered against `efu.expected` are explicitly labeled **`inferred; may not generalize`**:

- `vu_mul_rtz` (truncating 24x24 multiply without EE COP1's Radix-4 Booth `-1` subtraction) paired with `x^2` odd-power stepping (`eval_odd_series_vu_rtz`) in `ESIN`, `EATAN`, `EATANxy`, and `EATANxz`.
- `EATAN_PI_OVER_4 = 0x3F49_0FDA` (mathematical `pi / 4` truncated toward zero per `ps2tek` float rules, rather than `Play!`'s IEEE-RNE `0x3F49_0FDB`).
- Real EFU hardware exhibits ~`±0.8` ULP non-monotonic approximation error in `ERCPR`/`ESQRT`/`ERSQRT` (LUT/Newton-Raphson) and ~`1..5` ULP internal accumulator width differences in `EEXP`, `ESIN`, and `EATAN` (`t = -1`). Where no general sourced rule explained remaining mismatches within 5 cycles, tuning was stopped and marked `PARTIAL`.

| Instruction | Opcode  | Status    | Matched   | Source / Attribution                                                                                                                                                                      | Diverging Vectors (`efu.expected`) & What Was Tried                                                                                                                                                                                                                                                                                                                                                                                                                 |
| ----------- | ------- | --------- | --------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `ESADD`     | `0x73C` | `match`   | `16 / 16` | `Play!` `MA_VU_Lower.cpp` (`FETCHED`) + `ps2float`                                                                                                                                        | None. Cycle 1 (`x^2 + (y^2 + z^2)` in `ps2float`) passed `16/16`.                                                                                                                                                                                                                                                                                                                                                                                                   |
| `ESUM`      | `0x77E` | `match`   | `16 / 16` | `Play!` `MA_VU_Lower.cpp` (`FETCHED`) + `ps2float`                                                                                                                                        | None. Cycle 1 (`x + (y + (z + w))` in `ps2float`) passed `16/16`.                                                                                                                                                                                                                                                                                                                                                                                                   |
| `ERCPR`     | `0x7BE` | `partial` | `14 / 16` | `Play!` `MA_VU_Lower.cpp` (`FETCHED`) + `ps2float::div` (`ps2tek`, `FETCHED`)                                                                                                             | `CVF_GARBAGE2` (`a03c98eb` vs `a03c98ea`), `CVF_3PI_OVER2` (`3e594cb0` vs `3e594caf`). Cycle 1 `ps2float::div(1.0, x)`: hardware `3PI_OVER2` (+0.797 ULP error from exact) vs `ps2float` (+0.203) shows undocumented LUT/approximation rounding; stopped.                                                                                                                                                                                                           |
| `ESQRT`     | `0x7BC` | `partial` | `15 / 16` | `Play!` `MA_VU_Lower.cpp` (`FETCHED`) + `ps2float::sqrt` (`ps2tek`, `FETCHED`)                                                                                                            | `CVF_PI` (`3fe2dfc4` vs `3fe2dfc5`). Cycle 1 `ps2float::sqrt`: `sqrt(PI)` rounds down (-0.76 ULP) while `3PI_OVER2` (+0.08 ULP) and `MAX_MANTISSA` (+0.15 ULP) round up cleanly; undocumented hardware `sqrt` LUT/approx; stopped.                                                                                                                                                                                                                                  |
| `ERSQRT`    | `0x7BD` | `partial` | `14 / 16` | `ps2tek` `ps2float::rsqrt` (`FETCHED`); `Play!` `MA_VU_Lower.cpp` (`FETCHED`)                                                                                                             | `CVF_PI_OVER2` (`3f4c4229` vs `3f4c422a`), `CVF_PI` (`3f106ebb` vs `3f106eba`). Cycle 1 `ps2float::rsqrt(1.0, x)` (`14/16`); Cycle 2 `ercpr(esqrt(x))` (`14/16`, identical 2 misses). Kept Cycle 1 and stopped.                                                                                                                                                                                                                                                     |
| `ELENG`     | `0x73E` | `partial` | `15 / 16` | `Play!` `MA_VU_Lower.cpp` (`FETCHED`) (`esqrt(esadd(lanes))`)                                                                                                                             | `CVF_INCREASING` (`406f7750` vs `406f7751`). Cycle 1 `esqrt(esadd)`: exact `sqrt(14)` is +0.54 ULP above `406f7750`; same non-monotonic EFU `sqrt` approx as `ESQRT`; stopped.                                                                                                                                                                                                                                                                                      |
| `ERLENG`    | `0x73F` | `partial` | `13 / 16` | `ps2tek` (`ersqrt(esadd)`, `FETCHED`); `Play!` `MA_VU_Lower.cpp` (`FETCHED`)                                                                                                              | `CVF_PI_OVER2` (`3ebc2fda` vs `3ebc2fdb`), `CVF_PI` (`3e3c2fda` vs `3e3c2fdb`), `CVF_3PI_OVER2` (`3dfaea7a` vs `3dfaea79`). Cycle 1 `ersqrt(esadd)` (`13/16`); Cycle 2 `ercpr(eleng)` (`13/16`, identical ±1 ULP diffs). Kept Cycle 1 and stopped.                                                                                                                                                                                                                  |
| `ERSADD`    | `0x73D` | `match`   | `16 / 16` | `Play!` `MA_VU_Lower.cpp` (`FETCHED`) (`ercpr(esadd(lanes))`)                                                                                                                             | None. Cycle 1 (`ercpr(esadd(lanes))`) passed `16/16`.                                                                                                                                                                                                                                                                                                                                                                                                               |
| `EEXP`      | `0x7FE` | `partial` | `10 / 16` | `Play!` `MA_VU_Lower.cpp` (`FETCHED`) `EEXP_TERMS` (`c_1..c_6`) + `ps2float`                                                                                                              | `CVF_MAX_MANTISSA`/`CVF_DECREASING` (`3e0a9554` vs `3e0a9553`), `CVF_ONE` (`3ebc5abf` vs `3ebc5abc`), `CVF_NEGONE` (`402df0aa` vs `402df0a5`), `CVF_INCREASING` (`3d4bed7f` vs `3d4bed7a`), `CVF_PI` (`3d310121` vs `3d31011c`). Cycle 1 `Play!` `ApplySumSeries` + `p*(p*(p*p))` + `ps2float::div` (`10/16`); Cycle 2 Horner (`8/16`); Cycle 3 `(1 / base)^4` (`8/16`). Kept Cycle 1; stopped.                                                                     |
| `ESIN`      | `0x7FC` | `partial` | `12 / 16` | `Play!` `MA_VU_Lower.cpp` (`FETCHED`) `ESIN_TERMS`; `vu_mul_rtz` + `x^2` odd-power stepping (`inferred; may not generalize`)                                                              | `CVF_MAX_MANTISSA` (`3f68c816` vs `3f68c814`), `CVF_ONE` (`3f576aa4` vs `3f576aa3`), `CVF_NEGONE` (`bf576aa4` vs `bf576aa3`), `CVF_DECREASING` (`3f68c815` vs `3f68c814`). Cycle 1 `Play!` + `ps2float` (`8/16`); Cycle 2 `vu_mul_rtz` (`11/16`); Cycle 3 reverse sum (`7/16`); Cycle 4 0-guard-bit add (`9/16`); Cycle 5 `vu_mul_rtz` + `x^2` stepping + `ps2float::add` (`12/16`, matches `CVF_PI` `3b565de0`). Stopped at 5 cycles.                              |
| `EATAN`     | `0x7FD` | `partial` | `11 / 16` | `(z-1)/(z+1)`: `mathematical identity; consistent with ONE -> 3f490fda`; `Play!` `EATAN_TERMS` (`FETCHED`); `0x3F49_0FDA` / `vu_mul_rtz` / `t^2` stepping: `inferred; may not generalize` | `CVF_ZERO`/`CVF_NEGZERO`/`CVF_MIN_EXP`/`CVF_GARBAGE1` (`33e60000` vs `34000000`), `CVF_3PI_OVER2` (`3fae4be7` vs `3fae4be8`). Cycle 1 `Play!` `0x3F49_0FDB` (`4/16`); Cycle 2 `0x3F49_0FDA` RTZ (`11/16`); Cycle 3 `vu_mul_rtz` + `t^2` stepping (`11/16`); Cycle 4 `vu_div_rtz` (`12/16`, broke `EATANxz` `CVF_DECREASING` -> reverted to Cycle 3). `0x33e6_0000` reflects sub-`2^-24` (`2^-31`) EFU internal precision (`inferred; may not generalize`); stopped. |
| `EATANxy`   | `0x77C` | `match`   | `16 / 16` | `Play!` `MA_VU_Lower.cpp` (`FETCHED`) `(y-x)/(y+x)` + `EATAN_TERMS`; `0x3F49_0FDA` / `vu_mul_rtz` / `t^2` stepping: `inferred; may not generalize`                                        | None. Reached `16/16` at Cycle 2; preserved under Cycle 3 (`vu_mul_rtz` + `t^2` stepping); reverted Cycle 4 `vu_div_rtz` to keep `EATANxz` at `16/16`.                                                                                                                                                                                                                                                                                                              |
| `EATANxz`   | `0x77D` | `match`   | `16 / 16` | `Play!` `MA_VU_Lower.cpp` (`FETCHED`) `(z-x)/(z+x)` + `EATAN_TERMS`; `0x3F49_0FDA` / `vu_mul_rtz` / `t^2` stepping: `inferred; may not generalize`                                        | None. Reached `16/16` at Cycle 2; preserved under Cycle 3; Cycle 4 `vu_div_rtz` broke `CVF_DECREASING` (`3eed6339` vs `3eed633a`) -> reverted to Cycle 3 (`16/16`).                                                                                                                                                                                                                                                                                                 |

---

## 13. Graphics Synthesizer (`crates/ps2-gs`) — Phase 2b Step 1 (Registers, 4 MB VRAM Swizzling & Transfers)

Implemented in `crates/ps2-gs` (depends only on `ps2-common`, `bitflags`, `thiserror`, `tracing`; `#![forbid(unsafe_code)]`) and wired into `crates/ps2-core::bus::GsPrivilegedStub::core` while keeping `SIGNAL`/`FINISH`/`LABEL`/`CSR`/`IMR`/`SIGLBLID` unchanged in `GsPrivilegedStub`. See `docs/GS_GUESSES.md` for all `GUESS` / `SEARCH-ONLY` items (`G-001`..`G-006`) and `docs/GS_PACKET_FORMAT.md` for `.gsp` scripts.

### 13.1 `FETCHED` Sources Used in Step 1

- **`local/ps2tek/index.html`** (`#gs`, `#gsprimitives`, `#gsvertexattributes`, `#gsframeandzbuffers`, `#gstransfers`, `#gstextures`, `#gsfog`, `#gsalphablending`, `#gstestsandpixelcontrol`, `#giftags`, `#gifdataformats`, `FETCHED`): internal register indices (`0x00..=0x62`), GIFtag/`PACKED`/`REGLIST`/`IMAGE` unpacking, `% 2048` transfer coordinate wrap, equal-bpp requirement for `TRXDIR=2`, and `TRXPOS.DIR` `0..=3`.
- **`Play!`** (`jpd002/Play-`, BSD-2-Clause, commit `1f27232772e484bfb79364b751b84f41f4c87481`, date read `2026-11-15`, `FETCHED` — see `THIRD_PARTY_NOTICES.md`):
  - `Source/gs/GsPixelFormats.h`, `Source/gs/GsPixelFormats.cpp`: page dimensions and block/column/word swizzle tables (`PSMCT32/24`, `PSMCT16/16S`, `PSMZ32/24`, `PSMZ16/16S`, `PSMT8`, `PSMT4`, `PSMT8H`, `PSMT4HL`, `PSMT4HH`).
  - `Source/gs/GSHandler.h`, `Source/gs/GSHandler.cpp`, `Source/gs/GSH_OpenGL/GSH_OpenGL.cpp`, `Source/gs/GSH_OpenGL/GSH_OpenGL_Texture.cpp`: register field layouts, `PSMT4HL`/`PSMT4HH` nibble offsets, `TEX2`->`TEX0` mask, `ALPHA.FIX`, `FOG.F`, and `PSMCT24` upper-byte preservation.
- **`ps2dev/ps2sdk`** (`AFL-2.0`, commit `b04e8973c8a9839d0653d87a8d30cc67fd3c3f05`, date read `2026-11-15`, `FETCHED` — see `THIRD_PARTY_NOTICES.md`):
  - `common/include/gs_gp.h`, `common/include/gs_privileged.h`, `common/include/gs_psm.h`, `ee/libgs/include/libgs.h`: cross-checked GP register bit layouts and PCRTC privileged display registers (`PMODE`, `SMODE2`, `DISPFB1/2`, `DISPLAY1/2`, `BGCOLOR`).

### 13.2 Cross-Source Discrepancies Resolved (`FETCHED`)

1. **`FOG` (`0x0A`) bit position**: `ps2tek` `#gsfog` says bits `0..=7`, whereas `ps2tek` `XYZF2`, `Play! GSHandler.cpp`, and `ps2sdk gs_gp.h` / `libgs.h` place 8-bit `F` in bits **`56..=63`**. Implemented bits `56..=63`.
2. **`ALPHA_1/2` (`0x42/0x43`) `FIX` field**: `ps2tek` `#gsalphablending` says bits `8..=15`, whereas `Play! GSHandler.h` and `ps2sdk gs_gp.h` / `libgs.h` place `FIX` in bits **`32..=39`**. Implemented bits `32..=39`.
3. **`DIMX` (`0x44`) element width**: `ps2sdk common/include/gs_gp.h` masks each matrix entry with `& 0x3` (2 bits, typo), whereas `ps2sdk ee/libgs/include/libgs.h` defines 16 signed **3-bit** entries (`-4..=+3`) at bit offsets `0, 4, 8, ..., 60`. Implemented 3-bit two's-complement entries (`(raw3 << 5) >> 5`).
4. **`PSMT4HL` (`0x24`) vs `PSMT4HH` (`0x2C`)**: `ps2sdk common/include/gs_psm.h` comment swaps descriptions (`4HL` `"28 to 32"`, `4HH` `"24 to 27"`), whereas `Play! GSHandler.cpp` & `GSH_OpenGL_Texture.cpp` confirm `PSMT4HL = bits 24..=27` and `PSMT4HH = bits 28..=31`. Followed `Play!`.

---

## 14. Graphics Synthesizer (`crates/ps2-gs`) — Phase 2b Step 2 (Non-Textured Rasterizer & `ps2-gs-runner`)

### 14.1 Single-Source Coverage (`crates/ps2-gs/src/coverage.rs`)

Pixel center, top-left fill, sprite boundary, point snap, and Bresenham line-endpoint rules live in a single function (`coverage::is_pixel_covered`), switched globally via one constant (`coverage::ACTIVE_COVERAGE: CoverageConvention`, defaulting to `CoverageConvention::IntegerCenter` with `IntegerCenterHalfOpenLine` and `HalfPixelCenterHalfOpenLine` available for Step 4 A/B comparison without touching `raster.rs`).

Verbatim statements from Hans-Kristian Arntzen (`themaister`), _"PlayStation 2 GS emulation – The Final Frontier of Vulkan Compute Emulation"_ (2024-07-03, `https://themaister.net/blog/2024/07/03/playstation-2-gs-emulation-the-final-frontier-of-vulkan-compute-emulation/`, `FETCHED`):

- `"Triangles are top-left raster, just like modern GPUs."`
- `"Pixel center is on integer coordinate, just like D3D9."`
- `"Lines use Bresenham's algorithm"`
- `"Points snap to nearest pixel. Unsure which rounding is used though ..."`
- `"Sprites are simple quads with two coordinates."`

Unconfirmed sub-pixel rounding, sprite corner normalization, Bresenham endpoint inclusion, attribute interpolation truncation, `ZTE=0` handling, and Z-format bit masks are catalogued in `docs/GS_GUESSES.md` (`G-009`..`G-015`).

### 14.2 Primitives, Depth, Framebuffers & Dumper (`crates/ps2-gs/src/raster.rs`, `crates/ps2-gs-runner`)

- **Vertex assembly & shading** (`Play! Source/gs/GSH_OpenGL/GSH_OpenGL.cpp`, BSD-2-Clause, `FETCHED`): `PRIM` writes clear the vertex queue while `PRMODE`/`PRMODECONT` updates do not (`GsRegs::effective_prim()`); `XYZ2`/`XYZF2` trigger a drawing kick when the primitive's vertex count is met while `XYZ3`/`XYZF3` (`ADC`) advance strip/fan queues without drawing; flat shading (`IIP=0`) takes the final vertex color (`v1` for lines, `v2` for triangles); `Sprite` takes both flat color and depth `Z` from `v1`.
- **Coordinates, clipping & pixel tests** (`local/ps2tek/index.html`, `FETCHED`): `XYOFFSET_1/2` 12.4 fixed-point offsets are subtracted from `XYZ`/`XYZF`; `SCISSOR_1/2` clips inclusively to `[scax0..=scax1, scay0..=scay1]`; `TEST_1/2` implements `ZTE` and `ZTST` (`0=NEVER`, `1=ALWAYS`, `2=GEQUAL`, `3=GREATER`) alongside `ZBUF_1/2` (`ZMSK`, `PSMZ32`/`24`/`16`/`16S`).
- **Framebuffer write masking & formats** (`local/ps2tek/index.html`, `FETCHED`; `Play! GSH_OpenGL_Texture.cpp`, `FETCHED`): `FRAME.FBMSK` is applied in 32-bit RGBA space prior to format conversion (`PSMCT32`, `PSMCT24` preserving upper 8 bits `24..=31`, `PSMCT16`/`16S` packing `R[0..4]`, `G[5..9]`, `B[10..14]`, `A[15]` with mask bit 63 controlling alpha bit 15). Nearest texturing (`TME`) is implemented in Step 3a (§16); fog/alpha-blending/AA/alpha-test/dithering (`FGE`/`ABE`/`AA1`/`ATE`/`DATE`/`DTHE`/`COLCLAMP`/`FBA`) remain deferred to Step 3b/3c.
- **Standalone dumper (`crates/ps2-gs-runner`)**: executes `.gsp` packet streams headless via `ps2-gs` and exports PNG images (defaulting to `local/gs_out/`), supporting `--rect FBP,FBW,PSM,W,H` or `.gsp` `surface` directives (`9/9` frozen Step 2 suites; `16/16` with Step 3a in `=== GS RENDER GATE ===`).

---

## 15. Observed in PCSX2 (not hardware)

> [!NOTE]
> The measurements below are black-box comparisons against PCSX2, recorded for differential diagnosis prior to hardware/GS-dump verification. **PCSX2 is an emulator, not PS2 hardware**: matching PCSX2 raises confidence in conventional interpretations, while discrepancies remain open hypotheses until corroborated across additional probes or real PS2 hardware (`docs/GS_GUESSES.md`).

- **Reference setup (2026-11-17)**: PCSX2 `v2.8.2`, GS renderer `Software`, `Deinterlacing: No Deinterlacing`, `Bilinear Filtering: None`, `Anti-Blur` off, no post-processing, internal-resolution `320x240` screenshots booted via `Start File` from `local/pcsx2/{04,05,06,08,10}.elf`. Full diff report saved in `local/pcsx2/results.txt` (untracked).
- **Display & exact-match scenes (`04`, `05`, `06`)**:
  - `04_sprite_flat.gsp`, `05_triangle_flat.gsp`, `06_triangle_gouraud.gsp`: **`76800/76800` (`100.00%`) exact pixel match** (`pm1=0`, `gt1=0`, `max_delta=(0,0,0)`).
  - Confirms our no-syscall ELF stub (`local/pcsx2/*.elf`) + PCRTC setup (`G-016`: `PMODE=0xFFA5`, `SMODE1=0x7_4080_4504`, `SMODE2=0`, `DISPFB1=0xA00`, `DISPLAY1=0xE_F9FF_0381_927C`, `BGCOLOR=0`) yields unscaled `320x240` output with `A=0x80` pixels undimmed.
- **Scene `10_subpixel_probe.gsp` (`76800/76800` after adopting `IntegerCenterHalfOpenLine`; `76794/76800` before)**:
  - **Adopted convention (`G-009`, `G-011`)**: `ACTIVE_COVERAGE = CoverageConvention::IntegerCenterHalfOpenLine` — **adopted: matches PCSX2 v2.8.2 on scene 10; hardware unconfirmed** (`HalfPixelCenterHalfOpenLine` fails `4` Points `P2,P3,P5,P6` and `1` Sprite `S2`; added to `--gate` under `"PCSX2-observed (v2.8.2), not hardware"`).
  - **Points (`7/7` match)**: PCSX2 snapped `P2 (52.5, 20.0) -> (53, 20)` and `P5 (52.0, 40.5) -> (52, 41)` (half-up integer-center rounding, `G-009`).
  - **Sprites (`3/3` match)**: PCSX2 rendered `S0`, reversed-corner `S1` (`[50..57] x [150..157]`), and subpixel `S2` (`[81..84] x [150..153]`, excluding `x=80`, `G-010`).
  - **Lines (`6/6` match under `IntegerCenterHalfOpenLine`; `0/6` under `IntegerCenter`)**: PCSX2 omitted all `6` final endpoints (`(28,80)`, `(50,80)`, `(90,84)`, `(28,114)`, `(54,110)`, `(80,110)`), including reversed horizontal `L1`, steep negative-`dY` `L4`, and zero-length `L5` (`G-011`), while matching `L3` half-step tie-breaks (`(21,111)` etc.). Fixture `08`'s guide `LineStrip` `(39,29)->(280,29)->(280,210)->(39,210)->(39,29)` is a closed loop (`v4 == v0`), so `0` border pixels changed.
- **Scenes `08`, `11`, `12`, `13` (`G-012` Gouraud & Z Interpolation — 1-Round Analysis)**:
  - **Scene `13_gouraud_z_probe.gsp` (`76800/76800`, `100.00%` exact)**: Both small `Z` (`1000..1017` across `W=281`, `dZ/dx=17/281`) and high-bit `Z` (`0x0100_0000..0x0100_0013`, where IEEE `f32` ULP is `2.0`) matched PCSX2 `v2.8.2` Software at every pixel under `ZTST=GEQUAL`.
  - **Fractional-slope Gouraud RGB diffs (`gt1=0`, `max_delta=(1,1,1)` / `(1,1,0)`)**: `08` (`3049/28008` tri px = `96.03%` full frame), `11` (`2453` total = `2439/15197` wide + `14/945` narrow = `96.81%`), `12` (`4518/21537` tri px = `94.12%`). All mismatches lie inside triangles and differ by at most `±1` LSB.
  - **Verified sign rule (`pcsx2 - ours`)**: PCSX2 lags exact rational floor in the direction of horizontal travel (`dC/dx < 0 => +1`, `dC/dx > 0 => -1`, `dC/dx == 0 => 0`):
    - `08`: `R` (`dR/dx=-0.40506 < 0`): `-1: 0, 0: 26034, +1: 1974` (`0` viol); `G` (`+0.50633 > 0`): `-1: 1199, 0: 26808, +1: 1` (`1` viol at `(68,150)` exact `126.997553`); `B` (`0`): `-1: 0, 0: 28008, +1: 0` (`0` viol).
    - `11_wide`: `R` (`-0.77199 < 0`): `-1: 2, 0: 14423, +1: 772` (`2` viol); `G` (`+0.76873 > 0`): `-1: 1785, 0: 13412, +1: 0` (`0` viol); `B` (`0`): `0` viol.
    - `11_narrow`: `R` (`-11.73684 < 0`): `-1: 0, 0: 942, +1: 3` (`0` viol); `G` (`+11.84211 > 0`): `-1: 4, 0: 941, +1: 0` (`0` viol); `B` (`+5.52632 > 0`): `-1: 7, 0: 938, +1: 0` (`0` viol).
    - `12_slanted`: `R` (`-0.76003 < 0`): `-1: 0, 0: 21145, +1: 392` (`0` viol); `G` (`+0.82754 > 0`): `-1: 2075, 0: 19462, +1: 0` (`0` viol); `B` (`-0.88839 < 0`): `-1: 0, 0: 19010, +1: 2527` (`0` viol).
  - **Mismatch rate vs span distance `(px - min_x)`**: grows monotonically along unclipped spans — `11_wide`: `2.43%` (`0..29`), `7.23%`, `11.94%`, `16.74%`, `21.14%`, `25.33%`, `30.49%`, `37.61%`, `39.02%` (`240..269`), `35.50%` (`270..299`), `25.00%` (`1/4` at `300..306`); `11_narrow` (`W<=19`): `1.48%` (`14/945`); `12`: `4.88%` (`0..29`) to `52.74%` (`180..209`) and `100%` (`1/1` at `210`). On `08`, `SCISSOR_1.SCAX0=40` clips the left edge on rows `y=181..209` (`x_tri_left` drops from `40.50` to `24.08`, shifting `min_x` to `40` by up to `~16` px relative to the unclipped triangle edge), giving `1.91%` (`0..29`) to `26.17%` (`210..239`).
  - **Reproducible analysis & candidate model validation (`08`-parameterized, evaluated unchanged on `06, 11, 12`)**: For any triangle with vertices `(x_k, y_k, C_k)` inside `[min_y..=max_y]` and row span `[min_x..=max_x]`, exact gradients are computed via the 2D planar determinant `dC/dx = (dc1*dy02 - dc2*dy01) / area`, `dC/dy = (dc2*dx01 - dc1*dx02) / area` and compared per pixel across models parameterized strictly on Scene `08`:
    - `M0_exact_floor` (retained in `ps2-gs`): `06=0, 08=3049, 11=2453 (2439+14), 12=4518`
    - `M1_exact_start_trunc_Q8`: `floor(C(min_x,y)*2^8) + dx*trunc(dC/dx*2^8)` -> `06=0, 08=8584, 11=5201 (5169+32), 12=5309`
    - `M1_exact_start_trunc_Q9`: `floor(C(min_x,y)*2^9) + dx*trunc(dC/dx*2^9)` -> `06=0, 08=191, 11=76 (69+7), 12=157`
    - `M1_exact_start_trunc_Q10`: `floor(C(min_x,y)*2^10) + dx*trunc(dC/dx*2^10)` -> `06=0, 08=191, 11=1550 (1543+7), 12=2836`
    - `M2_edge_start_trunc_Q9`: left-edge start + `trunc((min_x-x_edge)*dC/dx*2^9)` -> `06=116, 08=198, 11=82 (76+6), 12=180`
    - `M2_edge_start_trunc_Q10`: same in `Q10` -> `06=116, 08=197, 11=1549 (1543+6), 12=2811`
    - `M2b_plane_step_yx_Q9`: integer Y/X accumulation from `v0` in `Q9` -> `06=7080, 08=4381, 11=2689 (2517+172), 12=3202`
    - `M3a_simd4_Q7_min_x` (fits `6960/6960` `min_x%4==0` rows on `08`; may not generalize): `06=0, 08=124, 11=62 (57+5), 12=125`
    - `M3b_simd4_Q7_align4` (`align4 = min_x & !3`; may not generalize): `06=0, 08=192, 11=117 (114+3), 12=239`
    - `M4_f32_iter_min_x`: `C(min_x,y) as f32` with per-px `+= dC/dx as f32` -> `06=0, 08=3043, 11=2453 (2439+14), 12=4518`
    - `M4b_f32_plane_trunc`: `floor(c0 + dC/dx*(x-x0) + dC/dy*(y-y0))` in `f32` -> `06=0, 08=3049, 11=2454 (2440+14), 12=4518`
    - No tested model achieves `0` diffs across `{06, 08, 11, 12}` (`Q7` aligned-row fit leaves `124–192` unaligned diffs on `08` and fails `11`/`12`); exact rational floor is retained in `ps2-gs` with this documented `±1` LSB difference (`G-012`).
    - **Selection caveat (`M1 Q9` vs `M1 Q10`)**: `M1_exact_start_trunc_Q9` and `M1_exact_start_trunc_Q10` tie on Scene `08` (`191` differing pixels each), so choosing `Q9` over `Q10` used Scenes `11` and `12` and is therefore **not validated**. Exact rational floor stays in `ps2-gs`; `M1 Q9` is a candidate for a later validation on a fresh Gouraud scene whose predictions are frozen before running PCSX2.
  - **Step 3 `UV` & `ST/Q` note**: Truncated fixed-point stepping of non-perspective `UV` (`FST=1`) would lag identically near integer texel boundaries on wide irrational-slope triangles, whereas perspective `ST/Q` (`FST=0`) divides `S/Q, T/Q` in `f32` per pixel; axis-aligned sprites with exact texel steps avoid drift. Test with two wide (`W=281`) contrasting-texel triangles (`dU/dx=13/281` `UV`, `Q=1.0..3.0` `ST/Q`).
- **Step 3a Textured-Sprite Checkpoint Scenes (`3a_psmct32_modulate`, `3a_psmt8_csm1`, `3a_psmt4hl_hh`)**:
  - **PCSX2 `v2.8.2` settings (2026-11-18)**: `Graphics API: Software Renderer`, `Display` (`Deinterlacing: No Deinterlacing`, `Bilinear Filtering: None`, `Anti-Blur` off, `Integer Scaling` off, `Screen Offsets` off, `Show Overscan` off, crop `0`), `Rendering` (`Texture Filtering: Nearest`, `Software Rendering Threads: 3`, `Auto Flush` on, `Mipmapping` off), `Post-Processing` all off, `Media Capture` (`Screenshot Capture Setup` -> `Resolution: Internal Resolution (No Aspect Correction)`, PNG, `320x240`), booted via `Start File`.
  - **Prediction timing (predictions not frozen in a standalone commit)**: The hand-derived expectations in `verify_10..12` (`crates/ps2-autotest/src/gs_gate.rs`) and the Step 3a rasterizer were committed in `af3ffbf` on `2026-11-17` (`2026-11-17T21:24:04+08:00`) before the PCSX2 screenshots existed (`local/pcsx2/3a_*_pcsx2.png`, `2026-11-18`, `LastWriteTime` `21:19:01..21:21:13`), so PCSX2 output could not have influenced them; however, no standalone prediction-table commit was made in `docs/GS_GUESSES.md` (predictions not frozen in a standalone commit).
  - **Results (`100.00%` exact on all three; added to `--gate` under `"PCSX2-observed (v2.8.2), not hardware"`)**:
    - `3a_psmct32_modulate` (`tests/gs_render/10_tex_psmct32_uv_modulate.gsp`): **`76800/76800` (`100.00%`) exact** (`pm1=0, gt1=0, max_delta=(0,0,0), mae=0.0000, rmse=0.0000`). Tests `PSMCT32` `HOST->LOCAL` swizzle (`G-007`), `Sprite` `PRIM.FST=1` `UV` (`1x` and `2x` exact texel steps, `G-019`), and `TFX=0` (`Modulate`) with `TCC=1` (`G-020`).
    - `3a_psmt8_csm1` (`tests/gs_render/11_tex_psmt8_csm1_swizzle.gsp`): **`76800/76800` (`100.00%`) exact** (`pm1=0, gt1=0, max_delta=(0,0,0), mae=0.0000, rmse=0.0000`). Tests `PSMT8` page/block/column swizzle (`G-007`), `CSM1` 8-bit `PSMCT32` CLUT `0x08 <-> 0x10` entry swizzle across distinct entries `8..=23`, `CLD=1` reload, and `TFX=1` (`Decal`) with `TCC=1` (`G-020`, `G-021`).
    - `3a_psmt4hl_hh` (`tests/gs_render/12_tex_psmt4hl_hh.gsp`): **`76800/76800` (`100.00%`) exact** (`pm1=0, gt1=0, max_delta=(0,0,0), mae=0.0000, rmse=0.0000`). Confirms `G-008` (`PSMT4HL = bits 24..=27` green/blue, `PSMT4HH = bits 28..=31` magenta/yellow, consistent with PCSX2 `v2.8.2` and `Play!`, differing from the `ps2sdk` `gs_psm.h` comment), `CSM1` 4-bit CLUT lookup (`G-007`, `G-021`), and `TEX2_1` format switch with `CLD=0` cache retention (`G-005`, `G-021`).
- **Step 3a Textured-Triangle Probes (`14`, `15`, `16`; blind pre-registered comparison)**:
  - **Pre-registration timing**: Hand-derived predictions for all three probes were committed alone in `docs/GS_GUESSES.md` at `98ea99d` (`2026-11-18T21:35:24+08:00`), ELFs/`*_ours.png` were emitted at `2026-11-18 21:38:06`, and PCSX2 `v2.8.2` Software screenshots (`local/pcsx2/14..16_*_pcsx2.png`, same settings as above) were captured at `2026-11-19 09:37:02..09:38:26`. All `18/18` frozen pixel predictions matched PCSX2 (`6/6` each).
  - **Results (`--compare-png --max-mismatches 32`)**:
    - `14_tex_tri_wide_uv.gsp` (`W=281, H=140, dU/dx=13/281`, linear `UV`, `TFX=1` Decal): **`76800/76800` (`100.00%`) exact** (`pm1=0, gt1=0, max_delta=(0,0,0), mae=0.0000, rmse=0.0000`). All `140` exact-integer pixels are at `dx=0` (`u=0`, clamped); tightest positive margin `(193, 30..83)` (`dx=173`, `u = 8 + 1/281 = 8.003559`) matched texel `8`. Added to `--gate` under `"PCSX2-observed (v2.8.2), not hardware"`.
    - `15_tex_tri_stq_perspective.gsp` (`W=281, H=140, Q=1.0..3.0`, perspective `ST/Q`, `TFX=1` Decal): **`76800/76800` (`100.00%`) exact** (`pm1=0, gt1=0, max_delta=(0,0,0), mae=0.0000, rmse=0.0000`), including tightest margins `(168, 40)` (`u = 10 + 2/577 = 10.003466`) and `(245, 40)` (`u = 12 + 3/731 = 12.004104`). Added to `--gate` under `"PCSX2-observed (v2.8.2), not hardware"`.
    - `16_tex_tri_narrow.gsp` (`W=19, H=190, u=(150*dx+3*dy)/190`, linear `UV`, `TFX=1` Decal): **`76791/76800` (`99.99%`)**, **`9` pixels differ by `-1` texel** (`gt1=9, max_delta=(192,176,208)`). Added to `--gate` as `KNOWN-DIFFERENCE` (`G-022`).
  - **Exhaustive integer-`u` verification of Probe `16` (`1900` covered pixels, `0` non-integer mismatches, `0` outside mismatches)**:
    - All `10` covered pixels where `150*dx + 3*dy ≡ 0 (mod 190)` (`dy = 10*m`, `dx ≡ -4*m (mod 19)`, `dx + m < 19`):
      - `(40, 20)` (`dx=0, dy=0`, `u=0`): matched (`texel 0`; both exact vertex start `v0` and `CLAMP_1=0x05` clamps `-1 -> 0`).
      - `(55, 30)` (`dx=15, dy=10`, `u=12 -> PCSX2 11`), `(51, 40)` (`11,20`, `9 -> 8`), `(47, 50)` (`7,30`, `6 -> 5`), `(43, 60)` (`3,40`, `3 -> 2`), `(50, 90)` (`10,70`, `9 -> 8`), `(46, 100)` (`6,80`, `6 -> 5`), `(42, 110)` (`2,90`, `3 -> 2`), `(45, 150)` (`5,130`, `6 -> 5`), `(41, 160)` (`1,140`, `3 -> 2`): **all `9/9` interior positive integer-`u` pixels — and no others — differ by `-1` texel** (`G-022`).
    - **`V` invariance in Probe `16`**: All three vertices have constant `V = 1.0` (`dV/dx = dV/dy = 0`) and all `4` texel rows `v in 0..=3` carry identical column colors `C[0..15]`, so `V` cannot affect output color in `16`.
  - **Pre-defined UV candidate model evaluation (`14, 15, 16`, `3a` sprites `10, 11, 12`, and Gouraud `08, 11, 12`)**:
    - **Family (A) — Fixed-point `Qn` stepping** (exact start, gradients truncated toward zero at `Qn` fractional bits per texel; scanned `n = 4..=30`):
      - `A1_trunc_Qn` (exact `v0` start, `du_dx` & `du_dy` truncated toward zero) and `A2_row_trunc_Qn` (exact row start `floor(u_row*2^n)`, `du_dx` truncated toward zero): reproduce `{14, 16, 10, 11, 12}` with **`0` mismatches for all `n >= 16`** (`n = 15` fails `14` on `54` pixels at `dx=173`; `n = 14` also fails `16` on `1` pixel at `frac=1/190`; `A2` hits `0` on `16` for `n >= 12`). Quantizing `S, Q` in `15` at `Qn` requires **`n >= 18`** for `0` diffs across all `6` scenes (`14, 15, 16, 10, 11, 12`) (**fits 6 scenes; may not generalize**). Using `f32` `ST/Q` for `15` + `A1_trunc_Qn` (`n >= 16`) for `UV` also gives `0` diffs across all `6` scenes (**fits 6 scenes; may not generalize**). `A1_floor_Qn` (floor toward `-∞`) is identical to `A1_trunc_Qn` on positive gradients (`14, 15, 16`) (**fits 6 scenes; may not generalize**) and diverges on negative `dU/dx` (Probe `17`). Control `A3_round_Qn` (round-to-nearest) fails `16` at nearly all `n` (`16, 17, 18, 19, 21..26, 28..30`).
    - **Family (B) — `f32` plane evaluation `u = a*dx + b*dy + c`**: All `10` variants (`B1..B4b` operation/FMA orders, `B6` `f32`-determinant gradients, `B7` `f32` barycentric, and iterative `B5`) reproduce `14`, `15`, and `3a` sprites (`0` diffs) but **fail Probe `16`** (`9` diffs for `B1..B4b, B6, B7`; `7` diffs for `B5`) because `15/19` rounds **up** in IEEE `f32` (`+2.823e-8`). Ruled out for `16`.
    - **Family (C) — `floor(u - eps)` tie-break**: `C1` (applied to all primitives) **fails `3a` sprites `10..12`** (`1725` diffs in `10` for any `eps > 0`). `C2` (triangles only) gives `0` diffs across `{14, 15, 16, 10, 11, 12}` for **`0 < eps < 2/577 ≈ 0.0034662`** (`0 < eps < 1/281 ≈ 0.0035587` on `UV`-only `14, 16`) (**fits 6 scenes; may not generalize**; tested directly by dyadic triangle Probe `19`).
    - **Precision bounds**: Probe `14` `(193, 40)` (`dx=173, u=8+1/281=8.003559`) bounds horizontal `UV` gradient lag to `eps_x < 1/(173*281) ≈ 2.057e-5` (`n >= 16` fractional bits/texel for `A1`/`A2`, or `eps < 1/281` for `C2`); Probe `15` `(168, 40)` (`u=10+2/577`) bounds `eps < 2/577` (`n >= 18` for quantized `S, Q`); Probe `16` (`(50, 27)` & `(53, 67)` at `+1/190` matched, all `9` interior exact-integer ties dropped by `-1`) requires `n >= 15` (`A1`) / `n >= 12` (`A2`) and strictly negative bias at positive non-dyadic integer ties (`0 < bias < 1/190`).
    - **UV vs Gouraud RGB precision (`08, 11, 12`)**: **No single model or precision explains both UV and Gouraud color.** At `n >= 16` (required by UV Probe `14`), `A1`/`A2` revert to `~3000 / ~2450 / ~4500` diffs on Gouraud `08/11/12`; at `n = 9` (best `A2` Gouraud fit: `191/75/157`), UV Probes `14` and `15` explode to `2538` and `3462` diffs; `C2` breaks Gouraud `11` (`15211` diffs on constant `B = 128`). UV interpolation in PCSX2 `v2.8.2` Software operates at high fractional precision, whereas Gouraud RGB exhibits much coarser (`~Q7–Q9`) lag. Exact rational floor remains in `ps2-gs` (`G-012`, `G-019`, `G-022`). _(Scratch tool reconciliation: an earlier scratch `ExactFloor` run reported `2452` vs `2453` on Gouraud Scene `11` because it used `f64` plane evaluation instead of `i128` rational division at `(155, 180)`, where exact `G = 21` evaluated to `20.999999999999993` in `f64`; fixing the scratch copy to `i128` `div_euclid` matches `ps2-gs` and `2453` exactly.)_
- **Step 3a Pre-Registered UV Tie-Break Probes (`17`, `18`, `19`; blind pre-registered comparison)**:
  - **Pre-registration timing**: Hand-derived predictions for `ExactFloor` and every surviving model (`A1_trunc`, `A1_floor`, `A2_row_trunc`, `C2_tri_eps`) were committed alone in `docs/GS_GUESSES.md` at `77306c3` (`2026-11-19T09:57:22+08:00`), ELFs/`*_ours.png` were emitted at `2026-11-19 09:59:46..47`, and PCSX2 `v2.8.2` Software screenshots (`local/pcsx2/17..19_*_pcsx2.png`, same settings) were captured at `2026-11-19 18:57:10..18:58:35`.
  - **Results (`--compare-png --max-mismatches 32`)**:
    - `17_tex_tri_neg_dudx.gsp` (`W=268, H=140, dU/dx=-3/67, dU/dy=0`): **`76800/76800` (`100.00%`) exact** (`pm1=0, gt1=0`). All `6/6` frozen predictions matched `ExactFloor`/`A1_trunc`/`A2_row_trunc` (zero flips at exact integers `u=9, 6, 3`); **eliminates `A1_floor` (`210` diffs) and `C2_tri_eps` (`350` diffs)**. Added to `--gate` (`PASS`).
    - `19_tex_tri_dyadic.gsp` (`W=16, H=16, dU/dx=1, dV/dy=1`): **`76800/76800` (`100.00%`) exact** (`pm1=0, gt1=0`). All `5/5` frozen predictions matched `ExactFloor`/`A*` (zero flips on dyadic integer steps); **double-eliminates `C2_tri_eps` (`135` diffs)**. Added to `--gate` (`PASS`).
    - `18_tex_tri_non_dyadic_uv.gsp` (`W=190, H=150`, `8x8` 2D plaid, `u = 7*dx/190 + dy/50`, `v = dx/95 + 4*dy/75`): **`76782/76800` (`99.98%`)**, **`18` pixels differ by whole texels** (`gt1=18`, `0` non-integer mismatches, `0` outside mismatches). Added to `--gate` as `KNOWN-DIFF` (`G-022`).
      - Exhaustive check of all `22` covered pixels where exact `u` or exact `v` is an integer: all `4/4` row-start (`dx = 0`, `x = 40`) ties matched (`(40,30) (0,0)`, `(40,80) u=1 -> (1,2)`, `(40,105) v=4 -> (1,4)`, `(40,130) u=2 -> (2,5)` — **eliminating `A1_trunc`**, which flipped `(40,80)`, `(40,105)`, `(40,130)`), while all `18/18` interior (`dx > 0`) ties flipped independently for `U` only (`9` px), `V` only (`5` px), or both (`4` px). Every mismatch satisfies `x = 40 + 19k` (`k >= 1`) and `5 | y` because `19 | dx` and `5 | dy` are necessary for `(35*dx+19*dy)/950` or `(15*dx+76*dy)/1425` to be integers, and `dx > 0` excludes `k = 0`.
  - **Surviving models across all `9` texture scenes (`10, 11, 12, 14, 15, 16, 17, 18, 19`, `691,200` pixels)**:
    - **`A2_row_floor_trunc_Qn`** (`row_q = floor(exact(min_x, y)*2^n)`, horizontal `step_x = trunc(grad_x*2^n)` toward zero): **`0` mismatches across all `9` scenes for all `n >= 18`** (`18..=30`; fails `18` with `10` diffs at `n=16` and `2` diffs at `n=17`) (**fits 9 scenes; may not generalize**).
    - **`A2c_f32_row_trunc_Qn`** (`f32` row start truncated to `Qn`, horizontal trunc toward zero): **`0` mismatches across all `9` scenes for `18 <= n <= 24`** (fails for `n >= 25` due to `f32` 24-bit mantissa) (**fits 9 scenes; may not generalize**).
    - **`C3_eps_horiz_pos_nd`** (piecewise rule: `floor(u - eps)` only when `dx_row > 0` and `grad_x > 0` non-dyadic, `0 < eps < 1/1425`): **`0` mismatches across all `9` scenes** (**fits 9 scenes; may not generalize**).
    - Eliminated on the 9-scene set: `A1_trunc_Q18` (`3` diffs on `18` at `dx=0`), `A1_floor_Q18` (`210` on `17`, `3` on `18`), `A2d_row_simd4_trunc_Qn` (`3` diffs on `16` for all `n`), `A2b_row_round_trunc_Qn` (fails `16` at `n=20,21,23,25..28`), `A3_round` (`19` on `18`), `B1`/`B5` `f32` (`26`/`17` total), `C1` (`2213`), `C2` (`488`).
    - **Updated UV precision bound**: Probe `18` pixel `(130, 31)` (`dx = 90, dy = 1`, exact `v = 1426/1425 = 1 + 1/1425 = 1.000702`, matched!) tightens horizontal step truncation error to `eps_x < 1 / (90 * 1425) = 1 / 128,250 ≈ 7.797e-6`, raising the `A2` lower bound on UV alone from `n >= 16` to **`n >= 18` fractional bits per texel** (`Q14+` in raw `12.4` UV units).
  - **Untested areas remaining**: `V` gradients tested only in Probe `18` (and only positive `dV/dx, dV/dy`); negative `dV/dx`, negative `dU/dy`/`dV/dy`; slanted left-edge triangles where `min_x` varies per row (testing `row_q` evaluation on non-vertical left edges); `ST/Q` exact-integer ties and `Q == 0`; textured `Line` and `Point`; non-dyadic `Sprite` scaling; `CLAMP` modes `2`/`3`; `CSM2`/`TEXCLUT`; `TEXA`/`AEM`; `TFX` `Highlight`/`Highlight2` & `TCC=0`; and real PS2 hardware. Exact rational floor stays in `ps2-gs` pending adoption decision.
- **Step 3b/3c Pre-Registered Diagnostic Probes (`20..24`; blind pre-registered comparison)**:
  - **Pre-registration timing**: Hand-derived predictions for `ps2-gs` and all alternative models were committed alone in `docs/GS_GUESSES.md` at `5160f1d` (`2026-11-21T23:52:01+08:00`) before any `tests/gs_probes/20..24_*.gsp`, `.elf`, or `*_ours.png` files existed (`73/73` verified on `*_ours.png` at `2026-11-21T23:59:57+08:00`). PCSX2 `v2.8.2` Software screenshots (`local/pcsx2/20..24_*_pcsx2.png`, `320x240`, `1x1` unscaled) were captured immediately afterward (`2026-11-22`).
  - **Exact PCSX2 `v2.8.2` settings used (verified from owner screenshots)**: `Graphics API: Software Renderer`, `Display` (`Deinterlacing: No Deinterlacing`, `Bilinear Filtering: None`, `Vertical Stretch: 100%`, `Crop: 0px`, `Anti-Blur`/`Integer Scaling`/`Screen Offsets`/`Show Overscan` unchecked), `Rendering` (`Texture Filtering: Bilinear (PS2)`, `Software Rendering Threads: 3 threads`, `[✓] Auto Flush`, **`[ ] Mipmapping` unchecked**), `Post-Processing` all `None (Default)` / unchecked, `Media Capture` (`Resolution: Internal Resolution (No Aspect Correction)`, `PNG`, `90%`).
  - **Results — Initial Pass (`[ ] Mipmapping` unchecked, pre-adoption) & Probe `24` Recapture (`[✓] Mipmapping` checked) + Targeted Adoptions (`G-023`, `G-024`, `G-025`, `G-031`)**:
    1. **`20_probe_abe_colclamp.gsp`** (`G-026`, `G-027`): **`76800/76800` (`100.00%`) exact** (`pm1=0, gt1=0, max_delta=(0,0,0), mae=0.0000, rmse=0.0000`). All `9/9` frozen predictions matched PCSX2: standard `(Cs-Cd)*As>>7+Cd` (`#78A078`), overbright `FIX=0xC0` with `R=610 > 511` under `COLCLAMP=1` (`#FFFFEB`, no prior 9/10-bit wrap) and `COLCLAMP=0` (`#62D6EB`), odd negative numerators `(-3,-75,-129)` confirming signed arithmetic `>> 7` floor (`#C7633A` and `#FFFFFE`, ruling out trunc-zero `#C8643B`/`#0000FF` and round-nearest `#C8633B`/`#00FFFF`), `PABE=1` gating on `As=0x7F` vs `0x80` (`ABE=1` and `ABE=0`), and reserved `ALPHA.A=3 -> 0` (`#000000`). Added to `--gate` (`PASS`).
    2. **`21_probe_ate_date_fba.gsp`** (`G-024`, `G-025`, `G-026`, `G-027`): **Initial `72576/76800` (`4224` diffs across 3 exact blocks) -> Post-adoption `76800/76800` (`100.00%`) exact** (`pm1=0, gt1=0, max_delta=(0,0,0), mae=0.0000, rmse=0.0000`; moved to `PASS` in `--gate`). All `PSMCT32` `ATE`/`AFAIL` (`KEEP`/`FB_ONLY`/`ZB_ONLY`/`RGB_ONLY`+`FBA=1`), `LESS`/`EQUAL`/`GREATER`, `DATE DATM=0/1`, `FBA=1`, plus `PSMCT16` swizzle, 5-to-8 `<< 3` zero-fill (`G-014`), `FBA=1` bit 15 (`#F8E000`), and `PSMCT16 C=Ad` (`a1=1 -> 0x80` `#604020`, `a1=0 -> #000000`, confirming `G-026`) matched initially; the 3 differing blocks were adopted into `crates/ps2-gs` (hardware unconfirmed):
       - `[16..79, 168..183]` (`1024` px): `PSMCT16` `AFAIL=RGB_ONLY` (both `FBA=0` TL and `FBA=1` TR) -> `pcsx2=#00F8F8` (**adopted `G-024`**: `RGB_ONLY` behaves as `FB_ONLY` on 16-bit targets, overwriting bit 15, matching Sony GS User's Manual §3.7.3 `SEARCH-ONLY` and PCSX2 `v2.8.2`, while `PSMCT32` still preserves destination alpha).
       - `[216..255, 152..191]` (`1600` px): `PSMCT24` `DATE=1, DATM=0` (shared eDRAM upper byte `0xC0`, bit 31 = `1`) -> `pcsx2=#285078` (**adopted `G-025`**: `PSMCT24`/`PSMZ24` `DATE` tests bit 31 of the shared 32-bit eDRAM word).
       - `[256..295, 152..191]` (`1600` px): `PSMCT24` `ALPHA C=Ad` -> `pcsx2=#C8A050` (**adopted `G-025`**: `PSMCT24`/`PSMZ24` `ALPHA C=Ad` resolves to constant `0x80`).
    3. **`22_probe_fog_dither.gsp`** (`G-023`, `G-028`, `G-029`): **Initial `67904/76800` (`8896` diffs) -> Post-adoption `76160/76800` (`99.17%`), `pm1=0`, `gt1=640` (`max_delta=(248,248,248)`)** — kept as `KNOWN-DIFF` in `--gate` solely for `G-028`. `SCANMSK=2/3` (including ZB write inhibit at `(280,72) #3C8CF0`), reserved `SCANMSK=1` (`#DCB428`), and `PSMCT32` ignoring `DTHE=1` (`#656565`) matched `100.00%`.
       - **Fog (`8256` px -> `0` diffs after `G-023` adoption)**: Adopted `((fog_q8 * C + (0x1_0000 - fog_q8) * FOGCOL) >> 16)` (`((F * C + (256 - F) * FOGCOL) >> 8)` with `Q8` sub-integer `F` interpolation on `Line`/`Triangle`), matching all `4/4` sprites (`F=0x00/0x40/0x80/0xFF`, `4,096/4,096`) and the entire `128x64` flat `IIP=0` triangle (`4,160/4,160`, incl. `dx=7, F=227.75 -> #F9BF3F`).
       - **`DTHE`/`DIMX` on `PSMCT16` flat `PRIM=6` sprites (`640` px `KNOWN-DIFF`, NOT adopted)**: PCSX2 `v2.8.2` Software produced `0` dithered pixels across Sub-box A (`1024/1024` uniform `#606060`, `128` `+3` diffs) and Sub-box C (`1024/1024` uniform `#000000`, `512` negative diffs). Retained as `KNOWN-DIFF` under `G-028` pending a Gouraud/real-hardware dither check.
    4. **`23_probe_bilinear_uv.gsp`** (`G-030`): **`67161/76800` (`87.45%`), `pm1=9639`, `gt1=0` (`max_delta=(1,1,1), mae=0.0595, rmse=0.2440`)** — kept as `KNOWN-DIFF` in `--gate` (**NOT adopted** pending real PS2 hardware). Texel centers (`0.5, 0.5` `#FF0BF7`), `CLAMP`/`REPEAT` edges (`#FF0BF7`/`#F81485`/`#F88219`), post-CLUT `PSMT8` blending (`#85128B`), and `ST/Q` `12.4` floor quantization (`P5` `dx=1` `#FF0BF7`, `dx=2` `#EF1AE8`) all matched `100.00%`. Across all `20,480` panel pixels (`P1..P5`), `Sep_HV_floor` (`h0 = ((16-uf)*c00+uf*c10)>>4`, `h1 = ((16-uf)*c01+uf*c11)>>4`, `out = ((16-vf)*h0+vf*h1)>>4`) gives `0/20,480` diffs (**fits Probe `23`; may not generalize**), while `ps2-gs` retains combined `>> 8` floor (`Comb_floor`, `9,639` `±1` LSB diffs).
    5. **`24_probe_mipmap_lod.gsp`** (`G-031`, `G-032`): **Initial `[ ] Mipmapping` `62658/76800` (`14142` diffs) -> Recaptured `[✓] Mipmapping` pre-adoption `68818/76800` (`7982` diffs) -> Post-`G-031`-adoption `73184/76800` (`95.29%`), `pm1=528`, `gt1=3088` (`3616` diffs, `max_delta=(225,225,225)`)** — kept as `KNOWN-DIFF` in `--gate` for `G-032`:
       - **`G-031` (100% matched after adopting Option B)**: Even with `[✓] Mipmapping` checked, both `Box 1A` (`MXL=0, MMAG=LINEAR, MMIN=NEAREST, K=0.0`) and `Box 1B` (`MXL=2, MMIN=2, K=0.0`) matched control `Box 1C` (`K=-0.0625`, `MMAG=LINEAR`) `2304/2304` exact (`(30,24) #A26E6E`, `(86,24) #A26E6E`) — **adopted Option B (`LOD <= 0.0 -> MMAG`, `LOD > 0.0 -> MMIN`)**. `Box 1D` (`FST=1 UV` + `LCM=0`, `RGBAQ.Q=0.5`) matched L0 (`#F31311`, confirming `Q=1.0`), and `Box 4E` (`Sprite ST/Q`, `Q0=1.0, Q1=0.5`) matched `1024/1024` L1 (`#12F412`, confirming uniform `v1.q`).
       - **`G-032` (`3,616` px `KNOWN-DIFF`, NOT adopted)**: `2B` (`K=1.0`), `2D` (`K=2.0`), `3A` (`K=0.5`, `#828311` confirming `>> 4` floor over `+8>>4`), `3B` (`K=1.0`), `3D` (`K=2.0`), `4A` (`Q=1.0`), and `4C` (`Q=0.5`) all matched `100.00%`. The `3,616` remaining diffs isolate 4 behaviors not corroborated by clean-room primary sources:
         - `2A` (`K=0.5`, `1024` px) & `2C` (`K=1.5`, `1024` px) under `MMIN=2 (NEAREST_MIPMAP_NEAREST)`: PCSX2 selected L1 (`#12F412`) and L2 (`#1113F3`) (`floor(lod + 0.5)` half-up), whereas `ps2-gs` and `FETCHED` `Play!` use `floor(lod)`.
         - `3C` (`K=1.5`, `MMIN=3`, `512` px): `x % 4 in {0, 1}` matched `#118382` (`512/1024`), while `x % 4 in {2, 3}` output `#118312` (`R`/`G` blended L1+L2, `B` stuck at `B_L1=0x12`) — a 4-wide SIMD lane quirk in PCSX2 Software, not hardware behavior.
         - `4B` (`Q=0.75`, `LOD=0.415037`, `MMIN=3`, `528` px): PCSX2 output `#957011` (8-bit `lf=106/256` / float-floor) vs `ps2-gs` 4-bit `lf=6/16` (`#9E6711`).
         - `4D` (`Q=0.25`, `LOD=2.0`, `MMIN=3`, `528` px): PCSX2 output `#1113F2` (`-1` LSB in `B`, `pm1=528`) vs `#1113F3` (consistent with fast `log2` slightly below `2.0` -> `lf=255/256`).

---

## 16. Graphics Synthesizer (`crates/ps2-gs`) — Phase 2b Step 3a (Nearest Texturing & CLUT)

### 16.1 `FETCHED` Behavior Implemented (`crates/ps2-gs/src/texture.rs`, `raster.rs`)

- **Texture coordinates & `TEX0`/`TEX2` (`local/ps2tek/index.html` `#gstextures`, `FETCHED`; `Play!` `commit 1f27232` `BSD-2`, `FETCHED`)**:
  - `PRIM.FST = 1` (`UV` `12.4` unsigned fixed-point, rounded/stepped by `div_euclid(16)`) and `PRIM.FST = 0` (`ST/Q` perspective coordinates with `U = (S/Q)*TW`, `V = (T/Q)*TH`, `floor()` to integer texel).
  - `Sprite` (`PRIM=6`) preserves swapped vertex corner pairing (`left_v`/`right_v` for `U`/`S`, `top_v`/`bot_v` for `V`/`T`) while using provoking vertex `v1` for color & `Z`.
  - `TEX2_1`/`TEX2_2` updates the non-base bits of `TEX0` (`PSM`, `CBP`, `CPSM`, `CSM`, `CSA`, `CLD`) without overwriting `TBP0`/`TBW`/`TW`/`TH`/`TCC`/`TFX`.
- **`CLAMP` modes (`WMS`/`WMT`) & `TEXA`/`AEM`**:
  - `0 = REPEAT` (`u & (size - 1)`), `1 = CLAMP` (`clamp(0, size - 1)`), `2 = REGION_CLAMP` (`clamp(MIN, MAX) & (size - 1)`), `3 = REGION_REPEAT` (`((u & MIN) | MAX) & (size - 1)`).
  - `PSMCT24` expands alpha with `TEXA.AEM` (`AEM=1 && RGB==0 -> A=0`, else `TA0`). `PSMCT16`/`16S` expands `5->8` via `<< 3` (`G-014` convention) and sets alpha to `0` (`AEM=1 && RGB==0`), `TA0` (`A1=0`), or `TA1` (`A1=1`).
- **Paletted formats & `CLUT` cache (`ClutCache`)**:
  - Supports `PSMCT32`, `PSMCT24`, `PSMCT16`, `PSMCT16S`, `PSMT8`, `PSMT4`, `PSMT8H`, `PSMT4HL`, and `PSMT4HH` (sharing upper bits `[24..27]` / `[28..31]` of 32-bit pixels with framebuffer formats).
  - `CSM1` 8-bit CLUT reads `256` entries applying the hardware `0x08 <-> 0x10` entry index swizzle (`Play! GSHandler.cpp::MakeLinearCLUT`, `FETCHED`); `CSM2` reads linear strip starting at `(TEXCLUT.COU*16, TEXCLUT.COV)` with `TEXCLUT.CBW` in `PSMCT16`. `CLD 0..=5` controls `CBP0`/`CBP1` conditional cache reload on `TEX0`/`TEX2` writes.
- **`TFX` combiner & `TCC`**: Implements `Modulate` (`0`, `(Cv*Ct)>>7` saturating at `255`), `Decal` (`1`, `Ct`), `Highlight` (`2`, `+ Av`), and `Highlight2` (`3`, `+ Av` RGB, `At` when `TCC=1`) with `TCC=0` forcing vertex alpha `Av`.
- **Gate & ELF Verification**: Suites `10..=16` added to `tests/gs_render/`, verified in `crates/ps2-autotest/src/gs_gate.rs` (`GS_RENDER_GATE_SUITES`, `16/16`) and `crates/ps2-autotest/src/gs_elf_gate.rs` (`STEP3A_GS_ELF_SUITES`, `16/16` `EE -> GIF -> GS` round-trip). `G-014` updated (`TME` implemented); new no-source gaps registered as `G-017`..`G-021` (`GUESS`) in `docs/GS_GUESSES.md`.

### 16.2 Step 3a PCSX2 Checkpoint & Planned Textured-Triangle Probe

- **Current Step 3a PCSX2 checkpoint scenes (`tests/gs_render/10..12`, sprites `PRIM=0x0116` only, `1x`/`2x` exact UV steps; no textured triangles)**:
  - `local/pcsx2/3a_psmct32_modulate.{elf,_ours.png}` (`10_tex_psmct32_uv_modulate.gsp`): `PSMCT32` `UV` `1x`/`2x` + `TFX=0 Modulate` (`G-019`, `G-020`).
  - `local/pcsx2/3a_psmt8_csm1.{elf,_ours.png}` (`11_tex_psmt8_csm1_swizzle.gsp`): `PSMT8` + `CSM1` `16x2` CLUT with entries `8..15` (green/cyan) vs `16..23` (orange/red) testing `0x08 <-> 0x10` swizzle (`G-021`).
  - `local/pcsx2/3a_psmt4hl_hh.{elf,_ours.png}` (`12_tex_psmt4hl_hh.gsp`): `PSMT4HL` green / `PSMT4HH` magenta pair via `TEX0_1` + `TEX2_1` (`G-008`, `G-021`).
- **Textured-triangle probes emitted (`tests/gs_probes/14..16_*.gsp`, predictions frozen in `docs/GS_GUESSES.md` commit `98ea99d` before ELF/PNG generation)**:
  - Uses a 16-column high-contrast `PSMCT32` stripe texture (`|ΔR| >= 80, |ΔG| >= 80, |ΔB| >= 80` between every adjacent texel pair `u` and `u+1`) with `TFX=1 (Decal)`:
    1. **`tests/gs_probes/14_tex_tri_wide_uv.gsp`** (`local/pcsx2/14_tex_tri_wide_uv.{elf,_ours.png}`): wide linear `UV` (`FST=1`, `W=281, H=140, dU/dx = 13/281`) with pixels within `1/281..11/281` (`< 1/16`) texel of every integer boundary `k = 1..=12`.
    2. **`tests/gs_probes/15_tex_tri_stq_perspective.gsp`** (`local/pcsx2/15_tex_tri_stq_perspective.{elf,_ours.png}`): wide perspective `ST/Q` (`FST=0`, `W=281, H=140, Q = 1.0..3.0, u(dx) = 39*dx/(281+2*dx)`) testing per-pixel `S/Q` division and boundary crossings within `2/577..15/407` (`< 1/16`) texel.
    3. **`tests/gs_probes/16_tex_tri_narrow.gsp`** (`local/pcsx2/16_tex_tri_narrow.{elf,_ours.png}`): narrow linear `UV` (`FST=1`, `W=19, H=190, u(dx,dy) = (150*dx+3*dy)/190`) isolating short-span `X/Y` setup rounding within `1/190` (`< 1/16`) texel of boundaries (`G-018`, `G-019`, `G-022`).
- **Pre-registered UV tie-break probes emitted (`tests/gs_probes/17..19_*.gsp`, predictions frozen in `docs/GS_GUESSES.md` commit `77306c3` before `.gsp`/ELF/PNG generation)**:
  1. **`tests/gs_probes/17_tex_tri_neg_dudx.gsp`** (`local/pcsx2/17_tex_tri_neg_dudx.{elf,_ours.png}`): negative `dU/dx = -3/67` (`W=268, H=140, dU/dy=0`) separating `A1_trunc`/`A2_row_trunc` (no flip at `u=9,6,3`) from `A1_floor`/`C2_tri_eps` (flips to `8,5,2`).
  2. **`tests/gs_probes/18_tex_tri_non_dyadic_uv.gsp`** (`local/pcsx2/18_tex_tri_non_dyadic_uv.{elf,_ours.png}`): non-dyadic 2D `U` & `V` (`W=190, H=150`, `8x8` plaid) separating `A1` vs `A2` at `(40, 80)` (`dx=0, dy=50, u=1`) and testing independent `V` and simultaneous `(U, V)` ties.
  3. **`tests/gs_probes/19_tex_tri_dyadic.gsp`** (`local/pcsx2/19_tex_tri_dyadic.{elf,_ours.png}`): dyadic `1` texel/pixel triangle (`W=16, H=16`, `16x16` plaid, `dU/dx=1, dV/dy=1`) separating fixed-point models (`0` flips) from `C2_tri_eps` (flips every interior pixel).

---

## 17. Graphics Synthesizer (`crates/ps2-gs`) — Phase 2b Step 3b (Per-Fragment Pipeline)

### 17.1 Stage Order & Primary-Source Formulas (`crates/ps2-gs/src/fragment.rs`, `raster.rs`)

Implemented strictly from clean-room primary sources (`local/ps2tek/index.html`, `ps2sdk` `AFL-2.0` commit `b04e8973`, `Play!` `BSD-2` commit `1f272327` `GSH_Vulkan.cpp`/`GSH_VulkanDrawDesktop.cpp`/`GSH_VulkanDrawUtils.cpp`/`GSH_VulkanMemoryUtils.cpp`, all `FETCHED`; plus Sony GS User's Manual summaries `SEARCH-ONLY`):

1. **`SCANMSK` (`0x22`, `FETCHED` `ps2sdk gs_gp.h` & `Play! GSH_VulkanDrawDesktop.cpp:701-722`)**: `2` skips even `Y`, `3` skips odd `Y` (inhibiting both FB and ZB writes); `0` and reserved `1` (`G-029`) allow all scanlines.
2. **Texture Mapping + `TFX` (Step 3a)**: Produces post-`TFX` `[r, g, b, a]` in `0..=255`.
3. **Fog (`PRIM.FGE`, `FOG.F` [bits `56..=63`], `XYZF2`/`XYZF3`, `FOGCOL`, `FETCHED` `ps2tek` `#gsfog`, `ps2sdk gs_gp.h`, `Play! GSH_Vulkan.cpp:667,1168-1173,1269`)**:
   - Always linearly interpolates vertex fog `F` across `Line` and `Triangle` in `Q8` (`8.8`) fixed-point regardless of `PRIM.IIP` (matching `ps2tek`/`Play!` and PCSX2 Probe `22`); uses provoking final vertex `v1.fog` on `Sprite` and `v0.fog` on `Point`.
   - Blends RGB only via `((fog_q8 * C + (0x1_0000 - fog_q8) * FOGCOL) >> 16)` (reducing to `((F * C + (256 - F) * FOGCOL) >> 8)` for integer `F`; adopted from Probe `22` vs PCSX2 `v2.8.2`, `G-023`, hardware unconfirmed); alpha `As` passes untouched.
4. **Alpha Test (`TEST.ATE`/`ATST`/`AREF`/`AFAIL`, `FETCHED` `ps2tek`, `ps2sdk libgs.h`, `Play! GSH_VulkanDrawUtils.cpp:247-311`)**:
   - All 8 `ATST` modes (`NEVER`, `ALWAYS`, `LESS`, `LEQUAL`, `EQUAL`, `GEQUAL`, `GREATER`, `NOTEQUAL`) tested against post-`TFX` `As`.
   - On failure, `AFAIL` clears individual write permissions (`KEEP` = none, `FB_ONLY` = clear depth, `ZB_ONLY` = clear rgb+alpha, `RGB_ONLY` = clear depth+alpha); `DATE` and `ZTE` still gate remaining writes (`FETCHED` `Play! GSH_VulkanDrawDesktop.cpp:772-860`). On `PSMCT16`/`16S`, `RGB_ONLY` behaves as `FB_ONLY` (writing bit 15, matching Sony GS User's Manual §3.7.3 `SEARCH-ONLY` + PCSX2 `v2.8.2` Probe `21`; adopted under `G-024`, hardware unconfirmed), while `PSMCT32` preserves destination alpha even when `FBA=1`.
5. **Destination Alpha Test (`TEST.DATE`/`DATM`, `FETCHED` `ps2tek`, `Play! GSH_VulkanDrawUtils.cpp:313-351`)**:
   - Tests bit 31 (`dst_raw & 0x8000_0000`) on 32-bit targets and on `PSMCT24`/`PSMZ24` (shared 32-bit eDRAM word; adopted from Probe `21` vs PCSX2 `v2.8.2`, `G-025`, hardware unconfirmed), and bit 15 (`dst_raw & 0x8000`) on 16-bit targets. Failure inhibits both FB and ZB writes.
6. **Depth Test (`TEST.ZTE`/`ZTST`, `ZBUF.ZMSK`, `FETCHED` `ps2tek`, `Play!`)**: Failure inhibits both FB and ZB writes; `ZTE=0` (`G-013`) or `ZMSK=1` inhibits Z-buffer write.
7. **Alpha Blending (`PRIM.ABE`, `ALPHA_1/2` `FIX` [bits `32..=39`], `PABE`, `FETCHED` `ps2tek`, `ps2sdk gs_gp.h`, `Play! GSH_VulkanDrawDesktop.cpp:861-883`, `GSH_VulkanMemoryUtils.cpp:176-189`)**:
   - Active iff `PRIM.ABE && (!PABE || (As & 0x80) != 0)` (`PABE` `SEARCH-ONLY` GS manual; `G-026`).
   - Computes `(((A - B) * C) >> 7) + D` on RGB using signed `i32` arithmetic right shift (`>> 7`, `Play! ShiftRightArithmetic`), leaving alpha at `As`. On `PSMCT16`/`16S`, destination 1-bit alpha unpacks to `a1 << 7` (`0x00` or `0x80`, unity in `>> 7`; `FETCHED` `Play!`, confirmed in Probe `21`, `G-026`); on `PSMCT24`/`PSMZ24`, `Ad` resolves to `0x80` (adopted from Probe `21` vs PCSX2 `v2.8.2`, `G-025`, hardware unconfirmed).
8. **Dithering (`DTHE`, `DIMX`, `FETCHED` `ps2sdk libgs.h:780-818` 3-bit signed `-4..=+3` nibbles; `SEARCH-ONLY` GS manual)**:
   - Applies `RGB += DIMX[y & 3][x & 3]` only on 16-bit targets (`PSMCT16`/`PSMCT16S`/`PSMZ16`/`PSMZ16S`) before `COLCLAMP` and `>> 3` quantization (`G-028`).
9. **Color Clamping (`COLCLAMP`, `FETCHED` `ps2tek`, `Play!`)**: `1` clamps RGB to `0..=255`; `0` wraps via `& 0xFF` (`G-027`).
10. **Alpha Correction (`FBA_1/2`, `FETCHED` `Play! GSH_VulkanDrawDesktop.cpp:885-888`, `ps2sdk gs_gp.h`) & `RGB_ONLY` / `FBMSK`**:
    - `FBA=1` forces `out_a |= 0x80` (bit 7 on 32-bit, bit 15 on 16-bit) after `ATE`/`PABE`/`ABE` and before `AFAIL=RGB_ONLY` alpha restoration and `FBMSK` masking (`G-024`, `G-027`).

### 17.2 Step 3b Deterministic Gate & ELF Self-Check Suites

- Added 4 deterministic `.gsp` fixtures to `tests/gs_render/`, verified in both `crates/ps2-autotest/src/gs_gate.rs` (`GS_RENDER_GATE_SUITES`, `20/20`) and `crates/ps2-autotest/src/gs_elf_gate.rs` (`STEP3B_GS_ELF_SUITES`, `20/20` `EE -> GIF -> GS` bit-identical round-trip):
  1. `17_alpha_blend_colclamp.gsp`: src-over `ALPHA`, additive overflow + subtractive underflow under `COLCLAMP=1/0`, `C=Ad`, and `PABE=1` (`As=0x7F` vs `0x80`).
  2. `18_alpha_test_date_fba.gsp`: `ATE` + all 4 `AFAIL` modes (`KEEP`, `FB_ONLY`, `ZB_ONLY`, `RGB_ONLY`) with Z-probe verification, `FBA=1`, and `DATE`/`DATM=0/1` on `PSMCT32` and `PSMCT16`.
  3. `19_fog_dither_scanmsk.gsp`: `FGE`/`FOGCOL`/`XYZF2` Gouraud triangle, `SCANMSK=2/3` (FB & ZB), and `DTHE`/`DIMX` Bayer dithering on `PSMCT16`.
  4. `20_tex_blend_fog_combo.gsp`: full pipeline ordering (`TME` + `TFX` -> `FGE` -> `ATE` -> `ABE` -> `COLCLAMP` -> `FBA`) across textured sprite and textured Gouraud triangle.
- **PCSX2 / real hardware status**: Blind pre-registered Step 3b probes `20..22` (`5160f1d`) were compared against PCSX2 `v2.8.2` Software and followed by targeted adoptions (`G-023`, `G-024`, `G-025`; see §15 & `docs/GS_GUESSES.md`): Probes `20` and `21` both match **`76800/76800` (`100.00%`)** (`PASS` in `--gate`); Probe `22` matches **`76160/76800` (`99.17%`)** (all `8,256` fog px exact; `640` flat-sprite `PSMCT16` `DTHE` px kept as `KNOWN-DIFF` under `G-028`); real PS2 hardware remains untested.

---

## 18. Graphics Synthesizer (`crates/ps2-gs`) — Phase 2b Step 3c (Bilinear Filtering, Mipmapping & `AA1`)

### 18.1 Sampling, LOD & `AA1` Rules (`crates/ps2-gs/src/texture.rs`, `raster.rs`, `regs.rs`, `vram.rs`)

Implemented strictly from clean-room primary sources (`local/ps2tek/index.html` `#gstextures`/`#gsprimitives`, `ps2sdk` `AFL-2.0` commit `b04e8973` `gs_gp.h`/`libgs.h`, `Play!` `BSD-2` commit `1f272327` `GSHandler.h`/`GSHandler.cpp`/`GSH_OpenGL_Shader.cpp`/`GSH_Vulkan.cpp`/`GSH_VulkanDrawDesktop.cpp`, all `FETCHED`; plus Sony GS User's Manual & Themaister `paraLLEl-GS` blog summaries `SEARCH-ONLY`):

1. **Bilinear Texture Filtering (`TEX1_1/2` `MMAG`, `MMIN`, `FETCHED` `Play!`; `SEARCH-ONLY` Themaister / GS manual)**:
   - Shifts level-space `12.4` coordinates (`UV` shifted right by `level.min(tw_log2/th_log2)`, or `ST/Q` quantized via `floor(u_tex * 16.0)`) by `-8` (`-0.5` texel), extracting base tap `(u0, v0)` (`div_euclid(16)`) and 4-bit fractional weights `uf, vf in 0..=15` (`rem_euclid(16)`).
   - Clamps each of the 4 taps `(u0,v0)`, `(u1,v0)`, `(u0,v1)`, `(u1,v1)` independently via `CLAMP_1/2` (`REPEAT`, `CLAMP`, `REGION_CLAMP`, `REGION_REPEAT`, shifting region bounds `>> level` for `level > 0`) against level dimensions `(max(1, w >> level), max(1, h >> level))`.
   - For paletted textures (`PSMT8`, `PSMT4`, `PSMT8H`, `PSMT4HL`, `PSMT4HH`), resolves CLUT RGBA (and `TEXA`/`AEM`) for all 4 taps **before** blending RGBA (`FETCHED` `Play! GSH_OpenGL_Shader.cpp:271-297`, `GSH_VulkanDrawDesktop.cpp:606-620`).
   - Blends with combined 4-bit integer weights (`w00 + w10 + w01 + w11 = 256`) and `>> 8` floor (`G-030`).
   - Fast path when `MMAG == 0 && MMIN == 0` bypasses `log2` and remains 100% bit-identical to Step 3a (`20/20` prior Render Gate suites + `10` PCSX2-observed probe suites unchanged).
2. **Mipmapping & Trilinear (`TEX1_1/2` `LCM`, `MXL`, `MMAG`, `MMIN`, `MTBA`, `L`, `K`, and `MIPTBP1/2`, `FETCHED` `ps2tek`/`ps2sdk`/`Play!`)**:
   - `LCM = 1`: `LOD = K` (signed 12-bit `7.4` fixed-point `k_raw / 16.0`).
   - `LCM = 0`: `LOD = (log2(1 / |Q|) * 2^L) + K` (`Q == 0` / non-finite sanitized to `1.0`; `UV` `FST=1` uses `Q = 1.0`, `Sprite` `FST=0` uses `v1.q`, `G-031`).
   - Threshold (**Option B**, adopted from Probe `24` vs PCSX2 `v2.8.2` with `[✓] Mipmapping` enabled; hardware unconfirmed, `G-031`): `LOD <= 0.0` uses `MMAG` on level `0`; `LOD > 0.0` clamps `LOD` to `[0.0, MXL.min(6)]` and dispatches all 6 `MMIN` modes (`0=NEAREST`, `1=LINEAR`, `2=NEAREST_MIPMAP_NEAREST`, `3=NEAREST_MIPMAP_LINEAR`, `4=LINEAR_MIPMAP_NEAREST`, `5=LINEAR_MIPMAP_LINEAR`; `G-031`, `G-032`).
   - Selects `(TBP, TBW)` from `TEX0` (level `0`), `MIPTBP1` (levels `1..=3`), and `MIPTBP2` (levels `4..=6`), with `floor(lod_clamped)` for `*_MIPMAP_NEAREST` (`FETCHED` `Play!`) and 4-bit fractional weight `lf = floor(lod_clamped * 16.0) & 0xF` (`>> 4`) for `*_MIPMAP_LINEAR` (`G-032`).
   - `TEX1.MTBA == 1`: auto-populates `MIPTBP1_1/2` levels 1–3 on `TEX0_1/2` writes using `PixelFormat::storage_bpp()` (`FETCHED` `Play! GSHandler.cpp:766-787`; non-square/write-order caveats in `G-033`).
3. **Edge Antialiasing (`PRIM.AA1`, `PRIM.FIX`)**:
   - Neither `ps2tek` nor `Play!` (`FETCHED`) specifies `AA1` edge coverage or `PRIM.FIX` bit 10. Implements the documented `SEARCH-ONLY` GS manual invariant that `AA1 = 1` on `Line`/`LineStrip` suppresses Z-buffer writes (`Cov < 0x80`) while keeping Z-test active, removes the obsolete Step 3b warning, closes `G-014`'s deferred list, and registers all remaining `AA1`/`FIX` gaps under `G-034` (`GUESS`).

### 18.2 Step 3c Deterministic Gate & ELF Self-Check Suites

- Added 2 deterministic `320x240` `.gsp` fixtures to `tests/gs_render/`, verified in both `crates/ps2-autotest/src/gs_gate.rs` (`GS_RENDER_GATE_SUITES`, `22/22`) and `crates/ps2-autotest/src/gs_elf_gate.rs` (`STEP3C_GS_ELF_SUITES`, `22/22` `EE -> GIF -> GS` bit-identical round-trip):
  1. `21_tex_bilinear_clamp.gsp`: `MMAG=LINEAR` (`LCM=1, K=-1.0`) 4-panel magnification across `PSMCT32` and `PSMT8` CLUT textures with `CLAMP` and `REPEAT` edges (non-monotonic CLUT palette proving RGBA-after-CLUT blending).
  2. `22_tex_mipmap_lod.gsp`: `MIPTBP1` levels `0..=2` (`8x8` Red, `4x4` Green, `2x2` Blue, `MXL=2`) testing `LCM=1` fixed `K` (`0.0, 1.0, 2.0, 4.0` clamped), `LCM=1` trilinear (`K=0.5, 1.25`), `LCM=0` `ST/Q` (`Q=1.0..0.125`) discrete `LINEAR_MIPMAP_NEAREST`, and `LCM=0` `ST/Q` continuous `LINEAR_MIPMAP_LINEAR`.
- **PCSX2 / real hardware status**: Blind pre-registered Step 3c probes `23..24` (`5160f1d`) were compared against PCSX2 `v2.8.2` Software (`Texture Filtering: Bilinear (PS2)`, with Probe `24` recaptured under **`[✓] Mipmapping`**; see §15 & `docs/GS_GUESSES.md` `G-030`..`G-034`): Probe `23` remains `67161/76800` (`pm1=9639, gt1=0` `KNOWN-DIFF`, `G-030` not adopted); Probe `24` reached `73184/76800` (`95.29%`) after adopting `G-031` Option B (`LOD <= 0.0 -> MMAG`), with `3,616` `G-032` diffs kept as `KNOWN-DIFF`; `MTBA` (`G-033`), `AA1` (`G-034`), and real PS2 hardware remain untested.

---

## 19. End-to-End 3D Pipeline (`VU1 XGKICK -> GIF PATH1` & `DMAC D1` `GS -> EE` VRAM Readback) — Phase 2b Step 4

### 19.1 `VU1` `XTOP` / `XITOP` / `XGKICK` -> `GIF PATH1` (`crates/ps2-core/src/vu/`, `gif/`, `bus/`)

- **Lower Type 3 opcodes (`FETCHED`: `local/ps2autotests/tests/vu/assemble/ops.cpp:104-106,748-758`, `Play! Source/ee/MA_VU_Lower.cpp:623-641,765-777`, `ps2tek` `#vifcommands:2534`, `#vu`)**:
  - `0x6BC` `XTOP it`: loads `VIF1.TOP & 0x3FF` into `vi[it]` (`VU1` only; `VU0` ignores).
  - `0x6BD` `XITOP it`: loads `VIFn.ITOP & 0x3FF` into `vi[it]` (`VU0` and `VU1`).
  - `0x6FC` `XGKICK is`: initiates `GIF PATH1` live VU1 Data Memory streaming at QWC `vi[is] & 0x3FF` (`VU1` only).
- **`GIF PATH1` streaming & priority (`FETCHED`: `local/ps2tek/index.html` `#gif:1250`, `#gifio:1293-1338`, `#gifpath3masking:1508`, `#vupipelining:2930-2932`; `Play! Source/ee/Vpu.cpp:230-249`)**:
  - `PATH1` has highest priority (`PATH1 > PATH2 > PATH3`), preempts `PATH3` at QWC boundaries when `GIF_MODE.IMT == 1`, reads live `VU1` Data Memory (`16 KB`, wrapping modulo `1024` QWCs `addr = (addr + 1) & 0x3FF`) at `1 QWC / BUSCLK` (`2` EE cycles), and continues draining cleanly to `EOP == 1` even after `VU1` halts via the `E`-bit.
  - Exposes `GIF_STAT` (`APATH = 1`, `P1Q`, `OPH`), `GIF_CNT[20..=29]` (`PSE`-gated 10-bit VU1 QWC address), and `is_path1_or_path2_busy()` (blocking `VIF1` `FLUSH`/`FLUSHA`/`MSCALF` until `PATH1` completes).
  - Second-`XGKICK` stall: if a second `XGKICK` executes while an earlier `PATH1` transfer is active, it queues 1-deep (`path1_queued_addr`) and sets `VuState.xgkick_stall = true` so the instruction _after_ the second `XGKICK` stalls until the first `PATH1` finishes (`EOP == 1`) and promotes the queued kick.
  - `REGLIST` odd-count `EOP == 1` consumes the current QWC before calling `finish_path_packet` so promoting a queued `PATH1` kick preserves its exact start address.
  - Registered unconfirmed timing/cap details in `docs/GS_GUESSES.md` (`G-035`: zero startup FMAC delay, `P1Q`/`GIF_CNT[20..=29]` exact boundaries, `MAX_PATH1_QWC_PER_KICK = 65_536` safety cap).

### 19.2 `GS -> EE` Local-to-Host VRAM Readback (`DMAC D1` `VIF1` `DIR == 0`, closing `G-002`)

- **Primary-source resolution (`FETCHED`: `local/ps2tek/index.html` `#dmacio:1555`, `Play! Source/ee/Vif1.cpp:70-96` & `GIF.cpp:471`, `ps2sdk ee/libgs/src/dma.c`)**:
  - On real PS2 silicon, `DMAC D2` (`GIF`) is unidirectional (`EE -> GS` only; `CHCR.DIR` is _"Only effective for VIF1 and SIF2"_).
  - Hardware `GS -> EE` Local-to-Host VRAM readback runs on **`DMAC D1` (`VIF1`, `0x1000_9000`, `CHCR.DIR == 0`, `MOD == 0`)** when `VIF1_STAT.FDR == 1` (`0x1000_3C00` bit 23), `GS_BUSDIR == 1` (`0x1200_1040` bit 0), and GS `TransferState` is in `LocalToHost` (`TRXDIR == 1`).
  - Pulls `1 QWC / BUSCLK` (`2` EE cycles) from `ps2_gs::GsState::read_local_to_host_qwc()` into EE RDRAM or 16 KB Scratchpad (`MADR` bit 31 preserved across `+16` increments), clears `CHCR.STR`, and asserts `D_STAT.CIS1` on `QWC == 0`.
  - Writing `VIF1_STAT.FDR` (`0x1000_3C00`) or `GS_BUSDIR` (`0x1200_1040`) schedules `DmacTick` immediately so a `D1 DIR == 0` transfer armed before toggling `FDR`/`BUSDIR` wakes cleanly. `D2 DIR == 0` remains explicitly rejected via `unimplemented_transfer`.

---

## 20. PCRTC Display Scanout & Binary `.gs` / `.gs.zst` Dump Replay — Phase 2b Step 5

### 20.1 Clean-Room PCRTC Frame Readout (`crates/ps2-gs/src/pcrtc.rs`)

- **Primary sources (`FETCHED` / `SEARCH-ONLY`)**: `local/ps2tek/index.html` (`#iomaps`/`#gsregisterlist`), `ps2sdk` (`AFL-2.0`, `common/include/gs_privileged.h`, `ee/libgs/include/libgs.h`), `Play!` (`BSD-2`, commit `1f272327`, `Source/gs/GSHandler.cpp:1341-1481`, `Source/gs/GSH_Vulkan/GSH_VulkanPresent.cpp:171-215`), and Sony GS User's Manual / `paraLLEl-GS` merge formula summaries (`SEARCH-ONLY`).
- Resolves per-circuit rectangles `x = DX / (MAGH + 1)`, `y = DY / (MAGV + 1)`, `width = (DW + 1) / (MAGH + 1)`, `height = (DH + 1) / (MAGV + 1)` clamped to `MAX_PCRTC_WIDTH/HEIGHT = 2048`, halving `y`/`height` with `ly * 2 + field` VRAM row stride when `SMODE2.INT && SMODE2.FFMD`.
- Samples `DISPFB1`/`DISPFB2` from 4 MB swizzled eDRAM (`PSMCT32`, `PSMCT24`, `PSMCT16`/`16S`) honoring `(DBX, DBY)` offsets, and merges active circuits via `PMODE` (`EN1`, `EN2`, `MMOD`, `SLBG`, `ALP`) and `BGCOLOR` using `w = min(alpha, 0x80)` (`(RC1 * w + Secondary * (128 - w)) >> 7`, matching `04..06` `320x240` fixtures bit-for-bit at `MMOD=1, SLBG=1, ALP=0xFF, BGCOLOR=0`; unconfirmed partial-alpha/16-bit/interlace edge cases registered under `G-036`).
- Zero `unsafe` code (`#![forbid(unsafe_code)]`) and zero new dependencies in `crates/ps2-gs`.

### 20.2 Binary `.gs` / `.gs.zst` Dump Replay (`crates/ps2-gs-runner/src/gs_dump.rs`)

- Implements the clean-room `docs/PS2_BLUEPRINT.md` §7 binary dump format (`BLUEPRINT_GS_STATE_VERSION_V1 = 1`: `u32 crc`, `u32 state_size = 4_195_332`, `u32 state_version`, `[u64; 128]` raw internal registers, `4 MiB` swizzled eDRAM, `8 KB` privileged register snapshot, and opcodes `0x00` Transfer [`PATH1`/`PATH2`/`PATH3`], `0x01` VSync [`Even`/`Odd`], `0x02` ReadFIFO2 [`TRXDIR=1` drain], and `0x03` Registers [`8 KB` snapshot]).
- Auto-detects RFC 8878 Zstandard frames (`0x28 0xB5 0x2F 0xFD`) using `zstd = "0.13"` scoped strictly to `crates/ps2-gs-runner/Cargo.toml` (never `ps2-gs` or `ps2-core`), enforcing `MAX_GS_DUMP_BYTES = 256 MiB` and `MAX_GS_DUMP_OPCODES = 10_000_000`.
- Rejects external PCSX2 `0xFFFF_FFFF` extended headers and unknown `state_version` / `state_size` fail-fast (`G-037`) rather than guessing unverified PCSX2 `FreezeData` internals.
- Verified with synthetic clean-room `.gsp -> .gs` and `.gsp -> .gs.zst` encode/replay round-trips matching direct `.gsp` renders bit-for-bit across `04`, `05`, `06`, `10`, and `20`, plus multi-frame `--frame-range`, `ReadFIFO2`, and mid-stream `Registers` page flips.

---

## 21. `ps2-cdvd` Controller, Multi-BIOS `ROMVER`/NVM, & Disc Media — Phase 3a Step 1

### 21.1 Primary Sources (`FETCHED`) & Cross-Source Conflicts Resolved

- **Primary sources**: `local/ps2tek/index.html` (`#cdvd`, `#biosfilestructure`, L3140–3434, L4585–4655), `ps2sdk` (`AFL-2.0`, commit `b04e8973`: `common/include/dev5_mmio_hwport.h`, `common/include/iop_regs.h`, `common/include/libcdvd-common.h`, `iop/cdvd/cdvdman/src/cdvdman.c`, `ee/kernel/include/osd_config.h`, `ee/kernel/src/osd_config.c`, `ee/kernel/src/rom0_info.c`, `ee/rpc/cdvd/src/scmd.c`, `iop/fs/romdrv/src/romdrv.c`, `iop/fs/adddrv/src/adddrv.c`, `iop/fs/addrom2/src/addrom2.c`, `iop/fs/eromdrv/src/eromdrv.c`), and `Play!` (`BSD-2-Clause`, commit `1f272327`: `Source/OpticalMedia.cpp`, `Source/DiskUtils.cpp`, `Source/ISO9660/ISO9660.cpp`, `Source/iop/Iop_Cdvdman.cpp`).
- **Resolved primary-source conflicts**:
  1. **S-command result port**: `ps2tek` L3348 writes `1F402017h` (typo), whereas `ps2tek` L3251, `ps2sdk` `dev5_mmio_hwport.h` (`m_dev5_reg_018`), and `cdvdman.c` L5266 confirm **`0x1F40_2018`**.
  2. **`0x40 OpenConfig` / `0x41 ReadConfig` / `0x42 WriteConfig`**: `ps2tek` L3420–3426 omits parameters and checksums, whereas `ps2sdk` `cdvdman.c` L8484–8605 proves `0x40` takes 3 parameter bytes `[mode, block_id, num_blocks]` (`<= 0x44`) and returns 1 status byte; `0x41` returns **16 bytes = 15 payload bytes + 1 byte 8-bit wrapping sum checksum** (`CDVDMAN` rejects checksum mismatches with `RC_fail status: 0x01`); `0x42` takes 16 bytes (`15` payload + `1` checksum) and returns 1 status byte; `0x43 CloseConfig` takes 0 params and returns 1 status byte.
  3. **`0x09 WriteRTC` length**: `ps2tek` L3394 documents 8 parameter bytes (`[ignored, sec..year]`), whereas `ps2sdk` `cdvdman.c` L7971 passes 7 parameter bytes (`&clock->second`) and reads 1 status byte; `ps2-cdvd` accepts both 7-byte and 8-byte payloads.
  4. **`0x1F40_2005` bit 6 polarity**: `ps2sdk` `iop_regs.h` L25 comment mislabels bit 6 as "result FIFO empty", whereas `ps2tek` L3175 and `ps2sdk` `cdvdman.c` L2260 (`(reg_005 & 0xC0) == 0x40`) prove bit 6 = `1` (Drive Ready) and bit 7 = `0` (Not Busy).
  5. **`0x1F40_2017` bit 5**: `ps2tek` L3242 marks bits `0..=5` unknown, whereas `ps2sdk` `cdvdman.c` L5273 polls `while (!(reg_017 & 0x20))` on S-cmd recovery; bit 5 is held `1` when ready.
- **Extended ROM window (`0x1E00_0000..=0x1E7F_FFFF`)**: `rom1:` at `0x1E00_0000` (`adddrv.c`), `rom2:` at `0x1E40_0000` (`addrom2.c`), `erom:` at `0x1E04_0000` (256 KiB `rom1`) or `0x1E08_0000` (512 KiB `rom1` / DVD Player 3.11 per `eromdrv.c` L138); unpopulated bytes return `0xFF` open-bus flash so `ADDDRV` prints `"ROM directory not found"` and continues booting cleanly when optional ROM companions are absent.

### 21.2 Unconfirmed Hardware Assumptions (`H-CDVD-01..05`)

- **`H-CDVD-01` (`GUESS`)**: Synthesized 4-byte `MechaconVersion` (`0x03:0x00`) values when companion `.mec` is absent (`ProtoKernel`: `[region, 0x01, 0x01, 0x00]`, `FatDsp`: `[region, 0x03, 0x06, 0x00]`, `SlimDragon`: `[region, 0x06, 0x00, 0x00]`).
- **`H-CDVD-02` (`SEARCH-ONLY` / `GUESS`)**: Internal 1024-byte NVM EEPROM byte-offset layout (`config0`/`config1`/`config2`, `console_id`, `ilink_id`, `model_name`, `region_params`) across DSP vs Dragon Mechacon generations when companion `.nvm` is absent.
- **`H-CDVD-03` (`GUESS`)**: Response payload/status details for `0x36 ReadRegionParams`, `0x1A BootCertify`, and `0x03:0xFD RenewalDate` on Slim/Dragon BIOSes.
- **`H-CDVD-04` (`SEARCH-ONLY` / `GUESS`)**: Exact `erom:` base offset selection (`0x1E04_0000` vs `0x1E08_0000`) when `.erom` is loaded without `.rom1`.
- **`H-CDVD-05` (`GUESS`)**: Simplified deterministic N-command completion latencies (`4,096` / `16,384` EE cycles) in Step 1; full spindle spin-up and seek-delta curves (`ps2tek` L3320–3339) deferred to Phase 3a Step 2.

### 21.3 Phase 3a Step 1 Multi-BIOS LLE Verification Milestones

- `0100JC20000117` (`ProtoKernel`, NTSC-J): passes `EECONF` (`0x1F40_2005`) identically with companion files and `--no-companions` synthesis, reaching `14,286,824` EE / `1,785,853` IOP cycles (`6.5x` past previous `2,180,464` EE cycle stop) and stopping at `IOP PC = 0x0000_819C` writing `0x1F80_14A4` (IOP Timer 5 Mode, `width=2`).
- `0160AC20020207` (`FatDsp`, NTSC-U), `0200EC20040614` (`SlimDragon`, PAL), and `0200AC20040614` (`SlimDragon`, NTSC-U): parse `ROMVER` and case-insensitive companions cleanly (`.MEC`/`.NVM`/`.ROM1`/`.ROM2`/`.EROM` and `--no-companions` fallback) and stop at `EE PC = 0x9FC4_2B2C` reading `0x1F80_3204` (`width=1`, `70,064`–`70,068` EE cycles).

---

## 22. IOP Timers `T0..T5`, `BOARDINF`, Bidirectional `SIF0`/`SIF1` DMA, `SIO2`, & `MCH_F410` — Phase 3a Step 2

### 22.1 Primary Sources (`FETCHED`) & Resolved Primary-Source Conflicts

- **Primary sources (`FETCHED`)**: `local/ps2tek/index.html` (`#ioptimers` L4121–4179, `#iopdma` L3965–4118, `#sif` L4209–4290, `#sio2` L3475–3906, `#eerdram` L697–754), `ps2sdk` (`AFL-2.0`, commit `b04e8973`: `iop/system/boardinf/src/boardinf.c`, `iop/system/eeconf/src/eeconf.c`, `iop/system/timrman/src/timrman.c`, `iop/system/sifman/src/sifman.c`, `iop/sio/sio2man/src/sio2man.c`, `common/include/sif_mmio_hwport.h`, `common/include/iop_mmio_hwport.h`, `common/include/dev9regs.h`), and `Play!` (`BSD-2-Clause`, commit `1f272327`: `Source/iop/Iop_RootCounters.cpp`, `Source/iop/Iop_Sio2.cpp`, `Source/ee/SIF.cpp`).
- **Resolved primary-source conflicts & invariants**:
  1. **IOP `SIF1` (`Ch 10`) Destination Chain `CHCR` encoding (`ps2sdk` `sifman.c` L179 vs `ps2tek` L4008–4015)**: `ps2tek` states `MOD == 1` + `bit 8 == 1` hangs in Slice mode and lists `MOD == 3` for Chain mode, whereas `ps2sdk` `sifman.c` L179 (`sceSifSetDChain`) writes **`CHCR = 0x4100_0300`** (`MOD = 1`, `bit 8 = 1`, `DIR = 0`, `STR = 1`, `BCR = 0x0000_0020`) for IOP `SIF1` Destination Chain, and L418 (`sceSifDma1Transfer`) writes `0x0100_0200` (`MOD = 1`, `bit 8 = 0`) for Slice mode (`SIF0` Source Chain uses `0x0100_0701`, `MOD = 3`, `bit 8 = 1`). `IopDmacControl` decodes `Ch 10` Destination Chain on `mode == 3 || (mode == 1 && (val & 0x100) != 0)`.
  2. **IOP `DICR`/`DICR2` flag gating & independent `TQE` tag IRQ (`ps2tek` L4091–4105)**: Channel completion flags in `DICR[24..30]` / `DICR2[24..29]` are only raised if the channel's mask bit (`DICR[16..22]` / `DICR2[16..21]`) is `1`; however, chain tag `IRQ` (tag word 0 bit 30) raises the channel flag when `DICR2[ch]` (`TQE`, bits `4/9/10`) is `1` **independently** of the transfer completion mask (`ps2tek` L4100).
  3. **IOP Timer `MODE` 16-bit writes (`ps2sdk` `timrman.c` L342, L483)**: `timrman` uses 16-bit `sh`/`lh` for `MODE` (`+0x4`) on all 6 timers (`T0..T5`); `Bus::iop_write_timer16`/`iop_read_timer16` dispatch directly without RMW reading `MODE` so IRQ flags `11..=12` are never spuriously cleared, and `read_count` remains pure `&self` (never mutating time).
  4. **`SIO2` DMA Ch 11 / Ch 12 arming order (`ps2sdk` `sio2man.c` L252–264)**: `sio2man` arms both `Ch 11` (`SIO2in`) and `Ch 12` (`SIO2out`) **before** writing `SIO2_CTRL |= 1`. `Ch 11` drains IOP RAM into `Sio2Controller` TX FIFO immediately, while `Ch 12` stays armed (`CHCR.24 == 1`) until `SIO2_CTRL.0` executes `execute_batch()`, then drains RX FIFO into IOP RAM and raises `DICR2` bit 29 (`IopIrqFlags::DMA`) alongside `IopIrqFlags::SIO2` (`IRQ 17`).
  5. **EE `0x1000_F410` RDRAM busy bit (`scph10000.bin` `Initialize memory` at `0x9FC4_1780..0x9FC4_17C4`)**: `scph10000` writes bit 31 (`0x8000_0000`) to `0x1000_F410` and loops via `bltz` waiting for bit 31 to clear (identical to `MCH_RICM` `0x1000_F430`); `RdramMch` now auto-clears bit 31 on write to `0x1000_F410` (`H-RDRAM-01`), and EE accesses to already-implemented `SSBUS2` (`0x1F80_1400..=0x1F80_1423`) forward to `Bus::iop_ssbusc.ssbus_ext`.

### 22.2 Unconfirmed Hardware Assumptions (`H-BOARDINF-01`, `H-IOP-TMR-01..02`, `H-SIF-01`, `H-SIO2-01`, `H-RDRAM-01`)

- **`H-BOARDINF-01` (`GUESS`, Decision #1 Option A)**: Shared EE/IOP `0x1F80_3204` (`BOARDINF`) returns constant `0x60` across all retail BIOSes in Step 2 (satisfying `boardinf.c`'s `294 MHz` clock table, skipping the legacy `0x10/0x20/0x30` GS probe at `0x9FC4_2B2C`, and taking `eeconf_dve_magic`'s `0x1F80_3218 = 0` path). Revisit per-model Fat vs Slim board IDs when `DEV9` is added in Step 3.
- **`H-IOP-TMR-01` (`GUESS`)**: IOP Timer 0 external `13.5 MHz` pixel-clock divider approximated as `22` EE cycles/tick (`294.912 / 13.5 ≈ 21.845`).
- **`H-IOP-TMR-02` (`SEARCH-ONLY` / `GUESS`)**: PAL `50.00 Hz` scheduler intervals (`PAL_HBLANK_EE_CYCLES = 18_874`, `256` active lines, `56.5` VBlank lines) selected automatically from parsed `ROMVER` `VideoMode::Pal`.
- **`H-SIF-01` (`SEARCH-ONLY` / `GUESS`)**: `SIF_CTRL` (`0x1000_F240` / `0x1D00_0040`) baseline `0xF000_0102` (EE) / `0xF000_0002` (IOP) with EE `0x100`-gated set/clear and IOP XOR toggling on handshake bits `0x20`/`0x40`/`0x80` (`ps2sdk` `sifman.c` L175, 216, 289).
- **`H-SIO2-01` (`GUESS`, Decision #2 Option A)**: Both Memory Card slots default to empty (`RECV1 = 0x1D100`, reply `0xFF`) while `Sio2MemCardSlot::new_blank_8mb()` probe responder (`0x11`/`0x26`/`0x27`/`0x28`/`0x81`/`0xBF`) is unit-tested and ready for Step 3 backing storage; `SIO2` Port 0 defaults to a connected DualShock 2 in neutral idle (`0x40..=0x4F`), Port 1 disconnected.
- **`H-RDRAM-01` (`GUESS`)**: `0x1000_F410` auto-clears bit 31 (`data & !0x8000_0000`) immediately on write (matching `MCH_RICM` `0x1000_F430` in `ps2tek` L746 and unblocking `scph10000` `Initialize memory` at `0x9FC4_17B0`).

### 22.3 Phase 3a Step 2 Multi-BIOS LLE Verification Milestones

- **`0100JC20000117` (`ProtoKernel`, NTSC-J, both with companions and `--no-companions`)**:
  - IOP clears `TIMRMAN` (`0x1F80_14A4`, formerly stuck at `14,286,824` EE / `1,785,853` IOP cycles) and boots cleanly through `SIFMAN`/`SIFCMD`/`CDVDMAN`/`SIO2MAN` into its `SIF_MSFLG` wait loop (`IOP PC = 0x0001_5D8C`, zero IOP register errors).
  - EE clears `Initialize memory` (`0x1000_F410`), initializes 32 MB RDRAM & all 39 COP0 TLB entries, prints 204 bytes of retail EE kernel console output (`# Initialize memory`, `# Total accessable memory size: 32 MB`, `# TLB spad=0 kernel=1:12 default=13:30 extended=31:38`, `# Initialize Start.`, `# Initialize GS ...`), and stops strictly fail-fast at **`EE PC = 0x8000_AA90`** (`ee_cycles = 15,320,008`, `iop_cycles = 1,915,000`) writing `0x0003` to `0x1A00_0008` (`EXP1` / early GS video encoder control, Step 3 target).
- **`0160AC20020207` (`FatDsp`, NTSC-U), `0200EC20040614` (`SlimDragon`, PAL), & `0200AC20040614` (`SlimDragon`, NTSC-U)**:
  - All three clear `EE PC = 0x9FC4_2B2C` (`0x1F80_3204` `BOARDINF`) cleanly and advance to **`EE PC = 0x9FC4_30D4`** (`70,141`–`70,145` EE cycles, `8,767`–`8,768` IOP cycles), stopping strictly fail-fast on `0x1F80_1472` (`DEV9_R_1472`, Step 3 target).

---

## 23. `DEV9`, Launch-Model `EarlyDveI2c`, `IPU` Init, & `ps2-spu2` — Phase 3a Step 3

### 23.1 Primary Sources (`FETCHED`) & Resolved Primary-Source Conflicts

- **Primary sources (`FETCHED`)**:
  - `local/ps2tek/index.html` (`#iomaps` L251–310, `#ipu` L2935–3140, `#spu2`/`#spu2autodma` L3434–3476, `#iopint` L3931).
  - `ps2sdk` (`AFL-2.0`, commit `b04e8973`): `common/include/dev9regs.h`, `iop/dev9/dev9/src/ps2dev9.c`, `iop/system/ssbusc/include/ssbusc.h`, `iop/system/ssbusc/src/ssbusc.c`, `common/include/ee_regs.h`, `common/include/spu2_mmio_hwport.h`, `common/include/libsd-common.h`, `iop/sound/libsd/include/spu2regs.h`, `iop/sound/libsd/src/{freesd,block,voice}.c`.
  - `Play!` (`BSD-2-Clause`, commit `1f272327`): `Source/ee/IPU.cpp` (L1–311), `Source/iop/Iop_Spu2.{h,cpp}`, `Source/iop/Iop_Spu2_Core.{h,cpp}`, `Source/iop/Iop_SpuBase.{h,cpp}`.
  - `nocash psx-spx` (`https://problemkaputt.de/psx-spx.htm`): exact 512-entry 16-bit hardware Gaussian interpolation table (`-0x001..0x59B3`), `(pitch_counter >> 4) & 0xFF` 4-tap formula, and ADPCM filter/shift rules.
- **Resolved primary-source conflicts & hardware invariants**:
  1. **SPU2 `KON` / `KOFF` Offsets (`ps2tek` vs `ps2sdk` & `Play!`)**: `local/ps2tek/index.html` L291–292 lists `0x190`/`0x194` for `KON`/`KOFF`, colliding with `VMIXR`/`VMIXER`. Both `ps2sdk` (`spu2_mmio_hwport.h`, `spu2regs.h`, `freesd.c`) and `Play!` (`Iop_Spu2_Core.h`) unanimously prove `0x190 = VMIXR`, `0x194 = VMIXER`, `0x198 = MMIX`, `0x19A = CORE_ATTR`, `0x19C = IRQA`, **`0x1A0 = KON`**, **`0x1A4 = KOFF`**.
  2. **SPU2 `STATX` (`0x344`) & `CORE_ATTR` (`0x19A`) Handshake (`freesd.c` L156–160, L275; `voice.c` L99)**: `ResetAll` polls `STATX & 0x7FF == 0`, `VoiceTrans_Write_IOMode` polls `STATX & 0x400 == 0`, and `TransInterrupt` polls `(STATX & 0x80) != 0` before clearing `CORE_ATTR[5:4]`. `STATX.7` (`DMA_READY`) is `0` on reset, sets to `1` on Voice DMA completion, and clears when `CORE_ATTR[5:4]` transitions to `0`.
  3. **SPU2 Pitch Interpolation (`psx-spx` vs `Play!`)**: Implemented the exact 512-entry 4-tap hardware Gaussian filter from `nocash psx-spx` (`FETCHED`, verified `0x7F7F..=0x7F81` tap sum across all 256 indices) instead of linear/nearest resampling.
  4. **SPU2 Pure Read Invariant**: `Spu2::read16`/`read32` are strictly pure `&self` and never advance time or mutate state; `Bus::sync_spu2()` executes solely on `HardwareEventKind::Spu2Batch` (`16` samples = `98,304` EE cycles), SPU2 MMIO writes, and IOP DMA Ch 4/7 starts.
  5. **`IPU_CTRL` Writable Mask (`ps2tek` L2985–2991 vs `Play!` L197)**: Followed `ps2tek` (`0x00F3_0000` writable config bits `IDP`/`AS`/`IVF`/`QST`/`MP1` + write-only `RST` bit 30 raising `IntcFlags::IPU` when busy; `PCT[26:24]` read-only).
  6. **Launch-Model `0x1A00_0000..=0x1A00_001F` (`EarlyDveI2c`, read-only inspection of `scph10000.bin` `KERNEL`)**: `0x1F80_141C` (`SSBUSC_DEV_DEV9M` delay) brackets `0x1A00_0008 = 0x0003` (write-only during `# Initialize GS ...`) and `dve_read_reg`/`dve_write_reg` (`0x00` start/len `0x81`/`0x82`, `0x02` I2C slave `0x42`/`0x43`, `0x06` W1C status polled until non-zero, `0x10`/`0x12` data bytes).

### 23.2 Unconfirmed Hardware Assumptions (`H-DVE-01`, `H-DEV9-01`, `H-IPU-01`, `H-SPU2-01..03`)

- **`H-DVE-01` (`GUESS`, Option A)**: Launch-model `0x1A00_0000..=0x1A00_001F` (`EarlyDveI2c`) models instantaneous I2C completion (`status |= 1`) backed by a 256-byte DVE register file; `0x1A00_0020..` remains strictly fail-fast.
- **`H-DEV9-01` (`SEARCH-ONLY` / `GUESS`)**: `DEV9_R_REV` (`0x1F80_146E`) returns `0x0022` (CXD9566 PCMCIA) on `ProtoKernel` and `0x0032` (CXD9611 ExpBay) on `FatDsp`/`SlimDragon`, with `DEV9_R_1462` forcing bits `0..=1 = 1` (no device attached) and `SPD`/`AIF`/DMA Ch 8 remaining fail-fast.
- **`H-IPU-01` (`GUESS`)**: `IPU` implements control/reset/threshold state (`IPU_CTRL.RST`, `BCLR`, `SETTH`, `IPU_BP`, `IPU_TOP`); MPEG-2 decode commands (`BDEC`/`IDEC`/`VDEC`/`FDEC`/`SETIQ`/`SETVQ`/`CSC`/`PACK`) and EE DMA Ch 3/4 remain fail-fast until Step 4.
- **`H-SPU2-01` (`SEARCH-ONLY` / `GUESS`)**: ADSR log-step table (`Play!` `BSD-2` `+32` offset) and 24 kHz floating-point reverb DSP (`Play!` `Iop_SpuBase.cpp::UpdateReverb`, `Option A`) approximate exact PS2 fixed-point hardware reverb FIR downsampling/upsampling stages.
- **`H-SPU2-02` (`GUESS`)**: Voice DMA transfers (`Ch 4` / `Ch 7`) copy payloads immediately on start (marking `STATX.7` and raising `DICR`/`DICR2`), whereas `ADMA` write streams pace `1024`-byte blocks into `MEMIN` double buffers at exact 48 kHz (`256` samples/block) playback rate; `ADMA` read mode currently transfers immediately like Voice DMA.
- **`H-SPU2-03` (`GUESS`)**: `HardwareEventKind::Spu2Batch` runs every `16` samples (`98,304` EE cycles = `12,288` IOP cycles), trading sub-16-sample async `IRQA` latency against scheduler overhead when IOP is not actively writing `0x1F90_xxxx`.

### 23.3 Phase 3a Step 3 Multi-BIOS LLE Verification Milestones

All four local BIOS families execute identically with companion files and with `--no-companions` clean-room synthesis, passing IOP initialization with zero IOP register errors and converging on EE `0x1000_F510` (`sw $zero`, VU0 watchdog / `EE_F510`) right inside `# Initialize VU0 ...` after `44` GS internal writes (`PCRTC` inactive prior to `OSDSYS`):

- **`0100JC20000117` (`ProtoKernel`, NTSC-J)**: clears `0x1A00_0008`, reaches `15,444,030` EE / `1,930,503` IOP cycles (`EE PC = 0x8000_B770`, 365 B stdout).
- **`0160AC20020207` (`FatDsp`, NTSC-U)**: clears `0x1F80_1472` (`229x` jump from `70,141`), reaches `16,090,223` EE / `2,011,277` IOP cycles (`EE PC = 0x8000_E298`, 386 B stdout).
- **`0200EC20040614` (`SlimDragon`, PAL)**: clears `0x1F80_1472` (`228x` jump), reaches `16,030,233` EE / `2,003,779` IOP cycles (`EE PC = 0x8000_E4B8`, 386 B stdout).
- **`0200AC20040614` (`SlimDragon`, NTSC-U)**: clears `0x1F80_1472` (`227x` jump), reaches `15,927,102` EE / `1,990,887` IOP cycles (`EE PC = 0x8000_E4B8`, 386 B stdout).

---

## 24. `EE_F510`, `IPU` Init Tables, IOP `CDVD` DMA Ch 3, & 4-BIOS `OSDSYS` + `PCRTC` Bring-Up — Phase 3a Step 4

### 24.1 Primary Sources (`FETCHED`) & Resolved Primary-Source Conflicts

- **Primary sources (`FETCHED`)**:
  - `local/ps2tek/index.html` (`#iomaps` L176–260, `#dmac` L1528–1635, `#ipu` L2935–3080, `#eeintc` L3122, `#cdvd` L3155–3430, `#iopdma` L3965–4118, `#sif` L4209–4290).
  - `ps2sdk` (`AFL-2.0`, commit `b04e8973`): `common/include/iop_mmio_hwport.h` (`exp2_r2`), `iop/system/intrman/src/intrman.c`, `iop/system/dmacman/src/dmacman.c`, `iop/system/sifcmd/src/sifcmd.c`, `iop/cdvd/cdvdman/src/cdvdman.c` (L7755–7875, N-cmd DMA pre-arming & Mechacon v5+ S-cmds), `iop/cdvd/cdvdfsv/src/cdvdfsv.c` (L726–747), `iop/sound/libsd/src/freesd.c` (`InitSpu2` L114–119), and `ee/libgs/include/libgs.h` (`GS_SET_SMODE2`).
  - `Play!` (`BSD-2-Clause`, commit `1f272327` / `master`): `Source/ee/IPU.cpp` (`CSETIQCommand`, `CSETVQCommand`), `Source/iop/Iop_Spu2.{h,cpp}`, `Source/gs/GSHandler.cpp` (L1341–1481).
- **Resolved primary-source conflicts & hardware invariants**:
  1. **`IPU` `SETVQ` Command Opcode (`0x06`, `ps2tek` L3068 typo vs `Play!` `IPU.cpp`)**: `local/ps2tek/index.html` L3068 prints `SETIQ` twice (`05h` and `06h`), omitting `SETVQ`. Retail EE `KERNEL` `# Initialize IPU ...` writes `IPU_CMD = 0x5000_0000` (`SETIQ` intra, 4 QWCs to `0x1000_7010`), `0x5800_0000` (`SETIQ` non-intra, 4 QWCs), and `0x6000_0000` (`2` QWCs = `32` bytes = `16 × u16` RGB5551 `VQCLUT`), matching `Play!` `Source/ee/IPU.cpp` `CSETVQCommand` (`0x06`).
  2. **IOP `DMACINTEN` (`0x1F80_157C`) Power-On Reset Value (`1`)**: Neither `RESET`, `INTRMAN` (`intrman.c`), nor `DMACMAN` (`dmacman.c` `_start`) writes `0x1F80_157C` during retail LLE boot; hardware resets `0x1F80_157C` to `1` (`bit 0 = 1` master channel IRQ enable, `bit 1 = 0` `IRQ 3` unmasked). Initializing `dmacinten = 0` suppressed `DICR.31` / `IRQ 3` across all IOP DMA channels on real BIOS boot.
  3. **128-Bit (`4`-Word) Quadword Tag Framing on `SIF1` (`EE Ch 6 -> IOP Ch 10`) & `SIF0` (`IOP Ch 9 -> EE Ch 5`)**: Retail EE `KERNEL` `SifSetDma` (`scph10000.bin` `0x0B9570..0x0B97C4`) starts `SIF1` Source-Chain DMA with `CHCR = 0x0184` (`MOD = 1`, `TTE = 0`) and places the 2-word IOP Destination-Chain tag `[iop_dest | flags, iop_words, _, _]` in its own **16-byte (`4`-word) quadword** ahead of the payload quadwords. Consuming only 2 words in IOP `Ch 10` `ReadTag` left the upper 2 words (`0, 0`) to overwrite `pkt->psize = 0` in `sci->m_pckt_buffer`, causing `_sceSifCmdIntrHdlr` (`ps2sdk` `sifcmd.c` L325) to drop every EE->IOP `SIFCMD` packet. Both `SIF1` and `SIF0` `ReadTag` phases now consume/emit full 4-word (`128`-bit) quadwords.
  4. **EE `D_ENABLEW` (`0x1000_F590`) Mid-Transfer Resume**: Retail EE `KERNEL` suspends DMAC transfers via `D_ENABLER`/`D_ENABLEW` bit 16 (`0x0001_0000`) inside critical sections and resumes by writing `0`. `EeDmac::resume_suspended_channels` now re-arms active channels without clobbering in-flight `fifo_dma` tag/payload phase state.
  5. **IOP `CDVD` DMA Ch 3 (`0x1F80_10B0..=0x1F80_10BC`) Pre-Arming, Multi-Chunk `sector_read_offset`, CD vs DVD `GetToc`, & `NoDisc` Safety (`ps2sdk` `cdvdman.c`)**: `cdvdman` arms IOP DMA Ch 3 (`CHCR = 0x0100_0200` Slice or `0x0100_0000` Normal) **before** writing `N_CMD`. `Bus::try_run_cdvd_dma` holds Ch 3 armed while `ncmd_busy` or unstaged, streams staged words advancing `CdvdController::sector_read_offset` across multi-chunk transfers, distinguishes CD (`1024` B) vs DVD (`2064` B) `GetToc` payloads, raises `DICR` bit 27 -> `IopIrqFlags::DMA` (`IRQ 3`), and disarms `CHCR.24` cleanly (`abort_cdvd_dma_if_armed`) on `NoDisc` (`0x12`), `BREAK` (`0x1F40_2016`), or disc eject so Ch 3 never wedges.
  6. **Shared SSBUS `CDVD` (`0x1F40_2000..=0x1F40_203F`) on EE & Second 2 KB `SSBUS` `SPU2` Window (`0x1F90_0800..=0x1F90_0FFF`) on IOP**: `EELOAD` (`0x0008_258C` on `39001`/`70004`/`70012`) reads `0xBF40_2005` (`CDVDreg_N_STATUS` bit 4 `Test mode`, `ps2tek` L3159) directly from the EE over SSBUS; launch `scph10000.bin` `LIBSD` (`0x0004_57BC`) writes `0x1F90_0B60`/`0x1F90_0B62` inside the second 2 KB SSBUS SPU2 window mapped by `InitSpu2()` (`freesd.c` L114–119; `0x1F90_1000+` remains fail-fast).
  7. **Mechacon v5+ `S-cmd 0x21`/`0x22` (`WakeUpTime`) & `0x24` (`RcBypassCtl`) (`ps2sdk` `cdvdman.c` L7755–7873, `cdvdfsv.c` L726–747)**: Slim `OSD2 v2` (`SCPH-70004`, `SCPH-70012`, Mechacon major `0x06 >= 5.00`) issues `CDVDFSV` RPCs `0x29` (`sceCdReadWakeUpTime` -> `S-cmd 0x22`, `10` result bytes) and `0x30` (`sceCdRcBypassCtl` -> `S-cmd 0x24`, `1` result byte) before enabling `PCRTC`.
  8. **`PCRTC` `SMODE2.FFMD` Frame vs Field Row Stride (`ps2sdk` `GS_SET_SMODE2`, `Play!` `GSHandler.cpp:1341-1481`, `G-036`)**: When `SMODE2.INT == 1`, each CRT field scans `(DH + 1) / (MAGV + 1) / 2` lines (`224` NTSC / `256` PAL). In `FIELD` mode (`FFMD == 0`), `pcrtc::readout_frame` steps every other VRAM line (`ly * 2 + field`); in `FRAME` mode (`FFMD == 1`, used by `OSDSYS`), it reads sequential lines (`ly`) from the half-height double buffer without stepping into the adjacent buffer.

### 24.2 Unconfirmed Hardware Assumptions (`H-EE-F510-01`, `H-EXP2-01`)

- **`H-EE-F510-01` (`GUESS`)**: `0x1000_F510` (`EeDmac::d_f510`, cleared via `sw $zero` during `# Initialize VU0 ...` alongside EE `INTC` bit 14 `VU0WD`, `ps2tek` L3122) is modeled as a 32-bit R/W latch resetting to `0` without firing unsolicited VU0 watchdog interrupts; `0x1000_F530..=0x1000_F57F` and `0x1000_F5A0+` remain fail-fast.
- **`H-EXP2-01` (`GUESS`)**: `0x1F80_3800` (`exp2_r2` in `ps2sdk` `iop_mmio_hwport.h`, read via `lhu` by all 4 retail EE kernels right after `# Initialize Done.` to format `CPUID=%x, BoardID=%x, ROMGEN=...`) returns read-only `0` (`BoardID = 0`, retail consumer unit); writes to `0x1F80_3800` and all accesses to `0x1F80_3802..=0x1F80_38FF` (DTL-T10000 TOOL `KPRINTF` UART) remain fail-fast.

### 24.3 Phase 3a Step 4 Multi-BIOS `OSDSYS` + `PCRTC` Verification Milestones

All four local BIOS families complete `# Initialize Done.`, print the `EE DECI2 Manager` banner, exchange bidirectional `SIFCMD`/`SIFRPC` traffic across `EELOAD` <-> `IOP`, load `rom0:OSDSYS`, activate `PCRTC` (`EN2 = true`), and render the 3D PS2 boot intro (`VU1 + GIF + GS` nebula, translucent towers, glowing light-trail orbs, and `"Sony Computer Entertainment"` overlay), both with companion files (`45` VBlanks -> `local/bios_frame_*.png`) and with `--no-companions` (`30` VBlanks):

- **`0100JC20000117` (`ProtoKernel`, NTSC-J, `scph10000.bin`)**: `383,279,850` EE / `47,909,981` IOP cycles (`45` VBlanks, `652` B stdout incl. `# Loader 'rom0:OSDSYS':pc=00200008`, `640x224`, `non_black_px = 56,052`, `1,036,426` GS writes); `--no-companions` (`30` VBlanks): `309,491,100` EE / `38,686,387` IOP cycles (`640x224`, `non_black_px = 55,199`).
- **`0160AC20020207` (`FatDsp`, NTSC-U, `SCPH-39001`)**: `432,472,350` EE / `54,059,043` IOP cycles (`45` VBlanks, `1,333` B stdout incl. 2× `# Restart Without Memory Clear Done.`, `640x224`, `non_black_px = 55,531`, `1,060,123` GS writes); `--no-companions` (`30` VBlanks): `358,683,600` EE / `44,835,449` IOP cycles (`640x224`, `non_black_px = 54,993`).
- **`0200EC20040614` (`SlimDragon`, PAL, `SCPH-70004`)**: `476,681,744` EE / `59,585,217` IOP cycles (`45` VBlanks with `ROM1`/`ROM2`/`EROM`, `1,333` B stdout, `640x256` PAL, `non_black_px = 64,420`, `1,060,157` GS writes); `--no-companions` (`30` VBlanks): `388,209,869` EE / `48,526,233` IOP cycles (`640x256`, `non_black_px = 63,402`).
- **`0200AC20040614` (`SlimDragon`, NTSC-U, `SCPH-70012`)**: `437,391,600` EE / `54,673,949` IOP cycles (`45` VBlanks, `1,333` B stdout, `640x224`, `non_black_px = 55,599`, `1,060,123` GS writes); `--no-companions` (`30` VBlanks): `363,602,850` EE / `45,450,356` IOP cycles (`640x224`, `non_black_px = 54,918`).

---

## 25. Kernel HLE (`26` Suites), `.cso`/`.zso`/`.chd` Disc Codecs, & 8 MiB `.ps2` Memory Card Backing — Phase 3a Step 5a

### 25.1 Primary Sources (`FETCHED`) & Resolved Clean-Room Invariants

- **Primary sources (`FETCHED`)**:
  - `ps2sdk` (`AFL-2.0`): `common/include/sifrpc-common.h`, `ee/kernel/include/kernel.h`, `ee/kernel/src/{sifrpc,fileio}.c`, `iop/kernel/include/kerr.h`, `iop/system/threadman/include/{thbase,thsemap,thevent,thmsgbx,thvpool}.h`, `iop/system/intrman/include/intrman.h`, `iop/system/sysclib/include/sysclib.h`, and `iop/memorycard/mcman/src/mcsio2.c`.
  - `Play!` (`BSD-2-Clause`): `Source/ee/PS2OS.cpp`, `Source/iop/Iop_Sio2.cpp`, `Source/iop/Iop_BiosBase.cpp`.
  - `Open-PS2-Loader` (`AFL-3.0`): `ZISO` (`.zso`) 24-byte header, index bit-31 polarity, and LZ4 block decoding semantics.
  - `ps2autotests` (`ISC`): `tests/kernel/ee/{interrupt,thread}/*.{c,expected,elf}` (`10` suites) and `tests/kernel/iop/{eventflag,interrupt,libc,messagebox,thread,vpool}/*.{c,expected,irx}` (`16` suites).
- **Verified invariants & resolved conflicts**:
  1. **EE Kernel HLE (`crates/ps2-core/src/ee/syscall.rs`, `10` `kernel/ee/*` suites)**: Priority-scheduled EE threads (256 slots, FIFO tie-breaking) with `SuspendThread(self)` setting `THS_SUSPEND (0x08)` without descheduling until the next reschedule (`ee/thread/suspend.expected`); ordered `AddIntcHandler`/`AddDmacHandler` chains (`next == 0` push-front, `-1` push-back, `> 0` insert-before, negative signed return cancelling subsequent handlers); and `SifRpcClientData_t` completion semaphore signaling (`+0x08`) plus IRQ-context `end_function(end_param)` (`+0x1C/+0x20`, e.g., `fileio.c` `_fio_intr` signaling `_fio_completion_sema`) so real blocking `WaitSema` works seamlessly across all `ps2sdk` `fioWrite` callers.
  2. **IOP Kernel HLE (`crates/ps2-core/src/iop/hle.rs`, `16` `kernel/iop/*` suites)**: Full `IopHleState` backed by a coalescing IOP HLE heap (`0x0008_0000..0x001E_0000`) implementing `thbase` (main IRX thread at priority `8`, `CreateThread` valid attr mask `0x0300_0008`, `stacksize >= 0x130`, dormant `currentPriority = 0`, EE-cycle `DelayThread` wakeups + idle fast-forward, `ReleaseWaitThread -> KE_RELEASE_WAIT -418`), `thsemap`, `thevent` (`WEF_CLEAR` clearing all bits, `EA_SINGLE` busy `-> KE_EVF_MULTI -422`, `DeleteEventFlag -> KE_WAIT_DELETE -425`), `thmsgbx` (guest-RAM circular `iop_message_t.next` links, `MBA_THPRI`/`MBA_MSPRI`), `thvpool` (`usable_size = size - 40`, failed/negative backing allocation creating a `-4/-4` VPL, `((size + 7) & !7) + 8` per-block accounting), `intrman` (`NULL` handler returning `0` without occupying the slot, `IOP_IRQ_VBLANK` dispatched from `Bus::step_timers`), `sysclib` (`sprintf` `.precision`, stateful `strtok(s, NULL)`), and `stdio`.
  3. **`.cso` (`CISO`) & `.zso` (`ZISO`) Compressed ISO Codecs (`crates/ps2-cdvd/src/cso.rs`)**: Both use the 24-byte header + `u32` block-offset index table (`bit 31 = 1` raw uncompressed, `bit 31 = 0` compressed; DEFLATE for `CISO` via `flate2` `rust_backend`, LZ4 for `ZISO`). When `align > 0`, trailing alignment padding bytes follow the LZ4 payload; a safe exact-output `lz4_decompress_exact` decoder stops immediately once `block_size` bytes are produced (matching OPL's `LZ4_decompress_fast`), while `align == 0` uses `lz4_flex::block::decompress_into`.
  4. **`.chd` v4/v5 CD & DVD Disc Codec (`crates/ps2-cdvd/src/chd.rs`)**: Uses pure-Rust `chd = "0.4"` (`std`, `cd_full`, `fast_lzma`, `#![forbid(unsafe_code)]`) for DVD (`2048` B units) and CD (`2448` B = `2352` raw + `96` subcode units, parsing `CHTR`/`CHT2` track metadata with 4-frame CD track alignment, extracting `2048` B Mode 1 / Mode 2 XA payloads, and byte-swapping big-endian CHD CDDA audio tracks back to little-endian PCM). **Test coverage honesty note:** Because `chd`'s `encode` dev-feature was dropped in Step 5a (`7261f3f`, removing `flacenc`/`heapless`), automated CI tests cover only clean-room **uncompressed** CHD v5 fixtures; compressed-CHD codec verification (LZMA/ZLIB/ZSTD/FLAC via `chdman`) uses the local-only `#[ignore]` test `chd::tests::local_compressed_chd_matches_source_iso_sector_by_sector` (`PS2_TEST_CHD_PATH` / `PS2_TEST_ISO_PATH` pointing into gitignored `local/`).
  5. **8 MiB `.ps2` Memory Card Backing (`crates/ps2-core/src/bus/sio2.rs`)**: Standard `8,650,752`-byte images (`16,384 × 528`-byte pages = `512` B data + `16` B ECC spare, `16`-page erase blocks), kept **empty by default** unless explicitly attached (`from_raw_image` / `load_from_file` / `new_blank_8mb`). Verified against `ps2sdk` `mcsio2.c`: `0x27` (`SetTerminator`) returns the previous terminator byte before updating, `0x26` (`GetSpecs`) returns `{512, 16, 1024, 0x2B}` + XOR checksum, `0x42`/`0x43` stream `<= 128`-byte chunks with XOR EDC checking (`0x66` error terminator on bad EDC or out-of-range page/block), and `0x11`/`0x12`/`0x21..0x23`/`0x28`/`0x81`/`0x82`/`0xBF`/`0xF3` match `mcman`.

### 25.2 Unconfirmed Hardware Assumptions (`H-MC-01`)

- **`H-MC-01` (`GUESS` / Clean-Room Boundary)**: Memory Card MagicGate cryptographic authentication commands `0xF0` (subcommands `0x00..=0x12`, DES/3DES challenge-response) and `0xF7` (`GetAuthStatus` / `SetAuth`) are not cryptographically emulated because retail MagicGate keys are proprietary Sony material. `0xF7` returns a clean-room non-error probe terminator and `0xF0` returns minimal non-crashing framing; games or `OSDSYS` flows requiring full MagicGate DES authentication will see an unauthenticated card unless external user-supplied keys are supported in a future phase.

---

## 26. Full Clean-Room `IPU` MPEG-1/2 Decoder & EE DMAC Ch 3 (`fromIPU`) / Ch 4 (`toIPU`) — Phase 3a Step 5b

### 26.1 Primary Sources (`FETCHED`) & Resolved Primary-Source Conflicts

- **Primary sources (`FETCHED`)**:
  - `local/ps2tek/index.html` (`#ipu` L2935–3094, `#dmacio` / `#dmacchainmode` L1520–1710).
  - `ps2sdk` (`AFL-2.0`): `common/include/ee_regs.h`, `ee/mpeg/src/libmpeg_core.c` (full 745 lines), `ee/mpeg/src/libmpeg.c`.
  - `Play!` (`BSD-2-Clause`): `Source/ee/IPU.{h,cpp}` (2,094 lines), `Source/ee/DMAC.cpp`, `Source/ee/IPU_{MacroblockAddressIncrement,MacroblockTypeI,MacroblockTypeP,MacroblockTypeB,MotionCode,DmVector}Table.cpp`.
  - `Play--Framework` (`BSD-2-Clause`): `src/mpeg2/{CodedBlockPatternTable,DcSizeLuminanceTable,DcSizeChrominanceTable,DctCoefficientTable,DctCoefficientTable0,DctCoefficientTable1,QuantiserScaleTable,InverseScanTable}.cpp` and `src/idct/IEEE1180.cpp`.
  - Public ISO/IEC 13818-2 (MPEG-2 Video) & ISO/IEC 11172-2 (MPEG-1 Video): Annex B VLC tables, §7.2.1 intra DC predictor reset on `MBAI > 1`, §7.4.1–§7.4.5 inverse scan/dequantization/mismatch control/IDCT saturation, Annex A IEEE-1180.
- **Resolved primary-source conflicts & hardware invariants**:
  1. **`IPU_CTRL.PCT[26:24]` Writability (`ps2sdk` `libmpeg_core.c` L613 & `Play!` `IPU.cpp` L277 vs Step 3 mask)**: Expanded `IPU_CTRL_WRITABLE_MASK` from `0x00F3_0000` to **`0x07F3_0000`** (`IDP[17:16] | AS[20] | IVF[21] | QST[22] | MP1[23] | PCT[26:24]`) so `_MPEG_SetPCT` selects I/P/B/D `MBTYPE` tables for `VDEC`.
  2. **`IPU_TOP` & `IPU_CMD` Big-Endian MSBF Bitstream Order (`libmpeg_core.c` L402–473, `Play!` `IPU.cpp` L153–218)**: Replaced Step 4's little-endian `top_word` placeholder with MSB-first bitstream peeking (`[0x00, 0x00, 0x01, 0xB3] -> 0x0000_01B3`), kept `0x1000_2000..=0x1000_203F` reads strictly pure `&self`, and preserved the `ps2tek` L2963 `IPU_CMD` read quirk (returning live `top_word` when the last command was neither `FDEC` nor `VDEC`).
  3. **`IPU_BP` (`BP`/`IFC`/`FP`) Rollback Invariant (`libmpeg_core.c` L224–234 & L305–316)**: `fp = 1, ifc = rem_qwc - 1` whenever `bp != 0 && rem_qwc > 0` (else `fp = 0, ifc = rem_qwc`), guaranteeing `((ifc + fp) << 7) - bp == exact_available_bits` and lossless `BCLR | (bp & 0x7F)` + `D4_MADR -= (fp + ifc) * 16` resume across non-zero `bp` (`7`, `65`, `127`).
  4. **`SETIQ` Zigzag Matrix Order & `AS == 1` Alternate Scan (`libmpeg_core.c` L59–76 `s_QmIntra` vs `Play!` `IPU.cpp` L65–87, L540–655)**: `SETIQ` always receives 64 quantization weights in zigzag scan order (proven by `s_QmIntra` bytes `8, 16, 16, 19, 16, 19, 22, ...`). `idct::dequantize_and_inverse_scan` inverse-scans `scan_coeffs` via `AS` (`INVERSE_SCAN_ZIGZAG` / `INVERSE_SCAN_ALTERNATE`) first, then looks up weight `iq_zigzag[INVERSE_SCAN_ZIGZAG[r]]` at 2D raster slot `r` so both zigzag and alternate scan match ISO/IEC 13818-2 §7.4.1–§7.4.2.
  5. **MPEG-1 Oddification vs MPEG-2 Mismatch Control (`ISO/IEC 13818-2` §7.4.4 vs `Play!` `IPU.cpp` L587–641)**: Per-coefficient oddification toward zero is applied only when `IPU_CTRL.MP1 == 1`; in MPEG-2 mode (`MP1 == 0`), coefficient `63` (`F[7][7]`) toggles bit 0 (`out[63] ^= 1`) when the sum of all 64 saturated coefficients is even.
  6. **`TH0`/`TH1` RGB Alpha Thresholding (`Play!` `IPU.cpp` L1989–2000, `FETCHED`)**: Verified that `CSC`/`IDEC` compare all three RGB channels (`R < TH0 && G < TH0 && B < TH0 => 0x00`; else `R < TH1 && G < TH1 && B < TH1 => 0x40`; else `0x80`) rather than luma `Y`, explaining why `TH0`/`TH1` are 9-bit thresholds (`0..=511`); `RGB16` bit 15 takes `(alpha >> 7) & 1`.
  7. **`SETVQ` Little-Endian RGB5551 CLUT (`KERNEL` init vs `Play!` `IPU.cpp` L1886)**: Retained little-endian 16-bit RGB5551 parsing from the 32-byte input stream (matching retail EE `KERNEL` `# Initialize IPU` writes) rather than `Play!`'s big-endian `GetBits_MSBF(16)`.
  8. **`IDEC` Macroblock Stuffing & `MBAI > 1` Intra DC Predictor Reset (`ISO/IEC 13818-2` §7.2.1 & Table B.1 vs `Play!` `IPU.cpp` L1234)**: `IDEC` loops over bounded `0x22` macroblock stuffing and `0x23` (`+33`) macroblock escape symbols, inheriting `dc_pred` when total `MBAI == 1` and resetting `dc_pred` to `128 << IDP` whenever `MBAI > 1`.
  9. **EE DMAC Ch 3 (`fromIPU`) & Ch 4 (`toIPU`) (`ps2tek` `#dmacio`, `libmpeg_core.c` L618–623, `Play!` `DMAC.cpp`)**: `D4` (`toIPU`) streams Normal + Source Chain (RAM & Scratchpad bit 31) into the 8-QWC `in_fifo` at 1 QWC/BUSCLK (`D_STAT.CIS4`); `D3` (`fromIPU`) streams Normal mode (`MOD == 0`; Chain/Interleave fail-fast) from the 8-QWC `out_fifo` to RAM or Scratchpad (bit 31, required by `_MPEG_BDEC`), updating `D_STADR` when `D_CTRL.STS == 3` (`D_STAT.CIS3`). `0x1000_7000` (`IPU_out_FIFO`) pops only on real EE CPU loads (`LQ`/`LD`/`LW`) or `D3`, never in pure debug/control reads.

### 26.2 Unconfirmed Hardware Assumptions (`H-IPU-02..05`)

- **`H-IPU-02` (`SEARCH-ONLY` / `GUESS`, Step 5b Decision #1)**: `CSC` uses studio-range Rec. 601 fixed-point coefficients (`Y' = 0x95*(Y - 16)`, `R = (Y' + 0xCC*(Cr - 128) + 64) >> 7`, `G = (Y' - 0x32*(Cb - 128) - 0x68*(Cr - 128) + 64) >> 7`, `B = (Y' + 0x102*(Cb - 128) + 64) >> 7`, clamped `0..=255`; maps `Y=16 -> 0` and `Y=235 -> 255`) rather than `Play!`'s full-range BT.601 floats. Exact PS2 silicon rounding/bias LSB (`+64` vs truncation) awaits a dedicated hardware/black-box probe.
- **`H-IPU-03` (`GUESS`)**: `DTE` (`IDEC`/`CSC`/`PACK`) applies a standard 4×4 ordered Bayer dither matrix (`-4..=+3`) prior to 8-to-5-bit channel quantization, and `IDEC.SGN` subtracts `128` (wrapping `u8`) from RGB channels after `TH0`/`TH1` alpha classification.
- **`H-IPU-04` (`GUESS`)**: `PACK` (`0x08`, `OFM = 0` `INDX4`) selects the nearest `vq_clut[16]` entry by minimizing squared Euclidean RGB555 distance and packs 4-bit indices low-nibble-first (even pixel in bits `0..=3`, odd pixel in bits `4..=7`).
- **`H-IPU-05` (`GUESS`)**: `IDEC` sets `IPU_CTRL.SCD = true` when a trailing byte-aligned `0x000001` start-code prefix terminates the slice (leaving `0x000001` unconsumed at `IPU_TOP`), and BUSCLK-driven `DmacTick` stepping raises `IntcFlags::IPU` on command completion without `Play!`'s synthetic `1000`-tick `IDEC` delay.

---

## 27. VU `MAC`/`Status` Flag Pipelines, DMAC `MFIFO`, Lazy EE Timers, & `cycle_countdown` Batching — Phase 3a Step 5c

### 27.1 Primary Sources (`FETCHED`) & Resolved Primary-Source Conflicts

- **Primary sources (`FETCHED`)**:
  - `local/ps2tek/index.html` (`#vuregisters` L2788–2855, `#vumacro`/`#vupipelining` L2840–2932, `#dmac` L1528–1785, `#eetimers` L1175–1235, `#eecop0` & `#eecop0caches` L1044–1079).
  - `Play!` (`BSD-2-Clause`, commit `1f272327`): `Source/ee/VUShared.cpp`, `Source/ee/MA_VU_Upper.cpp`, `Source/ee/MA_VU_Lower.cpp`, `Source/ee/DMAC.cpp`, `Source/ee/Dmac_Channel.cpp`, `Source/ee/Timer.cpp`.
  - `ps2sdk` (`AFL-2.0`): `ee/kernel/src/kernel.S` (L705–823 D-cache `CACHE` ops `0x10`/`0x14`/`0x16`/`0x18`).
  - `ps2autotests` (`ISC`): `tests/vu/lower/fdivdelay.cpp`, `tests/vu/upper/clip.cpp`, `tests/cpu/vu0_macro/{integer,transfer}.cpp`, `tests/dma/dmac/*.cpp`, `tests/cpu/ee_cop0/performance.cpp`.
- **Resolved primary-source conflicts & hardware invariants**:
  1. **`OPMULA` `MAC` Flag Mask (`ps2tek` vs `Play!` `MA_VU_Upper.cpp`)**: `OPMULA` writes `.xyz` (`DEST_XYZ = 0xE`) of `ACC`, so its `MAC` flags update lanes `X, Y, Z` and clear lane `W` (not `W` left stale). Unmasked lanes on all FMAC instructions always clear their `MAC` flag bits (`ps2tek` L2791), and `fd == 0` (`vf00` target) still updates `MAC`/`Status` flags even though `vf00` itself is read-only.
  2. **`MAC` `Z` & `U` Flag Behavior on Denormal/Underflow (`ps2tek` L2793–2802 vs `Play!` `VUShared.cpp`)**: Every VU FMAC result flushes denormals to signed zero (`ps2float::mul_vu_rtz` / `add_rtz` / `sub_rtz` / `madd_vu_rtz` / `msub_vu_rtz`), setting `MAC.U` (underflow) AND `MAC.Z` (zero) simultaneously whenever a non-zero intermediate underflows to `±0.0`, while setting `MAC.S` on the resulting sign bit (including `-0.0`).
  3. **Retirement-Time `MAC`/`Status` Writeback (`crates/ps2-core/src/vu/pipeline.rs`)**: In-flight FMAC `MAC` flags travel down a 3-stage shift queue (`4`-cycle total issue-to-visible latency matching `CLIP`) and merge `(Z,S,U,O)` into `vu.status_flag` (replacing non-sticky bits `0..=3`, preserving `I`/`D` bits `4..=5`, and ORing into sticky bits `6..=9`) at writeback rather than pre-snapshotting at issue, so intervening `FSSET` (`0x15`), `CTC2 $16`, and `FDIV` (`DIV`/`SQRT`/`RSQRT` `I`/`D`/`IS`/`DS` completion) updates are never clobbered.
  4. **Per-Cycle VU Stall Consumption & Proportional `COP2` Interlocks (`vu/micro.rs`, `ee/cop2.rs`)**: Replaced synchronous multi-cycle stall draining (`before_liw`) and `Bus::finish_vu0_micro()` with 1-cycle-per-call `try_advance_stall_cycle` and proportional `EeCpuState::wait_vu0_interlock` (advancing `COP0.Count` + `Bus::step_timers(1)` 1:1 until `VU0` halts, or until `UPPER_BIT_M` bit 29 on write interlocks `QMTC2.I`/`CTC2.I` per `ps2tek` L2840).
  5. **DMAC `MFIFO` Ring Wrap, `D_STAT.MEIS` Stall, & `STD`/`D_STADR` Restriction (`crates/ps2-core/src/bus/dmac.rs`)**: `D_CTRL.MFD` (`2 = VIF1`, `3 = GIF`, Source Chain `MOD == 1`) wraps `TADR`/`MADR`/`ASR` through `D_RBOR | (addr & D_RBSR)`, stalls with `D_STAT.MEIS` (bit 14) and `fifo_dma[ch].stalled = true` (zero `DmacTick` spin) when `TADR == wrap(D8_MADR)` or inline `MADR == wrap(D8_MADR)`, preserves external non-wrapped `MADR` for `REFE`/`REF`/`REFS` while still checking `MEIS` on `TADR + 16`, wraps `D8` (`fromSPR`) `MADR` in MFIFO mode, and restricts `D_CTRL.STD` strictly to `1 = VIF1`, `2 = GIF`, `3 = SIF1` (removing the legacy Phase-2a `TO_SPR` check).
  6. **Lazy Event-Driven `EeTimers` + `GATE`/`HOLD` (`crates/ps2-core/src/bus/timers.rs`)**: Replaced per-instruction `EeTimers::step_ee_cycles` with O(1) pure `&self` `read32_at(paddr, current_ee_cycle)` and exact `HardwareEventKind::EeTimer(0..=3)` scheduling (firing only on `0 -> 1` `EQUF`/`OVFF` edges), full `GATE`/`GATS`/`GATM` `0..=3` HBlank/VBlank gating, and `T0_HOLD`/`T1_HOLD` (`0x1000_0030`/`0x1000_0830`) latching on `SBUS` IRQ (`0x1F80_1450` bit 1 rising edge).
  7. **Event-Driven `cycle_countdown` Batching, `CACHE` (`0x2F`) Hook, & JIT Hot Layout (`ee/{state,interpreter}.rs`, `mmu/vtlb.rs`)**: Reordered `EeCpuState` (`#[repr(C, align(64))]`) so Cache Line 0 (`0x00..0x40`) holds `pc`, `next_pc`, `cycle_countdown`, `sa`, flags, `fcr31`, `facc`, `fcr0`, `hi`, `lo` (`< 128` bytes for x86-64 `disp8`) followed by 64-byte-aligned `gpr` (`0x40`), `fpr` (`0x240`), and `cop0_regs` (`0x2C0`, `< 4096` for ARM64 `imm12`), verified via safe `std::mem::offset_of!`. Added `EeCpuState::run_batch` / `run_batch_hle`, `Vtlb::has_low_non_ram_mapping` fast-path I/O detection, `CACHE` (`0x2F`) I-cache invalidation tracking (`0x07 IXIN`, `0x0B IHIN`, `0x0C BFH`), and coupled `IopTimeslice` (`256` EE = `32` IOP cycles) with exact `8:1` early `SIF` wakeup sync.

### 27.2 Unconfirmed Hardware Assumptions (`H-VU-MUL-01`, `H-VU-MAC-01`, `H-VU-STAT-01`, `H-TMR-GATE-01`)

- **`H-VU-MUL-01` (`SEARCH-ONLY` / `GUESS`, Step 5c Decision #1)**: VU FMAC multiplies (`MUL`, `MADD`, `MSUB`, `OPMULA`, `OPMSUB`) use shared `ps2float::mul_vu_rtz` (plain IEEE-754 RTZ single-precision multiply without the R5900 COP1 Booth `-1` mantissa quirk, shared with `vu/efu.rs`), with exact PS2 overflow (`±3.4028235e38`) and denormal-to-zero underflow (`O`/`U`) flags. Hardware verification of whether VU FMAC shares COP1's Booth `-1` quirk awaits a dedicated VU micro-mode hardware test.
- **`H-VU-MAC-01` (`GUESS`)**: `RSQRT` `0.0 / 0.0` sets `Status.I = true, D = false` (invalid operation) while `non-zero / 0.0` sets `D = true, I = false`, and `FSSET` executed in the same cycle as a retiring FMAC stage applies before that stage's writeback commit.
- **`H-VU-STAT-01` (`GUESS`)**: `NOP`/`MAX`/`MINI`/`ABS`/`ITOF*`/`FTOI*`/`CLIP` leave `MAC` and `Status` pipelines unchanged (do not clear prior `MAC` bits or overwrite `Status` non-sticky flags).
- **`H-TMR-GATE-01` (`SEARCH-ONLY` / `GUESS`)**: HBlank gate (`GATS == 0`) models each `HardwareEventKind::HBlank` pulse as an instantaneous reset edge for `GATM` modes `1`/`2`/`3` and does not pause `BUSCLK` counting across the sub-microsecond HSync pulse width (`GATM == 0`, matching `Play!` `Timer.cpp`).

### 27.3 Retail `OSDSYS` VU1 `MAC` Flag Fast-Path Verification (`gs_writes` `714k -> 351k–381k`)

- **Authentic Hardware Behavior Confirmed (Not a Batching/Timer Bug)**:
  - Comparing batched (`run_batch` + `IopTimeslice`) vs legacy 8:1 single-step (`step` + `step_coupled`) on `SCPH-39001` across all 30 PCRTC VBlanks produces **write-for-write identical** GS counts on every single VBlank (`46,413`, `46,759`, `58,498`, …, `381,612`; `d_ctrl = 0x1`, zero `T3` HBlank effect).
  - Inspecting `OSDSYS`'s live VU1 microcode (`VU1[0x044..0x04A]` and `VU1[0x085..0x08B]`) reveals Sony's guardband clip-test fast path: `vi12` is loaded with `0x00D0` (`MAC` `Sx | Sy | Sw`), followed by two back-to-back `SUB.xyw` viewport-bounds tests (`0x044`/`0x045` and `0x085`/`0x086`), two `FTOI4.xyz` ops, and two 4-cycle-delayed `FMAND` tests (`0x048`/`0x089` `FMAND vi01, vi12` and `0x049`/`0x08A` `FMAND vi01, vi01`) feeding `IBNE vi01, vi12, +8` (`0x04A`/`0x08B`).
  - Before Step 5c (`vu.mac_flag == 0`), `IBNE 0, 0x00D0` was **always taken**, sending 100% of primitives on both NTSC and PAL through the slow clipping/subdivision path (`~23,050` GS writes/VBlank, `714,367` at 30 VBlanks). With Step 5c's real 4-cycle `MAC` pipeline, in-bounds primitives now take the fast unclipped path (`~11,877` GS writes/VBlank on NTSC `640x224` -> `381,612` at 30 VBlanks; `~10,771` writes/VBlank on PAL `640x256` where the taller viewport keeps even more primitives inside the guardband -> `351,634` at 30 VBlanks).
  - Full-frame pixel comparison at 45 PCRTC VBlanks against Step 4 reference captures confirms **`143,359 / 143,360`** bit-identical pixels on `SCPH-39001` NTSC (`1` pixel differs by `1` LSB: `(0,0,2)` vs `(0,0,3)`) and **`163,836 / 163,840`** bit-identical pixels on `SCPH-70004` PAL (`4` pixels differ by `1` LSB).

---

## 28. 4 GiB Fastmem Arena & x86-64 EE Basic-Block JIT (`ps2-common::vmem`, `crates/ps2-jit`) — Phase 3b Step 1

### 28.1 Retail BIOS `InitTLB` `KUSEG` Fastmem Alignment (Verified Across All 4 Retail BIOS Families)

- **Primary sources (`FETCHED` / Live Hardware-BIOS Verification)**:
  - `local/ps2tek/index.html` (`#eememorymap`, `#eetlb`), `ps2sdk` (`ee/kernel/src/kernel.S` `InitTLB`), and live `Vtlb::divergent_fastmem_ranges` telemetry across all 4 retail BIOSes (`scph10000.bin`, `SCPH-39001`, `SCPH-70004`, `SCPH-70012`).
- **Observed `InitTLB` `KUSEG` kernel guard windows (`512` 4 KB pages)**:
  - Retail PS2 EE `InitTLB` (`# TLB spad=0 kernel=1:12 default=13:30 extended=31:38`) maps Scratchpad (`0x7000_0000..0x7000_4000`), user RDRAM (`0x0008_0000..0x0200_0000`), BIOS (`0x1FC0_0000..0x2000_0000`), uncached user RDRAM (`0x2008_0000..0x2200_0000`), and UCAB user RDRAM (`0x3010_0000..0x3200_0000`), intentionally leaving the low kernel-reserved windows `[0x0000_0000..0x0008_0000)` (`128` pages), `[0x2000_0000..0x2008_0000)` (`128` pages), and `[0x3000_0000..0x3010_0000)` (`256` pages) unmapped in `KUSEG` while keeping full 32 MiB `KSEG0` (`0x8000_0000..0x8200_0000`) and `KSEG1` (`0xA000_0000..0xA200_0000`) directly accessible.
  - Both `FastmemArena` (`crates/ps2-common/src/vmem/{windows,unix}.rs`) and `Vtlb::fastmem_divergent_pages()` (`crates/ps2-core/src/mmu/vtlb.rs`) match this exact 5-window `KUSEG` + 4-window `KSEG0/KSEG1` layout, leaving the 3 `KUSEG` kernel-guard ranges `NOACCESS`/`PROT_NONE` (alongside the `48 KiB` Scratchpad guard at `0x7000_4000..0x7001_0000` and read-only BIOS mirrors). All 4 retail BIOSes run `OSDSYS` with **`fastmem_active = true`** and **`divergent_tlb_pages = 0`**, while any custom `KUSEG` TLB remapping automatically sets `Bus::fastmem_base_ptr() == null` and routes safely through `vtlb`.

### 28.2 Strict W^X Code Cache, Inline 4 KB SMC Bitmap, & Hot-MMIO VEH Promotion

- **Dual-Mapped W^X Slabs (`ps2_common::DualMappedSlab`)**: Code slabs (`16 × 2 MiB = 32 MiB` hard cap) map separate permanent `R-X` and `RW-` views of the same anonymous OS section (`CreateFileMappingW` + `MapViewOfFile` on Windows; `memfd_create`/`shm_open` + `mmap` on Unix), eliminating per-block `VirtualProtect`/`mprotect` TLB shootdowns without ever creating an `RWX` page.
- **Inline 4 KB RDRAM SMC Check (Guardrail #1)**: Fastmem stores execute `[r13 + rbx]` _before_ touching `code_page_bitmap` (`[u64; 128]`), so MMIO/BIOS-ROM/unmapped stores trap cleanly to VEH/`sigaction` first. Scratchpad (`0x7000_0000..=0x7000_3FFF`) is skipped via `test ebx, 0x4000_0000; jnz done` (bit 30 is `1` only for Scratchpad and `0` for all 5 RDRAM aliases), and RDRAM page index `(ebx & 0x01FF_FFFF) >> 12` is strictly bounded in `0..8192`.
- **Strict W^X Hot-MMIO Slow-Path Promotion (`VEH_PROMOTE_THRESHOLD = 2`)**: When a fastmem load/store instruction incurs `>= 2` OS VEH/`sigaction` traps (e.g., tight MMIO or VU-memory polling loops), `EeJit` adds its guest PC to a bounded `known_slow_pcs` set (`<= 8192`) and invalidates that single block for one-time W^X recompilation directly to `jit_slow_read`/`jit_slow_write` (zero RWX, zero in-place code patching), cutting `scph10000.bin` 30-VBlank boot time by `3.0x` and raising `--bench --jit` to `333.30 EE Mcycles/s` (`1.13x` real-time).
- **`H-JIT-01` (`Implementation Invariant`)**: `ps2-jit` Step 1 preserves exact 1-cycle-per-instruction parity with `EeCpuState::run_batch` / `run_batch_hle` (including `cycle_countdown`, `COP0.Count`, `EeTimers`, `VU0`/`VU1`, and `IopTimeslice`), verified via lockstep `--gate --diff-jit` across all `78` hardware suites and exact 4-BIOS `OSDSYS` parity. Native lowering of COP1/FPU (`ps2float`), MMI SIMD (`SSE4.1`/`AVX2+FMA`), register allocation, and direct block linking are implemented in Phase 3b Step 2 (§29).

---

## 29. Direct Block Linking, Inline `JR` LUT, GPR Regalloc, 256-Byte SMC, & Runtime `SSE2`/`SSE4.1`/`AVX2` MMI + COP1 Lowering — Phase 3b Step 2

### 29.1 Direct Block Linking, 256-Byte SMC Granularity, & Inline `JR`/`JALR` L1 Dispatch

- **5-Byte `NOP5` <-> `jmp rel32` Direct Linking (`DualMappedSlab::{patch_at,patch_at_deferred,flush_icache_if_dirty}`, `CodeCache`)**:
  - Every compiled block begins at `checked_entry` (offset 0: `cmp DWORD [rbp + OFF_CYCLE_COUNTDOWN], max_insns; jl budget_bailout_label`), ensuring directly linked loops and inline `JR`/`JALR` tail-jumps never overrun scheduled `HardwareEvent` / `COP0.Compare` boundaries.
  - Static exits (linear fallthrough, `J`/`JAL`, `BEQ`/`BNE`/`BLEZ`/`BGTZ`/`BLTZ*`/`BGEZ*`/`BC1*` taken + fallthrough, and `BranchLikely` nullified paths) emit a 5-byte `NOP5` slot (`[0x0F, 0x1F, 0x44, 0x00, 0x00]`) patched in-place through the permanent `RW-` view (`i32::try_from(delta)` cross-slab safety). Already-compiled targets (self-loops, back-edges, shared helpers) link directly into the freshly emitted block before first execution (zero syscalls), while uncompiled forward edges link lazily on their 2nd visit via coalesced per-slab `FlushInstructionCache` on Windows (`SeqCst` fence on Unix), avoiding ~60,000 cold-block syscalls on one-shot test vectors.
  - Reverse-edge `incoming_links` unlinks all live callers back to `NOP5` on SMC invalidation, hot-MMIO single-block promotion, `CACHE` invalidation, and `TLB` epoch resets.
- **256-Byte RDRAM SMC Bitmap (`CODE_GRANULE_SHIFT = 8`, `16 KiB` `[u64; 2048]`)**:
  - Profiling `cpu/ee_fpu/arithmetic.elf` (`531` SMC invalidations) and all 4 retail BIOSes (`7,420–8,066` invalidations) revealed severe 4 KB false sharing between trailing `.text` code and adjacent `.data`/`.bss` variables. Refining the inline store check from `shr eax, 12` to `shr eax, 8` (identical 1-cycle instruction in the hot path, `16 KiB` L1d-resident bitmap) and returning `eax = 3` (`granule_idx` in `r15d`) cut retail BIOS SMC invalidations by **`8x–9x`** (`8,066 -> 884` on `SCPH-70012`) while preserving exact 4 KB `Bus`/DMAC invalidation (`invalidate_ram_page` clears all 16 sub-granules).
- **Inline `JR`/`JALR` 8,192-Entry L1 Tail-Jump (Guardrail #2)**:
  - Rejects any unaligned target (`test r15b, 3`) and compares full 32-bit `r15d` against the stored `L1BlockEntry::entry_pc` tag (empty sentinel `0xFFFF_FFFF`) before executing `jmp QWORD [rdx + rcx + 8]`, preserving 16-byte stack alignment and cleanly missing on `AdEL` targets and HLE sentinels.

### 29.2 Basic-Block 6-Slot GPR Regalloc, Runtime SIMD `MMI`, & Compile-Time `JitFpuMode` (`COP1`)

- **Basic-Block 64-Bit GPR Regalloc (`crates/ps2-jit/src/x64/regalloc.rs`, `emit.rs`)**:
  - Allocates up to 6 hot (`>= 3` scalar uses; `>= 4` if mixed with 128-bit ops) non-`$zero` EE GPRs into strongly-typed `HostGpr` slots `[rsi, rdi, r8, r9, r10, r11]`, strictly preserving `GPR[64..127]` on 64-bit writeback, flushing dirty low-64 before 128-bit reads (`SQ`/MMI) and invalidating after 128-bit writes (`LQ`/MMI), and emitting direct `lea`/register fastmem loads & stores.
  - Cold-stub `pre_dirty` / `post_live` snapshots (Guardrail #1) guarantee non-exiting slow loads/stores (`--no-fastmem` / VU mem) restore exact fast-path regalloc state before rejoining `done_label`.
- **Runtime `SSE2` -> `SSE4.1` -> `AVX2` EE `MMI` Lowering (`crates/ps2-jit/src/x64/mmi.rs`)**:
  - Uses strictly volatile `xmm0..xmm5` (never touching Win64 callee-saved `xmm6..xmm15`) and strictly 128-bit `xmm` encodings (zero `ymm` dirtying / AVX-SSE transition stalls on Tier A).
  - Covers `MADD*`/`MULT1`/`MF*1`/`MT*1`/`DIV1`/`PLZCW`/`PMFHL.*`/`PMTHL.LW`/`PS*H`/`PS*W`, `MMI0`, `MMI1` (`PABSW`/`PABSH` saturating `MIN`, `PADSBH`, `QFSRV`), and `MMI2`/`MMI3` (preserving exact 2-lane->64-bit sign extension on `PSLLVW`/`PSRLVW`/`PSRAVW` even under `AVX2`, Guardrail #3). Verified bit-exact across all 3 tiers (`SSE2_ONLY`, `SSE41_ONLY`, native `AVX2+FMA`) and all 6 `cpu/ee_simd/*` hardware suites under `--diff-jit`.
- **Native `COP1` Lowering & Compile-Time `JitFpuMode` (`crates/ps2-jit/src/x64/cop1.rs`, `H-JIT-FPU-01`)**:
  - Single per-block `COP0.Status.CU1` usability check (`ColdStub::Cu1Unusable`), fastmem `LWC1`/`SWC1`, native `BC1F`/`BC1T`/`BC1FL`/`BC1TL` fused branches, and exact native integer lowering for `MOV.S`/`ABS.S`/`NEG.S`/`MAX.S`/`MIN.S`/`C.*.S`/`CVT.W.S` (checking source sign bit on `0x8000_0000`, Guardrail #3)/`CVT.S.W`.
  - **`H-JIT-FPU-01` (`Compile-Time Accuracy Toggle`, Decision #2)**: `JitFpuMode::Exact` (default everywhere; enforced by `--diff-jit`) invokes thin value-returning `ps2float` leaf helpers (`jit_fpu_*`) achieving `9/9` `cpu/ee_fpu/*` lockstep parity. Opt-in `--jit-fast-fpu` (`JitFpuMode::FastHostClamp`) lowers arithmetic directly to host SSE2 scalar ops under `MXCSR = 0xFFC0` (`FTZ | RTZ | DAZ | masked`, saving/restoring host `MXCSR` bit-identically on trampoline exit and around every Rust helper call) with branchless `±0x7F7F_FFFF` clamping; it intentionally approximates PS2 `exp == 0xFF` and Booth `-1` mantissa quirks (differing only on `cpu/ee_fpu/{arithmetic,fcr,muldiv,sqrt}.elf`) and is rejected when combined with `--diff-jit`.

---

## 30. Thread 3 (`MTGS`) & Headless Vulkan 1.1 (`ash`) Core Geometry — Phase 4 Step 1

### 30.1 `MTGS` (Thread 3) Sync Barriers & `SIGNAL`/`LocalToHost` Coherence (`crates/ps2-core/src/mtgs.rs`)

- **Thread-1 Authoritative Control Plane**: `GS_CSR`, `GS_IMR`, `GS_SIGLBLID`, `GS_BUSDIR`, `SIGNAL` (`0x60`) stall gating, `FINISH` (`0x61`), `LABEL` (`0x62`), `IntcFlags::GS`, and `GifUnit`'s 3-path arbiter (`PATH1 > PATH2 > PATH3`, `IMT`, `M3P`, `M3R`, `PSE`) remain on Thread 1 so `gs/signal.elf`, `gs/label.elf`, and `MTVU -> GIF -> MTGS` causal ordering stay 100% deterministic with strict single-producer SPSC (`MtgsCmdRing`, `65,536` slots via `ps2-common::spsc`).
- **Coalesced Batch Flush & Hard `sync_mtgs` Points**: Internal GS register writes coalesce up to `8` `(reg, data)` entries per `WriteInternalRegBatch` ring slot and unconditionally flush before any `WritePrivilegedDisplay` (`0x0000..=0x00E0`), `TRXDIR`, `GS_CSR.FLUSH`/`RESET` (bits `8`/`9`), `GS_BUSDIR` `0 -> 1` toggle, `VBlankStart` wake, `PresentFrame`, `Detach`, or `Shutdown`.
- **`TRXDIR=1` (`Local -> Host`) Coherence**: Writing `TRXDIR == 1` flushes pending batches and synchronizes Thread 3 via a recycled `Box<MtgsReadbackReply>` (`MAX_LOCAL_TO_HOST_QWC = 262,144`), pulling exact quadwords to Thread 1 for `DMAC D1 DIR == 0` (`VIF1_STAT.FDR = 1`, `GS_BUSDIR = 1`). Any subsequent `TRXDIR != 1` clears unread readback state cleanly.

### 30.2 Headless Vulkan 1.1 (`ash`) Capability Baseline & Geometry Rules (`crates/ps2-gs/src/vulkan/`)

- **Dev GPU Baseline (Probed via `VulkanCaps` & `vulkaninfo`)**: `NVIDIA GeForce RTX 5070 Laptop GPU` (`0x10DE:0x2D58`, Vulkan `1.4.357`, `dualSrcBlend = true`, `independentBlend = true`, `VK_EXT_fragment_shader_interlock` `fragmentShaderPixelInterlock = true`, `VK_EXT_rasterization_order_attachment_access = false`, `maxPushConstantsSize = 256`, `subPixelPrecisionBits = 8`).
- **Geometry Exactness (`crates/ps2-gs/src/geometry.rs`, `gs_geom.wgsl`)**:
  - Uniform `+0.5` pixel-center offset across triangles, sprites (both integer and subpixel), expanded `1×1` points (avoiding SPIR-V `BuiltInPointSize`), and expanded `1px` axis-aligned half-open line quads (avoiding vendor diamond-exit tie-breakers on `-X`/`-Y` segments).
  - Strips/fans expand to `TRIANGLE_LIST`/`LINE_LIST` in `geometry.rs` (handling `ADC` `XYZ3`/`XYZF3` without `primitiveRestartEnable`), flat shading replicates the last/provoking vertex color on CPU (no `VK_EXT_provoking_vertex`), `cullMode = NONE`, inclusive GS `SCISSOR` converts to exclusive `VkRect2D`, and newly created color/depth targets clear explicitly to `(0, 0, 0, 0)` / `0.0`.

---

## 31. LLE `--boot-disc`, Clean-Room NVM Layout, Retail DVD `ptsector = 257`, `ReadKey`, & `MTGS`/`MTVU` Ring Deadlock Fix — Phase 4 Step 4b

### 31.1 Primary Sources (`FETCHED`) & Resolved Hardware Invariants

- **Primary sources (`FETCHED`)**:
  - `ps2sdk` (`AFL-2.0`): `iop/cdvd/cdvdman/src/cdvdman.c` (L2848–2868 `CD_newmedia` hardcoded DVD `ptsector = 257`, L4359–4398 & L6299–6358 `GetToc` DVD `2064` B / CD `1024` B, L6877–6880 `cdvdman_syncdec`, L7521–7527 `sceCdBootCertify` `0x1A`, L7878–7894 `sceCdReadRegionParams` `0x36`, L8004–8062 `sceCdTrayReq` `0x06` & Dragon `0x3B`, L8102–8114 `sceCdReadDiskID`, L8199–8219 `sceCdDoesUniqueKeyExist`, L8341–8365 `sceCdDeobfuscateUsingUniqueKey` 5-byte serial packing, L8387–8452 `sceCdReadKey`, L8468–8481 `sceCdDecSet` `0x3A`, L8484–8605 `0x40..=0x43` config blocks), `ee/rpc/cdvd/src/scmd.c`, `iop/system/eeconf/src/eeconf.c` (L923–1075 `OpenConfig(0, 0, 4)` + `OpenConfig(1, 0, 2)` 2-slot `ps1drv`/PS2 partition & `cfgblock_mem[75]` bit 3 `videoOutput`), `ee/kernel/include/osd_config.h`, `ee/kernel/src/osd_config.c`.
  - Public standards: **ECMA-119 / ISO 9660 Level 1** (PVD at LSN 16, Terminator `0xFF` at LSN 17, both-byte-order LE+BE fields, Type-L/M Path Tables, lexicographically sorted directory records) and **ECMA-267 §29.1** (DVD Control Data Zone Physical Format Information).
- **Resolved hardware & protocol invariants**:
  1. **`H-CDVD-02` (`ps2sdk` `FETCHED` + `GUESS` EEPROM Offsets/Flags) — 2-Slot `OpenConfig(1, 0, 2)` Partition (`crates/ps2-cdvd/src/nvm.rs`)**: Per `ps2sdk` `cdvdman.c` L8528–8580 and `eeconf.c` L986–1073 (`FETCHED`), `block_id = 0` contains `4` blocks (`60` payload bytes), `block_id = 1` contains `2` blocks (Slot 0 = `15`-byte `ps1drv` flags; Slot 1 = `15`-byte PS2 OSD config block whose byte 0 bit 3 mirrors `videoOutput`), and each wire transfer carries `15` payload bytes + `1` wrapping-sum checksum byte. Exact EEPROM slot stride (`CONFIG_SLOT_STRIDE = 16`), per-generation base offsets (`ProtoKernel`/`FatDsp`: `config0 = 0x2C0`, `config1 = 0x300`; `SlimDragon`: `region_params = 0x180`, `model_name = 0x1B0`, `config0 = 0x270`, `config1 = 0x2B0`), and the serialized PS2 OSD block byte packing (`blk[0..=3]`, including bit 7 = `0x80` in `blk[2]` required for `--no-companions` to clear First-Time Setup) are recorded as **`H-CDVD-02` `GUESS`** cross-checked by black-box inspection of local hardware `.nvm` dumps. `read_region_params()` falls back to `clean_room_region_params(self.bios_region)` if a companion `.nvm` lacks valid ASCII region bytes at `layout.region_params`, preventing false region mismatches.
  2. **Retail PS2 DVD `CD_newmedia` Hardcoded Type-L Path Table at `LSN 257` (`ps2sdk` `cdvdman.c` L2857–2864, `FETCHED`)**: For `SCECdPS2DVD` (`0x14`), Sony's `CDVDMAN` ignores `pvd->m_type_l_path_table` and unconditionally reads `ptsector = 257` (while CDs read `pvd->m_type_l_path_table`). `build_iso9660_level1_image` now places `PATH_L_LSN = 257`, `PATH_M_LSN = 258`, `ROOT_DIR_LSN = 259`, `FIRST_DATA_LSN = 260`, and pads to `MIN_SYNTHETIC_ISO_SECTORS = 272` (`544 KiB`), satisfying both ISO9660 PVD readers and retail PS2 DVD `CDVDMAN` simultaneously (and keeping `LSN 75` / `0x4B` in-bounds).
  3. **S-Commands `0x06`/`0x3B`/`0x1A`/`0x36`/`0x1E` & DVD `GetToc` (`crates/ps2-cdvd/src/controller.rs`)**: Verified `0x06` (`TrayReq`), `0x3B` (`TrayReqDragon`), `0x1A` (`BootCertify` -> `[0x01]`), `0x36` (`ReadRegionParams` -> `[0x00, region[12], 0x00, 0x00]`), and Slim/Dragon `0x1E` (`ReadRemote` / `sceRemote2Read`, `5`-byte idle `[0x00, 0x14, 0x00, 0x00, 0x00]`). Populated `N-cmd 0x09` DVD `GetToc` (`2064` B: `PSN 0x02F200` + ECMA-267 §29.1 layer/path byte at `toc[14]` and 24-bit BE end PSN at `toc[21..=23]`).
  4. **EE SSBUS Mirror of IOP `SIF` (`0x1D00_0000..=0x1D00_006F`, `crates/ps2-core/src/bus/mod.rs`)**: During `ExecutePs2GameDisk` -> `# Restart Done.`, `EELOAD` (`EE PC = 0x0008_2230` across `SCPH-39001`, `SCPH-70004`, and `SCPH-70012`) writes `0x0000_0020` directly to `0x1D00_0040` (`SIF_CTRL` IOP-side mirror over EE SSBUS). Forwarding `0x1D00_0000..=0x1D00_006F` on EE to `Bus::sif.{read32_iop,write32_iop}` unblocked `EELOAD` across all 3 OSD2 BIOS families.
  5. **`MTGS` / `MTVU` Full-Ring Lost-Wakeup Deadlock Fix (`crates/ps2-core/src/{mtgs,mtvu}.rs`)**: Initial Step 4b fix added periodic `popped_since_wake >= 64` producer wakeups; superseded and formalized with exact bidirectional Dekker `SeqCst` invariants in §32 below.

### 31.2 Unconfirmed Hardware Assumptions (`H-CDVD-06..07`)

- **`H-CDVD-06` (`SEARCH-ONLY` / `GUESS`)**: Clean-room `1024`-byte CD-ROM `GetToc` (`N-cmd 0x09`) populates 10-byte Red Book Q-channel entries (`0xA0` first track/Mode 2 XA `0x20`, `0xA1` last track, `0xA2` lead-out BCD MSF, Track 1 `00:02:00`); exact padding beyond entry 3 awaits a retail PS2 CD hardware/black-box check.
- **`H-CDVD-07` (`FETCHED` packing + `SEARCH-ONLY` flag bit)**: `N-cmd 0x0C` (`ReadKey`) encodes a BIOS-region-matched 4-letter PS2 product prefix (`SLPS`/`SLUS`/`SLES`/`SCPM`/`SCPS`) + serial `00001` into `key_bytes[0..=4]` & `key_bytes[14]` via the exact mathematical inverse of `ps2sdk` `cdvdman.c` L8361–8365 (`FETCHED`), setting `key_bytes[14] |= 0x04` and `key_state = 0x05` (`bits 0 | 2`).

### 31.3 Phase 4 Step 4b LLE `--boot-disc` 2-Attempt Boundary (`local/test_homebrew.iso`)

- **Attempt #1**: `SCPH-39001`, `SCPH-70004`, and `SCPH-70012` passed First-Time Setup, entered `ExecutePs2GameDisk`, called `NCMD 0x0C (ReadKey)` (`0x004B` + `0x0C03`), rejected all-zero `key_bytes` (`ReadKey failed`), and rendered the red `"Please insert a PlayStation or PlayStation 2 format disc."` screen. `scph10000.bin` passed `ReadKey`, read `LSN 16` (`PVD`), then requested `LSN 257` (`SCECdErIPI` against the initial 64-sector ISO) and printed `can't open 'SYSTEM.CNF'`.
- **Attempt #2 (after `LSN 257` Path Table + `ReadKey` encoding + `0x1D00_0040` EE SIF mirror)**:
  - All 4 retail BIOS families (`scph10000.bin`, `SCPH-39001`, `SCPH-70004`, `SCPH-70012`) now pass `OpenConfig`, pass `ReadKey` (`0x004B` + `0x0C03`), and cleanly read `LSN 16` (`PVD` `"CD001"`), `LSN 257` (Type-L Path Table), `LSN 259` (Root Directory), and `LSN 260` (`SYSTEM.CNF;1`) over IOP DMA Ch 3 (`512` words = `2048` B/sector, `0` errors), printing `ExecutePs2GameDisk` -> ` !!! !!! !!! !!!` -> `# Restart.` -> `# Restart Done.` and dropping into the retail PS2 Browser displaying the spinning gold **`"PlayStation®2 DISC"`** / **`"PlayStation 2 ディスク"`** icon without reading `LSN 261` (`TEST.ELF`) or `LSN 0..11`.
  - Per the Step 4b 2-attempt stop rule (Option B, no `--fast-boot`), stopped cleanly here and reported the exact chronological `--trace-cdvd` logs for user decision on `--fast-boot` vs. further `OSDSYS` `SYSTEM.CNF`/`PS2LOGO` investigation.

---

## 32. `MTGS`/`MTVU` Bidirectional Dekker `SeqCst` Invariant & Steady-State Vulkan Browser Perf

### 32.1 Formal Bidirectional Park/Unpark Invariant (`ps2-common::spsc`, `ps2-core::{mtgs,mtvu}`)

- **C++20 `[atomics.fences]` p4 Dekker Proof (`ThreadWakeSignal`)**: Every sleeper publishes `parked.store(true, Relaxed)`, executes `fence(SeqCst)`, and re-checks the **authoritative** wake predicate using `Acquire` loads (never a cached peer index!) before calling `thread::park()`, clearing `parked.store(false, Release)` after waking. Every mutator commits its state update (`head.store(..., Release)` / `tail.store(..., Release)` / `disconnected.store(true, Release)` / `shutdown_requested.store(true, Release)`), then calls `wake_if_parked()`, which executes `fence(SeqCst)` followed by `parked.load(Relaxed)` and `unpark()` iff `true` (zero `SeqCst` atomic loads/stores — matching both C++20 `[atomics.fences]` p4 and `loom 0.7`'s fence semantics). In the total order `S` of `SeqCst` fences, either the mutator's update is visible to the sleeper's post-fence `Acquire` re-check (skipping `park()`) or the sleeper's `parked = true` is visible to the mutator's post-fence `Relaxed` load (calling `unpark()`).
- **Three Concurrency Bugs Found & Eliminated**:
  1. **Stale `cached_tail` `was_empty` push bug (`SpscProducer::try_push`)**: `was_empty = (local_head == cached_tail)` is a stale lower-bound hint that can return `false` even after the consumer has drained the ring and parked. Both `MtgsHandle::push_cmd`, `MtvuHandle::push_cmd_with_drain`, `push_vif1_qwc_nonblocking_hint`, `push_vif1_tte_nonblocking_hint`, and `MtvuGifSink::push_event_blocking` now invoke `wake_if_parked()` **unconditionally** on every `Ok(_)` push (~1 `mfence` + L1d-shared read, zero syscall when peer is awake).
  2. **Partial "wake every 64 pops" backpressure mitigation**: Waking the producer only every 64 pops delayed consumer->producer unparks across up to 63 slow GPU/VU1 commands and broke when `cap < 64`. Both `mtgs_worker_loop` and `mtvu::worker_loop` now call `ack_wake`/`wake_main.wake_if_parked()` **immediately after every `cmd_rx.try_pop()`** (before executing `match cmd`), making every slot release instantaneously Dekker-ordered with the producer's full-ring park predicate.
  3. **`MtvuHandle::drop()` saturation deadlock**: Previously `Drop` spun 4,096 times attempting to push `MtvuCmd::Shutdown` and then called `join()` while both `MtvuCmdRing` and `MtvuGifRing` could remain saturated (mutually blocking Thread 1 and Thread 2 forever). Added `MtvuShared::shutdown_requested: CachePadded<AtomicBool>` (`Release`/`Acquire`), checked in every MTVU worker blocking loop (`worker_loop`, `MtvuGifSink::push_event_blocking`, `run_vu1_to_completion`, `ack_tx` send) and park predicate; `Drop` sets `shutdown_requested = true`, drains `gif_rx` (releasing any `MtvuGifRing` backpressure), wakes the worker unconditionally, and joins cleanly.
- **3-Thread Wait-For Graph Acyclicity**: `Thread 3` (`MTGS`) is a pure sink with zero waits on `Thread 1`/`Thread 2` (`T1 -> T3` only, and `T1` drains `ack_rx` before parking on `cmd_tx` full). The potential `T1 <-> T2` (`MTVU`) cycle across `MtvuCmdRing` (`T1 -> T2`) and `MtvuGifRing` (`T2 -> T1`) is broken unconditionally because every `T1` blocking point (`push_cmd_with_drain`, `sync_and_apply`) pumps `gif_rx` with `step_gif_on_block = true` (forwarding to `T3` `MTGS`) before checking `cmd_tx` or parking.
- **Verification (`loom 0.7` Model Checking + Stress + Soak)**:
  - **Exhaustive `loom 0.7` model checks (`crates/ps2-common/src/spsc.rs`, gated under `[target.'cfg(loom)'.dev-dependencies]` and `#[cfg(all(test, loom))]` so plain `cargo test` and MSRV `1.89` checks stay free of `loom`/`generator`)**:
    - Under `CARGO_TARGET_DIR=target/loom RUSTFLAGS="--cfg loom" cargo test -p ps2-common --lib --release`, `loom_dekker_seqcst_fence_prevents_lost_wakeup` and `#[should_panic] loom_mutation_omitting_seqcst_fence_catches_lost_wakeup` prove `loom` catches the exact Store-Load lost-wakeup deadlock when `fence(Ordering::SeqCst)` is removed.
    - Under the same command, production `SpscProducer`/`SpscConsumer`/`ThreadWakeSignal` (swapping `std::sync::atomic` and `UnsafeCell` for `loom` primitives via `#[cfg(all(test, loom))]`) pass unbounded directional wake checks (`loom_spsc_producer_to_consumer_empty_wake_cap2`, `loom_spsc_consumer_to_producer_full_backpressure_wake_cap2`, `loom_spsc_disconnect_wakes_parked_producer_cap2`, `loom_spsc_disconnect_wakes_parked_consumer_cap2`) plus simultaneous bidirectional `cap = 2` push/pop (`loom_spsc_bidirectional_dekker_push_pop_cap2`, `preemption_bound = Some(2)`) with zero deadlocks and zero slot data races.
  - **Documented `loom 0.7` Modeling Limits (Phase 6 Real ARM64 Validation Still Required)**:
    1. **`SeqCst` atomic-access downgrade**: `loom 0.7` approximates `Ordering::SeqCst` atomic loads/stores with `AcqRel`-like visibility rules rather than the full C++20 `SC` coherence order, while explicitly modeling `fence(Ordering::SeqCst)` via its global fence clock. Production `ThreadWakeSignal` intentionally uses `Relaxed`/`Release`/`Acquire` atomic operations paired exclusively with `fence(Ordering::SeqCst)` so production code matches what `loom` models.
    2. **No weak-memory load-buffering / out-of-thin-air modeling**: `loom` explores a causal-order subset of C++11 (no speculative `Relaxed` load-buffering cycles or hardware-specific store-buffer/speculation anomalies). Passing `loom 0.7` on x86-64 is therefore necessary but not sufficient for weakly-ordered silicon — **Phase 6 still requires real ARM64 hardware stress/soak validation** of `SpscProducer`/`SpscConsumer`/`ThreadWakeSignal` and `MTVU`/`MTGS`.
  - `1000×` full-ring Dekker stress tests (`mtgs_1000x_full_ring_dekker_stress`, `mtvu_1000x_bidirectional_full_ring_dekker_stress`, `mtvu_abrupt_drop_while_both_rings_saturated_never_deadlocks`) using tight `16`-slot rings: `0` hangs / `0` lost wakeups.
  - Reusable PowerShell soak harness [`scripts/soak_boot.ps1`](../scripts/soak_boot.ps1) (`-Runs 10` supported; smoke-tested `-Runs 2` on `SCPH-39001` Vulkan: `2/2 PASS`, `3.008 s` / `2.935 s`, `non_black_px=54993`).

### 32.2 Steady-State Idle Browser Speed Measurement (`--jit --mtvu --mtgs --vulkan`, Tracing OFF)

Measured on the dev host (`NVIDIA GeForce RTX 5070 Laptop GPU`, Vulkan `1.4.357`, warm `VkPipelineCache` `1,117,563 B`, `--trace-cdvd` OFF) via `--steady-start-vblank` across two `240`-frame windows (`294.912 MHz` real-time EE clock; NTSC `240` frames = `1,180.62M` EE cycles = `4.003 s` RT; PAL `240` frames = `1,415.55M` EE cycles = `4.800 s` RT):

| BIOS                  | Window (`240` frames)         |       Wall | Speed (`EE MHz`) |    RT Ratio |   `MTVU` Wait (`syncs`) | `MTGS` Wait (`syncs`) | `exact_feedback` (`c_ad`) |   `cpu_rb` (`tex_rt`) | `jit_new` (`EE`/`IOP`) |
| --------------------- | ----------------------------- | ---------: | ---------------: | ----------: | ----------------------: | --------------------: | ------------------------: | --------------------: | ---------------------: |
| `scph10000` (NTSC-J)  | VBlank `60 -> 300` (intro)    | `10.530 s` |         `112.12` | **`0.38x`** |   `35.80 ms` (`11,063`) |       `1.66 ms` (`2`) |       `15,854` (`66.1/f`) |     `2,378` (`2,377`) |         `13,645 / 592` |
| `SCPH-39001` (NTSC-U) | VBlank `60 -> 300` (intro)    |  `7.092 s` |         `166.48` | **`0.56x`** |   `39.01 ms` (`12,299`) |   `2,227.74 ms` (`2`) |       `15,842` (`66.0/f`) |     `2,413` (`2,413`) |         `19,905 / 768` |
| `SCPH-70004` (PAL)    | VBlank `60 -> 300` (intro)    |  `7.634 s` |         `185.43` | **`0.63x`** |   `97.10 ms` (`32,290`) |   `3,719.41 ms` (`2`) |       `11,972` (`49.9/f`) |     `2,655` (`2,655`) |         `21,790 / 800` |
| `SCPH-70012` (NTSC-U) | VBlank `60 -> 300` (intro)    |  `7.190 s` |         `164.19` | **`0.56x`** |   `36.45 ms` (`12,391`) |   `2,323.16 ms` (`2`) |       `15,868` (`66.1/f`) |     `2,423` (`2,423`) |         `20,203 / 816` |
| `scph10000` (NTSC-J)  | VBlank `400 -> 640` (Browser) | `14.076 s` |          `83.87` | **`0.28x`** | `530.02 ms` (`143,372`) |       `1.89 ms` (`2`) |         **`0`** (`0.0/f`) | **`3,720`** (`3,720`) |           `6,644 / 88` |
| `SCPH-39001` (NTSC-U) | VBlank `400 -> 640` (Browser) |  `9.019 s` |         `130.90` | **`0.44x`** | `504.39 ms` (`139,926`) |   `2,360.93 ms` (`2`) |         **`0`** (`0.0/f`) | **`3,720`** (`3,720`) |           `9,030 / 98` |
| `SCPH-70004` (PAL)    | VBlank `400 -> 640` (Browser) |  `9.343 s` |         `151.51` | **`0.51x`** | `472.07 ms` (`140,165`) |   `2,426.84 ms` (`2`) |         **`0`** (`0.0/f`) | **`3,720`** (`3,720`) |         `21,008 / 102` |
| `SCPH-70012` (NTSC-U) | VBlank `400 -> 640` (Browser) |  `8.733 s` |         `135.18` | **`0.46x`** | `469.18 ms` (`139,923`) |   `2,276.60 ms` (`2`) |         **`0`** (`0.0/f`) | **`3,720`** (`3,720`) |          `19,594 / 89` |

- **Root-Cause Attribution (Why `2.0B` cycles ran at `0.39x–0.59x` RT)**:
  1. **Dominant GPU bottleneck — `tex_rt` CPU Readbacks (`3,720` in 240 Browser frames = `15.5/frame` on ALL 4 BIOSes, even with `exact_feedback = 0`)**: Every `tex_rt` fallback issues a synchronous GPU->CPU staging readback (`~2.4 ms` each -> `~37 ms/frame` on Thread 3 alone), accounting for `2.28–3.72 s` of blocking `MTGS` drain wait on OSD2 (`39001`/`70004`/`70012`) and capping steady-state Browser below `0.51x` RT. During the intro (`60 -> 300`), `exact_feedback` (`50–66/frame`, 100% `c_ad` destination-alpha blending) compounds with `~10/frame` `tex_rt` readbacks.
  2. **EE-side bottleneck — Ongoing `EeJit` SMC Invalidation Churn (`6,644–21,008` new blocks in 240 settled frames) & `scph10000` Poll Loop**: Dynamic `OSDSYS` DMA/data writes sharing 256 B granules / 4 KB DMAC pages with active code continuously invalidate and recompile blocks. On `scph10000`, `OSDSYS`'s active wait loop (`0x0061_BBDC`) incurs `378.8M` total dispatches (`5.5x` more than OSD2's `67.6M–70.7M`), making Thread 1 slower than Thread 3 (`mtgs_wait = 1.89 ms`).
  3. **Secondary `MTVU` sync churn (`~140,000` syncs = `583/frame`, `469–530 ms`)**: Split 50/50 between `vif1_reg` (`VIF1_STAT`) and `cfc2` (`VPU_STAT`) polls in the Browser loop (`~5%` of total wall time).

### 32.3 `H-CDVD-08` — One-Shot Retail Serial Discriminator (`SLUS_000.01` / `SLPS_000.01`, Observed on Retail BIOSes)

- **Experiment**: Emitted two clean-room synthetic ISOs with zeroed `LSN 0..11` and retail-formatted `BOOT2` filenames matching `ReadKey`'s region serial (`local/test_slus.iso`: `BOOT2 = cdrom0:\SLUS_000.01;1`, `serial=SLUS-00001`; `local/test_slps.iso`: `BOOT2 = cdrom0:\SLPS_000.01;1`, `serial=SLPS-00001`) and executed LLE once on each with `--jit --mtvu --mtgs --vulkan --trace-cdvd --stop-on-guest-boot`.
- **Observed Results (Single Pass — Stopped per Rule)**:
  1. **Confirmed `OSDSYS` `BOOT2` serial gate**: Unlike `TEST.ELF` (which printed ` !!! !!! !!! !!!` and dropped back to the Browser without launching `PS2LOGO`), **both** retail-formatted names passed `OSDSYS`'s `SYSTEM.CNF` check!
  2. **`scph10000.bin` (JPN `ProtoKernel`) + `local/test_slps.iso`**: Read `LSN 16` (`PVD`), `257` (`PATH_L`), `259` (`ROOT`), `261` (`SYSTEM.CNF;1`, sorted after `SLPS_000.01;1` at `LSN 260`), printed `ExecutePs2GameDisk` -> `Program name = cdrom0:\SLPS_000.01;1` -> `# Restart.` -> `# Restart Done.` -> **`# LoadExec 'rom0:PS2LOGO':pc=00200008`** -> `init rpc` -> `OSDSND`, wrote **`REG_W 0x3A (DEC) = 0x53`**, read **`NCMD 0x06 (ReadCd) lsn=0 cnt=12`** (`DMA3_XFER 6,144 words = 24,576 B`, the encrypted PlayStation 2 logo sectors), cleared `REG_W 0x3A (DEC) = 0x00`, and halted fail-fast at `EE PC = 0x0020_7230` (`ee_cycles = 1,923,006,744`) on **`UnimplementedDmaTransfer(ch=2 [GIF], chcr=0x00000145)`** (`GIF` `D2` Chain DMA with `TTE = 1`, bit 6 `0x40`). Did not reach `SLPS_000.01;1` (`LSN 260`).
  3. **`SCPH-39001` (USA `FatDsp`) + `local/test_slus.iso`**: Passed `ReadKey` (`0x004B`, `0x0C03`), read `LSN 16`, `257`, `259`, `261` (`SYSTEM.CNF;1`), printed `ExecutePs2GameDisk` (**no ` !!! !!! !!! !!!` rejection!**) -> `# Restart.` -> `# Restart Done.` -> `1×` `# Restart Without Memory Clear Done.`, and entered `rom0:PS2LOGO` (whose OSD2 load address is `0x0010_0000`) at `ee_cycles = 1,514,707,350` before reading `LSN 0..11` or `LSN 260`. _(Harness note: `--stop-on-guest-boot` stopped prematurely here with `GuestBootReached(entry=0x00100000)` and `DIMENSION MISMATCH (640x224 vs 320x240)` because `SLUS_000.01;1` sorted at `LSN 260 < SYSTEM.CNF LSN 261`, causing the coarse `cdvd.current_lsn() > elf_lba` check to trigger on `SYSTEM.CNF` and mistake OSD2 `PS2LOGO`'s `0x0010_0000` entry for the guest ELF; `--fast-boot` + exact-sector LBA tracking avoids this ambiguity completely.)_
- **Architectural Consequence**: Full retail LLE cold boot (`OSDSYS -> PS2LOGO -> BOOT2`) requires BOTH: (a) a valid retail serial in `SYSTEM.CNF` + `ReadKey`, (b) `DMAC D2` (`GIF`) `TTE = 1` chain transfer support, AND (c) Sony's copyrighted encrypted logo payload in `LSN 0..11` (which clean-room synthetic homebrew ISOs must leave zeroed). Consequently, clean-room synthetic ISO boot requires opt-in `--fast-boot` (`EELOAD` `rom0:OSDSYS` -> `BOOT2` substitution), while full `OSDSYS -> PS2LOGO -> game` LLE validation requires a user-owned retail disc image in gitignored `local/`.

### 32.4 Disassembled Retail `EELOAD` Layout & Opt-In `--fast-boot` (All 4 Local BIOS Families)

- **Clean-Room Disassembly of `rom0:EELOAD` Across All 4 Local BIOSes (Read-Only Inspection)**:
  - **CRT0 Signature (`0x0008_2040..=0x0008_20A0`, identical across all 4 families)**:
    - `0x0008_2040` (`lui $a3, 0x0009`) + `0x0008_2054` (`addiu $a3, $a3, lo`): passes `_args` to `SetupThread`.
    - `0x0008_207C` (`0x2403_003D`, `addiu $v1, $zero, 0x3D`) + `0x0008_2080` (`0x0000_000C`, `syscall` `SetupHeap`).
    - `0x0008_2084` (`jal FlushCache`), `0x0008_2088` (`0x0000_202D`), `0x0008_208C` (`0x4200_0038`, `ei`).
    - `0x0008_2090` (`lui $v0, 0x0009`) + `0x0008_2094` (`addiu $v0, $v0, simm16`) -> `_args_base` (signed 16-bit `addiu`).
    - `0x0008_2098` (`0x8C44_0000`, `lw $a0, 0($v0)` -> `argc`), `0x0008_209C` (`jal main`), `0x0008_20A0` (`0x2445_0004`, `addiu $a1, $v0, 4` -> `char** argv`).
  - **`$a1` (`_args_base + 4`) Layout & Cold-Boot vs Warm-Boot Branch (`main`)**:
    - Confirmed `$a1` is a **`char* argv[]` pointer table** (`struct { u32 argc; u32 argv[16]; u8 payload[256]; }`, where `main` tests `0x2A42_0002` `slti $v0, $s2, 2` and on `argc >= 2` executes `addiu $s1, $s1, 4; lw $a1, 0($s1)` to read `argv[1]`).
    - **Cold-boot requirement (`argc < 2`)**: Only the `argc < 2` branch runs `WaitIopBootEnd` (waiting on and W1C-clearing `SMFLG & 0x0004_0000`, at `0x0008_20C0` on `scph10000` and `0x0008_2170` on OSD2), `SifInitRpc(0)`, and `FlushCache(0)` before calling `LoadElf(*s4_slot)` -> `ExecPS2`. Overwriting `argc = 2` on cold power-on skips `WaitIopBootEnd`/`SifInitRpc(0)` and hangs at `SMFLG = 0x0006_0000` (Attempt #1).
    - **Cold-boot `$s4` pointer table (loaded by `lui $s4, hi; addiu $s4, $s4, simm16` in `main`'s prologue)**:
      - `scph10000` (`0100JC20000117`, `ProtoKernel`): `_args = 0x0008_BE00`, `main = 0x0008_2220`, `$s4 = 0x0008_9500`, `s4[0]` (`0x0008_9500`) -> `0x0008_9580` (`"rom0:OSDSYS\0"`).
      - `SCPH-39001` (`0160AC20020207`, `FatDsp`): `_args = 0x0009_3280`, `main = 0x0008_2388`, `$s4 = 0x0008_FF88`, `s4[1]` (`0x0008_FF8C`) -> `0x0009_0780` (`"rom0:OSDSYS\0"`).
      - `SCPH-70004` (`0200EC20040614`, `SlimDragon` PAL) & `SCPH-70012` (`0200AC20040614`, `SlimDragon` NTSC-U): `_args = 0x0009_3200`, `main = 0x0008_2388`, `$s4 = 0x0008_FF08`, `s4[1]` (`0x0008_FF0C`) -> `0x0009_0700` (`"rom0:OSDSYS\0"`).
- **Opt-In `--fast-boot` Invariant (Default OFF; `crates/ps2-core/src/{bus/mod.rs,ee/interpreter.rs}`, `crates/ps2-jit/src/lib.rs`, `crates/ps2-autotest/src/main.rs`)**:
  - Rejected at CLI startup without `--boot-disc` or without a valid `SYSTEM.CNF` `BOOT2` path, and validated against both BIOS `ROMVER` (must contain `EELOAD`) and the exact 12-word `EELOAD` CRT0 opcode signature + `$s4` `"rom0:OSDSYS\0"` pointer slot when `instr_pc == 0x0008_2080` executes `SYSCALL 0x3D` (`SetupHeap`) — raising a hard `FastBootError` on any unrecognized layout (zero silent fallback).
  - Leaves `argc == 0` untouched, writes the `BOOT2` NUL-terminated string into `_args_base + 0x44`, and repoints only the verified `"rom0:OSDSYS\0"` `$s4` slot -> `_args_base + 0x44` once, keeping the full retail `KERNEL`/`IOP`/`IOPBTCONF`/`CDVDMAN`/`CDVDFSV`/`DMA Ch 3`/`SIF0`/`EELOAD` ELF loader path active.
  - Exact `instr_pc` parity between interpreter and `EeJit` fallback plus fresh `SIF0`-to-`0x0010_0000` JIT execution are covered by unit tests (`eeload_fast_boot_patches_argv_table_once_and_rejects_bad_crt0`, `jit_eeload_fast_boot_matches_interpreter_instr_pc_and_sif0_exec_at_0x00100000`).
  - Replaced coarse `current_lsn() > elf_lba` detection with exact `CdvdController::watch_lsn_range(lba, sectors)` (`watched_lsn_hit()`), preventing `SYSTEM.CNF` reads at higher LSNs from false-triggering `guest_elf_sector_read`.
- **Verified 4-BIOS `--fast-boot` & `.gs.zst` Replay Results (`local/test_homebrew.iso`, `BOOT2 = cdrom0:\TEST.ELF;1`, `lba = 261`, `e_entry = 0x0010_0000`)**:
  - **`SCPH-39001`** (`0160AC20020207`, `_args=0x00093280`, `slot=0x0008FF8C`): `LSN 16 -> 257 -> 259 -> 261` (`DMA3_XFER 512w`), `GuestBootReached(entry=0x00100000, guest_vblanks=2, ee_cycles=53,690,100)`, `wall=0.474 s`, **`BIT-EXACT (320x240, diff_px=0)`** vs `04_sprite_flat.gsp`.
  - **`SCPH-70004`** (`0200EC20040614`, `_args=0x00093200`, `slot=0x0008FF0C`): `LSN 16 -> 257 -> 259 -> 261`, `ee_cycles=57,914,869`, `wall=0.498 s`, **`BIT-EXACT (320x240, diff_px=0)`**.
  - **`SCPH-70012`** (`0200AC20040614`, `_args=0x00093200`, `slot=0x0008FF0C`): `LSN 16 -> 257 -> 259 -> 261`, `ee_cycles=53,690,100`, `wall=0.466 s`, **`BIT-EXACT (320x240, diff_px=0)`**.
  - **`scph10000`** (`0100JC20000117`, `_args=0x0008BE00`, `slot=0x00089500`, prints `# Loader 'cdrom0:\TEST.ELF;1':pc=00100000`): `LSN 16 -> 257 -> 259 -> 261`, `ee_cycles=48,770,850`, `wall=0.458 s`, **`BIT-EXACT (320x240, diff_px=0)`** (`ProtoKernel` `IOPBTCONF` already binds `cdrom0:` before `EELOAD` `LoadElf`).
  - **End-to-End `.gs.zst` Replay (`local/fastboot_39001.gs.zst`, `ps2-gs-runner --replay-gs --backend vulkan --diff-sw --tolerance 0`)**: **`76,800/76,800 (100.0000%)` exact (`pm1=0, gt1=0, max_channel_delta=0`)** across both active frames (frames `9` Even & `10` Odd, `crc=0xBF6CFD34`, `transfers=5`, `vsyncs=11`).
  - **Default `--boot-disc` (without `--fast-boot`)**: Unchanged — `SCPH-39001` boots unmodified `rom0:OSDSYS` (`640x224`, `non_black_px=54,993`, `gs_writes=381,612` at 30 VBlanks).

---

## 33. Phase 4 Step 4b.3 — Unconfirmed Hardware Assumptions (`H-DMAC-GIF-TTE-01`)

- **`H-DMAC-GIF-TTE-01` (`GUESS` — hardware unconfirmed; matches `Play!` BSD-2 only)**:
  - **Primary-source conflict (`FETCHED`)**:
    - `local/ps2tek/index.html` (`#dmacio` L1559, `#dmacchainmode` L1706–1709): states generically that `Dn_CHCR.TTE == 1` in source-chain mode transfers DMAtag bits `64..127` before `QWC`, without noting a channel-2 (`GIF`) exception.
    - `Play!` (`BSD-2-Clause`, commit `1f272327`, `Source/ee/Dmac_Channel.cpp` L360–366 & `Source/ee/GIF.cpp` L494–498): `CGIF::ReceiveDMA` explicitly ignores the tag (`if (tagIncluded) { address += 0x10; size -= 1; }`), transferring `0` bytes of the DMAtag to `GIF` `PATH3` (which consumes strictly 128-bit QWCs, unlike 32-bit `VIF0`/`VIF1` streams).
    - `ps2sdk` (`AFL-2.0`, `ee/dma/src/dma.c` L171/L211): only sets `DMA_FLAG_TRANSFERTAG` when explicitly requested; standard GIF packet builders emit 128-bit GIFtags.
  - **Frozen pre-registered prediction**: Recorded in `docs/GS_GUESSES.md` before modifying `crates/ps2-core/src/bus/dmac.rs` (predicting `D2` `CHCR = 0x0000_0145` ignores bits `64..127` and delivers only the `QWC` quadwords, awaiting black-box PCSX2/hardware confirmation).

---

## 34. Phase 4 Step 4b.4 — Remaining `tex_rt` Readback Buckets, `vkQueueSubmit`/`vkWaitForFences` Split, & EE `0x0008_1F00` / `0x0061_BBE0` Diagnostics

### 34.1 Exact Remaining `tex_rt` Readback Breakdown (`SCPH-39001`, Settled `VBlank 400..405`)

Captured via `RUST_LOG=ps2_gs::tex_rt=debug ps2-autotest --bench-browser --boot-bios SCPH-39001 --steady-start-vblank 400 --stop-after-pcrtc-vblanks 405 --jit --mtvu --mtgs --vulkan` (`5` frames -> `53` readbacks = `33 fmt + 20 dim`, matching the 240-frame settled window `2,520 = 1,560 fmt [6.5/f] + 960 dim [4.0/f]` with `0` `subpage`/`diff_fbp`/`bw`/`partial`):

| Bucket | Reason | `fb_psm -> tex_fmt` | `fbp` / `tbp` / `dst_fbp` | `fbw`/`tbw` | Prim (`fst`, `mxl`/`lvl`, `bilinear`) | `rt_dims` -> `mip_dims` | `CLAMP` (`wms`/`wmt`, `min`/`max`) | `uv_bounds` (`u`, `v`) | Rate (`5f` / `240f` / per-frame) | Root Cause |
|:---|:---|:---|:---|---:|:---|:---|:---|:---|---:|:---|
| **F1** | `FmtMismatch` | `Psmct32 -> Psmct24` | `fbp=0,70` (`tbp=0`) or `fbp=70` (`tbp=2240`) -> `dst=210` | `10` / `10` | `Sprite` (`fst=true`, `0/0`, `bilinear=true`) | `640×224` -> `1024×256` | `REPEAT`/`REPEAT` (`0/0`, `0/0/0/0`) | `(0..=640, 0..=224)` | `8` / `360` (`1.5/f`) | `Psmct32` RT sampled as `Psmct24` (identical 64×32 swizzle; differs only in `TEXA` alpha expansion); on even frames `tbp=0` full `1024×256` `level_mask` (`80` pages) also spills into adjacent `fbp=70` (`+70` pages) causing `2` readbacks vs `1` on odd frames (`(2+1)/2 = 1.5/f`). |
| **F2** | `FmtMismatch` | `Psmct32 -> Psmct24` | `fbp=0` (`tbp=0`) or `fbp=70` (`tbp=2240`) -> `dst=280` | `10` / `10` | `Sprite` (`fst=true`, `0/0`, `bilinear=true`) | `640×224` -> `1024×256` | `REPEAT`/`REPEAT` (`0/0`, `0/0/0/0`) | `(0..=641, 0..=224)` | `25` / `1,200` (`5.0/f`) | 5-pass `OSDSYS` horizontal bloom/glow sampling `Psmct32` RT as `Psmct24`, shifting right-edge bilinear tap to `u = 640..=641` (`1–2` texels past `rt_w=640`, wrapping in eDRAM onto column `0` of next page row `(0, v+32)` / sibling `fbp+70`). |
| **D1** | `DimExceedsRt` | `Psmct32 -> Psmct32` | `fbp=210,280` (`tbp=6720`) and `fbp=280` (`tbp=8960`) -> `dst=0/70` | `10` / `10` | `Sprite` (`fst=true`, `0/0`, `bilinear=true`) | `640×224` -> `1024×256` | `CLAMP`/`CLAMP` (`1/1`, `0/0/0/0`) | `(0..=640, 0..=224)` | `20` / `960` (`4.0/f`) | Full-screen `640×224` bilinear blit whose upper bilinear tap hits `u1=640 == rt_w` and `v1=224 == rt_h` (failing `hi < rt_dim`); on `tbp=6720`, falling back to full `80`-page `level_mask` resolves both `fbp=210` and adjacent `fbp=280` (`2` rb), plus `2` draws on `tbp=8960` (`2+2 = 4.0/f`). |

- **Total reconciliation:** `F1 (360) + F2 (1,200) = 1,560 fmt (6.5/f)`; `D1 = 960 dim (4.0/f)`; `1,560 + 960 = 2,520` (`100.0%` of settled Browser `tex_rt` readbacks across all 4 BIOSes). Offline intro replay `local/osdsys_39001.gs.zst` (`227` `tex_rt` readbacks) exhibits the exact same two patterns (`Psmct32 -> Psmct24` and `640×224` bilinear `uv_bounds = (0..=640, 0..=224)` on `1024×512`/`1024×256` textures).

### 34.2 Vulkan Submit Attribution & Pending Tier A Verification

- **Measured developer-machine (`8945HX` + `RTX 5070 Laptop`, Vulkan `1.4.357`) pre-4b.5 decomposition (not "OSD2 is WDDM-bound"):**
  - `bench_synth.gs.zst` (`cpu_rb=0`, `58.20` submits/f): **submit overhead dominated** — `vkQueueSubmit` (`0.712 ms/f`, `12.2 us/sub`) + `vkWaitForFences` (`2.772 ms/f`, `47.6 us/sub`) = **`3.484 ms/f`** (`82.7%` of `4.211 ms` `P50`) vs `gpu_ts = 0.656 ms/f`, driven by `5,370` mid-frame `flush` submits from `rt_copy`/`shuffle` self-sampling hazards.
  - `SCPH-39001` idle Browser (`25.50` submits/f, `2,520` `tex_rt` readbacks): `vkQueueSubmit` (`124.8 ms`, `0.520 ms/f`) + `vkWaitForFences` (`657.2 ms`, `2.738 ms/f`) = **`782.0 ms` (`21.6%` of `3,623.5 ms` `T3_vulkan`)** vs `gpu_ts = 182.9 ms` (`0.762 ms/f`); the remaining **`~78%` (`~2.84 s`, `78.4%`) was `tex_rt` CPU swizzle/unswizzle decode** inside `resolve_color_target_to_edram_inner` + `prepare_from_edram`.
- **Pending Tier A verification:** The strictly BIOS-free Tier A (`i7-8750H` + `GTX 1050 Ti`) run of `ps2-gs-runner --bench-replay` on synthetic `bench_synth.gs.zst` remains pending manual verification before tagging `phase4-done` (keeping BIOS-derived `osdsys_39001.gs.zst` strictly on the developer machine).

### 34.3 EE `0x0008_1F00` Sub-Granule SMC Sharing & `scph10000` `0x0061_BBE0` Poll Loop

- **Kernel IRQ stack vs trampoline false SMC sharing (`0x0008_1F00..=0x0008_1FFF`):** After unifying `SMC_GRANULE_SHIFT = 8` (`256` B) across `Bus`, `DMAC`, and `EeJit` (`ae52f9a`), `99%+` of remaining Browser `EeJit` invalidations (`smc_fm = 947–958` over 240 frames on all 4 BIOSes) originate from a single 256-byte granule: EE kernel IRQ stack pushes (`0x0008_1F70..=0x0008_1FB4`) share `0x0008_1F00..=0x0008_1FFF` with the kernel exception/IRQ trampoline (`0x0008_1FE0..=0x0008_1FF8`), causing repeated unnecessary invalidation and recompilation even though written bytes never overlap compiled instruction bytes.
- **`scph10000` `OSDSYS` tight MMIO poll loop (`0x0061_BBDC..=0x0061_BBE4`):** On `ProtoKernel` (`scph10000.bin`), settled Browser spends `11.64 s` (`93.1%` of `12.501 s` wall, `0.32x` RT, `mtgs_wait = 0.2 ms`) executing a tight active wait loop around `0x0061_BBE0`, generating `~5.5x` more JIT block dispatches than OSD2 (`378M+` vs `~70M`). Cycle-exact idle-poll fast-forward on whitelisted event-driven registers (`INTC_STAT`, `DMAC CHCR`, `GS_CSR`) directly targets this hot loop without altering `COP0.Count` or hardware event timing.

### 34.4 Step 4b.5 Closure Outcomes (`7de1937..893e190`)

- **Submit batching (`7de1937`):** Collapsed `bench_synth.gs.zst` from `58.20 -> 1.00` submit/f (`cpu_rb=0`, `cpu_submit P50 4.211 -> 1.122 ms`, `P99 6.141 -> 1.661 ms`) and Browser from `25.50–28.47 -> 3.00` submits/f (`0` `flush` submits).
- **`tex_rt` `F1`/`F2`/`D1` GPU fast-copy (`d3118fb`):** Eliminated `100%` of `F1`/`F2` `FmtMismatch` (`1,560 -> 0`) via shader-side `PSMCT24` `TEXA` expansion (`AEM` + `TA0`, ignoring `TA1`) and `50%` of `D1` `DimExceedsRt` (`960 -> 480`, `osdsys_39001.gs.zst` `227 -> 1`) via bounded `64×32` page-wrapped RT copies, lifting all OSD2 BIOSes to `1.61x–1.73x` RT (`mtgs_wait = 0.0%`).
- **Idle-poll fast-forward (`24b6804`):** Fast-forwarded `948.2M` idle-poll cycles on `scph10000` (`ee_exec 11.64 s -> 2.19 s`, `0.32x -> 1.35x` RT) with 100% bit-exact 30-VBlank parity against `--no-idle-skip` and `COP0.PCCR.CTE` disable protection.
- **Exact-range SMC filtering (`893e190`):** Eliminated `100%` of false `0x0008_1F00` invalidations (`smc_fm: 947–958 -> 0` on 4/4 BIOSes, absorbing `5,719–12,381` non-overlapping same-granule hits) while preserving MIPS alignment masks and delay-slot invalidation.

---

## 35. Retail Disc LLE Boot Check (`ReadKey` Serial Fix & *Persona 4* USA / PAL / JPN Traces)

- **`PendingNcmd::ReadKey` (`H-CDVD-07`) Fix (`crates/ps2-cdvd/src/{iso9660.rs,controller.rs}`):**
  - Previously, `N-cmd 0x0C` (`ReadKey`) encoded `(default_region_serial_prefix(bios_region), 1)` (`SLUS-00001`/`SLPS-00001`/`SLES-00001`), which caused `OSDSYS`'s `ExecutePs2GameDisk` disc-key cross-check to reject retail discs with ` !!! !!! !!! !!!` and restart to the Browser before launching `rom0:PS2LOGO`.
  - `CdvdController::attach_disc` now parses `SYSTEM.CNF;1` (`PVD` + root lookup only, zero full-ELF scan) and encodes the mounted disc's actual `(prefix, serial_num)` into the `ReadKey` registers (`0x20..=0x24`, `0x34`), falling back to `(default_region_serial_prefix, 1)` only when absent (unit-tested on `SLUS-21782`, `SLPM-66978`, `SLES-55474`, and fallback/eject).
- **Unmodified LLE `--boot-disc` Results (`--jit --mtvu --mtgs --vulkan --trace-cdvd --max-cycles 4000000000`, NO `--fast-boot`, gitignored `local/games/`):**
  1. **`SLUS-21782` (USA, `SCPH-39001`, `BOOT2=cdrom0:\SLUS_217.82;1`, `ELF lba=1757086, e_entry=0x00100008, CRC32=0xB2E0C1F3`):**
     - Cleared `OSDSYS` `ExecutePs2GameDisk` (zero ` !!! !!! !!! !!!`), launched `rom0:PS2LOGO`, wrote `REG_W 0x3A (DEC) = 0x53`, read `NCMD 0x06 (ReadCd) lsn=0 cnt=12` (`24,576 B`), cleared `DEC = 0x00`, and submitted **`9` `DMAC D2 (GIF) TTE=1` tags** (`tadr=0x00130400/0x001304C0/0x00130540/0x00166F00/0x00167040`, `id=1 qwc=11/19/2` & `id=7 qwc=0`), **all `9/9` with `upper64 = 0x0000000000000000`** (confirming `H-DMAC-GIF-TTE-01` did not drop non-zero GIF data).
     - **Guest ELF `0x0010_0008` NOT reached** (stopped at `MaxCyclesReached(4000000000)`, `EE PC = 0x0011FF48`, `non_black_px = 0`, `wall = 103.133 s`).
     - **Next blocker identified:** `ps2-cdvd` latches `CDVDreg_DEC` (`0x3A = 0x53`) without decrypting `LSN 0..11` logo sectors, and `PS2LOGO` entered a tight `33,554,692`-iteration `VIF1_STAT` (`& 0x0100`) polling loop (`MTVU vif1_reg = 33,554,692`, `wait = 74.99 s`).
  2. **`SLES-55474` (PAL, `SCPH-70004`, `BOOT2=cdrom0:\SLES_554.74;1`, `ELF lba=622, e_entry=0x00100008, CRC32=0xCD13D8A7`):**
     - Cleared `OSDSYS` `ExecutePs2GameDisk` (zero ` !!! !!! !!! !!!`), launched `rom0:PS2LOGO`, wrote `DEC = 0x53`, read `LSN 0..11` (`24,576 B`), cleared `DEC = 0x00`, rejected the undecrypted logo payload (`0` `D2 TTE=1` tags), executed `# Restart.` back into `OSDSYS` Browser (`non_black_px = 124,312`, `642` VBlanks, `wall = 8.987 s`, `EE PC = 0x00081FC0`).
     - **Guest ELF `0x0010_0008` NOT reached** (blocked on unimplemented `CDVDreg_DEC` `0x3A` sector decryption).
  3. **`SLPM-66978` (JPN, `scph10000`, `BOOT2=cdrom0:\SLPM_669.78;1`, `ELF lba=627, e_entry=0x00100008, CRC32=0x1A42D5DE`):**
     - Cleared `OSDSYS` `ExecutePs2GameDisk` (`Program name = cdrom0:\SLPM_669.78;1`, zero ` !!! !!! !!! !!!`), printed `# LoadExec 'rom0:PS2LOGO':pc=00200008` -> `init rpc` -> `OSDSND`, wrote `DEC = 0x53`, read `LSN 0..11` (`24,576 B`), cleared `DEC = 0x00`, and submitted **`10` `DMAC D2 (GIF) TTE=1` tags** (`tadr=0x0022D760/0x0022D820/0x0022D8A0/0x00264260/0x002643A0`, `id=1 qwc=11/19/2` & `id=7 qwc=0`), **all `10/10` with `upper64 = 0x0000000000000000`**.
     - **Guest ELF `0x0010_0008` NOT reached** (stopped at `MaxCyclesReached(4000000000)`, `EE PC = 0x002071F8` polling `lw $v0, 0($s0); andi $v0, 0x0100; bne $v0, $zero, 0x002071A8`, `MTVU vif1_reg = 33,554,693`, `non_black_px = 0`, `wall = 103.323 s`).
     - **Next blocker identified:** Same pair as USA (`CDVDreg_DEC` logo decryption + `PS2LOGO` `D2_CHCR`/`VIF1_STAT` spin).

---

## 36. Clean-Room `CDVDreg_DEC` (`0x1F40_203A`) Sector Decryption & Retail *Persona 4* LLE Breakthrough

### 36.1 Pre-Implementation `LSN 0..11` Entropy Check (`local/games/*.iso`, Read-Only)

Verified all three user-owned *Persona 4* ISOs in gitignored `local/games/` contain valid non-zero encrypted PlayStation 2 logo sectors across `LSN 0..11` (`24,576` bytes; zero raw bytes logged or stored):

| Disc Image (gitignored `local/games/`) | Serial | Non-Zero Bytes (`LSN 0..11`) | Shannon Entropy |
|:---|:---|---:|---:|
| `Shin Megami Tensei - Persona 4 (USA).iso` | `SLUS-21782` | `24,567 / 24,576` (`99.96%`) | `2.1269 bits/byte` |
| `Persona 4 (Europe).iso` | `SLES-55474` | `24,570 / 24,576` (`99.98%`) | `2.2428 bits/byte` |
| `Persona 4 (Japan).iso` | `SLPM-66978` | `24,568 / 24,576` (`99.97%`) | `2.1269 bits/byte` |

### 36.2 Clean-Room Primary-Source Specification (`FETCHED`, `ps2sdk` `AFL-2.0`)

- **Primary source audit:** `local/ps2tek/index.html` only enumerates CDVD registers through `0x1F40_2018` plus export `24h sceCdDecSet` (no algorithm); `Play!` (`jpd002/Play-`, `BSD-2-Clause`, commit `1f272327`) HLEs `CDVDMAN` and does not implement `CDVDreg_DEC`. Full hardware register layout and inverse transform are `FETCHED` from `ps2dev/ps2sdk` (`AFL-2.0`, commit `b04e8973c8a9839d0653d87a8d30cc67fd3c3f05`):
  - `common/include/dev5_mmio_hwport.h` (L57, L77–79): identifies `m_dev5_reg_024` (offset `0x24`, ReadKey block 0 byte 4, used as XOR key when enabled), `m_dev5_reg_039` (`CDVDreg_KEYXOR`), and `m_dev5_reg_03A` (`CDVDreg_DEC`).
  - `common/include/libcdvd-common.h` (L712–720) & `iop/cdvd/cdvdman/src/cdvdman.c` (L8468–8475, `sceCdDecSet`): writes `((shiftval & 7) << 4) | ((!!enable_xor) << 1) | (!!enable_shift)` to offset `0x3A`. Writing `0x00` disables decryption; `PS2LOGO`'s `0x53` encodes `shiftval = 5`, `enable_xor = 1` (bit 1), `enable_shift = 1` (bit 0).
  - `iop/cdvd/cdvdman/src/cdvdman.c` (L6666–6705 & L6877–6880, `cdvdman_syncdec`): reverses hardware `DEC` on an entire DMA-transferred sector buffer (including DVD/CD sector headers) by rotating each byte left by `shiftval & 7` when bit 0 is set and then XORing with `key_byte_4 ^ key_xor` when bit 1 is set (`rotate_left(shift) ^ key`). Because `cdvdman_syncdec` is the exact mathematical inverse of hardware `DEC`, hardware forward transformation order is uniquely determined:
    1. If `(dec_ctrl & 0x02) != 0`: `byte ^= key_bytes[4] ^ key_xor`.
    2. If `(dec_ctrl & 0x01) != 0`: `byte = byte.rotate_right(u32::from((dec_ctrl >> 4) & 7))`.
- **Implementation (`crates/ps2-cdvd/src/controller.rs`):** Applied in-place inside `refill_stream_chunk()` strictly guarded by `if (self.dec_ctrl & 0x03) != 0` (zero-overhead passthrough when `DEC == 0`); `eject_disc()` clears `dec_ctrl`, `key_bytes`, `key_state`, and `key_xor`. Covered by unit tests for `DEC = 0x00` passthrough, `DEC = 0x53`, individual bit-0/bit-1 modes, `cdvdman_syncdec` exact round-trip across all 8 shift amounts, and reset on `DEC = 0x00` / eject.

### 36.3 Post-`DEC` Retail *Persona 4* LLE Results & Independent `MTVU` / `Vulkan` / `CDVD` Diagnostics

1. **Unmodified LLE `--boot-disc` (`--jit --mtvu --mtgs --vulkan --trace-cdvd --stop-after-guest-vblanks 10 --max-cycles 4000000000`, NO `--fast-boot`):**
   - **`SLES-55474` (PAL, `SCPH-70004`):** **Decryption verified on PAL!** Previously rejected undecrypted `LSN 0..11` with `0` `D2 TTE=1` tags and `# Restart.` to Browser; now accepts the decrypted logo and submits **`9` `DMAC D2 (GIF) TTE=1` tags** (`tadr=0x00130E00/0x00130EC0/0x00167900/0x00167A40/0x00130F40`, `id=1 qwc=11/19/2` & `id=7 qwc=0`, `9/9` `upper64 = 0`), then hits the same `--mtvu` `PS2LOGO` stall (`MTVU vif1_reg = 33,554,651`, `wait = 80.933 s`, `MaxCyclesReached(4000000000)`, `EE PC = 0x0012088C`, `non_black_px = 0`, `pcrtc_vblanks = 642`, `wall = 108.224 s`; `0x0010_0008` not reached).
   - **`SLUS-21782` (USA, `SCPH-39001`):** Accepts decrypted logo, submits **`9` `D2 TTE=1` tags** (`9/9` `upper64 = 0`), hits `--mtvu` stall (`MTVU vif1_reg = 33,554,692`, `wait = 87.701 s`, `MaxCyclesReached(4000000000)`, `EE PC = 0x0011FF48`, `non_black_px = 0`, `pcrtc_vblanks = 770`, `wall = 117.948 s`; `0x0010_0008` not reached).
   - **`SLPM-66978` (JPN, `scph10000`):** Accepts decrypted logo, submits **`10` `D2 TTE=1` tags** (`10/10` `upper64 = 0`), hits `--mtvu` stall (`MTVU vif1_reg = 33,554,693`, `wait = 73.456 s`, `MaxCyclesReached(4000000000)`, `EE PC = 0x002071F8`, `non_black_px = 0`, `pcrtc_vblanks = 780`, `wall = 103.949 s`; `0x0010_0008` not reached).
2. **`rom0:PS2LOGO` Spin-PC Disassembly (`SCPH-39001` & `scph10000`) & Root Cause of `--mtvu` Stall:**
   - Disassembling uncompressed `rom0:PS2LOGO` shows `SCPH-39001` `0x0011_FEB8..0x0012_004C` (and `scph10000` `0x0020_60C0..0x0020_624C`) is `sceGsSyncPath(0, 0)`, containing 5 consecutive `0x0100_0000` (`16,777,216`)-iteration timeout loops polling `D1_CHCR & 0x0100`, **`D2_CHCR & 0x0100` (`0x0011_FF48`)**, **`VIF1_STAT & 0x1F00_0003` (`FQC[28:24] | VPS[1:0]`, source of the `2 × 16,777,216 = 33.55M` `MTVU vif1_reg` syncs)**, `CFC2 $29 (VPU_STAT) & 0x0100`, and `GIF_STAT & 0x0C00`. `scph10000` `0x0020_71F8` is `sceDmaSend` waiting for `Dn_CHCR.STR` (`0($s0) & 0x0100`) to clear on `D2`.
   - **Diagnosed pre-existing `MTVU` deadlock (outside Step 1 scope):** In `crates/ps2-core/src/bus/mod.rs` (`encode_mtvu_gif_flags`), `GIF_FLAG_PATH3_BUSY` is OR'd with `dmac.is_channel_active(dmac_ch::GIF)` even when `gif.m3p_vif1 == true` masks `PATH3` and `gif.is_path3_busy() == false`. When `PS2LOGO` activates `D2` (`PATH3`) while `VIF1` holds `MSKPATH3(1)` and issues `FLUSHA`/`DIRECT`, `D2` waits for `VIF1` `MSKPATH3(0)` while `MTVU` Thread 2 stalls forever in `VGW` seeing `GIF_FLAG_PATH3_BUSY == 1` (and every `VIF1_STAT` poll triggers a hard `MtvuCmd::Sync` because `!snap.vif1.is_waiting_on_gif()` is false).
3. **Diagnostic Non-`MTVU` Probes on `SLUS-21782` (USA, `SCPH-39001`) — Retail `0x0010_0008` Reached!**
   - **Non-`MTVU` + Vulkan (`--jit --mtgs --vulkan`):** Instantly clears the `PS2LOGO` `D2`/`VIF1` deadlock (`300+` `D2 TTE=1` tags at `~10 us/tag`), then exposes a pre-existing Vulkan batch bug (`crates/ps2-gs/src/vulkan/mod.rs:2683`, `framebuffers[&fb_key]` panic `"no entry found for key"`): `record_pending_batch_inner` calls `ensure_framebuffer(fbp, zbp)` inside the target-resize loop (`L2430`), so when a later draw in the same batch resizes a shared `fbp` or `zbp`, `invalidate_framebuffers_for_view` deletes the earlier draw's framebuffer without recreating it.
   - **Non-`MTVU` + SW GS (`--jit --mtgs`):** **Completes `PS2LOGO` cleanly (`6,102` `D2 TTE=1` tags, `100%` `upper64 = 0`, `non_black_px = 3,357–3,688` at `640×256`) and boots into retail `SLUS_217.82` at `e_entry = 0x0010_0008`** (`Stop reason: GuestBootReached(entry=0x00100008, guest_vblanks=5, ee_cycles=3600469350)`, `pcrtc_vblanks = 688`, `wall = 60.022 s`).
   - **First post-`0x0010_0008` `SLUS_217.82` blocker (`--stop-after-guest-vblanks 180`):** `9` VBlanks into guest execution (`ee_cycles = 3,644,698,368`, `pcrtc_vblanks = 697`, before the game renders its first frame — hence no `local/p4_usa_intro.gs.zst` captured yet), `SLUS_217.82`'s `IOPRP` `CDVDMAN` fails fast at `IOP PC = 0x0002_6718` on `UnimplementedIopRegister(paddr=0x1F402013, width=1, is_write=false)` (`lbu` masked `& 0x0F`, `m_dev5_reg_013` in `ps2sdk`).

---

## 37. Retail LLE Unblockers (`MTVU` `MSKPATH3`, Vulkan `ensure_framebuffer`, `CDVD 0x1F40_2013`) & 3-Region *Persona 4* Boot Milestone

### 37.1 Clean-Room `CDVD 0x1F40_2013` (`m_dev5_reg_013`) Specification (`FETCHED`, `ps2sdk` `AFL-2.0`)

- **Primary source (`FETCHED`, `ps2dev/ps2sdk` `AFL-2.0`, commit `b04e8973c8a9839d0653d87a8d30cc67fd3c3f05`):**
  - `common/include/dev5_mmio_hwport.h` (L40): declares read-only `vu8 m_dev5_reg_013;` at `0xBF40_2013`.
  - `iop/cdvd/cdvdman/src/cdvdman.c` (`cdvdman_intr_cb` L3973–4011 & `cdvdman_speedctl` L6450–6470): on every CDVD interrupt callback, `CDVDMAN` reads `m_dev5_reg_013 & 0x0F`. If zero, no error-recovery spindle step-down retry (`dec mode 0x01`) is attempted; if non-zero (`1..=5`), on a read/timeout error (`SCECdErREAD` or timed-out `SCECdErABRT`), `CDVDMAN` retries using `spindlctrl = (reg_013 & 0x0F) + 13` (`0x0E..=0x12`). `ps2sdk` never writes `0x1F40_2013`.
- **Implementation (`crates/ps2-cdvd/src/controller.rs`):** `read_reg(0x13)` returns `0x00` (healthy drive / no step-down retry needed), while `write_reg(0x13, _)` remains fail-fast `UnimplementedRegister`. Covered by unit test `cdvd_reg_013_read_returns_zero_and_write_fails_fast`.

### 37.2 `MTVU` `MSKPATH3` Deadlock & Vulkan `ensure_framebuffer` Post-Resize Fixes

- **`MTVU` `GIF_FLAG_PATH3_BUSY` / `GIF_FLAG_PATH3_ACTIVE` (`crates/ps2-core/src/{gif/mod.rs,mtvu.rs,bus/mod.rs}`):** Separated `GIF_FLAG_PATH3_ACTIVE` (`gif.active_path == Some(GifPath::Path3)`, gating `VIF1 DIRECT`) from `GIF_FLAG_PATH3_BUSY` (gating `VIF1 FLUSHA`), and gated queued/DMA `PATH3` busy status by `!gif.is_path3_masked()` (`!m3r && !m3p_vif1`) in both `GifUnit::is_any_path_busy()` and `Bus::encode_mtvu_gif_flags`, plus woke `DmacTick` when `D2` (`GIF`) is active in `poll_mtvu_nonblocking`. Covered by regression test `mtvu_mskpath3_with_active_d2_and_vif1_flusha_direct_does_not_deadlock`.
- **Vulkan `ensure_framebuffer` post-resize pass (`crates/ps2-gs/src/vulkan/mod.rs`):** Split `record_pending_batch_inner` Pass 1 so `ensure_framebuffer(fbp, zbp)` runs in Pass 1b *after* all `ensure_color_target` / `ensure_depth_target` resizes (and their `invalidate_framebuffers_for_view` removals) complete. Covered by headless Vulkan unit test `shared_zbp_mid_batch_resize_recreates_earlier_framebuffer_without_panic`.

### 37.3 3-Region *Persona 4* Unmodified LLE `--boot-disc` Milestone (`--jit --mtvu --mtgs --vulkan --trace-cdvd --max-cycles 4000000000`, NO `--fast-boot`)

All three retail *Persona 4* regions in gitignored `local/games/` now clear `OSDSYS` -> `CDVDreg_DEC` (`0x53`) -> `PS2LOGO` -> guest ELF `e_entry = 0x0010_0008` -> `IOPRP300.IMG` reboot -> real *Persona 4* game engine execution under full 3-thread `JIT + MTVU + MTGS-Vulkan` with `0` panics and `0` unimplemented registers:

| Disc (`local/games/`) | BIOS | `D2 TTE=1` (`upper64=0`) | `MTVU vif1_reg` / Wait | Guest Engine PC (`4.0B` cyc) | PCRTC State & Wall |
|:---|:---|---:|:---|:---|:---|
| `Persona 4 (USA).iso` (`SLUS-21782`) | `SCPH-39001` | `6,102` (`100%` zero) | `257` / `4.223 ms` (down from `33.55M` / `87.7 s`) | `0x0045_6160` (`50,470` EE / `54,921` IOP blocks, `2` IOP resets) | `EN1=true, EN2=true, 640×223, non_black_px=0, vblanks=770, wall=22.204 s` |
| `Persona 4 (Europe).iso` (`SLES-55474`) | `SCPH-70004` | `5,414` (`100%` zero) | `219` / `3.142 ms` (down from `33.55M` / `80.9 s`) | `0x0046_9DC0` (`53,131` EE / `54,793` IOP blocks, `2` IOP resets) | `EN1=true, EN2=true, 640×255, non_black_px=0, vblanks=642, wall=19.727 s` |
| `Persona 4 (Japan).iso` (`SLPM-66978`) | `scph10000` | `6,102` (`100%` zero) | `258` / `3.377 ms` (down from `33.55M` / `73.5 s`) | `0x0046_0884` (`44,500` EE / `36,747` IOP blocks, `1` IOP reset) | `EN1=true, EN2=true, 640×223, non_black_px=0, vblanks=780, wall=20.953 s` |

- **Post-`4.0B` diagnostic check (USA `SLUS-21782`, `--max-cycles 7000000000`, `wall = 26.054 s`, `pcrtc_vblanks = 1,380`):** `gs_writes` stayed at `2,580,464` (`non_black_px = 0`, no guest frames rendered yet — hence no `local/p4_usa_intro.gs.zst` captured yet), with EE polling a game-side state value (`lw $a0, 12($s2); beq $a0, 4 / 3` at `0x0046_8D38`, same loop as JPN `0x0046_0884`) while IOP executes `0x0000_C26C` (likely `SIF`/CRI/SPU2/PAD/MC init wait; stopped cleanly here to keep Commit 0 focused).

---

## 38. Phase 4 Step 4d: Bidirectional Vulkan Depth Sync & LunarG `1.4.363.0` Sync Validation

### 38.1 Split Color/Depth `VramPageTable`, Guardrails #1–#3, & `OSDSYS` Zero-Page Discovery

- **Split page tracking (`crates/ps2-gs/src/vulkan/tex_cache.rs`, `target.rs`, `mod.rs`):** Separated color (`cpu_dirty`/`gpu_dirty`/`owner_fbp`/`coherent_fbp`) and depth (`depth_cpu_dirty`/`depth_gpu_dirty`/`owner_zbp`/`coherent_zbp`/`active_z_psm`) coherence states plus `non_depth_written_mask` on `VramPageTable` and `non_zero_pages` / `has_upper8_z` on `DepthTarget`.
- **Guardrail #1 (Z-clear-via-color-alias `vkCmdClearDepthStencilImage`):** Constant-color `SCISSOR`-clipped full-target page-aligned `Sprite` draws targeting `FRAME.FBP == ZBP` (`PSMCT32/24/16/16S -> PSMZ32/24/16/16S`) clear `DepthTarget` directly on GPU (`depth_clear_fast_paths`), clearing stale `ColorTarget` ownership (`clear_color_ownership_on_depth_clear`) while preserving `[31:24]` (`PSMT8H`) on 24-bit clears.
- **Guardrail #2 (`PSMT8H`/`PSMT4HL`/`PSMT4HH` isolation & partial-page `TRXDIR=0` safety):** Upper-8-only accesses never dirty or read back `PSMZ24` depth targets (`cpu_rb == 0`); conversely, `TRXDIR=0` depth/color writes overlapping `[23:0]` of a GPU-dirty `DepthTarget` resolve `DepthTarget -> edram` *before* `TransferState::start_trxdir` so untouched pixels on the same `8 KiB` page survive.
- **Guardrail #3 (`DepthTarget` creation/resize preservation):** Creating or growing a `DepthTarget` clears its newly allocated `D32_SFLOAT` image to `0.0` without clearing `depth_cpu_dirty`, ensuring pre-existing `TRXDIR=0` depth tiles (including newly covered rows after growth, e.g., `64×32 -> 64×64`) upload cleanly before any draw reads or writes them.
- **Retail `OSDSYS` (`osdsys_39001.gs.zst`) finding:** `OSDSYS` clears `ZBP=140` (`640×224`, immediately adjacent to `FBP=70` pages `70..140`) to `Z=0` in `PSMZ32`, switches to `PSMZ24` for 3D rendering, and runs `640×224` bilinear blur passes on `FBP=70` whose `y = 223.5` tap spills 1 scanline into `sibling_fbp = 140`. Tracking `DepthTarget::{non_zero_pages, has_upper8_z}` and `VramPageTable::non_depth_written_mask` enables both (a) mathematically lossless in-place `PSMZ32 <-> PSMZ24` retagging when `[31:24]` is provably zero, and (b) provably-zero `RtCopyPlan` Case S1 overflow clears (`all_pages_provably_zero`), keeping `osdsys_39001.gs.zst` at **`cpu_rb = 1 [tex_rt=1, depth_tex=0, fmt_sw=0]`**, `rt_copy = 479`, `143,329/143,360` exact frame-72 parity, and `bench_synth.gs.zst` at **`1.00` submit/f**, `cpu_rb = 0`.
- **`G-038` `D32_SFLOAT` readback precision:** `PSMZ16`, `PSMZ16S`, and `PSMZ24` round-trip bit-exact; `PSMZ32` is exact for `<= 2^24` and clamps `1.0_f32 -> 0xFFFF_FFFF` cleanly while logging `> 2^24` readbacks via `psmz32_lossy_readbacks` (`z32_lossy`) and `tracing::debug!(target: "ps2_gs::depth", ...)`.

### 38.2 LunarG Vulkan SDK `1.4.363.0` Sync-Validation Verification (RTX 5070 Laptop GPU, Vulkan `1.4.357`)

- Verified with `VK_INSTANCE_LAYERS=VK_LAYER_KHRONOS_validation`, `VK_KHRONOS_VALIDATION_VALIDATE_SYNC=true`, `VK_KHRONOS_VALIDATION_SYNCVAL_SHADER_ACCESSES_HEURISTIC=true`, `VK_KHRONOS_VALIDATION_REPORT_FLAGS=error,warn` across both pre-4d baseline (`85/85` `ps2-gs` tests + `bench_synth.gs.zst` + `osdsys_39001.gs.zst`) and post-4d final (`94/94` `ps2-gs` tests incl. all 9 new depth tests + `bench_synth.gs.zst` + `osdsys_39001.gs.zst`): **`0` validation errors, `0` warnings, `0` synchronization hazards** (`0`-byte validation log).

---

## 39. Phase 5 Step 5.0 Pre-Implementation Diagnostic & `ps2-spu2` Audit

### 39.1 Read-Only *Persona 4* (`SLUS-21782`, `SCPH-39001`) Init-Wait Diagnostic

Bounded read-only diagnostic runs using existing `phase4-done` CLI flags (`--jit --mtvu --mtgs --vulkan --trace-cdvd`, traces written strictly to gitignored `local/`):

1. **Unmodified LLE (`--max-cycles 6000000000`):** Reached `6,000,000,000` EE / `750,000,000` IOP cycles (`EE PC = 0x0046_8BD4`, `IOP PC = 0x0000_BEA0`, `PCRTC 640×223, non_black_px = 0, gs_writes = 2,580,464`, `CDVD 4,096` events with `dropped = 2,769`, `SIF mscom = 0x0000_0000, smcom = 0x0001_E740, msflg = 0x0001_0000, smflg = 0x0007_0000, ctrl = 0xF000_0062, sif0 = 0w, sif1 = 0w`).
2. **`--fast-boot` (`--max-cycles 3000000000`):** Reached `3,000,000,000` EE / `375,000,000` IOP cycles (`EE PC = 0x0046_8A64`, `IOP PC = 0x0000_BEA0`, `PCRTC 640×223, non_black_px = 0, gs_writes = 116`, identical `SIF` register state, **`CDVD 3,629` events with `dropped = 0`**).
3. **Observed CDVD / IOP DMA Ch 3 Sequence at Last Activity (`EE cycles 221,125,888..221,195,264` — `0` CDVD events for the remaining `2.78B` EE cycles):**
   - Only read in the boot with `cnt > 8` (`cnt = 17` sectors = `35,088 B` DVD raw `2,064 B`/sector, split by guest into `16 + 1` sector DMA3 chunks):
     1. `[221,125,888]` `DMA3_ARM` `madr = 0x0003_46B8`, `bcr = 0x02B0_000C` (`16` sectors = `33,024 B`), `chcr = 0x4100_0200`.
     2. `[221,127,936]` `NCMD 0x08 (ReadDvd)` `lsn = 1202131`, `cnt = 17`.
     3. `[221,144,320]` `NCMD_DONE 0x08` `err = 0x00`, `istat = 0x03`, `stat = 0x0A`, `staged = 35,088 B`.
     4. `[221,144,320]` `DMA3_XFER` `words = 8,256 (33,024 B)`, `rem = 2,064 B`, `irq3 = true`.
     5. `[221,152,256]` `REG_W 0x08 (I_STAT_W1C) = 0x01`, `0x02` (`CDVD` `IRQ2` handler runs).
     6. `[221,195,264]` `DMA3_ARM` `madr = 0x0003_46B8`, `bcr = 0x002B_000C` (`1` sector = `2,064 B`), `rem = 2,064 B`.
     7. `[221,195,264]` `DMA3_XFER` `words = 516 (2,064 B)`, `rem = 0 B`, **`irq3 = false`**.
4. **Clean-Room Hypothesis (`FETCHED`, `ps2sdk` `AFL-2.0` commit `b04e8973c8a9839d0653d87a8d30cc67fd3c3f05` & `local/ps2tek/index.html` `#cdvd` L3337–3340):**
   - `ps2-cdvd` (`controller.rs`) and `ps2-core` (`bus/mod.rs`) currently raise `NCMD_COMPLETE | DATA_READY` (`i_stat |= 0x03`, `IopIrqFlags::CDVD` `IRQ2`) and transition `drive_status = PAUSE` / `n_status = READY` as soon as `CdvdNcmdComplete` fires, even while `staged_remaining() > 0` (`rem = 2,064 B`).
   - Per `ps2sdk` `iop/cdvd/cdvdfsv/src/cdvdfsv.c` (L482–486, L646–856) and `iop/cdvd/cdvdman/src/cdvdman.c` (L3920, L4328–4350, L5566–5614), chunk 0's `DMA3` `IRQ3` invokes `intrh_dma_3 -> cdvdfsv_cb_read`, which sets `g_cdvdman_intr_evfid |= 0x20` and returns `0` so `CDVDFSV` can transfer chunk 0 over `SIF0` before re-arming `DMA3`. Premature `IRQ2` observes `evfid & 0x20 != 0`, assumes the entire N-command completed, and calls `cdvdman_intr_cb -> DisableIntr(IOP_IRQ_DMA_CDVD)` (clearing `DICR.19 = 0`). When `CDVDFSV` re-arms `DMA3` for chunk 1 (`1` sector), `irq3` is `false` and `CDVDFSV` stalls indefinitely waiting on completion.
   - Per `local/ps2tek/index.html` (`#cdvd`, L3337–3340): *"When all sectors have been read, a CDVD IRQ is raised."*
   - **Status:** Treated strictly as a working hypothesis until Step `5.0` validates `IRQ2`/`IRQ3` ordering + `DATA_READY` wait semantics and confirms Sony's `IOPRP300.IMG` modules advance past `lsn = 1202131 cnt = 17`.

### 39.2 Read-Only `crates/ps2-spu2` Audit (Pre-5c Baseline)

- **Existing Implementation (`#![forbid(unsafe_code)]`, strictly zero dependencies, `8/8` passing tests):** Dual-core 48-voice SPU2 (`0x1F90_0000..=0x1F90_07FF`, 2 MiB Work RAM), 4-bit ADPCM decoder (`5` filters + loop flags), 512-entry 4-tap Gaussian interpolator (`psx-spx`), ADSR envelopes, 24 kHz reverb DSP (`ESA..=EEA` + `IRQA`), manual `STD` FIFO, `IOP DMA Ch 4/7` Voice + `ADMA` `MEMIN` streaming, `Spu2Batch` (`6,144` EE cyc/sample), `IopIrqFlags::SPU2` (`IRQ9`), and internal `4,096`-frame stereo ring.
- **Identified Phase 5c Gaps (and Potential Step 5.0 Pull-Forward Trigger):**
  1. **`ADMA` half-buffer pacing bug (`crates/ps2-core/src/bus/mod.rs` L3013–3040):** `try_run_spu2_dma` immediately consumes up to `2` `1,024`-byte `MEMIN` blocks upon `CHCR.24` arm; on a 2-block streaming transfer, `words_left` hits `0` at `t = 0` and raises DMA Ch 4/7 IRQ immediately instead of pacing IRQ delivery to `256` stereo samples (`5.33 ms`). **Pull-forward rule:** Leave in Step `5c` unless Step `5.0` `--dump-hw-state` shows *Persona 4* blocks on `SPU2` `ADMA` next.
  2. **Mixing & Host Output (`5c`):** Core 0/1 master volume sweeps (`MVOL`), external/CDDA mix inputs, lock-free `ps2-common::spsc` audio output ring wired in `ps2-core` (keeping `crates/ps2-spu2` strictly zero-dependency), and DRC resampling (`48 kHz`).

### 39.3 Step 5.0 Verified Clean-Room Hardware Rules (Unconfirmed on Real Hardware)

1. **`CDVD` Multi-Chunk Data-Read Completion & `IRQ2` Deferral (`FETCHED`, unconfirmed on real PS2 hardware):**
   - **Paraphrased primary-source behavior:** Per `ps2tek` (`local/ps2tek/index.html` `#cdvd` L3337–3340, `FETCHED`), the optical controller asserts its completion interrupt (`IRQ2`) only once every sector requested by the data-read N-command has been transferred. Per `ps2sdk` (`AFL-2.0`, commit `b04e8973c8a9839d0653d87a8d30cc67fd3c3f05`, `cdvdman.c` L4267–4357 & L5566–5648, `cdvdfsv.c` L482–486 & L646–856, `intrman.c` L856–867, `FETCHED`), all data-read N-commands pre-arm IOP DMA Channel 3 before issuing `N_CMD` (none poll `DATA_READY` first); on multi-chunk reads, intermediate chunks signal DMA Channel 3 (`IRQ3`) alone while `N_STATUS` stays `BUSY` and `DRIVE_STATUS` stays `READ`, and final-chunk drain transitions `READY`/`PAUSE` and asserts `IRQ2` (handling both `IRQ2 -> IRQ3` and `IRQ3 -> IRQ2` dispatch orderings cleanly via `CDVDMAN`'s deferred interrupt handshake).
   - **Undrained-read recovery:** `BREAK` (`0x1F40_2007`), a superseding N-command (`0x1F40_2004`), idle `HOWTO` (`0x1F40_2006`), and `eject_disc()`/`attach_disc()` clear any undrained staged payload and leave `N_STATUS`/`I_STAT`/`DRIVE_STATUS` consistent without wedging `BUSY` (covered by `Bus` regression tests in `crates/ps2-core/src/bus/mod.rs`).
   - **Retail confirmation:** Confirmed across all 3 *Persona 4* regions (`SLUS-21782`, `SLES-55474`, `SLPM-66978`, unmodified LLE and USA `--fast-boot`), clearing `cnt=17`, `cnt=26`, and `cnt=37` multi-chunk `ReadDvd` transfers with `0` diff lines across all 4 retail BIOSes. Unconfirmed against a physical PS2 console.

2. **EE `DMAC` Channel 2 (`GIF`) `CHCR.DIR` Ignored (`FETCHED`, unconfirmed on real PS2 hardware):**
   - **Paraphrased primary-source behavior:** Per `ps2tek` (`local/ps2tek/index.html` `#dmacio` L1554–1555, `FETCHED`) and `Play!` (`BSD-2-Clause`, commit `1f272327`, `Source/ee/Dmac_Channel.cpp` L138/L242/L314, `FETCHED`), `CHCR.DIR` (bit 0) selects transfer direction only on the two bidirectional channels (`VIF1` and `SIF2`); unidirectional Channel 2 (`GIF`, `0x1000_A000`) always transfers `EE -> GS` in Normal (`MOD = 0`) and Source Chain (`MOD = 1`) modes regardless of bit 0 (retail *Persona 4* writes `D2_CHCR = 0x0000_0104` across all 3 regions), while Interleave (`MOD = 2`) remains fail-fast. Covered by unit test `dmac_gif_ignores_chcr_dir_in_normal_and_chain_modes_and_rejects_interleave`. Unconfirmed against a physical PS2 console.

### 39.4 Step 5.0 Post-Blocker-#2 Re-Test & Emulator Fixes (#3A and #3B)

Re-testing *Persona 4* after Commits `4f75417` (Blocker #1) and `2118343` (Blocker #2) confirmed both prior blockers are cleared across all 3 regions (`SLUS-21782`, `SLES-55474`, `SLPM-66978`), and the reference interpreter (`--fast-boot --mtgs --vulkan --max-cycles 1000000000`, `SCPH-39001`, `USA`) renders real guest frames cleanly (`0` warnings, `wall = 10.388 s`, `PCRTC 640×224`, `non_black_px = 68,390`, `pcrtc_vblanks = 162`, `gs_writes = 24,767`, `VK-GS: dual_src = 1,158, exact_feedback = 0, pipelines = 6`).

1. **Blocker #3A — `ps2-jit` (`VuJit`) AVX2 `vblendps` Operand Swap in Upstream `dynasm-5.1.0` (`FETCHED`, host-assembler bug):**
   - **Observed symptom (all 3 *Persona 4* regions under `--jit` on AVX2 host):** Early `PATH2`/`PATH3` transfers match the interpreter bit-for-bit (`SHA-256`). On the first `VU1` microprogram (`vu1_progs = 1`, `XGKICK` from `VU1` Data Memory `0x0C0`), the interpreter emits a valid `PACKED` `GIFtag` (`NLOOP = 3`, `NREG = 3`, `PRE = 1`, `PRIM` set, `REGS` populated) and completes cleanly in `161` QWCs, whereas `--jit` corrupts 2-lane and 3-lane partial-mask (`dest.count_ones() in {2, 3}`) `VF` writes—leaving the upper `GIFtag` fields zeroed (`NREG = 0 -> 16`), causing `GIF PATH1 XGKICK` to misalign past `EOP` and hit the `65,536`-QWC safety cap (`max_qwc = 65536, vu_addr = 192`; `non_black_px = 0`, `dual_src = 0`) across USA, Europe, and Japan.
   - **Root cause (`FETCHED`, inspected `dynasm-5.1.0` in Cargo registry):** `dynasm-5.1.0` `src/arch/x64/gen_opmap.rs:2707–2709` declares `"vblendps"` with `ENC_MR` (alongside `vblendpd`, `vblendvpd`, `vblendvps`), and `src/arch/x64/compiler.rs:1455–1460` encodes 3-register `ENC_MR` instructions with `(r, m, v) = (op0, op1, op2)` instead of Intel's `RVMI` `(r, v, m)`. Consequently, `vblendps xmm1, xmm1, xmm0, x86_mask` in `crates/ps2-jit/src/vu/x64/emit.rs` (`VuEmitter::emit_store_xmm0_masked`) assembled `C4 E3 79 0C C9 05` (`vblendps xmm1, xmm0, xmm1, 0x05`) instead of `C4 E3 71 0C C8 05`, swapping `src1`/`src2` and inverting the 4-bit blend mask on every 2-lane or 3-lane partial `VF` write on AVX2 hosts. Auditing all 27 unique VEX mnemonics across `crates/ps2-jit/src/` confirmed `vblendps` is the only affected mnemonic, zero 256-bit `ymm` instructions exist anywhere in `ps2-jit` (all VEX ops use 128-bit `xmm` with `VEX.L = 0`), and SSE4.1 `blendps` (`66 0F 3A 0C C8 05`) encodes accurately.
   - **Why existing gates missed it:** All 7 `ps2autotests` `tests/vu/` suites in `--gate --diff-jit` (`77/78`) use only 4-lane (`0xF`) or 1-lane (`0x1`/`0x2`/`0x4`/`0x8`) masks, and in `vu_jit_simd_tier_parity_sse2_sse41_avx2_and_fast_host_clamp` all `Exact`-mode ops routed through `emit_store_xmm0_masked` used `dest = 0xF` while the `FastHostClamp` section did not assert `vf[3]` (`dest = 0xD`) or `vf[4]` (`dest = 0x7`).
   - **Fix & verification (`crates/ps2-jit/src/vu/{x64/emit.rs,mod.rs}`):** Emit legacy SSE4.1 `movaps`/`blendps`/`movaps` for both SSE4.1 and AVX2 hosts (re-check on `dynasm` upgrades); verified no SSE/VEX transition penalty on Ryzen 9 8945HX (`Exact`: `175.8 -> 170.2 M VU-cyc/s`; `FastHostClamp`: `257.2 -> 246.5 M VU-cyc/s`). Covered by `vu_jit_exhaustive_16_dest_masks_across_simd_tiers` (`0x0..=0xF` across `LQ`/`MOVE`/`MR32`/`ABS`/`ADD`/`MADD` on `SSE2`/`SSE4.1`/`AVX2` in `Exact` + `FastHostClamp`), tightened `vf[3]`/`vf[4]` assertions, and `vu_jit_seeded_random_vu1_differential` (`256` seeded random VU1 microprograms × `24` LIWs × `3` SIMD tiers × `2` FPU modes).

2. **Blocker #3B — `ps2-core` `MTVU` Circular Deadlock on Active `PATH3` (`DMAC D2`) & `GIF_CTRL` Unpause Under Saturated `MtvuGifRing` (`FETCHED`, emulator concurrency bug):**
   - **Observed symptom:** Before Blocker #3A's fix, *Persona 4* USA (`--fast-boot --jit --mtvu`, `SCPH-39001`) hung between `945M` and `950M` EE cycles when a `65,536`-QWC `PATH1` burst filled `MtvuGifRing` while `DMAC D2` (`EE_DMA[2:GIF] chcr = 0x6000_0104, qwc = 0x002E`) was mid-packet on non-`IMT` `PATH3` (also reachable by any valid `> PATH1_QUEUE_CAPACITY (4,096) + MTVU_GIF_RING_CAP (65,536)` `PATH1`/`PATH2` burst).
   - **Root cause (`FETCHED`, inspected `crates/ps2-core/src/{bus/mod.rs,mtvu.rs}`):** Thread 2 (`MTVU`) blocked in `MtvuGifSink::push_event_blocking` before dequeuing `MtvuCmd::Sync`, while Thread 1 spun inside `sync_and_apply` -> `pump_mtvu_gif_fields(..., step_gif_on_block = true)` where `gif.step_with_vu1_mem` made zero progress because `pump_mtvu_gif_fields` took `&EeDmac` and could not step `dmac.step_gif_channel(...)` to finish the active `PATH3` packet to `EOP`. Separately, `0x1000_3000` (`GIF_CTRL`) called `sync_mtvu_if_inflight` *before* clearing `GIF_CTRL.PSE` (`0`) or applying `GIF_CTRL.RST` (`1`), creating the same circular wait if `MtvuGifRing` saturated while `GIF` was paused.
   - **Fix & verification (`crates/ps2-core/src/{bus/mod.rs,mtvu.rs}`):**
     - Pass `&mut EeDmac` + `&[u8]` RAM/scratchpad into `pump_mtvu_gif_fields` and `sync_mtvu_reason_checked`'s flush loop, stepping `dmac.step_gif_channel` **strictly while `gif.is_path3_active() && dmac.is_channel_active(GIF)`** (stopping immediately at `EOP` and routing `D2` completion `CHCR.STR`/`D_STAT.CIS2` through the normal DMAC path).
     - On `0x1000_3000` (`GIF_CTRL`), apply unpause (`PSE = 0`) before syncing when `GIF` is paused, and on `RST = 1` while paused or `SIGNAL`-stalled reset `GIF` and discard pre-reset `MtvuGifRing` events during sync (`sync_mtvu_discard_gif`) so zero pre-reset packets leak to `GS`.
     - Add explicit bounded no-progress counters across `push_cmd_with_drain`, `sync_and_apply`, and post-sync `GIF` flush returning structured `MtvuNoProgressError` (recorded in `Bus::pending_mtvu_error` / returned by `Bus::try_sync_mtvu`) instead of spinning indefinitely under `GS_CSR.SIGNAL` stall, `GIF` pause, or `MSKPATH3`.
     - Verified with hard-timeout synthetic-burst regression tests (`mtvu_path3_d2_mid_packet_with_overflowing_path1_burst_completes_with_parity`, `mtvu_gif_ctrl_unpause_and_reset_under_saturated_ring_never_deadlocks`, `mtvu_no_progress_guard_returns_diagnostic_error_under_signal_stall_and_mskpath3`). While the final `1,000M`-cycle (`vb = 203`) snapshot on *Persona 4* USA converged (`ee_cycles = 1,000,000,000`, `iop_cycles = 125,000,000`, `COP0.Count = 999,643,933`, `D_STAT = 0x00A60340`, `D2` idle, `gs_writes = 24,767`, `non_black_px = 68,390`), per-VBlank frame-hash inspection later uncovered a 2-VBlank `MTVU` divergence on `vb = 196..197` (subsequently diagnosed and resolved by the `D2`-aware fence in §39.5 below).

### 39.5 `MTVU` Per-VBlank Divergence on *Persona 4* USA (`vb = 196..197`) — **RESOLVED (`D2`-Aware Scheduler-Paced Fence)**

- **Status:** **RESOLVED** (verified at **`0` differing VBlanks across all `1,829` VBlanks / `9,000,000,000` EE cycles**, including `vb = 196..197`, with bit-identical end PNG SHA-256 `CE33B75104847D20C4646CC8E1C988993040AE95D94F50DD6ED1EB1620D49985`; note that **Sync mode is the `MTVU` acceptance oracle only, not physical PS2 hardware**, and our `GifUnit` `IMT` QWC-boundary yield slice size remains **`GUESS`**).
- **Pre-fix symptom (*Persona 4* USA `--fast-boot`, `1.0B` EE cycles, `203` VBlanks, `162` active, SW GS):**
  - `interpreter`, `sync JIT`, and `JIT + MTGS-SW` (no `--mtvu`) matched with `0` differing VBlanks across all `203` VBlanks.
  - `JIT + MTVU` and `interpreter + MTVU` both diverged identically on **`vb = 196` and `vb = 197`** (`diff_px = 143 / 143,360`, `gt1 = 142`, `max_delta = 103`, identical `ee_cycles = 963,751,350`, `gs_writes = 18,055`, and `non_black_px = 34,190`), converging back to `0` differing pixels on `vb = 198..203`.
- **Root cause (`FETCHED`, inspected `crates/ps2-core/src/{mtvu.rs,gif/mod.rs,bus/mod.rs}` & reproduced synthetically):**
  - When `D2` (`PATH3`, `GIF_MODE.IMT = 1`) streams a texture upload (e.g., to `TBP0 = 0x20`) concurrently with a `D1` (`VIF1`) chain executing `MSCALF -> FLUSH -> MSKPATH3(0) -> NOPs -> MSKPATH3(1) -> FLUSHA -> DIRECT(TEX0_1) -> MSCALF`, `MtvuGifSink::is_path1_or_path2_busy()` always returned `false` on Thread 2. Consequently, Thread 2's `VIF1 FLUSH` did not wait for the prior draining `PATH1` (`XGKICK`) burst on Thread 1; Thread 2 immediately pushed `SetMskPath3(false)` and `SetMskPath3(true)` back-to-back into `MtvuGifRing` behind the active `PATH1` burst, `FLUSHA` evaluated against a still-masked `PATH3`, and Thread 1 later popped both `SetMskPath3` toggles in zero EE cycles without a single `GifTick` — starving `D2` so the subsequent `MSCALF` sampled stale texels.
- **Why existing `--gate --diff-mtvu` (`77/78`) missed it:** `local/ps2autotests/tests/dma/vif/mskpath3.cpp` sends only two 1-QWC `D1` packets (`MSKPATH3(1)` then `MSKPATH3(0)`) with **zero `D2` (`PATH3`) transfers**, zero `GIF_MODE.IMT`, zero `FLUSHA`, zero `VU1` `XGKICK`, and an intervening `GIF_STAT` read that forces a hard `MTVU` sync; none of the 78 hardware gate suites overlap `D2` with `D1`, and `gs_elf_gate` (`22/22`) executes synchronously without `--mtvu`.
- **Fix — `D2`/`PATH3`-aware scheduler-paced `MTVU` fence (`crates/ps2-core/src/{bus/mod.rs,mtvu.rs,gif/mod.rs}`):**
  - **Entry & strict quiescent exit:** Enters `Bus::mtvu_d2_paced` whenever `D2`/`PATH3` becomes active (`dmac.is_channel_active(GIF) || gif.is_path3_active() || gif.has_path3_queued() || gif.is_ip3()`, never on bare `GIF_MODE.IMT == 1`), syncing in-flight Thread-2 state (including any overflow `staged_words`) back to Thread 1. Exits **only** when `D2`/`PATH3`, `D1`, `mtvu_fenced_staged_words`, `VIF1` (empty and unstalled / not in `VGW`), `VU1` (`!vu1.running`), and `GIF` `PATH1`/`PATH2` are **all completely idle**, handing authoritative `VIF1`/`VU1`/memory state back to Thread 2 via typed `MtvuCmd::RestoreState` -> `MtvuAck::RestoreStateAck` (disambiguated from `MtvuAck::SyncDone` via an explicit `MtvuAck` enum). `GifUnit::kick_path1_xgkick` and `finish_path_packet` also guarantee any pre-fence `path1_queue` packet drains completely before promoting a newly queued Thread-1 `XGKICK`.
  - **Why the `D2`-aware fence wins over ordered `MSKPATH3` + `FLUSHA` Thread-1 round-trips:** Directly patching Thread 2 to perform synchronous Thread-1 round-trips on `MSKPATH3`, `FLUSH`, and `FLUSHA` would still leave cross-thread scheduling races across `GIF_MODE.IMT` intermittent yields (`IP3`), `M3R` pending masks, `GIF_CTRL.PSE`, `DIRECT`/`DIRECTHL` arbitration against active `PATH3` packets, and `VU1` `XGKICK` BUSCLK pacing whenever `D1` and `D2` overlap — while also adding SPSC round-trip latency to every `FLUSH`/`MSKPATH3` even when `D2` is idle. By contrast, fencing `MTVU` to scheduler-paced Thread-1 execution strictly during `D2`/`PATH3` activity eliminates the entire class of cross-thread `D1`/`D2` arbitration races by construction, guarantees exact sync-oracle equivalence across every `GIF` mode while `D2` is active, and keeps the non-`D2` fast path (`PATH1`/`PATH2`-only geometry streams) completely lock-free and asynchronous on Thread 2.
  - **Thread-1 `VU1` engine disclosure while fenced:** In `--jit --mtvu`, `EeJit` passes `&mut self.vu_jit` into `Bus::step_timers_with_vu`, so Thread 1 executes **`VuJit`** (not `VuInterpreter`) while fenced; because Thread 1's `VuJit` cache is separate from Thread 2's `VuJit` cache, first-time execution of a `VU1` microprogram inside the fence incurs a one-time compile cost (cached via `epoch_hash_hits` thereafter). In interpreter `--mtvu`, Thread 1 executes `VuInterpreterRunner`.
- **Verification & telemetry (`--jit --mtgs --vulkan` Sync vs `--jit --mtvu --mtgs --vulkan`, `9,000,000,000` EE cycles, `1,829` VBlanks, `1,788` active, `908` unique hashes, `1,523` transitions, `56,244,870` GS writes; retail FMV playback through IPU decode and PATH3 uploads — audio/`ADMA` validation is NOT claimed):**
  - **Per-VBlank frame-hash diff:** **`0` differing VBlanks / `1,829`** (including `vb = 196..197`), bit-identical end PNG SHA-256 (`CE33B751...`).
  - **Measured fence telemetry on this retail FMV playback probe:** `d2_fence=(entries=773, exits=773, cyc=237,649,438, frac=2.641%)`, `vu1_jit_cyc = 61,008` (`vu1_progs = 1`) on Thread 1 vs `691,290` (`vu1_progs = 1`, `91.9%` of `VU1` cycles) async on Thread 2, `773/773` clean quiescent exits (continuous `D1`/`D2` overlap never blocked exit on this probe), plus cumulative `d2_fence_enter_ns` / `d2_fence_exit_ns` transition latency tracking in `MtvuStats`. **Real 3D gameplay async fraction remains unmeasured** — do not claim or extrapolate async percentages (such as `"99.96% async"`) to 3D gameplay, and **`MTVU` must not become the default execution mode until measured on real 3D content and on the Tier A `i7-8750H`**.
  - **Unit, fuzz, mutation, & stress coverage (`crates/ps2-core/src/{mtvu.rs,gif/mod.rs}`, all in default `cargo test` with hard timeouts):** `mtvu_d2_imt_mskpath3_flusha_tex0_mscalf_tbp0_0x20_red_to_green_parity` (verified to fail pre-fix with `0x8000_00FF` RED vs `0x8000_FF00` GREEN and pass post-fix), `mtvu_d2_fence_seeded_differential_fuzz_matches_sync_vram_and_gs_writes` (64 randomized seeds comparing final VRAM and the exact full GS internal register write sequence, asserting `>= 1` fence entry on every `D2` seed and `>= 5,000` [`7,101` actual] GS writes compared), `mtvu_d2_fence_fuzz_mutation_check_detects_disabled_fence` (deterministic mutation check disabling the `D2` fence on the test path and confirming `N > 0` [`24..26 / 64`] failing seeds), `mtvu_d2_fence_rapid_toggle_restore_sync_and_drop_stress` (`2,000` enter/exit toggles + `500` interleaved async `Sync` round-trips + abrupt `Drop` and `detach_mtvu` while fenced + transition latency assertions), and `gif_path1_queue_drains_before_queued_xgkick_after_fence_handoff`.

### 39.6 Blocker #4 — EE `DMAC` Chain Resume (`QWC > 0`), `CHCR.STR == 1` Write Guard, and IOP `SIF1` `ReadTag` Guard

1. **Observed failure (pre-fix `--trace-sif` on *Persona 4* USA, `--fast-boot --jit --mtgs --vulkan`):**
   - At `ee_cycle = 5,878,157,487` (`#40419`), EE `KERNEL` `SifSetDma` paused an active `D6` (`SIF1`) Source Chain transfer mid-`REF` (`qwc = 3`, `tadr = 0x0002_1370`, `chcr = 0x3000_0184`) by writing `D6_CHCR = 0x0000_0000`, read `D6_CHCR` twice (`#40420` at `+1` cyc, `#40421` at `+325` cyc) while patching the ring tail (`REFE -> REF` + appending tags), and re-armed `D6_CHCR` (`#40422` at `+329` cyc).
   - Two pre-fix bugs combined: (a) `EeDmac::write_channel_reg` overwrote `CHCR[31:16]` (`TAG`) and `CHCR[7:0]` even while `STR == 1`, clearing `0x3000_0184 -> 0x0000_0000` so the kernel's read-modify-write wrote back `0x0000_0184` instead of `0x3000_0184`; and (b) `EeDmac::start_channel_transfer` unconditionally entered `FifoDmaPhase::ReadTag` in chain mode even when `QWC > 0`, silently dropping the remaining `3` QWCs (`ee_d6_dropped_qwc = 3`, `violations = 1`) and shifting the `SIF1` stream so IOP `DMA Ch 10` decoded payload bytes as a `ReadTag` (`words = 7,664,625`) and overwrote IOP memory (`0x0009_0030` crash at `ee_cycle = 5,888,952,832`).
2. **Hardware rules & status (unconfirmed on real PS2 console):**
   - **Narrow `CHCR.STR == 1` write guard (`GUESS` — `Play!` `BSD-2-Clause` commit `1f272327` `Source/ee/Dmac_Channel.cpp` L85–92 emulator behavior + retail trace, unconfirmed on physical PS2 hardware):** While `CHCR.STR == 1` (channel active), CPU writes to `Dn_CHCR` update only `STR` (bit 8), preserving `TAG` (`[31:16]`), `MOD`, `TIE`, `TTE`, `ASP`, and `DIR`. When `CHCR.STR == 0`, all writable `CHCR` fields remain CPU-writable (`CHCR[31:16]` is **not** CPU-read-only; observed empirically by `--trace-sif` `EE_D6_R`/`EE_D6_W`, where preserving `0x3000_0084` across the `STR: 1 -> 0` pause causes EE `SifSetDma` to read `0x3000_0084` and explicitly write `0x3000_0184` on resume).
   - **Chain start / resume with `QWC > 0` (`FETCHED` — `ps2tek` `#dmactags` L1764–1768 & `#dmacmfifo` L1782; `Play!` `Dmac_Channel.cpp` L96–101 & L466–508):** Across all chain-capable EE DMAC channels (`D0` `VIF0`, `D1` `VIF1`, `D2` `GIF`, `D4` `toIPU`, `D5` `SIF0`, `D6` `SIF1`, `D8` `fromSPR`, `D9` `toSPR`), starting a chain transfer (`MOD == 1`) with `QWC > 0` drains the remaining `QWC` quadwords from `MADR` before fetching the next tag and derives chain termination from `CHCR[31:16]` (`REFE`/`END` or `TIE && IRQ` for Source Chain; `END` or `TIE && IRQ` for Destination Chain).
3. **Fail-fast IOP `SIF1` `ReadTag` guard & address diagnostic (`crates/ps2-core/src/bus/{sif.rs,mod.rs}`):**
   - `words > 524_288` (`2 MiB` IOP RAM) is a hard fail-fast `Bus::pending_sif1_tag_error` (`InvalidIopSif1TagError`), disarming IOP `Ch 10` immediately without modifying `iop_ram` (wired to `ps2-autotest` `RunStopReason::InvalidIopSif1Tag` + `--dump-hw-state` + `--trace-sif`).
   - Unaligned or mirrored addresses (`(addr & 3) != 0 || addr >= 0x0020_0000` with `words <= 524_288`) apply hardware `& 0x001F_FFFC` masking while latching a structured `Bus::iop_sif1_addr_diag` (`IopSif1AddrDiagnostic`, count + first-occurrence fields) surfaced in both `--trace-sif` and `--dump-hw-state`.
   - `--trace-sif` enforces exact `SIF1` word conservation (`(ee_d6_qwc_sent + ee_d6_tte_qwc_sent) * 4 == iop_tag_words_popped + iop_data_words_consumed + iop_pad_words_consumed + sif1_fifo_in_flight` plus zero dropped EE QWCs / aborted tags, reported as `violations=N`).

### 39.7 Bounded Mid-Run SW GS `.gs` Capture Invariants (`--record-gs-start-vblank` / `--record-gs-frames`)

- **Scope:** Mid-run snapshots (`--record-gs-start-vblank > 0`) serialize Blueprint §7 v1 (`BLUEPRINT_GS_STATE_VERSION_V1 = 1`: `[u64; 128]` raw internal registers + `4 MiB` swizzled eDRAM + `8 KiB` privileged display registers) directly from the synchronous **SW GS** oracle (`GsState::snapshot_state()`). Mid-run capture on `MTGS` / Vulkan GPU-dirty state is intentionally deferred and rejected fail-fast (`Unsupported`); captured SW `.gs` / `.gs.zst` windows replay deterministically on both SW and Vulkan backends.
- **Guest-timing invariant (`0` guest cycle perturbation):** Arming, deferring, attaching, or completing a bounded `--record-gs-frames` (`1..=10_000`) capture never alters EE/IOP cycles, scheduler deadlines, DMAC/VIF/GIF arbitration, or guest-visible GS state. When `MTVU` is attached, `Bus` synchronizes `MTVU` upon reaching `start_vblank` (identical to the existing VBlank sync semantics) before checking GIF/GS quiescence.
- **Quiescent deferral & bit-parity invariants:**
  1. Attachment defers until **`gif.is_all_paths_idle()`** (no active path, no queued or live-`VU1` quadwords, `!ip3`, and no loaded per-path GIFtag cursors), **`!gs.is_host_to_local_active()`**, **`!gs.is_local_to_host_active()`**, and **`gs.is_vertex_queue_empty()`** (or, once GIF + transfer quiescence has been observed with leftover strip/fan tail vertices `queue_len > 0`, immediately prior to a non-empty `PACKED`/`REGLIST` `PRE == 1` GIFtag that writes `PRIM` and clears the vertex queue before any vertex kick).
  2. `GsState::snapshot_state()` copies live `regs.fog.0` into `raw_regs[FOG]` (preserving fog updates written via `XYZF2`/`XYZF3`), and both SW (`GsState::hydrate_internal_regs_from_raw`) and Vulkan (`GsVulkanBackend::hydrate_internal_regs_from_raw`) re-sync the 1 KiB `ClutCache` from the restored `4 MiB` eDRAM snapshot for indexed `TEX0_{1,2}` formats even when `CLD == 0` (also restoring `CBP0`/`CBP1` tags for `CLD in {2,3,4,5}`).
  3. **Frame-index correspondence:** Windowed replay frame `i` (`0..recorded_vsyncs`) corresponds bit-identically (`0` diff pixels) to full-from-boot replay frame `actual_start_vblank + i`, where `actual_start_vblank` is logged alongside `requested_start_vblank`.

### 39.8 Step 5a Real Commercial-Window Verification, Unexercised Paths, Open Backend Diffs & `MtvuHandle` Boxing

1. **Shared FNV-1a64 SW-Snapshot Completeness (`ps2_gs::pcrtc::fnv1a64_rgb_bytes`):**
   - Verified `0/45` SW-replay vs live `--frame-hash-log` frame-hash mismatches across all three mid-run retail capture windows (captured on Sync JIT + SW GS from `SLUS-21782` with `--pad-script local/p4_probe.pad`, generic scene categories only):
     - **W2 (`local/p4_win_title.gs.zst`, menu/title scene, `start_vb=2321`, `45` frames, `38.2 MB` raw):** `45/45` exact (`0` mismatches).
     - **W3 (`local/p4_win_3d.gs.zst`, in-engine 3D cutscene, `start_vb=4521`, `45` frames, `45.1 MB` raw):** `45/45` exact (`0` mismatches).
     - **W4 (`local/p4_win_feedback.gs.zst`, peak natural `exact_feedback` 3D cutscene, `start_vb=4681`, `45` frames, `70.3 MB` raw):** `45/45` exact (`0` mismatches).
   - LunarG Vulkan SDK `1.4.363.0` Synchronization Validation (`VALIDATE_SYNC=true`, `SYNCVAL_SHADER_ACCESSES_HEURISTIC=true`, `REPORT_FLAGS=error,warn`) passed with **`0` errors and `0` warnings** across all 45 frames of W2, W3, and W4 (`121,944` render passes / `131,920` `exact_feedback` draws on W4).

2. **Explicitly Unexercised Paths on Retail Content (Still Validated Only on Synthetic / `OSDSYS` Fixtures):**
   - Across W1–W4 (`local/p4_win_{fmv,title,3d,feedback}.gs.zst`), `local/p4_usa_intro.gs.zst`, the 9.0B-cycle probe, and the `vb 4300..4950` 3D cutscene (`4,950` VBlanks), **`shuffles = 0`, `rt_copy = 0`, `z_clear = 0`, and `z32_lossy = 0`**. None of these four HW GS fast/telemetry paths have been exercised by retail commercial-game content yet.
   - `tex_rt` readbacks (`591` cumulative through `vb 4950`, `0` during `vb 4300..4950` steady state) were `diff_fbp=546` + `partial=45`, alongside `depth_tex=24` and `clut=38`.

3. **OPEN Backend Discrepancies (Reconciled & Determinism-Verified; Not Labeled "Vulkan Bugs" — SW GS Is Validated Only on Synthetic Fixtures):**
   - **Commit 6 transcription correction & W2 determinism check:** Re-running `ps2-gs-runner --replay-gs --backend vulkan --diff-sw` on `local/p4_win_title.gs.zst` and `local/p4_win_3d.gs.zst` reproduced the original triage files (`CRC = 0xB2E0C1F3`, `3,265` / `7,481` transfers) **100% identically** — neither the captures nor the diff metric drifted (the earlier `W2 gt1 <= 582 / max_delta 130` and `W3 1..21 / >= 99.9756%` figures in Commit 6 docs were transcription errors). Recording W2 (`start_vb=2320`, actual `2321`, `45` frames, Sync JIT + SW GS) **twice** with the identical command produced **100% byte-identical** compressed `.gs.zst` (`5,179,466 B`, `SHA-256 = 1977C0284C7FDF0C304FE88FA4A99B5532E63BF351DE381F5DC5D56AA92EEA88`), raw decompressed `.gs` (`38,154,770 B`, `SHA-256 = 7B88265A2DC5A455184A0EDF7FF2880489F600F768E87623B6AE28E440B60C3F`), and `--frame-hash-log` `.tsv` (`145,774 B`, `SHA-256 = 47F6CA2894DD5CADD4231DF447DBA9A71BFFC6FD6B3A8094171FC8DDB35794E3`), also matching the original capture byte-for-byte.
   - **W2 `y=112` horizontal seam & isolated single pixels (`OPEN`):** `DualSrcFast` shows `min_exact = 96.5290% (f12)`, `max_gt1 = 27 (f30)`, `max_delta = 230 (f30)`; `ExactFeedback` shows `min_exact = 99.9477% (f30)`, `max_gt1 = 26 (f30)`, `max_delta = 230 (f30)`. Even-field frames exhibit a horizontal `y=112` seam of `gt1 = 22..25` + `pm1 = 49..50` (`max_delta = 3`, `gt1_bbox = (329,112)..=(593,112)`), plus isolated single-pixel diffs on `f21/22/24/34` (`delta = 126`) and `f30/31` (`delta = 230`). Root cause is unconfirmed (either Vulkan or SW GS could differ from PS2 hardware); deferred for the Draw Bisector + hardware/PCSX2 probe.
   - **W3 & W4 isolated edge pixels (`OPEN`):** On W3, `DualSrcFast` has `min_exact = 93.2575% (f23)`, `max_gt1 = 189 (f6)`, `max_delta = 133 (f28)`; `ExactFeedback` yields `min_exact = 99.9686% (f42)`, **`gt1 = 2..10`** (`max_gt1 = 10` on `f5/f6/f22`), `max_delta = 132 (f28)`. On W4, `ExactFeedback` yields `min_exact = 99.9609% (f5)`, `gt1 = 1..34`, `max_MAE = 0.0022`, `max_delta = 198 (f43)`. Deferred for Draw Bisector triage.
   - **W4 `DualSrcFast` multi-pass `±1` LSB accumulation (attributed):** Under `DualSrcFast`, W4's heavy overlapping transparent draws (`dual_src = 141,481`, `exact_feedback = 131,920 [c_gt80=131,920]`) drop minimum exact parity to `55.5518%` (`max_pm1 = 61,192`, `max_gt1 = 4,440` on `f27`, `max_MAE = 0.2796`); `--vulkan-exact-blend` eliminates `99.8%+` of those diffs (`min_exact = 99.9609%`, `max_pm1 = 43`, `max_gt1 = 34`, `max_MAE = 0.0022`), confirming multi-pass `±1` LSB rounding accumulation on stacked transparent sprites under `DualSrcFast`.

4. **`MtvuHandle` Boxing (`0ec525c`) — Matched 4-Way A/B Measurement:**
   - Boxing `Bus::mtvu` (`Option<Box<MtvuHandle>>`, statically asserted pointer-sized) and borrowing in-place via `as_deref_mut()` inside `poll_mtvu_nonblocking()` eliminated `440 B × 2` per-poll copies (zero behavior change; `MTVU` remains non-default).
   - **Correction of earlier `-37.4%` claim:** The earlier `-37.4%` (`31.915 s -> 19.974 s`) comparison invalidly mixed pad scripts (old FMV script: `gs_writes = 56.2M`, `d2_fence = 773/773`, `752K` VU1 cycles vs extended `local/p4_probe.pad`: `gs_writes = 23.2M`, `d2_fence = 179/179 [2.174%]`, `288.0M` VU1 cycles).
   - **Exact 4-way matched A/B on current `local/p4_probe.pad`** (`109` events, `9,000,000,000` EE cycles = `30.518 s` emulated, `--fast-boot --mtgs --vulkan`, no tracing, no frame hashing, Ryzen 9 8945HX; all 4 runs produced identical `gs_writes = 23,198,813`, `dual_src = 40,890`, `one_one = 30`, `exact_feedback = 2,615 [c_ad=2,615]`, `cpu_rb = 150`, `vk_submits = 995`, `non_black_px = 140,254`, `pcrtc_vblanks = 1,788`):
     - `0ec525c^` (`5317ba4`, unboxed) **Sync:** `22.944 s` (`1.330x` RT) | **`MTVU`:** `21.620 s` (`1.412x` RT, `mtvu_wait = 3,434.1 ms`).
     - `0ec525c` / `9d39af7` (boxed) **Sync:** `22.943 s` (`1.330x` RT) | **`MTVU`:** `21.390 s` (`1.427x` RT, `mtvu_wait = 4,242.2 ms`).
     - **Conclusion:** Matched boxing delta on `MTVU` is **`-1.1%` (`-0.230 s`, within thread-timing noise)**, and matched `MTVU` vs Sync speedup on this `288.0M`-VU1-cycle workload is **`-6.8%` (`1.07x`)**.

### 39.9 Step 5a Post-Tooling Diagnostics: `vb 4300..4950` Per-Thread Profile, Synthetic W3/W4, SyncVal Positive Control & `cop2_vu0_vu1_micro`

1. **Per-Thread Profile of 3D Cutscene (`vb 4300..4950`, `pcrtc_vblank 4259..4909`, `650` VBlanks = `10.84 s` emulated, `delta_ee = 3,197,512,500`, `delta_iop = 399,689,056`, no tracing, no frame hashing, Ryzen 9 8945HX + RTX 5070 Laptop; all scratch profiling timers reverted cleanly before committing):**
   - **Per-VBlank Sync vs `MTVU` frame-hash parity (`--frame-hash-log`, clean `HEAD`):** **`4,950 / 4,950` (`0` diffs)** across `vb 1..4950` (`24.35B` EE cycles) and **`651 / 651` (`0` diffs)** across `vb 4300..4950` (`pcrtc_vblank 4259..4909`).
   - **Thread 1 wall attribution (Sync `30,833.1 ms` instrumented vs `27.254 s` uninstrumented / `0.40x` RT):**
     - `vu1_exec`: **`12,787.4 ms` (`41.5%`)** (`437,386,807` VU1 JIT cycles = `34.2 M VU1-cyc/s`; `6,496` programs, `5,119` recompiles, `8,048` hash hits).
     - `ee_exec`: **`11,351.5 ms` (`36.8%`)** (`281.7 EE Mcycles/s` on EE-only work).
     - `jit_compile`: **`2,508.3 ms` (`8.1%`)** = `ee 1,543.1 ms (5.0%)` + `vu1 957.0 ms (3.1%)` + `iop 8.2 ms (0.03%)`.
     - `mtgs_wait`: **`1,799.3 ms` (`5.8%`)** = `sync 328.5 ms (1.1%)` + **`backpressure (ring-full) 1,470.8 ms (4.8%)`**.
     - `iop_exec`: **`1,637.8 ms` (`5.3%`)** (`244.0 IOP Mcycles/s`); outer loop/timer residual `748.8 ms (2.4%)`.
     - **Compare `MTVU` (`32,283.8 ms` instrumented vs `28.284 s` uninstrumented / `0.38x` RT):** Thread 1 `vu1_exec` dropped `12,787.4 -> 5,375.9 ms (16.7%, 186.0M cyc while 7.194% D2-fenced)` and `vu1_compile` dropped `957.0 -> 417.0 ms`, `ee_exec = 10,607.3 ms (32.9%)`, `ee_compile = 1,947.9 ms`, `iop_exec = 1,618.4 ms (5.0%)`, `mtvu_wait = 1,760.1 ms (5.5%, 223 syncs)`, while **`mtgs_wait` surged to `9,807.9 ms (30.4%)` (`sync = 443.1 ms`, `backpressure = 9,364.8 ms`)** because Thread 3 `MTGS` saturated at `100.0%` busy — completely masking `MTVU`'s `~8.0 s` Thread-1 win!
   - **Thread 3 (`MTGS`) wall attribution (Sync `busy = 30,309.5 ms [99.3%]`, `idle = 204.1 ms [0.7%]`; `MTVU` `busy = 31,294.8 ms [100.0%]`, `idle = 7.1 ms [0.0%]`):**
     - **#1 Bottleneck — `z_compat_scan`: `14,067.5 ms` (`46.4%` of busy!)** (`crates/ps2-gs/src/vulkan/mod.rs:1369` `self.assembler.draws().iter().any(...)` performs an **`O(N^2)` linear scan over `assembler.draws()`** on every `handle_vertex_kick` whenever `z_active` is true).
     - `vkWaitForFences`: `5,052.3 ms (16.7%; gpu_ts = 4,876.6 ms across 994 submits)`.
     - `vk_record` (Pass 6 `vkCmd*`, `13,953` flushes, `4,032,853` draws): `3,055.2 ms (10.1%)`.
     - `vertex_asm` (excluding `z_compat_scan`): `2,812.3 ms (9.3%)`.
     - `tex_cache` (`prepare_texture_chain_for_context`): `1,756.6 ms (5.8%)`.
     - `reg_decode` (non-kick `write_internal_reg` + `HWREG`/`TRXDIR`; note PS2 GIF packet decode executes on Thread 1 in `GifUnit`): `1,304.2 ms (4.3%)`.
     - `pipe_state` (Pass 1–5 targets/FBs/pipelines/descriptors/`RenderPassRun`): `386.3 ms (1.3%)`.
     - `vkQueueSubmit`: `175.2 ms (0.6%)`; `cpu_rb` (`28` `clut`, `0` `tex_rt`): `56.6 ms (0.2%)`; loop/timer overhead: `1,643.3 ms (5.4%)`.
   - **EE JIT invalidations & root cause of `480,859` (Sync) vs `602,586` (`MTVU`) compiles (`631,854` in uninstrumented run):**
     - **Sync:** `compiled = 480,859`, `smc_bus_dmac = 490 (rem = 3,406)`, `smc_fastmem = 0 (rem = 0, false_hits = 29,747)`, `icache = 0`, `tlb = 0`, `veh_promote = 0`, **`cache_resets = 16 (rem = 479,527)`**, `idle_skip_cyc = 0`.
     - **`MTVU`:** `compiled = 602,586`, `smc_bus_dmac = 581 (rem = 4,031)`, `smc_fastmem = 0 (rem = 0, false_hits = 29,374)`, `icache = 0`, `tlb = 0`, `veh_promote = 0`, **`cache_resets = 20 (rem = 597,689)`** (`21` resets in earlier `631,854` run), `idle_skip_cyc = 0`.
     - **Invalidated 4 KB pages (sole entry in both Sync & `MTVU`):** `0x0008_1000` (`490` Sync / `581` `MTVU` — kernel IRQ stack/trampoline via slow-path `Bus::write*` / `step_one_in_batch`, which lacks sub-granule exact-range filtering).
     - **Top-8 compiled 4 KB pages:** Sync `0x003D0000 (9,151)`, `0x003E0000 (8,306)`, `0x003F7000 (7,957)`, `0x0039D000 (7,647)`, `0x003E7000 (7,491)`, `0x003F5000 (7,162)`, `0x003CF000 (6,864)`, `0x0046B000 (6,603)`; `MTVU` `0x003D0000 (11,442)`, `0x003E0000 (10,677)`, `0x003F7000 (10,009)`, `0x003E7000 (9,744)`, `0x0039D000 (9,540)`, `0x003F5000 (8,703)`, `0x003A7000 (8,676)`, `0x003CF000 (8,580)`.
     - **Root cause of `16` vs `20` (`21`) full 32 MiB code-cache resets:** Every reset fires at `live_blocks ≈ 29,000–31,700`, `replaced = 0`, `bytes ≈ 33.3 MiB` (`avg ≈ 1,100 B/block`, e.g., `0x003E_7160` `7,041 B` and `0x003E_7198` `5,739 B` just 14 instructions apart; `0x003D_0000` averages `572` distinct `entry_pc`s per epoch in a 4 KB page). Because `cycle_countdown < entry_block.max_insns` single-steps mid-block and `CodeCache` indexes strictly by `entry_pc`, event/interrupt boundaries slice hot basic blocks into dozens of overlapping suffix blocks, exhausting the 32 MiB slab pool every `~30–40` frames. Under `MTVU`, asynchronous `MTVU` sync/fence/event alignments slice EE sub-batches at more distinct mid-block PCs, triggering `+4` (`+5`) extra full resets (`+122k–151k` extra compiles).
   - **CPU cost per draw on W3 (`local/p4_win_3d.gs.zst`, `40` measured VSyncs / `20` active rendered frames, `warmup = 5`):**
     - **`DualSrcFast` (`measured_wall = 1,581.2 ms` instrumented, `~1,400 ms` uninstrumented):** `246,398` coalesced draws (`12,320/active f`: `239,570` `dual_src`, `6,028` `one_one`, `800` opaque), `226,325` prims (`11,316/active f`), `844` flushes, `60` submits, `vk_qsub = 5.8 ms`, `vk_fence = 38.7 ms`, `gpu_ts max = 1.872 ms`. Total CPU-only cost = **`1,536.8 ms` (`76.84 ms / active f`, `6.24 us / coalesced draw`, `6.79 us / prim`)**, split into **`z_compat_scan = 1,102.2 ms` (`69.7%` of wall, `4.47 us / draw`)** and **non-scan CPU = `434.6 ms` (`21.73 ms / active f`, `1.76 us / draw`)** (`vertex_asm 176.5 ms [0.72 us]`, `vk_record 76.3 ms [0.31 us]`, `tex_cache 56.6 ms [0.23 us]`, `reg_decode 38.2 ms [0.16 us]`, `pipe_state 16.4 ms [0.07 us]`, loop/timer `70.6 ms [0.29 us]`).
     - **`ExactFeedback` (`10` measured VSyncs / `5` active frames, `measured_wall = 843.2 ms`):** `84,476` draws (`16,895/active f`), `56,751` prims, `78,710` RPs, `vk_fence = 411.2 ms`, `vk_record = 185.6 ms`, `z_compat_scan = 150.6 ms`, `vertex_asm = 38.0 ms`, `tex_cache = 14.7 ms`, `reg_decode = 9.4 ms`, `pipe_state = 9.2 ms`, `vk_qsub = 6.9 ms`.

2. **Synthetic W3/W4 Profiles (`ps2-gs-runner --emit-bench-gs --bench-profile <default|w3-approx|w4-approx>`, Zero Game Data):**
   - Added `--textured-fraction <0.0..=1.0>`, `--feedback-draws-per-frame <N>` (`c_gt80` class, `ALPHA_1 = (0x90 << 32) | 0x64`), and `--bench-profile` (keeping `default` 100% byte-identical at `CRC = 0xA6D9_710B`).
   - **Dev RTX 5070 Laptop GPU (`warmup = 16`, `disk_cache_hit = true`):**
     - `bench_w3_synth.gs.zst` (`36f`, `12,000` draws/f, `tex_frac = 0.75`, `c_gt80 = 0`, `9.52 MB`): `DualSrcFast` (`20f`) `frame_total P50 = 43.622 ms / max = 46.308 ms`, `cpu_submit P50 = 4.588 ms / max = 5.246 ms`, `gpu_ts P50 = 0.562 ms / max = 0.612 ms`, `rp = 60`, `vk_submits = 40 (2.00/f)`, `cpu_rb = 0`; `ExactFeedback` (`10f`) `frame_total P50 = 73.905 ms / max = 75.807 ms`, `cpu_submit P50 = 34.890 ms / max = 35.408 ms`, `gpu_ts P50 = 23.060 ms / max = 23.640 ms`, `exact_feedback = 120,000`, `rp = 33,608`, `vk_submits = 20 (2.00/f)`.
     - `bench_w4_synth.gs.zst` (`36f`, `8,000` draws/f = `3,000` `c_gt80` + `5,000` std, `tex_frac = 0.60`, `5.50 MB`): `DualSrcFast` (`20f`) `frame_total P50 = 56.735 ms / max = 59.994 ms`, `cpu_submit P50 = 30.842 ms / max = 33.063 ms`, `gpu_ts P50 = 20.929 ms / max = 22.670 ms`, `exact_feedback = 60,000 [c_gt80 = 60,000]`, `rp = 60,040`, `vk_submits = 40 (2.00/f)`, `cpu_rb = 0`; `ExactFeedback` (`10f`) `frame_total P50 = 72.557 ms / max = 74.118 ms`, `cpu_submit P50 = 46.148 ms / max = 46.590 ms`, `gpu_ts P50 = 32.346 ms / max = 32.662 ms`, `exact_feedback = 80,000`, `rp = 44,007`, `vk_submits = 20 (2.00/f)`.

3. **LunarG Vulkan SDK `1.4.363.0` SyncVal Positive Control (`crates/ps2-gs/src/vulkan/mod.rs`):**
   - Added opt-in `#[test] #[ignore]` `vulkan_syncval_positive_control_missing_barrier_triggers_hazard` (omitting `TRANSFER_WRITE -> TRANSFER_READ` barrier between `vkCmdFillBuffer` and `vkCmdCopyBuffer` on 256-byte `GpuOnly` scratch buffers).
   - Verified under `VK_LAYER_KHRONOS_validation` + `VALIDATE_SYNC=true` + `SYNCVAL_SHADER_ACCESSES_HEURISTIC=true` with an absolute `VK_KHRONOS_VALIDATION_LOG_FILENAME` path (`cargo test` sets CWD to `crates/ps2-gs`):
     - **Positive control:** Emits **`Validation Error: [ SYNC-HAZARD-READ-AFTER-WRITE ] | MessageID = 0xe4d96472`** (`603` B log).
     - **Negative control (all `96` active `ps2-gs --features vulkan --lib` tests):** **`0`-byte validation log** (`0` errors, `0` warnings, `0` sync hazards).

4. **`cop2_vu0_vu1_micro` Kernel Cycle-Count Audit & Fix (`crates/ps2-autotest/src/ee_kernels.rs`):**
   - **Why the original kernel ran `3.44M` EE cycles instead of `~30M`:** (a) `vu_iaddiu` (`0x04` = `ILW`) and `vu_isubiu` (`0x05` = `ISW`) had wrong VU lower op7 codes (correct: `0x08` = `IADDIU` and `0x09` = `ISUBIU`), leaving `vi01 = 0` so `IBNE` never branched (`24` VU1 cycles/kick instead of `520` VU1 cycles/kick with 4-cycle FMAC RAW stalls); and (b) launch/kick overhead dominated the `0.1303 s` wall time (`0.0989 s` [`75.9%`] for `DMAC D1`/`VIF1`/`CFC2` + 1-pass VU1 vs `0.0314 s` [`24.1%`] for `cop2_only`).
   - **Fix & updated Ryzen 9 8945HX dev baseline (`AVX2+FMA`, AC / Balanced, 5 runs):** Fixed `vu_iaddiu`/`vu_isubiu` (`0x08`/`0x09`), added `COP2_INNER_ITERS = 24` (`144` VU0 macro ops overlapping `520` VU1 cycles = `538` EE cyc/kick), set `default_timed_iters = 56_000` (`30,128,021` EE cycles / `29,120,000` VU1 cycles) and `jit_warmup_iters = 8_000` (`128` for debug unit tests, finishing all 5 differential kernel tests in **`0.79 s`** `< 2 s`). Updated `--bench-ee-kernels --jit` dev baseline: `scalar_alu_branch 4,559.69 Mcyc/s (15.46x)`, `mmi_simd_128 1,241.59 (4.21x)`, `cop1_fpu 880.18 Exact (2.98x) / 1,271.11 FastHostClamp (4.31x)`, **`cop2_vu0_vu1_micro 24.02 (0.08x, 1.254 s, Drift -0.0%)`** (interpreter `27.61 Mcyc/s` — confirming `InsnClass::Terminator` per-COP2 JIT exit overhead), `mmio_poll_rdram_stream 154.30 (0.52x)`, **`GeoMean 450.09 EE Mcycles/s (1.53x)`** (`max_timed_blocks_delta = 0`, `max_timed_vu1_delta = 0`).








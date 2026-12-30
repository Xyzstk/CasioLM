# Context length and coprocessor experiment

**Historical measurements:** the timings, linked sizes and maximum windows below predate direct LCD rendering. The current firmware frees 1,512 SRAM bytes at fixed context. See the [README](../README.md) for current linked sizes and the [verification record](verification.md) for display regression tests.

**Use the binary decoder by default.** The BCD unit does useful work in division, but replacing the general-purpose library divider with a bounded binary divider gets almost all the benefit. Decimal multiplication is a poor match for the weight matrices.

These measurements use LEXIDE Ver.20241126 and the pinned CasioEmuX revision in [SOURCES.md](../SOURCES.md). They are emulator chipset ticks, not host seconds or observed silicon throughput. No calculator was programmed in this experiment. The original Daughter ROMs and sparse hardware HEX were rebuilt and were byte-identical to the previous release.

## End-to-end results

Each row sums the measured actions EXE, +, + after typing the same preset-specific prompt and selecting TOP1. This includes prompt processing, classification, display and key handling. Prompt entry, idle time and boot are excluded. Generation may stop early at EOS. The old column is the previous hardware-profile run; the two new columns use the same optimized decoder, with only the division backend changed. The runner checks hardware-profile register writes, not the physical oscillator. The current and previous default windows differ; this is an application comparison, not a fixed-window kernel microbenchmark.

| Model | Window old → new | Old ticks | Binary ticks | BCD ticks | Binary reduction vs old | Extra reduction from BCD |
|---|---:|---:|---:|---:|---:|---:|
| Stories260K | 53 → 65 | 223,408,454 | 148,073,945 | 147,413,942 | 33.72% | 0.45% |
| MicroT 100K | 62 → 81 | 109,026,188 | 66,246,988 | 65,953,664 | 39.24% | 0.44% |
| MicroT 500K | 22 → 28 | 378,950,872 | 266,385,203 | 265,583,374 | 29.70% | 0.30% |
| Quasar 3.2 11K | 256 → 256 | 26,965,443 | 16,695,425 | 16,638,138 | 38.09% | 0.34% |
| Quasar 3.2 256K | 37 → 42 | 206,944,476 | 134,593,511 | 134,199,966 | 34.96% | 0.29% |
| Quasar 3.2 461K | 18 → 20 | 418,355,219 | 300,919,025 | 300,115,173 | 28.07% | 0.27% |
| Quasar 3.5 100K | 104 → 136 | 146,445,762 | 80,968,773 | 80,551,273 | 44.71% | 0.52% |
| QuasarBase 11K | 256 → 256 | 25,213,516 | 15,359,577 | 15,287,494 | 39.08% | 0.47% |
| QuasarBase 256K | 27 → 33 | 251,297,852 | 159,894,629 | 159,271,378 | 36.37% | 0.39% |

The typed prompts were `Once upon a time` for Stories260K, `One day` for MicroT, `The cat` for QuasarBase and `How are you?` for Quasar. The generated token IDs matched the previous runs on these prompts. Both new paths separately matched the integer oracle, including live cache contents, residuals, complete logits and displayed output at each captured action. This does not imply equal outputs for longer prompts that use different windows.

On Stories260K the initial EXE took 27,196,022 ticks instead of 40,681,190. The following two eight-token batches took 58,595,707 and 62,282,216 instead of 83,900,494 and 98,826,770. That is 7.55 million ticks per subsequent token on average. If one emulated tick costs one 20.83 MHz CPU clock on hardware, that would be about 0.36 seconds per token, not a physical measurement. Attention cost increases with live history.

## Where the savings come from

- Compress the input once per shared set of projections (Q/K/V and gate/up). Overwrite each query head with its mixed result only after computing its scores. Overlay projection, attention, feed-forward and classifier scratch space. The packed linear input, residual, LCD, prompt, history and stack do not alias this workspace.
- During prompt ingestion, the final block only needs to append K/V. Its attention result and feed-forward output are never consumed unless that position must predict a token. Earlier layers still run normally. Compute the rotary coefficients once per position and reuse them across layers.
- Cache both shifts in one byte. K and V use independent 4- or 8-bit precisions. Reuse spare flash for a position-independent first V table when it fits. See [the layout](porting.md) for the precise planner rules. The CPU still evaluates every position-dependent key.
- Use signed 16×8-bit attention kernels, with either byte or packed nibble inputs, and a specialized temperature scaling routine. The unsigned Q8 matrix kernel uses 24-bit sums for up to 256 columns (256 × 255² < 2²⁴); wider Q8 operators enable the fourth accumulator byte. Low-bit dot products fit in 24 bits even at 512 columns.
- For normalization and attention division, the denominator is nonzero and at most 256 × 32,767 = 8,388,352. The final quotient fits in a word: probabilities are at most 32,768, and RMSNorm coefficients have magnitude at most 30,000 with root at least the absolute input. The binary routine produces 16 quotient bits using a 24-bit partial remainder. The signed RMSNorm case converts to a positive dividend with the same floor-rounding correction as the oracle. Neither divider is a general-purpose 32-bit divide.

## Choosing a Stories260K window

| K / V bits | SRAM per position | Window | Linked flash | Linked SRAM | Top-1 agreement | Mean TV |
|---|---:|---:|---:|---:|---:|---:|
| 8 / 8 | 295 B | 65 | 312,259 B | 24,224 B | 96.6% | 0.055 |
| 8 / 4 | 231 B | 83 | 304,073 B | 24,222 B | 89.7% | 0.091 |
| 4 / 4 | 151 B | 128 | 304,071 B | 24,377 B | 35.6% | 0.550 |

Same Q8 weights, automatic flash table, binary division and 1,536-byte stack in all three builds. Agreement and mean total variation compare 87 prompt positions against the floating-point graph, not a language benchmark. Quantizing just the keys to four bits gave 43.7% agreement on the same probes. **Keep the keys at eight bits** on this checkpoint unless you are testing capacity. The mixed cache retained the greedy opening about a girl named Lily; the fully four-bit cache quickly produced malformed words.

All three maximum windows were filled and wrapped in the emulator, reaching positions 68, 86 and 130 respectively. These stress tests used 58, 76 and 96 repeated lowercase z characters followed by EXE and one, one and four eight-token batches. They check addressing and numerics, not prose quality. At the 65-token window the final batch cost 80,539,591 binary versus 79,957,722 BCD ticks. At the 128-token window the last batch cost 104,882,590 binary versus 104,166,126 BCD ticks. Even here the extra saving was below 1%.

## What the decimal unit does

The sources are the user's CasioDocs **Manual.pdf**, pp. 29–38, “BCD coprocessor operation”, **FEUL-U16-100-INST-03.pdf**, sections 3–4 on MUL and DIV, and CasioEmuX **Peripheral/BCDCalc.cpp**, **BCDCalc.hpp** and **Chipset/CPU.cpp**. The exact repository revisions are in [SOURCES.md](../SOURCES.md).

There are four 12-byte packed-decimal registers. A primitive decimal add, subtract or shift takes one command cycle, but multiplication and division are sequences of commands, not one-cycle operations. Macro 2 uses all four registers, including the temporary multiples in C and D. There is no independent binary multiply-accumulate instruction on this unit. The CPU's unsigned 8×8 MUL and 16÷8 DIV instructions take 9 and 17 clocks respectively, before loop and memory costs.

The optional `--bcd` path converts each denominator once per normalization vector or attention head. It converts binary dividends with per-byte lookup tables and decimal additions, left-aligns the divisor for a five-digit quotient by multiplying its decimal representation by 10,000, sets BCDCON = 6 and BCDMCN = 4, then requests macro 4. A NOP write to BCDCMD fences the macro: the documented busy behavior stalls the CPU until the request can be accepted. The quotient returns to binary via lookup tables. Persistent tensors, accumulation and history never switch to decimal. Do not share the BCD registers with an interrupt handler during these operations.

The optional backend consumes **5,574 extra linked flash bytes** and no additional SRAM in these nine builds. It saves less than one percent on the short end-to-end tests. Confirm the macro behavior and clocking on the actual chip before depending on it. The default binary image does not access the BCD peripheral.

### Standalone arithmetic probe

Run `python tools/bench_bcd.py` after rebuilding the runner. This builds a separate diagnostic under `build/bcd`, not a flashable calculator image. No checkpoint is needed. The runner's `--probe` mode measures changes to the stage marker at 0x9000 and dumps the result buffers. The script checks every result. The fixed-denominator probe uses 196,341; try `--denominator 32767` and `--denominator 8388352` for endpoints.

| Kernel | Verified results | Ticks/result |
|---|---:|---:|
| CPU binary MUL loop | 256 | 17.02 |
| BCD multiply, prepacked input and output | 256 | 42.50 |
| BCD multiply, binary input and output | 256 | 78.50 |
| CPU four-way multiply | 1,024 | 14.50 |
| BCD four-way multiply, prepacked | 1,024 | 17.13 |
| Original LONGU8 probability division | 256 | 672.87 |
| BCD probability division, prepacked | 256 | 81.00 |
| BCD probability division, binary input and output | 256 | 130.00 |

The four-way test multiplies four unsigned byte weights by one byte activation. Five decimal digits per product prevent carries between lanes (255² = 65,025). Even with prepacking, the packed result must be moved out of the registers before the next macro. This test omits sign correction, accumulation and the cost to unpack decimal results, so it is favorable to BCD.

The probability test computes floor((score × 32,768 + floor(sum/2)) / sum). Its conversion tables fold in a **fixed** denominator's half-sum; it is not the timing of the production routine with variable denominators. The original library division is a useful baseline, not the optimized binary path. Comparing the two complete ROMs is the relevant test for enabling BCD.

## Reproduction

From the source directory after the runner build in the README, with the Stories260K checkpoint already downloaded:

```powershell
python build.py --model stories260k --experimental-clock --out-dir build/bin8
python build.py --model stories260k --experimental-clock --bcd --out-dir build/bcd8
python build.py --model stories260k --experimental-clock --value-bits 4 --out-dir build/mixed
python build.py --model stories260k --experimental-clock --cache-bits 4 --out-dir build/kv4
python tools/verify_decoder.py build/bin8 --prompt "Once upon a time" --batches 2 --quality
python tools/verify_decoder.py build/bcd8 --prompt "Once upon a time" --batches 2
python tools/verify_decoder.py build/mixed --prompt "Once upon a time" --batches 2 --quality
python tools/verify_decoder.py build/kv4 --prompt "Once upon a time" --batches 2 --quality
python tools/bench_bcd.py
```

For a local checkpoint add the same `--checkpoint PATH` to each build and decoder verification command. See each validation directory's `timing.csv` and `verified.json`. Optional `PROFILE_PC=1` writes per-action PC histograms for the bank-zero firmware; these sample the CPU's current PC, not necessarily the beginning of the executing instruction. The extra instrumentation changes wall time, not modeled ticks.

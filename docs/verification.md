# Verification record

These measurements are local checks on the ML620Q909 firmware, not performance claims from the model cards.

## Direct LCD rendering

Rebuild the runner before testing. After boot and each completed key action it checks that bank zero is selected, that the status row stays clear, and that both LCD planes agree pixel for pixel. PBM files come directly from controller memory. The Python tests check the inverted header and selected content instead of reading an SRAM framebuffer.

All nine English hardware profiles passed integer-oracle checks in CasioEmuX. The typed-prompt PBMs matched the buffered firmware, using the old 20-token context on Quasar 3.2-461K for comparison: its new 22-token window changed the generated ending as expected. Both the mixed and four-bit Stories260K cache profiles, the BCD variant and a sampled Stories260K run also matched their previous frames. Daughter's demo and range tests matched all 50 reference frames. Physical LCD refresh and any transient flicker have not been tested.

The linker reported 22,712 bytes of SRAM for Stories260K at the old 65-token window, down from 24,224. The automatic 70-token build uses 24,187 bytes. Daughter's fixed window leaves 2,390 bytes free, previously 878.

## Earlier buffered-renderer tests

- All nine named English models were compiled in both hardware and emulator profiles with LEXIDE Ver.20241126. Hardware images have the 16 code-option bytes at 0xFFF0 and no records in 0xFE00–0xFFEF. Emulator images omit the programming-mode and hardware LCD-clock writes.
- In CasioEmuX, a typed greedy prompt, a sampled preset and an emulator-profile first token were checked for each model. At the end of each verified key action the checker compared the prompt IDs, output transcript, random state, position, winning ID, residual vector, full score or sampling-mass vector and framebuffer against the independent host calculations. Each batch of eight is checked at its endpoint, not with eight separately captured logit arrays.
- The hardware-profile runner uses an instrumented register probe for FLASHSLF and DSPCLK, not an electrical model. It checks stack bounds, the startup delays and the clearing of both nonzero-initialized LCD banks. The English firmware has not been flashed here.
- Each codec was checked on 524 ASCII strings, including punctuation, repeated spaces and all printable characters. The BPE checks use tokenizers 0.21.4 and SentencePiece 0.2.3. The raw-byte models were compared directly with byte IDs. A separate keypad run on QuasarBase-11K typed all 95 printable characters in sequence.
- Both binary and BCD hardware-profile builds were tested on all nine typed prompts. The verifier checks every live cache key, value, packed shift and first-layer flash offset at each captured generation endpoint, in addition to the checks above. See [performance and cache results](optimization.md).
- A 4-bit KV run and an 8-bit K / 4-bit V run on Stories260K each rolled an 8-token cache through 21 positions. Quasar 3.2-256K rolled a 10-token window through 24 positions with a contraction and repeated spaces. Q3 and Q4 weights were also exercised independently. The 698,592-parameter untrained fixture ran in Q3 with 4-bit KV and BCD enabled, a 69-token cache, 312,863 bytes of flash payload and 24,205 bytes of SRAM. Its first generation matched the integer oracle.
- Both original Daughter ROMs and the hardware HEX were unchanged byte for byte. The original demo and range tests passed.
- Additional synthetic fixtures exercised one-layer graphs, a single four-element dot group, a 512-wide Q8 feed-forward input requiring a 32-bit accumulator, 64-wide attention heads, odd numbers of four-weight groups, mixed cache precisions and forced flash/RAM selection. The largest observed stack use in these fixtures was 516 bytes of the 1,536 reserved.

## Quantization fidelity

The table compares floating-point predictions of the imported graph with the corresponding fixed-point Python implementation. It is **not** a linguistic score. The eight short English probes are listed in `tools/verify_decoder.py`. Every sequence was truncated to the selected attention window. Positions include prefix and role IDs, so comparisons across different tokenizers are not directly equivalent. The original graph and fixed implementation share the input adapter. These are not independent runs of each author's original training framework.

| Preset | Positions | Top-1 match | Mean total variation |
|---|---:|---:|---:|
| stories260k | 87 | 96.6% | 0.055 |
| microt-100k | 163 | 93.9% | 0.046 |
| microt-500k | 159 | 88.7% | 0.126 |
| quasar-3.2-11k | 162 | 85.2% | 0.108 |
| quasar-3.2-256k | 109 | 92.7% | 0.050 |
| quasar-3.2-461k | 109 | 45.0% | 0.390 |
| quasar-3.5-100k | 162 | 86.4% | 0.145 |
| quasarbase-11k | 163 | 91.4% | 0.082 |
| quasarbase-256k | 163 | 92.6% | 0.088 |

The 461K chat checkpoint is a fit demonstration, not a recommended default. The smaller 256K chat model preserved the reference much better and retained a longer window. Very small models can repeat or invent facts even when quantization is accurate.

## Commands

For example, after the emulator build described in the README:

```powershell
python build.py --model quasar-3.2-256k --fetch --experimental-clock
python tools/verify_decoder.py build/targets/quasar-3.2-256k/hardware --prompt "How are you?" --batches 2 --quality
python tools/verify_decoder.py build/targets/quasar-3.2-256k/hardware --sample
```

To repeat the optional tokenizer comparisons:

```powershell
python -m pip install tokenizers==0.21.4 sentencepiece==0.2.3
python tools/check_tokenizers.py quasar-3.2-256k
python tools/check_tokenizers.py stories260k --checkpoint PATH_TO_STORIES260K
```

The latter requires the upstream tok512.model in addition to tok512.bin; normal builds do not need the reference library or that file. The runner's built-in boot checks and Windows F4 typing test can be checked separately. Example:

```powershell
build\emu\Daughter.exe --check-english build\targets\stories260k\emulator\model "Hello, world! 0123" build\typing.png
```

This sends real emulated keypad events and dumps the resulting frame and RAM without writing text into SRAM directly. The original Daughter `--check` and `--check-live` tests are for the original default model only.

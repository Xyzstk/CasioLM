# Pocket LM · Casio ML620Q909

Run a small autoregressive model entirely on a ClassWiz calculator with **384 KiB flash, 24 KiB SRAM**. The compiler takes **one checkpoint per firmware image**. The CPU handles text input, tokenization, attention, the rolling cache, sampling, and display. No host inference, external RAM or service is involved.

The original Chinese Daughter firmware is still the default. The new English compiler supports nine pinned checkpoints plus compatible local models. A parameter count is **not** a compatibility test. Architecture, vocabulary, cache, tokenizer, quantization and flash banking all matter.

## Try a story

Run these commands in the source directory with Python 3.12, NumPy 2.1 and Pillow. The inspect command does not require LAPIS or an emulator.

```powershell
python -m pip install -r requirements.txt
python build.py --list-models
python build.py --model stories260k --fetch --inspect
python build.py --model stories260k
```

The first command with `--fetch` downloads only the catalogued model and token data into ignored `checkpoints/`, with SHA-256 verification. Subsequent commands use those local files. To skip downloads, pass `--checkpoint PATH` with an existing folder instead. See [sources](SOURCES.md) and [the manifest](tiny/catalog.json). No bundled checkpoint is needed.

Firmware builds need Windows, LAPIS LEXIDE BuildTools Ver.20241126 and the **ML620909.DCL** device file. The default LEXIDE path is `C:\LAPIS\LEXIDE`. Use `--dcl PATH_TO_CasioDocs_DCL` to select your copy and `--lexide PATH` to override the toolchain location. Keep the checkout on an ASCII path. Use Python without `-O`. Pillow and the Windows fonts used by `emu/skin.py` are optional with `--no-skin` (firmware only).

Open `build/targets/stories260k/emulator/model` in CasioEmuX or use the launcher below. Press **. → − → + → +** to load *Once upon a time*, select greedy decoding and continue for 16 tokens. The verified continuation starts **“, there was a little girl named Lily.”** The default sampling setting produces different text.

## Which model to try

These are linked **hardware profile** measurements from the supplied presets, not just estimates. Flash is occupied bytes before sparse alignment. SRAM includes the reserved 1,536-byte stack. Window = number of recent tokens attended, not characters, and not the maximum training length.

| Preset | Parameters | Weights | Flash B | SRAM B | Window | Intended use |
|---|---:|---|---:|---:|---:|---|
| **stories260k** | 260,032 | Q8 | 312,189 | 24,187 | 70 | Best first story demo; 512 subwords |
| **quasar-3.5-100k** | 102,984 | Q8 | 138,890 | 24,247 | 146 | Small short-chat experiment |
| **quasar-3.2-256k** | 254,400 | Q8 | 315,907 | 24,367 | 46 | Short replies; 2,048 BPE tokens |
| microt-100k | 97,872 | Q8 | 136,346 | 24,336 | 87 | Straightforward byte-wise story completion |
| microt-500k | 498,528 | Mixed | 322,544 | 24,017 | 30 | Larger GELU decoder; shorter history |
| quasar-3.2-11k | 11,088 | Q8 | 37,758 | 16,237 | 256 | Fast keypad / chat-template tests |
| quasar-3.2-461k | 460,608 | Q4 | 303,236 | 23,665 | 22 | Stress test; substantial numerical drift |
| quasarbase-11k | 10,896 | Q8 | 35,040 | 16,149 | 256 | Minimal byte decoder, useful for porting |
| quasarbase-256k | 252,864 | Q8 | 302,836 | 24,129 | 36 | Byte-level base model, not instruction-tuned |

All nine were built and run in CasioEmuX. For **quasar-3.2-256k**, a keypad-entered `How are you?` with greedy decoding returned `I'm doing well, thanks for asking! How about you?`. These are small generative experiments, not reliable question-answering systems. See [test results](docs/verification.md) for the full measurements and limitations.

## Longer context and faster inference

Both renderers draw directly into LCD memory, freeing 1,512 SRAM bytes at a fixed window. The planner automatically spends the extra space on history. Default builds retain 8-bit keys and values. Stories260K fits 70 tokens by default, 90 with `--value-bits 4`, or 138 with `--cache-bits 4`. The last setting seriously degrades predictions. Neither option changes the precision of the weights.

The default decoder uses binary division. `--bcd` enables an experimental ML620Q909 coprocessor path for RMSNorm and attention division only. It is not needed for the speed and SRAM improvements. See [measurements and reproduction](docs/optimization.md) for the tradeoffs.

## English controls

| Calculator | Desktop keypad | Action |
|---|---|---|
| 2–9, then a slot | Same digits | Select a letter: 2 1 = a, 2 2 = b, 2 3 = c; 7 and 9 have four slots |
| SHIFT or ← / → | Left Shift or arrows | Toggle uppercase for the next character |
| 0 / 1 | Same | Insert a space / open punctuation |
| Digit 1–9 then 0 | Same | Type that digit |
| ×10ˣ, then 0 | F3, then 0 | Type a zero. Repeat ×10ˣ before selecting a slot for more symbols |
| DEL / AC | Backspace / Space or Esc | Cancel a group, return to editing or delete a character / clear text |
| . / ÷ | . / / | Load the preset prompt / show help |
| EXE / + / Ans | Enter / + / F2 | Generate 1 / 8 / 32 tokens; hold AC to interrupt |
| − / × | − / T | Toggle greedy TOP1 / open temperature and seed settings |
| ↑ / ↓ | Same | Scroll output; in setup change temperature by 0.25 |
| ← / → in setup | Same | Adjust by 0.05; optional seed 0–999; EXE applies, AC cancels |

On the custom Windows launcher, **F4** toggles plain keyboard entry. Type printable ASCII; Enter predicts and Ctrl+Enter runs eight tokens. Exit typing mode with F4 before using numeric menus. Wait for the last queued character to appear. The desktop synthesizes physical keypresses; the ROM still tokenizes the prompt. A chat reply is separated by `>`. A vertical bar represents a newline. Non-ASCII output bytes display as `?`. The history viewer retains the last 256 generated bytes, separate from the attention cache.

Inputs are limited to 96 printable ASCII characters by default. English tokenization happens when generation starts; editing the prompt discards the previous completion. A short prompt plus its control tokens may take several seconds to process. After EOS, EXE retries the prompt. Generation uses a rolling KV cache until the model's position limit (at most 1,024). It does not promise the original model's full context.

## Emulator and tests

The source tree excludes executables and vendored dependencies. Build with the pinned CasioEmuX checkout, Lua 5.3.6 sources, MinGW-w64 GCC/G++ and optional windres:

```powershell
python emu/build_runner.py PATH_TO_CasioEmuX --lua-src PATH_TO_LUA/src -j 4
build\emu\Daughter.exe --model build\targets\stories260k\emulator\model
python tools/verify_decoder.py build/targets/stories260k/emulator --prompt "Once upon a time" --quality
```

The test runner checks actual ROM buffers. `--sample` tests stochastic decoding; the default is greedy. Add `--checkpoint PATH` when you supplied an external checkpoint. See [porting guide](docs/porting.md) for formats, quantization, and testing your own model.

## Physical calculator

```powershell
python build.py --model stories260k --experimental-clock
```

The combined sparse file is `build/targets/stories260k/hardware/stories260k-ML620Q909.hex`. The option is explicitly opt-in. It uses the same user-tested ML620Q909 clock pattern, FLASHSLF write and LCD waits as the Daughter firmware. The English builds were **not** verified on physical hardware. The emulator checks register writes but cannot confirm oscillator stability, voltage or LCD power behavior. Preserve the original option/test area and check the programmer's erase behavior: omitted HEX addresses can still be erased. Never program the padded emulator binary or the intermediate bank-zero HEX as a whole-chip image.

## Original Daughter workflow

```powershell
python emu/skin.py
python build.py --checkpoint PATH_TO_DAUGHTER
python build.py --experimental-clock
python tools/verify.py --experimental-clock --scenarios demo range
```

No `--model` selects Daughter, which keeps the original ID-based Chinese input, 128-token history and sampler. Direct LCD rendering leaves 2,390 bytes of SRAM unallocated. The checkpoint has no stated model license, so the English demos and source archive exclude Daughter weights. See [NOTICE.md](NOTICE.md).

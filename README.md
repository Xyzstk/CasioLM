# Daughter on the ML620Q909

Bare-metal, integer-only inference for OpenAI's small Daughter EIM1 poetry model on Casio ClassWiz hardware.

This repository contains the firmware source, fixed-point kernels, model exporter, LCD/keyboard code, and emulator test tools. It deliberately does **not** include generated ROMs, packed model weights, desktop binaries, or vendored third-party source trees.

## Requirements

- Python 3.12+
- `pip install -r requirements.txt`
- LAPIS/LEXIDE BuildTools Ver.20241126
- ML620Q909.DCL from CasioDocs
- A separate checkout of `Sauers/daughter-eim1`
- A separate CasioEmuX checkout for emulator testing
- MinGW-w64 GCC/G++, `windres`, and Node.js for the desktop test frontend

## Build the model and firmware

First generate the optional desktop skin:

```powershell
python emu/skin.py
```

Then export the checkpoint and build the experimental hardware profile:

```powershell
python build.py --checkpoint PATH_TO_daughter-eim1 --experimental-clock
```

The combined sparse HEX is written to `experimental/Daughter-ML620Q909-2083-Temp.hex`.

The build includes the user-tested code-option bytes:

```text
75 02 1E 0C 44 00 32 37 3B 21 10 00 7C 00 00 00
```

It writes `FLASHSLF = 1` during reset, waits for LCD power stabilization, clears both LCD banks, and then enables the display.

The checkpoint is not bundled because its model license is unspecified. `tools/export.py` verifies the expected EIM1 configuration and checkpoint hashes before generating packed weights.

## Emulator build

Build the headless runner and optional desktop launcher against a separate CasioEmuX checkout:

```powershell
python emu/build_runner.py PATH_TO_CasioEmuX --lua-src PATH_TO_lua-5.3.6/src -j 4
```

The generated binaries appear under `emu/build/`. The emulator does not simulate the physical clock-option voltage behavior; the runner only checks that the firmware writes `FLASHSLF` and executes the LCD startup sequence.

## Validation

```powershell
python tools/verify.py --experimental-clock --runner emu/build/runner.exe --scenarios manual demo edge copy range steps
python tools/sweep.py --runner emu/build/runner.exe --out build/sweep -j 3
node tools/compare.mjs PATH_TO_OFFICIAL_SAMPLER.html build/sweep/comparison.json build/sweep/paired.json
```

The validation suite checks integer logits, temperature-adjusted masses, sampling, hidden states, packed histories, LCD contents, stack bounds, LCD-bank clearing, and the 20.83 MHz startup profile.

## Controls

- `.` loads `~今夜的月`.
- `×` opens temperature setup.
- Left/right adjust by `0.05`; up/down adjust by `0.25`.
- `EXE` applies the setting; `AC` cancels.
- Entering up to three digits in setup selects a reproducible random seed.
- `-` toggles TOP1 versus sampled output.
- `+` generates eight characters.

## Results

The checked-in `results/` files are compact evidence from the reference run. Temperature comparisons are intentionally kept separate from source and generated ROM output.

The official sampler uses temperature `0.85` by default. In 60 matched emulator runs, `0.65–0.85` produced the best balance of repetition and coherence; this is not a model-quality benchmark.

## Licensing and provenance

No license is granted for the EIM1 model or derived model weights by this repository. Review the checkpoint author's terms before redistributing `model.safetensors`, packed banks, or ROMs.

The firmware and scripts in this repository are unpublished project code. Third-party notices and provenance are in `SOURCES.md`; GNU Unifont's applicable license is in `assets/OFL-1.1.txt`.

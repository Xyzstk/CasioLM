# Sources and notices

The English workflow pins raw data files in [tiny/catalog.json](tiny/catalog.json). Each entry contains the repository ID, immutable revision, file digests and the license identifier reported by the upstream card. Downloads are opt-in. No model-provided Python or template code is executed.

- [Andrej Karpathy, tinyllamas / stories260K](https://huggingface.co/karpathy/tinyllamas/tree/0bd21da7698eaf29a0d7de3992de8a46ef624add/stories260K) — MIT. Legacy FP32 storage order and vocabulary format follow [llama2.c](https://github.com/karpathy/llama2.c). Uses the 512-piece TinyStories tokenizer, not a general Llama tokenizer.
- [Convergent, Quasar 3.5-100K](https://huggingface.co/Convergent-ch/Quasar-3.5-100K), [3.2-11K](https://huggingface.co/Convergent-ch/Quasar-3.2-11K), [3.2-256K](https://huggingface.co/Convergent-ch/Quasar-3.2-256K) and [3.2-461K](https://huggingface.co/Convergent-ch/Quasar-3.2-461K) — Apache-2.0. Llama-style chat checkpoints with ByteLevel BPE. The template is implemented explicitly; the MCU does not run Jinja.
- [QuasarBase 11K](https://huggingface.co/Convergent-ch/QuasarBase-11K) and [QuasarBase 256K](https://huggingface.co/Convergent-ch/QuasarBase-256K) — Apache-2.0. The byte IDs, interleaved rotation and fused QKV / gate-up layouts follow the accompanying model.py.
- [MicroT 100K](https://huggingface.co/llaa33219/MicroT-test1-100K-TinyStories) and [MicroT 500K](https://huggingface.co/llaa33219/MicroT-test1-500K-TinyStories) — Apache-2.0. The [v88 implementation](https://github.com/llaa33219/MicroMixer-4/blob/main/src/model_v88_transformer.py) and its byte tokenizer define the graph; both presets use epoch 2, the third checkpoint.
- The original project's [CasioDocs](https://github.com/Xyzstk/CasioDocs) and [CasioEmuX](https://github.com/Xyzstk/CasioEmuX) sources are external dependencies; the specific revisions are below.

- **Daughter EIM1:** `Sauers/daughter-eim1`, revision `1b49d8f5743cfd0d6be303f63105ca12a6844371`. The original checkpoint SHA-256 is `7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90`. Its model card does not state a model license. This repository does not redistribute the checkpoint or derived packed weights.
- **MCU documentation:** `Xyzstk/CasioDocs`, revision `f7384aa0f15cb1a64f83b4b240381fc5a12e39c8`, especially `DCL/ML620909.DCL`, the ML620Q909 manual, and the `bad_apple` LCD startup example.
- **Emulator:** `Xyzstk/CasioEmuX`, stable revision `c887be7c956ddd970abb82e7a40a186c9c4e4289`. It is an external build dependency and is not vendored here. Follow its license and dependency notices when building the emulator frontend.
- **GNU Unifont 16.0.04:** the embedded 16×16 glyph subset is covered by the SIL Open Font License 1.1 in `assets/OFL-1.1.txt`. The source archive SHA-256 is `f9c8c7802453f47be02677176AEAC2342EE96D354FAD7A26CEDCCE48E68E1D9F`.
- **Lua 5.3.6, SDL 2.26.4, SDL_image 2.6.3, WinEditLine and GCC runtime:** external emulator build dependencies. Their notices must be obtained and retained from the corresponding upstream distributions.

No original Casio calculator firmware or ROM is included. No hardware programmer is invoked by any script in this repository.

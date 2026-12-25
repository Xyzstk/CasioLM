# Sources and notices

- **Daughter EIM1:** `Sauers/daughter-eim1`, revision `1b49d8f5743cfd0d6be303f63105ca12a6844371`. The original checkpoint SHA-256 is `7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90`. Its model card does not state a model license. This repository does not redistribute the checkpoint or derived packed weights.
- **MCU documentation:** `Xyzstk/CasioDocs`, revision `f7384aa0f15cb1a64f83b4b240381fc5a12e39c8`, especially `DCL/ML620909.DCL`, the ML620Q909 manual, and the `bad_apple` LCD startup example.
- **Emulator:** `Xyzstk/CasioEmuX`, stable revision `c887be7c956ddd970abb82e7a40a186c9c4e4289`. It is an external build dependency and is not vendored here. Follow its license and dependency notices when building the emulator frontend.
- **GNU Unifont 16.0.04:** the embedded 16×16 glyph subset is covered by the SIL Open Font License 1.1 in `assets/OFL-1.1.txt`. The source archive SHA-256 is `f9c8c7802453f47be02677176AEAC2342EE96D354FAD7A26CEDCCE48E68E1D9F`.
- **Lua 5.3.6, SDL 2.26.4, SDL_image 2.6.3, WinEditLine and GCC runtime:** external emulator build dependencies. Their notices must be obtained and retained from the corresponding upstream distributions.

No original Casio calculator firmware or ROM is included. No hardware programmer is invoked by any script in this repository.

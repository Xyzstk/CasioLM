# Publishing notes

This source repository intentionally excludes generated model images and original weights:

- `model.safetensors` and generated packed model banks;
- `model/rom.bin` and generated Intel HEX files;
- CasioEmuX, Lua, SDL, GCC, and LAPIS binaries;
- original Casio calculator firmware and ROMs.

The Daughter EIM1 checkpoint's model card does not state a license. Do not publish derived weights or a firmware image containing those weights until redistribution rights are clear.

The nine English presets are independent of Daughter. Their source revisions, file digests and model-card license identifiers are recorded in `tiny/catalog.json`. No license is implied for an arbitrary checkpoint. An image includes transformed model data; preserve applicable notices when sharing builds. The English compiler does not use the Daughter checkpoint.

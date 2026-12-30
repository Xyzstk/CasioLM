# Porting another model

## Inspect first

```powershell
python build.py --model auto --checkpoint PATH --inspect
python build.py --model auto --checkpoint PATH --context 24 --cache-bits 8 --out-dir build/my-model
python tools/verify_decoder.py build/my-model --checkpoint PATH --prompt "Hello!" --quality
```

Use a dedicated output directory per checkpoint/profile, especially with `auto`. The planner loads local data only. It checks dimensions and tensor names, packs weights and token data, chooses an attention window and reports an SRAM estimate. It does not invoke LEXIDE in inspect mode. The linker and post-link checks are definitive. Inspect cannot predict text quality or the exact code footprint.

## Recognized contracts

- **Legacy llama2.c v0:** model.bin (also stories260K.bin) and tok<VOCAB>.bin. Seven signed little-endian 32-bit header fields, legacy FP32 ordering including the reserved rotary tables, interleaved Q/K pairs and SentencePiece-style BPE. V1, V2, GGUF and pickle are not supported. This input path expects the usual byte fallback IDs 3–258. It handles English ASCII and normalizes runs of spaces.
- **Hugging Face Llama:** config.json, one model.safetensors (F32, FP16 or BF16) and tokenizer.json. Standard bias-free RMSNorm, full unscaled RoPE, grouped or ordinary causal attention, gated SiLU FFN. Hidden width must equal heads × head dimension. No sliding attention, LoRA, MoE or model-specific code. Supports tied or separate output weights. Q/K are reordered from half-split to adjacent rotary pairs at export.
- **QuasarBase:** config.json with a QuasarBase- name and the native fused qkv and gate_up matrices. UTF-8 byte IDs 0–255; BOS 256, EOS 257. The editor accepts printable ASCII.
- **MicroT v88:** epoch_2.safetensors alone, tied 256-way embedding, 16-wide heads, split-half RoPE, exact GELU graph with a fixed-point lookup approximation, logit clipping at ±30. Input is BOS 1 then raw printable bytes. EOS 2 stops.
- **Daughter:** use the original separate adapter. Descriptor folding, shifted attention, copy probabilities and four-bit hidden history are specific to this graph, not standard KV attention.

The HF adapter expects GPT-style ByteLevel BPE with all bytes, no normalizer, no unseen template code, no prefix-space insertion and no dropout. Only ordinary ASCII prompt text is tokenized; literal markup does not inject role tokens. With the Quasar role markers, `--mode auto` inserts BOS, user, newline, text, end, newline, assistant, newline. `--mode complete` forces plain BOS+text and `--mode chat` requires the recognized markers. EOS and the chat end marker stop generation. This is single-turn prompting, not a full chat application.

### Explicit character vocabulary

A local mcu_tokenizer.json overrides the normal codec for a compatible graph. Use the exact ID ordering the model learned. The schema below is illustrative for a six-row head; the unknown character maps to ID 0 and is masked during generation.

```json
{
  "pieces": ["<unk>", "<bos>", "<end>", "a", "b", " "],
  "special": [0, 1, 2],
  "prefix": [1],
  "suffix": [],
  "stop": [2],
  "unk": 0
}
```

All non-special entries must be unique single ASCII characters. Do not substitute a character vocabulary for a model trained on subwords. A tokenizer maps input into the learned IDs; it cannot retrain the embedding.

## Flash and SRAM

The build stores code, metadata, norm coefficients and lookup tables in bank zero. The data range is 0x10000–0x5DFFF: 319,488 bytes. A tokenizer occupies the start of bank one. Matrices can cross banks but an individual row never does. Each row uses a signed sum, a scale and a little-endian packed stream. Row bytes = 4 + round_up_even(columns × bits / 8). All matrices count, including an untied head. The image also includes per-bank gaps.

Automatic packing tries Q8, mixed (Q8 embedding/output, Q4 layers), Q4, then Q3 if compatible. Use `--precision q8`, `q4`, or `q3` to enforce one choice. Q3 is a capacity option, not a promise of accuracy. Width and FFN dimensions must be multiples of four, or eight for Q3. Current limits: width 192, FFN 512, 16 layers, head size 64, maximum vocabulary 4,096, and a tokenizer fitting a 64 KiB bank. These limits are individual maxima; they cannot all fit simultaneously.

Let K and V be the vector sizes in bytes: KV width times the respective precision divided by eight. Each cached layer stores K + V + 1 bytes per position. The extra byte holds both power-of-two shifts (low nibble K, high nibble V). `--cache-bits` sets both precisions, and `--value-bits` can override V. Both accept 4 or 8. Weights are independent of this setting.

With `--value-cache auto` the exporter uses spare flash if the entire first-layer value table fits contiguously in a single bank after the packed weights and V exceeds two bytes. Values at that layer depend only on the token, not the position or prefix. The table occupies vocabulary × (V + 1) bytes. The first layer then stores a two-byte offset in place of V, saving V − 2 SRAM bytes per position. The keys still receive RoPE and are not deduplicated. `--value-cache ram` disables the optimization; `--value-cache flash` requires a fit. The table is derived from the quantized graph and does not change the mathematical result. It never causes the compiler to downgrade weights to make room.

The planner reports `cache_row_bytes` across all layers. The rolling window is capped at 256. The same aligned SRAM workspace holds the normalized vector, attention scratch, feed-forward scratch or final logits at different times. The residual, packed input, prompt and 1,536-byte stack remain separate. The linker is authoritative. Reducing the context frees SRAM, not flash.

The LCD controller supplies its own memory. Physical row zero at 0xF800 is for status indicators. The 63 pixel rows begin at 0xF820, with 24 usable bytes per 32-byte stride. Startup waits for LCD power and clears both complete planes before enabling display. Normal redraws clear and draw each plane separately, skipping row zero and all padding. The progress counter overwrites just three glyphs per plane. Both paths restore bank zero.

The compiler uses deterministic calibration to choose the residual scale; unusually large activations can still saturate. Use `--quality` on each checkpoint. An 8-bit key with a 4-bit value often outperforms the opposite choice, but compare on the actual graph. The [optimization notes](optimization.md) include the coprocessor experiment and arithmetic bounds.

## Extending a graph

1. Add a data-only adapter in tiny/architecture.py that returns Decoder with Shape, the embedding, per-layer named matrices, final norm and classifier. Use canonical output-by-input matrix orientation, contiguous GQA groups and interleaved rotary Q/K.
2. Add or reuse the tokenization contract in tiny/tokenization.py and implement any new runtime behavior in firmware/codec.c. The C input travels through the physical key matrix, never a host-side token shortcut.
3. For a new operation, update tiny/reference.py (floating-point graph), tiny/integer.py (integer oracle), tiny/packing.py and tiny/compiler.py (layout and generated tables), and the matching C or assembly kernels in firmware/. Disable the first-value table if the first V projection ever depends on more than token identity. Different architectures need actual operators, not only a new config entry.
4. Check at least one full prediction and one sampled batch in the emulator. Test prompt editing, unknown characters, EOS, window wrap, and a clean build. Use a named manifest entry only after pinning the data revision and hashes.

## Reproduce the upper-bound fixture

```powershell
python tools/capacity_fixture.py build/test-model
python build.py --model auto --checkpoint build/test-model --cache-bits 4 --out-dir build/test-target
python tools/verify_decoder.py build/test-target --checkpoint build/test-model --prompt a --batches 0
```

This command creates a deterministic **untrained** Llama-shaped graph with 698,592 parameters and a small character vocabulary. It tests three-bit packing, cross-bank reads and the end-to-end path, not useful language. It is deliberately not a catalog preset.

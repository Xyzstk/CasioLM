"""Prepare a validated, bank-aligned, read-only model image for the ML620Q909."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from checkpoint import folded, load

ROOT = Path(__file__).resolve().parents[1]
BUILD = ROOT / "build"
BANK_SIZE = 65536
TILE_BYTES = 10240
GROUP = 32
GLYPHS = 0x47800
EMBED = 0x50000
CONFIG_HASH = "235143e76edce1f47d140588ad302ddfbb6253272e4135ab9d6f08480bd889e7"
CENTERS = np.array([-90,-67,-52,-40,-30,-21,-12,-4,4,12,21,30,40,52,67,90])
MATRICES = []
for layer in range(2):
    for head in range(2):
        MATRICES.extend(f"layers.{layer}.heads.{head}.{part}" for part in ("score0","score1","mix"))
    MATRICES.extend(f"layers.{layer}.{part}" for part in ("first","second"))
MATRICES.extend(["pointer.score0","pointer.score1","output"])

def fit_groups(values):
    rows = values.reshape(-1, GROUP)
    magnitude = np.sqrt((rows * rows).mean(1, keepdims=True))
    assert np.all(magnitude > 0)
    best = np.full_like(magnitude, np.inf)
    codes = np.zeros_like(rows)
    scale = np.zeros_like(magnitude)
    for radius in np.linspace(1.6, 4.1, 40):
        step = magnitude * radius / 7.5
        quant = np.clip(np.rint(rows/step), -8, 7)
        step = (rows*quant).sum(1, keepdims=True) / (quant**2).sum(1, keepdims=True)
        error = ((quant*step - rows)**2).sum(1, keepdims=True)
        codes = np.where(error < best, quant, codes)
        scale = np.where(error < best, step, scale)
        best = np.minimum(error, best)
    return codes.astype(np.int64), scale[:,0]

def factor(name):
    if name.endswith(".first"):
        return 64 / 32
    if name.endswith(".second"):
        return 2048 / 64
    if name.endswith(".mix"):
        return 2048 / 32
    if name == "output":
        return 256 / 32
    return 512 / 32

def pack_matrix(values, name):
    quant, scale = fit_groups(values)
    multiplier = np.rint(scale * factor(name) * 65536).astype(np.int64)
    maximum = (np.abs(quant).sum(1) * 128 * multiplier).reshape(-1,4).sum(1).max()
    if multiplier.max() > 32767 or multiplier.min() < 1 or maximum + 32768 >= 2**31:
        raise ValueError((name, multiplier.min(), multiplier.max(), maximum))
    codes = quant + 8
    packed = np.empty((len(quant),20), np.uint8)
    packed[:,:16] = codes[:,::2] | (codes[:,1::2]<<4)
    packed[:,16:18] = (-128*quant.sum(1)).astype("<i2").view("u1").reshape(-1,2)
    packed[:,18:20] = multiplier.astype("<i2").view("u1").reshape(-1,2)
    return packed.tobytes(), int(maximum)

def integers(data):
    return np.rint(data).astype(np.int64)

def make_tables(weights):
    norma = np.sqrt(np.mean(weights["input"]**2, axis=1) + 1e-6)
    inputs = np.clip(integers(weights["input"] * 32 / norma[:,None]), -128, 127) + 128
    codes = np.abs(np.arange(-128,128)[:,None] - CENTERS[None,:]).argmin(axis=1)
    decoded = CENTERS + 128
    pairs = np.arange(256)
    tables = {
        "input_rms": ("u16",integers(norma*32768)),
        "bias": ("i16",integers(weights["bias"][0] * 256)),
        "position": ("i16",np.hstack([integers(weights[f"position.{head}"][-1,::-1] * 256) for head in range(3)])),
        "encode_cache": ("u8",codes),
        "decode_cache": ("u16",decoded[pairs & 15] + (decoded[pairs >> 4]<<8)),
        "exps": ("u16",integers(65535*np.exp(-np.arange(769)/64))),
    }
    return inputs.astype(np.uint8).tobytes(), tables

def header(tables):
    result = []
    for name, (kind, values) in tables.items():
        result.append(f"const {kind} {name}[{len(values)}] = {{")
        for offset in range(0,len(values),12):
            result.append("    " + ", ".join(str(int(val)) for val in values[offset:offset+12]) + ",")
        result.append("};")
    return "\n".join(result)+"\n"

def export(folder):
    folder = Path(folder)
    if hashlib.sha256((folder / "config.json").read_bytes()).hexdigest() != CONFIG_HASH:
        cfg = (folder/"config.json").read_text(encoding="utf8")
        if hashlib.sha256(cfg.encode("utf8")).hexdigest() != CONFIG_HASH:
            raise ValueError("Unexpected vocabulary or configuration")
    weights, vocab = load(folder)
    matrices = folded(weights)
    image = bytearray([255]) * (6*BANK_SIZE)
    regions = {}
    def write(name, address, data):
        stop = address+len(data)
        assert address >= 0x10000 and stop <= 0x5E000 and (address>>16)==((stop-1)>>16)
        assert all(stop <= other["offset"] or address >= other["offset"]+other["size"] for other in regions.values())
        image[address:stop] = data
        regions[name] = {"offset":address,"size":len(data)}
    for index, name in enumerate(MATRICES):
        location = BANK_SIZE * (1 + index//6) + (index%6) * TILE_BYTES
        data, bound = pack_matrix(matrices[name], name)
        assert len(data) == (3 if name == "output" else 1)*TILE_BYTES
        write(name,location,data)
        regions[name]["abs_accumulator_bound"] = bound
    inputs,tables = make_tables(weights)
    write("normalized_lookup",EMBED,inputs)
    glyph_file = ROOT/"assets"/"glyphs.bin"
    if glyph_file.exists():
        glyph_data=glyph_file.read_bytes()
        assert len(glyph_data) == 384*32
        write("glyphs",GLYPHS,glyph_data)
    BUILD.mkdir(exist_ok=True)
    (BUILD/"banks.bin").write_bytes(image)
    (BUILD/"tables.h").write_text(header(tables),encoding="ascii")
    (BUILD/"tables.json").write_text(json.dumps({name:values.tolist() for name,(_,values) in tables.items()}))
    (BUILD/"regions.json").write_text(json.dumps(regions,indent=2)+"\n")
    print("Packed model + external tables:",sum(item["size"] for item in regions.values()),"bytes")
    return vocab

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint",type=Path)
    export(parser.parse_args().checkpoint)

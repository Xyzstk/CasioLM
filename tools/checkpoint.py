"""Read the pinned checkpoint without executing any remote model code."""
from pathlib import Path
import hashlib
import json
import struct
import numpy as np

MODEL_HASH = "7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90"
HEADS = [f"layers.{layer}.heads.{head}" for layer in range(2) for head in range(2)]

def load(folder):
    folder = Path(folder)
    raw = (folder / "model.safetensors").read_bytes()
    if hashlib.sha256(raw).hexdigest() != MODEL_HASH:
        raise ValueError("Expected the Sauers/daughter-eim1 step 400 safetensors file")
    start = 8 + struct.unpack_from("<Q", raw)[0]
    weights = {}
    for key, desc in json.loads(raw[8:start]).items():
        if key == "__metadata__":
            continue
        assert desc["dtype"] == "F32"
        lo, hi = desc["data_offsets"]
        weights[key] = np.frombuffer(raw[start+lo:start+hi], "<f4").astype(np.float64).reshape(desc["shape"])
    vocab = json.loads((folder / "config.json").read_bytes())["vocab"]
    assert len(vocab) == len(set(vocab)) == 384
    assert sum(mat.size for mat in weights.values()) == 638976
    for key in ("input", "output"):
        weights[key] = (weights[key+".word"] + weights[key+".meaning"] @ weights["descriptors"]).T
    assert np.all(weights["bias"] == weights["bias"][0])
    for head in range(3):
        pos = weights[f"position.{head}"]
        assert not any(np.ptp(pos.diagonal(-step)) for step in range(128))
    return weights, vocab

def folded(weights):
    matrices = {}
    for name in HEADS + ["pointer"]:
        for part, start in enumerate((0, 64)):
            queries = weights[name+".q"][start:start+64]
            keys = weights[name+".k"][start:start+64]
            matrices[name+f".score{part}"] = keys.T @ queries / np.sqrt(128)
        if name != "pointer":
            matrices[name+".mix"] = weights[name+".o"] @ weights[name+".v"]
    for layer in range(2):
        for suffix in ("first", "second"):
            name = f"layers.{layer}.{suffix}"
            matrices[name] = weights[name]
    matrices["output"] = weights["output"]
    return matrices

def rmsnorm(values):
    return values / np.sqrt(np.mean(values**2, axis=-1, keepdims=True) + 1e-6)

def softmax(scores):
    mass = np.exp(scores - scores.max(axis=-1, keepdims=True))
    return mass / mass.sum(axis=-1, keepdims=True)

def original(weights, ids):
    """Independent vectorized NumPy translation of daughter.py, before any folding."""
    def scores(hidden, name, head):
        queries = hidden @ weights[name+".q"].T
        keys = hidden @ weights[name+".k"].T
        keys[:, :64] = np.vstack((np.zeros(64), keys[:-1,:64]))
        raw = queries @ keys.T / np.sqrt(128) + weights[f"position.{head}"][:length,:length]
        return np.where(np.tri(length, dtype=bool), raw, -np.inf)

    length = len(ids)
    assert 0 < length <= 128
    state = weights["input"][ids]
    for layer in range(2):
        hidden = rmsnorm(state)
        update = 0
        for head in range(2):
            name = f"layers.{layer}.heads.{head}"
            prob = softmax(scores(hidden, name, head))
            update = update + prob @ (hidden @ weights[name+".v"].T) @ weights[name+".o"].T
        state = state + update
        relu = np.maximum(0, rmsnorm(state) @ weights[f"layers.{layer}.first"].T)
        state = state + relu @ weights[f"layers.{layer}.second"].T
    final = rmsnorm(state)
    logits = final @ weights["output"].T + weights["bias"][:length]
    both = softmax(np.hstack([logits, scores(final, "pointer", 2)]))
    probs = both[:,:384].copy()
    for index, token in enumerate(ids):
        probs[:,token] += both[:,384+index]
    probs[:,1] = 0
    return probs / probs.sum(axis=1, keepdims=True)

def prompts(vocab, seed, count, size=128):
    rng = np.random.default_rng(seed)
    texts = ["~今夜的月，春風又來了。\n我愛你，你愛我嗎？", "~我問你，你問我。誰知我的心？",
             "~明月照我，花落雨聲。", "~你還記得我嗎？我還記得你。", "~春風吹過，秋月歸來。",
             "~我的名字，我的名字，你的名字，你的名字。", "~一二三四，三二一。", "~雪花，梨花，桃花，花。"]
    for index in range(count):
        prefix = [vocab.index(char) if char in vocab else 1 for char in texts[index%len(texts)]]
        mode = index % 4
        if mode == 0:
            ids = (prefix + (prefix[1:] * size))[:size]
        elif mode == 1:
            ids = (prefix + rng.integers(2,384,size=size).tolist())[:size]
        elif mode == 2:
            ids = (prefix + rng.integers(2,48,size=size).tolist())[:size]
        else:
            ids = (prefix + rng.choice(prefix[1:],size=size).tolist())[:size]
        yield ids

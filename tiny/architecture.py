"""Normalize local, data-only checkpoints into a bias-free decoder graph."""
from dataclasses import dataclass
import json
import math
from pathlib import Path
import struct
import numpy as np


@dataclass(frozen=True)
class Shape:
    width: int
    hidden: int
    layers: int
    heads: int
    kv_heads: int
    vocab: int
    window: int
    theta: float
    epsilon: float
    tied: bool
    activation: str = "swiglu"

    @property
    def head(self):
        return self.width // self.heads

    @property
    def kv(self):
        return self.kv_heads * self.head

    @property
    def parameters(self):
        projections=3 if self.activation=="swiglu" else 2
        block = self.width * (2 + 2*self.width + 2*self.kv + projections*self.hidden)
        return self.width * (self.vocab * (1 if self.tied else 2) + 1) + self.layers * block

    def __post_init__(self):
        for field in ("width", "hidden", "heads", "kv_heads", "layers", "vocab", "window"):
            value = getattr(self, field)
            if type(value) is not int or value < 1:
                raise ValueError(f"{field} must be a positive integer")
        if self.activation not in ("swiglu","gelu"):
            raise ValueError("Unknown feed-forward activation")
        if type(self.tied) is not bool or self.width>192 or self.hidden>512 or self.heads>192 or self.layers>16:
            raise ValueError("Invalid tied flag or shape outside the embedded decoder limits")
        if self.width % self.heads or self.heads % self.kv_heads or self.head % 2:
            raise ValueError("Grouped attention requires divisible heads and even RoPE dimensions")
        if not (1 < self.theta <= 1e9 and 0 < self.epsilon <= 0.01):
            raise ValueError("Unsupported RoPE base or RMS epsilon")
        if self.parameters > 2_000_000:
            raise ValueError(f"{self.parameters:,} parameters: far beyond 384 KiB even at four bits")


@dataclass
class Decoder:
    source: str
    shape: Shape
    embedding: np.ndarray
    blocks: list
    norm: np.ndarray
    classifier: np.ndarray


def read_tensors(path):
    if path.stat().st_size > 12_000_000:
        raise ValueError("Oversized safetensors file; use a single tiny checkpoint")
    data = path.read_bytes()
    length = int.from_bytes(data[:8], "little")
    if not 2 <= length <= min(1_000_000, len(data)-8):
        raise ValueError("Invalid safetensors header. Check for a Git LFS pointer.")
    header = json.loads(data[8:8+length])
    raw = memoryview(data)[8+length:]
    weights = {}
    dtypes = {"F32":"<f4", "F16":"<f2", "BF16":"<u2"}
    for name, item in header.items():
        if name == "__metadata__":
            continue
        start, stop = item["data_offsets"]
        kind = item["dtype"]
        if kind not in dtypes or not 0 <= start < stop <= len(raw):
            raise ValueError(f"Invalid data or unsupported dtype for {name}: {kind}")
        tensor = np.frombuffer(raw[start:stop], dtype=dtypes[kind]).reshape(item["shape"])
        if kind == "BF16":
            tensor = (tensor.astype("<u4") << 16).view("<f4")
        weights[name] = tensor.astype(np.float64)
    return weights


def checked(name, tensor, dims):
    if tensor.shape != dims or not np.isfinite(tensor).all():
        raise ValueError(f"{name} expected finite {dims}, got {tensor.shape}")
    return tensor


def llama_shape(config):
    if config.get("model_type") != "llama" or config.get("hidden_act", "silu") != "silu":
        raise ValueError("Expected a Llama decoder with SiLU, not an arbitrary Transformer")
    if config.get("mlp_bias") or config.get("attention_bias") or config.get("sliding_window"):
        raise ValueError("Bias and sliding-window attention are not supported")
    if config.get("rope_scaling") and config.get("rope_parameters"):
        raise ValueError("Conflicting RoPE configurations")
    rope = config.get("rope_parameters") or config.get("rope_scaling") or {}
    if (rope.get("rope_type", rope.get("type", "default")) != "default"
            or config.get("partial_rotary_factor",1)!=1 or rope.get("partial_rotary_factor",1)!=1):
        raise ValueError("Only unscaled, full-head RoPE is supported")
    heads = config["num_attention_heads"]
    shape = Shape(config["hidden_size"], config["intermediate_size"], config["num_hidden_layers"],
                  heads, config.get("num_key_value_heads", heads), config["vocab_size"],
                  config["max_position_embeddings"], float(rope.get("rope_theta",config.get("rope_theta",10000))),
                  float(config.get("rms_norm_eps",1e-6)), config.get("tie_word_embeddings",False))
    if config.get("head_dim",shape.head) != shape.head:
        raise ValueError("head_dim must equal hidden_size/num_attention_heads")
    return shape


def interleave(tensor,shape):
    return tensor.reshape(-1,2,shape.head//2,shape.width).transpose(0,2,1,3).reshape(tensor.shape)


def read_hf(folder,config):
    shape = llama_shape(config)
    weights = read_tensors(folder/"model.safetensors")
    width, hidden = shape.width, shape.hidden

    def take(name, *dims):
        if name not in weights:
            raise ValueError(f"Missing tensor: {name}")
        return checked(name, weights.pop(name), dims)

    embedding = take("model.embed_tokens.weight",shape.vocab,width)
    blocks = []
    for index in range(shape.layers):
        prefix = f"model.layers.{index}."
        attn, mlp = prefix+"self_attn.", prefix+"mlp."
        blocks.append(dict(
            pre=take(prefix+"input_layernorm.weight",width),
            query=interleave(take(attn+"q_proj.weight",width,width),shape),
            key=interleave(take(attn+"k_proj.weight",shape.kv,width),shape),
            value=take(attn+"v_proj.weight",shape.kv,width),
            out=take(attn+"o_proj.weight",width,width),
            post=take(prefix+"post_attention_layernorm.weight",width),
            gate=take(mlp+"gate_proj.weight",hidden,width),
            up=take(mlp+"up_proj.weight",hidden,width),
            down=take(mlp+"down_proj.weight",width,hidden)))
    norm = take("model.norm.weight",width)
    classifier = embedding
    if not shape.tied or "lm_head.weight" in weights:
        classifier = take("lm_head.weight",shape.vocab,width)
        if shape.tied and not np.array_equal(classifier,embedding):
            raise ValueError("Tied output differs from embeddings")
    if weights:
        raise ValueError(f"Unexpected model tensors: {list(weights)[:5]}")
    return Decoder("hf-llama",shape,embedding,blocks,norm,classifier)


def read_quasar_base(folder,config):
    shape = Shape(config["dim"],config["mlp"],config["layers"],config["heads"],config["heads"],
                  config["vocab"],config["ctx"],config["rope_theta"],1e-6,True)
    if shape.vocab!=260:
        raise ValueError("QuasarBase byte checkpoints require 260 tokens")
    weights = read_tensors(folder/"model.safetensors")
    width,hidden = shape.width,shape.hidden

    def take(name,*dims):
        return checked(name,weights.pop(name),dims)

    embedding = take("emb.weight",shape.vocab,width)
    norm = take("norm.weight",width)
    blocks = []
    for index in range(shape.layers):
        prefix=f"blocks.{index}."
        query,key,value=np.split(take(prefix+"qkv.weight",3*width,width),3)
        gate,up=np.split(take(prefix+"gate_up.weight",2*hidden,width),2)
        blocks.append(dict(
            pre=take(prefix+"n1.weight",width),query=query,key=key,value=value,
            out=take(prefix+"o.weight",width,width),post=take(prefix+"n2.weight",width),
            gate=gate,up=up,down=take(prefix+"down.weight",width,hidden)))
    if weights:
        raise ValueError(f"Unexpected QuasarBase tensors: {list(weights)[:5]}")
    return Decoder("quasar-base",shape,embedding,blocks,norm,embedding)


def read_microt(path):
    weights=read_tensors(path)
    vocab,width=weights["embed.weight"].shape
    hidden=weights["blocks.0.mlp.fc1.weight"].shape[0]
    layers=sum(name.endswith("norm1.weight") for name in weights)
    if vocab!=256 or width%16:
        raise ValueError("MicroT v88 requires 256 byte tokens and 16 channels per head")
    shape=Shape(width,hidden,layers,width//16,width//16,vocab,1024,10000.0,1e-6,True,"gelu")
    def take(name,*dims):
        return checked(name,weights.pop(name),dims)
    embedding=take("embed.weight",256,width)
    norm=take("out_norm.weight",width)
    blocks=[]
    for index in range(layers):
        prefix=f"blocks.{index}."
        blocks.append(dict(pre=take(prefix+"norm1.weight",width),
            query=interleave(take(prefix+"attn.q_proj.weight",width,width),shape),
            key=interleave(take(prefix+"attn.k_proj.weight",width,width),shape),
            value=take(prefix+"attn.v_proj.weight",width,width),
            out=take(prefix+"attn.o_proj.weight",width,width),
            post=take(prefix+"norm2.weight",width),
            up=take(prefix+"mlp.fc1.weight",hidden,width),
            down=take(prefix+"mlp.fc2.weight",width,hidden)))
    if weights:
        raise ValueError(f"Unexpected MicroT tensors: {list(weights)[:5]}")
    return Decoder("microt-v88",shape,embedding,blocks,norm,embedding)


def read_legacy(path):
    if not 28 <= path.stat().st_size <= 12_000_000:
        raise ValueError("Expected a small llama2.c legacy FP32 file")
    raw = path.read_bytes()
    width,hidden,layers,heads,kv_heads,vocab,window=struct.unpack_from("<7i",raw)
    shape = Shape(width,hidden,layers,heads,kv_heads,abs(vocab),window,10000.0,1e-5,vocab>0)
    cursor=28
    if len(raw)!=28+4*(shape.parameters+window*shape.head):
        raise ValueError("llama2.c v0 length mismatch; v1/v2, GGUF and pickle are not accepted")

    def take(*dims):
        nonlocal cursor
        total=math.prod(dims)
        data=np.frombuffer(raw,"<f4",count=total,offset=cursor).astype(np.float64)
        cursor+=total*4
        return checked("legacy tensor",data.reshape(dims),dims)

    embedding=take(shape.vocab,width)
    stacked=dict(pre=take(layers,width),query=take(layers,width,width),
                 key=take(layers,shape.kv,width),value=take(layers,shape.kv,width),
                 out=take(layers,width,width),post=take(layers,width),
                 gate=take(layers,hidden,width),down=take(layers,width,hidden),
                 up=take(layers,hidden,width))
    blocks=[{name:tensor[index] for name,tensor in stacked.items()} for index in range(layers)]
    norm=take(width)
    cursor+=4*window*shape.head
    classifier=embedding if shape.tied else take(shape.vocab,width)
    return Decoder("llama2.c-v0",shape,embedding,blocks,norm,classifier)


def load(folder):
    folder=Path(folder)
    if not folder.is_dir():
        raise ValueError(f"Expected a checkpoint directory: {folder}")
    if (folder/"epoch_2.safetensors").is_file() and not (folder/"config.json").is_file():
        return read_microt(folder/"epoch_2.safetensors")
    if (folder/"config.json").is_file():
        config=json.loads((folder/"config.json").read_bytes())
        if config.get("name","").startswith("QuasarBase-"):
            return read_quasar_base(folder,config)
        return read_hf(folder,config)
    for name in ("stories260K.bin","model.bin"):
        if (folder/name).is_file():
            return read_legacy(folder/name)
    raise ValueError("No supported checkpoint found. Expected config.json plus model.safetensors, epoch_2.safetensors, or a llama2.c v0 .bin")

"""Generate an untrained decoder and a tiny character vocabulary to test limits."""
import argparse
import json
import string
import struct
from pathlib import Path
import numpy as np


def generate(directory):
    directory.mkdir(parents=True,exist_ok=False)
    pieces=["<unk>","<bos>","<end>"]+list(string.ascii_letters+" .,!?'-:;")
    config=dict(model_type="llama",hidden_size=96,num_hidden_layers=6,num_attention_heads=6,
                num_key_value_heads=3,intermediate_size=304,rms_norm_eps=1e-5,
                max_position_embeddings=256,bos_token_id=1,eos_token_id=2,
                tie_word_embeddings=True,vocab_size=len(pieces))
    rng=np.random.default_rng(909)
    header={}
    raw=bytearray()

    def tensor(name,*dims):
        start=len(raw)
        values=np.ones(dims) if len(dims)==1 else rng.normal(0,0.04,dims)
        raw.extend(values.astype("<f4").tobytes())
        header[name]={"shape":list(dims),"data_offsets":[start,len(raw)],"dtype":"F32"}

    tensor("model.embed_tokens.weight",len(pieces),96)
    tensor("model.norm.weight",96)
    for layer in range(6):
        prefix=f"model.layers.{layer}."
        tensor(prefix+"input_layernorm.weight",96)
        tensor(prefix+"post_attention_layernorm.weight",96)
        for projection,width in (("q_proj",96),("o_proj",96),("k_proj",48),("v_proj",48)):
            tensor(prefix+"self_attn."+projection+".weight",width,96)
        tensor(prefix+"mlp.gate_proj.weight",304,96)
        tensor(prefix+"mlp.up_proj.weight",304,96)
        tensor(prefix+"mlp.down_proj.weight",96,304)
    metadata=json.dumps(header).encode("ascii")
    metadata+=b" "*(-len(metadata)%8)
    (directory/"model.safetensors").write_bytes(struct.pack("<Q",len(metadata))+metadata+raw)
    (directory/"config.json").write_text(json.dumps(config,indent=2),encoding="ascii")
    tokenizer=dict(pieces=pieces,special=[0,1,2],prefix=[1],stop=[2],unk=0)
    (directory/"mcu_tokenizer.json").write_text(json.dumps(tokenizer,indent=2),encoding="ascii")
    print("Synthetic model only:",len(raw)//4,"parameters")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory",type=Path)
    generate(parser.parse_args().directory)

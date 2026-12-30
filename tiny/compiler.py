"""Generate LEXIDE input tables from a validated, locally cached checkpoint."""
from dataclasses import asdict
from pathlib import Path
import hashlib
import json
import urllib.request

import numpy as np

from . import architecture, integer, packing, tokenization

ROOT=Path(__file__).resolve().parents[1]
CATALOG=json.loads(Path(__file__).with_name("catalog.json").read_bytes())
PROFILES=["daughter","auto",*CATALOG]


def provision(name,directory,allow_download=False):
    if name=="auto":
        if allow_download:
            raise ValueError("--fetch only supports named presets; auto reads local files only")
        if directory is None:
            raise ValueError("--model auto requires --checkpoint DIRECTORY")
        return directory.resolve()
    spec=CATALOG[name]
    if directory is None:
        directory=ROOT/"checkpoints"/name
    directory=directory.resolve()
    if name=="stories260k" and (directory/"stories260K").is_dir():
        directory=directory/"stories260K"
    for filename,digest in spec["files"].items():
        path=directory/filename
        if not path.is_file():
            if not allow_download:
                raise ValueError(f"Missing {path}. Use --fetch or supply --checkpoint DIRECTORY")
            url=f"https://huggingface.co/{spec['repo']}/resolve/{spec['revision']}/{spec['path']}{filename}"
            with urllib.request.urlopen(url,timeout=90) as response:
                payload=response.read(4000001)
            if len(payload)>4000000 or hashlib.sha256(payload).hexdigest()!=digest:
                raise ValueError(f"Download integrity check failed: {filename}")
            directory.mkdir(exist_ok=True,parents=True)
            path.write_bytes(payload)
        raw=path.read_bytes()
        variants=[raw]
        if filename.endswith(".json"):
            unix=raw.replace(b"\r\n",b"\n")
            variants.extend([unix,unix.replace(b"\n",b"\r\n")])
        if not any(hashlib.sha256(item).hexdigest()==digest for item in variants):
            raise ValueError(f"Wrong file for {name}: {filename}. Check revision or LFS checkout.")
    return directory


def prepare(name,directory,*,fetch=False,precision="auto",context=None,cache_bits=8,
            input_limit=96,mode="auto",bcd=False,value_cache="auto",value_bits=None):
    folder=provision(name,directory,fetch)
    model=architecture.load(folder)
    codec=tokenization.load(folder,model,{"auto":None,"chat":True,"complete":False}[mode])
    if mode=="chat" and not codec.suffix:
        raise ValueError("No chat format in this checkpoint")
    cfg=packing.config(model,codec,precision,context,cache_bits,input_limit,value_cache,value_bits)
    preset=CATALOG.get(name,{})
    cfg["label"]=preset.get("label","LLAMA")
    cfg["demo"]=preset.get("demo","Hello!" if codec.suffix else "Once upon")
    cfg["name"]=name
    cfg["bcd"]=bcd
    return cfg


def table(kind,name,values):
    values=list(map(int,np.asarray(values).reshape(-1))) or [0]
    rows=[",".join(str(value) for value in values[offset:offset+12]) for offset in range(0,len(values),12)]
    return f"const {kind} {name}[{len(values)}]={{\n"+",\n".join(rows)+"\n};\n"


def describe(cfg):
    shape=cfg["shape"]
    tokenizer=cfg["tokenizer"]
    return dict(name=cfg["name"],architecture=cfg["model"].source,parameters=shape.parameters,bcd=cfg["bcd"],
                shape=asdict(shape),tokenizer=tokenizer.kind,chat=bool(tokenizer.suffix),
                tokenizer_bytes=len(tokenizer.blob()),precision=cfg["precision"],
                context=cfg["context"],cache_bits=cfg["cache_bits"],resbits=cfg["resbits"],
                value_bits=cfg["value_bits"],value_cache="flash" if cfg["value_address"] else "ram",
                cache_row_bytes=cfg["cache_row_bytes"],
                input_limit=cfg["input_limit"],data_bytes=cfg["data_bytes"],
                ram_estimate=cfg["ram_estimate"],data_sha256=cfg["data_sha256"])


def decimal_tables():
    for name,shift,words in [("low",0,1),("mid",8,2),("high",16,2),("top",24,4)]:
        packed=[int(str(value<<shift),16) for value in range(256)]
        yield table("u16","decimal_"+name,[(value>>(16*index))&65535 for value in packed for index in range(words)])
    for name,scale,size in [("low",1,256),("mid",100,256),("high",10000,7)]:
        yield table("u16","binary_"+name,[(value//16*10+value%16)*scale for value in range(size)])


def emit(folder,cfg):
    shape=cfg["shape"]
    codec=cfg["tokenizer"]
    ops=cfg["operators"]
    norms=cfg["norms"]
    definitions=dict(
        WIDTH=shape.width,HIDDEN=shape.hidden,LAYERS=shape.layers,HEADS=shape.heads,
        GELU_FFN=int(shape.activation=="gelu"),USE_BCD=int(cfg["bcd"]),
        VALUE_BANK=cfg["value_address"]>>16,VALUE_BASE=f'{cfg["value_address"]&65535}u',
        KV_SIZE=shape.kv,HEAD_SIZE=shape.head,HEAD_GROUP=shape.heads//shape.kv_heads,
        MAX_IN=max(shape.width,shape.hidden),SESSION=min(shape.window,1024),VOCAB=shape.vocab,
        CONTEXT=cfg["context"],CACHE_BITS=cfg["cache_bits"],VALUE_BITS=cfg["value_bits"],INPUT_MAX=cfg["input_limit"],
        RES_BITS=cfg["resbits"],EPSILON_TERM=f'{integer.unit_residual(cfg)}ul',
        INV_SQRT_HEAD=f'{round(1024/np.sqrt(shape.head))}L',CLASSIFIER=0 if shape.tied else len(ops)-1,
        IGNORED_COUNT=len(codec.ignored),STOP_COUNT=len(codec.stops),
        PREFIX_COUNT=len(codec.prefix),SUFFIX_COUNT=len(codec.suffix),
        BPE_COUNT=len(codec.merges),ASCII_SP=int(codec.kind=="sp-bpe"),
        BYTE_BPE=int(codec.kind=="byte-bpe"),MODEL_TITLE=json.dumps(cfg["label"]),
        DEMO_PROMPT=json.dumps(cfg["demo"]),DEFAULT_TEMP=30 if codec.suffix else 65)
    (folder/"profile.h").write_text("".join(f"#define {key} {value}\n" for key,value in definitions.items()),encoding="ascii")
    tables=[
        table("u8","banks",[op.address>>16 for op in ops]),
        table("u16","starts",[op.address&65535 for op in ops]),
        table("u16","columns",[op.codes.shape[1] for op in ops]),
        table("u16","row_count",[op.codes.shape[0] for op in ops]),
        table("u8","fractions",[op.exponent for op in ops]),
        table("u8","weight_bits",[op.bits for op in ops]),
        table("u16","strides",[op.row_size for op in ops]),
        table("i16","norm_values",np.concatenate([coeff for coeff,frac in norms])),
        table("u8","norm_fraction",[frac for coeff,frac in norms]),
        table("i16","angles",integer.angles(shape)),
        table("u16","sigmoid",integer.GAUSSIAN if shape.activation=="gelu" else integer.SIGMOID),
        table("u16","exp_table",integer.EXP),
        table("u16","ignored_ids",codec.ignored),
    ]
    if cfg["bcd"]:
        tables.extend(decimal_tables())
    (folder/"weights.h").write_text("".join(tables),encoding="ascii")
    (folder/"pieces.h").write_text("".join([
        table("u16","prefix_ids",codec.prefix),table("u16","suffix_ids",codec.suffix),
        table("u16","stops",codec.stops),table("u16","ascii_ids",codec.lookup)
    ]),encoding="ascii")
    (folder/"banks.bin").write_bytes(cfg["image"])
    (folder/"regions.json").write_text(json.dumps(cfg["regions"],indent=2)+"\n")
    (folder/"profile.json").write_text(json.dumps(describe(cfg),indent=2)+"\n")


def options(parser):
    parser.add_argument("--model",default="daughter",choices=PROFILES,help="One model per firmware, or auto for local files")
    parser.add_argument("--list-models",action="store_true")
    parser.add_argument("--fetch",action="store_true",help="Download pinned data files for a named English preset")
    parser.add_argument("--inspect",action="store_true",help="Estimate English profile fit without invoking LEXIDE")
    parser.add_argument("--context",type=int,help="Rolling attention window, defaults to the largest estimated fit")
    parser.add_argument("--cache-bits",type=int,choices=[4,8],default=8)
    parser.add_argument("--value-bits",type=int,choices=[4,8],help="Override V precision independently of K")
    parser.add_argument("--bcd",action="store_true",help="Experimental ML620Q909 decimal coprocessor division")
    parser.add_argument("--value-cache",choices=["auto","ram","flash"],default="auto",
                        help="Precompute layer-zero V in spare flash when it fits")
    parser.add_argument("--precision",choices=["auto","q3","q4","q8"],default="auto")
    parser.add_argument("--input-limit",type=int,default=96)
    parser.add_argument("--mode",choices=["auto","chat","complete"],default="auto")
    parser.add_argument("--out-dir",type=Path,help="English build root (default: build/targets/MODEL/PROFILE)")
    parser.add_argument("--no-skin",action="store_true",help="Skip the optional English emulator skin")


def select(args):
    if args.list_models:
        print("daughter   Original fixed Daughter graph (separate checkpoint)")
        for name,spec in CATALOG.items():
            print(f"{name:20} {spec['repo']} {spec['path']}")
        print("auto       Local llama2.c v0 / QuasarBase / MicroT v88 / compatible HF Llama")
        raise SystemExit(0)
    if args.model=="daughter":
        if (args.inspect or args.fetch or args.bcd or args.value_cache!="auto" or args.context is not None or args.precision!="auto"
                or args.cache_bits!=8 or args.value_bits is not None or args.mode!="auto" or args.input_limit!=96
                or args.out_dir or args.no_skin):
            raise ValueError("Select an English model to use decoder options")
        return None
    cfg=prepare(args.model,args.checkpoint,fetch=args.fetch,precision=args.precision,context=args.context,
                cache_bits=args.cache_bits,input_limit=args.input_limit,mode=args.mode,bcd=args.bcd,
                value_cache=args.value_cache,value_bits=args.value_bits)
    print(json.dumps(describe(cfg),indent=2))
    if args.inspect:
        raise SystemExit(0)
    return cfg

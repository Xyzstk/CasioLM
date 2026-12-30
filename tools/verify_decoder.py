"""Test a built English ROM through physical key codes and independent Python inference."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import csv
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from tiny import compiler, integer, reference

DIGITS=["64","00","10","20","01","11","21","02","12","22"]
GROUPS=["",".,?!'-:;/","abc","def","ghi","jkl","mno","pqrs","tuv","wxyz"]
COMMANDS={"exe":"60","batch":"30","long":"61","change":"40","demo":"63","case":"06"}


def key_sequence(text):
    keys=[]
    for char in text:
        if char==" ":
            keys.append(DIGITS[0])
        elif char=="0":
            keys.extend(["62",DIGITS[0]])
        elif char in "123456789":
            keys.extend([DIGITS[int(char)],DIGITS[0]])
        else:
            if char.isupper():
                keys.append(COMMANDS["case"])
            for group,choices in enumerate(GROUPS):
                if char.lower() in choices:
                    keys.extend([DIGITS[group],DIGITS[choices.index(char.lower())+1]])
                    break
            else:
                for page,symbols in enumerate(('"#$%&()*+',"<=>@[\\]^_","`{|}~"),1):
                    if char in symbols:
                        keys.extend(["62"]*page+[DIGITS[symbols.index(char)+1]])
                        break
                else:
                    raise ValueError(f"Cannot type {char!r} on this keyboard")
    return keys


def configuration(profile,folder):
    layout=json.loads((profile/"build/layout.json").read_bytes())
    params=layout["profile"]
    if not {"bcd","value_bits","value_cache","cache_row_bytes"}<=params.keys():
        raise ValueError("This ROM predates the packed KV layout. Rebuild this target first.")
    cfg=compiler.prepare(params["name"],folder,precision="auto" if params["precision"]=="mixed" else params["precision"],
                         context=params["context"],cache_bits=params["cache_bits"],input_limit=params["input_limit"],
                         mode="chat" if params["chat"] else "complete",bcd=params["bcd"],
                         value_cache=params["value_cache"],value_bits=params["value_bits"])
    raw=(profile/"model/rom.bin").read_bytes()
    if (layout["sha256"]!=hashlib.sha256(raw).hexdigest() or params!=compiler.describe(cfg) or
            raw[65536:]!=cfg["image"][65536:]):
        raise ValueError("ROM, profile or checkpoint mismatch. Rebuild this target.")
    return layout,cfg


def verify_cache(machine,tokens,read):
    cfg=machine.cfg
    capacity=cfg["context"]
    live=min(machine.position,capacity)
    oldest=(machine.position-live)%capacity
    assert read("live")[0]==live and read("oldest")[0]==oldest
    assert len(tokens)==machine.position
    key_bytes=machine.shape.kv*cfg["cache_bits"]//8
    value_bytes=machine.shape.kv*cfg["value_bits"]//8
    table=cfg["value_address"]
    stride=1+key_bytes+value_bytes
    order=(oldest+np.arange(live))%capacity
    if table:
        rows=read("first_rows",capacity)[order].astype(np.int64)+(table&~65535)
        offsets=table+np.array(tokens[-live:])*(value_bytes+1)
        np.testing.assert_array_equal(rows,offsets)
        lookup=np.frombuffer(cfg["image"],"u1",offset=table,count=machine.shape.vocab*(1+value_bytes))
        values=lookup.reshape(-1,1+value_bytes)[tokens[-live:]]
    def packed(codes,bits):
        codes=np.asarray(codes,dtype=np.int64)
        if bits==4:
            codes=(codes[:,::2]&15)|(codes[:,1::2]<<4)
        return codes.astype(np.uint8)
    for layer,cache in enumerate(machine.history):
        keys,vals=zip(*cache)
        key,ks=zip(*keys)
        val,vs=zip(*vals)
        if not layer and table:
            data=read("first_keys",capacity*(key_bytes+1),"u1").reshape(capacity,-1)[order]
            np.testing.assert_array_equal(values[:,0],vs)
            stored=values[:,1:]
        else:
            layers=machine.shape.layers-int(bool(table))
            state=read("history",layers*capacity*stride,"u1").reshape(layers,capacity,stride)
            data=state[layer-int(bool(table)),order]
            stored=data[:,key_bytes+1:]
        np.testing.assert_array_equal(data[:,0],np.array(ks)|(np.array(vs)<<4))
        np.testing.assert_array_equal(data[:,1:key_bytes+1],packed(key,cfg["cache_bits"]))
        np.testing.assert_array_equal(stored,packed(val,cfg["value_bits"]))


def run(profile,runner,folder,output,prompt=None,greedy=True,batches=1,extra=None):
    layout,cfg=configuration(profile,folder)
    tokenizer=cfg["tokenizer"]
    machine=integer.Machine(cfg)
    symbols=layout["symbols"]
    if prompt is None:
        keys=[COMMANDS["demo"]]
        prompt=cfg["demo"]
    else:
        keys=key_sequence(prompt)
    if len(prompt)>cfg["input_limit"]:
        raise ValueError("Prompt exceeds the character limit")
    ids=tokenizer.encode(prompt)
    if len(ids)>min(1024,cfg["shape"].window):
        raise ValueError("Prompt exceeds session")
    if greedy:
        keys.append(COMMANDS["change"])
    if extra:
        keys.extend(extra)
    first=len(keys)+1
    keys.extend([COMMANDS["exe"]]+[COMMANDS["batch"]]*batches)
    env=os.environ.copy()
    env.pop("CHECK_FLASHSLF",None)
    if layout["hardware"]:
        env["CHECK_FLASHSLF"]="1"
    output.mkdir(exist_ok=True,parents=True)
    with (output/"run.log").open("wb") as log:
        subprocess.run([str(runner.resolve()),str(profile/"model"),str(profile/"build/symbols.txt"),
                        str(output),*keys],env=env,timeout=150+len(keys)*15,check=True,stdout=log,stderr=subprocess.STDOUT)
    with (output/"timing.csv").open() as timing:
        rows=list(csv.DictReader(timing))
    assert len(rows)==len(keys)+1
    assert min(int(row["low_sp"]) for row in rows)>=layout["stack"][0]
    for token in ids[:-1]:
        machine.push(token,False)
    consumed=ids[:-1]
    pending=ids[-1]
    rng=1
    generated=[]
    stopped=False
    checkpoints=0
    for step in range(first,len(keys)+1):
        ram=(output/f"{step:03d}.ram").read_bytes()
        def read(name,count=1,dtype="<u2"):
            return np.frombuffer(ram,dtype,count=count,offset=symbols[name]-0x9000)
        def value(name,dtype="<u2"):
            return int(read(name,1,dtype)[0])
        assert read("prompt_ids",value("prompt_count")).tolist()==ids
        assert bytes(read("input_text",value("input_len","u1"),"u1"))==prompt.encode("ascii")
        assert bool(value("sampling","u1"))==bool(not greedy)
        temp=0 if greedy else value("temperature","u1")
        stored=None
        for generation in range(1 if step==first else 8):
            if machine.position>=min(machine.shape.window,1024):
                stopped=True
                break
            logits=machine.push(pending)
            consumed.append(pending)
            stored=logits.copy()
            stored[tokenizer.ignored]=-32768
            best=int(stored.argmax())
            rng,pending=integer.pick(logits,tokenizer.ignored,temp,rng)
            if temp:
                stored=integer.exponential(((stored.max()-stored)*100+temp//2)//temp)
                stored[tokenizer.ignored]=0
            if pending in tokenizer.stops:
                stopped=True
                break
            generated.append(pending)
        assert value("position")==machine.position
        verify_cache(machine,consumed,read)
        assert value("generated_count")==len(generated)
        assert value("seed","<u4")==rng
        if generated:
            assert value("chosen")==generated[-1]
        assert value("best_id")==best
        if stored is not None:
            np.testing.assert_array_equal(read("logits",machine.shape.vocab,"<i2"),stored)
            np.testing.assert_array_equal(read("residual",machine.shape.width,"<i2"),machine.trace["residual"])
        raw=b"".join(tokenizer.pieces[token] for token in generated)
        if tokenizer.kind=="sp-bpe" and len(ids)==1 and raw.startswith(b" "):
            raw=raw[1:]
        expected=bytes(code if 32<=code<127 or code==10 else 63 for code in raw)
        if tokenizer.suffix and generated:
            expected=b">"+expected
        actual=bytes(read("transcript",256,"u1"))
        offset=value("output_start","u1")
        assert (actual[offset:]+actual[:offset])[:value("output_size")]==expected[-256:]
        frame=(output/f"{step:03d}.pbm").read_bytes()
        assert frame.startswith(b"P4\n192 63\n")
        pixels=frame.split(b"\n",2)[-1]
        assert len(pixels)==1512 and pixels[:24]==pixels[8*24:9*24]==b"\xff"*24
        assert pixels[9*24:10*24]==bytes(24) and any(pixels[49*24:])
        checkpoints+=1
        if stopped:
            break
    result=dict(model=cfg['name'],profile=layout["sha256"],prompt=prompt,ids=ids,
                generated=generated,output=raw.decode("utf8","replace"),positions=machine.position,
                greedy=greedy,stopped=stopped,verified_frames=checkpoints,
                stack_bytes=max(int(row["stack_bytes"]) for row in rows),
                ticks=[int(row["ticks"]) for row in rows[first:first+checkpoints]])
    (output/"verified.json").write_text(json.dumps(result,indent=2,ensure_ascii=False)+"\n",encoding="utf8")
    print(f"PASS {cfg['name']}: {prompt!r} -> {result['output']!r} ({machine.position} positions)")
    return result


def quality(cfg):
    machine=integer.Machine(cfg)
    base=[]
    fixed=[]
    for text in ["One day, a dog ran to the bank.","Hello! How are you?","Once upon a time",
                 "The sun was shining.","The name is Max.","What is your name?",
                 "It was a dark night.","I am a teacher."]:
        ids=cfg["tokenizer"].encode(text)[:cfg["context"]]
        base.extend(reference.forward(cfg["model"],ids))
        machine.reset()
        fixed.extend(machine.push(token)/256 for token in ids)
    base,fixed=np.array(base),np.array(fixed)
    return {"positions":len(base),"top1_agreement":float(np.mean(base.argmax(1)==fixed.argmax(1))),
            "mean_total_variation":float(abs(reference.softmax(base)-reference.softmax(fixed)).sum(1).mean()/2)}


def main():
    if not __debug__:
        raise SystemExit("Verification requires Python without -O")
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile",type=Path)
    parser.add_argument("--checkpoint",type=Path)
    parser.add_argument("--runner",type=Path,default=ROOT/"build/emu/runner.exe")
    parser.add_argument("--prompt",help="Type this ASCII text on the keypad instead of the . demo")
    parser.add_argument("--sample",action="store_true",help="Test sampled decoding, otherwise greedy")
    parser.add_argument("--batches",type=int,default=1,help="Eight-token batches after first prediction")
    parser.add_argument("--out",type=Path)
    parser.add_argument("--quality",action="store_true")
    args=parser.parse_args()
    if args.batches<0:
        parser.error("--batches must be nonnegative")
    destination=args.out or args.profile/"validation"
    result=run(args.profile,args.runner,args.checkpoint,destination,args.prompt,not args.sample,args.batches)
    if args.quality:
        stats=quality(configuration(args.profile,args.checkpoint)[1])
        print(json.dumps(stats,indent=2))
        result["quality"]=stats
        (destination/"verified.json").write_text(json.dumps(result,indent=2,ensure_ascii=False)+"\n",encoding="utf8")

if __name__=="__main__":
    main()

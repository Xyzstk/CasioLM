"""Drive actual CasioEmuX key events and compare live ROM buffers to the integer oracle."""
import argparse
import csv
import hashlib
import os
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
from checkpoint import load, original, prompts
from fixed import Model, ROOT, sample

KEYS = {"X":"31","0":"64","1":"00","2":"10","3":"20","4":"01","5":"11","6":"21",
        "7":"02","8":"12","9":"22","EXE":"60","AC":"42","DEL":"32","+":"30",
        "-":"40",".":"63","/":"41","UP":"37","DOWN":"35","LEFT":"26","RIGHT":"46"}
SCENARIOS = {
    "manual":"0 5 0 EXE 9 5 EXE 9 EXE 1 5 EXE EXE EXE DEL EXE - + EXE",
    "demo":". X DOWN EXE + +",
    "edge":"- / / 3 8 4 EXE DEL 3 EXE EXE AC 0 EXE 1 EXE EXE AC LEFT RIGHT EXE 2 9 EXE 5 9 EXE EXE",
    "copy":"3 EXE 5 EXE 4 EXE 8 EXE 3 EXE 5 EXE EXE EXE DEL DEL 5 EXE EXE",
    "vocab":"RIGHT "*384+"LEFT EXE EXE",
    "long":"+ "*15+"EXE "*8+"UP DOWN EXE EXE",
    "range":". X DOWN DOWN DOWN DOWN LEFT 9 9 9 EXE EXE X UP UP UP UP UP UP UP RIGHT 0 EXE EXE X . AC EXE X . RIGHT RIGHT RIGHT EXE EXE X . 1 2 DEL EXE EXE",
    "steps":"X DOWN DOWN DOWN EXE EXE "+"X RIGHT EXE EXE "*30,
}

def read(ram, symbols, key, count=1, dtype="<u2"):
    return np.frombuffer(ram, dtype, count=count, offset=symbols[key]-0x9000)

def command(folder, actions, emulator, profile):
    codes=[KEYS[key] for key in actions]
    env=os.environ.copy()
    env.pop("CHECK_FLASHSLF",None)
    if profile!=ROOT:
        env["CHECK_FLASHSLF"]="1"
    subprocess.run([str(emulator), str(profile/"model"), str(profile/"build/symbols.txt"),
                    str(folder),*codes],check=True,timeout=120+30*len(actions),env=env)

def validate(name,folder,actions,vocabulary,model):
    model.reset()
    layout=model.layout
    symbols=layout["symbols"]
    seed=0
    sample_mode=True
    temperature=85
    adjusting=False
    setting=85
    seed_text=""
    entered=""
    ids=[0]
    scroll=0
    help_mode=False
    generated=[]
    previous=0
    checks=0
    with (folder/"timing.csv").open() as log:
        rows=list(csv.DictReader(log))
    assert len(rows)==len(actions)+1
    for step, key in enumerate(["boot",*actions]):
        ram=(folder/f"{step:03d}.ram").read_bytes()
        assert len(ram)==24576
        def value(key,kind="<u2"):
            return int(read(ram,symbols,key,1,kind)[0])
        def flag(key):
            return value(key,"u1")
        row=rows[step]
        assert int(row["step"])==step
        assert row["key"] == ("boot" if step==0 else KEYS[key])
        assert int(row["low_sp"])>=layout["stack"][0]
        assert flag("events")==((step+1)&255)
        if key=="X" or adjusting:
            if not adjusting:
                adjusting=True
                setting=temperature
                seed_text=""
                help_mode=False
            elif key in ("EXE","AC"):
                adjusting=False
                if key=="EXE":
                    temperature=setting
                    sample_mode=True
                    if seed_text: seed=int(seed_text)
            elif key.isdecimal():
                seed_text=(seed_text if len(seed_text)<3 else "")+key
            elif key=="DEL": seed_text=""
            elif key==".": setting=85
            else: setting=min(160,max(10,setting+{"UP":25,"DOWN":-25,"LEFT":-5,"RIGHT":5}.get(key,0)))
            key="SETTINGS"
        elif key=="/":
            help_mode=not help_mode
        else:
            help_mode=False
        infer=0
        if key=="UP" or key=="DOWN":
            if len(ids)>24 and not entered:
                scroll=min(scroll+24,len(ids)-24) if key=="UP" else max(0,scroll-24)
        elif key not in ("/","SETTINGS"):
            scroll=0
        if key.isdecimal():
            entered=(entered if len(entered)<3 else "")+key
        elif key=="DEL":
            if entered:
                entered=entered[:-1]
            elif len(ids)>1:
                ids.pop()
                model.reset()
        elif key=="-" :
            sample_mode=not sample_mode
        elif key in ("LEFT","RIGHT"):
            entry=int(entered) if entered else ids[-1]
            changed=(entry+(1 if key=="RIGHT" else -1))%384
            entered=f"{changed:03d}"
        elif key in ("AC","."):
            ids=[0] if key=="AC" else [0,50,95,9,15]
            model.reset()
            entered=""
        elif key in ("EXE","+"):
            if entered:
                token=int(entered)
                if token<384:
                    if len(ids)!=1 or token!=0:
                        if len(ids)==128: ids=ids[-64:]
                        ids.append(token)
                    entered=""
                    if key=="+": infer=8
            else:
                infer=8 if key=="+" else 1
        if infer:
            for index in range(infer):
                if model.ids!=ids[:len(model.ids)]: model.reset()
                for token in ids[len(model.ids):]:
                    model.push(token)
                masses=model.predict(temperature if sample_mode else 100)
                if sample_mode:
                    chosen,seed=sample(masses,seed)
                else: chosen=int(masses.argmax())
                generated.append(chosen)
                if len(ids)==128: ids=ids[-64:]
                ids.append(chosen)
            model.compare(ram)
            assert value("chosen")==chosen
            observed=read(ram,symbols,"cache",16384,"u1").reshape(2,128,64)
            for level in (0,1):
                reference=model.cache[level,:len(model.ids)]
                codes=model.codes[reference+128]
                packed=codes[:,::2] | (codes[:,1::2]<<4)
                assert np.array_equal(observed[level,:len(model.ids)],packed),f"packed history {step}/{level}"
            previous=step
            checks+=1
        assert value("count")==len(ids)
        assert value("seed","<u4")==seed
        assert flag("temperature")==temperature
        assert flag("adjusting")==int(adjusting)
        if adjusting:
            assert flag("setting")==setting
            assert flag("seed_digits")==len(seed_text)
            assert value("seed_entry")==int(seed_text or 0)
        assert read(ram,symbols,"tokens",len(ids)).tolist()==ids, f"tokens on key {step}: {key}"
        assert flag("sampling")==int(sample_mode)
        assert flag("digits")==len(entered)
        assert flag("scroll")==scroll
        assert flag("help")==int(help_mode)
        assert value("entry")==int(entered or 0)
        assert 0<=value("processed")<=len(ids)<=128
        if (folder/f"{step:03d}.pbm").exists():
            frame=(folder/f"{step:03d}.pbm").read_bytes()
            assert frame.startswith(b"P4\n192 63\n") and len(frame.split(b"\n",2)[-1])==1512
            pixels=frame.split(b"\n",2)[-1]
            assert pixels[:24]==pixels[8*24:9*24]==b"\xff"*24 and pixels[9*24:10*24]==bytes(24),f"LCD header {step}"
            if entered and int(entered)<384 and not help_mode and not adjusting:
                preview=b"".join(pixels[(46+row)*24+21:(46+row)*24+23] for row in range(16))
                offset=32*int(entered)
                assert preview==(ROOT/"assets/glyphs.bin").read_bytes()[offset:offset+32]
    assert previous
    print(f"{name}: {len(actions)} keys, {len(generated)} new tokens, full output and history checks passed.")
    return {"keypresses":len(actions),"generated_ids":generated,
            "text":"".join(vocabulary[token]["display"] for token in generated),
            "final_window":len(ids),"stack_high_water":max(int(row["stack_bytes"]) for row in rows),
            "last_prediction_frame":previous,"checks":checks}

def quality(checkpoint,model):
    weights,vocab=load(checkpoint)
    pred=[]
    truth=[]
    for ids in prompts(vocab,370963,16,128):
        truth.extend(original(weights,ids))
        model.reset()
        for token in ids:
            model.push(token)
            mass=model.predict()
            pred.append(mass/mass.sum())
    pred=np.vstack(pred)
    truth=np.vstack(truth)
    winners=truth.argmax(1)
    result={"synthetic_positions":len(pred),
            "top1_agreements":int(np.sum(pred.argmax(1)==winners)),
            "top3_contains_reference_top1":int((np.argsort(-pred,axis=-1)[:,:3]==winners[:,None]).any(1).sum()),
            "mean_total_variation":float((abs(pred-truth).sum(1)/2).mean())}
    if result["top1_agreements"] < .90*len(pred) or result["mean_total_variation"] > .06:
        raise AssertionError(result)
    print(result)
    return result

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint",type=Path)
    parser.add_argument("--experimental-clock",action="store_true")
    parser.add_argument("--out",type=Path,default=ROOT/"build/validation")
    parser.add_argument("--runner",type=Path,default=ROOT/"build/emu/runner.exe")
    parser.add_argument("--reuse",action="store_true",help="check existing dumps")
    parser.add_argument("--scenarios",nargs="+",choices=list(SCENARIOS),default=list(SCENARIOS)[:4])
    args=parser.parse_args()
    profile=ROOT/"experimental" if args.experimental_clock else ROOT
    model=Model(profile)
    digest=hashlib.sha256((profile/"model/rom.bin").read_bytes()).hexdigest()
    assert model.layout["sha256"]==digest
    vocabulary=json.loads((ROOT/"assets/vocab.json").read_bytes())
    report={"rom":digest,"scenarios":{}}
    args.out.mkdir(parents=True,exist_ok=True)
    for name in args.scenarios:
        folder=args.out/name
        actions=SCENARIOS[name].split()
        if not args.reuse:
            command(folder,actions,args.runner,profile)
        report["scenarios"][name]=validate(name,folder,actions,vocabulary,model)
    if args.checkpoint:
        report["reference"]=quality(args.checkpoint,model)
    (args.out/"report.json").write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n",encoding="utf8")
    print("PASS",digest)

if __name__=="__main__":
    main()

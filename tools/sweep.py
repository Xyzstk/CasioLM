"""Run matched prompts and seeds on the compiled ROM, not on a desktop model."""
from pathlib import Path
import argparse, csv, hashlib, json, os, subprocess
from concurrent.futures import ThreadPoolExecutor
from fixed import Model, ROOT
from verify import KEYS, validate

PROMPTS = ["今夜的月", "春風又來", "你還記得嗎？", "我愛你"]
TEMPS = [45,65,85,100,120]
SEEDS = [0,1,2]

def actions_for(prompt,temperature,seed,vocab):
    ids=[row['original'] for row in vocab]
    actions=[]
    if prompt==PROMPTS[0]:
        actions.append(".")
    else:
        for char in prompt:
            actions.extend(str(ids.index(char)))
            actions.append("EXE")
    actions.append("X")
    large,small=divmod(abs(temperature-85),25)
    actions.extend(["UP" if temperature>85 else "DOWN"]*large)
    actions.extend(["RIGHT" if temperature>85 else "LEFT"]*(small//5))
    actions.extend(str(seed))
    return actions+["EXE","+","+","+"]

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runner",type=Path,default=ROOT/"build/emu/runner.exe")
    parser.add_argument("--out",type=Path,default=ROOT/"build/sweep")
    parser.add_argument("-j",type=int,default=3)
    parser.add_argument("--reuse",action="store_true")
    args=parser.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    profile=ROOT/"experimental"
    vocab=json.loads((ROOT/"assets/vocab.json").read_bytes())
    digest=hashlib.sha256((profile/"model/rom.bin").read_bytes()).hexdigest()
    assert digest==Model(profile).layout["sha256"]
    def check(item):
        index,seed,temperature=item
        prompt=PROMPTS[index]
        name=f"p{index}-s{seed}-t{temperature}"
        directory=args.out/name
        directory.mkdir(exist_ok=True)
        actions=actions_for(prompt,temperature,seed,vocab)
        if not args.reuse:
            with (directory/"run.log").open("wb") as log:
                subprocess.run([str(args.runner.resolve()),str(profile/"model"),str(profile/"build/symbols.txt"),str(directory),*[KEYS[key] for key in actions]],
                               env=dict(os.environ,CHECK_FLASHSLF="1"),stdout=log,stderr=subprocess.STDOUT,timeout=240,check=True)
        report=validate(name,directory,actions,vocab,Model(profile))
        generated=report["generated_ids"]
        assert len(generated)==24
        grams=[tuple(generated[start:start+3]) for start in range(22)]
        text="".join(vocab[token]["simplified"] for token in generated)
        return dict(run=name,prompt=prompt,seed=seed,temperature=temperature/100,output=text,
                    distinct=len(set(generated)),repeated_trigrams=len(grams)-len(set(grams)),
                    boundaries=generated.count(0),actions=" ".join(actions),
                    frame=report["last_prediction_frame"],generated_ids=generated)
    work=[(index,seed,temp) for seed in SEEDS for index in range(len(PROMPTS)) for temp in TEMPS]
    with ThreadPoolExecutor(max_workers=args.j) as pool:
        reports=list(pool.map(check,work))
    (args.out/"comparison.json").write_text(json.dumps({"rom":digest,"runs":reports},ensure_ascii=False,indent=2),encoding="utf8")
    with (args.out/"comparison.csv").open("w",encoding="utf-8-sig",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(reports[0].keys()))
        writer.writeheader()
        writer.writerows(reports)
    print("PASS",len(reports),"runs",len(reports)*24,"tokens")
if __name__=="__main__":
    main()

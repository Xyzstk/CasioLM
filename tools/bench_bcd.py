"""Build and run the standalone, emulator-only ML620Q909 arithmetic probe."""
import argparse
import csv
import os
from pathlib import Path
import random
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from build import ihex_records


def packed(number):
    return int(str(number),16)


def words(label,values,width=1):
    data=[(number>>(16*index))&65535 for number in values for index in range(width)]
    return label+":\n"+"".join("    dw "+",".join(f"0{word:04X}h" for word in data[start:start+8])+"\n"
                                for start in range(0,len(data),8))


def vectors(denominator):
    rng=random.Random(909)
    pairs=[(value,(value*173+82)%256) for value in range(256)]
    pairs[-1]=(255,255)
    scores=[0,1,32766,32767]+[rng.randrange(32768) for index in range(252)]
    products=[left*right for left,right in pairs]
    probabilities=[((score<<15)+(denominator>>1))//denominator for score in scores]
    blocks=[(left,[right,255-right,(right*13)%256,(right*29+1)%256]) for left,right in pairs]
    binary_blocks=[sum((left*weight)<<(16*index) for index,weight in enumerate(weights))
                   for left,weights in blocks]
    decimal_blocks=[packed(sum(left*weight*10**(5*index) for index,weight in enumerate(weights)))
                    for left,weights in blocks]
    expected=[
        ("binary MUL",products,2),
        ("BCD MUL prepacked",list(map(packed,products)),4),
        ("BCD MUL binary I/O",products,2),
        ("binary DIV library",probabilities,2),
        ("BCD DIV prepacked",list(map(packed,probabilities)),4),
        ("BCD DIV binary I/O",probabilities,2),
        ("binary MUL x4",binary_blocks,8),
        ("BCD MUL x4 prepacked",decimal_blocks,10)]
    pairs_bcd=[part for left,right in pairs for part in
               (packed(left),packed(right*100)&65535,packed(right*100)>>16)]
    data=words("pairs",[left+(right<<8) for left,right in pairs])
    data+=words("decimal_pairs",pairs_bcd)
    data+=words("decimal_left",map(packed,range(256)))
    data+=words("decimal_right",[packed(value*100) for value in range(256)],2)
    for index,scale in enumerate((1,100,10000)):
        data+=words(f"bin{index}",[(value//16*10+value%16)*scale for value in range(256)])
    data+=words("masses",scores)
    data+=words("decimal_numerators",[packed((score<<15)+(denominator>>1)) for score in scores],4)
    data+=words("decimal_low",[packed(value<<15) for value in range(256)],2)
    data+=words("decimal_high",[packed((value<<23)+(denominator>>1)) for value in range(128)],4)
    data+=words("divisor",[denominator],2)
    data+=words("half",[denominator>>1],2)
    data+=words("decimal_divisor",[packed(denominator*10000)],4)
    data+=words("binary_blocks",[sum(weight<<(index*16) for index,weight in enumerate(weights))+(left<<8)
                                 for left,weights in blocks],4)
    data+=words("decimal_blocks",[packed(left)+(packed(sum(weight*10**(5*index+2)
                                 for index,weight in enumerate(weights)))<<16) for left,weights in blocks],7)
    return expected,data


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runner",type=Path,default=ROOT/"build/emu/runner.exe")
    parser.add_argument("--lexide",type=Path,default=Path(r"C:\LAPIS\LEXIDE"))
    parser.add_argument("--version",default="Ver.20241126")
    parser.add_argument("--dcl",type=Path)
    parser.add_argument("--denominator",type=int,default=196341)
    args=parser.parse_args()
    if not 32767<=args.denominator<=256*32767:
        parser.error("attention denominator out of range")
    expected,data=vectors(args.denominator)
    folder=ROOT/"build"/"bcd"
    model=folder/"model"
    model.mkdir(exist_ok=True,parents=True)
    source=Path(__file__).with_name("bench_bcd.asm").read_text(encoding="ascii")
    (folder/"probe.asm").write_text(source.replace("VECTOR_DATA",data),encoding="ascii")
    dev=args.lexide.resolve()
    tools=dev/"BuildTools"/args.version
    env=dict(os.environ,TMP=str(folder),TEMP=str(folder),DCL=str((args.dcl or dev/"Dcl").resolve()),
             LIBU8=str(tools/"Lib/U16"),PATH=f"{tools/'Bin'};{dev/'Bin'};"+os.environ["PATH"])
    for name,parts in (("rasu8",["probe.asm","/ML","/G"]),
                       ("rlu8",["probe","/S",",probe,,LONGU8.lib;"]),("ohu8",["probe",";"])):
        subprocess.run([str(tools/"Bin"/(name+".exe")),*parts],cwd=folder,env=env,
                       check=True,stdin=subprocess.DEVNULL,timeout=60)
    rom=bytearray([255])*(384*1024)
    for offset,content in ihex_records(folder/"probe.hex"):
        if offset+len(content)>0x9000:
            raise ValueError("Arithmetic probe exceeds near ROM")
        rom[offset:offset+len(content)]=content
    (model/"rom.bin").write_bytes(rom)
    subprocess.run([sys.executable,str(ROOT/"emu/skin.py"),"--english","--out",str(model)],check=True)
    subprocess.run([str(args.runner.resolve()),str(model),"--probe",str(folder)],check=True,timeout=30)
    ram=(folder/"probe.ram").read_bytes()
    with (folder/"probe.csv").open() as trace:
        rows=[(int(row["stage"]),int(row["ticks"])) for row in csv.DictReader(trace)]
    if [stage for stage,tick in rows]!=[*range(1,len(expected)+1),255]:
        raise ValueError(f"Bad markers {rows}")
    for index,(name,results,size) in enumerate(expected):
        start=[0x100,0x500,0x900,0xd00,0x1100,0x1500,0x1900,0x2100][index]
        for position,number in enumerate(results):
            addr=start+position*size
            actual=int.from_bytes(ram[addr:addr+size],"little")
            if actual!=number:
                raise ValueError(f"{name} item {position}: {actual:#x} != {number:#x}")
        elapsed=rows[index+1][1]-rows[index][1]
        count=len(results)*(4 if size>=8 else 1)
        print(f"{name:24} {count:4} exact, {elapsed:7} ticks, {elapsed/count:7.2f} ticks/op")


if __name__=="__main__":
    main()

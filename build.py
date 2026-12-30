"""Build the default emulator ROM or an isolated experimental ML620Q909 profile."""
import argparse
import os
import json
from pathlib import Path
import re
import shutil
import subprocess
import hashlib
import math
import sys

ROOT=Path(__file__).resolve().parent
BUILD=ROOT / "build"
OPTION=bytes.fromhex("75 02 1E 0C 44 00 32 37 3B 21 10 00 7C 00 00 00")
EXPERIMENT=ROOT/"experimental"

def hex_line(kind,offset,payload):
    record=bytes([len(payload)])+offset.to_bytes(2,"big")+bytes([kind])+payload
    return ":"+record.hex().upper()+f"{(-sum(record))&255:02X}"

def sparse_hex(image,addresses):
    entries=[]
    previous_bank=0
    ordered=sorted(addresses)
    cursor=0
    while cursor<len(ordered):
        start=ordered[cursor]
        bank=start>>16
        if bank!=previous_bank:
            entries.append(hex_line(4,0,bank.to_bytes(2,"big")))
            previous_bank=bank
        end=start+1
        cursor+=1
        while cursor<len(ordered) and ordered[cursor]==end and end%16:
            end+=1
            cursor+=1
        entries.append(hex_line(0,start&65535,image[start:end]))
    entries.append(hex_line(1,0,b""))
    return "\n".join(entries)+"\n"

def ihex_records(path):
    base=0
    for raw in path.read_text(encoding="ascii").splitlines():
        data=bytes.fromhex(raw[1:])
        if not raw.startswith(":") or sum(data)%256 or len(data)!=data[0]+5:
            raise ValueError("Invalid HEX record")
        offset=int.from_bytes(data[1:3],"big")
        kind=data[3]
        if kind==0:
            yield base+offset,data[4:-1]
        elif kind==1:
            return
        elif kind in (2,4):
            base=int.from_bytes(data[4:-1],"big") << (4 if kind==2 else 16)
        else:
            raise ValueError("Unexpected HEX record type")
    raise ValueError("HEX has no EOF record")

def assemble(folder,clock,decoder=None):
    data_dir=folder if decoder else BUILD
    image=bytearray((data_dir/"banks.bin").read_bytes())
    assert len(image)==6*65536
    regions=json.loads((data_dir/"regions.json").read_bytes())
    addresses=set()
    for addr,content in ihex_records(folder/"daughter.hex"):
        stop=addr+len(content)
        if not (0<=addr<stop<=0xfe00 or clock and 0xfff0<=addr<stop<=0x10000):
            raise ValueError(f"Illegal section at {addr:#x}")
        for pos,value in enumerate(content,addr):
            assert pos not in addresses
            addresses.add(pos)
            image[pos]=value
    options=addresses.intersection(range(0xfe00,0x10000))
    expected=set(range(0xfff0,0x10000)) if clock else set()
    if options!=expected or (clock and image[0xfff0:0x10000]!=OPTION):
        raise ValueError("Wrong code option address, length or contents")
    startup=bytes.fromhex("F7 EB")+(bytes.fromhex("01 00 11 90 9C F0") if clock else b"")+bytes.fromhex("81 00 11 90 0A F0")
    if image[0x100:0x100+len(startup)]!=startup:
        raise ValueError("Incorrect reset sequence")
    linkmap=(folder/"daughter.map").read_text(encoding="ascii",errors="replace")
    symbols={name:int(addr,16) for name,addr in re.findall(r"^_(\S+)\s+00:([0-9A-Fa-f]{4})\s+(?:DATA|CODE|TABLE)\s+\S+",linkmap,re.M)}
    stack=re.search(r"S DATA\s+00:([0-9A-F]+)\s+00:([0-9A-F]+)\s+\S+\s+\$STACK",linkmap)
    bottom,top=(int(val,16) for val in stack.groups())
    assert 0x9000<=bottom<top<0xf000
    assert int.from_bytes(image[:2],"little")==top+1 and int.from_bytes(image[2:4],"little")==0x0100
    if decoder:
        symbols["logits"]=symbols["workspace"]
    aligned=("linear_input","residual","logits","prompt_ids") if decoder else ("vec_words","offsets","scratch_words","cache")
    assert all(symbols[name]%2==0 for name in aligned)
    assert len(addresses)==int(re.search(r"Total ROM usage\s+=\s+([0-9A-F]+)",linkmap).group(1),16)
    ram=int(re.search(r"Total RAM usage\s+=\s+([0-9A-F]+)",linkmap).group(1),16)
    info={"symbols":symbols,"stack":[bottom,top+1],"firmware_bytes":len(addresses),
          "flash_payload":len(addresses)+sum(region["size"] for region in regions.values()),
          "rom_bytes":len(image),"ram_reserved":ram,"ram_remaining":24576-ram,
          "sha256":hashlib.sha256(image).hexdigest()}
    if ram>24576:
        raise ValueError("SRAM budget exceeded")
    root=folder.parent if decoder else EXPERIMENT if clock else ROOT
    if decoder:
        info["profile"]=json.loads((folder/"profile.json").read_bytes())
        info["hardware"]=clock
        info["profile"]["data_sha256"]=hashlib.sha256(image[65536:]).hexdigest()
    if clock:
        for region in regions.values():
            start=region["offset"]
            stop=start+region["size"]
            if not 0x10000<=start<stop<=0x5e000 or addresses.intersection(range(start,stop)):
                raise ValueError(f"Invalid data region {start:#x}")
            addresses.update(range(start,stop))
        assert len(addresses)==info["flash_payload"]
        assert all(byte==255 or index in addresses for index,byte in enumerate(image))
        addresses.update({address^1 for address in addresses})
        assert addresses.intersection(range(0xfe00,0x10000))==expected
        info["sparse_hex_word_padding"]=len(addresses)-info["flash_payload"]
        full=root/(decoder["name"]+"-ML620Q909.hex" if decoder else "Daughter-ML620Q909-2083-Temp.hex")
        full.write_text(sparse_hex(image,addresses),encoding="ascii")
        reconstructed={}
        for addr,content in ihex_records(full):
            assert addr%2==0 and len(content)%2==0
            for pos,value in enumerate(content,addr):
                assert pos not in reconstructed and value==image[pos]
                reconstructed[pos]=value
        assert reconstructed.keys()==addresses
        info["option_0xfff0"]=OPTION.hex(" ").upper()
        info["sparse_hex_sha256"]=hashlib.sha256(full.read_bytes()).hexdigest()
        info["clock_profile"]="FLASHSLF=1; user-observed ~20.83 MHz"
        for asset in (() if decoder else ("model.lua","interface.png")):
            (root/"model").mkdir(exist_ok=True)
            shutil.copyfile(ROOT/"model"/asset,root/"model"/asset)
    (folder/"layout.json").write_text(json.dumps(info,indent=2)+"\n")
    (folder/"symbols.txt").write_text("".join(f"{name} {address:04x}\n" for name,address in symbols.items())+f"stack_min {bottom:04x}\nstack_top {top+1:04x}\n")
    (root/"model").mkdir(exist_ok=True)
    (root/"model"/"rom.bin").write_bytes(image)
    print(json.dumps({key:val for key,val in info.items() if key!="symbols"},indent=2))

def main():
    if not __debug__:
        raise SystemExit("Build checks require Python without -O")
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lexide",type=Path,default=Path(r"C:\LAPIS\LEXIDE"))
    parser.add_argument("--dcl",type=Path,help="DCL directory containing ML620909.DCL")
    parser.add_argument("--checkpoint",type=Path,help="Local checkpoint directory, in the selected model format")
    parser.add_argument("--version",default="Ver.20241126")
    parser.add_argument("--experimental-clock",action="store_true",help="Build a hardware profile with the ML620Q909 option, FLASHSLF and DSPCLK writes")
    from tiny import compiler
    compiler.options(parser)
    args=parser.parse_args()
    try:
        decoder=compiler.select(args)
    except (KeyError,ValueError,TypeError,OSError,IndexError) as error:
        parser.error(str(error))
    folder=EXPERIMENT/"build" if args.experimental_clock else BUILD
    if decoder:
        profile="hardware" if args.experimental_clock else "emulator"
        target=args.out_dir.resolve() if args.out_dir else BUILD/"targets"/args.model/profile
        if target in (ROOT,EXPERIMENT):
            parser.error("Refusing to overwrite a Daughter build; choose a new target directory")
        folder=target/"build"
    folder.mkdir(parents=True,exist_ok=True)
    if decoder:
        compiler.emit(folder,decoder)
        if not args.no_skin:
            subprocess.run([sys.executable,str(ROOT/"emu/skin.py"),"--english","--out",str(target/"model")],check=True)
    elif args.checkpoint:
        subprocess.run([sys.executable,str(ROOT/"tools/export.py"),str(args.checkpoint)],check=True)
    if not decoder and not (BUILD/"banks.bin").is_file():
        parser.error("Pass --checkpoint for the first build")
    dev=args.lexide.resolve()
    tool=dev/"BuildTools"/args.version
    if not (tool/"Bin/ccu8.exe").is_file():
        parser.error(f"Missing CCU8 in {tool}. Use --lexide or --version to select BuildTools.")
    if not ((args.dcl or dev/"Dcl")/"ML620909.DCL").is_file():
        parser.error("Missing ML620909.DCL; pass --dcl PATH_TO_CasioDocs_DCL")
    env=os.environ.copy()
    scratch=folder/"tmp"
    scratch.mkdir(exist_ok=True)
    env["TMP"]=env["TEMP"]=str(scratch)
    env["PATH"]=f"{tool/'Bin'};{dev/'Bin'};"+env["PATH"]
    env["INCLU8"]=f"{tool/'Inc/U16'};{dev/'Inc'}"
    env["DCL"]=str(args.dcl.resolve() if args.dcl else dev/"Dcl")
    env["LIBU8"]=str(tool/"Lib/U16")
    for path in (ROOT/"firmware").iterdir():
        if path.suffix in {".c",".h",".asm"}:
            shutil.copyfile(path,folder/path.name)
    if args.experimental_clock and not decoder:
        shutil.copyfile(BUILD/"tables.h",folder/"tables.h")
    with (folder/"temperature.h").open("w",encoding="ascii") as tables:
        for kind,name,values in [
            ("u16","mantissa_log",[round(4096*math.log2(1+index/256)) for index in range(257)]),
            ("u32","fraction_exp",[round(1048576*2**(-index/512)) for index in range(512)])]:
            tables.write(f"const {kind} {name}[] = {{\n")
            for start in range(0,len(values),8):
                tables.write(",".join(str(value)+"ul" for value in values[start:start+8])+",\n")
            tables.write("};\n")
    with (folder/"build.log").open("w",encoding="utf8") as log:
        def run(name,*parts):
            command=[str(tool/"Bin"/(name+".exe")),*parts]
            result=subprocess.run(command,cwd=folder,stdin=subprocess.DEVNULL,
                  stdout=subprocess.PIPE,stderr=subprocess.STDOUT,env=env,timeout=90)
            message=result.stdout.decode("ascii","replace")
            log.write(" ".join(command)+"\n"+message+"\n")
            if result.returncode or re.search(r"(?:Error|Warning) [FEW]?\d+|(?:Error|Warning)\(s\)\s*:\s*[1-9]",message,re.I):
                print(message[:4000])
                raise SystemExit(f"{name} failed or issued warnings; see {folder/'build.log'}")
        lcd_flags=["/DHARDWARE_LCD_CLOCK"] if args.experimental_clock else []
        if decoder:
            sources=["decoder","codec","app"]
            modules=["boot",*sources,"flex","attention"]
            modules.append("decimal" if decoder["bcd"] else "divide")
            lcd_flags.append("/DTINY_DECODER")
        else:
            sources=["model","app"]
            modules=["boot","model","app","dot"]
        run("ccu8","/TML620909","/ML","/near","/Om","/Orpn","/SS1536",*lcd_flags,*[name+".c" for name in sources])
        for target in modules:
            flags=[f"/DEFCLOCK_PROFILE={int(args.experimental_clock)}"] if target=="boot" else []
            if target=="attention":
                flags=[f"/DEFPACKED_KEY={int(decoder['cache_bits']==4)}",f"/DEFPACKED_VALUE={int(decoder['value_bits']==4)}",
                       f"/DEFHEAD_PAIRS={decoder['shape'].head//2}",
                       f"/DEFVALUE_DSR={decoder['value_address']>>16}"]
            if target=="flex":
                wide=any(op.bits==8 and op.codes.shape[1]>256 for op in decoder["operators"])
                flags=[f"/DEFWIDE_DOT={int(wide)}"]
            run("rasu8",target+".asm","/ML","/G",*flags)
        run("rlu8",*modules,"/S",",daughter,,LONGU8.lib;")
        run("ohu8","daughter",";")
    assemble(folder,args.experimental_clock,decoder)
    print("Profile:",folder.parent)

if __name__=="__main__":
    main()

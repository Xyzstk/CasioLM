"""Build the local high-contrast calculator interface; it contains no model text."""
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
import math
from functools import lru_cache

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"model"
WIDTH=660
HEIGHT=720
SCALE=3
PAPER="#f4f1e9"
INK="#172d3b"
RIM="#0d202d"
TEAL="#285854"
CLAY="#bf4928"
MINT="#c6d6bf"
BASE="#20394a"
GOLD="#ffbd76"
surface=Image.new("RGB",(SCALE*WIDTH,SCALE*(HEIGHT+12)),BASE)
draw=ImageDraw.Draw(surface)
keys=[]

@lru_cache(None)
def face(size,style):
    names={"bold":"segoeuib.ttf","normal":"segoeui.ttf","medium":"seguisb.ttf","mono":"consolab.ttf"}
    return ImageFont.truetype("C:/Windows/Fonts/"+names[style],round(size*SCALE))

def rounded(left,top,width,height,radius,fill,edge=None):
    draw.rounded_rectangle(tuple(round(value*SCALE) for value in (left,top,left+width,top+height)),
                           radius*SCALE,fill=fill,outline=edge,width=SCALE)

def label(left,top,value,size,fill=PAPER,style="medium",align="mm"):
    draw.text((round(left*SCALE),round(top*SCALE)),value,font=face(size,style),fill=fill,anchor=align)

def stroke(points,colour,thickness=1):
    draw.line([(round(left*SCALE),round(top*SCALE)) for left,top in points],fill=colour,width=round(thickness*SCALE),joint="curve")

def key(left,top,width,height,title,sub,code,keyboard,fill=PAPER,text=INK,accent="#4b635c"):
    rounded(left,top+4,width,height,13,RIM)
    rounded(left,top,width,height,13,fill)
    centre=left+width/2
    if title in ("prev","next","up","down"):
        vx,vy={"prev":(-1,0),"next":(1,0),"up":(0,-1),"down":(0,1)}[title]
        mid=top+(height/2 if not sub else 21)
        tip=9 if height>40 else 6
        stroke([(centre-vx*tip,mid-vy*tip),(centre+vx*tip,mid+vy*tip)],text,2.4)
        stroke([(centre+vy*tip,mid-vx*tip),(centre+vx*tip,mid+vy*tip),(centre-vy*tip,mid+vx*tip)],text,2.4)
    else:
        label(centre,top+(height/2-2 if not sub else 20),title,27 if len(title)>1 else 32,text,"bold")
    if sub:
        label(centre,top+height-16,sub,13,accent,"bold")
    keys.append((left,top,width,height,code,keyboard))

def design(english=False):
    for index in range(5):
        theta=math.radians(index*72-90)
        centre=(48+math.cos(theta)*11,37+math.sin(theta)*11)
        rounded(centre[0]-5.6,centre[1]-5.6,11.2,11.2,6,GOLD)
    rounded(45,34,6,6,3,GOLD)
    label(80,34,"Pocket LM" if english else "Daughter",32,PAPER,"bold","lm")
    label(252,39,"/  ASCII" if english else "/  EIM1",18,"#b7cacb","mono","lm")
    label(627,30,"ML620Q909",17,PAPER,"mono","rm")
    label(627,51,"ENGLISH   ·   OFFLINE" if english else "INT4   ·   128 CHAR",13,"#bdcfd2","mono","rm")
    rounded(24,75,612,225,18,RIM)
    rounded(30,81,600,213,13,MINT)
    label(33,334,"PAGE",14,"#acbec0","bold","lm")
    key(87,315,50,33,"up","",0x37,"Up","#345264",PAPER)
    key(147,315,50,33,"down","",0x35,"Down","#345264",PAPER)
    key(215,315,144,33,"× TEMP","",0x31,"T","#a4c7c0",INK)
    if english:
        key(371,315,85,33,"CASE","",0x06,"Left Shift","#a4c7c0",INK)
        key(466,315,76,33,"SYM","",0x62,"F3","#a4c7c0",INK)
        key(552,315,78,33,"+32","",0x61,"F2","#345264",PAPER)
    else:
        label(627,334,"Enter an ID, then press EXE.",17,"#e5efec","medium","rm")
    for row in range(3):
        for col in range(3):
            digit=7-3*row+col
            fields=["","PUNCT","ABC","DEF","GHI","JKL","MNO","PQRS","TUV","WXYZ"]
            key(30+122*col,365+81*row,112,66,str(digit),fields[digit] if english else "",col*16+(2-row),str(digit))
    for row,definitions in enumerate([
        [("DEL","UNDO",0x32,"Backspace"),("AC","CLEAR",0x42,"Space")],
        [("prev","ID",0x26,"Left"),("next","ID",0x46,"Right")],
        [("−","MODE",0x40,"-"),("+","RUN 8",0x30,"=")]]):
        for col,definition in enumerate(definitions):
            if english and row==1:
                definition=(definition[0],"CASE",*definition[2:])
            key(396+122*col,365+81*row,112,66,*definition,"#d2e1dd" if row!=2 else "#a4c7c0")
    key(30,608,112,66,"0","SPACE" if english else "",0x64,"0")
    key(152,608,112,66,".","DEMO",0x63,".","#d2e1dd")
    key(274,608,112,66,"/","HELP",0x41,"/","#d2e1dd")
    key(396,608,234,66,"EXE","NEXT TOKEN" if english else "ADD  /  NEXT",0x60,"Return","#f6ae65",INK,"#643619")
    label(330,697,"KEY + SLOT   /   2 1 = a    ·    2 2 = b    ·    0 = SPACE    ·    F4 = TYPE" if english else "0–383   ·   ENTER    /    −   ·   MODE    /    +   ·   RUN    /    SPACE   ·   AC",14,"#bcd3d3","mono")
    icon=surface.crop(tuple(round(value*SCALE) for value in (24,13,72,61)))
    icon.save(OUT/"flower.ico",sizes=[(16,16),(32,32),(48,48),(64,64),(128,128)])
    final=surface.resize((WIDTH,HEIGHT+12),Image.Resampling.LANCZOS)
    ImageDraw.Draw(final).rectangle((0,HEIGHT,WIDTH-1,HEIGHT+11),fill="white")
    final.convert("RGBA").save(OUT/"interface.png")
    used={entry[4] for entry in keys}
    for slot in range(64):
        code=0xff if slot==63 else ((slot//8)<<4)|(slot%8)
        if code not in used:
            keys.append((0,0,0,0,code,""))
    buttons=",\n        ".join("{"+f'{left},{top},{width},{height},0x{code:02X},"{keyboard}"'+"}" for left,top,width,height,code,keyboard in keys)
    names="s math d r g fix sci fx e cmplx angle wdown verify gx left down up right pause sun"
    fields="\n".join(f"    rsd_{name} = {{0,{HEIGHT},1,1,0,0}}," for name in names.split())
    definition=f'''emu:model({{
    model_name = "Daughter  /  ML620Q909",
    interface_image_path = "interface.png",
    rom_path = "rom.bin",
    hardware_id = 5,
    real_hardware = 1,
    csr_mask = 0x000F,
    pd_value = 0x00,
    rsd_interface = {{0,0,{WIDTH},{HEIGHT},0,0}},
    rsd_pixel = {{0,{HEIGHT},3,3,42,93}},
{fields}
    ink_colour = {{21,45,43}},
    button_map = {{
        {buttons}
    }}
}})
'''
    if english:
        definition=definition.replace("Daughter  /","Pocket LM  /")
    (OUT/"model.lua").write_text(definition,encoding="ascii")

if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument("--out",type=Path,default=OUT)
    parser.add_argument("--english",action="store_true")
    arguments=parser.parse_args()
    OUT=arguments.out
    OUT.mkdir(parents=True,exist_ok=True)
    design(arguments.english)

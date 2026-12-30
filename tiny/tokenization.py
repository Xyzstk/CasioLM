"""Compile printable English input into small, ordered byte-pair tables."""
from dataclasses import dataclass
import json
from pathlib import Path
import re
import struct

SPLIT = re.compile(rb"'s|'t|'re|'ve|'m|'ll|'d| ?[A-Za-z]+| ?[0-9]+| ?[^\sA-Za-z0-9]+|\s+(?!\S)|\s+")
PRINTABLE = bytes(range(32,127))


@dataclass
class Tokenizer:
    kind: str
    pieces: list[bytes]
    lookup: list[int]
    prefix: list[int]
    suffix: list[int]
    stops: list[int]
    ignored: list[int]
    merges: list[tuple[int,int,int]]
    special: list[int]

    def __post_init__(self):
        if len(self.lookup)!=128 or len(self.pieces)>4096:
            raise ValueError("Expected ASCII input and at most 4096 tokens")
        ids=self.prefix+self.suffix+self.stops+self.ignored+self.special+self.lookup
        if not self.prefix or not self.stops or not all(type(token) is int and 0<=token<len(self.pieces) for token in ids):
            raise ValueError("Invalid prefix or token ID")
        if len(self.prefix)+len(self.suffix)>32 or len(self.merges)>8192 or len(self.ignored)>256:
            raise ValueError("Wrapper or merge table too large")
        if len(self.pieces)<=len(set(self.ignored)) or set(self.stops)&set(self.ignored):
            raise ValueError("Invalid stop or suppression policy")
        if any(len(piece)>127 for piece in self.pieces):
            raise ValueError("A token exceeds the 127-byte piece limit")
        self.rules={}
        for rank,(left,right,dest) in enumerate(self.merges):
            if (left,right) in self.rules:
                raise ValueError("Duplicate tokenizer pair")
            self.rules[left,right]=(rank,dest)

    def encode(self,text):
        raw=text.encode("ascii")
        if any(code not in PRINTABLE for code in raw):
            raise ValueError("Input must be printable ASCII")
        if self.kind=="sp-bpe":
            raw=b" ".join(raw.split())
            if raw:
                raw=b" "+raw
        groups=SPLIT.findall(raw) if self.kind=="byte-bpe" else (raw,)
        result=list(self.prefix)
        for fragment in groups:
            ids=[self.lookup[byte] for byte in fragment]
            while len(ids)>1 and self.merges:
                winner=None
                for pos,pair in enumerate(zip(ids,ids[1:])):
                    rule=self.rules.get(pair)
                    if rule and (winner is None or rule[0]<winner[0]):
                        winner=(rule[0],pos,rule[1])
                if winner is None:
                    break
                _,pos,dest=winner
                ids[pos:pos+2]=[dest]
            result.extend(ids)
        return result+self.suffix

    def decode(self,tokens):
        raw=b"".join(self.pieces[token] for token in tokens if token not in self.special)
        if self.kind=="sp-bpe" and raw.startswith(b" "):
            raw=raw[1:]
        return raw.decode("utf-8","replace")

    def blob(self):
        entries=[b"" if index in self.special else piece for index,piece in enumerate(self.pieces)]
        offsets=[0]
        for piece in entries:
            offsets.append(offsets[-1]+len(piece))
        offset_bytes=struct.pack(f"<{len(offsets)}H",*offsets)
        ordered=sorted((left,right,dest,rank) for rank,(left,right,dest) in enumerate(self.merges))
        pairs=b"".join(struct.pack("<HHHH",*pair) for pair in ordered)
        return pairs+offset_bytes+b"".join(entries)


def sentencepiece(path,vocab):
    data=memoryview(path.read_bytes())
    if len(data)<4 or vocab<259:
        raise ValueError("Expected a llama2.c tok*.bin with byte fallback")
    limit=struct.unpack_from("<i",data)[0]
    pieces=[]
    priorities=[]
    offset=4
    for index in range(vocab):
        score,length=struct.unpack_from("<fi",data,offset)
        offset+=8
        if not 0<=length<=limit or offset+length>len(data):
            raise ValueError("Invalid llama2.c token data")
        pieces.append(bytes(data[offset:offset+length]))
        priorities.append(score)
        offset+=length
    if offset!=len(data):
        raise ValueError("Tokenizer length or vocabulary mismatch")
    for byte in range(256):
        if pieces[3+byte]!=f"<0x{byte:02X}>".encode():
            raise ValueError("Unexpected byte fallback IDs")
        pieces[3+byte]=bytes([byte])
    index_by_piece={piece:index for index,piece in enumerate(pieces) if index>=259}
    lookup=[index_by_piece.get(bytes([code]),3+code) for code in range(128)]
    merges=[]
    for dest in sorted(range(259,vocab),key=lambda index:-priorities[index]):
        piece=pieces[dest]
        for cut in range(1,len(piece)):
            left,right=piece[:cut],piece[cut:]
            if left in index_by_piece and right in index_by_piece:
                merges.append((index_by_piece[left],index_by_piece[right],dest))
    return Tokenizer("sp-bpe",pieces,lookup,[1],[],[1,2],[0],merges,[0,1,2])


def alphabet():
    printable=list(range(33,127))+list(range(161,173))+list(range(174,256))
    codes=printable+[code for code in range(256) if code not in printable]
    return {chr(point):code for code,point in zip(codes,printable+list(range(256,512-len(printable))))}


def byte_bpe(folder,vocab,chat):
    source=json.loads((folder/"tokenizer.json").read_bytes())
    model=source["model"]
    pre=source.get("pre_tokenizer") or {}
    decoder=source.get("decoder") or {}
    if (model.get("type")!="BPE" or pre.get("type")!="ByteLevel" or pre.get("add_prefix_space")
            or decoder.get("type")!="ByteLevel" or (source.get("post_processor") or {}).get("type") not in (None,"ByteLevel")
            or not pre.get("use_regex",True) or source.get("normalizer") or model.get("dropout")
            or model.get("ignore_merges") or model.get("continuing_subword_prefix") or model.get("end_of_word_suffix")):
        raise ValueError("Only unnormalized GPT-style ByteLevel BPE is supported")
    config=json.loads((folder/"config.json").read_bytes())
    ids=model["vocab"].copy()
    added=source.get("added_tokens",[])
    if any(not item.get("special") for item in added):
        raise ValueError("Non-special added tokens require an explicit tokenizer adapter")
    ids.update({item["content"]:item["id"] for item in added})
    if len(ids)!=vocab or sorted(ids.values())!=list(range(vocab)):
        raise ValueError("BPE vocabulary must exactly match the model")
    byte_map=alphabet()
    special=sorted({item["id"] for item in added})
    pieces=[b""]*vocab
    for piece,index in ids.items():
        if index not in special:
            pieces[index]=bytes(byte_map[char] for char in piece)
    byte_ids={piece[0]:index for index,piece in enumerate(pieces) if len(piece)==1}
    if len(byte_ids)!=256:
        raise ValueError("Expected all 256 GPT byte tokens")
    lookup=[byte_ids[code] for code in range(128)]
    merges=[]
    for pair in model["merges"]:
        left,right=pair.split(" ") if isinstance(pair,str) else pair
        merges.append((ids[left],ids[right],ids[left+right]))
    prefix=[config["bos_token_id"]]
    suffix=[]
    stops=config["eos_token_id"]
    stops=list(stops) if isinstance(stops,list) else [stops]
    marker=["<|user|>","<|assistant|>","<|end|>"]
    supported=all(token in ids and ids[token] in special for token in marker)
    if chat is True and not supported:
        raise ValueError("Chat mode needs the Quasar role markers")
    if supported and chat is not False:
        user,assistant,end=[ids[token] for token in marker]
        prefix.extend([user,lookup[10]])
        suffix=[end,lookup[10],assistant,lookup[10]]
        if end not in stops:
            stops.append(end)
    special=sorted(set(special+stops+prefix[:1]))
    return Tokenizer("byte-bpe",pieces,lookup,prefix,suffix,stops,
                     [token for token in special if token not in stops],merges,special)


def custom(path,vocab):
    spec=json.loads(path.read_bytes())
    pieces=spec["pieces"]
    if len(pieces)!=vocab or not all(isinstance(piece,str) for piece in pieces):
        raise ValueError("pieces must be a list in classifier row order")
    special=spec["special"]
    if spec["unk"] not in special or not set(spec["stop"]).issubset(special):
        raise ValueError("Character stop/unknown IDs must be marked special")
    raw=[piece.encode("ascii") for piece in pieces]
    if any(len(piece)!=1 for index,piece in enumerate(raw) if index not in special):
        raise ValueError("Expected single ASCII characters")
    lookup_map={piece[0]:index for index,piece in enumerate(raw) if index not in special}
    if len(lookup_map)!=vocab-len(set(special)):
        raise ValueError("Duplicate character IDs")
    lookup=[lookup_map.get(code,spec["unk"]) for code in range(128)]
    return Tokenizer("chars",raw,lookup,spec["prefix"],spec.get("suffix",[]),spec["stop"],
                     [token for token in special if token not in spec["stop"]],[],special)


def load(folder,model,chat=None):
    folder=Path(folder)
    vocab=model.shape.vocab
    if (folder/"mcu_tokenizer.json").is_file():
        return custom(folder/"mcu_tokenizer.json",vocab)
    if model.source=="quasar-base":
        pieces=[bytes([code]) for code in range(256)]+[b""]*4
        return Tokenizer("bytes",pieces,list(range(128)),[256],[],[257],[256,258,259],[],list(range(256,260)))
    if model.source=="microt-v88":
        pieces=[bytes([code]) for code in range(256)]
        return Tokenizer("bytes",pieces,list(range(128)),[1],[],[2],[0,1],[],[0,1,2])
    if model.source=="llama2.c-v0":
        return sentencepiece(folder/f"tok{vocab}.bin",vocab)
    return byte_bpe(folder,vocab,chat)

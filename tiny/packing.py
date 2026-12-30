"""Lower a decoder to a bank-safe set of row-quantized linear operators."""
import hashlib
import math
from dataclasses import dataclass
import numpy as np

BANK=65536
LIMIT=0x5E000
SRAM=24576
STACK=1536
BLOCK_ORDER=("query","key","value","out","gate","up","down")


@dataclass
class Linear:
    name: str
    codes: np.ndarray
    multipliers: np.ndarray
    bits: int
    exponent: int
    address: int=0

    @property
    def row_size(self):
        return 4+((self.codes.shape[1]*self.bits//8+1)&~1)

    def chunks(self):
        encoded=(self.codes+(1<<(self.bits-1))).astype(np.uint8)
        if self.bits==4:
            encoded=encoded[:,::2] | (encoded[:,1::2]<<4)
        elif self.bits==3:
            triples=encoded.reshape(len(encoded),-1,8).astype(np.uint32)
            words=(triples<<(3*np.arange(8,dtype=np.uint32))).sum(2,dtype=np.uint32)
            encoded=words.astype("<u4").view("u1").reshape(len(encoded),-1,4)[:,:,:3].reshape(len(encoded),-1)
            if encoded.shape[1]%2:
                encoded=np.pad(encoded,((0,0),(0,1)))
        sums=self.codes.sum(axis=1)
        if np.abs(sums).max()>32767:
            raise ValueError("Dot correction outside int16")
        meta=np.stack((sums,self.multipliers),axis=1).astype("<i2").view(np.uint8)
        data=np.concatenate([meta,encoded],axis=1)
        pos=self.address
        start=0
        while start<len(data):
            room=(BANK-(pos&65535))//self.row_size
            if room==0:
                pos=((pos>>16)+1)*BANK
                continue
            part=data[start:start+room]
            yield pos,part.tobytes()
            pos+=len(part)*self.row_size
            start+=len(part)


def quantize(name,weights,bits):
    limit=1<<(bits-1)
    step=np.abs(weights).max(axis=1,keepdims=True)/(limit-1)
    step=np.maximum(step,1e-12)
    codes=np.clip(np.rint(weights/step),-limit,limit-1)
    if bits<8:
        best=np.full_like(step,np.inf)
        for factor in np.linspace(.60,1.06,24):
            trial=np.clip(np.rint(weights/(factor*step)),-limit,limit-1)
            denominator=(trial**2).sum(1,keepdims=True)
            scale=(trial*weights).sum(1,keepdims=True)/np.maximum(denominator,1)
            error=((weights-trial*scale)**2).sum(1,keepdims=True)
            codes=np.where(error<best,trial,codes)
            best=np.minimum(error,best)
    denominator=(codes**2).sum(1)
    scale=(codes*weights).sum(1)/np.maximum(denominator,1)
    signed=codes.astype(np.int64)
    bound=127*np.abs(signed).sum(axis=1)
    for exponent in range(26,0,-1):
        multipliers=np.rint(scale*(1<<exponent)).astype(np.int64)
        if multipliers.max()<=32767 and (multipliers*bound).max()<=2**31-1:
            if np.any((multipliers==0)&(denominator>0)):
                raise ValueError(f"Unrepresentable row scale in {name}")
            return Linear(name,signed,multipliers,bits,exponent)
    raise ValueError(f"Scale overflow in {name}")


def norm_parameter(values):
    maximum=np.abs(values).max()
    if maximum==0:
        raise ValueError("Zero RMSNorm")
    fraction=min(12,int(math.floor(math.log2(30000/(math.sqrt(len(values))*maximum)))))
    if fraction<3:
        raise ValueError("Norm scale out of range")
    return np.rint(values*(2**fraction)*math.sqrt(len(values))).astype(np.int64),fraction


def estimate_ram(shape,length,input_limit,cache_bits):
    size=shape.kv*2*cache_bits//8+2
    expansion=shape.hidden if shape.activation=="gelu" else 2*shape.hidden
    vectors=(shape.width*5+2*shape.kv+expansion)*2+max(shape.width,shape.hidden)
    persistent=1512+STACK+shape.vocab*2+(input_limit+34)*2+input_limit*2+256+length*2
    overhead=360
    return persistent+vectors+length*shape.layers*size+overhead


def config(model,tokenizer,precision="auto",context=None,cache_bits=8,input_limit=96):
    shape=model.shape
    if precision not in ("auto","q8","q4","q3") or cache_bits not in (4,8):
        raise ValueError("Expected --precision auto/q3/q4/q8 and --cache-bits 4/8")
    if shape.width%4 or shape.hidden%4 or shape.width>192 or shape.hidden>512 or shape.head>64 or shape.layers>16:
        raise ValueError("Need width and FFN divisible by 4, width <=192, FFN <=512, head <=64, layers <=16")
    if not 16<=input_limit<=192:
        raise ValueError("Input length must be 16..192")
    if precision=="q3" and (shape.width%8 or shape.hidden%8):
        raise ValueError("Q3 requires both dimensions divisible by 8")
    if shape.kv%2 or shape.vocab>4096 or len(tokenizer.pieces)!=shape.vocab:
        raise ValueError("Unsupported KV or vocabulary shape")
    maximum=min(shape.window,256)
    while maximum and estimate_ram(shape,maximum,input_limit,cache_bits)>SRAM-128:
        maximum-=1
    if maximum<4:
        raise ValueError("Less than four tokens of KV state fit in SRAM; try --cache-bits 4")
    length=maximum if context is None else context
    if not 4<=length<=maximum:
        raise ValueError(f"Requested {length} context tokens; maximum here is {maximum} with {cache_bits}-bit KV")
    if len(tokenizer.prefix)+len(tokenizer.suffix)>=min(shape.window,1024):
        raise ValueError("The prompt wrapper fills this model's entire session")
    stream=tokenizer.blob()
    if len(stream)>BANK:
        raise ValueError("Tokenizer must fit one 64 KiB data bank")
    matrices=[("embedding",model.embedding)]
    matrices.extend((f"{level}.{name}",block[name]) for level,block in enumerate(model.blocks)
                    for name in BLOCK_ORDER if name in block)
    if not shape.tied:
        matrices.append(("output",model.classifier))
    configs=[("q8",8,8),("mixed",8,4),("q4",4,4)] if precision=="auto" else [(precision,int(precision[1]),int(precision[1]))]
    if precision=="auto" and not (shape.width%8 or shape.hidden%8):
        configs.append(("q3",3,3))
    for mode,embed_bits,body_bits in configs:
        image=bytearray([255])*(6*BANK)
        regions={}
        def store(name,offset,data):
            image[offset:offset+len(data)]=data
            regions[name]={"offset":offset,"size":len(data)}
        store("tokenizer",BANK,stream)
        cursor=BANK+len(stream)+(len(stream)&1)
        operators=[]
        for name,weight in matrices:
            bits=embed_bits if name in ("embedding","output") else body_bits
            row_bytes=4+((weight.shape[1]*bits//8+1)&~1)
            if cursor+weight.shape[0]*row_bytes>LIMIT:
                cursor+=weight.shape[0]*row_bytes
                break
            operator=quantize(name,weight,bits)
            if (cursor&65535)+operator.row_size>BANK:
                cursor=((cursor>>16)+1)*BANK
            operator.address=cursor
            for chunk,(offset,data) in enumerate(operator.chunks()):
                if offset+len(data)>LIMIT:
                    cursor=offset+len(data)
                    break
                store(f"{name}/{chunk}",offset,data)
                cursor=offset+len(data)
            if cursor>LIMIT:
                break
            operators.append(operator)
        if cursor<=LIMIT and len(operators)==len(matrices):
            break
    else:
        raise ValueError(f"Packed {mode} tensors, scales and tokenizer exceed {LIMIT-BANK:,} data bytes")
    norm_values=[]
    for block in model.blocks:
        norm_values.extend([norm_parameter(block["pre"]),norm_parameter(block["post"])])
    norm_values.append(norm_parameter(model.norm))
    from .reference import forward
    activations={}
    rng=np.random.default_rng(195)
    forward(model,rng.integers(0,shape.vocab,size=min(shape.window,96)),activations)
    peak=max(np.abs(activations[name]).max() for name in ("embedding","residual","attention"))
    if not math.isfinite(peak) or peak<=0:
        raise ValueError("Invalid calibration; the residual stream is zero or non-finite")
    resbits=min(14,math.floor(math.log2(24000/peak)))
    if resbits<2 or round(shape.epsilon*shape.width*(1<<(2*resbits)))>=2**30:
        raise ValueError("Residuals outside supported range")
    return dict(shape=shape,model=model,tokenizer=tokenizer,context=length,cache_bits=cache_bits,resbits=resbits,
                input_limit=input_limit,precision=mode,image=image,operators=operators,norms=norm_values,
                regions=regions,ram_estimate=estimate_ram(shape,length,input_limit,cache_bits),
                data_bytes=sum(region["size"] for region in regions.values()),
                data_sha256=hashlib.sha256(image[BANK:]).hexdigest())

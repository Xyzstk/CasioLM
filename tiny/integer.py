"""Independent integer oracle for the firmware's fixed-point decoder."""
import math
import numpy as np
from .reference import frequencies

SIGMOID=np.rint(32768/(1+np.exp(-np.arange(769)/64))).astype(np.int64)
GAUSSIAN=np.rint(16384*(1+np.vectorize(math.erf)(np.arange(769)/(64*math.sqrt(2))))).astype(np.int64)
EXP=np.rint(32767*np.exp(-np.arange(769)/64)).astype(np.int64)


def shift_round(value,bits):
    if bits<0:
        return value<<(-bits)
    return (value+(1<<(bits-1)))>>bits if bits else value


def short(value):
    return np.clip(value,-32767,32767)


def project_vector(vector,bits=8):
    maximum=int(np.abs(vector).max())
    limit=(1<<(bits-1))-1
    shift=0
    while maximum>(limit<<shift):
        shift+=1
    return shift_round(vector,shift),shift


def linear(operator,activation,inbits,outbits):
    projected,shift=project_vector(activation)
    result=(operator.codes@projected)*operator.multipliers
    return short(shift_round(result,operator.exponent+inbits-shift-outbits))


def unit_residual(cfg):
    shape=cfg["shape"]
    return round(shape.epsilon*shape.width*(1<<(2*cfg["resbits"])))


def normalize(state,coefficients,epsilon):
    shift=0
    while np.abs(state).max()>(4095<<shift):
        shift+=1
    vector=shift_round(state,shift)
    norm=max(1,math.isqrt(int(vector@vector)+(epsilon>>(2*shift))))
    return (vector*coefficients+norm//2)//norm


def angles(shape):
    positions=min(1024,shape.window)
    table=frequencies(shape,max(16,positions))
    split=np.concatenate([table[:16],table[:positions:16]])
    return np.rint(split*16384).astype(np.int64)


def rotate(vector,table,position):
    low=table[position%16]
    high=table[16+position//16]
    cosine=shift_round(low[:,0]*high[:,0]-low[:,1]*high[:,1],14)
    sine=shift_round(low[:,1]*high[:,0]+low[:,0]*high[:,1],14)
    pairs=vector.reshape(-1,len(cosine),2)
    first,second=pairs[:,:,0],pairs[:,:,1]
    real=first*cosine-second*sine
    imag=first*sine+second*cosine
    return short(shift_round(np.stack([real,imag],axis=2).reshape(-1),14))


def exponential(gaps):
    return EXP[np.minimum(768,shift_round(gaps,2))]


def random_draw(state,bound):
    mask=0xffffffff
    state=(state+0x6d2b79f5)&mask
    mixed=((state^(state>>15))*(state|1))&mask
    mixed^=(mixed+(mixed^(mixed>>7))*(mixed|61))&mask
    return state,((mixed^(mixed>>14))*int(bound))>>32


def pick(logits,ignored,temp,seed):
    adjusted=logits.copy()
    adjusted[ignored]=-32768
    if not temp:
        return seed,int(adjusted.argmax())
    mass=exponential(((adjusted.max()-adjusted)*100+temp//2)//temp)
    mass[ignored]=0
    seed,draw=random_draw(seed,mass.sum())
    return seed,int(np.searchsorted(mass.cumsum(),draw,side="right"))


class Machine:
    def __init__(self,cfg):
        self.cfg=cfg
        self.shape=cfg["shape"]
        self.matrices={item.name:item for item in cfg["operators"]}
        self.trig=angles(self.shape)
        self.epsilon=unit_residual(cfg)
        self.reset()

    def reset(self):
        self.history=[[] for index in range(self.shape.layers)]
        self.position=0
        self.trace={}

    def attention(self,layer,query,key,value):
        shape=self.shape
        bits=self.cfg["cache_bits"]
        query=rotate(query,self.trig,self.position)
        key=rotate(key,self.trig,self.position)
        cache=self.history[layer]
        cache.append((project_vector(key,bits),project_vector(value,self.cfg["value_bits"])))
        if len(cache)>self.cfg["context"]:
            cache.pop(0)
        heads=shape.heads
        copies=heads//shape.kv_heads
        scores=[]
        values=[]
        factor=round(1024/math.sqrt(shape.head))
        for (kc,ks),(vc,vs) in cache:
            keys=np.repeat(kc.reshape(-1,shape.head),copies,axis=0)
            dot=(keys*query.reshape(heads,-1)).sum(1)
            scores.append(short(shift_round(shift_round(dot,8-ks)*factor,10)))
            values.append(np.repeat(vc.reshape(-1,shape.head),copies,axis=0)<<vs)
        scores=np.array(scores)
        weights=exponential(scores.max(0)-scores)
        den=weights.sum(0)
        normalized=((weights<<15)+(den>>1))//den
        attended=(normalized[:,:,None]*np.array(values)).sum(axis=0)
        return short(shift_round(attended.reshape(-1),15))

    def push(self,token,classify=True):
        cfg=self.cfg
        if self.position>=min(1024,self.shape.window):
            raise ValueError("Session full")
        rb=cfg["resbits"]
        embedding=self.matrices["embedding"]
        state=short(shift_round(embedding.codes[token]*embedding.multipliers[token],embedding.exponent-rb))
        self.trace["input"]=state
        for layer in range(self.shape.layers):
            def project(name,vector,inbits,outbits):
                return linear(self.matrices[f"{layer}.{name}"],vector,inbits,outbits)
            coeff,frac=cfg["norms"][2*layer]
            norm=normalize(state,coeff,self.epsilon)
            query=project("query",norm,frac,8)
            key=project("key",norm,frac,8)
            value=project("value",norm,frac,11)
            mixed=self.attention(layer,query,key,value)
            state=short(state+project("out",mixed,11,rb))
            self.trace[f"att{layer}"]=state
            coeff,frac=cfg["norms"][2*layer+1]
            norm=normalize(state,coeff,self.epsilon)
            up=project("up",norm,frac,9)
            gelu=self.shape.activation=="gelu"
            gate=up if gelu else project("gate",norm,frac,9)
            sigmoid=(GAUSSIAN if gelu else SIGMOID)[np.minimum(768,shift_round(abs(gate),3))]
            activated=shift_round(gate*np.where(gate<0,32768-sigmoid,sigmoid),15)
            product=activated if gelu else short(shift_round(activated*up,9))
            state=short(state+project("down",product,9,rb))
            self.trace[f"ff{layer}"]=state
        self.position+=1
        self.trace["residual"]=state
        if classify:
            coeff,frac=cfg["norms"][-1]
            norm=normalize(state,coeff,self.epsilon)
            head=self.matrices["embedding" if self.shape.tied else "output"]
            self.trace["logits"]=linear(head,norm,frac,8)
            if self.shape.activation=="gelu":
                self.trace["logits"]=np.clip(self.trace["logits"],-7680,7680)
            return self.trace["logits"]

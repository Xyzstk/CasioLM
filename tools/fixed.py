"""Integer oracle for the exact ROM quantizer, independent of the CCU8 kernels."""
import json
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]

def rounded(number, shift):
    return (number + (1<<(shift-1))) >> shift

def normalize(state):
    denom = math.isqrt(537 + int(state @ state))
    gain = (23726566 + (denom>>1)) // denom
    return np.clip(rounded(state*gain,16),-127,127)

def random32(seed):
    mask=0xffffffff
    seed=(seed+0x6d2b79f5)&mask
    mixed=((seed^(seed>>15))*(seed|1))&mask
    mixed^=(mixed+(mixed^(mixed>>7))*(mixed|61))&mask
    return mixed^(mixed>>14),seed

def sample(masses,seed):
    draw,seed = random32(seed)
    rank = (draw * int(masses.sum())) >> 32
    return int(np.searchsorted(masses.cumsum(),rank,side="right")),seed

def temper(values,temperature):
    if temperature==100: return values
    nonzero=values>0
    fractions,exponents=np.frexp(values[nonzero].astype(float))
    mantissas=(65536*fractions).astype(np.int64)
    slots=mantissas//128-256
    table=np.rint(4096*np.log2(1+np.arange(257)/256)).astype(np.int64)
    level=4096*(exponents.astype(np.int64)-1)+table[slots]+rounded((mantissas%128)*(table[slots+1]-table[slots]),7)
    delta=((level.max()-level)*100+4*temperature)//(8*temperature)
    scales=np.rint(1048576*2**(-(delta%512)/512)).astype(np.int64)
    adjusted=np.zeros_like(values)
    adjusted[nonzero]=np.floor(np.ldexp(scales.astype(float),-(delta//512).astype(np.int32))+0.5).astype(np.int64)
    return adjusted

class Model:
    def __init__(self, folder=ROOT):
        folder = Path(folder)
        rom = (folder/"model/rom.bin").read_bytes()
        self.layout = json.loads((folder/"build/layout.json").read_bytes())
        info = self.layout["symbols"]
        def table(name,kind,size):
            return np.frombuffer(rom,kind,count=size,offset=info[name]).astype(np.int64)
        self.codes = table("encode_cache","u1",256)
        self.levels = table("decode_cache","u1",512)[::2]-128
        self.rms = table("input_rms","<u2",384)
        self.bias = table("bias","<i2",384)
        self.rel = table("position","<i2",384).reshape(3,128)
        self.exps = table("exps","<u2",769)
        self.lookup = np.frombuffer(rom,"u1",offset=0x50000,count=384*128).reshape(384,128).astype(np.int64)-128
        self.matrices = []
        for mid in range(19):
            address = (1+mid//6)*65536 + (mid%6)*10240
            rows = 384 if mid==18 else 128
            packed = np.frombuffer(rom,"u1",offset=address,count=rows*80).reshape(rows,4,20)
            pairs = packed[:,:,:16]
            values = np.stack((pairs&15, pairs>>4),axis=3).reshape(rows,4,32).astype(np.int64)-8
            params = packed[:,:,16:].copy().view("<i2").astype(np.int64)
            assert np.array_equal(params[:,:,0],-128*values.sum(2))
            self.matrices.append((values*params[:,:,1,None]).reshape(rows,128))
        self.reset()

    def reset(self):
        self.ids=[]
        self.cache=np.zeros((2,128,128),dtype=np.int64)
        self.hists=np.zeros((3,128,128),dtype=np.int64)
        self.hidden=None
        self.states={}
        self.trace={}

    def project(self,mid,vector):
        return rounded(self.matrices[mid]@vector,16)

    def scores(self,level,mid,head,hidden):
        history = self.hists[level,:len(self.ids)]
        current = np.clip(self.project(mid+1,hidden),-127,127)
        previous = np.clip(self.project(mid,hidden),-127,127)
        raw = rounded(history@current,6) + self.rel[head,:len(self.ids)][::-1]
        raw[1:] += rounded(history[:-1]@previous,6)
        self.trace["query_here_words"]=current+128
        self.trace["query_prev_words"]=previous+128
        self.trace["scores"]=raw
        return raw

    def masses_for(self,deltas):
        assert deltas.min()>=0
        return self.exps[np.minimum(768,(deltas+2)>>2)]

    def push(self,token):
        if len(self.ids)==128:
            tail=self.ids[-64:]
            self.reset()
            for kept in tail:
                self.push(kept)
        place=len(self.ids)
        if place:
            for level in (1,2):
                self.hists[level,place-1]=self.cache[level-1,place-1]
        self.ids.append(token)
        hidden=self.lookup[token]
        state=rounded(hidden*self.rms[token],9)
        for level in range(2):
            self.hists[level,place]=hidden
            for head in range(2):
                mid=level*8 + head*3
                self.states[2+level*3+head]=(hidden.copy()+128,state.copy())
                if place:
                    scores=self.scores(level,mid,head,hidden)
                    masses=self.masses_for(scores.max()-scores)
                    denominator=masses.sum()
                    mixed=(masses@self.hists[level,:place+1]+denominator//2)//denominator
                else:
                    mixed=hidden
                state=state+self.project(mid+2,mixed)
            self.states[4+level*3]=(hidden.copy()+128,state.copy())
            relu=np.clip(self.project(level*8+6,normalize(state)),0,127)
            state=state+self.project(level*8+7,relu)
            hidden=normalize(state)
            self.cache[level,place]=self.levels[self.codes[hidden+128]]
        self.states[8]=(hidden.copy()+128,state.copy())
        self.hists[2,place]=hidden
        self.hidden=hidden
        self.trace["hidden"]=hidden+128
        self.trace["residual"]=state

    def predict(self,temperature=100):
        logits=self.project(18,self.hidden)+self.bias
        copy=self.scores(2,16,2,self.hidden)
        peak=max(logits[0],logits[2:].max(),*(copy[index] for index,token in enumerate(self.ids) if token!=1))
        masses=self.masses_for(np.maximum(0,peak-logits))
        copies=self.masses_for(np.maximum(0,peak-copy))
        np.add.at(masses,self.ids,copies)
        masses[1]=0
        self.trace["best_id"]=np.array([masses.argmax()])
        masses=temper(masses,temperature)
        self.trace["logits"]=logits
        self.trace["masses"]=masses
        self.trace["total_mass"]=np.array([masses.sum()])
        return masses

    def compare(self,ram,keys=None):
        symbols=self.layout["symbols"]
        dtypes={"residual":"<i2","logits":"<i2","scores":"<i2","masses":"<u4","total_mass":"<u4","best_id":"<u2"}
        for key in keys or self.trace.keys():
            if key=="query_prev_words" and len(self.ids)==1:
                continue
            target=self.trace[key]
            actual=np.frombuffer(ram,dtypes.get(key,"u1"),offset=symbols[key]-0x9000,count=len(target))
            if not np.array_equal(actual,target):
                mismatch=np.flatnonzero(actual!=target)
                raise AssertionError(f"{key}: {len(mismatch)}/{len(target)} differ, index {mismatch[0]}: ROM={actual[mismatch[0]]}, expected={target[mismatch[0]]}")
        return True

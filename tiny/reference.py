"""Floating-point baseline for a normalized Llama graph, without remote model code."""
import math
import numpy as np


def frequencies(shape,length):
    rate=shape.theta**(-np.arange(0,shape.head,2,dtype=np.float64)/shape.head)
    phase=np.outer(np.arange(length,dtype=np.float64),rate)
    return np.stack([np.cos(phase),np.sin(phase)],axis=-1)


def softmax(scores):
    mass=np.exp(scores-np.max(scores,axis=-1,keepdims=True))
    return mass/mass.sum(axis=-1,keepdims=True)


def forward(model,tokens,stats=None):
    shape=model.shape
    length=len(tokens)
    if not 1<=length<=shape.window:
        raise ValueError("Input length out of bounds")
    trig=frequencies(shape,length)[:,None,:,:]
    def rotate(values):
        pairs=values.reshape(length,-1,shape.head//2,2)
        real,imag=pairs[...,0],pairs[...,1]
        cosine,sine=trig[...,0],trig[...,1]
        return np.stack((real*cosine-imag*sine,real*sine+imag*cosine),axis=-1).reshape(length,-1,shape.head)
    def norm(state):
        return state/np.sqrt((state**2).mean(axis=-1,keepdims=True)+shape.epsilon)
    def inspect(name,values):
        if stats is not None:
            stats.setdefault(name,[]).append(values)
        return values
    state=inspect("embedding",model.embedding[tokens])
    for block in model.blocks:
        hidden=norm(state)*block["pre"]
        queries=inspect("query",rotate(hidden@block["query"].T))
        keys=inspect("key",rotate(hidden@block["key"].T))
        values=inspect("value",(hidden@block["value"].T).reshape(length,shape.kv_heads,shape.head))
        copies=shape.heads//shape.kv_heads
        scores=np.einsum("thd,shd->hts",queries,np.repeat(keys,copies,axis=1))/np.sqrt(shape.head)
        weights=softmax(np.where(np.tri(length,dtype=bool),scores,-np.inf))
        mixed=inspect("mixed",np.einsum("hts,shd->thd",weights,np.repeat(values,copies,axis=1)).reshape(length,-1))
        state=inspect("attention",state+mixed@block["out"].T)
        hidden=norm(state)*block["post"]
        up=inspect("up",hidden@block["up"].T)
        if shape.activation=="gelu":
            activated=inspect("gelu",up*(1+np.vectorize(math.erf)(up/np.sqrt(2)))/2)
        else:
            gate=inspect("gate",hidden@block["gate"].T)
            activated=inspect("silu",gate/(1+np.exp(-gate))*up)
        state=inspect("residual",state+activated@block["down"].T)
    logits=(norm(state)*model.norm)@model.classifier.T
    if shape.activation=="gelu":
        logits=np.clip(logits,-30,30)
    return inspect("logits",logits)

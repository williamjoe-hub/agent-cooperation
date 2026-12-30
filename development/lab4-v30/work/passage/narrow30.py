"""Small policy-improvement table for recurring two-chef bottleneck situations.
Each entry is estimated from paired local training rollouts starting in the same state.
"""
from pathlib import Path
from functools import lru_cache
import numpy as np
from dynamics import encode
from rescue27 import send

ROOT=Path(__file__).parent
TABLE='narrow30.npz'

@lru_cache(1)
def policy():
    with np.load(ROOT/TABLE,allow_pickle=False)as f:
        return tuple(map(int,f['range'])),dict(zip(map(int,f['keys']),map(int,f['actions'])))

def stamp(z,i,a):
    return ((a+1)<<34)|(z[i]<<25)|(z[1-i]<<16)|((z[i+2]>>1)<<13)|((z[3-i]>>1)<<10)|(z[4][0]<<5)|z[4][1]

def eligible(e):
    k=e.k
    return (not e.response.unseen and k.w==9 and tuple(k.pots)==(7,13)
            and tuple(k.onions)==(18,) and tuple(k.plates)==(45,) and tuple(k.goals)==(59,))

def act(e,o,old):
    a=int(old(e,o))
    f=getattr(e,'forecast26',None)
    if e.active or not getattr(f,'promoted',False) or not eligible(e):return a
    (lo,hi,gap,flags),table=policy()
    t=o['step']
    if t<lo or t>=hi or t-getattr(e,'changed30',-1000)<gap:return a
    if flags&2 and not f.use_reply:return a
    if flags&4 and f.use_reply:return a
    z=encode(e.k,o)
    if z[5]:return a
    key=stamp(z,e.role,a)
    if flags&1:
        from flow19 import compass
        key+=(compass(e.k)[z[e.role]]-z[e.role])<<25
    u=table.get(key)
    if u is None or u==a:return a
    e.changed30=t
    b=int(send(e,u))
    if hasattr(f,'probe'):f.probe.pick=-1
    if hasattr(e,'turns27'):e.turns27.last=b
    if hasattr(e,'order29'):e.order29.last=b
    if hasattr(e,'aid27'):e.aid27.w.last=b
    if hasattr(e,'sunrise29'):e.sunrise29.w.last=b;e.sunrise29.actor.pick=-1
    return b

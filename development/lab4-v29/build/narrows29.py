"""Small conservative adjustments to recurrent serving and loading sequences.
The lookup key uses only this board state and the baseline policy's proposed action.
"""
from functools import lru_cache
from pathlib import Path
import numpy as np
from dynamics import encode
from rescue27 import send
ROOT=Path(__file__).parent
SETTINGS=()
@lru_cache(4)
def book(tag):
    with np.load(ROOT/('narrows29_'+tag+'.npz'),allow_pickle=False) as p:
        return dict(zip(map(int,p['keys']),map(int,p['actions'])))
def stamp(z,i,a):
    return ((a+1)<<34)|(z[i]<<25)|(z[1-i]<<16)|((z[i+2]>>1)<<13)|((z[3-i]>>1)<<10)|(z[4][0]<<5)|z[4][1]
def respond(e,o,old):
    a=int(old(e,o))
    t=o['step']
    if e.active or not SETTINGS:return a
    f=getattr(e,'forecast26',None)
    if not getattr(f,'promoted',False):return a
    z=None
    for name,lo,hi,gap,flags in SETTINGS:
        if t<lo or t>=hi or t-getattr(e,'last_narrows29',-100)<gap:continue
        if flags&2 and not f.use_reply:continue
        if flags&4 and f.use_reply:continue
        if z is None:
            z=encode(e.k,o)
            if z[5]:return a
        key=stamp(z,e.role,a)
        if flags&1:
            from flow19 import compass
            key+=(compass(e.k)[z[e.role]]-z[e.role])<<25
        u=book(name).get(key)
        if u is None or u==a:continue
        e.last_narrows29=t
        b=int(send(e,u))
        if hasattr(f,'probe'):f.probe.pick=-1
        if hasattr(e,'turns27'):e.turns27.last=b
        if hasattr(e,'aid27'):e.aid27.w.last=b
        if hasattr(e,'sunrise29'):e.sunrise29.w.last=b;e.sunrise29.actor.pick=-1
        return b
    return a

"""Finite-horizon response to observed routing patterns."""
import numpy as np
from functools import lru_cache
from flow19 import compass
import track25
def key(k,z,i):
    if len(z[5])>3:return
    d=0
    for c,h in reversed(z[5]):
        d=(d<<8)+c+(82 if h==5 else 164 if h==9 else 0)
    a=compass(k)[z[i]]
    return (d<<34)|(a<<25)|(z[1-i]<<16)|((z[i+2]>>1)<<13)|((z[3-i]>>1)<<10)|(z[4][0]<<5)|(z[4][1]if len(z[4])>1 else 23)
@lru_cache(6)
def read(path):
    with np.load(path,allow_pickle=False)as f:
        return f['keys'],f['actions']
def fetch(k,z,i,path,remaining):
    stamp=key(k,z,i)
    if stamp is None:return
    keys,actions=read(path)
    if remaining and stamp<1<<50:
        timed=stamp|((remaining+16)<<54)
        j=int(keys.searchsorted(np.uint64(timed)))
        if j<len(keys)and int(keys[j])==timed:return int(actions[j])
    j=int(keys.searchsorted(np.uint64(stamp)))
    if j<len(keys)and int(keys[j])==stamp:return int(actions[j])
def select(e,w,z,variant,path):
    if w.pause>5 or w.blocked>4:return
    if variant%10==1 and not w.strong(5):return
    if variant%10==2 and not w.strong(13):return
    if variant%10==3 and w.other(5):return
    x=fetch(e.k,z,e.role,path,(400-w.step)if variant<10 else 0)
    if x is not None and not(w.last==x and w.pause>2 and x!=4):
        return x
def trial(e,o,orig,path,version):
    w,z=track25.entry(e,o)
    if not e.active:
        a=select(e,w,z,version,path)
        if a is not None:return w.sent(e,track25.override(e,a),1)
    return w.sent(e,orig(e,o),0)

"""Sparse long-horizon policy from an offline population response model."""
from functools import lru_cache
from switch14 import Match
from dynamics import encode
import numpy as np
@lru_cache(128)
def compass(k):
    table={}
    for c in k.floor:
        p=None
        for j,d in enumerate((-k.w,k.w,1,-1)):
            s=4*c+j
            if c+d in k.floor:
                if p is None:p=s
                table[s]=p
            else:table[s]=s
    return table
def lookup(k,z,i,book,kind):
    if len(z[5])>3:return
    co=compass(k)
    s=co[z[i]]
    q=z[1-i] if kind==2 else co[z[1-i]]
    items=0
    for c,h in reversed(z[5]):
        if h==9 or c>=128:return
        items=(items<<8)+c+128*(h==5)
    ts=z[4]
    code=(items<<34)|(s<<25)|(q<<16)|((z[i+2]//2)<<13)|((z[3-i]//2)<<10)|(ts[0]<<5)|(ts[1] if len(ts)>1 else 23)
    keys,moves=book
    j=int(keys.searchsorted(np.uint64(code)))
    if j<len(keys) and int(keys[j])==code:
        return int(moves[j])

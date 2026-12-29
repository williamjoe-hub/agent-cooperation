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
def locate(k,z,i,keys):
    if len(z[5])>3:return
    co=compass(k)
    s=co[z[i]]
    q=z[1-i]
    items=0
    for c,h in reversed(z[5]):
        if h==9 or c>=128:return
        items=(items<<8)+c+128*(h==5)
    ts=z[4]
    code=(items<<34)|(s<<25)|(q<<16)|((z[i+2]//2)<<13)|((z[3-i]//2)<<10)|(ts[0]<<5)|(ts[1] if len(ts)>1 else 23)

    j=int(keys.searchsorted(np.uint64(code)))
    if j<len(keys) and int(keys[j])==code:
        return j

from dynamics import step
import math
def evidence(r,k,o,z,i,predictor):
    if not hasattr(r,'prob'):
        r.prob=[0.,0.,0.]
    if o is None:return
    keys,table=predictor
    j=locate(k,o,i,keys)
    if j is None:return
    if o[3-i]!=z[3-i]:
        acts=[5]
    elif o[1-i]//4!=z[1-i]//4:
        acts=[z[1-i]%4]
    else:
        acts=[b for b in range(6) if step(k,o,*((b,r.last)if i else(r.last,b)))[0]==z]
    if not acts:return
    if len(acts)==1:
        a,b,c=table[j,:,acts[0]].tolist()
    else:
        a,b,c=[sum(row[h]for h in acts)for row in table[j].tolist()]
    r.prob=[max(-16.,min(16.,.984*v+math.log(8+x))) for v,x in zip(r.prob,(a,b,c))]
    peak=max(r.prob)
    r.prob=[v-peak for v in r.prob]

from inspect_routes import *
from collections import Counter
import numpy as np
from functools import lru_cache
from pair22 import options
import time
from baseline import avail,clean
@lru_cache(10000)
def finish(k,z,h):
    if h<=0:return None
    s,t,a,b,v,it=z
    if a!=9 and b!=9 and not any(g==9 for c,g in it):
        if min(v)>=h or min(v)+1+min(k.link[p,k.goals[0]] for p in k.pots)>h:return None
    for y,d,m in options(k,z):
        if len(m)>h:continue
        if d:return m
        part=finish(k,y,h-len(m))
        if part:return m+part
    return None
if __name__=='__main__':
    for path in sorted((D/'records').glob('*.json')):
        r,k,starts,moves=get(path.stem.split('_')[-1])
        if k.bridge:continue
        score=0;poss=0;fallback=0;slack=0;early=0;case=None
        for z,seq,count,lim in zip(starts,moves,r['orders'],r['len']):
            if lim>=400:continue
            n=0
            for a,b in seq[:lim]:
                z,d=step(k,z,a,b);n+=d
            if n<len(count):fallback+=1;continue
            left=400-lim
            slack+=left
            if min(z[4])<left or 9 in z[2:4]:
                poss+=1
                if left>=22:early+=1
                p=finish(k,z,min(left,40))
                if p:
                    score+=1;case=(z,left,p)
        if poss or fallback:
            print(r['m'],score,poss,fallback,early,slack,case,flush=True)
        clean();finish.cache_clear()


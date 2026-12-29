"""Production-equivalent option rollout and diagnostic hard switch."""
from atrium25 import Canto
from sprout25 import Pass,load,logits
from terrace25 import Long
from track25 import entry,override
import numpy as np
def choose(a,z,t,p,perturb):
    if isinstance(a,Canto):
        u=a.move(z,t)if a.pick>=0 else -1
        if u>=0:return u
        x,h=a.features(z,t)
        y=logits(x,h,p);k=int(y.argmax())
        if perturb and ((a.tail>=3 and a.tail%4==3)or (a.empty>=28 and a.empty%5==3)or(a.blocked>=7 and t%5==0)):
            y[k]-=100;alt=int(y.argmax())
            if h[alt]>-40:k=alt
        a.pick=k;a.tick=t
        u=a.move(z,t)
        return u if u>=0 else 4
    if a.pick<0:
        x,h=a.features(z,t)
        y=logits(x,h,p);k=int(y.argmax())
        if perturb and ((a.still_me>=3 and a.still_me%4==3)or(a.dry25>=28 and a.dry25%5==3)):
            y[k]-=100;alt=int(y.argmax())
            if h[alt]>-40:k=alt
        a.pick=k;a.tick=t
    return a.move(z)
def update(e,w,z,t):
    m=e.surface24
    if not hasattr(e,'score25'):
        e.score25=(Pass if m==2 else Long if m==8 else Canto)(e.k,z,e.role)
        e.score25.still_me=e.score25.dry25=0
    a=e.score25
    if t:
        a.note(z,w.last,t)
        if m in (2,8):
            x=w.before;i=e.role
            a.still_me=a.still_me+1 if z[i]==x[i] and z[2+i]==x[2+i]else 0
            a.dry25=w.dry
    return a
def trial(e,o,old,version,more):
    from pathlib import Path
    w,z=entry(e,o);t=o['step'];a=update(e,w,z,t)
    if e.active or t<version:
        a.pick=-1
        return w.sent(e,old(e,o),0)
    path=Path(__file__).resolve().parent/'act'/more[0]/('net'+more[1]+'.npz')
    act=choose(a,z,t,load(path),int(more[2]))
    return w.sent(e,override(e,act),7)

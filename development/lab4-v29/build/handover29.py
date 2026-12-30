"""Public long partition. Stay with the existing convention while it is productive."""
from pathlib import Path
from functools import lru_cache
from dynamics import encode
from track25 import Track
from shelf29 import Quay
from arrival25 import Arrival,bank
from sprout25 import load

@lru_cache(6)
def net(tag):return load(Path(__file__).parent/('quay29_'+tag+'.npz'))
def allow(w,a,k,z,i,t,root,mode):
    if w.strong(6) or min(w.bad)<max(3,.095*t):return False
    r,b,p,g,c=a.reader.vote(k,z,i,t,8,bank(root/'fit25_arrival10.npz'))
    if mode==1:return r<.19 and b<.3 and p>.58
    if mode==2:return r<.225 and b<.4 and min(w.bad)>=.13*t
    if mode==3:return r<.2 and (w.dry>=28 or w.fed<.059*t or w.still>=6) and b<.35
    if mode==4:return r<.18 and b<.32 and (p>.49 or w.fed<.04*t)
    if mode==5:return t>=39 and r<.21 and b<.41 and w.fed<.082*t
    return False

def run(e,o,old,name,mode):
    if getattr(e,'tow29',False):return old(e,o)
    i=e.role;k=e.k;z=encode(k,o);t=o['step']
    if not hasattr(e,'serve29'):
        if z[i]//4%k.w>=k.w//2:
            e.tow29=True
            return old(e,o)
        a=e.serve29=Quay(k,z,i)
        a.reader=Arrival()
        a.track=Track()
        a.committed=False
    a=e.serve29;w=a.track
    if t:a.note(z,w.last,t)
    if not a.committed:
        w.observe(k,z,i,t)
        a.reader.watch(k,z,i,t,w.last)
        if not e.active and t in (14,25,39,52,68) and allow(w,a,k,z,i,t,e.root24,mode):
            a.committed=True
            a.pick=-1
        else:
            if t>=68:e.tow29=True
            w.last=int(old(e,o));return w.last
    w.last=a.take(z,t,net(name))
    return w.last


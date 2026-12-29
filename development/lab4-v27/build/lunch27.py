"""Finite-horizon continuation tables for behavior supported by the current observations."""
from pathlib import Path
from dynamics import encode
from track25 import Track,override
from rail25 import fetch
ROOT=Path(__file__).parent
CONFIG={3:('duo',10),4:('delivery',18),7:('main',10)}
def path(m,name):
    return ROOT/'rail'/name/('m%d.npz'%m)
def pick(e,w,z,m,mode):
    if mode=='duo':
        return e.sides27
    if mode=='delivery':
        return 'broth' if w.ll[1]>=max(w.ll[0],w.ll[2])else None
    if mode=='main':return 'broth'
    if mode=='choir':return 'stew'+str(w.ll.index(max(w.ll)))
    return mode
def play(e,o,old):
    m=e.surface24
    if m not in CONFIG or getattr(e,'rail_end27',False):return old(e,o)
    t=o['step'];z=encode(e.k,o);i=e.role
    if not hasattr(e,'turns27'):
        e.turns27=Track()
        if m==3:e.sides27=('left'if z[i]//4%e.k.w<e.k.w//2 else'right')+'AB'[i]
    w=e.turns27;w.observe(e.k,z,i,t)
    if t>=44 and w.other(13):e.rail_end27=True
    prev=w.last;a=old(e,o);w.last=int(a)
    mode,delay=CONFIG[m]
    if e.active or not w.strong(delay) or w.pause>5 or w.blocked>=4:return a
    name=pick(e,w,z,m,mode)
    if not name:return a
    u=fetch(e.k,z,i,path(m,name),400-t)
    if u is None or u==a or w.pause>2 and prev==u and u!=4:return a
    if hasattr(e,'track25'):e.track25.last=u
    if hasattr(e,'forecast26'):e.forecast26.w.last=u
    if hasattr(e,'room26'):e.room26.last=u
    if hasattr(e,'sense24'):e.sense24.last=u
    if hasattr(e,'m25'):e.m25.last=u;e.m25.option=-1
    return w.sent(e,override(e,u),21)
def trial(e,o,old,etc):
    return play(e,o,old)


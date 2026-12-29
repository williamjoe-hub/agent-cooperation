"""Finite-horizon option for an observed scripted teammate on a small room or a supply corridor."""
from dynamics import encode
from track25 import Track,override
from rail25 import fetch
from pathlib import Path
ROOT=Path(__file__).parent
def preferred(e,z,mode):
    if e.surface24==1:stem='candle'
    elif z[e.role]//4%e.k.w<e.k.w//2:stem='supply'
    else:return None
    if mode==0:return stem
    if mode==1:return stem+'B'
    return stem+('B' if e.role==1 else '')
def play(e,o,old,delay=10,mode=2):
    if getattr(e,'pantry_done',False):return old(e,o)
    k=e.k;z=encode(k,o);t=o['step'];m=e.surface24
    if not hasattr(e,'pantry27'):
        e.pantry27=Track();e.source27=preferred(e,z,mode)
    if e.source27 is None:
        e.pantry_done=True;return old(e,o)
    w=e.pantry27
    w.observe(k,z,e.role,t)
    if t>=44 and w.other(13):e.pantry_done=True
    prev=w.last;a=old(e,o);w.last=int(a)
    if e.active or not w.strong(delay)or w.pause>5 or w.blocked>=4:return a
    name=e.source27
    u=fetch(k,z,e.role,ROOT/'rail'/name/('m%d.npz'%m),400-t)
    if u is None or u==a or w.pause>2 and prev==u and u!=4:return a
    for field in ('track25','room26','sense24'):
        if hasattr(e,field):getattr(e,field).last=u
    if hasattr(e,'forecast26'):e.forecast26.w.last=u
    if hasattr(e,'m25'):e.m25.last=u;e.m25.option=-1
    if hasattr(e,'score25'):e.score25.pick=-1
    return w.sent(e,override(e,u),22)
def trial(e,o,old,etc):
    return play(e,o,old,int(etc[0]),int(etc[1]))


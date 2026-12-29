"""Choose a rule-specific dynamic policy using only the observed actions."""
from supper27 import *
def playstyle(e,o,old,v,wait=10):
    m=e.surface24
    if not hasattr(e,'routes27'):
        e.routes27=None
        if m==3:
            e.routes27=ROOT/'rail'/('left' if encode(e.k,o)[e.role]//4%e.k.w<e.k.w//2 else 'right')
        e.turns27=Track();e.finished27=False
    t=o['step'];z=encode(e.k,o);w=e.turns27
    w.observe(e.k,z,e.role,t)
    if t>=44 and w.other(13):e.finished27=True
    previous=w.last;a=old(e,o);w.last=int(a)
    if e.active or e.finished27 or not w.strong(wait)or w.pause>5 or w.blocked>=4:return a
    if m==3:
        where=Path(str(e.routes27)+'AB'[e.role])
    else:
        choice=w.ll.index(max(w.ll))
        name='stew'+str(choice)
        gap=max(w.ll)-sorted(w.ll)[1]
        if gap<.20*v:name='broth'
        where=ROOT/'rail'/name
    u=fetch(e.k,z,e.role,where/('m%d.npz'%m),400-t)
    if u is None or u==a or w.pause>2 and previous==u and u!=4:return a
    if hasattr(e,'track25'):e.track25.last=u
    if hasattr(e,'forecast26'):e.forecast26.w.last=u
    if hasattr(e,'room26'):e.room26.last=u
    if hasattr(e,'sense24'):e.sense24.last=u
    if hasattr(e,'m25'):e.m25.last=u;e.m25.option=-1
    return w.sent(e,override(e,u),21)
def trial(e,o,old,etc):return playstyle(e,o,old,int(etc[0]))


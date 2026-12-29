"""Shorten handoff delays and protect end-of-episode deliveries against visible rule behavior."""
from pathlib import Path
from dynamics import encode
from track25 import Track,override
from rail25 import fetch
ROOT=Path(__file__).parent
CONFIG={0:('rehearsal',0)}
def decide(e,o,old,name,v):
    if not hasattr(e,'turns27'):
        e.turns27=Track()
        e.turnsClosed27=False
    if e.turnsClosed27:return old(e,o)
    t=o['step'];z=encode(e.k,o);i=e.role;w=e.turns27
    w.observe(e.k,z,i,t)
    if t>=44 and w.other(13):e.turnsClosed27=True
    previous=w.last;a=old(e,o);w.last=int(a)
    if e.active or w.pause>5 or w.blocked>=4 or not w.strong([6,10,14,5][v%4]):return a
    if v>=40 and t<400-v:return a
    path=ROOT/'rail'/name/('m%d.npz'%e.surface24)
    u=fetch(e.k,z,i,path,400-t)
    if u is None or u==a or w.pause>2 and previous==u and u!=4:return a
    if hasattr(e,'track25'):e.track25.last=u
    if hasattr(e,'forecast26'):e.forecast26.w.last=u
    if hasattr(e,'room26'):e.room26.last=u
    if hasattr(e,'sense24'):e.sense24.last=u
    if hasattr(e,'m25'):e.m25.last=u;e.m25.option=-1
    return w.sent(e,override(e,u),21)
def play(e,o,old):
    return decide(e,o,old,*CONFIG[e.surface24])if e.surface24 in CONFIG else old(e,o)
def trial(e,o,old,etc):
    return decide(e,o,old,etc[0],int(etc[1]))


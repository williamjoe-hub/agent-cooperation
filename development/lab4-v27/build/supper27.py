"""Consult a time-indexed rule-policy when the observed behavior matches its model."""
from pathlib import Path
from dynamics import encode
from track25 import Track,override
from rail25 import fetch
ROOT=Path(__file__).parent
CONFIG={0:('broth',10),3:('left',10),4:('broth',10),7:('broth',10)}
def board(e,o,spec):
    name,delay=spec
    if e.surface24==3:
        if encode(e.k,o)[e.role]//4%e.k.w>=e.k.w//2:return
        name+='AB'[e.role]
    return ROOT/'rail'/name/('m%d.npz'%e.surface24)
def move(e,w,z,t,path,delay):
    if w.pause>5 or w.blocked>=4 or not w.strong(delay):return
    if e.surface24==4 and w.ll[1]<max(w.ll[0],w.ll[2]):return
    return fetch(e.k,z,e.role,path,400-t)
def play(e,o,old,cfg):
    m=e.surface24
    if m not in cfg:return old(e,o)
    if not hasattr(e,'turns27'):
        e.turns27=Track()
        e.rail27=board(e,o,cfg[m])
    if not e.rail27:return old(e,o)
    t=o['step'];z=encode(e.k,o);i=e.role;w=e.turns27
    w.observe(e.k,z,i,t)
    if t>=44 and w.other(13):e.rail27=None
    previous=w.last;a=old(e,o);w.last=int(a)
    if e.active or not e.rail27:return a
    u=move(e,w,z,t,e.rail27,cfg[m][1])
    if u is None or u==a or w.pause>2 and previous==u and u!=4:return a
    if hasattr(e,'track25'):e.track25.last=u
    if hasattr(e,'forecast26'):e.forecast26.w.last=u
    if hasattr(e,'room26'):e.room26.last=u
    if hasattr(e,'sense24'):e.sense24.last=u
    if hasattr(e,'m25'):e.m25.last=u;e.m25.option=-1
    return w.sent(e,override(e,u),21)
def trial(e,o,old,etc):
    cfg=CONFIG if not etc or not int(etc[0])else {m:(name,int(etc[0])) for m,(name,d) in CONFIG.items()}
    return play(e,o,old,cfg)


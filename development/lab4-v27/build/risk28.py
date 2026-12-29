"""Respond to the partner's observed progress, using a policy fitted to a population of stochastic learners."""
from dynamics import encode
from track25 import Track,override
from rail25 import fetch
from pathlib import Path
ROOT=Path(__file__).parent
def play(e,o,old,name,delay=17,variant=0):
    if getattr(e,'risk_off',False):return old(e,o)
    k=e.k;z=encode(k,o);t=o['step'];m=e.surface24
    if not hasattr(e,'risk28'):
        e.risk28=Track()
        code=name
        if m in (2,8):code+=('L' if z[e.role]//4%k.w<k.w//2 else 'R')
        e.riskfile=ROOT/'rail'/code/('m%d.npz'%m)
    w=e.risk28
    w.observe(k,z,e.role,t)
    if t>=48 and w.strong(16):e.risk_off=True
    prev=w.last;a=old(e,o);w.last=int(a)
    if e.active or not w.other(delay)or w.pause>3 or w.blocked>=3:return a
    if variant==1 and t<300:return a
    if variant==2 and t>52 and (w.moved<.2*t or w.silent>62):return a
    if variant==3 and w.dry<15 and t<=300:return a
    if variant==4 and w.silent<32 and t>32:return a
    if variant==5 and z[e.role+2]!=1:return a
    u=fetch(k,z,e.role,e.riskfile,400-t)
    if u is None or u==a or w.pause>1 and prev==u and u!=4:return a
    for field in ('track25','room26','sense24','pantry27'):
        if hasattr(e,field):getattr(e,field).last=u
    for field in ('forecast26','crossing27'):
        if hasattr(e,field):getattr(e,field).w.last=u
    if hasattr(e,'m25'):e.m25.last=u;e.m25.option=-1
    if hasattr(e,'score25'):e.score25.pick=-1
    return w.sent(e,override(e,u),26)
def trial(e,o,old,etc):
    return play(e,o,old,etc[0],*map(int,etc[1:]))

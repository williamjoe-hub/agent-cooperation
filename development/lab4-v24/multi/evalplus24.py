"""Research-only comparison of stronger goal-conditioned inferences."""
import sys
from pathlib import Path
D=Path(__file__).resolve().parent;B=D.parent/'build'
sys.path.insert(0,str(B))
import likelihood24,sense24,passage24 as mod
from dynamics import encode
from functools import lru_cache
base=mod.decide
@lru_cache(1)
def model():return sense24.load(B/'sense24.npz')
@lru_cache(1)
def book():return mod.load(D/'novel.npz')
def guess():return likelihood24.Est(likelihood24.load(D/'school24.npz'))
mod.Est=guess
def decide(e,r,p):
    m=type(e).mode
    t=e.room_like24
    a,b,d=t.cum[3:];x=max(a,b,d);n=t.n
    if m==1:return base(e,r,p)
    if n<2 or r.stall>=6 or r.repeat>=6 or r.freeze>=24:return
    threshold=1.3 if m in (2,4,5) else 2.7
    if x-max(t.cum[:3])<threshold or x/n<-1.4:return
    if n>12 and (x/n<-1.15 and r.error()>.45 or p[-1]>.97 and r.error()>.39):return
    if n<=12 and x/n<-.9 and r.error()>.55:return
    if n>=20 and r.error()>.55:return
    if d>max(a,b)-(.9 if m==5 else .1):return 'direct'
    if m==4 and a>b and n>50:return None
    return 'pose'
mod.decide=decide
def choose(e,o,old):
    k=e.k;i=e.role;z=encode(k,o)
    if not hasattr(e,'sense24'):e.sense24=sense24.Style(model())
    e.sense24.update(k,z,i)
    u=mod.choose(e,o,old,book(),e.sense24.prob)
    t=e.room_like24
    e.tag24=[decide(e,e.room_r24,e.sense24.prob),[round(v/max(1,t.n),3)for v in t.cum],round(e.room_r24.error(),2),round(e.sense24.prob[-1],2)]
    return e.sense24.sent(u)

"""Compare direction-aware profiles and use sparse true-event guards."""
from pathlib import Path
import sys
from functools import lru_cache
D=Path(__file__).resolve().parent; B=D.parent/'build'
sys.path.insert(0,str(B))
import sense24,likelihood24,corridor24 as mod
from dynamics import encode
from detect20 import evidence
from belief20 import Belief
from testfinish import read
@lru_cache(2)
def sense():return sense24.load(B/'sense24.npz')
def profile(e,r,mode):
    t=e.roomlik;n=t.n
    if n<2:return
    a,b,d=t.cum[3:];x=max(a,b,d);gap=x-max(t.cum[:3])
    m=mode%10
    # Nuisance motion and stalling have low likelihood under the entire menu.
    if gap<(1.2 if m==1 else 2.4 if m in (2,5) else .1 if m==3 else 3.0):return
    if n>9 and (x/n<-1.18 or r.error()>.46 and x/n<-.65):return
    if n<10 and x/n<-1.45:return
    if e.sense24.prob[-1]>.87 and r.error()>.34 and r.n>17:return
    if n<5 and m==2:return
    if m in (4,5,6) and n<6:return
    if r.stall>6 or r.freeze>23:return
    if d>max(a,b):return 'direct3' if mode<10 else 'direct2'
    return 'blend' if m in (1,2,3,6) else 'pose'

def choose(e,o,old):
    k=e.k;i=e.role;z=encode(k,o)
    m=type(e).mode
    if not hasattr(e,'r24'):
        e.r24=Belief()
        e.roomlik=likelihood24.Est()
        e.sense24=sense24.Style(sense())
        e.previous24=None;e.trail24={}
    r=e.r24
    e.sense24.update(k,z,i)
    if r.n<100 or (r.n%4==1 and r.n<255) or m==4:
        e.roomlik.obs(k,r.old,z,i,r.last,o['step'])
    pr,coef=e.config22[1]['evidence']
    evidence(r,k,r.old,z,i,pr);r.update(k,z,i);r.infer(coef)
    if z[2:]!=e.previous24:e.previous24=z[2:];e.trail24.clear()
    n=e.trail24.get(z,0);e.trail24[z]=n+1
    name=profile(e,r,m)
    val=None;u=None
    if name and n<3:
        val=mod.key(k,z,i,name=='pose')
        if name!='pose' and val is not None and val<1<<57 and 0<o['remaining']<=90:
            u=mod.lookup(read(name+'.end'),val|(o['remaining']<<57))
        if u is None:u=mod.lookup(read(name+'.data'),val)
    if getattr(e,'trace24',False):
        e.tag24=[name,u,[round(g/max(e.roomlik.n,1),2)for g in e.roomlik.cum],round(r.error(),2),round(e.sense24.prob[-1],2)]
    if u is not None:
        e.response.reset_motion();e.exchange.clear()
    else:u=old(e,o)
    return e.sense24.sent(r.sent(u))

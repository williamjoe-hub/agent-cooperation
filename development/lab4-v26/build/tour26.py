"""Apply only for a supported partner, shelf side and kitchen."""
from rail25 import fetch
from track25 import override
def policy(e,w,z,ver):
    m=e.surface24;i=e.role;left=z[i]//4%e.k.w<e.k.w//2
    if m==3 and left:return ('xright','xleft')[i]
    if m==8 and left:return ('silo','silo1')[i]
    if m==0:return 'pepper'
    if m==1:return 'turnstile'
    if m==4:
        x=w.ll;gap=x[1]-max(x[0],x[2])
        if gap>.91:e.guest26=True
        elif gap<-.31:e.guest26=False
        d=getattr(e,'guest26',False)
        if ver%10==0 and abs(gap)<.38:return
        return 'rack'if d else 'bench'
def act(e,o,old,table,version):
    m=e.surface24
    x=old(e,o)
    if e.active or m not in (0,1,3,4,8):return x
    w=e.track25
    if not w.strong(6)or w.pause>5 or w.blocked>=4:return x
    z=w.old
    pick=policy(e,w,z,version)
    if not pick:return x
    u=fetch(e.k,z,e.role,table(pick,m),(400-w.step)if version<10 else 0)
    if u is None or w.pause>2 and w.last==u and u!=4:return x
    e.hits26=getattr(e,'hits26',0)+1
    if x==u:return x
    if hasattr(e,'sense24'):e.sense24.last=u
    if hasattr(e,'m25'):e.m25.last=u;e.m25.option=-1
    if hasattr(e,'score25'):e.score25.pick=-1
    return w.sent(e,override(e,u),8)
def trial(e,o,old,version,more):
    from pathlib import Path
    return act(e,o,old,lambda n,m:Path(__file__).parent/'rail'/n/('m'+str(m)+'.npz'),version)

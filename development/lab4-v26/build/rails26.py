"""Response from constrained dynamic programming, gated by observed action likelihood."""
from rail25 import fetch
from track25 import override
def act(e,o,old,table,version):
    m=e.surface24
    if m not in (3,4):return old(e,o)
    a=old(e,o)
    if e.active:return a
    w=e.track25;z=w.old;i=e.role;t=w.step
    if not w.strong(6)or w.pause>5 or w.blocked>=4:return a
    if m==3:
        if z[i]//4%e.k.w>=e.k.w//2:return a
        policy='left'+str(i)
    elif m==4:
        if version%10==0:policy='tunnel'
        elif version%10==1:policy='turn'
        else:
            ll=w.ll
            gap=ll[1]-max(ll[0],ll[2])
            if version%10==2:
                if gap>.85:e.supply26=True
                elif gap<-.52:e.supply26=False
                policy='tunnel'if getattr(e,'supply26',False)else 'turn'
            elif version%10==3:
                if gap<.58:return a
                policy='tunnel'
            elif version%10==4:
                if gap>-.58:return a
                policy='turn'
            else:return a
    q=fetch(e.k,z,i,table(policy,m),(400-t)if version<10 else 0)
    if q is None or w.pause>2 and w.last==q and q!=4:return a
    e.hits26=getattr(e,'hits26',0)+1
    if q==a:return a
    if hasattr(e,'sense24'):e.sense24.last=q
    if hasattr(e,'m25'):e.m25.last=q;e.m25.option=-1
    return w.sent(e,override(e,q),8)
def trial(e,o,old,version,more):
    from pathlib import Path
    return act(e,o,old,lambda n,m:Path(__file__).parent/'rail'/n/('m'+str(m)+'.npz'),version)

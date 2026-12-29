"""Check conservative eligibility thresholds for the role split."""
from reserve25 import History
import supply25
import rapid25,carriage25,aisle25
from dynamics import encode
from work13 import enact
MODE=0
def attempt(k,z,i,r,left):
    info=supply25.aisle(k)
    if info is None or info[-2]:return
    neighbors,steps,gate,inside,inner,depth,dist,alt,pots=info
    r.observe(k,z,i,inside,gate)
    r.r.a=r.a
    a=supply25.attempt(k,z,i,r.r,left)
    if a is None:return
    n=r.n
    misses=min(r.errors)
    if r.active and misses<.085*n:r.active=False
    if not r.active:
        minimum=(4,5,4,3,5,4)[MODE]
        threshold=(.15,.145,.18,.15,.155,.12)[MODE]
        start=(16,20,12,12,14,17)[MODE]
        if n<start or not r.r.taken or misses<max(minimum,threshold*n):return
        if MODE in (3,4) and r.r.filled==0:return
        r.active=True
    if n-r.r.last_job>47:return
    return a
def choose(e,obs,old):
    rapid25.enable(e);carriage25.enable(e)
    if not hasattr(e,'calm25'):e.calm25=History()
    r=e.calm25
    a=attempt(e.k,encode(e.k,obs),e.role,r,obs['remaining'])
    if a is None:r.a=aisle25.choose(e,obs,old)
    else:
        e.used24=getattr(e,'used24',0)+1
        r.a=enact(e,a)
    return r.a

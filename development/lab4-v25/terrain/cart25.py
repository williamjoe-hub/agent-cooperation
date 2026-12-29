"""Short walks from offers to the likely burner, plus a first offer while both cooks are free."""
from weather25 import Log
from dynamics import encode
from punnet25 import Clerk,worker
MODE=0
def choose_target(k,z,i,r,mode):
    s,q,u,v,ts,it=z[i],z[1-i],z[2+i],z[3-i],z[4],z[5]
    o,b,g=k.onions[0],k.plates[0],k.goals[0]
    d,L=k.dist,k.link
    raw=tuple((p,t)for p,t in zip(k.pots,ts)if t>20)
    hot=tuple((p,t)for p,t in zip(k.pots,ts)if t<=20)
    items=dict(it)
    slots=[c for c in k.bridge if c not in items]
    if not slots:return
    if u==3:
        if not raw or len([c for c,w in it if w==3 and c in k.bridge])>=2:return
    if u==5 and not hot:return
    first=not it and ts==(23,23) and not r.npot and v==1 and u==3
    def score(c):
        reach=d[c][s]
        other=d[c][q]
        if v==9:other=d[g][q]+L[g,c]
        if v==3 and raw:other=min(d[p][q]+L[p,c]+1.7*(t-21)for p,t in raw)
        if v==5 and hot:other=min(max(d[p][q],t+1)+L[p,g]+L[g,c]for p,t in hot)
        if u==5:
            next_job=min(L[c,p]+.45*L[p,g]+.25*max(0,t-max(reach,other)-L[c,p])for p,t in hot)
        else:next_job=min(L[c,p]+.16*L[p,g]+1.2*(t-21)for p,t in raw)
        if first:
            return (max(reach,other)+next_job+.21*L[c,o]+.41*max(0,next_job-5.5),next_job)
        base=max(reach,other)
        reset=L[c,b if u==3 and min(ts)==21 else o]
        if mode==1:return (1.8*next_job+.28*base+.54*reach+.25*reset,other)
        if mode==2:return (1.28*next_job+.64*base+.4*reach+.40*reset,other)
        if mode==3:return (2.7*next_job+.28*base+.32*reach+.27*reset,other)
        return (1.53*next_job+.68*base+.24*reach+.29*reset+.28*other,other)
    return min(slots,key=score)

def apply(k,z,i,r,h,mode):
    s,q,u,v,ts,it=z[i],z[1-i],z[2+i],z[3-i],z[4],z[5]
    first=not it and ts==(23,23) and not r.npot and v==1 and u==3
    if first:
        if not r.task:r.task=choose_target(k,z,i,r,mode)
        if r.task is not None:return k.first[r.task][s]
    if h<=27:return
    if not r.suspect or mode==0:return
    if mode==5:return worker(k,z,i,r,h,4)
    if mode==6:return worker(k,z,i,r,h,2)
    if u not in (3,5):return
    if mode==4 and not r.faults:return
    if not r.task or r.task in dict(it):r.task=choose_target(k,z,i,r,mode)
    if r.task is not None:return k.first[r.task][s]
def choose(e,o,old):
    k=e.k;i=e.role
    if not k.bridge:return old(e,o)
    z=encode(k,o)
    if z[i]not in k.feed:return old(e,o)
    if not hasattr(e,'cart25'):e.cart25=Clerk()
    r=e.cart25
    r.record(k,z,i)
    a=apply(k,z,i,r,o['remaining'],MODE)
    return r.send(e,o,old,a)


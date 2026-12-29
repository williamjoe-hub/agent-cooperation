"""Protect an achievable last order by forecasting both cooks to the deadline."""
from functools import lru_cache
from concert26 import Member,motion
from dynamics import encode,step
from lastcall24 import trips,divert
from weather25 import joint
from work13 import area
MODE=0

@lru_cache(16384)
def chase(k,z,i,h,passive,force):
    s,q,w,v=z[i],z[1-i],z[2+i],z[3-i]
    rank=[]
    goal=None
    if not passive:
        goal=min(((len(p),c,p)for c,p in trips(k,z,1-i).items()if len(p)<=h),default=None)
    block=q//4 if passive else -1
    for c,p in trips(k,z,i,block).items():
        d=len(p)
        if d>h:continue
        delay=0
        if goal and goal[1]==c and c>=0:
            if v==5 and goal[0]<=d+1:delay+=12
            if d>=goal[0] and v==1:delay+=4
        if force is not None and c==force:delay-=2
        rank.append((d+delay,d,c,p))
    if rank:
        _,n,c,seq=min(rank)
        return seq[0],c,n
    if goal and v in (5,9):return divert(k,z,i,goal[2]),None,goal[0]
    if w==9:return k.first[k.goals[0]][s],-1,99
    return 4,None,99

@lru_cache(8192)
def trial(k,z,i,h,style,position,first,target):
    bonus=0.
    quota=position
    j=1-i
    frozen=style[-2]
    for t in range(h):
        s,q,w,v=z[i],z[j],z[2+i],z[3-i]
        if min(z[4])>20 and w!=9 and v!=9 and not any(a==9 for _,a in z[5]):break
        quota+=style[-1]
        if frozen or quota<10:b=4
        else:
            quota-=10
            b=motion(k,q,v,w,z[4],z[5],style)[0]
            if b<4 and k.moves[q][b]//4==s//4:b=4
        if t==0:a=first
        else:
            a,target,n=chase(k,z,i,h-t,frozen,target)
            if n>h-t and v not in(5,9):break
            if a<4 and k.moves[s][a]//4==k.moves[q][b]//4:
                alt,_,d=chase(k,z,i,h-t,True,target)
                if d<=h-t and k.moves[s][alt]//4!=k.moves[q][b]//4:a=alt
                elif v==9 and w!=9:a=chase(k,z,i,h-t,False,None)[0]
        z,p=joint(k,z,i,a,b)
        if p:bonus+=p*(1.+.003*(h-t))
    return bonus

class Closing(Member):
    def __init__(self):
        super().__init__()
        self.go=False
        self.lock=None

def resolve(k,z,i,h,r,baseline,mode):
    if not r.go:
        if h>32 or min(r.fail)<max(4,r.t*.104):return
        if min(z[4])>20 and 9 not in z[2:4] and not any(a==9 for c,a in z[5]):return
    s,q,w,v=z[i],z[1-i],z[2+i],z[3-i]
    pause=r.still>=8 and r.peer_hand>=12
    best,c,n=chase(k,z,i,h,pause,r.lock)
    if not r.go and n>h:return
    margin=(2,6,0,3,5)[mode]
    if not r.go and n+margin<h and v!=9:return
    first=best if r.go else baseline
    options={first:r.lock,best:c}
    for site,path in trips(k,z,i).items():
        if path and len(path)<=h:options.setdefault(path[0],site)
    other=min(((len(path),site,path)for site,path in trips(k,z,1-i).items() if len(path)<=h),default=None)
    if other and v in (5,9):
        options.setdefault(divert(k,z,i,other[2]),None)
    if any(a<4 and k.moves[s][a]//4==q//4 for a in options):
        for site,path in trips(k,z,i,q//4).items():
            if path and len(path)<=h:options.setdefault(path[0],site)
        options.setdefault(4,None)
    if len(options)==1:return first if r.go else None
    profiles=r.beliefs(k,z,i,True)
    scores={}
    for a,tgt in options.items():
        scores[a]=sum(prob*trial(k,z,i,h,p,(2+3*n)%10,a,tgt)for n,(p,prob)in enumerate(profiles))
    win=max(scores,key=scores.get)
    if scores[win]<=scores[first]+(.04 if r.go else (.4,.34,.16,.22,.5)[mode]):
        if not r.go:return
        win=first
    r.go=True
    r.lock=options[win]
    return win

def choose(e,o,old):
    k=e.k;i=e.role
    if o['remaining']>75 or area(k)<0:return old(e,o)
    if not hasattr(e,'last26'):e.last26=Closing()
    r=e.last26;z=encode(k,o)
    r.see(k,z,i)
    base=None if r.go else old(e,o)
    a=resolve(k,z,i,o['remaining'],r,base,MODE)
    if a is None:
        r.last=base
        return base
    return r.send(e,o,old,a)


"""Claim a feasible last order when a long carry would miss the normal deadline check."""
from dynamics import encode
from work13 import area,enact
from weather25 import joint
from lastcall24 import trips,divert
MODE=0
class Watch:
    def __init__(self):
        self.prev=None
        self.go=False
        self.c=None
        self.still=0
        self.held=0
        self.last=4
        self.collisions=0
        self.jitter=0
    def see(self,k,z,i):
        x=self.prev
        self.prev=z
        if x is None:return
        q=z[1-i]
        self.still=self.still+1 if x[1-i]//4==q//4 else 0
        self.held=self.held+1 if x[3-i]==z[3-i]else 0
        self.collisions=self.collisions+1 if k.moves[x[i]][self.last]//4!=z[i]//4 else 0

def resolve(k,z,i,h,r,baseline,mode):
    j=1-i
    u,v=z[2+i],z[2+j]
    if h>43:return
    if min(z[4])>20 and u!=9 and not any(a==9 for _,a in z[5]):
        return 4 if r.go else None
    ours=trips(k,z,i)
    other=trips(k,z,j)
    q=z[j]
    peer=min(((len(p),c,p)for c,p in other.items()if len(p)<=h),default=None)
    alive=r.held<19 and r.still<7
    if not r.go and h>24 and v in (5,9)and alive and u!=9:return
    candidate=[]
    for c,p in ours.items():
        n=len(p)
        if n>h:continue
        if c!=-1 and peer and peer[1]==c and peer[0]+(2 if v!=5 else 0)<=n and alive and u not in (5,9):continue
        score=n-(4 if c==r.c else 0)
        if peer and peer[1]==c and c!=-1 and v==5:score+=9
        candidate.append((score,n,c,p))
    if not candidate:
        if not r.go:return
        if peer and v in (5,9):return divert(k,z,i,peer[2])
        if u==9:return k.first[k.goals[0]][z[i]]
        return 4
    _,n,c,path=min(candidate)
    margin=(1,3,5,0,2,4)[mode]
    if not r.go:
        if n+margin<h or baseline==path[0]:return
        if u!=9 and alive and peer and peer[1]==c and v in(1,5)and peer[0]<n+2:return
        if v==9 and alive and peer and peer[0]+1>=h and u!=9:return
        if k.moves[z[i]][path[0]]//4==q//4 and (r.still>=2 or v==1):return
        if mode in(0,1,2,3,4):
            expected=peer[2][0]if peer and v in(5,9)and alive else 4
            nxt,gain=joint(k,z,i,baseline,expected)
            if gain or nxt[2+i]==9 and u==5:return
            remain=trips(k,nxt,i).get(c)
            if remain and len(remain)+1<=n:return
        if mode in(3,4)and n<20:return
        r.go=True;r.c=c
    if k.moves[z[i]][path[0]]//4==q//4 and r.collisions>=1:
        bypass=trips(k,z,i,q//4).get(c)
        if bypass and len(bypass)<=h:return bypass[0]
    return path[0]
def choose(e,o,old):
    k=e.k;i=e.role
    if o['remaining']>50 or area(k)<0:return old(e,o)
    if not hasattr(e,'closing25'):e.closing25=Watch()
    r=e.closing25
    z=encode(k,o)
    r.see(k,z,i)
    baseline=None if r.go else old(e,o)
    u=resolve(k,z,i,o['remaining'],r,baseline,MODE)
    if r.go:e.new25=getattr(e,'new25',0)+1
    r.last=baseline if u is None else enact(e,u)
    return r.last


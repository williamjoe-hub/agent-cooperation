"""Find useful crossing counters and a path to an open passing space in connected kitchens."""
from functools import lru_cache
from atrium25 import degree
from roam26 import Roam
from option25 import paths,FAR
import numpy as np

@lru_cache(32)
def posts(k):
    """A closed counter can be served from both sides even when the aisle is blocked."""
    o,b,g=k.onions[0],k.plates[0],k.goals[0]
    L=k.link
    candidates=[]
    for c in sorted(k.counters):
        if degree(k,c)<2:continue
        legs=[]
        for s in (o,b):
            for p in k.pots:
                gain=L[s,p]-L[s,c]-L[c,p]
                legs.extend((gain,L[s,c],L[c,p]))
        best=min(2*abs(x-y)-7*v+min(12,x+y) for v,x,y in zip(legs[::3],legs[1::3],legs[2::3]))
        candidates.append((best,c,tuple(legs)))
    chosen=[]
    for n in range(4):
        opts=[]
        for u,c,d in candidates:
            if c in chosen:continue
            cost=u
            if n==0:cost-=4*max(d[0],d[3])
            elif n==1:cost-=4*max(d[6],d[9])
            if any(abs(c-a)in(1,k.w) for a in chosen):cost+=8
            opts.append((cost,c,d))
        if not opts:break
        chosen.append(min(opts)[1])
    data={c:legs for _,c,legs in candidates}
    return tuple((c,data[c])for c in chosen)

@lru_cache(4096)
def turnoff(k,x,y):
    # Find the nearest way out of the single-file portion. Reserve one more
    # cell past the junction so the other cook can actually use it.
    if abs(x%k.w-y%k.w)+abs(x//k.w-y//k.w)>3:return ()
    queue=[(x,(),y)]
    seen={x,y}
    best=(1000,())
    for a,trail,last in queue:
        if len(trail)>=7:continue
        step=a-last
        for u,d in enumerate((-k.w,k.w,1,-1)):
            c=a+d
            if c not in k.floor or c in seen:continue
            if degree(k,a)>=3:
                penalty=len(trail)*8+3*(step==d)+2*(degree(k,c)==1)-degree(k,c)
                best=min(best,(penalty,trail+(u,)))
            if len(trail)*8<best[0]:
                seen.add(c)
                queue.append((c,trail+(u,),a))
    return best[1]

class Transit(Roam):
    def __init__(self,k,z,i):
        super().__init__(k,z,i)
        self.visits=[[0]*4 for _ in range(2)]
        self.gifts=[[0]*4 for _ in range(2)]
        self.progress=[[0.]*5 for _ in range(2)]
        self.misses=[0,0]
        self.post=posts(k)
        self.way=()
    def note(self,z,a,t):
        x=self.prev;k=self.k
        for b in range(2):
            j=self.i^b;s=x[j];q=z[j];v=x[2+j];w=z[2+j]
            self.misses[b]=0 if w!=v else self.misses[b]+1
            if v!=w:
                c=s//4+(-k.w,k.w,1,-1)[s%4]
                for n,(p,_)in enumerate(self.post):
                    if c==p:(self.visits if v==1 else self.gifts)[b][n]+=1
            for n,c in enumerate((k.onions[0],k.plates[0],k.goals[0],*k.pots)):
                d=k.dist[c][s]-k.dist[c][q]
                self.progress[b][n]=0. if v!=w else .78*self.progress[b][n]+max(-1,min(1,d))
        super().note(z,a,t)
    def menu(self,z):
        super().menu(z)
        stock=dict(z[5])
        for n in range(4):
            p=self.post[n][0]if n<len(self.post)else -1
            self.target[n+6]=p;self.intent[n+6]=stock.get(p,0)
    def features(self,z,t):
        core,h=super().features(z,t)
        k=self.k;i=self.i;s=z[i];q=z[1-i];x=s//4;y=q//4
        f=[];d=paths(k,s);r=paths(k,q)
        for n in range(4):
            if n>=len(self.post):
                f.extend((0.,)*25);continue
            c,props=self.post[n]
            for gain,left,right in zip(props[::3],props[1::3],props[2::3]):
                f.extend((max(-8,min(8,gain))*.12,left*.067,right*.067))
            for b in range(2):
                u,v=self.visits[b][n],self.gifts[b][n]
                f.extend((u>0,v>0,min(3,u)*.32,min(3,v)*.32))
            f.extend((d[c].end//4!=r[c].end//4,d[c].d<=2,r[c].d<=2,
                      d[c].d<=r[c].d,paths(k,s,y).get(c,FAR).d>=90))
        for row in self.progress:
            for val in row:f.extend((.21*val,val>1.45,val<-.7))
        self.way=turnoff(k,x,y)
        if self.way:
            h[1]=(-.78 if self.blocked>0 else -2.32 if self.jam or self.bounce[0]>=3 else -4.65)-len(self.way)*.11
        f.extend((bool(self.way),len(self.way)*.14,self.jam>0,self.bounce[0]>=5,self.bounce[1]>=5,
                  min(42,self.misses[0])*.023,min(42,self.misses[1])*.023))
        for u in range(4):
            p=k.moves[s][u]//4
            f.extend((bool(self.way)and u==self.way[0],p!=y and p!=x and degree(k,p)>=3,
                      p==k.moves[q][q%4]//4,p!=x and p==self.oldpos[0]))
        f.extend((0.,)*(160-len(f)))
        return np.concatenate((core,np.asarray(f,'f'))),h
    def move(self,z,t):
        if self.pick!=1:return super().move(z,t)
        j=t-self.tick
        return self.way[j] if 0<=j<len(self.way)else -1

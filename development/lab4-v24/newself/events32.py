"""Per-pot storage when ingredients arrive during the previous simmer."""
from events30 import Shift as Base
from events28 import Plan as OldPlan,seeds
from events26 import build,market,rate
from events25 import solve
from events31 import room
from time import perf_counter


def staging(k,arms,keep=1,items=(3,5,9),slack=4):
    shelves=set(c for c,h,f,g in arms)
    remain=room(k,arms)
    stash=[]
    for h in items:
        source=(k.goals[0] if h==9 else k.onions[0] if h==3 else k.plates[0])
        for p in k.pots:
            rank=[]
            for c in k.counters:
                n=sum(d==1 for d in k.dist[c].values())
                if c not in shelves and n>remain:continue
                for pose,d in k.dist[c].items():
                    if d!=1:continue
                    travel=k.dist[p][pose]
                    deposit=k.dist[source][pose]
                    cost=deposit+travel-k.link[source,p]
                    if travel>6 or deposit<2 or cost>slack:continue
                    q=(0.6*travel+.60*cost+.12*abs(travel-deposit)+.2*(c not in shelves))
                    rank.append((q,c,h,pose))
            for _,c,h,face in sorted(rank)[:keep]:
                if (c,h,face,face) in stash:continue
                n=sum(d==1 for d in k.dist[c].values())
                if c not in shelves:
                    if n>remain:continue
                    remain-=n;shelves.add(c)
                stash.append((c,h,face,face))
    return tuple(stash)


class Store(Base):
    def __init__(self,k,arms,stash,lag=1,allow=0,gap=4):
        super().__init__(k,arms+stash,lag,3,gap)
        self.local={h:tuple((self.ix[f],0,1,0,(self.ix[g]+1)*10+h+10000) for c,item,f,g in stash if h==item)for h in (3,5,9)}
        self.stash={h:tuple((self.ix[f],0,1,0,(self.ix[g]+1)*10+h)for c,item,f,g in arms if h==item)for h in (3,5,9)}
        self.allow=allow

    def _jobs(self,a,b,v,w,s):
        if not s:
            out=super()._jobs(a,b,v,w,s)
            if a not in (3,5,9) or not self.local[a]:return out
            if a==3:
                if min(v,w)>20:return out
                if self.allow==0 and max(v,w)>20 and (max(v,w)!=21 or b%10!=3):return out
                if self.allow==1 and max(v,w)>21:return out
                if min(v,w)<3 and max(v,w)<5:return out
            elif a==5:
                if min(v,w)>20 or min(v,w)<3:return out
                if self.allow==0 and max(v,w)>20:return out
            else:
                if self.allow==0 and min(v,w)>20:return out
            return out+list(self.local[a])
        if abs(s)<10000:return super()._jobs(a,b,v,w,s)
        held=abs(s)%10
        pick=(abs(s)-10000)//10-1
        out=[(p,d,u,i,s) for p,d,u,i,x in super()._jobs(a,b,v,w,0) if not x]
        if a==1:
            if held==3:
                if max(v,w)>20 or b%10==5:out.append((pick,0,13,0,0))
                if max(v,w)<=21 and b%10 in (3,5):out=[e for e in out if e[2]!=3]
            elif held==5:
                if min(v,w)<=20:out.append((pick,0,15,0,0))
                if max(v,w)>20 or b%10==5:out=[e for e in out if e[2]!=5]
            else:
                out.append((pick,0,19,0,0))
        return out


class Plan(OldPlan):
    def __init__(self,k,cap=95000,lag=2,sh=2,scale=1.12,mode=0,gap=4,allow=0,keep=1,items=(3,5,9),slack=4):
        t0=perf_counter()
        self.k=k
        self.arms=market(k,sh)
        self.stash=staging(k,self.arms,keep,items,slack)
        self.net=c=Store(k,self.arms,self.stash,lag,allow,gap)
        self.geometry=perf_counter()-t0
        self.beta=rate(k)*scale
        t1=perf_counter()
        roots=[(x,(-mask)<<c.n,a,b,v,w,h) for x,mask,a,b,v,w,h in seeds(c,mode)]
        self.states,self.index,self.edges,ptr=build(c,roots,cap,eta=self.beta)
        self.build=perf_counter()-t1
        t2=perf_counter()
        self.eta,self.policy=solve(self.states,self.edges,ptr)
        self.policy_time=perf_counter()-t2


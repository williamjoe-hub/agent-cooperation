"""Joint route search with scheduled interaction faces and staged handovers."""
from functools import lru_cache
from operator import itemgetter
from team import _segment, _choices, _deadline, _progress
from swarmteam import _potential,utility
from dynamics import step
from coord import distance,connect,reverse
from collections import deque

class Facets:
    def __init__(self,k):
        self.k=k
        self.w=k.w
        self.moves=k.moves
        self.floor=k.floor
        self.bridge=k.bridge
        self.first={}
        self.dist={}
        self.poses={}
        self.to={}
        self.next={}
        self.item={}
        self.min={}
        self.chain={}
        cells=k.onions+k.plates+k.goals+k.pots+tuple(c for c in k.counters if sum(d==1 for d in k.dist[c].values())>=2)
        for c in cells:
            self.poses[c]=tuple(p for p,t in k.dist[c].items() if t==1)
            for p in self.poses[c]:
                self.item[p]=c
                dist=self.dist[p]={p:1}
                first=self.first[p]={p:5}
                q=[p]
                rev=reverse(k)
                for at in q:
                    for start in rev[at]:
                        if start not in dist:
                            first[start]=at%4
                            dist[start]=dist[at]+1
                            q.append(start)
        self.onion=self.poses[k.onions[0]]
        self.bowl=self.poses[k.plates[0]]
        self.goal=self.poses[k.goals[0]]
        self.pots=[self.poses[c] for c in k.pots]
        self.cross=[(c,p,t) for c in k.counters for p in self.poses.get(c,()) for t in self.poses.get(c,()) if p!=t]
        for i,src in [(3,self.onion),(5,self.bowl),(9,sum(self.pots,()))]:
            for c,targets in zip(k.pots,self.pots):
                if i==9: targets=self.goal
                refs={}
                for wall,p,t in self.cross:
                    for start in src:
                        for goal in targets:
                            d=self.dist[goal][start]
                            e=self.dist[p][start]
                            f=self.dist[goal][t]
                            gain=d-e-f
                            if gain>=-2 and e<d:
                                score=(gain-.18*abs(e-f),-abs(e-f),-e,t)
                                if score>refs.get(p,(-100,)):refs[p]=score
                self.chain[i,c]=sorted(refs,key=refs.get,reverse=True)[:2]
    @lru_cache(8096)
    def tasks(self,pos,own,peer,pots,items):
        left,right=pots
        offered=[]
        k=self.k
        opened=[j for j,n in enumerate(pots) if n>20]
        cooking=[j for j,n in enumerate(pots) if n<=20]
        def add(targets,t=0):
            if not targets:return
            if len(targets)>1:
                shortest=min(self.dist[p][pos] for p in targets)
                targets=tuple(p for p in targets if self.dist[p][pos]<=shortest+2)
            offered.extend((p,t) for p in targets)
        if own==1:
            if opened or (peer==5 or peer==9 or min(pots)<=3):add(self.onion)
            if len(cooking)>(peer==5) or (21 in pots and peer!=5):add(self.bowl)
            if items:
                c,v=items[0]
                if v==3 and opened or v==5 and (cooking or 21 in pots) or v==9:add(self.poses[c])
        else:
            targets=[]
            if own==9:
                add(self.goal)
                targets=[0]
            if own==3:
                targets=opened
                for j in opened:add(self.pots[j])
                if not opened and peer in (5,1):
                    for j in cooking:add(self.pots[j],30)
            if own==5:
                targets=cooking
                for j in cooking:add(self.pots[j],pots[j])
                if not cooking:
                    for j in opened:
                        if pots[j]==21:add(self.pots[j],30)
            if not items:
                for j in targets:
                    for p in self.chain[own,k.pots[j]]:
                        if (p,0) not in offered and self.dist[p][pos] <=min(self.dist[t][pos] for t in (self.goal if own==9 else self.pots[j]))+1:
                            offered.append((p,0))
        return offered
    def expand(self,z):
        k=self.k
        s,t,a,b,pots,items=z
        A=self.tasks(s,a,b,pots,items)
        B=self.tasks(t,b,a,pots,items)
        if not items and b==1 and a!=1:
            B=B+[(q,self.dist[p][s]-1) for p,_ in A if self.item[p] in k.counters for q in self.poses[self.item[p]] if q!=p]
        if not items and a==1 and b!=1:
            A=A+[(q,30) for p,_ in B if self.item[p] in k.counters for q in self.poses[self.item[p]] if q!=p]
        if not A:A=[(None,0)]
        if not B:B=[(None,0)]
        kids=[]
        for x,d in A:
            for y,e in B:
                if x is None and y is None or d==e==30:continue
                left=self.item.get(x)
                right=self.item.get(y)
                if (left in k.counters and right in k.counters and (left!=right or bool(items) or a!=1 and b!=1)):continue
                if left==right and left in k.plates and max(pots)>20:continue
                seg=_segment(self,s,t,x,y,d,e)
                if not seg:continue
                path,u,v=seg
                m=len(path)
                timers=tuple(max(0,r-m+1) if r<=20 else r for r in pots)
                nxt,inc=step(k,(u,v,a,b,timers,items),*(5 if h==5 else 4 for h in path[-1]))
                if nxt[2:4]==(a,b):continue
                kids.append((nxt,inc,path))
        return kids
    def plan(self,state,opt,mode,width,coef):
        k=self.k
        beam=[(state,0,0,None)]
        best=(0,0,None)
        seen={}
        for _ in range(215):
            pool={}
            for z,t,n,prev in beam:
                if z not in self.next:
                    kids=[]
                    for w,r,path in self.expand(z):
                        kids.append((w,r,path,_potential(k,w,opt,mode)))
                    self.next[z]=kids
                for w,r,path,v in self.next[z]:
                    end=t+len(path)
                    if end>400:continue
                    d=n+r
                    if d*450-end<=seen.get(w,-1000):continue
                    seen[w]=d*450-end
                    metric=(9*d+v)*coef-end
                    if end>364:metric+=coef*_deadline(k,w,400-end)
                    if r and (d,-end)>best[:2]:best=(d,-end,(prev,path))
                    if w not in pool or pool[w][0]<metric:pool[w]=(metric,(w,end,d,(prev,path)))
            if not pool:break
            beam=[v[1] for v in sorted(pool.values(),key=itemgetter(0),reverse=True)[:width]]
        parts=[]
        v=best[2]
        while v:
            v,path=v
            parts.append(path)
        return tuple(a for p in reversed(parts) for a in p)

def record(k,start,path):
    z=start
    ds=[]
    for t,(a,b) in enumerate(path):
        z,r=step(k,z,a,b)
        if r:ds.extend([t+1]*r)
    if ds:
        targets=tuple(s if next((a[i] for a in path if a[i]!=4),4)==5 else -(s//4) for i,s in enumerate(start[:2]))
        return (targets,tuple(ds),path)

@lru_cache(3)
def library(k,opt):
    fac=Facets(k)
    source=fac.onion[0]
    second=next(p for p in k.dist[k.onions[0]] if p//4!=source//4)
    eta=min(43,max(20,min(k.pot_cost.values())*3.9+4))/9
    rows=[]
    for w,m,c in [(60,0,.85)]:
        start=(source,second,1,1,(23,23),())
        path=fac.plan(start,opt,m,w,c*eta)
        for z,p in [(start,path),((second,source)+start[2:],tuple((b,a) for a,b in path))]:
            row=record(k,z,p)
            if row:rows.append(row)
    return rows

def solve(k,state,horizon,opt):
    if k.bridge:return ()
    rows=library(k,opt)
    return (connect(k,state,rows) or ())[:400]


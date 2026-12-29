"""Priority expansion of productive joint schedules, using optional stock positions."""
from functools import lru_cache
from heapq import heappush,heappop
from operator import itemgetter
from itertools import chain
import numpy as np
from dynamics import encode,step
from team import _segment,_route,_follow
from transfer8 import walls,realized,eligible
from joint11 import canon
from work13 import area
from pair22 import retime

class Model:
    def __init__(self,k,variant=0):
        self.k=k
        self.variant=variant
        self.o=k.onions[0];self.b=k.plates[0];self.g=k.goals[0]
        self.p0,self.p1=k.pots
        self.C=canon(k,-1)
        self.sites=walls(k)
        self.build()
    def build(self):
        k=self.k;O,B,G=self.o,self.b,self.g;ps=k.pots
        L=k.link
        # Work per interaction phase, including a return to the next station.
        def best(p,q):
            return min([L[p,q]]+[L[p,c]+L[c,q]for c in self.sites])
        self.dist=best
        work={}
        for p in k.pots:
            o=best(O,p)
            b=best(B,p)
            g=best(p,G)
            d=min(6*o+b+g+min(L[G,B],L[G,O]+b-o), 5*o+2*b+g+L[G,O])
            work[p]=d
        near=min(work.values());far=max(work.values())
        self.eta=max(17,min(73,min((near+far)/4,near*.62)+.8))
        self.stores={}
        for h,src,dst in ((3,(O,),ps),(5,(B,),ps),(9,ps,(G,))):
            def rate(c):
                return min((L[s,c]+L[c,t]+.15*abs(L[s,c]-L[c,t]) - L[s,t] + .22*L[s,t]for s in src for t in dst))
            self.stores[h]=sorted(self.sites,key=rate)[:3]
        self.stash={}
        for s in k.moves:
            for h in (3,5,9):
                x=self.stores[h]
                dst=ps if h!=9 else (G,)
                ranked=[]
                for c in x:
                    d=k.dist[c][s]
                    save=max(k.dist[p][s]-L[c,p] for p in dst)
                    if save+3<d:continue
                    ranked.append((d-save+.22*d,c))
                self.stash[s,h]=tuple(c for _,c in sorted(ranked)[:2])
        self.field={}
        for s in k.moves:
            def press(p):
                return min([k.dist[p][s]]+[k.dist[c][s]+L[c,p] for c in self.sites])
            # cost to start next work or deliver currently held
            self.field[s,1]=-min(k.dist[O][s],k.dist[B][s])*.32
            self.field[s,3]=self.eta*.125-min(press(p)+.1*(work[p]-near) for p in ps)*.38
            self.field[s,5]=self.eta*.126-min(press(p) for p in ps)*.40
            self.field[s,9]=self.eta*.935-press(G)*.47
        self.timer={}
        for j,p in enumerate(k.pots):
            for q in range(24):
                v=3. if q<=20 else 23-q
                self.timer[j,q]=v*(self.eta*.217+.016*(work[p]-near))-(min(q,21)if q<=20 else 0)*.19
    def rank(self,z):
        s,t,a,b,ts,it=z
        p,q=ts
        m=self.timer[0,p]+self.timer[1,q]+self.field[s,a]+self.field[t,b]
        for _,h in it:
            m+=self.eta*(.108 if h!=9 else .905)
        return m
    def roots(self):
        k=self.k;O,B,G=self.o,self.b,self.g;ps=k.pots
        seeds=[]
        faces=lambda p: [s for s,x in k.dist[p].items()if x==1]
        for u in faces(O):
            for d,q in enumerate(k.moves[u][:4]):
                if q//4==u//4:continue
                q=4*(q//4)+(d^1)
                seeds.extend(((u,q,3,1,(23,23),()),(q,u,1,3,(23,23),())))
        for j,p in enumerate(ps):
            for u in faces(p):
                for w in (O,B,G,ps[1-j]):
                    for v in faces(w):
                        if v//4==u//4:continue
                        h=3 if w==O else 5 if w==B else 1
                        for tau in (19,22):
                            ts=(tau,23) if j==0 else (23,tau)
                            seeds.extend(((u,v,1,h,ts,()),(v,u,h,1,ts,())))
        return seeds
    def choices(self,z):
        k=self.k;O,B,G=self.o,self.b,self.g;ps=k.pots
        s,t,a,b,ts,it=z
        need=sum(max(p-20,0) for p in ts);on=(a==3)+(b==3)
        hot=(ts[0]<=20)+(ts[1]<=20);pl=(a==5)+(b==5)
        blocked=set()
        for c,h in it:
            if h==3:on+=1
            if h==5:pl+=1
            blocked.add(c)
        supply=[(p,0)for p,h in zip(ps,ts)if h>20]
        ready=[(p,h)for p,h in zip(ps,ts)if h<=20]
        def dest(x,h,y,g,second):
            if h==1:
                o=[]
                if need>on or (hot and (pl or not on)) or need and on<2:o.append((O,0))
                if hot>pl or (not pl and (21 in ts or 22 in ts and g==3)):o.append((B,0))
                for c,d in it:
                    if d==3 and (supply or pl)or d==5 and hot or d==9:o.append((c,0))
                if g!=1 and len(it)<1:
                    for c in self.stash[y,g]:o.append((c,31))
                return o
            if h==3:
                o=list(supply)
                if g==5 or not supply:
                    for p,r in ready:
                        o.append((p,30))
            elif h==5:
                o=list(ready)
                for p,t0 in zip(ps,ts):
                    if t0==21 or not ready and t0>20:o.append((p,30))
            else:o=[(G,0)]
            if not it:
                o.extend((c,0)for c in self.stash[x,h])
            return o
        optsA=dest(s,a,t,b,False) or [(None,0)]
        optsB=dest(t,b,s,a,True) or [(None,0)]
        seen=set()
        for x,tx in optsA:
            for y,ty in optsB:
                if tx>=30 and ty>=30:continue
                if tx==31 and x!=y or ty==31 and y!=x:continue
                if x==y:
                    if x is None or x in blocked or x==B and hot<2:continue
                    if x in ps and a==b and (a==5 or ts[ps.index(x)]==21):continue
                    if x in k.counters:
                        if a>1 and b>1:continue
                        if a==1:tx=31
                        if b==1:ty=k.dist[x][s]-1
                    if x in ps and a==5 and b==3:ty=max(k.dist[x][s]-1,tx)
                seg=_segment(k,s,t,x,y,tx,ty)
                if not seg:continue
                moves,u,v=seg
                m=len(moves)
                l,r=moves[-1]
                p,q=ts
                rest=((max(0,p-m+1)if p<=20 else p),(max(0,q-m+1)if q<=20 else q))
                nxt,d=step(k,(u,v,a,b,rest,it),5 if l==5 else 4,5 if r==5 else 4)
                if nxt[2:4]==(a,b) or nxt in seen:continue
                seen.add(nxt)
                yield nxt,d,moves
    def sig(self,z):
        return (self.C[z[0]],self.C[z[1]])+z[2:]
    def graph(self,cap,bias=1.0,starts=None):
        if starts is None:starts=self.roots()
        front=[];idx={};best={};adj=[]
        for z in starts:
            u=self.sig(z)
            if u in best:continue
            best[u]=0
            heappush(front,(-120,0,0,u))
        while front and len(idx)<cap:
            _,clock,n,z=heappop(front)
            if z in idx:continue
            idx[z]=len(idx)
            links=[]
            used=set()
            for v,d,path in self.choices(z):
                target=self.sig(v)
                if target in used:continue
                used.add(target)
                links.append((target,d,path))
                if target in idx:continue
                t1=clock+len(path);n1=n+d
                cost=t1-n1*self.eta*bias
                if best.get(target,1.e6)<=cost:continue
                best[target]=cost
                heappush(front,(cost-self.rank(v)*bias,t1,n1,target))
            adj.append(links)
        return idx,adj
    def solve(self,idx,adj):
        runs=[];edges=[];ptr=[];m=len(idx)
        for i,links in enumerate(adj):
            ptr.append(len(edges))
            for u,n,p in links:
                j=idx.get(u)
                if j is None:
                    if not n:continue
                    j=m
                edges.append((j,n,p))
                runs.append((i,j,n,len(p)))
            if len(edges)==ptr[-1]:
                edges.append((i,0,()))
                runs.append((i,i,0,2000))
        if not runs:return [],[],[]
        a,b,r,c=np.asarray(runs,dtype=np.int32).T
        ptr=np.asarray(ptr)
        ids=np.arange(len(runs),dtype=np.int32)
        served=r>0
        dest=b[served];double=r[served]==2
        T=[np.zeros(m+1,np.int32)];P=[None]
        for count in range(1,32):
            eta=np.full(m+1,10000,np.int32)
            terminal=T[-1][dest]
            if count>1:terminal[double]=T[-2][dest[double]]
            for _ in range(25):
                values=eta[b]
                values[served]=terminal
                values+=c
                bound=np.minimum.reduceat(values,ptr)
                if not np.any(bound<eta[:m]):break
                np.minimum(bound,eta[:m],out=eta[:m])
            if eta.min()>400:break
            T.append(eta)
            P.append(np.minimum.reduceat(np.where(eta[a]==values,ids,len(edges)),ptr))
        return edges,np.array(T),P

def connect(model,table,z,path,h,opt,cap=200):
    k=model.k
    baseline=realized(k,z,path,h,opt)
    idx,edges,T,P=table
    if not idx:return path
    # Start at any compatible interaction state. Respect the remaining time in exact ticks.
    count=0;front=[];seen={};cands=[]
    def reach(u,t,n,stamp):
        sig=model.sig(u)
        if seen.get((sig,n),999)<=t:return
        seen[sig,n]=t
        if t<h-25:front.append((u,t,n,stamp))
        q=idx.get(sig)
        if q is None:return
        x=int(np.searchsorted(T[:,q],h-t,side='right')-1)
        if x>0 and x+n>baseline:cands.append((-x-n,t+int(T[x,q]),t,q,x,stamp))
    u=z
    for t,(a,b)in enumerate(path):
        if t==0 or 5 in path[t-1]:
            reach(u,t,count,path[:t])
        u,d=step(k,u,a,b);count+=d
    for j,(u,t,n,stamp)in enumerate(front):
        if j>=cap:break
        for v,d,p in model.choices(u):
            reach(v,t+len(p),n+d,stamp+p)
    for _,__,t,q,x,stamp in sorted(cands)[:6]:
        p=list(stamp)
        while x>0 and q<len(idx) and len(p)<h:
            i=P[x][q]
            if i>=len(edges):break
            q,d,m=edges[i]
            if not m:break
            p.extend(m);x-=d
        if x<=0 and len(p)<=h and realized(k,z,p,h,opt)>baseline:return tuple(p)
    return path


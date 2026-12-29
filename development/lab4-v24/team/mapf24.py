"""Exact joint route reachability. Two cooks move at the same time.
Quotient headings only when no active fixture can be interacted with.
"""
from functools import lru_cache
from collections import deque,defaultdict
from itertools import product
from time24 import *
class Routing:
    def __init__(self,k,extra=(),compressed=True):
        self.k=k
        self.targets=ts=k.onions+k.plates+k.goals+k.pots+tuple(extra)
        C={}
        at={}
        for p in k.floor:
            missing=None
            for d,j in enumerate((-k.w,k.w,1,-1)):
                i=4*p+d
                if p+j in ts:
                    C[i]=i
                    at[i]=p+j
                else:
                    if missing is None:missing=i
                    C[i]=missing
        self.C=C
        self.at=at
        self.poses=L=sorted(set(C.values()))
        self.faces={t:[q for q,u in at.items() if u==t]for t in ts}
        self.loc=loc=[(s,t)for s in L for t in L if s//4!=t//4]
        self.id=ids={u:i for i,u in enumerate(loc)}
        self.cache={}
        self.trim={}
        self.graph=[]
        self.pairs={}
        self.index={}
        for i,(s,t) in enumerate(loc):
            candidates={}
            for a,x in enumerate(k.moves[s][:5]):
                for b,y in enumerate(k.moves[t][:5]):
                    u,v=C[x],C[y]
                    if x//4==y//4 or (x//4==t//4 and y//4==s//4):
                        u=C[4*(s//4)+x%4]
                        v=C[4*(t//4)+y%4]
                    j=ids[u,v]
                    if j!=i and j not in candidates:candidates[j]=(a,b)
            self.graph.append(list(candidates.items()))
        self.one=[[]for _ in loc]
        for i,(s,t)in enumerate(loc):
            if s in at:
                used=set()
                for a,u in enumerate(k.moves[t][:5]):
                    if u//4==s//4:u=4*(t//4)+u%4
                    j=ids[s,C[u]]
                    if j not in used:self.one[i].append((j,(5,a),0,s,C[u]));used.add(j)
            if t in at:
                used=set()
                for a,u in enumerate(k.moves[s][:5]):
                    if u//4==t//4:u=4*(s//4)+u%4
                    j=ids[C[u],t]
                    if j not in used:self.one[i].append((j,(a,5),1,t,C[u]));used.add(j)
    def data(self,s,t):
        key=s,t
        if key in self.cache:return self.cache[key]
        i=self.id[s,t]
        # first arrival suffices because waits can be inserted before interaction
        distances=[10000]*len(self.loc)
        paths=[None]*len(distances)
        paths[i]=()
        distances[i]=0
        q=[i]
        groups=defaultdict(dict)
        pairs=defaultdict(list)
        for j in q:
            P=paths[j];d=distances[j]+1
            if self.one[j]:
                a,b=self.loc[j]
                if a in self.at and b in self.at:
                    pairs[self.at[a],self.at[b]].append((a,b,P+((5,5),)))
                for x,m,r,p,f in self.one[j]:
                    g=groups[r,p]
                    if f not in g:g[f]=(d,P+(m,))
            for w,m in self.graph[j]:
                if paths[w] is None:
                    paths[w]=P+(m,)
                    distances[w]=d
                    q.append(w)
        self.cache[key]=(groups,pairs)
        return self.cache[key]
    def single(self,s,t,r,station,goal,extra=False):
        tag=s,t,r,station,goal,extra
        hit=self.trim.get(tag)
        if hit is not None:return hit
        groups,_=self.data(s,t)
        out=[]
        for p in self.faces[station]:
            g=groups.get((r,p))
            if not g:continue
            lowest=999;last=999;prev=999
            dist=self.k.dist[goal]
            def add(f,moves):
                out.append((p,f,moves)if r==0 else (f,p,moves))
            # At the first interaction, retain all shortest approaches by the
            # peer. Also keep paths that save an additional turn after a wait.
            rows=list(g.items())
            first=rows[0][1][0]
            allowed=first+(3 if extra else 1)
            for f,(d,P) in rows:
                if not extra and d>allowed:break
                u=d+dist[f]
                if u<lowest:
                    if d==last:
                        del out[batch:]
                    else:batch=len(out)
                    lowest=u;last=d;prev=dist[f]
                    add(f,P)
                elif u==lowest and d==last:
                    add(f,P)
                elif extra and d>last and dist[f]<prev and u<=lowest+1:
                    prev=dist[f];add(f,P)
        self.trim[tag]=out
        return out
class Dancer(Clock):
    def __init__(self,k,variant=0):
        super().__init__(k,variant)
        self.route=Routing(k)
        self.C=self.route.C
    def choices(self,z):
        k=self.k;O,B,G=self.o,self.b,self.g;ps=k.pots
        s,t,a,b,ts,it=self.sig(z)
        if it:return
        need=sum(max(p-20,0)for p in ts);on=(a==3)+(b==3)
        hot=(ts[0]==0)+(ts[1]==0);pl=(a==5)+(b==5)
        def pick(h,g):
            if h==1:
                if (hot>pl or (21 in ts or 22 in ts and g==3)and not pl):
                    if need<=on and pl==0:return (B,)
                    return (O,B)
                if need>on or hot and pl:return (O,)
                return ()
            if h==9:return (G,)
            if h==3:return tuple(p for p,u in zip(ps,ts)if u>20)
            return tuple(p for p,u in zip(ps,ts)if not u)
        left=pick(a,b);right=pick(b,a)
        def nextstation(h,g):
            if h==1:return (O,B) if hot or 21 in ts else (O,)
            if h==9:return (G,)
            if h==3:return ps
            return tuple(p for p,u in zip(ps,ts)if not u or u==21) or ps
        goalsA,goalsB=nextstation(a,b),nextstation(b,a)
        groups,pairs=self.route.data(s,t)
        moves=[]
        for x in left:
            for y in goalsB:
                moves.extend(self.route.single(s,t,0,x,y,a==5 and self.variant>0))
        for y in right:
            for x in goalsA:
                moves.extend(self.route.single(s,t,1,y,x,b==5 and self.variant>0))
        for x in left:
            for y in right:
                if x==y and (x==B and hot<2 or x in ps and a==b and (a==5 or ts[ps.index(x)]==21)):continue
                for row in pairs.get((x,y),()):
                    moves.append(row)
            if a==5 and b==3:moves.extend(pairs.get((x,x),()))
        for u,v,p in moves:
            m,n=p[-1]
            w,r=step(k,(u,v,a,b,ts,it),5 if m==5 else 4,5 if n==5 else 4)
            if w[2:4]!=(a,b):yield w,r,p

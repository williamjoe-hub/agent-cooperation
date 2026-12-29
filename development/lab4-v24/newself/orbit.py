"""Reachability on a single unobstructed circuit, with variable passage direction."""
from functools import lru_cache
from compose19 import key, canon
from dynamics import step
from witness import flatten

class Circuit:
    def __init__(self,k,include=True):
        self.k=k
        self.C=canon(k,-1)
        self.sides={c:tuple(s for s,d in k.dist[c].items()if d==1)for c in k.dist}
        self.xfers=[(p,q)for c in k.counters if len(self.sides[c])>1 for p in self.sides[c]for q in self.sides[c]if p!=q]if include else []
        self.delta=(-k.w,k.w,1,-1)
        loop=[min(k.floor)]
        while len(loop)<len(k.floor):
            x=loop[-1]
            loop.append(next(x+d for d in self.delta if x+d in k.floor and x+d not in loop))
        self.cell=loop
        self.coord={x:i for i,x in enumerate(loop)}
        self.n=n=len(loop)
        self.out=[self.delta.index(loop[(i+1)%n]-loop[i])for i in range(n)]
        self.back=[self.delta.index(loop[(i-1)%n]-loop[i])for i in range(n)]
        self.project=lru_cache(20000)(self._project)
        self.turns=lru_cache(2048)(self._turns)

    def _turns(self,s,x):
        out=[];n=self.n
        i=self.coord[s//4]
        j=self.coord[x//4]
        for direction in [1,-1]:
            steps=((j-i)*direction)%n
            seq=[]
            if not steps and direction==-1:continue
            u=i;start=s
            for _ in range(steps):
                a=self.out[u%n] if direction>0 else self.back[u%n]
                u+=direction
                seq.append((u,a))
                start=self.k.moves[start][a]
            if start!=x:seq.append((u,x%4))
            seq.append((u,5))
            out.append((steps,tuple(seq)))
        return tuple(sorted(out,key=lambda p:p[0]))

    def _project(self,s,t,x,y):
        # Lift the stationary partner onto the same interval as the leading cook.
        # Preserve its cyclic order and chase the intended station from either side.
        i=self.coord[s//4]
        n=self.n
        j=i+(self.coord[t//4]-i)%n
        goal=self.coord[y//4]
        out=[]
        for _,seq in self.turns(s,x):
            c=seq[-1][0]
            targets=(c+(goal-c)%n,) if (goal-c)%n else (c+1,c+n-1)
            for target in targets:
                v=j;u=t;path=[]
                for tick,(p,a) in enumerate(seq):
                    dest=min(max(target,p+1),p+n-1)
                    if dest>v:b=self.out[v%n];v+=1
                    elif dest<v:b=self.back[v%n];v-=1
                    elif v%n==goal and u!=y:b=y%4
                    else:b=4
                    u=self.k.moves[u][b]
                    path.append((a,b))
                if len(seq)>n//2+4 and abs(target-j)<n//2-2:continue
                match=path[-1][1]==4 and u==y
                row=(u,tuple(path),match)
                if row not in out:out.append(row)
        return tuple(out)
    def choices(self,a,b,v):
        k=self.k
        if a==1:
            sites=[]
            if max(v)>20 or b==5 or (b==1 and min(v)==0):sites.extend(k.onions)
            if min(v)==0 and (b!=5 or max(v)==0) or min(v)==21 and b==3:sites.extend(k.plates)
        elif a==3:sites=[p for p,w in zip(k.pots,v)if w>20 or b==5]
        elif a==5:sites=[p for p,w in zip(k.pots,v)if w==0 or b==3 and w==21]
        else:sites=k.goals
        return tuple(x for c in sites for x in self.sides[c])
    def options(self,z):
        k=self.k
        s,t,a,b,v,items=z
        A=self.choices(a,b,v);B=self.choices(b,a,v)
        if not A:A=tuple(q for p in k.pots for q in self.sides[p])
        if not B:B=tuple(q for p in k.pots for q in self.sides[p])
        for i in [0,1]:
            u,w,h,g,L,R=(s,t,a,b,A,B) if not i else (t,s,b,a,B,A)
            for x in L:
                for y in R:
                    for f,path,together in self.project(u,w,x,y):
                        if i:path=tuple((v,u)for u,v in path)
                        r=(f,x,b,a,v,items) if i else (x,f,a,b,v,items)
                        if i:r=(f,x,a,b,v,items)
                        z1,d=step(k,r,4 if i else 5,5 if i else 4)
                        if z1[2+i]!=h:
                            yield z1,d,path
                        if together:
                            z2,d=step(k,r,5,5)
                            if z2[2]!=a and z2[3]!=b:
                                yield z2,d,path[:-1]+((5,5),)
        if (a==1)!=(b==1):
            goals=k.goals if 9 in (a,b) else k.pots
            for x,y in self.xfers:
                if max(k.dist[x//4+self.delta[x%4]][s],k.dist[y//4+self.delta[y%4]][t])>9:continue
                if k.ring:
                    for f,path,together in self.project(s,t,x,y):
                        if not together or len(path)>10:continue
                        if a==1:
                            gain=max(k.dist[p][t]-k.dist[p][x]-len(path)for p in goals)
                        else:gain=max(k.dist[p][s]-k.dist[p][y]-len(path)for p in goals)
                        if gain>=-3:
                            yield (x,y,b,a,v,()),0,path[:-1]+((5,5),)

def augment(k,graph,cap=6500,include=True,edges=48000):
    if not k.ring:return graph
    net=Circuit(k,include)
    todo=[q for q in graph if not q[5]]
    keep=set(todo)
    added=0
    for i,q in enumerate(todo):
        if i>=cap or added>=edges:break
        row=graph.setdefault(q,{})
        for y,d,p in net.options(q):
            a,rev=key(net.C,flatten(y))
            if a not in keep and len(todo)<cap:
                todo.append(a);keep.add(a)
            if (a,rev) in row and len(row[a,rev][1])<=len(p):continue
            if (a,rev) not in row:added+=1
            row[a,rev]=(d,p)
    return graph
if __name__=='__main__':
    import sys
    from baseline import avail,D
    from joiner import testset
    import time
    targets=sys.argv[1:] or [p.stem for p in sorted((D/'witness').glob('252*.bin'))]
    for n in targets:
        while avail()<1200:time.sleep(6)
        testset(int(n),0,len(sys.argv)==2,augment=augment)

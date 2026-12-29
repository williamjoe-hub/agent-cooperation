"""A pot's two endpoint costs represent every possible remaining cooking time.
For each fixed schedule, time required at timers x,y is max(f, g+x-19, h+y-19).
Represent a family of continuations by its Pareto-optimal triples.
"""
from cycle24 import *
from collections import Counter
def phase(ts):
    p,q=ts;return (p if p>20 else 0,q if q>20 else 0)
def pstate(u):
    return u[:4]+(phase(u[4]),u[5])
def trig(before,after):
    # for each stove, code 0 inactive, 1 carried, 2 served, 3 lit
    return tuple(
        (1 if t1==0 else 2) if t0==0 else (3 if t1==0 else 0)
        for t0,t1 in zip(before,after)
    )
class Clock(Model):
    def sig(self,z):
        return (self.C[z[0]],self.C[z[1]],z[2],z[3],phase(z[4]),z[5])
    def choices(self,z):
        yield from super().choices(z)
        if 5 in z[2:4]:
            if 0 in z[4]:
                tau=tuple(v if v>20 else 19 for v in z[4])
                yield from super().choices(z[:4]+(tau,z[5]))
    def solve(self,idx,adj):
        nodes=list(idx)
        non=[[]for _ in nodes]
        hit=[[],[],[]]
        edges=[[]for _ in nodes]
        for i,jobs in enumerate(adj):
            for s,n,p in jobs:
                j=idx.get(s)
                if j is None:continue
                a,b=trig(nodes[i][4],nodes[j][4])
                if (4,4)in p:p=tuple(x for x in p if x!=(4,4))
                if not p:continue
                u=(i if not n else j,len(p),a,b)
                if n:hit[n].append((i,j,len(p),a,b))
                else:non[j].append(u)
                edges[i].append((j,n,p,a,b))
        # Label setting. A non-serving edge strictly increases f, so settle by f.
        collect=[[[ (0,0,0) ]] *len(nodes)]
        m=len(nodes)
        for count in range(1,33):
            best=[None]*m;queue=[[]for _ in range(401)]
            def extend(i,f,g,h,d,a,b):
                if a==3 and g>f:f=g
                if b==3 and h>f:f=h
                x=f+d
                if x>400:return
                y=f+20 if a==2 and d<20 else (g if a==1 and g>x else x)
                z=f+20 if b==2 and d<20 else (h if b==1 and h>x else x)
                prev=best[i]
                if prev is None:
                    best[i]=[(x,y,z)]
                else:
                    for p,q,r in prev:
                        if p<=x and q<=y and r<=z:return
                    tag=(x,y,z)
                    best[i]=[(p,q,r)for p,q,r in prev if p<x or q<y or r<z]+[tag]
                queue[x].append((i,y,z))
            for n in (1,2):
                old=collect[max(0,count-n)]
                for i,j,d,a,b in hit[n]:
                    if old[j]:
                        for f,g,h in old[j]:
                            extend(i,f,g,h,d,a,b)
            if not any(best):break
            for f,bucket in enumerate(queue):
                for i,g,h in bucket:
                    if (f,g,h) not in best[i]:continue
                    for j,d,a,b in non[i]:
                        extend(j,f,g,h,d,a,b)
            collect.append(best)
        return edges,collect
def eta(T,q,x,y):
    if T[q] is None:return 9999
    x=x-19 if x<=19 else -19
    y=y-19 if y<=19 else -19
    return min(max(f,g+x,h+y) for f,g,h in T[q])
def emit(edges,collect,q,x,y,n):
    dist=eta(collect[n],q,x,y)
    result=[]
    while n>0:
        for j,inc,p,a,b in edges[q]:
            d=len(p)
            if a==2 and d<=x:d=x+1
            if b==2 and d<=y:d=y+1
            if d>dist:continue
            u=19 if a==3 else (max(0,x-d) if a==1 else 0)
            v=19 if b==3 else (max(0,y-d) if b==1 else 0)
            t=eta(collect[max(0,n-inc)],j,u,v)
            if t+d!=dist:continue
            if d>len(p):result.extend([(4,4)]*(d-len(p)))
            result.extend(p)
            q,n,x,y,dist=j,n-inc,u,v,t
            break
        else:raise AssertionError((q,x,y,n,dist))
    return tuple(result)
def connect(model,table,z,path,h,opt,cap=220):
    k=model.k
    base=realized(k,z,path,h,opt)
    idx,edges,collect=table
    if not idx:return path
    count=0;front=[];seen={};cands=[]
    def reach(u,t,n,stamp):
        sig=model.sig(u)
        if seen.get((sig,u[4],n),999)<=t:return
        seen[sig,u[4],n]=t
        if t<h-25:front.append((u,t,n,stamp))
        q=idx.get(sig)
        if q is None:return
        x,y=u[4]
        for m in range(base+1-n,len(collect)):
            d=eta(collect[m],q,x,y)
            if t+d>h:break
            cands.append((-m-n,t+d,t,q,x,y,m,stamp))
    u=z
    for t,(a,b)in enumerate(path):
        if t==0 or 5 in path[t-1]:
            reach(u,t,count,path[:t])
        u,d=step(k,u,a,b);count+=d
    for j,(u,t,n,stamp)in enumerate(front):
        if j>=cap:break
        for w,d,p in model.choices(u):
            if not p:continue
            reach(w,t+len(p),n+d,stamp+p)
    for _,__,t,q,x,y,m,stamp in sorted(cands)[:6]:
        p=stamp+emit(edges,collect,q,x,y,m)
        if len(p)<=h and realized(k,z,p,h,opt)>base:return p
    return path

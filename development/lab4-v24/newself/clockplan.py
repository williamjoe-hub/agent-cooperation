"""Separate per-hop travel from absolute cooking constraints."""
from witness import flatten
from compose19 import key, canon
from dynamics import step
from functools import lru_cache
from operator import itemgetter
import time
import numpy as np

def progress(z):
    a,b,x,y,t,it=z
    return sum(6 if r==0 else 2*(23-r)for r in t)+sum(8 if h==9 else int(h!=1) for h in (x,y))+sum(8 if h==9 else 1 for c,h in it)
def exchange(z):
    return z[1],z[0],z[3],z[2],z[4],z[5]
def travel(k,z,y,w,p):
    a,b=z[2:4]
    u,v,h,g,_,_=exchange(y) if w else y
    e0=a!=h;e1=b!=g
    # A pair of cooks may touch the same pot or pass through the same shelf.
    # Priority depends on physical player index. Record the order before
    # mirroring a traversal into the other assignment.
    first=-1
    if e0 and e1 and a!=b:
        offs=(-k.w,k.w,1,-1)
        c=u//4+offs[u%4]
        if c==v//4+offs[v%4]:
            if (a,b) in ((1,3),(1,5),(1,9),(3,5)):first=1
            elif (b,a) in ((1,3),(1,5),(1,9),(3,5)):first=0
    m=tuple((x if x<4 else 4,y if y<4 else 4)for x,y in p if x<4 or y<4)
    if m and (not e0 or m[-1][0]==4) and (not e1 or m[-1][1]==4):
        tail=(5 if e0 else m[-1][0],5 if e1 else m[-1][1])
        m=m[:-1]+(tail,)
    else:m+=((5 if e0 else 4,5 if e1 else 4),)
    return m,first
def setup(k,graph,check=False,both=True):
    C=canon(k,-1)
    idx={z:i for i,z in enumerate(graph)}
    size=len(idx)
    tiers={}
    edges=[[]for i in range(size*(2 if both else 1))]
    count=bad=0
    for z,row in graph.items():
        i=idx[z]
        a,b=z[4]
        p=progress(z)
        group=tiers.setdefault(p,([],[]))
        for (y,flip),(reward,path) in row.items():
            j=idx.get(y)
            if j is None:continue
            u,v=y[4]
            dp=progress(y)+9*reward-p
            if dp<0:continue
            stop=1*(a==0 and u>0)+2*(b==0 and v>0)
            fire=1*(a>0 and u==0)+2*(b>0 and v==0)
            m,first=travel(k,z,y,flip,path)
            if not m:continue
            for reverse in range(2 if both else 1):
                phase=1 if first==1-reverse else 0
                d=len(m)+phase
                if reverse:
                    route=tuple((b,a)for a,b in m)
                else:route=m
                if phase:route+=((5,4),)
                dst=j+(size if (flip^reverse) and both else 0)
                src=i+size*reverse
                if check:
                    x=exchange(z) if reverse else z;done=0
                    for g,h in route:
                        x,n=step(k,x,g,h)
                        done+=n
                    target,change=key(C,flatten(x))
                    if target!=y or change!=bool(flip^reverse) or done!=reward:
                        bad+=1
                        if bad<4:print('bad',z,y,reverse,flip,route,x,target,change)
                        continue
                e=(src,dst,reward,d,stop,fire,phase,route)
                edges[src].append(e)
                group[dp==0].append(e)
                count+=1
    if check:print('edges',count,'bad',bad,'zero',sum(len(g[1])for g in tiers.values()))
    return idx,edges,[g for _,g in sorted(tiers.items(),reverse=True)]
def propagate(layer,active):
    changed=False
    for e in active:
        i,j,r,t,stop,fire,lag,route=e
        rows=layer[max(0,len(layer)-1-r)][j]
        if not rows:continue
        target=layer[-1][i]
        for q in rows:
            d,a,b=q[:3]
            if fire and d:
                if fire&1:d=max(d,a+19)
                if fire&2:d=max(d,b+19)
            if stop:
                if stop&1:a=d+1+lag
                if stop&2:b=d+1+lag
            d+=t
            if d>430:continue
            a=max(d-19,a)
            b=max(d-19,b)
            for old in target:
                if old[0]<=d and old[1]<=a and old[2]<=b:break
            else:
                j=len(target)-1
                while j>=0:
                    old=target[j]
                    if d<=old[0] and a<=old[1] and b<=old[2]:target.pop(j)
                    j-=1
                target.append((d,a,b,e,q))
                changed=True
    return changed
def solve(k,gr,meals=25,check=False,both=True):
    st=time.perf_counter()
    idx,edges,tiers=setup(k,gr,check,both)
    ts=time.perf_counter()
    if check:print('setup',round(ts-st,3),flush=True)
    size=len(edges)
    layer=[[((0,-99,-99,None,None),)]*size]
    for n in range(1,meals+1):
        old=time.perf_counter()
        layer.append([[] for j in range(size)])
        for main,eq in tiers:
            propagate(layer,main)
            for _ in range(4):
                if not propagate(layer,eq):break
        if check:print(n,sum(map(len,layer[-1])),round(time.perf_counter()-old,4),flush=True)
        if not any(layer[-1]):break
    return idx,edges,layer
def continuation(z,row,both=True,flip=False):
    out=[]
    while row and row[3]:
        i,j,r,d,stop,fire,lag,p=row[3]
        if stop:
            a,b=z[4]
            wait=max(0,(a+1+lag-d)if stop&1 else 0,(b+1+lag-d)if stop&2 else 0)
            if wait:out.extend([(4,4)]*wait)
        else:wait=0
        out.extend(p)
        t=len(p)+wait
        u,v=z[4]
        u=19 if fire&1 else 23 if stop&1 else max(0,u-t)if u<=20 else u
        v=19 if fire&2 else 23 if stop&2 else max(0,v-t)if v<=20 else v
        z=(0,0,0,0,(u,v),())
        row=row[4]
    return tuple(out)
def attach(k,z,path,table,h,count,check=False):
    idx,edges,layer=table
    C=canon(k,-1)
    n=0
    x=z
    best=(count,0,())
    for t,(a,b) in enumerate(path[:h]):
        if t==0 or 5 in path[t-1]:
            state,rev=key(C,flatten(x))
            j=idx.get(state)
            if j is not None:
                j+=len(idx)*int(rev)
                ta,tb=(max(0,v) if v<=20 else 0 for v in x[4])
                for num in range(len(layer)-1,best[0]-n,-1):
                    for row in layer[num][j]:
                        d,l,r=row[:3]
                        end=t+max(d,l+ta,r+tb)
                        if end>h:continue
                        m=continuation(x,row)
                        v=x;got=0
                        for g,u in m:v,o=step(k,v,g,u);got+=o
                        if got>=num and n+got>best[0] and t+len(m)<=h:
                            best=n+got,t+len(m),path[:t]+m
                        elif check and got<num:print('mismatch',got,num,end,t+len(m))
        x,g=step(k,x,a,b)
        n+=g
    return best
if __name__=='__main__':
    import pickle
    from inspect_routes import *
    from baseline import mem
    check=len(sys.argv)==2
    for n in sys.argv[1:]:
        m=int(n)
        r,k,starts,moves=get(m)
        p=D/'witness'/f'{m}.bin'
        g=pickle.loads(p.read_bytes())
        t=time.perf_counter()
        base=list(map(len,r['orders']))
        table=solve(k,g,max(base)+3,check)
        done=time.perf_counter()
        results=[]
        for i,z in enumerate(starts):
            for a,b in moves[i][:25]:z,_=step(k,z,a,b)
            best=attach(k,z,moves[i][25:],table,375,base[i],check)
            results.append(best[0])
        print(m,'base',np.mean(base),'improve',round(np.mean(results)-np.mean(base),3),'time',round(done-t,3),round(time.perf_counter()-done,3),'mem',mem(),flush=True)
        del g,table


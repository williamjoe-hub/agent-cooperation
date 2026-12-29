"""Pool witnessed transitions of several route solvers before choosing the continuation.
Resolve player symmetry on every edge. Replay on the full state before changing plans.
"""
from functools import lru_cache
import numpy as np
from compose18 import Team as Prior
from branch15 import canon, step, realized, encode, eligible, area
import branch15, replan14, work_self, transfer8, joint11

def key(C,z):
    x,y=C[z[0]],C[z[1]]
    if x<y:return (x,y)+z[2:],False
    return (y,x,z[3],z[2],z[4],z[5]),True

def tables(k):
    yield branch15.graph(k,5,10800)
    if area(k) in (1,3):yield replan14.graph(k,4,14400)
    yield transfer8.graph(k,19300,True)
    yield transfer8.graph(k,15500,False)
    if joint11.options(k) and joint11.options(k)[0][2]:yield joint11.graph(k,-1,16300)
    yield work_self.graph(k,1,11900)

@lru_cache(1)
def ensemble(k):
    C=canon(k,-1)
    index={};adj=[];pool=[]
    for ids,links,times,choice,end in tables(k):
        if len(choice)<2:continue
        nodes=[]
        for z in ids:
            u,rev=key(C,z)
            n=index.get(u)
            if n is None:
                n=index[u]=len(adj)
                adj.append({})
            nodes.append((n,rev))
        pool.append((nodes,links,choice))
    # Include actions omitted by the individual solvers, and connect boundary states
    # when another search has already solved them.
    for nodes,links,choice in pool:
        missing=getattr(choice,'missing',{})
        for row,(lo,hi) in enumerate(zip(choice.ptr,choice.ptr[1:]+[len(links)])):
            a,left=nodes[row];mapping=adj[a]
            for e in range(lo,hi):
                rec=links[e]
                j,inc,path=rec[:3]
                if not path:continue
                if j>=len(nodes):
                    if e not in missing:continue
                    state,right=key(C,missing[e])
                    b=index.get(state)
                    if b is None:continue
                else:
                    b,right=nodes[j]
                if b in mapping and len(mapping[b][1])<=len(path):continue
                if left:path=tuple((v,u)for u,v in path)
                mapping[b]=(inc,path,left^right^bool(len(rec)==4 and rec[3]))
    edges=[];start=[];data=[]
    for u,d in enumerate(adj):
        start.append(len(data))
        for v,(inc,path,flip) in d.items():
            edges.append((v,inc,path,flip))
            data.append((u,v,inc,len(path)))
        if not d:
            edges.append((u,0,(),False))
            data.append((u,u,0,900))
    a,b,r,cost=np.array(data,dtype=np.int32).T
    starts=np.array(start)
    ids=np.arange(len(data),dtype=np.int32)
    T=[np.zeros(len(adj),dtype=np.int32)];action=[None]
    serve=r>0;target=b[serve];double=r[serve]>1
    for m in range(1,32):
        eta=np.full(len(adj),4096,np.int32)
        terminal=T[-1][target]
        if m>1:terminal[double]=T[-2][target[double]]
        for _ in range(21):
            arr=eta[b]
            arr[serve]=terminal
            arr+=cost
            v=np.minimum.reduceat(arr,starts)
            if not (v<eta).any():break
            eta=np.minimum(v,eta)
        if eta.min()>400:break
        T.append(eta)
        action.append(np.minimum.reduceat(np.where(arr==eta[a],ids,len(data)),starts))
    return index,edges,np.array(T),action

@lru_cache(128)
def upgrade(k,z,h,opt,path):
    idx,edges,table,act=ensemble(k)
    C=canon(k,-1)
    best=realized(k,z,path,h,opt)
    u=z
    n=0;solutions=[]
    for t in range(min(len(path),h)):
        a,b=path[t]
        if not t or 5 in path[t-1]:
            sig,flip=key(C,u)
            q=idx.get(sig)
            if q is not None:
                x=int(np.searchsorted(table[:,q],h-t,side='right')-1)
                if n+x>best and x>0:
                    solutions.append((-(n+x),t+int(table[x,q]),t,x,q,flip))
        u,d=step(k,u,a,b);n+=d
    for _,__,t,x,q,flip in sorted(solutions)[:5]:
        out=list(path[:t])
        while x>0 and len(out)<h:
            j=act[x][q]
            if j>=len(edges):break
            q,d,p,w=edges[j]
            if not p:break
            out.extend(((v,u) for u,v in p)if flip else p)
            flip^=w;x-=d
        if x<=0 and len(out)<=h and realized(k,z,out,h,opt)>best:
            return tuple(out)
    return path

class Team(Prior):
    def pair(self,obs):
        t=obs['step']
        if t==21 and self.k is not None and self.start==0 and t<len(self.actions) and eligible(self.k) and area(self.k) in (1,2):
            self.actions=self.actions[:t]+upgrade(self.k,encode(self.k,obs),400-t,self.option,self.actions[t:])
        return super().pair(obs)

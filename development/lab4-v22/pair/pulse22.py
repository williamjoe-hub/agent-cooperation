"""Event-level production search around a selected sequence of hand-offs."""
import numpy as np
from functools import lru_cache
from itertools import chain
from team21 import extras, Prior, canon, encode, realized, eligible, area, key, step, repair, retime
from transfer8 import edges
from replan14 import edges as widened
from team import _segment, _choices
from team21 import Team as Baseline
from collections import deque

@lru_cache(32768)
def next_states(k,z):
    d={}
    for x,n,p in chain(widened(k,z,4),extras(k,z),_choices(k,z)):
        if p and x[2:4]!=z[2:4] and (x not in d or len(p)<len(d[x][1])):
            d[x]=(n,p)
    return tuple((x,b,p)for x,(b,p) in d.items())

def event_trace(k,z,path):
    root=z;start=0
    for t,(a,b)in enumerate(path,1):
        old=z
        z,n=step(k,z,a,b)
        if z[2:4]!=old[2:4]:
            yield root,z,n,path[start:t]
            start=t;root=z

def search(k,z,path,h,opt,cap):
    current=realized(k,z,path,h,opt)
    C=canon(k,-1)
    index={};saved=[];states=[];sigma=[]
    def store(q):
        u,f=key(C,q)
        j=index.get(u)
        if j is None:
            index[u]=j=len(index);states.append(u)
            saved.append({})
        return j,f
    def link(i,q,n,p):
        j,f=store(q)
        row=saved[i]
        if j not in row or len(row[j][1])>len(p):
            row[j]=n,p,f
    first,rot=store(z)
    for q,w,n,p in event_trace(k,z,path):
        i,f=store(q)
        if f:
            p=tuple((b,a)for a,b in p)
            w=(w[1],w[0],w[3],w[2],w[4],w[5])
        link(i,w,n,p)
    for i,q in enumerate(states):
        if i>=cap:break
        for w,n,p in next_states(k,q):
            link(i,w,n,p)
    top=min(len(index),cap)
    edges=[];runs=[];ptr=[]
    for i in range(top):
        row=saved[i];ptr.append(len(edges))
        for j,(n,p,f)in row.items():
            if j>=top and not n:continue
            edges.append((j,n,p,f));runs.append((i,min(top,j),n,len(p)))
        if len(edges)==ptr[-1]:
            edges.append((0,0,(),False));runs.append((i,0,0,1000))
    a,b,r,c=np.asarray(runs,dtype=np.int32).T
    ptr=np.asarray(ptr)
    served=r>0
    last=b[served];dbl=r[served]>1
    ids=np.arange(len(edges),dtype=np.int32)
    T=[np.zeros(top+1,np.int32)]
    action=[None]
    for m in range(1,current+5):
        eta=np.full(top+1,999,np.int32)
        terminal=T[-1][last]
        if m>1:terminal[dbl]=T[-2][last[dbl]]
        for _ in range(23):
            v=eta[b];v[served]=terminal;v+=c
            p=np.minimum.reduceat(v,ptr)
            if not np.any(p<eta[:top]):break
            np.minimum(eta[:top],p,out=eta[:top])
        if eta[first]>h+8:break
        T.append(eta)
        action.append(np.minimum.reduceat(np.where(v==eta[a],ids,len(edges)),ptr))
    for wanted in range(len(action)-1,current,-1):
        i,f,n=first,rot,wanted
        out=[];targets={}
        while n>0 and i<top and len(out)<h+10:
            u=action[n][i]
            if u>=len(edges):break
            i,d,m,flip=edges[u]
            if not m:break
            out.extend(((b,a)for a,b in m)if f else m)
            f^=flip;n-=d
            targets[len(out)]=(states[i][3],states[i][2])if f else states[i][2:4]
        if n>0:continue
        q=repair(k,z,out,targets)
        if len(q)<=h and realized(k,z,q,h,opt)>current:return q
        q=retime(k,z,q)
        if len(q)<=h and realized(k,z,q,h,opt)>current:return q
    return path


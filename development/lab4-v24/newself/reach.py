"""Connect physically compatible endpoints from different traces."""
from functools import lru_cache
from compose19 import canon
from witness import flatten
from clockplan import exchange
from front import Frontier
import numpy as np
from collections import defaultdict
from time import perf_counter

class Motion:
    def __init__(self,k):
        C=canon(k,-1)
        poses=sorted(set(C.values()))
        length=max(poses)+1
        rev={x:[]for x in poses}
        self.moves=moves={}
        for s in poses:
            choices={s:4}
            for a,b in enumerate(k.moves[s][:4]):
                q=C[b]
                if q not in choices:choices[q]=a
            moves[s]=tuple((a,q)for q,a in choices.items())
            for q in choices:rev[q].append(s)
        self.D=D=np.full((length,length),99,dtype=np.int16)
        self.d={}
        for x in poses:
            row={x:0};nodes=[x]
            for q in nodes:
                for s in rev[q]:
                    if s not in row:row[s]=row[q]+1;nodes.append(s)
            self.d[x]=row
            D[list(row),x]=list(row.values())
        self.legal=lru_cache(25000)(self._legal)
        self.path=lru_cache(32000)(self._path)
    def _legal(self,s,x,r,f):
        if r<0:return ()
        if r==0:return ((5,s),)if f and s==x else ((4,s),)if s==x else ()
        d=self.d[x]
        row=[(d[q],a,q)for a,q in self.moves[s]if d[q]<=r-1]
        row.sort()
        return tuple((a,q)for _,a,q in row)
    def _path(self,s,t,x,y,f,g,extra):
        depth=max(self.d[x][s]+f,self.d[y][t]+g)
        count=0
        def solve(s,t,n):
            nonlocal count
            if n==0:return ()
            count+=1
            if count>80:return None
            for a,q in self.legal(s,x,n-f,f):
                for b,u in self.legal(t,y,n-g,g):
                    if q//4==u//4 or q//4==t//4 and u//4==s//4:continue
                    p=solve(q,u,n-1)
                    if p is not None:return ((a,b),)+p
            return None
        for d in range(depth,depth+extra+1):
            p=solve(s,t,d)
            if p:return p
        return None

def prep(graph):
    states=list(graph)
    ids={s:i for i,s in enumerate(states)}
    n=len(ids)
    ass=states+[exchange(s)for s in states]
    groups=defaultdict(list)
    nexts=defaultdict(dict)
    for i,z in enumerate(states):
        code=z[2:]
        groups[code].append(i)
        for (y,w),(d,_) in graph[z].items():
            j=ids.get(y)
            if j is None:continue
            nexts[code][j+w*n]=d
            nexts[ass[i+n][2:]][j+(1-w)*n]=d
    a,b,u,v,p0,p1=np.array([s[:4]+s[4]for s in ass],dtype=np.int16).T
    return states,groups,nexts,a,b,u,v,p0,p1

def rates(table,n,level):
    N=table.n
    r=table.tab[(level+1)*N:(level+2)*N]
    present=r!=0
    d=np.where(present,r>>44,999)
    a=np.where(present,(r>>34)&1023,999)
    b=np.where(present,(r>>24)&1023,999)
    val=np.stack((d.min(1),a.min(1),b.min(1),np.maximum(a,b).min(1)),axis=1)
    return np.minimum(val[:n],val[n:]).astype(np.int16)

def augment(k,graph,keep=7,extra=1,limit=42000,prof=False):
    start=perf_counter()
    net=Motion(k)
    S,G,R,a,b,u,v,t0,t1=prep(graph)
    N=len(S)
    table=Frontier(k,graph,False,4)
    table.solve(4)
    rate=np.stack([rates(table,N,l)for l in range(5)])
    del table
    stage=perf_counter()
    candidates=[]
    for tag,src in G.items():
        row=R[tag]
        if not row or len(src)<2:continue
        s=np.asarray(src)
        dest=np.fromiter(row,np.int32)
        r=np.fromiter(row.values(),np.int16)
        js=dest%N
        f=u[dest]!=tag[0]
        g=v[dest]!=tag[1]
        gen=(1*((t0[dest]==0)&(tag[2][0]!=0))+2*((t1[dest]==0)&(tag[2][1]!=0)))
        dt=np.maximum(net.D[a[s,None],a[dest]]+f,net.D[b[s,None],b[dest]]+g)
        val=rate[4-r,js,gen]
        gain=rate[4,s,None,0]-(val+dt)
        ok=np.where((dt<=16)&(val<400),gain,-1000)
        take=min(keep*2,len(row))
        if take==0:continue
        sel=np.argpartition(-ok,take-1,axis=1)[:,:take]
        for i,X in enumerate(src):
            z=S[X];here=graph[z]
            count=0
            for q in sel[i]:
                h=int(ok[i,q])
                if h<-1:continue
                j=int(dest[q]);yy=S[j%N],j>=N
                old=here.get(yy)
                if old and len(old[1])<=int(dt[i,q])+1:continue
                candidates.append((-h,X,j,int(dt[i,q]),int(r[q])))
                count+=1
                if count>=keep:break
    mid=perf_counter()
    candidates.sort()
    added=0;success=0
    for price,i,j,d,r in candidates:
        if added>=limit:break
        x=S[i]
        z=S[j%N]
        w=j>=N
        y=exchange(z) if w else z
        f=int(x[2]!=y[2]);g=int(x[3]!=y[3])
        if not f and not g:continue
        p=net.path(x[0],x[1],y[0],y[1],f,g,extra)
        if not p:continue
        old=graph[x].get((z,w))
        if old and len(old[1])<=len(p):continue
        graph[x][z,w]=r,p
        success+=1
        if not old:added+=1
    if prof:print('timing',round(stage-start,3),round(mid-stage,3),round(perf_counter()-mid,3),'count',len(candidates),added,success,net.path.cache_info(),flush=True)
    return graph
if __name__=='__main__':
    import sys,time
    from baseline import avail
    from front import test
    opts=lambda k,g:augment(k,g,prof=True)
    for m in sys.argv[1:]:
        while avail()<1150:time.sleep(8)
        test(int(m),len(sys.argv)==2,augment=opts,prefix=(15,25,31),cap=7)

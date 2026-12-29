"""Interaction-ordered solver with exact sets of reachable poses for both cooks."""
from collections import Counter
from functools import lru_cache
from heapq import heappop, heappush
from time import perf_counter
import numpy as np
from jointmask import Motion, bits


def stock(v):
    return (23-v)*2 if v>20 else 6


VALUE=(0,0,0,1,0,1,0,0,0,8)
def quality(z):
    return VALUE[z[2]]+VALUE[z[3]]+stock(z[4])+stock(z[5])


def tick(v,d):
    return v if v>20 else max(0,v-d)


def put(v):
    return 19 if v==21 else v-1


class Clock(Motion):
    def __init__(self,k,sh=(),lag=0,dual=True):
        super().__init__(k,sh)
        self.jobs=lru_cache(16384)(self._jobs)
        self.lag=lag
        self.dual=dual

    def translate(self,z):
        return (self.ix[z[0]],1<<self.ix[z[1]],z[2],z[3],*z[4])

    def _jobs(self, a,b,v,w):
        tasks=[]
        at=self.at
        if a==1:
            need=max(0,v-20)+max(0,w-20)
            if need>(b==3) or (b==5 or max(v,w)<=20 and b!=3):
                tasks.extend((y,0,3,-1) for y in at[0])
            if min(v,w)<=21 and (b!=5 or max(v,w)<=20):
                tasks.extend((y,0,5,-1) for y in at[1])
        elif a==3:
            if v>20:
                tasks.extend((y,0,1,0) for y in at[3])
            if w>20:
                tasks.extend((y,0,1,1) for y in at[4])
        elif a==5:
            if v<=20:
                tasks.extend((y,v,9,0) for y in at[3])
            if w<=20:
                tasks.extend((y,w,9,1) for y in at[4])
        else:
            tasks.extend((y,0,1,-1) for y in at[2])
        return tasks

    def edges(self,z):
        x,mask,a,b,v,w=z
        A=self.jobs(a,b,v,w)
        B=self.jobs(b,a,v,w)
        for flip,left,right,u,h in ((False,A,B,a,b),(True,B,A,b,a)):
            flag=self.n if flip else 0
            for y,rest,new,i in left:
                d,out,pre=self.find(x,mask,y+flag,rest)
                if not pre:
                    continue
                for lag in range(self.lag+1):
                    if lag:
                        old=out
                        d,out,pre2=self.find(x,mask,y+flag,d)
                        if not pre2 or old==out:
                            break
                        pre=pre2
                    m,r=tick(v,d),tick(w,d)
                    if i==0:
                        m=put(v) if u==3 else 23
                    if i==1:
                        r=put(w) if u==3 else 23
                    reward=int(u==9)
                    yield (y,out,new,h,m,r),d,reward,flip,False
                    if not self.dual or not (pre&((1<<self.n)-1)):
                        continue
                    for p,delay,alt,j in right:
                        if delay>=d or not (pre>>p&1):
                            continue
                        if i==j and i>=0:
                            if u!=3 or h!=3 or (v,w)[i]<22:
                                continue
                        l,o=m,r
                        if j==0:
                            l=put(m) if h==3 else 23
                        if j==1:
                            o=put(r) if h==3 else 23
                        child=(p,1<<y,alt,new,l,o) if flip else (y,1<<p,new,alt,l,o)
                        yield child,d,reward+int(h==9),False,True


def solve(states, packed, ptr, cap=31):
    """Serve edges lower the meal requirement. All other edges raise physical progress."""
    n=len(states)
    q=np.asarray([quality(z) for z in states],dtype=np.int32)
    s,t,r,d,swap,both=np.asarray(packed,dtype=np.int32).T.copy()
    ptr=np.asarray(ptr,dtype=np.int32)
    elem=np.arange(len(packed),dtype=np.int64)
    mask=(1<<32)-1
    cost=(d.astype(np.int64)<<32)+elem
    hi=np.r_[ptr[1:],len(packed)]
    allrow=np.arange(n,dtype=np.int32)
    levels=[]
    for j in range(int(q.max()),-1,-1):
        index=np.where(q==j)[0]
        if not index.size:continue
        choose=np.where(q[s]==j)[0]
        pos=np.cumsum(hi[index]-ptr[index])-(hi[index]-ptr[index])
        levels.append((index,t[choose]-r[choose]*n,cost[choose],pos))
    eta=np.full((cap+2,n),10000,dtype=np.int32)
    first=np.full((cap+2,n),-1,dtype=np.int32)
    eta[:2]=0
    tab=eta.ravel()
    for j in range(2,cap+2):
        dest=eta[j]
        for index,offset,weight,start in levels:
            val=tab[j*n+offset].astype(np.int64)
            val=(val<<32)+weight
            mins=np.minimum.reduceat(val,start)
            dest[index]=np.minimum(mins>>32,10000)
            first[j,index]=mins&mask
        if dest.min()>400:
            break
    return eta[1:j+1],first[1:j+1]


def build(net,roots,cap=100000,eta=0,check=False):
    seen={}
    states=[]
    for z in roots:
        if z not in seen:
            seen[z]=len(states);states.append(z)
    ptr=[];edges=[]
    t0=perf_counter()
    for i,z in enumerate(states):
        if i>=cap:break
        used=set()
        ptr.append(len(edges))
        p=quality(z)
        for child,d,reward,flip,both in net.edges(z):
            if child in used:continue
            if check:
                assert quality(child)+reward*9==p+1+int(both),(z,child,d,reward,flip,both)
            used.add(child)
            j=seen.get(child)
            if j is None:
                if len(states)>=cap:continue
                j=seen[child]=len(states)
                states.append(child)
            edges.append((i,j,reward,d,flip,both))
        if ptr[-1]==len(edges):
            edges.append((i,i,0,900,False,False))
        if check and i and i%40000==0:
            print('growing',i,len(states),len(edges),round(perf_counter()-t0,3),flush=True)
    return states,seen,edges,ptr


def recover(net,start,N,states,seen,edges,policy):
    out=[]
    i=seen[start]
    n=N
    while n>0:
        e=policy[n,i]
        _,j,r,d,flip,both=edges[e]
        assert 0<d<100,(i,j,n,e,edges[e])
        out.append((states[j],states[i],d,flip,both))
        i=j;n-=r
    return net.realize(out)


def test(m,cap=100000,lag=0,offset=25,verbose=False):
    from inspect_routes import get,step
    from baseline import mem
    r,k,starts,moves=get(m)
    t0=perf_counter()
    c=Clock(k,lag=lag)
    roots=[];data=[]
    for z,actions in zip(starts,moves):
        n=0
        for j,(a,b) in enumerate(actions):
            if j>=offset and not z[5]:
                y=c.translate(z)
                roots.append(y)
                data.append((j,n,z,y))
                break
            z,d=step(k,z,a,b);n+=d
    t1=perf_counter()
    states,seen,edges,ptr=build(c,roots,cap,check=verbose)
    t2=perf_counter()
    eta,policy=solve(states,edges,ptr)
    t3=perf_counter()
    old=list(map(len,r['orders']))
    new=[]
    for j,n,z,u in data:
        cnt=int(np.searchsorted(eta[:,seen[u]],400-j,side='right')-1)
        act=recover(c,u,cnt,states,seen,edges,policy)
        d=0
        for a,b in act:
            z,h=step(k,z,a,b);d+=h
        assert d>=cnt and len(act)<=400-j,(d,cnt,len(act),j)
        new.append(d+n)
    gain=[b-a for a,b in zip(old,new)]
    if verbose:print('new',new,'old',old,'addr',c.addr.cache_info(),'find',c.find.cache_info(),'shift',c.shift.cache_info(),flush=True)
    print(m,len(states),len(edges),'mean',round(float(np.mean(old)),3),round(float(np.mean(new)),3),'gain',sum(max(x,0) for x in gain),'times',*[round(x,3) for x in (t1-t0,t2-t1,t3-t2,perf_counter()-t3)],mem(),flush=True)
    return gain


if __name__=='__main__':
    import sys,gc
    cap,lag,offset=map(int,sys.argv[1:4])
    for m in sys.argv[4:]:
        test(int(m),cap,lag,offset,True)
        gc.collect()


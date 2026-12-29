"""An acyclic interaction graph with asynchronous handoffs and simultaneous taps."""
from functools import lru_cache
from time import perf_counter
from heapq import heappush, heappop
import numpy as np
from jointmask import Motion,bits
from joint11 import options

INV=(0,0,0,3,0,3,0,0,0,24,0,0,0,5,0,5,0,0,0,26)
POT=(18,)*21+(12,6,0)
def progress(z):
    x,m,a,b,v,w,s=z
    return INV[a]+INV[b]+POT[v]+POT[w]+(INV[abs(s)%10]+1 if s else 0)


def clock(v):
    return v if v>20 else v+1


def incident(v,d):
    return v if v>20 else max(0,v-d)


class Clock(Motion):
    def __init__(self,k,sh=(),lag=0,strict=0):
        super().__init__(k,sh)
        self.sh=sh
        self.jobs=lru_cache(8192)(self._jobs)
        self.lag=lag
        self.strict=strict
        self.offer={c:t for score,c,t in options(k)}
        self.stash={}
        for h in (3,5,9):
            self.stash[h]=tuple((p,0,1,0,(j+1)*10+h) for j,c in enumerate(sh) if h in self.offer[c] for p in self.at[5+j])

    def translate(self,z):
        return self.ix[z[0]],-(1<<self.ix[z[1]]),z[2],z[3],clock(z[4][0]),clock(z[4][1]),0

    def _jobs(self,a,b,v,w,s):
        at=self.at
        act=[]
        h=a%10
        if h==1:
            need=max(v-20,0)+max(w-20,0)
            hot=(v<=20)+(w<=20)
            have=(b%10==3)+(abs(s)%10==3)
            plates=(b%10==5)+(abs(s)%10==5)
            if need>have or (hot and have<1):
                act.extend((y,0,3,0,s) for y in at[0])
            if (hot>plates or not plates and min(v,w)<=21):
                act.extend((y,0,5,0,s) for y in at[1])
            if s<0:
                act.extend((y,0,10+(-s)%10,0,0) for y in at[4+(-s)//10])
        elif h==3:
            if v>20:act.extend((y,0,1,1,s) for y in at[3])
            if w>20:act.extend((y,0,1,2,s) for y in at[4])
        elif h==5:
            if v<=20:act.extend((y,v,9,1,s) for y in at[3])
            if w<=20:act.extend((y,w,9,2,s) for y in at[4])
        else:
            act.extend((y,0,1,3,s) for y in at[2])
        if not s and h==a and h!=1:
            act.extend(self.stash[h])
        return act

    def edges(self,z):
        x,ms,a,b,v,w,s=z
        mask=-ms if ms<0 else self.shift(x,ms)
        for flip,u,h,stock in ((0,a,b,s),(1,b,a,-s)):
            flag=self.n if flip else 0
            for y,rest,new,i,g in self.jobs(u,h,v,w,stock):
                takeaway=new==9
                V=(23 if takeaway else v-1) if i==1 else -1
                W=(23 if takeaway else w-1) if i==2 else -1
                reward=int(i==3)
                if flip and ms>0 and not rest and ms>>y&1:
                    child=(y,-(1<<x),new,h,v if V<0 else V,w if W<0 else W,g)
                    yield child,0,reward,1
                d,out,pre=self.find(x,mask,y+flag,rest-1)
                if not pre:
                    continue
                for lag in range(self.lag+1):
                    if lag:
                        old=out
                        d,out,pre=self.find(x,mask,y+flag,d)
                        if not pre or old==out:
                            break
                    m=incident(v,d) if V<0 else V
                    r=incident(w,d) if W<0 else W
                    yield (y,pre,new,h,m,r,g),d,reward,flip

    def reconstruct(self,seq):
        if not seq:return ()
        out=[]
        z=seq[-1][0]
        peer=next(bits(-z[1] if z[1]<0 else self.shift(z[0],z[1])))
        same=False
        for z,prev,d,fl in reversed(seq):
            if not d:
                assert not same and fl
                same=True
                peer=z[0]
                continue
            target=z[0]+self.n*fl
            mask=-prev[1] if prev[1]<0 else self.shift(prev[0],prev[1])
            peer,moves=self.extract(prev[0],mask,target,d,peer,same)
            out.append((moves,fl^same))
            same=False
        assert not same
        role=0
        path=[]
        for moves,swap in reversed(out):
            path.extend(((q,p) for p,q in moves) if role else moves)
            role^=swap
        return tuple(path)


def solve(states,edges,ptr,cap=28,ordered=True):
    n=len(states)
    q=np.asarray([progress(z) for z in states],dtype=np.int32)
    src,dst,reward,d,flip=np.asarray(edges,dtype=np.int32).T.copy()
    ptr=np.asarray(ptr,dtype=np.int32)
    elem=np.arange(len(edges),dtype=np.int64)
    mask=(1<<32)-1
    cost=(d.astype(np.int64)<<32)+elem
    hi=np.r_[ptr[1:],len(edges)]
    levels=[]
    indices=np.argsort(-q,kind='stable')
    seq=np.argsort(-q[src],kind='stable')
    counts=np.bincount(q)[::-1]
    start=acc=0
    for num in counts:
        if not num:continue
        index=indices[start:start+num];start+=num
        sizes=hi[index]-ptr[index]
        pos=np.cumsum(sizes)-sizes
        length=int(pos[-1]+sizes[-1])
        choose=seq[acc:acc+length];acc+=length
        if ordered:
            disallow=d[choose]==0
            base=(dst[choose]-reward[choose]*n)*2
            off=np.column_stack((base+flip[choose],base+1-flip[choose]))
            weight=np.column_stack((cost[choose],cost[choose]+disallow*(900<<32)))
        else:
            off=dst[choose]-reward[choose]*n;weight=cost[choose]
        levels.append((index,off,weight,pos))
    size=(cap+2,n,2) if ordered else (cap+2,n)
    eta=np.full(size,10000,dtype=np.int32)
    first=np.full(size,-1,dtype=np.int32)
    eta[:2]=0
    tab=eta.ravel()
    mult=2 if ordered else 1
    for j in range(2,cap+2):
        for index,offset,weight,start in levels:
            val=tab[j*n*mult+offset].astype(np.int64)
            val=(val<<32)+weight
            mins=np.minimum.reduceat(val,start)
            eta[j,index]=np.minimum(mins>>32,10000)
            first[j,index]=mins&mask
        if eta[j].min()>400:
            break
    return eta[1:j+1],first[1:j+1]


def build(net,roots,cap=100000,eta=0,check=False):
    seen={};states=[]
    for z in roots:
        if z not in seen:
            seen[z]=len(states);states.append(z)
    ptr=[];edges=[];marks=[]
    t0=perf_counter()
    for i,z in enumerate(states):
        ptr.append(len(edges));used=set()
        q=progress(z)
        for child,d,reward,flip in net.edges(z):
            if child in used:continue
            if check:
                assert progress(child)+reward*27>q,(z,child,d,reward,flip)
            used.add(child)
            j=seen.get(child)
            if j is None:
                if len(states)>=cap:continue
                j=seen[child]=len(states)
                states.append(child)
            edges.append((i,j,reward,d,flip))
        if ptr[-1]==len(edges):
            edges.append((i,i,0,900,0))
        if check and i and i%50000==0:
            print('growing',i,len(states),len(edges),round(perf_counter()-t0,3),flush=True)
    return states,seen,edges,ptr


def recover(net,start,N,states,seen,edges,policy,ordered=True):
    out=[]
    i=seen[start]
    n=N;role=0
    while n>0:
        e=policy[n,i,role] if ordered else policy[n,i]
        _,j,r,d,fl=edges[e]
        assert 0<=d<100,(i,j,n,e,edges[e])
        out.append((states[j],states[i],d,fl))
        i=j;n-=r;role^=fl
    return net.reconstruct(out)


def test(m,cap=100000,lag=0,offset=25,sh=1,verbose=False,ordered=True,custom=None):
    from inspect_routes import get,step
    from baseline import mem
    r,k,starts,moves=get(m)
    t0=perf_counter()
    picks=tuple(x for s,x,t in options(k) if t)[:sh]
    if custom:picks=custom
    c=Clock(k,sh=picks,lag=lag)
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
    eta,policy=solve(states,edges,ptr,ordered=ordered)
    t3=perf_counter()
    old=list(map(len,r['orders']))
    new=[]
    for j,n,z,u in data:
        costs=eta[:,seen[u],0] if ordered else eta[:,seen[u]]
        cnt=int(np.searchsorted(costs,400-j,side='right')-1)
        act=recover(c,u,cnt,states,seen,edges,policy,ordered)
        d=0
        for a,b in act:
            z,h=step(k,z,a,b);d+=h
        if ordered:
            assert d>=cnt and len(act)<=400-j,(m,d,cnt,len(act),j)
        new.append(d+n)
    gain=[b-a for a,b in zip(old,new)]
    if verbose:print('sh',picks,'new',new,'old',old,'addr',c.addr.cache_info(),'find',c.find.cache_info(),flush=True)
    print(m,len(states),len(edges),'mean',round(float(np.mean(old)),3),round(float(np.mean(new)),3),'gain',sum(max(x,0) for x in gain),'times',*[round(x,3) for x in (t1-t0,t2-t1,t3-t2,perf_counter()-t3)],mem(),flush=True)
    return gain


if __name__=='__main__':
    import sys,gc
    cap,lag,offset,sh=map(int,sys.argv[1:5])
    for m in sys.argv[5:]:
        test(int(m),cap,lag,offset,sh,True)
        gc.collect()


"""Packed policy frontier for remaining orders and two hot pot clocks."""
import numpy as np
from clockplan import setup
from compose19 import key, canon
from witness import flatten
from dynamics import step
from time import perf_counter

def pack_tiers(g,N):
    links=[None];tiers=[]
    for band in g:
        parts=[]
        for row in band:
            if not row:parts.append(None);continue
            x=np.array([e[:7]for e in row],dtype=np.int32)
            i,j,r,d,stop,fire,lag=x.T
            origins,loc=np.unique(i,return_inverse=True)
            offsets=np.arange(len(links),len(links)+len(row),dtype=np.int64)*8
            parts.append((origins,loc.ravel(),j-r*N,d,stop,fire,lag,offsets))
            links.extend(row)
        tiers.append(parts)
    return tiers,links

INF=np.int64(1<<61)
AM=np.int64(1023<<34)
BM=np.int64(1023<<24)
class Frontier:
    def __init__(self,k,gr,check=False,cap=6):
        idx,edges,g=setup(k,gr,check)
        self.idx=idx
        self.n=N=len(edges)
        self.cap=cap
        self.tiers,self.links=pack_tiers(g,N)
        self.tab=np.zeros((N*34,cap),dtype=np.int64)
        self.tab[:N*2,0]=1
        self.count=0
        self.cut=0

    def advance(self,part,base,merge=False):
        if part is None:return False
        origins,loc,offset,d,stop,fire,lag,parts=part
        tab=self.tab
        y=tab[base+offset]
        e,opt=np.nonzero(y)
        if not e.size:return False
        val=y[e,opt]
        x=loc[e]
        t=(val>>44)
        a=(val>>34)&1023
        b=(val>>24)&1023
        f=fire[e]
        z=stop[e]
        t=np.where(f&1,np.maximum(t,a),t)
        t=np.where(f&2,np.maximum(t,b),t)
        h=t+20+lag[e]
        a=np.where(z&1,h,a)
        b=np.where(z&2,h,b)
        t=t+d[e]
        a=np.maximum(a,t)
        b=np.maximum(b,t)
        val=(t<<44)+(a<<34)+(b<<24)+parts[e]+opt
        sel=t<=414
        x=x[sel];val=val[sel]
        if not x.size:return False
        target=origins+base
        if merge:
            prev=tab[target]
            ix,q=np.nonzero(prev)
            x=np.concatenate((x,ix));val=np.concatenate((val,prev[ix,q]))
        size=origins.size
        out=np.zeros((size,self.cap),np.int64)
        best=np.empty(size,np.int64)
        for j in range(self.cap):
            if not x.size:break
            best.fill(INF)
            np.minimum.at(best,x,val)
            out[:,j]=np.where(best==INF,0,best)
            rel=best[x]
            sel=((val&AM)<(rel&AM))|((val&BM)<(rel&BM))
            x=x[sel];val=val[sel]
        if x.size:self.cut+=x.size
        if merge and np.array_equal(prev,out):return False
        tab[target]=out
        return True
    def solve(self,count,check=False):
        for n in range(self.count+1,count+1):
            t=perf_counter()
            base=(n+1)*self.n
            for primary,eq in self.tiers:
                self.advance(primary,base)
                if eq is not None:
                    for j in range(4):
                        if not self.advance(eq,base,True):break
            self.count=n
            c=np.count_nonzero(self.tab[base:base+self.n])
            if check:print('layer',n,c,'cut',self.cut,'time',round(perf_counter()-t,3),flush=True)
            if not c:break

    def continuation(self,u,rec,n):
        out=[]
        t,v=u[4]
        while n>0 and len(out)<430 and rec:
            link=(rec&((1<<24)-1))
            e=link>>3
            if not e:break
            i,j,r,d,stop,fire,lag,p=self.links[e]
            wait=max(0,(t+1+lag-d)if stop&1 else 0,(v+1+lag-d)if stop&2 else 0)
            if wait:out.extend([(4,4)]*wait)
            out.extend(p)
            d+=wait
            t=19 if fire&1 else 23 if stop&1 else max(0,t-d)if t<=20 else t
            v=19 if fire&2 else 23 if stop&2 else max(0,v-d)if v<=20 else v
            n-=r
            tau=min(t,19)-19 if t<=20 else -19
            ups=min(v,19)-19 if v<=20 else -19
            best=9999
            rec=0
            for val in self.tab[(n+1)*self.n+j]:
                val=int(val)
                if not val:break
                end=max(val>>44,((val>>34)&1023)+tau,((val>>24)&1023)+ups)
                if end<best:best=end;rec=val
        return tuple(out)
    def attach(self,k,z,path,h,count,check=False):
        C=canon(k,-1)
        best=count,0,()
        n=0;x=z
        for t,(a,b) in enumerate(path[:h]):
            if t==0 or 5 in path[t-1]:
                state,rev=key(C,flatten(x))
                j=self.idx.get(state)
                if j is not None:
                    j+=len(self.idx)*int(rev)
                    ta,tb=(v-19 if v<=20 else -19 for v in x[4])
                    for num in range(max(1,best[0]-n+1),self.count+1):
                        helped=False
                        for row in self.tab[(num+1)*self.n+j]:
                            rec=int(row)
                            if not rec:break
                            end=t+max(rec>>44,((rec>>34)&1023)+ta,((rec>>24)&1023)+tb)
                            if end>h:continue
                            m=self.continuation(x,rec,num)
                            v=x;got=0
                            for g,u in m:v,o=step(k,v,g,u);got+=o
                            if got>=num and n+got>best[0] and t+len(m)<=h:
                                best=n+got,t+len(m),path[:t]+m
                                helped=True
                                break
                            elif check and got<num:print('mismatch',got,num,end,t+len(m))
                        if not helped:break
            x,g=step(k,x,a,b)
            n+=g
        return best

def test(m,check=False,augment=None,prefix=(25,),cap=6):
    from inspect_routes import get,D
    from baseline import mem
    import pickle,gc
    r,k,starts,moves=get(m)
    p=D/'witness'/f'{m}.bin'
    g=pickle.loads(p.read_bytes())
    t=perf_counter()
    base=list(map(len,r['orders']))
    if augment:g=augment(k,g)
    gt=perf_counter()
    table=Frontier(k,g,check,cap=cap)
    ne=len(table.links)
    del g
    init=perf_counter()
    table.solve(max(base)+4,check)
    done=perf_counter()
    vals=[]
    for off in prefix:
        results=[]
        for i,z in enumerate(starts):
            for a,b in moves[i][:off]:z,_=step(k,z,a,b)
            best=table.attach(k,z,moves[i][off:],400-off,base[i],check)
            results.append(best[0])
            if best[2]:
                v=z;total=0
                for a,b in best[2]:v,d=step(k,v,a,b);total+=d
                assert best[0]==total, (m,i,total,best[0])
        vals.append(float(np.mean(results)-np.mean(base)))
    print(m,'base',np.mean(base),'gain',vals,'edges',ne,'cut',table.cut,'times',round(gt-t,3),round(init-gt,3),round(done-init,3),round(perf_counter()-done,3),'mem',mem(),flush=True)
    del table
    gc.collect()
if __name__=='__main__':
    import sys,time
    from baseline import avail
    import orbit
    for m in sys.argv[1:]:
        while avail()<1150:time.sleep(8)
        test(int(m),len(sys.argv)==2,augment=None,prefix=(25,31,40))

"""Static table seeded with empty dishes, plus a forward link from each real start."""
from events27 import Fast
from events26 import rate, market, build, bias
from events25 import solve
from heapq import heappush, heappop
import numpy as np
from time import perf_counter
from dynamics import step


def seeds(c,mode=0):
    roots=[]
    if mode in (0,1):
        for x in c.at[0]:
            for p in range(c.P):
                if c.cell[x]!=c.cell[p]:
                    roots.append((x,-(1<<p),3,1,23,23,0))
    if mode in (1,2):
        for x in c.at[2]:
            for site,hand in ((0,3),(1,5),(3,1),(4,1)):
                for p in c.at[site]:
                    if c.cell[x]==c.cell[p]:continue
                    for countdown in (0,7,15,21,22,23):
                        for v,w in ((countdown,23),(23,countdown)):
                            roots.append((x,-(1<<p),1,hand,v,w,0))
    return roots


class Plan:
    def __init__(self,k,cap=50000,lag=0,sh=3,scale=1.1,mode=0):
        t0=perf_counter()
        self.k=k
        self.arms=market(k,sh)
        self.net=c=Fast(k,arms=self.arms,lag=lag)
        self.geometry=perf_counter()-t0
        self.beta=rate(k)*scale
        t1=perf_counter()
        roots=seeds(c,mode)
        self.states,self.index,self.edges,ptr=build(c,roots,cap,eta=self.beta)
        self.build=perf_counter()-t1
        t2=perf_counter()
        self.eta,self.policy=solve(self.states,self.edges,ptr)
        self.policy_time=perf_counter()-t2

    def bridge(self,z,old,h,best,cap=300,window=45,full=True):
        k=self.k
        c=self.net
        goal=best+1
        answer=None
        pile=[]
        memo={}
        eta=self.eta

        def add(state,t,n,r,back,prefix):
            nonlocal answer,goal
            if t>h:return
            key=state,r,n
            if t>=memo.get(key,999):return
            memo[key]=t
            i=self.index.get(state)
            if i is not None:
                x=goal-n
                if 0<x<len(eta) and eta[x,i,r]<=h-t:
                    count=x
                    while count+1<len(eta) and eta[count+1,i,r]<=h-t:
                        count+=1
                    answer=i,r,count,back,prefix
                    goal=n+count+1
                if eta[min(3,len(eta)-1),i,r]<450:return
            if t<110 and t<h-15:
                score=t-self.beta*.92*(n+bias(state)/27)
                heappush(pile,(score,t,len(memo),n,r,state,back,prefix))
        w=z;n=0
        for t,ab in enumerate(old[:window+1]):
            if not w[5] and (t==0 or 5 in old[t-1] or (not pile and not memo)):
                add(c.translate(w),t,n,0,None,t)
            w,d=step(k,w,*ab)
            n+=d
        for it in range(cap):
            if not pile or (answer and not full):break
            _,t,_,n,role,prev,back,prefix=heappop(pile)
            if t>memo[prev,role,n]:continue
            for child,d,orders,flip in c.edges(prev):
                if not d and role:continue
                add(child,t+d,n+orders,role^flip,((child,prev,d,flip),back),prefix)
        if not answer:return best,()
        i,r,count,back,prefix=answer
        seq=[]
        while back:
            row,back=back
            seq.append(row)
        seq.reverse()
        while count>0:
            p=self.policy[count,i,r]
            _,j,x,d,f=self.edges[p]
            assert 0<=d<=50 and (d or r==0)
            seq.append((self.states[j],self.states[i],d,f))
            count-=x
            r^=f
            i=j
        result=old[:prefix]+c.reconstruct(seq)
        return goal-1,result


def test(m,cap=50000,lag=0,offset=25,sh=3,scale=1.1,mode=0,links=300,window=45,verbose=False):
    from inspect_routes import get
    from baseline import mem
    r,k,starts,moves=get(m)
    plan=Plan(k,cap,lag,sh,scale,mode)
    before=perf_counter()
    old=list(map(len,r['orders']))
    new=[]
    for z,p,n in zip(starts,moves,old):
        part=0
        for a,b in p[:offset]:
            z,h=step(k,z,a,b)
            part+=h
        value,path=plan.bridge(z,p[offset:],400-offset,n-part,links,window)
        if path:
            d=0
            for a,b in path:
                z,h=step(k,z,a,b);d+=h
            assert d>=value and len(path)<=400-offset,(m,d,value,offset,len(path),part)
            new.append(part+d)
        else:
            new.append(n)
    c=plan.net
    gain=[b-a for a,b in zip(old,new)]
    if verbose:print('arms',plan.arms,'new',new,'old',old,'addr',c.addr.cache_info(),'find',c.find.cache_info(),flush=True)
    timings=plan.geometry,plan.build,plan.policy_time,perf_counter()-before
    print(m,len(plan.states),len(plan.edges),'arms',len(plan.arms),'mean',round(float(np.mean(old)),3),round(float(np.mean(new)),3),'gain',sum(gain),'timing',*[round(x,3) for x in timings],mem(),flush=True)
    return gain


if __name__=='__main__':
    import sys,gc
    cap,lag,offset,sh=map(int,sys.argv[1:5])
    scale=float(sys.argv[5])
    mode=int(sys.argv[6])
    for m in sys.argv[7:]:
        test(int(m),cap,lag,offset,sh,scale,mode)
        gc.collect()


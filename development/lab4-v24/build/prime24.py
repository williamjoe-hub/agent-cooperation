"""Min-time single-worker relay with multiple partially prepared pots and storage."""
from lab24 import *
from dynamics import initial,encode,step
from core import kitchen
from road24 import via,delivery,servelegs,after,feed,stove
import argparse
from functools import lru_cache
from collections import defaultdict
def stores(k,limit=4):
    # Estimate the amount of walking a bundle can save via each visible shelf.
    target=[]
    for c in k.counters:
        a=min(k.link[o,c]for o in k.onions)
        if a>30:continue
        score=max((min(k.link[o,p]for o in k.onions)-k.link[c,p]-a,p)for p in k.pots)
        if score[0]>=-1:
            target.append((score[0],-a,c))
    return tuple(r[-1]for r in sorted(target,reverse=True)[:limit])
def run(k,s,ts,block=-1,bits=4,slots=None,limit=400,track=True):
    slots=slots or stores(k,bits)
    qn=len(slots)
    bins=[[]for _ in range(limit+1)];labels={}
    potential=[(0,0,0)];out={}
    hist=[(-1,None)]
    bins[0].append((s,ts,0,0,0))
    @lru_cache(None)
    def choices(x,mask,j):
        if j>=0:
            dest=k.pots[j]
            d=0
        else:
            dest=slots[-1-j];d=1<<(-1-j)
        opts=[(y,r,mask|d,c)for y,r,c in via(k,block,x,k.onions,dest)]
        if j>=0:
            for b,c in enumerate(slots):
                if mask>>b&1:
                    opts.extend((y,r,mask^(1<<b),c)for y,r,o in via(k,block,x,(c,),dest))
        return opts
    seen=0;accept=0
    for t,states in enumerate(bins):
        for x,timers,mask,served,index in states:
            seen+=1
            code=(x,tuple(max(20,v)for v in timers),mask)
            v1=t+timers[0]if timers[0]<=20 else 0
            v2=t+timers[1]if len(timers)>1 and timers[1]<=20 else 0
            z=labels.get(code)
            if z is not None:
                if any(count>=served and a<=v1 and b<=v2 for count,a,b in z):continue
                labels[code]=[v for v in z if v[0]>served or v[1]<v1 or v[2]<v2]+[(served,v1,v2)]
            else:labels[code]=[(served,v1,v2)]
            accept+=1
            if served not in out:
                out[served]=t,index
            def add(y,dt,st,bag,count,cause):
                if t+dt>limit:return
                idx=len(hist)if track else 0
                if track:hist.append((index,(t+dt,y,cause,count,st,bag)))
                bins[t+dt].append((y,st,bag,count,idx))
            for j,u in enumerate(timers):
                if u>20:
                    for y,route,new,c in choices(x,mask,j):
                        n=len(route)
                        add(y,n,feed(timers,j,n),new,served,(c,k.pots[j]))
                else:
                    for g,r,path in servelegs(k,block,x,j):
                        n=max(len(r),u+1)+len(path)
                        add(g,n,stove(timers,j,23,n),mask,served+1,('plate',k.pots[j],'goal'))
            if mask.bit_count()<3:
                for d,c in enumerate(slots):
                    if mask>>d&1:continue
                    for y,r,new,u in choices(x,mask,-1-d):
                        n=len(r)
                        add(y,n,tuple(after(v,n)for v in timers),new,served,(u,c))
        bins[t]=None
    plan=[]
    if track:
        idx=out[max(out)][1]
        while idx>0:
            idx,info=hist[idx];plan.append(info)
    return dict(total=seen,accepted=accept,bins=len(labels),slots=slots,ends={c:x[0]for c,x in out.items()},trace=plan[::-1])
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('maps',type=int,nargs='+');ap.add_argument('--bits',type=int,default=4);ap.add_argument('--limit',type=int,default=400)
    opt=ap.parse_args()
    for i in opt.maps:
        spec=public()[i]
        o=initial(spec,848606);k=kitchen(o);z=encode(k,o)
        tic=time.perf_counter()
        q=run(k,z[0],z[4],bits=opt.bits,limit=opt.limit)
        save(D/'prime'/f'{i}_{opt.bits}.json',q)
        print(i,round(time.perf_counter()-tic,3),*(q[m]for m in ('total','accepted','slots','ends')),flush=True)


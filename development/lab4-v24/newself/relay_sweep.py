from relay36 import search,realize
from inspect_routes import D,get,step
from screen24 import wait_memory
import time,sys
PRESETS={
 'a':dict(cap=2,width=128,mode=1),
 'b':dict(cap=2,width=128,mode=3),
 'c':dict(cap=1,width=96,mode=1),
 'd':dict(cap=3,width=168,mode=2),
 'e':dict(cap=3,width=224,mode=1),
 'f':dict(cap=2,width=360,mode=3),
 'g':dict(cap=3,width=440,mode=3),
 'h':dict(cap=3,width=120,mode=0),
 'i':dict(cap=3,width=440,mode=0),
 'j':dict(cap=2,width=64,mode=2),
 'k':dict(cap=2,width=48,mode=4),
}
ALL=(2554762,2554824,2554855,3317100,3317162,3317193,3317224,3317255,3317317,3317379)
TARGET=(3317317,3317224,3317193,3317100)
for m in (TARGET if sys.argv[1]=='short'else ALL):
    record,k,zs,moves=get(m)
    old=[len(x)for x in record['orders']]
    n=min(old)+1
    feed=int(zs[0][1]in k.feed)
    for tag in sys.argv[2:]:
        wait_memory()
        t=time.perf_counter()
        schedule,bound,total,trim=search(k,n,0,**PRESETS[tag])
        gains=[];nnew=[]
        first=[]
        if schedule:
            for z,path,orig in zip(zs,moves,old):
                for a,b in path[:2]:z,_=step(k,z,a,b)
                q,est=realize(k,z,feed,schedule,398)
                served=0
                for a,b in q:
                    z,h=step(k,z,a,b);served+=h
                assert est==served,(m,est,served)
                gains.append(max(0,est-orig));nnew.append(est)
                if est>orig:first.append(next(j+2 for j,v in enumerate(q)if v!=path[j+2]))
        print(m,tag,'target',n,'bound',round(float(bound),2),'ok',bool(schedule),'gain',sum(gains),'max',max(nnew,default=0),'first',min(first,default=-1),max(first,default=-1),'opened',total,'trim',trim,'sec',round(time.perf_counter()-t,3),flush=True)


"""Check reachability, horizons, replay consistency of table lookups."""
from bench import *
from calendar24 import *
from graph_probe import first
from cross import transfer
def check(j,cap,stock):
    k,z,h,base=first(j)
    i=0;m=j%3
    t=time.perf_counter()
    G=closure(k,i,m,cap,stock)
    if G is None:return
    ids,arcs,times,policy=G
    build=time.perf_counter()-t
    state=z;total=0;hit=0;left=h
    while left>0:
        path=project(k,i,state,m,left,cap,stock,7,8)
        if path:hit+=len(path)
        else:path=tide24.solve(k,i,state,m,min(left,97),0)
        if not path:break
        for a in path[:left]:
            b=predict(k,state,1,m)
            state,r=step(k,state,a,b)
            left-=1;total+=r
    sample=list(ids.items())[::max(1,len(ids)//25)]
    for u,idx in sample:
        for n in range(1,len(times[idx])):
            eta=int(times[idx,n])
            if eta>400:continue
            route=read_plan(arcs,policy,idx,n,500)
            v=u;score=0
            assert route and len(route)==eta
            for a in route:
                b=predict(k,v,1,m)
                v,r=step(k,v,a,b)
                score+=r
            assert score>=n,(j,u,n,eta,score)
    print(j,FAMS[j%4],cap,stock,base,total,hit,len(ids),len(arcs),len(times[0]),int(z in ids),round(build,3),round(time.perf_counter()-t,3),mem()[-1],len(transfer(k)),[k.link[k.onions[0],p]for p in k.pots],flush=True)
if __name__=='__main__':
    for j in range(*map(int,sys.argv[1].split(':'))):
        for stock in map(int,sys.argv[3].split(',')):
            check(j,int(sys.argv[2]),stock)
        if mem()[-1]>280:purge()

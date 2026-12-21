from probe import *
import oriented as shelves
from transfer8 import realized
def one(job):
    data,settings=job
    k,Z,opt=start(generate(data['family'],data['mapseed']),data['n'],data['env'])
    alt=0;results=[]
    if k.bridge:return
    for mode in settings.modes:
        stamp=time.perf_counter();wins=[];lens=[]
        for z,script,old in zip(Z,data['baseline']['actions'],data['baseline']['orders']):
            for u in script[:settings.time]:z,r=step(k,z,*divmod(u,6))
            q=shelves.propose(k,z,400-settings.time,mode,settings.cap)
            n=realized(k,z,q,400-settings.time,opt)if q else 0
            wins.append(int(n)-old)
            lens.append(len(q))
        speed=time.perf_counter()-stamp
        added=sum(max(0,x)for x in wins)
        if shelves.options(k) and len(shelves.options(k))>mode and shelves.options(k)[mode][2]:
            graph=shelves.graph(k,mode,settings.cap)
            stats=(len(graph[0]),len(graph[1]),len(graph[2])-1)
        else:stats=()
        rec=dict(mode=mode,wins=wins,added=added,stats=stats,elapsed=speed)
        results.append(rec)
        print(data['family'],data['mapseed'],mode,added,wins,stats,round(speed,2),flush=True)
    return dict(mapseed=data['mapseed'],family=data['family'],results=results)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('name');p.add_argument('--base',default='pilot')
    p.add_argument('--time',type=int,default=7);p.add_argument('--modes',type=int,nargs='+',default=[0])
    p.add_argument('--cap',type=int,default=23000)
    p.add_argument('--workers',type=int,default=4)
    c=p.parse_args()
    baseline=read(c.base+'.json')
    with ProcessPoolExecutor(c.workers)as pool:rows=[r for r in pool.map(one,[(r,c)for r in baseline['rows']])if r]
    save(c.name+'.json',dict(config=vars(c),rows=rows))

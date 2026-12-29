from kit24 import *
from labor24 import *
def test(f,i,width=25):
    q=prev(f,i%6 if i<6 else i-6,i<6)
    k=kitchen(initial(q['layout'],0))
    start=time.perf_counter()
    locations=[next(s for s,d in k.dist[p].items()if d==1)for p in (k.onions[0],k.goals[0])]
    trials=[None,*split(k)]
    results=[]
    for regions in trials:
        if regions and any(all(not any(s//4 in area and d==1 for s,d in k.dist[p].items())for area in regions)for p in (*k.onions,*k.goals,*k.plates)):continue
        model=Labor(k,regions)
        if regions:
            locations=[]
            for i0,area in enumerate(regions):
                seeds=[min((d,s)for s,d in k.dist[p].items()if s//4 in area)for p in (k.onions[0],*k.pots)]
                locations.append(min(seeds)[1])
        z=(*locations,1,1,(23,23),())
        (n,tm),path=model.run(z,width=width)
        true=sum(r[3]for r in replay(k,z,path))
        results.append((n,true,-tm))
    print(f,i,round(sum(q['new'])/len(q['new']),2),results,round(time.perf_counter()-start,3),flush=True)
if __name__=='__main__':
    for f in sys.argv[1:]:
        for i in range(6):test(f,i)

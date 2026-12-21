"""Replay alternative proposals on previously saved development schedules."""
from probe import *
from joint11 import Team
from transfer8 import eligible
def evaluate(row):
    family=row['family']; mapseed=row['mapseed']
    k,Z,opt=start(generate(family,mapseed),row['n'],row['env'])
    if not eligible(k)or family=='open':return
    agents=[Team(opt)for _ in Z]
    gaps=[];dur=[];wins=[]
    for a,p in zip(agents,row['baseline']['actions']):
        a.actions=tuple(divmod(x,6) for x in p)
        a.start=0;a.k=k;a.enabled=True
    for t in range(12):
        stamp=time.perf_counter()
        for i,(a,z)in enumerate(zip(agents,Z)):
            pair=a.pair(decode(k,z,t)) if t>=7 else a.actions[t]
            Z[i],_ =step(k,z,*pair)
        dur.append(time.perf_counter()-stamp)
        if t in (7,9,11):
            x=[0]*len(Z)
            for i,(a,z,n) in enumerate(zip(agents,Z,row['baseline']['orders'])):
                from transfer8 import realized
                x[i]=realized(k,z,a.actions[t+1:],399-t,opt)-n
            assert min(x)>=0
            gaps.append(x)
    print(family,mapseed,[sum(x)for x in gaps],round(max(dur),3),flush=True)
    return dict(family=family,mapseed=mapseed,changes=gaps,speed=dur)
if __name__=='__main__':
    inputs=read('pilot.json')['rows']+read('second.json')['rows']
    with ProcessPoolExecutor(4)as pool:rows=[r for r in pool.map(evaluate,inputs)if r]
    save('screen.json',dict(module=sha(D/'joint11.py'),rows=rows))

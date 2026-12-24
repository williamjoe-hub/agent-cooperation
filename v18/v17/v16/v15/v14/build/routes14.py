from lab14 import *
sys.path.insert(0,str(R/"base"))
from core import kitchen,choose
from dynamics import step,initial,encode,decode
from transfer8 import realized
from replan14 import upgrade
from submission import Agent,Episode
import argparse
def run(job):
    f,s,n=job
    start=time.perf_counter()
    data=generate(f,s)
    ag=Agent(R/'base')
    ag.reset([1],0)
    sessions=[]
    for j in range(n):
        o=initial(data,s*100+j)
        if j%2:o['players'].reverse()
        e=Episode(ag,o)
        k=e.k
        z=encode(k,o)
        sessions.append((e,z))
    for t in range(15):
        for j,(e,z) in enumerate(sessions):
            e.act(decode(k,z,t))
            sessions[j]=(e,e.expected)
    counts=[];cost=[]
    for m in [-1,3,4,5]:
        tic=time.perf_counter()
        v=[]
        for e,z in sessions:
            old=e.team.actions[15:]
            route=old if m<0 else upgrade(k,z,385,e.option,old,m)
            v.append(realized(k,z,route,385,e.option))
        counts.append(v)
        cost.append(time.perf_counter()-tic)
    v=np.asarray(counts)
    print(data['id'],v[0].sum(),(v-v[0]).sum(1),np.round(cost,3),flush=True)
    row=dict(name=data['id'],seconds=cost,counts=counts,elapsed=time.perf_counter()-start)
    save(D/'tmp'/('face-'+data['id']+'.json'),row)
    return row
if __name__=='__main__':
    (D/'tmp').mkdir(exist_ok=True)
    jobs=[(f,s,8)for s in range(580115,580123)for f in ('ring','multiroom','bottleneck','open')]
    with ProcessPoolExecutor(6)as pool:rows=list(pool.map(run,jobs))
    save(D/'routes.json',dict(rows=rows,sha=sha(D/'replan14.py')))


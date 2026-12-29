"""Local integration tests with two independently acting cooks and paired V20-R continuation."""
from pathlib import Path
import os,sys,time,json
for a in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[a]='1'
from concurrent.futures import ProcessPoolExecutor
D=Path(__file__).resolve().parent
S=D.parent/'src'
sys.path.insert(1,str(S))
import submission
from arena.maps import generate
from core import kitchen
from dynamics import step,encode,decode,initial
from transfer8 import realized
import team21
submission.Team=team21.Team
def run(job):
    family,seed,origin=job
    spec=generate(family,seed)
    seeds=list(range(origin,origin+16))
    obs=[initial(spec,s)for s in seeds]
    for o in obs[1::2]:o['players'].reverse()
    k=kitchen(obs[0]);agents=[submission.Agent(S),submission.Agent(S)]
    for i,a in enumerate(agents):a.reset(seeds,i)
    z=[encode(k,o)for o in obs];counts=[0]*len(obs);times=[]
    for t in range(400):
        if t==1 and family=='handoff':
            # Reproduce original t=1 scheduler by disabling only the extra stage.
            snapshots=[]
            base=team21.pipeline
            def probe(k,z,path,opt):
                snapshots.append(realized(k,z,path,399,opt))
                return base(k,z,path,opt)
            team21.pipeline=probe
        if t==24 and family!='handoff':
            older=[counts[j]+realized(k,z[j],e.team.actions[t:],400-t,e.option)for j,e in enumerate(agents[0].sessions)]
        st=time.perf_counter()
        x=agents[0].act_batch(obs)
        times.append(time.perf_counter()-st)
        if t==1 and family=='handoff':
            team21.pipeline=base;older=snapshots
        y=agents[1].act_batch(obs)
        for j in range(len(obs)):
            z[j],d=step(k,z[j],x[j],y[j])
            counts[j]+=d
            obs[j]=decode(k,z[j],t+1)
            assert all(a.sessions[j].active and a.sessions[j].expected==z[j]for a in agents)
    assert len(older)==16 and all(b>=a for a,b in zip(older,counts))
    result=dict(family=family,seed=seed,origin=origin,v20=older,v21=counts,delta=sum(counts)-sum(older),time1=times[1],time24=times[24],max=max(times))
    print(family,seed,sum(older),sum(counts),round(times[1],2),round(times[24],2),flush=True)
    return result
if __name__=='__main__':
    jobs=[('handoff',s,791203)for s in range(9716101,9716141)]
    if 'blind' in sys.argv:jobs=[('handoff',s,914417)for s in range(9716201,9716241)]+[(f,s,251118) for f in ('multiroom','bottleneck')for s in range(9716201,9716206)]
    if 'walls' in sys.argv:jobs=[(f,s,821232)for f in ('multiroom','bottleneck')for s in range(9716101,9716110)]
    with ProcessPoolExecutor(3)as ex:res=list(ex.map(run,jobs))
    (D/('audit-'+sys.argv[1]+'.json')).write_text(json.dumps(res,indent=1))
    print('gain',sum(x['delta']for x in res))


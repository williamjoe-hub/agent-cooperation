import sys,os
from pathlib import Path
here=Path(__file__).resolve().parent
P=here.parents[1]/'lab4-v19'
sys.path[:0]=[str(P/'src'),str(P/'build')]
import submission
assert Path(submission.__file__).parent==P/'src'
from agents19 import *
import pickle
from functools import lru_cache
@lru_cache(1)
def own():
    return Agent(P/'src')
def run(job):
    tag,m,name,n,s=job
    path=here/tag/f'{m}_{name}.pickle'
    if path.exists():return
    spec=layout(m)
    k=kitchen(initial(spec,1))
    a=own()
    st=time.perf_counter()
    traces=[]
    scores=[]
    starts=[s+j+sum(map(ord,name))*53 for j in range(n)]
    for i in (0,1):
        a.reset([v+i+101 for v in starts],i)
        b=actor(name,m,[v+102-i for v in starts],1-i)
        obs=[initial(spec,u)for u in starts]
        for o in obs[1::2]:o['players'].reverse()
        z=[encode(k,o)for o in obs]
        traces.extend([[]for o in obs])
        scores.extend([0]*n)
        for t in range(400):
            us=a.act_batch(obs);vs=b.act_batch(obs)
            for j,x in enumerate(z):
                u,v=us[j],vs[j]
                y,r=step(k,x,*((v,u)if i else (u,v)))
                z[j]=y;obs[j]=decode(k,y,t+1)
                traces[i*n+j].append((x,u,v,r,a.sessions[j].active))
                scores[i*n+j]+=r
    path.write_bytes(pickle.dumps([spec,starts,traces,scores]))
    print(m,name,scores,round(time.perf_counter()-st,2),flush=True)
def jobs(n,s):
    for m in ('9','7'):
        for name in ['pg'+str(j)for j in range(7)]+['last'+str(j)for j in range(11 if m=='9' else 7)]+['oak','drift','steel','lilac','weave']:
            yield m,name,n,s
    for j in range(24):
        yield 'm'+str(664213+j), ('oak','drift','steel','moss','lilac','weave','pilot','indigo')[j%8], max(n//2,1),s
    for j in range(10):
        yield 'b'+str(664213+j), ('oak','drift','steel','moss','lilac','weave','pilot','indigo')[j%8], max(n//2,1),s
if __name__=='__main__':
    tag=sys.argv[1]
    (here/tag).mkdir(exist_ok=True)
    with ProcessPoolExecutor(3)as pool:
        list(pool.map(run,[(tag,*u)for u in jobs(int(sys.argv[2]),int(sys.argv[3]))]))

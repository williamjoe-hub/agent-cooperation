from pathlib import Path
import sys,time,os,json,pickle,zlib
D=Path(__file__).resolve().parent
S=D.parent/'base' if (D.parent/'base/submission.py').exists() else D.parents[1]/'lab4-v19/src'
sys.path.insert(1,str(S))
from concurrent.futures import ProcessPoolExecutor
from dynamics import initial,step,decode,encode
from core import kitchen
sys.path.append(str(D.parent/'src'));sys.path.append(str(D.parents[1]/'lab4-v19/src'))
from arena.maps import generate
import submission
import team21
from transfer8 import realized
def collect(task):
    fname,family,seed,origin,n=task
    layout=generate(family,seed)
    obs=[initial(layout,origin+j)for j in range(n)]
    for o in obs[1::2]:o['players'].reverse()
    k=kitchen(obs[0])
    submission.Team=team21.Team
    agent=submission.Agent(S)
    agent.reset(list(range(origin,origin+n)),0)
    z=[encode(k,o)for o in obs]
    old=[];ts=[];counts=[0]*n
    for t in range(25):
        if t==23:
            old=[counts[j]+realized(k,z[j],e.team.actions[t:],400-t,e.option)for j,e in enumerate(agent.sessions)]
        st=time.perf_counter()
        agent.act_batch(obs)
        ts.append(time.perf_counter()-st)
        for j,e in enumerate(agent.sessions):
            z[j]=e.expected

            obs[j]=decode(k,z[j],t+1)
    sample=[(z[j],tuple(map(tuple,e.team.actions[25:])),e.option)for j,e in enumerate(agent.sessions)]
    score=[realized(k,u,p,375,o) for u,p,o in sample]
    out=dict(typ=family,seed=seed,origin=origin,layout=layout,old=old,new=score,ts=ts,sample=sample)
    with (D/'cache'/(fname+'.bin')).open('wb')as f:f.write(zlib.compress(pickle.dumps(out),1))
    print(fname,sum(old),sum(score),round(sum(ts),2),round(max(ts),2),flush=True)
if __name__=='__main__':
    (D/'cache').mkdir(exist_ok=True)
    jobs=[]
    for group,b,n,m in [('dev',3174142,8,6),('holdout',3174170,10,8)]:
        for j in range(m):
            for f in ('multiroom','bottleneck','ring','open'):jobs.append((f'{group}-{f}-{j}',f,b+j,b+50000,n))
    with ProcessPoolExecutor(3)as ex:list(ex.map(collect,jobs))



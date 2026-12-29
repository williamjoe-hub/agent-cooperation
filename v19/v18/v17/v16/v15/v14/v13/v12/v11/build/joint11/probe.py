"""Development-only diagnostics on generated layouts."""
from pathlib import Path
import os,sys,json,time,argparse,hashlib
from concurrent.futures import ProcessPoolExecutor
for var in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[var]='1'
D=Path(__file__).resolve().parent
R=D.parents[1]
sys.path.extend((str(R/'base'),str(R/'src')))
from arena.maps import generate,FAMILIES
import numpy as np
from core import kitchen,choose
from dynamics import encode,decode,initial,step
from transpose10 import Team as Base
from functools import lru_cache

def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def read(file):return json.loads((D/file).read_bytes())
def save(file,records):(D/file).write_text(json.dumps(records,indent=1))
def start(m,n,seed):
    obs=[initial(m,seed+i)for i in range(n)]
    for o in obs[1::2]:o['players'].reverse()
    k=kitchen(obs[0])
    with np.load(R/'base/model.npz')as model:opt=int(choose(k.vector,dict(model)))
    return k,[encode(k,o)for o in obs],opt

def joint(cls,k,states,opt):
    teams=[cls(opt)for z in states];states=list(states)
    acts=[[]for _ in states];times=[[]for _ in states]
    cost=[]
    for t in range(400):
        o=[decode(k,z,t)for z in states]
        stamp=time.perf_counter()
        pairs=[a.pair(view)for a,view in zip(teams,o)]
        cost.append(time.perf_counter()-stamp)
        for i,(a,b)in enumerate(pairs):
            states[i],r=step(k,states[i],a,b)
            acts[i].append(6*a+b)
            times[i].extend([t+1]*r)
    return dict(times=times,actions=acts,cost=cost,orders=[len(v) for v in times])

def one(arg):
    family,mapseed,env,n=arg
    m=generate(family,mapseed)
    k,Z,opt=start(m,n,env)
    record=joint(Base,k,Z,opt)
    rows=[]
    for z,p in zip(Z,record['actions']):
        waits=blocked=load=swap=carry=ready=0
        pots=[0,0]
        prev=[0,0];poses=list(z[:2]);slack=[0,0];trips=[0,0]
        for t,cmd in enumerate(p):
            a,b=divmod(cmd,6)
            nextz,d=step(k,z,a,b)
            waits+=(a==4)+(b==4)
            ready+=sum(v==0 for v in z[4])
            for i,c in enumerate((a,b)):
                blocked+=nextz[i]!=k.moves[z[i]][c]
                carry+=z[2+i]!=1
                if nextz[2+i]!=z[2+i]:
                    pos=z[i]//4+(-k.w,k.w,1,-1)[z[i]%4]
                    if pos in k.pots and z[2+i]==5:pots[k.pots.index(pos)]+=1
                    load+=pos in k.onions
                    swap+=pos in k.counters
                    slack[i]+=t+1-prev[i]-k.dist[pos][poses[i]]
                    prev[i]=t+1;poses[i]=nextz[i];trips[i]+=1
            z=nextz
        rows.append(dict(waits=waits,ready=ready,swaps=swap,pots=pots,slack=slack,trips=trips,carry=carry,
                         blocked=blocked,load=load,end=z[2:]))
    print(m['id'],[len(p)for p in record['times']],rows[0]['pots'],rows[0]['slack'],rows[0]['swaps'],round(max(record['cost']),2),flush=True)
    return dict(family=family,mapseed=mapseed,env=env,n=n,grid=m['grid'],stats=rows,baseline=record)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('name');p.add_argument('--n',type=int,default=4)
    p.add_argument('--maps',type=int,default=5);p.add_argument('--workers',type=int,default=4)
    p.add_argument('--seed',type=int,default=8234081);p.add_argument('--env',type=int,default=1826002)
    c=p.parse_args()
    jobs=[(f,c.seed+i*5+j,c.env+i*1000+j*100,c.n)for i in range(c.maps)for j,f in enumerate(FAMILIES)]
    with ProcessPoolExecutor(c.workers)as pool:rows=list(pool.map(one,jobs))
    save(c.name+'.json',dict(base=sha(R/'base/oj.zip'),rows=rows))

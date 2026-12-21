from pathlib import Path
import sys,json,time,argparse,os
for k in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS']:os.environ[k]='1'
D=Path(__file__).resolve().parent; R=D.parents[1]; B=R/'base'
V6=next(p for p in (R/'v6',R/'v7/v6',R.parent/'lab4-v7/v6',R.parent/'lab4-v6') if (p/'src/dynamics.py').is_file())
sys.path[:0]=[str(B),str(V6/'src'),str(V6/'build/zoo6')]
import numpy as np
import submission
from partner6 import Partner
from core import kitchen
from dynamics import encode,decode,initial,step
from arena.maps import generate,FAMILIES
from concurrent.futures import ProcessPoolExecutor,as_completed
from functools import lru_cache
@lru_cache(None)
def load():return submission.Agent(B)
@lru_cache(None)
def peer(p):
    if p=='neural':
        from neural_partner import Neural,DATA,WEIGHTS
        return Neural(DATA/WEIGHTS,0.98,0.06)
    return Partner(p)
def run(job):
    family,g,name,i,N,mode,seed=job
    spec=generate(family,g)
    base=load();mate=peer(name)
    seeds=[seed+g*1000+s for s in range(N)]
    base.reset([v+201+i for v in seeds],i)
    mate.reset([v+202-i for v in seeds],1-i)
    os=[initial(spec,s) for s in seeds]
    for o in os[1::2]:o['players'].reverse()
    k=kitchen(os[0]);zs=[encode(k,o) for o in os]
    scores=[0]*N
    flags=[[0]*15 for _ in scores]
    timer=time.perf_counter()
    if True:
        import generated as gen
        gen.setup(mode)
    for t in range(400):
        ac=base.act_batch(os)
        bc=mate.act_batch(os)
        if i:ac,bc=bc,ac
        for j in range(N):
            z=zs[j]
            zs[j],r=step(k,z,ac[j],bc[j])
            scores[j]+=r
            os[j]=decode(k,zs[j],t+1)
            a=base.sessions[j];resp=a.response;alt=resp.generic
            ff=flags[j]
            ff[0]+=a.active;ff[1]+=resp.special;ff[2]+=max(0, int(z==zs[j]));ff[3]+=int(z[i]==zs[j][i]);ff[4]+=int(z[1-i]==zs[j][1-i])
            ff[5]+=int(z[2+i]==3 and zs[j][2+i]==1)
            ff[6]+=int(z[3-i]==3 and zs[j][3-i]==1)
            ff[7]+=int(z[2+i]==9 and zs[j][2+i]==1)
            ff[8]+=int(z[3-i]==9 and zs[j][3-i]==1)
            ff[9]+=int(alt.mode==6);ff[10]+=int(alt.mode==7)
            ff[11]+=alt.error;ff[12]+=min(resp.scores)/max(1,resp.acc)
            ff[13]+=int(z[2+i]==5);ff[14]+=int(z[3-i]==5)
    return dict(family=family,g=g,name=name,i=i,N=N,mode=mode,seed=seed,scores=scores,flags=flags,secs=time.perf_counter()-timer)
def main():
    p=argparse.ArgumentParser()
    p.add_argument('label')
    p.add_argument('--families',nargs='+',default=list(FAMILIES))
    p.add_argument('--names',nargs='+',default=['team','rush'])
    p.add_argument('--modes',nargs='+',default=['base'])
    p.add_argument('--first',type=int,default=86200)
    p.add_argument('--count',type=int,default=2)
    p.add_argument('--n',type=int,default=2)
    p.add_argument('--seed',type=int,default=140000)
    p.add_argument('--workers',type=int,default=4)
    a=p.parse_args()
    jobs=[(family,g,name,i,a.n,mode,a.seed) for g in range(a.first,a.first+a.count) for family in a.families for name in a.names for i in (0,1) for mode in a.modes]
    start=time.perf_counter()
    with (D/(a.label+'.jsonl')).open('w') as out,ProcessPoolExecutor(a.workers) as pool:
        seq=[pool.submit(run,j) for j in jobs]
        for t,f in enumerate(as_completed(seq)):
            res=f.result()
            print(json.dumps(res),file=out,flush=True)
            print(t+1,len(seq),res['family'],res['g'],res['name'],res['i'],res['mode'],res['scores'],round(res['secs'],2),round(time.perf_counter()-start,2),flush=True)
if __name__=='__main__':main()


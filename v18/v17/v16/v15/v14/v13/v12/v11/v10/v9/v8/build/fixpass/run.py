from pathlib import Path
import sys,os,json,time,functools
from concurrent.futures import ProcessPoolExecutor,as_completed
D=Path(__file__).resolve().parent;R=D.parents[1]; S=R/'src'; V=next(p for p in (R/'v6',R/'v7/v6',R.parent/'lab4-v7/v6') if (p/'src/dynamics.py').exists())
sys.path[:0]=[str(S),str(V/'src'),str(V/'build/zoo6')]
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import submission,corridor,passage8
from core import kitchen
from dynamics import initial,step,encode,decode
from arena.maps import generate
from partner6 import Partner
from neural_partner import Neural,DATA,WEIGHTS
import numpy as np
prior_guard=corridor.difficult;old=corridor.guard; plan=passage8.propose
@functools.lru_cache(None)
def player():return submission.Agent(S)
@functools.lru_cache(None)
def partner(p):return Neural(DATA/WEIGHTS,.98,.06) if p=='neural' else Partner(p)
def run(job):
    mode,spec,obs,seeds,my,p,i,prior=job
    n=len(obs)
    logs={}
    def override(a,z,b):
        v=old(a,z,b)
        if v!=b:
            logs.setdefault(a,[]).append([a.generic.n,z,b,v,round(a.generic.error,3),a.generic.wait])
        return v
    def roll(a,z,r):
        res=plan(a,z,r)
        if res is not None:
            logs.setdefault(a,[]).append([a.generic.n,z,'path',res,round(a.generic.error,3),a.generic.wait])
        return res
    corridor.difficult=prior_guard;corridor.guard=override;passage8.propose=roll
    if mode=='noGuard':corridor.guard=lambda a,z,b:b
    if mode=='noSolo':passage8.propose=lambda a,z,r:None
    if mode not in ('src','noGuard','noSolo'):
        import adjust
        adjust.install(mode,corridor,passage8,old,plan)
    base=player();mate=partner(p)
    base.reset(my,i);mate.reset(seeds,1-i)
    k=kitchen(obs[0]);zs=[encode(k,o) for o in obs];scores=[0]*n
    t0=time.perf_counter()
    for t in range(400):
        ac=base.act_batch(obs);bc=mate.act_batch(obs)
        if i:ac,bc=bc,ac
        for j in range(n):
            zs[j],r=step(k,zs[j],ac[j],bc[j]);scores[j]+=r
            obs[j]=decode(k,zs[j],t+1)
    effects=[logs.get(s.response,[]) for s in base.sessions]
    return dict(mode=mode,g=spec['id'],peer=p,i=i,elapsed=time.perf_counter()-t0,scores=scores,prior=prior,change=sum(scores)-sum(prior),events=[l[:3] for l in effects],counts=[(sum(e[2]=='path' for e in l),sum(e[2]!='path' for e in l)) for l in effects])
def cases(name,modes):
    if name=='prior':
        data=json.loads((R/'logs/src-prior.json').read_bytes());spec=next(m for m in data['maps'] if m['id']=='multiroom-64402')
        done=None
        for r in data['rows']:
            if r['map']!=spec['id'] or r['role']==-1:continue
            if done is None:
                from arena.engine import Engine
                done=Engine(spec).reset(r)
            i=r['role']
            for m in modes:yield m,spec,done,r['seeds'+str(1-i)],r['seeds'+str(i)],r['partner'],i,r['orders']
    else:
        rows=json.loads((D.parent/'gener8/trials.json').read_bytes())[name]
        for r in rows:
            if r['mode']!='base':continue
            n=r['N']; g=r['g'];spec=generate('multiroom',g);i=r['i']
            seeds=[r['seed']+g*1000+j for j in range(n)]
            obs=[initial(spec,v) for v in seeds]
            for o in obs[1::2]:o['players'].reverse()
            for m in modes:yield m,spec,obs,[s+202-i for s in seeds],[s+201+i for s in seeds],r['name'],i,r['scores']
def main(label,name,*modes):
    tic=time.perf_counter()
    jobs=list(cases(name,modes))
    with ProcessPoolExecutor(3) as pool,(D/(label+'.jsonl')).open('w') as f:
        seq=[pool.submit(run,j) for j in jobs]
        for k,u in enumerate(as_completed(seq)):
            d=u.result();print(json.dumps(d),file=f,flush=True)
            print(k+1,len(seq),d['mode'],d['peer'],d['i'],d['change'],round(time.perf_counter()-tic,2),flush=True)
if __name__=='__main__':main(*sys.argv[1:])

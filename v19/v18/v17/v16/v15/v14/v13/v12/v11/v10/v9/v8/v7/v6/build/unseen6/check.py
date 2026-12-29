"""Additional compact transfer check with a fresh, noisier direct-action clone.
Run python -E -B build/unseen6/check.py all from the root. Both policies are fixed.
"""
from pathlib import Path
import sys,os,time,json,subprocess,hashlib
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):os.environ[k]='1'
D=Path(__file__).resolve().parent
R=D.parents[1]
version=sys.argv[1] if len(sys.argv)>1 else "all"
src=(R/"v5" if version=="v5" else R)/"src"
sys.path.insert(0,str(src))
from neural_partner import gather,fit,Neural,sha
from dynamics import initial,decode,encode,step
from core import kitchen
from arena.maps import generate,FAMILIES
from submission import Agent
import numpy as np
seed=526290
temp=1.03
noise=.06
w=D/"fresh.npz"
maps=json.loads((R/"public-maps.json").read_bytes())
def train():
    t=time.perf_counter()
    with ProcessPoolExecutor(5) as pool:
        data=list(pool.map(gather,[(i,m,16,seed) for i,m in enumerate(maps)]))
    x=np.concatenate([p[0] for p in data])
    y=np.concatenate([p[1] for p in data])
    weights,trace=fit(x,y,seed,14)
    np.savez(w,**{f'w{i}':a for i,a in enumerate(weights)})
    rec=dict(seed=seed,epochs=14,examples=len(y),episodes=[u for p in data for u in p[2]],seconds=time.perf_counter()-t,trace=trace,sha=sha(w))
    (D/'training.json').write_text(json.dumps(rec,indent=2))
@lru_cache(None)
def players():return Agent(src),Neural(w,temp,noise)
def run(job):
    i,m,role=job
    a,b=players()
    n=6
    seeds=[9110000+i*1000+j for j in range(n)]
    a.reset([v+101+role for v in seeds],role)
    b.reset([v+102-role for v in seeds],1-role)
    os=[initial(m,s) for s in seeds]
    for o in os[1::2]:o['players'].reverse()
    k=kitchen(os[0])
    states=[encode(k,o) for o in os]
    scores=[0]*n
    for t in range(400):
        ac,bc=a.act_batch(os),b.act_batch(os)
        if role:ac,bc=bc,ac
        for j in range(n):
            states[j],r=step(k,states[j],ac[j],bc[j])
            scores[j]+=r
            os[j]=decode(k,states[j],t+1)
    return dict(map=m['id'],family=m['family'],split='public' if i<10 else 'new',role=role,seeds=seeds,orders=scores)
def test():
    assert all(sha(R/'v5/src'/n)==sha(R/'src'/n) for n in ('neural_partner.py','core.py','dynamics.py'))
    cfg=dict(line.split() for line in (src.parent/'logs/manifest.txt').read_text(encoding='utf-8-sig').splitlines())
    archive=cfg.pop('oj.zip')
    assert all(sha(src/n)==d for n,d in cfg.items())
    assert json.loads((D/'training.json').read_bytes())['sha']==sha(w)
    full=maps+[generate(f,s) for s in range(91701,91705) for f in FAMILIES]
    assert len({tuple(g['grid']) for g in full})==len(full)
    t=time.perf_counter()
    with ProcessPoolExecutor(11) as pool:
        res=list(pool.map(run,[(i,m,r) for i,m in reversed(list(enumerate(full))) for r in (0,1)]))
    rec=dict(version=version,zip_sha=archive,model=sha(w),temperature=temp,noise=noise,maps=full,rows=res,seconds=time.perf_counter()-t)
    (D/(version+'.json')).write_text(json.dumps(rec,separators=(',',':')))
    print(version,rec['seconds'],flush=True)
def report():
    x,y=[json.loads((D/(u+'.json')).read_bytes()) for u in ('v5','v6')]
    for k in ('model','temperature','noise','maps'):assert x[k]==y[k]
    out={}
    for label in ['all','public','new',*FAMILIES,'role0','role1']:
        pairs=[]
        for u,v in zip(x['rows'],y['rows'],strict=True):
            assert all(u[p]==v[p] for p in ('map','family','role','seeds','split'))
            if label in ('all',u['split'],u['family'],'role'+str(u['role'])):
                pairs.extend(zip(u['orders'],v['orders'],strict=True))
        a,b=np.array(pairs).T
        d=b-a
        out[label]=dict(pairs=len(d),v5=float(a.mean()),v6=float(b.mean()),net=int(d.sum()),wins=int((d>0).sum()),losses=int((d<0).sum()),zero5=int((a==0).sum()),zero6=int((b==0).sum()))
        print(label,out[label])
    (D/'summary.json').write_text(json.dumps(out,indent=2))
if __name__=='__main__':
    if version=='all':
        train()
        for v in ('v5','v6'):subprocess.run([sys.executable,'-E','-B',str(Path(__file__)),v],check=True)
        report()
    elif version in ('v5','v6'):test()
    elif version=='report':report()
    else:raise ValueError(version)


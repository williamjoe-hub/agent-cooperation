"""Run isolated 16-episode JAX batches on exactly the V6 test conditions."""
import os,sys,time,platform,argparse
from pathlib import Path
from importlib.metadata import version
import multiprocessing as mp
from zipfile import ZipFile
from hashlib import sha256
for k in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):os.environ[k]="1"
R=Path(__file__).resolve().parents[1]
V=R/'v6'
S=R/'src'
sys.path.insert(0,str(V/'src'))
import zoo_eval as z
import heldout as h
import benchmark as b
import evaluate as ev
from arena.common import read_json,write_json,digest
import numpy as np
def check():
    data=z.freeze(S)
    with ZipFile(R/'oj.zip') as f:
        assert sorted(f.namelist())==sorted(data['agent'])
        for name,hash in data['agent'].items():assert sha256(f.read(name)).hexdigest()==hash
    return data
def worker(args):
    name,i,m,finger=args
    st=time.perf_counter()
    assert z.freeze(S)==finger
    if name=='zoo':
        _,rows=z.run((i,m,S,finger))
    elif name=='neural':
        _,rows=h.trial((i,m,S,h.fingerprint(S)))
    else:
        sys.path.insert(0,str(S))
        b.SRC=S
        b.manifest=lambda:sorted(finger['agent'])
        _,run=b.run_one((i,m,'final',16,b.snapshot()))
        rows=run['rows']
    assert z.freeze(S)==finger
    assert Path(sys.modules['submission'].__file__).resolve()==S/'submission.py'
    return name,i,dict(rows=rows,wall=time.perf_counter()-st)
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--workers',type=int,default=12)
    ap.add_argument('--panels',nargs='+',default=['zoo','neural','rules'])
    args=ap.parse_args()
    started=time.perf_counter()
    cfg=check()
    archive=ev.sha(R/'oj.zip')
    run={n:version(n) for n in ("numpy","jax","jaxlib","jaxmarl","flax")}
    run['python']=platform.python_version()
    tests={'rules':ev.maps_for('final'),'neural':ev.maps_for('quick'),'zoo':z.plan()}
    inputs={p.name:ev.sha(p) for p in [V/'src/benchmark.py',Path(__file__)]}
    cache=R/'build'/'cache7'/digest([cfg,archive,run,inputs,tests])[:20]
    cache.mkdir(parents=True,exist_ok=True)
    jobs=[];records={}
    for name in args.panels:
        for i,m in enumerate(tests[name]):
            path=cache/f'{name}{i}.json'
            if path.exists():
                raw=read_json(path)
                assert digest(raw['data'])==raw['sha']
                records[name,i]=raw['data']
            else:jobs.append((name,i,m,cfg))
    # Give slow new layouts a head start so they are not the only jobs left.
    jobs.sort(key=lambda x: (-{'multiroom':4,'bottleneck':3,'ring':2}.get(x[2]['family'],1),x[0]!='zoo',-x[1]))
    count=len(records)
    if jobs:
        with mp.get_context('spawn').Pool(args.workers,maxtasksperchild=1) as pool:
            for name,i,d in pool.imap_unordered(worker,jobs,chunksize=1):
                write_json(cache/f'{name}{i}.json',dict(sha=digest(d),data=d))
                records[name,i]=d
                print(len(records),name,tests[name][i]['id'],round(time.perf_counter()-started,1),flush=True)
    assert cfg==check() and archive==ev.sha(R/'oj.zip')
    wall=time.perf_counter()-started
    for name in args.panels:
        maps=tests[name]
        rows=sum([records[name,i]['rows'] for i in range(len(maps))],[])
        data=dict(suite='final',version='v7',episodes=16,horizon=400,seconds=wall,wall_seconds=wall,
                  workers=args.workers,cached=count,archive=archive,hashes=cfg,simulator=run,maps=maps,
                  evaluator=inputs,rows=rows,job_seconds=[records[name,i]['wall'] for i in range(len(maps))])
        write_json(R/'logs'/f'{name}7.json',data)
        print(name,len(rows),wall,flush=True)
if __name__=='__main__':main()


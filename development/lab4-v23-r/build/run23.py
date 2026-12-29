"""Paired JAX evaluations from clean ZIP extractions. One process per kitchen."""
from lab23 import *
from tempfile import TemporaryDirectory
import argparse,multiprocessing as mp
def one(arg):
    src,suite,idx,m,sig=arg
    sys.path.insert(0,str(src))
    from arena.engine import Engine
    from submission import Agent
    import evaluate as ev
    assert Path(sys.modules['submission'].__file__).resolve().parent==src
    start=time.perf_counter()
    def actor(row,side):
        mine=row["role"] in (-1,side)
        t=time.perf_counter()
        if mine:a=Agent(src)
        elif suite=='rules':
            import benchmark as b
            return b.make_actor(row,side)
        else:a=peer(row['partner'])
        a.reset(row[f"seeds{side}"].copy(),side)
        if mine:row['init_seconds']=max(row.get('init_seconds',0),time.perf_counter()-t)
        return a.act_batch
    ev.make_actor=actor
    names=dict(fresh=['amber','opal','slate'] if idx<10 else ['opal','slate'],mix=['balanced','patient','glow'] if idx<10 else ['balanced','delivery'],rules=['balanced','delivery','patient'])[suite]
    cfg=ev.seed_config(dict(fresh=1380707,mix=1381531,rules=0)[suite]+idx,m)
    rows=[dict(map=m['id'],family=m['family'],split=m['split'],policy='final',partner=name,role=role,**cfg)
          for name,role in [('self',-1)]+[(n,i) for n in names for i in (0,1)]]
    ev.rollout(Engine(m),rows)
    return dict(sig=sig,idx=idx,rows=rows,seconds=time.perf_counter()-start)
def run(which,suite,w):
    design=read(D/'design.json')
    assert design['training']==sha(D/'lab23.py')
    assert all(sha(D/(k+'.npz'))==v for k,v in design['partners'].items())
    src=R/which
    archive=src/'oj.zip' if which=='base' else src.parent/'oj.zip'
    assert freeze(src)==sha(archive)
    if which=='base':assert sha(archive)==design['base']
    if suite=='fresh':maps=design['maps']
    elif suite=='mix':maps=public()+[dict(generate(f,s),split='new') for f in FAMILIES for s in (7353173,7353174)]
    else:maps=read(V.parent/'logs/rules7.json')['maps']
    fingerprint=dict(archive=sha(archive),design=sha(D/'design.json'),script=sha(Path(__file__)),suite=suite,partners=sha(Z/'partner6.py'),arena=sha(R/'src/arena/engine.py'),eval=sha(V/'src/evaluate.py'))
    sig=hashlib.sha256(str(fingerprint).encode()).hexdigest()
    cache=D/'cache'/sig[:20]
    cache.mkdir(exist_ok=True,parents=True)
    done={i:read(cache/f'{i}.json') for i in range(20) if (cache/f'{i}.json').exists()}
    prior=len(done)
    start=time.perf_counter()
    with TemporaryDirectory() as h:
        target=Path(h).resolve()
        with zipfile.ZipFile(archive) as a:a.extractall(target)
        jobs=[(target,suite,i,m,sig) for i,m in enumerate(maps) if i not in done]
        if jobs:
            with mp.get_context('spawn').Pool(w,maxtasksperchild=1) as pool:
                for e in pool.imap_unordered(one,jobs,chunksize=1):
                    i=e['idx'];done[i]=e
                    save(cache/f'{i}.json',e)
                    print(suite,which,len(done),i,round(time.perf_counter()-start,2),flush=True)
    assert freeze(src)==fingerprint['archive']
    assert len(done)==20 and all(x["sig"]==sig for x in done.values())
    save(R/'logs'/f'{which.split(chr(47))[0]}-{suite}.json',dict(**fingerprint,workers=w,maps=maps,rows=sum([done[i]['rows'] for i in range(20)],[]),cached=prior,wall=time.perf_counter()-start,seconds=[done[i]['seconds'] for i in range(20)]))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('version',choices=['base','src','revised/src'])
    p.add_argument('suite',choices=['fresh','mix'])
    p.add_argument('--workers',type=int,default=6)
    a=p.parse_args()
    run(a.version,a.suite,a.workers)


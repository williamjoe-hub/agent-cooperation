"""Run the unmodified simulator on a clean extraction of the submission."""
from dawn24 import *
from tempfile import TemporaryDirectory
import multiprocessing as mp,argparse
def one(arg):
    src,suite,idx,m,sig,keep=arg
    sys.path.insert(0,str(src))
    from arena.engine import Engine
    from submission import Agent
    assert Path(sys.modules['submission'].__file__).resolve().parent==src
    start=time.perf_counter()
    def actor(row,side):
        mine=row["role"] in (-1,side)
        seeds=row[f"seeds{side}"].copy()
        t=time.perf_counter()
        if mine:
            a=Agent(src);a.reset(seeds,side)
            row["init_seconds"]=max(row.get("init_seconds",0),time.perf_counter()-t)
        elif row['partner'] in NAMES:
            a=peer(row['partner']);a.reset(seeds,side)
        else:a=opponent(row['partner'],idx,seeds,side)
        return a.act_batch
    ev.make_actor=actor
    rows=rows24(suite,idx,m)
    if keep=='self':rows=rows[:1]
    if keep=='cross':rows=rows[1:]
    ev.rollout(Engine(m),rows)
    return dict(sig=sig,idx=idx,rows=rows,seconds=time.perf_counter()-start)

def run(which,suite,w=1,tag=None,ids=None,keep='all'):
    src=(R/which).resolve()
    archive=src/'oj.zip' if which=='base' else src.parent/'oj.zip'
    digest=sha(archive)
    assert freeze(src)==digest
    if which=='base':assert digest==ANCHOR
    fingerprint=dict(archive=digest,script=sha(__file__),keep=keep,**meta(suite))
    sig=hashlib.sha256(json.dumps(fingerprint,sort_keys=True).encode()).hexdigest()
    cache=D/'cache'/sig[:20]
    cache.mkdir(exist_ok=True,parents=True)
    done={i:read(cache/f'{i}.json') for i in range(20) if (cache/f'{i}.json').is_file()}
    prior=len(done)
    start=time.perf_counter()
    with TemporaryDirectory(dir=R/'temp')as h:
        target=Path(h).resolve()
        with zipfile.ZipFile(archive)as a:a.extractall(target)
        jobs=[(target,suite,i,m,sig,keep)for i,m in enumerate(fingerprint['maps']) if i not in done and (ids is None or i in ids)]
        if jobs:
            with mp.get_context('spawn').Pool(w,maxtasksperchild=1) as pool:
                for e in pool.imap_unordered(one,jobs,chunksize=1):
                    i=e['idx'];done[i]=e
                    save(cache/f'{i}.json',e)
                    print(suite,which,len(done),i,'sec',round(time.perf_counter()-start,2),'peak',round(max(v['max_batch_seconds']for v in e['rows']),4),flush=True)
    assert freeze(src)==digest
    if len(done)!=20:
        print('incomplete',sorted(done));return
    assert all(x["sig"]==sig for x in done.values())
    grid=sum([done[i]['rows']for i in range(20)],[])
    assert len(grid)=={'all':120,'self':20,'cross':100}[keep]
    name=tag or ('base' if which=='base' else which.split('/')[0])
    save(R/'logs'/f'{name}-{suite}.json',dict(**fingerprint,workers=w,rows=grid,cached=prior,wall=time.perf_counter()-start,seconds=[done[i]['seconds'] for i in range(20)]))
    print('done',name,suite,digest,len(grid),round(time.perf_counter()-start,2),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('version');p.add_argument('suite',nargs='+',choices=['dawn'])
    p.add_argument('--workers',type=int,default=1);p.add_argument('--tag')
    p.add_argument('--ids',type=int,nargs='+');p.add_argument('--keep',default='all',choices=['all','self','cross'])
    a=p.parse_args()
    for suite in a.suite:run(a.version,suite,a.workers,a.tag,a.ids,a.keep)


"""Locked role-swapped suites. Unmodified course JAX simulator with clean ZIP extractions."""
from lab27 import *
R=ROOT
ANCHOR=ANCHOR27
from tempfile import TemporaryDirectory
import argparse, subprocess
def archive_path(tag):
    return packed(tag)
def draw(f,i):
    import evaluate as ev
    m=f['maps'][i];opp=f['partners'][i]
    cfg=ev.seed_config(f['seed']+i,m)
    return [dict(map=m['id'],family=m['family'],split=m['split'],policy='final',partner=n,role=r,**cfg)
            for n,r in [('self',-1)]+[(x,j)for x in opp for j in (0,1)]]
def manifest(tag,name):
    from locked25 import fold
    from bench25 import file,RULES
    spec=fold(name);assert spec==read(R/'logs'/f'{name}-locked.json')
    digest=sha(archive_path(tag))
    if tag=='base':assert digest==ANCHOR
    code={p.name:sha(p)for p in (D/'tournament25.py',D/'locked25.py',D/'bench25.py',D/'lab25.py',SH/'policy_lib.py',SH/'arena/engine.py',SH/'arena/maps.py',SH/'evaluate.py')}
    for p in ('policy_lib.py','arena/engine.py','arena/maps.py'):
        assert sha(P/'tmp/lab4/src'/p)==sha(SH/p)
    models={}
    for i,actors in enumerate(spec['partners']):
        m=spec['ids'][i]
        for act in actors:
            p=V/f'{act}.npz' if act in ('plum','tulip','orchid')else file(m,act)
            if act.startswith('live'):
                tick=act.split('-')[1]
                record=read(p.parent/'done.json')
                assert record['spec']==spec['maps'][i]and record['checkpoints'][tick]==sha(p)
            models[f'{i}-{act}']=sha(p)
    if name=='cedar':code['hold24.py']=sha(V/'hold24.py')
    return dict(**spec,archive=digest,actors=models,code=code)
def run_child(src,job,i,out):
    start=time.perf_counter();src=Path(src).resolve()
    sys.path.insert(0,str(src))
    from submission import Agent
    assert Path(sys.modules['submission'].__file__).resolve().parent==src
    import evaluate as ev
    from arena.engine import Engine
    import arena.engine
    assert Path(arena.engine.__file__).resolve().parent==SH/'arena'
    from bench25 import Local
    f=read(job);m=f['maps'][i]
    if f['name']=='cedar':
        sys.path.append(str(V));import hold24
        sys.path[:0]=[str(src),str(SH),str(D)]
    def build(row,side):
        seeds=row['seeds'+str(side)].copy()
        if row['role']in (-1,side):
            now=time.perf_counter()
            a=Agent(src)
            a.reset(seeds,side)
            row['init_seconds']=max(row.get('init_seconds',0.),time.perf_counter()-now)
        elif row['partner']in ('plum','tulip','orchid'):
            a=hold24.peer(row['partner']);a.reset(seeds,side)
        else:a=Local(row['partner'],f['ids'][i],seeds,side)
        def answer(obs):
            t=time.process_time()
            v=a.act_batch(obs)
            cost=time.process_time()-t
            if row['role']in(-1,side):
                row['max_cpu']=max(row.get('max_cpu',0.),cost)
                row['cpu']=row.get('cpu',0.)+cost
            return v
        return answer
    ev.make_actor=build
    rows=draw(f,i)
    engine=Engine(m)
    ev.rollout(engine,rows)
    assert all(len(r['orders'])==16 for r in rows)
    save(out,dict(archive=f['archive'],id=i,rows=rows,ref=sha(job),elapsed=time.perf_counter()-start))
def run(a):
    assert sha(D/'tournament25.py')==read(PREV/'logs/summit-harbor.json')['code']['tournament25.py']
    assert Path(__file__).read_text().split('def draw')[1].split('def run(a)')[0]==(D/'tournament25.py').read_text().split('def draw')[1].split('def run(a)')[0]
    guard(a.guard)
    f=manifest(a.tag,a.name)
    sig=hashlib.sha256(json.dumps(f,sort_keys=True).encode()).hexdigest()
    root=D27/'matches'/sig[:24];root.mkdir(exist_ok=True,parents=True)
    key=root/'suite.json'
    if key.exists():assert read(key)==f
    else:save(key,f)
    sha_key=sha(key)
    t=time.perf_counter()
    with TemporaryDirectory(dir=R/'temp')as h:
        src=Path(h).resolve()
        with zipfile.ZipFile(archive_path(a.tag))as z:
            assert all(Path(n).name==n for n in z.namelist())
            z.extractall(src)
        for i in (a.only or list(range(20))):
            if i%a.mod!=a.offset:continue
            out=root/f'board{i:02d}.json'
            if out.exists()and read(out)['ref']==sha_key:continue
            guard(a.guard)
            cmd=[sys.executable,'-E','-B',__file__,a.tag,a.name,'--child',str(src),str(key),str(i),str(out)]
            log=root/f'notes{i:02d}.log'
            with log.open('a')as g:
                done=subprocess.run(cmd,stdout=g,stderr=g)
                if done.returncode:raise RuntimeError((done.returncode,log))
            data=read(out);rows=data['rows']
            print(a.tag,a.name,'board',i,'elapsed',round(data['elapsed'],1),'peak',round(max(r['max_batch_seconds']for r in rows),3),
                  'cpu_peak',round(max(r['max_cpu']for r in rows),3),'cpu',round(max(r['cpu']for r in rows),2),'total',round(time.perf_counter()-t),flush=True)
    done=[root/f'board{i:02d}.json'for i in range(20)]
    if not all(p.exists()for p in done):return
    entries=[read(p)for p in done]
    assert all(e['ref']==sha_key and e['id']==i and e['archive']==f['archive']for i,e in enumerate(entries))
    assert f==manifest(a.tag,a.name)
    results=sum((e['rows']for e in entries),[])
    assert len(results)==120 and len({(r['map'],r['partner'],r['role'])for r in results})==120
    save(R/'logs'/f'{a.tag}-{a.name}.json',dict(**f,ref=sha_key,rows=results,seconds=[e['elapsed']for e in entries],runner27=sha(__file__)))
    print('completed',a.tag,a.name,len(results),'total',round(sum(e['elapsed']for e in entries)),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('tag');p.add_argument('name');p.add_argument('--child',nargs=4)
    p.add_argument('--only',type=int,nargs='+');p.add_argument('--guard',type=int,default=4250)
    p.add_argument('--mod',type=int,default=1);p.add_argument('--offset',type=int,default=0)
    a=p.parse_args()
    if a.child:
        root,job,i,out=a.child
        run_child(root,job,int(i),out)
    else:run(a)

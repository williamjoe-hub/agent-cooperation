"""Rotation-balanced external checks of the full Python Agent, with fresh episode state."""
from common29 import *
import argparse,importlib,functools,gc
sys.path.insert(0,str(BASE/'src'))
import bench25
from relaymates import terrain
from exotic25 import bob
sys.path.append(str(TOP/'lab4-v24'/'build'))
import hold24
BC=['plum','tulip','orchid','jade','lake','ocean']
fallback=bench25.file
def locator(m,n):
    if n.startswith('w-'):return BUILD/'worlds'/str(m)/('net'+n[2:]+'.npz')
    if n.startswith('survey'):
        v,t=n[6:].split('-')
        return OLDB/'partners'/f'peer_{m}_{v}'/f'net{t}.npz'
    if n.startswith('mix'):
        k,t=n[3:].split('-')
        return BUILD/('validation' if int(k)>150 else 'training')/f'peer_{m}_{k}'/f'net{t}.npz'
    if n in BC:return D26/'exotic25.py'
    return fallback(m,n)
def init(key):
    tag,*extra=key.split('+')
    src=BASE/'src' if tag=='gale'else WORK/'variants'/tag/'src'
    sys.path.insert(0,str(src))
    import submission
    assert Path(submission.__file__).parent==src
    if tag=='gale':ref=GALE;assert sha(BASE/'oj.zip')==ref
    else:
        stamp=read(src.parent/'package.json')
        ref=stamp['archive'];assert stamp['files']=={p.name:sha(p)for p in src.iterdir()if p.is_file()}
    if extra:
        sys.path.insert(0,str(BUILD))
        patch=importlib.import_module(extra[0])
        patch.install(submission,extra[1:])
        ref+='-'+sha(Path(patch.__file__))+'-'+'+'.join(extra)
    sys.path[:0]=[str(src),str(BUILD)]
    return submission.Agent(src),ref,src
def getroster(pool,r):
    if pool=='survey':
        m=2170+5*r+(1,2,4,0)[r%4];k=88+(r*5+r//4)%4
        table={'ppo':['survey%d-%d'%(k,t)for t in (0,64,96)]}
    elif pool in ('train','dev','audit'):
        row=[item for item in read(BUILD/'layouts.json') if item['split']==pool][r]
        m=row['m']
        meta=BUILD/'worlds'/str(m)/'done.json'
        if not meta.exists():raise FileNotFoundError(str(meta))
        d=read(meta);assert d['split']==pool
        table={'ppo':['w-'+i for i in sorted(d['checkpoints'],key=int)]}
    elif pool=='held':
        m=r;table={'ppo':['mix%d-%d'%(k,t)for k in (151,152)for t in (0,112,384,800) if locator(m,'mix%d-%d'%(k,t)).exists()]}
    else:
        m=r;table={'ppo':bench25.deck('evolve',m),'pg':bench25.deck('meals',m),'cold':bench25.deck('cold',m)}
    table.update(bc=[BC[(r*7+r//5)%6]],rule=[bench25.RULES[(r+r//8)%3]],rules=list(bench25.RULES))
    if table['ppo']:
        table.update(early=table['ppo'][:1],late=table['ppo'][-1:],both=table['ppo'][::len(table['ppo'])-1]if len(table['ppo'])>1 else table['ppo'],mix=table['ppo'][1:])
    return m,table
def retire(src):
    parts=(str(src),str(BUILD),str(OLDB),str(D26))
    for module in tuple(sys.modules.values()):
        if not str(getattr(module,'__file__','')).startswith(parts):continue
        for func in tuple(vars(module).values()):
            if hasattr(func,'cache_clear') and isinstance(func,functools._lru_cache_wrapper):func.cache_clear()
    gc.collect()
def main(a):
    budget(a.guard)
    agent,ref,src=init(a.tag)
    bench25.file=locator
    sizes={'survey':48,'train':160,'dev':40,'audit':40,'held':5,'public':10}
    maps=a.maps or ([7,9,4,6,1]if a.pool=='held'else list(range(sizes[a.pool])))
    for r in maps[a.offset::a.mod]:
        if a.pool in ('train','dev','audit') and a.family and [4,2,1,0,3][r%5]not in a.family:continue
        if a.pool=='survey' and a.family and [1,2,4,0][r%4]not in a.family:continue
        m,table=getroster(a.pool,r)
        spec=terrain(m)
        bench25.public=lambda:{m:spec}
        for g0 in a.groups:
            now=time.perf_counter();y=[]
            for name in table.get(g0,g0.split(',')):
                dest=WORK/'studies'/(a.path or a.pool)/a.tag/f'{r}-{name}.json'
                cfg=dict(agent=ref,map=spec['map_hash'],n=a.n,seed=a.seed,peer=sha(locator(m,name)),engine=sha(D26/'bench25.py'))
                if dest.exists():
                    report=read(dest);assert report['cfg']==cfg,dest
                    if not a.light:assert dest.with_suffix('.npz').exists()
                else:
                    budget(max(a.guard-300,1900))
                    output,h=bench25.run_one(agent,bob if name in BC else bench25.Local,m,name,a.n,a.seed,not a.light)
                    dest.parent.mkdir(parents=True,exist_ok=True)
                    if h is not None:np.savez_compressed(dest.with_suffix('.npz'),tr=h)
                    report=dict(**output,cfg=cfg,family=spec['family'],group=g0)
                    save(dest,report)
                y.extend(np.ravel(report['orders']))
            if y:print(a.tag,a.pool,r,m,spec['family'],g0,len(y),round(np.mean(y),3),round(time.perf_counter()-now,2),flush=True)
        agent.sessions=[]
        retire(src)
if __name__=='__main__':
    pp=argparse.ArgumentParser()
    pp.add_argument('tag');pp.add_argument('pool');pp.add_argument('groups',nargs='+')
    pp.add_argument('--n',type=int,default=4);pp.add_argument('--seed',type=int,default=27518177)
    pp.add_argument('--mod',type=int,default=1);pp.add_argument('--offset',type=int,default=0)
    pp.add_argument('--guard',type=int,default=2340)
    pp.add_argument('--family',nargs='+',type=int);pp.add_argument('--maps',nargs='+',type=int)
    pp.add_argument('--path');pp.add_argument('--light',action='store_true')
    main(pp.parse_args())


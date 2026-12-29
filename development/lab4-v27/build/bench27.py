"""Paired public and procedural tests. Each new policy is loaded in a separate process."""
from lab27 import *
import argparse
from bench25 import deck,file,RULES,kitchen,initial,run_one,Local
import bench25
from relaymates import terrain
from exotic25 import bob
from landmates26 import world,peer
from landroll26 import who
BC=['plum','tulip','orchid','jade','lake','ocean']
STYLES={'rule':list(RULES),'bc':BC,
    'ppo':deck('evolve',0),
    'mid':'live49-0,live49-192,live50-0,live50-96,live51-32,live51-160,live54-64,live54-128,live52-0,live52-128,live55-64,live55-160'.split(','),
    'cold':deck('cold',0),'pg':deck('meals',0),'hand':deck('crew',2)+deck('long',2),
    'vpg':['pg24_'+str(j) for j in range(37,43)],'held':['pg24_'+str(j) for j in range(31,37)]}
def names(study,m):
    if study in ['chalk','stove','open','tower','extra','quick','step','axis','route','newlab','pcheck','burn','lock','tunnel','rust']:
        return {n:[u for u in v if u in BC or file(m,u).exists()]for n,v in STYLES.items()if n!='hand'or m in(2,3,8)}
    if study.startswith('land'):
        j=m
        return {'ppo':[who(j,a) for a in (0,2,3)],'bc':[who(j,4)],'rule':[who(j,5)],'rules':list(RULES)}
    if study.startswith('field'):
        j=(m-709)//5;v=71+(j*5+j//5)%11
        return {'ppo':['live%d-%d'%(v,a)for a in (0,64,96)],'bc':[who(j,4)],'rule':[who(j,5)],'rules':list(RULES)}
    if study.startswith('new'):
        return {'rule':list(RULES)}
    raise ValueError(study)
def geometry(study,m):
    if study.startswith('land'):return world(m),terrain(world(m))
    if study.startswith('field')or study.startswith('new')and study!='newlab':return m,terrain(m)
    return m,public()[m]
def pick(tag):
    src=folder(tag)if not tag.startswith('test-') else S26
    sys.path.insert(0,str(src))
    import submission
    assert Path(submission.__file__).parent==src
    if not (src.parent/'design.json').is_file():ref=sha(src.parent/'oj.zip')
    else:
        stamp=src.parent/'design.json'
        assert read(stamp)['files']=={p.name:sha(p)for p in src.iterdir() if p.is_file()}
        ref='development-'+sha(stamp)
    if src==S26:assert ref==ANCHOR27
    if tag.startswith('test-'):
        kind,*etc=tag[5:].split('+')
        mo=importlib.import_module(kind)
        old=submission.Episode.act
        ref+='-'+sha(Path(mo.__file__))
        submission.Episode.act=lambda e,o:mo.trial(e,o,old,etc)
    sys.path.append(str(V));import hold24
    sys.path[:0]=[str(src),str(D27)]
    return submission.Agent(src),ref
def path(tag,m,name,study='chalk'):
    return ROOT/'studies'/study/tag/f'{m}-{name}.json'
def game(tag,m,name,study='chalk'):
    return np.array(read(path(tag,m,name,study))['orders']).ravel()
def tr(tag,m,name,study='chalk'):
    with np.load(path(tag,m,name,study).with_suffix('.npz'),allow_pickle=False)as f:return f['tr'].reshape(-1,400,24)
def run(a):
    guard(a.guard)
    agent,ref=pick(a.tag)
    if a.groups==['dev']:a.groups=['mid','cold','pg','ppo','bc','rule','hand']
    for m in a.maps[a.offset::a.mod]:
        idx,spec=geometry(a.study,m)
        bench25.public=lambda:{idx:spec}
        table=names(a.study,m)
        for g in a.groups:
            actors=table.get(g,[]) if g=='hand'else table.get(g,g.split(','))
            results=[];t0=time.perf_counter()
            for name in actors:
                target=path(a.tag,m,name,a.study);target.parent.mkdir(exist_ok=True,parents=True)
                role=bob if name in BC else Local
                cfg=dict(agent=ref,n=a.n,seed=a.seed,peer=name if name in BC else sha(file(idx,name)),map=spec['map_hash'],engine=sha(D/'bench25.py'))
                if target.exists():
                    o=read(target);assert o['cfg']==cfg,target
                else:
                    if available()<a.guard-750:guard(a.guard-425)
                    tic=time.perf_counter()
                    o,hist=run_one(agent,role,idx,name,a.n,a.seed,not a.light)
                    if hist is not None:np.savez_compressed(target.with_suffix('.npz'),tr=hist)
                    o.update(cfg=cfg,seconds=round(time.perf_counter()-tic,3),family=spec['family'],group=g)
                    save(target,o)
                results.extend(np.ravel(o['orders']))
            if results:print(a.tag,m,g,len(results),'mean',round(float(np.mean(results)),4),'zero',int(np.sum(np.array(results)==0)),'seconds',round(time.perf_counter()-t0,2),flush=True)
        # Official runs use a clean process per condition. Retire per-board lookup
        # tables after each development map so a long sweep cannot retain the last one.
        import gc
        where=(str(S26),str(D27),str(folder(a.tag)) if not a.tag.startswith('test-') else str(S26))
        for mod in tuple(sys.modules.values()):
            if str(getattr(mod,'__file__','')).startswith(where):
                for obj in tuple(vars(mod).values()):
                    if getattr(type(obj),'__name__','')=='_lru_cache_wrapper':obj.cache_clear()
        gc.collect()
def args():
    p=argparse.ArgumentParser()
    p.add_argument('study');p.add_argument('tag');p.add_argument('maps',nargs='+',type=int)
    p.add_argument('--groups',nargs='+',default=['dev']);p.add_argument('--light',action='store_true')
    for k,v in dict(n=8,seed=7525821,mod=1,offset=0,guard=4900).items():p.add_argument('--'+k,type=int,default=v)
    return p.parse_args()
if __name__=='__main__':run(args())


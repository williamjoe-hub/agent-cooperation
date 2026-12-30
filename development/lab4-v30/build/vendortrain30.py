"""Estimate conditional regret of changing tasks, via full paired counterfactual games."""
from turnoutsample30 import *
from oartrain30 import allowed
from collections import defaultdict
import importlib
def row_samples(cfg,phase):
    m=cfg.m
    names,slots=generate_sets(cfg)
    assert all(allowed(m,n)for n in names)
    model,stamp=spec(m)
    teacher,starts=setup(m,names,dllfile='vendor')
    coach=teacher.vendor30;coach.argtypes=[c.c_int]+[c.c_void_p]*5;coach.restype=c.c_int
    registry={}
    nets=[]
    g=layout(public()[m])[-1]
    for item in cfg.candidates:
        group,head,tick=item.split('_')
        f=HOME/'nets'/head/f'net{tick}.npz'
        assert sha(f)==read(f.parent/'current.json')['checkpoints'][tick]
        mod=importlib.import_module(group+'score30' if group!='odyssey' else 'odysseyscore30')
        if group not in registry:
            d=mod.host();registry[group]=d
            fl=tr.file;tr.file=locate
            tr.setup(d,m,names);tr.file=fl
        nets.append((registry[group],mod.model_read(f),sha(f)))
    root=HOME/'teaching'/'vendor'/cfg.name;root.mkdir(parents=True,exist_ok=True)
    code=memo([P/x for x in ['vendor30.cpp',f'vendor{m}.dll','turnout30.cpp','vendortrain30.py','turnoutsample30.py','turnoutbase30.h']+[
         g1+'host30.dll'for g1 in registry]])
    first=dict(seed=cfg.seed,n=cfg.n,phase=phase,source=stamp,m=m,names=names,
        peers=[sha(locate(m,z))for z in names],cfg=cfg.candidates,nets=[h for _,_,h in nets],code=code)
    if (root/'config.json').exists():assert first==read(root/'config.json')
    else:save(root/'config.json',first)
    n=cfg.n;start=time.perf_counter()
    for pack in range(cfg.offset,cfg.packs,cfg.mod):
        f=root/f'pack{pack}.npz'
        if f.exists():
            assert sha(f)==read(f.with_suffix('.json'))['digest']
            continue
        budget(cfg.reserve)
        rng=np.random.default_rng(cfg.seed+21803*pack)
        roles=rng.integers(0,2,n)
        pos=starts[rng.integers(0,len(starts),n)]
        actors=rng.choice(slots,n)
        uniform=rng.random(n)<.32
        actors[uniform]=rng.integers(0,len(names),uniform.sum())
        cut=rng.choice(phase,n)
        index=np.ascontiguousarray(np.c_[roles,actors,rng.choice([14,21,21,21,29],n),pos[np.arange(n),roles],pos[np.arange(n),1-roles]],'i')
        draws=rng.random((n,400),dtype='f')
        x=np.zeros((n,400,24),'i2')
        profit=coach(n,*[v.ctypes.data for v in(g,model,index,draws,x)])
        assert profit==x[:,:,10].sum()
        meta=np.ascontiguousarray(np.c_[roles,actors,cut],'i2')
        # Outcomes, discounted production area, delivery-time advantage, late zeros
        score=[x[:,:,10].sum(1)]
        pace=[x[:,:,10].cumsum(1).mean(1)]
        raw=[]
        for dll,net,proof in nets:
            res=np.empty((n,6),'i2');trace=np.zeros((n,400,5),'i2')
            miss=dll.replay30(g.ctypes.data,n,*[v.ctypes.data for v in (meta,draws,x,net,res)],-1,1,trace.ctypes.data)
            assert miss==0,miss
            score.append(res[:,0]);pace.append((trace[:,:,4].sum(1)+res[:,0])/400.)
            raw.append(res)
        score=np.array(score,'i2').T;pace=np.array(pace,'f').T
        keep=max(phase)+1
        np.savez_compressed(f,games=x[:,:keep,:11],meta=meta,score=score,pace=pace,ext=np.array(raw))
        elapsed=round(time.perf_counter()-start,2)
        save(f.with_suffix('.json'),dict(pack=pack,digest=sha(f),avg=score.mean(0).tolist(),elapsed=elapsed))
        print(cfg.name,pack,np.round(score.mean(0),3),'oracle',round(float(score.max(1).mean()),3),'s',elapsed,flush=True)
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('m',type=int);a.add_argument('name')
    a.add_argument('candidates',nargs='+')
    a.add_argument('--phase',nargs='+',type=int,default=[21,29,42,57,76,92,115,142])
    for k,v in dict(n=192,packs=152,offset=0,mod=1,seed=420634,pool='main',guard=2610,reserve=1730).items():a.add_argument('--'+k,type=type(v),default=v)
    args=a.parse_args();budget(args.guard);row_samples(args,args.phase)


"""Paired branches on local training partners only. Reuse audited transitions from the interrupted run."""
import sys,os,time,argparse
from pathlib import Path
HOME=Path(__file__).resolve().parent
TEMP30=HOME.parents[1]/'temp'
LEGACY=HOME.parents[2]/'lab4-v29'/'build'
sys.path.insert(0,str(LEGACY))
from narrows29Fit import *
os.environ['TEMP']=os.environ['TMP']=str(TEMP30)
DB=HOME
ISLET=WORK/'variants/islet/src'

def run(a):
    start=time.perf_counter()
    target=HOME/(a.name+'.npz')
    manifest=HOME/(a.name+'.json')
    old=BUILD/'narrows29/timer2'
    prev=read(old.with_suffix('.json'))
    args=prev['parameters']
    deps={k:sha(TOP/k)for k in prev['inputs']}
    assert prev['inputs']==deps
    assert sha(ISLET/'stochastic28_crest_7.npz')==sha(BASE/'src/stochastic28_crest_7.npz')
    assert sha(ISLET/'pace27_lilac5.npz')==sha(pretrained(7))
    data=training(args['seed'],args['split'],args['each'])
    names,paths,info,logs,u,base,groups=data
    assert names==prev['roster']and prev['peers']==dict(zip(names,map(sha,paths)))
    dll=load(names,paths)
    change(dll,(a.lo,a.hi,args['gap'],a.mode))
    res,allkeys,_=simulate(dll,data,watch=True)
    k=allkeys[:,a.lo:a.hi]
    if args['minimum']:k[res[:,0]<args['minimum']]=0
    keys,count=np.unique(k[k>0],return_counts=True)
    rank=keys[np.argsort(-count,kind='stable')[:a.states]]
    print('training',len(names),'top keys',len(rank),'keys with use',int(np.sort(count)[-len(rank)]),flush=True)
    seed=args['seed']
    dll.sampleNarrows(*refs(len(rank),rank,a.reserve,seed+31))
    check,_,_=simulate(dll,data,sample=True)
    assert np.array_equal(check,res)
    trials=np.zeros((len(rank),a.probes,6,14),'f')
    sampled=np.zeros((len(rank),2),'i')
    total=0;through=0
    cfg=dict(previous=sha(old.with_suffix('.json')),settings=vars(a),inputs=deps,roster=names,peers=prev['peers'],script=sha(Path(__file__)),score=float(res[:,0].mean()),episodes=len(groups))
    seedpack=None
    if target.exists():
        source=read(manifest)
        for name in ('settings','script','inputs'):assert cfg[name]==source[name],name
        seedpack=target
    elif a.resume:
        source=prev
        assert (a.states,a.probes,a.horizon,a.reserve,a.lo,a.hi,a.mode)==tuple(args[n]for n in ('states','probes','horizon','reserve','start','end','mode'))
        seedpack=old.with_suffix('.npz')
    if seedpack:
        assert sha(seedpack)==source['archive']
        through=source['through'];total=source['simulated']
        with np.load(seedpack)as f:
            assert np.array_equal(f['keys'],rank[:through])
            assert np.array_equal(f['score'],res)
            trials[:through]=f['stats'];sampled[:through]=f['samples']
        print('resumed',through,'states',total,'transitions',flush=True)
    for s in range(through,len(rank),a.chunk):
        if time.perf_counter()-start>2550:
            print('stopped near time budget',flush=True);return
        budget(3220)
        r=min(s+a.chunk,len(rank))
        tick=dll.testNarrows(*refs(s,r,a.probes,0,seed+678,a.horizon,trials[s:r],sampled[s:r]))
        assert tick>0;total+=tick
        np.savez_compressed(target,keys=rank[:r],stats=trials[:r],samples=sampled[:r],score=res)
        cfg.update(phase='done' if r==len(rank)else'playouts',through=r,elapsed=round(time.perf_counter()-start,2),simulated=total,archive=sha(target))
        save(manifest,cfg)
        print(a.name,'complete',r,len(rank),'transitions',total,'secs',cfg['elapsed'],'free',available(),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('name');p.add_argument('--resume',action='store_true')
    for k,v in dict(states=520,probes=26,reserve=35,horizon=108,lo=30,hi=296,chunk=20,mode=0).items():p.add_argument('--'+k,type=int,default=v)
    a=p.parse_args()
    assert a.horizon<=400 and a.states*a.reserve<140000 and a.states*a.probes<80000
    run(a)

"""Learn a one-time work assignment from matched continuations.
All feature vectors are recorded before branching. Full game returns are targets only.
"""
from setup30 import *
from vendorfit30 import fit
from vendor30 import predict
from dialmix30 import STYLES
import argparse
def examples(cfg):
    root=HOME/'nets'/cfg.actor
    idx=read(root/'specialists.json')
    proof={}
    data=[];n=0
    for path,digest in sorted(idx['samples'].items(),key=lambda p:int(p[0][5:-4]),reverse=True):
        age=int(path[5:-4])
        if age>cfg.tick or age<cfg.begin:continue
        assert sha(root/path)==digest
        with np.load(root/path)as f:
            summary,row,out,pace,jam=[f[k]for k in ('id','x','y','time','jam')]
        assert summary[:,0].max()<=cfg.tick
        data.append((summary,row,out,pace,jam))
        proof[path]=digest
        n+=len(row)
        if n>=cfg.limit:break
    assert data
    z,x,out,pace,jam=[np.vstack(a)for a in zip(*data)]
    y=out.astype('f')+.218*pace-.002*jam-.44*(out==0)
    group=z[:,1] if np.unique(z[:,1]).size>1 else z[:,-1]
    return z,x,out,np.clip(y-y.mean(1,keepdims=True),-2.1,2.1),group,proof
def train(cfg):
    budget(cfg.guard)
    z,x,r,y,group,proof=examples(cfg)
    m=len(x);start=time.time()
    # Exclude policy heads and role assignment bits; remove columns which are constant
    # over the training games, such as features for absent tools.
    ix=(x.std(0)>=1.8).nonzero()[0].astype('i')
    x=x[:,ix].astype('f')/32.
    print(cfg.tag,cfg.actor,cfg.tick,m,len(ix),'orders',np.round(r.mean(0),4),'envelope',round(float(np.mean(r.max(1))),4),'varied',int((np.ptp(r,1)>0).sum()),flush=True)
    rng=np.random.default_rng(cfg.seed);held=np.array_split(rng.permutation(np.unique(group)),cfg.folds)
    stats={}
    values=np.empty((cfg.models,m,6),'f')
    for j,subset in enumerate(held):
        budget(cfg.reserve)
        mask=np.isin(group,subset)
        w=fit(x[~mask],y[~mask],cfg.epochs,cfg.models,cfg.seed+909*(j+1))
        values[:,mask]=predict(x[mask],w)
    for conf in (0.,.65,1.4):
        noise=values-values[:,:,[0]]
        mean=noise.mean(0)
        score=mean-conf*noise.std(0)
        for cut in (0.,.035,.08,.14):
            chosen=np.where(score.max(1)>cut,score.argmax(1),0)
            diff=r[np.arange(m),chosen]-r[:,0]
            stats[f'{conf}_{cut}']=dict(on=int((chosen>0).sum()),mean=float(diff.mean()),delta=int(diff.sum()),wins=int((diff>0).sum()),losses=int((diff<0).sum()))
    print('role validation',[(k,round(u['mean'],4),u['on'])for k,u in stats.items()],flush=True)
    budget(cfg.reserve)
    w=fit(x,y,cfg.epochs,cfg.models*2,cfg.seed)
    dest=HOME/'nets'/cfg.tag
    dest.mkdir(exist_ok=True)
    f=dest/f'net{cfg.tick}.npz'
    assert not f.exists()
    np.savez_compressed(f,ix=ix,**w)
    np.savez_compressed(dest/f'cf{cfg.tick}.npz',id=z,r=r,yhat=values)
    save(dest/'current.json',dict(config=vars(cfg),records=proof,program=memo([P/q for q in ('vendorfit30.py','vendor30.py','dialmix30.py','dialfit30.py')]),
         stats=stats,seconds=round(time.time()-start,2),checkpoints={str(cfg.tick):sha(f)}))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('actor');p.add_argument('tag');p.add_argument('tick',type=int)
    for k,v in dict(epochs=7,models=4,folds=4,seed=871176,guard=2430,reserve=1700,limit=22000,begin=0).items():
        p.add_argument('--'+k,type=type(v),default=v)
    train(p.parse_args())


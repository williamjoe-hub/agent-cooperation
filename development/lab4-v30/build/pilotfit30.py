"""Fit a conservative prefix gate with family-held-out validation.
Each row uses identical observed play up to the intervention and the same future partner noise.
"""
from setup30 import *
from vendorfit30 import fit
from pilotage30 import describe_path,predict,dispatch
from realcross30 import partners
from collections import defaultdict,Counter
import argparse

def pack(cfg):
    m=9;names=partners(m)
    assert 1<=cfg.peers<=len(names)
    inc=HOME/'supply'/cfg.base/f'room{m}'
    rows=defaultdict(list)
    hashes={}
    extra={}
    groupnames={}
    for j,(peer,sig)in enumerate(names[:cfg.peers]):
        # All training stages of a simulated partner share its fold.
        gid=peer.split('-')[0]
        if gid.startswith('pg'):gid=peer
        group=groupnames.setdefault(gid,len(groupnames))
        for wave in range(cfg.rounds):
            key=f'{peer}_r{wave}'
            data=read(inc/f'{key}.json')
            f=inc/f'{key}.npz';b=data['basis']
            assert data['hash']==sha(f)and b['peer']==sig and b['group']==j
            with np.load(f)as npz:h=npz['tr'].reshape(-1,400,24)
            for draw in cfg.draws:
                by=[]
                for u in cfg.models:
                    path=HOME/'supply'/'results'/f'{cfg.base}_{m}_{u}'/f'{key}_d{draw}.npz'
                    info=read(path.with_suffix('.json'))
                    assert info['proof']['base']==data['hash']
                    extra[u]=info['proof']['model']
                    hashes[path.stem+'_'+u]=sha(path)
                    assert hashes[path.stem+'_'+u]==info['sha']
                    with np.load(path)as raw:by.append(dict(raw))
                ref=by[0]
                ok=ref['ok'].copy()
                for a in by:
                    assert np.array_equal(a['meta'],ref['meta'])and np.array_equal(a['raw'],ref['raw'])
                    ok&=a['res'][:,5]==0
                iv=ref['meta'][:,2].astype('i')
                r=np.column_stack([ref['raw'],*(a['res'][:,0]for a in by)])
                pace=np.column_stack([ref['rate'],*(a['pace']for a in by)])
                for t in np.unique(iv):
                    ix=(iv==t)&ok
                    if not ix.any():continue
                    n=ix.sum();t=int(t)
                    rows[t].append((h[ix,:t+1,:6].astype('i'),h[ix,t,19],h[ix,t,6],ref['meta'][ix,0],r[ix],pace[ix],np.full(n,group),np.full(n,j)))
    blocks=[]
    for t,pieces in rows.items():
        h,mode,action,i,r,pace,g,actor=[np.concatenate(q)for q in zip(*pieces)]
        x=describe_path(h,t,i,9,mode,action)
        blocks.append((x,r,pace,g,actor,np.full(len(g),t),mode))
    return [np.concatenate(vals)for vals in zip(*blocks)],hashes,extra

def assess(r,estimate,mask,conf,cut):
    m=estimate.shape[1]
    ids=dispatch(estimate,r.shape[1]-1,conf,cut)+1
    q=r[np.arange(m),ids]
    d=q-r[:,0]
    return dict(n=int(mask.sum()),fired=int((mask&(ids>0)).sum()),change=int(d[mask].sum()),mean=round(float(d[mask].mean()),5)if mask.any()else 0.,
                zeros=int(((q==0)&mask).sum()-((r[:,0]==0)&mask).sum()),wins=int(((d>0)&mask).sum()),losses=int(((d<0)&mask).sum()))
def train(cfg):
    budget(cfg.guard)
    start=time.time()
    (x,r,p,g,a,t,mode),proof,extra=pack(cfg)
    assert np.isfinite(x).all()and np.unique(g).size>cfg.folds
    targets=r.astype('f')+.21*p-.8*(r==0)
    y=np.clip(targets[:,1:]-targets[:,:1],-2.6,2.6)
    # Auxiliary predictions force the representation to retain general partner ability
    # even where close continuations make the target differences nearly pure noise.
    if cfg.aux>0:
        y=np.column_stack([y,np.clip((r-6)*cfg.aux,-1.5,1.5),cfg.aux*(r==0)])
    y=y.astype('f')
    print('cases',len(x),'features',x.shape[1],'partners',len(set(a)),'families',len(set(g)),'mean',np.round(r.mean(0),4),'zero',(r==0).sum(0),flush=True)
    rng=np.random.default_rng(cfg.seed)
    pred=np.zeros((cfg.members,len(x),y.shape[1]),'f')
    for j,part in enumerate(np.array_split(rng.permutation(np.unique(g)),cfg.folds)):
        budget(cfg.reserve)
        test=np.isin(g,part)
        w=fit(x[~test],y[~test],cfg.epochs,cfg.members,cfg.seed+j*781)
        pred[:,test]=predict(x[test],w)
    report={}
    for conf in (0.,.58,1.15):
        for cut in (0.,.05,.10,.18):
            key=f'{conf}_{cut}'
            sets=dict(all=t>0,early=t==21,on=np.isin(mode,[17,31]),off=~np.isin(mode,[17,31]))
            stats={k:assess(r,pred,m,conf,cut)for k,m in sets.items()}
            report[key]=stats
            print(key,[(v['fired'],v['change'],v['zeros'])for v in stats.values()],flush=True)
    w=fit(x,y,cfg.epochs,cfg.members*2,cfg.seed+1837)
    folder=HOME/'nets'/cfg.name;folder.mkdir(exist_ok=True)
    target=folder/f'net{cfg.peers}.npz'
    assert not target.exists()
    np.savez_compressed(target,**w)
    save(folder/'current.json',dict(config=vars(cfg),actors=extra,source=proof,validation=report,
         programs=memo([P/u for u in ('realcross30.py','crosscase30.py','pilotfit30.py','pilotage30.py','vendor30.py','vendorfit30.py')]),
         elapsed=round(time.time()-start,3),checkpoints={str(cfg.peers):sha(target)}))
    np.savez_compressed(folder/f'val{cfg.peers}.npz',pred=pred,r=r,g=g,t=t,a=a,mode=mode)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('name');p.add_argument('models',nargs='+')
    p.add_argument('--draws',type=int,nargs='+',default=[0,1])
    for k,v in dict(peers=114,rounds=2,base='dory',guard=2740,reserve=1700,aux=.34,epochs=10,members=6,folds=5,seed=712318).items():
        p.add_argument('--'+k,type=type(v),default=v)
    train(p.parse_args())

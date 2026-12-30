"""Rank-based policy search. Every perturbation sees the same partners and action draws."""
from harvestport30 import *
from berthdata30 import names
from oartrain30 import allowed,locate
import time
def training_data(m):
    paths={};meta=[];history=[];noise=[];groups=[]
    for stage in ('first','mix'):
        for name in names(m,stage):
            p=HOME/'work/berth'/str(m)/f'{name}.npz'
            a=read(p.with_suffix('.json'))
            assert a['digest']==sha(p) and allowed(m,name)
            idx=len(paths)
            paths[name]=locate(m,name)
            assert sha(paths[name])==a['cfg']['peer']
            with np.load(p)as t:xs=t['tr']
            for i,h in enumerate(xs):
                for seed,z in zip(a['seeds'],h):
                    meta.append((i,idx,400));history.append(z);groups.append(stage)
                    noise.append(np.random.default_rng(seed+2-i).random(400))
    return paths,np.array(history,'i2'),np.array(meta,'i2'),np.array(noise,'f'),np.array(groups)

def lib():
    dll=c.CDLL(str(P/'berth30.dll'))
    U=c.c_void_p;I=c.c_int
    for name,args,result in [('prepare24',[I,I,I,U,U,I],I),('setup25',[],None),('bank24',[I,U],None),
                             ('stock30',[U,I,U,U],I),('finish30',[U,I,U,U,U,U,U,U],I)]:
        f=getattr(dll,name);f.argtypes=args;f.restype=result
    return dll

class Pool:
    def __init__(self,m,mode=1,delay=36,train=True):
        dll=self.dll=lib()
        peers,x,meta,u,self.group=training_data(m) if train else sample(m,['ppo','mid','hand'])
        self.names=list(peers)
        self.refs={q:sha(f)for q,f in peers.items()}
        k,cells,self.geo=layout(public()[m]);self.k=k
        self.ref=x[:,:,10].sum(1)
        self.side=np.isin(x[:,0,0],list(k.feed))
        self.x=x;self.meta=meta;self.u=u
        self.trigger(mode,delay)
        rc=dll.prepare24(1,k.w,len(cells),cells.ctypes.data,None,0)
        assert rc==2,rc
        dll.setup25()
        w=tr.joined(tr.pad(f,len(cells))for f in peers.values())
        dll.bank24(len(peers),w.ctypes.data)
        self.cache()
    def trigger(self,mode,delay):
        self.meta[:,2]=[find_start(row,mode,delay,flag)for row,flag in zip(self.x,self.side)]
        self.active=self.meta[:,2]<400
    def cache(self):
        assert self.dll.stock30(self.geo.ctypes.data,len(self.x),self.meta.ctypes.data,self.x.ctypes.data)==0
    def test(self,idx,theta,trace=None):
        a=np.ascontiguousarray(idx,'i')
        t=np.ascontiguousarray(theta,'f')
        assert t.shape==(48,)and np.isfinite(t).all()
        out=np.zeros((len(a),5),'i2')
        rc=self.dll.finish30(self.geo.ctypes.data,len(a),a.ctypes.data,self.meta.ctypes.data,self.u.ctypes.data,
               t.ctypes.data,out.ctypes.data,None if trace is None else trace.ctypes.data)
        assert len(a)==rc
        return out
    def score(self,idx,p):
        y=self.test(idx,p)
        score=y[:,0]+.27*(y[:,0]>0)+.028*y[:,1]+.044*y[:,2]+.00024*y[:,4]
        return float(np.mean(score)),int((y[:,0]-self.ref[idx]).sum()),int((y[:,0]==0).sum()-(self.ref[idx]==0).sum())

def fit(cfg):
    budget(cfg.guard)
    start=time.perf_counter();m=cfg.m
    pool=Pool(m,1,cfg.delay)
    root=HOME/'nets'/cfg.name
    root.mkdir(exist_ok=True,parents=True)
    assert not (root/'current.json').exists()
    rng=np.random.default_rng(cfg.seed)
    rec=dict(params=vars(cfg),code=memo([P/q for q in ('berthfit30.py','berth30.dll','berth30.cpp','berthdata30.py',
             'port30.h','portscene30.h','porthost30.cpp','harvestport30.py')]),peers=pool.refs,checkpoints={},history=[])
    s=cfg.side
    ids=np.flatnonzero((pool.side==s)&pool.active)
    assert len(ids)>24
    print('fitting',cfg.name,len(ids),len(pool.ref),'orders',float(pool.ref[ids].mean()),'zeros',int(np.sum(pool.ref[ids]==0)),flush=True)
    center=np.zeros(48,'f')
    if cfg.load:
        f=HOME/'nets'/cfg.load/'best.npz'
        with np.load(f)as d:center[:]=d['params']
        rec['initial']=sha(f)
    init=pool.score(ids,center)
    print('initial',init,flush=True)
    scale=np.ones(48,'f')
    scale[14:28]=.65
    if s==0:scale[32]=0.;scale[36:43]=0.
    else:scale[31]=0.;scale[43:45]=0.
    champion=init;best=center.copy()
    sd=scale.copy()
    momentum=np.zeros_like(center)
    for i in range(1,cfg.steps+1):
        if i%8==1:budget(cfg.reserve)
        picks=rng.choice(ids,min(len(ids),cfg.batch),replace=False)
        direction=rng.normal(size=(cfg.pop//2,48)).astype('f')
        eps=np.concatenate((direction,-direction))
        std=cfg.sigma*max(.34,(1-i/cfg.steps)**.58)
        models=np.clip(center+eps*(.5*sd+.5*scale)*std,-5.3,5.3)
        scores=np.array([pool.score(picks,t)[0]for t in models])
        order=np.argsort(scores)[::-1]
        ranks=np.zeros(len(scores))
        ranks[order]=np.maximum(0,np.log(len(scores)*.30+.5)-np.log(np.arange(len(scores))+1))
        ranks/=ranks.sum()
        top=order[0]
        next_center=ranks@models
        move=next_center-center
        momentum=.35*momentum+.65*move
        center=np.clip(center+.83*momentum,-5.4,5.4)
        sd=.84*sd+.16*np.sqrt(ranks@(eps**2))*scale
        sd=np.clip(sd,.43*scale,1.53*scale)
        if i==1 or i%cfg.save==0 or i==cfg.steps:
            tests=[]
            for label,p in [('center',center),('peak',models[top])]:
                result=pool.score(ids,p);tests.append([label,*result])
                if result[0]>champion[0]:
                    champion=result;best=p.copy()
            f=root/f'net{i}.npz'
            np.savez_compressed(f,params=best.astype('f'),center=center.astype('f'))
            rec['checkpoints'][str(i)]=sha(f)
            elapsed=round(time.perf_counter()-start,1)
            rec['history'].append([i,tests,list(champion),elapsed])
            save(root/'current.json',rec)
            print(cfg.name,i,'fit',round(champion[0],3),'gain',champion[1],'zero',champion[2],'elapsed',elapsed,flush=True)
    np.savez_compressed(root/'best.npz',params=best.astype('f'))
    rec['best']=sha(root/'best.npz')
    save(root/'done.json',rec)
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('m',type=int);a.add_argument('name');a.add_argument('side',type=int);a.add_argument('--load')
    for k,v in dict(delay=36,steps=70,batch=44,pop=24,save=7,seed=651013,guard=2390,reserve=1950,sigma=1.06).items():
        a.add_argument('--'+k,type=type(v),default=v)
    fit(a.parse_args())


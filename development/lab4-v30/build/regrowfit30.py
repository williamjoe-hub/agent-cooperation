"""Paired, orthogonal policy-space evolution. No held-out actor in training."""
from turnoutsample30 import *
from oartrain30 import allowed
def source30(m):
    return src30('dory')/('pilot29_lock5600.npz'if m==9 else'pace27_lilac5.npz')
class Roll:
    def __init__(self,m,names,team=None):
        self.m=m
        self.d,self.starts=setup(m,names,team,'regrow')
        self.ev=self.d.evolve30;self.ev.argtypes=[c.c_int]*3+[c.c_void_p]*8;self.ev.restype=c.c_int
        self.net,self.stamp=spec(m)
        self.geo=layout(public()[m])[-1]
        self.dim=48+(24 if m==9 else 18)
        self.work=0
    def call(self,index,draws,temp,theta,history=None):
        n=len(index);count=len(theta)
        assert index.shape==(n,5)and theta.shape==(count,self.dim)and 1<=count<=64
        assert draws.shape==(n,400)and temp.shape==(n,)
        assert all(x.flags.c_contiguous for x in (index,draws,temp,theta))
        assert index.dtype=='i' and draws.dtype==temp.dtype==theta.dtype=='f'
        if history is not None:assert history.shape==(n,400,24)and history.flags.c_contiguous and history.dtype=='i2'
        out=np.full((n,count,5),np.nan,'f')
        val=self.ev(n,count,400,self.geo.ctypes.data,self.net.ctypes.data,history.ctypes.data if history is not None else None,
                   *[z.ctypes.data for z in (index,draws,temp,theta,out)])
        assert val>=0 and np.isfinite(out).all(),val
        self.work+=val
        return out
    def sample(self,n,rng,slots,low,high):
        x=self.starts[rng.integers(0,len(self.starts),n)]
        role=rng.integers(0,2,n)
        index=np.empty((n,5),'i');index[:,0]=role;index[:,1]=rng.choice(slots,n)
        index[:,2]=rng.choice([0,0,7,12,20],n)
        index[:,3]=x[np.arange(n),role];index[:,4]=x[np.arange(n),1-role]
        return index,rng.random((n,400),dtype='f'),rng.uniform(low,high,n).astype('f')
def verify(m,origin=0):
    from tidescore30 import samples
    team,meta,u,tr,base,group=samples(m,['chalk'],['ppo','mid'])
    env=Roll(m,list(team),team)
    index=np.ascontiguousarray(np.c_[meta,tr[:,0,:2]],'i')
    if origin:index[:,2]=np.minimum(index[:,2],origin)
    x=env.call(index,u,np.ones(len(u),'f'),np.zeros((3,env.dim),'f'),tr)
    print('eq',int((base==x[:,0,0]).sum()),len(u),'delta',int((x[:,0,0]-base).sum()),'mean',np.round(x[:,0].mean(0),3))
    assert np.all(x==x[:,:1])
    if m==9 and not origin:assert np.all(x[:,0,0]==base)
def output(m,theta,f):
    with np.load(source30(m)) as data:w={k:data[k].copy()for k in data.files}
    w['b']+=theta[:48];w['c'][:-1]+=theta[48:]
    np.savez_compressed(f,**w)
def fit(cfg):
    budget(cfg.guard)
    m=cfg.m
    names,slots=generate_sets(cfg)
    assert all(allowed(m,n)for n in names)
    env=Roll(m,names)
    start=time.perf_counter()
    rng=np.random.default_rng(cfg.seed)
    root=HOME/'nets'/cfg.name;root.mkdir(parents=True,exist_ok=True)
    assert not (root/'current.json').exists()
    stamp=memo([P/f for f in ('regrowfit30.py','regrow30.cpp',f'regrow{m}.dll','turnout30.cpp','turnoutbase30.h','helm30.h','pier30.h','turnoutsample30.py')])
    log=dict(config=vars(cfg),source={n:sha(locate(m,n))for n in names},teacher=env.stamp,stamp=stamp,checkpoints={},history={})
    dim=env.dim
    scale=np.r_[np.full(48,cfg.hidden),np.full(dim-48,cfg.bias)]
    theta=np.zeros(dim);ema=theta.copy()
    val=env.sample(cfg.check,rng,slots,cfg.low,cfg.high)
    a=np.zeros(dim);b=np.zeros(dim);beta=.76;gamma=.965
    k=cfg.pairs;assert k<=31
    def loss(x):
        y,u,p,h,z=x.transpose(2,0,1).astype('d')
        return y+cfg.area*u+cfg.stock*p-cfg.jam*h-cfg.still*z-cfg.zero*(y<1)
    scores=[]
    for epoch in range(1,cfg.rounds+1):
        budget(cfg.reserve)
        frac=epoch/cfg.rounds
        radi=1.-cfg.anneal*frac
        ortho=np.linalg.qr(rng.normal(size=(dim,k)),mode='reduced')[0].T*np.sqrt(dim)
        ortho*=rng.choice([-1.,1.],(k,1))
        theta_all=np.vstack([theta+radi*ortho,theta-radi*ortho,theta,np.zeros(dim)])
        pop=np.ascontiguousarray(theta_all*scale,'f')
        y=env.call(*env.sample(cfg.n,rng,slots,cfg.low,cfg.high),pop)
        quality=loss(y)
        dif=quality[:,:k]-quality[:,k:2*k]
        dif=np.clip(dif,-cfg.clip,cfg.clip)
        delta=dif.mean(0)
        g=delta@ortho/(max(np.sqrt(np.mean(delta**2)),.05)*np.sqrt(k))
        a=beta*a+(1-beta)*g;b=gamma*b+(1-gamma)*g*g
        update=(a/(1-beta**epoch))/(np.sqrt(b/(1-gamma**epoch))+.24)
        theta*=1.-cfg.decay
        theta+=cfg.lr*(1-frac*.72)*update
        theta=np.clip(theta,-cfg.limit,cfg.limit)
        theta[48:]-=np.mean(theta[48:])
        ema=ema*.83+theta*.17
        scores.append(float((y[:,-2,0]-y[:,-1,0]).mean()))
        if epoch%cfg.save==0 or epoch==cfg.rounds or epoch==1:
            subset=np.ascontiguousarray(np.stack([np.zeros(dim),theta,ema])*scale,'f')
            sy=env.call(*val,subset)
            score=(sy[:,:,0]-sy[:,:1,0]).mean(0)
            f=root/f'net{epoch}.npz'
            output(m,subset[2],f)
            np.savez(root/f'shift{epoch}.npz',x=subset[2],z=subset[1])
            log['checkpoints'][epoch]=sha(f)
            elapsed=round(time.perf_counter()-start,2)
            log['history'][epoch]=dict(base=float(sy[:,0,0].mean()),train=float(np.mean(scores)),check=score.tolist(),
                                       avg=sy.mean(0).tolist(),rms=float(np.std(theta)),work=env.work,duration=elapsed)
            save(root/'current.json',log)
            print(cfg.name,epoch,'mean',round(float(sy[:,0,0].mean()),3),'training',round(float(np.mean(scores)),3),'check',np.round(score[1:],4),'rms',round(float(np.std(theta)),3),'sec',elapsed,flush=True)
            scores.clear()
    save(root/'done.json',log)
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('m',type=int);a.add_argument('name')
    for k,v in dict(n=64,check=384,pairs=16,rounds=180,lr=.245,hidden=.091,bias=.42,limit=3.6,anneal=.6,
         decay=.0028,clip=4.,zero=.8,area=.31,stock=.14,still=.002,jam=.003,low=.84,high=1.18,pool='main',save=12,
         seed=843817,guard=2350,reserve=1780).items():
        a.add_argument('--'+k,default=v,type=type(v))
    cfg=a.parse_args()
    if cfg.name=='verify':verify(cfg.m)
    else:fit(cfg)


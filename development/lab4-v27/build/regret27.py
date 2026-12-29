"""Compare continuations of several independently trained actors on the same episode.
The online estimator sees the current order status, movement history and proposed actions only."""
from train27 import *
TEAMS={
1:[('fit25_glint1800',0),('fit25_saucer2000',1),('cable/net3600',0),('cable/net2700',0)],
3:[('fit25_custard2640',0),('fit25_tart1600',0),('citrus/net2025',0)],
4:[('fit25_roller1680',1),('fit25_spinner3200',1),('angle/net3375',0)],
5:[('fit25_desert1560',1),('fit25_fountain1600',1),('wok/net3150',0),('wok/net2925',1)],
6:[('fit25_hazel2200',0),('fit25_clover2800',0),('river/net3375',1),('river/net2700',0)],
7:[('fit25_harvest2850',2),('fit25_ember1500',0),('solace/net3600',1),('onyx/net3375',0)],
9:[('tonic26',1),('clock26_station',0),('fit25_oak600',1),('logan/net3600',1),('viola/net3150',1)]}
def entry(name):return ((ACT if '/'in name else S26)/(name+'.npz'))
def experts(m):
    dim=864 if m==9 else 752
    sources=TEAMS[m]
    v=[];flags=[]
    for i,(name,mode)in enumerate(sources):
        with np.load(entry(name),allow_pickle=False)as f:p=[f[a]for a in 'AaBbCc']
        if mode!=2:
            assert p[0].shape[0]in ((448,688,864)if m==9 else(336,576,752))
            p[0]=np.pad(p[0],((0,dim-len(p[0])),(0,0)))
        z=6 if mode==2 else 18;d=448 if mode==2 else dim
        assert [x.shape for x in p]==[(d,80),(80,),(80,48),(48,),(48,z+1),(z+1,)],(name,[x.shape for x in p])
        flags.append(mode);v.extend(p)
    return dim,np.array(flags,'i'),joined(v)
class Collection:
    def __init__(self,m,peers):
        self.dll=dll=lib('park27'if m==9 else'atlas27')
        self.m=m;self.i=len(peers)
        self.spawn=setup(dll,m,peers)
        self.D,modes,data=experts(m)
        self.K=k=len(modes);self.F=self.D+31*k
        dll.models27.argtypes=[I,U,U];dll.models27.restype=None
        dll.models27(k,modes.ctypes.data,data.ctypes.data)
        self.fn=dll.collect27
        self.fn.argtypes=[I]*4+[U]*6;self.fn.restype=I
    def rollout(self,rng,n,t,h):
        x=np.empty((n*t,self.F),'f');p=np.empty((n*t,self.K,7),'f');m=np.empty((n*t,6),'i')
        init=self.spawn[rng.integers(len(self.spawn),size=n)]
        types=rng.integers(self.i,size=n,dtype='i')
        temp=np.clip(rng.normal(1.,.108,size=n),.72,1.31).astype('f')
        total=self.fn(int(rng.integers(1,2**30)),n,t,h,*(z.ctypes.data for z in (init,types,temp,x,p,m)))
        assert total==n*t and np.isfinite(x).all()and np.isfinite(p).all()and m[:,3].max()<400
        return x,p,m
def mates(m,group):
    pg=names(m,'bare')
    ppo=names(m,'ppo');other=names(m,'raw')
    if group=='twin':return ppo+pg*2+other[:12]+other[12::2]
    if group=='cloud':return ppo*2+pg+other[::2]+names(m,'stress')
    if group=='foam':return ppo[::4]+pg*3+other
    if group=='knot':return names(m,'ppo')+names(m,'rooms')+pg*2+other[::3]
    return names(m,group)
def center(a):return a-a.mean(axis=1,keepdims=True)
def target(p,dry):
    gain=.82*p[:,:,0]+.18*p[:,:,2]-.0014*p[:,:,4]-.001*p[:,:,6]
    v=center(gain-dry*(p[:,:,3]+p[:,:,5]*.7))
    return np.clip(v,-1.18,1.18)
def outcome(x,p):
    a=np.tanh(x@p[0]+p[1]);b=np.tanh(a@p[2]+p[3])
    return a,b,center(b@p[4]+p[5])
def init(rng,dx,k):
    out=[]
    for nx,ny,scale in [(dx,96,.73),(96,48,.71),(48,k,.084)]:out+=[(rng.normal(size=(nx,ny))*scale/np.sqrt(nx)).astype('f'),np.zeros(ny,'f')]
    return out
def work(cfg):
    out=ACT/cfg.out;out.mkdir(exist_ok=True)
    assert not (out/'done.json').exists()
    guard(cfg.guard)
    peers=mates(cfg.m,cfg.pool)
    env=Collection(cfg.m,peers)
    rng=np.random.default_rng(cfg.seed)
    old=np.random.default_rng(642390+cfg.m*73)
    nx,k=env.F,env.K
    p=init(rng,nx,k)
    mean=[z.copy()for z in p];moment=[z*0 for z in p];sq=[z*0 for z in p]
    archive={};history=[];start=time.perf_counter()
    sig={n:sha(ACT/n)for n in ('regret27.h','park27.cpp','atlas27.cpp','short27.h','lookbase.h','pace27.h')}
    sig['regret27.py']=sha(__file__)
    desc=dict(config=vars(cfg),width=nx,source=sig,peers={a:sha(file(cfg.m,a))for a in peers},actors=TEAMS[cfg.m],expert_files={q:sha(entry(q))for q,_ in TEAMS[cfg.m]})
    n=cfg.n;rows=n*cfg.sample
    xh=np.zeros((cfg.cache,rows,nx),'f');yh=np.zeros((cfg.cache,rows,k),'f')
    evx,evp,evm=env.rollout(old,n*2,cfg.sample,cfg.horizon)
    evy=target(evp,cfg.dry);tick=0;sim=0
    print('init',cfg.out,nx,evy.mean(0).round(4),evy.max(1).mean(),flush=True)
    steps=0
    for e in range(1,cfg.epochs+1):
        if e%12==0 and available()<cfg.guard-1060:guard(cfg.guard-580)
        x,pay,meta=env.rollout(rng,n,cfg.sample,cfg.horizon)
        steps+=int(np.sum(meta[::cfg.sample,3])+np.sum(meta[:,5]-meta[:,3])*k)
        y=target(pay,cfg.dry)
        xh[(e-1)%cfg.cache]=x;yh[(e-1)%cfg.cache]=y
        if e==1:assert x.shape[1]==nx
        xx=xh[:min(e,cfg.cache)].reshape(-1,nx);yy=yh[:min(e,cfg.cache)].reshape(-1,k)
        _,_,stat=outcome(x,mean)
        val=y[np.arange(len(y)),stat.argmax(1)]
        history.append([e,float(val.mean()),float(y.max(1).mean()),*map(float,y.mean(0))])
        for it in range(cfg.updates):
            if not it:batch=x.copy();labels=y
            else:
                ids=rng.integers(len(xx),size=cfg.minibatch)
                batch=xx[ids];labels=yy[ids]
            if cfg.dropout>0:
                mask=rng.random(batch.shape,dtype='f')>cfg.dropout
                mask[:,env.D:]=True
                batch*=mask
                batch[:,:env.D]/=1.-cfg.dropout
            a,b,pred=outcome(batch,p)
            err=center(np.clip(pred-labels,-.60,.60))*(1./(len(batch)*k))
            d2=(err@p[4].T)*(1.-b*b)
            d1=(d2@p[2].T)*(1.-a*a)
            grad=[batch.T@d1,d1.sum(0),a.T@d2,d2.sum(0),b.T@err,err.sum(0)]
            tick+=1
            rate=cfg.lr*sqrt(1.-.999**tick)/(1.-.9**tick)*(1.-.76*e/cfg.epochs)
            for j,z in enumerate(grad):
                m=moment[j];v=sq[j]
                m*=.9;m+=.1*z;v*=.999;v+=.001*z*z
                p[j]-=rate*(m/(np.sqrt(v)+1e-6)+.0016*p[j])
                mean[j]+=(.08 if e<48 else .025)*(p[j]-mean[j])
        if e%cfg.save==0 or e==cfg.epochs:
            path=out/f'net{e}.npz';np.savez_compressed(path,**dict(zip('AaBbCc',mean)))
            archive[str(e)]=sha(path)
            test=outcome(evx,mean)[2]
            result=evy[np.arange(len(evy)),test.argmax(1)].mean()
            curve=np.mean(history[-cfg.save:],axis=0)
            elapsed=round(time.perf_counter()-start,2)
            print(cfg.out,e,round(float(result),4),curve[1:].round(4),steps,elapsed,flush=True)
            final=dict(**desc,checkpoints=archive,steps=steps,elapsed=elapsed,history=history)
            save(out/'current.json',final)
    save(out/'done.json',final)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('m',type=int);p.add_argument('out');p.add_argument('--pool',default='twin')
    for key,val in dict(n=24,sample=10,horizon=81,cache=45,minibatch=320,updates=4,epochs=525,save=75,guard=4620,seed=88112231,lr=.0022,dropout=.105,dry=.0018).items():
        p.add_argument('--'+key,type=type(val),default=val)
    work(p.parse_args())


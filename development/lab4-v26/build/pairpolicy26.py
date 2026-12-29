"""Short policy improvement steps from online, matched partner actions. Training only."""
from looktrain26 import *
def actors(m,group):
    if group=='relay':
        return names(m,'ppo')+names(m,'stress')+[f'live{j}-{e}'for j in [10,13,15,16,18,19,20,24,26,28]for e in [32,64,96]if file(m,f'live{j}-{e}').is_file()]
    if group=='routes':
        return names(m,'stress')+names(m,'ppo')+names(m,'raw')[::2]
    if group=='corridor':
        return names(m,'rooms')+names(m,'raw')[::6]
    if group=='archive':
        return names(m,'long')+names(m,'ppo')[:-2]+names(m,'accept')
    return names(m,group)
def run(cfg):
    guard(cfg.guard)
    start=time.perf_counter()
    rng=np.random.default_rng(cfg.seed)
    dll=lib(cfg.method);fn=dll.pair26
    fn.argtypes=[I]*4+[c.c_float,c.c_float]+[U]*8;fn.restype=I
    roster=actors(cfg.m,cfg.group)
    if cfg.plus:roster+=actors(cfg.m,cfg.plus)
    N=len(roster)
    pool={n:sha(file(cfg.m,n)) for n in roster}
    starts=setup(dll,cfg.m,roster)
    out=ACT/cfg.out
    out.mkdir(exist_ok=True,parents=True)
    meta=dict(config=vars(cfg),pool=pool,source={p.name:sha(p)for p in [Path(__file__),D/'looktrain26.py',ACT/'pairplay26.h',ACT/(cfg.method+'.dll'),ACT/cfg.load]})
    complete=out/'done.json'
    if complete.exists():
        saved=read(complete);assert all(saved[k]==v for k,v in meta.items())
        return
    with np.load(ACT/cfg.load,allow_pickle=False)as f:
        p=[f[k].astype('f')for k in 'AaBbCc']
    nx=len(p[0]);na=len(p[-1])-1
    assert p[0].shape[1]==80 and p[2].shape[1]==48
    teacher=[v.copy()for v in p]
    momentum=[np.zeros_like(v)for v in p];sq=[v.copy()for v in momentum]
    n=cfg.n
    x=np.empty((n*cfg.limit,nx),'f');h=np.empty((n*cfg.limit,na),'f')
    tab=np.empty((n*cfg.limit,8),'f');orders=np.zeros(n,'i')
    nt=18
    obs=np.empty((nt*400,nx),'f');bias=np.empty((nt*400,na),'f')
    sample=np.empty((nt*400,16),'f');cnt=np.empty(nt,'i')
    history=[];validation=[];saved={}
    tick=0
    for e in range(cfg.steps+1):
        if e:
            if e%16==0 and available()<cfg.guard-960:guard(cfg.guard-480)
            idx=rng.integers(len(starts),size=n)
            init=starts[idx]
            peer=rng.integers(N,size=n,dtype='i')
            temp=rng.uniform(cfg.low,cfg.high,size=n).astype('f')
            weights=joined(p)
            fraction=e/cfg.steps
            u=fn(int(rng.integers(1,1<<30)),n,cfg.horizon,cfg.limit,cfg.noise,cfg.explore-.27*fraction,
                *(v.ctypes.data for v in (init,peer,temp,weights,x,h,tab,orders)))
            assert 0<u<=len(tab)
            data=tab[:u]
            assert np.isfinite(data).all()
            obsx=x[:u]
            a,b,prob,_=forward(obsx,h[:u],p)
            _,_,old,_=forward(obsx,h[:u],teacher)
            r=np.arange(u)
            first=data[:,0].astype('i');second=data[:,1].astype('i')
            assert (first!=second).all() and (first==prob.argmax(1)).mean()>.992
            assert np.isfinite(prob).all()
            # Difference in discounted orders and terminal kitchen value. The sampling
            # probability for an off-policy alternative is proportional to policy mass
            # except for rare alternatives explored with additional noise.
            margin=np.clip(data[:,2],-1.4,1.4)
            high=prob[r,first]
            low=prob[r,second]
            weight=np.maximum(.013,high*(1.-high))*(.35+.65*np.minimum(1.,low*300.))
            direction=margin*weight
            dz=np.zeros((u,na+1),'f')
            dz[r,first]=-direction;dz[r,second]=direction
            dz[:,:-1]+=cfg.trust*(prob-old)
            log=np.log(np.maximum(prob,1.e-10))
            dz[:,:-1]+=cfg.ent*(1.-.86*fraction)*prob*(log-(prob*log).sum(1,keepdims=True))
            dz/=u
            db=(dz@p[4].T)*(1-b*b)
            da=(db@p[2].T)*(1-a*a)
            gradient=(obsx.T@da,da.sum(0),a.T@db,db.sum(0),b.T@dz,dz.sum(0))
            tick+=1
            lr=cfg.lr*(1.-.89*fraction)*min(1.,.14+e/65.)
            rate=lr*sqrt(1-.999**tick)/(1-.9**tick)
            for j,g in enumerate(gradient):
                m,v=momentum[j],sq[j]
                m*=.9;m+=.1*g;v*=.999;v+=.001*(g*g)
                p[j]-=rate*m/(np.sqrt(v)+1.e-7)
            history.append([e,u,float(orders.mean()),float((margin<-.03).mean()),float(margin.mean()),float((data[:,3]<0.).mean()),float((prob*(log-np.log(np.maximum(old,1.e-10)))).sum()/u)])
        if e%cfg.save==0 or e==cfg.steps:
            tests=[]
            for step in range(2):
                g=np.random.default_rng(22652781+191*cfg.m+step*971)
                init=starts[g.integers(len(starts),size=nt)]
                peer=g.integers(N,size=nt,dtype='i')
                temp=np.ones(nt,'f')
                weights=joined(p)
                used=dll.roll25(int(g.integers(1,1<<30)),nt,1,*(v.ctypes.data for v in (init,peer,temp,weights,obs,bias,sample,cnt)))
                assert 0<used<=nt*400 and used==cnt.sum()
                totals=np.add.reduceat(sample[:used,5:],np.cumsum(cnt)-cnt)
                tests.extend((totals[:,3]+totals[:,7]).astype(int).tolist())
            validation.append(dict(epoch=e,scores=tests))
            path=out/f'net{e}.npz';np.savez_compressed(path,**dict(zip('AaBbCc',p)))
            saved[str(e)]=sha(path);elapsed=round(time.perf_counter()-start,3)
            result=dict(**meta,history=history,validation=validation,checkpoints=saved,elapsed=elapsed)
            save(out/'current.json',result)
            print(cfg.out,e,round(float(np.mean(tests)),4),np.round(np.mean(history[-cfg.save:],0)[1:],4)if e else '',elapsed,flush=True)
    save(complete,result)
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('out');parser.add_argument('m',type=int);parser.add_argument('method');parser.add_argument('group')
    parser.add_argument('--load',required=True);parser.add_argument('--plus')
    for name,v in dict(n=8,steps=2100,horizon=75,limit=28,low=.81,high=1.18,noise=.26,explore=.60,save=150,seed=475177,guard=4850,lr=.00068,trust=.029,ent=.0021).items():
        parser.add_argument('--'+name,type=type(v),default=v)
    run(parser.parse_args())


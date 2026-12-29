"""Counter transfer PPO. Use independent students, grid imitation and fully trained learners."""
from train27 import *
import class26 as school
def select(m,g):
    a=school.group(m,'school')
    warm=names(m,'accept')
    old=names(m,'ppo')
    more=[f'live{v}-{n}'for v in (32,33,34,35,36,37) for n in (0,32,64,96,128) if file(m,f'live{v}-{n}').exists()]
    if g=='mix':return a+warm+more+old[::3]
    if g=='eager':return a[::2]+more+more+warm[::2]
    if g=='rescue':return a[::3]+old*2+warm[::3]+more[::2]
    if g=='basic':return a*3+more[:8]
    raise ValueError(g)
def train(cfg):
    guard(cfg.guard)
    start=time.perf_counter()
    rng=np.random.default_rng(cfg.seed)
    dll=lib(cfg.method)
    roster=select(cfg.m,cfg.group)
    if cfg.plus:roster+=names(cfg.m,cfg.plus)
    N=len(roster);assert N
    pool={n:sha(school.location(cfg.m,n)) for n in roster}
    starts=school.class_setup(dll,cfg.m,roster)
    nx,ny,nz,na=cfg.shape
    code={p.name:sha(p)for p in [A/'gym24.cpp',SOURCE/'partner26.h',SOURCE/'mentors26.h',D/'class26.py',D27/'train27.py',ACT/'exchange27.h',SOURCE/'schoollong25.cpp',SOURCE/'schoolpass25.cpp',SOURCE/'prefix25.h',ACT/(cfg.method+'.cpp'),Path(__file__),ACT/'pace27.h',ACT/'lookbase.h',SOURCE/'skills26.h',SOURCE/'miniroom26.h',ACT/(cfg.method+'.dll')]}
    if cfg.load:code[cfg.load]=sha(S26/cfg.load)
    out=ACT/cfg.out
    out.mkdir(exist_ok=True,parents=True)
    desc=dict(config=vars(cfg),pool=pool,source=code)
    complete=out/'done.json'
    if complete.exists():
        saved=read(complete);assert all(saved[k]==v for k,v in desc.items())
        return
    p=randomnet(rng,cfg.shape)
    if cfg.load:
        with np.load(S26/cfg.load,allow_pickle=False)as f:p=[f[k]for k in 'AaBbCc']
    if p[0].shape[0]<nx:p[0]=np.pad(p[0],((0,nx-p[0].shape[0]),(0,0)))
    assert all(v.shape==u.shape for v,u in zip(p,randomnet(rng,cfg.shape)))
    # The critic alone sees the sampled training partner and temperature.
    # The actor receives the same per-round observation as in the submitted version.
    teacher=[v.copy()for v in p]
    ID=N+10
    critic=[v.copy()for v in p]
    critic[0]=np.pad(critic[0],((0,ID),(0,0)))
    critic[4]=critic[4][:,-1:].copy();critic[5]=critic[5][-1:].copy()
    weighted=p+critic
    momentum=[np.zeros_like(v)for v in weighted]
    sq=[v.copy()for v in momentum]
    tick=0
    n=cfg.n
    features=np.empty((n*400,nx),'f');bias=np.empty((n*400,na),'f')
    rollout=np.empty((n*400,16),'f');counts=np.zeros(n,'i')
    history=[];validation=[];saved={}
    def collect(epoch,mode):
        g=rng if not mode else np.random.default_rng(2317431+cfg.m*1307)
        init=starts[g.integers(len(starts),size=n)]
        partner=g.integers(N,size=n,dtype='i')
        r=g.random(n)<cfg.script
        partner[r]=-g.integers(1,9,size=r.sum(),dtype='i')
        temps=g.uniform(cfg.low,cfg.high,size=n).astype('f')
        if mode:
            partner=np.arange(n,dtype='i')%N;temps[:]=1.
        weights=joined(p)
        used=dll.roll25(int(g.integers(1,1<<30)),n,int(mode),*(v.ctypes.data for v in (init,partner,temps,weights,features,bias,rollout,counts)))
        assert 0<used<=n*400 and counts.sum()==used,used
        x=features[:used];h=bias[:used];y=rollout[:used]
        first=np.cumsum(counts)-counts
        assert np.all(np.add.reduceat(y[:,4],first)==400)
        totals=np.add.reduceat(y[:,5:],first)
        values=totals[:,3]+totals[:,7]
        events=totals.sum(0).astype(int)
        row=dict(epoch=epoch,count=used,mean=round(float(values.mean()),4),zeros=int((values==0).sum()),events=events.tolist(),steps=400*n)
        if mode:
            row['per_episode']=values.astype(int).tolist()
            validation.append(row)
        who=np.zeros((n,ID),'f')
        who[np.arange(n),partner+8]=3.4
        who[:,-2]=(temps-1.)*4.;who[:,-1]=np.arange(n)%2
        return row,x,h,y,first,who
    for e in range(cfg.steps+1):
        if e:
            if e%32==0 and available()<cfg.guard-1300:guard(cfg.guard-600)
            row,x,h,y,first,who=collect(e,False)
            _,_,before,_=forward(x,h,p)
            _,_,prior,_=forward(x,h,teacher)
            xx=np.concatenate([x,who[y[:,2].astype('i')]],axis=1)
            ca,cb,cc,cd,ce,cf=critic
            v=(np.tanh(np.tanh(xx@ca+cb)@cc+cd)@ce+cf).ravel()
            acts=y[:,0].astype('i');old=before[np.arange(len(x)),acts]
            assert np.isfinite(v).all() and old.min()>0
            frac=e/cfg.steps
            rho=max(cfg.tail,1.-frac)
            F,G,H=(.133*cfg.shape_reward*rho,.104*cfg.shape_reward*rho,.16*cfg.shape_reward*rho)
            reward=y[:,5:]@np.array([F,G,H,1.,F,G,H,1.,-cfg.drop,-cfg.jam,0],'f')
            reward-=cfg.cost*y[:,4]
            z=cfg.gamma**y[:,4]
            diff=reward+z*np.roll(v,-1)-v
            end=first+counts-1
            diff[end]=(reward-v)[end]
            decay=z*cfg.lam**(y[:,4]**.75)
            adv=np.empty(len(x),'f');prev=np.zeros(n,'f')
            for j in range(int(counts.max())-1,-1,-1):
                mask=counts>j
                pos=first[mask]+j
                adv[pos]=prev[mask]=diff[pos]+prev[mask]*decay[pos]
            returns=adv+v
            # Advantage normalization is shared across partners. Do not over-weight short busy actions.
            scores=(adv-adv.mean())/max(.045,adv.std())
            lr=cfg.lr*(1.-.83*frac);ent=cfg.ent*(1.-.9*frac)
            losses=[]
            for step in range(cfg.epochs):
                order=rng.permutation(len(x))
                for startat in range(0,len(x),cfg.mb):
                    ids=order[startat:startat+cfg.mb]
                    if len(ids)<cfg.mb//6:continue
                    obs=x[ids];a,b,prob,u=forward(obs,h[ids],p)
                    pick=np.arange(len(ids)),acts[ids]
                    ratio=prob[pick]/np.maximum(old[ids],1.e-8)
                    value=scores[ids]*ratio
                    value[((value>0)&(ratio>1.2))|((value<0)&(ratio<.8))]=0.
                    logs=np.log(np.maximum(prob,1.e-10));mean=(prob*logs).sum(1,keepdims=True)
                    delta=ent*prob*(logs-mean)
                    delta+=cfg.clone*(.2+.8*(1-frac))*(prob-prior[ids])
                    prob[pick]-=1.
                    dz=np.empty((len(ids),na+1),'f')
                    dz[:,:na]=prob*value[:,None]+delta
                    dz[:,na]=0.
                    dz/=len(ids)
                    db=(dz@p[4].T)*(1-b*b)
                    da=(db@p[2].T)*(1-a*a)
                    grad=(obs.T@da,da.sum(0),a.T@db,db.sum(0),b.T@dz,dz.sum(0))
                    u0=xx[ids]
                    f0=np.tanh(u0@ca+cb);f1=np.tanh(f0@cc+cd)
                    dv=cfg.vf*np.clip(f1@ce+cf-returns[ids,None],-1.,1.)/len(ids)
                    dv1=(dv@ce.T)*(1-f1*f1)
                    dv0=(dv1@cc.T)*(1-f0*f0)
                    grad=grad+(u0.T@dv0,dv0.sum(0),f0.T@dv1,dv1.sum(0),f1.T@dv,dv.sum(0))
                    norm=sqrt(sum(float(np.sum(l*l))for l in grad));tick+=1
                    rate=lr*sqrt(1-.999**tick)/(1-.9**tick)
                    for j,d in enumerate(grad):
                        if norm>.62:d*=.62/norm
                        mu=momentum[j];var=sq[j]
                        mu*=.9;mu+=.1*d
                        var*=.999;var+=.001*d*d
                        weighted[j]-=rate*mu/(np.sqrt(var)+1.e-6)
                    losses.append([-float(mean.mean()),float(np.abs(ratio-1.).mean()),norm])
            row.update(loss=np.mean(losses,axis=0).tolist(),value=float(v.mean()))
            history.append(row)
        if e%cfg.save==0 or e==cfg.steps:
            row,*_=collect(e,True)
            dest=out/f'net{e}.npz';np.savez_compressed(dest,**dict(zip('AaBbCc',p)))
            saved[str(e)]=sha(dest)
            elapsed=round(time.perf_counter()-start,3)
            data=dict(**desc,history=history,validation=validation,elapsed=elapsed,steps=e*400*n,checkpoints=saved)
            save(out/'current.json',data)
            print(cfg.out,e,'train',round(float(np.mean([h['mean']for h in history[-cfg.save:]])),3)if e else '-','deterministic',row['mean'],'zero',row['zeros'],'seconds',elapsed,flush=True)
    save(complete,data)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('out');p.add_argument('m',type=int);p.add_argument('method');p.add_argument('group')
    p.add_argument('--shape',type=int,nargs=4,default=[160,80,48,7])
    p.add_argument('--load');p.add_argument('--plus')
    for k,d in dict(n=48,steps=1800,save=100,seed=5827231,mb=1200,epochs=3,script=.13,low=.79,high=1.23,ent=.028,lr=.0026,lam=.968,gamma=.994,drop=.005,jam=.016,cost=.004,shape_reward=1.,tail=.17,vf=.3,guard=4800,clone=.017).items():
        p.add_argument('--'+k,type=type(d),default=d)
    cfg=p.parse_args()
    train(cfg)


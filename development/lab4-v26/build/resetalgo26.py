"""Finite-horizon semi-Markov PPO over kitchen tasks with observable per-episode context."""
from lab25 import *
from bench25 import file
from core import kitchen
from dynamics import initial,encode
import ctypes as c,argparse
from math import sqrt
ACT=D/'act'
I,U=c.c_int,c.c_void_p
def lib(name):
    dll=c.CDLL(str(ACT/(name+('.dll'if os.name=='nt'else'.so'))))
    for n,args,ret in [('prepare24',[I,I,I,U,U,I],I),('setup25',[],None),('bank24',[I,U],None),
                       ('roll25',[I,I,I]+[U]*8,I),('trace25',[U,I,I,I,U,c.c_float,I,U,U],I)]:
        fn=getattr(dll,n);fn.argtypes=args;fn.restype=ret
    return dll
def joined(data):
    return np.ascontiguousarray(np.concatenate([w.ravel()for w in data]),'f')
def pad(p,length):
    with np.load(p,allow_pickle=False)as z:
        if 'actor_0.kernel'in z.files:
            A,a,B,b,C,d=(z[n]for n in ('actor_0.kernel','actor_0.bias','actor_1.kernel','actor_1.bias','policy.kernel','policy.bias'))
        else:
            v,a,B,b,C,d=(z[n]for n in 'AaBbCc')
            A=np.zeros((length*26,len(a)),'f')
            A[z['idx']]=v*z['scale'][:,None]
            C=C[:,:6];d=d[:6]
    assert A.shape==(length*26,len(a))and len(a)==len(b)<=96 and C.shape==(len(a),6),p
    t=96-len(a)
    return joined((np.pad(A,((0,0),(0,t))),np.pad(a,(0,t)),np.pad(B,((0,t),(0,t))),np.pad(b,(0,t)),np.pad(C,((0,t),(0,0))),d))
def names(m,group):
    if group=='blend':
        return names(m,'rotary') + names(m,'stress')+['live4-128','live5-160','live6-192']+[n for n in names(m,'raw')if file(m,n).exists()]
    if group=='alternate':
        return names(m,'ppo') + [f'live{v}-{k}'for v in (4,5,6)for k in (128,160,192)if file(m,f'live{v}-{k}').exists()]+[n for n in names(m,'raw') if file(m,n).exists()]
    if group=='connected':
        return names(m,'long')+names(m,'ppo')+names(m,'long')
    if group=='rotary':
        return [f'pg24_{v}'for v in (*range(1,9),*range(31,35),11,13,15,19,16,17) if file(m,'pg24_'+str(v)).exists()]
    if group=='track':return names(m,'rotary') + names(m,'stress')
    if group=='bare':return [f'pg24_{v}'for v in (*range(1,9),*range(31,35)) if file(m,f'pg24_{v}').exists()]
    if group=='pass':
        results=[]
        for v in (10,13,15,16,18,19,20,24,28,32,33,34,35):
            for k in (32,64,96,128):
                if (D/'partners'/f'peer_{m}_{v}'/f'net{k}.npz').exists() and not ((v in (32,33))and k>96) and (v!=34 or k<=64):
                    results.append(f'live{v}-{k}')
        return results+['live11-32','live26-32','live12-32','live27-64']
    if group=='accept':
        return [f'live{v}-{k}'for v in (10,13,15,16,18,19,20,24,28,32,33,34,35,36,37)for k in (32,64,96)if file(m,f'live{v}-{k}').exists()]
    if group=='long':
        return [f'live{v}-{k}'for v in (32,33,34,35,36,37,38,39)for k in (0,32,64,96)if file(m,f'live{v}-{k}').exists()]
    if group=='stress':
        return ['live0-128','live1-160','live2-128','live3-96','live0-32','live1-64']
    if group=='ppo':
        return [f'live{v}-{k}'for v in range(7)for k in (0,32,64,96,128)if file(m,f'live{v}-{k}').exists()]
    typ=[f'pg24_{v}'for v in [11,12,13,14,15,19,20,21,22]]
    other=[f'{d}-{g}-{k}'for d in ['serve','supply']for g in (0,1,2)for k in (112,168)]
    scratch=[f'scratch-{s}-{k}'for s in (0,1)for k in (56,80,96)]+[f'wide-{s}-{k}'for s in (3,4)for k in (112,144,200)]
    if group=='meals':return typ
    if group=='raw':return scratch+other
    if group=='mix':return typ+other+scratch+names(m,'ppo')
    raise ValueError(group)
def setup(dll,m,actors):
    spec=public()[m];o=initial(spec,37)
    k=kitchen(o);grid=np.ascontiguousarray(np.array(o['objects'],'i').ravel())
    assert dll.prepare24(1,k.w,len(grid),grid.ctypes.data,None,0)in(1,2)
    dll.setup25()
    if actors:
        weights=joined(pad(file(m,name),len(grid)) for name in actors)
        dll.bank24(len(actors),weights.ctypes.data)
    pos=[]
    for j in range(360):
        z=encode(k,initial(spec,54931+j))
        pos.append(z[:2] if j%2==0 else z[1::-1])
    return np.array(pos,'i')
def randomnet(rng,shape):
    p=[]
    for i,j,w in ((shape[0],shape[1],1.07),(shape[1],shape[2],1.14),(shape[2],shape[3]+1,.15)):
        a=(rng.standard_normal((i,j))*w/math.sqrt(i)).astype('f')
        if j==shape[3]+1:a[:,shape[3]]*=5
        p.extend([a,np.zeros(j,'f')])
    return p
def forward(x,h,p):
    a=np.tanh(x@p[0]+p[1]);b=np.tanh(a@p[2]+p[3]);out=b@p[4]+p[5]
    logits=out[:,:-1]+h
    z=np.exp(logits-logits.max(1,keepdims=True))
    return a,b,z/z.sum(1,keepdims=True),out[:,-1]
def train(cfg):
    guard(cfg.guard)
    start=time.perf_counter()
    rng=np.random.default_rng(cfg.seed)
    dll=lib(cfg.method)
    roster=names(cfg.m,cfg.group)
    if cfg.plus:roster+=names(cfg.m,cfg.plus)
    N=len(roster);assert N
    pool={n:sha(file(cfg.m,n)) for n in roster}
    starts=setup(dll,cfg.m,roster)
    nx,ny,nz,na=cfg.shape
    code={p.name:sha(p)for p in [A/'gym24.cpp',ACT/'rerun26.h',ACT/'prefix25.h',ACT/(cfg.method+'.cpp'),D/'resetalgo26.py',D/'relaunch26.py']}
    out=ACT/cfg.out
    out.mkdir(exist_ok=True,parents=True)
    desc=dict(config=vars(cfg),pool=pool,source=code)
    complete=out/'done.json'
    if complete.exists():
        saved=read(complete);assert all(saved[k]==v for k,v in desc.items())
        return
    p=randomnet(rng,cfg.shape)
    if cfg.load:
        with np.load(ACT/cfg.load,allow_pickle=False)as f:p=[f[k]for k in 'AaBbCc']
    momentum=[np.zeros_like(v)for v in p]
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
        assert np.all(np.add.reduceat(y[:,4],first)+y[first,1]==400)
        totals=np.add.reduceat(y[:,5:],first)
        values=totals[:,3]+totals[:,7]
        events=totals.sum(0).astype(int)
        row=dict(epoch=epoch,count=used,mean=round(float(values.mean()),4),zeros=int((values==0).sum()),events=events.tolist(),steps=400*n)
        if mode:
            row['per_episode']=values.astype(int).tolist()
            validation.append(row)
        return row,x,h,y,first
    for e in range(cfg.steps+1):
        if e:
            if e%32==0 and available()<cfg.guard-1300:guard(cfg.guard-600)
            row,x,h,y,first=collect(e,False)
            _,_,before,v=forward(x,h,p)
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
                    prob[pick]-=1.
                    dz=np.empty((len(ids),na+1),'f')
                    dz[:,:na]=prob*value[:,None]+delta
                    dz[:,na]=cfg.vf*np.clip(u-returns[ids],-1.,1.)
                    dz/=len(ids)
                    db=(dz@p[4].T)*(1-b*b)
                    da=(db@p[2].T)*(1-a*a)
                    grad=(obs.T@da,da.sum(0),a.T@db,db.sum(0),b.T@dz,dz.sum(0))
                    norm=sqrt(sum(float(np.sum(l*l))for l in grad));tick+=1
                    rate=lr*sqrt(1-.999**tick)/(1-.9**tick)
                    for j,d in enumerate(grad):
                        if norm>.62:d*=.62/norm
                        mu=momentum[j];var=sq[j]
                        mu*=.9;mu+=.1*d
                        var*=.999;var+=.001*d*d
                        p[j]-=rate*mu/(np.sqrt(var)+1.e-6)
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
    for k,d in dict(n=48,steps=1800,save=100,seed=5827231,mb=1200,epochs=3,script=.13,low=.79,high=1.23,ent=.028,lr=.0026,lam=.968,gamma=.994,drop=.005,jam=.016,cost=.004,shape_reward=1.,tail=.17,vf=.3,guard=3250).items():
        p.add_argument('--'+k,type=type(d),default=d)
    cfg=p.parse_args()
    train(cfg)

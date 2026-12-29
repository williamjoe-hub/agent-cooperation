"""Finite-horizon semi-Markov PPO over kitchen tasks with observable per-episode context."""
from lab27 import *
from loss27 import next_events,split_grad,surprise
from shadowdata26 import model as file
from core import kitchen
from dynamics import initial,encode
import ctypes as c,argparse
from math import sqrt
SOURCE=D/'act'
ACT=D27/'act'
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
    if group=='predict':return names(m,'bare')*2+names(m,'rotary')+names(m,'raw')[::3]
    if group=='diverse':return names(m,'ensemble')+names(m,'bare')[::2]+names(m,'raw')[2::4]
    if group=='ensemble':
        return names(m,'ppo')+names(m,'stress')+(names(m,'rooms')[len(names(m,'ppo')):][:10] if m==9 else [])+names(m,'raw')[::4]
    if group=='pure':
        return names(m,'ppo')+names(m,'ppo')[::2]+names(m,'stress')*2
    if group=='strain':
        return names(m,'rotary')*2+names(m,'raw')[::3]+names(m,'stress')
    if group=='even':
        return names(m,'rotary')+names(m,'raw')[:12]+names(m,'ppo')+names(m,'stress')
    if group=='chill':
        return names(m,'raw')*2+names(m,'rotary')+names(m,'stress')[:2]
    if group=='alley':
        return names(m,'corner')+names(m,'raw')[::4]+names(m,'rotary')
    if group=='pilot':
        return names(m,'ppo')+names(m,'ppo')[::3]+names(m,'rotary')[:9]
    if group=='kitchen':
        return names(m,'ppo')+names(m,'raw')[::4]+names(m,'stress')
    if group=='weak':
        return names(m,'rotary')+names(m,'rotary')[8:]+names(m,'stress')+names(m,'ppo')[::4]
    if group=='rooms':
        return names(m,'ppo')+[f'mate{j}-{t}'for j in (0,1)for t in (0,32,64,96,128)]+names(m,'stress')+names(m,'ppo')[::4]
    if group=='corner':
        return [f'pg_{k}_{b}'for k in ['aurora','mosaic','garden']for b in range(6)]+[f'pg24_{k}'for k in [11,13,15,19,22]]+names(m,'rotary')[:6]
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
    code={p.name:sha(p)for p in [A/'gym24.cpp',SOURCE/'partner.h',SOURCE/'prefix25.h',ACT/(cfg.method+'.cpp'),Path(__file__),ACT/'pace27.h',ACT/'lookbase.h',SOURCE/'skills26.h',SOURCE/'miniroom26.h',ACT/(cfg.method+'.dll')]}
    code['loss27.py']=sha(D27/'loss27.py')
    if cfg.load:code[cfg.load]=sha(SOURCE/cfg.load)
    out=ACT/cfg.out
    out.mkdir(exist_ok=True,parents=True)
    desc=dict(config=vars(cfg),pool=pool,source=code)
    complete=out/'done.json'
    if complete.exists():
        saved=read(complete);assert all(saved[k]==v for k,v in desc.items())
        return
    p=randomnet(rng,cfg.shape)
    if cfg.load:
        with np.load(SOURCE/cfg.load,allow_pickle=False)as f:p=[f[k]for k in 'AaBbCc']
    if p[0].shape[0]<nx:p[0]=np.pad(p[0],((0,nx-p[0].shape[0]),(0,0)))
    assert all(v.shape==u.shape for v,u in zip(p,randomnet(rng,cfg.shape)))
    # The critic alone sees the sampled training partner and temperature.
    # The actor receives the same per-round observation as in the submitted version.
    teacher=[v.copy()for v in p]
    ID=N+10
    critic=[v.copy()for v in p]
    critic[0]=np.pad(critic[0],((0,ID),(0,0)))
    critic[4]=critic[4][:,-1:].copy();critic[5]=critic[5][-1:].copy()
    aux=[(rng.standard_normal((nz,30))*.042).astype('f'),np.full(30,-1.25,'f')]
    weighted=p+critic+aux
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
            scores=surprise(adv,y,first,counts)
            targets=next_events(y,first,counts)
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
                    ref,auxgrads=split_grad(b,aux,targets[ids],cfg.future*(1.-.56*frac))
                    db=(dz@p[4].T+ref)*(1-b*b)
                    da=(db@p[2].T)*(1-a*a)
                    grad=(obs.T@da,da.sum(0),a.T@db,db.sum(0),b.T@dz,dz.sum(0))
                    u0=xx[ids]
                    f0=np.tanh(u0@ca+cb);f1=np.tanh(f0@cc+cd)
                    dv=cfg.vf*np.clip(f1@ce+cf-returns[ids,None],-1.,1.)/len(ids)
                    dv1=(dv@ce.T)*(1-f1*f1)
                    dv0=(dv1@cc.T)*(1-f0*f0)
                    grad=grad+(u0.T@dv0,dv0.sum(0),f0.T@dv1,dv1.sum(0),f1.T@dv,dv.sum(0))+auxgrads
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
    for k,d in dict(future=.48,n=48,steps=1800,save=100,seed=5827231,mb=1200,epochs=3,script=.13,low=.79,high=1.23,ent=.028,lr=.0026,lam=.968,gamma=.994,drop=.005,jam=.016,cost=.004,shape_reward=1.,tail=.17,vf=.3,guard=4800,clone=.017).items():
        p.add_argument('--'+k,type=type(d),default=d)
    cfg=p.parse_args()
    train(cfg)


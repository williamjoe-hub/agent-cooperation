"""Policy improvement by comparing two continuations of the same training trajectory."""
from scheduletrain29 import *
from drivetrain29 import policy_for
F=c.c_float
def lib(m):return BUILD/('trialroom29.dll' if m==9 else 'trialhall29.dll')
def load_dll(m,actors):
    dll=c.CDLL(str(lib(m)))
    I=c.c_int;U=c.c_void_p
    for name,args,ret in [('prepare24',[I,I,I,U,U,I],I),('setup25',[],None),('bank24',[I,U],None),
        ('confirm29',[U,I],None),('branches29',[I]*4+[U]*7+[F,F],I),
        ('trialReplay',[I]+[U]*6+[F,F],I),('policyCheck',[U]+[I]*3+[U]*5+[F,F],I)]:
        fn=getattr(dll,name);fn.argtypes=args;fn.restype=ret
    if actors is None:return dll
    tr.file=locate
    starts=tr.setup(dll,m,actors)
    install(dll,m)
    return dll,starts
def assign(dll,m,actor):
    top=get_net(policy_for(m,actor),m)
    if actor=='anchor':top[5][18:24]=-120
    macro=tr.joined(top)
    dll.confirm29(macro.ctypes.data,int(m in (4,6,9)))
    return top
def build(d,rng):
    def pair(j,k,factor):
        return [(rng.normal(size=(j,k))*(factor/math.sqrt(j))).astype('f'),np.zeros(k,'f')]
    p=pair(d,96,1.6)+pair(96,48,1.35)+pair(48,25,.077)
    p[-1][:24]=-.32
    return p
def improve(cfg):
    budget(cfg.guard)
    start=time.perf_counter()
    where=BUILD/'nets'/cfg.name;where.mkdir(exist_ok=True,parents=True)
    assert not (where/'current.json').exists()
    rng=np.random.default_rng(cfg.seed)
    m=cfg.m
    actors=pool(m,cfg.group);names=list(dict.fromkeys(actors))
    probs=np.array([names.index(a)for a in actors],'i')
    n=cfg.n;d=width(m)+576
    forks=cfg.forks
    assert n%2==0 and 3<=forks<=48
    dll,starts=load_dll(m,names)
    initial=policy_for(m,cfg.actor)
    macro=assign(dll,m,cfg.actor)
    assert d==len(macro[0])+96
    code=memo([initial,AC/f'forecast{m}.npz',BUILD/'trial29.hpp',lib(m),BUILD/'schedule29.hpp',BUILD/'jointtimes29.inc',BUILD/'scheduletrain29.py',
        BUILD/'drivetrain29.py',Path(__file__),OLDB/'train27.py',D26/'act'/'partner.h',D26/'coach'/'gym24.cpp'])
    info=dict(config=vars(cfg),roster=actors,peers={n:sha(locate(m,n))for n in names},code=code)
    p=build(d,rng)
    smooth=[v.copy()for v in p]
    mu=[np.zeros_like(v)for v in p];sigma=[np.zeros_like(v)for v in p]
    capacity=cfg.bank
    cache=np.empty((capacity,d),'f')
    store=np.empty((capacity,14),'f')
    xbuf=np.empty((n*forks,d),'f');rbuf=np.empty((n*forks,14),'f');out=np.zeros((n,3),'i')
    size=cursor=tick=steps=total=0
    history=[];snap=[];checkpoints={}
    def collect(step,val=False):
        nonlocal size,cursor,steps,total
        g=np.random.default_rng(634823+m*25427) if val else rng
        pairs=starts[g.integers(len(starts),size=n)]
        peer=probs[g.integers(len(probs),size=n)]
        temp=g.uniform(cfg.low,cfg.high,size=n).astype('f')
        active=val or step>cfg.dagger and rng.random()<cfg.ratio
        raw=tr.joined(smooth)
        if val:
            peer=np.array(np.linspace(0,len(names)-1,n),'i');temp[:]=1.
        count=dll.branches29(int(g.integers(1,1<<30)),n,1 if val else forks,cfg.horizon,
                    *(a.ctypes.data for a in (pairs,peer,temp,xbuf,rbuf,out)),raw.ctypes.data if active else None,cfg.cutoff,cfg.slope)
        assert 0<=count<=n*forks
        info=rbuf[:count]
        searches=int(info[:,4].sum())*2
        row=dict(step=step,n=count,mean=round(float(out[:,0].mean()),4),orders=out[:,0].tolist(),team=peer.tolist(),
                 active=active,decisions=int(out[:,1].sum()),changed=int(out[:,2].sum()),
                 steps=n*400+searches,matched_orders=info[:,6:8].sum(0).astype(int).tolist())
        if val:snap.append(row);return
        history.append(row);steps+=row['steps'];total+=count
        ids=(cursor+np.arange(count))%capacity
        cache[ids]=xbuf[:count];store[ids]=info
        size=min(size+count,capacity);cursor=(cursor+count)%capacity
        assert count>=n*forks*.54 and np.isfinite(xbuf[:count]).all() and np.isfinite(info).all()
    def learn(step):
        nonlocal tick
        collect(step)
        pct=step/cfg.steps
        lr=cfg.lr*(1-pct*.67)
        for _ in range(cfg.updates):
            ix=rng.integers(size,size=cfg.mb)
            x=cache[ix];r=store[ix]
            a=np.tanh(x@p[0]+p[1]);b=np.tanh(a@p[2]+p[3]);y=b@p[4]+p[5]
            trg=r[:,5]*cfg.mult
            action=r[:,3].astype(int)
            idx=np.arange(len(x)),action
            err=y[idx]-trg
            dy=np.clip(y+.26,-1,1)*(cfg.pull/24.)
            dy[:,24]=0
            dy[idx]+=np.clip(err,-2.9,2.9)
            g=grad(p,x,a,b,dy/len(x))
            tick+=1
            rate=lr*math.sqrt(1-.999**tick)/(1-.9**tick)
            for j,dx in enumerate(g):
                mu[j]*=.9;mu[j]+=.1*dx
                sigma[j]*=.999;sigma[j]+=.001*dx*dx
                p[j]-=rate*mu[j]/(np.sqrt(sigma[j])+1.e-6)
            frac=max(.019,1./tick)
            for q,w in zip(smooth,p):
                q*=1.-frac;q+=w*frac
    for step in range(cfg.steps+1):
        if step:
            if step%8==0:budget(2480)
            learn(step)
        if step%cfg.save==0 or step==cfg.steps:
            collect(step,True)
            path=where/f'net{step}.npz'
            np.savez_compressed(path,**dict(zip('AaBbCc',smooth)))
            checkpoints[step]=sha(path)
            elapsed=round(time.perf_counter()-start,2)
            desc=dict(**info,history=history,validation=snap,checkpoints=checkpoints,seconds=elapsed,env_steps=steps,branches=total)
            save(where/'current.json',desc)
            row=snap[-1]
            print(cfg.name,step,total,'pairs',steps,'steps','check',row['mean'],'changes',row['changed'],row['decisions'],'seconds',elapsed,flush=True)
    save(where/'done.json',desc)
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('m',type=int);ap.add_argument('name')
    for k,d in dict(actor='anchor',group='robust',steps=1240,n=22,forks=14,horizon=106,save=124,low=.84,high=1.18,
        lr=.00165,seed=4137529,mb=256,bank=19520,updates=5,dagger=200,ratio=.33,cutoff=.18,slope=.025,mult=5.2,
        pull=.048,guard=2950).items():ap.add_argument('--'+k,type=type(d),default=d)
    improve(ap.parse_args())


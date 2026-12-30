"""Fit a difference in expected *delivered* orders by branching at a single option.
Only the inference policy and decision head go in the submission, never the simulator.
"""
from assist29 import *
def module(m):
    return BUILD/('ripple29.dll' if m==9 else 'amend29.dll')
def entry(m):
    dll=c.CDLL(str(module(m)));I=c.c_int;U=c.c_void_p
    for name,args,ret in [('prepare24',[I,I,I,U,U,I],I),('setup25',[],None),('bank24',[I,U],None),
        ('pairs29',[I]*4+[U]*7,I),('pairedReplay',[I]+[U]*6+[I],I)]:
        fn=getattr(dll,name)
        fn.argtypes=args;fn.restype=ret
    return dll
def anchor(m,which):
    if which=='anchor':return pretrained(m)
    name=which.rstrip('0123456789');return BUILD/'nets'/name/('net'+which[len(name):]+'.npz')
def learners(m,g):
    if g in ('strong','weak','even'):return pool(m,g)
    if g=='skill':
        experts=tr.names(m,'pure')+[v for v in pool(m,'strong')if v.startswith('mix')and int(v.split('-')[-1])<=544]
        if m==9:experts+=tr.names(m,'rooms')
        return experts
    if g=='varied':
        return pool(m,'strong')+pool(m,'even')[1::2]+tr.names(m,'pilot')
    raise ValueError(g)
def generate(cfg):
    budget(cfg.guard)
    m=cfg.m
    t0=time.perf_counter()
    out=BUILD/'nets'/cfg.out;out.mkdir(exist_ok=True,parents=True)
    assert not (out/'current.json').exists()
    source=anchor(m,cfg.prior)
    roster=learners(m,cfg.group)
    assert not any(n.startswith(('live64','live65','live66','live67','spar','mix15'))for n in roster)
    actors=list(dict.fromkeys(roster))
    samples=np.array([actors.index(a)for a in roster],'i')
    dll=entry(m)
    tr.file=locate;initial=tr.setup(dll,m,actors)
    install(dll,m)
    net=tr.joined(get_net(source,m))
    rng=np.random.default_rng(cfg.seed)
    NX=width(m)+128;D=NX+80
    row=cfg.batch;forks=cfg.forks;n=row*forks
    desc=dict(config=vars(cfg),roster=roster,peers={a:sha(locate(m,a))for a in actors},code=memo([source,module(m),Path(__file__),BUILD/'branch29.hpp',BUILD/'history29.hpp',BUILD/'assist29.py',OLDB/'train27.py']))
    x=np.empty((n,D),'f');s=np.empty((n,12),'f');total=np.empty(row,'i')
    def collect(g):
        starts=initial[g.integers(0,len(initial),row)]
        actors=samples[g.integers(0,len(samples),row)]
        temp=g.uniform(.82,1.18,row).astype('f')
        size=dll.pairs29(int(g.integers(1,1<<30)),row,forks,cfg.shake,*(a.ctypes.data for a in (starts,actors,temp,net,x,s,total)))
        assert 0<size<=n and np.isfinite(x[:size]).all() and np.isfinite(s[:size]).all()
        raw=s[:size]
        i,j=raw[:,0].astype('i'),raw[:,1].astype('i')
        assert np.all(i!=j) and (x[np.arange(size),NX+54+i]==1).all()
        delta=raw[:,5]-raw[:,4]
        # The full realized order difference remains the target in the last minute.
        # Earlier on, combine partial progress at several horizons as control variates.
        progress=raw[:,7:11]@np.asarray([.31,.32,.24,.13],'f')
        alpha=cfg.discount*np.clip((400.-raw[:,2]-40.)/95.,0.,1.)
        targets=np.clip(delta+(progress-delta)*alpha,-2.2,2.2)
        return x[:size],raw,i,j,targets
    def layer(d,k,std):
        return [(rng.normal(size=(d,k))*(std/math.sqrt(d))).astype('f'),np.zeros(k,'f')]
    q=layer(D,80,1.45)+layer(80,48,1.1)+layer(48,19,.055)
    q[0][NX:]*=2.
    slow=[v.copy() for v in q]
    mu=[np.zeros_like(v)for v in q];var=[w.copy()for w in mu];tick=0
    def update(obs,i,j,y,lr):
        nonlocal tick
        a,b,c,d,e,f=q
        l=np.tanh(obs@a+b);u=np.tanh(l@c+d);z=u@e+f
        r=np.arange(len(i))
        diff=z[r,j]-z[r,i]
        w=np.clip(diff-y,-.71,.71)
        dz=z*.0007
        dz[r,j]+=w;dz[r,i]-=w
        grads=grad(q,obs,l,u,dz/len(i))
        tick+=1;rate=lr*math.sqrt(1.-.997**tick)/(1.-.9**tick)
        for k,(p,g) in enumerate(zip(q,grads)):
            mu[k]*=.9;mu[k]+=.1*g;var[k]*=.997;var[k]+=.003*g*g
            adj=rate*mu[k]/(np.sqrt(var[k])+1e-6)
            if k==0:adj[:NX]*=.48
            p-=adj
        decay=min(.993,1.-1./tick)
        for a,b in zip(slow,q):a*=decay;a+=b*(1.-decay)
    valid=[tuple(v.copy()for v in collect(np.random.default_rng(7381091+9*k+cfg.seed%2017)))for k in range(4)]
    def report():
        sums=[]
        a,b,c,d,e,f=slow
        for obs,raw,i,j,y in valid:
            z=np.tanh(np.tanh(obs@a+b)@c+d)@e+f;r=np.arange(len(i))
            value=z[r,j]-z[r,i];change=raw[:,5]-raw[:,4]
            sums.extend(np.array([value,y,change,raw[:,6],raw[:,2]]).T)
        w,y,order,gap,t=np.stack(sums).T
        k=(w>.05+.014*gap)
        return dict(rmse=round(float(np.mean((y-w)**2)**.5),5),corr=round(float(np.corrcoef(w,y)[0,1]),4),n=int(k.sum()),
                gain=round(float(y[k].sum()),3),orders=int(order[k].sum()),wins=int((order>0).sum()),samples=len(y))
    history=[];marks={};checks=[]
    for step in range(cfg.steps+1):
        if step:
            if step%12==0:budget(cfg.guard-220)
            obs,raw,i,j,y=collect(rng)
            history.append([step,int(total.sum()),len(y),int((raw[:,5]>raw[:,4]).sum()),int((raw[:,5]<raw[:,4]).sum()),int(400*row+np.sum(400-raw[:,2]))])
            lr=cfg.lr*(1.-.76*step/cfg.steps)
            for _ in range(cfg.epochs):
                order=rng.permutation(len(i))
                for k in range(0,len(i),cfg.mb):
                    a=order[k:k+cfg.mb];update(obs[a],i[a],j[a],y[a],lr)
        if step%cfg.save==0 or step==cfg.steps:
            path=out/f'net{step}.npz';np.savez_compressed(path,**dict(zip('AaBbCc',slow)))
            marks[step]=sha(path)
            check=report();checks.append(dict(step=step,**check))
            sec=round(time.perf_counter()-t0,2)
            done=dict(**desc,history=history,checkpoints=marks,validation=checks,seconds=sec,env_steps=sum(r[-1]for r in history))
            save(out/'current.json',done)
            print(cfg.out,step,sec,check,'steps',done['env_steps'],flush=True)
    save(out/'done.json',done)
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('m',type=int);ap.add_argument('out')
    ap.add_argument('--prior',default='anchor');ap.add_argument('--group',default='varied')
    for k,d in dict(seed=23467163,steps=2400,batch=24,mb=160,epochs=2,forks=15,save=300,shake=0,lr=.0017,discount=.79,guard=2550).items():
        ap.add_argument('--'+k,type=type(d),default=d)
    generate(ap.parse_args())


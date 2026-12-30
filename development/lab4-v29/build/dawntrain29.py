"""Paired, privileged-critic PPO with behavioral summaries for a partially observed teammate."""
from common29 import *
import argparse,ctypes as c,math
import train27 as tr
from predictor27 import install,width
origin=tr.file
AC=OLDB/'act'
B28=TOP/'lab4-v28'/'build'
STEMS={9:'zenith210',1:'silica7',4:'wall2700',6:'turquoise8',7:'lilac5'}
def pretrained(m):return BASE/'src'/('pace27_'+STEMS[m]+'.npz')
def locate(m,peer):
    if peer.startswith('mix'):
        k,j=map(int,peer[3:].split('-'))
        assert k in (118,119,120,121,131,132,133,134,151,152)
        root=B28 if k<130 else BUILD
        kind='validation' if k>=150 else 'training'
        return root/kind/f'peer_{m}_{k}'/f'net{j}.npz'
    return origin(m,peer)
def pool(m,option):
    regular=tr.names(m,'ppo')
    older=tr.names(m,'rotary')+tr.names(m,'raw')[1::3]
    if m==9:regular+=tr.names(m,'rooms')[len(regular):][:10]
    experts=[f'mix{k}-{j}'for k in (118,119,120,121,131,132,133,134) for j in (48,112,208,352,384,544,576,704,768,800,960,1024) if locate(m,f'mix{k}-{j}').is_file()]
    hard=[v for v in experts if int(v.split('-')[1])>=208]
    if option=='even':result=regular+experts+older[::3]+regular[::2]
    elif option=='strong':result=regular+regular[::2]+tr.names(m,'stress')*2+experts[::2]
    elif option=='robust':result=regular+tr.names(m,'stress')+hard+regular[::2]+older[::5]
    elif option=='weak':result=hard*2+older+regular[::4]
    elif option=='slow':result=older*2+hard+regular[::5]
    else:raise KeyError(option)
    assert all(not x.startswith(('live64','live65','live66','live67','live70','spar','mix15')) for x in result)
    return result
def get_net(p,m):
    with np.load(p,allow_pickle=False)as z:w=[z[k]for k in 'AaBbCc']
    n=width(m)+480
    if w[0].shape[0]<n:w[0]=np.pad(w[0],((0,n-w[0].shape[0]),(0,0)))
    if w[5].size==19:
        choice=np.array([*range(18),3,4,0,2,10,11,18])
        w[4]=w[4][:,choice].copy()
        w[4][:,18:24]*=.56
        w[5]=w[5][choice].copy()
        w[5][18:24]=np.array([-1.55,-1.55,-1.42,-1.42,-1.75,-1.75])
    assert w[0].shape==(n,80) and w[4].shape==(48,25)
    return w
def load(m,actors):
    path=BUILD/('dawnroom29.dll' if m==9 else 'dawnhall29.dll')
    dll=c.CDLL(str(path))
    I=c.c_int;U=c.c_void_p
    for name,args,ret in [('prepare24',[I,I,I,U,U,I],I),('setup25',[],None),('bank24',[I,U],None),
        ('tutorial29',[I]*4+[U]*10+[I],I),('check29',[U,I,I,I,U,U,U],I)]:
        fn=getattr(dll,name);fn.argtypes=args;fn.restype=ret
    tr.file=locate
    starts=tr.setup(dll,m,actors)
    install(dll,m)
    return dll,starts
def grad(p,x,a,b,dz):
    db=(dz@p[4].T)*(1-b*b);da=(db@p[2].T)*(1-a*a)
    return [x.T@da,da.sum(0),a.T@db,db.sum(0),b.T@dz,dz.sum(0)]
def run(cfg):
    budget(cfg.guard)
    start=time.perf_counter()
    m=cfg.m;n=cfg.n;assert n%4==0
    where=BUILD/'nets'/cfg.name
    where.mkdir(exist_ok=True,parents=True)
    assert not (where/'current.json').exists()
    rng=np.random.default_rng(cfg.seed)
    actors=pool(m,cfg.group)
    names=list(dict.fromkeys(actors))
    probs=np.array([names.index(a)for a in actors],'i')
    count=len(names)
    initial=pretrained(m)if cfg.load is None else AC/(cfg.load+'.npz')
    p=get_net(initial,m)
    anchor=get_net(initial,m)
    if cfg.load is None:anchor[5][18:24]=-120
    frozen=tr.joined(anchor)
    provenance=memo([initial,pretrained(m),AC/f'forecast{m}.npz',BUILD/'schedule29.hpp',BUILD/'dawn29.hpp',BUILD/'dawnbuild29.py',BUILD/'schoolstarts'/f'm{m}.json',BUILD/'jointtimes29.inc',BUILD/'schedules29.py',BUILD/'forecast29.inc',Path(__file__),
        BUILD/('dawnroom29.dll' if m==9 else 'dawnhall29.dll'),OLDB/'train27.py',D26/'act'/'partner.h',D26/'coach'/'gym24.cpp'])
    info=dict(config=vars(cfg),roster=actors,peers={name:sha(locate(m,name))for name in names},code=provenance)
    dll,starts=load(m,names)
    warm=BUILD/'schoolstarts';sources=read(warm/f'm{m}.json')
    snapshots=[]
    for who in names:
        path=warm/f'{m}-{who}.npz'
        assert sha(path)==sources['hashes'][who] and sources['config']['peers'][who]==sha(locate(m,who))
        snapshots.append(np.load(path)['tr'])
    library=np.stack(snapshots)
    prefix=library.shape[3]
    assert library.shape[1]==2 and prefix==18
    assert cfg.limit<=350 and cfg.minend>prefix+8 and cfg.limit>=cfg.end
    roll=0

    d=width(m)+480
    xbuf=np.empty((400*n,d),'f');hbuf=np.empty((400*n,24),'f');rbuf=np.empty((400*n,18),'f');lens=np.zeros(n,'i')
    teacher=[v.copy()for v in p]
    # Give only the training critic a partner embedding. The actor always infers from past observations.
    q=[v.copy()for v in p]
    q[0]=np.pad(q[0],((0,count+2),(0,0)));q[4]=q[4][:,-1:].copy();q[5]=q[5][-1:].copy()
    weights=p+q
    mu=[np.zeros_like(v)for v in weights];sigma=[np.zeros_like(v)for v in weights]
    slow=[v.copy()for v in p]
    tick=0;history=[];sample=[];checkpoints={}
    def collect(step,validate=False):
        g=np.random.default_rng(381319+m*7919) if validate else rng
        peer=probs[g.integers(len(probs),size=n)]
        temp=g.uniform(cfg.low,cfg.high,size=n).astype('f')
        sel=g.integers(library.shape[2],size=n)
        side=np.arange(n)%2
        fixed=int(not validate)
        when=np.empty((n,3),'i')
        when[:,0]=g.choice([4,6,8,9,11,12,14,15,17],size=n)
        when[:,1]=g.integers(cfg.minend,cfg.end+1,size=n)
        when[:,2]=g.integers(cfg.limit,cfg.limit+42,size=n)
        if validate:
            peer=np.array(np.linspace(0,count-1,n),'i');temp[:]=1.;when[:]=[9,(cfg.minend+cfg.end)//2,142]
        else:
            for v in [peer,temp,sel,when]:
                v[2::4]=v[::4];v[3::4]=v[1::4]
        traces=library[peer,side,sel].copy()
        # Wait for visible behavioral deviations from a normal scripted trajectory.
        ok=(traces[:,:,4]==0)&(traces[:,:,5]>=2)
        shifted=np.where(ok.any(1),ok.argmax(1),prefix)
        when[:,0]=np.maximum(when[:,0],shifted)
        raw=tr.joined(slow if validate else p)
        size=dll.tutorial29(int(g.integers(1,1<<30)),n,int(validate),prefix,
                  *(a.ctypes.data for a in (traces,peer,temp,when,raw,frozen,xbuf,hbuf,rbuf,lens)),int(m!=7 and m!=1))
        assert 0<size<=400*n and size==lens.sum()
        z=rbuf[:size];x=xbuf[:size];h=hbuf[:size]
        first=np.cumsum(lens)-lens;assert np.all(np.add.reduceat(z[:,4],first)==when[:,2]-when[:,0])
        total=np.add.reduceat(z[:,5:],first)
        orders=total[:,3]+total[:,7]
        row=dict(step=step,n=size,mean=round(float(orders.mean()),4),orders=orders.astype(int).tolist(),team=peer.tolist(),events=total.sum(0).astype(int).tolist(),fixed=fixed,steps=int(z[:,4].sum()),windows=when.tolist())
        if validate:sample.append(row);return
        nonlocal roll
        history.append(row);roll+=row["steps"]
        guide=np.zeros((n,count+2),'f');guide[np.arange(n),peer]=3.2
        guide[:,-2]=(temp-1.)*4.;guide[:,-1]=np.arange(n)%2
        return x,h,z,first,guide
    def learn(step):
        nonlocal tick
        x,h,z,first,guide=collect(step)
        ratio=step/cfg.steps
        row=z[:,2].astype('i');action=z[:,0].astype('i')
        active=z[:,3];startstep=z[:,1].astype('i');timecost=z[:,4]
        ctx=np.concatenate([x,guide[row]],axis=1)
        _,_,prior,_=tr.forward(x,h,teacher)
        _,_,old,_=tr.forward(x,h,p)
        before=old[np.arange(len(x)),action]
        ca,cb,cc,cd,ce,cf=q
        v=(np.tanh(np.tanh(ctx@ca+cb)@cc+cd)@ce+cf).ravel()
        assert before[active>0].min()>0 and np.isfinite(v).all()
        scale=cfg.shaping*max(.12,1.-ratio)
        reward=z[:,5:]@np.array([.114*scale,.035*scale,.155*scale,1.0]*2+
                                 [-.0015,-.003,-.0009,-.0008,-.0012],'f')
        due=startstep+timecost
        bonus=1.+cfg.bonus*np.maximum(0.,1.-due/float(cfg.limit))
        reward*=bonus
        reward-=cfg.cost*timecost
        gamma=cfg.gamma**timecost
        delta=reward+gamma*np.roll(v,-1)-v
        end=first+lens-1;delta[end]=(reward-v)[end]
        decay=gamma*cfg.lam**(timecost**.74)
        adv=np.empty(len(x),'f');buf=np.zeros(n,'f')
        for j in range(int(lens.max())-1,-1,-1):
            valid=lens>j;pos=first[valid]+j
            adv[pos]=buf[valid]=delta[pos]+decay[pos]*buf[valid]
        returns=v+adv
        # Paired teammate draws give a lower-variance order difference across two continuations.
        board=np.zeros((n,401),'f');board[row,(startstep+timecost).astype('i')]=reward+cfg.cost*timecost
        board=np.cumsum(board,axis=1)
        def paired(dt):
            e=np.minimum(400,startstep+dt)
            return board[row,e]-board[row^2,e]
        lead=np.clip(.66*paired(400)+.23*paired(82)+.11*paired(43),-2.5,2.5)
        def normalize(v):
            sub=v[active>0];return (v-sub.mean())/max(.075,sub.std())
        scores=normalize(normalize(adv)*(1.-cfg.rel)+cfg.rel*normalize(lead))*active
        lr=cfg.lr*(1.-.84*ratio)
        for _ in range(cfg.epochs):
            shuffle=rng.permutation(len(x))
            for base in range(0,len(x),cfg.mb):
                ids=shuffle[base:base+cfg.mb]
                if len(ids)<cfg.mb//6:continue
                obs=x[ids];a,b,prob,_=tr.forward(obs,h[ids],p)
                valid=np.arange(len(ids)),action[ids]
                r=prob[valid]/np.maximum(before[ids],1.e-8)
                val=scores[ids]*r
                val[((val>0)&(r>1.17))|((val<0)&(r<.83))]=0.
                log=np.log(np.maximum(prob,1.e-10));ent=(prob*log).sum(1,keepdims=True)
                adjust=cfg.ent*(1.-.75*ratio)*prob*(log-ent)
                adjust+=cfg.clone*(1.-.6*ratio)*(prob-prior[ids])
                adjust*=active[ids,None]
                prob[valid]-=1
                dz=np.zeros((len(ids),25),'f')
                dz[:,:24]=(prob*val[:,None]+adjust)/len(ids)
                u=ctx[ids];f0=np.tanh(u@ca+cb);f1=np.tanh(f0@cc+cd)
                dv=.35*np.clip(f1@ce+cf-returns[ids,None],-1.3,1.3)/len(ids)
                g=grad(p,obs,a,b,dz)+grad(q,u,f0,f1,dv)
                norm=math.sqrt(sum(float(np.sum(j*j))for j in g))
                tick+=1;rate=lr*math.sqrt(1-.999**tick)/(1-.9**tick)
                for j,dv in enumerate(g):
                    if norm>.68:dv*=.68/norm
                    mu[j]*=.9;mu[j]+=.1*dv;sigma[j]*=.999;sigma[j]+=.001*dv*dv
                    adjust=rate*mu[j]/(np.sqrt(sigma[j])+1.e-6)
                    if j==0:adjust[:-480]*=cfg.adapt
                    elif j<6:adjust*=.62+cfg.adapt*.38
                    weights[j]-=adjust
        rho=min(.963,1.-1/(step+1))
        for w,t in zip(slow,p):
            w*=rho;w+=t*(1.-rho)
    for step in range(cfg.steps+1):
        if step:
            if step%20==0:budget(2450)
            learn(step)
        if step%cfg.save==0 or step==cfg.steps:
            collect(step,True)
            file=where/f'net{step}.npz'
            np.savez_compressed(file,**dict(zip('AaBbCc',slow)))
            checkpoints[step]=sha(file)
            elapsed=round(time.perf_counter()-start,2)
            desc=dict(**info,history=history,validation=sample,checkpoints=checkpoints,seconds=elapsed,env_steps=roll)
            save(where/'current.json',desc)
            print(cfg.name,step,'train',round(np.mean([h['mean']for h in history[-100:]]),4)if history else 0,
                'check',sample[-1]['mean'],'seconds',elapsed,flush=True)
    save(where/'done.json',desc)
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('m',type=int);ap.add_argument('name');ap.add_argument('--load')
    for k,d in dict(steps=2640,n=24,save=240,low=.79,high=1.22,lr=.00125,seed=3568412,mb=1336,
        group='even',rel=.19,ent=.018,clone=.036,shaping=.67,lam=.965,gamma=.995,cost=.002,
        epochs=2,adapt=.38,pair=3,guard=2820,minend=36,end=72,limit=117,bonus=1.4).items():ap.add_argument('--'+k,type=type(d),default=d)
    run(ap.parse_args())


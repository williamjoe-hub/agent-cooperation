"""Paired, privileged-critic PPO with behavioral summaries for a partially observed teammate."""
from common29 import *
import argparse,ctypes as c,math
import train27 as tr
sys.path[:0]=[str(BUILD),str(BASE/'src')]
from sunset29 import distances
from core import kitchen
from dynamics import initial
def create(dll,m):
    k=kitchen(initial(public()[m],118))
    costs=np.zeros((2,5),'i')
    costs[:len(k.pots)]=distances(k)
    dll.connect29.argtypes=[c.c_void_p];dll.connect29.restype=None
    dll.connect29(costs.ctypes.data)
    dll.prepareEnd29.argtypes=[c.c_int,c.c_int]+[c.c_void_p]*5+[c.c_int]
    dll.prepareEnd29.restype=c.c_int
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
    elif option=='weak':result=hard*2+older+regular[::4]
    elif option=='slow':result=older*2+hard+regular[::5]
    else:raise KeyError(option)
    assert all(not x.startswith(('live64','live65','live66','live67','live70','spar','mix15')) for x in result)
    return result
def get_net(p,m):
    with np.load(p,allow_pickle=False)as z:w=[z[k]for k in 'AaBbCc']
    n=width(m)+256
    if w[0].shape[0]<n:w[0]=np.pad(w[0],((0,n-w[0].shape[0]),(0,0)))
    assert w[0].shape==(n,80)
    return w
def load(m,actors):
    path=BUILD/('sunroom29.dll' if m==9 else 'sunhall29.dll')
    dll=c.CDLL(str(path))
    I=c.c_int;U=c.c_void_p
    for name,args,ret in [('prepare24',[I,I,I,U,U,I],I),('setup25',[],None),('bank24',[I,U],None),
        ('end29',[I,I,I]+[U]*9+[I],I),('testEnd29',[U,I,I,I,U,U,U],I)]:
        fn=getattr(dll,name);fn.argtypes=args;fn.restype=ret
    tr.file=locate
    starts=tr.setup(dll,m,actors)
    install(dll,m);create(dll,m)
    return dll,starts
def grad(p,x,a,b,dz):
    db=(dz@p[4].T)*(1-b*b);da=(db@p[2].T)*(1-a*a)
    return [x.T@da,da.sum(0),a.T@db,db.sum(0),b.T@dz,dz.sum(0)]
def run(cfg):
    budget(3300)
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
    anchor=get_net(pretrained(m),m);frozen=tr.joined(anchor)
    provenance=memo([initial,pretrained(m),AC/f'forecast{m}.npz',BUILD/'history29.hpp',BUILD/'finale29.inc',BUILD/'last29.hpp',BUILD/'halftime29.py',BUILD/'sunset29.py',Path(__file__),
        BUILD/('sunroom29.dll' if m==9 else 'sunhall29.dll'),OLDB/'train27.py',D26/'act'/'partner.h',D26/'coach'/'gym24.cpp'])
    info=dict(config=vars(cfg),roster=actors,peers={name:sha(locate(m,name))for name in names},code=provenance)
    dll,starts=load(m,names)
    d=width(m)+256
    xbuf=np.empty((400*n,d),'f');hbuf=np.empty((400*n,18),'f');rbuf=np.empty((400*n,18),'f');lens=np.zeros(n,'i')
    teacher=[v.copy()for v in p]
    # Give only the training critic a partner embedding. The actor always infers from past observations.
    q=[v.copy()for v in p]
    q[0]=np.pad(q[0],((0,count+2),(0,0)));q[4]=q[4][:,-1:].copy();q[5]=q[5][-1:].copy()
    weights=p+q
    mu=[np.zeros_like(v)for v in weights];sigma=[np.zeros_like(v)for v in weights]
    slow=[v.copy()for v in p]
    tick=0;history=[];sample=[];checkpoints={}
    total_env=0
    memories=cfg.frames
    assert memories%4==0
    o=starts[rng.integers(len(starts),size=memories)]
    roster=probs[rng.integers(len(probs),size=memories)]
    temp0=rng.uniform(cfg.low,cfg.high,size=memories).astype('f')
    starts_at=rng.integers(cfg.start,cfg.stop,size=memories,dtype='i')
    pre=tr.joined(p)
    print('building starts',m,memories,starts_at.mean(),flush=True)
    assert memories==dll.prepareEnd29(int(rng.integers(1,1<<30)),memories,*(a.ctypes.data for a in (o,roster,temp0,starts_at,pre)),int(m!=7))
    print('prepared states',round(time.perf_counter()-start,2),flush=True)
    desc0=dict(role='index modulo 2',obs=inbytes(o.tobytes()),model=inbytes(pre.tobytes()),temps=inbytes(temp0.tobytes()),indices=inbytes(roster.tobytes()),dates=inbytes(starts_at.tobytes()))
    info.update(states=desc0)
    total_env=int(starts_at.sum())
    def collect(step,validate=False):
        nonlocal total_env
        g=np.random.default_rng(381319+m*7919) if validate else rng
        fixed=int(not validate and step%cfg.pair==0)
        pairs=(g.integers(0,128 if validate else memories//2,size=n,dtype='i')*2+np.arange(n,dtype='i')%2)
        if not validate:
            pairs=256+pairs%(memories-256)
            pairs[2::4]=pairs[::4];pairs[3::4]=pairs[1::4]
        peer=roster[pairs];temp=temp0[pairs]
        raw=tr.joined(slow if validate else p)
        size=dll.end29(int(g.integers(1,1<<30)),n,int(validate),
                  *(a.ctypes.data for a in (pairs,peer,temp,raw,frozen,xbuf,hbuf,rbuf,lens)),fixed)
        assert 0<size<=400*n and size==lens.sum()
        z=rbuf[:size];x=xbuf[:size];h=hbuf[:size]
        first=np.cumsum(lens)-lens;assert np.all(np.add.reduceat(z[:,4],first)==400-starts_at[pairs])
        total=np.add.reduceat(z[:,5:],first)
        orders=total[:,3]+total[:,7]
        steps=int(z[:,4].sum());total_env+=steps
        row=dict(step=step,n=size,mean=round(float(orders.mean()),4),orders=orders.astype(int).tolist(),team=peer.tolist(),events=total.sum(0).astype(int).tolist(),fixed=fixed,steps=steps)
        if validate:sample.append(row);return
        history.append(row)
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
        assert before.min()>0 and np.isfinite(v).all()
        scale=cfg.shaping*max(.12,1.-ratio)
        reward=z[:,5:]@np.array([.114*scale,.035*scale,.155*scale,1.0]*2+
                                 [-.0015,-.003,-.0009,-.0008,-.0012],'f')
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
        lead=np.clip(paired(400),-1.85,1.85)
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
                dz=np.zeros((len(ids),19),'f')
                dz[:,:18]=(prob*val[:,None]+adjust)/len(ids)
                u=ctx[ids];f0=np.tanh(u@ca+cb);f1=np.tanh(f0@cc+cd)
                dv=.35*np.clip(f1@ce+cf-returns[ids,None],-1.3,1.3)/len(ids)
                g=grad(p,obs,a,b,dz)+grad(q,u,f0,f1,dv)
                norm=math.sqrt(sum(float(np.sum(j*j))for j in g))
                tick+=1;rate=lr*math.sqrt(1-.999**tick)/(1-.9**tick)
                for j,dv in enumerate(g):
                    if norm>.68:dv*=.68/norm
                    mu[j]*=.9;mu[j]+=.1*dv;sigma[j]*=.999;sigma[j]+=.001*dv*dv
                    adjust=rate*mu[j]/(np.sqrt(sigma[j])+1.e-6)
                    if j==0:adjust[:-256]*=cfg.adapt
                    elif j<6:adjust*=.62+cfg.adapt*.38
                    weights[j]-=adjust
        rho=min(.963,1.-1/(step+1))
        for w,t in zip(slow,p):
            w*=rho;w+=t*(1.-rho)
    for step in range(cfg.steps+1):
        if step:
            if step%20==0:budget()
            learn(step)
        if step%cfg.save==0 or step==cfg.steps:
            collect(step,True)
            file=where/f'net{step}.npz'
            np.savez_compressed(file,**dict(zip('AaBbCc',slow)))
            checkpoints[step]=sha(file)
            elapsed=round(time.perf_counter()-start,2)
            desc=dict(**info,history=history,validation=sample,checkpoints=checkpoints,seconds=elapsed,env_steps=total_env)
            save(where/'current.json',desc)
            print(cfg.name,step,'train',round(np.mean([h['mean']for h in history[-100:]]),4)if history else 0,
                'check',sample[-1]['mean'],'seconds',elapsed,flush=True)
    save(where/'done.json',desc)
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('m',type=int);ap.add_argument('name');ap.add_argument('--load')
    for k,d in dict(steps=2640,n=24,save=240,low=.79,high=1.22,lr=.00125,seed=3568412,mb=1336,
        group='strong',start=260,stop=375,frames=17408,rel=.19,ent=.018,clone=.036,shaping=.67,lam=.965,gamma=.995,cost=.002,
        epochs=2,adapt=.38,pair=3).items():ap.add_argument('--'+k,type=type(d),default=d)
    run(ap.parse_args())


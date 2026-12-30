"""Separate partner-conditioned transfer policies for the two halves of the map."""
from common29 import *
import argparse,ctypes as c
from assist29 import grad,tr
from world29 import terrain,target
from coachcoast25 import pad,activate,water
from dynamics import encode,initial
from core import kitchen
from functools import lru_cache
sys.path[:0]=[str(BUILD),str(BASE/'src')]

def engine():
    dll=c.CDLL(str(BUILD/'berth29.dll'))
    I=c.c_int;U=c.c_void_p
    for name,args,ret in [('prepare24',[I,I,I,U,U,I],I),('setup25',[],None),('bank24',[I,U],None),
        ('train29',[I,I,I]+[U]*9+[I],I),('check29',[U,I,I,I,U,U,U],I),('replay29',[I]+[U]*6+[I],I)]:
        e=getattr(dll,name);e.argtypes=args;e.restype=ret
    return dll
def config(spec,paths):
    obs=initial(spec,17);k=kitchen(obs)
    grid=np.ascontiguousarray(np.array(obs['objects'],'i').ravel())
    w=k.w;assert w in (7,9) and len(k.pots)==2 and k.bridge
    pos=[]
    for j in range(80):
        z=encode(k,initial(spec,5142671+j*8339))
        a,b=sorted(z[:2],key=lambda a:a//4%w)
        assert a//4%w<w//2<b//4%w
        pos.append((a,b))
    data=tr.joined(pad(f,len(grid)) for f in paths)if paths else np.zeros(1,'f')
    return w,grid,data,len(paths),np.array(pos,'i')

def get_net(path):
    with np.load(path)as f:net=[f[k]for k in 'AaBbCc']
    if len(net[0])<432:net[0]=np.pad(net[0],((0,432-len(net[0])),(0,0)))
    return net
class Cases:
    def __init__(self,cfg):
        self.rng=np.random.default_rng(cfg.seed+4982)
        self.pool=[];self.ids={}
        self.fact={}
        for i in range(24):
            self.ids[water.make(i)]=[water.file(i,t)for t in (0,32,64)]
        for r in read(BUILD/'layouts.json'):
            if r['split']!='train' or r['m']%5!=3:continue
            m=r['m'];folder=target(m)
            info=read(folder/'done.json')
            assert info['split']=='train'
            self.ids[m]=[folder/f'net{q}.npz'for q in sorted(info['checkpoints'],key=int)]
        for m,path in self.ids.items():
            self.fact[m]=dict(map=terrain(m)['map_hash'],models=memo(path))
        assert len(self.fact)==56
    @lru_cache(3)
    def case(self,m):
        return config(terrain(m),self.ids[m])
    def draw(self,dll,step,check):
        if check:m=list(self.ids)[step//10%len(self.ids)]
        else:
            if not self.pool:
                self.pool=list(self.ids)
                self.rng.shuffle(self.pool)
            m=self.pool.pop()
        kit=self.case(m)
        return m,activate(dll,kit),len(self.ids[m])


def run(cfg):
    budget(2370)
    start=time.perf_counter()
    m=cfg.m;n=cfg.n;assert n%4==0
    where=BUILD/'nets'/cfg.name
    where.mkdir(exist_ok=True,parents=True)
    assert not (where/'current.json').exists()
    rng=np.random.default_rng(cfg.seed)
    dll=engine();source=Cases(cfg)
    initial=BASE/'src'/('inlet26_stock.npz' if m else 'inlet26_dish.npz')
    p=get_net(initial)
    frozen=tr.joined(p)
    provenance=memo([initial,BUILD/'berth29.hpp',Path(__file__),BUILD/'berth29.dll',BUILD/'shelf29.py',D26/'act'/'partner.h',D26/'act'/'coast25.cpp',D26/'coach'/'gym24.cpp'])
    info=dict(config=vars(cfg),peers=source.fact,code=provenance)
    d=432;count=4
    xbuf=np.empty((400*n,d),'f');hbuf=np.empty((400*n,12),'f');rbuf=np.empty((400*n,18),'f');lens=np.zeros(n,'i')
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
        chart,starts,number=source.draw(dll,step,validate)
        pairs=starts[g.integers(len(starts),size=n)]
        # Position left is the supplier, choose our side regardless of player index.
        pairs[m::2]=pairs[m::2,::-1]
        peer=g.integers(0,number,size=n,dtype='i')
        temp=g.uniform(cfg.low,cfg.high,size=n).astype('f')
        fixed=int(not validate and step%cfg.pair==0)
        if validate:
            peer=np.array(np.linspace(0,number-1,n),'i');temp[:]=1.
        else:
            for v in [pairs,peer,temp]:
                v[2::4]=v[::4];v[3::4]=v[1::4]
        raw=tr.joined(slow if validate else p)
        size=dll.train29(int(g.integers(1,1<<30)),n,int(validate),
                  *(a.ctypes.data for a in (pairs,peer,temp,raw,frozen,xbuf,hbuf,rbuf,lens)),fixed)
        assert 0<size<=400*n and size==lens.sum()
        z=rbuf[:size];x=xbuf[:size];h=hbuf[:size]
        first=np.cumsum(lens)-lens;assert np.all(np.add.reduceat(z[:,4],first)==400)
        total=np.add.reduceat(z[:,5:],first)
        orders=total[:,3]+total[:,7]
        row=dict(step=step,map=chart,n=size,mean=round(float(orders.mean()),4),orders=orders.astype(int).tolist(),team=peer.tolist(),events=total.sum(0).astype(int).tolist(),fixed=fixed,steps=400*n)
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
        lead=np.clip(.62*paired(400)+.26*paired(153)+.12*paired(83),-2.4,2.4)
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
                dz=np.zeros((len(ids),13),'f')
                dz[:,:12]=(prob*val[:,None]+adjust)/len(ids)
                u=ctx[ids];f0=np.tanh(u@ca+cb);f1=np.tanh(f0@cc+cd)
                dv=.35*np.clip(f1@ce+cf-returns[ids,None],-1.3,1.3)/len(ids)
                g=grad(p,obs,a,b,dz)+grad(q,u,f0,f1,dv)
                norm=math.sqrt(sum(float(np.sum(j*j))for j in g))
                tick+=1;rate=lr*math.sqrt(1-.999**tick)/(1-.9**tick)
                for j,dv in enumerate(g):
                    if norm>.68:dv*=.68/norm
                    mu[j]*=.9;mu[j]+=.1*dv;sigma[j]*=.999;sigma[j]+=.001*dv*dv
                    adjust=rate*mu[j]/(np.sqrt(sigma[j])+1.e-6)
                    if j==0:adjust[:-128]*=cfg.adapt
                    elif j<6:adjust*=.62+cfg.adapt*.38
                    weights[j]-=adjust
        rho=min(.963,1.-1/(step+1))
        for w,t in zip(slow,p):
            w*=rho;w+=t*(1.-rho)
    for step in range(cfg.steps+1):
        if step:
            if step%24==0:budget(2180)
            learn(step)
        if step%cfg.save==0 or step==cfg.steps:
            collect(step,True)
            file=where/f'net{step}.npz'
            np.savez_compressed(file,**dict(zip('AaBbCc',slow)))
            checkpoints[step]=sha(file)
            elapsed=round(time.perf_counter()-start,2)
            desc=dict(**info,history=history,validation=sample,checkpoints=checkpoints,seconds=elapsed,env_steps=step*400*n)
            save(where/'current.json',desc)
            print(cfg.name,step,'train',round(np.mean([h['mean']for h in history[-100:]]),4)if history else 0,
                'check',sample[-1]['mean'],'seconds',elapsed,flush=True)
    save(where/'done.json',desc)
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('m',type=int);ap.add_argument('name');ap.add_argument('--load')
    for k,d in dict(steps=2640,n=24,save=240,low=.79,high=1.22,lr=.00125,seed=3568412,mb=1336,
        group='even',rel=.19,ent=.018,clone=.036,shaping=.67,lam=.965,gamma=.995,cost=.002,
        epochs=2,adapt=.38,pair=3).items():ap.add_argument('--'+k,type=type(d),default=d)
    run(ap.parse_args())


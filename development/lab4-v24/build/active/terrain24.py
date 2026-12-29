"""Train self-play actors from random initializations as a cross-play stress family.

Control training only uses local development actors. The release does not
ship the simulator, optimization scripts or test partners.
"""
import gym24 as env
from gym24 import *
from math import sqrt
import argparse
def gym(spec,n):
    bind=env.bind
    def setup():
        import ctypes as c
        lib=c.CDLL(str(HERE/('coach24.dll'if os.name=='nt'else'coach24.so')))
        P=c.c_void_p;I=c.c_int
        for name,types in [('reset24',[P]),('get24',[P]),('move24',[P,P]),('observe24',[I,P]),('prepare24',[I,I,I,P,P,I]),('distances24',[P]),('shape24',[P])]:
            f=getattr(lib,name);f.argtypes=types;f.restype=(c.c_int if name=='prepare24'else None)
        return lib
    env.bind=setup
    g=Gym(spec,n);env.bind=bind
    k=g.k
    nearest=np.full((len(g.grid)*4,5),14.,'f')
    for pose in k.moves:
        for j,x in enumerate((k.onions,k.plates,k.goals,*[(p,)for p in k.pots])):
            nearest[pose,j]=min(k.dist[p].get(pose,14)for p in x)
    g.lib.distances24(nearest.ctypes.data)
    return g
def init(rng,f,w):
    weights=[]
    for n,h,sd in ((f,w,.28),(w,w,1.25/sqrt(w)),(w,7,.15/sqrt(w))):
        a=rng.normal(0,sd,(n,h)).astype('f')
        if h==7:a[:,6]*=4
        weights.extend((a,np.zeros(h,'f')))
    return weights
def forward(x,p):
    a=np.tanh(x@p[0]+p[1])
    b=np.tanh(a@p[2]+p[3])
    y=b@p[4]+p[5]
    prob=np.exp(y[:,:6]-y[:,:6].max(1,keepdims=True))
    prob/=prob.sum(1,keepdims=True)
    return a,b,prob,y[:,6]
class Trainer:
    horizon=400
    def __init__(self,g,cfg):
        self.g=g
        self.cfg=cfg;self.b=g.n*2
        self.rng=np.random.default_rng(cfg['seed'])
        self.p=init(self.rng,g.f,cfg['width'])
        self.s1=[np.zeros_like(x)for x in self.p]
        self.s2=[np.zeros_like(x)for x in self.p]
        self.total=0
        self.index=np.arange(self.b)
        self.x=np.empty((self.horizon,self.b,g.f),'u1')
        self.prob=np.zeros((self.horizon,self.b),'f')
        self.v=np.zeros((self.horizon,self.b),'f')
        self.a=np.zeros((self.horizon,self.b),'u1')
        self.phi=np.zeros((self.horizon+1,self.b),'f')
        self.event=np.zeros((self.horizon,self.b,14),'u1')
    def batch(self,epoch):
        g=self.g;cfg=self.cfg
        g.reset(cfg['seed']+epoch*g.n)
        sample=self.rng.uniform(.0,.999999,(self.horizon,self.b,1)).astype('f')
        for t in range(self.horizon):
            self.x[t]=g.observe()
            g.lib.shape24(self.phi[t].ctypes.data)
            x=self.x[t]*g.sc
            _,_,p,v=forward(x,self.p)
            aa=(sample[t]>p.cumsum(1)).sum(1)
            self.prob[t]=p[self.index,aa]
            self.v[t]=v;self.a[t]=aa
            self.event[t]=g.move(self.a[t]).reshape(-1,14)
        g.lib.shape24(self.phi[-1].ctypes.data)
    def rewards(self,epoch):
        c=self.cfg
        w=np.array([.002,.001,c['fill'],.061,c['serve'],1.,0.,-.006,-.002,-.0004,-.001,.0,.0,-.01],'f')
        curr=self.event@w
        own=c['individual']
        both=(curr.reshape(self.horizon,-1,2).sum(2)).repeat(2,axis=1)
        rho=max(.1,1.-epoch/(c['steps']*.84))
        shape=c['shape']*(c['gamma']*self.phi[1:]-self.phi[:-1])*rho
        return (1.-own)*both+own*curr+shape
    def update(self,epoch):
        cfg=self.cfg;v=self.v
        r=self.rewards(epoch)
        adv=np.zeros_like(r)
        running=0;nxt=0;f=cfg['gamma']
        for t in reversed(range(self.horizon)):
            diff=r[t]+f*nxt-v[t]
            running=diff+(f*cfg['lambda'])*running
            adv[t]=running;nxt=v[t]
        values=(adv+v).reshape(-1)
        adv=((adv-adv.mean())/max(.01,adv.std())).reshape(-1)
        p=self.p
        x=self.x.reshape(-1,self.g.f)
        acts=self.a.reshape(-1);old=self.prob.reshape(-1)
        part=epoch/cfg['steps'];rate=cfg['lr']*(1-.72*part)
        ent=cfg['entropy']*(1.-.83*part)
        hist=[]
        for _ in range(cfg['epochs']):
            ix=self.rng.permutation(len(adv))
            for start in range(0,len(ix),cfg['mb']):
                ids=ix[start:start+cfg['mb']]
                z=x[ids]*self.g.sc
                a,b,prob,u=forward(z,p)
                pick=np.arange(len(ids)),acts[ids]
                ratio=prob[pick]/np.maximum(old[ids],1.e-9)
                advantage=adv[ids]
                y=np.where((advantage>0)&(ratio>1.2)|(advantage<0)&(ratio<.8),0.,advantage*ratio)
                logs=np.log(np.maximum(1.e-10,prob))
                mean=(prob*logs).sum(1,keepdims=True)
                h=prob*(logs-mean)*ent
                prob[pick]-=1
                dz=np.empty((len(ids),7),'f')
                dz[:,:6]=prob*y[:,None]+h
                dz[:,6]=.47*np.clip(u-values[ids],-1.,1.)
                dz/=len(ids)
                db=(dz@p[4].T)*(1.-b*b)
                da=(db@p[2].T)*(1.-a*a)
                grad=(z.T@da,da.sum(0),a.T@db,db.sum(0),b.T@dz,dz.sum(0))
                norm=sqrt(sum(float(np.sum(l*l))for l in grad))
                self.total+=1
                lr=rate*sqrt(1-.999**self.total)/(1-.9**self.total)
                for i,d in enumerate(grad):
                    if norm>.55:d*=.55/norm
                    w1=self.s1[i];w2=self.s2[i]
                    w1*=.9;w1+=.1*d
                    w2*=.999;w2+=.001*d*d
                    p[i]-=lr*w1/(np.sqrt(w2)+1.e-6)
                hist.append([-mean.mean(),norm,np.abs(ratio-1.).mean()])
        scores=self.event[:,:,5].reshape(400,-1,2).sum((0,2))
        raw=self.event.sum((0,1))
        return dict(epoch=epoch+1,step=(epoch+1)*400*self.g.n,orders=scores.tolist(),mean=float(scores.mean()),shaped=float(r.sum()/self.g.n),events=raw.tolist(),stats=np.mean(hist,axis=0).astype(float).tolist())
    def output(self,path):
        np.savez_compressed(path,idx=self.g.idx,scale=self.g.sc,**{k:v for k,v in zip('AaBbCc',self.p)})
def train(m,v,opts):
    groups=[(.65,.027,.014,.15,.14,.987,.955),(.36,.041,.019,.115,.13,.992,.965),(.81,.017,.011,.19,.17,.984,.94)]
    one,shape,ent,fill,pick,f,l=groups[v%3]
    cfg={'map':m,'replicate':v,'seed':23586912+v*7397+m*493,'steps':opts.steps,'n':opts.n,'epochs':opts.epochs,'mb':opts.mb,'width':opts.width,'individual':one,'shape':shape,'entropy':ent,'fill':fill,'serve':pick,'gamma':f,'lambda':l,'lr':opts.rate}
    from dawn24 import maps24
    cfg['grid']=maps24('dawn')[m]['grid']
    p=HERE/opts.out/f'peer_{m}_{v}'
    p.mkdir(parents=True,exist_ok=True)
    sig={n:sha(HERE/n)for n in ('gym24.py','gym24.cpp','coach24.cpp','terrain24.py')}
    if (p/'done.json').exists():
        prev=read(p/'done.json')
        assert prev['config']==cfg and prev['implementation']==sig
        return
    t=time.perf_counter()
    from dawn24 import maps24
    spec=maps24('dawn')[m];cfg['grid']=spec['grid']
    g=gym(spec,cfg['n'])
    b=Trainer(g,cfg)
    history=[];checkpoint={}
    for epoch in range(cfg['steps']):
        b.batch(epoch)
        row=b.update(epoch)
        history.append(row)
        j=epoch+1
        if j==1 or j%8==0 or j==cfg['steps']:
            path=p/f'net{j}.npz';b.output(path);checkpoint[str(j)]=sha(path)
            elapsed=time.perf_counter()-t
            save(p/'current.json',dict(config=cfg,implementation=sig,history=history,checkpoints=checkpoint,seconds=elapsed))
            print(m,v,j,'raw',round(row['mean'],3),'mean8',round(float(np.mean([r['mean']for r in history[-8:]])),3),'events',row['events'][:6],'entropy',round(row['stats'][0],3),'sec',round(elapsed,2),flush=True)
    save(p/'done.json',read(p/'current.json'))
if __name__=='__main__':
    c=argparse.ArgumentParser()
    c.add_argument('maps',nargs='+',type=int);c.add_argument('--seeds',nargs='+',type=int,default=[0])
    c.add_argument('--n',type=int,default=28);c.add_argument('--steps',type=int,default=96)
    c.add_argument('--epochs',type=int,default=3);c.add_argument('--mb',type=int,default=896)
    c.add_argument('--rate',type=float,default=.0022);c.add_argument('--width',type=int,default=64)
    c.add_argument('--out',default='scratch')
    x=c.parse_args()
    for v in x.seeds:
        for m in x.maps:train(m,v,x)



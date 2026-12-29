"""Multi-action search / policy iteration using simulated training partners only.
Use a shared random tape per teammate. All future observations are used only for
training targets. The final small policy executes directly on the current features.
"""
from train27 import *
from predictor27 import population,install,width,model,fore
class Search:
    def __init__(self,cfg):
        m=cfg.m;guard(cfg.guard)
        self.cfg=cfg
        self.rng=r=np.random.default_rng(cfg.seed)
        self.roster=roster=population(m,cfg.group)
        name='summit27'if m==9 else 'quest27'
        self.dll=dll=lib(name)
        self.starts=setup(dll,m,roster);install(dll,m)
        self.fn=f=dll.search27;f.argtypes=[I]*6+[c.c_float]+[U]*9;f.restype=I
        n=cfg.n;size=n*cfg.count;d=width(m)
        self.arrays=tuple(np.empty(shape,kind)for shape,kind in [((size,d),'f'),((size,18),'f'),((size,18),'f'),((size,6),'i'),(n,'i')])
        self.out=out=ACT/cfg.out;out.mkdir(exist_ok=True)
        self.desc=info=dict(config=vars(cfg),pool={n:sha(file(m,n))for n in roster},checkpoints={},history=[],
            source={p.name:sha(p)for p in [A/'gym24.cpp',SOURCE/'partner.h',SOURCE/'prefix25.h',SOURCE/'pairplay26.h',ACT/(cfg.method+'.cpp'),Path(__file__),ACT/'steps27.h',D27/'predictor27.py',D27/'train27.py',ACT/'foresight27.h',fore(m),ACT/'lookbase.h',SOURCE/'skills26.h',SOURCE/'miniroom26.h',ACT/(name+'.dll'),ACT/'search27.h',ACT/(name+'.cpp'),ACT/cfg.load]})
        with np.load(ACT/cfg.load)as f:self.net=p=[f[k]for k in 'AaBbCc']
        assert p[0].shape==(d,80)
        self.ref=[u.copy()for u in p]
        self.s=[np.zeros_like(u)for u in p];self.b=[u.copy()for u in self.s];self.tick=0
    def draw(self):
        cfg=self.cfg;r=self.rng;n=cfg.n
        pos=np.ascontiguousarray(self.starts[r.integers(len(self.starts),size=n)],'i')
        who=r.integers(len(self.roster),size=n,dtype='i')
        temps=r.uniform(cfg.low,cfg.high,n).astype('f')
        params=joined(self.net)
        used=self.fn(int(r.integers(1,1<<30)),n,cfg.horizon,cfg.count,cfg.k,cfg.mode,cfg.explore,
            *(v.ctypes.data for v in (pos,who,temps,params,*self.arrays)))
        assert n<=used<=n*cfg.count,used
        x,h,q,z,o=self.arrays
        return x[:used],h[:used],q[:used],z[:used],o
    def optimize(self,x,h,action,meta,ep):
        cfg=self.cfg;n=len(x);p=self.net;r=self.rng
        valid=action>-100;row=np.arange(n)
        gain=action-action[row,meta[:,3]][:,None]
        assert np.isfinite(action).all() and np.max(np.abs(gain[valid]))<12
        logits=np.clip(gain,-1.4,1.4)/cfg.scale
        pri=forward(x,h,self.ref)[2]
        start=forward(x,h,p)[2]
        # Conservative regularization, retaining mass outside the sampled menu.
        mu=cfg.trust*pri+(1-cfg.trust)*start
        support=np.sum(valid*mu,axis=1,keepdims=True)
        prop=(np.maximum(mu,cfg.floor)**cfg.power)*valid
        prop*=np.exp(np.clip(logits,-11,11))
        prop/=np.maximum(prop.sum(1,keepdims=True),1.e-12)
        spread=np.max(gain,axis=1)-np.min(np.where(valid,gain,10),axis=1)
        mix=(.16+.84*np.clip(spread/.39,0,1))[:,None]
        target=np.where(valid,mix*support*prop+(1-mix)*mu,mu)
        assert np.max(np.abs(target.sum(1)-1))<1.e-4
        loss=0
        for _ in range(cfg.epochs):
            perm=r.permutation(n)
            for i in range(0,n,cfg.mb):
                ind=perm[i:i+cfg.mb];obs=x[ind]
                a,b,v,_=forward(obs,h[ind],p)
                loss-=np.sum(target[ind]*np.log(np.maximum(1.e-13,v)))
                dy=np.zeros((len(ind),19),'f')
                dy[:,:18]=(v-target[ind])/max(len(ind),cfg.mb//2)
                db=(dy@p[4].T)*(1-b*b)
                da=(db@p[2].T)*(1-a*a)
                grads=[obs.T@da,da.sum(0),a.T@db,db.sum(0),b.T@dy,dy.sum(0)]
                self.tick+=1
                rate=cfg.lr*min(1.,(ep+12)/60)*(1.-.82*ep/cfg.steps)*sqrt(1-.999**self.tick)/(1-.9**self.tick)
                for j,(u,g,m,vv)in enumerate(zip(p,grads,self.s,self.b)):
                    m*=.9;m+=.1*g;vv*=.999;vv+=.001*g*g
                    u-=rate*(.6 if j==0 else 1.)*m/(np.sqrt(vv)+1.e-6)
        return float(loss/(n*cfg.epochs)),float(np.mean(meta[:,3]!=meta[:,4])),float(np.mean(np.max(gain,1))),float(np.mean(np.argmax(start,1)!=np.argmax(pri,1)))
    def train(self):
        cfg=self.cfg;start=time.perf_counter();desc=self.desc
        if (self.out/'done.json').exists():
            prev=read(self.out/'done.json')
            assert all(prev[k]==desc[k] for k in ['config','pool','source'])
            return
        count=0;history=[]
        for e in range(1,cfg.steps+1):
            if e%20==0 and available()<cfg.guard-920:guard(cfg.guard-460)
            x,h,q,m,o=self.draw();count+=len(x)
            entry=self.optimize(x,h,q,m,e)
            history.append([float(o.mean()),len(x),*entry])
            if e in (1,10)or e%cfg.save==0 or e==cfg.steps:
                elapsed=round(time.perf_counter()-start,3)
                stats=np.array(history).mean(0).round(5).tolist()
                desc['history'].append([e,elapsed,*stats])
                print(cfg.out,e,elapsed,'mean/rows/loss/changed/gain/move',stats,flush=True)
                if e%cfg.save==0 or e==cfg.steps:
                    out=self.out/f'net{e}.npz';np.savez_compressed(out,**dict(zip('AaBbCc',self.net)))
                    desc['checkpoints'][str(e)]=sha(out)
                desc.update(seconds=elapsed,states=count,episodes=e*cfg.n,steps=e*cfg.n*400)
                save(self.out/'current.json',desc)
                history.clear()
        save(self.out/'done.json',desc)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('out');p.add_argument('m',type=int);p.add_argument('load');p.add_argument('group')
    for k,x in dict(n=12,count=22,k=4,mode=0,explore=.31,steps=1050,save=105,horizon=51,low=.81,high=1.18,power=.57,trust=.44,scale=.235,floor=.0025,epochs=2,mb=372,lr=.00095,seed=695693,guard=4500).items():p.add_argument('--'+k,type=type(x),default=x)
    a=p.parse_args();a.method=model(a.m);a.load=a.load+'.npz'
    Search(a).train()


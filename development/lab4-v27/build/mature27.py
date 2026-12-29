"""Longer self-play teammates for robustness checks. These snapshots are for testing only."""
from lab27 import *
from relaymates import demo,imitate,terrain,Member,rl,gym24
class Cooperative(rl.Trainer):
    def rewards(self,epoch):
        cfg=self.cfg
        anneal=max(.035,1-epoch/(cfg['steps']*.8))
        joint=self.event[:,:,5].astype('f').reshape(self.horizon,-1,2).sum(2).repeat(2,axis=1)
        # Shared deliveries. Shape early exploration with individual and shared progress.
        r=self.event@np.array([.001,.001,.15,.015,.245,.0,0.,-.004,-.0015,-.0005,-.0006,0.,0.,-.02],'f')
        shared=r.reshape(self.horizon,-1,2).sum(2).repeat(2,axis=1)
        q=cfg['individual']
        return joint+(q*r+(1-q)*shared+cfg['shape']*(cfg['gamma']*self.phi[1:]-self.phi[:-1]))*anneal
def work(m,v):
    spec=terrain(m)
    pre=0 if v==92 else 9
    cfg=dict(map=m,replicate=v,seed=493913411+v*13157+m*31361,n=16,steps=1280,width=64,epochs=3,
             gamma=.99 if v==92 else .993,shape=.019 if v==92 else .012,individual=.84 if v==92 else .48,
             entropy=.013 if v==92 else .018,fill=.142,serve=.199,lr=.00205 if v==92 else .00157,mb=1024,pretrain=pre)
    cfg['lambda']=.95
    out=D27/'partners'/f'peer_{m}_{v}'
    sig={p.name:sha(p)for p in [Path(__file__),D/'relaymates.py',*[A/s for s in ('gym24.py','gym24.cpp','coach24.cpp','ppo24.py')]]}
    if (out/'done.json').exists():
        d=read(out/'done.json');assert cfg==d['config'] and d['code']==sig and d['spec']==spec
        return
    guard(4690)
    start=time.perf_counter()
    f=gym24.features
    gym24.features=lambda grid:[j for j in f(grid)if j%26!=11]
    g=rl.gym(spec,cfg['n']);gym24.features=f
    tr=Cooperative(g,cfg);out.mkdir(parents=True,exist_ok=True)
    trace=[];history=[];models={};stats=[]
    if pre:
        x,y,stats=demo(g,v,cfg['seed'],g.n)
        trace=imitate(tr,x,y,pre);del x,y
    for t in range(1,cfg['steps']+1):
        if t%24==0 and available()<3450:guard(3960)
        tr.batch(t-1);h=tr.update(t-1);history.append(h)
        if t in (160,480,880,1280):
            name=out/f'net{t}.npz';tr.output(name);models[t]=sha(name)
            row=dict(code=sig,spec=spec,config=cfg,demonstration=stats,accuracy=trace,history=history,checkpoints=models,
                seconds=round(time.perf_counter()-start,3),steps=t*cfg['n']*400)
            save(out/'current.json',row)
            print('partner',m,v,t,round(float(np.mean([z['mean']for z in history[-20:]])),2),row['seconds'],flush=True)
    save(out/'done.json',row)
if __name__=='__main__':
    for job in sys.argv[1:]:work(*map(int,job.split(':')))


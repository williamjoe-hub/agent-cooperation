"""A population with complementary roles, trained on shared and role-specific rewards."""
from ppo24 import *
class Pairs(Trainer):
    def __init__(self,g,cfg):
        n=g.n
        old=g.observe
        raw=g.f
        g.f+=2
        self.design=np.arange(n*2)%2
        self.xmore=np.zeros((n*2,g.f),'u1')
        self.col=np.arange(n*2)
        def decorated():
            self.xmore[:,:raw]=old()
            self.xmore[:,raw:]=0
            self.xmore[self.col,self.design+raw]=1
            return self.xmore
        g.observe=decorated
        g.sc=np.ascontiguousarray(np.r_[g.sc,[1.,1.]],'f')
        super().__init__(g,cfg)
    def batch(self,epoch):
        x=self.rng.integers(0,2,size=self.g.n)
        self.design[::2]=x
        self.design[1::2]=1-x
        super().batch(epoch)
    def rewards(self,epoch):
        c=self.cfg
        role=self.design
        events=self.event
        arr=np.asarray([.001,.0,.076,.08,.055,1.,0.,-.007,-.003,-.0015,-.002,0.,0.,-.01],'f')
        team=(events@arr).reshape(self.horizon,-1,2).sum(2).repeat(2,axis=1)
        scale=c['bias']*(1-.36*epoch/c['steps'])
        supply=(.004*events[:,:,0]+.21*events[:,:,2]+.055*events[:,:,3]+.013*events[:,:,11])
        serve=(.001*events[:,:,1]+.13*events[:,:,4]+.55*events[:,:,5])
        comp=.60*scale*(supply*(1-role)+serve*role)+.085*(supply+serve)
        phi=c['shape']*(self.phi[1:]*c['gamma']-self.phi[:-1])
        return (.53*team+comp+phi*max(.14,1-epoch/c['steps'])).astype('f')
    def save(self,dest,role):
        A,a,B,b,C,v=self.p
        np.savez_compressed(dest,idx=self.g.idx,scale=self.g.sc[:-2],
            A=A[:-2],a=a+A[-2+role],B=B,b=b,C=C,c=v)
def work(m,v,a):
    cfg=dict(map=m,seed=7709131+m*4251+v*421319,steps=a.steps,n=a.n,epochs=3,mb=896,width=a.width,
             gamma=(.989,.985,.992)[v%3],shape=(.019,.028,.032)[v%3],bias=(1.,1.75,.63)[v%3],
             entropy=(.014,.009,.012)[v%3],lr=.0025)
    cfg['lambda']=(.966,.955,.973)[v%3]
    sig={s:sha(HERE/s)for s in ('pairs24.py','ppo24.py','coach24.cpp','gym24.py','gym24.cpp')}
    dest=[HERE/o/f'peer_{m}_{v}'for o in ('supply','serve')]
    for d in dest:d.mkdir(exist_ok=True,parents=True)
    if all((d/'done.json').exists()for d in dest):
        for d in dest:
            f=read(d/'done.json')
            assert f['config']==cfg and f['signature']==sig
        return
    start=time.perf_counter()
    tr=Pairs(gym(public()[m],cfg['n']),cfg)
    records=[];check=[{},{}]
    for u in range(a.steps):
        tr.batch(u)
        stats=tr.update(u)
        records.append(stats)
        if (u+1)%8==0 or u+1==a.steps or u==0:
            for role,d in enumerate(dest):
                p=d/f'net{u+1}.npz'
                tr.save(p,role)
                check[role][str(u+1)]=sha(p)
                item=dict(config=cfg,signature=sig,role=role,history=records,checkpoints=check[role],wall=time.perf_counter()-start)
                save(d/'current.json',item)
                if u+1==a.steps:save(d/'done.json',item)
            st=np.sum(tr.event[:,:,2:6],axis=0)
            print(m,v,u+1,'mean',round(float(np.mean([v['mean']for v in records[-8:]])),3),'tasks',*[st[tr.design==j].sum(0).tolist()for j in range(2)],'sec',round(item['wall'],2),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('maps',type=int,nargs='+');p.add_argument('--seeds',nargs='+',type=int,default=[0,1,2])
    p.add_argument('--n',type=int,default=32);p.add_argument('--width',type=int,default=64);p.add_argument('--steps',type=int,default=152)
    a=p.parse_args()
    for v in a.seeds:
        for m in a.maps:work(m,v,a)


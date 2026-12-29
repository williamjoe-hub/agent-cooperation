"""Independent test and development actors. Conditional imitation start, then stochastic shared PPO."""
from b26 import *
from gym24 import kitchen,initial,encode,step,decode
from core import Controller
from cross import predict,intend
import ppo24 as rl
import gym24,argparse

def demo(g,group,seed,amount):
    n=amount
    rng=np.random.default_rng(seed+82321)
    previous=g.n
    assert previous==n
    raw=g.reset(seed+6134893)
    models=[Controller(int(rng.integers(6)),True,group%4!=1 or j%4!=0,seed+189817+j)for j in range(n)]
    # Joint shortest-path demonstrations and single-role tasks. Only the behavior of the other side is randomized.
    xs=np.zeros((400,2*n,g.f),'u1');ys=np.zeros((400,2*n),'u1')
    freq=(.86,.39,.97,.62,.78,.22)[group%6]
    ratio=rng.random(n)<freq
    err=rng.uniform(.003,.105,size=n)
    alter=rng.integers(3,size=(n,2))
    hist=np.zeros(n,int);choice=rng.random((400,n,2))
    labels=rng.integers(6,size=(400,n,2))
    use=rng.random((400,n,2))
    for t in range(400):
        xs[t]=g.observe()
        control=[]
        for j,z in enumerate(raw):
            want=models[j].pair(decode(g.k,z,t))
            cmds=[predict(g.k,z,i,int(alter[j,i])) for i in range(2)]
            act=want if ratio[j] else cmds
            ys[t,2*j:2*j+2]=act
            aa=[int(labels[t,j,i]) if choice[t,j,i]<err[j] else int((cmds if ratio[j]else want)[i]) if use[t,j,i]<.074 else int(act[i]) for i in (0,1)]
            control.extend(aa)
            raw[j],r=step(g.k,z,*aa);hist[j]+=r
        g.move(control)
        if t%73==72:assert raw==g.state()
    return xs.reshape(-1,g.f),ys.ravel(),hist.tolist()

def imitate(train,x,y,niter):
    p=train.p;g=train.g;rng=train.rng
    err=[];step=0
    for e in range(niter):
        indices=rng.permutation(len(x))
        total=0
        for off in range(0,len(indices),384):
            ix=indices[off:off+384]
            xx=x[ix]*g.sc
            a,b,pred,_=rl.forward(xx,p)
            total+=int((np.argmax(pred,1)==y[ix]).sum())
            pred[np.arange(len(ix)),y[ix]]-=1
            d=np.zeros((len(ix),7),'f');d[:,:6]=pred/len(ix)
            db=(d@p[4].T)*(1.-b*b)
            da=(db@p[2].T)*(1.-a*a)
            grad=(xx.T@da,da.sum(0),a.T@db,db.sum(0),b.T@d,d.sum(0))
            step+=1;rate=.0045*math.sqrt(1-.999**step)/(1-.9**step)*(1-.6*e/niter)
            for z,w in enumerate(grad):
                m,v=train.s1[z],train.s2[z]
                m*=.9;m+=.1*w;v*=.999;v+=.001*w*w
                p[z]-=rate*m/(np.sqrt(v)+1.e-6)
        err.append(total/len(x))
    for w in train.s1+train.s2:w.fill(0)
    train.p[4][:,-1]=0
    return err
class Member(rl.Trainer):
    def rewards(self,epoch):
        c=self.cfg;rho=max(.13,1.-epoch/c['steps'])
        x=self.event@np.array([.002,.001,c['fill'],.053,c['serve'],1.,.009,-.005,-.002,-.0004,-.001,.0,.0,-.01],'f')
        if self.g.k.bridge:
            # Reward the team for accepted ingredients. A reversible counter transfer has negative cost.
            x-=.012*self.event[:,:,6]+.008*self.event[:,:,7]
        if c['replicate']%4==1:
            x+=.04*self.event[:,:,2]-.14*self.event[:,:,5]
        shared=x.reshape(self.horizon,-1,2).sum(2).repeat(2,axis=1)
        q=(.125 if self.g.k.bridge else c['individual'])*(.42+.58*rho)
        return (1.-q)*shared+q*x+(.0025 if self.g.k.bridge else c['shape'])*(self.phi[1:]*c['gamma']-self.phi[:-1])*rho
def terrain(m):
    assert m==9
    if m<10:return public()[m]
    s=(m-10)//5;i=(m-10)%5
    return dict(generate(FAMILIES[i],25741420+6927*s+109*i),split='new')
def work(m,v,args):
    spec=terrain(m)
    cfg=dict(map=m,replicate=v,seed=72662897+v*1373861+m*4901,n=args.n,steps=args.steps,width=args.width,epochs=args.epochs,
             gamma=[.989,.986,.992][v%3],shape=[.019,.012,.04][v%3],individual=[.54,.72,.27][v%3],entropy=[.015,.009,.024][v%3],
             fill=[.086,.14,.094][v%3],serve=[.12,.22,.1][v%3],lr=args.lr,mb=960,pretrain=args.pretrain)
    cfg['lambda']=[.965,.94,.967][v%3]
    out=W/'partners'/f'peer_{m}_{v}'
    sig={p.name:sha(p)for p in [W/'mates26.py',*[A/s for s in ('gym24.py','gym24.cpp','coach24.cpp','ppo24.py')]]}
    if (out/'done.json').exists():
        d=read(out/'done.json');assert cfg==d['config'] and d['code']==sig and d['spec']==spec
        return
    guard(args.guard)
    start=time.perf_counter();cpu=time.process_time()
    # Drop constant wall channel features. Object locations and orientation are preserved.
    f=gym24.features
    gym24.features=lambda grid:[j for j in f(grid)if j%26!=11]
    g=rl.gym(spec,args.n)
    gym24.features=f
    tr=Member(g,cfg);out.mkdir(parents=True,exist_ok=True)
    trace=[];history=[];models={};stats=[]
    if cfg['pretrain']:
        x,y,stats=demo(g,v,cfg['seed'],args.n)
        trace=imitate(tr,x,y,cfg['pretrain'])
        del x,y
        print('imitation',m,v,round(trace[-1],3),sum(stats),flush=True)
    for t in range(cfg['steps']+1):
        if t:
            if t%16==0 and available()<args.guard:guard(args.guard)
            tr.batch(t-1);h=tr.update(t-1);history.append(h)
        if t%32==0 or t==cfg['steps']:
            name=out/f'net{t}.npz';tr.output(name);models[t]=sha(name)
            row=dict(code=sig,spec=spec,config=cfg,demonstration=stats,accuracy=trace,history=history,checkpoints=models,
                cpu=round(time.process_time()-cpu,3),seconds=round(time.perf_counter()-start,3),steps=t*cfg['n']*400)
            save(out/'current.json',row)
            print('partner',m,v,t,round(float(np.mean([z['mean']for z in history[-10:]])),2)if history else '-',row['seconds'],flush=True)
    save(out/'done.json',row)
if __name__=='__main__':
    c=argparse.ArgumentParser()
    c.add_argument('v',type=int);c.add_argument('maps',nargs='+',type=int)
    c.add_argument('--pretrain',default=13,type=int);c.add_argument('--n',default=24,type=int);c.add_argument('--steps',default=128,type=int)
    c.add_argument('--lr',default=.00163,type=float);c.add_argument('--epochs',default=3,type=int)
    c.add_argument('--width',default=64,type=int);c.add_argument('--guard',type=int,default=3600)
    a=c.parse_args()
    for m in a.maps:work(m,a.v,a)

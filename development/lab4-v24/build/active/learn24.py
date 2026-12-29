"""Train a history-conditioned option scheduler by variable-duration PPO."""
from gym24 import *
from math import sqrt
import argparse
P=c.c_void_p;I=c.c_int
def bindatlas():
    lib=c.CDLL(str(HERE/('atlas24.dll' if os.name=='nt'else'atlas24.so')))
    for name,types,returns in [('prepare24',[I,I,I,P,P,I],I),('bank24',[I,P],None),('chart24',[],None),('play24',[I,I,I]+[P]*8,I),('action24',[P,I,I,I,P,P,P,P],I)]:
        f=getattr(lib,name);f.argtypes=types;f.restype=returns
    return lib
def pgfile(m,name):
    if name.startswith("pg"):return pgroot(name[2:])/f'rl{m}.npz'
    a,v,h=name.split('-')
    return HERE/a/f'peer_{m}_{v}'/f'net{h}.npz'
def pgnumbers(m,name):
    w=pgfile(m,name)
    with np.load(w,allow_pickle=False)as f:
        if name.startswith('pg'):
            for key in ('actor_0.kernel','actor_0.bias','actor_1.kernel','actor_1.bias','policy.kernel','policy.bias'):yield f[key]
        else:
            n=len(public()[m]['grid'])*len(public()[m]['grid'][0])*26
            w=len(f['a']);assert w<=80
            full=np.zeros((n,80),'f');full[f['idx'],:w]=f['A']*f['scale'][:,None]
            yield full;yield np.pad(f["a"],(0,80-w))
            yield np.pad(f["B"],((0,80-w),(0,80-w)));yield np.pad(f["b"],(0,80-w))
            yield np.pad(f["C"][:,:6],((0,80-w),(0,0)));yield f["c"][:6]
def concat(arrays):return np.ascontiguousarray(np.concatenate([a.ravel()for a in arrays]),'f')
def group(m,mode='mix'):
    old=pgfiles(m)
    names=list(dict.fromkeys(old[-14:]+old[5:12]))
    fresh=[f'scratch-{s}-{e}'for s in (0,1)for e in (24,40,56,72,80,88,96)]
    if mode=='old':return names
    if mode=='new':return fresh
    if mode=='test':return [f'scratch-2-{e}'for e in (32,64,96)]+old[:4]
    if mode=='mobile':
        return [f'wide-3-{e}'for e in (64,96,128,160,200)]+fresh+names
    return names+fresh
def start(lib,m,names=()):
    spec=public()[m]
    o=initial(spec,0);k=kitchen(o)
    assert all(len(k.dist[p])==len(k.moves)for p in k.pots)
    grid=np.ascontiguousarray(o['objects'],'i').ravel()
    assert lib.prepare24(1,k.w,len(grid),grid.ctypes.data,None,0)==len(k.pots)
    lib.chart24()
    if names:
        data=concat(a for name in names for a in pgnumbers(m,name))
        assert data.size==(26*len(grid)*80+160+80*80+80*6+6)*len(names)
        lib.bank24(len(names),data.ctypes.data)
    return k
def init(rng):
    params=[]
    for f,w,sd in [(128,64,1.25),(64,64,1.2),(64,8,.1)]:
        a=rng.normal(0,sd/sqrt(f),(f,w)).astype('f')
        if w==8:a[:,7]*=8
        params.extend((a,np.zeros(w,'f')))
    return params
def forward(x,h,p):
    a=np.tanh(x@p[0]+p[1]);b=np.tanh(a@p[2]+p[3])
    y=b@p[4]+p[5]
    logits=y[:,:7]+h
    val=np.exp(logits-logits.max(1,keepdims=True))
    return a,b,val/val.sum(axis=1,keepdims=True),y[:,7]
class Trainer:
    def __init__(self,m,args):
        self.g=bindatlas()
        self.cfg=args;self.m=m
        self.rng=np.random.default_rng(args.seed+7919*m)
        self.f=init(self.rng)
        if args.resume:
            with np.load(args.resume)as f:
                self.f=[f[k]for k in 'AaBbCc']
        self.ma=[np.zeros_like(a)for a in self.f];self.mb=[a.copy()for a in self.ma]
        self.step=0;self.names=group(m,args.kind)
        k=start(self.g,m,self.names)
        choices=[]
        spec=public()[m]
        for j in range(2048):
            z=encode(k,initial(spec,452476+j))
            choices.append(z[:2]if j%2==0 else z[1::-1])
        self.origins=np.array(choices,'i')
        self.size=n=args.n
        self.x=np.empty((n*400,128),'f');self.y=np.empty((n*400,16),'f')
        self.prior=np.empty((n*400,7),'f');self.counts=np.zeros(n,'i')
        self.weights={name:sha(pgfile(m,name))for name in self.names}
    def produce(self,epoch,test=False):
        args=self.cfg;n=self.size;g=self.rng
        init=self.origins[g.integers(len(self.origins),size=n)]
        partner=g.integers(len(self.names),size=n,dtype='i')
        extra=g.random(n)<args.static;partner[extra]=-g.integers(1,4,size=extra.sum(),dtype='i')
        temps=g.uniform(.8,1.23,n).astype('f')
        if test:
            partner[:]=np.arange(n)%len(self.names);temps[:]=1.
        weights=concat(self.f)
        count=self.g.play24(int(g.integers(1,1<<30)),n,int(test),*(a.ctypes.data for a in (init,partner,temps,weights,self.x,self.prior,self.y,self.counts)))
        assert 0<count<=n*400 and count==self.counts.sum(),count
        starts=np.cumsum(self.counts)-self.counts
        x=self.x[:count];prior=self.prior[:count];y=self.y[:count]
        assert np.all(np.add.reduceat(y[:,4],starts)==400)
        totals=np.add.reduceat(y[:,5:],starts)
        score=totals[:,3]+totals[:,7]
        stats=dict(epoch=epoch,options=count,mean=float(score.mean()),peer_ids=partner.tolist(),orders=score.astype(int).tolist(),events=totals.sum(0).astype(int).tolist(),zero=int((score==0).sum()))
        if test:return stats
        prior=np.where(prior<-1.e4,-1.e5,prior)
        _,_,p,v=forward(x,prior,self.f)
        acts=y[:,0].astype('i');old=p[np.arange(count),acts]
        assert np.all(old>0)
        g1=args.gamma
        rho=max(.10,1.-epoch/args.steps)
        F,G,H,T=(.073*rho,.080*rho,.11*rho,1.)
        event=y[:,5:]@np.array([F,G,H,T,F,G,H,T,-.016,-.014,0],'f')
        total=event-.006*y[:,4]
        z=g1**y[:,4];adv=np.empty(count,'f')
        diff=total+z*np.roll(v,-1)-v
        diff[starts+self.counts-1]=(total-v)[starts+self.counts-1]
        cont=z*(args.trace**(y[:,4]**.72))
        prev=np.zeros(n,'f')
        for j in range(int(self.counts.max())-1,-1,-1):
            valid=self.counts>j
            pos=starts[valid]+j
            adv[pos]=prev[valid]=diff[pos]+prev[valid]*cont[pos]
        targets=adv+v
        scores=(adv-adv.mean())/max(.04,adv.std())
        lr=args.lr*(1.-.84*epoch/args.steps)
        ent=args.ent*(1.-.86*epoch/args.steps)
        history=[]
        for step in range(args.epochs):
            order=g.permutation(count)
            for l in range(0,count,args.mb):
                sel=order[l:l+args.mb]
                if len(sel)<args.mb//5:continue
                data=x[sel];a,b,pred,val=forward(data,prior[sel],self.f)
                pick=np.arange(len(sel)),acts[sel]
                ratio=pred[pick]/np.maximum(old[sel],1.e-8)
                value=scores[sel]*ratio
                value[((value>0)&(ratio>1.2))|((value<0)&(ratio<.8))]=0.
                logs=np.log(np.maximum(pred,1.e-10));mean=(pred*logs).sum(1,keepdims=True)
                delta=ent*pred*(logs-mean)
                pred[pick]-=1.
                dz=np.empty((len(sel),8),'f')
                dz[:,:7]=pred*value[:,None]+delta
                dz[:,7]=args.value*np.clip(val-targets[sel],-1.,1.)
                dz/=len(sel)
                db=(dz@self.f[4].T)*(1.-b*b)
                da=(db@self.f[2].T)*(1.-a*a)
                grad=(data.T@da,da.sum(0),a.T@db,db.sum(0),b.T@dz,dz.sum(0))
                norm=sqrt(sum(float(np.sum(j*j))for j in grad));self.step+=1
                size=lr*sqrt(1-.999**self.step)/(1-.90**self.step)
                for i,d in enumerate(grad):
                    if norm>.6:d*=.6/norm
                    one,two=self.ma[i],self.mb[i]
                    one*=.9;one+=.1*d
                    two*=.999;two+=.001*d*d
                    self.f[i]-=size*one/(np.sqrt(two)+1.e-6)
                history.append([norm,-mean.mean(),np.abs(ratio-1).mean()])
        stats.update(losses=np.mean(history,0).astype(float).tolist(),value=float(v.mean()))
        return stats


def train(a,m):
    print('start',a.out,m,flush=True)
    folder=HERE/a.out/f'board_{m}';folder.mkdir(parents=True,exist_ok=True)
    sig={s:sha(HERE/s)for s in ('learn24.py','gym24.py','atlas24.cpp','gym24.cpp')}
    cfg=vars(a).copy();cfg['maps']=m
    if (folder/'done.json').exists():
        prior=read(folder/'done.json')
        assert prior['code']==sig and prior['parameters']==cfg
        print('cached',m,prior['history'][-1]['mean'],flush=True)
        return
    t=time.perf_counter();engine=Trainer(m,a)
    results=[];held=[];checkpoints={}
    for epoch in range(a.steps+1):
        if epoch:
            r=engine.produce(epoch)
            results.append(r)
        if epoch%a.save==0 or epoch==a.steps:
            p=folder/f'weights{epoch}.npz'
            np.savez_compressed(p,**dict(zip('AaBbCc',engine.f)))
            checkpoints[str(epoch)]=sha(p)
            probe=engine.produce(epoch,True)
            held.append(probe)
            stamp=dict(code=sig,parameters=cfg,history=results,greedy=held,checkpoints=checkpoints,peers=engine.weights,wall=time.perf_counter()-t)
            save(folder/'current.json',stamp)
            print(m,epoch,'train',round(float(np.mean([v['mean']for v in results[-10:]])),3)if epoch else'init','probe',round(probe['mean'],3),'range',min(probe['orders']),max(probe['orders']),'events',probe['events'][:8],'wall',round(stamp['wall'],2),flush=True)
    save(folder/'done.json',stamp)
if __name__=='__main__':
    q=argparse.ArgumentParser();q.add_argument('out');q.add_argument('maps',nargs='+',type=int)
    q.add_argument('--n',type=int,default=64);q.add_argument('--seed',type=int,default=85799113)
    q.add_argument('--mb',type=int,default=768);q.add_argument('--steps',type=int,default=360);q.add_argument('--epochs',type=int,default=4)
    q.add_argument('--kind',default='mix');q.add_argument('--static',type=float,default=.10)
    q.add_argument('--ent',type=float,default=.041);q.add_argument('--lr',type=float,default=.0025)
    q.add_argument('--gamma',type=float,default=.993);q.add_argument('--trace',type=float,default=.963)
    q.add_argument('--value',type=float,default=.32);q.add_argument('--resume')
    q.add_argument('--save',type=int,default=40)
    a=q.parse_args()
    for m in a.maps:train(a,m)


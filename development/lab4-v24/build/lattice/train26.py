"""Stochastic, duration-aware PPO over menus of complete kitchen jobs."""
from pathlib import Path
import os,sys,ctypes as c
HOME=Path(__file__).resolve().parent
sys.path[:0]=[str(HOME.parent),str(HOME.parent/'active')]
from lab24 import *
import gym24
from gym24 import kitchen,initial,encode,decode,step,feature_tensor
from learn24 import pgfile,concat
from rangetrain24 import board,replicate
from allow24 import guard
import argparse,math,functools
from math import sqrt
I,P=c.c_int,c.c_void_p
def library():
    lib=c.CDLL(str(HOME/('lattice26.dll'if os.name=='nt'else'lattice26.so')))
    for name,args,out in [('prepare24',[I,I,I,P,P,I],I),('config26',[],None),('bank24',[I,P],None),('play26',[I,I,I]+[P]*8,I),('get24',[P],None),('reset24',[P],None),('observe24',[I,P],None),('move24',[P,P],None)]:
        fn=getattr(lib,name);fn.argtypes=args;fn.restype=out
    return lib

def pad(m,f,size):
    with np.load(f,allow_pickle=False)as file:
        if 'actor_0.kernel' in file.files:
            A,a,B,b,C,d=(file[n]for n in ['actor_0.kernel','actor_0.bias','actor_1.kernel','actor_1.bias','policy.kernel','policy.bias'])
        else:
            U,a,B,b,C,d=(file[n]for n in 'AaBbCc')
            A=np.zeros((size*26,len(a)),'f')
            A[file['idx']]=U*file['scale'][:,None];C=C[:,:6];d=d[:6]
        assert A.shape==(26*size,len(a)) and len(a)==len(b)<=96 and C.shape==(len(a),6)
        n=96-len(a)
        return concat([np.pad(A,((0,0),(0,n))),np.pad(a,(0,n)),np.pad(B,((0,n),(0,n))),np.pad(b,(0,n)),np.pad(C,((0,n),(0,0))),d])

def validation(ids):
    lib=library()
    saved=gym24.bind
    gym24.bind=lambda:lib
    try:counts={i:gym24.validate(i,6)for i in ids}
    finally:gym24.bind=saved
    print('checked',counts,flush=True)
    save(HOME/'validated.json',dict(counts=counts,source=sha(HOME/'lattice26.cpp'),simulator=sha(D/'active/gym24.cpp'),total=6*400*len(ids)))

def spec(m):
    return public()[m] if m<10 else board(m-1000)
def pool(m,style):
    if m>=1000:
        j=m-1000
        w=D/'frontier/warm'/f'rl{j}.npz' if j>=8 else R/'unseen/actors'/f'rl{j}.npz'
        v=w.with_name(f'map{j}.npz')
        ps=[pgfile(j,f'range-{replicate(j)}-{step}')for step in (64,96,128)]
        opts={'warm':[v,w,w],'raw':ps,'mixed':[v,w,w]+ps,'focus':[w],'broad':[v,w,w,ps[1],ps[2]]}
        result=opts[style]
    else:
        a=[f'pg24_{i}'for i in range(11,16)]+pgfiles(m)[:10]
        b=[f'scratch-{s}-{e}'for s in (0,1)for e in (48,72,96)]+[f'wide-3-{e}'for e in (104,152,200)]+[f'{r}-0-{e}' for r in ('serve','supply')for e in (80,128,168)]
        group={'warm':a,'raw':b,'mixed':a+b,'focus':a[:5],'broad':a[:10]+pgfiles(m)[12:40:3]+b}[style]
        result=[pgfile(m,z)for z in group]
    assert result and all(p.is_file() for p in result)
    return result
def tables(m,style):
    cfg=spec(m)
    o=initial(cfg,23)
    k=kitchen(o)
    assert not k.bridge and len(k.pots)<=2
    ps=pool(m,style)
    mask=np.ascontiguousarray(np.array(o['objects'],'i').ravel())
    data=np.ascontiguousarray(np.concatenate([pad(m,p,len(mask))for p in ps]))
    origins=[]
    for j in range(320):
        u=encode(k,initial(cfg,87077+j))
        origins.append(u[:2]if j%2==0 else u[1::-1])
    return ps,mask,data,np.array(origins,'i'),k.w
def enter(lib,tup):
    ps,mask,data,_,w=tup
    assert lib.prepare24(1,w,len(mask),mask.ctypes.data,None,0)in(1,2)
    lib.config26()
    lib.bank24(len(ps),data.ctypes.data)
def randomnet(rng):
    p=[]
    for i,j,w in ((384,96,1.05),(96,64,1.12),(64,24,.12)):
        a=(rng.standard_normal((i,j))*w/math.sqrt(i)).astype('f')
        if j==24:a[:,16]*=6.
        p.extend((a,np.zeros(j,'f')))
    return p
def forward(x,h,p):
    a=np.tanh(x@p[0]+p[1]);b=np.tanh(a@p[2]+p[3])
    y=b@p[4]+p[5]
    logits=y[:,:16]+h
    z=np.exp(logits-logits.max(1,keepdims=True))
    return a,b,z/z.sum(1,keepdims=True),y[:,16],y[:,17:]

class Training:
    def __init__(self,args):
        self.cfg=args
        lib=self.lib=library()
        self.rng=np.random.default_rng(args.seed)
        self.f=randomnet(self.rng)
        if args.load:
            with np.load(HOME/args.load)as f:old=[f[k] for k in 'AaBbCc']
            if old[-1].shape==self.f[-1].shape:self.f=old
            else:
                assert old[-1].shape==(10,)
                for j in (0,1,2,3):
                    w=old[j];z=self.f[j];z*=.18
                    z[tuple(slice(0,d)for d in w.shape)]=w
                for j in (4,5):
                    w=old[j];z=self.f[j];z*=.07
                    if w.ndim==1:z[:9]=w[:9];z[16]=w[9]
                    else:z[:48,:9]=w[:,:9];z[:48,16]=w[:,9]
        self.step=0
        self.ma=[np.zeros_like(a) for a in self.f]
        self.mb=[a.copy() for a in self.ma]
        self.loaded=-1
        self.actors={}
        self.data=functools.lru_cache(36)(tables)
        n=args.n
        self.x=np.empty((n*400,384),'f');self.prior=np.empty((n*400,16),'f')
        self.y=np.empty((n*400,16),'f');self.counts=np.empty(n,'i')
    def change(self,m):
        if self.loaded==m:return
        args=self.cfg
        z=self.data(m,args.kind)
        enter(self.lib,z)
        ps,_,_,self.seeds,_=z
        if m not in self.actors:self.actors[m]=[dict(name=p.name,run=p.parent.name,digest=sha(p)) for p in ps]
        self.nc=len(ps);self.loaded=m
    def collect(self,epoch,m,test=False):
        self.change(m)
        args=self.cfg;n=args.n;g=self.rng
        if test:g=np.random.default_rng(558731+3389*m)
        init=self.seeds[g.integers(len(self.seeds),size=n)]
        partner=g.integers(self.nc,size=n,dtype='i')
        extra=g.random(n)<args.static
        partner[extra]=-g.integers(1,4,size=extra.sum(),dtype='i')
        temps=g.uniform(.8,1.28,n).astype('f')
        if test:
            partner[:]=np.arange(n)%self.nc;temps[:]=1.
        weights=concat(self.f)
        count=self.lib.play26(int(g.integers(1,1<<30)),n,int(test),*(v.ctypes.data for v in (init,partner,temps,weights,self.x,self.prior,self.y,self.counts)))
        assert 0<count<=n*400 and self.counts.sum()==count,count
        x=self.x[:count];prior=self.prior[:count];y=self.y[:count]
        starts=np.cumsum(self.counts)-self.counts
        assert np.all(np.add.reduceat(y[:,4],starts)==400)
        totals=np.add.reduceat(y[:,5:],starts)
        score=totals[:,3]+totals[:,7]
        stats=dict(m=m,epoch=epoch,count=count,mean=float(score.mean()),events=totals.sum(0).astype(int).tolist(),zero=int((score==0).sum()),orders=int(score.sum()),steps=int(n*400))
        if test:
            stats.update(all=score.astype(int).tolist())
            return stats
        _,_,p,v,_=forward(x,prior,self.f)
        acts=y[:,0].astype('i');old=p[np.arange(count),acts]
        assert np.all(old>0)
        g1=args.gamma
        rho=max(.04,1.-epoch/args.steps)
        F,G,H,T=(.063*rho,.067*rho,.09*rho,1.)
        event=y[:,5:]@np.array([F,G,H,T,F,G,H,T,-.013,-.013,0],'f')
        total=event-.005*y[:,4]
        local=y[:,[5,7,8,9,11,12,14]]
        aux=np.empty_like(local)
        future=np.zeros((n,7),'f')

        z=g1**y[:,4];adv=np.empty(count,'f')
        diff=total+z*np.roll(v,-1)-v
        diff[starts+self.counts-1]=(total-v)[starts+self.counts-1]
        cont=z*(args.trace**(y[:,4]**.72))
        prev=np.zeros(n,'f')
        for j in range(int(self.counts.max())-1,-1,-1):
            valid=self.counts>j
            pos=starts[valid]+j
            adv[pos]=prev[valid]=diff[pos]+prev[valid]*cont[pos]
            aux[pos]=future[valid]=local[pos]+(.965**y[pos,4])[:,None]*future[valid]
        aux=np.log1p(aux)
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
                data=x[sel];a,b,pred,val,est=forward(data,prior[sel],self.f)
                pick=np.arange(len(sel)),acts[sel]
                ratio=pred[pick]/np.maximum(old[sel],1.e-8)
                value=scores[sel]*ratio
                value[((value>0)&(ratio>1.2))|((value<0)&(ratio<.8))]=0.
                logs=np.log(np.maximum(pred,1.e-10));mean=(pred*logs).sum(1,keepdims=True)
                delta=ent*pred*(logs-mean)
                pred[pick]-=1.
                dz=np.empty((len(sel),24),'f')
                dz[:,:16]=pred*value[:,None]+delta
                dz[:,16]=args.value*np.clip(val-targets[sel],-1.,1.)
                dz[:,17:]=args.aux*(est-aux[sel])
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



def train(a):
    guard(1650)
    folder=HOME/a.out;folder.mkdir(exist_ok=True,parents=True)
    sig={p.name:sha(p)for p in (HOME/'train26.py',HOME/'lattice26.cpp',HOME/'online26.h',D/'macro/prefix24.h',D/'macro/invent24.cpp',D/'active/gym24.cpp')}
    if a.check:validation(a.maps)
    done=folder/'done.json'
    if done.exists():
        assert read(done)['config']==vars(a) and read(done)['code']==sig
        return
    t=Training(a);history=[];checks=[];models={}
    start=time.monotonic();sample=a.probe or a.maps[:min(6,len(a.maps))]
    order=[]
    for epoch in range(0,a.steps+1):
        if epoch:
            if not order:order=t.rng.permutation(a.maps).tolist()
            u=order.pop()
            history.append(t.collect(epoch,u))
        if epoch%a.save==0 or epoch==a.steps:
            path=folder/f'net{epoch}.npz'
            np.savez_compressed(path,**dict(zip('AaBbCc',t.f)))
            models[epoch]=sha(path)
            vals=[t.collect(epoch,m,True) for m in sample]
            checks.append(vals)
            meta=dict(code=sig,config=vars(a),maps={i:spec(i)['id'] for i in a.maps},teachers=t.actors,checks=checks,steps=epoch*a.n*400,train=history,models=models,seconds=round(time.monotonic()-start,2))
            save(folder/'current.json',meta)
            print(a.out,epoch,'fit',round(float(np.mean([x['mean']for x in history[-a.save:]])),3) if epoch else '-','probe',','.join(str(round(x['mean'],3))for x in vals),'seconds',meta['seconds'],flush=True)
    save(done,meta)

if __name__=='__main__':
    q=argparse.ArgumentParser()
    q.add_argument('out');q.add_argument('maps',type=int,nargs='+')
    q.add_argument('--kind',default='mixed');q.add_argument('--n',type=int,default=64);q.add_argument('--mb',type=int,default=1024)
    q.add_argument('--seed',type=int,default=472241);q.add_argument('--steps',type=int,default=600);q.add_argument('--save',type=int,default=50)
    q.add_argument('--lr',type=float,default=.0026);q.add_argument('--epochs',type=int,default=4)
    q.add_argument('--ent',type=float,default=.036);q.add_argument('--static',type=float,default=.11)
    q.add_argument('--aux',type=float,default=.11)
    q.add_argument('--value',type=float,default=.29);q.add_argument('--gamma',type=float,default=.993)
    q.add_argument('--trace',type=float,default=.967);q.add_argument('--check',action='store_true')
    q.add_argument('--load');q.add_argument('--probe',nargs='+',type=int)
    train(q.parse_args())



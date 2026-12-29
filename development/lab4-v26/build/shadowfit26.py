"""Train a paired action advantage model, validate on excluded partners."""
from shadowdata26 import *
import branch26
def unpack(root,key):
    chunks=sorted(root.glob('part*.npz'))
    return np.concatenate([np.load(f)[key]for f in chunks],axis=0).astype('f'if key!='meta'else'i')
def validation(pred,z,h,y,focus):
    mask=y>-80;pred=np.where(mask,pred,-100.)
    actual=y[np.arange(len(y)),focus]
    work=[]
    for margin in [0.,.035,.075,.125,.19]:
        scores=pred+np.maximum(-14.,z-z.max(1,keepdims=True))*.005
        scores[:,12:]-=.036
        scores[np.arange(len(y)),focus]+=margin
        b=scores.argmax(1)
        nxt=y[np.arange(len(y)),b]
        work.append([float(margin),round(float((focus!=b).mean()),4),round(float((nxt-actual).mean()),6)])
    return work
def learn(tag,cfg):
    root=OUT/tag;spec=read(root/'spec.json');m=spec['config']['m']
    chunks=sorted(root.glob('part*.npz'))
    if len(chunks)!=spec['config']['chunks']and not cfg.early:
        print('not ready',tag,len(chunks),flush=True);return
    t=time.perf_counter();guard(cfg.guard)
    rng=np.random.default_rng(cfg.seed+m*139)
    x=unpack(root,'x');h=unpack(root,'h');y=unpack(root,'y');meta=unpack(root,'meta')
    p=params(m,spec['config']['tag']);assert sha(p)==spec['baseline']
    with np.load(p,allow_pickle=False)as f:policy=[f[k]for k in 'AaBbCc']
    alpha=np.tanh(x[:,:len(policy[0])]@policy[0]+policy[1])
    beta=np.tanh(alpha@policy[2]+policy[3])
    z=(beta@policy[4]+policy[5])[:,:-1]+h
    del alpha,beta
    n=len(x);f=branch26.feature(x,h,z)
    del x
    focus=meta[:,5];target=y[:,0];valid=target>-80
    assert (valid.sum(1)>=2).all()and np.all(valid[np.arange(n),focus])
    weight=valid.astype('f')/(1+np.clip(y[:,1],0,1)*.8)
    weight[np.arange(n),focus]*=1.4
    weights=weight.sum(1,keepdims=True)
    norm=weight/weights
    yy=np.clip((target-(norm*target).sum(1,keepdims=True)),-1.4,1.4)
    n0=len(spec['names']);test=(meta[:,1]%6==1)if n0>=8 else(meta[:,1]==1)
    # One peer per six is excluded from both fitting and normalization for diagnostics.
    source=np.where(~test)[0] if not cfg.all else np.arange(n)
    loc=np.mean(f[source],axis=0);spread=np.maximum(np.std(f[source],axis=0),.22)
    f=(f-loc)/spread
    dim=cfg.width;na=h.shape[1];hidden=56
    params0=[v for a,b,r in [(f.shape[1],dim,.74),(dim,hidden,.99),(hidden,na,.13)]for v in [rng.standard_normal((a,b),dtype='f')*(r/math.sqrt(a)),np.zeros(b,'f')]]
    step=0;buf=[np.zeros_like(v)for v in params0];vs=[np.zeros_like(v)for v in params0]
    record=[]
    folder=root/cfg.out;folder.mkdir(exist_ok=True)
    for epoch in range(1,cfg.steps+1):
        if available()<3200:guard(4050)
        ids=rng.permutation(source)
        rms=0.
        for u in range(0,len(ids),cfg.batch):
            j=ids[u:u+cfg.batch]
            if len(j)<64:continue
            a,b,c0,d,e,g=params0;X=f[j];X0=np.tanh(X@a+b);X1=np.tanh(X0@c0+d)
            if cfg.drop:
                q=(rng.random(X1.shape,dtype='f')>=cfg.drop)/(1.-cfg.drop);q=q.astype('f')
                mid=X1*q
            else:mid=X1
            v=mid@e+g
            w=norm[j];err=v-(w*v).sum(1,keepdims=True)-yy[j]
            rms+=(w*err**2).sum()
            dz=np.clip(err,-cfg.huber,cfg.huber)
            dz=w*(dz-(w*dz).sum(1,keepdims=True))/len(j)
            dt=(dz@e.T)*(1-X1*X1)
            if cfg.drop:dt*=q
            da=(dt@c0.T)*(1-X0*X0)
            grads=[X.T@da,da.sum(0),X0.T@dt,dt.sum(0),mid.T@dz,dz.sum(0)]
            step+=1;lr=cfg.lr*(1-.86*(epoch-1)/cfg.steps);scale=lr*math.sqrt(1-.999**step)/(1-.9**step)
            for v,g0,ma,ms in zip(params0,grads,buf,vs):
                ma*=.9;ma+=g0*.1;ms*=.999;ms+=.001*g0*g0
                v*=1.-lr*cfg.wd;v-=scale*ma/(np.sqrt(ms)+1.e-7)
        a,b,c0,d,e,g=params0
        score=np.tanh(np.tanh(f[test]@a+b)@c0+d)@e+g
        w=norm[test]
        err=score-(score*w).sum(1,keepdims=True)-yy[test]
        rm=float(np.sqrt(np.mean(np.sum(w*err**2,axis=1))))
        vals=validation(score,z[test],h[test],target[test],focus[test])
        file0=folder/f'q{epoch}.npz'
        conv=a/spread[:,None]
        np.savez_compressed(file0,A=conv,a=b-loc@conv,B=c0,b=d,C=e,c=g)
        assert np.isfinite(rm)
        record.append(dict(epoch=epoch,rm=rm,values=vals,sha=sha(file0)))
        if epoch in (1,2,4,7,10,13,cfg.steps):
            print(tag,epoch,len(source),len(score),round(float(np.sqrt(rms/len(source))),4),round(rm,4),'switch & gain',vals[1][1:],vals[2][1:],vals[3][1:],'sec',round(time.perf_counter()-t),flush=True)
    save(folder/'fit.json',dict(history=record,spec=sha(root/'spec.json'),training=len(source),test=len(score),config=vars(cfg),source=sha(__file__)))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('tags',nargs='+');p.add_argument('--out',default='paired')
    p.add_argument('--early',action='store_true');p.add_argument('--all',action='store_true')
    for k,v in dict(width=128,steps=16,batch=384,seed=1102816,guard=5100,drop=.10,huber=.45,lr=.0027,wd=.012).items():p.add_argument('--'+k,type=type(v),default=v)
    a=p.parse_args()
    for tag in a.tags:learn(tag,a)

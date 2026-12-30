"""Layout-grouped regression and pairwise estimation. No evaluation layouts in training."""
from archbatch30 import *
from grocer30 import inference,features,candidates
import atlasmake30 as cat
def pool(folder):
    training=folder=='orchard'
    path=HOME/'search/archer'/folder
    files=sorted(path.glob('*.json'))
    batch=[];labels=[];group=[];ids=[];sources=[];map_hash=[]
    for f in files:
        d=read(f);assert d['complete']
        m=d['m'];spec=cat.nc.terrain(m)if training else terrain(m)
        assert spec['map_hash']==d['map']
        k,_=observe(spec,d['seeds'][:1]);opts=candidates(k)
        assert list(opts)==[tuple(tuple(p)for p in r['counters'])for r in d['results']]
        if d['best']<0:continue
        X=features(k,opts)
        values=[];scores=[]
        for rec in d['results']:
            n=np.log(max(1.,rec['states']*.001))
            if rec['status']:
                values.append([-1.1,-1,0,6.28,0]);continue
            o,t,u=[np.asarray(rec[q])for q in ('orders','last','future')]
            span=np.where(u<999,u-t,np.maximum(1,t)/np.maximum(o,1))
            margin=np.clip((400-t)/np.maximum(1,span),0.,.999)
            values.append([rec['mean'],float(np.mean(o+margin)),0,n,1]);scores.append(rec['mean'])
        q=np.asarray(values,'f');ok=q[:,4]>.5
        assert len(scores)
        q[ok,:2]-=np.max(q[ok,:2],axis=0)
        q[ok,2]=np.exp(q[ok,1]*4.)
        q[:,:2]=np.maximum(q[:,:2],-2.4)
        q[:,3]-=4.48
        batch.append(X);labels.append(q);group.extend([len(ids)]*len(q));ids.append(m);sources.append(f);map_hash.append(d['map'])
    return np.concatenate(batch),np.concatenate(labels),np.array(group),sources,map_hash
def fit(X,Y,G,seed,epochs):
    rng=np.random.default_rng(seed)
    def init(k,l):return (rng.normal(size=(k,l))*np.sqrt(1.2/k)).astype('f')
    A=init(X.shape[1],88);B=init(88,40);C=init(40,4)
    a=np.zeros(88,'f');b=np.zeros(40,'f');c=np.zeros(4,'f')
    params=[A,a,B,b,C,c]
    mom=[np.zeros_like(w)for w in params];var=[w.copy()for w in mom]
    def forward(xx):
        p=np.tanh(xx@A+a);r=np.tanh(p@B+b);return p,r,r@C+c
    xmean=X.mean(0);scale=1./np.maximum(.2,X.std(0))
    X=np.clip((X-xmean)*scale,-5.,5.)
    # Resample by kitchen, maintaining both sides of each contrast together.
    groups=np.bincount(G);start=np.cumsum(groups)-groups
    weights=np.array([.70,1.15,.40,.35],'f')
    step=0
    for it in range(epochs):
        seq=rng.permutation(len(X))
        for j in range(0,len(X),320):
            idx=seq[j:j+320];m=len(idx)
            other=start[G[idx]]+rng.integers(0,groups[G[idx]])
            sub=np.concatenate((idx,other))
            x=X[sub];y=Y[sub]
            p,r,pred=forward(x);err=pred-y[:,:4]
            dy=np.clip(err,-.42,.42)*weights
            pair=np.clip(err[:m]-err[m:],-.39,.39)*np.array([.88,1.35,.4,.14],'f')
            dy[:m]+=pair;dy[m:]-=pair
            dy/=max(1,m)
            dr=(dy@C.T)*(1-r**2)
            dp=(dr@B.T)*(1-p**2)
            grad=[x.T@dp,dp.sum(0),p.T@dr,dr.sum(0),r.T@dy,dy.sum(0)]
            step+=1
            rate=.0022*(1.-.89*it/epochs)*np.sqrt(1.-.999**step)/(1.-.9**step)
            for w,g,u,v in zip(params,grad,mom,var):
                u*=.9;u+=.1*g;v*=.999;v+=.001*g*g
                w*=.99998;w-=rate*u/(np.sqrt(v)+1.e-7)
    c[3]+=4.48
    return dict(zip('aubvcw',params)),xmean,scale
def test(X,Y,G,state):
    out=inference(X,state)
    rate=out[:,0]+.28*out[:,1]+.04*out[:,2]
    size=np.exp(out[:,3])
    for limit in [165,226,309,390]:
        score=rate-.0021*np.maximum(size-.89*limit,0)-.00009*size
        pick=[idx[np.argmax(score[idx])]for j in np.unique(G)for idx in [np.flatnonzero(G==j)]]
        print(limit,'N',len(pick),'mean',round(float(Y[pick,0].mean()),3),
              'opt',int((Y[pick,0]==0.).sum()),'cap',int((Y[pick,4]==0.).sum()),
              'avg cost',int(np.exp(Y[pick,3]+4.48).mean()))
if __name__=='__main__':
    q=argparse.ArgumentParser()
    q.add_argument('dest');q.add_argument('--epochs',type=int,default=44);q.add_argument('--count',type=int,default=5);q.add_argument('--seed',type=int,default=471331)
    q.add_argument('--guard',type=int,default=2510)
    c=q.parse_args()
    budget(c.guard)
    x,y,g,f,m=pool('orchard')
    a,b,r,v,h=pool('shallow')
    assert not set(m).intersection(h)
    print('labeled records',len(x),'layouts',len(f),'hold-out',len(v),flush=True)
    take=g%11!=5
    def ensemble(take,n):
        runs=[]
        for j in range(n):
            weights,mean,norm=fit(x[take],y[take],g[take],c.seed+971*j,c.epochs+3*j)
            runs.append(weights)
        state={k:np.array([d[k]for d in runs]) for k in runs[0]}
        for key in 'uvw':state[key]=state[key][:,None,:]
        state.update(mean=mean,norm=norm)
        return state
    test(x[~take],y[~take],g[~take],ensemble(take,2))
    result=ensemble(np.ones(len(g),bool),c.count)
    dest=P/('grocer30_'+c.dest+'.npz')
    assert not dest.exists()
    np.savez_compressed(dest,**result)
    test(a,b,r,result)
    save(dest.with_suffix('.json'),dict(source=memo([P/'grocerfit30.py',P/'grocer30.py',P/'orchardplan30.py']+f),weights=sha(dest),maps=m,settings=vars(c)))


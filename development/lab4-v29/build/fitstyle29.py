"""Estimate style from on-policy observation prefixes, holding out entire kitchens."""
from common29 import *
from arrival25 import predict
from assist29 import grad
from collections import defaultdict
ROOT=BUILD/'habits'
COLUMNS=['x','g','i','ep','t','orig']
TYPES=('floor','wall')
def gather(pool,wall):
    arrays=[];mats={};counts=0
    for ix in range(160 if pool=='train'else 40):
        if bool(ix%5==4)!=wall:continue
        f=ROOT/pool/f'{ix}.npz'
        data=np.load(f,allow_pickle=False)
        assert str(data['code'])==sha(BUILD/'tempo29.py')
        assert str(data['runner'])==sha(BUILD/'habit29.py')
        if pool=='train':assert read(BUILD/'layouts.json')[ix]['split']=='train'
        vals=[data[k]for k in COLUMNS]
        arrays.append(vals+[np.full(len(vals[0]),ix,int)])
        mats[ix]=sha(f);counts+=len(np.unique(vals[2]*10000+vals[3]))
    return [np.concatenate(y) for y in zip(*arrays)],mats
def forward(x,p):
    A,a,B,b,C,c=p
    u=np.tanh(x@A+a);v=np.tanh(u@B+b);r=v@C+c
    z=np.exp(r-r.max(axis=1,keepdims=True))
    return u,v,z/z.sum(axis=1,keepdims=True)
def accuracy(pred,labels):
    a=pred.argmax(1)
    return [round(v,5)for v in (float(np.mean(a==labels)),float(-np.log(pred[np.arange(len(a)),labels].clip(1.e-7)).mean()),float(np.mean((a==2)&(labels!=2))),float(np.mean((a!=2)&(labels==2))))]
def fit(x,y,split,idx,nstep=35):
    seed=493172+idx*192517;rng=np.random.default_rng(seed)
    mean=x[~split].mean(0)
    gain=1./np.maximum(x[~split].std(0),.045)
    x=np.clip((x-mean)*gain,-4,4)
    def layer(n,d,k):return [rng.normal(0,k/np.sqrt(n),(n,d)).astype('f'),np.zeros(d,'f')]
    p=layer(x.shape[1],64,.8)+layer(64,32,.8)+layer(32,3,.62)
    mu=[np.zeros_like(u)for u in p];var=[np.zeros_like(u)for u in p]
    inds=np.flatnonzero(~split)
    best=1.e3;opt=None;trace=[];t=0
    for r in range(nstep):
        order=rng.permutation(inds)
        lr=.0026*(1.-.84*r/nstep)
        for k in range(0,len(order),416):
            row=order[k:k+416]
            if len(row)<45:continue
            sub=x[row];target=y[row]
            sub=sub*(rng.random(sub.shape)>.087).astype('f')/.913
            u,v,d=forward(sub,p)
            d[np.arange(len(d)),target]-=.985
            d-=.005
            d*=np.where(target<2,1.28,1.)[:,None]
            ds=grad(p,sub,u,v,d/len(d));t+=1
            factor=lr*math.sqrt(1-.999**t)/(1-.9**t)
            for j,q in enumerate(ds):
                q+=.000065*p[j]
                mu[j]*=.9;mu[j]+=.1*q;var[j]*=.999;var[j]+=.001*q*q
                p[j]-=factor*mu[j]/(np.sqrt(var[j])+1.e-6)
        a=accuracy(forward(x[split],p)[2],y[split])
        trace.append(a)
        value=a[1]+.12*a[2]
        if value<best:best=value;opt=[u.copy()for u in p]
    return [mean,gain,*opt],trace
def learn(wall):
    kind=TYPES[wall]
    (x,g,i,ep,t,prior,r),ids=gather('train',wall);y=g.clip(max=2)
    assert x.dtype==np.float32 and np.all(np.isfinite(x))
    folds=[];metrics={}
    stem=ROOT/kind
    for j in range(3):
        split=(r//5%4==j) if wall else (r//5+r%5)%6==j
        p,trace=fit(x,y,split,j,32 if wall else 23)
        cols=['center','gain','A','a','B','b','C','c']
        dest=ROOT/f'{kind}{j}.npz'
        np.savez_compressed(dest,**dict(zip(cols,p)))
        folds.append((dest.name,sha(dest),trace))
        print(kind,len(x),j,np.round(min(trace,key=lambda a:a[1]),4),flush=True)
    (vx,vg,vi,ve,vt,orig,vr),dev=gather('dev',wall);vy=vg.clip(max=2)
    scores=[]
    for j in range(3):
        w=np.load(ROOT/f'{kind}{j}.npz')
        scores.append(predict(vx,tuple(w[k]for k in cols)))
    post=np.stack(scores).mean(0)
    metrics['old']=accuracy(orig[:,:3],vy)
    metrics['new']=accuracy(post,vy)
    print(kind,metrics,flush=True)
    np.savez_compressed(ROOT/f'{kind}-dev.npz',p=post,g=vg,y=vy,i=vi,t=vt,r=vr,prior=orig,ep=ve)
    save(stem.with_suffix('.json'),dict(kind=kind,train=ids,dev=dev,models=folds,metrics=metrics,inputs=len(x),source=memo([Path(__file__),BUILD/'habit29.py',BUILD/'tempo29.py'])))
if __name__=='__main__':
    for kind in sys.argv[1:]:learn(kind=='wall')


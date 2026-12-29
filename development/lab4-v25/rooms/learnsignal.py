"""Training and peer-level validation for a tiny motion classifier."""
from drive import *
from signals import Signals
TRAIN=('rules','bc','pg','recruit','fresh')
EVAL=('aurora','bonus','comet')
GENRES={'rules':0,'bc':0,'comet':0,'pg':1,'aurora':1,'recruit':2,'bonus':2,'fresh':3}
MOMENTS=tuple(range(14,31,2))+tuple(range(32,72,4))+tuple(range(72,136,8))+tuple(range(136,256,16))+tuple(range(256,360,24))
def build(groups):
    k=kitchen(initial(MAP,7));stamp=sha(D/'signals.py')
    rows=[]
    for name in groups:
        genre=GENRES[name]
        path=D/'fit'/f'{name}.npz';path.parent.mkdir(exist_ok=True)
        if path.exists():
            with np.load(path,allow_pickle=False)as f:
                if f['stamp']==stamp:
                    rows.append((name,f['X'],f['Y']))
                    continue
        values=[]
        for actor in SETS[name]:
            data,trs=source(actor)
            for tr in trs:
                moments=[];sig=Signals();last=4
                for t,line in enumerate(tr):
                    if line[9]is not None:
                        sig.watch(k,restore(line,0),0,last)
                        if t in MOMENTS:moments.append(sig.features(line[9]))
                    elif t in MOMENTS:moments.append(None)
                    last=line[6]
                moments=[v if v is not None else [0.]*75 for v in moments]
                values.append(moments)
        X=np.asarray(values,dtype='f');Y=np.full(X.shape[:2],genre,dtype='i')
        np.savez_compressed(path,X=X,Y=Y,stamp=stamp)
        rows.append((name,X,Y));print(name,X.shape,flush=True)
    return rows
def initialize(rows,subset,seed,hidden,epochs,noise):
    rng=np.random.default_rng(seed)
    xs=np.concatenate([x for n,x,y in rows if n in subset])
    ys=np.concatenate([y for n,x,y in rows if n in subset])
    X=xs.reshape(-1,xs.shape[-1]);Y=ys.ravel()
    valid=X[:,0]>0;X=X[valid];Y=Y[valid]
    center=X.mean(0);scale=1/np.maximum(X.std(0),.013)
    X=np.clip((X-center)*scale,-4,4)
    targets=np.eye(4,dtype='f')[Y]
    frac=np.bincount(Y,minlength=4)/len(Y)
    weight=np.array([.42,.20,.26,.12],dtype='f')/frac.astype('f')
    W=weight[Y,None]
    n,d=X.shape
    p=[rng.normal(0,np.sqrt(2/(d+hidden)),(d,hidden)).astype('f'),np.zeros(hidden,'f'),rng.normal(0,.125,(hidden,4)).astype('f'),np.zeros(4,'f')]
    a,b=([np.zeros_like(z)for z in p]for _ in range(2));steps=0
    for ep in range(epochs):
        order=rng.permutation(n)
        for start in range(0,n,384):
            ix=order[start:start+384]
            x=X[ix];x=x+rng.normal(0,noise,x.shape).astype('f')
            mask=(rng.random(x.shape)>.055).astype('f');x*=mask
            A,h,B,c=p
            hidden=np.tanh(x@A+h)
            z=hidden@B+c
            y=np.exp(z-z.max(axis=1,keepdims=True));y/=y.sum(axis=1,keepdims=True)
            dz=(y-targets[ix])*W[ix]/len(ix)
            u=(dz@B.T)*(1-hidden**2)
            grad=(x.T@u+0.0007*A,u.sum(0),hidden.T@dz+0.0008*B,dz.sum(0))
            steps+=1
            rate=.0035*min(1.,(epochs-ep)/6)*(1-.999**steps)**.5/(1-.9**steps)
            for q,m,v,g in zip(p,a,b,grad):
                m*=.9;m+=.1*g
                v*=.999;v+=.001*g*g
                q-=rate*m/(np.sqrt(v)+1.e-8)
    return (center,scale)+tuple(p)
def predict(X,p):
    center,scale,A,h,B,c=p
    z=np.tanh(np.clip((X-center)*scale,-4,4)@A+h)@B+c
    v=np.exp(z-z.max(axis=-1,keepdims=True))
    return v/v.sum(axis=-1,keepdims=True)
def assess(rows,ps):
    for name,X,Y in rows:
        probs=np.stack([predict(X,p)for p in ps]).mean(0)
        group=GENRES[name]
        stats=[]
        for th in(.5,.25,.12,.06,.03,.015):
            score=probs[:,:,0]+probs[:,:,3]
            found=(score<th)&(X[:,:,0]>0)
            vals=np.min(np.where(found,np.array(MOMENTS),400),axis=1)
            stats.append([int((vals<400).sum()),round(float(vals.mean()),1),int((vals<42).sum())])
        acc=(probs.argmax(-1)==Y).mean()
        early=(probs[:,:12].argmax(-1)==Y[:,:12]).mean()
        print(name,len(Y),round(float(acc),3),round(float(early),3),stats,flush=True)
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('name');ap.add_argument('--groups',nargs='+',default=TRAIN+EVAL)
    ap.add_argument('--train',nargs='+',default=TRAIN);ap.add_argument('--count',type=int,default=4)
    ap.add_argument('--hidden',type=int,default=24);ap.add_argument('--epochs',type=int,default=32)
    ap.add_argument('--noise',type=float,default=.16);ap.add_argument('--seed',type=int,default=811733)
    c=ap.parse_args()
    rows=build(c.groups)
    ps=[initialize(rows,c.train,c.seed+15331*j,c.hidden,c.epochs,c.noise)for j in range(c.count)]
    file=D/'fit'/(c.name+'.npz')
    np.savez_compressed(file,**{x:np.asarray(v).astype('f')for x,v in zip('msAaBb',zip(*ps))})
    save(file.with_suffix('.json'),dict(options=vars(c),archive=sha(file),features=sha(D/'signals.py'),model=sha(__file__),groups=c.train))
    print('fit',file,sha(file),mem(),flush=True)
    assess(rows,ps)
if __name__=='__main__':main()


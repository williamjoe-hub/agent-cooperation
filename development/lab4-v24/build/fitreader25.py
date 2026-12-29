"""Map-disjoint estimation of teammate family from in-episode evidence."""
from pattern25 import *
from math import sqrt

def pages(groups):
    records=[];index={}
    for j in groups:
        if not all(file(j,key).exists() for key in fams):continue
        for g,key in enumerate(fams):
            p=file(j,key);f=D/'features25'/p.with_suffix('.npz').name
            data(j,g)
            with np.load(f,allow_pickle=False)as v:
                assert v['source']==sha(p) and v['code']==sha(D/'readstyle25.py')
                records.append(v['x'])
            index[f.name]=sha(f)
    return np.concatenate(records),index

def fw(x,w):
    y=np.tanh(x@w[0]+w[1]);a=np.tanh(y@w[2]+w[3])
    r=a@w[4]+w[5]
    p=np.exp(r-r.max(1,keepdims=True))
    return y,a,p/p.sum(1,keepdims=True)
def fit(x,y,seed,rate,width,epochs):
    r=np.random.default_rng(seed);w=[]
    for m,n in ((x.shape[1],width),(width,24),(24,4)):
        w.extend([(r.normal(size=(m,n))*sqrt(1.8/(m+n))).astype('f'),np.zeros(n,'f')])
    mom=[np.zeros_like(z)for z in w];var=[v.copy()for v in mom]
    j=0
    pool=[np.flatnonzero(y==v)for v in range(4)]
    for ep in range(epochs):
        idx=np.stack([r.choice(v,size=(len(x)+3)//4) for v in pool],1).ravel()
        for f in range(0,len(idx),384):
            sel=idx[f:f+384]
            a=x[sel].copy()
            if rate:
                a*=r.random(a.shape)>rate
                a+=r.normal(scale=.032,size=a.shape).astype('f')
            p,q,z=fw(a,w)
            z-=.0025;z[np.arange(len(sel)),y[sel]]-=.99
            z/=len(sel)
            r2=(z@w[4].T)*(1.-q*q)
            r1=(r2@w[2].T)*(1.-p*p)
            grads=[a.T@r1,r1.sum(0),p.T@r2,r2.sum(0),q.T@z,z.sum(0)]
            j+=1;lr=.0034*(1-.85*ep/epochs)*sqrt(1.-.999**j)/(1.-.9**j)
            for a,b,c,d in zip(w,mom,var,grads):
                b*=.9;b+=.1*d
                c*=.999;c+=.001*d*d
                a-=lr*(b/(np.sqrt(c)+1.e-6)+.007*a)
    return w
def metrics(x,out):
    y=x[:,1].astype('i');test={}
    for l,u in [(9,20),(20,40),(40,80),(80,160),(160,401),(0,401)]:
        i=np.flatnonzero((x[:,4]>=l)&(x[:,4]<u))
        a=y[i];b=out[i].argmax(1)
        cm=np.bincount(4*a+b,minlength=16).reshape(4,4)
        pct=cm/np.maximum(1,cm.sum(1,keepdims=True))
        off=(out[i,2:4].sum(1)>.60)
        test[str(l)]=dict(range=[l,u],map_count=len(set(x[i,0])),records=len(i),conf=cm.tolist(),overall=float(np.mean(a==b)),
                          raw=round(float(pct[3,3]),5),warm=round(float(pct[2,2]),5),trigger=[round(float(off[a==v].mean()),5) for v in range(4)])
    return test
def train(name,train,valid):
    raw,source=pages(train)
    other,report=pages(valid)
    assert not set(raw[:,0])&set(other[:,0])
    center=raw[:,5:].mean(0)
    inv=1/np.maximum(raw[:,5:].std(0),.017)
    def normalize(x):return np.clip((x[:,5:]-center)*inv,-4,4)
    x=normalize(raw);y=raw[:,1].astype('i')
    check=normalize(other)
    out=[];wts={'center':center,'inv':inv}
    params=[(52817,.045,48,32),(819127,.018,64,28),(910234,.068,64,38),(673109,.04,40,24)]
    print(len(x),len(check),sorted(set(map(int,raw[:,0]))),sorted(set(map(int,other[:,0]))),flush=True)
    for j,c in enumerate(params):
        model=fit(x,y,*c)
        for n,w in zip('AaBbCc',model):wts[str(j)+n]=w
        out.append(fw(check,model)[2])
    path=D/'nets'/f'{name}.npz'
    np.savez_compressed(path,**wts)
    m=metrics(other,np.mean(out,0))
    save(path.with_suffix('.json'),dict(source=source,valid=report,train=sorted(set(map(int,raw[:,0]))),test=sorted(set(map(int,other[:,0]))),inputs=sha(D/'readstyle25.py'),script=sha(__file__),target=sha(path),reports=m,params=params))
    for k,d in m.items():print(k,round(d['overall'],4),d['trigger'],flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('name');p.add_argument('--count',type=int)
    u=p.parse_args();guard(1980)
    if u.count:train(u.name,list(range(u.count))+list(range(128,128+u.count)),list(range(u.count,24))+list(range(128+u.count,160)))
    else:train(u.name,[x for x in range(24)if x not in range(8,16)]+list(range(128,152)),list(range(8,16))+list(range(152,160)))

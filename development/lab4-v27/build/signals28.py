"""Auxiliary motion and task prediction on generated training layouts, including rotated coordinates."""
from discovery27 import *
from predictor27 import COEF,CLASSES
import rotations28
from types import SimpleNamespace
def build(a):
    guard(a.guard)
    m=0;n=a.n;nx=768;t0=time.perf_counter()
    dest=ACT/'lantern28.npz';done=dest.with_suffix('.json')
    if done.exists():
        assert read(done)['sha']==sha(dest)
        return
    rng=np.random.default_rng(a.seed)
    dll=lib('lantern28')
    kits,grid,crew,_,_,library=ingredients(SimpleNamespace(group='all',more=64,extra=0,view=1))
    seq=np.concatenate([rng.permutation(len(kits))for _ in range(2+a.epochs//len(kits))]).tolist()
    assert all(grid)
    K=4
    fn=dll.guide27;fn.argtypes=[I,I,I,U,U,U,U,I,U,U,U];fn.restype=I
    coaches=[ACT/(s+'.npz')for s in ('port/net4800','port/net2100','boreal/net2880','saddle/net2880','violet/net1440','lens/net1800')]
    p=[]
    for f in coaches:
        with np.load(f)as z:p.extend(z[k]for k in 'AaBbCc')
    bank=joined(p)
    assert len(bank)==len(coaches)*((nx-127)*80+81*48+49*19)
    y0=np.zeros((n*100,12),np.int16)
    x0=np.zeros((n*100,nx),'f')
    report=np.zeros(n,'f')
    def draw(seed):
        r=np.random.default_rng(seed)
        case=seq.pop()
        starts=enable(dll,kits[case])
        idx=r.integers(len(starts),size=n)
        who=r.integers(K,size=n,dtype='i')
        temp=r.uniform(.795,1.21,size=n).astype('f')
        loc=starts[idx];v=fn(seed,n,4,loc.ctypes.data,who.ctypes.data,temp.ctypes.data,bank.ctypes.data,len(coaches),x0.ctypes.data,y0.ctypes.data,report.ctypes.data)
        assert v==n*100
        pick=library[case][r.integers(len(library[case]))]
        order,sign,act=rotations28.extend(*pick,True)
        return np.ascontiguousarray(x0[:,order]*sign),rotations28.convert(y0,act),float(report.mean())
    size=a.cache*n*100
    storage=np.zeros((size,nx),'f')
    labels=np.zeros((size,12),'i2')
    va,vb,initial=draw(76141123+m)
    va=va.copy();vb=vb.copy()
    weights=randomnet(rng,(nx,80,48,79))
    weights[-2]*=1.9
    mu=[np.zeros_like(v)for v in weights];sq=[v.copy()for v in mu]
    batch=0
    def update(x,y,lr):
        nonlocal batch
        A,b,C,d,E,f=weights
        aa=np.tanh(x@A+b)
        h=np.tanh(aa@C+d)
        l=h@E+f
        total=0.;acc=[]
        index=0
        for j,width0 in enumerate(CLASSES):
            p=l[:,index:index+width0];index+=width0
            p-=p.max(1,keepdims=True);np.exp(p,out=p);p/=p.sum(1,keepdims=True)
            idx=y[:,j];valid=idx>=0
            if lr is None:
                total+=float(np.mean(-np.log(p[valid,idx[valid]]+1e-12)))*COEF[j]
                acc.append(round(float(np.mean(p.argmax(1)[valid]==idx[valid])),4))
            else:
                p[~valid]=0.;p[valid,idx[valid]]-=1.;p*=COEF[j]/len(y)
        if lr is None:return round(total,4),acc
        dh=l@E.T*(1-h*h);da=dh@C.T*(1-aa*aa)
        grad=(x.T@da,da.sum(0),aa.T@dh,dh.sum(0),h.T@l,l.sum(0))
        batch+=1;step=lr*sqrt(1-.999**batch)/(1-.9**batch)
        for i,g in enumerate(grad):
            mu[i]*=.9;mu[i]+=.1*g
            sq[i]*=.999;sq[i]+=.001*g*g
            weights[i]-=step*mu[i]/(np.sqrt(sq[i])+1.e-6)
    history=[]
    loss,accuracy=update(va,vb,None)
    print(m,'before',initial,loss,accuracy,flush=True)
    for j in range(a.epochs):
        q,z,avg=draw(int(rng.integers(1,1<<30)))
        start=j%a.cache*n*100;storage[start:start+len(q)]=q;labels[start:start+len(q)]=z
        upto=min(size,(j+1)*len(q))
        rate=a.lr*(1-.79*max(0,2*j/a.epochs-1))
        for b in range(a.updates):
            ids=rng.integers(upto,size=a.mb)
            update(storage[ids],labels[ids],rate)
        if (j+1)%15==0 or j==a.epochs-1:
            loss,accuracy=update(va,vb,None)
            elapsed=round(time.perf_counter()-t0,2)
            history.append(dict(epoch=j+1,mean=avg,loss=loss,acc=accuracy,elapsed=elapsed))
            print(m,j+1,round(avg,3),loss,accuracy[0],accuracy[1],accuracy[5],accuracy[9],elapsed,flush=True)
    np.savez_compressed(dest,**dict(zip('AaBbCc',weights)))
    assert sha(dest)=='5e78c375a5f685144f3169cf7871accf24339357ac4925318be46da4c2dbaf9d'
    save(done,dict(config=vars(a),history=history,rolls=n*400*(1+a.epochs),sha=sha(dest),
        models=crew,inputs={str(f.relative_to(D27)):sha(f)for f in coaches+[ACT/'lantern28.dll',ACT/'lantern28.cpp',D27/'rotations28.py']},code=sha(__file__)))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k,x in dict(guard=3610,n=20,mb=720,updates=7,epochs=624,cache=14,seed=1379107,lr=.00245).items():p.add_argument('--'+k,type=type(x),default=x)
    build(p.parse_args())


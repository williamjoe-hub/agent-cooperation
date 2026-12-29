"""Twelve short-horizon forecasts for use as an input to a smaller option policy."""
from train27 import *
SOURCES={1:['cable/net3600','cable/net2700','clove/net0'],4:['angle/net3375','mocha/net0'],5:['wok/net3150','crane/net3630','crane/net0'],6:['river/net2700','river/net3375','harp/net0'],7:['solace/net3600','solace/net2925','peach/net1650','token/net0'],9:['logan/net3600','copper/net3630','flint/net0']}
CLASSES=[6,10,4,4,4,7,7,9,9,8,6,6]
COEF=[1.35,.74,.56,.5,.36,.62,.62,.42,.42,.61,.57,.46]
def fore(m):
    return ACT/f'forecast{m}.npz'
def width(m):return 992 if m==9 else 880
def model(m):return 'tower27'if m==9 else 'orbit27'
def unpack(m):
    p=fore(m)
    assert sha(p)==read(p.with_suffix('.json'))['sha']
    with np.load(p)as z:return joined(z[k]for k in 'AaBbCc')
def install(dll,m):
    w=unpack(m)
    assert len(w)==width(m)*80+80+80*48+48+48*80+80
    dll.load27.argtypes=[U];dll.load27.restype=None;dll.load27(w.ctypes.data)
def population(m,g):
    a=names(m,'ppo');b=names(m,'rotary');d=names(m,'raw')
    e=names(m,'stress')
    if g=='teacher':return a+b+d[::2]+e
    if g=='climb':return a+a[::2]+b[::3]+d[::5]+e*2
    if g=='stumble':return b+b[:6]+a[::5]+d[::2]+e[::2]
    if g=='even':return a+b+d[::3]+e
    if g=='top':return a*2+e*3+(names(m,'rooms')[len(a):len(a)+10]if m==9 else a[:8])
    if g=='mid':return a[::2]+b*2+e
    return names(m,g)
def build(a):
    guard(a.guard)
    m=a.m;n=a.n;nx=width(m);t0=time.perf_counter()
    dest=fore(m);done=dest.with_suffix('.json')
    if done.exists():
        assert sha(dest)==read(done)['sha']
        return
    rng=np.random.default_rng(a.seed+m)
    dll=lib(model(m))
    crew=list(dict.fromkeys(population(m,'teacher')))
    starts=setup(dll,m,crew)
    K=len(crew)
    fn=dll.guide27;fn.argtypes=[I,I,I,U,U,U,U,I,U,U,U];fn.restype=I
    coaches=[ACT/(s+'.npz')for s in SOURCES[m]]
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
        idx=r.integers(len(starts),size=n)
        who=r.integers(K,size=n,dtype='i')
        temp=r.uniform(.795,1.21,size=n).astype('f')
        loc=starts[idx];v=fn(seed,n,4,loc.ctypes.data,who.ctypes.data,temp.ctypes.data,bank.ctypes.data,len(coaches),x0.ctypes.data,y0.ctypes.data,report.ctypes.data)
        assert v==n*100
        return x0,y0,float(report.mean())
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
    save(done,dict(config=vars(a),history=history,rolls=n*400*(1+a.epochs),sha=sha(dest),
        models={n:sha(file(m,n)) for n in crew},inputs={str(f.relative_to(ACT)):sha(f)for f in coaches+[ACT/(model(m)+'.dll'),ACT/'foresight27.h']},code=sha(__file__)))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('m',type=int)
    for k,x in dict(guard=4200,n=36,mb=812,updates=18,epochs=180,cache=8,seed=1379107,lr=.00245).items():p.add_argument('--'+k,type=type(x),default=x)
    build(p.parse_args())


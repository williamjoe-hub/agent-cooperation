"""Distill a tactical action prior from completed deliveries, including counter play."""
from coach26 import *
from rollinfo25 import BC,get,path,deck
def corpus(m,seed,mode):
    rng=np.random.default_rng(seed)
    dll=lib('vigil26');setup(dll,m,[])
    fn=dll.observe26;fn.argtypes=[I]+[U]*4;fn.restype=I
    names=[];blocks=[];roles=[];masks=[]
    for group in (['core','bc','evolve','cold','meals']if mode==1 else ['bc','evolve','cold','meals']if mode==2 else ['meals','evolve']):
        for name in (BC if group=='bc'else deck(group,m)):
            p=path('base',m,name)
            if not p.exists():continue
            q=get('base',m,name)
            c=q[:,:,10].sum(axis=1)
            if group=='meals' and c.max()<5 and mode!=3:continue
            order=np.arange(len(c))
            rng.shuffle(order)
            order=order[np.argsort(c[order])[::-1]]
            pick=order[:(8 if group in ('evolve','bc')else 7 if group=='core'else 5 if group=='cold'else 9)]
            for n in pick:
                d=q[n];events=(d[:,8:10]!=d[:,2:4]).any(1)
                # Bootstrap only from moving trajectories.
                ok=np.convolve(events.astype(int),np.ones(16),mode='same')>0
                ok&=(np.convolve(d[:,10].astype(int),np.ones(75),mode='same')>0)
                ok &= d[:,18]==0
                roles.append([int(n>=len(c)//2),0,0]);blocks.append(d);masks.append(ok)
            names.append((name,sha(p),sha(p.with_suffix('.npz'))))
    data=np.ascontiguousarray(blocks,'i2')
    roi=np.ascontiguousarray(roles,'i2')
    n=len(roi)*400
    x=np.empty((n,448),'f');bias=np.empty((n,6),'f')
    assert fn(len(roi),roi.ctypes.data,data.ctypes.data,x.ctypes.data,bias.ctypes.data)==n
    y=data[:,:,6].ravel().astype('i')
    sel=np.array(masks).ravel()&(bias[np.arange(n),y]>-40.)
    print(m,'steps',n,'usable',int(sel.sum()),'prior',round(np.mean(bias[sel].argmax(1)==y[sel]),3),flush=True)
    assert np.isfinite(x).all() and np.abs(x).max()<100
    return x[sel],bias[sel],y[sel],names
def teach(m,tag,mode=1,epochs=16,seed=753718):
    guard(4300)
    out=ACT/tag
    out.mkdir(exist_ok=True)
    rng=np.random.default_rng(seed)
    x,h,y,sig=corpus(m,seed,mode)
    arch=[448,80,48,6]
    p=randomnet(rng,arch)
    mu=[np.zeros_like(u)for u in p];var=[np.zeros_like(u)for u in p];tick=0
    stats=[]
    for epoch in range(epochs):
        order=rng.permutation(len(x));rate=.0038*(1-.87*epoch/epochs)
        acc=0
        for j in range(0,len(x),1152):
            ix=order[j:j+1152]
            f=x[ix];label=y[ix]
            a,b,z,v=forward(f,h[ix],p)
            acc+=(z.argmax(axis=1)==label).sum()
            dz=np.zeros((len(ix),7),'f')
            z[np.arange(len(ix)),label]-=1.
            dz[:,:6]=z/len(ix)
            db=(dz@p[4].T)*(1.-b*b);da=(db@p[2].T)*(1.-a*a)
            grad=[f.T@da,da.sum(0),a.T@db,db.sum(0),b.T@dz,dz.sum(0)]
            tick+=1
            for w,u,t,g in zip(p,mu,var,grad):
                u*=.9;u+=.1*g;t*=.999;t+=.001*g*g
                w-=rate*(1.-.999**tick)**.5/(1.-.9**tick)*u/(np.sqrt(t)+1.e-6)
        stats.append(round(acc/len(x),5))
    p[4][:,-1]*=.1
    dest=out/'net0.npz'
    np.savez_compressed(dest,**dict(zip('AaBbCc',p)))
    print(tag,'last acc',stats[-1],flush=True)
    save(out/'guide.json',dict(geometry=m,seed=seed,source=sha(__file__),actors=sig,mode=mode,epochs=epochs,curve=stats,model=sha(dest)))
if __name__=='__main__':
    for v in sys.argv[1:]:
        m=int(v);teach(m,'tutor'+str(m),2,19,6723002+3457*m)

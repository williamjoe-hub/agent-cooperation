"""Regress relative final deliveries from matched interventions on an option choice.
The separate partner identities and random tapes exist only in the training simulator.
"""
from train27 import *
from predictor27 import install,population,width
import ctypes as c
ACTIVE={1:('plaid',2400),4:('wall',2700),6:('oriel',1800),7:('carrot',1200),9:('scout',2700)}
def library(m):return 'clockroom28'if m==9 else 'clock28'
def fit(m,a):
    guard(a.guard)
    method=library(m)
    rng=np.random.default_rng(a.seed+2511*m)
    nameset=population(m,'top')+population(m,'even')[::2]
    teacher,at=ACTIVE[m]
    path=ACT/teacher/f'net{at}.npz'
    dest=ACT/f'{a.name}{m}';dest.mkdir(exist_ok=True)
    N=len(nameset);w=width(m)+72
    source=[path,ACT/f'forecast{m}.npz',Path(__file__),ACT/'overtime28.hpp',ACT/'review28.hpp',ACT/(method+'.dll')]
    desc=dict(m=m,params=vars(a),inputs={p.name:sha(p)for p in source},train={n:sha(file(m,n))for n in nameset})
    if (dest/'done.json').exists():
        assert read(dest/'done.json')['config']==desc
        return
    dll=lib(method);init=setup(dll,m,nameset);install(dll,m)
    fn=dll.finish28;fn.argtypes=[I]*4+[U]*8;fn.restype=I
    with np.load(path)as z:net=joined(z[x]for x in 'AaBbCc')
    n=a.n;cap=n*a.count;size=a.cache*cap
    frames=np.zeros((cap,w),'f');y=np.zeros((cap,18),'f');ids=np.zeros((cap,2),'i');orders=np.zeros(n,'i')
    def draw(r):
        pos=np.ascontiguousarray(init[r.integers(len(init),size=n)],'i')
        partners=r.integers(N,size=n,dtype='i');tau=r.uniform(.82,1.18,size=n).astype('f')
        used=fn(int(r.integers(1,1<<30)),n,a.start,a.count,*(v.ctypes.data for v in (pos,partners,tau,net,frames,y,ids,orders)))
        assert 0<used<=cap
        q=y[:used];f=frames[:used]
        truth=q-q[np.arange(used),ids[:used,0]][:,None]
        return f,truth,ids[:used,0]
    xt=np.empty((size,w),'f');yt=np.empty((size,18),'f');bt=np.empty(size,'i')
    net2=randomnet(rng,(w,96,48,18));net2[4]*=.42
    mu=[np.zeros_like(u)for u in net2];sq=[v.copy()for v in mu]
    step=0;stage=0;log=[];digest={};start=time.perf_counter()
    def update(x,target,base,lr):
        nonlocal step
        A,b,C,d,E,f=net2
        a0=np.tanh(x@A+b);a1=np.tanh(a0@C+d)
        logits=a1@E+f
        ix=np.arange(len(x)),base
        gap=logits[:,:18]-logits[ix][:,None]
        valid=target>=-8
        diff=gap-np.where(valid,target,-.16)
        if lr is None:
            pick=np.where(valid,gap,-20).argmax(1)
            delta=target[np.arange(len(x)),pick]
            return np.round([np.mean(diff[valid]**2),np.mean(delta),np.mean(target.max(1)),np.mean(pick!=base),np.mean(delta<0)],5).tolist()
        delta=np.clip(diff,-1.3,1.3)*np.where(valid,1.,.035)
        delta[ix]-=delta.sum(1)
        dl=np.zeros_like(logits);dl[:,:18]=delta/len(x)
        h1=(dl@E.T)*(1-a1*a1);h0=(h1@C.T)*(1-a0*a0)
        grad=x.T@h0,h0.sum(0),a0.T@h1,h1.sum(0),a1.T@dl,dl.sum(0)
        step+=1;rate=lr*sqrt(1-.999**step)/(1-.9**step)
        for j,g in enumerate(grad):
            mu[j]*=.9;mu[j]+=.1*g
            sq[j]*=.999;sq[j]+=.001*g*g
            net2[j]-=rate*mu[j]/(np.sqrt(sq[j])+1.e-6)
    dev=np.random.default_rng(a.seed+812+m)
    saved=[[v.copy()for v in draw(dev)]for _ in range(5)]
    va,vy,vb=map(np.concatenate,zip(*saved))
    print(m,'start',update(va,vy,vb,None),flush=True)
    total=0
    for t in range(1,a.epochs+1):
        if t%23==0 and available()<a.guard-820:guard(a.guard-450)
        x,yb,b=draw(rng)
        ix=(total+np.arange(len(x)))%size;total+=len(x)
        xt[ix]=x;yt[ix]=yb;bt[ix]=b
        if t>=6:
            for _ in range(a.updates):
                jj=rng.integers(min(size,total),size=a.mb)
                update(xt[jj],yt[jj],bt[jj],a.lr*(1-.83*t/a.epochs))
        if t%a.save==0 or t==a.epochs:
            score=update(va,vy,vb,None);log.append((t,score))
            path=dest/f'net{t}.npz'
            np.savez_compressed(path,**dict(zip('AaBbCc',net2)))
            digest[str(t)]=sha(path)
            d=dict(config=desc,log=log,checkpoints=digest,examples=total,elapsed=round(time.perf_counter()-start,2))
            save(dest/'current.json',d)
            print(m,t,total,np.round(score,4),d['elapsed'],flush=True)
    save(dest/'done.json',d)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('maps',nargs='+',type=int)
    for k,d in dict(n=18,start=315,count=13,cache=46,save=80,epochs=400,mb=432,updates=3,lr=.0023,guard=3450,seed=2617299,name='finale').items():
        p.add_argument('--'+k,type=type(d),default=d)
    a=p.parse_args()
    for m in a.maps:fit(m,a)

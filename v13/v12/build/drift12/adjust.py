"""Short shared-policy training on each public kitchen, independent of test submissions.

Clipped actor-only updates, with discounted returns centered across same-time
parallel self-play episodes. This diagnostic is not a teacher reconstruction.
"""
from probe import D,R,save,sha,enter,maps,ProcessPoolExecutor,np,time
import sys,json
N=20
UPDATES=14
H=400
PARAMS=('actor_0.kernel','actor_0.bias','actor_1.kernel','actor_1.bias','policy.kernel','policy.bias')
def softmax(v):
    a=np.exp(v-v.max(axis=1,keepdims=True))
    return a/a.sum(1,keepdims=True)
def network(x,p):
    a=np.tanh(x@p[0]+p[1])
    b=np.tanh(a@p[2]+p[3])
    return a,b,softmax(b@p[4]+p[5])
def fit(m,seed_offset=0):
    enter(9)
    from policy_lib import feature_tensor
    from dynamics import initial,encode,decode,step
    from core import kitchen
    spec=maps()[m]
    path=D/f'map{m}.npz'
    assert json.loads((D/f'map{m}.json').read_bytes())['archive']==sha(path)
    with np.load(path,allow_pickle=False)as d:
        p=[d[k] for k in PARAMS]
    full=p[0].copy()
    ix=np.flatnonzero(np.any(full!=0,axis=1))
    scale=np.where(ix%26==18,1/20,np.where(ix%26==16,1/3,1.)).astype('f')
    p[0]=full[ix]/scale[:,None]
    adam1=[np.zeros_like(w)for w in p];adam2=[np.zeros_like(w)for w in p]
    t0=time.perf_counter();update=0;history=[]
    seed=8939944+311*m+seed_offset
    rng=np.random.default_rng(seed)
    k=kitchen(initial(spec,0))
    X=np.empty((H,2*N,len(ix)),dtype='f')
    r=np.empty((H,N),dtype='f')
    a=np.empty((H,2*N),dtype='i')
    q=np.empty((H,2*N),dtype='f')
    F=0.988
    def phi(z):
        return sum(.58+.006*(20-t) if t<=20 else .16*(23-t) for t in z[4])+sum({1:0,3:.03,5:.04,9:.85}[v]for v in z[2:4])
    def batch(X,z,t):
        for i,u in enumerate(z):
            o=decode(k,u,t)
            X[2*i]=feature_tensor(o,0).reshape(-1)[ix]
            X[2*i+1]=feature_tensor(o,1).reshape(-1)[ix]
        X*=scale
    for epoch in range(UPDATES):
        obs=[initial(spec,seed+N*epoch+l)for l in range(N)]
        for o in obs[1::2]:o['players'].reverse()
        z=[encode(k,o) for o in obs];sums=[0]*N
        for t in range(H):
            batch(X[t],z,t)
            u,v,probs=network(X[t],p)
            moves=(probs.cumsum(1)<rng.random((2*N,1))).sum(1).clip(0,5)
            a[t]=moves
            q[t]=probs[np.arange(2*N),moves]
            for i in range(N):
                old=z[i]
                z[i],delivery=step(k,z[i],int(moves[2*i]),int(moves[2*i+1]))
                sums[i]+=delivery
                r[t,i]=delivery+.65*(F*phi(z[i])-phi(old))
        returns=np.zeros_like(r)
        running=np.zeros(N,dtype='f')
        for t in range(H-1,-1,-1):
            running=F*running+r[t]
            returns[t]=running
        advantage=returns-returns.mean(1,keepdims=True)
        advantage/=advantage.std()+1e-6
        adv=advantage.reshape(-1).repeat(2)
        features=X.reshape(-1,len(ix))
        actions=a.reshape(-1);oldprobs=q.reshape(-1)
        for _ in range(3):
            shuffle=rng.permutation(len(actions))
            for j in range(0,len(actions),512):
                ids=shuffle[j:j+512]
                x=features[ids];y=actions[ids]
                u,v,probs=network(x,p)
                chosen=np.arange(len(y)),y
                ratio=probs[chosen]/np.maximum(oldprobs[ids],1.e-12)
                g=adv[ids]
                g=np.where((g>0)&(ratio>1.16)|(g<0)&(ratio<.84),0.,g)*ratio
                aentropy=np.log(np.maximum(probs,1.e-12))
                entropy=.012*probs*(aentropy-(probs*aentropy).sum(1,keepdims=True))
                probs[chosen]-=1
                dy=(probs*g[:,None]+entropy)/len(y)
                dv=(dy@p[4].T)*(1-v*v)
                du=(dv@p[2].T)*(1-u*u)
                grads=(x.T@du,du.sum(0),u.T@dv,dv.sum(0),v.T@dy,dy.sum(0))
                update+=1;rate=.0008*np.sqrt(1-.999**update)/(1-.9**update)
                for w,g,c,d in zip(p,grads,adam1,adam2):
                    c*=.9;c+=.1*g;d*=.999;d+=.001*g*g
                    w-=rate*c/(np.sqrt(d)+1.e-8)
        history.append(sums)
    full[ix]=p[0]*scale[:,None]
    p[0]=full
    dest=D/f'rl{m}.npz'
    np.savez_compressed(dest,**dict(zip(PARAMS,p)))
    out=dict(idx=m,n=N,horizon=H,updates=UPDATES,seed=seed,returns=history,init=sha(path),archive=sha(dest),seconds=time.perf_counter()-t0)
    save(D/f'rl{m}.json',out)
    print(m,np.mean(history[0]),np.mean(history[-1]),round(out['seconds'],2),flush=True)
if __name__=='__main__':
    ids=list(map(int,sys.argv[1:]))or[3,7,9,1,4,5,6]
    with ProcessPoolExecutor(4)as pool:list(pool.map(fit,ids))



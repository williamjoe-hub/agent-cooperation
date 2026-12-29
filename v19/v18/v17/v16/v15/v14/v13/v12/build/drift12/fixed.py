"""Map-specific actors using the reference 26-channel interface, trained from scratch.

Data source is a local workstation heuristic, independent of all submission and
test-partner checkpoints. No course teacher files are present or requested.
"""
from probe import D,R,save,sha,enter,maps,ProcessPoolExecutor,np,time
import sys,json
N=38
EPOCHS=27
W=80

def teacher(k,z,j,style):
    s,q,x,y,ts,it=z[j],z[1-j],z[j+2],z[3-j],z[4],z[5]
    stock=dict(it)
    def nearest(sites,bonus=None):
        return min((c for c in sites if s in k.dist[c]),
                   key=lambda c:k.dist[c][s]+(bonus(c)if bonus else 0),default=None)
    free=[p for p,t in zip(k.pots,ts)if t>20]
    cooking=[p for p,t in zip(k.pots,ts)if t<=20]
    open_shelves=[c for c in k.counters if c not in stock]
    if x==9:goal=nearest(k.goals)
    elif x==3:
        if free:goal=nearest(free,lambda c:(1 if style==0 else 5)*(ts[k.pots.index(c)]-21))
        elif y==5 and cooking:
            goal=min(cooking,key=lambda c:ts[k.pots.index(c)])
            if k.dist[goal][s]<=2:return 4
        else:goal=nearest(open_shelves)
    elif x==5:
        if cooking:
            goal=nearest(cooking,lambda c:ts[k.pots.index(c)]*.7)
            if k.dist[goal][s]==1 and ts[k.pots.index(goal)]>0:return 4
        else:goal=nearest(open_shelves)
    else:
        goal=nearest([c for c,h in it if h==9])
        if goal is None:
            plates=k.plates+tuple(c for c,h in it if h==5)
            plate=nearest(plates)
            onion=nearest(k.onions+tuple(c for c,h in it if h==3))
            due=(cooking and (y!=5 or len(cooking)>1) and
                (not free or min(ts)<= (2 if style==1 else (20 if style==0 else 9))))
            if due:
                goal=plate
            elif free or y==5:goal=onion
            else:goal=plate
    if goal==None:return 4
    a=k.first[goal][s]
    if a<4 and k.moves[s][a]//4==q//4:
        det=k.detour(s,q//4,goal)
        if det>=0:return det
        if y in (5,9)or x==1:
            return next((u for u,b in enumerate(k.moves[s][:4]) if b//4 not in(s//4,q//4)),4)
        return 4
    return a

def train(m,seed_offset=0):
    enter(9)
    from dynamics import initial,encode,step,decode
    from policy_lib import feature_tensor
    from core import kitchen
    t0=time.perf_counter()
    spec=maps()[m]
    seed=572634+m*787+seed_offset
    rng=np.random.default_rng(seed)
    o=initial(spec,seed);k=kitchen(o)
    assert not k.bridge
    X=np.empty((800*N,feature_tensor(o,0).size),dtype='u1')
    Y=np.empty(800*N,dtype='i8')
    count=0;demos=[]
    for n in range(N):
        obs=initial(spec,seed+193*n)
        if n%2:obs['players'].reverse()
        z=encode(k,obs);reward=0
        for t in range(400):
            acts=[]
            for i in (0,1):
                action=teacher(k,z,i,(n+i)%3)
                X[count]=feature_tensor(obs,i).reshape(-1)
                Y[count]=action
                count+=1
                if rng.random()<[.06,.12,.19,.23][n%4]:action=int(rng.integers(6))
                acts.append(action)
            z,r=step(k,z,*acts);reward+=r
            obs=decode(k,z,t+1)
        demos.append(reward)
    # Drop channels which are constant on the demonstration support. Fold
    # normalization and zero rows back into a full-size first kernel on export.
    cols=np.flatnonzero(X.max(0)!=X.min(0))
    scale=np.where(cols%26==18,1/20,np.where(cols%26==16,1/3,1.)).astype('f')
    data=X[:,cols].astype('f')*scale
    del X
    layers=[len(cols),W,W,6]
    p=[]
    for a,b in zip(layers,layers[1:]):
        p.extend((rng.normal(0,np.sqrt(2/(a+b)),(a,b)).astype('f'),np.zeros(b,'f')))
    m1=[np.zeros_like(x) for x in p];m2=[np.zeros_like(x)for x in p]
    iters=0;hist=[]
    for epoch in range(EPOCHS):
        ix=rng.permutation(count);hit=0;loss=0
        for start in range(0,count,256):
            sub=ix[start:start+256]
            x=data[sub];y=Y[sub]
            h=np.tanh(x@p[0]+p[1])
            g=np.tanh(h@p[2]+p[3])
            logits=g@p[4]+p[5]
            probs=np.exp(logits-logits.max(1,keepdims=True))
            probs/=probs.sum(1,keepdims=True)
            hit+=int((probs.argmax(1)==y).sum())
            pick=np.arange(len(y)),y
            loss-=float(np.log(np.maximum(probs[pick],1.e-10)).sum())
            probs[pick]-=1
            probs/=len(y)
            dg=(probs@p[4].T)*(1-g*g)
            dh=(dg@p[2].T)*(1-h*h)
            grad=(x.T@dh,dh.sum(0),h.T@dg,dg.sum(0),g.T@probs,probs.sum(0))
            iters+=1
            step_size=.003*(1-.65*epoch/EPOCHS)*np.sqrt(1-.999**iters)/(1-.9**iters)
            for u,b,c,d in zip(p,m1,m2,grad):
                b*=.9;b+=.1*d
                c*=.999;c+=.001*d*d
                u-=step_size*b/(np.sqrt(c)+1.e-8)
        hist.append([epoch+1,hit/count,loss/count])
    dim=feature_tensor(o,0).size
    full=np.zeros((dim,W),dtype='f')
    full[cols]=p[0]*scale[:,None]
    p[0]=full
    dest=D/f'map{m}.npz'
    np.savez_compressed(dest,**dict(zip(('actor_0.kernel','actor_0.bias','actor_1.kernel','actor_1.bias','policy.kernel','policy.bias'),p)))
    record=dict(map=spec['id'],idx=m,seed=seed,n=N,epochs=EPOCHS,dim=dim,nonconstant=len(cols),width=W,demonstration_orders=demos,history=hist,seconds=time.perf_counter()-t0,archive=sha(dest))
    save(D/f'map{m}.json',record)
    print(m,record['seconds'],record['history'][-1],np.mean(demos),flush=True)
    return m

class Fixed:
    def __init__(self,name,m,seeds,role):
        prefix='rl' if name=='adjusted' else 'map'
        f=D/f'{prefix}{m}.npz'
        assert json.loads((D/f'{prefix}{m}.json').read_bytes())['archive']==sha(f)
        with np.load(f,allow_pickle=False)as d:
            self.p=tuple(d[k]for k in ('actor_0.kernel','actor_0.bias','actor_1.kernel','actor_1.bias','policy.kernel','policy.bias'))
        self.role=role
        self.rng=[np.random.default_rng(s)for s in seeds]
        self.temp={'adjusted':1.,'fixed':1.,'decisive':.45,'broad':1.35}[name]
    def act_batch(self,obs):
        from policy_lib import feature_tensor
        p=self.p
        out=[]
        for o,rng in zip(obs,self.rng):
            x=feature_tensor(o,self.role).reshape(-1).astype(np.float32)
            x=np.tanh(x@p[0]+p[1])
            x=np.tanh(x@p[2]+p[3])
            y=(x@p[4]+p[5])/self.temp
            prob=np.exp(y-y.max()).astype(float)
            out.append(int(rng.choice(6,p=prob/prob.sum())))
        return out
if __name__=='__main__':
    ids=list(map(int,sys.argv[1:]))or[3,7,9,1,4,5,6]
    with ProcessPoolExecutor(4)as pool:list(pool.map(train,ids))




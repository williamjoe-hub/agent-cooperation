"""Independent map-specific BC warm start followed by shared actor-critic PPO."""
from bench import *
from policy_lib import feature_tensor
ROOT=D/'actors'
ROOT.mkdir(exist_ok=True)
class Pro:
    def __init__(self,name,j,seeds,i):
        self.i=i
        self.rng=[np.random.default_rng(s)for s in seeds]
        path=ROOT/f'{name}{j}.npz'
        with np.load(path,allow_pickle=False)as f:
            self.params=tuple(f[k]for k in 'AaBbCc')
            self.idx=f['idx'];self.scale=f['scale']
    def act_batch(self,obs):
        x=np.stack([feature_tensor(o,self.i).ravel()for o in obs]).astype('f')
        x=x[:,self.idx]*self.scale
        A,a,B,b,C,c=self.params
        logits=(np.tanh(np.tanh(x@A+a)@B+b)@C+c)[:,:6]
        p=np.exp(logits-logits.max(1,keepdims=True)).astype(float)
        p/=p.sum(1,keepdims=True)
        return [int(g.choice(6,p=r))for g,r in zip(self.rng,p)]

def fit(j,v,n=16,steps=48):
    sys.path.insert(0,str(R/'lab4-v25'/'build'))
    import relaymates as ll
    import gym24,ppo24 as rl
    from cross import predict
    path=ROOT/f'pro{j}.npz'
    file=path.with_suffix('.json')
    if path.exists()and file.exists():
        assert sha(path)==json.loads(file.read_bytes())['sha']
        return
    t=time.perf_counter()
    guard.pause()
    assert 803<=j<899 and j%4==3
    seed0=28610017+573*(j-803)+11113*v
    spec=map_for(j)
    cfg=dict(map=j,replicate=v,seed=seed0,n=n,steps=steps,width=64,epochs=3,gamma=(.988,.987,.993)[v%3],
             shape=(.016,.02,.029)[v%3],individual=(.52,.69,.32)[v%3],entropy=(.012,.009,.021)[v%3],
             fill=(.09,.137,.113)[v%3],serve=(.13,.19,.106)[v%3],lr=.00175,mb=832,pretrain=16)
    cfg['lambda']=(.956,.94,.971)[v%3]
    f=gym24.features
    gym24.features=lambda grid:[y for y in f(grid)if y%26!=11]
    g=rl.gym(spec,n);gym24.features=f
    model=ll.Member(g,cfg);rng=np.random.default_rng(seed0+65536)
    raw=g.reset(seed0+113041)
    actors=[core.Controller(int(rng.integers(6)),True,v%3!=2 or m%3!=1,seed0+41975+m)for m in range(n)]
    x=np.zeros((400,2*n,g.f),'u1');y=np.zeros((400,2*n),'u1')
    freq=(.79,.39,.93)[v%3]
    use=rng.random(n)<freq
    style=rng.integers(3,size=(n,2))
    error=rng.uniform(.006,.12,size=n)
    scores=np.zeros(n,int)
    for tick in range(400):
        x[tick]=g.observe()
        actions=[]
        for m,z in enumerate(raw):
            one=actors[m].pair(decode(g.k,z,tick))
            two=[predict(g.k,z,i,int(style[m,i]))for i in (0,1)]
            want=one if use[m] else two
            y[tick,2*m:2*m+2]=want
            pair=[int(rng.integers(6)) if rng.random()<error[m] else int((two if use[m]else one)[i])if rng.random()<.055 else int(want[i])for i in (0,1)]
            actions+=pair
            raw[m],r=step(g.k,z,*pair);scores[m]+=r
        g.move(actions)
        if tick%100==99:assert raw==g.state()
    accuracy=ll.imitate(model,x.reshape(-1,g.f),y.ravel(),cfg['pretrain'])
    del x,y
    out=ROOT/f'im{j}.npz'
    model.output(out)
    history=[]
    for t0 in range(steps):
        if t0%12==0:guard.pause();guard.check()
        model.batch(t0)
        r=model.update(t0)
        history.append(r)
    model.output(path)
    elapsed=round(time.perf_counter()-t,3)
    data=dict(spec=spec,config=cfg,sha=sha(path),init=sha(out),history=history,accuracy=accuracy,demo=scores.tolist(),elapsed=elapsed)
    file.write_text(json.dumps(data,default=int),encoding='utf8')
    print('pro',j,'demo',round(scores.mean(),2),'BC',round(accuracy[-1],3),'PPO',round(float(np.mean([r['mean']for r in history[-8:]])),2),elapsed,guard.mem(),flush=True)
if __name__=='__main__':
    for j in ranges(sys.argv[1]):
        fit(j,(j+j//4)%3,16,int(sys.argv[2])if len(sys.argv)>2 else 48)
        purge()






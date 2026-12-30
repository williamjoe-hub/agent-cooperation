import dialmix30 as dial
"""Public-layout counterfactual training of conditional motion and event selection."""
from straittrain30 import *
from oartrain30 import allowed
from dialtrain30 import parameters,learn_batch,pref
from dialgpu30 import Trainer,model_split
import mingle30 as mix
def train(cfg):
    budget(cfg.guard)
    start=time.perf_counter();rng=np.random.default_rng(cfg.seed)
    assert cfg.bc==0 and cfg.load and cfg.n%cfg.copies==0 and 400%cfg.span==0
    # Select underrepresented partners by their own progress since the last visit,
    # keeping most draws i.i.d. to avoid learning a single hard role split.
    names,slots=generate_sets(cfg)
    assert all(allowed(cfg.m,name) for name in names)
    if cfg.profile=='corridor':
        # PPO specialists and their older, noisier versions are primary here.
        from oartrain30 import pool
        from greedyfit30 import roster
        hard=roster(cfg.m,'pure');middle=roster(cfg.m,'mid')
        others=list(dict.fromkeys([t for t in pool(cfg.m,'strong') if allowed(cfg.m,t)]))
        extra=list(dict.fromkeys(others+names))
        rng.shuffle(extra)
        for u in hard+middle: assert u in names or allowed(cfg.m,u)
        group=hard*5+middle*3+[names[i] for i in slots[::5]]+extra[:46]+mix.students()
        # This is only a training pool; every external policy must pass the exclusion checks.
        assert all(allowed(cfg.m,u)for u in group if not u.startswith(('stu','tut')))
    elif cfg.profile=='general':
        # A stratum from each task family at both of the episode seats.
        group=[names[i] for i in slots[::3]]+mix.students()*4+mix.students()[18:]*3
    elif cfg.profile=='menu':
        group=mix.students()+mix.students()[18:]*4
    elif cfg.profile=='broad':
        group=[names[i] for i in slots]+mix.students()*2+mix.students()[18:]*2
    else:raise ValueError(cfg.profile)
    names=list(dict.fromkeys(group))
    assert len(names)<=128
    slots=np.array([names.index(q) for q in group],'i')
    weight=np.bincount(slots,minlength=len(names)).astype('f')
    base=weight/weight.sum()
    moments=np.zeros((len(names),5),'f')
    m=cfg.m
    target=HOME/'nets'/cfg.name
    target.mkdir(exist_ok=True,parents=True)
    assert not (target/'current.json').exists()
    k,board,g=layout(public()[m])
    initial=parameters(cfg)
    net=Trainer(cfg.n,cfg.mb,initial,not cfg.fp32)
    net.geo.set(mix.local(k,g))
    net.peers.set(np.stack([mix.vector(key,board,m)for key in names]))
    ref=memo([P/filename for filename in ('dialpub30.py','makedial30.py','dialtrain30.py','dialgpu30.py','dialmix30.py','lightgrad30.cu','dialroll30.cu','odyssey30.h','almanac30.npz','lighthouse30.h','almanac30.h','dialpred30.cu','wake30.h','rally30.py','greedyfit30.py','oartrain30.py','mingle30.py','mingle30.h','scholar30.py','straittrain30.py','strait30.h','strait30.cu','straitgrad30.cu','straitgpu30.py','junction30.h','junctionscene30.h','piertrain30.py','pierboard30.py','pierhost30.dll','pierhost30.cpp','pierroute30.py','cuda30.py')])
    first=dict(m=m,config=vars(cfg),code=ref,peers={key:sha(mix.source(m,key))for key in names},slots=slots.tolist(),map=public()[m]['map_hash'])
    init=np.array([tr.encode(k,tr.initial(public()[m],cfg.seed+j))[:2]for j in range(760)],'i')
    test=config(cfg.n,init,names,np.random.default_rng(12433+m*17),1,1.,1.)
    test[:,3]=np.arange(cfg.n)%len(names)
    categories=np.array([0 if q.startswith('tut') else 1 if q.startswith('stu')else 2 for q in names])[test[:,3]]
    if cfg.load:first['initial']=sha(HOME/'nets'/cfg.load/'net{}.npz'.format(cfg.at))
    checkpoints={};log=[];scores=[]
    print(cfg.name,m,len(names),'VRAM free',gpu.memory(),'N',cfg.n,flush=True)
    def evaluate(step):
        data=net.rollout(test,512915,greedy=True,eta=1.)
        orders=data[:,:,4].sum(0);avg=float(orders.mean())
        after=round(time.perf_counter()-start,2)
        stat=dict(step=step,mean=avg,zero=int((orders==0).sum()),jams=float(data[:,:,7].sum(0).mean()),feed=float(data[:,:,5].sum(0).mean()),orders=orders.astype(int).tolist(),seconds=after)
        stat['split']={str(j):[round(float(orders[categories==j].mean()),4),int(np.sum(orders[categories==j]==0))]for j in np.unique(categories)}
        scores.append(stat)
        print(cfg.name,step,'train',round(float(np.mean([r[2]for r in log[-50:]])),3)if log else 0,
            'check',round(avg,4),'zero',stat['zero'],'split',stat['split'],'jam',round(stat['jams'],2),'time',after,flush=True)
        if step>=0:
            f=target/f'net{step}.npz'
            w=net.params()
            assert np.isfinite(w).all()
            np.savez_compressed(f,**model_split(w))
            checkpoints[str(step)]=sha(f)
            progress=dict(**first,history=log,validation=scores,checkpoints=checkpoints,seconds=after,
                env_steps=cfg.n*400*step,demonstration_steps=cfg.n*400*cfg.bc)
            save(target/'current.json',progress)
            if step==cfg.steps:save(target/'done.json',progress)
    evaluate(0)
    box=dial.Basket(cfg,target)
    for j in range(1,cfg.steps+1):
        if j%24==0:budget(cfg.reserve)
        gate=box.measure(j)
        paired=not gate and rng.random()<cfg.freq
        copies=cfg.copies if paired else (cfg.twins if rng.random()<cfg.shared else 1)
        if not paired:copies=6
        span=int(rng.choice(cfg.lengths)) if paired else 0
        sample=config(cfg.n,init,names,rng,copies,cfg.low,cfg.high)
        prob=base
        if j>120 and cfg.regret>0:
            gain=np.maximum(0.,moments[:,1]-moments[:,0])+.45*np.sqrt(np.maximum(.03,moments[:,2]))+.15
            gain+=np.minimum(.23,moments[:,3]*.005)
            reweight=gain*base
            prob=(1.-cfg.regret)*base+cfg.regret*(reweight/reweight.sum())
        sample[:,3]=np.repeat(rng.choice(len(names),cfg.n//copies,p=prob),copies)
        if paired and j%5==0:
            sample[:,4]=np.repeat(np.ones(cfg.n//copies,'f').view('i'),copies)
        rate=cfg.lr*(1.-cfg.decay*(j/cfg.steps))
        eta=cfg.eta
        pos=box.pair(sample,paired,copies,rng,gate)
        out=net.rollout(sample,int(rng.integers(1,1<<30)),greedy=2 if paired else int(gate),eta=eta,shape=cfg.shape,span=span,copies=copies,joint=pos)
        if gate:
            box.observe(j,pos,net,out,sample,m)
            continue
        if not paired:box.credit(j,out,pos)
        if paired:n,metrics=pref.learn_rank(net,out,cfg,rng,span,copies,rate)
        else:n,metrics=learn_batch(net,out,False,cfg,rng,span,copies,eta,rate,j%25==1)
        if not np.isfinite(out).all():raise RuntimeError('nonfinite')
        if not paired:
            y=out[:,:,4].sum(0)
            tallies=np.bincount(sample[:,3],minlength=len(names))
            mean=np.bincount(sample[:,3],weights=y,minlength=len(names))/np.maximum(1,tallies)
            bump=np.bincount(sample[:,3],weights=out[:,:,7].sum(0),minlength=len(names))/np.maximum(1,tallies)
            live=tallies>0
            moments[:,1]=np.maximum(moments[:,1]-.0009,np.where(live,mean,0.))
            moments[live,0]=.83*moments[live,0]+.17*mean[live]
            moments[live,2]=.88*moments[live,2]+.12*(mean[live]-moments[live,0])**2
            moments[live,3]=.84*moments[live,3]+.16*bump[live]
        avg=float(out[:,:,4].sum(0).mean())
        log.append([j,n,avg,metrics,float(out[:,:,7].sum(0).mean()),int(paired)])
        if j%cfg.save==0 or j==cfg.steps:box.flush()
        if j%cfg.save==0 or j==cfg.steps:evaluate(j)
    box.flush()
    net.close()
if __name__=='__main__':
    arg=parser()
    pref.extend(arg)
    dial.extend(arg)
    arg.add_argument('--twins',type=int,default=3)
    arg.add_argument('--shared',type=float,default=.56)
    arg.add_argument('--profile',default='general')
    arg.add_argument('--regret',type=float,default=.32)
    arg.set_defaults(steps=8400,bc=0,n=144,save=350,lr=.000212,eta=1.06,shape=.83,branch=3,span=50,
                     copies=6,ent=.012,pool='main',gamma=.996,lam=.965,guard=3360,reserve=2090,aux=.065,forkweight=1.32)
    train(arg.parse_args())

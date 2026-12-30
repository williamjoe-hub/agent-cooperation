"""Expanded procedural board curriculum using calibrated counterfactual endpoint estimates."""
from junctiontrain30 import *
import rally30 as pref
from choirgpu30 import Trainer,model_init,model_split,model_read
def parameters(cfg):
    root=HOME/'nets'/cfg.load
    path=root/f'net{cfg.at}.npz'
    assert sha(path)==read(root/'current.json')['checkpoints'][str(cfg.at)]
    with np.load(path)as w:
        if len(w['A'])==1792:return model_read(path)
        if w['C'].shape[1]==256:
            assert len(w['A'])==1408
            p=model_split(model_init(cfg.seed))
            for k in 'AaBbCc':
                p[k][:]=0
                p[k][tuple(slice(j)for j in w[k].shape)]=w[k]
            return tr.joined(p.values())
        assert len(w['A']) in (896,1088,1408)
        p=model_split(model_init(cfg.seed))
        # Retain the old computation path at initialization. Additional
        # neurons can immediately respond to spatial and memory features.
        for k in 'AaBbCc':
            if k=='A':p[k][:,:128]=0.
            elif k=='B':p[k][:,:64]=0.
            elif k=='C':p[k][:,:w[k].shape[1]]=0.;p[k][:,192:]=0.
            p[k][tuple(slice(j)for j in w[k].shape)]=w[k]
    return tr.joined(p.values())
from transitboard30 import Registry as Charts
def targets(out,teacher,span,copies,lam,discount,rng,weight):
    t,n,_=out.shape
    y=np.zeros((t,n,8),'f')
    y[:,:,:3]=out[:,:,:3];y[:,:,6]=out[:,:,9];y[:,:,7]=float(teacher)
    # An imitation replay supplies the return target without the untrained bootstrap.
    val=np.zeros((t,n),'f')if teacher else out[:,:,2]*4.
    running=np.zeros(n,'f');task=np.full(n,7,'f');delay=np.full(n,100,'i')
    short=np.zeros(n,'f')
    first=np.ones((t,n),bool)
    first[1:]=(out[:-1,:,8]>=0)|(out[:-1,:,0]!=out[1:,:,0])
    for k in range(t-1,-1,-1):
        if span and k<t-1 and (k+1)%span==0:
            # Forecast unfinished orders on all branches. Anchor mean level
            # to an on-policy return to limit value drift in long kitchens.
            forecast=out[k,:,11]*4.
            control=running[::copies].copy()-forecast[::copies]
            running=forecast+.57*np.repeat(np.clip(control,-.75,.75),copies)
            short=forecast.copy()
            task[:]=7;delay[:]=100
        running=out[k,:,3]+discount*running
        short=out[k,:,3]+discount*short
        ev=out[k,:,8]
        task=np.where(ev>=0,ev,task)
        delay=np.where(ev>=0,0,delay+1)
        y[k,:,5]=np.where(delay<=28,task,7)
        y[k,:,4]=running*.25
        adv=running-val[k]
        if span and k%span==0 and copies>1:
            gains=short.reshape(-1,copies)
            delta=((gains-gains.mean(1,keepdims=True))*copies/(copies-1)).ravel()
            # A group with one unique action gives no preference signal.
            change=np.repeat(np.ptp(out[k,:,0].reshape(-1,copies),axis=1)>0,copies)
            adv=np.where(change,.24*adv+weight*np.clip(delta,-1.15,1.15),.58*adv)
        y[k,:,3]=adv
        if not teacher:running=np.where(out[k,:,0]>=0,lam*running+(1-lam)*val[k],running)
    if copies>1 and not span:
        # Control variate. Sibling trajectories share map, role, peer, and
        # exogenous noise. Subtract the peers' TD residual at this time, NOT
        # the raw score before the choice was made.
        mask=out[:,:,0]>=0
        rr=np.zeros((n,),'f'); vv=np.zeros_like(rr)
        for k in range(t-1,-1,-1):
            rr=np.where(mask[k],y[k,:,3],discount*rr)
            view=rr.reshape(-1,copies)
            control=((view.sum(1,keepdims=True)-view)/(copies-1)).ravel()
            y[k,:,3]-=np.clip(control,-1.3,1.3)*.61
    nxt=np.full(n,12,'i');second=nxt.copy();lag=np.full(n,100,'i')
    labels=np.empty((t,n),'i')
    horizon=np.minimum(t,np.arange(t)+38)
    feeds=np.r_[np.zeros((1,n),'i'),np.cumsum(out[:,:,5],0,dtype='i')]
    forecast=np.minimum(5,feeds[horizon]-feeds[:-1])
    first_id=out[:,:,15].astype('i')
    for k in range(t-1,-1,-1):
        hit=first_id[k]>=0
        lag=np.where(hit,1,lag+1)
        second=np.where(hit,nxt,second)
        nxt=np.where(hit,first_id[k],nxt)
        group=(lag>1).astype('i')+(lag>3)+(lag>5)+(lag>8)+(lag>13)+(lag>24)
        labels[k]=np.where(lag>32,12,nxt)+13*(group+7*(second+13*forecast[k]))
    y[:,:,7]=-1.-labels
    use=out[:,:,0]>=0
    if teacher:
        use&=first|(rng.random(use.shape)<.22)
        y[:,:,1]=1.
    idx=np.flatnonzero(use).astype('i')
    v=y.reshape(-1,8)[idx]
    if not teacher:
        v[:,3]=np.clip((v[:,3]-v[:,3].mean())/max(.08,float(v[:,3].std())),-4.,4.)
    return idx,v
def learn_batch(train,out,teacher,cfg,rng,span,copies,eta,lr,measure=False):
    idx,data=targets(out,teacher,span,copies,cfg.lam,cfg.gamma,rng,cfg.forkweight)
    steps=cfg.bcpasses if teacher else cfg.epochs
    reports=[]
    for stage in range(steps):
        order=rng.permutation(len(idx))
        for j in range(0,len(order),train.batch):
            segment=order[j:j+train.batch]
            if len(segment)<train.batch//3:continue
            rep=measure and j==0
            val=train.learn(idx[segment],data[segment],lr,eta,cfg.ent if not teacher else .002,cfg.aux if not teacher else .10,cfg.value,cfg.clip,cfg.norm,rep)
            if rep:reports.append(val)
    return len(idx),np.array(reports).round(4).tolist()
def main(cfg):
    assert not cfg.anchor and not cfg.bc and cfg.n%cfg.copies==0 and 400%cfg.span==0 and cfg.n%cfg.twins==0
    budget(cfg.guard)
    start=time.perf_counter();rng=np.random.default_rng(cfg.seed)
    charts=Charts(cfg);maps=charts.maps
    path=HOME/'nets'/cfg.name;path.mkdir(exist_ok=True,parents=True)
    assert not (path/'current.json').exists()
    first=dict(config=vars(cfg),code=memo([P/f for f in [
        'choirtrain30.py','transitboard30.py','transitmap30.py','transit30.h','choirgpu30.py','transitgrad30.cu','transitroll30.cu','maketransit30.py','swiftgraph30.py','fasttransit30.py','choirmake30.py','choir30.h','choirroll30.cu','choirgrad30.cu','orderedroll30.cu','cuda30.py','odysseygpu30.py','odysseyroll30.cu','odysseygrad30.cu','odyssey30.h','wake30.h','makeodyssey30.py','regattamap30.py','rally30.py','mingle30.py','mingle30.h','scholar30.py','piertrain30.py','piergpu30.py','junctionscene30.h','junction30.h','junction30.cu','junctiongrad30.cu','junctiongpu30.py','junctiontrain30.py','pierboard30.py','pierroute30.py',
        'straittrain30.py','straitgpu30.py','strait30.h','strait30.cu','straitgrad30.cu','spraymaps30.py','islands30.py','atlasmake30.py','atlastrain30.py','cuda30.py','pierhost30.dll','navcatalog30.py']]))
    if cfg.load:first['initial']=sha(HOME/'nets'/cfg.load/f'net{cfg.at}.npz')
    seed=parameters(cfg)
    initial=model_split(seed)
    # Unused rows are newly activated as residual primitive logits.
    initial['C'][:,272:]=0.;initial['c'][272:]=0.
    net=Trainer(cfg.n,cfg.mb,seed,not cfg.fp32)
    first['imitators']=pref.warm(net)
    print(cfg.name,len(maps),'N',cfg.n,'VRAM',gpu.memory(),flush=True)
    hold=[]
    for f in cfg.families:
        subset=[m for m in maps if m%5==f]
        hold+=subset[3::max(1,len(subset)//cfg.check)][:cfg.check]
    log=[];checks=[];files={};total_bc=0
    def snapshot(j):
        tests=[]
        for m in hold:
            z=charts.sample(m,net,np.random.default_rng(8141+73*m),1,True)
            out=net.rollout(z,15891+91*m,greedy=True)
            y=out[:,:,4].sum(0);jams=out[:,:,7].sum(0);idle=(out[:,:,10]>20).sum(0)
            tests.append([m,float(y.mean()),int((y==0).sum()),float(jams.mean()),float(idle.mean())])
        checks.append([j,tests])
        bucket={}
        for f in cfg.families:
            z=[r for r in tests if r[0]%5==f]
            bucket[f]=[round(float(v),3)for v in np.mean(z,axis=0)[1:]]
        elapsed=round(time.perf_counter()-start,1)
        avg=round(float(np.mean([r[3]for r in log[-100:]])),4)if log else 0
        print(cfg.name,j,'train',avg,'check',bucket,'time',elapsed,flush=True)
        if j>=0:
            state=net.params();assert np.isfinite(state).all()
            savepath=path/f'net{j}.npz';np.savez_compressed(savepath,**model_split(state))
            files[str(j)]=sha(savepath)
            rec=dict(**first,charts=charts.reference,checkpoints=files,seconds=elapsed,history=log,validation=checks,
                    demonstration_steps=total_bc*cfg.n*400,env_steps=cfg.n*400*j)
            save(path/'current.json',rec)
            if j==cfg.steps:save(path/'done.json',rec)
    snapshot(0)
    choose=[]
    hardness={}
    for j in range(1,cfg.steps+1):
        if j%28==0:budget(cfg.reserve)
        if not choose:
            deck=[m for m in maps for _ in range(cfg.focus if m%5==cfg.priority else 1)]
            if cfg.regret and len(hardness)==len(maps):
                discount=np.array([hardness[key]for key in maps])
                discount=np.maximum(.2,discount-np.quantile(discount,.48))
                deck.extend(rng.choice(maps,int(len(deck)*cfg.regret),p=discount/discount.sum()).tolist())
            choose=list(rng.permutation(deck))
        m=int(choose.pop())
        paired=rng.random()<cfg.freq
        copies=cfg.copies if paired else (cfg.twins if rng.random()<cfg.shared else 1)
        span=int(rng.choice(cfg.lengths)) if paired else 0
        sample=pref.swap(charts.sample(m,net,rng,copies),cfg.clones,copies,rng)
        rate=cfg.lr*(1.-cfg.decay*j/cfg.steps);eta=cfg.eta
        out=net.rollout(sample,int(rng.integers(1,1<<30)),greedy=2 if paired else 0,eta=eta,shape=cfg.shape,span=span,copies=copies)
        if paired:cnt,metrics=pref.learn_rank(net,out,cfg,rng,span,copies,rate)
        else:cnt,metrics=learn_batch(net,out,False,cfg,rng,span,copies,eta,rate,j%48==1)
        if not np.isfinite(out).all():raise RuntimeError('nonfinite')
        log.append([j,int(m),cnt,float(out[:,:,4].sum(0).mean()),int(paired),float(out[:,:,7].sum(0).mean()),metrics,float(out[:,:,12].sum(0).mean()),float(out[:,:,13].sum(0).mean())])
        # Oversample kitchens with collisions and unproductive stretches on the last visit.
        dry=(out[:,:,10]>28).mean(); bump=out[:,:,7].mean()
        risk=20.*dry+17.*bump+4.*np.mean(out[:,:,4].sum(axis=0)<1)
        hardness[m]=.61*hardness.get(m,risk)+.39*risk
        if j%cfg.save==0 or j==cfg.steps:snapshot(j)
    net.close()
if __name__=='__main__':
    parser0=parser()
    pref.extend(parser0)
    parser0.add_argument('--families',nargs='+',type=int,default=[4,2])
    for k,d in dict(extra=104,augment=.58,regret=.0,bias=0,focus=1,priority=4,anchor=0,strength=.4,check=3,twins=3,shared=.66).items():
        parser0.add_argument('--'+k,type=type(d),default=d)
    main(parser0.parse_args())

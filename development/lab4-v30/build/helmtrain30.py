"""Train a policy for event decisions using matched alternative continuations."""
from helmgpu30 import *
from pierdemo30 import trainlist
import argparse,collections
from wharffit30 import roster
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
            # All forked alternatives get the same post-window baseline.
            running.reshape(-1,copies)[:]=running[::copies,None]
            task[:]=7;delay[:]=100;short[:]=0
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
            adv=(1-weight)*adv+weight*delta
        y[k,:,3]=adv
        if not teacher:running=np.where(out[k,:,0]>=0,lam*running+(1-lam)*val[k],running)
    use=out[:,:,0]>=0
    if teacher:
        use&=(out[:,:,12]==1)|(out[:,:,7]>0)|(rng.random(use.shape)<.52)
        y[:,:,1]=1.
    idx=np.flatnonzero(use).astype('i')
    y[:,:,2]=out[:,:,11] if teacher else -1
    v=y.reshape(-1,8)[idx]
    if not teacher:
        v[:,3]=np.clip((v[:,3]-v[:,3].mean())/max(.08,float(v[:,3].std())),-4.,4.)
    return idx,v
def generate_sets(cfg):
    m=cfg.m
    pool=trainlist(m)
    classic=roster(m,'pure')+roster(m,'mid')
    if cfg.pool=='broad':choices=pool+classic*2
    elif cfg.pool=='top':choices=classic*5+roster(m,'soft')+pool[::5]
    elif cfg.pool=='hard':choices=roster(m,'soft')*2+classic+pool
    elif cfg.pool=='main':choices=classic*3+pool[:44]+roster(m,'soft')[::2]
    else:raise KeyError(cfg.pool)
    names=list(dict.fromkeys(choices))
    assert len(names)<=128,len(names)
    slots=np.array([names.index(v)for v in choices],'i')
    return names,slots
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
def parameters(cfg):
    if cfg.load:return model_read(HOME/'nets'/cfg.load/('net{}.npz'.format(cfg.at)))
    return model_init(cfg.seed)
def experience(demo,n,rng):
    ix=rng.integers(0,len(demo['pair']),n)
    z=np.zeros((n,6),'i')
    z[:,0]=demo['config'][ix,0];z[:,1:3]=demo['pair'][ix]
    return z,np.ascontiguousarray(demo['data'][ix].transpose(1,0,2))
def train(cfg):
    budget(cfg.guard)
    start=time.perf_counter();rng=np.random.default_rng(cfg.seed)
    names,slots=generate_sets(cfg)
    m=cfg.m
    target=HOME/'nets'/cfg.name
    target.mkdir(exist_ok=True,parents=True)
    assert not (target/'current.json').exists()
    k,board,g=layout(public()[m])
    initial=parameters(cfg)
    net=Trainer(cfg.n,cfg.mb,initial,not cfg.fp32)
    net.geo.set(g)
    net.peers.set(np.stack([encode_net(locate(m,key),board)for key in names]))
    ref=memo([P/filename for filename in ('pier30.cu','pier30.h','piergrad30.cu','helm30.h','helm30.cu','helmgrad30.cu','helmgpu30.py','helmtrain30.py','pierboard30.py','pierhost30.dll','pierhost30.cpp','pierroute30.py','cuda30.py')])
    first=dict(m=m,config=vars(cfg),code=ref,peers={key:sha(locate(m,key))for key in names},slots=slots.tolist(),map=public()[m]['map_hash'])
    init=np.array([tr.encode(k,tr.initial(public()[m],cfg.seed+j))[:2]for j in range(760)],'i')
    test=config(cfg.n,init,names,np.random.default_rng(12433+m*17),1,1.,1.)
    test[:,3]=slots[np.arange(cfg.n)*7%len(slots)]
    if cfg.bc:
        path=HOME/'teaching'/f'board{m}_934725.npz'
        assert sha(path)==read(path.with_suffix('.json'))['archive']
        with np.load(path)as d: demo={n:d[n]for n in d.files}
        first['expert']=sha(path)
    if cfg.load:first['initial']=sha(HOME/'nets'/cfg.load/'net{}.npz'.format(cfg.at))
    checkpoints={};log=[];scores=[]
    print(cfg.name,m,len(names),'VRAM free',gpu.memory(),'N',cfg.n,flush=True)
    def evaluate(step):
        data=net.rollout(test,512915,greedy=True,eta=1.)
        orders=data[:,:,4].sum(0);avg=float(orders.mean())
        after=round(time.perf_counter()-start,2)
        stat=dict(step=step,mean=avg,zero=int((orders==0).sum()),jams=float(data[:,:,7].sum(0).mean()),feed=float(data[:,:,5].sum(0).mean()),orders=orders.astype(int).tolist(),seconds=after)
        scores.append(stat)
        print(cfg.name,step,'train',round(float(np.mean([r[2]for r in log[-50:]])),3)if log else 0,
            'check',round(avg,4),'zero',stat['zero'],'jam',round(stat['jams'],2),'time',after,flush=True)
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
    if cfg.bc:
        for j in range(cfg.bc):
            if j%24==0:budget(cfg.reserve)
            z,d=experience(demo,cfg.n,rng)
            out=net.rollout(z,15217+j,teacher=d,shape=cfg.shape)
            if not j:
                assert np.array_equal(np.sum(out[:,:,4],0).astype('i'),np.sum(out[:,:,4],0))and out[:,:,4].sum()>cfg.n
            rate=cfg.bclr*(1.-.63*j/cfg.bc)
            n,metrics=learn_batch(net,out,True,cfg,rng,0,1,1.,rate,j%10==0)
            log.append([j-cfg.bc,n,float(out[:,:,4].sum(0).mean()),metrics])
            if j%10==0:print('imitation',j,n,metrics,flush=True)
            if j in (2,9,24,49,99):evaluate(j-cfg.bc-1)
        del demo
        if cfg.restart:net.mu.zero();net.var.zero();net.updates=0
    evaluate(0)
    for j in range(1,cfg.steps+1):
        if j%24==0:budget(cfg.reserve)
        paired=cfg.branch>0 and j%cfg.branch==0
        copies=cfg.copies if paired else 1
        span=cfg.span if paired else 0
        sample=config(cfg.n,init,names,rng,copies,cfg.low,cfg.high)
        sample[:,3]=np.repeat(slots[rng.integers(0,len(slots),cfg.n//copies)],copies)
        rate=cfg.lr*(1.-cfg.decay*(j/cfg.steps))
        eta=cfg.eta
        out=net.rollout(sample,int(rng.integers(1,1<<30)),eta=eta,shape=cfg.shape,span=span,copies=copies)
        n,metrics=learn_batch(net,out,False,cfg,rng,span,copies,eta,rate,j%25==1)
        if not np.isfinite(out).all():raise RuntimeError('nonfinite')
        avg=float(out[:,:,4].sum(0).mean())
        log.append([j,n,avg,metrics,float(out[:,:,7].sum(0).mean()),int(paired)])
        if j%cfg.save==0 or j==cfg.steps:evaluate(j)
    net.close()
def parser():
    a=argparse.ArgumentParser();a.add_argument('m',type=int);a.add_argument('name')
    a.add_argument('--load');a.add_argument('--fp32',action='store_true')
    for k,d in dict(at=0,steps=2500,guard=3150,reserve=2360,bc=55,n=256,mb=4096,seed=337249,branch=3,span=80,copies=4,
                  low=.85,high=1.18,pool='broad',lam=.95,gamma=.996,lr=.00056,bclr=.00153,eta=1.,ent=.018,aux=.056,
                  value=.54,clip=.18,norm=.75,shape=.78,epochs=2,bcpasses=1,forkweight=.65,decay=.58,save=175,restart=1).items():
        a.add_argument('--'+k,type=type(d),default=d)
    return a
if __name__=='__main__':train(parser().parse_args())

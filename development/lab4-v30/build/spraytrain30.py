"""Train a six-way paired counterfactual actor with matching rotations of the partner."""
from spraygpu30 import *
from spraymaps30 import Registry as Charts
def main(cfg):
    budget(cfg.guard)
    start=time.perf_counter();rng=np.random.default_rng(cfg.seed)
    charts=Charts(cfg);maps=charts.maps
    path=HOME/'nets'/cfg.name;path.mkdir(exist_ok=True,parents=True)
    assert not (path/'current.json').exists()
    first=dict(config=vars(cfg),code=memo([P/f for f in [
        'helmtrain30.py','helmgpu30.py','helm30.h','helm30.cu','helmgrad30.cu','pier30.h','pier30.cu','piergrad30.cu','pierboard30.py','pierroute30.py',
        'atlasmake30.py','spraytrain30.py','spraygpu30.py','spraymaps30.py','islands30.py','helmworld30.py','cuda30.py','pierhost30.dll','navcatalog30.py']]))
    if cfg.load:first['initial']=sha(HOME/'nets'/cfg.load/f'net{cfg.at}.npz')
    net=Trainer(cfg.n,cfg.mb,parameters(cfg),not cfg.fp32)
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
    for j in range(1,cfg.steps+1):
        if j%28==0:budget(cfg.reserve)
        if not choose:
            deck=[m for m in maps for _ in range(cfg.focus if m%5==cfg.priority else 1)]
            choose=list(rng.permutation(deck))
        m=int(choose.pop())
        paired=cfg.branch>0 and j%cfg.branch==0
        copies=cfg.copies if paired else 1
        span=cfg.span if paired else 0
        sample=charts.sample(m,net,rng,copies)
        rate=cfg.lr*(1.-cfg.decay*j/cfg.steps);eta=cfg.eta
        out=net.rollout(sample,int(rng.integers(1,1<<30)),eta=eta,shape=cfg.shape,span=span,copies=copies)
        cnt,metrics=learn_batch(net,out,False,cfg,rng,span,copies,eta,rate,j%48==1)
        if not np.isfinite(out).all():raise RuntimeError('nonfinite')
        log.append([j,int(m),cnt,float(out[:,:,4].sum(0).mean()),int(paired),float(out[:,:,7].sum(0).mean()),metrics])
        if j%cfg.save==0 or j==cfg.steps:snapshot(j)
    net.close()
if __name__=='__main__':
    parser0=parser()
    parser0.add_argument('--families',nargs='+',type=int,default=[4,2])
    for k,d in dict(bias=0,focus=1,priority=4,extra=80,augment=.79,check=3).items():
        parser0.add_argument('--'+k,type=type(d),default=d)
    parser0.set_defaults(load='marble',bc=0,at=10400,steps=12000,n=192,branch=2,span=25,copies=6,
                      seed=918381,lr=.000211,eta=1.05,ent=.010,aux=.042,gamma=.997,lam=.974,
                      low=.82,high=1.22,norm=.67,shape=.72,save=500,forkweight=1.35)
    args=parser0.parse_args()
    assert args.copies==6 and 400%args.span==0 and args.n%args.copies==0
    main(args)

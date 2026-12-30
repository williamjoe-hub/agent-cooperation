"""Learn reusable options with periodic paired forks and randomized procedural kitchens."""
from piertrain30 import *
from portgpu30 import Trainer,model_init,model_read,model_split
from portboard30 import Charts
def parameters(cfg):
    if not cfg.load:return model_init(cfg.seed)
    f=HOME/'nets'/cfg.load/f'net{cfg.at}.npz';assert sha(f)==read(f.parent/'current.json')['checkpoints'][str(cfg.at)]
    return model_read(f)
def main(cfg):
    budget(cfg.guard)
    start=time.perf_counter();rng=np.random.default_rng(cfg.seed)
    charts=Charts(cfg);maps=charts.maps
    path=HOME/'nets'/cfg.name;path.mkdir(exist_ok=True,parents=True)
    assert not (path/'current.json').exists()
    first=dict(config=vars(cfg),code=memo([P/f for f in [
        'piertrain30.py','piergpu30.py','portscene30.h','port30.h','junction30.cu','junctiongrad30.cu','portgpu30.py','porttrain30.py','portboard30.py','spraymaps30.py','porthost30.cpp','pierboard30.py','pierroute30.py',
        'atlasmake30.py','atlastrain30.py','cuda30.py','pierhost30.dll','navcatalog30.py']]))
    if cfg.load:first['initial']=sha(HOME/'nets'/cfg.load/f'net{cfg.at}.npz')
    net=Trainer(cfg.n,cfg.mb,parameters(cfg),not cfg.fp32)
    print(cfg.name,len(maps),'N',cfg.n,'VRAM',gpu.memory(),flush=True)
    hold=[]
    for f in cfg.families:
        subset=[m for m in maps if m>10 and m%5==f]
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
            deck=[m for m in maps for _ in range(cfg.public if m<10 else 1)]
            if cfg.regret and len(hardness)==len(maps):
                discount=np.array([hardness[key]for key in maps])
                discount=np.maximum(.2,discount-np.quantile(discount,.48))
                deck.extend(rng.choice(maps,int(len(deck)*cfg.regret),p=discount/discount.sum()).tolist())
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
        # Oversample kitchens with collisions and unproductive stretches on the last visit.
        dry=(out[:,:,10]>28).mean(); bump=out[:,:,7].mean()
        risk=20.*dry+17.*bump+4.*np.mean(out[:,:,4].sum(axis=0)<1)
        hardness[m]=.61*hardness.get(m,risk)+.39*risk
        if j%cfg.save==0 or j==cfg.steps:snapshot(j)
    net.close()
if __name__=='__main__':
    parser0=parser()
    parser0.add_argument('--families',nargs='+',type=int,default=[3])
    for k,d in dict(regret=.0,bias=0,public=0,augment=.5,side=-1,check=3).items():
        parser0.add_argument('--'+k,type=type(d),default=d)
    parser0.set_defaults(steps=10800,bc=0,n=192,seed=624226,save=450,augment=.5,lr=.00068,eta=1.04,shape=.84,branch=4,span=80,copies=4,ent=.018,regret=.18,bias=1,gamma=.997,lam=.976,guard=3060,reserve=2090,aux=.076,check=5)
    main(parser0.parse_args())

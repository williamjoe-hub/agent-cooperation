"""Learn reusable options with periodic paired forks and randomized procedural kitchens."""
from piertrain30 import *
from junctiongpu30 import Trainer,model_init,model_read,model_split
def parameters(cfg):
    if not cfg.load:return model_init(cfg.seed)
    path=HOME/'nets'/cfg.load/f'net{cfg.at}.npz'
    assert read(path.parent/'current.json')['checkpoints'][str(cfg.at)]==sha(path)
    with np.load(path)as w:
        if len(w['A'])==896:return model_read(path)
        p=model_split(model_init(cfg.seed))
        p['A']*=.026;p['C']*=.062
        assert w['A'].shape==(640,128) and w['C'].shape==(64,32)
        p['A'][:640]=w['A'];p['C'][:,:32]=w['C'];p['c'][:32]=w['c']
        for k in 'aBb':p[k]=w[k].copy()
    return tr.joined(p.values())
from atlasmake30 import nc,catalogue,DIR
import zlib
class Charts:
    def __init__(self,cfg):
        self.cfg=cfg
        peers=catalogue()
        self.paths={m:ps for m,ps in peers.items()if m%5 in cfg.families}
        self.maps=sorted(self.paths)
        self.boards={}
        self.peers={}
        self.reference={}
        self.spares=collections.OrderedDict()
    def ready(self,m,net,demo=False):
        if m not in self.boards:
            spec=nc.terrain(m)
            k,board,geo=layout(spec)
            starts=seats(k)
            self.boards[m]=(board,zlib.compress(geo,1),starts)
            self.reference[str(m)]=dict(map=spec['map_hash'],peers=memo(self.paths[m]))
        else:
            board,packed,starts=self.boards[m]
            geo=np.frombuffer(zlib.decompress(packed),'i')
        net.geo.set(geo)
        if not demo:
            if m not in self.spares:
                self.spares[m]=np.stack([encode_net(f,board)for f in self.paths[m]])
                if len(self.spares)>28:self.spares.popitem(last=False)
            net.peers.set(self.spares[m])
            return starts
        if m not in self.peers:
            path=DIR/f'{m}.npz'
            if not path.is_file():raise RuntimeError('no demo',m)
            info=read(path.with_suffix('.json'))
            assert sha(path)==info['archive'] and info['map']==self.reference[str(m)]['map']
            self.reference[str(m)]['demo']=info['archive']
            with np.load(path)as f:self.peers[m]={k:f[k]for k in f.files}
        return self.peers[m]
    def sample(self,m,net,rng,copies,det=False):
        starts=self.ready(m,net)
        n=self.cfg.n
        lo,hi=(1.,1.)if det else(self.cfg.low,self.cfg.high)
        z=config(n,starts,self.paths[m],rng,copies,lo,hi)
        z[:,1:3]+=np.repeat(rng.integers(0,4,(n//copies,2),dtype='i'),copies,axis=0)
        if not det and self.cfg.bias:
            z[:,3]=np.repeat(rng.choice(4,n//copies,p=[.12,.21,.30,.37]),copies)
        return z
def main(cfg):
    budget(cfg.guard)
    start=time.perf_counter();rng=np.random.default_rng(cfg.seed)
    charts=Charts(cfg);maps=charts.maps
    path=HOME/'nets'/cfg.name;path.mkdir(exist_ok=True,parents=True)
    assert not (path/'current.json').exists()
    first=dict(config=vars(cfg),code=memo([P/f for f in [
        'piertrain30.py','piergpu30.py','junctionscene30.h','junction30.h','junction30.cu','junctiongrad30.cu','junctiongpu30.py','junctiontrain30.py','pierboard30.py','pierroute30.py',
        'atlasmake30.py','atlastrain30.py','cuda30.py','pierhost30.dll','navcatalog30.py']]))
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
    def learn_demo(m,j,rate,probe):
        nonlocal total_bc
        ex=charts.ready(m,net,True)
        z,acts=experience(ex,cfg.n,rng)
        out=net.rollout(z,11331+total_bc,teacher=acts,shape=cfg.shape)
        cnt,metrics=learn_batch(net,out,True,cfg,rng,0,1,1.,rate,probe)
        total_bc+=1
        avg=float(out[:,:,4].sum(0).mean())
        if probe:print('bc',j,m,round(avg,3),cnt,metrics,flush=True)
        log.append([j,int(m),cnt,avg,-1,0,metrics])
    if cfg.bc:
        choose=[]
        for j in range(cfg.bc):
            if j%28==0:budget(cfg.reserve)
            if not choose:choose=list(rng.permutation(maps))
            m=int(choose.pop())
            learn_demo(m,j-cfg.bc,cfg.bclr*(1-.64*j/cfg.bc),j%72==0)
            if j in (29,124,249,549):snapshot(j-cfg.bc-1)
        if cfg.restart:net.mu.zero();net.var.zero();net.updates=0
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
        if cfg.anchor and j%cfg.anchor==0:
            learn_demo(int(rng.choice(maps)),j,rate*cfg.strength,False)
        if j%cfg.save==0 or j==cfg.steps:snapshot(j)
    net.close()
if __name__=='__main__':
    parser0=parser()
    parser0.add_argument('--families',nargs='+',type=int,default=[4,2])
    for k,d in dict(regret=.0,bias=0,focus=1,priority=4,anchor=0,strength=.4,check=3).items():
        parser0.add_argument('--'+k,type=type(d),default=d)
    main(parser0.parse_args())

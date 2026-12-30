"""Joint imitation, then on-policy circular traffic control with short counterfactual forks."""
from sextantgpu30 import *
from sextantboard30 import board
import regattamap30 as atlas
import atlasmake30 as cat
from piertrain30 import parser,experience,generate_sets
from oartrain30 import allowed,locate
import collections,zlib,copy

class Corpus:
    def __init__(self,cfg):
        self.cfg=cfg
        cfg.families=list(cfg.families)
        self.paths=atlas.catalogue(cfg) if cfg.m==0 else {}
        self.novel=sorted(self.paths)
        self.slots={m:np.arange(len(paths),dtype='i')for m,paths in self.paths.items()}
        self.original=[cfg.m]if cfg.m else [m for m,fam in [(5,0),(7,2),(9,4)] if fam in cfg.families] if cfg.public else []
        for m in self.original:
            sub=copy.copy(cfg);sub.m=m
            if m==5:
                # Only hard trajectories are available for the open layout
                from wharffit30 import roster
                bucket=roster(m,'pure')*2+roster(m,'mid')
                keys=list(dict.fromkeys(bucket))
                self.slots[m]=np.asarray([keys.index(x)for x in bucket],'i')
            else:
                keys,self.slots[m]=generate_sets(sub)
            assert all(allowed(m,x) and locate(m,x).exists()for x in keys)
            self.paths[m]=[locate(m,x)for x in keys]
        self.notes={};self.boards={};self.users=collections.OrderedDict()
        self.teachers={};self.demos={};self.spec=public()
        for m in self.paths:
            f=HOME/'teaching'/f'board{m}_934725.npz'if m<10 else cat.DIR/f'{m}.npz'
            if not f.exists():continue
            raw=read(f.with_suffix('.json'))
            assert raw['archive']==sha(f)
            self.demos[m]=f
        self.examples=[m for m in self.novel if m in self.demos]
        self.stu=mix.students()if cfg.student else []
        if self.stu:
            self.vecs=np.stack([mix.vector(key,None,None)for key in self.stu])
            assert max(map(len,self.paths.values()))<=96
        self.maxkeep=6
    def ready(self,m,net,teacher=False):
        if m not in self.boards:
            spec=self.spec[m]if m<10 else cat.nc.terrain(m)
            k,cells,g=board(spec)
            initial=None
            if m<10:
                initial=np.asarray([tr.encode(k,tr.initial(spec,i+556731))[:2]for i in range(760)],'i')
                initial=np.vstack([initial,initial[:,::-1]])
            self.boards[m]=(seats(k),cells,zlib.compress(g,1),initial)
            self.notes[str(m)]=dict(map=spec['map_hash'],peers=memo(self.paths[m]),teacher=sha(self.demos[m])if m in self.demos else None)
        else:
            g=np.frombuffer(zlib.decompress(self.boards[m][2]),'i')
        starts,cells,_,initial=self.boards[m]
        net.geo.set(g)
        if teacher:
            if m not in self.teachers:
                with np.load(self.demos[m])as f:self.teachers[m]={k:f[k]for k in ('data','config','pair')}
            return
        if m not in self.users:
            self.users[m]=np.stack([encode_net(path,cells)for path in self.paths[m]])
            if len(self.users)>self.maxkeep:self.users.popitem(last=False)
        self.users.move_to_end(m)
        net.peers.set(self.users[m])
        return starts,initial
    def pick(self,rng,teacher):
        if self.original and (not self.novel or rng.random()<self.cfg.public):
            return int(rng.choice([m for m in self.original if not teacher or m in self.demos]))
        return int(rng.choice(self.examples if teacher else self.novel))
    def sample(self,m,net,rng,copies,teacher=False,check=False):
        num=self.cfg.n
        if teacher:
            self.ready(m,net,True)
            return experience(self.teachers[m],num,rng)
        starts,initial=self.ready(m,net)
        n=num//copies
        lo,hi=(1.,1.)if check else(self.cfg.low,self.cfg.high)
        z=config(num,starts,self.paths[m],rng,copies,lo,hi)
        group=z[::copies].copy()
        group[:,1:3]+=rng.integers(0,4,(n,2),dtype='i')
        if initial is not None:
            use=rng.random(n)<(1. if check else .8)
            group[use,1:3]=initial[rng.integers(0,len(initial),use.sum())]
            group[:,3]=rng.choice(self.slots[m],n)
        elif len(self.paths[m])==4:
            group[:,3]=rng.choice(4,n,p=[.14,.2,.30,.36])
        if self.stu and not check:
            target=rng.random(n)<self.cfg.student
            group[target,3]=96+rng.integers(0,len(self.stu),target.sum())
        return np.repeat(group,copies,0),None

def objectives(out,teacher,span,copies,cfg):
    t,n,_=out.shape
    y=np.empty((t,n,8),'f')
    y[:,:,0:2]=out[:,:,0:2];y[:,:,2]=out[:,:,12]
    val=out[:,:,2]*4.
    events=np.full((n,2),7,'f');delay=np.full((n,2),32,'i');sale=np.full(n,80,'i')
    running=np.zeros(n,'f');short=np.zeros(n,'f')
    for k in range(t-1,-1,-1):
        if span and (k+1)%span==0 and k<t-1:
            running=out[k,:,11]*4.
            short=running.copy()
            events.fill(7);delay.fill(32);sale.fill(80)
        running=out[k,:,3]+cfg.gamma*running
        ev=out[k,:,8:10];seen=ev>=0
        events=np.where(seen,ev,events)
        delay=np.where(seen,0,delay+1)
        sale=np.where(out[k,:,4]>0,0,sale+1)
        y[k,:,5:7]=np.where(delay<25,events,7)
        y[k,:,7]=np.minimum(7,sale//6)
        y[k,:,4]=running*.25
        adv=running-val[k]
        # The partner samples simultaneously. Its actual action is an independent
        # control variate for this decision, conditional on the pre-action state.
        if not teacher:adv-=.62*np.clip(4.*out[k,:,13],-.17,.17)
        if span:
            short=out[k,:,3]+cfg.gamma*short
            if not k%span:
                q=short.reshape(-1,copies)
                paired=((q-q.mean(1,keepdims=True))*copies/(copies-1)).ravel()
                adv=(1.-cfg.forkweight)*adv+cfg.forkweight*paired
        y[k,:,3]=adv
        if not teacher:running=cfg.lam*running+(1.-cfg.lam)*val[k]
    select=np.flatnonzero(out[:,:,0]>=0).astype('i')
    rows=y.reshape(-1,8)[select]
    if teacher:
        rows[:,1]=-1;rows[:,3]=1
    else:
        rows[:,3]=np.clip((rows[:,3]-rows[:,3].mean())/max(.062,float(rows[:,3].std())),-4.,4.)
    assert len(rows)>0 and np.isfinite(rows).all()
    return select,rows

def report(cfg,net,corpus):
    rng=np.random.default_rng(217814)
    ans={}
    for m in corpus.original+corpus.examples[2::17][:3]:
        z,_=corpus.sample(m,net,rng,1,check=True)
        stats=net.rollout(z,1134471,True)[:,:,4:8].sum(0)
        ans[m]=[round(float(stats[:,0].mean()),3),int((stats[:,0]==0).sum()),round(float(stats[:,3].mean()),1)]
    return ans

def train(cfg):
    assert cfg.n%cfg.copies==0 and cfg.copies>=2 and 400%cfg.span==0
    tick=time.perf_counter();rng=np.random.default_rng(cfg.seed)
    dst=HOME/'nets'/cfg.name
    dst.mkdir(exist_ok=True,parents=True)
    assert not(dst/'current.json').exists()
    budget(cfg.guard)
    corpus=Corpus(cfg)
    pre=HOME/'nets'/str(cfg.load)/f'net{cfg.at}.npz'
    initial=model_read(pre) if cfg.load else model_init(cfg.seed)
    net=Trainer(cfg.n,cfg.mb,initial,not cfg.fp32)
    if corpus.stu:
        bank=np.zeros((96+len(corpus.stu),mix.NW),'f')
        bank[96:]=corpus.vecs;net.peers.set(bank);del bank
    files=[P/q for q in ('sextanttrain30.py','sextantboard30.py','sextantgpu30.py','sextant30.h','pierroute30.py','sextantroll30.cu','sextantgrad30.cu','mingle30.h','junctionscene30.h','cuda30.py','mingle30.py')]
    pop=memo(list(dict.fromkeys([mix.source(None,name)for name in corpus.stu])))
    diary=dict(config=vars(cfg),code=memo(files),maps=corpus.notes,models=pop,init=sha(pre)if cfg.load else None,checkpoints={},logs=[])
    save(dst/'current.json',diary)
    print('loaded',len(corpus.paths),'training maps',len(corpus.demos),'with demonstrations',flush=True)
    record=[]
    try:
        for step in range(1-cfg.bc,cfg.steps+1):
            if step%30==1:budget(cfg.reserve)
            teacher=step<=0
            frac=max(step,0)/max(cfg.steps,1)
            rate=cfg.bclr*(1-.4*(step+cfg.bc)/cfg.bc) if teacher else cfg.lr*(1.-frac*cfg.decay)
            ent=0. if teacher else cfg.ent*(1-.75*frac)
            span=cfg.span if not teacher and cfg.branch and step%cfg.branch==0 else 0
            copies=cfg.copies if span else 1
            m=corpus.pick(rng,teacher)
            sample,labels=corpus.sample(m,net,rng,copies,teacher)
            out=net.rollout(sample,int(rng.integers(1,2**31)),eta=cfg.eta,shape=cfg.shape,span=span,copies=copies,teacher=labels)
            select,values=objectives(out,teacher,span,copies,cfg)
            report_step=step%cfg.save==0 or step==cfg.steps or step<0 and step%120==0 or step==1-cfg.bc
            info=None
            for _ in range(cfg.bcpasses if teacher else cfg.epochs):
                for start in range(0,len(select),cfg.mb):
                    if start==0:perm=rng.permutation(len(select))
                    seg=perm[start:start+cfg.mb]
                    if len(seg)<128:continue
                    obs=net.learn(select[seg],values[seg],rate,cfg.eta,ent,cfg.aux,cfg.value,cfg.clip,cfg.norm,report_step and start==0)
                    if obs is not None:info=obs.tolist()
            record.append([float(out[:,:,4].sum(0).mean()),len(select)/(cfg.n*400)])
            if report_step:
                train,keep=np.mean(record,0);record=[]
                check={}
                if step>=0:
                    path=dst/f'net{step}.npz';w=net.params()
                    assert np.isfinite(w).all()
                    np.savez_compressed(path,**model_split(w))
                    diary['checkpoints'][str(step)]=sha(path)
                    check=report(cfg,net,corpus)
                elapsed=round(time.perf_counter()-tick,2)
                log=dict(step=step,rl_steps=max(0,step)*400*cfg.n,bc_steps=min(cfg.bc,step+cfg.bc)*400*cfg.n,check=check,orders=float(train),keep=float(keep),learning=info,elapsed=elapsed)
                diary['logs'].append(log)
                save(dst/'current.json',diary)
                print(cfg.name,step,'train',round(train,3),'keep',round(keep,3),'loss',np.round(info,3).tolist()if info else [],'check',check,'time',elapsed,flush=True)
        save(dst/'done.json',diary)
    finally:net.close()
if __name__=='__main__':
    q=parser()
    q.set_defaults(pool='main',n=132,bc=480,steps=11200,save=400,lr=.00030,bclr=.00082,ent=.024,shape=.82,eta=1.04,branch=3,span=40,copies=4,aux=.112,lam=.956,guard=3520,reserve=1820,seed=7888651)
    q.add_argument('--families',nargs='+',type=int,default=[2,4,0])
    q.add_argument('--extra',type=int,default=104)
    q.add_argument('--public',type=float,default=.58)
    q.add_argument('--student',type=float,default=.118)
    train(q.parse_args())


"""Backplay on exact two-player prefixes from our incumbent. Training maps and policies only.
Select alternate goals at the same instant and follow both to the actual final delivery.
A second objective replays the incumbent's prefixes and optimizes control after the switch.
No episode, training peer, seed, lookup by time series, or code here is required at submission.
"""
from setup30 import *
import fasttransittrain30 as ft
from backgpu30 import Trainer,model_split,layout,mix,road,gpu
from realcross30 import partners
from greedyfit30 import roster
from oartrain30 import locate
import argparse
class Replay:
    def __init__(self,m,tag,waves):
        names=partners(m)
        assert 10<=len(names)<=128
        self.tags=[q for q,h in names];self.hashes={};self.sigs=dict(names);self.m=m
        home=HOME/'supply'/tag/f'room{m}'
        episodes=[];rand=[];traj=[];groups=[]
        ppo=set(roster(m,'pure'));medium=set(roster(m,'mid'))
        grades=[]
        for j,(key,h) in enumerate(names):
            assert sha(locate(m,key))==h
            for r in range(waves):
                f=home/f'{key}_r{r}.npz';z=read(f.with_suffix('.json'))
                assert z['basis']['peer']==h and sha(f)==z['hash']and z['basis']['group']==j
                self.hashes[f.name]=z['hash']
                with np.load(f)as wt:t=wt['tr'].reshape(-1,400,24)
                cfg=np.zeros((len(t),6),'i')
                cfg[:,0]=np.repeat([0,1],len(t)//2);cfg[:,1:3]=t[:,0,0:2];cfg[:,3]=j
                cfg[:,4]=np.float32(1.).view('i')
                episodes.append(cfg)
                noise=np.stack([np.random.default_rng(s+2-i).random(400)for i in (0,1)for s in z['summary']['seeds']]).astype('f')
                rand.append(noise)
                traj.append(t[:,:,[0,1,2,3,4,5,6,7,10,18,19]].copy())
                grades.extend([0 if key in ppo else 1 if key in medium or key.startswith('live')else 2 if key.startswith('mix')else 3]*len(t))
        self.episodes=np.concatenate(episodes);self.rand=np.concatenate(rand)
        self.traj=np.concatenate(traj);self.grades=np.array(grades)
        self.prefix=(self.traj[:,:,6]+8*self.traj[:,:,7]).astype('u1')
        self.y=self.traj[:,:,8].astype('f')
        self.base=self.y.sum(1)
        assert self.prefix.max()<48
    def batch(self,ids):
        return self.episodes[ids].copy(),self.prefix[ids].T,self.rand[ids].T
    def sample(self,rng,cut,n,copies,stage):
        scores=np.array([.35,.285,.205,.160])if self.m==9 else np.array([.32,.285,.205,.19])
        density=np.maximum(1,np.bincount(self.grades))
        grades=scores[self.grades]/density[self.grades]
        if cut>0:grades*=np.where(self.traj[:,cut,9]==0,1.,.23)
        if stage and rng.random()<.36:
            # Hard pairs and near misses. Only the sampling weight uses the control's outcome.
            mean=np.bincount(self.episodes[:,3],self.base)/np.bincount(self.episodes[:,3])
            grades*=np.clip(1.+.43*(mean[self.episodes[:,3]]-self.base),.45,2.)
        return np.repeat(rng.choice(len(self.traj),n//copies,p=grades/grades.sum()),copies)
def fullrank(net,out,cfg,rng,learn,rate):
    t,n,_=out.shape
    copies=cfg.copies
    # One action is changed, branch siblings then act greedily on the same noise.
    # Primary preference is orders actually delivered. Ties use earlier delivery and feed.
    v=np.cumsum(out[:,:,4],axis=0)
    f=np.cumsum(out[:,:,5],axis=0)
    rate_v=v[-1]+.00054*v.sum(0)+.000103*f.sum(0)+.013*f[-1]-.0008*out[:,:,7].sum(0)
    actions=out[0,:,0].reshape(-1,copies)
    scores=rate_v.reshape(-1,copies)
    diff=scores-scores[:,[0]]
    primary=v[-1].reshape(-1,copies)
    parent=actions[:,[0]]
    assert (actions>=0).all()and actions.max()<96
    valid=actions!=parent
    for j in range(1,copies):valid[:,j]&=~(actions[:,:j]==actions[:,[j]]).any(1)
    assert np.all((abs(diff)<.0001)|valid|(actions!=parent)),np.abs(diff[actions==parent]).max()
    valid&=np.abs(diff)>.006
    y=np.zeros((n//copies,copies,8),'f')
    y[:,:,0]=actions;y[:,:,1]=parent
    y[:,:,3]=np.sign(diff)*np.minimum(2.4,.15+np.log1p(np.abs(diff)/.14))
    old=out[0,:,12:14].reshape(-1,copies,2)
    prior=old-old[:,[0]]
    y[:,:,5]=np.where(actions%16==parent%16,prior[:,:,1],prior[:,:,0])
    y[:,:,6]=np.minimum(1.25,3/np.maximum(valid.sum(1,keepdims=True),1))
    y[:,:,7]=2.
    idx=np.flatnonzero(valid).astype('i')
    if learn and len(idx)>=9:
        net.learn(idx,y[valid].copy(),rate*cfg.ranklr,cfg.eta,0.,0.,0.,cfg.clip,cfg.norm,False)
    return len(idx),[int(valid.sum()),int((valid&(diff>0)).sum()),int((primary[:,1:]>primary[:,[0]]).sum()),round(float((primary.max(1)-primary[:,0]).mean()),4)]
def actor(net,batch,cut,seed,greedy=2,debug=False,matched=True,**kwargs):
    config,prefix,noise=batch
    return net.rollout(config,seed,greedy=greedy,debug=debug,cut=cut,prefix=prefix,match=noise if matched else None,**kwargs)
def train(cfg):
    budget(cfg.guard)
    assert cfg.n%cfg.copies==cfg.n%cfg.twins==0
    start=time.time();rng=np.random.default_rng(cfg.seed)
    mem=Replay(cfg.m,cfg.base,cfg.rounds)
    print(cfg.name,'peers',len(mem.tags),'games',len(mem.traj),'original',mem.base.mean(),flush=True)
    dest=HOME/'nets'/cfg.name;dest.mkdir(exist_ok=True)
    assert not (dest/'current.json').is_file()
    k,board,g=layout(public()[cfg.m]);initial=ft.parameters(cfg)
    net=Trainer(cfg.n,cfg.mb,initial,not cfg.fp32)
    geo=road.encode(k,mix.local(k,g))
    net.geo.set(geo)
    net.peers.set(np.stack([mix.vector(key,board,cfg.m)for key in mem.tags]))
    files=['backmake30.py','backroll30.cu','backtrain30.py','backgpu30.py','orderedroll30.cu','swiftgraph30.py','cuda30.py','transitgrad30.cu','transit30.h','transitmap30.py','mingle30.py','mingle30.h','fasttransittrain30.py','strait30.h','junction30.h','junctionscene30.h','wake30.h','odyssey30.h','realcross30.py']
    first=dict(m=cfg.m,peers=mem.sigs,source=mem.hashes,program=memo([P/x for x in files]),initial=sha(HOME/'nets'/cfg.load/f'net{cfg.at}.npz'),config=vars(cfg))
    checkpoints={};log=[];evaluated=[];steps=0;freq=cfg.freq
    probe=np.random.default_rng(515175)
    test=mem.sample(probe,21,cfg.n,1,False)
    stats=mem.grades[test]
    print('device',gpu.memory(),'N',cfg.n,'targets',np.bincount(stats),flush=True)
    for cut in (21,98,211,345):
        sub=mem.sample(probe,cut,cfg.n,1,False)
        out,tr,u=actor(net,mem.batch(sub),cut,1337,debug=True)
        real=mem.traj[sub,cut,:6].copy()
        if geo[347]:real[:,[4,5]]=real[:,[5,4]]
        assert np.array_equal(real,tr[0,:,:6]),(cut,np.where((tr[0,:,:6]!=real).any(1)))
        assert (out[0,:,14]==cut).all()and(out[-1,:,14]==399).all()
        assert np.all(u[:,:,1]==mem.rand[sub,cut:].T)
    print('prefix reconstruction',cfg.n*4,flush=True)
    def evaluate(t):
        nonlocal steps
        data=actor(net,mem.batch(test),21,515249)
        y=data[:,:,4].sum(0)+mem.y[test,:21].sum(1)
        split=[[round(float(np.mean(y[stats==j])),4),int((y[stats==j]==0).sum()),int((y-mem.base[test])[stats==j].sum())]for j in np.unique(stats)]
        sec=round(time.time()-start,2)
        evaluated.append(dict(step=t,mean=float(y.mean()),delta=int((y-mem.base[test]).sum()),zero=int((y==0).sum()),split=split,seconds=sec))
        print(cfg.name,t,'control',round(float(mem.base[test].mean()),4),'new',round(float(y.mean()),4),'diff',int((y-mem.base[test]).sum()),'zero',int((y==0).sum()),split,'elapsed',sec,flush=True)
        f=dest/f'net{t}.npz';assert not f.exists()
        w=net.params()
        assert np.isfinite(w).all()
        np.savez_compressed(f,**model_split(w));checkpoints[str(t)]=sha(f)
        doc=dict(**first,checkpoints=checkpoints,training=log,validation=evaluated,seconds=sec,env_steps=steps)
        save(dest/'current.json',doc)
        if t==cfg.steps:save(dest/'done.json',doc)
    evaluate(0)
    for j in range(1,cfg.steps+1):
        if j%24==0:budget(cfg.reserve)
        paired=rng.random()<freq or (j==2 and cfg.steps<20)
        copies=cfg.copies if paired else (cfg.twins if rng.random()<cfg.shared else 1)
        if paired:
            cut=int(rng.integers(18,379))
        elif j<.18*cfg.steps and rng.random()<.37:
            cut=int(rng.choice([47,104,162,236,294]))
        else:cut=int(rng.choice([0,21,47,89,143,214,295],p=[.21,.47,.09,.09,.066,.05,.024]))
        idx=mem.sample(rng,cut,cfg.n,copies,True)
        batch=mem.batch(idx)
        matched=rng.random()<(cfg.identical if not paired else .69)
        if not matched:
            temp=rng.uniform(.8,1.24,cfg.n//copies).astype('f')
            batch[0][:,4]=np.repeat(temp,copies).view('i')
        rate=cfg.lr*(1-cfg.decay*j/cfg.steps)
        out=actor(net,batch,cut,int(rng.integers(1,1<<30)),greedy=2 if paired else 0,matched=matched,copies=copies,eta=cfg.eta,shape=cfg.shape,fork=paired)
        steps+=len(out)*cfg.n
        if paired:n,report=fullrank(net,out,cfg,rng,True,rate)
        else:n,report=ft.learn_batch(net,out,False,cfg,rng,0,copies,cfg.eta,rate,j%50==1)
        y=out[:,:,4].sum(0)+mem.y[idx,:cut].sum(1)
        log.append([j,cut,copies,n,int(y.sum()),int(mem.base[idx].sum()),int((y==0).sum()),int(matched),int(paired),report])
        assert np.isfinite(out).all()
        if j%cfg.save==0 or j==cfg.steps:evaluate(j)
    net.close()
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('m',type=int);ap.add_argument('name');ap.add_argument('--load',default='railwarm');ap.add_argument('--base',default='dory')
    ap.add_argument('--fp32',action='store_true')
    for key,x in dict(n=144,mb=4096,steps=9600,save=400,guard=3820,reserve=1980,rounds=2,at=2,seed=2819176,
            freq=.16,identical=.41,eta=1.046,shape=.59,lr=.000147,decay=.81,lam=.97,gamma=.997,
            epochs=2,forkweight=1.3,aux=.086,ent=.0116,value=.45,clip=.16,norm=.68,ranklr=.427,twins=3,copies=6,shared=.746).items():
        ap.add_argument('--'+key,type=type(x),default=x)
    train(ap.parse_args())


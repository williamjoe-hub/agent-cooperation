"""Probe response to unrelated model-free policies trained solely by shared self-play."""
from lab24 import *
import argparse
def target(n,m):
    tag,run,epoch=n.split('-')
    return D/'active'/tag/f'peer_{m}_{run}'/f'net{epoch}.npz'
class Actor:
    def __init__(self,m,n,seeds,i):
        from policy_lib import feature_tensor
        self.fn=feature_tensor;self.i=i
        self.rng=[np.random.default_rng(s)for s in seeds]
        w=target(n,m)
        meta=read(w.parent/'current.json')
        assert meta['checkpoints'][n.split('-')[-1]]==sha(w)
        with np.load(w,allow_pickle=False)as f:
            self.idx=f['idx'];self.scale=f['scale']
            self.x=tuple(f[k]for k in 'AaBbCc')
    def act_batch(self,obs):
        x=np.stack([self.fn(o,self.i).ravel()[self.idx]for o in obs])*self.scale
        A,a,B,b,C,d=self.x
        logits=(np.tanh(np.tanh(x@A+a)@B+b)@C+d)[:,:6]
        p=np.exp(logits-logits.max(1,keepdims=True)).astype(float)
        p/=p.sum(1,keepdims=True)
        return [int(rng.choice(6,p=x))for rng,x in zip(self.rng,p)]
def evaluate(job):
    src,m,names,tag,seed,batch=job
    sys.path.insert(0,str(src))
    from core import kitchen
    from dynamics import initial,encode,decode,step
    from submission import Agent,Episode
    import sense24,decide24 as de,pilot24 as pi,identify24 as identify,tray24
    model=identify.read(D/'identify24.npz')
    p=D/'react'/f'{tag}_{m}_6.bin'
    a=np.fromfile(p,'u8,u4,u4')
    assert sha(p)==read(p.with_suffix('.json'))['sha']
    books={6:(np.ascontiguousarray(a['f0']),a['f1'].astype('u1'),read(p.with_suffix('.json')).get('coding',6))}
    bank=sense24.load(D/'sense24.npz')
    old=getattr(Episode,'origin24',Episode.act)
    Episode.origin24=old
    def choose(e,obs):
        s,r=de.observe(e,obs,bank)
        if e.active or r.t<14:return s.sent(old(e,obs))
        if any(h==9 for _,h in s.previous[5]) and de.decision(e,s.previous,6,books,obs['remaining']) is None:
            u=tray24.choose(e,obs)
            if u is not None:return s.sent(u)
        return s.sent(pi.react(e,obs,old,books,6,m))
    Episode.act=choose
    assert Path(sys.modules['submission'].__file__).resolve().parent==src
    cm=public()[m]
    k=kitchen(initial(cm,99))
    agent=Agent(src)
    for name in names:
        dest=D/'scratchtest'/tag/f'{m}_{name}.json'
        if dest.exists():
            r=read(dest)
            assert r['weights']==sha(target(name,m)) and r['n']==batch and r['seed']==seed
            continue
        tic=time.perf_counter()
        scores=[];stats=[];times=[]
        for i in range(2):
            ss=[seed+7919*j+791*m for j in range(batch)]
            obs=[initial(cm,s)for s in ss]
            for o in obs[1::2]:o['players'].reverse()
            agent.reset([s+1+i for s in ss],i);b=Actor(m,name,[s+2-i for s in ss],1-i)
            z=[encode(k,o)for o in obs]
            counts=[0]*batch;sold=[[0]*10 for _ in ss]
            peak=elapsed=0
            for t in range(400):
                start=time.perf_counter();a=agent.act_batch(obs)
                span=time.perf_counter()-start
                elapsed+=span;peak=max(peak,span)
                vs=b.act_batch(obs)
                for j,(s,u,v)in enumerate(zip(z,a,vs)):
                    y,d=step(k,s,*((v,u)if i else(u,v)))
                    z[j]=y;counts[j]+=d;obs[j]=decode(k,y,t+1)
                    for p in range(2):
                        q=i^p
                        h=s[q+2]
                        if y[q+2]!=h:
                            sh=any(w==9 for f,w in y[5])
                            if h==9:sold[j][4*p+int(s[5]!=y[5]and sh)]+=1
                            if h==3 and s[5]==y[5]:sold[j][4*p+2]+=1
                            if y[q+2]==9:sold[j][4*p+3]+=1
                    sold[j][8]+=any(w==9 for f,w in y[5])
                    sold[j][9]+=int(s[1-i]//4==y[1-i]//4)
            scores.append(counts);stats.append(sold);times.append((elapsed,peak))
        elapsed=time.perf_counter()-tic
        save(dest,dict(name=name,m=m,archive=tag,script=sha(__file__),weights=sha(target(name,m)),orders=scores,seed=seed,n=batch,stats=stats,time=times,elapsed=elapsed))
        print(tag,m,name,round(float(np.mean(scores)),3),'stats',np.sum(stats,(0,1)).tolist(),'seconds',round(elapsed,1),flush=True)
def report(tag):
    for m in range(10):
        rows=[]
        for p in sorted((D/'scratchtest'/tag).glob(f'{m}_*.json')):
            a=read(p);q=D/'scratchtest/base'/p.name
            if not q.exists():continue
            b=read(q)
            assert all(a[k]==b[k]for k in ('name','m','weights','n','seed'))
            rows.append(np.stack([b['orders'],a['orders']]))
        if rows:
            x,y=np.hstack([row.reshape(2,-1)for row in rows])
            print(m,len(x),round(float(x.mean()),4),round(float(y.mean()),4),round(float((y-x).mean()),4),int((x==0).sum()),int((y==0).sum()))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('tag');p.add_argument('maps',type=int,nargs='*');p.add_argument('--source')
    p.add_argument('--pool',default='scratch');p.add_argument('--runs',type=int,nargs='+',default=[0])
    p.add_argument('--epochs',nargs='+',type=int,default=[32,64,96]);p.add_argument('--seed',type=int,default=689142)
    p.add_argument('--jobs',type=int,default=1);p.add_argument('--n',type=int,default=6)
    c=p.parse_args()
    if c.maps:
        src=R/'base'if c.tag=='base' else R/'base'
        stamp=freeze(src)
        vault=D/'scratchtest'/c.tag/'source.json'
        if vault.exists():assert read(vault)['archive']==stamp
        save(vault,dict(archive=stamp,src=src.relative_to(R).as_posix()))
        names=[f'{c.pool}-{g}-{e}'for g in c.runs for e in c.epochs]
        jobs=[(src,m,names,c.tag,c.seed,c.n)for m in c.maps]
        if c.jobs==1:list(map(evaluate,jobs))
        else:
            with ProcessPoolExecutor(c.jobs)as pool:list(pool.map(evaluate,jobs))
        assert freeze(src)==stamp
    report(c.tag)


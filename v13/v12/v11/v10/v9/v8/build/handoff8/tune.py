"""Sweep a small set of pacing and placement hypotheses on development data."""
from trial import *
class Greedy:
    def __init__(self,name):self.style=name
    def reset(self,seeds,role):
        import numpy as np
        self.role=role;self.rng=[np.random.default_rng(s) for s in seeds]
    def act_batch(self,obs):
        from policy_lib import greedy
        return [greedy(o,self.role,r,self.style) for o,r in zip(obs,self.rng)]
def test(job):
    m,name,versions,side,n,seed=job
    bases=agent()
    assert n%2==0
    k=kitchen(initial(m,0))
    from relay8 import supply
    out=[]
    for role in (0,1):
        seeds=[seed+r for r in range(role if side=='feed' else 1-role,n,2)]
        obs=[initial(m,q) for q in seeds]
        if (side=='feed')!= (role==0):
            for o in obs:o['players'].reverse()
        partner=Neural() if name=='neural' else Greedy(name) if name in ('delivery','patient','balanced') else Partner(name)
        partner.reset([s+501+role*11001 for s in seeds]*len(versions),1-role)
        obs=obs*len(versions)
        bases.reset([0]*len(obs),role)
        a=[Episode(bases,o) for o in obs]
        zs=[encode(k,o) for o in obs]
        modes=[v for v in versions for _ in seeds]
        scores=[0]*len(zs)
        for t in range(400):
            acts=partner.act_batch(obs)
            for j,(y,x,z,ver) in enumerate(zip(acts,a,zs,modes)):
                if x.expected is None or x.active and x.expected==z:
                    u=x.act(obs[j])
                else:
                    x.active=False
                    if isinstance(ver,int):
                        import hybrid8
                        u=hybrid8.cue(x,z,400-t,ver)
                        if u is None:u=x.act(obs[j])
                    elif side=='feed':u=supply(k,z,role,400-t,ver)
                    else:
                        from serve8 import cook
                        u=cook(k,z,role,400-t,ver)
                nxt,r=step(k,z,*((y,u) if role else (u,y)))
                zs[j]=nxt;scores[j]+=r;obs[j]=decode(k,nxt,t+1)
        out.append(scores)
    return dict(map=m['id'],name=name,versions=versions,side=side,n=n,seed=seed,orders=[list(itertools.chain(*zip(*out)))[j*n:(j+1)*n] for j in range(len(versions))])
def start(file,ids,n,versions,side='feed',seed=872101,partners=('rush','team','neural')):
    now=time.perf_counter();rows=[]
    jobs=[(m,name,versions,side,n,seed+idx*1000) for idx,m in enumerate(maps(ids)) for name in partners]
    with get_context('spawn').Pool(3) as p:
        for r in p.imap_unordered(test,jobs):
            rows.append(r)
            (D/file).write_text(json.dumps(dict(rows=rows,time=time.perf_counter()-now)))
            print(r['map'],r['name'],[round(statistics.mean(ls),2) for ls in r['orders']],round(time.perf_counter()-now,1),flush=True)
if __name__=='__main__':
    if sys.argv[1]=='supply':
        start('s1.json',[2,8,87100,87101,87102,87103],6,[(3,2,1.2,2,.2,0),(3,2,1.2,1,.2,0),(3,0,1,2,.2,0),(3,0,1,1,.2,0),(3,1,1.7,2,.2,0),(3,0,.7,1,.2,2),(2,0,1,2,.2,10),(1,1,1,1,.4,10),(0,0,.9,1,.3,19)])
    else:
        import runs
        runs.sweep(sys.argv[1])



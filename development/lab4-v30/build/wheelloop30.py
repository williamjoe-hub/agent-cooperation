from wheelfleet30 import *
from wheelscore30 import *
import time
from wheel30 import Rider
from dynamics import step
from collections import Counter

def run(name,tick,items,guard,amount):
    budget(guard)
    p=model_read(HOME/'nets'/name/f'net{tick}.npz')
    weights=tuple(model_split(p).values())
    dll=host()
    bad=0;total=0;frames=0;elapsed=0.;jobs=Counter()
    for r in items:
        g,ids,noise,hz,b,ref=prefix(dll,'dev','dory+raftTest30+1_mangrove3600_1_14',r,14)
        k=tr.kitchen(tr.initial(dev.terrain(dev.getroster('dev',r)[0]),1819))
        select=np.linspace(0,len(ids)-1,amount,dtype='i')
        hz=hz[select].copy()
        ids=ids[select].copy()
        noise=noise[select].copy()
        n=len(ids)
        v=np.zeros((n,400,5),'i2')
        res=np.zeros((n,6),'i2')
        rc=dll.replay30(g.ctypes.data,n,ids.ctypes.data,noise.ctypes.data,hz.ctypes.data,p.ctypes.data,res.ctypes.data,-1,1,v.ctypes.data)
        assert rc>=0,rc
        for j in range(n):
            total+=1
            i,who,delay=map(int,ids[j])
            raw,other=map(int,hz[j,0,:2])
            z=((other,raw) if i else (raw,other))+(1,1,(23,23),())
            actor=Rider(k,i);count=0
            for t in range(400):
                action,b,option,target,completed=map(int,v[j,t])
                start=time.perf_counter()
                actor.observe(z,t)
                if t>=delay:
                    a=actor.act(weights,1)
                    elapsed+=time.perf_counter()-start;frames+=1
                    if a!=action or option!=actor.command:
                        if bad<5:print('different',r,i,t,a,action,option,actor.command)
                        bad+=1;break
                    jobs[option]+=1
                actor.last=action
                z,b0=step(k,z,*((b,action) if i else(action,b)))
                count+=b0
            else:assert count==res[j,0]
        print('layout',r,'cumulative games',total,'different',bad,flush=True)
    print('frames',frames,'microseconds',round(elapsed*1e6/max(1,frames),2),'options',dict(sorted(jobs.items())))
    assert bad<=max(1,total//50)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('name');p.add_argument('step',type=int);p.add_argument('--guard',type=int,default=2370)
    p.add_argument('--maps',nargs='+',type=int,default=[2,7,12,17,22,27,32,37])
    p.add_argument('--n',type=int,default=8)
    cfg=p.parse_args();run(cfg.name,cfg.step,cfg.maps,cfg.guard,cfg.n)


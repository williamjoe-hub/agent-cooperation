from galleygrid30 import *
from galley30 import Pilot
from dynamics import step
from collections import Counter

def run(name,tick,items,guard,amount):
    budget(guard)
    p=model_read(HOME/'nets'/name/f'net{tick}.npz')
    weights=tuple(model_split(p).values())
    dll=host()
    bad=0;total=0;frames=0;elapsed=0.;jobs=Counter()
    for r in items:
        g,ids,noise,hz,b,ref=prep(r,14,dll)
        k=proc.data('dev',r)[2]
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
            actor=Pilot(k,i);count=0
            for t in range(400):
                action,b,option,target,completed=map(int,v[j,t])
                start=time.perf_counter()
                actor.observe(z,t)
                if t>=delay:
                    a=actor.macro(weights)
                    elapsed+=time.perf_counter()-start;frames+=1
                    if a!=action or option!=actor.option or target!=actor.goal:
                        if bad<5:print('different',r,i,t,a,action,option,actor.option,target,actor.goal)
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
    p.add_argument('--maps',nargs='+',type=int,default=[0,1,10,11,15,16,20,21])
    p.add_argument('--n',type=int,default=8)
    cfg=p.parse_args();run(cfg.name,cfg.step,cfg.maps,cfg.guard,cfg.n)


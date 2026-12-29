"""Development diagnostic: cost per phase on synthetic bottlenecks."""
from lab24 import *
import cProfile,pstats,io,argparse
from core import kitchen
from dynamics import initial,encode,decode,step

def test(src,spec,n,other,i,profile):
    sys.path.insert(0,str(src))
    from submission import Agent
    a=Agent(src);seeds=list(range(88566800,88566800+n))
    b=Agent(src) if other=='self' else opponent(other,0,seeds,1-i)
    if other=='self':b.reset(seeds,1-i)
    a.reset(seeds,i)
    obs=[initial(spec,s)for s in seeds]
    for o in obs[1::2]:o['players'].reverse()
    k=kitchen(obs[0]);states=[encode(k,o)for o in obs]
    tic=time.perf_counter()
    total=np.zeros(n,'i');cost=[];records={}
    prof=cProfile.Profile()if profile else None
    for t in range(400):
        t0=time.perf_counter()
        if prof:prof.enable()
        aa=a.act_batch(obs)
        if prof:prof.disable()
        r=time.perf_counter()-t0
        cost.append(r)
        bb=b.act_batch(obs)
        for j,(z,u,v)in enumerate(zip(states,aa,bb)):
            p=step(k,z,*((v,u)if i else(u,v)))
            states[j]=p[0];total[j]+=p[1]
            obs[j]=decode(k,p[0],t+1)
        if t%50==49 or r>2.5:print(spec['id'],other,i,t,'a',round(r,3),'cost',round(sum(cost),2),'peak',round(max(cost),3),'wall',round(time.perf_counter()-tic,2),total.tolist(),flush=True)
        if prof and (t==399 or t==59 or r>8):
            f=io.StringIO()
            pstats.Stats(prof,stream=f).strip_dirs().sort_stats('tottime').print_stats(18).sort_stats('cumulative').print_stats(22)
            print(f.getvalue(),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('src');p.add_argument('family');p.add_argument('seed',type=int)
    p.add_argument('names',nargs='+');p.add_argument('--n',type=int,default=4)
    p.add_argument('--role',type=int,default=0);p.add_argument('--profile',action='store_true')
    a=p.parse_args()
    for other in a.names:test((R/a.src).resolve(),generate(a.family,a.seed),a.n,other,a.role,a.profile)


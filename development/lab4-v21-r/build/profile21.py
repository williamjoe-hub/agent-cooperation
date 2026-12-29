"""Profile a long kitchen selected by wall time. Record teammate time separately."""
from lab21 import *
def test():
    from core import kitchen
    from submission import Agent
    from dynamics import initial,decode,encode,step
    spec=generate('multiroom',5718827)
    seed=1583713+15*41
    n=2
    k=kitchen(initial(spec,0))
    a=Agent(R/'src')
    results=[]
    for i in (0,):
        b=peer('lagoon')
        seeds=[seed+j*1921 for j in range(n)]
        a.reset([s+1+i for s in seeds],i)
        b.reset([s+2-i for s in seeds],1-i)
        obs=[initial(spec,s)for s in seeds]
        for x in obs[1::2]:x['players'].reverse()
        world=[encode(k,x)for x in obs]
        scores=[0]*n
        us=[];they=[]
        import cProfile,pstats
        p=cProfile.Profile()
        for t in range(45):
            start=time.perf_counter()
            if t>=10:p.enable()
            u=a.act_batch(obs)
            p.disable()
            us.append(time.perf_counter()-start)
            start=time.perf_counter()
            v=b.act_batch(obs)
            they.append(time.perf_counter()-start)
            if i:u,v=v,u
            for j,x in enumerate(world):
                world[j],r=step(k,x,u[j],v[j])
                scores[j]+=r
                obs[j]=decode(k,world[j],t+1)
            if max(us[-1],they[-1])>1 or t%50==0:print(t,us[-1],they[-1],sum(us),sum(they),flush=True)
        pstats.Stats(p).strip_dirs().sort_stats('tottime').print_stats(12)
        pstats.Stats(p).strip_dirs().sort_stats('cumtime').print_stats(21)
if __name__=='__main__':test()
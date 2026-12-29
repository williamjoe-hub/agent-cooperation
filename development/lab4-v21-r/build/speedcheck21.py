"""Profile a long kitchen selected by wall time. Record teammate time separately."""
from lab21 import *
sys.path.insert(0,str(D/"perf"))
def test():
    from core import kitchen
    import cross;assert Path(cross.__file__).parent==D/'perf'
    from submission import Agent
    from dynamics import initial,decode,encode,step
    spec=generate('multiroom',5718827)
    seed=1583713+15*41
    n=16
    k=kitchen(initial(spec,0))
    a=Agent(R/'src')
    results=[]
    for i in (0,1):
        b=peer('lagoon')
        seeds=[seed+j*1921 for j in range(n)]
        a.reset([s+1+i for s in seeds],i)
        b.reset([s+2-i for s in seeds],1-i)
        obs=[initial(spec,s)for s in seeds]
        for x in obs[1::2]:x['players'].reverse()
        world=[encode(k,x)for x in obs]
        scores=[0]*n
        us=[];they=[]
        for t in range(400):
            start=time.perf_counter()
            u=a.act_batch(obs)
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
        results.append(dict(role=i,our_max=max(us),their_max=max(they),our_total=sum(us),their_total=sum(they),counts=scores,our_steps=us,partner_steps=they))
    save(R/'logs/speedcheck.json',dict(reference=freeze(R/'src'),patch=sha(D/'perf/cross.py'),map=spec,rows=results))
if __name__=='__main__':test()


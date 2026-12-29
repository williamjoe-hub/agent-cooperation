"""Run one cold, heterogeneous batch with one single-episode state per cook."""
from b26 import *
def test(label,n):
    assert not os.getenv('PACKED') and SRC==W.parent/'base'
    prefix=W/label
    tic=time.perf_counter();cpu=time.process_time()
    agent=submission.Agent(SRC)
    start=time.perf_counter()-tic
    roster=['live0-128','balanced','delivery','patient','pg_aurora_1','mate0-96','pg24_13','scratch-1-96']
    peers=np.arange(n)%len(roster)
    idx=[np.where(peers==j)[0].tolist() for j in range(len(roster))]
    k=kitchen(initial(public()[9],824))
    byrole=[]
    for i in (0,1):
        if available()<4200:guard(4200)
        seeds=[1749011055+1151*j+367*i for j in range(n)]
        obs=[initial(public()[9],s)for s in seeds]
        for o in obs[1::2]:o['players'].reverse()
        z=[encode(k,o)for o in obs];counts=np.zeros(n,int)
        other=[local26(q,9,[seeds[j]+2-i for j in part],1-i)for q,part in zip(roster,idx)]
        actor_cpu=[];wall=[]
        agent.reset([s+1+i for s in seeds],i)
        for t in range(400):
            if t%40==0 and available()<4200:guard(4200)
            a=time.perf_counter();b=time.process_time()
            u=agent.act_batch(obs)
            actor_cpu.append(time.process_time()-b);wall.append(time.perf_counter()-a)
            assert all(0<=c<=5 for c in u)
            v=[None]*n
            for actor,part in zip(other,idx):
                r=actor.act_batch([obs[j] for j in part])
                for j,w in zip(part,r):v[j]=w
            for j,(p,q)in enumerate(zip(u,v)):
                y,s=step(k,z[j],*((q,p) if i else(p,q)))
                z[j]=y;obs[j]=decode(k,y,t+1)
                counts[j]+=s
        row=dict(n=n,role=i,calls=400,mean_wall=float(np.mean(wall)),mean_cpu=float(np.mean(actor_cpu)),
             p95=float(np.percentile(wall,95)),max_wall=max(wall),max_step=int(np.argmax(wall)),over5=sum(t>5. for t in wall))
        byrole.append(row)
        print('batch',row,flush=True)
    result=dict(label='V25 reference',load=start,elapsed=time.perf_counter()-tic,cpu=time.process_time()-cpu,rows=byrole)
    save(prefix/'timing_reference.json',result)
    assert max(q['max_wall']for q in byrole)<5.
if __name__=='__main__':guard(4200);test(sys.argv[1],int(sys.argv[2]))


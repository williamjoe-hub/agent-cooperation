"""Self-play profiling on independent development layouts. Wrappers record, never choose actions."""
from spot29 import *
import collections
def profile(tag,m,n=16,seed=5217992,pool='dev',guard=3100):
    budget(guard)
    a,ref,src=init(tag)
    from dynamics import initial,encode,decode,step
    from core import kitchen
    import cadence24,packed25,selfanchor26,slope25,supply25
    ts=collections.defaultdict(list)
    instrumented=[]
    def track(obj,func,alias):
        if not hasattr(obj,func):return
        old=getattr(obj,func)
        def run(*x,**kw):
            now=time.perf_counter()
            ans=old(*x,**kw)
            diff=time.perf_counter()-now
            if diff>.0005:ts[alias].append(diff)
            return ans
        setattr(obj,func,run);instrumented.append((obj,func,old))
    for f in ('expand','prepare','solve','improve'):track(packed25.Factory,f,'matrix.'+f)
    for f in ('advance','connect','finish','bridge'):track(cadence24.Layout,f,'primary.'+f)
    for cls,who in ((cadence24,'cadence'),(slope25,'slope'),(supply25,'supply')):track(cls.Team,'pair',who)
    r=m;m=getroster(pool,m)[0];board=terrain(m)
    obs=[initial(board,seed+m*18793+j*5167)for j in range(n)]
    for ob in obs[1::2]:ob['players'].reverse()
    a.reset([j+13 for j in range(n)],0)
    k=kitchen(obs[0])
    orders=[0]*n;traces=[];start=time.perf_counter()
    profile=[];actions=[]
    for t in range(400):
        ts.clear();s=time.process_time();now=time.perf_counter()
        moves=a.act_batch(obs)
        dt=time.perf_counter()-now;cost=time.process_time()-s
        logs=dict((key,[len(x),round(sum(x),3)])for key,x in ts.items())
        profile.append((t,cost,dt,logs))
        if dt>.45:print('step',t,round(cost,3),round(dt,3),logs,flush=True)
        z=[encode(k,ob)for ob in obs];row=[]
        for i,e in enumerate(a.sessions):
            target=e.expected
            assert e.active and target is not None
            for u in range(6):
                y,p=step(k,z[i],moves[i],u)
                if y==target:break
            else:raise ValueError('internal desync')
            orders[i]+=p;obs[i]=decode(k,target,t+1)
            row.append(int(moves[i])*6+u)
        actions.append(row)
    print(r,m,tag,orders,'peak',round(max(u[1]for u in profile),3),'sum',round(sum(u[1]for u in profile),2),'elapsed',round(time.perf_counter()-start,2),flush=True)
    dst=WORK/'studies/spans';dst.mkdir(exist_ok=True)
    save(dst/f'{r}_{n}_{tag}.json',dict(archive=ref,profile=profile,orders=orders,actions=actions,seed=seed,n=n,map=board['map_hash']))
    for obj,func,old in reversed(instrumented):setattr(obj,func,old)
if __name__=='__main__':profile(sys.argv[1],*map(int,sys.argv[2:]))

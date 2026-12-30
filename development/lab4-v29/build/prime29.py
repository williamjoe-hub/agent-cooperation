"""Starting states for short-horizon policy training. Only training partner snapshots are used."""
from scheduletrain29 import *
import bench25
sys.path[:0]=[str(BASE/'src')]
from core import kitchen
from dynamics import initial,decode,encode,step
from submission import Agent
from track25 import Track
def simulate(agent,m,peer,rng,role,n,ticks):
    starts=list(map(int,rng.integers(111312,1000057231,size=n)))
    obs=[initial(public()[m],s)for s in starts]
    for j,o in enumerate(obs):
        if j%2:o['players'].reverse()
    peerSeeds=list(map(int,rng.integers(2546971,2**31-1,size=n)))
    partner=bench25.Local(peer,m,peerSeeds,1-role)
    agent.reset([q+3 for q in starts],role)
    k=kitchen(obs[0])
    logs=np.zeros((n,ticks,9),'i2')
    watches=[Track()for _ in starts]
    for t in range(ticks):
        before=list(map(lambda o:encode(k,o),obs))
        our=agent.act_batch(obs);their=partner.act_batch(obs)
        for j,(x,u,a)in enumerate(zip(before,our,their)):
            w=watches[j]
            w.observe(k,x,role,t)
            e=agent.sessions[j]
            logs[j,t]=x[0],x[1],u,a,int(e.active),min(w.bad),int(-max(w.ll)*20),int(w.strong(6)),int(w.other(5))
            w.last=u
            y,r=step(k,x,*((a,u)if role else(u,a)))
            assert r==0
            obs[j]=decode(k,y,t+1)
    return logs,starts,peerSeeds
def run(a):
    budget(a.guard)
    assert sha(BASE/'oj.zip')==GALE
    bench25.file=locate
    agent=Agent(BASE/'src')
    dest=BUILD/'schoolstarts';dest.mkdir(exist_ok=True)
    for m in a.maps:
        group=pool(m,a.group)
        peers=list(dict.fromkeys(group));ids={n:sha(locate(m,n))for n in peers}
        config=dict(group=a.group,seed=a.seed,n=a.n,steps=a.ticks,agent=GALE,peers=ids,code=sha(Path(__file__)))
        clock=time.perf_counter()
        for idx,name in enumerate(peers):
            file=dest/f'{m}-{name}.npz'
            if file.exists():
                assert rdpack(file)==config
                continue
            budget(2380)
            rng=np.random.default_rng(a.seed+173*m+idx*12397)
            frames,starts,seeds=zip(*(simulate(agent,m,name,rng,role,a.n,a.ticks)for role in (0,1)))
            np.savez_compressed(file,tr=np.stack(frames),starts=starts,peerSeeds=seeds,cfg=json.dumps(config))
            if idx%7==0 or idx+1==len(peers):print(m,idx+1,'/',len(peers),name,round(time.perf_counter()-clock,2),flush=True)
        save(dest/f'm{m}.json',dict(config=config,group=group,count=len(peers)*2*a.n,steps=len(peers)*2*a.n*a.ticks,
            elapsed=time.perf_counter()-clock,hashes={n:sha(dest/f'{m}-{n}.npz')for n in peers}))
def rdpack(file):return json.loads(str(np.load(file)['cfg']))
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('maps',nargs='+',type=int)
    for arg,d in dict(group='robust',n=16,ticks=18,guard=3070,seed=71953549).items():ap.add_argument('--'+arg,type=type(d),default=d)
    run(ap.parse_args())


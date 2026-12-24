from lab17 import *
from core import kitchen
from dynamics import step,encode,decode
from submission import Agent
from arena.engine import Engine
import cProfile,pstats
def run():
    summary=read(R/'logs/src-fresh.json')
    r=max(summary['rows'],key=lambda r:r['act_seconds'])
    spec=next(s for s in summary['maps']if s['id']==r['map'])
    assert r['role']==1
    obs=Engine(spec).reset(r)
    a=Agent(R/'src')
    a.reset(r['seeds1'][:2],1)
    b=peer(r['partner'])
    b.reset(r['seeds0'][:2],0)
    k=kitchen(obs[0])
    z=[encode(k,s)for s in obs]
    tcount=[0]*16
    obs=obs[:2]
    prof=cProfile.Profile()
    for t in range(400):
        prof.enable()
        x=a.act_batch(obs)
        prof.disable()
        y=b.act_batch(obs)
        for i in range(len(obs)):
            z[i],d=step(k,z[i],y[i],x[i])
            tcount[i]+=d
            obs[i]=decode(k,z[i],t+1)
    print(tcount,r['orders'])
    pstats.Stats(prof).strip_dirs().sort_stats('cumulative').print_stats(30)
    pstats.Stats(prof).strip_dirs().sort_stats('tottime').print_stats(16)
if __name__=='__main__':run()

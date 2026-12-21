"""Compare ring strategies against frozen development peers in compact simulation."""
from pathlib import Path
import sys,time,os,json
from concurrent.futures import ProcessPoolExecutor
for x in 'OPENBLAS_NUM_THREADS OMP_NUM_THREADS MKL_NUM_THREADS NUMEXPR_NUM_THREADS'.split(): os.environ[x]='1'
D=Path(__file__).resolve().parent
R=D.parents[1]
V=R/'v8' if (R/'v8').exists() else R.parent/'lab4-v8'
sys.path[:0]=[str(D),str(R/'src'),str(D.parent)]
from core import kitchen
from dynamics import initial,decode,step,encode
from submission import Agent
from responder import Responder
from arena.maps import generate
from lab9 import peer,public
import ring9
from gate import test
original=ring9.recommend
def layout(n):return public()[n]
def roll(job):
    idx,user,n,modes,seed,log=job
    spec=layout(idx);k=kitchen(initial(spec,0));assert k.ring
    agent=Agent(R/'src')
    team=peer(user)
    start=time.perf_counter()
    def runmode(mode):
        def hooked(self,z,rem):
            result=test(self,z,rem,mode,original)
            if result is not None:self.take9=getattr(self,'take9',0)+1
            return result
        ring9.recommend=hooked
        ix=[]; counts=[]; stats=[]; wall=0; peak=0
        for i in (0,1):
            j=1-i
            seeds=[seed+idx*100+l for l in range(n)]
            agent.reset([s+101+i for s in seeds],i)
            team.reset([s+101+j for s in seeds],j)
            obs=[initial(spec,s) for s in seeds]
            for o in obs[1::2]:o['players'].reverse()
            states=[encode(k,o) for o in obs]
            returns=[0]*n
            for t in range(400):
                t0=time.perf_counter()
                acts=agent.act_batch(obs)
                dt=time.perf_counter()-t0; wall+=dt;peak=max(peak,dt)
                if t in (30,80,150,300,399):
                    for s in agent.sessions:
                        a=s.response;g=a.generic
                        stats.append([i,t,round(min(a.scores)/max(1,a.acc),3),round(g.error,3),g.changes,g.moves,g.mode])
                mates=team.act_batch(obs)
                for l in range(n):
                    states[l],r=step(k,states[l],*((mates[l],acts[l]) if i else (acts[l],mates[l])))
                    returns[l]+=r
                    obs[l]=decode(k,states[l],t+1)
            ix += returns
            counts.extend([getattr(s.response,'take9',0) for s in agent.sessions])
        return dict(scores=ix,count=counts,wall=wall,peak=peak,stats=stats)
    rows={}
    for mode in modes:
        rows[str(mode)]=runmode(mode)
        total=sum(rows[str(mode)]['scores'])
        print(f'{idx:6} {user:8} {mode:3} {total:3} {total-sum(rows[str(modes[0])]["scores"]):+3} {sum(rows[str(mode)]["count"])//(2*n):3} {rows[str(mode)]["wall"]:4.2f} {round(time.perf_counter()-start,2)}',flush=True)
    out=dict(idx=idx,user=user,n=n,seed=seed,rows=rows,seconds=time.perf_counter()-start)
    with open(D/(log+'.jsonl'),'a') as stream:stream.write(json.dumps(out)+'\n')
    return out
def main():
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument('tag')
    p.add_argument('--ids',type=int,nargs='+',default=[4,6])
    p.add_argument('--gen',type=int,nargs=2)
    p.add_argument('--users',nargs='+',default=['team','neural','plain'])
    p.add_argument('--modes',type=int,nargs='+',default=[0,1,2])
    p.add_argument('--n',type=int,default=5)
    p.add_argument('--seed',type=int,default=147301011)
    p.add_argument('--workers',type=int,default=5)
    q=p.parse_args()
    if q.gen:q.ids=list(range(q.gen[0],sum(q.gen)))
    assert set(q.ids)<={4,6}
    assert q.workers<=5
    jobs=[(i,name,q.n,q.modes,q.seed,q.tag) for i in q.ids for name in q.users]
    (D/(q.tag+'.jsonl')).write_text('')
    with ProcessPoolExecutor(q.workers) as pool:r=list(pool.map(roll,jobs))
    out=dict(config=vars(q),rows=r)
    (D/(q.tag+'.json')).write_text(json.dumps(out,separators=(',',':')))
if __name__=='__main__':main()

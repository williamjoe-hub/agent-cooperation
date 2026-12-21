import sys
from pathlib import Path
E=Path(__file__).resolve().parent
sys.path.insert(0,str(E.parent))
from lab8 import *
sys.path.insert(0,str(R/'base'))
from dynamics import initial,encode,decode,step
from core import kitchen
from submission import Agent
from responder import Responder
import arc8
original=Responder.policy
def run(req):
    idx,name,n,modes,seed=req
    since=time.perf_counter()
    m=public()[idx]
    k=kitchen(initial(m,7))
    agent=Agent(R/'base')
    rows={}
    for mode in modes:
        def pol(a,z,t):
            b=original(a,z,t)
            c=arc8.act(a,z,t,b,mode)
            if c!=b:a.last=a.generic.last=c
            return c
        Responder.policy=pol
        ret=[]
        for i in [0,1]:
            b=peer(name)
            seeds=[seed+idx*100+j for j in range(n)]
            agent.reset([s+101+i for s in seeds],i)
            b.reset([s+102-i for s in seeds],1-i)
            obs=[initial(m,s) for s in seeds]
            for o in obs[1::2]:o['players'].reverse()
            states=[encode(k,o) for o in obs];tot=[0]*n
            for t in range(400):
                aa=agent.act_batch(obs)
                bb=b.act_batch(obs)
                if i:aa,bb=bb,aa
                for j in range(n):
                    states[j],r=step(k,states[j],aa[j],bb[j])
                    tot[j]+=r
                    obs[j]=decode(k,states[j],t+1)
            ret.extend(tot)
        rows[mode]=ret
        print(idx,name,mode,sum(ret),sum(ret)-sum(rows[0]),round(time.perf_counter()-since,1),flush=True)
    return dict(idx=idx,name=name,seed=seed,n=n,rows=rows)
if __name__=='__main__':
    tag,idx,n,seed,names,*modes=sys.argv[1:]
    jobs=[(int(i),nm,int(n),list(map(int,modes)),int(seed)) for i in idx.split(',') for nm in names.split(',')]
    with ProcessPoolExecutor(3) as pool:
        vals=list(pool.map(run,jobs))
    save(E/(tag+'.json'),vals)

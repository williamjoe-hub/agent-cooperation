from kit24 import *
from horizon24 import *
from pair22 import Team
import argparse
def probe(seed,width=1,again=False):
    q=generate('handoff',seed)
    k=kitchen(initial(q,0))
    b=G/f'lab4-v22/pair/cache/check-{seed}-handoff.json'
    bucket=D/'graphs'/f'basehand-{seed}.json'
    baseline=json.loads(b.read_text())['new']if b.exists()else json.loads(bucket.read_text())if bucket.exists()else []
    model=Supply(k)
    st=time.perf_counter()
    if again:
        plans=[model.plan(c,width)for c in k.bridge]
    else:plans=[model.plan(-1,width)]
    tm=time.perf_counter()-st
    new=[]
    run=not baseline
    for j in range(16):
        o=initial(q,seed+1000+j)
        if j%2:o['players'].reverse()
        z=encode(k,o)
        if run:
            team=Team(0)
            v=z;inc=0
            for t in range(400):
                a,b=team.pair(decode(k,v,t));v,d=step(k,v,a,b);inc+=d
            baseline.append(inc)
        score=0
        for (n,last),jobs in plans:
            if not jobs:continue
            path=model.project(z,jobs)
            gain=sum(r[3] for r in replay(k,z,path[:400]))
            score=max(score,gain)
        new.append(score)
    if run:bucket.write_text(json.dumps(baseline))
    delta=[x-y for x,y in zip(new,baseline)]
    print(seed,round(sum(baseline)/16,2),round(sum(new)/16,2),sum(max(0,i)for i in delta),sum(min(0,i)for i in delta),round(tm,3),flush=True)
if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('--seed',type=int,default=3174280);a.add_argument('--n',type=int,default=4)
    a.add_argument('--width',type=int,default=1);a.add_argument('--again',action='store_true')
    args=a.parse_args()
    for seed in range(args.seed,args.seed+args.n):probe(seed,args.width,args.again)

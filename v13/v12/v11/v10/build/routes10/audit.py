"""Verify all reachable starts affected by the extra route, then test the openings."""
from explore import *
from routes10 import improve
from dynamics import decode,encode
from coord import distance
from submission import Agent, Episode
sys.path.insert(1,str(D.parent))
from lab10 import panel
from concurrent.futures import ProcessPoolExecutor
import hashlib

def exhaustive():
    m=maps[9]
    o=initial(m,0)
    k=kitchen(o)
    key=tuple(map(tuple,o['objects']))
    bonus=load_library(D/'extra10.npz')[key]
    before=load_library(R/'base/skills.npz')[key]
    obs=[]
    for u in sorted(k.moves):
        for v in sorted(k.moves):
            if u//4==v//4:continue
            if not any(max(distance(k,p).get(w,999)for p,w in zip(goal,(u,v)))+ds[-1]<=400 for goal,ds,_ in bonus):continue
            z=(u,v,1,1,(23,23),())
            b=connect(k,z,before)
            x=improve(k,z,b,bonus)
            if b==x:continue
            t1=check((u,v),[6*a+c for a,c in b[:400]],k)
            t2=check((u,v),[6*a+c for a,c in x[:400]],k)
            assert len(t2)>len(t1)
            same=next(i for i,(a,c) in enumerate(zip(b,x)) if a!=c)
            obs.append([u,v,len(t1),len(t2),same])
    return obs

def one(job):
    start,name,i=job
    m=maps[9]
    o=initial(m,0)
    k=kitchen(o)
    key=tuple(map(tuple,o['objects']))
    bonus=load_library(D/'extra10.npz')[key]
    agent=Agent(R/'base')
    peer=panel(name)
    n=len(start)
    scores=[]
    for mode in (0,1):
        zs=[(u,v,1,1,(23,23),())for u,v,*_ in start]
        agent.reset([351118+q for q in range(n)],i)
        peer.reset([352118+q for q in range(n)],1-i)
        view=[decode(k,z,0) for z in zs]
        for j,z in enumerate(zs):
            ep=Episode(agent,view[j])
            if mode:ep.plan=improve(k,z,ep.plan,bonus)
            agent.sessions[j]=ep
        counts=[0]*n
        for t in range(400):
            a,b=agent.act_batch(view),peer.act_batch(view)
            if i:a,b=b,a
            for j in range(n):
                zs[j],r=step(k,zs[j],a[j],b[j])
                counts[j]+=r
                view[j]=decode(k,zs[j],t+1)
        scores.append(counts)
    print(name,i,sum(scores[1])-sum(scores[0]),flush=True)
    return dict(partner=name,role=i,orders=scores)

if __name__=='__main__':
    rows=exhaustive()
    print('checked',len(rows),'changes first action',sum(x[-1]==0 for x in rows),flush=True)
    (D/'affected.json').write_text(json.dumps(rows))
    seeds=random.Random(4091001).sample(rows,20)
    with ProcessPoolExecutor(3) as pool:
        trials=list(pool.map(one,[(seeds,n,i) for n in ('team','neural','direct','shared','balanced','plain') for i in (0,1)]))
    delta=sum(sum(x['orders'][1])-sum(x['orders'][0]) for x in trials)
    print('net',delta,flush=True)
    (D/'cross.json').write_text(json.dumps(dict(net=delta,starts=seeds,rows=trials)))

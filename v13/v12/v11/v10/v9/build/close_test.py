from lab9 import *
sys.path.insert(0,str(R/'base'))
from submission import Agent,Episode
from dynamics import initial,step,encode,decode
from core import kitchen
from closing9 import finish
from copy import deepcopy
import argparse
def one(job):
    m,idx,seed,n,c=job
    k=kitchen(initial(m,0))
    if k.feed or k.bridge:return None
    rows=[]
    for name in c.partners:
        for role in range(2):
            agent=Agent(R/'base')
            peer=devpeer(name)
            seeds=[seed+idx*300+2*j+role for j in range(n)]
            obs=[initial(m,j) for j in seeds]
            for j,x in enumerate(obs):
                if j%2:x['players'].reverse()
            z=[encode(k,x) for x in obs]
            agent.reset([s+201+role for s in seeds],role)
            peer.reset([s+202-role for s in seeds],1-role)
            for variant in range(5):
                if not variant:
                    start=0;counts=[0]*n
                else:
                    z,counts,sessions,peer=deepcopy(old,{id(k):k})
                    agent.sessions=sessions
                    start=370
                    obs=[decode(k,x,start) for x in z]
                for t in range(start,400):
                    if t==370 and not variant:old=deepcopy((z,counts,agent.sessions,peer),{id(k):k})
                    a=agent.act_batch(obs)
                    if variant:
                        for j,v in enumerate(z):
                            ep=agent.sessions[j]
                            if ep.active:continue
                            act=finish(k,v,role,400-t,variant)
                            if act is not None and act!=a[j]:
                                ep.response.reset_motion()
                                a[j]=act
                    b=peer.act_batch(obs)
                    if role:a,b=b,a
                    for j in range(n):
                        z[j],r=step(k,z[j],a[j],b[j])
                        counts[j]+=r
                        obs[j]=decode(k,z[j],t+1)
                rows.append(dict(map=m['id'],partner=name,role=role,mode=variant,seeds=seeds,orders=counts.copy()))
    print(idx,m['id'],[sum(sum(r['orders'])for r in rows if r['mode']==v) for v in range(5)],flush=True)
    return rows
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('name');p.add_argument('--partners',nargs='+',default=['team','neural','direct','plain'])
    p.add_argument('--seed',type=int,default=183027);p.add_argument('--gen',type=int,default=819034)
    p.add_argument('--n',type=int,default=3);p.add_argument('--workers',type=int,default=6)
    c=p.parse_args()
    maps=public()+[generate(f,s) for s in range(c.gen,c.gen+3) for f in FAMILIES if f!='handoff']
    with ProcessPoolExecutor(c.workers) as pool:rows=[x for y in pool.map(one,[(m,i,c.seed,c.n,c) for i,m in enumerate(maps)]) if y for x in y]
    save(D/(c.name+'.json'),dict(config=vars(c),rows=rows))
    print('sum',[sum(sum(r['orders'])for r in rows if r['mode']==v) for v in range(5)],flush=True)

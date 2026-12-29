"""Exact paired balanced stress run including all sessions after divergence."""
from baseline import D,FAM,maps,seeds,kitchen,choose,initial,encode,decode,step,generate,mem,avail
import numpy as np
import sys,time,hashlib,importlib,json
import submission,policy_lib
def run(module,role=0,j=27,stop=400):
    submission.Team=importlib.import_module(module).Team
    agent=submission.Agent(D.parent/'base')
    print('loaded',module,mem(),flush=True)
    m=6052991+1973*j
    spec=generate(('open','ring','bottleneck','multiroom')[j%4],m)
    ss=[9035707+299932*j+1999*v for v in range(16)]
    obs=[initial(spec,s)for s in ss]
    for o in obs[1::2]:o['players'].reverse()
    k=kitchen(obs[0]);zs=[encode(k,o)for o in obs]
    agent.reset([s+1+role for s in ss],role)
    rng=[np.random.default_rng(s+2-role)for s in ss]
    active=[];wall=[];cpu=[];acts=[];cnt=[0]*16
    for t in range(stop):
        w=time.perf_counter();c=time.process_time()
        a=agent.act_batch(obs)
        wall.append(time.perf_counter()-w);cpu.append(time.process_time()-c)
        n=sum(e.active for e in agent.sessions)
        active.append(n)
        if n or t<13 or t+1==stop or cpu[-1]>.2:
            print(t,'active',n,'wall',round(wall[-1],3),'cpu',round(cpu[-1],3),'mem',mem(),'avail',avail(),flush=True)
        b=[policy_lib.greedy(o,1-role,g,'balanced')for o,g in zip(obs,rng)]
        for i,(u,v)in enumerate(zip(a,b)):
            zs[i],d=step(k,zs[i],*((v,u)if role else (u,v)))
            cnt[i]+=d;acts.append(6*u+v)
        obs=[decode(k,z,t+1)for z in zs]
        if mem()[0]>1400 or avail()<1024:raise RuntimeError('memory pressure')
    info=dict(module=module,m=m,ss=ss,role=role,cpu=cpu,wall=wall,active=active,score=cnt,digest=hashlib.sha256(bytes(acts)).hexdigest(),mem=mem())
    print(module,m,role,'steps',stop,'mean',np.mean(cnt),'cpu',round(sum(cpu),3),round(max(cpu),3),'wall',round(sum(wall),3),round(max(wall),3),'digest',info['digest'],flush=True)
    (D/f'stress_{m}_{role}_{module}_{stop}.json').write_text(json.dumps(info))
if __name__=='__main__':run(sys.argv[1],*map(int,sys.argv[2:]))



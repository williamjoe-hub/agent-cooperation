from setup25 import *
import hashlib,copy
from old_public import lookup,plan
import submission
def compare(i,template,official=True):
    power()
    spec=PUBLIC[i];ss=[22141000+1009*i+29*v for v in range(16)]
    engine=None
    if official:
        from arena.engine import Engine
        engine=Engine(spec)
        obs=engine.reset(dict(env_seeds=ss,random_spawn=spec['source']=='generated',swap_starts=True))
    else:
        obs=[initial(spec,s)for s in ss]
        for o in obs[1::2]:o['players'].reverse()
    agents=[]
    for j in range(2):
        agent=copy.copy(template)
        agent.reset([s+j+1 for s in ss],j);agents.append(agent)
    k,libs=lookup(i)
    zs=[encode(k,o)for o in obs]
    paths=[plan(k,z,libs)for z in zs]
    scores=[0]*16;cost=[];hits=0
    digest=hashlib.sha256()
    for t in range(400):
        c=time.process_time()
        a,b=[w.act_batch(obs)for w in agents]
        cost.append(time.process_time()-c);digest.update(bytes(a+b))
        pred=[];r=[]
        for j,(x,y)in enumerate(zip(a,b)):
            wanted=(paths[j][t]if t<len(paths[j])else(4,4))
            hits+=int(wanted!=(x,y))
            z,d=step(k,zs[j],x,y)
            pred.append(z);r.append(d);scores[j]+=d
        if engine:
            obs,u,_=engine.step(a,b)
            assert u.tolist()==r,(i,t)
        else:obs=[decode(k,z,t+1)for z in pred]
        zs=[encode(k,o)for o in obs]
        assert pred==zs,(i,t)
    print('map',i,sum(scores)/16,'orders',scores,'diff',hits,'cpu',round(sum(cost),2),round(max(cost),2),'mem',mem(),'digest',digest.hexdigest(),flush=True)
    return hits
if __name__=='__main__':
    pin();print('base',check(),flush=True);generator()
    template=submission.Agent(BASE)
    for arg in sys.argv[1:]:
        compare(int(arg),template)
        clear()
        import jax
        jax.clear_caches();gc.collect()
        if mem()[2]>975:break

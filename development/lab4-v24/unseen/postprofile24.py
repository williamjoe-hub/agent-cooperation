"""Measure the unfamiliar branch in isolation after reproducing each opening.

The offline simulator replays only the active joint-policy prefix, which has
identical actions and observations before the first mismatch. All subsequent
observations and both policies are recomputed, including the first fallback.
"""
from bench import *
import json

def starts(j,n,role):
    m=layout(j)
    ss=[9035707+299932*j+1999*v for v in range(n)]
    obs=[initial(m,s)for s in ss]
    for o in obs[1::2]:o['players'].reverse()
    return obs,ss

def prefixes(j,n,role,name):
    p=DATA/f'{j}-{name}-{n}-{role}-starts.json'
    if p.exists():return json.loads(p.read_bytes())
    ref=trial(j,name,n,'team')
    if ref.exists():
        tr=read(ref)['traces'][role*n:(role+1)*n]
        return [[[row[6],row[7]] for row in seq if row[9]]for seq in tr]
    obs,ss=starts(j,n,role)
    install('v22')
    model=agent()
    out=[]
    for v,seed in enumerate(ss):
        o=obs[v]
        ally=peer(name)
        ally.reset([seed+2-role],1-role)
        model.reset([seed+1+role],role)
        z=None
        prefix=[]
        for t in range(400):
            a=model.act_batch([o])[0]
            e=model.sessions[0]
            if not e.active:break
            b=int(ally.act_batch([o])[0])
            if z is None:z=encode(e.k,o)
            prefix.append([a,b])
            z,_=step(e.k,z,*((b,a)if role else(a,b)))
            o=decode(e.k,z,t+1)
        out.append(prefix)
        if mem()[-1]>310:purge()
        if mem()[-1]>420 or free_virtual()<1100:raise MemoryError(mem())
    p.write_text(json.dumps(out),encoding='utf8')
    purge()
    return out

def profile(j,role,n,name,var):
    if name=='rule':name=RULES[j%3]
    schedules=prefixes(j,n,role,name)
    install(var)
    route=Episode.act
    def split(e,o):
        if e.active:
            if o['step']<len(e.prefix):return e.prefix[o['step']][0]
            e.active=False
            return e.original_act(o)
        return route(e,o)
    Episode.act=split
    expected=None
    if trial(j,name,n,var).exists():
        expected=read(trial(j,name,n,var))['traces'][role*n:(role+1)*n]
    model=agent()
    ally=peer(name)
    obs,ss=starts(j,n,role)
    ally.reset([s+2-role for s in ss],role^1)
    model.reset([s+1+role for s in ss],role)
    model.sessions=[Episode(model,o)for o in obs]
    for e,p in zip(model.sessions,schedules):e.prefix=p
    k=model.sessions[0].k
    zs=[encode(k,o)for o in obs]
    scores=[0]*n
    times=[]
    print('init',j,name,n,role,mem(),flush=True)
    for t in range(400):
        start=time.perf_counter()
        cpu=time.process_time()
        acts=model.act_batch(obs)
        tick=(time.perf_counter()-start,time.process_time()-cpu)
        times.append(tick)
        if t%20==0 or tick[0]>2:
            memory=mem()
            print('step',t,'cpu',round(tick[1],3),'memory',memory,flush=True)
            if memory[-1]>415 or free_virtual()<1100:raise MemoryError(memory)
        other=ally.act_batch(obs)
        for v,(a,b)in enumerate(zip(acts,other)):
            b=int(b)
            if t<len(schedules[v]):assert schedules[v][t]==[a,b]
            prev=zs[v]
            zs[v],r=step(k,prev,*((b,a)if role else(a,b)))
            if expected:
                e=model.sessions[v]
                payload=prev+(a,b,r,e.active,getattr(e,'used24',0))
                assert expected[v][t]==payload,(j,name,v,t,expected[v][t],payload)
            scores[v]+=r
            obs[v]=decode(k,zs[v],t+1)
    q=np.asarray(times)
    stats=dict(j=j,role=role,n=n,partner=name,variant=var,scores=scores,
        prefix_steps=list(map(len,schedules)),matched_reference=bool(expected),memory_MiB=mem(),
        totals=q.sum(0).tolist(),peaks=q.max(0).tolist(),peak_ticks=q.argmax(0).tolist(),
        interventions=[getattr(e,'used24',0)for e in model.sessions])
    print(json.dumps(stats),flush=True)
    (D/f'post-{var}-{j}-{role}-{n}.json').write_text(json.dumps(dict(summary=stats,frames=times)),encoding='utf8')
if __name__=='__main__':profile(*map(int,sys.argv[1:4]),*sys.argv[4:])

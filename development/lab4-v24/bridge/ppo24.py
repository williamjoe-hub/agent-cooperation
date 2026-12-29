"""Matched scratch PPO probes, both roles, alternating physical starts."""
from audit24 import *
from scratchbench24 import Actor,target
PANEL=R/'build/scratchtest'
def ppomap():
    return json.loads((R/'public-maps.json').read_bytes())[3] | dict(split='public')
def duel(peer,a,tag='base',n=6,seed=689142,controller=None):
    cm=ppomap();k=kitchen(initial(cm,99));logs=[];runs=[]
    path=D/f'cache/{tag}-ppo-{peer}-{n}-{seed}.json.gz'
    if path.exists():
        with gzip.open(path,'rt')as f:return json.load(f)
    if controller is not None:Episode.act=with_policy(controller)
    else:Episode.act=old
    tic=time.time()
    for i in range(2):
        ss=[seed+7919*j+791*3 for j in range(n)]
        obs=[initial(cm,s)for s in ss]
        for q in obs[1::2]:q['players'].reverse()
        a.reset([s+1+i for s in ss],i)
        b=Actor(3,peer,[s+2-i for s in ss],1-i)
        z=[encode(k,q)for q in obs]
        left=[(s[i]//4)%k.w<k.w//2 for s in z]
        counts=[0]*n;active=[0]*n;traces=[[]for _ in ss]
        for t in range(400):
            us=a.act_batch(obs);vs=b.act_batch(obs)
            for j,(s,u,v) in enumerate(zip(z,us,vs)):
                x,y=(v,u)if i else (u,v)
                on=a.sessions[j].active
                if on:active[j]=t+1
                traces[j].append(s+(int(x),int(y),int(on)))
                z[j],d=step(k,s,x,y)
                counts[j]+=d;obs[j]=decode(k,z[j],t+1)
        logs.extend(traces)
        runs.extend(dict(role=i,slot=j,left=left[j],active=active[j],score=counts[j]) for j in range(n))
    out=dict(m='3',map=cm,peer=peer,n=n,seed=seed,runs=runs,traces=logs,base=BASE)
    official=PANEL/tag/f'3_{peer}.json'
    if official.exists()and seed==689142 and n==6:
        reference=json.loads(official.read_bytes())
        assert [r['score']for r in runs]==sum(reference['orders'],[]),(peer,[r['score']for r in runs],reference['orders'])
    path.parent.mkdir(exist_ok=True)
    with gzip.open(path,'wt',compresslevel=1)as f:json.dump(out,f,default=int)
    print(tag,peer,sum(counts),round(time.time()-tic,2),flush=True)
    return out
if __name__=='__main__':
    import importlib
    tag=sys.argv[1]
    mod=None if tag=='base'else importlib.import_module(sys.argv[2])
    a=newagent()
    for rid in sys.argv[3].split(','):
        results=[]
        for e in sys.argv[4].split(','):
            p=(sys.argv[7] if len(sys.argv)>7 else 'scratch')+f'-{rid}-{e}'
            n=int(sys.argv[5])if len(sys.argv)>5 else 6
            seed=int(sys.argv[6])if len(sys.argv)>6 else 689142
            before=duel(p,a,'base',n,seed)
            if tag=='base':continue
            after=duel(p,a,tag,n,seed,mod)
            results.extend(dict(peer=p,old=r['score'],new=s['score'],left=r['left'])for r,s in zip(before['runs'],after['runs']))
        if results:print(tag,rid,summarize(results),flush=True)



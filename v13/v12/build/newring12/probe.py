"""Probe end-to-end local scores of ring variants."""
import sys, argparse, json, time, os
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
os.environ['OPENBLAS_NUM_THREADS']='1'
D=Path(__file__).resolve().parent
R=D.parents[1]
sys.path[:0]=[str(D.parent),str(R/'src')]
import lab12 as lib
sys.path[:0]=[str(D),str(R/'src')]
from core import kitchen
from submission import Agent
from dynamics import initial,decode,encode,step
import route12
def original(actor, state, remaining, prior):
    # Restore the development baseline when testing from the full release.
    if actor.unseen:return prior(actor,state,remaining)
    return prior(actor,state,remaining)
def play(c,s,name,mode):
    if mode==0:route12.recover=original
    elif mode<10:
        code=(D.parent/'drift12/route12.py').read_text()
        code=code.replace('actor.unseen or not k.ring or k.bridge or not 12 <= len(k.floor) <= 16','not actor.unseen or not k.ring or k.bridge')
        code=code.replace('>= 28','>= '+str({1:28,2:20,3:16,4:36}[mode]))
        ns={};exec(code,ns)
        route12.recover=ns['recover']
    else:
        import better12
        route12.recover=lambda *args:better12.recover(*args,mode=mode)
    spec=lib.generate('ring',s)
    a=Agent(R/'src')
    actor=lib.panel(name)
    seeds=[s*37+c.seed+i for i in range(c.n)]
    init=[initial(spec,x) for x in seeds]
    k=kitchen(init[0])
    assert k.ring and len(k.onions)==1
    result=[]
    tick=time.perf_counter()
    for j in (0,1):
        i=1-j
        a.reset([x+i for x in seeds],i)
        actor.reset([x+j for x in seeds],j)
        z=[encode(k,o) for o in init]
        count=[0]*c.n
        wait=[0]*c.n
        stalled=[0]*c.n
        length=[0]*c.n
        contribution=[0]*c.n
        repeats=[0]*c.n
        actions=[0]*c.n
        trace=[]
        for t in range(400):
            obs=[decode(k,v,t) for v in z]
            p=a.act_batch(obs)
            q=actor.act_batch(obs)
            for u,state in enumerate(z):
                v,n=step(k,state,*((q[u],p[u]) if i else(p[u],q[u])))
                if c.trace:trace.append([t,u,*state[0:4],state[4],state[5],p[u],q[u]])
                count[u]+=n
                wait[u]=0 if state[4]!=v[4] else wait[u]+1
                stalled[u]+= wait[u]>=24
                length[u]=max(length[u],wait[u])
                contribution[u]+= (state[j+2]==3 and v[j+2]==1 and state[4]!=v[4]) or (state[j+2]==5 and v[j+2]==9)
                repeats[u]+=v==state
                actions[u]+=state[j+2]!=v[j+2]
                z[u]=v
        result.append(dict(i=i,n=count,stalled=stalled,longest=length,contrib=contribution,repeats=repeats,changes=actions,trace=trace))
    return {'rows':result, 'wall':time.perf_counter()-tick}
def run(job):
    c,s,name=job
    data=[play(c,s,name,m)for m in c.modes]
    out={'map':s,'peer':name,'data':data}
    print(s,name,[sum(sum(v["n"])for v in r["rows"]) for r in data],[round(r['wall'],1)for r in data],flush=True)
    lib.save(D/f'{c.tag}-{s}-{name}.json',out)
    return out
def stats(tag,modes):
    import numpy as np
    data=[lib.read(f)for f in D.glob(tag+'-*.json')]
    if not data:return
    print(tag,len(data),modes)
    for key in ['all','peer','map']:
        for item in ['all'] if key=='all' else sorted({r[key] for r in data}):
            rows=[r for r in data if item=='all' or r[key]==item]
            def sums(name):return np.concatenate([np.array([sum([v[name]for v in r['rows']],[])for r in a['data']]) for a in rows],1)
            orders=sums('n')
            change=orders-orders[:1]
            print(item,orders.shape[1],orders.sum(1),change.sum(1),'wl',(change>0).sum(1),(change<0).sum(1),'stalls',sums('stalled').sum(1))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('tag')
    p.add_argument('--peers',nargs='+',default=['neural','drift','coop'])
    p.add_argument('--n',type=int,default=2)
    p.add_argument('--modes',nargs='+',type=int,default=[0,1,2])
    p.add_argument('--first',type=int,default=782401)
    p.add_argument('--count',type=int,default=5)
    p.add_argument('--seed',type=int,default=22579)
    p.add_argument('--workers',type=int,default=3)
    p.add_argument('--trace',action='store_true')
    p.add_argument('--stats',action='store_true')
    c=p.parse_args()
    if not c.stats:
        with ProcessPoolExecutor(c.workers)as pool:
            data=list(pool.map(run,[(c,s,name)for s in range(c.first,c.first+c.count)for name in c.peers]))
        lib.save(D/(c.tag+'.json'),dict(config=vars(c),results=data))
    stats(c.tag,c.modes)

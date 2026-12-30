"""Analyze the coordinated path, checking it against observed next states at every decision."""
from spot29 import *
from core import kitchen
from dynamics import initial,encode,step,decode

def test(agent,ref,src,m,idx,args):
    layout=terrain(m);g=layout['family'];name=args.tag
    out=WORK/'studies'/'joint'/args.pool/name/f'{idx}.json'
    info=dict(tag=ref,n=args.n,seed=args.seed,layout=layout['map_hash'])
    if out.is_file():
        assert read(out)['cfg']==info
        return
    budget(args.guard)
    begin=time.perf_counter()
    ob=[initial(layout,args.seed+m*18793+j*5167)for j in range(args.n)]
    for o in ob[1::2]:o['players'].reverse()
    k=kitchen(ob[0])
    agent.reset([31+j for j in range(args.n)],0)
    z=[encode(k,o)for o in ob]
    events=[[]for _ in ob]
    routes=[[]for _ in ob];snap=[];peak=0.
    for t in range(400):
        st=time.process_time()
        moves=agent.act_batch(ob)
        tm=time.process_time()-st
        peak=max(peak,tm)
        for j,(u,e)in enumerate(zip(moves,agent.sessions)):
            assert e.active and int(u) in range(6)
            y=e.expected
            for a in range(6):
                nxt,r=step(k,z[j],u,a)
                if nxt==y:break
            else:raise AssertionError((t,j,m,z[j],u,y))
            if r:events[j].extend([t+1]*r)
            routes[j].append(6*int(u)+a)
            z[j]=y;ob[j]=decode(k,z[j],t+1)
        if t in (2,8,13,20,31,45,70,110):
            snap.append([t,round(time.perf_counter()-begin,2),sum(int(bool(getattr(e.team,'future',None)))for e in agent.sessions)])
    elapsed=round(time.perf_counter()-begin,2)
    score=np.mean(list(map(len,events)))
    out.parent.mkdir(exist_ok=True,parents=True)
    save(out,dict(m=m,g=g,cfg=info,events=events,routes=routes,elapsed=elapsed,peak=peak,score=score,snap=snap))
    print(name,idx,m,g,round(score,4),list(map(len,events)),elapsed,round(peak,3),snap[-1][-1],flush=True)
    agent.sessions=[];retire(src)
if __name__=='__main__':
    pp=argparse.ArgumentParser()
    pp.add_argument('tag');pp.add_argument('--pool',default='dev')
    pp.add_argument('--n',type=int,default=8)
    pp.add_argument('--seed',type=int,default=5217992)
    pp.add_argument('--guard',type=int,default=3300)
    pp.add_argument('--mod',type=int,default=1);pp.add_argument('--offset',type=int,default=0)
    pp.add_argument('--family',nargs='+',type=int)
    pp.add_argument('--maps',nargs='+',type=int)
    a=pp.parse_args()
    budget(a.guard)
    ag,ref,src=init(a.tag)
    for ix in (a.maps or list(range(40)))[a.offset::a.mod]:
        m,_=getroster(a.pool,ix)
        if a.family and m%5 not in a.family:continue
        test(ag,ref,src,m,ix,a)


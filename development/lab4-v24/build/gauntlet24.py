"""Regression suite for the frozen archive on a separate set of development partners."""
from lab24 import *
import argparse
def trial(job):
    src,m,names,stamp,base,tag=job
    sys.path.insert(0,str(src))
    from core import kitchen
    from dynamics import initial,encode,decode,step
    from submission import Agent
    assert Path(sys.modules['submission'].__file__).resolve().parent==src
    cm=public()[m]
    k=kitchen(initial(cm,99))
    tic=time.perf_counter()
    agent=Agent(src)
    start=time.perf_counter()-tic
    for name in names:
        p=D/'records'/base/f'{m}_{name}.json'
        if not p.is_file():raise FileNotFoundError(p)
        ref=read(p)
        path=D/'bench'/tag/p.name
        if path.exists() and read(path)['archive']==stamp:continue
        assert ref['archive']==ANCHOR
        n=ref['n']
        seed=ref['seed']
        allgames=[];peak=0.;cost=0.
        for i in [0,1]:
            ss=[seed+10739*c+767*m for c in range(n)]
            obs=[initial(cm,s)for s in ss]
            for o in obs[1::2]:o['players'].reverse()
            agent.reset([s+1+i for s in ss],i)
            b=opponent(name,m,[s+2-i for s in ss],1-i)
            z=[encode(k,o) for o in obs]
            counts=[0]*n
            for t in range(400):
                start_a=time.perf_counter()
                acts=agent.act_batch(obs)
                sec=time.perf_counter()-start_a
                peak=max(peak,sec);cost+=sec
                assert len(acts)==n and all(type(u)==int and 0<=u<6 for u in acts)
                vs=b.act_batch(obs)
                for j,(s,u,v) in enumerate(zip(z,acts,vs)):
                    y,d=step(k,s,*((v,u)if i else(u,v)))
                    z[j]=y;counts[j]+=d;obs[j]=decode(k,y,t+1)
            allgames.append(counts)
        delta=int(np.sum(allgames)-np.sum(ref['orders']))
        save(path,dict(name=name,m=m,archive=stamp,script=sha(__file__),base=ANCHOR,ref=ref['orders'],orders=allgames,seed=seed,n=n,mode=tag,who=ref['group'],delta=delta,peak=peak,initial=start,time=cost))
        print(tag,m,name,'delta',delta,'n',2*n,'sec',round(cost,2),'peak',round(peak,3),flush=True)
def summary(tag):
    from collections import defaultdict
    data=defaultdict(list);peak=tot=0
    for p in sorted((D/'bench'/tag).glob('*.json')):
        v=read(p);a=np.array(v['ref']);b=np.array(v['orders'])
        peak=max(peak,v['peak']);tot=max(tot,v['time'])
        data[(v['m'],v['who'])].append(np.array([a,b]).reshape(2,-1))
    for k,v in sorted(data.items()):
        a,b=np.hstack(v);d=b-a
        print(*k,'n',len(a),a.sum(),b.sum(),round(float(d.mean()),4),'zeros',int((a==0).sum()),int((b==0).sum()))
    print('max batch',peak,'max both',tot,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('tag');p.add_argument('maps',type=int,nargs='*');p.add_argument('--source')
    p.add_argument('--groups',nargs='*');p.add_argument('--base',default='outside');p.add_argument('--jobs',type=int,default=1)
    c=p.parse_args()
    if c.maps:
        src=R/(c.source if c.source else 'candidates/'+c.tag)/'src'
        stamp=freeze(src)
        assert read(src.parent/'logs/integration.json')['archive']==stamp
        todo=[]
        for m in c.maps:
            people=[read(p)['name']for p in sorted((D/'records'/c.base).glob(f'{m}_*.json'))if not c.groups or read(p)['group']in c.groups]
            assert len(people)==sum(dict(bc=9,rule=3,pg=2)[x]for x in c.groups or ['bc','rule','pg']) if c.base=='outside' else len(people)>0
            todo.append((src,m,people,stamp,c.base,c.tag))
        if c.jobs==1:list(map(trial,todo))
        else:
            with ProcessPoolExecutor(c.jobs)as pool:list(pool.map(trial,todo))
        assert freeze(src)==stamp
    summary(c.tag)


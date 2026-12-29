from pathlib import Path
import sys,json,time,pickle
D=Path(__file__).resolve().parent
S=D.parent/'base'
P20=D.parent/'v20' if (D.parent/'v20').is_dir() else D.parents[1]/'lab4-v20-r'
sys.path.insert(0,str(P20/'build'))
from lab20 import peer,generate,np
sys.path.insert(0,str(S));sys.path.insert(0,str(D))
from dynamics import initial,encode,decode,step
from submission import Agent,Episode
from core import kitchen
from concurrent.futures import ProcessPoolExecutor
assert Path(sys.modules['submission'].__file__).resolve().parent==S
base=Episode.act
def act(e,o):
    if not Episode.real:e.active=False
    if not e.active and Episode.mode:
        import shift21
        return shift21.choose(e,o,base)
    return base(e,o)
Episode.act=act
fams=['multiroom','ring','bottleneck','open']
def run(job):
    global agent
    q,modes,start,n,real,tag,people=job
    if 'agent' not in globals():agent=Agent(S)
    who=people[(q//4+q)%len(people)]if len(people)>1 else people[0]
    f=fams[q%4];seed=3206100+start+q//4
    spec=generate(f,seed);k=kitchen(initial(spec,1));Episode.real=real
    rows=[];st=time.perf_counter()
    for mode in modes:
        Episode.mode=mode;data=[]
        for i in range(2):
            seeds=[seed+81334+q*319+j for j in range(n)]
            agent.reset([s+i+1 for s in seeds],i)
            b=peer(who);b.reset([s+2-i for s in seeds],1-i)
            obs=[initial(spec,s)for s in seeds]
            for o in obs[1::2]:o['players'].reverse()
            z=[encode(k,o)for o in obs];traces=[[]for o in obs];counts=[0]*n
            for t in range(400):
                a=agent.act_batch(obs);v=b.act_batch(obs)
                if i:a,v=v,a
                for j,x in enumerate(z):
                    y,r=step(k,x,a[j],v[j]);traces[j].append((x,a[j],v[j],r));counts[j]+=r
                    obs[j]=decode(k,y,t+1);z[j]=y
            data+=counts
            with open(D/f'tmp/{tag}-{q}-{i}-{mode}.pkl','wb')as out:pickle.dump(traces,out)
        rows.append(data)
    print(q,f,seed,who,[sum(a)for a in rows],round(time.perf_counter()-st,2),flush=True)
    return dict(q=q,f=f,seed=seed,who=who,rows=rows)
if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('tag');p.add_argument('modes',nargs='+',type=int);p.add_argument('--start',type=int,default=0);p.add_argument('--n',type=int,default=2);p.add_argument('--workers',type=int,default=3)
    p.add_argument('--real',action='store_true');p.add_argument('--size',type=int,default=40);p.add_argument('--people',nargs='+',default=['quartz','sienna','flint','pilot','lime','oak']);p.add_argument('--ids',type=int,nargs='+')
    c=p.parse_args();(D/'tmp').mkdir(exist_ok=True)
    jobs=[(q,c.modes,c.start,c.n,c.real,c.tag,c.people) for q in (c.ids or range(c.size))]
    with ProcessPoolExecutor(c.workers) as pool:rows=list(pool.map(run,jobs))
    (D/(c.tag+'.json')).write_text(json.dumps(dict(rows=rows,config=vars(c))),encoding='utf8')




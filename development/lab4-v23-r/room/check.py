"""Episode comparisons. V22S and all variants use the same dynamics and teammate RNG."""
import os,sys,time,gzip,json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
V22=HERE.parent/'v22' if (HERE.parent/'v22').is_dir() else ROOT/'lab4-v22'
V21=V22/'v21' if (V22/'v21').is_dir() else ROOT/'lab4-v21-r'
sys.path.insert(0,str(V21/'build'))
from lab21 import peer,generate
SRC=V22/'release/src'
sys.path[:0]=[str(HERE),str(SRC)]
from submission import Agent,Episode
from core import kitchen
from dynamics import initial,decode,step,encode
from work13 import area
assert Path(sys.modules['submission'].__file__).parent==SRC
def run(job):
    fam,seed,who,num,modes,sub=job
    m=generate(fam,seed)
    start=time.perf_counter()
    k=kitchen(initial(m,0))
    ally=peer(who)
    agent=Agent(SRC)
    old=Episode.act
    def wrapper(self,obs):
        if not self.active and self.response.unseen and not self.k.bridge:
            return terrain22.choose(self,obs,old)
        return old(self,obs)
    out={}
    for mode in modes:
        path=HERE/'cache'/f'{sub}_{fam}_{seed}_{who}_{num}_{mode}.json.gz'
        path.parent.mkdir(exist_ok=True)
        if path.exists():
            with gzip.open(path,'rt')as fd:data=json.load(fd)
            out[mode]=[r['score'] for r in data['runs']]
            continue
        if mode:
            import room23 as terrain22
            terrain22.MODE=mode
            Episode.act=wrapper
        else: Episode.act=old
        data=dict(fam=fam,seed=seed,who=who,num=num,mode=mode,map=m,zone=area(k),runs=[])
        for role in (0,1):
            seeds=[seed*113+ix*97 for ix in range(num)]
            agent.reset([s+role+1 for s in seeds],role)
            ally.reset([s+2-role for s in seeds],1-role)
            obs=[initial(m,s)for s in seeds]
            for o in obs[1::2]:o['players'].reverse()
            world=[encode(k,o)for o in obs]
            traces=[[] for _ in obs];counts=[0]*num
            for t in range(400):
                a,b=agent.act_batch(obs),ally.act_batch(obs)
                if role:a,b=b,a
                for j,z in enumerate(world):
                    world[j],r=step(k,z,a[j],b[j])
                    traces[j].append(z+(int(a[j]),int(b[j]),r,int(agent.sessions[j].active)))
                    counts[j]+=r
                    obs[j]=decode(k,world[j],t+1)
            data['runs'].extend([dict(trace=traces[j],role=role,score=counts[j])for j in range(num)])
        with gzip.open(path,'wt',compresslevel=1)as fd:json.dump(data,fd,default=int,separators=(',',':'))
        out[mode]=[r['score'] for r in data['runs']]
    Episode.act=old
    print(fam,seed,who,area(k),[sum(out[v])for v in modes],round(time.perf_counter()-start,1),flush=True)
    return dict(fam=fam,seed=seed,who=who,zone=area(k),x=[out[v] for v in modes])
def jobs(s,modes):
    if s=='tips':
        import room23
        pool=['fjord','oak','lime','drift','porter','flint','sienna','lilac','pine','sky','sous','clay','lagoon','indigo','jasper','tide']
        seeds=[]
        for seed in range(4932820,4933020):
            data=generate('multiroom',seed)
            k=kitchen(initial(data,1))
            adj,ways=room23.topology(k)
            if any(len(v)==1 and len(v[0][0])>=4 and any(k.dist[p][4*c]<=3 for p in k.pots+k.plates+k.onions+k.goals)for c,v in ways.items()):
                seeds.append(seed)
                if len(seeds)==12:break
        return [('multiroom',seed,pool[i],2,modes,s) for i,seed in enumerate(seeds)]
    if s in ['q','x']:
        start=2058734+['q','x','y','z'].index(s)*850
        others=['lagoon','drift','porter','lime','sous','apricot','tide','jasper','quartz','indigo','pine','oak','peach','scout','glow','sky']
        return [(f,start+i,others[(i+3*j+5*['q','x','y','z'].index(s))%16],2,modes,s) for j,f in enumerate(('multiroom','bottleneck')) for i in range(16 if j==0 else 8)]
    raise ValueError(s)
if __name__=='__main__':
    s=sys.argv[1]
    modes=list(map(int,sys.argv[2:]))
    with ProcessPoolExecutor(2)as pool:res=list(pool.map(run,jobs(s,modes)))
    for zone in ['all','multiroom','bottleneck','ring']:
        rr=[r['x']for r in res if zone=='all'or r['fam']==zone]
        if not rr:continue
        a=np.concatenate(rr,axis=1);print(zone,a.shape[1],a.sum(1),(a==0).sum(1),(a>a[:1]).sum(1),(a<a[:1]).sum(1))
    (HERE/(s+'-'+'-'.join(map(str,modes))+'.json')).write_text(json.dumps(res))


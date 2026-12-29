"""Restrict full simulation to pairs whose reference trajectory activates the controller."""
from bench import *
from types import SimpleNamespace as NS
import terrain22 as candidate
import ablation22
terrain22=candidate

def trigger(k,r):
    s=NS(k=k,role=r['role'],response=NS(reset_motion=lambda:None,generic=NS()),exchange=[])
    for t,z in enumerate(r['trace']):
        if t==0 or r['trace'][t-1][-1]:continue
        state=tuple(z[:4])+(tuple(z[4]),tuple(map(tuple,z[5])))
        a=z[6+r['role']]
        obs=decode(k,state,t)
        b=terrain22.choose(s,obs,lambda e,o:a)
        if getattr(getattr(s,'terrain22',None),'x',0)>0 or b!=a:return t
    return 400

def selective(job):
    global terrain22
    fam,seed,who,num,modes,sub=job
    m=generate(fam,seed)
    start=time.perf_counter()
    k=kitchen(initial(m,0));old=Episode.act
    path=HERE/'cache'/f'{sub}_{fam}_{seed}_{who}_{num}_0.json.gz'
    with gzip.open(path,'rt')as fd:data=json.load(fd)
    out={0:[r['score']for r in data['runs']]}
    triggers={}
    for mode in modes:
        if mode==0:continue
        terrain22=candidate if mode==13 else ablation22
        terrain22.MODE=mode
        ts=triggers[mode]=[trigger(k,r)for r in data['runs']]
        scores=out[mode]=out[0].copy()
        if min(ts)>=400:continue
        def wrapper(self,obs):
            if not self.active and self.response.unseen and not self.k.bridge:
                return terrain22.choose(self,obs,old)
            return old(self,obs)
        Episode.act=wrapper
        global AG
        if AG is None:AG=Agent(SRC)
        agent=AG
        ally=peer(who)
        for role in (0,1):
            selected=[j for j in range(num)if ts[role*num+j]<400]
            if not selected:continue
            seeds=[seed*113+j*97 for j in range(num)]
            agent.reset([seeds[j]+role+1 for j in selected],role)
            ally.reset([s+2-role for s in seeds],1-role)
            obs=[initial(m,s)for s in seeds]
            for o in obs[1::2]:o['players'].reverse()
            world=[encode(k,o)for o in obs]
            for j in selected:scores[j+role*num]=0
            for t in range(400):
                aa=agent.act_batch([obs[j]for j in selected])
                b=ally.act_batch(obs)
                for l,j in enumerate(selected):
                    a=aa[l]
                    ix=role*num+j
                    if t<ts[ix]:
                        z=data['runs'][ix]['trace'][t]
                        assert (a,b[j])==(z[6+role],z[7-role]),(seed,ix,t)
                    world[j],inc=step(k,world[j],*((b[j],a)if role else(a,b[j])))
                    scores[ix]+=inc
                    obs[j]=decode(k,world[j],t+1)
    Episode.act=old
    print(fam,seed,who,[sum(out[v])for v in modes],round(time.perf_counter()-start,1),flush=True)
    return dict(fam=fam,seed=seed,who=who,zone=area(k),x=[out[v] for v in modes],triggers=triggers)
AG=None
if __name__=='__main__':
    s=sys.argv[1];modes=list(map(int,sys.argv[2:]))
    with ProcessPoolExecutor(4)as pool:res=list(pool.map(selective,jobs(s,modes)))
    for zone in ['all','multiroom','bottleneck','ring']:
        rr=[r['x']for r in res if zone=='all'or r['fam']==zone]
        if not rr:continue
        a=np.concatenate(rr,axis=1);print(zone,a.shape[1],a.sum(1),(a==0).sum(1),(a>a[:1]).sum(1),(a<a[:1]).sum(1))
    (HERE/(s+'-'+'-'.join(map(str,modes))+'.json')).write_text(json.dumps(res))


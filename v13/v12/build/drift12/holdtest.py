"""Paired, preselected start support for an independent distribution check."""
from hold12 import p,D,fixed,BOARDS,sys
import json,time
np=p.np
def starts(m,k,spec,n):
    from dynamics import encode,initial
    def setup(seed,idx):
        o=initial(spec,seed)
        if idx%2:o['players'].reverse()
        return o,encode(k,o)[:2]
    banned={setup(4011191+m*100+j,j)[1]for j in range(12)}
    posed=set()
    seeds=[]
    obs=[]
    for j in range(10000):
        s=98670124+m*100000+7*j
        o,z=setup(s,len(obs))
        if z in banned or z in posed:continue
        seeds.append(s)
        obs.append(o)
        posed.add(z)
        if len(obs)==n:break
    assert len(seeds)==len(posed)==n and not (banned & posed)
    return seeds,obs
def play(job):
    v,m=job
    p.enter(v)
    from core import kitchen
    from submission import Agent
    from dynamics import encode,initial,step,decode
    assert p.Path(sys.modules['submission'].__file__).resolve().parent==p.TAGS[v]
    spec=p.maps()[m]
    k=kitchen(initial(spec,0))
    a=Agent(p.TAGS[v])
    n=16
    out=[]
    start=time.perf_counter()
    for i in (0,1):
        seeds,obs=starts(m,k,spec,n)
        z=[encode(k,o)for o in obs]
        poses=[u[:2]for u in z]
        a.reset([s+1+i for s in seeds],i)
        b=fixed.Fixed('adjusted',m,[s+2-i for s in seeds],1-i)
        count=[0]*n;stall=[0]*n;served=[0]*n
        for t in range(400):
            us=a.act_batch(obs);other=b.act_batch(obs)
            if i:us,other=other,us
            for j in range(n):
                state=z[j];z[j],r=step(k,state,us[j],other[j])
                count[j]+=r
                if state[3-i]==9 and r:served[j]+=1
                if z[j]==state:stall[j]+=1
                obs[j]=decode(k,z[j],t+1)
        out.append(dict(role=i,orders=count,exact_repeats=stall,peer_deliveries=served))
    r=dict(v=v,idx=m,map=spec['id'],peer=p.sha(D/f'rl{m}.npz'),seeds=seeds,poses=poses,rows=out)
    print(v,m,spec['id'],[sum(x['orders'])for x in out],round(time.perf_counter()-start,2),flush=True)
    p.save(D/f'v{v}_{m}.json',r)
    return r
def summary(a,b):
    def extract(x,field):
        return np.array([[r[field]for r in m['rows']]for m in x])
    for ma,mb in zip(a,b):
        assert all(ma[k]==mb[k]for k in ['idx','peer','poses','seeds'])
    scores=np.stack([extract(x,'orders')for x in [a,b]],axis=-1)
    stalls=np.stack([extract(x,'exact_repeats')for x in [a,b]],axis=-1)
    def compare(score,stall):
        d=score[...,1]-score[...,0]
        return dict(n=int(d.size),sums=score.reshape(-1,2).sum(0).tolist(),net=int(d.sum()),
                    wins=int((d>0).sum()),ties=int((d==0).sum()),losses=int((d<0).sum()),
                    exact_repeats=stall.reshape(-1,2).sum(0).tolist())
    result={'all':compare(scores,stalls)}
    for i,m in enumerate(a):result[m['map']]=compare(scores[i],stalls[i])
    for i in (0,1):result['role'+str(i)]=compare(scores[:,i],stalls[:,i])
    rng=np.random.default_rng(9836056)
    diff=(scores[...,1]-scores[...,0]).mean(1)
    boot=np.mean([rng.choice(row,size=(20000,len(row)),replace=True).mean(1) for row in diff],axis=0)
    result['per_game_diff']=float(diff.mean())
    result['within_map_boot95']=np.percentile(boot,[2.5,97.5]).tolist()
    for k,v in result.items():print(k,v)
    p.save(D/'summary.json',result)
def run(v):
    sig=p.source(v)
    if v==12:assert sig.startswith('5e65a6b4')
    if v==9:assert sig.startswith('d5bcfc18')
    with p.ProcessPoolExecutor(4) as pool:
        data=list(pool.map(play,[(v,m)for m in BOARDS]))
    assert p.source(v)==sig
    p.save(D/f'hold_v{v}.json',dict(script=p.sha(p.Path(__file__)),archive=sig,data=data))
    return data
if __name__=='__main__':
    versions=list(map(int,sys.argv[1:])) or [9,12]
    for v in versions:run(v)
    if 12 in versions:
        summary(*[json.loads((D/f'hold_v{v}.json').read_bytes())['data']for v in [9,12]])



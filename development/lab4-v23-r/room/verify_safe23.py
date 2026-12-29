"""Replay every case affected by the packaged strategy, from reset through 400 actions."""
from check import *
from functools import lru_cache
import room23_safe as room23,hashlib
@lru_cache(1)
def agent():return Agent(SRC)
original=Episode.act
def wrap(self,obs):
    if not self.active and self.response.unseen and not self.k.bridge:
        return room23.choose(self,obs,original)
    return original(self,obs)
Episode.act=wrap
def run_full(path):
    with gzip.open(path,'rt') as f:d=json.load(f)
    k=kitchen(initial(d['map'],0))
    out=[]
    for j,row in enumerate(d['runs']):
        i=row['role'];watch=room23.Monitor();start=None
        for t,z in enumerate(row['trace']):
            if not t or row['trace'][t-1][-1]:continue
            state=tuple(z[:4])+(tuple(z[4]),tuple(map(tuple,z[5])))
            watch.observe(k,state,i)
            if watch.proposal(k,state,i) is not None:
                start=t;break
            watch.last=z[6+i]
        if start is None:
            out.append((row['score'],row['score'],None));continue
        seed=d['seed']*113+j%d['num']*97
        a=agent();b=peer(d['who'])
        a.reset([seed+1+i],i);b.reset([seed+2-i],1-i)
        obs=initial(d['map'],seed)
        if (j%d['num'])%2:obs['players'].reverse()
        z=encode(k,obs)
        score=0
        for t,ref in enumerate(row['trace']):
            u,v=a.act_batch([obs])[0],b.act_batch([obs])[0]
            if t<start:assert (u,v)==(ref[6+i],ref[7-i])
            z,n=step(k,z,*((v,u)if i else(u,v)));score+=n
            obs=decode(k,z,t+1)
        out.append((row['score'],score,start))
        print(path.stem,j,start,row['score'],score,flush=True)
    return dict(name=path.stem,family=d['fam'],seed=d['seed'],partner=d['who'],scores=out)
def summarize(rows):
    a,b=np.array([z[:2] for x in rows for z in x['scores']]).T;d=b-a
    return dict(n=len(d),base=int(a.sum()),orders=int(b.sum()),delta=int(d.sum()),wins=int((d>0).sum()),losses=int((d<0).sum()),ties=int((d==0).sum()),zeros=[int((q==0).sum())for q in (a,b)])
if __name__=='__main__':
    tags=sys.argv[1:]or ['q','x','tips']
    tasks=[(tag,path)for tag in tags for path in sorted((HERE/'cache').glob(f'{tag}_*_*_*_*_0.json.gz'))]
    with ProcessPoolExecutor(2)as pool:results=list(pool.map(run_full,[path for _,path in tasks]))
    data={tag:dict(rows=[row for row,(name,path) in zip(results,tasks)if name==tag])for tag in tags}
    for k,d in data.items():
        d['totals']=summarize(d['rows'])
        print(k,d['totals'])
    data['totals']=summarize(results)
    data['source']=hashlib.sha256((HERE/'room23_safe.py').read_bytes()).hexdigest()
    print('all',data['totals'])
    (HERE/'verified_safe23.json').write_text(json.dumps(data,indent=1))


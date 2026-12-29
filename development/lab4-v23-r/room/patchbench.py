from check import *
import ablate23 as room23
from functools import lru_cache
@lru_cache(1)
def agent():return Agent(SRC)
def run1(job):
    path,modes=job
    with gzip.open(path,'rt')as fd:d=json.load(fd)
    m=d['map'];k=kitchen(initial(m,0))
    out=[]
    for j,x in enumerate(d['runs']):
        i=x['role'];seed=d['seed']*113+j%d['num']*97
        base=x['score'];row=[]
        for mode in modes:
            room23.MODE=mode
            if mode==0:row.append(base);continue
            class Session:pass
            e=Session();e.role=i;e.k=k
            class Fake:
                def reset_motion(self):pass
            e.response=Fake();e.response.generic=Fake();e.exchange=[]
            first=None;e.room23=room23.Monitor()
            for t,y in enumerate(x['trace']):
                if t==0 or x['trace'][t-1][-1]:continue
                z=tuple(y[:4])+(tuple(y[4]),tuple(map(tuple,y[5])))
                e.room23.observe(k,z,i)
                b=e.room23.proposal(k,z,i)
                if b is not None:first=t;break
                e.room23.last=y[6+i]
            if first is None:row.append(base);continue
            a=agent();a.reset([seed+1+i],i)
            b=peer(d['who']);b.reset([seed+2-i],1-i)
            obs=initial(m,seed)
            if j%d['num']%2:obs['players'].reverse()
            z=encode(k,obs)
            session=Episode(a,obs)
            score=0
            for t,y in enumerate(x['trace']):
                act=b.act_batch([obs])[0]
                if y[-1] and t<=first:u=y[6+i]
                elif session.active:
                    session.active=False
                    u=session.original_act(obs)
                else:u=room23.choose(session,obs,Episode.act)
                if t<first:assert u==y[6+i] and act==y[7-i],(t,first,path,j,u,act,y)
                z,n=step(k,z,*((act,u) if i else (u,act)))
                score+=n;obs=decode(k,z,t+1)
            row.append(score)
            print(path.stem,j,mode,first,base,score,flush=True)
        out.append(row)
    return [path.stem,out]
if __name__=='__main__':
    tag=sys.argv[1];modes=[int(i)for i in sys.argv[2:]]
    tasks=[(path,modes)for path in sorted(p for y in ([tag] if tag=="tips" else tag) for p in (HERE/'cache').glob(f'{y}_*_*_*_*_0.json.gz'))]
    with ProcessPoolExecutor(2) as pool:rows=list(pool.map(run1,tasks))
    a=np.concatenate([r[1]for r in rows]);d=a-a[:,:1]
    print(a.shape,a.sum(0),d.sum(0),(a==0).sum(0),(d>0).sum(0),(d<0).sum(0))
    (HERE/f'patch-{tag}-{modes}.json').write_text(json.dumps(rows))


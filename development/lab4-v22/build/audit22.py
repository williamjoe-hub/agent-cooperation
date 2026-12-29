"""Re-evaluate the 816 stress episodes and train a fresh challenge on the three revised boards."""
from checkpg22 import *
F=R/'revised'
ph.TAGS[23]=F/'src'
def folder(g):
    return OUT if not g else OUT/f'trial{g}'
def challenge(j):
    m,g=j
    path=folder(g)
    path.mkdir(exist_ok=True)
    fixed.D=adjust.D=path
    fixed.train(m,2341872+g*1849)
    adjust.fit(m,5512634+g*8343)
    return sha(path/f'rl{m}.npz')
def test(job):
    v,m,g,seed,n=job
    fixed.D=folder(g)
    out=ph.run((v,m,'adjusted',n,seed))
    out['trial']=g
    out['weights']=sha(fixed.D/f'rl{m}.npz')
    return out
def stats(a,b):
    assert len(a)==len(b)
    data={}
    for x,y in zip(a,b,strict=True):
        for field in ('idx','seed','peer','n'):assert x[field]==y[field]
        if 'weights'in x:assert x['weights']==y['weights']
        for key in ['all',str(x['idx'])]:
            data.setdefault(key,[]).append([[s['orders']for s in l['rows']]for l in (x,y)])
    def report(arr):
        q=np.array(arr);z=q[:,1]-q[:,0]
        return dict(n=int(z.size),counts=q.sum((0,2,3)).tolist(),net=int(z.sum()),delta=float(z.mean()),roles=z.sum((0,2)).tolist(),wins=int((z>0).sum()),losses=int((z<0).sum()),ties=int((z==0).sum()),zeros=(q==0).sum((0,2,3)).tolist())
    return {k:report(v)for k,v in data.items()}
def assess():
    base=freeze(R/'base');sig=freeze(F/'src')
    a=read(OUT/'v19.json');b=read(OUT/'trial-v19.json')
    assert a['archive']==b['archive']==base
    jobs=[(23,m,0,15734458,24) for m in BOARDS]+[(23,int(x['idx']),int(x['trial']),x['seed'],24) for x in b['rows']]
    with ProcessPoolExecutor(3)as pool:rows=list(pool.map(test,jobs))
    assert [row['weights'] for row in rows[:7]]==a['models']
    score=stats(a['raw']+b['rows'],rows)
    assert freeze(F/'src')==sig
    save(F/'logs/pg.json',dict(base=base,archive=sig,rows=rows,summary=score))
    print('repeat',score,flush=True)
def independent():
    base=freeze(R/'base');sig=freeze(F/'src')
    jobs=[(m,g) for g in (3,4) for m in (0,1,5)]
    with ProcessPoolExecutor(2)as pool:weights=list(pool.map(challenge,jobs))
    results=[]
    for v in (19,23):
        with ProcessPoolExecutor(3)as pool:rows=list(pool.map(test,[(v,m,g,4663188+g*817,16)for m,g in jobs]))
        assert [row['weights']for row in rows]==weights
        results.append(rows)
    assert freeze(F/'src')==sig and freeze(R/'base')==base
    score=stats(*results)
    save(F/'logs/unseen-pg.json',dict(base=base,archive=sig,rows=results,summary=score))
    print('challenge',score,flush=True)
if __name__=='__main__':
    if 'repeat'in sys.argv:assess()
    if 'challenge'in sys.argv:independent()


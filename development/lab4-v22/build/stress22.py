"""Run all 1,008 PG stress trials against the selected archive in separate processes."""
from audit22 import *
L=R/'release'
ph.TAGS[24]=L/'src'
def verify():
    a=freeze(L/'src')
    prior=read(F/'logs/pg.json')
    additional=read(F/'logs/unseen-pg.json')
    assert prior['archive']==additional['archive']==freeze(F/'src')
    base=read(OUT/'v19.json')['raw']+read(OUT/'trial-v19.json')['rows']
    for name,ref,old in [('pg',base,prior['rows']),('unseen-pg',additional['rows'][0],additional['rows'][1])]:
        jobs=[(24,x['idx'],x['trial'],x['seed'],x['n'])for x in old]
        with ProcessPoolExecutor(4)as pool:data=list(pool.map(test,jobs))
        assert freeze(L/'src')==a
        assert all(new['weights']==x['weights'] for x,new in zip(old,data,strict=True))
        for n,x,y in zip(data,ref,old,strict=True):
            target=x if n['idx']==0 else y
            assert [s['orders']for s in n['rows']]==[s['orders']for s in target['rows']]
        score=stats(ref,data)
        print(name,score['all'],flush=True)
        save(L/'logs'/f'{name}.json',dict(archive=a,base=freeze(R/'base'),rows=data,summary=score))
if __name__=='__main__':verify()

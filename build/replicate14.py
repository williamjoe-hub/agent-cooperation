"""Blinded additional random initialisations of the seven partner models, tested on every release."""
from checkpg14 import *
def run_one(arg):
    g,m,job=arg
    dest=OUT/f'group{g}'
    dest.mkdir(exist_ok=True)
    fixed.D=adjust.D=dest
    ph.TAGS[9]=R/'earlier/src'
    if job==0:
        fixed.train(m,958177+g*791231)
        adjust.fit(m,8551738+g*613411)
    else:
        data=ph.run((job,m,'adjusted',12,8126739+g*11719))
        save(dest/f'c{job}_{m}.json',dict(data=data,model=sha(dest/f'rl{m}.npz')))
def stats():
    sets=[]
    for g in [1,2]:
        dest=OUT/f'group{g}'
        raw=[]
        for v in [9,13,14]:
            entries=[read(dest/f'c{v}_{m}.json') for m in BOARDS]
            assert all(entry['model']==sha(dest/f'rl{m}.npz') for m,entry in zip(BOARDS,entries))
            raw.append([[row['orders']for row in r['data']['rows']]for r in entries])
        sets.append(raw)
    a=np.array(sets).transpose(1,0,2,3,4)
    summary=dict(archives=read(OUT/'replicate_design.json'),n=a[0].size,orders=a.sum((1,2,3,4)).tolist(),groups=a.sum((2,3,4)).tolist(),maps=a.sum((1,3,4)).tolist(),zeros=(a==0).sum((1,2,3,4)).tolist(),delta=(a[2]-a[:2]).mean((1,2,3,4)).tolist())
    save(OUT/'replicate.json',summary)
    print(summary)
if __name__=='__main__':
    design=[freeze(p)for p in [R/'earlier/src',R/'base',R/'src']]+[sha(Path(__file__))]
    if 'stats' not in sys.argv:
        save(OUT/'replicate_design.json',design)
        tasks=[(g,m)for g in [1,2] for m in BOARDS]
        with ProcessPoolExecutor(7)as pool:list(pool.map(run_one,[(g,m,0)for g,m in tasks]))
        for v in (9,13,14):
            with ProcessPoolExecutor(7)as pool:list(pool.map(run_one,[(g,m,v)for g,m in tasks]))
    assert design==read(OUT/'replicate_design.json')
    stats()

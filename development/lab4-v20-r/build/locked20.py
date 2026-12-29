"""Assess partner-seed sensitivity after freezing, using the evaluation set only."""
from checkpg20 import *
if '--stage' in sys.argv:ph.TAGS[19]=R/'renew/src'
BOARDS=[1,5,6,7,9]
def root(group):return OUT/('trial'+str(group))
def choose(group):
    p=root(group)
    p.mkdir(exist_ok=True)
    fixed.D=adjust.D=p
    return p
def prepare(job):
    m,g=job
    p=choose(g)
    fixed.train(m,15085143+g*6718)
    adjust.fit(m,11189183+g*1151)
    return sha(p/f'rl{m}.npz')
def test(job):
    v,m,g=job
    p=choose(g)
    result=ph.run((v,m,'adjusted',24,6127919+g*408))
    result['weights']=sha(p/f'rl{m}.npz')
    result['trial']=g
    return result
def main():
    jobs=[(m,g) for m in BOARDS for g in (15,16,17,18)]
    if 'train' in sys.argv:
        with ProcessPoolExecutor(4) as pool:list(pool.map(prepare,jobs))
    if 'prepare' in sys.argv:return
    if 'stats' not in sys.argv:
        for v in ((19,) if 'baseonly' in sys.argv else (20,) if 'newonly' in sys.argv else (19,20)):
            sig=freeze(ph.TAGS[v])
            with ProcessPoolExecutor(5)as pool:rows=list(pool.map(test,[(v,m,g)for m,g in jobs]))
            assert freeze(ph.TAGS[v])==sig
            save(OUT/f'locked-v{v}.json',dict(archive=sig,rows=rows,script=sha(Path(__file__))))
    if 'baseonly' in sys.argv:return
    pairs=[]
    for v in (19,20):
        a=read(OUT/f'locked-v{v}.json')
        assert a['archive']==freeze(ph.TAGS[v])and a['script']==sha(Path(__file__))
        for r,(m,g) in zip(a['rows'],jobs,strict=True):
            assert r['trial']==g and r['idx']==m and r['seed']==6127919+g*408 and sha(root(g)/f'rl{m}.npz')==r['weights']
        pairs.append([[x['orders']for x in r['rows']]for r in a['rows']])
    a=np.asarray(pairs).reshape(2,len(BOARDS),4,2,24)
    d=a[1]-a[0]
    summary=dict(maps=BOARDS,n=d.size,net=int(d.sum()),delta=float(d.mean()),sums=a.sum((1,2,3,4)).tolist(),zeros=(a==0).sum((1,2,3,4)).tolist(),
                 wins=int((d>0).sum()),ties=int((d==0).sum()),losses=int((d<0).sum()),by_trial=d.sum((0,2,3)).tolist(),
                 by_role=d.sum((0,1,3)).tolist(),by_map=d.sum((1,2,3)).tolist())
    print(summary)
    save(OUT/'locked.json',summary)
if __name__=='__main__':main()





"""Independent layout-specific stress tests with freshly trained actor weights."""
from lab14 import *
import argparse
sys.path.insert(0,str(P12/'build/drift12'))
import probe as ph, fixed, adjust
OUT=D/'validation'
OUT.mkdir(exist_ok=True)
fixed.D=adjust.D=OUT
ph.TAGS={9:R/'base',13:R/'base',14:R/'src'}
ph.R=R
BOARDS=[1,3,4,5,6,7,9]
def train(m):
    fixed.train(m,42211382)
    adjust.fit(m,15999351)
    return m
def evaluate(v):
    fp=freeze(ph.TAGS[v])
    spec=[(v,m,'adjusted',24,45104621) for m in BOARDS]
    with ProcessPoolExecutor(4) as pool:data=list(pool.map(ph.run,spec))
    assert freeze(ph.TAGS[v])==fp
    save(OUT/f'v{v}.json',dict(archive=fp,raw=data,script=sha(Path(__file__)),models=[sha(OUT/f'rl{m}.npz') for m in BOARDS]))
def analyse():
    a,b=[read(OUT/f'v{v}.json')for v in (13,14)]
    assert a['archive']==freeze(R/'base')and b['archive']==freeze(R/'src')
    assert a['models']==b['models']
    for x,y in zip(a['raw'],b['raw']):
        assert all(x[k]==y[k]for k in ('peer','idx','seed','n'))
    stack=np.array([[[s['orders'] for s in m['rows']]for m in v['raw']]for v in (a,b)])
    delta=stack[1]-stack[0]
    rng=np.random.default_rng(581236)
    boot=np.mean([rng.choice(z,size=(10000,len(z))).mean(1)for z in delta.mean(1)],0)
    summary=dict(sums=stack.sum((1,2,3)).tolist(),maps=stack.sum((2,3)).tolist(),roles=stack.sum((1,3)).tolist(),zeros=(stack==0).sum((1,2,3)).tolist(),
        n=int(delta.size),wins=int((delta>0).sum()),losses=int((delta<0).sum()),ties=int((delta==0).sum()),mean=float(delta.mean()),ci=np.quantile(boot,[.025,.975]).tolist())
    save(OUT/'summary.json',summary)
    print(summary)
if __name__=='__main__':
    if 'train' in sys.argv:
        with ProcessPoolExecutor(4)as pool:list(pool.map(train,BOARDS))
    for v in (13,14):
        if str(v) in sys.argv:evaluate(v)
    if '14' in sys.argv or 'stats' in sys.argv:analyse()



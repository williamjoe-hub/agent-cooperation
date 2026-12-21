"""The assumed historical best is a separate comparison and is never used to choose weights."""
from lab14 import *
from run14 import run
import shutil
if __name__=='__main__':
    src=R/'earlier/src'
    src.mkdir(exist_ok=True,parents=True)
    path=src.parent/'oj.zip'
    base=P12/'base/oj.zip'
    sig=read(R/'logs/official.json')['assumed_archive']
    assert sha(base)==sig
    if 'prepare' in sys.argv:
        shutil.copyfile(base,path)
        with zipfile.ZipFile(path)as z:z.extractall(src)
    assert freeze(src)==sig
    if 'pg' in sys.argv:
        from checkpg14 import ph,evaluate
        ph.TAGS[9]=src
        evaluate(9)
    for suite in ['fresh','mix']:
        if suite in sys.argv:run('earlier/src',suite,6)
    if 'stats' in sys.argv:
        from prior_score14 import score
        data={s:score(s) for s in ['fresh','mix']}
        a,b=[read(D/'validation'/f'v{v}.json')for v in (9,14)]
        assert a['archive']==sig and b['archive']==freeze(R/'src') and a['models']==b['models']
        for x,y in zip(a['raw'],b['raw']):assert all(x[k]==y[k] for k in ('peer','idx','seed','n'))
        paired=np.asarray([[[row['orders']for row in entry['rows']]for entry in v['raw']]for v in [a,b]])
        data['pg']=dict(n=paired[0].size,sums=paired.sum((1,2,3)).tolist(),mean=float(np.diff(paired,axis=0).mean()),zeros=(paired==0).sum((1,2,3)).tolist())
        save(R/'logs/history.json',data)


"""Additional PG holdout for the fixed release. Only layouts where V23 changes public play."""
from audit23 import *
F=R/'revised'
ph.TAGS[23]=F/'src'
def last():
    base=freeze(R/'base');sig=freeze(F/'src')
    assert sig==read(F/'logs/integration.json')['archive']
    jobs=[(m,g) for g in (5,6) for m in (0,1,4,6,9)]
    if 'train' in sys.argv:
        with ProcessPoolExecutor(3)as pool:weights=list(pool.map(challenge,jobs))
    weights=[sha(folder(g)/f'rl{m}.npz')for m,g in jobs]
    results=[]
    for v in (22,23):
        with ProcessPoolExecutor(3)as pool:rows=list(pool.map(test,[(v,m,g,1703879+g*1271,16) for m,g in jobs]))
        assert [row['weights']for row in rows]==weights
        results.append(rows)
        assert freeze(F/'src')==sig and freeze(R/'base')==base
    score=stats(*results)
    save(F/'logs/lastpg.json',dict(base=base,archive=sig,rows=results,summary=score,script=sha(Path(__file__))))
    print(score,flush=True)
if __name__=='__main__':last()

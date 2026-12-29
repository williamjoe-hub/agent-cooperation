"""Compact cross-play on the ten public maps with a fifth frozen, noisier BC model."""
import os,sys,json,time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):os.environ[k]='1'
R=Path(__file__).resolve().parents[1]
D=R/'v6/build/unseen6'
sys.path[:0]=[str(R/'src'),str(R/'v6/src'),str(D)]
from submission import Agent
import check
from neural_partner import sha
from recheck7 import check_source
check.Agent=Agent
check.src=R/'src'
def main():
    t=time.perf_counter()
    files,h=check_source()
    assert sha(R/'oj.zip')==h
    for n in ('core','dynamics'):
        assert sha(R/f'src/{n}.py')==sha(R/f'v6/src/{n}.py')
    refs=[json.loads((D/f'{v}.json').read_bytes()) for v in ('v5','v6')]
    for u in refs:
        assert u['model']==sha(check.w) and u['temperature']==check.temp and u['noise']==check.noise
        assert u['maps'][:10]==check.maps
    with ProcessPoolExecutor(3) as pool:
        rows=list(pool.map(check.run,[(i,m,r) for i,m in reversed(list(enumerate(check.maps))) for r in (0,1)]))
    assert len(rows)==20
    out=dict(archive=h,model=sha(check.w),rows=rows,seconds=time.perf_counter()-t)
    for base,ref in zip(('v5','v6'),refs):
        old=[r for r in ref['rows'] if r['split']=='public']
        for x,y in zip(rows,old,strict=True):
            assert all(x[k]==y[k] for k in ('role','family','map','seeds','split'))
        a,b=([[s for s in r['orders']] for r in panel] for panel in [old,rows])
        a=sum(a,[]);b=sum(b,[])
        assert len(a)==len(b)==120
        diffs=[y-x for x,y in zip(a,b)]
        out[base]=dict(before=sum(a)/120,v7=sum(b)/120,net=sum(diffs),wins=sum(d>0 for d in diffs),losses=sum(d<0 for d in diffs),zeros=[a.count(0),b.count(0)])
        print(base,out[base])
    (R/'logs/novel7.json').write_text(json.dumps(out,indent=2))
if __name__=='__main__':main()


"""Re-evaluate all ten public layouts in the compact simulator from the stable ZIP."""
from pathlib import Path
import json,hashlib,sys,time,tempfile,zipfile
from concurrent.futures import ProcessPoolExecutor
R=Path(__file__).resolve().parents[1]
D=R/'stable'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def test(args):
    src,i,m,r=args
    sys.path[:0]=[str(src),str(R/'v6/src'),str(R/'v6/build/unseen6')]
    import submission
    import check
    assert Path(submission.__file__).resolve()==src/'submission.py'
    assert sha(check.w)==json.loads((R/'logs/novel7.json').read_bytes())['model']
    check.src=src
    check.Agent=submission.Agent
    return check.run((i,m,r))
def main():
    t=time.perf_counter()
    a=sha(D/'oj.zip')
    assert a==json.loads((D/'selection.json').read_bytes())['archive']
    maps=json.loads((R/'public-maps.json').read_bytes())
    with tempfile.TemporaryDirectory() as folder:
        f=Path(folder).resolve()
        with zipfile.ZipFile(D/'oj.zip') as z:z.extractall(f)
        with ProcessPoolExecutor(3) as pool:
            rows=list(pool.map(test,[(f,i,m,r) for i,m in reversed(list(enumerate(maps))) for r in (0,1)]))
    base=json.loads((R/'logs/novel7.json').read_bytes())
    out=dict(archive=a,rows=rows,seconds=time.perf_counter()-t,model=base['model'])
    refs={v:json.loads((R/'v6/build/unseen6'/f'{v}.json').read_bytes()) for v in ('v5','v6')}
    for k,ref in {**refs,'v7':base}.items():
        assert ref['model']==base['model']
        vals=[]
        for r,o in zip(rows,[x for x in ref['rows'] if x['split']=='public'],strict=True):
            assert all(o[f]==r[f] for f in ('role','map','family','seeds','split'))
            if k=='v7' and r['map'] not in ('forced_coord','known-multiroom'):assert r==o
            vals.extend(zip(o['orders'],r['orders'],strict=True))
        assert len(vals)==120
        out[k]=dict(before=sum(j for j,l in vals)/len(vals),stable=sum(l for j,l in vals)/len(vals),net=sum(l-j for j,l in vals))
        print(k,out[k])
    (D/'novel.json').write_text(json.dumps(out,indent=2))
if __name__=='__main__':main()

"""Check blind-alley test integrity. Add --run to execute the frozen paired trial."""
from pathlib import Path
from itertools import islice
import hashlib, json, sys, zipfile
from dev21 import D, S, P20, ProcessPoolExecutor, run, generate
from targeted import indices

SHIFT='b2d61593415e548cc170f96523c9775c0102087c78b72a6b44c0c914a95dc416'
ARCHIVE='197e6ee8b66e43a2084bb2aa6c1dccee002a5ce0217ad963beb6c11f79f7c7f4'
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def stats(rows):
    scores=[(a,b)for row in rows for a,b in zip(*row['rows'],strict=True)]
    return dict(n=len(scores),v20=sum(a for a,b in scores),module=sum(b for a,b in scores),
                change=sum(b-a for a,b in scores),wins=sum(b>a for a,b in scores),
                ties=sum(b==a for a,b in scores),losses=sum(b<a for a,b in scores),
                zeros=[sum(a==0 for a,b in scores),sum(b==0 for a,b in scores)])
def main():
    assert __debug__ and sha(D/'shift21.py')==SHIFT
    assert sha(S/'oj.zip')==ARCHIVE
    with zipfile.ZipFile(S/'oj.zip') as z:
        assert all((S/n).read_bytes()==z.read(n)for n in z.namelist())
    trial=json.loads((D/'proof.json').read_bytes())
    spec=trial['config']
    assert spec['real'] and spec['n']==2 and spec['modes']==[0,1]
    keep=[q for q,*rest in islice(indices(3206270,3206750),12)]
    assert spec['ids']==keep+[0,16,28,44]
    assert spec['people']==['quartz','sienna','flint','pilot','lime','oak']
    for q,row in zip(spec['ids'],trial['rows'],strict=True):
        assert row['q']==q and row['seed']==3206100+q//4 and row['f']=='multiroom'
        assert row['who']==spec['people'][(q//4+q)%len(spec['people'])]
        assert all(len(a)==4 for a in row['rows'])
    result=dict(archive=ARCHIVE,module=SHIFT,proof=sha(D/'proof.json'),
        support={f:sha(D/f)for f in ['dev21.py','targeted.py','verify_shift.py']},
        panel=sha(P20/'build/lab20.py'),
        test=stats(trial['rows'][:12]),development=stats(trial['rows'][12:]),
        layouts=[generate('multiroom',row['seed'])['map_hash']for row in trial['rows']])
    if '--run' in sys.argv:
        jobs=[(q,[0,1],0,2,True,'new',spec['people'])for q in spec['ids']]
        (D/'tmp').mkdir(exist_ok=True)
        with ProcessPoolExecutor(3)as pool:rows=list(pool.map(run,jobs))
        assert rows==trial['rows']
    if '--write' in sys.argv:
        (D/'verified.json').write_bytes(json.dumps(result,indent=2).encode())
    else:
        assert json.loads((D/'verified.json').read_bytes())==result
    print(result['test'],result['development'])
if __name__=='__main__':main()

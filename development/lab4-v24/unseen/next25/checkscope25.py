"""Validate the scoped cleanup runs and compare total timed CPU on fixed control traces."""
from profilepairs25 import *
def main():
    controls=summary('express25')
    b=summary('carriage25')
    controls.update(b)
    for path in (D/'scope-0'/'expense').glob('*.json'):
        row=read(path)
        controls[key(row)]=row
    here=D/'scope-17'
    rows=[]
    for p in sorted((here/'expense').glob('*.json')):
        new=read(p)
        old=controls[key(new)]
        stats=compare(old,new)
        stats['second']['variant']='carriage25 + lifetime25'
        fname=f"{new['j']}-{new['role']}-{new['partner']}-carriage25.json"
        detail=json.loads((here/fname).read_bytes())
        expected=(700,10,10)
        assert tuple(detail['threshold'])==expected
        assert len(detail['cleared'])==3
        assert detail['cleared'][0]==max(new['start_mismatch'])
        stats.update(cleared=detail['cleared'],whole_cpu=detail['whole_cpu'],whole_wall=detail['whole_wall'],gc=detail['gc'])
        prior=D/'scope-0'/fname
        if prior.exists():
            d=json.loads(prior.read_bytes())
            stats['control']=dict(whole_cpu=d['whole_cpu'],whole_wall=d['whole_wall'],gc=d['gc'])
        rows.append(stats)
        print(stats['j'],stats['partner'],stats['role'],*[stats['first'][k]for k in ('cost','post','commit')],'->',*[stats['second'][k]for k in ('cost','post','peak','commit')],round(stats['whole_cpu'],3),stats['cleared'],flush=True)
    stamp={f:hashlib.sha256((D/f).read_bytes()).hexdigest()for f in ('lifetime25.py','express25.py','rapid25.py','carriage25.py','lazy25.py')}
    (D/'lifetime-report.json').write_text(json.dumps(dict(hashes=stamp,pairs=rows),indent=1),encoding='utf8')
if __name__=='__main__':main()

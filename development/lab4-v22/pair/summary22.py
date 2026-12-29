from pathlib import Path
from collections import defaultdict
import json,pickle,zlib
D=Path(__file__).parent
out={}
for name in ('dev','holdout','verify'):
    cases=[]
    for f in sorted((D/'cache').glob('check-*.json' if name=='verify' else name+'-*.bin')):
        if name=='verify':
            d=json.loads(f.read_text())
            other=f.with_name(f.name.replace('check-','v19-'))
            d['full_baseline_match']=None
            if other.exists():
                base=json.loads(other.read_text())
                d['full_baseline_match']=base['new']==d['old']
                d['old']=base['new']
        else:
            d=pickle.loads(zlib.decompress(f.read_bytes()))
            d['family']=d['typ']
        cases.append(dict(seed=d['seed'],family=d['family'],n=len(d['old']),old=d['old'],new=d['new'],peak=max(d['ts']),seconds=sum(d['ts']),full_baseline_match=d.get('full_baseline_match')))
    sums=defaultdict(lambda:dict(n=0,old=0,new=0,up=0,down=0))
    for c in cases:
        for key in (c['family'],'total'):
            rec=sums[key]
            rec['n']+=c['n']
            rec['old']+=sum(c['old'])
            rec['new']+=sum(c['new'])
            rec['up']+=sum(a<b for a,b in zip(c['old'],c['new']))
            rec['down']+=sum(a>b for a,b in zip(c['old'],c['new']))
    for key,q in sums.items():q['gain']=(q['new']-q['old'])/q['n']
    out[name]=dict(summary=sums,cases=cases)
    print(name,dict(sums))
    if name=='verify':print('full matches',sum(c['full_baseline_match'] is True for c in cases),'/',len(cases))
(D/'results22.json').write_text(json.dumps(out,indent=2))


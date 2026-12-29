"""Map-level paired score deltas and timing from strict_duet.py."""
import json,sys
from statistics import mean
from pathlib import Path

def stats(rows):
    n=len(rows)
    a=sum(sum(r['orders'][0]) for r in rows)
    b=sum(sum(r['orders'][1]) for r in rows)
    dif=[d for r in rows for d in r['gain']]
    plus=sum(x>0 for x in dif)
    minus=sum(x<0 for x in dif)
    first=min(min(r['first_change']) for r in rows)
    gains=sum(sum(r['gain'])>0 for r in rows)
    decl=sum(sum(r['gain'])<0 for r in rows)
    return dict(maps=n,episodes=16*n,orders=[a,b],delta=b-a,mean=[a/(16*n),b/(16*n)],avg_change=mean(dif),episodes_improved=plus,episodes_worse=minus,maps_improved=gains,maps_worse=decl,first=first)

def summary(paths):
    tags=[];cases=[]
    for p in paths:
        report=json.loads(Path(p).read_text(encoding='utf-8'))
        tags.append(report['modules'])
        cases.extend(report['cases'])
    assert len(set(r['m'] for r in cases))==len(cases)
    assert all(x==tags[0] for x in tags)
    result={'total':stats(cases)}
    for f in sorted(set(r['f'] for r in cases)):
        result[f]=stats([r for r in cases if r['f']==f])
    print(json.dumps(result,indent=2))
    print('peak host RSS MiB',max(r['mem'][1] for r in cases))
    for side,label in enumerate(('prior','incremental candidate')):
        print(label)
        for kind in ('cpu','wall'):
            data=[r[kind][side][0]for r in cases]
            print(kind,'max total',round(max(x['total'] for x in data),3),'max batch',round(max(x['peak']for x in data),3))
    return result

if __name__=='__main__':summary(sys.argv[1:])


"""Summarize the base, cadence and additional storage planner on the same starts."""
from pathlib import Path
from statistics import mean
from summarize_strict import stats
import json,sys

def report(path):
    source=json.loads(Path(path).read_text(encoding='utf-8'))
    data=source['cases']
    versions=source['modules']
    assert len(data)==len(set(q['m']for q in data))
    for q in data:
        other=q['other']
        assert q['digest'][1]==other['digest'][1]
        assert q['orders'][1]==other['orders'][1]
        assert q['initial']==other['initial']
        assert min(q['gain'])>=0 and min(other['gain'])>=0
        assert min(q['first_change'])>=12 and min(other['first_change'])>=27
    out={}
    for f in ['all']+sorted(set(q['f']for q in data)):
        group=[q for q in data if f=='all'or q['f']==f]
        other=[q['other']for q in group]
        ref=stats(group);extra=stats(other)
        out[f]=dict(base=ref,additional=extra)
        print(f,'maps',len(group),'orders',ref['orders'][0],extra['orders'][0],ref['orders'][1],
              'delta',ref['delta'],extra['delta'],'maps improved',ref['maps_improved'],extra['maps_improved'],
              'earliest',ref['first'],extra['first'])
    print('source',versions)
    print('max RSS MiB',max(q['mem'][1]for q in data))
    for kind in ('cpu','wall'):
        total=max(sum(r['total']for team in q[kind]for r in team)for q in data)
        peak=max((sum(r['opening'][t]for team in q[kind]for r in team),q['m'],t)for t in range(28)for q in data)
        print(kind,'first pair peak, map, tick',peak,'total',total)
    return out

if __name__=='__main__':
    report(sys.argv[1])

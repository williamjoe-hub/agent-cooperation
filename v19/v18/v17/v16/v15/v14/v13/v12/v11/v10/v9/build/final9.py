"""Verify the restricted retest and recompute the three panels."""
from lab9 import *
import scores9
sys.path.insert(1,str(D/'extra9'))
from extra9 import scores9 as extra_scores
P=R/'revised'
def one(suite):
    original=read(R/'logs'/('src-'+suite+'.json'))
    v=read(P/'release.json')
    patch=read(P/'checks.json')
    assert patch['archive']==v['archive']==freeze(P/'src')
    assert v['original']==freeze(R/'src')==original['archive']
    assert sha(D/'recheck9.py')==patch['script'] and sha(D/'revise9.py')==v['script']
    jobs=[r['result'] for r in patch['checks'] if r['suite']==suite]
    assert sorted(r['idx'] for r in jobs)==v['ids']
    merged=dict(original,initial=v['original'],archive=v['archive'],patch=sha(P/'checks.json'),wall=None)
    merged['seconds']=original['seconds'].copy()
    merged['rows']=original['rows'].copy()
    for job in jobs:
        i=job['idx']
        assert public()[i]==original['maps'][i] and job['sig']==v['archive']
        assert len(job['rows'])==7 and all(q['map']==public()[i]['id'] for q in job['rows'])
        merged['seconds'][i]=job['seconds']
        for j,r in enumerate(job['rows']):
            before=original['rows'][7*i+j]
            if r['role']==-1:assert before['orders']==r['orders']
            merged['rows'][7*i+j]=r
    save(P/(suite+'.json'),merged)
    result=(extra_scores if suite=='extra' else scores9).score(suite,merged)
    result['gain_over_initial']={public()[i]['id']:sum(sum(merged['rows'][7*i+j]['orders'])-sum(original['rows'][7*i+j]['orders']) for j in range(7)) for i in v['ids']}
    print(suite,'gain over V9',result['gain_over_initial'])
    return result
if __name__=='__main__':
    suites=sys.argv[1:] or ['blind','prior','extra']
    results={k:one(k) for k in suites}
    if len(suites)==3:save(P/'summary.json',results)

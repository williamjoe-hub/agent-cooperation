"""Compare complete episodes by map, partner, role and seed."""
from stats import rows,D
import json,sys
from collections import defaultdict
def measure(tags):
    ref={}
    diff=defaultdict(lambda:defaultdict(list))
    greedy={'balanced','delivery','patient'}
    for r in rows(tags):
        key=r['f'],r['g'],r['name'],r['n'],r['offset']
        if r['mode']=='base':
            ref[key]=r['orders']
            continue
        assert key in ref
        assert len(r['orders'])==len(ref[key])==2*r['n']
        for group in ('all', 'greedy' if r['name'] in greedy else 'network',r['name']):
            diff[r['mode']][group].extend(zip(ref[key],r['orders']))
    out={}
    for m,groups in diff.items():
        out[m]={}
        for g,pairs in groups.items():
            out[m][g]=dict(n=len(pairs),base=sum(a for a,b in pairs),candidate=sum(b for a,b in pairs),
                           delta=sum(b-a for a,b in pairs),wins=sum(b>a for a,b in pairs),losses=sum(a>b for a,b in pairs))
    return out
if __name__=='__main__':
    data=measure(sys.argv[1:])
    for k,v in data.items():
        print(k, v['all'], 'net', v['network']['delta'] if 'network' in v else '-', 'greedy', v.get('greedy',{}).get('delta','-'))
    if sys.argv[1]=='base':
        (D/'summary.json').write_text(json.dumps(data,indent=2),encoding='utf8')
    else:
        (D/'check.json').write_text(json.dumps(data,indent=2),encoding='utf8')

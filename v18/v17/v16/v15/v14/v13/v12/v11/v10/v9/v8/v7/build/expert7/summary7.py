"""Summarize these small, paired development comparisons, reporting raw orders."""
from pathlib import Path
from collections import defaultdict
import json

HERE=Path(__file__).resolve().parent

def read(name):
    return json.loads((HERE/(name+'.json')).read_bytes())

def compare(name,mode):
    payload=read(name)
    args=payload['config']
    assert mode in args['modes'] and 'base' in args['modes']
    groups=defaultdict(list)
    seen=set()
    for task in payload['results']:
        m=task['layout']['id']
        for trial in task['rows']:
            key=m,task['style'],trial['role'],trial['seed']
            assert key not in seen
            seen.add(key)
            left,right=trial['pair']['base'],trial['pair'][mode]
            for g in ('all',task['style'],task['split'],task['layout']['family'],m,'role'+str(trial['role'])):
                groups[g].append((left['orders'],right['orders']))
    results={}
    for g,pairs in groups.items():
        n=len(pairs)
        delta=[b-a for a,b in pairs]
        results[g]=dict(pairs=n,base=sum(a for a,b in pairs)/n,candidate=sum(b for a,b in pairs)/n,
                        net=sum(delta),win=sum(d>0 for d in delta),loss=sum(d<0 for d in delta),
                        equal=delta.count(0),zero_base=sum(a==0 for a,b in pairs),
                        zero_candidate=sum(b==0 for a,b in pairs))
    print(name,mode,results['all'],{g:results[g]['net']for g in ('public','new','team','neural','role0','role1')})
    return results

if __name__=='__main__':
    out={}
    for n in ('first','second','third','fourth','fifth'):
        if not (HERE/(n+'.json')).exists():continue
        out[n]={m:compare(n,m) for m in read(n)['config']['modes'][1:]}
    (HERE/'summary7.json').write_text(json.dumps(out,indent=2))


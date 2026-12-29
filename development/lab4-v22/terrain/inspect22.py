"""Paired totals with audit of the exact matches containing activations."""
import json,sys
from pathlib import Path
from collections import Counter
def report(path):
    data=json.loads(Path(path).read_text())
    print(path)
    for kind in ['all','multiroom','bottleneck','ring']:
        sub=[d for d in data if kind=='all' or d['fam']==kind]
        if not sub:continue
        scores=[(a,b,t)for d in sub for a,b,t in zip(*d['x'],next(iter(d['triggers'].values())))]
        n=len(scores)
        print(kind,'n',n,'switched',sum(t<400 for a,b,t in scores),'means',*(round(sum(d[i] for d in scores)/n,4)for i in [0,1]),'delta',sum(b-a for a,b,t in scores),dict(sorted(Counter(b-a for a,b,t in scores).items())))
    for d in data:
        a,b=d['x']
        if a!=b:print(d['fam'],d['seed'],d['who'],a,b,d['triggers'])
if __name__=='__main__':
    for path in sys.argv[1:]:report(path)


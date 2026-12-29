from pathlib import Path
from collections import defaultdict
import numpy as np,json,sys
D=Path(__file__).resolve().parent
def rows(tag):
    return [json.loads(x) for x in (D/(tag+'.jsonl')).read_text().splitlines()]
def report(tag):
    data=rows(tag)
    if not data:return
    def stats(these):
        x=np.concatenate([np.array([p['scores'] for p in r['rows'].values()]) for r in these],axis=1)
        gain=x-x[0]
        return str(len(x[0])).rjust(3)+' '+str(gain.sum(axis=1))+' '+str(x.sum(axis=1))
    print(tag,list(data[0]['rows']))
    for key in ('name','board'):
        for v in sorted(set(r[key] for r in data)):
            print(v.ljust(10),stats([r for r in data if r[key]==v]))
    print('ALL       ',stats(data))
if __name__=='__main__':
    for tag in sys.argv[1:]:report(tag)

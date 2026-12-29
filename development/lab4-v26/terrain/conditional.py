"""Development ablation. No screen or blind layouts enter this summary."""
from collections import defaultdict,Counter
import json,pickle,zlib
from pathlib import Path
def scores():
    actors=json.loads(Path('signals.json').read_bytes())
    cache={}
    for d in actors:
        if d['typ']=='rule':continue
        key=d['j'],d['who']
        if key not in cache:
            j,w=key
            n=2 if j<20 else 1
            path=Path(f'samples/concerto26-0/{j:03d}-{w}-{n}.dat')
            if not path.exists():continue
            cache[key]=pickle.loads(zlib.decompress(path.read_bytes()))['scores']
        gain=cache[key][d['v']]-d['base']
        d['gain']=gain
        yield d
def stats(data,fn):
    out=defaultdict(list)
    for d in data:
        key=fn(d)
        if key is None:continue
        out[key].append(d['gain'])
    return ' '.join(f'{k}={sum(v)/len(v):+.2f}({len(v)})'for k,v in sorted(out.items()))
def show():
    data=list(scores())
    for mode in ('multiroom','bottleneck','open','ring'):
        rows=[d for d in data if d['map']==mode]
        print(mode,stats(rows,lambda d:d['typ']))
        for field,edges in [('miss',(.21,.29,.36,.47)),('intent',(.10,.19,.29,.38)),('work',(2,4)),('speed',(.56,.69,.83))]:
            print(field,stats(rows,lambda d:sum(d['stats']['64'][field]>e for e in edges)if '64'in d['stats']else None))
        print('maps',stats(rows,lambda d:d['j']))
if __name__=='__main__':show()


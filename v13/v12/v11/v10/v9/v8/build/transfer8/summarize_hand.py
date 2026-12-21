"""Compare all handoff starts for the asynchronous version."""
from pathlib import Path
import json,sys
D=Path(__file__).resolve().parent
rows=json.loads((D/((sys.argv[1] if len(sys.argv)>1 else 'holds')+'.json')).read_bytes())
assert len(set(r['seed'] for r in rows))==len(rows)
old=[v for r in rows for v in r['exact']['orders']]
new=[v for r in rows for v in r['handoff8']['orders']]
ds=[n-o for n,o in zip(new,old,strict=True)]
fmt=lambda xs:sum(xs)/len(xs)
print(len(rows),len(ds),fmt(old),fmt(new),fmt(ds),sum(ds),sum(d>0 for d in ds),sum(d<0 for d in ds),max(r['handoff8']['max_batch'] for r in rows),max(r['handoff8']['tail_calls'][1] for r in rows),max(r['handoff8']['total'] for r in rows))
print([(r['seed'],sum(r['handoff8']['orders'])-sum(r['exact']['orders'])) for r in rows if r['handoff8']['orders']!=r['exact']['orders']])

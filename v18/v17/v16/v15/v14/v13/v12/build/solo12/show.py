import json,sys,numpy as np
from pathlib import Path
for tag in sys.argv[1:]:
    rows=[json.loads(s)for s in (Path(__file__).resolve().parent/(tag+'.jsonl')).read_text().splitlines()]
    if not rows:continue
    print(tag,[r['mode'] for r in rows[0]['results']])
    for key in ['layout','partner']:
        for val in sorted(set(r[key]for r in rows)):
            s=np.array([[[u['score'] for u in v['games']]for v in r['results']]for r in rows if r[key]==val])
            x=s.sum((0,2))
            print(val,s.shape[0]*s.shape[-1],x,x-x[0])
    s=np.array([[[u['score']for u in v['games']]for v in r['results']]for r in rows])
    x=s.sum((0,2))
    print('Total',s.shape[0]*s.shape[-1],x,x-x[0],(s==0).sum((0,2)))

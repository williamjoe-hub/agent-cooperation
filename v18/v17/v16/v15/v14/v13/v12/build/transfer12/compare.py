import json,sys,numpy as np,collections
from pathlib import Path
D=Path(__file__).resolve().parent
for file in sys.argv[1:]:
  rows=[json.loads(r) for r in (D/(file+'.jsonl')).read_text().splitlines() if r]
  if not rows:continue
  stats=collections.defaultdict(list)
  print(file,[r['mode'] for r in rows[0]['results']])
  for row in rows:
    for k in ('total',row['layout'],row['partner'],row['layout'][0]):
        stats[k].extend(zip(*[r['games'] for r in row['results']]))
  for k in sorted(stats):
    sc=np.array([[z['score'] for z in r] for r in stats[k]])
    hit=np.array([[z['stats'][0] for z in r] for r in stats[k]])
    stall=np.array([[z['stats'][9] for z in r] for r in stats[k]])
    avg=sc.mean(axis=0)
    print('%-8s %4d %5.2f'%(k,len(sc),avg[0]),' '.join('%+4d'%v for v in (sc.sum(axis=0)-sc[:,0].sum())[1:]),' col',' '.join('%3d'%v for v in hit.mean(axis=0)),'gap',' '.join('%3d'%v for v in stall.mean(axis=0)))

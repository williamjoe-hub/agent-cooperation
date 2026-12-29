"""Aggregate paired diagnostics of the selected V7 table updates only."""
import json
import numpy as np
from pathlib import Path
D=Path(__file__).resolve().parent
def read(name):
    return json.loads((D/f'{name}.json').read_bytes())
chosen=read('final')['selected']
data=read('recheck')
rows=[row for row in data['results'] if row['idx'] in chosen]
def score(cells):
    before=np.asarray([u['orders'] for r in cells for u in r['modes']['v6']])
    after=np.asarray([u['orders'] for r in cells for u in r['modes']['best']])
    delta=after-before
    return dict(pairs=len(delta),old=float(before.mean()),new=float(after.mean()),gain=float(delta.mean()),
                net=int(delta.sum()),wins=int((delta>0).sum()),losses=int((delta<0).sum()),
                zero_old=int((before==0).sum()),zero_new=int((after==0).sum()))
tables={'all':score(rows)}
for name in data['config']['styles']:
    tables[name]=score([r for r in rows if r['sty']==name])
for i in chosen:tables['index'+str(i)]=score([r for r in rows if r['idx']==i])
tables['learned']=score([r for r in rows if r['sty'] in ('rush','team','neural')])
tables['rules']=score([r for r in rows if r['sty'] not in ('rush','team','neural')])
print({k:(v['pairs'],v['net']) for k,v in tables.items()})
(D/'diagnostics.json').write_text(json.dumps(tables,indent=2))


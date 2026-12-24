"""Learn which visible training layouts support the six-model controller ensemble."""
import json
import numpy as np
from pathlib import Path
from statistics import mean
import sys
D=Path(__file__).resolve().parent
R=D.parents[1]
sys.path.insert(0,str(R/'v6/src'))
from dynamics import initial

maps=json.loads((R/'public-maps.json').read_bytes())
trials={n:json.loads((D/(n+'.json')).read_bytes()) for n in ('mix','align','check')}
def gain(t,i,sty):
    rows=[x for c in trials[t]['trials'] if c['index']==i and c['style']==sty for x in c['trials']]
    a,b=([x for x in rows if x['mode']==m] for m in ('v6','align'))
    assert len(a)==len(b)
    assert all((x['role'],x['seed'])==(y['role'],y['seed']) for x,y in zip(a,b))
    return [v['orders']-u['orders'] for u,v in zip(a,b)]

gate={}
boards={}
for i in trials['check']['config']['maps']:
    groups={s:{t:gain(t,i,s) for t in trials} for s in ('team','neural')}
    delta={t:mean(v) for t in trials if (v:=sum((a[t] for a in groups.values()),[]))}
    parts={s:mean(sum(a.values(),[])) for s,a in groups.items()}
    avg=mean(parts.values())
    enabled=avg>=.15 and parts['neural']>0 and parts['team']>=-.5 and min(delta.values())>=-.10
    gate[i]=dict(sets=delta,partners=parts,average=avg,enabled=enabled)
    if enabled:
        boards['board'+str(i)]=np.asarray(initial(maps[i],0)['objects'],dtype='i1')
    print(i,gate[i])
assert boards
np.savez_compressed(D/'alignment.npz',**boards)
(D/'outcome.json').write_text(json.dumps(gate,indent=2))


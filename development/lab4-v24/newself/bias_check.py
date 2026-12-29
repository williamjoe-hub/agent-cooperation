from inspect_routes import get,D
from cadence24b import rate
import json,statistics
core=json.loads((D/'n30.json').read_text())
records={}
for m,data in core.items():
    doc,k,zs,actions=get(m)
    cycle=statistics.mean((r[-1]-r[0])/(len(r)-1)for r in doc['orders'])
    ideal=statistics.mean((t-21)/max(1,old+g)for t,old,g in zip(data['time'],data['old'],data['first']))
    current=1.12*rate(k)
    records[m]=dict(cycle=cycle,ideal=ideal,forecast=current,hist=doc['f'])
    if not doc['f']=='open':print(m,round(cycle,2),round(ideal,2),round(current,2),round(current/ideal,2),flush=True)
(D/'bias_check.json').write_text(json.dumps(records))

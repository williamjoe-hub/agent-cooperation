"""Development-only disaggregation of direct paths and counter opportunities."""
from pathlib import Path
import json,sys
from statistics import mean
D=Path(__file__).resolve().parent
def data(n):return json.loads((D/(n+'.json')).read_text())
desktop=data('direct_bound')
legal=data('exact_direct')
core=data('n30')
stash=data('n32')
for label,codes in (('open',(254,330)),('ring',(252,328)),('bottleneck',(253,329)),('multiroom',(251,327))):
    keys=[m for m in legal if int(m)//10000 in codes]
    if not keys:continue
    totals=[0]*10
    for m in keys:
        incumbent=desktop[m]['orders']
        upper=desktop[m]['upper']
        empty=legal[m]['first']
        stronger=legal[m]['later']
        delta=[max(0,x-y)for x,y in zip(empty,incumbent)]
        maxearly=[max(x-z,y-z,0)for x,y,z in zip(core[m]['first'],stash[m]['first'],[k-j for j,k in zip(core[m]['old'],incumbent)])]
        row=[sum(incumbent),sum(upper),sum(empty),sum(max(0,x-y)for x,y in zip(upper,incumbent)),sum(delta),sum(stronger),sum(maxearly),sum(x>y for x,y in zip(incumbent,empty)),sum(max(0,g)for g in legal[m]['pure']),legal[m]['confirmed']]
        totals=[a+b for a,b in zip(totals,row)]
        if sum(stronger)>0 or row[8]:print('extra',m,row)
    print(label,'episodes',16*len(keys),'incumbent / relaxed / direct',totals[:3],
           'positive / legal / t12 / from first / already beaten / novel / validated',totals[3:],
           'max states',max(legal[m]['states']for m in keys))


"""Prepare separately reported panels, grouped by observed topology and peer construction."""
from trial_final26 import *
from report import rows,result
from review26 import timings
from collections import defaultdict
from functools import lru_cache
@lru_cache(None)
def topo(j):
    k=core.kitchen(make(j,1)[0][0])
    return 'terminal' if critical(k)else {0:'open',1:'ring',2:'bottleneck',3:'ordinary'}.get(area(k),'bypass')

def panel(label,start,end,expected,silent=False):
    data=list(rows(TAG,start,end))
    if not data:return {}
    if expected is not None:assert len(data)==expected,(label,len(data),expected)
    groups=defaultdict(list)
    for r in data:
        team='rule' if r['class']=='rule'else 'learned'
        source='trained' if r['class']in ('ppo','mlp')else 'historical' if team=='learned'else 'rule'
        v=topo(r['j'])
        r['route']=v
        tags={'all',team,source,r['map'],v,r['map']+'_'+team,v+'_'+team,r['map']+'_'+source,v+'_'+source,'seat'+str(r['role'])}
        for t in tags:groups[t].append(r)
    out={}
    for name,items in sorted(groups.items()):
        q=result(items,name in ('all','learned','rule','trained','historical')or name.endswith('_learned'))
        q['low_score_v25']=sum(v['baseline']<=3 for v in items)
        q['low_score_v26']=sum(v['candidate']<=3 for v in items)
        q['severe_loss']=sum(v['delta']<=-4 for v in items)
        q['large_gain']=sum(v['delta']>=4 for v in items)
        out[name]=q
    if not silent:
        print('\n',label)
        for name in ['all','rule','learned','trained','historical','terminal_rule','terminal_learned','ordinary_rule','ordinary_learned','multiroom_learned','bottleneck_learned','ring_learned','open_learned']:
            q=out.get(name)
            if not q:continue
            print(f"{name:23} {q['maps']:2}m {q['games']:3}g {q['baseline']:6.3f} -> {q['candidate']:6.3f} {q['mean_delta']:+6.3f} ({q['orders']:+3}) | W/L {q['wins']:2}/{q['losses']:2} | +/-4 {q['large_gain']}/{q['severe_loss']} | low {q['low_score_v25']}/{q['low_score_v26']}",q.get('map_bootstrap95',''))
    return dict(name=label,start=start,end=end,summary=out,pairs=data)

def assemble(require=True):
    frozen()
    panels={}
    for label,start,end,count in [('diagnostic',128,192,288),('confirmation',192,256,384),('terminal_stress',508,700,48),('new_rooms',700,796,96)]:
        panels[label]=panel(label,start,end,count if require else None)
    costs=timings(TAG)
    scores=dict(variant=TAG,files=json.loads((D/f'{BUNDLE}-files.json').read_bytes()),panels=panels,timings=costs)
    p=D/'audit'/f'{TAG}-landing.json'
    p.write_text(json.dumps(scores,indent=1),encoding='utf8')
    print('ticks',costs.get('ticks'))
    for k,c in costs.items():
        if k!='ticks':print(k,c['games'],c['v25'],c['v26'])
    return scores
if __name__=='__main__':assemble('partial'not in sys.argv)


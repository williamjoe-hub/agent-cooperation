"""Map-clustered estimates and fresh end-to-end execution audits for the frozen release."""
from pathlib import Path
from collections import defaultdict
import json,hashlib,statistics,sys
import guard
guard.pause()
from report import rows,read,ROOT,quant,result
TAG="connected26"
START,END=128,192

def avg(a):
    return round(statistics.mean(a),6) if a else None

def costs(files):
    d=[read(f)for f in files]
    times=[s for r in d for s in r["timings"]]
    seconds=[r["decision"]/len(r["scores"]) for r in d]
    cpu=[sum(r["cpu"])/len(r["scores"]) for r in d]
    return dict(games=sum(len(r["scores"]) for r in d),batches=len(times),
                mean_episode=avg(seconds),mean_episode_cpu=avg(cpu),
                mean_batch=avg(times),p95_batch=quant(times,.95),p99_batch=quant(times,.99),
                peak_batch=max(times),max_sampled_commit=max(m[2] for r in d for m in r['memory']),
                longest_episode_pair_avg=max(seconds))

def timing():
    files=sorted((ROOT/(TAG+'-fresh')).glob('*.dat'))
    if not files:return {}
    checked=0
    for p in files:
        full=read(p);r=read(ROOT/TAG/p.name)
        assert not full["replay"]
        assert r["scores"]==full["scores"]
        for a,b in zip(r["traces"],full["traces"]):
            assert len(a)==len(b)==400
            for act,prior in zip(a,b):
                assert act[:10]==prior[:10],(p,checked,act,prior)
                checked+=1
    out=dict(compared_ticks=checked)
    for n in (1,2):
        paths=[p for p in files if p.name.endswith(f'-{n}.dat')]
        if not paths:continue
        out['batch'+str(n)]={"v25":costs([ROOT/'v25'/p.name for p in paths]),"candidate":costs(paths),"cases":[p.name for p in paths]}
    return out

def digest(tag,start,end):
    data=list(rows(tag,start,end))
    groups={'all':data,'primary':[z for z in data if z['class']in ('raw','task','rule')],
            'rule':[z for z in data if z['class']=='rule'],
            'learned':[z for z in data if z['class']!='rule'],
            'bc':[z for z in data if z['class'] in ('raw','task')]}
    for z in data:
        c=z['class'];m=z['map']
        if c!='rule':groups.setdefault(c,[]).append(z)
        groups.setdefault(m,[]).append(z)
        groups.setdefault(m+'_rule' if c=='rule'else m+'_learn',[]).append(z)
        if c in ('raw','task','rule'):groups.setdefault(m+'_primary',[]).append(z)
        groups.setdefault('seat'+str(z['role']),[]).append(z)
        groups.setdefault('actor_'+z['who'],[]).append(z)
    out={k:result(v,k in ('all','rule','learned','bc','primary','ppo','task','raw')or k.endswith('_learn')or k.endswith('_primary'))for k,v in groups.items()if v}
    return out,data

def save(tag=TAG,start=START,end=END):
    out,data=digest(tag,start,end)
    assert out['primary']['games']==4*(end-start)
    if start==START and end==END:
        assert out['ppo']['games']==32
        assert out['all']['games']==288
    report=dict(tag=tag,baseline='v25',range=[start,end],summary=out,
                fresh=timing()if tag==TAG else {},pairs=data)
    p=Path('audit');p.mkdir(exist_ok=True)
    (p/f'evidence-{tag}_{start}_{end}.json').write_text(json.dumps(report,indent=1),encoding='utf8')
    for k,m in out.items():
        if k.startswith('actor_'):continue
        print(f"{k:19} {m['maps']:2} / {m['games']:3} | {m['baseline']:6.3f} -> {m['candidate']:6.3f} {m['mean_delta']:+6.3f} ({m['orders']:+4}) | Maps {m['better_maps']:2}/{m['worse_maps']:2} | W/L {m['wins']:2}/{m['losses']:2}",m.get('map_bootstrap95',''))
    if report['fresh']:
        for k,m in report['fresh'].items():
            print(k,m if k=='compared_ticks' else {k0:v for k0,v in m.items()if k0!='cases'})
    return report

if __name__=='__main__':
    if len(sys.argv)>1:save(sys.argv[1],int(sys.argv[2]),int(sys.argv[3]))
    else:save()


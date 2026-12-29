"""Compute exact paired deltas for the large confirmation and stress cohorts."""
from evidence import digest,read,ROOT,costs,result,avg,quant
from pathlib import Path
import json,sys
from collections import defaultdict
import itertools
D=Path(__file__).resolve().parent

def pairs(tag,base='v25',start=192,end=256,check=True):
    summary,data=digest(tag,start,end)
    if check:
        expected=6*(end-start)
        assert len(data)==expected,(len(data),expected)
        assert summary['primary']['games']==4*(end-start)
    for name,c in [('fresh_actors',('mlp','ppo')),('old_bc',('raw','task')),('rules',('rule',))]:
        d=[v for v in data if v['class']in c]
        if not d:continue
        summary[name]=result(d,True)
        for family in ('ring','multiroom','open','bottleneck'):
            a=[v for v in d if v['map']==family]
            if a:summary[f'{family}_{name}']=result(a,True)
    for k,d in [('large_wins',[z for z in data if z['delta']>=4]),('large_losses',[z for z in data if z['delta']<=-4])]:
        summary[k]=result(d)
    return summary,data

def timings(tag,start=0,end=999):
    paths=sorted(p for p in (ROOT/(tag+'-fresh')).glob('*.dat') if start<=int(p.name[:3])<end)
    if not paths:return {}
    counts=0
    groups=defaultdict(list)
    for p in paths:
        full=read(p);ref=read(ROOT/tag/p.name)
        assert full['replay']==False
        assert full['scores']==ref['scores']
        prev=read(ROOT/'v25'/p.name)
        assert prev['replay']==False
        n=full['n']
        for role in [0,1]:
            first=[]
            for v in range(n):
                tr=full['traces'][role*n+v];other=ref['traces'][role*n+v]
                assert len(tr)==len(other)==400
                assert all(a[:10]==b[:10] for a,b in zip(tr,other)),p.name
                first.append(next((i+1 for i,r in enumerate(tr)if not r[9]),400))
                counts+=400
            cut=400*role+max(first)
            end=400*(role+1)
            row=dict(case=p.name,n=n,role=role,cut=max(first))
            for label,b in [('v25',prev),('v26',full)]:
                row[label]=dict(full=sum(b['timings'][role*400:end])/n,cpu_full=sum(b['cpu'][role*400:end])/n,
                    decisions=sum(b['timings'][cut:end])/n,cpu=sum(b['cpu'][cut:end])/n,
                    prefix=sum(b['timings'][role*400:cut])/n,peak=max(b['timings'][cut:end],default=0))
            groups[n].append(row)
    out={'ticks':counts}
    for n,cases in groups.items():
        out[str(n)]={'cases':cases,'games':len(cases)*n}
        for label in ('v25','v26'):
            values={k:avg([r[label][k]for r in cases])for k in ('full','cpu_full','decisions','cpu','prefix')}
            values['peak_post_prefix_batch']=max(r[label]['peak']for r in cases)
            values['p95_post_prefix_s_per_game']=quant([r[label]['decisions']for r in cases],.95)
            out[str(n)][label]=values
    return out

def show(name,out):
    print('\n',name)
    for k,m in out.items():
        if k.startswith('actor_') or k.endswith('_rules') or not m:continue
        print(f"{k:25} {m['maps']:2} / {m['games']:3} | {m['baseline']:6.3f} -> {m['candidate']:6.3f} {m['mean_delta']:+6.3f} ({m['orders']:+4}) | Maps {m['better_maps']:2}/{m['worse_maps']:2} | W/L {m['wins']:2}/{m['losses']:2}",m.get('map_bootstrap95',''))

def save(tag,partial=False):
    out,data=pairs(tag,check=not partial)
    stress,extra=pairs(tag,start=508,end=700,check=False)
    if not partial:
        expected=json.loads((D/'audit'/'probes26.json').read_bytes())
        assert len(extra)==len(expected['ids'])*6
    perf=timings(tag)
    report=dict(tag=tag,summary=out,stress=stress,runtime=perf,pairs=data,stress_pairs=extra)
    target=D/'audit'/f'{tag}-confirm.json'
    target.write_text(json.dumps(report,indent=1),encoding='utf8')
    show('confirmation',out)
    show('stress',stress)
    print('fresh',perf.get('ticks'))
    for k,r in perf.items():
        if k!='ticks':print(k,r['games'],r['v25'],r['v26'])
    return report
if __name__=='__main__':
    save(sys.argv[1],len(sys.argv)>2)




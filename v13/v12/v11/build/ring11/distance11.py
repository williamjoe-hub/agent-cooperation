"""Retrospective diagnostics of source-to-pot travel cost in generated rings."""
from study import D, kitchen, initial, generate, save, read
from audit11 import summary, MODES
from collections import defaultdict

def estimate():
    by_distance=defaultdict(list)
    partitions=defaultdict(list)
    rec=[]
    for tag in ('start','gen','new','confirm','stress'):
        records=(read(D/(tag+'.json'))['results'] if (D/(tag+'.json')).exists()
                 else [read(x) for x in sorted(D.glob(tag+'-*.json'))])
        for result in records:
            idx=result['idx']
            if idx<10: continue
            k=kitchen(initial(generate('ring',idx),0))
            d=min(k.link[o,p] for o in k.onions for p in k.pots)
            score={r['mode']:r['orders'] for r in result['rows']}
            pair=(score[0],score[MODES[tag]])
            by_distance[d].append(pair)
            base='extension' if tag in ('start','gen') else 'combined'
            name=result['name']
            rec.append(dict(tag=tag,map=idx,name=name,distance=d,**summary([pair])))
            for key in (tag,base,'total','partner-'+name):
                partitions[key,d>3].append(pair)
    groups={f'{key}-'+('far' if flag else 'near'):summary(pairs) for (key,flag),pairs in sorted(partitions.items())}
    costs={str(d):summary(pairs) for d,pairs in sorted(by_distance.items())}
    for key,r in list(groups.items())+list(costs.items()):
        print(key,r['pairs'],r['base'],r['candidate'],r['net'],round(r['delta'],3))
    save(D/'distance11.json',dict(groups=groups,costs=costs,rows=rec))

if __name__=='__main__':estimate()

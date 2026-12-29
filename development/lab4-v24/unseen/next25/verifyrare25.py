"""Reconcile every conditional rollout against its real peer and independent board generator."""
if __name__=='__main__':
    import resource25
    resource25.wait()
from paired25 import *
import rare25,audit25
from safebench25 import clean
from collections import Counter

def main():
    root=D/'rare'
    var=sys.argv[1]
    final=var=='pantry25'
    tag='64_128-0_5'if final else '0_64-0_5'
    groups=['test1','test2','rule']if final else ['primitive','direct','rule']
    all_maps=json.loads((root/f'geometry-{tag}.json').read_bytes())
    proposed={c['seed']for c in all_maps if c['usable']}
    encountered=set()
    for u in range(5):
        for n in (range(64,128)if final else range(64)):
            m=rare25.source(n,u)
            if rare25.geometry(m)[1]:encountered.add(rare25.seed(n,u))
    assert proposed==encountered
    counts=Counter()
    rows=[]
    for item in all_maps:
        if not item['usable']:continue
        n,u,seed=item['n'],item['u'],item['seed']
        audit25.layout=lambda v:rare25.source(v,u)
        if free_virtual()<2048:
            clean();resource25.wait()
        for pool in groups:
            who=rare25.partners(n,u,pool)
            a,b=(read(root/f'{seed}-{who}-2-{name}.dat')for name in ('aisle25',var))
            for d in (a,b):counts.update(audit25.verify(d))
            pending=compare(a,b,pool)
            for r in pending:r.update(j=seed,n=n,u=u,seed=seed,family='multiroom')
            rows.extend(pending)
        print(seed,counts['frames'],counts['orders'],mem(),flush=True)
        clean()
    if not rows:raise RuntimeError('No eligible maps')
    checks={'sha256':audit25.digest(D/(var.partition('-')[0]+'.py')),'verified':dict(counts),'selected':len(proposed),'screened':320}
    (root/f'audit-{tag}-{var}.json').write_text(json.dumps(checks,indent=2),encoding='utf8')
    print(checks,flush=True)
    for label in ('bc','rule','both'):
        selected=[r for r in rows if label=='both' or (label=='rule')==(r['pool']=='rule')]
        summary=report(selected,'aisle25',var,label)
        (root/f'summary-{tag}-{var}-{label}.json').write_text(json.dumps(summary,indent=1),encoding='utf8')
        print(label,summary['total'],flush=True)
if __name__=='__main__':main()

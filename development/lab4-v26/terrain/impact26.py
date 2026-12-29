"""Aggregate within map family, without mixing the enriched terminal-aisle stress test."""
from landing26 import *
def collect():
    frozen()
    ref=json.loads((D/'audit'/f'{TAG}-landing.json').read_bytes())
    assert ref['files']==json.loads((D/f'{BUNDLE}-files.json').read_bytes())
    sets=ref['panels']
    sets['new_rings']=panel('new_rings',803,899,96)
    primary=sets['confirmation']['pairs']
    ext=primary+sets['new_rooms']['pairs']+sets['new_rings']['pairs']
    assert len(primary)==384 and len(ext)==576
    allstats={}
    print('Independent learned results by route, excluding targeted stress')
    for k in ('multiroom','terminal','ordinary','bottleneck','ring','open'):
        allstats[k]={}
        for g,types in [('learned',('raw','task','ppo','mlp')),('trained',('ppo','mlp')),('historical',('raw','task'))]:
            items=[z for z in ext if z['class']in types and (z['map']if k=='multiroom'else z['route'])==k]
            if not items:continue
            q=result(items,True)
            allstats[k][g]=q
            print(f"{k:12} {g:11} {q['maps']:2}m {q['games']:3}g {q['baseline']:6.3f} -> {q['candidate']:6.3f} {q['mean_delta']:+6.3f} ({q['orders']:+3}) | W/L {q['wins']:2}/{q['losses']:2}",q.get('map_bootstrap95',''))
    ref['independent_routes']=allstats
    # A topology-only bypass exactly reproduces V25 on that topology. These are
    # post-hoc estimates on the same data and must not be sold as new tests.
    variants={}
    print('Post-hoc bypass estimates, confirmation data only')
    for name,skip in [('full',()),('defer_ordinary',('ordinary',)),('terminal_bottleneck',('ordinary','ring')),('bottleneck_only',('ordinary','ring','terminal'))]:
        items=[r if r['route']not in skip else dict(r,candidate=r['baseline'],delta=0,same_actions=True,unchanged=True)for r in primary]
        q=result(items,True)
        variants[name]=q
        print(name,q['games'],q['orders'],q['mean_delta'],q.get('map_bootstrap95'))
    ref['post_hoc_options']=variants
    (D/'audit'/f'{TAG}-impact.json').write_text(json.dumps(ref,indent=1),encoding='utf8')
    return ref
if __name__=='__main__':collect()


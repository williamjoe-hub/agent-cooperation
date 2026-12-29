"""Disjoint new-map and from-scratch cross-play panel for the frozen release only."""
from design24 import *
from scratchbench24 import Actor, target
NATIVE_MAPS=(16604912,16605199)
EVAL['dawn']=(1834408,NATIVE_MAPS)
def maps24(suite):
    assert suite=='dawn'
    return public()+[dict(generate(f,s),split='new')for f in FAMILIES for s in NATIVE_MAPS]
def third(m,i):
    if i in (2,8,16,17):return NAMES[(i+1)%3]
    return 'wide-5-200' if i<10 else 'terrain-5-144'
def actor_names(suite,m,i):
    assert suite=='dawn'
    if i<10:return ('balanced','delivery',third(m,i))
    return (('balanced','patient','delivery')[i%3],third(m,i))
def actorsig(name,i):
    if '-'in name:return sha(target(name,i))
    if name in NAMES:return sha(D/f'{name}.npz')
    return sha(R/'base/policy_lib.py')
def opponent(n,m,seeds,i):
    if '-'in n:return Actor(m,n,seeds,i)
    import lab24
    return lab24.opponent(n,m,seeds,i)

def rows24(suite,i,m):
    names=actor_names(suite,m,i)
    assert len(names)==len(set(names))==3-(i>=10)
    cfg=ev.seed_config(EVAL[suite][0]+i,m)
    return [dict(map=m['id'],family=m['family'],split=m['split'],policy='final',partner=n,role=r,**cfg)
            for n,r in [('self',-1)]+[(x,j)for x in names for j in (0,1)]]
def meta(suite):
    maps=maps24(suite)
    assert len({tuple(m['grid'])for m in maps+training_maps()[10:]})==30
    panels=[[(s,actorsig(s,i))for s in actor_names(suite,m,i)]for i,m in enumerate(maps)]
    return dict(suite=suite,panels=panels,design=sha(D/'dawn24.py'),hold=sha(D/'holdout-design.json'),maps=maps,
                 partners=sha(Z/'partner6.py'),arena=sha(legacy.Q/'src/arena/engine.py'),eval=sha(V/'src/evaluate.py'))



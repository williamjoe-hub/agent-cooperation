"""Locked evaluation designs. Every match reads only its own observed transitions."""
from hold24 import *
from collections import Counter
import evaluate as ev
EVAL={'learn':(1917548,TEST),'mixed':(1148301,(11894649,11894710)),'flight':(1356482,(13247901,13247982)), 'mirror':(1583097,(14581241,14581301))}
def maps24(suite):
    return public()+[dict(generate(f,s),split='new')for f in FAMILIES for s in EVAL[suite][1]]
def actor_names(suite,m,i):
    natural=('balanced','delivery','patient')
    if suite=='learn':return NAMES if i<10 else NAMES[1:]
    if suite=='mixed':
        if i<10:return 'balanced','patient',NAMES[i%3]
        return 'delivery',NAMES[(i+1)%3]
    if suite=='flight':
        trial=6 if i<10 else 9
        stranger=f'pg24_{trial}'if m['family']!='handoff' or i==3 else NAMES[(i+2)%3]
        if i<10:return 'balanced','delivery',stranger
        return natural[i%3],stranger
    if suite=='mirror':
        novel=10 if i>=10 else 7
        stranger=f'pg24_{novel}'if m['family']!='handoff' or i==3 else NAMES[i%3]
        second='pg24_8' if i<10 and i not in (2,8)else NAMES[(i+2)%3]
        if i<10:return 'patient',stranger,second
        return stranger,second
    raise ValueError(suite)
def actorsig(name,i):
    if name in NAMES:return sha(D/f'{name}.npz')
    if name.startswith('pg'):return sha(pgroot(name[2:])/f'rl{i}.npz')
    return sha(R/'base/policy_lib.py')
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
    return dict(suite=suite,panels=panels,design=sha(D/'design24.py'),hold=sha(D/'holdout-design.json'),maps=maps,
                 partners=sha(Z/'partner6.py'),arena=sha(legacy.Q/'src/arena/engine.py'),eval=sha(V/'src/evaluate.py'))



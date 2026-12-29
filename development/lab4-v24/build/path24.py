"""Full-size development suite. All partners here belong to a local development pool."""
from design24 import *
import lab24
from frontier24 import board,warm,rival
EVAL['path']=(1662693,(9118558,9119259))
def jn(i):
    f=FAMILIES[(i-10)//2]
    return ('open','ring','bottleneck','multiroom').index(f)+4*(i%2+2)
def maps24(suite):
    assert suite=='path'
    generated=[]
    for i in range(10,20):
        f=FAMILIES[(i-10)//2]
        b=board(jn(i)) if f!='handoff' else generate(f,EVAL['path'][1][i%2])
        generated.append(dict(b,split='new'))
    return public()+generated
BC=('delta','kiwi','bronze','tide','mint','glow','lagoon','lime','quartz')
RULE=('balanced','delivery','patient')
def actor_names(suite,m,i):
    if i<10:
        partner=('pg24_16','pg24_17')[i%2] if i not in (2,3,8) else BC[(i+5)%9]
        return RULE[i%3],BC[i%9],partner
    return RULE[i%3],('adjusted' if m['family']!='handoff' else BC[i%9])
def actorsig(name,i):
    if name=='adjusted':return sha(warm(jn(i)))
    if name.startswith('pg'):return sha(pgroot(name[2:])/f'rl{i}.npz')
    if name in BC:return sha(D/'records/outside'/f'0_{name}.npz')
    return sha(R/'base/policy_lib.py')
def opponent(n,m,seeds,i):
    if n=='adjusted':return rival(jn(m),n,seeds,i)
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
    return dict(suite=suite,panels=panels,design=sha(D/'path24.py'),hold=sha(D/'holdout-design.json'),maps=maps,
                 partners=sha(Z/'partner6.py'),arena=sha(legacy.Q/'src/arena/engine.py'),eval=sha(V/'src/evaluate.py'))



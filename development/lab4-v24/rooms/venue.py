"""Lock the recovery policy and fresh partner hashes before starting the new comparison."""
from observe import D,R,HARBOR,MARINA,RULE,WARM,MOSAIC,OYSTER,read,save,sha
from tabulate import SAMPLED
from pathlib import Path
DEST=D/'rescue'
HOLD='wharf'
ARMS=('base','delta','nominal-raw-0','second-raw-0')
CONFIG=dict(m=9,initial=20534371,stride=27581,episodes_per_role=12,steps=400,roles=[0,1])
def files():
    paths=[D/'supper'/'agent'/f for f in ('tureen24.py','banquet24.npz')]
    paths += [R/'base'/'oj.zip',R/'candidates'/'delta'/'oj.zip',D/'release'/'agent'/'brigade24.py']
    primary=read(D/'supper'/'protocol.json')
    assert all(primary['files'][f.relative_to(R).as_posix()]==sha(f) for f in paths)
    paths += [D/'rescue'/'agent'/'rescue24.py']
    paths += [D/f for f in ('observe.py','assay.py','tabulate.py','outliers.py','outbc.py','nominal.py','second.py','venue.py','tally.py','pier.py')]
    return {f.relative_to(R).as_posix():sha(f)for f in paths}
def prepare():
    stamp=dict(CONFIG,arms=list(ARMS),files=files(),primary='harbor',validation_bc='marina',
        development=list(WARM+MOSAIC+OYSTER),
        held_out_warm={n:sha(D/'stockroom'/n/'rl9.npz')for n in HARBOR},
        held_out_bc={n:sha(D/'brasserie'/(n+'.npz'))for n in MARINA},
        regression=list(SAMPLED+RULE),
        evaluation='Complete 400-step paired kitchen simulations with both roles, alternating initial positions and serial model loads.',
        contrasts=['rescue vs nominal','rescue vs delta','rescue vs V22-S','nominal vs delta','nominal vs V22-S'],
        focus='First compare warm policy gradient order counts and zero-order frequency. Audit BC and previous scratch/rule conditions separately.',
        independence='New seeds and weights from existing local recipes. The recipes and validation design were chosen after earlier development.')
    dest=DEST/'protocol.json'
    if dest.exists():assert read(dest)==stamp
    else:
        assert not (D/HOLD).exists()
        save(dest,stamp)
    print('protocol',sha(dest),flush=True)
    return stamp
if __name__=='__main__':prepare()


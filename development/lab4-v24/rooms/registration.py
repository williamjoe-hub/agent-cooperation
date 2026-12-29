"""Record the release hashes and the independent evaluation protocol before testing."""
from assay import D,R,GARDEN,CHECK,RESERVE,RULE,WARM,read,save,sha
from tabulate import SAMPLED
import json
def states():
    files=[D/'supper'/'agent'/f for f in ('tureen24.py','banquet24.npz')]
    files += [R/'base'/'oj.zip',R/'candidates'/'delta'/'oj.zip',D/'release'/'agent'/'brigade24.py']
    assert sha(files[-1])=='acbc75df54e882c8d6f71e1d4656941839b1c1e37700d20519bcee5462b90571'
    files += [D/f for f in ('assay.py','paired.py','tabulate.py','newwarm.py','newpeers.py')]
    return {f.relative_to(R).as_posix():sha(f)for f in files}
def prepare():
    protocol=dict(
        files=states(),m=9,episodes_per_role=12,steps=400,roles=[0,1],initial=56391857,stride=18913,
        held_out_warm=list(CHECK+GARDEN),held_out_bc=list(RESERVE),regression=list(SAMPLED+RULE),
        new_warm={n:sha(D/'stockroom'/n/'rl9.npz')for n in GARDEN},
        new_bc={n:sha(D/'freshpool'/(n+'.npz'))for n in RESERVE},
        selection='booth 502 chosen before evaluation. Uses observable states and preserves the earlier gate.',
        development=list(WARM))
    dest=D/'supper'/'protocol.json'
    if dest.exists():
        assert read(dest)==protocol
    else:
        assert not(D/'postcard').exists()
        save(dest,protocol)
    print('protocol',sha(dest))
if __name__=='__main__':prepare()

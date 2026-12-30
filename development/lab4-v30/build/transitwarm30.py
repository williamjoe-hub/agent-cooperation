"""Initialize directional transport priors for ablation. The zero row exactly preserves the old policy."""
from transittrain30 import parameters,model_split
from setup30 import *
import argparse
from types import SimpleNamespace
def init(actor,tick,name):
    path=HOME/'nets'/name
    assert not path.exists()
    path.mkdir()
    current=parameters(SimpleNamespace(load=actor,at=tick,seed=35185))
    source=HOME/'nets'/actor/f'net{tick}.npz'
    cfg=dict(actor=actor,tick=tick,reference=sha(source),program=memo([P/x for x in ('transitwarm30.py','transittrain30.py','transitmap30.py')]),profiles={},checkpoints={})
    for j,goals in enumerate(({}, {2:1.75}, {2:4.}, {1:1.5,2:1.5}, {0:.95,2:1.,4:1.}, {3:1.55,5:1.55}, {2:1.25,8:1.25},
        {1:.71,2:1.,3:.6,8:.62,15:.5}, {12:.6,13:1.,14:.8,15:1.2}, {2:-1.45}, {0:2.3}, {4:1.3,5:1.9,2:.7})):
        w=model_split(current.copy())
        for index,strength in goals.items():w['c'][256+index]=strength
        f=path/f'net{j}.npz'
        np.savez_compressed(f,**w)
        cfg['profiles'][j]=goals
        cfg['checkpoints'][j]=sha(f)
    save(path/'current.json',cfg)
    print('generated',name,len(cfg['profiles']),flush=True)
if __name__=='__main__':
    budget(2200)
    init(sys.argv[1],int(sys.argv[2]),sys.argv[3])

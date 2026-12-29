"""Anonymous handoff layouts. Pair the same two spawns and player order against each policy."""
from lab27 import *
import bench27 as bench
from bench27 import RULES,BC,terrain
def names(study,m):
    assert study.startswith('isle') and m%5==3
    peers=sorted((D/'partners').glob(f'peer_{m}_*'))
    assert peers
    u=peers[0]
    name='live'+u.name.split('_')[-1]+'-'
    net=sorted(int(p.stem[3:])for p in u.glob('net*.npz'))
    i=(m-53)//5
    return {'ppo':[name+str(epoch)for epoch in [net[0],net[-1]]],
        'rule':[RULES[i%3]],'bc':[BC[(i+2)%len(BC)]],'rules':list(RULES)}
def geometry(study,m):
    spec=terrain(m)
    assert spec['family']=='handoff'
    return m,spec
bench.names=names;bench.geometry=geometry
if __name__=='__main__':bench.run(bench.args())

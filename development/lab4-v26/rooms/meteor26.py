"""Generate independent public-board BC chefs for a locked evaluation group.

This script edits no imported file. It reuses V23's local BC recipe in a fresh
function namespace, including its self-generated boards, random teacher mix and
two-sided action labels. Each fit has independent boards and network parameters.
"""
from pathlib import Path
import sys, types, json
from b26 import guard, V, W, SRC
sys.path.append(str(V))
from lab24 import legacy, generate, public, FAMILIES, save, sha, read
sys.path[:0]=[str(W),str(SRC)]
D = Path(__file__).resolve().parent
OUT = D / "freshpool"
def config(group, index):
    g = int(group)
    p = 3*g + index
    seed = 1178851293 + 138371*p
    choices = ((3, 2, 4, 1, 0, 5, 2, 1, 5, 0), (4, 5, 1, 0, 2, 3, 1, 2, 1, 4), (1, 2, 3, 5, 5, 4, 3, 2, 0, 4), (5, 4, 0, 3, 5, 3, 3, 4, 1, 1))
    return dict(teacher="meteor_%d_%d"%(g,index),seed=seed,
                width=([80,56],[88,64],[80,48])[index],
                epochs=(21,22,24)[index] + (g-1),
                nav=("distance","pose","direct")[index],
                noise=((.049,.047,.042),(.026,.053,.036),(.061,.041,.053),(.041,.035,.024))[g][index],
                temperature=((.925,.99,.98),(.925,.99,.98),(.99,1.01,1.035),(.87,.91,.93))[g][index],
                joint_demos=((5,6,7),(7,5,8),(4,7,6),(7,7,8))[g][index],
                exploration=((.083,.139,.127),(.078,.133,.112),(.112,.135,.164),(.086,.091,.113))[g][index],
                options=choices[g],map_seeds=(seed+924119,seed+924121))
def build(g,j,force=False):
    cfg=config(g,j)
    path=OUT/(cfg['teacher']+'.npz')
    metadata=path.with_suffix('.json')
    OUT.mkdir(exist_ok=True)
    if not force and path.exists() and metadata.exists():
        data=read(metadata)
        assert data['weights']==sha(path) and data['config']==json.loads(json.dumps(cfg))
        return data['name'],data['weights']
    def getconf(i):
        assert i==j
        return cfg
    def maps():
        return public()+[generate(f,s) for s in cfg['map_seeds'] for f in FAMILIES]
    ns=dict(legacy.train.__globals__)
    ns.update(D=OUT,OPTIONS=cfg['options'],config=getconf,training_maps=maps)
    train=types.FunctionType(legacy.train.__code__,ns)
    return train(j)
def peer(name,seeds,i):
    _,g,j=name.split('_')
    c=config(int(g),int(j))
    assert c['teacher']==name
    f=OUT/(name+'.npz')
    assert read(f.with_suffix('.json'))['weights']==sha(f)
    if j=='2':
        from neural_partner import Neural
        a=Neural(f,c['temperature'],c['noise'])
    else:
        a=legacy.frozen(name,OUT)
    a.reset(seeds,i)
    return a
if __name__=='__main__':
    for g in map(int,sys.argv[1:]):
        for j in range(3):
            guard(4200);print(build(g,j),flush=True)


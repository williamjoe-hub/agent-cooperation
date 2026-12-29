"""Isolate evaluation-only partner data from the production code and training inputs."""
from pathlib import Path
import json,numpy as np,hashlib
D=Path(__file__).resolve().parent;W=D.parents[1]
target=D/'replay'
target.mkdir(exist_ok=True)
def paths():
    out={}
    for v,label in [(20,('lagoon','lime','quartz')),(21,('fjord','apricot','jasper')),(22,('delta','kiwi','bronze'))]:
        root=W/('lab4-v'+str(v)+('-r'if v<22 else''))/'build'
        for n in label:
            path=root/(n+'.npz')
            info=json.loads((root/(n+'.json')).read_bytes())
            assert info['weights']==hashlib.sha256(path.read_bytes()).hexdigest()
            out[n]=path,info['config']
    for ver,trial in ((19,0),(20,0),(21,0),(22,0),(24,1),(24,2)):
        root=W/('lab4-v'+str(ver)+('-r'if ver in(20,21)else''))/'build'/'validation'
        if trial:root/=f'trial{trial}'
        path=root/'rl9.npz'
        info=json.loads((root/'rl9.json').read_bytes())
        assert info['archive']==hashlib.sha256(path.read_bytes()).hexdigest()
        out[f'{ver}_{trial}']=path,dict(nav='pg',temperature=1.,noise=0.)
    return out
def prepare():
    mem={};cfg={}
    for name,(path,c)in paths().items():
        cfg[name]={q:c[q] for q in ('nav','temperature','noise')}
        if c['nav']=='pg':names=('actor_0.kernel','actor_0.bias','actor_1.kernel','actor_1.bias','policy.kernel','policy.bias')
        else:names=[f'w{i}'for i in range(6)]
        with np.load(path,allow_pickle=False)as z:
            for j,key in enumerate(names):mem[name+'_'+str(j)]=z[key]
    np.savez_compressed(target/'partners.npz',**mem)
    (target/'partners.json').write_text(json.dumps(cfg,indent=1))
    board=json.loads((D.parent/'public-maps.json').read_bytes())[9]
    (target/'kitchen.json').write_text(json.dumps(board,indent=1))
if __name__=='__main__':prepare()

"""Record origin hashes of local older models without bundling the old projects."""
from pathlib import Path
import json,hashlib
D=Path(__file__).resolve().parent
W=D.parents[1]
models={}
def add(ver,name,purpose):
    root=W/('lab4-v'+str(ver))/'build'
    src=root/(name+'.npz')
    meta=json.loads((root/(name+'.json')).read_bytes())
    rec=models.setdefault(name,dict(source='/'.join(src.relative_to(W).parts),sha256=hashlib.sha256(src.read_bytes()).hexdigest(),kind=meta['config']['nav'],use=[]))
    rec['use'].append(purpose)
for v,names in [('11',('birch','cedar','oak')),('12',('clerk','runner')),('13',('pilot','sous')),('16',('rose','mango'))]:
    for name in names:add(v,name,'episode_likelihood')
for v,names in [('14',('sienna','steel','sky')),('15-r',('lilac','peach','indigo')),('16',('rose','mango','azure')),('17',('coral','luna','pine')),('18',('clay','olive','flint')),('19',('mint','tide','glow'))]:
    for i,name in enumerate(names):
        use='pose_transition' if i==0 else 'direct_transition' if i==2 and v in ('17','18','19')else 'archived_not_selected'
        add(v,name,use)
out=D/'standalone/train/model-sources.json'
out.write_text(json.dumps(models,indent=1,ensure_ascii=False))
print('sources',len(models))

"""Export independent BC partners to a C++ simulator for fast development screens."""
from pathlib import Path
import numpy as np,sys,json,hashlib
D=Path(__file__).resolve().parent
R=D.parent
meta=R/'multi/standalone/replay'
profiles=json.loads((meta/'partners.json').read_bytes())
weights={}
with np.load(meta/'partners.npz',allow_pickle=False)as f:
    for n,c in profiles.items():
        if c['nav']=='pg':continue
        weights[n]=[f[f'{n}_{j}']for j in range(6)]
old=R.parent/'lab4-v23/build'
names=['amber','opal','slate','jade','lake','ocean']
for n in names:
    data=json.loads((old/(n+'.json')).read_bytes())
    profiles[n]=data['config']
    file=old/(n+'.npz')
    assert data['weights']==hashlib.sha256(file.read_bytes()).hexdigest()
    with np.load(file,allow_pickle=False)as f:weights[n]=[f[f'w{j}']for j in range(6)]
board=(R/'multi/fit2.text').read_text().splitlines()[:314]
assert board[-1]=='6'
with (D/'test.bin').open('wb')as out:
    for nav in ('pose','distance','direct'):
        entries=[n for n in weights if profiles[n]['nav']==nav]
        assert len(entries)==5
        print(nav,entries)
        for n in entries+entries[:1]:
            w=weights[n];c=profiles[n];temp=float(c['temperature']);noise=float(c['noise'])
            if nav=='direct':
                for x in w:x.astype('f').tofile(out)
                np.array([temp,noise],'f').tofile(out)
            else:
                board.append(f'{len(w[1])} {len(w[3])} {temp} {noise}')
                for x in w:board.append(' '.join(map(str,x.ravel().tolist())))
(D/'test.text').write_text('\n'.join(board)+'\n')


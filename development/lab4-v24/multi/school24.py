"""Package a second independently trained, low-exploration roster."""
from pathlib import Path
import numpy as np,json,hashlib
D=Path(__file__).resolve().parent
def school(path):
    arr={}
    group=[('coral','clay','mint'),('luna','olive','tide'),('pine','flint','glow')]
    for g,names in enumerate(group):
        for u,name in enumerate(names):
            folder=D.parents[1]/f'lab4-v{17+u}'/'build'
            cfg=json.loads((folder/(name+'.json')).read_bytes())
            f=folder/(name+'.npz')
            assert hashlib.sha256(f.read_bytes()).hexdigest()==cfg['weights']
            prefix=f'p{g}_{u}_'
            with np.load(f)as z:
                for j in range(6):arr[prefix+str(j)]=z['w'+str(j)]
            arr[prefix+'scale']=np.asarray([cfg['config']['temperature'],cfg['config']['noise']])
    np.savez(path,**arr)
if __name__=='__main__':school(D/'school24.npz')

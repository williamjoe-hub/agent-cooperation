"""Map existing m9 model-state visitation and modal planning trajectories into the graph."""
from pathlib import Path
import sys,json,numpy as np,hashlib
D=Path(__file__).resolve().parent
R=D.parent
record=np.dtype('u8,u4,u4')
def convert(keys):
    a=(keys>>34)<<30
    a|=((keys>>25)&511)<<22
    a|=((keys>>16)&511)<<14
    a|=np.minimum((keys>>13)&7,3)<<12
    a|=np.minimum((keys>>10)&7,3)<<10
    a|=keys&1023
    return a
def pack(name,key,act,count,old=True):
    dataset=np.empty(len(key),record)
    dataset['f0']=convert(key) if old else key
    dataset['f1']=act
    dataset['f2']=count
    path=D/(name+'.prior')
    dataset.tofile(path)
    print(name,len(dataset),hashlib.sha256(path.read_bytes()).hexdigest())
def convert_old():
    for tag,stem in [('rule','regular'),('pose','updated'),('distance','near'),('direct','exact')]:
        row=np.fromfile(R/'multi'/(stem+'.data'),dtype=record)
        row=row[row['f2']>=2]
        pack(tag,row['f0'],row['f1'],row['f2'])
    with np.load(R/'base/service22.npz',allow_pickle=False)as f:
        print([k for k in f.files if k.startswith('k9_')])
        for key in f.files:
            if not key.startswith('k9_'):continue
            keys=f[key]
            actions=f['a'+key[1:]]
            valid=keys<1<<57
            print(key,int(valid.sum()),len(keys))
            pack(key[3:],keys[valid],actions[valid],np.full(int(valid.sum()),2))
def convert_paths(tag,*files):
    vals=np.concatenate([np.fromfile(D/p,'u8,u4,u1,u1,u2') for p in files])
    pack(tag, vals['f0'],vals['f2'],np.full(len(vals),225),False)
if __name__=='__main__':
    if len(sys.argv)==1:convert_old()
    else: convert_paths(*sys.argv[1:])

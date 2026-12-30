"""Combine complete checkpoints along one trajectory, preserving the amount of prior motion."""
from setup30 import *
def merge(parent,name,recipe):
    orig=HOME/'nets'/parent;out=HOME/'nets'/name
    meta=read(orig/'current.json')
    out.mkdir(exist_ok=True)
    record=out/'current.json'
    info=read(record)if record.is_file()else dict(checkpoints={},source=sha(__file__),parent=parent,recipes={})
    assert info['source']==sha(__file__) and parent==info['parent']
    for j,ticks in enumerate(recipe,1):
        mats={}
        saved=[]
        for k in ticks:
            file=orig/f'net{k}.npz';stamp=sha(file)
            assert stamp==meta['checkpoints'][str(k)]
            saved.append([int(k),stamp])
            with np.load(file)as m:
                for u in m.files:mats.setdefault(u,[]).append(m[u])
        f=out/f'net{j}.npz'
        if str(j)in info['checkpoints']:
            assert info['recipes'][str(j)]==saved and sha(f)==info['checkpoints'][str(j)]
        else:
            np.savez_compressed(f,**{k:np.mean(v,axis=0,dtype='d').astype('f')for k,v in mats.items()})
            info['recipes'][str(j)]=saved;info['checkpoints'][str(j)]=sha(f)
            save(record,info)
if __name__=='__main__':
    merge('carousel','atoll',[[9200,9600],[9200,9600,11600],[9200,11600],[9600,11600],[9200,9600,10400,11200,11600,12000],[11600,12000],[8800,9200,9600],[9200,9200,9600,11600],[10400,11200,11600]])


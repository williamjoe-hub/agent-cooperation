"""Pool EMA checkpoints that descended from the same initial controller.

Task layers are averaged around their common warm start. Traffic parameters are
copied from the motion specialists. Scaling a steering model by the share of
a non-steering actor would unintentionally alter the learned right of way.
"""
from setup30 import *
import argparse
def parse(key):
    parent=key.rstrip('0123456789');tick=key[len(parent):]
    d=HOME/'nets'/parent
    meta=read(d/'current.json')
    path=d/('net'+tick+'.npz')
    assert sha(path)==meta['checkpoints'][tick]
    return parent,path,meta
def blend(tag,step,pieces,require):
    w={};n=0;steer=0;history={}
    for key,a in pieces.items():
        assert a>0
        parent,path,desc=parse(key)
        if require:assert desc['initial']==require or sha(path)==require
        history[key]=[sha(path),float(a)]
        with np.load(path,allow_pickle=False)as x:
            assert len(x['A'])in (896,1088)
            dim=len(x['A']);out=x['c'].size
            assert (dim,out)in ((896,96),(1088,144))
            for k in 'AaBbCc':
                shape={'A':(1088,128),'a':(128,),'B':(128,64),'b':(64,),'C':(64,144),'c':(144,)}[k]
                if k not in w:w[k]=np.zeros(shape,'d')
                w[k][tuple(slice(q)for q in x[k].shape)]+=x[k]*a
            n+=a
            if dim==1088:steer+=a
    assert steer
    for k in w:w[k]/=n
    w['A'][896:]*=n/steer
    w['C'][:,96:]*=n/steer;w['c'][96:]*=n/steer
    p={k:t.astype('f')for k,t in w.items()}
    target=HOME/'nets'/tag;target.mkdir(exist_ok=True)
    out=target/f'net{step}.npz';record=target/'current.json'
    meta=read(record)if record.exists()else {'initial':require,'recipe':sha(__file__),'checkpoints':{},'mixtures':{}}
    assert meta['initial']==require and meta['recipe']==sha(__file__)
    if str(step)in meta['mixtures']:
        assert sha(out)==meta['checkpoints'][str(step)] and history==meta['mixtures'][str(step)]
    else:
        np.savez_compressed(out,**p)
        meta['checkpoints'][str(step)]=sha(out);meta['mixtures'][str(step)]=history
        save(record,meta)
    print(tag,step,','.join(pieces.keys()),flush=True)
def main():
    ref=sha(parse('jasmine8000')[1])
    for j,parts in enumerate([
      {'petal4500':1,'mangrove3200':1},
      {'petal4500':2,'mangrove3200':1},
      {'petal4500':1,'mangrove3200':2},
      {'petal4500':1,'petal8000':1,'mangrove3200':2},
      {'mangrove2000':1,'mangrove2400':1,'mangrove2800':1,'mangrove3200':1},
      {'mangrove3200':1,'mangrove4000':1,'mangrove4800':1,'mangrove5600':1},
      {'mangrove3200':1,'mangrove4000':1,'mangrove4800':1,'mangrove5600':1,'petal4500':2,'petal8000':2},
      {'mangrove3200':1,'mangrove4400':1,'mangrove5600':1,'mangrove6400':1,'petal4500':1,'jasmine8000':1},
    ]):blend('seaglass',1+j,parts,ref)
if __name__=='__main__':main()


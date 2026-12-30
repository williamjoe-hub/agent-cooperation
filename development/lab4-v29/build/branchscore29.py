"""Replay frozen public observations with different confidence margins for the action judge."""
from branchlearn29 import *
from rank29 import data
import rank29
SETTINGS={0:(100.,0.,0.,0.),1:(.035,.033,2.25,0),2:(.012,.018,3.,0),3:(.006,.02,5.,0),
          4:(.006,.012,4.,278),5:(0.,.025,6.,311),6:(.012,.01,1.8,210),7:(.003,.002,1.5,0),
          8:(.01,.008,4.,350),9:(.01,0,3.,0),10:(.008,.002,4.,325),11:(0,.055,10.,198)}
def param(m,key,epoch,idx):
    root=BUILD/'nets'/key
    info=read(root/'current.json')
    assert info['config']['m']==m
    init=get_net(anchor(m,info['config']['prior']),m)
    path=root/f'net{epoch}.npz'
    assert sha(path)==info['checkpoints'][str(epoch)]
    with np.load(path)as f:p=[f[k]for k in 'AaBbCc']
    arr=tr.joined(init+p+[np.asarray(SETTINGS[idx],'f')])
    return arr
def run(a,st):
    names,paths,meta,post,q,info,hz,u,base,g=data(a.m,st)
    dll=entry(a.m)
    tr.file=lambda m,name:paths[names.index(name)]
    tr.setup(dll,a.m,names);install(dll,a.m)
    n=len(g);root=WORK/'studies'/'fork';root.mkdir(exist_ok=True)
    signature=read(BUILD/'nets'/a.name/'current.json')
    shake=signature['config']['shake']
    for tick in a.at:
        for idx in a.settings:
            dst=root/f'{a.m}-{st}-{a.name}-{tick}-{idx}.npz'
            if dst.exists():continue
            w=param(a.m,a.name,tick,idx)
            budget(2275)
            z=np.zeros((n,6),'i2')
            ret=dll.pairedReplay(n,info.ctypes.data,u.ctypes.data,hz.ctypes.data,w.ctypes.data,z.ctypes.data,None,shake)
            assert 0<=ret<40
            delta=z[:,0]-base
            if idx==0 and signature['config']['prior']=='anchor'and a.m==9:assert not np.any(delta),int(delta.sum())
            np.savez_compressed(dst,res=z,delta=delta,at=info[:,2],names=np.take(names,info[:,1]),g=g,head=inbytes(w.tobytes()))
            print(a.m,st,a.name,tick,idx,'gain',int(delta.sum()),'change',int((delta!=0).sum()),*(str(k)+'%+d'%delta[g==k].sum()for k in np.unique(g)),flush=True)
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('m',type=int);ap.add_argument('name')
    ap.add_argument('--at',type=int,nargs='+',required=True)
    ap.add_argument('--settings',type=int,nargs='+',default=[0,1,2,3,4,5,6,7,8,9,10,11])
    ap.add_argument('--st',nargs='+',default=['chalk','stove','rust'])
    a=ap.parse_args()
    for st in a.st:run(a,st)


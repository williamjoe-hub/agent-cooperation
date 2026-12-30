"""Check progress of alternative choices on frozen, paired development trajectories."""
from trialfit29 import *
from schedulescore29 import data
THRESH={0:(100.,0.),1:(.040,.012),2:(.110,.025),3:(.18,.025),4:(.31,.023),5:(.061,.051),6:(.18,.065),7:(.30,.054),8:(.45,.021)}
def run(a,st):
    m=a.m
    names,paths,meta,post,q,info,logs,u,base,g=data(m,st)
    dll=load_dll(m,None)
    tr.file=lambda m,name:paths[names.index(name)]
    tr.setup(dll,m,names);install(dll,m)
    n=len(g);where=WORK/'studies'/'policytrial';where.mkdir(exist_ok=True)
    signature=where/f'prefix_{m}_{st}.npz'
    if not signature.exists():np.savez_compressed(signature,g=g,names=np.take(names,info[:,1]),base=base,roles=info[:,0],post=post,meta=meta,q=q,t=info[:,2])
    for key in a.nets:
        name,*levels=key.split(':')
        folder=BUILD/'nets'/name
        desc=read(folder/'current.json')
        assert desc['config']['m']==m
        assign(dll,m,desc['config']['actor'])
        for step,digest in desc['checkpoints'].items():
            if levels and step not in levels:continue
            path=folder/f'net{step}.npz'
            assert sha(path)==digest
            with np.load(path)as net0:param=tr.joined([net0[k]for k in 'AaBbCc'])
            for method in a.thresh:
                if (int(step)>0)==(method==0):continue
                cutoff,slope=THRESH[method]
                dst=where/f'{m}_{st}_{name}_{step}_0_{method}.npz'
                if dst.exists():
                    assert str(np.load(dst)['hash'])==digest;continue
                res=np.zeros((n,6),'i2')
                budget(2200)
                now=time.perf_counter()
                status=dll.trialReplay(n,info.ctypes.data,u.ctypes.data,logs.ctypes.data,param.ctypes.data,res.ctypes.data,None,cutoff,slope)
                assert 0<=status<40,(status,res[:,2].sum())
                change=res[:,0]-base
                np.savez_compressed(dst,hash=digest,res=res,delta=change)
                print(m,st,name,step,method,round(time.perf_counter()-now,2),'delta',int(change.sum()),'changed',int(res[:,4].sum()),*(str(v)+'%+d'%change[g==v].sum() for v in np.unique(g)),flush=True)
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('m',type=int);ap.add_argument('nets',nargs='+')
    ap.add_argument('--thresh',nargs='+',type=int,default=[0,1,2,3,4,5])
    ap.add_argument('--st',nargs='+',default=['stove','rust','chalk'])
    a=ap.parse_args()
    for st in a.st:run(a,st)


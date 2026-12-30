"""Local replay of observation-based plan variants against the same stochastic actions."""
import sys, os
from pathlib import Path
HERE=Path(__file__).resolve().parent
OLD=HERE.parents[2]/'lab4-v29'/'build'
sys.path.insert(0,str(OLD))
from advance29 import *
os.environ["TEMP"]=os.environ["TMP"]=str(HERE)
start_time=time.perf_counter()
ROOT=HERE/'coach'
def pin():
    dll=c.CDLL(str(BUILD/'gallery29coach.dll'))
    for fn,args,ret in [('prepare24',[tr.I,tr.I,tr.I,tr.U,tr.U,tr.I],tr.I),('setup25',[],None),('bank24',[tr.I,tr.U],None),
                       ('coach29',[tr.I]+[tr.U]*6+[tr.I],tr.I)]:
        entry=getattr(dll,fn);entry.argtypes=args;entry.restype=ret
    return dll
def policy(net):
    if net=='anchor':
        x=get_net(pretrained(9),9)
        x[5][18:24]=-120
    else:
        tag=net.rstrip('0123456789');tick=net[len(tag):]
        x=get_net(BUILD/'nets'/tag/f'net{tick}.npz',9)
    return tr.joined(x)
def group(a,st):
    budget(3220)
    names,paths,meta,post,q,info,logs,u,base,g=data(9,st)
    dll=pin();m=9;tr.file=lambda m,name:paths[names.index(name)]
    tr.setup(dll,m,names);install(dll,m)
    net=policy(a.net)
    keep=np.where(info[:,2]<400)[0]
    if a.groups:keep=keep[np.isin(g[keep],a.groups)]
    if a.skip>1:keep=keep[a.offset::a.skip]
    info,logs,u,base,g=[np.ascontiguousarray(x[keep])for x in (info,logs,u,base,g)]
    n=len(g)
    if not n:return
    targets=np.take(names,info[:,1])
    print(st,n,dict(zip(*np.unique(g,return_counts=True))),flush=True)
    folder=ROOT/(a.out+'_'+st)
    folder.mkdir(exist_ok=True,parents=True)
    prefix=folder/'roster.npz'
    if prefix.exists():
        p=np.load(prefix);assert np.array_equal(p['keep'],keep) and str(p['net'])==a.net
    else:np.savez_compressed(prefix,keep=keep,names=targets,g=g,base=base,net=a.net,role=info[:,0])
    prior=None;t0=time.perf_counter()
    for z,cfg in enumerate(dict.fromkeys([0]+a.cases)):
        if time.perf_counter()-start_time>=492:return
        if z%5==0:budget(3220)
        dest=folder/f'v{cfg}.npy'
        if dest.exists():res=np.load(dest)
        else:
            res=np.zeros((n,8),'i2')
            code=dll.coach29(n,info.ctypes.data,u.ctypes.data,logs.ctypes.data,net.ctypes.data,res.ctypes.data,None,cfg)
            assert code==0,code
            np.save(dest,res)
        if prior is None:prior=res[:,0]
        d=res[:,0]-prior
        diff=int(d.sum())
        print(cfg,'total',int((res[:,0]-base).sum()),'net',diff,'changed',int((res[:,1]>0).sum()),'episodes',int((res[:,1]==0).sum()),'diff',*[f'{k}{int(d[g==k].sum()):+}'for k in np.unique(g)],'time',round(time.perf_counter()-t0,2),flush=True)
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('out');ap.add_argument('cases',type=int,nargs='+')
    ap.add_argument('--st',nargs='+',default=['chalk','rust','stove']);ap.add_argument('--net',default='lock5600')
    ap.add_argument('--groups',nargs='+');ap.add_argument('--skip',type=int,default=1);ap.add_argument('--offset',type=int,default=0)
    a=ap.parse_args()
    for st in a.st:group(a,st)


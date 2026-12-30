"""Compute policy tables for a distribution of local assistants in the public two-lane kitchen."""
from setup30 import *
import ctypes as c, argparse
import train27 as tr
F=c.c_float;I=c.c_int;U=c.c_void_p
OUT=HOME/'twins'
def lib():
    dll=c.CDLL(str(P/'twins30.dll'))
    for name,args,ret in [('prepare24',[I,I,I,U,U,I],I),('setup25',[],None),('bank24',[I,U],None),('duoInit',[U],I),('duoTeacher',[I,F,I,F,U],I),('duoGraph',[I,I,U,F],I),('duoSolve',[I,F,U,U,U],F)]:
        fn=getattr(dll,name);fn.argtypes=args;fn.restype=ret
    return dll
def roster(g):
    a=[n for n in dict.fromkeys(tr.names(3,'ppo'))if tr.file(3,n).exists() and not(R27/'studies/chalk/base'/f'3-{n}.json').exists()]
    gt=[n for n in a if int(n.split('-')[1])==0]
    mid=[n for n in a if int(n.split('-')[1])in(32,64)]
    final=[n for n in a if int(n.split('-')[1])>=96]
    if g=='start':return gt
    if g=='late':return final
    if g=='middle':return mid[::2]
    if g=='mix':return gt[::2]+mid[1::4]+final[::2]
    if g=='bc':return gt+mid[::2]
    raise ValueError(g)
def labels(dll,peers):
    tr.setup(dll,3,peers)
    n=len(public()[3]['grid'])*9
    states=np.full((2,4,n*4),-1,'i')
    sizes=divmod(dll.duoInit(states.ctypes.data),1000)
    assert (states.max((1,2))+1==sizes).all()
    return states,sizes
def fit(a):
    budget(a.guard)
    t0=time.perf_counter();out=OUT/a.tag;out.mkdir(exist_ok=True,parents=True)
    team=roster(a.group)
    assert all(not (R27/'studies/chalk/base'/f'3-{n}.json').exists() for n in team)
    assert not any(n.startswith(('spar','mix','live6'+'4','live65','live66','live67','live70'))for n in team)
    dll=lib()
    slots,dims=labels(dll,team)
    n=int(np.prod(dims))*529
    print(a.tag,team,dims,n,flush=True)
    source=dict(config=vars(a),peers={n:sha(tr.file(3,n))for n in team},code=memo([Path(__file__),P/'twins30.cpp',P/'twins30.dll',D26/'act/prefix25.h',D26/'coach/gym24.cpp',OLDB/'train27.py']))
    for side in a.side:
        final=out/f's{side}.json'
        if final.exists():
            assert read(final)['source']==source;continue
        budget(a.guard)
        p=np.empty((n,6),'f')
        assert dll.duoTeacher(side,a.temp,a.samples,a.smooth,p.ctypes.data)==n
        assert np.isfinite(p).all() and np.max(abs(p.sum(1)-1))<.00001
        print('dist',side,round(time.perf_counter()-t0,2),flush=True)
        idx=np.empty((2,len(a.ticks),n),'u1')
        benefits=[];cells=[]
        for role in range(2):
            budget(a.guard)
            size=dll.duoGraph(side,role,p.ctypes.data,a.idle)
            cells.append(size)
            val=np.zeros(n,'f');scratch=np.zeros_like(val)
            previous=0;row=[]
            for j,count in enumerate(a.ticks):
                budget(a.guard)
                scale=dll.duoSolve(count-previous,a.gamma,val.ctypes.data,scratch.ctypes.data,idx[role,j].ctypes.data)
                assert np.isfinite(val).all() and idx[role,j].max()<6
                row.append([int(count),round(float(val.mean()),6)])
                previous=count
                if count>=80:print(side,role,count,row[-1],round(time.perf_counter()-t0,2),flush=True)
            benefits.append(row)
        dst=out/f's{side}.npz'
        np.savez_compressed(dst,states=slots.astype('i2'),dims=np.array(dims,'i'),ticks=np.array(a.ticks,'i'),actions=idx,common=(p*255).round().astype(np.uint8))
        save(final,dict(source=source,size=n,cells=cells,values=benefits,archive=sha(dst),wall=time.perf_counter()-t0))
        print('frozen',dst.name,sha(dst),round(time.perf_counter()-t0,2),flush=True)
if __name__=='__main__':
    pr=argparse.ArgumentParser()
    pr.add_argument('tag');pr.add_argument('group')
    pr.add_argument('--side',type=int,nargs='+',default=[0,1]);pr.add_argument('--ticks',nargs='+',type=int,default=[16,28,42,64,100,156,240])
    for n,v in dict(samples=1,temp=1.04,smooth=.01,gamma=.994,idle=.00035,guard=3040).items():pr.add_argument('--'+n,type=type(v),default=v)
    fit(pr.parse_args())

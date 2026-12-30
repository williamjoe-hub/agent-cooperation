from lightgpu30 import *
from tidescore30 import samples
import argparse
from functools import lru_cache
@lru_cache(1)
def host():
    dll=c.CDLL(str(P/'arclighthost30.dll'))
    I=c.c_int;U=c.c_void_p
    for name,args,ret in [('prepare24',[I,I,I,U,U,I],I),('setup25',[],None),('bank24',[I,U],None),
        ('build_routes',[U],I),('local30',[U,I,U,U,U,U,U,U],I),('replay30',[U,I]+[U]*5+[I,I,U],I)]:
        fn=getattr(dll,name);fn.argtypes=args;fn.restype=ret
    params=predictor();dll.weights30.argtypes=[U,I];dll.weights30.restype=I
    assert dll.weights30(params.ctypes.data,len(params))==0
    return dll
def evaluation(m,pool,groups,mask):
    team,meta,draws,trace,base,g=samples(m,pool,groups,mask)
    dll=host()
    f=tr.file;tr.file=lambda m,key:team[key]
    tr.setup(dll,m,team)
    tr.file=f
    k,board,geo=layout(public()[m])
    return geo,meta,draws,trace,base,g
def screen(prefix,tag,tick,net,work,loc,starts,mixes,signature):
    geo,meta,draws,trace,base,g=work
    for cut in starts:
        for mix in mixes:
            file=loc/f'{tag}_{tick}_{cut}_{mix}.npz'
            if file.exists():
                with np.load(file)as z:
                    assert z['stamp']==signature and np.array_equal(z['base'],base)
                    res=z['res']
            else:
                res=np.zeros((len(base),6),'i2')
                code=host().replay30(geo.ctypes.data,len(meta),meta.ctypes.data,draws.ctypes.data,trace.ctypes.data,net.ctypes.data,res.ctypes.data,cut,mix,None)
                assert 0<=code<max(30,len(meta)//10),(code,len(meta))
                np.savez_compressed(file,stamp=signature,res=res,meta=meta,base=base,grp=g)
            v=res[:,0]
            print(prefix,tag,tick,cut,mix,int((v-base).sum()),'zero',int((v==0).sum()-(base==0).sum()),
                  'jam %.1f gap %.1f'%tuple(res[:,1:3].mean(0)),*(str(k)+'%+d'%((v-base)[g==k]).sum()for k in sorted(set(g))),flush=True)
def run(a):
    budget(a.guard)
    data=evaluation(a.m,a.pool,a.groups,[]if a.all else None)
    g=data[-1]
    dest=HOME/'studies'/'pier'/(str(a.m)+'_'+'_'.join(a.pool+a.groups)+('_all'if a.all else ''))
    dest.mkdir(exist_ok=True,parents=True)
    print('cases',len(g),{str(k):[int((g==k).sum()),round(float(data[-2][g==k].mean()),2)]for k in set(g)})
    for tag in a.tag:
        source=HOME/'nets'/tag
        keys=read(source/'current.json')['checkpoints']
        for t,stamp in keys.items():
            if a.ticks and int(t)not in a.ticks:continue
            path=source/f'net{t}.npz'
            assert sha(path)==stamp
            screen(a.m,tag,t,model_read(path),data,dest,a.starts,a.mix,stamp)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('m',type=int);p.add_argument('tag',nargs='+')
    p.add_argument('--pool',nargs='+',default=['chalk','stove','rust']);p.add_argument('--groups',nargs='+',default=[])
    p.add_argument('--mix',type=int,nargs='+',default=[1]);p.add_argument('--starts',type=int,nargs='+',default=[-1]);p.add_argument('--ticks',type=int,nargs='+')
    p.add_argument('--all',action='store_true');p.add_argument('--guard',type=int,default=2630)
    run(p.parse_args())

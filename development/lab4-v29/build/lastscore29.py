"""Fork a disjoint development transcript just before closing. Use the real Python Gale prefix."""
from late29 import *
from rank29 import data
def episode(m,st):
    names,paths,meta,post,q,info,logs,u,base,g=data(m,st)
    folder=(R27 if st=='stove'else WORK)/'studies'/st/'gale'
    full=[];actual=[]
    for name in names:
        f=folder/f'{m}-{name}.json'
        z=read(f)
        row=np.load(f.with_suffix('.npz'))['tr']
        assert z['cfg']['peer']==sha(paths[names.index(name)])
        full.extend(row.reshape(-1,400,24))
        actual.extend(np.ravel(z['orders']))
    rows=np.asarray(full,'i2')
    assert np.array_equal(rows[:,0,:6],logs[:,0,:6]) and np.array_equal(rows[:,:,10].sum(1),actual)
    if not np.array_equal(actual,base):
        assert np.count_nonzero(actual!=base)<4,(st,m,np.sum(actual!=base))
    return names,paths,meta,post,q,info,rows,u,np.array(actual,'i'),g
def test(m,st,nets,beginnings,shake,quick=False):
    names,paths,meta,post,q,info,logs,u,base,g=episode(m,st)
    import late29
    late29.locate=lambda m,name:paths[names.index(name)]
    dll,_=load(m,names)
    fn=dll.replay29;fn.argtypes=[tr.I]+[tr.U]*6+[tr.I];fn.restype=tr.I
    n=len(g);where=WORK/'studies'/'late';where.mkdir(exist_ok=True)
    name29=np.take(names,info[:,1]);promoted=info[:,2]<400
    index=where/f'initial_{m}_{st}.npz'
    if not index.exists():np.savez_compressed(index,g=g,names=name29,base=base,roles=info[:,0],post=post,meta=meta,q=q,t=info[:,2])
    print(m,st,n,promoted.sum(),flush=True)
    for net in nets:
        key,*levels=net.split(':')
        if key=='anchor':points=[(0,pretrained(m))]
        else:
            root=BUILD/'nets'/key
            meta0=read(root/'current.json')
            points=[(int(z),root/f'net{z}.npz')for z in meta0['checkpoints']if int(z) and (not levels or z in levels)]
            assert meta0['config']['m']==m
        for at,path in points:
            param=tr.joined(get_net(path,m))
            for start in beginnings:
                for flag in shake:
                    dst=where/f'{m}_{st}_{key}_{at}_{start}_{flag}.npz'
                    if dst.exists():
                        assert str(np.load(dst)['hash'])==sha(path);continue
                    res=np.zeros((n,6),'i2');local=info.copy();local[:,2]=start
                    budget(2550)
                    now=time.perf_counter()
                    status=fn(n,local.ctypes.data,u.ctypes.data,logs.ctypes.data,param.ctypes.data,res.ctypes.data,None,flag)
                    assert 0<=status<45,(status,res[:,2].sum())
                    change=res[:,0]-base
                    np.savez_compressed(dst,hash=sha(path),res=res,delta=change)
                    print(key,at,start,flag,round(time.perf_counter()-now,2),int(change.sum()),'active',int(change[promoted].sum()),*(str(v)+'%+d'%change[g==v].sum() for v in np.unique(g)),flush=True)
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('m',type=int);ap.add_argument('nets',nargs='+')
    ap.add_argument('--init',nargs='+',type=int,default=[322])
    ap.add_argument('--shake',nargs='+',type=int,default=[0])
    ap.add_argument('--st',nargs='+',default=['stove','chalk','rust'])
    a=ap.parse_args()
    for st in a.st:test(a.m,st,a.nets,a.init,a.shake)


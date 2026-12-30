"""Development score of restarting a policy at a common observation prefix, no locked suite."""
from panlearn29 import *
from peers28 import file
from observe27 import openfile
from signal26 import TICKS
from arrival25 import bank,predict
from permit27 import gate
def data(m,st):
    tag='burn' if st=='rust' else st
    prefix=openfile(m,tag)
    x=prefix['x']
    n=x.shape[0]
    pred=predict(x.reshape(-1,x.shape[-1]),bank(AC.parent/'listen27.npz')).reshape(n,len(TICKS),-1)
    dirs=R27/'studies'
    paths=[];names=[];rows=[];seeds=[];roles=[];base=[];actors=[];labels=[];ix=[]
    for idx,name in enumerate(prefix['peer']):
        if name not in names:
            trace=dirs/tag/'base'/f'{m}-{name}.npz'
            peer=read(trace.with_suffix('.json'))
            if not trace.is_file() or name in ('balanced','delivery','patient','plum','tulip','orchid','jade','lake','ocean'):continue
            # Keep training models out of the primary ranking split.
            names.append(str(name));paths.append(file(m,name))
            assert sha(paths[-1])==peer['cfg']['peer']
            packed=np.load(trace)['tr']
            report=dirs/st/'gale'/f'{m}-{name}.json'
            gold=read(report)if report.is_file()else peer
            assert gold['seeds']==peer['seeds']
            assert packed.shape==(2,len(peer['seeds']),400,24)
            ix.extend(range(idx,idx+packed.shape[0]*packed.shape[1]))
            rows.extend(packed.reshape(-1,400,24))
            for i in (0,1):
                for seed in peer['seeds']:
                    labels.append(str(prefix['g'][idx]))
                    actors.append(len(names)-1);roles.append(i)
                    seeds.append(np.random.default_rng(seed+2-i).random(400))
                base.extend(gold['orders'][i])
    meta=np.asarray(prefix['f'][ix])
    posterior=pred[ix];q=prefix['q'][ix]
    assert np.array_equal(np.take(names,actors),prefix['peer'][ix])
    times=np.full(len(rows),400,'i')
    for k,t in enumerate(TICKS):
        for j in range(len(rows)):
            if times[j]!=400:continue
            _,bad,strong,active,*_=meta[j,k]
            if not active and gate(m,t,q[j,k],posterior[j,k],bad,strong,{9:7,4:7,7:3,1:4,6:3}[m]):times[j]=t
    logs=np.array(rows,dtype='i2')
    info=np.array([roles,actors,times],dtype='i2').T.copy()
    uniforms=np.ascontiguousarray(seeds,'f')
    return names,paths,meta,posterior,q,info,logs,uniforms,np.array(base,'i'),np.array(labels)
def test(m,st,nets,beginnings,shake):
    names,paths,meta,post,q,info,logs,u,base,g=data(m,st)
    dll=c.CDLL(str(BUILD/('eagerroom29.dll' if m==9 else 'pantry29.dll')))
    for fn,args,ret in [('prepare24',[tr.I,tr.I,tr.I,tr.U,tr.U,tr.I],tr.I),('setup25',[],None),('bank24',[tr.I,tr.U],None),
                ('replay29',[tr.I]+[tr.U]*6+[tr.I],tr.I)]:
        entry=getattr(dll,fn);entry.argtypes=args;entry.restype=ret
    tr.file=lambda m,name:paths[names.index(name)]
    tr.setup(dll,m,names);install(dll,m)
    dll.change29(a.mode)
    n=len(g);where=WORK/'studies'/('pantry%d'%a.mode);where.mkdir(exist_ok=True)
    name29=np.take(names,info[:,1])
    first=np.where(logs[:,:,18].min(1)==1,400,(logs[:,:,18]==0).argmax(1)+1)
    print(m,st,n,dict((str(k),round(float(np.mean(info[g==k,2]<400)),2))for k in np.unique(g)),flush=True)
    signature=where/f'prefix_{m}_{st}.npz'
    if not signature.exists():np.savez_compressed(signature,g=g,names=name29,base=base,roles=info[:,0],post=post,meta=meta,q=q,t=info[:,2])
    for net in nets:
        key,*levels=net.split(':')
        if key=='anchor':points=[(0,pretrained(m))]
        else:
            root=BUILD/'nets'/key
            meta0=read(root/'current.json')
            points=[(int(z),root/f'net{z}.npz')for z in meta0['checkpoints']if int(z) and (not levels or z in levels)]
            assert meta0['config']['m']==m
        for at,path in points:
            policy=get_net(path,m)
            if key=="anchor": policy[-1][18:24]=-120.
            param=tr.joined(policy)
            for start in beginnings:
                for flag in shake:
                    dst=where/f'{m}_{st}_{key}_{at}_{start}_{flag}.npz'
                    if dst.exists():
                        assert str(np.load(dst)['hash'])==sha(path);continue
                    res=np.zeros((n,6),'i2');local=info.copy()
                    if start:local[:,2]=np.maximum(start,first)
                    budget(2350)
                    now=time.perf_counter()
                    status=dll.replay29(n,local.ctypes.data,u.ctypes.data,logs.ctypes.data,param.ctypes.data,res.ctypes.data,None,flag)
                    assert 0<=status<40,(status,res[:,2].sum())
                    change=res[:,0]-base
                    np.savez_compressed(dst,hash=sha(path),res=res,delta=change)
                    print(key,at,start,flag,round(time.perf_counter()-now,2),int(change.sum()),*(str(v)+'%+d'%change[g==v].sum() for v in np.unique(g)),flush=True)
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('m',type=int);ap.add_argument('nets',nargs='+')
    ap.add_argument('--init',nargs='+',type=int,default=[21])
    ap.add_argument('--shake',nargs='+',type=int,default=[0])
    ap.add_argument('--mode',type=int,default=23)
    ap.add_argument('--st',nargs='+',default=['stove','rust','chalk'])
    a=ap.parse_args()
    for st in a.st:test(a.m,st,a.nets,a.init,a.shake)


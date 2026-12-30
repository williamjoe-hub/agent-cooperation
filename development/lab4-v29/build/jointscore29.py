"""Shortlist rotation and gate variants by replaying observed development prefixes."""
from jointcatalog29 import *
import argparse
from dynamics import step,encode
from waves26 import Coast,TIMES
from track25 import Track
from work13 import area
from paths27 import costs,skew
from connected26 import critical
def simulator():
    dll=c.CDLL(str(BUILD/'jointsim29.dll'))
    I=c.c_int;U=c.c_void_p
    for name,args,ret in [('prepare24',[I,I,I,U,U,I],I),('setup25',[],None),('bank24',[I,U],None),
            ('resumeRef29',[I]+[U]*6+[I],I),('forms29',[I]+[U]*4,U)]:
        f=getattr(dll,name);f.argtypes=args;f.restype=ret
    lantern(dll)
    return dll
def policy(name):
    key=name.rstrip('0123456789');n=int(name[len(key):])
    path=BUILD/'nets'/key/f'net{n}.npz'
    if not path.exists():path=AC/key/f'net{n}.npz'
    with np.load(path,allow_pickle=False)as f:p=[f[k]for k in 'AaBbCc']
    if len(p[0])<1152:p[0]=np.pad(p[0],((0,1152-len(p[0])),(0,0)))
    assert p[0].shape==(1152,80)
    return tr.joined(p),sha(path)
def data(study,r):
    if study=='survey':
        m=2170+5*r+(1,2,4,0)[r%4];v=88+(r*5+r//4)%4
        root=R27/'studies/survey/base'
        paths=[OLDB/'partners'/f'peer_{m}_{v}'/f'net{t}.npz'for t in(0,64,96)]
        names=[f'survey{v}-{t}'for t in(0,64,96)]
    else:
        row=[k for k in read(BUILD/'layouts.json') if k['split']==study][r]
        m=row['m'];paths=sorted(custom(m),key=lambda f:int(f.stem[3:]))
        root=WORK/'studies'/study/'gale'
        names=['w-'+q.stem[3:] for q in paths]
    spec=terrain(m);k=kitchen(initial(spec,17))
    hz=[];ids=[];u=[]
    for idx,(name,path) in enumerate(zip(names,paths)):
        file=root/f'{r}-{name}.json'
        report=read(file)
        assert report['cfg']['map']==spec['map_hash']and report['cfg']['peer']==sha(path)
        rows=np.load(file.with_suffix('.npz'))['tr']
        assert np.array_equal(rows[:,:,:,10].sum(2),report['orders'])
        for role in (0,1):
            for j,seed in enumerate(report['seeds']):
                hz.append(rows[role,j]);ids.append((role,idx,400))
                u.append(np.random.default_rng(seed+2-role).random(400))
    return m,spec,k,paths,np.array(hz,'i2'),np.array(ids,'i2'),np.array(u,'f')
def prefix(k,hz,ids):
    n=len(hz)
    chosen=np.full(n,400,'i2')
    target=np.full((n,len(TIMES[:9]),17),-1,'f')
    for r,raw in enumerate(hz):
        i=int(ids[r,0]);w=Track();p=Coast()
        x,y=map(int,raw[0,:2])
        z=((y,x)if i else(x,y))+(1,1,(23,23),())
        for t in range(109):
            assert z[i]==raw[t,0]and z[1-i]==raw[t,1],(t,r)
            w.observe(k,z,i,t)
            p.watch(k,z,i,t,w,BASE/'src/coast26_moves.npz')
            if t in TIMES:
                a,b,l=p.posterior(k,z,i,t,w,BASE/'src/coast26_class.npz')
                on=not raw[t-1,18]and t>=21 and not w.strong(6)and min(w.bad)>=max(4,.158*t)and a<=.075
                target[r,TIMES.index(t)]=a,b,l,on,w.dry,w.jams,w.nochange,w.fetched,w.fed,w.ready,w.sold,w.still,w.moved,w.pause,w.blocked,w.silent,min(w.bad)
                if on and l>(.86 if area(k)==3 and critical(k)else .73)and chosen[r]==400:chosen[r]=t
            a,d=map(int,raw[t,6:8]);w.last=a
            z=step(k,z,*((d,a)if i else(a,d)))[0]
    return target,chosen
def run(a):
    dll=simulator()
    jobs={name:policy(name)for name in a.nets}
    path=WORK/'studies'/'jointscore'/a.study;path.mkdir(exist_ok=True,parents=True)
    total=48 if a.study=='survey'else 40
    for r in (a.maps or list(range(total)))[a.offset::a.mod]:
        nominal=([1,2,4,0][r%4] if a.study=='survey'else[4,2,1,0,3][r%5])
        if nominal not in a.family:continue
        todo=[(name,f,t,path/f'{r}-{name}-{f}-{t}.npz')for name in jobs for f in a.view for t in a.begin if not (path/f'{r}-{name}-{f}-{t}.npz').is_file()]
        if not todo:continue
        budget(2230)
        start=time.perf_counter()
        m,spec,k,partners,hz,ids,u=data(a.study,r)
        n=len(hz);base=hz[:,:,10].sum(1)
        kit=config(spec,partners);enable(dll,kit)
        template=path/f'{r}-scene.npz'
        op=(hz[:,:,18]==0).argmax(1)+1;op[hz[:,-1,18]==1]=400
        if template.exists():
            info=np.load(template);chosen=info['chosen']
            assert np.array_equal(ids,info['ids'])and np.array_equal(base,info['base'])
        else:
            metrics,chosen=prefix(k,hz,ids)
            avoid=area(k)==2 and skew(k)and min(x[1]for x in costs(k)[3])<8
            np.savez_compressed(template,ids=ids,metrics=metrics,chosen=chosen,base=base,opening=op,m=m,
                area=area(k),critical=critical(k),skip=avoid,costs=np.array(costs(k)[3]),hash=spec['map_hash'])
        end=np.zeros((n,6),'i2')
        form={f:tuple(np.ascontiguousarray(x,'i')for x in frames(k,f))for f in a.view}
        first=True;gain=[]
        for name,f,begin,dst in todo:
            vec,ref=jobs[name];frame=form[f]
            ptr=dll.forms29(len(frame[0]),*(x.ctypes.data for x in (*frame,vec)))
            if first:
                ret=dll.resumeRef29(n,ids.ctypes.data,u.ctypes.data,hz.ctypes.data,ptr,end.ctypes.data,None,1)
                assert 0<=ret<max(9,n*.3)and np.array_equal(end[:,0],base),(ret,r)
                first=False
            ids[:,2]=chosen if not begin else np.maximum(begin,op)
            ret=dll.resumeRef29(n,ids.ctypes.data,u.ctypes.data,hz.ctypes.data,ptr,end.ctypes.data,None,1)
            assert 0<=ret<max(9,n*.3),(r,ret)
            np.savez_compressed(dst,ref=ref,res=end,delta=end[:,0]-base,at=ids[:,2])
            gain.append((int((end[:,0]-base).sum()),name,f,begin))
        print(a.study,r,spec['family'],area(k),n,int((chosen<400).sum()),'base',int(base.sum()),'best',max(gain),len(gain),round(time.perf_counter()-start,2),flush=True)
if __name__=='__main__':
    ar=argparse.ArgumentParser()
    ar.add_argument('study',choices=['survey','dev']);ar.add_argument('nets',nargs='+')
    ar.add_argument('--maps',nargs='+',type=int)
    ar.add_argument('--view',nargs='+',type=int,default=[2])
    ar.add_argument('--family',nargs='+',type=int,default=[0,1,2,4])
    ar.add_argument('--begin',nargs='+',type=int,default=[21,0])
    ar.add_argument('--offset',type=int,default=0);ar.add_argument('--mod',type=int,default=1)
    run(ar.parse_args())


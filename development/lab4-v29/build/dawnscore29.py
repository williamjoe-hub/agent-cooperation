"""Evaluate one opening and a fixed continuation. Active histories are never swapped."""
from dawntrain29 import *
from schedulescore29 import data
from drivetrain29 import policy_for
sys.path[:0]=[str(BUILD),str(BASE/'src')]
from sunrise29 import allow
from track25 import Track
from dynamics import step,initial
from core import kitchen
from functools import lru_cache
ROOT=WORK/'studies'/'early';ROOT.mkdir(exist_ok=True)
def build(m,st,meta,post,q,info,logs,base,g,names):
    spec=public()[m];k=kitchen(initial(spec,17))
    times=np.tile(info[:,2,None],(1,5))
    for r,raw in enumerate(logs):
        i=int(info[r,0]);w=Track();x,y=map(int,raw[0,:2])
        z=((y,x)if i else(x,y))+(1,1,(23,23),())
        for t in range(21):
            assert z[i]==raw[t,0]and z[1-i]==raw[t,1]
            w.observe(k,z,i,t)
            if t>0 and not raw[t,18]:
                for method in range(1,5):
                    if t<times[r,method] and allow(w,t,method):times[r,method]=t
            a,d=map(int,raw[t,6:8]);w.last=a;z=step(k,z,*((d,a)if i else(a,d)))[0]
    pos=(logs[:,:,10].cumsum(1)>=1);first=np.where(pos.any(1),pos.argmax(1)+1,400)
    np.savez_compressed(ROOT/f'prefix_{m}_{st}.npz',g=g,names=np.take(names,info[:,1]),base=base,
            roles=info[:,0],post=post,meta=meta,q=q,t=info[:,2],times=times,first=first,code=sha(BUILD/'sunrise29.py'))
    return times,first
def run(a,st):
    m=a.m
    names,paths,meta,post,q,info,logs,u,base,g=data(m,st)
    dll=c.CDLL(str(BUILD/('dawnroom29.dll' if m==9 else 'dawnhall29.dll')))
    for fn,args,ret in [('prepare24',[tr.I,tr.I,tr.I,tr.U,tr.U,tr.I],tr.I),('setup25',[],None),('bank24',[tr.I,tr.U],None),
                       ('startReplay',[tr.I]+[tr.U]*7+[tr.I],tr.I)]:
        entry=getattr(dll,fn);entry.argtypes=args;entry.restype=ret
    tr.file=lambda m,name:paths[names.index(name)]
    tr.setup(dll,m,names);install(dll,m)
    n=len(g);path=ROOT/f'prefix_{m}_{st}.npz'
    if path.exists():
        rec=np.load(path);assert str(rec['code'])==sha(BUILD/'sunrise29.py')
        times=rec['times'];first=rec['first']
    else:times,first=build(m,st,meta,post,q,info,logs,base,g,names)
    for label in a.nets:
        key,*ticks=label.split(':')
        root=BUILD/'nets'/key
        desc=read(root/'current.json');args=desc['config']
        assert m==args['m']
        origin=args['load']
        initial=(AC/(origin+'.npz')if origin else pretrained(m)) if not a.continue_with else policy_for(m,a.continue_with)
        agent=get_net(initial,m)
        if (not a.continue_with and not origin)or a.continue_with=='anchor':agent[5][18:24]=-120
        fixed=tr.joined(agent)
        tag=key if not a.continue_with else key+'to'+a.continue_with
        for tick,digest in desc['checkpoints'].items():
            if (int(tick) and ticks and tick not in ticks):continue
            path=root/f'net{tick}.npz';assert sha(path)==digest
            net=tr.joined(get_net(path,m))
            for gate in (a.gate if int(tick)else [0]):
                for limit in (a.end if int(tick)else [0]):
                    dst=ROOT/f'{m}_{st}_{tag}_{tick}_{gate}_{limit}.npz'
                    if dst.exists():
                        assert str(np.load(dst)['hash'])==digest;continue
                    budget(2320)
                    starts=np.zeros((n,4),'i2');starts[:,:3]=info
                    # Conditional estimates on the incumbent's promotion population.
                    # The Python tests also cover exceptions to this assumption.
                    hit=(info[:,2]<400)&(times[:,gate]<limit)
                    starts[hit,2]=times[hit,gate]
                    starts[:,3]=limit
                    res=np.zeros((n,6),'i2')
                    ret=dll.startReplay(n,starts.ctypes.data,u.ctypes.data,logs.ctypes.data,net.ctypes.data,fixed.ctypes.data,res.ctypes.data,None,int(m not in (1,7)))
                    assert 0<=ret<40
                    change=res[:,0]-base
                    np.savez_compressed(dst,hash=digest,res=res,delta=change,when=starts[:,2])
                    print(m,st,key,tick,gate,limit,int(change.sum()),'time',round(float(np.mean(res[:,1]-first)),3),
                          *(str(v)+'%+d'%change[g==v].sum() for v in np.unique(g)),flush=True)
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('m',type=int);ap.add_argument('nets',nargs='+')
    ap.add_argument('--gate',nargs='+',type=int,default=[2])
    ap.add_argument('--end',nargs='+',type=int,default=[72])
    ap.add_argument('--continue-with')
    ap.add_argument('--st',nargs='+',default=['stove','rust','chalk'])
    a=ap.parse_args()
    for st in a.st:run(a,st)


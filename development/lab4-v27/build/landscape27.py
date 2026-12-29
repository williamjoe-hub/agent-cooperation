"""Replay individual procedural games with identical starts and actor uniforms."""
from traverse27 import *
from bench27 import tr,names as population,geometry,path,game

def data(study,m,tag):
    idx,spec=geometry(study,m)
    actors=population(study,m)['ppo']
    paths=[file(idx,v)for v in actors]
    ids=[];u=[];hist=[];counts=[]
    for j,(a,p)in enumerate(zip(actors,paths)):
        info=read(path(tag,m,a,study))
        assert info['cfg']['map']==spec['map_hash']and info['cfg']['peer']==sha(p)
        series=tr(tag,m,a,study)
        assert np.array_equal(series[:,:,10].sum(1),game(tag,m,a,study))
        hist.extend(series)
        for i in (0,1):
            for seed in info['seeds']:
                ids.append([i,j,400]);u.append(np.random.default_rng(seed+2-i).random(400))
    trace=np.ascontiguousarray(hist,np.int16);opening=(trace[:,:,18]==0).argmax(1)+1
    opening[trace[:,-1,18]==1]=400
    return config(spec,paths),np.array(ids,np.int16),np.asarray(u,'f'),trace,opening,trace[:,:,10].sum(1),actors
def weights(name,epoch):
    f=ACT/name/f'net{epoch}.npz'
    with np.load(f,allow_pickle=False)as z:return joined(z[u]for u in 'AaBbCc')

def run(a):
    guard(a.guard)
    prefix=ROOT/'replay'/a.study
    prefix.mkdir(exist_ok=True,parents=True)
    dll=lib('transit27');fn=dll.resume25
    fn.argtypes=[I]+[U]*6+[I];fn.restype=I
    jobs={}
    for name in a.nets:
        for at in a.at or sorted([int(p.stem[3:]) for p in (ACT/name).glob('net*.npz')]):
            if not (ACT/name/f'net{at}.npz').exists():continue
            jobs[name,at]=weights(name,at)
    byfamily={'multiroom':4,'bottleneck':2,'ring':1,'open':0}
    for m in a.maps[a.offset::a.mod]:
        idx,spec=geometry(a.study,m);fam=byfamily[spec['family']]
        if fam not in a.fam:continue
        if not all(path(a.tag,m,n,a.study).exists()for n in population(a.study,m)['ppo']):continue
        todo={}
        for (name,at),vec in jobs.items():
            for t in a.times:
                for arg in a.cfg:
                    f=prefix/f'{m}_{name}_{at}_{t}_{arg}.npz'
                    if not f.exists():todo[f]=(name,at,vec,t,arg)
        if not todo:continue
        kit,identity,u,hist,opening,base,actors=data(a.study,m,a.tag)
        enable(dll,kit)
        st=np.zeros((len(base),6),np.int16)
        ret=fn(len(base),*(x.ctypes.data for x in (identity,u,hist,next(iter(jobs.values())),st)),None,0)
        assert ret>=0 and np.array_equal(st[:,0],base)and st[:,2].sum()<max(5,.20*len(base)),(ret,m,st[:,2].sum())
        gain=[]
        for out,(name,at,vec,t,arg) in todo.items():
            identity[:,2]=np.maximum(opening,t)
            ret=fn(len(base),*(x.ctypes.data for x in (identity,u,hist,vec,st)),None,arg)
            assert ret>=0,(ret,name,m)
            np.savez_compressed(out,stats=st,base=base,pos=identity,actors=actors,family=fam)
            gain.append((int((st[:,0]-base).sum()),name,at,arg))
        print(a.study,m,spec['family'],'base',int(base.sum()),'best',max(gain),'n',len(gain),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('study');p.add_argument('nets',nargs='+')
    p.add_argument('--tag',default='base')
    p.add_argument('--maps',type=int,nargs='+',default=[])
    p.add_argument('--fam',type=int,nargs='+',default=[0,1,2,4])
    p.add_argument('--times',type=int,nargs='+',default=[21])
    p.add_argument('--cfg',type=int,nargs='+',default=[1])
    p.add_argument('--at',type=int,nargs='+',default=[])
    for n,d in dict(guard=3980,offset=0,mod=1).items():p.add_argument('--'+n,type=int,default=d)
    args=p.parse_args()
    if not args.maps:args.maps=list(range(64,96)if args.study=='landdev'else range(96,128)if args.study=='landtest'else range(709,829,5))
    run(args)

"""Frozen procedural games, testing option voting across equivalent coordinate systems."""
from landscape27 import *
from rotations28 import views
from voyager28 import lantern
candidates={
0:['lens1800','port2400','port2100'],
1:['orbit3300','port1800','port2100'],
2:['port2100','lift4500','lift3000'],
4:['barge1800','barge2400','port4800','port2700']}
byfamily={'multiroom':4,'open':0,'ring':1,'bottleneck':2}
def tables(k,method):
    return tuple(np.ascontiguousarray(u,'i')for u in views(k,method))
def run(a):
    guard(a.guard)
    dll=lib('lantern28');lantern(dll)
    f=dll.forms27;f.argtypes=[I,U,U,U,U];f.restype=U
    fn=dll.resumeRef27;fn.argtypes=[I]+[U]*6+[I];fn.restype=I
    prefix=ROOT/'replay'/('beacon'+a.study)
    prefix.mkdir(exist_ok=True,parents=True)
    for m in a.maps[a.offset::a.mod]:
        idx,spec=geometry(a.study,m);fam=byfamily[spec['family']]
        if fam not in a.fam:continue
        kit,identity,u,hist,opening,base,actors=data(a.study,m,'base')
        enable(dll,kit);k=kitchen(initial(spec,5))
        st=np.zeros((len(base),6),np.int16)
        for net in (a.nets or candidates[fam]):
            name=net.rstrip('0123456789');at=int(net[len(name):])
            vec=weights(name,at)
            identity[:,2]=np.maximum(opening,a.t)
            for mode in a.modes:
                out=prefix/f'{m}_{name}_{at}_{a.t}_{mode}.npz'
                if out.exists():continue
                q=tables(k,mode)
                ptr=f(len(q[0]),*(x.ctypes.data for x in (*q,vec)))
                ret=fn(len(base),identity.ctypes.data,u.ctypes.data,hist.ctypes.data,ptr,st.ctypes.data,None,1)
                assert ret>=0 and st[:,2].sum()<max(10,.20*len(base)),(m,ret)
                if mode==0:
                    target=ROOT/'replay'/a.study/f'{m}_{name}_{at}_{a.t}_1.npz'
                    if target.exists():
                        with np.load(target)as y:assert np.abs(st[:,0]-y['stats'][:,0]).sum()<=4,(m,name,at)
                np.savez_compressed(out,stats=st,base=base,pos=identity,actors=actors,family=fam)
        print(a.study,m,fam,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('study')
    p.add_argument('--nets',nargs='+')
    p.add_argument('--maps',nargs='+',type=int)
    p.add_argument('--modes',nargs='+',type=int,default=[0,1,2,4,6])
    p.add_argument('--fam',nargs='+',type=int,default=[0,1,2,4])
    for n,d in dict(t=21,guard=3910,offset=0,mod=1).items():p.add_argument('--'+n,type=int,default=d)
    a=p.parse_args()
    if a.study=='survey':
        import survey27
        geometry=survey27.spec
        if not a.maps:a.maps=list(range(48))
    if not a.maps:a.maps=list(range(64,96)if a.study=='landdev'else range(709,829,5))
    run(a)


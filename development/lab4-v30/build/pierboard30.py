"""Native route graph for local training. All episodes start with two empty pots."""
from setup30 import *
from oartrain30 import tr,locate,allowed
from functools import lru_cache
from pierroute30 import geometry
from option25 import paths
import ctypes as c
L=81;DIMS=640;ROWS=32;PAD=1680
@lru_cache(1)
def host():
    dll=c.CDLL(str(P/'pierhost30.dll'))
    I=c.c_int;U=c.c_void_p
    for name,args,ret in [('prepare24',[I,I,I,U,U,I],I),('setup25',[],None),('bank24',[I,U],None),
        ('build_routes',[U],I),('local30',[U,I,U,U,U,U,U,U],I),('replay30',[U,I]+[U]*5+[I,I,U],I)]:
        fn=getattr(dll,name);fn.argtypes=args;fn.restype=ret
    return dll
def layout(spec):
    obs=tr.initial(spec,1819);k=tr.kitchen(obs)
    board=np.array(obs['objects'],'i').ravel()
    assert len(board)<=L and not k.bridge
    geo=np.zeros(PAD+L*324*L,'i')
    cells,degree,via,gain=geometry(k)
    geo[0]=k.w;geo[1:10]=cells;geo[10]=len(board);geo[11:15]=(-k.w,k.w,1,-1)
    for i,col in enumerate(board):
        geo[16+i]=7 if col==1 else 6 if col==2 else 1+cells[:5].index(i)
        geo[100+i]=degree.get(i,0);geo[184+i]=via.get(i,0);geo[265+i]=gain.get(i,0)
    for s,walk in k.moves.items():geo[384+s*4:384+s*4+4]=walk[:4]
    sz=host().build_routes(geo.ctypes.data)
    assert 0<sz<=800,sz
    return k,board,geo
def encode_net(path,board):
    w=tr.pad(path,len(board));size=len(board)*26*96
    k=np.zeros((81,26,96),'f')
    k[:len(board)]=w[:size].reshape(len(board),26,96)
    z=w[size:].copy()
    for j,c0 in enumerate(board):
        lane={2:11,4:12,6:14,7:15,8:10}.get(c0)
        if lane is not None:z[:96]+=k[j,lane]
    k[0,25]=k[:,25].sum(axis=0)
    return np.r_[k.ravel(),z]
def seats(k):
    free=np.array(sorted(k.floor),'i')
    a,b=np.where(free[:,None]!=free[None,:])
    return np.ascontiguousarray(np.stack((free[a],free[b]),1)*4,dtype='i')
def check(spec):
    k,board,geo=layout(spec)
    for s in k.moves:
        for b in (0,*sorted(k.floor)[:2]):
            if s//4==b:continue
            for dest,r in paths(k,s,b).items():
                key=geo[PAD+((b*324+s)*81)+dest]
                assert (key>>10,key&127,(key>>7)&7)==r
    print(spec['id'],list(map(int,geo[:11])),len(board),host().build_routes(geo.ctypes.data))
if __name__=='__main__':
    for n in [9,7,6,5]:check(public()[n])

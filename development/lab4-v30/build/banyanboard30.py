from banyangpu30 import *
from tidescore30 import samples
import argparse
from functools import lru_cache
@lru_cache(1)
def host():
    dll=c.CDLL(str(P/'banyanhost30.dll'))
    I=c.c_int;U=c.c_void_p
    for name,args,ret in [('prepare24',[I,I,I,U,U,I],I),('setup25',[],None),('bank24',[I,U],None),
        ('build_routes',[U],I),('local30',[U,I,U,U,U,U,U,U],I),('replay30',[U,I]+[U]*5+[I,I,U],I)]:
        fn=getattr(dll,name);fn.argtypes=args;fn.restype=ret
    return dll

import islands30 as extra
from atlasmake30 import nc
from spraymaps30 import relabel,peer_transform
from wharffit30 import roster
from world29 import target,terrain
import zlib,collections
def layout(spec):
    obs=tr.initial(spec,9180);k=tr.kitchen(obs)
    board=np.array(obs['objects'],'i').ravel()
    assert len(board)<=L and len(k.pots)==2 and 1<=len(k.bridge)<=7
    geo=np.zeros(PAD+L*324*L,'i')
    geo[0]=k.w;geo[1]=k.onions[0];geo[2]=k.plates[0];geo[3:5]=k.pots;geo[5]=k.goals[0]
    geo[10]=len(board);geo[11:15]=(-k.w,k.w,1,-1)
    geo[348]=len(k.bridge)
    # Sort by distance to the onion source, using the plate distance to break ties.
    counters=sorted(k.bridge,key=lambda y:(min(k.link[a,y]for a in k.onions),-k.link[k.plates[0],y],y))
    geo[349:349+len(counters)]=counters
    if len(k.onions)==2:geo[356]=k.onions[1]
    for j,y in enumerate(counters):geo[100+y]=j+1
    for i,b in enumerate(board):
        geo[16+i]=k.pots.index(i)+3 if b==8 else {1:7,2:6,4:1,6:2,7:5}[int(b)]
    for s,walk in k.moves.items():geo[384+s*4:384+s*4+4]=walk[:4]
    sz=host().build_routes(geo.ctypes.data);assert 0<sz<940,sz
    return k,board,geo
def training():
    result={}
    for row in read(BUILD/'layouts.json'):
        if row['split']!='train' or row['family']!='handoff':continue
        m=row['m'];root=target(m);ref=read(root/'done.json');assert ref['split']=='train'
        files=[]
        for key,digest in ref['checkpoints'].items():
            f=root/f'net{key}.npz';assert sha(f)==digest
            files.append(f)
        result[m]=files
    for row in extra.rows('train',(3,)):
        m=row['m'];assert row['split']=='train'
        result[m]=extra.peers(m)
    assert len(result)==88
    return result
def boards(m):return public()[m]if m<10 else terrain(m)
def public_peers(m):
    assert m in (2,8)
    names=list(dict.fromkeys(sum((roster(m,g) for g in ['pure','mid','pass']),[])))
    return [locate(m,name) for name in names[:118]]
class Charts:
    def __init__(self,cfg):
        self.cfg=cfg
        self.paths=training()
        if cfg.public:
            for m in (2,8):self.paths[m]=public_peers(m)
        self.maps=sorted(self.paths)
        self.reference={};self.boards={};self.spares=collections.OrderedDict()
    def ready(self,m,net,r,pick):
        idx=m,r
        if idx not in self.boards:
            spec=boards(m);rotated,order,p=relabel(spec,r)
            k,cells,g=layout(rotated)
            sides=tuple(np.array(sorted({s//4 for s in k.moves if (s in k.feed)==flag}),'i') for flag in (True,False))
            assert all(len(x)>0 for x in sides)
            key=cells[order.argsort()]
            self.boards[idx]=(sides,zlib.compress(g,1),key,order,p)
            if str(m)not in self.reference:self.reference[str(m)]=dict(map=spec['map_hash'],peers=[sha(f)for f in self.paths[m]])
        else:
            sides,packed,key,order,p=self.boards[idx]
            g=np.frombuffer(zlib.decompress(packed),'i')
        net.geo.set(g)
        if m not in self.spares:
            self.spares[m]=[encode_net(f,key)for f in self.paths[m]]
            if len(self.spares)>22:self.spares.pop(next(q for q in self.spares if q>10))
        net.peers.set(np.stack([peer_transform(self.spares[m][j],order,p)for j in pick]))
        return sides
    def sample(self,m,net,rng,copies,det=False):
        cfg=self.cfg
        lo,hi=(1.,1.)if det else(cfg.low,cfg.high)
        rot=0 if det or rng.random()>cfg.augment else int(rng.integers(1,8))
        count=len(self.paths[m])
        pick=list(range(count))if det or count<=12 else rng.choice(count,12,replace=False)
        sides=self.ready(m,net,rot,pick)
        ns=cfg.n//copies;n=len(pick);a=np.zeros((ns,6),'i')
        a[:,0]=rng.integers(0,2,ns)
        left=rng.integers(0,2,ns)
        if cfg.side>=0:left[:]=cfg.side
        for j,row in enumerate(sides):
            a[np.arange(ns),1+(left^j)]=4*rng.choice(row,ns)+rng.integers(0,4,ns)
        a[:,3]=rng.integers(0,n,ns)
        if not det and cfg.bias and n==4:a[:,3]=rng.choice(4,ns,p=[.10,.19,.32,.39])
        a[:,4]=rng.uniform(lo,hi,ns).astype('f').view('i')
        return np.repeat(a,copies,0)
if __name__=='__main__':
    data=training()
    print('maps',len(data))
    for m in (2,8):
        print(m,len(public_peers(m)))
        data[m]=public_peers(m)
    for j,m in enumerate(data):
        test=boards(m)
        k,cells,g=layout(test)
        if not j%20:print(m,len(k.bridge),host().build_routes(g.ctypes.data))


"""Train on reflected and rotated procedural kitchens and the corresponding rotated frozen peers.
Transform observations and actions consistently, including the learner's egocentric direction channels.
"""
from setup30 import *
import islands30 as extra,atlasmake30 as atlas
import mingle30 as mix
import transitmap30 as road
from pierboard30 import layout,seats,encode_net
from helmgpu30 import config
from functools import lru_cache
import zlib,collections

@lru_cache(64)
def axes(h,w,r):
    a=np.arange(h*w,dtype='i').reshape(h,w)
    if r>=4:a=a[:,::-1]
    a=np.rot90(a,r%4)
    x,y=a.shape
    d=int(a[1,1])
    orig=[-w,w,1,-1]
    p=[orig.index(int(u)-d) for u in (a[0,1],a[2,1],a[1,2],a[1,0])]+[4,5]
    return a,np.asarray(p,'i')

def relabel(spec,r):
    a=np.array([list(q) for q in spec['grid']])
    order,p=axes(*a.shape,r)
    board=a.ravel()[order]
    starts=[]
    for x,y in spec['starts']:
        j,i=np.argwhere(order==x+a.shape[1]*y)[0]
        starts.append([int(i),int(j)])
    return dict(spec,grid=[''.join(row)for row in board],starts=starts),order.ravel(),p

def peer_transform(w,order,p):
    # w contains the static feature contribution folded into the bias.
    w=w.copy()
    ks=w[:81*26*96].reshape(81,26,96)
    clock=ks[0,25].copy()
    ks[:len(order)]=ks[order]
    ks[0,25]=clock
    for j in (2,6):ks[:,j:j+4]=ks[:,j+p[:4]]
    w[-582:-6]=w[-582:-6].reshape(96,6)[:,p].ravel()
    w[-6:]=w[-6:][p]
    return w

def catalogue(cfg):
    paths={m:peers for m,peers in atlas.catalogue().items() if m%5 in cfg.families}
    if cfg.extra:
        ctr=collections.Counter()
        for row in extra.rows('train',cfg.families):
            assert row['split']=='train'
            m=row['m'];folder=extra.target(m)
            if (folder/'record.json').exists() and ctr[m%5]<cfg.extra:
                paths[m]=extra.peers(m)
                ctr[m%5]+=1
        print('new procedural boards',ctr,flush=True)
    return paths

class Registry:
    def __init__(self,cfg):
        self.cfg=cfg;self.paths=catalogue(cfg)
        self.maps=sorted(self.paths);self.reference={}
        self.spares=collections.OrderedDict()
        self.boards={};self.peers={}
    def ready(self,m,net,r=0):
        idx=m,r
        if idx not in self.boards:
            board=atlas.nc.terrain(m)
            rotated,order,p=relabel(board,r)
            k,cells,g=layout(rotated)
            starts=seats(k)
            g=road.encode(k,mix.local(k,g))
            self.boards[idx]=(starts,zlib.compress(g,1),cells[order.argsort()],order,p)
            if str(m)not in self.reference:self.reference[str(m)]=dict(map=board['map_hash'],peers=memo(self.paths[m]))
        else:
            starts,packed,cells,order,p=self.boards[idx]
            g=np.frombuffer(zlib.decompress(packed),'i')
        net.geo.set(g)
        if m not in self.spares:
            self.spares[m]=[encode_net(f,cells)for f in self.paths[m]]
            if len(self.spares)>12:self.spares.popitem(last=False)
        net.peers.set(np.stack([peer_transform(w,order,p)for w in self.spares[m]]))
        return starts
    def sample(self,m,net,rng,copies,det=False):
        lo,hi=(1.,1.)if det else(self.cfg.low,self.cfg.high)
        rot=0 if det or rng.random()>self.cfg.augment else int(rng.integers(1,8))
        starts=self.ready(m,net,rot)
        n=self.cfg.n
        z=config(n,starts,self.paths[m],rng,copies,lo,hi)
        z[:,1:3]+=np.repeat(rng.integers(0,4,(n//copies,2),dtype='i'),copies,axis=0)
        if not det and self.cfg.bias:
            z[:,3]=np.repeat(rng.choice(4,n//copies,p=[.13,.18,.31,.38]),copies)
        return z


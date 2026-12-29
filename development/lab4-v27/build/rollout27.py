"""Apply lookahead policy improvement on generated maps, with random action frame permutations."""
from improve27 import Search
from discovery27 import *
class CourseSearch(Search):
    def __init__(self,cfg):
        guard(cfg.guard)
        self.cfg=cfg;self.rng=r=np.random.default_rng(cfg.seed)
        self.kits,grid,peers,_,_,self.views=ingredients(cfg)
        assert all(grid)
        self.seq=np.concatenate([r.permutation(len(grid))for _ in range(cfg.steps//len(grid)+1)])
        self.dll=dll=lib('questland27')
        self.fn=f=dll.search27;f.argtypes=[I]*6+[c.c_float]+[U]*9;f.restype=I
        n=cfg.n;size=n*cfg.count;d=640
        self.arrays=tuple(np.empty(shape,kind)for shape,kind in [((size,d),'f'),((size,18),'f'),((size,18),'f'),((size,6),'i'),(n,'i')])
        self.out=out=ACT/cfg.out;out.mkdir(exist_ok=True)
        self.desc=info=dict(config=vars(cfg),pool=peers,checkpoints={},history=[],
            source={p.name:sha(p)for p in [A/'gym24.cpp',SOURCE/'partner26.h',SOURCE/'prefix25.h',SOURCE/'pairplay26.h',SOURCE/'schoolcanto25.cpp',ACT/'transit27.cpp',Path(__file__),D27/'discovery27.py',D27/'traverse27.py',D27/'improve27.py',D27/'symmetry27.py',ACT/'questland27.dll',ACT/'search27.h',ACT/'questland27.cpp',ACT/cfg.load]})
        with np.load(ACT/cfg.load)as f:self.net=p=[f[k]for k in 'AaBbCc']
        assert p[0].shape==(d,80)
        self.ref=[u.copy()for u in p]
        self.s=[np.zeros_like(u)for u in p];self.b=[u.copy()for u in self.s];self.tick=0;self.stage=0
    def draw(self):
        cfg=self.cfg;r=self.rng;n=cfg.n
        ix=self.seq[self.stage];self.stage+=1
        kit=self.kits[ix];starts=enable(self.dll,kit)
        view=self.views[ix][r.integers(len(self.views[ix]))]
        order,sign,actions=view
        pos=np.ascontiguousarray(starts[r.integers(len(starts),size=n)],'i')
        who=r.integers(kit[3],size=n,dtype='i')
        temps=r.uniform(cfg.low,cfg.high,n).astype('f')
        params=remix(self.net,view)
        used=self.fn(int(r.integers(1,1<<30)),n,cfg.horizon,cfg.count,cfg.k,cfg.mode,cfg.explore,
            *(v.ctypes.data for v in (pos,who,temps,params,*self.arrays)))
        assert n<=used<=n*cfg.count,used
        x,h,q,z,o=self.arrays
        x=np.ascontiguousarray(x[:used,order]*sign)
        take=np.argsort(actions)
        h=np.ascontiguousarray(h[:used,take]);q=np.ascontiguousarray(q[:used,take])
        z=z[:used];z[:,3:5]=actions[z[:,3:5]]
        if self.stage<=4:
            match=np.argmax(forward(x,h,self.net)[2],1)==z[:,3]
            assert match.mean()>.96,match.mean()
        return x,h,q,z,o
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('out');p.add_argument('load');p.add_argument('group')
    for k,x in dict(n=10,count=20,k=4,mode=0,explore=.23,steps=1500,save=150,horizon=56,low=.78,high=1.2,power=.67,trust=.41,scale=.127,floor=.0025,epochs=2,mb=320,lr=.00073,seed=695695,guard=5000,extra=0,view=1,more=64).items():p.add_argument('--'+k,type=type(x),default=x)
    a=p.parse_args();a.method='transit27';a.load=a.load+'.npz'
    CourseSearch(a).train()


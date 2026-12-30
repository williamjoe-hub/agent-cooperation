"""Disjoint role-balanced training batches for the connected procedural kitchens."""
from common29 import *
from world29 import terrain,target
from assist29 import tr,c,AC
from traverse27 import config,enable,world,peer
from voyager28 import instance,lantern,remix
sys.path[:0]=[str(BUILD),str(BASE/'src')]
from route29 import frames
from functools import lru_cache
from core import kitchen
from dynamics import initial

def engine():
    dll=c.CDLL(str(BUILD/'blended29.dll'))
    I=c.c_int;U=c.c_void_p
    for name,args,ret in [('prepare24',[I,I,I,U,U,I],I),('setup25',[],None),('bank24',[I,U],None),
        ('train29',[I,I,I]+[U]*9+[I],I),('check29',[U,I,I,I,U,U,U],I),('replay29',[I]+[U]*6+[I],I)]:
        fn=getattr(dll,name);fn.argtypes=args;fn.restype=ret
    lantern(dll)
    return dll
def original(m):
    with np.load(AC/(m+'.npz'))as f:p=[f[k]for k in 'AaBbCc']
    if len(p[0])<896:p[0]=np.pad(p[0],((0,896-len(p[0])),(0,0)))
    return p
def custom(m):
    w=target(m);detail=read(w/'done.json')
    paths=[]
    for tick,sha0 in detail['checkpoints'].items():
        f=w/f'net{tick}.npz';assert sha(f)==sha0
        paths.append(f)
    assert len(paths)==4
    return paths
from traverse27 import courses,students
class Catalog:
    def __init__(self,cfg):
        self.cfg=cfg
        pool=students.group(0,"school")
        self.packed=courses(pool)
        self.friends={name:sha(students.location(0,name))for name in pool}
        self.size=len(pool)
        assert self.size==18
        self.rng=np.random.default_rng(cfg.seed+11021)
        self.dll=engine()
        self.fam=dict(doors=[4,2],round=[1],square=[0],all=[1,2,4,0],maze=[4],ringopen=[0,1])[cfg.group]
        self.ids={};self.gamedata={};self.tables={};self.fact={};self.seeds=[]
        self.waitlist=[]
        def add(m,paths):
            if m%5 not in self.fam:return
            self.ids[m]=paths
        for j in range(64):
            m=world(j)
            add(m,[tr.file(m,f'live{peer(j)}-{t}')for t in (0,32,64,96)])
        for j in range(64):
            m,k=instance(j)
            add(m,[OLDB/'partners'/f'peer_{m}_{k}'/f'net{t}.npz' for t in (0,32,64,96)])
        for ix,row in enumerate(read(BUILD/'layouts.json')[:cfg.maps]):
            assert row['split']=='train'
            if row['m']%5 in self.fam:self.waitlist.append((ix,row['m']))
        self.orig=list(self.ids)
        self.seen=set()
        self.queue=[]
        self.loss={}
    def addready(self,step):
        # Expand in predetermined stages. No validation boards enter this list.
        wanted=min(self.cfg.maps,self.cfg.begin+int(step//self.cfg.interval)*20)
        while self.waitlist and self.waitlist[0][0]<wanted:
            i,m=self.waitlist.pop(0)
            f=target(m)/'done.json'
            if not f.exists():print('waiting for world',m,flush=True)
            while not f.exists():time.sleep(7)
            self.ids[m]=custom(m)
    def prepare(self,m):
        if m in self.gamedata:return
        board=terrain(m)
        paths=self.ids[m]
        self.fact[m]=dict(map=board['map_hash'],actors=memo(paths))
        assert board['map_hash'] not in self.seen
        self.seen.add(board['map_hash'])
        a=config(board,paths,104)
        self.gamedata[m]=a
        self.tables[m]=list(zip(*frames(kitchen(initial(board,17)),self.cfg.view)))
    def sample(self,epoch,eval):
        if eval:m=self.orig[(epoch//self.cfg.save)%len(self.orig)]
        else:
            if not self.queue:
                self.addready(epoch)
                pool=list(self.ids)
                # Preserve full layout coverage, then revisit high-regret settings.
                if self.cfg.extra>0 and self.loss:
                    order=sorted(self.loss,key=lambda x:self.loss[x],reverse=True)
                    pool+=order[:max(1,int(self.cfg.extra*len(order)))]
                self.rng.shuffle(pool)
                self.queue=pool
            m=self.queue.pop()
        if m not in self.gamedata:
            if available()<2750:budget(2800)
            self.prepare(m)
        starts=enable(self.dll,self.gamedata[m],self.size,self.packed)
        views=self.tables[m]
        frame=views[0 if eval else int(self.rng.integers(len(views)))]
        return m,starts,frame
    def update(self,m,values,teacher):
        if teacher:
            groups=values.reshape(-1,2,2)
            loss=float(np.maximum(groups[:,0]-groups[:,1],0).mean())
        else:
            loss=float(np.std(values))*.43
        self.loss[m]=.78*self.loss.get(m,loss)+.22*loss


"""Train PPO against a mixture of independently learned navigators and neural grid peers."""
from coach26 import *
import coach26 as coach
from dynamics import step
from student26 import SUB,feature
basefile=coach.file;basegroups=coach.names;basesetup=coach.setup
def location(m,n):
    if n.startswith('stu'):
        p,epoch=n[3:].split('-')
        return SUB/p/f'net{epoch}.npz'
    return basefile(m,n)
def group(m,g):
    students=['stu%d-%d'%(v,k) for v in range(6)for k in (8,15,24)]
    if g=='school':return students
    if g=='club':return students+['live%d-%d'%(v,k) for v in range(4)for k in (0,32)]
    if g=='mixclass':return students+['live%d-%d'%(v,k) for v in range(4)for k in (0,32,64,96)] + [f'pg24_{j}'for j in (1,4,7,8,31,32)if location(m,f'pg24_{j}').exists()]
    if g=='warmclass':return students+[f'live{v}-{k}'for v in (0,1,2,3,4,5,6,52,55)for k in (64,96,128,160) if location(m,f'live{v}-{k}').exists()]
    if g=='grid':return [f'live{v}-{k}'for v in (0,1,2,3,4,5,6,52,55)for k in (0,32,64,96,128,160)if location(m,f'live{v}-{k}').exists()]
    return basegroups(m,g)
def class_setup(dll,m,names):
    peers=[p for p in names if p.startswith('stu')]
    assert peers==names[:len(peers)]
    init=basesetup(dll,m,names[len(peers):])
    if not peers and not hasattr(dll,'course26'):return init
    obs=initial(public()[m],45);k=kitchen(obs);l=np.array(obs['objects']).size
    costs=np.full((4*l,l),99,'i');cmd=np.full_like(costs,4)
    for c in list(k.onions)+list(k.plates)+list(k.goals)+list(k.counters)+list(k.pots):
        for s,t in k.dist[c].items():costs[s,c]=t;cmd[s,c]=k.first[c][s]
    ids=np.concatenate([costs.ravel(),cmd.ravel(),[k.relay.get(c,-1)for c in range(l)],[int(s in k.feed)for s in range(4*l)],[int(k.ring),int(bool(k.bridge))]]).astype('i')
    models=[]
    for i,n in enumerate(peers):
        with np.load(location(m,n),allow_pickle=False)as z:
            models.extend(z[k]for k in 'AaBbCc')
        models.append(np.array([(.063,.032,.017,.049,.021)[i%5]],'f'))
    w=joined(models)if models else np.zeros(1,'f')
    dll.course26.argtypes=[I,U,U];dll.course26.restype=None
    dll.course26(len(peers),w.ctypes.data,ids.ctypes.data)
    return init
def check(m):
    dll=lib('schoolcanto25')
    class_setup(dll,m,group(m,'club'))
    learn=dll.learn26;learn.argtypes=[U,I,I,U];learn.restype=None
    from rollinfo25 import get
    o=initial(public()[m],51);k=kitchen(o);l=np.array(o['objects']).size
    samples=0
    for name in ('balanced','plum','live1-160'):
        for tr in get('base',m,name)[:2]:
            z=(int(tr[0,0]),int(tr[0,1]),1,1,(23,)*len(k.pots),())
            for t,row in enumerate(tr):
                for i in (0,1):
                    orig=np.array(feature(k,z,i,t),'f')
                    f=np.zeros(151,'f')
                    s=np.zeros(l+6,'i');s[:4]=z[:4];s[4:4+len(k.pots)]=z[4]
                    for c,u in z[5]:s[6+c]=u
                    learn(s.ctypes.data,i,t,f.ctypes.data)
                    assert np.allclose(orig,f,rtol=0,atol=1.e-5),(i,z,np.nonzero(orig!=f))
                    samples+=1
                z,_=step(k,z,int(row[6]),int(row[7]))
    print('checked features',m,samples,flush=True)
def run(cfg):
    coach.names=group;coach.file=location;coach.setup=class_setup
    coach.train(cfg)
    save(ACT/cfg.out/'disclosure26.json',dict(inputs={str(p.relative_to(R)):sha(p)for p in (D/'student26.py',D/'class26.py',D/'mentor26.py',ACT/'partner26.h',ACT/'mentors26.h')}))
if __name__=='__main__':
    if sys.argv[1]=='check':
        for m in sys.argv[2:]:check(int(m))
        sys.exit(0)
    p=argparse.ArgumentParser()
    p.add_argument('out');p.add_argument('m',type=int);p.add_argument('method');p.add_argument('group')
    p.add_argument('--shape',type=int,nargs=4,default=[336,80,48,18])
    p.add_argument('--load');p.add_argument('--plus')
    for k,d in dict(n=36,steps=2400,save=120,seed=3231567,mb=1200,epochs=3,script=.041,low=.74,high=1.3,ent=.041,lr=.00152,lam=.96,gamma=.993,drop=.0035,jam=.009,cost=.004,shape_reward=1.48,tail=.35,vf=.3,guard=4800).items():
        p.add_argument('--'+k,type=type(d),default=d)
    run(p.parse_args())


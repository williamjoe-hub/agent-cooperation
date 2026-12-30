"""Compile a training variant with a reservoir of genuine partial trajectories."""
from pathlib import Path
D=Path(__file__).resolve().parent
def src(n):return (D/n).read_text('utf8')
def write(n,s):(D/n).write_text(s,encoding='utf-8')
def change(s,d):
    for a,b in d:
        assert a in s,a[:120]
        s=s.replace(a,b)
    return s
h=src('history29.hpp')
h=h[h.index('PUBLIC int train29'):]
h=change(h,[('train29(', 'end29('),('Net29','LateNet'),('NX29','LENGTH29'),('Profile29','Finisher'),
    ('check29(', 'testEnd29('),('trial','lateTrial'),
    ('''reset24(init+2*b);
        Finisher self;self.initialize(all[0],i);int t=0;''',
     '''auto& snap=frames29[init[b]];all[0]=snap.board;
        Finisher self=snap.memory;int t=snap.begin;'''),
    ('bool prefix=t<change[i];','bool prefix=false;')])
h+='\n'+change(src('counterfactual29.hpp'),[('#include "history29.hpp"',''),('Profile29','Finisher'),('Net29','LateNet'),('NX29','LENGTH29')])
write('last29.hpp','#include "history29.hpp"\n#include "finale29.inc"\n'+h)
p=src('assist29.py')
p=change(p,[
    ('import train27 as tr','''import train27 as tr
sys.path[:0]=[str(BUILD),str(BASE/'src')]
from sunset29 import distances
from core import kitchen
from dynamics import initial
def create(dll,m):
    k=kitchen(initial(public()[m],118))
    costs=np.zeros((2,5),'i')
    costs[:len(k.pots)]=distances(k)
    dll.connect29.argtypes=[c.c_void_p];dll.connect29.restype=None
    dll.connect29(costs.ctypes.data)
    dll.prepareEnd29.argtypes=[c.c_int,c.c_int]+[c.c_void_p]*5+[c.c_int]
    dll.prepareEnd29.restype=c.c_int'''),
    ("'room29.dll' if m==9 else 'snap29.dll'","'sunroom29.dll' if m==9 else 'sunhall29.dll'"),
    ("'train29'","'end29'"),("'check29'","'testEnd29'"),("dll.train29(","dll.end29("),
    ('install(dll,m)','install(dll,m);create(dll,m)'),
    ('width(m)+128','width(m)+256'),('adjust[:-128]','adjust[:-256]'),
    ("BUILD/'history29.hpp',Path(__file__)","BUILD/'history29.hpp',BUILD/'finale29.inc',BUILD/'last29.hpp',BUILD/'halftime29.py',BUILD/'sunset29.py',Path(__file__)"),
    ('    def collect(step,validate=False):','''    total_env=0
    memories=cfg.frames
    assert memories%4==0
    o=starts[rng.integers(len(starts),size=memories)]
    roster=probs[rng.integers(len(probs),size=memories)]
    temp0=rng.uniform(cfg.low,cfg.high,size=memories).astype('f')
    starts_at=rng.integers(cfg.start,cfg.stop,size=memories,dtype='i')
    pre=tr.joined(p)
    print('building starts',m,memories,starts_at.mean(),flush=True)
    assert memories==dll.prepareEnd29(int(rng.integers(1,1<<30)),memories,*(a.ctypes.data for a in (o,roster,temp0,starts_at,pre)),int(m!=7))
    print('prepared states',round(time.perf_counter()-start,2),flush=True)
    desc0=dict(role='index modulo 2',obs=inbytes(o.tobytes()),model=inbytes(pre.tobytes()),temps=inbytes(temp0.tobytes()),indices=inbytes(roster.tobytes()),dates=inbytes(starts_at.tobytes()))
    info.update(states=desc0)
    total_env=int(starts_at.sum())
    def collect(step,validate=False):
        nonlocal total_env'''),
    ('''        pairs=starts[g.integers(len(starts),size=n)]
        peer=probs[g.integers(len(probs),size=n)]
        temp=g.uniform(cfg.low,cfg.high,size=n).astype('f')
        fixed=int(not validate and step%cfg.pair==0)
        if validate:
            peer=np.array(np.linspace(0,count-1,n),'i');temp[:]=1.
        else:
            for v in [pairs,peer,temp]:
                v[2::4]=v[::4];v[3::4]=v[1::4]''',
    '''        fixed=int(not validate and step%cfg.pair==0)
        pairs=(g.integers(0,128 if validate else memories//2,size=n,dtype='i')*2+np.arange(n,dtype='i')%2)
        if not validate:
            pairs=256+pairs%(memories-256)
            pairs[2::4]=pairs[::4];pairs[3::4]=pairs[1::4]
        peer=roster[pairs];temp=temp0[pairs]'''),
    ("first)==400)","first)==400-starts_at[pairs])"),
    ('orders=total[:,3]+total[:,7]','orders=total[:,3]+total[:,7]\n        steps=int(z[:,4].sum());total_env+=steps'),
    ('fixed=fixed,steps=400*n','fixed=fixed,steps=steps'),
    ('env_steps=step*400*n','env_steps=total_env'),
    ("group='even',rel=.19","group='strong',start=260,stop=375,frames=17408,rel=.19"),
    ('np.maximum(before[ids],1.e-8)','np.maximum(before[ids],1.e-8)'),
    ('lead=np.clip(.62*paired(400)+.26*paired(153)+.12*paired(83),-2.4,2.4)','lead=np.clip(paired(400),-1.85,1.85)'),
])
write('late29.py',p)
p=change(src('parity29.py'),[('from assist29 import *','from late29 import *'),('from history29 import Room, Hall','from sunset29 import LateRoom as Room, LateHall as Hall'),('dll.check29','dll.testEnd29'),("BUILD/'history29.py'","BUILD/'sunset29.py'")])
write('latecheck29.py',p)


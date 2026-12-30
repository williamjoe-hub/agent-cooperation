"""Match the training simulator's decisions against the NumPy submission."""
from setup30 import *
from assist29 import *
sys.path[:0]=[str(BUILD),str(BASE/'src')]
from navcatalog30 import engine,config,enable,terrain
from beacon30 import Beacon as Pilot
from dynamics import step,initial,decode,encode
from core import kitchen
from policy_lib import greedy
from forkact25 import choose
import random
def test(m,name,tick,runs):
    spec=terrain(m)
    dll=engine();enable(dll,config(spec,[],1))
    path=HOME/'nets'/name/('net%d.npz'%tick)
    with np.load(path)as data:net=[data[a]for a in 'AaBbCc']
    parameters=tr.joined(net)
    x=np.zeros(len(net[0]),'f');h=np.zeros(18,'f')
    k=kitchen(initial(spec,91))
    rng=random.Random(82761)
    count=0;err=0.
    for r in range(runs):
        i=r%2
        ob=initial(spec,197467+31*r)
        if r%4<2:ob['players'].reverse()
        z=encode(k,ob);last=-1
        actor=Pilot(k,z,i)
        buf=np.zeros(6+np.size(ob["objects"]),'i')
        mate=np.random.default_rng(43391+r)
        for t in range(400):
            buf[:6]=(*z[:4],z[4][0],z[4][1] if len(z[4])>1 else 23);buf[6:]=0
            for cell,u in z[5]:buf[6+cell]=u
            if t:actor.note(z,last,t)
            out=dll.check29(buf.ctypes.data,i,t,last,parameters.ctypes.data,x.ctypes.data,h.ctypes.data)
            action=choose(actor,z,t,net,0)
            if out>=10:
                for comp,ref in zip(actor.features(z,t),(x,h)):
                    diff=np.abs(comp-ref)
                    err=max(err,float(diff.max()))
                    bad=np.where(diff>2e-5)[0]
                    if len(bad):raise AssertionError((r,t,bad[:10],comp[bad[:10]],ref[bad[:10]],z))
                assert actor.pick==out//10-1,(r,t,actor.pick,out,z)
                count+=1
            assert out%10==action and 0<=action<=5,(r,t,action,out,z)
            last=action if rng.random()>.035 else rng.randrange(6)
            peer=greedy(decode(k,z,t),1-i,mate,['balanced','patient','delivery'][r%3])
            z,_=step(k,z,*((peer,last)if i else (last,peer)))
    rec=dict(map=m,model=name,checkpoint=tick,steps=runs*400,decisions=count,max_error=err,weights=sha(path),module=sha(P/'beacon30.py'))
    print(rec,flush=True)
    save(HOME/'logs'/f'parity-{name}-{tick}-{m}.json',rec)
if __name__=='__main__':
    for name in sys.argv[1:]:
        m,model,at,n=name.split(':');test(int(m),model,int(at),int(n))


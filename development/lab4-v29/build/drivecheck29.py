"""Match movement activation, observations and actions in both implementations."""
from drivetrain29 import *
sys.path[:0]=[str(BUILD),str(BASE/'src')]
from onward29 import Room,Hall
from dynamics import step,initial,decode,encode
from core import kitchen
from policy_lib import greedy
from forkact25 import choose
from sprout25 import load as weights,logits
from lanes29 import encode as road
import random
def test(m,name,tick,runs):
    meta=read(BUILD/'nets'/name/'current.json')
    cfg=argparse.Namespace(**meta['config'])
    dll,_=load(m,[]);assign(dll,m,cfg)
    path=BUILD/'nets'/name/('net%d.npz'%tick)
    net=weights(path);params=tr.joined(net)
    macro=get_net(policy_for(m,cfg.actor),m)
    if cfg.actor=='anchor':macro[5][18:24]=-120
    x=np.zeros(352,'f');h=np.zeros(5,'f');flags=np.zeros(3,'i')
    spec=public()[m]
    k=kitchen(initial(spec,91))
    rng=random.Random(82761)
    dll.driveCheck.argtypes=[tr.U]+[tr.I]*3+[tr.U]*4
    dll.driveCheck.restype=tr.I
    count=0;err=0.;changed=0
    for r in range(runs):
        i=r%2
        ob=initial(spec,197467+31*r)
        if r%4<2:ob['players'].reverse()
        z=encode(k,ob);last=-1
        actor=(Room if m==9 else Hall)(k,z,i,m)
        buf=np.zeros(6+np.size(ob["objects"]),'i')
        mate=np.random.default_rng(43391+r)
        for t in range(400):
            buf[:6]=(*z[:4],*z[4]);buf[6:]=0
            for cell,u in z[5]:buf[6+cell]=u
            if t:actor.note(z,last,t)
            out=dll.driveCheck(buf.ctypes.data,i,t,last,params.ctypes.data,x.ctypes.data,h.ctypes.data,flags.ctypes.data)
            baseline=choose(actor,z,t,macro,int(m in (4,6,9)))
            assert (baseline,actor.pick)==tuple(flags[1:]),(r,t,baseline,actor.pick,flags,z)
            f=road(actor,z,t,baseline,cfg.mode)
            assert bool(f)==bool(flags[0]),(r,t,baseline,actor.pick,flags,z)
            act=baseline
            if f:
                count+=1
                for comp,ref in zip(f,(x,h)):
                    diff=np.abs(comp-ref);err=max(err,float(diff.max()))
                    bad=np.where(diff>2e-5)[0]
                    assert not len(bad),(r,t,bad[:10],comp[bad[:10]],ref[bad[:10]],z)
                act=int(logits(*f,net).argmax());changed+=int(act!=baseline)
            assert out==act and 0<=act<=5,(r,t,act,out,z)
            last=act if rng.random()>.035 else rng.randrange(6)
            peer=greedy(decode(k,z,t),1-i,mate,['balanced','patient','delivery'][r%3])
            z,_=step(k,z,*((peer,last)if i else(last,peer)))
    rec=dict(map=m,model=name,checkpoint=tick,steps=runs*400,decisions=count,changed=changed,max_error=err,weights=sha(path),module=sha(BUILD/'lanes29.py'))
    print(rec,flush=True)
    save(WORK/'logs'/f'parity-{name}-{tick}.json',rec)
if __name__=='__main__':
    for name in sys.argv[1:]:
        m,model,at,n=name.split(':');test(int(m),model,int(at),int(n))


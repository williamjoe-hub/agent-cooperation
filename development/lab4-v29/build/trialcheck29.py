"""Cross-check high-level actions, trajectory features, and value corrections on full trajectories."""
from trialfit29 import *
sys.path[:0]=[str(BUILD),str(BASE/'src')]
from arrange29 import Room,Hall
from dynamics import step,initial,decode,encode
from core import kitchen
from policy_lib import greedy
from sprout25 import load as weights
from trials29 import rank
import random
def test(m,name,tick,runs,cut=.10,slope=.016):
    meta=read(BUILD/'nets'/name/'current.json')
    cfg=argparse.Namespace(**meta['config'])
    dll,_=load_dll(m,[])
    assign(dll,m,cfg.actor)
    macro=weights(policy_for(m,cfg.actor))
    path=BUILD/'nets'/name/('net%d.npz'%tick)
    net=weights(path);params=tr.joined(net)
    x=np.zeros(width(m)+576,'f');h=np.zeros(24,'f');y=h.copy();flags=np.zeros(2,'i')
    spec=public()[m];k=kitchen(initial(spec,91))
    rng=random.Random(932516)
    count=0;changed=0;error=0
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
            out=dll.policyCheck(buf.ctypes.data,i,t,last,params.ctypes.data,x.ctypes.data,h.ctypes.data,y.ctypes.data,flags.ctypes.data,cut,slope)
            act=actor.move(z,t) if actor.pick>=0 else -1
            assert (act<0)==(flags[0]>=0),(r,t,act,flags,z)
            if act<0:
                opt,base,*trio=rank(actor,z,t,macro,int(m in (4,6,9)),net,cut,slope)
                count+=1
                for comp,ref in zip(trio,(x,h,y)):
                    diff=np.abs(comp-ref);error=max(error,float(diff.max()))
                    bad=np.where(diff>5e-5)[0]
                    assert not len(bad),(r,t,bad[:10],comp[bad[:10]],ref[bad[:10]],z)
                assert (base,opt)==tuple(flags),(r,t,base,opt,flags,z)
                changed+=int(opt!=base);actor.pick=opt;actor.tick=t
                act=actor.move(z,t)
                if act<0:act=4
            assert out==act and 0<=act<=5,(r,t,act,out,z)
            last=act if rng.random()>.035 else rng.randrange(6)
            peer=greedy(decode(k,z,t),1-i,mate,['balanced','patient','delivery'][r%3])
            z,_=step(k,z,*((peer,last)if i else(last,peer)))
    rec=dict(map=m,model=name,checkpoint=tick,steps=runs*400,decisions=count,changed=changed,max_error=error,weights=sha(path),module=sha(BUILD/'trials29.py'))
    print(rec,flush=True)
    save(WORK/'logs'/f'parity-{name}-{tick}.json',rec)
if __name__=='__main__':
    for name in sys.argv[1:]:
        m,model,at,n=name.split(':');test(int(m),model,int(at),int(n))


"""Compare every option against the same Python implementation used in the submitted agent."""
from menubase29 import *
from menu29 import Scored,score
from dynamics import step,decode,initial,encode
from policy_lib import greedy
import random
def test(m,name,tick,runs,view):
    spec=terrain(m);dll=library();enable(dll,config(spec,[],1))
    desc=read(BUILD/'nets'/name/'current.json')
    k=kitchen(initial(spec,91))
    teacher=original(desc['config']['load']);ref=tr.joined(teacher)
    rotations=tuple(np.ascontiguousarray(x,'i')for x in frames(k,view))
    dll.forms29(len(rotations[0]),*(x.ctypes.data for x in (*rotations,ref)))
    path=BUILD/'nets'/name/f'net{tick}.npz'
    with np.load(path)as data:net=[data[a]for a in 'AaBbCcDd']
    parameters=tr.joined(net)
    x=np.zeros(896,'f');h=np.zeros(22,'f')
    options=np.zeros((22,144),'f');values=h.copy();flags=np.zeros(2,'i')
    rng=random.Random(153661);count=changed=0;err=0.
    for r in range(runs):
        i=r%2
        ob=initial(spec,197467+31*r)
        if r%4<2:ob['players'].reverse()
        z=encode(k,ob);last=-1;actor=Scored(k,z,i)
        buf=np.zeros(6+np.size(ob["objects"]),'i')
        mate=np.random.default_rng(43391+r)
        for t in range(400):
            buf[:6]=(*z[:4],*z[4]);buf[6:]=0
            for cell,u in z[5]:buf[6+cell]=u
            if t:actor.note(z,last,t)
            out=dll.menuCheck29(buf.ctypes.data,i,t,last,parameters.ctypes.data,x.ctypes.data,h.ctypes.data,
                                 options.ctypes.data,values.ctypes.data,flags.ctypes.data)
            act=actor.move(z,t) if actor.pick>=0 else -1
            assert (act<0)==bool(flags[0]),(t,actor.pick,flags)
            if act<0:
                count+=1
                cs=actor.options(z,t,teacher,view)
                dst=score(*cs,net,1.)
                for idx,(comp,ref0)in enumerate(zip((*cs,dst),(x,h,options,values))):
                    if idx==2:comp=comp[h>-40].ravel();ref0=ref0[h>-40].ravel()
                    diff=np.abs(comp-ref0);err=max(err,float(diff.max()))
                    bad=np.where(diff>4.e-5)[0]
                    assert not len(bad),(m,r,t,idx,bad[:9],comp[bad[:9]],ref0[bad[:9]],z,h)
                actor.pick=int(dst.argmax());actor.tick=t
                changed+=actor.pick!=int(h[:18].argmax())
                assert actor.pick==flags[1],(r,t,actor.pick,flags,z)
                act=actor.move(z,t)
                if act<0:act=4
            assert out==act and 0<=act<=5,(r,t,act,out,z)
            last=act if rng.random()>.035 else rng.randrange(6)
            peer=greedy(decode(k,z,t),1-i,mate,['balanced','patient','delivery'][r%3])
            z,_=step(k,z,*((peer,last)if i else(last,peer)))
    rec=dict(map=m,model=name,checkpoint=tick,view=view,steps=runs*400,decisions=count,changed=changed,max_error=err,weights=sha(path),module=sha(BUILD/'menu29.py'))
    print(rec,flush=True)
    save(WORK/'logs'/f'parity-{name}-{tick}-{m}-view{view}.json',rec)
if __name__=='__main__':
    for name in sys.argv[1:]:
        m,model,at,n,view=name.split(':');test(int(m),model,int(at),int(n),int(view))


from oartrain30 import *
def export(m):
    out=P/('oar30_%d.npz'%m)
    grid=np.array(tr.initial(public()[m],37)['objects']).ravel()
    n=len(grid)
    size=[(n*26,96),(96,),(96,96),(96,),(96,6),(6,)]
    arr=np.stack([tr.pad(locate(m,v),n)for v in proxies(m)])
    A,a,B,b,C,c=[part.reshape((-1,*dim))for part,dim in zip(np.split(arr,np.cumsum([np.prod(q) for q in size])[:-1],axis=1),size)]
    A=np.ascontiguousarray(A.transpose(1,0,2))
    for u,item in enumerate(grid):
        f={2:11,4:12,6:14,7:15,8:10}.get(int(item))
        if f is not None:a+=A[26*u+f]
        if u:A[25]+=A[26*u+25]
    if out.exists():
        z=np.load(out)
        for k,v in zip('AaBbCc',[A,a,B,b,C,c]):assert np.array_equal(v,z[k])
    else:np.savez_compressed(out,**dict(zip('AaBbCc',[A,a,B,b,C,c])))
    print(m,sha(out),out.stat().st_size)
sys.path[:0]=[str(P),str(src30('islet')),str(D)]
from oar30 import House as Room,Hall


from dynamics import step,initial,decode,encode
from core import kitchen
from policy_lib import greedy
from forkact25 import choose
import random
def test(m,name,tick,runs):
    dll,_=load(m,[])
    path=HOME/'nets'/name/('net%d.npz'%tick)
    net=get_net(path,m);parameters=tr.joined(net)
    x=np.zeros(len(net[0]),'f');h=np.zeros(24,'f')
    spec=public()[m]
    k=kitchen(initial(spec,91))
    rng=random.Random(82761)
    count=0;err=0.
    for r in range(runs):
        i=r%2
        ob=initial(spec,197467+31*r)
        if r%4<2:ob['players'].reverse()
        z=encode(k,ob);last=-1
        actor=(Room if m==9 else Hall)(k,z,i,m)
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
    rec=dict(map=m,model=name,checkpoint=tick,steps=runs*400,decisions=count,max_error=err,weights=sha(path),module=sha(P/'oar30.py'))
    print(rec,flush=True)
    save(HOME/'logs'/f'parity-{name}-{tick}.json',rec)
if __name__=='__main__':
    for name in sys.argv[1:]:
        m,model,at,n=name.split(':');export(int(m));test(int(m),model,int(at),int(n))


"""Replay actor outputs including option decision points across independent implementations."""
from train27 import *
from dynamics import step
from sprout25 import load
def check(method,m,net,at,module,cls,idx=0,trials=12):
    ctor=getattr(importlib.import_module(module),cls)
    dll=lib(method)
    spec=public()[m]
    setup(dll,m,[])
    if method in ('orbit27','tower27'):
        from predictor27 import install
        install(dll,m)
    p=load(ACT/net/f'net{at}.npz')
    packed=joined(p)
    nx=len(p[0]);na=len(p[5])-1
    x,h=np.zeros(nx,'f'),np.zeros(na,'f')
    k=kitchen(initial(spec,31));width=k.w;length=np.asarray(initial(spec,31)['objects']).size
    rng=random.Random(262531)
    steps=dec=0;err=0
    for r in range(trials):
        o=initial(spec,19553+74*r)
        if r%4<2:o['players'].reverse()
        z=encode(k,o)
        t=0;i=r%2;last=-1
        a=ctor(k,z,i,m)if method in ('orbit27','tower27')else ctor(k,z,i)
        buf=np.zeros(6+length,'i')
        for t in range(400):
            buf[:6]=(*z[:4],z[4][0],z[4][1] if len(z[4])>1 else 23)
            buf[6:]=0
            for c,g in z[5]:buf[6+c]=g
            if t:a.note(z,last,t)
            rc=dll.trace25(buf.ctypes.data,i,t,last,packed.ctypes.data,0.,1,x.ctypes.data,h.ctypes.data)
            px=a.take(z,t,p)
            if rc>=10:
                u,v=a.features(z,t)
                for m1,m2 in ((u,x),(v,h)):
                    diff=abs(m1-m2);err=max(err,float(diff.max()))
                    bad=np.flatnonzero(diff>2e-5)
                    if len(bad):raise ValueError((r,t,z,bad[:20],m1[bad[:20]],m2[bad[:20]]))
                assert a.pick==rc//10-1,(r,t,rc,a.pick,z)
                dec+=1
            assert 0<=px<=5 and rc%10==px,(r,t,z,px,rc)
            last=px if rng.random()>.05 else rng.randrange(6)
            b=__import__('policy_lib').greedy(__import__('dynamics').decode(k,z,t),1-i,np.random.default_rng(r*400+t),['balanced','delivery','patient'][r%3])
            z,_=step(k,z,*((b,last)if i else(last,b)))
            steps+=1
    answer=dict(steps=steps,decisions=dec,max_error=err,net=net,epoch=at,m=m,logic=method,python=module)
    print(answer,flush=True);save(ROOT/'logs'/f'parity_{net}_{at}.json',answer)
if __name__=='__main__':
    for task in sys.argv[1:]:
        name,epoch,n=task.split(':')
        cfg=read(ACT/name/'current.json')['config']
        mod,cls=('lens27','Tower'if cfg['m']==9 else 'Orbit')if cfg['method']in ('orbit27','tower27')else ('exchange27','Carry' if cfg['m']==2 else 'Relay') if cfg['method']in ('gift27','swap27')else ('pace27','Studio'if cfg['m']==9 else'Flow')
        check(cfg['method'],cfg['m'],name,int(epoch),mod,cls,trials=int(n))

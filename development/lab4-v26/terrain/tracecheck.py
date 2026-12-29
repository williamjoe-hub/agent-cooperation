"""Audit the offline simulator against deployed task features and trajectories."""
from fitness import *
from tempo26 import Pilot
from bench import read,partner,samplefile,make,ranges
def verify(code,stage,jobs):
    lib=build()
    net=readnet(code,stage);weights=flatten(net)
    bx=np.zeros(NX,'f');bh=np.zeros(NA,'f')
    count=actions=wrong=0;peak=0.
    for j in jobs:
        setup(lib,j,False)
        k=core.kitchen(make(j,1)[0][0])
        for who in ('learn','adjusted','coach'):
            path=samplefile(j,partner(j,who),2,'v25')
            if not path.exists():continue
            data=read(path)
            for i in (0,1):
                tr=data['traces'][i*2]
                b=Pilot()
                prev=-1
                buf=np.zeros(kitchen(j)[0].size+6,'i')
                for t,row in enumerate(tr):
                    z=row[:6]
                    buf[:4]=z[:4];buf[4:6]=z[4];buf[6:]=0
                    for c,v in z[5]:buf[6+c]=v
                    raw=lib.trace25(ptr(buf),i,t,prev,ptr(weights),.5,1,ptr(bx),ptr(bh))
                    b.watch(k,z,i)
                    a=b.decide(k,z,i,t,net)
                    if b.trace is not None:
                        x,h,opt=b.trace
                        diff=float(max(abs(x-bx).max(),abs(h-bh).max()))
                        peak=max(peak,diff)
                        if diff>1.e-5:
                            print('diff',j,who,i,t,raw,a,opt,diff,'indices',[(n,u,v)for n,(u,v)in enumerate(zip(x,bx))if abs(u-v)>1e-5],h,bh)
                            raise ValueError('feature mismatch')
                        a+=10*(1+opt)
                        actions+=1
                    count+=1
                    if raw!=a:
                        wrong+=1
                        if wrong<4:print('bad',j,who,i,t,raw,a,z)
                    prev=b.last=row[6]
    print('checked',count,actions,'wrong',wrong,'max input delta',peak,flush=True)
    assert wrong==0
if __name__=='__main__':verify(int(sys.argv[1]),int(sys.argv[2]),ranges(sys.argv[3]))

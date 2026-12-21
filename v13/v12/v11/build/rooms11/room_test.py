from robust import alone,journeys
from dynamics import step
from cross import predict,retreat
def sole(a,z,rem,mode):
    i,k=a.i,a.k
    s,q,h,v,ts,it=z[i],z[1-i],z[i+2],z[3-i],z[4],z[5]
    projection=(s,h,ts,it)
    block=q//4
    if not hasattr(a,'route11'):a.route11=[];a.held11=0;a.pos11=None
    a.held11=a.held11+1 if a.pos11==s//4 else 0
    a.pos11=s//4
    seq=a.route11
    if seq and seq[-1][0]!=projection:seq.clear()
    if not seq:
        avoid=-1 if mode==1 or mode==3 and a.held11<3 else block
        path=alone(k,avoid,projection,min(rem,140))
        if not path and avoid!=-1:path=alone(k,-1,projection,min(rem,140))
        if not path:return None
        u=z
        for x in path[:16]:
            seq.append(((u[i],u[2+i],u[4],u[5]),x))
            if k.moves[u[i]][x]//4==block:break
            u,_=step(k,u,*((4,x) if i else (x,4)))
        seq.reverse()
    m=seq.pop()[1]
    if k.moves[s][m]//4==block:
        seq.clear()
        if a.held11>=2:
            return retreat(k,s,block)
    return m

def handle(a,z,rem,mode,prior):
    if mode>=20:
        from later import refine
        return refine(a,z,rem,mode,prior)
    if mode>=10:
        from faster import run
        return run(a,z,rem,mode,prior)
    if mode>=4:
        from one import direct
        act=direct(a,z,rem,mode)
    else:act=sole(a,z,rem,mode)
    if act is None:return prior(a,z,rem)
    a.fired=getattr(a,'fired',0)+1
    return act

from more10 import alternate
from service8 import plan8,anticipate
from dynamics import step
from cross import predict
def call(a,z,rem,u,mode):
    if mode>=20:
        from shortcut10 import propose
        return propose(a,z,rem,u)
    k=a.k;i=a.i;j=1-i
    g=a.generic
    if mode==14:
        if a.acc<12 or min(a.scores)<.17*a.acc:return None
        return alternate(a,z,rem,u,4)
    if mode==15:
        if g.n<17 or g.error<.21:return None
        return alternate(a,z,rem,u,4)
    if mode==16:
        if g.n<15 or min(a.scores)<.16*a.acc or g.error<.17:return None
        if g.wait>=12:return None
        q=getattr(a,'alt10',[])
        if q:
            v,move=q[-1]
            if z[i]!=v[i] or z[2:]!=v[2:] or k.moves[z[i]][move]//4==z[j]//4:q.clear()
        if not q:
            q=list(reversed(plan8(k,i,z,2,min(rem,67))))
            a.alt10=q
        return q.pop()[1] if q else None
    if mode==17:
        if g.n<17 or min(a.scores)<.18*a.acc:return None
        return alternate(a,z,rem,u,7)
    return None

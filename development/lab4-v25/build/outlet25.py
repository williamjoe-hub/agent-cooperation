"""Resolve repeated requests for the same free cell using evidence of both blocked moves."""
from option25 import paths,closest
from track25 import entry,override
def redirect(k,z,i,w,a,threshold):
    if a>=4 or w.blocked<threshold:return
    s=z[i];q=z[i^1];h=z[i+2];g=z[3-i]
    x=s//4;y=q//4;v=k.moves[s][a]//4;into=k.moves[q][q%4]//4
    if v==x or w.last!=a:return
    if v==into and into!=y:
        if w.blocked>=threshold:return 4
    if v==y and into!=x:
        if w.blocked==threshold and w.still<3:return 4
        return
    if v!=y or into!=x:return
    bias=[]
    for j,r in enumerate(k.moves[s][:4]):
        cell=r//4
        if cell in (x,y):continue
        degree=sum(u//4!=cell for u in k.moves[r][:4])
        d=closest(k,r)
        if h==9:price=d[2]
        elif h==1:price=d[1]if min(z[4])<=15 and g!=5 else d[0]
        elif h==3:price=min((d[3+u]for u,t in enumerate(z[4])if t>20),default=0)
        else:price=min((max(d[3+u],t)for u,t in enumerate(z[4])if t<=20),default=0)
        bias.append((price-3*degree,j))
    if bias:return min(bias)[1]
def final(e,w,z,a,version):
    use=(not e.active and (version>0 or not w.strong()))
    u=redirect(e.k,z,e.role,w,a,abs(version))if use else None
    if u is None:return w.sent(e,a,0)
    if hasattr(e,'sense24'):e.sense24.last=u
    if hasattr(e,'m25'):e.m25.last=u;e.m25.option=-1
    return w.sent(e,override(e,u),6)
def trial(e,o,old,version,more):
    w,z=entry(e,o)
    a=old(e,o)
    return final(e,w,z,a,version)

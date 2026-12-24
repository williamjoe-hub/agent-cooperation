from chef_final import react
def choose(ep,z,rem):
    k,i=ep.k,ep.role
    stuck = max(z[4])==0 and z[3-i]!=5 and z[2+i] in (1,3) and not any(x==5 and c in k.bridge for c,x in z[5])
    ep.trapped10=getattr(ep,'trapped10',0)+1 if stuck else 0
    if ep.trapped10<9:return None
    return react(ep,z,rem)

"""Trace selected development prefixes with one permanent response switch."""
from reach import *
from stallreport import scan

def show(k,tag,name,script,mode,j,predicate):
    assert name in MOSAIC+WARM+OYSTER
    root=D/tag/(name+'-xray-raw-0.json')
    data=read(root);seeds=data['seeds'];i=j//len(seeds);j%=len(seeds)
    tr=read(root.with_suffix(f'.t{i}.json'))[j]
    cuts=conditions(tr)
    t0=cuts[predicate];guard=importlib.import_module(script).Guard()
    actor=Quick(Fixed(name,[seeds[j]+2-i],1-i),k)
    last=4
    for t in range(t0+1):
        if t==400:return
        s,b,h,g,p,it,u,v,*_=tr[t]
        z=(s,b,h,g,tuple(p),tuple(map(tuple,it)))if not i else(b,s,g,h,tuple(p),tuple(map(tuple,it)))
        if tr[t][-1] is not None:guard.watch(k,z,i,last)
        last=u
    actor.rng[0].random(t0)
    seq=tr[:t0]
    for t in range(t0,400):
        u=guard.plan(k,z,i,400-t,mode)
        if u is None:u=4
        v=actor.act(z,t,0)
        y,n=step(k,z,*((v,u)if i else(u,v)))
        line=[z[i],z[1-i],z[2+i],z[3-i],z[4],z[5],u,v,n,guard.plans[2]if guard.plans else None]
        seq.append(line)
        guard.watch(k,y,i,u)
        z=y
    result=scan(seq)
    print(name,'index',i,j,t0,predicate,mode,result[:-1])
    for rec in sorted(result[-1],key=lambda x:-x[1])[:3]:
        print(' ',rec)
        start=rec[0]
        print(' ',' '.join(f'{s}>{u},{b}>{v}({r[-1]})' for s,b,h,g,p,it,u,v,*r in seq[max(start,t0):max(start,t0)+16]))
    return seq
if __name__=='__main__':
    k=kitchen(initial(public()[9],3))
    for args in sys.argv[1:]:
        tag,name,script,mode,j,predicate=args.split(':')
        show(k,tag,name,script,int(mode),int(j),predicate)


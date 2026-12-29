from drive19 import *
from sign19 import Record
from lab19 import D,P18
def load(c,m):
    area={'m':'multiroom','b':'bottleneck','r':'ring','o':'open','h':'handoff'}
    key=m if m.isdigit()else area[m[0]]
    nets=[]
    for label in c.files:
        if label=='-':continue
        path=(P18/'build' if label[0]=='@'else D)/'train'/(label.strip('@').replace('#',key)+'.raw')
        nets.append(weights(np.fromfile(path,'f')))
    if any(j>=40 for j in c.modes):
        import json
        from test19 import book
        clf=json.loads((D/'side6.json').read_bytes()) if m=='6' and c.group==5 else json.loads((D/'discrim.json').read_bytes()).get(m)
        return m,clf,nets,book(c.prefix,m,2) if c.group==3 else book(c.prefix,m,1) if c.group in (4,5) else None
    return nets
def move(e,obs,old,m,extra):
    k,i=e.k,e.role
    z=encode(k,obs)
    t=obs['step']
    if not hasattr(e,'match19'):e.match19=Record()
    r=e.match19
    r.update(k,z,i)
    if m<40:
        j=(m-20)%5
        nets=extra if j==4 else [extra[j]]
        boost=(0.,2.,4.,7.)[(m-20)//5]
        prior=None
        if boost:
            prior=old(e,obs)
            if r.n<10 or r.error()<.155 or t>=380 or r.freeze>=29:
                r.life=0
                return r.sent(prior)
        b=drive(k,z,i,t,r,nets,boost,prior)
    else:
        from router19 import route
        return route(e,obs,old,m,extra,r,z)
    if b!=prior:
        r.decisions+=1
        e.response.reset_motion()
        e.exchange.clear()
    return r.sent(b)





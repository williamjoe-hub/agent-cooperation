"""Keep an escape route from an occupied terminal aisle and finish reachable interior jobs."""
from concert26 import Member
from pressure26 import pockets,clear
from dynamics import encode
from work13 import area
from tempest26 import opening,critical,prior,collaborate
from clock25 import plan
from robust import journeys
from concerto26 import attempt
from freeze26 import escape

MODE=0
def inner(k,z,i,r,strong):
    s,q,h,v,ts,it=z[i],z[1-i],z[2+i],z[3-i],z[4],z[5]
    x,y=s//4,q//4
    for gate,inside,depth,dist,edges,faces in pockets(k):
        if x not in depth or y not in depth:continue
        dx,dy=depth[x],depth[y]
        if dx<=dy:
            if strong and r.last_hand>=8 and r.dry>=10 and r.still>=3 and r.peer_hand>=10:
                if dx:return edges[x]
                return clear(k,s,y,inside,h,v,ts)
            continue
        if not strong and r.last_hand<4 and not r.clash and r.dry<5:continue
        routes=journeys(k,s,y)
        free=[p for p,t in zip(k.pots,ts)if t>20 and p in routes]
        hot=[(p,t)for p,t in zip(k.pots,ts)if t<=20 and p in routes]
        choices=[]
        if h==9:
            choices.extend((len(routes[c][0][1]),routes[c][0][1][0])for c in k.goals if c in routes)
        elif h==5:
            for c,t in hot:
                path=routes[c][0][1]
                choices.append((max(len(path),t+1),4 if len(path)==1 and t else path[0]))
        elif h==3:
            choices.extend((len(routes[c][0][1]),routes[c][0][1][0])for c in free)
        elif h==1:
            for c,w in it:
                if c in routes and (w==9 or w==3 and free or w==5 and hot):
                    choices.append((len(routes[c][0][1]),routes[c][0][1][0]))
            if free:
                choices.extend((len(routes[c][0][1]),routes[c][0][1][0])for c in k.onions if c in routes)
            if hot:
                choices.extend((len(routes[c][0][1]),routes[c][0][1][0])for c in k.plates if c in routes)
        if not choices:return edges[x]
        if strong or r.dry>=13:return min(choices)[1]

def choose(e,o,old,solver=plan):
    k=e.k;where=area(k)
    if where!=3:return old(e,o)
    if not hasattr(e,'usher26'):e.usher26=Member()
    r=e.usher26;i=e.role;z=encode(k,o);h=o['remaining']
    r.learn(k,z,i)
    active=critical(k)
    if MODE in (3,4,5):
        active=active and r.t>=4 and (r.active or min(r.fail)<.1*r.t)
    a=None
    if MODE in (0,1,2,3,4,5)and (r.dry>=11 or r.clash>=2 or r.count>=3):
        a=inner(k,z,i,r,MODE in (1,3,5))
        if a is not None:r.route.clear()
    if a is None and active and (not r.available()or min(r.fail)<.1*r.t):
        a=opening(k,z,i,r,h,solver)
    if a is None and r.available():
        if MODE in (2,4) and r.dry<17 and r.last_hand<20 and r.peer_hand<24:
            r.queue.clear()
        else:
            a=escape(k,z,i,r,h,0)
            if a is None:a=attempt(k,z,i,r,h,0)
    return r.send(e,o,prior if active else old,a)


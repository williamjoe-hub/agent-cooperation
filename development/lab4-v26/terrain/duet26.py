"""Combine an episode-local job model with time-expanded and stall-safe navigation."""
from tempo26 import Pilot, load, Path
from concert26 import Member
from concerto26 import observed,attempt,exits
from freeze26 import escape
from pressure26 import pockets,pressure
from robust import journeys
from dynamics import encode
from work13 import area
MODE=0
def bind(k,z,i,r,c,seq,hard=0):
    s,q,w,v,ts,it=z[i],z[1-i],z[2+i],z[3-i],z[4],z[5]
    r.target=c
    r.marker=w,v,tuple(t<=20 for t in ts),it
    r.hard=hard
    r.queue=[]
    for a in seq:
        r.queue.append((s,a))
        s=k.moves[s][a]
    r.queue.reverse()
    return r.queue.pop()[1]if r.queue else None

def resume(k,z,i,r):
    if not r.queue:return
    s,q,w,v,ts,it=z[i],z[1-i],z[2+i],z[3-i],z[4],z[5]
    p,a=r.queue[-1]
    if p!=s or w!=r.marker[0]:r.queue=[];return
    c=r.target
    if c in k.pots and (w==3)!=(ts[k.pots.index(c)]>20):r.queue=[];return
    if c in k.counters and w==1 and c not in dict(it):r.queue=[];return
    if a==5 and c in k.pots and w==5 and ts[k.pots.index(c)]!=0:return 4
    if a<4 and k.moves[s][a]//4==q//4 and (r.clash or r.still>=2):
        r.queue=[]
        return
    if not r.hard and r.marker[2:]!=(tuple(t<=20 for t in ts),it):
        r.queue=[]
        return
    r.queue.pop()
    return a
def playback(k,z,i,r,b,horizon,mode):
    if r.queue:
        a=resume(k,z,i,r)
        if a is not None:return a
        b.slot=-1
    code,stage=1,1200
    net=load(Path(__file__).resolve().parent/'train'/f'job{code}_{stage}.npz')
    a=b.decide(k,z,i,400-horizon,net)
    c=b.chosen
    s,q,w,v,ts,it=z[i],z[1-i],z[2+i],z[3-i],z[4],z[5]
    if c<0 or a==5:return a
    d=k.dist[c][s]
    raw=k.first[c][s]
    hit=raw<4 and k.moves[s][raw]//4==q//4
    rare=r.clash or r.count>=2 or b.loop>=2 or r.dry>=16
    if hit or rare:
        alt=journeys(k,s,q//4).get(c)
        if alt:
            route=alt[0][1]
            if len(route)<=d+4 or hit and rare or r.dry>=25 and r.last_hand>=13:
                b.slot=-1
                return bind(k,z,i,r,c,route,1)
    if mode in (1,2,3,4):
        sty=r.beliefs(k,z,i,False)[0][0]
        rows=exits(k,(s,q,w,v,ts,it),sty)
        paths=[seq for pos,end,gain,seq,cost in rows if pos==c]
        if paths:
            seq=min(paths,key=len)
            b.slot=-1
            return bind(k,z,i,r,c,seq,0)
    if hit or rare:return a
    return raw

def choose(e,o,old):
    k=e.k
    if area(k)<0:return old(e,o)
    if not hasattr(e,'duet26'):e.duet26=(Member(),Pilot())
    r,b=e.duet26
    z=encode(k,o);i=e.role;h=o['remaining']
    r.learn(k,z,i)
    b.watch(k,z,i)
    use=r.available()
    a=None
    w=getattr(e,'rivers25',None)
    if pockets(k) and (not w or not w.active or r.dry>=15):a=pressure(k,z,i,r,0)
    if a is None and use:a=escape(k,z,i,r,h,0)
    if a is not None:r.queue=[];b.slot=-1
    elif use:
        if MODE==2 and (r.count>=3 or r.clash>=2 or r.dry>=19):a=None
        elif MODE==3 and (r.dry>=18 or r.count>=3 or b.loop>=4):a=attempt(k,z,i,r,h,0)
        elif MODE==4 and k.ring:a=attempt(k,z,i,r,h,0)
        else:a=playback(k,z,i,r,b,h,MODE)
    else:b.slot=-1
    b.last=r.send(e,o,old,a)
    return b.last


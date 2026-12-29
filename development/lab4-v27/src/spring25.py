"""Switch to a predictable partner only after a visible run of matching choices."""
from dynamics import encode
from work13 import area
from weather25 import Log
from clock25 import plan,CONFIG
MODE=0
GATES=((12,.071,.13,1,3.2),(16,.066,.125,1,3.0),(21,.065,.113,2,2.8),(12,.071,.13,1,3.2),(9,.086,.135,0,3.6),
       (14,.073,.122,1,2.9),(13,.075,.125,1,3.0))

def eligible(r,mode):
    n,rate,off,events,cap=GATES[mode]
    err=min(r.fail)
    if r.active:
        if (r.t>n+4 and err>max(3,r.t*off) or r.short>cap or r.peer_hand>=37 and r.still>=16):
            r.active=False
            r.route.clear()
            r.cool=9
    elif r.t>=n and not r.cool and err<=max(1,rate*r.t) and r.short<1.65 and r.events>=events:
        r.active=True
    return r.active

def forecast(k,z,i,r,h,mode,algo):
    r.see(k,z,i)
    if not eligible(r,mode):return
    if r.count>=3:
        r.route.clear()
        return
    if not r.route:
        seq=plan(k,z,i,r.style,min(h,CONFIG[algo][0]+1),algo)
        if not seq:
            r.cool=4
            r.active=False
            return
        r.commit(k,z,i,seq,44)
    return r.route.pop()[1]

def choose(e,o,old):
    k=e.k;i=e.role
    where=area(k)
    if where not in (1,3) and not(where==2 and MODE==3):return old(e,o)
    if not hasattr(e,'spring25'):e.spring25=Log()
    r=e.spring25
    algo=2 if MODE==5 and where==1 else 6 if MODE==6 and where==1 else 0
    a=forecast(k,encode(k,o),i,r,o['remaining'],MODE,algo)
    return r.send(e,o,old,a)


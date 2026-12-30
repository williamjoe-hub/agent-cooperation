"""Short and long finite-horizon actions indexed by the present board and remaining time."""
from pathlib import Path
from rail25 import read,key as current
from track25 import Track
from rescue27 import send
from dynamics import encode
import numpy as np

def fetch(k,z,i,path,remaining):
    stamp=current(k,z,i)
    if stamp is None:return
    keys,actions=read(path)
    if stamp<1<<50:
        code=stamp
    else:
        nonwall=set(k.floor).union(k.onions,k.plates,k.goals,k.pots)
        indices=[];kind=0
        for c,h in sorted(z[5]):
            indices.append(c-sum(j<c for j in nonwall))
            kind=kind*3+(0 if h==3 else 1 if h==5 else 2)
        a,b,c=indices
        value=65536+27*(a+b*(b-1)//2+c*(c-1)*(c-2)//6)+kind
        if value>=1<<20:return
        code=(stamp&((1<<34)-1))|(value<<34)
    for target in (code|((remaining+16)<<54),stamp):
        j=int(keys.searchsorted(target if type(target) is not int else np.uint64(target)))
        if j<len(keys)and int(keys[j])==int(target):return int(actions[j])

def table(tag,m):return Path(__file__).parent/('turn30_%s_%d.npz'%(tag,m))
def action(e,o,old,options):
    if getattr(e,'ended29',False):return old(e,o)
    t=o['step'];m=e.surface24;k=e.k;i=e.role
    key,delay,style=options
    if not hasattr(e,'order29'):e.order29=Track()
    w=e.order29;prev=w.last;z=encode(k,o)
    w.observe(k,z,i,t)
    if t>=47 and w.other(12):e.ended29=True
    move=w.last=int(old(e,o))
    if e.active or w.pause>5 or w.blocked>=4 or not w.strong(delay):return move
    top=w.ll.index(max(w.ll))
    if style==1 and i!=0:return move
    if style==2 and i!=1:return move
    if style==3 and max(w.ll)-w.ll[1]<.3:return move
    if style==4 and min(w.bad)>t*.05+.33:return move
    if style==5 and not (w.ll[1]>max(w.ll[0],w.ll[2])):return move
    if style==6 and t<266:return move
    if style==7 and t>=45:return move
    if style==8 and t>=110:return move
    if style==9 and t<300:return move
    if style==10 and not (w.strong(18)and min(w.bad)<.056*t+.45):return move
    name=key.replace('@',str(i)).replace('~',str(top))
    u=fetch(k,z,i,table(name,m),400-t)
    if u is None or u==move or (w.pause>2 and prev==u and u!=4):return move
    a=send(e,u)
    for key in ('turns27','pantry27'):
        if hasattr(e,key):getattr(e,key).last=a
    if hasattr(e,'m25'):e.m25.last=a;e.m25.option=-1
    return w.sent(e,a,32)


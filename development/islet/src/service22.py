"""Select a stochastic response using only progress within this episode."""
from dynamics import encode
from flow19 import compass
from belief20 import Belief
from detect20 import evidence
import numpy as np
from functools import lru_cache
def state_key(k,z,i,kind):
    if len(z[5])>3:return
    co=compass(k);s=co[z[i]]
    q=co[z[1-i]] if kind==1 else z[1-i]
    packed=0
    for p,h in reversed(z[5]):
        if h==9 or p>127:return
        packed=(packed<<8)+p+128*(h==5)
    return (packed<<34)|(s<<25)|(q<<16)|((z[2+i]//2)<<13)|((z[3-i]//2)<<10)|(z[4][0]<<5)|z[4][1]
def lookup(book,key,h):
    if key is None or book is None:return
    keys,moves=book
    if 0<h<=94 and key<(1<<50):
        stamp=key|(h<<57)
        j=int(keys.searchsorted(np.uint64(stamp)))
        if j<len(keys) and int(keys[j])==stamp:return int(moves[j])
    j=int(keys.searchsorted(np.uint64(key)))
    if j<len(keys)and int(keys[j])==key:return int(moves[j])
@lru_cache(1)
def load(path):
    out={}
    with np.load(path,allow_pickle=False) as f:
        for name in f.files:
            if not name.startswith('map'):continue
            m=int(name[3:])
            book={}
            for col in f.files:
                if col.startswith(f'k{m}_'):
                    tag=col.split('_')[1]
                    book[tag]=(f[col],f['a'+col[1:]])
            book["evidence"]=((f[f"obs{m}"],f[f"chance{m}"]),f[f"coef{m}"])
            out[tuple(map(tuple,f[name]))]=(m,book)
    return out

def choose(e,obs,old,config):
    m,books=config
    k,i=e.k,e.role
    z=encode(k,obs)
    if not hasattr(e,'forecast'):e.forecast=Belief()
    r=e.forecast
    predictor,coef=books["evidence"]
    evidence(r,k,r.old,z,i,predictor)
    r.update(k,z,i)
    r.infer(coef)
    def keep():
        return r.sent(old(e,obs))
    def send(u):
        e.response.reset_motion()
        e.exchange.clear()
        r.decisions+=1
        return r.sent(u)
    # Free the only approach to a dispenser if the other cook has been
    # holding the same square throughout an unproductive trip.
    if m==9:
        cell=z[1-i]//4
        r.locked=1+getattr(r,"locked",0) if cell==getattr(r,"spot",None) else 0
        r.spot=cell
        if r.locked>=15 and r.pause18>=80 and r.flat>20 and r.error()>.16 and r.n>=100:
            if any(k.dist[f].get(z[1-i],99)<=2 for f in k.onions+k.pots) and r.locked%14<6:
                if not hasattr(r,"seen22"):r.seen22={}
                r.seen22[z[i]//4]=r.n
                options=[(r.seen22.get(u//4,0),a) for a,u in enumerate(k.moves[z[i]][:4]) if u//4 not in (cell,z[i]//4)]
                if options:return send(min(options)[1])
    if r.n<14 or r.stall>=7 or r.repeat>=4 or r.freeze>=24:return keep()
    err=r.error()
    if m==5:
        # Only switch on sustained, low-error predictions of one style.
        if r.n<48 or err>.078 or r.clan!=0:return keep()
    if m==1:
        # An early chance match creates a misleading division of labor.
        if r.n<36:return keep()
        if err<=.112:
            if r.clan!=0 or err>.087:return keep()
        elif r.prob[2]-max(r.prob[:2])>-6.0 or r.items<4 or err>.38:return keep()
    if err<=.112 and r.clan!=2:
        est=min(range(3),key=r.mistake.__getitem__)
        name="bring" if est==1 else "cool"
        kind=0
    else:
        # Avoid overriding an effective division of labor on a weak or
        # contradictory observation. The pose model merges free directions.
        a,b,c=r.prob
        if (r.n<23 or r.clan!=1 or r.items<2 or err<.125 or err>.405
                or c-max(a,b)>-3.2 or min(r.mistake)<2):return keep()
        if m==9 and b-a>-.55:return keep()
        if m==5 or m==6 and b-a<=.25:return keep()
        if m!=7 and b-a>.25:
            name="motion";kind=3
        else:name="macro";kind=1
    key=state_key(k,z,i,kind)
    u=lookup(books.get(name),key,obs["remaining"])
    if u is None or (r.repeat>=2 and r.last==u and u!=4):return keep()
    return send(u)


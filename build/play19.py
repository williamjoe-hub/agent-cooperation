"""Combine an offline stochastic response and a learned route for each kitchen geometry."""
from functools import lru_cache
import numpy as np
from sign19 import Record
from drive19 import drive,weights
from dynamics import encode
from transfer8 import eligible
from work13 import area
from flow19 import lookup
from tasks18 import Journal

def load(path):
    out={}
    with np.load(path,allow_pickle=False) as d:
        for tag in d.files:
            if not tag.startswith('layout'):continue
            label=tag[6:]
            obj=d[tag]
            key=int(obj) if not obj.ndim else tuple(map(tuple,obj))
            books={}
            for g in (1,2):
                name=f'{label}_{g}'
                if 'keys'+name in d:
                    books[g]=(d['keys'+name],d['moves'+name])
            coeff=d['coef'+label] if 'coef'+label in d else None
            nets=(weights(d['net'+label]),) if 'net'+label in d else None
            out[key]=(label,coeff,nets,books)
    return out

def select(e,obs,table):
    if e.response.unseen:
        if eligible(e.k):
            k=e.k
            region=area(k)
            if region==3:
                # When the quickest ingredient and plate routes lead to different
                # pots, preserve the old division of tasks across rooms.
                p,q=k.pots
                a,b=k.onions[0],k.plates[0]
                if max(min(k.link[c,po] for po in k.pots) for c in (a,b))<6:return
                if (k.link[a,p]-k.link[a,q])*(k.link[b,p]-k.link[b,q])<=0:return
            return table.get(region)
        return
    return table.get(tuple(map(tuple,obs['objects'])))

def choose(e,obs,old):
    label,coeff,nets,books=e.config19
    k,i=e.k,e.role
    t=obs['step']
    z=encode(k,obs)
    if not hasattr(e,'match19'):e.match19=Journal() if not books else Record()
    r=e.match19
    r.update(k,z,i)
    def keep():
        r.life=0
        return r.sent(old(e,obs))
    def send(b,a):
        if b!=a:
            r.decisions+=1
            e.response.reset_motion()
            e.exchange.clear()
        return r.sent(b)
    if not books:
        # Generalist on an unfamiliar map. Stay near the existing route when
        # both cooks are progressing, and keep its closing-time planner.
        if label=='zone3':
            # A room change is expensive. Only take over after a prolonged gap
            # without service and continue the current route on productive teams.
            if r.pause18>=135 and r.error()>=.155:
                r.recover19=True
            if not getattr(r,'recover19',False):
                return keep()
        a=old(e,obs)
        if r.n<10 or r.error()<.155 or t>=380 or r.freeze>=29:
            r.life=0
            return r.sent(a)
        return send(drive(k,z,i,t,r,nets,4.,a),a)
    err=r.error()
    p=r.estimate(coeff) if coeff is not None else 0.
    g=1
    if label=='9':
        if r.n<9 or err<.152:return keep()
        if p>=.45+.10*(r.n<22) and err>.215:r.start19=True
        if getattr(r,'start19',False) and p>=.30:
            # Allow a full solo cycle before abandoning a productive division of work.
            # Repeatedly blocked rooms can switch earlier if neither pot changes.
            if (r.flat>=55 and r.held>=25) or r.pause18>=125:
                r.change=True
            if getattr(r,'change',False):
                return send(drive(k,z,i,t,r,nets),None)
            return keep()
        r.life=0
    elif label=='1':
        if r.n<12 or err<.145:return keep()
        # If a cook has been able to collect soup, keep the established rhythm.
        # The full spatial response is a rescue for an unattended pot.
        if r.overdue>=25 and (r.held>=18 or r.stall>=5 or r.repeat>=3):
            r.rescue=60
        if getattr(r,'rescue',0)>0:
            r.rescue-=1
            g=2
        elif r.n<28 or p>.46 or err>.45:return keep()

    elif label=='6' and p>.42:return keep()
    elif label=='7' and p>.55 and r.n>=16:return keep()
    if g==1 and (r.n<10 or err<.145):return keep()

    if r.stall>=7 or r.repeat>3 or r.freeze>=27 or t>=375:return keep()
    b=lookup(k,z,i,books[g],g)
    if b is None or (r.repeat>=2 and r.last==b and b!=4):return keep()
    return send(b,old(e,obs))






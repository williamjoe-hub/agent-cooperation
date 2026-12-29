"""Deploy a role-aware policy on familiar boards and agreement-gated corrections on new ones."""
import numpy as np
from memory16 import Evidence,weights,policy
from dynamics import encode
from work13 import area
from transfer8 import eligible
from hatch16 import signal
from request16 import signal as request
from filter16 import adjust

def load(path):
    table={}
    with np.load(path,allow_pickle=False) as data:
        for key in data.files:
            if not key.startswith('board'):continue
            v=key[5:]
            models=tuple(weights(data[part+v]) if part+v in data else None for part in ('left','right'))
            table[tuple(map(tuple,data[key]))]=(int(data['code'+v]),models)
        for key in data.files:
            if key.startswith("area"):
                zone=int(key[4:])
                table[zone]=(53,tuple(weights(data[p+str(zone)])for p in ("route","crossroute")))
    return table

def select(e,obs,table):
    board=tuple(map(tuple,obs['objects']))
    if board in table:return table[board]
    if e.response.unseen and e.k.bridge and len(e.k.pots)==2:return 63,()
    if e.response.unseen and eligible(e.k):
        return table.get(area(e.k))
    return None

def choose(e,obs,old):
    code,nets=e.config16
    if code==63:return request(e,obs,3,old)
    if code==33:return signal(e,obs,3,old)
    if code==53:return adjust(e,obs,nets,old)
    if not hasattr(e,'rec16'):e.rec16=Evidence()
    r=e.rec16
    z=encode(e.k,obs);k=e.k;i=e.role;t=obs['step']
    r.update(k,z,i)
    use=r.n>=15 and r.error()>=.215 and t<379
    if r.amber:
        r.amber-=1
        use=False
    if (r.freeze>33 or r.quiet>=44) and r.mode:
        r.amber=15
        use=False
    if not use:
        if r.mode:
            e.response.reset_motion()
            e.exchange.clear()
            for a in ('adapt','match14'):
                if hasattr(e,a):delattr(e,a)
            r.mode=False
        return r.sent(old(e,obs))
    r.mode=True
    r.decisions+=1
    return r.sent(policy(r,k,z,i,t,nets,code,e))


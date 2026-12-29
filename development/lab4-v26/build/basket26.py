"""Supply-side handoff policy. Let the opposite cook choose their own service rhythm."""
from track25 import Track,override
from public25 import Arrival,bank,load,choose
from dynamics import encode
from sprout25 import Pass
from terrace25 import Long

def accept(m,a,z,t,w,i,bundle,v):
    if t not in (15,21,29,38,52,67,82,102,126,151):return
    if w.strong(6) or min(w.bad)<max(3,.129*t):return
    p=a.classify.vote(a.k,z,i,t,m,bank(bundle('arrival10')))
    rule,imit,train,pg,cold=map(float,p)
    late=w.dry>=25 or w.still>=19 or w.nochange>=23
    if v==1:
        if t>=21 and (train>.51 or imit+train>.82 and rule<.1):return ('sifter300',0)if m==2 else ('mantle300',1)
    if v==2:
        if t>=21 and rule<.21:return ('sifter300',0) if m==2 else ('mantle300',0)
    if v==3:
        if train>.75 or late and train>.55:return ('sifter900',0) if m==2 else ('mantle600',1)
    if v==4:
        if t>=21 and train>.76 or t>=29 and train>.45 and rule<.1:return ('sifter300',0)if m==2 else ('mantle300',0)
def act(e,o,old,bundle,v=1):
    k=e.k;i=e.role;t=o['step'];m=e.surface24
    if m not in (2,8):return old(e,o)
    if getattr(e,'basket_closed',False):return old(e,o)
    z=encode(k,o)
    if not hasattr(e,'basket'):
        if z[i]not in k.feed:
            e.basket_closed=True
            return old(e,o)
        a=e.basket=(Pass if m==2 else Long)(k,z,i)
        a.still_me=0;a.dry25=0;a.notes=Track();a.classify=Arrival()
    a=e.basket;w=a.notes
    w.observe(k,z,i,t)
    if t:
        a.note(z,w.last,t)
        a.still_me=a.still_me+1 if z[i]==w.before[i] and z[2+i]==w.before[2+i] else 0
        a.dry25=w.dry
    if not getattr(a,'adopted',None):
        a.classify.watch(k,z,i,t,w.last)
        if not e.active:
            key=accept(m,a,z,t,w,i,bundle,v)
            if key:
                a.adopted,a.shake=key;a.pick=-1
        if t>=151 and not getattr(a,'adopted',None):e.basket_closed=True
    if getattr(a,'adopted',None) and not e.active:
        u=choose(a,z,t,load(bundle(a.adopted)),a.shake)
        return w.sent(e,override(e,u),13)
    w.last=int(old(e,o))
    return w.last
def trial(e,o,old,v,more):
    from pathlib import Path
    from maple26 import trial as maple
    def params(name):
        tag=name.rstrip('0123456789')
        s=Path(__file__).parent/'act'/tag/('net'+name[len(tag):]+'.npz')
        return s if s.exists()else e.root24/('fit25_'+name+'.npz')
    return act(e,o,lambda e,o:maple(e,o,old,3,more),params,v)


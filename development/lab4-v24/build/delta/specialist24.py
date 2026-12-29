"""Within-episode evidence for learned partners. No match labels or cross-episode state."""
from functools import lru_cache
import exit24
import evidence24, flight24, pilot24, tray24, decide24

class Record:
    def __init__(self):
        self.stat=evidence24.Bayes()
        self.fed=self.held=self.drop=self.cups=self.takes=self.sold=0
        self.fedat=self.cupat=self.servedat=800
        self.first=0
        self.focus=0
        self.old=None
        self.delay=0
        self.since=0
        self.static=0
        self.active=0
        self.frozen=0
        self.last=0
        self.focus_end=-1
        self.trigger=None
    def observe(self,e,m):
        r,s=e.track24,e.sense24
        t=r.t;z=s.previous;i=e.role;k=e.k;j=i^1
        old=self.old;self.old=z
        if old is None:return
        if t<=52 or t<148 and t%4==0 or t%12==0:
            if not hasattr(self,'nets'):self.nets=evidence24.load(e.root24/'evidence24.npz',m)
            self.stat.watch(k,old,z,i,s.last,t,self.nets)
        a=old[j];b=z[j]
        h=old[2+j];v=z[2+j]
        self.since+=1
        self.static+=int(a//4==b//4)
        self.active+=int(a//4!=b//4)
        self.frozen=self.frozen+1 if h==v else 0
        if h!=v:
            cell=a//4+(-k.w,k.w,1,-1)[a%4]
            if v==3:self.takes+=1
            if v==5:
                self.cups+=1;self.cupat=min(t,self.cupat)
            if h==3 and cell in k.pots:
                self.fed+=1;self.since=0;self.fedat=min(t,self.fedat)
            if v==9:self.held+=1;self.since=0
            if h==9 and cell in k.goals:
                self.sold+=1;self.servedat=min(t,self.servedat);self.since=0
            if h==9 and cell in k.counters:self.drop+=1
            if self.first==0 and v in (3,5):self.first=v

def raw(e,m,w,p):
    t=e.track24.t
    if t<15 or w.stat.examples<9:return False
    warm,fresh,u,v,gap,margin=w.stat.features()
    prob=p[-1]
    if m==0:
        return ((prob>.53 and margin>-.075)or
            (prob>.13 and margin>.136)or
            (p[4]+p[5]>.72 and margin>.17 and gap>.12))
    if m==1:
        return ((prob>.6 and margin>-.08)or
            (prob>.30 and margin>.085)or
            (p[4]+p[5]>.67 and margin>.175 and gap>.15))
    if m==7:
        return ((prob>.53 and margin>-.075) or
              (p[4]+p[5]>.67 and margin>.06) or
              (margin>.20 and prob>.10))
    if m==4:return prob>.58 and margin>-.10 or margin>.32 and p[5]+p[4]>.62
    if m in (5,6):return prob>.54 and margin>-.09 or margin>.38 and p[4]+p[5]>.54
    return False

def route(e,m,s,r,w):
    t=r.t
    group=pilot24.recommend(e,e.k,m,e.model24)
    if t<14:return -1
    p=flight24.profile(e,s,r)
    err=min(s.loss)
    if err<3 or err<=.085*t or p[0]>.49 or sum(s.prob[:3])>.52:return -1
    if m==0:
        warm,fresh,a,b,gap,margin=w.stat.features()
        if raw(e,m,w,p) and (margin>.06 or p[5]>.82 and margin>-.05):
            return 10
        if group==6 or p[4]>.38 or p[4]+p[5]>.56:
            return 6
        if err>=.15*t and (w.since>=23 or r.drought>=26):
            return 6
    if raw(e,m,w,p):
        if m==7:
            # A partner who repeatedly scoops on the plate side needs a supplier.
            if w.sold>=1 and w.sold*3>=w.fed or (w.cups and not w.fed and t>=33 and not w.drop):
                return 11
            if w.fed>=2 or w.drop:return 10
            if t>=64 and w.fed<1:return -1
            if w.fed==1 and w.cups==0:return 10
            return -1
        if m==4:
            if w.sold or w.held>1 or w.fed>=2:return -1
            if t<30:return -1
        if m==6 and t<22 and not w.fed and not w.held:return -1
        return 10
    if p[5]>.59 or (p[4]+p[5]>.83 and p[5]>.48):return -1
    if group==6:
        if m==0:
            x=w.stat.features()
            if x[0]<-.76 and x[2]<-.86 and r.drought<24:return -1
        if p[5]>.32:return -1
    if group in (3,4,5):
        if p[5]+p[4]>.57 or sum(p[1:4])<.30:return -1
        if m==1 and group in (4,5)or m==6 or m==7 and group in (3,5):
            return 9
    return group

def act(e,obs,old,m):
    if not hasattr(e,'record24'):e.record24=Record()
    s=e.sense24;r=e.track24;w=e.record24
    w.observe(e,m)
    if e.active:return old(e,obs)
    if m==0:
        if not hasattr(w,'station'):w.station=Record()
        if r.t<12 or min(s.loss)>=.079*r.t or w.since>=25:
            a=exit24.select(e,w.station,0)
            if a is not None:return a
    g=route(e,m,s,r,w)
    w.last=g
    books=e.books24
    if g>=10:
        group=e.expert24.get(g,{})
        alias=6
    else:
        group=books;alias=g
    if s.previous[5] and any(v==9 for c,v in s.previous[5]):
        if alias not in group or decide24.decision(e,s.previous,alias,group,obs['remaining']) is None:
            a=tray24.choose(e,obs)
            if a is not None:return a
    return pilot24.react(e,obs,old,group,alias,m)


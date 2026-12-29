"""Within-round posterior and event tracking using visible transitions only."""
from functools import lru_cache
from cross import intend
from dynamics import step,encode
from math import log

class Track:
    def __init__(self):
        self.old=None
        self.last=4
        self.bad=[0,0,0]
        self.ll=[0.,0.,0.]
        self.n=0
        self.blocked=0
        self.same=0
        self.nochange=0
        self.silent=0
        self.still=0
        self.fetched=self.fed=self.ready=self.plated=self.sold=0
        self.moved=self.jams=self.pause=self.dry=0
        self.stats=[[0]*10,[0]*10]
        self.since=[[0]*10,[0]*10]
        self.step=-1
    def observe(self,k,z,i,t):
        o=self.old
        self.before=o
        self.old=z
        self.step=t
        if o is None:return
        self.n+=1
        j=1-i
        self.pause=(self.pause+1)if z==o else 0
        self.same=(self.same+1)if z[2:]==o[2:]else 0
        self.still=(self.still+1)if z[j]//4==o[j]//4 else 0
        self.moved+=z[j]//4!=o[j]//4
        self.nochange=(self.nochange+1)if z[j+2]==o[j+2]else 0
        self.blocked=(self.blocked+1) if k.moves[o[i]][self.last]//4!=z[i]//4 else 0
        self.jams+=int(self.blocked>0)
        self.silent+=1
        self.dry+=1
        for role,h in enumerate((i,j)):
            prev=o[h+2];now=z[h+2]
            if prev==now:continue
            target=o[h]//4+(-k.w,k.w,1,-1)[o[h]%4]
            code=(0 if now==3 else 1 if now==5 else 2 if prev==3 and target in k.pots else
                  3 if now==9 and target in k.pots else 4 if prev==9 and target in k.goals else
                  5 if prev==3 else 6 if prev==5 else 7 if prev==9 else 8)
            if target in k.counters and now!=1:self.stats[role][9]+=1
            self.stats[role][code]+=1
            self.since[role][code]=t
            if code in (2,3,4):
                if h==j:self.silent=0
                self.dry=0
        self.fetched,self.plated,self.fed,self.ready,self.sold=self.stats[1][:5]
        if o[j+2]!=z[j+2]:poss=(5,)
        elif o[j]!=z[j]:poss=(z[j]%4,)
        else:
            poss=tuple(b for b in range(6)if step(k,o,*((b,self.last)if i else(self.last,b)))[0]==z)
            if not poss:return
        motions=sum(b<5 for b in poss)
        for g in range(3):
            act=intend(k,o[j],o[j+2],o[i+2],o[4],o[5],g)
            eps=(.05,.035,.025)[g]
            if act<0:
                act=4;eps+=.15*(1-eps)
            elif act<4 and k.moves[o[j]][act]//4==o[i]//4:
                act=4;eps+=(.1 if g==2 else .25)*(1-eps)
            self.bad[g]+=act not in poss
            self.ll[g]+=log(max(.0001,(1-eps)*(act in poss)+eps*.2*motions))
    def strong(self,lo=9):
        return self.n>=lo and min(self.bad)<=.076*self.n+.42 and max(self.ll)>-.43*self.n-1.
    def other(self,lo=8):
        return self.n>=lo and (min(self.bad)>=.118*self.n+1.1 or max(self.ll)<-.53*self.n-4.0)
    def sent(self,e,a,channel):
        self.last=int(a)
        e.mode25=channel
        if channel>0:e.hits25=getattr(e,'hits25',0)+1
        return self.last
def entry(e,obs):
    if not hasattr(e,'track25'):e.track25=Track()
    w=e.track25
    z=encode(e.k,obs)
    w.observe(e.k,z,e.role,obs['step'])
    return w,z
def override(e,act):
    e.exchange.clear()
    e.response.reset_motion()
    return int(act)

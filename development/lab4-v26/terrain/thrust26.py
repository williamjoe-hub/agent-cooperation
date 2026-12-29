"""Predict the currently pursued station and infer role timing from observed trajectories."""
from functools import lru_cache
from concert26 import task,motion
from glide26 import Watch
from dynamics import advance17,step

class Reader(Watch):
    def __init__(self):
        super().__init__()
        self.approach={}
        self.dish_tries=0
        self.dish_time=0
        self.defer=0
        self.steps=self.errors=0
        self.stock_age={}
        self.offer_seen=0
        self.reserved=0
        self.distress=0
        self.turns=0
        self.felt=False

    def update(self,k,z,i):
        old=self.prev
        self_intent=self.prev is not None and self.prev[3-i]==z[3-i]
        self.update_time(k,z,i)
        if old is None:return
        j=1-i
        q,v,h,ts,it=z[j],z[3-i],z[2+i],z[4],z[5]
        oq,ov=old[j],old[j+2]
        if self_intent:
            if v==9:sites=k.goals
            elif v in (3,5):sites=tuple(c for c,t in zip(k.pots,ts)if (t>20)==(v==3))
            else:sites=k.onions+(k.plates if min(ts)<=20 else ())+tuple(c for c,w in it)
            best=False
            if sites:
                self.steps+=1
                for c in sites:
                    d=k.dist[c]
                    delta=d[oq]-d[q]
                    best|=delta>0 or v==5 and d[oq]==1
                    self.approach[c]=self.approach.get(c,0.)*.76+delta
                self.errors+=int(not best)
        else:
            if ov==1 and min(old[4])<=20 and old[i+2]!=5:
                if v==5:
                    self.dish_tries+=1
                    self.dish_time+=min(20,min(old[4])+max(0,int(self.turns*.72)))
                if v==3 and min(old[4])<=7:self.defer+=1
            self.approach.clear()
            self.turns=0
        self.turns+=1
        if self.dry>=15 or self.clash>=3 or self.count>=3 and self.last_hand>=11:
            self.distress=21
        else:self.distress=max(0,self.distress-1)
        oldstock=self.stock_age
        self.stock_age={c:oldstock.get(c,0)+1 for c,w in it}
        if any(x>=14 for x in self.stock_age.values()):self.offer_seen=1
    def update_time(self,k,z,i):
        return super().update(k,z,i)
    def profiles(self,k,z,i):
        fill,lead,stock,frozen,pct=self.beliefs(k,z,i,False)[0][0]
        if self.dish_tries>=2:
            timing=self.dish_time/self.dish_tries
            lead=4 if timing<=5 else 9 if timing<=11 else 14 if timing<=15 else 20
        if self.defer>self.dish_tries+1:lead=-2 if self.plate==0 else 3
        if self.peer_hand>=25 and self.still>=8:frozen=True
        if self.still>7 or self.peer_hand>=19:pct=max(3,pct-1)
        if stock and self.offer_seen and self.offer<2:stock=False
        first=None
        if self.approach:
            scores=sorted((d,c)for c,d in self.approach.items())
            v=z[3-i]
            if scores[-1][0]>=.85 and (len(scores)==1 or scores[-1][0]-scores[-2][0]>=.8):
                c=scores[-1][1]
                if c in k.pots and ((v==3)==(z[4][k.pots.index(c)]>20)) or c in k.goals and v==9 or c in k.onions and max(z[4])>20 or c in k.plates and min(z[4])<=20:
                    first=c
        main=fill,lead,stock,frozen,pct
        if frozen:return ((main,.76,None),((fill,lead,stock,False,4),.24,None))
        weak=self.still>7 or self.peer_hand>=20
        lower=-2 if lead in (-2,4)or self.defer>self.plate else 6
        early=20 if lead<10 else 42
        shift=0 if fill>=2 else 5
        return ((main,.48,first),((shift,lower,stock,weak,max(3,pct-2)),.28,None),((fill,early,stock,False,min(10,pct+1)),.24,first))

@lru_cache(12288)
def front(k,q,v,h,ts,it,belief,forced):
    if forced is None:return motion(k,q,v,h,ts,it,belief)
    a=k.first[forced][q]
    if a!=5:return a,k.moves[q][a],v,advance17(ts),it,0
    end,r=step(k,(q,q,v,h,ts,it),5,4)
    return a,q,end[2],end[4],end[5],r


"""Counter service recovery under missing plates and interrupted deliveries."""
from functools import lru_cache
from dynamics import encode
# Arrival threshold and delay, mode for stalled hand, idle placement.
CASES={'r1':(21,0,54,0,0),'r2':(22,0,14,0,0),'r3':(22,4,9,0,0),
       'r4':(23,3,8,0,0),'r5':(21,3,82,0,0),'r6':(22,2,22,0,0),
       'r7':(21,0,54,1,1),'r8':(21,0,54,2,2),'r9':(21,0,54,3,3),
       'r10':(21,3,82,2,4),'r11':(21,3,82,2,5),'r12':(21,3,82,2,6),
       'r13':(21,3,82,2,7),'r14':(21,3,82,2,8),'r15':(21,3,82,2,9),
       'r16':(21,3,82,2,10),'r17':(21,3,82,2,11),'r18':(21,3,82,2,12)}
def selected(label):return CASES[label]
@lru_cache(256)
def profile(k):
    return [c for c in k.counters if c not in k.bridge and any(s in k.feed for s in k.dist[c])]
class Monitor:
    def __init__(self):
        self.prev=None
        self.mate=self.frozen=self.held=self.turns=self.pause=self.gap=0
        self.ready=self.switch=None
        self.saved=0
    def choice(self,k,z,i,t,cfg):
        s,q,h,v,ts,items=z[i],z[1-i],z[2+i],z[3-i],z[4],z[5]
        if self.prev:
            self.mate=self.mate+1 if v==self.prev[3-i]else 0
            self.frozen=self.frozen+1 if ts==self.prev[4] and v==self.prev[3-i]else 0
            self.held=self.held+1 if h==self.prev[2+i]else 0
            self.turns=self.turns+1 if ts==self.prev[4]else 0
        self.prev=z
        tab=dict(items)
        d,kf,D=k.dist,k.first,k.link
        o,b,g=k.onions[0],k.plates[0],k.goals[0]
        extra=[c for c,a in items if c in k.bridge and a==3]
        bowls=[c for c,a in items if c in k.bridge and a==5]
        free=[c for c in k.bridge if c not in tab]
        if s not in k.feed:
            if cfg[4]>=4 and not (k.w==9 and k.pots==(6,78) and k.bridge==(13,22,31,40,49,58,67)):
                if cfg[4]in(5,6) and self.turns>=18 and min(ts)>20 and (h==5 or len(bowls)>=1):
                    if h==1 and extra:return kf[min(extra,key=lambda c:d[c][s])][s]
                    if h==1 and v==3 and free:
                        a=kf[min(free,key=lambda c:d[c][q])][s]
                        return 4 if a==5 else a
                    if h==1 and len(bowls)>=2:
                        which=min(bowls,key=lambda c:d[c][q])if cfg[4]==5 else max(bowls,key=lambda c:D[c,o])
                        return kf[which][s]
                    if h==5:
                        shelf=[c for c in k.counters if c not in tab and c not in k.bridge and s in d[c]]
                        if shelf:return kf[min(shelf,key=lambda c:d[c][s])][s]
                    if h==1 and free:
                        a=kf[min(free,key=lambda c:D[c,o]+.1*d[c][s])][s]
                        return a if a!=5 else 4
                return None
            if h==3 and min(ts)<=cfg[1] and 21<=max(ts)<=cfg[0] and not bowls and v!=5:
                p=k.pots[ts.index(max(ts))]
                if kf[p][s]==5:
                    self.pause+=1
                    delay=cfg[2] if max(ts)==21 or cfg[0]==21 else min(11,cfg[2])
                    if self.pause<=delay:return 4
            else:self.pause=0
            return None
        if not cfg[3]:return None
        near=lambda loc,possible:min(possible,key=lambda c:d[c][loc],default=None)
        toward=lambda p,possible:min(possible,key=lambda c:D[c,p]+.2*d[c][s],default=None)
        if cfg[4]>=9:
            target=cfg[4]
            if v==9:
                if self.mate<(15 if target==9 else 21 if target==10 else 26):return None
                if target==12:
                    if h==1:
                        if len(extra)>1:return kf[near(s,extra)][s]
                        if not bowls:return kf[b][s]
                    if h==5 and free:return kf[toward(g,free)][s]
                    if h==3 and not extra and free:return kf[toward(g,free)][s]
                    return 4
                # Once a serving attempt has stalled, take outstanding onions
                # off the shared line so the cook can focus on the goal.
                if h==1 and extra:
                    return kf[near(q if target!=10 else s,extra)][s]
                if h==3:
                    if not extra and target==10 and self.mate%20<12:return 4
                    site=near(s,[c for c in profile(k)if c not in tab])
                    if site is not None:return kf[site][s]
                if h==1 and not extra and not bowls and self.mate>=27:return kf[b][s]
                if h==5 and free:
                    site=toward(g,free)if target!=11 else max(free,key=lambda c:d[c][q])
                    return kf[site][s]
                if bowls and self.mate%37>=28 and h==1:return kf[near(s,bowls)][s]
                return 4
            if v==3:
                if target not in (10,11) or self.mate<35 or max(ts)<=20:return None
                if h==1 and extra:
                    return kf[near(q,extra)][s]
                if h==3:
                    if self.mate%27<16:return 4
                    if free:
                        p=near(q,[c for c,u in zip(k.pots,ts)if u>20])
                        return kf[toward(p,free)][s]
                if h==1 and not extra:return kf[o][s]
                if h==5 and free:return kf[near(q,free)][s]
                return 4
            if v==5 and self.mate>=23 and min(ts)>20:
                if h==1 and extra:return kf[near(q,extra)][s]
                if h==3 and extra:
                    site=near(s,[c for c in profile(k)if c not in tab])
                    if site is not None:return kf[site][s]
                if h==3 and self.mate%22>=14 and free:return kf[near(s,free)][s]
                return 4
        if cfg[4]>=4:
            if v==1 and max(ts)!=0 and self.frozen<24:return None
            if v==9 and self.mate<(23 if cfg[4]!=6 else 29):return None
            if v==3 and cfg[4]in(6,7):return None
            if v==5 and cfg[4]==6 and self.frozen<9:return None
            if v==9 and cfg[4]==7:return None
            if v==3 and self.mate<23 and cfg[4]==8:return None
        if v==1 and self.frozen>=12 and min(ts)==0 and free:
            # Reach the shelf closest to the cook before collecting the old offer.
            slot=near(q,free)
            if h==5:return kf[slot][s]
            if h==3:
                site=near(s,[c for c in profile(k)if c not in tab])
                if site is not None:return kf[site][s]
            if h==1:
                if bowls and (len(bowls)>=2 or cfg[4]==1):
                    far=max(bowls,key=lambda c:d[c][q])
                    if d[far][q]>d[slot][q]+1:return kf[far][s]
                    if self.frozen%17>=10:return kf[near(s,bowls)][s]
                elif len(bowls)<=1:return kf[b][s]
        if v==9 and self.mate>=15 and free:
            slot=toward(g,free)
            if h==1:
                if len(extra)>=2:return kf[near(s,extra)][s]
                return kf[o][s]
            return kf[slot][s]
        if v==5 and self.mate>=17 and min(ts)==0 and self.frozen>=5 and not bowls and free:
            if h==1:return kf[b][s]
            slot=toward(k.pots[ts.index(0)],free)
            if h==3 and extra:
                place=near(s,[c for c in profile(k)if c not in tab])
                if place is not None:return kf[place][s]
            return kf[slot][s]
        if v==3 and self.mate>=19 and max(ts)>20 and free:
            p=near(q,[c for c,u in zip(k.pots,ts)if u>20])
            shelf=toward(p,free)
            if cfg[3]==2 and self.mate%24<=9:
                if h==1 and extra:return kf[near(s,extra)][s]
                if h==3:return 4
            if cfg[3]==1 and self.mate%29<=17:
                if h==1 and extra:return kf[near(s,extra)][s]
                if h==3:return 4
            if h==1:
                if cfg[3]==3 and not bowls:return kf[b][s]
                if not extra:return kf[o][s]
                far=max(extra,key=lambda c:D[c,p])
                if D[far,p]>D[shelf,p]+1:return kf[far][s]
                return 4
            return kf[shelf][s]
        return None


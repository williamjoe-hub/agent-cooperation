"""Progress-triggered relay repairs. Delays are measured only in the current episode."""
from functools import lru_cache
from dynamics import encode
from cross24 import Relay
import os
def coeff(file,j):
    from pathlib import Path
    text=(Path(__file__).parent/(file+'.txt')).read_text().splitlines()
    return tuple(map(float,text[j].split()[3:]))
F=coeff('trainHL',-5)
R=coeff('trainHR',-10)
class Monitor:
    def __init__(self):
        self.prev=None;self.mate=self.frozen=self.unserved=self.stuck=self.clog=self.hold=0
        self.controller=None
        self.meals=self.missing=0;self.breaker=0
    def observe(self,k,z,i):
        prev=self.prev
        if prev:
            self.mate=self.mate+1 if z[3-i]==prev[3-i]else 0
            self.hold=self.hold+1 if z[2+i]==prev[2+i]else 0
            self.frozen=self.frozen+1 if z[4]==prev[4] and z[3-i]==prev[3-i]else 0
            self.stuck=self.stuck+1 if z[4]==prev[4]else 0
            if prev[3-i]==9 and z[3-i]==1 or prev[2+i]==9 and z[2+i]==1:self.meals+=1
        self.prev=z
    def choice(self,k,z,i,t,cfg):
        self.observe(k,z,i)
        s,q,h,v,ts,items=z[i],z[1-i],z[2+i],z[3-i],z[4],z[5]
        stock=dict(items)
        loose=[c for c,a in items if c in k.bridge]
        bowls=[c for c in loose if stock[c]==5]
        onions=[c for c in loose if stock[c]==3]
        d,kf=k.dist,k.first
        if s in k.feed:
            if cfg[1] and self.controller is None:
                # Unproductive travel: one item has stayed in the cook's
                # hand through a full viable trip to its destination.
                if (v==3 and max(ts)>20 and self.mate>=cfg[1]
                      or v==5 and min(ts)==0 and self.mate>=cfg[1]
                      or v==1 and self.frozen>=cfg[1]+5 and loose
                      or self.stuck>cfg[1]+22):
                    self.controller=Relay()
            if self.controller:
                return self.controller.act(k,z,i,t,F,1)
            return None
        # When one pot is done and the second only needs one onion, some
        # suppliers keep producing onions until all burners are unavailable.
        # Leave their last shared onion visible until a plate is on the way.
        urgent=min(ts)<=cfg[3] and max(ts)==21 and not bowls and v!=5 and h in(1,3)
        if cfg[0]<0:
            if urgent and h==3:
                goal=k.pots[ts.index(21)]
                act=kf[goal][s]
                if act==5:
                    self.breaker+=1
                    if self.breaker<=-cfg[0]:return 4
            else:self.breaker=0
            return None
        if cfg[0] and urgent and (onions or h==3):
            self.unserved+=1
            if self.unserved<=cfg[0]:
                if h==3:return 4
                a=kf[min(onions,key=lambda c:d[c][s])][s]
                return 4 if a==5 else a
        else:self.unserved=0
        if cfg[2]:
            if self.controller is None and (self.stuck>=cfg[2] and min(ts)>20 or self.stuck>=cfg[2]+12):
                self.controller=Relay()
            if self.controller:return self.controller.act(k,z,i,t,R,1)
        return None
def selected(label):
    return {'G':(-14,0,0,0),'H':(-29,0,0,0),'I':(-57,0,0,0),'J':(-86,0,0,0),'A':(7,14,22,0),'B':(18,19,28,0),'C':(35,11,18,0),'D':(16,0,0,4),'E':(14,0,0,0),'F':(30,0,0,0)}[label]


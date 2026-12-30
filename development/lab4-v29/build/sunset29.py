"""Task completion times relative to the fixed 400-step order deadline."""
from functools import lru_cache
import numpy as np
from history29 import Room,Hall

@lru_cache(64)
def distances(k):
    L=k.link
    return tuple((min(L[c,p]for c in k.onions),min(L[c,p]for c in k.plates),
                  min(L[p,c]for c in k.goals),min(L[p,c]+L[c,p]for c in k.onions),
                  min(L[p,c]+L[c,p]for c in k.plates))for p in k.pots)
class Deadline:
    def features(self,z,t):
        x,h=super().features(z,t)
        k=self.k;i=self.i
        left=400-t
        parts=[left<=dt for dt in (5,10,15,20,25,30,35,40,45,50,60,70,80,90,110,130)]
        def slack(v):parts.extend((max(-1.,min(1.,(left-v)*.107)),v<=left))
        for u,(w,cost) in enumerate(zip(z[4],distances(k))):
            n=max(0,w-20)
            f,p,g,loop,dishes=cost
            bowl=[];onion=[];direct=[];delivery=[]
            for j in (i,1-i):
                hand=z[2+j];s=z[j]
                d=k.dist[k.pots[u]][s];direct.append(d)
                bowl.append(d if hand==5 else min(k.dist[c][s]for c in k.plates)+p+(0 if hand==1 else 3))
                onion.append(d if hand==3 else min(k.dist[c][s]for c in k.onions)+f+(0 if hand==1 else 4))
                delivery.append(min(k.dist[c][s]for c in k.goals)+(0 if hand==9 else g+1))
            ready=w+1 if n==0 else min(onion)+21 if n==1 else max(onion)+21 if n==2 else max(max(onion),min(onion)+loop)+21
            for a in (0,1):
                eta=max(bowl[a],ready)+g
                for v in (eta,eta+loop*2+21+g,onion[a]+21+g,onion[a]+21+g+loop,onion[a]+21+g+2*loop,
                          bowl[a]+g,max(bowl[a],onion[1-a]+21)+g,direct[a]+g+21,delivery[a],eta+g+dishes):slack(v)
            for off in (0,1,loop,2*loop,21):slack(ready+g+off)
            for a in (0,1):parts.extend((bowl[a]<=ready,onion[a]<=onion[1-a],bowl[a]<=bowl[1-a]))
        if len(k.pots)<2:parts.extend([0]*56)
        return np.concatenate((x,np.asarray(parts,'f'))),h
class LateRoom(Deadline,Room):pass
class LateHall(Deadline,Hall):pass

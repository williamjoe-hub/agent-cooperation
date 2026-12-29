"""Diagnose a blocked ingredient dispenser and reserve a second work site."""
from dynamics import encode
from room20 import Watch,paths
from sign19 import Record
from robust import journeys
class Rescue(Watch):
    def __init__(self):
        super().__init__()
        self.camp=self.starved=self.cool=self.offer=self.traffic=0
        self.last=4
        self.reserved=None
        self.relocate=0
        self.track=Record()
        self.near=[]
        self.where=[]
        self.drops=0
    def check(self,k,z,i,mode):
        s,q,h,y,ts,it=z[i],z[1-i],z[i+2],z[3-i],z[4],z[5]
        a=k.onions[0]
        prev=self.z
        self.see(z,i)
        self.track.update(k,z,i)
        self.camp=self.camp+1 if k.dist[a][q]<=3 and min(ts)>20 else 0
        self.starved=self.starved+1 if self.flat and h==1 and min(ts)>20 and k.dist[a][s]<5 else 0
        if prev is not None and h==1 and prev[i+2]==5:self.drops+=1
        self.near=(self.near+[q//4])[-25:]
        self.where=(self.where+[s//4])[-14:]
        self.traffic=self.traffic+1 if self.track.clash else max(0,self.traffic-1)
        if mode in (30,31,32) and self.camp>=14 and self.starved>=13 and self.since>=20 and self.cool<self.age:
            self.offer=self.age+(21 if mode!=32 else 31)
            self.cool=self.age+41
            self.relocate+=1
            self.reserved=None
        if self.offer>self.age:
            if not self.flat or h in (3,9) or k.dist[a][q]>4 or self.since<3:self.offer=0
            elif mode!=30 or self.relocate%2:
                b=k.plates[0]
                if h==1:
                    stock=[c for c,w in it if w==5]
                    return k.first[min(stock+[b],key=lambda c:k.dist[c][s])][s]
                spots=[c for c in k.counters if c not in dict(it)]
                if spots:
                    p=min(k.pots,key=lambda p:(ts[k.pots.index(p)],k.link[p,b]))
                    d=min(spots,key=lambda c:k.dist[c][s]+k.link[c,p]*2)
                    return k.first[d][s]
        if mode in (30,31,32,33) and min(ts)>20 and self.since>31 and self.work*49<self.age and k.dist[a][q]>5 and h in (1,3):
            if k.dist[a][s]<5 or self.safe>self.age:
                if k.dist[a][s]<4:self.safe=self.age+20
                return self.action(k,z,i)
        return None
def choose(e,obs,old,mode=30):
    if not hasattr(e,'rescue21'):e.rescue21=Rescue()
    r=e.rescue21
    a=r.check(e.k,encode(e.k,obs),e.role,mode)
    if a is None:a=old(e,obs)
    else:e.response.reset_motion();e.exchange.clear()
    return r.track.sent(a)

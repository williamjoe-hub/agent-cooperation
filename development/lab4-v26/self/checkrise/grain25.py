"""Small library of possible station choices, scored from observations in the episode."""
from functools import lru_cache
from cross import routes
from weather25 import Log,predict,joint
# navigation, filling priority, pickup timing, willingness to share plates
PROFILES=((0,0,0,0),(0,1,0,0),(0,1,1,0),(0,2,1,0),(0,2,2,0),
          (1,0,0,0),(1,1,0,0),(1,1,1,0),(1,2,1,0),(1,2,2,0),
          (0,1,0,1),(1,1,0,1),(0,2,3,0),(1,2,3,0),(0,0,2,0),(1,0,2,0))
COUNT=len(PROFILES)+3

def guess(k,q,v,h,ts,it,style):
    if style>=COUNT:return 4
    pose,fill,clock,greedy=PROFILES[style-3]
    d=k.dist
    travel=routes(k,q)if not pose else None
    def move(c):return k.first[c][q]if pose else travel[c][1]
    def arrival(c):return d[c][q] if pose else travel[c][0]/10
    x=k.goals[0]
    if v==9:return move(x)
    raw=[p for p,t in zip(k.pots,ts) if t>20]
    hot=[p for p,t in zip(k.pots,ts) if t<=20]
    if v==3 and raw:
        if len(raw)==1:return move(raw[0])
        if not fill:return move(min(raw,key=arrival))
        candidates=[(arrival(p)+(t-21)*(5 if fill==1 else 7)+(k.pot_cost[p]*1.5 if fill==2 else 0),p)for p,t in zip(k.pots,ts)if t>20]
        return move(min(candidates)[1])
    if v==5 and hot:
        if len(hot)==1:return move(hot[0])
        return move(min((arrival(p)+.16*t,p)for p,t in zip(k.pots,ts)if t<=20)[1])
    if v!=1:
        stock=dict(it)
        c=min((c for c in k.counters if c not in stock),key=arrival,default=None)
        return move(c) if c is not None else 4
    onions=k.onions
    dish=k.plates
    if it:
        soup=[c for c,a in it if a==9]
        if soup:return move(min(soup,key=arrival))
        onions+=tuple(c for c,a in it if a==3)
        dish+=tuple(c for c,a in it if a==5)
    o=min(onions,key=arrival)
    b=min(dish,key=arrival)
    if not raw:return move(b)if h!=5 or greedy else 4
    if not hot or h==5 and not greedy:return move(o)
    t=min(ts)
    if clock==0:pick=arrival(b)-arrival(o)<=6
    elif clock==1:pick=t<=min(d[b][q]+k.link[b,p]+1 for p in hot)
    elif clock==2:pick=t<=7
    else:pick=t<=2 and d[b][q]<=d[o][q]+4
    return move(b if pick else o)

class Learner(Log):
    def __init__(self):
        super().__init__()
        self.loss=[0]*COUNT
        self.model=0
        self.accuracy=0.
        self.plate=0
        self.hot=0
        self.loads=0
        self.goal=0
        self.shelf=0
        self.found=None
        self.evidence=0
        self.accepted=False
        self.plan=[]
        self.episode_count=0
        self.detour=0
        self.queued=None
        self.avoid=0
    def observe(self,k,z,i):
        old=self.prev
        self.see(k,z,i)
        if old is None:return
        j=1-i
        self.loads+=int(old[3-i]==3 and z[3-i]==1 and any(t>20 and t>u for t,u in zip(old[4],z[4])))
        self.plate+=int(old[3-i]==1 and z[3-i]==5)
        self.hot+=int(old[3-i]==5 and z[3-i]==9)
        self.goal+=int(old[3-i]==9 and z[3-i]==1 and old[5]==z[5])
        self.shelf+=int(old[5]!=z[5] and old[3-i]!=z[3-i])
        if self.t>80 and min(self.fail)<.084*self.t:return
        if self.t>90 and self.t%2==1:return
        match=[]
        for a in range(6):
            end,_=joint(k,old,i,self.last,a)
            match.append(end!=z)
        for m in range(COUNT):
            pred=predict(k,old,j,m)
            self.loss[m]+=int(match[pred])
        self.evidence+=1
        self.model=min(range(COUNT),key=self.loss.__getitem__)
        self.accuracy=1-min(self.loss)/self.evidence

"""Test local repositioning whenever the two cooks cycle inside a narrow passage."""
from turn import Guard as Solo, walk_to, journeys
from functools import lru_cache
from collections import Counter

@lru_cache(256)
def rays(k,pose,block):
    seen={pose}
    queue=[(pose,())]
    for s,route in queue:
        if len(route)>=11:continue
        for a,b in enumerate(k.moves[s][:4]):
            if b//4==block or b in seen:continue
            seen.add(b)
            queue.append((b,route+(a,)))
    return queue[1:]
class Guard(Solo):
    def __init__(self):
        super().__init__()
        self.wander=()
        self.lag=0
        self.drift=Counter();self.tries=Counter();self.local=Counter()
        self.paths=Counter();self.saved=Counter();self.impasse=None
        self.who=None
        self.stand=0
        self.patience=0
        self.confusion=0
        self.avoids=Counter()
    def watch(self,k,z,i,act):
        old=self.old
        super().watch(k,z,i,act)
        s,b,h,g=z[i],z[1-i],z[i+2],z[3-i]
        p=s//4;q=b//4
        self.lag=max(0,self.lag-1)
        if self.who is not None and self.who!=q:
            if self.wander or self.lag>=2:
                self.saved[self.impasse,old[i]]+=1
            self.who=None;self.wander=();self.lag=0
        if old is not None and old[i+2]!=h:
            self.drift.clear();self.tries.clear();self.local.clear()
            self.lag=0;self.wander=();self.who=None
            self.patience=self.confusion=self.stand=0
        self.stand=self.stand+1 if old is not None and old[i]//4==p else 0
        self.drift[p,q]+=1;self.local[p]+=1;self.paths[q,g,s]+=1
        self.tries[s]+=1
        self.patience+=1
    def probe(self,k,z,i,target,mode):
        s,b,h,g=z[i],z[1-i],z[i+2],z[3-i]
        p=s//4;q=b//4
        if self.wander:
            v=self.wander[0];self.wander=self.wander[1:]
            return v
        if self.lag:return
        delay=(3,5,7,2)[mode%4]
        repeated=max(self.stand,self.drift[p,q],self.jam)
        if (repeated<delay and self.local[p]<delay+2 and self.patience<23):return
        ready=z[4]
        if h==5 and min(ready)>0 and min(ready)<20 and self.patience<17:return
        if h==1 and min(ready)<=20 and p==52 or h==9 and p==16 or h==1 and p==10 and min(ready)>20:return
        if target is not None and target==5:return
        tag=(q,g,h)
        self.impasse=tag
        kind=mode//4%6
        stage=self.avoids[tag]
        self.avoids[tag]+=1
        size=(3,4,6,7,8,10)[min(stage,5)]
        if kind in (1,4):size=(2,3,4,6,8,10)[min(stage,5)]
        if kind in (2,5):size=(4,6,8,9,10)[min(stage,4)]
        self.confusion+=1
        def rank(pair):
            u,path=pair
            x=u//4
            seen=self.local[x]
            known=self.paths[q,g,u]
            forced=self.saved[tag,u]
            if kind in (0,1,2):
                score=.8*min(4,seen)+.7*min(6,known)+.8*min(6,self.tries[u])
                score+=.3*(k.moves[u][path[-1]]//4==x)
                score+=.12*len(path)
            else:
                score=.25*min(8,seen)+1*min(6,known)+.55*min(8,self.tries[u])
                score-=.4*len(path)
            if x==p:score+=1.
            if forced and self.tries[u]<3:score-=2.
            return score,path
        best=None
        for pair in rays(k,s,q):
            pose,path=pair
            if len(path)>size:break
            cand=rank(pair)
            if best is None or cand<best:best=cand
        if best is not None:
            commands=best[1]
            self.who=q
            self.wander=commands[1:]
            self.lag=len(commands)+(3 if mode<24 else 1)
            self.patience=0
            return commands[0]
    def act(self,k,z,i,end,c,mode):
        v=super().act(k,z,i,end,c,11)
        if z[i]//4==end//4:return v
        u=self.probe(k,z,i,v,mode)
        return v if u is None else u
    def limits(self,k,z,i,t,mode):
        return super().limits(k,z,i,t,11)
    def plan(self,k,z,i,t,mode):
        return super().plan(k,z,i,t,mode%30)


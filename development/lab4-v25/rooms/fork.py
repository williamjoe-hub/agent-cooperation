"""Predict the other chef's next tile, then choose among equally short approaches."""
from functools import lru_cache
from collections import Counter
from brigade24 import face,SERVICE
from junction import Planner as Old
from tureen24 import retreat

@lru_cache(4)
def predecessors(k):
    rev={s:[]for s in k.moves}
    for s in k.moves:
        for a,w in enumerate(k.moves[s][:4]):rev[w].append(s)
    return rev

@lru_cache(256)
def distance(k,end):
    graph=predecessors(k)
    result={end:0};queue=[end]
    for s in queue:
        for w in graph[s]:
            if w not in result:
                result[w]=result[s]+1
                queue.append(w)
    return result

def intent(k,b,h,pot,it):
    if h==9:return 17
    if h==3:
        jobs=[x for x,t in zip(k.pots,pot)if t>20]
    elif h==5:
        jobs=[x for x,t in zip(k.pots,pot)if t<=20]
    else:
        jobs=[61]if min(pot)<=20 else [9]
        jobs+=[x for x,y in it if y==9 or y==3 and 9 in jobs or y==5 and 61 in jobs]
    if jobs:return min(jobs,key=lambda c:k.dist[c][b])

def gap(p,q):
    return abs(p%9-q%9)+abs(p//9-q//9)

class Planner(Old):
    def __init__(self,mode):
        super().__init__(mode//1000)
        self.middle=mode%10;self.special=mode//10%10
        self.service25=mode//100%10
        self.turn25=0;self.ready25=0;self.same25=0
        self.roll=Counter();self.counts=Counter()
        self.recent25=0;self.flow25=0;self.conflicts25=0
        self.stride=0;self.prediction=None
    def watch(self,k,z,i,last):
        old=self.reader.old
        super().watch(k,z,i,last)
        if old is None:return
        j=1-i
        a,b=old[j],z[j];g=old[j+2];q=a//4;w=b//4
        self.stride=self.stride+1 if w!=q and a%4==b%4 else 0
        self.recent25=0 if w!=q else self.recent25+1
        candidate=face(b)if w==q and a!=b and face(b)in k.floor else w
        self.roll[q,g,candidate]+=1
        self.counts[a,g,candidate]+=1
    def predict(self,k,z,i):
        b=z[1-i];g=z[3-i];q=b//4
        goal=intent(k,b,g,z[4],z[5])
        preferred=k.moves[b][k.first[goal][b]]//4 if goal else q
        direct=k.moves[b][b%4]//4
        live=[]
        for pos in (q,q+1,q-1,q+9,q-9):
            if pos not in k.floor:continue
            prior=.45
            if pos==preferred:prior+=2.6
            if pos==direct:prior+=1.7 if self.stride else .75
            if pos==q:prior+=min(self.recent25,6)*.4
            if self.reader.clash and pos==z[i]//4 and face(b)==pos:prior+=3
            w=self.roll[q,g,pos]+self.counts[b,g,pos]*2
            live.append((pos,prior+w))
        total=sum(value for x,value in live)
        return [(x,value/total)for x,value in live]
    def crossroads(self,k,z,i,end,cell,u):
        s,b,h,g=z[i],z[1-i],z[2+i],z[3-i]
        p=s//4;q=b//4;length=gap(p,q)
        if not self.middle or u is None or u>=4 or length>3:return u
        if q==end//4 and cell in SERVICE:return u
        if self.middle in(1,2)and length>2:return u
        if self.middle in(3,4)and p%9>2:return u
        if self.middle in(5,6)and p%9<=2:return u
        d=distance(k,end);normal=d.get(k.moves[s][u],90)
        if normal>=80:return u
        rows=[]
        even=self.middle%2==0
        risk=(0.,1.,2.0,1.,2.,1.,2.,2.2,3.2,4.3)[self.middle]
        for a in range(5):
            pose=k.moves[s][a];w=pose//4
            if a!=u and d.get(pose,99)>normal+int(even or self.middle>=7):continue
            if a!=u and w==p and pose!=end and a!=4:continue
            rows.append((a,w,d.get(pose,99)))
        if len(rows)<=1:return u
        live=self.predict(k,z,i)
        def rank(candidate):
            a,w,steps=candidate
            cost=steps
            if a!=u:cost+=.08
            if a==4:cost+=.11
            if w==q:cost+=.08
            for x,weight in live:
                collision=w==x or w==q and x==p
                if collision:
                    cost+=weight*risk*(1.45 if w==q else 1.1)
                elif w!=end//4:
                    if gap(w,x)==1 and x!=q:
                        if w-x==x-q:cost+=weight*risk*.44
                        else:cost+=weight*risk*.07
                    elif gap(w,x)==2 and w==q:cost+=weight*risk*.09
            if self.visits[s,b,a]>=2:cost+=.55
            return cost,a
        return min(map(rank,rows))[1]
    def passway(self,k,z,i,end,cell):
        s,b,h,g=z[i],z[1-i],z[2+i],z[3-i];p=s//4;q=b//4;jam=self.reader.clash
        if not self.special or self.reader.hand>21:return
        mode=self.special
        if mode in(1,2,3,4,7,8,9)and p in(47,48,49,50):
            if jam<(1 if mode in(1,2,8)else 0 if mode in(3,7,9)else 2):return
            if q==p+1 and face(b)==p and end//4%9>=p%9:
                if p in(47,49):return 0
                if p==48:return 3
                if p==50 and mode>=7:return 2
            if q==p-1 and face(b)==p and end//4%9<=p%9:
                if p in(47,49):return 0
                if p==48:return 2
                if p==50 and mode>=7:return 2
        if mode in(5,6,7,8,9)and p in(31,40,49)and q==p-9 and face(b)==p:
            if jam or mode in(6,8,9):
                return 1 if p!=49 else 3 if h==1 else 2
    def route(self,k,z,i,end,cell):
        u=self.passway(k,z,i,end,cell)
        if u is not None:return u
        u=super().route(k,z,i,end,cell)
        if self.middle:return self.crossroads(k,z,i,end,cell,u)
        return u


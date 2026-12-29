"""Guard against abandoning an affordable delivery for an overlapping job."""
from work13 import area,enact
from dynamics import encode,step
from cross import predict
from finish24 import trips
import crossing24

MODE=0
class Log:
    def __init__(self):
        self.n=self.hold=self.their=self.freeze=self.hot=self.last=self.stall=0
        self.errors=[0,0,0]
        self.delivered=self.bytheirs=self.lastpeer=self.carry=0
        self.a=4
        self.baseline=4
        self.prev=None
        self.cool=0
        self.goal=None
        self.deadline=0
    def see(self,k,z,i):
        old=self.prev
        self.prev=z
        if old is None:return
        self.n+=1
        j=1-i
        self.cool=max(0,self.cool-1)
        self.deadline=max(0,self.deadline-1)
        self.hold=self.hold+1 if old[2+i]==z[2+i]else 0
        self.their=self.their+1 if old[2+j]==z[2+j]else 0
        self.freeze=self.freeze+1 if old[j]//4==z[j]//4 else 0
        self.stall=self.stall+1 if old[i]//4==z[i]//4 else 0
        self.hot=self.hot+1 if min(z[4])==0 else 0
        self.last+=1;self.lastpeer+=1
        for p in (i,j):
            if old[p+2]==9 and z[p+2]==1 and not any(v==9 for c,v in z[5]):
                self.delivered+=1
                self.last=0
                if p==j:self.bytheirs+=1;self.lastpeer=0
            if old[p+2]==5 and z[p+2]==9:
                self.goal=None
                self.cool=4
        if self.n<45:
            for m in range(3):
                b=predict(k,old,j,m)
                nxt,_=step(k,old,*((b,self.a)if i else(self.a,b)))
                self.errors[m]+=int((nxt[j],nxt[j+2])!=(z[j],z[j+2]))
    def matching(self):return min(self.errors)<.135*min(self.n,44)

def upcoming(k,z,i,h,l):
    s,q,w,v,t,it=z[i],z[1-i],z[2+i],z[3-i],z[4],z[5]
    prev=l.baseline
    if l.n<12 or h<4 or l.cool:return
    if l.matching() and l.hot<23:return
    if min(t)>20 and w!=9:return
    if w!=9 and v==5 and max(t)>20 and l.their<=18 and l.freeze<=8:return
    if w==9 and l.hold<6:return
    if v==9 and w!=9 and l.lastpeer<45:return
    mode=MODE%10
    if mode==0 and l.hot<9 and w!=9:return
    if mode==1 and (l.hot<15 or l.their<8) and w!=9:return
    if mode==2:
        if w!=1 or prev!=5 or min(t)>10 or v==5:return
        obj=s//4+(-k.w,k.w,1,-1)[s%4]
        if obj not in k.onions and dict(it).get(obj)!=3:return
    if mode==3 and w!=9:return
    if mode==4 and (l.freeze<14 or l.their<21 or l.hot<6):return
    if mode==5 and (l.hot<12 or l.last<34):return
    if mode==6 and (l.hot<7 or l.hold<7 or l.lastpeer<70):return
    if mode==7 and (l.hot<6 or l.last<28 or w not in (1,5)):return
    if mode==8 and (l.hot<7 or l.last<28 or w not in (1,5)or l.stall<3):return
    block=q//4 if l.freeze>=3 or l.stall>=2 or k.ring else -1
    now=trips(k,z,i,block)
    if not now:return
    c=min(now,key=lambda c:len(now[c]))
    route=now[c]
    cost=len(route)
    if cost>min(29,h) or route[0]==prev:return
    if k.moves[s][route[0]]//4==q//4:return
    if w!=9 and v in (1,5) and l.freeze<6 and l.their<=17 and max(t)>20:
        other=trips(k,z,1-i).get(c)
        if other and len(other)+3<cost and l.bytheirs>0:return
    nextstate,served=step(k,z,*((4,prev)if i else(prev,4)))
    if served or nextstate[i+2]==9 and w==5:return
    later=trips(k,nextstate,i,block).get(c)
    if later:
        loss=1+len(later)-cost
        threshold=(2,2,4,1,1,2,2,1,1,2)[mode]
        if loss<threshold and len(later)<h:return
    return c,route

def response(k,z,i,h,l):
    if area(k)<0:return
    l.see(k,z,i)
    if l.goal is not None and l.deadline>0:
        block=z[1-i]//4 if l.freeze>=2 or l.stall>=2 or k.ring else -1
        path=trips(k,z,i,block).get(l.goal)
        if path and len(path)<=h and k.moves[z[i]][path[0]]//4!=z[1-i]//4:
            if l.stall<4:return path[0]
        l.cool=6
        l.goal=None
        return
    result=upcoming(k,z,i,h,l)
    if result:
        c,path=result
        l.goal=c
        l.deadline=min(len(path)+2,20 if MODE<10 else 5)
        return path[0]

def choose(e,obs,old):
    prior=crossing24.choose(e,obs,old)
    if area(e.k)<0:return prior
    if not hasattr(e,'assign24'):e.assign24=Log()
    l=e.assign24
    l.baseline=prior
    a=response(e.k,encode(e.k,obs),e.role,obs['remaining'],l)
    l.a=prior if a is None else enact(e,a)
    if hasattr(e,'crossing24'):e.crossing24.a=l.a
    return l.a


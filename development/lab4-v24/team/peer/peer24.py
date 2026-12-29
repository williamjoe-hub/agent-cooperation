"""Recover stalled asynchronous service using a timed event planner."""
from dynamics import encode,step
from work13 import area,enact
from cross import predict
import errand24
MODE=0

class Log:
    def __init__(self):
        self.last=None
        self.n=self.same=self.flat=self.dry=self.mine=self.their=self.freeze=self.waste=0
        self.taken=self.cooked=self.done=self.orders=0
        self.err=[0,0,0]; self.life=self.hits=self.clash=self.reps=self.stuck=0
        self.seen={}
        self.route=[]
        self.bypass=[]
        self.handback=False
        self.a=4
    def see(self,k,z,i):
        o=self.last
        self.last=z
        if o is None:return
        self.n+=1
        self.life=max(0,self.life-1)
        j=1-i
        h,v=z[2+i],z[2+j]
        self.mine=self.mine+1 if h==o[2+i] else 0
        self.their=self.their+1 if v==o[2+j] else 0
        self.same=self.same+1 if o[2:]==z[2:] else 0
        self.flat=self.flat+1 if o[4]==z[4] else 0
        self.freeze=self.freeze+1 if z[j]//4==o[j]//4 else 0
        self.stuck=self.stuck+1 if z[i]//4==o[i]//4 and h==o[2+i] else 0
        self.clash=self.clash+1 if k.moves[o[i]][self.a]//4!=z[i]//4 else 0
        self.waste=self.waste+1 if min(z[4])==0 else 0
        if o[2:4]!=z[2:4] or o[4]!=z[4]:self.seen.clear()
        pair=z[i]//4,z[j]//4
        self.reps=self.seen[pair]=1+self.seen.get(pair,0)
        served=o[2+j]==9 and v==1 and not any(x==9 for c,x in z[5])
        fill=o[2+j]==3 and v==1 and any(b>20 and b>a for b,a in zip(o[4],z[4]))
        self.taken+=fill
        self.cooked+=int(o[2+j]==5 and v==9)
        self.done+=served
        self.dry=0 if served or fill or o[2+j]==5 and v==9 else self.dry+1
        if served or o[2+i]==9 and h==1:
            self.orders+=1
            self.handback=True
        if self.n<=45 or self.n%2==0:
            for m in range(3):
                b=predict(k,o,j,m)
                nxt=step(k,o,*((b,self.a)if i else(self.a,b)))[0]
                self.err[m]+=int(nxt[j]!=z[j] or nxt[j+2]!=v)

    def error(self):
        return min(self.err)/max(1,min(self.n,45)+max(0,self.n-44)//2)

def anticipate(k,z,i,l):
    j=1-i
    h,v,t=z[i+2],z[j+2],z[4]
    if v not in (3,5) or l.their>19 or l.freeze>6:return
    q=z[j]
    choices=[]
    for p,c in enumerate(k.pots):
        d=k.dist[c][q]
        if v==3 and t[p]>20:
            choices.append((d+2*(t[p]-21),p,d))
        if v==5 and t[p]<=20:
            choices.append((d+.5*t[p],p,max(d,t[p]+1)))
    if choices:
        _,p,eta=min(choices)
        if eta<10 and (l.their<10 or eta<4):return v,p,eta

def yield_lane(k,z,i,l):
    x,y=z[i]//4,z[1-i]//4
    moves=k.moves
    if l.bypass:
        cell,a=l.bypass.pop()
        if x==cell and moves[z[i]][a]//4!=y:
            return a
        l.bypass.clear()
    if l.reps<4 or l.flat<8 or l.mine<5:return
    if l.reps%3==2:return
    # Seek a free junction, then give the other cook time to cross it.
    queue=[(z[i],[])]
    seen={x,y}
    opts=[]
    for q,path in queue:
        c=q//4
        degree=sum(p//4!=c for p in moves[q][:4])
        if path:
            opts.append((len(path)*.8-2.5*degree+2*l.seen.get((c,y),0),path,c))
        if len(path)>4:continue
        for a,p in enumerate(moves[q][:4]):
            if p//4 in seen:continue
            seen.add(p//4)
            queue.append((p,path+[(c,a)]))
    if not opts:return
    _,path,c=min(opts)
    turns=1 if k.ring else 2
    l.bypass=list(reversed(path+[(c,4)]*turns))
    return l.bypass.pop()[1]

def deliver(k,z,i,h,l):
    s,q,w,v,ts,it=z[i],z[1-i],z[2+i],z[3-i],z[4],z[5]
    if k.moves[s][k.first[k.goals[0]][s]]//4!=q//4 and w==9 and l.reps<3:
        return k.first[k.goals[0]][s]
    soft=anticipate(k,z,i,l) if MODE not in (1,3) else None
    b=q//4
    blocked=l.freeze>=4 or l.stuck>=2 or l.reps>=3 or l.clash>=1
    path=errand24.choose(k,b if blocked else -1,s,w,ts,it,h,soft)
    if path is None and blocked:path=errand24.choose(k,-1,s,w,ts,it,h,soft)
    if path is None and soft:path=errand24.choose(k,-1,s,w,ts,it,h)
    if not path:return None
    a=path[0]
    if a==5:return a
    y=yield_lane(k,z,i,l)
    if y is not None:return y
    if not blocked and k.moves[s][a]//4==b:
        other=errand24.choose(k,b,s,w,ts,it,h,soft)
        if other and len(other)<=len(path)+3:return other[0]
    return a

def choose(e,obs,old):
    k,i=e.k,e.role
    region=area(k)
    if region<0:return old(e,obs)
    if not hasattr(e,'peer24'):e.peer24=Log()
    l=e.peer24
    z=encode(k,obs)
    l.see(k,z,i)
    err=l.error()
    r=obs['remaining']
    if l.handback:
        l.handback=False
        if l.dry<25 and l.their<21:l.life=0
    trainable=(l.n>=10 and err>=.13) or l.flat>=35
    h,v=z[2+i],z[3-i]
    if MODE in (2,3):
        now=l.flat>=14 and l.mine>=8 or l.waste>=18 and l.their>=12
    elif MODE in (4,5):
        now=l.flat>=9 or l.dry>=20 or l.waste>=9 and v!=5
    elif MODE==6:
        now=True
    else:
        now=(l.flat>=13 and (l.mine>=9 or l.their>=12 or l.reps>=2) or
            l.dry>=31 or l.waste>=17 and (v!=5 or l.their>=19))
    if trainable and now and l.life<=0:
        l.life=89 if MODE!=5 else 400
        l.route.clear()
    if l.life>0 and r>=3:
        a=deliver(k,z,i,r,l)
        if a is not None:
            l.hits+=1
            l.a=a
            return enact(e,a)
    l.a=old(e,obs)
    return l.a


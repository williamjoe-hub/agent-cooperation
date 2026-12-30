"""Re-plan a service interruption using both stoves and pre-positioned ingredients.
The path and serving-time caches are functions of the current layout and state only.
Traffic, reservations, completed jobs and the trigger are reset every round.
"""
from brigade24 import BITS,WALL,SERVICE,Run,events,finish,face
from tureen24 import extra_jobs,clear_hand,Guard
from robust import journeys
from dynamics import encode
from rescue27 import send

OPTIONS=(0,0)
class Backup:
    def __init__(self,mode,policy):
        self.mode=mode;self.policy=policy
        self.traffic=Guard();self.reader=self.traffic.reader
        self.last=4
        self.prev=None
        self.visits=[0]*64;self.moved=0;self.travel=0;self.flips=0
        self.loads=self.scoops=self.sold=0
        self.touches=0;self.task=0;self.idle=0;self.drops=0;self.lastdish=0;self.lost=0
        self.inactive=0;self.lag=0;self.held=0
        self.on=-1
        self.goal=None;self.duration=0
        self.lastorigin=-1
    def note(self,k,z,i,t):
        old=self.reader.old
        self.traffic.watch(k,z,i,self.last)
        j=i^1;q=z[j]//4
        self.visits[q]+=1
        if old is None:return
        y=old[j]//4
        if q!=y:
            self.moved+=1;self.flips+=q==self.prev;self.prev=y
            self.travel+=z[j+2]==3
        h=old[2+j];g=z[2+j]
        self.inactive+=1;self.idle+=1
        self.held=self.held+1 if h==g else 0
        if h!=g:
            c=face(old[j]);self.touches+=1
            if c in k.pots or c in k.goals:
                self.task=t;self.inactive=0
                if c in k.pots:
                    if g==9:self.scoops+=1;self.lastdish=t
                    elif h==3:self.loads+=1
                elif h==9:self.sold+=1
            elif c in k.counters:
                self.drops+=h!=1;self.lost+=c in BITS and g==3
        if old[i+2]!=z[i+2]:
            self.lastorigin=face(old[i]);self.idle=0
        self.lag=self.lag+1 if 0 in z[4] else 0
    def want(self,k,z,i,t,mode):
        if t<31 or t>=350 or z[3-i]==9:return False
        if self.inactive<31:return False
        fed=self.loads+self.scoops
        uncertain=self.moved<.56*t or self.flips>.14*t or self.drops>1 or self.idle>=23
        if z[3-i]==5 and self.held<29 and min(z[4])<20:return False
        if mode==0:return self.inactive>=50 and fed==0 or self.inactive>=89
        if mode==1:return self.inactive>=75 or self.inactive>40 and fed==0 and uncertain
        if mode==2:return self.inactive>=93 or self.inactive>59 and fed==0 and self.touches<7
        if mode==3:return self.inactive>=59 and self.lastdish==0 and fed<=1
        if mode==4:return self.inactive>=66 or self.lag>=15 or self.inactive>=31 and fed==0 and uncertain
        if mode==5:return self.inactive>=46 and fed==0 or self.inactive>=75
        if mode==6:return self.inactive>=48 and self.lag>=12 or self.inactive>=86 and self.scoops==0
        return False
    def select(self,k,z,i,t):
        s,q,h,g,pots,items=z[i],z[i^1]//4,z[i+2],z[3-i],z[4],z[5]
        p=s//4
        r=self.reader;policy=self.policy
        blocked=(r.still>=2 or r.clash>0)and q not in(10,16,52)
        stock=sum(BITS.get(c,0) for c,v in items if v==3)
        occupied=dict(items)
        best=999;result=None
        available=400-t
        extra=policy%10
        reserve=min(6,max(1,available//60+1))
        # Preserve the original horizon on every replan for one interaction.
        for b in ((q,-1) if blocked else(-1,)):
            jobs=list(events(k,s,h,*pots,stock,b))
            jobs.extend(extra_jobs(k,s,h,*pots,stock,items))
            feasible=[]
            for dt,child,c,path in jobs:
                if h==3 and c in occupied:continue
                if h==3 and c in BITS and self.lastorigin==c:continue
                if b>=0 and c not in (6,17,32)and dt>=16:continue
                penalty=0.
                if child[0]//4==q:
                    risk=min(18,2+r.still+2*r.clash)
                    penalty+=risk if c not in SERVICE else risk*.59
                if k.moves[s][path[0]]//4==q and r.clash:penalty+=4
                if extra in (1,3,5,7):
                    if h==3 and c==6 and pots[0]==23:penalty+=.8
                    if h==3 and c==32:penalty-=1.45
                    if h==3 and c in BITS and stock.bit_count()>=3:penalty+=3
                    if h==1 and c==9 and self.lag and self.scoops==0:penalty+=1.
                if extra in (2,3,6,7):
                    if h==3 and c in BITS:
                        if self.lost and self.loads<self.lost:penalty+=1.75
                        if q==c+1 and self.drops:penalty+=3
                        if c==12 and self.visits[13]*7>t:penalty+=1.5
                    if h==1 and c==9 and q==10 and stock:penalty+=1.6
                    if h==3 and c==6 and self.visits[15]*9>t:penalty+=2
                    if h==1 and c==61 and g==5 and self.scoops:penalty+=4.
                feasible.append((dt,child,c,path,penalty))
            if not feasible:continue
            near=reserve
            while True:
                best=999
                for dt,child,c,path,penalty in feasible:
                    eta=dt+finish(k,*child,near-(c==17))
                    score=eta+penalty
                    if extra in(4,5,6,7)and near>=2:
                        interim=dt+finish(k,*child,near-1-(c==17))
                        score+=.19*(interim-eta+65)
                    key=(score,len(path),c,child[0])
                    if best==999 or key<best:
                        best=key;limit=eta
                        result=(c,child[0])
                if near<=1 or limit<=available-(1.7*near if policy//10%2 else 0):break
                near-=1
            if best[0]<600:return result
        return None
    def move(self,k,z,i,t):
        r=self.reader
        s,q,h,g,pots,items=z[i],z[i^1]//4,z[i+2],z[3-i],z[4],z[5]
        key=(h,pots[0] if pots[0]>20 else 0,pots[1] if pots[1]>20 else 0,items)
        if self.goal is None or self.key!=key or self.duration>=20 or r.clash>=3 or self.lag==8:
            self.goal=self.select(k,z,i,t);self.key=key;self.duration=0
        self.duration+=1
        if self.goal is None:
            if h in(3,5):return clear_hand(k,z,i)
            return None
        c,end=self.goal
        if self.policy//100%10==0:
            return self.traffic.execute(k,z,i,end,c)
        if r.clash and abs(s//4-q) in (2,8,10,18):
            if r.clash%3==1:return 4
            block=face(z[i^1])
            if block in k.floor:
                for pose,path in journeys(k,s,block).get(c,()):
                    if pose==end:return path[0]
        if c in SERVICE and q==SERVICE[c][0]:
            a=r.service(k,z,i,c)
            if a is not None:return a
        if s==end:
            if h==5 and c in k.pots and pots[c==32]>0:return 4
            return 5
        for b in ((q,-1) if r.clash or r.still>=1 else(-1,)):
            for pose,path in journeys(k,s,b).get(c,()):
                if pose==end:
                    u=path[0]
                    if k.moves[s][u]//4==q and r.clash>=2 and face(z[1-i])==s//4 and q not in(10,16,52):
                        opts=[(k.dist[c].get(y,99),a)for a,y in enumerate(k.moves[s][:4])if y//4 not in(q,s//4)]
                        if opts and r.clash%4>=2:return min(opts)[1]
                    return u
        return None
    def intervene(self,k,z,i,t,coop=False,strong=False,active=False):
        self.note(k,z,i,t)
        if active:return
        if self.on<0:
            if strong or not self.want(k,z,i,t,self.mode):return
            if coop and self.mode<5 and self.inactive<84:return
            self.on=t
        u=self.move(k,z,i,t)
        if u is not None:self.last=u
        return u
def act(e,o,old):
    if e.surface24!=9:return old(e,o)
    if not hasattr(e,'gallery29'):e.gallery29=Backup(*OPTIONS)
    unit=e.gallery29
    a=int(old(e,o))
    f=getattr(e,'forecast26',None)
    coop=getattr(f,'promoted',False)
    strong=getattr(getattr(e,'room26',None),'kind',None)=='deli'
    u=unit.intervene(e.k,encode(e.k,o),e.role,o['step'],coop,strong,e.active)
    if u is None or u==a:unit.last=a;return a
    if hasattr(f,'probe'):f.probe.pick=-1
    return send(e,int(u))
def install(submission,args):
    global OPTIONS
    OPTIONS=tuple(map(int,args))
    old=submission.Episode.act
    submission.Episode.act=lambda e,o:act(e,o,old)


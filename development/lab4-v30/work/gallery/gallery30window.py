"""Commit to a closing itinerary only if continuing the current assignment would
miss a delivery. Local solver shares no learned state between episodes."""
from functools import lru_cache
from dynamics import encode,step
from brigade24 import BITS,events,finish
from tureen24 import extra_jobs,clear_hand,Guard
from rescue27 import send

OPTIONS=(1,0)

@lru_cache(10000)
def best(k,s,h,pots,items,n,block):
    occupied=dict(items)
    stock=sum(BITS.get(c,0) for c,v in items if v==3)
    ways=list(events(k,s,h,*pots,stock,block))
    if block<0:ways.extend(extra_jobs(k,s,h,*pots,stock,items))
    choice=(999,999,999,999,999)
    for dt,child,cell,path in ways:
        if h==3 and cell in occupied:continue
        dt1=dt+finish(k,*child,n-(cell==17))
        choice=min(choice,(dt1,len(path),cell,child[0],path[0]))
    return choice

def predict(k,z,i,n,block=-1):
    return best(k,z[i],z[i+2],z[4],z[5],n,block)
class Backup:
    def __init__(self,mode,policy):
        self.mode=mode
        self.policy=policy
        self.last=4
        self.traffic=Guard()
        self.on=-1
        self.useful=0
        self.served=0
        self.lastjob=-9
        self.since=0
        self.still=0
        self.retired=False
        self.goal=None
        self.promised=0
    def note(self,k,z,i,t):
        x=self.traffic.reader.old
        j=i^1
        self.traffic.watch(k,z,i,self.last)
        if not x:return
        if x[j+2]!=z[j+2]:
            c=x[j]//4+(-9,9,1,-1)[x[j]%4]
            if c in k.pots or c in k.goals:
                self.lastjob=t;self.useful+=1
                self.served+=int(c in k.goals)
            self.since=0
        else:self.since+=1
        if self.on>=0 and x[i+2]!=z[i+2] and x[i+2]==9:
            self.promised-=1
    def goalcount(self,k,z,i,t,a):
        left=400-t
        mode=self.mode%10
        all_orders=min(5,max(1,left//56+2))
        h,g=z[i+2],z[3-i];q=z[i^1]//4
        if left>(81,130,160,210,240,173,183,121,240,320)[mode]:return 0
        if g==9 or g==5 and min(z[4])<=20 and self.since<23:return 0
        late=t-self.lastjob
        quiet=late>=38 and (late>=68 or self.since>=24 or self.useful<=1)
        if self.mode//10==1 and not quiet:return 0
        if self.mode//10==2 and late<65:return 0
        if self.mode//10==3 and self.served:return 0
        if self.mode//10==4 and self.useful:return 0
        if g==3 and not quiet and late<=36:return 0
        if any(v!=3 and c in BITS for c,v in z[5]):return 0
        if h==5 and min(z[4])>20 or h==3 and max(z[4])<=20:return 0
        if left>=67 and not quiet:return 0
        if left>=46 and not quiet:all_orders=1
        if left<22 and min(z[4])>20 and h!=9:return 0
        for n in range(all_orders,0,-1):
            eta,_,cell,facing,u=predict(k,z,i,n)
            if eta>left:continue
            if a==u or a==4 and u==5 and h==5 and cell in k.pots and z[4][cell==32]>0:return 0
            if n>1 and not quiet:return 0
            y,r=step(k,z,*((4,a)if i else(a,4)))
            if r:return 0
            dt=1+predict(k,y,i,n)[0]
            if dt<=eta:return 0
            tol=self.policy%10
            slack=left-eta
            if tol==0 and dt<=left:return 0
            if tol==1 and dt+2<=left:return 0
            if tol==2 and dt+2*n<=left:return 0
            if tol==3 and dt+max(2,int(.10*left))<=left:return 0
            if tol==4 and dt+max(3,int(.18*left))<=left:return 0
            if tol==5 and dt+max(3,int(.33*left))<=left:return 0
            if tol==6 and dt<eta+4 and dt<=left:return 0
            if tol==7 and dt<eta+4 and dt+3*n<=left:return 0
            if tol==8 and dt<eta+8 and dt<=left:return 0
            if tol==9 and dt<eta+4 and dt+max(3,int(.18*left))<=left:return 0
            if self.policy>=10 and not quiet and left>=39:return 0
            if k.moves[z[i]][u]//4==q and self.traffic.reader.still>=3:
                if predict(k,z,i,n,q)[0]>left:return 0
            return n
        return 0
    def action(self,k,z,i,t):
        left=400-t;n=self.promised
        q=z[i^1]//4
        r=self.traffic.reader
        while n>0:
            plan=predict(k,z,i,n)
            if plan[0]<=left:break
            n-=1
        self.promised=n
        if not n:return
        if r.still>=3 or r.clash:
            alternate=predict(k,z,i,n,q)
            if alternate[0]<=min(left,plan[0]+min(10,r.still+3*r.clash)):plan=alternate
        _,_,c,end,u=plan
        self.goal=(c,end)
        return self.traffic.execute(k,z,i,end,c)
    def intervene(self,k,z,i,t,coop=False,strong=False,active=False,proposal=None):
        self.note(k,z,i,t)
        if self.retired or active:return
        if self.on<0:
            if strong and t<364:return
            if coop and t<340 and t-self.lastjob<90:return
            self.promised=self.goalcount(k,z,i,t,proposal)
            if not self.promised:return
            self.on=t
        u=self.action(k,z,i,t)
        if u is None:self.retired=True;return
        self.last=u
        return u
def act(e,o,old):
    if e.surface24!=9:return old(e,o)
    if not hasattr(e,'gallery30'):e.gallery30=Backup(*OPTIONS)
    unit=e.gallery30
    a=int(old(e,o))
    f=getattr(e,'forecast26',None)
    coop=getattr(f,'promoted',False)
    strong=getattr(getattr(e,'room26',None),'kind',None)=='deli'
    u=unit.intervene(e.k,encode(e.k,o),e.role,o['step'],coop,strong,e.active,a)
    if u is None or u==a:unit.last=a;return a
    if hasattr(f,'probe'):f.probe.pick=-1
    return send(e,int(u))
def install(submission,args):
    global OPTIONS
    OPTIONS=tuple(map(int,args))
    old=submission.Episode.act
    submission.Episode.act=lambda e,o:act(e,o,old)


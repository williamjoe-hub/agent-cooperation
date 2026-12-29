"""Use distinct sides of a shared stove when the teammate is already working the other side."""
from dynamics import encode,step
from cross import predict
from robust import journeys
from work13 import enact
from division25 import sides
import rapid25,carriage25,aisle25
MODE=0

class History:
    def __init__(self):
        self.z=None
        self.a=4
        self.n=self.ours=self.theirs=self.frozen=self.errors=self.hits=self.dry=0
        self.streak=0
        self.active=0
        self.task=None
        self.role=0
        self.samples=[0,0,0]
        self.plate=self.veg=self.done=0
        self.last=self.contact=0
        self.cooldown=0
    def see(self,k,z,i,role):
        old=self.z
        self.z=z
        self.streak=self.streak+1 if role==self.role else 1
        self.role=role
        if old is None:return
        self.n+=1
        self.cooldown=max(0,self.cooldown-1)
        self.active=max(0,self.active-1)
        j=1-i
        self.ours=self.ours+1 if z[i+2]==old[i+2] else 0
        self.theirs=self.theirs+1 if z[2+j]==old[2+j] else 0
        self.frozen=self.frozen+1 if z[j]//4==old[j]//4 else 0
        self.dry=self.dry+1 if z[4]==old[4] else 0
        if not self.ours:self.task=None
        if not self.theirs:
            self.last=self.n
            self.plate+=int(z[2+j]==5)
            self.veg+=int(z[2+j]==3)
            self.done+=int(z[2+j]==9)
        if k.moves[old[i]][self.a]//4!=z[i]//4:
            self.errors+=1
            self.hits+=1
            self.contact=min(self.contact+3,20)
        else:
            self.errors=0
            self.contact=max(0,self.contact-1)
        if self.n<=125:
            for m in range(3):
                b=predict(k,old,j,m)
                target,_=step(k,old,*((b,self.a)if i else(self.a,b)))
                self.samples[m]+=int(target!=z)

def attempt(k,z,i,r,left):
    spec=sides(k)
    if not spec:return
    fee,p,cut,load,serve,a,b=spec[0]
    s,q,h,v,ts,it=z[i],z[1-i],z[2+i],z[3-i],z[4],z[5]
    x,y=s//4,q//4
    role=1 if x in a and y in b else 2 if x in b and y in a else 0
    r.see(k,z,i,role)
    if not role or left<5 or r.n<16 or min(r.samples)<max(3,.115*min(r.n,125)):return
    if r.frozen>=13 or r.dry>=30 or r.errors>=2:
        r.cooldown=8
        return
    if r.cooldown:return
    if MODE in (1,2,3,4) and r.streak<3:return
    if MODE==2 and min(len(a),len(b))>6 and r.hits<3:return
    if MODE==3 and not (r.contact or r.hits>=4):return
    if MODE==4 and r.plate+r.veg<2:return
    if MODE==5 and load>8:return
    j=k.pots.index(p)
    t=ts[j]
    other=ts[1-j]
    paths=journeys(k,s,cut)
    if role==1:
        # Our local side can load the shared pot. Keep the plate side free.
        if MODE==1 and not (v==5 or r.done):return
        if MODE==4 and r.plate*2<r.veg:return
        if MODE==5:return
        if t<=20 or left<28:return
        if other<=20 and v not in (5,9) and h==1 and other<6:return
        if h==3:
            sites=(p,)
        elif h==1 and (v==5 or other<=20 or t<23 or r.done):
            sites=k.onions+tuple(c for c,m in it if m==3)
        else:return
    else:
        if MODE==1 and not (v==3 and r.veg):return
        if MODE==4 and r.veg<r.plate*2:return
        if MODE==6:return
        if h==9:
            if r.streak<3:return
            sites=k.goals
        elif h==5 and t<=20:
            if other<t and k.pots[1-j]in paths:return
            sites=(p,)
        elif h==1 and (t<=20 or t==21 and v==3):
            if v==5 and other>20:return
            if v!=3 and not r.veg:return
            b0=k.plates[0]
            ready=k.dist[b0][s]+k.link[b0,p]
            if 20>=t>ready+4:return
            sites=k.plates+tuple(c for c,m in it if m==5)
        else:return
    opts=[]
    for c in sites:
        for f,leg in paths.get(c,()):
            dt=len(leg)
            a=leg[0]
            if c==p and h==5 and dt==1 and t>0:a=4
            opts.append((dt,leg,c,a))
    if opts:return min(opts)[-1]

def choose(e,obs,old):
    rapid25.enable(e);carriage25.enable(e)
    if not hasattr(e,'quarters25'):e.quarters25=History()
    r=e.quarters25
    a=attempt(e.k,encode(e.k,obs),e.role,r,obs['remaining'])
    if a is None:r.a=aisle25.choose(e,obs,old)
    else:
        e.used24=getattr(e,'used24',0)+1
        r.a=enact(e,a)
    return r.a


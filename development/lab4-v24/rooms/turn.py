"""Bounded shelf planning with dynamic route reservation."""
from watchman import Guard as Prev,extras,unload,events,face,SERVICE,BITS,WALL,journeys,walk_to
from functools import lru_cache
from brigade24 import Run

@lru_cache(100000)
def delay(k,s,h,p,q,w,n,cap,avoid):
    if n<=0:return 0
    if avoid in (16,52) or avoid==10 and n>=2:return 999
    best=999
    for dt,y,c,path in events(k,s,h,p,q,w,avoid):
        if h==3 and c in WALL and w.bit_count()>=cap:continue
        when=dt+delay(k,*y,n-int(c==17),cap,avoid)
        best=min(best,when)
    return best

class Guard(Prev):
    def __init__(self):
        super().__init__()
        self.ago=0
        self.bad={}
        self.hindered=0
        self.pause=0
        self.debt=0
        self.junction=0
        self.hard=0
        self.trip=0
    def watch(self,k,z,i,act):
        old=self.old
        super().watch(k,z,i,act)
        if old is None:return
        p=z[i]//4;q=z[1-i]//4
        self.debt=self.debt+1 if old[2+i]==z[i+2]else 0
        if q in(13,22,31,40,49):self.junction=min(32,self.junction+2)
        else:self.junction=max(0,self.junction-1)
        if self.jam or self.idle>18:self.bad[q]=self.bad.get(q,0)+1
        if self.jam>=2:self.hindered=8
        self.hindered=max(0,self.hindered-1)
        self.ago=self.ago+1 if old[2:]==z[2:]else 0
    def limits(self,k,z,i,t,mode):
        b=z[1-i];q=b//4;g=z[3-i];p=z[i]//4
        cap=mode%10
        if cap==5:cap=2 if q%9>=5 else 1
        if cap==6:cap=2 if q%9>=5 else 0
        if cap==7:cap=1 if self.stay<8 else 3
        if cap==8:cap=1 if q%9<5 and self.stay<10 else 3
        if cap==9:cap=3 if q%9>=5 else 0 if g==3 else 1
        avoid=q if self.eligible(k,z,i)else -1
        if avoid in(16,52):avoid=-1
        if mode>=10 and self.junction>=6 and q in (13,22,31,40)and p not in (13,22,31,40):
            if self.stay<6:avoid=31 if g==3 else q
        return cap,avoid
    def escape(self,k,z,i,mode):
        s,b,h,g,ps,it=z[i],z[1-i],z[2+i],z[3-i],z[4],dict(z[5])
        p=s//4;q=b//4
        # Let the other cook out of the blind stove aisle.
        if self.hindered and q in (13,22,31,40,49) and p in (31,40,49)and q<p and face(b)==q+9:
            if p<49:return 1
            if p==49:return 3 if h==1 and min(ps)>20 else 2
        if self.jam>=3 and self.stay>=3 and h==3 and q in (47,48,49)and p%9<4:
            if len(it)>1:
                c=next((c for c in WALL if c in it and it[c]==3),None)
                if c:
                    for end,path in journeys(k,s,-1).get(c,()):
                        if end//4==c-1:return path[0]
        if self.jam>=2 and abs(p-q)in (1,9) and face(b)==p and q not in (10,16,52):
            if (p,q)in ((49,48),(48,47)):return 2
            if (p,q)in ((48,49),(47,48)):return 3
            if p==49 and q==40:return 3
        return
    def act(self,k,z,i,end,c,mode):
        s=z[i];q=z[1-i]//4;h=z[2+i]
        if s//4==end//4:
            if s!=end:return end%4
            if h==5 and c in k.pots and z[4][int(c==32)]:return 4
            return 5
        if c in SERVICE and q==end//4:
            if mode<20:return self.waiter.service(k,z,i,c)
            return self.service(k,z,i,c)
        if mode>=10:
            u=self.escape(k,z,i,mode)
            if u is not None:return u
        for block in (q,-1) if self.jam or self.stay>=1 else (-1,):
            for v,path in journeys(k,s,block).get(c,()):
                if end==v:
                    if self.jam==1 and abs(q-s//4)in (2,8,10,18):return 4
                    return path[0]
    def plan(self,k,z,i,t,mode):
        s,b,h,g,ps,it=z[i],z[1-i],z[i+2],z[3-i],z[4],z[5]
        q=b//4;p=s//4
        if h==5 and min(ps)>20 or h==3 and max(ps)<=20:
            self.plans=None;return unload(k,z,i)
        w=sum(BITS.get(c,0)for c,v in it if v==3)
        cap,block=self.limits(k,z,i,t,mode)
        signature=(h,tuple(v if v>20 else 0 for v in ps),it,block)
        if self.plans and self.plans[0]!=signature:self.plans=None
        if self.jam>=3 or self.touch%18==17 or self.copies.get(z,0)>=4:self.plans=None
        if not self.plans:
            taken=dict(it)
            n=min(6,max(1,t//60+1))
            if mode>=30:n=1
            def rank(job):
                dt,y,c,path=job
                value=dt+delay(k,*y,n-int(c==17),cap,block)
                if c not in SERVICE and y[0]//4==q:value+=min(32,5+self.stay+3*self.jam)
                if self.jam and k.moves[s][path[0]]//4==q:value+=3
                return value,dt,c
            for last in (False,True):
                if last:block=-1;n=1
                options=[job for job in events(k,s,h,*ps,w,block)
                           if not (h==3 and (job[2] in taken or job[2]in WALL and w.bit_count()>=cap))]
                options.extend(extras(k,s,h,*ps,w,it))
                if not options:continue
                while True:
                    pick=min(options,key=rank);cost=rank(pick)[0]
                    if n==1 or cost<=t:break
                    n-=1
                if last or cost<999:break
            if not options:return
            dt,y,c,path=pick
            end=y[0]
            self.plans=(signature,end,c)
        _,end,c=self.plans
        return self.act(k,z,i,end,c,mode)

def dispatch(e,o,gate,old,book,mode):
    if not hasattr(e,'ward24'):e.ward24=Guard()
    g=e.ward24;s=e.sense24;r=e.track24;w=e.record24
    g.watch(e.k,s.previous,e.role,s.last)
    t=r.t;err=min(s.loss)
    weak=t>=19 and err>=max(3,.20*t) and (s.prob[6]>.64 or err>.46*t)
    weak=weak and (not w.held or t>=90 and 95*w.held<t)and (w.fed<max(1,t/58))
    u=old(e,o,gate)
    if weak and not gate:
        a=g.plan(e.k,s.previous,e.role,o['remaining'],mode)
        if a is not None:u=a
    else:g.plans=None
    if u is not None:e.mark24='preset'if gate else 'broader'
    return u

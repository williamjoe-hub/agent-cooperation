"""Avoid recurrent obstructions in event paths without changing the original controller."""
from functools import lru_cache
from brigade24 import Run, finish, events, face, WALL, BITS, SERVICE
from robust import journeys
from lane24 import walk_to
from warden import Guard as Prev, extras, unload

@lru_cache(80000)
def restricted(k,s,h,p,q,w,n,block):
    if n<=0:return 0
    if block<0:return finish(k,s,h,p,q,w,n)
    if block==16 or (block==52 and h not in (5,9)) or (block==10 and n>1):return 999
    best=999
    for dt,y,c,path in events(k,s,h,p,q,w,block):
        v=dt+restricted(k,*y,n-(c==17),block)
        if v<best:best=v
    return best

class Guard(Prev):
    def __init__(self):
        super().__init__()
        self.waiter=Run()
        self.carry=None
        self.tones={}
    def watch(self,k,z,i,act):
        self.waiter.watch(k,z,i,act)
        super().watch(k,z,i,act)
    def eligible(self,k,z,i):
        b=z[1-i]//4;g=z[3-i]
        static=self.hist.get((b,g),{}).get(b,0)
        return self.stay>=4 or (self.stay>=1 and static>=12)or self.jam>=2
    def act(self,k,z,i,end,c,mode):
        s=z[i];q=z[1-i]//4;h=z[2+i]
        if s//4==end//4:
            if s!=end:return end%4
            if h==5 and c in k.pots and z[4][int(c==32)]:return 4
            return 5
        if c in SERVICE and q==end//4:
            if mode in (4,5,6):return self.waiter.service(k,z,i,c)
            return self.service(k,z,i,c)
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
        block=q if self.eligible(k,z,i)else -1
        if block in (16,52):block=-1
        signature=(h,tuple(v if v>20 else 0 for v in ps),it,block)
        if self.plans and self.plans[0]!=signature:self.plans=None
        if self.jam>=3 or self.touch%18==17 or self.copies.get(z,0)>=4:self.plans=None
        if not self.plans:
            taken=dict(it)
            options=[]
            for job in events(k,s,h,*ps,w,block):
                dt,y,c,path=job
                if h==3 and c in taken:continue
                options.append(job)
            options.extend(extras(k,s,h,*ps,w,it))
            n=min(6,max(1,t//58+1))
            if mode in (2,5):n=min(n,2)
            if mode in (3,6):n=1
            if q in (52,43,51)and g==5:n=min(n,3)
            def rank(job):
                dt,y,c,path=job
                value=dt+restricted(k,*y,n-int(c==17),block)
                if c not in SERVICE and y[0]//4==q:value+=min(32,3+self.stay+3*self.jam)
                return value,dt,c
            while options:
                pick=min(options,key=rank);cost=rank(pick)[0]
                if n==1 or cost<=t:break
                n-=1
            if not options or cost>=999:
                options=[job for job in events(k,s,h,*ps,w) if not (h==3 and job[2] in taken)]
                options.extend(extras(k,s,h,*ps,w,it))
                block=-1
                if not options:return
                n=1
                pick=min(options,key=rank)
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
    weak=t>=12 and err>=max(3,.19*t) and (s.prob[6]>.62 or err>.46*t)
    weak=weak and (not w.held or t>=90 and 95*w.held<t)and (w.fed<max(2,t/42))
    u=old(e,o,gate)
    if weak and not gate:
        a=g.plan(e.k,s.previous,e.role,o['remaining'],mode)
        if a is not None:u=a
    else:g.plans=None
    if u is not None:e.mark24='preset'if gate else 'broader'
    return u

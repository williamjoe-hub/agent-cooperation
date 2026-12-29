"""Prepare the free stove while the other chef covers the only dispenser."""
from countermove import Guard as Prev
from turn import Guard as Solo,events,delay,extras,unload,BITS,WALL,SERVICE,journeys

class Guard(Prev):
    def __init__(self):
        super().__init__()
        self.locked=0;self.drain=0
        self.plates_covered=0;self.far=0;self.budget=0
        self.station=0
    def watch(self,k,z,i,act):
        old=self.old
        super().watch(k,z,i,act)
        b=z[1-i]//4
        if b==52:
            self.locked+=1
            self.plates_covered+=1
        else:
            self.locked=0
        if b==15:self.far+=1
        else:self.far=max(0,self.far-1)
        if self.drain:self.drain-=1
        if self.budget:self.budget-=1
        if self.station:self.station-=1
    def limits(self,k,z,i,t,mode):
        cap,block=Solo.limits(self,k,z,i,t,11)
        p=z[i]//4;q=z[1-i]//4;g=z[3-i]
        variant=mode%8
        if variant==1:
            if self.stay>=6 and q not in (52,15):cap=3
        if variant==2:cap=0 if g in(3,5) or self.plates_covered>10 else 1
        if variant==3:cap=0 if self.loads or g==3 or self.plates_covered>8 else 1
        if variant==4:cap=2 if q%9>4 and self.stay<4 else 1
        if variant==5:cap=3 if self.stay>=4 or q%9>=5 else 1
        if variant==6:cap=3 if not self.loads and not self.plates_covered and self.cons>25 else 1
        if variant==7:cap=3 if g==1 and self.stay>=5 else 0
        return cap,block
    def bias(self,z,i,mode,c,w):
        s,b,h,g,ps,it=z[i],z[1-i],z[i+2],z[3-i],z[4],z[5]
        p,q=ps
        variant=mode//8%6
        score=0
        if h==1:
            if min(p,q)<=20 and c!=61:
                if variant in (1,4):score+=5
                if variant in (2,5):score+=12
            if self.drain and min(p,q)<=20 and c==61:score+=80
            if self.drain and c==9 and w:score+=10
        if h==3:
            if c==6 and p>21 and q>20 and variant>=3:score+=9
            if c==6 and self.far>7 and q>20:score+=25
            if c==6 and p==23 and q<=20 and variant==5:score+=3
        return score
    def plan(self,k,z,i,t,mode):
        s,b,h,g,ps,it=z[i],z[1-i],z[i+2],z[3-i],z[4],z[5]
        q=b//4;p=s//4
        if h==5 and min(ps)>20 or h==3 and max(ps)<=20:
            self.plans=None;return unload(k,z,i)
        w=sum(BITS.get(c,0)for c,v in it if v==3)
        cap,block=self.limits(k,z,i,t,mode)
        if h!=1 or min(ps)>20:self.drain=0
        if h==1 and q==52 and min(ps)<=20 and max(ps)>20 and self.locked>=(5 if g==3 else 11):
            if w or self.locked>=15:
                self.drain=22
        signature=(h,tuple(v if v>20 else 0 for v in ps),it,block,bool(self.drain))
        if self.plans and self.plans[0]!=signature:self.plans=None
        if self.jam>=3 or self.touch%18==17 or self.copies.get(z,0)>=4:self.plans=None
        if not self.plans:
            taken=dict(it)
            n=min(6,max(1,t//60+1))
            def rank(job):
                dt,y,c,path=job
                value=dt+delay(k,*y,n-int(c==17),cap,block)
                if c not in SERVICE and y[0]//4==q:value+=min(32,5+self.stay+3*self.jam)
                if self.jam and k.moves[s][path[0]]//4==q:value+=3
                value+=self.bias(z,i,mode,c,w)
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
        return self.act(k,z,i,end,c,29)


"""Start the next wall batch while a second cook is likely to plate a ready soup."""
from roompolish25 import Traffic
from roomcascade25 import Planner as Base,MASKS
from brigade24 import BITS,face
from tureen24 import Guard
class Planner(Base):
    def __init__(self,mode):
        self.option=mode
        self.start=mode%10;self.switch=mode//100%10;self.request=mode//1000%10
        self.long=mode//10000%10;self.salt=mode//100000%10
        super().__init__(6010+100*(mode//10%10)+self.start)
        self.tune=Traffic(90605)
        self.cover=0;self.good=0;self.busy=0;self.cold=0;self.dull=0;self.closed=0
        self.east=0;self.incident=0;self.frequency=0;self.grade=0
        self.assign=0;self.right=0;self.customer=0;self.goal25=0
        self.unresponsive=0;self.risk=0;self.retrieval=0;self.shelf=0;self.starved=0
    def watch(self,k,z,i,last):
        old=self.reader.old;self.tune.watch(k,z,i,old)
        super().watch(k,z,i,last)
        if old is None:return
        s,b,h,g=z[i],z[i^1],z[i+2],z[3-i];q=b//4
        self.closed=max(0,self.closed-1);self.unresponsive=max(0,self.unresponsive-1)
        self.east=self.east+1 if q%9>=5 else max(0,self.east-1)
        if q%9>=5:self.right+=1
        if g==5 and q%9>=5:
            self.cold+=1;self.busy=self.busy+1 if self.reader.still else 0
        else:self.busy=0
        self.cover=max(0,self.cover-1)
        if old[3-i]!=g:
            cell=face(old[1-i])
            if g==9 and old[3-i]==5:
                self.good+=1
                self.cover=94
            if g==3 and cell in BITS:self.retrieval+=1
            if g==5 and cell==61:self.customer+=1
        if z[4][1]==0:
            if self.ready==8:self.dull+=1
            self.starved+=1
        if self.busy>=9 and self.ready>=5:
            self.unresponsive=38
        if self.ready>=13:
            self.closed=62;self.risk+=1
            for c,x in z[5]:
                if c==12 and x==3:self.shelf+=1
    def assistant(self,k,z,i,t):
        s,b,h,g,ps,it=z[i],z[1-i],z[2+i],z[3-i],z[4],z[5];q=b//4;right=q%9>=5
        if self.start==0 or t<28 or self.cut or self.ready>=16:return False
        loaded=g in(5,9)and right and self.reader.still<=9
        recent=(self.since_pick<73 or self.since_sale<94 or self.sold>=2 and self.since_sale<122)
        near=loaded or recent
        if self.switch==1 and not self.sold and not self.pick:return False
        if self.switch==2 and not (self.sold>=2 or loaded and self.sold):return False
        if self.switch==3 and self.good<=self.dull:return False
        if self.switch==4 and not (self.sold and self.sold>=self.dull or self.feed and loaded):return False
        if self.switch==5 and self.unresponsive:return False
        if self.switch==6 and self.right<.25*self.last and not self.sold:return False
        if self.switch==7 and self.sold<self.dull and not loaded:return False
        if self.switch==8 and self.pick<self.dull and not self.good:return False
        if self.switch==9 and g==3 and q%9<=2:return False
        if self.start==1:return True
        if self.start==2:return near or self.feed>0 and right and g==1
        if self.start==3:return near
        if self.start==4:return near or self.last<83
        if self.start==5:return near or (right and self.reader.still<8 and g==1)or self.last<100 and self.feed>0
        if self.start==6:return near or self.east>3 and self.reader.still<=8
        if self.start==7:return near or not self.dull and (self.feed>0 or self.plate>0 or right)
        if self.start==8:return near or self.last<117 and not self.closed and g!=3
        return near or (self.feed>0 or self.last<82)and not self.closed
    def batch(self,k,z,i,t,stock,block,assist):
        if assist:
            mode=self.request;self.mask=MASKS[self.option//10%10];self.limit=2
            s,b,h,g=z[i],z[1-i],z[2+i],z[3-i]
            near=g==3 and (self.feed or b//4%9>=4)
            if mode==1 and near:self.limit=1
            if mode==2 and (near or self.since_sale>=76):self.limit=1
            if mode==3 and g==3:self.limit=1
            if mode==4 and self.shelf>=1:self.mask=6
            if mode==5 and self.dull>=1:self.mask=6
            if mode==6 and self.east<4 and self.feed>=1:self.mask=6
            if mode==7 and self.plate==0:self.limit=1
            if mode==8 and self.retrieval>=1:self.mask=6
            if mode==9 and self.junction>=7:self.limit=1
        return super().batch(k,z,i,t,stock,block,assist)
    def act(self,k,z,i,t):
        u=self.tune.action(k,z,i,t,self)
        if u is not None:return u
        return super().act(k,self.tune.frame(z),i,t)


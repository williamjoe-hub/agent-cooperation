"""Shorten planning when overlapping stove schedules congest the service aisle."""
from beacon import Guard as Explorer
from brigade24 import face
class Guard(Explorer):
    def __init__(self):
        super().__init__()
        self.time_right=0;self.serve_crowd=0;self.wait16=0;self.dish_jam=0
        self.sold_peer=0;self.carries=0;self.dishes=0;self.recent_help=0
        self.time_on_goal=0;self.cycle_end=0;self.time_inside=0
    def watch(self,k,z,i,last):
        old=self.reader.old
        super().watch(k,z,i,last)
        s,b,h,g=z[i],z[1-i],z[i+2],z[3-i];p=s//4;q=b//4
        self.time_right=max(0,min(50,self.time_right+(2 if q%9>5 else -2)))
        self.time_inside=max(0,min(50,self.time_inside+(2 if q%9<=2 else -1)))
        self.serve_crowd=max(0,min(90,self.serve_crowd+(4 if q in(15,16,24,25)else -1)))
        self.time_on_goal+=int(q==16)
        if q==16 and self.reader.still>3:self.wait16+=1
        if h==9 and q==16 and self.reader.hand>10:self.dish_jam+=1
        self.recent_help=max(0,self.recent_help-1)
        if old and g!=old[3-i]:
            if g==5:self.dishes+=1
            if g==9:self.carries+=1;self.recent_help=80
            if old[3-i]==9 and face(old[1-i])==17:self.sold_peer+=1;self.recent_help=80
            if old[3-i]==3 and face(old[1-i])in k.pots:self.recent_help=50
    def choose_job(self,k,z,i,t,stock,block):
        v=self.pacing
        p=z[i]//4;q=z[1-i]//4;h=z[2+i];g=z[3-i]
        f,r=z[4]
        low=not self.sold_peer and not self.carries
        alone=low and self.load<2
        crowd=self.serve_crowd>9 or self.wait16>=2
        near=self.time_right>=7
        if v==0:short=False
        elif v==1:short=True
        elif v==2:short=False;t=min(t,116)
        elif v==3:short=near
        elif v==4:short=low and near
        elif v==5:short=low and crowd
        elif v==6:short=crowd
        elif v==7:short=alone
        elif v==8:short=low and not self.recent_help
        elif v==9:short=not self.dishes
        elif v==10:short=not self.recent_help
        elif v==11:short=low or self.serve_crowd>20
        elif v==12:short=min(f,r)<=20
        elif v==13:short=self.wait16>=2 or self.dish_jam
        elif v==14:short=not self.recent_help and self.time_inside<7
        elif v==15:short=alone and (not self.dishes or crowd)
        elif v==16:short=not self.carries and self.time_right>12
        elif v==17:short=q in(15,16,24,25)or self.dish_jam
        elif v==18:short=low and self.time_on_goal>=5
        elif v==19:short=low and min(f,r)<=20
        else:short=False
        if short:t=min(t,59)
        return super().choose_job(k,z,i,t,stock,block)
    def plan(self,k,z,i,t,mode):
        self.pacing=mode//100000
        return super().plan(k,z,i,t,mode%100000)


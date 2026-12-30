"""Stage onions on shelves beside their source for pickup across a circuit."""
from onward29 import Hall
from atrium25 import shelves

MODES={4: 23}
def bias(k,z,i,t,h,mode):
    if mode<=0:return
    code=mode&15
    goal=code%3+1
    y,x=divmod(z[i]//4,k.w)
    who=z[2+i];other=z[3-i]
    if who in (9,5) or y==2:return
    active=sum(max(0,p-20)for p in z[4])
    stock=dict(z[5]);bins=shelves(k)
    if k.w!=8 or len(bins)!=4:return
    count=sum(stock.get(n)==3 for n in bins)
    room=active+2*(t<337)-(other==3)
    cap=min(goal,max(0,room-1)) if mode&16 else goal
    need=active-(other==3 and z[1-i]//4//k.w<3)
    s=(3.9,6.6,9.1,13.,18.,23.)[code//3]
    if y==3:
        stage=(t<343 or (t<359 and active>=2)) and count<cap and 2<=x<=5
        if mode&32 and min(z[4])<12 and other!=5:stage=False
        if who==3 and stage:
            for a,c in enumerate(bins):
                if c in stock:continue
                u=c%k.w
                if u in (2,5)and goal<=2:continue
                h[6+a]+=s-.84*abs(x-u)-(1.35 if u in (2,5)else 0.)
        elif who==1 and count and t<361:
            for a,c in enumerate(bins):
                if stock.get(c)==3:h[6+a]-=s
            h[11]-=s
            if need>0 or other==5 or t<319:
                h[0]+=s*.63;h[1]+=s*.63
    if y==1 and who==1 and active and count and t<381:
        for a,c in enumerate(bins):
            if stock.get(c)==3:
                h[6+a]+=s*(.27 if need<=0 else .63)-.57*abs(c%k.w-x)

class Pantry(Hall):
    def features(self,z,t):
        x,h=super().features(z,t)
        bias(self.k,z,self.i,t,h,MODES[self.m27])
        return x,h


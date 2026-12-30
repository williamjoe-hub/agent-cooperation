"""A cycle-relative primitive policy. Both directions are evaluated at every step."""
from functools import lru_cache
from pathlib import Path
from dynamics import encode
from wheelgeo30 import order
import numpy as np

@lru_cache(6)
def weights(label):
    with np.load(Path(__file__).parent/('wheel30_'+label+'.npz'),allow_pickle=False)as f:
        return tuple(f[k]for k in 'AaBbCc')
@lru_cache(32)
def geom(k):
    g,ranking,delta=order(k)
    return g.tolist(),ranking,delta,g[256:].reshape(32,64).tolist()
_IDX={1:0,3:1,5:2,9:3}
def possible(h,ty,it,heat):
    if ty<=2:return h==1
    if ty<=4:return (h==3 and heat>20)or(h==5 and not heat)
    if ty==5:return h==9
    return (h==1)==(it>0)
def sat(x,k):return min(k,max(-k,x))/k
class Rider:
    def __init__(self,k,i):
        self.k=k;self.i=i
        self.g,self.rank,self.delta,self.table=geom(k)
        self.n=self.g[0]
        self.history=[[0]*8 for _ in range(2)]
        self.turns=[[0,0],[0,0]]
        self.touch=[0,0]
        self.picked=[[0,0],[0,0]]
        self.events=[[0]*8 for _ in range(2)]
        self.since=[[0]*8 for _ in range(2)]
        self.pots=[[0,0],[0,0]]
        self.back=[0,0];self.prior=[-1,-1]
        self.still=[0,0];self.hold=[0,0];self.quiet=[0,0]
        self.recent=[[],[]];self.place=[0,0]
        self.stagnant=self.hits=self.dry=self.stopped=0
        self.last=4;self.p=None

    def observe(self,z,t):
        g=self.g;n=self.n
        p=(z[self.i],z[1-self.i]);h=(z[2+self.i],z[3-self.i])
        ts=(z[4][self.rank[0]],z[4][self.rank[1]])
        if self.p is not None:
            fresh=False;pots=list(self.ts)
            for j in (self.i,1-self.i):
                old=self.p[j];prev=self.h[j];new=h[j]
                u,v=old//4,p[j]//4;event=-1
                self.quiet[j]+=1
                if prev!=new:
                    c=u+self.delta[old%4]
                    ty=g[114+c]
                    if ty in (1,2):event=ty-1
                    elif ty in (3,4):
                        idx=ty-3
                        if prev==3:
                            self.pots[j][idx]+=1;event=2
                            pots[idx]-=1
                            if pots[idx]==20:
                                self.events[j][7]+=1;self.since[j][7]=t
                        else:event=3;pots[idx]=23
                    elif ty==5:event=4
                    else:
                        event=6 if prev==1 else 5
                        self.picked[j][int(prev!=1)]+=1
                        if event==6 and new in (3,5):
                            ii=int(new==5)
                            self.events[j][ii]+=1;self.since[j][ii]=t
                    if event in (2,3,4):fresh=True
                    self.events[j][event]+=1;self.since[j][event]=t
                    self.recent[j]=[event]+self.recent[j][:1]
                    self.place[j]=c;self.touch[j]=t;self.quiet[j]=0
                action=2 if event!=-1 else 0
                if u!=v:
                    action=1 if (g[32+u]+1)%n==g[32+v]else -1
                    self.turns[j][int(action>0)]+=1
                    self.back[j]+=int(self.prior[j]==v);self.prior[j]=u;self.still[j]=0
                else:self.still[j]+=1
                self.history[j][(t-1)&7]=action
                self.hold[j]=self.hold[j]+1 if prev==new else 0
                if not j:
                    self.stagnant=self.stagnant+1 if old==p[j]and prev==new else 0
                    hit=self.k.moves[old][self.last]//4!=v
                    self.stopped=self.stopped+1 if hit else 0;self.hits+=int(hit)
            self.dry=0 if fresh else self.dry+1
        self.p,self.h,self.ts=p,h,ts
        self.stock=dict(z[5]);self.t=t

    def fields(self):
        g,n,tab=self.g,self.n,self.table
        s,q=self.p;v,w=self.h;stock=self.stock
        a=g[32+s//4];b=g[32+q//4];distp=(b-a)%n
        direction=1 if distp*2<=n else -1
        gap=min(distp,n-distp)
        need=sum(max(0,v-20)for v in self.ts);busy=sum(v<=20 for v in self.ts)
        low=min(self.ts);t=self.t;dt=400-t
        amounts=tuple(stock.values())
        x=np.zeros(1024,'f');h=np.zeros(16,'f')
        x[:24]=(t*.0025,sat(dt,56),dt<29,self.i,n/24.,n<=10,g[1]>1,1./n,gap/12.,gap*2==n,gap<=2,gap==1,
                need/6.,busy*.5,need==1,not need,sat(amounts.count(3),3),sat(amounts.count(5),2),9 in amounts,sat(self.dry,36),
                sat(self.stagnant,6),sat(self.stopped,4),sat(self.hits,t//12+4),sat(self.picked[1][0],8))
        x[24+gap]=1;x[37:40]=(low<=6,low<=13,not low)
        for p,m in enumerate(self.ts):
            off=40+12*p
            x[off:off+12]=(m==23,m==22,m==21,m<=20,m<=12,m<=5,not m,min(20,m)*.05,sat(m+1-dt,14),
                    sat(m-self.ts[1-p],18),sat(self.pots[0][p],5),sat(self.pots[1][p],5))
        for j in (0,1):
            pos,other,d=(a,b,direction)if j==0 else (b,a,-direction)
            row=tab[pos];rival=tab[other];way=int(d<0);face=self.p[j]%4
            o=64+64*j
            x[o+_IDX[self.h[j]]]=1
            x[o+4:o+12]=(face==row[way],face==row[1-way],face==row[4],face==row[11],sat(self.still[j],7),sat(self.hold[j],13),
                         sat(self.quiet[j],22),sat(self.back[j],t//12+3))
            for k in range(8):
                count=self.events[j][k];age=self.since[j][k]
                x[o+12+k]=sat(count,4)
                x[o+20+k]=min(1.5,count*(17 if k in (0,2,5,6)else 43)/(t+30.))
                x[o+28+k]=sat(t-age,32)if age else 1.25
                c=self.history[j][(t+7-k)&7]
                x[o+36+k]=2 if c==2 else c*d
            x[o+44:o+48]=(sat(self.turns[j][1-way]-self.turns[j][way],t//4+6),sat(self.picked[j][0],4),
                           sat(self.picked[j][1],4),sat(t-self.touch[j],22))
            for r,action in enumerate(self.recent[j]):x[o+48+8*r+action]=1
            for k in range(5):
                off=192+160*j+32*k
                index=16+4*k
                dp=row[index+2*way];dr=row[index+2-2*way];best=min(dp,dr)
                f=row[index+(2*way+1 if best==dp else 3-2*way)]
                cost=row[36+k];away=rival[36+k];diff=away-cost
                x[off:off+16]=(sat(dp,20),sat(dr,20),sat(dp-dr,8),dp<=dr,dr<=dp,sat(dp-gap,10),sat(dr-n+gap,10),
                               dp<gap,dr<n-gap,dp==gap,dr==n-gap,face==f and not best,sat(cost,14),sat(away,14),sat(diff,7),diff>=0)
                x[off+16+min(best,8)]=1
                x[off+25:off+32]=(best==0,best==1,best==2,dp==1,dr==1,dp==2,dr==2)
        for k in range(12):
            offset=gap if k==11 else ((k+1)//2 if k&1 else -(k//2))
            loc=(a+offset*direction)%n;row=tab[loc]
            for l in (0,1):
                start=2+7*l;ty,c=row[start:start+2]
                code=stock.get(c,0);heat=self.ts[ty-3]if ty in (3,4)else -1
                off=512+32*k+16*l
                x[off+ty-1]=1
                if code:x[off+5+_IDX[code]]=1
                x[off+9:off+16]=(possible(v,ty,code,heat),possible(w,ty,code,heat),row[start+4]>1,
                                sat(row[start+4],8),loc==b,c==self.place[0]and bool(self.touch[0]),c==self.place[1]and bool(self.touch[1]))
        row=tab[a];step=int(direction<0)
        h[8:10]=row[step],row[1-step];h[12]=4;h[13]=direction
        h[0]=-2.35 if gap==1 else 0.;h[4]=-1.5
        for l in (0,1):
            start=2+7*l
            ty,c,ix,across,span,top,base=row[start:start+7]
            code=stock.get(c,0);heat=self.ts[ty-3]if ty in (3,4)else -1
            facing=s%4==ix;ok=possible(v,ty,code,heat);ready=v==5 and 0<heat<=20
            lag=((across-a)*direction)%n
            off=896+32*l
            x[off+ty-1]=1
            same=c==q//4+self.delta[q%4]
            x[off+6:off+32]=(facing,ok,ready,not ok and ready and facing,sat(lag,16),sat(span,10),lag==gap,span>=2,
                sat(top,12),sat(base,12),code==3,code==5,code==9,possible(w,ty,code,heat),sat(heat,20),
                heat==21,heat==22,heat==23,heat==0,same,c==self.place[0]and bool(self.touch[0]),
                c==self.place[1]and bool(self.touch[1]),sat(lag-gap,8),gap==1,self.dry>18,self.still[1]>2)
            bias=4. if ty==5 else (.65 if need else -2.) if ty==1 else (.64 if busy else -1.45) if ty==2 else (1.1 if ready else 2.12) if ty<5 else (4.1 if code==9 else .84) if v==1 else (-3.21 if v==9 else -1.8)
            simultaneous=self.i and same and ty==6 and ((w==1)!=(v==1))
            h[10+l]=4 if facing and ready else 5 if facing else ix
            if not ok and not ready and not simultaneous:bias=-80.
            if simultaneous and not ok:bias=-2.41
            if ready and facing:
                h[4]=1.91 if heat<=4 else -.42
                bias=-80.
            h[2+l]=bias
        for k in range(8):
            idx=(t+7-k)&7
            for j in (0,1):
                change=self.history[j][idx]
                x[960+8*k+4*j+(3 if change==2 else 1+change*direction)]=1.
        return x,h

    def act(self,net,mix):
        x,h=self.fields()
        A,a,B,b,C,c=net
        y=np.tanh(np.tanh(x@A+a)@B+b)@C[:,:5]+c[:5]
        if mix and self.stagnant>=4 and h[4]<.01:
            h[4]=-100.
        code=int((h[:5]+y).argmax())
        self.command=code
        return int(h[8+code])

def supported(k):
    return k.ring and not k.bridge and len(k.pots)==2 and 6<=len(k.floor)<=24 and max(k.floor)+k.w<81 and len(k.onions)>0 and len(k.plates)==len(k.goals)==1

def apply_trip(e,o,old,m,cfg):
    if not supported(e.k):return old(e,o)
    if not hasattr(e,'journey29'):
        from profile29 import Switch
        e.journey29=Switch(e,encode(e.k,o),(cfg[0],1,cfg[2]))
        e.journey29.actor=Rider(e.k,e.role)
    trip=e.journey29
    if trip.closed:return old(e,o)
    z=encode(e.k,o);t=int(o['step']);a=trip.actor
    a.last=trip.last;a.observe(z,t)
    if trip.at<0:
        trip.w.observe(e.k,z,e.role,t)
        trip.p.watch(e.k,z,e.role,t,trip.w,e.root24/'coast26_moves.npz')
        if not e.active and t in (9,11,14,21,29,41,53,68,86,108) and trip.willing(e.k,e.role,z,t,m,e.root24):
            trip.at=t;trip.policy=weights(cfg[0])
        else:
            if t>=108:trip.closed=True
            trip.last=trip.w.last=int(old(e,o))
            return trip.last
    trip.last=a.act(trip.policy,cfg[1])
    return trip.last

class Circular:
    def __init__(self,e):
        self.actor=Rider(e.k,e.role)
        self.policy=None
        self.closed=False
        self.at=-1
    def play(self,e,o,old,cfg):
        key,mix,mode,minimum=cfg
        z=encode(e.k,o);t=int(o['step'])
        a=self.actor
        a.observe(z,t)
        if self.policy is None:
            a.last=int(old(e,o))
            code=getattr(e,'mode26',getattr(e,'mode25',-1))
            valid=code in ((17,31) if mode==1 else (17,31,14))
            if e.active or not valid or t<minimum:
                if t>=108:self.closed=True
                return a.last
            self.at=t;self.policy=weights(key)
        a.last=a.act(self.policy,mix)
        return a.last

def play(e,o,old,settings):
    if e.surface24 not in settings:return old(e,o)
    if not hasattr(e,'circular30'):e.circular30=Circular(e)
    if e.circular30.closed:return old(e,o)
    return e.circular30.play(e,o,old,settings[e.surface24])


"""A round-local task and steering policy trained on paired continuations."""
from functools import lru_cache
from pathlib import Path
from math import exp,log
import numpy as np
from option25 import paths,FAR
from pierroute30 import geometry
from dynamics import encode

@lru_cache(6)
def weights(name):
    with np.load(Path(__file__).parent/('helm30_'+name+'.npz'),allow_pickle=False) as f:
        return tuple(f[u] for u in 'AaBbCc')

@lru_cache(48)
def shape(k):
    stations,degree,via,gain=geometry(k)
    pots={c:j for j,c in enumerate(stations[2:4])}
    rank=tuple(k.pots.index(c) for c in stations[2:4])
    extra=tuple(c for c in sorted(k.counters) if degree[c] and c not in stations[5:])
    kind={c:7 for c in k.floor}
    kind.update({c:6 for c in k.counters})
    kind.update({c:j+1 for j,c in enumerate(stations[:5])})
    return stations,degree,via,gain,pots,rank,extra,kind

_SCALED=tuple(min(1.5,j*.082)for j in range(200))
_GAP={j:max(-1.6,min(1.6,j*.13))for j in range(-425,426)}
_COUNTS=(16.,43.,16.,43.,43.,16.,43.,43.)
_HAND={1:0,3:1,5:2,9:3}
class Pilot:
    def __init__(self,k,i):
        self.k=k
        self.i=i
        self.dirs=(-k.w,k.w,1,-1)
        self.cells,self.deg,self.via,self.gain,self.pot,self.rank,self.extra,self.kind=shape(k)
        self.p=None;self.h=(1,1);self.last=4
        self.hold=[0,0];self.still=[0,0];self.back=[0,0]
        self.previous=[-1,-1];self.quiet=[0,0];self.blocked=0
        self.count=[[0]*8 for _ in range(2)]
        self.since=[[0]*8 for _ in range(2)]
        self.pots=[[0]*4 for _ in range(2)]
        self.recent=[[],[]];self.trail=[]
        self.hits=self.handed=self.dry=self.stagnant=self.change=0
        self.location=-1
        self.option=-1;self.began=0;self.goal=-1

    def observe(self,z,t):
        i=self.i
        p=(z[i],z[1-i]);h=(z[i+2],z[3-i])
        ts=(z[4][self.rank[0]],z[4][self.rank[1]])
        self.t=t
        if self.p is not None:
            fresh=False
            pots=list(self.timer)
            for r in (i,1-i):
                s,q=self.p[r],p[r]
                old,new=self.h[r],h[r]
                me=s//4;cell=q//4
                cur=8
                self.quiet[r]+=1
                if new!=old:
                    c=me+self.dirs[s%4]
                    kind=self.kind[c]
                    if kind==1:cur=0
                    elif kind==2:cur=1
                    elif kind==5:cur=4
                    elif kind in (3,4):
                        j=kind-3
                        if old==3:
                            cur=2
                            pots[j]-=1
                            self.pots[r][j]+=1
                            if pots[j]==20:
                                self.count[r][7]+=1
                                self.since[r][7]=t
                        else:
                            cur=3;pots[j]=23;self.pots[r][2+j]+=1
                    else:
                        cur=6 if old==1 else 5
                    if r==0:
                        self.location=c;self.change=t
                    if cur in (2,3,4):fresh=True
                    self.count[r][cur]+=1;self.since[r][cur]=t
                    if cur==6:
                        self.handed+=r
                        if new in (3,5):
                            b=int(new==5)
                            self.count[r][b]+=1;self.since[r][b]=t
                    self.quiet[r]=0
                    self.recent[r]=[cur]+self.recent[r][:1]
                if cell!=me:
                    self.back[r]+=int(cell==self.previous[r])
                    self.previous[r]=me
                    self.still[r]=0
                else:self.still[r]+=1
                self.hold[r]=self.hold[r]+1 if old==new else 0
                if r:
                    step=5 if cur!=8 else 4 if s==q else q%4+6*int(me==cell)
                    self.trail=[step]+self.trail[:5]
                else:
                    self.stagnant=self.stagnant+1 if s==q and old==new else 0
                    hit=self.k.moves[s][self.last]//4!=cell
                    self.blocked=self.blocked+1 if hit else 0
                    self.hits+=hit
            self.dry=0 if fresh else self.dry+1
            if self.h!=h or self.blocked or self.last>=4 or t-self.began>=8 or self.option==14:self.option=-1
        self.timer=ts
        self.p=p;self.h=h;self.stock=dict(z[5])

    def steer(self,c,plain,blocked):
        if c<0:return 4
        s,q=self.p;k=self.k;mv=k.moves
        r=plain.get(c,FAR);a=r.first;d=r.d
        if d>=90:return 4
        if a==5:
            if c in self.pot:
                n=self.timer[self.pot[c]]
                if self.h[0]==5 and n or self.h[0]==3 and n<=20:return 4
            return a
        me,other=s//4,q//4
        w=mv[s][a]//4;maybe=mv[q][q%4]//4
        if w!=other and w!=maybe and not self.blocked:return a
        b=blocked.get(c,FAR)
        if b.d<90 and b.first!=a and (b.d<=d+(3 if w==other else 1)+2*min(self.blocked,4)or self.still[1]>=4):return b.first
        if w==other and self.blocked:
            best=200;alt=4
            for j,pos in enumerate(mv[s][:4]):
                f=pos//4
                if f==me or f==other:continue
                step=paths(k,pos).get(c,FAR).d-2*self.deg[f]+3*(f==maybe)
                if step<best:best=step;alt=j
            return alt
        return a

    def aside(self):
        s,q=self.p
        moves=self.k.moves
        pred=moves[q][q%4]//4
        best=-100;u=4
        for a,v in enumerate(moves[s][:4]):
            f=v//4
            if f==s//4 or f==q//4:continue
            n=4*self.deg[f]-5*(f==pred)-2*(f==self.previous[0])+(self.t//6+a)%4
            if n>best:best=n;u=a
        return u

    def can_use(self):
        s,q=self.p
        c=s//4+self.dirs[s%4];d=q//4+self.dirs[q%4]
        j=self.kind[c];u,v=self.h
        if j in (1,2):return u==1
        if j in (3,4):
            n=self.timer[j-3]
            return u==3 and n>20 or u==5 and not n or self.i==1 and u==3 and not n and v==5 and d==c
        if j==5:return u==9
        if j==6:
            return (u==1)==(c in self.stock)or self.i==1 and d==c and (u==1)!=(v==1)
        return False

    def features(self,micro=True):
        t=self.t;s,q=self.p;u,v=self.h;ts=self.timer;k=self.k
        me=s//4;other=q//4;deg=self.deg;mv=k.moves
        dt=400-t
        x=[0.]*(1024 if micro else 640);hint=[-80.]*16
        if micro:hint.extend([4.]*16+[0.]*8)
        stock=self.stock
        first=paths(k,s);second=paths(k,q)
        orig=self.cells;food,dish,pa,pb,service=orig[:5]
        need=sum(max(n-20,0)for n in ts)
        busy=(ts[0]<=20)+(ts[1]<=20);low=min(ts)
        items=tuple(stock.values())
        x[:16]=(t*.0025,min(1.,dt*.018),dt<=80,dt<=46,dt<=33,dt<=24,dt<=12,t<30,need/6.,busy*.5,need==1,need==0,
               items.count(3)*.33,items.count(5)*.5,items.count(9),min(1.,self.dry*.034))
        no=_SCALED;gp=_GAP
        a=first[food];b=first[dish];c=second[food];d=second[dish]
        pickup=paths(k,a.end);plate=paths(k,b.end);otherpick=paths(k,c.end);otherplate=paths(k,d.end)
        for m,p in enumerate((pa,pb)):
            n=ts[m];own=first[p];l=own.d;r=second[p].d
            home=paths(k,own.end);goal=home[service].d
            mf=a.d+pickup[p].d;md=b.d+plate[p].d;of=c.d+otherpick[p].d;od=d.d+otherplate[p].d
            dc=l if u==5 else md;oc=r if v==5 else od
            off=16+32*m
            x[off:off+32]=(n==23,n==22,n==21,n==0,n<=20,n<=12,n<=7,n<=3,min(20,n)*.05,no[l],no[r],gp[l-r],
                r<l,l==1,r==1,v==3 and n==21,no[mf],no[of],no[md],no[od],gp[(l if u==3 else mf)-(r if v==3 else of)],gp[dc-oc],
                no[goal],no[home[food].d],no[home[dish].d],gp[n+1-dc],gp[n+1-oc],gp[dt-goal-max(n+1,dc)],
                min(1.,self.pots[0][m]*23./(t+25)),min(1.,self.pots[1][m]*23./(t+25)),min(1.,self.pots[0][m+2]*51./(t+25)),
                min(1.,self.pots[1][m+2]*51./(t+25)))
        for r in (0,1):
            off=80+56*r
            p=self.p[r];f=p//4
            x[off+_HAND[self.h[r]]]=1;x[off+4+p%4]=1
            x[off+8:off+16]=(min(1.,self.still[r]*.125),min(1.,self.hold[r]*.05),0 if r else min(1.,self.blocked*.33),min(1.,self.quiet[r]*.033),
                                min(1.,self.back[r]*11./(t+10)),deg[f]*.25,f%k.w*.125,f//k.w*.125)
            for j,n in enumerate(self.count[r]):
                x[off+16+j]=min(1.,n*.25)
                x[off+24+j]=min(1.5,n*_COUNTS[j]/(t+18))
                prev=self.since[r][j]
                x[off+32+j]=min(1.,(t-prev)*.025) if prev else 1.28
            for j,e in enumerate(self.recent[r]):x[off+40+j*8+e]=1
        for j,e in enumerate(self.trail):x[192+10*j+e]=1
        x[252:256]=(min(1.,self.stagnant*.2),min(1.,self.hits*9./(t+8)),min(1.,self.handed*.22),min(1.,(t-self.change)*.04))
        dest=list(orig)+[-1]*7
        costs=[9999]*16
        for y in self.extra if u in (3,5) else sorted(stock):
            if y not in first or y in orig:continue
            l=first[y].d;path=paths(k,first[y].end)
            item=stock.get(y)
            if not item:
                val=3*l+min(path[food].d,path[dish].d)
                if val<costs[12]:costs[12]=val;dest[12]=y
                val=3*l+min(16,second[y].d)+self.via[y]+7*(deg[y]<2)
                if val<costs[15]:costs[15]=val;dest[15]=y
            else:
                j=9 if item==3 else 10 if item==5 else 11
                val=2*l+(path[service].d if item==9 else min(path[pa].d,path[pb].d))
                if val<costs[j]:costs[j]=val;dest[j]=y
        if dest[15]==dest[12]:dest[15]=-1
        ob=mv[q][q%4]//4
        for j,c in enumerate(dest):
            if c<0:continue
            r=first[c];l=r.d;otherd=second[c].d
            item=stock.get(c);to=mv[s][r.first]//4
            hit=to==other;threat=to==ob
            nxt=paths(k,r.end)
            da=nxt[pa].d;db=nxt[pb].d;df=nxt[food].d;dd=nxt[dish].d;ds=nxt[service].d
            off=256+j*24
            x[off:off+24]=(1,no[l],no[otherd],gp[l-otherd],l==1,otherd==1,hit,threat,item==3,item==5,item==9,deg[c]*.25,
                    no[da],no[db],no[df],no[dd],no[ds],gp[first[food].d-l-df],gp[first[dish].d-l-dd],
                    no[self.via.get(c,0)],no[self.gain.get(c,0)],c==self.location,gp[dt-l-ds],deg[c]>=2)
            h=-80.
            if j==0 and u==1:h=2.65-.214*l-(0 if need else 3.)-1.45*(need==1 and v==3)
            if j==1 and u==1:h=(3.05 if low<=13 else 2.33 if busy else -1.38)-.165*l-2.2*(v==5)
            if j in (2,3):
                n=ts[j-2]
                if u==3 and n>20:h=4.7-(n-21)*.92-.26*l
                if u==5 and n<=20:h=4.7-.23*max(l,n+1)
                if u==3 and n<14 and v in (5,1,9):h=.38-.12*max(l,n+1)
                if u==5 and n==21 and v==3:h=.12-.13*l
            if j==4 and u==9:h=6.
            if j>=5 and u!=9:
                spare=(not need or need==1 and v==3) if u==3 else (not busy or busy==1 and v==5)
                if u!=1 and not item:h=(2.1 if spare else -1.18 if deg[c]>1 else -2.5)-.31*l
                if u==1 and item:
                    h=(6. if item==9 else (3.5 if busy and v!=5 else -1.) if item==5 else 2.8 if need else -1.3)-.31*l
            if h>-40:hint[j]=h-.53*hit-.16*threat
        near=self.blocked or self.stagnant>1 or any(r//4==other for r in mv[s][:4])
        hint[13]=.23 if u==5 and low<6 else -2.4
        hint[14]=-.82 if near else -5.25
        if micro:self.steering(x,hint,dest,first,second)
        return np.asarray(x,'f'),np.asarray(hint,'f'),dest

    def steering(self,x,h,dest,first,second):
        k=self.k;mv=k.moves;s,q=self.p
        me=s//4;other=q//4;near=mv[q][q%4]//4
        blocked=paths(k,s,other)
        legal=tuple(pos!=s for pos in mv[s][:4])+(True,self.can_use())
        for j,c in enumerate(dest):
            if c<0 and j not in (13,14):continue
            a=4 if j==13 else self.aside() if j==14 else self.steer(c,first,blocked)
            if not legal[a]:a=4
            to=mv[s][a]//4
            if to==near and to!=other and to!=me and self.blocked:
                r=paths(k,s,to).get(c,FAR) if c>=0 else FAR
                if c>=0 and r.d<=first[c].d+1 and mv[s][r.first]//4!=other:a=r.first
                else:a=4
            h[16+j]=a
            off=640+12*j
            x[off+a]=1;x[off+6]=h[j]>-40;x[off+7]=max(-1.,min(1.,.25*h[j]))
            if c>=0:
                b=blocked.get(c,FAR);r=first[c]
                x[off+8:off+12]=(r.first!=a,max(-1.,min(1.,.2*(b.d-r.d))),b.d>=90,second[c].first==q%4)
        close=False
        w=k.w
        for a,r in enumerate(mv[s]):
            c=r//4;face=c+self.dirs[r%4]
            md=abs(c%w-other%w)+abs(c//w-other//w)
            close|=c==other
            off=832+24*a
            x[off:off+12]=(c==other,c==near,c==me,c==self.previous[0],c==self.previous[1],md==1,md==2,_SCALED[md],self.deg[c]*.25,
                           face==other,face==near,legal[a])
            nxt=paths(k,r)
            for i,goal in enumerate(self.cells[:5]):
                x[off+12+2*i]=max(-1,min(1,first[goal].d-nxt[goal].d))
                x[off+13+2*i]=face==goal
            x[off+22]=self.kind[face]==6;x[off+23]=face in self.stock
            if a<4:bias=-1.64-.72*(c==me)-(.42+.64*(self.blocked>0))*(c==other)-.39*(c==near and c!=me)
            else:bias=-1.92 if a==4 else -.87
            h[32+a]=bias if legal[a] else -80.
        dx=me%w-other%w;dy=me//w-other//w
        x[976]=max(-1.,min(1.,.3*dx));x[977]=max(-1.,min(1.,.3*dy))
        if -3<=dx<=3:x[981+dx]=1
        if -3<=dy<=3:x[988+dy]=1
        x[992:1000]=(near==me,close,self.i,self.hits>0,self.t<=16,self.last==5,self.last==4,self.quiet[1]>24)
        x[1000+self.last]=1
        for j,n in enumerate(self.timer):
            c=self.cells[2+j];a=first[c].d;b=second[c].d
            off=1006+9*j
            x[off:off+5]=(min(1.,n*.1)if 1<=n<=20 else 0,max(-1.,min(1.,(n+1-a)*.34)),max(-1.,min(1.,(n+1-b)*.34)),a==2,b==2)
            act=second[c].first
            if act<4:x[off+5+act]=1

    def primitive(self,p,mix=1):
        x,h,dest=self.features(True)
        A,a,B,b,C,c=p
        y=np.tanh(np.tanh(x@A+a)@B+b)@C+c
        tally=np.exp(h[32:38])
        np.add.at(tally,h[16:32].astype(np.intp),np.exp(y[:16]+h[:16]))
        logits=np.log(tally)+y[16:22]
        best=int(logits.argmax())
        if mix and (self.stagnant>=2 and self.stagnant%3==2 or self.dry>=27 and (self.dry+1)%7==0):
            if mix!=2 or self.blocked or self.k.moves[self.p[0]][best]//4==self.p[0]//4:
                logits[best]=-80.
                other=int(logits.argmax())
                if logits[other]>-50:best=other
        return best

    def macro(self,p,mix=1):
        if self.option<0:
            x,h,cells=self.features(False)
            A,a,B,b,C,c=p
            y=np.tanh(np.tanh(x@A+a)@B+b)@C+c
            logits=h+y[:16]
            best=int(logits.argmax())
            if mix and (self.stagnant>=3 and self.stagnant%4==3 or self.dry>=29 and self.dry%5==0):
                logits[best]-=100
                alt=int(logits.argmax())
                if h[alt]>-40:best=alt
            self.option=best;self.goal=cells[best];self.began=self.t
        if self.option==13:return 4
        if self.option==14:return self.aside()
        return self.steer(self.goal,paths(self.k,self.p[0]),paths(self.k,self.p[0],self.p[1]//4))

def apply_trip(e,o,old,m,cfg):
    if not hasattr(e,'journey29'):
        from profile29 import Switch
        e.journey29=Switch(e,encode(e.k,o),(cfg[0],1,cfg[2]))
        e.journey29.actor=Pilot(e.k,e.role)
    trip=e.journey29
    if trip.closed:return old(e,o)
    z=encode(e.k,o);t=int(o['step']);a=trip.actor
    a.last=trip.last;a.observe(z,t)
    if trip.at<0:
        trip.w.observe(e.k,z,e.role,t)
        trip.p.watch(e.k,z,e.role,t,trip.w,e.root24/'coast26_moves.npz')
        if not e.active and t in (9,11,14,21,29,41,53,68,86,108) and trip.willing(e.k,e.role,z,t,m,e.root24):
            trip.at=t
            trip.policy=weights(cfg[0])
        else:
            if t>=108:trip.closed=True
            trip.last=trip.w.last=int(old(e,o))
            return trip.last
    trip.last=a.macro(trip.policy,cfg[1]) if len(trip.policy[0])==640 else a.primitive(trip.policy,cfg[1])
    return trip.last


"""Use only completed interactions within this episode to infer the teammate's intentions."""
from strait30 import Pilot as Planner,gap
from helm30 import paths,weights,FAR
from dynamics import encode
import numpy as np
LOC={1:0,3:1,5:2,9:3}

class Pilot(Planner):
    def __init__(self,k,i):
        super().__init__(k,i)
        self.events=[]
        self.pending=[]
        self.usage=[0]*12
        self.visited=[0]*len(k.moves) if len(k.moves)>=k.w*12 else [0]*(k.w*12)
        self.poses=[]
    def signature(self):
        s,q=self.p
        plan=paths(self.k,q)
        own=paths(self.k,s)
        low=min(self.timer)
        need=max(0,self.timer[0]-20)+max(0,self.timer[1]-20)
        amount=(list(self.stock.values()))
        a=amount.count(3)
        state=0
        for j,n in enumerate(self.timer):
            flag=(n==0)+2*(n<6)+4*(n<13)+8*(n<=20)+16*(n==21)+32*(n==22)+64*(n==23)+128*(n<=20 and n+1<=plan[self.cells[2+j]].d)
            state|=flag<<(8*j)
        state|=1<<(16+LOC[self.h[0]])
        state|=((a>0)+2*(5 in amount)+4*(a>=2)+8*(9 in amount)+16*(low<10)+32*(low<=20)+64*(need==0)+128*(need==1)+256*(need>=4)+
                512*(self.still[1]>=3)+1024*(self.hold[1]>=5)+2048*(self.dry>=25))<<20
        space=0
        for j,c in enumerate(self.cells[:5]):
            r=plan[c];d=r.d;other=own[c].d
            row=(d<=2)+2*(d<=5)+4*(d<=9)+8*(d+1<other)+16*(d>other+1)+32*(r.first==q%4)
            space|=row<<(6*j)
        space|=(self.hold[1]>=9)<<30
        space|=(gap(self.k.w,s//4,q//4)<=2)<<31
        return (int(state),int(space),self.t,self.h[1])

    def observe(self,z,t):
        if self.p is not None:
            old=self.h[1];val=z[3-self.i];q=self.p[1]
            if old!=val:
                c=q//4+self.dirs[q%4];kind=self.kind[c]
                if kind<=2:a=kind-1
                elif kind<=4:a=(2 if old==3 else 4)+kind-3
                elif kind==5:a=6
                elif old==1:a=7 if val==3 else 8 if val==5 else 9
                else:a=10 if old==3 else 11
                self.usage[a]+=1;self.visited[c]+=1
                self.events.extend((ctx,sp,h,a,t-at)for ctx,sp,at,h in self.pending)
                self.events=self.events[-48:]
                self.pending=[]
        super().observe(z,t)
        if self.hold[1] in (0,4,9) and len(self.pending)<3:self.pending.append(self.signature())
        # Complete an unobserved opening with the earliest known position.
        # A higher-level turn controller can also temporarily skip this policy.
        if len(self.poses)<t:
            anchor=self.poses[-1] if self.poses else self.p[1]
            self.poses.extend([anchor]*(t-len(self.poses)))
        self.poses[t:]=[self.p[1]]

    def features2(self):
        prior,h,cells,r,v=super().features2()
        x=np.zeros(1408,'f');x[:1088]=prior
        key,place,t,hand=self.signature()
        full=.30;close=.18;similar=.15;seen=0
        data=[[0.]*8 for _ in range(12)]
        for j,(prev,then,w,task,lag) in enumerate(reversed(self.events)):
            if w!=hand:continue
            change=(prev^key).bit_count()
            jump=(then^place).bit_count()
            a=1./(1.+.029*j)
            b=a/(1.+.30*change+.16*jump)
            c=b/(1.+.72*change+.25*jump)
            f=data[task]
            f[0]+=a;f[1]+=b;f[2]+=c;f[3]+=b*min(1.5,.071*lag)
            if lag<=5:f[4]+=c
            if lag>=18:f[5]+=b
            f[6]=max(f[6],1./(1.+.17*(change+jump)))
            full+=a;close+=b;similar+=c;seen+=1
        for i,f in enumerate(data):
            f[0]/=full;f[1]/=close;f[2]/=similar;f[3]/=close
            f[4]/=similar;f[5]/=close;f[7]=min(1.5,self.usage[i]*25./(t+24.))
        x[1088:1184].reshape(12,8)[:]=data
        x[1376:1384]=(min(1.,full*.09),min(1.,close*.42),min(1.,similar*.88),min(1.,seen*.05),*(n>0 for n in self.usage[7:9]),*(n>0 for n in self.usage[10:]))
        s,q=self.p;k=self.k;moves=k.moves
        own=paths(k,s);ally=paths(k,q);stay=paths(k,moves[q][q%4])
        d1,d3,d7=(paths(k,self.poses[max(0,t-u)])for u in (1,3,7))
        held=self.hold[1]
        for j,c in enumerate(cells[:12]):
            if c<0:continue
            step=ally.get(c,FAR);d=step.d
            if d>=90:continue
            delta1=d1[c].d-d;delta3=d3[c].d-d;delta7=d7[c].d-d
            b=own[c];y=moves[q][step.first];block=y//4
            item=self.stock.get(c)
            x[1184+j*16:1200+j*16]=(delta1,delta3/3.,delta7/7.,held!=0 and delta1>=1,
                held!=0 and delta3>=min(3,held),held!=0 and delta7>=min(7,held),stay[c].d<d,d==1,
                block==s//4,block==moves[s][b.first]//4,min(1.,self.visited[c]*.33),min(1.,d*.075),
                max(-1.6,min(1.6,.13*(d-b.d))),d<=held+1,item==3,item==5)
            if j<6:
                x[1384+j*4:1388+j*4]=(held>0 and delta1>0,held>=2 and delta3>=2,
                    moves[y][paths(k,y)[c].first]//4==s//4,delta3>0 and d<b.d and held>0)
        return x,h,cells,r,v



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
    trip.last=a.macro(trip.policy,cfg[1])
    return trip.last


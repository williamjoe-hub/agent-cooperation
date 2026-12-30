"""Station queries for a team policy conditioned on simultaneous travel options."""
from helm30 import Pilot as Base,paths,FAR
import numpy as np
_CAP={v:max(-1.4,min(1.4,v*.128)) for v in range(-500,501)}

class Pilot(Base):
    place=0
    def observe(self,z,t):
        if self.p and z[3-self.i]!=self.h[1]:
            b=self.p[1]
            self.place=b//4+self.dirs[b%4]
        super().observe(z,t)
    def fields(self):
        base,h,dest=self.features(False)
        x=np.empty(896,dtype='f')
        x[:640]=base[:640]
        x[146]=0
        query=np.zeros((16,64),dtype='f')
        k=self.k;cap=_CAP
        s,q=self.p;u,v=self.h;peer=q//4;me=s//4
        ob=k.moves[q][q%4]//4
        busy=sum(n<=20 for n in self.timer)
        need=sum(max(0,n-20) for n in self.timer);low=min(self.timer)
        us=paths(k,s);ally=paths(k,q)
        det=paths(k,s,peer);rev=paths(k,q,me)
        food,bowl,p1,p2,serve=self.cells[:5]
        for a,c in enumerate(dest):
            r=query[a]
            if c<0 or h[a]<-40:
                if a in(13,14):r[41+a]=1
                continue
            end,d,fi=us[c]
            ei,di,_=ally[c]
            ur=paths(k,end);vr=paths(k,ei)
            step=k.moves[s][fi]//4
            detour=det.get(c,FAR).d;reverse=rev.get(c,FAR).d
            kind=self.kind[c];handed=self.deg[c];item=self.stock.get(c,0)
            r[:24]=(1,cap[d-5],cap[di-5],cap[d-di],d==1,d<=3,d>=9,d>=14,
                di==1,di<d,fi==5,step==ob,step==peer,end//4==peer,ei//4==me,
                cap[detour-d],detour==90,cap[reverse-di],reverse==90,
                handed*.25,handed==1,self.deg[step]*.25,c==self.location,c==self.place)
            r[24:37]=(a==0 or item==3,a==1 or item==5,a==4 or item==9,
                kind==6 and u!=1,kind==6 and u==1,kind==6 and handed>=2,kind in(3,4),
                fi<4 and fi==q%4,cap[ur[food].d-vr[food].d],cap[ur[bowl].d-vr[bowl].d],
                cap[ur[serve].d-vr[serve].d],cap[d+ur[food].d-us[food].d],cap[d+ur[bowl].d-us[bowl].d])
            for j,p in enumerate((p1,p2)):
                n=self.timer[j];e=ur[p].d;l=vr[p].d
                b=37+j*8
                r[b:b+8]=(cap[e-5],cap[l-5],cap[d+e-di-l],cap[us[p].d-d-e],
                           cap[us[p].d-d-l],cap[d+e-n-1],cap[di+l-n-1],n<=20 and d+e<=n+1)
            if kind in(3,4):
                n=self.timer[kind-3];slack=n+1-d if n<=20 else 0
                r[55:]=(n==21,n==22,n<=20,cap[slack],
                    cap[self.t+d+max(0,slack)+ur[serve].d-400],
                    u==v,v==5 and u==3,v==3 and u==5,cap[max(d,n+1)-max(di,n+1)]if n<=20 else cap[d-di])
            else:
                r[55:]=(u==3,u==5,v==3,v==5,busy==1,u==v,need==1,low<=9,item==0 and kind==6 and u==3)
        x[640:]=query[:,(12,15,16,17,18,23,32,33,34,38,46,39,47,41,49,59)].ravel()
        return x,h,dest,query
    def macro(self,p,mix=1):
        if self.option<0:
            x,h,cells,r=self.fields()
            A,a,B,b,C,c=p
            y=np.tanh(np.tanh(x@A+a)@B+b)@C+c
            logits=h+y[:16]+.22*(r@y[32:])
            best=int(logits.argmax())
            if mix and (self.stagnant>=3 and self.stagnant%4==3 or self.dry>=29 and self.dry%5==0):
                logits[best]-=100
                alt=int(logits.argmax())
                if h[alt]>-40:best=alt
            self.option=best;self.goal=cells[best];self.began=self.t
        if self.option==13:return 4
        if self.option==14:return self.aside()
        return self.steer(self.goal,paths(self.k,self.p[0]),paths(self.k,self.p[0],self.p[1]//4))


from dynamics import encode
from helm30 import weights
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


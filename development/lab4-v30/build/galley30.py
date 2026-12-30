"""Evaluate feed and delivery assignments under six assumptions about the other cook.

The estimated times are features. The trained controller resolves conflicts and
the timing of walking, waiting, restocking, serving, and turning at a bottleneck.
"""
from wake30 import Pilot as Observer
from helm30 import paths,weights,FAR
from dynamics import encode
import numpy as np
_D={i:min(96,max(0,i))/64. for i in range(-300,701)}
_G={i:min(24,max(-24,i))/16. for i in range(-900,901)}
class Pilot(Observer):
    def chef(self,x,j,p,pot,dest):
        k=self.k;s=self.p[j];h=self.h[j];o,b=self.cells[:2];v=self.cells[4]
        start=paths(k,s);depart=0;current=start
        if h==9:depart=start[v].d;current=paths(k,start[v].end)
        goal=current[pot];rack=paths(k,goal.end)
        onion=paths(k,current[o].end)
        first=current[o].d+onion[pot].d
        nextdish=current[b].d+paths(k,current[b].end)[pot].d
        loop=rack[o].d+paths(k,rack[o].end)[pot].d
        bowl=rack[b].d+paths(k,rack[b].end)[pot].d
        low=high=loop
        firstjob=slot=other=0;plate=1
        spare=sh=0
        for n,c in enumerate(dest[5:12],5):
            if c<0:continue
            kind=self.stock.get(c)
            if kind==3:
                a=current[c].d+paths(k,current[c].end)[pot].d
                d=rack[c].d+paths(k,rack[c].end)[pot].d
                if a<first:first,firstjob=a,n
                if d<low:high,other,low,slot=low,slot,d,n
                elif d<high:high,other=d,n
                sh+=1
            if kind==5:
                a=current[c].d+paths(k,current[c].end)[pot].d
                if a<nextdish:nextdish,plate=a,n
                else:spare+=1
                bowl=min(bowl,rack[c].d+paths(k,rack[c].end)[pot].d)
        if h==3:first=goal.d;firstjob=p+2;nextdish+=24
        if h==5:nextdish=goal.d;plate=p+2;first+=18
        if h==9:plate=4
        v1=high if slot and slot==firstjob else low
        v2=high if slot and slot!=firstjob and other!=firstjob else loop
        direct=depart+first
        ordinary=direct+v1+v2
        feed=[0,direct,direct+v1,ordinary]
        move=[plate]+[4 if h==9 else firstjob]*3
        shelf=extra=0
        if h!=5:
            atO=current if h==3 else onion
            pickup=0 if h==3 else current[o].d
            via=target=best=second=at=0
            for n,c in enumerate(dest[5:9],5):
                if c<0 or c in self.stock:continue
                turn=paths(k,atO[c].end)[o]
                back=paths(k,turn.end)
                fetch=rack[c].d+paths(k,rack[c].end)[pot].d
                a=depart+pickup+atO[c].d+turn.d+back[pot].d+fetch
                gain=feed[2]-a
                if gain>via:via,target=gain,n
                d=onion[c].d+paths(k,onion[c].end)[o].d+fetch-loop
                if d<best:second,best,at=best,d,n
                elif d<second:second=d
                if h==3 and a<feed[2]:shelf=n
                if h==3 and a+v1<ordinary:extra+=1
            if via>0:
                feed[2]-=via
                feed[3]=min(ordinary,feed[2]+min(loop,v1)+(second if at==target else best))
                if h==3:move[2]=move[3]=target
                elif h==1:move[2]=move[3]=0
        dish=[depart+nextdish]+[a+bowl for a in feed[1:]]
        goalid=v if h==9 else pot if h in (5,3) else o
        plain=start[goalid].d
        obstacle=paths(k,s,self.p[j^1]//4).get(goalid,FAR).d
        avoid=12 if obstacle>=90 else min(12,max(0,obstacle-plain))
        t=self.t
        late=slow=0
        if j:
            late=min(36,max(0,t-24-self.count[j][2]*23)//5)+min(12,max(0,t-self.since[j][2]-35)//5)
            slow=min(46,max(0,t-45-self.count[j][4]*61)//4)
            if h==3:late//=3
            if h==5:slow//=3
        tray=rack[v].d
        for i in range(4):
            x[i*4:i*4+4]=(_D[feed[i]],_D[dish[i]],move[i]>=5,_G[t+feed[i]+21+tray-400])
        x[16:32]=(_D[loop],_D[bowl],_D[goal.d],_D[tray],_G[ordinary-feed[3]],_G[avoid],
            _D[late],_D[slow],_G[low-loop],_G[high-loop],_G[v1-loop],shelf>0,sh*.25,spare*.25,_D[depart],extra*.25)
        return feed,dish,move,tray,avoid,late,slow
    def features2(self):
        x,h,cells,r,v=super().features2()
        info=np.zeros(1920,'f');info[:1408]=x
        dt=400-self.t
        for p,pot in enumerate(self.cells[2:4]):
            f=info[1408+256*p:1664+256*p]
            a,b,m,ta,oa,_,_=self.chef(f,0,p,pot,cells)
            u,y,w,tb,ob,late,slow=self.chef(f[32:64],1,p,pot,cells)
            timer=self.timer[p];need=max(0,timer-20)
            best=[999]*6;rows=[0]*6
            for i in range(need+1):
                j=need-i
                ready=max(a[i],u[j])+20 if need else timer+1
                reserve=max(a[i],u[j]+(late if j else 0))+20 if need else timer+1
                blocked=max(a[i]+(oa if i else 0),u[j]+(ob if j else 0))+20 if need else timer+1
                for c in range(2):
                    plate=y[j]if c else b[i];tray=tb if c else ta
                    done=max(ready,plate)+tray
                    adjusted=max(reserve,plate+(slow if c else 0))+tray
                    idx=2*i+c;l=64+idx*12
                    f[l:l+12]=(1,_D[done],_D[adjusted],_G[ready-plate],_G[a[i]-u[j]],_G[dt-done],
                        _G[dt-adjusted],_G[adjusted-done],done<=dt,adjusted<=dt,_D[plate],_D[ready])
                    costs=done,adjusted,999 if j else done,999 if c else done,999 if j or c else done,max(blocked,plate+(ob if c else oa))+tray
                    for k,price in enumerate(costs):
                        if price<best[k]:best[k]=price;rows[k]=idx
            for k,idx in enumerate(rows):
                i,c=divmod(idx,2);j=need-i
                own=-1 if c and not i else m[i]
                ally=-1 if not c and not j else w[j]
                l=160+16*k
                f[l:l+16]=(_D[best[k]],_G[best[k]-best[0]],_G[dt-best[k]],i*.33,j*.33,c,i==0,j==0,
                          c and not i,not c and not j,own==0,own==1,own==p+2,own>=5,ally==0,ally==1)
        return info,h,cells,r,v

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


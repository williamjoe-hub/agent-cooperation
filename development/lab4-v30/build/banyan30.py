"""Counter-specific supply and collection schedules learned across separated kitchens."""
from functools import lru_cache
from pathlib import Path
import numpy as np
from option25 import paths,FAR
from dynamics import encode
from track25 import Track,override

@lru_cache(8)
def weights(key):
    with np.load(Path(__file__).parent/('banyan30_'+key+'.npz'),allow_pickle=False)as data:
        return tuple(data[c]for c in 'AaBbCc')
@lru_cache(32)
def shelves(k):
    cells=sorted(k.bridge,key=lambda y:(min(k.link[a,y]for a in k.onions),-k.link[k.plates[0],y],y))
    return cells,{c:j for j,c in enumerate(cells)},sorted(set(k.counters)-set(cells))

_M={1:0,3:1,5:2,9:3}
_N=tuple(min(1.5,j*.082)for j in range(612))
_C={v:max(-1.5,min(1.5,.124*v))for v in range(-465,465)}
class Relay:
    def __init__(self,k,i):
        self.k=k;self.i=i
        self.cells,self.slot,self.private=shelves(k)
        self.delta=(-k.w,k.w,1,-1)
        self.previous=None
        self.still=[0,0];self.hold=[0,0];self.quiet=[0,0]
        self.count=[[0]*8 for j in range(2)]
        self.since=[[0]*8 for j in range(2)]
        self.pots=[[0]*4 for j in range(2)]
        self.recent=[[0,0]for j in range(2)]
        self.place=[0,0];self.back=[0,0];self.prior=[-1,-1]
        self.when=[[0]*4 for j in range(7)]
        self.use=[[0]*4 for j in range(7)]
        self.arrival=[0]*7;self.visit=[0]*7;self.motion=[0]*7;self.risk=[0]*7
        self.dry=self.stagnant=0
        self.log=[];self.option=-1;self.began=-1;self.goal=-1;self.last=4
    def observe(self,z,t):
        k=self.k;i=self.i
        self.t=t
        if self.previous is not None:
            old=self.previous
            self.dry+=1
            timers=list(old[4])
            for j in (i,1-i):
                who=i^j
                a,b=old[who],z[who];u,v=old[who+2],z[who+2]
                x,y=a//4,b//4
                self.quiet[j]+=1
                if u!=v:
                    c=x+self.delta[a%4]
                    if c in k.onions:code=0
                    elif c in k.plates:code=1
                    elif c in k.goals:code=4
                    elif c in k.pots:
                        p=k.pots.index(c)
                        if u==3:
                            code=2;timers[p]-=1
                            if timers[p]==20:self.count[j][7]+=1;self.since[j][7]=t
                            self.pots[j][p]+=1
                        else:
                            code=3;timers[p]=23;self.pots[j][p+2]+=1
                    else:code=6 if u==1 else 5
                    if 2<=code<=4:self.dry=0
                    self.count[j][code]+=1;self.since[j][code]=t
                    if code==6 and v!=9:
                        r=int(v==5)
                        self.count[j][r]+=1;self.since[j][r]=t
                    self.place[j]=c;self.quiet[j]=0
                    if c in self.slot:
                        w=self.slot[c];r=2*j+int(code==6)
                        self.use[w][r]+=1;self.when[w][r]=t
                        self.arrival[w]=0 if code==6 else t
                    self.recent[j]=[code+1,self.recent[j][0]]
                    self.option=-1
                if x!=y:
                    self.back[j]+=self.prior[j]==y
                    self.prior[j]=x;self.still[j]=0
                else:self.still[j]+=1
                self.hold[j]=self.hold[j]+1 if u==v else 0
                if not j:self.stagnant=self.stagnant+1 if a==b and u==v else 0
                else:
                    b0=5 if u!=v else 4 if a==b else b%4+6*(x==y)
                    self.log=[b0]+self.log[:5]
            q=paths(k,z[1-i])
            for a,c in enumerate(self.cells):
                d=q[c].d;e=self.risk[a]
                if e>0:
                    v=self.motion[a]
                    self.motion[a]=max(-9,min(9,v-(v>0)+(v<0)+3*((e>d)-(e<d))))
                self.visit[a]+=d<=2;self.risk[a]=d
            if self.last>=4 or t-self.began>=6 or self.option==13:self.option=-1
        self.previous=z
    def fields(self):
        k=self.k;i=self.i;z=self.previous;t=self.t
        s,q,u,v=z[i],z[1-i],z[2+i],z[3-i]
        timer=z[4];stock=dict(z[5]);n=len(self.cells)
        f=k.onions[0];b=k.plates[0];goal=k.goals[0];p1,p2=k.pots
        supply=s in k.feed
        src,rcv,sh,rh=(s,q,u,v)if supply else(q,s,v,u)
        own=paths(k,s);other=paths(k,q)
        source=paths(k,src);receiver=paths(k,rcv)
        h=np.full(16,-80.,'f');dest=[-1]*16
        x=np.zeros(896,'f');query=np.zeros((16,64),'f')
        eta=400-t
        low=min(timer);high=max(timer)
        need=sum(max(0,a-20)for a in timer);busy=sum(a<=20 for a in timer)
        items=[stock.get(c,0)for c in self.cells]
        onions=items.count(3);dishes=items.count(5);empty=items.count(0);soup=items.count(9)
        available=onions+(rh==3)+(sh==3);plates=dishes+(rh==5)+(sh==5)
        missing=need-available
        close=min(a-20 if a>20 else 4 for a in timer)
        suggest=busy+(close<=available)
        urge=low<=13 and plates==0
        om=min(source[o].d for o in k.onions);bm=source[b].d
        x[:8]=(supply,i,t*.0025,_N[eta],eta<28,eta<46,eta<60,eta<91)
        x[8+_M[u]]=x[12+_M[v]]=1
        x[16:32]=(n*.15,onions*.34,dishes*.46,empty*.16,available*.23,plates*.45,busy*.5,need*.18,
            _C[missing],close*.25,suggest*.45,urge,_N[om],_N[bm],_N[receiver[goal].d],soup>0)
        for j,c in enumerate(k.pots):
            r=x[32+24*j:56+24*j];value=timer[j];d=receiver[c].d;tail=paths(k,receiver[c].end)[goal].d
            r[:12]=(_N[d],_N[tail],_N[value],_C[value+1-d],value>20,value==0,value<=d,value==low,
                self.pots[1-int(supply)][j]*.045,self.pots[1-int(supply)][j+2]*.10,
                value<=20 and value+1<=d,_C[eta-d-tail])
            r[12+min(11,value//3 if value<=20 else value-13)]=1
        for j in (0,1):
            r=x[80+40*j:120+40*j]
            r[:4]=(_N[self.hold[j]],_N[self.still[j]],_N[self.quiet[j]],_N[self.back[j]])
            for a in range(8):
                r[4+a]=min(1.5,self.count[j][a]*.052)
                r[12+a]=min(1.5,(t-self.since[j][a])*.04)
                r[20+a]=self.recent[j][0]==a+1;r[28+a]=self.recent[j][1]==a+1
            r[36:40]=(self.still[j]>=6,self.hold[j]>=14,self.quiet[j]>=28,self.hold[j]>=47)
        head=0
        for j,c in enumerate(self.cells):
            item=items[j];d=own[c].d;e=other[c].d
            a,r=(d,e)if supply else(e,d)
            fr=paths(k,source[c].end);to=paths(k,receiver[c].end)
            food=min(fr[o].d for o in k.onions);bowl=fr[b].d
            p=to[p1].d;l=to[p2].d
            w=query[j]
            w[:24]=(1,_N[d],_N[e],_C[d-e],j*.164,d==1,e==1,d<=2,_N[food],_N[bowl],_N[p],_N[l],
                _C[r+p-timer[0]],_C[r+l-timer[1]],_N[to[goal].d],_N[r],item==0,item==3,item==5,item==9,
                self.place[0]==c,self.place[1]==c,self.motion[j]*.11,min(1.5,self.visit[j]*3./(t+8.)))
            w[24:32]=(head>0,_C[r-a],0 if not item else min(1.5,(t-self.arrival[j])*.053),v==1,v==3,v==5,v==9,supply)
            for y in range(4):
                w[32+y]=min(1.5,self.use[j][y]*.17)
                w[36+y]=min(1.5,(t-self.when[j][y])*.04)
            meal=put=500
            for j0,pot in enumerate(k.pots):
                dn=to[pot].d;val=timer[j0];walk=r+dn
                finish=max(walk,val+1)+paths(k,to[pot].end)[goal].d
                if val<=20:meal=min(meal,finish)
                else:put=min(put,walk)
                w[40+4*j0:44+4*j0]=(val<=20,_C[walk-receiver[pot].d],_C[eta-finish],_N[max(0,val+1-walk)])
            w[48:64]=(_N[put],_N[meal],busy>0,dishes>0,plates>0,_N[a+food],_N[a+bowl],_N[r+min(p,l)],u==1,u==3,u==5,
                d==e,d<=e,self.dry>22,self.stagnant>4,t<22)
            x[160+64*j:224+64*j]=w
            dest[j]=c
            if supply:
                if u!=1 and not item:
                    travel=min(22,meal)if u==5 else min(20,put)
                    h[j]=.9-.14*d-.054*travel-.065*food
                elif u==1 and item and (not empty or dishes>=2 or self.dry>26):
                    h[j]=(-2.7 if empty else -.4)-.19*d-.7*(c==self.place[0])
            elif u==1:
                if item==9:h[j]=3.-.2*d
                if item==3 and need:h[j]=.74-.194*put-.65*urge
                if item==5 and busy:h[j]=1.05-.136*meal+.57*(low<=7)
                if not item and v in (3,5):h[j]=-1.4-.14*d-.27*e+(.75 if e<=2 else 0.)
            elif not item and u!=9:h[j]=(-.65 if u==5 and not busy or u==3 and busy==2 else -3.1)-.14*d
            head+=item!=0
        dest[7:12]=f,b,p1,p2,goal
        if len(k.onions)==2:dest[14]=k.onions[1]
        drop=pick=200
        for c in self.private:
            if c not in own:continue
            d=own[c].d;item=stock.get(c)
            if item and u==1 and ((not supply and (item==9 or item==5 and busy or item==3 and need)) or (supply and empty and item!=9)):
                l=d+4*(c==self.place[0])
                if l<pick:pick=l;dest[15]=c
            elif not item and u not in (1,9)and d<drop:drop=d;dest[12]=c
        if supply and u==1:
            want=(.6 if missing>0 else -.35)+min(0,2-onions)*.46-urge
            h[7]=want-.095*source[f].d
            if dest[14]>=0:h[14]=want-.095*source[dest[14]].d
            h[8]=(.9 if suggest>plates else -1.7)+.56*urge-.09*bm-.7*dishes
            if plates>=2:h[8]-=3
        elif not supply:
            for j,pot in enumerate(k.pots):
                d=receiver[pot].d;r=timer[j];finish=paths(k,receiver[pot].end)[goal].d
                if u==3 and r>20:h[9+j]=1.1-.155*d-.56*(r-21)-.08*finish
                if u==5 and r<=20:h[9+j]=2.3-.13*(max(d,r+1)+finish)
            if u==9:h[11]=3.5
        if dest[12]>=0:h[12]=(-.8 if not empty or not supply and (u==3 and not need or u==5 and not busy)else -3.7)-.14*drop
        if dest[15]>=0:h[15]=(-.7 if supply else .1)-.18*pick
        h[13]=-8. if u==9 else -.99 if not supply and u==1 else -2.95
        for a in range(7,16):
            r=query[a];c=dest[a]
            r[:7]=(1,_N[own.get(c,FAR).d if c>=0 else 0],supply,u==1,u==3,u==5,u==9)
            r[8+a]=1;r[24:28]=(busy*.5,urge,available*.2,plates*.5)
        x[608:616]=(_N[self.dry],_N[self.stagnant],empty==0,onions==0,dishes==0,missing>0,low<=7,_N[drop])
        for a,c in enumerate(dest):
            r=x[624+12*a:636+12*a]
            r[0]=h[a]>-40;r[1]=max(-1.,h[a]*.4)
            if c<0:continue
            d=own.get(c,FAR).d
            r[2:]=(_N[d],d==1,d<=3,c==self.place[0],c==self.place[1],stock.get(c)==3,stock.get(c)==5,stock.get(c)==9,c==p1,c==p2)
        for a,v0 in enumerate(self.log):x[816+10*a+v0]=1
        x[876+q%4]=x[880+s%4]=1
        return x,h,dest,query
    def act(self,params,mix=1):
        z=self.previous;i=self.i;k=self.k;t=self.t
        if self.option<0:
            x,h,dest,r=self.fields()
            A,a,B,b,C,c=params
            y=np.tanh(np.tanh(x@A+a)@B+b)@C+c
            logp=y[96:128].reshape(4,8)
            p=np.exp(logp-logp.max(1,keepdims=True))
            u,v,g,s=p/p.sum(1,keepdims=True)
            signal=g[0]+g[1]+g[2]+.36*g[3]-.31*g[5]-.55*g[6]-g[7]
            f=np.full(16,s[1]+s[4]-s[0]-s[3],'f')
            f[:7]=u[:7]+.41*v[:7]-.16
            y[:16]+=f*y[128:144]+signal*y[144:]
            logits=y[:16]+h+.22*(r@y[32:96])
            best=int(logits.argmax())
            if mix and (self.stagnant>=4 and self.stagnant%5==4 or self.dry>=44 and self.dry%9==0):
                logits[best]-=100
                alt=int(logits.argmax())
                if h[alt]>-40:best=alt
            self.option=best;self.began=t;self.goal=dest[best]
        c=self.goal
        if c<0 or self.option==13:return 4
        action=paths(k,z[i]).get(c,FAR).first
        if action!=5:return action
        u=z[2+i]
        if c in k.pots:
            left=z[4][k.pots.index(c)]
            if u==5 and left or u==3 and left<=20:return 4
        if c in k.counters and (c in dict(z[5]))==(u!=1):
            q=z[1-i]
            return 5 if i==1 and q//4+self.delta[q%4]==c else 4
        return action


def choose(e,o,old,load,version,prior,config):
    k=e.k;t=int(o['step'])
    if not k.bridge or len(k.bridge)>7 or len(k.pots)!=2 or len(k.plates)!=1 or len(k.goals)!=1 or not 1<=len(k.onions)<=2:
        return prior(e,o,old,load,version)
    z=encode(k,o);side=int(z[e.role]in k.feed)
    if side not in config:return prior(e,o,old,load,version)
    name,mix,delay=config[side]
    if not hasattr(e,'relay30'):e.relay30=Relay(k,e.role)
    actor=e.relay30
    actor.observe(z,t)
    previous=prior(e,o,old,load,version)
    bay=getattr(e,'bay26',None)
    if e.active or bay is None or not hasattr(bay,'policy') or t<delay:
        actor.last=previous
        return previous
    u=actor.act(weights(name),mix)
    if u!=previous:
        bay.pick=-1
        previous=e.track25.sent(e,override(e,u),7)
    actor.last=previous
    return previous


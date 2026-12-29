"""Offline alternative using inverse action costs to identify loading and plate styles."""
import math
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent/'release'))
from service_graph26 import task,attempt,Member
from aisle_guard26 import escape,opening,critical,inner
from clock25 import plan
from connected26 import Watch,intervene,prior
from work13 import area
from dynamics import encode
from district25 import speed
MODE=0
STYLES=tuple((fill,lead,True,False,10)for fill in (0,2,5)for lead in (42,5,11,20,-2,-1))

class Forecast(Watch):
    def __init__(self):
        super().__init__()
        self.loss=[0.] * len(STYLES)
        self.forever=[0.] * len(STYLES)
        self.targeting=None
        self.expected=0
        self.quiet=0.
        self.acted=0.
        self.stream=0
        self.outbound=0
    def update(self,k,z,i):
        old=self.prev
        super().update(k,z,i)
        if old is None:return
        q,v=old[1-i],old[3-i]
        h=old[2+i]
        u,w=z[1-i],z[3-i]
        if q//4==u//4 and v==w and q==u:
            self.quiet+=1
            return
        self.acted+=1
        # Compare movement with all equally short routes to the same station.
        penalties={}
        for m,style in enumerate(STYLES):
            c=task(k,q,v,h,old[4],old[5],style)
            if c not in penalties:
                if c is None:cost=1.
                else:
                    d=k.dist[c]
                    if w!=v:
                        cost=0. if d[q]==1 else 2.
                    elif d[u]<d[q]:
                        cost=0. if k.first[c][q]==(u%4) else .125
                    elif d[u]==d[q]:
                        cost=.28
                    else:cost=.85
                penalties[c]=cost
            loss=penalties[c]
            self.loss[m]=.982*self.loss[m]+loss
            self.forever[m]+=loss
        if old[2+i]==1 and z[2+i]==5 and old[3-i]==5:self.stream=self.t
        if self.choice and old[3-i]==1 and z[3-i]==3 and min(old[4])<=15:
            self.outbound+=1
    def beliefs(self):
        default=super().beliefs()
        if len(default)==2:return default
        prior=default[0][0];pct=prior[-1];shelf=prior[2]
        if self.t<22:return default
        def soft(x):
            fill,lead,shelf,frozen,pace=x
            return .8*(lead!=-2 and lead!=42)+.45*(fill!=5)+1.1*(lead==-2)
        rank=sorted((self.loss[n]+.15*self.forever[n]+soft(style),style)for n,style in enumerate(STYLES))
        f,l,*_=rank[0][1]
        if f==0 and self.fill<3:f=prior[0]
        if self.plate<2 and self.choice<=2:l=prior[1]
        alt=next(style for _,style in rank if style[1]!=l and style[0]!=f)
        p=round((self.acted+8)*10/(self.acted+self.quiet+10))
        if MODE in (2,3,6):pct=min(10,max(4,round(.55*p+.45*pct)))
        if MODE in (1,3,5):
            return (((f,l,shelf,False,pct),.57),(default[1][0],.24),(prior,.19))
        return (((f,l,shelf,False,pct),.54),
               ((alt[0],alt[1],shelf,default[1][0][3],max(3,pct-2)),.26),
               ((prior[0],prior[1],shelf,False,min(10,pct+1)),.20))

def choose(e,o,old,solver=plan):
    k=e.k;where=area(k)
    if where<0:return old(e,o)
    if not hasattr(e,'cadence26'):e.cadence26=Forecast()
    r=e.cadence26;i=e.role;z=encode(k,o);h=o['remaining']
    r.update(k,z,i)
    a=None;active=False
    if where==3:
        active=critical(k)
        if r.dry>=11 or r.clash>=2 or r.count>=3:
            a=inner(k,z,i,r)
            if a is not None:r.route.clear()
        if a is None and active and (not r.available()or min(r.fail)<.10*r.t):
            a=opening(k,z,i,r,h,solver)
    if a is None and r.available():
        if where==1:
            a=escape(k,z,i,r,h,False)
            if a is None:a=attempt(k,z,i,r,h)
        elif MODE>=4 or where==0 and MODE in (1,3):
            a=escape(k,z,i,r,h)
            if a is None:a=attempt(k,z,i,r,h)
        elif where in (0,2,3):a=intervene(k,z,i,r,h)
    return r.send(e,o,prior if active else old,a)


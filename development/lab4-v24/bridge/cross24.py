"""Projected ingredient queues, counter costs, and cook progress for relay kitchens."""
from functools import lru_cache
from ferrymodel import routes
class Relay:
    def __init__(self):
        self.prev=None
        self.hand=self.quiet=0
        self.reserved=-1
    def act(self,k,z,i,t,f,reg=0):
        if self.prev is not None:
            self.hand=self.hand+1 if z[2+i]==self.prev[2+i]else 0
            self.quiet=self.quiet+1 if z[2:]==self.prev[2:]else 0
        self.prev=z
        if z[i]in k.feed:return self.send(k,z,i,t,f,reg)
        return self.collect(k,z,i,t,f)

    def send(self,k,z,i,t,f,reg):
        s,q,h,v,ts,items=z[i],z[1-i],z[2+i],z[3-i],z[4],z[5]
        o,b,g=k.onions[0],k.plates[0],k.goals[0]
        d,kf,D=k.dist,k.first,k.link
        total,assets,hand=routes(k)
        stock=dict(items)
        countO=(v==3)+sum(a==3 and c in k.bridge for c,a in items)
        countB=(v==5)+sum(a==5 and c in k.bridge for c,a in items)
        u,w=ts;open_=max(0,u-20),max(0,w-20)
        need=sum(open_);hot=(u<=20)+(w<=20)
        credit=6-need+countO-3*countB
        shorttime=t>=360 and hot>countB
        threshold=int(f[0]+.5)
        urge=hot>countB and (min(ts)<=f[1] or shorttime)
        due=credit>=threshold or urge
        if h==1:
            bowl=due and (hot>countB or credit>=5)
            if need==0 and countB<hot:bowl=True
            if v==5 and self.quiet>=12 and need>countO and hot==0:bowl=False
            act=kf[b if bowl else o][s]
            if not bowl and act==5 and (countO>=int(f[2]+.5)or need<=countO and v!=5):return 4
            return act
        if h==3 and (countO>=int(f[2]+.5)or need<=countO and v not in(5,9)) and self.hand<16:return 4
        if h==5 and hot==0 and self.hand<int(f[3]+.5)and not shorttime:return 4
        nextB=h==3 and (credit+1>=threshold or (hot>countB and min(ts)<=f[1]+5))
        src=b if nextB else o
        remaining=list(open_)
        if h==3:
            for n in range(countO+1):
                target=min((j for j in (0,1)if remaining[j]),default=-1,
                           key=lambda j:f[4]*(remaining[j]-1)+f[5]*total[k.pots[j]]+f[19]*d[k.pots[j]][q])
                if target<0:
                    target=0 if u<w else 1
                    break
                if n<countO:remaining[target]-=1
        else:
            target=min((0,1),key=lambda j:ts[j]+f[4]*.5*open_[j]+.1*D[k.pots[j],g])
        p=k.pots[target]
        tag=12+target if h==5 else 6+3*target+(2 if nextB else int(countO>0))
        best=1.e8;slot=None
        for j,c in enumerate(k.bridge):
            if c in stock:continue
            ds=d[c][s];dq=d[c][q];after=D[c,p];ret=D[c,src]
            if not reg:
                value=abs(j-f[tag])+f[14]*dq+f[15]*ds+f[16]*ret+f[17]*after+f[18]*abs(ds-dq)
            else:
                approach=D[g,c]if v in (5,9)else dq
                idx=10 if h==5 else 6
                value=f[idx]*ds+f[idx+1]*ret+f[idx+2]*after+f[idx+3]*approach
                value+=f[14]*max(ds,dq)+f[15]*abs(ds-dq)+f[16]*max(ds+ret,dq+after)+f[17]*D[c,g]+f[18]*max(ret,after)
            if value<best:best=value;slot=c
        return kf[slot][s]if slot is not None else 4

    def collect(self,k,z,i,t,f):
        s,q,h,v,ts,items=z[i],z[1-i],z[2+i],z[3-i],z[4],z[5]
        o,b,g=k.onions[0],k.plates[0],k.goals[0]
        d,kf,D=k.dist,k.first,k.link
        total,assets,hand=routes(k)
        raw=max(ts)>20;hot=min(ts)<=20
        if h==9:return kf[g][s]
        stock=dict(items)
        target=None;best=1.e8
        if h in(3,5):
            for j,(p,u)in enumerate(zip(k.pots,ts)):
                if (h==3)!=(u>20):continue
                if h==3:value=d[p][s]+f[0]*(u-21)+f[1]*total[p]+f[2]*assets[p]+f[3]*(j!=self.reserved)
                else:value=max(d[p][s],u+1)+f[4]*D[p,g]+f[5]*u
                if value<best:best=value;target=p
            if target is None:target=min((c for c in hand if c not in stock),key=lambda c:d[c][s],default=None)
            return kf[target][s]if target is not None else 4
        free=[c for c in k.bridge if c not in stock]
        forecast=min(free,key=lambda c:d[c][q]+f[11]*k.relay[c],default=None)
        loose=[c for c,a in items if c in k.bridge]
        on=any(stock[c]==3 for c in loose);plate=any(stock[c]==5 for c in loose)
        candidates=[(c,a,0)for c,a in items if s in d[c]]
        if v in(3,5)and forecast is not None:candidates.append((forecast,v,d[forecast][q]+1-i))
        for c,a,ready in candidates:
            if a==9:return kf[c][s]
            if a==3 and not raw or a==5 and not hot:continue
            dist=max(d[c][s],ready)
            for j,(p,u)in enumerate(zip(k.pots,ts)):
                if (u>20)!=(a==3):continue
                to=D[c,p]
                if a==3:
                    value=dist+f[6]*to+f[0]*(u-21)+f[1]*total[p]+f[2]*assets[p]
                    if hot and plate:value+=f[12]
                else:
                    value=max(dist+to,u+1)+f[4]*D[p,g]+f[5]*u+f[7]
                    if t>=365:value-=28
                    if raw and on:value+=f[8]*max(0,u+1-dist-to)
                if ready:value+=f[9]
                if c in k.bridge:value+=f[10]*D[c,g]
                if value<best:best=value;target=c;self.reserved=j
        if target is not None:return kf[target][s]
        if loose and self.quiet>=f[13] and (not raw or len(loose)>=2 and not hot):
            return kf[min(loose,key=lambda c:d[c][s])][s]
        src=b if not raw or hot and min(ts)<=f[14]and v!=3 else o
        if not free:return 4
        c=min(free,key=lambda c:D[src,c]+f[15]*d[c][s]+f[16]*d[c][q]+f[17]*k.relay[c]+f[18]*D[c,g])
        return kf[c][s]if kf[c][s]!=5 else 4


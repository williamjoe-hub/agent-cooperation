"""Public U-shaped kitchen counter relay trial."""
from robust import STATIC,WANDER
def match(k):
    return k.w==9 and k.onions==(9,) and k.plates==(61,) and k.pots==(6,32) and k.goals==(17,)
def propose(actor,z,remaining,a,mode):
    k,i=actor.k,actor.i
    if not match(k) or remaining<=35:return a
    j=1-i
    s,q,h,g,ts,items=z[i],z[j],z[i+2],z[j+2],z[4],dict(z[5])
    x=s//4%9;y=s//4//9;X=q//4%9;Y=q//4//9
    if not hasattr(actor,'seenMore'):
        actor.seenMore=None; actor.useMore=0;actor.failMore=0; actor.stallMore=0
    old=actor.seenMore
    actor.seenMore=z
    if old:
        actor.stallMore=actor.stallMore+1 if old[i]//4==s//4 else 0
        if old[2+j]==1 and g==3 and X==4:actor.useMore+=1
        if old[2+j]==1 and g==3 and X<3:actor.failMore+=1
    if actor.acc<6 or actor.stallMore>=3:return a
    if actor.acc>20 and min(actor.scores)<.15*actor.acc:return a
    relay=[30,39,21,12] if mode in ('push','max','quota') else [39,30,21,12]
    stocked=[c for c in relay if items.get(c)==3]
    if x>2 or h not in (1,3) or max(ts)<=20:return a
    if min(ts)<=10 and g!=5 and actor.useMore<1:return a
    quota=2 if mode!='max' else 3
    if mode=='quota' and actor.useMore>0:quota=3
    if mode=='quota' and actor.failMore>1 and not actor.useMore:return a
    needed=sum(max(0,t-20)for t in ts)-(g==3)
    if len(stocked)>=min(quota,needed):return a
    if h==1:
        if mode=='light' or (X<3 and Y<y and g==1):return a
        goal=9
    else:
        if y>=5:return a
        goal=next((c for c in relay if c not in items),None)
        if goal is None:return a
    b=k.first[goal][s]
    if b<4 and k.moves[s][b]//4==q//4:
        d=k.detour(s,q//4,goal)
        return d if d>=0 else a
    return b
def wrap(old,mode):
    def choose(self,z,r):
        a=old(self,z,r)
        if mode in ('full','safe','timid'):
            import cache9
            b=cache9.choose(self,z,r,a,mode=='safe')
            if mode=='timid' and (self.acc<9 or min(self.scores)<.14*self.acc):b=a
        elif mode in ('west','one','central','guard'):
            import supply9
            b=supply9.propose(self,z,r,mode)
            if b is None or mode=='guard' and (self.acc<14 or min(self.scores)<.20*self.acc):b=a
        else:b=propose(self,z,r,a,mode)
        if b!=a:
            self.uses9=getattr(self,'uses9',0)+1
            self.generic.last=self.last=b
        return b
    return choose




"""Handling starvation of the delivery stage when both cooks keep adding onions."""
from functools import lru_cache
from robust import journeys
from cross import retreat

def wrap(old,mode):
    def alt(self,z,remaining):
        a=old(self,z,remaining)
        if mode=='complex':
            import serve9
            b=serve9.limited(self,z,remaining,a)
        elif mode in ('prod','strict','open'):
            import serve9
            params={'prod':(), 'strict':(.04,.32), 'open':(1,.27)}
            b=serve9.propose(self,z,remaining,a,*params[mode])
        else:b=propose(self,z,remaining,a,mode)
        if b!=a:
            self.uses9=getattr(self,'uses9',0)+1
            self.generic.last=self.last=b
        return b
    return alt

@lru_cache(256)
def safe(k):
    return not k.bridge and not k.feed and all(len(k.dist[c])==len(k.moves) for c in k.pots+k.plates+k.onions+k.goals+k.counters)

def route(k,state,i,ts,loose,limit=2):
    s=state[i];q=state[1-i];h=state[i+2];mate=state[3-i]
    eta=min(ts)
    act=[(p,t) for p,t in zip(k.pots,ts) if t<=20]
    supplies=k.plates+tuple(c for c,v in loose if v==5)
    serve=k.goals
    if not act and h!=9:return None
    now=journeys(k,s,-1)
    if h==9:targets=[(g,0) for g in k.goals]
    elif h==5:targets=[(p,t) for p,t in act]
    elif h==3:
        targets=[(p,0) for p,t in zip(k.pots,ts) if t>20]
        if min((k.dist[p][s] for p,t in targets),default=99)>limit:
            targets += [(b,0) for b in k.counters if b not in dict(loose)]
    else:
        targets=[(c,0) for c in supplies]
        targets.extend((c,0) for c,v in loose if v==9)
    def cost(face,c,t,dt):
        if h==9:return dt
        if h==5:return max(t+1,dt)+min(k.dist[x][face] for x in serve)
        if h==3:return dt+min(k.dist[x][face] for x in supplies)+(0 if c in k.pots else 1.5)
        if dict(loose).get(c)==9:return dt-30
        return min(max(t+1,dt+k.dist[p][face])+.15*min(k.link[p,x] for x in serve) for p,t in act)+dt*.05
    normal=min(((cost(face,c,t,len(path)),len(path),path,c) for c,t in targets for face,path in now.get(c,())),default=None)
    if not normal:return None
    value,_,path,c=normal
    return c,path

def propose(actor,z,remaining,a,mode):
    k,i=actor.k,actor.i
    if not actor.unseen or not safe(k):return a
    j=1-i;s,q,h,g,ts,loose=z[i],z[j],z[2+i],z[2+j],z[4],z[5]
    t=400-remaining
    if not hasattr(actor,'alive9'):
        actor.alive9=0;actor.tracking9=False;actor.drought9=0;actor.noplate9=0;actor.last9=None;actor.stuck9=0
    last=actor.last9
    actor.last9=z
    actor.pending9=getattr(actor,'pending9',0)+(1 if last and last[2+j]==3 and g==1 else 2 if last and last[2+j]==9 and g==1 else 0)
    actor.wait9=getattr(actor,'wait9',0)+1 if last and last[2+j]==g else 0
    actor.drought9+=1
    actor.cold9=getattr(actor,'cold9',0)+1 if last and last[2:]==z[2:] else 0
    actor.jam9=getattr(actor,'jam9',0)+1 if last and all(last[m]//4==z[m]//4 for m in (0,1)) else 0
    if last:
        if any(last[m]==9 and z[m]==1 for m in (2,3)):
            actor.drought9=0
            actor.tracking9=False
        actor.stuck9=actor.stuck9+1 if last[i]//4==s//4 else 0
    if min(ts)==0:actor.alive9+=1
    else:actor.alive9=0
    actor.noplate9=actor.noplate9+1 if min(ts)<=20 and g not in (5,9) else 0
    if min(ts)>20 and h!=9:actor.tracking9=False
    alt=actor.generic
    if h==9 and not actor.tracking9:return a
    if h!=9:
        if actor.acc<10 or min(actor.scores)<.15*actor.acc:return a
        if mode in ('signal','intent','swap','yield','fit','fit2'):
            high=min(actor.scores)>=.31*actor.acc and alt.error>.27 and alt.n>=25
            if mode=='signal':trigger=high and actor.wait9>=18 and actor.alive9>=1
            elif mode=='intent':trigger=high and actor.wait9>=24 and actor.noplate9>=7
            elif mode in ('swap','fit','fit2'):trigger=high and ((actor.cold9>=8 and actor.alive9>=6) or (actor.wait9>=25 and actor.noplate9>=8))
            else:trigger=high and actor.cold9>=12 and actor.alive9>=1
            if mode=='fit' and actor.pending9>=.05*alt.n:trigger=False
            if mode=='fit2' and (actor.pending9>=.04*alt.n or alt.error<=.32):trigger=False
            if actor.tracking9 and actor.until9<=t:actor.tracking9=False
            if trigger and not actor.tracking9:
                if getattr(actor,'until9',-19)+10>t:return a
                actor.until9=t+6
        elif mode in ('smart','rush','hot','soft'):
            high=min(actor.scores)>=.38*actor.acc and alt.error>.31 and alt.n>=30
            trigger=high and (actor.jam9>=3 or actor.cold9>=12) and actor.alive9>=3
            if mode=='soft' and not high:return a
            if mode=='rush':trigger=high and actor.noplate9>=10
            if mode=='hot':trigger=high and (actor.jam9>=2 or actor.cold9>=9) and actor.noplate9>=7
        elif mode=='delay':trigger=actor.drought9>=70 and actor.alive9>=22
        elif mode=='jam':trigger=(actor.jam9>=3 or actor.cold9>=12) and actor.alive9>=3
        elif mode=='early':trigger=actor.noplate9>=8
        elif mode=='late':trigger=actor.alive9>=13 and g not in (5,9)
        elif mode=='need':trigger=actor.noplate9>=16 and actor.drought9>=32
        elif mode=='solo':trigger=actor.alive9>=10 and actor.drought9>=48
        else:trigger=actor.noplate9>=16
        if trigger:actor.tracking9=True
    if not actor.tracking9:return a
    if h not in (5,9) and g in (5,9) and max(ts)>20:
        actor.tracking9=False;return a
    result=route(k,z,i,ts,loose)
    if result is None:return a
    c,path=result
    b=path[0]
    if b==5 and h==5 and c in k.pots and ts[k.pots.index(c)]:return 4
    if mode in ('signal','intent','swap','yield','fit','fit2') and h==9:return a
    if b<4 and k.moves[s][b]//4==q//4:
        d=k.detour(s,q//4,c)
        if d>=0:return d
        if mode in ('signal','intent','swap','yield','fit','fit2'):return a if actor.stuck9>=2 else b
        if actor.stuck9>=3:return retreat(k,s,q//4)
        if mode in ('delay','jam','smart','soft','hot'):return b
        return a
    return b







"""Estimate the teammate's time to a plate and plan shared service around that job."""
from functools import lru_cache
from core import PROFILES
from dynamics import step
from cross import serve,retreat
from robust import Planner

@lru_cache(65536)
def anticipate(k,z,j,model):
    s,q,h,g,ts,loose=z[j],z[1-j],z[j+2],z[3-j],z[4],z[5]
    d=k.dist
    need=[p for p,t in zip(k.pots,ts) if t>20]
    busy=[p for p,t in zip(k.pots,ts) if t<=20]
    time=dict(zip(k.pots,ts))
    threshold,bias,progress=PROFILES[model]
    if h==9:dest=min(k.goals,key=lambda c:d[c][s])
    elif h==3 and need:dest=min(need,key=lambda p:d[p][s]+progress*(time[p]-21)+bias*k.pot_cost[p])
    elif h==5 and busy:
        dest=min(busy,key=lambda p:max(time[p]+1,d[p][s])+.1*time[p])
        if time[dest] and k.first[dest][s]==5:return 4
    elif h==5 or h==3 and g not in (1,5):
        dest=min((c for c in k.counters if c not in dict(loose)),key=lambda c:d[c][s],default=None)
    elif h==3:
        dest=min(busy,key=lambda p:time[p]+.5*d[p][s])
        if d[dest][s]<=3:return 4
    else:
        dest=None
        has=int(g==5)
        cand=[]
        if len(busy)>has:
            eta=min(ts)
            p=k.pots[ts.index(eta)]
            for c in k.plates+tuple(c for c,v in loose if v==5):
                for order,pose in enumerate((q,s)):
                    if not order and g!=1:continue
                    dt=d[c][pose]+k.link[c,p]
                    if eta==0 or not need or threshold>=0 and eta<=dt+threshold:cand.append((dt,order,c))
            if cand:
                _,us,c=min(cand)
                if us:dest=c
                elif len(busy)>1 and not has and max(ts)<=7:
                    dest=min((v for v in cand if v[1]),default=(0,0,None))[2]
        if dest is None and (need or has or cand):
            dest=min(k.onions+tuple(c for c,v in loose if v==3),key=lambda c:d[c][s]+.45*min(k.link[c,p] for p in need or busy),default=None)
    return k.first[dest][s] if dest is not None else 4

class Anticipated(Planner):
    @staticmethod
    def walk(k, i, style, stage, state, g, limit):
        path=[];count=0;j=1-i
        blocked=None
        policy=k.first[g] if g is not None else None
        if stage and g in k.pots and state[i+2]==5:
            policy=serve(k,g,state[i],state[4][k.pots.index(g)])
        for t in range(limit):
            s,q=state[i],state[j]
            a=policy[s] if policy is not None else 4
            b=anticipate(k,state,j,style)
            nex=k.moves[q][b]//4
            if a<4:
                if blocked is not None:
                    alt=k.detour(s,blocked,g)
                    if alt>=0:a=alt
                if k.moves[s][a]//4==nex or (nex==s//4 and k.moves[s][a]//4==q//4):
                    alt=k.detour(s,nex if nex!=s//4 else q//4,g)
                    if alt>=0:
                        a=alt
                        blocked=nex if nex!=s//4 else q//4
                    elif nex in (q//4,s//4):a=retreat(k,s,q//4)
                    else:a=4
            path.append((state,a))
            nxt,r=step(k,state,*((b,a) if i else (a,b)))
            count+=r
            changed=nxt[i+2]!=state[i+2]
            state=nxt
            if changed:break
        return state,count,path

@lru_cache(4096)
def plan8(k,i,z,model,h):
    actor=Anticipated(0,i)
    actor.style=model
    actor.k=k
    actor.horizon=66;actor.beam=6;actor.cost=.027;actor.terminal=.82;actor.preference=.003;actor.stage=True
    return actor.search(z,h)

def propose(actor,z,remaining):
    alt=actor.generic
    if alt.n<12 or min(actor.scores)<.17*max(actor.acc,1):return None
    i=actor.i
    j=1-i
    k=actor.k
    p=getattr(actor,'chosen8',[])
    if not p or (p[-1][0]!=z and (p[-1][0][i]!=z[i] or p[-1][0][2:]!=z[2:] or k.moves[z[i]][p[-1][1]]//4==z[j]//4)):
        p=list(reversed(plan8(k,i,z,actor.service_model,min(remaining,67))))
        actor.chosen8=p
    if p and alt.wait<24:return p.pop()[1]
    return None

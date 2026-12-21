"""Plan against an inferred assignment of the plate duty and the pot."""
from robust import Planner, STATIC
from functools import lru_cache
from cross import retreat,serve
from dynamics import step

@lru_cache(65536)
def target(k,z,j,m):
    q=z[j]; s=z[1-j]; v=z[2+j]; h=z[3-j]; ts=z[4]
    d=k.dist;link=k.link
    if v==9:return min(k.goals,key=lambda c:d[c][q])
    if v==3:
        if max(ts)>20:
            return min((p for p,t in zip(k.pots,ts) if t>20),key=lambda p:d[p][q]+(7 if m%2 else 4)*(ts[k.pots.index(p)]-21)+(1.5 if m%2 else .4)*k.pot_cost[p])
        return None
    if v==5:
        if min(ts)<=20:
            return min((p for p,t in zip(k.pots,ts) if t<=20),key=lambda p:max(d[p][q],ts[k.pots.index(p)]+1)+.12*ts[k.pots.index(p)])
        return None
    if min(ts)<=20 and h!=5:
        p=k.pots[ts.index(min(ts))]
        eta,b=min((d[b][q]+link[b,p],b) for b in k.plates+tuple(c for c,l in z[5] if l==5))
        if (max(ts)<=20 or min(ts)<=eta+(0,5,20,-8)[m//2]) and (max(ts)<=20 or h!=1 or min(d[a][s]+link[a,p] for a in k.plates)+int(j==0)>=eta):
            return b
    if max(ts)>20 or h==5:
        return min(k.onions+tuple(c for c,l in z[5] if l==3),key=lambda p:d[p][q])
    return None

def forecast(k,z,j,m):
    c=target(k,z,j,m)
    return k.first[c][z[j]] if c is not None else 4

class Traffic(Planner):
    @staticmethod
    def walk(k,i,style,stage,state,g,limit):
        path=[];count=0
        j=1-i
        block=None
        policy=k.first[g] if g is not None else None
        if stage and g in k.pots and state[i+2]==5:
            policy=serve(k,g,state[i],state[4][k.pots.index(g)])
        stalled=0
        for t in range(limit):
            s=state[i];q=state[j]
            a=policy[s] if policy is not None else 4
            b=forecast(k,state,j,style)
            if a<4:
                if block is not None:
                    det=k.detour(s,block,g)
                    if det>=0:a=det
                nxt=k.moves[s][a]//4
                nxtq=k.moves[q][b]//4
                if nxt==nxtq or (nxt==q//4 and nxtq==s//4):
                    tile=q//4 if nxt==q//4 else nxtq
                    other=k.detour(s,tile,g)
                    if other>=0:
                        a=other;block=tile
                    elif nxt==q//4:
                        a=retreat(k,s,tile)
                    else:a=4
            path.append((state,a))
            nxt,r=step(k,state,*((b,a) if i else (a,b)))
            count+=r
            changed=nxt[i+2]!=state[i+2]
            stalled=stalled+1 if nxt[i]==state[i] else 0
            state=nxt
            if changed or (stalled>=3 and not (g in k.pots and state[i+2]==5 and min(state[4])<=20)):break
        return state,count,path

@lru_cache(2048)
def plan(k,z,i,style,n):
    p=Traffic(0,i)
    p.k=k;p.horizon=65;p.beam=8;p.stage=True;p.style=style;p.cost=.025
    return p.search(z,n)
def action(a,z,remaining,mode):
    alt=a.generic;k=a.k;i=a.i;j=1-i
    if k.bridge or alt.mode>=STATIC or alt.error>.37:return None
    last=getattr(a,'model_seen',None)
    if last is None:a.model_scores=[0.0]*8;a.model_weight=0;a.model_plan=[]
    elif remaining+1==a.model_time:
        for m,b in enumerate(a.model_pred):
            v,_=step(k,last,*((b,a.last) if i else (a.last,b)))
            a.model_scores[m]=.99*a.model_scores[m]+(v[j]!=z[j] or v[j+2]!=z[j+2])
        a.model_weight=.99*a.model_weight+1
    a.model_seen=z;a.model_time=remaining
    a.model_pred=[forecast(k,z,j,m) for m in range(8)]
    m=min(range(8),key=a.model_scores.__getitem__)
    if a.model_weight<7 or min(a.model_scores)>a.model_weight*(alt.error+(.08 if mode=='flow' else -.02)):return None
    if not a.model_plan or a.model_plan[-1][0]!=z:
        a.model_plan=list(reversed(plan(k,z,i,m,min(66,remaining))))
    if a.model_plan:return a.model_plan.pop()[1]


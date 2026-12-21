"""Alternative plans for uncertain, moving partners."""
from collab8 import anticipate
import robust
from robust import Planner, _view, Controller
from functools import lru_cache
from dynamics import step, decode
from cross import serve,retreat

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

def tactic(actor,z,remaining,mode):
    if mode>=40:
        import stock8
        return stock8.choose(actor,z,remaining,mode)
    alt=actor.generic
    if alt.n<12:return None
    k=actor.k;i=actor.i;j=1-i
    model=actor.coop[0]
    rate=min(actor.scores)/max(actor.acc,1)
    if rate<.17:return None
    if mode in (10,11,20,21,22,23,24,25,30,31,32):
        if 20<=mode<26:model=mode-20
        if mode in (30,31,32):
            forecasts=getattr(actor,'fcst',None)
            if forecasts is None:
                forecasts=actor.fcst=[0.0]*6
                actor.frame8=None
            if actor.frame8 is not None:
                prev=actor.frame8
                for j8 in range(6):
                    b=anticipate(k,prev,j,j8)
                    new,_=step(k,prev,*((b,actor.last) if i else (actor.last,b)))
                    forecasts[j8]=.983*forecasts[j8]+int(new[j]!=z[j] or new[2+j]!=z[2+j])
            actor.frame8=z
            model=min(range(6),key=lambda c:forecasts[c]-.24*(c==model))
            if mode==31 and alt.error<.24:return None
            if mode==32 and alt.error<.30:return None
        if mode==11 and alt.error<.29:return None
        p=getattr(actor,'chosen8',[])
        if not p or (p[-1][0]!=z and (p[-1][0][i]!=z[i] or p[-1][0][2:]!=z[2:] or k.moves[z[i]][p[-1][1]]//4==z[j]//4)):
            p=list(reversed(plan8(k,i,z,model,min(remaining,67))))
            actor.chosen8=p
        if p and alt.wait<24:return p.pop()[1]
    if mode in (12,13,14,15):
        if mode==12 and alt.error<.285:return None
        if mode==13 and alt.error<.18:return None
        if mode==14 and (alt.error<.29 or alt.changes>.095*alt.n):return None
        if mode==15 and (alt.error<.21 or not actor.special):return None
        s=z[i];q=z[j];h=z[2+i];cell=q//4
        p=getattr(actor,'unilateral',[])
        if not p or p[-1][0]!=(s,h,z[4],z[5]):
            path=robust.alone(k,cell,(s,h,z[4],z[5]),min(remaining,110))
            if not path:return None
            actor.unilateral=p=[]
            u=z
            for a in path[:30]:
                p.append(((u[i],u[i+2],u[4],u[5]),a))
                u,_=step(k,u,*((4,a) if i else (a,4)))
            p.reverse()
        a=p.pop()[1]
        if k.moves[s][a]//4==cell:
            p.clear()
            return None
        return a
    return None

"""Replan joint work after a deviation; penalize predicted partner disagreement."""
from team import _choices,_progress,_deadline
from functools import lru_cache
from dynamics import step
from service8 import anticipate
from robust import intent
from cross import predict

@lru_cache(32768)
def match(k,i,z,act,profile):
    j=1-i
    b=anticipate(k,z,j,profile) if profile<6 else predict(k,z,j,profile-6) if profile<9 else intent(k,z,j,profile-9)
    moved,_=step(k,z,*act)
    if b==act[j]:return moved,0
    actual,_=step(k,z,*((b,act[1]) if i else (act[0],b)))
    return moved, (1 if actual[j]//4!=moved[j]//4 else 2 if actual[j+2]!=moved[j+2] else .5 if actual[j]!=moved[j] else 0)
@lru_cache(16384)
def plans(k,i,state,profile):
    out=[]
    for child,delivered,moves in _choices(k,state):
        z=state
        cost=0
        for action in moves:
            if len(moves)>24:break
            z,loss=match(k,i,z,action,profile)
            cost+=loss
        else:
            out.append((child,delivered,moves,cost))
    return out

@lru_cache(8192)
def allocate(k,i,state,profile,option,h,width,penalty):
    # Plan to a sequence of joint interactions with one-sided timing commitments.
    fringe=[(state,0,0,(),0)]
    best=-1e8; answer=()
    seen={state:0}
    coeff=3.6
    for depth in range(20):
        ranked={}
        for z,t,r,old,err in fringe:
            for child,n,moves,mistakes in plans(k,i,z,profile):
                eta=t+len(moves)
                delivered=r+n
                cost=err+mistakes*penalty
                merit=delivered*32-eta-cost
                gain=merit+coeff*_progress(k,child,option)
                if eta>=h:
                    gain-=.3*(eta-h)
                    if gain>best:best=gain;answer=old or moves
                elif seen.get(child,-1e8)<merit:
                    seen[child]=merit
                    ranked[child]=(gain,(child,eta,delivered,old or moves,cost))
        if not ranked:break
        fringe=[p[1] for p in sorted(ranked.values(),key=lambda p:-p[0])[:width]]
    return answer

def act(a,z,rem,mode):
    g=a.generic
    if g.n<12 or min(a.scores)<.16*max(1,a.acc):return None
    k=a.k;i=a.i;j=1-i
    if not hasattr(a,'models9'):
        a.models9=[0]*6
    if getattr(a,'last9',None):
        for p in range(6):
            v=a.last9;b=anticipate(k,v,j,p)
            nxt,_=step(k,v,*((b,a.last) if i else (a.last,b)))
            a.models9[p]=.985*a.models9[p]+int(z[j]!=nxt[j] or z[2+j]!=nxt[2+j])
    a.last9=z
    profile=min(range(6),key=a.models9.__getitem__)
    if mode==22:
        if g.error<.225 or min(a.scores)<.23*a.acc or g.n<23:return None
        mode=10
    if mode>=10:
        from commute9 import guide
        return guide(a,z,rem,mode,profile)
    q=getattr(a,'seq9',[])
    if q:
        u,plans=q[-1]
        if z[i]!=u[i] or z[2:]!=u[2:] or k.moves[z[i]][plans[i]]//4==z[j]//4:q.clear()
    if not q:
        count=[0,1,2,3,4,5][mode]
        moves=allocate(k,i,z,profile,g.option,min(max(rem,24),55),5,[0,.7,2.,4.,0.,1.25][count])
        v=z
        for m in moves[:7]:
            q.append((v,m))
            v,_=step(k,v,*m)
        q.reverse()
        a.seq9=q
    if q and g.wait<17:return q.pop()[1][i]
    return None

def policy(a,z,rem,mode,original):
    if not a.k.ring:return original(a,z,rem)
    if a.generic.n>=12:
        action=act(a,z,rem,mode)
    else:action=None
    if action is None:return original(a,z,rem)
    g=a.generic
    g.observe(z)
    i=a.i;j=1-i
    if a.prev is not None:
        a.acc=.992*a.acc+1
        for m in range(3):
            b=predict(a.k,a.prev,j,m)
            u,_=step(a.k,a.prev,*((b,a.last) if i else (a.last,b)))
            a.scores[m]=.992*a.scores[m]+int(u[j]!=z[j] or u[j+2]!=z[j+2])
    a.prev=z
    a.last=g.last=action
    g.plan.clear();g.solo.clear()
    a.reference.prev=None;a.reference.plan.clear();a.bridge.clear()
    a.take9=getattr(a,'take9',0)+1
    return action


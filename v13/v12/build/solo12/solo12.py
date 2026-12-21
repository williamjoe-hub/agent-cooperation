"""Independent plan for a teammate with few successful interactions."""
from robust import alone
from dynamics import step
from cross import predict

def record(a,z,move):
    g=a.generic
    g.observe(z)
    i=a.i;j=1-i;k=a.k
    if a.prev is not None:
        a.acc=.992*a.acc+1
        for m in range(3):
            b=predict(k,a.prev,j,m)
            u,_=step(k,a.prev,*((b,a.last) if i else (a.last,b)))
            a.scores[m]=.992*a.scores[m]+int(z[j]!=u[j] or z[j+2]!=u[j+2])
    a.prev=z
    a.last=g.last=move
    g.plan.clear();g.solo.clear();a.bridge.clear()
    a.reference.prev=None;a.reference.plan.clear()
    if hasattr(a,'chosen8'):a.chosen8.clear()
    return move

def apply(a,z,h,mode):
    if mode==12:
        from passive12 import propose
        return propose(a,z,h)
    k,i=a.k,a.i
    if k.bridge or k.ring or k.feed or len(k.pots)!=2:return None
    j=1-i
    old=getattr(a,'old12',None)
    if old is None:
        a.t12=a.events12=a.moves12=a.stationary12=a.idle12=a.held12=a.failed12=0
        a.pl12=[]
    else:
        a.t12=.985*a.t12+1
        a.events12=.985*a.events12+int(z[j+2]!=old[j+2])
        a.moves12=.985*a.moves12+int(z[j]//4!=old[j]//4)
        a.stationary12=a.stationary12+1 if z[j]//4==old[j]//4 else 0
        a.idle12=a.idle12+1 if z[j+2]==old[j+2] else 0
        a.held12=a.held12+1 if z[i]//4==old[i]//4 else 0
        a.failed12=a.failed12+1 if z[i]==old[i] and z[2:]==old[2:] else 0
    a.old12=z
    if a.t12<10:return None
    rare=a.events12/a.t12
    low=a.moves12/a.t12
    weak=rare<.045 and min(a.scores)>.18*max(1,a.acc)
    poor=weak or a.stationary12>=9 and a.idle12>=10
    if mode==2:poor=poor or a.idle12>=18 and rare<.12
    if mode==3:poor=poor or rare<.10 and min(a.scores)>.29*max(1,a.acc)
    if mode==4:poor=poor or low<.28 or a.idle12>=13
    if mode==5:poor=poor or rare<.08 and min(a.scores)>.29*max(1,a.acc)
    if mode==6:poor=a.idle12>=23 and (rare<.05 or a.stationary12>=15) or a.t12>=25 and rare<.042 and min(a.scores)>.32*a.acc
    if mode==7:poor=a.idle12>=19 and (rare<.09 or a.stationary12>=13) or a.t12>=20 and rare<.069 and min(a.scores)>.32*a.acc
    if mode==8:poor=a.idle12>=18 and (rare<.1 or a.stationary12>=13) or a.t12>=20 and rare<.09 and min(a.scores)>.31*a.acc
    if not poor:
        a.pl12.clear()
        return None
    s,q=z[i],z[j]
    block=q//4 if a.stationary12>=2 or a.held12>=1 or mode>=5 else -1
    key=(s,z[2+i],z[4],z[5])
    plan=a.pl12
    if plan and plan[-1][0]!=key:plan.clear()
    if not plan:
        moves=alone(k,block,key,min(h,145))
        u=z
        for move in moves[:30]:
            plan.append(((u[i],u[2+i],u[4],u[5]),move))
            if k.moves[u[i]][move]//4==q//4:break
            u,_=step(k,u,*((4,move) if i else(move,4)))
        plan.reverse()
    if not plan:return None
    move=plan.pop()[1]
    if k.moves[s][move]//4==q//4:plan.clear()
    return record(a,z,move)




"""Recover when long ring routes have broken down."""
from robust import alone
from dynamics import step

def recover(a,z,h,prior,mode=10):
    k,i=a.k,a.i
    if not a.unseen or not k.ring or k.bridge:
        return prior(a,z,h)
    if not hasattr(a,'oldring'):
        a.oldring=z
        a.waitring=a.dryring=a.nearring=a.handring=0
        a.passring=False
        a.pathring=[]
    j=1-i
    old,a.oldring=a.oldring,z
    a.waitring=0 if old[4]!=z[4] else a.waitring+1
    a.nearring=0 if z[j]//4!=old[j]//4 else a.nearring+1
    a.handring=0 if old[j+2]!=z[j+2] else a.handring+1
    if old[j+2]==3 and z[j+2]==1 and old[4]!=z[4] or old[j+2]==5 and z[j+2]==9:
        a.passring=False
        a.pathring.clear()
        a.dryring=0
    a.dryring+=1
    trigger=a.waitring>=28
    if mode==10:trigger|=a.handring>=26 or a.dryring>=52
    if mode==11:trigger=a.waitring>=34 or a.handring>=38
    if mode==12:trigger|=a.handring>=37 or (a.nearring>=6 and a.waitring>=20)
    if mode==13:trigger|=a.handring>=26 or a.dryring>=52
    if trigger:a.passring=True
    if not a.passring or h<=12:return prior(a,z,h)
    key=z[i],z[2+i],z[4],z[5]
    block=z[j]//4
    plan=a.pathring
    if plan and plan[-1][0]!=key:plan.clear()
    if not plan:
        moves=alone(k,block,key,min(h,155))
        if not moves:
            if mode==13:moves=alone(k,-1,key,min(h,155))
            if not moves:
                a.passring=False
                a.waitring=a.dryring=a.handring=0
                return prior(a,z,h)
        u=z
        for b in moves:
            plan.append(((u[i],u[i+2],u[4],u[5]),b))
            if k.moves[u[i]][b]//4==block:break
            u,_=step(k,u,*((4,b)if i else(b,4)))
        plan.reverse()
    b=plan.pop()[1]
    if k.moves[z[i]][b]//4==block:
        plan.clear()
        return prior(a,z,h)
    a.reset_motion()
    a.last=a.generic.last=b
    return b

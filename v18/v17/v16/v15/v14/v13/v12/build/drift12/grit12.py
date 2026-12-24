"""Independent supply route when a circular kitchen has stopped loading."""
from robust import alone
from dynamics import step

def policy(a,z,h,prior,mode=1):
    k,i=a.k,a.i
    if not k.ring or k.bridge:return prior(a,z,h)
    j=1-i
    if not hasattr(a,'wait12'):
        a.wait12=0;a.solo12=[];a.active12=False;a.prev12=z
    old=a.prev12;a.prev12=z
    changed=old[4]!=z[4]
    if old[3-i]!=z[3-i]:
        if mode in (1,2) or (old[3-i]==3 and changed) or old[3-i]==5 and z[3-i]==9:
            a.active12=False;a.solo12.clear()
    if changed or old[3-i]!=z[3-i] and mode in (1,2):a.wait12=0
    else:a.wait12+=1
    if a.wait12>=(28 if mode in (1,3) else 43):a.active12=True
    if not a.active12 or h<=12:return prior(a,z,h)
    obs=(z[i],z[2+i],z[4],z[5])
    if a.solo12 and a.solo12[-1][0]!=obs:a.solo12.clear()
    if not a.solo12:
        path=alone(k,z[j]//4,obs,min(h,155))
        if not path:
            a.active12=False;a.wait12=0
            return prior(a,z,h)
        u=z
        for move in path:
            a.solo12.append(((u[i],u[i+2],u[4],u[5]),move))
            u,_=step(k,u,*((4,move) if i else (move,4)))
        a.solo12.reverse()
    move=a.solo12.pop()[1]
    if k.moves[z[i]][move]//4==z[j]//4:
        a.solo12.clear()
        return prior(a,z,h)
    a.reset_motion()
    a.last=a.generic.last=move
    return move


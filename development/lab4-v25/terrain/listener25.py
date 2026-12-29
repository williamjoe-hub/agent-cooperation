"""Plan a short interaction and preserve it through harmless variation in the partner's route."""
from dynamics import encode
from work13 import area
from grain25 import Learner,COUNT
from weather25 import joint,predict
import clock25
MODE=0

def sequence(k,z,i,style,r,moves,span):
    r.plan=[]
    hand=z[2+i]
    for t,a in enumerate(moves[:span]):
        prev=z
        z,orders=joint(k,z,i,a,predict(k,z,1-i,style))
        r.plan.append((prev,a,z[2+i]))
        if z[2+i]!=hand:break
    r.plan.reverse()

def next_step(k,z,i,style,r):
    if not r.plan:return
    pred,a,h=r.plan[-1]
    if pred==z:
        r.plan.pop()
        return a
    if pred[i]!=z[i] or pred[2+i]!=z[2+i]:return
    q,s=z[1-i],z[i]
    if a<4:
        move=k.moves[s][a]//4
        if move==q//4 and (r.still or r.clash):return
        b=predict(k,z,1-i,style)
        if move==k.moves[q][b]//4:return
    elif a==5:
        end,_=joint(k,z,i,a,predict(k,z,1-i,style))
        if end[2+i]!=h:return
    if z[4]!=pred[4]:
        changed=any((t>20)!=(u>20)for t,u in zip(z[4],pred[4]))
        if changed and z[2+i]!=9:return
    r.plan.pop()
    return a

def attempt(k,z,i,r,h,mode):
    r.observe(k,z,i)
    if r.t<12:return
    if not r.accepted:
        if min(r.fail)<max(3,.119*r.t):return
        r.accepted=True
    elif min(r.fail)<.09*r.t:
        r.accepted=False
        r.plan.clear()
        return
    if r.count>=3 or r.clash>=2:
        r.plan.clear()
        r.avoid=3
        return
    if r.avoid>0:
        r.avoid-=1
        return
    if mode==5 and r.accuracy<.67:return
    if mode==6 and r.accuracy<.52:return
    style=r.style if mode==1 else r.model
    if mode==4 or r.still>=9 and r.peer_hand>10:style=COUNT
    a=next_step(k,z,i,style,r)
    if a is not None:return a
    if r.episode_count>=115:return
    r.episode_count+=1
    typ=(10,10,11,12,10,10,11,13,14)[mode]
    limit=clock25.CONFIG[typ][0]
    moves=clock25.plan(k,z,i,style,min(limit+1,h),typ)
    if not moves:
        r.avoid=3
        return
    sequence(k,z,i,style,r,moves,19)
    return r.plan.pop()[1]

def choose(e,o,old):
    k=e.k;i=e.role
    if area(k)<0:return old(e,o)
    if not hasattr(e,'listener25'):e.listener25=Learner()
    r=e.listener25
    a=attempt(k,encode(k,o),i,r,o['remaining'],MODE)
    return r.send(e,o,old,a)


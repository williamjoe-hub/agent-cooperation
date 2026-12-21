"""Map semantic workstation logits and free moves to a navigation policy."""
from chef14 import static,features
import numpy as np
def weights(w):
    a,b,c,d,e,f=np.split(w,[9216,9280,13376,13440,14464])
    return a.reshape(144,64),b,c.reshape(64,64),d,e.reshape(64,16),f
def score(k,z,i,r,t,net):
    x,_=features(k,z,i,r,t)
    w,b,v,d,c,f=net
    out=(np.maximum(np.maximum(x@w+b,0)@v+d,0)@c+f)[:14].copy()
    bias=[-3.4]*4+[-2.8,-100]
    s,q,h,g=z[i],z[1-i],z[2+i],z[3-i]
    ts=z[4];it=dict(z[5])
    lo=min(ts);need=sum(max(0,u-20)for u in ts);busy=sum(u<=20 for u in ts)
    a,b,goal,f0,shelves=static(k,s)
    for j,u in enumerate(k.moves[s][:4]):
        if u//4==q//4:bias[j]=-6
        if u//4==s//4:bias[j]=-100
    def closest(typ):
        return next((c for c in shelves if it.get(c)==typ),-1)
    targets=(a,b,goal,*k.pots,closest(3),closest(5),closest(None)if h in(3,5)else -1)
    actions=list(range(6))
    for j,u in enumerate(targets):
        move=4;value=-100.
        if u>=0:
            move=k.first[u][s]
            dist=k.dist[u][s]
            if j==2 and h==9:value=1
            if h==1:
                if j in (0,5) and (need or g==5):value=(0 if need else -1.2)+(.2 if j==5 else 0)
                if j in (1,6) and busy:value=(-3 if g==5 and busy==1 else .25 if lo<=dist+4 else -1.6)+(.25 if j==6 else 0)
            if j in (3,4):
                timer=ts[j-3]
                if h==3 and timer>20:value=-1.2*(timer-21)-.14*k.pot_cost[u]-.11*dist
                if h==3 and not need and timer==lo:
                    value=-1.5
                    if move==5:move=4
                if h==5 and timer<=20:
                    value=-.11*max(timer+1,dist)-.08*min(k.link[u,j]for j in k.goals)
                    if move==5 and timer:move=4
            if j==7 and h in (3,5)and len(it)<3:value=-4.7 if (need if h==3 else busy) else -1.2
            if move==5:value+=.85
            if k.moves[s][move]//4==q//4:value-=3
        actions.append(move);bias.append(value)
    out+=np.asarray(bias,np.float32)
    ans=np.full(6,-200.,dtype='f')
    for j,u in enumerate(actions):
        if out[j]>ans[u]:ans[u]=out[j]
    return ans


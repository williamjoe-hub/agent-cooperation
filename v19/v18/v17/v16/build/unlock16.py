"""Resolve repeated occupancies by searching for previously untried reachable states."""
from collections import deque
from robust import journeys,alone
from dynamics import step

def explore(r,k,z,i,style=0):
    s,q,x,y=z[i],z[1-i],z[i+2],z[3-i]
    block=q//4
    if min(r.idle,r.held)<11 or r.quiet<8:
        r.novel=None
        return
    if y==5 and min(z[4])<20 and r.idle<22:return
    if not getattr(r,'novel',None) or r.novel[0]!=block:
        paths=journeys(k,s,block)
        closed=any(not any(f in paths for f in sites)for sites in (k.pots,k.goals,k.onions,k.plates))
        r.novel=(block,closed,{},[])
    _,closed,seen,plan=r.novel
    if not closed:return
    seen[s,x,z[5]]=seen.get((s,x,z[5]),0)+1
    if plan:
        pose,hand,it,m=plan.pop()
        if (pose,hand,it)==(s,x,z[5]):return m
        plan.clear()
    waiting=deque([(s,x,z[5],())])
    checked={(s,x,z[5])}
    best=9999;pick=()
    while waiting and len(checked)<245:
        u,h,it,pre=waiting.popleft()
        if len(pre)>=8:continue
        for m,v in enumerate(k.moves[u][:6]):
            if v//4==block or m==4:continue
            ar=pre+((u,h,it,m),)
            a,b=h,it
            if m==5:
                obj=u//4+(-k.w,k.w,1,-1)[u%4]
                if obj in k.counters and len(it)>=5 and h!=1:continue
                if obj in k.pots and (h==3 and z[4][k.pots.index(obj)]>20 or h==5 and z[4][k.pots.index(obj)]==0) or obj in k.goals and h==9:
                    pick=ar
                    best=-9999
                    waiting.clear();break
                if h==9:continue
                w,_=step(k,(u,q,h,y,z[4],it),5,4)
                a,b=w[2],w[5]
                if a==h:continue
            state=v,a,b
            if state in checked:continue
            checked.add(state)
            waiting.append((v,a,b,ar))
            rep=seen.get(state,0)
            # An approach from the other side and a change of cargo are both
            # visible to a teammate stuck in its own local action cycle.
            d=abs(v//4%k.w-block%k.w)+abs(v//4//k.w-block//k.w)
            cost=rep*15+len(ar)*.95+len(b)*.42+(d>1)*.65+(h==a)*1.7
            if style:cost+=1.1*(a!=1)+.8*len(b)
            if cost<best:
                best=cost;pick=ar
    if pick:
        plan.extend(reversed(pick[1:]))
        return pick[0][3]


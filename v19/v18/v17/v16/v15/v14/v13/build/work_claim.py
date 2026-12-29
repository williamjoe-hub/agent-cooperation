"""Reserve the final onion slot, and vacate the shared stove only after serving."""
from work_invite import run,routes
from work_rescue import save_path
from robust import journeys
def keep(r,k,z,i,h,m):
    s,q,x,y,t,loose=z[i],z[1-i],z[i+2],z[3-i],z[4],dict(z[5])
    slack=sum(max(u-20,0)for u in t)
    if m>=138:
        if y==3 and not slack and (r.static>=4 or r.hand>=12) or y==3 and r.hand>=19 and r.static>=7:
            r.reserve=True
        if m in (140,141,143) and y==3 and r.hand>=10 and r.static>=3 and slack<=1:
            r.reserve=True
        if m in (142,143) and r.n>=24 and r.jobs[1]==0 and y==3 and r.events<=r.n*.115:
            r.reserve=True
        if not getattr(r,'reserve',False):return run(r,k,z,i,h,71)
        m=135 if m in (139,141,143)else 132
    if r.stack:
        v,d,a=r.stack[-1]
        if (v,d)==(s,x)and k.moves[s][a]//4!=q//4:
            r.stack.pop()
            return a
        r.stack.clear()
    weak=r.error()>.28 and (r.events<.15*r.n or r.n<40)
    if m in (131,132,133,135,136,137)and (weak or m in (132,135,137)):
        if min(t)<=20 and y!=5 and x!=9 and (slack<=1 or (m in (133,135,136) and slack<=2) or y==3 and slack==2):
            if x==3 and y==3 and slack<=1 and r.hand<20:
                table=[(len(p),p)for c in k.counters if c not in loose for face,p in journeys(k,s,q//4).get(c,()) if len(p)<=4]
                if table:
                    save_path(r,k,z,i,min(table)[1],4)
                    return r.stack.pop()[2]
            if x==1 and r.hand<24:
                return k.first[k.plates[0]][s]
            if x==5 and y==3 and slack<=1 and r.carry<19 and r.static<5:
                p=k.pots[t.index(min(t))]
                return k.first[p][s]if k.dist[p][s]>1 or min(t)==0 else 4
    if m in (131,132,133):return run(r,k,z,i,h,71)
    if x!=5 or min(t)!=0 or y!=3 or r.static<3 and not hasattr(r,'guard'):
        r.guard=None
        return run(r,k,z,i,h,71)
    p=k.pots[t.index(min(t))]
    if k.dist[p][s]==1:return 5
    if k.dist[p][q]<=2:
        if r.static<3 and not getattr(r,'guard',None):return
        spot=next(c for c,v in k.dist[p].items() if v==1)//4
        if q//4!=spot:return k.first[p][s]
        ways=[w//4 for w in k.moves[q][:4]if w//4!=spot]
        if not ways:return
        duration=65 if m in (130,134,135,136) else 110
        if not getattr(r,'guard',None):
            r.guard=r.n
            r.door=None
        swing=(r.n-r.guard)//duration
        pick=ways[(swing+int(m==134))%len(ways)]
        if s//4==pick:return k.first[p][s]
        free=routes(k,s,q//4)
        candidates=[path for v,path in free.items() if v//4==pick]
        if candidates:return min(candidates,key=len)[0]
    return run(r,k,z,i,h,71)

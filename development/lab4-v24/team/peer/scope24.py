"""On-policy partner prediction and event-level receding-horizon planning."""
from functools import lru_cache
from dynamics import encode,step
from work13 import area,enact
from cross import Cross,serve,retreat,potential
from beacon24 import Log
from aisle24 import action as recover
MODE=0

def nextacts(k,z,i,l):
    key=z
    found=l.memo.get(key)
    if found is not None:return found
    b=l.forecast(k,z,1-i)
    l.memo[key]=b
    return b

def rollout(k,z,i,l,c):
    key=z,c
    known=l.cache.get(key)
    if known is not None:return known
    path=[]
    j=1-i
    policy=k.first[c]
    ispot=c in k.pots
    if ispot:
        index=k.pots.index(c)
        if z[2+i]==5:policy=serve(k,c,z[i],z[4][index])
    stall=0
    last=-1
    hits=[]
    block=-1
    for t in range(23):
        s=z[i];q=z[j]
        a=policy[s]
        b=nextacts(k,z,i,l)
        if a<4:
            if block>=0 and block==q//4:
                det=k.detour(s,block,c)
                if det>=0:a=det
            u=k.moves[s][a]//4
            v=k.moves[q][b]//4
            if u==v or u==q//4 and v==s//4:
                retry=k.detour(s,q//4,c)
                if retry>=0 and k.moves[s][retry]//4!=v:
                    block=q//4
                    a=retry
                elif u==q//4:a=retreat(k,s,u)
                else:a=4
        path.append((z,a))
        new,r=step(k,z,*((b,a)if i else(a,b)))
        if r:hits.extend([t]*r)
        if new[i+2]!=z[i+2]:
            z=new
            break
        if ispot and z[i+2]==5 and new[4][index]>20 and z[4][index]<=20:
            z=new
            break
        if a==5 or new[i]==s or new[i]==last:
            stall+=1
            if stall>=3 and not(ispot and z[i+2]==5 and z[4][index]<=20):
                z=new
                break
        last=s
        z=new
    data=path,z,hits
    l.cache[key]=data
    return data

@lru_cache(4096)
def figures(k,s,h,ts):
    if h==9:return .98-min(18,k.dist[k.goals[0]][s])*.014
    if h==3:
        a=min((k.dist[c][s]for c,t in zip(k.pots,ts)if t>20),default=14)
        return max(.006,.146-.0085*a)
    if h==5:
        a=min((max(k.dist[c][s],t+1)for c,t in zip(k.pots,ts)if t<=20),default=18)
        return max(0,.108-.007*a)
    return .014-.003*min(9,k.dist[k.onions[0]][s])
@lru_cache(32768)
def estimate(k,z):
    s,t,h,v,ts,it=z
    return (sum(.578+.005*(20-a) if a<=20 else .173*(23-a) for a in ts)+
            figures(k,s,h,ts)+figures(k,t,v,ts)-.07*(h==5 and v==5 and max(ts)>20)+
            (.66 if any(w==9 for _,w in it)else 0)+.012*min(3,len(it)))
@lru_cache(32768)
def terms(k,i,z,mode):
    if mode>=5:
        s,h,v,t,it=z[i],z[i+2],z[3-i],z[4],z[5]
        d=k.dist
        if h==9:return k.goals
        if h==1:
            options=[]
            for c,w in it:
                if w==9:options.append(c)
            if max(t)>20:
                options.extend(k.onions)
                stock=[c for c,w in it if w==3]
                if stock:options.append(min(stock,key=lambda c:d[c][s]))
            if min(t)<=20 or v==3 and min(t)==21:
                options.extend(k.plates)
                stock=[c for c,w in it if w==5]
                if stock:options.append(min(stock,key=lambda c:d[c][s]))
            return options
        sites=[p for p,u in zip(k.pots,t)if (h==3)==(u>20)]
        if not sites:
            drop=[c for c in k.counters if c not in dict(it)]
            if h==3 and v==5:sites=list(k.pots)
            if drop:sites.append(min(drop,key=lambda c:d[c][s]))
        return sites
    opts=Cross.options17(k,i,True,z)
    if not opts:return ()
    if mode in (1,3,4) and z[i+2]==3 and max(z[4])>20:
        direct=[p for p in opts if p in k.pots]
        if direct:return direct
    return opts
def search(k,z,i,l,remain):
    mode=MODE%10
    depth,width=(65,5)if mode!=2 else (81,9)
    if mode==4:depth,width=48,4
    cols=min(depth,remain)
    stepbin=6
    buckets=[{} for _ in range(cols//stepbin+11)]
    buckets[0][z]=(0.,0,[],0.)
    seen={}
    best=-10000
    winner=()
    def quality(z):
        if mode==0:return potential(z)
        score=estimate(k,z)
        if mode>=5:
            h,v,t,it=z[2:]
            odd=(max(t)<=20 and 3 in (h,v)) or (min(t)>20 and 5 in (h,v))
            score-=.15*len(it)+.16*odd
            if mode in (6,7,9):
                score-=.22*(max(t)<=20 and 5 not in (h,v))
                score-=.1*(min(t)<5 and 5 not in (h,v))
        return score
    for b,work in enumerate(buckets):
        if not work:continue
        pool=sorted(work.items(),key=lambda item:-item[1][0])[:width]
        for state,(prev,count,path,speed) in pool:
            val=quality(state)
            start=len(path)
            for g in terms(k,i,state,mode):
                pts,end,hits=rollout(k,state,i,l,g)
                t=start+len(pts)
                orders=count+len(hits)
                if t>cols:
                    remain0=cols-start
                    t=cols
                    end=pts[remain0][0]
                    orders=count+sum(v<remain0 for v in hits)
                if t<cols and seen.get((end,orders),999)<=t:continue
                merit=quality(end)
                pref=speed+.0032*(cols-t)*(orders-count+merit-val)
                if t==cols:
                    score=orders+(.86 if remain>cols else .088)*merit+pref
                    if score>best:
                        best=score
                        winner=path+pts
                    continue
                seen[end,orders]=t
                index=max(b+1,t//stepbin)
                if index>=len(buckets):continue
                future=buckets[index]
                score=orders+merit+pref-.026*t
                if end not in future or score>future[end][0]:
                    future[end]=score,orders,path+pts,pref
    l.searches+=1
    return list(reversed(winner[:18]))

def start(k,z,i,l,h):
    if l.n<10 or h<4:return False
    if l.error()<.124 and l.flat<32:return False
    m=MODE//10
    if m==0:return True
    if m==1:return l.risk()<=.28 or l.flat>=22
    if m==2:return l.flat>=15 and (l.hold>=10 or l.count>=3) or l.dry>=26
    if m==3:return l.n>=21 and l.risk()<=.20 or l.dry>=33
    if m==4:return l.n>=21 and l.risk()>.24 or l.dry>=25
    if m==5:return l.n>=21 and l.risk()<=.22 and l.error()>=.25
    return False

def direct(k,z,i,l,h):
    from aisle24 import transit
    s,v,h0,m,t,it=z[i],z[1-i],z[i+2],z[3-i],z[4],z[5]
    d=k.dist
    if h0==9:site=k.goals[0]
    elif h0==5 and min(t)<=20:
        site=min((p for p,u in zip(k.pots,t)if u<=20),key=lambda c:max(d[c][s],t[k.pots.index(c)]+1))
    elif h0==3 and max(t)>20:
        site=min((p for p,u in zip(k.pots,t)if u>20),key=lambda c:d[c][s]+4*(t[k.pots.index(c)]-21))
    elif h0==1:
        if any(w==9 for c,w in it):site=next(c for c,w in it if w==9)
        elif min(t)<=20 and (m!=5 or max(t)<=20 or l.their>=16):
            site=min(k.plates+tuple(c for c,w in it if w==5),key=lambda c:d[c][s])
        else:
            site=min(k.onions+tuple(c for c,w in it if w==3),key=lambda c:d[c][s])
    else:return recover(k,z,i,l,h)
    a=k.first[site][s]
    if a<4 and k.moves[s][a]//4==v//4:
        alt=k.detour(s,v//4,site)
        if alt>=0:a=alt
    if l.dry>=34 and l.dry%14 in (4,5,6):
        vv=[(l.slots.get((u//4,v//4),0),b) for b,u in enumerate(k.moves[s][:4])if u//4 not in(s//4,v//4)]
        if vv:return min(vv)[1]
    return transit(k,z,i,l,site,a)

def response(k,z,i,h,l):
    l.see(k,z,i)
    if not l.go:
        if not start(k,z,i,l,h):return
        l.go=True
    if len(l.cache)>3600 or len(l.memo)>15000:
        l.cache.clear();l.memo.clear()
    if MODE%10>=5 and l.dry>=20:
        l.plan.clear()
        return direct(k,z,i,l,h)
    if l.flat>=22 and (l.count>=4 or l.hold>=13) or l.clash>=3 or l.dry>=32:
        l.plan.clear()
        return recover(k,z,i,l,h)
    if l.plan:
        expected,a=l.plan[-1]
        if expected!=z:
            unsafe=expected[i]!=z[i] or expected[2:]!=z[2:]
            if not unsafe and l.missing<3 and h>22:
                b=nextacts(k,z,i,l)
                unsafe=k.moves[z[i]][a]//4 in (z[1-i]//4,k.moves[z[1-i]][b]//4)
                l.missing+=1
            else:unsafe=True
            if unsafe:l.plan.clear()
    if not l.plan:
        l.missing=0
        l.plan=search(k,z,i,l,h)
    if l.plan:return l.plan.pop()[1]
    return recover(k,z,i,l,h)

def choose(e,obs,old):
    if area(e.k)<0:return old(e,obs)
    if not hasattr(e,'scope24'):e.scope24=Log()
    l=e.scope24
    b=response(e.k,encode(e.k,obs),e.role,obs['remaining'],l)
    l.a=old(e,obs)if b is None else enact(e,b)
    return l.a


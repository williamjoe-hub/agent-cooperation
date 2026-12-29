"""Infer independently the partner's ingredient, plate and timing preferences."""
from functools import lru_cache
from dynamics import step,encode
from robust import journeys
from core import Controller
from work13 import area,enact
from cross import predict,retreat,serve
from tide24 import merit,layout

MODE=0

@lru_cache(32768)
def targets(k,q,v,h,ts,it):
    d=k.dist
    loads=[(p,t)for p,t in zip(k.pots,ts)if t>20]
    food=[(p,t)for p,t in zip(k.pots,ts)if t<=20]
    def closest(cs):
        return min(cs,key=lambda c:d[c][q],default=None)
    if v==9:return (closest(k.goals),)
    if v==3:
        if loads:
            return tuple(min(loads,key=lambda x:d[x[0]][q]+a*(x[1]-21)+b*k.pot_cost[x[0]])[0] for a,b in ((0,0),(3,0),(7,0),(4,1),(0,2)))
        return (None,)*5
    if v==5:
        if food:
            return tuple(min(food,key=lambda x:d[x[0]][q]+a*x[1])[0]for a in (0,.2,1,4))
        return (None,)*4
    soup=closest([c for c,w in it if w==9])
    if soup is not None:return (soup,)*9
    onion=closest(k.onions+tuple(c for c,w in it if w==3))
    plate=closest(k.plates+tuple(c for c,w in it if w==5))
    if not food:return (onion,)*9
    if not loads:return (plate,)*9
    p,t=min(food,key=lambda x:x[1])
    eta=d[plate][q]+k.link[plate,p]
    cont=h==5 and len(food)==1
    due=(False,not cont,t<=2 and not cont,t<=eta and not cont,t<=eta+4 and not cont,t<=10 and not cont,True,d[plate][q]<=d[onion][q]+5 and not cont,d[plate][q]<=d[onion][q]+9 and not cont)
    return tuple(plate if flag else onion for flag in due)

class Observer:
    def __init__(self):
        self.prev=None;self.a=4;self.n=0
        self.err=[0,0,0]
        self.loss={1:[0]*9,3:[0]*5,5:[0]*4,9:[0]}
        self.types={1:0,3:0,5:0,9:0}
        self.work=self.loads=self.plates=self.served=0
        self.held=self.clash=self.static=self.flat=0
        self.active=False;self.plan=[]
        self.spin={};self.until=0
    def see(self,k,z,i):
        o=self.prev;self.prev=z
        if o is None:return
        self.n+=1
        j=1-i
        q,v,h,ts,it=o[j],o[2+j],o[2+i],o[4],o[5]
        x=z[j];y=z[2+j]
        if self.n<140:
            for m in range(3):
                b=predict(k,o,j,m)
                u,_=step(k,o,*((b,self.a)if i else(self.a,b)))
                self.err[m]+=int(u!=z)
        self.held=self.held+1 if y==v else 0
        self.static=self.static+1 if x//4==q//4 else 0
        self.clash=self.clash+1 if k.moves[o[i]][self.a]//4!=z[i]//4 else 0
        self.flat=self.flat+1 if z[4]==ts else 0
        if v!=y:
            self.work+=1
            if (v,y)==(3,1) and z[4]!=ts:self.loads+=1
            if (v,y)==(5,9):self.plates+=1
            if (v,y)==(9,1):self.served+=1
        if v!=y or q!=x:
            row=self.loss[v]
            for n,c in enumerate(targets(k,q,v,h,ts,it)):
                if c is None:continue
                d=k.dist[c];delta=d[q]-d[x]
                if v!=y:
                    cost=-2.5 if d[q]==1 else 1.2
                elif delta>0:cost=-.65
                elif delta<0:cost=.8
                else:cost=.12
                row[n]=.986*row[n]+cost
            self.types[v]=row.index(min(row))
        if o[2:]!=z[2:]:self.spin.clear()
        key=z[i]//4,z[j]//4
        self.spin[key]=1+self.spin.get(key,0)

def intent(k,z,i,model):
    s,v,h,ts,it=z[i],z[i+2],z[3-i],z[4],z[5]
    idx=model[0]if v==1 else model[1]if v==3 else model[2]if v==5 else 0
    return targets(k,s,v,h,ts,it)[idx]

@lru_cache(24576)
def routes(k,i,z,model,slow):
    j=1-i
    s,q,h,v,ts,it=z[i],z[j],z[i+2],z[j+2],z[4],z[5]
    if h==1:
        dest=k.onions
        if min(ts)<=21:dest+=k.plates
        dest+=tuple(c for c,w in it if w!=5 or min(ts)<=20)
    elif h==3:
        dest=tuple(p for p,t in zip(k.pots,ts) if t>20)
        if not dest and v==5:dest=(k.pots[ts.index(min(ts))],)
    elif h==5:dest=tuple(p for p,t in zip(k.pots,ts)if t<=21)
    else:dest=k.goals
    if not dest:
        dest=tuple(sorted((c for c in k.counters if c not in dict(it)),key=lambda c:k.dist[c][s])[:1])
    out=[]
    for c in dest:
        state=z;path=[];n=0;hit=0
        first=k.first[c]
        if c in k.pots and h==5:first=serve(k,c,s,ts[k.pots.index(c)])
        peer=None;block=-1
        for t in range(22):
            x=state[i];y=state[j]
            if peer is None:peer=intent(k,state,j,model)
            a=first[x]
            if a==5 and h==5 and c in k.pots and state[4][k.pots.index(c)]>0:a=4
            b=k.first[peer][y]if peer is not None else 4
            if slow and t%slow==slow-1:b=4
            if b<4 and k.moves[y][b]//4==x//4:b=4
            nxt=k.moves[y][b]//4
            if a<4 and block>=0:
                via=k.detour(x,block,c)
                if via>=0:a=via
            if a<4 and k.moves[x][a]//4==nxt:
                via=k.detour(x,nxt,c)
                if via>=0:a=via;block=nxt
                elif nxt==y//4:a=retreat(k,x,nxt)
                else:a=4
                hit+=1
            new,r=step(k,state,*((b,a)if i else(a,b)))
            path.append((state,a));n+=r
            if new[2+j]!=state[2+j] or b==5 and peer not in k.pots:peer=None
            state=new
            if new[2+i]!=h or hit>=3 or a==5:break
        if state[2+i]!=h or n:out.append((state,n,tuple(path),hit))
    return tuple(out)

@lru_cache(2048)
def schedule(k,i,z,model,slow,h,width):
    pool=[{}for _ in range(h+1)];pool[0][z]=(0.,0,(),0,0.)
    seen={};cost=1./layout(k).mean
    best=-10000;choice=()
    for slot,buf in enumerate(pool):
        if not buf:continue
        for state,(_,n,plan,t,bonus) in sorted(buf.items(),key=lambda v:-v[1][0])[:width]:
            base=merit(state)
            for end,r,path,conflict in routes(k,i,state,model,slow):
                dt=t+len(path);total=n+r
                val=merit(end)
                adv=bonus+.004*(h-dt)*(r+val-base)-.017*conflict
                score=total+val+adv-cost*dt
                if dt>=h:
                    if score>best:best=score;choice=plan or path
                    continue
                if seen.get((end,total),999)<=dt:continue
                seen[end,total]=dt
                nxt=pool[max(slot+1,dt//6)]
                if end not in nxt or score>nxt[end][0]:
                    nxt[end]=(score,total,plan or path,dt,adv)
    return choice

def act(k,z,i,r,left):
    r.see(k,z,i)
    err=min(r.err)/max(min(139,r.n),1)
    key=z[i]//4,z[1-i]//4
    if r.n<14 or left<28 or r.n<r.until:return
    if r.active and (err<.11 or r.work<.048*r.n):r.active=False
    elif not r.active and .165<err<.45 and r.work>=.08*r.n:r.active=True
    if not r.active or r.held>=23 or r.static>=11 or r.spin[key]>=3 or r.clash>=2:
        r.plan.clear()
        return
    if r.plan:
        u,a=r.plan[-1]
        if z[i]!=u[i] or z[2+i]!=u[2+i] or z[4:]!=u[4:] or k.moves[z[i]][a]//4==z[1-i]//4:r.plan.clear()
    if not r.plan:
        model=r.types[1],r.types[3],r.types[5]
        slow=(4 if err<.34 else 3)if MODE==0 else 0
        path=schedule(k,i,z,model,slow,min(70,left),6)
        if not path:
            r.until=r.n+5
            return
        r.plan=list(reversed(path))
    return r.plan.pop()[1]

def choose(e,obs,old):
    if area(e.k)<0:return old(e,obs)
    if not hasattr(e,'motor24'):e.motor24=Observer()
    r=e.motor24
    a=act(e.k,encode(e.k,obs),e.role,r,obs['remaining'])
    if a is None:r.a=old(e,obs)
    else:
        e.used24=getattr(e,'used24',0)+1
        r.a=enact(e,a)
    return r.a

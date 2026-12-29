"""Prevent two cooks queuing at the same dead-end stove with no exit."""
from functools import lru_cache
from work13 import area,enact
from dynamics import encode
from robust import journeys
from cross import predict
import crossing24 as base
MODE=0

@lru_cache(128)
def alleys(k):
    if area(k)!=3:return {}
    def near(c):
        return tuple(t//4 for t in k.moves[4*c][:4]if t//4!=c)
    faces={p:{s//4 for s,d in k.dist[p].items()if d==1} for p in k.pots}
    out={}
    for end in sorted(k.floor):
        if len(near(end))!=1:continue
        path=[end]
        c=near(end)[0]
        while len(near(c))==2:
            v=next(n for n in near(c)if n!=path[-1])
            path.append(c)
            c=v
        if len(path)<2:continue
        chain=tuple(reversed(path))
        for p in k.pots:
            if not faces[p].issubset(chain):continue
            safe=k.pots[1-k.pots.index(p)]
            if faces[safe].issubset(chain):continue
            depth=min(chain.index(x)+1 for x in faces[p])
            if depth>=2:
                out[c,chain[0]]=chain,p,safe,depth
    return out

class Log:
    def __init__(self):
        self.baseline=4
        self.n=0
        self.cool=self.active=self.clash=0
        self.mutual=False
        self.alley=None
        self.last=None
        self.lock=0
        self.err=[0,0,0]
        self.a=4

def activate(k,z,i,l,h):
    s,q,w,v,ts,it=z[i],z[1-i],z[i+2],z[3-i],z[4],z[5]
    key=s//4,k.moves[s][l.baseline]//4
    site=alleys(k).get(key)
    if site is None:return False
    chain,p,safe,depth=site
    if w!=3 or depth< (2 if MODE%10==1 else 3):return False
    if MODE%10 in (2,6,7,8,9) and l.n>=8 and min(l.err)<.128*l.n:return False
    if MODE%10==6 and v not in (1,3):return False
    if MODE%10==7 and ts[k.pots.index(safe)]>20 and v!=3:return False
    if MODE%10==8 and depth<4:return False
    if MODE%10==9 and l.n<19:return False
    if MODE%10==3 and q//4 not in chain and v not in (1,3):return False
    if MODE%10==4 and q//4 not in chain and v!=3:return False
    if MODE%10==5 and q//4 not in chain and v!=1:return False
    if MODE//10==1 and not (q//4 in chain or ts[k.pots.index(safe)]>=21):return False
    if MODE//10==2:
        x,y=q//4,s//4
        d=abs(x%k.w-y%k.w)+abs(x//k.w-y//k.w)
        if d>2*depth+1 and q//4 not in chain:return False
    l.active=17 if MODE<30 else 46
    l.alley=site
    l.lock=0
    return True

def action(k,z,i,l):
    s,q,w,v,ts,it=z[i],z[1-i],z[i+2],z[3-i],z[4],z[5]
    chain,p,safe,depth=l.alley
    t=ts[k.pots.index(safe)]
    if MODE>=30 and w!=3:
        l.active-=1
        if w==1 and t<=20:
            c=min(k.plates+tuple(x for x,u in it if u==5),key=lambda c:k.dist[c][s])
            a=k.first[c][s]
            if MODE//10==4 and a==5:l.active=0
        elif w==5 and t<=20:
            c=safe
            a=k.first[c][s]
            if a==5 and t>0:return 4
            if a==5:l.active=0
        else:
            l.active=0
            return
        return guide(k,z,i,l,c,a)
    if w!=3:
        l.active=0
        return
    l.active-=1
    if t>20 and not (t==21 and v==3 and k.dist[safe][q]<k.dist[safe][s]):
        c=safe
        if k.dist[c][s]==1:l.active=0
        a=k.first[c][s]
    else:
        occupied=dict(it)
        options=[]
        for c,rows in journeys(k,s,chain[0]).items():
            if c not in k.counters or c in occupied:continue
            for f,m in rows:
                price=len(m)+min(k.dist[y][f]for y in k.plates)
                if m[0]<4 and k.moves[s][m[0]]//4==q//4:price+=3
                options.append((price,len(m),c,m[0]))
        if not options:return
        _,_,c,a=min(options)
        if a==5 and MODE<30:l.active=0
    if MODE>=30:return guide(k,z,i,l,c,a)
    if a<4 and k.moves[s][a]//4==q//4:
        alt=k.detour(s,q//4,c)
        if alt>=0:a=alt
        elif v==3:
            alt=[(k.dist[c][b],u)for u,b in enumerate(k.moves[s][:4])if b//4 not in (s//4,q//4,chain[0])]
            if alt:a=min(alt)[1]
    return a

def guide(k,z,i,l,c,a):
    chain,p,safe,depth=l.alley
    if a>=4:return a
    s,q,v=z[i],z[1-i],z[3-i]
    x,y=s//4,q//4
    target=k.moves[s][a]//4
    # In a simultaneous conflict over an empty square hold back once.
    if l.mutual and target!=y and a==l.a:return 4
    if target==y:
        alt=k.detour(s,y,c)
        if alt>=0 and k.moves[s][alt]//4 not in chain:return alt
        if v in (3,5,9) or l.clash>=2:
            reserved={y}
            other=k.goals[0]if v==9 else p
            cur=q
            for _ in range(6):
                u=k.first[other][cur]
                if u>=4:break
                cur=k.moves[cur][u]
                reserved.add(cur//4)
            choices=[]
            for u,vv in enumerate(k.moves[s][:4]):
                dest=vv//4
                if dest in (x,y) or dest in chain and not l.clash:continue
                degree=sum(t//4!=dest for t in k.moves[vv][:4])
                choices.append(((dest in reserved)*3+(dest in chain)*4+.1*k.dist[c][vv]-.3*degree,u))
            if choices:return min(choices)[1]
    return a

def response(k,z,i,h,l):
    if not alleys(k):return
    if l.last is not None:
        wanted=k.moves[l.last[i]][l.a]//4
        l.clash=l.clash+1 if wanted!=z[i]//4 else 0
        l.mutual=bool(l.clash and wanted!=l.last[1-i]//4)
        from dynamics import step
        j=1-i
        for m in range(3):
            b=predict(k,l.last,j,m)
            expected=step(k,l.last,*((b,l.a)if i else(l.a,b)))[0]
            l.err[m]+=int((expected[j],expected[j+2])!=(z[j],z[j+2]))
    l.last=z
    l.n+=1
    if l.active<=0 and not activate(k,z,i,l,h):return
    return action(k,z,i,l)

def choose(e,obs,old):
    previous=base.choose(e,obs,old)
    if not alleys(e.k):return previous
    if not hasattr(e,'alley24'):e.alley24=Log()
    l=e.alley24
    l.baseline=previous
    a=response(e.k,encode(e.k,obs),e.role,obs['remaining'],l)
    l.a=previous if a is None else enact(e,a)
    e.crossing24.a=l.a
    return l.a


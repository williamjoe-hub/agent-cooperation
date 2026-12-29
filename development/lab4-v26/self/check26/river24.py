"""Schedule against temporarily closed lanes, re-opening a shortcut only at the next interaction."""
from road24 import *
def same_goal(old,z,i):
    return old is not None and old[i]==z[i] and old[i+2]==z[i+2] and old[4:]==z[4:]

def danger(k,r,z,i,route,level):
    s=z[i];q=z[1-i];g=z[3-i];p=q//4
    t=k.moves[s][route[0]]//4
    if t==p:return 3
    reach=r.pred.get((q,g),{})
    if t==s//4:return 0
    if reach.get(t,0)>sum(reach.values())*.48 and r.still<=3:return 2
    if r.still>3 and r.slow<1:return 0
    f=k.moves[q][q%4]//4
    if f==t:return 2 if r.still<2 else 1
    if level>1 and p in (x//4 for x in k.moves[4*t][:4]) and r.slow>=3:return 1
    return 0

def dispatch(k,z,i,r,route,b,keep=0):
    a=route[0]
    r.pos,_=step(k,z,*((4,a)if i else(a,4)))
    r.seq=list(route[1:])
    r.blk=b
    r.A=keep
    return a

@lru_cache(16384)
def without(k,s,h,ts,it,q,n,ignore):
    while n:
        z=choose_local(k,q,s,h,ts,it,n,ignore)
        if z and z[0]<INF:return z
        n-=1

@lru_cache(32768)
def escape(k,s,h,ts,it,q):
    """Back into a passing bay or leave a long single-width path entirely."""
    b=q//4
    paths=[(s,())]
    seen={b,s//4};options=[]
    for x,p in paths:
        if len(p)>=12:continue
        for a,v in enumerate(k.moves[x][:4]):
            f=v//4
            if f in seen:continue
            seen.add(f)
            options.append((f,p+(a,)))
            paths.append((v,p+(a,)))
    if not options:return ()
    def value(k,f,path):
        exits=sum(m//4!=f for m in k.moves[f*4][:4])
        cost=0 if exits>=3 else 7 if exits==2 else 12
        return cost+abs(len(path)-5)+.8*(len(path)<3)
    return min(options,key=lambda v:value(k,*v))[1]

def choose(e,z,r,horizon,variant):
    k=e.k;i=e.role
    if not engage(r,k,z,i,(1 if variant==1 else 0)):return
    s,q,h,g,ts,it=z[i],z[i^1],z[i+2],z[3-i],z[4],z[5]
    block=q//4
    risk=2 if variant in (2,4) else 1
    if r.seq and not r.clash and same_goal(r.pos,z,i):
        a=r.seq[0]
        d=danger(k,r,z,i,r.seq,risk)
        if (d<2 or r.A>0 and d<3)and k.moves[s][a]//4!=block:
            return dispatch(k,z,i,r,r.seq,r.blk,max(0,r.A-1))
    r.seq=[]
    n=3 if horizon>=92 and variant!=3 else 2 if horizon>=48 else 1
    b=block if r.still>=5 or r.still>=2 and r.repeated>=12 else -1
    ans=without(k,s,h,ts,it,b,n,r.shelf)
    if ans is None and b>=0:
        b=-1
        ans=without(k,s,h,ts,it,b,n,r.shelf)
    if ans is None:return
    route=ans[3]
    d=danger(k,r,z,i,route,risk)
    near=r.slow>=5 or r.still>=4 or r.repeated>=7
    if d and (near or d>1):
        other=without(k,s,h,ts,it,block,min(n,2),r.shelf)
        if other and ((k.ring or near or r.clash) or other[1]<=ans[1]+7):
            return dispatch(k,z,i,r,other[3],block,12 if k.ring else 6)
        if d>=2 and (r.clash>1 or r.slow>=9 or r.same>=4):
            if (r.turn>=10 or r.clash>=3) and r.still<16:
                path=escape(k,s,h,ts,it,q)
                if path:return dispatch(k,z,i,r,path,block,8)
            return
    if r.same>=8 and route[0]!=4 and r.dry>=7:return
    return dispatch(k,z,i,r,route,b,0)

def take(e,o,orig,last,mode):
    if not hasattr(e,'traffic24'):e.traffic24=Traffic()
    w=e.traffic24;k=e.k
    z=encode(k,o);w.observe(k,z,e.role)
    u=choose(e,z,w,o['remaining'],mode)
    if u is not None:
        e.uses24=getattr(e,'uses24',0)+1
        w.move=enact(e,u)
    else:
        w.seq=[];w.move=last.choose(e,o,orig)
    return w.move


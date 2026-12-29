"""Schedule transfers using the visible process on both sides of the dividing wall.
Predict successive hand changes and allow the receiving cook to reach the shelf
before the item. Actions always target the current episode, including interaction order.
"""
from functools import lru_cache
from operator import itemgetter
from weather25 import advance, joint,predict
from dynamics import encode
from option25 import paths
from work13 import enact
from track25 import Track

@lru_cache(24000)
def trace(k,s,c):
    u=[]
    while True:
        a=k.first[c][s]
        if a==5:return s,tuple(u)
        u.append(a);s=k.moves[s][a]
        if len(u)>23:return s,tuple(u)

@lru_cache(16)
def cost(k):
    r=k.bridge
    X=k.goals[0];B=k.plates[0];O=k.onions[0]
    L=k.link
    # Costs on opposite sides of the same shelf belong to independent routes.
    g=[min(L[o,c]+L[c,o]for o in k.onions)for c in r]
    sup=min(2*g[a]+L[O,c]+L[c,B]+L[B,d]+L[d,O]for a,c in enumerate(r)for d in r)
    pickup={};route={}
    for p in k.pots:
        pickup[p]=min(L[c,p]+L[p,c] for c in r)
        route[p]=min(2*pickup[p]+L[p,c]+L[c,p]+L[p,X]+L[X,d]+L[d,p] for c in r for d in r)
    carrier=max(sup,min(route.values()))
    return min(56,max(carrier,18)),pickup,route
def state_value(k,z,i,supply):
    _,pickup,route=cost(k)
    chef=i^int(supply)
    p=z[chef];q=z[1-chef];v=z[2+chef];h=z[3-chef]
    ts=z[4];l=min(ts);need=0;ratio=0.
    d=k.dist
    for c,a in zip(k.pots,ts):
        if a>20:
            need+=a-20
            ratio+=(23-a)*(.207-.002*(pickup[c]-4))
        else:ratio+=.733-.0059*a-.007*k.link[c,k.goals[0]]
    waiting=0;onion=0;score=0.
    for c,good in z[5]:
        if c not in k.bridge:continue
        if good==3:
            onion+=1
            score+=.144-.008*min(k.link[c,u]for u in k.pots)
        elif good==5:
            waiting+=1;score+=.085 if l<=20 else .023
    if h==3:score+=.061;onion+=1
    if h==5:score+=.043;waiting+=1
    if v==9:score+=.99-.012*d[k.goals[0]][p]
    elif v==3:
        onion+=1;score+=.184-.011*min((d[c][p]for c,a in zip(k.pots,ts)if a>20),default=13)
    elif v==5:
        waiting+=1;score+=.135-.008*min((max(d[c][p],a+1)for c,a in zip(k.pots,ts)if a<=20),default=18)
    if h==1:score+=.046-.006*min(d[c][q] for c in (k.plates if l<=10 and not waiting else k.onions))
    return ratio+score-.085*max(0,onion-need)-.12*max(0,waiting-1)
@lru_cache(32768)
def links(k,z,i,style,level):
    s,q,h,v,ts,it=z[i],z[i^1],z[i+2],z[3-i],z[4],z[5]
    source=s in k.feed
    l=min(ts);r=max(ts);need=sum(max(a-20,0)for a in ts)
    slots=k.bridge
    stock=dict(it)
    if source:
        if h==1:
            sites=k.onions
            if not any(g==5 for c,g in it)and v!=5 and (l<=21 or need<=4 or level):sites+=k.plates
            if len(it)>=3 and level:
                sites+=tuple(c for c,a in it if c in slots and (a==3 and need==0 or a==5 and l>=21))
        else:sites=tuple(c for c in slots if c not in stock)
    else:
        if h==1:sites=slots
        elif h==9:sites=k.goals
        elif h==3:sites=tuple(c for c,a in zip(k.pots,ts)if a>20)
        else:sites=tuple(c for c,a in zip(k.pots,ts)if a<=20)
        if not sites and h in (3,5):
            vacant=tuple(c for c in slots if c not in stock)
            if vacant:sites=(min(vacant,key=lambda c:k.dist[c][s]),)
    if level>=2 and not source and h==1:sites+=tuple(c for c,w in it if c not in slots and c in paths(k,s))
    if not sites:return ()
    targets=sorted([(len(seq),c,f,seq)for c in sites for f,seq in [trace(k,s,c)]],reverse=True)
    lim=targets[0][0]+1
    if h==1 and not source:lim=min(27,lim+(14 if level>=2 else 11))
    if h==5 and not source:lim=max(lim,min(23,r+1))
    if level and source and h==1:lim+=4
    result=[];offers=[];gain=0;pending={}
    for t in range(lim):
        b,nq,nv,nt,ni,delivered=advance(k,q,v,h,ts,it,style)
        if targets and targets[-1][0]<=t:
            while targets and targets[-1][0]<=t:offers.append(targets.pop())
        avail=dict(ni if i else it)
        consumed=0
        for candidate in offers[:]:
            dt,c,f,seq=candidate
            if c in slots:
                item=avail.get(c)
                if not source and h==1 and (not item or item==5 and min(ts)>20 or item==3 and max(ts)<=20):continue
                if h!=1 and item:continue
            if c in k.pots and h==5 and ts[k.pots.index(c)]:continue
            if c in pending and (v==pending[c] and t-dt<4):continue
            state=(q,f,v,h,ts,it)if i else(f,q,h,v,ts,it)
            end,r0=joint(k,state,i,5,b)
            if end[i+2]==h:continue
            result.append((end,gain+r0,seq+(4,)*(t-dt)+(5,)))
            if level and source and h==1 and t==dt and (c in k.plates or c in k.onions)and v==3 and min(ts)<=21:
                pending[c]=v
            else:offers.remove(candidate)
        if not targets and not offers:break
        gain+=delivered

        q,v,ts,it=nq,nv,nt,ni
        if not source and h==1 and result and t>=len(result[0][2])+(5 if level>=2 else 2):break
    return tuple(result)
@lru_cache(65536)
def merit(k,z,i):
    return state_value(k,z,i,z[i] in k.feed)
@lru_cache(4096)
def search(k,z,i,style,span,size,level):
    duration=min(span,(122,155,172,181)[level])
    final=duration==span
    first=cost(k)[0]
    price=.985/first
    beam=[{}for _ in range(duration+2)]
    beam[0][z]=(0.,z,0,0,0.,None,())
    seen=[{}for _ in range(64)]
    best=-1e8;path=None;key=itemgetter(0)
    actual=(0,-999)
    width=4 if first<29 else 6
    for pos,bucket in enumerate(beam):
        if not bucket:continue
        budget=size
        for node in sorted(bucket.values(),key=key,reverse=True):
            _,x,t,n,bonus,_,_=node
            if seen[n].get(x,999)<=t:continue
            seen[n][x]=t
            old=merit(k,x,i)
            edges=links(k,x,i,style,level)
            if not edges:continue
            for y,r,act in edges:
                d=t+len(act);g=n+r
                if seen[g].get(y,999)<=d:continue
                if final and r and g>=actual[0]:
                    if d<=span:yy=g;dd=d
                    else:
                        zz=x;yy=n;dd=t
                        for a in act[:span-t]:
                            zz,rr=joint(k,zz,i,a,predict(k,zz,1-i,style));dd+=1;yy+=rr
                    if yy and (yy,-dd)>actual:actual=(yy,-dd);path=node,act
                v=merit(k,y,i);gain=bonus+.0029*(duration-d)*(r+v-old)
                rank=g+v+gain-d*price
                if d>=duration:
                    if not actual[0]and rank>best:best=rank;path=node,act
                    continue
                dest=beam[max(pos+1,d//width)]
                prev=dest.get(y)
                if not prev or prev[0]<rank:dest[y]=(rank,y,d,g,gain,node,act)
            budget-=1
            if not budget:break
        beam[pos]=None
    if path is None:return ()
    node,act=path
    while node[5] is not None:
        act=node[6]+act;node=node[5]
    return act


def choose(e,o,old,version):
    k=e.k;i=e.role
    if not k.bridge or len(k.pots)!=2 or len(k.goals)!=1:return old(e,o)
    if not hasattr(e,'strand27'):e.strand27=Track();e.notes27=[]
    w=e.strand27;z=encode(k,o);t=o['step']
    w.observe(k,z,i,t)
    form=version%10;src=z[i]in k.feed
    blind=version//100
    if blind:
        version=version%100
        early=26 if blind==1 else 41 if blind==2 else 54 if src else 27
        if not w.strong(early)or min(w.bad)>.047*t+1.1 or max(w.ll)<-.285*t-1.6:
            e.notes27=[];w.last=int(old(e,o));return w.last
    a=old(e,o)
    if e.active or w.still>=16 or not w.strong(8) or (version//10==1 and not src)or(version//10==2 and src):
        e.notes27=[];w.last=int(a);return w.last
    route=e.notes27
    if route and route[-1][0]!=z:route.clear()
    if not route:
        style=w.ll.index(max(w.ll))
        size,level=(10,0)if form==0 else(16,1)if form==1 else (18,2)if form==2 else(22,3)
        seq=search(k,z,i,style,min(400-t,(123,156,173,182)[level]),size,level)
        y=z
        for b in seq[:47]:
            route.append((y,b))
            y,_=joint(k,y,i,b,predict(k,y,1-i,style))
        route.reverse()
    if route:
        move=route.pop()[1]
        if a!=move:
            a=enact(e,move)
            if hasattr(e,'track25'):e.track25.last=a
            if hasattr(e,'bay26'):e.bay26.pick=-1
            if hasattr(e,'sense24'):e.sense24.last=a
            if hasattr(e,'score25'):e.score25.pick=-1
    w.last=int(a);return w.last

def trial(e,o,old,etc):return choose(e,o,old,int(etc[0]))



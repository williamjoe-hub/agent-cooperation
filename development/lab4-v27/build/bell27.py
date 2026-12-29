"""Reserve the last deliverable pots using the time to pick a plate, serve and reach a goal."""
from functools import lru_cache
from dynamics import encode
from robust import journeys
from option25 import paths
from rescue27 import direct,send,Track
INF=999
@lru_cache(8192)
def arrival(k,s,b):
    r=paths(k,s,b)
    return min(((r[c].d,r[c].first)for c in k.goals if c in r),default=(INF,4))
@lru_cache(24576)
def toss(k,s,b,occupied,extra):
    rows=[]
    for c,legs in journeys(k,s,b).items():
        if c in extra or (c in k.counters and c not in occupied):
            for u,a in legs:rows.append((len(a),a[0],u,c))
    return tuple(sorted(rows)[:5])
@lru_cache(24576)
def launch(k,s,h,b,occupied,plates,extra):
    if h==5:return ((0,-1,s),)
    choices=((0,-1,s,-1),)if h==1 else toss(k,s,b,occupied,extra)
    best={}
    for dt,a,u,i in choices:
        table=journeys(k,u,b)
        for c in k.plates+plates:
            for p,r in table.get(c,()):
                curr=dt+len(r),a if a>=0 else r[0],p
                if p not in best or curr<best[p]:best[p]=curr
    return tuple(best.values())
@lru_cache(65536)
def bid(k,s,h,ts,items,b):
    # Return the earliest delivery for each soup source, whether cooked or plated.
    r=journeys(k,s,b)
    if h==9:
        eta,a=arrival(k,s,b)
        return ((eta,0,-2,a),)
    options=[]
    if h==1:
        for c,v in items:
            if v==9:
                hits=[(len(q)+arrival(k,p,b)[0],len(q),c,q[0])for p,q in r.get(c,())]
                if hits:options.append(min(hits))
    if min(ts)>20:return tuple(sorted(options))
    occupied=tuple(c for c,v in items) if h==3 else ()
    plates=tuple(c for c,v in items if v==5) if h!=5 else ()
    extra=tuple(c for c,w in zip(k.pots,ts)if w>20)if h==3 else ()
    legs=launch(k,s,h,b,occupied,plates,extra)
    for c,w in zip(k.pots,ts):
        if w>20:continue
        moves=[]
        for d,a,y in legs:
            for u,route in journeys(k,y,b).get(c,()):
                t=max(d+len(route),w+1)
                first=a if a>=0 else route[0] if route[0]!=5 or w==0 else 4
                total=t+arrival(k,u,b)[0]
                moves.append((total,t,c,first))
        if moves:options.append(min(moves))
    return tuple(sorted(options))
def risks(k,s,q,a):
    if a>=4:return False
    y=k.moves[s][a]//4
    return y==q//4 or (y!=s//4 and y==k.moves[q][q%4]//4)
def endplay(k,z,i,t,w,u,variant):
    remaining=400-t
    s=z[i];q=z[1-i];h=z[2+i];g=z[3-i];ts=z[4];items=z[5]
    # A last fresh order still needs cooking, plating and a walk to the dispatch point.
    careful=variant in (0,3,6)
    if min(ts)>20 and h!=9 and not any(v==9 for c,v in items):
        if remaining<24 or variant<2 or variant in (4,6):return
        if g in (3,5)and w.still<11 and variant!=5:return
        d,a=direct(k,s,h,ts,items,q//4 if w.still>=5 else 0)
        if d<=remaining and d>=remaining-7 and not risks(k,s,q,a):return a
        return
    if h==9:
        if variant==0:return
        d,a=arrival(k,s,0)
        if d>remaining or d+4<remaining or u==a:return
        if risks(k,s,q,a):
            d2,c=arrival(k,s,q//4)
            if d2<=remaining and not risks(k,s,q,c):return c
        else:return a
        return
    block=q//4 if w.still>=8 else 0
    choices=bid(k,s,h,ts,items,block)
    if not choices or choices[0][0]>remaining:return
    other=bid(k,q,g,ts,items,0)
    good=other and other[0][0]<=remaining and w.still<10 and w.nochange<20
    reserve=other[0][2]if good and (g==5 or g==1 and other[0][1]<choices[0][1]and w.ready)else -5
    score,pick,c,a=choices[0]
    if c==reserve:
        if len(choices)>=2 and choices[1][0]<=remaining and (g==5 or picks_better(choices,other)):
            score,pick,c,a=choices[1]
        elif g==5 and h!=5 and w.still<6 and other[0][1]<=pick+1:return
        elif careful and other[0][1]<pick:return
    if u==a:return
    if risks(k,s,q,a):
        if block:return
        second=next((v for v in bid(k,s,h,ts,items,q//4) if v[2]==c),None)
        if second and second[0]<=remaining and second[0]<=score+2+w.blocked and not risks(k,s,q,second[-1]):
            score,pick,c,a=second
        elif w.blocked or careful and q//4==k.moves[s][a]//4:return
    if remaining>23 and min(ts)>0 and g==3 and max(ts)>20 and remaining-score>5 and variant<4:return
    if careful:
        if score+3<remaining and remaining>16:return
        if g==9 and k.dist[k.goals[0]][q]<=3 and risks(k,s,q,a):return
    if a==4 and remaining>score+2 and u!=5:return
    return a
def picks_better(ours,theirs):
    return len(theirs)<2 or ours[1][0]-ours[0][0]<=theirs[1][0]-theirs[0][0]
def play(e,o,old,md):
    t=o['step'];k=e.k
    if t<298 or k.bridge or not k.pots or not k.goals:return old(e,o)
    if not hasattr(e,'bell27'):e.bell27=Track()
    w=e.bell27;z=encode(k,o);i=e.role
    w.observe(k,z,i,t)
    u=int(old(e,o))
    if not e.active and t>=400-(23,23,39,35,29,43,27)[md] and not w.strong(16):
        a=endplay(k,z,i,t,w,u,md)
        if a is not None and u!=a:u=send(e,a)
    w.last=u
    return u
def trial(e,o,old,etc):return play(e,o,old,int(etc[0]))


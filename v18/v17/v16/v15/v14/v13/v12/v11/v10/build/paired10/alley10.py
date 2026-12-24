from functools import lru_cache
from dynamics import step
from cross import predict
from robust import intent

@lru_cache(200)
def cells(k):
    return {p:[(a,p+d) for a,d in enumerate((-k.w,k.w,1,-1)) if p+d in k.floor] for p in k.floor}

@lru_cache(8000)
def escape(k,s,q):
    # Move back to the nearest place with a passing bay, step out of the lane.
    graph=cells(k)
    choices=[];stack=[(s,q,())]
    seen={q,s}
    for x,back,path in stack:
        if len(graph[x])>=3:
            for a,y in graph[x]:
                if y==back:continue
                score=len(path)-.1*len(graph[y])
                choices.append((score,path+(a,)))
            break
        for a,y in graph[x]:
            if y not in seen:
                seen.add(y);stack.append((y,x,path+(a,)))
    return min(choices)[1] if choices else ()

def guard(a,z,rem,u,mode):
    i=a.i;k=a.k;g=a.generic
    s,q,h,v,ts,it=z[i],z[1-i],z[2+i],z[3-i],z[4],z[5]
    graph=cells(k)
    own,other=s//4,q//4
    if mode>=10:
        from role10 import route
        return route(a,z,rem,u,mode)
    if getattr(a,'back10',None):
        path,goal=a.back10
        if path and own==goal:
            m=path[0];a.back10=path[1:],k.moves[s][m]//4
            return m
        a.back10=None
    if h==9 or u==5 or (mode==8 and g.wait<5):return None
    if not any(y==other for _,y in graph[own]):return None
    if len(graph[own])>2 and len(graph[other])>2:return None
    b=predict(k,z,1-i,min(range(3),key=a.scores.__getitem__))
    if k.moves[q][b]//4!=own and g.wait<8:return None
    if v==1 and h!=1 and g.wait<9:return None
    path=escape(k,own,other)
    if not path or len(path)>7:return None
    m=path[0]
    a.back10=(path[1:]+(4,),k.moves[s][m]//4)
    return m

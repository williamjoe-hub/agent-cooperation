"""Preserve the opening by rejoining a different supply schedule at equal inventory."""
from dynamics import step
from handoff8 import walk
from relay36 import realize


def anchors(k,z,path,window=52):
    left=[];served=0
    for i,(a,b)in enumerate(path[:window]):
        if not i or 5 in path[i-1]:left.append((i,z,served))
        z,r=step(k,z,a,b);served+=r
    return left


def events(k,z,path,window=64):
    active=[];last=[None,None];ops=[]
    for i,(a,b)in enumerate(path[:window+18]):
        if (not i or 5 in path[i-1]) and i<window:
            active.append((i,z[2:],len(ops)))
        for j,act in enumerate((a,b)):
            if act!=5:continue
            s=z[j]
            target=s//4+(-k.w,k.w,1,-1)[s%4]
            ops.append((j,i,target))
        z,_=step(k,z,a,b)
    result={}
    for t,key,start in active:
        nxt=[None,None]
        for j,u,c in ops[start:]:
            if nxt[j] is None:nxt[j]=(u,c)
            if all(nxt):
                result.setdefault(key,[]).append(tuple(nxt));break
    return result


def join(k,obs,old,initial,schedule,h,goal,guard=12):
    if not schedule:return ()
    feeder=int(initial[1] in k.feed)
    nominal,count=realize(k,initial,feeder,schedule,470)
    if count<goal:return ()
    points=events(k,initial,nominal)
    reach=anchors(k,obs,old)
    shift=[]
    # The next interaction on each side fixes its pose. Replace the walk
    # leading to each one and then apply one common time shift to both tails.
    for t,state,already in reach:
        for (u,c),(v,d) in points.get(state[2:],()):
            delay=max(k.dist[c][state[0]]-u-1,k.dist[d][state[1]]-v-1)
            finish=t+len(nominal)+delay
            if finish<=h or already:
                shift.append((finish,t,delay,state,u,c,v,d))
    for finish,t,delay,state,u,c,v,d in sorted(shift)[:8]:
        a,_=walk(k,state[0],c);b,_=walk(k,state[1],d)
        left=(4,)*(u+1+delay-len(a))+a+tuple(row[0]for row in nominal[u+1:])
        right=(4,)*(v+1+delay-len(b))+b+tuple(row[1]for row in nominal[v+1:])
        proposal=(old[:t]+tuple(zip(left,right)))[:h]
        z=obs;served=0
        for x,y in proposal:z,n=step(k,z,x,y);served+=n
        if served>=goal:return proposal
    return ()


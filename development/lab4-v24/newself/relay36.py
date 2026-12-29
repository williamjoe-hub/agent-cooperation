"""Offline two-clock handoff planner, with backward work bounds.

A producer may deposit several items in its own order and the consumer can
take them in another order. The next unscheduled consumption either retires
a pending item or requires additional production ending in that specific item.
"""
from relay_bound import geometry
from handoff8 import walk
from itertools import zip_longest
import numpy as np
from operator import itemgetter
from time import perf_counter

def objective(k,params,n,feed,closure,keep=False):
    a,z=np.array(params,dtype=np.int32).T
    gran=20;d=gran-a
    o,b,x=k.onions[0],k.plates[0],k.goals[0]
    P=k.pots
    ret={c:np.minimum(k.link[c,o],k.link[c,b]-z)for c in k.bridge}
    final=feed+np.minimum.reduce([k.link[c,p]+k.link[p,x]-ret[c] for c in k.bridge for p in P])
    states,ptr,edges=geometry(k,closure=closure)
    dst=np.asarray([e[0]for e in edges])
    cost=np.asarray([a*(qty+ret[shelf]+z*item)+d*dt for _,shelf,item,qty,dt in edges])
    V=np.full((len(states),len(a)),10000000,np.int32)
    V[2]=0
    tab=[V.tolist()]if keep else []
    for step in range(1,4*n):
        V=np.minimum.reduceat(V[dst]+cost,ptr,axis=0)
        if keep:tab.append(V.tolist())
    first=[np.minimum.reduce([a*(k.link[o,c]+ret[c])+d*(1+k.link[o,c]+feed+k.link[c,p])for c in k.bridge])for p in P]
    start=np.minimum(1,1-z)
    best=a*(start+final)+np.minimum(first[0]+V[0],first[1]+V[1])
    charge={(i,j+1):tuple(map(int,k.link[src,c]+ret[c]+z*j))for i,c in enumerate(k.bridge) for j,src in enumerate((o,b))}
    return best,tab,states,list(map(int,final)),charge

def price(k,n,feed,ncuts=6):
    o,b=k.onions[0],k.plates[0]
    prices={0}
    for c in k.bridge:prices.add(k.link[c,b]-k.link[c,o])
    params=[(a,z)for a in range(21) for z in sorted(prices)]
    best,*_=objective(k,params,n,feed,False)
    use=[(0,0)]
    for gap in (4,2,1):
        for i in np.argsort(-best):
            if len(use)>=ncuts:break
            p=params[i]
            if any(abs(x-p[0])+abs(y-p[1])<gap for x,y in use):continue
            use.append(p)
    return max(best)/20,use

def tokens(k,cap,charge):
    b=len(k.bridge)
    index={(0,)*b:0}
    states=list(index)
    for q in states:
        if sum(bool(x)for x in q)>=cap:continue
        for i,x in enumerate(q):
            if x:continue
            for h in (1,2):
                u=q[:i]+(h,)+q[i+1:]
                if u not in index:index[u]=len(states);states.append(u)
    typ=[]
    for q in states:
        n=q.count(1);m=q.count(2)
        put=[];take=[]
        fees=[0]*len(charge[0,1])
        for i,x in enumerate(q):
            if x:
                to=index[q[:i]+(0,)+q[i+1:]]
                take.append((i,x-1,to))
                fees=[a+b for a,b in zip(fees,charge[i,x])]
            elif n+m<cap:
                for h in (1,2):
                    to=index[q[:i]+(h,)+q[i+1:]]
                    put.append((i,h-1,to))
        typ.append((n,m,put,take,tuple(fees)))
    return states,typ

def search(k,n,feed=0,h=400,width=164,cap=2,cuts=5,verbose=False,mode=1,split=.60):
    lower,params=price(k,n,feed,cuts)
    if lower>h:return (),lower,0,0
    best,tail,states,final,charge=objective(k,params,n,feed,True,True)
    idx={s:i for i,s in enumerate(states)}
    stock,typ=tokens(k,cap,charge)
    P=k.pots;O=k.onions[0];B=k.plates[0];X=k.goals[0];walls=k.bridge
    bins=len(walls)
    move=[(k.link[O,c],k.link[B,c])for c in walls]
    dist={p:[k.link[p,b]for b in walls]for p in P+(X,)}
    deliver=[[k.link[c,p]for p in P]for c in walls]
    sell=[k.link[p,X]for p in P]
    stockcnt=lambda v:23-v if v>20 else 3
    cutlist=[(i,a,z,final[i])for i,(a,z)in enumerate(params) if i]
    # One in-progress schedule keeps absolute release times for empty slots
    # and absolute readiness times for occupied slots. The signed meaning is
    # unambiguous because each bucket fixes the pending inventory.
    frontier=[(1,1,0,2,0,(0,)*bins,-1,None)]
    total=trimmed=0
    solution=[];besttime=h+1
    for depth in range(8*n):
        pool={}
        def push(ao,ab,c,q,u,times,lock,prev,op):
            nonlocal besttime
            if c>h or min(ao,ab)>h+16:return
            no,nb,_,_,fees=typ[u]
            m=(depth+1-no-nb)//2
            left=4*n-m
            if not left:
                if u==0 and q==2 and c<besttime:
                    besttime=c
                    solution.append((prev,op))
                return
            if lock>=0 and no+nb==cap:
                item=stock[u][lock]
                y0,v0,w0=states[q]
                if item==2 and min(v0,w0)>20 or item==1 and max(v0,w0)<=20:return
            if m:
                bound=tail[left][q]
                maximum=bound[0]+20*c
                if maximum>20*h:return
                if left>no+nb:
                    for j,a,z,offset in cutlist:
                        v=bound[j]+(20-a)*c+a*(min(ao,ab-z)+offset-fees[j])
                        if v>20*h:return
                        if v>maximum:maximum=v
            else:maximum=int(lower*20)
            y,v,w=states[q]
            if mode==0:
                slope=max(0,max(ao,ab)-c-8)
                score=maximum+.18*slope-.66*m+.06*abs(ao-c)
            else:
                lead=(no+nb)*7
                slope=.75*ao+.25*ab-c-lead
                charge=max(0,slope-4)*1.2+abs(slope)*.33
                score=maximum+charge+2.5*(no+nb)-.62*m
                if mode==2:score+=.4*c+.25*(ao-lead)
                if mode==3:score+=1.1*c+.33*(ao-lead)
                if mode==4:score+=.3*c+1.1*(ao-lead)
            # One state dominates a second schedule when all its times are
            # earlier and the same actions are available to both operators.
            free=stock[u]
            canonical=[]
            for j,d in enumerate(times):
                if d:
                    if free[j]:
                        if m and d<=c+dist[y][j]:d=0
                    elif d<=min(ao+move[j][0],ab+move[j][1]):d=0
                canonical.append(d)
            times=tuple(canonical)
            key=(y,stockcnt(v),stockcnt(w),u,lock)
            t1=c+v if v<=20 else 0
            t2=c+w if w<=20 else 0
            clock=(ao,ab,c,t1,t2,*times)
            bucket=pool.setdefault(key,[])
            for row in bucket:
                if all(a<=b for a,b in zip(row[0],clock)):return
            bucket[:]=[row for row in bucket if any(a>b for a,b in zip(clock,row[0]))]
            node=(ao,ab,c,q,u,times,lock,(prev,op))
            bucket.append((clock,score,node))
        for ao,ab,c,q,u,times,lock,prev in frontier:
            no,nb,put,take,_=typ[u]
            m=(depth-no-nb)//2
            y,v,w=states[q]
            served=(m-stockcnt(v)-stockcnt(w))//4
            if m+no+nb<4*n:
                for i,bowl,target in put:
                    if bowl and served+nb>=n or not bowl and m-served+no>=3*n:continue
                    ready=max(times[i],(ab if bowl else ao)+move[i][bowl])
                    if ready>h-3:continue
                    news=times[:i]+(ready+feed,)+times[i+1:]
                    push(ready+k.link[walls[i],O],ready+k.link[walls[i],B],c,q,target,news,i,prev,('make',i,bowl))
            for i,bowl,target in take:
                if lock>=0 and lock!=i:continue
                got=max(times[i],c+dist[y][i]if m else 0)
                news=times[:i]+(got+1-feed,)+times[i+1:]
                for j,old in enumerate((v,w)):
                    if (old<=20)!=bool(bowl):continue
                    done=got+deliver[i][j]
                    if bowl:
                        done=max(done,c+old)+sell[j]
                        val=23;place=X
                    else:val=old-1;place=P[j]
                    other=v if j else w
                    if other<=20:other=max(0,other-(done-c))
                    nextq=idx[(place,other,val)if j else(place,val,other)]
                    push(ao,ab,done,nextq,target,news,-1,prev,('take',i,j))
        total+=len(frontier)
        if not pool:break
        rows=sorted((q for bucket in pool.values()for q in bucket),key=itemgetter(1))
        trimmed+=max(0,len(rows)-width)
        if verbose and depth%8==6:print('layer',depth,len(rows),rows[0][1],flush=True)
        if mode and len(rows)>width and cap>=2:
            ends=[0,0]
            limits=[int(width*split),width-int(width*split)]
            frontier=[];extras=[]
            for clock,value,q in rows:
                level=int(sum(typ[q[4]][:2])>=2)
                if ends[level]<limits[level]:
                    frontier.append(q);ends[level]+=1
                elif len(extras)<width:extras.append(q)
                if len(frontier)==width:break
            if len(frontier)<width:frontier.extend(extras[:width-len(frontier)])
        else:
            frontier=[q for clock,v,q in rows[:width]]
    path=[]
    if solution:
        p=solution[-1]
        while p:
            p,q=p;path.append(q)
    return tuple(reversed(path)),lower,total,trimmed


def realize(k,z,feed,schedule,h):
    s,t=z[feed],z[1-feed]
    A=[];C=[]
    hand=z[2+feed]
    if hand not in (1,3) or z[3-feed]!=1 or z[4:]!=((23,23),()):return (),0
    release={};waiting={};pot=[0,0];count=0
    for which,i,j in schedule:
        shelf=k.bridge[i]
        if which=='make':
            if hand==3:
                if j:return (),0
                hand=1
            else:
                path,s=walk(k,s,k.plates[0]if j else k.onions[0])
                A.extend(path)
            delivery,s=walk(k,s,shelf)
            A.extend([4]*(release.get(i,0)-len(A)-len(delivery)))
            A.extend(delivery)
            assert i not in waiting
            waiting[i]=len(A)+feed,j
        else:
            start,bowl=waiting.pop(i)
            pick,t=walk(k,t,shelf)
            C.extend([4]*(start-len(pick)-len(C)))
            C.extend(pick)
            release[i]=len(C)+1-feed
            fill,t=walk(k,t,k.pots[j])
            if bowl:
                C.extend([4]*(pot[j]-len(C)-len(fill)))
                C.extend(fill)
                serve,t=walk(k,t,k.goals[0])
                C.extend(serve);pot[j]=0
                if len(C)<=h:count+=1
            else:
                C.extend(fill);pot[j]+=1
                if pot[j]==3:pot[j]=len(C)+20
    return tuple(zip_longest(C,A,fillvalue=4)if feed else zip_longest(A,C,fillvalue=4))[:h],count


if __name__=='__main__':
    from inspect_routes import D,get
    from baseline import clean
    from dynamics import step
    from screen24 import wait_memory
    import sys
    chosen=sys.argv[1:]
    for p in sorted((D/'records').glob('handoff_*.json')):
        m=p.stem.split('_')[-1]
        if chosen and m not in chosen:continue
        wait_memory();start=perf_counter()
        record,k,zs,moves=get(m)
        old=[len(x)for x in record['orders']]
        feed=int(zs[0][1] in k.feed)
        schedule,bound,n,trim=search(k,min(old)+1,feed,width=440)
        gains=[]
        for z,path,orig in zip(zs,moves,old):
            z,_=step(k,z,*path[0])
            q,est=realize(k,z,feed,schedule,399)
            served=0
            for a,b in q:
                z,h=step(k,z,a,b);served+=h
            assert est==served,(m,est,served)
            gains.append(max(0,served-orig))
        print(m,'target',min(old)+1,'relax',round(float(bound),1),'ok',bool(schedule),'gain',sum(gains),'expanded',n,'trim',trim,'cpu',round(perf_counter()-start,2),flush=True)
        clean()

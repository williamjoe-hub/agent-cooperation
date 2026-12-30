"""Episode-local coordination observations. Features are in our own seat's frame."""
from functools import lru_cache
import numpy as np

@lru_cache(128)
def geometry(k):
    food=k.onions[0];plate=k.plates[0];serve=k.goals[0]
    turns=(-k.w,k.w,1,-1)
    floor=k.floor;size=len(floor)
    edge={x:[x+d for d in turns if x+d in floor]for x in floor}
    neck={}
    for cell in floor:
        other=floor-{cell};big=0
        while other:
            stack=[other.pop()]
            for x in stack:
                for y in edge[x]:
                    if y in other:
                        stack.append(y);other.remove(y)
            big=max(big,len(stack))
        neck[cell]=size-1-big
    pots=sorted(k.pots,key=lambda c:(k.pot_cost[c],k.link[plate,c]+k.link[c,serve]))
    tasks=[food,plate,serve]+pots
    data=[size,sum(len(e)for e in edge.values())*.5-size+1,sum(v>0 for v in neck.values()),max(neck.values()),sum(neck.values())/size]
    data.extend(sum(len(e)==d for e in edge.values())for d in (1,2,3,4))
    data.extend((k.link[serve,food],k.link[serve,plate],k.link[food,plate],k.link[tuple(pots)]))
    for p in pots:
        a,b,c=k.link[food,p],k.link[plate,p],k.link[p,serve]
        data.extend((a,b,c,5*a+b+c+k.link[serve,food],max(0,b+c+k.link[serve,food]-2*a)))
        for obj in (food,plate,serve):
            data.append(k.link[obj,p]-min((k.link[obj,t]+k.link[t,p]for t in k.counters),default=24))
    for x in tasks:
        access=[x+d for d in turns if x+d in floor]
        data.extend((len(access),min(neck[u]for u in access),max(len(edge[u])for u in access)))
    # Sensitivity of task routes to the temporary occupation of each aisle.
    routes=[]
    for d,e in ((food,pots[0]),(food,pots[1]),(plate,pots[0]),(plate,pots[1]),(pots[0],serve),(pots[1],serve),(serve,food)):
        essential={a for a in floor if k.dist[e][4*a]+k.dist[d][4*a]<=k.link[d,e]+2}
        routes.append(essential)
        data.extend((len(essential),sum(neck[x]>0 for x in essential)))
    for j,t in enumerate(routes):
        for r in routes[:j]:
            data.append(len(r&t))
    return tuple(data),tuple(tasks),neck,turns

def aligned(z,i):
    if not i:return z
    return z[1],z[0],z[3],z[2],z[4],z[5]

class Record:
    def __init__(self,k,i):
        self.k=k;self.i=i;self.zs=[]
    def note(self,z):
        self.zs.append(z)
    def vector(self):
        k=self.k;zs=self.zs;t=len(zs)-1
        data,tasks,neck,turns=geometry(k)
        pos=zs[-1];s,q,h,g,ts,items=pos
        vector=list(data);vector.extend([self.i,t,len(items),sum(x[1]==3 for x in items)])
        for a in tasks[3:]:
            val=ts[k.pots.index(a)]
            vector.extend((max(0,val-20),min(val,20),val==0,val==23))
        for i,v in enumerate((s,q)):
            vector.extend(k.dist[m][v]for m in tasks)
            vector.extend(pos[i+2]==kind for kind in (1,3,5,9))
            vector.extend((neck[v//4],len({p//4 for p in k.moves[v][:4]})))
        for i in (0,1):
            pieces=[]
            counts={}
            dry=age=still=back=0;last=-2
            progress=0
            for a,b in zip(zs,zs[1:]):
                u,v=a[i],b[i];x,y=u//4,v//4
                o=a[1-i]//4
                raw=a[2+i];new=b[2+i]
                counts[y]=counts.get(y,0)+1
                changed=raw!=new;cell=x+turns[u%4]if changed else -1
                feed=raw==3 and changed and cell in k.pots
                serve=raw==9 and changed and cell in k.goals
                scoop=raw==5 and new==9
                age=0 if changed else age+1
                dry=0 if feed or serve or scoop else dry+1
                still=still+1 if x==y else 0
                if feed or scoop or serve:progress+=1
                dx=abs(x%k.w-o%k.w);dy=abs(x//k.w-o//k.w)
                pieces.append((x!=y,u!=v,changed,raw==1,raw==3,raw==5,raw==9,still>=4,age>=14,dry>=22,
                        cell in k.onions,cell in k.plates,feed,scoop,serve,cell in k.counters,
                        x!=y and y==last,x==y and u==v and not changed,
                        dx+dy==1,dx+dy<=2 and x==y and not changed,neck[x]>0,neck[x]>0 and x==y,
                        a[2]==a[3] and raw!=1,y==o,raw==3 and all(n<=20 for n in a[4]),
                        raw==5 and all(n>=12 for n in a[4]),raw==5 and v==u and not changed,
                        a[4][0]==0 or a[4][1]==0,
                        raw==3 and x==y and not changed,raw==1 and x==y and not changed))
                if x!=y:last=x
            A=np.asarray(pieces,dtype=np.float32)
            vector.extend((len(counts)/len(k.floor),max(counts.values())/t,min(dry,80),min(still,32),min(age,42),progress/t))
            vector.extend(A.mean(0))
            vector.extend(A[-36:].mean(0))
        return np.asarray(vector,np.float32)


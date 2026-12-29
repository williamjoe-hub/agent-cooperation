"""Offline relaxation: count minimum work for all required ingredient and service trips."""
from functools import lru_cache
from collections import deque
from itertools import product
from statistics import mean
from math import ceil

class Loads:
    def __init__(self,k):
        self.k=k
        self.direct=k.onions+k.plates+k.goals+k.pots
        self.faces=faces={c:tuple(s for s,d in k.dist[c].items() if d==1)for c in k.dist}
        shelves=[c for c in k.counters if len(faces[c])>1]
        halls=[(f,h)for c in shelves for f in faces[c]for h in faces[c]if f!=h]
        incoming={s:[]for s in k.moves}
        for s,motion in k.moves.items():
            for t in motion[:4]:
                incoming[t].append((s,1))
        self.tables={}
        for price in (0,1,2):
            prev={s:r[:]for s,r in incoming.items()}
            for f,g in halls:prev[g].append((f,price))
            for c in self.direct:
                # The first handoff pays two interactions in actor time, and
                # at least one tick on the ingredient's own dependency chain.
                d=dict(k.dist[c])
                queue=deque(d)
                while queue:
                    s=queue.popleft()
                    for y,v in prev[s]:
                        if d[y]>d[s]+v:
                            d[y]=d[s]+v;queue.append(y)
                self.tables[c,price]=d
        self.task={(a,c,q):min(self.tables[c,q][s]for s in faces[a])for a in self.direct for c in self.direct for q in (0,1,2)}
        o,b,x=self.direct[:3]
        self.payload=tuple(3*self.task[o,p,2]+self.task[b,p,2]+self.task[p,x,2]for p in k.pots)
        self.reserve=tuple((self.task[a,o,0],self.task[a,b,0])for a in k.pots+k.goals)

    def caps(self,z,H=400):
        k=self.k
        o,b,x=self.direct[:3]
        first=min(self.tables[o,0][p] for p in z[:2])
        out=[]
        for p in k.pots:
            delay=25 if len(self.faces[p])>1 else 27
            # Even with perfect restocking the same cook needs four ticks
            # between two deposits into this pot. One cook must deposit twice.
            opener=first+self.task[o,p,1]+4+20+self.task[p,x,1]
            out.append(max(0,1+(H-opener)//delay))
        return out

    def upper(self,z,H=400,base=0,details=False):
        k=self.k
        o,b,x=self.direct[:3]
        a,b1=self.caps(z,H)
        costs=list(self.reserve)+[(self.tables[o,0][s],self.tables[b,0][s])for s in z[:2]]
        order=sorted(range(len(costs)),key=lambda i:costs[i][1]-costs[i][0])
        hint=-1
        for n in range(a+b1,base,-1):
            beats=False
            for l in range(max(0,n-b1),min(n,a)+1):
                r=n-l
                total=l*self.payload[0]+r*self.payload[1]
                if total>2*H:continue
                origins=[3*l,3*r,n-1,1,1]
                for retire,count in enumerate(origins):
                    if not count:continue
                    origins[retire]-=1
                    need=n
                    load=total
                    for j in order:
                        u,v=costs[j];c=origins[j]
                        plates=min(c,need);need-=plates
                        load+=u*(c-plates)+v*plates
                    origins[retire]+=1
                    if load<2*H+1:
                        if details:return n,(l,r),load
                        return n
                    if n==base+1 and (hint<0 or load<hint):hint=load
        if details:return base,None,hint
        return base

if __name__=='__main__':
    from inspect_routes import get,D
    import json
    data=json.loads((D/'s30.json').read_text())
    for m,row in data.items():
        r,k,starts,moves=get(int(m))
        L=Loads(k)
        expected=[a+b for a,b in zip(row['baseline'],row['gains'][-1])]
        cap=[L.upper(z)for z in starts]
        assert all(x>=y for x,y in zip(cap,expected)),(m,cap,expected)
        print(m,round(mean(expected),3),round(mean(cap),3),round(mean(cap)-mean(expected),3),L.caps(starts[0]),flush=True)


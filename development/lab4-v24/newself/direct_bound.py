"""Offline upper bound for no-shelf routes, dropping intervening movement conflicts.

A cook not acting now retains the optimistic number of ticks to each of their
possible next interactions. Vectors with the same residuals are equivalent.
An event advances the residuals, resets the acting cook's position, and changes
the corresponding pot. Every physically feasible direct route is represented.
"""
import numpy as np
from functools import lru_cache
from collections import deque
from time import perf_counter
from cadence24b import INV,POT

def solve(states, edges, ptr, rank, cap=36):
    """Minimize completion time for each remaining order count and physical role.

    Picking, passing and filling all increase the potential. Only a delivery
    can decrease it, and that edge uses the preceding order-count layer.
    """
    n = len(states)
    q = np.asarray(rank, dtype=np.int32)
    src, dst, reward, d, flip = edges.T.copy()
    ptr = np.asarray(ptr, dtype=np.int32)
    elem = np.arange(len(edges), dtype=np.int64)
    cost = (d.astype(np.int64) << 32) + elem
    hi = np.r_[ptr[1:], len(edges)]
    levels = []
    indices = np.argsort(-q, kind="stable")
    seq = np.argsort(-q[src], kind="stable")
    counts = np.bincount(q)[::-1]
    start = acc = 0
    for num in counts:
        if not num:
            continue
        index = indices[start : start + num]
        start += num
        sizes = hi[index] - ptr[index]
        pos = np.cumsum(sizes) - sizes
        length = int(pos[-1] + sizes[-1])
        choose = seq[acc : acc + length]
        acc += length
        # If both cooks interact in one tick, player zero acts first.
        disallow = d[choose] == 0
        base = (dst[choose] - reward[choose] * n) * 2
        off = np.column_stack((base + flip[choose], base + 1 - flip[choose]))
        weight = np.column_stack((cost[choose], cost[choose] + disallow * (900 << 32)))
        levels.append((index, off, weight, pos))
    size = (cap + 2, n, 2)
    eta = np.full(size, 10000, dtype=np.int32)
    first = np.full(size, -1, dtype=np.int32)
    eta[:2] = 0
    tab = eta.ravel()
    for j in range(2, cap + 2):
        for index, offset, weight, start in levels:
            val = tab[j * n * 2 + offset].astype(np.int64)
            val = (val << 32) + weight
            mins = np.minimum.reduceat(val, start)
            eta[j, index] = np.minimum(mins >> 32, 10000)
            first[j, index] = mins & 0xFFFFFFFF
        if eta[j].min() > 400:
            break
    return eta[1 : j + 1], first[1 : j + 1]



class Direct:
    def __init__(self,k,starts,contact=True,compress=True):
        self.k=k
        O,B,X=k.onions[0],k.plates[0],k.goals[0]
        P=k.pots
        faces={c:[s for s,d in k.dist[c].items()if d==1]for c in (O,B,X,*P)}
        prev={x:[]for x in k.moves}
        for s,move in k.moves.items():
            for y in move[:4]:
                prev[y].append(s)
        ops=[]
        for at,has,after,pot in [(O,1,3,0),(B,1,5,0),(X,9,1,3),(P[0],3,1,1),(P[1],3,1,2),(P[0],5,9,1),(P[1],5,9,2)]:
            for f in faces[at]:
                d={f:1};q=[f]
                for x in q:
                    for y in prev[x]:
                        if y not in d:d[y]=d[x]+1;q.append(y)
                ops.append((at,f,has,after,pot,d))
        self.ops=ops
        N=list(range(len(ops)))
        jobs={h:[i for i in N if ops[i][2]==h]for h in (1,3,5,9)}
        # Don't permit simultaneous use of the same standing tile. For a
        # later pickup, an interaction tick follows the movement tick.
        stand=[o[1]//4 for o in ops]
        wait=[]
        for y in N:
            f=ops[y][1]
            entry=any(z//4!=f//4 for z in prev[f])
            wait.append((2 if entry else 3) if contact else 0)
        # At tick t a previous actor used the same tile and cannot leave
        # until t+1. A different pose requiring a subsequent turn costs t+3.
        floor=[[wait[y] if stand[x]==stand[y]else 0 for y in N]for x in N]
        self.floor=floor
        allmoves=[[ops[y][5][ops[x][1]]for y in N]for x in N]
        self.allmoves=allmoves
        self.jobs=jobs
        self.vector=vector=[]
        lookup={}
        def intern(hand,times):
            key=(hand,times)
            j=lookup.get(key)
            if j is None:
                j=lookup[key]=len(vector)
                vector.append(key)
            return j
        full=[intern(ops[x][3],tuple(allmoves[x][y]for y in jobs[ops[x][3]]))for x in N]
        @lru_cache(None)
        def move(j,d,x):
            hand,times=vector[j]
            return intern(hand,tuple(max(floor[x][y],t-d)for t,y in zip(times,jobs[hand])))
        self.plate=[]
        for o in ops:
            h=o[3];pose=o[1]
            self.plate.append(tuple(k.dist[c][pose] if h==5 else k.dist[B][pose]+k.link[B,c]for c in P))
        @lru_cache(None)
        def lower(j):
            hand,times=vector[j]
            if hand==5:return tuple(min(dt for dt,y in zip(times,jobs[5])if ops[y][0]==c)for c in P)
            if hand==1:return tuple(min(dt+k.dist[c][ops[y][1]]for dt,y in zip(times,jobs[1])if ops[y][0]==B)for c in P)
            return (k.link[B,P[0]],k.link[B,P[1]])
        self.idx=idx={}
        self.states=states=[]
        self.rank=rank=[]
        def create(x,j,v,w):
            if compress and (0<v<=20 or 0<w<=20):
                a,b=self.plate[x];c,d=lower(j)
                if 0<v<=20 and v<=a and v<=c:v=0
                if 0<w<=20 and w<=b and w<=d:w=0
            key=(x,j,v,w)
            n=idx.get(key)
            if n is None:
                if len(states)>=240000:raise OverflowError("offline graph limit")
                n=idx[key]=len(states);states.append(key)
                rank.append(INV[ops[x][3]]+INV[vector[j][0]]+POT[v]+POT[w])
            return n
        self.root=[]
        for z in starts:
            initial=[]
            for r in (0,1):
                peer=intern(1,tuple(ops[y][5][z[1-r]]for y in jobs[1]))
                for x in jobs[1]:
                    d=ops[x][5][z[r]]
                    j=move(peer,d,x)
                    initial.append((d,create(x,j,23,23),r))
            self.root.append(initial)
        ptr=[];edges=[]
        options={}
        for i,(x,j,v,w) in enumerate(states):
            ptr.append(len(edges))
            for flip,other,main in ((0,j,full[x]),(1,full[x],j)):
                hand,times=vector[main]
                for delay,y in zip(times,jobs[hand]):
                    pot=ops[y][4]
                    if 1<=pot<=2:
                        timer=v if pot==1 else w
                        if (timer>20)!=(hand==3):continue
                        delta=max(delay,timer) if hand==5 else delay
                        fresh=23 if hand==5 else timer-1
                    else:
                        delta=delay;fresh=None
                    for dt in ((delta,) if delta else (0,1)):
                        a=fresh if pot==1 else (v if v>20 else max(0,v-dt))
                        b=fresh if pot==2 else (w if w>20 else max(0,w-dt))
                        nxt=move(other,dt,y)
                        target=create(y,nxt,a,b)
                        edges.append((i,target,int(pot==3),dt,flip))
            if len(edges)==ptr[-1]:edges.append((i,i,0,900,0))
        move.cache_clear();lower.cache_clear()
        self.edges=np.asarray(edges,dtype=np.int32)
        self.ptr=ptr
        self.eta,self.policy=solve(states,self.edges,ptr,rank)

    def value(self,h=400):
        out=[]
        for choices in self.root:
            times=np.minimum.reduce([self.eta[:,i,r]+d for d,i,r in choices])
            out.append(times)
        raw=np.asarray(out)
        return np.pad(raw,((0,0),(0,max(0,37-raw.shape[1]))),constant_values=10000)

    def show(self,i,n):
        choices=self.root[i]
        t,u,r=min(choices,key=lambda row:self.eta[n,row[1],row[2]]+row[0])
        k=self.k
        out=[]
        while True:
            x,j,v,w=self.states[u]
            at,f,has,after,_,_=self.ops[x]
            out.append((t,r,f//4%k.w,f//4//k.w,has,after,v,w))
            if n<=0:break
            ix=self.policy[n,u,r]
            _,u,x,dt,f=self.edges[ix]
            n-=x;t+=dt;r^=f
        return out

if __name__=='__main__':
    from inspect_routes import get,D,step
    from baseline import mem,clean
    import json,gc,sys
    selected=set(sys.argv[1:])
    previous=json.loads((D/'n30.json').read_text())
    current=json.loads((D/'n32.json').read_text())
    data={}
    for m,row in previous.items():
        if selected and m not in selected:continue
        t_start=perf_counter()
        doc,k,zs,moves=get(m)
        try:g=Direct(k,zs)
        except OverflowError:
            print(m,'oversize',flush=True);gc.collect();continue
        val=g.value()
        limit=(val<=400).sum(axis=1)-1
        checked=0
        for i,(state,path,orders) in enumerate(zip(zs,moves,doc['orders'])):
            served=0
            for t,(a,b) in enumerate(path):
                if any(act==5 and state[j]//4+(-k.w,k.w,1,-1)[state[j]%4]in k.counters for j,act in enumerate((a,b))):break
                state,r=step(k,state,a,b)
                served+=r
                if r:assert val[i,served]<=t+1,(m,i,served,t+1,val[i,served])
                if served==len(orders):
                    checked+=1
                    break
        old=np.array(row['old'])
        enhanced=old+np.maximum.reduce([np.zeros_like(old),np.array(row['later']),np.array(current[m]['late'])])
        spent=val[np.arange(16),enhanced]
        nextjob=val[np.arange(16),enhanced+1]
        print(m,len(g.states),len(g.edges),len(g.vector),'target',round(float(enhanced.mean()),3),'upper',round(float(limit.mean()),3),'room',int(np.sum(np.maximum(0,limit-enhanced))),'faster',int(np.sum(limit<enhanced)),'next',int(np.mean(nextjob)),round(perf_counter()-t_start,3),mem()[0],flush=True)
        data[m]=dict(orders=enhanced.tolist(),direct_checked=checked,upper=limit.tolist(),time=val.tolist(),states=len(g.states))
        (D/'direct_bound.json').write_text(json.dumps(data))
        del g
        clean()

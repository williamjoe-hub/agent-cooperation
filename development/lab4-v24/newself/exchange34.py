"""A second shelf may be occupied to swap materials or form an onion buffer."""
from cadence24b import Shift,Layout,market,rate,progress,bias,INV
from heapq import heappop,heappush
from time import perf_counter
from functools import lru_cache
import numpy as np


def distances(k):
    faces={c:tuple(s for s,v in k.dist[c].items()if v==1)for c in k.dist}
    sites=k.pots+k.onions+k.plates+k.goals+k.counters
    rows={}
    for c in sites:
        for x in faces[c]:
            todo=[x];D={x:1}
            for s in todo:
                for t in k.moves[s][:4]:
                    if t not in D:
                        D[t]=D[s]+1
                        todo.append(t)
            rows[x]=D
    return faces,rows


def priced(k,limit=3,slack=2):
    """Choose candidate handoffs for each *face* of the two pots."""
    faces,dist=distances(k)
    walls=[c for c in k.counters if len(faces[c])>1]
    possible={}
    for h,src,dst in ((3,k.onions,k.pots),(5,k.plates,k.pots),(9,k.pots,k.goals)):
        for i in src:
            for j in dst:
                for a in faces[i]:
                    for b in faces[j]:
                        direct=dist[a][b]
                        best=[]
                        for c in walls:
                            for f in faces[c]:
                                left=dist[a][f]
                                for g in faces[c]:
                                    if f==g:continue
                                    right=dist[g][b]
                                    cost=left+right-direct
                                    if cost>slack:continue
                                    rank=cost+.15*abs(left-right)+.04*direct-.075*dist[f][g]
                                    best.append((rank,(c,h,f,g)))
                        for rank,rec in sorted(best)[:limit]:
                            possible[rec]=min(possible.get(rec,1e6),rank)
    fixed=k.pots+k.onions+k.plates+k.goals
    poses=64-len(k.floor)-sum(len(faces[c])for c in fixed)
    covered=set();arms=[]
    for (c,h,f,g),v in sorted(possible.items(),key=lambda r:r[1]):
        if c not in covered:
            if poses<len(faces[c]):continue
            covered.add(c);poses-=len(faces[c])
        arms.append((c,h,f,g))
    return tuple(arms)


DUAL=1000000
PAIR=1000

def second(s):
    return (abs(s)%DUAL)//PAIR

def quality(z):
    q=progress(z)
    if abs(z[-1])>=DUAL:q+=INV[second(z[-1])%10]+1
    return q

def potential(z):
    q=bias(z)
    if abs(z[-1])>=DUAL:q+=INV[second(z[-1])%10]+1
    return q


class Swap(Shift):
    def __init__(self,k,arms,lag,gap,swap=3,near=4):
        super().__init__(k,arms,lag,3)
        self.gap=gap;self.swap=swap;self.near=near
        self.friends={}
        reverse={self.ix[f]:f for _,_,f,g in arms}
        reverse.update({self.ix[g]:g for _,_,f,g in arms})
        _,D=distances(k)
        possible={code for opts in self.stash.values()for y,_,_,_,code in opts}
        for code in possible:
            pick=code//10-1
            for h in (3,5,9):
                self.friends[code,h]=tuple((y,d,t,l,c)for y,d,t,l,c in self.stash[h]
                    if self.site[y]!=self.site[pick]and D[reverse[pick]][reverse[y]]<=near)
        self.fifo={}
        for code in possible:
            pick=code//10-1
            for h in (3,5,9):
                self.fifo[code,h]=tuple((y,d,t,l,c)for y,d,t,l,c in self.stash[h]
                    if self.site[y]!=self.site[pick]and D[reverse[pick]][reverse[c//10-1]]<=near)

    @lru_cache(16000)
    def jobs(self,a,b,v,w,s):
        if abs(s)>=DUAL:
            u=second(s);t=abs(s)%PAIR
            if a!=1:return ()
            if abs(s)<DUAL*2:
                if s<0:u,t=t,u
                return ((u//10-1,0,10+u%10,0,t),)
            if s>0:return ()
            return ((u//10-1,0,10+u%10,0,-t),(t//10-1,0,10+t%10,0,-u))
        rows=super().jobs(a,b,v,w,s)
        if a not in (3,5,9):return rows
        if not s:
            if b%10==5 and self.swap&1:
                return tuple(rows)+self.stash[a]
            return rows
        if s<0 and b==1 and self.swap&1 and -s%10!=a:
            fresh=DUAL+(-s)*PAIR
            return tuple(rows)+tuple((y,d,h,i,fresh+g)for y,d,h,i,g in self.friends[-s,a])
        if s>0 and self.swap&2:
            fresh=2*DUAL+s*PAIR
            return tuple(rows)+tuple((y,d,h,i,fresh+g)for y,d,h,i,g in self.fifo[s,a])
        return rows


def solve(states, edges, ptr, cap=31):
    """Minimize completion time for each remaining order count and physical role.

    Picking, passing and filling all increase the potential. Only a delivery
    can decrease it, and that edge uses the preceding order-count layer.
    """
    n = len(states)
    q = np.asarray([quality(z) for z in states], dtype=np.int32)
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



class Plan(Layout):
    def __init__(self,k,cap=90000,lag=2,sh=3,scale=1.12,gap=4,swap=3,near=4,face=False,slack=2,actor=None,custom=None):
        t0=perf_counter()
        self.k=k;self.CAP=cap
        self.beta=rate(k)*scale
        self.arms=custom if custom is not None else priced(k,sh,slack)if face else market(k,sh,slack)
        if actor is None:self.net=c=Swap(k,self.arms,lag,gap,swap,near)
        else:self.net=c=actor(k,self.arms,lag,gap)
        self.states=[];self.index={};self.offer={};self.queue=[]
        self.pending=[];self.ptr=[];self.eta=None
        for x in c.at[0]:
            for p in range(c.P):
                if c.cell[x]!=c.cell[p]:
                    z=(x,1<<(p+c.n),3,1,23,23,0)
                    self.offer[z]=-1e6
                    heappush(self.queue,(-1e6,0,0,z))
        self.geometry=perf_counter()-t0
        t1=perf_counter()
        self.connect()
        self.build=perf_counter()-t1
        t2=perf_counter()
        self.eta,self.policy=solve(self.states,self.edges,self.ptr)
        self.ptr=None
        self.policy_time=perf_counter()-t2
        if hasattr(self.net.jobs,'cache_clear'):self.net.jobs.cache_clear()

    def advance(self, limit):
        if self.eta is not None or self.queue is None:
            return
        limit = min(limit, self.CAP)
        offer, queue, states = self.offer, self.queue, self.states
        index, pending, ptr = self.index, self.pending, self.ptr
        beta = self.beta
        edges = self.net.edges
        while queue and len(states) < limit:
            _, t, n, z = heappop(queue)
            if z in index:
                continue
            index[z] = len(states)
            states.append(z)
            ptr.append(len(pending))
            used = set()
            for child, d, r, flip in edges(z):
                if child in used:
                    continue
                used.add(child)
                if child not in index:
                    tt, nn = t + d, n + r
                    rank = tt - beta * (nn + potential(child) / 27)
                    if rank < offer.get(child, 1e6):
                        offer[child] = rank
                        heappush(queue, (rank, tt, nn, child))
                pending.append((child, r, d, flip))

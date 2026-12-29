"""Rank partially explored transfer states by work still needed to place held items."""
from heapq import heappush,heappop
from vault35 import Plan as Base,split
from exchange34 import potential
class Travel:
    def __init__(self,c,weight=.36,fee=.2):
        k=c.k
        pos=[0]*c.P
        for p,i in c.ix.items():pos[i]=p
        self.rows=[]
        for p in pos:
            self.rows.append(tuple(k.dist[t][p] for t in k.onions+k.plates+k.goals+k.pots))
        self.n=c.n;self.peer={}
        self.weight=weight;self.fee=fee
        self.balance={}
        for code,receivers in c.take.items():
            tag=code%10
            self.balance[code]=min((self.rows[y][2] if tag==9 else min(self.rows[y][3:]))for y in receivers)
        self.extra={}

    def minimum(self,m):
        v=self.peer.get(m)
        if v is None:
            p=m&-m
            r=self.rows[p.bit_length()-1]
            if p!=m:
                peer=self.minimum(m-p)
                r=tuple(map(min,r,peer))
            if len(self.peer)>50000:self.peer.clear()
            self.peer[m]=v=r
        return v

    def __call__(self,z):
        x,m,a,b,v,w,s=z
        p=self.rows[x];q=self.minimum(m>>self.n)
        need=min(v,w)<22
        left=a%10;right=b%10
        if left==1:L=(min(p[:2]) if need else p[0])-4
        elif left==9:L=p[2]-5
        elif left==3:L=(min(p[3:])if (v>20)==(w>20)else p[3]if v>20 else p[4])-4
        else:L=(min(p[3:])if (v<=20)==(w<=20)else p[3]if v<=20 else p[4])-4
        if right==1:R=(min(q[:2])if need else q[0])-4
        elif right==9:R=q[2]-5
        elif right==3:R=(min(q[3:])if (v>20)==(w>20)else q[3]if v>20 else q[4])-4
        else:R=(min(q[3:])if (v<=20)==(w<=20)else q[3]if v<=20 else q[4])-4
        fee=0
        if s:
            fee=self.extra.get(s)
            if fee is None:
                fee=self.extra[s]=self.fee*sum(self.balance[i]-2 for i in split(s))
        return self.weight*(L+R)+fee

class Plan(Base):
    def __init__(self,*args,weight=.36,fee=.2,**kwargs):
        self.weight=weight;self.fee=fee;self.metric=None
        super().__init__(*args,**kwargs)

    def advance(self, limit):
        if self.eta is not None or self.queue is None:
            return
        limit = min(limit, self.CAP)
        if self.metric is None:self.metric=Travel(self.net,self.weight,self.fee)
        score=self.metric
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
                    rank = tt - beta * (nn + potential(child) / 27)+score(child)
                    if rank < offer.get(child, 1e6):
                        offer[child] = rank
                        heappush(queue, (rank, tt, nn, child))
                pending.append((child, r, d, flip))


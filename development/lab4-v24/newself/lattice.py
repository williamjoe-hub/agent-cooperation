"""Interaction paths with explicit service side and resolved traffic."""
from functools import lru_cache
from collections import deque
from duals import geometry, estimate

class Lattice:
    def __init__(self,k):
        self.k=k
        self.sh={c:tuple(s for s,v in k.dist[c].items() if v==1)for c in k.dist}
        self.shelves=tuple(c for c in k.counters if len(self.sh[c])>1)
        self.targets=k.onions+k.plates+k.pots+k.goals+self.shelves
        self.pose=tuple(s for c in self.targets for s in self.sh[c])
        self.where={s:c for c in self.targets for s in self.sh[c]}
        self.cost=geometry(k,self.pose)
        self.norm={s:s if s in self.where else (s//4)*4+next(i for i in range(4) if (s//4)*4+i not in self.where) for s in k.moves}
        self.cellmask=sum(1<<x for x in k.floor)
        self.by={x:tuple(sorted(k.floor,key=lambda c:self.cost.get((4*c,x),9999) if c!=x//4 else 0))for x in self.pose}
        self.route=lru_cache(8192)(self._route)
        self.follow=lru_cache(8192)(self._follow)
        self.pair=lru_cache(24576)(self._pair)
        self.bycell=tuple((1<<x)for x in range(max(k.floor)+1))
        self.directions=(-k.w,k.w,1,-1)
        self.approach={(s,g):next((u for u,x in enumerate(moves[:4]) if self.cost.get((x,g))==self.cost.get((s,g),9999)-1),5) for s,moves in k.moves.items() for g in self.pose}

    def _route(self,s,g,release):
        a=[]
        nxt=self.approach
        moves=self.k.moves
        while s!=g:
            op=nxt[s,g]
            if op>=4:return ()
            s=moves[s][op]
            a.append((op,s))
        if len(a)<release:a.extend([(4,s)]*(release-len(a)))
        return tuple(a)+((5,s),)
    def _follow(self,t,y,old,first):
        w=self.k.w
        f=self.cellmask
        stack=[]
        bits=1<<(t//4)
        for _,s in first:
            nxt=s//4
            r=1<<nxt
            stack.append((old,nxt,bits))
            free=bits&~r
            u=free|(free<<w)|(free>>w)|(free<<1)|(free>>1)
            if bits&r:u|=((r<<w)|(r>>w)|(r<<1)|(r>>1))&~(1<<old)
            bits=u&f&~r
            if not bits:return ()
            old=nxt
        for p in self.by[y]:
            if bits>>p&1:break
        out=[]
        for old,nxt,bits in reversed(stack):
            if p==old:bits&=~(1<<nxt)
            if bits>>p&1:op=y%4 if p==y//4 else 4
            else:
                for op,d in enumerate(self.directions):
                    if bits>>(p-d)&1:
                        p-=d
                        break
            out.append(op)
        seq=[]
        for op in reversed(out):
            t=self.k.moves[t][op]
            seq.append((op,t))
        return tuple(seq)

    def _pair(self,s,t,x,y,l,r):
        A=self.route(s,x,l);B=self.route(t,y,r)
        n=min(len(A),len(B))
        if not n:return ()
        a=s//4;b=t//4
        def package(A,B,n):
            return self.norm[A[n-1][1]],self.norm[B[n-1][1]],tuple((A[j][0],B[j][0])for j in range(n))
        for i in range(n):
            p,q=A[i][1]//4,B[i][1]//4
            if p==q or p==b and q==a:break
            a,b=p,q
        else:return (package(A,B,n),)
        out=[]
        if len(A)<=len(B)+4 or len(A)<=12:
            F=self.follow(t,y,s//4,A)
            if F:out.append(package(A,F,len(A)))
        if len(B)<=len(A)+4 or len(B)<=12:
            F=self.follow(s,x,t//4,B)
            if F:out.append(package(F,B,len(B)))
        return tuple(out)


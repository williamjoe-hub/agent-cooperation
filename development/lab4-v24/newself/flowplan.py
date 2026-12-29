"""Layered event search using a worker-time and material credit relaxation."""
from functools import lru_cache
from operator import itemgetter
from dynamics import step
from duals import estimate
from lattice import Lattice
import math

class Routes(Lattice):
    def __init__(self,k,blend=.65,take=2,stock=2):
        super().__init__(k)
        vals,gain,w,cost,it=estimate(k)
        self.price=vals={x:float(v)for x,v in vals.items()}
        self.gain={(s,h):row[0][0]for (s,h),row in gain.items()}
        self.w=w
        self.eta=vals['meal']
        self.O=k.onions[0];self.B=k.plates[0];self.X=k.goals[0]
        self.blend=blend
        self.take=take
        self.stock=stock
        self.pi=pi={p:i for i,p in enumerate(k.pots)}
        self.credits=[]
        for p in k.pots:
            self.credits.append([(23-r)*vals[p] if r>20 else 3*vals[p]+vals['hot',p]*(20-r)*.05 for r in range(24)])
        self.normals=[]
        self.masks={s:tuple(sorted(self.sh[c],key=lambda t:self.cost[s,t]))for c in ()for s in k.moves}
        self.mask={(s,c):tuple(u for u in sorted(self.sh[c],key=lambda t:self.cost[s,t]) if self.cost[s,u]<=k.dist[c][s]+2) for s in k.moves for c in self.targets}
        self.spot={s: i for i,p in enumerate(k.pots)for s in self.sh[p]}
        self.relay=lru_cache(8192)(self._relay)
        self.dest=lru_cache(16384)(self._dest)
        self.prior=lru_cache(24576)(self._prior)
        self.expand=lru_cache(32768)(self._expand)
    def _relay(self,s,t,h):
        k=self.k;ds=self.cost
        G=k.goals if h==9 else k.pots
        x=self.price
        out=[]
        for c in self.shelves:
            a,b=*self.sh[c][:2],
            for a in self.sh[c]:
                l=ds[s,a]
                if l>11:continue
                for b in self.sh[c]:
                    if a==b:continue
                    v=ds[t,b]
                    score=min(l+k.dist[g][b]-k.dist[g][s] for g in G)
                    if score>3:continue
                    merit=score+.23*l+.30*v-.7*(x[a,1,'state']+x[h,c]-self.w*l-self.gain[s,h])
                    out.append((merit,a,b,c))
        out.sort()
        return tuple((a,b,c)for _,a,b,c in out[:self.take])
    def _dest(self,s,h,other,ts,it):
        k=self.k
        menus=[]
        if h==1:
            onions=sum(a==3 for _,a in it)+(other==3)
            bowls=sum(a==5 for _,a in it)+(other==5)
            need=sum(max(t-20,0)for t in ts)
            allow=sum(t<=20 for t in ts)
            if need>onions or (allow and not onions and (bowls or min(ts)<11)):menus.append((self.O,0))
            if allow>bowls or 21 in ts and not bowls and onions:menus.append((self.B,0))
            for c,a in it:
                if a==9 or a==3 and (need or bowls) or a==5 and (allow or min(ts)==21):menus.append((c,0))
        elif h==3:
            menus.extend((p,0)for p,t in zip(k.pots,ts)if t>20)
            if not menus or other==5:
                menus.extend((p,30)for p,t in zip(k.pots,ts)if t<=20)
        elif h==5:
            menus.extend((p,t)for p,t in zip(k.pots,ts)if t<=20)
            if not menus:menus.extend((p,30)for p,t in zip(k.pots,ts)if t<=22)
        else:menus.append((self.X,0))
        return tuple((q,c,r)for c,r in menus for q in self.mask[s,c])
    def _prior(self,z):
        s,t,a,b,tm,it=z
        k=self.k
        v=self.credits[0][tm[0]]+self.credits[1][tm[1]]
        v+=self.gain[s,a]+self.gain[t,b]
        for c,h in it:v+=self.price[h,c]
        # Blend expected material progress with the time-value relaxation.
        regular=0.
        for r in tm:
            regular+=2.0*(23-r) if r>20 else 6.22+(20-r)*.036
        for q,g in ((s,a),(t,b)):
            if g==1:
                d=min(k.dist[self.O][q],k.dist[self.B][q] if min(tm)<=21 else 99)
                for c,h in it:d=min(d,k.dist[c][q])
                regular-=.145*d
            elif g==9:regular+=9-.15*k.dist[self.X][q]
            elif g==3:regular+=1.88-.14*min(k.dist[p][q]+(0 if r>20 else 3)for p,r in zip(k.pots,tm))
            else:regular+=1.34-.107*min(max(k.dist[p][q],r+1)for p,r in zip(k.pots,tm))
        for c,h in it:regular+=1.1 if h!=9 else 7.6
        return self.blend*v+(1-self.blend)*self.eta*regular/9
    def _expand(self,z):
        k=self.k
        s,t,a,b,ts,it=z
        A=list(self.dest(s,a,b,ts,it))
        B=list(self.dest(t,b,a,ts,it))
        stash=dict(it)
        if self.take and len(it)<self.stock:
            if a!=1:
                for x,y,c in self.relay(s,t,a):
                    if c in stash:continue
                    A.append((x,c,0))
                    if b==1:B.append((y,c,31))
            if b!=1:
                for y,x,c in self.relay(t,s,b):
                    if c in stash:continue
                    B.append((y,c,0))
                    if a==1:A.append((x,c,31))
        if not A or not B:return ()
        ends={}
        for x,j,xl in A:
            for y,q,yr in B:
                l=xl;r=yr
                if l>=30 and r>=30:continue
                if l==31 and j!=q or r==31 and j!=q:continue
                if j==q:
                    if j in stash:continue
                    if a==b and (j==self.B or j in self.shelves or (j in self.pi and (a==5 or ts[self.pi[j]]==21))):continue
                    if a!=b and j in self.shelves and min(a,b)>1:continue
                    if r==31:r=self.cost[s,x]-1
                    elif l==31:l=self.cost[t,y]
                    if j in self.pi and a==5 and b==3 and r==30:r=max(self.cost[s,x]-1,l)
                elif (j in self.shelves and q in self.shelves and a>1 and b>1 and len(it)+2>self.stock):continue
                for p,w,seq in self.pair(s,t,x,y,l,r):
                    n=len(seq)
                    if n>=30:continue
                    x0=5 if seq[-1][0]==5 else 4
                    x1=5 if seq[-1][1]==5 else 4
                    tm=tuple(max(0,v-n+1) if v<=20 else v for v in ts)
                    nxt,d=step(k,(p,w,a,b,tm,it),x0,x1)
                    if nxt[2]==a and nxt[3]==b:continue
                    if nxt in ends and len(ends[nxt][1])<=n:continue
                    ends[nxt]=(d,seq)
        return tuple((y,d,m) for y,(d,m) in ends.items())
    def search(self,z,h,width=30):
        init=(self.norm[z[0]],self.norm[z[1]])+z[2:]
        buckets=[{}for _ in range(h+1)]
        buckets[0][init]=(0,None)
        best=(0,0,None)
        vis={}
        for t,layer in enumerate(buckets):
            queue=[]
            for u,(r,prev) in layer.items():
                if vis.get(u,-1)>=r:continue
                q=self.prior(u)+self.eta*r
                if t>h-37:
                    for time in u[4]:
                        if time>20:q-=self.eta*.18*(23-time)
                        else:q-=self.eta*.05*max(0,t+time+5-h)
                    for item in u[2:4]:
                        if item==3:q-=self.eta*.17
                queue.append((q,u,r,prev))
            queue.sort(key=itemgetter(0),reverse=True)
            for _,u,r,prev in queue[:width]:
                vis[u]=r
                for v,d,m in self.expand(u):
                    end=t+len(m)
                    count=r+d
                    if end>h or vis.get(v,-1)>=count:continue
                    if d and count>best[0] or d and count==best[0] and -end>best[1]:
                        best=count,-end,(prev,m)
                    old=buckets[end].get(v)
                    if old is not None and old[0]>=count:continue
                    buckets[end][v]=count,(prev,m)
            layer.clear()
        out=[]
        u=best[2]
        while u:u,n=u;out.append(n)
        return best[:2],tuple(a for m in reversed(out)for a in m)
if __name__=='__main__':
    from inspect_routes import *
    import time
    from baseline import mem
    m=int(sys.argv[1]); N=int(sys.argv[2]);W=int(sys.argv[3])
    b=float(sys.argv[4]) if len(sys.argv)>4 else .65
    take=int(sys.argv[5]) if len(sys.argv)>5 else 2
    r,k,starts,moves=get(m)
    t=time.perf_counter()
    net=Routes(k,b,take)
    print('init',time.perf_counter()-t,'w',net.w,net.eta,mem(),flush=True)
    for i in range(N):
        z=starts[i]
        h=375
        for a,b in moves[i][:400-h]:z,_=step(k,z,a,b)
        t=time.perf_counter()
        best,p=net.search(z,h,W)
        dur=time.perf_counter()-t
        val=0
        for a,b in p:z,d=step(k,z,a,b);val+=d
        print(m,i,'base',len(r['orders'][i]),'best',best,'real',val,'time',round(dur,3),net.expand.cache_info(),mem(),flush=True)


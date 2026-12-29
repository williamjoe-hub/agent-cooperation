"""Dual clocks over full onion and service jobs, local planner experiment."""
from functools import lru_cache
from itertools import zip_longest
from operator import itemgetter
from lattice import Lattice
from dynamics import step

class Mission(Lattice):
    def __init__(self,k,relay=2,slack=1):
        super().__init__(k)
        self.pairs=tuple((c,x,y)for c in self.shelves for x in self.sh[c] for y in self.sh[c] if x!=y)
        self.slack=slack
        self.relay=relay
        self.pick=lru_cache(2048)(self._pick)
        self.jobs=lru_cache(8192)(self._jobs)
        self.pairjob=lru_cache(8192)(self._pairjob)
        self.exit=lru_cache(2048)(self._exit)
        self.path=lru_cache(8192)(self._path)
    def _path(self,s,x):
        return tuple(a for a,p in self.route(s,x,0))
    def _pick(self,s,g):
        return tuple(x for x in self.sh[g]if self.cost[s,x]<=self.k.dist[g][s]+self.slack)
    def _exit(self,s,j,bowl):
        k=self.k
        out=[]
        for p in self._pick_safe(s,k.pots[j]):
            a=self.path(s,p)
            if bowl:
                for q in self.pick(p,k.goals[0]):
                    out.append((a,self.path(p,q),q))
            else:out.append((a,(),p))
        return out
    def _pick_safe(self,s,g):
        return self.sh[g]
    def _jobs(self,s,j,bowl):
        k=self.k
        out=[]
        source=k.plates[0]if bowl else k.onions[0]
        for x in self.pick(s,source):
            first=self.path(s,x)
            for fill,sell,y in self.exit(x,j,bowl):out.append((first+fill,sell,y))
        best=min(len(a)+len(b)for a,b,c in out)
        return tuple((a,b,c)for a,b,c in out if len(a)+len(b)<=best+2)
    def _pairjob(self,s,t,j,bowl):
        k=self.k
        source=k.plates[0]if bowl else k.onions[0]
        out=[]
        for x in self.pick(s,source):
            order=self.path(s,x)
            for c,b,r in self.pairs:
                if self.cost[x,b]>12 or self.cost[t,r]>12:continue
                drop=self.path(x,b)
                get=self.path(t,r)
                for fill,sell,y in self.exit(r,j,bowl):
                    duration=len(order)+len(drop)+len(get)+len(fill)+len(sell)
                    before=min(self.cost[b,w]for w in self.sh[source])
                    after=min(k.dist[k.onions[0]][y],k.dist[k.plates[0]][y])
                    merit=duration+.35*(before+after)+.12*abs(len(order)+len(drop)-len(get)-len(fill)-len(sell))
                    out.append((merit,c,order+drop,get,fill,sell,b,y))
        out.sort()
        return tuple(out[:self.relay])
    def search(self,z,width=80,collision=False,delay=1,limit=400):
        k=self.k
        s,t=z[:2]
        levels=[(0,0,s,t,0,0,0,0,(),None,0,(s//4,),(t//4,))]
        best=(0,0,None)
        contacts=0
        @lru_cache(8192)
        def cells(s,steps):
            out=[]
            for a in steps:
                s=k.moves[s][a]
                out.append(s//4)
            return tuple(out)
        def submit(a,b,s,t,u,v,r,h,j,bowl,end,pick,init,seq,slots,prev,n,tail,tail2):
            nonlocal best
            if j==0:
                u=0 if bowl else u+1
                r=pick+20 if u==3 else pick
            else:
                v=0 if bowl else v+1
                h=pick+20 if v==3 else pick
            n+=int(bowl)
            lag=max(a,b)
            cost=.52*lag+.48*(a+b)/2
            cost+=.12*(max(0,r-lag)+max(0,h-lag))-.95*n
            key=(s,t,u,v,max(-3,min(3,(a-b+2)//4)))
            if key in pool and pool[key][0]<=cost:return
            left,right=seq
            if collision:
                p,q=tail+cells(init[0],left),tail2+cells(init[1],right)
                u0,u1=p[0],q[0]
                m=min(len(p),len(q))
                for idx in range(1,m):
                    l,r1=p[idx],q[idx]
                    if l==r1 or l==u1 and r1==u0:return
                    u0,u1=l,r1
                tail=p[m-1:]
                tail2=q[m-1:]
            prefix=(prev,seq)
            if bowl and (n,-end)>best[:2]:
                best=(n,-end,prefix)
            pool[key]=(cost,(a,b,s,t,u,v,r,h,slots,prefix,n,tail,tail2))
        for depth in range(88):
            pool={}
            for a,b,s,t,u,v,r,h,slots,prefix,n,tail,tail2 in levels:
                if max(a,b)>=limit:continue
                for j,stock,ready in ((0,u,r),(1,v,h)):
                    bowl=stock==3
                    for i in (0,1):
                        x,y,p,q=(s,t,a,b)if not i else(t,s,b,a)
                        for first,sell,goal in self.jobs(x,j,bowl):
                            pick=max(p+len(first),ready)
                            end=pick+len(sell)
                            if end>limit or end>q+32:continue
                            left=first[:-1]+(4,)*(pick-p-len(first))+(5,)+sell
                            if i:
                                submit(q,end,y,goal,u,v,r,h,j,bowl,max(q,end),pick,(s,t),((),left),slots,prefix,n,tail,tail2)
                            else:
                                submit(end,q,goal,y,u,v,r,h,j,bowl,max(q,end),pick,(s,t),(left,()),slots,prefix,n,tail,tail2)
                        if not self.relay:continue
                        for _,c,drop,get,fill,sell,l,g in self.pairjob(x,y,j,bowl):
                            old=dict(slots).get(c,0)
                            place=max(p+len(drop),old+1-i)
                            got=max(q+len(get),place+i)
                            pick=max(got+len(fill),ready)
                            end=pick+len(sell)
                            if end>limit:continue
                            delivered=tuple((x,d)for x,d in slots if d>place and x!=c)+((c,got),)
                            left=(4,)*(place-p-len(drop))+drop
                            right=(4,)*(got-q-len(get))+get+(4,)*(pick-got-len(fill))+fill+sell
                            if i:
                                submit(end,place,g,l,u,v,r,h,j,bowl,end,pick,(s,t),(right,left),delivered,prefix,n,tail,tail2)
                            else:
                                submit(place,end,l,g,u,v,r,h,j,bowl,end,pick,(s,t),(left,right),delivered,prefix,n,tail,tail2)
            if not pool:break
            levels=[row[1]for row in sorted(pool.values(),key=itemgetter(0))[:width]]
        seq=[]
        p=best[-1]
        while p:p,row=p;seq.append(row)
        actions=[[],[]]
        for left,right in reversed(seq):
            actions[0].extend(left)
            actions[1].extend(right)
        path=tuple(zip_longest(*actions,fillvalue=4))
        actual=0;coll=0
        for a,b in path:
            q,d=step(k,z,a,b)
            if k.moves[z[0]][a]//4!=q[0]//4 or k.moves[z[1]][b]//4!=q[1]//4:coll+=1
            actual+=d;z=q
        return best[:2],actual,coll,path
if __name__=='__main__':
    from inspect_routes import *
    import time,gc
    from baseline import avail,mem
    width=int(sys.argv[1]);relay=int(sys.argv[2])
    for n in sys.argv[3:]:
        while avail()<1150:time.sleep(10)
        r,k,starts,moves=get(n)
        t=time.perf_counter()
        net=Mission(k,relay)
        x,actual,coll,p=net.search(starts[0],width,True)
        print(n,len(r['orders'][0]),x,actual,coll,round(time.perf_counter()-t,3),mem(),flush=True)
        del net
        gc.collect()

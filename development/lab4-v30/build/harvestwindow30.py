"""End-of-shift reachability with a choice of all working faces of a pot."""
from functools import lru_cache
from dynamics import step,encode

# Paths include the final interaction. Changing which side of a workbench to
# approach can make the trip to the delivery station much shorter.
@lru_cache(2600)
def legs(k,s,block):
    turns=(-k.w,k.w,1,-1)
    queue=[(s,1,5)];visited={s}
    result={}
    for u,d,f in queue:
        target=u//4+turns[u%4]
        if target not in k.floor:result.setdefault(target,[]).append((d,f,u))
        for a,v in enumerate(k.moves[u][:4]):
            if v//4==block or v in visited:continue
            visited.add(v)
            queue.append((v,d+1,a if d==1 else f))
    return {c:tuple(rows)for c,rows in result.items()}
@lru_cache(6400)
def home(k,s,block):
    q=legs(k,s,block)
    return min((p for c in k.goals for p in q.get(c,())),default=(600,4,-1))
@lru_cache(24000)
def compose(k,s,block,target,source):
    # Shortest visit from s to a supply station and then to each usable face of target.
    entries={};q=legs(k,s,block)
    for c in source:
        for d,f,u in q.get(c,()):
            for extra,_,p in legs(k,u,block).get(target,()):
                dx=d+extra
                if p not in entries or entries[p][0]>dx:entries[p]=(dx,f,p,c)
    return tuple(entries.values())
def transfers(k,s,h,stock,block,p,wanted):
    if h==wanted:
        return tuple((d,f,u,0,0)for d,f,u in legs(k,s,block).get(p,()))
    if h==1:
        supply=k.plates if wanted==5 else k.onions
        return tuple((d,f,u,0,c)for d,f,u,c in compose(k,s,block,p,supply))+tuple(
            (d,f,u,1<<j,c)for j,(c,h1) in enumerate(stock)if h1==wanted
            for d,f,u,_ in compose(k,s,block,p,(c,)))
    return ()
@lru_cache(37000)
def service(k,s,h,ts,stock,block,limit,mask=3):
    # Finish an order without assuming any future work from the other cook.
    # Also check already completed deliveries held on a shelf.
    best=(999,4,-1,-1,-1)
    reach=legs(k,s,block)
    if h==9:
        d,f,u=home(k,s,block)
        return d,f,-1,-1,-1
    if h==1:
        for c,v in stock:
            if v==9:
                for d,f,u in reach.get(c,()):
                    t=d+home(k,u,block)[0]
                    if t<best[0]:best=(t,f,-1,c,-1)
    for index,p in enumerate(k.pots):
        if not mask>>index&1 or p not in reach:continue
        heat=ts[index];n=max(0,heat-20)
        if n and 21+n>limit:continue
        wants=[3]*n+[5]
        if h in (1,wants[0]):
            prev=[(0,-1,s,h,0,-1)]
        else:
            occupied=dict(stock)
            drops=sorted(row for c in k.counters if c not in occupied for row in reach.get(c,()))
            # A full hand may also be emptied at another working stove.
            if h==3:
                for j,c in enumerate(k.pots):
                    if j!=index and ts[j]>20:drops.extend(reach.get(c,()))
            prev=[(d,f,u,1,0,-1)for d,f,u in drops[:7]]
        for idx,wanted in enumerate(wants):
            out={}
            for moment,first,pose,hand,used,goal in prev:
                for d,f,u,bit,c in transfers(k,pose,hand,stock,block,p,wanted):
                    if bit&used:continue
                    hit=moment+d
                    a=f if first<0 else first
                    gc=c if goal<0 else goal
                    if wanted==5:
                        ready=moment+20 if n else heat+1
                        if first<0 and f==5 and hit<ready:a=4
                        t=max(ready,hit)+home(k,u,block)[0]
                        if t<best[0]:best=(t,a,index,gc,u)
                    elif hit+20<min(limit+1,best[0]):
                        key=(u,used|bit)
                        if key not in out or out[key][0]>hit:
                            out[key]=(hit,a,u,1,used|bit,gc)
            prev=out.values()
            if not prev:break
    return best

def forecast(k,z,i,n,block=0,mask=3):
    return service(k,z[i],z[2+i],z[4],z[5],block,n,mask)


def transition(k,z,i,a,b=4):
    return step(k,z,*((b,a)if i else(a,b)))

class Window:
    def __init__(self,i,mode):
        self.i=i;self.mode=mode;self.last=None
        self.idle=0;self.pinned=0;self.old=4
        self.eligible=False;self.start=-1;self.delivered=False
        self.history=None;self.still=0
    def see(self,k,z,t):
        i=self.i;j=1-i;x=self.last
        if x is not None:
            self.idle=self.idle+1 if x[j]==z[j]and x[j+2]==z[j+2]else 0
            self.still=self.still+1 if x[i]==z[i]and x[i+2]==z[i+2]else 0
            self.pinned=self.pinned+1 if k.moves[x[i]][self.old]//4!=z[i]//4 else 0
            if x[i+2]==9 and z[i+2]==1:
                c=x[i]//4+(-k.w,k.w,1,-1)[x[i]%4]
                if c in k.goals:self.delivered=True
        self.history=x
        self.last=z
    def move_out(self,k,z,d=0):
        i=self.i;j=1-i
        # When one cook can finish, avoid occupying that cook's next cell.
        s=z[i];q=z[j]
        if not d:d=forecast(k,z,j,32)
        if d[0]>=400 or z[2+j]==1 and min(z[4])>20:return 4
        if k.moves[q][d[1]]//4!=s//4:return 4
        blocked=forecast(k,z,j,32,s//4)
        if blocked[0]<=d[0]+1 and not self.idle:return 4
        opts=[]
        for a,p in enumerate(k.moves[s][:4]):
            if p//4 in (s//4,q//4):continue
            delay=forecast(k,z,j,32,p//4)[0]
            opts.append((delay,a))
        return min(opts)[1]if opts else 4
    def plans(self,k,z,n):
        i=self.i;j=1-i
        ans=forecast(k,z,i,n)
        if ans[0]>n:return ans
        q=z[j]//4
        if k.moves[z[i]][ans[1]]//4==q or self.pinned or self.idle>=3 and self.history is not None:
            v=forecast(k,z,i,n,q)
            if v[0]<=min(n,ans[0]+2+self.pinned+min(5,self.idle)):ans=v
        return ans
    def start_now(self,k,z,t,a):
        i=self.i;j=1-i;h=z[2+i];v=z[2+j];n=400-t
        if min(z[4])>20 and n<22 and h!=9 and not any(x==9 for c,x in z[5]):return None
        if v==9 and n<=max(3,home(k,z[j],0)[0]+1)and h!=9:return None
        d,u,index,key,side=self.plans(k,z,n)
        if d>n or a==u:return None
        early=self.mode//10;mode=self.mode%10
        if index>=0 and v==5 and z[4][index]<=20 and self.idle<7:
            m=forecast(k,z,j,n)
            if m[0]<=min(n,d+3)and m[2]==index:return None
        # There might be enough time to serve two orders, so leave the
        # normal production strategy in charge until a concrete conflict.
        if n>32 and sum(p<=20 for p in z[4])+int(v==9)>=2 and h!=9:return None
        if h!=9 and n>30 and v==3 and index>=0 and z[4][index]==21 and self.idle<3:
            if legs(k,z[j],0).get(k.pots[index],((99,),))[0][0]<=5:return None
        y,r=transition(k,z,i,a)
        if r:return None
        after=forecast(k,y,i,n-1)
        penalty=1+after[0]-d
        if mode==0:
            if after[0]<n:return None
        elif mode==1:
            if penalty<=0 or n-d>3:return None
        elif mode==2:
            if after[0]<n and (n-d>5 or penalty<=1):return None
        elif mode==3:
            if after[0]<n and penalty<=max(0,(n-d)//3):return None
        elif mode==4:
            if penalty<=0:return None
        elif mode==5:
            if after[0]<n and (n-d>2 or penalty<=0):return None
            if h!=9 and self.idle<4 and n-d>8 and n>26:return None
        if self.idle<2 and self.pinned<1 and k.moves[z[i]][u]//4==z[j]//4 and a!=4:
            if forecast(k,z,i,n,z[j]//4)[0]>n and self.mode%10!=4:return None
        self.start=t
        return u
    def finish(self,k,z,t):
        n=400-t;i=self.i;j=1-i
        d,u,index,c,s=self.plans(k,z,n)
        if d>n:
            return self.move_out(k,z)
        if z[i+2]!=9 and z[j+2]==5 and index>=0 and self.idle<4:
            alt=forecast(k,z,j,n)
            if alt[0]<d and alt[2]==index:
                plan=forecast(k,z,i,n,0,3^(1<<index))
                return plan[1]if plan[0]<=n else self.move_out(k,z,alt)
        if self.pinned>=2 and k.moves[z[i]][u]//4==z[j]//4:
            v=forecast(k,z,i,n,z[j]//4)
            if v[0]<n+1:return v[1]
            if self.pinned%3==1:return self.move_out(k,z)
        return u
    def timing(self,k,z,t,a):
        self.see(k,z,t)
        if self.start<0:
            if t<400-(32,40,45,50,56,62,69,80)[self.mode//10]:
                self.old=a;return a
            b=self.start_now(k,z,t,a)
            self.old=a if b is None else b
        else:self.old=self.finish(k,z,t)
        return self.old
def act(e,o,old,mode):
    t=o['step']
    if t<315 or e.k.bridge:return old(e,o)
    if not hasattr(e,'harvest30'):e.harvest30=Window(e.role,mode)
    w=e.harvest30
    if w.start<0:
        a=old(e,o)
        if e.active:return a
    else:a=-1
    return w.timing(e.k,encode(e.k,o),t,a)


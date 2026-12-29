"""A bounded, ordered search on event nodes with exact reachable peer masks."""
from motion29 import Motion, bits
from events25 import solve, progress, INV, POT, clock, incident
from events26 import market, rate, build, bias
from events28 import Plan as OldPlan, seeds
from functools import lru_cache
from time import perf_counter


class Shift(Motion):
    def __init__(self,k,arms,lag=1,mode=0):
        super().__init__(k,tuple(dict.fromkeys(c for c,h,f,g in arms)))
        self.fmask=(1<<self.n)-1
        self.lag=lag
        self.mode=mode
        self.stash={h:tuple((self.ix[f],0,1,0,(self.ix[g]+1)*10+h) for c,item,f,g in arms if h==item) for h in (3,5,9)}
        self.jobs=lru_cache(12000)(self._jobs)
        self.after=lru_cache(32000)(self._after)

    def translate(self,z):
        return self.ix[z[0]],1<<(self.n+self.ix[z[1]]),z[2],z[3],clock(z[4][0]),clock(z[4][1]),0

    def _after(self,x,M,y,delay):
        row=self.addr(x,M)[y]
        data=row[1]
        dt=max(row[0],delay-1)
        pre=data[min(self.limit,dt)]
        if not pre:return ()
        face=y%self.n
        post=self.shift(face,pre)
        out=[(dt+1,(post<<self.n)|(pre&self.fmask))]
        for s in range(dt+1,min(dt+1+self.lag,self.limit+1)):
            pre=data[s]
            if pre & ~post:
                post=self.shift(face,pre)
                out.append((s+1,(post<<self.n)|(pre&self.fmask)))
            else:
                post=self.shift(face,post)
        return out

    def _jobs(self,a,b,v,w,s):
        at=self.at
        act=[]
        h=a%10
        if s:
            if s<0 and a==1:
                return ((-s//10-1,0,10+(-s)%10,0,0),)
            if not self.mode or (s>0 and a!=1):
                return ()
            if s>0 and not self.mode&1:
                return ()
            if s<0 and not self.mode&2:
                return ()
        if h==1:
            need=max(v-20,0)+max(w-20,0)
            hot=(v<=20)+(w<=20)
            have=(b%10==3)+(abs(s)%10==3)
            plates=(b%10==5)+(abs(s)%10==5)
            if need>have or (hot and have<1):
                act.extend((y,0,3,0,s) for y in at[0])
            if hot>plates or not plates and min(v,w)<=21:
                act.extend((y,0,5,0,s) for y in at[1])
        elif h==3:
            if v>20:act.extend((y,0,1,1,s) for y in at[3])
            if w>20:act.extend((y,0,1,2,s) for y in at[4])
        elif h==5:
            if v<=20:act.extend((y,v,9,1,s) for y in at[3])
            if w<=20:act.extend((y,w,9,2,s) for y in at[4])
        else:
            act.extend((y,0,1,3,s) for y in at[2])
        if not s and h==a and h!=1 and (b==1 or self.mode&2 and b%10 in (3,9)):
            act.extend(self.stash[h])
        return act

    def edges(self,z):
        x,ms,a,b,v,w,s=z
        mask=ms>>self.n
        for flip,u,h,stock in ((0,a,b,s),(1,b,a,-s)):
            flag=self.n if flip else 0
            for y,rest,new,i,g in self.jobs(u,h,v,w,stock):
                V=(23 if new==9 else v-1) if i==1 else -1
                W=(23 if new==9 else w-1) if i==2 else -1
                reward=int(i==3)
                if flip and not rest and ms>>y&1:
                    child=(y,1<<(self.n+x),new,h,v if V<0 else V,w if W<0 else W,g)
                    yield child,0,reward,1
                for d,out in self.after(x,mask,y+flag,rest):
                    m=incident(v,d) if V<0 else V
                    r=incident(w,d) if W<0 else W
                    yield (y,out,new,h,m,r,g),d,reward,flip

    def reconstruct(self,seq):
        if not seq:return ()
        out=[]
        z=seq[-1][0]
        peer=next(bits(z[1]>>self.n))
        same=False
        for z,prev,d,fl in reversed(seq):
            if not d:
                assert not same and fl
                same=True
                peer=z[0]
                continue
            target=z[0]+self.n*fl
            mask=prev[1]>>self.n
            peer,moves=self.extract(prev[0],mask,target,d,peer,same)
            out.append((moves,fl^same))
            same=False
        assert not same
        role=0
        path=[]
        for moves,swap in reversed(out):
            path.extend(((q,p) for p,q in moves) if role else moves)
            role^=swap
        return tuple(path)


class Plan(OldPlan):
    def __init__(self,k,cap=60000,lag=2,sh=3,scale=1.1,mode=0,hold=0):
        t0=perf_counter()
        self.k=k
        self.arms=market(k,sh)
        self.net=c=Shift(k,self.arms,lag,hold)
        self.geometry=perf_counter()-t0
        self.beta=rate(k)*scale
        t1=perf_counter()
        roots=[(x,(-mask)<<c.n,a,b,v,w,h) for x,mask,a,b,v,w,h in seeds(c,mode)]
        self.states,self.index,self.edges,ptr=build(c,roots,cap,eta=self.beta)
        self.build=perf_counter()-t1
        t2=perf_counter()
        self.eta,self.policy=solve(self.states,self.edges,ptr)
        self.policy_time=perf_counter()-t2


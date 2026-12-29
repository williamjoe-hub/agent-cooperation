"""Two-resource flow scheduling for disconnected kitchens. A single time scale
makes the lag convention independent of the agent responsible for supply."""
from functools import lru_cache
from handoff8 import make,consume,walk
from transfer8 import realized
from dynamics import step
from operator import itemgetter
class Supply:
    def __init__(self,k):
        self.k=k
        self.onion=next(q for q,d in k.dist[k.onions[0]].items()if d==1 and q in k.feed)
        self.bridge=k.bridge
        self.seats=[next(q for q,d in k.dist[b].items()if d==1 and q not in k.feed)for b in self.bridge]
        self.sides=[next(q for q,d in k.dist[b].items()if d==1 and q in k.feed)for b in self.bridge]
        self.ends=[next(q for q,d in k.dist[p].items()if d==1 and q not in k.feed)for p in (*k.pots,k.goals[0])]
        self.data={}
        for s in self.sides+[self.onion]:
            for t in self.ends+[self.seats[0]]:
                for j in (0,1):
                    for bowl in (False,True):
                        tab=[]
                        for b,send,d,x in make(k,s,bowl):
                            _,receive,deposit,serve,y=consume(k,t,b,bowl)[j]
                            tab.append((b,x,y,d,len(receive),len(deposit),len(serve),(b,send,receive,deposit,serve)))
                        self.data[s,t,j,bowl]=tab
        self.span={}
        for t in self.ends:
            self.span[t]=[min(a[4]+a[5]for a in self.data[self.sides[0],t,j,True])for j in (0,1)]
    def plan(self,region=-1,width=1,limit=401):
        # (clock,receiver,producer pose,receiver pose,pot stages,timers,slots,chain)
        beam=[(0,0,self.onion,self.seats[0],0,0,0,0,(),None)]
        best=(0,0,None)
        for depth in range(99):
            options={}
            for a,c,s,t,v,w,rt,rt2,slots,prefix in beam:
                for j,(stage,deadline)in enumerate(((v,rt),(w,rt2))):
                    serving=stage==3
                    for b,x,y,delay,travel,fill,serve,task in self.data[s,t,j,serving]:
                        placed=a+delay
                        if not depth:
                            if region>=0 and b!=region:continue
                            placed-=1
                        for key,reserved in slots:
                            if b==key and placed<reserved:placed=reserved
                        got=max(c+travel,placed)if depth else placed
                        done=got+fill
                        if serving:
                            done=max(done,deadline)+serve
                        if done>limit:continue
                        q=(stage+1)&3
                        finish=done+20 if q==3 else 0
                        v1,w1,r1,r2=(v,q,rt,finish)if j else(q,w,finish,rt2)
                        if r1 and r1<=done+self.span[y][0]:r1=0
                        if r2 and r2<=done+self.span[y][1]:r2=0
                        hold=tuple((k,p)for k,p in slots if p>placed+4)
                        if got+1>placed+4:hold+=((b,got+1),)
                        key=x,y,v1,w1
                        chain=(prefix,(task,placed,got,done))
                        if serving:
                            n=(depth+1-v1-w1)//4
                            if (n,-done)>best[:2]:best=n,-done,chain
                        score=done+.18*placed+.11*(max(0,r1-done)+max(0,r2-done))
                        row=options.get(key)
                        if row is None:row=options[key]=[]
                        elif len(row)>=width and row[-1][0]<=score:continue
                        if width>1:
                            # Favor faster schedules while preserving tradeoffs.
                            if any(u[0]<=placed and u[1]<=done and u[6]<=r1 and u[7]<=r2 and (not u[8]or u[8]==hold) for _,u in row):continue
                        node=(placed,done,x,y,v1,w1,r1,r2,hold,chain)
                        row.append((score,node))
                        if len(row)>1:row.sort(key=itemgetter(0))
                        if len(row)>width:row.pop()
            if not options:break
            beam=[u for row in options.values()for _,u in row]
        tail=best[-1]
        jobs=[]
        while tail:
            tail,job=tail
            jobs.append(job)
        return best[:2],tuple(reversed(jobs))
    def project(self,z,jobs):
        k=self.k;feed=int(z[1]in k.feed)
        start,_=walk(k,z[feed],k.onions[0])
        if z[2+feed]==3:start=()
        end,_=walk(k,z[1-feed],jobs[0][0][0])
        lag=max(len(start)+feed,len(end)-jobs[0][2])
        x=[];y=[]
        for i,((b,p,g,f,c),placed,got,done)in enumerate(jobs):
            if not i:p=start+p[1:];g=end
            x.extend([4]*(placed+lag-feed-len(p)-len(x)))
            x.extend(p)
            y.extend([4]*(got+lag-len(g)-len(y)))
            y.extend(g)
            y.extend([4]*(done+lag-len(f)-len(c)-len(y)))
            y.extend(f);y.extend(c)
        x.extend([4]*(len(y)-len(x)))
        return tuple(zip(y,x)if feed else zip(x,y))

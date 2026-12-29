"""Online short-horizon production scheduling with predicted counter collection times."""
from functools import lru_cache
from heapq import nsmallest
@lru_cache(128)
def records(k):
    o,b,g=k.onions[0],k.plates[0],k.goals[0]
    D=k.link
    paths={p: min(D[o,c]+D[c,p]for c in k.bridge)for p in k.pots}
    private=tuple(c for c in k.counters if c not in k.bridge and any(s in k.feed for s in k.dist[c]))
    return paths,private
# mean travel factor, progress bias, handoff priorities, dish pressure, lead penalty,
# lookahead, beam, pickup penalty, asymmetry, maximum queue, carried pressure
OPTIONS={
 'line1':(1.16,2.5,.14,4.,.1,4,5,.35,.0,1,1),
 'line2':(1.08,4.,.22,3.,.0,5,7,.1,.05,2,1),
 'line3':(1.20,1.,.18,3.5,.35,5,5,.25,.0,1,0),
 'line4':(1.28,5.,.08,2.5,.12,4,7,.4,.0,1,0),
 'line5':(1.12,0.,.14,5.,.1,4,4,.20,.15,2,1),
 'line7':(1.14,3.,.18,10.,.05,4,5,0.,.11,2,4),
 'line8':(1.12,2.,.19,11.,.14,4,6,0.,.2,2,5),
 'line9':(1.14,1.,.07,12.,.18,4,5,0.,.35,2,6),
 'line0':(1.12,3.,.18,8.,.12,4,5,0.,.08,2,7),
 'line6':(1.12,2.,.12,5.,.15,6,9,.24,.16,2,1)}
class Scheduler:
    def __init__(self):
        self.goal=None;self.source=False;self.age=0;self.prev=None;self.quiet=0;self.holding=0
    def plan(self,k,z,i,t,opt):
        s,q,h,v,ts,items=z[i],z[1-i],z[2+i],z[3-i],z[4],z[5]
        inv=dict(items)
        rate,pref,phi,pressure,lead,horizon,width,arrival,care,limit,wants=opt
        o,b,g=k.onions[0],k.plates[0],k.goals[0]
        p,r=k.pots
        costs,private=records(k)
        D=k.link;d=k.dist
        raw=[20-u if u>20 else u+1 for u in ts]
        z1=-1;tb=0;occupied=[]
        def project(c,a):
            nonlocal tb,z1
            if c is not None:
                tb+=rate*(d[c][q]if z1==-1 else D[z1,c]);z1=c
            feasible=[j for j in(0,1)if(a==3)==(raw[j]<0)]
            if not feasible:return
            def trip(j):
                goal=k.pots[j]
                return rate*(d[goal][q] if z1==-1 else D[z1,goal])
            if a==3:
                j=min(feasible,key=lambda j:trip(j)-pref*raw[j])
                tb+=trip(j);z1=k.pots[j]
                raw[j]=raw[j]+1 if raw[j]<-1 else tb+20
            elif a==5:
                j=min(feasible,key=lambda j:max(tb+trip(j),raw[j])+.12*raw[j])
                tb=max(tb+trip(j),raw[j])+rate*D[k.pots[j],g];z1=g;raw[j]=-3
        if v==9:tb=rate*d[g][q];z1=g
        elif v!=1:project(None,v)
        pending=[(c,a)for c,a in items if c in k.bridge and a in(3,5)]
        while pending:
            useful=[(c,a)for c,a in pending if a==3 and min(raw)<0 or a==5 and max(raw)>0]
            if not useful:break
            task=min(useful,key=lambda x:(d[x[0]][q]if z1==-1 else D[z1,x[0]])-8*(x[1]==5 and any(0<u<=tb+7 for u in raw)))
            pending.remove(task)
            project(*task)
        # Supply time, cook time, current release point, cook location,
        # two burners (negative = raw), shelf lock, completed soups, first command.
        beam=[(0,tb,-1,z1,*raw,-1,0,0,None,0)]
        left=400-t
        initialwait=tb
        for depth in range(horizon):
            bucket={}
            for ta,tb,a0,b0,x,y,last,lock,dishes,start,penalty in beam:
                for piece,src in ((3,o),(5,b)):
                    if not depth and h!=1 and piece!=h:continue
                    if piece==3 and min(x,y)>=0 or piece==5 and max(x,y)<0:continue
                    if h!=1 and not depth:new=ta
                    else:new=ta+(d[src][s] if a0<0 else D[a0,src])
                    for c in k.bridge:
                        if depth==0 and c in inv:continue
                        issue=new+(d[c][s]if h!=1 and depth==0 else D[src,c])
                        if c==last:issue=max(issue,lock+1-i)
                        approach=rate*(d[c][q] if b0<0 else D[b0,c])
                        catch=max(issue+i,tb+approach)
                        if piece==3:
                            first=x<0 and (y>=0 or D[c,p]-pref*x<=D[c,r]-pref*y)
                            pot=p if first else r
                            done=catch+rate*D[c,pot]
                            val=x if first else y
                            updated=val+1 if val< -1 else done+20
                            dst=pot;num=dishes
                            failed=care*max(0,D[c,pot]-4)**2
                        else:
                            first=x>0 and (y<0 or max(catch+rate*D[c,p],x)+.12*x<=max(catch+rate*D[c,r],y)+.12*y)
                            pot=p if first else r
                            val=x if first else y
                            done=max(catch+rate*D[c,pot],val)+rate*D[pot,g]
                            updated=-3;dst=g;num=dishes+1
                            failed=care*max(0,D[c,pot]-4)**2
                        x2,y2=(updated,y)if first else(x,updated)
                        firstact=start or (piece,c)
                        tag=(c,dst,int(min(1,x2)),int(min(1,y2)))
                        pen=penalty+failed+.04*max(0,catch-issue-10)
                        debt=max(0,x2-done)+max(0,y2-done)
                        score=done+phi*issue+lead*max(0,done-issue-11)+.11*debt-pressure*num+pen
                        if wants>=4 and piece==5:
                            score+=.4*D[c,pot]
                            if x>0 and y>0:score+=max(0,1+D[c,pot]-D[c,r if first else p])*2.15
                        if arrival:score+=arrival*min(D[dst,c1]+D[c1,o]for c1 in k.bridge)
                        if left<70:score+=max(0,done-left)*.4-min(num,1)*3
                        if tag in bucket and bucket[tag][0]<=score:continue
                        bucket[tag]=(score,(issue,done,c,dst,x2,y2,c,catch,num,firstact,pen))
            if not bucket:break
            beam=[v[1]for v in nsmallest(width,bucket.values(),key=lambda x:x[0])]
        return beam[0][-2]
    def act(self,k,z,i,t,opt):
        s,q,h,v,ts,items=z[i],z[1-i],z[i+2],z[3-i],z[4],z[5]
        d,kf,D=k.dist,k.first,k.link
        o,b=k.onions[0],k.plates[0]
        stock=dict(items)
        free=[c for c in k.bridge if c not in stock]
        raw=[p for p,u in zip(k.pots,ts)if u>20]
        hot=[p for p,u in zip(k.pots,ts)if u<=20]
        bowls=[c for c in k.bridge if stock.get(c)==5]
        onions=[c for c in k.bridge if stock.get(c)==3]
        if self.prev:
            self.quiet=self.quiet+1 if v==self.prev[3-i]and ts==self.prev[4]else 0
            self.holding=self.holding+1 if h==self.prev[2+i]else 0
        self.prev=z
        need=sum(max(0,u-20)for u in ts)
        covered=len(bowls)+(v==5)
        missing=len(hot)>covered
        count=len(onions)+(v==3)
        if h==1:
            if self.goal is None:
                command=self.plan(k,z,i,t,opt)
                if command is not None:self.goal=command
                else:self.goal=(5 if missing else 3,None)
            due=self.goal[0]==5
            if (not hot and count<min(3,need)and not any(u==21 for u in ts)):due=False
            if not missing and (not hot and count==0 or bowls):due=False
            if missing and (need<=count or min(ts)<=2 or t>=364):due=True
            if opt[-1]>=4:
                credit=6-need+count-3*covered
                if opt[-1]<7:due=missing and (credit>=opt[-1] or min(ts)<=5 or t>=365)
                elif missing and min(ts)<=10:due=True
            src=b if due else o
            u=kf[src][s]
            if u==5:
                if not due and (count>=need and v!=5 or len(onions)>=opt[9] and opt[-1]<4):
                    self.goal=None
                    return 4
                self.goal=None
            return u
        if not free:return 4
        if h==3 and need<=count and v not in(5,9):
            if missing and not bowls:
                options=[c for c in records(k)[1]if c not in stock]
                if options:return kf[min(options,key=lambda c:d[c][s])][s]
            if self.holding<=15:return 4
        if h==5 and not hot and self.holding<=8:return 4
        if h==3 and opt[-1]>=4 and len(onions)>=opt[9] and self.holding<9:return 4
        if self.goal is None or self.goal[1] not in free:
            self.goal=self.plan(k,z,i,t,opt)
            if not self.goal:
                self.goal=(h,min(free,key=lambda c:d[c][s]+k.relay[c]))
        u=kf[self.goal[1]][s]
        if u==5:self.goal=None
        return u


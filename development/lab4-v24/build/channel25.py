"""Preserve chosen work through incidental counter activity and repeated passing conflicts."""
from functools import lru_cache
from dynamics import encode,step
from work13 import area,enact
from robust import journeys
import bridgepg24 as jobs
from road24 import future

class Runner(jobs.Watch):
    def __init__(self):
        super().__init__()
        self.quiet=0;self.untouched=0;self.churn=0;self.stir=0;self.episode=0
        self.history=[];self.recent=[];self.footprints=[]
        self.permit=0;self.cool=0;self.token=None;self.waits=0
        self.lastban=-1;self.clock=0;self.turns=0;self.cart=None
        self.corners=0;self.nfood=0;self.switch=0;self.nserved=0
        self.locked=0;self.ttl=0;self.collisions=0
    def see(self,k,z,i):
        p=self.prev;self.watch(k,z,i)
        s=z[i];q=z[1-i];h=z[i+2];g=z[3-i]
        if p is None:return
        self.quiet+=1;self.untouched+=1
        self.cool=max(0,self.cool-1);self.permit=max(0,self.permit-1)
        self.ttl=max(0,self.ttl-1)
        offsets=(-k.w,k.w,1,-1)
        for v in (i,1-i):
            if p[2+v]!=z[2+v]:
                c=p[v]//4+offsets[p[v]%4]
                if c in k.pots or c in k.goals:
                    self.quiet=0
                    if v==i and z[v+2]==1 and c in k.pots:self.nfood+=1
                    if p[v+2]==9 and c in k.goals:self.nserved+=1
                    if v!=i:self.stir=max(0,self.stir-6)
                if v!=i and c in k.counters:
                    self.stir+=3
                    self.churn+=1
        if h!=p[2+i]:self.untouched=0
        self.stir=max(0,self.stir-(self.t%5==0))
        self.history.append((s//4,q//4,h,g,int(self.clash>0)))
        if len(self.history)>42:self.history.pop(0)
        if not self.quiet:self.recent=[]
        else:
            self.recent.append((s//4,h))
            if len(self.recent)>26:self.recent.pop(0)
        if self.clash:self.collisions+=1
        if not self.since and self.hits[0]+self.hits[2]>1:
            self.permit=0
        self.lastlag=0 if q//4!=p[1-i]//4 else getattr(self,'lastlag',0)+1

def admission(k,z,i,r,mode):
    if r.t<15 or r.cool:return False
    score=r.hits[0]+r.hits[1]+r.hits[2]
    weak=score*26<r.t or r.since>37
    cyc=len(r.recent)>14 and len(set(r.recent))<=len(r.recent)*.55
    odd=min(r.err)>=.1*r.epoch
    if not odd and r.stir<9 and (r.since<58 or not cyc):return False
    high=r.stir>=6 or r.since>49 or r.still>=14
    if not weak and not high:return False
    blocked=sum(x[-1]for x in r.history[-19:])>=3
    reserved=blocked and r.untouched>5 or r.untouched>16 and cyc
    if mode%4==0:return r.quiet>=14 and (reserved or cyc or high) or high and r.stir>=6 and r.quiet>9
    if mode%4==1:return weak and (r.t>=25 or r.stir>=6) or reserved and high
    if mode%4==2:return r.quiet>=16 and (cyc or blocked or r.untouched>=18) and high
    return (r.stir>=7 and r.quiet>=8) or weak and high and (r.quiet>=18 or reserved)

@lru_cache(8192)
def outcomes(k,b,s,h,ts,it):
    return tuple(jobs.missions(k,b,s,h,ts,it,-1))

def task(k,z,i,r,horizon,mode):
    s,q,h,g,ts,it=z[i],z[1-i],z[2+i],z[3-i],z[4],z[5]
    block=q//4;options=[]
    lock=r.still>=5 or r.repeated>=10 or len(r.where)<=4 or r.stir>=6 or r.untouched>15
    stationary=lock or r.clash>0
    avoid=r.lastban if r.ttl else block
    n=1 if horizon<77 else 2
    for b in (avoid,-1):
        if b==-1 and avoid==-1 and options:break
        for job,x,route,j,c in outcomes(k,b,s,h,ts,it):
            d=len(route)
            aft=jobs.advance(ts,d,job,j)
            rest=n-int(job in (5,9))
            est=d+future(k,-1,x,aft,rest)
            charge=0;v=s;steps=0
            for m,a in enumerate(route):
                end=k.moves[v][a]
                if end//4==block:
                    charge+=max(.42,1-.032*m)*(32 if stationary else 7)
                    if m<2:charge+=4+3*r.clash
                    if r.ttl:charge+=12
                    break
                if m<3 and end//4==k.moves[q][q%4]//4 and v//4!=end//4:charge+=1.75
                if m<8 and r.repeated>=6 and r.positions.get(end//4,0)>=5:charge+=1.4
                v=end
            if b==-1 and r.ttl and avoid!=block:
                v=s
                for a in route:
                    v=k.moves[v][a]
                    if v//4==avoid:charge+=28;break
            if job==9:charge-=15.
            if job==5 and ts[j]==0:charge-=min(6,r.lock*.13)
            if j>=0 and job==g and r.held<11 and r.since<26 and ((job==3 and ts[j]==21)or job==5):
                if k.dist[k.pots[j]].get(q,90)<=d:charge+=11
            if job==3 and ts[j]==21:charge-=2.
            if mode>=4:charge+=.4*d
            options.append((est+charge+d*.055,charge,d,b,route,j,job,c))
    if not options and h in (3,5):
        stock=dict(it)
        for c in k.counters:
            if c in stock:continue
            for end,path in journeys(k,s,block).get(c,()):
                n=len(path)
                options.append((n,0,n,block,path,-1,2,c))
    return min(options) if options else None

def take_step(e,z,i,r,horizon,mode):
    k=e.k;s=z[i];q=z[1-i];h=z[i+2]
    if r.token:
        seq,j,job,c,init=r.token
        if h!=init or not seq or (j>=0 and (z[4][j]>20)!=(job==3)) or (c>=0 and c in k.counters and (dict(z[5]).get(c,1)==1)!=(job==2)):
            r.token=None
    if r.clash or (r.token and k.moves[s][r.token[0][0]]//4==q//4):
        r.waits+=1
        if r.waits<=1 and r.clash<=1 and r.still<3:return 4
        if r.waits==2 or r.clash>=2:
            r.lastban=q//4;r.ttl=22
            r.token=None
        if r.waits>=7:
            r.cool=6;r.token=None;r.permit=0;r.waits=0
            return
    else:r.waits=0
    if r.token is None:
        a=task(k,z,i,r,horizon,mode)
        if not a:return
        _,_,_,b,seq,j,job,c=a
        r.token=seq,j,job,c,h
    seq,j,job,c,_=r.token
    a=seq[0]
    if k.moves[s][a]//4==q//4 and r.waits>2 and r.still<4:return 4
    if a==5:r.token=None
    else:r.token=seq[1:],j,job,c,h
    return a

def play(e,o,old,mode=0,force=False):
    k=e.k;i=e.role
    if not hasattr(e,'channel25'):e.channel25=Runner()
    r=e.channel25
    z=encode(k,o);r.see(k,z,i)
    if r.t>=5 and admission(k,z,i,r,mode):
        r.permit=49 if mode%4!=2 else 31
    a=None
    if r.permit or r.token or force and r.t>10 and not r.cool:
        a=take_step(e,z,i,r,o['remaining'],mode)
    if a is not None:
        e.hits24=getattr(e,'hits24',0)+1
        r.move=enact(e,a)
    else:r.move=old(e,o)
    return r.move

def take(e,o,orig,last,mode):
    return play(e,o,orig,mode)


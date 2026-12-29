"""Explore a joint pose graph inferred solely from visible in-episode movement."""
from collections import Counter
from functools import lru_cache
from life import Guard as Basic

@lru_cache(256)
def distances(k,end):
    previous={}
    for a in k.moves:
        for b in k.moves[a][:4]:previous.setdefault(b,[]).append(a)
    queue=[end];dist={end:0}
    for a in queue:
        for b in previous.get(a,()):
            if b not in dist:
                dist[b]=dist[a]+1
                queue.append(b)
    return dist

def infer(k,z,y,i,last):
    r=z[1-i];b=y[1-i]
    if b!=r:return b%4
    if z[3-i]!=y[3-i]:return 4
    # When a position and facing stay the same, a deliberate wait and a
    # blocked translation may be indistinguishable. Prefer a stationary prior.
    s=z[i];p=s//4;q=r//4
    x=k.moves[s][last]//4;v=k.moves[r][r%4]//4
    if p!=x and x!=q and x==v and y[i]//4==p:return r%4
    return 4

class Guard(Basic):
    def __init__(self):
        super().__init__()
        self.feature={};self.stepcount=0
        self.place=Counter();self.persist=0;self.searches=0
        self.last_probe=None;self.avoid=Counter()
    def watch(self,k,z,i,last):
        old=self.reader.old
        super().watch(k,z,i,last)
        self.stepcount+=1
        s,b,h,g=z[i],z[1-i],z[i+2],z[3-i]
        if old:
            u,r=old[i],old[1-i]
            a=infer(k,old,z,i,last)
            prev=old[i+2],old[3-i]
            for f in ((u,r,prev),(u//4,r,prev,1),(u//4,r//4,prev,0),(r,prev)):
                row=self.feature.setdefault(f,[0]*5)
                row[a]+=1
            if old[i+2]!=h:
                self.place.clear();self.persist=0;self.avoid.clear()
            if self.last_probe and self.last_probe[:3]==(u,r,last):
                if self.last_probe[3:]!=(s,b):self.avoid[u,r,last]+=1
        self.last_probe=None
        self.place[s,b]+=1
        self.persist=max(0,self.persist-1)
    def search(self,k,z,i,cell,end,v):
        s,b,h,g=z[i],z[1-i],z[2+i],z[3-i]
        p=s//4;q=b//4;goal=end//4
        if self.reader.hand<(16,21,26,32,38)[v%5]:return
        if v<5 and self.reader.still>=5 and q==goal:return
        if not(self.persist or self.reader.still>=5 or self.rep[p,q]>=3 or self.reader.clash>=2 or self.reader.hand>=47):return
        self.searches+=1
        if not self.persist:self.persist=11
        pred=v//5%4
        bias=v//20
        loc=distances(k,end)
        status=h,g
        seen={(s,b)}
        queue=[(s,b,None,0,0,None,None)]
        best=None;chosen=None
        strong=0
        # Expand approximately one kitchen's worth of joint poses per turn.
        for a,r,first,d,punish,n1,n2 in queue:
            x=a//4;y=r//4
            if d:
                visits=self.place[a,r];freq=self.rep[x,y];earlier=self.visit[y,g,a]
                gap=loc.get(a,22)
                novelty=(.2*min(10,freq)+.55*min(4,earlier)+1.5*min(8,visits))
                if not visits:novelty-=1.2
                if not earlier:novelty-=1.8
                penalty=0
                if gap==0:penalty-=15
                if y==goal:penalty+=4
                if goal==q and y!=goal:penalty-=1.6
                if bias==0:cost=.8*d+.86*gap+novelty+penalty+punish
                elif bias==1:cost=.5*d+.38*gap+1.35*novelty+penalty+punish
                elif bias==2:cost=.45*d+.21*gap+1.75*novelty+penalty+punish
                else:cost=.42*d+.24*gap+1.5*novelty+penalty+punish+.55*min(9,self.local[x])
                rank=(cost,d,x,y,a,r)
                if best is None or rank<best:best=rank;chosen=first,n1,n2
                if gap==0:break
            if d>=11 or len(queue)>=100:continue
            keys=[(a,r,status)]
            if pred>=1:keys.append((x,r,status,1))
            if pred>=2:keys.append((x,y,status,0))
            if pred>=3:keys.append((r,status))
            move=4
            for f in keys:
                row=self.feature.get(f)
                if row:
                    move=max(range(5),key=row.__getitem__)
                    break
            target=k.moves[r][move]
            for u,child in enumerate(k.moves[a][:5]):
                xx=child//4;yy=target//4
                if xx==yy or xx==y and yy==x:
                    aa=x*4+child%4;rr=y*4+target%4
                else:aa,rr=child,target
                if (aa,rr)in seen:continue
                seen.add((aa,rr))
                add=.25*min(12,self.visits[a,r,u])+1.4*min(8,self.avoid[a,r,u])+.3*min(8,self.fail[x,y,u])
                queue.append((aa,rr,u if d==0 else first,d+1,punish+add,aa if d==0 else n1,rr if d==0 else n2))
        if chosen is not None:
            u,n1,n2=chosen
            self.last_probe=s,b,u,n1,n2
            self.haven=None;self.pulse=0;self.commands=()
            return u
    def randomize(self,k,z,i,cell,end):
        if self.option:
            u=self.search(k,z,i,cell,end,self.option)
            if u is not None:return u
        return super().randomize(k,z,i,cell,end)
    def plan(self,k,z,i,t,mode):
        self.option=mode//1000
        return super().plan(k,z,i,t,mode%1000)


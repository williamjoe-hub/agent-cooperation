"""On a narrow circuit, continue around the other side after a stalled approach."""
from functools import lru_cache
from dynamics import encode
from weather25 import Log,predict,joint
from work13 import area
from aisle25 import jobs
from freight24 import layout
MODE=0

@lru_cache(8192)
def arcs(k,s,c):
    g=layout(k)
    starts={s//4}
    routes=[]
    for f,_ in g.faces[c]:
        if s//4==f//4:
            routes.append((f,(5,) if f==s else(f%4,5),()))
            continue
        for a,t in enumerate(k.moves[s][:4]):
            if s//4==t//4:continue
            prev=s//4
            path=[a];cells=[t//4]
            while t//4!=f//4 and len(path)<=len(k.floor):
                for b,n in enumerate(k.moves[t][:4]):
                    if n//4!=t//4 and n//4!=prev:
                        prev,t=t//4,n
                        path.append(b)
                        cells.append(t//4)
                        break
                else:break
            if t//4==f//4:routes.append((f,tuple(path+[f%4,5]),tuple(cells)))
    return tuple(routes)

class Courier(Log):
    def __init__(self):
        super().__init__()
        self.head=[]
        self.tangle=0
        self.lane=[]
        self.track=[]
        self.jammed=0
        self.road=None
        self.crop=0
        self.plate=0
        self.goal=0
        self.hunger=0
        self.handoff=0
        self.block=0
    def look(self,k,z,i):
        old=self.prev
        self.see(k,z,i)
        if old is None:return
        x,y=z[i]//4,z[1-i]//4
        self.hunger=self.hunger+1 if min(z[4])==0 else 0
        if old[2+i]!=z[2+i]:
            self.lane.clear();self.track.clear();self.tangle=0;self.jammed=0
        if y!=old[1-i]//4:
            self.head.append((old[1-i]//4,y));self.head=self.head[-4:]
        self.plate+=int(old[3-i]==5 and z[3-i]==9)
        self.goal+=int(old[3-i]==9 and z[3-i]==1)
        self.crop+=int(old[3-i]==3 and z[3-i]==1)
        turn=len(self.track)>=2 and self.track[-2]==x and self.track[-1]!=x
        self.track=(self.track+[x])[-10:]
        self.tangle=max(0,self.tangle-1)+3*turn+4*bool(self.clash)
        self.jammed=self.jammed+1 if self.clash else 0
        self.block=max(0,self.block-1)

def travel(k,z,i,r,mode):
    s,q,u,v,ts,it=z[i],z[1-i],z[2+i],z[3-i],z[4],z[5]
    choices=jobs(k,u,v,ts,it,r.peer_hand)
    if not choices:return
    paths=[]
    for c,fee,eta in choices:
        for f,path,cells in arcs(k,s,c):
            duration=max(len(path),eta+1)
            hit=next((t for t,x in enumerate(cells)if x==q//4),99)
            danger=0
            if hit<99:
                forecast=0
                b=predict(k,z,1-i,r.style)
                ahead=k.moves[q][b]//4
                previous=s//4 if hit==0 else cells[hit-1]
                if ahead==previous or r.head and r.head[-1][0]==cells[min(hit+1,len(cells)-1)]:
                    forecast+=6
                danger=max(2,6-hit)+forecast+.8*min(5,r.tangle)
                if mode in(1,3):danger+=7
                if hit==len(cells)-1 and v==1 and u==1 and c in k.onions:danger*=.6
            elif cells and r.head and r.head[-1][1]==q//4 and r.head[-1][0]in cells[:3]:
                danger+=1.5
            score=duration+fee+danger
            if u==1 and c in k.plates:
                score-=min(r.hunger*.22,5)
                if v==5 and len([t for t in ts if t<=20])<2:score+=8
            if u==3 and c in k.pots and v==3 and ts[k.pots.index(c)]==21 and k.dist[c][q]<duration:score+=10
            paths.append((score,danger,len(path),c,path))
    if not paths:return
    _,danger,n,c,path=min(paths)
    return c,path

def route(k,z,i,r,mode):
    s,q,u,v,ts,it=z[i],z[1-i],z[2+i],z[3-i],z[4],z[5]
    if r.lane:
        if r.road in k.pots:
            t=ts[k.pots.index(r.road)]
            if (u==3 and t<=20)or(u==5 and t>20):r.lane.clear();return
        if r.road in k.plates and u==1 and (min(ts)>20 or max(ts)>20 and v==5):r.lane.clear();return
        if r.clash>=2:
            r.lane.clear()
            r.block=3
            return
    if not r.lane:
        if r.block or r.t<10 or min(r.fail)<max(2,.116*r.t):return
        age=r.last_hand
        if mode in (0,1):
            if age<12 and not (age>=6 and r.tangle>=6):return
        elif mode in (2,3):
            if age<15 and not (age>=10 and r.clash>=1):return
        elif mode==4:
            if age<12 or u!=1:return
        elif mode==5:
            if age<16 and r.tangle<8:return
        elif mode==6:
            if age<8 and r.tangle<4:return
        if u==5 and min(ts)>0 and age<19:return
        if u==3 and max(ts)<=20:return
        if u==1 and min(ts)>20 and min(ts)==21 and v==3 and age<20:return
        info=travel(k,z,i,r,mode)
        if not info:return
        c,path=info
        if not path:return
        r.road=c
        pose=s
        for a in path:
            r.lane.append((pose,a))
            pose=k.moves[pose][a]
        r.lane.reverse()
    pose,a=r.lane[-1]
    if pose//4!=s//4:r.lane.clear();return
    if a==5 and r.road in k.pots and u==5 and ts[k.pots.index(r.road)]>0:return 4
    if a<4 and k.moves[s][a]//4==q//4 and r.clash:
        r.lane.clear()
        r.block=2
        return
    r.lane.pop()
    return a

def choose(e,o,old):
    k=e.k;i=e.role
    if area(k)!=1:return old(e,o)
    if not hasattr(e,'turnpike25'):e.turnpike25=Courier()
    r=e.turnpike25
    z=encode(k,o)
    r.look(k,z,i)
    a=route(k,z,i,r,MODE)
    return r.send(e,o,old,a)


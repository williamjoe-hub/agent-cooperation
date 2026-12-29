"""Prevent face-to-face standstills on a lane with no passing cell."""
from functools import lru_cache
from dynamics import encode
from track25 import Track
from work13 import enact
from aisle_guard26 import pockets,critical,clear,want
from atrium25 import degree

@lru_cache(64)
def chutes(k):
    ret=[]
    for gate,inside,dep,dist,edges,faces in pockets(k):
        if max(dep.values())<2 or max(faces.values(),default=0)<2:continue
        exclusive=[]
        for pos in faces:
            if all(s//4 in dep and dep[s//4]>0 for s,d in k.dist[pos].items() if d==1):
                exclusive.append(pos)
        if exclusive:ret.append((gate,inside,dep,dist,edges,faces,tuple(exclusive)))
    return tuple(ret)
def needs(k,z,j,urgent):
    h=z[j+2];o=z[3-j];t=z[4]
    if h==9:return k.goals
    if h==1:
        if o!=5 and min(t)<=(16 if urgent else 9):return k.plates
        if max(t)>20:return k.onions
        return k.plates if o!=5 else ()
    return tuple(p for p,w in zip(k.pots,t) if (w>20)==(h==3))
class Turn:
    def __init__(self):
        self.w=Track();self.release=-1;self.before=-1;self.streak=0
        self.committed=0;self.passed=0
    def decide(self,k,z,i,t,act,v):
        w=self.w
        x=z[i]//4;y=z[1-i]//4;s=z[i];q=z[1-i]
        h=z[2+i];b=z[3-i]
        d=k.moves[s][act]//4
        before=w.before
        if w.strong(7) or min(w.bad)<max(2,.098*w.n):return
        for gate,inside,dep,dist,edges,faces,exclusive in chutes(k):
            dx=dep.get(x,-dist[x]);dy=dep.get(y,-dist[y])
            pred=dep.get(d,-dist[d])
            if dx<0 or act==5:continue
            if dy>dx:
                # We are outside. Free the entrance before trying to do a job inside.
                if t==self.release or w.still>=13 and w.dry>18:continue
                if pred<dx:continue
                if dx>0:
                    if any(k.dist[p][s]<=2 for p in needs(k,z,i,True))and w.blocked<2:continue
                    return edges[x]
                if pred>0 or w.blocked or w.dry>=4:
                    return clear(k,s,y,inside,h,b,z[4])
            elif dx==0 and pred>0 and dy<0:
                # Only one cook can reverse out. Defer entry when a faster cook will
                # need a station beyond ours before the round trip is over.
                other=needs(k,z,1-i,True)
                intent=[p for p in other if p in exclusive]
                if not intent:continue
                ours=[p for p in needs(k,z,i,True) if p in faces]
                depth=min((faces[p] for p in ours),default=max(dep.values()))
                approaching=before and dist.get(before[1-i]//4,0)>dist[y]
                far=k.moves[q][q%4]//4
                heading=dist.get(far,99)<dist[y]
                risk=dist[y]<=min(9,depth*2+2)and (heading or approaching or dist[y]<=3)
                if h==9 and b!=9 and v<2:risk=dist[y]<=2 and (approaching or heading)
                if self.release>t or w.still>8 or w.dry>31:continue
                if risk:
                    side=clear(k,s,y,inside,h,b,z[4])
                    if side is not None:
                        self.streak+=1;self.before=t
                        if self.streak>=4:self.release=t+9;self.streak=0
                        return side
            elif dx>0 and dy<dx and pred>=dx:
                if v and w.dry>9 and dy>=0 and w.nochange>=7 and w.still>=2 and w.blocked<1:
                    if not any(p in faces and faces[p]>=dx for p in needs(k,z,i,True)):
                        return edges[x]
        if self.before+12<t:self.streak=0
    def send(self,e,a):
        x=enact(e,a)
        if hasattr(e,'connected26'):e.connected26.last=x;e.connected26.route=[]
        if hasattr(e,'rivers25'):e.rivers25.last=x;e.rivers25.route=[]
        if hasattr(e,'track25'):e.track25.last=x
        if hasattr(e,'driver24'):e.driver24.move=x
        if hasattr(e,'coast26'):e.coast26.pick=-1
        e.yields27=getattr(e,'yields27',0)+1
        return x

def play(e,o,old,v=1):
    if e.surface24 is not None or not e.response.unseen or e.k.bridge or not critical(e.k)or not chutes(e.k):return old(e,o)
    if not hasattr(e,'admission27'):e.admission27=Turn()
    a=e.admission27;w=a.w;z=encode(e.k,o);t=o['step']
    w.observe(e.k,z,e.role,t)
    move=int(old(e,o))
    if not e.active and t>=7:
        u=a.decide(e.k,z,e.role,t,move,v)
        if u is not None and move!=u:move=a.send(e,u)
    w.last=move
    return move
def trial(e,o,old,etc):
    return play(e,o,old,int(etc[0]))

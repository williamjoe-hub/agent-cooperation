"""Exploration of reachable poses for long stalls at the one-cell workstations."""
from pathlib import Path
import sys
from functools import lru_cache
from collections import Counter
sys.path.insert(0,str(Path(__file__).resolve().parent/'supper'/'agent'))
import tureen24 as veteran
from brigade24 import face,WALL

@lru_cache(384)
def accessible(k,s,block):
    seen={s}
    queue=[(s,-1,0)]
    for pose,action,steps in queue:
        for a,r in enumerate(k.moves[pose][:4]):
            if r//4==block or r in seen:continue
            seen.add(r)
            queue.append((r,a if steps==0 else action,steps+1))
    return tuple(queue[1:])

class Guard(veteran.Guard):
    def __init__(self):
        super().__init__()
        self.stationary=0
        self.clear=0
        self.no_progress=0
        self.probes=0
        self.visit=Counter()
        self.rep=Counter()
        self.history=Counter()
        self.early=None
        self.sweep=0
        self.move_limit=0
        self.breakaway=0
        self.checked=None
        self.load=0
    def watch(self,k,z,i,last):
        old=self.reader.old
        super().watch(k,z,i,last)
        j=i^1
        s,b,h,g=z[i],z[j],z[i+2],z[j+2]
        p=s//4;q=b//4
        if old:
            if old[2:]!=z[2:]:self.stationary=0
            else:self.stationary+=1
            if old[i+2]!=h:
                self.visit.clear();self.rep.clear()
                self.sweep=self.move_limit=self.probes=0
            if z[4]!=old[4] or any(z[a]==1 and old[a]==9 for a in (2,3)):
                self.no_progress=0
            else:self.no_progress+=1
            if old[j+2]==3 and g!=3 and face(old[j])in k.pots:
                self.load+=1
        self.history[q,g,h,s]+=1
        self.visit[q,g,s]+=1
        self.rep[p,q]+=1
        self.breakaway=max(0,self.breakaway-1)
        if self.sweep and self.checked!=q:self.sweep=0
        if self.move_limit:self.move_limit-=1
    def randomize(self,k,z,i,cell,end):
        s,b,h,g=z[i],z[1-i],z[i+2],z[3-i];p=s//4;q=b//4
        variant=self.mode%20
        if variant==0:return
        minimum=(17,23,32,42,55)[variant%5]
        debt=self.reader.hand
        if debt<minimum:return
        static=self.reader.still>=3
        repeating=self.rep[p,q]>=4 or self.reader.clash>=2
        busy=q==end//4 and cell in (9,61,17,6)
        corridor=(q in (13,22,31,40,49,48,47,50,46) and p in (13,22,31,40,49,48,47,50,46))
        if variant<5 and not busy:return
        if variant<10 and not static:return
        if variant>=10 and not (static or repeating):return
        if not (busy or repeating or self.sweep or corridor or debt>=minimum+10):return
        if self.move_limit and not self.sweep:return
        if not self.sweep:
            self.sweep=(12,15,20,25)[variant//5]
            self.checked=q
            self.move_limit=self.sweep+5
        options=accessible(k,s,q)
        if not options:return
        def rank(job):
            u,a,d=job;x=u//4
            seen=self.visit[q,g,u]
            past=self.history[q,g,h,u]
            local=self.local[x]
            extra=self.rep[x,q]
            if self.mode//20%3==0:return (seen,d,.08*local+.05*past,u)
            if self.mode//20%3==1:return (seen,.45*d+.31*min(8,extra)+.2*min(4,past),u)
            return (seen,.4*d+.52*min(12,extra)+.2*min(6,past)-.15*(x%9),u)
        chosen=min(options,key=rank)
        self.sweep-=1
        self.probes+=1
        self.haven=None;self.pulse=0;self.commands=()
        return chosen[1]
    def execute(self,k,z,i,end,cell):
        if z[i]//4!=end//4:
            u=self.randomize(k,z,i,cell,end)
            if u is not None:return u
        return super().execute(k,z,i,end,cell)
    def plan(self,k,z,i,t,mode):
        self.mode=mode
        return super().plan(k,z,i,t)

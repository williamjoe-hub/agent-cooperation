"""Prevent extended periods without any productive action, regardless of a teammate's motion."""
from rescue27 import direct,leave,send,Track,encode,prompt
class Remedy:
    def __init__(self):
        self.w=Track();self.takeover=-1;self.blocker=-1;self.frozen=False
        self.stopped=-999;self.taps=0;self.sold=0
    def choice(self,k,z,i,t,u,mode):
        w=self.w;s=z[i];h=z[2+i];q=z[1-i];r=z[3-i];y=q//4
        if w.dry==0 and t>0:
            if self.takeover>0 and self.frozen and y==self.blocker and w.still>20 and r==self.held:
                pass
            else:
                self.takeover=-1
        if self.takeover>0 and self.frozen and (self.blocker!=y or self.held!=r):
            self.takeover=-1
        if self.takeover<0:
            if w.strong(8) and w.dry<63:return
            stuck=w.still>=22 and w.nochange>=22 and w.dry>=29
            delay=(54,43,55,45,35,37)[mode]
            if w.dry<delay and (not stuck or mode==2):return
            if r==5 and min(z[4])<=20 and w.still<32 and w.dry<52:return
            if t-self.stopped<=14:return
            self.takeover=t;self.blocker=y;self.held=r;self.frozen=stuck;self.taps+=1
        now=t-self.takeover
        blocked=direct(k,s,h,z[4],z[5],y)
        if blocked[0]<900:
            if now>=22 and not self.frozen and mode<4:
                self.takeover=-1;self.stopped=t;return
            return blocked[1]
        if w.still<6:
            fast=direct(k,s,h,z[4],z[5],0)
            if fast[0]<900 and w.blocked<2:return fast[1]
        if w.dry>=41 and mode in (1,3,5):
            span=now%23
            if mode>=3 and 6<span<17:return prompt(k,z,i,now//23+self.taps,span)
            if span<6:return leave(k,s,y,(now//23+self.taps)%3)
        return
def play(e,o,old,mode):
    if e.k.bridge:return old(e,o)
    if not hasattr(e,'drought27'):e.drought27=Remedy()
    c=e.drought27;t=o['step'];z=encode(e.k,o);w=c.w
    w.observe(e.k,z,e.role,t)
    a=int(old(e,o))
    if not e.active and t>=29:
        u=c.choice(e.k,z,e.role,t,a,mode)
        if u is not None and a!=u:a=send(e,u)
    w.last=a
    return a
def trial(e,o,old,etc):return play(e,o,old,int(etc[0]))


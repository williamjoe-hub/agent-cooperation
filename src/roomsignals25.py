"""Per-episode motion evidence for choosing between self-service and divided work."""
from collections import Counter
from brigade24 import face,BITS
import numpy as np

class Signals:
    def __init__(self):
        self.steps=0;self.v=[0]*29
        self.old=None;self.prev=None
        self.positions=Counter();self.pairs=Counter();self.poses=Counter()
        self.still=0;self.peak=0;self.hold=0;self.maximum=0
        self.time=[0]*4;self.stops=[0]*4;self.prog=[0]*4
        self.same=[0]*4;self.closer=[0]*4
    def watch(self,k,z,i,last):
        old=self.old;self.old=z
        if old is None:return
        j=1-i
        s,b,h,g,pots,it=old[i],old[j],old[2+i],old[2+j],old[4],old[5]
        p=s//4;q=b//4
        a,c=z[i],z[j];w=c//4
        self.steps+=1
        v=self.v
        self.positions[q]+=1;self.pairs[q,w]+=1;self.poses[b]+=1
        idx=0 if g==1 else 1 if g==3 else 2 if g==5 else 3
        self.time[idx]+=1
        if q==w:
            self.still+=1;self.peak=max(self.peak,self.still)
            self.stops[idx]+=1
        else:self.still=0
        if z[2+j]==g:
            self.hold+=1;self.maximum=max(self.maximum,self.hold)
        else:self.hold=0
        effect=z[2+j]!=g
        block=q==w and k.moves[b][c%4]//4!=w and (c!=b or p==face(c))
        v[0]+=int(effect);v[1]+=int(b==c and not effect)
        v[2]+=int(block)
        v[3]+=int(q==w and b!=c and not block)
        v[4]+=int(k.moves[s][last]//4!=a//4)
        v[5]+=int(face(b)==p);v[6]+=int(q%9<=2)
        v[7]+=int(q%9==4);v[8]+=int(q%9>=6)
        v[9]+=int(q==10);v[10]+=int(q==52);v[11]+=int(q==16)
        v[12]+=int(q in(15,31,33));v[13]+=int(q in(46,47,48,49,50,51))
        v[14]+=int(self.prev==w and w!=q)
        v[15]+=int(w!=q and c%4==b%4)
        self.prev=q
        if effect:
            f=face(b)
            v[16]+=int(f in k.counters)
            v[17]+=int(f in BITS)
            v[18]+=int(f==9);v[19]+=int(f==61)
            v[20]+=int(f in k.pots);v[21]+=int(f==17)
        else:
            if g==1:
                targets=[9]+[x for x,y in it if y in(3,9)]
                if min(pots)<=20:targets+=[61]+[x for x,y in it if y==5]
            elif g==3:
                targets=[d for d,r in zip(k.pots,pots)if r>20]
            elif g==5:
                targets=[d for d,r in zip(k.pots,pots)if r<=20]
            else:targets=[17]
            if targets:
                before=min(k.dist[x][b]for x in targets)
                after=min(k.dist[x][c]for x in targets)
                self.prog[idx]+=int(after<before)
                self.closer[idx]+=int(after>before)
                v[22]+=int(after==before)
                v[23]+=int(after>before)
                v[24]+=int(after<before)
                v[25]+=int(after==before==1)
                v[26]+=int(after>before and not block)
                v[27]+=int(after==before and not block and q!=w)
            else:v[28]+=1
    def features(self,r):
        t,loss,drought,delay,same,frozen,clash,quiet,fed,cups,held,sold,takes,since,static,pg,rules,fit,warm,margin,wp,sp=r
        n=max(1,self.steps)
        basic=[min(1.5,t/112),min(1,32/t),loss/t,pg*.001,rules*.001,fit*.001,warm*.001,margin*.001,wp*.001,sp*.001,
               (warm-fit)*.001,(pg-rules)*.001,min(1.,fed),min(1.,cups),min(1.,held),min(1.,sold),min(1.,takes),
               fed*10/t,cups*10/t,takes*10/t,static/t,since/t]
        motion=[self.peak,self.maximum,len(self.positions),len(self.poses),len(self.pairs),max(self.positions.values(),default=0),max(self.poses.values(),default=0),max(self.pairs.values(),default=0)]
        basic.extend(x/n for x in motion+self.v+self.time+self.stops+self.prog+self.closer)
        return basic


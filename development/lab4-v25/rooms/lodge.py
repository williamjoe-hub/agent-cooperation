"""Hold the stove-side job until the other cook has actually crossed the passage."""
from press import Planner as Prior
from tureen24 import retreat
class Planner(Prior):
    def __init__(self,opt):
        super().__init__(opt)
        self.pad=None;self.lease=0;self.faraway=0;self.mode=opt
        self.claim=0;self.queue=0;self.lastwork=0
    def watch(self,k,z,i,last):
        old=self.reader.old
        super().watch(k,z,i,last)
        if not old:return
        j=1-i;q=z[j]//4
        if old[i+2]!=z[2+i]:self.pad=None;self.lease=0
        self.claim=max(0,self.claim-1)
        if self.pad is not None:
            self.lease-=1
            self.faraway=self.faraway+1 if q!=10 else 0
            self.queue=max(self.queue,q//9)
            enough=(q%9>=4 or self.faraway>=17 or self.queue>=5 and self.faraway>=10)
            if self.lease<=0 or enough or old[j+2]==3 and z[3-i]==1:
                self.pad=None;self.claim=17 if enough else 5
    def source(self,k,z,i,cell,end,option):
        s,b,h,g=z[i],z[i^1],z[2+i],z[3-i];q=b//4;p=s//4
        if h!=1 or cell!=9:return
        v=option%20
        wait=(10,18,28,38,50)[v%5]
        rounds=(22,36,52,85)[v//5]
        if self.pad is None and q==10 and self.reader.still>=4 and not self.claim and self.reader.hand>=wait:
            seq=((135,132,96),(132,135,96),(135,96,133,132),(135,135,135,135),(132,132,132,132),
                 (135,205,96,132),(135,209,124,96),(135,132,205,160))[option//20%8]
            idx=self.turns[10,h]
            self.pad=seq[idx%len(seq)];self.turns[10,h]+=1
            self.lease=rounds+8;self.queue=0;self.faraway=0
        if self.pad is not None:
            self.haven=None;self.pulse=0;self.commands=()
            return retreat(k,s,q,self.pad)


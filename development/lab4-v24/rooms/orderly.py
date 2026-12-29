from turn import Guard as Solitary
class Guard(Solitary):
    def __init__(self):
        super().__init__();self.suspension=0;self.rush=0
    def limits(self,k,z,i,t,mode):
        mode%=10
        cap,avoid=super().limits(k,z,i,t,11)
        q=z[1-i]//4;g=z[3-i];h=z[i+2]
        if mode in (2,3,4,6,8):
            if self.stay>=5 and q in (13,22,31,40):cap=3
            elif q%9<=4 and (g==3 or self.loads>=2):cap=0
            elif q%9>=5 and self.cons>=36:cap=2
        if mode in (4,7):cap=1 if q%9>=5 or self.stay>=4 else 0
        if mode in (5,8):cap=3 if self.stay>=8 else 1
        return cap,avoid
    def plan(self,k,z,i,t,mode):
        return super().plan(k,z,i,t,mode+10)
    def select(self,k,z,i,t,mode):
        q=z[1-i]//4;g=z[3-i];h=z[i+2]
        if self.t<self.suspension:
            self.plans=None
            return
        if self.jam>=4 or self.copies.get(z,0)>=4 or self.debt>=22 or self.ago>=16:
            self.suspension=self.t+(8 if self.ago<24 else 16)
            self.plans=None
            return
        return self.plan(k,z,i,t,mode)
def dispatch(e,o,gate,old,book,mode):
    if not hasattr(e,'ward24'):e.ward24=Guard()
    g=e.ward24;s=e.sense24;r=e.track24;w=e.record24
    g.watch(e.k,s.previous,e.role,s.last)
    t=r.t;err=min(s.loss)
    base=17 if mode in (1,2,5) else 27 if mode in (3,4) else 40
    weak=t>=base and err>=max(3,.18*t) and (s.prob[6]>.65 or err>.47*t)
    weak=weak and (not w.held or t>=90 and 100*w.held<t)and (w.fed<max(1,t/58))
    if mode in (3,6,7)and w.fed>0:weak=False
    u=old(e,o,gate)
    if weak and not gate:
        a=g.select(e.k,s.previous,e.role,o['remaining'],mode)
        if a is not None:u=a
    else:g.plans=None
    if u is not None:e.mark24='preset'if gate else 'broader'
    return u

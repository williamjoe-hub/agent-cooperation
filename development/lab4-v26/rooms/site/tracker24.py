"""Compare action likelihoods after accounting for censored moves.
Each object belongs to one match and is discarded by reset."""
import likelihood24
class Trace:
    def __init__(self):
        self.fit=likelihood24.Est()
        self.old=None
        self.drought=self.same=self.scatter=self.t=0
        self.win=0
        self.switches=0
        self.cycle=0
        self.repeat={}
        self.seen={}
        self.branch=-1
        self.trip=0
        self.delay=0
        self.trial=0
        self.lastgood=0
        self.conflict=0
    def watch(self,k,z,i,r):
        old=self.old
        self.old=z
        if old is not None:
            self.t+=1
            j=1-i
            progress=(any((p>20 and q<p) or (q>20 and p<20) for p,q in zip(old[4],z[4]))
                     or (old[2]==9 and z[2]==1) or (old[3]==9 and z[3]==1))
            self.drought=0 if progress else self.drought+1
            self.same=self.same+1 if old[j+2]==z[j+2] else 0
            self.delay=self.delay+1 if old[j]//4==z[j]//4 else 0
            self.conflict=(self.conflict+1 if k.moves[old[i]][r.last]//4!=z[i]//4 else 0)
            if progress:
                self.repeat.clear()
                self.lastgood=self.t
            self.repeat[z]=hits=self.repeat.get(z,0)+1
            self.cycle=hits
            if self.t<=48 or self.t<128 and self.t%2==0 or self.t%8==0:
                self.fit.obs(k,old,z,i,r.last,self.t)
    def estimate(self,r,q=0):
        if self.t<9:return -1
        v=self.fit.cum;n=max(1,self.fit.n)
        g=max(range(3),key=v.__getitem__)
        b=max((3,4,5),key=v.__getitem__)
        gap=v[b]-v[g];score=v[b]/n
        rule=sum(r.prob[:3]);pg=r.prob[6]
        if min(r.loss)<=.09*r.n and gap<4 or gap<1.5 and rule>.45:return 7
        if q==0:
            if (gap>=1.8 or rule<.05)and score>=-1.24 and pg<.63:return (4,3,5)[b-3]
            if pg>.65 and min(r.loss)>.15*r.n:return 6
            return -1
        if gap<.8 and rule>.19 and min(r.loss)<.15*r.n:return 7
        if pg>.45 or score<-1.36:return 6
        return (4,3,5)[b-3]


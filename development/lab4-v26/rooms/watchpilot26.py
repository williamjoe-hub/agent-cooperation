from transpilot26 import *
@lru_cache(5)
def readchart(folder,opt):
    def one(g):
        with np.load(folder/f'g{g}-{opt}.npz',allow_pickle=False)as f:return f['keys'],f['ends']
    return (one(0),one(1))
def task26(arr,key,steps):
    groups=arr if steps>0 else arr[:1]
    if steps>0 and steps<=192:
        v=(key|steps)<<8
        a=lookup2(arr[1],v)
        if a>=0:return a
    return lookup2(arr[0],key)
def lookup2(chart,key):
    j=np.searchsorted(chart,np.uint64(key))
    if j<len(chart):
        a=int(chart[j])-key
        if 0<=a<=12:return a
    return -1
class Pilot:
    def __init__(self,chart,option):
        self.chart=chart;self.option=option
        self.job=-1;self.used=self.miss=self.finish=0
        self.until=0;self.kind=0
    def step(self,a,w,z,t):
        i=a.i;k=a.k
        s=z[i];q=z[1-i];h=z[2+i];g=z[3-i]
        if t>=self.until or h!=getattr(self,'hand',0) or a.blocked:
            self.job=-1
        if self.job>=5 and dict(z[5]).get(TASK[self.job],0)!=self.stock:self.job=-1
        if self.job==1 and (h==3)!=(z[4][1]>20):self.job=-1
        if self.job==2 and (h==3)!=(z[4][0]>20):self.job=-1
        if self.job<0:
            if a.pick>=0:return
            if t>=400-(0,30,54,70)[self.option%4]:return
            key=encode26(z,i)
            if not key:return
            self.kind=int(w.ll[1]>max(w.ll[0],w.ll[2]))
            chart=self.chart[self.kind]
            left=400-t
            v=-1
            if left<=192 and not self.option&4:
                v=lookup2(chart[1],(key|left)<<8)
                self.finish+=v>=0
            if v<0:v=lookup2(chart[0],key)
            if v<0 and self.option&8:v=lookup2(self.chart[1-self.kind][0],key)
            if v<0:
                self.miss+=1
                return
            self.used+=1
            if v==12:return 4
            self.job=v;self.hand=h
            self.until=t+21
            self.stock=dict(z[5]).get(TASK[self.job],0)
        c=TASK[self.job]
        p=paths(k,s)[c]
        u=p.first
        if u==5:
            if c in k.pots and h==5 and z[4][k.pots.index(c)]>0:return 4
            self.job=-1
            return 5
        if k.moves[s][u]//4==q//4:
            r=intend(k,q,g,h,z[4],z[5],self.kind)
            if r<0 or k.moves[q][r]//4 in (q//4,s//4):
                alt=paths(k,s,q//4).get(c,FAR)
                if alt.d<=p.d+4:return alt.first
        return u


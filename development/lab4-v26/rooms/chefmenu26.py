"""Evaluate activation rules at fixed public-state prefixes, grouped by independent teachers."""
from market26 import *
from fitpan26 import rich
class Menu:
    def __init__(self):
        d=rich();self.d=d;self.p=dict(np.load(W/'fit'/'copper_decision.npz'))
        A=d['A'];y=self.y=d['y']
        steps=self.t=np.asarray(TICKS)
        err=np.rint(A[:,:,2]*steps[None,:])
        self.has=(A[:,:,9]>.5)|(A[:,:,10]>.5)
        self.allow=(err>=4)&(err>.12*steps+.25)&(steps<=76)
        self.hasty=(err>=3)&(err>.12*steps+.25)&(steps<=76)
        self.agree=A[:,:,95]
        self.history=A[:,:,130]
        self.motion=A[:,:,131]
        self.transition=A[:,:,132]
        self.earliest=(steps>=12)&(steps<=76)&(A[:,:,2]>.2)
        self.cold=(A[:,:,3]<-.65)
        self.strong=(A[:,:,95]>-.54)
        self.true={}
        self.bad={}
        self.body={}
        self.episodes=[]
        for _,n,h in rows():
            self.episodes.append(h[:,steps-1,18])
        act=np.vstack(self.episodes)
        self.allow&=act==0;self.hasty&=act==0
    def register(self,name):
        _,_,v,b=query(name)
        assert len(b)==832
        self.b=b
        self.body[name]=np.stack([v.get(t,b) for t in TICKS],axis=1)
        assert all(t in v for t in TICKS[:9]),(name,list(v))
    def gestures(self,params,key):
        start,cut,ratio,early,slowstart,slowcut,slowopt=params
        p=self.p[key];j=p[:,:,0];t=self.t
        cross=(j>cut)&(j>ratio*(p[:,:,3]+p[:,:,4]))&(self.has|(j>.70))&(t>=start)
        cross&=self.allow
        if early==1:cross&=(self.transition>-.12)
        if early==2:cross&=(self.transition>.08)
        if early==3:cross&=((self.transition>0.)|(j>.84))
        if early==4:cross&=(~self.strong|(t>=38)|(j>.79))
        slow=(p[:,:,1]>slowcut)&(p[:,:,2]<.18)&(p[:,:,3]<.18)&(t>=slowstart)
        slow&=self.hasty if slowopt>0 else self.allow
        if slowopt==2:slow&=self.cold
        if slowopt==3:slow&=self.transition<.12
        if slowopt==4:slow&=(self.transition<-.08)|(t>=30)
        if slowopt==5:slow&=(p[:,:,0]<.10)|(t>=30)
        if slowopt==6:slow&=(self.agree<-.72)|(t>=30)
        return cross,slow
    def estimate(self,n0,n1,params,key):
        h,s=self.gestures(params,key)
        anyhit=h|s
        hit=anyhit.any(1)
        first=anyhit.argmax(1)
        classes=h[np.arange(len(hit)),first]
        big=len(self.b)
        r=np.arange(big)
        v=np.where(classes[:big],self.body[n0][r,first[:big]],self.body[n1][r,first[:big]])
        v=np.where(hit[:big],v,self.b);diff=v-self.b
        y=self.y[:big]
        nzero=(v==0).sum()
        means=[diff[y==j].mean() for j in range(3)]
        fp=[hit[self.y==j].sum()for j in range(3,5)]
        return np.array(means+[nzero,*fp,(hit&(self.y==0)).sum(),(hit&(self.y==1)).sum()])
    def objective(self,z):
        return .5*z[0]+.5*z[1]+.12*z[2]-.0030*z[4]-.035*z[5]-.005*max(0,z[3]-15)
    def grid(self,ns):
        for n in ns:self.register(n)
        a0=(20,.65,1.65,0,30,.76,0)
        for ai in ns:
            print('single',ai,flush=True)
            for t in TICKS[:9]:
                v=self.body[ai][:,list(TICKS).index(t)]
                y=self.y[:len(v)]
                print(t,[(v[y==b]-self.b[y==b]).mean().round(3).item() for b in range(3)],(v==0).sum(),flush=True)
        blocks=[]
        for tag in ns[1:]:
            own=ns[0];initial=[]
            for start,slow,opts in itertools.product((12,16,20,24,30,38),(.49,.58,.66,.76,.87,.94),range(7)):
                params=(*a0[:4],start,slow,opts)
                vals=np.stack([self.estimate(own,tag,params,k)for k in ('cv','all')])
                rank=.65*self.objective(vals[0])+.35*self.objective(vals[1])
                initial.append((rank,params,vals))
            initial.sort(key=lambda z:-z[0])
            print('base',own,tag,np.round(np.stack([self.estimate(own,tag,a0,k)for k in ('cv','all')]),4),flush=True)
            for ix in [0,6]:
                r,o,f=initial[ix];print('slow',ix,o,round(r,4),np.round(f,4),flush=True)
            candidates=[]
            opts=[initial[q][1][4:]for q in (0,4,8)]+[a0[4:]]
            for warm in itertools.product((16,20,24),(.36,.5,.58,.65,.72),(1.65,2.5,3.5,5.,7.),range(5)):
                for tail in opts:
                    p=warm+tail
                    v=np.stack([self.estimate(own,tag,p,k)for k in ('cv','all')])
                    sc=.65*self.objective(v[0])+.35*self.objective(v[1])
                    candidates.append([sc,p,v])
            candidates.sort(key=lambda x:-x[0])
            for limit in (8,16,24,100):
                for r,o,v in candidates:
                    if max(v[:,4])<=limit and max(v[:,5])==0:
                        print('selected',own,tag,limit,o,round(r,4),np.round(v,4),flush=True)
                        break
if __name__=='__main__':
    guard(4200)
    Menu().grid(sys.argv[1:])

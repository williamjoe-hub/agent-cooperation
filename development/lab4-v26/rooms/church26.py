from hearth26 import extended
from junction26 import *
def rule_choices(Z,P,level):
    t=np.array(TICKS)
    bad=np.rint(Z[:,:,2]*t)
    g=Z[:,:,3]
    advantage,pgap,rule=Z[:,:,96],Z[:,:,99],P[:,:,4]
    common=(bad<=.10*t)&(g>-.47-.6/t)
    if level==0:return common
    if level==1:return common&(advantage*t>=-2.)
    if level==2:return common&(advantage*t>=-.65)&(pgap>.40)
    if level==3:return common&(advantage*t>=-.45)&(pgap>.7)
    if level==4:return common&(advantage*t>=-1.5)&(pgap>.8)
    if level==5:return common&(pgap>.6)&(rule>.25)
    if level==6:return common&(advantage*t>1.25)&(pgap>.58)
    if level==7:return common&(advantage*t>0.)&(pgap>.65)&(rule>.18)
    if level==8:return common&(advantage*t>2.5)&(pgap>.62)&(rule>.22)
    if level==9:return common&(advantage*t>2.5)&(pgap>.8)&(bad<.06*t+.4)
    raise ValueError(level)
def bc_choices(Z,P,level):
    t=np.array(TICKS)
    bad=np.rint(Z[:,:,2]*t)
    g=Z[:,:,3]
    f,best,diff,rule,prior,bc=Z[:,:,94],Z[:,:,95],Z[:,:,96],Z[:,:,99],Z[:,:,100],P[:,:,3]
    a=(bad>=3)&(g<-.40)&(diff*t<-1.8)&(P[:,:,2]<.18)
    if level==0:return a
    if level==1:return a&(bc>.3)
    if level==2:return a&(bc>.45)
    if level==3:return a&(bc>.55)
    if level==4:return a&(bc>.38)&(prior>.39)
    if level==5:return a&(bc>.44)&(best>-.74)&(prior>.30)
    if level==6:return a&(bc>.5)&(best>-.72)&(prior>.44)
    if level==7:return a&(bc>.5)&(prior>.28)&(P[:,:,1]<.25)
    raise ValueError(level)
def analyze(d,j):
    X=d['A'];t=np.asarray(TICKS);y=d['y'];h=d['h']
    print('accuracy',np.round((j.argmax(2)==y[:,None]).mean(0),3))
    def show(c):
        a=np.where(c,t[None,:],400).min(1)
        def score(i):
            p=a[y==i]
            return int((p<400).sum())
        return str([score(i)for i in range(5)])
    for level in range(10):
        sel=rule_choices(X,j,level)
        print('rule',level,*(show(sel&(t>=start)&(t<=76)) for start in (12,20,30,38)))
    for level in range(8):
        sel=bc_choices(X,j,level)
        print('bc',level,*(show(sel&(t==start)) for start in (20,30,38)),show(sel&(t>=30)&(t<=60)))
    for label in [0,1,2,3,4]:
        q=X[y==label,4,94:]
        print('category',label,np.round(q[:,:13].mean(0),3))
def grids(d,J,o0,o1):
    _,_,v0,b=query(o0);_,_,v1,_=query(o1)
    y=d['y'];X=d['A'];steps=np.array(TICKS)
    candidates=[]
    for cut,ratio,delay,tmin,scut,extra in itertools.product((.25,.36,.46,.56,.65),(1.65,2.5,3.5,5,8),(16,20,24),(20,24,30),(.58,.66,.76,.87,.97),[1,2]):
        row=[]
        for mode in ('cv','all'):
            pred=J[mode]
            warm=fronts(X,pred,d['active'],delay,.12,.25,ratio,cut,2,4)
            f=ladder(warm,d,pred,0,tmin,scut,extra,76)
            a=assess(f,v0,v1,b,y)
            row.append(a)
        z=.6*merit(row[0])+.4*merit(row[1])
        candidates.append((z,(cut,ratio,delay,tmin,scut,extra),np.stack(row)))
    candidates.sort(key=lambda a:-a[0])
    for c in (8,16,24,99):
        found=[r for r in candidates if max(r[2][:,7]+r[2][:,12])<=c]
        if found:
            z,param,o=found[0];print(o0,o1,'limit',c,round(z,4),param,np.round(o,3),flush=True)
if __name__=='__main__':
    guard(4200)
    d=extended();d['active']=data()['active']
    for gate in sys.argv[1:]or['hearth']:
        print(gate)
        folder=W/'fit';J=dict(np.load(folder/(gate+'_decision.npz')))
        analyze(d,J['cv']);analyze(d,J['all'])
        for a in ('clove_1500','granary_1100'):
            if available()<4200:guard(4200)
            grids(d,J,a,'basilica_1200')


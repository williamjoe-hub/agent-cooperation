"""Counterfactual study of handoffs in policy control. One rollout and independent draws per episode."""
from fork25 import *
from rollinfo25 import BC
from arrival25 import Arrival,bank
from track25 import Track
from dynamics import step
import fork25
def school(m):
    if m in (2,8):
        return dict(external=deck('crew',m)+deck('past',m),trained=deck('long',m))
    return dict(trained=([f'pg24_{j}'for j in [11,13,15,16,17,19,31,32,33,34]]),
                pg=([f'pg24_{j}'for j in [12,14,18,20,21,22,35,36]]),
                warm=deck('evolve',m),cold=deck('cold',m))
def roster(m):
    return list(dict.fromkeys([name for peers in school(m).values()for name in peers]+BC+list(('balanced','delivery','patient'))))
def sims(m,kind,groups=None):
    fork25.getfamilies=school
    return Roller(m,kind,groups)
TIMES=(11,15,21,29,38,52,67,82,102,126,151,183,220)
def profile(m,name,k,p):
    file=D/'stats'/f'{m}-{name}.npz';target=path('base',m,name)
    code=sha(__file__)+sha(target)+sha(target.with_suffix('.npz'))
    if file.exists():
        with np.load(file,allow_pickle=False)as f:
            if f['sig'].item()==code:return f['a']
    tr=get('base',m,name)
    a=np.empty((len(tr),len(TIMES),16),'f')
    for l,log in enumerate(tr):
        i=int(l>=len(tr)//2)
        o=log[0]
        z=(int(o[i]),int(o[1-i]),1,1,(23,)*len(k.pots),())
        r=Track();v=Arrival()
        idx=0
        for t,step0 in enumerate(log):
            r.observe(k,z,i,t)
            v.watch(k,z,i,t,r.last)
            if t==TIMES[idx]:
                assert z[i]==step0[0] and z[2+i]==step0[2] and z[4][0]==step0[4]
                b=v.vote(k,z,i,t,m,p)
                a[l,idx,:]=[*b,t,min(r.bad),r.strong(6),r.dry,r.pause,r.still,r.nochange,r.jams,sum(w[4]for w in r.stats),r.fed,r.ready]
                idx+=1
                if idx==len(TIMES):break
            r.last=int(step0[6]);z,_=step(k,z,int(step0[6+i]),int(step0[7-i]))
    file.parent.mkdir(exist_ok=True);np.savez_compressed(file,sig=code,a=a)
    return a
def collect(m):
    k=kitchen(initial(public()[m],16))
    p=bank(B/'fit25_arrival10.npz')
    for name in roster(m):
        if not path('base',m,name).exists():continue
        if available()<3000:guard(5100)
        features=profile(m,name,k,p)
    print('data',m,flush=True)
def timing(a,mode):
    rule,bc,warm,pg,cold,t,bad,strong,dry,pause,still,hold,jams,served,fed,plated=(a[:,:,j]for j in range(a.shape[2]))
    base=(bad>=np.maximum(2,.09*t))&(strong<.5)
    stall=(dry>=25)|(pause>=8)|(hold>=27)|(still>=12)
    if mode==0:gate=pg>np.where(t<21,.81,.65)
    if mode==1:gate=(pg>.83)&(t>=21)
    if mode==2:gate=(pg>.58)|(stall&(pg>.22)&(warm<.30)&(rule+bc<.23))
    if mode==3:gate=(pg>.21)&stall&(warm<.33)&(rule+bc<.23)
    if mode==4:gate=(warm+pg+cold>.82)
    if mode==5:gate=(warm>.71)&(pg<.14)
    if mode==6:gate=(cold>.61)&(warm<.32)
    if mode==7:gate=(pg+cold>.72)&(rule+bc<.13)
    if mode==8:gate=(t>=38)&(pg>.55)
    if mode==9:gate=(t>=21)&(pg>.7)&(jams>.1*t)
    if mode==10:gate=(t>=52)&(pg+cold>.67)&((served<.022*(t-14))|stall)
    if mode==11:gate=(pg>.76)&(warm<.15)&(t>=11)&(bad>.23*t)
    return np.where(gate&base,t,400).min(1).astype(int)
def trace_t(m,actors):
    x=[]
    for name in actors:
        with np.load(D/'stats'/f'{m}-{name}.npz')as f:x.append(f['a'])
    return np.concatenate(x)
def evaluate(m,kind,tag,epochs,modes,flags,groups,study):
    u=sims(m,kind,groups)
    a=trace_t(m,u.names)
    rows=[]
    out=D/'forks'/f'probe_{study}_{tag}.json'
    if out.exists():
        j=read(out);assert j['peers']==u.names;rows=j['rows']
    old={(r['at'],r['flag'],r['mode'])for r in rows}
    data=dict(m=m,peers=u.names,ids=u.ids[:,1].tolist(),family=u.group.tolist(),
              base=u.base.tolist(),side=u.side.tolist(),source=sha(__file__),rows=rows)
    tests={k:timing(a,k)for k in modes}
    for epoch in epochs:
        if not (ACT/tag/f'net{epoch}.npz').exists():continue
        for mode,t in tests.items():
            for flag in flags:
                if (epoch,flag,mode)in old:continue
                if available()<3900:guard(5100)
                st=u.test(tag,epoch,t,flag)
                assert (st[t>=400,0]==u.base[t>=400]).all()
                rows.append(dict(at=epoch,flag=flag,mode=mode,score=st[:,0].tolist(),time=t.tolist()))
                u.show(st,(tag,epoch,mode,flag))
                save(out,data)
    return data
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('kind');ap.add_argument('ms',nargs='+',type=int)
    ap.add_argument('--tag');ap.add_argument('--groups')
    ap.add_argument('--epochs',nargs='+',type=int)
    ap.add_argument('--modes',nargs='+',type=int,default=[0,2,5,6])
    ap.add_argument('--flags',nargs='+',type=int,default=[0]);ap.add_argument('--study',default='first')
    ap.add_argument('--guard',type=int,default=5300)
    a=ap.parse_args()
    for m in a.ms:
        guard(a.guard)
        if a.kind=='collect':collect(m)
        else:evaluate(m,a.kind,a.tag,a.epochs,a.modes,a.flags,a.groups,a.study)

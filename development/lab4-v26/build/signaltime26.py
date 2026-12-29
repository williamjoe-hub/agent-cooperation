"""Visible-only posterior cutovers. The deployed classifier is evaluated without actor labels."""
from comparelook26 import *
from signalscan26 import DEST
from arrival25 import predict,bank
from signal26 import TICKS
def read_vote(m,s,actors):
    doc=read(DEST/f'set{m}.json')['episodes']
    with np.load(DEST/f'set{m}.npz')as f:x=f['x'];indices=f['index']
    names={n:j for j,(study,n,_,_)in enumerate(doc) if study==s}
    ids=np.concatenate([np.where(indices[:,1]==names[n])[0]for n in actors])
    x=x[ids].reshape(-1,8,x.shape[-1]);i=indices[ids].reshape(-1,8,indices.shape[-1])
    q=predict(x.reshape(-1,x.shape[-1]),bank(DEST/'switch.npz')).reshape(-1,8,5)
    t,bad,good,dry,active=(i[:,:,j]for j in [6,7,8,9,10])
    rule,bc,warm,pg,cold=[q[:,:,j]for j in range(5)]
    ok=(bad>=np.maximum(3,.12*t))&(good<.5)&(active==0)
    def first(cond):return np.where(ok&cond,t,400).min(1)
    return [first((warm>.82)&(t>=21)),first((warm>.57)&(t>=15)),first((warm>.94)&(t>=29)),first((warm+bc>.85)&(t>=15)&(rule<.1)),first((warm+bc>.75)&(t>=21)&(rule<.2)&(bc<.50)),first((warm>.83)&(t>=15)|(warm>.54)&(t>=29)&(dry>16)),first((pg>.76)&(t>=21)),first((pg>.53)&(t>=15)),first((bc>.7)&(t>=29)),first((warm+cold>.73)&(t>=15)&(bc<.15))]
def build(m,config):
    guard(4650)
    info=[]
    for val in config:
        n,epoch,flag,modes=val.split(':')
        info.append((n,int(epoch),int(flag),list(map(int,modes))))
    out=D/'forks'/f'signal_{m}.json'
    d=read(out)if out.exists()else {}
    for s in ['probe','scout','slate']:
        fork25.getfamilies=lambda m:groups(m,s)
        if s=='probe':
            times=read_vote(m,s,['balanced','delivery','patient','plum','tulip','orchid','jade','lake','ocean'])
            print('activation',m,[np.sum(t[:48]!=400).item()for t in times],[np.sum(t[48:]!=400).item()for t in times],flush=True)
        actor=None
        for name,ep,flag,modes in info:
            method='vigil'if name in ('pears','harvest','okra')else 'lookroom' if m==9 else 'look'
            key=f'{name}:{ep}:{flag}'
            if key not in d:d[key]={}
            for v in modes:
                line=d[key].setdefault(str(v),{})
                if s in line:continue
                if available()<3750:guard(4510)
                if not actor or method!=actor.typ:
                    actor=Roller(m,method,None,s,'atlas')
                    assert actor.test(name,ep,400)[:,2].sum()<max(4,len(actor.ids)*.15)
                    times=read_vote(m,s,actor.names)
                z=actor.test(name,ep,times[v],flag)
                y=z[:,0];gain=y-actor.base
                line[s]=[(k,len(gain[w]),int(gain[w].sum()),int((y[w]==0).sum()-(actor.base[w]==0).sum()),int((times[v][w]<400).sum()))for k,w in actor.spans.items()]
                if v==modes[-1]:print(m,s,key,v,sum(gain),flush=True)
            save(out,d)
    report(m)
def report(m,top=3,filt='',kind=1):
    f=D/'forks'/f'signal_{m}.json'
    if not f.exists():return
    d=read(f);r=[]
    for name,sel in d.items():
        if filt and not name.startswith(filt):continue
        for v,x in sel.items():
            if len(x)!=3:continue
            stats=np.zeros(6,int)
            for s,vals in x.items():
                for fam,n,g,z,t in vals:
                    j=(0 if fam=='ppo' else 1 if fam=='pg' else 2) if s=='probe' else (3 if fam=='imit'else 4)
                    stats[j]+=g;stats[5]+=z
            value=float(stats@[.67,.79,.5,1.2,1.3,-2.4])
            r.append((round(value,2),name,v,stats.tolist()))
    print(m,*sorted(r,reverse=True)[:top])
if __name__=='__main__':build(int(sys.argv[1]),sys.argv[2:])


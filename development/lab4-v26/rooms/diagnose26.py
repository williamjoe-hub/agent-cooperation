from first26 import *
from brigade24 import finish,events
def solve():
    k=kitchen(initial(public()[9],17));s,h=43,3
    for n in range(1,8):
        z=(s,h,23,23,0)
        d=finish(k,*z,n);print(n,d,finish.cache_info(),flush=True)
        if n!=6:continue
        sched=[];t=0
        while n:
            job=min(events(k,*z),key=lambda j:j[0]+finish(k,*j[1],n-(j[2]==17)))
            t+=job[0];n-=job[2]==17;z=job[1]
            sched.append(f'{t}:{job[2]}')
        print(' '.join(sched),flush=True)
def one(k,z):
    return '/'.join(map(str,[z[0]//4,z[2],z[1]//4,z[3],z[4],z[5]]))
def analyseKinds():
    report=defaultdict(Counter)
    for kind,n,x in rows():
        if kind not in ('warm','pg','aurora','mosaic','garden','raw','mate0','mate1','bc'):continue
        t=0
        for j,y in enumerate(x):
            score=y[:,10].sum()
            p=y[:,0]//4;q=y[:,1]//4
            hand=y[:,2];g=y[:,3]
            spot=int(np.argmax(np.bincount(q)))
            block=int((q==spot).sum())
            v=report[kind]
            v['n']+=1;v['s']+=score
            v['jam']+=y[:,12].sum()
            for cell in [10,52,16,31,33,15,49]:
                v[str(cell)]+=(q==cell).sum()
            v['idle']+=int(((y[:,15]>0)&(g==y[:,9])).sum())
            if score<=1:print(n,j,'score',score,'lock',spot,block,'h',Counter(g[q==spot].tolist()),'own',Counter(p.tolist()).most_common(2))
    for g,v in report.items():print(g,{k:round(n/v['n'],2)for k,n in v.items()})
if __name__=='__main__':
    guard(4200)
    solve();analyseKinds()


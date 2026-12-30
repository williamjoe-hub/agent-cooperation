"""Estimate teammate-side travel elasticities from local synthetic rollouts only."""
from gallery29check import *

def fork(a):
    budget(3220)
    spec=public()[9];k=kitchen(initial(spec,73))
    names,cases=inputs(a)
    dll=setup(names)
    acts=dll.peek29
    print(len(cases),len(names),flush=True)
    tables=collections.defaultdict(list);tie=collections.defaultdict(list)
    for b,(name,g,i,j,who,x,z,uniform) in enumerate(cases):
        if b%48==0:budget(3220)
        side=i^1
        times=np.where((x[:,3]==9)&(x[:,9]==1)&(x[:,17]==17))[0]+1
        if not len(times):continue
        for at in times[::a.stride]:
            if at>=369:continue
            for c in a.counters:
                r=x[at]
                h=tuple(map(int,r[2:4]))[::1-2*i]
                p=tuple(map(int,r[:2]))[::1-2*i]
                items={int(v%82):(3,5,9)[v//82]for v in r[20:20+min(4,r[11])]}
                if c in items:continue
                if c:items[c]=3
                s=p+h+(tuple(map(int,r[4:6])),tuple(sorted(items.items())))
                pc=0;event=0;destination=0;dt=0
                for t in range(at,at+29):
                    v=peek(acts,who,s,i,t,uniform[t]);u=int(x[t,6])
                    y,_=step(k,s,*((v,u)if i else(u,v)))
                    if s[side+2]!=y[side+2]:
                        pos=s[side]//4+(-9,9,1,-1)[s[side]%4]
                        if not event:
                            event=pos;pc=int(c>0 and event==c)
                            dt=t-at+1
                        elif pos in (6,32):
                            destination=pos;break
                    s=y
                tables[g,c].append([event==9,event==61,pc,event not in(0,9,61),int(pc and destination==32),int(pc and destination==6),dt])
                tie[name,c].append(pc)
    for (g,c),ls in sorted(tables.items()):
        print(g,c,len(ls),np.round(np.mean(ls,axis=0),3))
    print('respond',sorted([(n,c,round(float(np.mean(rows)),2))for (n,c),rows in tie.items()if np.mean(rows)>.17],key=lambda v:-v[2])[:26])
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--group',nargs='+',default=['ppo','mid','steadybc'])
    ap.add_argument('--pool',nargs='+',default=['chalk','rust'])
    ap.add_argument('--stride',type=int,default=2);ap.add_argument('--skip',type=int,default=2)
    ap.add_argument('--offset',type=int,default=0);ap.add_argument('--only',nargs='+')
    ap.add_argument('--counters',nargs='+',type=int,default=[0,12,21,30,39,14,23,41,59,60,7,26,44])
    fork(ap.parse_args())

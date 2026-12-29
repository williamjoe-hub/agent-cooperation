from rapid import *
from collections import Counter
import importlib
def play(name,t0,j,mode=48,script='restore'):
    k=kitchen(initial(public()[9],2))
    d=read(D/'gallery'/(name+'-delta.json'));seeds=d['seeds'];i=j//len(seeds);j%=len(seeds)
    tr=read(D/'gallery'/(name+f'-delta.t{i}.json'))[j]
    actor=Quick(Fixed(name,[s+2-i for s in seeds],1-i),k)
    guard=importlib.import_module(script).Guard()
    last=4;actor.rng[j].random(t0)
    for t,line in enumerate(tr):
        s,b,h,g,p,it,u,v,*_=line
        z=(s,b,h,g,tuple(p),tuple(map(tuple,it)))if i==0 else (b,s,g,h,tuple(p),tuple(map(tuple,it)))
        if t==t0:break
        guard.watch(k,z,i,last);last=u
    count=sum(row[8]for row in tr[:t0])
    events=[];hits=Counter()
    for t in range(t0,400):
        guard.watch(k,z,i,last)
        u=guard.plan(k,z,i,400-t,mode)
        if u is None:u=4
        v=actor.act(z,t,j)
        y,n=step(k,z,*((v,u)if i else(u,v)))
        count+=n
        view=(z[i]//4,z[1-i]//4,z[i+2],z[3-i],z[4],z[5],guard.plans[2]if guard.plans else -1)
        hits[view]+=1
        if y[2:4]!=z[2:4]:events.append((t,view,u,v))
        z=y;last=u
    print(name,j,i,t0,count,'events',len(events),events[-6:])
    print(hits.most_common(4))
if __name__=='__main__':
    for name,t0,j in [('pg24_15',16,1),('pg24_15',21,1),('pg24_14',27,11)]:
        play(name,t0,j,48,sys.argv[1]if len(sys.argv)>1 else'restore')


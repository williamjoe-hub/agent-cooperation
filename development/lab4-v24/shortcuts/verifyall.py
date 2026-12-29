from coverage import *
import time
def validate(m,entries,full=True):
    k=env(m)
    good={7:15,9:13,1:19}.get(m,max(len(d)for _,d,_ in entries))
    stats=collections.Counter()
    wins=collections.Counter()
    misses=[]
    total=0
    for s,u in itertools.permutations(sorted(k.floor),2):
        for a,b in itertools.product(range(4),repeat=2):
            total+=1
            z=(4*s+a,4*u+b,1,1,(23,23),())
            if not any(max(coord.distance(k,p).get(v,999)for p,v in zip(q,z[:2]))+d[good-1]<=400 for q,d,_ in entries):continue
            actions=coord.connect(k,z,entries)
            if actions is None or len(actions)>400:continue
            state=z;ds=[]
            for t,(a,b)in enumerate(actions,1):
                state,r=dynamics.step(k,state,a,b)
                if r:ds.extend([t]*r)
            if len(ds)!=good or ds[-1]!=len(actions):
                raise ValueError((m,z,len(actions),len(ds),ds))
            wins[s,u]+=1
            stats[len(actions)]+=1
    print(m,'valid',sum(stats.values()),'of',total,'coverage',round(sum(stats.values())/total,6),'positions',len(wins),'times',stats,flush=True)
    return stats,wins
if __name__=='__main__':
    m=int(sys.argv[1])
    ent=[loadentry(m,x) for x in sys.argv[2:]]
    print('entries',len(ent),flush=True)
    t=time.time();validate(m,ent);print('seconds',round(time.time()-t,3))

"""Counterfactual endgame replay. Only histories after the first changed action are regenerated."""
from bench import *
import closing25
from work13 import area
def candidate(k,tr,i,mode):
    r=closing25.Watch()
    for t in range(350,400):
        z=tr[t][:6]
        if tr[t][9]:continue
        if r.go:return True
        r.see(k,z,i)
        u=closing25.resolve(k,z,i,400-t,r,tr[t][6],mode)
        if u is not None and u!=tr[t][6]:return True
        r.last=tr[t][6]
    return False
def replay(d,k,mode):
    j,n,who=d['j'],d['n'],d['who']
    traces=[]
    scores=[]
    tag=f'closing25-{mode}'
    out=samplefile(j,who,n,tag)
    if out.exists():return read(out)
    for i in range(2):
        old=d['traces'][i*n:(i+1)*n]
        if not any(candidate(k,tr,i,mode) for tr in old):
            traces.extend(old)
            scores.extend(d['scores'][i*n:(i+1)*n])
            continue
        obs,seeds=make(j,n)
        ally=peer(who)
        ally.reset([s+2-i for s in seeds],1-i)
        rs=[closing25.Watch()for _ in range(n)]
        zs=[encode(k,o)for o in obs]
        paths=[[]for _ in obs]
        gain=[0]*n
        use=[0]*n
        for t in range(400):
            commands=ally.act_batch(obs)
            for v,(z,r,b)in enumerate(zip(zs,rs,commands)):
                row=old[v][t]
                if not r.go:
                    assert z==row[:6]and b==row[7]
                a=row[6]
                if t>=350 and not row[9]:
                    r.see(k,z,i)
                    u=closing25.resolve(k,z,i,400-t,r,None if r.go else a,mode)
                    if r.go:use[v]+=1
                    if u is not None:a=u
                    r.last=a
                end,p=step(k,z,*((int(b),a) if i else(a,int(b))))
                paths[v].append(z+(a,int(b),p,row[9],use[v]))
                gain[v]+=p
                zs[v]=end
                obs[v]=decode(k,end,t+1)
        traces.extend(paths);scores.extend(gain)
    dst=d.copy()
    dst.update(traces=traces,scores=scores,tag=tag,replay=True,decision=0.,peak=0.)
    write(out,dst)
    return dst
if __name__=='__main__':
    for j in ranges(sys.argv[1]):
        if j%5==3:continue
        k=core.kitchen(initial(map_for(j),21000991))
        for p in sys.argv[2].split(','):
            who=partner(j,p)
            d=read(samplefile(j,who,2,CONTROL))
            for mode in ranges(sys.argv[3]):
                trial=replay(d,k,mode)
                if trial['scores']!=d['scores']:print(j,who,mode,d['scores'],trial['scores'],flush=True)
        purge();guard.pause()

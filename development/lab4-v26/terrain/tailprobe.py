"""Evaluate a changed final deadline by replaying all partner draws from each original start."""
from bench import *
import finale26 as finish
from cmp import stats
def eligible(k,tr,i,mode):
    r=finish.Closing()
    for t in range(325,400):
        row=tr[t]
        if row[9]:continue
        z=row[:6]
        r.see(k,z,i)
        a=finish.resolve(k,z,i,400-t,r,row[6],mode)
        if a is not None and a!=row[6]:return True
        r.last=row[6]
    return False

def replay(k,d,tag,mode):
    n,j,who=d['n'],d['j'],d['who']
    dst=samplefile(j,who,n,tag)
    if dst.exists():return read(dst)
    trace=[];scores=[]
    used=0;t0=time.perf_counter()
    for i in range(2):
        orig=d['traces'][i*n:(i+1)*n]
        if not any(eligible(k,tr,i,mode)for tr in orig):
            trace.extend(orig)
            scores.extend(d['scores'][i*n:(i+1)*n])
            continue
        obs,seeds=make(j,n)
        if who in ('fixed','adjusted'):
            import fixed
            fixed.D=D/'actors'
            ally=fixed.Fixed(who,j,[s+2-i for s in seeds],1-i)
        elif who in ('pro','im'):
            from pros import Pro
            ally=Pro(who,j,[s+2-i for s in seeds],1-i)
        else:
            ally=peer(who)
            ally.reset([s+2-i for s in seeds],1-i)
        zlist=[encode(k,o)for o in obs]
        watches=[finish.Closing()for _ in range(n)]
        rows=[[]for _ in range(n)]
        orders=[0]*n
        for t in range(400):
            actions=ally.act_batch(obs)
            for v,(z,r,b)in enumerate(zip(zlist,watches,actions)):
                row=orig[v][t]
                if not r.go:assert row[:6]==z and row[7]==b
                a=row[6]
                if not row[9]and t>=325:
                    r.see(k,z,i)
                    ans=finish.resolve(k,z,i,400-t,r,None if r.go else a,mode)
                    if ans is not None:a=ans
                    r.last=a
                    if r.go:used+=1
                y,gain=step(k,z,*((int(b),a)if i else(a,int(b))))
                rows[v].append(z+(a,int(b),gain,row[9],row[10]))
                orders[v]+=gain
                zlist[v]=y
                obs[v]=decode(k,y,t+1)
        scores.extend(orders);trace.extend(rows)
    out={**d,'traces':trace,'tag':tag,'scores':scores,'deadline_used':used,'deadline_replay':time.perf_counter()-t0}
    write(dst,out)
    return out
if __name__=='__main__':
    src=sys.argv[1];modes=ranges(sys.argv[2])
    started=time.perf_counter()
    for path in sorted((RAW/src).glob('*.dat')):
        d=read(path)
        if d['j']>=96:continue
        k=core.kitchen(make(d['j'],d['n'])[0][0])
        for mode in modes:
            tag='close'+str(mode)
            out=replay(k,d,tag,mode)
            if out['scores']!=d['scores']:print(d['j'],d['who'],mode,d['scores'],out['scores'],out['deadline_used'],flush=True)
        safe()
    for mode in modes:stats('close'+str(mode),src)
    print('elapsed',time.perf_counter()-started,guard.mem(),flush=True)


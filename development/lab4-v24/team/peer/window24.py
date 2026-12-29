"""Development-only comparison of predicted and realized service deadlines."""
from bench24 import *
import assignment24 as active
from collections import Counter
def inspect(split='fit'):
    totals={m:Counter()for m in range(9)}
    for j,who in jobs(split):
        for name in who:
            p=file(j,name,2,'crossing24',0)
            if not p.exists():continue
            d=load(p)
            k=kitchen(initial(d['map'],0))
            for ix,tr in enumerate(d['traces']):
                i=ix//2
                l=active.Log()
                pending=set(range(9))
                for t,row in enumerate(tr):
                    if t==0 or tr[t-1][9]:continue
                    z=row[:6]
                    l.baseline=row[6]
                    l.see(k,z,i)
                    for mode in list(pending):
                        active.MODE=mode
                        move=active.upcoming(k,z,i,400-t,l)
                        if not move:continue
                        c,path=move
                        pending.remove(mode)
                        length=len(path)
                        actual=next((n+1 for n,q in enumerate(tr[t:t+length+40])if q[8]),length+41)
                        q=totals[mode]
                        q['n']+=1
                        q[group(name)]+=1
                        q['hold'+str(z[i+2])]+=1
                        q['much_worse']+=actual-length<-4
                        q['better']+=actual>length
                        q['much_better']+=actual-length>6
                        q['mean']+=actual-length
                    l.a=row[6]
        purge(True)
    for m,q in totals.items():print(m,dict(q),round(q['mean']/max(q['n'],1),2))
if __name__=='__main__':inspect(*sys.argv[1:])

